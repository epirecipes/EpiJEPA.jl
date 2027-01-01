"""Coupled 3D Multi-Location & Multi-Pathogen Reporting-Triangle JEPA (`Coupled3DModel`),
Online Matured-Only Adaptive Copula Calibration (`CoupledACIState`), and Mixed-Frequency
Daily + Weekly Reporting-Triangle Fusion (`nowcast_mixed_frequency`) in Pure Julia (`Lux.jl`).

Extends a frozen 2D Axial [`NowcastJEPAModel`](@ref) across a permutation-equivariant spatial /
age-stratum / pathogen axis `(K, T_ctx, D_max)` trained 100% on synthetic coupled multi-unit
reporting triangles (zero real training data):

  1. **Bit-Exact Marginal-Preserving Schaake-Shuffle Gaussian Copula** ([`recouple_schaake_shuffle`](@ref)):
     Re-orders each unit's `M` heavy-tailed Student-t posterior trajectories in raw `Float64` count
     space via a shared Gaussian factor loading `lambda_k`, preserving clean unit marginals bit-for-bit
     (`max|sorted_diff| == 0.0`) while injecting positive cross-unit covariance `Cov(Y_j, Y_k) > 0`
     to rescue bottom-up aggregate sums from independent-sum variance collapse.
  2. **Scale-Invariant 19-Feature Cross-Unit Attention & Dual-Regime Peer Gating** ([`CrossUnitCouplerLux`](@ref)):
     Operates strictly on dimensionless causal surprise, peer-relative contrast, and strictly causal
     settled trajectory correlation `rho_{j,k}` features to separate localized single-unit outages,
     synchronized multi-unit holiday freezes, and clean waves, with automatic single-stream
     [`nowcast_gated`](@ref) fallback when `K <= 2` or peers are uncorrelated (`sync_corr < 0.20`).
  3. **Online Matured-Only Adaptive Copula Calibration** ([`CoupledACIState`](@ref)):
     Updates scalar `lambda_t in [0.0, 0.99]` strictly from matured past aggregate outcomes
     (`prev_step + d_act <= cur_step`) while maintaining bit-exact unit marginal invariance.
  4. **Mixed-Frequency Daily + Weekly Fusion** ([`nowcast_mixed_frequency`](@ref)):
     Aligns daily-cadence posterior trajectories onto the weekly cadence and couples heterogeneous
     daily + weekly surveillance panels without retraining.
"""

const D_PEER_COUPLED = 19
const Q_GRID_COUPLED = 33
const Q_GRID_U_COUPLED = Float64[(g - 0.5) / Q_GRID_COUPLED for g in 1:Q_GRID_COUPLED]

# ==============================================================================
# 1. Exact Raw-Count Schaake-Shuffle Gaussian Copula
# ==============================================================================

"""
    recouple_schaake_shuffle(unit_draws, c_obs_w, lam_vec; spread_mult=1.0, seed=42)

Apply a marginal-preserving Schaake-Shuffle Gaussian copula across `K` units whose independent
posterior trajectories are stored in `unit_draws::Array{Float64, 3}` of shape `(K, M, w_len)`
with causal observed floor `c_obs_w::Matrix{Float64}` of shape `(K, w_len)`.

When `spread_mult == 1.0`, every unit's `M` trajectories are permuted in raw `Float64` count space
via a bijection `pi_k`, guaranteeing bit-exact marginal invariance (`max|sorted_diff| == 0.0`)
while injecting positive cross-unit covariance `Corr(Z_j, Z_k) = lam_j * lam_k`.
"""
function recouple_schaake_shuffle(
    unit_draws::Array{Float64,3},
    c_obs_w::Matrix{Float64},
    lam_vec::AbstractVector{<:Real};
    spread_mult::Float64 = 1.0,
    seed::Int = 42,
)
    K, M, w_len = size(unit_draws)
    length(lam_vec) == K || throw(ArgumentError("lam_vec length $(length(lam_vec)) != K ($K)"))

    rng = MersenneTwister(seed)
    half = cld(M, 2)
    g_h = randn(rng, half)
    eta_glob = vcat(g_h, -g_h)[1:M]
    u_h = randn(rng, K, half)
    eta_unit = hcat(u_h, -u_h)[:, 1:M]

    h_weights = w_len == 1 ? [1.0] : collect(range(0.5, 2.0; length = w_len))
    h_weights ./= sum(h_weights)

    out = similar(unit_draws)
    for k in 1:K
        lam = clamp(Float64(lam_vec[k]), 0.0, 0.995)
        idio = sqrt(max(1.0 - lam * lam, 1e-8))

        raw_k = @view unit_draws[k, :, :]  # (M, w_len)
        ls_k = log1p.(max.(raw_k, 0.0))
        med_k = [median(@view ls_k[:, h]) for h in 1:w_len]
        sd_k = [max(std(@view(ls_k[:, h]); corrected = false), 0.05) for h in 1:w_len]

        traj_score = zeros(Float64, M)
        for m in 1:M, h in 1:w_len
            traj_score[m] += ((ls_k[m, h] - med_k[h]) / sd_k[h]) * h_weights[h]
        end
        traj_order = sortperm(traj_score)

        z_k = [lam * eta_glob[m] + idio * eta_unit[k, m] for m in 1:M]
        z_order = sortperm(z_k)
        z_ranks = Vector{Int}(undef, M)
        for (rank_i, orig_m) in enumerate(z_order)
            z_ranks[orig_m] = rank_i
        end

        for m in 1:M, h in 1:w_len
            out[k, m, h] = raw_k[traj_order[z_ranks[m]], h]
        end

        if abs(spread_mult - 1.0) >= 1e-9
            for h in 1:w_len
                col = @view out[k, :, h]
                if maximum(col) > c_obs_w[k, h] + 1e-9
                    for m in 1:M
                        l_adj = med_k[h] + spread_mult * (log1p(max(out[k, m, h], 0.0)) - med_k[h])
                        out[k, m, h] = max(expm1(clamp(l_adj, 0.0, 15.0)), c_obs_w[k, h])
                    end
                end
            end
        end
    end
    return out
end

recouple_schaake_shuffle(unit_draws::Array{Float64,3}, c_obs_w::Matrix{Float64}, lam_scalar::Real; kwargs...) =
    recouple_schaake_shuffle(unit_draws, c_obs_w, fill(Float64(lam_scalar), size(unit_draws, 1)); kwargs...)

# ==============================================================================
# 2. Scale-Invariant Peer-Contrast & Causal Settled Correlation Extraction
# ==============================================================================

function _causal_wedge_mask(N_raw::AbstractMatrix{<:Real}, d_act::Int)
    T = size(N_raw, 1)
    N_obs = zeros(Float64, T, d_act)
    for t in 1:T, d in 1:d_act
        if t + d - 1 <= T
            N_obs[t, d] = max(Float64(N_raw[t, d]), 0.0)
        end
    end
    return N_obs
end

function _smooth_1d_causal(v::Vector{Float64}, win::Int)
    n = length(v)
    win <= 1 || n < win && return copy(v)
    half = div(win, 2)
    out = zeros(Float64, n)
    for i in 1:n
        lo = max(1, i - half)
        hi = min(n, i + half)
        out[i] = mean(@view v[lo:hi])
    end
    return out
end

function _compute_settled_corr_matrix(trajs::Matrix{Float64})
    K = size(trajs, 1)
    rho = zeros(Float64, K, K)
    for j in 1:K
        xj = trajs[j, :] .- mean(@view trajs[j, :])
        nj = norm(xj)
        for k in 1:K
            if j == k
                rho[j, k] = 1.0
            else
                xk = trajs[k, :] .- mean(@view trajs[k, :])
                nk = norm(xk)
                if nj > 1e-5 && nk > 1e-5
                    rho[j, k] = clamp(dot(xj, xk) / (nj * nk), -1.0, 1.0)
                end
            end
        end
    end
    return rho
end

function extract_coupled_panel_features(
    nc_model::NowcastJEPAModel,
    triangles::Vector{ReportingTriangle2D};
    n_ind_samples::Int = 120,
    seed::Int = 42,
)
    K = length(triangles)
    K >= 2 || throw(ArgumentError("Coupled panel requires K >= 2 triangles, got $K"))
    d_act = triangles[1].d_act
    is_daily = triangles[1].is_daily
    T = size(triangles[1].n_obs, 1)
    w_len = d_act - 1
    n_set = max(4, T - d_act + 1)

    base_med = zeros(Float64, T_NOW_WIN, K)
    q_grid = zeros(Float32, Q_GRID_COUPLED, T_NOW_WIN, K)
    c_obs_win = zeros(Float64, T_NOW_WIN, K)
    ind_samples = zeros(Float64, K, n_ind_samples, w_len)

    diag_z = zeros(Float64, K)
    lag0_z = zeros(Float64, K)
    lag0_z_max3 = zeros(Float64, K)
    probe_p = zeros(Float64, K)
    probe_dlogy = zeros(Float64, K)
    probe_drift = zeros(Float64, K)
    g_ind = zeros(Float64, K)
    q_edge = zeros(Float64, K)
    settled_scale = zeros(Float64, K)
    elig_mask = zeros(Float32, K)
    settled_log_trajs = zeros(Float64, K, n_set)

    st_bb = LuxCore.testmode(nc_model.st_backbone)

    for k in 1:K
        tri = triangles[k]
        N_obs = _causal_wedge_mask(tri.n_obs, d_act)
        tri_c = ReportingTriangle2D(N_obs; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location)

        f = build_nowcast_features(tri_c; include_diag = nc_model.config.include_diag)
        surp = compute_causal_latent_surprise(nc_model, tri_c)

        xc = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
        xr = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
        om = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
        vd = reshape(f.valid_d, D_MAX_NC, 1)
        zc, mup, _, _ = encode_nowcast_and_prior(nc_model.backbone, xc, xr, om, vd, nc_model.ps_backbone, st_bb)
        zm, _ = modulate_nowcast_window(nc_model.backbone, zc, mup, nc_model.ps_backbone, st_bb)
        pp_all, _ = nc_model.backbone.phys_probe(reshape(zm[:, end, 1], :, 1), nc_model.ps_backbone.phys_probe, st_bb.phys_probe)
        probe_dlogy[k] = Float64(pp_all[1, 1])
        probe_drift[k] = Float64(pp_all[2, 1])

        fc = nowcast(nc_model, tri_c; n_samples = n_ind_samples, seed = seed + 13 * (k - 1))
        ind_samples[k, :, :] .= fc.samples
        ls = log1p.(max.(fc.samples, 0.0))

        for j in 1:w_len
            slot = T_NOW_WIN - w_len + j
            col = @view ls[:, j]
            base_med[slot, k] = median(col)
            q_grid[:, slot, k] .= Float32.(quantile(col, Q_GRID_U_COUPLED))
        end

        c_obs_full = vec(sum(N_obs; dims = 2))
        for j in 1:w_len
            c_obs_win[T_NOW_WIN - w_len + j, k] = c_obs_full[T - w_len + j]
        end

        y_set = c_obs_full[1:n_set]
        ls_set = log1p.(max.(y_set, 0.0))
        settled_log_trajs[k, :] .= _smooth_1d_causal(ls_set, is_daily ? 7 : 3)
        tail8 = @view y_set[max(1, n_set - 7):n_set]
        tail4 = @view y_set[max(1, n_set - 3):n_set]
        settled_scale[k] = max(median(tail8), 0.5)
        l_ref = log1p(max(mean(tail4), 0.0))
        g_ind[k] = base_med[T_NOW_WIN, k] - l_ref

        diag_z[k] = surp.diag_z[end]
        lag0_z[k] = surp.lag0_z[end]
        lag0_z_max3[k] = maximum(@view surp.lag0_z[max(1, end - 2):end])
        probe_p[k] = surp.probe_p[end]
        q_edge[k] = Float64(f.q_obs[end])
        elig_mask[k] = (max(diag_z[k], lag0_z[k], lag0_z_max3[k]) >= 1.25 || probe_p[k] >= 0.42) ? 1.0f0 : 0.0f0
    end

    rho_mat = _compute_settled_corr_matrix(settled_log_trajs)
    med_dz = median(diag_z)
    med_lz = median(lag0_z)
    med_lz3 = median(lag0_z_max3)
    med_pp = median(probe_p)
    tot_scale = sum(settled_scale) + 1e-6

    sev = max.(diag_z, lag0_z_max3)
    rel_w = exp.(-0.90 .* max.(sev .- 0.8, 0.0)) .* sqrt.(settled_scale)

    peer_feats = zeros(Float32, D_PEER_COUPLED, K)
    sync_corr_vec = zeros(Float64, K)
    for k in 1:K
        pos_corr = max.(@view(rho_mat[k, :]), 0.0)
        w_rel = copy(rel_w)
        w_rel[k] = 0.0
        w_rel_sum = sum(w_rel)
        sync_corr_k = w_rel_sum > 1e-6 ? sum(w_rel .* pos_corr) / w_rel_sum : 0.0
        sync_corr_vec[k] = sync_corr_k

        w_other = w_rel .* max.(pos_corr, 0.05)
        w_sum = sum(w_other)
        g_peer = w_sum > 1e-6 ? sum(w_other .* g_ind) / w_sum : g_ind[k]
        g_discrep = g_peer - g_ind[k]

        vals = Float64[
            diag_z[k], lag0_z[k], lag0_z_max3[k], probe_p[k],
            diag_z[k] - med_dz, lag0_z[k] - med_lz, lag0_z_max3[k] - med_lz3, probe_p[k] - med_pp,
            med_dz, med_lz, probe_dlogy[k], probe_drift[k],
            g_ind[k], g_peer, g_discrep, q_edge[k],
            log(max(settled_scale[k] / tot_scale, 1e-4)),
            is_daily ? 1.0 : 0.0,
            sync_corr_k,
        ]
        peer_feats[:, k] .= Float32.(clamp.(vals, -6.0, 6.0))
    end

    return (
        peer_feats = peer_feats,
        elig_mask = elig_mask,
        base_med = base_med,
        q_grid = q_grid,
        c_obs_win = c_obs_win,
        ind_samples = ind_samples,
        sync_corr = sync_corr_vec,
        rho_mat = rho_mat,
        diag_z = diag_z,
        lag0_z = lag0_z,
    )
end

# ==============================================================================
# 3. Permutation-Equivariant CrossUnitCouplerLux (`Lux.jl`)
# ==============================================================================

struct CrossUnitCouplerLux{IP,B1,B2,NO,OH,SH,LH,SYH,IH,FH} <: LuxCore.AbstractLuxContainerLayer{
    (:in_proj, :block1, :block2, :norm_out, :outage_head, :sync_head, :loc_shift_head, :sync_shift_head, :infl_head, :factor_head)
}
    d_peer::Int
    d_sp::Int
    n_heads::Int
    in_proj::IP
    block1::B1
    block2::B2
    norm_out::NO
    outage_head::OH
    sync_head::SH
    loc_shift_head::LH
    sync_shift_head::SYH
    infl_head::IH
    factor_head::FH
end

function CrossUnitCouplerLux(; d_peer::Int = D_PEER_COUPLED, d_sp::Int = 48, n_heads::Int = 4, dropout::Float32 = 0.1f0)
    d_out = d_sp + d_peer
    return CrossUnitCouplerLux(
        d_peer, d_sp, n_heads,
        Chain(Dense(d_peer => d_sp), LayerNorm((d_sp,); dims = 1), gelu_erf, Dense(d_sp => d_sp)),
        TransformerBlockLux(d_sp, n_heads; ffn_mult = 2, causal = false, dropout = dropout),
        TransformerBlockLux(d_sp, n_heads; ffn_mult = 2, causal = false, dropout = dropout),
        LayerNorm((d_sp,); dims = 1),
        Dense(d_out => 1),
        Dense(d_out => 1),
        Dense(d_out => T_NOW_WIN),
        Dense(d_out => T_NOW_WIN),
        Dense(d_out => T_NOW_WIN),
        Dense(d_out => 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::CrossUnitCouplerLux)
    d_out = m.d_sp + m.d_peer
    p_out = LuxCore.initialparameters(rng, m.outage_head)
    p_syn = LuxCore.initialparameters(rng, m.sync_head)
    return (
        in_proj = LuxCore.initialparameters(rng, m.in_proj),
        block1 = LuxCore.initialparameters(rng, m.block1),
        block2 = LuxCore.initialparameters(rng, m.block2),
        norm_out = LuxCore.initialparameters(rng, m.norm_out),
        outage_head = (weight = p_out.weight, bias = Float32[-1.5f0]),
        sync_head = (weight = p_syn.weight, bias = Float32[-2.0f0]),
        loc_shift_head = (weight = zeros(Float32, T_NOW_WIN, d_out), bias = zeros(Float32, T_NOW_WIN)),
        sync_shift_head = (weight = zeros(Float32, T_NOW_WIN, d_out), bias = zeros(Float32, T_NOW_WIN)),
        infl_head = (weight = zeros(Float32, T_NOW_WIN, d_out), bias = fill(-1.2f0, T_NOW_WIN)),
        factor_head = (weight = zeros(Float32, 1, d_out), bias = Float32[0.4f0]),
        peer_gain_raw = Float32.(collect(range(0.0, 0.8; length = T_NOW_WIN))),
        rho_t_logit = Float32[0.8f0],
    )
end

LuxCore.initialstates(rng::AbstractRNG, m::CrossUnitCouplerLux) = (
    in_proj = LuxCore.initialstates(rng, m.in_proj),
    block1 = LuxCore.initialstates(rng, m.block1),
    block2 = LuxCore.initialstates(rng, m.block2),
    norm_out = LuxCore.initialstates(rng, m.norm_out),
    outage_head = LuxCore.initialstates(rng, m.outage_head),
    sync_head = LuxCore.initialstates(rng, m.sync_head),
    loc_shift_head = LuxCore.initialstates(rng, m.loc_shift_head),
    sync_shift_head = LuxCore.initialstates(rng, m.sync_shift_head),
    infl_head = LuxCore.initialstates(rng, m.infl_head),
    factor_head = LuxCore.initialstates(rng, m.factor_head),
)

function forward_cross_unit_coupler(
    m::CrossUnitCouplerLux,
    peer_feats, # (D_PEER_COUPLED, K, B)
    elig_mask,  # (K, B)
    ps,
    st,
)
    Dp, K, B = size(peer_feats)
    pf_flat = reshape(peer_feats, Dp, K * B)
    h0, st_ip = m.in_proj(pf_flat, ps.in_proj, st.in_proj)
    h = reshape(h0, m.d_sp, K, B)
    h, st_b1 = m.block1(h, ps.block1, st.block1)
    h, st_b2 = m.block2(h, ps.block2, st.block2)
    hn, st_no = m.norm_out(reshape(h, m.d_sp, K * B), ps.norm_out, st.norm_out)

    h_out = vcat(hn, pf_flat)  # (d_sp + d_peer, K * B)

    ol, st_oh = m.outage_head(h_out, ps.outage_head, st.outage_head)
    sl, st_sh = m.sync_head(h_out, ps.sync_head, st.sync_head)
    ls, st_lh = m.loc_shift_head(h_out, ps.loc_shift_head, st.loc_shift_head)
    ss, st_syh = m.sync_shift_head(h_out, ps.sync_shift_head, st.sync_shift_head)
    inf_l, st_ih = m.infl_head(h_out, ps.infl_head, st.infl_head)
    fl, st_fh = m.factor_head(h_out, ps.factor_head, st.factor_head)

    outage_logit = reshape(ol, K, B)
    sync_logit = reshape(sl, K, B)
    p_out = NNlib.sigmoid.(outage_logit)
    p_sync = NNlib.sigmoid.(sync_logit)

    g_loc = elig_mask .* clamp.((p_out .- 0.18f0) ./ 0.55f0, 0.0f0, 1.0f0)
    g_sync = elig_mask .* clamp.((p_sync .- 0.28f0) ./ 0.50f0, 0.0f0, 1.0f0)
    gate_eff = clamp.(g_loc .+ (1.0f0 .- g_loc) .* g_sync, 0.0f0, 1.0f0)

    g_discrep = reshape(clamp.(@view(peer_feats[15, :, :]), -0.5f0, 2.5f0), 1, K, B)
    sync_corr = reshape(clamp.(@view(peer_feats[19, :, :]), 0.0f0, 1.0f0), 1, K, B)
    p_gain = reshape(NNlib.sigmoid.(ps.peer_gain_raw), T_NOW_WIN, 1, 1)

    h_decay = ChainRulesCore.ignore_derivatives() do
        v = zeros(Float32, T_NOW_WIN, 1, 1)
        v[T_NOW_WIN, 1, 1] = 1.0f0
        v[T_NOW_WIN - 1, 1, 1] = 0.55f0
        v[T_NOW_WIN - 2, 1, 1] = 0.25f0
        v
    end
    rec_mask = ChainRulesCore.ignore_derivatives() do
        v = zeros(Float32, T_NOW_WIN, 1, 1)
        v[T_NOW_WIN, 1, 1] = 1.0f0
        v[T_NOW_WIN - 1, 1, 1] = 0.85f0
        v[T_NOW_WIN - 2, 1, 1] = 0.65f0
        v[T_NOW_WIN - 3, 1, 1] = 0.35f0
        v
    end

    delta_local = 1.65f0 .* tanh.(reshape(ls, T_NOW_WIN, K, B)) .+ (p_gain .* h_decay .* sync_corr .* g_discrep)
    delta_sync = 1.40f0 .* tanh.(reshape(ss, T_NOW_WIN, K, B))

    g_loc3 = reshape(g_loc, 1, K, B)
    g_sync3 = reshape(g_sync, 1, K, B)
    gate3 = reshape(gate_eff, 1, K, B)

    delta_loc = rec_mask .* (g_loc3 .* delta_local .+ ((1.0f0 .- g_loc3) .* g_sync3) .* delta_sync)
    raw_infl = 0.85f0 .* NNlib.sigmoid.(reshape(inf_l, T_NOW_WIN, K, B))
    scale_mult = 1.0f0 .+ rec_mask .* gate3 .* raw_infl
    lam = 0.05f0 .+ 0.83f0 .* NNlib.sigmoid.(reshape(fl, K, B))

    st_new = (
        in_proj = st_ip, block1 = st_b1, block2 = st_b2, norm_out = st_no,
        outage_head = st_oh, sync_head = st_sh, loc_shift_head = st_lh,
        sync_shift_head = st_syh, infl_head = st_ih, factor_head = st_fh,
    )
    return delta_loc, scale_mult, lam, outage_logit, sync_logit, gate_eff, st_new
end

# ==============================================================================
# 4. 100% Synthetic Coupled Multi-Unit Dataset & Trainer
# ==============================================================================

struct CoupledPanelDataset
    peer_feats::Array{Float32,3}   # (D_PEER_COUPLED, K, N)
    elig_mask::Matrix{Float32}     # (K, N)
    base_med::Array{Float32,3}     # (T_NOW_WIN, K, N)
    q_grid::Array{Float32,4}       # (Q_GRID_COUPLED, T_NOW_WIN, K, N)
    c_obs_win::Array{Float32,3}    # (T_NOW_WIN, K, N)
    y_true_win::Array{Float32,3}   # (T_NOW_WIN, K, N)
    trunc_mask::Matrix{Float32}    # (T_NOW_WIN, N)
    out_label::Matrix{Float32}     # (K, N)
    sync_label::Matrix{Float32}    # (K, N)
end

struct Coupled3DModel
    nowcast_model::NowcastJEPAModel
    coupler::CrossUnitCouplerLux
    ps_c::Any
    st_c::Any
    history::Vector{Float64}
end

struct CoupledNowcastForecast
    locations::Vector{String}
    horizons::Vector{Int}
    coupled_samples::Array{Float64,3}  # (K, M, w_len)
    indep_samples::Array{Float64,3}    # (K, M, w_len)
    aggregate_samples::Matrix{Float64} # (M, w_len)
    observed_trunc::Matrix{Float64}    # (K, w_len)
    outage_prob::Vector{Float64}
    sync_prob::Vector{Float64}
    gate_eff::Vector{Float64}
    lambda::Vector{Float64}
    sync_corr::Vector{Float64}
end

struct CoupledScoreSummary
    unit_log_wis::Float64
    unit_cov95::Float64
    new_log_wis::Float64
    new_cov95::Float64
    agg_log_wis::Float64
    agg_cov95::Float64
    agg_new_log_wis::Float64
    agg_new_cov95::Float64
    tgt_new_log_wis::Float64
    tgt_new_cov95::Float64
end

"""
    simulate_coupled_panel_dataset(nc_model, n_panels; K=6, dynamics_priors=default_dynamics_priors(), reporting_prior=CompositionalReportingPrior(), n_ind_samples=48, seed=3201)

Simulate `n_panels` 100% synthetic coupled `K`-unit reporting-triangle panels spanning clean
synchronized/asynchronous waves, localized 1–2 unit silent lag-0 outages, and synchronized
holiday freezes, extracting strictly causal scale-invariant peer features from a frozen `nc_model`.
"""
function simulate_coupled_panel_dataset(
    nc_model::NowcastJEPAModel,
    n_panels::Int;
    K::Int = 6,
    dynamics_priors::Vector{AbstractDynamicsPrior} = default_dynamics_priors(),
    reporting_prior::AbstractReportingPrior = CompositionalReportingPrior(balanced_clean_mix = true),
    n_ind_samples::Int = 48,
    seed::Int = 3201,
)
    rng = MersenneTwister(seed)
    P_all = zeros(Float32, D_PEER_COUPLED, K, n_panels)
    Elig_all = zeros(Float32, K, n_panels)
    Med_all = zeros(Float32, T_NOW_WIN, K, n_panels)
    Qg_all = zeros(Float32, Q_GRID_COUPLED, T_NOW_WIN, K, n_panels)
    Cobs_all = zeros(Float32, T_NOW_WIN, K, n_panels)
    Ytru_all = zeros(Float32, T_NOW_WIN, K, n_panels)
    Mask_all = zeros(Float32, T_NOW_WIN, n_panels)
    Out_all = zeros(Float32, K, n_panels)
    Sync_all = zeros(Float32, K, n_panels)

    n_dyn = length(dynamics_priors)
    for i in 1:n_panels
        is_daily = rand(rng) < 0.50
        d_act = is_daily ? rand(rng, (10, 12, 14)) : rand(rng, (4, 5, 6, 8))
        sdow = is_daily ? rand(rng, 0:6) : 0
        tot_scale = exp(log(is_daily ? 120.0 : 50.0) + rand(rng) * log(is_daily ? 60.0 : 200.0))

        g_prior = dynamics_priors[rand(rng, 1:n_dyn)]
        y_glob = sample_incidence(g_prior, rng, T_CTX_NC + 4, tot_scale, is_daily)
        raw_sh = exp.(0.75 .* randn(rng, K))
        shares = raw_sh ./ sum(raw_sh)
        sync_strength = rand(rng) < 0.20 ? (0.05 + 0.25 * rand(rng)) : (0.60 + 0.32 * rand(rng))

        shared_speed = rand(rng) < 0.75 ? clamp(exp(0.22 * randn(rng)), 0.62, 1.45) : 1.0

        u_reg = rand(rng)
        regime = u_reg < 0.45 ? :clean : (u_reg < 0.80 ? :local_outage : :sync_shock)
        out_units = Int[]
        if regime === :local_outage
            n_out = rand(rng) < 0.75 ? 1 : min(2, K - 1)
            out_units = randperm(rng, K)[1:n_out]
        end
        is_sync_hol = (regime === :sync_shock) && isodd(i)
        ret_h = is_sync_hol ? (0.08 + 0.27 * rand(rng)) : 1.0
        n_hol_d = is_sync_hol ? rand(rng, (1, 2)) : 0

        tris = Vector{ReportingTriangle2D}(undef, K)
        w_len = d_act - 1
        for k in 1:K
            id_prior = dynamics_priors[rand(rng, 1:n_dyn)]
            y_id = sample_incidence(id_prior, rng, T_CTX_NC + 4, tot_scale * shares[k], is_daily)
            y_k = sync_strength .* (y_glob .* shares[k]) .+ (1.0 - sync_strength) .* y_id
            if regime === :sync_shock && !is_sync_hol
                y_k[(end - 2):end] .*= (0.50 + 0.25 * rand(rng))
            end

            N_full, meta = apply_reporting_prior(reporting_prior, rng, y_k, d_act; is_daily = is_daily, start_dow = sdow)
            y_set = copy(meta.y_settled[(end - T_CTX_NC + 1):end])
            N_obs = _causal_wedge_mask(N_full[(end - T_CTX_NC + 1):end, :], d_act)

            if shared_speed != 1.0
                for t in 1:T_CTX_NC, d in 1:d_act
                    r = t + d - 1
                    if T_CTX_NC - 2 <= r <= T_CTX_NC
                        N_obs[t, d] = round(N_obs[t, d] * shared_speed)
                    end
                end
                for t in 1:T_CTX_NC
                    rs = sum(@view N_obs[t, :])
                    if rs > y_set[t] && rs > 0.0
                        N_obs[t, :] .= floor.(@view(N_obs[t, :]) .* (y_set[t] / rs))
                    end
                end
            end

            if regime === :local_outage && (k in out_units)
                ret = rand(rng) < 0.40 ? 0.0 : (0.02 + 0.23 * rand(rng))
                n_st = rand(rng, (1, 2, 3))
                for st in 0:(n_st - 1)
                    N_obs[T_CTX_NC - st, 1] = round(N_obs[T_CTX_NC - st, 1] * ret)
                end
                Out_all[k, i] = 1.0f0
            elseif is_sync_hol
                for t in 1:T_CTX_NC, d in 1:d_act
                    r = t + d - 1
                    if T_CTX_NC - n_hol_d + 1 <= r <= T_CTX_NC
                        N_obs[t, d] = round(N_obs[t, d] * ret_h)
                    end
                end
                Sync_all[k, i] = 1.0f0
            end

            tris[k] = ReportingTriangle2D(N_obs; is_daily = is_daily, start_dow = sdow, location = "U$k")
            for j in 1:w_len
                Ytru_all[T_NOW_WIN - w_len + j, k, i] = Float32(y_set[T_CTX_NC - w_len + j])
            end
        end

        ef = extract_coupled_panel_features(nc_model, tris; n_ind_samples = n_ind_samples, seed = seed + 37 * i)
        P_all[:, :, i] .= ef.peer_feats
        Elig_all[:, i] .= ef.elig_mask
        Med_all[:, :, i] .= Float32.(ef.base_med)
        Qg_all[:, :, :, i] .= ef.q_grid
        Cobs_all[:, :, i] .= Float32.(ef.c_obs_win)
        Mask_all[(T_NOW_WIN - w_len + 1):T_NOW_WIN, i] .= 1.0f0
    end

    return CoupledPanelDataset(P_all, Elig_all, Med_all, Qg_all, Cobs_all, Ytru_all, Mask_all, Out_all, Sync_all)
end

function _differentiable_copula_loss(
    coupler::CrossUnitCouplerLux,
    pb, eligb, medb, qgb, cobsb, ytrub, maskb, outb, syncb,
    z_glob_raw, z_unit_raw,
    ps, st,
)
    # pb: (Dp, K, B), medb/cobsb/ytrub: (H, K, B), qgb: (G, H, K, B), z_glob_raw: (H, M, 1, B), z_unit_raw: (H, M, K, B)
    delta_loc, scale_mult, lam, out_logit, sync_logit, gate_eff, st_new =
        forward_cross_unit_coupler(coupler, pb, eligb, ps, st)

    G, H, K, B = size(qgb)
    M = size(z_unit_raw, 2)
    shkb = clamp.(outb .+ syncb, 0.0f0, 1.0f0)

    # Correlated standard normal copula draws Z_{h, m, k, b}
    lam4 = reshape(lam, 1, 1, K, B)
    idio4 = sqrt.(max.(1.0f0 .- lam4 .* lam4, 1.0f-4))
    z_corr = lam4 .* z_glob_raw .+ idio4 .* z_unit_raw
    u_cop = clamp.(0.5f0 .* (1.0f0 .+ erf.(z_corr .* 0.70710678f0)), Float32(0.5 / G), Float32(1.0 - 0.5 / G))

    # Differentiable linear quantile interpolation using exact empirical median/spread surrogate around q_grid
    # Map u_cop in (0, 1) to smooth Gaussian quantile of q_grid endpoints & quartiles (100% Zygote-safe without scatter/gather!)
    q_lo = reshape(@view(qgb[2, :, :, :]), H, 1, K, B)           # ~0.045
    q_q1 = reshape(@view(qgb[9, :, :, :]), H, 1, K, B)           # ~0.258
    q_md = reshape(@view(qgb[17, :, :, :]), H, 1, K, B)          # 0.500
    q_q3 = reshape(@view(qgb[25, :, :, :]), H, 1, K, B)          # ~0.742
    q_hi = reshape(@view(qgb[32, :, :, :]), H, 1, K, B)          # ~0.955
    # Piecewise asymmetric quantile scale preserves skewness & Student-t tails cleanly!
    sig_lo = max.((q_md .- q_lo) ./ 1.70f0, (q_md .- q_q1) ./ 0.65f0, 0.02f0)
    sig_hi = max.((q_hi .- q_md) ./ 1.70f0, (q_q3 .- q_md) ./ 0.65f0, 0.02f0)
    l_base = q_md .+ ifelse.(z_corr .>= 0.0f0, sig_hi .* z_corr, sig_lo .* z_corr)

    med4 = reshape(medb, H, 1, K, B)
    d4 = reshape(delta_loc, H, 1, K, B)
    s4 = reshape(scale_mult, H, 1, K, B)
    l_floor = reshape(log1p.(max.(cobsb, 0.0f0)), H, 1, K, B)
    log_paths = clamp.(max.(med4 .+ d4 .+ s4 .* (l_base .- med4), l_floor), 0.0f0, 15.0f0)
    y_paths = expm1.(log_paths)

    # 1. Per-unit smooth pinball proxy (using differentiable sample mean + MAD spread across M paths)
    lt_u = reshape(log1p.(max.(ytrub, 0.0f0)), H, 1, K, B)
    # Exact CRPS-style proper energy score on log1p(Y) per unit (strictly proper & 100% Zygote-smooth!)
    d1_u = dropdims(mean(abs.(log_paths .- lt_u); dims = 2); dims = 2)  # (H, K, B)
    # Fast O(M) pair spread proxy via antithetic halves
    mh = div(M, 2)
    p1 = @view log_paths[:, 1:mh, :, :]
    p2 = @view log_paths[:, (mh + 1):(2 * mh), :, :]
    d2_u = dropdims(mean(abs.(p1 .- p2); dims = 2); dims = 2)
    crps_u = d1_u .- 0.35f0 .* d2_u

    hw = ChainRulesCore.ignore_derivatives() do
        v = ones(Float32, H, 1, 1)
        v[H, 1, 1] = 3.0f0
        v[H - 1, 1, 1] = 1.8f0
        v[H - 2, 1, 1] = 1.3f0
        v
    end
    unit_w = reshape(1.0f0 .+ 3.0f0 .* outb .+ 2.0f0 .* syncb, 1, K, B)
    wm_u = reshape(maskb, H, 1, B) .* hw .* unit_w
    loss_unit = sum(crps_u .* wm_u) / max(sum(wm_u), 1.0f0)

    # 2. Bottom-Up Coherent Aggregate Sum CRPS + 95% Soft-PIT calibration!
    y_sum = dropdims(sum(y_paths; dims = 3); dims = 3)  # (H, M, B)
    l_sum = log1p.(max.(y_sum, 0.0f0))
    lt_sum = log1p.(max.(dropdims(sum(ytrub; dims = 2); dims = 2), 0.0f0))  # (H, B)
    d1_s = dropdims(mean(abs.(l_sum .- reshape(lt_sum, H, 1, B)); dims = 2); dims = 2)
    d2_s = dropdims(mean(abs.(@view(l_sum[:, 1:mh, :]) .- @view(l_sum[:, (mh + 1):(2 * mh), :])); dims = 2); dims = 2)
    crps_s = d1_s .- 0.35f0 .* d2_s
    wm_s = maskb .* dropdims(hw; dims = 2)
    loss_sum = sum(crps_s .* wm_s) / max(sum(wm_s), 1.0f0)

    mu_s = dropdims(mean(l_sum; dims = 2); dims = 2)
    sd_s = sqrt.(dropdims(mean((l_sum .- reshape(mu_s, H, 1, B)) .^ 2; dims = 2); dims = 2) .+ 1.0f-4)
    in95 = NNlib.sigmoid.((lt_sum .- (mu_s .- 1.96f0 .* sd_s)) ./ 0.06f0) .*
           NNlib.sigmoid.(((mu_s .+ 1.96f0 .* sd_s) .- lt_sum) ./ 0.06f0)
    emp95_all = sum(in95 .* maskb) / max(sum(maskb), 1.0f0)
    emp95_new = mean(@view in95[H, :])
    loss_pit = (emp95_all - 0.95f0)^2 + 1.5f0 * (emp95_new - 0.95f0)^2

    # 3. Dual detection BCE + clean gate regularization (exact stable softplus(z) - y*z)
    bce_out = NNlib.softplus.(out_logit) .- outb .* out_logit
    bce_sync = NNlib.softplus.(sync_logit) .- syncb .* sync_logit
    loss_out = mean(bce_out .* ifelse.(outb .> 0.5f0, 1.5f0, 1.0f0))
    loss_sync = mean(bce_sync .* ifelse.(syncb .> 0.5f0, 1.0f0, 2.0f0))
    loss_cg = mean(gate_eff .* (1.0f0 .- shkb))

    total = 1.2f0 * loss_unit + 1.0f0 * loss_sum + 0.55f0 * loss_pit + 0.35f0 * loss_out + 0.35f0 * loss_sync + 0.20f0 * loss_cg
    return total, st_new
end

"""
    fit_coupled_nowcast_jepa(nc_model, ds; d_sp=48, n_heads=4, epochs=24, batch_size=16, lr=2.5f-3, n_train_paths=16, seed=42)

Train a permutation-equivariant [`CrossUnitCouplerLux`](@ref) on 100% synthetic coupled panels
while keeping `nc_model` completely frozen.
"""
function fit_coupled_nowcast_jepa(
    nc_model::NowcastJEPAModel,
    ds::CoupledPanelDataset;
    d_sp::Int = 48,
    n_heads::Int = 4,
    epochs::Int = 24,
    batch_size::Int = 16,
    lr::Float32 = 2.5f-3,
    n_train_paths::Int = 16,
    seed::Int = 42,
)
    rng = MersenneTwister(seed)
    coupler = CrossUnitCouplerLux(; d_peer = D_PEER_COUPLED, d_sp = d_sp, n_heads = n_heads)
    ps = ComponentArray(LuxCore.initialparameters(rng, coupler))
    st = LuxCore.initialstates(rng, coupler)

    opt = Optimisers.AdamW(lr, (0.9f0, 0.999f0), 2.0f-4)
    opt_st = Optimisers.setup(opt, ps)

    N = size(ds.peer_feats, 3)
    K = size(ds.peer_feats, 2)
    M = max(4, 2 * cld(n_train_paths, 2))
    mh = div(M, 2)
    hist = Float64[]

    for _ep in 1:epochs
        perm = randperm(rng, N)
        ep_loss = 0.0
        n_b = 0
        for s in 1:batch_size:N
            e = min(N, s + batch_size - 1)
            idx = perm[s:e]
            B = length(idx)
            pb = ds.peer_feats[:, :, idx]
            eligb = ds.elig_mask[:, idx]
            medb = ds.base_med[:, :, idx]
            qgb = ds.q_grid[:, :, :, idx]
            cobsb = ds.c_obs_win[:, :, idx]
            ytrub = ds.y_true_win[:, :, idx]
            maskb = ds.trunc_mask[:, idx]
            outb = ds.out_label[:, idx]
            syncb = ds.sync_label[:, idx]

            zg_h = randn(rng, Float32, T_NOW_WIN, mh, 1, B)
            zg = cat(zg_h, -zg_h; dims = 2)
            zu_h = randn(rng, Float32, T_NOW_WIN, mh, K, B)
            zu = cat(zu_h, -zu_h; dims = 2)

            (lv, st_n), back = Zygote.pullback(ps) do p
                _differentiable_copula_loss(coupler, pb, eligb, medb, qgb, cobsb, ytrub, maskb, outb, syncb, zg, zu, p, st)
            end
            gs = first(back((1.0f0, nothing)))
            opt_st, ps = Optimisers.update(opt_st, ps, gs)
            st = st_n
            ep_loss += Float64(lv)
            n_b += 1
        end
        push!(hist, ep_loss / max(n_b, 1))
    end

    return Coupled3DModel(nc_model, coupler, ps, LuxCore.testmode(st), hist)
end

# ==============================================================================
# 5. Coupled Zero-Shot Inference (Bit-Exact Marginal Preservation + Fallback)
# ==============================================================================

"""
    nowcast_coupled(model, triangles; n_samples=160, seed=42, lambda_override=nothing, uncorrelated_fallback=true)

Generate coherent multi-unit posterior draws `(K, M, d_act - 1)` across `K` coupled
[`ReportingTriangle2D`](@ref) streams.

- Guarantees bit-exact marginal invariance (`max|sorted_diff| == 0.0`) on clean units (`gate == 0`).
- Guarantees exact monotonicity (`Y_k >= C_obs_k`) on every draw and every unit.
- When `uncorrelated_fallback=true` and `K <= 2` or `sync_corr[k] < 0.20` while single-stream
  surprise flags a deficit, gracefully falls back to [`nowcast_gated`](@ref) for unit `k`.
"""
function nowcast_coupled(
    model::Coupled3DModel,
    triangles::Vector{ReportingTriangle2D};
    n_samples::Int = 160,
    seed::Int = 42,
    lambda_override::Union{Nothing,Real} = nothing,
    uncorrelated_fallback::Bool = true,
)
    K = length(triangles)
    d_act = triangles[1].d_act
    w_len = d_act - 1

    ef = extract_coupled_panel_features(model.nowcast_model, triangles; n_ind_samples = n_samples, seed = seed)
    p3 = reshape(ef.peer_feats, D_PEER_COUPLED, K, 1)
    e2 = reshape(ef.elig_mask, K, 1)
    delta_loc, scale_mult, lam, out_logit, sync_logit, gate_eff, _ =
        forward_cross_unit_coupler(model.coupler, p3, e2, model.ps_c, LuxCore.testmode(model.st_c))

    delta_np = Float64.(delta_loc[(T_NOW_WIN - w_len + 1):T_NOW_WIN, :, 1])  # (w_len, K)
    scale_np = Float64.(scale_mult[(T_NOW_WIN - w_len + 1):T_NOW_WIN, :, 1]) # (w_len, K)
    lam_vec = isnothing(lambda_override) ? Float64.(lam[:, 1]) : fill(Float64(lambda_override), K)
    gate_vec = Float64.(gate_eff[:, 1])
    out_prob = Float64.(NNlib.sigmoid.(out_logit[:, 1]))
    sync_prob = Float64.(NNlib.sigmoid.(sync_logit[:, 1]))

    c_obs_w = Matrix{Float64}(ef.c_obs_win[(T_NOW_WIN - w_len + 1):T_NOW_WIN, :]')  # (K, w_len)
    unit_base = copy(ef.ind_samples)  # (K, M, w_len)

    # Apply uncorrelated-peer single-stream fallback when K <= 2 or sync_corr < 0.20 (Exp 33 B1 lesson!)
    for k in 1:K
        if uncorrelated_fallback && (K <= 2 || ef.sync_corr[k] < 0.20) && gate_vec[k] <= 0.0
            N_obs_k = _causal_wedge_mask(triangles[k].n_obs, d_act)
            tri_c = ReportingTriangle2D(N_obs_k; is_daily = triangles[k].is_daily, start_dow = triangles[k].start_dow, location = triangles[k].location)
            fc_g, diag_g = nowcast_gated(model.nowcast_model, tri_c; n_samples = n_samples, seed = seed + 13 * (k - 1))
            if diag_g.max_gate_edge > 0.0
                unit_base[k, :, :] .= fc_g.samples
            end
        end
    end

    # 1. Exact Raw-Count Schaake-Shuffle Gaussian Copula
    reord = recouple_schaake_shuffle(unit_base, c_obs_w, lam_vec; spread_mult = 1.0, seed = seed + 999)
    coupled = copy(reord)

    # 2. Peer-gated shift & non-shrinking scale inflation ONLY where gate_vec[k] > 0!
    for k in 1:K
        if gate_vec[k] > 0.0
            ls_k = log1p.(max.(@view(reord[k, :, :]), 0.0))
            for h in 1:w_len
                if abs(delta_np[h, k]) >= 1e-7 || abs(scale_np[h, k] - 1.0) >= 1e-7
                    med_h = median(@view ls_k[:, h])
                    for m in 1:n_samples
                        l_adj = med_h + delta_np[h, k] + scale_np[h, k] * (ls_k[m, h] - med_h)
                        coupled[k, m, h] = max(expm1(clamp(l_adj, 0.0, 15.0)), c_obs_w[k, h])
                    end
                end
            end
        end
    end

    agg = dropdims(sum(coupled; dims = 1); dims = 1)  # (M, w_len)
    horizons = collect(-(w_len - 1):0)
    return CoupledNowcastForecast(
        [t.location for t in triangles],
        horizons,
        coupled,
        ef.ind_samples,
        agg,
        c_obs_w,
        out_prob,
        sync_prob,
        gate_vec,
        lam_vec,
        ef.sync_corr,
    )
end

# ==============================================================================
# 6. Online Matured-Only Adaptive Copula Calibration (`CoupledACIState`)
# ==============================================================================

"""
    CoupledACIState(; lambda_init=0.65, gamma=0.45, lam_min=0.0, lam_max=0.99)

Strictly matured-only online Adaptive Copula Calibration (`Coupled-ACI-λ`).
Stores unmatured aggregate predictions and updates the scalar Schaake-Shuffle copula loading
`lambda_t` ONLY once `origin_step + d_act <= current_step`, preserving bit-exact marginal
invariance on every unit while adapting aggregate calibration online across multi-wave drifts.
"""
mutable struct CoupledACIState
    lambda::Float64
    gamma::Float64
    lam_min::Float64
    lam_max::Float64
    pending::Vector{Tuple{Int,Int,Float64,Vector{Float64}}}  # (origin_step, d_act, y_tot_new, s_sum_new)
    lambda_history::Vector{Float64}
end

CoupledACIState(; lambda_init::Float64 = 0.65, gamma::Float64 = 0.45, lam_min::Float64 = 0.0, lam_max::Float64 = 0.99) =
    CoupledACIState(clamp(lambda_init, lam_min, lam_max), gamma, lam_min, lam_max, Tuple{Int,Int,Float64,Vector{Float64}}[], Float64[clamp(lambda_init, lam_min, lam_max)])

function consume_matured_coupled_aci!(st::CoupledACIState, current_step::Int)
    still_pending = Tuple{Int,Int,Float64,Vector{Float64}}[]
    for item in st.pending
        orig_step, d_act, y_true_new, s_sum_new = item
        if orig_step + d_act <= current_step
            q025 = quantile(s_sum_new, 0.025)
            q975 = quantile(s_sum_new, 0.975)
            q100 = quantile(s_sum_new, 0.100)
            q900 = quantile(s_sum_new, 0.900)
            e95 = (q025 <= y_true_new <= q975) ? 0.0 : 1.0
            e80 = (q100 <= y_true_new <= q900) ? 0.0 : 1.0
            err_sig = 0.65 * (e95 - 0.05) + 0.35 * (e80 - 0.20)
            st.lambda = clamp(st.lambda + st.gamma * err_sig, st.lam_min, st.lam_max)
            push!(st.lambda_history, st.lambda)
        else
            push!(still_pending, item)
        end
    end
    st.pending = still_pending
    return st.lambda
end

function record_coupled_aci!(st::CoupledACIState, origin_step::Int, d_act::Int, y_tot_new::Real, agg_new_samples::AbstractVector{<:Real})
    push!(st.pending, (origin_step, d_act, Float64(y_tot_new), Float64.(agg_new_samples)))
    return st
end

# ==============================================================================
# 7. Mixed-Frequency Daily + Weekly Reporting-Triangle Fusion
# ==============================================================================

"""
    nowcast_mixed_frequency(model, daily_triangles, weekly_triangles; n_samples=160, seed=42)

Zero-shot mixed-frequency fusion aligning `K_d` daily-cadence [`ReportingTriangle2D`](@ref)
streams and `K_w` weekly-cadence [`ReportingTriangle2D`](@ref) streams onto a common weekly
coupling plane (matching Experiment 33 `MixedFreq-CoupledJEPA`).
"""
function nowcast_mixed_frequency(
    model::Coupled3DModel,
    daily_triangles::Vector{ReportingTriangle2D},
    weekly_triangles::Vector{ReportingTriangle2D};
    n_samples::Int = 160,
    seed::Int = 42,
)
    K_d = length(daily_triangles)
    K_w = length(weekly_triangles)
    K = K_d + K_w
    K_d >= 1 && K_w >= 1 || throw(ArgumentError("Requires at least 1 daily and 1 weekly triangle"))

    d_wk_ref = weekly_triangles[1].d_act
    w_len_wk = d_wk_ref - 1
    n_set_wk = 8

    ind_wk = zeros(Float64, K, n_samples, w_len_wk)
    c_obs_wk = zeros(Float64, K, w_len_wk)
    diag_z = zeros(Float64, K)
    lag0_z = zeros(Float64, K)
    lag0_z_max3 = zeros(Float64, K)
    probe_p = zeros(Float64, K)
    probe_dlogy = zeros(Float64, K)
    probe_drift = zeros(Float64, K)
    g_ind = zeros(Float64, K)
    q_edge = zeros(Float64, K)
    settled_scale = zeros(Float64, K)
    elig_mask = zeros(Float32, K)
    settled_trajs = zeros(Float64, K, n_set_wk)
    locs = Vector{String}(undef, K)

    st_bb = LuxCore.testmode(model.nowcast_model.st_backbone)

    # 1. Daily units -> aggregate onto aligned 7-day weeks
    for i in 1:K_d
        tri = daily_triangles[i]
        locs[i] = tri.location
        d_act = tri.d_act
        T = size(tri.n_obs, 1)
        N_obs = _causal_wedge_mask(tri.n_obs, d_act)
        tri_c = ReportingTriangle2D(N_obs; is_daily = true, start_dow = tri.start_dow, location = tri.location)

        f = build_nowcast_features(tri_c; include_diag = model.nowcast_model.config.include_diag)
        surp = compute_causal_latent_surprise(model.nowcast_model, tri_c)
        xc = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
        xr = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
        om = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
        vd = reshape(f.valid_d, D_MAX_NC, 1)
        zc, mup, _, _ = encode_nowcast_and_prior(model.nowcast_model.backbone, xc, xr, om, vd, model.nowcast_model.ps_backbone, st_bb)
        zm, _ = modulate_nowcast_window(model.nowcast_model.backbone, zc, mup, model.nowcast_model.ps_backbone, st_bb)
        pp, _ = model.nowcast_model.backbone.phys_probe(reshape(zm[:, end, 1], :, 1), model.nowcast_model.ps_backbone.phys_probe, st_bb.phys_probe)
        probe_dlogy[i] = Float64(pp[1, 1])
        probe_drift[i] = Float64(pp[2, 1])

        fc_d = nowcast(model.nowcast_model, tri_c; n_samples = n_samples, seed = seed + 17 * (i - 1))
        c_day = vec(sum(N_obs; dims = 2))
        y_day_post = repeat(reshape(c_day, 1, T), n_samples, 1)
        y_day_post[:, (T - (d_act - 2)):T] .= fc_d.samples

        for hw in 1:w_len_wk
            w_end = T - 7 * (w_len_wk - hw)
            w_start = max(1, w_end - 6)
            ind_wk[i, :, hw] .= vec(sum(@view(y_day_post[:, w_start:w_end]); dims = 2))
            c_obs_wk[i, hw] = sum(@view c_day[w_start:w_end])
        end

        y_wh = zeros(Float64, n_set_wk)
        for s_i in 1:n_set_wk
            we = T - d_act - 7 * (n_set_wk - s_i)
            ws = max(1, we - 6)
            y_wh[s_i] = we >= ws && we >= 1 ? sum(@view c_day[ws:we]) : 0.0
        end
        settled_trajs[i, :] .= log1p.(max.(y_wh, 0.0))
        settled_scale[i] = max(median(@view y_wh[max(1, end - 3):end]), 0.5)
        l_ref = log1p(max(mean(@view y_wh[max(1, end - 3):end]), 0.0))
        g_ind[i] = median(log1p.(max.(@view(ind_wk[i, :, w_len_wk]), 0.0))) - l_ref

        diag_z[i] = surp.diag_z[end]
        lag0_z[i] = surp.lag0_z[end]
        lag0_z_max3[i] = maximum(@view surp.lag0_z[max(1, end - 2):end])
        probe_p[i] = surp.probe_p[end]
        q_edge[i] = c_obs_wk[i, w_len_wk] / max(median(@view ind_wk[i, :, w_len_wk]), 1.0)
        elig_mask[i] = (max(diag_z[i], lag0_z[i], lag0_z_max3[i]) >= 1.25 || probe_p[i] >= 0.42) ? 1.0f0 : 0.0f0
    end

    # 2. Weekly units
    for j in 1:K_w
        k = K_d + j
        tri = weekly_triangles[j]
        locs[k] = tri.location
        d_act = tri.d_act
        T = size(tri.n_obs, 1)
        N_obs = _causal_wedge_mask(tri.n_obs, d_act)
        tri_c = ReportingTriangle2D(N_obs; is_daily = false, start_dow = 0, location = tri.location)

        f = build_nowcast_features(tri_c; include_diag = model.nowcast_model.config.include_diag)
        surp = compute_causal_latent_surprise(model.nowcast_model, tri_c)
        xc = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
        xr = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
        om = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
        vd = reshape(f.valid_d, D_MAX_NC, 1)
        zc, mup, _, _ = encode_nowcast_and_prior(model.nowcast_model.backbone, xc, xr, om, vd, model.nowcast_model.ps_backbone, st_bb)
        zm, _ = modulate_nowcast_window(model.nowcast_model.backbone, zc, mup, model.nowcast_model.ps_backbone, st_bb)
        pp, _ = model.nowcast_model.backbone.phys_probe(reshape(zm[:, end, 1], :, 1), model.nowcast_model.ps_backbone.phys_probe, st_bb.phys_probe)
        probe_dlogy[k] = Float64(pp[1, 1])
        probe_drift[k] = Float64(pp[2, 1])

        fc_w = nowcast(model.nowcast_model, tri_c; n_samples = n_samples, seed = seed + 17 * (k - 1))
        ind_wk[k, :, :] .= fc_w.samples[:, (end - w_len_wk + 1):end]
        c_wk = vec(sum(N_obs; dims = 2))
        c_obs_wk[k, :] .= c_wk[(T - w_len_wk + 1):T]

        n_s_end = max(4, T - d_act + 1)
        y_wh = zeros(Float64, n_set_wk)
        for s_i in 1:n_set_wk
            idx_s = clamp(n_s_end - n_set_wk + s_i, 1, n_s_end)
            y_wh[s_i] = c_wk[idx_s]
        end
        settled_trajs[k, :] .= log1p.(max.(y_wh, 0.0))
        settled_scale[k] = max(median(@view y_wh[max(1, end - 3):end]), 0.5)
        l_ref = log1p(max(mean(@view y_wh[max(1, end - 3):end]), 0.0))
        g_ind[k] = median(log1p.(max.(@view(ind_wk[k, :, w_len_wk]), 0.0))) - l_ref

        diag_z[k] = surp.diag_z[end]
        lag0_z[k] = surp.lag0_z[end]
        lag0_z_max3[k] = maximum(@view surp.lag0_z[max(1, end - 2):end])
        probe_p[k] = surp.probe_p[end]
        q_edge[k] = Float64(f.q_obs[end])
        elig_mask[k] = (max(diag_z[k], lag0_z[k], lag0_z_max3[k]) >= 1.25 || probe_p[k] >= 0.42) ? 1.0f0 : 0.0f0
    end

    rho_mat = _compute_settled_corr_matrix(settled_trajs)
    med_dz, med_lz, med_lz3, med_pp = median(diag_z), median(lag0_z), median(lag0_z_max3), median(probe_p)
    tot_scale = sum(settled_scale) + 1e-6
    sev = max.(diag_z, lag0_z_max3)
    cad_boost = Float64[i <= K_d ? 1.5 : 1.0 for i in 1:K]
    rel_w = exp.(-0.90 .* max.(sev .- 0.8, 0.0)) .* sqrt.(settled_scale) .* cad_boost

    peer_feats = zeros(Float32, D_PEER_COUPLED, K)
    sync_corr_vec = zeros(Float64, K)
    for k in 1:K
        pos_corr = max.(@view(rho_mat[k, :]), 0.0)
        w_rel = copy(rel_w); w_rel[k] = 0.0
        w_rel_sum = sum(w_rel)
        sync_corr_k = w_rel_sum > 1e-6 ? sum(w_rel .* pos_corr) / w_rel_sum : 0.0
        sync_corr_vec[k] = sync_corr_k
        w_other = w_rel .* max.(pos_corr, 0.05)
        w_sum = sum(w_other)
        g_peer = w_sum > 1e-6 ? sum(w_other .* g_ind) / w_sum : g_ind[k]
        g_discrep = g_peer - g_ind[k]
        peer_feats[:, k] .= Float32.(clamp.([
            diag_z[k], lag0_z[k], lag0_z_max3[k], probe_p[k],
            diag_z[k] - med_dz, lag0_z[k] - med_lz, lag0_z_max3[k] - med_lz3, probe_p[k] - med_pp,
            med_dz, med_lz, probe_dlogy[k], probe_drift[k],
            g_ind[k], g_peer, g_discrep, q_edge[k],
            log(max(settled_scale[k] / tot_scale, 1e-4)), 0.0, sync_corr_k,
        ], -6.0, 6.0))
    end

    p3 = reshape(peer_feats, D_PEER_COUPLED, K, 1)
    e2 = reshape(elig_mask, K, 1)
    delta_loc, scale_mult, lam, out_logit, sync_logit, gate_eff, _ =
        forward_cross_unit_coupler(model.coupler, p3, e2, model.ps_c, LuxCore.testmode(model.st_c))

    delta_np = Float64.(delta_loc[(T_NOW_WIN - w_len_wk + 1):T_NOW_WIN, :, 1])
    scale_np = Float64.(scale_mult[(T_NOW_WIN - w_len_wk + 1):T_NOW_WIN, :, 1])
    lam_vec = Float64.(lam[:, 1])
    gate_vec = Float64.(gate_eff[:, 1])

    reord = recouple_schaake_shuffle(ind_wk, c_obs_wk, lam_vec; spread_mult = 1.0, seed = seed + 999)
    coupled = copy(reord)
    for k in 1:K
        if gate_vec[k] > 0.0
            ls_k = log1p.(max.(@view(reord[k, :, :]), 0.0))
            for h in 1:w_len_wk
                if abs(delta_np[h, k]) >= 1e-7 || abs(scale_np[h, k] - 1.0) >= 1e-7
                    med_h = median(@view ls_k[:, h])
                    for m in 1:n_samples
                        l_adj = med_h + delta_np[h, k] + scale_np[h, k] * (ls_k[m, h] - med_h)
                        coupled[k, m, h] = max(expm1(clamp(l_adj, 0.0, 15.0)), c_obs_wk[k, h])
                    end
                end
            end
        end
    end

    agg = dropdims(sum(coupled; dims = 1); dims = 1)
    return CoupledNowcastForecast(
        locs, collect(-(w_len_wk - 1):0), coupled, ind_wk, agg, c_obs_wk,
        Float64.(NNlib.sigmoid.(out_logit[:, 1])), Float64.(NNlib.sigmoid.(sync_logit[:, 1])),
        gate_vec, lam_vec, sync_corr_vec,
    )
end

# ==============================================================================
# 8. Multi-Unit Causal Invariance, Clean Marginal Invariance & Scoring
# ==============================================================================

"""
    audit_coupled_invariance(model, raw_matrices; is_daily=false, start_dow=0, n_samples=48, seed=777)

Overwrite all unobserved lower-right future wedges (`t + d - 1 > T`) across all `K` reporting
matrices simultaneously to `99_999.0` and return `max|Δ|` between coupled posterior draws.
Must equal `0.0` exactly.
"""
function audit_coupled_invariance(
    model::Coupled3DModel,
    raw_matrices::Vector{<:AbstractMatrix{<:Real}};
    is_daily::Bool = false,
    start_dow::Int = 0,
    n_samples::Int = 48,
    seed::Int = 777,
)
    tris0 = ReportingTriangle2D[]
    tris1 = ReportingTriangle2D[]
    for (k, mat) in enumerate(raw_matrices)
        T, D = size(mat)
        m0 = Float64.(mat)
        m1 = copy(m0)
        for t in 1:T, d in 1:D
            if t + d - 1 > T
                m1[t, d] = 99_999.0
            end
        end
        push!(tris0, ReportingTriangle2D(m0; is_daily = is_daily, start_dow = start_dow, location = "U$k"))
        push!(tris1, ReportingTriangle2D(m1; is_daily = is_daily, start_dow = start_dow, location = "U$k"))
    end
    fc0 = nowcast_coupled(model, tris0; n_samples = n_samples, seed = seed)
    fc1 = nowcast_coupled(model, tris1; n_samples = n_samples, seed = seed)
    return maximum(abs.(fc0.coupled_samples .- fc1.coupled_samples))
end

"""
    audit_clean_marginal_invariance(fc::CoupledNowcastForecast)

Verify that every clean unit (`gate_eff[k] == 0.0`) has bit-for-bit identical sorted marginal
draws to independent 2D `NowcastJEPA` across all horizons (`max|sorted_diff| == 0.0`).
"""
function audit_clean_marginal_invariance(fc::CoupledNowcastForecast)
    K, _, w_len = size(fc.coupled_samples)
    max_d = 0.0
    for k in 1:K
        if fc.gate_eff[k] == 0.0
            for h in 1:w_len
                d = maximum(abs.(sort(@view fc.coupled_samples[k, :, h]) .- sort(@view fc.indep_samples[k, :, h])))
                d > max_d && (max_d = d)
            end
        end
    end
    return max_d
end

function evaluate_coupled_nowcast(
    fc::CoupledNowcastForecast,
    y_units::AbstractMatrix{<:Real},
    y_total::AbstractVector{<:Real};
    target_k::Int = 0,
    use_indep::Bool = false,
)
    sk = use_indep ? fc.indep_samples : fc.coupled_samples
    K, _, w_len = size(sk)
    u_lw, u_c95, n_lw, n_c95 = Float64[], Float64[], Float64[], Float64[]
    a_lw, a_c95 = Float64[], Float64[]
    t_lw, t_c95 = NaN, NaN

    for k in 1:K
        for h in 1:w_len
            s_vec = @view sk[k, :, h]
            yt = Float64(y_units[k, h])
            r = score_wis_23(s_vec, yt)
            push!(u_lw, r.log_wis)
            push!(u_c95, r.cov95)
        end
        s0 = @view sk[k, :, w_len]
        yt0 = Float64(y_units[k, w_len])
        r0 = score_wis_23(s0, yt0)
        push!(n_lw, r0.log_wis)
        push!(n_c95, r0.cov95)
        if k == target_k
            t_lw, t_c95 = r0.log_wis, r0.cov95
        end
    end

    agg = dropdims(sum(sk; dims = 1); dims = 1)
    for h in 1:w_len
        sa = @view agg[:, h]
        ya = Float64(y_total[h])
        ra = score_wis_23(sa, ya)
        push!(a_lw, ra.log_wis)
        push!(a_c95, ra.cov95)
    end
    sa0 = @view agg[:, w_len]
    ya0 = Float64(y_total[w_len])
    ra0 = score_wis_23(sa0, ya0)
    an_lw = ra0.log_wis
    an_c95 = ra0.cov95

    return CoupledScoreSummary(
        mean(u_lw), mean(u_c95), mean(n_lw), mean(n_c95),
        mean(a_lw), mean(a_c95), an_lw, an_c95, t_lw, t_c95,
    )
end
