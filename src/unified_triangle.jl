"""Unified Nowcast-to-Forecast (`UnifiedForecastModel` + Prospective `JEPA-TTT`) and
Action-Conditioned Reporting-Triangle Counterfactuals (`TriangleActionModel`) in Pure Julia (`Lux.jl`).

Ports Experiments 30 & 31 directly on top of a frozen 2D Axial [`NowcastJEPAModel`](@ref):
  1. **Unified Nowcast-to-Forecast:** Seamless probabilistic trajectories across `h <= 0` (nowcast)
     and `h = 1..4` (multi-horizon heavy-tail Student-t forecast) anchored on each `h = 0` posterior
     draw, with strictly causal matured-only prospective Test-Time Adaptation (`ProspectiveTTTState`).
  2. **Action-Conditioned Reporting-Triangle Counterfactuals:** AdaLN-Zero action-conditioned rollout
     (`TriangleActionHeadLux`, exact structural zero-treatment constraint `ITE(0) === 0`) trained on
     paired CRN counterfactual reporting triangles (`NPI`, lagged `Vaccination`, `Testing+Isolation`
     ascertainment paradox, and `Reporting-Capacity` boost), composable with [`nowcast_gated`](@ref).
"""

const H_UNI_FC = 4
const TRI_ACT_DIM = 4

# ==============================================================================
# 1. Unified Nowcast-to-Forecast Head & Prospective JEPA-TTT
# ==============================================================================

struct UnifiedForecastHeadLux{N,DM,DS} <: LuxCore.AbstractLuxContainerLayer{(:net, :delta_mean, :delta_scale)}
    d_in::Int
    hidden::Int
    h_fc::Int
    net::N
    delta_mean::DM
    delta_scale::DS
end

function UnifiedForecastHeadLux(; d_model::Int = 48, d_latent_u::Int = 10, hidden::Int = 64, h_fc::Int = H_UNI_FC)
    d_in = 2 * d_model + d_latent_u + 7
    return UnifiedForecastHeadLux(
        d_in, hidden, h_fc,
        Chain(Dense(d_in => hidden), LayerNorm((hidden,); dims = 1), gelu_erf, Dense(hidden => hidden, gelu_erf)),
        Dense(hidden => h_fc),
        Dense(hidden => h_fc),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::UnifiedForecastHeadLux)
    return (
        net = LuxCore.initialparameters(rng, m.net),
        delta_mean = (weight = zeros(Float32, m.h_fc, m.hidden), bias = zeros(Float32, m.h_fc)),
        delta_scale = LuxCore.initialparameters(rng, m.delta_scale),
        rho_logit = Float32[0.30f0, 0.50f0],
        df_raw = Float32[0.55f0, 0.55f0],
    )
end

LuxCore.initialstates(rng::AbstractRNG, m::UnifiedForecastHeadLux) = (
    net = LuxCore.initialstates(rng, m.net),
    delta_mean = LuxCore.initialstates(rng, m.delta_mean),
    delta_scale = LuxCore.initialstates(rng, m.delta_scale),
)

function _uni_get_rho(ps, is_daily)
    rhos = 0.15f0 .+ 0.70f0 .* NNlib.sigmoid.(ps.rho_logit)
    return (1.0f0 .- is_daily) .* rhos[1] .+ is_daily .* rhos[2]
end

function _uni_get_df(ps, is_daily)
    dfs = 3.2f0 .+ NNlib.softplus.(ps.df_raw) .* 3.5f0
    return (1.0f0 .- is_daily) .* dfs[1] .+ is_daily .* dfs[2]
end

function _extract_causal_trend_feats(f)
    cm = log1p.(max.(Float64.(f.c_mack_dow), 0.0))
    T = length(cm)
    g1 = cm[T] - cm[max(1, T - 1)]
    g3 = (cm[T] - cm[max(1, T - 3)]) / 3.0
    g7 = (cm[T] - cm[max(1, T - 7)]) / 7.0
    acc = g1 - (cm[max(1, T - 1)] - cm[max(1, T - 2)])
    sl = @view cm[max(1, T - 9):T]
    vol = length(sl) >= 2 ? std(diff(sl); corrected = false) : 0.15
    q_edge = Float64(f.q_obs[T])
    return Float32.(clamp.([g1, g3, g7, acc, vol, q_edge], -3.0, 3.0))
end

function forward_unified_forecast(
    head::UnifiedForecastHeadLux,
    z_ctx,      # (D, T, B)
    u_paths,    # (Du, M, B)
    t_feats,    # (6, B)
    is_daily,   # (B,)
    ps,
    st,
)
    D, _, B = size(z_ctx)
    Du, M, _ = size(u_paths)
    z_last = repeat(reshape(@view(z_ctx[:, end, :]), D, 1, B), 1, M, 1)
    z_mean = repeat(mean(z_ctx; dims = 2), 1, M, 1)
    tf = repeat(reshape(t_feats, 6, 1, B), 1, M, 1)
    idf = repeat(reshape(is_daily, 1, 1, B), 1, M, 1)

    inp = reshape(cat(z_last, z_mean, u_paths, tf, idf; dims = 1), head.d_in, M * B)
    h, st_n = head.net(inp, ps.net, st.net)
    md, st_m = head.delta_mean(h, ps.delta_mean, st.delta_mean)
    sd, st_s = head.delta_scale(h, ps.delta_scale, st.delta_scale)

    mu_d = reshape(0.55f0 .* tanh.(md), head.h_fc, M, B)
    sig_d = reshape(NNlib.softplus.(sd) .* 0.25f0 .+ 0.04f0, head.h_fc, M, B)
    return mu_d, sig_d, (net = st_n, delta_mean = st_m, delta_scale = st_s)
end

struct UnifiedForecastModel
    nowcast_model::NowcastJEPAModel
    fc_head::UnifiedForecastHeadLux
    ps_fc::Any
    st_fc::Any
    history::Vector{Float64}
end

struct UnifiedTrajectoryForecast
    location::String
    horizons::Vector{Int}
    nowcast_samples::Matrix{Float64}    # (M, d_act - 1)
    forecast_samples::Matrix{Float64}   # (M, H_UNI_FC)
    joint_samples::Matrix{Float64}      # (M, d_act - 1 + H_UNI_FC)
    observed_trunc::Vector{Float64}
    is_daily::Bool
end

"""
    ProspectiveTTTState(h_fc=H_UNI_FC; damping=6.0)

Strictly causal, leakage-free prospective Test-Time Adaptation buffer. Past zero-shot forecast
records `(origin_idx, log_med, log_sd, log_true)` are ONLY used at `cur_idx` once matured
(`origin_idx + h + d_act <= cur_idx`).
"""
mutable struct ProspectiveTTTState
    h_fc::Int
    damping::Float64
    records::Vector{Tuple{Int,Vector{Float64},Vector{Float64},Vector{Float64}}}
end

ProspectiveTTTState(h_fc::Int = H_UNI_FC; damping::Float64 = 6.0) =
    ProspectiveTTTState(h_fc, damping, Tuple{Int,Vector{Float64},Vector{Float64},Vector{Float64}}[])

function prospective_ttt_params(ttt::ProspectiveTTTState, cur_idx::Int, d_act::Int)
    bias_h = zeros(Float64, ttt.h_fc)
    scale_h = ones(Float64, ttt.h_fc)
    for h in 1:ttt.h_fc
        errs, z_abs = Float64[], Float64[]
        for (m_idx, lmed, lsd, ltru) in ttt.records
            if m_idx + h + d_act <= cur_idx
                push!(errs, ltru[h] - lmed[h])
                push!(z_abs, abs(ltru[h] - lmed[h]) / max(lsd[h], 0.08))
            end
        end
        if length(errs) >= 3
            w_n = length(errs) / (length(errs) + ttt.damping)
            bias_h[h] = clamp(w_n * median(errs), -0.35, 0.35)
            emp_ratio = median(z_abs) / 0.6745
            scale_h[h] = clamp(1.0 + w_n * (emp_ratio - 1.0), 0.72, 1.85)
        end
    end
    return bias_h, scale_h
end

function update_prospective_ttt!(
    ttt::ProspectiveTTTState,
    origin_idx::Int,
    fc_samples::AbstractMatrix{<:Real},
    y_true_fc::AbstractVector{<:Real},
)
    l_s = log1p.(max.(Float64.(fc_samples), 0.0))
    lmed = Float64[median(@view l_s[:, h]) for h in 1:ttt.h_fc]
    lsd = Float64[max(std(@view l_s[:, h]; corrected = false), 0.08) for h in 1:ttt.h_fc]
    ltru = Float64[log1p(max(Float64(y_true_fc[h]), 0.0)) for h in 1:ttt.h_fc]
    push!(ttt.records, (origin_idx, lmed, lsd, ltru))
    return ttt
end

function simulate_unified_nowcast_forecast_dataset(
    n_samples::Int = 256;
    dynamics_priors::AbstractVector{<:AbstractDynamicsPrior} = default_dynamics_priors(),
    reporting_prior::AbstractReportingPrior = CompositionalReportingPrior(),
    daily_prob::Float64 = 0.45,
    h_fc::Int = H_UNI_FC,
    seed::Int = 2027,
)
    rng = MersenneTwister(seed)
    Xc = zeros(Float32, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, n_samples)
    Xr = zeros(Float32, N_ROW_FEATS, T_CTX_NC, n_samples)
    Om = zeros(Float32, D_MAX_NC, T_CTX_NC, n_samples)
    Vd = zeros(Float32, D_MAX_NC, n_samples)
    Tf = zeros(Float32, 6, n_samples)
    Y0 = zeros(Float32, n_samples)
    Y_fc = zeros(Float32, h_fc, n_samples)
    Id = zeros(Float32, n_samples)

    for i in 1:n_samples
        is_d = rand(rng) < daily_prob
        d_act = is_d ? rand(rng, (10, 12, 14)) : rand(rng, (4, 5, 6, 8))
        scale = is_d ? exp(log(15.0) + rand(rng) * (log(6000.0) - log(15.0))) : exp(log(10.0) + rand(rng) * (log(15000.0) - log(10.0)))
        sdow = is_d ? rand(rng, 0:6) : 0
        dp = dynamics_priors[rand(rng, 1:length(dynamics_priors))]
        y_raw = sample_incidence(dp, rng, T_CTX_NC + h_fc + 4, scale, is_d)
        N_full, meta = apply_reporting_prior(reporting_prior, rng, y_raw, d_act; is_daily = is_d, start_dow = sdow)

        ctx_end = 4 + T_CTX_NC
        N_win = copy(@view N_full[5:ctx_end, :])
        tri = ReportingTriangle2D(N_win; is_daily = is_d, start_dow = mod(sdow + 4, 7))
        f = build_nowcast_features(tri; include_diag = false)

        Xc[:, :, :, i] .= f.x_cell
        Xr[:, :, i] .= f.x_row
        Om[:, :, i] .= f.obs_mask
        Vd[:, i] .= f.valid_d
        Tf[:, i] .= _extract_causal_trend_feats(f)
        Y0[i] = Float32(meta.y_settled[ctx_end])
        Y_fc[:, i] .= Float32.(meta.y_settled[(ctx_end + 1):(ctx_end + h_fc)])
        Id[i] = is_d ? 1.0f0 : 0.0f0
    end
    return (x_cell = Xc, x_row = Xr, obs_mask = Om, valid_d = Vd, trend_feats = Tf, y0 = Y0, y_fc = Y_fc, is_daily = Id)
end

function fit_unified_forecast(
    nc_model::NowcastJEPAModel,
    ds;
    hidden::Int = 64,
    epochs::Int = 14,
    batch_size::Int = 32,
    n_train_paths::Int = 12,
    lr::Float64 = 2.0e-3,
    seed::Int = 42,
)
    rng = MersenneTwister(seed)
    N = size(ds.x_cell, 4)
    h_fc = size(ds.y_fc, 1)

    # Precompute frozen world-model latents once
    zc_all, mup_all, lvp_all = encode_nowcast_and_prior(
        nc_model.backbone, ds.x_cell, ds.x_row, ds.obs_mask, ds.valid_d,
        nc_model.ps_backbone, nc_model.st_backbone,
    )

    fc_head = UnifiedForecastHeadLux(; d_model = nc_model.config.d_model, d_latent_u = nc_model.config.d_latent_u, hidden = hidden, h_fc = h_fc)
    ps_fc = ComponentArray(LuxCore.initialparameters(rng, fc_head))
    st_fc = LuxCore.initialstates(rng, fc_head)
    opt_st = Optimisers.setup(Optimisers.AdamW(Float32(lr), (0.9f0, 0.999f0), 1.0f-4), ps_fc)

    half = max(1, div(n_train_paths, 2))
    M = 2 * half
    qs = Float32[0.05f0, 0.10f0, 0.25f0, 0.50f0, 0.75f0, 0.90f0, 0.95f0]
    hist = Float64[]

    for ep in 1:epochs
        perm = randperm(rng, N)
        ep_l = Float64[]
        for s in 1:batch_size:N
            e = min(s + batch_size - 1, N)
            idx = perm[s:e]
            bs = length(idx)
            bs < 2 && continue

            zcb = zc_all[:, :, idx]
            mub = mup_all[:, idx]
            lvb = lvp_all[:, idx]
            tfb = ds.trend_feats[:, idx]
            y0b = ds.y0[idx]
            yfcb = ds.y_fc[:, idx]
            idb = ds.is_daily[idx]

            eu = _interleave_antithetic(randn(rng, Float32, nc_model.config.d_latent_u, half, bs))
            u_s = reshape(mub, nc_model.config.d_latent_u, 1, bs) .+ reshape(exp.(0.5f0 .* lvb), nc_model.config.d_latent_u, 1, bs) .* eu
            z_raw = _interleave_antithetic(randn(rng, Float32, h_fc, half, bs))
            t_sc = _sample_nc_t_scale(rng, _uni_get_df(ps_fc, idb), half)[1:h_fc, :, :]
            l0_noisy = reshape(log1p.(max.(y0b, 0.0f0)), 1, 1, bs) .+ 0.12f0 .* randn(rng, Float32, 1, M, bs)
            l_true = log1p.(max.(yfcb, 0.0f0))

            (lv, st_fc), back = Zygote.pullback(ps_fc) do p
                mu_d, sig_d, st_n = forward_unified_forecast(fc_head, zcb, u_s, tfb, idb, p, st_fc)
                rho = _uni_get_rho(p, idb)
                eps = _nc_correlated_eps(z_raw, rho, t_sc)
                log_p = clamp.(l0_noisy .+ cumsum(mu_d .+ sig_d .* eps; dims = 1), 0.0f0, 15.0f0)  # (h_fc, M, bs)

                # Pinball + Energy loss across forecast horizons
                lt3 = reshape(l_true, h_fc, 1, bs)
                d_obs = mean(sqrt.(sum((log_p .- lt3) .^ 2; dims = 1) .+ 1.0f-5))
                p1 = reshape(log_p, h_fc, M, 1, bs)
                p2 = reshape(log_p, h_fc, 1, M, bs)
                d_pair = mean(sqrt.(sum((p1 .- p2) .^ 2; dims = 1) .+ 1.0f-5))
                l_es = d_obs - 0.5f0 * d_pair

                # Mean absolute + asymmetric tail spread calibration via CRPS proxy
                l_pin = mean(abs.(log_p .- lt3)) - 0.5f0 * mean(abs.(p1 .- p2))
                return 2.0f0 * l_pin + 0.5f0 * l_es, st_n
            end
            gs = first(back((1.0f0, nothing)))
            opt_st, ps_fc = Optimisers.update!(opt_st, ps_fc, gs)
            push!(ep_l, Float64(lv))
        end
        push!(hist, isempty(ep_l) ? 0.0 : mean(ep_l))
    end
    return UnifiedForecastModel(nc_model, fc_head, ps_fc, LuxCore.testmode(st_fc), hist)
end

"""
    nowcast_and_forecast(umodel::UnifiedForecastModel, tri::ReportingTriangle2D;
                         gated=false, gate_config=LatentSurpriseGateConfig(),
                         ttt=nothing, cur_idx=0, n_samples=200, seed=42) -> UnifiedTrajectoryForecast

Generate coherent joint trajectories spanning right-truncated nowcast horizons (`h <= 0`) and
multi-step forecast horizons (`h = 1..H_UNI_FC`), seamlessly anchored on each `h = 0` posterior draw.
"""
function nowcast_and_forecast(
    umodel::UnifiedForecastModel,
    tri::ReportingTriangle2D;
    gated::Bool = false,
    gate_config::LatentSurpriseGateConfig = LatentSurpriseGateConfig(),
    ttt::Union{Nothing,ProspectiveTTTState} = nothing,
    cur_idx::Int = 0,
    n_samples::Int = 200,
    seed::Int = 42,
)
    nc_fc = if gated
        first(nowcast_gated(umodel.nowcast_model, tri; config = gate_config, n_samples = n_samples, seed = seed))
    else
        nowcast(umodel.nowcast_model, tri; n_samples = n_samples, seed = seed)
    end

    rng = MersenneTwister(seed + 77)
    bb = umodel.nowcast_model.backbone
    f = build_nowcast_features(tri; include_diag = umodel.nowcast_model.config.include_diag)
    xc4 = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
    xr3 = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
    om3 = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
    vd2 = reshape(f.valid_d, D_MAX_NC, 1)
    tf2 = reshape(_extract_causal_trend_feats(f), 6, 1)
    id1 = Float32[f.is_daily]

    zc, mup, lvp, _ = encode_nowcast_and_prior(bb, xc4, xr3, om3, vd2, umodel.nowcast_model.ps_backbone, umodel.nowcast_model.st_backbone)
    half = max(1, cld(n_samples, 2))
    eu = _interleave_antithetic(randn(rng, Float32, umodel.nowcast_model.config.d_latent_u, half, 1))
    u_s = reshape(mup, umodel.nowcast_model.config.d_latent_u, 1, 1) .+ reshape(exp.(0.5f0 .* lvp), umodel.nowcast_model.config.d_latent_u, 1, 1) .* eu

    mu_d, sig_d, _ = forward_unified_forecast(umodel.fc_head, zc, u_s, tf2, id1, umodel.ps_fc, umodel.st_fc)
    h_fc = umodel.fc_head.h_fc
    z_raw = _interleave_antithetic(randn(rng, Float32, h_fc, half, 1))
    t_sc = _sample_nc_t_scale(rng, _uni_get_df(umodel.ps_fc, id1), half)[1:h_fc, :, :]
    eps = _nc_correlated_eps(z_raw, _uni_get_rho(umodel.ps_fc, id1), t_sc)

    deltas = Float64.(permutedims((mu_d .+ sig_d .* eps)[:, 1:n_samples, 1], (2, 1)))  # (n_samples, h_fc)
    ly0 = log1p.(max.(nc_fc.samples[:, end], 0.0))
    log_fc = ly0 .+ cumsum(deltas; dims = 2)

    if !isnothing(ttt)
        bias_h, scale_h = prospective_ttt_params(ttt, cur_idx, tri.d_act)
        for h in 1:h_fc
            med = median(@view log_fc[:, h])
            log_fc[:, h] .= (med + bias_h[h]) .+ (@view(log_fc[:, h]) .- med) .* scale_h[h]
        end
    end

    fc_samples = expm1.(clamp.(log_fc, 0.0, 15.0))
    joint = hcat(nc_fc.samples, fc_samples)
    hs = vcat(nc_fc.horizons, collect(1:h_fc))
    return UnifiedTrajectoryForecast(tri.location, hs, nc_fc.samples, fc_samples, joint, nc_fc.observed_trunc, tri.is_daily)
end

function audit_unified_invariance(
    umodel::UnifiedForecastModel,
    full_triangle::AbstractMatrix{<:Real};
    is_daily::Bool = false,
    start_dow::Int = 0,
    gated::Bool = false,
    perturb::Float64 = 99999.0,
    seed::Int = 999,
)
    T, d_act = size(full_triangle)
    mat_a = Float64.(full_triangle)
    mat_b = copy(mat_a)
    for t in 1:T, d in 1:d_act
        t + d - 1 > T && (mat_b[t, d] += perturb)
    end
    fa = nowcast_and_forecast(umodel, ReportingTriangle2D(mat_a; is_daily = is_daily, start_dow = start_dow); gated = gated, n_samples = 64, seed = seed)
    fb = nowcast_and_forecast(umodel, ReportingTriangle2D(mat_b; is_daily = is_daily, start_dow = start_dow); gated = gated, n_samples = 64, seed = seed)
    return maximum(abs.(fa.joint_samples .- fb.joint_samples))
end

# ==============================================================================
# 2. Action-Conditioned Reporting-Triangle Counterfactuals (`TriangleActionModel`)
# ==============================================================================

struct TriangleActionHeadLux{IP,AE,M1,M2,BM,BS,IM} <: LuxCore.AbstractLuxContainerLayer{(:in_proj, :act_enc, :mod1, :mlp1, :base_mean, :base_scale, :ite_mean)}
    d_in::Int
    d_hid::Int
    h_act::Int
    act_dim::Int
    in_proj::IP
    act_enc::AE
    mod1::M1
    mlp1::M2
    base_mean::BM
    base_scale::BS
    ite_mean::IM
end

function TriangleActionHeadLux(; d_in::Int, d_hid::Int = 64, h_act::Int = H_UNI_FC, act_dim::Int = TRI_ACT_DIM)
    return TriangleActionHeadLux(
        d_in, d_hid, h_act, act_dim,
        Chain(Dense(d_in => d_hid, gelu_erf), LayerNorm((d_hid,); dims = 1)),
        Chain(Dense(act_dim * h_act => d_hid, gelu_erf), Dense(d_hid => d_hid)),
        Dense(d_hid => 3 * d_hid),
        Chain(Dense(d_hid => d_hid, gelu_erf), Dense(d_hid => d_hid)),
        Dense(d_hid => h_act),
        Dense(d_hid => h_act),
        Dense(d_hid => h_act),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::TriangleActionHeadLux)
    return (
        in_proj = LuxCore.initialparameters(rng, m.in_proj),
        act_enc = LuxCore.initialparameters(rng, m.act_enc),
        mod1 = (weight = zeros(Float32, 3 * m.d_hid, m.d_hid), bias = zeros(Float32, 3 * m.d_hid)),
        mlp1 = LuxCore.initialparameters(rng, m.mlp1),
        base_mean = LuxCore.initialparameters(rng, m.base_mean),
        base_scale = LuxCore.initialparameters(rng, m.base_scale),
        ite_mean = (weight = zeros(Float32, m.h_act, m.d_hid), bias = zeros(Float32, m.h_act)),
    )
end

function _adaln_step(h, c, mod_layer, mlp_layer, ps_m, st_m, ps_f, st_f)
    D = size(h, 1)
    mc, st_m2 = mod_layer(c, ps_m, st_m)
    shift = @view mc[1:D, :]
    scale = @view mc[(D + 1):(2 * D), :]
    gate = @view mc[(2 * D + 1):(3 * D), :]
    mu = mean(h; dims = 1)
    sd = sqrt.(mean((h .- mu) .^ 2; dims = 1) .+ 1.0f-5)
    hn = ((h .- mu) ./ sd) .* (1.0f0 .+ scale) .+ shift
    out, st_f2 = mlp_layer(hn, ps_f, st_f)
    return h .+ gate .* out, st_m2, st_f2
end

function forward_triangle_action(
    head::TriangleActionHeadLux,
    ctx_feat,      # (d_in, M, B)
    action_plan,   # (act_dim, h_act, B)
    ps,
    st,
)
    _, M, B = size(ctx_feat)
    x2 = reshape(ctx_feat, head.d_in, M * B)
    h0, st_ip = head.in_proj(x2, ps.in_proj, st.in_proj)

    a_flat = reshape(repeat(reshape(action_plan, head.act_dim * head.h_act, 1, B), 1, M, 1), head.act_dim * head.h_act, M * B)
    a_zero = zeros(Float32, size(a_flat))

    c_0, st_a0 = head.act_enc(a_zero, ps.act_enc, st.act_enc)
    c_a, st_aa = head.act_enc(a_flat, ps.act_enc, st_a0)

    hb, st_m0, st_f0 = _adaln_step(h0, c_0, head.mod1, head.mlp1, ps.mod1, st.mod1, ps.mlp1, st.mlp1)
    ha, st_ma, st_fa = _adaln_step(h0, c_a, head.mod1, head.mlp1, ps.mod1, st_m0, ps.mlp1, st_f0)

    mb, st_bm = head.base_mean(hb, ps.base_mean, st.base_mean)
    sb, st_bs = head.base_scale(hb, ps.base_scale, st.base_scale)
    ib, st_i0 = head.ite_mean(hb, ps.ite_mean, st.ite_mean)
    ia, st_ia = head.ite_mean(ha, ps.ite_mean, st_i0)

    mu_b = reshape(0.65f0 .* tanh.(mb), head.h_act, M, B)
    sig = reshape(NNlib.softplus.(sb) .* 0.25f0 .+ 0.05f0, head.h_act, M, B)
    # Exact structural zero-treatment constraint: action_plan == 0 => ite === 0.0f0!
    ite = reshape(0.85f0 .* tanh.(ia .- ib), head.h_act, M, B)
    st_out = (in_proj = st_ip, act_enc = st_aa, mod1 = st_ma, mlp1 = st_fa, base_mean = st_bm, base_scale = st_bs, ite_mean = st_ia)
    return mu_b .+ ite, sig, ite, st_out
end

struct TriangleActionModel
    nowcast_model::NowcastJEPAModel
    action_head::TriangleActionHeadLux
    ps_act::Any
    st_act::Any
    history::Vector{Float64}
end

struct TriangleCounterfactualForecast
    location::String
    horizons::Vector{Int}
    samples_action::Matrix{Float64}     # (M, h_act)
    samples_baseline::Matrix{Float64}   # (M, h_act)
    ite_log_mean::Vector{Float64}       # (h_act,)
    action_plan::Matrix{Float64}        # (act_dim, h_act)
end

function _sample_nb_tri(rng::AbstractRNG, mu::Float64, k::Float64)
    mu <= 1e-8 && return 0.0
    r = max(k, 1e-3)
    p = clamp(r / (r + mu), 1e-6, 1.0 - 1e-6)
    return Float64(rand(rng, NegativeBinomial(r, p)))
end

function simulate_triangle_action_dataset(
    n_episodes::Int = 256;
    reporting_prior::AbstractReportingPrior = CompositionalReportingPrior(),
    h_act::Int = H_UNI_FC,
    seed::Int = 3101,
)
    rng = MersenneTwister(seed)
    Xc = zeros(Float32, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, n_episodes)
    Xr = zeros(Float32, N_ROW_FEATS, T_CTX_NC, n_episodes)
    Om = zeros(Float32, D_MAX_NC, T_CTX_NC, n_episodes)
    Vd = zeros(Float32, D_MAX_NC, n_episodes)
    Act = zeros(Float32, TRI_ACT_DIM, h_act, n_episodes)
    L_act = zeros(Float32, h_act, n_episodes)
    L_base = zeros(Float32, h_act, n_episodes)

    for i in 1:n_episodes
        d_act = rand(rng, (4, 5, 6))
        T_pre = T_CTX_NC + 4
        scale = exp(log(35.0) + rand(rng) * (log(3000.0) - log(35.0)))
        N_pop = max(scale * 45.0, 2500.0)
        S = N_pop * (0.50 + 0.35 * rand(rng))
        r0 = 1.15 + 1.15 * rand(rng)
        disp = 5.0 + 10.0 * rand(rng)
        p_asc0 = 0.45 + 0.35 * rand(rng)

        y_pre = zeros(Float64, T_pre)
        y_asc = zeros(Float64, T_pre)
        for t in 1:3
            y_pre[t] = _sample_nb_tri(rng, scale * (0.5 + 0.8 * rand(rng)), disp)
            y_asc[t] = Float64(rand(rng, Binomial(round(Int, y_pre[t]), p_asc0)))
            S = max(1.0, S - y_pre[t])
        end
        r_ar = 0.12 * randn(rng)
        for t in 4:T_pre
            r_ar = 0.78 * r_ar + 0.08 * randn(rng)
            lam = 0.62 * y_pre[t - 1] + 0.28 * y_pre[t - 2] + 0.10 * y_pre[t - 3]
            rt = max(0.35, r0 * (S / N_pop) * exp(clamp(r_ar, -0.55, 0.55)))
            mu = min(0.55 * S, rt * lam + 0.015 * scale)
            y_pre[t] = _sample_nb_tri(rng, mu, disp)
            y_asc[t] = Float64(rand(rng, Binomial(round(Int, y_pre[t]), p_asc0)))
            S = max(1.0, S - y_pre[t] + 0.008 * (N_pop - S))
        end

        plan = zeros(Float64, TRI_ACT_DIM, h_act)
        u = rand(rng)
        if u < 0.25
            # baseline
        elseif u < 0.50
            plan[1, :] .= 0.15 + 0.40 * rand(rng)   # NPI
        elseif u < 0.72
            plan[2, :] .= 0.15 + 0.45 * rand(rng)   # Vaccination (lagged)
        elseif u < 0.90
            plan[3, :] .= 0.15 + 0.45 * rand(rng)   # Testing + isolation paradox
        else
            plan[4, :] .= 0.20 + 0.60 * rand(rng)   # Reporting-capacity boost
        end

        sh_r = 0.07 .* randn(rng, h_act)
        sh_y = randn(rng, h_act)
        function _roll(pl)
            Sa, ra = S, r_ar
            hist = copy(y_pre[(end - 2):end])
            yf = zeros(Float64, h_act)
            v_imm = 0.0
            for h in 1:h_act
                ra = 0.78 * ra + sh_r[h]
                h >= 2 && (v_imm += 0.14 * pl[2, h - 1] * (Sa / N_pop))
                Se = max(1.0, Sa * max(0.25, 1.0 - v_imm))
                rt = max(0.20, r0 * (Se / N_pop) * max(0.25, 1.0 - 0.68 * pl[1, h]) * max(0.55, 1.0 - 0.34 * pl[3, h]) * exp(clamp(ra, -0.55, 0.55)))
                lam = 0.62 * hist[end] + 0.28 * hist[end - 1] + 0.10 * hist[end - 2]
                mu = min(0.55 * Se, rt * lam + 0.015 * scale)
                sd = sqrt(max(mu + mu^2 / disp, 1e-4))
                yt = max(0.0, round(mu + sd * sh_y[h]))
                yf[h] = yt
                Sa = max(1.0, Sa - yt + 0.008 * (N_pop - Sa))
                push!(hist, yt)
            end
            return yf
        end
        yb = _roll(zeros(Float64, TRI_ACT_DIM, h_act))
        ya = _roll(plan)

        N_full, _ = apply_reporting_prior(reporting_prior, rng, y_asc, d_act; is_daily = false)
        tri = ReportingTriangle2D(copy(@view N_full[(end - T_CTX_NC + 1):end, :]); is_daily = false)
        f = build_nowcast_features(tri; include_diag = false)

        l0 = log1p(max(y_pre[end], 0.0))
        Xc[:, :, :, i] .= f.x_cell
        Xr[:, :, i] .= f.x_row
        Om[:, :, i] .= f.obs_mask
        Vd[:, i] .= f.valid_d
        Act[:, :, i] .= Float32.(plan)
        L_act[:, i] .= Float32.(log1p.(ya) .- l0)
        L_base[:, i] .= Float32.(log1p.(yb) .- l0)
    end
    return (x_cell = Xc, x_row = Xr, obs_mask = Om, valid_d = Vd, action_plan = Act, l_act_rel = L_act, l_base_rel = L_base)
end

function fit_triangle_action(
    nc_model::NowcastJEPAModel,
    ds;
    d_hid::Int = 64,
    epochs::Int = 16,
    batch_size::Int = 32,
    n_train_paths::Int = 10,
    lr::Float64 = 2.2e-3,
    seed::Int = 42,
)
    rng = MersenneTwister(seed)
    N = size(ds.x_cell, 4)
    h_act = size(ds.action_plan, 2)

    zc_all, mup_all, lvp_all = encode_nowcast_and_prior(
        nc_model.backbone, ds.x_cell, ds.x_row, ds.obs_mask, ds.valid_d,
        nc_model.ps_backbone, nc_model.st_backbone,
    )
    D = nc_model.config.d_model
    Du = nc_model.config.d_latent_u
    d_in = 2 * D + Du

    head = TriangleActionHeadLux(; d_in = d_in, d_hid = d_hid, h_act = h_act, act_dim = TRI_ACT_DIM)
    ps_a = ComponentArray(LuxCore.initialparameters(rng, head))
    st_a = LuxCore.initialstates(rng, head)
    opt_st = Optimisers.setup(Optimisers.AdamW(Float32(lr), (0.9f0, 0.999f0), 1.0f-4), ps_a)

    half = max(1, div(n_train_paths, 2))
    M = 2 * half
    hist = Float64[]

    for ep in 1:epochs
        perm = randperm(rng, N)
        ep_l = Float64[]
        for s in 1:batch_size:N
            e = min(s + batch_size - 1, N)
            idx = perm[s:e]
            bs = length(idx)
            bs < 2 && continue

            z_last = repeat(reshape(@view(zc_all[:, end, idx]), D, 1, bs), 1, M, 1)
            z_mean = repeat(mean(@view(zc_all[:, :, idx]); dims = 2), 1, M, 1)
            eu = _interleave_antithetic(randn(rng, Float32, Du, half, bs))
            u_s = reshape(@view(mup_all[:, idx]), Du, 1, bs) .+ reshape(exp.(0.5f0 .* @view(lvp_all[:, idx])), Du, 1, bs) .* eu
            c_in = cat(z_last, z_mean, u_s; dims = 1)
            ab = ds.action_plan[:, :, idx]
            ya = ds.l_act_rel[:, idx]
            yb = ds.l_base_rel[:, idx]
            true_ite = ya .- yb
            eps = _interleave_antithetic(randn(rng, Float32, h_act, half, bs))

            (lv, st_a), back = Zygote.pullback(ps_a) do p
                mu_t, sig_t, ite_step, st_n = forward_triangle_action(head, c_in, ab, p, st_a)
                pred_cum = cumsum(mu_t .+ sig_t .* eps; dims = 1)
                ite_cum = dropdims(mean(cumsum(ite_step; dims = 1); dims = 2); dims = 2)

                ya3 = reshape(ya, h_act, 1, bs)
                p1 = reshape(pred_cum, h_act, M, 1, bs)
                p2 = reshape(pred_cum, h_act, 1, M, bs)
                l_crps = mean(abs.(pred_cum .- ya3)) - 0.5f0 * mean(abs.(p1 .- p2))
                l_ite = mean(abs.(ite_cum .- true_ite))
                return 2.0f0 * l_crps + 1.5f0 * l_ite, st_n
            end
            gs = first(back((1.0f0, nothing)))
            opt_st, ps_a = Optimisers.update!(opt_st, ps_a, gs)
            push!(ep_l, Float64(lv))
        end
        push!(hist, isempty(ep_l) ? 0.0 : mean(ep_l))
    end
    return TriangleActionModel(nc_model, head, ps_a, LuxCore.testmode(st_a), hist)
end

"""
    forecast_triangle_counterfactual(amodel::TriangleActionModel, tri::ReportingTriangle2D,
                                     action_plan::AbstractMatrix{<:Real};
                                     gated=false, gate_config=LatentSurpriseGateConfig(),
                                     n_samples=200, seed=42) -> TriangleCounterfactualForecast

Predict counterfactual trajectories under `action_plan` (`TRI_ACT_DIM × h_act`, rows =
`[NPI, Vaccination, Testing+Isolation, Reporting-Boost]`) alongside paired CRN status-quo
baseline trajectories (`do(a = 0)`), anchored seamlessly on the `h = 0` nowcast (optionally
protected by [`nowcast_gated`](@ref) during decision-day reporting outages).
"""
function forecast_triangle_counterfactual(
    amodel::TriangleActionModel,
    tri::ReportingTriangle2D,
    action_plan::AbstractMatrix{<:Real};
    gated::Bool = false,
    gate_config::LatentSurpriseGateConfig = LatentSurpriseGateConfig(),
    n_samples::Int = 200,
    seed::Int = 42,
)
    h_act = amodel.action_head.h_act
    size(action_plan) == (TRI_ACT_DIM, h_act) || throw(DimensionMismatch("Expected ($TRI_ACT_DIM, $h_act) action_plan"))

    nc_fc = if gated
        first(nowcast_gated(amodel.nowcast_model, tri; config = gate_config, n_samples = n_samples, seed = seed))
    else
        nowcast(amodel.nowcast_model, tri; n_samples = n_samples, seed = seed)
    end

    rng = MersenneTwister(seed + 55)
    bb = amodel.nowcast_model.backbone
    D = amodel.nowcast_model.config.d_model
    Du = amodel.nowcast_model.config.d_latent_u
    f = build_nowcast_features(tri; include_diag = amodel.nowcast_model.config.include_diag)

    xc4 = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
    xr3 = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
    om3 = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
    vd2 = reshape(f.valid_d, D_MAX_NC, 1)

    zc, mup, lvp, _ = encode_nowcast_and_prior(bb, xc4, xr3, om3, vd2, amodel.nowcast_model.ps_backbone, amodel.nowcast_model.st_backbone)
    half = max(1, cld(n_samples, 2))
    M = 2 * half
    eu = _interleave_antithetic(randn(rng, Float32, Du, half, 1))
    u_s = reshape(mup, Du, 1, 1) .+ reshape(exp.(0.5f0 .* lvp), Du, 1, 1) .* eu
    c_in = cat(repeat(reshape(@view(zc[:, end, :]), D, 1, 1), 1, M, 1), repeat(mean(zc; dims = 2), 1, M, 1), u_s; dims = 1)

    ab = reshape(Float32.(action_plan), TRI_ACT_DIM, h_act, 1)
    az = zeros(Float32, TRI_ACT_DIM, h_act, 1)
    mu_a, sig_a, ite_step, _ = forward_triangle_action(amodel.action_head, c_in, ab, amodel.ps_act, amodel.st_act)
    mu_0, sig_0, _, _ = forward_triangle_action(amodel.action_head, c_in, az, amodel.ps_act, amodel.st_act)

    # Shared CRN noise across action & baseline arms!
    eps = _interleave_antithetic(randn(rng, Float32, h_act, half, 1))
    da = Float64.(permutedims(cumsum(mu_a .+ sig_a .* eps; dims = 1)[:, 1:n_samples, 1], (2, 1)))
    d0 = Float64.(permutedims(cumsum(mu_0 .+ sig_0 .* eps; dims = 1)[:, 1:n_samples, 1], (2, 1)))
    ite_m = vec(Float64.(mean(cumsum(ite_step; dims = 1)[:, 1:n_samples, 1]; dims = 2)))

    ly0 = log1p.(max.(nc_fc.samples[:, end], 0.0))
    s_act = expm1.(clamp.(ly0 .+ da, 0.0, 15.0))
    s_base = expm1.(clamp.(ly0 .+ d0, 0.0, 15.0))
    return TriangleCounterfactualForecast(tri.location, collect(1:h_act), s_act, s_base, ite_m, Float64.(action_plan))
end
