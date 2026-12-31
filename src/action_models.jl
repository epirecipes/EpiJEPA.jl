"""Action-conditioned counterfactual `Lux.jl` world models (`ActionEpiJEPA`, `Residual-JEPA-Renewal`),
AdaLN-zero single-pass counterfactual autoregressive predictor (`AdaLNARPredictor`), calibrated
probabilistic counterfactual readout (`ScaleEquivariantActionReadout`), training, and scoring."""

# ==============================================================================
# 1. AdaLN-Zero Single-Pass Counterfactual Autoregressive Predictor
# ==============================================================================
"""
    AdaLNARPredictor(d_model, n_heads; dropout=0.1f0)

Two-phase action-conditioned world-model predictor:
  1. Cross-attention de-truncation of closed nowcast weeks (`h = -5..-1`), shared across plans,
  2. Single-pass batched counterfactual autoregressive rollout (`h = 0 -> +1 -> +2 -> +3`) across
     all `J` plans simultaneously, modulated via AdaLN-zero (`scale, shift, gate` zero-initialized)
     by planned weekly action `a_{j,s}`, cumulative vaccination, and static scale/level covariates.
"""
struct AdaLNARPredictor{D1,D2,NN,CN,AM,PN,DC,DG,DN} <: LuxCore.AbstractLuxContainerLayer{(
    :dec1, :dec2, :now_norm, :cond_net, :ada_mod, :pre_norm, :dyn_cell, :dyn_gate, :dyn_norm
)}
    d_model::Int
    dec1::D1
    dec2::D2
    now_norm::NN
    cond_net::CN
    ada_mod::AM
    pre_norm::PN
    dyn_cell::DC
    dyn_gate::DG
    dyn_norm::DN
end

function AdaLNARPredictor(d_model::Int, n_heads::Int; dropout::Float32 = 0.1f0)
    return AdaLNARPredictor(
        d_model,
        CrossAttentionBlockLux(d_model, n_heads; ffn_mult = 3, dropout = dropout),
        CrossAttentionBlockLux(d_model, n_heads; ffn_mult = 3, dropout = dropout),
        LayerNorm((d_model,); dims = 1),
        Chain(Dense(ACT_DIM + 1 + STATIC_DIM => d_model, NNlib.swish), Dense(d_model => d_model)),
        Dense(d_model => 3 * d_model),
        LayerNorm((d_model,); dims = 1, affine = false),
        Chain(
            Dense(4 * d_model => 2 * d_model),
            LayerNorm((2 * d_model,); dims = 1),
            gelu_erf,
            Dropout(dropout),
            Dense(2 * d_model => d_model),
        ),
        Dense(3 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::AdaLNARPredictor)
    return (
        dec1 = LuxCore.initialparameters(rng, m.dec1),
        dec2 = LuxCore.initialparameters(rng, m.dec2),
        now_norm = LuxCore.initialparameters(rng, m.now_norm),
        cond_net = LuxCore.initialparameters(rng, m.cond_net),
        ada_mod = (
            weight = zeros(Float32, 3 * m.d_model, m.d_model),
            bias = zeros(Float32, 3 * m.d_model),
        ),
        pre_norm = LuxCore.initialparameters(rng, m.pre_norm),
        dyn_cell = LuxCore.initialparameters(rng, m.dyn_cell),
        dyn_gate = LuxCore.initialparameters(rng, m.dyn_gate),
        dyn_norm = LuxCore.initialparameters(rng, m.dyn_norm),
        now_queries = randn(rng, Float32, m.d_model, 5) .* 0.04f0,
        step_emb = randn(rng, Float32, m.d_model, 4) .* 0.04f0,
    )
end

function _adaln_step(m::AdaLNARPredictor, z_prev1, z_prev2, ctx_j, a_s, cum_vax, stat_j, se, ps, st_cn, st_am, st_pn, st_dc, st_dg, st_dn)
    D = m.d_model
    c_emb, st_cn = m.cond_net(vcat(a_s, cum_vax, stat_j), ps.cond_net, st_cn)
    ada, st_am = m.ada_mod(NNlib.swish.(c_emb), ps.ada_mod, st_am)
    shift = ada[1:D, :]
    scale = ada[(D + 1):(2 * D), :]
    alpha_a = ada[(2 * D + 1):(3 * D), :]

    zp_n, st_pn = m.pre_norm(z_prev1, ps.pre_norm, st_pn)
    z_mod = zp_n .* (1.0f0 .+ scale) .+ shift
    dz, st_dc = m.dyn_cell(vcat(z_mod, z_prev1 .- z_prev2, ctx_j, se), ps.dyn_cell, st_dc)
    g, st_dg = m.dyn_gate(vcat(z_mod, ctx_j, se), ps.dyn_gate, st_dg)
    z_next, st_dn = m.dyn_norm(z_prev1 .+ (g .+ alpha_a) .* dz, ps.dyn_norm, st_dn)
    return z_next, st_cn, st_am, st_pn, st_dc, st_dg, st_dn
end

function (m::AdaLNARPredictor)((z_ctx, act_plans, static_cov), ps, st)
    # z_ctx: (D, 16, N), act_plans: (4, 4, J, N), static_cov: (4, N) -> returns (D, 9, J, N)
    D, _, N = size(z_ctx)
    J = size(act_plans, 3)
    NJ = J * N

    q0 = repeat(reshape(ps.now_queries, D, 5, 1), 1, 1, N)
    q1, st_d1 = m.dec1((q0, z_ctx), ps.dec1, st.dec1)
    q2, st_d2 = m.dec2((q1, z_ctx), ps.dec2, st.dec2)
    z_now, st_nn = m.now_norm(q2, ps.now_norm, st.now_norm)  # (D, 5, N)

    ctx_sum = 0.5f0 .* z_ctx[:, end, :] .+ 0.5f0 .* dropdims(mean(z_ctx; dims = 2); dims = 2)  # (D, N)

    # Broadcast cleanly across J plans (J varies faster than N in column-major (J, N))
    z_now_j = reshape(repeat(reshape(z_now, D, 5, 1, N), 1, 1, J, 1), D, 5, NJ)
    ctx_j = reshape(repeat(reshape(ctx_sum, D, 1, N), 1, J, 1), D, NJ)
    stat_j = reshape(repeat(reshape(static_cov, STATIC_DIM, 1, N), 1, J, 1), STATIC_DIM, NJ)
    ap_j = reshape(act_plans, ACT_DIM, 4, NJ)

    z_p2 = z_now_j[:, 4, :]
    z_p1 = z_now_j[:, 5, :]

    st_cn, st_am, st_pn = st.cond_net, st.ada_mod, st.pre_norm
    st_dc, st_dg, st_dn = st.dyn_cell, st.dyn_gate, st.dyn_norm

    a1 = ap_j[:, 1, :]; cv1 = a1[2:2, :]
    se1 = repeat(reshape(ps.step_emb[:, 1], D, 1), 1, NJ)
    z_f1, st_cn, st_am, st_pn, st_dc, st_dg, st_dn = _adaln_step(m, z_p1, z_p2, ctx_j, a1, cv1, stat_j, se1, ps, st_cn, st_am, st_pn, st_dc, st_dg, st_dn)

    a2 = ap_j[:, 2, :]; cv2 = cv1 .+ a2[2:2, :]
    se2 = repeat(reshape(ps.step_emb[:, 2], D, 1), 1, NJ)
    z_f2, st_cn, st_am, st_pn, st_dc, st_dg, st_dn = _adaln_step(m, z_f1, z_p1, ctx_j, a2, cv2, stat_j, se2, ps, st_cn, st_am, st_pn, st_dc, st_dg, st_dn)

    a3 = ap_j[:, 3, :]; cv3 = cv2 .+ a3[2:2, :]
    se3 = repeat(reshape(ps.step_emb[:, 3], D, 1), 1, NJ)
    z_f3, st_cn, st_am, st_pn, st_dc, st_dg, st_dn = _adaln_step(m, z_f2, z_f1, ctx_j, a3, cv3, stat_j, se3, ps, st_cn, st_am, st_pn, st_dc, st_dg, st_dn)

    a4 = ap_j[:, 4, :]; cv4 = cv3 .+ a4[2:2, :]
    se4 = repeat(reshape(ps.step_emb[:, 4], D, 1), 1, NJ)
    z_f4, st_cn, st_am, st_pn, st_dc, st_dg, st_dn = _adaln_step(m, z_f3, z_f2, ctx_j, a4, cv4, stat_j, se4, ps, st_cn, st_am, st_pn, st_dc, st_dg, st_dn)

    z_fc = cat(reshape(z_f1, D, 1, NJ), reshape(z_f2, D, 1, NJ), reshape(z_f3, D, 1, NJ), reshape(z_f4, D, 1, NJ); dims = 2)
    z_all = reshape(cat(z_now_j, z_fc; dims = 2), D, N_HORIZONS, J, N)
    st_new = (dec1 = st_d1, dec2 = st_d2, now_norm = st_nn, cond_net = st_cn, ada_mod = st_am, pre_norm = st_pn, dyn_cell = st_dc, dyn_gate = st_dg, dyn_norm = st_dn)
    return z_all, st_new
end

# ==============================================================================
# 2. ActionEpiJEPA Backbone (Constant-Input-Free Default + Stein LogDet)
# ==============================================================================
"""
    ActionEpiJEPA(; d_model=64, d_latent_u=16, n_heads=4, static_to_encoder=false)

Scale-equivariant, action-conditioned counterfactual multi-pathogen JEPA backbone combining a
constant-input-free 3-layer causal `MultiDepthTemporalEncoder`, 2-layer cross-location graph
attention, [`AdaLNARPredictor`](@ref), and variational trajectory latent modulation.
"""
struct ActionEpiJEPA{TE,G1,G2,GG,GN,TGT,AR,VP,PR,PO,UN,UD,PP} <: LuxCore.AbstractLuxContainerLayer{(
    :temporal_enc, :graph1, :graph2, :graph_gate, :graph_norm,
    :target_enc, :ar_pred, :vis_pred, :prior_net, :post_net,
    :u_proj_now, :u_proj_drift, :phys_probe,
)}
    d_model::Int
    d_latent_u::Int
    static_to_encoder::Bool
    temporal_enc::TE
    graph1::G1
    graph2::G2
    graph_gate::GG
    graph_norm::GN
    target_enc::TGT
    ar_pred::AR
    vis_pred::VP
    prior_net::PR
    post_net::PO
    u_proj_now::UN
    u_proj_drift::UD
    phys_probe::PP
end

function ActionEpiJEPA(; d_model::Int = 64, d_latent_u::Int = 16, n_heads::Int = 4, static_to_encoder::Bool = false)
    enc_in = (static_to_encoder ? N_UNI_FEATS : length(DYN_CH_IDXS)) + ACT_DIM
    return ActionEpiJEPA(
        d_model, d_latent_u, static_to_encoder,
        MultiDepthTemporalEncoder(enc_in, d_model, n_heads),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3),
        Dense(2 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
        CompleteWeekTargetEncoder(4, d_model, n_heads),
        AdaLNARPredictor(d_model, n_heads),
        Chain(Dense(d_model => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(2 * d_model + STATIC_DIM => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(3 * d_model + STATIC_DIM => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_model => div(d_model, 2), gelu_erf), Dense(div(d_model, 2) => 3)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::ActionEpiJEPA)
    return (
        temporal_enc = LuxCore.initialparameters(rng, m.temporal_enc),
        graph1 = LuxCore.initialparameters(rng, m.graph1),
        graph2 = LuxCore.initialparameters(rng, m.graph2),
        graph_gate = LuxCore.initialparameters(rng, m.graph_gate),
        graph_norm = LuxCore.initialparameters(rng, m.graph_norm),
        target_enc = LuxCore.initialparameters(rng, m.target_enc),
        ar_pred = LuxCore.initialparameters(rng, m.ar_pred),
        vis_pred = LuxCore.initialparameters(rng, m.vis_pred),
        prior_net = LuxCore.initialparameters(rng, m.prior_net),
        post_net = LuxCore.initialparameters(rng, m.post_net),
        u_proj_now = LuxCore.initialparameters(rng, m.u_proj_now),
        u_proj_drift = LuxCore.initialparameters(rng, m.u_proj_drift),
        phys_probe = LuxCore.initialparameters(rng, m.phys_probe),
        h_scale = Float32[0.15, 0.20, 0.28, 0.45, 0.70, 0.90, 1.15, 1.40, 1.65],
    )
end

function encode_context(m::ActionEpiJEPA, x_uni::Array{Float32,4}, act_hist::Array{Float32,4}, ps, st)
    _, T, K, B = size(x_uni)
    N = K * B
    stat_flat = reshape(x_uni[17:20, T, :, :], STATIC_DIM, N)
    x_sel = m.static_to_encoder ? x_uni : x_uni[DYN_CH_IDXS, :, :, :]
    x_in = cat(x_sel, act_hist; dims = 1)
    x_flat = reshape(x_in, size(x_in, 1), T, N)

    (z_deep, z_mid), st_te = m.temporal_enc(x_flat, ps.temporal_enc, st.temporal_enc)
    z_nodes = reshape(z_deep, m.d_model, T, K, B)
    h_g0 = 0.5f0 .* z_nodes[:, T, :, :] .+ 0.5f0 .* dropdims(mean(z_nodes[:, (T - 3):T, :, :]; dims = 2); dims = 2)
    h_g1, st_g1 = m.graph1(h_g0, ps.graph1, st.graph1)
    h_g2, st_g2 = m.graph2(h_g1, ps.graph2, st.graph2)
    h_exp = repeat(reshape(h_g2, m.d_model, 1, N), 1, T, 1)
    gate, st_gg = m.graph_gate(cat(z_deep, h_exp; dims = 1), ps.graph_gate, st.graph_gate)
    z_ctx, st_gn = m.graph_norm(z_deep .+ gate .* h_exp, ps.graph_norm, st.graph_norm)

    st_new = merge(st, (temporal_enc = st_te, graph1 = st_g1, graph2 = st_g2, graph_gate = st_gg, graph_norm = st_gn))
    return z_ctx, z_mid, stat_flat, st_new
end

function modulate_latents(m::ActionEpiJEPA, z_base::Array{Float32,4}, u::Matrix{Float32}, ps, st)
    # z_base: (D, 9, J, N), u: (d_u, N) -> (D, 9, J, N)
    N = size(u, 2)
    du_now, st_un = m.u_proj_now(u, ps.u_proj_now, st.u_proj_now)
    du_dr, st_ud = m.u_proj_drift(u, ps.u_proj_drift, st.u_proj_drift)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, N_HORIZONS, 1, 1)
    wf = reshape(W_FC_DRIFT, 1, N_HORIZONS, 1, 1)
    z_mod = z_base .+ hs .* reshape(du_now, m.d_model, 1, 1, N) .+ wf .* reshape(du_dr, m.d_model, 1, 1, N)
    return z_mod, merge(st, (u_proj_now = st_un, u_proj_drift = st_ud))
end

function modulate_latents_paths(m::ActionEpiJEPA, z_base::Array{Float32,4}, u_paths::Array{Float32,3}, ps, st)
    # z_base: (D, 9, J, N), u_paths: (d_u, M, N) -> (D, 9, M, J, N)
    _, M, N = size(u_paths)
    J = size(z_base, 3)
    u_flat = reshape(u_paths, m.d_latent_u, M * N)
    du_now, st_un = m.u_proj_now(u_flat, ps.u_proj_now, st.u_proj_now)
    du_dr, st_ud = m.u_proj_drift(u_flat, ps.u_proj_drift, st.u_proj_drift)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, N_HORIZONS, 1, 1, 1)
    wf = reshape(W_FC_DRIFT, 1, N_HORIZONS, 1, 1, 1)
    h_paths = reshape(z_base, m.d_model, N_HORIZONS, 1, J, N) .+
              hs .* reshape(du_now, m.d_model, 1, M, 1, N) .+
              wf .* reshape(du_dr, m.d_model, 1, M, 1, N)
    return h_paths, merge(st, (u_proj_now = st_un, u_proj_drift = st_ud))
end

function encode_and_prior(m::ActionEpiJEPA, x_uni::Array{Float32,4}, act_hist::Array{Float32,4}, act_plans::Array{Float32,5}, ps, st)
    # act_plans: (4, 4, J, K, B) -> reshape to (4, 4, J, N)
    N = size(x_uni, 3) * size(x_uni, 4)
    J = size(act_plans, 3)
    z_ctx, _, stat_flat, st = encode_context(m, x_uni, act_hist, ps, st)
    ap_flat = reshape(act_plans, ACT_DIM, 4, J, N)
    z_base, st_ar = m.ar_pred((z_ctx, ap_flat, stat_flat), ps.ar_pred, st.ar_pred)
    p_in = vcat(z_ctx[:, end, :], dropdims(mean(z_ctx; dims = 2); dims = 2), stat_flat)
    p_out, st_pr = m.prior_net(p_in, ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)
    return z_ctx, z_base, mu_p, logvar_p, stat_flat, merge(st, (ar_pred = st_ar, prior_net = st_pr))
end

# ==============================================================================
# 3. Misspecified Causal Renewal Baseline & Residual Action Readout
# ==============================================================================
"""
    compute_misspecified_renewal_base(c_mack_now, act_plans) -> Array{Float32,3}

Strictly causal misspecified Renewal baseline for [`ScaleEquivariantActionReadout`](@ref) in
`residual_mode = true`: uses Mack-completed trailing counts and naive multiplicative contact
reduction `(1 - 0.85 * a_contact)` while ignoring hidden susceptible depletion, vaccination, and
spatial hotspot targeting.

`c_mack_now` has shape `(5, N)` and `act_plans` has shape `(4, 4, J, N)`. Returns `(9, J, N)` log1p
baseline predictions.
"""
function compute_misspecified_renewal_base(c_mack_now::AbstractMatrix{<:Real}, act_plans::AbstractArray{<:Real,4})
    N = size(c_mack_now, 2)
    J = size(act_plans, 3)
    out = zeros(Float32, N_HORIZONS, J, N)
    for n in 1:N
        cm1, cm2, cm3, cm4, cm5 = Float64(c_mack_now[1, n]), Float64(c_mack_now[2, n]), Float64(c_mack_now[3, n]), Float64(c_mack_now[4, n]), Float64(c_mack_now[5, n])
        lam_m1 = 0.50 * cm4 + 0.35 * cm3 + 0.15 * cm2
        lr0 = clamp(log((cm5 + 0.5) / (lam_m1 + 0.5)), -0.65, 0.65)
        for j in 1:J
            out[1, j, n] = Float32(log1p(max(cm1, 0.0)))
            out[2, j, n] = Float32(log1p(max(cm2, 0.0)))
            out[3, j, n] = Float32(log1p(max(cm3, 0.0)))
            out[4, j, n] = Float32(log1p(max(cm4, 0.0)))
            out[5, j, n] = Float32(log1p(max(cm5, 0.0)))
            h1, h2, h3 = cm5, cm4, cm3
            lr = lr0
            for step in 1:4
                lr = 0.60 * lr
                c_mult = clamp(1.0 - 0.85 * Float64(act_plans[1, step, j, n]), 0.15, 1.0)
                lam = 0.50 * h1 + 0.35 * h2 + 0.15 * h3
                y_next = clamp(lam * exp(lr) * c_mult, 0.0, 1e6)
                out[5 + step, j, n] = Float32(log1p(y_next))
                h3, h2, h1 = h2, h1, y_next
            end
        end
    end
    return out
end

"""
    ScaleEquivariantActionReadout(; d_model=64, hidden=96, residual_mode=false)

Calibrated probabilistic counterfactual trajectory readout predicting relative log-deltas across
all `J` plans simultaneously (optionally anchored on [`compute_misspecified_renewal_base`](@ref)
when `residual_mode = true`, forming `Residual-JEPA-Renewal`).
"""
struct ScaleEquivariantActionReadout{N,MH,SN,SF} <: LuxCore.AbstractLuxContainerLayer{(:net, :mean_head, :scale_now_head, :scale_fc_head)}
    d_model::Int
    residual_mode::Bool
    net::N
    mean_head::MH
    scale_now_head::SN
    scale_fc_head::SF
end

function ScaleEquivariantActionReadout(; d_model::Int = 64, hidden::Int = 96, residual_mode::Bool = false)
    in_dim = 4 * d_model + 10 + (ACT_DIM + 1) + (residual_mode ? 1 : 0)
    return ScaleEquivariantActionReadout(
        d_model, residual_mode,
        Chain(
            Dense(in_dim => hidden), LayerNorm((hidden,); dims = 1), gelu_erf,
            Dense(hidden => hidden), LayerNorm((hidden,); dims = 1), gelu_erf,
        ),
        Dense(hidden => 1),
        Dense(hidden => 1),
        Dense(hidden => 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, r::ScaleEquivariantActionReadout)
    return (
        net = LuxCore.initialparameters(rng, r.net),
        mean_head = LuxCore.initialparameters(rng, r.mean_head),
        scale_now_head = LuxCore.initialparameters(rng, r.scale_now_head),
        scale_fc_head = LuxCore.initialparameters(rng, r.scale_fc_head),
        rho_logit = Float32[0.75, 0.55, 0.40],
        h_spread_log = zeros(Float32, N_HORIZONS, 3),
    )
end

function LuxCore.initialstates(rng::AbstractRNG, r::ScaleEquivariantActionReadout)
    return (
        net = LuxCore.initialstates(rng, r.net),
        mean_head = LuxCore.initialstates(rng, r.mean_head),
        scale_now_head = LuxCore.initialstates(rng, r.scale_now_head),
        scale_fc_head = LuxCore.initialstates(rng, r.scale_fc_head),
        now_df_raw = Float32[0.9, 1.1, 1.3],
    )
end

function forward_action_readout(
    r::ScaleEquivariantActionReadout,
    z_ctx::Array{Float32,3},        # (D, 16, N)
    h_paths::Array{Float32,5},      # (D, 9, M, J, N)
    act_plans::Array{Float32,4},    # (4, 4, J, N)
    x_uni::Array{Float32,3},        # (22, 16, N)
    c_obs_now::Matrix{Float32},     # (5, N)
    c_mack_now::Matrix{Float32},    # (5, N)
    lag_now_norm::Matrix{Float32},  # (5, N)
    log_anchor::Vector{Float32},    # (N,)
    is_delayed::Vector{Float32},    # (N,)
    ps, st;
    base_renewal_log::Union{Nothing,Array{Float32,3}} = nothing,  # (9, J, N)
)
    D, H, M, J, N = size(h_paths)
    z_last = repeat(reshape(z_ctx[:, end, :], D, 1, 1, 1, N), 1, H, M, J, 1)
    z_mean = repeat(reshape(dropdims(mean(z_ctx; dims = 2); dims = 2), D, 1, 1, 1, N), 1, H, M, J, 1)
    dz = z_ctx[:, 2:end, :] .- z_ctx[:, 1:(end - 1), :]
    z_vol_2d = sqrt.(dropdims(mean((dz .- mean(dz; dims = 2)) .^ 2; dims = 2); dims = 2) .+ 1.0f-6)
    z_vol = repeat(reshape(z_vol_2d, D, 1, 1, 1, N), 1, H, M, J, 1)

    lv_oh = x_uni[18:20, end, :]  # (3, N)
    lv_5 = repeat(reshape(lv_oh, 3, 1, 1, 1, N), 1, H, M, J, 1)

    anc_row = reshape(log_anchor, 1, N)
    log_obs_now = clamp.(log1p.(c_obs_now) .- anc_row, -5.5f0, 5.5f0)
    log_mack_now = clamp.(log1p.(c_mack_now) .- anc_row, -5.5f0, 5.5f0)
    zeros4 = ChainRulesCore.ignore_derivatives(() -> zeros(Float32, 4, N))

    log_obs_all = repeat(reshape(vcat(log_obs_now, zeros4), 1, H, 1, 1, N), 1, 1, M, J, 1)
    log_mack_all = repeat(reshape(vcat(log_mack_now, zeros4), 1, H, 1, 1, N), 1, 1, M, J, 1)
    lag_all = repeat(reshape(vcat(lag_now_norm, zeros4), 1, H, 1, 1, N), 1, 1, M, J, 1)
    is_del_all = repeat(reshape(is_delayed, 1, 1, 1, 1, N), 1, H, M, J, 1)
    is_now_vec = ChainRulesCore.ignore_derivatives(() -> Float32[1, 1, 1, 1, 1, 0, 0, 0, 0])
    is_now_all = repeat(reshape(is_now_vec, 1, H, 1, 1, 1), 1, 1, M, J, N)
    h_norm_all = repeat(reshape(H_NORM_VEC, 1, H, 1, 1, 1), 1, 1, M, J, N)
    anc_sc_all = repeat(reshape(clamp.(log_anchor ./ 10.0f0, 0.0f0, 1.5f0), 1, 1, 1, 1, N), 1, H, M, J, 1)

    # Action features aligned to h = -5..+3: zeros on nowcast, [a_h, cum_vax_h] on forecast
    cum_vax = cumsum(act_plans[2:2, :, :, :]; dims = 2)             # (1, 4, J, N)
    act_fc5 = cat(act_plans, cum_vax; dims = 1)                     # (5, 4, J, N)
    act_now5 = ChainRulesCore.ignore_derivatives(() -> zeros(Float32, ACT_DIM + 1, 5, J, N))
    act_all = repeat(reshape(cat(act_now5, act_fc5; dims = 2), ACT_DIM + 1, H, 1, J, N), 1, 1, M, 1, 1)

    if r.residual_mode
        ren_log_use = isnothing(base_renewal_log) ? ChainRulesCore.ignore_derivatives(() -> compute_misspecified_renewal_base(c_mack_now, act_plans)) : base_renewal_log
        base_d = clamp.(ren_log_use .- reshape(log_anchor, 1, 1, N), -5.5f0, 5.5f0)  # (9, J, N)
        base_dm = repeat(reshape(base_d, H, 1, J, N), 1, M, 1, 1)
        ren_feat = reshape(base_dm, 1, H, M, J, N)
        feat = cat(h_paths, z_last, z_mean, z_vol, anc_sc_all, log_obs_all, log_mack_all, lag_all, is_del_all, is_now_all, h_norm_all, lv_5, act_all, ren_feat; dims = 1)
    else
        f01_exp = exp.(x_uni[11, end, :])
        rel_m1 = clamp.(1.0f0 ./ (f01_exp .^ 2 .+ 0.25f0), 0.15f0, 1.0f0)
        w_m1 = ifelse.(is_delayed .> 0.5f0, rel_m1, ones(Float32, N))
        w_vec = vcat(ChainRulesCore.ignore_derivatives(() -> ones(Float32, 4, N)), reshape(w_m1, 1, N))
        outage = Float32.((c_obs_now .< 0.5f0) .& (anc_row .>= 2.0f0) .& (reshape(is_delayed, 1, N) .> 0.5f0))
        w_mack = w_vec .* (1.0f0 .- 0.80f0 .* outage)
        base_d = vcat(w_mack .* log_mack_now, zeros4)  # (9, N)
        base_dm = repeat(reshape(base_d, H, 1, 1, N), 1, M, J, 1)
        feat = cat(h_paths, z_last, z_mean, z_vol, anc_sc_all, log_obs_all, log_mack_all, lag_all, is_del_all, is_now_all, h_norm_all, lv_5, act_all; dims = 1)
    end

    # Flatten (H, M, J, N) -> (in_dim, H*M*J*N) for fast 2D Dense + LayerNorm(dims=1)
    in_dim = size(feat, 1)
    feat_2d = reshape(feat, in_dim, H * M * J * N)
    hid_2d, st_net = r.net(feat_2d, ps.net, st.net)
    mh_2d, st_mh = r.mean_head(hid_2d, ps.mean_head, st.mean_head)
    sn_2d, st_sn = r.scale_now_head(hid_2d, ps.scale_now_head, st.scale_now_head)
    sf_2d, st_sf = r.scale_fc_head(hid_2d, ps.scale_fc_head, st.scale_fc_head)

    m_shift = reshape(mh_2d, H, M, J, N)
    sn_s = reshape(sn_2d, H, M, J, N)
    sf_s = reshape(sf_2d, H, M, J, N)

    delta_mu = clamp.(base_dm .+ m_shift, -5.5f0, 5.5f0)
    h_mult = reshape(exp.(clamp.(ps.h_spread_log * lv_oh, -1.4f0, 0.7f0)), H, 1, 1, N)

    sig_now = (NNlib.softplus.(sn_s[1:5, :, :, :]) .* 0.30f0 .+ 0.008f0) .* h_mult[1:5, :, :, :]
    sig_now = sig_now .* reshape(0.04f0 .+ 0.96f0 .* is_delayed, 1, 1, 1, N)
    sig_fc = (NNlib.softplus.(sf_s[6:9, :, :, :]) .* 0.28f0 .+ 0.012f0) .* h_mult[6:9, :, :, :]
    sigma_obs = cat(sig_now, sig_fc; dims = 1)  # (9, M, J, N)

    st_new = (net = st_net, mean_head = st_mh, scale_now_head = st_sn, scale_fc_head = st_sf, now_df_raw = st.now_df_raw)
    return delta_mu, sigma_obs, st_new
end

# ==============================================================================
# 4. Stage 1 & Stage 2 Losses (Stein LogDet SACReg + Counterfactual Contrasts)
# ==============================================================================
"""
    action_elbo_loss(m::ActionEpiJEPA, x_uni, act_hist, act_plans, y_tfeats, levels, eps_u, ps, st; kwargs...)

Stage 1 self-supervised ELBO for [`ActionEpiJEPA`](@ref), combining multi-branch latent prediction,
paired counterfactual latent contrast across `J` plans, free-bits KL, V-JEPA 2.1 multi-depth
consistency, Stein LogDet [`scale_balanced_sacreg`](@ref), and physical-state probes.
"""
function action_elbo_loss(
    m::ActionEpiJEPA,
    x_uni::Array{Float32,4},       # (22, 16, K, B)
    act_hist::Array{Float32,4},    # (4, 16, K, B)
    act_plans::Array{Float32,5},   # (4, 4, J_eff, K, B)
    y_tfeats::Array{Float32,5},    # (4, 9, J_eff, K, B)
    levels::Vector{Int},           # (K*B,)
    eps_u::Matrix{Float32},        # (d_u, K*B)
    ps, st;
    kl_beta::Float32 = 0.08f0,
    free_bits::Float32 = 0.10f0,
    sacreg_weight::Float32 = 0.85f0,
    vis_weight::Float32 = 0.15f0,
    probe_weight::Float32 = 0.20f0,
    cf_lat_weight::Float32 = 0.50f0,
)
    K, B = size(x_uni, 3), size(x_uni, 4)
    N = K * B
    J = size(act_plans, 3)

    z_ctx, z_mid, stat_flat, st = encode_context(m, x_uni, act_hist, ps, st)
    ap_flat = reshape(act_plans, ACT_DIM, 4, J, N)
    z_base, st_ar = m.ar_pred((z_ctx, ap_flat, stat_flat), ps.ar_pred, st.ar_pred)  # (D, 9, J, N)

    yt_flat = reshape(y_tfeats, 4, N_HORIZONS, J * N)
    z_tgt_3d, st_tg = m.target_enc(yt_flat, ps.target_enc, st.target_enc)
    z_tgt = reshape(z_tgt_3d, m.d_model, N_HORIZONS, J, N)
    z_tgt_det = ChainRulesCore.ignore_derivatives(z_tgt)

    ctx_last = z_ctx[:, end, :]
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)
    tgt0_mean = dropdims(mean(z_tgt_det[:, :, 1, :]; dims = 2); dims = 2)

    p_out, st_pr = m.prior_net(vcat(ctx_last, ctx_mean, stat_flat), ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    q_out, st_po = m.post_net(vcat(ctx_last, ctx_mean, tgt0_mean, stat_flat), ps.post_net, st.post_net)
    mu_q = q_out[1:m.d_latent_u, :]
    logvar_q = clamp.(q_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    u_q = mu_q .+ exp.(0.5f0 .* logvar_q) .* eps_u
    z_hat, st = modulate_latents(m, z_base, u_q, ps, st)
    z_mean, st = modulate_latents(m, z_base, mu_p, ps, st)

    pred_loss = 0.5f0 * _smooth_l1(z_hat, z_tgt_det) + 0.5f0 * _smooth_l1(z_hat, z_tgt) + 0.25f0 * _smooth_l1(z_mean, z_tgt_det)

    cf_lat_loss = if J > 1
        d_hat = z_hat[:, 6:9, 1:1, :] .- z_hat[:, 6:9, 2:J, :]
        d_tgt = z_tgt_det[:, 6:9, 1:1, :] .- z_tgt_det[:, 6:9, 2:J, :]
        _smooth_l1(d_hat, d_tgt; beta = 0.25f0)
    else
        0.0f0
    end

    kl_dim = 0.5f0 .* (logvar_p .- logvar_q .+ (exp.(logvar_q) .+ (mu_q .- mu_p) .^ 2) ./ exp.(logvar_p) .- 1.0f0)
    kl_loss = mean(max.(kl_dim, free_bits))

    v_pred, st_vp = m.vis_pred(z_mid[:, (end - 4):end, :], ps.vis_pred, st.vis_pred)
    vis_loss = _smooth_l1(v_pred, z_tgt_det[:, 1:5, 1, :]; beta = 0.2f0)

    sac_loss = scale_balanced_sacreg(z_tgt[:, :, 1, :], levels) +
               0.55f0 * scale_balanced_sacreg(z_ctx[:, (end - 3):end, :], levels) +
               0.20f0 * scale_balanced_sacreg(z_mid[:, (end - 3):end, :], levels)

    p_hat, st_pp = m.phys_probe(reshape(z_hat, m.d_model, N_HORIZONS, J * N), ps.phys_probe, st.phys_probe)
    p_tgt = cat(yt_flat[1:1, :, :], yt_flat[2:2, :, :], yt_flat[4:4, :, :]; dims = 1)
    probe_loss = _smooth_l1(p_hat, p_tgt; beta = 0.25f0)

    total = pred_loss + cf_lat_weight * cf_lat_loss + kl_beta * kl_loss + sacreg_weight * sac_loss + vis_weight * vis_loss + probe_weight * probe_loss
    st_new = merge(st, (ar_pred = st_ar, target_enc = st_tg, prior_net = st_pr, post_net = st_po, vis_pred = st_vp, phys_probe = st_pp))
    return total, st_new
end

"""
    counterfactual_proper_loss(delta_mu, sigma_obs, y_true, log_anchor, lv_oh, z_raw, t_scale_now, ps; paired_contrast_weight=0.65f0)

Stage 2 CRN-coupled proper scoring loss across `J` counterfactual intervention plans combining
23-quantile log-scale & anchor-normalized WIS, `M × M` Energy Score, 11-range Soft-PIT, and
paired what-if effect contrast loss against the baseline (`j = 1`) arm.
"""
function counterfactual_proper_loss(
    delta_mu::Array{Float32,4},     # (9, M, J, N)
    sigma_obs::Array{Float32,4},    # (9, M, J, N)
    y_true::Array{Float32,3},       # (9, J, N)
    log_anchor::Vector{Float32},    # (N,)
    lv_oh::Matrix{Float32},         # (3, N)
    z_raw::Array{Float32,3},        # (9, M, N)
    t_scale_now::Array{Float32,3},  # (5, M, N)
    ps;
    paired_contrast_weight::Float32 = 0.65f0,
)
    H, M, J, N = size(delta_mu)
    rho_vec = vec(transpose(get_rho(ps)) * lv_oh)
    eps_corr = _correlated_ar1_eps(z_raw, rho_vec, t_scale_now)  # (9, M, N)

    # Share exact CRN residual trajectory across all J counterfactual branches!
    s_log = clamp.(reshape(log_anchor, 1, 1, 1, N) .+ delta_mu .+ sigma_obs .* reshape(eps_corr, H, M, 1, N), 0.0f0, 15.0f0)
    y_log = log1p.(y_true)

    w_lv_raw = vec(transpose(Float32[3.0, 1.8, 1.0]) * lv_oh)
    w_lv = w_lv_raw ./ max(mean(w_lv_raw), 1.0f-5)
    w_nj = vec(repeat(reshape(w_lv, 1, N), J, 1))

    NJ = J * N
    s_flat = reshape(s_log, H, M, NJ)
    y_flat = reshape(y_log, H, NJ)
    yc_flat = reshape(y_true, H, NJ)
    anc_vec = vec(repeat(reshape(max.(expm1.(log_anchor), 4.0f0), 1, N), J, 1))

    taus = reshape(QL_23_F32, 1, 23, 1)
    q_log = _diff_quantiles_23(s_flat)  # (9, 23, NJ)
    dl = reshape(y_flat, H, 1, NJ) .- q_log
    pin_l = mean(vec(mean(max.(taus .* dl, (taus .- 1.0f0) .* dl); dims = (1, 2))) .* w_nj)

    s_norm = expm1.(s_flat) ./ reshape(anc_vec, 1, 1, NJ)
    y_norm = yc_flat ./ reshape(anc_vec, 1, NJ)
    q_norm = _diff_quantiles_23(s_norm)
    dn = reshape(y_norm, H, 1, NJ) .- q_norm
    pin_n = mean(vec(mean(max.(taus .* dn, (taus .- 1.0f0) .* dn); dims = (1, 2))) .* w_nj)

    # Exact M x M pairwise cdist Energy Score
    d1 = vec(mean(sqrt.(sum((s_flat .- reshape(y_flat, H, 1, NJ)) .^ 2; dims = 1) .+ 1.0f-6); dims = 2))
    s_i = reshape(s_flat, H, M, 1, NJ)
    s_j = reshape(s_flat, H, 1, M, NJ)
    d2 = vec(mean(sqrt.(sum((s_i .- s_j) .^ 2; dims = 1) .+ 1.0f-6); dims = (2, 3)))
    es_loss = mean((d1 .- 0.5f0 .* d2) .* w_nj)

    # 11-range Soft-PIT calibration
    yl_3 = reshape(y_flat, H, 1, NJ)
    lo_q = q_log[:, 1:11, :]
    hi_q = reverse(q_log[:, 13:23, :]; dims = 2)
    soft_in = NNlib.sigmoid.((yl_3 .- lo_q) ./ 0.08f0) .* NNlib.sigmoid.((hi_q .- yl_3) ./ 0.08f0)
    emp_cov = vec(sum(soft_in .* reshape(w_nj, 1, 1, NJ); dims = (1, 3))) ./ (sum(w_nj) * Float32(H))
    pit_loss = mean((emp_cov .- (1.0f0 .- SOFT_PIT_ALPHAS)) .^ 2)

    # Paired counterfactual log-effect pinball loss on h = 0..+3
    cf_loss = if J > 1 && paired_contrast_weight > 0.0f0
        Jm1 = J - 1
        eff_s = reshape(s_log[6:9, :, 1:1, :] .- s_log[6:9, :, 2:J, :], 4, M, Jm1 * N)
        eff_y = reshape(y_log[6:9, 1:1, :] .- y_log[6:9, 2:J, :], 4, Jm1 * N)
        q_ef = _diff_quantiles_23(eff_s)
        de = reshape(eff_y, 4, 1, Jm1 * N) .- q_ef
        w_cf = vec(repeat(reshape(w_lv, 1, N), Jm1, 1))
        mean(vec(mean(max.(taus .* de, (taus .- 1.0f0) .* de); dims = (1, 2))) .* w_cf)
    else
        0.0f0
    end

    return pin_l + 0.35f0 * pin_n + 0.14f0 * es_loss + 0.45f0 * pit_loss + paired_contrast_weight * cf_loss
end

# ==============================================================================
# 5. Two-Stage Training (`fit_action_epijepa`) & CRN Counterfactual Inference
# ==============================================================================
"""
    fit_action_epijepa(sim::ActionSyntheticDataset; config::ActionConfig=ActionConfig()) -> ActionJEPAModel

Train an action-conditioned counterfactual world model (`:jepa`, `:residual_jepa`,
`:jepa_static_enc`, `:jepa_no_whatif`, or `:untrained_enc`) 100% on synthetic paired counterfactual
outbreak trees.
"""
function fit_action_epijepa(sim::ActionSyntheticDataset; config::ActionConfig = ActionConfig())
    rng = MersenneTwister(config.seed)
    valid_modes = (:jepa, :residual_jepa, :jepa_static_enc, :jepa_no_whatif, :untrained_enc)
    config.mode in valid_modes || throw(ArgumentError("config.mode must be one of $valid_modes (got $(config.mode))"))

    static_to_enc = (config.mode === :jepa_static_enc)
    paired_wi = (config.mode !== :jepa_no_whatif)
    res_mode = (config.mode === :residual_jepa)

    backbone = ActionEpiJEPA(;
        d_model = config.d_model, d_latent_u = config.d_latent_u,
        n_heads = config.n_heads, static_to_encoder = static_to_enc,
    )
    ps_bb = ComponentArray(LuxCore.initialparameters(rng, backbone))
    st_bb = LuxCore.initialstates(rng, backbone)

    readout = ScaleEquivariantActionReadout(;
        d_model = config.d_model, hidden = config.hidden_readout, residual_mode = res_mode,
    )
    ps_ro = ComponentArray(LuxCore.initialparameters(rng, readout))
    st_ro = LuxCore.initialstates(rng, readout)

    n_trees = size(sim.x_uni, 4)
    K = size(sim.x_uni, 3)
    J_orig = size(sim.act_plans, 3)
    bs_t = min(config.tree_batch_size, n_trees)

    # True single-arm observational ablation (H7): select ONE fixed factual arm per tree ONCE,
    # consistently across all epochs, all K locations of each tree, and both Stage 1 and Stage 2!
    if !paired_wi
        act_plans_tr = Array{Float32,5}(undef, ACT_DIM, 4, 1, K, n_trees)
        y_tfeats_tr = Array{Float32,5}(undef, 4, N_HORIZONS, 1, K, n_trees)
        y_branches_tr = Array{Float32,4}(undef, N_HORIZONS, 1, K, n_trees)
        for ti in 1:n_trees
            jp = rand(rng, 1:J_orig)
            act_plans_tr[:, :, 1, :, ti] .= @view sim.act_plans[:, :, jp, :, ti]
            y_tfeats_tr[:, :, 1, :, ti] .= @view sim.y_tfeats[:, :, jp, :, ti]
            y_branches_tr[:, 1, :, ti] .= @view sim.y_branches[:, jp, :, ti]
        end
        J = 1
    else
        act_plans_tr = sim.act_plans
        y_tfeats_tr = sim.y_tfeats
        y_branches_tr = sim.y_branches
        J = J_orig
    end

    hist_bb = Float64[]
    hist_ro = Float64[]

    # ---------------- Stage 1: Pure-JEPA Action-Conditioned Pretraining ----------------
    if config.mode !== :untrained_enc
        opt_bb = Optimisers.OptimiserChain(
            Optimisers.ClipNorm(config.grad_clip),
            Optimisers.AdamW(config.lr_backbone, (0.9f0, 0.999f0), config.weight_decay),
        )
        opt_st_bb = Optimisers.setup(opt_bb, ps_bb)

        for ep in 1:config.pretrain_epochs
            lr_cur = config.lr_backbone * Float32(0.5 * (1.0 + cos(pi * (ep - 1) / max(config.pretrain_epochs, 1))))
            Optimisers.adjust!(opt_st_bb; eta = max(lr_cur, 1.0f-5))
            kl_b = config.kl_beta * Float32(min(1.0, ep / 8.0))
            vw = config.vis_weight * Float32(min(1.0, ep / 6.0))
            pw = config.probe_weight * Float32(min(1.0, ep / 6.0))

            perm = randperm(rng, n_trees)
            ep_ls = Float64[]
            for s_idx in 1:bs_t:(n_trees - bs_t + 1)
                b_idxs = perm[s_idx:(s_idx + bs_t - 1)]
                xb = _augment_context(rng, sim.x_uni[:, :, :, b_idxs])
                ahb = sim.act_hist[:, :, :, b_idxs]
                lvb = vec(sim.levels[:, b_idxs])
                eps_u = randn(rng, Float32, config.d_latent_u, K * bs_t)
                apb = act_plans_tr[:, :, :, :, b_idxs]
                ytb = y_tfeats_tr[:, :, :, :, b_idxs]

                (loss_v, st_bb), back = Zygote.pullback(ps_bb) do p
                    action_elbo_loss(
                        backbone, xb, ahb, apb, ytb, lvb, eps_u, p, st_bb;
                        kl_beta = kl_b, free_bits = config.free_bits, sacreg_weight = config.sacreg_weight,
                        vis_weight = vw, probe_weight = pw, cf_lat_weight = config.cf_lat_weight,
                    )
                end
                gs = first(back((1.0f0, nothing)))
                opt_st_bb, ps_bb = Optimisers.update!(opt_st_bb, ps_bb, gs)
                push!(ep_ls, Float64(loss_v))
            end
            push!(hist_bb, mean(ep_ls))
            if config.verbose && (ep == 1 || ep == config.pretrain_epochs || ep % max(1, div(config.pretrain_epochs, 4)) == 0)
                @info "ActionEpiJEPA Stage 1 (Backbone)" mode = config.mode epoch = ep loss = round(hist_bb[end]; digits = 4)
            end
        end
    end

    # ---------------- Cache Frozen Backbone Latents ----------------
    st_bb_eval = LuxCore.testmode(st_bb)
    N_tot = K * n_trees
    ZC_all = zeros(Float32, config.d_model, CTX_LEN, N_tot)
    ZB_all = zeros(Float32, config.d_model, N_HORIZONS, J, N_tot)
    MUP_all = zeros(Float32, config.d_latent_u, N_tot)
    LVP_all = zeros(Float32, config.d_latent_u, N_tot)

    chunk = min(32, n_trees)
    for s_idx in 1:chunk:n_trees
        e_idx = min(n_trees, s_idx + chunk - 1)
        rsl = ((s_idx - 1) * K + 1):(e_idx * K)
        zc, zb, mup, lvp, _, _ = encode_and_prior(
            backbone, sim.x_uni[:, :, :, s_idx:e_idx], sim.act_hist[:, :, :, s_idx:e_idx],
            act_plans_tr[:, :, :, :, s_idx:e_idx], ps_bb, st_bb_eval,
        )
        ZC_all[:, :, rsl] .= zc
        ZB_all[:, :, :, rsl] .= zb
        MUP_all[:, rsl] .= mup
        LVP_all[:, rsl] .= lvp
    end

    Xf = reshape(sim.x_uni, N_UNI_FEATS, CTX_LEN, N_tot)
    Apf = reshape(act_plans_tr, ACT_DIM, 4, J, N_tot)
    Ybf = reshape(y_branches_tr, N_HORIZONS, J, N_tot)
    Cf = reshape(sim.c_obs_now, 5, N_tot)
    Mf = reshape(sim.c_mack_now, 5, N_tot)
    Lf = reshape(sim.lag_now_norm, 5, N_tot)
    Af = vec(sim.log_anchor)
    IsDf = vec(sim.is_delayed)
    Renf = res_mode ? compute_misspecified_renewal_base(Mf, Apf) : nothing
    J_s2 = J

    # ---------------- Stage 2: Calibrated Probabilistic Counterfactual Readout ----------------
    bs_h = min(config.head_batch_size, N_tot)
    half_m = max(2, div(config.n_train_paths, 2))
    opt_ro = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_readout, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_ro = Optimisers.setup(opt_ro, ps_ro)

    for ep in 1:config.head_epochs
        lr_cur = config.lr_readout * Float32(0.5 * (1.0 + cos(pi * (ep - 1) / max(config.head_epochs, 1))))
        Optimisers.adjust!(opt_st_ro; eta = max(lr_cur, 1.0f-5))
        perm = randperm(rng, N_tot)
        ep_ls = Float64[]

        for s_idx in 1:bs_h:(N_tot - bs_h + 1)
            idx = perm[s_idx:(s_idx + bs_h - 1)]
            zc = ZC_all[:, :, idx]
            zb = ZB_all[:, :, :, idx]
            mup = MUP_all[:, idx]
            lvp = LVP_all[:, idx]
            xb = Xf[:, :, idx]
            apb = Apf[:, :, :, idx]
            ybb = Ybf[:, :, idx]
            cb = Cf[:, idx]
            mb = Mf[:, idx]
            lb = Lf[:, idx]
            ab = Af[idx]
            isdb = IsDf[idx]
            rnb = res_mode ? Renf[:, :, idx] : nothing
            lv_oh = xb[18:20, end, :]

            eps_h = randn(rng, Float32, config.d_latent_u, half_m, bs_h)
            u_paths = reshape(mup, config.d_latent_u, 1, bs_h) .+ reshape(exp.(0.5f0 .* lvp), config.d_latent_u, 1, bs_h) .* _interleave_antithetic(eps_h)
            h_paths, _ = modulate_latents_paths(backbone, zb, u_paths, ps_bb, st_bb_eval)

            zh_obs = randn(rng, Float32, N_HORIZONS, half_m, bs_h)
            z_raw = _interleave_antithetic(zh_obs)
            t_scale_now = _sample_t_scale_now(rng, get_now_df(st_ro, lv_oh), half_m)

            (loss_v, st_ro), back = Zygote.pullback(ps_ro) do p
                dmu, sig, st_r = forward_action_readout(
                    readout, zc, h_paths, apb, xb, cb, mb, lb, ab, isdb, p, st_ro;
                    base_renewal_log = rnb,
                )
                l = counterfactual_proper_loss(
                    dmu, sig, ybb, ab, lv_oh, z_raw, t_scale_now, p;
                    paired_contrast_weight = (J_s2 > 1 ? config.paired_contrast_weight : 0.0f0),
                )
                return l, st_r
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_ro, ps_ro = Optimisers.update!(opt_st_ro, ps_ro, gs)
            push!(ep_ls, Float64(loss_v))
        end
        push!(hist_ro, mean(ep_ls))
        if config.verbose && (ep == 1 || ep == config.head_epochs || ep % max(1, div(config.head_epochs, 4)) == 0)
            @info "ActionEpiJEPA Stage 2 (Readout)" mode = config.mode epoch = ep loss = round(hist_ro[end]; digits = 4)
        end
    end

    return ActionJEPAModel(
        backbone, ps_bb, st_bb_eval,
        readout, ps_ro, LuxCore.testmode(st_ro),
        config,
        Dict("backbone_loss" => hist_bb, "readout_loss" => hist_ro),
    )
end

"""
    forecast_counterfactuals(model::ActionJEPAModel, tri::SurveillanceTriangle,
                             act_plans::Array{Float32,4};
                             act_hist=nothing, plan_names=nothing, n_samples=64, seed=42) -> CounterfactualForecast

Generate CRN-coupled probabilistic trajectories across `J` counterfactual intervention plans
simultaneously from a single shared context pass.

- `act_plans`: `(4, 4, J, K)` array `[a_contact, a_vax, a_focal, a_active]` over forecast weeks `h = 0..+3`.
- `act_hist`: optional `(4, 16, K)` historical action array over context weeks `h = -16..-1` (defaults to zeros).
"""
function forecast_counterfactuals(
    model::ActionJEPAModel,
    tri::SurveillanceTriangle,
    act_plans::AbstractArray{<:Real,4};
    act_hist::Union{Nothing,AbstractArray{<:Real,3}} = nothing,
    plan_names::Union{Nothing,AbstractVector{Symbol}} = nothing,
    n_samples::Int = 64,
    seed::Int = 42,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1 (got $n_samples)"))
    feats = build_universal_features(tri)
    K = size(feats.x_uni, 3)
    ap_f32 = Array{Float32,4}(Float32.(act_plans))
    size(ap_f32, 1) == ACT_DIM || throw(ArgumentError("act_plans dim 1 must equal ACT_DIM ($ACT_DIM), got $(size(ap_f32, 1))"))
    size(ap_f32, 2) == 4 || throw(ArgumentError("act_plans dim 2 must equal 4 forecast weeks, got $(size(ap_f32, 2))"))
    size(ap_f32, 4) == K || throw(ArgumentError("act_plans dim 4 ($(size(ap_f32, 4))) must equal K ($K)"))
    if !isnothing(plan_names)
        length(plan_names) == size(ap_f32, 3) || throw(ArgumentError("plan_names length $(length(plan_names)) != J ($(size(ap_f32, 3)))"))
    end
    ah = if isnothing(act_hist)
        zeros(Float32, ACT_DIM, CTX_LEN, K)
    else
        ah_f32 = Array{Float32,3}(Float32.(act_hist))
        size(ah_f32) == (ACT_DIM, CTX_LEN, K) || throw(ArgumentError("act_hist must have shape ($ACT_DIM, $CTX_LEN, $K), got $(size(ah_f32))"))
        ah_f32
    end
    return _forecast_counterfactuals_from_feats(
        model, feats, ah, ap_f32, tri.locations;
        plan_names = isnothing(plan_names) ? nothing : Symbol.(plan_names), n_samples = n_samples, seed = seed,
    )
end

function _forecast_counterfactuals_from_feats(
    model::ActionJEPAModel,
    feats::UniversalFeatures,
    act_hist::Array{Float32,3},     # (4, 16, K)
    act_plans::Array{Float32,4},    # (4, 4, J, K)
    locations::Vector{String};
    plan_names::Union{Nothing,Vector{Symbol}} = nothing,
    n_samples::Int = 64,
    seed::Int = 42,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1 (got $n_samples)"))
    rng = MersenneTwister(seed)
    K = size(feats.x_uni, 3)
    J = size(act_plans, 3)
    half = max(1, cld(n_samples, 2))
    pnames = isnothing(plan_names) ? Symbol[Symbol("plan_$j") for j in 1:J] : plan_names

    x4 = reshape(feats.x_uni, N_UNI_FEATS, CTX_LEN, K, 1)
    ah4 = reshape(act_hist, ACT_DIM, CTX_LEN, K, 1)
    ap5 = reshape(act_plans, ACT_DIM, 4, J, K, 1)

    z_ctx, z_base, mu_p, logvar_p, _, _ = encode_and_prior(
        model.backbone, x4, ah4, ap5, model.ps_backbone, model.st_backbone,
    )
    eps_h = randn(rng, Float32, model.config.d_latent_u, half, K)
    u_paths = reshape(mu_p, model.config.d_latent_u, 1, K) .+
              reshape(exp.(0.5f0 .* logvar_p), model.config.d_latent_u, 1, K) .* _interleave_antithetic(eps_h)
    h_paths, _ = modulate_latents_paths(model.backbone, z_base, u_paths, model.ps_backbone, model.st_backbone)

    ren_log = model.readout.residual_mode ? compute_misspecified_renewal_base(feats.c_mack_now, act_plans) : nothing
    dmu, sig, _ = forward_action_readout(
        model.readout, z_ctx, h_paths, act_plans, feats.x_uni,
        feats.c_obs_now, feats.c_mack_now, feats.lag_now_norm,
        feats.log_anchor, feats.is_delayed, model.ps_readout, model.st_readout;
        base_renewal_log = ren_log,
    )

    lv_oh = feats.x_uni[18:20, end, :]
    rho_vec = vec(transpose(get_rho(model.ps_readout)) * lv_oh)
    dfs_vec = get_now_df(model.st_readout, lv_oh)
    zh = randn(rng, Float32, N_HORIZONS, half, K)
    ts = _sample_t_scale_now(rng, dfs_vec, half)
    eps_corr = _correlated_ar1_eps(_interleave_antithetic(zh), rho_vec, ts)  # (9, 2*half, K)

    log_s = clamp.(reshape(feats.log_anchor, 1, 1, 1, K) .+ dmu .+ sig .* reshape(eps_corr, N_HORIZONS, 2 * half, 1, K), 0.0f0, 15.0f0)
    raw_cnt = expm1.(Float64.(log_s[:, 1:n_samples, :, :]))  # (9, n_samples, J, K)

    samples = zeros(Float64, n_samples, N_HORIZONS, J, K)
    for k in 1:K, j in 1:J, h in 1:N_HORIZONS
        if h <= 5 && feats.is_delayed[k] < 0.5f0
            samples[:, h, j, k] .= Float64(feats.c_obs_now[h, k])
        else
            samples[:, h, j, k] .= @view raw_cnt[h, :, j, k]
        end
    end

    return CounterfactualForecast(
        copy(locations), copy(HORIZONS), pnames, samples,
        copy(@view z_ctx[:, end, :]), copy(feats.log_anchor), copy(feats.c_obs_now),
    )
end

"""
    evaluate_counterfactuals(model::ActionJEPAModel, sim::ActionSyntheticDataset;
                             disruption::Symbol=:clean, n_samples::Int=64, seed::Int=5000) -> CounterfactualScoreSummary

Score a trained [`ActionJEPAModel`](@ref) across every tree, location, and counterfactual plan in
`sim` under either `:clean` or any precomputed operational disruption (`:backlog`, `:holiday_gap`,
`:weekly_batch`, `:region_dropout`, `:ascert_step`).
"""
function evaluate_counterfactuals(
    model::ActionJEPAModel,
    sim::ActionSyntheticDataset;
    disruption::Symbol = :clean,
    n_samples::Int = 64,
    seed::Int = 5000,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1 (got $n_samples)"))
    if disruption !== :clean && !haskey(sim.disruptions, disruption)
        throw(ArgumentError("Disruption :$disruption not present in dataset (available: $(collect(keys(sim.disruptions))))"))
    end
    src = disruption === :clean ? sim : sim.disruptions[disruption]
    n_t = size(sim.x_uni, 4)
    K = size(sim.x_uni, 3)
    J = size(sim.y_branches, 2)
    locs = ["node_$k" for k in 1:K]

    # Collect forecast trajectories (M, 4, J, K, n_t) on h = 0..+3
    samp_fc = zeros(Float64, n_samples, 4, J, K, n_t)
    for ti in 1:n_t
        feats = UniversalFeatures(
            src.x_uni[:, :, :, ti],
            compute_settled_dyn_stats(src.x_uni[:, :, :, ti]),
            src.c_obs_now[:, :, ti],
            src.c_mack_now[:, :, ti],
            src.lag_now_norm[:, :, ti],
            src.log_anchor[:, ti],
            src.is_delayed[:, ti],
        )
        fc = _forecast_counterfactuals_from_feats(
            model, feats, sim.act_hist[:, :, :, ti], sim.act_plans[:, :, :, :, ti], locs;
            plan_names = sim.plan_names, n_samples = n_samples, seed = seed + ti * 7,
        )
        samp_fc[:, :, :, :, ti] .= @view fc.samples[:, 6:9, :, :]
    end

    by_plan = Dict{Symbol,NamedTuple}()
    eff_rs, eff_maes, eff_wiss, eff_c95s = Float64[], Float64[], Float64[], Float64[]
    none_lw, none_c95 = 0.0, 0.0

    for (j, pname) in enumerate(sim.plan_names)
        lws = Float64[]
        c95s = Float64[]
        for ti in 1:n_t, k in 1:K, h in 1:4
            sc = score_wis_23(vec(@view samp_fc[:, h, j, k, ti]), Float64(sim.y_branches[5 + h, j, k, ti]))
            push!(lws, sc.log_wis)
            push!(c95s, sc.cov95)
        end
        if j == 1
            none_lw = mean(lws)
            none_c95 = mean(c95s)
            by_plan[pname] = (log_wis = none_lw, cov95 = none_c95)
        else
            pred_meds = Float64[]
            true_effs = Float64[]
            ewiss = Float64[]
            ec95s = Float64[]
            for ti in 1:n_t, k in 1:K
                s0 = vec(sum(@view(samp_fc[:, :, 1, k, ti]); dims = 2))
                sj = vec(sum(@view(samp_fc[:, :, j, k, ti]); dims = 2))
                eff_s = log1p.(s0) .- log1p.(sj)
                y0 = sum(Float64, @view sim.y_branches[6:9, 1, k, ti])
                yj = sum(Float64, @view sim.y_branches[6:9, j, k, ti])
                eff_y = log1p(y0) - log1p(yj)
                sc_e = score_wis_23(eff_s, eff_y)
                push!(ewiss, sc_e.wis)
                push!(ec95s, sc_e.cov95)
                push!(pred_meds, median(eff_s))
                push!(true_effs, eff_y)
            end
            # For :focal plan, compute heterogeneity correlation on national root (k = 1)
            if pname === :focal
                pm_c = reshape(pred_meds, K, n_t)[1, :]
                te_c = reshape(true_effs, K, n_t)[1, :]
            else
                pm_c, te_c = pred_meds, true_effs
            end
            r_val = (std(pm_c) > 1e-6 && std(te_c) > 1e-6) ? cor(pm_c, te_c) : 0.0
            mae_v = mean(abs.(pred_meds .- true_effs))
            bias_v = mean(pred_meds .- true_effs)
            wis_v = mean(ewiss)
            c95_v = mean(ec95s)
            by_plan[pname] = (
                log_wis = mean(lws), cov95 = mean(c95s),
                eff_r = r_val, eff_mae = mae_v, eff_bias = bias_v, eff_wis = wis_v, eff_cov95 = c95_v,
            )
            push!(eff_rs, r_val); push!(eff_maes, mae_v); push!(eff_wiss, wis_v); push!(eff_c95s, c95_v)
        end
    end

    return CounterfactualScoreSummary(
        none_lw, none_c95, mean(eff_rs), mean(eff_maes), mean(eff_wiss), mean(eff_c95s), by_plan
    )
end