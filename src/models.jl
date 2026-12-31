"""Complete `Lux.jl` Multi-Pathogen JEPA World Models and Anchor-Centered Trajectory Readouts.

Exports two model families:
  1. `MultiPathogenJEPA` + `ScaleEquivariantReadout(use_moe = false)` (`:universal` backbone)
  2. `RegimeMoEJEPA` + `ScaleEquivariantReadout(use_moe = true)` (`:moe` 4-expert FiLM regime-routed model with 50% prompt dropout)
"""

const W_FC_DRIFT = Float32[0.0, 0.0, 0.0, 0.10, 0.25, 0.55, 0.85, 1.15, 1.45]
const H_NORM_VEC = Float32[Float32(h / 5.0) for h in HORIZONS]

# ==============================================================================
# 1. MultiPathogenJEPA Backbone (`:universal` — Experiment 18 / 20 Champion)
# ==============================================================================
"""
    MultiPathogenJEPA(; d_model=64, d_latent_u=16, n_heads=4)

Universal smooth-archetype multi-pathogen JEPA world-model backbone (`:universal`), combining
[`MultiDepthTemporalEncoder`](@ref), 2-layer cross-location graph attention,
[`AutoregressiveHorizonPredictor`](@ref), [`CompleteWeekTargetEncoder`](@ref), and variational
latent modulation.
"""
struct MultiPathogenJEPA{TE,G1,G2,GG,GN,TGT,AR,VP,PR,PO,UN,UD,PP} <: LuxCore.AbstractLuxContainerLayer{(
    :temporal_enc, :graph1, :graph2, :graph_gate, :graph_norm,
    :target_enc, :ar_pred, :vis_pred, :prior_net, :post_net,
    :u_proj_now, :u_proj_drift, :phys_probe,
)}
    d_model::Int
    d_latent_u::Int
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

function MultiPathogenJEPA(; d_model::Int = 64, d_latent_u::Int = 16, n_heads::Int = 4)
    return MultiPathogenJEPA(
        d_model, d_latent_u,
        MultiDepthTemporalEncoder(N_UNI_FEATS, d_model, n_heads),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3),
        Dense(2 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
        CompleteWeekTargetEncoder(4, d_model, n_heads),
        AutoregressiveHorizonPredictor(d_model, n_heads),
        Chain(Dense(d_model => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(2 * d_model => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(3 * d_model => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_model => div(d_model, 2), gelu_erf), Dense(div(d_model, 2) => 3)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::MultiPathogenJEPA)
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

"""Encode a batch of trees `x_uni::Array{Float32,4}` `(22, T, K, B)` into `(z_ctx, z_mid)` `(D, T, K*B)`."""
function encode_context(m::MultiPathogenJEPA, x_uni::Array{Float32,4}, ps, st)
    Fdim, T, K, B = size(x_uni)
    N = K * B
    x_flat = reshape(x_uni, Fdim, T, N)
    (z_deep, z_mid), st_te = m.temporal_enc(x_flat, ps.temporal_enc, st.temporal_enc)

    # AllPairs cross-location graph attention across the K nodes of each tree
    z_nodes = reshape(z_deep, m.d_model, T, K, B)
    h_last = z_nodes[:, T, :, :]                                                        # (D, K, B)
    h_rec4 = dropdims(mean(z_nodes[:, (T - 3):T, :, :]; dims = 2); dims = 2)            # (D, K, B)
    h_g0 = 0.5f0 .* h_last .+ 0.5f0 .* h_rec4
    h_g1, st_g1 = m.graph1(h_g0, ps.graph1, st.graph1)
    h_g2, st_g2 = m.graph2(h_g1, ps.graph2, st.graph2)                                  # (D, K, B)

    h_exp = repeat(reshape(h_g2, m.d_model, 1, N), 1, T, 1)                             # (D, T, N)
    gate, st_gg = m.graph_gate(cat(z_deep, h_exp; dims = 1), ps.graph_gate, st.graph_gate)
    z_ctx, st_gn = m.graph_norm(z_deep .+ gate .* h_exp, ps.graph_norm, st.graph_norm)

    st_new = merge(st, (temporal_enc = st_te, graph1 = st_g1, graph2 = st_g2, graph_gate = st_gg, graph_norm = st_gn))
    return z_ctx, z_mid, st_new
end

function modulate_latents(m::MultiPathogenJEPA, z_base::Array{Float32,3}, u::Matrix{Float32}, ps, st)
    # z_base: (D, 9, N), u: (d_u, N) -> returns (D, 9, N)
    du_now, st_un = m.u_proj_now(u, ps.u_proj_now, st.u_proj_now)       # (D, N)
    du_dr, st_ud = m.u_proj_drift(u, ps.u_proj_drift, st.u_proj_drift)  # (D, N)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, N_HORIZONS, 1)
    wf = reshape(W_FC_DRIFT, 1, N_HORIZONS, 1)
    z_mod = z_base .+ hs .* reshape(du_now, m.d_model, 1, size(u, 2)) .+ wf .* reshape(du_dr, m.d_model, 1, size(u, 2))
    return z_mod, merge(st, (u_proj_now = st_un, u_proj_drift = st_ud))
end

function modulate_latents_paths(m::MultiPathogenJEPA, z_base::Array{Float32,3}, u_paths::Array{Float32,3}, ps, st)
    # z_base: (D, 9, N), u_paths: (d_u, M, N) -> returns (D, 9, M, N)
    _, M, N = size(u_paths)
    u_flat = reshape(u_paths, m.d_latent_u, M * N)
    du_now, st_un = m.u_proj_now(u_flat, ps.u_proj_now, st.u_proj_now)
    du_dr, st_ud = m.u_proj_drift(u_flat, ps.u_proj_drift, st.u_proj_drift)
    du_n4 = reshape(du_now, m.d_model, 1, M, N)
    du_d4 = reshape(du_dr, m.d_model, 1, M, N)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, N_HORIZONS, 1, 1)
    wf = reshape(W_FC_DRIFT, 1, N_HORIZONS, 1, 1)
    h_paths = reshape(z_base, m.d_model, N_HORIZONS, 1, N) .+ hs .* du_n4 .+ wf .* du_d4
    return h_paths, merge(st, (u_proj_now = st_un, u_proj_drift = st_ud))
end

function encode_and_prior(m::MultiPathogenJEPA, x_uni::Array{Float32,4}, ps, st)
    z_ctx, _, st = encode_context(m, x_uni, ps, st)
    z_base, st_ar = m.ar_pred(z_ctx, ps.ar_pred, st.ar_pred)
    ctx_last = z_ctx[:, end, :]
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)
    p_out, st_pr = m.prior_net(vcat(ctx_last, ctx_mean), ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)
    st_new = merge(st, (ar_pred = st_ar, prior_net = st_pr))
    return z_ctx, z_base, mu_p, logvar_p, st_new
end

# ==============================================================================
# 2. RegimeMoEJEPA Backbone (`:moe` — Experiment 19 4-Expert FiLM MoE)
# ==============================================================================
"""
    RegimeMoEJEPA(; d_model=64, d_latent_u=16, n_heads=4)

Four-expert FiLM regime-routed Mixture-of-Experts JEPA world-model backbone (`:moe`) conditioned
on scale-invariant settled-dynamics tokens ([`compute_settled_dyn_stats`](@ref)) and optional
textbook pathogen prompts (`make_prompt_matrix`).
"""
struct RegimeMoEJEPA{TE,G1,G2,GG,GN,RT,TGT,AR,VP,PR,PO,UN,UD,PP} <: LuxCore.AbstractLuxContainerLayer{(
    :temporal_enc, :graph1, :graph2, :graph_gate, :graph_norm, :router_net,
    :target_enc, :ar_pred, :vis_pred, :prior_net, :post_net,
    :u_proj_now, :u_proj_drift, :phys_probe,
)}
    d_model::Int
    d_latent_u::Int
    temporal_enc::TE
    graph1::G1
    graph2::G2
    graph_gate::GG
    graph_norm::GN
    router_net::RT
    target_enc::TGT
    ar_pred::AR
    vis_pred::VP
    prior_net::PR
    post_net::PO
    u_proj_now::UN
    u_proj_drift::UD
    phys_probe::PP
end

function RegimeMoEJEPA(; d_model::Int = 64, d_latent_u::Int = 16, n_heads::Int = 4)
    return RegimeMoEJEPA(
        d_model, d_latent_u,
        MultiDepthTemporalEncoder(N_UNI_FEATS, d_model, n_heads),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3),
        Dense(2 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
        Chain(Dense(2 * d_model + N_DYN_STATS + N_PROMPT_DIM => d_model), LayerNorm((d_model,); dims = 1), gelu_erf, Dense(d_model => N_EXPERTS)),
        CompleteWeekTargetEncoder(4, d_model, n_heads),
        AutoregressiveHorizonPredictor(d_model, n_heads),
        Chain(Dense(d_model => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(2 * d_model + N_EXPERTS + N_DYN_STATS => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(3 * d_model + N_EXPERTS + N_DYN_STATS => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_model => div(d_model, 2), gelu_erf), Dense(div(d_model, 2) => 3)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::RegimeMoEJEPA)
    return (
        temporal_enc = LuxCore.initialparameters(rng, m.temporal_enc),
        graph1 = LuxCore.initialparameters(rng, m.graph1),
        graph2 = LuxCore.initialparameters(rng, m.graph2),
        graph_gate = LuxCore.initialparameters(rng, m.graph_gate),
        graph_norm = LuxCore.initialparameters(rng, m.graph_norm),
        router_net = LuxCore.initialparameters(rng, m.router_net),
        target_enc = LuxCore.initialparameters(rng, m.target_enc),
        ar_pred = LuxCore.initialparameters(rng, m.ar_pred),
        vis_pred = LuxCore.initialparameters(rng, m.vis_pred),
        prior_net = LuxCore.initialparameters(rng, m.prior_net),
        post_net = LuxCore.initialparameters(rng, m.post_net),
        u_proj_now = LuxCore.initialparameters(rng, m.u_proj_now),
        u_proj_drift = LuxCore.initialparameters(rng, m.u_proj_drift),
        phys_probe = LuxCore.initialparameters(rng, m.phys_probe),
        h_scale = Float32[0.15, 0.20, 0.28, 0.45, 0.70, 0.90, 1.15, 1.40, 1.65],
        expert_gamma = ones(Float32, m.d_model, N_EXPERTS),
        expert_beta = zeros(Float32, m.d_model, N_EXPERTS),
    )
end

function encode_context(m::RegimeMoEJEPA, x_uni::Array{Float32,4}, dyn_stats::Array{Float32,3}, prompt::Array{Float32,3}, ps, st)
    Fdim, T, K, B = size(x_uni)
    N = K * B
    x_flat = reshape(x_uni, Fdim, T, N)
    (z_deep, z_mid), st_te = m.temporal_enc(x_flat, ps.temporal_enc, st.temporal_enc)

    z_nodes = reshape(z_deep, m.d_model, T, K, B)
    h_g0 = 0.5f0 .* z_nodes[:, T, :, :] .+ 0.5f0 .* dropdims(mean(z_nodes[:, (T - 3):T, :, :]; dims = 2); dims = 2)
    h_g1, st_g1 = m.graph1(h_g0, ps.graph1, st.graph1)
    h_g2, st_g2 = m.graph2(h_g1, ps.graph2, st.graph2)
    h_exp = repeat(reshape(h_g2, m.d_model, 1, N), 1, T, 1)
    gate, st_gg = m.graph_gate(cat(z_deep, h_exp; dims = 1), ps.graph_gate, st.graph_gate)
    z_raw, st_gn = m.graph_norm(z_deep .+ gate .* h_exp, ps.graph_norm, st.graph_norm)

    ds_flat = reshape(dyn_stats, N_DYN_STATS, N)
    pr_flat = reshape(prompt, N_PROMPT_DIM, N)
    r_in = vcat(z_raw[:, T, :], dropdims(mean(z_raw; dims = 2); dims = 2), ds_flat, pr_flat)
    r_logits, st_rt = m.router_net(r_in, ps.router_net, st.router_net)   # (4, N)
    r_probs = NNlib.softmax(r_logits; dims = 1)

    gamma = reshape(ps.expert_gamma * r_probs, m.d_model, 1, N)
    beta = reshape(ps.expert_beta * r_probs, m.d_model, 1, N)
    z_ctx = z_raw .* gamma .+ beta

    st_new = merge(st, (temporal_enc = st_te, graph1 = st_g1, graph2 = st_g2, graph_gate = st_gg, graph_norm = st_gn, router_net = st_rt))
    return z_ctx, z_mid, r_logits, r_probs, st_new
end

function modulate_latents(m::RegimeMoEJEPA, z_base::Array{Float32,3}, u::Matrix{Float32}, ps, st)
    du_now, st_un = m.u_proj_now(u, ps.u_proj_now, st.u_proj_now)
    du_dr, st_ud = m.u_proj_drift(u, ps.u_proj_drift, st.u_proj_drift)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, N_HORIZONS, 1)
    wf = reshape(W_FC_DRIFT, 1, N_HORIZONS, 1)
    z_mod = z_base .+ hs .* reshape(du_now, m.d_model, 1, size(u, 2)) .+ wf .* reshape(du_dr, m.d_model, 1, size(u, 2))
    return z_mod, merge(st, (u_proj_now = st_un, u_proj_drift = st_ud))
end

function modulate_latents_paths(m::RegimeMoEJEPA, z_base::Array{Float32,3}, u_paths::Array{Float32,3}, ps, st)
    _, M, N = size(u_paths)
    u_flat = reshape(u_paths, m.d_latent_u, M * N)
    du_now, st_un = m.u_proj_now(u_flat, ps.u_proj_now, st.u_proj_now)
    du_dr, st_ud = m.u_proj_drift(u_flat, ps.u_proj_drift, st.u_proj_drift)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, N_HORIZONS, 1, 1)
    wf = reshape(W_FC_DRIFT, 1, N_HORIZONS, 1, 1)
    h_paths = reshape(z_base, m.d_model, N_HORIZONS, 1, N) .+
              hs .* reshape(du_now, m.d_model, 1, M, N) .+
              wf .* reshape(du_dr, m.d_model, 1, M, N)
    return h_paths, merge(st, (u_proj_now = st_un, u_proj_drift = st_ud))
end

function encode_and_prior(m::RegimeMoEJEPA, x_uni::Array{Float32,4}, dyn_stats::Array{Float32,3}, prompt::Array{Float32,3}, ps, st)
    N = size(x_uni, 3) * size(x_uni, 4)
    z_ctx, _, _, r_probs, st = encode_context(m, x_uni, dyn_stats, prompt, ps, st)
    z_base, st_ar = m.ar_pred(z_ctx, ps.ar_pred, st.ar_pred)
    ds_flat = reshape(dyn_stats, N_DYN_STATS, N)
    p_in = vcat(z_ctx[:, end, :], dropdims(mean(z_ctx; dims = 2); dims = 2), r_probs, ds_flat)
    p_out, st_pr = m.prior_net(p_in, ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)
    return z_ctx, z_base, mu_p, logvar_p, r_probs, merge(st, (ar_pred = st_ar, prior_net = st_pr))
end

# ==============================================================================
# 3. Scale-Equivariant Trajectory Readout (NO Absolute Upper Count Clamp!)
# ==============================================================================
"""
    ScaleEquivariantReadout(; d_model=64, hidden=96, use_moe=false)

Anchor-centered, scale-adaptive probabilistic trajectory readout (`LuxCore.AbstractLuxContainerLayer`)
predicting relative log-deltas around `log_anchor` (with numerical cap `expm1(15) ≈ 3.27M/wk`),
per-scale learned AR(1) correlations with fixed per-scale Student-t nowcast degrees of freedom
(stored in Lux state `st.now_df_raw`), nonzero presence logits, and amortized 23-quantile 1-step
fixed-kernel renewal-ratio estimates.
"""
struct ScaleEquivariantReadout{N,MH,SN,SF,PH,RT} <: LuxCore.AbstractLuxContainerLayer{(:net, :mean_head, :scale_now_head, :scale_fc_head, :pos_head, :rt_net)}
    d_model::Int
    use_moe::Bool
    net::N
    mean_head::MH
    scale_now_head::SN
    scale_fc_head::SF
    pos_head::PH
    rt_net::RT
end

function ScaleEquivariantReadout(; d_model::Int = 64, hidden::Int = 96, use_moe::Bool = false)
    extra = use_moe ? (N_DYN_STATS + N_EXPERTS) : 0
    in_dim = 4 * d_model + 10 + extra
    out_heads = use_moe ? N_EXPERTS : 1
    return ScaleEquivariantReadout(
        d_model, use_moe,
        Chain(
            Dense(in_dim => hidden), LayerNorm((hidden,); dims = 1), gelu_erf,
            Dense(hidden => hidden), LayerNorm((hidden,); dims = 1), gelu_erf,
        ),
        Dense(hidden => out_heads),
        Dense(hidden => out_heads),
        Dense(hidden => out_heads),
        Dense(hidden => 1),
        Chain(Dense(3 * d_model + 5 + extra => hidden), LayerNorm((hidden,); dims = 1), gelu_erf, Dense(hidden => 23)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, r::ScaleEquivariantReadout)
    base = (
        net = LuxCore.initialparameters(rng, r.net),
        mean_head = LuxCore.initialparameters(rng, r.mean_head),
        scale_now_head = LuxCore.initialparameters(rng, r.scale_now_head),
        scale_fc_head = LuxCore.initialparameters(rng, r.scale_fc_head),
        pos_head = LuxCore.initialparameters(rng, r.pos_head),
        rt_net = LuxCore.initialparameters(rng, r.rt_net),
        rho_logit = Float32[0.75, 0.55, 0.40],
        h_spread_log = zeros(Float32, N_HORIZONS, 3),
    )
    if r.use_moe
        return merge(base, (expert_fc_spread_log = zeros(Float32, N_HORIZONS, N_EXPERTS),))
    end
    return base
end

function LuxCore.initialstates(rng::AbstractRNG, r::ScaleEquivariantReadout)
    return (
        net = LuxCore.initialstates(rng, r.net),
        mean_head = LuxCore.initialstates(rng, r.mean_head),
        scale_now_head = LuxCore.initialstates(rng, r.scale_now_head),
        scale_fc_head = LuxCore.initialstates(rng, r.scale_fc_head),
        pos_head = LuxCore.initialstates(rng, r.pos_head),
        rt_net = LuxCore.initialstates(rng, r.rt_net),
        now_df_raw = Float32[0.9, 1.1, 1.3],
    )
end

get_rho(ps) = 0.40f0 .+ 0.52f0 .* NNlib.sigmoid.(ps.rho_logit)
get_now_df(st, lv_oh::Matrix{Float32}) = vec(transpose(3.2f0 .+ NNlib.softplus.(st.now_df_raw) .* 4.0f0) * lv_oh)

function predict_rt_quantiles(r::ScaleEquivariantReadout, z_ctx, h_paths, x_uni, dyn_stats, r_probs, ps, st)
    # z_ctx: (D, T, N), h_paths: (D, 9, M, N), x_uni: (22, T, N)
    z_last = z_ctx[:, end, :]
    h_m1 = dropdims(mean(h_paths[:, 5, :, :]; dims = 2); dims = 2)
    h_0 = dropdims(mean(h_paths[:, 6, :, :]; dims = 2); dims = 2)
    lv_oh = x_uni[18:20, end, :]
    g1 = reshape(x_uni[7, end, :] .- x_uni[7, end - 1, :], 1, :)
    g2 = reshape((x_uni[7, end, :] .- x_uni[7, end - 3, :]) .* 0.33f0, 1, :)
    inp = r.use_moe ? vcat(z_last, h_m1, h_0, lv_oh, g1, g2, dyn_stats, r_probs) : vcat(z_last, h_m1, h_0, lv_oh, g1, g2)
    raw, st_rt = r.rt_net(inp, ps.rt_net, st.rt_net)  # (23, N)
    med = raw[12:12, :]
    lo_steps = NNlib.softplus.(raw[1:11, :]) .* 0.14f0 .+ 1.0f-4
    hi_steps = NNlib.softplus.(raw[13:23, :]) .* 0.14f0 .+ 1.0f-4
    lo_q = med .- reverse(cumsum(reverse(lo_steps; dims = 1); dims = 1); dims = 1)
    hi_q = med .+ cumsum(hi_steps; dims = 1)
    rt_q = exp.(clamp.(vcat(lo_q, med, hi_q), -2.0f0, 2.0f0))
    return rt_q, st_rt
end

function forward_readout(
    r::ScaleEquivariantReadout,
    z_ctx::Array{Float32,3},       # (D, T, N)
    h_paths::Array{Float32,4},     # (D, 9, M, N)
    x_uni::Array{Float32,3},       # (22, T, N)
    c_obs_now::Matrix{Float32},    # (5, N)
    c_mack_now::Matrix{Float32},   # (5, N)
    lag_now_norm::Matrix{Float32}, # (5, N)
    log_anchor::Vector{Float32},   # (N,)
    is_delayed::Vector{Float32},   # (N,)
    ps, st;
    dyn_stats = nothing,
    r_probs = nothing,
)
    D, H, M, N = size(h_paths)
    z_last = repeat(reshape(z_ctx[:, end, :], D, 1, 1, N), 1, H, M, 1)
    z_mean = repeat(reshape(dropdims(mean(z_ctx; dims = 2); dims = 2), D, 1, 1, N), 1, H, M, 1)
    dz = z_ctx[:, 2:end, :] .- z_ctx[:, 1:(end - 1), :]
    z_vol_2d = sqrt.(dropdims(mean((dz .- mean(dz; dims = 2)) .^ 2; dims = 2); dims = 2) .+ 1.0f-6)
    z_vol = repeat(reshape(z_vol_2d, D, 1, 1, N), 1, H, M, 1)

    lv_oh = x_uni[18:20, end, :]  # (3, N)
    lv_4 = repeat(reshape(lv_oh, 3, 1, 1, N), 1, H, M, 1)

    anc_row = reshape(log_anchor, 1, N)
    log_obs_now = clamp.(log1p.(c_obs_now) .- anc_row, -5.5f0, 5.5f0)    # (5, N)
    log_mack_now = clamp.(log1p.(c_mack_now) .- anc_row, -5.5f0, 5.5f0)  # (5, N)
    zeros4 = ChainRulesCore.ignore_derivatives(() -> zeros(Float32, 4, N))

    log_obs_all = repeat(reshape(vcat(log_obs_now, zeros4), 1, H, 1, N), 1, 1, M, 1)
    log_mack_all = repeat(reshape(vcat(log_mack_now, zeros4), 1, H, 1, N), 1, 1, M, 1)
    lag_all = repeat(reshape(vcat(lag_now_norm, zeros4), 1, H, 1, N), 1, 1, M, 1)
    is_del_all = repeat(reshape(is_delayed, 1, 1, 1, N), 1, H, M, 1)
    is_now_vec = ChainRulesCore.ignore_derivatives(() -> Float32[1, 1, 1, 1, 1, 0, 0, 0, 0])
    is_now_all = repeat(reshape(is_now_vec, 1, H, 1, 1), 1, 1, M, N)
    h_norm_all = repeat(reshape(H_NORM_VEC, 1, H, 1, 1), 1, 1, M, N)
    anc_sc_all = repeat(reshape(clamp.(log_anchor ./ 10.0f0, 0.0f0, 1.5f0), 1, 1, 1, N), 1, H, M, 1)

    # Precision-weighted base in RELATIVE log-delta coordinates (ZERO absolute ceiling!)
    f01_exp = exp.(x_uni[11, end, :])
    rel_m1 = clamp.(1.0f0 ./ (f01_exp .^ 2 .+ 0.25f0), 0.15f0, 1.0f0)
    w_m1 = ifelse.(is_delayed .> 0.5f0, rel_m1, ones(Float32, N))
    w_vec = vcat(ChainRulesCore.ignore_derivatives(() -> ones(Float32, 4, N)), reshape(w_m1, 1, N))
    outage = Float32.((c_obs_now .< 0.5f0) .& (anc_row .>= 2.0f0) .& (reshape(is_delayed, 1, N) .> 0.5f0))
    w_mack = w_vec .* (1.0f0 .- 0.80f0 .* outage)
    base_d = vcat(w_mack .* log_mack_now, zeros4)  # (9, N)
    base_dm = reshape(base_d, H, 1, N)

    feat_parts = (h_paths, z_last, z_mean, z_vol, anc_sc_all, log_obs_all, log_mack_all, lag_all, is_del_all, is_now_all, h_norm_all, lv_4)
    feat = if r.use_moe
        ds_4 = repeat(reshape(dyn_stats, N_DYN_STATS, 1, 1, N), 1, H, M, 1)
        rp_4 = repeat(reshape(r_probs, N_EXPERTS, 1, 1, N), 1, H, M, 1)
        cat(feat_parts..., ds_4, rp_4; dims = 1)
    else
        cat(feat_parts...; dims = 1)
    end

    hid, st_net = r.net(feat, ps.net, st.net)  # (hidden, H, M, N)
    mh_raw, st_mh = r.mean_head(hid, ps.mean_head, st.mean_head)
    sn_raw, st_sn = r.scale_now_head(hid, ps.scale_now_head, st.scale_now_head)
    sf_raw, st_sf = r.scale_fc_head(hid, ps.scale_fc_head, st.scale_fc_head)
    ph_raw, st_ph = r.pos_head(hid, ps.pos_head, st.pos_head)

    if r.use_moe
        rp_w = reshape(r_probs, N_EXPERTS, 1, 1, N)
        m_shift = dropdims(sum(mh_raw .* rp_w; dims = 1); dims = 1)  # (H, M, N)
        sn_s = dropdims(sum(sn_raw .* rp_w; dims = 1); dims = 1)
        sf_s = dropdims(sum(sf_raw .* rp_w; dims = 1); dims = 1)
        e_mult = reshape(exp.(clamp.(ps.expert_fc_spread_log * r_probs, -1.4f0, 0.7f0)), H, 1, N)
    else
        m_shift = dropdims(mh_raw; dims = 1)
        sn_s = dropdims(sn_raw; dims = 1)
        sf_s = dropdims(sf_raw; dims = 1)
        e_mult = 1.0f0
    end

    delta_mu = clamp.(base_dm .+ m_shift, -5.5f0, 5.5f0)  # (H, M, N)
    h_mult = reshape(exp.(clamp.(ps.h_spread_log * lv_oh, -1.4f0, 0.7f0)), H, 1, N)

    sig_now = (NNlib.softplus.(sn_s[1:5, :, :]) .* 0.30f0 .+ 0.008f0) .* h_mult[1:5, :, :] .* (r.use_moe ? e_mult[1:5, :, :] : 1.0f0)
    sig_now = sig_now .* reshape(0.04f0 .+ 0.96f0 .* is_delayed, 1, 1, N)
    sig_fc = (NNlib.softplus.(sf_s[6:9, :, :]) .* 0.28f0 .+ 0.012f0) .* h_mult[6:9, :, :] .* (r.use_moe ? e_mult[6:9, :, :] : 1.0f0)
    sigma_obs = cat(sig_now, sig_fc; dims = 1)  # (9, M, N)

    logit_pos = dropdims(mean(dropdims(ph_raw; dims = 1); dims = 2); dims = 2)  # (9, N)
    rt_q23, st_rt = predict_rt_quantiles(r, z_ctx, h_paths, x_uni, dyn_stats, r_probs, ps, st)

    st_new = (net = st_net, mean_head = st_mh, scale_now_head = st_sn, scale_fc_head = st_sf, pos_head = st_ph, rt_net = st_rt, now_df_raw = st.now_df_raw)
    return delta_mu, sigma_obs, logit_pos, rt_q23, st_new
end
