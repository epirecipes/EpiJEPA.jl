"""Pure-JEPA self-supervised ELBO + ScaleBalancedSACReg anti-collapse loss AND
scale-equivariant All-4-Endpoint proper scoring loss (`QL_23`, Energy Score, Soft-PIT, Trend RPS,
Presence BCE, amortized `wk R_t`) — 100% Zygote-differentiable."""

function _single_logdet_sacreg(zl::Matrix{Float32}; eps::Float32 = 2.0f-3, var_weight::Float32 = 1.5f0, offdiag_weight::Float32 = 0.25f0)
    D, M = size(zl)
    M < max(div(D, 2), 16) && return 0.0f0
    zc = zl .- mean(zl; dims = 2)
    cov = (zc * transpose(zc)) ./ Float32(max(M - 1, 1))
    I_D = ChainRulesCore.ignore_derivatives(() -> Float32.(I(D)))
    cov_reg = cov .+ eps .* I_D
    ld = logdet(cov_reg)
    tr_v = tr(cov_reg)
    ld_div = (tr_v - ld - Float32(D)) / Float32(D)
    sd = sqrt.(max.(diag(cov), 1.0f-6))
    v_loss = mean(NNlib.relu.(1.0f0 .- sd) .^ 2)
    off = cov .* (1.0f0 .- I_D)
    c_loss = sum(off .^ 2) / Float32(D)
    return ld_div + var_weight * v_loss + offdiag_weight * c_loss
end

"""
    scale_balanced_sacreg(z::Array{Float32,3}, levels::Vector{Int}; eps=2f-3, var_weight=1.5f0, offdiag_weight=0.25f0) -> Float32

Per-scale Stein LogDet spectral anti-collapse regularizer (`ScaleBalancedSACReg`) matching λ-JEPA
and Experiments 18–20: applies `(tr(Σ) - logdet(Σ) - D)/D + var_weight*relu(1-sd)² + offdiag_weight*off²/D`
across the full batch as well as separately on local nodes (`lv == 3`) and macro nodes (`lv <= 2`).
"""
function scale_balanced_sacreg(
    z::Array{Float32,3},
    levels::Vector{Int};
    eps::Float32 = 2.0f-3,
    var_weight::Float32 = 1.5f0,
    offdiag_weight::Float32 = 0.25f0,
)
    D, L, N = size(z)
    z_all = reshape(z, D, L * N)
    loss = _single_logdet_sacreg(z_all; eps = eps, var_weight = var_weight, offdiag_weight = offdiag_weight)
    hz_idx = ChainRulesCore.ignore_derivatives(() -> findall(==(3), levels))
    mac_idx = ChainRulesCore.ignore_derivatives(() -> findall(<=(2), levels))
    if length(hz_idx) >= 32
        loss = 0.5f0 * loss + 0.35f0 * _single_logdet_sacreg(reshape(z[:, :, hz_idx], D, L * length(hz_idx)); eps = eps, var_weight = var_weight, offdiag_weight = offdiag_weight)
    end
    if length(mac_idx) >= 32
        loss = loss + 0.35f0 * _single_logdet_sacreg(reshape(z[:, :, mac_idx], D, L * length(mac_idx)); eps = eps, var_weight = var_weight, offdiag_weight = offdiag_weight)
    end
    return loss
end

@inline function _smooth_l1(a, b; beta::Float32 = 1.0f0)
    d = abs.(a .- b)
    return mean(ifelse.(d .< beta, 0.5f0 .* (d .^ 2) ./ beta, d .- 0.5f0 .* beta))
end

"""
    backbone_elbo_loss(m::MultiPathogenJEPA, x_uni, y_tfeats, levels, eps_u, ps, st;
                       kl_beta=0.08f0, free_bits=0.10f0, sacreg_weight=0.85f0, vis_weight=0.15f0, probe_weight=0.20f0)

Variational JEPA world-model loss combining latent prediction, free-bits KL, V-JEPA 2.1 multi-depth
consistency, `ScaleBalancedSACReg`, and auxiliary physical-state probes (`delta_log_Y`, growth rate, deficit).
"""
function backbone_elbo_loss(
    m::MultiPathogenJEPA,
    x_uni::Array{Float32,4},      # (22, 16, K, B)
    y_tfeats::Array{Float32,4},   # (4, 9, K, B)
    levels::Vector{Int},          # (K*B,)
    eps_u::Matrix{Float32},       # (d_u, K*B)
    ps, st;
    kl_beta::Float32 = 0.08f0,
    free_bits::Float32 = 0.10f0,
    sacreg_weight::Float32 = 0.85f0,
    vis_weight::Float32 = 0.15f0,
    probe_weight::Float32 = 0.20f0,
)
    N = size(x_uni, 3) * size(x_uni, 4)
    z_ctx, z_mid, st = encode_context(m, x_uni, ps, st)
    z_base, st_ar = m.ar_pred(z_ctx, ps.ar_pred, st.ar_pred)

    y_flat = reshape(y_tfeats, 4, N_HORIZONS, N)
    z_tgt, st_tg = m.target_enc(y_flat, ps.target_enc, st.target_enc)
    z_tgt_det = ChainRulesCore.ignore_derivatives(z_tgt)

    ctx_last = z_ctx[:, end, :]
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)
    tgt_mean = dropdims(mean(z_tgt_det; dims = 2); dims = 2)

    p_out, st_pr = m.prior_net(vcat(ctx_last, ctx_mean), ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    q_out, st_po = m.post_net(vcat(ctx_last, ctx_mean, tgt_mean), ps.post_net, st.post_net)
    mu_q = q_out[1:m.d_latent_u, :]
    logvar_q = clamp.(q_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    u_q = mu_q .+ exp.(0.5f0 .* logvar_q) .* eps_u
    z_hat, st = modulate_latents(m, z_base, u_q, ps, st)
    z_mean, st = modulate_latents(m, z_base, mu_p, ps, st)

    pred_loss = 0.5f0 * _smooth_l1(z_hat, z_tgt_det) + 0.5f0 * _smooth_l1(z_hat, z_tgt) + 0.25f0 * _smooth_l1(z_mean, z_tgt_det)

    kl_dim = 0.5f0 .* (logvar_p .- logvar_q .+ (exp.(logvar_q) .+ (mu_q .- mu_p) .^ 2) ./ exp.(logvar_p) .- 1.0f0)
    kl_loss = mean(max.(kl_dim, free_bits))

    v_pred, st_vp = m.vis_pred(z_mid[:, (end - 4):end, :], ps.vis_pred, st.vis_pred)
    vis_loss = _smooth_l1(v_pred, z_tgt_det[:, 1:5, :]; beta = 0.2f0)

    sac_loss = scale_balanced_sacreg(z_tgt, levels) +
               0.55f0 * scale_balanced_sacreg(z_ctx[:, (end - 3):end, :], levels) +
               0.20f0 * scale_balanced_sacreg(z_mid[:, (end - 3):end, :], levels)

    p_hat, st_pp = m.phys_probe(z_hat, ps.phys_probe, st.phys_probe)
    p_tgt = cat(y_flat[1:1, :, :], y_flat[2:2, :, :], y_flat[4:4, :, :]; dims = 1)
    probe_loss = _smooth_l1(p_hat, p_tgt; beta = 0.25f0)

    total = pred_loss + kl_beta * kl_loss + sacreg_weight * sac_loss + vis_weight * vis_loss + probe_weight * probe_loss
    st_new = merge(st, (ar_pred = st_ar, target_enc = st_tg, prior_net = st_pr, post_net = st_po, vis_pred = st_vp, phys_probe = st_pp))
    return total, st_new
end

function backbone_elbo_loss(
    m::RegimeMoEJEPA,
    x_uni::Array{Float32,4},
    dyn_stats::Array{Float32,3},
    prompt::Array{Float32,3},
    y_tfeats::Array{Float32,4},
    levels::Vector{Int},
    regimes::Vector{Int},  # (K*B,) in 1..4
    eps_u::Matrix{Float32},
    ps, st;
    kl_beta::Float32 = 0.08f0,
    free_bits::Float32 = 0.10f0,
    sacreg_weight::Float32 = 0.85f0,
    vis_weight::Float32 = 0.15f0,
    probe_weight::Float32 = 0.20f0,
    router_weight::Float32 = 0.25f0,
)
    N = size(x_uni, 3) * size(x_uni, 4)
    z_ctx, z_mid, r_logits, r_probs, st = encode_context(m, x_uni, dyn_stats, prompt, ps, st)
    z_base, st_ar = m.ar_pred(z_ctx, ps.ar_pred, st.ar_pred)

    y_flat = reshape(y_tfeats, 4, N_HORIZONS, N)
    z_tgt, st_tg = m.target_enc(y_flat, ps.target_enc, st.target_enc)
    z_tgt_det = ChainRulesCore.ignore_derivatives(z_tgt)

    ds_flat = reshape(dyn_stats, N_DYN_STATS, N)
    ctx_last = z_ctx[:, end, :]
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)
    tgt_mean = dropdims(mean(z_tgt_det; dims = 2); dims = 2)

    p_out, st_pr = m.prior_net(vcat(ctx_last, ctx_mean, r_probs, ds_flat), ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    q_out, st_po = m.post_net(vcat(ctx_last, ctx_mean, tgt_mean, r_probs, ds_flat), ps.post_net, st.post_net)
    mu_q = q_out[1:m.d_latent_u, :]
    logvar_q = clamp.(q_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    u_q = mu_q .+ exp.(0.5f0 .* logvar_q) .* eps_u
    z_hat, st = modulate_latents(m, z_base, u_q, ps, st)
    z_mean, st = modulate_latents(m, z_base, mu_p, ps, st)

    pred_loss = 0.5f0 * _smooth_l1(z_hat, z_tgt_det) + 0.5f0 * _smooth_l1(z_hat, z_tgt) + 0.25f0 * _smooth_l1(z_mean, z_tgt_det)
    kl_dim = 0.5f0 .* (logvar_p .- logvar_q .+ (exp.(logvar_q) .+ (mu_q .- mu_p) .^ 2) ./ exp.(logvar_p) .- 1.0f0)
    kl_loss = mean(max.(kl_dim, free_bits))

    v_pred, st_vp = m.vis_pred(z_mid[:, (end - 4):end, :], ps.vis_pred, st.vis_pred)
    vis_loss = _smooth_l1(v_pred, z_tgt_det[:, 1:5, :]; beta = 0.2f0)

    sac_loss = scale_balanced_sacreg(z_tgt, levels) +
               0.55f0 * scale_balanced_sacreg(z_ctx[:, (end - 3):end, :], levels) +
               0.20f0 * scale_balanced_sacreg(z_mid[:, (end - 3):end, :], levels)

    p_hat, st_pp = m.phys_probe(z_hat, ps.phys_probe, st.phys_probe)
    p_tgt = cat(y_flat[1:1, :, :], y_flat[2:2, :, :], y_flat[4:4, :, :]; dims = 1)
    probe_loss = _smooth_l1(p_hat, p_tgt; beta = 0.25f0)

    log_rp = NNlib.logsoftmax(r_logits; dims = 1)
    y_oh = ChainRulesCore.ignore_derivatives() do
        oh = zeros(Float32, N_EXPERTS, N)
        for i in 1:N
            oh[regimes[i], i] = 1.0f0
        end
        oh
    end
    rtr_loss = -mean(sum(y_oh .* log_rp; dims = 1))

    total = pred_loss + kl_beta * kl_loss + sacreg_weight * sac_loss + vis_weight * vis_loss + probe_weight * probe_loss + router_weight * rtr_loss
    st_new = merge(st, (ar_pred = st_ar, target_enc = st_tg, prior_net = st_pr, post_net = st_po, vis_pred = st_vp, phys_probe = st_pp))
    return total, st_new
end

# Exact Zygote-differentiable linear-interpolated 23-quantile extraction along dim 2 of `S::Array{Float32,3}` (H, M, N)
function _diff_quantiles_23(S::Array{Float32,3})
    H, M, N = size(S)
    # Gather sorted values via ChainRulesCore.ignore_derivatives sortperm -> exact subgradients!
    lo_idx, hi_idx, w_hi = ChainRulesCore.ignore_derivatives() do
        S_val = S
        Q = length(QL_23_F32)
        li = Array{CartesianIndex{3}}(undef, H, Q, N)
        hi = Array{CartesianIndex{3}}(undef, H, Q, N)
        wh = zeros(Float32, 1, Q, 1)
        pos_f = [1.0f0 + q * Float32(M - 1) for q in QL_23_F32]
        k_lo = [floor(Int, p) for p in pos_f]
        k_hi = [ceil(Int, p) for p in pos_f]
        for q in 1:Q
            wh[1, q, 1] = pos_f[q] - Float32(k_lo[q])
        end
        for n in 1:N, h in 1:H
            perm = sortperm(@view S_val[h, :, n])
            for q in 1:Q
                li[h, q, n] = CartesianIndex(h, perm[k_lo[q]], n)
                hi[h, q, n] = CartesianIndex(h, perm[k_hi[q]], n)
            end
        end
        (li, hi, wh)
    end
    return S[lo_idx] .* (1.0f0 .- w_hi) .+ S[hi_idx] .* w_hi  # (H, 23, N)
end

function _correlated_ar1_eps(z_raw::Array{Float32,3}, rho_vec::Vector{Float32}, t_scale_now::Array{Float32,3})
    # z_raw: (9, M, N), rho_vec: (N,), t_scale_now: (5, M, N)
    _, M, N = size(z_raw)
    rho = reshape(rho_vec, 1, 1, N)
    sd_inn = sqrt.(max.(1.0f0 .- rho .^ 2, 1.0f-4))
    e1 = z_raw[1:1, :, :]
    e2 = rho .* e1 .+ sd_inn .* z_raw[2:2, :, :]
    e3 = rho .* e2 .+ sd_inn .* z_raw[3:3, :, :]
    e4 = rho .* e3 .+ sd_inn .* z_raw[4:4, :, :]
    e5 = rho .* e4 .+ sd_inn .* z_raw[5:5, :, :]
    e6 = rho .* e5 .+ sd_inn .* z_raw[6:6, :, :]
    e7 = rho .* e6 .+ sd_inn .* z_raw[7:7, :, :]
    e8 = rho .* e7 .+ sd_inn .* z_raw[8:8, :, :]
    e9 = rho .* e8 .+ sd_inn .* z_raw[9:9, :, :]
    e_now = cat(e1, e2, e3, e4, e5; dims = 1) .* t_scale_now
    return cat(e_now, e6, e7, e8, e9; dims = 1)
end

"""
    readout_proper_loss(r, delta_mu, sigma_obs, logit_pos, rt_q23, y_true, rt_true, log_anchor, lv_oh, z_raw, t_scale_now, ps)

Scale-equivariant All-4-Endpoint proper scoring loss (`QL_23` log + anchor-normalized linear pinball,
Energy Score, 11-Range Soft-PIT Calibration, Differentiable Trend RPS, Presence BCE, and `wk R_t`
pinball loss).
"""
function readout_proper_loss(
    r::ScaleEquivariantReadout,
    delta_mu::Array{Float32,3},    # (9, M, N)
    sigma_obs::Array{Float32,3},   # (9, M, N)
    logit_pos::Matrix{Float32},    # (9, N)
    rt_q23::Matrix{Float32},       # (23, N)
    y_true::Matrix{Float32},       # (9, N)
    rt_true::Vector{Float32},      # (N,)
    log_anchor::Vector{Float32},   # (N,)
    lv_oh::Matrix{Float32},        # (3, N)
    z_raw::Array{Float32,3},       # (9, M, N)
    t_scale_now::Array{Float32,3}, # (5, M, N)
    ps,
)
    H, M, N = size(delta_mu)
    rho_vec = vec(transpose(get_rho(ps)) * lv_oh)
    eps_corr = _correlated_ar1_eps(z_raw, rho_vec, t_scale_now)

    # Scale-equivariant log1p trajectory samples (ZERO 9.2/9.5 ceiling!)
    s_log = clamp.(reshape(log_anchor, 1, 1, N) .+ delta_mu .+ sigma_obs .* eps_corr, 0.0f0, 15.0f0)
    y_log = log1p.(y_true)
    is_pos = Float32.(y_true .>= 1.0f0)

    w_lv_raw = vec(transpose(Float32[3.2, 1.8, 1.0]) * lv_oh)
    w_lv = w_lv_raw ./ max(mean(w_lv_raw), 1.0f-5)

    # 1. Exact 23-quantile pinball loss (log1p + anchor-normalized linear count scale)
    q_log = _diff_quantiles_23(s_log)  # (9, 23, N)
    taus = reshape(QL_23_F32, 1, 23, 1)
    diff_l = reshape(y_log, H, 1, N) .- q_log
    pin_l_n = vec(mean(max.(taus .* diff_l, (taus .- 1.0f0) .* diff_l); dims = (1, 2)))
    pin_l = mean(pin_l_n .* w_lv)

    anc_cnt = reshape(max.(expm1.(log_anchor), 4.0f0), 1, 1, N)
    s_norm = expm1.(s_log) ./ anc_cnt
    y_norm = y_true ./ reshape(max.(expm1.(log_anchor), 4.0f0), 1, N)
    q_norm = _diff_quantiles_23(s_norm)
    diff_n = reshape(y_norm, H, 1, N) .- q_norm
    pin_n_n = vec(mean(max.(taus .* diff_n, (taus .- 1.0f0) .* diff_n); dims = (1, 2)))
    pin_n = mean(pin_n_n .* w_lv)

    # 2. Exact Multivariate Energy Score on log1p trajectories (full M x M pairwise cdist)
    d1 = vec(mean(sqrt.(sum((s_log .- reshape(y_log, H, 1, N)) .^ 2; dims = 1) .+ 1.0f-6); dims = 2))
    s_i = reshape(s_log, H, M, 1, N)
    s_j = reshape(s_log, H, 1, M, N)
    d2 = vec(mean(sqrt.(sum((s_i .- s_j) .^ 2; dims = 1) .+ 1.0f-6); dims = (2, 3)))
    es_loss = mean((d1 .- 0.5f0 .* d2) .* w_lv)

    # 3. Differentiable 11-range Soft-PIT calibration regularizer
    yl_3 = reshape(y_log, H, 1, N)
    lo_q = q_log[:, 1:11, :]
    hi_q = reverse(q_log[:, 13:23, :]; dims = 2)
    soft_in = NNlib.sigmoid.((yl_3 .- lo_q) ./ 0.08f0) .* NNlib.sigmoid.((hi_q .- yl_3) ./ 0.08f0)  # (9, 11, N)
    emp_cov = vec(sum(soft_in .* reshape(w_lv, 1, 1, N); dims = (1, 3))) ./ (sum(w_lv) * Float32(H))
    pit_loss = mean((emp_cov .- (1.0f0 .- SOFT_PIT_ALPHAS)) .^ 2)

    # 4. Differentiable ordinal Trend RPS on h = 0..+3 vs h = -1
    d_true = y_log[6:9, :] .- y_log[5:5, :]
    obs_dec = Float32.(d_true .<= LOG_THRESH_LO)
    obs_inc = Float32.(d_true .>= LOG_THRESH_HI)
    obs_stb = 1.0f0 .- obs_dec .- obs_inc

    d_samp = s_log[6:9, :, :] .- s_log[5:5, :, :]
    p_dec = dropdims(mean(NNlib.sigmoid.((LOG_THRESH_LO .- d_samp) ./ 0.045f0); dims = 2); dims = 2)
    p_inc = dropdims(mean(NNlib.sigmoid.((d_samp .- LOG_THRESH_HI) ./ 0.045f0); dims = 2); dims = 2)
    p_stb = max.(1.0f0 .- p_dec .- p_inc, 1.0f-4)
    psum = p_dec .+ p_stb .+ p_inc
    p_dec, p_stb = p_dec ./ psum, p_stb ./ psum
    rps_n = vec(mean((p_dec .- obs_dec) .^ 2 .+ ((p_dec .+ p_stb) .- (obs_dec .+ obs_stb)) .^ 2; dims = 1))
    rps_loss = mean(rps_n .* w_lv)

    # 5. Presence BCE
    bce_mat = NNlib.softplus.(logit_pos) .- is_pos .* logit_pos
    pres_loss = mean(vec(mean(bce_mat; dims = 1)) .* w_lv)

    # 6. Amortized weekly R_t 23-quantile pinball loss
    rt_diff = reshape(log.(max.(rt_true, 0.1f0)), 1, N) .- log.(max.(rt_q23, 0.1f0))
    rt_taus = reshape(QL_23_F32, 23, 1)
    rt_pin = mean(vec(mean(max.(rt_taus .* rt_diff, (rt_taus .- 1.0f0) .* rt_diff); dims = 1)) .* w_lv)

    return pin_l + 0.35f0 * pin_n + 0.14f0 * es_loss + 0.45f0 * pit_loss + 0.30f0 * rps_loss + 0.12f0 * pres_loss + 0.22f0 * rt_pin
end
