"""Ratio/Growth-Anchored Multi-Modal Wastewater + Clinical Reporting-Triangle Fusion
(`RatioAnchoredWWCalibrator`, `nowcast_with_wastewater`, `forecast_with_wastewater`)
in Pure Julia.

Breaks the Synchronized Clinical Ascertainment Wall—where clinical reporting triangles alone
(even coupled across all `K` regions) cannot separate a nationwide reporting/testing collapse
from a genuine epidemic decline—by fusing frozen heavy-tailed [`NowcastJEPAModel`](@ref)
clinical posteriors with continuous, zero-delay, ascertainment-invariant wastewater viral load:

  1. **Slow Log-Growth Elasticity & Biological Lead (`beta`, `tau_hat`):**
     Estimated strictly causally on settled multi-week log-differences (`Delta_2 log Y` vs
     `Delta_2 log W`), immune to multi-year Infection–Hospitalization-to-Shedding Ratio (IHR)
     level drift and gated by causal log-growth correlation `rho_growth` (protecting weakly
     correlated pathogens like RSV).
  2. **Fast-Tracking, Anomaly-Frozen Local Intercept (`alpha(t)`):**
     Tracks slow seasonal/variant IHR drift via a 6-week EWMA on consistent matured weeks,
     freezing automatically whenever an abrupt clinical reporting collapse (`D_s > freeze_thresh`)
     occurs so corrupted clinical counts never poison the wastewater anchor.
  3. **Wastewater–Clinical Divergence (`D_edge`) & Completeness Estimator (`pi_hat = exp(-D_edge)`):**
     Separates ascertainment collapse (`D > 0`), consistent waves (`D ≈ 0`), and spurious
     reporting-mandate rebounds (`dD < 0`), while preserving physical monotonicity `Y >= C_obs`
     and exact dual-stream causal invariance (`max|Δ| == 0.0`).
  4. **Zero-Bias Growth-Anchored Multi-Horizon Forecasting (`h = 1..H`):**
     Anchors directly on `NowcastJEPA`'s `h = 0` clinical level and transfers the biological
     wastewater growth lead `beta * (log1p(W_{t+h-tau}) - log1p(W_{t-tau}))`, requiring zero
     wastewater extrapolation for `h <= tau_hat`.
"""

# ==============================================================================
# 1. Ratio/Growth-Anchored Strictly Causal Wastewater Calibrator
# ==============================================================================

"""
    RatioAnchoredWWCalibrator(; max_lead=3, min_init_pts=16, freeze_thresh=0.38, alpha_half_life=6.0, beta_half_life=52.0, diff_step=2)

Strictly causal, anomaly-gated online calibrator linking continuous wastewater viral load `W_t`
to settled clinical hospitalizations `Y_t` without ever observing ground-truth reporting
completeness.
"""
mutable struct RatioAnchoredWWCalibrator
    max_lead::Int
    min_init_pts::Int
    freeze_thresh::Float64
    alpha_ewma::Float64
    beta_decay::Float64
    diff_step::Int

    cal_t::Vector{Int}
    cal_ly::Vector{Float64}
    cal_lw::Vector{Vector{Float64}}   # indexed 1..(max_lead + 1) for L = 0..max_lead
    g_t::Vector{Int}
    g_dy::Vector{Float64}
    g_dw::Vector{Vector{Float64}}

    tau_hat::Int
    alpha::Float64
    beta::Float64
    sigma_res::Float64
    sigma_growth::Float64
    rho_growth::Float64
    rho_level::Float64
    is_fitted::Bool
    is_frozen::Bool
    last_seen_t::Int
end

function RatioAnchoredWWCalibrator(;
    max_lead::Int = 3,
    min_init_pts::Int = 16,
    freeze_thresh::Float64 = 0.38,
    alpha_half_life::Float64 = 6.0,
    beta_half_life::Float64 = 52.0,
    diff_step::Int = 2,
)
    a_ewma = 1.0 - exp(-log(2.0) / max(alpha_half_life, 1.0))
    b_dec = log(2.0) / max(beta_half_life, 1.0)
    return RatioAnchoredWWCalibrator(
        max_lead, min_init_pts, freeze_thresh, a_ewma, b_dec, diff_step,
        Int[], Float64[], [Float64[] for _ in 0:max_lead],
        Int[], Float64[], [Float64[] for _ in 0:max_lead],
        1, 0.0, 0.80, 0.25, 0.20, 0.0, 0.0, false, false, 0,
    )
end

function _fit_ww_growth_beta!(cal::RatioAnchoredWWCalibrator, t_cur::Int)
    n = length(cal.g_dy)
    n < 10 && return
    w = [exp(-cal.beta_decay * max(t_cur - ts, 0)) for ts in cal.g_t]
    w ./= max(sum(w), 1e-8)

    best_rho = -2.0
    best_beta, best_sig, best_tau = 0.75, 0.25, 1
    for L in 0:cal.max_lead
        dw = cal.g_dw[L + 1]
        mx = sum(w[i] * dw[i] for i in 1:n)
        my = sum(w[i] * cal.g_dy[i] for i in 1:n)
        vx = sum(w[i] * (dw[i] - mx)^2 for i in 1:n)
        vy = sum(w[i] * (cal.g_dy[i] - my)^2 for i in 1:n)
        cxy = sum(w[i] * (dw[i] - mx) * (cal.g_dy[i] - my) for i in 1:n)
        rho = (vx > 1e-7 && vy > 1e-7) ? clamp(cxy / sqrt(max(vx * vy, 1e-12)), -1.0, 1.0) : 0.0
        beta = clamp(cxy / (vx + 0.03), 0.0, 1.8)
        sig_g = sqrt(max(sum(w[i] * (cal.g_dy[i] - beta * dw[i])^2 for i in 1:n), 0.015))
        if rho > best_rho
            best_rho = rho
            best_beta = beta
            best_sig = min(sig_g, 0.70)
            best_tau = L
        end
    end

    cal.beta = best_beta
    cal.sigma_growth = best_sig
    cal.rho_growth = best_rho
    cal.tau_hat = best_tau

    m = min(16, length(cal.cal_ly))
    if m >= 6
        ly_r = @view cal.cal_ly[(end - m + 1):end]
        lw_r = @view cal.cal_lw[cal.tau_hat + 1][(end - m + 1):end]
        ratios = Float64[ly_r[i] - cal.beta * lw_r[i] for i in 1:m]
        if !cal.is_fitted
            cal.alpha = median(ratios)
        end
        res_l = ratios .- cal.alpha
        cal.sigma_res = clamp(sqrt(mean(abs2, res_l) + 0.015), 0.14, 0.65)
        vx = var(lw_r; corrected = false)
        vy = var(ly_r; corrected = false)
        cal.rho_level = (vx > 1e-6 && vy > 1e-6) ? clamp(cov(lw_r, ly_r; corrected = false) / sqrt(vx * vy), -1.0, 1.0) : 0.0
        cal.is_fitted = true
    end
    return cal
end

"""
    update_ww_calibrator!(cal, t_cur, d_act, y_settled_hist, ww_hist)

Update `cal` strictly from matured past weeks `s <= t_cur - d_act` using 1-based indexing.
Automatically freezes calibration whenever an abrupt reporting collapse or jump produces
divergence `|D_s|` exceeding `freeze_thresh`.
"""
function update_ww_calibrator!(
    cal::RatioAnchoredWWCalibrator,
    t_cur::Int,
    d_act::Int,
    y_settled_hist::AbstractVector{<:Real},
    ww_hist::AbstractVector{<:Real},
)
    max_mat = min(t_cur - d_act, length(y_settled_hist))
    start_s = max(cal.max_lead + cal.diff_step + 1, cal.last_seen_t + 1)
    max_mat < start_s && return cal

    for s in start_s:max_mat
        ys = Float64(y_settled_hist[s])
        ys_p = Float64(y_settled_hist[s - cal.diff_step])
        if isnan(ys) || ys < 1.0 || isnan(ys_p) || ys_p < 1.0
            cal.last_seen_t = s
            continue
        end
        w_cur = Float64[Float64(ww_hist[s - L]) for L in 0:cal.max_lead]
        w_prv = Float64[Float64(ww_hist[s - cal.diff_step - L]) for L in 0:cal.max_lead]
        if any(v -> isnan(v) || v < 0.0, w_cur) || any(v -> isnan(v) || v < 0.0, w_prv)
            cal.last_seen_t = s
            continue
        end

        ly = log1p(ys)
        ly_p = log1p(ys_p)
        lws = log1p.(w_cur)
        lws_p = log1p.(w_prv)

        admit = true
        if cal.is_fitted && cal.rho_growth >= 0.25
            pred_ly = cal.alpha + cal.beta * lws[cal.tau_hat + 1]
            disc = pred_ly - ly
            if disc > max(cal.freeze_thresh, 2.0 * cal.sigma_res) ||
               disc < -max(cal.freeze_thresh + 0.15, 2.5 * cal.sigma_res)
                admit = false
                cal.is_frozen = true
            else
                cal.is_frozen = false
            end
        end

        if admit
            push!(cal.cal_t, s)
            push!(cal.cal_ly, ly)
            for L in 0:cal.max_lead
                push!(cal.cal_lw[L + 1], lws[L + 1])
            end
            if !cal.is_frozen
                push!(cal.g_t, s)
                push!(cal.g_dy, ly - ly_p)
                for L in 0:cal.max_lead
                    push!(cal.g_dw[L + 1], lws[L + 1] - lws_p[L + 1])
                end
            end
            if length(cal.cal_ly) >= cal.min_init_pts
                _fit_ww_growth_beta!(cal, t_cur)
                ratio_s = ly - cal.beta * lws[cal.tau_hat + 1]
                cal.alpha = (1.0 - cal.alpha_ewma) * cal.alpha + cal.alpha_ewma * ratio_s
            end
        end
        cal.last_seen_t = s
    end
    return cal
end

"""
    predict_ww_level(cal, t_target, ww_obs) -> (mu_log_y, sigma_log_y, rho_growth)

Predict `log1p(Y)` at 1-based time `t_target` using strictly observed wastewater `ww_obs[1:t_obs]`.
"""
function predict_ww_level(cal::RatioAnchoredWWCalibrator, t_target::Int, ww_obs::AbstractVector{<:Real})
    cal.is_fitted || return (NaN, 1.0, 0.0)
    t_obs_max = length(ww_obs)
    t_idx = t_target - cal.tau_hat
    t_idx < 1 && return (NaN, 1.0, 0.0)
    extrap = max(0, t_idx - t_obs_max)
    t_use = min(t_idx, t_obs_max)
    while t_use > 1 && (isnan(Float64(ww_obs[t_use])) || Float64(ww_obs[t_use]) < 0.0)
        t_use -= 1
        extrap += 1
    end
    w_val = Float64(ww_obs[t_use])
    (isnan(w_val) || w_val < 0.0) && return (NaN, 1.0, 0.0)
    mu_l = cal.alpha + cal.beta * log1p(w_val)
    if extrap > 0 && t_use >= 3 && !isnan(Float64(ww_obs[t_use - 2]))
        sl = 0.5 * (log1p(w_val) - log1p(max(Float64(ww_obs[t_use - 2]), 0.0)))
        mu_l += 0.45 * cal.beta * clamp(sl, -0.30, 0.30) * min(extrap, 2)
    end
    sig_l = sqrt(cal.sigma_res^2 + 0.05 * extrap)
    return (mu_l, sig_l, cal.rho_growth)
end

"""
    predict_ww_growth_delta(cal, t_origin, h, ww_obs) -> (delta_log_y, sigma_delta, rho_growth)

Zero-bias wastewater log-growth transfer from `t_origin` to `t_origin + h`.
For `h <= cal.tau_hat`, both wastewater values are already observed at `t <= t_origin`.
"""
function predict_ww_growth_delta(cal::RatioAnchoredWWCalibrator, t_origin::Int, h::Int, ww_obs::AbstractVector{<:Real})
    (cal.is_fitted && cal.tau_hat > 0) || return (NaN, 1.0, 0.0)
    t_obs_max = length(ww_obs)
    i0 = t_origin - cal.tau_hat
    i1_raw = t_origin + h - cal.tau_hat
    (i0 < 1 || i0 > t_obs_max) && return (NaN, 1.0, 0.0)
    w0 = Float64(ww_obs[i0])
    (isnan(w0) || w0 < 0.0) && return (NaN, 1.0, 0.0)
    extrap = max(0, i1_raw - t_obs_max)
    i1 = min(i1_raw, t_obs_max)
    while i1 > i0 && (isnan(Float64(ww_obs[i1])) || Float64(ww_obs[i1]) < 0.0)
        i1 -= 1
        extrap += 1
    end
    w1 = Float64(ww_obs[i1])
    (isnan(w1) || w1 < 0.0) && return (NaN, 1.0, 0.0)
    dw = log1p(w1) - log1p(w0)
    if extrap > 0 && i1 >= 3 && !isnan(Float64(ww_obs[i1 - 2]))
        sl = 0.5 * (log1p(w1) - log1p(max(Float64(ww_obs[i1 - 2]), 0.0)))
        dw += 0.45 * clamp(sl, -0.35, 0.35) * min(extrap, 2)
    end
    d_ly = clamp(cal.beta * dw, -1.5, 1.5)
    sig_d = sqrt((cal.sigma_growth^2) * max(h / 2.0, 0.5) + 0.04 * extrap)
    return (d_ly, sig_d, cal.rho_growth)
end

# ==============================================================================
# 2. Multi-Modal Nowcast & Forecast Fusion Operators
# ==============================================================================

struct WWTriangleNowcast
    horizons::Vector{Int}
    samples::Matrix{Float64}         # (M, w_len)
    indep_samples::Matrix{Float64}   # (M, w_len)
    observed_trunc::Vector{Float64}  # (w_len,)
    D_edge::Float64
    pi_hat::Float64
    g_ww::Float64
    rho_growth::Float64
    tau_hat::Int
end

struct WWTriangleForecast
    horizons::Vector{Int}
    samples::Matrix{Float64}            # (M, H)
    clinical_samples::Matrix{Float64}   # (M, H)
    ww_growth_samples::Matrix{Float64}  # (M, H)
    rho_growth::Float64
    tau_hat::Int
end

"""
    fuse_ww_and_clinical_nowcast(clin_draws, c_obs_w, ww_mu_w, ww_sig_w, rho_growth, diag_z_edge, lag0_z_edge; mode=:ascertainment_and_outage)

Fuse frozen heavy-tailed clinical `NowcastJEPA` draws `(M, w_len)` with ratio-anchored
continuous wastewater predictions `(ww_mu_w, ww_sig_w)`, gated strictly by causal log-growth
correlation `rho_growth`. Preserves `Y >= c_obs_w` everywhere and leaves clean consistent
draws bit-exact inside the deadzone.
"""
function fuse_ww_and_clinical_nowcast(
    clin_draws::Matrix{Float64},
    c_obs_w::AbstractVector{<:Real},
    ww_mu_w::AbstractVector{<:Real},
    ww_sig_w::AbstractVector{<:Real},
    rho_growth::Real,
    diag_z_edge::Real,
    lag0_z_edge::Real;
    mode::Symbol = :ascertainment_and_outage,
)
    M, w_len = size(clin_draws)
    ls_c = log1p.(max.(clin_draws, 0.0))
    med_c = [median(@view ls_c[:, h]) for h in 1:w_len]
    sd_c = [max(std(@view(ls_c[:, h]); corrected = false), 0.06) for h in 1:w_len]

    r_gate = clamp((Float64(rho_growth) - 0.25) / 0.35, 0.0, 1.0)
    if isnan(Float64(ww_mu_w[w_len])) || r_gate <= 0.0
        return copy(clin_draws), (D_edge = 0.0, pi_hat = 1.0, g_ww = 0.0, rho_growth = Float64(rho_growth))
    end

    D_vec = Float64[Float64(ww_mu_w[h]) - med_c[h] for h in 1:w_len]
    D_edge = D_vec[w_len]
    pi_hat = clamp(exp(-D_edge), 0.05, 2.0)
    clin_shock = max(Float64(diag_z_edge), Float64(lag0_z_edge))

    out = copy(clin_draws)
    if mode === :outage_only
        if clin_shock < 1.25
            return out, (D_edge = D_edge, pi_hat = pi_hat, g_ww = 0.0, rho_growth = Float64(rho_growth))
        end
        g_shock = 1.0 / (1.0 + exp(-2.5 * (clin_shock - 1.55)))
        g_eff = r_gate * g_shock
        if g_eff > 1e-4
            for h in 1:w_len
                (isnan(Float64(ww_mu_w[h])) || D_vec[h] <= 0.08) && continue
                h_fac = h == w_len ? 1.0 : (h == w_len - 1 ? 0.50 : 0.15)
                w_h = g_eff * h_fac
                mu_f = (1.0 - w_h) * med_c[h] + w_h * Float64(ww_mu_w[h])
                sig_f = sqrt((1.0 - w_h)^2 * sd_c[h]^2 + (w_h^2) * Float64(ww_sig_w[h])^2 + 0.12 * w_h * (D_vec[h]^2))
                for m in 1:M
                    l_new = mu_f + (sig_f / sd_c[h]) * (ls_c[m, h] - med_c[h])
                    out[m, h] = max(expm1(clamp(l_new, 0.0, 15.0)), Float64(c_obs_w[h]))
                end
            end
        end
        return out, (D_edge = D_edge, pi_hat = pi_hat, g_ww = g_eff, rho_growth = Float64(rho_growth))
    end

    # Mode :ascertainment_and_outage
    if D_edge < 0.38 && clin_shock < 1.35
        return out, (D_edge = D_edge, pi_hat = pi_hat, g_ww = 0.0, rho_growth = Float64(rho_growth))
    end
    g_col = r_gate / (1.0 + exp(-3.2 * (D_edge - 0.52)))
    for h in 1:w_len
        (isnan(Float64(ww_mu_w[h])) || D_vec[h] <= 0.10) && continue
        w_h = max(g_col, r_gate / (1.0 + exp(-3.2 * (D_vec[h] - 0.52))))
        mu_f = (1.0 - w_h) * med_c[h] + w_h * Float64(ww_mu_w[h])
        sig_f = sqrt(max((1.0 - w_h) * sd_c[h]^2 + w_h * Float64(ww_sig_w[h])^2 + 0.04 * w_h * (D_vec[h]^2), 0.025))
        for m in 1:M
            l_new = mu_f + (sig_f / sd_c[h]) * (ls_c[m, h] - med_c[h])
            out[m, h] = max(expm1(clamp(l_new, 0.0, 15.0)), Float64(c_obs_w[h]))
        end
    end
    return out, (D_edge = D_edge, pi_hat = pi_hat, g_ww = g_col, rho_growth = Float64(rho_growth))
end

"""
    nowcast_with_wastewater(nc_model, tri, cal, t_origin, ww_obs; mode=:ascertainment_and_outage, n_samples=160, seed=42)

Zero-shot multi-modal nowcast fusing frozen [`NowcastJEPAModel`](@ref) clinical reporting-triangle
posteriors with strictly causal wastewater observations `ww_obs[1:t_origin]`.
"""
function nowcast_with_wastewater(
    nc_model::NowcastJEPAModel,
    tri::ReportingTriangle2D,
    cal::RatioAnchoredWWCalibrator,
    t_origin::Int,
    ww_obs::AbstractVector{<:Real};
    mode::Symbol = :ascertainment_and_outage,
    n_samples::Int = 160,
    seed::Int = 42,
)
    d_act = tri.d_act
    w_len = d_act - 1
    N_obs = _causal_wedge_mask(tri.n_obs, d_act)
    tri_c = ReportingTriangle2D(N_obs; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location)

    fc = nowcast(nc_model, tri_c; n_samples = n_samples, seed = seed)
    surp = compute_causal_latent_surprise(nc_model, tri_c)
    c_obs_w = vec(sum(N_obs; dims = 2))[(end - w_len + 1):end]
    ww_slice = @view ww_obs[1:min(t_origin, length(ww_obs))]

    ww_mu = Float64[predict_ww_level(cal, t_origin - (w_len - h), ww_slice)[1] for h in 1:w_len]
    ww_sg = Float64[predict_ww_level(cal, t_origin - (w_len - h), ww_slice)[2] for h in 1:w_len]

    fused, info = fuse_ww_and_clinical_nowcast(
        fc.samples, c_obs_w, ww_mu, ww_sg, cal.rho_growth,
        surp.diag_z[end], surp.lag0_z[end]; mode = mode,
    )
    return WWTriangleNowcast(
        collect(-(w_len - 1):0), fused, fc.samples, c_obs_w,
        info.D_edge, info.pi_hat, info.g_ww, info.rho_growth, cal.tau_hat,
    )
end

"""
    forecast_with_wastewater(nc_model, tri, cal, t_origin, ww_obs; H=4, n_samples=160, seed=42)

Zero-bias growth-anchored `h = 1..H` multi-modal forecast combining frozen `NowcastJEPA` `h = 0`
clinical draws with biological wastewater growth leads already observed at `t <= t_origin`.
"""
function forecast_with_wastewater(
    nc_model::NowcastJEPAModel,
    tri::ReportingTriangle2D,
    cal::RatioAnchoredWWCalibrator,
    t_origin::Int,
    ww_obs::AbstractVector{<:Real};
    H::Int = 4,
    n_samples::Int = 160,
    seed::Int = 42,
)
    d_act = tri.d_act
    N_obs = _causal_wedge_mask(tri.n_obs, d_act)
    tri_c = ReportingTriangle2D(N_obs; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location)
    fc = nowcast(nc_model, tri_c; n_samples = n_samples, seed = seed)
    ww_slice = @view ww_obs[1:min(t_origin, length(ww_obs))]

    l0 = log1p.(max.(@view(fc.samples[:, end]), 0.0))
    l_first = log1p.(max.(@view(fc.samples[:, 1]), 0.0))
    span = max(size(fc.samples, 2) - 1, 1)
    g_loc = clamp.((l0 .- l_first) ./ span, -0.35, 0.35)

    rng = MersenneTwister(seed + 101)
    half = cld(n_samples, 2)
    zh = randn(rng, half, H)
    zf = vcat(zh, -zh)[1:n_samples, :]

    s_clin = zeros(Float64, n_samples, H)
    s_ww = zeros(Float64, n_samples, H)
    s_fus = zeros(Float64, n_samples, H)
    r_gate = clamp((cal.rho_growth - 0.25) / 0.35, 0.0, 1.0)

    cur_ar = copy(l0)
    for h in 1:H
        cur_ar .= cur_ar .+ (0.65^h) .* g_loc .+ 0.15 .* @view(zf[:, h])
        s_clin[:, h] .= max.(expm1.(clamp.(cur_ar, 0.0, 15.0)), 0.0)

        d_ww, sg_ww, _ = predict_ww_growth_delta(cal, t_origin, h, ww_slice)
        if isnan(d_ww) || r_gate <= 0.0
            s_ww[:, h] .= s_clin[:, h]
            s_fus[:, h] .= s_clin[:, h]
        else
            lw_s = l0 .+ d_ww .+ sg_ww .* @view(zf[:, h])
            s_ww[:, h] .= max.(expm1.(clamp.(lw_s, 0.0, 15.0)), 0.0)
            mu_c = mean(cur_ar)
            v_c = max(var(cur_ar; corrected = false), 0.025)
            mu_w = mean(l0) + d_ww
            v_w = max(sg_ww^2, 0.025) / max(r_gate^2, 1e-4)
            w_w = v_c / (v_c + v_w)
            mu_f = (1.0 - w_w) * mu_c + w_w * mu_w
            sd_f = sqrt((1.0 - w_w) * v_c + w_w * (sg_ww^2))
            lf_s = mu_f .+ sd_f .* (cur_ar .- mu_c) ./ max(sqrt(v_c), 0.05)
            s_fus[:, h] .= max.(expm1.(clamp.(lf_s, 0.0, 15.0)), 0.0)
        end
    end

    return WWTriangleForecast(collect(1:H), s_fus, s_clin, s_ww, cal.rho_growth, cal.tau_hat)
end

"""
    audit_ww_triangle_invariance(nc_model, N_raw, y_settled_full, ww_full, t_origin; is_daily=false, start_dow=0, n_samples=48, seed=777)

Simultaneously overwrite all unobserved future clinical reporting-triangle cells (`t + d - 1 > T`)
AND all future wastewater observations (`t > t_origin`) to `99_999.0` and return `max|Δ|`.
Must equal `0.0` exactly.
"""
function audit_ww_triangle_invariance(
    nc_model::NowcastJEPAModel,
    N_raw::AbstractMatrix{<:Real},
    y_settled_full::AbstractVector{<:Real},
    ww_full::AbstractVector{<:Real},
    t_origin::Int;
    is_daily::Bool = false,
    start_dow::Int = 0,
    n_samples::Int = 48,
    seed::Int = 777,
)
    T, D = size(N_raw)
    m0 = Float64.(N_raw)
    m1 = copy(m0)
    for t in 1:T, d in 1:D
        t + d - 1 > T && (m1[t, d] = 99_999.0)
    end
    ww0 = Float64.(ww_full)
    ww1 = copy(ww0)
    for t in (t_origin + 1):length(ww1)
        ww1[t] = 99_999.0
    end
    ys0 = Float64.(y_settled_full)
    ys1 = copy(ys0)
    for t in (t_origin - D + 1):length(ys1)
        ys1[t] = 99_999.0
    end

    cal0 = RatioAnchoredWWCalibrator()
    update_ww_calibrator!(cal0, t_origin, D, ys0, ww0)
    cal1 = RatioAnchoredWWCalibrator()
    update_ww_calibrator!(cal1, t_origin, D, ys1, ww1)

    t0 = ReportingTriangle2D(m0; is_daily = is_daily, start_dow = start_dow, location = "Audit")
    t1 = ReportingTriangle2D(m1; is_daily = is_daily, start_dow = start_dow, location = "Audit")
    r0 = nowcast_with_wastewater(nc_model, t0, cal0, t_origin, ww0; n_samples = n_samples, seed = seed)
    r1 = nowcast_with_wastewater(nc_model, t1, cal1, t_origin, ww1; n_samples = n_samples, seed = seed)
    return maximum(abs.(r0.samples .- r1.samples))
end
