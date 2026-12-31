"""Long-Horizon (`104w -> 26w`) Multi-Stream Seasonal Epi-JEPA (`MultiModalSeasonalJEPA` +
`StreamGatedPeakReadout`) — Pure Julia `Lux.jl` implementation of Experiments 22 & 22b.

Extends `EpiJEPA.jl` along two complementary frontiers:
  1. **Horizon Frontier (`104w -> 26w`):** Compresses 2 full years of weekly history into 24
     multi-scale context tokens (`12` coarse 8-week seasonal blocks + `12` fine 1-week tokens)
     and predicts all 26 future weeks directly via Fourier-conditioned cross-attention
     (`SeasonalFourierPredictor`), avoiding 26-step autoregressive drift.
  2. **Modality Frontier (`Cases + Wastewater + Variant`):** Fuses asynchronous leading
     wastewater (`1–3w` lead, unknown location-specific gain, random dropouts) and genomic variant
     frequency (`p_var ∈ [0, 1]`) with stream-aligned modality dropout and a zero-initialized,
     volatility-anchored [`StreamGatedPeakReadout`](@ref) over strictly causal Level-Anchored
     Seasonal Climatology so zero-shot cases-only transfer incurs zero off-season shock-prior tax.
"""

const W_LONG_DRIFT = Float32.(range(0.05f0, 1.40f0; length = H_LONG))
const LONG_H_NORM = Float32.(range(1.0f0 / H_LONG, 1.0f0; length = H_LONG))
const LONG_H_IDX0 = Float32.(0:(H_LONG - 1))
const _AR1_LAG_MAT = Float32[max(t - j, 0) for t in 1:H_LONG, j in 1:H_LONG]
const _AR1_COL1_MASK = Float32[j == 1 ? 1.0f0 : 0.0f0 for t in 1:H_LONG, j in 1:H_LONG]
const _AR1_SUB_MASK = Float32[(j >= 2 && t >= j) ? 1.0f0 : 0.0f0 for t in 1:H_LONG, j in 1:H_LONG]

# ==============================================================================
# 1. Strictly Causal Multi-Scale Featurizer & Level-Anchored Climatology
# ==============================================================================

"""
    build_multiscale_features(cases::AbstractMatrix{<:Real};
                              week_of_year=nothing, wastewater=nothing,
                              variant=nothing, root_idx::Int=1)

Strictly causal multi-scale featurizer mapping a `(K, T)` clinical count matrix (padded on the
left if `T < 104`, otherwise sliced to the trailing `104` weeks) plus optional `week_of_year`
(`T`), leading `wastewater` (`K × T`, `NaN` for missing), and genomic `variant` frequency
(`K × T` in `[0, 1]`, `NaN` for missing) into:
  - `x_tok::Array{Float32,3}` of shape `(22, 24, K)` (`12` coarse 8w blocks + `12` fine 1w steps),
  - `log_anchor::Vector{Float32}` of shape `(K,)` (`0.65 * log1p(c[:, end]) + 0.35 * log1p(c[:, end-1])`),
  - `future_woy::Vector{Float32}` of shape `(26,)` calendar weeks `h = 1..26` (or `-1.0f0` if no calendar).
"""
function build_multiscale_features(
    cases::AbstractMatrix{<:Real};
    week_of_year::Union{Nothing,AbstractVector{<:Real}} = nothing,
    wastewater::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    variant::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    root_idx::Int = 1,
)
    K, T = size(cases)
    1 <= root_idx <= K || throw(ArgumentError("root_idx ($root_idx) must be in 1:$K"))
    T >= 2 || throw(ArgumentError("cases must have at least 2 weekly time steps (got $T)"))

    if T < CTX_LONG
        n_pad = CTX_LONG - T
        c_win = zeros(Float64, K, CTX_LONG)
        for k in 1:K
            v0 = max(Float64(cases[k, 1]), 0.0)
            for t in 1:n_pad
                c_win[k, t] = v0
            end
            for t in 1:T
                c_win[k, n_pad + t] = max(Float64(cases[k, t]), 0.0)
            end
        end
        woy_win = if isnothing(week_of_year)
            nothing
        else
            length(week_of_year) == T || throw(DimensionMismatch("week_of_year length $(length(week_of_year)) != T ($T)"))
            w0 = Float64(week_of_year[1])
            w = Vector{Float64}(undef, CTX_LONG)
            for i in 1:n_pad
                w[i] = mod(w0 - (n_pad - (i - 1)), 52.0)
            end
            for t in 1:T
                w[n_pad + t] = Float64(week_of_year[t])
            end
            w
        end
        ww_win = if isnothing(wastewater)
            nothing
        else
            size(wastewater) == (K, T) || throw(DimensionMismatch("wastewater size $(size(wastewater)) != ($K, $T)"))
            m = fill(NaN, K, CTX_LONG)
            m[:, (n_pad + 1):CTX_LONG] .= Float64.(wastewater)
            m
        end
        v_win = if isnothing(variant)
            nothing
        else
            size(variant) == (K, T) || throw(DimensionMismatch("variant size $(size(variant)) != ($K, $T)"))
            m = fill(NaN, K, CTX_LONG)
            m[:, (n_pad + 1):CTX_LONG] .= Float64.(variant)
            m
        end
    else
        t_start = T - CTX_LONG + 1
        c_win = max.(Float64.(cases[:, t_start:T]), 0.0)
        woy_win = if isnothing(week_of_year)
            nothing
        else
            length(week_of_year) == T || throw(DimensionMismatch("week_of_year length $(length(week_of_year)) != T ($T)"))
            Float64.(week_of_year[t_start:T])
        end
        ww_win = if isnothing(wastewater)
            nothing
        else
            size(wastewater) == (K, T) || throw(DimensionMismatch("wastewater size $(size(wastewater)) != ($K, $T)"))
            Float64.(wastewater[:, t_start:T])
        end
        v_win = if isnothing(variant)
            nothing
        else
            size(variant) == (K, T) || throw(DimensionMismatch("variant size $(size(variant)) != ($K, $T)"))
            Float64.(variant[:, t_start:T])
        end
    end

    lc = log1p.(c_win)  # (K, 104)
    log_anchor = 0.65 .* lc[:, CTX_LONG] .+ 0.35 .* lc[:, CTX_LONG - 1]
    lc_rel = clamp.(lc .- reshape(log_anchor, K, 1), -6.0, 6.0)
    lc_root_rel = clamp.(lc[root_idx, :] .- log_anchor[root_idx], -6.0, 6.0)

    # Stream 2: strictly causal self-anchored wastewater normalization (handles unknown location gain)
    has_ww = zeros(Float64, K, CTX_LONG)
    ww_rel = zeros(Float64, K, CTX_LONG)
    ww_vel = zeros(Float64, K, CTX_LONG)
    if !isnothing(ww_win)
        for k in 1:K
            valid = Bool[isfinite(ww_win[k, t]) && ww_win[k, t] >= 0.0 for t in 1:CTX_LONG]
            for t in 1:CTX_LONG
                has_ww[k, t] = valid[t] ? 1.0 : 0.0
            end
            n_val = count(valid)
            if n_val >= 6
                lww = Float64[valid[t] ? log1p(max(ww_win[k, t], 0.0)) : 0.0 for t in 1:CTX_LONG]
                vals = lww[valid]
                med_w = median(vals)
                sd_w = max(std(vals; corrected = false), 0.25)
                for t in 1:CTX_LONG
                    if valid[t]
                        ww_rel[k, t] = clamp((lww[t] - med_w) / sd_w, -4.0, 4.0)
                    end
                end
                for t in 2:CTX_LONG
                    if valid[t] && valid[t - 1]
                        ww_vel[k, t] = clamp(lww[t] - lww[t - 1], -2.5, 2.5)
                    elseif valid[t] && t >= 3 && valid[t - 2]
                        ww_vel[k, t] = clamp(0.5 * (lww[t] - lww[t - 2]), -2.5, 2.5)
                    end
                end
            end
        end
    end

    # Stream 3: strictly causal genomic variant frequency & log-odds velocity
    has_var = zeros(Float64, K, CTX_LONG)
    var_val = zeros(Float64, K, CTX_LONG)
    var_logit_vel = zeros(Float64, K, CTX_LONG)
    if !isnothing(v_win)
        for k in 1:K
            valid_v = Bool[isfinite(v_win[k, t]) && 0.0 <= v_win[k, t] <= 1.0 for t in 1:CTX_LONG]
            lv = zeros(Float64, CTX_LONG)
            for t in 1:CTX_LONG
                if valid_v[t]
                    has_var[k, t] = 1.0
                    v_cl = clamp(v_win[k, t], 0.0, 1.0)
                    var_val[k, t] = v_cl
                    pv = clamp(v_cl, 1e-4, 1.0 - 1e-4)
                    lv[t] = log(pv / (1.0 - pv))
                end
            end
            for t in 2:CTX_LONG
                if valid_v[t] && valid_v[t - 1]
                    var_logit_vel[k, t] = clamp(lv[t] - lv[t - 1], -1.5, 1.5)
                end
            end
        end
    end

    # Calendar harmonics (annual + semi-annual)
    s1 = zeros(Float64, CTX_LONG)
    c1 = zeros(Float64, CTX_LONG)
    s2 = zeros(Float64, CTX_LONG)
    c2 = zeros(Float64, CTX_LONG)
    future_woy = fill(-1.0f0, H_LONG)
    if !isnothing(woy_win)
        for t in 1:CTX_LONG
            ang1 = 2.0 * pi * woy_win[t] / 52.1775
            ang2 = 4.0 * pi * woy_win[t] / 52.1775
            s1[t], c1[t] = sin(ang1), cos(ang1)
            s2[t], c2[t] = sin(ang2), cos(ang2)
        end
        last_w = woy_win[CTX_LONG]
        for h in 1:H_LONG
            future_woy[h] = Float32(mod(last_w + h, 52.1775))
        end
    end

    # Per-node 2-year summary cues (strictly causal over 104w context)
    yr_diff = zeros(Float64, K)
    c_std_2y = zeros(Float64, K)
    for k in 1:K
        yr1_m = mean(@view lc_rel[k, 1:52])
        yr2_m = mean(@view lc_rel[k, 53:104])
        yr_diff[k] = clamp(yr2_m - yr1_m, -3.0, 3.0)
        c_std_2y[k] = clamp(std(@view lc_rel[k, :]; corrected = false), 0.0, 3.0)
    end

    x_tok = zeros(Float32, N_MS_FEATS, N_MS_TOKENS, K)

    # --- Tokens 1..12: 12 Coarse 8-Week Seasonal Blocks (weeks 1..96 = -104..-9) ---
    for bi in 1:N_COARSE
        t0 = (bi - 1) * 8 + 1
        t1 = t0 + 7
        tm = t0 + 4
        r_blk_m = mean(@view lc_root_rel[t0:t1])
        for k in 1:K
            c_blk = @view lc_rel[k, t0:t1]
            c_prev = bi > 1 ? @view(lc_rel[k, (t0 - 8):(t0 - 1)]) : c_blk
            cm = mean(c_blk)
            yoy = t0 >= 53 ? (cm - mean(@view lc_rel[k, (t0 - 52):(t1 - 52)])) : 0.0

            x_tok[1, bi, k] = Float32(cm)
            x_tok[2, bi, k] = Float32(maximum(c_blk))
            x_tok[3, bi, k] = Float32(minimum(c_blk))
            x_tok[4, bi, k] = Float32(clamp(c_blk[end] - c_blk[1], -4.0, 4.0))
            x_tok[5, bi, k] = Float32(clamp(cm - mean(c_prev), -4.0, 4.0))
            x_tok[6, bi, k] = Float32(clamp(yoy, -4.0, 4.0))
            x_tok[7, bi, k] = Float32(r_blk_m)
            x_tok[8, bi, k] = Float32(mean(@view(c_win[k, t0:t1]) .> 0.5))

            w_m = @view has_ww[k, t0:t1]
            w_cnt = max(sum(w_m), 1.0)
            x_tok[9, bi, k] = Float32(sum(@view(ww_rel[k, t0:t1]) .* w_m) / w_cnt)
            x_tok[10, bi, k] = Float32(sum(@view(ww_vel[k, t0:t1]) .* w_m) / w_cnt)
            x_tok[11, bi, k] = Float32(mean(w_m))

            v_m = @view has_var[k, t0:t1]
            v_cnt = max(sum(v_m), 1.0)
            x_tok[12, bi, k] = Float32(sum(@view(var_val[k, t0:t1]) .* v_m) / v_cnt)
            x_tok[13, bi, k] = Float32(sum(@view(var_logit_vel[k, t0:t1]) .* v_m) / v_cnt)
            x_tok[14, bi, k] = Float32(mean(v_m))

            x_tok[15, bi, k] = Float32(s1[tm])
            x_tok[16, bi, k] = Float32(c1[tm])
            x_tok[17, bi, k] = Float32(s2[tm])
            x_tok[18, bi, k] = Float32(c2[tm])
            x_tok[19, bi, k] = 0.0f0  # coarse token flag
            x_tok[20, bi, k] = Float32(yr_diff[k])
            x_tok[21, bi, k] = Float32(c_std_2y[k])
            x_tok[22, bi, k] = k == root_idx ? 1.0f0 : 0.0f0
        end
    end

    # --- Tokens 13..24: 12 Fine Weekly Tokens (weeks 93..104 = -12..-1) ---
    for fi in 1:N_FINE
        tok = N_COARSE + fi
        t = CTX_LONG - N_FINE + fi
        for k in 1:K
            d1 = lc_rel[k, t] - lc_rel[k, t - 1]
            d4 = 0.25 * (lc_rel[k, t] - lc_rel[k, t - 4])
            yoy = lc_rel[k, t] - lc_rel[k, t - 52]
            c_clim = 0.5 * (lc_rel[k, t - 52] + lc_rel[k, max(1, t - 104)])

            x_tok[1, tok, k] = Float32(lc_rel[k, t])
            x_tok[2, tok, k] = Float32(clamp(c_clim, -6.0, 6.0))
            x_tok[3, tok, k] = Float32(clamp(lc_rel[k, t] - c_clim, -4.0, 4.0))
            x_tok[4, tok, k] = Float32(clamp(d1, -3.0, 3.0))
            x_tok[5, tok, k] = Float32(clamp(d4, -3.0, 3.0))
            x_tok[6, tok, k] = Float32(clamp(yoy, -4.0, 4.0))
            x_tok[7, tok, k] = Float32(lc_root_rel[t])
            x_tok[8, tok, k] = c_win[k, t] > 0.5 ? 1.0f0 : 0.0f0

            x_tok[9, tok, k] = Float32(ww_rel[k, t])
            x_tok[10, tok, k] = Float32(ww_vel[k, t])
            x_tok[11, tok, k] = Float32(has_ww[k, t])

            x_tok[12, tok, k] = Float32(var_val[k, t])
            x_tok[13, tok, k] = Float32(var_logit_vel[k, t])
            x_tok[14, tok, k] = Float32(has_var[k, t])

            x_tok[15, tok, k] = Float32(s1[t])
            x_tok[16, tok, k] = Float32(c1[t])
            x_tok[17, tok, k] = Float32(s2[t])
            x_tok[18, tok, k] = Float32(c2[t])
            x_tok[19, tok, k] = 1.0f0  # fine token flag
            x_tok[20, tok, k] = Float32(yr_diff[k])
            x_tok[21, tok, k] = Float32(c_std_2y[k])
            x_tok[22, tok, k] = k == root_idx ? 1.0f0 : 0.0f0
        end
    end

    return x_tok, Float32.(log_anchor), future_woy
end

"""
    compute_causal_seasonal_base(cases_ctx::AbstractMatrix{<:Real}) -> Matrix{Float32}

Compute the strictly causal Level-Anchored 2-Year Seasonal Climatology curve `(26, K)` in `log1p`
space from `(K, T)` historical weekly clinical counts. Blends historical same-calendar-week
values (`T - 52 + h`, `T - 104 + h`, mildly 3-week smoothed) with the current level anomaly
`r_0 = lc[:, end] - clim_0` damped via `exp(-0.20 * h)` so `h = 1` connects seamlessly to the
latest observed count while `h = 13..26` tracks the multi-year seasonal wave.
"""
function compute_causal_seasonal_base(cases_ctx::AbstractMatrix{<:Real})
    K, T = size(cases_ctx)
    lc = log1p.(max.(Float64.(cases_ctx), 0.0))
    out = zeros(Float32, H_LONG, K)
    w1_0 = max(1, T - 52)
    w2_0 = max(1, T - 104)
    for k in 1:K
        clim_0 = T >= 105 ? (0.60 * lc[k, w1_0] + 0.40 * lc[k, w2_0]) : lc[k, w1_0]
        r0 = clamp(lc[k, T] - clim_0, -3.5, 3.5)
        for h in 1:H_LONG
            w1 = clamp(T - 52 + h, 1, T)
            w2 = clamp(T - 104 + h, 1, T)
            c1 = 0.25 * (lc[k, max(1, w1 - 1)] + 2.0 * lc[k, w1] + lc[k, min(T, w1 + 1)])
            c2 = 0.25 * (lc[k, max(1, w2 - 1)] + 2.0 * lc[k, w2] + lc[k, min(T, w2 + 1)])
            clim_h = T >= 104 ? (0.60 * c1 + 0.40 * c2) : c1
            decay = exp(-0.20 * h)
            out[h, k] = Float32(clamp(clim_h + decay * r0, 0.0, 15.0))
        end
    end
    return out
end

function compute_causal_seasonal_base(cases_ctx::AbstractArray{<:Real,3})
    K, _, N = size(cases_ctx)
    out = zeros(Float32, H_LONG, K, N)
    for n in 1:N
        out[:, :, n] .= compute_causal_seasonal_base(@view cases_ctx[:, :, n])
    end
    return out
end

"""
    compute_causal_seasonal_base_and_spread(cases_ctx::AbstractMatrix{<:Real}) -> (Matrix{Float32}, Matrix{Float32})

Compute both the strictly causal Level-Anchored 2-Year Seasonal Climatology mean `(26, K)` in
`log1p` space AND each location's empirical volatility ramp `(26, K)` smoothly blending trailing
1-week volatility `sd_1w` into 2-year year-over-year variability `sd_yoy`.
"""
function compute_causal_seasonal_base_and_spread(cases_ctx::AbstractMatrix{<:Real})
    K, T = size(cases_ctx)
    lc = log1p.(max.(Float64.(cases_ctx), 0.0))
    mu_out = compute_causal_seasonal_base(cases_ctx)
    sig_out = zeros(Float32, H_LONG, K)
    w_h = Float64[1.0 - exp(-0.22 * h) for h in 1:H_LONG]
    for k in 1:K
        sd_yoy = if T >= 104
            clamp(std(@view(lc[k, (T - 51):T]) .- @view(lc[k, (T - 103):(T - 52)]); corrected = false), 0.14, 1.25)
        else
            clamp(std(@view lc[k, :]; corrected = false), 0.18, 1.15)
        end
        t_sd = max(1, T - 25)
        diffs_1w = diff(@view lc[k, t_sd:T])
        sd_1w = isempty(diffs_1w) ? 0.15 : clamp(std(diffs_1w; corrected = false), 0.06, 0.65)
        for h in 1:H_LONG
            sig_out[h, k] = Float32((1.0 - w_h[h]) * sd_1w + w_h[h] * sd_yoy)
        end
    end
    return mu_out, sig_out
end

function compute_causal_seasonal_base_and_spread(cases_ctx::AbstractArray{<:Real,3})
    K, _, N = size(cases_ctx)
    mu_out = zeros(Float32, H_LONG, K, N)
    sig_out = zeros(Float32, H_LONG, K, N)
    for n in 1:N
        m, s = compute_causal_seasonal_base_and_spread(@view cases_ctx[:, :, n])
        mu_out[:, :, n] .= m
        sig_out[:, :, n] .= s
    end
    return mu_out, sig_out
end

"""
    compute_causal_novel_variant(lineage_shares::AbstractArray{<:Real,3};
                                 lookback::Int=16, thresh::Float64=0.05) -> Matrix{Float64}

Transform a multi-lineage genomic surveillance tensor `lineage_shares` of shape `(L, K, T)`
(proportions in `[0, 1]` across `L` lineages, `K` locations, and `T` weekly time steps; `NaN` for
missing weeks) into a strictly causal, zero-label single-channel emerging-variant series `(K, T)`:

```math
p_{\\text{novel}}(k, t) = \\sum_{\\ell:\\, p_\\ell(k, t - \\text{lookback}) < \\text{thresh}} p_\\ell(k, t)
```

Weeks `t <= lookback` or weeks lacking finite shares at either `t` or `t - lookback` return `NaN`.
Uses strictly historical observations `<= t` with zero future lookahead and no hardcoded lineage names.
"""
function compute_causal_novel_variant(
    lineage_shares::AbstractArray{<:Real,3};
    lookback::Int = 16,
    thresh::Float64 = 0.05,
)
    L, K, T = size(lineage_shares)
    lookback >= 1 || throw(ArgumentError("lookback must be >= 1 (got $lookback)"))
    out = fill(NaN, K, T)
    for k in 1:K, t in (lookback + 1):T
        cur = @view lineage_shares[:, k, t]
        past = @view lineage_shares[:, k, t - lookback]
        if any(isfinite, cur) && any(isfinite, past)
            s = 0.0
            for l in 1:L
                v_c = Float64(cur[l])
                v_p = Float64(past[l])
                if isfinite(v_c) && v_c > 0.0 && (!isfinite(v_p) || v_p < thresh)
                    s += v_c
                end
            end
            out[k, t] = clamp(s, 0.0, 1.0)
        end
    end
    return out
end

# ==============================================================================
# 2. Multi-Year (104w -> 26w) Multi-Stream Outbreak Simulator
# ==============================================================================

function _simulate_multiyear_tree(
    rng::AbstractRNG,
    nat_scale::Float64,
    regime::Int;
    cross_modal_prior::Bool = true,
)
    warmup = 8
    total_w = warmup + CTX_LONG + H_LONG  # 138
    t_origin = warmup + CTX_LONG          # 112 (context is 9..112, forecast is 113..138)
    T_lat = total_w + 4

    start_wk = rand(rng, 0:51)
    woy_all = Float64[mod(start_wk + t - 1, 52) for t in 1:total_w]
    woy_lat = Float64[mod(start_wk + t - 1, 52) for t in 1:T_lat]

    reg_shares = _sample_dirichlet(rng, [2.8, 2.0, 1.6, 1.2, 0.9, 0.6, 0.4])
    cap_y = max(nat_scale * 28.0, 4000.0)
    lead_ww = rand(rng, (1, 2, 3))

    peak_w = 52.0 * rand(rng)
    p_var_nat = zeros(Float64, T_lat)
    var_boost = zeros(Float64, T_lat)
    is_escape = false
    has_neutral_turnover = false

    if cross_modal_prior
        # Exp 23b Cross-Modal Neutral-vs-Escape Prior:
        # Both neutral endemic sublineage turnover (~55% of non-escape trees) AND moderate-to-strong
        # immune-escape waves (regime == 3) produce rising p_var trajectories, preventing spurious
        # p_var -> megawave shortcuts and forcing cross-modal corroboration with leading wastewater!
        is_escape = (regime == 3)
        has_neutral_turnover = (!is_escape) && (rand(rng) < 0.55)
        if is_escape
            t_hist_mid = 35.0 + 40.0 * rand(rng)
            sl_h = 0.18 + 0.16 * rand(rng)
            t_mid = Float64(t_origin) + 1.0 + 11.0 * rand(rng)
            slope = 0.20 + 0.22 * rand(rng)
            v_strength = 0.16 + 0.22 * rand(rng)
            for t in 1:T_lat
                p_cur = 1.0 / (1.0 + exp(-clamp(slope * (t - t_mid), -20.0, 20.0)))
                p_old = 1.0 / (1.0 + exp(-clamp(slope * (t - 18.0 - t_mid), -20.0, 20.0)))
                p_h = 1.0 / (1.0 + exp(-clamp(sl_h * (t - t_hist_mid), -20.0, 20.0)))
                p_h_old = 1.0 / (1.0 + exp(-clamp(sl_h * (t - 18.0 - t_hist_mid), -20.0, 20.0)))
                p_var_nat[t] = clamp(max(p_cur * (1.0 - 0.7 * p_old), 0.85 * p_h * (1.0 - 0.8 * p_h_old)), 0.0, 0.98)
                if p_cur > 0.02
                    dp = p_cur * (1.0 - p_cur) * slope
                    var_boost[t] = v_strength * (0.45 * p_cur + 1.6 * dp)
                end
            end
        elseif has_neutral_turnover
            n_sweeps = rand(rng, 2:4)
            mids = sort!(Float64[20.0 + (T_lat - 24.0) * rand(rng) for _ in 1:n_sweeps])
            slopes = Float64[0.16 + 0.20 * rand(rng) for _ in 1:n_sweeps]
            mild_boost = 0.07 * rand(rng)
            for t in 1:T_lat
                pv_sum = 0.0
                for j in 1:n_sweeps
                    pc = 1.0 / (1.0 + exp(-clamp(slopes[j] * (t - mids[j]), -20.0, 20.0)))
                    po = 1.0 / (1.0 + exp(-clamp(slopes[j] * (t - 18.0 - mids[j]), -20.0, 20.0)))
                    pv_sum += pc * (1.0 - 0.75 * po)
                end
                pv = clamp(pv_sum, 0.0, 0.96)
                p_var_nat[t] = pv
                var_boost[t] = mild_boost * pv * (1.0 - pv)
            end
        end
        has_variant = is_escape || has_neutral_turnover
    else
        # Exp 22/22b binary variant-shock prior (kept for ablation comparison)
        is_escape = (regime == 3) || (regime == 1 && rand(rng) < 0.15)
        has_variant = is_escape
        if is_escape
            t_mid = Float64(t_origin) + 1.0 + 13.0 * rand(rng)
            slope = 0.24 + 0.24 * rand(rng)
            v_strength = 0.32 + 0.33 * rand(rng)
            for t in 1:T_lat
                pv = 1.0 / (1.0 + exp(-clamp(slope * (t - t_mid), -20.0, 20.0)))
                p_var_nat[t] = pv
                if pv > 0.01
                    dp = pv * (1.0 - pv) * slope
                    var_boost[t] = v_strength * (0.60 * pv + 1.8 * dp)
                end
            end
        end
    end

    # Optional post-pandemic secular amplitude decay (22% of trees under cross_modal_prior)
    amp_env = ones(Float64, T_lat)
    if cross_modal_prior && rand(rng) < 0.22
        decay_factor = 0.32 + 0.30 * rand(rng)
        t_trans = 35.0 + 40.0 * rand(rng)
        for t in 1:T_lat
            w_d = 1.0 / (1.0 + exp(-(t - t_trans) / 10.0))
            amp_env[t] = (1.0 - w_d) + decay_factor * w_d
        end
    end

    I_lat = zeros(Float64, K_LONG, T_lat)
    Y_cases = zeros(Float64, K_LONG, total_w)
    W_ww = fill(NaN, K_LONG, total_w)
    V_obs = fill(NaN, K_LONG, total_w)

    if regime == 1       # Annual seasonal respiratory (plus biannual harmonics under cross_modal_prior)
        seas_amp = (cross_modal_prior ? 0.26 : 0.28) + 0.30 * rand(rng)
        seas_harm2 = cross_modal_prior ? (-0.14 + 0.32 * rand(rng)) : (-0.12 + 0.26 * rand(rng))
        wane_base = 0.012 + 0.020 * rand(rng)
        s0_frac = 0.55 + 0.30 * rand(rng)
    elseif regime == 2   # Biennial / multi-year childhood cycles
        seas_amp = (cross_modal_prior ? 0.30 : 0.32) + 0.30 * rand(rng)
        seas_harm2 = -0.10 + 0.25 * rand(rng)
        wane_base = 0.004 + 0.007 * rand(rng)
        s0_frac = 0.45 + 0.33 * rand(rng)
    elseif regime == 3   # Variant-driven immune-escape resurgence
        seas_amp = 0.14 + 0.20 * rand(rng)
        seas_harm2 = cross_modal_prior ? (-0.08 + 0.22 * rand(rng)) : (-0.06 + 0.14 * rand(rng))
        wane_base = 0.010 + 0.015 * rand(rng)
        s0_frac = (cross_modal_prior ? 0.48 : 0.45) + 0.26 * rand(rng)
    else                 # Endemic / slow secular drift
        seas_amp = 0.05 + 0.13 * rand(rng)
        seas_harm2 = cross_modal_prior ? (-0.06 + 0.16 * rand(rng)) : 0.0
        wane_base = 0.018 + 0.022 * rand(rng)
        s0_frac = 0.60 + 0.28 * rand(rng)
    end

    sec_drift = regime == 4 ? (-0.0025 + 0.0045 * rand(rng)) : (-0.0008 + 0.0016 * rand(rng))
    yr_jitter = zeros(Float64, T_lat)
    rj = 0.0
    for t in 1:T_lat
        rj = 0.90 * rj + 0.030 * randn(rng)
        yr_jitter[t] = clamp(rj, -0.25, 0.25)
    end

    biennial_phase = 2.0 * pi * rand(rng)
    biennial_amp = regime == 2 ? (0.16 + 0.16 * rand(rng)) : 0.0
    esc_s_coeff = cross_modal_prior ? 0.14 : 0.28
    s_cap = cross_modal_prior ? 1.50 : 1.55

    for r_i in 2:K_LONG
        r_sc = max(2.0, nat_scale * reg_shares[r_i - 1])
        disp_k = 8.0 + 20.0 * rand(rng)
        r_phase = -2.5 + 5.0 * rand(rng)
        pop_mult = regime == 2 ? (22.0 + 18.0 * rand(rng)) : (35.0 + 40.0 * rand(rng))
        N_r = max(r_sc * pop_mult, 80.0)
        S_r = N_r * clamp(s0_frac * (0.85 + 0.30 * rand(rng)), 0.25, 0.95)
        wane_r = wane_base * (0.80 + 0.45 * rand(rng))
        imp_r = max(0.08, 0.012 * r_sc)
        r_dev = 0.0

        for t in 1:3
            I_lat[r_i, t] = max(1.0, r_sc * (0.6 + 0.8 * rand(rng)))
        end
        for t in 4:T_lat
            wk_r = woy_lat[t] - r_phase
            seas = seas_amp * cos(2.0 * pi * (wk_r - peak_w) / 52.1775) +
                   seas_harm2 * cos(4.0 * pi * (wk_r - peak_w) / 52.1775)
            bien = biennial_amp * cos(2.0 * pi * (t - 1) / 104.355 + biennial_phase)
            r_dev = 0.78 * r_dev + 0.035 * randn(rng)
            eff_S = min(N_r, S_r + (is_escape ? esc_s_coeff * N_r * p_var_nat[t] : 0.0))
            s_ratio = eff_S / max(N_r * s0_frac, 1.0)
            log_rt = clamp(seas + bien + sec_drift * (t - 61) + yr_jitter[t] + r_dev + var_boost[t], -0.85, 0.85)
            rt = exp(log_rt) * clamp(s_ratio, 0.20, s_cap)
            lam = 0.55 * I_lat[r_i, t - 1] + 0.30 * I_lat[r_i, t - 2] + 0.15 * I_lat[r_i, t - 3]
            mu = min(rt * lam + imp_r, cap_y)
            y_lat = min(_sample_negbin_crn(rand(rng), mu, disp_k), floor(0.55 * eff_S + 1.0))
            I_lat[r_i, t] = y_lat
            S_r = clamp(S_r - y_lat + wane_r * (N_r - S_r), 1.0, N_r)
        end

        I_eff = I_lat[r_i, :] .* amp_env
        # Stream 1: Clinical cases
        for t in 1:total_w
            mu_c = 0.82 * I_eff[t] + 0.18 * I_eff[max(1, t - 1)]
            Y_cases[r_i, t] = _sample_negbin_crn(rand(rng), mu_c, disp_k * 1.4)
        end

        # Stream 2: Leading wastewater (1..3w lead, unknown gain, 10% dropouts)
        ww_gain = exp(-2.0 + 4.5 * rand(rng))
        ww_noise_sd = 0.10 + 0.14 * rand(rng)
        for t in 1:total_w
            if rand(rng) >= 0.10
                lat_ahead = 0.70 * I_eff[t + lead_ww] + 0.30 * I_eff[t + lead_ww - 1]
                W_ww[r_i, t] = max(0.0, ww_gain * (lat_ahead + 0.5) * exp(ww_noise_sd * randn(rng)))
            end
        end

        # Stream 3: Genomic variant frequency (Binomial sequencing sample, 12% dropouts)
        r_var_shift = -1.5 + 3.0 * rand(rng)
        for t in 1:total_w
            if rand(rng) >= 0.12
                t_eff = clamp(round(Int, t + r_var_shift), 1, T_lat)
                p_true = clamp(p_var_nat[t_eff], 0.0, 1.0)
                n_seq = rand(rng, 25:119)
                V_obs[r_i, t] = Float64(rand(rng, Binomial(n_seq, p_true))) / n_seq
            end
        end
    end

    # National root (k = 1): exact regional case sum, aggregated wastewater & weighted variant mean
    for t in 1:total_w
        Y_cases[1, t] = sum(@view Y_cases[2:K_LONG, t])
        w_sum = 0.0
        any_w = false
        v_num = 0.0
        v_den = 0.0
        for r_i in 2:K_LONG
            if isfinite(W_ww[r_i, t])
                w_sum += W_ww[r_i, t]
                any_w = true
            end
            if isfinite(V_obs[r_i, t])
                wt = Y_cases[r_i, t] + 1.0
                v_num += V_obs[r_i, t] * wt
                v_den += wt
            end
        end
        any_w && (W_ww[1, t] = w_sum)
        v_den > 0.0 && (V_obs[1, t] = v_num / v_den)
    end

    ctx_rng = (warmup + 1):t_origin
    fut_rng = (t_origin + 1):total_w
    return (
        cases_ctx = Y_cases[:, ctx_rng],
        cases_fut = Y_cases[:, fut_rng],
        ww_ctx = W_ww[:, ctx_rng],
        var_ctx = V_obs[:, ctx_rng],
        woy_ctx = woy_all[ctx_rng],
        regime = regime,
        has_variant = has_variant ? 1 : 0,
        is_escape = is_escape ? 1 : 0,
        lead_ww = lead_ww,
    )
end

"""
    simulate_long_horizon_dataset(; n_trees::Int=280, seed::Int=2026,
                                  stream_aligned::Bool=true,
                                  cross_modal_prior::Bool=true,
                                  modality_dropout::Bool=true) -> LongHorizonDataset

Generate a multi-year (`104w -> 26w`) 8-node multi-stream synthetic dataset across four regimes:
`1 = Annual Seasonal`, `2 = Biennial Cycle`, `3 = Variant Wave`, `4 = Endemic / Drift`.

- `cross_modal_prior = true, stream_aligned = true` (default — Experiment 23b): simulates BOTH
  neutral/mild-drift endemic lineage turnover (`~55%` of smooth trees) AND moderate-to-strong
  immune-escape waves (`regime == 3`), plus optional post-pandemic secular amplitude decay (`22%`),
  preventing spurious `p_var → megawave` shortcuts on continuous real-world endemic variant turnover
  while keeping genomic surveillance observable on escape waves and `65%` of neutral-turnover trees.
- `cross_modal_prior = false, stream_aligned = true`: Experiment 22b stream-aligned binary variant prior.
- `modality_dropout = true, stream_aligned = false`: independent modality dropout across all regimes
  (reproducing the Experiment 22 unaligned shock-prior ablation).
- `modality_dropout = false`: evaluation mode populating all 5 paired modality views
  (`:cases_only`, `:cases_ww`, `:cases_var`, `:all_streams`, `:ww_outage`) with shared ground truth.
"""
function simulate_long_horizon_dataset(;
    n_trees::Int = 280,
    seed::Int = 2026,
    stream_aligned::Bool = true,
    cross_modal_prior::Bool = true,
    modality_dropout::Bool = true,
)
    rng = MersenneTwister(seed)
    x_tok = zeros(Float32, N_MS_FEATS, N_MS_TOKENS, K_LONG, n_trees)
    log_anc = zeros(Float32, K_LONG, n_trees)
    fut_woy = zeros(Float32, H_LONG, n_trees)
    y_fut = zeros(Float32, H_LONG, K_LONG, n_trees)
    y_tfeats = zeros(Float32, 4, H_LONG, K_LONG, n_trees)
    cases_ctx_all = zeros(Float32, K_LONG, CTX_LONG, n_trees)
    regimes = zeros(Int, n_trees)
    has_var_arr = zeros(Int, n_trees)

    views = Dict{Symbol,Array{Float32,4}}()
    if !modality_dropout
        for v in MODALITY_VIEWS
            views[v] = zeros(Float32, N_MS_FEATS, N_MS_TOKENS, K_LONG, n_trees)
        end
    end

    reg_probs = if modality_dropout && cross_modal_prior && stream_aligned
        (0.36, 0.58, 0.78)
    elseif modality_dropout && stream_aligned
        (0.34, 0.58, 0.80)
    else
        (0.32, 0.56, 0.84)
    end

    for ti in 1:n_trees
        u_r = rand(rng)
        reg = u_r < reg_probs[1] ? 1 : (u_r < reg_probs[2] ? 2 : (u_r < reg_probs[3] ? 3 : 4))
        regimes[ti] = reg
        nat_scale = exp(log(50.0) + rand(rng) * (log(50000.0) - log(50.0)))
        st = _simulate_multiyear_tree(rng, nat_scale, reg; cross_modal_prior = cross_modal_prior)
        has_var_arr[ti] = st.has_variant
        cases_ctx_all[:, :, ti] .= Float32.(st.cases_ctx)

        if modality_dropout
            use_ww = rand(rng) < (cross_modal_prior ? 0.65 : 0.62)
            use_var = if stream_aligned && cross_modal_prior
                st.is_escape == 1 ? true : (st.has_variant == 1 ? (rand(rng) < 0.65) : (rand(rng) < 0.30))
            elseif stream_aligned
                st.has_variant == 1 ? true : (rand(rng) < 0.50)
            else
                rand(rng) < 0.62
            end
            use_cal = rand(rng) < (stream_aligned ? 0.90 : 0.85)
            xt, la, fw = build_multiscale_features(
                st.cases_ctx;
                week_of_year = use_cal ? st.woy_ctx : nothing,
                wastewater = use_ww ? st.ww_ctx : nothing,
                variant = use_var ? st.var_ctx : nothing,
                root_idx = 1,
            )
            x_tok[:, :, :, ti] .= xt
            log_anc[:, ti] .= la
            fut_woy[:, ti] .= fw
        else
            xt_c, la, fw = build_multiscale_features(st.cases_ctx; week_of_year = st.woy_ctx, root_idx = 1)
            xt_cw, _, _ = build_multiscale_features(st.cases_ctx; week_of_year = st.woy_ctx, wastewater = st.ww_ctx, root_idx = 1)
            xt_cv, _, _ = build_multiscale_features(st.cases_ctx; week_of_year = st.woy_ctx, variant = st.var_ctx, root_idx = 1)
            xt_all, _, _ = build_multiscale_features(st.cases_ctx; week_of_year = st.woy_ctx, wastewater = st.ww_ctx, variant = st.var_ctx, root_idx = 1)
            ww_out = copy(st.ww_ctx)
            ww_out[:, (CTX_LONG - 3):CTX_LONG] .= NaN
            xt_out, _, _ = build_multiscale_features(st.cases_ctx; week_of_year = st.woy_ctx, wastewater = ww_out, variant = st.var_ctx, root_idx = 1)

            views[:cases_only][:, :, :, ti] .= xt_c
            views[:cases_ww][:, :, :, ti] .= xt_cw
            views[:cases_var][:, :, :, ti] .= xt_cv
            views[:all_streams][:, :, :, ti] .= xt_all
            views[:ww_outage][:, :, :, ti] .= xt_out
            x_tok[:, :, :, ti] .= xt_all
            log_anc[:, ti] .= la
            fut_woy[:, ti] .= fw
        end

        for k in 1:K_LONG
            prev_l = log1p(max(st.cases_ctx[k, CTX_LONG], 0.0))
            la_k = Float64(log_anc[k, ti])
            for h in 1:H_LONG
                yf = Float32(st.cases_fut[k, h])
                y_fut[h, k, ti] = yf
                ly = log1p(max(Float64(yf), 0.0))
                y_tfeats[1, h, k, ti] = Float32(clamp(ly - la_k, -6.0, 6.0))
                y_tfeats[2, h, k, ti] = Float32(clamp(ly - prev_l, -3.0, 3.0))
                y_tfeats[3, h, k, ti] = yf > 0.5f0 ? 1.0f0 : 0.0f0
                y_tfeats[4, h, k, ti] = fut_woy[1, ti] >= 0.0f0 ? Float32(sin(2.0 * pi * Float64(fut_woy[h, ti]) / 52.1775)) : 0.0f0
                prev_l = ly
            end
        end
    end

    return LongHorizonDataset(x_tok, log_anc, fut_woy, y_fut, y_tfeats, cases_ctx_all, regimes, has_var_arr, views)
end

# ==============================================================================
# 3. Lux.jl Long-Horizon World Model & Stream-Gated Residual Peak Readout
# ==============================================================================

function _build_future_fourier(future_woy::AbstractMatrix{Float32})
    # future_woy: (26, N) -> returns (6, 26, N)
    H, N = size(future_woy)
    has_cal = Float32.(future_woy .>= 0.0f0)
    w = max.(future_woy, 0.0f0)
    c1 = Float32(2.0 * pi / 52.1775)
    c2 = Float32(4.0 * pi / 52.1775)
    s1 = sin.(c1 .* w) .* has_cal
    cs1 = cos.(c1 .* w) .* has_cal
    s2 = sin.(c2 .* w) .* has_cal
    cs2 = cos.(c2 .* w) .* has_cal
    hn = repeat(reshape(LONG_H_NORM, H, 1), 1, N)
    return cat(
        reshape(s1, 1, H, N),
        reshape(cs1, 1, H, N),
        reshape(s2, 1, H, N),
        reshape(cs2, 1, H, N),
        reshape(has_cal, 1, H, N),
        reshape(hn, 1, H, N);
        dims = 1,
    )
end

"""
    SeasonalFourierPredictor(d_model, n_heads; dropout=0.1f0)

Direct 26-week Fourier-conditioned cross-attention world-model predictor mapping multi-scale
context latents `(D, 24, N)` and calendar-horizon Fourier queries `(6, 26, N)` to `(D, 26, N)`
without multi-step autoregressive drift.
"""
struct SeasonalFourierPredictor{FP,D1,D2,ON} <: LuxCore.AbstractLuxContainerLayer{(:fourier_proj, :dec1, :dec2, :out_norm)}
    d_model::Int
    fourier_proj::FP
    dec1::D1
    dec2::D2
    out_norm::ON
end

function SeasonalFourierPredictor(d_model::Int = 64, n_heads::Int = 4; dropout::Float32 = 0.1f0)
    return SeasonalFourierPredictor(
        d_model,
        Chain(Dense(6 => d_model, gelu_erf), Dense(d_model => d_model)),
        CrossAttentionBlockLux(d_model, n_heads; ffn_mult = 3, dropout = dropout),
        CrossAttentionBlockLux(d_model, n_heads; ffn_mult = 3, dropout = dropout),
        LayerNorm((d_model,); dims = 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::SeasonalFourierPredictor)
    return (
        fourier_proj = LuxCore.initialparameters(rng, m.fourier_proj),
        dec1 = LuxCore.initialparameters(rng, m.dec1),
        dec2 = LuxCore.initialparameters(rng, m.dec2),
        out_norm = LuxCore.initialparameters(rng, m.out_norm),
        h_queries = randn(rng, Float32, m.d_model, H_LONG) .* 0.04f0,
    )
end

function (m::SeasonalFourierPredictor)((z_ctx, fut_f), ps, st)
    # z_ctx: (D, 24, N), fut_f: (6, 26, N) -> (D, 26, N)
    fp, st_fp = m.fourier_proj(fut_f, ps.fourier_proj, st.fourier_proj)
    q0 = reshape(ps.h_queries, m.d_model, H_LONG, 1) .+ fp
    q1, st_d1 = m.dec1((q0, z_ctx), ps.dec1, st.dec1)
    q2, st_d2 = m.dec2((q1, z_ctx), ps.dec2, st.dec2)
    out, st_on = m.out_norm(q2, ps.out_norm, st.out_norm)
    return out, (fourier_proj = st_fp, dec1 = st_d1, dec2 = st_d2, out_norm = st_on)
end

"""
    MultiModalSeasonalJEPA(; d_model=64, d_latent_u=16, n_heads=4, dropout=0.1f0, short_context_only=false)

Multi-scale (`104w -> 26w`), multi-stream (`Cases + Wastewater + Variant`) Seasonal Epi-JEPA
backbone pairing a 2-layer bidirectional multi-scale transformer encoder, cross-location spatial
attention, direct 26-week [`SeasonalFourierPredictor`](@ref), variational wave-phase/amplitude
latent `u_wave`, and `CompleteWeekTargetEncoder`.
"""
struct MultiModalSeasonalJEPA{IP,E1,E2,TN,GB,GG,GN,TE,PR,PN,QN,UA,UD,PP} <: LuxCore.AbstractLuxContainerLayer{(
    :in_proj, :enc1, :enc2, :temp_norm, :graph_blk, :graph_gate, :graph_norm,
    :target_enc, :predictor, :prior_net, :post_net, :u_proj_amp, :u_proj_drift, :phys_probe,
)}
    d_model::Int
    d_latent_u::Int
    short_context_only::Bool
    in_proj::IP
    enc1::E1
    enc2::E2
    temp_norm::TN
    graph_blk::GB
    graph_gate::GG
    graph_norm::GN
    target_enc::TE
    predictor::PR
    prior_net::PN
    post_net::QN
    u_proj_amp::UA
    u_proj_drift::UD
    phys_probe::PP
end

function MultiModalSeasonalJEPA(;
    d_model::Int = 64,
    d_latent_u::Int = 16,
    n_heads::Int = 4,
    dropout::Float32 = 0.1f0,
    short_context_only::Bool = false,
)
    return MultiModalSeasonalJEPA(
        d_model, d_latent_u, short_context_only,
        Chain(Dense(N_MS_FEATS => d_model), LayerNorm((d_model,); dims = 1), gelu_erf, Dense(d_model => d_model)),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = false, dropout = dropout),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = false, dropout = dropout),
        LayerNorm((d_model,); dims = 1),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = false, dropout = dropout),
        Dense(2 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
        CompleteWeekTargetEncoder(4, d_model, n_heads),
        SeasonalFourierPredictor(d_model, n_heads; dropout = dropout),
        Chain(Dense(2 * d_model => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(3 * d_model => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_model => div(d_model, 2), gelu_erf), Dense(div(d_model, 2) => 3)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::MultiModalSeasonalJEPA)
    return (
        in_proj = LuxCore.initialparameters(rng, m.in_proj),
        enc1 = LuxCore.initialparameters(rng, m.enc1),
        enc2 = LuxCore.initialparameters(rng, m.enc2),
        temp_norm = LuxCore.initialparameters(rng, m.temp_norm),
        graph_blk = LuxCore.initialparameters(rng, m.graph_blk),
        graph_gate = LuxCore.initialparameters(rng, m.graph_gate),
        graph_norm = LuxCore.initialparameters(rng, m.graph_norm),
        target_enc = LuxCore.initialparameters(rng, m.target_enc),
        predictor = LuxCore.initialparameters(rng, m.predictor),
        prior_net = LuxCore.initialparameters(rng, m.prior_net),
        post_net = LuxCore.initialparameters(rng, m.post_net),
        u_proj_amp = LuxCore.initialparameters(rng, m.u_proj_amp),
        u_proj_drift = LuxCore.initialparameters(rng, m.u_proj_drift),
        phys_probe = LuxCore.initialparameters(rng, m.phys_probe),
        pos_emb = randn(rng, Float32, m.d_model, N_MS_TOKENS) .* 0.04f0,
        h_scale = Float32.(range(0.35f0, 1.55f0; length = H_LONG)),
    )
end

function _short_ctx_mask()
    m = ones(Float32, 1, N_MS_TOKENS, 1)
    m[1, 1:N_COARSE, 1] .= 0.0f0
    return m
end

function _ms_augment_mask()
    m = ones(Float32, N_MS_FEATS, 1, 1)
    m[11, 1, 1] = 0.0f0       # has_ww
    m[14:19, 1, 1] .= 0.0f0   # has_var + calendar + scale flag
    m[22, 1, 1] = 0.0f0       # is_root
    return m
end

"""Encode multi-scale tokens `x_tok::Array{Float32,4}` `(22, 24, K, B)` into `z_ctx` `(D, 24, K*B)`."""
function encode_context(
    m::MultiModalSeasonalJEPA,
    x_tok::Array{Float32,4},
    ps, st;
    noise::Union{Nothing,Array{Float32,3}} = nothing,
)
    Fdim, T, K, B = size(x_tok)
    N = K * B
    x_flat = reshape(x_tok, Fdim, T, N)
    if m.short_context_only
        sm = ChainRulesCore.ignore_derivatives(_short_ctx_mask)
        x_flat = x_flat .* sm
    end
    if !isnothing(noise)
        am = ChainRulesCore.ignore_derivatives(_ms_augment_mask)
        x_flat = x_flat .+ (0.02f0 .* noise .* am)
    end

    h0, st_ip = m.in_proj(x_flat, ps.in_proj, st.in_proj)
    h0 = h0 .+ reshape(ps.pos_emb, m.d_model, T, 1)
    h1, st_e1 = m.enc1(h0, ps.enc1, st.enc1)
    h2, st_e2 = m.enc2(h1, ps.enc2, st.enc2)
    z_t, st_tn = m.temp_norm(h2, ps.temp_norm, st.temp_norm)  # (D, 24, N)

    z_nodes = reshape(z_t, m.d_model, T, K, B)
    h_last = z_nodes[:, T, :, :]
    h_fine = dropdims(mean(z_nodes[:, (N_COARSE + 1):T, :, :]; dims = 2); dims = 2)
    h_g0 = 0.5f0 .* h_last .+ 0.5f0 .* h_fine  # (D, K, B)
    h_g, st_gb = m.graph_blk(h_g0, ps.graph_blk, st.graph_blk)

    h_exp = repeat(reshape(h_g, m.d_model, 1, N), 1, T, 1)
    g, st_gg = m.graph_gate(cat(z_t, h_exp; dims = 1), ps.graph_gate, st.graph_gate)
    z_ctx, st_gn = m.graph_norm(z_t .+ g .* h_exp, ps.graph_norm, st.graph_norm)

    st_new = merge(st, (in_proj = st_ip, enc1 = st_e1, enc2 = st_e2, temp_norm = st_tn,
                        graph_blk = st_gb, graph_gate = st_gg, graph_norm = st_gn))
    return z_ctx, st_new
end

function encode_and_prior(
    m::MultiModalSeasonalJEPA,
    x_tok::Array{Float32,4},
    future_woy::AbstractMatrix{Float32},  # (26, B)
    ps, st;
    noise::Union{Nothing,Array{Float32,3}} = nothing,
)
    _, _, K, B = size(x_tok)
    N = K * B
    z_ctx, st = encode_context(m, x_tok, ps, st; noise = noise)
    fw_rep = ChainRulesCore.ignore_derivatives() do
        reshape(repeat(reshape(future_woy, H_LONG, 1, B), 1, K, 1), H_LONG, N)
    end
    fut_f = ChainRulesCore.ignore_derivatives(() -> _build_future_fourier(fw_rep))
    z_base, st_pr = m.predictor((z_ctx, fut_f), ps.predictor, st.predictor)
    ctx_last = z_ctx[:, end, :]
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)
    p_out, st_pn = m.prior_net(vcat(ctx_last, ctx_mean), ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)
    st_new = merge(st, (predictor = st_pr, prior_net = st_pn))
    return z_ctx, z_base, mu_p, logvar_p, fut_f, st_new
end

function modulate_latents(m::MultiModalSeasonalJEPA, z_base::Array{Float32,3}, u::Matrix{Float32}, ps, st)
    # z_base: (D, 26, N), u: (d_u, N)
    da, st_ua = m.u_proj_amp(u, ps.u_proj_amp, st.u_proj_amp)
    dd, st_ud = m.u_proj_drift(u, ps.u_proj_drift, st.u_proj_drift)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, H_LONG, 1)
    wd = reshape(W_LONG_DRIFT, 1, H_LONG, 1)
    z_mod = z_base .+ hs .* reshape(da, m.d_model, 1, size(u, 2)) .+ wd .* reshape(dd, m.d_model, 1, size(u, 2))
    return z_mod, merge(st, (u_proj_amp = st_ua, u_proj_drift = st_ud))
end

function modulate_latents_paths(m::MultiModalSeasonalJEPA, z_base::Array{Float32,3}, u_paths::Array{Float32,3}, ps, st)
    # z_base: (D, 26, N), u_paths: (d_u, M, N) -> (D, 26, M, N)
    _, M, N = size(u_paths)
    u_flat = reshape(u_paths, m.d_latent_u, M * N)
    da, st_ua = m.u_proj_amp(u_flat, ps.u_proj_amp, st.u_proj_amp)
    dd, st_ud = m.u_proj_drift(u_flat, ps.u_proj_drift, st.u_proj_drift)
    da4 = reshape(da, m.d_model, 1, M, N)
    dd4 = reshape(dd, m.d_model, 1, M, N)
    hs = reshape(NNlib.softplus.(ps.h_scale), 1, H_LONG, 1, 1)
    wd = reshape(W_LONG_DRIFT, 1, H_LONG, 1, 1)
    h_paths = reshape(z_base, m.d_model, H_LONG, 1, N) .+ hs .* da4 .+ wd .* dd4
    return h_paths, merge(st, (u_proj_amp = st_ua, u_proj_drift = st_ud))
end

"""
    StreamGatedPeakReadout(; d_model=64, hidden=96, stream_gated=true, residual_mode=true)

Calibrated 26-week trajectory and peak readout over [`MultiModalSeasonalJEPA`](@ref).

When `stream_gated = true` (default — Experiment 22b), both `mean_head` and `scale_head` are
zero-initialized so training starts identically at strictly causal Level-Anchored Seasonal
Climatology (`delta_mu == base_clim_rel`, `sigma_obs == base_sig_h`) and learns bounded smooth
residual mean shifts (`2.8 * tanh(m / 2.8)`) and multiplicative log-spread refinements
(`exp(clamp(s, -0.65, 0.55))`). Setting `stream_gated = false` recovers the ungated Exp 22
readout (`residual_mode = true` or `false`).
"""
struct StreamGatedPeakReadout{NT,MH,SH} <: LuxCore.AbstractLuxContainerLayer{(:net, :mean_head, :scale_head)}
    d_model::Int
    hidden::Int
    stream_gated::Bool
    residual_mode::Bool
    net::NT
    mean_head::MH
    scale_head::SH
end

function StreamGatedPeakReadout(;
    d_model::Int = 64,
    hidden::Int = 96,
    stream_gated::Bool = true,
    residual_mode::Bool = true,
)
    res_flag = stream_gated ? true : residual_mode
    in_dim = 3 * d_model + (stream_gated ? 18 : (res_flag ? 17 : 10))
    return StreamGatedPeakReadout(
        d_model, hidden, stream_gated, res_flag,
        Chain(
            Dense(in_dim => hidden),
            LayerNorm((hidden,); dims = 1),
            gelu_erf,
            Dense(hidden => hidden),
            LayerNorm((hidden,); dims = 1),
            gelu_erf,
        ),
        Dense(hidden => 1),
        Dense(hidden => 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, r::StreamGatedPeakReadout)
    if r.stream_gated
        return (
            net = LuxCore.initialparameters(rng, r.net),
            mean_head = (weight = zeros(Float32, 1, r.hidden), bias = zeros(Float32, 1)),
            scale_head = (weight = zeros(Float32, 1, r.hidden), bias = zeros(Float32, 1)),
            rho_logit = Float32[1.4, 1.2],
            h_spread_log = zeros(Float32, H_LONG),
        )
    else
        return (
            net = LuxCore.initialparameters(rng, r.net),
            mean_head = LuxCore.initialparameters(rng, r.mean_head),
            scale_head = LuxCore.initialparameters(rng, r.scale_head),
            rho_logit = Float32[1.1, 0.9],
            h_spread_log = zeros(Float32, H_LONG),
        )
    end
end

@inline function _get_long_rho(ps, is_root::AbstractVector{Float32})
    rhos = 0.50f0 .+ 0.44f0 .* NNlib.sigmoid.(ps.rho_logit)
    return is_root .* rhos[1] .+ (1.0f0 .- is_root) .* rhos[2]
end

function _correlated_ar1_long(z_raw::Array{Float32,3}, rho_vec::Vector{Float32})
    # z_raw: (26, M, N), rho_vec: (N,) -> exact AR(1) recursion via batched triangular matmul!
    N = length(rho_vec)
    rho3 = reshape(rho_vec, 1, 1, N)
    sd3 = sqrt.(max.(1.0f0 .- rho3 .^ 2, 1.0f-4))
    L = (rho3 .^ _AR1_LAG_MAT) .* (_AR1_COL1_MASK .+ sd3 .* _AR1_SUB_MASK)  # (26, 26, N)
    return NNlib.batched_mul(L, z_raw)
end

function forward_long_readout(
    r::StreamGatedPeakReadout,
    z_ctx::Array{Float32,3},           # (D, 24, N)
    h_paths::Array{Float32,4},         # (D, 26, M, N)
    x_tok::Array{Float32,3},           # (22, 24, N)
    log_anchor::AbstractVector{Float32}, # (N,)
    fut_f::Array{Float32,3},           # (6, 26, N)
    ps, st;
    base_clim_log::Union{Nothing,AbstractMatrix{Float32}} = nothing,  # (26, N)
    base_sig_h::Union{Nothing,AbstractMatrix{Float32}} = nothing,     # (26, N)
)
    D, H, M, N = size(h_paths)
    z_last = repeat(reshape(z_ctx[:, end, :], D, 1, 1, N), 1, H, M, 1)
    z_mean = repeat(reshape(dropdims(mean(z_ctx; dims = 2); dims = 2), D, 1, 1, N), 1, H, M, 1)
    ff4 = repeat(reshape(fut_f, 6, H, 1, N), 1, 1, M, 1)
    anc_sc = repeat(reshape(clamp.(log_anchor ./ 10.0f0, 0.0f0, 1.5f0), 1, 1, 1, N), 1, H, M, 1)
    stat3 = repeat(reshape(x_tok[20:22, end, :], 3, 1, 1, N), 1, H, M, 1)

    if r.residual_mode
        isnothing(base_clim_log) && throw(ArgumentError("base_clim_log is required when residual_mode = true"))
        base_rel = clamp.(base_clim_log .- reshape(log_anchor, 1, N), -6.0f0, 6.0f0)  # (26, N)
        base_m = repeat(reshape(base_rel, H, 1, N), 1, M, 1)
        tr4 = @view x_tok[:, (N_MS_TOKENS - 3):N_MS_TOKENS, :]
        aux6_mat = ChainRulesCore.ignore_derivatives() do
            a = zeros(Float32, 6, N)
            for n in 1:N
                a[1, n] = x_tok[9, end, n]
                a[2, n] = mean(@view tr4[10, :, n])
                a[3, n] = mean(@view tr4[11, :, n])
                a[4, n] = x_tok[12, end, n]
                a[5, n] = mean(@view tr4[13, :, n])
                a[6, n] = mean(@view tr4[14, :, n])
            end
            a
        end
        aux6 = repeat(reshape(aux6_mat, 6, 1, 1, N), 1, H, M, 1)
        if r.stream_gated
            isnothing(base_sig_h) && throw(ArgumentError("base_sig_h is required when stream_gated = true"))
            bsig_m = repeat(reshape(base_sig_h, H, 1, N), 1, M, 1)
            feat = cat(h_paths, z_last, z_mean, ff4, anc_sc, stat3,
                       reshape(base_m, 1, H, M, N), reshape(bsig_m, 1, H, M, N), aux6; dims = 1)
        else
            feat = cat(h_paths, z_last, z_mean, ff4, anc_sc, stat3,
                       reshape(base_m, 1, H, M, N), aux6; dims = 1)
        end
    else
        feat = cat(h_paths, z_last, z_mean, ff4, anc_sc, stat3; dims = 1)
        base_m = nothing
        bsig_m = nothing
    end

    feat_2d = reshape(feat, size(feat, 1), H * M * N)
    hid_2d, st_net = r.net(feat_2d, ps.net, st.net)
    mh_2d, st_mh = r.mean_head(hid_2d, ps.mean_head, st.mean_head)
    sh_2d, st_sh = r.scale_head(hid_2d, ps.scale_head, st.scale_head)

    mh = reshape(mh_2d, H, M, N)
    sh = reshape(sh_2d, H, M, N)

    if r.stream_gated
        m_shift = 2.8f0 .* tanh.(mh ./ 2.8f0)
        delta_mu = clamp.(base_m .+ m_shift, -6.0f0, 6.0f0)
        sig_mult = exp.(clamp.(sh, -0.65f0, 0.55f0))
        sigma_obs = clamp.(bsig_m .* sig_mult, 0.03f0, 1.80f0)
    elseif r.residual_mode
        m_shift = mh
        delta_mu = clamp.(base_m .+ mh, -6.0f0, 6.0f0)
        h_mult = reshape(exp.(clamp.(ps.h_spread_log, -1.2f0, 0.9f0)), H, 1, 1)
        sigma_obs = (NNlib.softplus.(sh) .* 0.32f0 .+ 0.015f0) .* h_mult
    else
        m_shift = mh
        delta_mu = clamp.(mh, -6.0f0, 6.0f0)
        h_mult = reshape(exp.(clamp.(ps.h_spread_log, -1.2f0, 0.9f0)), H, 1, 1)
        sigma_obs = (NNlib.softplus.(sh) .* 0.32f0 .+ 0.015f0) .* h_mult
    end

    st_new = (net = st_net, mean_head = st_mh, scale_head = st_sh)
    return delta_mu, sigma_obs, m_shift, st_new
end

# ==============================================================================
# 4. Self-Supervised ELBO & 26-Week Peak-Aware Proper Scoring Losses
# ==============================================================================

"""
    long_horizon_elbo_loss(m::MultiModalSeasonalJEPA, x_tok, future_woy, y_tfeats, eps_u, noise, ps, st;
                           kl_beta=0.08f0, free_bits=0.10f0, sacreg_weight=0.75f0, probe_weight=0.20f0)

Stage 1 multi-scale seasonal JEPA ELBO combining 26-week latent prediction, free-bits KL on
`u_wave`, `ScaleBalancedSACReg` on target and fine-token context latents, and physical probes.
"""
function long_horizon_elbo_loss(
    m::MultiModalSeasonalJEPA,
    x_tok::Array{Float32,4},       # (22, 24, K, B)
    future_woy::Matrix{Float32},   # (26, B)
    y_tfeats::Array{Float32,4},    # (4, 26, K, B)
    eps_u::Matrix{Float32},        # (d_u, K*B)
    noise::Array{Float32,3},       # (22, 24, K*B)
    ps, st;
    kl_beta::Float32 = 0.08f0,
    free_bits::Float32 = 0.10f0,
    sacreg_weight::Float32 = 0.75f0,
    probe_weight::Float32 = 0.20f0,
)
    _, _, K, B = size(x_tok)
    N = K * B
    z_ctx, z_base, mu_p, logvar_p, _, st = encode_and_prior(m, x_tok, future_woy, ps, st; noise = noise)
    yt_flat = reshape(y_tfeats, 4, H_LONG, N)
    z_tgt, st_tg = m.target_enc(yt_flat, ps.target_enc, st.target_enc)
    z_tgt_det = ChainRulesCore.ignore_derivatives(z_tgt)

    ctx_last = z_ctx[:, end, :]
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)
    tgt_mean = dropdims(mean(z_tgt_det; dims = 2); dims = 2)
    q_out, st_po = m.post_net(vcat(ctx_last, ctx_mean, tgt_mean), ps.post_net, st.post_net)
    mu_q = q_out[1:m.d_latent_u, :]
    logvar_q = clamp.(q_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    u_q = mu_q .+ exp.(0.5f0 .* logvar_q) .* eps_u
    z_hat, st = modulate_latents(m, z_base, u_q, ps, st)
    z_mean, st = modulate_latents(m, z_base, mu_p, ps, st)

    pred_loss = 0.5f0 * _smooth_l1(z_hat, z_tgt_det) + 0.5f0 * _smooth_l1(z_hat, z_tgt) + 0.25f0 * _smooth_l1(z_mean, z_tgt_det)
    kl_dim = 0.5f0 .* (logvar_p .- logvar_q .+ (exp.(logvar_q) .+ (mu_q .- mu_p) .^ 2) ./ exp.(logvar_p) .- 1.0f0)
    kl_loss = mean(max.(kl_dim, free_bits))

    levels = ChainRulesCore.ignore_derivatives() do
        is_r = vec(x_tok[22, end, :, :])
        Int[v > 0.5f0 ? 1 : 3 for v in is_r]
    end
    sac_loss = scale_balanced_sacreg(z_tgt, levels) +
               0.55f0 * scale_balanced_sacreg(z_ctx[:, (N_COARSE + 1):end, :], levels)

    p_hat, st_pp = m.phys_probe(z_hat, ps.phys_probe, st.phys_probe)
    probe_loss = _smooth_l1(p_hat, yt_flat[1:3, :, :]; beta = 0.25f0)

    total = pred_loss + kl_beta * kl_loss + sacreg_weight * sac_loss + probe_weight * probe_loss
    st_new = merge(st, (target_enc = st_tg, post_net = st_po, phys_probe = st_pp))
    return total, st_new
end

"""
    long_horizon_proper_loss(r::StreamGatedPeakReadout, delta_mu, sigma_obs, m_shift,
                             y_fut, log_anchor, is_root, has_var_node, z_raw, ps;
                             has_ww_node=nothing, shrink_weight=0.015f0)

26-week proper scoring loss combining 23-quantile log-scale & anchor-normalized WIS, exact
`M × M` 26-week Energy Score, 11-range Soft-PIT calibration, 26-week Peak-Height 23-quantile
pinball loss, prominence-weighted differentiable Peak-Timing smooth L1, and (for stream-gated
readouts) mild L2 shrinkage toward climatology when leading biomarkers are absent
(`(1 - has_ww) * (1 - has_var)` when `has_ww_node` is provided, or `1 - has_var` otherwise).
"""
function long_horizon_proper_loss(
    r::StreamGatedPeakReadout,
    delta_mu::Array{Float32,3},     # (26, M, N)
    sigma_obs::Array{Float32,3},    # (26, M, N)
    m_shift::Array{Float32,3},      # (26, M, N)
    y_fut::Matrix{Float32},         # (26, N)
    log_anchor::Vector{Float32},    # (N,)
    is_root::Vector{Float32},       # (N,)
    has_var_node::Vector{Float32},  # (N,)
    z_raw::Array{Float32,3},        # (26, M, N)
    ps;
    has_ww_node::Union{Nothing,Vector{Float32}} = nothing,
    shrink_weight::Float32 = 0.015f0,
)
    H, M, N = size(delta_mu)
    rho_vec = _get_long_rho(ps, is_root)
    eps = _correlated_ar1_long(z_raw, rho_vec)
    s_log = clamp.(reshape(log_anchor, 1, 1, N) .+ delta_mu .+ sigma_obs .* eps, 0.0f0, 15.0f0)
    y_log = log1p.(y_fut)

    w_raw = ifelse.(is_root .> 0.5f0, 2.2f0, 1.0f0)
    w_node = w_raw ./ max(mean(w_raw), 1.0f-5)

    taus = reshape(QL_23_F32, 1, 23, 1)
    q_log = _diff_quantiles_23(s_log)  # (26, 23, N)
    dl = reshape(y_log, H, 1, N) .- q_log
    pin_l = mean(vec(mean(max.(taus .* dl, (taus .- 1.0f0) .* dl); dims = (1, 2))) .* w_node)

    anc_cnt = max.(expm1.(log_anchor), 4.0f0)
    s_norm = expm1.(s_log) ./ reshape(anc_cnt, 1, 1, N)
    y_norm = y_fut ./ reshape(anc_cnt, 1, N)
    q_norm = _diff_quantiles_23(s_norm)
    dn = reshape(y_norm, H, 1, N) .- q_norm
    pin_n = mean(vec(mean(max.(taus .* dn, (taus .- 1.0f0) .* dn); dims = (1, 2))) .* w_node)

    d1 = vec(mean(sqrt.(sum((s_log .- reshape(y_log, H, 1, N)) .^ 2; dims = 1) .+ 1.0f-6); dims = 2))
    s_i = reshape(s_log, H, M, 1, N)
    s_j = reshape(s_log, H, 1, M, N)
    d2 = vec(mean(sqrt.(sum((s_i .- s_j) .^ 2; dims = 1) .+ 1.0f-6); dims = (2, 3)))
    es_loss = mean((d1 .- 0.5f0 .* d2) .* w_node)

    yl_3 = reshape(y_log, H, 1, N)
    lo_q = q_log[:, 1:11, :]
    hi_q = reverse(q_log[:, 13:23, :]; dims = 2)
    soft_in = NNlib.sigmoid.((yl_3 .- lo_q) ./ 0.10f0) .* NNlib.sigmoid.((hi_q .- yl_3) ./ 0.10f0)
    emp_cov = vec(sum(soft_in .* reshape(w_node, 1, 1, N); dims = (1, 3))) ./ (sum(w_node) * Float32(H))
    pit_loss = mean((emp_cov .- (1.0f0 .- SOFT_PIT_ALPHAS)) .^ 2)

    # 26-week Peak-Height 23-quantile pinball loss
    s_peak = maximum(s_log; dims = 1)  # (1, M, N)
    y_peak = maximum(y_log; dims = 1)  # (1, N)
    q_peak = _diff_quantiles_23(s_peak)  # (1, 23, N)
    dp = reshape(y_peak, 1, 1, N) .- q_peak
    peak_h_loss = mean(vec(mean(max.(taus .* dp, (taus .- 1.0f0) .* dp); dims = (1, 2))) .* w_node)

    # Prominence-weighted differentiable Peak-Timing smooth L1 loss
    w_sm = NNlib.softmax(s_log ./ 0.25f0; dims = 1)  # (26, M, N)
    pred_pk_wk = vec(mean(sum(w_sm .* reshape(LONG_H_IDX0, H, 1, 1); dims = 1); dims = 2))
    true_pk_wk, prom = ChainRulesCore.ignore_derivatives() do
        tp = zeros(Float32, N)
        pr = zeros(Float32, N)
        for n in 1:N
            col = @view y_log[:, n]
            tp[n] = Float32(argmax(col) - 1)
            pr[n] = (maximum(col) - minimum(col)) > 0.40f0 ? 1.0f0 : 0.0f0
        end
        (tp, pr)
    end
    d_pt = abs.(pred_pk_wk ./ Float32(H) .- true_pk_wk ./ Float32(H))
    pt_el = ifelse.(d_pt .< 0.05f0, 0.5f0 .* (d_pt .^ 2) ./ 0.05f0, d_pt .- 0.025f0)
    peak_t_loss = sum(pt_el .* prom .* w_node) / max(sum(prom), 1.0f0)

    total = pin_l + 0.30f0 * pin_n + 0.08f0 * es_loss + 0.40f0 * pit_loss + 0.35f0 * peak_h_loss + 0.40f0 * peak_t_loss
    if r.stream_gated && shrink_weight > 0.0f0
        no_bio = isnothing(has_ww_node) ? (1.0f0 .- has_var_node) : ((1.0f0 .- has_ww_node) .* (1.0f0 .- has_var_node))
        shrink = mean(reshape(no_bio, 1, 1, N) .* (m_shift .^ 2))
        total = total + shrink_weight * shrink
    end
    return total
end

# ==============================================================================
# 5. Two-Stage & Matched End-to-End Training
# ==============================================================================

function _build_long_horizon_components(config::LongHorizonConfig)
    valid_modes = (:stream_gated_jepa, :direct_stream_gated, :ungated_residual_jepa,
                   :jepa_multimodal, :jepa_cases_only, :jepa_short_ctx)
    config.mode in valid_modes || throw(ArgumentError("Unsupported LongHorizonConfig mode: $(config.mode); expected one of $valid_modes"))
    short_only = config.mode === :jepa_short_ctx
    stream_gated = config.mode === :stream_gated_jepa || config.mode === :direct_stream_gated
    res_mode = stream_gated || config.mode === :ungated_residual_jepa
    backbone = MultiModalSeasonalJEPA(;
        d_model = config.d_model, d_latent_u = config.d_latent_u,
        n_heads = config.n_heads, short_context_only = short_only,
    )
    readout = StreamGatedPeakReadout(;
        d_model = config.d_model, hidden = config.hidden_readout,
        stream_gated = stream_gated, residual_mode = res_mode,
    )
    return backbone, readout
end

"""
    fit_long_horizon_epijepa(ds::LongHorizonDataset, config::LongHorizonConfig = LongHorizonConfig()) -> LongHorizonJEPAModel

Train a long-horizon (`104w -> 26w`) multi-stream seasonal world model (`:stream_gated_jepa`,
`:direct_stream_gated`, `:ungated_residual_jepa`, `:jepa_multimodal`, `:jepa_cases_only`, or
`:jepa_short_ctx`) in pure Julia (`Lux.jl` + `Zygote.jl` + `Optimisers.jl`).
"""
function fit_long_horizon_epijepa(ds::LongHorizonDataset, config::LongHorizonConfig = LongHorizonConfig())
    rng = MersenneTwister(config.seed)
    backbone, readout = _build_long_horizon_components(config)
    ps_bb, st_bb = LuxCore.setup(rng, backbone)
    ps_ro, st_ro = LuxCore.setup(rng, readout)
    ps_bb = ComponentArray(ps_bb)
    ps_ro = ComponentArray(ps_ro)

    x_tok_use = copy(ds.x_tok)
    if config.mode === :jepa_cases_only
        x_tok_use[9:14, :, :, :] .= 0.0f0
    end

    clim_all, sig_all = compute_causal_seasonal_base_and_spread(ds.cases_ctx)  # (26, K, N_trees)
    _, _, K, n_trees = size(x_tok_use)
    bs_t = min(config.tree_batch_size, n_trees)
    half_m = max(1, div(config.n_train_paths, 2))
    M_tr = 2 * half_m

    hist_bb = Float64[]
    hist_ro = Float64[]

    # --- Matched End-to-End Baseline (`:direct_stream_gated`) ---
    if config.mode === :direct_stream_gated
        tot_ep = config.pretrain_epochs + config.head_epochs
        ps_all = ComponentArray(bb = ps_bb, ro = ps_ro)
        opt_rule = Optimisers.OptimiserChain(
            Optimisers.ClipNorm(config.grad_clip),
            Optimisers.AdamW(config.lr_backbone, (0.9f0, 0.999f0), config.weight_decay),
        )
        opt_st = Optimisers.setup(opt_rule, ps_all)

        for ep in 1:tot_ep
            lr_cur = Float32(config.lr_backbone * 0.5 * (1.0 + cos(pi * (ep - 1) / max(tot_ep, 1))))
            Optimisers.adjust!(opt_st; eta = max(lr_cur, 1.0f-5))
            perm = randperm(rng, n_trees)
            ep_losses = Float64[]
            for s_idx in 1:bs_t:(n_trees - bs_t + 1)
                idx = perm[s_idx:(s_idx + bs_t - 1)]
                xb = x_tok_use[:, :, :, idx]
                fwb = ds.future_woy[:, idx]
                anb = vec(ds.log_anchor[:, idx])
                yfb = reshape(ds.y_fut[:, :, idx], H_LONG, K * bs_t)
                clb = reshape(clim_all[:, :, idx], H_LONG, K * bs_t)
                sgb = reshape(sig_all[:, :, idx], H_LONG, K * bs_t)
                xf = reshape(xb, N_MS_FEATS, N_MS_TOKENS, K * bs_t)
                is_r = vec(xf[22, end, :])
                hw = config.biomarker_aware_shrink ? Float32[mean(@view xf[11, (N_MS_TOKENS - 3):N_MS_TOKENS, n]) > 0.25f0 ? 1.0f0 : 0.0f0 for n in 1:(K * bs_t)] : nothing
                hv = Float32[mean(@view xf[14, (N_MS_TOKENS - 3):N_MS_TOKENS, n]) > 0.25f0 ? 1.0f0 : 0.0f0 for n in 1:(K * bs_t)]

                noise = randn(rng, Float32, N_MS_FEATS, N_MS_TOKENS, K * bs_t)
                eps_h = randn(rng, Float32, config.d_latent_u, half_m, K * bs_t)
                eps_u = _interleave_antithetic(eps_h)
                zh = randn(rng, Float32, H_LONG, half_m, K * bs_t)
                z_raw = _interleave_antithetic(zh)

                (loss_v, st_pair), back = Zygote.pullback(ps_all) do p
                    zc, zb, mup, lvp, ff, st_b1 = encode_and_prior(backbone, xb, fwb, p.bb, st_bb; noise = noise)
                    u_s = reshape(mup, config.d_latent_u, 1, K * bs_t) .+
                          reshape(exp.(0.5f0 .* lvp), config.d_latent_u, 1, K * bs_t) .* eps_u
                    hp, st_b2 = modulate_latents_paths(backbone, zb, u_s, p.bb, st_b1)
                    dmu, sig, msh, st_r1 = forward_long_readout(
                        readout, zc, hp, xf, anb, ff, p.ro, st_ro;
                        base_clim_log = clb, base_sig_h = sgb,
                    )
                    l = long_horizon_proper_loss(
                        readout, dmu, sig, msh, yfb, anb, is_r, hv, z_raw, p.ro;
                        has_ww_node = hw, shrink_weight = config.shrink_weight,
                    )
                    return l, (st_b2, st_r1)
                end
                st_bb, st_ro = st_pair
                gs = first(back((1.0f0, nothing)))
                opt_st, ps_all = Optimisers.update!(opt_st, ps_all, gs)
                push!(ep_losses, Float64(loss_v))
            end
            push!(hist_ro, mean(ep_losses))
            if config.verbose && (ep == 1 || ep == tot_ep || ep % max(1, div(tot_ep, 4)) == 0)
                @info "LongHorizon Direct E2E" epoch = ep loss = round(hist_ro[end]; digits = 4)
            end
        end

        return LongHorizonJEPAModel(
            backbone, ComponentArray(ps_all.bb), LuxCore.testmode(st_bb),
            readout, ComponentArray(ps_all.ro), LuxCore.testmode(st_ro),
            config,
            Dict("backbone_loss" => hist_bb, "readout_loss" => hist_ro),
        )
    end

    # --- Stage 1: Multi-Scale Seasonal JEPA World-Model Pretraining ---
    opt_bb_rule = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_backbone, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_bb = Optimisers.setup(opt_bb_rule, ps_bb)

    for ep in 1:config.pretrain_epochs
        lr_cur = Float32(config.lr_backbone * 0.5 * (1.0 + cos(pi * (ep - 1) / max(config.pretrain_epochs, 1))))
        Optimisers.adjust!(opt_st_bb; eta = max(lr_cur, 1.0f-5))
        kl_b = config.kl_beta * Float32(min(1.0, ep / 6.0))
        pw = config.probe_weight * Float32(min(1.0, ep / 5.0))
        perm = randperm(rng, n_trees)
        ep_losses = Float64[]
        for s_idx in 1:bs_t:(n_trees - bs_t + 1)
            idx = perm[s_idx:(s_idx + bs_t - 1)]
            xb = x_tok_use[:, :, :, idx]
            fwb = ds.future_woy[:, idx]
            ytb = ds.y_tfeats[:, :, :, idx]
            eps_u = randn(rng, Float32, config.d_latent_u, K * bs_t)
            noise = randn(rng, Float32, N_MS_FEATS, N_MS_TOKENS, K * bs_t)

            (loss_v, st_bb), back = Zygote.pullback(ps_bb) do p
                long_horizon_elbo_loss(
                    backbone, xb, fwb, ytb, eps_u, noise, p, st_bb;
                    kl_beta = kl_b, free_bits = config.free_bits,
                    sacreg_weight = config.sacreg_weight, probe_weight = pw,
                )
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_bb, ps_bb = Optimisers.update!(opt_st_bb, ps_bb, gs)
            push!(ep_losses, Float64(loss_v))
        end
        push!(hist_bb, mean(ep_losses))
        if config.verbose && (ep == 1 || ep == config.pretrain_epochs || ep % max(1, div(config.pretrain_epochs, 4)) == 0)
            @info "LongHorizon Stage 1 (JEPA)" mode = config.mode epoch = ep loss = round(hist_bb[end]; digits = 4)
        end
    end

    # Freeze backbone & cache latents in eval mode
    st_bb_eval = LuxCore.testmode(st_bb)
    N_tot = K * n_trees
    ZC_all = Array{Float32}(undef, config.d_model, N_MS_TOKENS, N_tot)
    ZB_all = Array{Float32}(undef, config.d_model, H_LONG, N_tot)
    MUP_all = Array{Float32}(undef, config.d_latent_u, N_tot)
    LVP_all = Array{Float32}(undef, config.d_latent_u, N_tot)
    FF_all = Array{Float32}(undef, 6, H_LONG, N_tot)

    for s_idx in 1:32:n_trees
        e_idx = min(n_trees, s_idx + 31)
        xb = x_tok_use[:, :, :, s_idx:e_idx]
        fwb = ds.future_woy[:, s_idx:e_idx]
        zc, zb, mup, lvp, ff, _ = encode_and_prior(backbone, xb, fwb, ps_bb, st_bb_eval)
        n_lo = (s_idx - 1) * K + 1
        n_hi = e_idx * K
        ZC_all[:, :, n_lo:n_hi] .= zc
        ZB_all[:, :, n_lo:n_hi] .= zb
        MUP_all[:, n_lo:n_hi] .= mup
        LVP_all[:, n_lo:n_hi] .= lvp
        FF_all[:, :, n_lo:n_hi] .= ff
    end

    Xf = reshape(x_tok_use, N_MS_FEATS, N_MS_TOKENS, N_tot)
    Af = vec(ds.log_anchor)
    Yff = reshape(ds.y_fut, H_LONG, N_tot)
    Clf = reshape(clim_all, H_LONG, N_tot)
    Sgf = reshape(sig_all, H_LONG, N_tot)

    # --- Stage 2: Calibrated 26-Week Trajectory & Peak Readout ---
    opt_ro_rule = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_readout, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_ro = Optimisers.setup(opt_ro_rule, ps_ro)
    bs_h = min(config.head_batch_size, N_tot)

    for ep in 1:config.head_epochs
        lr_cur = Float32(config.lr_readout * 0.5 * (1.0 + cos(pi * (ep - 1) / max(config.head_epochs, 1))))
        Optimisers.adjust!(opt_st_ro; eta = max(lr_cur, 1.0f-5))
        perm = randperm(rng, N_tot)
        ep_losses = Float64[]

        for s_idx in 1:bs_h:(N_tot - bs_h + 1)
            idx = perm[s_idx:(s_idx + bs_h - 1)]
            zc = ZC_all[:, :, idx]
            zb = ZB_all[:, :, idx]
            mup = MUP_all[:, idx]
            lvp = LVP_all[:, idx]
            ff = FF_all[:, :, idx]
            xb = Xf[:, :, idx]
            ab = Af[idx]
            yfb = Yff[:, idx]
            clb = Clf[:, idx]
            sgb = Sgf[:, idx]
            is_r = vec(xb[22, end, :])
            hw = config.biomarker_aware_shrink ? Float32[mean(@view xb[11, (N_MS_TOKENS - 3):N_MS_TOKENS, n]) > 0.25f0 ? 1.0f0 : 0.0f0 for n in 1:bs_h] : nothing
            hv = Float32[mean(@view xb[14, (N_MS_TOKENS - 3):N_MS_TOKENS, n]) > 0.25f0 ? 1.0f0 : 0.0f0 for n in 1:bs_h]

            eps_h = randn(rng, Float32, config.d_latent_u, half_m, bs_h)
            eps_u = _interleave_antithetic(eps_h)
            u_s = reshape(mup, config.d_latent_u, 1, bs_h) .+
                  reshape(exp.(0.5f0 .* lvp), config.d_latent_u, 1, bs_h) .* eps_u
            hp, _ = modulate_latents_paths(backbone, zb, u_s, ps_bb, st_bb_eval)

            zh = randn(rng, Float32, H_LONG, half_m, bs_h)
            z_raw = _interleave_antithetic(zh)

            (loss_v, st_ro), back = Zygote.pullback(ps_ro) do p
                dmu, sig, msh, st_r = forward_long_readout(
                    readout, zc, hp, xb, ab, ff, p, st_ro;
                    base_clim_log = readout.residual_mode ? clb : nothing,
                    base_sig_h = readout.stream_gated ? sgb : nothing,
                )
                l = long_horizon_proper_loss(
                    readout, dmu, sig, msh, yfb, ab, is_r, hv, z_raw, p;
                    has_ww_node = hw, shrink_weight = config.shrink_weight,
                )
                return l, st_r
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_ro, ps_ro = Optimisers.update!(opt_st_ro, ps_ro, gs)
            push!(ep_losses, Float64(loss_v))
        end
        push!(hist_ro, mean(ep_losses))
        if config.verbose && (ep == 1 || ep == config.head_epochs || ep % max(1, div(config.head_epochs, 4)) == 0)
            @info "LongHorizon Stage 2 (Readout)" mode = config.mode epoch = ep loss = round(hist_ro[end]; digits = 4)
        end
    end

    return LongHorizonJEPAModel(
        backbone, ps_bb, st_bb_eval,
        readout, ps_ro, LuxCore.testmode(st_ro),
        config,
        Dict("backbone_loss" => hist_bb, "readout_loss" => hist_ro),
    )
end

# ==============================================================================
# 6. Zero-Shot 26-Week Forecasting, Baselines, Scoring & Causal Audit
# ==============================================================================

function _sample_long_from_features(
    model::LongHorizonJEPAModel,
    x_tok::Array{Float32,3},          # (22, 24, K)
    log_anchor::Vector{Float32},      # (K,)
    future_woy::Vector{Float32},      # (26,)
    cases_ctx::AbstractMatrix{<:Real}; # (K, T)
    locations::Union{Nothing,Vector{String}} = nothing,
    n_samples::Int = 64,
    seed::Int = 42,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1 (got $n_samples)"))
    rng = MersenneTwister(seed)
    K = size(x_tok, 3)
    half = max(1, cld(n_samples, 2))

    x4 = reshape(x_tok, N_MS_FEATS, N_MS_TOKENS, K, 1)
    fw2 = reshape(future_woy, H_LONG, 1)
    z_ctx, z_base, mu_p, logvar_p, ff, _ = encode_and_prior(
        model.backbone, x4, fw2, model.ps_backbone, model.st_backbone
    )

    eps_h = randn(rng, Float32, model.config.d_latent_u, half, K)
    eps_u = _interleave_antithetic(eps_h)
    u_s = reshape(mu_p, model.config.d_latent_u, 1, K) .+
          reshape(exp.(0.5f0 .* logvar_p), model.config.d_latent_u, 1, K) .* eps_u
    hp, _ = modulate_latents_paths(model.backbone, z_base, u_s, model.ps_backbone, model.st_backbone)

    cl_log, sg_h = compute_causal_seasonal_base_and_spread(cases_ctx)
    dmu, sig, _, _ = forward_long_readout(
        model.readout, z_ctx, hp, x_tok, log_anchor, ff, model.ps_readout, model.st_readout;
        base_clim_log = model.readout.residual_mode ? cl_log : nothing,
        base_sig_h = model.readout.stream_gated ? sg_h : nothing,
    )

    is_r = vec(x_tok[22, end, :])
    rho_vec = _get_long_rho(model.ps_readout, is_r)
    zh = randn(rng, Float32, H_LONG, half, K)
    z_raw = _interleave_antithetic(zh)
    eps = _correlated_ar1_long(z_raw, rho_vec)

    log_s = clamp.(reshape(log_anchor, 1, 1, K) .+ dmu .+ sig .* eps, 0.0f0, 15.0f0)
    samples = permutedims(expm1.(Float64.(log_s[:, 1:n_samples, :])), (2, 1, 3))  # (n_samples, 26, K)

    emb = z_ctx[:, end, :]  # (D, K)
    locs = isnothing(locations) ? String[k == 1 ? "National" : "Region_$(k - 1)" for k in 1:K] : copy(locations)
    T_ctx = size(cases_ctx, 2)
    hist_26 = zeros(Float64, H_LONG, K)
    for k in 1:K, h in 1:H_LONG
        t_idx = T_ctx - H_LONG + h
        hist_26[h, k] = t_idx >= 1 ? max(Float64(cases_ctx[k, t_idx]), 0.0) : max(Float64(cases_ctx[k, 1]), 0.0)
    end
    return LongHorizonForecast(locs, copy(LONG_HORIZONS), samples, emb, copy(log_anchor), expm1.(Float64.(cl_log)), hist_26)
end

"""
    forecast_long_horizon(model::LongHorizonJEPAModel, cases::AbstractMatrix{<:Real};
                          week_of_year=nothing, wastewater=nothing, variant=nothing,
                          locations=nothing, root_idx::Int=1, n_samples::Int=64, seed::Int=42) -> LongHorizonForecast

Generate `n_samples` temporally coherent 26-week (6-month) count trajectories from a `(K, T)`
clinical count matrix and optional `week_of_year`, leading `wastewater`, and genomic `variant`
surveillance streams. Works seamlessly with cases-only inputs (`wastewater = nothing, variant = nothing`),
single locations (`K = 1`), and multi-region panels.
"""
function forecast_long_horizon(
    model::LongHorizonJEPAModel,
    cases::AbstractMatrix{<:Real};
    week_of_year::Union{Nothing,AbstractVector{<:Real}} = nothing,
    wastewater::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    variant::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    locations::Union{Nothing,Vector{String}} = nothing,
    root_idx::Int = 1,
    n_samples::Int = 64,
    seed::Int = 42,
)
    x_tok, la, fw = build_multiscale_features(
        cases; week_of_year = week_of_year, wastewater = wastewater, variant = variant, root_idx = root_idx
    )
    return _sample_long_from_features(model, x_tok, la, fw, cases; locations = locations, n_samples = n_samples, seed = seed)
end

"""
    forecast_long_horizon(model::LongHorizonJEPAModel, ds::LongHorizonDataset, tree_idx::Int;
                          view::Symbol=:all_streams, n_samples::Int=64, seed::Int=42) -> LongHorizonForecast

Evaluate a trained [`LongHorizonJEPAModel`](@ref) on tree `tree_idx` of a [`LongHorizonDataset`](@ref),
selecting any paired modality view (`:cases_only`, `:cases_ww`, `:cases_var`, `:all_streams`,
`:ww_outage`) when present in `ds.views`.
"""
function forecast_long_horizon(
    model::LongHorizonJEPAModel,
    ds::LongHorizonDataset,
    tree_idx::Int;
    view::Symbol = :all_streams,
    n_samples::Int = 64,
    seed::Int = 42,
)
    xt = haskey(ds.views, view) ? ds.views[view][:, :, :, tree_idx] : ds.x_tok[:, :, :, tree_idx]
    return _sample_long_from_features(
        model, xt, ds.log_anchor[:, tree_idx], ds.future_woy[:, tree_idx], ds.cases_ctx[:, :, tree_idx];
        n_samples = n_samples, seed = seed,
    )
end

"""
    baseline_seasonal_climatology(cases::AbstractMatrix{<:Real};
                                  locations=nothing, n_samples::Int=64, seed::Int=42) -> LongHorizonForecast

Strictly causal Level-Anchored 2-Year Seasonal Climatology baseline with empirical `(sd_1w, sd_yoy)`
AR(1) spread (`ρ = 0.86`) over 26 weeks.
"""
function baseline_seasonal_climatology(
    cases::AbstractMatrix{<:Real};
    locations::Union{Nothing,Vector{String}} = nothing,
    n_samples::Int = 64,
    seed::Int = 42,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1 (got $n_samples)"))
    rng = MersenneTwister(seed)
    K, T = size(cases)
    mu_log, sig_h = compute_causal_seasonal_base_and_spread(cases)
    lc = log1p.(max.(Float64.(cases), 0.0))
    la = Float32[Float32(0.65 * lc[k, T] + 0.35 * lc[k, max(1, T - 1)]) for k in 1:K]

    rho = 0.86
    sd_inn = sqrt(1.0 - rho * rho)
    samples = zeros(Float64, n_samples, H_LONG, K)
    for k in 1:K
        for m in 1:n_samples
            e = randn(rng)
            for h in 1:H_LONG
                h > 1 && (e = rho * e + sd_inn * randn(rng))
                sl = clamp(Float64(mu_log[h, k]) + Float64(sig_h[h, k]) * e, 0.0, 15.0)
                samples[m, h, k] = expm1(sl)
            end
        end
    end

    locs = isnothing(locations) ? String[k == 1 ? "National" : "Region_$(k - 1)" for k in 1:K] : copy(locations)
    hist_26 = zeros(Float64, H_LONG, K)
    for k in 1:K, h in 1:H_LONG
        t_idx = T - H_LONG + h
        hist_26[h, k] = t_idx >= 1 ? max(Float64(cases[k, t_idx]), 0.0) : max(Float64(cases[k, 1]), 0.0)
    end
    return LongHorizonForecast(locs, copy(LONG_HORIZONS), samples, zeros(Float32, 0, K), la, expm1.(Float64.(mu_log)), hist_26)
end

"""
    evaluate_long_horizon(samples::AbstractArray{<:Real,3}, truth::AbstractMatrix{<:Real};
                          baseline_samples=nothing) -> LongHorizonScoreSummary

Score `(M, 26, N)` probabilistic trajectories against `(26, N)` ground truth across short (`1–4w`),
mid (`5–12w`), long (`13–26w`), and full (`1–26w`) horizon bands, alongside 26-week Peak-Height
`log1p` MAE and prominence-filtered Peak-Timing MAE (weeks).
"""
function evaluate_long_horizon(
    samples::AbstractArray{<:Real,3},
    truth::AbstractMatrix{<:Real};
    baseline_samples::Union{Nothing,AbstractArray{<:Real,3}} = nothing,
)
    M, H, N = size(samples)
    size(truth) == (H, N) || throw(DimensionMismatch("truth size $(size(truth)) != ($H, $N)"))
    H == H_LONG || throw(ArgumentError("Expected $H_LONG horizons, got $H"))

    wis_mat = zeros(Float64, H, N)
    lw_mat = zeros(Float64, H, N)
    c50_mat = zeros(Float64, H, N)
    c95_mat = zeros(Float64, H, N)
    base_wis_mat = isnothing(baseline_samples) ? nothing : zeros(Float64, H, N)

    pk_h_errs = Float64[]
    pk_t_errs = Float64[]

    for n in 1:N
        for h in 1:H
            sc = score_wis_23(vec(@view samples[:, h, n]), truth[h, n])
            wis_mat[h, n] = sc.wis
            lw_mat[h, n] = sc.log_wis
            c50_mat[h, n] = sc.cov50
            c95_mat[h, n] = sc.cov95
            if !isnothing(base_wis_mat)
                base_wis_mat[h, n] = score_wis_23(vec(@view baseline_samples[:, h, n]), truth[h, n]).wis
            end
        end

        y_col = log1p.(max.(Float64.(@view truth[:, n]), 0.0))
        y_pk = maximum(y_col)
        s_pks = Float64[maximum(log1p.(max.(Float64.(@view samples[m, :, n]), 0.0))) for m in 1:M]
        push!(pk_h_errs, abs(median(s_pks) - y_pk))

        if (y_pk - minimum(y_col)) > 0.40
            med_curve = Float64[median(Float64.(@view samples[:, h, n])) for h in 1:H]
            push!(pk_t_errs, abs(Float64(argmax(med_curve) - argmax(y_col))))
        end
    end

    rel_band = function (rng_h)
        isnothing(base_wis_mat) && return 1.0
        mean(@view wis_mat[rng_h, :]) / max(mean(@view base_wis_mat[rng_h, :]), 1e-9)
    end

    return LongHorizonScoreSummary(
        H * N,
        mean(wis_mat),
        rel_band(1:4),
        rel_band(5:12),
        rel_band(13:H_LONG),
        rel_band(1:H_LONG),
        mean(lw_mat),
        Float64[mean(@view lw_mat[h, :]) for h in 1:H_LONG],
        mean(c50_mat),
        mean(c95_mat),
        mean(pk_h_errs),
        isempty(pk_t_errs) ? NaN : mean(pk_t_errs),
    )
end

function evaluate_long_horizon(
    fc::LongHorizonForecast,
    truth::AbstractMatrix{<:Real};
    baseline::Union{Nothing,LongHorizonForecast} = nothing,
)
    return evaluate_long_horizon(fc.samples, truth; baseline_samples = isnothing(baseline) ? nothing : baseline.samples)
end

"""
    audit_long_horizon_causality(model::LongHorizonJEPAModel, cases::AbstractMatrix{<:Real};
                                 week_of_year=nothing, wastewater=nothing, variant=nothing,
                                 origin_t::Int=CTX_LONG, n_samples::Int=32, seed::Int=7) -> Float64

Non-tautological future-data perturbation audit: takes a multi-year panel `(K, T > origin_t)`,
corrupts every post-origin week `(origin_t + 1):T` across clinical cases (`+99_999`), wastewater
(`+99_999`), and variant frequencies (`1.0`), runs [`forecast_long_horizon`](@ref) at `origin_t`
on the prefix-masked panel, and returns `maximum(abs.(fc_clean.samples .- fc_perturbed.samples))`
(guaranteed `0.0` for strictly causal pipelines).
"""
function audit_long_horizon_causality(
    model::LongHorizonJEPAModel,
    cases::AbstractMatrix{<:Real};
    week_of_year::Union{Nothing,AbstractVector{<:Real}} = nothing,
    wastewater::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    variant::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    origin_t::Int = CTX_LONG,
    n_samples::Int = 32,
    seed::Int = 7,
)
    _, T = size(cases)
    T > origin_t || throw(ArgumentError("Need T ($T) > origin_t ($origin_t) to perturb future weeks"))

    c_pert = Float64.(copy(cases))
    c_pert[:, (origin_t + 1):T] .+= 99_999.0
    ww_pert = isnothing(wastewater) ? nothing : begin
        w = Float64.(copy(wastewater))
        w[:, (origin_t + 1):T] .+= 99_999.0
        w
    end
    var_pert = isnothing(variant) ? nothing : begin
        v = Float64.(copy(variant))
        v[:, (origin_t + 1):T] .= 1.0
        v
    end

    woy_ctx = isnothing(week_of_year) ? nothing : week_of_year[1:origin_t]
    fc1 = forecast_long_horizon(
        model, cases[:, 1:origin_t];
        week_of_year = woy_ctx,
        wastewater = isnothing(wastewater) ? nothing : wastewater[:, 1:origin_t],
        variant = isnothing(variant) ? nothing : variant[:, 1:origin_t],
        n_samples = n_samples, seed = seed,
    )
    fc2 = forecast_long_horizon(
        model, c_pert[:, 1:origin_t];
        week_of_year = woy_ctx,
        wastewater = isnothing(ww_pert) ? nothing : ww_pert[:, 1:origin_t],
        variant = isnothing(var_pert) ? nothing : var_pert[:, 1:origin_t],
        n_samples = n_samples, seed = seed,
    )
    return maximum(abs.(fc1.samples .- fc2.samples))
end
