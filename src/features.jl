"""Scale-equivariant reporting-triangle featurizer, Empirical-Bayes causal Mack completion,
and settled-dynamics summary tokens (100% strictly causal, zero future leakage)."""

function _mack_pair_sums(arr4::AbstractMatrix{<:Real}, has_rel::AbstractMatrix{<:Real})
    T = size(arr4, 2)
    # Strictly causal vintage revision pairs from the 4-release triangle
    p01 = (
        (arr4[1, T - 1], arr4[2, T - 1], has_rel[2, T - 1]),
        (arr4[2, T - 2], arr4[3, T - 2], has_rel[3, T - 2]),
        (arr4[3, T - 3], arr4[4, T - 3], has_rel[4, T - 3]),
    )
    p12 = (
        (arr4[1, T - 2], arr4[2, T - 2], has_rel[2, T - 2]),
        (arr4[2, T - 3], arr4[3, T - 3], has_rel[3, T - 3]),
        (arr4[3, T - 4], arr4[4, T - 4], has_rel[4, T - 4]),
    )
    p23 = (
        (arr4[1, T - 3], arr4[2, T - 3], has_rel[2, T - 3]),
        (arr4[2, T - 4], arr4[3, T - 4], has_rel[3, T - 4]),
    )
    function _acc(ps)
        num = 0.0
        den = 0.0
        for (a, b, h) in ps
            if h > 0.5 && b > 0.0 && a >= b
                num += Float64(a)
                den += Float64(b)
            end
        end
        return num, den
    end
    n01, d01 = _acc(p01)
    n12, d12 = _acc(p12)
    n23, d23 = _acc(p23)
    return n01, d01, n12, d12, n23, d23
end

"""
    compute_causal_mack_and_anchor(tri::SurveillanceTriangle)

Compute strictly causal Empirical-Bayes Mack chain-ladder completion ratios `(f01, f12, f23)`,
precision-weighted Mack-completed context series `c_mack`, and the completeness-adaptive
`log_anchor` for each location in `tri`.

When `tri.lag_days[end] >= 24.0` (settled zero-delay surveillance), completion ratios collapse
identically to `1.0` and `log_anchor` equals `0.75 * log1p(c[-1]) + 0.25 * log1p(c[-2])`.
When right-truncated, noisy lag-0 multiplications are shrunk in log-space with precision weight
`r = q^2 / (q^2 + 0.12)` to prevent batch-upload chain-ladder blowups.
"""
function compute_causal_mack_and_anchor(tri::SurveillanceTriangle)
    K = size(tri.c_releases, 1)
    T = size(tri.c_releases, 3)
    delayed = tri.lag_days[end] < 24.0
    lag_norm_cap = Float32.(clamp.(tri.lag_days ./ 28.0, 0.0, 1.25))

    if !delayed
        c0 = copy(@view tri.c_releases[:, 1, :])
        log_anc = Float32[0.75 * log1p(c0[i, T]) + 0.25 * log1p(c0[i, T - 1]) for i in 1:K]
        return (
            log_anchor = log_anc,
            c_mack = c0,
            f_logs = zeros(Float32, 3, K),
            is_delayed = zeros(Float32, K),
            q_est = ones(Float32, 2, K),
            lag_norm_cap = lag_norm_cap,
        )
    end

    rn01, rd01, rn12, rd12, rn23, rd23 = _mack_pair_sums(@view(tri.c_releases[tri.root_idx, :, :]), tri.has_rel)
    f01_root = clamp((rn01 + 2.0 * 1.9) / (rd01 + 2.0), 1.0, 4.8)
    f12_root = clamp((rn12 + 2.0 * 1.2) / (rd12 + 2.0), 1.0, 2.5)
    f23_root = clamp((rn23 + 2.0 * 1.06) / (rd23 + 2.0), 1.0, 1.6)

    log_anc = zeros(Float32, K)
    c_mack = copy(@view tri.c_releases[:, 1, :])
    f_logs = zeros(Float32, 3, K)
    q_est = zeros(Float32, 2, K)

    for i in 1:K
        p_idx = tri.parent_idxs[i]
        n01, d01, n12, d12, n23, d23 = _mack_pair_sums(@view(tri.c_releases[i, :, :]), tri.has_rel)
        if p_idx != i
            pn01, pd01, pn12, pd12, pn23, pd23 = _mack_pair_sums(@view(tri.c_releases[p_idx, :, :]), tri.has_rel)
            f01_p = clamp((pn01 + 3.0 * f01_root) / (pd01 + 3.0), 1.0, 4.8)
            f12_p = clamp((pn12 + 3.0 * f12_root) / (pd12 + 3.0), 1.0, 2.5)
            f23_p = clamp((pn23 + 3.0 * f23_root) / (pd23 + 3.0), 1.0, 1.6)
        else
            f01_p, f12_p, f23_p = f01_root, f12_root, f23_root
        end

        f01 = clamp((n01 + 5.0 * f01_p) / (d01 + 5.0), 1.0, 4.8)
        f12 = clamp((n12 + 5.0 * f12_p) / (d12 + 5.0), 1.0, 2.5)
        f23 = clamp((n23 + 5.0 * f23_p) / (d23 + 5.0), 1.0, 1.6)

        f_logs[1, i] = Float32(log(f01))
        f_logs[2, i] = Float32(log(f12))
        f_logs[3, i] = Float32(log(f23))

        m2 = f12 * f23
        m1 = f01 * f12 * f23
        q2 = clamp(1.0 / m2, 0.20, 1.0)
        q1 = clamp(1.0 / m1, 0.08, 1.0)
        q_est[1, i] = Float32(q2)
        q_est[2, i] = Float32(q1)

        c0 = @view tri.c_releases[i, 1, :]
        c_mack[i, T - 2] = c0[T - 2] * f23

        # Precision-weighted Empirical-Bayes log-space shrinkage against noisy lag-0 blowups
        ref_settled = 0.60 * log1p(c_mack[i, T - 2]) + 0.40 * log1p(c0[T - 3])
        r2 = (q2^2) / (q2^2 + 0.12)
        log_m2 = r2 * log1p(c0[T - 1] * m2) + (1.0 - r2) * ref_settled
        c_mack[i, T - 1] = max(c0[T - 1], expm1(log_m2))

        ref_m1 = 0.55 * log1p(c_mack[i, T - 1]) + 0.45 * ref_settled
        r1 = (q1^2) / (q1^2 + 0.12)
        log_m1 = r1 * log1p(c0[T] * m1) + (1.0 - r1) * ref_m1
        c_mack[i, T] = max(c0[T], expm1(log_m1))

        # Completeness-adaptive anchor with outage safeguard
        w4 = 0.18 * (1.0 - q1)^2
        w3 = 0.30 * (1.0 - q1)
        w2 = 0.30 * (q2^1.5)
        w1 = 0.72 * (q1^2) + 0.08 * q1
        if c0[T] < 0.5 && (c0[T - 2] + c0[T - 3]) >= 8.0
            w1 *= 0.10
        end
        wsum = max(w4 + w3 + w2 + w1, 1e-6)
        log_anc[i] = Float32(
            (w4 * log1p(c_mack[i, T - 3]) + w3 * log1p(c_mack[i, T - 2]) +
             w2 * log1p(c_mack[i, T - 1]) + w1 * log1p(c_mack[i, T])) / wsum
        )
    end

    return (
        log_anchor = log_anc,
        c_mack = c_mack,
        f_logs = f_logs,
        is_delayed = ones(Float32, K),
        q_est = q_est,
        lag_norm_cap = lag_norm_cap,
    )
end

"""
    compute_settled_dyn_stats(x_uni::Array{Float32,3}) -> Matrix{Float32}

Compute 4 strictly causal, scale-invariant dynamical summary features `(4, K)` from settled context
weeks:
1. `vol_settled`: standard deviation of weekly log-growth,
2. `range_settled`: scaled settled dynamic range `(max - min) / 3`,
3. `growth_autocorr`: lag-1 autocorrelation of settled weekly log-growth,
4. `delay_vs_dyn_noise`: ratio of lag-0 reporting inflation `log(f01)` to settled volatility.
"""
function compute_settled_dyn_stats(x_uni::Array{Float32,3})
    _, T, K = size(x_uni)
    out = zeros(Float32, N_DYN_STATS, K)
    for i in 1:K
        is_del = x_uni[10, T, i] > 0.5f0
        end_s = is_del ? (T - 2) : T
        l_ser = Float64.(x_uni[1, 1:end_s, i])
        nz_idx = findfirst(t -> x_uni[16, t, i] > 0.5f0, 1:end_s)
        vol, rng_s, ac1 = 0.05, 0.05, 0.0
        if !isnothing(nz_idx) && (end_s - nz_idx + 1) >= 3
            seg = l_ser[nz_idx:end_s]
            dl = diff(seg)
            vol = std(dl; corrected = false)
            rng_s = maximum(seg) - minimum(seg)
            if length(dl) >= 3
                a = @view dl[1:(end - 1)]
                b = @view dl[2:end]
                sa = std(a; corrected = false)
                sb = std(b; corrected = false)
                if sa > 1e-4 && sb > 1e-4
                    c_val = cor(a, b)
                    ac1 = isfinite(c_val) ? c_val : 0.0
                end
            end
        end
        f01_log = is_del ? Float64(x_uni[11, T, i]) : 0.0
        del_ratio = f01_log / max(vol + 0.08, 0.08)
        out[1, i] = Float32(clamp(vol, 0.0, 2.0))
        out[2, i] = Float32(clamp(rng_s / 3.0, 0.0, 2.0))
        out[3, i] = Float32(clamp(ac1, -1.0, 1.0))
        out[4, i] = Float32(clamp(del_ratio / 4.0, 0.0, 2.5))
    end
    return out
end

"""
    make_prompt_matrix(regime::Union{Nothing,Int,Symbol}, K::Int) -> Matrix{Float32}

Construct the `(5, K)` optional textbook pathogen prompt `[has_prompt, r1, r2, r3, r4]`.
Pass `regime = nothing` for completely blind zero-shot inference.
"""
function make_prompt_matrix(regime::Union{Nothing,Int,Symbol}, K::Int)
    arr = zeros(Float32, N_PROMPT_DIM, K)
    isnothing(regime) && return arr
    r_idx = if regime isa Symbol
        idx = findfirst(==(regime), REGIME_NAMES)
        isnothing(idx) && throw(ArgumentError("Unknown regime symbol $regime; expected one of $REGIME_NAMES"))
        idx
    else
        (1 <= regime <= N_EXPERTS) || throw(ArgumentError("regime index must be in 1:$N_EXPERTS"))
        regime
    end
    arr[1, :] .= 1.0f0
    arr[1 + r_idx, :] .= 1.0f0
    return arr
end

"""
    build_universal_features(tri::SurveillanceTriangle) -> UniversalFeatures

Transform a raw 4-release [`SurveillanceTriangle`](@ref) into column-major, strictly
scale-equivariant `UniversalFeatures` `(22, 16, K)` with zero absolute count ceiling.
"""
function build_universal_features(tri::SurveillanceTriangle)
    K = size(tri.c_releases, 1)
    T = size(tri.c_releases, 3)
    T == CTX_LEN || throw(ArgumentError("Expected CTX_LEN = $CTX_LEN weeks, got $T"))

    mk = compute_causal_mack_and_anchor(tri)
    log_anc = mk.log_anchor
    c_mack = mk.c_mack
    f_logs = mk.f_logs
    is_delayed = mk.is_delayed
    lag_norm_cap = mk.lag_norm_cap

    x_uni = zeros(Float32, N_UNI_FEATS, T, K)
    c_obs_now = zeros(Float32, 5, K)
    c_mack_now = zeros(Float32, 5, K)
    lag_now_norm = zeros(Float32, 5, K)

    cd_c0 = @view tri.c_releases[tri.root_idx, 1, :]
    cd_anc = Float64(log_anc[tri.root_idx])

    cal_sin = zeros(Float32, T)
    cal_cos = zeros(Float32, T)
    if !isnothing(tri.week_of_year)
        for t in 1:T
            ang = 2.0 * pi * (tri.week_of_year[t] / 52.1775)
            cal_sin[t] = Float32(sin(ang))
            cal_cos[t] = Float32(cos(ang))
        end
    end

    for i in 1:K
        c0 = @view tri.c_releases[i, 1, :]
        c1 = @view tri.c_releases[i, 2, :]
        c2 = @view tri.c_releases[i, 3, :]
        c3 = @view tri.c_releases[i, 4, :]
        p_idx = tri.parent_idxs[i]
        p0 = @view tri.c_releases[p_idx, 1, :]
        p_anc = Float64(log_anc[p_idx])
        anc = Float64(log_anc[i])

        lv = tri.levels[i]
        lv1 = lv === :country ? 1.0f0 : 0.0f0
        lv2 = lv === :province ? 1.0f0 : 0.0f0
        lv3 = (lv !== :country && lv !== :province) ? 1.0f0 : 0.0f0

        for j in 1:5
            t = T - 5 + j
            c_obs_now[j, i] = Float32(c0[t])
            c_mack_now[j, i] = Float32(c_mack[i, t])
            lag_now_norm[j, i] = lag_norm_cap[t]
        end

        for t in 1:T
            h1 = tri.has_rel[2, t]
            h2 = tri.has_rel[3, t]
            h3 = tri.has_rel[4, t]
            l0 = log1p(c0[t])
            l1 = log1p(c1[t] * h1)
            l2 = log1p(c2[t] * h2)
            l3 = log1p(c3[t] * h3)
            rev01 = h1 > 0.5f0 ? clamp(l0 - l1, -0.5, 3.0) : 0.0
            rev12 = h2 > 0.5f0 ? clamp(l1 - l2, -0.5, 3.0) : 0.0

            x_uni[1, t, i] = Float32(clamp(l0 - anc, -6.0, 6.0))
            x_uni[2, t, i] = h1 > 0.5f0 ? Float32(clamp(l1 - anc, -6.0, 6.0)) : 0.0f0
            x_uni[3, t, i] = h2 > 0.5f0 ? Float32(clamp(l2 - anc, -6.0, 6.0)) : 0.0f0
            x_uni[4, t, i] = h3 > 0.5f0 ? Float32(clamp(l3 - anc, -6.0, 6.0)) : 0.0f0
            x_uni[5, t, i] = Float32(rev01)
            x_uni[6, t, i] = Float32(rev12)
            x_uni[7, t, i] = Float32(clamp(log1p(c_mack[i, t]) - anc, -6.0, 6.0))
            x_uni[8, t, i] = lag_norm_cap[t]
            x_uni[9, t, i] = h1
            x_uni[10, t, i] = is_delayed[i]
            x_uni[11, t, i] = f_logs[1, i]
            x_uni[12, t, i] = f_logs[2, i]
            x_uni[13, t, i] = f_logs[3, i]
            x_uni[14, t, i] = Float32(clamp(log1p(p0[t]) - p_anc, -6.0, 6.0))
            x_uni[15, t, i] = Float32(clamp(log1p(cd_c0[t]) - cd_anc, -6.0, 6.0))
            x_uni[16, t, i] = c0[t] > 0.0 ? 1.0f0 : 0.0f0
            x_uni[17, t, i] = Float32(clamp(anc / 10.0, 0.0, 1.5))
            x_uni[18, t, i] = lv1
            x_uni[19, t, i] = lv2
            x_uni[20, t, i] = lv3
            x_uni[21, t, i] = cal_sin[t]
            x_uni[22, t, i] = cal_cos[t]
        end
    end

    dyn_stats = compute_settled_dyn_stats(x_uni)
    return UniversalFeatures(x_uni, dyn_stats, c_obs_now, c_mack_now, lag_now_norm, log_anc, is_delayed)
end
