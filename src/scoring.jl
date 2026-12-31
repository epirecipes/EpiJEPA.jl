"""Exact proper scoring rules and calibration diagnostics matching the InsightNet / CDC Hubverse standard."""

"""
    score_wis_23(samples::AbstractVector{<:Real}, y_true::Real)

Compute exact 23-quantile Weighted Interval Score (`wis`), its `log(1+y)` counterpart (`log_wis`),
50% and 95% empirical coverage indicators (`cov50`, `cov95`), and signed quantile bias (`bias`).
"""
function score_wis_23(samples::AbstractVector{<:Real}, y_true::Real)
    s = Float64.(samples)
    y = Float64(y_true)
    qs = quantile(s, QL_23)
    pin = 0.0
    for i in eachindex(QL_23)
        tau = QL_23[i]
        d = y - qs[i]
        pin += max(tau * d, (tau - 1.0) * d)
    end
    wis = 2.0 * pin / length(QL_23)

    yl = log1p(max(y, 0.0))
    pin_l = 0.0
    for i in eachindex(QL_23)
        tau = QL_23[i]
        d = yl - log1p(max(qs[i], 0.0))
        pin_l += max(tau * d, (tau - 1.0) * d)
    end
    log_wis = 2.0 * pin_l / length(QL_23)

    cov50 = (y >= qs[7] && y <= qs[17]) ? 1.0 : 0.0
    cov95 = (y >= qs[2] && y <= qs[22]) ? 1.0 : 0.0
    # Tie-aware signed calibration bias in [-1, +1] (0.0 for exact deterministic forecast)
    frac_above = mean(qs .> y) + 0.5 * mean(qs .== y)
    bias = 2.0 * frac_above - 1.0
    return (wis = wis, log_wis = log_wis, cov50 = cov50, cov95 = cov95, bias = bias, quantiles = qs)
end

"""
    score_energy(samples::AbstractMatrix{<:Real}, y_true::AbstractVector{<:Real}) -> Float64

Exact multivariate Energy Score `E||X - y||₂ - 0.5 E||X - X'||₂` for an `(M, H)` trajectory matrix
`samples` and observed length-`H` vector `y_true`.
"""
function score_energy(samples::AbstractMatrix{<:Real}, y_true::AbstractVector{<:Real})
    M, H = size(samples)
    length(y_true) == H || throw(DimensionMismatch("Expected length $H, got $(length(y_true))"))
    d1 = 0.0
    for m in 1:M
        acc = 0.0
        for h in 1:H
            d = Float64(samples[m, h]) - Float64(y_true[h])
            acc += d * d
        end
        d1 += sqrt(acc)
    end
    d1 /= M

    d2 = 0.0
    for i in 1:M
        for j in (i + 1):M
            acc = 0.0
            for h in 1:H
                d = Float64(samples[i, h]) - Float64(samples[j, h])
                acc += d * d
            end
            d2 += 2.0 * sqrt(acc)
        end
    end
    d2 /= (M * M)
    return d1 - 0.5 * d2
end

"""
    score_trend_rps(s_future::AbstractVector{<:Real}, s_base::AbstractVector{<:Real}, y_future::Real, y_base::Real; threshold=TREND_THRESHOLD) -> Float64

Exact 3-category ordinal Ranked Probability Score (`decrease / stable / increase`) comparing
horizon `h >= 0` against `h = -1` (default ±10% Hubverse threshold `TREND_THRESHOLD`).
"""
function score_trend_rps(
    s_future::AbstractVector{<:Real},
    s_base::AbstractVector{<:Real},
    y_future::Real,
    y_base::Real;
    threshold::Float64 = TREND_THRESHOLD,
)
    M = length(s_future)
    p_dec = 0.0
    p_inc = 0.0
    for m in 1:M
        rel = (Float64(s_future[m]) - Float64(s_base[m])) / max(Float64(s_base[m]), 1.0)
        if rel <= -threshold
            p_dec += 1.0
        elseif rel >= threshold
            p_inc += 1.0
        end
    end
    p_dec /= M
    p_inc /= M
    p_stb = max(0.0, 1.0 - p_dec - p_inc)

    rel_o = (Float64(y_future) - Float64(y_base)) / max(Float64(y_base), 1.0)
    o_dec = rel_o <= -threshold ? 1.0 : 0.0
    o_inc = rel_o >= threshold ? 1.0 : 0.0
    o_stb = 1.0 - o_dec - o_inc

    return (p_dec - o_dec)^2 + ((p_dec + p_stb) - (o_dec + o_stb))^2
end

"""
    score_presence_brier(samples::AbstractVector{<:Real}, y_true::Real) -> Float64

Brier score for nonzero case presence `P(Y >= 1)`.
"""
function score_presence_brier(samples::AbstractVector{<:Real}, y_true::Real)
    p_pos = mean(Float64.(samples) .>= 1.0)
    o_pos = y_true >= 1.0 ? 1.0 : 0.0
    return (p_pos - o_pos)^2
end

"""
    compute_mce11(samples_list, truths) -> Float64

Mean Calibration Error across all 11 central prediction intervals
`(10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 95%, 98%)` of `QL_23`.
"""
function compute_mce11(samples_list::Vector{Vector{Float64}}, truths::Vector{Float64})
    n = length(truths)
    n == 0 && return NaN
    cov_counts = zeros(Float64, 11)
    for (s, y) in zip(samples_list, truths)
        qs = quantile(s, QL_23)
        for i in 1:11
            if y >= qs[i] && y <= qs[24 - i]
                cov_counts[i] += 1.0
            end
        end
    end
    errs = Float64[abs(cov_counts[i] / n - (1.0 - Float64(SOFT_PIT_ALPHAS[i]))) for i in 1:11]
    return mean(errs)
end

"""
    evaluate_forecasts(fc::TrajectoryForecast, truth::AbstractMatrix{<:Real};
                       eval_horizons=0:3, baseline::Union{Nothing,TrajectoryForecast}=nothing) -> ProperScoreSummary

Score a [`TrajectoryForecast`](@ref) against ground truth `truth` of shape `(9, K)` (matching
`HORIZONS = -5:3`) over `eval_horizons`, optionally normalizing `rel_wis` and `rel_es` against a
baseline [`TrajectoryForecast`](@ref).
"""
function evaluate_forecasts(
    fc::TrajectoryForecast,
    truth::AbstractMatrix{<:Real};
    eval_horizons = 0:3,
    baseline::Union{Nothing,TrajectoryForecast} = nothing,
)
    h_idxs = Int[]
    for h in eval_horizons
        idx = findfirst(==(h), fc.horizons)
        isnothing(idx) && throw(ArgumentError("Requested horizon $h not found in forecast horizons $(fc.horizons)"))
        push!(h_idxs, idx)
    end
    K = size(fc.samples, 3)

    wis_vals = Float64[]
    lw_vals = Float64[]
    c50_vals = Float64[]
    c95_vals = Float64[]
    es_vals = Float64[]
    rps_vals = Float64[]
    brier_vals = Float64[]
    s_list = Vector{Float64}[]
    y_list = Float64[]

    base_wis = Float64[]
    base_es = Float64[]

    idx_m1 = findfirst(==(-1), fc.horizons)
    for k in 1:K
        for hi in h_idxs
            col = vec(@view fc.samples[:, hi, k])
            yt = Float64(truth[hi, k])
            sc = score_wis_23(col, yt)
            push!(wis_vals, sc.wis)
            push!(lw_vals, sc.log_wis)
            push!(c50_vals, sc.cov50)
            push!(c95_vals, sc.cov95)
            push!(brier_vals, score_presence_brier(col, yt))
            push!(s_list, col)
            push!(y_list, yt)
            if !isnothing(baseline)
                push!(base_wis, score_wis_23(vec(@view baseline.samples[:, hi, k]), yt).wis)
            end
            if !isnothing(idx_m1) && fc.horizons[hi] >= 0
                push!(rps_vals, score_trend_rps(col, vec(@view fc.samples[:, idx_m1, k]), yt, truth[idx_m1, k]))
            end
        end
        sub_s = @view fc.samples[:, h_idxs, k]
        sub_y = Float64[truth[hi, k] for hi in h_idxs]
        push!(es_vals, score_energy(sub_s, sub_y))
        if !isnothing(baseline)
            push!(base_es, score_energy(@view(baseline.samples[:, h_idxs, k]), sub_y))
        end
    end

    mw = mean(wis_vals)
    mes = mean(es_vals)
    rel_w = isnothing(baseline) ? 1.0 : mw / max(mean(base_wis), 1e-9)
    rel_e = isnothing(baseline) ? 1.0 : mes / max(mean(base_es), 1e-9)
    return ProperScoreSummary(
        length(wis_vals),
        mw,
        rel_w,
        mean(lw_vals),
        mean(c50_vals),
        mean(c95_vals),
        compute_mce11(s_list, y_list),
        mes,
        rel_e,
        isempty(rps_vals) ? NaN : mean(rps_vals),
        mean(brier_vals),
    )
end
