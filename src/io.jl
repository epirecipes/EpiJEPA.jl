"""Surveillance dataset loaders and synthetic delayed-reporting triangle helpers."""

"""
    load_wide_csv(path::AbstractString; n_large::Int=16)

Load a wide weekly surveillance CSV (`epi_week, date, US_National, <locations...>`) such as curated
Project Tycho panels into a NamedTuple containing
`(dates, locations, levels, parent_idxs, counts)` where `counts` has shape `(K, T)`.
"""
function load_wide_csv(path::AbstractString; n_large::Int = 16)
    df = CSV.read(path, DataFrame)
    dates = string.(df[!, 2])
    loc_cols = names(df)[3:end]
    K = length(loc_cols)
    T = nrow(df)
    counts = zeros(Float64, K, T)
    for (i, cname) in enumerate(loc_cols)
        col = df[!, cname]
        for t in 1:T
            v = col[t]
            counts[i, t] = ismissing(v) ? 0.0 : Float64(v)
        end
    end
    nl = min(n_large, max(K - 1, 0))
    levels = Symbol[i == 1 ? :country : (i <= 1 + nl ? :province : :local) for i in 1:K]
    parent_idxs = Int[i <= 1 + nl ? 1 : (2 + mod(i - 2 - nl, max(nl, 1))) for i in 1:K]
    return (
        dates = dates,
        locations = String.(loc_cols),
        levels = levels,
        parent_idxs = parent_idxs,
        counts = counts,
    )
end

"""
    simulate_delayed_panel(counts::AbstractMatrix{<:Real}; seed::Int=42, base_q=(0.36, 0.74, 0.91, 0.97, 0.995)) -> Array{Float64,3}

Apply monotone location-heterogeneous binomial reporting thinning to a settled count matrix
`counts` `(K, T)` to produce a realistic 5-lag vintage array `v_by_lag` of shape `(5, K, T)` where
lag index `1..4` correspond to `2d, 9d, 16d, 23d` lags and index `5` is settled truth.
"""
function simulate_delayed_panel(
    counts::AbstractMatrix{<:Real};
    seed::Int = 42,
    base_q::NTuple{5,Float64} = (0.36, 0.74, 0.91, 0.97, 0.995),
)
    rng = MersenneTwister(seed)
    K, T = size(counts)
    v_by_lag = zeros(Float64, 5, K, T)
    v_by_lag[5, :, :] .= Float64.(counts)
    bq = collect(base_q)
    for k in 1:K
        mult = 0.82 + 0.40 * rand(rng)
        ql = clamp.(bq .^ mult, 0.12, 0.998)
        cur = round.(Int, max.(Float64.(counts[k, :]), 0.0))
        for lag in 4:-1:1
            cond_p = clamp(ql[lag] / (lag < 4 ? ql[lag + 1] : 1.0), 0.05, 0.995)
            cur = Int[c > 0 ? rand(rng, Binomial(c, cond_p)) : 0 for c in cur]
            v_by_lag[lag, k, :] .= Float64.(cur)
        end
    end
    return v_by_lag
end

"""
    make_delayed_triangle(v_by_lag::Array{Float64,3}, origin_t::Int;
                          locations, levels, parent_idxs, root_idx=1, week_of_year=nothing) -> SurveillanceTriangle

Slice a strictly causal 4-release [`SurveillanceTriangle`](@ref) at reference week `origin_t`
(context weeks `origin_t - 16 .. origin_t - 1`) from a vintage array `v_by_lag` `(5, K, T)`.
"""
function make_delayed_triangle(
    v_by_lag::Array{Float64,3},
    origin_t::Int;
    locations::Vector{String},
    levels::Vector{Symbol},
    parent_idxs::Vector{Int},
    root_idx::Int = 1,
    week_of_year::Union{Nothing,Vector{Float64}} = nothing,
)
    K = size(v_by_lag, 2)
    c_rel = zeros(Float64, K, 4, CTX_LEN)
    has_rel = zeros(Float32, 4, CTX_LEN)
    for k_rel in 1:4
        v_idx = origin_t - (k_rel - 1)
        for pos in 1:CTX_LEN
            w = origin_t - CTX_LEN - 1 + pos
            if w >= 1 && w < v_idx
                has_rel[k_rel, pos] = 1.0f0
                lag_idx = min(5, v_idx - w)
                c_rel[:, k_rel, pos] .= @view v_by_lag[lag_idx, :, w]
            end
        end
    end
    lag_vec = Float64[7.0 * (CTX_LEN - pos) + 2.0 for pos in 1:CTX_LEN]
    return SurveillanceTriangle(c_rel, has_rel, lag_vec, locations, levels, parent_idxs, root_idx, week_of_year)
end
