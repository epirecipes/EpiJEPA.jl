"""Surveillance dataset loaders and synthetic delayed-reporting triangle helpers."""

"""
    load_wide_csv(path::AbstractString; n_large::Int=16, levels=nothing, parent_idxs=nothing, warn_missing::Bool=true)

Load a wide weekly surveillance CSV (`epi_week, date, <root>, <locations...>`) into a NamedTuple
`(dates, locations, levels, parent_idxs, counts)` where `counts` has shape `(K, T)`.

Pass explicit `levels` and `parent_idxs` whenever true administrative hierarchy metadata is
available; otherwise a simple column-order heuristic (`1` root, next `n_large` `:province`, rest
`:local` mapped to root `1`) is constructed. Missing cells are imputed to `0.0` with a warning
when `warn_missing = true`.
"""
function load_wide_csv(
    path::AbstractString;
    n_large::Int = 16,
    levels::Union{Nothing,AbstractVector{Symbol}} = nothing,
    parent_idxs::Union{Nothing,AbstractVector{Int}} = nothing,
    warn_missing::Bool = true,
)
    df = CSV.read(path, DataFrame)
    dates = string.(df[!, 2])
    loc_cols = names(df)[3:end]
    K = length(loc_cols)
    T = nrow(df)
    counts = zeros(Float64, K, T)
    n_missing = 0
    for (i, cname) in enumerate(loc_cols)
        col = df[!, cname]
        for t in 1:T
            v = col[t]
            if ismissing(v)
                n_missing += 1
                counts[i, t] = 0.0
            else
                counts[i, t] = Float64(v)
            end
        end
    end
    if warn_missing && n_missing > 0
        @warn "load_wide_csv imputed $n_missing missing cell(s) to 0.0 in $path"
    end
    nl = min(n_large, max(K - 1, 0))
    lvs = isnothing(levels) ? Symbol[i == 1 ? :country : (i <= 1 + nl ? :province : :local) for i in 1:K] : Symbol.(levels)
    pidxs = isnothing(parent_idxs) ? fill(1, K) : Int.(parent_idxs)
    return (
        dates = dates,
        locations = String.(loc_cols),
        levels = lvs,
        parent_idxs = pidxs,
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
    locations::AbstractVector{<:AbstractString},
    levels::AbstractVector{Symbol},
    parent_idxs::AbstractVector{Int},
    root_idx::Int = 1,
    week_of_year::Union{Nothing,AbstractVector{<:Real}} = nothing,
)
    K = size(v_by_lag, 2)
    T_panel = size(v_by_lag, 3)
    origin_t > CTX_LEN || throw(ArgumentError("origin_t ($origin_t) must exceed CTX_LEN ($CTX_LEN) so all context weeks are in-bounds"))
    (origin_t - 1) <= T_panel || throw(ArgumentError("origin_t - 1 ($(origin_t - 1)) exceeds panel length $T_panel"))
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
    woy = if isnothing(week_of_year)
        nothing
    elseif length(week_of_year) == CTX_LEN
        Float64.(week_of_year)
    elseif length(week_of_year) >= origin_t - 1
        Float64.(week_of_year[(origin_t - CTX_LEN):(origin_t - 1)])
    else
        throw(ArgumentError("week_of_year must have length $CTX_LEN or >= $(origin_t - 1) (got $(length(week_of_year)))"))
    end
    return SurveillanceTriangle(c_rel, has_rel, lag_vec, String.(locations), Symbol.(levels), Int.(parent_idxs), root_idx, woy)
end
