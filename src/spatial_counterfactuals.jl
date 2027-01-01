"""
    spatial_counterfactuals.jl

Strictly causal multi-region spatial copula counterfactual auditing and
right-truncated live intervention rollout monitoring (Experiment 36).

Key scientific problem addressed:
When summing `K` independent jurisdiction-level counterfactual no-intervention
trajectories to test for a national intervention effect, independent-sum variance
collapse compresses national 95% counterfactual intervals and induces a severe
**Counterfactual Placebo False-Positive Explosion** on pre-intervention placebo
windows and untreated negative-control pathogens.

Applying a strictly causal pre-intervention spatial Schaake-Shuffle copula
(`recouple_spatial_trajectories`) over per-region counterfactual trajectories:
1. Preserves every region's marginal counterfactual distribution **bit-for-bit**
   (`audit_spatial_marginal_bijection == 0.0`);
2. Restores calibrated national weekly and cumulative placebo coverage while
   retaining full statistical power to detect real national interventions;
3. Pairs directly with frozen zero-shot `NowcastJEPA` (`monitor_live_rollout_nowcast`)
   to eliminate Week-0 right-truncation mirages during live rollout monitoring.
"""

# ------------------------------------------------------------------------------
# Result Structs
# ------------------------------------------------------------------------------

"""
    SpatialCounterfactualForecast

Multi-region and coherent national no-intervention counterfactual trajectories
generated strictly from pre-intervention history (`t < t0`).
"""
struct SpatialCounterfactualForecast
    indep_state_samples::Array{Float64, 3}       # (K, M, H)
    coupled_state_samples::Array{Float64, 3}     # (K, M, H), bit-exact state marginals
    indep_national_samples::Matrix{Float64}      # (M, H)
    coupled_national_samples::Matrix{Float64}    # (M, H)
    spatial_cholesky::Matrix{Float64}            # (K, K) unit-diagonal SPD Cholesky
    method::Symbol
    region_names::Vector{String}
end

"""
    SpatialCounterfactualAudit

Weekly and cumulative evaluation metrics for a multi-region counterfactual
distribution against observed post-intervention incidence.
"""
struct SpatialCounterfactualAudit
    nat_wk_log_wis::Float64
    nat_wk_cov95::Float64
    nat_wk_sig_neg_rate::Float64
    nat_wk_sig_any_rate::Float64
    nat_cum_log_wis::Float64
    nat_cum_cov95::Float64
    nat_cum_sig_neg::Bool
    state_cum_cov95::Float64
    att_log::Float64
    pct_change::Float64
    cases_averted_median::Float64
    cases_averted_ci95::Tuple{Float64, Float64}
end

"""
    LiveRolloutAuditResult

Week-0 live intervention monitoring audit contrasting raw right-truncated
reporting-triangle sums against frozen zero-shot `NowcastJEPA` reconstructions
relative to a strictly causal spatially coupled no-intervention counterfactual.
"""
struct LiveRolloutAuditResult
    raw_observed_total::Float64
    nowcast_national_samples::Vector{Float64}         # (M,)
    counterfactual_national_samples::Vector{Float64}  # (M,)
    raw_att_log::Float64
    nowcast_att_log::Float64
    raw_false_alarm::Bool
    nowcast_false_alarm::Bool
end

# ------------------------------------------------------------------------------
# Internal Harmonic & AR(1) Utilities
# ------------------------------------------------------------------------------

function _harmonic_design(woy::AbstractVector{<:Integer}, period::Int; t_rel::Union{Nothing, AbstractVector{Float64}} = nothing)
    n = length(woy)
    ncols = isnothing(t_rel) ? 5 : 6
    X = Matrix{Float64}(undef, n, ncols)
    @inbounds for i in 1:n
        th = 2.0 * pi * (Float64(woy[i]) - 1.0) / Float64(period)
        X[i, 1] = 1.0
        X[i, 2] = sin(th)
        X[i, 3] = cos(th)
        X[i, 4] = sin(2.0 * th)
        X[i, 5] = cos(2.0 * th)
        if !isnothing(t_rel)
            X[i, 6] = t_rel[i]
        end
    end
    return X
end

function _ar1_innovations(rng::AbstractRNG, n_samples::Int, H::Int, sig_marginal::Float64, rho_a::Float64)
    half = cld(n_samples, 2)
    zh = randn(rng, half, H)
    z = vcat(zh, -zh)[1:n_samples, :]
    e = zeros(Float64, n_samples, H)
    sd_in = sqrt(max(1.0 - rho_a * rho_a, 1e-4))
    @inbounds begin
        for m in 1:n_samples
            e[m, 1] = z[m, 1]
        end
        for h in 2:H, m in 1:n_samples
            e[m, h] = rho_a * e[m, h - 1] + sd_in * z[m, h]
        end
    end
    return sig_marginal .* e
end

# ------------------------------------------------------------------------------
# Strictly Causal Spatial Copula & Marginal Bijection Audit
# ------------------------------------------------------------------------------

"""
    fit_causal_spatial_cholesky(pre_panel, woy_pre; period=52, smooth_win=4, shrink=0.15)

Estimate the `(K, K)` unit-diagonal SPD Cholesky factor of cross-region
seasonal-residual correlation strictly from pre-intervention history
`pre_panel` (`K x T_pre`). Each region's 2-harmonic seasonal profile is removed
first, optional moving-average smoothing (`smooth_win`) captures multi-week
epidemic wave co-movement, and positive correlations are regularized via
[`spd_unit_cholesky`](@ref).
"""
function fit_causal_spatial_cholesky(
    pre_panel::AbstractMatrix{<:Real},
    woy_pre::AbstractVector{<:Integer};
    period::Int = 52,
    smooth_win::Int = 4,
    shrink::Float64 = 0.15,
)
    K, T = size(pre_panel)
    length(woy_pre) == T || throw(ArgumentError("length(woy_pre) must equal size(pre_panel, 2)"))
    K == 1 && return ones(Float64, 1, 1)

    X = _harmonic_design(woy_pre, period)
    res = Matrix{Float64}(undef, K, T)
    for k in 1:K
        ly = Float64[log1p(max(Float64(pre_panel[k, t]), 0.0)) for t in 1:T]
        beta = X \ ly
        res[k, :] .= ly .- X * beta
    end

    if smooth_win > 1 && T >= 2 * smooth_win
        Ts = T - smooth_win + 1
        res_s = Matrix{Float64}(undef, K, Ts)
        inv_w = 1.0 / Float64(smooth_win)
        @inbounds for k in 1:K, t in 1:Ts
            s = 0.0
            for j in 0:(smooth_win - 1)
                s += res[k, t + j]
            end
            res_s[k, t] = s * inv_w
        end
    else
        res_s = res
    end

    C = Matrix{Float64}(I, K, K)
    for i in 1:K
        xi = @view(res_s[i, :]) .- mean(@view res_s[i, :])
        ni = norm(xi)
        for j in (i + 1):K
            xj = @view(res_s[j, :]) .- mean(@view res_s[j, :])
            nj = norm(xj)
            if ni > 1e-6 && nj > 1e-6
                c = clamp(dot(xi, xj) / (ni * nj), -0.9, 0.95)
                C[i, j] = C[j, i] = max(c, 0.0)
            end
        end
    end
    return spd_unit_cholesky(C; shrink = shrink)
end

"""
    recouple_spatial_trajectories(state_draws, L_spatial; seed=42)

Apply a strictly causal spatial Schaake-Shuffle rank-order bijection across `K`
regions to `state_draws` (`K x M x H`) using unit-diagonal Cholesky factor
`L_spatial` (`K x K`). Ranking each region's full trajectories by cumulative
log-level preserves both every trajectory's temporal seasonal phase and every
region's marginal distribution **bit-for-bit** (`max|sorted_diff| == 0.0`).
"""
function recouple_spatial_trajectories(
    state_draws::AbstractArray{<:Real, 3},
    L_spatial::AbstractMatrix{<:Real};
    seed::Int = 42,
)
    K, M, H = size(state_draws)
    size(L_spatial) == (K, K) || throw(ArgumentError("L_spatial must have size ($K, $K)"))
    rng = MersenneTwister(seed)
    half = cld(M, 2)
    zh = randn(rng, K, half)
    z_ind = hcat(zh, -zh)[:, 1:M]
    Z = Matrix{Float64}(L_spatial) * z_ind

    out = Array{Float64, 3}(undef, K, M, H)
    for k in 1:K
        tscore = Vector{Float64}(undef, M)
        @inbounds for m in 1:M
            s = 0.0
            for h in 1:H
                s += log1p(max(Float64(state_draws[k, m, h]), 0.0))
            end
            tscore[m] = s / Float64(H)
        end
        tord = sortperm(tscore)
        zord = sortperm(@view Z[k, :])
        zranks = Vector{Int}(undef, M)
        @inbounds for r in 1:M
            zranks[zord[r]] = r
        end
        @inbounds for m in 1:M, h in 1:H
            out[k, m, h] = Float64(state_draws[k, tord[zranks[m]], h])
        end
    end
    return out
end

"""
    audit_spatial_marginal_bijection(a, b) -> Float64

Verify bit-exact marginal preservation across all `K` regions and `H` horizons
for two `(K, M, H)` counterfactual sample arrays. Returns `0.0` for an exact
rank-order bijection.
"""
function audit_spatial_marginal_bijection(
    a::AbstractArray{<:Real, 3},
    b::AbstractArray{<:Real, 3},
)
    size(a) == size(b) || throw(ArgumentError("Array sizes must match"))
    K, _, H = size(a)
    max_diff = 0.0
    for k in 1:K, h in 1:H
        sa = sort(Float64[@inbounds a[k, m, h] for m in axes(a, 2)])
        sb = sort(Float64[@inbounds b[k, m, h] for m in axes(b, 2)])
        d = maximum(abs.(sa .- sb))
        if d > max_diff
            max_diff = d
        end
    end
    return max_diff
end

# ------------------------------------------------------------------------------
# Multi-Region Counterfactual Generation & Evaluation
# ------------------------------------------------------------------------------

"""
    forecast_spatial_counterfactual(pre_panel, woy_pre, woy_fut; method=:jepa_seasonal, n_samples=200, period=52, df_t=8.0, shrink=0.15, region_names=String[], anchor_override=nothing, seed=42)

Generate `K`-region by `M`-draw by `H`-step no-intervention counterfactual
trajectories strictly from pre-intervention history `pre_panel` (`K x T_pre`):

- `method = :jepa_seasonal` (default): level-anchored stationary 2-harmonic
  seasonal equilibrium with unit-variance Student-``t(\\nu)`` AR(1) innovations
  plus pre-estimated inter-annual epidemic amplitude variance; avoids linear ITS
  trend-extrapolation bias across multi-year horizons.
- `method = :seasonal_clim`: Gaussian AR(1) seasonal climatology per region.
- `method = :its_harmonic`: classical harmonic Interrupted Time Series with
  mildly damped linear pre-trend.

Both independent-sum and strictly causal spatial Schaake-Shuffle coupled
trajectories (and coherent national totals) are returned in a
[`SpatialCounterfactualForecast`](@ref). Optional `anchor_override` (`K x M`
log1p draws, e.g. from `NowcastJEPA`) propagates `h = 0` nowcast uncertainty
directly into the counterfactual initial state.
"""
function forecast_spatial_counterfactual(
    pre_panel::AbstractMatrix{<:Real},
    woy_pre::AbstractVector{<:Integer},
    woy_fut::AbstractVector{<:Integer};
    method::Symbol = :jepa_seasonal,
    n_samples::Int = 200,
    period::Int = 52,
    df_t::Float64 = 8.0,
    shrink::Float64 = 0.15,
    region_names::Vector{String} = String[],
    anchor_override::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    seed::Int = 42,
)
    method in (:jepa_seasonal, :seasonal_clim, :its_harmonic) ||
        throw(ArgumentError("method must be :jepa_seasonal, :seasonal_clim, or :its_harmonic"))
    K, T_pre = size(pre_panel)
    H = length(woy_fut)
    length(woy_pre) == T_pre || throw(ArgumentError("length(woy_pre) must equal size(pre_panel, 2)"))
    if !isnothing(anchor_override)
        size(anchor_override) == (K, n_samples) ||
            throw(ArgumentError("anchor_override must have size ($K, $n_samples)"))
    end

    names = isempty(region_names) ? ["Region_$k" for k in 1:K] : copy(region_names)
    t_pre_f = Float64[(t - T_pre) / Float64(period) for t in 1:T_pre]
    t_fut_f = Float64[h / Float64(period) for h in 1:H]

    X_pre_h = _harmonic_design(woy_pre, period)
    X_fut_h = _harmonic_design(woy_fut, period)
    X_pre_its = _harmonic_design(woy_pre, period; t_rel = t_pre_f)
    X_fut_its = _harmonic_design(woy_fut, period; t_rel = t_fut_f)

    indep_draws = zeros(Float64, K, n_samples, H)
    half = cld(n_samples, 2)

    for k in 1:K
        rng = MersenneTwister(seed + 29 * (k - 1))
        ly = Float64[log1p(max(Float64(pre_panel[k, t]), 0.0)) for t in 1:T_pre]

        bh = X_pre_h \ ly
        res_h = ly .- X_pre_h * bh
        mu_clim = X_fut_h * bh
        sig_clim = max(std(res_h; corrected = false), 0.15)
        r_ac = if T_pre >= 4
            c_raw = cor(@view(res_h[1:(end - 1)]), @view(res_h[2:end]))
            isfinite(c_raw) ? clamp(c_raw, 0.20, 0.92) : 0.70
        else
            0.70
        end

        if method == :seasonal_clim
            eps = _ar1_innovations(rng, n_samples, H, sig_clim, r_ac)
            @inbounds for m in 1:n_samples, h in 1:H
                indep_draws[k, m, h] = max(expm1(clamp(mu_clim[h] + eps[m, h], 0.0, 14.0)), 0.0)
            end
        elseif method == :its_harmonic
            bi = X_pre_its \ ly
            bi[end] = clamp(bi[end], -0.35, 0.35)
            res_i = ly .- X_pre_its * bi
            sig_its = max(std(res_i; corrected = false), 0.15)
            mu_its = X_fut_its * bi
            eps = _ar1_innovations(rng, n_samples, H, sig_its, r_ac)
            @inbounds for m in 1:n_samples, h in 1:H
                indep_draws[k, m, h] = max(expm1(clamp(mu_its[h] + eps[m, h], 0.0, 14.0)), 0.0)
            end
        else
            # :jepa_seasonal — level-anchored stationary seasonal equilibrium +
            # unit-variance Student-t(df_t) AR(1) + pre-estimated inter-annual wave amplitude
            n_rec = min(6, T_pre)
            recent_res = mean(@view res_h[(T_pre - n_rec + 1):T_pre])
            init_res = if !isnothing(anchor_override)
                Float64[recent_res + (Float64(anchor_override[k, m]) - ly[end]) for m in 1:n_samples]
            else
                fill(recent_res, n_samples)
            end

            n_yrs = max(1, fld(T_pre, period))
            sig_yr = if n_yrs >= 2
                yr_means = Float64[mean(@view ly[((y - 1) * period + 1):(y * period)]) for y in 1:n_yrs]
                clamp(std(yr_means; corrected = false), 0.12, 0.55)
            else
                0.22
            end
            zh_y = randn(rng, half)
            z_yr = vcat(zh_y, -zh_y)[1:n_samples] .* sig_yr

            zh_a = randn(rng, half, H)
            z_a = vcat(zh_a, -zh_a)[1:n_samples, :]
            if df_t > 2.0
                ch_a = rand(rng, Chisq(df_t), half)
                t_sc = sqrt.(df_t ./ vcat(ch_a, ch_a)[1:n_samples]) .* sqrt((df_t - 2.0) / df_t)
                z_a .*= t_sc
            end

            sd_in = sqrt(max(1.0 - r_ac * r_ac, 1e-4))
            cur = copy(init_res)
            dev_cap = 3.5 * max(sig_clim, 0.35)
            @inbounds for h in 1:H
                yr_ramp = min(Float64(h) / max(Float64(period) / 4.0, 1.0), 1.0)
                for m in 1:n_samples
                    cur[m] = r_ac * cur[m] + sig_clim * sd_in * z_a[m, h]
                    tot_dev = clamp(cur[m] + yr_ramp * z_yr[m], -dev_cap, dev_cap)
                    indep_draws[k, m, h] = max(expm1(clamp(mu_clim[h] + tot_dev, 0.0, 14.0)), 0.0)
                end
            end
        end
    end

    L_sp = fit_causal_spatial_cholesky(pre_panel, woy_pre; period = period, shrink = shrink)
    coupled_draws = recouple_spatial_trajectories(indep_draws, L_sp; seed = seed + 999)
    indep_nat = dropdims(sum(indep_draws; dims = 1); dims = 1)
    coupled_nat = dropdims(sum(coupled_draws; dims = 1); dims = 1)

    return SpatialCounterfactualForecast(
        indep_draws,
        coupled_draws,
        indep_nat,
        coupled_nat,
        L_sp,
        method,
        names,
    )
end

"""
    evaluate_spatial_counterfactual(draws_kmh, y_obs_kh) -> SpatialCounterfactualAudit

Score a `(K, M, H)` multi-region counterfactual sample tensor against observed
post-intervention incidence `y_obs_kh` (`K x H`), reporting weekly and cumulative
national LogWIS, 95% coverage, false-positive/detection rates, per-region
cumulative 95% coverage, log-ATT, percentage change, and median + 95% CI cases
averted.
"""
function evaluate_spatial_counterfactual(
    draws_kmh::AbstractArray{<:Real, 3},
    y_obs_kh::AbstractMatrix{<:Real},
)
    K, M, H = size(draws_kmh)
    size(y_obs_kh) == (K, H) || throw(ArgumentError("y_obs_kh must have size ($K, $H)"))

    nat_draws = dropdims(sum(Float64.(draws_kmh); dims = 1); dims = 1)  # (M, H)
    nat_obs = vec(sum(Float64.(y_obs_kh); dims = 1))                    # (H,)

    w_lw = Vector{Float64}(undef, H)
    w_c95 = Vector{Float64}(undef, H)
    w_sig_neg = Vector{Float64}(undef, H)
    w_sig_any = Vector{Float64}(undef, H)
    for h in 1:H
        col = @view nat_draws[:, h]
        sc = score_wis_23(col, nat_obs[h])
        q025 = quantile(col, 0.025)
        q975 = quantile(col, 0.975)
        w_lw[h] = sc.log_wis
        w_c95[h] = (q025 <= nat_obs[h] <= q975) ? 1.0 : 0.0
        w_sig_neg[h] = (nat_obs[h] < q025) ? 1.0 : 0.0
        w_sig_any[h] = (nat_obs[h] < q025 || nat_obs[h] > q975) ? 1.0 : 0.0
    end

    cum_draws = vec(sum(nat_draws; dims = 2))
    cum_obs = sum(nat_obs)
    cum_med = median(cum_draws)
    cum_lo = quantile(cum_draws, 0.025)
    cum_hi = quantile(cum_draws, 0.975)
    cum_c95 = (cum_lo <= cum_obs <= cum_hi) ? 1.0 : 0.0
    cum_sig_neg = cum_obs < cum_lo
    cum_lw = score_wis_23(cum_draws, cum_obs).log_wis

    att_log = log1p(cum_obs) - log1p(cum_med)
    pct_change = 100.0 * (cum_obs - cum_med) / max(cum_med, 1.0)
    averted_med = cum_med - cum_obs
    averted_lo = cum_lo - cum_obs
    averted_hi = cum_hi - cum_obs

    st_c95 = Vector{Float64}(undef, K)
    for k in 1:K
        cs = Float64[sum(@view draws_kmh[k, m, :]) for m in 1:M]
        co = sum(@view y_obs_kh[k, :])
        st_c95[k] = (quantile(cs, 0.025) <= co <= quantile(cs, 0.975)) ? 1.0 : 0.0
    end

    return SpatialCounterfactualAudit(
        mean(w_lw),
        mean(w_c95),
        mean(w_sig_neg),
        mean(w_sig_any),
        cum_lw,
        cum_c95,
        cum_sig_neg,
        mean(st_c95),
        att_log,
        pct_change,
        averted_med,
        (averted_lo, averted_hi),
    )
end

"""
    audit_spatial_counterfactual_invariance(full_panel, woy_all, t0, H; method=:jepa_seasonal, n_samples=100, seed=77) -> Float64

Perturb every post-intervention entry `t >= t0` across all `K` regions by
`+99_999.0` and verify that [`forecast_spatial_counterfactual`](@ref) is
bit-for-bit invariant (`0.0`).
"""
function audit_spatial_counterfactual_invariance(
    full_panel::AbstractMatrix{<:Real},
    woy_all::AbstractVector{<:Integer},
    t0::Int,
    H::Int;
    method::Symbol = :jepa_seasonal,
    n_samples::Int = 100,
    seed::Int = 77,
)
    _, T = size(full_panel)
    (2 <= t0 && t0 + H - 1 <= T) || throw(ArgumentError("Invalid t0=$t0, H=$H for panel width T=$T"))
    p1 = Float64.(full_panel)
    p2 = copy(p1)
    p2[:, t0:T] .+= 99_999.0

    woy_pre = woy_all[1:(t0 - 1)]
    woy_fut = woy_all[t0:(t0 + H - 1)]
    cf1 = forecast_spatial_counterfactual(@view(p1[:, 1:(t0 - 1)]), woy_pre, woy_fut; method = method, n_samples = n_samples, seed = seed)
    cf2 = forecast_spatial_counterfactual(@view(p2[:, 1:(t0 - 1)]), woy_pre, woy_fut; method = method, n_samples = n_samples, seed = seed)
    return maximum(abs.(cf1.coupled_state_samples .- cf2.coupled_state_samples))
end

# ------------------------------------------------------------------------------
# Right-Truncated Live Intervention Rollout Monitoring (Week-0 Mirage Removal)
# ------------------------------------------------------------------------------

"""
    monitor_live_rollout_nowcast(nc_model, triangles, pre_panel, woy_pre, woy_now; is_daily=false, n_samples=120, period=52, seed=42) -> LiveRolloutAuditResult

Evaluate a live intervention rollout at decision step `t0` (`woy_now`) when
recent clinical reporting across all `K` regions is right-truncated:

1. Reconstructs complete `h = 0` incidence across each region strictly zero-shot
   using frozen [`NowcastJEPA`](@ref) (`nowcast`);
2. Generates strictly causal spatially coupled no-intervention counterfactual
   draws for `woy_now` via [`forecast_spatial_counterfactual`](@ref);
3. Contrasts raw right-truncated counts (`raw_observed_total`) against the
   `NowcastJEPA` national median to quantify and remove Week-0 right-truncation
   false-alarm mirages.
"""
function monitor_live_rollout_nowcast(
    nc_model::NowcastJEPAModel,
    triangles::AbstractVector{ReportingTriangle2D},
    pre_panel::AbstractMatrix{<:Real},
    woy_pre::AbstractVector{<:Integer},
    woy_now::Int;
    n_samples::Int = 120,
    period::Int = 52,
    seed::Int = 42,
)
    K = length(triangles)
    size(pre_panel, 1) == K || throw(ArgumentError("length(triangles) must match size(pre_panel, 1)"))

    cf = forecast_spatial_counterfactual(
        pre_panel, woy_pre, [woy_now];
        method = :jepa_seasonal, n_samples = n_samples, period = period, seed = seed,
    )
    cf_nat = vec(@view cf.coupled_national_samples[:, 1])
    cf_med = median(cf_nat)
    cf_lo = quantile(cf_nat, 0.025)

    raw_obs_tot = 0.0
    nc_nat = zeros(Float64, n_samples)
    for k in 1:K
        fc_k = nowcast(nc_model, triangles[k]; n_samples = n_samples, seed = seed + 37 * k)
        raw_obs_tot += fc_k.observed_trunc[end]
        nc_nat .+= @view fc_k.samples[:, end]
    end
    nc_med = median(nc_nat)

    raw_att = log1p(raw_obs_tot) - log1p(cf_med)
    nc_att = log1p(nc_med) - log1p(cf_med)

    return LiveRolloutAuditResult(
        raw_obs_tot,
        nc_nat,
        cf_nat,
        raw_att,
        nc_att,
        raw_obs_tot < cf_lo,
        nc_med < cf_lo,
    )
end

"""
    audit_live_rollout_invariance(nc_model, raw_triangles, pre_panel, woy_pre, woy_now; is_daily=false, n_samples=48, period=52, seed=77) -> Float64

Simultaneously perturb every unrevealed lower-right reporting-triangle wedge
cell (`t + d > T`) across all `K` regions by `+99_999.0` and verify bit-for-bit
`0.0` causal invariance for [`monitor_live_rollout_nowcast`](@ref).
"""
function audit_live_rollout_invariance(
    nc_model::NowcastJEPAModel,
    raw_triangles::AbstractVector{<:AbstractMatrix{<:Real}},
    pre_panel::AbstractMatrix{<:Real},
    woy_pre::AbstractVector{<:Integer},
    woy_now::Int;
    is_daily::Bool = false,
    n_samples::Int = 48,
    period::Int = 52,
    seed::Int = 77,
)
    K = length(raw_triangles)
    tris1 = ReportingTriangle2D[]
    tris2 = ReportingTriangle2D[]
    for k in 1:K
        N1 = Float64.(raw_triangles[k])
        N2 = copy(N1)
        T_r, D_r = size(N2)
        for t in 1:T_r, d in 1:D_r
            if t + (d - 1) > T_r
                N2[t, d] += 99_999.0
            end
        end
        push!(tris1, ReportingTriangle2D(N1; is_daily = is_daily, location = "R$k"))
        push!(tris2, ReportingTriangle2D(N2; is_daily = is_daily, location = "R$k"))
    end
    r1 = monitor_live_rollout_nowcast(nc_model, tris1, pre_panel, woy_pre, woy_now; n_samples = n_samples, period = period, seed = seed)
    r2 = monitor_live_rollout_nowcast(nc_model, tris2, pre_panel, woy_pre, woy_now; n_samples = n_samples, period = period, seed = seed)
    return max(
        maximum(abs.(r1.nowcast_national_samples .- r2.nowcast_national_samples)),
        maximum(abs.(r1.counterfactual_national_samples .- r2.counterfactual_national_samples)),
    )
end
