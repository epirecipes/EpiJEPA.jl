"""`RecipesBase.jl` plotting recipes for [`TrajectoryForecast`](@ref) fan plots (exact `Sellke.jl` idiom)."""

@recipe function f(fc::TrajectoryForecast; location = 1, truth = nothing)
    hs = fc.horizons
    samp = @view fc.samples[:, :, location]
    q025 = Float64[quantile(@view(samp[:, j]), 0.025) for j in eachindex(hs)]
    q25  = Float64[quantile(@view(samp[:, j]), 0.25)  for j in eachindex(hs)]
    q50  = Float64[quantile(@view(samp[:, j]), 0.50)  for j in eachindex(hs)]
    q75  = Float64[quantile(@view(samp[:, j]), 0.75)  for j in eachindex(hs)]
    q975 = Float64[quantile(@view(samp[:, j]), 0.975) for j in eachindex(hs)]

    xlabel --> "Horizon (weeks relative to reference)"
    ylabel --> "Weekly Count"
    title  --> "EpiJEPA Forecast — $(fc.locations[location])"
    legend --> :topleft

    # 95% interval ribbon
    @series begin
        seriestype := :path
        ribbon := (q50 .- q025, q975 .- q50)
        fillalpha := 0.20
        linealpha := 0.0
        seriescolor := :steelblue
        label := "95% PI"
        hs, q50
    end

    # 50% interval ribbon + median line
    @series begin
        seriestype := :path
        ribbon := (q50 .- q25, q75 .- q50)
        fillalpha := 0.42
        linewidth := 2.2
        seriescolor := :steelblue
        label := "Median & 50% PI"
        hs, q50
    end

    # Truncated observed nowcast counts
    @series begin
        seriestype := :scatter
        seriescolor := :crimson
        markersize := 4.5
        label := "Observed (as-of)"
        hs[1:5], Float64.(fc.observed_now[:, location])
    end

    # Optional ground truth overlay
    if !isnothing(truth)
        @series begin
            seriestype := :path
            linewidth := 2.0
            linestyle := :solid
            seriescolor := :black
            label := "Ground Truth"
            hs, Float64.(truth)
        end
    end
end

@recipe function f(cfc::CounterfactualForecast; location = 1, plans = nothing, show_ribbon = true)
    hs = cfc.horizons
    plan_idxs = isnothing(plans) ? collect(eachindex(cfc.plan_names)) : Int[findfirst(==(p), cfc.plan_names) for p in plans]
    any(isnothing, plan_idxs) && throw(ArgumentError("One or more requested plans not found in $(cfc.plan_names)"))

    xlabel --> "Horizon (weeks relative to forecast origin)"
    ylabel --> "Weekly Count"
    title  --> "ActionEpiJEPA Counterfactuals — $(cfc.locations[location])"
    legend --> :topleft

    palette_cols = [:black, :steelblue, :forestgreen, :darkorange, :crimson, :purple]
    for (ci, j) in enumerate(plan_idxs)
        s_mat = @view cfc.samples[:, :, j, location]
        q05 = Float64[quantile(view(s_mat, :, h), 0.05) for h in eachindex(hs)]
        q50 = Float64[quantile(view(s_mat, :, h), 0.50) for h in eachindex(hs)]
        q95 = Float64[quantile(view(s_mat, :, h), 0.95) for h in eachindex(hs)]
        col = palette_cols[mod1(ci, length(palette_cols))]
        @series begin
            seriestype := :path
            linewidth := 2.2
            seriescolor := col
            label := String(cfc.plan_names[j])
            if show_ribbon
                ribbon := (q50 .- q05, q95 .- q50)
                fillalpha := 0.14
            end
            hs, q50
        end
    end
end

@recipe function f(fc::LongHorizonForecast; location = 1, truth = nothing, show_climatology = true)
    hs = fc.horizons
    samp = @view fc.samples[:, :, location]
    q025 = Float64[quantile(view(samp, :, j), 0.025) for j in eachindex(hs)]
    q25  = Float64[quantile(view(samp, :, j), 0.25)  for j in eachindex(hs)]
    q50  = Float64[quantile(view(samp, :, j), 0.50)  for j in eachindex(hs)]
    q75  = Float64[quantile(view(samp, :, j), 0.75)  for j in eachindex(hs)]
    q975 = Float64[quantile(view(samp, :, j), 0.975) for j in eachindex(hs)]

    t_hist = collect((-length(hs) + 1):0)

    xlabel --> "Weeks Relative to Forecast Origin"
    ylabel --> "Weekly Count"
    title  --> "Long-Horizon Seasonal JEPA — $(fc.locations[location])"
    legend --> :topleft

    # Trailing 26-week observed history
    @series begin
        seriestype := :path
        linewidth := 1.8
        seriescolor := :gray35
        label := "Observed History (26w)"
        t_hist, Float64.(fc.history_26w[:, location])
    end

    # 95% interval ribbon
    @series begin
        seriestype := :path
        ribbon := (q50 .- q025, q975 .- q50)
        fillalpha := 0.18
        linealpha := 0.0
        seriescolor := :steelblue
        label := "95% PI"
        hs, q50
    end

    # 50% interval ribbon + median line
    @series begin
        seriestype := :path
        ribbon := (q50 .- q25, q75 .- q50)
        fillalpha := 0.38
        linewidth := 2.3
        seriescolor := :steelblue
        label := "Median & 50% PI"
        hs, q50
    end

    if show_climatology
        @series begin
            seriestype := :path
            linewidth := 1.7
            linestyle := :dashdot
            seriescolor := :forestgreen
            label := "Level-Anchored Climatology"
            hs, Float64.(fc.base_clim[:, location])
        end
    end

    if !isnothing(truth)
        @series begin
            seriestype := :path
            linewidth := 2.2
            linestyle := :solid
            seriescolor := :black
            label := "Realized Future (26w)"
            hs, Float64.(truth)
        end
    end
end
