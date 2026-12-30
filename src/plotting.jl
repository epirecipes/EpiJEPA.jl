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
