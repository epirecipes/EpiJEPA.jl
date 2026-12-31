# EpiJEPA.jl

**Joint-Embedding Predictive Architectures for Zero-Shot Multi-Pathogen Epidemiology in Julia.**

`EpiJEPA.jl` ports our end-to-end epidemiological JEPA research stack into pure, idiomatic Julia powered by [`Lux.jl`](https://lux.csail.mit.edu/), [`Optimisers.jl`](https://fluxml.ai/Optimisers.jl/), [`Zygote.jl`](https://fluxml.ai/Zygote.jl/), [`Distributions.jl`](https://juliastats.org/Distributions.jl/), and [`RecipesBase.jl`](https://docs.juliaplots.org/latest/RecipesBase/).

## Core Workflow

1. **Construct or load a [`SurveillanceTriangle`](@ref):** Pass either a settled weekly count matrix `(K, T)` or a real-time right-truncated 4-release reporting triangle `(K, 4, 16)`.
2. **Pretrain 100% synthetically via [`simulate_multipathogen_dataset`](@ref) and [`fit_epijepa`](@ref):** Stage 1 trains the autoregressive latent world model (`MultiPathogenJEPA` or `RegimeMoEJEPA`) with variational ELBO, free-bits KL, V-JEPA 2.1 multi-depth consistency, `ScaleBalancedSACReg`, and physical-state probes. Stage 2 freezes the backbone and trains [`ScaleEquivariantReadout`](@ref) directly on 23-quantile WIS, smooth Energy Score, 11-range Soft-PIT coverage regularization, Trend RPS, Presence BCE, and 1-step fixed-kernel renewal-ratio pinball loss.
3. **Forecast zero-shot via [`forecast`](@ref), evaluate counterfactuals via [`forecast_counterfactuals`](@ref), or project 6-month seasonal waves via [`forecast_long_horizon`](@ref):** Emits temporally coherent joint trajectory ensembles `(M, 9, K)`, amortized 1-step renewal-ratio 23-quantiles, CRN-coupled single-pass counterfactual trajectories `(M, 9, J, K)` with [`ActionEpiJEPA`](@ref) / `Residual-JEPA-Renewal` (`fit_action_epijepa`), and multi-stream (`Cases + Wastewater + Variant`) 26-week seasonal forecasts `(M, 26, K)` with [`MultiModalSeasonalJEPA`](@ref) + [`StreamGatedPeakReadout`](@ref) (`fit_long_horizon_epijepa`).
4. **Evaluate & audit:** Score against [`persistence_baseline`](@ref), [`causal_mack_renewal`](@ref), and [`baseline_seasonal_climatology`](@ref) with [`evaluate_forecasts`](@ref) and [`evaluate_long_horizon`](@ref), stress-test counterfactual plans across unseen operational disruptions via [`evaluate_counterfactuals`](@ref), verify causal invariance via [`audit_causal_invariance`](@ref) and [`audit_long_horizon_causality`](@ref), and visualize fans directly with `Plots.plot(fc; location = 1, truth = y)`.

See [Building Your Own JEPA & Custom Simulator](guide_custom_jepa.md) for practical guidance on designing pretraining simulators and custom `Lux.jl` architectures, [Vignettes](vignettes.md) for runnable Quarto tutorials, and the [API Reference](api.md) for complete docstrings.
