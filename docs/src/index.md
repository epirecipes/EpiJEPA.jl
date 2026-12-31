# EpiJEPA.jl

**Joint-Embedding Predictive Architectures for Zero-Shot Multi-Pathogen Epidemiology in Julia.**

`EpiJEPA.jl` ports our end-to-end epidemiological JEPA research stack into pure, idiomatic Julia powered by [`Lux.jl`](https://lux.csail.mit.edu/), [`Optimisers.jl`](https://fluxml.ai/Optimisers.jl/), [`Zygote.jl`](https://fluxml.ai/Zygote.jl/), [`Distributions.jl`](https://juliastats.org/Distributions.jl/), and [`RecipesBase.jl`](https://docs.juliaplots.org/latest/RecipesBase/).

## Core Workflow

1. **Construct or load a [`SurveillanceTriangle`](@ref):** Pass either a settled weekly count matrix `(K, T)` or a real-time right-truncated 4-release reporting triangle `(K, 4, 16)`.
2. **Pretrain 100% synthetically via [`simulate_multipathogen_dataset`](@ref) and [`fit_epijepa`](@ref):** Stage 1 trains the autoregressive latent world model (`MultiPathogenJEPA` or `RegimeMoEJEPA`) with variational ELBO, free-bits KL, V-JEPA 2.1 multi-depth consistency, `ScaleBalancedSACReg`, and physical-state probes. Stage 2 freezes the backbone and trains [`ScaleEquivariantReadout`](@ref) directly on 23-quantile WIS, smooth Energy Score, 11-range Soft-PIT coverage regularization, Trend RPS, Presence BCE, and 1-step fixed-kernel renewal-ratio pinball loss.
3. **Forecast zero-shot via [`forecast`](@ref) or evaluate simulator-conditional counterfactuals via [`forecast_counterfactuals`](@ref):** Emits temporally coherent joint trajectory ensembles `(M, 9, K)`, amortized 1-step renewal-ratio 23-quantiles, and—with [`ActionEpiJEPA`](@ref) / `Residual-JEPA-Renewal` (`fit_action_epijepa`)—CRN-coupled single-pass counterfactual trajectories `(M, 9, J, K)` across `J` intervention plans simultaneously.
4. **Evaluate & audit:** Score against [`persistence_baseline`](@ref) and [`causal_mack_renewal`](@ref) with [`evaluate_forecasts`](@ref), stress-test counterfactual intervention plans across unseen operational disruptions via [`evaluate_counterfactuals`](@ref), verify causal temporal-mask and delayed-vintage invariance via [`audit_causal_invariance`](@ref), and visualize fans directly with `Plots.plot(fc; location = 1, truth = y)`.

See [Vignettes](vignettes.md) for runnable Quarto tutorials and the [API Reference](api.md) for complete docstrings.
