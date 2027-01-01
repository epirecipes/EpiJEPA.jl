# EpiJEPA.jl

**Joint-Embedding Predictive Architectures (JEPA) for Zero-Shot Multi-Pathogen Epidemic Nowcasting, Forecasting, and Latent Dynamics in Julia (`Lux.jl`).**

`EpiJEPA.jl` is a pure-Julia implementation of scale-equivariant, delay-adaptive epidemiological world models built on standard SciML and JuliaML libraries (`Lux.jl`, `Optimisers.jl`, `Zygote.jl`, `ComponentArrays.jl`, `Distributions.jl`, `RecipesBase.jl`), following the design and documentation conventions of [`epirecipes/Sellke.jl`](https://github.com/epirecipes/Sellke.jl).

## Key Features

- **100% Synthetic Zero-Shot Pretraining:** Train hierarchical autoregressive JEPA world models purely on coherent 16-node synthetic outbreak trees (`simulate_multipathogen_dataset`) across orders of magnitude (`18..45,000 cases/wk`) and 3 surveillance delay regimes (settled, fast clean delay, slow outage-prone delay)—zero real labels required.
- **Anchor-Centered, Scale-Adaptive Geometry:** Relative log-delta inputs and outputs (`build_universal_features`, `ScaleEquivariantReadout`, numerical cap `expm1(15) ≈ 3.27M cases/wk`) adapt smoothly from sparse single-digit counts to >100,000-case/week national waves.
- **Precision-Weighted Empirical-Bayes Mack Conditioning:** Strictly causal online chain-ladder completion ratios `(f01, f12, f23)` shrunk in log-space (`r = q² / (q² + 0.12)`) damp lag-0 batch-upload spikes while adapting online to unfamiliar reporting delays.
- **Five Pure-Lux.jl Architectures:**
  - `:universal` (`MultiPathogenJEPA`, smooth-archetype generic multi-pathogen backbone),
  - `:moe` (`RegimeMoEJEPA`, 4-expert FiLM regime-routed model with settled-dynamics tokens and optional 50%-dropout textbook pathogen prompting),
  - `NowcastJEPA` & `NowcastReadout` (`simulate_nowcast_dataset`, `fit_nowcast_jepa`, `nowcast`, `nowcast_gated`, `compute_causal_latent_surprise`, `apply_surveillance_pathology`, `evaluate_nowcast`, `audit_nowcast_invariance`, `audit_gated_nowcast_invariance`): compositional `AbstractDynamicsPrior` (built-in archetypes + `CustomDynamicsPrior` plug-in) × `CompositionalReportingPrior` (overdispersion, drift, surge congestion, outage/backlog dumps, daily onset/report DoW) powering a 2D Axial reporting-triangle JEPA with monotonicity-preserving remaining-count nowcasting (`Y_t >= C_obs_t`) and zero-label inference-time latent-surprise anomaly gating (`Gated-FullWindow+U`) across daily and weekly cadences,
  - `ActionEpiJEPA` & `Residual-JEPA-Renewal` (`fit_action_epijepa`, `forecast_counterfactuals`, `evaluate_counterfactuals`): constant-input-free action-conditioned counterfactual world models with single-pass AdaLN-zero (`AdaLNARPredictor`) rollouts, Stein LogDet `ScaleBalancedSACReg`, paired CRN counterfactual simulation (`simulate_action_dataset`), and a 5-disruption operational stress harness (`apply_operational_disruption`),
  - `MultiModalSeasonalJEPA` & `StreamGatedPeakReadout` (`fit_long_horizon_epijepa`, `forecast_long_horizon`, `evaluate_long_horizon`): long-horizon (`104w → 26w`) multi-scale Fourier world models fusing clinical cases, leading wastewater (`1–3w` lead), and genomic variant frequency with stream-aligned modality dropout, zero-initialized volatility-anchored residual calibration over Level-Anchored Seasonal Climatology (`baseline_seasonal_climatology`), and peak height/timing scoring.
- **Proper Scoring & Causal Auditing:** Built-in 23-quantile `WIS`, `LogWIS`, 11-range `MCE`, Multivariate `Energy Score`, Ordinal `Trend RPS`, Presence `Brier`, strictly causal matured-target spread adaptation (`causal_matured_adapt`), and non-tautological causal invariance auditing (`audit_causal_invariance`) over both causal attention masks and delayed vintage panels.
- **Standard Julia Plotting Recipes:** Plot probabilistic 50%/95% trajectory fans directly with `Plots.jl` via `RecipesBase.jl`.

## Installation

```julia
import Pkg
Pkg.add(url = "https://github.com/epirecipes/EpiJEPA.jl")
```

## Quickstart

```julia
using EpiJEPA, Plots

# 1. Generate 100% synthetic multi-pathogen hierarchical outbreak trees (smooth-archetype LOPO default)
sim = simulate_multipathogen_dataset(128; seed = 2026, exclude_childhood = true)

# 2. Fit two-stage Lux.jl Epi-JEPA (Stage 1: Self-Supervised ELBO + SACReg; Stage 2: Calibrated Readout)
cfg = TrainingConfig(architecture = :universal, d_model = 64, pretrain_epochs = 12, head_epochs = 14)
model = fit_epijepa(sim; config = cfg)

# 3. Forecast an unseen weekly surveillance series zero-shot (settled or delayed triangle)
series = [200.0 + 120.0 * sin(2pi * t / 26) for k in 1:4, t in 1:24]
tri = SurveillanceTriangle(series[:, 1:20]; locations = ["National", "North", "South", "East"])
fc = forecast(model, tri; n_samples = 100, seed = 42)

# 4. Score against ground truth & strictly causal baselines
fc_pers = persistence_baseline(tri; n_samples = 100)
truth = series[:, 16:24]'  # horizons h = -5..+3
scores = evaluate_forecasts(fc, truth; eval_horizons = 0:3, baseline = fc_pers)
@show scores.wis scores.rel_wis scores.cov95 scores.energy_score

# 5. Verify causal temporal-encoder prefix invariance (zero future leakage)
@assert audit_causal_invariance(model, series, 21) == 0.0

# 6. Plot probabilistic fan via RecipesBase
plot(fc; location = 1, truth = truth[:, 1])
```

## Documentation & Vignettes

Full documentation (including architecture guides, **Building Your Own JEPA & Custom Simulator**, API reference, and all 8 rendered vignettes) is published at https://epirecip.es/EpiJEPA.jl/dev/.

Executable Quarto vignettes live in `vignettes/` and are bundled into the `Documenter.jl` site (`docs/make.jl`):
1. `01_getting_started.qmd` — Synthetic pretraining, `Lux.jl` architecture, probabilistic fan plots, and proper scoring.
2. `02_reporting_triangles_nowcasting.qmd` — Right-truncated reporting triangles, outage resilience, and causal invariance auditing.
3. `03_tycho_multipathogen_zeroshot.qmd` — Zero-shot multi-pathogen forecasting and unsupervised latent manifolds on Project Tycho US diseases.
4. `04_action_counterfactual_interventions.qmd` — Action-conditioned counterfactual intervention rollouts (`ActionEpiJEPA` & `Residual-JEPA-Renewal`), held-out OOD lever composition, and 5-disruption zero-retraining resilience.
5. `05_long_horizon_multistream_seasonal.qmd` — Long-horizon (`104w → 26w`) multi-stream seasonal forecasting (`MultiModalSeasonalJEPA` + `StreamGatedPeakReadout`), paired biomarker & wastewater-outage ablations, and closing the off-season shock-prior tax.
6. `06_compositional_universal_nowcasting.qmd` — Compositional `AbstractDynamicsPrior × CompositionalReportingPrior` universal nowcasting (`NowcastJEPA`), custom SIR plug-in, daily weekend DoW & weekly lag-0 outage benchmarks, and bit-for-bit lower-right causal invariance auditing.
7. `07_surveillance_pathologies_latent_gating.qmd` — Zero-label inference-time latent-surprise anomaly gating (`nowcast_gated`, `Gated-FullWindow+U`), six-regime outage/freeze stress ladder, weekday calendar stability, and bit-for-bit gated causal invariance auditing.
8. `08_unified_nowcast_forecast_and_interventions.qmd` — Unified nowcast-to-forecast rollouts (`UnifiedForecastModel` + strictly causal matured-only `ProspectiveTTTState`) and reporting-triangle action-conditioned counterfactuals (`TriangleActionModel`, exact `ITE(0) === 0`, testing-isolation paradox, held-out 3-lever OOD bundles, and decision-day outage gating).
