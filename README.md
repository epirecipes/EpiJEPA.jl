# EpiJEPA.jl

**Joint-Embedding Predictive Architectures (JEPA) for Zero-Shot Multi-Pathogen Epidemic Nowcasting, Forecasting, and Latent Dynamics in Julia (`Lux.jl`).**

`EpiJEPA.jl` is a pure-Julia implementation of scale-equivariant, delay-adaptive epidemiological world models built on standard SciML and JuliaML libraries (`Lux.jl`, `Optimisers.jl`, `Zygote.jl`, `ComponentArrays.jl`, `Distributions.jl`, `RecipesBase.jl`), following the design and documentation conventions of [`epirecipes/Sellke.jl`](https://github.com/epirecipes/Sellke.jl).

## Key Features

- **100% Synthetic Zero-Shot Pretraining:** Train hierarchical autoregressive JEPA world models purely on coherent 16-node synthetic outbreak trees (`simulate_multipathogen_dataset`) across 5 orders of magnitude (`18..45,000 cases/wk`) and 3 surveillance delay regimes (settled, fast clean delay, slow outage-prone delay)—zero real labels required.
- **Scale Equivariance Without Upper Count Clamps:** Anchor-centered relative log-delta inputs and outputs (`build_universal_features`, `ScaleEquivariantReadout`) generalize seamlessly from sparse 2-case town fade-outs to 148,000-case/week national influenza waves.
- **Precision-Weighted Empirical-Bayes Mack Conditioning:** Strictly causal online chain-ladder completion ratios `(f01, f12, f23)` shrunk in log-space (`r = q² / (q² + 0.12)`) eliminate lag-0 batch-upload blowups while adapting instantaneously to unfamiliar reporting delays.
- **Three Pure-Lux.jl Architectures (Exact Float32 PyTorch Parity):**
  - `:universal` (`MultiPathogenJEPA`, our smooth-archetype LOPO champion across 15 real-world pathogens),
  - `:moe` (`RegimeMoEJEPA`, 4-expert FiLM regime-routed model with settled-dynamics tokens and optional 50%-dropout textbook pathogen prompting),
  - `ActionEpiJEPA` & `Residual-JEPA-Renewal` (`fit_action_epijepa`, `forecast_counterfactuals`, `evaluate_counterfactuals`): constant-input-free action-conditioned counterfactual world models with single-pass AdaLN-zero (`AdaLNARPredictor`) rollouts, Stein LogDet `ScaleBalancedSACReg`, paired CRN counterfactual simulation (`simulate_action_dataset`), and a 5-disruption operational stress harness (`apply_operational_disruption`).
- **Exact Hubverse Proper Scoring & Causal Auditing:** Built-in 23-quantile `WIS`, `LogWIS`, 11-range `MCE`, Multivariate `Energy Score`, Ordinal `Trend RPS`, Presence `Brier`, strictly causal matured-target spread adaptation (`causal_matured_adapt`), and bit-for-bit Future-Data Perturbation Auditing (`audit_causal_invariance`).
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
summary = evaluate_forecasts(fc, truth; eval_horizons = 0:3, baseline = fc_pers)
@show summary.wis summary.rel_wis summary.cov95 summary.energy_score

# 5. Verify bit-for-bit causal invariance (zero future leakage)
@assert audit_causal_invariance(model, series, 21) == 0.0

# 6. Plot probabilistic fan via RecipesBase
plot(fc; location = 1, truth = truth[:, 1])
```

## Documentation & Vignettes

Executable Quarto vignettes live in `vignettes/` and are bundled into the `Documenter.jl` site (`docs/make.jl`):
1. `01_getting_started.qmd` — Synthetic pretraining, `Lux.jl` architecture, probabilistic fan plots, and proper scoring.
2. `02_reporting_triangles_nowcasting.qmd` — Right-truncated reporting triangles, outage resilience, and causal invariance auditing.
3. `03_tycho_multipathogen_zeroshot.qmd` — Zero-shot multi-pathogen forecasting and unsupervised latent manifolds on Project Tycho US diseases.
4. `04_action_counterfactual_interventions.qmd` — Action-conditioned counterfactual intervention rollouts (`ActionEpiJEPA` & `Residual-JEPA-Renewal`), held-out OOD lever composition, and 5-disruption zero-retraining resilience.
