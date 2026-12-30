# Architecture & Lux.jl Design

`EpiJEPA.jl` follows `Lux.jl`'s explicit-parameter functional paradigm (`AbstractLuxContainerLayer`), storing all tensors in Julia's native **column-major** layout `(features, time, nodes)` for fast, mutation-free automatic differentiation with `Zygote.jl`.

## 1. Universal Scale-Equivariant Input Representation (`features.jl`)

Every [`SurveillanceTriangle`](@ref) is mapped by [`build_universal_features`](@ref) into a `22 × 16 × K` `Float32` tensor:
- **Empirical-Bayes Causal Mack Completion:** Estimates strictly causal revision ratios `(f01, f12, f23)` shrunk toward parent/root priors and applies log-space precision shrinkage `r = q² / (q² + 0.12)` to prevent noisy lag-0 chain-ladder spikes.
- **Completeness-Adaptive Anchor:** Automatically equals `0.75 * log1p(c[-1]) + 0.25 * log1p(c[-2])` on settled series while blending settled and Mack-completed weeks with an outage safeguard on delayed triangles.
- **Anchor-Centered Relative Deltas:** All count channels (`c0..c3`, Mack completion, parent, and national root) are centered around `log_anchor`, eliminating any absolute count ceiling.

## 2. World-Model Backbones (`layers.jl`, `models.jl`, `action_models.jl`)

- **[`MultiDepthTemporalEncoder`](@ref):** Three causal pre-LayerNorm transformer encoder blocks (`MultiHeadAttentionLux`, exact `erf` GELU, `Dropout(0.1f0)`) fusing shallow (`z_mid`) and deep (`z_deep`) context sequences with V-JEPA 2.1 visible-context consistency.
- **AllPairs Cross-Location Graph Attention:** Two transformer layers (`ffn_mult = 3`) aggregate spatial context across all `K` locations in a hierarchy (working identically for `K = 1` single-series outbreaks up to hundreds of locations).
- **[`AutoregressiveHorizonPredictor`](@ref) & [`AdaLNARPredictor`](@ref):** Phase 1 de-truncates closed nowcast weeks (`h = -5..-1`) via two cross-attention decoder blocks; Phase 2 rolls forecast latents forward step-by-step (`h = 0 → +1 → +2 → +3`) via a gated residual dynamics cell. In [`ActionEpiJEPA`](@ref), [`AdaLNARPredictor`](@ref) evaluates all `J` counterfactual intervention plans in a single batched pass using zero-initialized AdaLN-zero (`scale`, `shift`, `gate`) conditioning while keeping static scale/level covariates out of the temporal encoder (`static_to_encoder = false`).
- **Variational Regime Latent, Stein LogDet `ScaleBalancedSACReg` & Free-Bits KL:** Samples global/drift latent `u` modulated progressively across horizons with free-bits KL (`min = 0.10`) and spectral Stein LogDet covariance regularization (`(tr(Σ) - logdet(Σ) - D)/D`) to preserve regime-adaptive uncertainty without dimensional collapse.
- **Optional 4-Expert FiLM MoE (`RegimeMoEJEPA`):** Computes 4 scale-invariant settled-dynamics tokens ([`compute_settled_dyn_stats`](@ref)) and routes context FiLM parameters and per-expert readout heads with 50% textbook prompt dropout.

## 3. Scale-Equivariant Trajectory & Residual Action Readouts (`models.jl`, `action_models.jl`, `losses.jl`)

[`ScaleEquivariantReadout`](@ref) (and [`ScaleEquivariantActionReadout`](@ref) for paired counterfactuals) predicts relative log-deltas `delta_mu ∈ [-5.5, +5.5]` around `log_anchor`—or, in `residual_mode = true` (`Residual-JEPA-Renewal`), learns calibrated log-residual corrections orthogonal to [`compute_misspecified_renewal_base`](@ref)—combines them with learned per-scale AR(1) Student-t (nowcast) / Gaussian (forecast) CRN-coupled residuals, and trains directly on:
- Exact Zygote-differentiable **23-quantile pinball loss** (`log1p` + anchor-normalized linear counts),
- **Exact `M × M` Pairwise Multivariate Energy Score**,
- **11-Range Soft-PIT Calibration Regularizer**,
- **Differentiable Ordinal Trend RPS**, **Nonzero Presence BCE**, and **Amortized Weekly `R_t` 23-Quantile Pinball Loss** (or **Paired Counterfactual Effect Contrast Loss** across `J` plans in [`ActionEpiJEPA`](@ref)).
