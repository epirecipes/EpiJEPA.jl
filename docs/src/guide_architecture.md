# Architecture & Lux.jl Design

`EpiJEPA.jl` follows `Lux.jl`'s explicit-parameter functional paradigm (`AbstractLuxContainerLayer`), storing all tensors in Julia's native **column-major** layout `(features, time, nodes)` for fast, mutation-free automatic differentiation with `Zygote.jl`.

## 1. Universal Anchor-Centered Input Representation (`features.jl`)

Every [`SurveillanceTriangle`](@ref) is mapped by [`build_universal_features`](@ref) into a `22 × 16 × K` `Float32` tensor:
- **Empirical-Bayes Causal Mack Completion:** Estimates strictly causal revision ratios `(f01, f12, f23)` shrunk toward parent/root priors and applies log-space precision shrinkage `r = q² / (q² + 0.12)` to damp noisy lag-0 chain-ladder spikes.
- **Completeness-Adaptive Anchor:** Automatically equals `0.75 * log1p(c[-1]) + 0.25 * log1p(c[-2])` on settled series while blending settled and Mack-completed weeks with an outage safeguard on delayed triangles.
- **Anchor-Centered Relative Deltas:** All count channels (`c0..c3`, Mack completion, parent, and national root) are centered around `log_anchor` (with absolute scale `log_anchor / 10` passed as a separate channel and numerical output reconstruction capped at `expm1(15) ≈ 3.27M cases/wk`), yielding smooth scale-adaptive generalization across several orders of magnitude.

## 2. World-Model Backbones (`layers.jl`, `models.jl`, `action_models.jl`)

- **[`MultiDepthTemporalEncoder`](@ref):** Three causal pre-LayerNorm transformer encoder blocks (`MultiHeadAttentionLux`, exact `erf` GELU, `Dropout(0.1f0)`) fusing shallow (`z_mid`) and deep (`z_deep`) context sequences with V-JEPA 2.1 visible-context consistency.
- **AllPairs Cross-Location Graph Attention:** Two `TransformerBlockLux` layers (`ffn_mult = 3`) aggregate spatial context across all `K` locations in a hierarchy (supporting `K = 1` single-series inputs as well as multi-location hierarchies).
- **[`AutoregressiveHorizonPredictor`](@ref) & [`AdaLNARPredictor`](@ref):** Phase 1 de-truncates closed nowcast weeks (`h = -5..-1`) via two cross-attention decoder blocks; Phase 2 rolls forecast latents forward step-by-step (`h = 0 → +1 → +2 → +3`) via a gated residual dynamics cell. In [`ActionEpiJEPA`](@ref), [`AdaLNARPredictor`](@ref) evaluates all `J` counterfactual intervention plans in a single batched pass using zero-initialized AdaLN-zero action modulation (`scale`, `shift`, `alpha_a` initialized to zero while the baseline dynamics gate `g` remains active) and keeps static scale/level covariates out of the temporal encoder (`static_to_encoder = false`).
- **Variational Regime Latent, Stein LogDet `ScaleBalancedSACReg` & Free-Bits KL:** Samples global/drift latent `u` modulated progressively across horizons with free-bits KL (`min = 0.10`) and spectral Stein LogDet covariance regularization (`(tr(Σ) - logdet(Σ) - D)/D`) alongside auxiliary physical-state probes to preserve regime-adaptive uncertainty without dimensional collapse.
- **Optional 4-Expert FiLM MoE (`RegimeMoEJEPA`):** Computes 4 scale-invariant settled-dynamics tokens ([`compute_settled_dyn_stats`](@ref)) and routes context FiLM parameters and per-expert readout heads with 50% textbook prompt dropout.

## 3. Anchor-Centered Trajectory & Residual Action Readouts (`models.jl`, `action_models.jl`, `losses.jl`)

[`ScaleEquivariantReadout`](@ref) (and [`ScaleEquivariantActionReadout`](@ref) for paired counterfactuals) predicts relative log-deltas `delta_mu ∈ [-5.5, +5.5]` around `log_anchor`—or, in `residual_mode = true` (`Residual-JEPA-Renewal`), learns calibrated log-residual corrections added on top of [`compute_misspecified_renewal_base`](@ref)—combines them with learned per-scale AR(1) correlations and fixed per-scale Student-t nowcast degrees of freedom (stored in Lux state `st.now_df_raw`), and trains directly on:
- Zygote-differentiable **23-quantile pinball loss** (`log1p` + anchor-normalized linear counts),
- **Smooth `M × M` Pairwise Multivariate Energy Score** (with `1e-6` Euclidean stabilizer during training; exact V-statistic Energy Score in [`score_energy`](@ref)),
- **11-Range Soft-PIT Coverage Surrogate Regularizer**,
- **Differentiable Ordinal Trend RPS**, **Nonzero Presence BCE**, and **Amortized 1-Step Fixed-Kernel Renewal-Ratio 23-Quantile Pinball Loss** (or **Paired Counterfactual Effect Contrast Loss** across `J` plans in [`ActionEpiJEPA`](@ref)).

## 4. Long-Horizon (`104w → 26w`) Multi-Stream Seasonal JEPA (`long_horizon.jl`)

- **Multi-Scale Multi-Stream Featurizer ([`build_multiscale_features`](@ref), [`compute_causal_novel_variant`](@ref)):** Compresses `104` weeks of clinical cases plus optional leading wastewater (`1–3w` lead, self-anchored to each node's causal median/std to handle unknown location gain) and genomic variant frequency (`p_var ∈ [0, 1]` + log-odds velocity, extractable from multi-lineage feeds without manual variant labels via [`compute_causal_novel_variant`](@ref)) into `24` structured tokens (`12` coarse 8-week seasonal blocks + `12` fine 1-week tokens).
- **Direct Fourier World Model ([`MultiModalSeasonalJEPA`](@ref) + [`SeasonalFourierPredictor`](@ref)):** Encodes the `24` multi-scale tokens with a 2-layer bidirectional transformer + spatial cross-location attention, then decodes all `26` future weeks in parallel via annual/semi-annual Fourier horizon cross-attention queries—eliminating 26-step autoregressive error accumulation.
- **Zero-Initialized Volatility-Anchored Readout ([`StreamGatedPeakReadout`](@ref)):** Anchors both the predictive mean on strictly causal Level-Anchored 2-Year Seasonal Climatology ([`compute_causal_seasonal_base`](@ref)) and the predictive spread on each location's causal empirical `(sd_1w, sd_yoy)` volatility ramp ([`compute_causal_seasonal_base_and_spread`](@ref)), with zero-initialized residual heads (`2.8 * tanh(m / 2.8)` mean shift, `exp(clamp(s, -0.65, 0.55))` multiplicative spread adjustment), 26-week Peak-Height pinball and soft-argmax Peak-Timing losses, and biomarker-aware `no_bio = (1 - has_ww)(1 - has_var)` L2 shrinkage so leading wastewater guides forecasts freely while zero-shot cases-only deployment avoids off-season shock-prior inflation.
