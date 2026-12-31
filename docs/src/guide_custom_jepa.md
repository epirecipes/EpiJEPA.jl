# Building Your Own JEPA & Custom Simulator

In a zero-shot, synthetically pretrained Joint-Embedding Predictive Architecture (JEPA), **your simulator *is* your Bayesian prior** over transmission dynamics, observation processes, and cross-stream biomarker couplings. Network architecture determines *what invariances and representations can be learned*; the simulator determines *what physical regimes and failure modes the world model expects*.

This guide explains how `EpiJEPA.jl`'s three model families are structured, how to plug your own simulator directly into the existing training pipelines, and how to assemble a custom `Lux.jl` JEPA from exported building blocks while avoiding the most common sim-to-real failure modes.

---

## 1. Unified Two-Stage Blueprint

All model families in `EpiJEPA.jl` share the same separation of concerns:

| Component | Short-Horizon (`16w → 9w`) | Counterfactuals (`16w → 9w × J`) | Long-Horizon Multi-Stream (`104w → 26w`) |
|---|---|---|---|
| **Causal Featurizer** | [`build_universal_features`](@ref) (`22 × 16 × K`) | Same + static covariates withheld from encoder | [`build_multiscale_features`](@ref) (`22 × 24 × K`) + [`compute_causal_novel_variant`](@ref) |
| **Stage 1 Backbone** | [`MultiPathogenJEPA`](@ref) / [`RegimeMoEJEPA`](@ref) | [`ActionEpiJEPA`](@ref) + [`AdaLNARPredictor`](@ref) | [`MultiModalSeasonalJEPA`](@ref) + [`SeasonalFourierPredictor`](@ref) |
| **Stage 1 Objective** | Latent Smooth-L1 + free-bits KL + [`scale_balanced_sacreg`](@ref) + multi-depth & physical probes | Same + paired counterfactual latent contrast | Same + [`scale_balanced_sacreg`](@ref) on target & fine tokens |
| **Stage 2 Frozen Readout** | [`ScaleEquivariantReadout`](@ref) (`QL_23`, Energy Score, Soft-PIT, Trend RPS, Presence BCE, `wk R_t`) | [`ScaleEquivariantActionReadout`](@ref) (optional zero-init residual over [`compute_misspecified_renewal_base`](@ref)) | [`StreamGatedPeakReadout`](@ref) (zero-init residual over [`compute_causal_seasonal_base_and_spread`](@ref) + Peak Height/Timing + `no_bio` shrinkage) |

- **Stage 1** trains a non-collapsed, scale-invariant dynamical world model purely in latent space.
- **Stage 2** freezes the world model and calibrates a compact probabilistic trajectory readout directly on differentiable proper scoring rules.

---

## 2. Five Design Principles for Pretraining Simulators

### A. Put Invariances in the Featurizer, Not in the Simulator
- **Center counts around a causal level anchor (`log_anchor`):** Express count features and predicted shifts as relative `log1p` deltas around trailing settled/completed levels so a single frozen model spans orders of magnitude without brute-force scale enumeration.
- **Self-normalize auxiliary biomarkers:** Wastewater viral loads, mobility indices, and syndromic counts carry unknown location-specific gain and units. Normalize each node's auxiliary stream causally against *its own* historical median and spread (as in [`build_multiscale_features`](@ref)), and pass explicit availability masks (`0/1`) so missing sensors are never conflated with zero incidence.
- **Withhold static shortcuts from dynamical encoders:** For counterfactual or cross-setting generalization, pass static level/tier indicators only to the Stage 2 readout (`static_to_encoder = false` in [`ActionEpiJEPA`](@ref)) so the temporal encoder must learn dynamics rather than static scale proxies.

### B. Use Smooth Generic Primitives Instead of Narrow Disease Clones
- **Prefer broad, smooth dynamical archetypes:** A compact mixture of smooth renewal/SIRS mechanisms (plateaus and waves, annual + semi-annual seasonal forcing, biennial depletion, secular drift, and post-epidemic amplitude decay) transfers far more reliably across unseen diseases than narrow, chaotic disease-specific simulators (which inflate tails and misroute calm regimes).
- **Model the observation process as carefully as transmission:** Real surveillance errors are frequently dominated by reporting delays, right-truncation, batch uploads, holiday gaps, and voluntary reporting dips rather than i.i.d. Negative Binomial noise. Include multiple delay/completeness regimes during training and hold out novel operational disruptions ([`apply_operational_disruption`](@ref)) strictly for OOD testing.
- **Use Common Random Numbers (CRN) for counterfactual training:** Share exact inverse-CDF Negative Binomial innovations across all `J` intervention branches on each synthetic tree so counterfactual targets isolate policy effects rather than Monte Carlo branch noise. Be explicit about whether training treatments are randomized or reactively confounded.

### C. Avoid the Two Multi-Stream Prior Traps
1. **The Shock-Prior Tax (Unaligned Modality Dropout):** If your simulator contains frequent off-season shock waves and drops the leading shock indicator randomly during training, a model deployed without that stream (`cases_only`) learns to hedge against unseen shocks by inflating its upper prediction intervals. Use **stream-aligned dropout** (keep shock indicators observable during shock regimes) together with **biomarker-aware shrinkage** (`biomarker_aware_shrink = true` in [`LongHorizonConfig`](@ref)).
2. **The Binary Biomarker-to-Shock Shortcut:** Never make a leading stream 1-to-1 predictive of a megawave. On real endemic pathogens, genomic sublineages replace one another continuously without virgin-soil surges. Include **neutral/mild-drift turnover episodes** (~55–65% of monitored trees, as in `simulate_long_horizon_dataset(; cross_modal_prior = true)`) so the world model learns **cross-modal corroboration** (e.g., variant sweep *corroborated* by rising wastewater) rather than a brittle single-stream trigger.

### D. Anchor Stage 2 as a Zero-Initialized Residual Over a Causal Baseline
Whenever a fast, strictly causal baseline exists (Mack chain-ladder, damped renewal, or Level-Anchored 2-Year Seasonal Climatology), structure the Stage 2 readout as a **zero-initialized bounded residual** on top of that baseline (and anchor spread on each location's empirical volatility). Under severe domain shift, a zero-initialized residual readout degrades gracefully toward the causal baseline instead of diverging.

---

## 3. Plugging a Custom Simulator Into `EpiJEPA.jl`

The fastest way to train a domain-specific JEPA is to reuse `EpiJEPA.jl`'s existing featurizers, backbones, and trainers while replacing only the data generator. For example, to pretrain a custom `104w → 26w` multi-stream model on your own compartmental or agent-based simulator, construct a [`LongHorizonDataset`](@ref) and pass it straight to [`fit_long_horizon_epijepa`](@ref):

```julia
using EpiJEPA

function simulate_my_custom_long_dataset(n_trees::Int; K::Int = 8)
    x_tok     = zeros(Float32, N_MS_FEATS, N_MS_TOKENS, K, n_trees)
    log_anc   = zeros(Float32, K, n_trees)
    fut_woy   = zeros(Float32, H_LONG, n_trees)
    y_fut     = zeros(Float32, H_LONG, K, n_trees)
    y_tfeats  = zeros(Float32, 4, H_LONG, K, n_trees)
    cases_ctx = zeros(Float32, K, CTX_LONG, n_trees)
    regimes   = ones(Int, n_trees)
    has_var   = zeros(Int, n_trees)

    for ti in 1:n_trees
        # Replace with your own simulator emitting (K, 104) context & (K, 26) future counts,
        # plus optional (K, 104) wastewater and (K, 104) causal variant series:
        c_ctx, c_fut, ww_ctx, var_ctx, woy_ctx = my_mechanistic_sim(ti, K)

        xt, la, fw = build_multiscale_features(
            c_ctx;
            week_of_year = woy_ctx,
            wastewater   = ww_ctx,   # or `nothing` under modality dropout
            variant      = var_ctx,  # or `nothing` under modality dropout
            root_idx     = 1,
        )
        x_tok[:, :, :, ti]    .= xt
        log_anc[:, ti]        .= la
        fut_woy[:, ti]        .= fw
        cases_ctx[:, :, ti]   .= Float32.(c_ctx)
        y_fut[:, :, ti]       .= Float32.(c_fut')  # (26, K)

        # Observation-only 4-channel target features: [delta_log, diff_log, is_pos, sin_woy]
        for k in 1:K
            prev_l = log1p(max(Float64(c_ctx[k, end]), 0.0))
            for h in 1:H_LONG
                yf = Float64(c_fut[k, h])
                ly = log1p(max(yf, 0.0))
                y_tfeats[1, h, k, ti] = Float32(clamp(ly - Float64(la[k]), -6.0, 6.0))
                y_tfeats[2, h, k, ti] = Float32(clamp(ly - prev_l, -3.0, 3.0))
                y_tfeats[3, h, k, ti] = yf > 0.5 ? 1.0f0 : 0.0f0
                y_tfeats[4, h, k, ti] = fw[1] >= 0.0f0 ? Float32(sin(2pi * Float64(fw[h]) / 52.1775)) : 0.0f0
                prev_l = ly
            end
        end
    end

    return LongHorizonDataset(
        x_tok, log_anc, fut_woy, y_fut, y_tfeats, cases_ctx,
        regimes, has_var, Dict{Symbol,Array{Float32,4}}(),
    )
end

# Train with stream-gated zero-initialized residual readout + biomarker-aware shrinkage
ds_custom = simulate_my_custom_long_dataset(256)
cfg = LongHorizonConfig(
    mode = :stream_gated_jepa,
    biomarker_aware_shrink = true,
    pretrain_epochs = 14,
    head_epochs = 16,
)
model = fit_long_horizon_epijepa(ds_custom, cfg)
```

For short-horizon reporting-triangle nowcasting/forecasting, construct a [`SyntheticDataset`](@ref) using [`build_universal_features`](@ref) and call [`fit_epijepa`](@ref); for paired counterfactual interventions, construct an [`ActionSyntheticDataset`](@ref) and call [`fit_action_epijepa`](@ref).

---

## 4. Composing a Custom `Lux.jl` Architecture

When your domain requires a different feature width, context window, or forecast horizon, assemble a custom `LuxCore.AbstractLuxContainerLayer` directly from `EpiJEPA.jl`'s exported Zygote-safe primitives:

- **Encoders:** [`MultiDepthTemporalEncoder`](@ref) (causal multi-depth transformer), [`TransformerBlockLux`](@ref) (bidirectional or causal pre-LN transformer block for temporal or cross-location graph attention), and [`CompleteWeekTargetEncoder`](@ref) (isolated pointwise target encoder).
- **Predictors:** [`CrossAttentionBlockLux`](@ref), [`AutoregressiveHorizonPredictor`](@ref), [`AdaLNARPredictor`](@ref), and [`SeasonalFourierPredictor`](@ref).
- **Anti-Collapse & Proper Losses:** [`scale_balanced_sacreg`](@ref) (Stein LogDet per-scale spectral regularization), [`backbone_elbo_loss`](@ref), [`readout_proper_loss`](@ref), [`action_elbo_loss`](@ref), [`counterfactual_proper_loss`](@ref), [`long_horizon_elbo_loss`](@ref), and [`long_horizon_proper_loss`](@ref).

Keep all tensors in Julia's column-major `(features, time, nodes)` layout, run `LuxCore.testmode(st)` when freezing the backbone between Stage 1 and Stage 2, and keep fixed hyperparameters (such as Student-t degrees of freedom) in Lux state `st` rather than trainable parameters `ps`.

---

## 5. Four-Check Validation Checklist Before Deployment

Before trusting any custom JEPA or pretraining simulator on real surveillance data, verify four checks:

1. **Non-Tautological Causal Audit:** Perturb all post-origin weeks (`+99,999`) across *every* input stream and assert `0.0` forecast difference using [`audit_causal_invariance`](@ref) or [`audit_long_horizon_causality`](@ref).
2. **Matched Representation & End-to-End Controls:** Compare your JEPA against:
   - a matched **end-to-end direct forecaster** (e.g., `LongHorizonConfig(mode = :direct_stream_gated)`, 0 JEPA / 0 SACReg),
   - a **frozen untrained encoder + trained Stage 2 readout** (e.g., `ActionConfig(mode = :untrained_enc)`), and
   - strictly causal classical baselines ([`persistence_baseline`](@ref), [`causal_mack_renewal`](@ref), [`baseline_seasonal_climatology`](@ref)).
3. **Held-Out OOD Stress Suite:** Hold out at least one pathogen archetype, unseen intervention combination (`:combined`), or unseen surveillance disruption ([`apply_operational_disruption`](@ref), `:ww_outage`) completely from the training simulator.
4. **Conservative Real-Data Adaptation:** When small real-world histories arrive, keep the Stage 1 backbone frozen and prefer strictly causal **spread-only online calibration** (`causal_matured_adapt(...; adapt_bias = false)`) or Stage 2 readout recalibration over end-to-end backbone fine-tuning.
