# Vignettes

The vignettes are executable Quarto documents (Julia engine) in the `vignettes/` directory of the repository. They are rendered by the Documentation workflow and bundled into this site; the links below open the rendered HTML pages. To render them locally:

```sh
cd vignettes
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
quarto render
```

| # | Vignette | Core Capabilities Covered |
|--:|---|---|
| 1 | [Getting Started with EpiJEPA.jl](vignettes/01_getting_started.html) | `simulate_multipathogen_dataset`, `TrainingConfig`, `fit_epijepa`, `forecast`, `evaluate_forecasts`, `RecipesBase` fan plots, JLD2 serialization |
| 2 | [Reporting Triangles, Nowcasting & Causal Auditing](vignettes/02_reporting_triangles_nowcasting.html) | `SurveillanceTriangle`, `simulate_delayed_panel`, `make_delayed_triangle`, `compute_causal_mack_and_anchor`, reporting-outage stress test, `audit_causal_invariance` |
| 3 | [Zero-Shot Multi-Pathogen Forecasting on Project Tycho](vignettes/03_tycho_multipathogen_zeroshot.html) | `load_wide_csv`, zero-shot multi-disease evaluation across Project Tycho US datasets, `persistence_baseline`, `causal_mack_renewal`, `pool_forecasts`, frozen-latent PCA manifold |
| 4 | [Action-Conditioned Counterfactuals & Operational Stress Resilience](vignettes/04_action_counterfactual_interventions.html) | `simulate_action_dataset`, `ActionEpiJEPA`, `Residual-JEPA-Renewal`, `AdaLNARPredictor`, `fit_action_epijepa`, `forecast_counterfactuals`, `evaluate_counterfactuals`, 5 unseen operational surveillance disruptions |
| 5 | [Long-Horizon (104w → 26w) Multi-Stream Seasonal JEPA](vignettes/05_long_horizon_multistream_seasonal.html) | `simulate_long_horizon_dataset`, `build_multiscale_features`, `compute_causal_novel_variant`, `MultiModalSeasonalJEPA`, `SeasonalFourierPredictor`, `StreamGatedPeakReadout`, `fit_long_horizon_epijepa`, `forecast_long_horizon`, `baseline_seasonal_climatology`, `evaluate_long_horizon`, `audit_long_horizon_causality` |
| 6 | [Compositional Universal Nowcasting (`NowcastJEPA`)](vignettes/06_compositional_universal_nowcasting.html) | `AbstractDynamicsPrior`, `CustomDynamicsPrior`, `CompositionalReportingPrior`, `ReportingTriangle2D`, `simulate_nowcast_dataset`, `NowcastJEPA`, `NowcastReadout`, `fit_nowcast_jepa`, `nowcast`, `baseline_mack_nowcast`, `baseline_empirical_dow_nowcast`, `audit_nowcast_invariance` |
| 7 | [Surveillance Pathologies & Latent-Surprise Anomaly Gating](vignettes/07_surveillance_pathologies_latent_gating.html) | `LatentSurpriseGateConfig`, `LatentSurpriseDiagnostic`, `apply_surveillance_pathology`, `compute_causal_latent_surprise`, `nowcast_gated` (`FullWindow+U`), `audit_gated_nowcast_invariance` |
| 8 | [Unified Nowcast-to-Forecast & Reporting-Triangle Interventions](vignettes/08_unified_nowcast_forecast_and_interventions.html) | `UnifiedForecastModel`, `fit_unified_forecast`, `nowcast_and_forecast`, `ProspectiveTTTState`, `audit_unified_invariance`, `TriangleActionModel`, `fit_triangle_action`, `forecast_triangle_counterfactual` |
| 9 | [Coupled 3D Spatial, Multi-Pathogen & Mixed-Frequency Nowcasting](vignettes/09_coupled_spatial_multipathogen_nowcasting.html) | `CrossUnitCouplerLux`, `simulate_coupled_panel_dataset`, `fit_coupled_nowcast_jepa`, `nowcast_coupled`, `recouple_schaake_shuffle`, `CoupledACIState`, `nowcast_mixed_frequency`, `audit_coupled_invariance`, `audit_clean_marginal_invariance` |
| 10 | [Multi-Factor Kronecker Copulas & Crossed Hierarchical Nowcasting](vignettes/10_multifactor_crossed_hierarchical_nowcasting.html) | `recouple_crossed_3factor_schaake`, `spd_unit_cholesky`, `project_capped_simplex`, `MultiLevelACIState`, `median_polish_2way`, `nowcast_crossed_hierarchy`, `audit_crossed_hierarchy_invariance`, `audit_crossed_marginal_invariance`, `evaluate_crossed_hierarchy` |
| 11 | [Multi-Modal Wastewater + Clinical Reporting-Triangle Fusion](vignettes/11_wastewater_clinical_triangle_fusion.html) | `RatioAnchoredWWCalibrator`, `update_ww_calibrator!`, `predict_ww_level`, `predict_ww_growth_delta`, `nowcast_with_wastewater`, `forecast_with_wastewater`, `audit_ww_triangle_invariance`, ascertainment-collapse detection & counterfactual reconstruction |
| 12 | [Multi-Region Spatial Counterfactual Auditing & Live Rollout Monitoring](vignettes/12_spatial_counterfactual_vaccine_auditing.html) | `fit_causal_spatial_cholesky`, `recouple_spatial_trajectories`, `audit_spatial_marginal_bijection`, `forecast_spatial_counterfactual`, `evaluate_spatial_counterfactual`, `audit_spatial_counterfactual_invariance`, `monitor_live_rollout_nowcast`, `audit_live_rollout_invariance` |
