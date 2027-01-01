module EpiJEPA

using CSV
using ChainRulesCore
using ComponentArrays
using DataFrames
using Distributions
using JLD2
using LinearAlgebra
using Lux
using LuxCore
using NNlib
using Optimisers
using Random
using RecipesBase
using SpecialFunctions
using Statistics
using Zygote

include("types.jl")
include("features.jl")
include("simulator.jl")
include("scoring.jl")
include("layers.jl")
include("models.jl")
include("losses.jl")
include("training.jl")
include("inference.jl")
include("io.jl")
include("plotting.jl")
include("action_sim.jl")
include("action_models.jl")
include("long_horizon.jl")
include("nowcast.jl")
include("unified_triangle.jl")
include("coupled3d.jl")
include("multifactor_hierarchy.jl")
include("wastewater_fusion.jl")
include("spatial_counterfactuals.jl")

export CTX_LEN, HORIZONS, N_HORIZONS, N_UNI_FEATS, N_DYN_STATS, N_PROMPT_DIM, N_EXPERTS,
       TREE_K, TREE_LEVELS, TREE_PARENTS, QL_23, REGIME_NAMES,
       ACT_DIM, DYN_CH_IDXS, STATIC_DIM, ACTION_PLANS_TRAIN, ACTION_PLANS_TEST, DISRUPTION_NAMES,
       CTX_LONG, H_LONG, N_COARSE, N_FINE, N_MS_TOKENS, K_LONG, N_MS_FEATS,
       LONG_HORIZONS, LONG_REGIME_NAMES, MODALITY_VIEWS,
       SurveillanceTriangle, UniversalFeatures, SyntheticDataset, TrainingConfig,
       JEPAModel, TrajectoryForecast, ProperScoreSummary,
       ActionSyntheticDataset, ActionConfig, ActionJEPAModel, CounterfactualForecast, CounterfactualScoreSummary,
       LongHorizonDataset, LongHorizonConfig, LongHorizonJEPAModel, LongHorizonForecast, LongHorizonScoreSummary,
       compute_causal_mack_and_anchor, compute_settled_dyn_stats, make_prompt_matrix,
       build_universal_features,
       simulate_multipathogen_dataset,
       score_wis_23, score_energy, score_trend_rps, score_presence_brier,
       compute_mce11, evaluate_forecasts,
       MultiHeadAttentionLux, TransformerBlockLux, CrossAttentionBlockLux,
       MultiDepthTemporalEncoder, CompleteWeekTargetEncoder, AutoregressiveHorizonPredictor,
       MultiPathogenJEPA, RegimeMoEJEPA, ScaleEquivariantReadout,
       encode_context, encode_and_prior, modulate_latents, modulate_latents_paths, forward_readout,
       scale_balanced_sacreg, backbone_elbo_loss, readout_proper_loss,
       fit_epijepa, save_model, load_model,
       forecast, pool_forecasts, causal_matured_adapt, audit_causal_invariance,
       persistence_baseline, causal_mack_renewal,
       load_wide_csv, simulate_delayed_panel, make_delayed_triangle,
       apply_operational_disruption, simulate_action_dataset,
       AdaLNARPredictor, ActionEpiJEPA, ScaleEquivariantActionReadout,
       compute_misspecified_renewal_base, forward_action_readout,
       action_elbo_loss, counterfactual_proper_loss,
       fit_action_epijepa, forecast_counterfactuals, evaluate_counterfactuals,
       build_multiscale_features, compute_causal_seasonal_base, compute_causal_seasonal_base_and_spread,
       compute_causal_novel_variant, simulate_long_horizon_dataset,
       SeasonalFourierPredictor, MultiModalSeasonalJEPA, StreamGatedPeakReadout,
       forward_long_readout, long_horizon_elbo_loss, long_horizon_proper_loss,
       fit_long_horizon_epijepa, forecast_long_horizon, baseline_seasonal_climatology,
       evaluate_long_horizon, audit_long_horizon_causality,
       T_CTX_NC, D_MAX_NC, T_NOW_WIN, N_CELL_FEATS, N_ROW_FEATS,
       AbstractDynamicsPrior, WavePlateauPrior, SeasonalSIRSPrior, StochasticTSIRPrior,
       EndemicBurstPrior, RegimeShiftPrior, CustomDynamicsPrior, default_dynamics_priors,
       AbstractReportingPrior, CompositionalReportingPrior,
       ReportingTriangle2D, NowcastDataset, NowcastConfig, NowcastJEPAModel,
       NowcastForecast, NowcastScoreSummary,
       sample_incidence, apply_reporting_prior, compute_causal_triangle_mack,
       build_nowcast_features, simulate_nowcast_dataset,
       AxialTriangleBlockLux, NowcastJEPA, NowcastReadout,
       encode_nowcast_context, encode_nowcast_and_prior,
       modulate_nowcast_window, modulate_nowcast_paths, forward_nowcast_readout,
       nowcast_elbo_loss, nowcast_proper_loss,
       fit_nowcast_jepa, nowcast, audit_nowcast_invariance,
       LatentSurpriseGateConfig, LatentSurpriseDiagnostic,
       apply_surveillance_pathology, compute_causal_latent_surprise,
       nowcast_gated, audit_gated_nowcast_invariance,
       H_UNI_FC, TRI_ACT_DIM,
       UnifiedForecastHeadLux, UnifiedForecastModel, UnifiedTrajectoryForecast,
       ProspectiveTTTState, prospective_ttt_params, update_prospective_ttt!,
       simulate_unified_nowcast_forecast_dataset, fit_unified_forecast,
       nowcast_and_forecast, audit_unified_invariance,
       TriangleActionHeadLux, TriangleActionModel, TriangleCounterfactualForecast,
       simulate_triangle_action_dataset, fit_triangle_action,
       forecast_triangle_counterfactual,
       D_PEER_COUPLED, Q_GRID_COUPLED,
       CrossUnitCouplerLux, CoupledPanelDataset, Coupled3DModel,
       CoupledNowcastForecast, CoupledScoreSummary, CoupledACIState,
       recouple_schaake_shuffle, extract_coupled_panel_features,
       forward_cross_unit_coupler, simulate_coupled_panel_dataset,
       fit_coupled_nowcast_jepa, nowcast_coupled,
       consume_matured_coupled_aci!, record_coupled_aci!,
       nowcast_mixed_frequency,
       audit_coupled_invariance, audit_clean_marginal_invariance,
       evaluate_coupled_nowcast,
       CrossedHierarchyForecast, CrossedHierarchyScoreSummary, MultiLevelACIState,
       project_capped_simplex, spd_unit_cholesky,
       recouple_crossed_3factor_schaake, audit_crossed_marginal_invariance,
       weighted_median, median_polish_2way,
       nowcast_crossed_hierarchy, audit_crossed_hierarchy_invariance,
       evaluate_crossed_hierarchy,
       record_multilevel_aci!, consume_matured_multilevel_aci!,
       RatioAnchoredWWCalibrator, WWTriangleNowcast, WWTriangleForecast,
       update_ww_calibrator!, predict_ww_level, predict_ww_growth_delta,
       fuse_ww_and_clinical_nowcast, nowcast_with_wastewater,
       forecast_with_wastewater, audit_ww_triangle_invariance,
       SpatialCounterfactualForecast, SpatialCounterfactualAudit, LiveRolloutAuditResult,
       fit_causal_spatial_cholesky, recouple_spatial_trajectories,
       audit_spatial_marginal_bijection, forecast_spatial_counterfactual,
       evaluate_spatial_counterfactual, audit_spatial_counterfactual_invariance,
       monitor_live_rollout_nowcast, audit_live_rollout_invariance,
       baseline_mack_nowcast, baseline_empirical_dow_nowcast, evaluate_nowcast

end # module EpiJEPA
