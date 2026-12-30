module EpiJEPA

using CSV
using ChainRulesCore
using ComponentArrays
using DataFrames
using Dates
using Distributions
using JLD2
using JSON3
using LinearAlgebra
using Lux
using LuxCore
using NNlib
using Optimisers
using Random
using RecipesBase
using SpecialFunctions
using Statistics
using StatsBase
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

export CTX_LEN, HORIZONS, N_HORIZONS, N_UNI_FEATS, N_DYN_STATS, N_PROMPT_DIM, N_EXPERTS,
       TREE_K, TREE_LEVELS, TREE_PARENTS, QL_23, REGIME_NAMES,
       ACT_DIM, DYN_CH_IDXS, STATIC_DIM, ACTION_PLANS_TRAIN, ACTION_PLANS_TEST, DISRUPTION_NAMES,
       SurveillanceTriangle, UniversalFeatures, SyntheticDataset, TrainingConfig,
       JEPAModel, TrajectoryForecast, ProperScoreSummary,
       ActionSyntheticDataset, ActionConfig, ActionJEPAModel, CounterfactualForecast, CounterfactualScoreSummary,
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
       fit_action_epijepa, forecast_counterfactuals, evaluate_counterfactuals

end # module EpiJEPA
