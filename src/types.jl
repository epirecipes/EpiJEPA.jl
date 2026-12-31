"""Core constants, data containers, and configuration structs for `EpiJEPA.jl`."""

const CTX_LEN = 16
const HORIZONS = collect(-5:3)   # 5 nowcast weeks (h = -5..-1) + 4 forecast weeks (h = 0..+3)
const N_HORIZONS = length(HORIZONS)
const N_UNI_FEATS = 22
const N_DYN_STATS = 4
const N_PROMPT_DIM = 5           # [has_prompt, r1, r2, r3, r4]
const N_EXPERTS = 4
const TREE_K = 16
const TREE_LEVELS = Int[1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
const TREE_PARENTS = Int[1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5]

"""Standard 23-quantile Hubverse probability grid (`0.01 .. 0.99`)."""
const QL_23 = Float64[
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
]
const QL_23_F32 = Float32.(QL_23)
const SOFT_PIT_ALPHAS = Float32[0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
const TREND_THRESHOLD = 0.10
const LOG_THRESH_HI = Float32(log(1.0 + TREND_THRESHOLD))
const LOG_THRESH_LO = Float32(log(1.0 - TREND_THRESHOLD))
const P_FLOOR = 0.005

const REGIME_NAMES = (:filovirus, :respiratory_shift, :endemic_vector, :childhood_tsir)
const ACT_DIM = 4
const DYN_CH_IDXS = Int[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22]
const STATIC_DIM = 4
const ACTION_PLANS_TRAIN = (:none, :contact, :vax, :focal)
const ACTION_PLANS_TEST = (:none, :contact, :vax, :focal, :combined)
const DISRUPTION_NAMES = (:clean, :backlog, :holiday_gap, :weekly_batch, :region_dropout, :ascert_step)

"""
    SurveillanceTriangle

Raw 4-release hierarchical reporting triangle for `K` locations over `CTX_LEN = 16` context weeks
ending at `h = -1`.

# Fields
- `c_releases::Array{Float64,3}`: `(K, 4, CTX_LEN)` observed counts for releases `[a0, a_{-1}, a_{-2}, a_{-3}]`.
- `has_rel::Matrix{Float32}`: `(4, CTX_LEN)` availability mask (`1.0` if week was closed by that release).
- `lag_days::Vector{Float64}`: `(CTX_LEN,)` lag in days from latest `as_of` date to each context week end
  (use `fill(28.0, CTX_LEN)` for settled zero-delay surveillance).
- `locations::Vector{String}`: location identifiers of length `K`.
- `levels::Vector{Symbol}`: geographic tier per location (`:country`, `:province`, or `:local`).
- `parent_idxs::Vector{Int}`: 1-based parent index per location (`1..K`).
- `root_idx::Int`: 1-based root (national) location index.
- `week_of_year::Union{Nothing, Vector{Float64}}`: optional week-of-year vector in `[0, 52)`.
"""
struct SurveillanceTriangle
    c_releases::Array{Float64,3}
    has_rel::Matrix{Float32}
    lag_days::Vector{Float64}
    locations::Vector{String}
    levels::Vector{Symbol}
    parent_idxs::Vector{Int}
    root_idx::Int
    week_of_year::Union{Nothing,Vector{Float64}}
    function SurveillanceTriangle(
        c_releases::Array{Float64,3},
        has_rel::Matrix{Float32},
        lag_days::Vector{Float64},
        locations::Vector{String},
        levels::Vector{Symbol},
        parent_idxs::Vector{Int},
        root_idx::Int,
        week_of_year::Union{Nothing,Vector{Float64}},
    )
        K, R, T = size(c_releases)
        K >= 1 || throw(ArgumentError("c_releases must have at least 1 location (got $K)"))
        R == 4 || throw(ArgumentError("c_releases must have 4 release rows (got $R)"))
        T == CTX_LEN || throw(ArgumentError("c_releases must have $CTX_LEN context weeks (got $T)"))
        size(has_rel) == (4, CTX_LEN) || throw(ArgumentError("has_rel must have shape (4, $CTX_LEN), got $(size(has_rel))"))
        length(lag_days) == CTX_LEN || throw(ArgumentError("lag_days must have length $CTX_LEN (got $(length(lag_days)))"))
        length(locations) == K || throw(ArgumentError("locations length $(length(locations)) != K ($K)"))
        length(levels) == K || throw(ArgumentError("levels length $(length(levels)) != K ($K)"))
        length(parent_idxs) == K || throw(ArgumentError("parent_idxs length $(length(parent_idxs)) != K ($K)"))
        1 <= root_idx <= K || throw(ArgumentError("root_idx ($root_idx) out of range 1:$K"))
        all(l -> l in (:country, :province, :local), levels) || throw(ArgumentError("levels entries must be :country, :province, or :local"))
        all(p -> 1 <= p <= K, parent_idxs) || throw(ArgumentError("parent_idxs entries must be in 1:$K"))
        all(isfinite, c_releases) || throw(ArgumentError("c_releases contains NaN or Inf"))
        all(x -> x >= 0.0, c_releases) || throw(ArgumentError("c_releases contains negative counts"))
        all(isfinite, lag_days) || throw(ArgumentError("lag_days contains NaN or Inf"))
        if !isnothing(week_of_year)
            length(week_of_year) == CTX_LEN || throw(ArgumentError("week_of_year must have length $CTX_LEN (got $(length(week_of_year)))"))
            all(isfinite, week_of_year) || throw(ArgumentError("week_of_year contains NaN or Inf"))
        end
        return new(c_releases, has_rel, lag_days, locations, levels, parent_idxs, root_idx, week_of_year)
    end
end

"""
    SurveillanceTriangle(series::AbstractMatrix{<:Real}; locations, levels, parent_idxs, root_idx, week_of_year)

Convenience constructor for **settled** (zero-delay) weekly count matrices `series` of shape `(K, T)`
with `T >= CTX_LEN`, automatically taking the trailing `CTX_LEN = 16` weeks.
"""
function SurveillanceTriangle(
    series::AbstractMatrix{<:Real};
    locations::AbstractVector{<:AbstractString} = ["loc_$i" for i in 1:size(series, 1)],
    levels::AbstractVector{Symbol} = [i == 1 ? :country : :local for i in 1:size(series, 1)],
    parent_idxs::AbstractVector{Int} = fill(1, size(series, 1)),
    root_idx::Int = 1,
    week_of_year::Union{Nothing,AbstractVector{<:Real}} = nothing,
)
    K, T = size(series)
    T >= CTX_LEN || throw(ArgumentError("series must have at least $CTX_LEN weeks (got $T)"))
    sub = Float64.(series[:, (T - CTX_LEN + 1):T])
    c_rel = zeros(Float64, K, 4, CTX_LEN)
    has_rel = zeros(Float32, 4, CTX_LEN)
    for k in 1:4
        for t in 1:(CTX_LEN - (k - 1))
            has_rel[k, t] = 1.0f0
            c_rel[:, k, t] .= sub[:, t]
        end
    end
    woy = if isnothing(week_of_year)
        nothing
    elseif length(week_of_year) == CTX_LEN
        Float64.(week_of_year)
    elseif length(week_of_year) >= T
        Float64.(week_of_year[(T - CTX_LEN + 1):T])
    else
        throw(ArgumentError("week_of_year must have length $CTX_LEN or >= $T (got $(length(week_of_year)))"))
    end
    return SurveillanceTriangle(
        c_rel, has_rel, fill(28.0, CTX_LEN), String.(locations), Symbol.(levels), Int.(parent_idxs), root_idx, woy
    )
end

"""
    UniversalFeatures

Column-major (`(features, time, nodes)`) scale-equivariant input tensors produced by
[`build_universal_features`](@ref) for `Lux.jl` JEPA backbones and readouts.
"""
struct UniversalFeatures
    x_uni::Array{Float32,3}       # (22, 16, K)
    dyn_stats::Matrix{Float32}    # (4, K)
    c_obs_now::Matrix{Float32}    # (5, K)
    c_mack_now::Matrix{Float32}   # (5, K)
    lag_now_norm::Matrix{Float32} # (5, K)
    log_anchor::Vector{Float32}   # (K,)
    is_delayed::Vector{Float32}   # (K,)
end

"""
    SyntheticDataset

Batch of `N` coherent 16-node synthetic multi-pathogen hierarchical outbreak trees in column-major
layout ready for two-stage `Lux.jl` training.
"""
struct SyntheticDataset
    x_uni::Array{Float32,4}         # (22, 16, K, N)
    dyn_stats::Array{Float32,3}     # (4, K, N)
    y_tfeats::Array{Float32,4}      # (4, 9, K, N)
    y_true::Array{Float32,3}        # (9, K, N)
    c_obs_now::Array{Float32,3}     # (5, K, N)
    c_mack_now::Array{Float32,3}    # (5, K, N)
    lag_now_norm::Array{Float32,3}  # (5, K, N)
    log_anchor::Matrix{Float32}     # (K, N)
    is_delayed::Matrix{Float32}     # (K, N)
    rt_true::Matrix{Float32}        # (K, N)
    levels::Matrix{Int}             # (K, N) in {1, 2, 3}
    regimes::Vector{Int}            # (N,) in {1, 2, 3, 4}
end

"""
    TrainingConfig(; kwargs...)

Hyperparameters for two-stage pure-JEPA synthetic pretraining + calibrated probabilistic readout training.
"""
Base.@kwdef struct TrainingConfig
    architecture::Symbol = :universal   # :universal (Exp 18 LOPO/Multi) or :moe (Exp 19 FiLM MoE)
    d_model::Int = 64
    d_latent_u::Int = 16
    n_heads::Int = 4
    hidden_readout::Int = 96
    pretrain_epochs::Int = 14
    head_epochs::Int = 16
    tree_batch_size::Int = 16
    head_batch_size::Int = 128
    n_train_paths::Int = 16
    lr_backbone::Float32 = 1.5f-3
    lr_readout::Float32 = 2.0f-3
    weight_decay::Float32 = 1.0f-4
    sacreg_weight::Float32 = 0.85f0
    kl_beta::Float32 = 0.08f0
    free_bits::Float32 = 0.10f0
    vis_weight::Float32 = 0.15f0
    probe_weight::Float32 = 0.20f0
    router_weight::Float32 = 0.25f0
    grad_clip::Float32 = 1.0f0
    seed::Int = 42
    verbose::Bool = true
end

"""
    JEPAModel

Self-contained trained `EpiJEPA` model bundling frozen `Lux.jl` backbone and calibrated trajectory
readout parameters, states, configuration, and training diagnostics.
"""
struct JEPAModel{B,PB,SB,R,PR,SR}
    backbone::B
    ps_backbone::PB
    st_backbone::SB
    readout::R
    ps_readout::PR
    st_readout::SR
    config::TrainingConfig
    history::Dict{String,Vector{Float64}}
end

"""
    TrajectoryForecast

Joint probabilistic multi-horizon nowcast and forecast output returned by [`forecast`](@ref).

# Fields
- `locations::Vector{String}`: location names (`K`).
- `horizons::Vector{Int}`: target horizons `[-5, -4, -3, -2, -1, 0, 1, 2, 3]`.
- `samples::Array{Float64,3}`: `(M, H, K)` coherent sampled weekly count trajectories.
- `rt_quantiles::Union{Nothing, Matrix{Float64}}`: `(23, K)` amortized 1-step fixed-kernel renewal-ratio 23-quantiles (or `nothing` for baselines that do not estimate renewal ratios).
- `embeddings::Matrix{Float32}`: `(D, K)` frozen JEPA context latent embeddings.
- `router_probs::Union{Nothing, Matrix{Float32}}`: `(4, K)` MoE regime probabilities (or `nothing`).
- `log_anchor::Vector{Float32}`: `(K,)` adaptive log1p anchor per location.
- `observed_now::Matrix{Float32}`: `(5, K)` raw observed counts on `h = -5..-1`.
"""
struct TrajectoryForecast
    locations::Vector{String}
    horizons::Vector{Int}
    samples::Array{Float64,3}
    rt_quantiles::Union{Nothing,Matrix{Float64}}
    embeddings::Matrix{Float32}
    router_probs::Union{Nothing,Matrix{Float32}}
    log_anchor::Vector{Float32}
    observed_now::Matrix{Float32}
end

"""
    ProperScoreSummary

Aggregated proper scoring and calibration metrics computed by [`evaluate_forecasts`](@ref).
"""
struct ProperScoreSummary
    n::Int
    wis::Float64
    rel_wis::Float64
    log_wis::Float64
    cov50::Float64
    cov95::Float64
    mce11::Float64
    energy_score::Float64
    rel_es::Float64
    trend_rps::Float64
    brier_presence::Float64
end

"""
    ActionSyntheticDataset

Batch of `N` coherent 16-node synthetic multi-pathogen hierarchical outbreak trees with coupled
common-random-number (CRN) counterfactual intervention branches (`J = 4` training plans or `J = 5`
test plans including held-out OOD `:combined`), plus optional unseen operational reporting
disruptions (`:backlog`, `:holiday_gap`, `:weekly_batch`, `:region_dropout`, `:ascert_step`).
"""
struct ActionSyntheticDataset
    x_uni::Array{Float32,4}         # (22, 16, K, N)
    act_hist::Array{Float32,4}      # (4, 16, K, N)
    act_plans::Array{Float32,5}     # (4, 4, J, K, N)
    y_branches::Array{Float32,4}    # (9, J, K, N)
    y_tfeats::Array{Float32,5}      # (4, 9, J, K, N)
    c_obs_now::Array{Float32,3}     # (5, K, N)
    c_mack_now::Array{Float32,3}    # (5, K, N)
    lag_now_norm::Array{Float32,3}  # (5, K, N)
    log_anchor::Matrix{Float32}     # (K, N)
    is_delayed::Matrix{Float32}     # (K, N)
    s_frac_ref::Matrix{Float32}     # (K, N)
    levels::Matrix{Int}             # (K, N)
    regimes::Vector{Int}            # (N,)
    plan_names::Vector{Symbol}      # length J
    disruptions::Dict{Symbol,NamedTuple}
end

"""
    ActionConfig(; kwargs...)

Hyperparameters for training action-conditioned counterfactual world models via
[`fit_action_epijepa`](@ref).

Supported `mode` values:
- `:jepa` (default): constant-input-free `ActionEpiJEPA` + AdaLN-zero single-pass counterfactual
  predictor + Stein LogDet `ScaleBalancedSACReg` + paired what-if contrast loss,
- `:residual_jepa`: Residual `ActionEpiJEPA` learning log-count & counterfactual corrections over
  a misspecified causal Renewal baseline (`compute_misspecified_renewal_base`),
- `:jepa_static_enc`: ablation passing static `log_anchor/10` and `level_oh` into the encoder,
- `:jepa_no_whatif`: single-arm observational ablation without paired what-if branches,
- `:untrained_enc`: frozen randomly initialized backbone + trained Stage 2 readout control.
"""
Base.@kwdef struct ActionConfig
    mode::Symbol = :jepa
    d_model::Int = 64
    d_latent_u::Int = 16
    n_heads::Int = 4
    hidden_readout::Int = 96
    pretrain_epochs::Int = 16
    head_epochs::Int = 18
    tree_batch_size::Int = 16
    head_batch_size::Int = 96
    n_train_paths::Int = 16
    lr_backbone::Float32 = 1.5f-3
    lr_readout::Float32 = 2.0f-3
    weight_decay::Float32 = 1.0f-4
    sacreg_weight::Float32 = 0.85f0
    kl_beta::Float32 = 0.08f0
    free_bits::Float32 = 0.10f0
    vis_weight::Float32 = 0.15f0
    probe_weight::Float32 = 0.20f0
    cf_lat_weight::Float32 = 0.50f0
    paired_contrast_weight::Float32 = 0.65f0
    grad_clip::Float32 = 1.0f0
    seed::Int = 42
    verbose::Bool = true
end

"""
    ActionJEPAModel

Trained action-conditioned counterfactual world model (`:jepa` or `:residual_jepa` / ablations)
bundling frozen `Lux.jl` backbone, calibrated counterfactual trajectory readout, config, and loss
history.
"""
struct ActionJEPAModel{B,PB,SB,R,PR,SR}
    backbone::B
    ps_backbone::PB
    st_backbone::SB
    readout::R
    ps_readout::PR
    st_readout::SR
    config::ActionConfig
    history::Dict{String,Vector{Float64}}
end

"""
    CounterfactualForecast

CRN-coupled probabilistic trajectories across `J` counterfactual intervention plans simultaneously.

# Fields
- `locations::Vector{String}`: location names (`K`).
- `horizons::Vector{Int}`: target horizons `[-5, ..., +3]`.
- `plan_names::Vector{Symbol}`: names of the `J` evaluated plans (e.g. `[:none, :contact, :vax, :focal, :combined]`).
- `samples::Array{Float64,4}`: `(M, 9, J, K)` CRN-coupled weekly count trajectories across all `J` plans.
- `embeddings::Matrix{Float32}`: `(D, K)` frozen context latent embeddings.
- `log_anchor::Vector{Float32}`: `(K,)` adaptive log1p anchor per location.
- `observed_now::Matrix{Float32}`: `(5, K)` raw observed counts on `h = -5..-1`.
"""
struct CounterfactualForecast
    locations::Vector{String}
    horizons::Vector{Int}
    plan_names::Vector{Symbol}
    samples::Array{Float64,4}
    embeddings::Matrix{Float32}
    log_anchor::Vector{Float32}
    observed_now::Matrix{Float32}
end

"""
    CounterfactualScoreSummary

Proper scoring and counterfactual effect accuracy metrics returned by [`evaluate_counterfactuals`](@ref).
"""
struct CounterfactualScoreSummary
    none_log_wis::Float64
    none_cov95::Float64
    mean_eff_r::Float64
    mean_eff_mae::Float64
    mean_eff_wis::Float64
    mean_eff_cov95::Float64
    by_plan::Dict{Symbol,NamedTuple}
end

# ==============================================================================
# Long-Horizon (104w -> 26w) Multi-Stream Seasonal JEPA Constants & Structs
# ==============================================================================
const CTX_LONG = 104
const H_LONG = 26
const N_COARSE = 12
const N_FINE = 12
const N_MS_TOKENS = N_COARSE + N_FINE
const K_LONG = 8
const N_MS_FEATS = 22
const LONG_HORIZONS = collect(1:H_LONG)
const LONG_REGIME_NAMES = ("Annual Seasonal", "Biennial Cycle", "Variant Wave", "Endemic / Drift")
const MODALITY_VIEWS = (:cases_only, :cases_ww, :cases_var, :all_streams, :ww_outage)

"""
    LongHorizonDataset

Batch of `N` coherent 8-node (1 national + 7 regional) multi-year (`104w -> 26w`) multi-stream
outbreak trees with clinical cases, leading wastewater (`1..3w` lead), and genomic variant
surveillance streams.

When generated with `modality_dropout = false`, `views` holds all 5 paired modality-ablated
token tensors (`:cases_only`, `:cases_ww`, `:cases_var`, `:all_streams`, `:ww_outage`) sharing
exact ground truth `y_fut` `(26, K, N)`.
"""
struct LongHorizonDataset
    x_tok::Array{Float32,4}                  # (22, 24, K, N)
    log_anchor::Matrix{Float32}              # (K, N)
    future_woy::Matrix{Float32}              # (26, N)
    y_fut::Array{Float32,3}                  # (26, K, N)
    y_tfeats::Array{Float32,4}               # (4, 26, K, N)
    cases_ctx::Array{Float32,3}              # (K, 104, N)
    regimes::Vector{Int}                     # (N,) in 1..4
    has_variant::Vector{Int}                 # (N,) in {0, 1}
    views::Dict{Symbol,Array{Float32,4}}
end

"""
    LongHorizonConfig(; kwargs...)

Hyperparameters for training long-horizon (`104w -> 26w`) multi-stream seasonal world models via
[`fit_long_horizon_epijepa`](@ref).

Supported `mode` values:
- `:stream_gated_jepa` (default): `MultiModalSeasonalJEPA` + volatility-anchored zero-initialized
  [`StreamGatedPeakReadout`](@ref) with mild `no_var` residual shrinkage,
- `:direct_stream_gated`: matched end-to-end architecture trained directly on the 26-week proper
  loss without JEPA world-model pretraining or `ScaleBalancedSACReg`,
- `:ungated_residual_jepa`: residual mean over climatology without volatility-anchored spread or
  `no_var` shrinkage (demonstrates the shock-prior tax under unaligned variant dropout),
- `:jepa_multimodal`: direct (non-residual) multi-modal seasonal JEPA readout,
- `:jepa_cases_only`: modality ablation zeroing out wastewater and variant streams,
- `:jepa_short_ctx`: context ablation masking out all 12 coarse 2-year seasonal tokens.
"""
Base.@kwdef struct LongHorizonConfig
    mode::Symbol = :stream_gated_jepa
    d_model::Int = 64
    d_latent_u::Int = 16
    n_heads::Int = 4
    hidden_readout::Int = 96
    pretrain_epochs::Int = 14
    head_epochs::Int = 16
    tree_batch_size::Int = 16
    head_batch_size::Int = 96
    n_train_paths::Int = 16
    lr_backbone::Float32 = 1.5f-3
    lr_readout::Float32 = 2.0f-3
    weight_decay::Float32 = 1.0f-4
    sacreg_weight::Float32 = 0.75f0
    kl_beta::Float32 = 0.08f0
    free_bits::Float32 = 0.10f0
    probe_weight::Float32 = 0.20f0
    shrink_weight::Float32 = 0.015f0
    biomarker_aware_shrink::Bool = true
    grad_clip::Float32 = 1.0f0
    seed::Int = 42
    verbose::Bool = true
end

"""
    LongHorizonJEPAModel

Trained long-horizon (`104w -> 26w`) multi-stream seasonal world model bundling the frozen
`MultiModalSeasonalJEPA` backbone, calibrated 26-week trajectory/peak readout, config, and
training loss history.
"""
struct LongHorizonJEPAModel{B,PB,SB,R,PR,SR}
    backbone::B
    ps_backbone::PB
    st_backbone::SB
    readout::R
    ps_readout::PR
    st_readout::SR
    config::LongHorizonConfig
    history::Dict{String,Vector{Float64}}
end

"""
    LongHorizonForecast

Probabilistic 26-week (6-month) seasonal count trajectories returned by
[`forecast_long_horizon`](@ref) or [`baseline_seasonal_climatology`](@ref).

# Fields
- `locations::Vector{String}`: location names (`K`).
- `horizons::Vector{Int}`: forecast horizons `1:26`.
- `samples::Array{Float64,3}`: `(M, 26, K)` temporally coherent weekly count trajectories.
- `embeddings::Matrix{Float32}`: `(D, K)` frozen context latent embeddings (empty for classical baselines).
- `log_anchor::Vector{Float32}`: `(K,)` trailing log1p level anchor per location.
- `base_clim::Matrix{Float64}`: `(26, K)` strictly causal level-anchored 2-year seasonal climatology median (count scale).
- `history_26w::Matrix{Float64}`: `(26, K)` trailing 26 weeks of observed clinical cases.
"""
struct LongHorizonForecast
    locations::Vector{String}
    horizons::Vector{Int}
    samples::Array{Float64,3}
    embeddings::Matrix{Float32}
    log_anchor::Vector{Float32}
    base_clim::Matrix{Float64}
    history_26w::Matrix{Float64}
end

"""
    LongHorizonScoreSummary

Multi-band (`1–4w`, `5–12w`, `13–26w`, `1–26w`) proper scoring and seasonal peak accuracy metrics
returned by [`evaluate_long_horizon`](@ref).
"""
struct LongHorizonScoreSummary
    n_scored::Int
    wis_all::Float64
    rel_wis_short::Float64
    rel_wis_mid::Float64
    rel_wis_long::Float64
    rel_wis_all::Float64
    log_wis_all::Float64
    log_wis_by_h::Vector{Float64}
    cov50::Float64
    cov95::Float64
    peak_height_log_mae::Float64
    peak_timing_mae_wks::Float64
end
