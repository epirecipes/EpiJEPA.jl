"""Universal Compositional `NowcastJEPA` (`Disease Dynamics × Reporting Process`) — Pure Julia `Lux.jl`
implementation of Experiments 25 & 25b.

Separates synthetic nowcasting priors cleanly along two orthogonal, mix-and-match axes:
  - **Axis 1 (`AbstractDynamicsPrior`):** Swappable pathogen-agnostic epidemic curve generators
    ([`WavePlateauPrior`](@ref), [`SeasonalSIRSPrior`](@ref), [`StochasticTSIRPrior`](@ref),
    [`EndemicBurstPrior`](@ref), [`RegimeShiftPrior`](@ref), plus [`CustomDynamicsPrior`](@ref)
    for plugging in any user simulator such as `Sellke.jl` or `JumpProcesses.jl`).
  - **Axis 2 (`AbstractReportingPrior`):** Composable observation pipeline
    ([`CompositionalReportingPrior`](@ref)) applying parametric/mixture delay PMFs,
    Dirichlet-Multinomial overdispersion, AR(1) delay drift + surge-coupled congestion,
    mass-conserving report-date outages with backlog dumps, and daily onset/report-date
    day-of-week modulation across variable active delay horizons `d_act ∈ 2..14`.

Trained purely on synthetic triangles via 2D Axial lower-right-corner JEPA pretraining
([`NowcastJEPA`](@ref)) + a frozen-backbone, monotonicity-preserving remaining-count readout
([`NowcastReadout`](@ref)) that strictly guarantees `Y_t >= C_obs_t`.
"""

const T_CTX_NC = 32
const D_MAX_NC = 14
const T_NOW_WIN = D_MAX_NC
const N_CELL_FEATS = 13
const N_ROW_FEATS = 12

# ==============================================================================
# 1. Compositional Prior Types & Reporting Triangle Data Containers
# ==============================================================================

"""Abstract supertype for swappable disease-dynamics generators returning a length-`T` incidence vector."""
abstract type AbstractDynamicsPrior end

"""Smooth outbreak wave, sustained plateau, decay, or re-emergence with susceptible depletion."""
struct WavePlateauPrior <: AbstractDynamicsPrior end

"""Compartmental SIRS seasonal wave with susceptible depletion, waning immunity, and trough zeros."""
struct SeasonalSIRSPrior <: AbstractDynamicsPrior end

"""High-amplitude stochastic TSIR oscillator with steep spikes and local fadeouts."""
struct StochasticTSIRPrior <: AbstractDynamicsPrior end

"""Overdispersed endemic / low-count bacterial or vector dynamics with focal bursts."""
struct EndemicBurstPrior <: AbstractDynamicsPrior end

"""Abrupt mid-window transmissibility jump (variant emergence or intervention shock)."""
struct RegimeShiftPrior <: AbstractDynamicsPrior end

"""
    CustomDynamicsPrior(fn)

Wrap any user-supplied callable `fn(rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool) -> Vector{Float64}`
(e.g. a `Sellke.jl` or `JumpProcesses.jl` stochastic epidemic simulator) as an [`AbstractDynamicsPrior`](@ref)
that composes directly with [`CompositionalReportingPrior`](@ref) and [`simulate_nowcast_dataset`](@ref).
"""
struct CustomDynamicsPrior{F} <: AbstractDynamicsPrior
    fn::F
end

"""Default 5-archetype universal disease-dynamics prior library."""
default_dynamics_priors() = AbstractDynamicsPrior[
    WavePlateauPrior(),
    SeasonalSIRSPrior(),
    StochasticTSIRPrior(),
    EndemicBurstPrior(),
    RegimeShiftPrior(),
]

"""Abstract supertype for reporting-process operators mapping incidence `y_true` to a reporting triangle."""
abstract type AbstractReportingPrior end

"""
    CompositionalReportingPrior(; kwargs...)

Modular reporting-process simulator composing parametric/heavy-tail delay PMFs with switchable
real-world observation mechanisms:
  - `enable_overdispersion::Bool = true`: Dirichlet-Multinomial overdispersed delay allocations,
  - `enable_delay_drift::Bool = true`: AR(1) non-stationary log-median delay drift,
  - `enable_surge_congestion::Bool = true`: incidence-coupled delay inflation during surges,
  - `enable_outage_backlog::Bool = true`: mass-conserving report-date outages with backlog dumps,
  - `enable_report_dow::Bool = true`: report-date weekend suppression (for daily series),
  - `wide_daily_onset_dow::Bool = true`: realistic 15–80% daily admission weekend drops,
  - `balanced_clean_mix::Bool = true`: 35% clean/mild + 65% disrupted mixture (prevents over-hedging).
"""
Base.@kwdef struct CompositionalReportingPrior <: AbstractReportingPrior
    enable_overdispersion::Bool = true
    enable_delay_drift::Bool = true
    enable_surge_congestion::Bool = true
    enable_outage_backlog::Bool = true
    enable_report_dow::Bool = true
    wide_daily_onset_dow::Bool = true
    balanced_clean_mix::Bool = true
end

"""
    ReportingTriangle2D(n_obs::AbstractMatrix{<:Real}; is_daily=false, start_dow=0, location="National", dates=nothing)

Strictly causal 2D incremental reporting triangle `n_obs` of shape `(T, d_act)` where row `t` is
reference step `t` (`1..T`), column `d` is reporting lag `d - 1` (`0..d_act-1`), and every future
cell with `t + (d - 1) > T` is strictly masked to `0.0`.
"""
struct ReportingTriangle2D
    n_obs::Matrix{Float64}
    d_act::Int
    is_daily::Bool
    start_dow::Int
    location::String
    dates::Union{Nothing,Vector{String}}
    function ReportingTriangle2D(
        n_obs::AbstractMatrix{<:Real};
        is_daily::Bool = false,
        start_dow::Int = 0,
        location::AbstractString = "National",
        dates::Union{Nothing,AbstractVector{<:AbstractString}} = nothing,
    )
        T, d_act = size(n_obs)
        T >= 2 || throw(ArgumentError("Reporting triangle must have T >= 2 rows (got $T)"))
        2 <= d_act <= D_MAX_NC || throw(ArgumentError("d_act ($d_act) must be in 2:$D_MAX_NC"))
        mat = max.(Float64.(n_obs), 0.0)
        all(isfinite, mat) || throw(ArgumentError("n_obs contains NaN or Inf"))
        # Strictly enforce causality: zero out every future lower-right cell (t + d - 1 > T)
        for t in 1:T, d in 1:d_act
            if t + d - 1 > T
                mat[t, d] = 0.0
            end
        end
        d_vec = isnothing(dates) ? nothing : String.(dates)
        return new(mat, d_act, is_daily, mod(start_dow, 7), String(location), d_vec)
    end
end

"""Column-major synthetic batch of `N` reporting triangles for two-stage [`fit_nowcast_jepa`](@ref)."""
struct NowcastDataset
    x_cell::Array{Float32,4}      # (13, 14, 32, N)  [F_cell, D_max, T_ctx, N]
    x_row::Array{Float32,3}       # (12, 32, N)      [F_row, T_ctx, N]
    obs_mask::Array{Float32,3}    # (14, 32, N)
    valid_d::Matrix{Float32}      # (14, N)
    y_tfeats::Array{Float32,3}    # (5, 32, N)
    y_true::Matrix{Float32}       # (32, N)
    c_obs::Matrix{Float32}        # (32, N)
    c_mack::Matrix{Float32}       # (32, N)
    c_mack_dow::Matrix{Float32}   # (32, N)
    q_obs::Matrix{Float32}        # (32, N)
    log_anchor::Vector{Float32}   # (N,)
    d_act::Vector{Int}            # (N,)
    is_daily::Vector{Float32}     # (N,)
    probe_tgt::Array{Float32,3}   # (3, 32, N)
end

"""
    NowcastConfig(; kwargs...)

Hyperparameters for two-stage pure-JEPA 2D Axial [`NowcastJEPA`](@ref) training.
"""
Base.@kwdef struct NowcastConfig
    d_cell::Int = 32
    d_model::Int = 64
    d_latent_u::Int = 12
    n_heads::Int = 4
    hidden_readout::Int = 96
    pretrain_epochs::Int = 14
    head_epochs::Int = 16
    batch_size::Int = 32
    head_batch_size::Int = 64
    n_train_paths::Int = 16
    lr_backbone::Float32 = 1.8f-3
    lr_readout::Float32 = 2.5f-3
    weight_decay::Float32 = 1.0f-4
    kl_beta::Float32 = 0.08f0
    free_bits::Float32 = 0.10f0
    sacreg_weight::Float32 = 0.80f0
    vis_weight::Float32 = 0.15f0
    probe_weight::Float32 = 0.25f0
    grad_clip::Float32 = 1.0f0
    include_diag::Bool = false
    seed::Int = 42
    verbose::Bool = true
end

"""Self-contained trained universal 2D Axial nowcasting JEPA model."""
struct NowcastJEPAModel{B,PB,SB,R,PR,SR}
    backbone::B
    ps_backbone::PB
    st_backbone::SB
    readout::R
    ps_readout::PR
    st_readout::SR
    config::NowcastConfig
    history::Dict{String,Vector{Float64}}
end

"""Joint probabilistic nowcast trajectory bundle over the `d_act - 1` active truncated steps."""
struct NowcastForecast
    location::String
    horizons::Vector{Int}          # -(d_act-2) .. 0 (0 = most recent report step)
    samples::Matrix{Float64}       # (n_samples, d_act - 1) strictly >= observed_trunc
    observed_trunc::Vector{Float64}# (d_act - 1,) observed as-of counts
    mack_dow::Vector{Float64}      # (d_act - 1,) causal Mack-DoW completion baseline
    history_settled::Vector{Float64}
    embedding::Vector{Float32}     # (d_model,) frozen JEPA context embedding
    is_daily::Bool
end

"""Proper scoring summary for probabilistic nowcast evaluation."""
struct NowcastScoreSummary
    wis::Float64
    rel_wis::Float64
    h0_wis::Float64
    h0_rel_wis::Float64
    log_wis::Float64
    energy_score_log::Float64
    cov50::Float64
    cov95::Float64
    mce11::Float64
end

# ==============================================================================
# 2. Axis 1 Implementations: Swappable Disease Dynamics Priors
# ==============================================================================

function _dirichlet_multinomial_draw(rng::AbstractRNG, n::Int, probs::Vector{Float64}, conc::Float64)
    K = length(probs)
    n <= 0 && return zeros(Float64, K)
    pc = max.(probs, 1e-6)
    pc ./= sum(pc)
    if conc > 2000.0
        return Float64.(rand(rng, Multinomial(n, pc)))
    end
    alphas = max.(conc .* pc, 1e-4)
    g = Float64[rand(rng, Gamma(a, 1.0)) for a in alphas]
    p_draw = g ./ max(sum(g), 1e-9)
    return Float64.(rand(rng, Multinomial(n, p_draw)))
end

"""
    sample_incidence(prior::AbstractDynamicsPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool) -> Vector{Float64}

Sample a length-`T` stochastic epidemic incidence curve from `prior` at baseline magnitude `scale`.
"""
function sample_incidence(p::CustomDynamicsPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool)
    y = Float64.(p.fn(rng, T, scale, is_daily))
    length(y) == T || throw(DimensionMismatch("CustomDynamicsPrior returned length $(length(y)), expected $T"))
    return max.(y, 0.0)
end

function sample_incidence(::WavePlateauPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool)
    u = rand(rng)
    sub = u < 0.35 ? 1 : (u < 0.65 ? 2 : (u < 0.80 ? 3 : 4))
    step_sc = is_daily ? 0.28 : 1.0
    turn = rand(rng, div(T, 3):round(Int, 0.82 * T))
    disp = 4.0 + 18.0 * rand(rng)
    y = zeros(Float64, T)
    for t in 1:4
        y[t] = _sample_negbin(rng, scale * (0.6 + 0.8 * rand(rng)), disp)
    end
    cum = sum(@view y[1:4])
    s_cap = scale * (is_daily ? (40.0 + 80.0 * rand(rng)) : (12.0 + 20.0 * rand(rng)))
    r_dev = 0.0
    mag = (0.08 + 0.16 * rand(rng)) * step_sc
    r_dec = (-0.22 + 0.17 * rand(rng)) * step_sc
    g1 = 0.45 + 0.33 * rand(rng)
    g2 = (1.0 - g1) * (0.55 + 0.30 * rand(rng))
    g3 = 1.0 - g1 - g2
    cap = max(scale * 16.0, 200.0)
    for t in 5:T
        r_dev = 0.78 * r_dev + 0.055 * step_sc * randn(rng)
        depl = -0.45 * step_sc * (cum / max(s_cap, 1.0))
        base_r = if sub == 1
            (-0.02 + 0.04 * rand(rng)) * step_sc
        elseif sub == 2
            (t < turn ? mag : -mag) + 0.5 * depl
        elseif sub == 3
            r_dec
        else
            (t < turn ? -0.6 * mag : 1.1 * mag) + 0.3 * depl
        end
        lam = g1 * y[t - 1] + g2 * y[t - 2] + g3 * y[t - 3]
        mu = min(exp(clamp(base_r + r_dev, -0.65, 0.65)) * lam + 0.02 * scale, cap)
        y[t] = _sample_negbin(rng, mu, disp)
        cum += y[t]
    end
    return y
end

function sample_incidence(::SeasonalSIRSPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool)
    period = is_daily ? 365.25 : 52.1775
    warm = is_daily ? 120 : 60
    T_all = warm + T
    peak_w = period * rand(rng)
    amp = 0.35 + 0.37 * rand(rng)
    disp = 3.5 + 12.5 * rand(rng)
    N_pop = max(scale * (is_daily ? (80.0 + 140.0 * rand(rng)) : (25.0 + 50.0 * rand(rng))), 500.0)
    r0_base = is_daily ? (1.12 + 0.26 * rand(rng)) : (1.6 + 0.9 * rand(rng))
    wane = (is_daily ? 0.003 : 0.018) * (0.6 + 0.9 * rand(rng))
    S = N_pop * (0.45 + 0.25 * rand(rng))
    I_cur = max(1.0, scale * (0.2 + 1.0 * rand(rng)))
    I_prev = I_cur
    imp = max(0.05, 0.00015 * N_pop)
    y_all = zeros(Float64, T_all)
    for t in 1:T_all
        seas = 1.0 + amp * cos(2.0 * pi * (t - 1 - peak_w) / period)
        eff = 0.72 * I_cur + 0.28 * I_prev + imp
        mu = min(0.70 * S, r0_base * seas * (S / N_pop) * eff)
        ni = min(S, _sample_negbin(rng, mu, disp))
        S = clamp(S - ni + wane * (N_pop - S), 1.0, N_pop)
        I_prev, I_cur = I_cur, ni
        y_all[t] = ni
    end
    off = rand(rng, div(warm, 2):warm)
    return copy(@view y_all[off:(off + T - 1)])
end

function sample_incidence(p::StochasticTSIRPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool)
    if is_daily
        wk_len = max(div(T, 7) + 4, 16)
        y_wk = sample_incidence(p, rng, wk_len, scale * 7.0, false)
        disp = 5.0 + 15.0 * rand(rng)
        y_d = zeros(Float64, T)
        for t in 1:T
            pos = (t - 1) / 7.0 + 1.0
            i0 = clamp(floor(Int, pos), 1, wk_len - 1)
            f = pos - i0
            mu_d = ((1.0 - f) * y_wk[i0] + f * y_wk[i0 + 1]) / 7.0
            y_d[t] = _sample_negbin(rng, max(mu_d, 0.0), disp)
        end
        return y_d
    end
    warm = 96
    T_all = warm + T
    r0 = 9.0 + 7.0 * rand(rng)
    amp = 0.22 + 0.20 * rand(rng)
    phi = 52.0 * rand(rng)
    alpha = 0.94 + 0.05 * rand(rng)
    births = max(scale, 2.0)
    N_pop = births * (1600.0 + 1000.0 * rand(rng))
    S = N_pop * ((0.75 + 0.50 * rand(rng)) / r0)
    I_cur = max(1.0, births * (0.2 + 1.6 * rand(rng)))
    I_prev = I_cur
    disp = 3.5 + 12.5 * rand(rng)
    y_all = zeros(Float64, T_all)
    for t in 1:T_all
        seas = 1.0 + amp * cos(2.0 * pi * (t - 1 - phi) / 52.1775)
        eff = 0.50 * I_cur + 0.50 * I_prev + 0.05 * births
        mu = min(0.65 * S, r0 * seas * (S / N_pop) * (eff^alpha))
        ni = min(S, _sample_negbin(rng, mu, disp))
        S = clamp(S - ni + births, 1.0, N_pop)
        I_prev, I_cur = I_cur, ni
        y_all[t] = ni
    end
    off = rand(rng, (warm - 51):warm)
    return copy(@view y_all[off:(off + T - 1)])
end

function sample_incidence(::EndemicBurstPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool)
    period = (is_daily ? 180.0 : 26.0) * (0.8 + 1.4 * rand(rng))
    phi = period * rand(rng)
    amp = 0.12 + 0.23 * rand(rng)
    disp = 2.0 + 10.0 * rand(rng)
    burst_t = rand(rng) < 0.55 ? rand(rng, div(T, 4):(T - 2)) : -99
    burst_mag = (rand(rng) < 0.5 ? -1.0 : 1.0) * (0.20 + 0.30 * rand(rng))
    y = zeros(Float64, T)
    for t in 1:4
        y[t] = _sample_negbin(rng, scale * (0.5 + rand(rng)), disp)
    end
    ar = 0.0
    cap = max(scale * 12.0, 150.0)
    for t in 5:T
        ar = 0.78 * ar + 0.07 * randn(rng)
        harm = amp * sin(2.0 * pi * (t - 1 + phi) / period)
        b_eff = burst_t > 0 ? burst_mag * exp(-0.30 * abs(t - burst_t)) : 0.0
        rev = -0.22 * (log1p(y[t - 1]) - log1p(scale))
        lam = 0.55 * y[t - 1] + 0.30 * y[t - 2] + 0.15 * y[t - 3]
        mu = min(exp(clamp(harm + b_eff + rev + ar, -0.65, 0.65)) * lam + 0.03 * scale, cap)
        y[t] = _sample_negbin(rng, mu, disp)
    end
    return y
end

function sample_incidence(::RegimeShiftPrior, rng::AbstractRNG, T::Int, scale::Float64, is_daily::Bool)
    step_sc = is_daily ? 0.30 : 1.0
    jt = rand(rng, div(T, 2):(T - 2))
    j_sign = rand(rng) < 0.60 ? 1.0 : -1.0
    j_mag = j_sign * (0.18 + 0.27 * rand(rng)) * step_sc
    disp = 4.5 + 13.5 * rand(rng)
    y = zeros(Float64, T)
    for t in 1:4
        y[t] = _sample_negbin(rng, scale * (0.6 + 0.8 * rand(rng)), disp)
    end
    ar = 0.0
    cap = max(scale * 20.0, 300.0)
    for t in 5:T
        ar = 0.72 * ar + 0.05 * step_sc * randn(rng)
        drive = (t >= jt ? j_mag * exp(-0.12 * (t - jt)) : 0.0) + ar
        lam = 0.65 * y[t - 1] + 0.25 * y[t - 2] + 0.10 * y[t - 3]
        mu = min(exp(clamp(drive, -0.70, 0.70)) * lam + 0.02 * scale, cap)
        y[t] = _sample_negbin(rng, mu, disp)
    end
    return y
end

# ==============================================================================
# 3. Axis 2 Implementation: Compositional Reporting Pipeline
# ==============================================================================

function _nc_discrete_delay_pmf(d_act::Int, med_delay::Float64, spread::Float64, family::Int)
    med = max(med_delay, 0.15)
    sp = max(spread, 0.22)
    w = Vector{Float64}(undef, d_act)
    for i in 1:d_act
        dg = Float64(i - 1) + 0.5
        val = if family == 1
            z = (log(dg) - log(med)) / sp
            exp(-0.5 * z * z) / (dg * sp)
        elseif family == 2
            k = clamp(1.0 / (sp * sp), 0.6, 8.0)
            theta = med / max(k - 0.3, 0.3)
            (dg^(k - 1.0)) * exp(-dg / max(theta, 0.1))
        else
            z1 = (log(dg) - log(max(med * 0.65, 0.15))) / sp
            z2 = (log(dg) - log(med * 2.2)) / (sp * 1.1)
            0.72 * exp(-0.5 * z1 * z1) / dg + 0.28 * exp(-0.5 * z2 * z2) / dg
        end
        w[i] = max(val, 1e-6)
    end
    return w ./ sum(w)
end

"""
    apply_reporting_prior(rep::CompositionalReportingPrior, rng::AbstractRNG,
                          y_true::AbstractVector{<:Real}, d_act::Int;
                          is_daily::Bool=false, start_dow::Int=0)

Apply a composable reporting pipeline to ANY true incidence series `y_true`, returning
`(N_inc::Matrix{Float64}, meta)` where `N_inc` has shape `(length(y_true), d_act)` and
`meta = (y_settled, delay_drift, outage_rep)`.
"""
function apply_reporting_prior(
    rep::CompositionalReportingPrior,
    rng::AbstractRNG,
    y_true::AbstractVector{<:Real},
    d_act::Int;
    is_daily::Bool = false,
    start_dow::Int = 0,
)
    T = length(y_true)
    y_eff = Float64.(y_true)
    if is_daily && rand(rng) < (rep.wide_daily_onset_dow ? 0.80 : 0.70)
        sat_on = rep.wide_daily_onset_dow ? (0.18 + 0.74 * rand(rng)) : (0.72 + 0.24 * rand(rng))
        sun_on = rep.wide_daily_onset_dow ? sat_on * (0.65 + 0.40 * rand(rng)) : sat_on
        mon_on = rep.wide_daily_onset_dow ? (0.95 + 0.25 * rand(rng)) : 1.0
        for t in 1:T
            dow = mod(start_dow + t - 1, 7)
            if dow == 0
                y_eff[t] = round(y_eff[t] * mon_on)
            elseif dow == 5
                y_eff[t] = round(y_eff[t] * sat_on)
            elseif dow == 6
                y_eff[t] = round(y_eff[t] * sun_on)
            end
        end
    end

    is_clean = rep.balanced_clean_mix && (rand(rng) < 0.35)
    u_sp = rand(rng)
    speed = u_sp < 0.30 ? 1 : (u_sp < 0.68 ? 2 : 3)
    if is_daily
        med0 = speed == 1 ? (0.6 + 1.0 * rand(rng)) : (speed == 2 ? (1.6 + 2.2 * rand(rng)) : (3.5 + 3.3 * rand(rng)))
        sp0 = 0.55 + 0.50 * rand(rng)
    else
        med0 = speed == 1 ? (0.20 + 0.35 * rand(rng)) : (speed == 2 ? (0.55 + 0.80 * rand(rng)) : (1.35 + 1.75 * rand(rng)))
        sp0 = 0.38 + 0.52 * rand(rng)
    end
    family = rand(rng, 1:3)

    drift = zeros(Float64, T)
    drift_p = is_clean ? 0.25 : 0.65
    if rep.enable_delay_drift && rand(rng) < drift_p
        rho_d = 0.70 + 0.22 * rand(rng)
        sig_d = is_clean ? (0.03 + 0.05 * rand(rng)) : (0.05 + 0.11 * rand(rng))
        cur = 0.0
        for t in 1:T
            cur = rho_d * cur + sig_d * randn(rng)
            drift[t] = clamp(cur, -0.55, 0.65)
        end
    end
    if rep.enable_surge_congestion && !is_clean && rand(rng) < 0.45
        y_med = max(median(y_eff), 1.0)
        slope = 0.08 + 0.18 * rand(rng)
        for t in 1:T
            drift[t] += slope * clamp(log1p(y_eff[t]) - log1p(y_med), -0.5, 2.0)
        end
    end

    conc = if rep.enable_overdispersion
        is_clean ? exp(log(45.0) + rand(rng) * (log(250.0) - log(45.0))) :
                   exp(log(6.0) + rand(rng) * (log(90.0) - log(6.0)))
    else
        1.0e5
    end

    N_inc = zeros(Float64, T, d_act)
    for t in 1:T
        pmf_t = _nc_discrete_delay_pmf(d_act, med0 * exp(drift[t]), sp0, family)
        N_inc[t, :] .= _dirichlet_multinomial_draw(rng, round(Int, max(y_eff[t], 0.0)), pmf_t, conc)
    end

    rep_mult = ones(Float64, T + d_act)
    outage_rep = zeros(Float32, T + d_act)
    if is_daily && rep.enable_report_dow && rand(rng) < 0.85
        sat_keep = 0.05 + 0.50 * rand(rng)
        sun_keep = 0.00 + 0.35 * rand(rng)
        fri_keep = 0.80 + 0.25 * rand(rng)
        for r in 1:(T + d_act)
            dow = mod(start_dow + r - 1, 7)
            if dow == 4
                rep_mult[r] *= fri_keep
            elseif dow == 5
                rep_mult[r] *= sat_keep
            elseif dow == 6
                rep_mult[r] *= sun_keep
            end
        end
    end

    outage_p = is_clean ? 0.0 : ((rep.balanced_clean_mix && is_daily) ? 0.35 : 0.55)
    if rep.enable_outage_backlog && rand(rng) < outage_p
        n_out = rand(rng, 1:3)
        lo_r = max(5, T - d_act - 3)
        for _ in 1:n_out
            r_out = rand(rng, lo_r:T)
            sev = rand(rng) < 0.45 ? 0.0 : (0.05 + 0.40 * rand(rng))
            rep_mult[r_out] = min(rep_mult[r_out], sev)
            outage_rep[r_out] = 1.0f0
        end
    end

    if any(<(0.999), rep_mult)
        for t in 1:T
            carry = 0.0
            for d in 1:d_act
                r = t + d - 1
                avail = N_inc[t, d] + carry
                if d == d_act
                    N_inc[t, d] = avail
                    carry = 0.0
                else
                    keep_p = clamp(rep_mult[r], 0.0, 1.0)
                    kept = round(avail * keep_p)
                    N_inc[t, d] = kept
                    carry = avail - kept
                end
            end
        end
    end

    y_settled = vec(sum(N_inc; dims = 2))
    return N_inc, (y_settled = y_settled, delay_drift = Float32.(drift), outage_rep = outage_rep[1:T])
end

# ==============================================================================
# 4. Strictly Causal Empirical-Bayes Mack + Same-Weekday DoW Featurizer
# ==============================================================================

"""
    compute_causal_triangle_mack(N_obs::AbstractMatrix{<:Real}, d_act::Int; is_daily=false, start_dow=0)

Strictly causal Empirical-Bayes Mack chain-ladder completion on observed upper-left triangle `N_obs`
`(T, d_act)` where future lower-right cells (`t + d - 1 > T`) are zero. When `is_daily = true`,
incorporates both report-date and same-weekday settled onset day-of-week shrinkage.
"""
function compute_causal_triangle_mack(
    N_obs::AbstractMatrix{<:Real},
    d_act::Int;
    is_daily::Bool = false,
    start_dow::Int = 0,
)
    T = size(N_obs, 1)
    C_cum = cumsum(Float64.(N_obs); dims = 2)
    d_last = Int[min(d_act, T - t + 1) for t in 1:T]  # 1-based last observed delay column
    C_obs = Float64[C_cum[t, d_last[t]] for t in 1:T]

    # 1. Strictly causal development factors f_step[d] = C(d+1)/C(d) over observed pairs (t + d <= T)
    f_step = ones(Float64, max(d_act - 1, 1))
    prior_f = is_daily ? 1.15 : 1.25
    prior_w = 4.0
    for d in 1:(d_act - 1)
        t_end = T - d
        if t_end <= 0
            f_step[d] = prior_f
            continue
        end
        win = min(t_end, is_daily ? 28 : 16)
        t_start = t_end - win + 1
        num = sum(@view C_cum[t_start:t_end, d + 1])
        den = sum(@view C_cum[t_start:t_end, d])
        f_raw = (num + prior_w * prior_f) / (den + prior_w)
        cap_f = d == 1 ? 6.0 : (d <= 3 ? 3.0 : 1.8)
        f_step[d] = clamp(f_raw, 1.0, cap_f)
    end

    mult_from_d = ones(Float64, d_act)
    for d in (d_act - 1):-1:1
        mult_from_d[d] = mult_from_d[d + 1] * f_step[d]
    end
    q_by_d = clamp.(1.0 ./ max.(mult_from_d, 1.0), 0.04, 1.0)
    hat_pmf = zeros(Float64, d_act)
    hat_pmf[1] = q_by_d[1]
    for d in 2:d_act
        hat_pmf[d] = max(q_by_d[d] - q_by_d[d - 1], 1e-4)
    end
    hat_pmf ./= sum(hat_pmf)
    q_obs = Float64[q_by_d[d_last[t]] for t in 1:T]

    # 2. Settled reference log-level & Empirical-Bayes Mack completion
    n_settled = max(1, T - d_act + 1)
    s0 = max(1, n_settled - 5)
    ref_settled = mean(log1p.(@view C_obs[s0:n_settled]))

    c_mack = copy(C_obs)
    running_ref = ref_settled
    for t in (n_settled + 1):T
        qt = q_obs[t]
        raw_m = C_obs[t] / max(qt, 0.04)
        r_wt = (qt * qt) / (qt * qt + 0.10)
        if C_obs[t] < 0.5 && running_ref >= 2.0
            r_wt *= 0.08
        end
        log_est = r_wt * log1p(raw_m) + (1.0 - r_wt) * running_ref
        c_mack[t] = max(C_obs[t], expm1(log_est))
        running_ref = 0.65 * running_ref + 0.35 * log1p(c_mack[t])
    end

    # 3. Report-date diagonal surprise ratio on every report step r = 1..T
    diag_obs = zeros(Float64, T)
    diag_exp = zeros(Float64, T)
    for t in 1:T, d in 1:d_act
        r = t + d - 1
        if r <= T
            diag_obs[r] += Float64(N_obs[t, d])
            diag_exp[r] += c_mack[t] * hat_pmf[d]
        end
    end
    diag_log_ratio = clamp.(log.((1.0 .+ diag_obs) ./ (1.0 .+ diag_exp)), -3.5, 3.5)

    # 4. Day-of-week stratified causal completion (report-date + same-weekday onset shrinkage when daily)
    c_mack_dow = copy(c_mack)
    if is_daily
        dow_mult = ones(Float64, 7)
        r_lo = max(1, T - 27)
        for w in 0:6
            num_w, den_w, cnt_w = 0.0, 0.0, 0
            for r in r_lo:T
                if mod(start_dow + r - 1, 7) == w && diag_exp[r] > 1.0
                    num_w += diag_obs[r]
                    den_w += diag_exp[r]
                    cnt_w += 1
                end
            end
            if cnt_w >= 2
                dow_mult[w + 1] = clamp((num_w + 5.0) / (den_w + 5.0), 0.12, 2.2)
            end
        end
        dow_mult ./= max(mean(dow_mult), 0.1)

        onset_log_off = zeros(Float64, 7)
        if n_settled >= 10
            set_logs = log1p.(@view C_obs[1:n_settled])
            mean_set = mean(set_logs)
            for w in 0:6
                acc, cnt_w = 0.0, 0
                for t in 1:n_settled
                    if mod(start_dow + t - 1, 7) == w
                        acc += set_logs[t] - mean_set
                        cnt_w += 1
                    end
                end
                if cnt_w >= 2
                    onset_log_off[w + 1] = clamp(acc / (cnt_w + 1.5), -2.0, 1.5)
                end
            end
        end

        ref_d = ref_settled
        for t in (n_settled + 1):T
            dl = d_last[t]
            q_eff = 0.0
            q_tot = 0.0
            for d in 1:d_act
                dm = dow_mult[mod(start_dow + t + d - 2, 7) + 1]
                q_tot += hat_pmf[d] * dm
                d <= dl && (q_eff += hat_pmf[d] * dm)
            end
            qt = clamp(q_eff / max(q_tot, 1e-4), 0.04, 1.0)
            raw_m = C_obs[t] / qt
            r_wt = (qt * qt) / (qt * qt + 0.10)
            wd_off = onset_log_off[mod(start_dow + t - 1, 7) + 1]
            wd_ref = max(0.0, ref_d + wd_off)
            if C_obs[t] < 0.5 && wd_ref >= 2.0
                r_wt *= 0.08
            end
            log_est = r_wt * log1p(raw_m) + (1.0 - r_wt) * wd_ref
            c_mack_dow[t] = max(C_obs[t], expm1(log_est))
            ref_d = 0.70 * ref_d + 0.30 * (log1p(c_mack_dow[t]) - wd_off)
        end
    end

    # 5. Completeness-adaptive log_anchor (with lag-0 outage safeguard)
    tail_len = min(8, T)
    w_sum, v_sum = 0.0, 0.0
    for i in 1:tail_len
        t = T - tail_len + i
        qt = q_obs[t]
        rec = 0.45 + 0.55 * ((i - 1) / max(tail_len - 1, 1))
        w = rec * (0.20 + 0.80 * (qt * qt))
        if C_obs[t] < 0.5 && ref_settled >= 2.0
            w *= 0.08
        end
        w_sum += w
        v_sum += w * log1p(c_mack_dow[t])
    end
    log_anchor = v_sum / max(w_sum, 1e-6)

    return (
        c_obs = C_obs,
        c_cum = C_cum,
        hat_pmf = hat_pmf,
        q_obs = q_obs,
        c_mack = c_mack,
        c_mack_dow = c_mack_dow,
        diag_log_ratio = diag_log_ratio,
        log_anchor = log_anchor,
        f_step = f_step,
    )
end

"""
    build_nowcast_features(tri::ReportingTriangle2D; include_diag::Bool=false)

Transform any [`ReportingTriangle2D`](@ref) into column-major, scale-equivariant tensors
(`x_cell (13, 14, 32)`, `x_row (12, 32)`, `obs_mask (14, 32)`, `valid_d (14,)`, `c_obs`,
`c_mack`, `c_mack_dow`, `q_obs`, `log_anchor`) with zero future leakage.
"""
function build_nowcast_features(tri::ReportingTriangle2D; include_diag::Bool = false)
    T_in, d_act = size(tri.n_obs)
    N_use = zeros(Float64, T_CTX_NC, d_act)
    if T_in >= T_CTX_NC
        N_use .= @view tri.n_obs[(T_in - T_CTX_NC + 1):T_in, :]
        dow0 = mod(tri.start_dow + (T_in - T_CTX_NC), 7)
        valid_t_start = 1
    else
        pad = T_CTX_NC - T_in
        N_use[(pad + 1):T_CTX_NC, :] .= tri.n_obs
        dow0 = mod(tri.start_dow - pad, 7)
        valid_t_start = pad + 1
    end

    for t in 1:T_CTX_NC, d in 1:d_act
        if t + d - 1 > T_CTX_NC
            N_use[t, d] = 0.0
        end
    end

    mk = compute_causal_triangle_mack(N_use, d_act; is_daily = tri.is_daily, start_dow = dow0)
    anc = mk.log_anchor
    C_obs, C_cum = mk.c_obs, mk.c_cum
    hat_pmf, q_obs = mk.hat_pmf, mk.q_obs
    c_mack, c_mack_dow = mk.c_mack, mk.c_mack_dow
    diag_lr = include_diag ? mk.diag_log_ratio : zeros(Float64, T_CTX_NC)

    x_cell = zeros(Float32, N_CELL_FEATS, D_MAX_NC, T_CTX_NC)
    x_row = zeros(Float32, N_ROW_FEATS, T_CTX_NC)
    obs_mask = zeros(Float32, D_MAX_NC, T_CTX_NC)
    valid_d = zeros(Float32, D_MAX_NC)
    valid_d[1:d_act] .= 1.0f0

    for t in 1:T_CTX_NC
        is_vt = t >= valid_t_start ? 1.0 : 0.0
        ref_ang = tri.is_daily ? 2.0 * pi * mod(dow0 + t - 1, 7) / 7.0 : 0.0
        ref_s = tri.is_daily ? sin(ref_ang) : 0.0
        ref_c = tri.is_daily ? cos(ref_ang) : 0.0

        x_row[1, t]  = Float32(clamp(log1p(C_obs[t]) - anc, -6.0, 6.0) * is_vt)
        x_row[2, t]  = Float32(clamp(log1p(c_mack[t]) - anc, -6.0, 6.0) * is_vt)
        x_row[3, t]  = Float32(clamp(log1p(c_mack_dow[t]) - anc, -6.0, 6.0) * is_vt)
        x_row[4, t]  = Float32(q_obs[t])
        x_row[5, t]  = Float32((t - T_CTX_NC) / max(d_act, 1))
        x_row[6, t]  = t > T_CTX_NC - d_act + 1 ? 1.0f0 : 0.0f0
        x_row[7, t]  = (C_obs[t] < 0.5 && anc >= 2.0 && is_vt > 0.5) ? 1.0f0 : 0.0f0
        x_row[8, t]  = Float32(diag_lr[t] * is_vt)
        x_row[9, t]  = Float32(clamp(anc / 10.0, 0.0, 1.5))
        x_row[10, t] = tri.is_daily ? 1.0f0 : 0.0f0
        x_row[11, t] = Float32(ref_s)
        x_row[12, t] = Float32(ref_c)

        for d in 1:d_act
            r = t + d - 1
            is_obs = (r <= T_CTX_NC) && (t >= valid_t_start)
            rep_ang = tri.is_daily ? 2.0 * pi * mod(dow0 + r - 1, 7) / 7.0 : 0.0
            rep_s = tri.is_daily ? sin(rep_ang) : 0.0
            rep_c = tri.is_daily ? cos(rep_ang) : 0.0

            x_cell[5, d, t]  = 1.0f0
            x_cell[6, d, t]  = Float32((d - 1) / max(d_act - 1, 1))
            x_cell[7, d, t]  = Float32(hat_pmf[d])
            x_cell[10, d, t] = Float32(ref_s)
            x_cell[11, d, t] = Float32(ref_c)
            x_cell[12, d, t] = Float32(rep_s)
            x_cell[13, d, t] = Float32(rep_c)

            if is_obs
                obs_mask[d, t] = 1.0f0
                n_val = N_use[t, d]
                exp_val = max(c_mack_dow[t] * hat_pmf[d], 0.0)
                x_cell[1, d, t] = Float32(clamp(log1p(n_val) - anc, -6.0, 6.0))
                x_cell[2, d, t] = Float32(clamp(log1p(C_cum[t, d]) - anc, -6.0, 6.0))
                x_cell[3, d, t] = Float32(n_val / max(C_obs[t], 1.0))
                x_cell[4, d, t] = 1.0f0
                x_cell[8, d, t] = Float32(clamp(log1p(n_val) - log1p(exp_val), -4.0, 4.0))
                x_cell[9, d, t] = Float32(diag_lr[r])
            end
        end
    end

    return (
        x_cell = x_cell,
        x_row = x_row,
        obs_mask = obs_mask,
        valid_d = valid_d,
        c_obs = Float32.(C_obs),
        c_mack = Float32.(c_mack),
        c_mack_dow = Float32.(c_mack_dow),
        q_obs = Float32.(q_obs),
        log_anchor = Float32(anc),
        d_act = d_act,
        is_daily = tri.is_daily ? 1.0f0 : 0.0f0,
    )
end

"""
    simulate_nowcast_dataset(n_samples::Int=512;
                             dynamics_priors=default_dynamics_priors(),
                             reporting_prior=CompositionalReportingPrior(),
                             daily_prob::Float64=0.45,
                             include_diag::Bool=false,
                             seed::Int=2026) -> NowcastDataset

Generate `n_samples` 100%-synthetic reporting triangles by randomly composing any collection of
[`AbstractDynamicsPrior`](@ref)s (including [`CustomDynamicsPrior`](@ref)) with any
[`AbstractReportingPrior`](@ref).
"""
function simulate_nowcast_dataset(
    n_samples::Int = 512;
    dynamics_priors::AbstractVector{<:AbstractDynamicsPrior} = default_dynamics_priors(),
    reporting_prior::AbstractReportingPrior = CompositionalReportingPrior(),
    daily_prob::Float64 = 0.45,
    include_diag::Bool = false,
    seed::Int = 2026,
)
    isempty(dynamics_priors) && throw(ArgumentError("dynamics_priors cannot be empty"))
    rng = MersenneTwister(seed)

    X_cell = zeros(Float32, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, n_samples)
    X_row = zeros(Float32, N_ROW_FEATS, T_CTX_NC, n_samples)
    Om = zeros(Float32, D_MAX_NC, T_CTX_NC, n_samples)
    Vd = zeros(Float32, D_MAX_NC, n_samples)
    Y_tf = zeros(Float32, 5, T_CTX_NC, n_samples)
    Y_tr = zeros(Float32, T_CTX_NC, n_samples)
    C_obs = zeros(Float32, T_CTX_NC, n_samples)
    C_mk = zeros(Float32, T_CTX_NC, n_samples)
    C_mkd = zeros(Float32, T_CTX_NC, n_samples)
    Q_obs = zeros(Float32, T_CTX_NC, n_samples)
    Log_a = zeros(Float32, n_samples)
    D_act = zeros(Int, n_samples)
    Is_d = zeros(Float32, n_samples)
    P_tgt = zeros(Float32, 3, T_CTX_NC, n_samples)

    for i in 1:n_samples
        is_daily = rand(rng) < daily_prob
        if is_daily
            ud = rand(rng)
            d_act = ud < 0.20 ? 10 : (ud < 0.45 ? 12 : 14)
            scale = exp(log(12.0) + rand(rng) * (log(8000.0) - log(12.0)))
            sdow = rand(rng, 0:6)
        else
            ud = rand(rng)
            d_act = ud < 0.35 ? 4 : (ud < 0.75 ? 5 : (ud < 0.90 ? 6 : 8))
            scale = exp(log(8.0) + rand(rng) * (log(35000.0) - log(8.0)))
            sdow = 0
        end

        dp = dynamics_priors[rand(rng, 1:length(dynamics_priors))]
        y_raw = sample_incidence(dp, rng, T_CTX_NC + 4, scale, is_daily)
        N_full, meta = apply_reporting_prior(reporting_prior, rng, y_raw, d_act; is_daily = is_daily, start_dow = sdow)

        N_win = copy(@view N_full[(end - T_CTX_NC + 1):end, :])
        y_win = copy(@view meta.y_settled[(end - T_CTX_NC + 1):end])
        drift_win = copy(@view meta.delay_drift[(end - T_CTX_NC + 1):end])
        out_win = copy(@view meta.outage_rep[(end - T_CTX_NC + 1):end])

        tri = ReportingTriangle2D(N_win; is_daily = is_daily, start_dow = mod(sdow + 4, 7))
        f = build_nowcast_features(tri; include_diag = include_diag)
        anc = Float64(f.log_anchor)
        c_obs_i = Float64.(f.c_obs)
        y_rem = max.(y_win .- c_obs_i, 0.0)

        X_cell[:, :, :, i] .= f.x_cell
        X_row[:, :, i] .= f.x_row
        Om[:, :, i] .= f.obs_mask
        Vd[:, i] .= f.valid_d
        Y_tr[:, i] .= Float32.(y_win)
        C_obs[:, i] .= f.c_obs
        C_mk[:, i] .= f.c_mack
        C_mkd[:, i] .= f.c_mack_dow
        Q_obs[:, i] .= f.q_obs
        Log_a[i] = f.log_anchor
        D_act[i] = d_act
        Is_d[i] = f.is_daily

        ly = log1p.(y_win)
        for t in 1:T_CTX_NC
            ly_p = t == 1 ? ly[1] : ly[t - 1]
            Y_tf[1, t, i] = Float32(clamp(ly[t] - anc, -6.0, 6.0))
            Y_tf[2, t, i] = Float32(clamp(log1p(y_rem[t]) - anc, -6.0, 6.0))
            Y_tf[3, t, i] = Float32(clamp(ly[t] - ly_p, -3.0, 3.0))
            Y_tf[4, t, i] = y_win[t] >= 1.0 ? 1.0f0 : 0.0f0
            Y_tf[5, t, i] = Float32(clamp(log1p(c_obs_i[t]) - ly[t], -5.0, 0.5))

            P_tgt[1, t, i] = Y_tf[1, t, i]
            P_tgt[2, t, i] = Float32(clamp(drift_win[t], -1.5, 1.5))
            P_tgt[3, t, i] = out_win[t]
        end
    end

    return NowcastDataset(X_cell, X_row, Om, Vd, Y_tf, Y_tr, C_obs, C_mk, C_mkd, Q_obs, Log_a, D_act, Is_d, P_tgt)
end

# ==============================================================================
# 5. 2D Axial Triangle `NowcastJEPA` & Monotonicity-Preserving `NowcastReadout`
# ==============================================================================

function _masked_mha(m::MultiHeadAttentionLux, x_q, x_kv, key_valid_mask, ps, st)
    # x_q: (D, Lq, B), x_kv: (D, Lk, B), key_valid_mask: (Lk, B) in {0, 1}
    D, Lq, B = size(x_q)
    _, Lk, _ = size(x_kv)
    H = m.n_heads
    dh = div(D, H)

    q, st_q = m.q_proj(x_q, ps.q_proj, st.q_proj)
    k, st_k = m.k_proj(x_kv, ps.k_proj, st.k_proj)
    v, st_v = m.v_proj(x_kv, ps.v_proj, st.v_proj)

    q4 = reshape(permutedims(reshape(q, dh, H, Lq, B), (1, 3, 2, 4)), dh, Lq, H * B)
    k4 = reshape(permutedims(reshape(k, dh, H, Lk, B), (1, 3, 2, 4)), dh, Lk, H * B)
    v4 = reshape(permutedims(reshape(v, dh, H, Lk, B), (1, 3, 2, 4)), dh, Lk, H * B)

    scale = Float32(1.0 / sqrt(Float64(dh)))
    scores = NNlib.batched_mul(permutedims(k4, (2, 1, 3)), q4) .* scale  # (Lk, Lq, H*B)
    if !isnothing(key_valid_mask)
        km = repeat(reshape(ifelse.(key_valid_mask .< 0.5f0, -1.0f9, 0.0f0), Lk, 1, 1, B), 1, 1, H, 1)
        scores = scores .+ reshape(km, Lk, 1, H * B)
    end
    attn = NNlib.softmax(scores; dims = 1)
    ctx4 = NNlib.batched_mul(v4, attn)
    ctx = reshape(permutedims(reshape(ctx4, dh, Lq, H, B), (1, 3, 2, 4)), D, Lq, B)
    out, st_o = m.out_proj(ctx, ps.out_proj, st.out_proj)
    return out, (q_proj = st_q, k_proj = st_k, v_proj = st_v, out_proj = st_o)
end

"""
    AxialTriangleBlockLux(d_cell, n_heads; dropout=0.1f0)

Pre-LayerNorm 2D Axial attention block alternating masked delay-axis self-attention over `D_max`
and causal reference-time self-attention over `T_ctx` (100% Zygote-safe).
"""
struct AxialTriangleBlockLux{ND,AD,D1,NT,AT,D2,NF,FF} <: LuxCore.AbstractLuxContainerLayer{(:norm_d, :attn_d, :drop1, :norm_t, :attn_t, :drop2, :norm_ff, :ffn)}
    norm_d::ND
    attn_d::AD
    drop1::D1
    norm_t::NT
    attn_t::AT
    drop2::D2
    norm_ff::NF
    ffn::FF
end

function AxialTriangleBlockLux(d_cell::Int = 48, n_heads::Int = 4; dropout::Float32 = 0.1f0)
    return AxialTriangleBlockLux(
        LayerNorm((d_cell,); dims = 1),
        MultiHeadAttentionLux(d_cell, n_heads; causal = false),
        Dropout(dropout),
        LayerNorm((d_cell,); dims = 1),
        MultiHeadAttentionLux(d_cell, n_heads; causal = true),
        Dropout(dropout),
        LayerNorm((d_cell,); dims = 1),
        Chain(Dense(d_cell => 2 * d_cell, gelu_erf), Dropout(dropout), Dense(2 * d_cell => d_cell), Dropout(dropout)),
    )
end

function (b::AxialTriangleBlockLux)((h, valid_d), ps, st)
    # h: (C, D, T, B), valid_d: (D, B)
    C, D, T, B = size(h)
    # 1. Delay-axis masked attention over D for every (t, b)
    hd_n, st_nd = b.norm_d(h, ps.norm_d, st.norm_d)
    hd_3 = reshape(hd_n, C, D, T * B)
    vd_tb = reshape(repeat(reshape(valid_d, D, 1, B), 1, T, 1), D, T * B)
    ad, st_ad = _masked_mha(b.attn_d, hd_3, hd_3, vd_tb, ps.attn_d, st.attn_d)
    ad_d, st_d1 = b.drop1(reshape(ad, C, D, T, B), ps.drop1, st.drop1)
    h1 = h .+ ad_d

    # 2. Causal reference-time attention over T for every (d, b)
    ht_n, st_nt = b.norm_t(h1, ps.norm_t, st.norm_t)
    ht_3 = reshape(permutedims(ht_n, (1, 3, 2, 4)), C, T, D * B)
    at, st_at = b.attn_t((ht_3, ht_3), ps.attn_t, st.attn_t)
    at_4 = permutedims(reshape(at, C, T, D, B), (1, 3, 2, 4))
    at_d, st_d2 = b.drop2(at_4, ps.drop2, st.drop2)
    h2 = h1 .+ at_d

    # 3. Pointwise FFN
    hf_n, st_nf = b.norm_ff(h2, ps.norm_ff, st.norm_ff)
    ff, st_ff = b.ffn(hf_n, ps.ffn, st.ffn)
    h3 = h2 .+ ff
    return h3, (norm_d = st_nd, attn_d = st_ad, drop1 = st_d1, norm_t = st_nt, attn_t = st_at, drop2 = st_d2, norm_ff = st_nf, ffn = st_ff)
end

"""
    NowcastJEPA(; d_cell=48, d_model=96, d_latent_u=16, n_heads=4, dropout=0.1f0)

2D Axial Reporting-Triangle JEPA world-model backbone pretrained to predict the latent state of
the completed lower-right triangle from strictly causal upper-left observations.
"""
struct NowcastJEPA{CI,A1,A2,CP,RF,T1,T2,ON,TE,PR,PO,UB,UE,VP,PP} <: LuxCore.AbstractLuxContainerLayer{(
    :cell_in, :axial1, :axial2, :cell_pool_score, :row_fuse, :temp1, :temp2, :out_norm,
    :target_enc, :prior_net, :post_net, :u_proj_base, :u_proj_edge, :vis_pred, :phys_probe,
)}
    d_cell::Int
    d_model::Int
    d_latent_u::Int
    cell_in::CI
    axial1::A1
    axial2::A2
    cell_pool_score::CP
    row_fuse::RF
    temp1::T1
    temp2::T2
    out_norm::ON
    target_enc::TE
    prior_net::PR
    post_net::PO
    u_proj_base::UB
    u_proj_edge::UE
    vis_pred::VP
    phys_probe::PP
end

function NowcastJEPA(; d_cell::Int = 48, d_model::Int = 96, d_latent_u::Int = 16, n_heads::Int = 4, dropout::Float32 = 0.1f0)
    return NowcastJEPA(
        d_cell, d_model, d_latent_u,
        Chain(Dense(N_CELL_FEATS => d_cell), LayerNorm((d_cell,); dims = 1), gelu_erf, Dense(d_cell => d_cell)),
        AxialTriangleBlockLux(d_cell, n_heads; dropout = dropout),
        AxialTriangleBlockLux(d_cell, n_heads; dropout = dropout),
        Dense(d_cell => 1),
        Chain(Dense(2 * d_cell + N_ROW_FEATS => d_model), LayerNorm((d_model,); dims = 1), gelu_erf, Dense(d_model => d_model)),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = true, dropout = dropout),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = true, dropout = dropout),
        LayerNorm((d_model,); dims = 1),
        Chain(Dense(5 => d_model), LayerNorm((d_model,); dims = 1), gelu_erf, Dense(d_model => d_model), LayerNorm((d_model,); dims = 1)),
        Chain(Dense(3 * d_model => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(4 * d_model => d_model, gelu_erf), Dense(d_model => 2 * d_latent_u)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_latent_u => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_model => d_model, gelu_erf), Dense(d_model => d_model)),
        Chain(Dense(d_model => div(d_model, 2), gelu_erf), Dense(div(d_model, 2) => 3)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::NowcastJEPA)
    return (
        cell_in = LuxCore.initialparameters(rng, m.cell_in),
        axial1 = LuxCore.initialparameters(rng, m.axial1),
        axial2 = LuxCore.initialparameters(rng, m.axial2),
        cell_pool_score = LuxCore.initialparameters(rng, m.cell_pool_score),
        row_fuse = LuxCore.initialparameters(rng, m.row_fuse),
        temp1 = LuxCore.initialparameters(rng, m.temp1),
        temp2 = LuxCore.initialparameters(rng, m.temp2),
        out_norm = LuxCore.initialparameters(rng, m.out_norm),
        target_enc = LuxCore.initialparameters(rng, m.target_enc),
        prior_net = LuxCore.initialparameters(rng, m.prior_net),
        post_net = LuxCore.initialparameters(rng, m.post_net),
        u_proj_base = LuxCore.initialparameters(rng, m.u_proj_base),
        u_proj_edge = LuxCore.initialparameters(rng, m.u_proj_edge),
        vis_pred = LuxCore.initialparameters(rng, m.vis_pred),
        phys_probe = LuxCore.initialparameters(rng, m.phys_probe),
        pos_t = randn(rng, Float32, m.d_cell, 1, T_CTX_NC, 1) .* 0.02f0,
        pos_d = randn(rng, Float32, m.d_cell, D_MAX_NC, 1, 1) .* 0.02f0,
        row_pos = randn(rng, Float32, m.d_model, T_CTX_NC, 1) .* 0.02f0,
        edge_scale = Float32.(range(0.25f0, 1.45f0; length = T_NOW_WIN)),
    )
end

function encode_nowcast_context(
    m::NowcastJEPA,
    x_cell::Array{Float32,4},   # (13, D, T, B)
    x_row::Array{Float32,3},    # (12, T, B)
    obs_mask::Array{Float32,3}, # (D, T, B)
    valid_d::Matrix{Float32},   # (D, B)
    ps, st,
)
    _, D, T, B = size(x_cell)
    hc0, st_ci = m.cell_in(x_cell, ps.cell_in, st.cell_in)
    hc0 = hc0 .+ ps.pos_t .+ ps.pos_d
    hc1, st_a1 = m.axial1((hc0, valid_d), ps.axial1, st.axial1)
    hc2, st_a2 = m.axial2((hc1, valid_d), ps.axial2, st.axial2)

    # Observed-cell attention pooling + valid-delay mean pooling
    sc_raw, st_cp = m.cell_pool_score(hc2, ps.cell_pool_score, st.cell_pool_score)  # (1, D, T, B)
    om4 = reshape(obs_mask, 1, D, T, B)
    sc_masked = ifelse.(om4 .< 0.5f0, -1.0f9, sc_raw)
    w_obs = NNlib.softmax(sc_masked; dims = 2) .* om4
    w_obs = w_obs ./ max.(sum(w_obs; dims = 2), 1.0f-6)
    pool_obs = dropdims(sum(hc2 .* w_obs; dims = 2); dims = 2)  # (d_cell, T, B)

    vm4 = reshape(valid_d, 1, D, 1, B)
    pool_all = dropdims(sum(hc2 .* vm4; dims = 2) ./ max.(sum(vm4; dims = 2), 1.0f0); dims = 2)

    hr0, st_rf = m.row_fuse(cat(pool_obs, pool_all, x_row; dims = 1), ps.row_fuse, st.row_fuse)
    hr = hr0 .+ ps.row_pos
    z_mid, st_t1 = m.temp1(hr, ps.temp1, st.temp1)
    z_t2, st_t2 = m.temp2(z_mid, ps.temp2, st.temp2)
    z_ctx, st_on = m.out_norm(z_t2, ps.out_norm, st.out_norm)

    st_new = merge(st, (cell_in = st_ci, axial1 = st_a1, axial2 = st_a2, cell_pool_score = st_cp,
                        row_fuse = st_rf, temp1 = st_t1, temp2 = st_t2, out_norm = st_on))
    return z_ctx, z_mid, st_new
end

function encode_nowcast_and_prior(m::NowcastJEPA, x_cell, x_row, obs_mask, valid_d, ps, st)
    z_ctx, _, st = encode_nowcast_context(m, x_cell, x_row, obs_mask, valid_d, ps, st)
    p_in = vcat(
        z_ctx[:, end, :],
        dropdims(mean(z_ctx; dims = 2); dims = 2),
        dropdims(mean(z_ctx[:, (end - T_NOW_WIN + 1):end, :]; dims = 2); dims = 2),
    )
    p_out, st_pr = m.prior_net(p_in, ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)
    return z_ctx, mu_p, logvar_p, merge(st, (prior_net = st_pr,))
end

function modulate_nowcast_window(m::NowcastJEPA, z_ctx::Array{Float32,3}, u::Matrix{Float32}, ps, st)
    z_win = z_ctx[:, (end - T_NOW_WIN + 1):end, :]  # (D, H, B)
    du_b, st_ub = m.u_proj_base(u, ps.u_proj_base, st.u_proj_base)
    du_e, st_ue = m.u_proj_edge(u, ps.u_proj_edge, st.u_proj_edge)
    hs = reshape(NNlib.softplus.(ps.edge_scale), 1, T_NOW_WIN, 1)
    B = size(u, 2)
    z_mod = z_win .+ 0.35f0 .* reshape(du_b, m.d_model, 1, B) .+ hs .* reshape(du_e, m.d_model, 1, B)
    return z_mod, merge(st, (u_proj_base = st_ub, u_proj_edge = st_ue))
end

function modulate_nowcast_paths(m::NowcastJEPA, z_ctx::Array{Float32,3}, u_paths::Array{Float32,3}, ps, st)
    # u_paths: (d_u, M, B) -> returns (D, H, M, B)
    _, M, B = size(u_paths)
    z_win = z_ctx[:, (end - T_NOW_WIN + 1):end, :]
    uf = reshape(u_paths, m.d_latent_u, M * B)
    du_b, st_ub = m.u_proj_base(uf, ps.u_proj_base, st.u_proj_base)
    du_e, st_ue = m.u_proj_edge(uf, ps.u_proj_edge, st.u_proj_edge)
    hs = reshape(NNlib.softplus.(ps.edge_scale), 1, T_NOW_WIN, 1, 1)
    hp = reshape(z_win, m.d_model, T_NOW_WIN, 1, B) .+
         0.35f0 .* reshape(du_b, m.d_model, 1, M, B) .+
         hs .* reshape(du_e, m.d_model, 1, M, B)
    return hp, merge(st, (u_proj_base = st_ub, u_proj_edge = st_ue))
end

"""
    NowcastReadout(; d_model=96, hidden=128)

Frozen-backbone, monotonicity-preserving probabilistic readout predicting non-negative remaining
unreported counts `R_t = Y_t - C_obs_t >= 0` around the causal Empirical-Bayes Mack-DoW baseline
with learned weekly/daily AR(1) correlation and Student-t heavy-tailed innovations.
"""
struct NowcastReadout{N,MH,SH,PH} <: LuxCore.AbstractLuxContainerLayer{(:net, :mean_head, :scale_head, :pos_head)}
    d_model::Int
    net::N
    mean_head::MH
    scale_head::SH
    pos_head::PH
end

function NowcastReadout(; d_model::Int = 96, hidden::Int = 128)
    in_dim = 3 * d_model + N_ROW_FEATS + 3
    return NowcastReadout(
        d_model,
        Chain(
            Dense(in_dim => hidden), LayerNorm((hidden,); dims = 1), gelu_erf,
            Dense(hidden => hidden), LayerNorm((hidden,); dims = 1), gelu_erf,
        ),
        Dense(hidden => 1),
        Dense(hidden => 1),
        Dense(hidden => 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, r::NowcastReadout)
    return (
        net = LuxCore.initialparameters(rng, r.net),
        mean_head = LuxCore.initialparameters(rng, r.mean_head),
        scale_head = LuxCore.initialparameters(rng, r.scale_head),
        pos_head = LuxCore.initialparameters(rng, r.pos_head),
        rho_logit = Float32[0.35, 0.55],
        df_raw = Float32[0.9, 0.9],
        h_spread_log = zeros(Float32, T_NOW_WIN, 2),
    )
end

get_nc_rho(ps, is_daily::Vector{Float32}) = begin
    rhos = 0.20f0 .+ 0.72f0 .* NNlib.sigmoid.(ps.rho_logit)
    (1.0f0 .- is_daily) .* rhos[1] .+ is_daily .* rhos[2]
end

get_nc_df(ps, is_daily::Vector{Float32}) = begin
    dfs = 3.2f0 .+ NNlib.softplus.(ps.df_raw) .* 4.5f0
    (1.0f0 .- is_daily) .* dfs[1] .+ is_daily .* dfs[2]
end

function _nc_correlated_eps(z_raw::Array{Float32,3}, rho_vec::Vector{Float32}, t_scale::Array{Float32,3})
    # z_raw: (H, M, B)
    H, M, B = size(z_raw)
    rho = reshape(rho_vec, 1, 1, B)
    sd_inn = sqrt.(max.(1.0f0 .- rho .^ 2, 1.0f-4))
    # Exact Zygote-safe lower-triangular AR(1) matrix multiply along H = 14
    lags = ChainRulesCore.ignore_derivatives(() -> Float32[max(t - j, 0) for t in 1:H, j in 1:H])
    c1 = ChainRulesCore.ignore_derivatives(() -> Float32[j == 1 ? 1.0f0 : 0.0f0 for t in 1:H, j in 1:H])
    sub = ChainRulesCore.ignore_derivatives(() -> Float32[(j >= 2 && t >= j) ? 1.0f0 : 0.0f0 for t in 1:H, j in 1:H])
    # A[t, j, b] = rho[b]^(t-j) for j=1, sd_inn[b] * rho[b]^(t-j) for 2<=j<=t, 0 for j>t
    pow_r = reshape(rho_vec, 1, 1, B) .^ reshape(lags, H, H, 1)
    A = pow_r .* (reshape(c1, H, H, 1) .+ reshape(sd_inn, 1, 1, B) .* reshape(sub, H, H, 1))
    eps = NNlib.batched_mul(A, z_raw)
    return eps .* t_scale
end

function forward_nowcast_readout(
    r::NowcastReadout,
    z_ctx::Array{Float32,3},      # (D, T, B)
    h_paths::Array{Float32,4},    # (D, H, M, B)
    x_row::Array{Float32,3},      # (12, T, B)
    c_obs::Matrix{Float32},       # (T, B)
    c_mack_dow::Matrix{Float32},  # (T, B)
    q_obs::Matrix{Float32},       # (T, B)
    log_anchor::Vector{Float32},  # (B,)
    is_daily::Vector{Float32},    # (B,)
    ps, st,
)
    D, H, M, B = size(h_paths)
    z_last = repeat(reshape(z_ctx[:, end, :], D, 1, 1, B), 1, H, M, 1)
    z_mean = repeat(reshape(dropdims(mean(z_ctx; dims = 2); dims = 2), D, 1, 1, B), 1, H, M, 1)
    xr_win = repeat(reshape(x_row[:, (end - H + 1):end, :], N_ROW_FEATS, H, 1, B), 1, 1, M, 1)

    c_obs_w = c_obs[(end - H + 1):end, :]
    c_mk_w = c_mack_dow[(end - H + 1):end, :]
    q_w = q_obs[(end - H + 1):end, :]
    rem_base = max.(c_mk_w .- c_obs_w, 0.0f0)
    log_rem_base = log1p.(rem_base)  # (H, B)
    anc_row = reshape(log_anchor, 1, B)
    log_rem_rel = clamp.(log_rem_base .- anc_row, -6.0f0, 6.0f0)
    log_obs_rel = clamp.(log1p.(c_obs_w) .- anc_row, -6.0f0, 6.0f0)

    feat = cat(
        h_paths, z_last, z_mean, xr_win,
        repeat(reshape(log_rem_rel, 1, H, 1, B), 1, 1, M, 1),
        repeat(reshape(log_obs_rel, 1, H, 1, B), 1, 1, M, 1),
        repeat(reshape(q_w, 1, H, 1, B), 1, 1, M, 1);
        dims = 1,
    )
    hid, st_net = r.net(feat, ps.net, st.net)
    mh_raw, st_mh = r.mean_head(hid, ps.mean_head, st.mean_head)
    sh_raw, st_sh = r.scale_head(hid, ps.scale_head, st.scale_head)
    ph_raw, st_ph = r.pos_head(hid, ps.pos_head, st.pos_head)

    mu_rem = clamp.(reshape(log_rem_base, H, 1, B) .+ dropdims(mh_raw; dims = 1), 0.0f0, 15.0f0)
    sp_m = ps.h_spread_log[:, 1:1] .* reshape(1.0f0 .- is_daily, 1, B) .+
           ps.h_spread_log[:, 2:2] .* reshape(is_daily, 1, B)
    h_mult = reshape(exp.(clamp.(sp_m, -1.2f0, 0.8f0)), H, 1, B)
    sig_rem = (NNlib.softplus.(dropdims(sh_raw; dims = 1)) .* 0.35f0 .+ 0.015f0) .* h_mult
    logit_pos = dropdims(mean(dropdims(ph_raw; dims = 1); dims = 2); dims = 2)  # (H, B)

    st_new = (net = st_net, mean_head = st_mh, scale_head = st_sh, pos_head = st_ph)
    return mu_rem, sig_rem, logit_pos, c_obs_w, st_new
end

# ==============================================================================
# 6. Losses, Two-Stage Training, Inference & Causal Auditing
# ==============================================================================

function _augment_nowcast_inputs(rng::AbstractRNG, xc::Array{Float32,4}, xr::Array{Float32,3}, om::Array{Float32,3})
    xc_a = copy(xc)
    xr_a = copy(xr)
    _, D, T, B = size(xc_a)
    for b in 1:B, t in 1:T
        for f in (1, 2, 3, 8, 9)
            xr_a[f, t, b] += 0.025f0 * randn(rng, Float32)
        end
        for d in 1:D
            om[d, t, b] < 0.5f0 && continue
            for f in (1, 2, 3, 7, 8, 9)
                xc_a[f, d, t, b] += 0.025f0 * randn(rng, Float32)
            end
        end
    end
    return xc_a, xr_a
end

"""
    nowcast_elbo_loss(m::NowcastJEPA, x_cell, x_row, obs_mask, valid_d, y_tfeats, probe_tgt, d_act, eps_u, ps, st; kwargs...)

Stage-1 variational pure-JEPA world-model loss predicting completed lower-right triangle latents
with free-bits KL, Stein LogDet `SACReg`, visible consistency, and physical probes.
"""
function nowcast_elbo_loss(
    m::NowcastJEPA,
    x_cell::Array{Float32,4},
    x_row::Array{Float32,3},
    obs_mask::Array{Float32,3},
    valid_d::Matrix{Float32},
    y_tfeats::Array{Float32,3},
    probe_tgt::Array{Float32,3},
    d_act::Vector{Int},
    eps_u::Matrix{Float32},
    ps, st;
    kl_beta::Float32 = 0.08f0,
    free_bits::Float32 = 0.10f0,
    sacreg_weight::Float32 = 0.80f0,
    vis_weight::Float32 = 0.15f0,
    probe_weight::Float32 = 0.25f0,
)
    B = size(x_cell, 4)
    z_ctx, z_mid, st = encode_nowcast_context(m, x_cell, x_row, obs_mask, valid_d, ps, st)
    z_tgt, st_te = m.target_enc(y_tfeats, ps.target_enc, st.target_enc)
    z_tgt_det = ChainRulesCore.ignore_derivatives(z_tgt)

    z_tgt_win = z_tgt[:, (end - T_NOW_WIN + 1):end, :]
    z_tgt_win_det = z_tgt_det[:, (end - T_NOW_WIN + 1):end, :]
    p_in = vcat(
        z_ctx[:, end, :],
        dropdims(mean(z_ctx; dims = 2); dims = 2),
        dropdims(mean(z_ctx[:, (end - T_NOW_WIN + 1):end, :]; dims = 2); dims = 2),
    )
    p_out, st_pr = m.prior_net(p_in, ps.prior_net, st.prior_net)
    mu_p = p_out[1:m.d_latent_u, :]
    logvar_p = clamp.(p_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    q_in = vcat(p_in, dropdims(mean(z_tgt_win_det; dims = 2); dims = 2))
    q_out, st_po = m.post_net(q_in, ps.post_net, st.post_net)
    mu_q = q_out[1:m.d_latent_u, :]
    logvar_q = clamp.(q_out[(m.d_latent_u + 1):(2 * m.d_latent_u), :], -4.0f0, 1.5f0)

    u_q = mu_q .+ exp.(0.5f0 .* logvar_q) .* eps_u
    z_hat, st = modulate_nowcast_window(m, z_ctx, u_q, ps, st)
    z_mean, st = modulate_nowcast_window(m, z_ctx, mu_p, ps, st)

    w_win = ChainRulesCore.ignore_derivatives() do
        w = zeros(Float32, 1, T_NOW_WIN, B)
        for b in 1:B, h in 1:T_NOW_WIN
            is_tr = h >= (T_NOW_WIN - (d_act[b] - 2)) ? 1.0f0 : 0.0f0
            w[1, h, b] = 0.20f0 + 0.80f0 * is_tr
        end
        w
    end
    w_den = max(sum(w_win) * Float32(m.d_model), 1.0f0)

    function _wsl1(a, b; beta::Float32 = 1.0f0)
        d = abs.(a .- b)
        el = ifelse.(d .< beta, 0.5f0 .* (d .^ 2) ./ beta, d .- 0.5f0 .* beta)
        return sum(el .* w_win) / w_den
    end

    pred_loss = 0.5f0 * _wsl1(z_hat, z_tgt_win_det) + 0.5f0 * _wsl1(z_hat, z_tgt_win) + 0.25f0 * _wsl1(z_mean, z_tgt_win_det)

    kl_dim = 0.5f0 .* (logvar_p .- logvar_q .+ (exp.(logvar_q) .+ (mu_q .- mu_p) .^ 2) ./ exp.(logvar_p) .- 1.0f0)
    kl_loss = mean(max.(kl_dim, free_bits))

    v_pred, st_vp = m.vis_pred(z_mid[:, 1:(end - T_NOW_WIN), :], ps.vis_pred, st.vis_pred)
    vis_loss = _smooth_l1(v_pred, z_tgt_det[:, 1:(end - T_NOW_WIN), :]; beta = 0.2f0)

    sac_loss = _single_logdet_sacreg(reshape(z_tgt_win, m.d_model, T_NOW_WIN * B)) +
               0.50f0 * _single_logdet_sacreg(reshape(z_ctx[:, (end - T_NOW_WIN + 1):end, :], m.d_model, T_NOW_WIN * B))

    p_hat, st_pp = m.phys_probe(z_hat, ps.phys_probe, st.phys_probe)
    pt_win = probe_tgt[:, (end - T_NOW_WIN + 1):end, :]
    d_pr = abs.(p_hat[1:2, :, :] .- pt_win[1:2, :, :])
    el_pr = ifelse.(d_pr .< 0.25f0, 0.5f0 .* (d_pr .^ 2) ./ 0.25f0, d_pr .- 0.125f0)
    p_reg = sum(el_pr .* w_win) / max(sum(w_win) * 2.0f0, 1.0f0)
    p_bce = mean(NNlib.softplus.(p_hat[3:3, :, :]) .- pt_win[3:3, :, :] .* p_hat[3:3, :, :])
    probe_loss = p_reg + 0.35f0 * p_bce

    total = pred_loss + kl_beta * kl_loss + sacreg_weight * sac_loss + vis_weight * vis_loss + probe_weight * probe_loss
    st_new = merge(st, (target_enc = st_te, prior_net = st_pr, post_net = st_po, vis_pred = st_vp, phys_probe = st_pp))
    return total, st_new
end

"""
    nowcast_proper_loss(r::NowcastReadout, mu_rem, sig_rem, logit_pos, c_obs_w, y_true_w,
                        log_anchor, d_act, is_daily, z_raw, t_scale, ps)

Monotonicity-preserving proper scoring loss masked strictly to each triangle's active truncated
window (`QL_23` log + anchor-normalized linear pinball, Energy Score, 11-range Soft-PIT, and
remaining-count presence BCE).
"""
function nowcast_proper_loss(
    r::NowcastReadout,
    mu_rem::Array{Float32,3},     # (H, M, B)
    sig_rem::Array{Float32,3},    # (H, M, B)
    logit_pos::Matrix{Float32},   # (H, B)
    c_obs_w::Matrix{Float32},     # (H, B)
    y_true_w::Matrix{Float32},    # (H, B)
    log_anchor::Vector{Float32},  # (B,)
    d_act::Vector{Int},           # (B,)
    is_daily::Vector{Float32},    # (B,)
    z_raw::Array{Float32,3},      # (H, M, B)
    t_scale::Array{Float32,3},    # (H, M, B)
    ps,
)
    H, M, B = size(mu_rem)
    trunc_mask = ChainRulesCore.ignore_derivatives() do
        tm = zeros(Float32, H, B)
        for b in 1:B, h in 1:H
            if h >= (H - (d_act[b] - 2))
                tm[h, b] = 1.0f0
            end
        end
        tm
    end
    denom_m = max(sum(trunc_mask), 1.0f0)

    rho_vec = get_nc_rho(ps, is_daily)
    eps_corr = _nc_correlated_eps(z_raw, rho_vec, t_scale)
    log_rem_s = clamp.(mu_rem .+ sig_rem .* eps_corr, 0.0f0, 15.0f0)
    y_samp = reshape(c_obs_w, H, 1, B) .+ expm1.(log_rem_s)
    s_log = log1p.(y_samp)
    y_log = log1p.(y_true_w)

    taus = reshape(QL_23_F32, 1, 23, 1)
    q_log = _diff_quantiles_23(s_log)  # (H, 23, B)
    diff_l = reshape(y_log, H, 1, B) .- q_log
    pin_l_hb = dropdims(mean(max.(taus .* diff_l, (taus .- 1.0f0) .* diff_l); dims = 2); dims = 2)
    pin_l = sum(pin_l_hb .* trunc_mask) / denom_m

    anc_cnt = reshape(max.(expm1.(log_anchor), 4.0f0), 1, 1, B)
    s_norm = y_samp ./ anc_cnt
    y_norm = y_true_w ./ reshape(max.(expm1.(log_anchor), 4.0f0), 1, B)
    q_norm = _diff_quantiles_23(s_norm)
    diff_n = reshape(y_norm, H, 1, B) .- q_norm
    pin_n_hb = dropdims(mean(max.(taus .* diff_n, (taus .- 1.0f0) .* diff_n); dims = 2); dims = 2)
    pin_n = sum(pin_n_hb .* trunc_mask) / denom_m

    tm3 = reshape(trunc_mask, H, 1, B)
    s_m = s_log .* tm3
    y_m = reshape(y_log, H, 1, B) .* tm3
    d1 = vec(mean(sqrt.(sum((s_m .- y_m) .^ 2; dims = 1) .+ 1.0f-6); dims = 2))
    s_i = reshape(s_m, H, M, 1, B)
    s_j = reshape(s_m, H, 1, M, B)
    d2 = vec(mean(sqrt.(sum((s_i .- s_j) .^ 2; dims = 1) .+ 1.0f-6); dims = (2, 3)))
    es_scale = sqrt.(max.(vec(sum(trunc_mask; dims = 1)), 1.0f0))
    es_loss = mean((d1 .- 0.5f0 .* d2) ./ es_scale)

    yl_3 = reshape(y_log, H, 1, B)
    lo_q = q_log[:, 1:11, :]
    hi_q = reverse(q_log[:, 13:23, :]; dims = 2)
    soft_in = NNlib.sigmoid.((yl_3 .- lo_q) ./ 0.08f0) .* NNlib.sigmoid.((hi_q .- yl_3) ./ 0.08f0)
    emp_cov = vec(sum(soft_in .* reshape(trunc_mask, H, 1, B); dims = (1, 3))) ./ denom_m
    pit_loss = mean((emp_cov .- (1.0f0 .- SOFT_PIT_ALPHAS)) .^ 2)

    rem_pos = Float32.((y_true_w .- c_obs_w) .>= 0.5f0)
    bce = NNlib.softplus.(logit_pos) .- rem_pos .* logit_pos
    pres_loss = sum(bce .* trunc_mask) / denom_m

    return pin_l + 0.35f0 * pin_n + 0.16f0 * es_loss + 0.45f0 * pit_loss + 0.12f0 * pres_loss
end

function _sample_nc_t_scale(rng::AbstractRNG, dfs::Vector{Float32}, half::Int)
    B = length(dfs)
    ts = Array{Float32,3}(undef, T_NOW_WIN, 2 * half, B)
    for b in 1:B
        df = max(Float64(dfs[b]), 2.5)
        gdist = Gamma(0.5 * df, 2.0 / df)
        num = (df - 2.0) / df
        for m in 1:half, h in 1:T_NOW_WIN
            g = max(rand(rng, gdist), 0.15)
            val = Float32(sqrt(num / g))
            ts[h, 2m - 1, b] = val
            ts[h, 2m, b] = val
        end
    end
    return ts
end

"""
    fit_nowcast_jepa(ds::NowcastDataset; config::NowcastConfig=NowcastConfig()) -> NowcastJEPAModel

Train a universal 2D Axial [`NowcastJEPA`](@ref) + monotonicity-preserving [`NowcastReadout`](@ref)
100% on synthetic compositional reporting triangles in pure Julia (`Lux.jl` + `Zygote.jl`).
"""
function fit_nowcast_jepa(ds::NowcastDataset; config::NowcastConfig = NowcastConfig())
    rng = MersenneTwister(config.seed)
    bb = NowcastJEPA(; d_cell = config.d_cell, d_model = config.d_model, d_latent_u = config.d_latent_u, n_heads = config.n_heads)
    ro = NowcastReadout(; d_model = config.d_model, hidden = config.hidden_readout)
    ps_bb = ComponentArray(LuxCore.initialparameters(rng, bb))
    st_bb = LuxCore.initialstates(rng, bb)
    ps_ro = ComponentArray(LuxCore.initialparameters(rng, ro))
    st_ro = LuxCore.initialstates(rng, ro)

    N_tot = size(ds.x_cell, 4)
    bs = min(config.batch_size, N_tot)

    opt_bb = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_backbone, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_bb = Optimisers.setup(opt_bb, ps_bb)
    hist_bb, hist_ro = Float64[], Float64[]

    # Stage 1: Pure-JEPA Lower-Right Triangle Pretraining
    for ep in 1:config.pretrain_epochs
        lr_cur = config.lr_backbone * Float32(0.5 * (1.0 + cos(pi * (ep - 1) / max(config.pretrain_epochs, 1))))
        Optimisers.adjust!(opt_st_bb; eta = max(lr_cur, 1.0f-5))
        kl_b = config.kl_beta * Float32(min(1.0, ep / 6.0))
        vw = config.vis_weight * Float32(min(1.0, ep / 5.0))
        pw = config.probe_weight * Float32(min(1.0, ep / 5.0))
        perm = randperm(rng, N_tot)
        ep_l = Float64[]
        for s_i in 1:bs:(N_tot - bs + 1)
            idx = perm[s_i:(s_i + bs - 1)]
            xc_b, xr_b = _augment_nowcast_inputs(rng, ds.x_cell[:, :, :, idx], ds.x_row[:, :, idx], ds.obs_mask[:, :, idx])
            om_b = ds.obs_mask[:, :, idx]
            vd_b = ds.valid_d[:, idx]
            yt_b = ds.y_tfeats[:, :, idx]
            pt_b = ds.probe_tgt[:, :, idx]
            da_b = ds.d_act[idx]
            eps_u = randn(rng, Float32, config.d_latent_u, bs)
            (lv, st_bb), back = Zygote.pullback(ps_bb) do p
                nowcast_elbo_loss(bb, xc_b, xr_b, om_b, vd_b, yt_b, pt_b, da_b, eps_u, p, st_bb;
                                  kl_beta = kl_b, free_bits = config.free_bits,
                                  sacreg_weight = config.sacreg_weight, vis_weight = vw, probe_weight = pw)
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_bb, ps_bb = Optimisers.update!(opt_st_bb, ps_bb, gs)
            push!(ep_l, Float64(lv))
        end
        push!(hist_bb, mean(ep_l))
        if config.verbose && (ep == 1 || ep == config.pretrain_epochs || ep % max(1, div(config.pretrain_epochs, 4)) == 0)
            @info "NowcastJEPA Stage 1 (Backbone)" epoch = ep loss = round(hist_bb[end]; digits = 4)
        end
    end

    # Cache frozen backbone latents
    st_bb_eval = LuxCore.testmode(st_bb)
    ZC_all = zeros(Float32, config.d_model, T_CTX_NC, N_tot)
    MUP_all = zeros(Float32, config.d_latent_u, N_tot)
    LVP_all = zeros(Float32, config.d_latent_u, N_tot)
    chunk = min(64, N_tot)
    for s_i in 1:chunk:N_tot
        e_i = min(N_tot, s_i + chunk - 1)
        zc, mup, lvp, _ = encode_nowcast_and_prior(
            bb, ds.x_cell[:, :, :, s_i:e_i], ds.x_row[:, :, s_i:e_i],
            ds.obs_mask[:, :, s_i:e_i], ds.valid_d[:, s_i:e_i], ps_bb, st_bb_eval,
        )
        ZC_all[:, :, s_i:e_i] .= zc
        MUP_all[:, s_i:e_i] .= mup
        LVP_all[:, s_i:e_i] .= lvp
    end

    # Stage 2: Frozen-Backbone Monotonicity-Preserving Readout
    bs_h = min(config.head_batch_size, N_tot)
    half_m = max(2, div(config.n_train_paths, 2))
    opt_ro = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_readout, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_ro = Optimisers.setup(opt_ro, ps_ro)

    for ep in 1:config.head_epochs
        lr_cur = config.lr_readout * Float32(0.5 * (1.0 + cos(pi * (ep - 1) / max(config.head_epochs, 1))))
        Optimisers.adjust!(opt_st_ro; eta = max(lr_cur, 1.0f-5))
        perm = randperm(rng, N_tot)
        ep_l = Float64[]
        for s_i in 1:bs_h:(N_tot - bs_h + 1)
            idx = perm[s_i:(s_i + bs_h - 1)]
            zc = ZC_all[:, :, idx]
            mup = MUP_all[:, idx]
            lvp = LVP_all[:, idx]
            xr = ds.x_row[:, :, idx]
            yt_w = ds.y_true[(end - T_NOW_WIN + 1):end, idx]
            co = ds.c_obs[:, idx]
            cm = ds.c_mack_dow[:, idx]
            qo = ds.q_obs[:, idx]
            la = ds.log_anchor[idx]
            da = ds.d_act[idx]
            id = ds.is_daily[idx]

            eps_u = _interleave_antithetic(randn(rng, Float32, config.d_latent_u, half_m, bs_h))
            u_paths = reshape(mup, config.d_latent_u, 1, bs_h) .+ reshape(exp.(0.5f0 .* lvp), config.d_latent_u, 1, bs_h) .* eps_u
            h_paths, _ = modulate_nowcast_paths(bb, zc, u_paths, ps_bb, st_bb_eval)

            z_raw = _interleave_antithetic(randn(rng, Float32, T_NOW_WIN, half_m, bs_h))
            t_sc = _sample_nc_t_scale(rng, get_nc_df(ps_ro, id), half_m)

            (lv, st_ro), back = Zygote.pullback(ps_ro) do p
                mu_r, sg_r, lp_r, c_ow, st_r = forward_nowcast_readout(ro, zc, h_paths, xr, co, cm, qo, la, id, p, st_ro)
                l = nowcast_proper_loss(ro, mu_r, sg_r, lp_r, c_ow, yt_w, la, da, id, z_raw, t_sc, p)
                return l, st_r
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_ro, ps_ro = Optimisers.update!(opt_st_ro, ps_ro, gs)
            push!(ep_l, Float64(lv))
        end
        push!(hist_ro, mean(ep_l))
        if config.verbose && (ep == 1 || ep == config.head_epochs || ep % max(1, div(config.head_epochs, 4)) == 0)
            @info "NowcastJEPA Stage 2 (Readout)" epoch = ep loss = round(hist_ro[end]; digits = 4)
        end
    end

    return NowcastJEPAModel(
        bb, ps_bb, st_bb_eval,
        ro, ps_ro, LuxCore.testmode(st_ro),
        config,
        Dict("backbone_loss" => hist_bb, "readout_loss" => hist_ro),
    )
end

"""
    nowcast(model::NowcastJEPAModel, tri::ReportingTriangle2D; n_samples::Int=200, seed::Int=42) -> NowcastForecast

Generate `n_samples` joint, temporally coherent, monotonicity-preserving (`Y_t >= C_obs_t`)
nowcast trajectories over the active truncated horizon `h = -(d_act - 2) .. 0`.
"""
function nowcast(
    model::NowcastJEPAModel,
    tri::ReportingTriangle2D;
    n_samples::Int = 200,
    seed::Int = 42,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1"))
    rng = MersenneTwister(seed)
    f = build_nowcast_features(tri; include_diag = model.config.include_diag)

    xc4 = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
    xr3 = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
    om3 = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
    vd2 = reshape(f.valid_d, D_MAX_NC, 1)
    co2 = reshape(f.c_obs, T_CTX_NC, 1)
    cm2 = reshape(f.c_mack_dow, T_CTX_NC, 1)
    qo2 = reshape(f.q_obs, T_CTX_NC, 1)
    la1 = Float32[f.log_anchor]
    id1 = Float32[f.is_daily]

    zc, mup, lvp, _ = encode_nowcast_and_prior(model.backbone, xc4, xr3, om3, vd2, model.ps_backbone, model.st_backbone)
    half = max(1, cld(n_samples, 2))
    eps_u = _interleave_antithetic(randn(rng, Float32, model.config.d_latent_u, half, 1))
    u_paths = reshape(mup, model.config.d_latent_u, 1, 1) .+ reshape(exp.(0.5f0 .* lvp), model.config.d_latent_u, 1, 1) .* eps_u
    h_paths, _ = modulate_nowcast_paths(model.backbone, zc, u_paths, model.ps_backbone, model.st_backbone)

    mu_r, sg_r, lp_r, c_ow, _ = forward_nowcast_readout(
        model.readout, zc, h_paths, xr3, co2, cm2, qo2, la1, id1, model.ps_readout, model.st_readout,
    )
    z_raw = _interleave_antithetic(randn(rng, Float32, T_NOW_WIN, half, 1))
    t_sc = _sample_nc_t_scale(rng, get_nc_df(model.ps_readout, id1), half)
    eps_corr = _nc_correlated_eps(z_raw, get_nc_rho(model.ps_readout, id1), t_sc)

    log_rem_s = clamp.(mu_r .+ sg_r .* eps_corr, 0.0f0, 15.0f0)
    rem_s = Float64.(expm1.(log_rem_s[:, 1:n_samples, 1]))  # (T_NOW_WIN, n_samples)
    p_pos = Float64.(NNlib.sigmoid.(lp_r[:, 1]))
    c_obs_w = Float64.(c_ow[:, 1])

    for h in 1:T_NOW_WIN
        if p_pos[h] < 0.995
            n_zero = round(Int, (1.0 - max(p_pos[h], 0.005)) * n_samples)
            if n_zero > 0
                ord = sortperm(@view rem_s[h, :])
                rem_s[h, ord[1:n_zero]] .= 0.0
            end
        end
    end

    n_trunc = tri.d_act - 1
    h_start = T_NOW_WIN - n_trunc + 1
    samples = zeros(Float64, n_samples, n_trunc)
    for j in 1:n_trunc
        h = h_start + j - 1
        samples[:, j] .= c_obs_w[h] .+ rem_s[h, :]
    end

    hs = collect(-(n_trunc - 1):0)
    obs_tr = copy(c_obs_w[h_start:T_NOW_WIN])
    mk_tr = Float64.(f.c_mack_dow[(T_CTX_NC - n_trunc + 1):T_CTX_NC])
    hist_set = Float64.(f.c_obs[1:(T_CTX_NC - n_trunc)])
    z_emb = copy(@view zc[:, end, 1])

    return NowcastForecast(tri.location, hs, samples, obs_tr, mk_tr, hist_set, z_emb, tri.is_daily)
end

"""
    audit_nowcast_invariance(model::NowcastJEPAModel, full_triangle::AbstractMatrix{<:Real};
                             is_daily=false, start_dow=0, perturb=99999.0, seed=999) -> Float64

Perturb every unobserved future lower-right cell (`t + d - 1 > T`) of `full_triangle` by `+perturb`
and verify bit-for-bit invariance (`0.0`) of [`nowcast`](@ref).
"""
function audit_nowcast_invariance(
    model::NowcastJEPAModel,
    full_triangle::AbstractMatrix{<:Real};
    is_daily::Bool = false,
    start_dow::Int = 0,
    perturb::Float64 = 99999.0,
    seed::Int = 999,
)
    T, d_act = size(full_triangle)
    mat_a = Float64.(full_triangle)
    mat_b = copy(mat_a)
    for t in 1:T, d in 1:d_act
        if t + d - 1 > T
            mat_b[t, d] += perturb
        end
    end
    tri_a = ReportingTriangle2D(mat_a; is_daily = is_daily, start_dow = start_dow)
    tri_b = ReportingTriangle2D(mat_b; is_daily = is_daily, start_dow = start_dow)
    fa = nowcast(model, tri_a; n_samples = 64, seed = seed)
    fb = nowcast(model, tri_b; n_samples = 64, seed = seed)
    return maximum(abs.(fa.samples .- fb.samples))
end

# ==============================================================================
# 7. Strictly Causal Baselines & Proper Nowcast Evaluation
# ==============================================================================

"""
    baseline_mack_nowcast(tri::ReportingTriangle2D; n_samples::Int=200, seed::Int=42) -> NowcastForecast

Strictly causal Mack chain-ladder nowcast baseline with empirical rolling log-error dispersion.
"""
function baseline_mack_nowcast(tri::ReportingTriangle2D; n_samples::Int = 200, seed::Int = 42)
    rng = MersenneTwister(seed)
    T, d_act = size(tri.n_obs)
    mk = compute_causal_triangle_mack(tri.n_obs, d_act; is_daily = tri.is_daily, start_dow = tri.start_dow)
    n_set = max(1, T - d_act + 1)
    y_set = @view mk.c_obs[1:n_set]
    sig_by_lag = fill(0.25, d_act)
    for d in 1:(d_act - 1)
        qd = max(sum(@view mk.hat_pmf[1:d]), 0.05)
        errs = Float64[]
        for t in 1:n_set
            pred_d = mk.c_cum[t, d] / qd
            if y_set[t] >= 1.0 || pred_d >= 1.0
                push!(errs, log1p(y_set[t]) - log1p(pred_d))
            end
        end
        sig_by_lag[d] = length(errs) >= 4 ? clamp(std(errs; corrected = false), 0.06, 1.25) : (0.35 * (1.0 - qd) + 0.08)
    end

    n_trunc = d_act - 1
    samples = zeros(Float64, n_samples, n_trunc)
    for j in 1:n_trunc
        t = T - n_trunc + j
        dl = T - t + 1
        sd = sig_by_lag[dl]
        raw_pt = mk.c_obs[t] / max(mk.q_obs[t], 0.05)
        mu_l = mk.c_obs[t] > 0.0 ? log1p(raw_pt) : log1p(max(0.15 * mk.c_mack[t], 0.5))
        for m in 1:n_samples
            samples[m, j] = max(mk.c_obs[t], expm1(clamp(mu_l + sd * randn(rng), 0.0, 15.0)))
        end
    end
    hs = collect(-(n_trunc - 1):0)
    return NowcastForecast(
        tri.location, hs, samples,
        copy(@view mk.c_obs[(T - n_trunc + 1):T]),
        copy(@view mk.c_mack_dow[(T - n_trunc + 1):T]),
        copy(@view mk.c_obs[1:(T - n_trunc)]),
        zeros(Float32, 1), tri.is_daily,
    )
end

"""
    baseline_empirical_dow_nowcast(tri::ReportingTriangle2D; n_samples::Int=200, seed::Int=42) -> NowcastForecast

Strictly causal `baselinenowcast`-style empirical-delay + day-of-week + Negative-Binomial
remaining-count nowcaster with method-of-moments dispersion estimated from settled rows.
"""
function baseline_empirical_dow_nowcast(tri::ReportingTriangle2D; n_samples::Int = 200, seed::Int = 42)
    rng = MersenneTwister(seed)
    T, d_act = size(tri.n_obs)
    mk = compute_causal_triangle_mack(tri.n_obs, d_act; is_daily = tri.is_daily, start_dow = tri.start_dow)
    n_set = max(1, T - d_act + 1)
    y_set = @view mk.c_obs[1:n_set]
    k_by_lag = fill(6.0, d_act)
    for d in 1:(d_act - 1)
        qd = max(sum(@view mk.hat_pmf[1:d]), 0.05)
        if n_set >= 5
            ex_acc, m2_acc = 0.0, 0.0
            for t in 1:n_set
                r_obs = max(y_set[t] - mk.c_cum[t, d], 0.0)
                r_hat = max(mk.c_cum[t, d] * (1.0 - qd) / qd, 0.5)
                ex_acc += (r_obs - r_hat)^2 - r_hat
                m2_acc += r_hat^2
            end
            ex_m = ex_acc / n_set
            m2_m = m2_acc / n_set
            k_by_lag[d] = (ex_m > 1e-3 && m2_m > 1.0) ? clamp(m2_m / ex_m, 1.2, 80.0) : 40.0
        end
    end

    n_trunc = d_act - 1
    samples = zeros(Float64, n_samples, n_trunc)
    for j in 1:n_trunc
        t = T - n_trunc + j
        dl = T - t + 1
        rem_mu = max(mk.c_mack_dow[t] - mk.c_obs[t], 0.1)
        k_nb = k_by_lag[dl]
        p_nb = clamp(k_nb / (k_nb + rem_mu), 1e-6, 1.0 - 1e-6)
        nb = NegativeBinomial(k_nb, p_nb)
        for m in 1:n_samples
            samples[m, j] = mk.c_obs[t] + Float64(rand(rng, nb))
        end
    end
    hs = collect(-(n_trunc - 1):0)
    return NowcastForecast(
        tri.location, hs, samples,
        copy(@view mk.c_obs[(T - n_trunc + 1):T]),
        copy(@view mk.c_mack_dow[(T - n_trunc + 1):T]),
        copy(@view mk.c_obs[1:(T - n_trunc)]),
        zeros(Float32, 1), tri.is_daily,
    )
end

"""
    evaluate_nowcast(fc::NowcastForecast, y_true::AbstractVector{<:Real};
                     baseline::Union{Nothing,NowcastForecast}=nothing) -> NowcastScoreSummary

Score a [`NowcastForecast`](@ref) against realized final counts `y_true` (`length == d_act - 1`)
on 23-quantile WIS, edge `h = 0` WIS, `LogWIS`, log-scale multivariate Energy Score, 50%/95%
coverage, and 11-range `MCE_11`.
"""
function evaluate_nowcast(
    fc::NowcastForecast,
    y_true::AbstractVector{<:Real};
    baseline::Union{Nothing,NowcastForecast} = nothing,
)
    H = length(fc.horizons)
    length(y_true) == H || throw(DimensionMismatch("Expected length $H, got $(length(y_true))"))
    yt = Float64.(y_true)

    wis_v, lwis_v, c50_v, c95_v = Float64[], Float64[], Float64[], Float64[]
    s_list = Vector{Vector{Float64}}(undef, H)
    for j in 1:H
        col = vec(@view fc.samples[:, j])
        s_list[j] = col
        sc = score_wis_23(col, yt[j])
        push!(wis_v, sc.wis); push!(lwis_v, sc.log_wis)
        push!(c50_v, sc.cov50); push!(c95_v, sc.cov95)
    end
    es_log = score_energy(log1p.(max.(fc.samples, 0.0)), log1p.(max.(yt, 0.0)))
    mce = compute_mce11(s_list, yt)

    rel_wis, h0_rel_wis = NaN, NaN
    if !isnothing(baseline)
        b_wis = Float64[score_wis_23(vec(@view baseline.samples[:, j]), yt[j]).wis for j in 1:H]
        rel_wis = mean(wis_v) / max(mean(b_wis), 1e-9)
        h0_rel_wis = wis_v[end] / max(b_wis[end], 1e-9)
    end

    return NowcastScoreSummary(
        mean(wis_v), rel_wis, wis_v[end], h0_rel_wis,
        mean(lwis_v), es_log, mean(c50_v), mean(c95_v), mce,
    )
end

function _build_nowcast_components(config::NowcastConfig)
    bb = NowcastJEPA(; d_cell = config.d_cell, d_model = config.d_model, d_latent_u = config.d_latent_u, n_heads = config.n_heads)
    ro = NowcastReadout(; d_model = config.d_model, hidden = config.hidden_readout)
    return bb, ro
end

function save_model(path::AbstractString, model::NowcastJEPAModel)
    mkpath(dirname(abspath(path)))
    jldsave(
        path;
        schema_version = 2,
        model_type = :nowcast_jepa,
        config = model.config,
        ps_backbone = model.ps_backbone,
        st_backbone = model.st_backbone,
        ps_readout = model.ps_readout,
        st_readout = model.st_readout,
        history = model.history,
    )
    return path
end

@recipe function f(fc::NowcastForecast; truth = nothing, show_mack = true, n_hist = 10)
    hs = fc.horizons
    n_tr = length(hs)
    q025 = Float64[quantile(@view(fc.samples[:, j]), 0.025) for j in 1:n_tr]
    q25  = Float64[quantile(@view(fc.samples[:, j]), 0.25)  for j in 1:n_tr]
    q50  = Float64[quantile(@view(fc.samples[:, j]), 0.50)  for j in 1:n_tr]
    q75  = Float64[quantile(@view(fc.samples[:, j]), 0.75)  for j in 1:n_tr]
    q975 = Float64[quantile(@view(fc.samples[:, j]), 0.975) for j in 1:n_tr]

    unit = fc.is_daily ? "days" : "weeks"
    xlabel --> "Horizon ($unit; 0 = today)"
    ylabel --> (fc.is_daily ? "Daily Count" : "Weekly Count")
    title  --> "NowcastJEPA — $(fc.location)"
    legend --> :topleft

    # Recent settled history
    nh = min(n_hist, length(fc.history_settled))
    if nh > 0
        h_hist = collect((hs[1] - nh):(hs[1] - 1))
        @series begin
            seriestype := :path
            linewidth := 1.8
            seriescolor := :gray40
            label := "Settled History"
            h_hist, fc.history_settled[(end - nh + 1):end]
        end
    end

    @series begin
        seriestype := :path
        ribbon := (q50 .- q025, q975 .- q50)
        fillalpha := 0.20
        linealpha := 0.0
        seriescolor := :steelblue
        label := "95% PI"
        hs, q50
    end

    @series begin
        seriestype := :path
        ribbon := (q50 .- q25, q75 .- q50)
        fillalpha := 0.42
        linewidth := 2.2
        seriescolor := :steelblue
        label := "Median & 50% PI"
        hs, q50
    end

    if show_mack
        @series begin
            seriestype := :path
            linewidth := 1.7
            linestyle := :dash
            seriescolor := :darkorange
            label := "Causal Mack-DoW"
            hs, fc.mack_dow
        end
    end

    @series begin
        seriestype := :scatter
        seriescolor := :crimson
        markersize := 4.5
        label := "Observed (as-of)"
        hs, fc.observed_trunc
    end

    if !isnothing(truth)
        @series begin
            seriestype := :path
            linewidth := 2.0
            linestyle := :solid
            seriescolor := :black
            label := "Settled Truth"
            hs, Float64.(truth)
        end
    end
end

# ==============================================================================
# 8. Zero-Label Latent-Surprise Anomaly Gating & Surveillance Pathologies
# ==============================================================================

"""
    LatentSurpriseGateConfig(; kwargs...)

Configuration for strictly causal, zero-label inference-time anomaly gating wrapping a frozen
[`NowcastJEPAModel`](@ref) (Theorems 1–6; `Gated-FullWindow+U` design).

Fields:
  - `w_probe`, `w_diag`, `w_lag0`: combination weights for frozen JEPA probe logit, weekday-stratified
    report-date diagonal shortfall `DiagZ`, and lag-0 shortfall `Lag0Z`.
  - `probe_logit_shift`: additive logit offset before rectification `max(logit + shift, 0)`.
  - `deadzone`: combined-score cutoff below which `g_t = 0` identically (low-false-alarm regime).
  - `midpoint`, `scale`: logistic gate midpoint and temperature for `S_t >= deadzone`.
  - `diag_freeze_z`, `diag_freeze_gate`: thresholds to also impute higher-lag cells on frozen diagonals.
  - `gamma_disp`: Fisher information-loss dispersion inflation multiplier `sqrt(1 + gamma_disp * g^2)`.
  - `gamma_u`: gate-conditioned variational regime-shift latent `u` variance multiplier.
  - `full_window_dispersion`: propagate decaying dispersion across all active horizons (default `true`).
  - `decay_rate`, `decay_floor`: horizon-decay schedule for full-window dispersion propagation.
"""
Base.@kwdef struct LatentSurpriseGateConfig
    w_probe::Float64 = 0.85
    w_diag::Float64 = 0.35
    w_lag0::Float64 = 0.30
    probe_logit_shift::Float64 = 1.5
    deadzone::Float64 = 2.05
    midpoint::Float64 = 2.65
    scale::Float64 = 0.45
    diag_freeze_z::Float64 = 2.0
    diag_freeze_gate::Float64 = 0.35
    gamma_disp::Float64 = 1.45
    gamma_u::Float64 = 1.25
    full_window_dispersion::Bool = true
    decay_rate::Float64 = 0.88
    decay_floor::Float64 = 0.55
end

"""Diagnostic outputs from [`compute_causal_latent_surprise`](@ref)."""
struct LatentSurpriseDiagnostic
    probe_p::Vector{Float64}
    lag0_z::Vector{Float64}
    diag_z::Vector{Float64}
    combined_score::Vector{Float64}
    gate::Vector{Float64}
    lag0_prior_cnt::Vector{Float64}
    diag_prior_cnt::Vector{Float64}
    max_gate_edge::Float64
end

"""
    apply_surveillance_pathology(tri::ReportingTriangle2D, mode::Symbol) -> ReportingTriangle2D

Apply a strictly causal surveillance pathology perturbation to the observed upper-left triangle:
  - `:clean` — unmodified copy
  - `:lag0_drop_50`, `:lag0_drop_75`, `:lag0_drop_90`, `:lag0_drop_100` — silent lag-0 retention drop
    across the trailing 3 reference periods
  - `:holiday_freeze_2` — complete 2-step reporting-office freeze zeroing all cells on the newest
    two report-date diagonals (`r >= T - 1`).
"""
function apply_surveillance_pathology(tri::ReportingTriangle2D, mode::Symbol)
    mat = copy(tri.n_obs)
    T, d_act = size(mat)
    if mode === :clean
        return ReportingTriangle2D(mat; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location, dates = tri.dates)
    elseif mode === :lag0_drop_50 || mode === :lag0_drop_75 || mode === :lag0_drop_90 || mode === :lag0_drop_100
        rho = mode === :lag0_drop_50 ? 0.50 : (mode === :lag0_drop_75 ? 0.25 : (mode === :lag0_drop_90 ? 0.10 : 0.0))
        for t in max(1, T - 2):T
            mat[t, 1] = floor(rho * mat[t, 1])
        end
        return ReportingTriangle2D(mat; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location, dates = tri.dates)
    elseif mode === :holiday_freeze_2
        for t in 1:T, d in 1:d_act
            r = t + d - 1
            if r >= T - 1 && r <= T
                mat[t, d] = 0.0
            end
        end
        return ReportingTriangle2D(mat; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location, dates = tri.dates)
    else
        throw(ArgumentError("Unknown surveillance pathology mode: $mode"))
    end
end

"""
    compute_causal_latent_surprise(model::NowcastJEPAModel, tri::ReportingTriangle2D;
                                   config=LatentSurpriseGateConfig()) -> LatentSurpriseDiagnostic

Compute strictly causal, zero-label anomaly scores combining:
  1. Frozen JEPA Stage-1 physical outage probe probability `probe_p`,
  2. Weekday-stratified lag-0 shortfall z-score `lag0_z`,
  3. Weekday-stratified report-date diagonal shortfall z-score `diag_z`,
and map the combined score through a low-false-alarm thresholded logistic deadzone gate `g_t ∈ [0, 1]`.
"""
function compute_causal_latent_surprise(
    model::NowcastJEPAModel,
    tri::ReportingTriangle2D;
    config::LatentSurpriseGateConfig = LatentSurpriseGateConfig(),
)
    T, d_act = size(tri.n_obs)
    f = build_nowcast_features(tri; include_diag = model.config.include_diag)

    xc4 = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
    xr3 = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
    om3 = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
    vd2 = reshape(f.valid_d, D_MAX_NC, 1)

    zc, mup, _, _ = encode_nowcast_and_prior(model.backbone, xc4, xr3, om3, vd2, model.ps_backbone, model.st_backbone)
    z_mean, _ = modulate_nowcast_window(model.backbone, zc, mup, model.ps_backbone, model.st_backbone)
    p_raw, _ = model.backbone.phys_probe(z_mean, model.ps_backbone.phys_probe, model.st_backbone.phys_probe)
    p_out_win = Float64.(NNlib.sigmoid.(vec(@view p_raw[3, :, 1])))

    probe_p = zeros(Float64, T)
    w_len = min(T, T_NOW_WIN)
    probe_p[(T - w_len + 1):T] .= p_out_win[(T_NOW_WIN - w_len + 1):T_NOW_WIN]

    # Pre-edge reference pool: rows 1..ref_end (strictly excluding trailing 3 rows)
    ref_end = max(1, min(T, max(4, T - 3)))
    log_lag0 = log1p.(max.(tri.n_obs[:, 1], 0.0))
    lag0_z = zeros(Float64, T)
    lag0_prior_cnt = zeros(Float64, T)

    base_pool = @view log_lag0[1:ref_end]
    base_med = median(base_pool)
    base_mad = median(abs.(base_pool .- base_med))
    base_sd = max(1.4826 * base_mad, length(base_pool) >= 2 ? std(base_pool; corrected = false) : 0.35, 0.35)

    for t in 1:T
        if tri.is_daily
            w = mod(tri.start_dow + t - 1, 7)
            vals_w = Float64[log_lag0[tp] for tp in 1:ref_end if mod(tri.start_dow + tp - 1, 7) == w]
            if length(vals_w) >= 2
                mu_w = median(vals_w)
                mad_w = median(abs.(vals_w .- mu_w))
                sd_w = max(1.4826 * mad_w, std(vals_w; corrected = false), 0.35)
            else
                mu_w, sd_w = base_med, base_sd
            end
        else
            sl = @view log_lag0[max(1, ref_end - 5):ref_end]
            mu_w = isempty(sl) ? base_med : median(sl)
            sd_w = max(length(sl) >= 2 ? std(sl; corrected = false) : base_sd, 0.38)
        end
        lag0_prior_cnt[t] = max(0.0, expm1(mu_w))
        lag0_z[t] = mu_w >= 0.70 ? max(0.0, (mu_w - log_lag0[t]) / sd_w) : 0.0
    end

    # Strictly causal weekday-stratified report-date diagonal shortfall
    diag_obs = zeros(Float64, T)
    for t in 1:T, d in 1:d_act
        r = t + d - 1
        if r <= T
            diag_obs[r] += tri.n_obs[t, d]
        end
    end
    log_diag = log1p.(diag_obs)
    diag_z = zeros(Float64, T)
    diag_prior_cnt = zeros(Float64, T)
    d_ref_start = min(d_act + 1, max(1, ref_end - 7))
    d_pool = ref_end >= d_ref_start ? @view(log_diag[d_ref_start:ref_end]) : @view(log_diag[1:ref_end])
    d_med = isempty(d_pool) ? 0.0 : median(d_pool)
    d_sd = max(isempty(d_pool) ? 0.35 : 1.4826 * median(abs.(d_pool .- d_med)), 0.35)

    for r in 1:T
        if tri.is_daily
            w = mod(tri.start_dow + r - 1, 7)
            vw = Float64[log_diag[rp] for rp in d_ref_start:ref_end if mod(tri.start_dow + rp - 1, 7) == w]
            if length(vw) >= 2
                mw = median(vw)
                sw = max(1.4826 * median(abs.(vw .- mw)), std(vw; corrected = false), 0.35)
            else
                mw, sw = d_med, d_sd
            end
        else
            sl = @view log_diag[max(d_ref_start, ref_end - 5):ref_end]
            mw = isempty(sl) ? d_med : median(sl)
            sw = max(length(sl) >= 2 ? std(sl; corrected = false) : d_sd, 0.35)
        end
        diag_prior_cnt[r] = max(0.0, expm1(mw))
        diag_z[r] = mw >= 0.85 ? max(0.0, (mw - log_diag[r]) / sw) : 0.0
    end

    combined_score = zeros(Float64, T)
    gate = zeros(Float64, T)
    for t in 1:T
        pc = clamp(probe_p[t], 1e-4, 1.0 - 1e-4)
        logit_pos = max(0.0, log(pc / (1.0 - pc)) + config.probe_logit_shift)
        s = config.w_probe * logit_pos + config.w_diag * diag_z[t] + config.w_lag0 * lag0_z[t]
        combined_score[t] = s
        gate[t] = s < config.deadzone ? 0.0 : (1.0 / (1.0 + exp(-(s - config.midpoint) / config.scale)))
    end

    max_g = maximum(@view gate[max(1, T - 2):T])
    return LatentSurpriseDiagnostic(probe_p, lag0_z, diag_z, combined_score, gate, lag0_prior_cnt, diag_prior_cnt, max_g)
end

"""
    nowcast_gated(model::NowcastJEPAModel, tri::ReportingTriangle2D;
                  config=LatentSurpriseGateConfig(), n_samples=200, seed=42)
                  -> Tuple{NowcastForecast, LatentSurpriseDiagnostic}

Inference-time zero-label latent-surprise gated nowcasting (`Gated-FullWindow+U`):
  - When `max_gate_edge <= 1e-6`, reproduces [`nowcast`](@ref) identically.
  - When a silent lag-0 outage or report-date freeze is detected:
    1. Convexly imputes suspect newest-diagonal cells toward causal weekday-matched historical priors,
    2. Re-evaluates the frozen JEPA world model with gate-conditioned variational latent `u` scaling
       `sqrt(1 + gamma_u * max_gate_edge^2)`,
    3. Applies decaying full-window Fisher dispersion inflation `sqrt(1 + gamma_disp * g_eff^2)`,
    4. Clamps all output trajectories onto the strictly causal actually received floor `C_obs_rec`.
"""
function nowcast_gated(
    model::NowcastJEPAModel,
    tri::ReportingTriangle2D;
    config::LatentSurpriseGateConfig = LatentSurpriseGateConfig(),
    n_samples::Int = 200,
    seed::Int = 42,
)
    n_samples >= 1 || throw(ArgumentError("n_samples must be >= 1"))
    T, d_act = size(tri.n_obs)
    n_trunc = d_act - 1
    c_obs_rec = Float64[sum(@view tri.n_obs[T - n_trunc + j, 1:(n_trunc - j + 1)]) for j in 1:n_trunc]

    diag = compute_causal_latent_surprise(model, tri; config = config)
    max_g = diag.max_gate_edge
    if max_g <= 1e-6
        return nowcast(model, tri; n_samples = n_samples, seed = seed), diag
    end

    # 1. Strictly causal convex prior imputation
    N_gated = copy(tri.n_obs)
    mk = compute_causal_triangle_mack(tri.n_obs, d_act; is_daily = tri.is_daily, start_dow = tri.start_dow)
    ref_end = max(1, min(T, max(4, T - 3)))
    c_hist_med = median(@view mk.c_mack_dow[max(1, ref_end - 5):ref_end])

    for t in max(1, T - 2):T
        gt = diag.gate[t]
        if gt > 0.0 && diag.lag0_prior_cnt[t] > N_gated[t, 1]
            N_gated[t, 1] = (1.0 - gt) * N_gated[t, 1] + gt * diag.lag0_prior_cnt[t]
        end
    end

    for r in max(1, T - 1):T
        gr = diag.gate[r]
        if gr > config.diag_freeze_gate && diag.diag_z[r] > config.diag_freeze_z
            for d in 2:d_act
                t = r - d + 1
                if 1 <= t <= T
                    n_td_prior = c_hist_med * mk.hat_pmf[d]
                    if n_td_prior > N_gated[t, d]
                        N_gated[t, d] = (1.0 - gr) * N_gated[t, d] + gr * n_td_prior
                    end
                end
            end
        end
    end

    tri_g = ReportingTriangle2D(N_gated; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location, dates = tri.dates)

    # 2. Evaluate frozen world model with gate-conditioned variational latent `u` scaling
    rng = MersenneTwister(seed)
    f = build_nowcast_features(tri_g; include_diag = model.config.include_diag)
    xc4 = reshape(f.x_cell, N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 1)
    xr3 = reshape(f.x_row, N_ROW_FEATS, T_CTX_NC, 1)
    om3 = reshape(f.obs_mask, D_MAX_NC, T_CTX_NC, 1)
    vd2 = reshape(f.valid_d, D_MAX_NC, 1)
    co2 = reshape(f.c_obs, T_CTX_NC, 1)
    cm2 = reshape(f.c_mack_dow, T_CTX_NC, 1)
    qo2 = reshape(f.q_obs, T_CTX_NC, 1)
    la1 = Float32[f.log_anchor]
    id1 = Float32[f.is_daily]

    zc, mup, lvp, _ = encode_nowcast_and_prior(model.backbone, xc4, xr3, om3, vd2, model.ps_backbone, model.st_backbone)
    half = max(1, cld(n_samples, 2))
    eps_u = _interleave_antithetic(randn(rng, Float32, model.config.d_latent_u, half, 1))
    u_scale = Float32(sqrt(1.0 + config.gamma_u * max_g^2))
    u_paths = reshape(mup, model.config.d_latent_u, 1, 1) .+ (u_scale .* reshape(exp.(0.5f0 .* lvp), model.config.d_latent_u, 1, 1)) .* eps_u
    h_paths, _ = modulate_nowcast_paths(model.backbone, zc, u_paths, model.ps_backbone, model.st_backbone)

    mu_r, sg_r, lp_r, c_ow, _ = forward_nowcast_readout(
        model.readout, zc, h_paths, xr3, co2, cm2, qo2, la1, id1, model.ps_readout, model.st_readout,
    )
    z_raw = _interleave_antithetic(randn(rng, Float32, T_NOW_WIN, half, 1))
    t_sc = _sample_nc_t_scale(rng, get_nc_df(model.ps_readout, id1), half)
    eps_corr = _nc_correlated_eps(z_raw, get_nc_rho(model.ps_readout, id1), t_sc)

    log_rem_s = clamp.(mu_r .+ sg_r .* eps_corr, 0.0f0, 15.0f0)
    rem_s = Float64.(expm1.(log_rem_s[:, 1:n_samples, 1]))
    p_pos = Float64.(NNlib.sigmoid.(lp_r[:, 1]))
    c_obs_w = Float64.(c_ow[:, 1])

    for h in 1:T_NOW_WIN
        if p_pos[h] < 0.995
            n_zero = round(Int, (1.0 - max(p_pos[h], 0.005)) * n_samples)
            if n_zero > 0
                ord = sortperm(@view rem_s[h, :])
                rem_s[h, ord[1:n_zero]] .= 0.0
            end
        end
    end

    h_start = T_NOW_WIN - n_trunc + 1
    samples = zeros(Float64, n_samples, n_trunc)
    for j in 1:n_trunc
        h = h_start + j - 1
        samples[:, j] .= c_obs_w[h] .+ rem_s[h, :]
    end

    # 3. Full-window (or trailing-3) Fisher dispersion inflation + received-floor clamping
    g_tr = copy(@view diag.gate[(T - n_trunc + 1):T])
    if config.full_window_dispersion
        for j in 1:n_trunc
            dist_edge = n_trunc - j
            decay = max(config.decay_floor, config.decay_rate^dist_edge)
            g_tr[j] = max(g_tr[j], decay * max_g)
        end
    elseif n_trunc >= 2
        for j in max(1, n_trunc - 2):n_trunc
            g_tr[j] = max(g_tr[j], 0.55 * max_g)
        end
    end

    for j in 1:n_trunc
        inf_j = sqrt(1.0 + config.gamma_disp * g_tr[j]^2)
        ls = log1p.(max.(@view(samples[:, j]), 0.0))
        med = median(ls)
        for m in 1:n_samples
            val = expm1(clamp(med + (ls[m] - med) * inf_j, 0.0, 15.0))
            samples[m, j] = max(val, c_obs_rec[j])
        end
    end

    hs = collect(-(n_trunc - 1):0)
    mk_tr = copy(@view mk.c_mack_dow[(T - n_trunc + 1):T])
    hist_set = copy(@view mk.c_obs[1:(T - n_trunc)])
    z_emb = copy(@view zc[:, end, 1])

    fc = NowcastForecast(tri.location, hs, samples, c_obs_rec, mk_tr, hist_set, z_emb, tri.is_daily)
    return fc, diag
end

"""
    audit_gated_nowcast_invariance(model::NowcastJEPAModel, full_triangle::AbstractMatrix{<:Real};
                                   is_daily=false, start_dow=0, config=LatentSurpriseGateConfig(),
                                   perturb=99999.0, seed=999) -> Float64

Perturb every unobserved future lower-right cell (`t + d - 1 > T`) of `full_triangle` by `+perturb`
and verify bit-for-bit invariance (`0.0`) of [`nowcast_gated`](@ref).
"""
function audit_gated_nowcast_invariance(
    model::NowcastJEPAModel,
    full_triangle::AbstractMatrix{<:Real};
    is_daily::Bool = false,
    start_dow::Int = 0,
    config::LatentSurpriseGateConfig = LatentSurpriseGateConfig(),
    perturb::Float64 = 99999.0,
    seed::Int = 999,
)
    T, d_act = size(full_triangle)
    mat_a = Float64.(full_triangle)
    mat_b = copy(mat_a)
    for t in 1:T, d in 1:d_act
        if t + d - 1 > T
            mat_b[t, d] += perturb
        end
    end
    tri_a = ReportingTriangle2D(mat_a; is_daily = is_daily, start_dow = start_dow)
    tri_b = ReportingTriangle2D(mat_b; is_daily = is_daily, start_dow = start_dow)
    fa, _ = nowcast_gated(model, tri_a; config = config, n_samples = 64, seed = seed)
    fb, _ = nowcast_gated(model, tri_b; config = config, n_samples = 64, seed = seed)
    return maximum(abs.(fa.samples .- fb.samples))
end
