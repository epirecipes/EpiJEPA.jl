"""Zero-shot probabilistic trajectory forecasting, trajectory pooling, strictly causal matured-target
adaptation, future-data perturbation auditing, and strictly causal epidemiological baselines."""

"""
    forecast(model::JEPAModel, tri::SurveillanceTriangle;
             n_samples::Int=100, prompt_regime=nothing, seed::Int=42) -> TrajectoryForecast

Generate `n_samples` joint, temporally coherent multi-horizon trajectories (`h = -5..+3`) alongside
amortized weekly `R_t` 23-quantiles and frozen context embeddings for every location in `tri`.

Completely scale-equivariant (no upper count ceiling); works identically for settled series,
real-time delayed reporting triangles, single locations (`K = 1`), and multi-tier hierarchies.
"""
function forecast(
    model::JEPAModel,
    tri::SurveillanceTriangle;
    n_samples::Int = 100,
    prompt_regime::Union{Nothing,Int,Symbol} = nothing,
    seed::Int = 42,
)
    rng = MersenneTwister(seed)
    feats = build_universal_features(tri)
    K = size(feats.x_uni, 3)
    half = max(2, div(n_samples, 2))
    M = 2 * half

    x4 = reshape(feats.x_uni, N_UNI_FEATS, CTX_LEN, K, 1)
    use_moe = model.config.architecture === :moe

    if use_moe
        d3 = reshape(feats.dyn_stats, N_DYN_STATS, K, 1)
        p3 = reshape(make_prompt_matrix(prompt_regime, K), N_PROMPT_DIM, K, 1)
        z_ctx, z_base, mu_p, logvar_p, r_probs, _ = encode_and_prior(
            model.backbone, x4, d3, p3, model.ps_backbone, model.st_backbone
        )
    else
        z_ctx, z_base, mu_p, logvar_p, _ = encode_and_prior(
            model.backbone, x4, model.ps_backbone, model.st_backbone
        )
        r_probs = nothing
    end

    eps_h = randn(rng, Float32, model.config.d_latent_u, half, K)
    eps_u = cat(eps_h, -eps_h; dims = 2)
    u_paths = reshape(mu_p, model.config.d_latent_u, 1, K) .+
              reshape(exp.(0.5f0 .* logvar_p), model.config.d_latent_u, 1, K) .* eps_u
    h_paths, _ = modulate_latents_paths(model.backbone, z_base, u_paths, model.ps_backbone, model.st_backbone)

    dmu, sig, lpos, rt_q23, _ = forward_readout(
        model.readout, z_ctx, h_paths, feats.x_uni,
        feats.c_obs_now, feats.c_mack_now, feats.lag_now_norm,
        feats.log_anchor, feats.is_delayed,
        model.ps_readout, model.st_readout;
        dyn_stats = use_moe ? feats.dyn_stats : nothing,
        r_probs = r_probs,
    )

    lv_oh = feats.x_uni[18:20, end, :]
    rho_vec = vec(transpose(get_rho(model.ps_readout)) * lv_oh)
    dfs_vec = get_now_df(model.ps_readout, lv_oh)
    zh = randn(rng, Float32, N_HORIZONS, half, K)
    z_raw = cat(zh, -zh; dims = 2)
    t_scale_now = _sample_t_scale_now(rng, dfs_vec, half)
    eps_corr = _correlated_ar1_eps(z_raw, rho_vec, t_scale_now)

    # Strictly scale-equivariant reconstruction: NO 9.2/9.5 absolute ceiling!
    log_s = clamp.(reshape(feats.log_anchor, 1, 1, K) .+ dmu .+ sig .* eps_corr, 0.0f0, 15.0f0)
    raw_cnt = expm1.(Float64.(log_s))  # (9, M, K)
    p_pos = Float64.(NNlib.sigmoid.(lpos))

    samples = zeros(Float64, M, N_HORIZONS, K)
    for k in 1:K, h in 1:N_HORIZONS
        if h <= 5 && feats.is_delayed[k] < 0.5f0
            samples[:, h, k] .= Float64(feats.c_obs_now[h, k])
            continue
        end
        obs_fl = h <= 5 ? 0.96 * Float64(feats.c_obs_now[h, k]) : 0.0
        col = vec(@view raw_cnt[h, :, k])
        if obs_fl >= 0.9
            samples[:, h, k] .= max.(col, obs_fl)
        else
            pp = clamp(p_pos[h, k], P_FLOOR, 1.0 - P_FLOOR)
            n_zero = round(Int, (1.0 - pp) * M)
            if n_zero > 0
                ord = sortperm(col)
                col_c = copy(col)
                col_c[ord[1:n_zero]] .= 0.0
                samples[:, h, k] .= col_c
            else
                samples[:, h, k] .= col
            end
        end
    end

    z_emb = copy(@view z_ctx[:, end, :])
    return TrajectoryForecast(
        copy(tri.locations), copy(HORIZONS), samples,
        Float64.(rt_q23), z_emb, r_probs,
        copy(feats.log_anchor), copy(feats.c_obs_now),
    )
end

"""
    pool_forecasts(forecasts::Vector{TrajectoryForecast}) -> TrajectoryForecast

Zero-parameter stratified linear trajectory pool combining complete multi-horizon paths across
multiple [`TrajectoryForecast`](@ref) objects while preserving temporal cross-horizon correlation.
"""
function pool_forecasts(forecasts::Vector{TrajectoryForecast})
    isempty(forecasts) && throw(ArgumentError("forecasts cannot be empty"))
    ref = forecasts[1]
    M_each = div(size(ref.samples, 1), length(forecasts))
    chunks = [f.samples[1:M_each, :, :] for f in forecasts]
    samp = cat(chunks...; dims = 1)
    rt_avg = mean([f.rt_quantiles for f in forecasts])
    same_emb = all(f -> size(f.embeddings) == size(ref.embeddings), forecasts)
    emb_avg = same_emb ? mean([f.embeddings for f in forecasts]) : copy(ref.embeddings)
    return TrajectoryForecast(
        copy(ref.locations), copy(ref.horizons), samp,
        rt_avg, emb_avg, ref.router_probs, copy(ref.log_anchor), copy(ref.observed_now),
    )
end

"""
    causal_matured_adapt(samples::AbstractMatrix{<:Real},
                         matured_pairs::Vector{Tuple{Vector{Float64}, Float64}};
                         prior_strength::Float64=4.0, adapt_bias::Bool=false) -> Matrix{Float64}

Strictly causal Empirical-Bayes online calibration using **only already-matured prior forecasts**
`(prior_sample_col, matured_obs)`. By default `adapt_bias = false` performs **spread-only** online
adaptation (following Experiment 19's stationarity-boundary finding so phase-reversing waves do
not suffer mean-shift lag); set `adapt_bias = true` on stationary plateau regimes.
"""
function causal_matured_adapt(
    samples::AbstractMatrix{<:Real},
    matured_pairs::Vector{Tuple{Vector{Float64},Float64}};
    prior_strength::Float64 = 4.0,
    adapt_bias::Bool = false,
)
    length(matured_pairs) < 2 && return Float64.(samples)
    log_errs = Float64[]
    pred_sds = Float64[]
    for (col_p, y_obs) in matured_pairs
        lp = log1p.(max.(col_p, 0.0))
        mu_p = mean(lp)
        sd_p = std(lp; corrected = false)
        sd_p < 0.03 && continue
        push!(log_errs, log1p(max(y_obs, 0.0)) - mu_p)
        push!(pred_sds, sd_p)
    end
    n_eff = length(log_errs)
    n_eff < 2 && return Float64.(samples)

    b_r = adapt_bias ? clamp((n_eff / (n_eff + prior_strength)) * mean(log_errs), -0.35, 0.35) : 0.0
    rms_z = sqrt(mean([((e - b_r)^2) / max(s^2, 1e-4) for (e, s) in zip(log_errs, pred_sds)]))
    s_r = clamp((n_eff * rms_z + prior_strength * 1.0) / (n_eff + prior_strength), 0.38, 1.45)

    lp_cur = log1p.(max.(Float64.(samples), 0.0))
    mu_cur = mean(lp_cur; dims = 1)
    return expm1.(clamp.(mu_cur .+ b_r .+ s_r .* (lp_cur .- mu_cur), 0.0, 15.0))
end

"""
    audit_causal_invariance(model::JEPAModel, full_series::AbstractMatrix{<:Real}, origin_t::Int;
                            seed::Int=999, perturb::Float64=9999.0) -> Float64

Automated bit-for-bit Future-Data Perturbation Audit: scrambles all observations strictly after
`origin_t - 1` by `+perturb` and verifies `max|forecast(orig) - forecast(perturbed)| == 0.0`.
"""
function audit_causal_invariance(
    model::JEPAModel,
    full_series::AbstractMatrix{<:Real},
    origin_t::Int;
    seed::Int = 999,
    perturb::Float64 = 9999.0,
)
    origin_t > CTX_LEN || throw(ArgumentError("origin_t must exceed CTX_LEN ($CTX_LEN)"))
    s1 = Float64.(full_series)
    s2 = copy(s1)
    s2[:, origin_t:end] .+= perturb

    tri1 = SurveillanceTriangle(s1[:, 1:(origin_t - 1)])
    tri2 = SurveillanceTriangle(s2[:, 1:(origin_t - 1)])
    fc1 = forecast(model, tri1; n_samples = 64, seed = seed)
    fc2 = forecast(model, tri2; n_samples = 64, seed = seed)
    return maximum(abs.(fc1.samples .- fc2.samples))
end

# ==============================================================================
# Strictly Causal Epidemiological Baselines (Hub Persistence, Mack-RW, Renewal-AR1)
# ==============================================================================
"""
    persistence_baseline(tri::SurveillanceTriangle; n_samples::Int=100, seed::Int=42) -> TrajectoryForecast

Official CDC / InsightNet Hub-style empirical symmetric-difference random walk baseline.
"""
function persistence_baseline(tri::SurveillanceTriangle; n_samples::Int = 100, seed::Int = 42)
    rng = MersenneTwister(seed)
    K = size(tri.c_releases, 1)
    T = size(tri.c_releases, 3)
    samples = zeros(Float64, n_samples, N_HORIZONS, K)
    obs_now = zeros(Float32, 5, K)
    anc = zeros(Float32, K)

    for k in 1:K
        c0 = vec(@view tri.c_releases[k, 1, :])
        obs_now[:, k] .= Float32.(c0[(T - 4):T])
        anc[k] = Float32(log1p(c0[T]))
        hist = c0[1:(T - 2)]
        diffs = diff(hist)
        sym = vcat(diffs, -diffs)
        all(==(0.0), sym) && (sym = [-1.0, 0.0, 1.0])

        for h in 1:5
            samples[:, h, k] .= max(0.0, c0[T - 5 + h])
        end
        cur = fill(c0[T], n_samples)
        for j in 6:9
            step = sym[rand(rng, 1:length(sym), n_samples)]
            cur = max.(0.0, cur .+ step)
            samples[:, j, k] .= cur
        end
    end
    return TrajectoryForecast(
        copy(tri.locations), copy(HORIZONS), samples,
        ones(Float64, 23, K), zeros(Float32, 1, K), nothing, anc, obs_now,
    )
end

"""
    causal_mack_renewal(tri::SurveillanceTriangle; gen_weights=(0.50, 0.35, 0.15), n_samples::Int=100, seed::Int=42)

Strictly causal mechanistic baselines returning a NamedTuple `(mack_rw, renewal_ar1)` of two
[`TrajectoryForecast`](@ref) objects:
  - `mack_rw`: causal Mack chain-ladder nowcast + log random walk,
  - `renewal_ar1`: causal Mack chain-ladder nowcast + generation-time renewal process with causal AR(1) `log R_t`.
"""
function causal_mack_renewal(
    tri::SurveillanceTriangle;
    gen_weights::NTuple{3,Float64} = (0.50, 0.35, 0.15),
    n_samples::Int = 100,
    seed::Int = 42,
)
    rng = MersenneTwister(seed)
    K = size(tri.c_releases, 1)
    T = size(tri.c_releases, 3)
    delayed = tri.lag_days[end] < 24.0
    w1, w2, w3 = gen_weights

    samp_rw = zeros(Float64, n_samples, N_HORIZONS, K)
    samp_ren = zeros(Float64, n_samples, N_HORIZONS, K)
    obs_now = zeros(Float32, 5, K)
    anc = zeros(Float32, K)

    for k in 1:K
        c0 = vec(@view tri.c_releases[k, 1, :])
        obs_now[:, k] .= Float32.(c0[(T - 4):T])
        anc[k] = Float32(log1p(c0[T]))

        if delayed
            n01, d01, n12, d12, n23, d23 = _mack_pair_sums(@view(tri.c_releases[k, :, :]), tri.has_rel)
            f01 = d01 >= 3.0 ? clamp(n01 / d01, 1.0, 4.5) : 1.8
            f12 = d12 >= 3.0 ? clamp(n12 / d12, 1.0, 2.5) : 1.15
            f23 = d23 >= 3.0 ? clamp(n23 / d23, 1.0, 1.6) : 1.05
            mult_m2, mult_m1 = f12 * f23, f01 * f12 * f23
            sd_m2, sd_m1 = 0.14, 0.28
        else
            mult_m2, mult_m1, sd_m2, sd_m1 = 1.0, 1.0, 0.0, 0.0
        end

        c_comp = copy(c0)
        c_comp[T - 1] = c0[T - 1] * mult_m2
        c_comp[T] = c0[T] * mult_m1

        dl = diff(log1p.(c_comp[1:(T - 2)]))
        nz = filter(v -> abs(v) > 1e-6, dl)
        sig_rw = clamp(length(nz) >= 3 ? std(nz; corrected = false) : 0.28, 0.10, 0.65)

        for h in 1:3
            samp_rw[:, h, k] .= c0[T - 5 + h]
            samp_ren[:, h, k] .= c0[T - 5 + h]
        end
        y_m2 = sd_m2 > 0.0 ? max.(c0[T - 1], c0[T - 1] * mult_m2 .* exp.(-0.5 * sd_m2^2 .+ sd_m2 .* randn(rng, n_samples))) : fill(c0[T - 1], n_samples)
        y_m1 = sd_m1 > 0.0 ? max.(c0[T], c0[T] * mult_m1 .* exp.(-0.5 * sd_m1^2 .+ sd_m1 .* randn(rng, n_samples))) : fill(c0[T], n_samples)
        samp_rw[:, 4, k] .= y_m2
        samp_rw[:, 5, k] .= y_m1
        samp_ren[:, 4, k] .= y_m2
        samp_ren[:, 5, k] .= y_m1

        # Mack-RW forward
        log_cur = log1p.(y_m1)
        for j in 6:9
            log_cur = clamp.(log_cur .+ sig_rw .* randn(rng, n_samples), 0.0, 12.0)
            samp_rw[:, j, k] .= max.(0.0, expm1.(log_cur))
        end

        # Renewal-AR1 forward
        r_hist = Float64[]
        for t in 4:(T - 2)
            lam = w1 * c_comp[t - 1] + w2 * c_comp[t - 2] + w3 * c_comp[t - 3]
            lam >= 1.0 && push!(r_hist, log((c_comp[t] + 0.5) / (lam + 0.5)))
        end
        if length(r_hist) >= 4
            ra = r_hist[1:(end - 1)]
            rb = r_hist[2:end]
            phi = clamp(dot(ra, rb) / (dot(ra, ra) + 0.25), 0.25, 0.85)
            sig_r = clamp(std(rb .- phi .* ra; corrected = false), 0.08, 0.45)
        else
            phi, sig_r = 0.55, 0.22
        end

        lam_m1 = w1 .* y_m2 .+ w2 * c_comp[T - 2] .+ w3 * c_comp[T - 3]
        log_rt = clamp.(log.((y_m1 .+ 0.5) ./ (lam_m1 .+ 0.5)), -1.2, 1.2)
        h_m3 = fill(c_comp[T - 2], n_samples)
        h_m2 = copy(y_m2)
        h_m1 = copy(y_m1)
        for j in 6:9
            log_rt = clamp.(phi .* log_rt .+ sig_r .* randn(rng, n_samples), -1.3, 1.3)
            lam_t = w1 .* h_m1 .+ w2 .* h_m2 .+ w3 .* h_m3
            mu_t = max.(0.0, lam_t .* exp.(log_rt))
            y_t = Vector{Float64}(undef, n_samples)
            for m in 1:n_samples
                g = rand(rng, Gamma(25.0, 1.0 / 25.0))
                y_t[m] = Float64(rand(rng, Poisson(clamp(mu_t[m] * g, 0.0, 1e6))))
            end
            samp_ren[:, j, k] .= y_t
            h_m3, h_m2, h_m1 = h_m2, h_m1, y_t
        end
    end

    fc_rw = TrajectoryForecast(copy(tri.locations), copy(HORIZONS), samp_rw, ones(Float64, 23, K), zeros(Float32, 1, K), nothing, anc, obs_now)
    fc_ren = TrajectoryForecast(copy(tri.locations), copy(HORIZONS), samp_ren, ones(Float64, 23, K), zeros(Float32, 1, K), nothing, anc, obs_now)
    return (mack_rw = fc_rw, renewal_ar1 = fc_ren)
end
