"""Multi-pathogen synthetic hierarchical outbreak tree simulator (100% synthetic, zero real data).

Implements the exact smooth dynamical archetype library validated in Experiments 18–20:
  - Regime 1 (`:filovirus`): diversified asynchronous outbreak waves & sustained plateaus
  - Regime 2 (`:respiratory_shift`): fast short-generation seasonal waves + mid-wave variant R_t jumps
  - Regime 3 (`:endemic_vector`): multi-year harmonic cycles + zero-mean symmetric focal bursts
  - Regime 4 (`:childhood_tsir`, optional; excluded by default via `exclude_childhood = true` per the
    Experiments 19–20 LOPO universal generalization law): discrete-time stochastic TSIR oscillator

Paired randomly per tree with Settled (0-delay), Fast Clean Delay, and Slow Outage-Prone Delay
triangles across 5 orders of magnitude (`18..45,000 cases/wk`).
"""

@inline function _sample_negbin(rng::AbstractRNG, mu::Float64, k::Float64)
    mu <= 1e-8 && return 0.0
    r = max(k, 1e-3)
    p = clamp(r / (r + mu), 1e-6, 1.0 - 1e-6)
    return Float64(rand(rng, NegativeBinomial(r, p)))
end

function _generation_weights(rng::AbstractRNG)
    mean_w = 1.3 + 1.2 * rand(rng)
    shape = 2.5 + 3.0 * rand(rng)
    scale = mean_w / shape
    w = Float64[(x^(shape - 1.0)) * exp(-x / scale) for x in 1.0:4.0]
    return w ./ sum(w)
end

function _eval_weekly_cdf(lag_days::Float64, mu_log::Float64, sd_log::Float64, tail_cap::Float64)
    lag_days < 0.0 && return 0.0
    lag_days >= 55.0 && return 1.0
    s = 0.0
    inv_den = 1.0 / (sd_log * sqrt(2.0))
    for d in 0:6
        t_d = max(lag_days + d + 0.5, 0.5)
        s += 0.5 * (1.0 + erf((log(t_d) - mu_log) * inv_den))
    end
    return clamp((s / 7.0) * tail_cap + (1.0 - tail_cap) * min(lag_days / 55.0, 1.0), 0.02, 1.0)
end

function _sample_dirichlet(rng::AbstractRNG, alphas::Vector{Float64})
    g = Float64[rand(rng, Gamma(a, 1.0)) for a in alphas]
    return g ./ max(sum(g), 1e-9)
end

function _sim_regime_filovirus(rng::AbstractRNG, total_weeks::Int, nat_scale::Float64)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    u_sub = rand(rng)
    sub = u_sub < 0.56 ? 1 : (u_sub < 0.74 ? 2 : (u_sub < 0.88 ? 3 : 4))
    nat_rt = zeros(Float64, total_weeks)

    if sub == 1
        r = -0.025 + 0.05 * rand(rng)
        sig = 0.012 + 0.020 * rand(rng)
        for t in 1:total_weeks
            r = 0.72 * r + sig * randn(rng)
            nat_rt[t] = clamp(r, -0.10, 0.10)
        end
    elseif sub == 2
        pk = rand(rng, div(total_weeks, 4):round(Int, 0.72 * total_weeks))
        mag = 0.08 + 0.16 * rand(rng)
        for t in 1:total_weeks
            nat_rt[t] = (t < pk ? mag : -mag) + 0.03 * randn(rng)
        end
    elseif sub == 3
        r0 = -0.22 + 0.18 * rand(rng)
        for t in 1:total_weeks
            nat_rt[t] = r0 + 0.03 * randn(rng)
        end
    else
        jt = rand(rng, div(total_weeks, 3):(total_weeks - 5))
        r_pre = -0.14 + 0.16 * rand(rng)
        r_post = 0.06 + 0.14 * rand(rng)
        for t in 1:total_weeks
            nat_rt[t] = (t < jt ? r_pre : r_post) + 0.03 * randn(rng)
        end
    end

    prov_shares = _sample_dirichlet(rng, [3.2, 2.2, 0.8, 0.3])
    Y = zeros(Float64, TREE_K, total_weeks)
    cap_y = max(nat_scale * 15.0, 2000.0)

    for (pi_idx, (p_node, z_range)) in enumerate(prov_zones)
        p_scale = nat_scale * prov_shares[pi_idx]
        p_ph = 2.0 * pi * rand(rng)
        p_amp = 0.02 + 0.06 * rand(rng)
        p_per = 14.0 + 14.0 * rand(rng)
        p_rt = Float64[clamp(nat_rt[t] + p_amp * sin(2.0 * pi * t / p_per + p_ph), -0.45, 0.45) for t in 1:total_weeks]
        z_alphas = length(z_range) == 3 ? [2.0, 1.0, 0.45] : [2.0, 1.0]
        z_shares = _sample_dirichlet(rng, z_alphas)

        for (zi, z_node) in enumerate(z_range)
            act_p = zi == 1 ? 0.94 : (zi == 2 ? 0.72 : 0.48)
            rand(rng) > act_p && continue
            gw = _generation_weights(rng)
            disp_k = 4.0 + 18.0 * rand(rng)
            z_sc = max(0.3, p_scale * z_shares[zi])
            y = zeros(Float64, total_weeks)
            z_dev = 0.06 * randn(rng)
            for t in 1:4
                y[t] = _sample_negbin(rng, z_sc * (0.7 + 0.6 * rand(rng)), disp_k)
            end
            imp = rand(rng) * min(0.3, 0.02 * z_sc + 0.10)
            for t in 5:total_weeks
                z_dev = 0.72 * z_dev + 0.055 * randn(rng)
                lam = gw[1] * y[t - 1] + gw[2] * y[t - 2] + gw[3] * y[t - 3] + gw[4] * y[t - 4]
                mu = min(exp(clamp(p_rt[t] + z_dev, -0.55, 0.55)) * lam + imp, cap_y)
                y[t] = _sample_negbin(rng, mu, disp_k)
            end
            Y[z_node, :] .= y
        end
        Y[p_node, :] .= vec(sum(@view(Y[z_range, :]); dims = 1))
    end
    Y[1, :] .= vec(sum(@view(Y[2:5, :]); dims = 1))
    return Y, rand(rng, 0:51)
end

function _sim_regime_respiratory(rng::AbstractRNG, total_weeks::Int, nat_scale::Float64)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    start_wk = rand(rng, 0:51)
    peak_w = 52.0 * rand(rng)
    amp = 0.25 + 0.35 * rand(rng)
    has_jump = rand(rng) < 0.45
    jump_t = rand(rng, div(total_weeks, 3):round(Int, 0.72 * total_weeks))
    jump_mag = has_jump ? (0.20 + 0.35 * rand(rng)) : 0.0

    prov_shares = _sample_dirichlet(rng, [2.8, 2.0, 1.0, 0.4])
    Y = zeros(Float64, TREE_K, total_weeks)
    cap_y = max(nat_scale * 25.0, 4000.0)

    for (pi_idx, (p_node, z_range)) in enumerate(prov_zones)
        p_scale = nat_scale * prov_shares[pi_idx]
        z_alphas = length(z_range) == 3 ? [2.2, 1.0, 0.35] : [2.2, 1.0]
        z_shares = _sample_dirichlet(rng, z_alphas)
        p_lag = 1.8 * randn(rng)

        for (zi, z_node) in enumerate(z_range)
            z_sc = max(0.4, p_scale * z_shares[zi])
            disp_k = 4.0 + 20.0 * rand(rng)
            y = zeros(Float64, total_weeks)
            g1 = 0.68 + 0.18 * rand(rng)
            g2 = (1.0 - g1) * (0.7 + 0.2 * rand(rng))
            g3 = 1.0 - g1 - g2
            for t in 1:3
                y[t] = _sample_negbin(rng, z_sc * (0.4 + 1.2 * rand(rng)), disp_k)
            end
            cum_s = 0.0
            s_cap = z_sc * (12.0 + 23.0 * rand(rng))
            z_noise = 0.0
            for t in 4:total_weeks
                wk = mod(start_wk + t - 1, 52)
                seas_r = amp * cos(2.0 * pi * (wk - peak_w - p_lag) / 52.1775)
                depl = -0.55 * (cum_s / max(s_cap, 1.0))
                j_eff = (has_jump && t >= jump_t) ? jump_mag * exp(-0.18 * (t - jump_t)) : 0.0
                z_noise = 0.65 * z_noise + 0.07 * randn(rng)
                log_rt = clamp(seas_r + depl + j_eff + z_noise, -0.85, 0.85)
                lam = g1 * y[t - 1] + g2 * y[t - 2] + g3 * y[t - 3]
                mu = min(exp(log_rt) * lam + 0.02 * z_sc, cap_y)
                y[t] = _sample_negbin(rng, mu, disp_k)
                cum_s += y[t]
            end
            Y[z_node, :] .= y
        end
        Y[p_node, :] .= vec(sum(@view(Y[z_range, :]); dims = 1))
    end
    Y[1, :] .= vec(sum(@view(Y[2:5, :]); dims = 1))
    return Y, start_wk
end

function _sim_regime_endemic(rng::AbstractRNG, total_weeks::Int, nat_scale::Float64)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    start_wk = rand(rng, 0:51)
    period = 26.0 + 52.0 * rand(rng)
    phi = period * rand(rng)
    amp = 0.15 + 0.30 * rand(rng)

    prov_shares = _sample_dirichlet(rng, [2.5, 1.8, 1.0, 0.5])
    Y = zeros(Float64, TREE_K, total_weeks)
    cap_y = max(nat_scale * 15.0, 3000.0)

    for (pi_idx, (p_node, z_range)) in enumerate(prov_zones)
        p_scale = nat_scale * prov_shares[pi_idx]
        z_alphas = length(z_range) == 3 ? [2.0, 1.0, 0.4] : [2.0, 1.0]
        z_shares = _sample_dirichlet(rng, z_alphas)

        for (zi, z_node) in enumerate(z_range)
            rand(rng) < 0.15 && continue
            z_sc = max(0.3, p_scale * z_shares[zi])
            disp_k = 1.8 + 12.2 * rand(rng)
            y = zeros(Float64, total_weeks)
            gw = _generation_weights(rng)
            for t in 1:4
                y[t] = _sample_negbin(rng, z_sc * (0.4 + 1.2 * rand(rng)), disp_k)
            end
            burst_t = rand(rng) < 0.45 ? rand(rng, 7:(total_weeks - 4)) : -99
            burst_a = (rand(rng) < 0.5 ? -1.0 : 1.0) * (0.18 + 0.27 * rand(rng))
            ar_e = 0.0
            for t in 5:total_weeks
                ar_e = 0.78 * ar_e + 0.065 * randn(rng)
                harm = amp * sin(2.0 * pi * (t + phi) / period)
                b_eff = burst_t > 0 ? burst_a * exp(-0.35 * abs(t - burst_t)) : 0.0
                rev = -0.22 * (log1p(y[t - 1]) - log1p(z_sc))
                log_rt = clamp(harm + b_eff + rev + ar_e, -0.60, 0.60)
                lam = gw[1] * y[t - 1] + gw[2] * y[t - 2] + gw[3] * y[t - 3] + gw[4] * y[t - 4]
                mu = min(exp(log_rt) * lam + 0.02 * z_sc, cap_y)
                y[t] = _sample_negbin(rng, mu, disp_k)
            end
            Y[z_node, :] .= y
        end
        Y[p_node, :] .= vec(sum(@view(Y[z_range, :]); dims = 1))
    end
    Y[1, :] .= vec(sum(@view(Y[2:5, :]); dims = 1))
    return Y, start_wk
end

function _sim_regime_childhood_tsir(rng::AbstractRNG, total_weeks::Int, nat_scale::Float64)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    warm = 150
    T_all = warm + total_weeks
    phi_s = 52.0 * rand(rng)
    amp_s = 0.18 + 0.24 * rand(rng)
    alpha_mix = 0.93 + 0.06 * rand(rng)
    r0_base = 8.0 + 9.5 * rand(rng)

    prov_shares = _sample_dirichlet(rng, [3.0, 2.0, 1.0, 0.5])
    leaf_b = zeros(Float64, TREE_K)
    for (pi_idx, (_, z_range)) in enumerate(prov_zones)
        z_alphas = length(z_range) == 3 ? [2.8, 0.9, 0.22] : [2.8, 0.9]
        zs = _sample_dirichlet(rng, z_alphas)
        for (zi, z_node) in enumerate(z_range)
            leaf_b[z_node] = max(0.35, nat_scale * prov_shares[pi_idx] * zs[zi])
        end
    end

    life_wks = 1600.0 + 1200.0 * rand(rng)
    N_leaf = leaf_b .* life_wks
    S = [N_leaf[k] * ((0.75 + 0.5 * rand(rng)) / r0_base) for k in 1:TREE_K]
    I_cur = [max(0.5, leaf_b[k] * (0.2 + 1.8 * rand(rng))) for k in 1:TREE_K]
    I_prev = copy(I_cur)
    disp_leaf = [4.0 + 21.0 * rand(rng) for _ in 1:TREE_K]
    city_phi = [phi_s + 2.5 * randn(rng) for _ in 1:TREE_K]
    coup = 0.002 + 0.013 * rand(rng)

    Y_all = zeros(Float64, TREE_K, T_all)
    for t in 1:T_all
        tot_I = sum(@view I_cur[6:16])
        I_next = zeros(Float64, TREE_K)
        for z in 6:16
            seas = 1.0 + amp_s * cos(2.0 * pi * (t - city_phi[z]) / 52.1775)
            i_eff = 0.48 * I_cur[z] + 0.52 * I_prev[z]
            imp = coup * (leaf_b[z] / max(nat_scale, 1.0)) * tot_I + 0.03 * (leaf_b[z] / (leaf_b[z] + 5.0))
            mu = min(r0_base * seas * (S[z] / max(N_leaf[z], 1.0)) * ((i_eff + imp)^alpha_mix), 0.65 * S[z] + 1.0)
            y_z = min(_sample_negbin(rng, mu, disp_leaf[z]), S[z])
            I_next[z] = y_z
            S[z] = max(1.0, S[z] - y_z + leaf_b[z])
        end
        I_prev = I_cur
        I_cur = I_next
        Y_all[:, t] .= I_next
    end

    off = rand(rng, (warm - 51):warm)
    Y = copy(@view Y_all[:, off:(off + total_weeks - 1)])
    for (p_node, z_range) in prov_zones
        Y[p_node, :] .= vec(sum(@view(Y[z_range, :]); dims = 1))
    end
    Y[1, :] .= vec(sum(@view(Y[2:5, :]); dims = 1))
    return Y, rand(rng, 0:51)
end

function _apply_reporting_triangle(rng::AbstractRNG, Y::Matrix{Float64}, t_ref::Int, delay_mode::Int)
    c_rel = zeros(Float64, TREE_K, 4, CTX_LEN)
    has_rel = zeros(Float32, 4, CTX_LEN)

    if delay_mode == 1  # Settled (zero reporting delay)
        for k in 1:4
            for pos in 1:CTX_LEN
                w = t_ref - CTX_LEN - 1 + pos
                if w < t_ref - (k - 1)
                    has_rel[k, pos] = 1.0f0
                    c_rel[:, k, pos] .= @view Y[:, w]
                end
            end
        end
        return c_rel, has_rel, fill(28.0, CTX_LEN)
    end

    lag_vec = Float64[7.0 * (CTX_LEN - pos) + 2.0 for pos in 1:CTX_LEN]
    if delay_mode == 2  # Fast Clean Delay
        med_d = 3.0 + 3.5 * rand(rng)
        sig_d = 0.40 + 0.30 * rand(rng)
        outage_prob = 0.03
    else                # Slow Outage-Prone Delay
        med_d = 6.0 + 5.5 * rand(rng)
        sig_d = 0.42 + 0.30 * rand(rng)
        outage_prob = 0.22
    end

    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    for (p_node, z_range) in prov_zones
        strike_m1 = rand(rng) < outage_prob ? (0.25 + 0.55 * rand(rng)) : 0.0
        strike_m2 = rand(rng) < 0.5 * outage_prob ? (0.20 + 0.45 * rand(rng)) : 0.0
        wk_jit = Float64[exp((delay_mode == 3 ? 0.36 : 0.10) * randn(rng)) for _ in 1:CTX_LEN]
        p_mult = 0.82 + 0.40 * rand(rng)

        for z in z_range
            z_med = med_d * p_mult * (0.88 + 0.26 * rand(rng))
            t_cap = 0.95 + 0.05 * rand(rng)
            for pos in 1:CTX_LEN
                w = t_ref - CTX_LEN - 1 + pos
                y_true = round(Int, Y[z, w])
                z_mu_log = log(max(z_med * wk_jit[pos], 0.5))
                cur = y_true
                prev_q = 1.0
                for k in 1:4
                    w >= t_ref - (k - 1) && continue
                    has_rel[k, pos] = 1.0f0
                    lag_d = 7.0 * ((t_ref - k) - w) + 2.0
                    q_k = _eval_weekly_cdf(lag_d, z_mu_log, sig_d, t_cap)
                    if k == 1 && pos == CTX_LEN && strike_m1 > 0.0
                        q_k *= (1.0 - strike_m1)
                    elseif k == 1 && pos == CTX_LEN - 1 && strike_m2 > 0.0
                        q_k *= (1.0 - strike_m2)
                    end
                    q_k = clamp(q_k, 0.02, prev_q)
                    cond_p = clamp(q_k / max(prev_q, 1e-6), 0.01, 0.999)
                    if cur > 0
                        cur = rand(rng, Binomial(cur, cond_p))
                    end
                    c_rel[z, k, pos] = Float64(cur)
                    prev_q = q_k
                end
            end
        end
        for k in 1:4, pos in 1:CTX_LEN
            c_rel[p_node, k, pos] = sum(@view c_rel[z_range, k, pos])
        end
    end
    for k in 1:4, pos in 1:CTX_LEN
        c_rel[1, k, pos] = sum(@view c_rel[2:5, k, pos])
    end
    return c_rel, has_rel, lag_vec
end

"""
    simulate_multipathogen_dataset(n_trees::Int; seed::Int=2026, exclude_childhood::Bool=true) -> SyntheticDataset

Generate `n_trees` coherent 16-node synthetic multi-pathogen hierarchical outbreak trees with
scale-equivariant features, targets, and weekly `R_t` labels (zero real surveillance data).

By default `exclude_childhood = true` uses the 3 smooth generic dynamical archetypes
(`:filovirus`, `:respiratory_shift`, `:endemic_vector`) that proved strongest across 15 real-world
pathogens in Experiments 19–20; set `exclude_childhood = false` to include `:childhood_tsir`.
"""
function simulate_multipathogen_dataset(
    n_trees::Int = 256;
    seed::Int = 2026,
    exclude_childhood::Bool = true,
)
    rng = MersenneTwister(seed)
    total_weeks = 34
    t_ref = 25  # 1-based index of h = 0 (context weeks 9..24; target horizons h = -5..+3 -> 20..28)

    X_uni = zeros(Float32, N_UNI_FEATS, CTX_LEN, TREE_K, n_trees)
    DynS = zeros(Float32, N_DYN_STATS, TREE_K, n_trees)
    Y_tf = zeros(Float32, 4, N_HORIZONS, TREE_K, n_trees)
    Y_tr = zeros(Float32, N_HORIZONS, TREE_K, n_trees)
    Cobs = zeros(Float32, 5, TREE_K, n_trees)
    Cmack = zeros(Float32, 5, TREE_K, n_trees)
    Lagn = zeros(Float32, 5, TREE_K, n_trees)
    Anc = zeros(Float32, TREE_K, n_trees)
    IsD = zeros(Float32, TREE_K, n_trees)
    Rt = zeros(Float32, TREE_K, n_trees)
    Lvs = zeros(Int, TREE_K, n_trees)
    Regs = zeros(Int, n_trees)

    lv_syms = Symbol[l == 1 ? :country : (l == 2 ? :province : :local) for l in TREE_LEVELS]
    loc_names = ["node_$k" for k in 1:TREE_K]

    for ti in 1:n_trees
        u_r = rand(rng)
        reg = if exclude_childhood
            u_r < 0.40 ? 1 : (u_r < 0.75 ? 2 : 3)
        else
            u_r < 0.30 ? 1 : (u_r < 0.50 ? 2 : (u_r < 0.70 ? 3 : 4))
        end
        Regs[ti] = reg

        nat_scale = exp(log(18.0) + (log(45000.0) - log(18.0)) * rand(rng))
        Y, sw = if reg == 1
            _sim_regime_filovirus(rng, total_weeks, nat_scale)
        elseif reg == 2
            _sim_regime_respiratory(rng, total_weeks, nat_scale)
        elseif reg == 3
            _sim_regime_endemic(rng, total_weeks, nat_scale)
        else
            _sim_regime_childhood_tsir(rng, total_weeks, nat_scale)
        end

        u_d = rand(rng)
        delay_mode = u_d < 0.35 ? 1 : (u_d < 0.65 ? 2 : 3)
        c_rel, has_rel, lag_vec = _apply_reporting_triangle(rng, Y, t_ref, delay_mode)
        woy = rand(rng) > 0.40 ? Float64[mod(sw + t_ref - CTX_LEN - 2 + p, 52) for p in 1:CTX_LEN] : nothing

        if rand(rng) < 0.15  # 15% single-node (K=1) dropout augmentation
            for k in 1:TREE_K
                tri_k = SurveillanceTriangle(
                    c_rel[k:k, :, :], has_rel, lag_vec, [loc_names[k]], [lv_syms[k]], [1], 1, woy
                )
                fk = build_universal_features(tri_k)
                X_uni[:, :, k, ti] .= fk.x_uni[:, :, 1]
                DynS[:, k, ti] .= fk.dyn_stats[:, 1]
                Cobs[:, k, ti] .= fk.c_obs_now[:, 1]
                Cmack[:, k, ti] .= fk.c_mack_now[:, 1]
                Lagn[:, k, ti] .= fk.lag_now_norm[:, 1]
                Anc[k, ti] = fk.log_anchor[1]
                IsD[k, ti] = fk.is_delayed[1]
            end
        else
            tri = SurveillanceTriangle(c_rel, has_rel, lag_vec, loc_names, lv_syms, TREE_PARENTS, 1, woy)
            f = build_universal_features(tri)
            X_uni[:, :, :, ti] .= f.x_uni
            DynS[:, :, ti] .= f.dyn_stats
            Cobs[:, :, ti] .= f.c_obs_now
            Cmack[:, :, ti] .= f.c_mack_now
            Lagn[:, :, ti] .= f.lag_now_norm
            Anc[:, ti] .= f.log_anchor
            IsD[:, ti] .= f.is_delayed
        end

        Lvs[:, ti] .= TREE_LEVELS
        for k in 1:TREE_K
            anc_k = Float64(Anc[k, ti])
            for h_i in 1:N_HORIZONS
                w = t_ref - 6 + h_i
                yh = Y[k, w]
                yp = Y[k, w - 1]
                Y_tr[h_i, k, ti] = Float32(yh)
                lyh = log1p(yh)
                lyp = log1p(yp)
                Y_tf[1, h_i, k, ti] = Float32(clamp(lyh - anc_k, -6.0, 6.0))
                Y_tf[2, h_i, k, ti] = Float32(clamp(lyh - lyp, -3.0, 3.0))
                Y_tf[3, h_i, k, ti] = yh > 0.0 ? 1.0f0 : 0.0f0
                Y_tf[4, h_i, k, ti] = h_i <= 5 ? Float32(clamp(log1p(Float64(Cobs[h_i, k, ti])) - lyh, -4.0, 0.5)) : 0.0f0
            end
            lam0 = 0.50 * Y[k, t_ref - 1] + 0.35 * Y[k, t_ref - 2] + 0.15 * Y[k, t_ref - 3]
            Rt[k, ti] = Float32(clamp((Y[k, t_ref] + 0.5) / (lam0 + 0.5), 0.15, 6.5))
        end
    end

    return SyntheticDataset(X_uni, DynS, Y_tf, Y_tr, Cobs, Cmack, Lagn, Anc, IsD, Rt, Lvs, Regs)
end
