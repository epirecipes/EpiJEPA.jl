"""Multi-pathogen paired counterfactual intervention simulator and 5-disruption operational stress harness.

Implements Experiment 21's mechanistic susceptible-depletion hierarchical outbreak simulator with
common-random-number (CRN) coupled counterfactual branches (`:none`, `:contact`, `:vax`, `:focal`,
and held-out OOD `:combined = contact + vax`) and five unseen zero-retraining operational reporting
disruptions (`:backlog`, `:holiday_gap`, `:weekly_batch`, `:region_dropout`, `:ascert_step`).
"""

@inline function _sample_negbin_crn(u_unif::Float64, mu::Float64, k::Float64)
    mu <= 1e-8 && return 0.0
    r = max(k, 1e-3)
    p = r / (r + mu)
    u = clamp(u_unif, 1e-9, 1.0 - 1e-9)
    return Float64(quantile(NegativeBinomial(r, p), u))
end

function _simulate_action_tree(
    rng::AbstractRNG,
    nat_scale::Float64,
    regime::Int;
    include_combined::Bool = false,
)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    total_ctx = 24
    n_fc = 4
    n_branches = include_combined ? 5 : 4

    start_wk = rand(rng, 0:51)
    prov_shares = _sample_dirichlet(rng, [3.0, 2.1, 1.0, 0.45])
    s_frac0_nat = 0.38 + 0.54 * rand(rng)
    cap_y = max(nat_scale * 20.0, 3000.0)

    nat_drive = zeros(Float64, total_ctx + n_fc)
    if regime == 1  # Filovirus / wave + plateau
        u_sub = rand(rng)
        sub = u_sub < 0.45 ? 1 : (u_sub < 0.80 ? 2 : 3)
        if sub == 1
            r = -0.02 + 0.08 * rand(rng)
            for t in 1:(total_ctx + n_fc)
                r = 0.78 * r + 0.025 * randn(rng)
                nat_drive[t] = clamp(r, -0.18, 0.22)
            end
        elseif sub == 2
            pk = rand(rng, 15:27)
            mag = 0.10 + 0.16 * rand(rng)
            for t in 1:(total_ctx + n_fc)
                nat_drive[t] = (t < pk ? mag : -0.75 * mag) + 0.025 * randn(rng)
            end
        else
            jt = rand(rng, 15:23)
            r_pre = -0.10 + 0.14 * rand(rng)
            r_post = 0.08 + 0.16 * rand(rng)
            for t in 1:(total_ctx + n_fc)
                nat_drive[t] = (t < jt ? r_pre : r_post) + 0.025 * randn(rng)
            end
        end
    elseif regime == 2  # Fast respiratory seasonal + optional variant jump
        peak_w = 52.0 * rand(rng)
        amp = 0.22 + 0.30 * rand(rng)
        has_jump = rand(rng) < 0.40
        jt = rand(rng, 13:23)
        jmag = has_jump ? (0.18 + 0.24 * rand(rng)) : 0.0
        for t in 1:(total_ctx + n_fc)
            wk = mod(start_wk + t - 1, 52)
            seas = amp * cos(2.0 * pi * (wk - peak_w) / 52.1775)
            je = (has_jump && t >= jt) ? jmag * exp(-0.20 * (t - jt)) : 0.0
            nat_drive[t] = clamp(seas + je + 0.03 * randn(rng), -0.65, 0.65)
        end
    else  # Endemic-epidemic harmonic
        per = 26.0 + 46.0 * rand(rng)
        phi = per * rand(rng)
        amp = 0.14 + 0.22 * rand(rng)
        for t in 1:(total_ctx + n_fc)
            nat_drive[t] = clamp(amp * sin(2.0 * pi * (t - 1 + phi) / per) + 0.035 * randn(rng), -0.50, 0.50)
        end
    end

    # Optional pre-origin historical intervention episode (45% of trees)
    act_hist_full = zeros(Float32, ACT_DIM, total_ctx)
    if rand(rng) < 0.45
        t_st = rand(rng, 11:20)
        t_en = min(total_ctx, t_st + rand(rng, 3:7) - 1)
        hk = rand(rng, 1:3)
        val = hk == 1 ? Float32(0.20 + 0.30 * rand(rng)) : (hk == 2 ? Float32(0.02 + 0.06 * rand(rng)) : Float32(0.30 + 0.30 * rand(rng)))
        act_hist_full[hk, t_st:t_en] .= val
        act_hist_full[4, t_st:t_en] .= 1.0f0
    end

    # Per-leaf parameters & state
    Y_hist = zeros(Float64, TREE_K, total_ctx)
    S_cur = zeros(Float64, TREE_K)
    N_pop = zeros(Float64, TREE_K)
    z_dev = zeros(Float64, TREE_K)

    p_map = zeros(Int, TREE_K)
    disp_k = zeros(Float64, TREE_K)
    gws = zeros(Float64, 4, TREE_K)
    wane = zeros(Float64, TREE_K)
    imp = zeros(Float64, TREE_K)
    p_ph = zeros(Float64, TREE_K)
    p_amp = zeros(Float64, TREE_K)
    p_per = zeros(Float64, TREE_K)

    for (pi_idx, (p_node, z_range)) in enumerate(prov_zones)
        p_scale = nat_scale * prov_shares[pi_idx]
        z_alphas = length(z_range) == 3 ? [2.2, 1.0, 0.42] : [2.2, 1.0]
        z_shares = _sample_dirichlet(rng, z_alphas)
        ph = 2.0 * pi * rand(rng)
        pa = 0.02 + 0.05 * rand(rng)
        pp = 16.0 + 16.0 * rand(rng)
        for (zi, z) in enumerate(z_range)
            p_map[z] = p_node
            z_sc = max(0.5, p_scale * z_shares[zi])
            disp_k[z] = 5.0 + 19.0 * rand(rng)
            if regime == 2
                g1 = 0.66 + 0.18 * rand(rng)
                g2 = (1.0 - g1) * (0.65 + 0.20 * rand(rng))
                gws[:, z] .= (g1, g2, 1.0 - g1 - g2, 0.0)
            else
                gws[:, z] .= _generation_weights(rng)
            end
            n_z = max(z_sc * (16.0 + 26.0 * rand(rng)), 40.0)
            s_z = n_z * clamp(s_frac0_nat * (0.80 + 0.40 * rand(rng)), 0.25, 0.96)
            N_pop[z] = n_z
            wane[z] = 0.002 + 0.013 * rand(rng)
            imp[z] = rand(rng) * min(0.3, 0.015 * z_sc + 0.08)
            p_ph[z], p_amp[z], p_per[z] = ph, pa, pp
            for t in 1:4
                Y_hist[z, t] = _sample_negbin_crn(rand(rng), z_sc * (0.65 + 0.70 * rand(rng)), disp_k[z])
                s_z = max(1.0, s_z - Y_hist[z, t])
            end
            S_cur[z] = s_z
            z_dev[z] = 0.05 * randn(rng)
        end
    end
    for t in 1:4
        for (p_node, z_range) in prov_zones
            Y_hist[p_node, t] = sum(@view Y_hist[z_range, t])
        end
        Y_hist[1, t] = sum(@view Y_hist[2:5, t])
    end

    # Record true week-by-week node-specific historical exposure (no retrospective hotspot overwrite)
    act_hist_nodes = zeros(Float32, ACT_DIM, total_ctx, TREE_K)

    # Roll history t = 5..24
    for t in 5:total_ctx
        prov_tots = Float64[sum(@view Y_hist[z_range, max(1, t - 2):(t - 1)]) for (_, z_range) in prov_zones]
        hot_p = prov_zones[argmax(prov_tots)][1]
        hot_z = prov_zones[hot_p - 1][2]
        a_c, a_v, a_f = Float64(act_hist_full[1, t]), Float64(act_hist_full[2, t]), Float64(act_hist_full[3, t])
        for k in 1:TREE_K
            act_hist_nodes[:, t, k] .= @view act_hist_full[:, t]
            if !(k == 1 || k == hot_p || (k in hot_z))
                act_hist_nodes[3, t, k] = 0.0f0
            end
        end
        for (p_node, z_range) in prov_zones
            for z in z_range
                a_v > 0.0 && (S_cur[z] = max(1.0, S_cur[z] * (1.0 - a_v)))
                S_cur[z] = min(N_pop[z], S_cur[z] + wane[z] * (N_pop[z] - S_cur[z]))
                s_ratio = S_cur[z] / max(N_pop[z] * s_frac0_nat, 1.0)
                z_dev[z] = 0.72 * z_dev[z] + 0.045 * randn(rng)
                p_loc = p_amp[z] * sin(2.0 * pi * (t - 1) / p_per[z] + p_ph[z])
                base_rt = exp(clamp(nat_drive[t] + p_loc + z_dev[z], -0.65, 0.65)) * clamp(s_ratio, 0.15, 1.45)
                c_mult = (1.0 - a_c) * (1.0 - (p_node == hot_p ? a_f : 0.0))
                lam = gws[1, z] * Y_hist[z, t - 1] + gws[2, z] * Y_hist[z, t - 2] + gws[3, z] * Y_hist[z, t - 3] + gws[4, z] * Y_hist[z, t - 4]
                mu = min(base_rt * c_mult * lam + imp[z], cap_y)
                y_new = min(_sample_negbin_crn(rand(rng), mu, disp_k[z]), floor(0.70 * S_cur[z] + 1.0))
                Y_hist[z, t] = y_new
                S_cur[z] = max(1.0, S_cur[z] - y_new)
            end
            Y_hist[p_node, t] = sum(@view Y_hist[z_range, t])
        end
        Y_hist[1, t] = sum(@view Y_hist[2:5, t])
    end

    # Snapshot exact hidden state at decision point & pre-draw CRN innovations
    S_snap = copy(S_cur)
    zd_snap = copy(z_dev)
    prov_tots_ref = Float64[sum(@view Y_hist[z_range, (total_ctx - 1):total_ctx]) for (_, z_range) in prov_zones]
    hot_p_ref = prov_zones[argmax(prov_tots_ref)][1]

    crn_dev = 0.045 .* randn(rng, TREE_K, n_fc)
    crn_u = rand(rng, TREE_K, n_fc)

    c_mag = Float32(0.25 + 0.35 * rand(rng))
    v_mag = Float32(0.04 + 0.07 * rand(rng))
    f_mag = Float32(0.35 + 0.30 * rand(rng))
    act_plans = zeros(Float32, ACT_DIM, n_fc, n_branches)
    act_plans[1, :, 2] .= c_mag; act_plans[4, :, 2] .= 1.0f0
    act_plans[2, :, 3] .= v_mag; act_plans[4, :, 3] .= 1.0f0
    act_plans[3, :, 4] .= f_mag; act_plans[4, :, 4] .= 1.0f0
    if include_combined
        act_plans[1, :, 5] .= c_mag
        act_plans[2, :, 5] .= v_mag
        act_plans[4, :, 5] .= 1.0f0
    end

    Y_branches = zeros(Float64, N_HORIZONS, n_branches, TREE_K)
    for j in 1:n_branches
        for k in 1:TREE_K
            Y_branches[1:5, j, k] .= @view Y_hist[k, (total_ctx - 4):total_ctx]
        end
        Y_buf = hcat(Y_hist[:, (total_ctx - 3):total_ctx], zeros(Float64, TREE_K, n_fc))
        S_b = copy(S_snap)
        zd_b = copy(zd_snap)
        for step in 1:n_fc
            t = total_ctx + step
            tb = 4 + step
            a_c = Float64(act_plans[1, step, j])
            a_v = Float64(act_plans[2, step, j])
            a_f = Float64(act_plans[3, step, j])
            for (p_node, z_range) in prov_zones
                for z in z_range
                    a_v > 0.0 && (S_b[z] = max(1.0, S_b[z] * (1.0 - a_v)))
                    S_b[z] = min(N_pop[z], S_b[z] + wane[z] * (N_pop[z] - S_b[z]))
                    s_ratio = S_b[z] / max(N_pop[z] * s_frac0_nat, 1.0)
                    zd_b[z] = 0.72 * zd_b[z] + crn_dev[z, step]
                    p_loc = p_amp[z] * sin(2.0 * pi * (t - 1) / p_per[z] + p_ph[z])
                    base_rt = exp(clamp(nat_drive[t] + p_loc + zd_b[z], -0.65, 0.65)) * clamp(s_ratio, 0.15, 1.45)
                    c_mult = (1.0 - a_c) * (1.0 - (p_node == hot_p_ref ? a_f : 0.0))
                    lam = gws[1, z] * Y_buf[z, tb - 1] + gws[2, z] * Y_buf[z, tb - 2] + gws[3, z] * Y_buf[z, tb - 3] + gws[4, z] * Y_buf[z, tb - 4]
                    mu = min(base_rt * c_mult * lam + imp[z], cap_y)
                    y_new = min(_sample_negbin_crn(crn_u[z, step], mu, disp_k[z]), floor(0.70 * S_b[z] + 1.0))
                    Y_buf[z, tb] = y_new
                    S_b[z] = max(1.0, S_b[z] - y_new)
                end
                Y_buf[p_node, tb] = sum(@view Y_buf[z_range, tb])
            end
            Y_buf[1, tb] = sum(@view Y_buf[2:5, tb])
        end
        for k in 1:TREE_K
            Y_branches[6:9, j, k] .= @view Y_buf[k, 5:8]
        end
    end

    s_frac_ref = zeros(Float32, TREE_K)
    for z in 6:TREE_K
        s_frac_ref[z] = Float32(S_snap[z] / max(N_pop[z], 1.0))
    end
    for (p_node, z_range) in prov_zones
        s_frac_ref[p_node] = Float32(sum(@view S_snap[z_range]) / max(sum(@view N_pop[z_range]), 1.0))
    end
    s_frac_ref[1] = Float32(sum(@view S_snap[6:TREE_K]) / max(sum(@view N_pop[6:TREE_K]), 1.0))

    return (
        Y_hist = Y_hist,
        Y_branches = Y_branches,
        act_hist_nodes = copy(@view act_hist_nodes[:, (total_ctx - CTX_LEN + 1):total_ctx, :]),
        act_plans = act_plans,
        s_frac_ref = s_frac_ref,
        hot_prov = hot_p_ref,
        start_wk = start_wk,
    )
end

function _apply_disruption_to_triangle(
    rng_dis::AbstractRNG,
    c_rel_clean::Array{Float64,3},
    has_rel_clean::Matrix{Float32},
    lag_vec_clean::Vector{Float64},
    disruption::Symbol,
)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    c_rel = copy(c_rel_clean)
    has_rel = copy(has_rel_clean)
    lag_vec = copy(lag_vec_clean)
    disruption === :clean && return c_rel, has_rel, lag_vec

    if disruption === :backlog
        m1 = 0.15 + 0.20 * rand(rng_dis)
        m2 = 0.35 + 0.20 * rand(rng_dis)
        c_rel[6:TREE_K, 1, end] .*= m1
        c_rel[6:TREE_K, 1, end - 1] .*= m2
        c_rel[6:TREE_K, 2, end - 1] .= min.(c_rel[6:TREE_K, 2, end - 1], c_rel[6:TREE_K, 1, end - 1])
    elseif disruption === :holiday_gap
        c_rel[6:TREE_K, 1, end] .*= 0.20
    elseif disruption === :weekly_batch
        mults = Float64[0.30, 1.70, 0.30, 1.70]
        for j in 1:4
            pos = CTX_LEN - 4 + j
            c_rel[6:TREE_K, 1, pos] .*= mults[j]
            for k in 2:4
                c_rel[6:TREE_K, k, pos] .= min.(c_rel[6:TREE_K, k, pos], c_rel[6:TREE_K, 1, pos])
            end
        end
    elseif disruption === :region_dropout
        p_idx = argmax(c_rel[2:5, 1, end - 2])
        _, z_range = prov_zones[p_idx]
        c_rel[z_range, 1, (end - 1):end] .= 0.0
        for k in 2:4, pos in (CTX_LEN - 1):CTX_LEN
            c_rel[z_range, k, pos] .= min.(c_rel[z_range, k, pos], c_rel[z_range, 1, pos])
        end
    elseif disruption === :ascert_step
        c_rel[6:TREE_K, :, (end - 3):end] .*= 0.50
    else
        throw(ArgumentError("Unknown disruption symbol $disruption; expected one of $DISRUPTION_NAMES"))
    end

    # Recompute exact additive provincial and national aggregates after leaf-level disruption
    for (p_node, z_range) in prov_zones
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
    apply_operational_disruption(rng, Y_hist, delay_mode, disruption::Symbol)

Build a 4-release reporting triangle `(c_rel, has_rel, lag_vec)` (`delay_mode in 1:3` for
settled, fast delay, slow delay) and apply an optional operational disruption (`:clean`, `:backlog`,
`:holiday_gap`, `:weekly_batch`, `:region_dropout`, or `:ascert_step`) while preserving exact
hierarchical additivity.
"""
function apply_operational_disruption(
    rng::AbstractRNG,
    Y_hist::Matrix{Float64},
    delay_mode::Int,
    disruption::Symbol = :clean,
)
    delay_mode in (1, 2, 3) || throw(ArgumentError("delay_mode must be 1 (settled), 2 (fast delay), or 3 (slow delay); got $delay_mode"))
    size(Y_hist) == (TREE_K, 24) || throw(ArgumentError("Y_hist must have shape ($TREE_K, 24), got $(size(Y_hist))"))
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    t_ref = 25
    c_rel = zeros(Float64, TREE_K, 4, CTX_LEN)
    has_rel = zeros(Float32, 4, CTX_LEN)

    if delay_mode == 1
        for k in 1:4, pos in 1:CTX_LEN
            w = t_ref - CTX_LEN - 1 + pos
            if w < t_ref - (k - 1)
                has_rel[k, pos] = 1.0f0
                c_rel[:, k, pos] .= @view Y_hist[:, w]
            end
        end
        lag_vec = fill(28.0, CTX_LEN)
    else
        lag_vec = Float64[7.0 * (CTX_LEN - pos) + 2.0 for pos in 1:CTX_LEN]
        med_d = delay_mode == 2 ? (3.0 + 3.0 * rand(rng)) : (6.0 + 4.5 * rand(rng))
        sig_d = 0.40 + 0.28 * rand(rng)
        for (p_node, z_range) in prov_zones
            p_mult = 0.84 + 0.34 * rand(rng)
            wk_jit = Float64[exp((delay_mode == 3 ? 0.25 : 0.08) * randn(rng)) for _ in 1:CTX_LEN]
            for z in z_range
                z_med = med_d * p_mult * (0.90 + 0.22 * rand(rng))
                for pos in 1:CTX_LEN
                    w = t_ref - CTX_LEN - 1 + pos
                    cur = round(Int, Y_hist[z, w])
                    prev_q = 1.0
                    z_mu = log(max(z_med * wk_jit[pos], 0.5))
                    for k in 1:4
                        w >= t_ref - (k - 1) && continue
                        has_rel[k, pos] = 1.0f0
                        lag_d = 7.0 * ((t_ref - k) - w) + 2.0
                        q_k = clamp(_eval_weekly_cdf(lag_d, z_mu, sig_d, 0.98), 0.02, prev_q)
                        cp = clamp(q_k / max(prev_q, 1e-6), 0.01, 0.999)
                        cur > 0 && (cur = rand(rng, Binomial(cur, cp)))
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
    end

    return _apply_disruption_to_triangle(rng, c_rel, has_rel, lag_vec, disruption)
end

"""
    simulate_action_dataset(n_trees::Int=256; seed::Int=2026, include_combined::Bool=false,
                            disruptions=(:clean,)) -> ActionSyntheticDataset

Generate `n_trees` 16-node hierarchical synthetic outbreak trees with CRN-coupled counterfactual
intervention branches (`:none`, `:contact`, `:vax`, `:focal`, plus optional held-out OOD `:combined`)
and optional unseen reporting disruptions sharing exact underlying counterfactual truth.
"""
function simulate_action_dataset(
    n_trees::Int = 256;
    seed::Int = 2026,
    include_combined::Bool = false,
    disruptions = (:clean,),
)
    rng = MersenneTwister(seed)
    n_branches = include_combined ? 5 : 4
    pnames = collect(include_combined ? ACTION_PLANS_TEST : ACTION_PLANS_TRAIN)
    prov_zones = ((2, 6:8), (3, 9:11), (4, 12:14), (5, 15:16))
    lv_syms = Symbol[l == 1 ? :country : (l == 2 ? :province : :local) for l in TREE_LEVELS]
    loc_names = ["node_$k" for k in 1:TREE_K]

    X_uni = zeros(Float32, N_UNI_FEATS, CTX_LEN, TREE_K, n_trees)
    ActH = zeros(Float32, ACT_DIM, CTX_LEN, TREE_K, n_trees)
    ActP = zeros(Float32, ACT_DIM, 4, n_branches, TREE_K, n_trees)
    Y_br = zeros(Float32, N_HORIZONS, n_branches, TREE_K, n_trees)
    Y_tf = zeros(Float32, 4, N_HORIZONS, n_branches, TREE_K, n_trees)
    Cobs = zeros(Float32, 5, TREE_K, n_trees)
    Cmack = zeros(Float32, 5, TREE_K, n_trees)
    Lagn = zeros(Float32, 5, TREE_K, n_trees)
    Anc = zeros(Float32, TREE_K, n_trees)
    IsD = zeros(Float32, TREE_K, n_trees)
    Sfr = zeros(Float32, TREE_K, n_trees)
    Lvs = zeros(Int, TREE_K, n_trees)
    Regs = zeros(Int, n_trees)

    dis_store = Dict{Symbol,NamedTuple}()
    for dis in disruptions
        dis === :clean && continue
        dis_store[dis] = (
            x_uni = zeros(Float32, N_UNI_FEATS, CTX_LEN, TREE_K, n_trees),
            c_obs_now = zeros(Float32, 5, TREE_K, n_trees),
            c_mack_now = zeros(Float32, 5, TREE_K, n_trees),
            lag_now_norm = zeros(Float32, 5, TREE_K, n_trees),
            log_anchor = zeros(Float32, TREE_K, n_trees),
            is_delayed = zeros(Float32, TREE_K, n_trees),
        )
    end

    for ti in 1:n_trees
        u_r = rand(rng)
        reg = u_r < 0.40 ? 1 : (u_r < 0.75 ? 2 : 3)
        Regs[ti] = reg
        nat_scale = exp(log(30.0) + (log(30000.0) - log(30.0)) * rand(rng))
        st = _simulate_action_tree(rng, nat_scale, reg; include_combined = include_combined)

        u_d = rand(rng)
        dmode = u_d < 0.35 ? 1 : (u_d < 0.65 ? 2 : 3)
        woy = Float64[mod(st.start_wk + 7 + p, 52) for p in 1:CTX_LEN]

        cr, hr, lv = apply_operational_disruption(rng, st.Y_hist, dmode, :clean)
        f = build_universal_features(SurveillanceTriangle(cr, hr, lv, loc_names, lv_syms, TREE_PARENTS, 1, woy))
        X_uni[:, :, :, ti] .= f.x_uni
        Cobs[:, :, ti] .= f.c_obs_now
        Cmack[:, :, ti] .= f.c_mack_now
        Lagn[:, :, ti] .= f.lag_now_norm
        Anc[:, ti] .= f.log_anchor
        IsD[:, ti] .= f.is_delayed

        for (dis_i, dis) in enumerate(disruptions)
            dis === :clean && continue
            rng_dis = MersenneTwister((seed + 1) * 100_003 + ti * 31 + dis_i)
            crd, hrd, lvd = _apply_disruption_to_triangle(rng_dis, cr, hr, lv, dis)
            fd = build_universal_features(SurveillanceTriangle(crd, hrd, lvd, loc_names, lv_syms, TREE_PARENTS, 1, woy))
            ds = dis_store[dis]
            ds.x_uni[:, :, :, ti] .= fd.x_uni
            ds.c_obs_now[:, :, ti] .= fd.c_obs_now
            ds.c_mack_now[:, :, ti] .= fd.c_mack_now
            ds.lag_now_norm[:, :, ti] .= fd.lag_now_norm
            ds.log_anchor[:, ti] .= fd.log_anchor
            ds.is_delayed[:, ti] .= fd.is_delayed
        end

        ActH[:, :, :, ti] .= st.act_hist_nodes
        hot_p = st.hot_prov
        hot_z = prov_zones[hot_p - 1][2]
        for k in 1:TREE_K
            in_hot = (k == 1 || k == hot_p || (k in hot_z))
            for j in 1:n_branches
                ActP[:, :, j, k, ti] .= @view st.act_plans[:, :, j]
                !in_hot && (ActP[3, :, j, k, ti] .= 0.0f0)
            end
        end

        Y_br[:, :, :, ti] .= Float32.(st.Y_branches)
        for k in 1:TREE_K
            anc_k = Float64(Anc[k, ti])
            y_pre0 = st.Y_hist[k, 19]
            for j in 1:n_branches
                for h in 1:N_HORIZONS
                    yh = st.Y_branches[h, j, k]
                    yp = h == 1 ? y_pre0 : st.Y_branches[h - 1, j, k]
                    lyh = log1p(yh)
                    lyp = log1p(yp)
                    Y_tf[1, h, j, k, ti] = Float32(clamp(lyh - anc_k, -6.0, 6.0))
                    Y_tf[2, h, j, k, ti] = Float32(clamp(lyh - lyp, -3.0, 3.0))
                    Y_tf[3, h, j, k, ti] = yh > 0.0 ? 1.0f0 : 0.0f0
                    Y_tf[4, h, j, k, ti] = h <= 5 ? Float32(clamp(log1p(Float64(Cobs[h, k, ti])) - lyh, -4.0, 0.5)) : 0.0f0
                end
            end
        end

        Sfr[:, ti] .= st.s_frac_ref
        Lvs[:, ti] .= TREE_LEVELS
    end

    return ActionSyntheticDataset(
        X_uni, ActH, ActP, Y_br, Y_tf, Cobs, Cmack, Lagn, Anc, IsD, Sfr, Lvs, Regs, pnames, dis_store
    )
end