"""Two-stage `Lux.jl` + `Optimisers.jl` + `Zygote.jl` training loop and `JLD2` serialization."""

function _augment_context(rng::AbstractRNG, x_uni::Array{Float32,4})
    x_aug = copy(x_uni)
    Fdim, T, K, B = size(x_aug)
    for b in 1:B, k in 1:K, t in 1:T, f in 1:7
        x_aug[f, t, k, b] += 0.025f0 * randn(rng, Float32)
    end
    for b in 1:B, k in 1:K, t in 1:T, f in 11:15
        x_aug[f, t, k, b] += 0.025f0 * randn(rng, Float32)
    end
    if rand(rng) < 0.20
        t_drop = rand(rng, 1:(T - 4))
        x_aug[1:7, t_drop, :, :] .= 0.0f0
    end
    return x_aug
end

function _interleave_antithetic(a::Array{Float32,3})
    D, H, N = size(a)
    out = Array{Float32,3}(undef, D, 2 * H, N)
    @views for m in 1:H
        out[:, 2m - 1, :] .= a[:, m, :]
        out[:, 2m, :] .= .-a[:, m, :]
    end
    return out
end

function _sample_t_scale_now(rng::AbstractRNG, dfs::Vector{Float32}, half::Int)
    N = length(dfs)
    ts = Array{Float32,3}(undef, 5, 2 * half, N)
    for n in 1:N
        df = max(Float64(dfs[n]), 2.5)
        gdist = Gamma(0.5 * df, 2.0 / df)
        num = (df - 2.0) / df
        for m in 1:half, h in 1:5
            g = max(rand(rng, gdist), 0.15)
            val = Float32(sqrt(num / g))
            ts[h, 2m - 1, n] = val
            ts[h, 2m, n] = val
        end
    end
    return ts
end

"""
    fit_epijepa(sim::SyntheticDataset; config::TrainingConfig=TrainingConfig()) -> JEPAModel

Train a two-stage `EpiJEPA` model 100% on synthetic outbreak trees:
  - **Stage 1 (Self-Supervised JEPA Pretraining):** Trains the autoregressive hierarchical world-model
    backbone via variational ELBO, free-bits KL, V-JEPA 2.1 visible consistency, `ScaleBalancedSACReg`,
    and physical-state probes using `AdamW` + cosine annealing.
  - **Stage 2 (Frozen-Backbone Calibrated Readout):** Freezes the backbone, caches latent context &
    prior states, and trains [`ScaleEquivariantReadout`](@ref) via exact 23-quantile pinball loss,
    Energy Score, 11-range Soft-PIT calibration, Trend RPS, Presence BCE, and weekly `R_t` pinball.
"""
function fit_epijepa(sim::SyntheticDataset; config::TrainingConfig = TrainingConfig())
    rng = MersenneTwister(config.seed)
    use_moe = config.architecture === :moe
    if config.architecture !== :universal && !use_moe
        throw(ArgumentError("config.architecture must be :universal or :moe (got $(config.architecture))"))
    end

    backbone = if use_moe
        RegimeMoEJEPA(; d_model = config.d_model, d_latent_u = config.d_latent_u, n_heads = config.n_heads)
    else
        MultiPathogenJEPA(; d_model = config.d_model, d_latent_u = config.d_latent_u, n_heads = config.n_heads)
    end
    ps_bb = ComponentArray(LuxCore.initialparameters(rng, backbone))
    st_bb = LuxCore.initialstates(rng, backbone)

    readout = ScaleEquivariantReadout(; d_model = config.d_model, hidden = config.hidden_readout, use_moe = use_moe)
    ps_ro = ComponentArray(LuxCore.initialparameters(rng, readout))
    st_ro = LuxCore.initialstates(rng, readout)

    n_trees = size(sim.x_uni, 4)
    K = size(sim.x_uni, 3)
    bs_t = min(config.tree_batch_size, n_trees)

    # Precompute full synthetic prompt array (masked 50% per tree during MoE training)
    prompt_all = zeros(Float32, N_PROMPT_DIM, K, n_trees)
    for ti in 1:n_trees
        prompt_all[1, :, ti] .= 1.0f0
        prompt_all[1 + sim.regimes[ti], :, ti] .= 1.0f0
    end

    opt_bb = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_backbone, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_bb = Optimisers.setup(opt_bb, ps_bb)

    hist_bb = Float64[]
    hist_ro = Float64[]

    # ---------------- Stage 1: Pure-JEPA Backbone Pretraining ----------------
    for ep in 1:config.pretrain_epochs
        lr_cur = config.lr_backbone * Float32(0.5 * (1.0 + cos(pi * (ep - 1) / max(config.pretrain_epochs, 1))))
        Optimisers.adjust!(opt_st_bb; eta = max(lr_cur, 1.0f-5))
        kl_b = config.kl_beta * Float32(min(1.0, ep / 8.0))
        vw = config.vis_weight * Float32(min(1.0, ep / 6.0))
        pw = config.probe_weight * Float32(min(1.0, ep / 6.0))

        perm = randperm(rng, n_trees)
        ep_losses = Float64[]
        for s_idx in 1:bs_t:(n_trees - bs_t + 1)
            b_idxs = perm[s_idx:(s_idx + bs_t - 1)]
            xb = _augment_context(rng, sim.x_uni[:, :, :, b_idxs])
            ytb = sim.y_tfeats[:, :, :, b_idxs]
            lvb = vec(sim.levels[:, b_idxs])
            eps_u = randn(rng, Float32, config.d_latent_u, K * bs_t)

            if use_moe
                dnb = sim.dyn_stats[:, :, b_idxs]
                prb = copy(prompt_all[:, :, b_idxs])
                for j in 1:bs_t
                    rand(rng) >= 0.5 && (prb[:, :, j] .= 0.0f0)
                end
                rgb = repeat(sim.regimes[b_idxs]; inner = K)
                (loss_v, st_bb), back = Zygote.pullback(ps_bb) do p
                    backbone_elbo_loss(
                        backbone, xb, dnb, prb, ytb, lvb, rgb, eps_u, p, st_bb;
                        kl_beta = kl_b, free_bits = config.free_bits, sacreg_weight = config.sacreg_weight,
                        vis_weight = vw, probe_weight = pw, router_weight = config.router_weight,
                    )
                end
            else
                (loss_v, st_bb), back = Zygote.pullback(ps_bb) do p
                    backbone_elbo_loss(
                        backbone, xb, ytb, lvb, eps_u, p, st_bb;
                        kl_beta = kl_b, free_bits = config.free_bits, sacreg_weight = config.sacreg_weight,
                        vis_weight = vw, probe_weight = pw,
                    )
                end
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_bb, ps_bb = Optimisers.update!(opt_st_bb, ps_bb, gs)
            push!(ep_losses, Float64(loss_v))
        end
        push!(hist_bb, mean(ep_losses))
        if config.verbose && (ep == 1 || ep == config.pretrain_epochs || ep % max(1, div(config.pretrain_epochs, 4)) == 0)
            @info "EpiJEPA Stage 1 (Backbone)" epoch = ep loss = round(hist_bb[end]; digits = 4)
        end
    end

    # ---------------- Cache Frozen Backbone Latents ----------------
    st_bb_eval = LuxCore.testmode(st_bb)
    N_tot = K * n_trees
    ZC_all = zeros(Float32, config.d_model, CTX_LEN, N_tot)
    ZB_all = zeros(Float32, config.d_model, N_HORIZONS, N_tot)
    MUP_all = zeros(Float32, config.d_latent_u, N_tot)
    LVP_all = zeros(Float32, config.d_latent_u, N_tot)
    RP_all = use_moe ? zeros(Float32, N_EXPERTS, N_tot) : nothing

    chunk = min(32, n_trees)
    for s_idx in 1:chunk:n_trees
        e_idx = min(n_trees, s_idx + chunk - 1)
        rng_slice = ((s_idx - 1) * K + 1):(e_idx * K)
        if use_moe
            pr_sub = copy(prompt_all[:, :, s_idx:e_idx])
            for j in 1:(e_idx - s_idx + 1)
                rand(rng) >= 0.5 && (pr_sub[:, :, j] .= 0.0f0)
            end
            zc, zb, mup, lvp, rp, _ = encode_and_prior(backbone, sim.x_uni[:, :, :, s_idx:e_idx], sim.dyn_stats[:, :, s_idx:e_idx], pr_sub, ps_bb, st_bb_eval)
            RP_all[:, rng_slice] .= rp
        else
            zc, zb, mup, lvp, _ = encode_and_prior(backbone, sim.x_uni[:, :, :, s_idx:e_idx], ps_bb, st_bb_eval)
        end
        ZC_all[:, :, rng_slice] .= zc
        ZB_all[:, :, rng_slice] .= zb
        MUP_all[:, rng_slice] .= mup
        LVP_all[:, rng_slice] .= lvp
    end

    # Flatten node-level arrays for readout training
    Xf = reshape(sim.x_uni, N_UNI_FEATS, CTX_LEN, N_tot)
    Df_dyn = reshape(sim.dyn_stats, N_DYN_STATS, N_tot)
    Yf = reshape(sim.y_true, N_HORIZONS, N_tot)
    Rtf = vec(sim.rt_true)
    Cf = reshape(sim.c_obs_now, 5, N_tot)
    Mf = reshape(sim.c_mack_now, 5, N_tot)
    Lf = reshape(sim.lag_now_norm, 5, N_tot)
    Af = vec(sim.log_anchor)
    IsDf = vec(sim.is_delayed)

    # ---------------- Stage 2: Calibrated Probabilistic Readout ----------------
    bs_h = min(config.head_batch_size, N_tot)
    half_m = max(2, div(config.n_train_paths, 2))
    M_tr = 2 * half_m

    opt_ro = Optimisers.OptimiserChain(
        Optimisers.ClipNorm(config.grad_clip),
        Optimisers.AdamW(config.lr_readout, (0.9f0, 0.999f0), config.weight_decay),
    )
    opt_st_ro = Optimisers.setup(opt_ro, ps_ro)

    for ep in 1:config.head_epochs
        lr_cur = config.lr_readout * Float32(0.5 * (1.0 + cos(pi * (ep - 1) / max(config.head_epochs, 1))))
        Optimisers.adjust!(opt_st_ro; eta = max(lr_cur, 1.0f-5))
        perm = randperm(rng, N_tot)
        ep_losses = Float64[]

        for s_idx in 1:bs_h:(N_tot - bs_h + 1)
            idx = perm[s_idx:(s_idx + bs_h - 1)]
            zc = ZC_all[:, :, idx]
            zb = ZB_all[:, :, idx]
            mup = MUP_all[:, idx]
            lvp = LVP_all[:, idx]
            xb = Xf[:, :, idx]
            yb = Yf[:, idx]
            rtb = Rtf[idx]
            cb = Cf[:, idx]
            mb = Mf[:, idx]
            lb = Lf[:, idx]
            ab = Af[idx]
            isdb = IsDf[idx]
            lv_oh = xb[18:20, end, :]
            dnb = use_moe ? Df_dyn[:, idx] : nothing
            rpb = use_moe ? RP_all[:, idx] : nothing

            # Antithetic latent trajectory draws (frozen backbone)
            eps_h = randn(rng, Float32, config.d_latent_u, half_m, bs_h)
            eps_u = _interleave_antithetic(eps_h)
            u_paths = reshape(mup, config.d_latent_u, 1, bs_h) .+ reshape(exp.(0.5f0 .* lvp), config.d_latent_u, 1, bs_h) .* eps_u
            h_paths, _ = modulate_latents_paths(backbone, zb, u_paths, ps_bb, st_bb_eval)

            zh_obs = randn(rng, Float32, N_HORIZONS, half_m, bs_h)
            z_raw = _interleave_antithetic(zh_obs)
            dfs_now = get_now_df(st_ro, lv_oh)
            t_scale_now = _sample_t_scale_now(rng, dfs_now, half_m)

            (loss_v, st_ro), back = Zygote.pullback(ps_ro) do p
                dmu, sig, lpos, rtq, st_r = forward_readout(
                    readout, zc, h_paths, xb, cb, mb, lb, ab, isdb, p, st_ro;
                    dyn_stats = dnb, r_probs = rpb,
                )
                l = readout_proper_loss(readout, dmu, sig, lpos, rtq, yb, rtb, ab, lv_oh, z_raw, t_scale_now, p)
                return l, st_r
            end
            gs = first(back((1.0f0, nothing)))
            opt_st_ro, ps_ro = Optimisers.update!(opt_st_ro, ps_ro, gs)
            push!(ep_losses, Float64(loss_v))
        end
        push!(hist_ro, mean(ep_losses))
        if config.verbose && (ep == 1 || ep == config.head_epochs || ep % max(1, div(config.head_epochs, 4)) == 0)
            @info "EpiJEPA Stage 2 (Readout)" epoch = ep loss = round(hist_ro[end]; digits = 4)
        end
    end

    return JEPAModel(
        backbone, ps_bb, st_bb_eval,
        readout, ps_ro, LuxCore.testmode(st_ro),
        config,
        Dict("backbone_loss" => hist_bb, "readout_loss" => hist_ro),
    )
end

function _build_jepa_components(config::TrainingConfig)
    use_moe = config.architecture === :moe
    backbone = if use_moe
        RegimeMoEJEPA(; d_model = config.d_model, d_latent_u = config.d_latent_u, n_heads = config.n_heads)
    else
        MultiPathogenJEPA(; d_model = config.d_model, d_latent_u = config.d_latent_u, n_heads = config.n_heads)
    end
    readout = ScaleEquivariantReadout(; d_model = config.d_model, hidden = config.hidden_readout, use_moe = use_moe)
    return backbone, readout
end

function _build_action_components(config::ActionConfig)
    backbone = ActionEpiJEPA(;
        d_model = config.d_model, d_latent_u = config.d_latent_u,
        n_heads = config.n_heads, static_to_encoder = (config.mode === :jepa_static_enc),
    )
    readout = ScaleEquivariantActionReadout(;
        d_model = config.d_model, hidden = config.hidden_readout, residual_mode = (config.mode === :residual_jepa),
    )
    return backbone, readout
end

"""
    save_model(path::AbstractString, model::Union{JEPAModel, ActionJEPAModel, LongHorizonJEPAModel})

Serialize a fitted [`JEPAModel`](@ref), [`ActionJEPAModel`](@ref), or [`LongHorizonJEPAModel`](@ref)
to a portable versioned (`schema_version = 2`) JLD2 checkpoint storing configuration, parameters,
states, and history (reconstructing `Lux.jl` layer structs cleanly on load).
"""
function save_model(path::AbstractString, model::Union{JEPAModel, ActionJEPAModel, LongHorizonJEPAModel})
    mkpath(dirname(abspath(path)))
    mtype = model isa JEPAModel ? :jepa : (model isa ActionJEPAModel ? :action_jepa : :long_horizon_jepa)
    jldsave(
        path;
        schema_version = 2,
        model_type = mtype,
        config = model.config,
        ps_backbone = model.ps_backbone,
        st_backbone = model.st_backbone,
        ps_readout = model.ps_readout,
        st_readout = model.st_readout,
        history = model.history,
    )
    return path
end

"""
    load_model(path::AbstractString) -> Union{JEPAModel, ActionJEPAModel, LongHorizonJEPAModel}

Load a serialized [`JEPAModel`](@ref), [`ActionJEPAModel`](@ref), or [`LongHorizonJEPAModel`](@ref)
from a versioned JLD2 checkpoint (supports both portable `schema_version = 2` checkpoints and
legacy `schema_version = 1` files).
"""
function load_model(path::AbstractString)
    return jldopen(path, "r") do f
        if haskey(f, "schema_version") && f["schema_version"] == 2
            mtype = f["model_type"]
            cfg = f["config"]
            ps_bb, st_bb = f["ps_backbone"], f["st_backbone"]
            ps_ro, st_ro = f["ps_readout"], f["st_readout"]
            hist = f["history"]
            if mtype === :jepa
                bb, ro = _build_jepa_components(cfg)
                return JEPAModel(bb, ps_bb, st_bb, ro, ps_ro, st_ro, cfg, hist)
            elseif mtype === :action_jepa
                bb, ro = _build_action_components(cfg)
                return ActionJEPAModel(bb, ps_bb, st_bb, ro, ps_ro, st_ro, cfg, hist)
            elseif mtype === :long_horizon_jepa
                bb, ro = _build_long_horizon_components(cfg)
                return LongHorizonJEPAModel(bb, ps_bb, st_bb, ro, ps_ro, st_ro, cfg, hist)
            elseif mtype === :nowcast_jepa
                bb, ro = _build_nowcast_components(cfg)
                return NowcastJEPAModel(bb, ps_bb, st_bb, ro, ps_ro, st_ro, cfg, hist)
            else
                throw(ArgumentError("Unsupported checkpoint model_type: $mtype"))
            end
        elseif haskey(f, "model")
            return f["model"]::Union{JEPAModel, ActionJEPAModel, LongHorizonJEPAModel}
        else
            throw(ArgumentError("Unrecognized EpiJEPA checkpoint schema in $path"))
        end
    end
end
