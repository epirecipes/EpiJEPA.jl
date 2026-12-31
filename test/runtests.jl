using Test
using Random
using Statistics
using LinearAlgebra
using ComponentArrays
using LuxCore
using Zygote
using EpiJEPA

@testset "EpiJEPA.jl Test Suite" begin

    @testset "1. Scale-Equivariant Features & Causal Mack Completion" begin
        # Settled series (zero reporting delay)
        T = 24
        K = 4
        series = zeros(Float64, K, T)
        for t in 1:T
            series[1, t] = 50000.0 + 1000.0 * sin(2pi * t / 12)   # Far above old 9,896 ceiling!
            series[2, t] = 20000.0 + 500.0 * sin(2pi * t / 12)
            series[3, t] = 500.0 + 20.0 * cos(2pi * t / 12)
            series[4, t] = 5.0 + (t % 3)
        end
        tri = SurveillanceTriangle(series; levels = [:country, :province, :local, :local])
        feats = build_universal_features(tri)

        @test size(feats.x_uni) == (N_UNI_FEATS, CTX_LEN, K)
        @test size(feats.dyn_stats) == (N_DYN_STATS, K)
        @test all(==(0.0f0), feats.is_delayed)
        # Anchor must track latest settled count (~log1p(50_000) ≈ 10.82), NOT clamped at 9.2!
        @test feats.log_anchor[1] > 10.5f0
        @test abs(feats.log_anchor[1] - (0.75 * log1p(series[1, end]) + 0.25 * log1p(series[1, end - 1]))) < 1e-4

        # Delayed reporting triangle + week_of_year alignment (C6)
        v_lag = simulate_delayed_panel(series; seed = 7)
        woy_full = Float64[mod(t - 1, 52) for t in 1:T]
        tri_d = make_delayed_triangle(
            v_lag, 20;
            locations = ["US", "S1", "S2", "S3"],
            levels = [:country, :province, :local, :local],
            parent_idxs = [1, 1, 2, 2],
            week_of_year = woy_full,
        )
        @test tri_d.week_of_year == woy_full[4:19]
        feats_d = build_universal_features(tri_d)
        @test all(==(1.0f0), feats_d.is_delayed)
        @test feats_d.c_mack_now[5, 1] >= feats_d.c_obs_now[5, 1]
        @test all(isfinite, feats_d.x_uni)
        @test all(isfinite, feats_d.dyn_stats)

        # Input validation guards on SurveillanceTriangle
        @test_throws ArgumentError SurveillanceTriangle(series[:, 1:10])
        @test_throws ArgumentError SurveillanceTriangle(-abs.(series))
        @test_throws ArgumentError SurveillanceTriangle(series; levels = [:bad, :local, :local, :local])
        @test_throws ArgumentError SurveillanceTriangle(series; parent_idxs = [1, 1, 99, 2])

        # Prompt matrix API
        pm_blind = make_prompt_matrix(nothing, K)
        @test all(==(0.0f0), pm_blind)
        pm_filo = make_prompt_matrix(:filovirus, K)
        @test all(==(1.0f0), pm_filo[1, :]) && all(==(1.0f0), pm_filo[2, :])
    end

    @testset "2. Multi-Pathogen Synthetic Outbreak Tree Simulator" begin
        sim_lopo = simulate_multipathogen_dataset(24; seed = 101, exclude_childhood = true)
        @test size(sim_lopo.x_uni) == (N_UNI_FEATS, CTX_LEN, TREE_K, 24)
        @test size(sim_lopo.y_true) == (N_HORIZONS, TREE_K, 24)
        @test all(r -> r in (1, 2, 3), sim_lopo.regimes)
        @test all(isfinite, sim_lopo.x_uni)
        @test all(y -> y >= 0.0f0, sim_lopo.y_true)
        # Additive hierarchy check: country == sum of 4 provinces
        @test maximum(abs.(sim_lopo.y_true[:, 1, :] .- dropdims(sum(sim_lopo.y_true[:, 2:5, :]; dims = 2); dims = 2))) < 1e-2

        sim_full = simulate_multipathogen_dataset(32; seed = 102, exclude_childhood = false)
        @test any(==(4), sim_full.regimes)
        @test maximum(sim_full.y_true) > 1000.0f0
    end

    @testset "3. Exact Proper Scoring Rules & Calibration" begin
        # Exact point prediction yields zero WIS, zero Energy Score & neutral bias (M3)
        sc0 = score_wis_23(fill(42.0, 50), 42.0)
        @test sc0.wis < 1e-12
        @test sc0.log_wis < 1e-12
        @test sc0.cov50 == 1.0 && sc0.cov95 == 1.0
        @test abs(sc0.bias) < 1e-12

        # Well-calibrated normal draws
        rng = MersenneTwister(11)
        s_norm = 100.0 .+ 10.0 .* randn(rng, 200)
        sc1 = score_wis_23(s_norm, 102.0)
        @test sc1.wis > 0.0 && sc1.wis < 15.0
        @test sc1.cov50 == 1.0 && sc1.cov95 == 1.0

        # Multivariate Energy Score exactness + hand-computed 2-sample check:
        # samples = [0; 2], y = [0] -> d1 = (0 + 2)/2 = 1.0, d2 = (0 + 2 + 2 + 0)/4 = 1.0 -> ES = 0.5
        mat_exact = fill(10.0, 20, 4)
        @test abs(score_energy(mat_exact, fill(10.0, 4))) < 1e-12
        @test abs(score_energy(Float64[0.0; 2.0;;], [0.0]) - 0.5) < 1e-12
        @test score_energy(10.0 .+ randn(rng, 40, 4), fill(10.0, 4)) >= -1e-9

        # Trend RPS & unclipped Presence Brier (M3)
        rps = score_trend_rps(fill(150.0, 40), fill(100.0, 40), 140.0, 100.0)
        @test rps == 0.0  # Both are >+10% increase
        @test score_presence_brier(fill(5.0, 20), 5.0) == 0.0
        @test score_presence_brier(zeros(20), 0.0) == 0.0
        @test score_presence_brier(zeros(20), 5.0) == 1.0
    end

    @testset "4. Lux.jl Forward + Zygote Gradient Checks (:universal & :moe)" begin
        rng = MersenneTwister(77)
        sim = simulate_multipathogen_dataset(8; seed = 77, exclude_childhood = true)
        xb = sim.x_uni[:, :, :, 1:4]
        ytb = sim.y_tfeats[:, :, :, 1:4]
        lvb = vec(sim.levels[:, 1:4])
        eps_u = randn(rng, Float32, 8, TREE_K * 4)

        # Universal backbone gradient check
        bb = MultiPathogenJEPA(; d_model = 32, d_latent_u = 8, n_heads = 4)
        ps = ComponentArray(LuxCore.initialparameters(rng, bb))
        st = LuxCore.initialstates(rng, bb)
        (lv, _), back = Zygote.pullback(p -> backbone_elbo_loss(bb, xb, ytb, lvb, eps_u, p, st), ps)
        @test isfinite(lv) && lv > 0.0f0
        gs = first(back((1.0f0, nothing)))
        @test all(isfinite, gs)

        # RegimeMoE backbone gradient check
        bb_m = RegimeMoEJEPA(; d_model = 32, d_latent_u = 8, n_heads = 4)
        ps_m = ComponentArray(LuxCore.initialparameters(rng, bb_m))
        st_m = LuxCore.initialstates(rng, bb_m)
        dnb = sim.dyn_stats[:, :, 1:4]
        prb = zeros(Float32, N_PROMPT_DIM, TREE_K, 4)
        rgb = repeat(sim.regimes[1:4]; inner = TREE_K)
        (lv_m, _), back_m = Zygote.pullback(p -> backbone_elbo_loss(bb_m, xb, dnb, prb, ytb, lvb, rgb, eps_u, p, st_m), ps_m)
        @test isfinite(lv_m) && lv_m > 0.0f0
        gs_m = first(back_m((1.0f0, nothing)))
        @test all(isfinite, gs_m)
    end

    @testset "5. End-to-End Training, Zero-Shot Scale Equivariance, Causal Audit & JLD2 I/O" begin
        sim = simulate_multipathogen_dataset(24; seed = 2026, exclude_childhood = true)
        cfg = TrainingConfig(
            architecture = :universal,
            d_model = 32,
            d_latent_u = 8,
            n_heads = 4,
            hidden_readout = 48,
            pretrain_epochs = 2,
            head_epochs = 2,
            tree_batch_size = 8,
            head_batch_size = 64,
            n_train_paths = 8,
            verbose = false,
            seed = 42,
        )
        model = fit_epijepa(sim; config = cfg)
        @test length(model.history["backbone_loss"]) == 2
        @test length(model.history["readout_loss"]) == 2
        @test all(isfinite, model.history["backbone_loss"])
        @test all(isfinite, model.history["readout_loss"])

        # Forecast at high count scale (~60,000 cases/wk) -> must NOT clip at old 9,896 ceiling!
        high_series = zeros(Float64, 3, 28)
        for t in 1:28
            high_series[1, t] = 60000.0 + 4000.0 * sin(2pi * t / 14)
            high_series[2, t] = 35000.0 + 2500.0 * sin(2pi * t / 14)
            high_series[3, t] = 25000.0 + 1500.0 * sin(2pi * t / 14)
        end
        tri_hi = SurveillanceTriangle(high_series[:, 1:20]; locations = ["US", "A", "B"], levels = [:country, :province, :province])
        fc = forecast(model, tri_hi; n_samples = 40, seed = 99)
        @test size(fc.samples) == (40, N_HORIZONS, 3)
        @test size(fc.rt_quantiles) == (23, 3)
        @test median(fc.samples[:, 6, 1]) > 15000.0  # Unclamped scale equivariance!

        # Non-tautological Causal Prefix-Mask & Delayed Vintage Audits (C3)
        max_diff_prefix = audit_causal_invariance(model, high_series, 21; seed = 123)
        @test max_diff_prefix == 0.0
        v_hi = simulate_delayed_panel(high_series; seed = 55)
        max_diff_vintage = audit_causal_invariance(
            model, v_hi, 21;
            locations = ["US", "A", "B"], levels = [:country, :province, :province],
            parent_idxs = [1, 1, 1], seed = 123,
        )
        @test max_diff_vintage == 0.0

        # Genuine K = 1 singleton inference & odd n_samples support (C7)
        tri_k1 = SurveillanceTriangle(high_series[1:1, 1:20]; locations = ["US"], levels = [:country], parent_idxs = [1])
        fc_k1 = forecast(model, tri_k1; n_samples = 5, seed = 99)
        @test size(fc_k1.samples) == (5, N_HORIZONS, 1) && all(isfinite, fc_k1.samples)

        # Baselines & Proper Score Evaluation (baselines emit rt_quantiles === nothing, C8)
        fc_pers = persistence_baseline(tri_hi; n_samples = 40, seed = 10)
        bl = causal_mack_renewal(tri_hi; n_samples = 40, seed = 11)
        @test isnothing(fc_pers.rt_quantiles) && isnothing(bl.renewal_ar1.rt_quantiles)
        truth_mat = high_series[:, 16:24]' # (9, 3)
        ev = evaluate_forecasts(fc, truth_mat; eval_horizons = 0:3, baseline = fc_pers)
        @test ev.n == 12 && isfinite(ev.wis) && isfinite(ev.rel_wis) && isfinite(ev.energy_score)
        @test_throws ArgumentError evaluate_forecasts(fc, truth_mat; eval_horizons = [99])
        ev_ren = evaluate_forecasts(bl.renewal_ar1, truth_mat; eval_horizons = 0:3, baseline = fc_pers)
        @test ev_ren.n == 12 && isfinite(ev_ren.wis)

        # Trajectory pooling preserves real rt_quantiles & rejects mismatched locations (M19)
        fc_pool = pool_forecasts([fc, bl.renewal_ar1])
        @test size(fc_pool.samples, 2) == N_HORIZONS
        @test fc_pool.rt_quantiles == fc.rt_quantiles
        tri_mis = SurveillanceTriangle(high_series[:, 1:20]; locations = ["B", "A", "US"], levels = [:country, :province, :province])
        @test_throws ArgumentError pool_forecasts([fc, forecast(model, tri_mis; n_samples = 40, seed = 99)])

        # Strictly causal matured-target adaptation using EARLIER origins matured before week 21 (H4)
        fc_prev1 = forecast(model, SurveillanceTriangle(high_series[:, 1:18]; locations = ["US", "A", "B"], levels = [:country, :province, :province]); n_samples = 40, seed = 91)
        fc_prev2 = forecast(model, SurveillanceTriangle(high_series[:, 1:19]; locations = ["US", "A", "B"], levels = [:country, :province, :province]); n_samples = 40, seed = 92)
        pairs = [(vec(fc_prev1.samples[:, 6, 1]), high_series[1, 19]), (vec(fc_prev2.samples[:, 6, 1]), high_series[1, 20])]
        adj = causal_matured_adapt(fc.samples[:, 6:9, 1], pairs; adapt_bias = false)
        @test size(adj) == (40, 4) && all(isfinite, adj)

        # Fixed Student-t df state preserved untouched by training (C5)
        @test model.st_readout.now_df_raw == Float32[0.9, 1.1, 1.3]

        # Portable Versioned v2 JLD2 Checkpoint Round-Trip
        mktempdir() do tmp
            ck = joinpath(tmp, "test_epijepa.jld2")
            save_model(ck, model)
            loaded = load_model(ck)
            fc2 = forecast(loaded, tri_hi; n_samples = 40, seed = 99)
            @test maximum(abs.(fc.samples .- fc2.samples)) == 0.0
        end

        # MoE end-to-end mini-train + Blind & Prompted inference check
        cfg_m = TrainingConfig(
            architecture = :moe, d_model = 32, d_latent_u = 8, n_heads = 4, hidden_readout = 48,
            pretrain_epochs = 1, head_epochs = 1, tree_batch_size = 8, head_batch_size = 64,
            n_train_paths = 8, verbose = false, seed = 43,
        )
        m_moe = fit_epijepa(sim; config = cfg_m)
        fc_blind = forecast(m_moe, tri_hi; n_samples = 24, prompt_regime = nothing, seed = 7)
        fc_prompt = forecast(m_moe, tri_hi; n_samples = 24, prompt_regime = :filovirus, seed = 7)
        @test !isnothing(fc_blind.router_probs) && size(fc_blind.router_probs) == (N_EXPERTS, 3)
        @test all(x -> abs(x - 1.0f0) < 1e-4, sum(fc_blind.router_probs; dims = 1))
        @test size(fc_prompt.samples) == (24, N_HORIZONS, 3)
    end

    @testset "6. Action-Conditioned Counterfactuals, Residual-JEPA & Operational Disruptions" begin
        # 6a. Paired counterfactual simulator & operational disruptions
        sim_tr = simulate_action_dataset(4; seed = 301, include_combined = false)
        @test size(sim_tr.x_uni) == (N_UNI_FEATS, CTX_LEN, TREE_K, 4)
        @test size(sim_tr.act_hist) == (ACT_DIM, CTX_LEN, TREE_K, 4)
        @test size(sim_tr.act_plans) == (ACT_DIM, 4, 4, TREE_K, 4)
        @test size(sim_tr.y_branches) == (N_HORIZONS, 4, TREE_K, 4)
        @test sim_tr.plan_names == collect(ACTION_PLANS_TRAIN)
        @test all(isfinite, sim_tr.x_uni) && all(y -> y >= 0.0f0, sim_tr.y_branches)
        # All J counterfactual branches share identical nowcast truth on h = -5..-1
        for j in 2:4
            @test sim_tr.y_branches[1:5, j, :, :] == sim_tr.y_branches[1:5, 1, :, :]
        end

        sim_te = simulate_action_dataset(4; seed = 302, include_combined = true, disruptions = DISRUPTION_NAMES)
        sim_te_clean_only = simulate_action_dataset(4; seed = 302, include_combined = true, disruptions = (:clean,))
        # Isolated disruption RNG: requesting disruptions MUST NOT alter underlying truth or clean features (C2)
        @test sim_te.y_branches == sim_te_clean_only.y_branches
        @test sim_te.x_uni == sim_te_clean_only.x_uni
        @test size(sim_te.act_plans) == (ACT_DIM, 4, 5, TREE_K, 4)
        @test sim_te.plan_names == collect(ACTION_PLANS_TEST)
        for dname in DISRUPTION_NAMES
            dname === :clean && continue
            @test haskey(sim_te.disruptions, dname)
            @test all(isfinite, sim_te.disruptions[dname].x_uni)
            @test size(sim_te.disruptions[dname].x_uni) == size(sim_te.x_uni)
        end
        # Integer counts from exact inverse-CDF NB CRN (C9)
        @test all(y -> y == floor(y), sim_te.y_branches)

        # 6b. Misspecified causal Renewal baseline monotonicity under contact reduction
        cm_flat = reshape(sim_te.c_mack_now, 5, TREE_K * 4)
        ap_flat = reshape(sim_te.act_plans, ACT_DIM, 4, 5, TREE_K * 4)
        ren_log = compute_misspecified_renewal_base(cm_flat, ap_flat)
        @test size(ren_log) == (N_HORIZONS, 5, TREE_K * 4)
        @test all(isfinite, ren_log)
        @test all(ren_log[6:9, 2, :] .<= ren_log[6:9, 1, :] .+ 1.0f-5)

        # 6c. Zygote gradient finiteness for ActionEpiJEPA (constant-input-free & static ablation)
        rng = MersenneTwister(88)
        xb = sim_tr.x_uni[:, :, :, 1:2]
        ahb = sim_tr.act_hist[:, :, :, 1:2]
        apb = sim_tr.act_plans[:, :, :, :, 1:2]
        ytb = sim_tr.y_tfeats[:, :, :, :, 1:2]
        lvb = vec(sim_tr.levels[:, 1:2])
        eps_u = randn(rng, Float32, 8, TREE_K * 2)

        for static_flag in (false, true)
            abb = ActionEpiJEPA(; d_model = 16, d_latent_u = 8, n_heads = 2, static_to_encoder = static_flag)
            ps_a = ComponentArray(LuxCore.initialparameters(rng, abb))
            st_a = LuxCore.initialstates(rng, abb)
            (lv, _), back = Zygote.pullback(p -> action_elbo_loss(abb, xb, ahb, apb, ytb, lvb, eps_u, p, st_a), ps_a)
            @test isfinite(lv) && lv > 0.0f0
            gs = first(back((1.0f0, nothing)))
            @test all(isfinite, gs)
        end

        # 6d. End-to-end mini-train for :jepa, :residual_jepa, :jepa_no_whatif & :untrained_enc
        res_model = nothing
        for mode in (:jepa, :residual_jepa, :jepa_no_whatif, :untrained_enc)
            acfg = ActionConfig(
                mode = mode, d_model = 16, d_latent_u = 8, n_heads = 2, hidden_readout = 24,
                pretrain_epochs = 2, head_epochs = 2, tree_batch_size = 2, head_batch_size = 16,
                n_train_paths = 4, seed = 42, verbose = false,
            )
            am = fit_action_epijepa(sim_tr; config = acfg)
            @test length(am.history["readout_loss"]) == 2
            @test all(isfinite, am.history["readout_loss"])
            if mode === :untrained_enc
                @test isempty(am.history["backbone_loss"])
            else
                @test length(am.history["backbone_loss"]) == 2
                @test all(isfinite, am.history["backbone_loss"])
            end
            sc_clean = evaluate_counterfactuals(am, sim_te; disruption = :clean, n_samples = 16, seed = 7)
            sc_back = evaluate_counterfactuals(am, sim_te; disruption = :backlog, n_samples = 16, seed = 7)
            @test isfinite(sc_clean.mean_eff_mae) && isfinite(sc_clean.by_plan[:combined].eff_mae)
            @test isfinite(sc_back.mean_eff_mae) && 0.0 <= sc_clean.by_plan[:combined].eff_cov95 <= 1.0
            mode === :residual_jepa && (res_model = am)
        end

        # 6e. Counterfactual inference on a SurveillanceTriangle + JLD2 checkpoint round-trip
        series = zeros(Float64, 3, 20)
        for t in 1:20
            series[1, t] = 2000.0 + 300.0 * sin(2pi * t / 12)
            series[2, t] = 1200.0 + 180.0 * sin(2pi * t / 12)
            series[3, t] = 800.0 + 120.0 * sin(2pi * t / 12)
        end
        tri = SurveillanceTriangle(series; locations = ["Nat", "ProvA", "ProvB"], levels = [:country, :province, :province])
        plans = zeros(Float32, ACT_DIM, 4, 2, 3)
        plans[1, :, 2, :] .= 0.35f0  # Contact reduction
        plans[4, :, 2, :] .= 1.0f0   # Active indicator
        cfc = forecast_counterfactuals(res_model, tri, plans; plan_names = [:none, :contact], n_samples = 24, seed = 55)
        @test size(cfc.samples) == (24, N_HORIZONS, 2, 3)
        @test cfc.plan_names == [:none, :contact]
        @test all(isfinite, cfc.samples)

        # Odd n_samples support in both forecast_counterfactuals & evaluate_counterfactuals (C7)
        cfc_odd = forecast_counterfactuals(res_model, tri, plans; plan_names = [:none, :contact], n_samples = 5, seed = 55)
        @test size(cfc_odd.samples) == (5, N_HORIZONS, 2, 3)
        sc_odd = evaluate_counterfactuals(res_model, sim_te; disruption = :clean, n_samples = 5, seed = 7)
        @test isfinite(sc_odd.mean_eff_mae)
        @test_throws ArgumentError evaluate_counterfactuals(res_model, sim_tr; disruption = :nonexistent)
        @test_throws ArgumentError forecast_counterfactuals(res_model, tri, zeros(Float32, 3, 4, 2, 3))

        # Residual readout auto-computes renewal baseline when base_renewal_log=nothing (M18)
        f_tri = build_universal_features(tri)
        zc_t, zb_t, mup_t, lvp_t, _, _ = EpiJEPA.encode_and_prior(
            res_model.backbone, reshape(f_tri.x_uni, N_UNI_FEATS, CTX_LEN, 3, 1),
            zeros(Float32, ACT_DIM, CTX_LEN, 3, 1), reshape(plans, ACT_DIM, 4, 2, 3, 1),
            res_model.ps_backbone, res_model.st_backbone,
        )
        hp_t, _ = EpiJEPA.modulate_latents_paths(res_model.backbone, zb_t, reshape(mup_t, size(mup_t, 1), 1, 3), res_model.ps_backbone, res_model.st_backbone)
        dmu_auto, sig_auto, _ = forward_action_readout(
            res_model.readout, zc_t, hp_t, plans, f_tri.x_uni,
            f_tri.c_obs_now, f_tri.c_mack_now, f_tri.lag_now_norm,
            f_tri.log_anchor, f_tri.is_delayed, res_model.ps_readout, res_model.st_readout,
        )
        @test size(dmu_auto) == (N_HORIZONS, 1, 2, 3) && all(isfinite, dmu_auto) && all(isfinite, sig_auto)

        mktempdir() do tmp
            ck = joinpath(tmp, "test_action_epijepa.jld2")
            save_model(ck, res_model)
            loaded = load_model(ck)
            @test loaded isa ActionJEPAModel
            cfc2 = forecast_counterfactuals(loaded, tri, plans; plan_names = [:none, :contact], n_samples = 24, seed = 55)
            @test maximum(abs.(cfc.samples .- cfc2.samples)) == 0.0
        end
    end
end
