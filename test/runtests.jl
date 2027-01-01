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

    @testset "7. Long-Horizon (104w -> 26w) Multi-Stream Seasonal JEPA" begin
        # 7a. Multi-scale causal featurizer (full multi-stream, cases-only, short-context padding)
        rng = MersenneTwister(401)
        cases_120 = zeros(Float64, 4, 120)
        ww_120 = fill(NaN, 4, 120)
        var_120 = fill(NaN, 4, 120)
        woy_120 = Float64[mod(t - 1, 52) for t in 1:120]
        for k in 1:4, t in 1:120
            cases_120[k, t] = round(250.0 * (1.0 + 0.6 * cos(2pi * t / 52.1775)) + 15.0 * k)
            t % 5 != 0 && (ww_120[k, t] = 3.5 * cases_120[k, t] + 10.0)
            t % 4 != 0 && (var_120[k, t] = 1.0 / (1.0 + exp(-0.15 * (t - 105))))
        end
        xt_all, la_all, fw_all = build_multiscale_features(
            cases_120; week_of_year = woy_120, wastewater = ww_120, variant = var_120, root_idx = 1
        )
        @test size(xt_all) == (N_MS_FEATS, N_MS_TOKENS, 4)
        @test size(la_all) == (4,) && size(fw_all) == (H_LONG,)
        @test all(isfinite, xt_all) && all(isfinite, la_all)
        @test all(xt_all[19, 1:N_COARSE, :] .== 0.0f0) && all(xt_all[19, (N_COARSE + 1):end, :] .== 1.0f0)
        @test xt_all[22, end, 1] == 1.0f0 && all(xt_all[22, end, 2:4] .== 0.0f0)

        xt_cases, _, fw_nocal = build_multiscale_features(cases_120[:, 1:60]; root_idx = 1)
        @test size(xt_cases) == (N_MS_FEATS, N_MS_TOKENS, 4)
        @test all(xt_cases[9:14, :, :] .== 0.0f0) && all(fw_nocal .== -1.0f0)

        # 7b. Strictly causal Level-Anchored Climatology mean & volatility ramp + causal novel-variant tracker
        mu_cl, sig_cl = compute_causal_seasonal_base_and_spread(cases_120[:, 1:CTX_LONG])
        @test size(mu_cl) == (H_LONG, 4) && size(sig_cl) == (H_LONG, 4)
        @test all(isfinite, mu_cl) && all(s -> 0.05f0 <= s <= 1.30f0, sig_cl)

        # Multi-lineage strict causal novelty tracker: lineage 2 sweeps from 0 -> 1 around t = 40
        lin_shares = zeros(Float64, 2, 2, 60)
        for t in 1:60
            p2 = 1.0 / (1.0 + exp(-0.35 * (t - 40)))
            lin_shares[1, :, t] .= 1.0 - p2
            lin_shares[2, :, t] .= p2
        end
        p_nov = compute_causal_novel_variant(lin_shares; lookback = 16, thresh = 0.05)
        @test size(p_nov) == (2, 60)
        @test all(isnan, p_nov[:, 1:16])
        @test p_nov[1, 40] > 0.45 && p_nov[1, 47] > 0.90 && p_nov[1, 60] < 0.05
        # Strictly causal: perturbing t > 42 cannot alter p_nov[:, 1:42]
        lin_pert = copy(lin_shares)
        lin_pert[:, :, 43:60] .= 0.5
        p_nov_pert = compute_causal_novel_variant(lin_pert; lookback = 16, thresh = 0.05)
        @test p_nov_pert[:, 17:42] == p_nov[:, 17:42]

        # 7c. Multi-year multi-stream simulator (Exp 23b cross-modal prior, Exp 22b binary prior & 5-view paired test)
        ds_tr = simulate_long_horizon_dataset(; n_trees = 8, seed = 402, stream_aligned = true, cross_modal_prior = true, modality_dropout = true)
        @test size(ds_tr.x_tok) == (N_MS_FEATS, N_MS_TOKENS, K_LONG, 8)
        @test size(ds_tr.y_fut) == (H_LONG, K_LONG, 8)
        @test size(ds_tr.cases_ctx) == (K_LONG, CTX_LONG, 8)
        @test all(y -> y >= 0.0f0 && y == floor(y), ds_tr.y_fut)
        @test isempty(ds_tr.views)
        # Cross-modal prior emits neutral lineage turnover (has_variant == 1) on non-escape regimes too
        ds_bin = simulate_long_horizon_dataset(; n_trees = 4, seed = 402, stream_aligned = true, cross_modal_prior = false, modality_dropout = true)
        @test size(ds_bin.x_tok) == (N_MS_FEATS, N_MS_TOKENS, K_LONG, 4)

        ds_te = simulate_long_horizon_dataset(; n_trees = 4, seed = 403, cross_modal_prior = true, modality_dropout = false)
        for v in MODALITY_VIEWS
            @test haskey(ds_te.views, v) && size(ds_te.views[v]) == size(ds_te.x_tok)
        end
        @test all(ds_te.views[:cases_only][9:14, :, :, :] .== 0.0f0)
        @test all(ds_te.views[:ww_outage][11, (N_MS_TOKENS - 3):N_MS_TOKENS, :, :] .== 0.0f0)

        # 7d. Zero-initialized StreamGatedPeakReadout exact climatology identity + Zygote gradients
        bb = MultiModalSeasonalJEPA(; d_model = 16, d_latent_u = 8, n_heads = 2)
        ro = StreamGatedPeakReadout(; d_model = 16, hidden = 24, stream_gated = true)
        ps_bb = ComponentArray(LuxCore.initialparameters(rng, bb))
        st_bb = LuxCore.initialstates(rng, bb)
        ps_ro = ComponentArray(LuxCore.initialparameters(rng, ro))
        st_ro = LuxCore.initialstates(rng, ro)

        xb = ds_tr.x_tok[:, :, :, 1:2]
        fwb = ds_tr.future_woy[:, 1:2]
        ytb = ds_tr.y_tfeats[:, :, :, 1:2]
        eps_u = randn(rng, Float32, 8, K_LONG * 2)
        noise = randn(rng, Float32, N_MS_FEATS, N_MS_TOKENS, K_LONG * 2)
        (lv_bb, _), back_bb = Zygote.pullback(p -> long_horizon_elbo_loss(bb, xb, fwb, ytb, eps_u, noise, p, st_bb), ps_bb)
        @test isfinite(lv_bb) && lv_bb > 0.0f0
        @test all(isfinite, first(back_bb((1.0f0, nothing))))

        zc, zb, mup, lvp, ff, _ = encode_and_prior(bb, xb, fwb, ps_bb, LuxCore.testmode(st_bb))
        hp, _ = modulate_latents_paths(bb, zb, reshape(mup, 8, 1, K_LONG * 2), ps_bb, LuxCore.testmode(st_bb))
        cl_b, sg_b = compute_causal_seasonal_base_and_spread(ds_tr.cases_ctx[:, :, 1:2])
        cl_2d = reshape(cl_b, H_LONG, K_LONG * 2)
        sg_2d = reshape(sg_b, H_LONG, K_LONG * 2)
        xf = reshape(xb, N_MS_FEATS, N_MS_TOKENS, K_LONG * 2)
        anc_v = vec(ds_tr.log_anchor[:, 1:2])
        dmu0, sig0, msh0, _ = forward_long_readout(ro, zc, hp, xf, anc_v, ff, ps_ro, st_ro; base_clim_log = cl_2d, base_sig_h = sg_2d)
        @test maximum(abs.(msh0)) == 0.0f0
        @test maximum(abs.(dropdims(sig0; dims = 2) .- clamp.(sg_2d, 0.03f0, 1.80f0))) < 1e-6

        z_raw = randn(rng, Float32, H_LONG, 4, K_LONG * 2)
        hp4, _ = modulate_latents_paths(bb, zb, randn(rng, Float32, 8, 4, K_LONG * 2), ps_bb, LuxCore.testmode(st_bb))
        is_r = vec(xf[22, end, :])
        hv = zeros(Float32, K_LONG * 2)
        hw_on = ones(Float32, K_LONG * 2)
        hw_off = zeros(Float32, K_LONG * 2)
        yfb = reshape(ds_tr.y_fut[:, :, 1:2], H_LONG, K_LONG * 2)
        # Biomarker-aware shrinkage: active WW disables no_bio penalty cleanly
        msh_nz = fill(0.5f0, H_LONG, 4, K_LONG * 2)
        dmu_tmp = zeros(Float32, H_LONG, 4, K_LONG * 2)
        sig_tmp = fill(0.2f0, H_LONG, 4, K_LONG * 2)
        l_nobio = long_horizon_proper_loss(ro, dmu_tmp, sig_tmp, msh_nz, yfb, anc_v, is_r, hv, z_raw, ps_ro; has_ww_node = hw_off, shrink_weight = 0.05f0)
        l_withww = long_horizon_proper_loss(ro, dmu_tmp, sig_tmp, msh_nz, yfb, anc_v, is_r, hv, z_raw, ps_ro; has_ww_node = hw_on, shrink_weight = 0.05f0)
        @test abs((l_nobio - l_withww) - 0.05f0 * 0.25f0) < 1e-5
        (lv_ro, _), back_ro = Zygote.pullback(ps_ro) do p
            dmu, sig, msh, st_r = forward_long_readout(ro, zc, hp4, xf, anc_v, ff, p, st_ro; base_clim_log = cl_2d, base_sig_h = sg_2d)
            l = long_horizon_proper_loss(ro, dmu, sig, msh, yfb, anc_v, is_r, hv, z_raw, p; has_ww_node = hw_off)
            return l, st_r
        end
        @test isfinite(lv_ro) && lv_ro > 0.0f0
        @test all(isfinite, first(back_ro((1.0f0, nothing))))

        # 7e. End-to-end mini-train (:stream_gated_jepa, :ungated_residual_jepa, :direct_stream_gated)
        sg_model = nothing
        for mode in (:stream_gated_jepa, :ungated_residual_jepa, :direct_stream_gated)
            lcfg = LongHorizonConfig(
                mode = mode, d_model = 16, d_latent_u = 8, n_heads = 2, hidden_readout = 24,
                pretrain_epochs = 2, head_epochs = 2, tree_batch_size = 2, head_batch_size = 16,
                n_train_paths = 4, seed = 42, verbose = false,
            )
            lm = fit_long_horizon_epijepa(ds_tr, lcfg)
            @test all(isfinite, lm.history["readout_loss"])
            if mode === :direct_stream_gated
                @test isempty(lm.history["backbone_loss"]) && length(lm.history["readout_loss"]) == 4
            else
                @test length(lm.history["backbone_loss"]) == 2 && length(lm.history["readout_loss"]) == 2
            end
            fc_t = forecast_long_horizon(lm, ds_te, 1; view = :all_streams, n_samples = 16, seed = 9)
            @test size(fc_t.samples) == (16, H_LONG, K_LONG) && all(isfinite, fc_t.samples)
            mode === :stream_gated_jepa && (sg_model = lm)
        end

        # 7f. Cases-only K=1 & odd n_samples, Seasonal Climatology, scoring, causal audit & v2 JLD2 round-trip
        fc_k1 = forecast_long_horizon(sg_model, cases_120[1:1, 1:CTX_LONG]; week_of_year = woy_120[1:CTX_LONG], n_samples = 5, seed = 11)
        @test size(fc_k1.samples) == (5, H_LONG, 1) && all(isfinite, fc_k1.samples)

        fc_te = forecast_long_horizon(sg_model, ds_te, 1; view = :cases_only, n_samples = 24, seed = 12)
        fc_cl = baseline_seasonal_climatology(ds_te.cases_ctx[:, :, 1]; n_samples = 24, seed = 12)
        sc_lh = evaluate_long_horizon(fc_te, Float64.(ds_te.y_fut[:, :, 1]); baseline = fc_cl)
        @test sc_lh.n_scored == H_LONG * K_LONG && isfinite(sc_lh.wis_all) && isfinite(sc_lh.rel_wis_all) && isfinite(sc_lh.peak_height_log_mae)
        @test length(sc_lh.log_wis_by_h) == H_LONG

        # Non-tautological future-data perturbation audit across all 3 streams
        max_lh_diff = audit_long_horizon_causality(
            sg_model, cases_120;
            week_of_year = woy_120, wastewater = ww_120, variant = var_120,
            origin_t = CTX_LONG, n_samples = 16, seed = 7,
        )
        @test max_lh_diff == 0.0

        mktempdir() do tmp
            ck = joinpath(tmp, "test_long_horizon_epijepa.jld2")
            save_model(ck, sg_model)
            loaded = load_model(ck)
            @test loaded isa LongHorizonJEPAModel
            fc2 = forecast_long_horizon(loaded, ds_te, 1; view = :cases_only, n_samples = 24, seed = 12)
            @test maximum(abs.(fc_te.samples .- fc2.samples)) == 0.0
        end
    end

    @testset "8. Compositional Universal NowcastJEPA" begin
        rng = MersenneTwister(808)

        # 8a. Swappable AbstractDynamicsPrior + CustomDynamicsPrior plug-in
        custom_sir = CustomDynamicsPrior() do r, T, sc, is_d
            Float64[max(1.0, sc * (1.0 + 0.4 * sin(2pi * t / (is_d ? 40.0 : 12.0)))) for t in 1:T]
        end
        priors = vcat(default_dynamics_priors(), AbstractDynamicsPrior[custom_sir])
        for dp in priors
            y_wk = sample_incidence(dp, rng, 36, 150.0, false)
            y_dy = sample_incidence(dp, rng, 36, 150.0, true)
            @test length(y_wk) == 36 && all(x -> isfinite(x) && x >= 0.0, y_wk)
            @test length(y_dy) == 36 && all(x -> isfinite(x) && x >= 0.0, y_dy)
        end

        # 8b. CompositionalReportingPrior + ReportingTriangle2D strict causality
        rep = CompositionalReportingPrior()
        y_ex = sample_incidence(SeasonalSIRSPrior(), rng, 36, 300.0, true)
        N_full, meta = apply_reporting_prior(rep, rng, y_ex, 14; is_daily = true, start_dow = 2)
        @test size(N_full) == (36, 14) && all(x -> isfinite(x) && x >= 0.0, N_full)
        @test isapprox(vec(sum(N_full; dims = 2)), meta.y_settled; atol = 1e-6)

        N_win = N_full[(end - T_CTX_NC + 1):end, :]
        tri = ReportingTriangle2D(N_win; is_daily = true, start_dow = 6, location = "TestHosp")
        for t in 1:T_CTX_NC, d in 1:14
            t + d - 1 > T_CTX_NC && @test tri.n_obs[t, d] == 0.0
        end
        f_nc = build_nowcast_features(tri; include_diag = false)
        @test size(f_nc.x_cell) == (N_CELL_FEATS, D_MAX_NC, T_CTX_NC)
        @test size(f_nc.x_row) == (N_ROW_FEATS, T_CTX_NC)
        @test all(isfinite, f_nc.x_cell) && all(isfinite, f_nc.x_row) && isfinite(f_nc.log_anchor)

        # 8c. Compositional dataset + two-stage pure-JEPA training + monotonic nowcasting + baselines
        ds_nc = simulate_nowcast_dataset(24; dynamics_priors = priors, reporting_prior = rep, seed = 809)
        @test size(ds_nc.x_cell) == (N_CELL_FEATS, D_MAX_NC, T_CTX_NC, 24)
        @test all(isfinite, ds_nc.x_cell) && all(isfinite, ds_nc.y_tfeats)

        nc_cfg = NowcastConfig(
            d_cell = 16, d_model = 24, d_latent_u = 6, n_heads = 2, hidden_readout = 24,
            pretrain_epochs = 2, head_epochs = 2, batch_size = 8, head_batch_size = 8,
            n_train_paths = 6, include_diag = false, verbose = false, seed = 810,
        )
        nc_model = fit_nowcast_jepa(ds_nc; config = nc_cfg)
        @test length(nc_model.history["backbone_loss"]) == 2 && all(isfinite, nc_model.history["backbone_loss"])
        @test length(nc_model.history["readout_loss"]) == 2 && all(isfinite, nc_model.history["readout_loss"])

        # Monotonicity guarantee (Y_t >= C_obs_t) on BOTH daily (d_act=14) and weekly (d_act=5) triangles
        fc_dy = nowcast(nc_model, tri; n_samples = 24, seed = 11)
        @test size(fc_dy.samples) == (24, 13) && all(isfinite, fc_dy.samples)
        for j in 1:13
            @test all(fc_dy.samples[:, j] .>= fc_dy.observed_trunc[j] - 1e-8)
        end

        N_wk, meta_wk = apply_reporting_prior(rep, rng, sample_incidence(WavePlateauPrior(), rng, 32, 200.0, false), 5; is_daily = false)
        tri_wk = ReportingTriangle2D(N_wk; is_daily = false, location = "TestWk")
        fc_wk = nowcast(nc_model, tri_wk; n_samples = 25, seed = 12)  # odd n_samples check
        @test size(fc_wk.samples) == (25, 4) && all(isfinite, fc_wk.samples)
        for j in 1:4
            @test all(fc_wk.samples[:, j] .>= fc_wk.observed_trunc[j] - 1e-8)
        end

        # Causal baselines & proper scoring
        fc_mk = baseline_mack_nowcast(tri_wk; n_samples = 25, seed = 12)
        fc_em = baseline_empirical_dow_nowcast(tri_wk; n_samples = 25, seed = 12)
        sc_nc = evaluate_nowcast(fc_wk, meta_wk.y_settled[(end - 3):end]; baseline = fc_mk)
        sc_em = evaluate_nowcast(fc_em, meta_wk.y_settled[(end - 3):end]; baseline = fc_mk)
        @test isfinite(sc_nc.wis) && isfinite(sc_nc.rel_wis) && isfinite(sc_nc.log_wis) && isfinite(sc_nc.energy_score_log)
        @test 0.0 <= sc_nc.cov95 <= 1.0 && 0.0 <= sc_nc.mce11 <= 1.0 && isfinite(sc_em.rel_wis)

        # Bit-for-bit lower-right future-cell causal invariance audit
        @test audit_nowcast_invariance(nc_model, N_win; is_daily = true, start_dow = 6) == 0.0
        @test audit_nowcast_invariance(nc_model, N_wk; is_daily = false) == 0.0

        # Portable schema_version = 2 JLD2 round-trip
        mktempdir() do tmp
            ck = joinpath(tmp, "test_nowcast_jepa.jld2")
            save_model(ck, nc_model)
            loaded = load_model(ck)
            @test loaded isa NowcastJEPAModel
            fc_wk2 = nowcast(loaded, tri_wk; n_samples = 25, seed = 12)
            @test maximum(abs.(fc_wk.samples .- fc_wk2.samples)) == 0.0
        end

        # 8d. Zero-label latent-surprise anomaly gating (`Gated-FullWindow+U`) & pathologies
        tri_drop90 = apply_surveillance_pathology(tri_wk, :lag0_drop_90)
        tri_drop100 = apply_surveillance_pathology(tri_wk, :lag0_drop_100)
        tri_freeze = apply_surveillance_pathology(tri_wk, :holiday_freeze_2)
        @test all(tri_drop100.n_obs[(end - 2):end, 1] .== 0.0)
        @test tri_freeze.n_obs[end, 1] == 0.0 && tri_freeze.n_obs[end - 1, 2] == 0.0

        diag_clean = compute_causal_latent_surprise(nc_model, tri_wk)
        diag_frz = compute_causal_latent_surprise(nc_model, tri_freeze)
        @test length(diag_clean.gate) == size(tri_wk.n_obs, 1)
        @test all(x -> 0.0 <= x <= 1.0, diag_clean.gate)
        @test all(x -> isfinite(x) && x >= 0.0, diag_frz.diag_z)
        @test diag_frz.diag_z[end] >= diag_clean.diag_z[end]

        # Inactive deadzone pass-through reproduces `nowcast` bit-for-bit
        gcfg_hi = LatentSurpriseGateConfig(deadzone = 1e6)
        fc_g_off, d_off = nowcast_gated(nc_model, tri_wk; config = gcfg_hi, n_samples = 24, seed = 21)
        fc_u_ref = nowcast(nc_model, tri_wk; n_samples = 24, seed = 21)
        @test d_off.max_gate_edge == 0.0
        @test maximum(abs.(fc_g_off.samples .- fc_u_ref.samples)) == 0.0

        # Active FullWindow+U gating preserves received-floor monotonicity (Y_t >= C_obs_rec)
        gcfg_on = LatentSurpriseGateConfig(deadzone = 0.0, midpoint = 0.1, full_window_dispersion = true, gamma_u = 1.25)
        fc_g_on, d_on = nowcast_gated(nc_model, tri_drop100; config = gcfg_on, n_samples = 30, seed = 22)
        @test d_on.max_gate_edge > 0.0
        @test size(fc_g_on.samples) == (30, 4) && all(isfinite, fc_g_on.samples)
        for j in 1:4
            @test all(fc_g_on.samples[:, j] .>= fc_g_on.observed_trunc[j] - 1e-8)
        end

        # Bit-for-bit future-data causal invariance for gated path
        @test audit_gated_nowcast_invariance(nc_model, N_win; is_daily = true, start_dow = 6, config = gcfg_on) == 0.0
        @test audit_gated_nowcast_invariance(nc_model, N_wk; is_daily = false, config = gcfg_on) == 0.0

        # 8e. Unified Nowcast-to-Forecast (`UnifiedForecastModel`) + Prospective JEPA-TTT
        ds_uni = simulate_unified_nowcast_forecast_dataset(16; dynamics_priors = priors, reporting_prior = rep, seed = 820)
        umodel = fit_unified_forecast(nc_model, ds_uni; hidden = 24, epochs = 2, batch_size = 8, n_train_paths = 6, seed = 821)
        @test length(umodel.history) == 2 && all(isfinite, umodel.history)

        ufc = nowcast_and_forecast(umodel, tri_wk; gated = false, n_samples = 24, seed = 31)
        @test size(ufc.nowcast_samples) == (24, 4) && size(ufc.forecast_samples) == (24, H_UNI_FC)
        @test size(ufc.joint_samples) == (24, 4 + H_UNI_FC) && all(isfinite, ufc.joint_samples)
        @test audit_unified_invariance(umodel, N_wk; is_daily = false, gated = false) == 0.0
        @test audit_unified_invariance(umodel, N_wk; is_daily = false, gated = true) == 0.0

        # Strictly causal prospective TTT (only reads matured past targets)
        ttt = ProspectiveTTTState(H_UNI_FC)
        for o in 1:4
            update_prospective_ttt!(ttt, o, ufc.forecast_samples, fill(180.0, H_UNI_FC))
        end
        b_early, s_early = prospective_ttt_params(ttt, 5, 5)
        @test all(b_early .== 0.0) && all(s_early .== 1.0)  # none matured yet at cur_idx=5!
        b_mat, s_mat = prospective_ttt_params(ttt, 20, 5)
        @test all(isfinite, b_mat) && all(x -> 0.7 <= x <= 1.9, s_mat)
        ufc_ttt = nowcast_and_forecast(umodel, tri_wk; ttt = ttt, cur_idx = 20, n_samples = 24, seed = 31)
        @test all(isfinite, ufc_ttt.forecast_samples)

        # 8f. Action-Conditioned Reporting-Triangle Counterfactuals (`TriangleActionModel`)
        ds_act = simulate_triangle_action_dataset(16; reporting_prior = rep, seed = 830)
        amodel = fit_triangle_action(nc_model, ds_act; d_hid = 24, epochs = 2, batch_size = 8, n_train_paths = 6, seed = 831)
        @test length(amodel.history) == 2 && all(isfinite, amodel.history)

        plan_zero = zeros(Float64, TRI_ACT_DIM, H_UNI_FC)
        cf0 = forecast_triangle_counterfactual(amodel, tri_wk, plan_zero; n_samples = 24, seed = 41)
        @test maximum(abs.(cf0.ite_log_mean)) == 0.0  # Exact structural zero-treatment constraint!
        @test maximum(abs.(cf0.samples_action .- cf0.samples_baseline)) == 0.0

        plan_bundle = repeat([0.35, 0.30, 0.40, 0.0], 1, H_UNI_FC)
        cf_b = forecast_triangle_counterfactual(amodel, tri_drop100, plan_bundle; gated = true, gate_config = gcfg_on, n_samples = 24, seed = 42)
        @test size(cf_b.samples_action) == (24, H_UNI_FC) && all(isfinite, cf_b.samples_action)

        # 8g. Coupled 3D Multi-Location/Multi-Pathogen JEPA, Coupled-ACI & Mixed-Frequency Fusion
        ds_c3 = simulate_coupled_panel_dataset(nc_model, 12; K = 4, dynamics_priors = priors, reporting_prior = rep, n_ind_samples = 24, seed = 840)
        @test size(ds_c3.peer_feats) == (D_PEER_COUPLED, 4, 12)
        @test all(isfinite, ds_c3.peer_feats) && all(isfinite, ds_c3.q_grid)

        c3_model = fit_coupled_nowcast_jepa(nc_model, ds_c3; d_sp = 24, n_heads = 2, epochs = 2, batch_size = 6, n_train_paths = 8, seed = 841)
        @test length(c3_model.history) == 2 && all(isfinite, c3_model.history)

        # Build a 4-unit coupled weekly panel
        raw_mats = Matrix{Float64}[]
        tris_c3 = ReportingTriangle2D[]
        y_u_mat = zeros(Float64, 4, 4)
        for u in 1:4
            yu = sample_incidence(WavePlateauPrior(), rng, T_CTX_NC + 2, 180.0 + 40.0 * u, false)
            Nu, mu = apply_reporting_prior(rep, rng, yu, 5; is_daily = false)
            Nw = copy(Nu[(end - T_CTX_NC + 1):end, :])
            push!(raw_mats, Nw)
            push!(tris_c3, ReportingTriangle2D(Nw; is_daily = false, location = "Region$u"))
            y_u_mat[u, :] .= mu.y_settled[(end - 3):end]
        end

        fc_c3 = nowcast_coupled(c3_model, tris_c3; n_samples = 40, seed = 51, uncorrelated_fallback = false)
        @test size(fc_c3.coupled_samples) == (4, 40, 4)
        @test size(fc_c3.aggregate_samples) == (40, 4)
        @test all(isfinite, fc_c3.coupled_samples)
        # Exact monotonicity floor Y_k >= C_obs_k across all K units
        for k in 1:4, h in 1:4
            @test all(fc_c3.coupled_samples[k, :, h] .>= fc_c3.observed_trunc[k, h] - 1e-8)
        end
        # Exact multi-unit causal invariance (0.0) & bit-exact clean marginal invariance (0.0)
        @test audit_coupled_invariance(c3_model, raw_mats; is_daily = false, n_samples = 32, seed = 77) == 0.0
        @test audit_clean_marginal_invariance(fc_c3) == 0.0

        # Exact Schaake-Shuffle marginal bijection under arbitrary lambda_t
        rc_draws = recouple_schaake_shuffle(fc_c3.coupled_samples, fc_c3.observed_trunc, 0.85; spread_mult = 1.0, seed = 99)
        for k in 1:4, h in 1:4
            @test maximum(abs.(sort(@view rc_draws[k, :, h]) .- sort(@view fc_c3.coupled_samples[k, :, h]))) == 0.0
        end
        sc_c3 = evaluate_coupled_nowcast(fc_c3, y_u_mat, vec(sum(y_u_mat; dims = 1)); target_k = 1)
        @test isfinite(sc_c3.unit_log_wis) && isfinite(sc_c3.agg_log_wis) && isfinite(sc_c3.tgt_new_log_wis)

        # Strictly matured-only Online Coupled-ACI (`CoupledACIState`)
        aci = CoupledACIState(lambda_init = 0.0, gamma = 0.45)
        record_coupled_aci!(aci, 10, 5, 10_000.0, fill(100.0, 40))  # guaranteed miss!
        @test consume_matured_coupled_aci!(aci, 14) == 0.0          # not matured yet (10 + 5 > 14)!
        @test consume_matured_coupled_aci!(aci, 15) > 0.0           # matured at step 15 -> lambda rises!

        # Mixed-frequency Daily (d=14) + Weekly (d=5) fusion
        fc_mf = nowcast_mixed_frequency(c3_model, [tri], tris_c3[1:2]; n_samples = 32, seed = 61)
        @test size(fc_mf.coupled_samples) == (3, 32, 4) && all(isfinite, fc_mf.coupled_samples)
        for k in 1:3, h in 1:4
            @test all(fc_mf.coupled_samples[k, :, h] .>= fc_mf.observed_trunc[k, h] - 1e-8)
        end

        # 8h. Multi-Factor Kronecker Copula, MultiLevel-ACI & Scale-Weighted 2-Way Median Polish
        # Simplex projection & SPD unit-diagonal Cholesky
        wp = project_capped_simplex([0.6, 0.5, 0.4]; cap = 0.98)
        @test all(wp .>= 0.0) && isapprox(sum(wp), 0.98; atol = 1e-12)
        @test project_capped_simplex([0.2, 0.3, 0.1]; cap = 0.98) == [0.2, 0.3, 0.1]
        C_emp = [1.0 0.85 0.40; 0.85 1.0 0.50; 0.40 0.50 1.0]
        L_spd = spd_unit_cholesky(C_emp; shrink = 0.25)
        @test all(i -> isapprox((L_spd * L_spd')[i, i], 1.0; atol = 1e-10), 1:3)

        # Exact 4-regime separation of Tukey 2-way robust median polish (S=4, A=4)
        Z_hol = fill(4.0, 4, 4)
        p_hol = median_polish_2way(Z_hol)
        @test isapprox(p_hol.mu, 4.0; atol = 1e-12)
        @test maximum(abs.(p_hol.alpha)) < 1e-12 && maximum(abs.(p_hol.beta)) < 1e-12 && maximum(abs.(p_hol.gamma)) < 1e-12

        Z_row = copy(Z_hol); Z_row[2, :] .+= 5.0
        p_row = median_polish_2way(Z_row)
        @test isapprox(p_row.mu, 4.0; atol = 1e-12) && isapprox(p_row.alpha[2], 5.0; atol = 1e-12)
        @test maximum(abs.(p_row.beta)) < 1e-12 && maximum(abs.(p_row.gamma)) < 1e-12

        Z_col = copy(Z_hol); Z_col[:, 3] .+= 6.0
        p_col = median_polish_2way(Z_col)
        @test isapprox(p_col.mu, 4.0; atol = 1e-12) && isapprox(p_col.beta[3], 6.0; atol = 1e-12)
        @test maximum(abs.(p_col.alpha)) < 1e-12 && maximum(abs.(p_col.gamma)) < 1e-12

        Z_cell = copy(Z_hol); Z_cell[1, 4] += 7.0
        p_cell = median_polish_2way(Z_cell)
        @test isapprox(p_cell.mu, 4.0; atol = 1e-12) && isapprox(p_cell.gamma[1, 4], 7.0; atol = 1e-12)
        @test maximum(abs.(p_cell.alpha)) < 1e-12 && maximum(abs.(p_cell.beta)) < 1e-12

        # Crossed 3 x 3 reporting-triangle hierarchy (9 leaves -> 3 rows + 3 cols -> 1 total)
        raw_grid = Matrix{Matrix{Float64}}(undef, 3, 3)
        tri_grid = Matrix{ReportingTriangle2D}(undef, 3, 3)
        y_leaf_3x3 = zeros(Float64, 3, 3, 4)
        for s in 1:3, a in 1:3
            y_sa = sample_incidence(WavePlateauPrior(), rng, T_CTX_NC + 2, 80.0 + 30.0 * s + 15.0 * a, false)
            N_sa, m_sa = apply_reporting_prior(rep, rng, y_sa, 5; is_daily = false)
            Nw = copy(N_sa[(end - T_CTX_NC + 1):end, :])
            raw_grid[s, a] = Nw
            tri_grid[s, a] = ReportingTriangle2D(Nw; is_daily = false, location = "S$(s)_A$(a)")
            y_leaf_3x3[s, a, :] .= m_sa.y_settled[(end - 3):end]
        end

        fc_4d = nowcast_crossed_hierarchy(nc_model, tri_grid; n_samples = 36, enable_2way_rescue = false, seed = 71)
        @test size(fc_4d.leaf_samples) == (3, 3, 36, 4)
        @test size(fc_4d.row_samples) == (3, 36, 4)
        @test size(fc_4d.col_samples) == (3, 36, 4)
        @test size(fc_4d.total_samples) == (36, 4)
        @test all(isfinite, fc_4d.leaf_samples)
        # Bit-exact leaf marginal preservation across all 9 leaves & exact additive coherence!
        @test audit_crossed_marginal_invariance(fc_4d.indep_leaf_samples, fc_4d.leaf_samples) == 0.0
        @test maximum(abs.(dropdims(sum(fc_4d.row_samples; dims = 1); dims = 1) .- fc_4d.total_samples)) < 1e-9
        @test maximum(abs.(dropdims(sum(fc_4d.col_samples; dims = 1); dims = 1) .- fc_4d.total_samples)) < 1e-9
        # Exact 9-triangle simultaneous causal invariance (0.0)
        @test audit_crossed_hierarchy_invariance(nc_model, raw_grid; is_daily = false, n_samples = 24, seed = 72) == 0.0
        sc_4d = evaluate_crossed_hierarchy(fc_4d, y_leaf_3x3)
        @test isfinite(sc_4d.leaf_log_wis) && isfinite(sc_4d.row_new_log_wis) && isfinite(sc_4d.col_new_log_wis) && isfinite(sc_4d.total_new_log_wis)

        # Strictly matured-only MultiLevelACIState on the capped 3-simplex
        ml_aci = MultiLevelACIState(w_init = [0.0, 0.0, 0.0], cap = 0.98)
        record_multilevel_aci!(
            ml_aci, 10, 5,
            fill(5000.0, 3), fill(5000.0, 3), 15000.0,
            fill(100.0, 3, 36), fill(100.0, 3, 36), fill(300.0, 36),
        )
        @test consume_matured_multilevel_aci!(ml_aci, 14) == [0.0, 0.0, 0.0]  # not matured yet!
        w_after = consume_matured_multilevel_aci!(ml_aci, 15)
        @test all(w_after .> 0.0) && sum(w_after) <= 0.98 + 1e-12

        # 8i. Multi-Modal Wastewater + Clinical Reporting-Triangle Fusion (`RatioAnchoredWWCalibrator`)
        rng_ww = MersenneTwister(850)
        T_ww = 90
        # Synthetic leading wastewater (2-week biological lead) + drifting IHR + clinical reporting lapse!
        ww_sig = Float64[10.0 * exp(0.8 * sin(2pi * t / 26.0) + 0.1 * randn(rng_ww)) for t in 1:T_ww]
        y_true_ww = Float64[
            500.0 * (ww_sig[max(1, t - 2)] / 10.0)^0.9 * exp(-0.004 * t + 0.08 * randn(rng_ww))
            for t in 1:T_ww
        ]
        # Inject a 55% reporting-mandate collapse starting at week 72!
        y_rep_ww = copy(y_true_ww)
        y_rep_ww[72:84] .*= 0.42
        N_ww_full, _ = apply_reporting_prior(rep, rng_ww, y_rep_ww, 5; is_daily = false)

        cal_ww = RatioAnchoredWWCalibrator(max_lead = 3, min_init_pts = 16, freeze_thresh = 0.38)
        for t_step in 30:80
            update_ww_calibrator!(cal_ww, t_step, 5, y_rep_ww[1:(t_step - 5)], ww_sig[1:t_step])
        end
        @test cal_ww.is_fitted && cal_ww.rho_growth > 0.65 && cal_ww.tau_hat == 2
        @test cal_ww.is_frozen  # Automatically froze alpha(t) when reporting collapsed at week 72!

        # Exact dual-stream (Clinical Wedge + Future Wastewater) causal invariance == 0.0
        N_win_ww = copy(N_ww_full[(80 - T_CTX_NC + 1):80, :])
        @test audit_ww_triangle_invariance(nc_model, N_win_ww, y_rep_ww, ww_sig, 80; is_daily = false, n_samples = 32, seed = 88) == 0.0

        # Multi-modal nowcast detects collapse (D_edge > 0, pi_hat < 0.7) and preserves physical floor
        tri_ww = ReportingTriangle2D(N_win_ww; is_daily = false, location = "WW_Test")
        nc_ww = nowcast_with_wastewater(nc_model, tri_ww, cal_ww, 80, ww_sig; n_samples = 48, seed = 89)
        @test size(nc_ww.samples) == (48, 4) && all(isfinite, nc_ww.samples)
        @test nc_ww.D_edge > 0.35 && nc_ww.pi_hat < 0.75
        for h in 1:4
            @test all(nc_ww.samples[:, h] .>= nc_ww.observed_trunc[h] - 1e-8)
        end

        # Zero-bias growth-anchored h = 1..4 forecast on clean origin t = 65
        cal_clean = RatioAnchoredWWCalibrator(max_lead = 3, min_init_pts = 16)
        update_ww_calibrator!(cal_clean, 65, 5, y_rep_ww[1:60], ww_sig[1:65])
        tri_cl = ReportingTriangle2D(copy(N_ww_full[(65 - T_CTX_NC + 1):65, :]); is_daily = false, location = "WW_Clean")
        fc_ww = forecast_with_wastewater(nc_model, tri_cl, cal_clean, 65, ww_sig; H = 4, n_samples = 48, seed = 90)
        @test size(fc_ww.samples) == (48, 4) && all(isfinite, fc_ww.samples) && all(fc_ww.samples .>= 0.0)

        # 8j. Multi-Region Spatial Copula Counterfactual Auditing & Live Rollout Monitoring
        rng_cf = MersenneTwister(860)
        K_cf, T_pre_cf, H_cf = 10, 156, 52
        woy_all = Int[((t - 1) % 52) + 1 for t in 1:(T_pre_cf + H_cf)]
        # Shared national seasonal epidemic factor + state-level noise so states co-move realistically
        nat_wave = Float64[0.35 * sin(2pi * t / 104.0) + 0.15 * randn(rng_cf) for t in 1:(T_pre_cf + H_cf)]
        panel_cf = zeros(Float64, K_cf, T_pre_cf + H_cf)
        for k in 1:K_cf
            scale_k = 120.0 + 45.0 * k
            for t in 1:(T_pre_cf + H_cf)
                seas = 0.85 * sin(2pi * (woy_all[t] - 1) / 52.0)
                panel_cf[k, t] = max(round(scale_k * exp(seas + nat_wave[t] + 0.18 * randn(rng_cf))), 0.0)
            end
        end
        pre_cf = panel_cf[:, 1:T_pre_cf]
        fut_placebo = panel_cf[:, (T_pre_cf + 1):end]
        fut_vaccine = round.(fut_placebo .* 0.35)  # Strong -65% national vaccine rollout!

        cf_res = forecast_spatial_counterfactual(pre_cf, woy_all[1:T_pre_cf], woy_all[(T_pre_cf + 1):end]; n_samples = 120, seed = 861)
        @test size(cf_res.indep_state_samples) == (K_cf, 120, H_cf)
        @test size(cf_res.coupled_state_samples) == (K_cf, 120, H_cf)
        @test size(cf_res.coupled_national_samples) == (120, H_cf)
        # Bit-exact state marginal preservation (0.0) and exact future-data causal invariance (0.0)!
        @test audit_spatial_marginal_bijection(cf_res.indep_state_samples, cf_res.coupled_state_samples) == 0.0
        @test audit_spatial_counterfactual_invariance(panel_cf, woy_all, T_pre_cf + 1, H_cf; n_samples = 64, seed = 862) == 0.0
        # Coupled national intervals are wider than independent sums under positive spatial co-movement
        iqr_ind = mean(quantile(@view(cf_res.indep_national_samples[:, h]), 0.975) - quantile(@view(cf_res.indep_national_samples[:, h]), 0.025) for h in 1:H_cf)
        iqr_cop = mean(quantile(@view(cf_res.coupled_national_samples[:, h]), 0.975) - quantile(@view(cf_res.coupled_national_samples[:, h]), 0.025) for h in 1:H_cf)
        @test iqr_cop > iqr_ind

        # Placebo vs. real vaccine audit
        ev_pl_cop = evaluate_spatial_counterfactual(cf_res.coupled_state_samples, fut_placebo)
        ev_vx_cop = evaluate_spatial_counterfactual(cf_res.coupled_state_samples, fut_vaccine)
        @test isfinite(ev_pl_cop.nat_wk_log_wis) && ev_pl_cop.nat_cum_sig_neg == false
        @test ev_vx_cop.nat_cum_sig_neg == true && ev_vx_cop.pct_change < -45.0 && ev_vx_cop.cases_averted_ci95[1] > 0.0

        # Baselines (:seasonal_clim, :its_harmonic) run cleanly
        cf_its = forecast_spatial_counterfactual(pre_cf, woy_all[1:T_pre_cf], woy_all[(T_pre_cf + 1):end]; method = :its_harmonic, n_samples = 60, seed = 863)
        @test all(isfinite, cf_its.coupled_national_samples)

        # Live right-truncated rollout monitoring + multi-triangle causal wedge invariance == 0.0
        raw_tris_lr = Matrix{Float64}[]
        tris_lr = ReportingTriangle2D[]
        for k in 1:4
            Nk, _ = apply_reporting_prior(rep, rng_cf, vec(panel_cf[k, 1:(T_pre_cf + 1)]), 5; is_daily = false)
            Nw = copy(Nk[(end - T_CTX_NC + 1):end, :])
            push!(raw_tris_lr, Nw)
            push!(tris_lr, ReportingTriangle2D(Nw; is_daily = false, location = "State$k"))
        end
        lr_res = monitor_live_rollout_nowcast(nc_model, tris_lr, panel_cf[1:4, 1:T_pre_cf], woy_all[1:T_pre_cf], woy_all[T_pre_cf + 1]; n_samples = 64, seed = 864)
        @test isfinite(lr_res.raw_att_log) && isfinite(lr_res.nowcast_att_log)
        @test abs(lr_res.nowcast_att_log) < abs(lr_res.raw_att_log) + 0.5
        @test audit_live_rollout_invariance(nc_model, raw_tris_lr, panel_cf[1:4, 1:T_pre_cf], woy_all[1:T_pre_cf], woy_all[T_pre_cf + 1]; n_samples = 32, seed = 865) == 0.0
    end
end
