"""Multi-Factor Kronecker Copula Reconciliation, Multi-Level Matured-Only Simplex ACI
(`MultiLevelACIState`), and Scale-Weighted Tukey 2-Way Robust Median Polish
(`median_polish_2way`, `nowcast_crossed_hierarchy`) for Crossed `S × A` Reporting-Triangle
Hierarchies in Pure Julia.

Extends [`Coupled3DModel`](@ref) from 1D panels to two-way crossed `S × A` hierarchies
(e.g., `16 States × 6 Age Strata = 96` leaves → `16` state totals + `6` age totals → `1`
national total = `119` coherent series):

  1. **Orthogonal 3-Factor & Causal Kronecker Schaake-Shuffle Copula**
     ([`recouple_crossed_3factor_schaake`](@ref)):
     Uses variance shares `(w_g, w_s, w_a)` on the capped 3-simplex `Delta_3` plus causal
     unit-diagonal SPD Cholesky factors `L_row`, `L_col` to preserve exact unit latent
     variance `Var(Z_{s,a}) = 1` and bit-exact leaf marginals (`max|sorted_diff| == 0.0`)
     while reconciling all four hierarchy levels simultaneously.
  2. **Strictly Matured-Only Multi-Level `MultiLevelACIState`**:
     Updates `(w_g, w_s, w_a)` strictly from matured National, Row, and Column coverage
     residuals (`origin_step + d_act <= current_step`) with exact Euclidean projection
     ([`project_capped_simplex`](@ref)) onto `Delta_3`.
  3. **Scale-Weighted Tukey 2-Way Robust Median Polish** ([`median_polish_2way`](@ref)):
     Decomposes the `S × A` causal deficit matrix `Z_{s,a} = mu + alpha_s + beta_a + gamma_{s,a}`
     using strictly causal pre-edge scale weights `sqrt(settled_scale)` to cleanly separate
     synchronized national holidays (`mu`), whole-row outages (`alpha_s`), whole-column outages
     (`beta_a`), and single-cell faults (`gamma_{s,a}`)—even when a state outage occurs during
     a nationwide holiday.
"""

# ==============================================================================
# 1. Capped Simplex Projection & Causal SPD Unit-Diagonal Cholesky
# ==============================================================================

"""
    project_capped_simplex(v; cap=0.98)

Exact Euclidean projection of `v` onto the capped simplex `{w >= 0 : sum(w) <= cap}`
(Duchi et al., 2008).
"""
function project_capped_simplex(v::AbstractVector{<:Real}; cap::Float64 = 0.98)
    w = max.(Float64.(v), 0.0)
    s = sum(w)
    s <= cap && return w
    u = sort(w; rev = true)
    cssv = cumsum(u) .- cap
    rho = 1
    for i in eachindex(u)
        if u[i] - cssv[i] / i > 0.0
            rho = i
        end
    end
    theta = cssv[rho] / rho
    return max.(w .- theta, 0.0)
end

"""
    spd_unit_cholesky(corr_mat; shrink=0.25)

Shrink a symmetric empirical correlation matrix toward `I`, enforce strict positive
definiteness with exact unit diagonal, and return its lower Cholesky factor `L`
(`(L * L')[i, i] == 1.0`).
"""
function spd_unit_cholesky(corr_mat::AbstractMatrix{<:Real}; shrink::Float64 = 0.25)
    n = size(corr_mat, 1)
    size(corr_mat, 2) == n || throw(ArgumentError("corr_mat must be square, got $(size(corr_mat))"))
    C = (1.0 - shrink) .* clamp.(Float64.(corr_mat), -0.95, 0.95) .+ shrink .* Matrix{Float64}(I, n, n)
    C = 0.5 .* (C .+ C')
    for i in 1:n
        C[i, i] = 1.0
    end
    eig = eigen(Symmetric(C))
    vals = max.(eig.values, 1e-4)
    C_spd = eig.vectors * Diagonal(vals) * eig.vectors'
    d = sqrt.(max.(diag(C_spd), 1e-8))
    C_spd ./= (d * d')
    for i in 1:n
        C_spd[i, i] = 1.0
    end
    return Matrix(cholesky(Symmetric(C_spd)).L)
end

# ==============================================================================
# 2. Orthogonal 3-Factor & Kronecker Schaake-Shuffle Copula (Bit-Exact Marginals)
# ==============================================================================

"""
    recouple_crossed_3factor_schaake(leaf_draws, w_g, w_s, w_a; L_row=nothing, L_col=nothing, seed=42)

Apply a variance-preserving 3-factor (or Kronecker) Gaussian-factor rank-order copula on
raw `Float64` leaf trajectories `leaf_draws::Array{Float64, 4}` of shape `(S, A, M, w_len)`.

Guarantees bit-exact leaf marginal invariance (`max|sorted_diff| == 0.0`) across all
`S × A` leaves and exact unit latent variance `Var(Z_{s,a}) = 1.0`.
"""
function recouple_crossed_3factor_schaake(
    leaf_draws::Array{Float64,4},
    w_g::Real,
    w_s::Real,
    w_a::Real;
    L_row::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    L_col::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    seed::Int = 42,
)
    S, A, M, w_len = size(leaf_draws)
    wp = project_capped_simplex(Float64[w_g, w_s, w_a]; cap = 0.985)
    wg, ws, wa = wp[1], wp[2], wp[3]
    we = max(1.0 - wg - ws - wa, 1e-6)

    rng = MersenneTwister(seed)
    half = cld(M, 2)

    g_h = randn(rng, half)
    eta_g = vcat(g_h, -g_h)[1:M]

    s_h = randn(rng, S, half)
    eta_s = hcat(s_h, -s_h)[:, 1:M]
    !isnothing(L_row) && (eta_s = Float64.(L_row) * eta_s)

    a_h = randn(rng, A, half)
    eta_a = hcat(a_h, -a_h)[:, 1:M]
    !isnothing(L_col) && (eta_a = Float64.(L_col) * eta_a)

    e_h = randn(rng, S, A, half)
    eta_e = cat(e_h, -e_h; dims = 3)[:, :, 1:M]

    hw = w_len == 1 ? [1.0] : collect(range(0.5, 2.0; length = w_len))
    hw ./= sum(hw)

    sg, ss, sa, se = sqrt(wg), sqrt(ws), sqrt(wa), sqrt(we)
    out = similar(leaf_draws)
    for s in 1:S, a in 1:A
        raw = @view leaf_draws[s, a, :, :]
        ls = log1p.(max.(raw, 0.0))
        med = [median(@view ls[:, h]) for h in 1:w_len]
        sd = [max(std(@view(ls[:, h]); corrected = false), 0.05) for h in 1:w_len]
        tscore = zeros(Float64, M)
        for m in 1:M, h in 1:w_len
            tscore[m] += ((ls[m, h] - med[h]) / sd[h]) * hw[h]
        end
        tord = sortperm(tscore)

        z_sa = Float64[sg * eta_g[m] + ss * eta_s[s, m] + sa * eta_a[a, m] + se * eta_e[s, a, m] for m in 1:M]
        zord = sortperm(z_sa)
        zranks = Vector{Int}(undef, M)
        for (ri, om) in enumerate(zord)
            zranks[om] = ri
        end

        for m in 1:M, h in 1:w_len
            out[s, a, m, h] = raw[tord[zranks[m]], h]
        end
    end
    return out
end

"""
    audit_crossed_marginal_invariance(a, b)

Verify bit-exact marginal preservation across all `S × A` leaves and horizons (`max|sorted_diff| == 0.0`).
"""
function audit_crossed_marginal_invariance(a::Array{Float64,4}, b::Array{Float64,4})
    S, A, _, H = size(a)
    md = 0.0
    for s in 1:S, ag in 1:A, h in 1:H
        d = maximum(abs.(sort(@view a[s, ag, :, h]) .- sort(@view b[s, ag, :, h])))
        d > md && (md = d)
    end
    return md
end

# ==============================================================================
# 3. Scale-Weighted Tukey 2-Way Robust Median Polish
# ==============================================================================

"""
    weighted_median(vals, weights)

Compute the exact weighted median (50% cumulative weight point); reduces to standard median
for equal weights.
"""
function weighted_median(vals::AbstractVector{<:Real}, weights::AbstractVector{<:Real})
    v = Float64.(vals)
    w = max.(Float64.(weights), 0.0)
    tot = sum(w)
    tot <= 1e-12 && return median(v)
    ord = sortperm(v)
    acc = 0.0
    half = 0.5 * tot
    for idx in ord
        acc += w[idx]
        if acc >= half
            return v[idx]
        end
    end
    return v[ord[end]]
end

"""
    median_polish_2way(Z; weights=nothing, n_iter=6)

Decompose an `S × A` causal deficit matrix `Z_{s,a} = mu + alpha_s + beta_a + gamma_{s,a}`
via scale-weighted Tukey 2-way robust median polish.

Returns `(mu, alpha, beta, gamma)` separating global synchronized holidays (`mu`),
whole-row outages (`alpha`), whole-column outages (`beta`), and single-cell faults (`gamma`).
"""
function median_polish_2way(
    Z::AbstractMatrix{<:Real};
    weights::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    n_iter::Int = 6,
)
    S, A = size(Z)
    R = Float64.(copy(Z))
    W = isnothing(weights) ? ones(Float64, S, A) : max.(Float64.(weights), 1e-6)
    row_w = vec(sum(W; dims = 2))
    col_w = vec(sum(W; dims = 1))

    mu = 0.0
    alpha = zeros(Float64, S)
    beta = zeros(Float64, A)

    for _ in 1:n_iter
        # Row sweep
        for s in 1:S
            rm = weighted_median(@view(R[s, :]), @view(W[s, :]))
            R[s, :] .-= rm
            alpha[s] += rm
        end
        med_a = weighted_median(alpha, row_w)
        alpha .-= med_a
        mu += med_a

        # Column sweep
        for a in 1:A
            cm = weighted_median(@view(R[:, a]), @view(W[:, a]))
            R[:, a] .-= cm
            beta[a] += cm
        end
        med_b = weighted_median(beta, col_w)
        beta .-= med_b
        mu += med_b
    end

    return (mu = mu, alpha = alpha, beta = beta, gamma = R)
end

# ==============================================================================
# 4. Zero-Shot Crossed 4D Hierarchical Nowcasting & Audits
# ==============================================================================

struct CrossedHierarchyForecast
    row_names::Vector{String}
    col_names::Vector{String}
    horizons::Vector{Int}
    leaf_samples::Array{Float64,4}        # (S, A, M, w_len)
    indep_leaf_samples::Array{Float64,4}  # (S, A, M, w_len)
    row_samples::Array{Float64,3}         # (S, M, w_len)
    col_samples::Array{Float64,3}         # (A, M, w_len)
    total_samples::Matrix{Float64}        # (M, w_len)
    observed_trunc::Array{Float64,3}      # (S, A, w_len)
    w_simplex::Vector{Float64}            # [w_g, w_s, w_a]
    L_row::Matrix{Float64}
    L_col::Matrix{Float64}
    polish::NamedTuple{(:mu, :alpha, :beta, :gamma),Tuple{Float64,Vector{Float64},Vector{Float64},Matrix{Float64}}}
    active_gates::Matrix{Float64}         # (S, A)
end

struct CrossedHierarchyScoreSummary
    leaf_log_wis::Float64
    leaf_cov95::Float64
    row_new_log_wis::Float64
    row_new_cov95::Float64
    col_new_log_wis::Float64
    col_new_cov95::Float64
    total_new_log_wis::Float64
    total_new_cov95::Float64
    total_all_log_wis::Float64
    total_all_cov95::Float64
end

"""
    nowcast_crossed_hierarchy(nc_model, grid; row_names=nothing, col_names=nothing, n_samples=160, w_override=nothing, use_kronecker=true, enable_2way_rescue=true, seed=42)

Zero-shot 4-level coherent probabilistic nowcasting over an `S × A` crossed matrix of
[`ReportingTriangle2D`](@ref) streams (`Leaf → Row + Col → Total`).

- Enforces strict causal wedge masking (`t + d - 1 <= T`) on every cell simultaneously.
- Estimates causal 3-tier correlations `(rho_within_row, rho_within_col, rho_cross)` and
  causal row/column Cholesky factors `L_row`, `L_col` strictly from settled pre-edge rows.
- Optionally applies scale-weighted 2-way median polish + cross-margin peer rescue
  (`enable_2way_rescue=true`), separating national holidays (`mu`), whole-row outages (`alpha`),
  whole-column outages (`beta`), and single-cell faults (`gamma`).
- Applies bit-exact raw-count 3-factor / Kronecker Schaake-Shuffle copula coupling, guaranteeing
  `max|sorted_diff| == 0.0` across all inactive leaves and exact monotonicity `Y >= C_obs`
  at all four aggregation levels.
"""
function nowcast_crossed_hierarchy(
    nc_model::NowcastJEPAModel,
    grid::Matrix{ReportingTriangle2D};
    row_names::Union{Nothing,Vector{String}} = nothing,
    col_names::Union{Nothing,Vector{String}} = nothing,
    n_samples::Int = 160,
    w_override::Union{Nothing,AbstractVector{<:Real}} = nothing,
    use_kronecker::Bool = true,
    enable_2way_rescue::Bool = true,
    seed::Int = 42,
)
    S, A = size(grid)
    S >= 2 && A >= 2 || throw(ArgumentError("Crossed hierarchy requires S >= 2 and A >= 2, got ($S, $A)"))
    d_act = grid[1, 1].d_act
    is_daily = grid[1, 1].is_daily
    T = size(grid[1, 1].n_obs, 1)
    w_len = d_act - 1
    n_set = max(4, T - d_act + 1)

    rnames = isnothing(row_names) ? ["Row$s" for s in 1:S] : row_names
    cnames = isnothing(col_names) ? ["Col$a" for a in 1:A] : col_names

    indep_draws = zeros(Float64, S, A, n_samples, w_len)
    c_obs_w = zeros(Float64, S, A, w_len)
    diag_z = zeros(Float64, S, A)
    lag0_z = zeros(Float64, S, A)
    lag0_z3 = zeros(Float64, S, A)
    probe_p = zeros(Float64, S, A)
    settled_scale = zeros(Float64, S, A)
    g_ind = zeros(Float64, S, A)
    settled_log = zeros(Float64, S, A, n_set)
    c_full_grid = zeros(Float64, S, A, T)

    idx = 0
    for s in 1:S, a in 1:A
        tri = grid[s, a]
        N_obs = _causal_wedge_mask(tri.n_obs, d_act)
        tri_c = ReportingTriangle2D(N_obs; is_daily = tri.is_daily, start_dow = tri.start_dow, location = tri.location)

        fc = nowcast(nc_model, tri_c; n_samples = n_samples, seed = seed + 13 * idx)
        indep_draws[s, a, :, :] .= fc.samples

        c_full = vec(sum(N_obs; dims = 2))
        c_full_grid[s, a, :] .= c_full
        c_obs_w[s, a, :] .= c_full[(T - w_len + 1):T]

        y_set = c_full[1:n_set]
        settled_scale[s, a] = max(median(@view y_set[max(1, n_set - 9):n_set]), 0.25)
        settled_log[s, a, :] .= _smooth_1d_causal(log1p.(max.(y_set, 0.0)), is_daily ? 7 : 3)

        surp = compute_causal_latent_surprise(nc_model, tri_c)
        diag_z[s, a] = surp.diag_z[end]
        lag0_z[s, a] = surp.lag0_z[end]
        lag0_z3[s, a] = maximum(@view surp.lag0_z[max(1, end - 2):end])
        probe_p[s, a] = surp.probe_p[end]

        l_ref = log1p(max(mean(@view y_set[max(1, n_set - 3):n_set]), 0.0))
        g_ind[s, a] = median(log1p.(max.(@view(fc.samples[:, w_len]), 0.0))) - l_ref
        idx += 1
    end

    # Strictly causal 3-tier correlations & Row/Col Cholesky factors from settled trajectories
    function _corr2(x::AbstractVector{Float64}, y::AbstractVector{Float64})
        xc = x .- mean(x)
        yc = y .- mean(y)
        nx, ny = norm(xc), norm(yc)
        (nx < 1e-6 || ny < 1e-6) && return 0.0
        return clamp(dot(xc, yc) / (nx * ny), -1.0, 1.0)
    end

    ws_v, wa_v, cr_v = Float64[], Float64[], Float64[]
    active_cells = [(s, a) for s in 1:S for a in 1:A if settled_scale[s, a] >= 1.5]
    if length(active_cells) < 4
        active_cells = [(s, a) for s in 1:S for a in 1:A]
    end
    for i in 1:length(active_cells)
        s1, a1 = active_cells[i]
        for j in (i + 1):length(active_cells)
            s2, a2 = active_cells[j]
            c = _corr2(@view(settled_log[s1, a1, :]), @view(settled_log[s2, a2, :]))
            if s1 == s2
                push!(ws_v, c)
            elseif a1 == a2
                push!(wa_v, c)
            else
                push!(cr_v, c)
            end
        end
    end
    rho_ws = isempty(ws_v) ? 0.35 : mean(ws_v)
    rho_wa = isempty(wa_v) ? 0.25 : mean(wa_v)
    rho_cr = isempty(cr_v) ? 0.20 : mean(cr_v)

    w_sim = if isnothing(w_override)
        project_capped_simplex(Float64[max(rho_cr, 0.05), max(rho_ws - rho_cr, 0.05), max(rho_wa - rho_cr, 0.05)]; cap = 0.96)
    else
        project_capped_simplex(Float64.(w_override); cap = 0.985)
    end

    # Row & Column settled correlation Cholesky factors
    row_trajs = Matrix{Float64}(undef, S, n_set)
    for s in 1:S
        tot_s = vec(sum(@view(c_full_grid[s, :, 1:n_set]); dims = 1))
        row_trajs[s, :] .= _smooth_1d_causal(log1p.(max.(tot_s, 0.0)), is_daily ? 7 : 3)
    end
    col_trajs = Matrix{Float64}(undef, A, n_set)
    for a in 1:A
        tot_a = vec(sum(@view(c_full_grid[:, a, 1:n_set]); dims = 1))
        col_trajs[a, :] .= _smooth_1d_causal(log1p.(max.(tot_a, 0.0)), is_daily ? 7 : 3)
    end
    C_row = Matrix{Float64}(I, S, S)
    for i in 1:S, j in (i + 1):S
        c = max(_corr2(@view(row_trajs[i, :]), @view(row_trajs[j, :])), 0.0)
        C_row[i, j] = C_row[j, i] = c
    end
    C_col = Matrix{Float64}(I, A, A)
    for i in 1:A, j in (i + 1):A
        c = max(_corr2(@view(col_trajs[i, :]), @view(col_trajs[j, :])), 0.0)
        C_col[i, j] = C_col[j, i] = c
    end
    L_row = spd_unit_cholesky(C_row; shrink = 0.25)
    L_col = spd_unit_cholesky(C_col; shrink = 0.25)

    # Scale-weighted Tukey 2-way median polish on causal deficit severity matrix
    Z = max.(diag_z, lag0_z3) .+ 1.5 .* max.(probe_p .- 0.35, 0.0)
    cell_w = sqrt.(max.(settled_scale, 0.05))
    pol = median_polish_2way(Z; weights = cell_w, n_iter = 6)

    out_base = copy(indep_draws)
    active_gates = zeros(Float64, S, A)

    if enable_2way_rescue
        rel_w = exp.(-0.90 .* max.(Z .- 0.9, 0.0)) .* cell_w
        tau_r, tau_c, tau_cell = 1.65, 1.65, 2.40
        for s in 1:S, a in 1:A
            (max(diag_z[s, a], lag0_z[s, a], lag0_z3[s, a]) < 1.25 && probe_p[s, a] < 0.42) && continue
            r_flag = max(pol.alpha[s] - tau_r, 0.0)
            c_flag = max(pol.beta[a] - tau_c, 0.0)
            ce_flag = max(pol.gamma[s, a] - tau_cell, 0.0)
            (r_flag <= 0.0 && c_flag <= 0.0 && ce_flag <= 0.0) && continue

            w_sa = copy(@view rel_w[:, a]); w_sa[s] = 0.0
            g_same_col = sum(w_sa) > 1e-6 ? sum(w_sa .* @view(g_ind[:, a])) / sum(w_sa) : g_ind[s, a]
            w_ss = copy(@view rel_w[s, :]); w_ss[a] = 0.0
            g_same_row = sum(w_ss) > 1e-6 ? sum(w_ss .* @view(g_ind[s, :])) / sum(w_ss) : g_ind[s, a]

            if r_flag >= c_flag && r_flag >= ce_flag
                g_target = g_same_col
                g_gate = 1.0 / (1.0 + exp(-1.8 * (pol.alpha[s] - tau_r - 0.35)))
            elseif c_flag >= r_flag && c_flag >= ce_flag
                g_target = g_same_row
                g_gate = 1.0 / (1.0 + exp(-1.8 * (pol.beta[a] - tau_c - 0.35)))
            else
                ws_tot, wa_tot = sum(w_sa), sum(w_ss)
                g_target = (ws_tot + wa_tot) > 1e-6 ? (ws_tot * g_same_col + wa_tot * g_same_row) / (ws_tot + wa_tot) : g_ind[s, a]
                g_gate = 1.0 / (1.0 + exp(-1.6 * (pol.gamma[s, a] - tau_cell - 0.35)))
            end

            delta_g = clamp(g_target - g_ind[s, a], -0.4, 2.2)
            delta_g <= 0.05 && continue
            active_gates[s, a] = g_gate

            ls = log1p.(max.(@view(out_base[s, a, :, :]), 0.0))
            for (h_off, decay) in ((0, 1.0), (1, 0.50), (2, 0.25))
                h = w_len - h_off
                h < 1 && continue
                med_h = median(@view ls[:, h])
                shift = g_gate * decay * delta_g
                infl = 1.0 + 0.35 * g_gate * decay
                for m in 1:n_samples
                    l_new = med_h + shift + infl * (ls[m, h] - med_h)
                    out_base[s, a, m, h] = max(expm1(clamp(l_new, 0.0, 14.0)), c_obs_w[s, a, h])
                end
            end
        end
    end

    coupled = recouple_crossed_3factor_schaake(
        out_base, w_sim[1], w_sim[2], w_sim[3];
        L_row = use_kronecker ? L_row : nothing,
        L_col = use_kronecker ? L_col : nothing,
        seed = seed + 999,
    )

    row_s = dropdims(sum(coupled; dims = 2); dims = 2)      # (S, M, w_len)
    col_s = dropdims(sum(coupled; dims = 1); dims = 1)      # (A, M, w_len)
    tot_s = dropdims(sum(coupled; dims = (1, 2)); dims = (1, 2)) # (M, w_len)

    return CrossedHierarchyForecast(
        rnames, cnames, collect(-(w_len - 1):0),
        coupled, indep_draws, row_s, col_s, tot_s, c_obs_w,
        w_sim, L_row, L_col, pol, active_gates,
    )
end

"""
    audit_crossed_hierarchy_invariance(nc_model, raw_grid; is_daily=false, start_dow=0, n_samples=32, seed=777)

Overwrite every unobserved lower-right future cell (`t + d - 1 > T`) across all `S × A`
triangles simultaneously to `99_999.0` and return `max|Δ|` between coupled posterior draws.
Must equal `0.0` exactly.
"""
function audit_crossed_hierarchy_invariance(
    nc_model::NowcastJEPAModel,
    raw_grid::Matrix{<:AbstractMatrix{<:Real}};
    is_daily::Bool = false,
    start_dow::Int = 0,
    n_samples::Int = 32,
    seed::Int = 777,
)
    S, A = size(raw_grid)
    g0 = Matrix{ReportingTriangle2D}(undef, S, A)
    g1 = Matrix{ReportingTriangle2D}(undef, S, A)
    for s in 1:S, a in 1:A
        m0 = Float64.(raw_grid[s, a])
        m1 = copy(m0)
        T, D = size(m0)
        for t in 1:T, d in 1:D
            if t + d - 1 > T
                m1[t, d] = 99_999.0
            end
        end
        g0[s, a] = ReportingTriangle2D(m0; is_daily = is_daily, start_dow = start_dow, location = "R$(s)_C$(a)")
        g1[s, a] = ReportingTriangle2D(m1; is_daily = is_daily, start_dow = start_dow, location = "R$(s)_C$(a)")
    end
    fc0 = nowcast_crossed_hierarchy(nc_model, g0; n_samples = n_samples, seed = seed)
    fc1 = nowcast_crossed_hierarchy(nc_model, g1; n_samples = n_samples, seed = seed)
    return maximum(abs.(fc0.leaf_samples .- fc1.leaf_samples))
end

function evaluate_crossed_hierarchy(
    fc::CrossedHierarchyForecast,
    y_leaf::Array{<:Real,3}; # (S, A, w_len)
    use_indep::Bool = false,
)
    sk = use_indep ? fc.indep_leaf_samples : fc.leaf_samples
    S, A, _, w_len = size(sk)
    y_row = dropdims(sum(Float64.(y_leaf); dims = 2); dims = 2)
    y_col = dropdims(sum(Float64.(y_leaf); dims = 1); dims = 1)
    y_tot = dropdims(sum(Float64.(y_leaf); dims = (1, 2)); dims = (1, 2))

    row_s = dropdims(sum(sk; dims = 2); dims = 2)
    col_s = dropdims(sum(sk; dims = 1); dims = 1)
    tot_s = dropdims(sum(sk; dims = (1, 2)); dims = (1, 2))

    lf_lw, lf_c95 = Float64[], Float64[]
    for s in 1:S, a in 1:A, h in 1:w_len
        r = score_wis_23(@view(sk[s, a, :, h]), Float64(y_leaf[s, a, h]))
        push!(lf_lw, r.log_wis); push!(lf_c95, r.cov95)
    end
    rw_lw, rw_c95 = Float64[], Float64[]
    for s in 1:S
        r = score_wis_23(@view(row_s[s, :, w_len]), y_row[s, w_len])
        push!(rw_lw, r.log_wis); push!(rw_c95, r.cov95)
    end
    cl_lw, cl_c95 = Float64[], Float64[]
    for a in 1:A
        r = score_wis_23(@view(col_s[a, :, w_len]), y_col[a, w_len])
        push!(cl_lw, r.log_wis); push!(cl_c95, r.cov95)
    end
    ta_lw, ta_c95 = Float64[], Float64[]
    for h in 1:w_len
        r = score_wis_23(@view(tot_s[:, h]), y_tot[h])
        push!(ta_lw, r.log_wis); push!(ta_c95, r.cov95)
    end
    tn = score_wis_23(@view(tot_s[:, w_len]), y_tot[w_len])

    return CrossedHierarchyScoreSummary(
        mean(lf_lw), mean(lf_c95),
        mean(rw_lw), mean(rw_c95),
        mean(cl_lw), mean(cl_c95),
        tn.log_wis, tn.cov95,
        mean(ta_lw), mean(ta_c95),
    )
end

# ==============================================================================
# 5. Strictly Matured-Only Online Multi-Level ACI on the Capped 3-Simplex
# ==============================================================================

"""
    MultiLevelACIState(; w_init=[0.25, 0.35, 0.15], gamma_g=0.35, gamma_s=0.65, gamma_a=0.55, cap=0.98)

Strictly matured-only online adaptive calibration of the 3-factor copula simplex weights
`(w_g, w_s, w_a)` across National (Total), Row (State), and Column (Age) aggregation levels.
Updates occur ONLY once `origin_step + d_act <= current_step`, projecting onto the capped
3-simplex `{w >= 0 : sum(w) <= cap}` while leaving every leaf marginal bit-exact.
"""
mutable struct MultiLevelACIState
    w::Vector{Float64}
    gamma_g::Float64
    gamma_s::Float64
    gamma_a::Float64
    cap::Float64
    pending::Vector{Tuple{Int,Int,Vector{Float64},Vector{Float64},Float64,Matrix{Float64},Matrix{Float64},Vector{Float64}}}
    w_history::Vector{Vector{Float64}}
end

function MultiLevelACIState(;
    w_init::AbstractVector{<:Real} = Float64[0.25, 0.35, 0.15],
    gamma_g::Float64 = 0.35,
    gamma_s::Float64 = 0.65,
    gamma_a::Float64 = 0.55,
    cap::Float64 = 0.98,
)
    w0 = project_capped_simplex(w_init; cap = cap)
    return MultiLevelACIState(
        w0, gamma_g, gamma_s, gamma_a, cap,
        Tuple{Int,Int,Vector{Float64},Vector{Float64},Float64,Matrix{Float64},Matrix{Float64},Vector{Float64}}[],
        Vector{Float64}[copy(w0)],
    )
end

function _multilevel_err_sig(samples_1d::AbstractVector{Float64}, y_true::Float64)
    q025, q975 = quantile(samples_1d, 0.025), quantile(samples_1d, 0.975)
    q100, q900 = quantile(samples_1d, 0.100), quantile(samples_1d, 0.900)
    e95 = (q025 <= y_true <= q975) ? 0.0 : 1.0
    e80 = (q100 <= y_true <= q900) ? 0.0 : 1.0
    return 0.65 * (e95 - 0.05) + 0.35 * (e80 - 0.20)
end

function record_multilevel_aci!(
    st::MultiLevelACIState,
    origin_step::Int,
    d_act::Int,
    y_row_new::AbstractVector{<:Real},
    y_col_new::AbstractVector{<:Real},
    y_tot_new::Real,
    row_new_draws::AbstractMatrix{<:Real}, # (S, M)
    col_new_draws::AbstractMatrix{<:Real}, # (A, M)
    tot_new_draws::AbstractVector{<:Real}, # (M,)
)
    push!(st.pending, (
        origin_step, d_act,
        Float64.(y_row_new), Float64.(y_col_new), Float64(y_tot_new),
        Float64.(row_new_draws), Float64.(col_new_draws), Float64.(tot_new_draws),
    ))
    return st
end

function consume_matured_multilevel_aci!(st::MultiLevelACIState, current_step::Int)
    keep = eltype(st.pending)[]
    for item in st.pending
        orig_step, d_act, y_r, y_c, y_t, d_r, d_c, d_t = item
        if orig_step + d_act <= current_step
            r_tot = _multilevel_err_sig(d_t, y_t)
            r_row = mean(_multilevel_err_sig(@view(d_r[s, :]), y_r[s]) for s in eachindex(y_r))
            r_col = mean(_multilevel_err_sig(@view(d_c[a, :]), y_c[a]) for a in eachindex(y_c))
            w_cand = Float64[
                st.w[1] + st.gamma_g * r_tot,
                st.w[2] + st.gamma_s * r_row,
                st.w[3] + st.gamma_a * r_col,
            ]
            st.w = project_capped_simplex(w_cand; cap = st.cap)
            push!(st.w_history, copy(st.w))
        else
            push!(keep, item)
        end
    end
    st.pending = keep
    return copy(st.w)
end
