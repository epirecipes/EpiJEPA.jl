"""Idiomatic `Lux.jl` building blocks for `EpiJEPA.jl`:
  - `MultiHeadAttentionLux` (pure `NNlib.batched_mul` self- and cross-attention, 100% Zygote-safe)
  - `TransformerBlockLux` (Pre-LayerNorm transformer encoder block)
  - `CrossAttentionBlockLux` (Pre-LayerNorm cross-attention decoder block)
  - `MultiDepthTemporalEncoder` (V-JEPA 2.1 multi-depth shallow + deep fusion)
  - `CrossLocationGraphBlock` (`AllPairs` spatial graph attention across locations in a tree)
  - `AutoregressiveHorizonPredictor` (Phase 1 nowcast de-truncation -> Phase 2 AR rollout `h = 0..+3`)
  - `CompleteWeekTargetEncoder` (observation-only target patch encoder)
"""

struct MultiHeadAttentionLux{Q,K,V,O} <: LuxCore.AbstractLuxContainerLayer{(:q_proj, :k_proj, :v_proj, :out_proj)}
    d_model::Int
    n_heads::Int
    q_proj::Q
    k_proj::K
    v_proj::V
    out_proj::O
end

function MultiHeadAttentionLux(d_model::Int, n_heads::Int)
    d_model % n_heads == 0 || throw(ArgumentError("d_model ($d_model) must be divisible by n_heads ($n_heads)"))
    return MultiHeadAttentionLux(
        d_model, n_heads,
        Dense(d_model => d_model),
        Dense(d_model => d_model),
        Dense(d_model => d_model),
        Dense(d_model => d_model),
    )
end

function (m::MultiHeadAttentionLux)((x_q, x_kv), ps, st)
    # x_q: (D, Lq, B), x_kv: (D, Lk, B)
    D, Lq, B = size(x_q)
    _, Lk, _ = size(x_kv)
    H = m.n_heads
    dh = div(D, H)

    q, st_q = m.q_proj(x_q, ps.q_proj, st.q_proj)
    k, st_k = m.k_proj(x_kv, ps.k_proj, st.k_proj)
    v, st_v = m.v_proj(x_kv, ps.v_proj, st.v_proj)

    # Reshape to (dh, L, H*B) for batched_mul
    q4 = reshape(permutedims(reshape(q, dh, H, Lq, B), (1, 3, 2, 4)), dh, Lq, H * B)
    k4 = reshape(permutedims(reshape(k, dh, H, Lk, B), (1, 3, 2, 4)), dh, Lk, H * B)
    v4 = reshape(permutedims(reshape(v, dh, H, Lk, B), (1, 3, 2, 4)), dh, Lk, H * B)

    scale = Float32(1.0 / sqrt(Float64(dh)))
    scores = NNlib.batched_mul(permutedims(k4, (2, 1, 3)), q4) .* scale   # (Lk, Lq, H*B)
    attn = NNlib.softmax(scores; dims = 1)
    ctx4 = NNlib.batched_mul(v4, attn)                                     # (dh, Lq, H*B)
    ctx = reshape(permutedims(reshape(ctx4, dh, Lq, H, B), (1, 3, 2, 4)), D, Lq, B)

    out, st_o = m.out_proj(ctx, ps.out_proj, st.out_proj)
    return out, (q_proj = st_q, k_proj = st_k, v_proj = st_v, out_proj = st_o)
end

struct TransformerBlockLux{N1,A,N2,F} <: LuxCore.AbstractLuxContainerLayer{(:norm1, :attn, :norm2, :ffn)}
    norm1::N1
    attn::A
    norm2::N2
    ffn::F
end

function TransformerBlockLux(d_model::Int, n_heads::Int; ffn_mult::Int = 3)
    return TransformerBlockLux(
        LayerNorm((d_model,)),
        MultiHeadAttentionLux(d_model, n_heads),
        LayerNorm((d_model,)),
        Chain(Dense(d_model => d_model * ffn_mult, NNlib.gelu), Dense(d_model * ffn_mult => d_model)),
    )
end

function (b::TransformerBlockLux)(x, ps, st)
    h1, st_n1 = b.norm1(x, ps.norm1, st.norm1)
    a, st_a = b.attn((h1, h1), ps.attn, st.attn)
    x1 = x .+ a
    h2, st_n2 = b.norm2(x1, ps.norm2, st.norm2)
    f, st_f = b.ffn(h2, ps.ffn, st.ffn)
    return x1 .+ f, (norm1 = st_n1, attn = st_a, norm2 = st_n2, ffn = st_f)
end

struct CrossAttentionBlockLux{N1,SA,N2,CA,N3,F} <: LuxCore.AbstractLuxContainerLayer{(:norm1, :self_attn, :norm2, :cross_attn, :norm3, :ffn)}
    norm1::N1
    self_attn::SA
    norm2::N2
    cross_attn::CA
    norm3::N3
    ffn::F
end

function CrossAttentionBlockLux(d_model::Int, n_heads::Int; ffn_mult::Int = 3)
    return CrossAttentionBlockLux(
        LayerNorm((d_model,)),
        MultiHeadAttentionLux(d_model, n_heads),
        LayerNorm((d_model,)),
        MultiHeadAttentionLux(d_model, n_heads),
        LayerNorm((d_model,)),
        Chain(Dense(d_model => d_model * ffn_mult, NNlib.gelu), Dense(d_model * ffn_mult => d_model)),
    )
end

function (b::CrossAttentionBlockLux)((q, mem), ps, st)
    h1, st_n1 = b.norm1(q, ps.norm1, st.norm1)
    a1, st_sa = b.self_attn((h1, h1), ps.self_attn, st.self_attn)
    q1 = q .+ a1
    h2, st_n2 = b.norm2(q1, ps.norm2, st.norm2)
    a2, st_ca = b.cross_attn((h2, mem), ps.cross_attn, st.cross_attn)
    q2 = q1 .+ a2
    h3, st_n3 = b.norm3(q2, ps.norm3, st.norm3)
    f, st_f = b.ffn(h3, ps.ffn, st.ffn)
    return q2 .+ f, (norm1 = st_n1, self_attn = st_sa, norm2 = st_n2, cross_attn = st_ca, norm3 = st_n3, ffn = st_f)
end

"""
    MultiDepthTemporalEncoder(in_dim, d_model, n_heads)

V-JEPA 2.1-inspired multi-depth temporal encoder producing both a fused context sequence `z_deep`
and an intermediate representation `z_mid` for visible multi-depth consistency supervision.
"""
struct MultiDepthTemporalEncoder{P,B1,B2,FS,FN} <: LuxCore.AbstractLuxContainerLayer{(:in_proj, :blk1, :blk2, :fuse, :final_norm)}
    d_model::Int
    max_len::Int
    in_proj::P
    blk1::B1
    blk2::B2
    fuse::FS
    final_norm::FN
end

function MultiDepthTemporalEncoder(in_dim::Int, d_model::Int, n_heads::Int; max_len::Int = CTX_LEN)
    return MultiDepthTemporalEncoder(
        d_model, max_len,
        Chain(Dense(in_dim => d_model, NNlib.gelu), LayerNorm((d_model,))),
        TransformerBlockLux(d_model, n_heads),
        TransformerBlockLux(d_model, n_heads),
        Dense(2 * d_model => d_model),
        LayerNorm((d_model,)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::MultiDepthTemporalEncoder)
    return (
        in_proj = LuxCore.initialparameters(rng, m.in_proj),
        blk1 = LuxCore.initialparameters(rng, m.blk1),
        blk2 = LuxCore.initialparameters(rng, m.blk2),
        fuse = LuxCore.initialparameters(rng, m.fuse),
        final_norm = LuxCore.initialparameters(rng, m.final_norm),
        pos_emb = randn(rng, Float32, m.d_model, m.max_len) .* 0.03f0,
    )
end

function (m::MultiDepthTemporalEncoder)(x, ps, st)
    # x: (F, T, N)
    T = size(x, 2)
    h0, st_in = m.in_proj(x, ps.in_proj, st.in_proj)
    h0 = h0 .+ reshape(ps.pos_emb[:, 1:T], m.d_model, T, 1)
    z_mid, st_b1 = m.blk1(h0, ps.blk1, st.blk1)
    z_top, st_b2 = m.blk2(z_mid, ps.blk2, st.blk2)
    z_cat = cat(z_top, z_mid; dims = 1)
    zf, st_fs = m.fuse(z_cat, ps.fuse, st.fuse)
    z_deep, st_fn = m.final_norm(z_top .+ 0.35f0 .* zf, ps.final_norm, st.final_norm)
    return (z_deep, z_mid), (in_proj = st_in, blk1 = st_b1, blk2 = st_b2, fuse = st_fs, final_norm = st_fn)
end

"""
    CompleteWeekTargetEncoder(in_dim, d_model, n_heads)

Observation-only target patch encoder mapping `(4, 9, N)` complete-week target representations into
the JEPA latent space `(d_model, 9, N)`.
"""
struct CompleteWeekTargetEncoder{P,B,N} <: LuxCore.AbstractLuxContainerLayer{(:in_proj, :blk, :norm)}
    d_model::Int
    in_proj::P
    blk::B
    norm::N
end

function CompleteWeekTargetEncoder(in_dim::Int, d_model::Int, n_heads::Int)
    return CompleteWeekTargetEncoder(
        d_model,
        Chain(Dense(in_dim => d_model, NNlib.gelu), LayerNorm((d_model,))),
        TransformerBlockLux(d_model, n_heads),
        LayerNorm((d_model,)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::CompleteWeekTargetEncoder)
    return (
        in_proj = LuxCore.initialparameters(rng, m.in_proj),
        blk = LuxCore.initialparameters(rng, m.blk),
        norm = LuxCore.initialparameters(rng, m.norm),
        pos_emb = randn(rng, Float32, m.d_model, N_HORIZONS) .* 0.03f0,
    )
end

function (m::CompleteWeekTargetEncoder)(y_tf, ps, st)
    h, st_in = m.in_proj(y_tf, ps.in_proj, st.in_proj)
    h = h .+ reshape(ps.pos_emb, m.d_model, N_HORIZONS, 1)
    z, st_b = m.blk(h, ps.blk, st.blk)
    z_out, st_n = m.norm(z, ps.norm, st.norm)
    return z_out, (in_proj = st_in, blk = st_b, norm = st_n)
end

"""
    AutoregressiveHorizonPredictor(d_model, n_heads)

Two-phase world-model latent predictor:
  1. Cross-attention de-truncation of closed nowcast weeks (`h = -5..-1`),
  2. Gated step-by-step autoregressive latent dynamics rollout (`h = 0 -> +1 -> +2 -> +3`)
     starting from the de-truncated `h = -1` state.
"""
struct AutoregressiveHorizonPredictor{D1,D2,NN,DC,DG,DN} <: LuxCore.AbstractLuxContainerLayer{(:dec1, :dec2, :now_norm, :dyn_cell, :dyn_gate, :dyn_norm)}
    d_model::Int
    dec1::D1
    dec2::D2
    now_norm::NN
    dyn_cell::DC
    dyn_gate::DG
    dyn_norm::DN
end

function AutoregressiveHorizonPredictor(d_model::Int, n_heads::Int)
    return AutoregressiveHorizonPredictor(
        d_model,
        CrossAttentionBlockLux(d_model, n_heads),
        CrossAttentionBlockLux(d_model, n_heads),
        LayerNorm((d_model,)),
        Chain(
            Dense(4 * d_model => 2 * d_model),
            LayerNorm((2 * d_model,)),
            NNlib.gelu,
            Dense(2 * d_model => d_model),
        ),
        Dense(3 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,)),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::AutoregressiveHorizonPredictor)
    return (
        dec1 = LuxCore.initialparameters(rng, m.dec1),
        dec2 = LuxCore.initialparameters(rng, m.dec2),
        now_norm = LuxCore.initialparameters(rng, m.now_norm),
        dyn_cell = LuxCore.initialparameters(rng, m.dyn_cell),
        dyn_gate = LuxCore.initialparameters(rng, m.dyn_gate),
        dyn_norm = LuxCore.initialparameters(rng, m.dyn_norm),
        now_queries = randn(rng, Float32, m.d_model, 5) .* 0.04f0,
        step_emb = randn(rng, Float32, m.d_model, 4) .* 0.04f0,
    )
end

function (m::AutoregressiveHorizonPredictor)(z_ctx, ps, st)
    # z_ctx: (D, T, N)
    D, _, N = size(z_ctx)
    q0 = repeat(reshape(ps.now_queries, D, 5, 1), 1, 1, N)
    q1, st_d1 = m.dec1((q0, z_ctx), ps.dec1, st.dec1)
    q2, st_d2 = m.dec2((q1, z_ctx), ps.dec2, st.dec2)
    z_now, st_nn = m.now_norm(q2, ps.now_norm, st.now_norm)  # (D, 5, N)

    ctx_last = z_ctx[:, end, :]                              # (D, N)
    ctx_mean = dropdims(mean(z_ctx; dims = 2); dims = 2)     # (D, N)
    ctx_sum = 0.5f0 .* ctx_last .+ 0.5f0 .* ctx_mean

    z_p2 = z_now[:, 4, :]  # h = -2
    z_p1 = z_now[:, 5, :]  # h = -1

    st_dc, st_dg, st_dn = st.dyn_cell, st.dyn_gate, st.dyn_norm
    # Unroll 4 forecast steps cleanly without mutating an array (Zygote-safe!)
    se1 = repeat(reshape(ps.step_emb[:, 1], D, 1), 1, N)
    dz1, st_dc = m.dyn_cell(vcat(z_p1, z_p1 .- z_p2, ctx_sum, se1), ps.dyn_cell, st_dc)
    g1, st_dg = m.dyn_gate(vcat(z_p1, ctx_sum, se1), ps.dyn_gate, st_dg)
    z_f1, st_dn = m.dyn_norm(z_p1 .+ g1 .* dz1, ps.dyn_norm, st_dn)

    se2 = repeat(reshape(ps.step_emb[:, 2], D, 1), 1, N)
    dz2, st_dc = m.dyn_cell(vcat(z_f1, z_f1 .- z_p1, ctx_sum, se2), ps.dyn_cell, st_dc)
    g2, st_dg = m.dyn_gate(vcat(z_f1, ctx_sum, se2), ps.dyn_gate, st_dg)
    z_f2, st_dn = m.dyn_norm(z_f1 .+ g2 .* dz2, ps.dyn_norm, st_dn)

    se3 = repeat(reshape(ps.step_emb[:, 3], D, 1), 1, N)
    dz3, st_dc = m.dyn_cell(vcat(z_f2, z_f2 .- z_f1, ctx_sum, se3), ps.dyn_cell, st_dc)
    g3, st_dg = m.dyn_gate(vcat(z_f2, ctx_sum, se3), ps.dyn_gate, st_dg)
    z_f3, st_dn = m.dyn_norm(z_f2 .+ g3 .* dz3, ps.dyn_norm, st_dn)

    se4 = repeat(reshape(ps.step_emb[:, 4], D, 1), 1, N)
    dz4, st_dc = m.dyn_cell(vcat(z_f3, z_f3 .- z_f2, ctx_sum, se4), ps.dyn_cell, st_dc)
    g4, st_dg = m.dyn_gate(vcat(z_f3, ctx_sum, se4), ps.dyn_gate, st_dg)
    z_f4, st_dn = m.dyn_norm(z_f3 .+ g4 .* dz4, ps.dyn_norm, st_dn)

    z_fc = cat(reshape(z_f1, D, 1, N), reshape(z_f2, D, 1, N), reshape(z_f3, D, 1, N), reshape(z_f4, D, 1, N); dims = 2)
    z_all = cat(z_now, z_fc; dims = 2)  # (D, 9, N)
    return z_all, (dec1 = st_d1, dec2 = st_d2, now_norm = st_nn, dyn_cell = st_dc, dyn_gate = st_dg, dyn_norm = st_dn)
end
