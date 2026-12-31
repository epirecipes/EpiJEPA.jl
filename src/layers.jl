"""Idiomatic `Lux.jl` building blocks for `EpiJEPA.jl`:
  - `MultiHeadAttentionLux` (pure `NNlib.batched_mul` self- and cross-attention, 100% Zygote-safe)
  - `TransformerBlockLux` (Pre-LayerNorm transformer encoder block)
  - `CrossAttentionBlockLux` (Pre-LayerNorm cross-attention decoder block)
  - `MultiDepthTemporalEncoder` (V-JEPA 2.1 multi-depth shallow + deep fusion)
  - `AutoregressiveHorizonPredictor` (Phase 1 nowcast de-truncation -> Phase 2 AR rollout `h = 0..+3`)
  - `CompleteWeekTargetEncoder` (observation-only target patch encoder)
"""

"""Exact erf-based Gaussian Error Linear Unit matching PyTorch `nn.GELU()`."""
@inline gelu_erf(x::Real) = 0.5f0 * x * (one(x) + erf(x * 0.70710678f0))
@inline gelu_erf(x::Float64) = 0.5 * x * (1.0 + erf(x * 0.7071067811865476))
@inline gelu_erf(x::AbstractArray) = gelu_erf.(x)

struct MultiHeadAttentionLux{Q,K,V,O} <: LuxCore.AbstractLuxContainerLayer{(:q_proj, :k_proj, :v_proj, :out_proj)}
    d_model::Int
    n_heads::Int
    causal::Bool
    q_proj::Q
    k_proj::K
    v_proj::V
    out_proj::O
end

function MultiHeadAttentionLux(d_model::Int, n_heads::Int; causal::Bool = false)
    d_model % n_heads == 0 || throw(ArgumentError("d_model ($d_model) must be divisible by n_heads ($n_heads)"))
    return MultiHeadAttentionLux(
        d_model, n_heads, causal,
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
    if m.causal && Lk == Lq
        cmask = ChainRulesCore.ignore_derivatives() do
            Float32[lk > lq ? -1.0f9 : 0.0f0 for lk in 1:Lk, lq in 1:Lq, _ in 1:1]
        end
        scores = scores .+ cmask
    end
    attn = NNlib.softmax(scores; dims = 1)
    ctx4 = NNlib.batched_mul(v4, attn)                                     # (dh, Lq, H*B)
    ctx = reshape(permutedims(reshape(ctx4, dh, Lq, H, B), (1, 3, 2, 4)), D, Lq, B)

    out, st_o = m.out_proj(ctx, ps.out_proj, st.out_proj)
    return out, (q_proj = st_q, k_proj = st_k, v_proj = st_v, out_proj = st_o)
end

"""
    TransformerBlockLux(d_model, n_heads; ffn_mult=3, causal=false, dropout=0.1f0)

Pre-LayerNorm multi-head self-attention transformer block with `erf`-based GELU feed-forward
network, supporting both causal temporal encoding (`causal = true`) and bidirectional / spatial
graph attention (`causal = false`).
"""
struct TransformerBlockLux{N1,A,D1,N2,F,D2} <: LuxCore.AbstractLuxContainerLayer{(:norm1, :attn, :drop1, :norm2, :ffn, :drop2)}
    norm1::N1
    attn::A
    drop1::D1
    norm2::N2
    ffn::F
    drop2::D2
end

function TransformerBlockLux(d_model::Int, n_heads::Int; ffn_mult::Int = 3, causal::Bool = false, dropout::Float32 = 0.1f0)
    return TransformerBlockLux(
        LayerNorm((d_model,); dims = 1),
        MultiHeadAttentionLux(d_model, n_heads; causal = causal),
        Dropout(dropout),
        LayerNorm((d_model,); dims = 1),
        Chain(Dense(d_model => d_model * ffn_mult, gelu_erf), Dropout(dropout), Dense(d_model * ffn_mult => d_model)),
        Dropout(dropout),
    )
end

function (b::TransformerBlockLux)(x, ps, st)
    h1, st_n1 = b.norm1(x, ps.norm1, st.norm1)
    a, st_a = b.attn((h1, h1), ps.attn, st.attn)
    ad, st_d1 = b.drop1(a, ps.drop1, st.drop1)
    x1 = x .+ ad
    h2, st_n2 = b.norm2(x1, ps.norm2, st.norm2)
    f, st_f = b.ffn(h2, ps.ffn, st.ffn)
    fd, st_d2 = b.drop2(f, ps.drop2, st.drop2)
    return x1 .+ fd, (norm1 = st_n1, attn = st_a, drop1 = st_d1, norm2 = st_n2, ffn = st_f, drop2 = st_d2)
end

"""
    CrossAttentionBlockLux(d_model, n_heads; ffn_mult=3, dropout=0.1f0)

Pre-LayerNorm transformer decoder block applying query self-attention, cross-attention over
encoded context memory, and an `erf`-GELU feed-forward network.
"""
struct CrossAttentionBlockLux{N1,SA,D1,N2,CA,D2,N3,F,D3} <: LuxCore.AbstractLuxContainerLayer{(:norm1, :self_attn, :drop1, :norm2, :cross_attn, :drop2, :norm3, :ffn, :drop3)}
    norm1::N1
    self_attn::SA
    drop1::D1
    norm2::N2
    cross_attn::CA
    drop2::D2
    norm3::N3
    ffn::F
    drop3::D3
end

function CrossAttentionBlockLux(d_model::Int, n_heads::Int; ffn_mult::Int = 3, dropout::Float32 = 0.1f0)
    return CrossAttentionBlockLux(
        LayerNorm((d_model,); dims = 1),
        MultiHeadAttentionLux(d_model, n_heads),
        Dropout(dropout),
        LayerNorm((d_model,); dims = 1),
        MultiHeadAttentionLux(d_model, n_heads),
        Dropout(dropout),
        LayerNorm((d_model,); dims = 1),
        Chain(Dense(d_model => d_model * ffn_mult, gelu_erf), Dropout(dropout), Dense(d_model * ffn_mult => d_model)),
        Dropout(dropout),
    )
end

function (b::CrossAttentionBlockLux)((q, mem), ps, st)
    h1, st_n1 = b.norm1(q, ps.norm1, st.norm1)
    a1, st_sa = b.self_attn((h1, h1), ps.self_attn, st.self_attn)
    a1d, st_d1 = b.drop1(a1, ps.drop1, st.drop1)
    q1 = q .+ a1d
    h2, st_n2 = b.norm2(q1, ps.norm2, st.norm2)
    a2, st_ca = b.cross_attn((h2, mem), ps.cross_attn, st.cross_attn)
    a2d, st_d2 = b.drop2(a2, ps.drop2, st.drop2)
    q2 = q1 .+ a2d
    h3, st_n3 = b.norm3(q2, ps.norm3, st.norm3)
    f, st_f = b.ffn(h3, ps.ffn, st.ffn)
    fd, st_d3 = b.drop3(f, ps.drop3, st.drop3)
    return q2 .+ fd, (norm1 = st_n1, self_attn = st_sa, drop1 = st_d1, norm2 = st_n2, cross_attn = st_ca, drop2 = st_d2, norm3 = st_n3, ffn = st_f, drop3 = st_d3)
end

"""
    MultiDepthTemporalEncoder(in_dim, d_model, n_heads; max_len=CTX_LEN, dropout=0.1f0)

V-JEPA 2.1-inspired 3-layer causal multi-depth temporal encoder exposing shallow (layer 1) and
deep (layer 3) representations fused through a learned sigmoid gate so sharp lag-0/lag-1
reporting-triangle signals coexist with smooth long-horizon state.
"""
struct MultiDepthTemporalEncoder{P,B1,B2,B3,NS,ND,SP,FG,ON} <: LuxCore.AbstractLuxContainerLayer{(:in_proj, :blk1, :blk2, :blk3, :norm_shallow, :norm_deep, :shallow_proj, :fuse_gate, :out_norm)}
    d_model::Int
    max_len::Int
    in_proj::P
    blk1::B1
    blk2::B2
    blk3::B3
    norm_shallow::NS
    norm_deep::ND
    shallow_proj::SP
    fuse_gate::FG
    out_norm::ON
end

function MultiDepthTemporalEncoder(in_dim::Int, d_model::Int, n_heads::Int; max_len::Int = CTX_LEN, dropout::Float32 = 0.1f0)
    return MultiDepthTemporalEncoder(
        d_model, max_len,
        Chain(Dense(in_dim => d_model), LayerNorm((d_model,); dims = 1), gelu_erf, Dense(d_model => d_model)),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = true, dropout = dropout),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = true, dropout = dropout),
        TransformerBlockLux(d_model, n_heads; ffn_mult = 3, causal = true, dropout = dropout),
        LayerNorm((d_model,); dims = 1),
        LayerNorm((d_model,); dims = 1),
        Dense(d_model => d_model),
        Dense(2 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, m::MultiDepthTemporalEncoder)
    return (
        in_proj = LuxCore.initialparameters(rng, m.in_proj),
        blk1 = LuxCore.initialparameters(rng, m.blk1),
        blk2 = LuxCore.initialparameters(rng, m.blk2),
        blk3 = LuxCore.initialparameters(rng, m.blk3),
        norm_shallow = LuxCore.initialparameters(rng, m.norm_shallow),
        norm_deep = LuxCore.initialparameters(rng, m.norm_deep),
        shallow_proj = LuxCore.initialparameters(rng, m.shallow_proj),
        fuse_gate = LuxCore.initialparameters(rng, m.fuse_gate),
        out_norm = LuxCore.initialparameters(rng, m.out_norm),
        pos_emb = randn(rng, Float32, m.d_model, m.max_len) .* 0.02f0,
    )
end

function (m::MultiDepthTemporalEncoder)(x, ps, st)
    # x: (F, T, N)
    T = size(x, 2)
    h0, st_in = m.in_proj(x, ps.in_proj, st.in_proj)
    h0 = h0 .+ reshape(ps.pos_emb[:, 1:T], m.d_model, T, 1)
    h1, st_b1 = m.blk1(h0, ps.blk1, st.blk1)
    h2, st_b2 = m.blk2(h1, ps.blk2, st.blk2)
    h3, st_b3 = m.blk3(h2, ps.blk3, st.blk3)
    z_shallow, st_ns = m.norm_shallow(h1, ps.norm_shallow, st.norm_shallow)
    z_deep, st_nd = m.norm_deep(h3, ps.norm_deep, st.norm_deep)
    g, st_fg = m.fuse_gate(cat(z_deep, z_shallow; dims = 1), ps.fuse_gate, st.fuse_gate)
    sp, st_sp = m.shallow_proj(z_shallow, ps.shallow_proj, st.shallow_proj)
    z_fused, st_on = m.out_norm(z_deep .+ g .* sp, ps.out_norm, st.out_norm)
    st_new = (in_proj = st_in, blk1 = st_b1, blk2 = st_b2, blk3 = st_b3,
              norm_shallow = st_ns, norm_deep = st_nd, shallow_proj = st_sp, fuse_gate = st_fg, out_norm = st_on)
    return (z_fused, z_shallow), st_new
end

"""
    CompleteWeekTargetEncoder(in_dim, d_model, n_heads)

Strict single-week isolated target encoder mapping `(4, 9, N)` complete-week target representations
pointwise into the JEPA latent space `(d_model, 9, N)` with zero cross-week leakage.
"""
struct CompleteWeekTargetEncoder{N} <: LuxCore.AbstractLuxContainerLayer{(:net,)}
    d_model::Int
    net::N
end

function CompleteWeekTargetEncoder(in_dim::Int, d_model::Int, _n_heads::Int = 4)
    return CompleteWeekTargetEncoder(
        d_model,
        Chain(
            Dense(in_dim => d_model),
            LayerNorm((d_model,); dims = 1),
            gelu_erf,
            Dense(d_model => d_model),
            LayerNorm((d_model,); dims = 1),
        ),
    )
end

function (m::CompleteWeekTargetEncoder)(y_tf, ps, st)
    z_out, st_n = m.net(y_tf, ps.net, st.net)
    return z_out, (net = st_n,)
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

function AutoregressiveHorizonPredictor(d_model::Int, n_heads::Int; dropout::Float32 = 0.1f0)
    return AutoregressiveHorizonPredictor(
        d_model,
        CrossAttentionBlockLux(d_model, n_heads; dropout = dropout),
        CrossAttentionBlockLux(d_model, n_heads; dropout = dropout),
        LayerNorm((d_model,); dims = 1),
        Chain(
            Dense(4 * d_model => 2 * d_model),
            LayerNorm((2 * d_model,); dims = 1),
            gelu_erf,
            Dropout(dropout),
            Dense(2 * d_model => d_model),
        ),
        Dense(3 * d_model => d_model, NNlib.sigmoid),
        LayerNorm((d_model,); dims = 1),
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
