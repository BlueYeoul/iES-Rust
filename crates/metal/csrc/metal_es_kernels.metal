#include <metal_stdlib>
using namespace metal;

// Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7 in fp32)
inline float fast_erf(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                 + t * (-1.453152027f + t * 1.061405429f))));
    float y = 1.0f - poly * exp(-ax * ax);
    return s * y;
}

// 1a) Language token embedding lookup + positional embedding addition: out[b,t,j] = emb[tok[b,t], j] + pos[t, j]
kernel void embed_lang_add_pos_bf16(
    device const int* tokens     [[buffer(0)]],
    device const bfloat* emb     [[buffer(1)]],
    device const bfloat* pos     [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant uint& T             [[buffer(4)]],
    constant uint& d             [[buffer(5)]],
    constant uint& total         [[buffer(6)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint row = id / d;
    uint col = id % d;
    uint t = row % T;
    int tok = tokens[row];
    out[id] = bfloat(float(emb[uint(tok) * d + col]) + float(pos[t * d + col]));
}

// 1b) Vision add positional embedding in-place: h[b,t,j] += pos[t, j]
kernel void add_pos_inplace_bf16(
    device bfloat* h             [[buffer(0)]],
    device const bfloat* pos     [[buffer(1)]],
    constant uint& T             [[buffer(2)]],
    constant uint& d             [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint row = id / d;
    uint col = id % d;
    uint t = row % T;
    h[id] = bfloat(float(h[id]) + float(pos[t * d + col]));
}

// 2) Fused LayerNorm over last dim d (1 threadgroup of 256 threads per row, exact fp32 stats)
kernel void layernorm_bf16(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device const bfloat* b       [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant uint& d             [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup float tg_sum[32];
    threadgroup float tg_sq[32];
    uint base = row * d;
    float s = 0.0f;
    float sq = 0.0f;
    for (uint j = tid; j < d; j += tg_size) {
        float v = float(x[base + j]);
        s += v;
        sq += v * v;
    }
    float sg_s = simd_sum(s);
    float sg_sq = simd_sum(sq);
    uint sg_id = tid / 32;
    if ((tid % 32) == 0) {
        tg_sum[sg_id] = sg_s;
        tg_sq[sg_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot_s = 0.0f, tot_sq = 0.0f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint k = 0; k < n_sg; ++k) {
            tot_s += tg_sum[k];
            tot_sq += tg_sq[k];
        }
        float mean = tot_s / float(d);
        float var = max(0.0f, tot_sq / float(d) - mean * mean);
        tg_sum[0] = mean;
        tg_sq[0] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = tg_sum[0];
    float inv_std = tg_sq[0];
    for (uint j = tid; j < d; j += tg_size) {
        float v = (float(x[base + j]) - mean) * inv_std;
        out[base + j] = bfloat(v * float(w[j]) + float(b[j]));
    }
}

// 3) Vectorized residual add: out[i] = a[i] + rs * b[i]
kernel void residual_add_scaled_bf16(
    device const bfloat* a       [[buffer(0)]],
    device const bfloat* b       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant float& rs           [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    uint idx = id * 4;
    if (idx + 3 < total) {
        out[idx + 0] = bfloat(float(a[idx + 0]) + rs * float(b[idx + 0]));
        out[idx + 1] = bfloat(float(a[idx + 1]) + rs * float(b[idx + 1]));
        out[idx + 2] = bfloat(float(a[idx + 2]) + rs * float(b[idx + 2]));
        out[idx + 3] = bfloat(float(a[idx + 3]) + rs * float(b[idx + 3]));
    } else {
        for (uint k = idx; k < total; ++k) {
            out[k] = bfloat(float(a[k]) + rs * float(b[k]));
        }
    }
}

// 4) Split fused QKV [B, T, 3*d] -> Q, K, V [B*nh, T, dh]
kernel void split_qkv_bf16(
    device const bfloat* qkv     [[buffer(0)]],
    device bfloat* Q             [[buffer(1)]],
    device bfloat* K             [[buffer(2)]],
    device bfloat* V             [[buffer(3)]],
    constant uint& T             [[buffer(4)]],
    constant uint& nh            [[buffer(5)]],
    constant uint& dh            [[buffer(6)]],
    constant uint& total         [[buffer(7)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint d = nh * dh;
    uint col = id % dh;
    uint tmp = id / dh;
    uint t = tmp % T;
    tmp /= T;
    uint h = tmp % nh;
    uint b = tmp / nh;
    uint src_row = (b * T + t) * (3 * d);
    uint h_off = h * dh + col;
    Q[id] = qkv[src_row + h_off];
    K[id] = qkv[src_row + d + h_off];
    V[id] = qkv[src_row + 2 * d + h_off];
}

// 5) Merge head tensor [B*nh, T, dh] -> [B*T, d]
kernel void merge_heads_bf16(
    device const bfloat* src     [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant uint& T             [[buffer(2)]],
    constant uint& nh            [[buffer(3)]],
    constant uint& dh            [[buffer(4)]],
    constant uint& total         [[buffer(5)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint d = nh * dh;
    uint col = id % dh;
    uint tmp = id / dh;
    uint t = tmp % T;
    tmp /= T;
    uint h = tmp % nh;
    uint b = tmp / nh;
    dst[(b * T + t) * d + h * dh + col] = src[id];
}

// 6) Split single [B*T, d] -> [B*nh, T, dh]
kernel void split_heads_bf16(
    device const bfloat* src     [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant uint& T             [[buffer(2)]],
    constant uint& nh            [[buffer(3)]],
    constant uint& dh            [[buffer(4)]],
    constant uint& total         [[buffer(5)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint d = nh * dh;
    uint col = id % dh;
    uint tmp = id / dh;
    uint t = tmp % T;
    tmp /= T;
    uint h = tmp % nh;
    uint b = tmp / nh;
    dst[id] = src[(b * T + t) * d + h * dh + col];
}

// 7) Merge dQ, dK, dV [B*nh, T, dh] -> dQKV [B*T, 3*d]
kernel void merge_dqkv_bf16(
    device const bfloat* dQ      [[buffer(0)]],
    device const bfloat* dK      [[buffer(1)]],
    device const bfloat* dV      [[buffer(2)]],
    device bfloat* dQKV          [[buffer(3)]],
    constant uint& T             [[buffer(4)]],
    constant uint& nh            [[buffer(5)]],
    constant uint& dh            [[buffer(6)]],
    constant uint& total         [[buffer(7)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint d = nh * dh;
    uint col = id % dh;
    uint tmp = id / dh;
    uint t = tmp % T;
    tmp /= T;
    uint h = tmp % nh;
    uint b = tmp / nh;
    uint dst_row = (b * T + t) * (3 * d);
    uint h_off = h * dh + col;
    dQKV[dst_row + h_off] = dQ[id];
    dQKV[dst_row + d + h_off] = dK[id];
    dQKV[dst_row + 2 * d + h_off] = dV[id];
}

// 8) Fused scaled causal/bidirectional softmax over rows of [B*nh*T, T] (1 threadgroup of 64 threads per row)
kernel void attn_softmax_bf16(
    device const bfloat* scores  [[buffer(0)]],
    device bfloat* attn          [[buffer(1)]],
    constant uint& T             [[buffer(2)]],
    constant float& inv_sqrt_dh  [[buffer(3)]],
    constant uint& is_causal     [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup float tg_buf[32];
    uint t_row = row % T;
    uint base = row * T;

    float local_max = -1e30f;
    for (uint j = tid; j < T; j += tg_size) {
        float v = (is_causal && j > t_row) ? -1e30f : (float(scores[base + j]) * inv_sqrt_dh);
        local_max = max(local_max, v);
    }
    float sg_m = simd_max(local_max);
    if ((tid % 32) == 0) tg_buf[tid / 32] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = -1e30f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint k = 0; k < n_sg; ++k) m = max(m, tg_buf[k]);
        tg_buf[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = tg_buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint j = tid; j < T; j += tg_size) {
        float e = (is_causal && j > t_row) ? 0.0f : exp(float(scores[base + j]) * inv_sqrt_dh - row_max);
        local_sum += e;
    }
    float sg_s = simd_sum(local_sum);
    if ((tid % 32) == 0) tg_buf[tid / 32] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint k = 0; k < n_sg; ++k) s += tg_buf[k];
        tg_buf[0] = 1.0f / max(s, 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = tg_buf[0];

    for (uint j = tid; j < T; j += tg_size) {
        float e = (is_causal && j > t_row) ? 0.0f : exp(float(scores[base + j]) * inv_sqrt_dh - row_max);
        attn[base + j] = bfloat(e * inv_sum);
    }
}

// 9) Fused Softmax Jacobian row kernel: dS = attn * (dA - <dA, attn>) * inv_sqrt_dh
kernel void fused_attn_softmax_bwd_bf16(
    device const bfloat* attn    [[buffer(0)]],
    device const bfloat* dA      [[buffer(1)]],
    device bfloat* dS            [[buffer(2)]],
    constant uint& T             [[buffer(3)]],
    constant float& inv_sqrt_dh  [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup float shared_dot[32];
    uint base = row * T;
    float local_sum = 0.0f;
    for (uint j = tid; j < T; j += tg_size) {
        local_sum += float(attn[base + j]) * float(dA[base + j]);
    }
    float sg_sum = simd_sum(local_sum);
    if ((tid % 32) == 0) shared_dot[tid / 32] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float dot = 0.0f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint s = 0; s < n_sg; ++s) dot += shared_dot[s];
        shared_dot[0] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = shared_dot[0];
    for (uint j = tid; j < T; j += tg_size) {
        float a = float(attn[base + j]);
        float da = float(dA[base + j]);
        dS[base + j] = bfloat(a * (da - dot) * inv_sqrt_dh);
    }
}

// 10a) Forward GELU bf16 (4 elements per thread)
kernel void gelu_fwd_bf16(
    device const bfloat* u       [[buffer(0)]],
    device bfloat* a_out         [[buffer(1)]],
    constant uint& total         [[buffer(2)]],
    uint id                      [[thread_position_in_grid]])
{
    const float inv_sqrt2 = 0.7071067811865476f;
    uint idx = id * 4;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) {
            float x = float(u[p]);
            float cdf = 0.5f * (1.0f + fast_erf(x * inv_sqrt2));
            a_out[p] = bfloat(x * cdf);
        }
    }
}

// 10b) Fused GELU + GELU' multiply in a single bf16 pass (4 elements per thread)
kernel void fused_gelu_and_mul_deriv_bf16(
    device const bfloat* u       [[buffer(0)]],
    device const bfloat* du_raw  [[buffer(1)]],
    device bfloat* a_out         [[buffer(2)]],
    device bfloat* du_out        [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    const float inv_sqrt2 = 0.7071067811865476f;
    const float inv_sqrt2pi = 0.3989422804014327f;
    uint idx = id * 4;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) {
            float x = float(u[p]);
            float cdf = 0.5f * (1.0f + fast_erf(x * inv_sqrt2));
            float pdf = exp(-0.5f * x * x) * inv_sqrt2pi;
            a_out[p] = bfloat(x * cdf);
            du_out[p] = bfloat(float(du_raw[p]) * (cdf + x * pdf));
        }
    }
}

// 11) Mean pool across tokens [B, T, d] -> [B, d] (Vision)
kernel void mean_pool_bf16(
    device const bfloat* x       [[buffer(0)]],
    device bfloat* out           [[buffer(1)]],
    constant uint& T             [[buffer(2)]],
    constant uint& d             [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint b = id / d;
    uint j = id % d;
    float s = 0.0f;
    for (uint t = 0; t < T; ++t) {
        s += float(x[(b * T + t) * d + j]);
    }
    out[id] = bfloat(s / float(T));
}

// 12) Language embedding scatter-add gradient: g_emb[tok, j] += dh_L[row, j]
kernel void embed_grad_scatter_bf16(
    device const int* tokens     [[buffer(0)]],
    device const bfloat* dh_L    [[buffer(1)]],
    device float* g_emb_f32      [[buffer(2)]],
    constant uint& N_tok         [[buffer(3)]],
    constant uint& d             [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    // One thread per (vocab_row? no: one thread per col j looping over N_tok -> ZERO atomics!)
    if (id >= d) return;
    // Wait: caller passes C*d threads? Even faster: 1 thread per (tok_id, col) scans? No, N_tok=2048, d=2048!
    // Thread id = col in [0, d): zeroing done before, loops N_tok=2048 -> 2048 ops = 0.05ms, ZERO atomics!
    for (uint r = 0; r < N_tok; ++r) {
        int tok = tokens[r];
        g_emb_f32[uint(tok) * d + id] += float(dh_L[r * d + id]);
    }
}

kernel void cast_f32_to_bf16(
    device const float* src      [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant uint& total         [[buffer(2)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id < total) dst[id] = bfloat(src[id]);
}

// 13) Positional embedding gradient + norm + update on GPU (no CPU stall)
kernel void pos_grad_sum_f32(
    device const bfloat* dh_L    [[buffer(0)]],
    device float* g_pos          [[buffer(1)]],
    device atomic<float>* norm2  [[buffer(2)]],
    constant uint& B             [[buffer(3)]],
    constant uint& T             [[buffer(4)]],
    constant uint& d             [[buffer(5)]],
    uint id                      [[thread_position_in_grid]])
{
    uint total = T * d;
    if (id >= total) return;
    uint t = id / d;
    uint j = id % d;
    float s = 0.0f;
    for (uint b = 0; b < B; ++b) {
        s += float(dh_L[(b * T + t) * d + j]);
    }
    g_pos[id] = s;
    atomic_fetch_add_explicit(norm2, s * s, memory_order_relaxed);
}

kernel void pos_apply_step_bf16(
    device bfloat* pos           [[buffer(0)]],
    device const float* g_pos    [[buffer(1)]],
    device const float* norm2    [[buffer(2)]],
    constant float& step_coeff   [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    float gn = sqrt(norm2[0]);
    if (gn > 1e-12f && isfinite(gn)) {
        pos[id] = bfloat(float(pos[id]) - (step_coeff / gn) * g_pos[id]);
    }
}

// 14) Broadcast vision e_pool [B, C] -> e_tok [B*T, C] scaled by 1/T
kernel void broadcast_e_vision_bf16(
    device const float* e_pool   [[buffer(0)]],
    device bfloat* e_tok         [[buffer(1)]],
    constant uint& T             [[buffer(2)]],
    constant uint& C             [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint c = id % C;
    uint b = (id / C) / T;
    e_tok[id] = bfloat(e_pool[b * C + c] / float(T));
}

// 15) Zero tiny stat accumulators
kernel void zero_stats_f32(
    device float* r_acc          [[buffer(0)]],
    device float* c_acc          [[buffer(1)]],
    device float* scalars        [[buffer(2)]],
    constant uint& M             [[buffer(3)]],
    constant uint& N             [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id < M) r_acc[id] = 0.0f;
    if (id < N) c_acc[id] = 0.0f;
    if (id < 4) scalars[id] = 0.0f;
}

// 16) High-throughput coalesced 2D-tiled row & col squared-sum reduction over bf16 G [M, N]
// Tile = 16 rows x 128 cols (256 threads: 16x16, each thread handles 8 contiguous cols -> 2x fewer atomics!)
kernel void adafactor_rowcol_tile_bf16(
    device const bfloat* G       [[buffer(0)]],
    device atomic<float>* r_acc  [[buffer(1)]],
    device atomic<float>* c_acc  [[buffer(2)]],
    constant uint& M             [[buffer(3)]],
    constant uint& N             [[buffer(4)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint2 tid                    [[thread_position_in_threadgroup]])
{
    threadgroup float row_part[16][16];
    threadgroup float col_part[16][128];

    uint row = gid.y * 16 + tid.y;
    uint col0 = gid.x * 128 + tid.x * 8;
    float rsum = 0.0f;
    uint base_r = row * N;
    uint local_c = tid.x * 8;

    for (uint k = 0; k < 8; ++k) {
        uint col = col0 + k;
        float g2 = 0.0f;
        if (row < M && col < N) {
            float g = float(G[base_r + col]);
            g2 = isfinite(g) ? min(g * g, 1e12f) : 0.0f;
        }
        rsum += g2;
        col_part[tid.y][local_c + k] = g2;
    }
    row_part[tid.y][tid.x] = rsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.x == 0 && row < M) {
        float s = 0.0f;
        for (uint k = 0; k < 16; ++k) s += row_part[tid.y][k];
        atomic_fetch_add_explicit(&r_acc[row], s, memory_order_relaxed);
    }
    uint flat = tid.y * 16 + tid.x;
    if (flat < 128) {
        uint col = gid.x * 128 + flat;
        if (col < N) {
            float s = 0.0f;
            for (uint r = 0; r < 16; ++r) s += col_part[r][flat];
            atomic_fetch_add_explicit(&c_acc[col], s, memory_order_relaxed);
        }
    }
}

kernel void adafactor_finalize_ema_f32(
    device float* r              [[buffer(0)]],
    device float* c              [[buffer(1)]],
    device const float* r_acc    [[buffer(2)]],
    device const float* c_acc    [[buffer(3)]],
    device atomic<float>* scalars [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& N             [[buffer(6)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id < M) {
        float val = 0.95f * r[id] + 0.05f * (r_acc[id] / float(N) + 1e-10f);
        r[id] = val;
        atomic_fetch_add_explicit(&scalars[0], val / float(M), memory_order_relaxed);
    }
    if (id < N) {
        c[id] = 0.95f * c[id] + 0.05f * (c_acc[id] / float(M) + 1e-10f);
    }
}

// 17) ULTRA-FAST 1-PASS vectorized (4 elems/thread) fused Adafactor + bf16 momentum + weight update!
// Reads G, M_buf, W ONCE; writes M_buf, W ONCE; ZERO .item() stalls!
kernel void fused_adafactor_mom_weight_1pass_bf16(
    device bfloat* W             [[buffer(0)]],
    device bfloat* M_buf         [[buffer(1)]],
    device const bfloat* G       [[buffer(2)]],
    device const float* r        [[buffer(3)]],
    device const float* c        [[buffer(4)]],
    device atomic<float>* scalars [[buffer(5)]],
    device float* prev_rms_buf   [[buffer(6)]],
    device float* step_scale_out [[buffer(7)]],
    constant float& lr_over_sn   [[buffer(8)]],
    constant float& wd_decay     [[buffer(9)]],
    constant uint& M             [[buffer(10)]],
    constant uint& N             [[buffer(11)]],
    uint id                      [[thread_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup float tg_sq[32];
    uint total = M * N;
    float r_mean = max(atomic_load_explicit(&scalars[0], memory_order_relaxed), 1e-12f);
    float inv_rmean = 1.0f / r_mean;
    float prev_rms = prev_rms_buf[0];
    float sc = lr_over_sn / max(1.0f, prev_rms);
    if (id == 0) step_scale_out[0] = sc;

    float m2 = 0.0f;
    uint idx = id * 4;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) {
            uint i = p / N;
            uint j = p % N;
            float denom = max(sqrt((r[i] * c[j]) * inv_rmean), 1e-8f);
            float g = float(G[p]);
            float u = isfinite(g) ? clamp(g / denom, -10.0f, 10.0f) : 0.0f;
            float m_old = float(M_buf[p]);
            float m_new = 0.85f * (isfinite(m_old) ? m_old : 0.0f) + 0.15f * u;
            M_buf[p] = bfloat(m_new);
            float w_old = float(W[p]);
            W[p] = bfloat((isfinite(w_old) ? w_old : 0.0f) * wd_decay - sc * m_new);
            m2 += m_new * m_new;
        }
    }
    float sg = simd_sum(m2);
    if ((tid % 32) == 0) tg_sq[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint k = 0; k < n_sg; ++k) s += tg_sq[k];
        atomic_fetch_add_explicit(&scalars[1], s, memory_order_relaxed);
    }
}

kernel void finalize_rms_f32(
    device const float* scalars  [[buffer(0)]],
    device float* prev_rms_buf   [[buffer(1)]],
    constant uint& total         [[buffer(2)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id == 0) {
        float r = sqrt(scalars[1] / float(total));
        prev_rms_buf[0] = isfinite(r) ? r : 1.0f;
    }
}

// 18) Zero-memory global ES Trust-Region rollback (4 elems/thread)
kernel void fused_rollback_bf16(
    device bfloat* W             [[buffer(0)]],
    device const bfloat* M_buf   [[buffer(1)]],
    device const float* step_sc  [[buffer(2)]],
    constant float& rollback     [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    float sc = step_sc[0];
    if (sc <= 0.0f) return;
    float coeff = rollback * sc;
    uint idx = id * 4;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) {
            W[p] = bfloat(float(W[p]) + coeff * float(M_buf[p]));
        }
    }
}

// 19) Scale a bf16 matrix in-place by scalar rs (used after gemm_tn for res_scale)
kernel void scale_inplace_bf16(
    device bfloat* X             [[buffer(0)]],
    constant float& rs           [[buffer(1)]],
    constant uint& total         [[buffer(2)]],
    uint id                      [[thread_position_in_grid]])
{
    uint idx = id * 4;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) X[p] = bfloat(float(X[p]) * rs);
    }
}

// 20) Fused AdamW update for head_w [C, d] directly on GPU (fp32 master + bf16 copy)
kernel void head_adamw_step_bf16(
    device float* w_f32          [[buffer(0)]],
    device bfloat* w_bf16        [[buffer(1)]],
    device float* m_buf          [[buffer(2)]],
    device float* v_buf          [[buffer(3)]],
    device const bfloat* gw_bf16 [[buffer(4)]],
    constant float& lr           [[buffer(5)]],
    constant float& wd           [[buffer(6)]],
    constant float& inv_bc1      [[buffer(7)]],
    constant float& inv_bc2      [[buffer(8)]],
    constant uint& total         [[buffer(9)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    float g = float(gw_bf16[id]);
    g = isfinite(g) ? clamp(g, -1.0f, 1.0f) : 0.0f;
    float m = 0.9f * m_buf[id] + 0.1f * g;
    float v = 0.999f * v_buf[id] + 0.001f * (g * g);
    m_buf[id] = m;
    v_buf[id] = v;
    float w = w_f32[id] * (1.0f - lr * wd) - lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8f);
    w_f32[id] = w;
    w_bf16[id] = bfloat(w);
}

// 21) Copy bf16 buffer -> bf16 buffer (used to snapshot W_head_prev before head update)
kernel void copy_bf16(
    device const bfloat* src     [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant uint& total         [[buffer(2)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id < total) dst[id] = src[id];
}

// 22) Zero a float32 buffer
kernel void zero_f32(
    device float* buf            [[buffer(0)]],
    constant uint& total         [[buffer(1)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id < total) buf[id] = 0.0f;
}

// 23) Parameter-free LayerNorm forward (w=1, b=0) for local spatial heads
kernel void layernorm_unit_bf16(
    device const bfloat* x       [[buffer(0)]],
    device bfloat* y             [[buffer(1)]],
    constant uint& d             [[buffer(2)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup float tg_buf[32];
    uint base = row * d;
    float s = 0.0f;
    for (uint j = tid; j < d; j += tg_size) s += float(x[base + j]);
    float sg = simd_sum(s);
    if ((tid % 32) == 0) tg_buf[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint k = 0; k < n_sg; ++k) tot += tg_buf[k];
        tg_buf[0] = tot / float(d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = tg_buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v = 0.0f;
    for (uint j = tid; j < d; j += tg_size) {
        float xc = float(x[base + j]) - mu;
        v += xc * xc;
    }
    float sg_v = simd_sum(v);
    if ((tid % 32) == 0) tg_buf[tid / 32] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        uint n_sg = (tg_size + 31) / 32;
        for (uint k = 0; k < n_sg; ++k) tot += tg_buf[k];
        tg_buf[0] = rsqrt(tot / float(d) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = tg_buf[0];

    for (uint j = tid; j < d; j += tg_size) {
        y[base + j] = bfloat((float(x[base + j]) - mu) * inv_std);
    }
}

// 24) Exact parameter-free LayerNorm local Jacobian: dx = inv_std * (dy - mean(dy) - y * mean(dy * y))
kernel void layernorm_unit_bwd_bf16(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* dy      [[buffer(1)]],
    device bfloat* dx            [[buffer(2)]],
    constant uint& d             [[buffer(3)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup float tg_a[32];
    threadgroup float tg_b[32];
    uint base = row * d;
    uint n_sg = (tg_size + 31) / 32;

    float sx = 0.0f;
    for (uint j = tid; j < d; j += tg_size) sx += float(x[base + j]);
    float sg = simd_sum(sx);
    if ((tid % 32) == 0) tg_a[tid / 32] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += tg_a[k];
        tg_a[0] = tot / float(d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = tg_a[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sv = 0.0f;
    for (uint j = tid; j < d; j += tg_size) {
        float xc = float(x[base + j]) - mu;
        sv += xc * xc;
    }
    float sg_v = simd_sum(sv);
    if ((tid % 32) == 0) tg_a[tid / 32] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint k = 0; k < n_sg; ++k) tot += tg_a[k];
        tg_a[0] = rsqrt(tot / float(d) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = tg_a[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sm1 = 0.0f;
    float sm2 = 0.0f;
    for (uint j = tid; j < d; j += tg_size) {
        float yj = (float(x[base + j]) - mu) * inv_std;
        float dyj = float(dy[base + j]);
        sm1 += dyj;
        sm2 += dyj * yj;
    }
    float sg1 = simd_sum(sm1);
    float sg2 = simd_sum(sm2);
    if ((tid % 32) == 0) {
        tg_a[tid / 32] = sg1;
        tg_b[tid / 32] = sg2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (uint k = 0; k < n_sg; ++k) { t1 += tg_a[k]; t2 += tg_b[k]; }
        tg_a[0] = t1 / float(d);
        tg_b[0] = t2 / float(d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m1 = tg_a[0];
    float m2 = tg_b[0];

    for (uint j = tid; j < d; j += tg_size) {
        float yj = (float(x[base + j]) - mu) * inv_std;
        float dyj = float(dy[base + j]);
        dx[base + j] = bfloat(inv_std * (dyj - m1 - yj * m2));
    }
}

// 25) 2x2 Spatial Quadrant Average Pool on 8x8 patch grid: [B, 64, d] -> [B, 4*d]
kernel void pool_2x2_bf16(
    device const bfloat* x       [[buffer(0)]],
    device bfloat* out           [[buffer(1)]],
    constant uint& d             [[buffer(2)]],
    constant uint& total         [[buffer(3)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint b = id / (4 * d);
    uint rem = id % (4 * d);
    uint q = rem / d;
    uint j = rem % d;
    uint qr = (q >> 1) * 4;
    uint qc = (q & 1) * 4;
    float s = 0.0f;
    for (uint dr = 0; dr < 4; ++dr) {
        uint row_base = (b * 64 + (qr + dr) * 8 + qc) * d + j;
        s += float(x[row_base]);
        s += float(x[row_base + d]);
        s += float(x[row_base + 2 * d]);
        s += float(x[row_base + 3 * d]);
    }
    out[id] = bfloat(s * 0.0625f);
}

// 26) Scatter 2x2 Spatial Quadrant residual back to 8x8 grid: [B, 4*d] -> [B, 64, d] (/ 16.0)
kernel void scatter_2x2_bf16(
    device const bfloat* src4d   [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant uint& d             [[buffer(2)]],
    constant uint& total         [[buffer(3)]],
    uint id                      [[thread_position_in_grid]])
{
    if (id >= total) return;
    uint tok = id / d;
    uint j = id % d;
    uint b = tok >> 6;
    uint t = tok & 63;
    uint r = t >> 3;
    uint c = t & 7;
    uint q = ((r >> 2) << 1) | (c >> 2);
    dst[id] = bfloat(float(src4d[(b * 4 + q) * d + j]) * 0.0625f);
}

// 27) Out-of-place or in-place scaled add: out = a + scale * b (4 elems/thread)
kernel void add_scaled_bf16(
    device const bfloat* a       [[buffer(0)]],
    device const bfloat* b       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant float& scale        [[buffer(3)]],
    constant uint& total         [[buffer(4)]],
    uint id                      [[thread_position_in_grid]])
{
    uint idx = id * 4;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) out[p] = bfloat(float(a[p]) + scale * float(b[p]));
    }
}

// 29) 1-Pass Vectorized Fused AdamW for any bf16 matrix (4 elems/thread, fp32 master + m + v)
kernel void matrix_adamw_step_bf16(
    device float* w_f32          [[buffer(0)]],
    device bfloat* w_bf16        [[buffer(1)]],
    device float* m_buf          [[buffer(2)]],
    device float* v_buf          [[buffer(3)]],
    device const bfloat* g_bf16  [[buffer(4)]],
    constant float& lr           [[buffer(5)]],
    constant float& wd           [[buffer(6)]],
    constant float& inv_bc1      [[buffer(7)]],
    constant float& inv_bc2      [[buffer(8)]],
    constant float& clip_g       [[buffer(9)]],
    constant uint& total         [[buffer(10)]],
    uint id                      [[thread_position_in_grid]])
{
    uint idx = id * 4;
    float decay = 1.0f - lr * wd;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) {
            float g = float(g_bf16[p]);
            g = isfinite(g) ? clamp(g, -clip_g, clip_g) : 0.0f;
            float m = 0.9f * m_buf[p] + 0.1f * g;
            float v = 0.999f * v_buf[p] + 0.001f * (g * g);
            m_buf[p] = m;
            v_buf[p] = v;
            float w = w_f32[p] * decay - lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8f);
            w_f32[p] = w;
            w_bf16[p] = bfloat(w);
        }
    }
}

// 30) 1-Pass Fused AdamW for fp32 gradient buffer (pos [T, d])
kernel void matrix_adamw_step_f32grad(
    device float* w_f32          [[buffer(0)]],
    device bfloat* w_bf16        [[buffer(1)]],
    device float* m_buf          [[buffer(2)]],
    device float* v_buf          [[buffer(3)]],
    device const float* g_f32    [[buffer(4)]],
    constant float& lr           [[buffer(5)]],
    constant float& wd           [[buffer(6)]],
    constant float& inv_bc1      [[buffer(7)]],
    constant float& inv_bc2      [[buffer(8)]],
    constant float& clip_g       [[buffer(9)]],
    constant uint& total         [[buffer(10)]],
    uint id                      [[thread_position_in_grid]])
{
    uint idx = id * 4;
    float decay = 1.0f - lr * wd;
    for (uint k = 0; k < 4; ++k) {
        uint p = idx + k;
        if (p < total) {
            float g = g_f32[p];
            g = isfinite(g) ? clamp(g, -clip_g, clip_g) : 0.0f;
            float m = 0.9f * m_buf[p] + 0.1f * g;
            float v = 0.999f * v_buf[p] + 0.001f * (g * g);
            m_buf[p] = m;
            v_buf[p] = v;
            float w = w_f32[p] * decay - lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8f);
            w_f32[p] = w;
            w_bf16[p] = bfloat(w);
        }
    }
}
