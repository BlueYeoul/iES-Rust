#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Cached compiled MPSGraph executable for a fixed BF16 GEMM/BMM shape
typedef struct {
    MPSGraphExecutable* exec;
    NSArray<NSNumber*>* shapeA;
    NSArray<NSNumber*>* shapeB;
    NSArray<NSNumber*>* shapeC;
} CachedGemm;

typedef struct {
    id<MTLBuffer> w;          // [M, N] bf16
    id<MTLBuffer> mom;        // [M, N] bf16
    id<MTLBuffer> r;          // [M] f32
    id<MTLBuffer> c;          // [N] f32
    id<MTLBuffer> prev_rms;   // [1] f32
    id<MTLBuffer> step_scale; // [1] f32
    uint32_t M;
    uint32_t N;
    int apply_wd;
} OptMatrix;

typedef struct {
    id<MTLBuffer> ln1_w, ln1_b;
    id<MTLBuffer> ln2_w, ln2_b;
    OptMatrix qkv;   // [3d, d]
    OptMatrix o;     // [d, d]
    OptMatrix fc1;   // [4d, d]
    OptMatrix fc2;   // [d, 4d]
    // Compact Pass-1 activation cache
    id<MTLBuffer> x1;     // [N_tok, d]
    id<MTLBuffer> qkv_a;  // [N_tok, 3d]
    id<MTLBuffer> attn;   // [B*nh, T, T]
    id<MTLBuffer> ctx;    // [N_tok, d]
    id<MTLBuffer> x2;     // [N_tok, d]
    id<MTLBuffer> u_mlp;  // [N_tok, 4d]
} BlockState;

typedef struct {
    int is_lang;
    uint32_t B, T, d, L, nh, dh, C, patch_dim, N_tok, N_out;
    float res_scale;
    float inv_sqrt_dh;

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;

    // Compute pipeline states
    id<MTLComputePipelineState> p_embed_lang;
    id<MTLComputePipelineState> p_add_pos;
    id<MTLComputePipelineState> p_layernorm;
    id<MTLComputePipelineState> p_res_add;
    id<MTLComputePipelineState> p_split_qkv;
    id<MTLComputePipelineState> p_merge_heads;
    id<MTLComputePipelineState> p_split_heads;
    id<MTLComputePipelineState> p_merge_dqkv;
    id<MTLComputePipelineState> p_attn_softmax;
    id<MTLComputePipelineState> p_attn_softmax_bwd;
    id<MTLComputePipelineState> p_gelu_fwd;
    id<MTLComputePipelineState> p_gelu_deriv;
    id<MTLComputePipelineState> p_mean_pool;
    id<MTLComputePipelineState> p_embed_grad;
    id<MTLComputePipelineState> p_cast_f32_bf16;
    id<MTLComputePipelineState> p_pos_grad;
    id<MTLComputePipelineState> p_pos_step;
    id<MTLComputePipelineState> p_bcast_vis_e;
    id<MTLComputePipelineState> p_zero_stats;
    id<MTLComputePipelineState> p_af_tile;
    id<MTLComputePipelineState> p_af_ema;
    id<MTLComputePipelineState> p_af_1pass;
    id<MTLComputePipelineState> p_fin_rms;
    id<MTLComputePipelineState> p_rollback;
    id<MTLComputePipelineState> p_head_adamw;
    id<MTLComputePipelineState> p_copy_bf16;
    id<MTLComputePipelineState> p_zero_f32;
    id<MTLComputePipelineState> p_ln_unit;
    id<MTLComputePipelineState> p_ln_unit_bwd;
    id<MTLComputePipelineState> p_pool_2x2;
    id<MTLComputePipelineState> p_scatter_2x2;
    id<MTLComputePipelineState> p_add_scaled;
    id<MTLComputePipelineState> p_mat_adamw;
    id<MTLComputePipelineState> p_mat_adamw_f32g;

    // Cached MPSGraph BF16 GEMM / BMM executables
    CachedGemm g_in_vis;       // [N_tok, patch] x [d, patch]^T -> [N_tok, d]
    CachedGemm g_in_vis_dw;    // [N_tok, d]^T x [N_tok, patch] -> [d, patch]
    CachedGemm g_qkv_fwd;      // [N_tok, d] x [3d, d]^T -> [N_tok, 3d]
    CachedGemm g_o_fwd;        // [N_tok, d] x [d, d]^T -> [N_tok, d]
    CachedGemm g_fc1_fwd;      // [N_tok, d] x [4d, d]^T -> [N_tok, 4d]
    CachedGemm g_fc2_fwd;      // [N_tok, 4d] x [d, 4d]^T -> [N_tok, d]
    CachedGemm g_head_fwd;     // [N_out, d] x [C, d]^T -> [N_out, C]
    CachedGemm g_head_dw;      // [N_out, C]^T x [N_out, d] -> [C, d]
    CachedGemm g_dh_from_e;    // [N_tok, C] x [C, d] -> [N_tok, d]
    CachedGemm g_fc2_dx;       // [N_tok, d] x [d, 4d] -> [N_tok, 4d]
    CachedGemm g_o_dx;         // [N_tok, d] x [d, d] -> [N_tok, d]
    CachedGemm g_fc2_dw;       // [N_tok, d]^T x [N_tok, 4d] -> [d, 4d]  (scaled by rs)
    CachedGemm g_fc1_dw;       // [N_tok, 4d]^T x [N_tok, d] -> [4d, d]  (scaled by rs)
    CachedGemm g_o_dw;         // [N_tok, d]^T x [N_tok, d] -> [d, d]    (scaled by rs)
    CachedGemm g_qkv_dw;       // [N_tok, 3d]^T x [N_tok, d] -> [3d, d]  (scaled by rs)

    // Batched Attention BMMs: batch = B*nh
    CachedGemm b_qk_t;         // [Bnh, T, dh] x [Bnh, T, dh]^T -> [Bnh, T, T]
    CachedGemm b_av;           // [Bnh, T, T] x [Bnh, T, dh] -> [Bnh, T, dh]
    CachedGemm b_at_dctx;      // [Bnh, T, T]^T x [Bnh, T, dh] -> [Bnh, T, dh]
    CachedGemm b_dctx_vt;      // [Bnh, T, dh] x [Bnh, T, dh]^T -> [Bnh, T, T]
    CachedGemm b_ds_k;         // [Bnh, T, T] x [Bnh, T, dh] -> [Bnh, T, dh]
    CachedGemm b_dst_q;        // [Bnh, T, T]^T x [Bnh, T, dh] -> [Bnh, T, dh]

    // Model parameters
    OptMatrix in_proj;
    id<MTLBuffer> pos;         // [T, d] bf16
    id<MTLBuffer> ln_f_w, ln_f_b;
    id<MTLBuffer> head_w;      // [C, d] bf16
    id<MTLBuffer> head_w_prev; // [C, d] bf16
    id<MTLBuffer> head_w_f32;  // [C, d] f32
    id<MTLBuffer> head_mw;     // [C, d] f32
    id<MTLBuffer> head_vw;     // [C, d] f32
    float* head_b_f32;         // [C] CPU f32
    float* head_mb;            // [C] CPU f32
    float* head_vb;            // [C] CPU f32
    BlockState* blocks;

    // Shared transient scratch buffers (reused across all L blocks!)
    id<MTLBuffer> x_in_buf;    // Language: int32 [N_tok]; Vision: bf16 [N_tok * patch_dim]
    id<MTLBuffer> h_a, h_b;    // [N_tok, d] bf16 ping-pong residual stream
    id<MTLBuffer> tmp_d;       // [N_tok, d] bf16
    id<MTLBuffer> tmp_3d;      // [N_tok, 3d] bf16
    id<MTLBuffer> tmp_4d_a;    // [N_tok, 4d] bf16
    id<MTLBuffer> tmp_4d_b;    // [N_tok, 4d] bf16
    id<MTLBuffer> q_h, k_h, v_h;       // [Bnh, T, dh] bf16
    id<MTLBuffer> dq_h, dk_h, dv_h;    // [Bnh, T, dh] bf16
    id<MTLBuffer> scores_h, ds_h;      // [Bnh, T, T] bf16
    id<MTLBuffer> hf_pool;     // [N_out, d] bf16
    id<MTLBuffer> logits_bf16; // [N_out, C] bf16
    id<MTLBuffer> e_out_bf16;  // [N_out, C] bf16
    id<MTLBuffer> e_tok_bf16;  // [N_tok, C] bf16
    id<MTLBuffer> e_pool_f32;  // [B, C] f32 (Vision)
    id<MTLBuffer> dh_L;        // [N_tok, d] bf16
    id<MTLBuffer> gw_head;     // [C, d] bf16
    id<MTLBuffer> g_emb_f32;   // [C, d] f32 (Language)
    id<MTLBuffer> g_pos_f32;   // [T, d] f32
    id<MTLBuffer> pos_norm2;   // [1] f32
    id<MTLBuffer> G_scratch;   // max(4d*d, C*d) bf16
    id<MTLBuffer> r_acc;       // [4d] f32
    id<MTLBuffer> c_acc;       // [4d] f32
    id<MTLBuffer> scalars;     // [4] f32

    // CPU buffers for exact fp32 softmax / 1D Newton ES Trust-Region
    float* z0_f32;
    float* z1_f32;
    uint64_t total_alloc_bytes;
    void* spatial_ptr; // Lazy SpatialLocalState* (NULL unless enabled)
} MetalEngine;

typedef struct {
    id<MTLBuffer> w_f32;
    id<MTLBuffer> m;
    id<MTLBuffer> v;
} SpatialAdam;

typedef struct {
    id<MTLBuffer> w;        // [C, 4d] bf16
    id<MTLBuffer> w_prev;   // [C, 4d] bf16
    SpatialAdam adam;       // [C, 4d] f32
    float* b_f32;
    float* mb;
    float* vb;
    id<MTLBuffer> z_pool;   // [B, 4d] bf16
    id<MTLBuffer> logits;   // [B, C] bf16
    id<MTLBuffer> e_bf16;   // [B, C] bf16
    id<MTLBuffer> h_saved;  // [Nt, d] bf16
    id<MTLBuffer> hn_saved; // [Nt, d] bf16 (post ln_unit)
} SpatialAuxSlot;

typedef struct {
    SpatialAdam qkv;
    SpatialAdam o;
    SpatialAdam fc1;
    SpatialAdam fc2;
    id<MTLBuffer> h_mid;    // [Nt, d] bf16 (post-attn residual, pre-ln2)
} SpatialBlockAdam;

typedef struct {
    int boost_mode;         // 0 = pure 2x2 spatial DS, 1 = cascaded residual-boosting DS
    SpatialAdam in_adam;
    SpatialAdam pos_adam;
    SpatialBlockAdam* blk_adam; // [L]
    SpatialAuxSlot* slots;      // [L] (0..L-2: blocks, L-1: in_proj+pos)
    id<MTLBuffer> h_top_saved;  // [Nt, d] bf16
    id<MTLBuffer> dh_4d_tmp;    // [B, 4d] bf16
    id<MTLBuffer> dh_s_tmp;     // [Nt, d] bf16
    id<MTLBuffer> dh_mid_tmp;   // [Nt, d] bf16
    id<MTLBuffer> gw_aux_tmp;   // [C, 4d] bf16
    float* z_cum_f32;           // [B, C] CPU f32 accumulator for boost_mode
    CachedGemm g_aux_fwd;       // [B, 4d] x [C, 4d]^T -> [B, C]
    CachedGemm g_aux_dw;        // [B, C]^T x [B, 4d] -> [C, 4d]
    CachedGemm g_aux_dx;        // [B, C] x [C, 4d] -> [B, 4d]
    CachedGemm g_fc1_dx;        // [Nt, 4d] x [4d, d] -> [Nt, d]
} SpatialLocalState;

static id<MTLBuffer> alloc_buf(MetalEngine* e, size_t bytes) {
    if (bytes < 16) bytes = 16;
    id<MTLBuffer> b = [e->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    e->total_alloc_bytes += bytes;
    return b;
}

static id<MTLComputePipelineState> make_pso(MetalEngine* e, NSString* name) {
    id<MTLFunction> fn = [e->lib newFunctionWithName:name];
    if (!fn) {
        NSLog(@"Missing Metal function: %@", name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [e->dev newComputePipelineStateWithFunction:fn error:&err];
    if (err) {
        NSLog(@"PSO error for %@: %@", name, err);
    }
    return pso;
}

static CachedGemm compile_gemm_2d(id<MTLDevice> dev, uint32_t a0, uint32_t a1, int tA,
                                  uint32_t b0, uint32_t b1, int tB, float scale) {
    MPSGraph* g = [MPSGraph new];
    NSArray<NSNumber*>* sA = @[@(a0), @(a1)];
    NSArray<NSNumber*>* sB = @[@(b0), @(b1)];
    MPSGraphTensor* pA = [g placeholderWithShape:sA dataType:MPSDataTypeBFloat16 name:@"A"];
    MPSGraphTensor* pB = [g placeholderWithShape:sB dataType:MPSDataTypeBFloat16 name:@"B"];
    MPSGraphTensor* lhs = tA ? [g transposeTensor:pA dimension:0 withDimension:1 name:nil] : pA;
    MPSGraphTensor* rhs = tB ? [g transposeTensor:pB dimension:0 withDimension:1 name:nil] : pB;
    MPSGraphTensor* out = [g matrixMultiplicationWithPrimaryTensor:lhs secondaryTensor:rhs name:nil];
    if (fabsf(scale - 1.0f) > 1e-7f) {
        MPSGraphTensor* sc = [g constantWithScalar:scale dataType:MPSDataTypeBFloat16];
        out = [g multiplicationWithPrimaryTensor:out secondaryTensor:sc name:nil];
    }
    MPSGraphDevice* gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
    NSDictionary* feeds = @{
        pA: [[MPSGraphShapedType alloc] initWithShape:sA dataType:MPSDataTypeBFloat16],
        pB: [[MPSGraphShapedType alloc] initWithShape:sB dataType:MPSDataTypeBFloat16],
    };
    MPSGraphExecutable* exec = [g compileWithDevice:gdev feeds:feeds targetTensors:@[out] targetOperations:nil compilationDescriptor:nil];
    uint32_t c0 = tA ? a1 : a0;
    uint32_t c1 = tB ? b0 : b1;
    CachedGemm cg;
    cg.exec = exec;
    cg.shapeA = sA;
    cg.shapeB = sB;
    cg.shapeC = @[@(c0), @(c1)];
    return cg;
}

static CachedGemm compile_bmm_3d(id<MTLDevice> dev, uint32_t batch, uint32_t a0, uint32_t a1, int tA,
                                 uint32_t b0, uint32_t b1, int tB) {
    MPSGraph* g = [MPSGraph new];
    NSArray<NSNumber*>* sA = @[@(batch), @(a0), @(a1)];
    NSArray<NSNumber*>* sB = @[@(batch), @(b0), @(b1)];
    MPSGraphTensor* pA = [g placeholderWithShape:sA dataType:MPSDataTypeBFloat16 name:@"A"];
    MPSGraphTensor* pB = [g placeholderWithShape:sB dataType:MPSDataTypeBFloat16 name:@"B"];
    MPSGraphTensor* lhs = tA ? [g transposeTensor:pA dimension:1 withDimension:2 name:nil] : pA;
    MPSGraphTensor* rhs = tB ? [g transposeTensor:pB dimension:1 withDimension:2 name:nil] : pB;
    MPSGraphTensor* out = [g matrixMultiplicationWithPrimaryTensor:lhs secondaryTensor:rhs name:nil];
    MPSGraphDevice* gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
    NSDictionary* feeds = @{
        pA: [[MPSGraphShapedType alloc] initWithShape:sA dataType:MPSDataTypeBFloat16],
        pB: [[MPSGraphShapedType alloc] initWithShape:sB dataType:MPSDataTypeBFloat16],
    };
    MPSGraphExecutable* exec = [g compileWithDevice:gdev feeds:feeds targetTensors:@[out] targetOperations:nil compilationDescriptor:nil];
    uint32_t c0 = tA ? a1 : a0;
    uint32_t c1 = tB ? b0 : b1;
    CachedGemm cg;
    cg.exec = exec;
    cg.shapeA = sA;
    cg.shapeB = sB;
    cg.shapeC = @[@(batch), @(c0), @(c1)];
    return cg;
}

static inline void encode_gemm(MPSCommandBuffer* mcb, const CachedGemm* cg,
                               id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C) {
    MPSGraphTensorData* dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:A shape:cg->shapeA dataType:MPSDataTypeBFloat16];
    MPSGraphTensorData* dB = [[MPSGraphTensorData alloc] initWithMTLBuffer:B shape:cg->shapeB dataType:MPSDataTypeBFloat16];
    MPSGraphTensorData* dC = [[MPSGraphTensorData alloc] initWithMTLBuffer:C shape:cg->shapeC dataType:MPSDataTypeBFloat16];
    [cg->exec encodeToCommandBuffer:mcb inputsArray:@[dA, dB] resultsArray:@[dC] executionDescriptor:nil];
}

static void init_opt_matrix(MetalEngine* e, OptMatrix* om, uint32_t M, uint32_t N, int apply_wd) {
    om->M = M;
    om->N = N;
    om->apply_wd = apply_wd;
    om->w = alloc_buf(e, (size_t)M * N * 2);
    om->mom = alloc_buf(e, (size_t)M * N * 2);
    om->r = alloc_buf(e, (size_t)M * 4);
    om->c = alloc_buf(e, (size_t)N * 4);
    om->prev_rms = alloc_buf(e, 4);
    om->step_scale = alloc_buf(e, 4);
    memset(om->mom.contents, 0, (size_t)M * N * 2);
    float* rp = (float*)om->r.contents;
    for (uint32_t i = 0; i < M; ++i) rp[i] = 1e-6f;
    float* cp = (float*)om->c.contents;
    for (uint32_t j = 0; j < N; ++j) cp[j] = 1e-6f;
    ((float*)om->prev_rms.contents)[0] = 1.0f;
    ((float*)om->step_scale.contents)[0] = 0.0f;
}

static inline void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t n) {
    [enc setComputePipelineState:pso];
    uint32_t tg = 256;
    if (n < tg) tg = n > 0 ? n : 1;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static inline void dispatch_groups_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                      uint32_t groups, uint32_t tg) {
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static void encode_opt_step(MetalEngine* e, MPSCommandBuffer* mcb, OptMatrix* om, id<MTLBuffer> G,
                            float lr_cur, float wd) {
    uint32_t M = om->M, N = om->N;
    uint32_t total = M * N;
    uint32_t max_mn = M > N ? M : N;
    if (max_mn < 4) max_mn = 4;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    // 1) zero_stats
    [enc setBuffer:e->r_acc offset:0 atIndex:0];
    [enc setBuffer:e->c_acc offset:0 atIndex:1];
    [enc setBuffer:e->scalars offset:0 atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    [enc setBytes:&N length:4 atIndex:4];
    dispatch_1d(enc, e->p_zero_stats, max_mn);

    // 2) adafactor_rowcol_tile_bf16 (16x128 tiles)
    [enc setComputePipelineState:e->p_af_tile];
    [enc setBuffer:G offset:0 atIndex:0];
    [enc setBuffer:e->r_acc offset:0 atIndex:1];
    [enc setBuffer:e->c_acc offset:0 atIndex:2];
    [enc setBytes:&M length:4 atIndex:3];
    [enc setBytes:&N length:4 atIndex:4];
    uint32_t gx = (N + 127) / 128;
    uint32_t gy = (M + 15) / 16;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    // 3) adafactor_finalize_ema_f32
    [enc setBuffer:om->r offset:0 atIndex:0];
    [enc setBuffer:om->c offset:0 atIndex:1];
    [enc setBuffer:e->r_acc offset:0 atIndex:2];
    [enc setBuffer:e->c_acc offset:0 atIndex:3];
    [enc setBuffer:e->scalars offset:0 atIndex:4];
    [enc setBytes:&M length:4 atIndex:5];
    [enc setBytes:&N length:4 atIndex:6];
    dispatch_1d(enc, e->p_af_ema, max_mn);

    // 4) fused_adafactor_mom_weight_1pass_bf16 (4 elems/thread -> total/4 threads!)
    float lr_over_sn = lr_cur / sqrtf((float)N);
    float wd_decay = (om->apply_wd && wd > 0.0f) ? (1.0f - lr_cur * wd) : 1.0f;
    uint32_t n_thr = (total + 3) / 4;
    [enc setComputePipelineState:e->p_af_1pass];
    [enc setBuffer:om->w offset:0 atIndex:0];
    [enc setBuffer:om->mom offset:0 atIndex:1];
    [enc setBuffer:G offset:0 atIndex:2];
    [enc setBuffer:om->r offset:0 atIndex:3];
    [enc setBuffer:om->c offset:0 atIndex:4];
    [enc setBuffer:e->scalars offset:0 atIndex:5];
    [enc setBuffer:om->prev_rms offset:0 atIndex:6];
    [enc setBuffer:om->step_scale offset:0 atIndex:7];
    [enc setBytes:&lr_over_sn length:4 atIndex:8];
    [enc setBytes:&wd_decay length:4 atIndex:9];
    [enc setBytes:&M length:4 atIndex:10];
    [enc setBytes:&N length:4 atIndex:11];
    uint32_t tg = 256;
    uint32_t n_grp = (n_thr + tg - 1) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(n_grp, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];

    // 5) finalize_rms_f32
    [enc setComputePipelineState:e->p_fin_rms];
    [enc setBuffer:e->scalars offset:0 atIndex:0];
    [enc setBuffer:om->prev_rms offset:0 atIndex:1];
    [enc setBytes:&total length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
}

static void encode_forward(MetalEngine* e, MPSCommandBuffer* mcb, int save_cache) {
    uint32_t N_tok = e->N_tok, d = e->d, T = e->T, nh = e->nh, dh = e->dh;
    uint32_t is_causal = e->is_lang ? 1 : 0;
    uint32_t nd = N_tok * d;

    // 0) Embed + pos -> h_a
    if (e->is_lang) {
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        [enc setBuffer:e->x_in_buf offset:0 atIndex:0];
        [enc setBuffer:e->in_proj.w offset:0 atIndex:1];
        [enc setBuffer:e->pos offset:0 atIndex:2];
        [enc setBuffer:e->h_a offset:0 atIndex:3];
        [enc setBytes:&T length:4 atIndex:4];
        [enc setBytes:&d length:4 atIndex:5];
        [enc setBytes:&nd length:4 atIndex:6];
        dispatch_1d(enc, e->p_embed_lang, nd);
        [enc endEncoding];
    } else {
        encode_gemm(mcb, &e->g_in_vis, e->x_in_buf, e->in_proj.w, e->h_a);
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        [enc setBuffer:e->h_a offset:0 atIndex:0];
        [enc setBuffer:e->pos offset:0 atIndex:1];
        [enc setBytes:&T length:4 atIndex:2];
        [enc setBytes:&d length:4 atIndex:3];
        [enc setBytes:&nd length:4 atIndex:4];
        dispatch_1d(enc, e->p_add_pos, nd);
        [enc endEncoding];
    }

    id<MTLBuffer> h_cur = e->h_a;
    id<MTLBuffer> h_nxt = e->h_b;
    uint32_t soft_rows = e->B * nh * T;
    uint32_t soft_tg = (T <= 64) ? 64 : 128;
    uint32_t nd_q4 = (nd + 3) / 4;
    uint32_t n4d = N_tok * 4 * d;
    uint32_t n4d_q4 = (n4d + 3) / 4;

    for (uint32_t s = 0; s < e->L; ++s) {
        BlockState* blk = &e->blocks[s];
        id<MTLBuffer> b_x1 = save_cache ? blk->x1 : e->tmp_d;
        id<MTLBuffer> b_qkv = save_cache ? blk->qkv_a : e->tmp_3d;
        id<MTLBuffer> b_attn = save_cache ? blk->attn : e->ds_h;
        id<MTLBuffer> b_ctx = save_cache ? blk->ctx : e->v_h;
        id<MTLBuffer> b_x2 = save_cache ? blk->x2 : e->tmp_d;
        id<MTLBuffer> b_u = save_cache ? blk->u_mlp : e->tmp_4d_a;

        // LN1
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:h_cur offset:0 atIndex:0];
            [enc setBuffer:blk->ln1_w offset:0 atIndex:1];
            [enc setBuffer:blk->ln1_b offset:0 atIndex:2];
            [enc setBuffer:b_x1 offset:0 atIndex:3];
            [enc setBytes:&d length:4 atIndex:4];
            dispatch_groups_1d(enc, e->p_layernorm, N_tok, 256);
            [enc endEncoding];
        }
        // QKV fused GEMM
        encode_gemm(mcb, &e->g_qkv_fwd, b_x1, blk->qkv.w, b_qkv);
        // Split QKV -> Q, K, V
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:e->q_h offset:0 atIndex:1];
            [enc setBuffer:e->k_h offset:0 atIndex:2];
            [enc setBuffer:e->v_h offset:0 atIndex:3];
            [enc setBytes:&T length:4 atIndex:4];
            [enc setBytes:&nh length:4 atIndex:5];
            [enc setBytes:&dh length:4 atIndex:6];
            [enc setBytes:&nd length:4 atIndex:7];
            dispatch_1d(enc, e->p_split_qkv, nd);
            [enc endEncoding];
        }
        // Attention: scores = Q @ K^T -> softmax -> ctx_h = attn @ V -> merge -> ctx
        encode_gemm(mcb, &e->b_qk_t, e->q_h, e->k_h, e->scores_h);
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:e->scores_h offset:0 atIndex:0];
            [enc setBuffer:b_attn offset:0 atIndex:1];
            [enc setBytes:&T length:4 atIndex:2];
            [enc setBytes:&e->inv_sqrt_dh length:4 atIndex:3];
            [enc setBytes:&is_causal length:4 atIndex:4];
            dispatch_groups_1d(enc, e->p_attn_softmax, soft_rows, soft_tg);
            [enc endEncoding];
        }
        encode_gemm(mcb, &e->b_av, b_attn, e->v_h, e->dq_h);
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:e->dq_h offset:0 atIndex:0];
            [enc setBuffer:b_ctx offset:0 atIndex:1];
            [enc setBytes:&T length:4 atIndex:2];
            [enc setBytes:&nh length:4 atIndex:3];
            [enc setBytes:&dh length:4 atIndex:4];
            [enc setBytes:&nd length:4 atIndex:5];
            dispatch_1d(enc, e->p_merge_heads, nd);
            [enc endEncoding];
        }
        // O projection + residual add -> h_nxt (h_mid)
        encode_gemm(mcb, &e->g_o_fwd, b_ctx, blk->o.w, e->tmp_d);
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:h_cur offset:0 atIndex:0];
            [enc setBuffer:e->tmp_d offset:0 atIndex:1];
            [enc setBuffer:h_nxt offset:0 atIndex:2];
            [enc setBytes:&e->res_scale length:4 atIndex:3];
            [enc setBytes:&nd length:4 atIndex:4];
            dispatch_1d(enc, e->p_res_add, nd_q4);
            [enc endEncoding];
        }
        // LN2 on h_nxt -> b_x2
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:h_nxt offset:0 atIndex:0];
            [enc setBuffer:blk->ln2_w offset:0 atIndex:1];
            [enc setBuffer:blk->ln2_b offset:0 atIndex:2];
            [enc setBuffer:b_x2 offset:0 atIndex:3];
            [enc setBytes:&d length:4 atIndex:4];
            dispatch_groups_1d(enc, e->p_layernorm, N_tok, 256);
            [enc endEncoding];
        }
        // FC1 -> b_u -> GELU -> tmp_4d_b -> FC2 -> tmp_d -> residual add -> h_cur
        encode_gemm(mcb, &e->g_fc1_fwd, b_x2, blk->fc1.w, b_u);
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:b_u offset:0 atIndex:0];
            [enc setBuffer:e->tmp_4d_b offset:0 atIndex:1];
            [enc setBytes:&n4d length:4 atIndex:2];
            dispatch_1d(enc, e->p_gelu_fwd, n4d_q4);
            [enc endEncoding];
        }
        encode_gemm(mcb, &e->g_fc2_fwd, e->tmp_4d_b, blk->fc2.w, e->tmp_d);
        {
            id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
            [enc setBuffer:h_nxt offset:0 atIndex:0];
            [enc setBuffer:e->tmp_d offset:0 atIndex:1];
            [enc setBuffer:h_cur offset:0 atIndex:2];
            [enc setBytes:&e->res_scale length:4 atIndex:3];
            [enc setBytes:&nd length:4 atIndex:4];
            dispatch_1d(enc, e->p_res_add, nd_q4);
            [enc endEncoding];
        }
    }

    // Final LN -> tmp_d (or hf_pool directly for language)
    id<MTLBuffer> ln_out = e->is_lang ? e->hf_pool : e->tmp_d;
    {
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        [enc setBuffer:h_cur offset:0 atIndex:0];
        [enc setBuffer:e->ln_f_w offset:0 atIndex:1];
        [enc setBuffer:e->ln_f_b offset:0 atIndex:2];
        [enc setBuffer:ln_out offset:0 atIndex:3];
        [enc setBytes:&d length:4 atIndex:4];
        dispatch_groups_1d(enc, e->p_layernorm, N_tok, 256);
        [enc endEncoding];
    }
    if (!e->is_lang) {
        uint32_t bd = e->B * d;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        [enc setBuffer:e->tmp_d offset:0 atIndex:0];
        [enc setBuffer:e->hf_pool offset:0 atIndex:1];
        [enc setBytes:&T length:4 atIndex:2];
        [enc setBytes:&d length:4 atIndex:3];
        [enc setBytes:&bd length:4 atIndex:4];
        dispatch_1d(enc, e->p_mean_pool, bd);
        [enc endEncoding];
    }
    // Head linear -> logits_bf16 [N_out, C]
    encode_gemm(mcb, &e->g_head_fwd, e->hf_pool, e->head_w, e->logits_bf16);
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

static float compute_softmax_ce_and_err(const uint16_t* logits_bf, const float* bias, const int32_t* y,
                                        uint32_t N_out, uint32_t C, float* z_out_f32,
                                        uint16_t* e_bf_out, float* e_f32_out, float* gb_out) {
    if (gb_out) memset(gb_out, 0, (size_t)C * sizeof(float));
    double total_loss = 0.0;
    float inv_n = 1.0f / (float)N_out;
    for (uint32_t i = 0; i < N_out; ++i) {
        const uint16_t* row = logits_bf + (size_t)i * C;
        float* zrow = z_out_f32 + (size_t)i * C;
        float m = -1e30f;
        for (uint32_t c = 0; c < C; ++c) {
            float v = bf16_to_f32(row[c]) + bias[c];
            zrow[c] = v;
            if (v > m) m = v;
        }
        float s = 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            s += expf(zrow[c] - m);
        }
        int32_t yi = y[i];
        float lse = m + logf(s);
        total_loss += (double)(lse - zrow[yi]);
        if (e_bf_out || e_f32_out) {
            float inv_s = 1.0f / s;
            for (uint32_t c = 0; c < C; ++c) {
                float p = expf(zrow[c] - m) * inv_s;
                if ((int32_t)c == yi) p -= 1.0f;
                float ec = p * inv_n;
                if (gb_out) gb_out[c] += ec;
                if (e_bf_out) e_bf_out[(size_t)i * C + c] = f32_to_bf16(ec);
                if (e_f32_out) e_f32_out[(size_t)i * C + c] = ec;
            }
        }
    }
    return (float)(total_loss / (double)N_out);
}

static float ce_from_z(const float* z0, const float* z1, float alpha, const int32_t* y, uint32_t N_out, uint32_t C) {
    double tot = 0.0;
    for (uint32_t i = 0; i < N_out; ++i) {
        const float* r0 = z0 + (size_t)i * C;
        const float* r1 = z1 + (size_t)i * C;
        float m = -1e30f;
        for (uint32_t c = 0; c < C; ++c) {
            float v = r0[c] + alpha * (r1[c] - r0[c]);
            if (v > m) m = v;
        }
        float s = 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            float v = r0[c] + alpha * (r1[c] - r0[c]);
            s += expf(v - m);
        }
        int32_t yi = y[i];
        float zy = r0[yi] + alpha * (r1[yi] - r0[yi]);
        tot += (double)(m + logf(s) - zy);
    }
    return (float)(tot / (double)N_out);
}

static float newton_1d_ce_cpu(const float* z0, const float* z1, const int32_t* y, uint32_t N_out, uint32_t C) {
    float max_dz = 0.0f;
    size_t tot = (size_t)N_out * C;
    for (size_t i = 0; i < tot; ++i) {
        float d = fabsf(z1[i] - z0[i]);
        if (d > max_dz) max_dz = d;
    }
    if (max_dz < 1e-8f || !isfinite(max_dz)) return 0.0f;

    float a = 0.0f;
    float best_a = 0.0f;
    float best_l = ce_from_z(z0, z1, 0.0f, y, N_out, C);
    for (int it = 0; it < 6; ++it) {
        double g = 0.0, h = 0.0;
        for (uint32_t i = 0; i < N_out; ++i) {
            const float* r0 = z0 + (size_t)i * C;
            const float* r1 = z1 + (size_t)i * C;
            float m = -1e30f;
            for (uint32_t c = 0; c < C; ++c) {
                float v = r0[c] + a * (r1[c] - r0[c]);
                if (v > m) m = v;
            }
            float s = 0.0f;
            for (uint32_t c = 0; c < C; ++c) s += expf(r0[c] + a * (r1[c] - r0[c]) - m);
            float inv_s = 1.0f / s;
            double pdz = 0.0, pdz2 = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                float p = expf(r0[c] + a * (r1[c] - r0[c]) - m) * inv_s;
                double dz = (double)(r1[c] - r0[c]);
                pdz += p * dz;
                pdz2 += p * dz * dz;
            }
            int32_t yi = y[i];
            g += pdz - (double)(r1[yi] - r0[yi]);
            h += pdz2 - pdz * pdz;
        }
        g /= (double)N_out;
        h /= (double)N_out;
        if (!isfinite(g) || !isfinite(h) || h <= 1e-12) break;
        float a_new = a - (float)(g / (h + 1e-8));
        if (a_new < 0.0f) a_new = 0.0f;
        if (a_new > 1.0f) a_new = 1.0f;
        float l_new = ce_from_z(z0, z1, a_new, y, N_out, C);
        if (l_new < best_l) {
            best_l = l_new;
            best_a = a_new;
        }
        if (fabsf(a_new - a) < 1e-4f) break;
        a = a_new;
    }
    return best_a;
}

// ---------------- C ABI Exported to Rust ----------------

void* ies_metal_create(int is_lang, uint32_t B, uint32_t T, uint32_t d, uint32_t L,
                       uint32_t nh, uint32_t C, uint32_t patch_dim, const char* metal_src) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:metal_src];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            NSLog(@"Metal shader compile failed: %@", err);
            return NULL;
        }

        MetalEngine* e = (MetalEngine*)calloc(1, sizeof(MetalEngine));
        e->is_lang = is_lang;
        e->B = B; e->T = T; e->d = d; e->L = L; e->nh = nh; e->dh = d / nh;
        e->C = C; e->patch_dim = patch_dim;
        e->N_tok = B * T;
        e->N_out = is_lang ? (B * T) : B;
        e->res_scale = 1.0f / sqrtf(2.0f * (float)L);
        e->inv_sqrt_dh = 1.0f / sqrtf((float)(d / nh));
        e->dev = dev;
        e->queue = [dev newCommandQueue];
        e->lib = lib;

        e->p_embed_lang = make_pso(e, @"embed_lang_add_pos_bf16");
        e->p_add_pos = make_pso(e, @"add_pos_inplace_bf16");
        e->p_layernorm = make_pso(e, @"layernorm_bf16");
        e->p_res_add = make_pso(e, @"residual_add_scaled_bf16");
        e->p_split_qkv = make_pso(e, @"split_qkv_bf16");
        e->p_merge_heads = make_pso(e, @"merge_heads_bf16");
        e->p_split_heads = make_pso(e, @"split_heads_bf16");
        e->p_merge_dqkv = make_pso(e, @"merge_dqkv_bf16");
        e->p_attn_softmax = make_pso(e, @"attn_softmax_bf16");
        e->p_attn_softmax_bwd = make_pso(e, @"fused_attn_softmax_bwd_bf16");
        e->p_gelu_fwd = make_pso(e, @"gelu_fwd_bf16");
        e->p_gelu_deriv = make_pso(e, @"fused_gelu_and_mul_deriv_bf16");
        e->p_mean_pool = make_pso(e, @"mean_pool_bf16");
        e->p_embed_grad = make_pso(e, @"embed_grad_scatter_bf16");
        e->p_cast_f32_bf16 = make_pso(e, @"cast_f32_to_bf16");
        e->p_pos_grad = make_pso(e, @"pos_grad_sum_f32");
        e->p_pos_step = make_pso(e, @"pos_apply_step_bf16");
        e->p_bcast_vis_e = make_pso(e, @"broadcast_e_vision_bf16");
        e->p_zero_stats = make_pso(e, @"zero_stats_f32");
        e->p_af_tile = make_pso(e, @"adafactor_rowcol_tile_bf16");
        e->p_af_ema = make_pso(e, @"adafactor_finalize_ema_f32");
        e->p_af_1pass = make_pso(e, @"fused_adafactor_mom_weight_1pass_bf16");
        e->p_fin_rms = make_pso(e, @"finalize_rms_f32");
        e->p_rollback = make_pso(e, @"fused_rollback_bf16");
        e->p_head_adamw = make_pso(e, @"head_adamw_step_bf16");
        e->p_copy_bf16 = make_pso(e, @"copy_bf16");
        e->p_zero_f32 = make_pso(e, @"zero_f32");
        e->p_ln_unit = make_pso(e, @"layernorm_unit_bf16");
        e->p_ln_unit_bwd = make_pso(e, @"layernorm_unit_bwd_bf16");
        e->p_pool_2x2 = make_pso(e, @"pool_2x2_bf16");
        e->p_scatter_2x2 = make_pso(e, @"scatter_2x2_bf16");
        e->p_add_scaled = make_pso(e, @"add_scaled_bf16");
        e->p_mat_adamw = make_pso(e, @"matrix_adamw_step_bf16");
        e->p_mat_adamw_f32g = make_pso(e, @"matrix_adamw_step_f32grad");

        // Compile cached MPSGraph executables once
        uint32_t Nt = e->N_tok, No = e->N_out, Bnh = B * nh;
        float rs = e->res_scale;
        if (!is_lang) {
            e->g_in_vis = compile_gemm_2d(dev, Nt, patch_dim, 0, d, patch_dim, 1, 1.0f);
            e->g_in_vis_dw = compile_gemm_2d(dev, Nt, d, 1, Nt, patch_dim, 0, 1.0f);
        }
        e->g_qkv_fwd = compile_gemm_2d(dev, Nt, d, 0, 3 * d, d, 1, 1.0f);
        e->g_o_fwd = compile_gemm_2d(dev, Nt, d, 0, d, d, 1, 1.0f);
        e->g_fc1_fwd = compile_gemm_2d(dev, Nt, d, 0, 4 * d, d, 1, 1.0f);
        e->g_fc2_fwd = compile_gemm_2d(dev, Nt, 4 * d, 0, d, 4 * d, 1, 1.0f);
        e->g_head_fwd = compile_gemm_2d(dev, No, d, 0, C, d, 1, 1.0f);
        e->g_head_dw = compile_gemm_2d(dev, No, C, 1, No, d, 0, 1.0f);
        e->g_dh_from_e = compile_gemm_2d(dev, Nt, C, 0, C, d, 0, 1.0f);
        e->g_fc2_dx = compile_gemm_2d(dev, Nt, d, 0, d, 4 * d, 0, 1.0f);
        e->g_o_dx = compile_gemm_2d(dev, Nt, d, 0, d, d, 0, 1.0f);
        e->g_fc2_dw = compile_gemm_2d(dev, Nt, d, 1, Nt, 4 * d, 0, rs);
        e->g_fc1_dw = compile_gemm_2d(dev, Nt, 4 * d, 1, Nt, d, 0, rs);
        e->g_o_dw = compile_gemm_2d(dev, Nt, d, 1, Nt, d, 0, rs);
        e->g_qkv_dw = compile_gemm_2d(dev, Nt, 3 * d, 1, Nt, d, 0, rs);

        e->b_qk_t = compile_bmm_3d(dev, Bnh, T, e->dh, 0, T, e->dh, 1);
        e->b_av = compile_bmm_3d(dev, Bnh, T, T, 0, T, e->dh, 0);
        e->b_at_dctx = compile_bmm_3d(dev, Bnh, T, T, 1, T, e->dh, 0);
        e->b_dctx_vt = compile_bmm_3d(dev, Bnh, T, e->dh, 0, T, e->dh, 1);
        e->b_ds_k = compile_bmm_3d(dev, Bnh, T, T, 0, T, e->dh, 0);
        e->b_dst_q = compile_bmm_3d(dev, Bnh, T, T, 1, T, e->dh, 0);

        // Allocate parameters & optimizer states
        if (is_lang) {
            init_opt_matrix(e, &e->in_proj, C, d, 0);
        } else {
            init_opt_matrix(e, &e->in_proj, d, patch_dim, 1);
        }
        e->pos = alloc_buf(e, (size_t)T * d * 2);
        e->ln_f_w = alloc_buf(e, (size_t)d * 2);
        e->ln_f_b = alloc_buf(e, (size_t)d * 2);
        e->head_w = alloc_buf(e, (size_t)C * d * 2);
        e->head_w_prev = alloc_buf(e, (size_t)C * d * 2);
        e->head_w_f32 = alloc_buf(e, (size_t)C * d * 4);
        e->head_mw = alloc_buf(e, (size_t)C * d * 4);
        e->head_vw = alloc_buf(e, (size_t)C * d * 4);
        memset(e->head_w_f32.contents, 0, (size_t)C * d * 4);
        memset(e->head_mw.contents, 0, (size_t)C * d * 4);
        memset(e->head_vw.contents, 0, (size_t)C * d * 4);
        e->head_b_f32 = (float*)calloc(C, sizeof(float));
        e->head_mb = (float*)calloc(C, sizeof(float));
        e->head_vb = (float*)calloc(C, sizeof(float));

        e->blocks = (BlockState*)calloc(L, sizeof(BlockState));
        for (uint32_t s = 0; s < L; ++s) {
            BlockState* b = &e->blocks[s];
            b->ln1_w = alloc_buf(e, (size_t)d * 2);
            b->ln1_b = alloc_buf(e, (size_t)d * 2);
            b->ln2_w = alloc_buf(e, (size_t)d * 2);
            b->ln2_b = alloc_buf(e, (size_t)d * 2);
            init_opt_matrix(e, &b->qkv, 3 * d, d, 1);
            init_opt_matrix(e, &b->o, d, d, 1);
            init_opt_matrix(e, &b->fc1, 4 * d, d, 1);
            init_opt_matrix(e, &b->fc2, d, 4 * d, 1);
            b->x1 = alloc_buf(e, (size_t)Nt * d * 2);
            b->qkv_a = alloc_buf(e, (size_t)Nt * 3 * d * 2);
            b->attn = alloc_buf(e, (size_t)Bnh * T * T * 2);
            b->ctx = alloc_buf(e, (size_t)Nt * d * 2);
            b->x2 = alloc_buf(e, (size_t)Nt * d * 2);
            b->u_mlp = alloc_buf(e, (size_t)Nt * 4 * d * 2);
        }

        // Scratch buffers
        e->x_in_buf = alloc_buf(e, is_lang ? (size_t)Nt * 4 : (size_t)Nt * patch_dim * 2);
        e->h_a = alloc_buf(e, (size_t)Nt * d * 2);
        e->h_b = alloc_buf(e, (size_t)Nt * d * 2);
        e->tmp_d = alloc_buf(e, (size_t)Nt * d * 2);
        e->tmp_3d = alloc_buf(e, (size_t)Nt * 3 * d * 2);
        e->tmp_4d_a = alloc_buf(e, (size_t)Nt * 4 * d * 2);
        e->tmp_4d_b = alloc_buf(e, (size_t)Nt * 4 * d * 2);
        e->q_h = alloc_buf(e, (size_t)Nt * d * 2);
        e->k_h = alloc_buf(e, (size_t)Nt * d * 2);
        e->v_h = alloc_buf(e, (size_t)Nt * d * 2);
        e->dq_h = alloc_buf(e, (size_t)Nt * d * 2);
        e->dk_h = alloc_buf(e, (size_t)Nt * d * 2);
        e->dv_h = alloc_buf(e, (size_t)Nt * d * 2);
        e->scores_h = alloc_buf(e, (size_t)Bnh * T * T * 2);
        e->ds_h = alloc_buf(e, (size_t)Bnh * T * T * 2);
        e->hf_pool = alloc_buf(e, (size_t)No * d * 2);
        e->logits_bf16 = alloc_buf(e, (size_t)No * C * 2);
        e->e_out_bf16 = alloc_buf(e, (size_t)No * C * 2);
        e->e_tok_bf16 = is_lang ? e->e_out_bf16 : alloc_buf(e, (size_t)Nt * C * 2);
        e->e_pool_f32 = is_lang ? nil : alloc_buf(e, (size_t)B * C * 4);
        e->dh_L = alloc_buf(e, (size_t)Nt * d * 2);
        e->gw_head = alloc_buf(e, (size_t)C * d * 2);
        e->g_emb_f32 = is_lang ? alloc_buf(e, (size_t)C * d * 4) : nil;
        e->g_pos_f32 = alloc_buf(e, (size_t)T * d * 4);
        e->pos_norm2 = alloc_buf(e, 4);
        size_t max_g = (size_t)4 * d * d;
        if ((size_t)C * d > max_g) max_g = (size_t)C * d;
        e->G_scratch = alloc_buf(e, max_g * 2);
        uint32_t max_dim = 4 * d;
        if (C > max_dim) max_dim = C;
        e->r_acc = alloc_buf(e, (size_t)max_dim * 4);
        e->c_acc = alloc_buf(e, (size_t)max_dim * 4);
        e->scalars = alloc_buf(e, 16);

        e->z0_f32 = (float*)malloc((size_t)No * C * sizeof(float));
        e->z1_f32 = (float*)malloc((size_t)No * C * sizeof(float));
        return (void*)e;
    }
}

static void release_gemm(CachedGemm* cg) {
    cg->exec = nil;
    cg->shapeA = nil;
    cg->shapeB = nil;
    cg->shapeC = nil;
}

static void release_opt(OptMatrix* om) {
    om->w = nil;
    om->mom = nil;
    om->r = nil;
    om->c = nil;
    om->prev_rms = nil;
    om->step_scale = nil;
}

static void release_spatial_adam(SpatialAdam* a) {
    a->w_f32 = nil;
    a->m = nil;
    a->v = nil;
}

static void release_spatial_state(MetalEngine* e) {
    if (!e->spatial_ptr) return;
    SpatialLocalState* sp = (SpatialLocalState*)e->spatial_ptr;
    release_spatial_adam(&sp->in_adam);
    release_spatial_adam(&sp->pos_adam);
    for (uint32_t s = 0; s < e->L; ++s) {
        release_spatial_adam(&sp->blk_adam[s].qkv);
        release_spatial_adam(&sp->blk_adam[s].o);
        release_spatial_adam(&sp->blk_adam[s].fc1);
        release_spatial_adam(&sp->blk_adam[s].fc2);
        sp->blk_adam[s].h_mid = nil;
        SpatialAuxSlot* sl = &sp->slots[s];
        sl->w = nil; sl->w_prev = nil;
        release_spatial_adam(&sl->adam);
        free(sl->b_f32); free(sl->mb); free(sl->vb);
        sl->z_pool = nil; sl->logits = nil; sl->e_bf16 = nil;
        sl->h_saved = nil; sl->hn_saved = nil;
    }
    free(sp->blk_adam);
    free(sp->slots);
    free(sp->z_cum_f32);
    sp->h_top_saved = nil; sp->dh_4d_tmp = nil; sp->dh_s_tmp = nil;
    sp->dh_mid_tmp = nil; sp->gw_aux_tmp = nil;
    release_gemm(&sp->g_aux_fwd); release_gemm(&sp->g_aux_dw); release_gemm(&sp->g_aux_dx);
    release_gemm(&sp->g_fc1_dx);
    free(sp);
    e->spatial_ptr = NULL;
}

void ies_metal_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        release_spatial_state(e);
        free(e->head_b_f32);
        free(e->head_mb);
        free(e->head_vb);
        free(e->z0_f32);
        free(e->z1_f32);
        for (uint32_t s = 0; s < e->L; ++s) {
            BlockState* b = &e->blocks[s];
            b->ln1_w = nil; b->ln1_b = nil; b->ln2_w = nil; b->ln2_b = nil;
            release_opt(&b->qkv);
            release_opt(&b->o);
            release_opt(&b->fc1);
            release_opt(&b->fc2);
            b->x1 = nil; b->qkv_a = nil; b->attn = nil; b->ctx = nil; b->x2 = nil; b->u_mlp = nil;
        }
        free(e->blocks);
        release_opt(&e->in_proj);
        e->pos = nil; e->ln_f_w = nil; e->ln_f_b = nil;
        e->head_w = nil; e->head_w_prev = nil; e->head_w_f32 = nil; e->head_mw = nil; e->head_vw = nil;
        e->x_in_buf = nil; e->h_a = nil; e->h_b = nil; e->tmp_d = nil; e->tmp_3d = nil;
        e->tmp_4d_a = nil; e->tmp_4d_b = nil; e->q_h = nil; e->k_h = nil; e->v_h = nil;
        e->dq_h = nil; e->dk_h = nil; e->dv_h = nil; e->scores_h = nil; e->ds_h = nil;
        e->hf_pool = nil; e->logits_bf16 = nil; e->e_out_bf16 = nil; e->e_tok_bf16 = nil;
        e->e_pool_f32 = nil; e->dh_L = nil; e->gw_head = nil; e->g_emb_f32 = nil;
        e->g_pos_f32 = nil; e->pos_norm2 = nil; e->G_scratch = nil; e->r_acc = nil;
        e->c_acc = nil; e->scalars = nil;
        release_gemm(&e->g_in_vis); release_gemm(&e->g_in_vis_dw);
        release_gemm(&e->g_qkv_fwd); release_gemm(&e->g_o_fwd);
        release_gemm(&e->g_fc1_fwd); release_gemm(&e->g_fc2_fwd);
        release_gemm(&e->g_head_fwd); release_gemm(&e->g_head_dw);
        release_gemm(&e->g_dh_from_e); release_gemm(&e->g_fc2_dx);
        release_gemm(&e->g_o_dx); release_gemm(&e->g_fc2_dw);
        release_gemm(&e->g_fc1_dw); release_gemm(&e->g_o_dw);
        release_gemm(&e->g_qkv_dw); release_gemm(&e->b_qk_t);
        release_gemm(&e->b_av); release_gemm(&e->b_at_dctx);
        release_gemm(&e->b_dctx_vt); release_gemm(&e->b_ds_k);
        release_gemm(&e->b_dst_q);
        e->p_embed_lang = nil; e->p_add_pos = nil; e->p_layernorm = nil; e->p_res_add = nil;
        e->p_split_qkv = nil; e->p_merge_heads = nil; e->p_split_heads = nil; e->p_merge_dqkv = nil;
        e->p_attn_softmax = nil; e->p_attn_softmax_bwd = nil; e->p_gelu_fwd = nil; e->p_gelu_deriv = nil;
        e->p_mean_pool = nil; e->p_embed_grad = nil; e->p_cast_f32_bf16 = nil; e->p_pos_grad = nil;
        e->p_pos_step = nil; e->p_bcast_vis_e = nil; e->p_zero_stats = nil; e->p_af_tile = nil;
        e->p_af_ema = nil; e->p_af_1pass = nil; e->p_fin_rms = nil; e->p_rollback = nil;
        e->p_head_adamw = nil; e->p_copy_bf16 = nil; e->p_zero_f32 = nil;
        e->p_ln_unit = nil; e->p_ln_unit_bwd = nil; e->p_pool_2x2 = nil; e->p_scatter_2x2 = nil;
        e->p_add_scaled = nil; e->p_mat_adamw = nil; e->p_mat_adamw_f32g = nil;
        e->lib = nil; e->queue = nil; e->dev = nil;
        free(e);
    }
}

void ies_metal_set_global_weights(void* handle, const uint16_t* in_proj, const uint16_t* pos,
                                  const uint16_t* ln_f_w, const uint16_t* ln_f_b,
                                  const uint16_t* head_w, const uint16_t* head_b) {
    MetalEngine* e = (MetalEngine*)handle;
    size_t in_n = (size_t)e->in_proj.M * e->in_proj.N;
    memcpy(e->in_proj.w.contents, in_proj, in_n * 2);
    memcpy(e->pos.contents, pos, (size_t)e->T * e->d * 2);
    memcpy(e->ln_f_w.contents, ln_f_w, (size_t)e->d * 2);
    memcpy(e->ln_f_b.contents, ln_f_b, (size_t)e->d * 2);
    size_t hw_n = (size_t)e->C * e->d;
    memcpy(e->head_w.contents, head_w, hw_n * 2);
    float* hwf = (float*)e->head_w_f32.contents;
    for (size_t i = 0; i < hw_n; ++i) hwf[i] = bf16_to_f32(head_w[i]);
    for (uint32_t c = 0; c < e->C; ++c) e->head_b_f32[c] = bf16_to_f32(head_b[c]);
}

void ies_metal_get_global_weights(void* handle, uint16_t* in_proj, uint16_t* pos,
                                  uint16_t* ln_f_w, uint16_t* ln_f_b,
                                  uint16_t* head_w, uint16_t* head_b) {
    MetalEngine* e = (MetalEngine*)handle;
    size_t in_n = (size_t)e->in_proj.M * e->in_proj.N;
    memcpy(in_proj, e->in_proj.w.contents, in_n * 2);
    memcpy(pos, e->pos.contents, (size_t)e->T * e->d * 2);
    memcpy(ln_f_w, e->ln_f_w.contents, (size_t)e->d * 2);
    memcpy(ln_f_b, e->ln_f_b.contents, (size_t)e->d * 2);
    memcpy(head_w, e->head_w.contents, (size_t)e->C * e->d * 2);
    for (uint32_t c = 0; c < e->C; ++c) head_b[c] = f32_to_bf16(e->head_b_f32[c]);
}

void ies_metal_set_block_weights(void* handle, uint32_t s,
                                 const uint16_t* ln1_w, const uint16_t* ln1_b,
                                 const uint16_t* wq, const uint16_t* wk, const uint16_t* wv,
                                 const uint16_t* wo, const uint16_t* ln2_w, const uint16_t* ln2_b,
                                 const uint16_t* wfc1, const uint16_t* wfc2) {
    MetalEngine* e = (MetalEngine*)handle;
    BlockState* b = &e->blocks[s];
    size_t d = e->d;
    memcpy(b->ln1_w.contents, ln1_w, d * 2);
    memcpy(b->ln1_b.contents, ln1_b, d * 2);
    uint16_t* qkv_dst = (uint16_t*)b->qkv.w.contents;
    memcpy(qkv_dst, wq, d * d * 2);
    memcpy(qkv_dst + d * d, wk, d * d * 2);
    memcpy(qkv_dst + 2 * d * d, wv, d * d * 2);
    memcpy(b->o.w.contents, wo, d * d * 2);
    memcpy(b->ln2_w.contents, ln2_w, d * 2);
    memcpy(b->ln2_b.contents, ln2_b, d * 2);
    memcpy(b->fc1.w.contents, wfc1, 4 * d * d * 2);
    memcpy(b->fc2.w.contents, wfc2, 4 * d * d * 2);
}

void ies_metal_get_block_weights(void* handle, uint32_t s,
                                 uint16_t* wq, uint16_t* wk, uint16_t* wv,
                                 uint16_t* wo, uint16_t* wfc1, uint16_t* wfc2) {
    MetalEngine* e = (MetalEngine*)handle;
    BlockState* b = &e->blocks[s];
    size_t d = e->d;
    const uint16_t* qkv_src = (const uint16_t*)b->qkv.w.contents;
    memcpy(wq, qkv_src, d * d * 2);
    memcpy(wk, qkv_src + d * d, d * d * 2);
    memcpy(wv, qkv_src + 2 * d * d, d * d * 2);
    memcpy(wo, b->o.w.contents, d * d * 2);
    memcpy(wfc1, b->fc1.w.contents, 4 * d * d * 2);
    memcpy(wfc2, b->fc2.w.contents, 4 * d * d * 2);
}

void ies_metal_forward_eval(void* handle, const void* x_ptr, float* logits_out_f32) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        size_t x_bytes = e->is_lang ? ((size_t)e->N_tok * 4) : ((size_t)e->N_tok * e->patch_dim * 2);
        memcpy(e->x_in_buf.contents, x_ptr, x_bytes);
        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        encode_forward(e, mcb, 0);
        [mcb commit];
        [mcb waitUntilCompleted];
        const uint16_t* lbf = (const uint16_t*)e->logits_bf16.contents;
        for (uint32_t i = 0; i < e->N_out; ++i) {
            for (uint32_t c = 0; c < e->C; ++c) {
                logits_out_f32[(size_t)i * e->C + c] = bf16_to_f32(lbf[(size_t)i * e->C + c]) + e->head_b_f32[c];
            }
        }
    }
}

void ies_metal_train_step(void* handle, const void* x_ptr, const int32_t* y_ptr,
                          uint32_t step_idx, float lr_trunk, float lr_head, float wd,
                          int do_tr_check, float tr_tol,
                          float* out_loss, int* out_tr_accepted, float* out_fwds) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        size_t x_bytes = e->is_lang ? ((size_t)e->N_tok * 4) : ((size_t)e->N_tok * e->patch_dim * 2);
        memcpy(e->x_in_buf.contents, x_ptr, x_bytes);

        // ---- PASS 1: Single forward pass saving compact per-block activations ----
        MPSCommandBuffer* cb1 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        encode_forward(e, cb1, step_idx > 1 ? 1 : 0);
        [cb1 commit];
        [cb1 waitUntilCompleted];
        float fwds = 1.0f;

        // CPU fp32 softmax + CE + e_flat + head_b AdamW (zero-copy Unified Memory, <0.3 ms!)
        float gb[256];
        float l0 = compute_softmax_ce_and_err(
            (const uint16_t*)e->logits_bf16.contents, e->head_b_f32, y_ptr,
            e->N_out, e->C, e->z0_f32,
            (uint16_t*)e->e_out_bf16.contents,
            e->is_lang ? NULL : (float*)e->e_pool_f32.contents,
            gb
        );
        *out_loss = l0;

        float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step_idx));
        float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step_idx));
        for (uint32_t c = 0; c < e->C; ++c) {
            e->head_mb[c] = 0.9f * e->head_mb[c] + 0.1f * gb[c];
            e->head_vb[c] = 0.999f * e->head_vb[c] + 0.001f * (gb[c] * gb[c]);
            e->head_b_f32[c] -= lr_head * (e->head_mb[c] * inv_bc1) / (sqrtf(e->head_vb[c] * inv_bc2) + 1e-8f);
        }

        // ---- PASS 2: Head update + Block-local dW + 1-Pass Fused Metal Adafactor+Mom+Weight ----
        MPSCommandBuffer* cb2 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        uint32_t hw_total = e->C * e->d;
        // Snapshot head_w_prev before updating head_w
        {
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->head_w offset:0 atIndex:0];
            [enc setBuffer:e->head_w_prev offset:0 atIndex:1];
            [enc setBytes:&hw_total length:4 atIndex:2];
            dispatch_1d(enc, e->p_copy_bf16, hw_total);
            [enc endEncoding];
        }
        // Head gw = e_out^T @ hf_pool -> head_adamw_step
        encode_gemm(cb2, &e->g_head_dw, e->e_out_bf16, e->hf_pool, e->gw_head);
        {
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->head_w_f32 offset:0 atIndex:0];
            [enc setBuffer:e->head_w offset:0 atIndex:1];
            [enc setBuffer:e->head_mw offset:0 atIndex:2];
            [enc setBuffer:e->head_vw offset:0 atIndex:3];
            [enc setBuffer:e->gw_head offset:0 atIndex:4];
            [enc setBytes:&lr_head length:4 atIndex:5];
            [enc setBytes:&wd length:4 atIndex:6];
            [enc setBytes:&inv_bc1 length:4 atIndex:7];
            [enc setBytes:&inv_bc2 length:4 atIndex:8];
            [enc setBytes:&hw_total length:4 atIndex:9];
            dispatch_1d(enc, e->p_head_adamw, hw_total);
            [enc endEncoding];
        }

        if (step_idx == 1) {
            [cb2 commit];
            [cb2 waitUntilCompleted];
            *out_tr_accepted = -1;
            *out_fwds = fwds;
            return;
        }

        // Build e_tok_bf16 (Vision broadcasts e_pool / T) -> dh_L = e_tok @ head_w_prev
        if (!e->is_lang) {
            uint32_t ntc = e->N_tok * e->C;
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->e_pool_f32 offset:0 atIndex:0];
            [enc setBuffer:e->e_tok_bf16 offset:0 atIndex:1];
            [enc setBytes:&e->T length:4 atIndex:2];
            [enc setBytes:&e->C length:4 atIndex:3];
            [enc setBytes:&ntc length:4 atIndex:4];
            dispatch_1d(enc, e->p_bcast_vis_e, ntc);
            [enc endEncoding];
        }
        encode_gemm(cb2, &e->g_dh_from_e, e->e_tok_bf16, e->head_w_prev, e->dh_L);

        // Input projection + pos update (using dh_L)
        if (e->is_lang) {
            uint32_t cd = e->C * e->d;
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->g_emb_f32 offset:0 atIndex:0];
            [enc setBytes:&cd length:4 atIndex:1];
            dispatch_1d(enc, e->p_zero_f32, cd);

            [enc setBuffer:e->x_in_buf offset:0 atIndex:0];
            [enc setBuffer:e->dh_L offset:0 atIndex:1];
            [enc setBuffer:e->g_emb_f32 offset:0 atIndex:2];
            [enc setBytes:&e->N_tok length:4 atIndex:3];
            [enc setBytes:&e->d length:4 atIndex:4];
            dispatch_1d(enc, e->p_embed_grad, e->d);

            [enc setBuffer:e->g_emb_f32 offset:0 atIndex:0];
            [enc setBuffer:e->G_scratch offset:0 atIndex:1];
            [enc setBytes:&cd length:4 atIndex:2];
            dispatch_1d(enc, e->p_cast_f32_bf16, cd);
            [enc endEncoding];
            encode_opt_step(e, cb2, &e->in_proj, e->G_scratch, lr_trunk * 2.0f, 0.0f);
        } else {
            encode_gemm(cb2, &e->g_in_vis_dw, e->dh_L, e->x_in_buf, e->G_scratch);
            encode_opt_step(e, cb2, &e->in_proj, e->G_scratch, lr_trunk * 2.0f, wd);
        }
        // Pos update
        {
            uint32_t td = e->T * e->d;
            uint32_t one = 1;
            float pos_coeff = lr_trunk * 0.5f * sqrtf((float)e->T);
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->pos_norm2 offset:0 atIndex:0];
            [enc setBytes:&one length:4 atIndex:1];
            dispatch_1d(enc, e->p_zero_f32, 1);

            [enc setBuffer:e->dh_L offset:0 atIndex:0];
            [enc setBuffer:e->g_pos_f32 offset:0 atIndex:1];
            [enc setBuffer:e->pos_norm2 offset:0 atIndex:2];
            [enc setBytes:&e->B length:4 atIndex:3];
            [enc setBytes:&e->T length:4 atIndex:4];
            [enc setBytes:&e->d length:4 atIndex:5];
            dispatch_1d(enc, e->p_pos_grad, td);

            [enc setBuffer:e->pos offset:0 atIndex:0];
            [enc setBuffer:e->g_pos_f32 offset:0 atIndex:1];
            [enc setBuffer:e->pos_norm2 offset:0 atIndex:2];
            [enc setBytes:&pos_coeff length:4 atIndex:3];
            [enc setBytes:&td length:4 atIndex:4];
            dispatch_1d(enc, e->p_pos_step, td);
            [enc endEncoding];
        }

        // All L blocks: ZERO inter-layer chain rule, 17 d^2 GEMMs/block, 1-pass fused Metal optimizer!
        uint32_t nd = e->N_tok * e->d;
        uint32_t n4d = e->N_tok * 4 * e->d;
        uint32_t n4d_q4 = (n4d + 3) / 4;
        uint32_t soft_rows = e->B * e->nh * e->T;
        uint32_t soft_tg = (e->T <= 64) ? 64 : 128;

        for (uint32_t s = 0; s < e->L; ++s) {
            BlockState* blk = &e->blocks[s];

            // MLP local: du_raw = dh_L @ W_fc2 -> fused(a, du) -> g_fc2, g_fc1
            encode_gemm(cb2, &e->g_fc2_dx, e->dh_L, blk->fc2.w, e->tmp_4d_a);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->u_mlp offset:0 atIndex:0];
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:1];
                [enc setBuffer:e->tmp_4d_b offset:0 atIndex:2]; // a_mlp
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:3]; // du (in-place overwrite safe per element!)
                [enc setBytes:&n4d length:4 atIndex:4];
                dispatch_1d(enc, e->p_gelu_deriv, n4d_q4);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_fc2_dw, e->dh_L, e->tmp_4d_b, e->G_scratch);
            encode_opt_step(e, cb2, &blk->fc2, e->G_scratch, lr_trunk, wd);

            encode_gemm(cb2, &e->g_fc1_dw, e->tmp_4d_a, blk->x2, e->G_scratch);
            encode_opt_step(e, cb2, &blk->fc1, e->G_scratch, lr_trunk, wd);

            // Attn local: dctx = dh_L @ W_o -> g_o -> dV, dA, dS, dQ, dK -> fused g_qkv!
            encode_gemm(cb2, &e->g_o_dx, e->dh_L, blk->o.w, e->tmp_d);
            encode_gemm(cb2, &e->g_o_dw, e->dh_L, blk->ctx, e->G_scratch);
            encode_opt_step(e, cb2, &blk->o, e->G_scratch, lr_trunk, wd);

            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->qkv_a offset:0 atIndex:0];
                [enc setBuffer:e->q_h offset:0 atIndex:1];
                [enc setBuffer:e->k_h offset:0 atIndex:2];
                [enc setBuffer:e->v_h offset:0 atIndex:3];
                [enc setBytes:&e->T length:4 atIndex:4];
                [enc setBytes:&e->nh length:4 atIndex:5];
                [enc setBytes:&e->dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_split_qkv, nd);

                [enc setBuffer:e->tmp_d offset:0 atIndex:0];
                [enc setBuffer:e->dq_h offset:0 atIndex:1]; // reuse dq_h for dctx_h temporarily
                [enc setBytes:&e->T length:4 atIndex:2];
                [enc setBytes:&e->nh length:4 atIndex:3];
                [enc setBytes:&e->dh length:4 atIndex:4];
                [enc setBytes:&nd length:4 atIndex:5];
                dispatch_1d(enc, e->p_split_heads, nd);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->b_at_dctx, blk->attn, e->dq_h, e->dv_h);
            encode_gemm(cb2, &e->b_dctx_vt, e->dq_h, e->v_h, e->scores_h); // dA
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->attn offset:0 atIndex:0];
                [enc setBuffer:e->scores_h offset:0 atIndex:1];
                [enc setBuffer:e->ds_h offset:0 atIndex:2];
                [enc setBytes:&e->T length:4 atIndex:3];
                [enc setBytes:&e->inv_sqrt_dh length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_attn_softmax_bwd, soft_rows, soft_tg);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->b_ds_k, e->ds_h, e->k_h, e->dq_h);
            encode_gemm(cb2, &e->b_dst_q, e->ds_h, e->q_h, e->dk_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:e->dq_h offset:0 atIndex:0];
                [enc setBuffer:e->dk_h offset:0 atIndex:1];
                [enc setBuffer:e->dv_h offset:0 atIndex:2];
                [enc setBuffer:e->tmp_3d offset:0 atIndex:3];
                [enc setBytes:&e->T length:4 atIndex:4];
                [enc setBytes:&e->nh length:4 atIndex:5];
                [enc setBytes:&e->dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_merge_dqkv, nd);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_qkv_dw, e->tmp_3d, blk->x1, e->G_scratch);
            encode_opt_step(e, cb2, &blk->qkv, e->G_scratch, lr_trunk, wd);
        }
        fwds += 1.0f;

        // ---- Optional PASS 3: Global Zero-Memory ES Trust-Region Verification inside SAME cb2! ----
        if (do_tr_check) {
            encode_forward(e, cb2, 0);
            fwds += 1.0f;
        }
        [cb2 commit];
        [cb2 waitUntilCompleted];

        int tr_acc = -1;
        if (do_tr_check) {
            float l1 = compute_softmax_ce_and_err(
                (const uint16_t*)e->logits_bf16.contents, e->head_b_f32, y_ptr,
                e->N_out, e->C, e->z1_f32, NULL, NULL, NULL
            );
            if (isfinite(l1) && l1 <= l0 + tr_tol) {
                tr_acc = 1;
            } else {
                tr_acc = 0;
                float alpha = newton_1d_ce_cpu(e->z0_f32, e->z1_f32, y_ptr, e->N_out, e->C);
                float rollback = 1.0f - alpha;
                if (rollback > 1e-6f) {
                    MPSCommandBuffer* cb3 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
                    id<MTLComputeCommandEncoder> enc = [cb3 computeCommandEncoder];
                    [enc setComputePipelineState:e->p_rollback];
                    OptMatrix* mats[5];
                    uint32_t total = e->in_proj.M * e->in_proj.N;
                    [enc setBuffer:e->in_proj.w offset:0 atIndex:0];
                    [enc setBuffer:e->in_proj.mom offset:0 atIndex:1];
                    [enc setBuffer:e->in_proj.step_scale offset:0 atIndex:2];
                    [enc setBytes:&rollback length:4 atIndex:3];
                    [enc setBytes:&total length:4 atIndex:4];
                    dispatch_1d(enc, e->p_rollback, (total + 3) / 4);
                    for (uint32_t s = 0; s < e->L; ++s) {
                        mats[0] = &e->blocks[s].fc2;
                        mats[1] = &e->blocks[s].fc1;
                        mats[2] = &e->blocks[s].o;
                        mats[3] = &e->blocks[s].qkv;
                        for (int k = 0; k < 4; ++k) {
                            uint32_t mt = mats[k]->M * mats[k]->N;
                            [enc setBuffer:mats[k]->w offset:0 atIndex:0];
                            [enc setBuffer:mats[k]->mom offset:0 atIndex:1];
                            [enc setBuffer:mats[k]->step_scale offset:0 atIndex:2];
                            [enc setBytes:&rollback length:4 atIndex:3];
                            [enc setBytes:&mt length:4 atIndex:4];
                            dispatch_1d(enc, e->p_rollback, (mt + 3) / 4);
                        }
                    }
                    [enc endEncoding];
                    [cb3 commit];
                    [cb3 waitUntilCompleted];
                }
            }
        }
        *out_tr_accepted = tr_acc;
        *out_fwds = fwds;
    }
}

void ies_metal_memory_bytes(void* handle, uint64_t* out_alloc, uint64_t* out_driver) {
    MetalEngine* e = (MetalEngine*)handle;
    *out_alloc = e->total_alloc_bytes;
    *out_driver = (uint64_t)[e->dev currentAllocatedSize];
}

// General-purpose SSL forward: returns post-LN_f token features [N_tok, d] in bf16 (and optionally caches activations).
void ies_metal_forward_features(void* handle, const void* x_ptr, int save_cache, uint16_t* out_hf_bf16) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        size_t x_bytes = e->is_lang ? ((size_t)e->N_tok * 4) : ((size_t)e->N_tok * e->patch_dim * 2);
        memcpy(e->x_in_buf.contents, x_ptr, x_bytes);
        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        encode_forward(e, mcb, save_cache);
        [mcb commit];
        [mcb waitUntilCompleted];
        id<MTLBuffer> ln_out = e->is_lang ? e->hf_pool : e->tmp_d;
        memcpy(out_hf_bf16, ln_out.contents, (size_t)e->N_tok * e->d * 2);
    }
}

// General-purpose SSL local update: takes ANY full-rank-d final residual dh_L [N_tok, d] (bf16)
// and updates in_proj, pos, and all L blocks in ONE Metal command buffer using cached Pass-1 activations.
void ies_metal_local_update_with_dh(void* handle, const uint16_t* dh_bf16, float lr_trunk, float wd) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        uint32_t nd = e->N_tok * e->d;
        memcpy(e->dh_L.contents, dh_bf16, (size_t)nd * 2);

        MPSCommandBuffer* cb2 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];

        // 1) Input projection + pos update
        if (e->is_lang) {
            uint32_t cd = e->C * e->d;
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->g_emb_f32 offset:0 atIndex:0];
            [enc setBytes:&cd length:4 atIndex:1];
            dispatch_1d(enc, e->p_zero_f32, cd);

            [enc setBuffer:e->x_in_buf offset:0 atIndex:0];
            [enc setBuffer:e->dh_L offset:0 atIndex:1];
            [enc setBuffer:e->g_emb_f32 offset:0 atIndex:2];
            [enc setBytes:&e->N_tok length:4 atIndex:3];
            [enc setBytes:&e->d length:4 atIndex:4];
            dispatch_1d(enc, e->p_embed_grad, e->d);

            [enc setBuffer:e->g_emb_f32 offset:0 atIndex:0];
            [enc setBuffer:e->G_scratch offset:0 atIndex:1];
            [enc setBytes:&cd length:4 atIndex:2];
            dispatch_1d(enc, e->p_cast_f32_bf16, cd);
            [enc endEncoding];
            encode_opt_step(e, cb2, &e->in_proj, e->G_scratch, lr_trunk * 2.0f, 0.0f);
        } else {
            encode_gemm(cb2, &e->g_in_vis_dw, e->dh_L, e->x_in_buf, e->G_scratch);
            encode_opt_step(e, cb2, &e->in_proj, e->G_scratch, lr_trunk * 2.0f, wd);
        }
        {
            uint32_t td = e->T * e->d;
            uint32_t one = 1;
            float pos_coeff = lr_trunk * 0.5f * sqrtf((float)e->T);
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->pos_norm2 offset:0 atIndex:0];
            [enc setBytes:&one length:4 atIndex:1];
            dispatch_1d(enc, e->p_zero_f32, 1);

            [enc setBuffer:e->dh_L offset:0 atIndex:0];
            [enc setBuffer:e->g_pos_f32 offset:0 atIndex:1];
            [enc setBuffer:e->pos_norm2 offset:0 atIndex:2];
            [enc setBytes:&e->B length:4 atIndex:3];
            [enc setBytes:&e->T length:4 atIndex:4];
            [enc setBytes:&e->d length:4 atIndex:5];
            dispatch_1d(enc, e->p_pos_grad, td);

            [enc setBuffer:e->pos offset:0 atIndex:0];
            [enc setBuffer:e->g_pos_f32 offset:0 atIndex:1];
            [enc setBuffer:e->pos_norm2 offset:0 atIndex:2];
            [enc setBytes:&pos_coeff length:4 atIndex:3];
            [enc setBytes:&td length:4 atIndex:4];
            dispatch_1d(enc, e->p_pos_step, td);
            [enc endEncoding];
        }

        // 2) All L blocks: ZERO inter-layer chain rule, 17 d^2 GEMMs/block + 1-pass Metal optimizer
        uint32_t n4d = e->N_tok * 4 * e->d;
        uint32_t n4d_q4 = (n4d + 3) / 4;
        uint32_t soft_rows = e->B * e->nh * e->T;
        uint32_t soft_tg = (e->T <= 64) ? 64 : 128;

        for (uint32_t s = 0; s < e->L; ++s) {
            BlockState* blk = &e->blocks[s];
            encode_gemm(cb2, &e->g_fc2_dx, e->dh_L, blk->fc2.w, e->tmp_4d_a);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->u_mlp offset:0 atIndex:0];
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:1];
                [enc setBuffer:e->tmp_4d_b offset:0 atIndex:2];
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:3];
                [enc setBytes:&n4d length:4 atIndex:4];
                dispatch_1d(enc, e->p_gelu_deriv, n4d_q4);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_fc2_dw, e->dh_L, e->tmp_4d_b, e->G_scratch);
            encode_opt_step(e, cb2, &blk->fc2, e->G_scratch, lr_trunk, wd);

            encode_gemm(cb2, &e->g_fc1_dw, e->tmp_4d_a, blk->x2, e->G_scratch);
            encode_opt_step(e, cb2, &blk->fc1, e->G_scratch, lr_trunk, wd);

            encode_gemm(cb2, &e->g_o_dx, e->dh_L, blk->o.w, e->tmp_d);
            encode_gemm(cb2, &e->g_o_dw, e->dh_L, blk->ctx, e->G_scratch);
            encode_opt_step(e, cb2, &blk->o, e->G_scratch, lr_trunk, wd);

            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->qkv_a offset:0 atIndex:0];
                [enc setBuffer:e->q_h offset:0 atIndex:1];
                [enc setBuffer:e->k_h offset:0 atIndex:2];
                [enc setBuffer:e->v_h offset:0 atIndex:3];
                [enc setBytes:&e->T length:4 atIndex:4];
                [enc setBytes:&e->nh length:4 atIndex:5];
                [enc setBytes:&e->dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_split_qkv, nd);

                [enc setBuffer:e->tmp_d offset:0 atIndex:0];
                [enc setBuffer:e->dq_h offset:0 atIndex:1];
                [enc setBytes:&e->T length:4 atIndex:2];
                [enc setBytes:&e->nh length:4 atIndex:3];
                [enc setBytes:&e->dh length:4 atIndex:4];
                [enc setBytes:&nd length:4 atIndex:5];
                dispatch_1d(enc, e->p_split_heads, nd);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->b_at_dctx, blk->attn, e->dq_h, e->dv_h);
            encode_gemm(cb2, &e->b_dctx_vt, e->dq_h, e->v_h, e->scores_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->attn offset:0 atIndex:0];
                [enc setBuffer:e->scores_h offset:0 atIndex:1];
                [enc setBuffer:e->ds_h offset:0 atIndex:2];
                [enc setBytes:&e->T length:4 atIndex:3];
                [enc setBytes:&e->inv_sqrt_dh length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_attn_softmax_bwd, soft_rows, soft_tg);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->b_ds_k, e->ds_h, e->k_h, e->dq_h);
            encode_gemm(cb2, &e->b_dst_q, e->ds_h, e->q_h, e->dk_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:e->dq_h offset:0 atIndex:0];
                [enc setBuffer:e->dk_h offset:0 atIndex:1];
                [enc setBuffer:e->dv_h offset:0 atIndex:2];
                [enc setBuffer:e->tmp_3d offset:0 atIndex:3];
                [enc setBytes:&e->T length:4 atIndex:4];
                [enc setBytes:&e->nh length:4 atIndex:5];
                [enc setBytes:&e->dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_merge_dqkv, nd);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_qkv_dw, e->tmp_3d, blk->x1, e->G_scratch);
            encode_opt_step(e, cb2, &blk->qkv, e->G_scratch, lr_trunk, wd);
        }
        [cb2 commit];
        [cb2 waitUntilCompleted];
    }
}

// ===========================================================================
// Spatial 2x2 Quadrant Local Heads + InfoPro + Intra-Block MLP->Attn Engine
// (ZERO inter-layer backprop! ZERO autograd! 1-Pass Fused Metal AdamW!)
// ===========================================================================

static void init_spatial_adam_from_bf16(MetalEngine* e, SpatialAdam* a, id<MTLBuffer> w_bf16, size_t count) {
    a->w_f32 = alloc_buf(e, count * 4);
    a->m = alloc_buf(e, count * 4);
    a->v = alloc_buf(e, count * 4);
    const uint16_t* src = (const uint16_t*)w_bf16.contents;
    float* dst = (float*)a->w_f32.contents;
    for (size_t i = 0; i < count; ++i) dst[i] = bf16_to_f32(src[i]);
    memset(a->m.contents, 0, count * 4);
    memset(a->v.contents, 0, count * 4);
}

static uint64_t xorshift64_next(uint64_t* state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static float rand_normal_f32(uint64_t* state) {
    double u1 = ((double)(xorshift64_next(state) >> 11) + 0.5) / 9007199254740992.0;
    double u2 = ((double)(xorshift64_next(state) >> 11) + 0.5) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static void init_spatial_random_matrix(MetalEngine* e, id<MTLBuffer> __strong * w_out,
                                       id<MTLBuffer> __strong * w_prev_out,
                                       SpatialAdam* adam, size_t count, float std, uint64_t* rng) {
    *w_out = alloc_buf(e, count * 2);
    *w_prev_out = alloc_buf(e, count * 2);
    adam->w_f32 = alloc_buf(e, count * 4);
    adam->m = alloc_buf(e, count * 4);
    adam->v = alloc_buf(e, count * 4);
    uint16_t* wb = (uint16_t*)(*w_out).contents;
    float* wf = (float*)adam->w_f32.contents;
    for (size_t i = 0; i < count; ++i) {
        float val = rand_normal_f32(rng) * std;
        wf[i] = val;
        wb[i] = f32_to_bf16(val);
    }
    memset(adam->m.contents, 0, count * 4);
    memset(adam->v.contents, 0, count * 4);
}

static void encode_matrix_adamw(MetalEngine* e, MPSCommandBuffer* cb, SpatialAdam* adam,
                                id<MTLBuffer> w_bf16, id<MTLBuffer> g_bf16, uint32_t total,
                                float lr, float wd, float inv_bc1, float inv_bc2, float clip_g) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBuffer:adam->w_f32 offset:0 atIndex:0];
    [enc setBuffer:w_bf16 offset:0 atIndex:1];
    [enc setBuffer:adam->m offset:0 atIndex:2];
    [enc setBuffer:adam->v offset:0 atIndex:3];
    [enc setBuffer:g_bf16 offset:0 atIndex:4];
    [enc setBytes:&lr length:4 atIndex:5];
    [enc setBytes:&wd length:4 atIndex:6];
    [enc setBytes:&inv_bc1 length:4 atIndex:7];
    [enc setBytes:&inv_bc2 length:4 atIndex:8];
    [enc setBytes:&clip_g length:4 atIndex:9];
    [enc setBytes:&total length:4 atIndex:10];
    dispatch_1d(enc, e->p_mat_adamw, (total + 3) / 4);
    [enc endEncoding];
}

static float compute_softmax_ce_from_f32_soft(const float* z_f32, const float* y_soft,
                                              uint32_t N_out, uint32_t C,
                                              uint16_t* e_bf_out, float* e_f32_out, float* gb_out) {
    if (gb_out) memset(gb_out, 0, (size_t)C * sizeof(float));
    double total_loss = 0.0;
    float inv_n = 1.0f / (float)N_out;
    for (uint32_t i = 0; i < N_out; ++i) {
        const float* zrow = z_f32 + (size_t)i * C;
        const float* yrow = y_soft + (size_t)i * C;
        float m = -1e30f;
        for (uint32_t c = 0; c < C; ++c) {
            if (zrow[c] > m) m = zrow[c];
        }
        float sum_e = 0.0f;
        float probs[256];
        for (uint32_t c = 0; c < C; ++c) {
            float ev = expf(zrow[c] - m);
            probs[c] = ev;
            sum_e += ev;
        }
        float inv_s = 1.0f / fmaxf(sum_e, 1e-12f);
        float lse = m + logf(fmaxf(sum_e, 1e-12f));
        uint16_t* ebf = e_bf_out ? (e_bf_out + (size_t)i * C) : NULL;
        float* ef32 = e_f32_out ? (e_f32_out + (size_t)i * C) : NULL;
        for (uint32_t c = 0; c < C; ++c) {
            float yc = yrow[c];
            total_loss += (double)(yc * (lse - zrow[c]));
            float err = (probs[c] * inv_s - yc) * inv_n;
            if (ebf) ebf[c] = f32_to_bf16(err);
            if (ef32) ef32[c] = err;
            if (gb_out) gb_out[c] += err;
        }
    }
    return (float)(total_loss / (double)N_out);
}

static float compute_softmax_ce_from_f32(const float* z_f32, const int32_t* y,
                                         uint32_t N_out, uint32_t C,
                                         uint16_t* e_bf_out, float* e_f32_out, float* gb_out) {
    if (gb_out) memset(gb_out, 0, (size_t)C * sizeof(float));
    double total_loss = 0.0;
    float inv_n = 1.0f / (float)N_out;
    for (uint32_t i = 0; i < N_out; ++i) {
        const float* zrow = z_f32 + (size_t)i * C;
        float m = -1e30f;
        for (uint32_t c = 0; c < C; ++c) {
            if (zrow[c] > m) m = zrow[c];
        }
        float sum_e = 0.0f;
        float probs[256];
        for (uint32_t c = 0; c < C; ++c) {
            float ev = expf(zrow[c] - m);
            probs[c] = ev;
            sum_e += ev;
        }
        float inv_s = 1.0f / fmaxf(sum_e, 1e-12f);
        int32_t tgt = y[i];
        total_loss += (double)(m + logf(fmaxf(sum_e, 1e-12f)) - zrow[tgt]);
        uint16_t* ebf = e_bf_out ? (e_bf_out + (size_t)i * C) : NULL;
        float* ef32 = e_f32_out ? (e_f32_out + (size_t)i * C) : NULL;
        for (uint32_t c = 0; c < C; ++c) {
            float err = (probs[c] * inv_s - (c == (uint32_t)tgt ? 1.0f : 0.0f)) * inv_n;
            if (ebf) ebf[c] = f32_to_bf16(err);
            if (ef32) ef32[c] = err;
            if (gb_out) gb_out[c] += err;
        }
    }
    return (float)(total_loss / (double)N_out);
}

void ies_metal_enable_spatial_local(void* handle, int boost_mode, uint64_t seed) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        release_spatial_state(e);
        SpatialLocalState* sp = (SpatialLocalState*)calloc(1, sizeof(SpatialLocalState));
        sp->boost_mode = boost_mode ? 1 : 0;

        uint32_t B = e->B, T = e->T, d = e->d, L = e->L, C = e->C, Nt = e->N_tok;
        uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;

        init_spatial_adam_from_bf16(e, &sp->in_adam, e->in_proj.w, (size_t)e->in_proj.M * e->in_proj.N);
        init_spatial_adam_from_bf16(e, &sp->pos_adam, e->pos, (size_t)T * d);

        sp->blk_adam = (SpatialBlockAdam*)calloc(L, sizeof(SpatialBlockAdam));
        sp->slots = (SpatialAuxSlot*)calloc(L, sizeof(SpatialAuxSlot));

        float std_aux = 1.0f / sqrtf((float)(4 * d * (sp->boost_mode ? L : 1)));
        for (uint32_t s = 0; s < L; ++s) {
            BlockState* b = &e->blocks[s];
            init_spatial_adam_from_bf16(e, &sp->blk_adam[s].qkv, b->qkv.w, (size_t)3 * d * d);
            init_spatial_adam_from_bf16(e, &sp->blk_adam[s].o, b->o.w, (size_t)d * d);
            init_spatial_adam_from_bf16(e, &sp->blk_adam[s].fc1, b->fc1.w, (size_t)4 * d * d);
            init_spatial_adam_from_bf16(e, &sp->blk_adam[s].fc2, b->fc2.w, (size_t)d * 4 * d);
            sp->blk_adam[s].h_mid = alloc_buf(e, (size_t)Nt * d * 2);

            SpatialAuxSlot* sl = &sp->slots[s];
            init_spatial_random_matrix(e, &sl->w, &sl->w_prev, &sl->adam, (size_t)C * 4 * d, std_aux, &rng);
            sl->b_f32 = (float*)calloc(C, sizeof(float));
            sl->mb = (float*)calloc(C, sizeof(float));
            sl->vb = (float*)calloc(C, sizeof(float));
            sl->z_pool = alloc_buf(e, (size_t)B * 4 * d * 2);
            sl->logits = alloc_buf(e, (size_t)B * C * 2);
            sl->e_bf16 = alloc_buf(e, (size_t)B * C * 2);
            sl->h_saved = alloc_buf(e, (size_t)Nt * d * 2);
            sl->hn_saved = alloc_buf(e, (size_t)Nt * d * 2);
        }

        sp->h_top_saved = alloc_buf(e, (size_t)Nt * d * 2);
        sp->dh_4d_tmp = alloc_buf(e, (size_t)B * 4 * d * 2);
        sp->dh_s_tmp = alloc_buf(e, (size_t)Nt * d * 2);
        sp->dh_mid_tmp = alloc_buf(e, (size_t)Nt * d * 2);
        sp->gw_aux_tmp = alloc_buf(e, (size_t)C * 4 * d * 2);
        sp->z_cum_f32 = (float*)calloc((size_t)B * C, sizeof(float));

        sp->g_aux_fwd = compile_gemm_2d(e->dev, B, 4 * d, 0, C, 4 * d, 1, 1.0f);
        sp->g_aux_dw  = compile_gemm_2d(e->dev, B, C, 1, B, 4 * d, 0, 1.0f);
        sp->g_aux_dx  = compile_gemm_2d(e->dev, B, C, 0, C, 4 * d, 0, 1.0f);
        sp->g_fc1_dx  = compile_gemm_2d(e->dev, Nt, 4 * d, 0, 4 * d, d, 0, 1.0f);

        e->spatial_ptr = (void*)sp;
    }
}

static void encode_aux_head_forward(MetalEngine* e, SpatialLocalState* sp, MPSCommandBuffer* cb,
                                    id<MTLBuffer> h_src, uint32_t slot_idx) {
    SpatialAuxSlot* sl = &sp->slots[slot_idx];
    uint32_t nd = e->N_tok * e->d;
    uint32_t b4d = e->B * 4 * e->d;
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:h_src offset:0 atIndex:0];
        [enc setBuffer:sl->h_saved offset:0 atIndex:1];
        [enc setBytes:&nd length:4 atIndex:2];
        dispatch_1d(enc, e->p_copy_bf16, nd);

        [enc setBuffer:h_src offset:0 atIndex:0];
        [enc setBuffer:sl->hn_saved offset:0 atIndex:1];
        [enc setBytes:&e->d length:4 atIndex:2];
        dispatch_groups_1d(enc, e->p_ln_unit, e->N_tok, 256);

        [enc setBuffer:sl->hn_saved offset:0 atIndex:0];
        [enc setBuffer:sl->z_pool offset:0 atIndex:1];
        [enc setBytes:&e->d length:4 atIndex:2];
        [enc setBytes:&b4d length:4 atIndex:3];
        dispatch_1d(enc, e->p_pool_2x2, b4d);
        [enc endEncoding];
    }
    encode_gemm(cb, &sp->g_aux_fwd, sl->z_pool, sl->w, sl->logits);
}

static void train_step_spatial_impl(void* handle, const void* x_ptr, const int32_t* y_ptr,
                                    const float* y_soft_ptr, uint32_t step_idx,
                                    float lr_trunk, float lr_head, float wd, float* out_loss) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        SpatialLocalState* sp = (SpatialLocalState*)e->spatial_ptr;
        if (!sp || e->is_lang || e->T != 64) {
            *out_loss = NAN;
            return;
        }
        uint32_t B = e->B, T = e->T, d = e->d, L = e->L, C = e->C, P = e->patch_dim;
        uint32_t Nt = e->N_tok, nh = e->nh, dh = e->dh;
        uint32_t nd = Nt * d, nd_q4 = (nd + 3) / 4;
        uint32_t n4d = Nt * 4 * d, n4d_q4 = (n4d + 3) / 4;
        uint32_t soft_rows = B * nh * T;
        uint32_t soft_tg = 64;
        uint32_t is_causal = 0;

        memcpy(e->x_in_buf.contents, x_ptr, (size_t)Nt * P * 2);

        // ---- PASS 1 (1 single command buffer): Forward + ALL L spatial local heads + official top head ----
        MPSCommandBuffer* cb1 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        encode_gemm(cb1, &e->g_in_vis, e->x_in_buf, e->in_proj.w, e->h_a);
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setBuffer:e->h_a offset:0 atIndex:0];
            [enc setBuffer:e->pos offset:0 atIndex:1];
            [enc setBytes:&T length:4 atIndex:2];
            [enc setBytes:&d length:4 atIndex:3];
            [enc setBytes:&nd length:4 atIndex:4];
            dispatch_1d(enc, e->p_add_pos, nd);
            [enc endEncoding];
        }
        // Slot L-1 = input embed (in_proj + pos) 2x2 spatial head
        encode_aux_head_forward(e, sp, cb1, e->h_a, L - 1);

        id<MTLBuffer> h_cur = e->h_a;
        id<MTLBuffer> h_nxt = e->h_b;
        for (uint32_t s = 0; s < L; ++s) {
            BlockState* blk = &e->blocks[s];
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:h_cur offset:0 atIndex:0];
                [enc setBuffer:blk->ln1_w offset:0 atIndex:1];
                [enc setBuffer:blk->ln1_b offset:0 atIndex:2];
                [enc setBuffer:blk->x1 offset:0 atIndex:3];
                [enc setBytes:&d length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_layernorm, Nt, 256);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_qkv_fwd, blk->x1, blk->qkv.w, blk->qkv_a);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:blk->qkv_a offset:0 atIndex:0];
                [enc setBuffer:e->q_h offset:0 atIndex:1];
                [enc setBuffer:e->k_h offset:0 atIndex:2];
                [enc setBuffer:e->v_h offset:0 atIndex:3];
                [enc setBytes:&T length:4 atIndex:4];
                [enc setBytes:&nh length:4 atIndex:5];
                [enc setBytes:&dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_split_qkv, nd);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->b_qk_t, e->q_h, e->k_h, e->scores_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:e->scores_h offset:0 atIndex:0];
                [enc setBuffer:blk->attn offset:0 atIndex:1];
                [enc setBytes:&T length:4 atIndex:2];
                [enc setBytes:&e->inv_sqrt_dh length:4 atIndex:3];
                [enc setBytes:&is_causal length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_attn_softmax, soft_rows, soft_tg);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->b_av, blk->attn, e->v_h, e->dq_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:e->dq_h offset:0 atIndex:0];
                [enc setBuffer:blk->ctx offset:0 atIndex:1];
                [enc setBytes:&T length:4 atIndex:2];
                [enc setBytes:&nh length:4 atIndex:3];
                [enc setBytes:&dh length:4 atIndex:4];
                [enc setBytes:&nd length:4 atIndex:5];
                dispatch_1d(enc, e->p_merge_heads, nd);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_o_fwd, blk->ctx, blk->o.w, e->tmp_d);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:h_cur offset:0 atIndex:0];
                [enc setBuffer:e->tmp_d offset:0 atIndex:1];
                [enc setBuffer:h_nxt offset:0 atIndex:2];
                [enc setBytes:&e->res_scale length:4 atIndex:3];
                [enc setBytes:&nd length:4 atIndex:4];
                dispatch_1d(enc, e->p_res_add, nd_q4);

                // Save h_mid[s] for intra-block ln2_bwd ONLY!
                [enc setBuffer:h_nxt offset:0 atIndex:0];
                [enc setBuffer:sp->blk_adam[s].h_mid offset:0 atIndex:1];
                [enc setBytes:&nd length:4 atIndex:2];
                dispatch_1d(enc, e->p_copy_bf16, nd);

                [enc setBuffer:h_nxt offset:0 atIndex:0];
                [enc setBuffer:blk->ln2_w offset:0 atIndex:1];
                [enc setBuffer:blk->ln2_b offset:0 atIndex:2];
                [enc setBuffer:blk->x2 offset:0 atIndex:3];
                [enc setBytes:&d length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_layernorm, Nt, 256);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_fc1_fwd, blk->x2, blk->fc1.w, blk->u_mlp);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:blk->u_mlp offset:0 atIndex:0];
                [enc setBuffer:e->tmp_4d_b offset:0 atIndex:1];
                [enc setBytes:&n4d length:4 atIndex:2];
                dispatch_1d(enc, e->p_gelu_fwd, n4d_q4);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_fc2_fwd, e->tmp_4d_b, blk->fc2.w, e->tmp_d);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:h_nxt offset:0 atIndex:0];
                [enc setBuffer:e->tmp_d offset:0 atIndex:1];
                [enc setBuffer:h_cur offset:0 atIndex:2];
                [enc setBytes:&e->res_scale length:4 atIndex:3];
                [enc setBytes:&nd length:4 atIndex:4];
                dispatch_1d(enc, e->p_res_add, nd_q4);
                [enc endEncoding];
            }
            if (s < L - 1) {
                encode_aux_head_forward(e, sp, cb1, h_cur, s);
            } else {
                // Top block L-1: save h_top_saved, run official ln_f -> mean_pool -> head_w
                uint32_t bd = B * d;
                {
                    id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                    [enc setBuffer:h_cur offset:0 atIndex:0];
                    [enc setBuffer:sp->h_top_saved offset:0 atIndex:1];
                    [enc setBytes:&nd length:4 atIndex:2];
                    dispatch_1d(enc, e->p_copy_bf16, nd);

                    [enc setBuffer:h_cur offset:0 atIndex:0];
                    [enc setBuffer:e->ln_f_w offset:0 atIndex:1];
                    [enc setBuffer:e->ln_f_b offset:0 atIndex:2];
                    [enc setBuffer:e->tmp_d offset:0 atIndex:3];
                    [enc setBytes:&d length:4 atIndex:4];
                    dispatch_groups_1d(enc, e->p_layernorm, Nt, 256);

                    [enc setBuffer:e->tmp_d offset:0 atIndex:0];
                    [enc setBuffer:e->hf_pool offset:0 atIndex:1];
                    [enc setBytes:&T length:4 atIndex:2];
                    [enc setBytes:&d length:4 atIndex:3];
                    [enc setBytes:&bd length:4 atIndex:4];
                    dispatch_1d(enc, e->p_mean_pool, bd);
                    [enc endEncoding];
                }
                encode_gemm(cb1, &e->g_head_fwd, e->hf_pool, e->head_w, e->logits_bf16);
            }
        }
        [cb1 commit];
        [cb1 waitUntilCompleted];

        // ---- CPU fp32 Softmax CE + Bias AdamW for top head + all L spatial heads (<0.4 ms Unified Memory!) ----
        float inv_bc1 = 1.0f / (1.0f - powf(0.9f, (float)step_idx));
        float inv_bc2 = 1.0f / (1.0f - powf(0.999f, (float)step_idx));
        float gb[256];

        if (!sp->boost_mode) {
            float l0;
            if (y_soft_ptr) {
                const uint16_t* tbf = (const uint16_t*)e->logits_bf16.contents;
                for (uint32_t i = 0; i < B; ++i)
                    for (uint32_t c = 0; c < C; ++c)
                        e->z0_f32[(size_t)i * C + c] = bf16_to_f32(tbf[(size_t)i * C + c]) + e->head_b_f32[c];
                l0 = compute_softmax_ce_from_f32_soft(
                    e->z0_f32, y_soft_ptr, B, C, (uint16_t*)e->e_out_bf16.contents, (float*)e->e_pool_f32.contents, gb
                );
            } else {
                l0 = compute_softmax_ce_and_err(
                    (const uint16_t*)e->logits_bf16.contents, e->head_b_f32, y_ptr,
                    B, C, e->z0_f32,
                    (uint16_t*)e->e_out_bf16.contents, (float*)e->e_pool_f32.contents, gb
                );
            }
            *out_loss = l0;
            for (uint32_t c = 0; c < C; ++c) {
                e->head_mb[c] = 0.9f * e->head_mb[c] + 0.1f * gb[c];
                e->head_vb[c] = 0.999f * e->head_vb[c] + 0.001f * (gb[c] * gb[c]);
                e->head_b_f32[c] -= lr_head * (e->head_mb[c] * inv_bc1) / (sqrtf(e->head_vb[c] * inv_bc2) + 1e-8f);
            }
            for (uint32_t slot = 0; slot < L; ++slot) {
                SpatialAuxSlot* sl = &sp->slots[slot];
                if (y_soft_ptr) {
                    const uint16_t* lbf = (const uint16_t*)sl->logits.contents;
                    for (uint32_t i = 0; i < B; ++i)
                        for (uint32_t c = 0; c < C; ++c)
                            e->z1_f32[(size_t)i * C + c] = bf16_to_f32(lbf[(size_t)i * C + c]) + sl->b_f32[c];
                    compute_softmax_ce_from_f32_soft(e->z1_f32, y_soft_ptr, B, C, (uint16_t*)sl->e_bf16.contents, NULL, gb);
                } else {
                    compute_softmax_ce_and_err(
                        (const uint16_t*)sl->logits.contents, sl->b_f32, y_ptr,
                        B, C, e->z1_f32, (uint16_t*)sl->e_bf16.contents, NULL, gb
                    );
                }
                for (uint32_t c = 0; c < C; ++c) {
                    sl->mb[c] = 0.9f * sl->mb[c] + 0.1f * gb[c];
                    sl->vb[c] = 0.999f * sl->vb[c] + 0.001f * (gb[c] * gb[c]);
                    sl->b_f32[c] -= lr_head * (sl->mb[c] * inv_bc1) / (sqrtf(sl->vb[c] * inv_bc2) + 1e-8f);
                }
            }
        } else {
            // Cascaded Residual-Boosting Deep Supervision: z_s = sg(z_{s-1}) + Head_s(h_s)
            float* zc = sp->z_cum_f32;
            memset(zc, 0, (size_t)B * C * sizeof(float));
            // Order: in_proj (slot L-1) -> block 0 -> ... -> block L-2 -> top block L-1
            for (uint32_t ord = 0; ord < L; ++ord) {
                uint32_t slot = (ord == 0) ? (L - 1) : (ord - 1);
                SpatialAuxSlot* sl = &sp->slots[slot];
                const uint16_t* lbf = (const uint16_t*)sl->logits.contents;
                for (uint32_t i = 0; i < B; ++i) {
                    for (uint32_t c = 0; c < C; ++c) {
                        zc[(size_t)i * C + c] += bf16_to_f32(lbf[(size_t)i * C + c]) + sl->b_f32[c];
                    }
                }
                if (y_soft_ptr) {
                    compute_softmax_ce_from_f32_soft(zc, y_soft_ptr, B, C, (uint16_t*)sl->e_bf16.contents, NULL, gb);
                } else {
                    compute_softmax_ce_from_f32(zc, y_ptr, B, C, (uint16_t*)sl->e_bf16.contents, NULL, gb);
                }
                for (uint32_t c = 0; c < C; ++c) {
                    sl->mb[c] = 0.9f * sl->mb[c] + 0.1f * gb[c];
                    sl->vb[c] = 0.999f * sl->vb[c] + 0.001f * (gb[c] * gb[c]);
                    sl->b_f32[c] -= lr_head * (sl->mb[c] * inv_bc1) / (sqrtf(sl->vb[c] * inv_bc2) + 1e-8f);
                }
            }
            const uint16_t* tbf = (const uint16_t*)e->logits_bf16.contents;
            for (uint32_t i = 0; i < B; ++i) {
                for (uint32_t c = 0; c < C; ++c) {
                    zc[(size_t)i * C + c] += bf16_to_f32(tbf[(size_t)i * C + c]) + e->head_b_f32[c];
                }
            }
            float l0 = y_soft_ptr
                ? compute_softmax_ce_from_f32_soft(zc, y_soft_ptr, B, C, (uint16_t*)e->e_out_bf16.contents, (float*)e->e_pool_f32.contents, gb)
                : compute_softmax_ce_from_f32(zc, y_ptr, B, C, (uint16_t*)e->e_out_bf16.contents, (float*)e->e_pool_f32.contents, gb);
            *out_loss = l0;
            for (uint32_t c = 0; c < C; ++c) {
                e->head_mb[c] = 0.9f * e->head_mb[c] + 0.1f * gb[c];
                e->head_vb[c] = 0.999f * e->head_vb[c] + 0.001f * (gb[c] * gb[c]);
                e->head_b_f32[c] -= lr_head * (e->head_mb[c] * inv_bc1) / (sqrtf(e->head_vb[c] * inv_bc2) + 1e-8f);
            }
        }

        // ---- PASS 2 (1 single command buffer): Strictly Block-Local Updates (ZERO inter-layer backprop!) ----
        MPSCommandBuffer* cb2 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        float clip_g = 1.0f;
        uint32_t hw_tot = C * d;
        uint32_t aux_tot = C * 4 * d;

        // 1) Update official top head + snapshot prev
        {
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->head_w offset:0 atIndex:0];
            [enc setBuffer:e->head_w_prev offset:0 atIndex:1];
            [enc setBytes:&hw_tot length:4 atIndex:2];
            dispatch_1d(enc, e->p_copy_bf16, hw_tot);
            [enc endEncoding];
        }
        encode_gemm(cb2, &e->g_head_dw, e->e_out_bf16, e->hf_pool, e->gw_head);
        {
            id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
            [enc setBuffer:e->head_w_f32 offset:0 atIndex:0];
            [enc setBuffer:e->head_w offset:0 atIndex:1];
            [enc setBuffer:e->head_mw offset:0 atIndex:2];
            [enc setBuffer:e->head_vw offset:0 atIndex:3];
            [enc setBuffer:e->gw_head offset:0 atIndex:4];
            [enc setBytes:&lr_head length:4 atIndex:5];
            [enc setBytes:&wd length:4 atIndex:6];
            [enc setBytes:&inv_bc1 length:4 atIndex:7];
            [enc setBytes:&inv_bc2 length:4 atIndex:8];
            [enc setBytes:&hw_tot length:4 atIndex:9];
            dispatch_1d(enc, e->p_head_adamw, hw_tot);
            [enc endEncoding];
        }

        // 2) Snapshot & update all L spatial 2x2 local heads
        for (uint32_t slot = 0; slot < L; ++slot) {
            SpatialAuxSlot* sl = &sp->slots[slot];
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:sl->w offset:0 atIndex:0];
                [enc setBuffer:sl->w_prev offset:0 atIndex:1];
                [enc setBytes:&aux_tot length:4 atIndex:2];
                dispatch_1d(enc, e->p_copy_bf16, aux_tot);
                [enc endEncoding];
            }
            encode_gemm(cb2, &sp->g_aux_dw, sl->e_bf16, sl->z_pool, sp->gw_aux_tmp);
            encode_matrix_adamw(e, cb2, &sl->adam, sl->w, sp->gw_aux_tmp, aux_tot, lr_head, wd, inv_bc1, inv_bc2, clip_g);
        }

        // 3) Update input patch projection + pos using slot L-1 (2x2 spatial head)
        {
            SpatialAuxSlot* sl = &sp->slots[L - 1];
            encode_gemm(cb2, &sp->g_aux_dx, sl->e_bf16, sl->w_prev, sp->dh_4d_tmp);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:sp->dh_4d_tmp offset:0 atIndex:0];
                [enc setBuffer:e->dh_L offset:0 atIndex:1];
                [enc setBytes:&d length:4 atIndex:2];
                [enc setBytes:&nd length:4 atIndex:3];
                dispatch_1d(enc, e->p_scatter_2x2, nd);

                [enc setBuffer:sl->h_saved offset:0 atIndex:0];
                [enc setBuffer:e->dh_L offset:0 atIndex:1];
                [enc setBuffer:sp->dh_s_tmp offset:0 atIndex:2];
                [enc setBytes:&d length:4 atIndex:3];
                dispatch_groups_1d(enc, e->p_ln_unit_bwd, Nt, 256);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_in_vis_dw, sp->dh_s_tmp, e->x_in_buf, e->G_scratch);
            encode_matrix_adamw(e, cb2, &sp->in_adam, e->in_proj.w, e->G_scratch,
                                e->in_proj.M * e->in_proj.N, lr_trunk, wd, inv_bc1, inv_bc2, clip_g);
            uint32_t td = T * d;
            uint32_t one = 1;
            float wd_zero = 0.0f;
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:e->pos_norm2 offset:0 atIndex:0];
                [enc setBytes:&one length:4 atIndex:1];
                dispatch_1d(enc, e->p_zero_f32, 1);

                [enc setBuffer:sp->dh_s_tmp offset:0 atIndex:0];
                [enc setBuffer:e->g_pos_f32 offset:0 atIndex:1];
                [enc setBuffer:e->pos_norm2 offset:0 atIndex:2];
                [enc setBytes:&B length:4 atIndex:3];
                [enc setBytes:&T length:4 atIndex:4];
                [enc setBytes:&d length:4 atIndex:5];
                dispatch_1d(enc, e->p_pos_grad, td);

                [enc setBuffer:sp->pos_adam.w_f32 offset:0 atIndex:0];
                [enc setBuffer:e->pos offset:0 atIndex:1];
                [enc setBuffer:sp->pos_adam.m offset:0 atIndex:2];
                [enc setBuffer:sp->pos_adam.v offset:0 atIndex:3];
                [enc setBuffer:e->g_pos_f32 offset:0 atIndex:4];
                [enc setBytes:&lr_trunk length:4 atIndex:5];
                [enc setBytes:&wd_zero length:4 atIndex:6];
                [enc setBytes:&inv_bc1 length:4 atIndex:7];
                [enc setBytes:&inv_bc2 length:4 atIndex:8];
                [enc setBytes:&clip_g length:4 atIndex:9];
                [enc setBytes:&td length:4 atIndex:10];
                dispatch_1d(enc, e->p_mat_adamw_f32g, (td + 3) / 4);
                [enc endEncoding];
            }
        }

        // 4) Update all L blocks STRICTLY LOCALLY (ZERO inter-layer backprop!)
        for (uint32_t s = 0; s < L; ++s) {
            BlockState* blk = &e->blocks[s];
            SpatialBlockAdam* ba = &sp->blk_adam[s];

            if (s < L - 1) {
                SpatialAuxSlot* sl = &sp->slots[s];
                encode_gemm(cb2, &sp->g_aux_dx, sl->e_bf16, sl->w_prev, sp->dh_4d_tmp);
                {
                    id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                    [enc setBuffer:sp->dh_4d_tmp offset:0 atIndex:0];
                    [enc setBuffer:e->dh_L offset:0 atIndex:1];
                    [enc setBytes:&d length:4 atIndex:2];
                    [enc setBytes:&nd length:4 atIndex:3];
                    dispatch_1d(enc, e->p_scatter_2x2, nd);

                    [enc setBuffer:sl->h_saved offset:0 atIndex:0];
                    [enc setBuffer:e->dh_L offset:0 atIndex:1];
                    [enc setBuffer:sp->dh_s_tmp offset:0 atIndex:2];
                    [enc setBytes:&d length:4 atIndex:3];
                    dispatch_groups_1d(enc, e->p_ln_unit_bwd, Nt, 256);
                    [enc endEncoding];
                }
            } else {
                // Top block L-1: official final residual e_L -> dh_L -> ln_f_bwd -> dh_s_tmp
                uint32_t ntc = Nt * C;
                {
                    id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                    [enc setBuffer:e->e_pool_f32 offset:0 atIndex:0];
                    [enc setBuffer:e->e_tok_bf16 offset:0 atIndex:1];
                    [enc setBytes:&T length:4 atIndex:2];
                    [enc setBytes:&C length:4 atIndex:3];
                    [enc setBytes:&ntc length:4 atIndex:4];
                    dispatch_1d(enc, e->p_bcast_vis_e, ntc);
                    [enc endEncoding];
                }
                encode_gemm(cb2, &e->g_dh_from_e, e->e_tok_bf16, e->head_w_prev, e->dh_L);
                {
                    id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                    [enc setBuffer:sp->h_top_saved offset:0 atIndex:0];
                    [enc setBuffer:e->dh_L offset:0 atIndex:1];
                    [enc setBuffer:sp->dh_s_tmp offset:0 atIndex:2];
                    [enc setBytes:&d length:4 atIndex:3];
                    dispatch_groups_1d(enc, e->p_ln_unit_bwd, Nt, 256);
                    [enc endEncoding];
                }
            }

            // MLP local
            encode_gemm(cb2, &e->g_fc2_dx, sp->dh_s_tmp, blk->fc2.w, e->tmp_4d_a);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->u_mlp offset:0 atIndex:0];
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:1];
                [enc setBuffer:e->tmp_4d_b offset:0 atIndex:2];
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:3];
                [enc setBytes:&n4d length:4 atIndex:4];
                dispatch_1d(enc, e->p_gelu_deriv, n4d_q4);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_fc2_dw, sp->dh_s_tmp, e->tmp_4d_b, e->G_scratch);
            encode_matrix_adamw(e, cb2, &ba->fc2, blk->fc2.w, e->G_scratch, d * 4 * d, lr_trunk, wd, inv_bc1, inv_bc2, clip_g);

            // Intra-block MLP -> Attn residual ONLY (NEVER crosses block boundary!)
            encode_gemm(cb2, &sp->g_fc1_dx, e->tmp_4d_a, blk->fc1.w, e->tmp_d);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:ba->h_mid offset:0 atIndex:0];
                [enc setBuffer:e->tmp_d offset:0 atIndex:1];
                [enc setBuffer:e->dh_L offset:0 atIndex:2];
                [enc setBytes:&d length:4 atIndex:3];
                dispatch_groups_1d(enc, e->p_ln_unit_bwd, Nt, 256);

                [enc setBuffer:sp->dh_s_tmp offset:0 atIndex:0];
                [enc setBuffer:e->dh_L offset:0 atIndex:1];
                [enc setBuffer:sp->dh_mid_tmp offset:0 atIndex:2];
                [enc setBytes:&e->res_scale length:4 atIndex:3];
                [enc setBytes:&nd length:4 atIndex:4];
                dispatch_1d(enc, e->p_add_scaled, nd_q4);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_fc1_dw, e->tmp_4d_a, blk->x2, e->G_scratch);
            encode_matrix_adamw(e, cb2, &ba->fc1, blk->fc1.w, e->G_scratch, 4 * d * d, lr_trunk, wd, inv_bc1, inv_bc2, clip_g);

            // Attn local using dh_mid_tmp
            encode_gemm(cb2, &e->g_o_dx, sp->dh_mid_tmp, blk->o.w, e->tmp_d);
            encode_gemm(cb2, &e->g_o_dw, sp->dh_mid_tmp, blk->ctx, e->G_scratch);
            encode_matrix_adamw(e, cb2, &ba->o, blk->o.w, e->G_scratch, d * d, lr_trunk, wd, inv_bc1, inv_bc2, clip_g);

            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->qkv_a offset:0 atIndex:0];
                [enc setBuffer:e->q_h offset:0 atIndex:1];
                [enc setBuffer:e->k_h offset:0 atIndex:2];
                [enc setBuffer:e->v_h offset:0 atIndex:3];
                [enc setBytes:&T length:4 atIndex:4];
                [enc setBytes:&nh length:4 atIndex:5];
                [enc setBytes:&dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_split_qkv, nd);

                [enc setBuffer:e->tmp_d offset:0 atIndex:0];
                [enc setBuffer:e->dq_h offset:0 atIndex:1];
                [enc setBytes:&T length:4 atIndex:2];
                [enc setBytes:&nh length:4 atIndex:3];
                [enc setBytes:&dh length:4 atIndex:4];
                [enc setBytes:&nd length:4 atIndex:5];
                dispatch_1d(enc, e->p_split_heads, nd);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->b_at_dctx, blk->attn, e->dq_h, e->dv_h);
            encode_gemm(cb2, &e->b_dctx_vt, e->dq_h, e->v_h, e->scores_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:blk->attn offset:0 atIndex:0];
                [enc setBuffer:e->scores_h offset:0 atIndex:1];
                [enc setBuffer:e->ds_h offset:0 atIndex:2];
                [enc setBytes:&T length:4 atIndex:3];
                [enc setBytes:&e->inv_sqrt_dh length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_attn_softmax_bwd, soft_rows, soft_tg);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->b_ds_k, e->ds_h, e->k_h, e->dq_h);
            encode_gemm(cb2, &e->b_dst_q, e->ds_h, e->q_h, e->dk_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setBuffer:e->dq_h offset:0 atIndex:0];
                [enc setBuffer:e->dk_h offset:0 atIndex:1];
                [enc setBuffer:e->dv_h offset:0 atIndex:2];
                [enc setBuffer:e->tmp_3d offset:0 atIndex:3];
                [enc setBytes:&T length:4 atIndex:4];
                [enc setBytes:&nh length:4 atIndex:5];
                [enc setBytes:&dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_merge_dqkv, nd);
                [enc endEncoding];
            }
            encode_gemm(cb2, &e->g_qkv_dw, e->tmp_3d, blk->x1, e->G_scratch);
            encode_matrix_adamw(e, cb2, &ba->qkv, blk->qkv.w, e->G_scratch, 3 * d * d, lr_trunk, wd, inv_bc1, inv_bc2, clip_g);
        }
        [cb2 commit];
        [cb2 waitUntilCompleted];
    }
}

void ies_metal_train_step_spatial(void* handle, const void* x_ptr, const int32_t* y_ptr,
                                  uint32_t step_idx, float lr_trunk, float lr_head, float wd,
                                  float* out_loss) {
    train_step_spatial_impl(handle, x_ptr, y_ptr, NULL, step_idx, lr_trunk, lr_head, wd, out_loss);
}

void ies_metal_train_step_spatial_soft(void* handle, const void* x_ptr, const float* y_soft_ptr,
                                       uint32_t step_idx, float lr_trunk, float lr_head, float wd,
                                       float* out_loss) {
    train_step_spatial_impl(handle, x_ptr, NULL, y_soft_ptr, step_idx, lr_trunk, lr_head, wd, out_loss);
}

// Forward eval for Deep Supervision (boost_mode=0 -> top head logits; boost_mode=1 -> cumulative boosted logits)
void ies_metal_forward_eval_ds(void* handle, const void* x_ptr, float* logits_out_f32) {
    @autoreleasepool {
        MetalEngine* e = (MetalEngine*)handle;
        SpatialLocalState* sp = (SpatialLocalState*)e->spatial_ptr;
        if (!sp || !sp->boost_mode) {
            ies_metal_forward_eval(handle, x_ptr, logits_out_f32);
            return;
        }
        uint32_t B = e->B, T = e->T, d = e->d, L = e->L, C = e->C, P = e->patch_dim;
        uint32_t Nt = e->N_tok, nh = e->nh, dh = e->dh;
        uint32_t nd = Nt * d, nd_q4 = (nd + 3) / 4;
        uint32_t n4d = Nt * 4 * d, n4d_q4 = (n4d + 3) / 4;
        uint32_t soft_rows = B * nh * T;
        uint32_t soft_tg = 64;
        uint32_t is_causal = 0;

        memcpy(e->x_in_buf.contents, x_ptr, (size_t)Nt * P * 2);
        MPSCommandBuffer* cb1 = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        encode_gemm(cb1, &e->g_in_vis, e->x_in_buf, e->in_proj.w, e->h_a);
        {
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
            [enc setBuffer:e->h_a offset:0 atIndex:0];
            [enc setBuffer:e->pos offset:0 atIndex:1];
            [enc setBytes:&T length:4 atIndex:2];
            [enc setBytes:&d length:4 atIndex:3];
            [enc setBytes:&nd length:4 atIndex:4];
            dispatch_1d(enc, e->p_add_pos, nd);
            [enc endEncoding];
        }
        encode_aux_head_forward(e, sp, cb1, e->h_a, L - 1);

        id<MTLBuffer> h_cur = e->h_a;
        id<MTLBuffer> h_nxt = e->h_b;
        for (uint32_t s = 0; s < L; ++s) {
            BlockState* blk = &e->blocks[s];
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:h_cur offset:0 atIndex:0];
                [enc setBuffer:blk->ln1_w offset:0 atIndex:1];
                [enc setBuffer:blk->ln1_b offset:0 atIndex:2];
                [enc setBuffer:e->tmp_d offset:0 atIndex:3];
                [enc setBytes:&d length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_layernorm, Nt, 256);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_qkv_fwd, e->tmp_d, blk->qkv.w, e->tmp_3d);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:e->tmp_3d offset:0 atIndex:0];
                [enc setBuffer:e->q_h offset:0 atIndex:1];
                [enc setBuffer:e->k_h offset:0 atIndex:2];
                [enc setBuffer:e->v_h offset:0 atIndex:3];
                [enc setBytes:&T length:4 atIndex:4];
                [enc setBytes:&nh length:4 atIndex:5];
                [enc setBytes:&dh length:4 atIndex:6];
                [enc setBytes:&nd length:4 atIndex:7];
                dispatch_1d(enc, e->p_split_qkv, nd);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->b_qk_t, e->q_h, e->k_h, e->scores_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:e->scores_h offset:0 atIndex:0];
                [enc setBuffer:e->ds_h offset:0 atIndex:1];
                [enc setBytes:&T length:4 atIndex:2];
                [enc setBytes:&e->inv_sqrt_dh length:4 atIndex:3];
                [enc setBytes:&is_causal length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_attn_softmax, soft_rows, soft_tg);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->b_av, e->ds_h, e->v_h, e->dq_h);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:e->dq_h offset:0 atIndex:0];
                [enc setBuffer:e->v_h offset:0 atIndex:1];
                [enc setBytes:&T length:4 atIndex:2];
                [enc setBytes:&nh length:4 atIndex:3];
                [enc setBytes:&dh length:4 atIndex:4];
                [enc setBytes:&nd length:4 atIndex:5];
                dispatch_1d(enc, e->p_merge_heads, nd);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_o_fwd, e->v_h, blk->o.w, e->tmp_d);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:h_cur offset:0 atIndex:0];
                [enc setBuffer:e->tmp_d offset:0 atIndex:1];
                [enc setBuffer:h_nxt offset:0 atIndex:2];
                [enc setBytes:&e->res_scale length:4 atIndex:3];
                [enc setBytes:&nd length:4 atIndex:4];
                dispatch_1d(enc, e->p_res_add, nd_q4);

                [enc setBuffer:h_nxt offset:0 atIndex:0];
                [enc setBuffer:blk->ln2_w offset:0 atIndex:1];
                [enc setBuffer:blk->ln2_b offset:0 atIndex:2];
                [enc setBuffer:e->tmp_d offset:0 atIndex:3];
                [enc setBytes:&d length:4 atIndex:4];
                dispatch_groups_1d(enc, e->p_layernorm, Nt, 256);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_fc1_fwd, e->tmp_d, blk->fc1.w, e->tmp_4d_a);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:e->tmp_4d_a offset:0 atIndex:0];
                [enc setBuffer:e->tmp_4d_b offset:0 atIndex:1];
                [enc setBytes:&n4d length:4 atIndex:2];
                dispatch_1d(enc, e->p_gelu_fwd, n4d_q4);
                [enc endEncoding];
            }
            encode_gemm(cb1, &e->g_fc2_fwd, e->tmp_4d_b, blk->fc2.w, e->tmp_d);
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                [enc setBuffer:h_nxt offset:0 atIndex:0];
                [enc setBuffer:e->tmp_d offset:0 atIndex:1];
                [enc setBuffer:h_cur offset:0 atIndex:2];
                [enc setBytes:&e->res_scale length:4 atIndex:3];
                [enc setBytes:&nd length:4 atIndex:4];
                dispatch_1d(enc, e->p_res_add, nd_q4);
                [enc endEncoding];
            }
            if (s < L - 1) {
                encode_aux_head_forward(e, sp, cb1, h_cur, s);
            } else {
                uint32_t bd = B * d;
                {
                    id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                    [enc setBuffer:h_cur offset:0 atIndex:0];
                    [enc setBuffer:e->ln_f_w offset:0 atIndex:1];
                    [enc setBuffer:e->ln_f_b offset:0 atIndex:2];
                    [enc setBuffer:e->tmp_d offset:0 atIndex:3];
                    [enc setBytes:&d length:4 atIndex:4];
                    dispatch_groups_1d(enc, e->p_layernorm, Nt, 256);

                    [enc setBuffer:e->tmp_d offset:0 atIndex:0];
                    [enc setBuffer:e->hf_pool offset:0 atIndex:1];
                    [enc setBytes:&T length:4 atIndex:2];
                    [enc setBytes:&d length:4 atIndex:3];
                    [enc setBytes:&bd length:4 atIndex:4];
                    dispatch_1d(enc, e->p_mean_pool, bd);
                    [enc endEncoding];
                }
                encode_gemm(cb1, &e->g_head_fwd, e->hf_pool, e->head_w, e->logits_bf16);
            }
        }
        [cb1 commit];
        [cb1 waitUntilCompleted];

        memset(logits_out_f32, 0, (size_t)B * C * sizeof(float));
        for (uint32_t slot = 0; slot < L; ++slot) {
            SpatialAuxSlot* sl = &sp->slots[slot];
            const uint16_t* lbf = (const uint16_t*)sl->logits.contents;
            for (uint32_t i = 0; i < B; ++i) {
                for (uint32_t c = 0; c < C; ++c) {
                    logits_out_f32[(size_t)i * C + c] += bf16_to_f32(lbf[(size_t)i * C + c]) + sl->b_f32[c];
                }
            }
        }
        const uint16_t* tbf = (const uint16_t*)e->logits_bf16.contents;
        for (uint32_t i = 0; i < B; ++i) {
            for (uint32_t c = 0; c < C; ++c) {
                logits_out_f32[(size_t)i * C + c] += bf16_to_f32(tbf[(size_t)i * C + c]) + e->head_b_f32[c];
            }
        }
    }
}
