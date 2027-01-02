#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// Zero-dependency Apple Silicon Metal bridge using MTLResourceStorageModeShared (Unified Memory).

typedef struct OktinMetalDeviceCaps {
    uint64_t recommended_working_set_bytes;
    uint64_t max_buffer_length;
    uint32_t simd_width;
    uint32_t has_unified_memory;
    uint32_t supports_buffer_barrier;
    uint32_t used_metallib;
} OktinMetalDeviceCaps;

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_library = nil;
static uint32_t g_used_metallib = 0;

static id<MTLComputePipelineState> g_embed_lookup = nil;
static id<MTLComputePipelineState> g_q4_gemv = nil;
static id<MTLComputePipelineState> g_q4_gemm_prefill = nil;
static id<MTLComputePipelineState> g_rmsnorm = nil;
static id<MTLComputePipelineState> g_residual_add_rmsnorm = nil;
static id<MTLComputePipelineState> g_rope_apply = nil;
static id<MTLComputePipelineState> g_kv_append = nil;
static id<MTLComputePipelineState> g_fa_vec_decode = nil;
static id<MTLComputePipelineState> g_swiglu = nil;
static id<MTLComputePipelineState> g_add_inplace = nil;
static id<MTLComputePipelineState> g_argmax_stage1 = nil;
static id<MTLComputePipelineState> g_argmax_stage2 = nil;

static id<MTLComputePipelineState> make_pipeline(NSString* name, NSError** err) {
    id<MTLFunction> fn = [g_library newFunctionWithName:name];
    if (fn == nil) return nil;
    return [g_device newComputePipelineStateWithFunction:fn error:err];
}

static int device_supports_buffer_barrier(id<MTLDevice> dev) {
    if (dev == nil) return 0;
#if defined(MTLGPUFamilyApple7)
    return [dev supportsFamily:MTLGPUFamilyApple7] ? 1 : 0;
#else
    return 0;
#endif
}

static int ensure_metal_ready_with_metallib(const char* metallib_path, const char* msl_source) {
    static dispatch_once_t once_dev;
    dispatch_once(&once_dev, ^{
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device != nil) {
            g_queue = [g_device newCommandQueue];
        }
    });
    @autoreleasepool {
        if (g_device == nil) return -1;
        if (g_queue == nil) return -2;
        if (g_library == nil) {
            NSError* err = nil;
            if (metallib_path != NULL && metallib_path[0] != '\0') {
                NSString* path = [NSString stringWithUTF8String:metallib_path];
                NSURL* url = [NSURL fileURLWithPath:path];
                g_library = [g_device newLibraryWithURL:url error:&err];
                if (g_library != nil) {
                    g_used_metallib = 1;
                }
            }
            // Runtime compilation fallback when precompiled .metallib is absent or failed.
            if (g_library == nil && msl_source != NULL) {
                err = nil;
                NSString* src = [NSString stringWithUTF8String:msl_source];
                g_library = [g_device newLibraryWithSource:src options:nil error:&err];
                g_used_metallib = 0;
            }
            if (g_library == nil) return -3;

            g_embed_lookup = make_pipeline(@"embed_lookup_f32", &err);
            g_q4_gemv = make_pipeline(@"q4_g64_gemv", &err);
            g_q4_gemm_prefill = make_pipeline(@"gemm_prefill_q4", &err);
            g_rmsnorm = make_pipeline(@"rmsnorm_f32", &err);
            g_residual_add_rmsnorm = make_pipeline(@"residual_add_rmsnorm_f32", &err);
            g_rope_apply = make_pipeline(@"rope_apply_f32", &err);
            g_kv_append = make_pipeline(@"kv_append_f32", &err);
            g_fa_vec_decode = make_pipeline(@"fa_vec_decode_f32", &err);
            g_swiglu = make_pipeline(@"swiglu_silu_mul_f32", &err);
            g_add_inplace = make_pipeline(@"add_inplace_f32", &err);
            g_argmax_stage1 = make_pipeline(@"argmax_stage1_f32", &err);
            g_argmax_stage2 = make_pipeline(@"argmax_stage2_f32", &err);

            if (g_q4_gemv == nil || g_rmsnorm == nil) return -4;
        }
        return 0;
    }
}

int oktin_metal_init(const char* msl_source) {
    return ensure_metal_ready_with_metallib(NULL, msl_source);
}

int oktin_metal_init_with_metallib(const char* metallib_path, const char* msl_source) {
    return ensure_metal_ready_with_metallib(metallib_path, msl_source);
}

int oktin_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

uint64_t oktin_metal_recommended_working_set_bytes(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        return (uint64_t)[dev recommendedMaxWorkingSetSize];
    }
}

int oktin_metal_has_unified_memory(void) {
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        return [dev hasUnifiedMemory] ? 1 : 0;
    }
}

int oktin_metal_get_device_caps(OktinMetalDeviceCaps* out_caps) {
    if (out_caps == NULL) return -1;
    memset(out_caps, 0, sizeof(*out_caps));
    @autoreleasepool {
        id<MTLDevice> dev = g_device != nil ? g_device : MTLCreateSystemDefaultDevice();
        if (dev == nil) return -2;
        out_caps->recommended_working_set_bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
        out_caps->max_buffer_length = (uint64_t)[dev maxBufferLength];
        out_caps->has_unified_memory = [dev hasUnifiedMemory] ? 1u : 0u;
        out_caps->supports_buffer_barrier = (uint32_t)device_supports_buffer_barrier(dev);
        out_caps->simd_width = g_q4_gemv != nil ? (uint32_t)[g_q4_gemv threadExecutionWidth] : 32u;
        out_caps->used_metallib = g_used_metallib;
        return 0;
    }
}

// Wraps a 16 KiB-aligned mmap pointer zero-copy on Unified Memory, returning an owned handle.
void* oktin_metal_wrap_nocopy(void* ptr, size_t byte_len, int* out_zero_copy) {
    if (out_zero_copy != NULL) *out_zero_copy = 0;
    @autoreleasepool {
        if (g_device == nil || ptr == NULL || byte_len == 0) return NULL;
        const size_t page = 16384;
        size_t aligned_len = (byte_len + page - 1) & ~(page - 1);
        id<MTLBuffer> buf = nil;
        if ([g_device hasUnifiedMemory] && ((uintptr_t)ptr % page) == 0) {
            buf = [g_device newBufferWithBytesNoCopy:ptr
                                              length:aligned_len
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
            if (buf != nil && out_zero_copy != NULL) *out_zero_copy = 1;
        }
        if (buf == nil) {
            MTLResourceOptions opts = [g_device hasUnifiedMemory]
                ? MTLResourceStorageModeShared
                : MTLResourceStorageModeManaged;
            buf = [g_device newBufferWithBytes:ptr length:byte_len options:opts];
        }
        if (buf == nil) return NULL;
        return (__bridge_retained void*)buf;
    }
}

static inline void zeroize_metal_buf(id<MTLBuffer> buf) {
    if (buf == nil) return;
    void* contents = [buf contents];
    if (contents != NULL) {
        volatile uint8_t* p = (volatile uint8_t*)contents;
        size_t n = [buf length];
        for (size_t i = 0; i < n; ++i) p[i] = 0;
    }
}

void oktin_metal_zeroize_buffer(void* handle, size_t byte_len) {
    if (handle == NULL || byte_len == 0) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
        void* contents = [buf contents];
        if (contents != NULL) {
            volatile uint8_t* p = (volatile uint8_t*)contents;
            size_t n = byte_len < [buf length] ? byte_len : [buf length];
            for (size_t i = 0; i < n; ++i) p[i] = 0;
        }
    }
}

void oktin_metal_buffer_release(void* handle) {
    if (handle == NULL) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle;
        (void)buf;
    }
}

static inline void maybe_buffer_barrier(id<MTLComputeCommandEncoder> enc) {
    if (device_supports_buffer_barrier(g_device)) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

int oktin_metal_argmax_2pass_f32(
    const float* logits,
    uint32_t vocab_size,
    uint32_t* out_token_id
) {
    @autoreleasepool {
        if (g_device == nil || g_argmax_stage1 == nil || g_argmax_stage2 == nil) return -1;
        if (logits == NULL || out_token_id == NULL || vocab_size == 0) return -1;
        uint32_t num_tgs = (vocab_size + 255u) / 256u;
        if (num_tgs > 256u) num_tgs = 256u;
        MTLResourceOptions opts = [g_device hasUnifiedMemory]
            ? MTLResourceStorageModeShared
            : MTLResourceStorageModeManaged;
        id<MTLBuffer> buf_l = [g_device newBufferWithBytes:logits
                                                    length:(size_t)vocab_size * sizeof(float)
                                                   options:opts];
        id<MTLBuffer> buf_pv = [g_device newBufferWithLength:(size_t)num_tgs * sizeof(float) options:opts];
        id<MTLBuffer> buf_pi = [g_device newBufferWithLength:(size_t)num_tgs * sizeof(uint32_t) options:opts];
        id<MTLBuffer> buf_out = [g_device newBufferWithLength:sizeof(uint32_t) options:opts];
        if (!buf_l || !buf_pv || !buf_pi || !buf_out) return -2;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_argmax_stage1];
        [enc setBuffer:buf_l offset:0 atIndex:0];
        [enc setBuffer:buf_pv offset:0 atIndex:1];
        [enc setBuffer:buf_pi offset:0 atIndex:2];
        [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_buffer_barrier(enc);
        [enc setComputePipelineState:g_argmax_stage2];
        [enc setBuffer:buf_pv offset:0 atIndex:0];
        [enc setBuffer:buf_pi offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&num_tgs length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_out];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -3;
        memcpy(out_token_id, [buf_out contents], sizeof(uint32_t));
        return 0;
    }
}

int oktin_metal_q4_g64_gemm_prefill(
    const uint8_t* weight_q4,
    const float* scales,
    const float* x_batch,
    float* out_batch,
    uint32_t batch_m,
    uint32_t out_dim,
    uint32_t in_dim
) {
    @autoreleasepool {
        if (g_device == nil || g_q4_gemm_prefill == nil) return -1;
        if (batch_m == 0 || out_dim == 0 || in_dim == 0) return -1;
        size_t w_bytes = (size_t)out_dim * (in_dim >> 1);
        size_t s_bytes = (size_t)out_dim * (in_dim >> 6) * sizeof(float);
        if (s_bytes == 0) return -1;
        size_t x_bytes = (size_t)batch_m * in_dim * sizeof(float);
        size_t y_bytes = (size_t)batch_m * out_dim * sizeof(float);
        MTLResourceOptions opts = [g_device hasUnifiedMemory]
            ? MTLResourceStorageModeShared
            : MTLResourceStorageModeManaged;
        id<MTLBuffer> buf_w = [g_device newBufferWithBytes:weight_q4 length:w_bytes options:opts];
        id<MTLBuffer> buf_s = [g_device newBufferWithBytes:scales length:s_bytes options:opts];
        id<MTLBuffer> buf_x = [g_device newBufferWithBytes:x_batch length:x_bytes options:opts];
        id<MTLBuffer> buf_y = [g_device newBufferWithLength:y_bytes options:opts];
        if (!buf_w || !buf_s || !buf_x || !buf_y) return -2;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_q4_gemm_prefill];
        [enc setBuffer:buf_w offset:0 atIndex:0];
        [enc setBuffer:buf_s offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_y offset:0 atIndex:3];
        [enc setBytes:&batch_m length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&out_dim length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&in_dim length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, batch_m, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_y];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -3;
        memcpy(out_batch, [buf_y contents], y_bytes);
        return 0;
    }
}

typedef struct OktinMetalLayerBuffers {
    const void* attn_norm;
    const void* q_w; const void* q_s;
    const void* k_w; const void* k_s;
    const void* v_w; const void* v_s;
    const void* o_w; const void* o_s;
    const void* ffn_norm;
    const void* gate_w; const void* gate_s;
    const void* up_w; const void* up_s;
    const void* down_w; const void* down_s;
    void* k_cache;
    void* v_cache;
} OktinMetalLayerBuffers;

// Encodes an entire resident decode pass across all layers into ONE MTLCommandBuffer.
int oktin_metal_dispatch_decode_token(
    const void* embed_table_buf,
    const void* final_norm_buf,
    const void* lm_head_w_buf,
    const void* lm_head_s_buf,
    const OktinMetalLayerBuffers* layers,
    uint32_t num_layers,
    uint32_t token_id,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t ffn_dim,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    float rms_eps,
    float rope_theta,
    uint32_t* out_token_id
) {
    @autoreleasepool {
        if (g_device == nil || g_queue == nil || out_token_id == NULL) return -1;
        if (!g_embed_lookup || !g_rmsnorm || !g_residual_add_rmsnorm || !g_q4_gemv ||
            !g_rope_apply || !g_kv_append || !g_fa_vec_decode || !g_swiglu ||
            !g_add_inplace || !g_argmax_stage1 || !g_argmax_stage2) {
            return -2;
        }
        uint32_t q_dim = num_heads * head_dim;
        uint32_t kv_dim = num_kv_heads * head_dim;
        uint32_t seq_len = pos + 1u;
        float attn_scale = 1.0f / sqrtf((float)head_dim);
        uint32_t num_tgs = (vocab_size + 255u) / 256u;
        if (num_tgs > 256u) num_tgs = 256u;
        MTLResourceOptions opts = [g_device hasUnifiedMemory]
            ? MTLResourceStorageModeShared
            : MTLResourceStorageModeManaged;

        id<MTLBuffer> buf_h = [g_device newBufferWithLength:(size_t)hidden_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_norm = [g_device newBufferWithLength:(size_t)hidden_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_q = [g_device newBufferWithLength:(size_t)q_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_k = [g_device newBufferWithLength:(size_t)kv_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_v = [g_device newBufferWithLength:(size_t)kv_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_attn = [g_device newBufferWithLength:(size_t)q_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_o = [g_device newBufferWithLength:(size_t)hidden_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_gate = [g_device newBufferWithLength:(size_t)ffn_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_up = [g_device newBufferWithLength:(size_t)ffn_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_swi = [g_device newBufferWithLength:(size_t)ffn_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_down = [g_device newBufferWithLength:(size_t)hidden_dim * sizeof(float) options:opts];
        id<MTLBuffer> buf_logits = [g_device newBufferWithLength:(size_t)vocab_size * sizeof(float) options:opts];
        id<MTLBuffer> buf_pv = [g_device newBufferWithLength:(size_t)num_tgs * sizeof(float) options:opts];
        id<MTLBuffer> buf_pi = [g_device newBufferWithLength:(size_t)num_tgs * sizeof(uint32_t) options:opts];
        id<MTLBuffer> buf_tok = [g_device newBufferWithLength:sizeof(uint32_t) options:opts];
        if (!buf_h || !buf_norm || !buf_q || !buf_k || !buf_v || !buf_attn || !buf_o ||
            !buf_gate || !buf_up || !buf_swi || !buf_down || !buf_logits ||
            !buf_pv || !buf_pi || !buf_tok) {
            return -3;
        }

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // 1. Embedding lookup
        [enc setComputePipelineState:g_embed_lookup];
        [enc setBuffer:(__bridge id<MTLBuffer>)embed_table_buf offset:0 atIndex:0];
        [enc setBuffer:buf_h offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(hidden_dim, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(hidden_dim < 128 ? hidden_dim : 128, 1, 1)];

        for (uint32_t li = 0; li < num_layers; ++li) {
            const OktinMetalLayerBuffers* L = &layers[li];
            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_rmsnorm];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->attn_norm offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&rms_eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_q4_gemv];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->q_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->q_s offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBuffer:buf_q offset:0 atIndex:3];
            [enc setBytes:&q_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(q_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setBuffer:(__bridge id<MTLBuffer>)L->k_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->k_s offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBuffer:buf_k offset:0 atIndex:3];
            [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setBuffer:(__bridge id<MTLBuffer>)L->v_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->v_s offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBuffer:buf_v offset:0 atIndex:3];
            [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_rope_apply];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:1];
            [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:2];
            [enc setBytes:&pos length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&rope_theta length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(head_dim >> 1u, 1, 1)];

            [enc setBuffer:buf_k offset:0 atIndex:0];
            [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:1];
            [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:2];
            [enc setBytes:&pos length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&rope_theta length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(head_dim >> 1u, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_kv_append];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->k_cache offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->v_cache offset:0 atIndex:1];
            [enc setBuffer:buf_k offset:0 atIndex:2];
            [enc setBuffer:buf_v offset:0 atIndex:3];
            [enc setBytes:&pos length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(kv_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kv_dim < 128 ? kv_dim : 128, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_fa_vec_decode];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->k_cache offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->v_cache offset:0 atIndex:2];
            [enc setBuffer:buf_attn offset:0 atIndex:3];
            [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&seq_len length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&attn_scale length:sizeof(float) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_q4_gemv];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->o_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->o_s offset:0 atIndex:1];
            [enc setBuffer:buf_attn offset:0 atIndex:2];
            [enc setBuffer:buf_o offset:0 atIndex:3];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&q_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(hidden_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_residual_add_rmsnorm];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:buf_o offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->ffn_norm offset:0 atIndex:2];
            [enc setBuffer:buf_norm offset:0 atIndex:3];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&rms_eps length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_q4_gemv];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->gate_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->gate_s offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBuffer:buf_gate offset:0 atIndex:3];
            [enc setBytes:&ffn_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ffn_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setBuffer:(__bridge id<MTLBuffer>)L->up_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->up_s offset:0 atIndex:1];
            [enc setBuffer:buf_norm offset:0 atIndex:2];
            [enc setBuffer:buf_up offset:0 atIndex:3];
            [enc setBytes:&ffn_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ffn_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_swiglu];
            [enc setBuffer:buf_gate offset:0 atIndex:0];
            [enc setBuffer:buf_up offset:0 atIndex:1];
            [enc setBuffer:buf_swi offset:0 atIndex:2];
            [enc setBytes:&ffn_dim length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(ffn_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(ffn_dim < 128 ? ffn_dim : 128, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_q4_gemv];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->down_w offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->down_s offset:0 atIndex:1];
            [enc setBuffer:buf_swi offset:0 atIndex:2];
            [enc setBuffer:buf_down offset:0 atIndex:3];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&ffn_dim length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(hidden_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            maybe_buffer_barrier(enc);
            [enc setComputePipelineState:g_add_inplace];
            [enc setBuffer:buf_h offset:0 atIndex:0];
            [enc setBuffer:buf_down offset:0 atIndex:1];
            [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(hidden_dim < 128 ? hidden_dim : 128, 1, 1)];
        }

        maybe_buffer_barrier(enc);
        [enc setComputePipelineState:g_rmsnorm];
        [enc setBuffer:buf_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)final_norm_buf offset:0 atIndex:1];
        [enc setBuffer:buf_norm offset:0 atIndex:2];
        [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&rms_eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        maybe_buffer_barrier(enc);
        [enc setComputePipelineState:g_q4_gemv];
        [enc setBuffer:(__bridge id<MTLBuffer>)lm_head_w_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)lm_head_s_buf offset:0 atIndex:1];
        [enc setBuffer:buf_norm offset:0 atIndex:2];
        [enc setBuffer:buf_logits offset:0 atIndex:3];
        [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(vocab_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        maybe_buffer_barrier(enc);
        [enc setComputePipelineState:g_argmax_stage1];
        [enc setBuffer:buf_logits offset:0 atIndex:0];
        [enc setBuffer:buf_pv offset:0 atIndex:1];
        [enc setBuffer:buf_pi offset:0 atIndex:2];
        [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        maybe_buffer_barrier(enc);
        [enc setComputePipelineState:g_argmax_stage2];
        [enc setBuffer:buf_pv offset:0 atIndex:0];
        [enc setBuffer:buf_pi offset:0 atIndex:1];
        [enc setBuffer:buf_tok offset:0 atIndex:2];
        [enc setBytes:&num_tgs length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_tok];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -4;
        memcpy(out_token_id, [buf_tok contents], sizeof(uint32_t));
        // ZDR: volatile-zeroize transient activation scratch buffers before releasing to ARC.
        zeroize_metal_buf(buf_h);
        zeroize_metal_buf(buf_norm);
        zeroize_metal_buf(buf_q);
        zeroize_metal_buf(buf_k);
        zeroize_metal_buf(buf_v);
        zeroize_metal_buf(buf_attn);
        zeroize_metal_buf(buf_o);
        zeroize_metal_buf(buf_gate);
        zeroize_metal_buf(buf_up);
        zeroize_metal_buf(buf_swi);
        zeroize_metal_buf(buf_down);
        zeroize_metal_buf(buf_logits);
        zeroize_metal_buf(buf_pv);
        zeroize_metal_buf(buf_pi);
        zeroize_metal_buf(buf_tok);
        return 0;
    }
}

static MTLResourceOptions oktin_metal_preferred_options(void) {
    if (g_device != nil && [g_device hasUnifiedMemory]) {
        return MTLResourceStorageModeShared;
    }
    return MTLResourceStorageModeManaged;
}

int oktin_metal_q4_g64_gemv(
    const uint8_t* weight_q4,
    const float* scales,
    const float* x,
    float* out_y,
    uint32_t out_dim,
    uint32_t in_dim
) {
    @autoreleasepool {
        if (g_device == nil || g_q4_gemv == nil || out_dim == 0 || in_dim == 0) return -1;
        size_t w_bytes = (size_t)out_dim * (in_dim >> 1);
        size_t s_bytes = (size_t)out_dim * (in_dim >> 6) * sizeof(float);
        if (s_bytes == 0) return -1;
        size_t x_bytes = (size_t)in_dim * sizeof(float);
        size_t y_bytes = (size_t)out_dim * sizeof(float);

        MTLResourceOptions opts = oktin_metal_preferred_options();
        id<MTLBuffer> buf_w = [g_device newBufferWithBytes:weight_q4 length:w_bytes options:opts];
        id<MTLBuffer> buf_s = [g_device newBufferWithBytes:scales length:s_bytes options:opts];
        id<MTLBuffer> buf_x = [g_device newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> buf_y = [g_device newBufferWithLength:y_bytes options:opts];
        if (!buf_w || !buf_s || !buf_x || !buf_y) return -2;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_q4_gemv];
        [enc setBuffer:buf_w offset:0 atIndex:0];
        [enc setBuffer:buf_s offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_y offset:0 atIndex:3];
        [enc setBytes:&out_dim length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&in_dim length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(out_dim, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_y];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -3;
        memcpy(out_y, [buf_y contents], y_bytes);
        return 0;
    }
}

int oktin_metal_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out_y,
    uint32_t hidden,
    float eps
) {
    @autoreleasepool {
        if (g_device == nil || g_rmsnorm == nil || hidden == 0) return -1;
        size_t bytes = (size_t)hidden * sizeof(float);
        MTLResourceOptions opts = oktin_metal_preferred_options();
        id<MTLBuffer> buf_x = [g_device newBufferWithBytes:x length:bytes options:opts];
        id<MTLBuffer> buf_w = [g_device newBufferWithBytes:w length:bytes options:opts];
        id<MTLBuffer> buf_y = [g_device newBufferWithLength:bytes options:opts];
        if (!buf_x || !buf_w || !buf_y) return -2;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:g_rmsnorm];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_w offset:0 atIndex:1];
        [enc setBuffer:buf_y offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        if (opts == MTLResourceStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit synchronizeResource:buf_y];
            [blit endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) return -3;
        memcpy(out_y, [buf_y contents], bytes);
        return 0;
    }
}
