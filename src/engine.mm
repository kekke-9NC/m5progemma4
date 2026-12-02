#include "engine.hpp"
#include "json_mini.hpp"
#include "safetensors.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace m5gemma {

namespace {

class InvalidPrefillResult : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct EmbedParams {
    uint32_t T;
    uint32_t K;
    float embed_scale;
    uint32_t _pad;
};

struct NormParams {
    uint32_t T;
    uint32_t D;
    float eps;
    uint32_t _pad;
};

struct MatParams {
    uint32_t N;
    uint32_t K;
    uint32_t T;
    uint32_t n_groups;
};

struct QKRopeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rotated_half;
    uint32_t cache_cap;
    uint32_t is_sliding;
    float rope_theta;
    float eps;
};

struct AttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t cache_cap;
    uint32_t sliding_window;
    uint32_t is_sliding;
};

struct LMHeadParams {
    uint32_t N;
    uint32_t K;
    uint32_t n_groups;
    float softcap;
    uint32_t write_logits;
    uint32_t T;
    uint32_t n_blocks;
    uint32_t _pad;
};

struct ArgmaxParams {
    uint32_t count;
    uint32_t dst_offset;
    uint32_t T;
    uint32_t _pad;
};

struct MtpConcatParams {
    uint32_t step_idx;
    uint32_t K;
    float embed_scale;
    uint32_t src_hidden_idx;
};

struct MediaNormParams {
    uint32_t T;
    uint32_t D;
    float eps;
    uint32_t _pad;
};

struct MediaDenseParams {
    uint32_t T;
    uint32_t N;
    uint32_t K;
    uint32_t _pad;
};

struct MediaPosParams {
    uint32_t T;
    uint32_t D;
    uint32_t grid_width;
    uint32_t _pad;
    float eps;
};

struct MediaOverrideParams {
    uint32_t T;
    uint32_t D;
    float eps;
    uint32_t _pad;
};

struct QLinearRef {
    uint64_t w_addr = 0;
    uint64_t s_addr = 0;
    uint64_t b_addr = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t bits = 6;
};

struct LayerRefs {
    bool is_full = false;
    uint32_t head_dim = 256;
    uint32_t n_kv_heads = 8;
    uint64_t input_norm_addr = 0;
    uint64_t post_attn_norm_addr = 0;
    uint64_t pre_ffn_norm_addr = 0;
    uint64_t post_ffn_norm_addr = 0;
    uint64_t q_norm_addr = 0;
    uint64_t k_norm_addr = 0;
    uint64_t layer_scalar_addr = 0;

    QLinearRef q_proj;
    QLinearRef k_proj;
    QLinearRef v_proj;
    QLinearRef o_proj;
    QLinearRef gate_proj;
    QLinearRef up_proj;
    QLinearRef down_proj;

    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
    uint32_t cache_cap = 0;
};

struct MtpLayerRefs {
    bool is_full = false;
    uint32_t head_dim = 256;
    uint32_t n_kv_heads = 8;
    uint64_t input_norm_addr = 0;
    uint64_t post_attn_norm_addr = 0;
    uint64_t pre_ffn_norm_addr = 0;
    uint64_t post_ffn_norm_addr = 0;
    uint64_t q_norm_addr = 0;
    uint64_t layer_scalar_addr = 0;

    QLinearRef q_proj;
    QLinearRef o_proj;
    QLinearRef gate_proj;
    QLinearRef up_proj;
    QLinearRef down_proj;
};

QLinearRef bind_qlinear(const SafetensorsStore& store, const std::string& prefix) {
    const auto& wt = store.get(prefix + ".weight");
    const auto& st = store.get(prefix + ".scales");
    const auto& bt = store.get(prefix + ".biases");
    QLinearRef ref;
    ref.w_addr = wt.gpu_address;
    ref.s_addr = st.gpu_address;
    ref.b_addr = bt.gpu_address;
    ref.N = static_cast<uint32_t>(wt.shape[0]);
    uint32_t n_groups = static_cast<uint32_t>(st.shape[1]);
    ref.K = n_groups * 64u;
    uint32_t packed_cols = static_cast<uint32_t>(wt.shape[1]);
    ref.bits = (packed_cols * 32u) / ref.K;
    if (ref.bits != 4 && ref.bits != 6 && ref.bits != 8) {
        throw std::runtime_error("Unsupported bit-width for " + prefix);
    }
    return ref;
}

}  // namespace

struct M5Gemma4Engine::Impl {
    Gemma4Config cfg;
    SafetensorsStore store;

    // Pure Metal 4 core objects
    id<MTLDevice> device = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTL4CommandQueue> queue = nil;
    id<MTL4CommandAllocator> allocator = nil;
    id<MTL4CommandBuffer> cmd_buf = nil;
    id<MTL4ArgumentTable> arg_table = nil;
    id<MTLResidencySet> residency_set = nil;
    id<MTLSharedEvent> sync_event = nil;
    uint64_t sync_value = 0;
    id<MTL4CounterHeap> profile_heap = nil;
    NSUInteger profile_timestamp_index = 0;
    struct ProfileRange { int category; NSUInteger begin; NSUInteger end; };
    std::vector<ProfileRange> profile_ranges;
    template <bool Profile>
    NSUInteger profile_mark(id<MTL4ComputeCommandEncoder> enc) {
        if constexpr (Profile) {
            NSUInteger index = profile_timestamp_index++;
            [enc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:profile_heap atIndex:index];
            return index;
        }
        return 0;
    }
    template <bool Profile>
    void profile_range(int category, NSUInteger begin, NSUInteger end) {
        if constexpr (Profile) profile_ranges.push_back({category, begin, end});
    }

    // Metal 4.1 + NAX Compute Pipelines
    id<MTLComputePipelineState> pso_embed_norm0_q6 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_fused_post_attn_pre_ffn = nil;
    id<MTLComputePipelineState> pso_fused_post_ffn_next_norm = nil;
    id<MTLComputePipelineState> pso_qmv_q4 = nil;
    id<MTLComputePipelineState> pso_qmv_q6 = nil;
    id<MTLComputePipelineState> pso_qmv_q8 = nil;
    id<MTLComputePipelineState> pso_qmv_geglu_q4 = nil;
    id<MTLComputePipelineState> pso_qmv_geglu_q6 = nil;
    id<MTLComputePipelineState> pso_qmv_geglu_q8 = nil;
    id<MTLComputePipelineState> pso_qmv_batch_q6 = nil;
    id<MTLComputePipelineState> pso_qmv_batch_q8 = nil;
    id<MTLComputePipelineState> pso_qmv_batch16_q6 = nil;
    id<MTLComputePipelineState> pso_qmv_batch16_q8 = nil;
    id<MTLComputePipelineState> pso_sgmm_geglu_q6 = nil;
    id<MTLComputePipelineState> pso_sgmm_geglu_q8 = nil;
    id<MTLComputePipelineState> pso_sgmm_geglu16_q6 = nil;
    id<MTLComputePipelineState> pso_sgmm_geglu16_q8 = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q6 = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q8 = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q6_yx = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q8_yx = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q6_d64 = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q6_d128 = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q8_d64 = nil;
    id<MTLComputePipelineState> pso_qmm_nax_q8_d128 = nil;
    id<MTLComputePipelineState> pso_geglu_elem = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv = nil;
    id<MTLComputePipelineState> pso_mtp_q_norm_rope = nil;
    id<MTLComputePipelineState> pso_attention = nil;
    id<MTLComputePipelineState> pso_flash_attn_d256 = nil;
    id<MTLComputePipelineState> pso_flash_attn_d512 = nil;
    id<MTLComputePipelineState> pso_flash_attn_d256_media = nil;
    id<MTLComputePipelineState> pso_flash_attn_d512_media = nil;
    id<MTLComputePipelineState> pso_flash_attn_nax_d256 = nil;
    id<MTLComputePipelineState> pso_flash_attn_nax_d512 = nil;
    id<MTLComputePipelineState> pso_flash_attn_nax_d256_media = nil;
    id<MTLComputePipelineState> pso_flash_attn_nax_d512_media = nil;
    id<MTLComputePipelineState> pso_mtp_copy_hidden = nil;
    id<MTLComputePipelineState> pso_mtp_embed_concat_q6 = nil;
    id<MTLComputePipelineState> pso_mtp_lm_head_q4 = nil;
    id<MTLComputePipelineState> pso_lm_head_q6 = nil;
    id<MTLComputePipelineState> pso_lm_head_batch_q6 = nil;
    id<MTLComputePipelineState> pso_lm_head_batch16_q6 = nil;
    id<MTLComputePipelineState> pso_argmax2 = nil;
    id<MTLComputePipelineState> pso_media_layernorm = nil;
    id<MTLComputePipelineState> pso_media_rmsnorm = nil;
    id<MTLComputePipelineState> pso_media_add_bias = nil;
    id<MTLComputePipelineState> pso_vision_add_position = nil;
    id<MTLComputePipelineState> pso_vision_dense_nax = nil;
    id<MTLComputePipelineState> pso_media_override_norm0 = nil;
    id<MTLComputePipelineState> pso_attention_media = nil;

    // Backbone weights
    QLinearRef embed_tokens;
    uint64_t final_norm_addr = 0;
    std::vector<LayerRefs> layers;

    bool media_enabled = false;
    QLinearRef vision_projection;
    QLinearRef audio_projection;
    uint64_t vision_dense_w_addr = 0;
    uint64_t vision_dense_b_addr = 0;
    uint64_t vision_patch_ln1_w_addr = 0;
    uint64_t vision_patch_ln1_b_addr = 0;
    uint64_t vision_patch_ln2_w_addr = 0;
    uint64_t vision_patch_ln2_b_addr = 0;
    uint64_t vision_pos_embedding_addr = 0;
    uint64_t vision_pos_norm_w_addr = 0;
    uint64_t vision_pos_norm_b_addr = 0;

    id<MTLBuffer> media_positions_buf = nil;
    id<MTLBuffer> media_attention_end_buf = nil;
    id<MTLBuffer> media_values_buf = nil;
    id<MTLBuffer> media_stage0_buf = nil;
    id<MTLBuffer> media_stage1_buf = nil;
    id<MTLBuffer> media_stage2_buf = nil;
    id<MTLBuffer> media_embed_buf = nil;
    id<MTLBuffer> media_grid_buf = nil;

    // Native 4-Layer MTP Drafter weights & scratch
    bool mtp_loaded = false;
    uint32_t mtp_hidden = 1024;
    uint32_t mtp_inter = 8192;
    QLinearRef mtp_pre_proj;
    QLinearRef mtp_post_proj;
    QLinearRef mtp_lm_head;
    uint64_t mtp_final_norm_addr = 0;
    std::vector<MtpLayerRefs> mtp_layers;

    id<MTLBuffer> mtp_h_buf = nil;       // [3840] float
    id<MTLBuffer> mtp_concat_buf = nil;  // [7680] float
    id<MTLBuffer> mtp_x_buf = nil;       // [1024] float
    id<MTLBuffer> mtp_norm_buf = nil;    // [1024] float
    id<MTLBuffer> mtp_o_buf = nil;       // [1024] float
    id<MTLBuffer> mtp_ffn_buf = nil;     // [8192] float

    // Backbone scratch buffers
    uint32_t max_batch_tokens = 2048;
    static constexpr uint32_t kLegacySpecBatch = 8;
    static constexpr uint32_t kMaxSpecBatch = 16;
    static constexpr uint32_t kMaxMtpDraft = 7;
    uint32_t spec_batch_limit = kLegacySpecBatch;
    id<MTLBuffer> token_in_buf = nil;     // [max_batch_tokens] int32
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> q_buf = nil;
    id<MTLBuffer> k_buf = nil;
    id<MTLBuffer> v_buf = nil;
    id<MTLBuffer> attn_out_buf = nil;
    id<MTLBuffer> o_out_buf = nil;
    id<MTLBuffer> ffn_gate_buf = nil;
    id<MTLBuffer> ffn_up_buf = nil;
    id<MTLBuffer> norm_h_buf = nil;       // [8, hidden] half (direct device simdgroup_load!)
    id<MTLBuffer> attn_h_buf = nil;       // [8, max_q_dim] half
    id<MTLBuffer> ffn_h_buf = nil;        // [8, inter] half
    id<MTLBuffer> logits_buf = nil;
    id<MTLBuffer> block_max_val = nil;    // [kMaxSpecBatch * ceil(vocab/4)]
    id<MTLBuffer> block_max_idx = nil;    // [kMaxSpecBatch * ceil(vocab/4)]
    id<MTLBuffer> out_token_buf = nil;    // [kMaxSpecBatch] int32

    // Uniform ring buffer
    id<MTLBuffer> params_buf = nil;
    uint64_t params_offset = 0;
    static constexpr uint64_t kParamsBufSize = 4 * 1024 * 1024;

    uint64_t total_kv_bytes = 0;
    uint32_t pos = 0;

    template <typename T>
    uint64_t push_params(const T& val) {
        uint64_t aligned = (params_offset + 63ull) & ~63ull;
        if (aligned + sizeof(T) > kParamsBufSize) {
            throw std::runtime_error("Metal 4 uniform params ring buffer overflow");
        }
        std::memcpy(static_cast<uint8_t*>(params_buf.contents) + aligned, &val, sizeof(T));
        params_offset = aligned + sizeof(T);
        return params_buf.gpuAddress + aligned;
    }

    id<MTLComputePipelineState> compile_pso(id<MTLLibrary> lib, const char* fn_name) {
        MTL4LibraryFunctionDescriptor* fnDesc = [[MTL4LibraryFunctionDescriptor alloc] init];
        fnDesc.library = lib;
        fnDesc.name = [NSString stringWithUTF8String:fn_name];

        MTL4ComputePipelineDescriptor* pDesc = [[MTL4ComputePipelineDescriptor alloc] init];
        pDesc.computeFunctionDescriptor = fnDesc;
        pDesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        pDesc.label = [NSString stringWithUTF8String:fn_name];

        NSError* err = nil;
        id<MTLComputePipelineState> pso =
            [compiler newComputePipelineStateWithDescriptor:pDesc
                                        compilerTaskOptions:nil
                                                      error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error(std::string("Metal 4 pipeline compile failed for ") +
                                     fn_name + ": " + msg);
        }
        return pso;
    }

    id<MTLBuffer> alloc_shared(size_t bytes, const char* label) {
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error(std::string("Metal buffer alloc failed: ") + label);
        b.label = [NSString stringWithUTF8String:label];
        return b;
    }

    void ensure_media_buffer(id<MTLBuffer> __strong& b, size_t bytes, const char* label) {
        if (b && b.length >= bytes) return;
        b = alloc_shared(bytes, label);
        if (residency_set) {
            [residency_set addAllocation:b];
            [residency_set commit];
        }
    }

    inline void barrier(id<MTL4ComputeCommandEncoder> enc) {
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
    }

    void submit_and_wait(const char* stage, bool check_feedback = false) {
        id<MTL4CommandBuffer> buffers[] = {cmd_buf};
        if (!check_feedback) {
            [queue commit:buffers count:1];
            wait_for_queue(stage);
            return;
        }

        MTL4CommitOptions* options = [[MTL4CommitOptions alloc] init];
        dispatch_semaphore_t completed = dispatch_semaphore_create(0);
        __block NSError* command_error = nil;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            command_error = feedback.error;
            dispatch_semaphore_signal(completed);
        }];
        [queue commit:buffers count:1 options:options];
        wait_for_queue(stage);
        if (dispatch_semaphore_wait(completed, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC)) != 0)
            throw std::runtime_error(std::string(stage) + " timed out waiting for Metal commit feedback");
        if (command_error) {
            throw InvalidPrefillResult(std::string(stage) + " Metal command failed: " +
                                       command_error.localizedDescription.UTF8String);
        }
    }

    void wait_for_queue(const char* stage) {
        const uint64_t value = ++sync_value;
        [queue signalEvent:sync_event value:value];
        if (![sync_event waitUntilSignaledValue:value timeoutMS:60000])
            throw std::runtime_error(std::string(stage) + " timed out waiting for the Metal command queue");
    }

    void check_prefill_result(int32_t token, size_t T) const {
        if (static_cast<uint32_t>(token) >= cfg.vocab_size)
            throw InvalidPrefillResult("Prefill did not write a valid token ID");
        // PAD can legitimately win argmax. Inspect the score and hidden state only in this rare case.
        if (token != 0) return;

        const float* last_hidden = static_cast<const float*>(norm_buf.contents) + (T - 1) * cfg.hidden_size;
        const auto hidden = std::span(last_hidden, cfg.hidden_size);
        const auto non_finite = std::count_if(hidden.begin(), hidden.end(), [](float value) {
            return !std::isfinite(value);
        });
        if (non_finite != 0)
            throw InvalidPrefillResult("Prefill produced " + std::to_string(non_finite) +
                                       " non-finite values in the final hidden state");
        if (std::all_of(hidden.begin(), hidden.end(), [](float value) { return value == 0.0f; }))
            throw InvalidPrefillResult("Prefill produced a zero final hidden state");

        const auto pad_score = *static_cast<const float*>(block_max_val.contents);
        const auto block_winner = *static_cast<const int32_t*>(block_max_idx.contents);
        constexpr float argmax_initial_score = -3.4e38f;  // argmax_stage2 only accepts scores above this.
        if (block_winner != token || !std::isfinite(pad_score) || pad_score <= argmax_initial_score)
            throw InvalidPrefillResult("Prefill argmax selected PAD without a valid winning score");
    }

    void renew_command_storage() {
        allocator = [device newCommandAllocator];
        cmd_buf = [device newCommandBuffer];
        if (!allocator || !cmd_buf) throw std::runtime_error("Failed to renew Metal command storage");
    }

    id<MTLComputePipelineState> geglu_verify_pipeline(uint32_t bits, bool wide) const {
        if (wide) return bits == 8u ? pso_sgmm_geglu16_q8 : pso_sgmm_geglu16_q6;
        return bits == 8u ? pso_sgmm_geglu_q8 : pso_sgmm_geglu_q6;
    }

    // Inactive rows in the second matrix tile are loaded but never committed.
    void clear_verify_tail(uint32_t T) {
        if (T <= kLegacySpecBatch || T == kMaxSpecBatch) return;
        auto clear = [T](id<MTLBuffer> buffer, size_t width) {
            std::memset(static_cast<uint16_t*>(buffer.contents) + size_t(T) * width, 0,
                        size_t(kMaxSpecBatch - T) * width * sizeof(uint16_t));
        };
        clear(norm_h_buf, cfg.hidden_size);
        clear(ffn_h_buf, cfg.intermediate_size);
        // Sliding and full layers have different packed row strides.
        clear(attn_h_buf, cfg.num_attention_heads * cfg.head_dim);
        clear(attn_h_buf, cfg.num_attention_heads * cfg.global_head_dim);
    }

    // Decode uses QMV or Split-K SGMM; other prefill batches use Direct-A NAX.
    void encode_linear(id<MTL4ComputeCommandEncoder> enc,
                       const QLinearRef& lin,
                       uint64_t x_addr,
                       uint64_t y_addr,
                       uint32_t T,
                       bool force_nax = false,
                       bool wide_verify = false) {
        MatParams mp {lin.N, lin.K, T, lin.K / 64u};
        [arg_table setAddress:push_params(mp) atIndex:0];
        [arg_table setAddress:x_addr atIndex:1];
        [arg_table setAddress:lin.w_addr atIndex:2];
        [arg_table setAddress:lin.s_addr atIndex:3];
        [arg_table setAddress:lin.b_addr atIndex:4];
        [arg_table setAddress:y_addr atIndex:5];
        [enc setArgumentTable:arg_table];

        if (T == 1 && !force_nax) {
            // Coalesced uint4 QMV (4/6/8-bit): 8 rows/TG (256 threads) -> 236-251 GB/s!
            if (lin.bits == 4) [enc setComputePipelineState:pso_qmv_q4];
            else if (lin.bits == 8) [enc setComputePipelineState:pso_qmv_q8];
            else [enc setComputePipelineState:pso_qmv_q6];
            uint32_t n_tg = (lin.N + 7u) / 8u;
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (T <= kLegacySpecBatch && !force_nax) {
            // Retained v7 zero-barrier Split-K SGMM (8 rows/TG).
            [enc setComputePipelineState:(lin.bits == 8 ? pso_qmv_batch_q8 : pso_qmv_batch_q6)];
            uint32_t n_tg = (lin.N + 7u) / 8u;
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (wide_verify && !force_nax) {
            // Two M tiles share the decoded weights in wide verification batches.
            [enc setComputePipelineState:(lin.bits == 8 ? pso_qmv_batch16_q8 : pso_qmv_batch16_q6)];
            uint32_t n_tg = (lin.N + 7u) / 8u;
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (!force_nax && pso_qmm_nax_q6_d128) {
            // v7 Direct-A + Double-Buffered Bt M5 Pro NAX (64x64 for T<=64, 128x64 for T>64)
            uint32_t bm = (T > 64u) ? 128u : 64u;
            id<MTLComputePipelineState> pso = (lin.bits == 8u)
                ? (bm == 128u ? pso_qmm_nax_q8_d128 : pso_qmm_nax_q8_d64)
                : (bm == 128u ? pso_qmm_nax_q6_d128 : pso_qmm_nax_q6_d64);
            [enc setComputePipelineState:pso];
            uint32_t n_tg_n = (lin.N + 63u) / 64u;
            uint32_t n_tg_t = (T + bm - 1u) / bm;
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_t, n_tg_n, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            id<MTLComputePipelineState> yx_pipeline = nil;
            if (T >= 512u) {
                if (lin.bits == 8u) yx_pipeline = pso_qmm_nax_q8_yx;
                else if (lin.bits == 6u && lin.N == 15360u && lin.K == 3840u)
                    yx_pipeline = pso_qmm_nax_q6_yx;
            }
            id<MTLComputePipelineState> xy_pipeline = lin.bits == 8u ? pso_qmm_nax_q8 : pso_qmm_nax_q6;
            [enc setComputePipelineState:(yx_pipeline ? yx_pipeline : xy_pipeline)];
            uint32_t n_tg_n = (lin.N + 63u) / 64u;
            uint32_t n_tg_t = (T + 63u) / 64u;
            MTLSize grid = yx_pipeline ? MTLSizeMake(n_tg_t, n_tg_n, 1)
                                       : MTLSizeMake(n_tg_n, n_tg_t, 1);
            [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Runs one modality encoder and writes its 3840-wide rows at output_offset.
    void encode_media(id<MTL4ComputeCommandEncoder> enc,
                      const MediaInput& media,
                      uint32_t output_offset,
                      size_t values_offset) {
        if (media.token_count == 0) throw std::runtime_error("Media attachment produced no soft tokens");
        const size_t expected_values = size_t(media.token_count) *
            (media.kind == MediaKind::Image ? 48u * 48u * 3u : 640u);
        if (media.values.size() != expected_values)
            throw std::runtime_error("Media processor value count does not match encoder shape");
        if (media.kind == MediaKind::Image &&
            (media.grid_width == 0 || media.grid_width > 1120u ||
             media.token_count > media.grid_width * 1120u))
            throw std::runtime_error("Vision grid exceeds Gemma 4 positional embedding bounds");
        uint64_t media_input_addr = media_values_buf.gpuAddress + values_offset * sizeof(float);
        std::memcpy(static_cast<uint8_t*>(media_values_buf.contents) + values_offset * sizeof(float),
                    media.values.data(), media.values.size() * sizeof(float));
        const auto& c = cfg;
        if (media.kind == MediaKind::Image) {
            MediaNormParams n1 {media.token_count, 6912u, 1e-5f, 0};
            [arg_table setAddress:push_params(n1) atIndex:0];
            [arg_table setAddress:media_input_addr atIndex:1];
            [arg_table setAddress:vision_patch_ln1_w_addr atIndex:2];
            [arg_table setAddress:vision_patch_ln1_b_addr atIndex:3];
            [arg_table setAddress:media_stage0_buf.gpuAddress atIndex:4];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_media_layernorm];
            [enc dispatchThreadgroups:MTLSizeMake(media.token_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            MediaDenseParams dp {media.token_count, 3840u, 6912u, 0};
            [arg_table setAddress:push_params(dp) atIndex:0];
            [arg_table setAddress:media_stage0_buf.gpuAddress atIndex:1];
            [arg_table setAddress:vision_dense_w_addr atIndex:2];
            [arg_table setAddress:media_stage1_buf.gpuAddress atIndex:3];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_vision_dense_nax];
            [enc dispatchThreadgroups:MTLSizeMake((3840u + 63u) / 64u,
                (media.token_count + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier(enc);

            uint32_t count = media.token_count * 3840u;
            [arg_table setAddress:push_params(dp) atIndex:0];
            [arg_table setAddress:media_stage1_buf.gpuAddress atIndex:1];
            [arg_table setAddress:vision_dense_b_addr atIndex:2];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_media_add_bias];
            [enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            MediaNormParams n2 {media.token_count, 3840u, 1e-5f, 0};
            [arg_table setAddress:push_params(n2) atIndex:0];
            [arg_table setAddress:media_stage1_buf.gpuAddress atIndex:1];
            [arg_table setAddress:vision_patch_ln2_w_addr atIndex:2];
            [arg_table setAddress:vision_patch_ln2_b_addr atIndex:3];
            [arg_table setAddress:media_stage2_buf.gpuAddress atIndex:4];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_media_layernorm];
            [enc dispatchThreadgroups:MTLSizeMake(media.token_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            MediaPosParams pp {media.token_count, 3840u, media.grid_width, 0, 1e-5f};
            [arg_table setAddress:push_params(pp) atIndex:0];
            [arg_table setAddress:media_stage2_buf.gpuAddress atIndex:1];
            [arg_table setAddress:vision_pos_embedding_addr atIndex:2];
            [arg_table setAddress:media_stage1_buf.gpuAddress atIndex:3];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_vision_add_position];
            [enc dispatchThreadgroups:MTLSizeMake(media.token_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            MediaNormParams np {media.token_count, 3840u, 1e-5f, 0};
            [arg_table setAddress:push_params(np) atIndex:0];
            [arg_table setAddress:media_stage1_buf.gpuAddress atIndex:1];
            [arg_table setAddress:vision_pos_norm_w_addr atIndex:2];
            [arg_table setAddress:vision_pos_norm_b_addr atIndex:3];
            [arg_table setAddress:media_stage2_buf.gpuAddress atIndex:4];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_media_layernorm];
            [enc dispatchThreadgroups:MTLSizeMake(media.token_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            MediaNormParams rms {media.token_count, 3840u, 1e-6f, 0};
            [arg_table setAddress:push_params(rms) atIndex:0];
            [arg_table setAddress:media_stage2_buf.gpuAddress atIndex:1];
            [arg_table setAddress:media_stage1_buf.gpuAddress atIndex:2];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_media_rmsnorm];
            [enc dispatchThreadgroups:MTLSizeMake(media.token_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);

            encode_linear(enc, vision_projection, media_stage1_buf.gpuAddress,
                media_embed_buf.gpuAddress + size_t(output_offset) * c.hidden_size * sizeof(float),
                media.token_count, true);
            barrier(enc);
        } else {
            MediaNormParams ap {media.token_count, 640u, 1e-6f, 0};
            [arg_table setAddress:push_params(ap) atIndex:0];
            [arg_table setAddress:media_input_addr atIndex:1];
            [arg_table setAddress:media_stage0_buf.gpuAddress atIndex:2];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_media_rmsnorm];
            [enc dispatchThreadgroups:MTLSizeMake(media.token_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
            encode_linear(enc, audio_projection, media_stage0_buf.gpuAddress,
                media_embed_buf.gpuAddress + size_t(output_offset) * c.hidden_size * sizeof(float),
                media.token_count, true);
            barrier(enc);
        }
    }

    void encode_media_override(id<MTL4ComputeCommandEncoder> enc,
                               const std::vector<uint32_t>& token_positions) {
        if (token_positions.empty()) return;
        MediaOverrideParams op {static_cast<uint32_t>(token_positions.size()), cfg.hidden_size,
                                cfg.rms_norm_eps, 0};
        [arg_table setAddress:push_params(op) atIndex:0];
        [arg_table setAddress:media_embed_buf.gpuAddress atIndex:1];
        [arg_table setAddress:media_positions_buf.gpuAddress atIndex:2];
        [arg_table setAddress:layers[0].input_norm_addr atIndex:3];
        [arg_table setAddress:x_buf.gpuAddress atIndex:4];
        [arg_table setAddress:norm_buf.gpuAddress atIndex:5];
        [arg_table setAddress:norm_h_buf.gpuAddress atIndex:6];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso_media_override_norm0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(token_positions.size()), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier(enc);
    }

    template <bool Profile = false>
    void encode_backbone(id<MTL4ComputeCommandEncoder> enc, uint32_t T, uint32_t start_pos,
                         const std::vector<uint32_t>* media_positions = nullptr,
                         uint64_t media_end_addr = 0, bool wide_verify = false) {
        const auto& c = cfg;
        const bool use_sgmm = T >= 2u && (T <= kLegacySpecBatch || wide_verify);
        NSUInteger backbone_start = profile_mark<Profile>(enc);

        // Step 1: Fused embed + sqrt(D) + layer 0 input_norm (+ FP16 shadow for SGMM)
        {
            EmbedParams ep {T, c.hidden_size, std::sqrt(static_cast<float>(c.hidden_size)), 0};
            [arg_table setAddress:push_params(ep) atIndex:0];
            [arg_table setAddress:token_in_buf.gpuAddress atIndex:1];
            [arg_table setAddress:embed_tokens.w_addr atIndex:2];
            [arg_table setAddress:embed_tokens.s_addr atIndex:3];
            [arg_table setAddress:embed_tokens.b_addr atIndex:4];
            [arg_table setAddress:layers[0].input_norm_addr atIndex:5];
            [arg_table setAddress:x_buf.gpuAddress atIndex:6];
            [arg_table setAddress:norm_buf.gpuAddress atIndex:7];
            [arg_table setAddress:norm_h_buf.gpuAddress atIndex:8];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_embed_norm0_q6];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }
        if (media_positions && !media_positions->empty()) {
            encode_media_override(enc, *media_positions);
        }

        // Step 2: 48 Transformer Layers
        for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            const auto& lr = layers[l];
            uint64_t norm_src = (T >= 2u) ? norm_h_buf.gpuAddress : norm_buf.gpuAddress;

            NSUInteger qkv_start = profile_mark<Profile>(enc);
            encode_linear(enc, lr.q_proj, norm_src, q_buf.gpuAddress, T, false, wide_verify);
            encode_linear(enc, lr.k_proj, norm_src, k_buf.gpuAddress, T, false, wide_verify);
            bool use_k_eq_v = lr.is_full && c.attention_k_eq_v;
            if (!use_k_eq_v) {
                encode_linear(enc, lr.v_proj, norm_src, v_buf.gpuAddress, T, false, wide_verify);
            }
            barrier(enc);
            NSUInteger qkv_end = profile_mark<Profile>(enc);
            profile_range<Profile>(0, qkv_start, qkv_end);

            {
                uint32_t rot_half = lr.is_full
                    ? static_cast<uint32_t>((lr.head_dim * c.full_partial_rotary_factor) / 2.0f)
                    : (lr.head_dim / 2u);
                QKRopeParams qp {
                    T, start_pos, c.num_attention_heads, lr.n_kv_heads, lr.head_dim,
                    rot_half, lr.cache_cap, lr.is_full ? 0u : 1u,
                    lr.is_full ? c.full_rope_theta : c.sliding_rope_theta, c.rms_norm_eps,
                };
                uint64_t v_src = use_k_eq_v ? k_buf.gpuAddress : v_buf.gpuAddress;
                [arg_table setAddress:push_params(qp) atIndex:0];
                [arg_table setAddress:q_buf.gpuAddress atIndex:1];
                [arg_table setAddress:k_buf.gpuAddress atIndex:2];
                [arg_table setAddress:v_src atIndex:3];
                [arg_table setAddress:lr.q_norm_addr atIndex:4];
                [arg_table setAddress:lr.k_norm_addr atIndex:5];
                [arg_table setAddress:lr.k_cache.gpuAddress atIndex:6];
                [arg_table setAddress:lr.v_cache.gpuAddress atIndex:7];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_qk_rope_kv];
                [enc dispatchThreadgroups:MTLSizeMake(c.num_attention_heads + 2u * lr.n_kv_heads, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }
            NSUInteger rope_end = profile_mark<Profile>(enc);

            {
                AttnParams ap {
                    T, start_pos, c.num_attention_heads, lr.n_kv_heads, lr.head_dim,
                    lr.cache_cap, c.sliding_window, lr.is_full ? 0u : 1u,
                };
                [arg_table setAddress:push_params(ap) atIndex:0];
                [arg_table setAddress:q_buf.gpuAddress atIndex:1];
                [arg_table setAddress:lr.k_cache.gpuAddress atIndex:2];
                [arg_table setAddress:lr.v_cache.gpuAddress atIndex:3];
                [arg_table setAddress:attn_out_buf.gpuAddress atIndex:4];
                [arg_table setAddress:attn_h_buf.gpuAddress atIndex:5];
                if (media_end_addr != 0) [arg_table setAddress:media_end_addr atIndex:6];
                [enc setArgumentTable:arg_table];
                if (T >= 64u && (lr.head_dim == 256u || lr.head_dim == 512u) && pso_flash_attn_nax_d256) {
                    bool is_d512 = (lr.head_dim == 512u);
                    id<MTLComputePipelineState> fa_pso = (media_end_addr != 0)
                        ? (is_d512 ? pso_flash_attn_nax_d512_media : pso_flash_attn_nax_d256_media)
                        : (is_d512 ? pso_flash_attn_nax_d512 : pso_flash_attn_nax_d256);
                    [enc setComputePipelineState:fa_pso];
                    [enc dispatchThreadgroups:MTLSizeMake(c.num_attention_heads, (T + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(is_d512 ? 256 : 128, 1, 1)];
                } else if (T >= 64u && (lr.head_dim == 256u || lr.head_dim == 512u) && pso_flash_attn_d256) {
                    bool is_d512 = (lr.head_dim == 512u);
                    id<MTLComputePipelineState> fa_pso = (media_end_addr != 0)
                        ? (is_d512 ? pso_flash_attn_d512_media : pso_flash_attn_d256_media)
                        : (is_d512 ? pso_flash_attn_d512 : pso_flash_attn_d256);
                    [enc setComputePipelineState:fa_pso];
                    [enc dispatchThreadgroups:MTLSizeMake(c.num_attention_heads, (T + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(is_d512 ? 256 : 128, 1, 1)];
                } else {
                    [enc setComputePipelineState:(media_end_addr != 0 ? pso_attention_media : pso_attention)];
                    [enc dispatchThreadgroups:MTLSizeMake(c.num_attention_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier(enc);
            }
            NSUInteger attention_end = profile_mark<Profile>(enc);
            profile_range<Profile>(1, rope_end, attention_end);

            encode_linear(enc, lr.o_proj,
                          (T >= 2u) ? attn_h_buf.gpuAddress : attn_out_buf.gpuAddress,
                          o_out_buf.gpuAddress, T, false, wide_verify);
            barrier(enc);
            NSUInteger o_end = profile_mark<Profile>(enc);
            profile_range<Profile>(0, attention_end, o_end);

            {
                NormParams np {T, c.hidden_size, c.rms_norm_eps, 0};
                [arg_table setAddress:push_params(np) atIndex:0];
                [arg_table setAddress:x_buf.gpuAddress atIndex:1];
                [arg_table setAddress:o_out_buf.gpuAddress atIndex:2];
                [arg_table setAddress:lr.post_attn_norm_addr atIndex:3];
                [arg_table setAddress:lr.pre_ffn_norm_addr atIndex:4];
                [arg_table setAddress:norm_buf.gpuAddress atIndex:5];
                [arg_table setAddress:norm_h_buf.gpuAddress atIndex:6];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_fused_post_attn_pre_ffn];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }
            NSUInteger ffn_start = profile_mark<Profile>(enc);

            if (T == 1) {
                MatParams mp {lr.gate_proj.N, lr.gate_proj.K, 1u, lr.gate_proj.K / 64u};
                [arg_table setAddress:push_params(mp) atIndex:0];
                [arg_table setAddress:norm_buf.gpuAddress atIndex:1];
                [arg_table setAddress:lr.gate_proj.w_addr atIndex:2];
                [arg_table setAddress:lr.gate_proj.s_addr atIndex:3];
                [arg_table setAddress:lr.gate_proj.b_addr atIndex:4];
                [arg_table setAddress:lr.up_proj.w_addr atIndex:5];
                [arg_table setAddress:lr.up_proj.s_addr atIndex:6];
                [arg_table setAddress:lr.up_proj.b_addr atIndex:7];
                [arg_table setAddress:ffn_gate_buf.gpuAddress atIndex:8];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:(lr.gate_proj.bits == 8 ? pso_qmv_geglu_q8
                                                                     : pso_qmv_geglu_q6)];
                uint32_t n_tg = (lr.gate_proj.N + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            } else if (use_sgmm) {
                // Fused Zero-Barrier Split-K SGMM Gate + Up + GeGLU -> direct FP16 ffn_h_buf!
                MatParams mp {lr.gate_proj.N, lr.gate_proj.K, T, lr.gate_proj.K / 64u};
                [arg_table setAddress:push_params(mp) atIndex:0];
                [arg_table setAddress:norm_h_buf.gpuAddress atIndex:1];
                [arg_table setAddress:lr.gate_proj.w_addr atIndex:2];
                [arg_table setAddress:lr.gate_proj.s_addr atIndex:3];
                [arg_table setAddress:lr.gate_proj.b_addr atIndex:4];
                [arg_table setAddress:lr.up_proj.w_addr atIndex:5];
                [arg_table setAddress:lr.up_proj.s_addr atIndex:6];
                [arg_table setAddress:lr.up_proj.b_addr atIndex:7];
                [arg_table setAddress:ffn_h_buf.gpuAddress atIndex:8];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:geglu_verify_pipeline(lr.gate_proj.bits, wide_verify)];
                uint32_t n_tg = (lr.gate_proj.N + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier(enc);
            } else {
                encode_linear(enc, lr.gate_proj, norm_h_buf.gpuAddress, ffn_gate_buf.gpuAddress, T);
                encode_linear(enc, lr.up_proj, norm_h_buf.gpuAddress, ffn_up_buf.gpuAddress, T);
                barrier(enc);
                NSUInteger gate_proj_end = profile_mark<Profile>(enc);
                profile_range<Profile>(0, ffn_start, gate_proj_end);

                uint32_t total_elems = T * c.intermediate_size;
                ArgmaxParams gp {total_elems, 0, 1, 0};
                [arg_table setAddress:push_params(gp) atIndex:0];
                [arg_table setAddress:ffn_gate_buf.gpuAddress atIndex:1];
                [arg_table setAddress:ffn_up_buf.gpuAddress atIndex:2];
                [arg_table setAddress:ffn_h_buf.gpuAddress atIndex:3];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_geglu_elem];
                [enc dispatchThreads:MTLSizeMake(total_elems, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }
            NSUInteger geglu_end = profile_mark<Profile>(enc);
            if (T == 1u || use_sgmm) profile_range<Profile>(0, ffn_start, geglu_end);

            encode_linear(enc, lr.down_proj,
                          (T >= 2u) ? ffn_h_buf.gpuAddress : ffn_gate_buf.gpuAddress,
                          o_out_buf.gpuAddress, T, false, wide_verify);
            barrier(enc);
            NSUInteger down_end = profile_mark<Profile>(enc);
            profile_range<Profile>(0, geglu_end, down_end);

            {
                uint64_t next_norm_w = (l + 1u < c.num_hidden_layers)
                                           ? layers[l + 1u].input_norm_addr
                                           : final_norm_addr;
                NormParams np {T, c.hidden_size, c.rms_norm_eps, 0};
                [arg_table setAddress:push_params(np) atIndex:0];
                [arg_table setAddress:x_buf.gpuAddress atIndex:1];
                [arg_table setAddress:o_out_buf.gpuAddress atIndex:2];
                [arg_table setAddress:lr.post_ffn_norm_addr atIndex:3];
                [arg_table setAddress:lr.layer_scalar_addr atIndex:4];
                [arg_table setAddress:next_norm_w atIndex:5];
                [arg_table setAddress:norm_buf.gpuAddress atIndex:6];
                [arg_table setAddress:norm_h_buf.gpuAddress atIndex:7];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_fused_post_ffn_next_norm];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }
        }
        NSUInteger backbone_end = profile_mark<Profile>(enc);
        profile_range<Profile>(2, backbone_start, backbone_end);
    }

    // Encodes ONE autoregressive 4-layer MTP draft step on GPU (zero CPU sync!)
    // Reads token_in_buf[step_idx] & mtp_h_buf, writes token_in_buf[step_idx + 1] & updated mtp_h_buf!
    void encode_mtp_draft_step(id<MTL4ComputeCommandEncoder> enc,
                               uint32_t step_idx,
                               uint32_t pos_fixed) {
        const auto& c = cfg;

        // 1. Concat [embed(draft[step_idx]) * sqrt(3840), mtp_h_buf] -> mtp_concat_buf (7680)
        {
            MtpConcatParams mp {step_idx, c.hidden_size,
                                std::sqrt(static_cast<float>(c.hidden_size)), 0};
            [arg_table setAddress:push_params(mp) atIndex:0];
            [arg_table setAddress:token_in_buf.gpuAddress atIndex:1];
            [arg_table setAddress:embed_tokens.w_addr atIndex:2];
            [arg_table setAddress:embed_tokens.s_addr atIndex:3];
            [arg_table setAddress:embed_tokens.b_addr atIndex:4];
            [arg_table setAddress:mtp_h_buf.gpuAddress atIndex:5];
            [arg_table setAddress:mtp_concat_buf.gpuAddress atIndex:6];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_mtp_embed_concat_q6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }

        // 2. pre_projection (7680 -> 1024)
        encode_linear(enc, mtp_pre_proj, mtp_concat_buf.gpuAddress, mtp_x_buf.gpuAddress, 1u);
        barrier(enc);

        // 3. Layer 0 input_layernorm (D=1024)
        {
            NormParams np {1u, mtp_hidden, c.rms_norm_eps, 0};
            [arg_table setAddress:push_params(np) atIndex:0];
            [arg_table setAddress:mtp_x_buf.gpuAddress atIndex:1];
            [arg_table setAddress:mtp_layers[0].input_norm_addr atIndex:2];
            [arg_table setAddress:mtp_norm_buf.gpuAddress atIndex:3];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_rmsnorm];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }

        // 4. 4 MTP Layers (0..2 sliding sharing layer 46 KV; 3 full sharing layer 47 KV!)
        for (uint32_t l = 0; l < 4u; ++l) {
            const auto& ml = mtp_layers[l];
            const auto& shared_backbone_layer = ml.is_full ? layers[47] : layers[46];

            // Q projection (1024 -> 4096 or 8192)
            encode_linear(enc, ml.q_proj, mtp_norm_buf.gpuAddress, q_buf.gpuAddress, 1u);
            barrier(enc);

            // Q norm + RoPE at constant pos_fixed
            {
                uint32_t rot_half = ml.is_full
                    ? static_cast<uint32_t>((ml.head_dim * c.full_partial_rotary_factor) / 2.0f)
                    : (ml.head_dim / 2u);
                QKRopeParams qp {
                    1u, pos_fixed, c.num_attention_heads, ml.n_kv_heads, ml.head_dim,
                    rot_half, shared_backbone_layer.cache_cap, ml.is_full ? 0u : 1u,
                    ml.is_full ? c.full_rope_theta : c.sliding_rope_theta, c.rms_norm_eps,
                };
                [arg_table setAddress:push_params(qp) atIndex:0];
                [arg_table setAddress:q_buf.gpuAddress atIndex:1];
                [arg_table setAddress:ml.q_norm_addr atIndex:2];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_mtp_q_norm_rope];
                [enc dispatchThreadgroups:MTLSizeMake(c.num_attention_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }

            // Cross-attend directly over backbone's shared KV cache (layers 46 or 47)!
            {
                AttnParams ap {
                    1u, pos_fixed, c.num_attention_heads, ml.n_kv_heads, ml.head_dim,
                    shared_backbone_layer.cache_cap, c.sliding_window, ml.is_full ? 0u : 1u,
                };
                [arg_table setAddress:push_params(ap) atIndex:0];
                [arg_table setAddress:q_buf.gpuAddress atIndex:1];
                [arg_table setAddress:shared_backbone_layer.k_cache.gpuAddress atIndex:2];
                [arg_table setAddress:shared_backbone_layer.v_cache.gpuAddress atIndex:3];
                [arg_table setAddress:attn_out_buf.gpuAddress atIndex:4];
                [arg_table setAddress:attn_h_buf.gpuAddress atIndex:5];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_attention];
                [enc dispatchThreadgroups:MTLSizeMake(c.num_attention_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }

            // O projection (4096/8192 -> 1024)
            encode_linear(enc, ml.o_proj, attn_out_buf.gpuAddress, mtp_o_buf.gpuAddress, 1u);
            barrier(enc);

            // Fused post_attn + residual + pre_ffn norm (D=1024)
            {
                NormParams np {1u, mtp_hidden, c.rms_norm_eps, 0};
                [arg_table setAddress:push_params(np) atIndex:0];
                [arg_table setAddress:mtp_x_buf.gpuAddress atIndex:1];
                [arg_table setAddress:mtp_o_buf.gpuAddress atIndex:2];
                [arg_table setAddress:ml.post_attn_norm_addr atIndex:3];
                [arg_table setAddress:ml.pre_ffn_norm_addr atIndex:4];
                [arg_table setAddress:mtp_norm_buf.gpuAddress atIndex:5];
                [arg_table setAddress:norm_h_buf.gpuAddress atIndex:6];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_fused_post_attn_pre_ffn];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }

            // Fused Gate + Up + GeGLU (1024 -> 8192, 4-bit or 8-bit coalesced uint4!)
            {
                MatParams mp {ml.gate_proj.N, ml.gate_proj.K, 1u, ml.gate_proj.K / 64u};
                [arg_table setAddress:push_params(mp) atIndex:0];
                [arg_table setAddress:mtp_norm_buf.gpuAddress atIndex:1];
                [arg_table setAddress:ml.gate_proj.w_addr atIndex:2];
                [arg_table setAddress:ml.gate_proj.s_addr atIndex:3];
                [arg_table setAddress:ml.gate_proj.b_addr atIndex:4];
                [arg_table setAddress:ml.up_proj.w_addr atIndex:5];
                [arg_table setAddress:ml.up_proj.s_addr atIndex:6];
                [arg_table setAddress:ml.up_proj.b_addr atIndex:7];
                [arg_table setAddress:mtp_ffn_buf.gpuAddress atIndex:8];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:(ml.gate_proj.bits == 4 ? pso_qmv_geglu_q4
                                                                     : pso_qmv_geglu_q8)];
                [enc dispatchThreadgroups:MTLSizeMake((ml.gate_proj.N + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }

            // Down projection (8192 -> 1024)
            encode_linear(enc, ml.down_proj, mtp_ffn_buf.gpuAddress, mtp_o_buf.gpuAddress, 1u);
            barrier(enc);

            // Fused post_ffn + residual + layer_scalar + next input_norm (or mtp final norm!)
            {
                uint64_t next_norm_w = (l + 1u < 4u) ? mtp_layers[l + 1u].input_norm_addr
                                                     : mtp_final_norm_addr;
                NormParams np {1u, mtp_hidden, c.rms_norm_eps, 0};
                [arg_table setAddress:push_params(np) atIndex:0];
                [arg_table setAddress:mtp_x_buf.gpuAddress atIndex:1];
                [arg_table setAddress:mtp_o_buf.gpuAddress atIndex:2];
                [arg_table setAddress:ml.post_ffn_norm_addr atIndex:3];
                [arg_table setAddress:ml.layer_scalar_addr atIndex:4];
                [arg_table setAddress:next_norm_w atIndex:5];
                [arg_table setAddress:mtp_norm_buf.gpuAddress atIndex:6];
                [arg_table setAddress:norm_h_buf.gpuAddress atIndex:7];
                [enc setArgumentTable:arg_table];
                [enc setComputePipelineState:pso_fused_post_ffn_next_norm];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier(enc);
            }
        }

        // 5. CONCURRENTLY run post_projection (1024 -> 3840) AND 4-bit mtp_lm_head_q4 (1024 -> 262144)!
        encode_linear(enc, mtp_post_proj, mtp_norm_buf.gpuAddress, mtp_h_buf.gpuAddress, 1u);

        uint32_t n_mtp_blocks = (c.vocab_size + 15u) / 16u;
        {
            LMHeadParams lp {c.vocab_size, mtp_hidden, mtp_hidden / 64u, 0.0f, 0u, 1u, n_mtp_blocks, 0u};
            [arg_table setAddress:push_params(lp) atIndex:0];
            [arg_table setAddress:mtp_norm_buf.gpuAddress atIndex:1];
            [arg_table setAddress:mtp_lm_head.w_addr atIndex:2];
            [arg_table setAddress:mtp_lm_head.s_addr atIndex:3];
            [arg_table setAddress:mtp_lm_head.b_addr atIndex:4];
            [arg_table setAddress:block_max_val.gpuAddress atIndex:5];
            [arg_table setAddress:block_max_idx.gpuAddress atIndex:6];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_mtp_lm_head_q4];
            [enc dispatchThreadgroups:MTLSizeMake(n_mtp_blocks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier(enc);

        // 6. Stage-2 Argmax -> writes drafted token directly to token_in_buf[step_idx + 1]!
        {
            ArgmaxParams ap {n_mtp_blocks, step_idx + 1u, 1u, 0u};
            [arg_table setAddress:push_params(ap) atIndex:0];
            [arg_table setAddress:block_max_val.gpuAddress atIndex:1];
            [arg_table setAddress:block_max_idx.gpuAddress atIndex:2];
            [arg_table setAddress:token_in_buf.gpuAddress atIndex:3];
            [enc setArgumentTable:arg_table];
            [enc setComputePipelineState:pso_argmax2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier(enc);
        }
    }
};

M5Gemma4Engine::M5Gemma4Engine() : impl_(new Impl()) {}
M5Gemma4Engine::~M5Gemma4Engine() {
    if (impl_ && impl_->residency_set) {
        [impl_->residency_set endResidency];
    }
    delete impl_;
}

double M5Gemma4Engine::load(const std::string& model_dir,
                            const std::string& shader_path,
                            uint32_t max_seq_len,
                            bool include_media,
                            uint32_t prefill_capacity,
                            LoadTiming* timing) {
    auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        std::ifstream cfs(model_dir + "/config.json");
        if (!cfs) throw std::runtime_error("Failed to open config.json in " + model_dir);
        std::string cfg_raw((std::istreambuf_iterator<char>(cfs)),
                            std::istreambuf_iterator<char>());
        JsonValue jcfg = parse_json(cfg_raw);
        const auto& tc = jcfg.at("text_config");
        const uint32_t model_max_seq = static_cast<uint32_t>(tc.at("max_position_embeddings").as_int());
        if (max_seq_len == 0 || max_seq_len > model_max_seq)
            throw std::runtime_error("--max-seq must be within model max_position_embeddings (" +
                                     std::to_string(model_max_seq) + ")");

        auto& c = impl_->cfg;
        c.hidden_size = static_cast<uint32_t>(tc.at("hidden_size").as_int());
        c.intermediate_size = static_cast<uint32_t>(tc.at("intermediate_size").as_int());
        c.num_hidden_layers = static_cast<uint32_t>(tc.at("num_hidden_layers").as_int());
        c.num_attention_heads = static_cast<uint32_t>(tc.at("num_attention_heads").as_int());
        c.num_key_value_heads = static_cast<uint32_t>(tc.at("num_key_value_heads").as_int());
        c.num_global_key_value_heads =
            static_cast<uint32_t>(tc.at("num_global_key_value_heads").as_int());
        c.head_dim = static_cast<uint32_t>(tc.at("head_dim").as_int());
        c.global_head_dim = static_cast<uint32_t>(tc.at("global_head_dim").as_int());
        c.vocab_size = static_cast<uint32_t>(tc.at("vocab_size").as_int());
        c.sliding_window = static_cast<uint32_t>(tc.at("sliding_window").as_int());
        c.max_seq_len = max_seq_len;
        impl_->max_batch_tokens = std::min(max_seq_len, std::max<uint32_t>(2048u, prefill_capacity));
        c.rms_norm_eps = static_cast<float>(tc.at("rms_norm_eps").as_double());
        c.final_logit_softcapping = static_cast<float>(tc.at("final_logit_softcapping").as_double());
        c.attention_k_eq_v = tc.at("attention_k_eq_v").as_bool();

        const auto& rp = tc.at("rope_parameters");
        c.sliding_rope_theta =
            static_cast<float>(rp.at("sliding_attention").at("rope_theta").as_double());
        c.full_rope_theta =
            static_cast<float>(rp.at("full_attention").at("rope_theta").as_double());
        c.full_partial_rotary_factor =
            static_cast<float>(rp.at("full_attention").at("partial_rotary_factor").as_double());

        c.is_full_layer.clear();
        for (const auto& lt : tc.at("layer_types").as_array()) {
            c.is_full_layer.push_back(lt.as_string() == "full_attention");
        }

        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) throw std::runtime_error("No Metal device found");

        NSError* err = nil;
        MTL4CompilerDescriptor* compDesc = [[MTL4CompilerDescriptor alloc] init];
        compDesc.label = @"m5gemma4-compiler";
        impl_->compiler = [impl_->device newCompilerWithDescriptor:compDesc error:&err];
        if (!impl_->compiler) throw std::runtime_error("Failed to create MTL4Compiler");

        impl_->queue = [impl_->device newMTL4CommandQueue];
        impl_->renew_command_storage();

        MTL4ArgumentTableDescriptor* atDesc = [[MTL4ArgumentTableDescriptor alloc] init];
        atDesc.maxBufferBindCount = 16;
        atDesc.initializeBindings = YES;
        impl_->arg_table = [impl_->device newArgumentTableWithDescriptor:atDesc error:&err];
        impl_->sync_event = [impl_->device newSharedEvent];
        if (!impl_->queue || !impl_->arg_table || !impl_->sync_event)
            throw std::runtime_error("Failed to initialize the Metal command queue, argument table, or event");

        // Compile Pure Metal 4.1 + MetalPerformancePrimitives NAX shaders
        const auto compile_start = std::chrono::steady_clock::now();
        std::ifstream sfs(shader_path);
        if (!sfs) throw std::runtime_error("Failed to open Metal shader: " + shader_path);
        std::string shader_src((std::istreambuf_iterator<char>(sfs)),
                               std::istreambuf_iterator<char>());

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeFast;
        if (include_media) opts.preprocessorMacros = @{@"M5GEMMA4_ENABLE_MEDIA": @1};

        MTL4LibraryDescriptor* libDesc = [[MTL4LibraryDescriptor alloc] init];
        libDesc.source = [NSString stringWithUTF8String:shader_src.c_str()];
        libDesc.options = opts;
        libDesc.name = @"m5gemma4_v2_kernels";

        id<MTLLibrary> lib = [impl_->compiler newLibraryWithDescriptor:libDesc error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error("Metal 4.1 shader compilation failed:\n" + msg);
        }

        impl_->pso_embed_norm0_q6 = impl_->compile_pso(lib, "embed_lookup_and_norm0_q6");
        impl_->pso_rmsnorm = impl_->compile_pso(lib, "rmsnorm_bf16");
        impl_->pso_fused_post_attn_pre_ffn = impl_->compile_pso(lib, "fused_post_attn_pre_ffn_norm");
        impl_->pso_fused_post_ffn_next_norm = impl_->compile_pso(lib, "fused_post_ffn_scale_and_next_norm");
        impl_->pso_qmv_q4 = impl_->compile_pso(lib, "qmv_q4");
        impl_->pso_qmv_q6 = impl_->compile_pso(lib, "qmv_q6");
        impl_->pso_qmv_q8 = impl_->compile_pso(lib, "qmv_q8");
        impl_->pso_qmv_geglu_q4 = impl_->compile_pso(lib, "qmv_geglu_q4");
        impl_->pso_qmv_geglu_q6 = impl_->compile_pso(lib, "qmv_geglu_q6");
        impl_->pso_qmv_geglu_q8 = impl_->compile_pso(lib, "qmv_geglu_q8");
        impl_->pso_qmv_batch_q6 = impl_->compile_pso(lib, "qmv_batch_q6");
        impl_->pso_qmv_batch_q8 = impl_->compile_pso(lib, "qmv_batch_q8");
        impl_->pso_sgmm_geglu_q6 = impl_->compile_pso(lib, "sgmm_geglu_q6");
        impl_->pso_sgmm_geglu_q8 = impl_->compile_pso(lib, "sgmm_geglu_q8");
        impl_->pso_qmm_nax_q6 = impl_->compile_pso(lib, "qmm_nax_q6");
        impl_->pso_qmm_nax_q8 = impl_->compile_pso(lib, "qmm_nax_q8");
        NSArray<NSString*>* shader_functions = lib.functionNames;
        if (impl_->max_batch_tokens >= Impl::kMaxSpecBatch &&
            [shader_functions containsObject:@"qmv_batch16_q6"] &&
            [shader_functions containsObject:@"qmv_batch16_q8"] &&
            [shader_functions containsObject:@"sgmm_geglu16_q6"] &&
            [shader_functions containsObject:@"sgmm_geglu16_q8"] &&
            [shader_functions containsObject:@"lm_head_batch16_q6"]) {
            impl_->pso_qmv_batch16_q6 = impl_->compile_pso(lib, "qmv_batch16_q6");
            impl_->pso_qmv_batch16_q8 = impl_->compile_pso(lib, "qmv_batch16_q8");
            impl_->pso_sgmm_geglu16_q6 = impl_->compile_pso(lib, "sgmm_geglu16_q6");
            impl_->pso_sgmm_geglu16_q8 = impl_->compile_pso(lib, "sgmm_geglu16_q8");
            impl_->pso_lm_head_batch16_q6 = impl_->compile_pso(lib, "lm_head_batch16_q6");
            impl_->spec_batch_limit = Impl::kMaxSpecBatch;
        }
        if ([shader_functions containsObject:@"qmm_nax_q6_yx"])
            impl_->pso_qmm_nax_q6_yx = impl_->compile_pso(lib, "qmm_nax_q6_yx");
        if ([shader_functions containsObject:@"qmm_nax_q8_yx"])
            impl_->pso_qmm_nax_q8_yx = impl_->compile_pso(lib, "qmm_nax_q8_yx");
        impl_->pso_qmm_nax_q6_d64 = impl_->compile_pso(lib, "qmm_nax_q6_d64");
        impl_->pso_qmm_nax_q6_d128 = impl_->compile_pso(lib, "qmm_nax_q6_d128");
        impl_->pso_qmm_nax_q8_d64 = impl_->compile_pso(lib, "qmm_nax_q8_d64");
        impl_->pso_qmm_nax_q8_d128 = impl_->compile_pso(lib, "qmm_nax_q8_d128");
        impl_->pso_geglu_elem = impl_->compile_pso(lib, "geglu_elemwise");
        impl_->pso_qk_rope_kv = impl_->compile_pso(lib, "qk_norm_rope_kv_write");
        impl_->pso_mtp_q_norm_rope = impl_->compile_pso(lib, "mtp_q_norm_rope");
        impl_->pso_attention = impl_->compile_pso(lib, "gemma4_attention");
        impl_->pso_flash_attn_d256 = impl_->compile_pso(lib, "gemma4_flash_attn_d256");
        impl_->pso_flash_attn_d512 = impl_->compile_pso(lib, "gemma4_flash_attn_d512");
        if ([shader_functions containsObject:@"gemma4_flash_attn_nax_d256"] &&
            [shader_functions containsObject:@"gemma4_flash_attn_nax_d512"]) {
            impl_->pso_flash_attn_nax_d256 = impl_->compile_pso(lib, "gemma4_flash_attn_nax_d256");
            impl_->pso_flash_attn_nax_d512 = impl_->compile_pso(lib, "gemma4_flash_attn_nax_d512");
        }
        impl_->pso_mtp_copy_hidden = impl_->compile_pso(lib, "mtp_copy_hidden");
        impl_->pso_mtp_embed_concat_q6 = impl_->compile_pso(lib, "mtp_embed_concat_q6");
        impl_->pso_mtp_lm_head_q4 = impl_->compile_pso(lib, "mtp_lm_head_q4");
        impl_->pso_lm_head_q6 = impl_->compile_pso(lib, "lm_head_softcap_q6");
        impl_->pso_lm_head_batch_q6 = impl_->compile_pso(lib, "lm_head_batch_q6");
        impl_->pso_argmax2 = impl_->compile_pso(lib, "argmax_stage2");
        if (include_media) {
            impl_->pso_media_layernorm = impl_->compile_pso(lib, "media_layernorm");
            impl_->pso_media_rmsnorm = impl_->compile_pso(lib, "media_rmsnorm");
            impl_->pso_media_add_bias = impl_->compile_pso(lib, "media_add_bias");
            impl_->pso_vision_add_position = impl_->compile_pso(lib, "vision_add_position");
            impl_->pso_vision_dense_nax = impl_->compile_pso(lib, "vision_dense_nax");
            impl_->pso_media_override_norm0 = impl_->compile_pso(lib, "media_override_norm0");
            impl_->pso_attention_media = impl_->compile_pso(lib, "gemma4_attention_media");
            impl_->pso_flash_attn_d256_media = impl_->compile_pso(lib, "gemma4_flash_attn_d256_media");
            impl_->pso_flash_attn_d512_media = impl_->compile_pso(lib, "gemma4_flash_attn_d512_media");
            if ([shader_functions containsObject:@"gemma4_flash_attn_nax_d256_media"] &&
                [shader_functions containsObject:@"gemma4_flash_attn_nax_d512_media"]) {
                impl_->pso_flash_attn_nax_d256_media = impl_->compile_pso(lib, "gemma4_flash_attn_nax_d256_media");
                impl_->pso_flash_attn_nax_d512_media = impl_->compile_pso(lib, "gemma4_flash_attn_nax_d512_media");
            }
        }

        const auto compile_end = std::chrono::steady_clock::now();
        // Load backbone weights into 64B-aligned arenas
        impl_->store.load_directory(model_dir, impl_->device, include_media);
        if (timing) {
            timing->metal_compile_ms = std::chrono::duration<double, std::milli>(compile_end - compile_start).count();
            timing->weight_load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - compile_end).count();
            timing->media_weight_bytes = impl_->store.media_loaded_bytes();
        }
        impl_->embed_tokens = bind_qlinear(impl_->store, "language_model.model.embed_tokens");
        impl_->final_norm_addr = impl_->store.get("language_model.model.norm.weight").gpu_address;
        impl_->media_enabled = include_media;
        if (include_media) {
            auto require_tensor = [&](const std::string& name, const char* dtype,
                                      std::initializer_list<int64_t> shape) -> const TensorView& {
                const auto& t = impl_->store.get(name);
                if (t.dtype != dtype || t.shape != std::vector<int64_t>(shape))
                    throw std::runtime_error("Unexpected media tensor contract for " + name);
                return t;
            };
            require_tensor("vision_embedder.patch_ln1.weight", "BF16", {6912});
            require_tensor("vision_embedder.patch_ln1.bias", "BF16", {6912});
            require_tensor("vision_embedder.patch_ln2.weight", "BF16", {3840});
            require_tensor("vision_embedder.patch_ln2.bias", "BF16", {3840});
            require_tensor("vision_embedder.pos_embedding", "BF16", {1120, 2, 3840});
            require_tensor("vision_embedder.pos_norm.weight", "BF16", {3840});
            require_tensor("vision_embedder.pos_norm.bias", "BF16", {3840});
            require_tensor("vision_embedder.patch_dense.weight", "BF16", {3840, 6912});
            require_tensor("vision_embedder.patch_dense.bias", "BF16", {3840});
            require_tensor("embed_vision.embedding_projection.weight", "U32", {3840, 720});
            require_tensor("embed_vision.embedding_projection.scales", "BF16", {3840, 60});
            require_tensor("embed_vision.embedding_projection.biases", "BF16", {3840, 60});
            require_tensor("embed_audio.embedding_projection.weight", "U32", {3840, 120});
            require_tensor("embed_audio.embedding_projection.scales", "BF16", {3840, 10});
            require_tensor("embed_audio.embedding_projection.biases", "BF16", {3840, 10});
            const auto& dense_w = impl_->store.get("vision_embedder.patch_dense.weight");
            const auto& dense_b = impl_->store.get("vision_embedder.patch_dense.bias");
            impl_->vision_dense_w_addr = dense_w.gpu_address;
            impl_->vision_dense_b_addr = dense_b.gpu_address;
            impl_->vision_patch_ln1_w_addr = impl_->store.get("vision_embedder.patch_ln1.weight").gpu_address;
            impl_->vision_patch_ln1_b_addr = impl_->store.get("vision_embedder.patch_ln1.bias").gpu_address;
            impl_->vision_patch_ln2_w_addr = impl_->store.get("vision_embedder.patch_ln2.weight").gpu_address;
            impl_->vision_patch_ln2_b_addr = impl_->store.get("vision_embedder.patch_ln2.bias").gpu_address;
            impl_->vision_pos_embedding_addr = impl_->store.get("vision_embedder.pos_embedding").gpu_address;
            impl_->vision_pos_norm_w_addr = impl_->store.get("vision_embedder.pos_norm.weight").gpu_address;
            impl_->vision_pos_norm_b_addr = impl_->store.get("vision_embedder.pos_norm.bias").gpu_address;
            impl_->vision_projection = bind_qlinear(impl_->store, "embed_vision.embedding_projection");
            impl_->audio_projection = bind_qlinear(impl_->store, "embed_audio.embedding_projection");
        }

        // Bind all 48 layers with linear KV caches (cache_cap = max_seq_len -> O(1) exact rollback!)
        impl_->layers.resize(c.num_hidden_layers);
        impl_->total_kv_bytes = 0;

        for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            auto& lr = impl_->layers[l];
            lr.is_full = c.is_full_layer[l];
            lr.head_dim = lr.is_full ? c.global_head_dim : c.head_dim;
            lr.n_kv_heads = lr.is_full ? c.num_global_key_value_heads : c.num_key_value_heads;
            lr.cache_cap = c.max_seq_len;

            std::string lp = "language_model.model.layers." + std::to_string(l);
            lr.input_norm_addr = impl_->store.get(lp + ".input_layernorm.weight").gpu_address;
            lr.post_attn_norm_addr = impl_->store.get(lp + ".post_attention_layernorm.weight").gpu_address;
            lr.pre_ffn_norm_addr = impl_->store.get(lp + ".pre_feedforward_layernorm.weight").gpu_address;
            lr.post_ffn_norm_addr = impl_->store.get(lp + ".post_feedforward_layernorm.weight").gpu_address;
            lr.q_norm_addr = impl_->store.get(lp + ".self_attn.q_norm.weight").gpu_address;
            lr.k_norm_addr = impl_->store.get(lp + ".self_attn.k_norm.weight").gpu_address;
            lr.layer_scalar_addr = impl_->store.get(lp + ".layer_scalar").gpu_address;

            lr.q_proj = bind_qlinear(impl_->store, lp + ".self_attn.q_proj");
            lr.k_proj = bind_qlinear(impl_->store, lp + ".self_attn.k_proj");
            if (!(lr.is_full && c.attention_k_eq_v)) {
                lr.v_proj = bind_qlinear(impl_->store, lp + ".self_attn.v_proj");
            }
            lr.o_proj = bind_qlinear(impl_->store, lp + ".self_attn.o_proj");
            lr.gate_proj = bind_qlinear(impl_->store, lp + ".mlp.gate_proj");
            lr.up_proj = bind_qlinear(impl_->store, lp + ".mlp.up_proj");
            lr.down_proj = bind_qlinear(impl_->store, lp + ".mlp.down_proj");

            size_t kv_bytes =
                static_cast<size_t>(lr.cache_cap) * lr.n_kv_heads * lr.head_dim * sizeof(uint16_t);
            lr.k_cache = impl_->alloc_shared(kv_bytes, ("k_cache_" + std::to_string(l)).c_str());
            lr.v_cache = impl_->alloc_shared(kv_bytes, ("v_cache_" + std::to_string(l)).c_str());
            impl_->total_kv_bytes += kv_bytes * 2ull;
        }

        // Allocate scratch buffers
        uint32_t maxT = impl_->max_batch_tokens;
        uint32_t max_q_dim = c.num_attention_heads * c.global_head_dim;
        uint32_t max_kv_dim = std::max(c.num_key_value_heads * c.head_dim,
                                       c.num_global_key_value_heads * c.global_head_dim);
        uint32_t n_batch_lm_blocks = (c.vocab_size + 3u) / 4u;

        impl_->token_in_buf = impl_->alloc_shared(maxT * sizeof(int32_t), "token_in");
        impl_->x_buf = impl_->alloc_shared(size_t(maxT) * c.hidden_size * sizeof(float), "x");
        impl_->norm_buf = impl_->alloc_shared(size_t(maxT) * c.hidden_size * sizeof(float), "norm");
        impl_->q_buf = impl_->alloc_shared(size_t(maxT) * max_q_dim * sizeof(float), "q");
        impl_->k_buf = impl_->alloc_shared(size_t(maxT) * max_kv_dim * sizeof(float), "k");
        impl_->v_buf = impl_->alloc_shared(size_t(maxT) * max_kv_dim * sizeof(float), "v");
        impl_->attn_out_buf = impl_->alloc_shared(size_t(maxT) * max_q_dim * sizeof(float), "attn_out");
        impl_->o_out_buf = impl_->alloc_shared(size_t(maxT) * c.hidden_size * sizeof(float), "o_out");
        impl_->ffn_gate_buf = impl_->alloc_shared(size_t(maxT) * c.intermediate_size * sizeof(float), "ffn_gate");
        impl_->ffn_up_buf = impl_->alloc_shared(size_t(maxT) * c.intermediate_size * sizeof(float), "ffn_up");
        impl_->norm_h_buf = impl_->alloc_shared(size_t(maxT) * c.hidden_size * sizeof(uint16_t), "norm_h");
        impl_->attn_h_buf = impl_->alloc_shared(size_t(maxT) * max_q_dim * sizeof(uint16_t), "attn_h");
        impl_->ffn_h_buf = impl_->alloc_shared(size_t(maxT) * c.intermediate_size * sizeof(uint16_t), "ffn_h");
        std::memset(impl_->norm_h_buf.contents, 0, size_t(maxT) * c.hidden_size * sizeof(uint16_t));
        std::memset(impl_->attn_h_buf.contents, 0, size_t(maxT) * max_q_dim * sizeof(uint16_t));
        std::memset(impl_->ffn_h_buf.contents, 0, size_t(maxT) * c.intermediate_size * sizeof(uint16_t));
        impl_->logits_buf = impl_->alloc_shared(c.vocab_size * sizeof(float), "logits");
        impl_->block_max_val =
            impl_->alloc_shared(size_t(impl_->spec_batch_limit) * n_batch_lm_blocks * sizeof(float), "blk_val");
        impl_->block_max_idx =
            impl_->alloc_shared(size_t(impl_->spec_batch_limit) * n_batch_lm_blocks * sizeof(int32_t), "blk_idx");
        impl_->out_token_buf = impl_->alloc_shared(impl_->spec_batch_limit * sizeof(int32_t), "out_tokens");
        impl_->params_buf = impl_->alloc_shared(Impl::kParamsBufSize, "params");

        // MTP scratch buffers (tiny: ~100 KB total)
        impl_->mtp_h_buf = impl_->alloc_shared(c.hidden_size * sizeof(float), "mtp_h");
        impl_->mtp_concat_buf = impl_->alloc_shared(2u * c.hidden_size * sizeof(float), "mtp_concat");
        impl_->mtp_x_buf = impl_->alloc_shared(impl_->mtp_hidden * sizeof(float), "mtp_x");
        impl_->mtp_norm_buf = impl_->alloc_shared(impl_->mtp_hidden * sizeof(float), "mtp_norm");
        impl_->mtp_o_buf = impl_->alloc_shared(impl_->mtp_hidden * sizeof(float), "mtp_o");
        impl_->mtp_ffn_buf = impl_->alloc_shared(impl_->mtp_inter * sizeof(float), "mtp_ffn");

        // Build Metal 4 Residency Set
        MTLResidencySetDescriptor* rsDesc = [[MTLResidencySetDescriptor alloc] init];
        rsDesc.label = @"m5gemma4-residency";
        rsDesc.initialCapacity = impl_->store.arenas().size() + c.num_hidden_layers * 2 + 32;
        impl_->residency_set = [impl_->device newResidencySetWithDescriptor:rsDesc error:&err];
        if (!impl_->residency_set) throw std::runtime_error("Failed to create the Metal residency set");
        for (const auto& arena : impl_->store.arenas()) {
            [impl_->residency_set addAllocation:arena.buffer];
        }
        for (const auto& lr : impl_->layers) {
            [impl_->residency_set addAllocation:lr.k_cache];
            [impl_->residency_set addAllocation:lr.v_cache];
        }
        id<MTLBuffer> scratch_list[] = {
            impl_->token_in_buf, impl_->x_buf,        impl_->norm_buf,     impl_->q_buf,
            impl_->k_buf,        impl_->v_buf,        impl_->attn_out_buf, impl_->o_out_buf,
            impl_->ffn_gate_buf, impl_->ffn_up_buf,   impl_->norm_h_buf,   impl_->attn_h_buf,
            impl_->ffn_h_buf,    impl_->logits_buf,   impl_->block_max_val,
            impl_->block_max_idx, impl_->out_token_buf, impl_->params_buf,
            impl_->mtp_h_buf,    impl_->mtp_concat_buf, impl_->mtp_x_buf,
            impl_->mtp_norm_buf, impl_->mtp_o_buf,    impl_->mtp_ffn_buf
        };
        for (id<MTLBuffer> b : scratch_list) [impl_->residency_set addAllocation:b];
        [impl_->residency_set commit];
        [impl_->residency_set requestResidency];
        [impl_->queue addResidencySet:impl_->residency_set];
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double M5Gemma4Engine::load_mtp(const std::string& mtp_path, bool layers_4bit) {
    auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        size_t arenas_before = impl_->store.arenas().size();
        impl_->store.load_mtp_quantized_8bit(mtp_path, impl_->device, layers_4bit);

        impl_->mtp_pre_proj = bind_qlinear(impl_->store, "language_model.mtp.pre_projection");
        impl_->mtp_post_proj = bind_qlinear(impl_->store, "language_model.mtp.post_projection");
        impl_->mtp_lm_head = bind_qlinear(impl_->store, "language_model.mtp.model.embed_tokens");
        impl_->mtp_final_norm_addr =
            impl_->store.get("language_model.mtp.model.norm.weight").gpu_address;

        impl_->mtp_layers.resize(4);
        for (uint32_t l = 0; l < 4u; ++l) {
            auto& ml = impl_->mtp_layers[l];
            ml.is_full = (l == 3u);
            ml.head_dim = ml.is_full ? impl_->cfg.global_head_dim : impl_->cfg.head_dim;
            ml.n_kv_heads =
                ml.is_full ? impl_->cfg.num_global_key_value_heads : impl_->cfg.num_key_value_heads;

            std::string lp = "language_model.mtp.model.layers." + std::to_string(l);
            ml.input_norm_addr = impl_->store.get(lp + ".input_layernorm.weight").gpu_address;
            ml.post_attn_norm_addr =
                impl_->store.get(lp + ".post_attention_layernorm.weight").gpu_address;
            ml.pre_ffn_norm_addr =
                impl_->store.get(lp + ".pre_feedforward_layernorm.weight").gpu_address;
            ml.post_ffn_norm_addr =
                impl_->store.get(lp + ".post_feedforward_layernorm.weight").gpu_address;
            ml.q_norm_addr = impl_->store.get(lp + ".self_attn.q_norm.weight").gpu_address;
            ml.layer_scalar_addr = impl_->store.get(lp + ".layer_scalar").gpu_address;

            ml.q_proj = bind_qlinear(impl_->store, lp + ".self_attn.q_proj");
            ml.o_proj = bind_qlinear(impl_->store, lp + ".self_attn.o_proj");
            ml.gate_proj = bind_qlinear(impl_->store, lp + ".mlp.gate_proj");
            ml.up_proj = bind_qlinear(impl_->store, lp + ".mlp.up_proj");
            ml.down_proj = bind_qlinear(impl_->store, lp + ".mlp.down_proj");
        }

        // Register newly allocated MTP arena in our Metal 4 Residency Set
        for (size_t i = arenas_before; i < impl_->store.arenas().size(); ++i) {
            [impl_->residency_set addAllocation:impl_->store.arenas()[i].buffer];
        }
        [impl_->residency_set commit];
        impl_->mtp_loaded = true;
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool M5Gemma4Engine::has_mtp() const { return impl_->mtp_loaded; }
void M5Gemma4Engine::reset_kv_cache() { impl_->pos = 0; }

void M5Gemma4Engine::rewind_kv_cache(uint32_t new_pos) {
    if (new_pos > impl_->pos) {
        throw std::out_of_range("KV cache rewind target exceeds current_pos()");
    }
    impl_->pos = new_pos;
}

int32_t M5Gemma4Engine::forward(const std::vector<int32_t>& tokens,
                                bool need_logits,
                                StepTiming* timing,
                                const std::vector<MediaInput>* media_inputs) {
    if (tokens.empty()) throw std::runtime_error("Empty token batch");
    if (tokens.size() > impl_->max_batch_tokens) throw std::runtime_error("Batch exceeds max_batch_tokens");
    if (tokens.size() > impl_->cfg.max_seq_len - impl_->pos) throw std::runtime_error("Exceeds max_seq_len");
    const auto T = static_cast<uint32_t>(tokens.size());
    if (impl_->pos != 0) {
        const int32_t token = forward_once(tokens, need_logits, timing, media_inputs);
        impl_->pos += T;
        return token;
    }

    const auto start = std::chrono::steady_clock::now();
    int32_t token;
    try {
        token = forward_once(tokens, need_logits, timing, media_inputs);
        impl_->check_prefill_result(token, T);
    } catch (const InvalidPrefillResult& first) {
        std::fprintf(stderr, "Prefill discarded (%s). Retrying once from position 0.\n", first.what());
        impl_->renew_command_storage();
        if (impl_->profile_heap) {
            impl_->profile_timestamp_index = 0;
            impl_->profile_ranges.clear();
        }
        if (timing && timing->media_item_encode_ms) timing->media_item_encode_ms->clear();
        const double recovery_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        token = forward_once(tokens, need_logits, timing, media_inputs, true);
        impl_->check_prefill_result(token, T);
        if (timing) {
            timing->prefill_retries = 1;
            timing->prefill_recovery_ms = recovery_ms;
            timing->wall_ms += recovery_ms;
        }
    }
    impl_->pos += T;
    return token;
}

int32_t M5Gemma4Engine::forward_once(const std::vector<int32_t>& tokens,
                                     bool need_logits,
                                     StepTiming* timing,
                                     const std::vector<MediaInput>* media_inputs,
                                     bool explicit_residency) {
    const auto T = static_cast<uint32_t>(tokens.size());
    std::vector<uint32_t> media_positions;
    std::vector<uint32_t> media_attention_ends;
    bool has_image_input = false;
    std::chrono::steady_clock::time_point media_prepare_start;
    if (media_inputs && !media_inputs->empty()) {
        media_prepare_start = std::chrono::steady_clock::now();
        if (!impl_->media_enabled) throw std::runtime_error("Media weights were not loaded");
        uint32_t expected = 0;
        for (const auto& media : *media_inputs) {
            if (media.token_count == 0) throw std::runtime_error("Media attachment produced no soft tokens");
            expected += media.token_count;
        }
        media_positions.reserve(expected);
        size_t input_index = 0;
        uint32_t input_offset = 0;
        for (uint32_t i = 0; i < T; ++i) {
            int32_t tok = tokens[i];
            if (tok == 258880 || tok == 258881) {
                while (input_index < media_inputs->size() &&
                       input_offset >= (*media_inputs)[input_index].token_count) {
                    ++input_index;
                    input_offset = 0;
                }
                if (input_index >= media_inputs->size())
                    throw std::runtime_error("Prompt contains more media soft tokens than attachments");
                const auto& in = (*media_inputs)[input_index];
                int32_t wanted = (in.kind == MediaKind::Image) ? 258880 : 258881;
                if (tok != wanted) throw std::runtime_error("Prompt media order does not match attachment order");
                media_positions.push_back(i);
                ++input_offset;
            }
        }
        if (media_positions.size() != expected)
            throw std::runtime_error("Prompt media soft-token count does not match media encoder output");
        size_t all_values = 0;
        uint32_t max_media_count = 0;
        uint32_t max_vision_count = 0;
        for (const auto& media : *media_inputs) {
            all_values += media.values.size();
            max_media_count = std::max(max_media_count, media.token_count);
            if (media.kind == MediaKind::Image) max_vision_count = std::max(max_vision_count, media.token_count);
        }
        impl_->ensure_media_buffer(impl_->media_positions_buf, size_t(expected) * sizeof(uint32_t), "media_positions");
        impl_->ensure_media_buffer(impl_->media_embed_buf, size_t(expected) * impl_->cfg.hidden_size * sizeof(float), "media_embeddings");
        impl_->ensure_media_buffer(impl_->media_values_buf, all_values * sizeof(float), "media_values");
        impl_->ensure_media_buffer(impl_->media_stage0_buf,
            std::max(size_t(max_vision_count) * 6912u, size_t(max_media_count) * 640u) * sizeof(float), "media_stage0");
        if (max_vision_count != 0) {
            impl_->ensure_media_buffer(impl_->media_stage1_buf, size_t(max_vision_count) * 3840u * sizeof(float), "media_stage1");
            impl_->ensure_media_buffer(impl_->media_stage2_buf, size_t(max_vision_count) * 3840u * sizeof(float), "media_stage2");
        }
        std::memcpy(impl_->media_positions_buf.contents, media_positions.data(), media_positions.size() * sizeof(uint32_t));
        media_attention_ends.resize(T);
        for (uint32_t i = 0; i < T; ++i) media_attention_ends[i] = impl_->pos + i;
        size_t pidx = 0;
        for (const auto& media : *media_inputs) {
            if (media.kind == MediaKind::Image) {
                has_image_input = true;
                if (media.token_count == 0) continue;
                uint32_t last_pos = impl_->pos + media_positions[pidx + media.token_count - 1u];
                for (uint32_t i = 0; i < media.token_count; ++i)
                    media_attention_ends[media_positions[pidx + i]] = last_pos;
            }
            pidx += media.token_count;
        }
        if (has_image_input) {
            impl_->ensure_media_buffer(impl_->media_attention_end_buf,
                                       media_attention_ends.size() * sizeof(uint32_t),
                                       "media_attention_end");
            std::memcpy(impl_->media_attention_end_buf.contents, media_attention_ends.data(),
                        media_attention_ends.size() * sizeof(uint32_t));
        }
    }

    double image_encode_ms = 0.0;
    double audio_encode_ms = 0.0;
    if (media_inputs && !media_inputs->empty()) {
        if (timing) {
            timing->media_prepare_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - media_prepare_start).count();
        }
        uint32_t output_start = 0;
        size_t values_start = 0;
        for (const auto& media : *media_inputs) {
            auto encode_t0 = std::chrono::steady_clock::now();
            @autoreleasepool {
                impl_->params_offset = 0;
                [impl_->allocator reset];
                [impl_->cmd_buf beginCommandBufferWithAllocator:impl_->allocator];
                if (explicit_residency) [impl_->cmd_buf useResidencySet:impl_->residency_set];
                id<MTL4ComputeCommandEncoder> media_enc = [impl_->cmd_buf computeCommandEncoder];
                impl_->encode_media(media_enc, media, output_start, values_start);
                [media_enc endEncoding];
                [impl_->cmd_buf endCommandBuffer];
                impl_->submit_and_wait("Media projection", true);
            }
            auto encode_t1 = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double, std::milli>(encode_t1 - encode_t0).count();
            if (timing && timing->media_item_encode_ms) timing->media_item_encode_ms->push_back(elapsed);
            if (media.kind == MediaKind::Image) image_encode_ms += elapsed;
            else audio_encode_ms += elapsed;
            output_start += media.token_count;
            values_start += media.values.size();
        }
    }

    auto wall_t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        const auto& c = impl_->cfg;
        uint32_t start_pos = impl_->pos;
        impl_->params_offset = 0;

        std::memcpy(impl_->token_in_buf.contents, tokens.data(), T * sizeof(int32_t));
        if (start_pos == 0) *static_cast<int32_t*>(impl_->out_token_buf.contents) = -1;

        [impl_->allocator reset];
        [impl_->cmd_buf beginCommandBufferWithAllocator:impl_->allocator];
        if (explicit_residency) [impl_->cmd_buf useResidencySet:impl_->residency_set];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmd_buf computeCommandEncoder];

        if (impl_->profile_heap) {
            impl_->encode_backbone<true>(enc, T, start_pos);
        } else {
            impl_->encode_backbone(enc, T, start_pos,
                                   media_inputs ? &media_positions : nullptr,
                                   has_image_input ? impl_->media_attention_end_buf.gpuAddress : 0);
        }

        // Single LM Head on last token (T-1)
        uint64_t last_norm_addr =
            impl_->norm_buf.gpuAddress +
            static_cast<uint64_t>(T - 1u) * c.hidden_size * sizeof(float);
        uint32_t n_lm_blocks = (c.vocab_size + 7u) / 8u;
        {
            LMHeadParams lp {c.vocab_size, c.hidden_size, c.hidden_size / 64u,
                             c.final_logit_softcapping, need_logits ? 1u : 0u, 1u, n_lm_blocks, 0u};
            [impl_->arg_table setAddress:impl_->push_params(lp) atIndex:0];
            [impl_->arg_table setAddress:last_norm_addr atIndex:1];
            [impl_->arg_table setAddress:impl_->embed_tokens.w_addr atIndex:2];
            [impl_->arg_table setAddress:impl_->embed_tokens.s_addr atIndex:3];
            [impl_->arg_table setAddress:impl_->embed_tokens.b_addr atIndex:4];
            [impl_->arg_table setAddress:impl_->logits_buf.gpuAddress atIndex:5];
            [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:6];
            [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:7];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:impl_->pso_lm_head_q6];
            [enc dispatchThreadgroups:MTLSizeMake(n_lm_blocks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->barrier(enc);
        }
        {
            ArgmaxParams ap {n_lm_blocks, 0u, 1u, 0u};
            [impl_->arg_table setAddress:impl_->push_params(ap) atIndex:0];
            [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:1];
            [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:2];
            [impl_->arg_table setAddress:impl_->out_token_buf.gpuAddress atIndex:3];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:impl_->pso_argmax2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [impl_->cmd_buf endCommandBuffer];

        impl_->submit_and_wait(start_pos == 0 ? "Prefill" : "Decode", start_pos == 0);
    }

    auto wall_t1 = std::chrono::steady_clock::now();
    if (timing) {
        timing->wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        timing->prefill_retries = 0;
        timing->prefill_recovery_ms = 0.0;
        timing->image_encode_ms = image_encode_ms;
        timing->audio_encode_ms = audio_encode_ms;
        timing->drafted = 0;
        timing->accepted = 1;
    }
    return *reinterpret_cast<const int32_t*>(impl_->out_token_buf.contents);
}

void M5Gemma4Engine::speculative_step(int32_t last_tok,
                                      uint32_t src_hidden_idx,
                                      uint32_t draft_k,
                                      std::vector<int32_t>& accepted_out,
                                      uint32_t& next_hidden_idx,
                                      StepTiming* timing,
                                      std::span<const int32_t> external_drafts) {
    accepted_out.clear();
    const bool use_external = !external_drafts.empty();
    if ((!use_external && (!impl_->mtp_loaded || draft_k == 0)) || impl_->pos == 0) {
        int32_t nxt = forward({last_tok}, false, timing);
        accepted_out.push_back(nxt);
        next_hidden_idx = 0;
        return;
    }

    const size_t requested_k = use_external ? external_drafts.size() : draft_k;
    uint32_t max_drafts = use_external ? max_spec_batch() - 1u : Impl::kMaxMtpDraft;
    uint32_t max_k = static_cast<uint32_t>(std::min<size_t>(requested_k, max_drafts));
    if (impl_->pos + max_k + 1u > impl_->cfg.max_seq_len) {
        max_k = (impl_->cfg.max_seq_len > impl_->pos + 1u)
                    ? (impl_->cfg.max_seq_len - impl_->pos - 1u)
                    : 0u;
    }
    if (max_k == 0) {
        int32_t nxt = forward({last_tok}, false, timing);
        accepted_out.push_back(nxt);
        next_hidden_idx = 0;
        return;
    }

    auto wall_t0 = std::chrono::steady_clock::now();
    uint32_t T_verify = max_k + 1u;  // [last_tok, d_0, d_1, ..., d_{K-1}]
    const bool wide_verify = T_verify > Impl::kLegacySpecBatch;
    if (wide_verify) impl_->clear_verify_tail(T_verify);

    @autoreleasepool {
        const auto& c = impl_->cfg;
        uint32_t start_pos = impl_->pos;
        uint32_t pos_fixed = start_pos - 1u;
        impl_->params_offset = 0;

        // Seed the verification sequence; lookup drafts are provided by CPU.
        int32_t* token_inputs = reinterpret_cast<int32_t*>(impl_->token_in_buf.contents);
        token_inputs[0] = last_tok;
        if (use_external) {
            std::copy_n(external_drafts.begin(), max_k, token_inputs + 1);
        }

        [impl_->allocator reset];
        [impl_->cmd_buf beginCommandBufferWithAllocator:impl_->allocator];
        id<MTL4ComputeCommandEncoder> enc = [impl_->cmd_buf computeCommandEncoder];

        // ---- Phase A/B: MTP draft only when lookup did not supply a continuation. ----
        if (!use_external) {
            MtpConcatParams cp {0u, c.hidden_size, 0.0f, src_hidden_idx};
            [impl_->arg_table setAddress:impl_->push_params(cp) atIndex:0];
            [impl_->arg_table setAddress:impl_->norm_buf.gpuAddress atIndex:1];
            [impl_->arg_table setAddress:impl_->mtp_h_buf.gpuAddress atIndex:2];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:impl_->pso_mtp_copy_hidden];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->barrier(enc);
            for (uint32_t d = 0; d < max_k; ++d) {
                impl_->encode_mtp_draft_step(enc, d, pos_fixed);
            }
        }

        // ---- Phase C: Parallel 12B Backbone Verification on ALL (K + 1) tokens in ONE pass! ----
        impl_->encode_backbone(enc, T_verify, start_pos, nullptr, 0, wide_verify);

        // ---- Phase D: Batched Zero-Barrier Split-K SGMM LM Head + Argmax over ALL (K + 1) positions! ----
        uint32_t n_batch_blocks = (c.vocab_size + 7u) / 8u;
        {
            LMHeadParams lp {c.vocab_size, c.hidden_size, c.hidden_size / 64u,
                             c.final_logit_softcapping, 0u, T_verify, n_batch_blocks, 0u};
            [impl_->arg_table setAddress:impl_->push_params(lp) atIndex:0];
            [impl_->arg_table setAddress:impl_->norm_h_buf.gpuAddress atIndex:1];
            [impl_->arg_table setAddress:impl_->embed_tokens.w_addr atIndex:2];
            [impl_->arg_table setAddress:impl_->embed_tokens.s_addr atIndex:3];
            [impl_->arg_table setAddress:impl_->embed_tokens.b_addr atIndex:4];
            [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:5];
            [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:6];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:(wide_verify ? impl_->pso_lm_head_batch16_q6
                                                     : impl_->pso_lm_head_batch_q6)];
            [enc dispatchThreadgroups:MTLSizeMake(n_batch_blocks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            impl_->barrier(enc);
        }
        {
            ArgmaxParams ap {n_batch_blocks, 0u, T_verify, 0u};
            [impl_->arg_table setAddress:impl_->push_params(ap) atIndex:0];
            [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:1];
            [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:2];
            [impl_->arg_table setAddress:impl_->out_token_buf.gpuAddress atIndex:3];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:impl_->pso_argmax2];
            [enc dispatchThreadgroups:MTLSizeMake(T_verify, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [impl_->cmd_buf endCommandBuffer];

        // Single commit & wait for BOTH drafting AND verification!
        impl_->submit_and_wait("Speculative decode");

        // Exact greedy speculative verification & O(1) KV cache rollback!
        const int32_t* drafted = reinterpret_cast<const int32_t*>(impl_->token_in_buf.contents);
        const int32_t* verified = reinterpret_cast<const int32_t*>(impl_->out_token_buf.contents);

        uint32_t matched = 0;
        while (matched < max_k && verified[matched] == drafted[matched + 1u]) {
            accepted_out.push_back(verified[matched]);
            ++matched;
        }
        // Always append the verified correction (or bonus token when matched == max_k)!
        accepted_out.push_back(verified[matched]);

        // O(1) KV rollback: keep slots [start_pos .. start_pos + matched]
        impl_->pos = start_pos + matched + 1u;
        next_hidden_idx = matched;
    }

    auto wall_t1 = std::chrono::steady_clock::now();
    if (timing) {
        timing->wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        timing->drafted = max_k;
        timing->accepted = static_cast<uint32_t>(accepted_out.size());
    }
}

int32_t M5Gemma4Engine::sample(float temperature, float top_p, uint64_t& rng_state) const {
    if (temperature <= 0.0f) {
        return *reinterpret_cast<const int32_t*>(impl_->out_token_buf.contents);
    }
    const float* logits = reinterpret_cast<const float*>(impl_->logits_buf.contents);
    uint32_t V = impl_->cfg.vocab_size;

    constexpr size_t kTopK = 64;
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(kTopK + 1);
    float min_in_top = -1e30f;

    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[i];
        if (top.size() < kTopK || v > min_in_top) {
            top.emplace_back(v, static_cast<int32_t>(i));
            if (top.size() > kTopK) {
                std::nth_element(top.begin(), top.begin() + kTopK, top.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                top.resize(kTopK);
                min_in_top = std::min_element(top.begin(), top.end(),
                                              [](const auto& a, const auto& b) {
                                                  return a.first < b.first;
                                              })
                                 ->first;
            }
        }
    }
    std::sort(top.begin(), top.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    float max_l = top[0].first;
    std::vector<float> probs(top.size());
    float sum_p = 0.0f;
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((top[i].first - max_l) / temperature);
        sum_p += probs[i];
    }
    for (float& p : probs) p /= sum_p;

    float cum = 0.0f;
    size_t cutoff = probs.size();
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (cum >= top_p) { cutoff = i + 1; break; }
    }

    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    double u = static_cast<double>(rng_state * 0x2545F4914F6CDD1DULL) /
               static_cast<double>(UINT64_MAX);
    float target = static_cast<float>(u) * cum;

    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (acc >= target) return top[i].second;
    }
    return top[0].second;
}

std::vector<std::pair<int32_t, float>> M5Gemma4Engine::top_k_logits(size_t k) const {
    const float* logits = reinterpret_cast<const float*>(impl_->logits_buf.contents);
    uint32_t V = impl_->cfg.vocab_size;
    std::vector<std::pair<int32_t, float>> best;
    best.reserve(V);
    for (uint32_t i = 0; i < V; ++i) best.emplace_back(static_cast<int32_t>(i), logits[i]);
    std::partial_sort(best.begin(), best.begin() + std::min(k, best.size()), best.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
    best.resize(std::min(k, best.size()));
    return best;
}

void M5Gemma4Engine::profile_prefill(uint32_t T, bool metrics) {
    if (T == 0 || T > impl_->cfg.max_seq_len || T > impl_->max_batch_tokens)
        throw std::runtime_error("Prefill profile token count exceeds the configured capacity");
    MTL4CounterHeapDescriptor* desc = [[MTL4CounterHeapDescriptor alloc] init];
    desc.type = MTL4CounterHeapTypeTimestamp;
    desc.count = 2u + 9u * impl_->cfg.num_hidden_layers;
    NSError* error = nil;
    id<MTL4CounterHeap> heap = [impl_->device newCounterHeapWithDescriptor:desc error:&error];
    if (!heap) throw std::runtime_error("Failed to allocate Metal 4 timestamp heap");
    std::vector<int32_t> tokens(T, 42);
    impl_->profile_timestamp_index = 0;
    impl_->profile_ranges.clear();
    impl_->profile_heap = heap;
    reset_kv_cache();
    StepTiming timing;
    try {
        forward(tokens, false, &timing);
    } catch (...) {
        impl_->profile_heap = nil;
        throw;
    }
    impl_->profile_heap = nil;
    const NSUInteger used = impl_->profile_timestamp_index;
    NSData* data = [heap resolveCounterRange:NSMakeRange(0, used)];
    const uint64_t frequency = [impl_->device queryTimestampFrequency];
    if (!data || data.length < used * sizeof(MTL4TimestampHeapEntry) || frequency == 0)
        throw std::runtime_error("Failed to resolve Metal 4 prefill timestamps");
    const auto* entries = static_cast<const MTL4TimestampHeapEntry*>(data.bytes);
    double sums[3] = {0.0, 0.0, 0.0};
    const double ms_per_tick = 1000.0 / static_cast<double>(frequency);
    for (const auto& range : impl_->profile_ranges) {
        const auto start = entries[range.begin].timestamp;
        const auto end = entries[range.end].timestamp;
        if (end < start) throw std::runtime_error("Metal 4 returned nonmonotonic timestamps");
        sums[range.category] += static_cast<double>(end - start) * ms_per_tick;
    }
    const double backbone_gpu_ms = sums[2];
    const double other_gpu_ms = std::max(0.0, backbone_gpu_ms - sums[0] - sums[1]);
    std::printf("[GPU timestamp prefill] T=%u wall=%.3f ms (%.1f tok/s) | "
                "48L GPU: Matmuls=%.3f ms Attention=%.3f ms Other=%.3f ms Total=%.3f ms\n",
                T, timing.wall_ms, 1000.0 * T / timing.wall_ms,
                sums[0], sums[1], other_gpu_ms, backbone_gpu_ms);
    if (metrics && timing.prefill_retries != 0) {
        std::printf("[M5GEMMA4_METRICS] {\"type\":\"prefill_recovery\",\"prefill_retries\":%u,"
                    "\"prefill_recovery_ms\":%.6f}\n", timing.prefill_retries, timing.prefill_recovery_ms);
    }
    impl_->profile_ranges.clear();
}

void M5Gemma4Engine::profile_breakdown(uint32_t draft_k, uint32_t start_pos, bool metrics) {
    if (draft_k >= max_spec_batch() || start_pos == 0 ||
        start_pos >= impl_->cfg.max_seq_len || draft_k >= impl_->cfg.max_seq_len - start_pos)
        throw std::runtime_error("Decode profile exceeds the verification or KV capacity");
    @autoreleasepool {
        const auto& c = impl_->cfg;
        auto run_timed = [&](const char* label, auto&& encode_fn, int iters = 5) -> double {
            auto once = [&]() {
                impl_->params_offset = 0;
                [impl_->allocator reset];
                [impl_->cmd_buf beginCommandBufferWithAllocator:impl_->allocator];
                id<MTL4ComputeCommandEncoder> enc = [impl_->cmd_buf computeCommandEncoder];
                encode_fn(enc);
                [enc endEncoding];
                [impl_->cmd_buf endCommandBuffer];
                impl_->submit_and_wait("Decode profile");
            };
            once();  // warmup
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) once();
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            std::printf("  %-38s: %6.2f ms\n", label, ms);
            return ms;
        };

        // Set the synthetic KV length for the attention dispatches.
        impl_->pos = start_pos;
        uint32_t T = draft_k + 1u;
        const bool wide_verify = T > Impl::kLegacySpecBatch;
        if (wide_verify) impl_->clear_verify_tail(T);

        std::printf("\n=== GPU Breakdown: T=1 (Single Token) ===\n");
        double t1_qkv = run_timed("48L QKV proj (T=1)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                const auto& lr = impl_->layers[l];
                impl_->encode_linear(enc, lr.q_proj, impl_->norm_buf.gpuAddress, impl_->q_buf.gpuAddress, 1);
                impl_->encode_linear(enc, lr.k_proj, impl_->norm_buf.gpuAddress, impl_->k_buf.gpuAddress, 1);
                if (!(lr.is_full && c.attention_k_eq_v))
                    impl_->encode_linear(enc, lr.v_proj, impl_->norm_buf.gpuAddress, impl_->v_buf.gpuAddress, 1);
                impl_->barrier(enc);
            }
        });
        double t1_o = run_timed("48L O proj (T=1)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                impl_->encode_linear(enc, impl_->layers[l].o_proj, impl_->attn_out_buf.gpuAddress, impl_->o_out_buf.gpuAddress, 1);
                impl_->barrier(enc);
            }
        });
        double t1_geglu = run_timed("48L Fused Gate+Up+GeGLU (T=1)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                const auto& lr = impl_->layers[l];
                MatParams mp {lr.gate_proj.N, lr.gate_proj.K, 1u, lr.gate_proj.K / 64u};
                [impl_->arg_table setAddress:impl_->push_params(mp) atIndex:0];
                [impl_->arg_table setAddress:impl_->norm_buf.gpuAddress atIndex:1];
                [impl_->arg_table setAddress:lr.gate_proj.w_addr atIndex:2];
                [impl_->arg_table setAddress:lr.gate_proj.s_addr atIndex:3];
                [impl_->arg_table setAddress:lr.gate_proj.b_addr atIndex:4];
                [impl_->arg_table setAddress:lr.up_proj.w_addr atIndex:5];
                [impl_->arg_table setAddress:lr.up_proj.s_addr atIndex:6];
                [impl_->arg_table setAddress:lr.up_proj.b_addr atIndex:7];
                [impl_->arg_table setAddress:impl_->ffn_gate_buf.gpuAddress atIndex:8];
                [enc setArgumentTable:impl_->arg_table];
                [enc setComputePipelineState:(lr.gate_proj.bits == 8 ? impl_->pso_qmv_geglu_q8 : impl_->pso_qmv_geglu_q6)];
                [enc dispatchThreadgroups:MTLSizeMake((lr.gate_proj.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                impl_->barrier(enc);
            }
        });
        double t1_down = run_timed("48L Down proj (T=1)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                impl_->encode_linear(enc, impl_->layers[l].down_proj, impl_->ffn_gate_buf.gpuAddress, impl_->o_out_buf.gpuAddress, 1);
                impl_->barrier(enc);
            }
        });
        double t1_lm = run_timed("LM Head 262K (T=1)", [&](id<MTL4ComputeCommandEncoder> enc) {
            uint32_t n_lm = (c.vocab_size + 7u) / 8u;
            LMHeadParams lp {c.vocab_size, c.hidden_size, c.hidden_size / 64u, 30.0f, 0u, 1u, n_lm, 0u};
            [impl_->arg_table setAddress:impl_->push_params(lp) atIndex:0];
            [impl_->arg_table setAddress:impl_->norm_buf.gpuAddress atIndex:1];
            [impl_->arg_table setAddress:impl_->embed_tokens.w_addr atIndex:2];
            [impl_->arg_table setAddress:impl_->embed_tokens.s_addr atIndex:3];
            [impl_->arg_table setAddress:impl_->embed_tokens.b_addr atIndex:4];
            [impl_->arg_table setAddress:impl_->logits_buf.gpuAddress atIndex:5];
            [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:6];
            [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:7];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:impl_->pso_lm_head_q6];
            [enc dispatchThreadgroups:MTLSizeMake(n_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        double t1_full = run_timed("FULL 48L Backbone (T=1, no LM)", [&](id<MTL4ComputeCommandEncoder> enc) {
            impl_->encode_backbone(enc, 1, start_pos);
        });
        std::printf("  >> T=1 Matmuls sum=%.2f ms | Overhead (Attn+RoPE+Norms+Barriers)=%.2f ms\n",
                    t1_qkv + t1_o + t1_geglu + t1_down, t1_full - (t1_qkv + t1_o + t1_geglu + t1_down));
        (void)t1_lm;

        std::printf("\n=== GPU Breakdown: Speculative Step (K=%u, T=%u) ===\n", draft_k, T);
        double mtp_ms = 0.0;
        if (impl_->mtp_loaded) {
            mtp_ms = run_timed("Phase B: K x MTP Draft (4L + 4b Head)", [&](id<MTL4ComputeCommandEncoder> enc) {
                for (uint32_t d = 0; d < draft_k; ++d) impl_->encode_mtp_draft_step(enc, d, start_pos - 1u);
            });
            run_timed("  -> of which K x mtp_lm_head_q4 only", [&](id<MTL4ComputeCommandEncoder> enc) {
                uint32_t n_mtp = (c.vocab_size + 15u) / 16u;
                for (uint32_t d = 0; d < draft_k; ++d) {
                    LMHeadParams lp {c.vocab_size, impl_->mtp_hidden, impl_->mtp_hidden / 64u, 0.0f, 0u, 1u, n_mtp, 0u};
                    [impl_->arg_table setAddress:impl_->push_params(lp) atIndex:0];
                    [impl_->arg_table setAddress:impl_->mtp_norm_buf.gpuAddress atIndex:1];
                    [impl_->arg_table setAddress:impl_->mtp_lm_head.w_addr atIndex:2];
                    [impl_->arg_table setAddress:impl_->mtp_lm_head.s_addr atIndex:3];
                    [impl_->arg_table setAddress:impl_->mtp_lm_head.b_addr atIndex:4];
                    [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:5];
                    [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:6];
                    [enc setArgumentTable:impl_->arg_table];
                    [enc setComputePipelineState:impl_->pso_mtp_lm_head_q4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_mtp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->barrier(enc);
                }
            });
        }
        double tb_qkv = run_timed("Phase C: 48L QKV proj (SplitK-SGMM)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                const auto& lr = impl_->layers[l];
                impl_->encode_linear(enc, lr.q_proj, impl_->norm_h_buf.gpuAddress, impl_->q_buf.gpuAddress, T, false, wide_verify);
                impl_->encode_linear(enc, lr.k_proj, impl_->norm_h_buf.gpuAddress, impl_->k_buf.gpuAddress, T, false, wide_verify);
                if (!(lr.is_full && c.attention_k_eq_v))
                    impl_->encode_linear(enc, lr.v_proj, impl_->norm_h_buf.gpuAddress, impl_->v_buf.gpuAddress, T, false, wide_verify);
                impl_->barrier(enc);
            }
        });
        double tb_o = run_timed("Phase C: 48L O proj (SplitK-SGMM)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                impl_->encode_linear(enc, impl_->layers[l].o_proj, impl_->attn_h_buf.gpuAddress, impl_->o_out_buf.gpuAddress, T, false, wide_verify);
                impl_->barrier(enc);
            }
        });
        double tb_geglu = run_timed("Phase C: 48L Fused SplitK-GeGLU", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                const auto& lr = impl_->layers[l];
                MatParams mp {lr.gate_proj.N, lr.gate_proj.K, T, lr.gate_proj.K / 64u};
                [impl_->arg_table setAddress:impl_->push_params(mp) atIndex:0];
                [impl_->arg_table setAddress:impl_->norm_h_buf.gpuAddress atIndex:1];
                [impl_->arg_table setAddress:lr.gate_proj.w_addr atIndex:2];
                [impl_->arg_table setAddress:lr.gate_proj.s_addr atIndex:3];
                [impl_->arg_table setAddress:lr.gate_proj.b_addr atIndex:4];
                [impl_->arg_table setAddress:lr.up_proj.w_addr atIndex:5];
                [impl_->arg_table setAddress:lr.up_proj.s_addr atIndex:6];
                [impl_->arg_table setAddress:lr.up_proj.b_addr atIndex:7];
                [impl_->arg_table setAddress:impl_->ffn_h_buf.gpuAddress atIndex:8];
                [enc setArgumentTable:impl_->arg_table];
                [enc setComputePipelineState:impl_->geglu_verify_pipeline(lr.gate_proj.bits, wide_verify)];
                [enc dispatchThreadgroups:MTLSizeMake((lr.gate_proj.N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                impl_->barrier(enc);
            }
        });
        double tb_down = run_timed("Phase C: 48L Down proj (SplitK-SGMM)", [&](id<MTL4ComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < 48; ++l) {
                impl_->encode_linear(enc, impl_->layers[l].down_proj, impl_->ffn_h_buf.gpuAddress, impl_->o_out_buf.gpuAddress, T, false, wide_verify);
                impl_->barrier(enc);
            }
        });
        double tb_full = run_timed("Phase C: FULL 48L Backbone (SplitK)", [&](id<MTL4ComputeCommandEncoder> enc) {
            impl_->encode_backbone(enc, T, start_pos, nullptr, 0, wide_verify);
        });
        double tb_lm = run_timed("Phase D: Batched SplitK-SGMM LM Head", [&](id<MTL4ComputeCommandEncoder> enc) {
            uint32_t nb = (c.vocab_size + 7u) / 8u;
            LMHeadParams lp {c.vocab_size, c.hidden_size, c.hidden_size / 64u, 30.0f, 0u, T, nb, 0u};
            [impl_->arg_table setAddress:impl_->push_params(lp) atIndex:0];
            [impl_->arg_table setAddress:impl_->norm_h_buf.gpuAddress atIndex:1];
            [impl_->arg_table setAddress:impl_->embed_tokens.w_addr atIndex:2];
            [impl_->arg_table setAddress:impl_->embed_tokens.s_addr atIndex:3];
            [impl_->arg_table setAddress:impl_->embed_tokens.b_addr atIndex:4];
            [impl_->arg_table setAddress:impl_->block_max_val.gpuAddress atIndex:5];
            [impl_->arg_table setAddress:impl_->block_max_idx.gpuAddress atIndex:6];
            [enc setArgumentTable:impl_->arg_table];
            [enc setComputePipelineState:(wide_verify ? impl_->pso_lm_head_batch16_q6
                                                        : impl_->pso_lm_head_batch_q6)];
            [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        double total = mtp_ms + tb_full + tb_lm;
        std::printf("  >> T=%u Matmuls=%.2f ms | Attn+RoPE+Norms+Barriers=%.2f ms | TOTAL=%.2f ms\n",
                    T, tb_qkv + tb_o + tb_geglu + tb_down,
                    tb_full - (tb_qkv + tb_o + tb_geglu + tb_down), total);
        if (metrics) {
            auto packed_bytes = [](const QLinearRef& projection) -> unsigned long long {
                const auto elements = static_cast<unsigned long long>(projection.N) * projection.K;
                return elements * projection.bits / 8 + elements / 64 * 4;
            };
            unsigned long long qkv = 0, o = 0, gate_up = 0, down = 0;
            for (const auto& layer : impl_->layers) {
                qkv += packed_bytes(layer.q_proj) + packed_bytes(layer.k_proj);
                if (!(layer.is_full && c.attention_k_eq_v)) qkv += packed_bytes(layer.v_proj);
                o += packed_bytes(layer.o_proj);
                gate_up += packed_bytes(layer.gate_proj) + packed_bytes(layer.up_proj);
                down += packed_bytes(layer.down_proj);
            }
            std::printf("[M5GEMMA4_METRICS] {\"type\":\"profile\",\"qkv_bytes\":%llu,\"o_bytes\":%llu,"
                        "\"gate_up_bytes\":%llu,\"down_bytes\":%llu,\"lm_head_bytes\":%llu}\n",
                        qkv, o, gate_up, down, packed_bytes(impl_->embed_tokens));
        }
        impl_->pos = 0;
    }
}

const Gemma4Config& M5Gemma4Engine::config() const { return impl_->cfg; }

std::string M5Gemma4Engine::device_summary() const {
    if (!impl_->device) return "None";
    std::string name = [[impl_->device name] UTF8String];
    uint64_t rec_gb = impl_->device.recommendedMaxWorkingSetSize / (1024ull * 1024ull * 1024ull);
    return name + " (Metal 4.1 + NAX MPP, MaxWorkingSet=" + std::to_string(rec_gb) + " GiB)";
}

uint64_t M5Gemma4Engine::total_kv_bytes() const { return impl_->total_kv_bytes; }
uint64_t M5Gemma4Engine::total_weight_bytes() const { return impl_->store.total_loaded_bytes(); }
uint64_t M5Gemma4Engine::mtp_weight_bytes() const { return impl_->store.mtp_loaded_bytes(); }
uint32_t M5Gemma4Engine::current_pos() const { return impl_->pos; }
uint32_t M5Gemma4Engine::max_spec_batch() const { return impl_->spec_batch_limit; }

}  // namespace m5gemma
