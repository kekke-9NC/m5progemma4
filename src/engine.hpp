#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>
#include "media.hpp"

namespace m5gemma {

struct Gemma4Config {
    uint32_t hidden_size = 3840;
    uint32_t intermediate_size = 15360;
    uint32_t num_hidden_layers = 48;
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 8;
    uint32_t num_global_key_value_heads = 1;
    uint32_t head_dim = 256;
    uint32_t global_head_dim = 512;
    uint32_t vocab_size = 262144;
    uint32_t sliding_window = 1024;
    uint32_t max_seq_len = 4096;
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    float sliding_rope_theta = 10000.0f;
    float full_rope_theta = 1000000.0f;
    float full_partial_rotary_factor = 0.25f;
    bool attention_k_eq_v = true;
    std::vector<bool> is_full_layer;
};

struct StepTiming {
    double wall_ms = 0.0;
    double prefill_recovery_ms = 0.0;
    double image_encode_ms = 0.0;
    double audio_encode_ms = 0.0;
    double media_prepare_ms = 0.0;
    std::vector<double>* media_item_encode_ms = nullptr;
    uint32_t prefill_retries = 0;
    uint32_t drafted = 0;
    uint32_t accepted = 0;  // new tokens emitted in this step (1 .. draft_k + 1)
};

struct LoadTiming {
    double metal_compile_ms = 0.0;
    double weight_load_ms = 0.0;
    uint64_t media_weight_bytes = 0;
};

class M5Gemma4Engine {
public:
    M5Gemma4Engine();
    ~M5Gemma4Engine();

    M5Gemma4Engine(const M5Gemma4Engine&) = delete;
    M5Gemma4Engine& operator=(const M5Gemma4Engine&) = delete;

    // Loads backbone model, compiles Metal 4.1 + NAX shaders, allocates KV caches.
    double load(const std::string& model_dir,
                const std::string& shader_path,
                uint32_t max_seq_len = 4096,
                bool include_media = false,
                uint32_t prefill_capacity = 2048,
                LoadTiming* timing = nullptr);

    // Loads Gemma 4 4-layer MTP drafter (4-bit LM head; 8-bit or 4-bit 4L transformer).
    double load_mtp(const std::string& mtp_safetensors_path, bool layers_4bit = false);

    bool has_mtp() const;

    void reset_kv_cache();

    // Retains cached tokens [0, new_pos) in O(1). Throws std::out_of_range
    // if new_pos exceeds current_pos(). The next forward starts at new_pos.
    // Hidden states and logits are scratch outputs from previous calls.
    // When editing a bidirectional image span, rewind to its first soft token.
    void rewind_kv_cache(uint32_t new_pos);

    // Standard forward pass (Prefill with Metal 4 NAX matmul2d, or Decode T=1).
    // Returns greedy next token ID; last token's post-norm hidden state stays at norm_buf[tokens.size()-1].
    int32_t forward(const std::vector<int32_t>& tokens,
                    bool need_logits = false,
                    StepTiming* timing = nullptr,
                    const std::vector<MediaInput>* media_inputs = nullptr);

    // Drafts with MTP or uses the supplied continuation. One batch verifies the
    // draft and returns its accepted prefix plus a correction or bonus token.
    // last_tok is the first uncached token. Only MTP uses src_hidden_idx,
    // an index relative to the start of the current norm_buf scratch output.
    // It must select the last cached token's hidden state.
    // If that state is unavailable after rewinding to new_pos > 0, rewind one
    // more position to new_pos - 1 and replay the token at new_pos - 1 with
    // forward before using MTP.
    void speculative_step(int32_t last_tok,
                          uint32_t src_hidden_idx,
                          uint32_t draft_k,
                          std::vector<int32_t>& accepted_out,
                          uint32_t& next_hidden_idx,
                          StepTiming* timing = nullptr,
                          std::span<const int32_t> external_drafts = {});

    int32_t sample(float temperature, float top_p, uint64_t& rng_state) const;
    std::vector<std::pair<int32_t, float>> top_k_logits(size_t k) const;

    void profile_breakdown(uint32_t draft_k = 5, uint32_t start_pos = 64, bool metrics = false);
    void profile_prefill(uint32_t T, bool metrics = false);

    const Gemma4Config& config() const;
    std::string device_summary() const;
    uint64_t total_kv_bytes() const;
    uint64_t total_weight_bytes() const;
    uint64_t mtp_weight_bytes() const;
    uint32_t current_pos() const;
    uint32_t max_spec_batch() const;

private:
    int32_t forward_once(const std::vector<int32_t>& tokens, bool need_logits, StepTiming* timing,
                         const std::vector<MediaInput>* media_inputs, bool explicit_residency = false);

    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace m5gemma
