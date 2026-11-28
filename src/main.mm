#include "engine.hpp"
#include "media.hpp"
#include "roofline.hpp"
#include "tokenizer.hpp"

#include <mach-o/dyld.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr auto kVersion = "m5gemma4 v9 (Metal 4.1)";
constexpr auto kModelURL = "https://huggingface.co/Jundot/gemma-4-12B-it-oQ6e-mtp";

std::optional<fs::path> env_path(const char* name) {
    const char* value = std::getenv(name);
    return value && *value ? std::optional<fs::path>(value) : std::nullopt;
}

fs::path executable_dir() {
    std::vector<char> executable(1024);
    auto size = static_cast<uint32_t>(executable.size());
    if (_NSGetExecutablePath(executable.data(), &size) != 0) {
        executable.resize(size);
        if (_NSGetExecutablePath(executable.data(), &size) != 0) return ".";
    }
    const fs::path path(executable.data());
    std::error_code error;
    const auto resolved = fs::canonical(path, error);
    return (error ? path : resolved).parent_path();
}

bool regular_file(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

bool model_directory(const fs::path& path) {
    return !path.empty() && regular_file(path / "config.json") &&
           regular_file(path / "tokenizer.json") &&
           (regular_file(path / "model.safetensors.index.json") ||
            regular_file(path / "model.safetensors"));
}

template <typename Predicate>
fs::path first_path(std::initializer_list<fs::path> paths, Predicate matches) {
    const auto found = std::find_if(paths.begin(), paths.end(), matches);
    return found == paths.end() ? fs::path{} : *found;
}

void print_json_string(std::string_view value) {
    std::putchar('"');
    for (const unsigned char ch : value) {
        if (ch == '\\' || ch == '"') std::printf("\\%c", ch);
        else if (ch < 0x20) std::printf("\\u%04x", ch);
        else std::putchar(ch);
    }
    std::putchar('"');
}

class NgramHistory {
public:
    NgramHistory(const m5gemma::Gemma4Tokenizer& tokenizer, std::span<const int32_t> prompt,
                 size_t output_capacity) : tokenizer_(tokenizer) {
        tokens_.reserve(prompt.size() + output_capacity);
        text_.reserve(prompt.size() + output_capacity);
        for (int32_t token : prompt) append(token);
    }

    void append(int32_t token) {
        const bool text = !tokenizer_.is_special(token);
        tokens_.push_back(token);
        text_.push_back(text);
        text_tail_ = text ? text_tail_ + 1u : 0u;
        if (text_tail_ >= kContext) {
            const size_t start = tokens_.size() - kContext;
            index_[hash_at(start)].push_back(start);
        }
    }

    std::span<const int32_t> draft(size_t width) const {
        if (width < 2u || text_tail_ < kContext || tokens_.size() < 2u * kContext + width) return {};
        const size_t suffix = tokens_.size() - kContext;
        const auto it = index_.find(hash_at(suffix));
        if (it == index_.end()) return {};
        const auto& positions = it->second;
        const size_t latest_start = suffix - kContext - width;
        auto pos = std::upper_bound(positions.begin(), positions.end(), latest_start);
        const std::span<const int32_t> tokens(tokens_);
        const std::span<const uint8_t> text(text_);
        while (pos != positions.begin()) {
            const size_t start = *--pos;
            const auto context = tokens.subspan(start, kContext);
            if (!std::equal(context.begin(), context.end(), tokens.subspan(suffix).begin())) continue;
            const size_t next = start + kContext;
            const auto continuation = text.subspan(next, width);
            if (std::all_of(continuation.begin(), continuation.end(), [](uint8_t value) { return value != 0; }))
                return tokens.subspan(next, width);
        }
        return {};
    }

private:
    // Index the full confirmed context, including the proposed short N-gram.
    static constexpr size_t kContext = 12;

    uint64_t hash_at(size_t start) const {
        uint64_t hash = 14695981039346656037ULL;
        for (int32_t token : std::span<const int32_t>(tokens_).subspan(start, kContext)) {
            hash ^= static_cast<uint32_t>(token);
            hash *= 1099511628211ULL;
        }
        return hash;
    }

    const m5gemma::Gemma4Tokenizer& tokenizer_;
    std::vector<int32_t> tokens_;
    std::vector<uint8_t> text_;
    size_t text_tail_ = 0;
    std::unordered_map<uint64_t, std::vector<size_t>> index_;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "m5gemma4 v9 — Pure Metal 4.1 + NAX128 + NAX-FlashAttn + Native MTP Gemma 4 12B Engine\n\n"
                 "Usage: %s [options]\n"
                 "  --version           Print the engine version\n"
                 "  --model <dir>       Model directory (or M5GEMMA4_MODEL_DIR)\n"
                 "  --mtp <path>        Draft weights (or M5GEMMA4_MTP_PATH)\n"
                 "  --no-mtp            Disable MTP speculative decoding\n"
                 "  --no-ngram          Disable prompt/context N-gram lookup speculation\n"
                 "  --no-tree           Use linear MTP drafts (default)\n"
                 "  --draft-k <n>       MTP draft tokens per step (1..7, 0 = adaptive 3..7, default: 0)\n"
                 "  --mtp-q4            Quantize all 4 MTP layers to 4-bit too (220 MiB drafter)\n"
                 "  --shader <path>     Metal source file (or M5GEMMA4_SHADER_PATH)\n"
                 "  --prompt <text>     User prompt text\n"
                 "  --image <path>      Add an image attachment (repeatable; CLI order is preserved)\n"
                 "  --audio <path>      Add an audio attachment (repeatable; CLI order is preserved)\n"
                 "  --max-tokens <n>    Max generated tokens (default: 128)\n"
                 "  --max-seq <n>       Max sequence length (default: 4096)\n"
                 "  --temp <f>          Temperature (0 = greedy + MTP enabled, default: 0.0)\n"
                 "  --top-p <f>         Top-p sampling (default: 0.95)\n"
                 "  --think             Enable Gemma 4 thinking mode\n"
                 "  --profile           Run per-kernel GPU timing breakdown\n"
                 "  --profile-pos <n>   Synthetic KV position for --profile (default: 64)\n"
                 "  --profile-prefill <n>  Measure GPU prefill stages for n tokens\n"
                 "  --roofline          Measure GPU DRAM and NAX throughput without loading weights\n"
                 "  --bench             Compare baseline and speculative decode on three prompts by token ID\n"
                 "  --metrics           Emit JSON measurements and generated token IDs\n",
                 prog);
}

}  // namespace

int main(int argc, char** argv) {
    auto model_option = env_path("M5GEMMA4_MODEL_DIR");
    auto mtp_option = env_path("M5GEMMA4_MTP_PATH");
    auto shader_option = env_path("M5GEMMA4_SHADER_PATH");
    std::string prompt = "日本の首都はどこですか？一文で答えてください。";
    struct MediaPath { m5gemma::MediaKind kind; std::string path; };
    std::vector<MediaPath> media_paths;
    int max_tokens = 128;
    bool prompt_given = false;
    uint32_t max_seq = 4096;
    uint32_t draft_k = 0;  // 0 = adaptive speculative depth (3..7)!
    float temp = 0.0f;
    float top_p = 0.95f;
    bool use_mtp = true;
    bool use_ngram = true;
    bool mtp_layers_4bit = false;
    bool enable_thinking = false;
    bool run_bench = false;
    bool run_profile = false;
    bool run_roofline = false;
    bool metrics = false;
    uint32_t profile_pos = 64;
    uint32_t profile_prefill_t = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_option = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_option = argv[++i];
        else if (a == "--no-mtp") use_mtp = false;
        else if (a == "--no-ngram") use_ngram = false;
        else if (a == "--no-tree") continue;
        else if (a == "--tree") {
            std::fprintf(stderr, "This build uses linear MTP; tree verification is unavailable\n");
            return 2;
        }
        else if (a == "--mtp-q4") mtp_layers_4bit = true;
        else if (a == "--draft-k" && i + 1 < argc) draft_k = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--shader" && i + 1 < argc) shader_option = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) { prompt = argv[++i]; prompt_given = true; }
        else if (a == "--image" && i + 1 < argc) media_paths.push_back({m5gemma::MediaKind::Image, argv[++i]});
        else if (a == "--audio" && i + 1 < argc) media_paths.push_back({m5gemma::MediaKind::Audio, argv[++i]});
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) {
            char* end = nullptr;
            long value = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || value < 1 ||
                static_cast<unsigned long>(value) > std::numeric_limits<uint32_t>::max()) {
                std::fprintf(stderr, "--max-seq must be a positive 32-bit integer within the model limit\n");
                return 2;
            }
            max_seq = static_cast<uint32_t>(value);
        }
        else if (a == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::strtof(argv[++i], nullptr);
        else if (a == "--think") enable_thinking = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--profile") run_profile = true;
        else if (a == "--roofline") run_roofline = true;
        else if (a == "--metrics") metrics = true;
        else if (a == "--version") { std::puts(kVersion); return 0; }
        else if ((a == "--profile-prefill" || a == "--profile-pos") && i + 1 < argc) {
            std::string_view value = argv[++i];
            auto& target = a == "--profile-pos" ? profile_pos : profile_prefill_t;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), target);
            if (error != std::errc{} || end != value.data() + value.size() || target == 0) {
                std::fprintf(stderr, "%s requires a positive integer\n", a.c_str());
                return 2;
            }
        }
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else {
            std::fprintf(stderr, "Invalid or incomplete option: %s\n", a.c_str());
            return 2;
        }
    }

    if (run_roofline) return m5gemma::run_roofline();

    const bool profiling = run_profile || profile_prefill_t != 0;
    const fs::path exe = executable_dir();
    const fs::path model_dir = model_option ? *model_option : first_path(
        {"./model", "./weights", ".", exe / "model", exe / "weights", exe}, model_directory);
    if (!model_directory(model_dir)) {
        std::fprintf(stderr, "No compatible model directory found%s%s\n"
                     "Acquire the model at %s\n"
                     "  hf download Jundot/gemma-4-12B-it-oQ6e-mtp --local-dir ./model\n"
                     "Example: ./m5gemma4 --model ./model --no-mtp --prompt \"Hello\"\n",
                     model_option ? ": " : "", model_option ? model_option->c_str() : "",
                     kModelURL);
        return 2;
    }

    const fs::path shader_path = shader_option ? *shader_option : first_path(
        {"src/gemma4_kernels.metal", "gemma4_kernels.metal", exe / "src/gemma4_kernels.metal",
         exe / "gemma4_kernels.metal"}, regular_file);
    if (!regular_file(shader_path)) {
        std::fprintf(stderr, "Metal shader not found. Set --shader or M5GEMMA4_SHADER_PATH.\n");
        return 2;
    }
    const fs::path mtp_path = mtp_option ? *mtp_option : first_path(
        {model_dir / "model-mtp.safetensors", "weights/model-mtp.safetensors",
         exe / "weights/model-mtp.safetensors", exe / "model-mtp.safetensors"}, regular_file);
    if (use_mtp && profile_prefill_t == 0 && mtp_option && !regular_file(mtp_path)) {
        std::fprintf(stderr, "MTP weights not found: %s\n", mtp_path.c_str());
        return 2;
    }
    if (run_bench && use_mtp && !regular_file(mtp_path)) {
        std::fprintf(stderr, "The --bench token-ID comparison needs MTP weights. Set --mtp or M5GEMMA4_MTP_PATH, "
                             "or specify --no-mtp for a baseline-only run.\n");
        return 2;
    }

    try {
        if (profile_prefill_t > max_seq) throw std::runtime_error("--profile-prefill exceeds --max-seq");
        if (!media_paths.empty() && (run_bench || profiling)) {
            throw std::runtime_error("Benchmarks and profiling cannot be combined with media attachments");
        }
        auto tok_t0 = std::chrono::steady_clock::now();
        m5gemma::Gemma4Tokenizer tokenizer;
        tokenizer.load(model_dir / "tokenizer.json");
        auto tok_t1 = std::chrono::steady_clock::now();
        double tok_ms = std::chrono::duration<double, std::milli>(tok_t1 - tok_t0).count();

        auto media_t0 = std::chrono::steady_clock::now();
        std::vector<m5gemma::MediaInput> media_inputs;
        media_inputs.reserve(media_paths.size());
        std::vector<std::pair<bool, uint32_t>> media_runs;
        size_t image_soft_tokens = 0;
        size_t audio_soft_tokens = 0;
        double image_preproc_ms = 0.0;
        double audio_preproc_ms = 0.0;
        std::vector<double> media_item_preproc_ms;
        for (const auto& mp : media_paths) {
            if (!std::filesystem::is_regular_file(mp.path))
                throw std::runtime_error("Media file does not exist or is not a file: " + mp.path);
            auto preproc_t0 = std::chrono::steady_clock::now();
            auto input = mp.kind == m5gemma::MediaKind::Image
                ? m5gemma::load_image(mp.path) : m5gemma::load_audio(mp.path);
            auto preproc_t1 = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double, std::milli>(preproc_t1 - preproc_t0).count();
            if (metrics) media_item_preproc_ms.push_back(elapsed);
            if (mp.kind == m5gemma::MediaKind::Image) image_preproc_ms += elapsed;
            else audio_preproc_ms += elapsed;
            media_runs.emplace_back(mp.kind == m5gemma::MediaKind::Image, input.token_count);
            (mp.kind == m5gemma::MediaKind::Image ? image_soft_tokens : audio_soft_tokens) += input.token_count;
            media_inputs.push_back(std::move(input));
        }
        auto media_t1 = std::chrono::steady_clock::now();
        double media_preproc_ms = std::chrono::duration<double, std::milli>(media_t1 - media_t0).count();
        if (!media_paths.empty() && !prompt_given) prompt.clear();
        std::vector<int32_t> initial_prompt_ids;
        if (!run_bench && !profiling) {
            std::string initial_formatted = media_inputs.empty()
                ? tokenizer.format_chat_prompt(prompt, enable_thinking)
                : tokenizer.format_multimodal_chat_prompt(prompt, media_runs, enable_thinking);
            initial_prompt_ids = tokenizer.encode(initial_formatted);
            if (initial_prompt_ids.size() > max_seq)
                throw std::runtime_error("Prompt uses " + std::to_string(initial_prompt_ids.size()) +
                                         " tokens, exceeding --max-seq " + std::to_string(max_seq));
        }

        m5gemma::M5Gemma4Engine engine;
        m5gemma::LoadTiming load_timing;
        double load_ms = engine.load(model_dir, shader_path, max_seq, !media_inputs.empty(),
                                     static_cast<uint32_t>(std::max({2048ul, initial_prompt_ids.size(),
                                                                    static_cast<size_t>(profile_prefill_t)})),
                                     metrics ? &load_timing : nullptr);

        double mtp_ms = 0.0;
        if (use_mtp && profile_prefill_t == 0 && regular_file(mtp_path)) {
            mtp_ms = engine.load_mtp(mtp_path, mtp_layers_4bit);
        }

        std::printf("======================================================================\n");
        std::printf(" m5gemma4 v9 — Metal 4.1 + Split-K SGMM + NAX128 + NAX-FlashAttn + 4L MTP\n");
        std::printf("======================================================================\n");
        std::printf(" Device      : %s\n", engine.device_summary().c_str());
        std::printf(" Backbone    : %.2f GiB (64B-aligned Metal arena + MTLResidencySet)\n",
                    engine.total_weight_bytes() / (1024.0 * 1024.0 * 1024.0));
        if (engine.has_mtp()) {
            std::printf(" MTP Drafter : %.1f MiB (%s in %.1f ms, draft_k=%s)\n",
                        engine.mtp_weight_bytes() / (1024.0 * 1024.0),
                        mtp_layers_4bit ? "all 4-bit" : "4-bit head+MLP + 8-bit attn", mtp_ms,
                        draft_k == 0 ? "adaptive(3..7)" : std::to_string(draft_k).c_str());
        } else {
            std::printf(" MTP Drafter : disabled\n");
        }
        std::printf(" KV Cache    : %.1f MiB (BF16 linear, max_seq=%u, O(1) rollback)\n",
                    engine.total_kv_bytes() / (1024.0 * 1024.0), engine.config().max_seq_len);
        std::printf(" Load Time   : %.1f ms (Metal 4.1 compile + aligned load) | Tokenizer: %.1f ms\n",
                    load_ms, tok_ms);
        if (metrics) {
            std::printf("[M5GEMMA4_METRICS] {\"type\":\"load\",\"max_seq\":%u,"
                        "\"load_ms\":%.6f,\"tokenizer_ms\":%.6f,\"metal_compile_ms\":%.6f,"
                        "\"weight_load_ms\":%.6f,\"mtp_ms\":%.6f,\"mtp_loaded\":%s,"
                        "\"backbone_weight_bytes\":%llu,\"media_weight_bytes\":%llu,"
                        "\"mtp_weight_bytes\":%llu,\"kv_bytes\":%llu}\n",
                        max_seq, load_ms, tok_ms, load_timing.metal_compile_ms,
                        load_timing.weight_load_ms, mtp_ms, engine.has_mtp() ? "true" : "false",
                        static_cast<unsigned long long>(engine.total_weight_bytes() - load_timing.media_weight_bytes),
                        static_cast<unsigned long long>(load_timing.media_weight_bytes),
                        static_cast<unsigned long long>(engine.mtp_weight_bytes()),
                        static_cast<unsigned long long>(engine.total_kv_bytes()));
        }
        std::printf("----------------------------------------------------------------------\n");
        if (!media_inputs.empty()) {
            size_t image_count = 0, audio_count = 0;
            for (const auto& media : media_inputs) {
                if (media.kind == m5gemma::MediaKind::Image) {
                    ++image_count;
                } else {
                    ++audio_count;
                }
            }
            std::printf(" Media       : %zu image(s), %zu audio(s), %zu image + %zu audio soft tokens\n",
                        image_count, audio_count, image_soft_tokens, audio_soft_tokens);
            std::printf(" Media prep  : images %.1f ms, audio %.1f ms (%.1f ms total CPU)\n",
                        image_preproc_ms, audio_preproc_ms, media_preproc_ms);
        }

        auto run_gen = [&](const std::string& user_text, int gen_limit, bool mtp_mode,
                           bool print_stream, bool use_media = false,
                           std::vector<int32_t>* generated_ids_out = nullptr) {
            if (generated_ids_out) generated_ids_out->clear();
            engine.reset_kv_cache();
            std::string formatted = use_media
                ? tokenizer.format_multimodal_chat_prompt(user_text, media_runs, enable_thinking)
                : tokenizer.format_chat_prompt(user_text, enable_thinking);
            bool use_prepared_prompt = use_media || (!run_bench && !profiling && user_text == prompt);
            std::vector<int32_t> prompt_ids = use_prepared_prompt ? initial_prompt_ids : tokenizer.encode(formatted);
            if (prompt_ids.size() > max_seq)
                throw std::runtime_error("Prompt uses " + std::to_string(prompt_ids.size()) +
                                         " tokens, exceeding --max-seq " + std::to_string(max_seq));
            const int available_output = static_cast<int>(max_seq - prompt_ids.size() + 1u);
            gen_limit = std::min(gen_limit, available_output);

            m5gemma::StepTiming pf_t {};
            std::vector<double> media_item_encode_ms;
            if (metrics && use_media) pf_t.media_item_encode_ms = &media_item_encode_ms;
            int32_t first_tok = engine.forward(prompt_ids, temp > 0.0f, &pf_t,
                                               use_media ? &media_inputs : nullptr);
            uint64_t rng = 0x9E3779B97F4A7C15ULL;
            double sampling_ms = 0.0;
            auto sample = [&]() {
                if (!metrics) return engine.sample(temp, top_p, rng);
                const auto start = std::chrono::steady_clock::now();
                const auto token = engine.sample(temp, top_p, rng);
                sampling_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                return token;
            };
            if (temp > 0.0f) first_tok = sample();
            const double first_sample_ms = sampling_ms;

            if (print_stream) {
                std::printf(" [%s] Prompt (%zu tok): %s\n Output: ",
                            mtp_mode ? "MTP+NAX" : "Baseline", prompt_ids.size(),
                            user_text.size() > 90 ? (user_text.substr(0, 90) + "...").c_str()
                                                  : user_text.c_str());
                std::fflush(stdout);
            }

            std::vector<int32_t> generated;
            std::vector<int32_t> metric_ids;
            if (metrics && !generated_ids_out) generated_ids_out = &metric_ids;
            const bool speculate = mtp_mode && engine.has_mtp() && temp == 0.0f;
            std::optional<NgramHistory> ngram;
            if (speculate && use_ngram && gen_limit > 1 && !tokenizer.is_eos(first_tok))
                ngram.emplace(tokenizer, prompt_ids, static_cast<size_t>(gen_limit));
            uint32_t ngram_steps = 0u;
            uint32_t wide_lookup_steps = 0u;
            uint32_t ngram_drafted_tokens = 0u;
            uint32_t ngram_accepted_tokens = 0u;
            double ngram_lookup_ms = 0.0;
            double ngram_max_lookup_us = 0.0;
            double decode_wall_ms = 0.0;
            uint32_t total_steps = 0;
            uint32_t total_drafted = 0;
            uint32_t total_accepted = 0;

            auto emit = [&](int32_t tid) -> bool {
                if (generated_ids_out) generated_ids_out->push_back(tid);
                if (tokenizer.is_eos(tid)) return false;
                if (ngram) ngram->append(tid);
                generated.push_back(tid);
                if (print_stream) {
                    std::string piece = tokenizer.decode_token(tid);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
                return static_cast<int>(generated.size()) < gen_limit;
            };

            if (emit(first_tok)) {
                int32_t cur = first_tok;
                uint32_t hidden_idx = static_cast<uint32_t>(prompt_ids.size() - 1u);

                if (speculate) {
                    std::vector<int32_t> batch_acc;
                    uint32_t cur_k = (draft_k == 0u) ? 5u : draft_k;
                    const uint32_t lookup_limit = engine.max_spec_batch() - 1u;
                    bool previous_lookup_matched = false;
                    while (static_cast<int>(generated.size()) < gen_limit) {
                        uint32_t remain = static_cast<uint32_t>(gen_limit - generated.size());
                        uint32_t k = std::min(cur_k, remain > 1u ? remain - 1u : 1u);
                        m5gemma::StepTiming st {};
                        uint32_t next_hidx = 0;
                        std::span<const int32_t> ngram_draft;
                        if (ngram) {
                            const auto start = std::chrono::steady_clock::now();
                            if (lookup_limit > 7u && previous_lookup_matched &&
                                remain > lookup_limit && max_seq - engine.current_pos() > lookup_limit)
                                ngram_draft = ngram->draft(lookup_limit);
                            if (ngram_draft.empty()) ngram_draft = ngram->draft(std::min(k, 7u));
                            const double us = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - start).count();
                            ngram_lookup_ms += us / 1000.0;
                            ngram_max_lookup_us = std::max(ngram_max_lookup_us, us);
                        }
                        engine.speculative_step(cur, hidden_idx, k, batch_acc, next_hidx, &st, ngram_draft);
                        decode_wall_ms += st.wall_ms;
                        total_steps += 1;
                        total_drafted += st.drafted;
                        total_accepted += st.accepted;
                        hidden_idx = next_hidx;

                        previous_lookup_matched = !ngram_draft.empty() && st.drafted > 0u &&
                                                  st.accepted == st.drafted + 1u;
                        if (!ngram_draft.empty() && st.drafted > 0u) {
                            ++ngram_steps;
                            if (st.drafted > 7u) ++wide_lookup_steps;
                            ngram_drafted_tokens += st.drafted;
                            ngram_accepted_tokens += st.accepted - 1u;
                        }

                        if (ngram_draft.empty() && draft_k == 0u && st.drafted > 0u) {
                            uint32_t matched = st.accepted - 1u;
                            if (matched == st.drafted) cur_k = std::min<uint32_t>(cur_k + 2u, 7u);
                            else if (matched <= 1u) cur_k = std::max<uint32_t>(cur_k > 3u ? cur_k - 1u : 3u, 3u);
                            else cur_k = std::clamp<uint32_t>(matched + 2u, 3u, 7u);
                        }

                        bool keep_going = true;
                        for (int32_t tid : batch_acc) {
                            cur = tid;
                            if (!emit(tid)) { keep_going = false; break; }
                        }
                        if (!keep_going) break;
                    }
                } else {
                    while (static_cast<int>(generated.size()) < gen_limit) {
                        m5gemma::StepTiming dt {};
                        int32_t next_tok = engine.forward({cur}, temp > 0.0f, &dt);
                        if (temp > 0.0f) next_tok = sample();
                        decode_wall_ms += dt.wall_ms;
                        total_steps += 1;
                        total_accepted += 1;
                        cur = next_tok;
                        if (!emit(cur)) break;
                    }
                }
            }

            if (print_stream) std::printf("\n");

            if (use_media) {
                std::printf(" [Media timing] GPU image encode: %.1f ms (%zu tokens) | "
                            "audio encode: %.1f ms (%zu tokens) | Prompt: %zu tokens, prefill: %.1f ms\n",
                            pf_t.image_encode_ms, image_soft_tokens, pf_t.audio_encode_ms,
                            audio_soft_tokens, prompt_ids.size(), pf_t.wall_ms);
            }

            decode_wall_ms += ngram_lookup_ms;

            int decode_toks = std::max(0, static_cast<int>(generated.size()) - 1);
            double pf_tps = (pf_t.wall_ms > 0.0)
                                ? (static_cast<double>(prompt_ids.size()) / (pf_t.wall_ms / 1000.0))
                                : 0.0;
            double dec_tps = (decode_wall_ms > 0.0 && decode_toks > 0)
                                 ? (static_cast<double>(decode_toks) / (decode_wall_ms / 1000.0))
                                 : 0.0;

            if (speculate && total_steps > 0) {
                double avg_acc = static_cast<double>(total_accepted) / total_steps;
                double accept_rate =
                    (total_drafted > 0)
                        ? (100.0 * static_cast<double>(total_accepted - total_steps) / total_drafted)
                        : 0.0;
                std::printf(" [Stats] Prefill: %zu tok in %.1f ms (%.1f tok/s) | "
                            "Decode: %d tok in %.1f ms -> **%.2f tok/s** "
                            "(%u steps, avg %.2f tok/step, draft match %.1f%%)\n",
                            prompt_ids.size(), pf_t.wall_ms, pf_tps, decode_toks, decode_wall_ms,
                            dec_tps, total_steps, avg_acc, accept_rate);
                if (ngram) {
                    std::printf(" [Stats] N-gram steps: %u, %u/%u drafts accepted, "
                                "lookup %.3f ms total, %.2f µs max, %u wide steps\n",
                                ngram_steps, ngram_accepted_tokens, ngram_drafted_tokens,
                                ngram_lookup_ms, ngram_max_lookup_us, wide_lookup_steps);
                }
            } else {
                std::printf(" [Stats] Prefill: %zu tok in %.1f ms (%.1f tok/s) | "
                            "Decode: %d tok in %.1f ms -> %.2f tok/s\n",
                            prompt_ids.size(), pf_t.wall_ms, pf_tps, decode_toks, decode_wall_ms,
                            dec_tps);
            }
            if (metrics) {
                const double decode_sampling_ms = sampling_ms - first_sample_ms;
                const double decode_ms = decode_wall_ms + decode_sampling_ms;
                std::printf("[M5GEMMA4_METRICS] {\"type\":\"generation\",\"speculative\":%s,"
                            "\"prompt_tokens\":%zu,\"output_tokens\":%zu,\"decode_tokens\":%d,"
                            "\"prefill_ms\":%.6f,\"prefill_tps\":%.6f,\"first_sample_ms\":%.6f,"
                            "\"prefill_retries\":%u,\"prefill_recovery_ms\":%.6f,"
                            "\"decode_ms\":%.6f,\"decode_tps\":%.6f,\"decode_sampling_ms\":%.6f,"
                            "\"steps\":%u,\"accepted_tokens\":%u,\"drafted_tokens\":%u,"
                            "\"lookup_steps\":%u,\"wide_lookup_steps\":%u,\"lookup_ms\":%.6f,"
                            "\"lookup_accepted\":%u,\"lookup_drafted\":%u,"
                            "\"media_cpu_total_ms\":%.6f,\"media_gpu_prepare_ms\":%.6f,"
                            "\"token_ids\":[",
                            speculate ? "true" : "false", prompt_ids.size(), generated.size(), decode_toks,
                            pf_t.wall_ms, pf_tps, first_sample_ms, pf_t.prefill_retries, pf_t.prefill_recovery_ms, decode_ms,
                            decode_ms > 0 ? 1000.0 * decode_toks / decode_ms : 0.0, decode_sampling_ms,
                            total_steps, total_accepted, total_drafted,
                            ngram_steps, wide_lookup_steps, ngram_lookup_ms,
                            ngram_accepted_tokens, ngram_drafted_tokens,
                            use_media ? media_preproc_ms : 0.0, pf_t.media_prepare_ms);
                for (size_t i = 0; i < generated_ids_out->size(); ++i)
                    std::printf("%s%d", i ? "," : "", (*generated_ids_out)[i]);
                std::printf("],\"media\":[");
                for (size_t i = 0; use_media && i < media_inputs.size(); ++i) {
                    std::printf("%s{\"kind\":\"%s\",\"soft_tokens\":%u,\"cpu_ms\":%.6f,\"gpu_ms\":%.6f}",
                                i ? "," : "", media_inputs[i].kind == m5gemma::MediaKind::Image ? "image" : "audio",
                                media_inputs[i].token_count, media_item_preproc_ms[i], media_item_encode_ms[i]);
                }
                std::printf("],\"text\":");
                print_json_string(tokenizer.decode(generated));
                std::puts("}");
            }
        };

        if (profile_prefill_t != 0) {
            engine.profile_prefill(profile_prefill_t, metrics);
            return 0;
        }
        if (run_profile) {
            engine.profile_breakdown(draft_k == 0u ? 5u : draft_k, profile_pos, metrics);
            return 0;
        }
        if (run_bench) {
            bool bench_exact = true;
            auto run_case = [&](const char* title, const std::string& question, int limit) {
                std::printf("=== %s ===\n", title);
                std::vector<int32_t> baseline_ids;
                run_gen(question, limit, false, true, false, &baseline_ids);
                if (!engine.has_mtp()) return;
                std::vector<int32_t> speculative_ids;
                std::printf("\n");
                run_gen(question, limit, true, true, false, &speculative_ids);
                const bool match = baseline_ids == speculative_ids;
                bench_exact &= match;
                std::printf(" [Bit-Exactness Check] Baseline == MTP+NAX: %s\n\n",
                            match ? "PASS (100% IDENTICAL!)" : "DIFF (check MTP alignment)");
            };
            run_case("Test 1: Technical Japanese Generation (128 tokens)",
                     "Apple SiliconのユニファイドメモリとMetal 4におけるLLM推論最適化の要点を、技術的に詳しく解説してください。", 128);
            run_case("Test 2: Code Generation Benchmark (160 tokens)",
                     "C++20でスレッドセーフなリングバッファ（固定サイズ、push/pop対応）を簡潔に実装してください。", 160);
            std::string long_p = "以下の文章を要約してください。\n";
            for (int i = 0; i < 20; ++i) {
                long_p += "Apple M5 ProはユニファイドメモリとMetal 4のNeural Acceleratorを活用することで、"
                          "ローカル環境でも大規模言語モデルのプレフィルとデコードを高速に実行できます。";
            }
            run_case("Test 3: Long Context Prefill (781 tokens)", long_p, 96);
            if (!bench_exact) return 1;
        } else {
            run_gen(prompt, max_tokens, use_mtp && engine.has_mtp(), true, !media_inputs.empty());
        }

        std::printf("======================================================================\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
