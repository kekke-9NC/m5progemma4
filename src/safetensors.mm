#include "safetensors.hpp"
#include "json_mini.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

namespace m5gemma {

namespace {

inline uint64_t align64(uint64_t v) {
    return (v + 63ull) & ~63ull;
}

bool is_mtp_tensor(std::string_view name) {
    return name.starts_with("language_model.mtp.");
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

}  // namespace

void SafetensorsStore::load_shard_aligned(const std::string& path, id<MTLDevice> device,
                                         bool include_media) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open safetensors shard: " + path);
    }

    struct stat st {};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("Failed to stat shard: " + path);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 8) {
        close(fd);
        throw std::runtime_error("Corrupt safetensors file: " + path);
    }

    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed for shard: " + path);
    }
    madvise(mapped, file_size, MADV_SEQUENTIAL);

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped, sizeof(uint64_t));
    if (8 + header_len > file_size) {
        munmap(mapped, file_size);
        close(fd);
        throw std::runtime_error("Corrupt safetensors header_len: " + path);
    }

    uint64_t data_base = 8 + header_len;
    std::string_view hdr_view(reinterpret_cast<const char*>(mapped) + 8,
                              static_cast<size_t>(header_len));
    JsonValue hdr = parse_json(hdr_view);

    struct CopyItem {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t src_off;
        uint64_t dst_off;
        uint64_t nbytes;
    };

    std::vector<CopyItem> items;
    items.reserve(hdr.as_object().size());
    uint64_t arena_size = 0;

    for (const auto& [name, val] : hdr.as_object()) {
        if (name == "__metadata__" || is_mtp_tensor(name)) continue;
        const bool is_text = name.rfind("language_model.", 0) == 0;
        const bool is_media = include_media &&
            (name.rfind("vision_embedder.", 0) == 0 ||
             name.rfind("embed_vision.", 0) == 0 ||
             name.rfind("embed_audio.", 0) == 0);
        if (!is_text && !is_media) continue;

        const auto& offs = val.at("data_offsets").as_array();
        uint64_t start = offs[0].as_uint();
        uint64_t end = offs[1].as_uint();
        uint64_t nbytes = end - start;

        CopyItem ci;
        ci.name = name;
        ci.dtype = val.at("dtype").as_string();
        for (const auto& dim : val.at("shape").as_array()) {
            ci.shape.push_back(dim.as_int());
        }
        ci.src_off = data_base + start;
        ci.dst_off = arena_size;
        ci.nbytes = nbytes;
        arena_size = align64(arena_size + nbytes);
        if (is_media) media_loaded_bytes_ += align64(nbytes);
        items.push_back(std::move(ci));
    }

    std::sort(items.begin(), items.end(),
              [](const CopyItem& a, const CopyItem& b) { return a.src_off < b.src_off; });

    if (arena_size == 0) {
        munmap(mapped, file_size);
        close(fd);
        return;
    }

    id<MTLBuffer> buf = [device newBufferWithLength:arena_size
                                            options:MTLResourceStorageModeShared];
    if (!buf) {
        munmap(mapped, file_size);
        close(fd);
        throw std::runtime_error("Failed to allocate aligned Metal weight arena for: " + path);
    }
    buf.label = [NSString stringWithUTF8String:path.c_str()];

    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(mapped);
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(buf.contents);

    constexpr unsigned kThreads = 8;
    std::atomic<size_t> next_idx {0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (unsigned t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= items.size()) break;
                const auto& ci = items[i];
                std::memcpy(dst_base + ci.dst_off, src_base + ci.src_off, ci.nbytes);
            }
        });
    }
    for (auto& w : workers) w.join();

    munmap(mapped, file_size);
    close(fd);

    uint64_t base_gpu = buf.gpuAddress;
    for (auto& ci : items) {
        TensorView tv;
        tv.buffer = buf;
        tv.offset = ci.dst_off;
        tv.gpu_address = base_gpu + ci.dst_off;
        tv.nbytes = ci.nbytes;
        tv.dtype = std::move(ci.dtype);
        tv.shape = std::move(ci.shape);
        tensors_.emplace(std::move(ci.name), std::move(tv));
    }

    arenas_.push_back({buf, arena_size});
    total_loaded_bytes_ += arena_size;
}

void SafetensorsStore::load_mtp_quantized_8bit(const std::string& mtp_path,
                                               id<MTLDevice> device,
                                               bool layers_4bit) {
    int fd = open(mtp_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open MTP safetensors: " + mtp_path);
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("Failed to stat MTP safetensors: " + mtp_path);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed for MTP safetensors");
    }
    madvise(mapped, file_size, MADV_SEQUENTIAL);

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped, sizeof(uint64_t));
    uint64_t data_base = 8 + header_len;
    std::string_view hdr_view(reinterpret_cast<const char*>(mapped) + 8,
                              static_cast<size_t>(header_len));
    JsonValue hdr = parse_json(hdr_view);

    struct MtpTask {
        std::string name;
        std::string prefix;  // without ".weight"
        int quant_bits = 0;  // 0 = raw BF16, 4 = 4-bit affine, 8 = 8-bit affine
        std::vector<int64_t> shape;
        uint64_t src_off = 0;
        uint64_t src_bytes = 0;
        uint64_t dst_w_off = 0;
        uint64_t dst_w_bytes = 0;
        uint64_t dst_s_off = 0;
        uint64_t dst_b_off = 0;
        uint64_t dst_sb_bytes = 0;
    };

    std::vector<MtpTask> tasks;
    uint64_t arena_size = 0;

    for (const auto& [name, val] : hdr.as_object()) {
        if (name == "__metadata__") continue;
        MtpTask t;
        t.name = name;
        for (const auto& d : val.at("shape").as_array()) t.shape.push_back(d.as_int());
        const auto& offs = val.at("data_offsets").as_array();
        t.src_off = data_base + offs[0].as_uint();
        t.src_bytes = offs[1].as_uint() - offs[0].as_uint();

        std::string dtype = val.at("dtype").as_string();
        bool is_2d_bf16 = (dtype == "BF16" && t.shape.size() == 2 && (t.shape[1] % 64 == 0));
        if (is_2d_bf16 && name.size() > 7 && name.substr(name.size() - 7) == ".weight") {
            t.prefix = name.substr(0, name.size() - 7);
            // Quantize the massive 262K-row MTP LM head to 4-bit (134 MB vs 268 MB -> 2x faster draft!)
            // Keep the tiny 4-layer MTP transformer at 8-bit for near-lossless draft acceptance!
            // Hybrid optimal MTP quantization:
            //  - Default: 4-bit LM head + 4-bit MLP (gate/up/down) + 8-bit Attention & Pre/Post projections (~255 MiB)
            //  - layers_4bit=true (--mtp-q4): ALL MTP 2D weights 4-bit (~227 MiB)
            bool is_head_or_mlp = (name == "language_model.mtp.model.embed_tokens.weight") ||
                                  (name.find(".mlp.") != std::string::npos);
            t.quant_bits = (layers_4bit || is_head_or_mlp) ? 4 : 8;
            uint64_t N = static_cast<uint64_t>(t.shape[0]);
            uint64_t K = static_cast<uint64_t>(t.shape[1]);
            uint64_t n_groups = K / 64ull;
            t.dst_w_off = arena_size;
            t.dst_w_bytes = (t.quant_bits == 4) ? (N * (K / 2ull)) : (N * K);
            arena_size = align64(arena_size + t.dst_w_bytes);

            t.dst_sb_bytes = N * n_groups * sizeof(uint16_t);
            t.dst_s_off = arena_size;
            arena_size = align64(arena_size + t.dst_sb_bytes);
            t.dst_b_off = arena_size;
            arena_size = align64(arena_size + t.dst_sb_bytes);
        } else {
            t.quant_bits = 0;
            t.dst_w_off = arena_size;
            t.dst_w_bytes = t.src_bytes;
            arena_size = align64(arena_size + t.dst_w_bytes);
        }
        tasks.push_back(std::move(t));
    }

    id<MTLBuffer> buf = [device newBufferWithLength:arena_size
                                            options:MTLResourceStorageModeShared];
    if (!buf) {
        munmap(mapped, file_size);
        close(fd);
        throw std::runtime_error("Failed to allocate MTP quantized Metal arena");
    }
    buf.label = @"gemma4_mtp_q4q8_arena";

    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(mapped);
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(buf.contents);

    // Parallel row-sliced quantization across 8 M5 Pro cores
    struct RowJob {
        size_t task_idx;
        uint64_t row_start;
        uint64_t row_end;
    };
    std::vector<RowJob> jobs;
    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto& t = tasks[i];
        if (t.quant_bits == 0) {
            std::memcpy(dst_base + t.dst_w_off, src_base + t.src_off, t.src_bytes);
        } else {
            uint64_t N = static_cast<uint64_t>(t.shape[0]);
            uint64_t chunk = (N > 16384) ? 4096 : 512;
            for (uint64_t r = 0; r < N; r += chunk) {
                jobs.push_back({i, r, std::min(N, r + chunk)});
            }
        }
    }

    constexpr unsigned kThreads = 8;
    std::atomic<size_t> next_job {0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (unsigned th = 0; th < kThreads; ++th) {
        workers.emplace_back([&]() {
            float vals[64];
            while (true) {
                size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const auto& job = jobs[ji];
                const auto& t = tasks[job.task_idx];
                uint64_t K = static_cast<uint64_t>(t.shape[1]);
                uint64_t n_groups = K / 64ull;

                const uint16_t* src_bf =
                    reinterpret_cast<const uint16_t*>(src_base + t.src_off);
                uint8_t* dst_q = dst_base + t.dst_w_off;
                uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst_base + t.dst_s_off);
                uint16_t* dst_b = reinterpret_cast<uint16_t*>(dst_base + t.dst_b_off);

                if (t.quant_bits == 4) {
                    uint64_t row_bytes = K / 2ull;
                    for (uint64_t r = job.row_start; r < job.row_end; ++r) {
                        const uint16_t* row_src = src_bf + r * K;
                        uint8_t* row_dst = dst_q + r * row_bytes;
                        uint16_t* row_s = dst_s + r * n_groups;
                        uint16_t* row_b = dst_b + r * n_groups;

                        for (uint64_t g = 0; g < n_groups; ++g) {
                            const uint16_t* gp = row_src + g * 64ull;
                            float mn = bf16_to_f32(gp[0]);
                            float mx = mn;
                            vals[0] = mn;
                            for (int j = 1; j < 64; ++j) {
                                float v = bf16_to_f32(gp[j]);
                                vals[j] = v;
                                if (v < mn) mn = v;
                                if (v > mx) mx = v;
                            }
                            float scale = (mx > mn) ? ((mx - mn) / 15.0f) : 1.0f;
                            float inv_s = (mx > mn) ? (15.0f / (mx - mn)) : 0.0f;
                            row_s[g] = f32_to_bf16(scale);
                            row_b[g] = f32_to_bf16(mn);
                            uint8_t* qdst = row_dst + g * 32ull;
                            for (int j = 0; j < 64; j += 2) {
                                int q0 = static_cast<int>(std::lrintf((vals[j] - mn) * inv_s));
                                int q1 = static_cast<int>(std::lrintf((vals[j + 1] - mn) * inv_s));
                                q0 = (q0 < 0) ? 0 : (q0 > 15 ? 15 : q0);
                                q1 = (q1 < 0) ? 0 : (q1 > 15 ? 15 : q1);
                                qdst[j >> 1] = static_cast<uint8_t>(q0 | (q1 << 4));
                            }
                        }
                    }
                } else {
                    for (uint64_t r = job.row_start; r < job.row_end; ++r) {
                        const uint16_t* row_src = src_bf + r * K;
                        uint8_t* row_dst = dst_q + r * K;
                        uint16_t* row_s = dst_s + r * n_groups;
                        uint16_t* row_b = dst_b + r * n_groups;

                        for (uint64_t g = 0; g < n_groups; ++g) {
                            const uint16_t* gp = row_src + g * 64ull;
                            float mn = bf16_to_f32(gp[0]);
                            float mx = mn;
                            vals[0] = mn;
                            for (int j = 1; j < 64; ++j) {
                                float v = bf16_to_f32(gp[j]);
                                vals[j] = v;
                                if (v < mn) mn = v;
                                if (v > mx) mx = v;
                            }
                            float scale = (mx > mn) ? ((mx - mn) / 255.0f) : 1.0f;
                            float inv_s = (mx > mn) ? (255.0f / (mx - mn)) : 0.0f;
                            row_s[g] = f32_to_bf16(scale);
                            row_b[g] = f32_to_bf16(mn);
                            uint8_t* qdst = row_dst + g * 64ull;
                            for (int j = 0; j < 64; ++j) {
                                int q = static_cast<int>(std::lrintf((vals[j] - mn) * inv_s));
                                if (q < 0) q = 0;
                                if (q > 255) q = 255;
                                qdst[j] = static_cast<uint8_t>(q);
                            }
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    munmap(mapped, file_size);
    close(fd);

    uint64_t base_gpu = buf.gpuAddress;
    for (auto& t : tasks) {
        if (t.quant_bits != 0) {
            int64_t N = t.shape[0];
            int64_t K = t.shape[1];
            TensorView tw;
            tw.buffer = buf;
            tw.offset = t.dst_w_off;
            tw.gpu_address = base_gpu + t.dst_w_off;
            tw.nbytes = t.dst_w_bytes;
            tw.dtype = "U32";
            tw.shape = {N, (t.quant_bits == 4) ? (K / 8) : (K / 4)};
            tensors_.emplace(t.prefix + ".weight", std::move(tw));

            TensorView ts;
            ts.buffer = buf;
            ts.offset = t.dst_s_off;
            ts.gpu_address = base_gpu + t.dst_s_off;
            ts.nbytes = t.dst_sb_bytes;
            ts.dtype = "BF16";
            ts.shape = {N, K / 64};
            tensors_.emplace(t.prefix + ".scales", std::move(ts));

            TensorView tb;
            tb.buffer = buf;
            tb.offset = t.dst_b_off;
            tb.gpu_address = base_gpu + t.dst_b_off;
            tb.nbytes = t.dst_sb_bytes;
            tb.dtype = "BF16";
            tb.shape = {N, K / 64};
            tensors_.emplace(t.prefix + ".biases", std::move(tb));
        } else {
            TensorView tv;
            tv.buffer = buf;
            tv.offset = t.dst_w_off;
            tv.gpu_address = base_gpu + t.dst_w_off;
            tv.nbytes = t.dst_w_bytes;
            tv.dtype = "BF16";
            tv.shape = std::move(t.shape);
            tensors_.emplace(std::move(t.name), std::move(tv));
        }
    }

    arenas_.push_back({buf, arena_size});
    mtp_loaded_bytes_ += arena_size;
}

void SafetensorsStore::load_directory(const std::string& model_dir, id<MTLDevice> device,
                                      bool include_media) {
    std::string idx_path = model_dir + "/model.safetensors.index.json";
    std::ifstream ifs(idx_path);
    if (!ifs) {
        load_shard_aligned(model_dir + "/model.safetensors", device, include_media);
        return;
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonValue idx = parse_json(raw);
    const auto& wm = idx.at("weight_map").as_object();

    std::set<std::string> shard_files;
    for (const auto& [k, v] : wm) {
        if (!is_mtp_tensor(k)) shard_files.insert(v.as_string());
    }
    for (const auto& sf : shard_files) {
        load_shard_aligned(model_dir + "/" + sf, device, include_media);
    }
}

const TensorView& SafetensorsStore::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Tensor not found in safetensors: " + name);
    }
    return it->second;
}

}  // namespace m5gemma
