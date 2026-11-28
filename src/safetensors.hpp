#pragma once

#import <Metal/Metal.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace m5gemma {

struct TensorView {
    id<MTLBuffer> buffer = nil;
    uint64_t offset = 0;       // 64-byte cacheline-aligned offset within MTLBuffer
    uint64_t gpu_address = 0;  // buffer.gpuAddress + offset (guaranteed 64-byte aligned)
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct WeightArena {
    id<MTLBuffer> buffer = nil;
    uint64_t nbytes = 0;
};

class SafetensorsStore {
public:
    SafetensorsStore() = default;
    ~SafetensorsStore() = default;

    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    // Loads all shards referenced in model.safetensors.index.json into
    // 64-byte cacheline-aligned Metal shared arenas.
    void load_directory(const std::string& model_dir, id<MTLDevice> device,
                        bool include_media = false);

    // Loads Gemma 4 MTP safetensors (BF16) and quantizes 2D linear weights on-the-fly
    // (4-bit LM head; 4-bit or 8-bit 4-layer MTP transformer).
    void load_mtp_quantized_8bit(const std::string& mtp_path,
                                 id<MTLDevice> device,
                                 bool layers_4bit = false);

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorView& get(const std::string& name) const;

    const std::vector<WeightArena>& arenas() const { return arenas_; }
    uint64_t total_loaded_bytes() const { return total_loaded_bytes_; }
    uint64_t media_loaded_bytes() const { return media_loaded_bytes_; }
    uint64_t mtp_loaded_bytes() const { return mtp_loaded_bytes_; }
    size_t tensor_count() const { return tensors_.size(); }

private:
    void load_shard_aligned(const std::string& path, id<MTLDevice> device,
                            bool include_media);

    std::vector<WeightArena> arenas_;
    std::unordered_map<std::string, TensorView> tensors_;
    uint64_t total_loaded_bytes_ = 0;
    uint64_t media_loaded_bytes_ = 0;
    uint64_t mtp_loaded_bytes_ = 0;
};

}  // namespace m5gemma
