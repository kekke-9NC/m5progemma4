#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace m5gemma {

enum class MediaKind { Image, Audio };

// Flat processor-ready values. Image values are [soft-token, y, x, rgb]
// with each token covering a raster-ordered 48x48 region; audio values are
// [frame, 640 samples].
struct MediaInput {
    MediaKind kind = MediaKind::Image;
    std::vector<float> values;
    uint32_t token_count = 0;
    uint32_t grid_width = 0;
};

MediaInput load_image(const std::string& path);
MediaInput load_audio(const std::string& path);

}  // namespace m5gemma
