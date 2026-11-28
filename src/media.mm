#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#include "media.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace m5gemma {
namespace {

constexpr uint32_t kPatchSide = 16;
constexpr uint32_t kPool = 3;
constexpr uint32_t kMergedSide = kPatchSide * kPool;
constexpr uint32_t kMaxSoftTokens = 280;
constexpr uint32_t kMaxPatches = kMaxSoftTokens * kPool * kPool;
constexpr uint32_t kAudioRate = 16000;
constexpr uint32_t kAudioFrame = 640;
constexpr uint32_t kAudioMaxSamples = 480000;

struct ImageBytes {
    std::vector<uint8_t> rgba;
    size_t width = 0;
    size_t height = 0;
};

ImageBytes decode_image(const std::string& path) {
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if (!ns_path) throw std::runtime_error("invalid image path encoding");
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!source) throw std::runtime_error("cannot open image: " + path);

    NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr));
    const uint32_t orientation = [props[(id)kCGImagePropertyOrientation] unsignedIntValue];
    CGImageRef cg = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
    CFRelease(source);
    if (!cg) throw std::runtime_error("cannot decode image: " + path);

    ImageBytes out;
    out.width = CGImageGetWidth(cg);
    out.height = CGImageGetHeight(cg);
    if (out.width == 0 || out.height == 0 || out.width > SIZE_MAX / out.height / 4) {
        CGImageRelease(cg);
        throw std::runtime_error("invalid image dimensions");
    }
    out.rgba.resize(out.width * out.height * 4);

    const CGBitmapInfo bitmap_info = CGImageGetBitmapInfo(cg);
    const CGImageAlphaInfo alpha_info = CGImageGetAlphaInfo(cg);
    const CGBitmapInfo byte_order = bitmap_info & kCGBitmapByteOrderMask;
    CGColorSpaceRef image_cs = CGImageGetColorSpace(cg);
    bool direct_rgba = false;
    // Copy known RGB provider layouts directly. In particular, preserve
    // straight-alpha RGB: drawing it into an opaque context composites it
    // over black, while PIL Image.convert("RGB") drops alpha and retains RGB.
    const bool known_byte_order = byte_order == kCGBitmapByteOrderDefault ||
                                  byte_order == kCGBitmapByteOrder32Big;
    const bool direct32 = CGImageGetBitsPerPixel(cg) == 32 && known_byte_order &&
        (alpha_info == kCGImageAlphaLast || alpha_info == kCGImageAlphaPremultipliedLast ||
         alpha_info == kCGImageAlphaNoneSkipLast || alpha_info == kCGImageAlphaNoneSkipFirst);
    const bool direct24 = CGImageGetBitsPerPixel(cg) == 24 && known_byte_order &&
                          alpha_info == kCGImageAlphaNone;
    if ((direct32 || direct24) && image_cs && CGColorSpaceGetModel(image_cs) == kCGColorSpaceModelRGB) {
        CFDataRef provider_data = CGDataProviderCopyData(CGImageGetDataProvider(cg));
        const uint8_t* bytes = provider_data ? CFDataGetBytePtr(provider_data) : nullptr;
        const size_t row_bytes = CGImageGetBytesPerRow(cg);
        const size_t provider_size = provider_data ? CFDataGetLength(provider_data) : 0;
        const size_t source_pixel_bytes = direct32 ? 4 : 3;
        if (bytes && row_bytes >= out.width * source_pixel_bytes && provider_size >= row_bytes * out.height) {
            for (size_t y = 0; y < out.height; ++y) {
                const uint8_t* src = bytes + y * row_bytes;
                uint8_t* dst = out.rgba.data() + y * out.width * 4;
                for (size_t x = 0; x < out.width; ++x) {
                    const uint8_t* pixel = src + x * source_pixel_bytes;
                    uint8_t* rgba = dst + x * 4;
                    if (direct24 || alpha_info == kCGImageAlphaNoneSkipLast) {
                        rgba[0] = pixel[0]; rgba[1] = pixel[1]; rgba[2] = pixel[2]; rgba[3] = 255;
                    } else if (alpha_info == kCGImageAlphaNoneSkipFirst) {
                        rgba[0] = pixel[1]; rgba[1] = pixel[2]; rgba[2] = pixel[3]; rgba[3] = 255;
                    } else if (alpha_info == kCGImageAlphaPremultipliedLast) {
                        const uint8_t a = pixel[3];
                        rgba[3] = a;
                        for (size_t c = 0; c < 3; ++c) {
                            rgba[c] = a == 0 ? 0 : static_cast<uint8_t>(
                                std::min<unsigned>(255, (static_cast<unsigned>(pixel[c]) * 255 + a / 2) / a));
                        }
                    } else {
                        rgba[0] = pixel[0]; rgba[1] = pixel[1]; rgba[2] = pixel[2]; rgba[3] = pixel[3];
                    }
                }
            }
            direct_rgba = true;
        }
        if (provider_data) CFRelease(provider_data);
    }
    if (!direct_rgba) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(out.rgba.data(), out.width, out.height, 8,
                                              out.width * 4, cs,
                                              static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big) |
                                                  static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(cg);
        throw std::runtime_error("cannot allocate image decode context");
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
    CGContextDrawImage(ctx, CGRectMake(0, 0, out.width, out.height), cg);
    CGContextRelease(ctx);
    }
    CGImageRelease(cg);
    if (orientation >= 2 && orientation <= 8) {
        const size_t src_w = out.width, src_h = out.height;
        const bool swaps_axes = orientation >= 5;
        const size_t dst_w = swaps_axes ? src_h : src_w;
        const size_t dst_h = swaps_axes ? src_w : src_h;
        std::vector<uint8_t> oriented(dst_w * dst_h * 4);
        for (size_t y = 0; y < dst_h; ++y) {
            for (size_t x = 0; x < dst_w; ++x) {
                size_t sx = x, sy = y;
                switch (orientation) {
                    case 2: sx = src_w - 1 - x; sy = y; break;
                    case 3: sx = src_w - 1 - x; sy = src_h - 1 - y; break;
                    case 4: sx = x; sy = src_h - 1 - y; break;
                    case 5: sx = y; sy = x; break;
                    case 6: sx = y; sy = src_h - 1 - x; break;
                    case 7: sx = src_w - 1 - y; sy = src_h - 1 - x; break;
                    case 8: sx = src_w - 1 - y; sy = x; break;
                    default: break;
                }
                std::memcpy(oriented.data() + (y * dst_w + x) * 4,
                            out.rgba.data() + (sy * src_w + sx) * 4, 4);
            }
        }
        out.width = dst_w;
        out.height = dst_h;
        out.rgba = std::move(oriented);
    }
    return out;
}

// Pillow's BICUBIC resampler uses Keys cubic convolution (a = -0.5).
double cubic_weight(double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

struct AxisFilter {
    int first;
    std::vector<int32_t> weights;
};

constexpr int kFilterPrecision = 22;

std::vector<AxisFilter> make_filters(size_t input_size, size_t output_size) {
    std::vector<AxisFilter> filters(output_size);
    const double scale = static_cast<double>(input_size) / static_cast<double>(output_size);
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    for (size_t dst = 0; dst < output_size; ++dst) {
        const double center = (static_cast<double>(dst) + 0.5) * scale;
        int left = static_cast<int>(std::floor(center - support + 0.5));
        int right = static_cast<int>(std::floor(center + support + 0.5));
        left = std::max(left, 0);
        right = std::min(right, static_cast<int>(input_size));
        AxisFilter& f = filters[dst];
        f.first = left;
        std::vector<double> float_weights(static_cast<size_t>(right - left));
        double sum = 0.0;
        for (int i = left; i < right; ++i) {
            const double w = cubic_weight((static_cast<double>(i) + 0.5 - center) / filter_scale);
            float_weights[static_cast<size_t>(i - left)] = w;
            sum += w;
        }
        f.weights.resize(float_weights.size());
        if (sum != 0.0) {
            for (size_t j = 0; j < float_weights.size(); ++j) {
                const double normalized = float_weights[j] / sum;
                const double scaled = normalized * (1 << kFilterPrecision);
                f.weights[j] = static_cast<int32_t>(scaled + (scaled >= 0.0 ? 0.5 : -0.5));
            }
        }
    }
    return filters;
}

uint8_t pillow_resample_pixel(const AxisFilter& filter, const uint8_t* input, size_t stride) {
    int64_t acc = int64_t{1} << (kFilterPrecision - 1);
    for (size_t i = 0; i < filter.weights.size(); ++i)
        acc += static_cast<int64_t>(input[(static_cast<size_t>(filter.first) + i) * stride]) * filter.weights[i];
    acc >>= kFilterPrecision;
    return static_cast<uint8_t>(std::clamp<int64_t>(acc, 0, 255));
}

std::vector<uint8_t> resize_bicubic_rgb(const ImageBytes& src, size_t out_w, size_t out_h) {
    const auto xfilters = make_filters(src.width, out_w);
    const auto yfilters = make_filters(src.height, out_h);
    std::vector<uint8_t> horizontal(src.height * out_w * 3);
    for (size_t y = 0; y < src.height; ++y) {
        for (size_t x = 0; x < out_w; ++x) {
            const AxisFilter& f = xfilters[x];
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t* row = src.rgba.data() + (y * src.width) * 4 + c;
                // Input RGB channels are interleaved RGBA, so the sampling stride is four.
                horizontal[(y * out_w + x) * 3 + c] = pillow_resample_pixel(f, row, 4);
            }
        }
    }
    std::vector<uint8_t> out(out_h * out_w * 3);
    for (size_t y = 0; y < out_h; ++y) {
        const AxisFilter& f = yfilters[y];
        for (size_t x = 0; x < out_w; ++x) {
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t* column = horizontal.data() + (x * 3 + c);
                out[(y * out_w + x) * 3 + c] = pillow_resample_pixel(f, column, out_w * 3);
            }
        }
    }
    return out;
}

void resize_geometry(size_t height, size_t width, size_t& out_h, size_t& out_w) {
    const double target_px = static_cast<double>(kMaxPatches) * kPatchSide * kPatchSide;
    const double factor = std::sqrt(target_px / (static_cast<double>(height) * width));
    const double side = kMergedSide;
    out_h = static_cast<size_t>(std::floor((factor * height) / side)) * kMergedSide;
    out_w = static_cast<size_t>(std::floor((factor * width) / side)) * kMergedSide;
    if (out_h == 0 && out_w == 0) throw std::runtime_error("image is too small to resize into 48-pixel cells");
    const size_t max_side = (kMaxPatches / (kPool * kPool)) * kMergedSide;
    if (out_h == 0) {
        out_h = kMergedSide;
        out_w = std::min((width / height) * kMergedSide, max_side);
    } else if (out_w == 0) {
        out_w = kMergedSide;
        out_h = std::min((height / width) * kMergedSide, max_side);
    }
    if (static_cast<double>(out_h) * out_w > target_px)
        throw std::runtime_error("aspect-preserving image resize exceeded patch budget");
}

std::vector<float> convert_audio(AVAudioFile* file) {
    AVAudioFormat* src_format = file.processingFormat;
    AVAudioFormat* mono_src_format = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                                        sampleRate:src_format.sampleRate
                                                                          channels:1
                                                                       interleaved:NO];
    AVAudioFormat* dst_format = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                                 sampleRate:kAudioRate
                                                                   channels:1
                                                                interleaved:NO];
    AVAudioConverter* converter = [[AVAudioConverter alloc] initFromFormat:mono_src_format toFormat:dst_format];
    if (!converter) throw std::runtime_error("unsupported audio format conversion");

    const AVAudioFrameCount read_capacity = 16384;
    AVAudioPCMBuffer* in = [[AVAudioPCMBuffer alloc] initWithPCMFormat:src_format
                                                         frameCapacity:read_capacity];
    AVAudioPCMBuffer* mono_in = [[AVAudioPCMBuffer alloc] initWithPCMFormat:mono_src_format
                                                              frameCapacity:read_capacity];
    if (!in || !mono_in) throw std::runtime_error("cannot allocate audio decode buffer");
    std::vector<float> samples;
    samples.reserve(kAudioMaxSamples);
    while (true) {
        const AVAudioFramePosition remaining = file.length - file.framePosition;
        if (remaining <= 0) break;
        const AVAudioFrameCount request = static_cast<AVAudioFrameCount>(
            std::min<AVAudioFramePosition>(remaining, read_capacity));
        NSError* read_error = nil;
        [file readIntoBuffer:in frameCount:request error:&read_error];
        if (read_error) throw std::runtime_error("audio decode failed: " + std::string(read_error.localizedDescription.UTF8String));
        if (in.frameLength == 0) break;

        float* mono = mono_in.floatChannelData ? mono_in.floatChannelData[0] : nullptr;
        float* const* channels = in.floatChannelData;
        if (!mono || !channels) throw std::runtime_error("audio decoder did not provide float PCM channels");
        const float channel_scale = 1.0f / static_cast<float>(src_format.channelCount);
        for (AVAudioFrameCount i = 0; i < in.frameLength; ++i) {
            float sum = 0.0f;
            for (AVAudioChannelCount c = 0; c < src_format.channelCount; ++c) sum += channels[c][i];
            mono[i] = sum * channel_scale;
        }
        mono_in.frameLength = in.frameLength;

        const double ratio = static_cast<double>(kAudioRate) / src_format.sampleRate;
        AVAudioFrameCount out_capacity = static_cast<AVAudioFrameCount>(std::ceil(in.frameLength * ratio)) + 64;
        AVAudioPCMBuffer* out = [[AVAudioPCMBuffer alloc] initWithPCMFormat:dst_format
                                                            frameCapacity:out_capacity];
        if (!out) throw std::runtime_error("cannot allocate converted audio buffer");
        __block BOOL supplied = NO;
        NSError* convert_error = nil;
        AVAudioConverterOutputStatus status = [converter convertToBuffer:out error:&convert_error
            withInputFromBlock:^AVAudioBuffer* _Nullable(AVAudioPacketCount, AVAudioConverterInputStatus* inputStatus) {
                if (supplied) { *inputStatus = AVAudioConverterInputStatus_NoDataNow; return nil; }
                supplied = YES;
                *inputStatus = AVAudioConverterInputStatus_HaveData;
                return mono_in;
            }];
        if (convert_error || status == AVAudioConverterOutputStatus_Error)
            throw std::runtime_error("audio sample-rate conversion failed");
        const float* p = out.floatChannelData ? out.floatChannelData[0] : nullptr;
        if (!p) throw std::runtime_error("audio converter did not produce float PCM");
        const size_t count = std::min<size_t>(out.frameLength, kAudioMaxSamples - samples.size());
        samples.insert(samples.end(), p, p + count);
        if (samples.size() == kAudioMaxSamples) break;
    }
    if (samples.size() < kAudioMaxSamples) {
        // Drain the converter's filter delay after the file reaches EOF.
        bool done = false;
        while (!done && samples.size() < kAudioMaxSamples) {
            AVAudioPCMBuffer* out = [[AVAudioPCMBuffer alloc] initWithPCMFormat:dst_format
                                                                frameCapacity:4096];
            if (!out) throw std::runtime_error("cannot allocate converted audio tail buffer");
            NSError* convert_error = nil;
            AVAudioConverterOutputStatus status = [converter convertToBuffer:out error:&convert_error
                withInputFromBlock:^AVAudioBuffer* _Nullable(AVAudioPacketCount, AVAudioConverterInputStatus* inputStatus) {
                    *inputStatus = AVAudioConverterInputStatus_EndOfStream;
                    return nil;
                }];
            if (convert_error || status == AVAudioConverterOutputStatus_Error)
                throw std::runtime_error("audio converter failed while flushing final samples");
            const float* p = out.floatChannelData ? out.floatChannelData[0] : nullptr;
            if (out.frameLength != 0 && !p) throw std::runtime_error("audio converter did not produce float PCM");
            const size_t count = std::min<size_t>(out.frameLength, kAudioMaxSamples - samples.size());
            if (count) samples.insert(samples.end(), p, p + count);
            done = status == AVAudioConverterOutputStatus_EndOfStream || out.frameLength == 0;
        }
    }
    for (float& sample : samples) {
        if (!std::isfinite(sample)) throw std::runtime_error("audio decoding produced a non-finite sample");
        sample = std::clamp(sample, -1.0f, 1.0f);
    }
    return samples;
}

}  // namespace

MediaInput load_image(const std::string& path) {
    ImageBytes image = decode_image(path);
    size_t h = 0, w = 0;
    resize_geometry(image.height, image.width, h, w);
    std::vector<uint8_t> rgb = (h == image.height && w == image.width)
        ? [&] {
              std::vector<uint8_t> v(image.width * image.height * 3);
              for (size_t i = 0; i < image.width * image.height; ++i)
                  std::memcpy(v.data() + i * 3, image.rgba.data() + i * 4, 3);
              return v;
          }()
        : resize_bicubic_rgb(image, w, h);

    MediaInput result;
    result.kind = MediaKind::Image;
    result.grid_width = static_cast<uint32_t>(w / kMergedSide);
    const uint32_t grid_h = static_cast<uint32_t>(h / kMergedSide);
    result.token_count = result.grid_width * grid_h;
    constexpr size_t cell_values = kMergedSide * kMergedSide * 3;
    result.values.resize(static_cast<size_t>(result.token_count) * cell_values);
    size_t dst = 0;
    for (size_t gy = 0; gy < grid_h; ++gy) {
        for (size_t gx = 0; gx < result.grid_width; ++gx) {
            for (size_t y = 0; y < kMergedSide; ++y) {
                for (size_t x = 0; x < kMergedSide; ++x) {
                    const size_t src = (((gy * kMergedSide + y) * w) + gx * kMergedSide + x) * 3;
                    result.values[dst++] = rgb[src] * (1.0f / 255.0f);
                    result.values[dst++] = rgb[src + 1] * (1.0f / 255.0f);
                    result.values[dst++] = rgb[src + 2] * (1.0f / 255.0f);
                }
            }
        }
    }
    return result;
}

MediaInput load_audio(const std::string& path) {
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if (!ns_path) throw std::runtime_error("invalid audio path encoding");
    NSError* error = nil;
    AVAudioFile* file = [[AVAudioFile alloc] initForReading:[NSURL fileURLWithPath:ns_path] error:&error];
    if (!file) {
        const char* detail = error.localizedDescription.UTF8String;
        throw std::runtime_error("cannot open audio: " + path + (detail ? " (" + std::string(detail) + ")" : ""));
    }
    std::vector<float> samples = convert_audio(file);
    if (samples.empty()) throw std::runtime_error("audio file contains no samples");
    MediaInput result;
    result.kind = MediaKind::Audio;
    result.token_count = static_cast<uint32_t>((samples.size() + kAudioFrame - 1) / kAudioFrame);
    result.values.assign(static_cast<size_t>(result.token_count) * kAudioFrame, 0.0f);
    std::copy(samples.begin(), samples.end(), result.values.begin());
    return result;
}

}  // namespace m5gemma
