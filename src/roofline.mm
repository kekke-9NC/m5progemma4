#include "roofline.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace m5gemma {
namespace {

constexpr NSUInteger matrix_side = 4096;
constexpr NSUInteger matrix_tile = 64;
constexpr NSUInteger stream_groups = 4096;
constexpr NSUInteger stream_threads = 256;
constexpr NSUInteger stream_vectors_per_thread = 32;
constexpr NSUInteger stream_bytes =
    stream_groups * stream_threads * stream_vectors_per_thread * 4 * sizeof(uint32_t);
constexpr uint64_t matrix_ops = 2ULL * matrix_side * matrix_side * matrix_side;
constexpr size_t warmups = 2;
constexpr size_t samples = 7;

const char *shaders = R"METAL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void stream_copy(device const uint4 *src [[buffer(0)]],
                        device uint4 *dst [[buffer(1)]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]],
                        uint width [[threads_per_threadgroup]]) {
    constexpr uint vectors = STREAM_VECTORS;
    const uint base = group * width * vectors + lane;
    #pragma clang loop unroll_count(4)
    for (uint i = 0; i < vectors; ++i) {
        const uint index = base + i * width;
        dst[index] = src[index];
    }
}

template <typename T, typename Accumulator>
kernel void dense_gemm(device T *a [[buffer(0)]],
                       device T *b [[buffer(1)]],
                       device Accumulator *c [[buffer(2)]],
                       uint group [[threadgroup_position_in_grid]]) {
    constexpr int side = MATRIX_SIDE;
    constexpr int tile = MATRIX_TILE;

    // Run adjacent 4 x 4 blocks of tiles together so they reuse both operands.
    const int blocks_per_row = side / tile / 4;
    const int block = group / 16;
    const int row = (block / blocks_per_row * 4 + (group / 4) % 4) * tile;
    const int col = (block % blocks_per_row * 4 + group % 4) * tile;
    constexpr auto shape = extents<int, side, side>();
    auto a_tile = tensor(a, shape).template slice<side, tile>(0, row);
    auto b_tile = tensor(b, shape).template slice<tile, side>(col, 0);
    auto c_tile = tensor(c, shape).template slice<tile, tile>(col, row);

    constexpr auto desc = matmul2d_descriptor(tile, tile);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(a_tile, b_tile, c_tile);
}

template [[host_name("gemm_fp16")]] kernel void dense_gemm<half, float>(
    device half *, device half *, device float *, uint);
template [[host_name("gemm_bf16")]] kernel void dense_gemm<bfloat, float>(
    device bfloat *, device bfloat *, device float *, uint);
template [[host_name("gemm_int8")]] kernel void dense_gemm<int8_t, int32_t>(
    device int8_t *, device int8_t *, device int32_t *, uint);
)METAL";

uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

int matrix_value(size_t index, uint32_t seed) {
    return static_cast<int>(mix(static_cast<uint32_t>(index) ^ seed) % 7) - 3;
}

double measure(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
               NSArray<id<MTLBuffer>> *buffers, NSUInteger groups, NSUInteger threads) {
    if (threads > pipeline.maxTotalThreadsPerThreadgroup) {
        std::fprintf(stderr, "roofline: threadgroup exceeds the pipeline limit\n");
        return 0;
    }
    std::array<double, samples> times;
    for (size_t i = 0; i < warmups + samples; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> command = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) {
                std::fprintf(stderr, "roofline: could not allocate a compute encoder\n");
                return 0;
            }
            [encoder setComputePipelineState:pipeline];
            for (NSUInteger index = 0; index < buffers.count; ++index)
                [encoder setBuffer:buffers[index] offset:0 atIndex:index];
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            const double seconds = command.GPUEndTime - command.GPUStartTime;
            if (command.status != MTLCommandBufferStatusCompleted ||
                !std::isfinite(seconds) || command.GPUStartTime <= 0 || seconds <= 0) {
                std::fprintf(stderr, "roofline: command or GPU timestamp failed (%s)\n",
                             command.error.localizedDescription.UTF8String ?: "no GPU timestamp");
                return 0;
            }
            if (i >= warmups) times[i - warmups] = seconds;
        }
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

double measure_stream(id<MTLDevice> device, id<MTLCommandQueue> queue,
                      id<MTLComputePipelineState> pipeline) {
    id<MTLBuffer> src = [device newBufferWithLength:stream_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst = [device newBufferWithLength:stream_bytes options:MTLResourceStorageModeShared];
    if (!src || !dst) {
        std::fprintf(stderr, "roofline: could not allocate the streaming buffers\n");
        return 0;
    }
    auto *words = static_cast<uint32_t *>(src.contents);
    for (size_t index = 0; index < stream_bytes / sizeof(*words); ++index)
        words[index] = mix(static_cast<uint32_t>(index));
    const double seconds = measure(queue, pipeline, @[src, dst], stream_groups, stream_threads);
    if (seconds > 0 && std::memcmp(src.contents, dst.contents, stream_bytes) != 0) {
        std::fprintf(stderr, "roofline: streaming copy failed output verification\n");
        return 0;
    }
    return seconds;
}

template <typename T, typename Accumulator>
double measure_matrix(id<MTLDevice> device, id<MTLCommandQueue> queue,
                      id<MTLComputePipelineState> pipeline) {
    constexpr size_t elements = matrix_side * matrix_side;
    constexpr uint32_t seed_a = 0x57394b03U, seed_b = 0x920c5ea1U;
    id<MTLBuffer> a = [device newBufferWithLength:elements * sizeof(T) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [device newBufferWithLength:elements * sizeof(T) options:MTLResourceStorageModeShared];
    id<MTLBuffer> c = [device newBufferWithLength:elements * sizeof(Accumulator) options:MTLResourceStorageModeShared];
    if (!a || !b || !c) {
        std::fprintf(stderr, "roofline: could not allocate the GEMM buffers\n");
        return 0;
    }
    auto *av = static_cast<T *>(a.contents);
    auto *bv = static_cast<T *>(b.contents);
    for (size_t i = 0; i < elements; ++i) {
        av[i] = static_cast<T>(matrix_value(i, seed_a));
        bv[i] = static_cast<T>(matrix_value(i, seed_b));
    }
    std::memset(c.contents, 0xff, c.length);
    constexpr size_t tiles_per_side = matrix_side / matrix_tile;
    const double seconds = measure(queue, pipeline, @[a, b, c], tiles_per_side * tiles_per_side, 128);
    if (seconds <= 0) return 0;

    auto *cv = static_cast<const Accumulator *>(c.contents);
    for (const size_t index : {size_t{0}, matrix_side / 2, elements / 3, elements - 1}) {
        const size_t row = index / matrix_side;
        const size_t col = index % matrix_side;
        int expected = 0;
        for (size_t k = 0; k < matrix_side; ++k)
            expected += matrix_value(row * matrix_side + k, seed_a) *
                        matrix_value(k * matrix_side + col, seed_b);
        if (cv[index] != static_cast<Accumulator>(expected)) {
            std::fprintf(stderr, "roofline: dense GEMM failed output verification\n");
            return 0;
        }
    }
    return seconds;
}

} // namespace

int run_roofline() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.preprocessorMacros = @{@"MATRIX_SIDE": @(matrix_side), @"MATRIX_TILE": @(matrix_tile),
                                    @"STREAM_VECTORS": @(stream_vectors_per_thread)};
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(shaders) options:opts error:&error];
        if (!queue || !library) {
            std::fprintf(stderr, "roofline: Metal setup failed (%s)\n",
                         error.localizedDescription.UTF8String ?: "Metal device or queue unavailable");
        }

        auto pipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
            if (!queue || !library) return nil;
            NSError *pipeline_error = nil;
            id<MTLFunction> function = [library newFunctionWithName:name];
            id<MTLComputePipelineState> state =
                function ? [device newComputePipelineStateWithFunction:function error:&pipeline_error] : nil;
            if (!state) std::fprintf(stderr, "roofline: %s unavailable (%s)\n", name.UTF8String,
                                    pipeline_error.localizedDescription.UTF8String ?: "kernel unavailable");
            return state;
        };

        double stream = 0, fp16 = 0, bf16 = 0, int8 = 0;
        if (auto state = pipeline(@"stream_copy")) stream = measure_stream(device, queue, state);
        if (auto state = pipeline(@"gemm_fp16")) fp16 = measure_matrix<_Float16, float>(device, queue, state);
        if (auto state = pipeline(@"gemm_bf16")) bf16 = measure_matrix<__bf16, float>(device, queue, state);
        if (auto state = pipeline(@"gemm_int8")) int8 = measure_matrix<int8_t, int32_t>(device, queue, state);

        auto value = [](double seconds, double numerator) -> id {
            return seconds > 0 ? @(numerator / seconds) : [NSNull null];
        };
        auto milliseconds = [](double seconds) -> id {
            return seconds > 0 ? @(seconds * 1000) : [NSNull null];
        };
        NSDictionary *metrics = @{
            @"type": @"roofline",
            @"method": @"median command-buffer GPU time, one dispatch per sample",
            @"warmups": @(warmups), @"samples": @(samples),
            @"stream_bytes_per_buffer": @(stream_bytes), @"stream_bytes_per_dispatch": @(2 * stream_bytes),
            @"matrix_side": @(matrix_side), @"matrix_tile": @(matrix_tile),
            @"math_ops_per_dispatch": @(matrix_ops),
            @"dram_gb_s": value(stream, 2 * stream_bytes / 1e9),
            @"fp16_tflops": value(fp16, matrix_ops / 1e12),
            @"bf16_tflops": value(bf16, matrix_ops / 1e12),
            @"int8_tops": value(int8, matrix_ops / 1e12),
            @"stream_gpu_ms": milliseconds(stream), @"fp16_gpu_ms": milliseconds(fp16),
            @"bf16_gpu_ms": milliseconds(bf16), @"int8_gpu_ms": milliseconds(int8),
        };
        NSData *json = [NSJSONSerialization dataWithJSONObject:metrics options:NSJSONWritingSortedKeys error:&error];
        if (!json) {
            std::fprintf(stderr, "roofline: could not serialize metrics (%s)\n", error.localizedDescription.UTF8String);
            return 1;
        }
        NSString *output = [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding];
        std::printf("[M5GEMMA4_METRICS] %s\n", output.UTF8String);
        return stream > 0 && fp16 > 0 && bf16 > 0 && int8 > 0 ? 0 : 1;
    }
}

} // namespace m5gemma
