#include "metal_graphics/verify_shader_pack.hpp"

#import <Metal/Metal.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Word = uint32_t;
using Buffer = std::vector<Word>;
using Pipeline = id<MTLComputePipelineState>;
constexpr Word columns = 80, tiles = columns * 45, groups = 4, bins = 25;
constexpr size_t bytes = 60 * 1024;
struct View {
    Word offset, size, stride, format;
    Word operator[](size_t i) const {
        return offset / 4 + i;
    }
};
// Deliberately alias one allocation through disjoint, padded byte ranges.
// Compare the whole allocation to catch stray writes to guards or unused fields.
constexpr View config{64, 80, 4, 0}, bounds{160, 288, 4, 0}, table{512, 58368, 4, 0x104};
constexpr View counts{59008, 400, 100, 0}, starts{59424, 200, 8, 0}, indirect{59648, 800, 4, 0};

std::string body(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(file), {});
}

// Supply only the bindings needed by the actual pack bodies. The synthetic
// prefix pass uses one lane per bin and aligned scalar R32 buffer views.
std::string source(const std::filesystem::path& pack) {
    return std::string(R"(#include <metal_stdlib>
using namespace metal;
uint read32(device const uint* p, uint4 r, ulong offset) {
    return offset+4 <= r.y ? p[(r.x+offset)/4] : 0u;
}
void write32(device uint* p, uint4 r, ulong offset, uint word) {
    if (offset+4 <= r.y) p[(r.x+offset)/4] = word;
}
uint toUnsigned(float x) { return x >= 4294967296.f ? ~0u : uint(x); }
uint4 fetch(device const uint* p, uint4 r, ulong a) { return uint4(read32(p,r,a)); }
void storeFormat(device uint* p, uint4 r, ulong a, uint4 v, bool) { write32(p,r,a,v.x); }

kernel void depthMax(texture2d<uint, access::read_write> dst [[texture(1)]],
                     uint2 p [[thread_position_in_grid]]) {
    dst.atomic_fetch_max(p / 2u, uint4(1u + p.x + 2u * dst.get_width() * p.y, 0u, 0u, 0u));
}
kernel void readDepth(texture2d<uint> src [[texture(0)]], device uint* output [[buffer(0)]],
                      uint2 p [[thread_position_in_grid]]) {
    output[p.x + src.get_width() * p.y] = src.read(p).r;
}

kernel void temporal(uint3 local [[thread_position_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    device const uint* b0 [[buffer(0)]], device const uint* b1 [[buffer(1)]],
    device const uint* b3 [[buffer(3)]], constant uint4* ranges [[buffer(30)]],
    texture2d<float, access::read> tex0 [[texture(0)]], texture2d<float, access::read> tex1 [[texture(1)]],
    texture2d<float, access::read> tex2 [[texture(2)]], texture2d<float> tex3 [[texture(3)]],
    texture2d<float, access::read> tex4 [[texture(4)]], texture2d<float> tex5 [[texture(5)]],
    texture2d<float> tex6 [[texture(6)]], texture2d<float, access::read> tex7 [[texture(7)]],
    texture2d<float> tex8 [[texture(8)]], texture2d<float> tex9 [[texture(9)]],
    texture2d<float, access::write> tex15 [[texture(15)]], texture2d<float, access::write> tex16 [[texture(16)]],
    texture2d<float, access::write> tex18 [[texture(18)]], sampler smp0 [[sampler(0)]]) {
)") + body(pack / "temporal.metal") +
           R"(
}
kernel void histogram(uint3 local [[thread_position_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], constant uint4* ranges [[buffer(30)]],
    device const uint* b0 [[buffer(0)]], device const uint* b1 [[buffer(1)]],
    device const uint* b2 [[buffer(2)]], device uint* b3 [[buffer(3)]]) {
)" + body(pack / "count.metal") +
           R"(
}
kernel void prefix(uint bin [[thread_index_in_threadgroup]], constant uint4* ranges [[buffer(30)]],
    device const uint* cfg [[buffer(0)]], device uint* args [[buffer(1)]],
    device uint* starts [[buffer(2)]], device uint* counts [[buffer(3)]]) {
    uint total = 0;
    for (uint g = 0; g < 4; ++g) {
        uint at = g * ranges[6].z + 4 * bin;
        uint n = read32(counts, ranges[6], at);
        write32(counts, ranges[6], at, n ? total : 0);
        total += n;
    }
    uint base = simd_prefix_exclusive_sum(total);
    write32(starts, ranges[4], bin * 8, base);
    write32(starts, ranges[4], bin * 8 + 4, total);
    bool mode = read32(cfg, ranges[0], 0) & 64u;
    float scale = 1.f;
    if (mode && bin >= 22) scale = as_type<float>(read32(cfg, ranges[0], 16 + 4 * (bin-22)));
    if (!mode && bin >= 18 && bin < 22) scale = as_type<float>(read32(cfg, ranges[0], 28 + 4 * (bin%2)));
    write32(args, ranges[2], bin * 32, uint(ceil(float(total) * scale)));
}
kernel void scatter(uint3 local [[thread_position_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], constant uint4* ranges [[buffer(30)]],
    device const uint* b0 [[buffer(0)]], device uint* b1 [[buffer(1)]],
    device const uint* b2 [[buffer(2)]], device const uint* b3 [[buffer(3)]], device const uint* b4 [[buffer(4)]]) {
)" + body(pack / "scatter.metal") +
           "\n}";
}

Word sample(Word trial, Word tile, std::mt19937& random) {
    switch (trial) {
    case 0:
        return 0;
    case 1:
        return ~0u;
    case 2:
        return 5; // Each lane contributes twice.
    case 3:
        return 1;
    case 4:
        return tile % 32 == 31 ? 0x2045 : 0;
    case 5:
        return tile % 64 ? 0 : 5;
    default:
        return trial < 16 ? ((trial - 6) / 2) * tiles + tile : random() | (trial & 1);
    }
}

using Lists = std::array<std::array<Buffer, groups>, bins>;
Buffer reference(const Buffer& input, const Lists& lists) {
    Buffer expected = input;
    Word cursor = 0;
    for (Word bin = 0; bin < bins; ++bin) {
        Word base = cursor;
        expected[starts[2 * bin]] = base;
        for (Word g = 0; g < groups; ++g) {
            const auto& records = lists[bin][g];
            expected[counts[g * bins + bin]] = records.empty() ? 0 : cursor - base;
            for (auto record : records) {
                expected[table[cursor++]] = record;
            }
        }
        Word total = cursor - base;
        expected[starts[2 * bin + 1]] = total;
        // Only secondary lists can be scaled. Bins 22-24 are always empty.
        Word divisor = bin >= 18 && !(input[config[0]] & 64) ? (bin % 2 ? 4 : 2) : 1;
        expected[indirect[8 * bin]] = (total + divisor - 1) / divisor;
    }
    return expected;
}

Buffer fixture(Word trial, Buffer& input, std::mt19937& random) {
    Word flags = (trial & 1) * 256 + (trial & 2) * 32;
    input[config[0]] = flags;
    input[config[1]] = tiles;
    input[config[2]] = columns;
    constexpr float scales[] = {0.25f, 0.5f};
    for (Word i = 4; i <= 8; ++i) {
        input[config[i]] = std::bit_cast<Word>(scales[i % 2]);
    }
    // Sweep all 14-bit words with both bit-8 settings, then crop the right and bottom edges.
    Word crop = trial >= 16;
    Word width = 1280 - crop * (random() % 214), height = 720 - crop * (random() % 93);
    input[bounds[17]] = std::bit_cast<Word>(float(width));
    input[bounds[18]] = std::bit_cast<Word>(float(height));
    Lists lists;
    constexpr Word classes[2][4] = {{1, 3, 6, 6}, {0, 2, 4, 5}};
    for (Word t = 0; t < tiles; ++t) {
        Word word = input[table[2 * tiles + t]] = sample(trial, t, random);
        Word x = t % columns, y = t / columns;
        if (!(word & 1) || 16 * x >= width || 16 * y >= height) {
            continue;
        }
        Word kind = ((word & 16) || (flags & 256)) && !(word & 512);
        Word bin = classes[(word >> 1) & 1][kind + ((word >> 9) & 2)];
        Word record = (word << 16) | (y << 8) | x;
        lists[bin + (word & 2048 ? 9 : 0)][t / 1024].push_back(record);
        if (word & 0x2004) {
            lists[(word & 0x2000 ? 20 : 18) + ((word >> 6) & 1)][t / 1024].push_back(record);
        }
    }
    return reference(input, lists);
}

void dispatch(id<MTLComputeCommandEncoder> enc, Pipeline pipeline, id<MTLBuffer> data,
              std::initializer_list<View> views, Word count, Word lanes) {
    [enc setComputePipelineState:pipeline];
    View ranges[10]{};
    size_t i = 0;
    for (auto view : views) {
        ranges[2 * i] = view;
        [enc setBuffer:data offset:0 atIndex:i++];
    }
    [enc setBytes:ranges length:i * 2 * sizeof(View) atIndex:30];
    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
}

// Reconstruction binds a writable depth image twice, with atomics only on the
// second argument. The device may omit the atomic flag from the reported usage.
void checkDepthAlias(id<MTLCommandQueue> queue, Pipeline update, Pipeline readback) {
    constexpr Word side = 64;
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                   width:side
                                                                  height:side
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto original = [queue.device newTextureWithDescriptor:desc];
    auto region = MTLRegionMake2D(0, 0, side, side);
    Buffer initial(side * side);
    initial[0] = ~0u; // A seeded maximum must survive the mirror copy and all four updates.
    [original replaceRegion:region
                mipmapLevel:0
                  withBytes:initial.data()
                bytesPerRow:side * sizeof(Word)];

    martini::shader::MetalProgram program{};
    program.images.resize(2);
    program.images[0].writable = program.images[1].writable = true;
    program.images[1].atomic = true;
    std::vector<id<MTLTexture>> images{original, original};
    martini::xbox::PackCheck check;
    if (!check.prepare(program, images)) {
        throw std::runtime_error("cannot mirror the aliased depth image");
    }
    auto result = [queue.device newBufferWithLength:side * side * sizeof(Word)
                                            options:MTLResourceStorageModeShared];
    auto cb = [queue commandBuffer];
    auto blit = [cb blitCommandEncoder];
    check.initialize(blit);
    [blit endEncoding];
    auto enc = [cb computeCommandEncoder];
    check.bind(enc, 0, images, true);
    [enc setComputePipelineState:update];
    [enc dispatchThreads:MTLSizeMake(2 * side, 2 * side, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];
    [enc setComputePipelineState:readback];
    [enc setBuffer:result offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(side, side, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    }
    auto actual = static_cast<const Word*>(result.contents);
    Buffer after(initial.size());
    [original getBytes:after.data()
           bytesPerRow:side * sizeof(Word)
            fromRegion:region
           mipmapLevel:0];
    if (after != initial) {
        throw std::runtime_error("candidate changed the reference depth image");
    }
    for (Word i = 0; i < initial.size(); ++i) {
        Word maximum = 2 * (i % side + 1) + 2 * side * (2 * (i / side) + 1);
        if (actual[i] != std::max(initial[i], maximum)) {
            throw std::runtime_error("incorrect atomic maximum through depth alias at pixel " +
                                     std::to_string(i));
        }
    }
}

using Pixel = std::array<_Float16, 4>;
using TemporalOutputs = std::array<std::vector<Pixel>, 3>;
void verifyTemporal(const TemporalOutputs& reset, const TemporalOutputs& valid) {
    for (size_t i = 0; i < valid[0].size(); ++i) {
        const auto& p = valid[0][i];
        const auto& h = valid[2][i];
        // FP16 conversion can round down by one step at the edge.
        if (p != Pixel{h[0], h[1], h[2], 2} || std::abs(float(p[1]) - 0.5f) > 0.0005f ||
            std::abs(float(p[2]) - 0.125f) > 0.000125f || !(h[3] > 0) || reset[2][i][3] != 0 ||
            reset[1][i][0] != 0) {
            throw std::runtime_error("temporal color, alpha or confidence mismatch");
        }
    }
    if (valid[0].front()[0] != 0.25f || valid[0].back()[0] != 0.75f ||
        !(valid[0][11][0] > reset[0][11][0] && valid[0][12][0] < reset[0][12][0] &&
          valid[1][11][0] > 0)) {
        throw std::runtime_error("temporal edge did not retain both scene and history");
    }
}

// An HDR step crosses the middle of a 16x16 tile. History has a different
// exposure and a third color inside the range of the two edge colors.
void checkTemporal(id<MTLCommandQueue> queue, Pipeline pipeline) {
    using Plane = std::vector<Pixel>;
    auto texture = [&](Word side, const Plane& values = {}) {
        auto desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                               width:side
                                                              height:side
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        auto image = [queue.device newTextureWithDescriptor:desc];
        if (!values.empty()) {
            [image replaceRegion:MTLRegionMake2D(0, 0, side, side)
                     mipmapLevel:0
                       withBytes:values.data()
                     bytesPerRow:side * sizeof(Pixel)];
        }
        return image;
    };
    Plane scene(16 * 16);
    for (size_t i = 0; i < scene.size(); ++i) {
        scene[i] = {_Float16(i % 16 < 8 ? 0.25f : 0.75f), 0.5f, 0.125f, 0.5f};
    }
    auto color = texture(16, scene), zero = texture(16, Plane(16 * 16));
    auto one = texture(16, Plane(16 * 16, Pixel{1, 0, 0, 0}));
    auto history = texture(24, Plane(24 * 24, Pixel{1, 1, 0.25f, 0}));
    auto output = texture(24), detail = texture(24), next = texture(24);
    auto desc = [MTLSamplerDescriptor new];
    desc.minFilter = desc.magFilter = MTLSamplerMinMagFilterLinear;
    desc.sAddressMode = desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    auto sampler = [queue.device newSamplerStateWithDescriptor:desc];
    auto evaluate = [&](Word reset, id<MTLTexture> confidence) {
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        float previous = 2, current[] = {4, .25f};
        Word params[48]{};
        params[25] = reset;
        params[41] = 1;
        View ranges[8]{};
        ranges[0].size = sizeof(previous);
        ranges[2].size = sizeof(current);
        ranges[6].size = sizeof(params);
        [enc setBytes:&previous length:sizeof(previous) atIndex:0];
        [enc setBytes:current length:sizeof(current) atIndex:1];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc setBytes:ranges length:sizeof(ranges) atIndex:30];
        id<MTLTexture> inputs[] = {zero,       color,   zero, zero, zero,
                                   confidence, history, zero, zero, zero};
        [enc setTextures:inputs withRange:NSMakeRange(0, 10)];
        [enc setTexture:output atIndex:15];
        [enc setTexture:detail atIndex:16];
        [enc setTexture:next atIndex:18];
        [enc setSamplerState:sampler atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(3, 3, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        }
        TemporalOutputs result;
        size_t index = 0;
        for (auto image : {output, detail, next}) {
            auto& pixels = result[index++];
            pixels.resize(24 * 24);
            [image getBytes:pixels.data()
                bytesPerRow:24 * sizeof(Pixel)
                 fromRegion:MTLRegionMake2D(0, 0, 24, 24)
                mipmapLevel:0];
        }
        return result;
    };
    auto reset = evaluate(1, one);
    auto valid = evaluate(0, one);
    if (reset != evaluate(0, zero) || valid != evaluate(0, one)) {
        throw std::runtime_error("history leaked through reset or disocclusion");
    }
    verifyTemporal(reset, valid);
}

int run(id<MTLDevice> device, const std::string& code) {
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    auto library = [device newLibraryWithSource:@(code.c_str()) options:options error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    auto make = [&](NSString* name) {
        NSError* failure = nil;
        auto fn = [library newFunctionWithName:name];
        auto pipeline = [device newComputePipelineStateWithFunction:fn error:&failure];
        if (!pipeline) {
            throw std::runtime_error(failure.localizedDescription.UTF8String);
        }
        return pipeline;
    };
    auto count = make(@"histogram"), prefix = make(@"prefix"), scatter = make(@"scatter");
    for (Pipeline p : {count, prefix, scatter}) {
        if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 1024) {
            return 77;
        }
    }
    auto data = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    auto queue = [device newCommandQueue];
    checkDepthAlias(queue, make(@"depthMax"), make(@"readDepth"));
    checkTemporal(queue, make(@"temporal"));
    std::mt19937 random(54637);
    for (Word trial = 0; trial < 64; ++trial) {
        @autoreleasepool {
            Buffer input(bytes / 4, 0xcdcdcdcdu);
            auto expected = fixture(trial, input, random);
            std::memcpy(data.contents, input.data(), bytes);
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            dispatch(enc, count, data, {bounds, config, table, counts}, groups, 1024);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            dispatch(enc, prefix, data, {config, indirect, starts, counts}, 1, 25);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            dispatch(enc, scatter, data, {config, table, bounds, counts, starts}, groups, 1024);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            }
            auto actual = static_cast<Word*>(data.contents);
            for (size_t i = 0; i < expected.size(); ++i) {
                if (actual[i] != expected[i]) {
                    std::fprintf(stderr, "trial %u byte %zu got %08x expected %08x\n", trial, i * 4,
                                 actual[i], expected[i]);
                    return 1;
                }
            }
        }
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc != 2) {
                throw std::runtime_error("expected the Leonida pack directory");
            }
            auto device = MTLCreateSystemDefaultDevice();
            if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) {
                return 77;
            }
            return run(device, source(argv[1]));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
