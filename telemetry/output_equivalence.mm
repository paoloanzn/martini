#import "presentation/present_planes.hpp"
#include "shader_translation/metal_program.hpp"
#import "telemetry/frame_events.hpp"

#import <Foundation/Foundation.h>
#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace {
using namespace martini;
namespace fs = std::filesystem;
void expect(bool success, const char* what) {
    if (!success) {
        throw std::runtime_error(what);
    }
}
struct Check {
    std::set<unsigned> submitted, completed;
    bool upload = false, clean = false;
    void consume(NSDictionary* row) {
        const auto frame = [row[@"frame"] unsignedIntValue];
        id event = row[@"event"];
        if ([event isEqual:@"submit"]) {
            expect(submitted.insert(frame).second, "duplicate submit");
        }
        if ([event isEqual:@"complete"]) {
            expect(completed.insert(frame).second, "duplicate GPU completion");
            expect([row[@"ok"] boolValue], "failed command");
            expect([row[@"gpu_end_ns"] unsignedLongLongValue] >=
                       [row[@"gpu_start_ns"] unsignedLongLongValue],
                   "invalid GPU interval");
        }
        if ([event isEqual:@"memory"]) {
            upload = [row[@"uploaded_bytes"] unsignedLongLongValue] == 32 * 4;
        }
        if ([event isEqual:@"end"]) {
            clean = [row[@"dropped"] intValue] == 0;
        }
        expect(![event isEqual:@"display"], "offscreen frames reported as displayed");
    }
};
void verify(const std::string& path) {
    Check check;
    std::ifstream input(path);
    std::string line;
    while (std::getline(input, line)) {
        @autoreleasepool {
            NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
            id row = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            expect([row isKindOfClass:NSDictionary.class], "malformed JSONL");
            check.consume(row);
        }
    }
    expect(check.clean && check.upload, "log missing end or upload accounting");
    expect(check.completed == check.submitted && check.completed.size() == 32, "missing frame IDs");
}
id<MTLTexture> solid(id<MTLDevice> device, uint32_t color) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:2
                                                                  height:1
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    auto texture = [device newTextureWithDescriptor:desc];
    uint32_t pair[]{color, color};
    [texture replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:pair bytesPerRow:8];
    return texture;
}
void testComposite() {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto buffer = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLTexture> planes[] = {solid(device, 0xff0000ff), solid(device, 0x80ff0000)};
    PresentPlanes display;
    id<CAMetalDrawable> drawable = nil;
    expect(display.compose(command, planes, drawable, nullptr, 1) && !drawable,
           "offscreen two-plane composite");
    auto read = [command blitCommandEncoder];
    [read copyFromTexture:display.offscreen()
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(2, 1, 1)
                        toBuffer:buffer
               destinationOffset:0
          destinationBytesPerRow:256
        destinationBytesPerImage:0];
    [read endEncoding];
    [command commit];
    [command waitUntilCompleted];
    auto* words = static_cast<uint32_t*>(buffer.contents);
    expect(command.status == MTLCommandBufferStatusCompleted && words[0] == 0xff7f0080 &&
               words[1] == words[0],
           "premultiplied output from straight alpha");
}
id<MTLFunction> translateStage(id<MTLDevice> device, shader::Program::Stage kind,
                               std::initializer_list<uint32_t> code, uint32_t address = 0) {
    auto ssa = shader::buildValues(
        {reinterpret_cast<const uint8_t*>(code.begin()), code.size() * 4}, true, 8);
    auto program = shader::metalProgram(kind, ssa, {}, address);
    auto options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    NSError* error = nil;
    auto library =
        [device newLibraryWithSource:[NSString stringWithUTF8String:program.source.c_str()]
                             options:options
                               error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    return [library
        newFunctionWithName:kind == shader::Program::vs ? @"guest_vertex" : @"guest_fragment"];
}
template <unsigned Width = 64, size_t N>
std::array<float, Width> wavePixels(const uint32_t (&words)[N], unsigned localGranules = 0) {
    auto* bytes = reinterpret_cast<const uint8_t*>(words);
    shader::Program stage{shader::Program::cs, 64, 8, 16, {bytes, bytes + sizeof(words)}};
    stage.threads = {Width, 1, 1};
    stage.configuration = (2 << 1) | (1 << 11) | (localGranules << 15);
    stage.roots.push_back({3, 0, 1, 0, 0, 0});
    auto source =
        shader::computeProgram(stage, shader::buildValues(stage.code, true, stage.vectorRegisters));
    expect(source.images.size() == 1 && source.images[0].writable, "compute destination");
    auto device = MTLCreateSystemDefaultDevice();
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@(source.source.c_str()) options:nil error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    auto pipeline =
        [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"guest_compute"]
                                              error:&error];
    expect(pipeline != nil, "compute pipeline");
    auto spec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:Width
                                                                  height:1
                                                               mipmapped:NO];
    spec.usage = MTLTextureUsageShaderWrite;
    spec.storageMode = MTLStorageModeShared;
    auto target = [device newTextureWithDescriptor:spec];
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:target atIndex:0];
    if (!source.buffers.empty()) {
        expect(source.buffers.size() == 1 && source.buffers.front().offset == 32 &&
                   source.formatted == 1,
               "formatted buffer binding");
        std::array<float, 65> data{};
        for (unsigned i = 0; i < data.size(); i++) {
            data[i] = float(i + 1);
        }
        auto input = [device newBufferWithBytes:data.data()
                                         length:sizeof(data)
                                        options:MTLResourceStorageModeShared];
        [encoder setBuffer:input offset:0 atIndex:0];
        uint32_t ranges[] = {4, 60 * 4, 4, 0x104, 0, 0, 60, 0};
        [encoder setBytes:ranges length:sizeof(ranges) atIndex:30];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(source.groupsPerDispatch, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(Width / source.groupsPerDispatch, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    expect(command.status == MTLCommandBufferStatusCompleted, "wave branch submission");
    std::array<float, Width> values{};
    [target getBytes:values.data()
         bytesPerRow:sizeof(values)
          fromRegion:MTLRegionMake2D(0, 0, Width, 1)
         mipmapLevel:0];
    return values;
}
void testMeshTriangle(bool allocated, bool paired = false) {
    // Lane bits 0 and 1 choose the corners of a covering triangle. Only
    // three vertices and one primitive are declared for this 64-lane wave.
    uint32_t words[] = {0xbefe04c1, 0x7e0c0505, 0xbf06a006, 0x850780f2, 0xbefc03ff, 0x1003,
                        0xbf900009, 0xd7650001, 0x020100c1, 0xd7660001, 0x020202c1, 0x36040281,
                        0x36060282, 0x7e040d02, 0x7e060d03, 0xd54b0002, 0x03cded02, 0xd54b0003,
                        0x03cde903, 0x7e080280, 0x7e0a0207, 0x7e0c02ff, 0x200400,   0xf80008cf,
                        0x05040302, 0xf8000941, 0x6,        0xbf810000};
    if (!allocated) {
        words[5] = 0;
    }
    auto* bytes = reinterpret_cast<const uint8_t*>(words);
    shader::Program stage{shader::Program::ms, 64, 8, 16, {bytes, bytes + sizeof(words)}};
    stage.mesh = {64, 6, 2, 2, 0, 0, 32};
    if (paired) {
        // Wave 1 publishes the group offset; wave 0 clears its own copy,
        // rendezvous at two distinct barrier PCs, then reloads lane zero.
        uint32_t prefix[] = {0xbefe0481, 0x8709ff03, 0x0f000000, 0x7e100280, 0xbf840004, 0xd8340004,
                             0x00000508, 0xbf8a0000, 0xbf820004, 0x7e0a0280, 0xbf8a0000, 0xd8d80004,
                             0x05000008, 0xbf8cc07f, 0x7e0c0505, 0xbefe04c1};
        auto start = reinterpret_cast<const uint8_t*>(prefix);
        stage.code.erase(stage.code.begin(), stage.code.begin() + 8);
        stage.code.insert(stage.code.begin(), start, start + sizeof(prefix));
        stage.mesh.threads = 128;
        stage.mesh.localBytes = 8;
        stage.vectorRegisters = 12;
    }
    auto graph = shader::buildValues(stage.code, true, stage.vectorRegisters);
    auto source = shader::computeProgram(stage, graph);
    auto device = MTLCreateSystemDefaultDevice();
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@(source.source.c_str()) options:nil error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    auto d = [MTLMeshRenderPipelineDescriptor new];
    d.meshFunction = [library newFunctionWithName:@"guest_mesh"];
    d.fragmentFunction = translateStage(
        device, shader::Program::ps, {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100, 0xbf810000});
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto pipeline = [device newRenderPipelineStateWithMeshDescriptor:d
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&error];
    if (!pipeline) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    auto spec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:8
                                                                  height:8
                                                               mipmapped:NO];
    spec.usage = MTLTextureUsageRenderTarget;
    spec.storageMode = MTLStorageModeShared;
    auto target = [device newTextureWithDescriptor:spec];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto encoder = [command renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:pipeline];
    [encoder drawMeshThreadgroups:MTLSizeMake(2, 1, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(stage.mesh.threads, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    expect(command.status == MTLCommandBufferStatusCompleted, "mesh draw failed");
    std::array<uint32_t, 64> pixels{};
    [target getBytes:pixels.data()
         bytesPerRow:32
          fromRegion:MTLRegionMake2D(0, 0, 8, 8)
         mipmapLevel:0];
    expect(std::ranges::all_of(
               pixels, [allocated](auto pixel) { return pixel == (allocated ? 0xff0000ffu : 0u); }),
           "mesh raster coverage");
}
void testWaveBranch() {
    // Lane x tests 31 < x. Only the upper SIMD group votes true. The wave
    // must write 1 in every lane, including the group whose local vote is zero.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, // s_load_dwordx8 s[8:15],s[0:1],0
                              0x7d82009f,             // v_cmp_lt_u32 31, v0
                              0xbf860002, 0x7e0402f2, 0xbf820001,
                              0x7e0402f4, 0xf0201108, 0x00020200, // image_store v2, v[0:1], s[8:15]
                              0xbf810000};
    auto values = wavePixels(words);
    expect(std::ranges::all_of(values, [](float n) { return n == 1.f; }),
           "wave64 branch differs between SIMD groups");
}
void testHalfModes() {
    // 1 + 0x1888 / 2^23 rounds down to 1 with RTZ but up by a half ULP step
    // with nearest-even. Retain the high word across both partial writes.
    for (auto mode : {0u, 3u}) {
        const uint32_t words[] = {0xf40c0200, 0xfa000000, 0xba800881, mode,
                                  0x7e0402ff, 0x3f801888, 0x7e041502, 0x7e041702,
                                  0xf0201108, 0x00020200, 0xbf810000};
        auto values = wavePixels(words);
        auto expected = mode == 3 ? 1.f : 1.f + 1.f / 1024.f;
        expect(std::ranges::all_of(values, [=](float x) { return x == expected; }),
               "half rounding");
    }
}
void testPlacedHalf() {
    // Convert 1.0 to half (0x3c00) in either word, padding or preserving the other.
    const std::pair<uint32_t, uint32_t> cases[] = {{0x00060403u, 0x3c00u},
                                                   {0x00061403u, 0x40003c00u},
                                                   {0x00060503u, 0x3c000000u},
                                                   {0x00061503u, 0x3c001234u}};
    for (auto [sdwa, result] : cases) {
        const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x7e0402ff, 0x40001234, 0x7e0602f2,
                                  0x7e0414f9, sdwa,       0xf0201108, 0x00020200, 0xbf810000};
        auto pixels = wavePixels(words);
        expect(std::ranges::all_of(pixels,
                                   [=](float v) { return std::bit_cast<uint32_t>(v) == result; }),
               "half destination word");
    }
}
void testIndependentWaves() {
    // In one logical 128-thread group, only wave 1 has a lane above 63.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x7d8200bf, 0xbf860002, 0x7e0402f2,
                              0xbf820001, 0x7e0402f4, 0xf0201108, 0x00020200, 0xbf810000};
    auto values = wavePixels<128>(words);
    for (size_t n = 0; n < values.size(); ++n) {
        expect(values[n] == (n < 64 ? 2.f : 1.f), "independent wave64 vote");
    }
}
void testSharedWaves() {
    // Each lane stores its index, waits for all 128 stores, then reads
    // the corresponding lane of the other wave (byte address XOR 256).
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x340a0082, 0xd8340000,
                              5,          0xbf8cc07f, 0xbf8a0000, 0x3a0a0aff,
                              0x100,      0xd8d80000, 0x02000005, 0xbf8cc07f,
                              0x7e040d02, 0xf0201108, 0x00020200, 0xbf810000};
    auto values = wavePixels<128>(words, 1);
    for (size_t n = 0; n < values.size(); ++n) {
        expect(values[n] == float(n ^ 64u), "compute shared memory barrier");
    }
}
void testPairedSharedWaves() {
    // Two 512-byte planes. Reverse the read offsets and sum both values.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x7e0802f2, 0x340a0082, 0xd8388000,
                              0x00040005, 0xbf8cc07f, 0xbf8a0000, 0x3a0a0aff, 0x100,
                              0xd8dc0080, 0x02000005, 0xbf8cc07f, 0x7e060d03, 0x06040702,
                              0xf0201108, 0x00020200, 0xbf810000};
    auto values = wavePixels<128>(words, 2);
    for (size_t n = 0; n < values.size(); ++n) {
        expect(values[n] == float(n ^ 64u) + 1.f, "paired LDS offsets");
    }
}
void testBufferFetch() {
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0xf4080400, 0xfa000020,
                              0xe0002000, 0x80040200, 0xe0302000, 0x80040300,
                              0x06040503, 0xf0201108, 0x00020200, 0xbf810000};
    auto values = wavePixels(words);
    for (size_t i = 0; i < values.size(); i++) {
        expect(values[i] == (i < 60 ? 2 * float(i + 2) : 0), "typed and indexed reads");
    }
}
void testMaskedWave() {
    // First write all lanes. Save exec, select lanes 49..63, expand the
    // selected quads to 48..63, then restore and narrow to lanes 0..29.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x7e0402f2, 0xf0201108, 0x00020200,
                              0x7d8200b0, 0xbe84246a, 0xbefe0a7e, 0x7e0402f4, 0xf0201108,
                              0x00020200, 0xbefe0404, 0x7da8009e, 0x7e0402f0, 0xf0201108,
                              0x00020200, 0xbf810000};
    auto values = wavePixels(words);
    for (size_t i = 0; i < values.size(); i++) {
        expect(values[i] == (i < 30   ? 0.5f
                             : i < 48 ? 1.f
                                      : 2.f),
               "saveexec/whole quad/masked write");
    }
}
id<MTLFunction> attributedVertex(id<MTLDevice> device) {
    const uint32_t shaderWords[] = {0xbe842104, 0xf80008cf, 0x07060504,
                                    0xf800020f, 0x0b0a0908, 0xbf810000};
    constexpr shader::VertexAttribute attributes[] = {{6, 0, 15, 4}, {6, 1, 15, 8}};
    auto ssa = shader::buildValues(
        {reinterpret_cast<const uint8_t*>(shaderWords), sizeof(shaderWords)}, true, 12);
    auto program = shader::metalProgram(shader::Program::vs, ssa, {}, 0, attributes);
    expect(program.buffers.size() == 2 && program.buffers[0].attribute &&
               program.buffers[1].slot == 1,
           "vertex fetch attributes");
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@(program.source.c_str()) options:nil error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    return [library newFunctionWithName:@"guest_vertex"];
}
void attributeData(id<MTLDevice> device, id<MTLRenderCommandEncoder> draw) {
    struct Vertex {
        float x, y, z;
        uint32_t color;
    };
    constexpr Vertex data[] = {
        {-1, -1, 0, 0xff0080ff}, {3, -1, 0, 0xff0080ff}, {-1, 3, 0, 0xff0080ff}};
    auto buffer = [device newBufferWithBytes:data
                                      length:sizeof(data)
                                     options:MTLResourceStorageModeShared];
    [draw setVertexBuffer:buffer offset:0 atIndex:0];
    [draw setVertexBuffer:buffer offset:0 atIndex:1];
    uint32_t ranges[] = {0, 48, 16, 0x304, 0, 0, 0, 0, 12, 36, 16, 0x30401, 0, 0, 0, 0};
    [draw setVertexBytes:ranges length:sizeof(ranges) atIndex:30];
}
void arrayData(id<MTLDevice> device, id<MTLRenderCommandEncoder> draw) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:8
                                                                  height:8
                                                               mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = 2;
    desc.storageMode = MTLStorageModeShared;
    auto texture = [device newTextureWithDescriptor:desc];
    for (size_t slice = 0; slice < 2; ++slice) {
        std::array<uint32_t, 64> data{};
        for (size_t n = 0; n < data.size(); ++n) {
            data[n] = slice ? 0xff880000u + uint32_t(n) : 0xff00ff00;
        }
        [texture replaceRegion:MTLRegionMake2D(0, 0, 8, 8)
                   mipmapLevel:0
                         slice:slice
                     withBytes:data.data()
                   bytesPerRow:32
                 bytesPerImage:256];
    }
    [draw setFragmentTexture:texture atIndex:0];
}
void verifyPixels(const std::array<uint32_t, 64>& pixels, bool position, bool array) {
    for (size_t n = 0; n < pixels.size(); n++) {
        uint32_t expected = 0xff0080ff;
        if (position) {
            expected = 0xff000000 | (n % 8 ? 255 : 128) | (n / 8 ? 0xff00 : 0x8000);
        }
        if (array) {
            expected = 0xff880000u + uint32_t(n);
        }
        expect(pixels[n] == expected, "translated fragment pixels");
    }
}
void testPixelProgram(bool position, bool attributed = false, bool array = false) {
    // Set RGB to 1, 0.5, 0; alpha to 1. The readback checks every channel.
    auto device = MTLCreateSystemDefaultDevice();
    auto descriptor = [MTLRenderPipelineDescriptor new];
    // Equal operands take the true path, 0.5 >= 1 takes the false path.
    // Pack both results for the same render target as the mixed-precision pair.
    descriptor.fragmentFunction =
        translateStage(device, shader::Program::ps,
                       {0xc8080000, 0xc8090001, 0x7c0c04f2, 0x7e0a02f2, 0x02040a80, 0x7c0c0af0,
                        0x020c0af0, 0x5e060d02, 0xcc210004, 0x02010102, 0xcc220004, 0x0201e502,
                        0xf8000c0f, 0x00000403, 0xbf810000});
    if (position) {
        // Barycentrics occupy v0-v1, so X and Y follow at v2 and v3.
        descriptor.fragmentFunction =
            translateStage(device, shader::Program::ps,
                           {0x7e080280, 0x7e0a02f2, 0xf800080f, 0x05040302, 0xbf810000}, 0x302);
    }
    // The guest vertex program covers the target with one triangle. Start with
    // (vertexId & 1, vertexId & 2), convert to floats and scale to clip space.
    descriptor.vertexFunction =
        translateStage(device, shader::Program::vs,
                       {0x36020081, 0x36040082, 0x7e020d01, 0x7e040d02, 0x100202f6, 0x100404f4,
                        0x060202f3, 0x060404f3, 0x7e060280,
                        // Signed overflow sets SCC. The fall-through would set W to zero.
                        0x810f81ff, 0x7fffffff, 0xbf850002, 0x7e080280, 0xbf820001, 0x7e0802f2,
                        0xf80000cf, 0x04030201, 0xf8000a0f, 0x04040404, 0xbf810000});
    if (attributed) {
        descriptor.vertexFunction = attributedVertex(device);
        descriptor.fragmentFunction =
            translateStage(device, shader::Program::ps,
                           {0xc8080000, 0xc8090001, 0xc80c0100, 0xc80d0101, 0xc8100200, 0xc8110201,
                            0xc8140300, 0xc8150301, 0xf800080f, 0x05040302, 0xbf810000});
    }
    if (array) {
        // v2 contains the screen position packed as two unsigned halfwords.
        // Mask X and Y independently. Select slice one via a uniform conversion.
        descriptor.fragmentFunction =
            translateStage(device, shader::Program::ps,
                           {0xf40c0604, 0xfa000000, 0x7e0602bf, 0x361006f9, 0x06040602, 0x361206f9,
                            0x06050602, 0x7e140ef2, 0x7e16050a, 0x7e14020b, 0xf0000f28, 0x00060408,
                            0xf800080f, 0x07060504, 0xbf810000},
                           0x8002);
    }
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError* error = nil;
    auto state = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!state) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    auto spec = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:8
                                                                  height:8
                                                               mipmapped:NO];
    spec.storageMode = MTLStorageModeShared;
    spec.usage = MTLTextureUsageRenderTarget;
    auto output = [device newTextureWithDescriptor:spec];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = output;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    auto queue = [device newCommandQueue];
    auto commands = [queue commandBuffer];
    auto draw = [commands renderCommandEncoderWithDescriptor:pass];
    [draw setRenderPipelineState:state];
    if (array) {
        arrayData(device, draw);
    }
    if (attributed) {
        attributeData(device, draw);
    }
    [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [draw endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    std::array<uint32_t, 64> pixels{};
    [output getBytes:pixels.data()
         bytesPerRow:32
          fromRegion:MTLRegionMake2D(0, 0, 8, 8)
         mipmapLevel:0];
    expect(commands.status == MTLCommandBufferStatusCompleted, "translated fragment command");
    verifyPixels(pixels, position, array);
}
void testRender() {
    char dir[] = "/tmp/martini-output.XXXXXXXX";
    expect(mkdtemp(dir) != nullptr, "cannot create scratch folder");
    Tick digest = 0;
    for (auto mode : {Mode::off, Mode::light, Mode::deep}) {
        @autoreleasepool {
            RenderOptions options{mode, std::string(dir) + "/frames.jsonl", {}, 32, false, true};
            auto result = render(options);
            expect(result.frames == 32 && result.completed == 32, "incomplete render");
            if (mode == Mode::off) {
                digest = result.digest;
                expect(!fs::exists(options.report), "disabled telemetry wrote a report");
            } else {
                expect(digest != 0 && result.digest == digest, "telemetry changed rendered output");
                verify(options.report);
                fs::remove(options.report);
            }
        }
    }
    fs::remove(dir);
}
} // namespace
int main() {
    @autoreleasepool {
        if (!MTLCreateSystemDefaultDevice()) {
            return 77;
        }
        try {
            testComposite();
            testPixelProgram(false);
            testPixelProgram(true);
            testPixelProgram(false, true);
            testPixelProgram(false, false, true);
            testMeshTriangle(true);
            testMeshTriangle(false);
            testMeshTriangle(true, true);
            testMeshTriangle(false, true);
            testWaveBranch();
            testHalfModes();
            testPlacedHalf();
            testIndependentWaves();
            testSharedWaves();
            testPairedSharedWaves();
            testMaskedWave();
            testBufferFetch();
            testRender();
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
