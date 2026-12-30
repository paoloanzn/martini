#import "metal_graphics/queue_dependencies.hpp"
#import "metal_graphics/render_targets.hpp"
#import "presentation/present_planes.hpp"
#include "shader_translation/metal_program.hpp"
#import "telemetry/frame_events.hpp"

#import <AppKit/AppKit.h>
#include <algorithm>
#include <bit>
#include <filesystem>
#include <format>
#include <fstream>
#include <ranges>
#include <semaphore>
#include <set>
#include <stdexcept>
#include <thread>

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
    bool upload = false, clean = false, overhead = false, supported = false;
    unsigned stages = 0, missing = 0, threads = 0;
    void consume(NSDictionary* row) {
        const auto frame = [row[@"frame"] unsignedIntValue];
        id event = row[@"event"];
        if ([event isEqual:@"device"]) {
            supported = [row[@"timestamp"] boolValue] && [row[@"stage"] boolValue];
        }
        if ([event isEqual:@"interval"] && [row[@"stage"] isEqual:@"encoding"]) {
            threads += [row[@"thread"] unsignedLongLongValue] != 0;
        }
        if ([event isEqual:@"profile"]) {
            if ([row[@"stage"] hasPrefix:@"gpu_"]) {
                ++stages;
                expect([row[@"command"] intValue] == 1 &&
                           [row[@"ts_ns"] unsignedLongLongValue] >
                               [row[@"start_ns"] unsignedLongLongValue],
                       "invalid stage range");
            }
            if ([row[@"stage"] isEqual:@"missing_gpu"]) {
                missing += [row[@"amount"] unsignedIntValue];
            }
        }
        if ([event isEqual:@"overhead"]) {
            overhead = true;
            expect([row[@"lost"] intValue] == 0, "profiler overflow");
        }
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
void verify(const std::string& path, Mode mode) {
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
    expect(check.threads == 32 && check.overhead == (mode == Mode::deep),
           "missing thread IDs or unexpected deep profile");
    if (mode == Mode::deep && check.supported) {
        std::printf("Timestamp intervals: %u measured, %u unavailable\n", check.stages,
                    check.missing);
        expect(check.stages > 0, "no calibrated GPU timestamps");
    } else {
        expect(!check.stages, "unexpected GPU sampling");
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
void testSubmitJobs() {
    using Jobs = xbox::SubmitJobs;
    for (auto options : {Jobs::Options{false}, Jobs::Options{}, Jobs::Options{true, true},
                         Jobs::Options{true, false, 1}}) {
        std::vector<unsigned> seen;
        Jobs jobs(options);
        for (unsigned n = 0; n < 128; n++) {
            auto kind = n % 3 ? Jobs::Kind::work : Jobs::Kind::present;
            expect(jobs.send(kind, [&seen, n] { seen.push_back(n); }), "submit job rejected");
        }
        jobs.flush();
        expect(seen.size() == 128 && std::ranges::equal(seen, std::views::iota(0u, 128u)),
               "submission order");
        jobs.finish();
        expect(!jobs.send(Jobs::Kind::work, [] {}), "late submit after shutdown");
    }
}
void testFrameLookahead() {
    using Jobs = xbox::SubmitJobs;
    Jobs jobs({true, true});
    std::binary_semaphore running(0), release(0), queued(0), started(0);
    jobs.send(Jobs::Kind::present, [&] {
        running.release();
        release.acquire();
    });
    running.acquire();
    std::jthread submit([&] {
        started.release();
        jobs.send(Jobs::Kind::present, [] {});
        queued.release();
    });
    started.acquire();
    bool early = queued.try_acquire_for(std::chrono::milliseconds(10));
    release.release();
    submit.join();
    jobs.flush();
    expect(!early && queued.try_acquire(), "lookahead must wait for previous present");
}
void testPoolRegistrations() {
    xbox::MetalBackend backend;
    expect(backend.open(MTLCreateSystemDefaultDevice()), "open for pool registrations");
    constexpr size_t page = 65536;
    void* bytes = nullptr;
    expect(!posix_memalign(&bytes, page, 2 * page), "aligned guest pool");
    std::shared_ptr<uint8_t> owner(static_cast<uint8_t*>(bytes), std::free);
    std::weak_ptr<xbox::MetalBuffer> original;
    @autoreleasepool {
        auto first = backend.wrap(bytes, 2 * page, owner);
        auto alias = backend.wrap(bytes, 2 * page, {owner, owner.get() + page});
        expect(first && first == alias, "overlapping commands share the physical registration");
        auto start = reinterpret_cast<uintptr_t>(bytes);
        expect(backend.registered(start, 2 * page, owner) == first &&
                   !backend.registered(start + page, page, owner),
               "admission must hold the exact range, not a suffix");
        auto suffix = backend.wrap(owner.get() + page, page, owner, true);
        expect(suffix == first && uintptr_t(owner.get() + page) - suffix->base == page,
               "a contained suffix shares the physical registration with a byte bias");
        auto exact = backend.wrap(owner.get() + page, page, owner);
        expect(exact && exact != first && exact->length == page, "exact suffix keeps its bounds");
        auto smaller = backend.wrap(bytes, page, owner);
        expect(smaller && smaller->length == page && first != smaller, "pool view bounds");
        auto other = std::shared_ptr<uint8_t>(owner.get(), [owner](uint8_t*) {});
        expect(!backend.registered(start, 2 * page, other),
               "a new physical owner cannot borrow a previous admission");
        auto replaced = backend.wrap(bytes, 2 * page, other);
        expect(replaced && replaced != first, "physical owner is part of the registration key");
        original = replaced;
    }
    expect(original.expired(), "a registration does not pin retired buffers");
}
void testNaturalDrain() {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = xbox::MetalQueue::make(device, true);
    auto gate = [device newSharedEvent];
    auto finished = [device newSharedEvent];
    auto command = [queue commandBuffer];
    [command encodeWaitForEvent:gate value:1];
    auto before = xbox::MetalQueue::checkpoint(command, "before");
    [command encodeSignalEvent:finished value:1];
    auto after = xbox::MetalQueue::checkpoint(command, "after");
    expect(before && before == after && before.signaledValue == 0, "one private progress timeline");
    xbox::MetalQueue::owe(command, finished, 1);
    xbox::MetalQueue::commit(command);
    std::jthread producer([gate] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        gate.signaledValue = 1;
    });
    expect(xbox::MetalQueue::drain(), "drain must observe native completion");
    expect(after.signaledValue == 2, "GPU reached both checkpoints");
    expect(finished.signaledValue == 1, "drain must preserve an in-flight producer's timeline");
}
void testIndependentValueEvents(bool readsGuest) {
    using Dependencies = xbox::QueueDependencies;
    auto device = MTLCreateSystemDefaultDevice();
    auto gate = [device newSharedEvent];
    auto values = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
    auto base = reinterpret_cast<uint64_t>(values.contents);
    xbox::SubmitJobs jobs({false});
    Dependencies dependencies([] { return martini::now(); });
    auto producer = [&](unsigned offset) {
        auto queue = [device newCommandQueue];
        auto command = [queue commandBuffer];
        if (!offset) {
            [command encodeWaitForEvent:gate value:1];
        }
        auto blit = [command blitCommandEncoder];
        [blit fillBuffer:values range:NSMakeRange(offset, 4) value:1];
        [blit endEncoding];
        for (unsigned i = 0; i < 4; ++i) {
            Dependencies::noteWrite(command, base + offset + i, 1, 1);
        }
        dependencies.submit(command);
        return command;
    };
    auto slow = producer(0);
    xbox::MetalFence::Point point;
    std::atomic_uint observed = UINT32_MAX;
    Dependencies::Segment consumer;
    consumer.readsGuest = readsGuest;
    consumer.waits.push_back({xbox::MemoryPoint::compare, 4, base, 0x01010101, UINT32_MAX, 7});
    consumer.encode = [&](auto waits) {
        if (readsGuest) {
            observed = *static_cast<uint32_t*>(values.contents);
        } else if (waits.size() == 1) {
            point = waits.front();
        }
        return Dependencies::Encoded{};
    };
    dependencies.schedule(jobs, [device newCommandQueue], { std::move(consumer) });
    auto fast = producer(4);
    [fast waitUntilCompleted];
    bool early = readsGuest ? observed.load() != UINT32_MAX : point.reached();
    gate.signaledValue = 1;
    [slow waitUntilCompleted];
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (readsGuest && observed == UINT32_MAX && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    dependencies.finish();
    if (readsGuest) {
        expect(!early && observed == 0x01010101, "CPU bindings wait for GPU-produced indices");
        return;
    }
    expect(!early && point.reached(), "unrelated queue must not release a pending GPU write");
}
void testOrderedValueWait(bool ordered) {
    using Dependencies = xbox::QueueDependencies;
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = xbox::MetalQueue::make(device, ordered);
    auto gate = [device newSharedEvent];
    auto buffer = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    auto& word = *static_cast<uint32_t*>(buffer.contents);
    word = 1;
    xbox::SubmitJobs jobs({false});
    Dependencies dependencies([] { return martini::now(); });
    auto command = [queue commandBuffer];
    [command encodeWaitForEvent:gate value:1];
    auto blit = [command blitCommandEncoder];
    [blit fillBuffer:buffer range:NSMakeRange(0, 4) value:0];
    [blit endEncoding];
    dependencies.submit(command);
    std::atomic_bool ran = false;
    Dependencies::Segment consumer;
    consumer.waits.push_back(
        {xbox::MemoryPoint::compare, 4, reinterpret_cast<uint64_t>(&word), 1, UINT32_MAX, 7});
    consumer.encode = [&](auto) {
        ran = true;
        return Dependencies::Encoded{};
    };
    dependencies.schedule(jobs, queue, {std::move(consumer)});
    bool early = ran.load();
    gate.signaledValue = 1;
    [command waitUntilCompleted];
    bool cleared = word == 0 && !ran.load();
    std::atomic_ref(word).store(1);
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ran && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    bool released = ran.load();
    dependencies.finish();
    expect(!early && cleared && released,
           "a wait must not consume a stale value before its writer");
}
void testTriangleInput() {
    using Backend = xbox::MetalBackend;
    std::array<uint8_t, 512> bytes{};
    auto put = [&](size_t offset, const auto& data) {
        std::memcpy(bytes.data() + offset, &data, sizeof(data));
    };
    Backend::GeometryInput::Read read = [&](uint64_t at, std::span<uint8_t> dest) {
        if (at >= bytes.size() || dest.size() > bytes.size() - at) {
            return false;
        }
        std::memcpy(dest.data(), bytes.data() + at, dest.size());
        return true;
    };
    constexpr Backend::Triangle plane{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    put(160, plane);
    Backend::GeometryInput input{0, 1, 0, 0, 6, 0, 3, 0, 160, 12};
    Backend::Triangle result{};
    expect(input.triangle(read, 0, result) && result == plane, "unindexed float3 geometry");
    input.indexCount = 3;
    input.indices = 64;
    input.indexFormat = 57;
    put(64, std::array<uint16_t, 3>{2, 1, 0});
    input.stride |= 0x8000;
    expect(input.triangle(read, 0, result) && result == plane, "swapped short indices");
    input.indexFormat = 42;
    input.stride = 12;
    put(64, std::array<uint32_t, 3>{0, 1, 3});
    expect(!input.triangle(read, 0, result), "outside vertex range");
    put(64, std::array<uint32_t, 3>{0, 1, 2});
    expect(input.triangle(read, 0, result) && result == plane, "32-bit triangle indices");
    // One block, one triangle, three relative indices. Mode zero reverses xyz.
    input.indexFormat = 53;
    input.vertexFormat = 16;
    input.stride = 8;
    put(64, std::array<uint32_t, 8>{1, 1, 0, 0, 0, 0, 0, (1 << 7) | (2 << 14)});
    put(96, std::array<uint16_t, 3>{0, 1, 2});
    put(144, Backend::Position{0.25f, 0.5f, 1});
    put(160, std::array<uint32_t, 6>{0, 1 << 16, 2, 0, 4 << 8, 0});
    expect(input.triangle(read, 0, result) && result == plane, "packed and quantized triangle");
    input.transform = 320;
    put(320, std::array<float, 12>{1, 0, 0, 3, 0, 1, 0, 2, 0, 0, 1, 1});
    expect(input.triangle(read, 0, result) && result[2] == Backend::Position{3, 2, 2},
           "guest triangle transform");
    put(92, uint32_t(1 << 21));
    expect(!input.triangle(read, 0, result), "nonexistent block");
    input.type = 1;
    expect(!input.triangle(read, 0, result), "procedural geometry");
    input.type = 0;
    input.indices = UINT64_MAX;
    expect(!input.triangle(read, 0, result), "outside mapped memory");
}
void testNativeRays(id<MTLDevice> device) {
    testTriangleInput();
    using Backend = xbox::MetalBackend;
    Backend backend;
    expect(backend.open(device), "open ray query backend");
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    constexpr uint64_t title = 0x10000;
    Backend::Triangle pair[]{
        {{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}}},
        {{{4, 0, 0}, {6, 0, 0}, {4, 2, 0}}},
    };
    Backend::Triangle other[]{{{{8, 0, 0}, {10, 0, 0}, {8, 2, 0}}}};
    Backend::Geometry geometries[]{pair, other};
    Backend::Instance instances[2];
    instances[0].transform[11] = 5;
    instances[0].mask = 1;
    instances[0].id = 0xabc123;
    instances[0].contribution = 7;
    instances[1].transform[11] = 2;
    instances[1].mask = 2;
    instances[1].id = 42;
    instances[1].contribution = 21;
    expect(!backend.topLevel(title) && !backend.structureHeader(title), "no implicit structure");
    expect(!backend.buildTriangles(command, title, {}, instances) &&
               !backend.buildTriangles(command, title, geometries, {}) &&
               !backend.buildTriangles(command, 0, geometries, instances),
           "empty or unnamed geometry rejected");
    Backend::Instance invalid;
    invalid.transform[0] = 0;
    expect(!backend.buildTriangles(command, title, geometries, {&invalid, 1}),
           "singular instance rejected");
    pair[0][0][0] = NAN;
    expect(!backend.buildTriangles(command, title, geometries, instances), "nonfinite vertex");
    pair[0][0][0] = 0;
    auto top = backend.buildTriangles(command, title, geometries, instances);
    if (!device.supportsRaytracing) {
        expect(!top, "unsupported device refused");
        return;
    }
    expect(top && !backend.topLevel(title), "record BLAS and TLAS privately");
    expect(!backend.prepareStructures({&top, 1}), "pending builds cannot be published");
    Backend::Ray rays[]{
        {{0.5f, 0.25f, 0}, 0, {0, 0, 1}, 10, 3}, {{4.5f, 0.25f, 0}, 0, {0, 0, 1}, 10, 1},
        {{8.5f, 0.25f, 0}, 0, {0, 0, 1}, 10, 2}, {{0.5f, 0.25f, 0}, 3, {0, 0, 1}, 10, 3},
        {{0.5f, 0.25f, 0}, 0, {0, 0, 1}, 1, 3},  {{0.5f, 0.25f, 0}, 0, {0, 0, 1}, 10, 4},
        {{9.9f, 0.25f, 0}, 0, {0, 0, 1}, 10, 3},
    };
    auto bad = rays[0];
    expect(!backend.traceRays([queue commandBuffer], top, rays), "no unready cross-command access");
    bad.direction = {};
    expect(!backend.traceRays(command, {}, rays) && !backend.traceRays(command, top, {}) &&
               !backend.traceRays(command, top, {&bad, 1}),
           "missing top level or invalid ray");
    bad = rays[0];
    bad.minimum = bad.maximum + 1;
    expect(!backend.traceRays(command, top, {&bad, 1}), "inverted ray interval");
    auto output = backend.traceRays(command, top, rays);
    expect(output != nil, "encode opaque intersections");
    [command commit];
    [command waitUntilCompleted];
    expect(command.status == MTLCommandBufferStatusCompleted, "execute ray queries");
    Backend::Prepared missing[]{top, {}};
    expect(!backend.prepareStructures(missing) && !backend.topLevel(title),
           "no partial structure publication");
    expect(backend.prepareStructures({&top, 1}) && backend.topLevel(title) == top &&
               backend.structureHeader(title) == top->header,
           "publish completed TLAS");
    auto invalidTable = std::make_shared<Backend::TopLevel>();
    invalidTable->title = title;
    invalidTable->header = top->header;
    invalidTable->structure = top->structure;
    invalidTable->places = top->places;
    invalidTable->offset = top->offset;
    invalidTable->children = top->children;
    invalidTable->instanceCount = top->instanceCount + 1;
    invalidTable->ready = true;
    Backend::Prepared badTable = invalidTable;
    expect(!backend.prepareStructures({&badTable, 1}) && backend.topLevel(title) == top &&
               !backend.traceRays([queue commandBuffer], badTable, rays),
           "undersized contribution table leaves published scene intact");
    auto hits = static_cast<const Backend::Hit*>(output.contents);
    for (unsigned i = 0; i < std::size(rays); ++i) {
        auto& hit = hits[i];
        if (i >= 4) {
            expect(hit.distance == -1 && hit.instance == UINT32_MAX, "range, mask or edge miss");
            continue;
        }
        unsigned k = i == 0 || i == 2;
        expect(hit.distance == instances[k].transform[11] && hit.u == 0.25f && hit.v == 0.125f,
               "translated hit and barycentrics");
        expect(hit.instance == k && hit.user == instances[k].id &&
                   hit.contribution == instances[k].contribution &&
                   hit.geometry == unsigned(i == 2) && hit.primitive == unsigned(i == 1),
               "hit IDs and instance contribution");
    }
}
void testDispatchGates() {
    using Backend = xbox::MetalBackend;
    auto device = MTLCreateSystemDefaultDevice();
    auto pipeline = Backend::recordFilter(device, false);
    expect(pipeline != nil, "compile the indirect record filter");
    auto queue = [device newCommandQueue];
    // Unrelated padding, an empty grid, one producer, an oversized grid and
    // a compute grid that must not receive the mesh-specific Y/Z repair.
    constexpr uint32_t data[] = {99, 0, 1, 1, 1, 1, 1, 4194305, 1, 1, 4, 0, 0};
    auto input = [device newBufferWithBytes:data
                                     length:sizeof(data)
                                    options:MTLResourceStorageModeShared];
    auto output = [device newBufferWithLength:200 options:MTLResourceStorageModeShared];
    auto command = [queue commandBuffer];
    auto enc = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [enc setComputePipelineState:pipeline];
    Backend::GateParams first[] = {{3, 3, 1, 0}, {4, 0}, {1, 10}, {7, 20}, {10, 30}};
    Backend::gatherGates(enc, input, output, first, 4);
    [enc dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    // Execute the first grid. Reuse the filter as the payload to write a
    // newly live {7,1,1} into the previously empty slot in the source.
    constexpr uint32_t source[] = {7, 1, 1};
    constexpr Backend::GateParams spec = {3, 3, 1, 0};
    [enc setBytes:source length:sizeof(source) atIndex:0];
    [enc setBytes:source length:sizeof(source) atIndex:1];
    [enc setBuffer:input offset:4 atIndex:2];
    [enc setBytes:spec.data() length:sizeof(spec) atIndex:3];
    [enc dispatchThreadgroupsWithIndirectBuffer:output
                           indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    Backend::GateParams after[] = {{3, 3, 2, 0}, {1, 40}};
    Backend::gatherGates(enc, input, output, after, 1);
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    expect(command.status == MTLCommandBufferStatusCompleted, "execute an indirect grid producer");
    auto* words = static_cast<const uint32_t*>(output.contents);
    constexpr uint32_t expected[][3] = {{1, 1, 1}, {0, 1, 1}, {0, 0, 0}, {4, 0, 0}, {14, 1, 1}};
    for (size_t i = 0; i < std::size(expected); ++i) {
        expect(!std::memcmp(words + i * 10, expected[i], sizeof(expected[i])),
               "gather irregular grids and revalidate after a producer");
    }
}
void testDispatchPrefix() {
    auto device = MTLCreateSystemDefaultDevice();
    auto pipeline = xbox::MetalBackend::dispatchScanner(device);
    expect(pipeline != nil, "compile the indirect dispatch scanner");
    auto queue = [device newCommandQueue];
    auto run = [&](uint32_t x, uint32_t z) {
        // Interleave records across two buffers. A live grid at index 3
        // must preserve even the zero at 4, whose inputs it could rewrite.
        const uint32_t a[] = {99, x, 1, 1, 4, 1, z, 0, 0, 0};
        const uint32_t b[] = {1, 0, 1, 0, 2, 1};
        auto output = [device newBufferWithLength:8 options:MTLResourceStorageModeShared];
        auto* result = static_cast<uint32_t*>(output.contents);
        result[0] = 5;
        result[1] = 0;
        auto command = [queue commandBuffer];
        auto enc = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:output offset:0 atIndex:1];
        auto batch = [&](auto& data, auto offsets) {
            [enc setBytes:data length:sizeof(data) atIndex:0];
            [enc setBytes:offsets.data() length:sizeof(offsets) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(offsets.size() / 2, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };
        batch(b, std::array<uint32_t, 4>{0, 1, 3, 2});
        batch(a, std::array<uint32_t, 6>{4, 3, 7, 4, 1, 0});
        [enc endEncoding];
        [command commit];
        [command waitUntilCompleted];
        expect(command.status == MTLCommandBufferStatusCompleted && result[1] == 5,
               "account for every input record");
        return result[0];
    };
    expect(run(0, 0) == 5 && run(0, 1) == 3 && run(1, 1) == 0,
           "stop at the first live dispatch in guest order");
}
void testDeferredSegment() {
    using Dependencies = xbox::QueueDependencies;
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    auto gate = [device newSharedEvent];
    auto command = [queue commandBuffer];
    [command encodeWaitForEvent:gate value:1];
    xbox::SubmitJobs jobs({false});
    Dependencies dependencies([] { return martini::now(); });
    std::atomic_uint sequence = 0;
    auto retired = std::make_shared<std::atomic_bool>(false);
    xbox::MetalQueue::onRetire(command, ^(id<MTLCommandBuffer> work) {
        *retired = work && work.status == MTLCommandBufferStatusCompleted;
    });
    Dependencies::Segment scan, consumer, other;
    scan.encode = [&](auto) { return Dependencies::Encoded{.command = command}; };
    consumer.ready = [retired] { return retired->load(); };
    consumer.encode = [&](auto) {
        sequence = sequence * 10 + 2;
        return Dependencies::Encoded{};
    };
    other.encode = [&](auto) {
        sequence = sequence * 10 + 1;
        return Dependencies::Encoded{};
    };
    dependencies.schedule(jobs, queue, {std::move(scan), std::move(consumer)});
    dependencies.schedule(jobs, [device newCommandQueue], { std::move(other) });
    auto before = sequence.load();
    gate.signaledValue = 1;
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (sequence == 1 && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    dependencies.finish();
    expect(before == 1 && sequence == 12,
           "only the dependent queue must wait for a GPU-produced encoding decision");
}
void testRemovalDuringEncoding() {
    using Dependencies = xbox::QueueDependencies;
    auto queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
    auto command = [queue commandBuffer];
    auto event = [queue.device newSharedEvent];
    [command encodeSignalEvent:event value:1];
    __block unsigned cancellations = 0;
    xbox::MetalQueue::onRetire(command, ^(id<MTLCommandBuffer> work) {
        if (work && work.status == MTLCommandBufferStatusNotEnqueued) {
            ++cancellations;
        }
    });
    xbox::SubmitJobs jobs({false});
    Dependencies dependencies([] { return martini::now(); });
    bool first = false, resumed = false;
    Dependencies::Segment current, next;
    current.encode = [&](auto) {
        first = dependencies.halt();
        return Dependencies::Encoded{.command = command};
    };
    next.encode = [&](auto) {
        resumed = true;
        return Dependencies::Encoded{};
    };
    dependencies.schedule(jobs, queue, {std::move(current), std::move(next)});
    expect(first && !dependencies.halt(), "device loss must stop submission exactly once");
    expect(dependencies.finish() && !resumed && cancellations == 1 && !event.signaledValue,
           "cancel the encoded command without publishing its signal or running its successor");
}
void testOrderedPacing() {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueueWithMaxCommandBufferCount:96];
    auto gate = [device newSharedEvent];
    std::atomic_uint seen = 0;
    xbox::QueueDependencies dependencies([] { return martini::now(); });
    auto present = [&] {
        ++seen;
        return true;
    };
    for (unsigned i = 0; i < 64; i++) {
        auto cb = [queue commandBuffer];
        [cb encodeWaitForEvent:gate value:1];
        dependencies.submit(cb);
        if (i == 62) {
            dependencies.ordered(queue, present);
        }
    }
    dependencies.ordered(queue, present);
    auto before = seen.load();
    gate.signaledValue = 1;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (seen < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    expect(before == 1 && seen == 2,
           "ordered presents must run at 63, hold at 64 and resume on completion");
}
void testHiddenWindow(id<MTLDevice> device, id<MTLTexture> source) {
    PresentPlanes display;
    display.requested(23'000'000);
    display.requested(37'500'000);
    display.requested(40'000'000);
    expect(display.frameStats() == std::pair<uint64_t, double>{3, 14.5} &&
               display.frameStats() == std::pair<uint64_t, double>{3, 0} && !display.frames(),
           "guest stats preserve requests and consume only the longest gap");
    auto layer = [CAMetalLayer layer];
    layer.device = device;
    layer.drawableSize = CGSizeMake(4, 4);
    display.attach(layer);
    expect(display.prepare(device, nullptr), "window presentation pipelines prepared before entry");
    display.hide(true);
    id<CAMetalDrawable> drawable = nil;
    for (unsigned i = 0; i < 3; ++i) {
        expect(display.acquire(source, drawable) == PresentPlanes::Result::hidden && !drawable,
               "hidden window skips drawable request");
    }
    expect(display.frames() == 3 && !display.firstWindowDrawablePresented(),
           "hidden frames never mark the first drawable as shown");
    auto cmd = [[device newCommandQueue] commandBuffer];
    const id<MTLTexture> planes[]{source};
    expect(display.acquire(source, drawable, true) == PresentPlanes::Result::hidden &&
               display.frames() == 3 && display.composeReady(cmd, planes, nil, nullptr, 4, true),
           "hidden inspection composes into a private target");
    [cmd commit];
    [cmd waitUntilCompleted];
    expect(cmd.status == MTLCommandBufferStatusCompleted && display.offscreen() &&
               display.frames() == 4 && !display.firstWindowDrawablePresented(),
           "count hidden inspection exactly once without a drawable");
    display.hide(false);
    expect(display.acquire(source, drawable) == PresentPlanes::Result::waiting &&
               display.frames() == 4,
           "visible window requests drawable without waiting");
    display.close();
    expect(display.acquire(source, drawable) == PresentPlanes::Result::failed,
           "close stops outstanding window request");
}
void testPresentPair() {
    setenv("MARTINI_PRESENT_INTERPOLATION", "on", 1);
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    constexpr unsigned width = 160, height = 90;
    [NSApplication sharedApplication];
    auto window = [[NSWindow alloc] initWithContentRect:NSMakeRect(32, 32, width, height)
                                              styleMask:NSWindowStyleMaskBorderless
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    auto layer = [CAMetalLayer layer];
    layer.device = device;
    window.contentView.wantsLayer = YES;
    window.contentView.layer = layer;
    [window orderFrontRegardless];
    layer.drawableSize = CGSizeMake(width, height);
    layer.framebufferOnly = NO;
    PresentPlanes display;
    display.attach(layer);
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    for (unsigned n = 0; n < 8; ++n) {
        @autoreleasepool {
            auto command = [queue commandBuffer];
            id<MTLTexture> planes[] = {[device newTextureWithDescriptor:desc]};
            std::vector<uint32_t> px(width * height, 0xff000000);
            for (unsigned row = 0; row < height; ++row) {
                std::fill_n(px.begin() + row * width + 16 + 4 * n, 16, UINT32_MAX);
            }
            [planes[0] replaceRegion:MTLRegionMake2D(0, 0, width, height)
                         mipmapLevel:0
                           withBytes:px.data()
                         bytesPerRow:4 * width];
            id<CAMetalDrawable> drawable = nil;
            expect(display.compose(command, planes, drawable, nullptr, n + 1) && !drawable,
                   "deferred frame pair");
            [command commit];
            [command waitUntilCompleted];
            expect(command.status == MTLCommandBufferStatusCompleted,
                   "generated picture GPU completion");
            [[NSRunLoop currentRunLoop]
                runUntilDate:[NSDate dateWithTimeIntervalSinceNow:1.0 / 30.0]];
        }
    }
    auto copy = [queue commandBuffer];
    auto read = [copy blitCommandEncoder];
    auto data = [device newBufferWithLength:width * height * 4 options:MTLStorageModeShared];
    [read copyFromTexture:display.offscreen()
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(width, height, 1)
                        toBuffer:data
               destinationOffset:0
          destinationBytesPerRow:width * 4
        destinationBytesPerImage:width * height * 4];
    [read endEncoding];
    [copy commit];
    [copy waitUntilCompleted];
    auto row = static_cast<uint32_t*>(data.contents) + 45 * width;
    expect(copy.status == MTLCommandBufferStatusCompleted && row[52] == UINT32_MAX &&
               row[36] == 0xff000000,
           "last real picture retained after the generated one");
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.1]];
    [window orderOut:nil];
    std::fprintf(stderr, "pictures real=%llu ready=%llu submitted=%llu shown=%llu\n",
                 (unsigned long long)display.frames(), (unsigned long long)display.generatedReady(),
                 (unsigned long long)display.generatedSubmitted(),
                 (unsigned long long)display.generatedShown());
    expect(display.frames() == 8 && display.generatedReady() == 5,
           "two MetalFX warm-up encodes before midpoints");
}
void testComposite() {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    auto buffer = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLTexture> planes[] = {solid(device, 0xff0000ff), solid(device, 0x80ff0000)};
    testHiddenWindow(device, planes[0]);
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
                               std::initializer_list<uint32_t> code, uint32_t address = 0,
                               bool mask = false) {
    auto ssa = shader::buildValues(
        {reinterpret_cast<const uint8_t*>(code.begin()), code.size() * 4}, true, 8);
    auto program = shader::metalProgram(kind, ssa, {}, address, {}, {}, 0, false, mask);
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
template <unsigned Width = 64, unsigned Wave = 64, size_t N>
std::array<float, Width> wavePixels(const uint32_t (&words)[N], unsigned localGranules = 0) {
    auto* bytes = reinterpret_cast<const uint8_t*>(words);
    shader::Program stage{shader::Program::cs, Wave, 8, 16, {bytes, bytes + sizeof(words)}};
    stage.threads = {Width, 1, 1};
    stage.configuration = (2 << 1) | (1 << 11) | (localGranules << 15);
    stage.roots.push_back({3, 0, 1, 0, 0, 0});
    auto source = shader::computeProgram(
        stage, shader::buildValues(stage.code, Wave == 64, stage.vectorRegisters));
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
    spec.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    spec.storageMode = MTLStorageModeShared;
    auto target = [device newTextureWithDescriptor:spec];
    std::array<float, Width> initial;
    for (unsigned i = 0; i < Width; i++) {
        initial[i] = float(i) * .125f;
    }
    [target replaceRegion:MTLRegionMake2D(0, 0, Width, 1)
              mipmapLevel:0
                withBytes:initial.data()
              bytesPerRow:sizeof(initial)];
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
void testPlacedConversion() {
    // Swap 2 and 1, convert them into a padded high word and top byte,
    // then combine the raw bits. Both conversions discard the old low bits.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x7e0402f4, 0x7e0602f2, 0x7e04cb03,
                              0x7e040ef9, 0x00060302, 0x7e0610f9, 0x00060503, 0x38040702,
                              0xf0201108, 0x00020200, 0xbf810000};
    auto pixels = wavePixels(words);
    for (auto x : pixels) {
        expect(std::bit_cast<uint32_t>(x) == 0x01020000u, "swap and padded subword conversions");
    }
}
void testSubwordCarry() {
    // Compare 37 with the high half of lane<<16. Adding the resulting
    // mask to UINT_MAX tests both placement and carry on the 32-bit sum.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x34040090, 0x7d0804f9, 0x058600a5,
                              0x7e0402c1, 0x500404f9, 0x06860580, 0xd5010003, 0x01a9e480,
                              0x7e040d02, 0x06040702, 0xf0201108, 0x00020200, 0xbf810000};
    auto pixels = wavePixels(words);
    for (unsigned i = 0; i < pixels.size(); i++) {
        expect(pixels[i] == (i < 37 ? 1.f : float(0xffff0000u)),
               "full carry before high-half placement");
    }
}
void testRowPermutations() {
    // Identity nibble table, with and without the adjacent-row bit.
    // DPP add uses a zero source across the end of the row.
    for (bool cross : {false, true}) {
        uint32_t words[] = {0xf40c0200,
                            0xfa000000,
                            0xbe8203ff,
                            0x76543210,
                            0xbe8303ff,
                            0xfedcba98,
                            cross ? 0xd7781002u : 0xd7771002u,
                            0x000c0500,
                            0x7e040d02,
                            0x060404fa,
                            0xff090102,
                            0xf0201108,
                            0x00020200,
                            0xbf810000};
        auto pixels = wavePixels(words);
        for (unsigned i = 0; i < pixels.size(); i++) {
            auto v = i ^ (cross ? 16u : 0u);
            expect(pixels[i] == float(v + ((v & 15) == 15 ? 0 : v + 1)),
                   "row exchange and DPP add");
        }
    }
}
void testReadWriteImage() {
    // Two descriptor loads at the same offset refer to a single UAV.
    // Read the original texel, invert it and store it back in place.
    uint32_t words[] = {0xf40c0200, 0xfa000000, 0xf0001108, 0x00020400, 0x080808f2,
                        0xf40c0200, 0xfa000000, 0xf0201108, 0x00020400, 0xbf810000};
    auto pixels = wavePixels(words);
    for (unsigned i = 0; i < pixels.size(); i++) {
        expect(pixels[i] == 1.f - float(i) * .125f, "in-place image read and write");
    }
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
void testCubeAddresses() {
    // Equal magnitudes choose +Z. Scaling the layer by six leaves a 2D array;
    // only eight packs the layer above the three-bit cube face.
    for (auto scale : {0x40c00000u, 0x41000000u}) {
        uint32_t words[] = {0xf40c0400, 0xfa000000, 0xbe880380, 0xbe890380, 0xbe8a0380, 0xbe8b0380,
                            0x7e0802f2, 0x7e0a02f2, 0x7e0c02f2, 0xd5440002, 0x041a0b04, 0xd54b0002,
                            0x0409ff05, scale,      0x7e0202f2, 0xf09c0128, 0x00440300, 0xbf810000};
        auto bytes = reinterpret_cast<const uint8_t*>(words);
        shader::Program stage{shader::Program::cs, 64, 8, 24, {bytes, bytes + sizeof(words)}};
        stage.threads = {64, 1, 1};
        stage.configuration = (2 << 1) | (1 << 11);
        stage.roots.push_back({3, 0, 1, 0, 0, 0});
        auto src = shader::computeProgram(stage, shader::buildValues(stage.code, true, 8));
        expect(src.images.size() == 1 &&
                   src.images[0].dimension ==
                       (scale == 0x41000000u ? shader::ImageBinding::cubeArray : 5),
               "packed cube array");
        NSError* error = nil;
        auto device = MTLCreateSystemDefaultDevice();
        auto lib = [device newLibraryWithSource:@(src.source.c_str()) options:nil error:&error];
        if (!lib) {
            throw std::runtime_error(error.localizedDescription.UTF8String);
        }
    }
}
void testEarlyDepth() {
    const uint32_t code[] = {0xf8001890u, 0, 0xbf810000};
    auto ssa = shader::buildValues({reinterpret_cast<const uint8_t*>(code), sizeof(code)}, true, 4);
    auto lower = [&](unsigned control, unsigned inputs, bool enabled) {
        return shader::metalProgram(shader::Program::ps, ssa, {}, inputs, {}, {}, control, enabled)
            .source;
    };
    auto off = lower(4096, 0, false);
    auto on = lower(4096, 0, true);
    expect(!off.contains("early_fragment_tests") && on.contains("early_fragment_tests"),
           "early depth flag");
    for (auto invalid : {1, 2, 4, 256, 65536}) {
        expect(lower(4096 | invalid, 0, true) == off, "incompatible early depth");
    }
    expect(lower(0, 0, true) == off && lower(4096, 1u << 14, true) == off, "coverage before depth");
    NSError* error = nil;
    auto device = MTLCreateSystemDefaultDevice();
    auto lib = [device newLibraryWithSource:@(on.c_str()) options:nil error:&error];
    if (!lib) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    expect([lib newFunctionWithName:@"guest_fragment"] != nil, "early fragment entry");
}
void testWideComparisons() {
    // s2=34: bits one and five set. Then make a mask spanning bits 33..38.
    for (auto instr : {0xbf0da102u, 0xbf0ca002u, 0xbf0ebf02u, 0xbf0fa602u, 0xbf0ea602u}) {
        const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x9282a186, 0xbe8203a2,
                                  instr,      0x850281a2, 0x7e040202, 0x7e040b02,
                                  0xf0201108, 0x00020200, 0xbf810000};
        auto pixels = wavePixels(words);
        float expected = instr == 0xbf0ea602u ? 1.f : 34.f;
        expect(std::ranges::all_of(pixels, [&](auto v) { return v == expected; }),
               "scalar bit comparison");
    }
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0x9282a186, 0xd7000002, 0x020004a1,
                              0x7e040b02, 0xf0201108, 0x00020200, 0xbf810000};
    auto pixels = wavePixels(words);
    expect(std::ranges::all_of(pixels, [](auto v) { return v == 63.f; }), "64-bit mask shift");
}
void testScalarBits() {
    // Set bit 37 modulo 32. Test both first-set and count. Clearing it
    // must produce -1 from FF1, not the host ctz(0) result of 32.
    struct Example {
        uint32_t instr;
        bool clear;
        float expected;
    };
    constexpr Example cases[] = {{0xbe861307u, false, 5.f},
                                 {0xbe861307u, true, -1.f},
                                 {0xbe860f07u, false, 1.f},
                                 {0xbe860f07u, true, 0.f}};
    for (auto [instr, clear, expected] : cases) {
        const uint32_t words[] = {
            0xf40c0200, 0xfa000000, 0xbe870380, 0xbe871da5, clear ? 0xbe871b85u : 0xbf800000u,
            instr,      0x7e040206, 0x7e040b02, 0xf0201108, 0x00020200,
            0xbf810000};
        auto pixels = wavePixels(words);
        expect(std::ranges::all_of(pixels, [&](auto v) { return v == expected; }),
               "scalar first bit and count");
    }
}
void testSharedBounds() {
    // M0=0; each lane writes its own index, then reads using byte offset 3.
    // One append reserves all 64 entries; consume must return that old count.
    struct Case {
        uint32_t operation;
        int expected;
    };
    constexpr Case cases[] = {
        {0xdac40003u, -1}, {0xdac40200u, 0}, {0xd8f40000u, 64}, {0xd8f40200u, 0}};
    for (auto [operation, expected] : cases) {
        const uint32_t words[] = {0xf40c0200, 0xfa000000, 0xbefc0380, 0xdac00000, 0x00000000,
                                  0xbf8a0000, 0xd8f80000, 0x03000000, operation,  0x02000000,
                                  0x7e040d02, 0xf0201108, 0x00020200, 0xbf810000};
        auto pixels = wavePixels(words, 1);
        for (unsigned n = 0; n < 64; n++) {
            expect(pixels[n] == (expected < 0 ? float(n ? n : 64) : float(expected)),
                   "LDS address and wave counter");
        }
    }
}
void testLaneSpill() {
    // Only lane zero is active. Spill 37 into lane 42, then broadcast that
    // lane's value and restore all lanes. Both SIMD groups must receive it.
    const uint32_t words[] = {0xf40c0200, 0xfa000000, 0xbe8703a5, 0xbefe0481, 0xd7610004,
                              0x02015407, 0xd7600006, 0x02015504, 0xbefe04c1, 0x7e040206,
                              0x7e040b02, 0xf0201108, 0x00020200, 0xbf810000};
    auto pixels = wavePixels(words);
    expect(std::ranges::all_of(pixels, [](auto x) { return x == 37.f; }),
           "cross-half SGPR spill and reload");
}
void testLaneShuffles() {
    // LDS size is zero. Shuffle index xor 9, reverse each quad and read
    // (byte address + 4) within each 32-lane half of a 64-lane wave.
    for (auto opcode : {0xd8d4241fu, 0xd8d4801bu, 0xdacc0004u}) {
        bool permute = opcode == 0xdacc0004;
        const uint32_t words[] = {
            0xf40c0200, 0xfa000000, 0x340a0082, opcode,    permute ? 0x02000005u : 0x02000000u,
            0x7e040d02, 0xf0201108, 0x00020200, 0xbf810000};
        auto pixels = wavePixels(words);
        for (unsigned n = 0; n < 64; ++n) {
            unsigned expected =
                permute ? ((n & 32) | ((n + 1) & 31)) : (n ^ (opcode == 0xd8d4241f ? 9 : 3));
            expect(pixels[n] == float(expected), "lane shuffle in 32-lane half");
        }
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
void testFirstActiveLane() {
    // All lanes execute the shuffle, including lanes masked out by guest EXEC.
    // The first active lane IDs are 13 and 45. Count to four in a loop,
    // add the counter only in the first wave, then restore EXEC and store.
    uint32_t words[55] = {0xf40c0200, 0xfa000000, 0xbefe03ff, 0xffffe000, 0x7e0c0500};
    std::fill_n(words + 5, 38, 0xbf820000u);
    constexpr uint32_t output[] = {0xbe870380, 0x80078107, 0xbf078407, 0xbf85fffd,
                                   0xbf068d06, 0xbf840001, 0x80060706, 0xbefe03c1,
                                   0x7e040c06, 0xf0201108, 0x00020200, 0xbf810000};
    std::ranges::copy(output, words + 43);
    auto check = [](const auto& values) {
        for (size_t i = 0; i < values.size(); ++i) {
            expect(values[i] == (i < 32 ? 17.f : 45.f), "wave32 first active lane");
        }
    };
    check(wavePixels<32, 32>(words));
    check(wavePixels<64, 32>(words));
    words[6] = 0xbf8a0000; // A guest barrier requires the scheduler.
    check(wavePixels<64, 32>(words));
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
void bindSampledImage(id<MTLRenderCommandEncoder> draw, id<MTLTexture> texture) {
    // One direct SRV and its matching control record (no LOD trim or clamp).
    uint32_t type = texture.textureType == MTLTextureType2DArray ? 13 : 9;
    auto w = uint32_t(texture.width - 1), h = uint32_t(texture.height - 1);
    uint32_t words[8] = {0, 1u | (w << 30), (w >> 2) | (h << 14), 0xfacu | (type << 28)};
    [draw setFragmentTexture:texture atIndex:0];
    [draw setFragmentBytes:words length:sizeof(words) atIndex:23];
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
    bindSampledImage(draw, texture);
}
void verifyPixels(const std::array<uint32_t, 64>& pixels, bool position, bool array,
                  unsigned samples) {
    for (size_t n = 0; n < pixels.size(); n++) {
        uint32_t expected = 0xff0080ff;
        if (position) {
            expected = 0xff000000 | (n % 8 ? 255 : 128) | (n / 8 ? 0xff00 : 0x8000);
        }
        if (array) {
            expected = 0xff880000u + uint32_t(n);
        }
        auto lane = (n % 2) + 2 * ((n / 8) % 2);
        if (!(samples & (1u << lane))) {
            expected = 0;
        }
        if (pixels[n] != expected) {
            throw std::runtime_error(
                std::format("translated fragment pixel {} with mask {}: {:08x} != {:08x}", n,
                            samples, pixels[n], expected));
        }
    }
}
void gatherData(id<MTLDevice> device, id<MTLRenderCommandEncoder> draw) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                width:4
                                                               height:4
                                                            mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    auto texture = [device newTextureWithDescriptor:d];
    std::array<uint32_t, 16> data{};
    for (unsigned i = 0; i < 16; ++i) {
        data[i] = 0xffee00dd | (i << 8);
    }
    [texture replaceRegion:MTLRegionMake2D(0, 0, 4, 4)
               mipmapLevel:0
                 withBytes:data.data()
               bytesPerRow:16];
    bindSampledImage(draw, texture);
    auto sampler = [MTLSamplerDescriptor new];
    [draw setFragmentSamplerState:[device newSamplerStateWithDescriptor:sampler] atIndex:0];
}
id<MTLTexture> testShadowMap(id<MTLDevice> device, id<MTLCommandBuffer> commands) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                width:4
                                                               height:4
                                                            mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    auto depth = [device newTextureWithDescriptor:d];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.depthAttachment.texture = depth;
    pass.depthAttachment.clearDepth = 0.75;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    [[commands renderCommandEncoderWithDescriptor:pass] endEncoding];
    return depth;
}
void sampleTextures(id<MTLDevice> device, id<MTLRenderCommandEncoder> draw, id<MTLTexture> depth) {
    if (!depth) {
        return gatherData(device, draw);
    }
    auto sampler = [MTLSamplerDescriptor new];
    sampler.compareFunction = MTLCompareFunctionLess;
    bindSampledImage(draw, depth);
    [draw setFragmentSamplerState:[device newSamplerStateWithDescriptor:sampler] atIndex:0];
}
uint32_t sampledPixels(unsigned mode) {
    constexpr uint32_t values[] = {0,          0x05060a09, 0x02030706, 0xffffffff,
                                   0,          0xffffffff, 0x00ee05dd, 0xffee0add,
                                   0xffee0add, 0xffee0add, 0x80800000};
    return values[mode];
}
id<MTLFunction> gatherStage(id<MTLDevice> device, unsigned gather) {
    if (gather == 6) {
        // Pack three D16 components in two VGPRs. The unused half must be zero.
        return translateStage(device, shader::Program::ps,
                              {0xf40c0604, 0xfa000000, 0x7e040281, 0x7e060281, 0xf0000708,
                               0x80060402, 0xf8000c0f, 0x00000504, 0xbf810000});
    }
    if (gather >= 7) {
        // Gradient, bias, explicit level, and the clamped/unclamped LOD pair.
        constexpr uint32_t ops[] = {0xf0880f08, 0xf0940f08, 0xf0900f08, 0xf1800308};
        return translateStage(device, shader::Program::ps,
                              {0xf40c0604, 0xfa000000, 0xbe8803ff, 0x3092, 0xbe890380, 0xbe8a03ff,
                               0x04000000, 0xbe8b0380, 0x7e0402f0, 0x7e0602f0, 0x7e0802f0,
                               0x7e0a02f0, 0x7e0c02f0, 0x7e0e02f0, ops[gather - 7], 0x00460402,
                               0xf800080f, 0x07060504, 0xbf810000});
    }
    if (gather > 2) {
        // SampleCmpLevelZero (pass), SampleCmp (fail), and GatherCmp (all pass).
        constexpr uint32_t ops[] = {0xf0bc0108, 0xf0a00108, 0xf13c0108};
        return translateStage(device, shader::Program::ps,
                              {0xf40c0604, 0xfa000000, 0xbe8803ff, 0x3092, 0xbe890380, 0xbe8a03ff,
                               0x04000000, 0xbe8b0380, gather == 4 ? 0x7e0202f2u : 0x7e0202f0u,
                               0x7e0402f0, 0x7e0602f0, ops[gather - 3], 0x00460401, 0xf800080f,
                               gather == 5 ? 0x07060504u : 0x04040404u, 0xbf810000});
    }
    // Green selected. Offsets +1 and -1 are packed into the low six
    // bits of the first two bytes of v1. Export all four neighbours.
    return translateStage(
        device, shader::Program::ps,
        {0xf40c0604, 0xfa000000, 0xbe8803ff, 0x3092, 0xbe890380, 0xbe8a03ff, 0x04000000, 0xbe8b0380,
         0x7e0202ff, 0x3f01, 0x7e0402f0, 0x7e0602f0, gather == 1 ? 0xf11c0208u : 0xf15c0208u,
         gather == 1 ? 0x00460402u : 0x00460401u, 0xf800080f, 0x07060504, 0xbf810000});
}
void testFragmentCheck(id<MTLDevice> device) {
    // Cover one pixel in the last, partial readback strip. Leave the other
    // pixels at the clear values, just like a sparsely populated material pass.
    constexpr auto source = R"(
        #include <metal_stdlib>
        using namespace metal;
        vertex float4 fullscreen(uint i [[vertex_id]]) {
            return float4(i == 1 ? 3.f : -1.f, i == 2 ? 3.f : -1.f, 0, 1);
        }
        struct Pair { float4 hdr [[color(0)]]; uint id [[color(1)]]; };
        fragment Pair material(constant uint2& value [[buffer(0)]]) {
            return {float4(0, -2, 4, as_type<float>(value.x)), value.y};
        }
    )";
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@(source) options:nil error:&error];
    expect(library != nil, "MRT comparison shader");
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"fullscreen"];
    desc.fragmentFunction = [library newFunctionWithName:@"material"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    desc.colorAttachments[1].pixelFormat = MTLPixelFormatR32Uint;
    auto state = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
    auto partial = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    expect(state && partial, "MRT comparison pipelines");
    auto queue = [device newCommandQueue];
    using Values = std::array<uint32_t, 2>;
    auto pair = [&](id<MTLRenderPipelineState> pipeline, Values original, Values changed) {
        FragmentCheck check;
        expect(check.prepare(device, 7, 35), "MRT comparison targets");
        auto command = [queue commandBuffer];
        std::array<Values, 2> inputs{original, changed};
        for (bool candidate : {false, true}) {
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            check.attach(pass, candidate);
            auto draw = [command renderCommandEncoderWithDescriptor:pass];
            if (pipeline) {
                [draw setRenderPipelineState:pipeline];
                [draw setScissorRect:MTLScissorRect{5, 33, 1, 1}];
                [draw setFragmentBytes:inputs[candidate].data() length:sizeof(Values) atIndex:0];
                [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [draw endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        expect(command.status == MTLCommandBufferStatusCompleted, "MRT comparison submission");
        return check.compare();
    };
    constexpr Values input{0x3f800000, 0x80000000}, infinity{0x7f800000, 0};
    auto same = pair(state, input, input);
    auto hdr = pair(state, input, {0x3f802000, input[1]});
    auto integer = pair(state, input, {input[0], 0x80000001});
    expect(std::string_view(same.status()) == "equal" && same.covered[0] == 1,
           "MRT comparison coverage");
    expect(hdr.hdrDiff == 1 && !hdr.idDiff && hdr.x == 5 && hdr.y == 33 &&
               (hdr.hdr[0] ^ hdr.hdr[1]) == (uint64_t(1) << 48),
           "missed one-bit FP16 alpha change");
    expect(!integer.hdrDiff && integer.idDiff == 1 && integer.ids[1] == 0x80000001u,
           "missed one-bit R32Uint change");
    expect(std::string_view(pair(nil, input, input).status()) == "empty",
           "empty MRT draw reported equal");
    expect(std::string_view(pair(partial, input, input).status()) == "incomplete",
           "missing MRT output reported equal");
    expect(std::string_view(pair(state, infinity, infinity).status()) == "nonfinite",
           "infinite MRT output reported equal");
}
void testPixelProgram(bool position, bool attributed = false, bool array = false,
                      unsigned gather = 0, unsigned samples = 15) {
    // Set RGB to 1, 0.5, 0; alpha to 1. The readback checks every channel.
    auto device = MTLCreateSystemDefaultDevice();
    auto descriptor = [MTLRenderPipelineDescriptor new];
    // Equal operands take the true path, 0.5 >= 1 takes the false path.
    // Pack both results for the same render target as the mixed-precision pair.
    descriptor.fragmentFunction =
        translateStage(device, shader::Program::ps,
                       {0x9282a186, 0xbf0fa602, 0x85868002, 0xd7000008, 0x02000ca1, 0x7e100d08,
                        0x101010ff, 0x3c820821, 0xc8080000, 0xc8090001, 0x7c0c04f2, 0x7e0a0308,
                        0x02040a80, 0x7c0c0af0, 0x020c0af0, 0x5e060d02, 0xcc210004, 0x02010102,
                        0xcc220004, 0x0201e502, 0xf8000c0f, 0x00000403, 0xbf810000},
                       0, samples != 15);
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
        // Extract the low and high words independently via unsigned float
        // conversion, then mask both coordinates before reading slice one.
        descriptor.fragmentFunction = translateStage(
            device, shader::Program::ps,
            {0xf40c0604, 0xfa000000, 0x7e0602bf, 0x7e100cf9, 0x00040602, 0x7e120cf9, 0x00050602,
             0x7e100f08, 0x7e120f09, 0x361006f9, 0x06040608, 0x361206f9, 0x06040609, 0x7e140281,
             0x7e16050a, 0x7e14020b, 0xf0000f28, 0x00060408, 0xf800080f, 0x07060504, 0xbf810000},
            0x8002);
    }
    if (gather) {
        descriptor.fragmentFunction = gatherStage(device, gather);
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
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    auto queue = [device newCommandQueue];
    auto commands = [queue commandBuffer];
    id<MTLTexture> depth = nil;
    if (gather > 2 && gather < 6) {
        depth = testShadowMap(device, commands);
    }
    auto draw = [commands renderCommandEncoderWithDescriptor:pass];
    [draw setRenderPipelineState:state];
    if (samples != 15) {
        [draw setFragmentBytes:&samples length:sizeof(samples) atIndex:29];
    }
    if (gather) {
        sampleTextures(device, draw, depth);
    }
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
    if (gather) {
        uint32_t expected = sampledPixels(gather);
        expect(
            std::ranges::all_of(pixels, [&](auto v) { return v == expected; }),
            std::format("texture mode {}: got {:08x}, expected {:08x}", gather, pixels[0], expected)
                .c_str());
    } else {
        verifyPixels(pixels, position, array, samples);
    }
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
                verify(options.report, mode);
                fs::remove(options.report);
            }
        }
    }
    fs::remove(dir);
}
} // namespace
int main(int argc, char** argv) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return 77;
        }
        try {
            if (argc == 2 && std::string_view(argv[1]) == "--present-pair") {
                testPresentPair();
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--metal-ray-query") {
                testNativeRays(device);
                return device.supportsRaytracing ? 0 : 77;
            }
            testSubmitJobs();
            testFrameLookahead();
            testRemovalDuringEncoding();
            testDeferredSegment();
            testDispatchGates();
            testDispatchPrefix();
            testNativeRays(device);
            testOrderedPacing();
            testPoolRegistrations();
            testNaturalDrain();
            testIndependentValueEvents(false);
            testIndependentValueEvents(true);
            testOrderedValueWait(true);
            testOrderedValueWait(false);
            testComposite();
            if (argc == 2 && std::string_view(argv[1]) == "--presentation") {
                return 0;
            }
            testFragmentCheck(device);
            testPixelProgram(false);
            testPixelProgram(true);
            testPixelProgram(false, true);
            testPixelProgram(false, false, true);
            if (xbox::supportsMeshShaders(device)) {
                testMeshTriangle(true);
                testMeshTriangle(false);
                testMeshTriangle(true, true);
                testMeshTriangle(false, true);
            } else {
                std::fprintf(stderr, "Mesh shaders unsupported on %s\n", device.name.UTF8String);
            }
            testPixelProgram(false, false, false, 1);
            testPixelProgram(false, false, false, 2);
            testPixelProgram(false, false, false, 3);
            testPixelProgram(false, false, false, 4);
            testPixelProgram(false, false, false, 5);
            for (unsigned mode = 6; mode <= 10; ++mode) {
                testPixelProgram(false, false, false, mode);
            }
            static_assert(shader::quadMask(0xfffe000100000001ull) == 5);
            static_assert(shader::quadMask(0xffff0000ffff0000ull) == 10);
            testPixelProgram(false, false, false, 0, 5);
            testPixelProgram(false, false, false, 0, 10);
            testPixelProgram(false, false, false, 0, 6);
            testReadWriteImage();
            testRowPermutations();
            testSubwordCarry();
            testPlacedConversion();
            testWaveBranch();
            testHalfModes();
            testPlacedHalf();
            testIndependentWaves();
            testSharedWaves();
            testSharedBounds();
            testLaneShuffles();
            testLaneSpill();
            testScalarBits();
            testWideComparisons();
            testEarlyDepth();
            testCubeAddresses();
            testPairedSharedWaves();
            testFirstActiveLane();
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
