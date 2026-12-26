#include "live.h"
#include "compiler.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <objc/runtime.h>
#include <unordered_map>

namespace {
// WinMac mirrors title buffer views into the resource heap as GPU addresses,
// including FirstElement. A texture ID can be a stand-in even for a raw view.
struct Entry {
    uint64_t address, view, bytes;
};
struct Buffer {
    id<MTLBuffer> object = nil;
    size_t offset = 0, bytes = 0;
    id<MTLTexture> texture = nil;
};
std::map<uint64_t, id<MTLBuffer>> buffers;
std::unordered_map<uint64_t, id<MTLTexture>> views;
struct Pending {
    size_t first, end;
};
std::unordered_multimap<uint64_t, Pending *> updates;
std::mutex bufferLock;
char programKey;

bool resolve(native::Binding b, std::span<const uint32_t> roots, id<MTLBuffer> heap, Buffer &result,
             bool typed) {
    if (!b.step)
        return true;
    if (b.table >= roots.size() || roots[b.table] % 32 || b.offset % 32 ||
        roots[b.table] > UINT32_MAX - b.offset)
        return false;
    auto index = (roots[b.table] + b.offset) / 32;
    if (index >= heap.length / sizeof(Entry))
        return false;
    // WinMac may prepend a GPU-ordered descriptor replacement even with
    // LATE_ENTRIES=0. CPU loads still see the old bytes until the copy runs.
    std::lock_guard lock(bufferLock);
    auto [first, end] = updates.equal_range(heap.gpuAddress);
    for (; first != end; ++first)
        if (index >= first->second->first && index < first->second->end)
            return false;
    // Pair with descriptor::metal::write_entry. The writer clears bounds
    // before replacing the address, then publishes the new bounds last.
    auto &source = static_cast<Entry *>(heap.contents)[index];
    auto load = [](uint64_t &word) { return std::atomic_ref(word).load(std::memory_order_acquire); };
    auto size = load(source.bytes);
    Entry entry{load(source.address), typed ? load(source.view) : 0, load(source.bytes)};
    if (size != entry.bytes || entry.address != load(source.address) ||
        (typed && entry.view != load(source.view)))
        return false;
    if (!entry.address || entry.address % 4 || !entry.bytes || entry.bytes > UINT32_MAX)
        return false;
    auto it = buffers.upper_bound(entry.address);
    if (it == buffers.begin())
        return false;
    --it;
    size_t offset = entry.address - it->first;
    auto object = it->second;
    if (object == heap || offset >= object.length || entry.bytes > object.length - offset)
        return false;
    result = {object, offset, entry.bytes};
    if (typed) {
        auto view = views.find(entry.view);
        if (view == views.end())
            return false;
        auto t = view->second;
        // Stand-ins and alignment shadows do not refer to these original bytes.
        if (t.buffer != object || t.bufferOffset != offset || t.width * 8 != entry.bytes ||
            load(source.view) != entry.view || load(source.address) != entry.address ||
            load(source.bytes) != size)
            return false;
        result.texture = t;
    }
    return true;
}

// Wrapped title allocations may overlap even with distinct Metal GPU addresses.
bool overlaps(const Buffer &a, const Buffer &b) {
    uintptr_t x = uintptr_t(a.object.contents) + a.offset, y = uintptr_t(b.object.contents) + b.offset;
    return x <= y ? y - x < a.bytes : x - y < b.bytes;
}
} // namespace

// A retained marker also covers copies in an earlier, still in-flight command
// buffer. A cancelled submission releases it without needing a GPU callback.
@interface MartiniUpdate : NSObject {
  @public
    uint64_t address;
    Pending slots;
}
@end
@implementation MartiniUpdate
- (void)dealloc {
    std::lock_guard lock(bufferLock);
    auto [first, end] = updates.equal_range(address);
    for (; first != end; ++first)
        if (first->second == &slots) {
            updates.erase(first);
            break;
        }
}
@end

void martini_copy(id<MTLBuffer> destination, size_t offset, size_t bytes, NSMutableArray *__strong *retain) {
    // descriptor::metal::take_late always copies whole runs of 24-byte entries.
    if (!bytes || offset % sizeof(Entry) || bytes % sizeof(Entry))
        return;
    auto marker = [MartiniUpdate new];
    marker->address = destination.gpuAddress;
    marker->slots = {offset / sizeof(Entry), offset / sizeof(Entry) + bytes / sizeof(Entry)};
    if (!*retain)
        *retain = [NSMutableArray new];
    [*retain addObject:marker];
    std::lock_guard lock(bufferLock);
    updates.emplace(marker->address, &marker->slots);
}

// Each stock pipeline owns its lazy specialization, including on WinMac cache hits.
// Submission is serialized by the bridge. Only the last variant is kept; encoded
// buffers and PSOs are retained by the command buffer's completion handler.
@interface MartiniProgram : NSObject {
  @public
    std::string shader;
    bool reportedGuard;
    std::vector<uint8_t> original;
    std::vector<std::pair<unsigned, uint32_t>> constants;
    std::optional<native::Kernel> kernel;
    id<MTLComputePipelineState> pipeline, indirectPipeline;
}
@end
@implementation MartiniProgram
@end

void martini_buffer(id<MTLBuffer> buffer, bool add) {
    if (buffer.storageMode != MTLStorageModeShared || !buffer.gpuAddress)
        return;
    std::lock_guard lock(bufferLock);
    if (add)
        buffers[buffer.gpuAddress] = buffer;
    else if (auto it = buffers.find(buffer.gpuAddress); it != buffers.end() && it->second == buffer)
        buffers.erase(it);
}

void martini_view(id<MTLTexture> view, bool add) {
    // Only the bridge's buffer-view constructor registers views, with the
    // default component mapping. Do not retain arbitrary textures or stand-ins.
    if (view.textureType != MTLTextureTypeTextureBuffer || view.pixelFormat != MTLPixelFormatRGBA16Uint ||
        !(view.usage & MTLTextureUsageShaderWrite) || !view.buffer || !view.gpuResourceID._impl)
        return;
    auto id = view.gpuResourceID._impl;
    std::lock_guard lock(bufferLock);
    if (add)
        views[id] = view;
    else if (auto it = views.find(id); it != views.end() && it->second == view)
        views.erase(it);
}

void martini_pipeline(id<MTLComputePipelineState> stock, const void *bytes, size_t length,
                      const uint8_t hash[32]) {
    if (!bytes || !length)
        return;
    auto program = [MartiniProgram new];
    const auto *start = static_cast<const uint8_t *>(bytes);
    program->original.assign(start, start + length);
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; ++i) {
        program->shader += hex[hash[i] >> 4];
        program->shader += hex[hash[i] & 15];
    }
    objc_setAssociatedObject(stock, &programKey, program, OBJC_ASSOCIATION_RETAIN);
}

void *martini_indirect(id<MTLComputePipelineState> stock, MTLSize threads, uint64_t count) {
    MartiniProgram *p = objc_getAssociatedObject(stock, &programKey);
    return martini_use(p ? p->shader.c_str() : "dxil", "winmac:indirect", {}, threads, count);
}

static bool dispatchProgram(id<MTLComputePipelineState> stock, id<MTLBuffer> heap, const void *arguments,
                            size_t length, MTLSize groups, MTLSize threads, NSMutableArray *retain,
                            void **sample, const MartiniIndirect *batch, const auto &prepare,
                            const auto &encode) {
    MartiniProgram *p = objc_getAssociatedObject(stock, &programKey);
    auto record = [&](const char *route) {
        if (batch && strcmp(route, "martini"))
            route = "winmac:indirect";
        auto token =
            martini_use(p ? p->shader.c_str() : "dxil", route, groups, threads, batch ? batch->count : 1);
        if (sample)
            *sample = token;
        return false;
    };
    static const bool enabled = std::string_view(getenv("MARTINI_NATIVE") ?: "1") != "0";
    if (!enabled)
        return record("winmac:baseline");
    if (!p)
        return record("winmac:dxil");
    if (!arguments || length % 4 || !heap || heap.storageMode != MTLStorageModeShared)
        return record("winmac:arguments");
    std::span roots(static_cast<const uint32_t *>(arguments), length / 4);
    if (!p->kernel || std::ranges::any_of(p->constants, [&](auto pair) {
            return pair.first >= roots.size() || roots[pair.first] != pair.second;
        })) {
        native::Coverage ir;
        p->kernel = native::compile(p->original, roots, native::Reduction::Direct, &ir);
        p->pipeline = nil;
        p->indirectPipeline = nil;
        p->constants.clear();
        for (auto &r : ir.operations) {
            if (std::string_view(r.name) != "constant")
                continue;
            if (r.table >= roots.size()) {
                p->kernel.reset();
                return record("winmac:constants");
            }
            p->constants.emplace_back(r.table, roots[r.table]);
        }
    }
    auto &k = *p->kernel;
    if (k.route != native::Route::Metal)
        return record("winmac:compiler");
    if (batch &&
        (k.indirectSource.empty() || !batch->buffer || !batch->count || batch->offset % 4 ||
         batch->offset > batch->buffer.length || batch->count > (batch->buffer.length - batch->offset) / 20))
        return record("winmac:indirect");
    bool typedCopy = k.d16Copy == 1;
    if ((k.d16Copy && !typedCopy) || k.image || k.scatter || k.columns || k.tileFill || k.r32Input ||
        k.r32Output)
        return record("winmac:contract");
    if ((!batch && (!groups.width || groups.width > 65535 || groups.height != 1 || groups.depth != 1)) ||
        k.rows != 1 || k.depth != 1 || threads.width != k.threads || threads.height != 1 ||
        threads.depth != 1)
        return record("winmac:grid");
    std::array<Buffer, 4> slots;
    std::array bindings{k.input, k.output, k.uniform, k.secondOutput};
    if (k.isFlow()) {
        if (k.flow.empty() || k.flow.size() > slots.size() || !k.flowTextures.empty() ||
            !std::ranges::all_of(k.flow, [](const auto &slot) { return slot.laneStride != 0; }))
            return record("winmac:contract");
        for (size_t i = 0; i < k.flow.size(); ++i)
            bindings[i] = k.flow[i].binding;
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        bool typed = (k.d16ZeroRoot && i == 1) || (typedCopy && i < 2);
        if (!resolve(bindings[i], roots, heap, slots[i], typed))
            return record(typed ? "winmac:typed-view" : "winmac:descriptor");
        for (size_t j = 0; j < i; ++j)
            if (slots[i].object && slots[j].object && overlaps(slots[i], slots[j])) {
                if (typedCopy && !p->reportedGuard && getenv("MARTINI_TIMELINE")) {
                    p->reportedGuard = true;
                    auto &a = slots[j];
                    auto &b = slots[i];
                    fprintf(stderr,
                            "martini: copy alias %s slots=%zu,%zu bytes=%zu,%zu same_buffer=%d same_view=%d "
                            "same_start=%d\n",
                            p->shader.c_str(), j, i, a.bytes, b.bytes, a.object == b.object,
                            a.texture == b.texture,
                            uintptr_t(a.object.contents) + a.offset ==
                                uintptr_t(b.object.contents) + b.offset);
                }
                return record("winmac:alias");
            }
    }
    // Full 8- and 16-byte records may be vector stores. The view offset,
    // not just the allocation, must preserve the vector's alignment.
    if ((k.output.step == 8 || k.output.step == 16) &&
        (slots[1].object.gpuAddress + slots[1].offset) % k.output.step)
        return record("winmac:alignment");
    size_t lanes = groups.width * threads.width;
    if (batch) {
        // The clamp limits a productive record to 2^20 groups. Its GPU-written
        // dimensions remain opaque. Bound each store by the original UAV view.
        if (!k.output.step || slots[1].bytes % k.output.step || slots[1].object == batch->buffer)
            return record("winmac:bounds");
        std::array capacity{uint32_t(slots[1].bytes / k.output.step)};
        if (!prepare(nil, capacity))
            return record("winmac:upload");
    } else if (k.isFlow()) {
        std::array<native::FlowView, 4> views{};
        for (size_t i = 0; i < k.flow.size(); ++i)
            views[i] = {slots[i].object.gpuAddress, slots[i].bytes, false, slots[i].offset};
        native::FlowDispatch launch{{unsigned(groups.width), 1, 1}, {k.threads, 1, 1}, true};
        if (!k.acceptsRawFlow(launch, std::span(views).first(k.flow.size()))) {
            // Explain a rejected proof once per pipeline, without logging addresses.
            if (!p->reportedGuard && getenv("MARTINI_TIMELINE")) {
                p->reportedGuard = true;
                for (size_t i = 0; i < k.flow.size(); ++i) {
                    auto &slot = k.flow[i];
                    auto previous = std::span(views).first(i);
                    auto backing =
                        std::ranges::find(previous, views[i].allocation, &native::FlowView::allocation);
                    fprintf(stderr,
                            "martini: raw flow %s slot=%zu bytes=%zu backing=%td stride=%u min=%u limit=%u\n",
                            p->shader.c_str(), i, views[i].bytes, backing - previous.begin(), slot.laneStride,
                            slot.minimumBytes, slot.laneLimit);
                }
            }
            return record("winmac:bounds");
        }
    } else if (typedCopy) {
        if (!(slots[0].texture.usage & MTLTextureUsageShaderRead) || slots[0].object == slots[1].object ||
            slots[2].bytes < k.uniform.step || slots[2].offset % 16 || roots.size() < 10)
            return record("winmac:bounds");
    } else if (k.d16ZeroRoot) {
        const auto &dst = slots[1];
        auto range =
            k.d16ZeroRange({unsigned(groups.width), 1, 1},
                           {dst.object.gpuAddress, dst.offset, dst.bytes, dst.object.length, true}, roots);
        if (!range)
            return record("winmac:bounds");
        if (!prepare(dst.texture, *range))
            return record("winmac:upload");
    } else if (k.secondOutput.step ? lanes != 1 || !k.acceptsPair(slots[1].bytes, slots[3].bytes)
                                   : !k.accepts(lanes, slots[0].bytes, slots[1].bytes, slots[2].bytes))
        return record("winmac:bounds");
    auto &pipeline = batch ? p->indirectPipeline : p->pipeline;
    if (!pipeline) {
        NSError *error = nil;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        const char *source = batch       ? k.indirectSource.c_str()
                             : typedCopy ? k.typedCopySource().data()
                                         : k.source.c_str();
        auto library = [stock.device newLibraryWithSource:@(source) options:options error:&error];
        auto function = [library newFunctionWithName:@"specialized"];
        if (function)
            pipeline = [stock.device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline || k.threads > pipeline.maxTotalThreadsPerThreadgroup) {
            fprintf(stderr, "martini: pipeline %s failed: %s\n", p->shader.c_str(),
                    error.localizedDescription.UTF8String ?: "invalid function or grid");
            abort();
        }
        fprintf(stderr, "martini: native compute %s\n", p->shader.c_str());
    }
    [retain addObject:pipeline];
    for (auto &slot : slots) {
        if (slot.object)
            [retain addObject:slot.object];
        if (slot.texture)
            [retain addObject:slot.texture];
    }
    record("martini");
    encode(pipeline, slots);
    return true;
}

bool martini_dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> stock,
                      id<MTLBuffer> heap, const void *arguments, size_t length, MTLSize groups,
                      MTLSize threads, NSMutableArray *retain, void **sample, const MartiniIndirect *batch) {
    return dispatchProgram(
        stock, heap, arguments, length, groups, threads, retain, sample, batch,
        [&](id<MTLTexture> texture, const auto &range) {
            if (texture)
                [encoder setTexture:texture atIndex:0];
            [encoder setBytes:range.data() length:sizeof(range) atIndex:2];
            return true;
        },
        [&](id<MTLComputePipelineState> pipeline, const auto &slots) {
            [encoder setComputePipelineState:pipeline];
            if (slots[0].texture) {
                [encoder setTexture:slots[0].texture atIndex:0];
                [encoder setTexture:slots[1].texture atIndex:1];
            }
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].object && !slots[i].texture)
                    [encoder setBuffer:slots[i].object offset:slots[i].offset atIndex:i];
            if (batch) {
                for (uint64_t r = 0; r < batch->count; ++r)
                    [encoder dispatchThreadgroupsWithIndirectBuffer:batch->buffer
                                               indirectBufferOffset:batch->offset + 20 * r
                                              threadsPerThreadgroup:threads];
            } else
                [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
        });
}

#if __has_include(<Metal/MTL4Compiler.h>)
bool martini_dispatch4(id<MTL4ComputeCommandEncoder> encoder, id<MTL4ArgumentTable> table,
                       id<MTLComputePipelineState> stock, id<MTLBuffer> heap, const void *arguments,
                       size_t length, MTLSize groups, MTLSize threads, NSMutableArray *retain, void **sample,
                       NSMutableArray<void (^)(int)> *__strong *completions, MartiniUpload upload,
                       const MartiniIndirect *batch) {
    return dispatchProgram(
        stock, heap, arguments, length, groups, threads, retain, sample, batch,
        [&](id<MTLTexture> texture, const auto &range) {
            // Same alignment as WinMac's mtl4_tlab_push. On exhaustion leave
            // the table unchanged and let stock handle the allocation.
            if (!upload.base || !upload.address || !upload.used || *upload.used > upload.capacity ||
                upload.capacity - *upload.used < 16 || *upload.used % 16)
                return false;
            static_assert(sizeof(range) <= 16);
            memcpy(upload.base + *upload.used, range.data(), sizeof(range));
            [table setAddress:upload.address + *upload.used atIndex:2];
            if (texture)
                [table setTexture:texture.gpuResourceID atIndex:0];
            *upload.used += 16;
            return true;
        },
        [&](id<MTLComputePipelineState> pipeline, const auto &slots) {
            [encoder setComputePipelineState:pipeline];
            if (slots[0].texture) {
                [table setTexture:slots[0].texture.gpuResourceID atIndex:0];
                [table setTexture:slots[1].texture.gpuResourceID atIndex:1];
            }
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].object && !slots[i].texture)
                    [table setAddress:slots[i].object.gpuAddress + slots[i].offset atIndex:i];
            martini_measure4(pipeline.device, encoder, sample ? *sample : nullptr, completions, ^{
              if (batch) {
                  uint64_t address = batch->buffer.gpuAddress + batch->offset;
                  for (uint64_t r = 0; r < batch->count; ++r)
                      [encoder dispatchThreadgroupsWithIndirectBuffer:address + 20 * r
                                                threadsPerThreadgroup:threads];
              } else
                  [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            });
        });
}
#endif
