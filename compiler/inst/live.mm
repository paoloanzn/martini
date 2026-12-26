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
std::unordered_map<uint64_t, id<MTLTexture>> views, images;
using Textures = std::array<id<MTLTexture>, 8>;
struct Pending {
    size_t first, end;
};
std::unordered_multimap<uint64_t, Pending *> updates;
std::mutex bufferLock;
char programKey;

// Hold bufferLock until both the mirror and its registered object have
// been resolved. A CBV has step zero but still requires a descriptor.
bool descriptor(native::Binding b, std::span<const uint32_t> roots, id<MTLBuffer> heap, bool typed,
                Entry &entry) {
    if (b.table >= roots.size() || roots[b.table] % 32 || b.offset % 32 ||
        roots[b.table] > UINT32_MAX - b.offset)
        return false;
    auto index = (roots[b.table] + b.offset) / 32;
    if (index >= heap.length / sizeof(Entry))
        return false;
    // WinMac may prepend a GPU-ordered descriptor replacement even with
    // LATE_ENTRIES=0. CPU loads still see the old bytes until the copy runs.
    auto [first, end] = updates.equal_range(heap.gpuAddress);
    for (; first != end; ++first)
        if (index >= first->second->first && index < first->second->end)
            return false;
    // Pair with descriptor::metal::write_entry. The writer clears bounds
    // before replacing the address, then publishes the new bounds last.
    auto &source = static_cast<Entry *>(heap.contents)[index];
    auto load = [](uint64_t &word) { return std::atomic_ref(word).load(std::memory_order_acquire); };
    auto size = load(source.bytes);
    entry = {load(source.address), typed ? load(source.view) : 0, load(source.bytes)};
    if (size != entry.bytes || entry.address != load(source.address) ||
        (typed && entry.view != load(source.view)))
        return false;
    return true;
}

bool resolve(native::Binding b, std::span<const uint32_t> roots, id<MTLBuffer> heap, Buffer &result,
             bool typed, bool r32, bool write) {
    std::lock_guard lock(bufferLock);
    Entry entry;
    if (!descriptor(b, roots, heap, typed, entry))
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
        if (t.pixelFormat != (r32 ? MTLPixelFormatR32Uint : MTLPixelFormatRGBA16Uint) ||
            !(t.usage & (write ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead)) ||
            t.buffer != object || t.bufferOffset != offset || t.width * (r32 ? 4 : 8) != entry.bytes)
            return false;
        Entry current;
        if (!descriptor(b, roots, heap, true, current) || current.view != entry.view ||
            current.address != entry.address || current.bytes != entry.bytes)
            return false;
        // A proven identity R32Uint operation lowers to one aligned buffer word.
        if (!r32)
            result.texture = t;
    }
    return true;
}

// A texture mirror contains its exact view ID, no buffer address. Metadata
// here is a min-LOD clamp, not a byte extent. No guessing at mip or slice.
const char *resolveImage(const native::FlowBinding &slot, std::span<const uint32_t> roots, id<MTLBuffer> heap,
                         id<MTLTexture> __strong &image) {
    std::lock_guard lock(bufferLock);
    Entry entry;
    if (!descriptor(slot.binding, roots, heap, true, entry))
        return "image-descriptor";
    if (entry.address || !entry.view || entry.bytes)
        return "image-metadata";
    auto found = images.find(entry.view);
    if (found == images.end())
        return "image-unregistered";
    auto texture = found->second;
    if (texture.textureType != MTLTextureType2D || texture.sampleCount != 1 || texture.buffer ||
        !texture.width || !texture.height)
        return "image-shape";
    if (texture.pixelFormat != MTLPixelFormatR32Uint)
        return "image-format";
    if (!(texture.usage & (slot.write ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead)))
        return "image-usage";
    image = texture;
    return nullptr;
}

id<MTLTexture> backing(id<MTLTexture> view) {
    while (view.parentTexture)
        view = view.parentTexture;
    return view;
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
    std::string shader, rejection;
    bool reportedGuard;
    std::vector<uint8_t> original;
    std::vector<std::pair<unsigned, uint32_t>> constants;
    std::optional<native::Kernel> kernel;
    id<MTLComputePipelineState> pipeline, indirectPipeline, inPlacePipeline;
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
    if (view.textureType != MTLTextureTypeTextureBuffer ||
        (view.pixelFormat != MTLPixelFormatRGBA16Uint && view.pixelFormat != MTLPixelFormatR32Uint) ||
        !view.buffer || !view.gpuResourceID._impl)
        return;
    auto id = view.gpuResourceID._impl;
    std::lock_guard lock(bufferLock);
    if (add)
        views[id] = view;
    else if (auto it = views.find(id); it != views.end() && it->second == view)
        views.erase(it);
}

void martini_image(id<MTLTexture> view, bool add) {
    if (!martini_aggressive() || !view || !view.gpuResourceID._impl)
        return;
    uint64_t key = view.gpuResourceID._impl;
    std::lock_guard lock(bufferLock);
    if (add)
        images[key] = view;
    else if (auto it = images.find(key); it != images.end() && it->second == view)
        images.erase(it);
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
    martini_decision("compute", p ? p->shader.c_str() : "dxil", "winmac", "unclamped-indirect", count);
    return martini_use(p ? p->shader.c_str() : "dxil", "winmac:indirect", {}, threads, count);
}

static bool dispatchProgram(id<MTLComputePipelineState> stock, id<MTLBuffer> heap, const void *arguments,
                            size_t length, MTLSize groups, MTLSize threads, NSMutableArray *retain,
                            void **sample, const MartiniIndirect *batch, const auto &prepare,
                            const auto &encode) {
    MartiniProgram *p = objc_getAssociatedObject(stock, &programKey);
    const bool aggressive = martini_aggressive();
    auto record = [&](const char *route, const char *why = nullptr) {
        if (aggressive) {
            const bool native = !strcmp(route, "martini");
            if (!why)
                why = native ? (batch ? "indirect" : "direct") : route + strlen("winmac:");
            martini_decision("compute", p ? p->shader.c_str() : "dxil", native ? "martini" : "winmac", why,
                             batch ? batch->count : 1);
        }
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
        p->inPlacePipeline = nil;
        p->rejection = ir.rejection;
        if (aggressive && p->kernel->route != native::Route::Metal)
            for (auto &[key, count] : ir.counts)
                if (count && key.starts_with("flow.reject."))
                    p->rejection += ":" + key;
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
        return record("winmac:compiler", p->rejection.empty() ? "compiler" : p->rejection.c_str());
    const bool bounded = aggressive && k.isFlow() && !k.boundedSource.empty();
    if (batch && !bounded && k.indirectSource.empty()) {
        if (aggressive && !p->reportedGuard) {
            p->reportedGuard = true;
            fprintf(stderr,
                    "martini: indirect layout shader=%s stride=%u input=%u uniform=%u rows=%u depth=%u\n",
                    p->shader.c_str(), k.output.step, k.input.step, k.uniform.step, k.rows, k.depth);
        }
        return record("winmac:indirect", "indirect-layout");
    }
    if (batch &&
        (!batch->buffer || !batch->count || batch->offset % 4 || batch->offset > batch->buffer.length ||
         batch->count > (batch->buffer.length - batch->offset) / 20))
        return record("winmac:indirect");
    bool typedCopy = k.d16Copy == 1;
    bool sharedView = false;
    if (k.d16Copy && !typedCopy)
        return record("winmac:contract", "copy-variant");
    if (k.image || k.scatter || k.columns || k.tileFill)
        return record("winmac:contract", k.tileFill        ? "tile-fill"
                                         : k.columns       ? "columns"
                                         : k.scatter       ? "scatter"
                                         : k.halfSize.step ? "mips"
                                                           : "image");
    if ((k.r32Input || k.r32Output) && !aggressive)
        return record("winmac:contract");
    auto dimension = [](NSUInteger x) { return x && x <= 65535; };
    if ((!batch && (!dimension(groups.width) || !dimension(groups.height) || !dimension(groups.depth))) ||
        k.threads != threads.width || k.rows != threads.height || k.depth != threads.depth ||
        (!bounded && (k.rows != 1 || k.depth != 1 || (!batch && (groups.height != 1 || groups.depth != 1)))))
        return record("winmac:grid");
    std::array<Buffer, 7> slots;
    Textures textures{};
    std::array<native::Binding, 7> bindings{k.input, k.output, k.uniform, k.secondOutput};
    if (k.isFlow()) {
        if (k.flow.size() > slots.size() || k.flowTextures.size() > textures.size())
            return record("winmac:contract", "flow-slot-count");
        if (k.flowLoop)
            return record("winmac:contract", "flow-loop");
        if (!bounded && (k.flow.empty() || !k.flowTextures.empty() ||
                         !std::ranges::all_of(k.flow, [](const auto &slot) { return slot.laneStride != 0; })))
            return record("winmac:contract", "flow-address");
        for (size_t i = 0; i < k.flow.size(); ++i)
            bindings[i] = k.flow[i].binding;
        for (size_t i = 0; i < k.flowTextures.size(); ++i) {
            auto &slot = k.flowTextures[i];
            if (const char *why = resolveImage(slot, roots, heap, textures[i]))
                return record("winmac:texture", why);
            for (size_t j = 0; j < i; ++j)
                if ((slot.write || k.flowTextures[j].write) && backing(textures[i]) == backing(textures[j]))
                    return record("winmac:alias", "image-alias");
        }
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        if (!bindings[i].step && i >= k.flow.size())
            continue;
        bool flow = i < k.flow.size();
        bool r32 = flow ? k.flow[i].typed : (k.r32Input && i == 0) || (k.r32Output && i == 1);
        bool typed = r32 || (k.d16ZeroRoot && i == 1) || (typedCopy && i < 2);
        if (!resolve(bindings[i], roots, heap, slots[i], typed, r32, flow ? k.flow[i].write : i == 1))
            return record(typed ? "winmac:typed-view" : "winmac:descriptor");
        if (bounded && (slots[i].bytes % 4 || (batch && slots[i].object == batch->buffer)))
            return record("winmac:bounds");
        for (size_t j = 0; j < i; ++j)
            if (slots[j].object && (!flow || k.flow[i].write || k.flow[j].write) &&
                overlaps(slots[i], slots[j])) {
                // The GPU produces both offsets. Only an exact identity view can be
                // represented by a single read_write argument without aliasing.
                if (aggressive && typedCopy && i == 1 && j == 0 && slots[0].texture == slots[1].texture) {
                    sharedView = true;
                    continue;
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
    if (bounded) {
        // Each shader instruction checks the view-relative address, including
        // accesses whose indices come from CBVs produced earlier on the GPU.
        std::array<uint32_t, 7> sizes{};
        for (size_t i = 0; i < k.flow.size(); ++i)
            sizes[i] = uint32_t(slots[i].bytes);
        if (!k.flow.empty() && !prepare(nil, sizes, 7))
            return record("winmac:upload");
    } else if (batch) {
        // The clamp limits a productive record to 2^20 groups. Its GPU-written
        // dimensions remain opaque. Bound each store by the original UAV view.
        if (!k.output.step || slots[1].bytes % k.output.step || slots[1].object == batch->buffer)
            return record("winmac:bounds");
        std::array capacity{uint32_t(slots[1].bytes / k.output.step)};
        if (!prepare(nil, capacity, 2))
            return record("winmac:upload");
    } else if (k.isFlow()) {
        std::array<native::FlowView, 7> views{};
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
        if (!(slots[0].texture.usage & MTLTextureUsageShaderRead) ||
            (!sharedView && slots[0].object == slots[1].object) || slots[2].bytes < k.uniform.step ||
            slots[2].offset % 16 || roots.size() < 10)
            return record("winmac:bounds");
    } else if (k.d16ZeroRoot) {
        const auto &dst = slots[1];
        auto range =
            k.d16ZeroRange({unsigned(groups.width), 1, 1},
                           {dst.object.gpuAddress, dst.offset, dst.bytes, dst.object.length, true}, roots);
        if (!range)
            return record("winmac:bounds");
        if (!prepare(dst.texture, *range, 2))
            return record("winmac:upload");
    } else if (k.secondOutput.step
                   ? lanes != 1 || !k.acceptsPair(slots[1].bytes, slots[3].bytes)
                   : !k.accepts(lanes, slots[0].bytes, slots[1].bytes, slots[2].bytes, k.r32Output))
        return record("winmac:bounds");
    if (sharedView)
        slots[1] = {}; // The same texture is already retained and bound at slot zero.
    auto &pipeline = batch ? p->indirectPipeline : sharedView ? p->inPlacePipeline : p->pipeline;
    if (!pipeline) {
        NSError *error = nil;
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        if (sharedView)
            options.preprocessorMacros = @{@"MARTINI_SHARED_VIEW" : @1};
        const char *source = bounded     ? k.boundedSource.c_str()
                             : batch     ? k.indirectSource.c_str()
                             : typedCopy ? k.typedCopySource().data()
                                         : k.source.c_str();
        auto library = [stock.device newLibraryWithSource:@(source) options:options error:&error];
        auto function = [library newFunctionWithName:@"specialized"];
        if (function)
            pipeline = [stock.device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline || uint64_t(k.threads) * k.rows * k.depth > pipeline.maxTotalThreadsPerThreadgroup) {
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
    for (auto texture : textures)
        if (texture)
            [retain addObject:texture];
    record("martini", bounded      ? (k.flowFP32 ? "bounded-fp32" : "bounded-flow")
                      : sharedView ? "copy-read-write"
                                   : nullptr);
    encode(pipeline, slots, textures);
    return true;
}

bool martini_dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> stock,
                      id<MTLBuffer> heap, const void *arguments, size_t length, MTLSize groups,
                      MTLSize threads, NSMutableArray *retain, void **sample, const MartiniIndirect *batch) {
    return dispatchProgram(
        stock, heap, arguments, length, groups, threads, retain, sample, batch,
        [&](id<MTLTexture> texture, const auto &range, NSUInteger index) {
            if (texture)
                [encoder setTexture:texture atIndex:0];
            [encoder setBytes:range.data() length:sizeof(range) atIndex:index];
            return true;
        },
        [&](id<MTLComputePipelineState> pipeline, const auto &slots, const Textures &textures) {
            [encoder setComputePipelineState:pipeline];
            for (size_t i = 0; i < textures.size(); ++i)
                if (textures[i])
                    [encoder setTexture:textures[i] atIndex:i];
            if (slots[0].texture) {
                [encoder setTexture:slots[0].texture atIndex:0];
                if (slots[1].texture)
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
        [&](id<MTLTexture> texture, const auto &range, NSUInteger index) {
            // Same alignment as WinMac's mtl4_tlab_push. On exhaustion leave
            // the table unchanged and let stock handle the allocation.
            constexpr size_t reserved = (sizeof(range) + 15) & ~size_t(15);
            if (!upload.base || !upload.address || !upload.used || *upload.used > upload.capacity ||
                upload.capacity - *upload.used < reserved || *upload.used % 16)
                return false;
            memcpy(upload.base + *upload.used, range.data(), sizeof(range));
            [table setAddress:upload.address + *upload.used atIndex:index];
            if (texture)
                [table setTexture:texture.gpuResourceID atIndex:0];
            *upload.used += reserved;
            return true;
        },
        [&](id<MTLComputePipelineState> pipeline, const auto &slots, const Textures &textures) {
            [encoder setComputePipelineState:pipeline];
            for (size_t i = 0; i < textures.size(); ++i)
                if (textures[i])
                    [table setTexture:textures[i].gpuResourceID atIndex:i];
            if (slots[0].texture) {
                [table setTexture:slots[0].texture.gpuResourceID atIndex:0];
                if (slots[1].texture)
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
