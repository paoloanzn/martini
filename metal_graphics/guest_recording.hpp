#pragma once
// Private to device.mm. Include after the guest's Operation/Recording definitions.
#import <Foundation/Foundation.h>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <utility>
#include <vector>
#include <zlib.h>

namespace martini::xbox {
// Snapshot on the submitter. No guest reads, descriptor lookups, texture creation,
// encoder breaks, command-buffer waits or retained recordings on behalf of the graph.
class GuestRecording {
    std::atomic_uint64_t first_ = 0;
    uint64_t count_ = 0;
    bool onRoute_ = false;
    bool sequenceOnly_ = false;
    bool selected(uint64_t frame) const noexcept {
        auto first = first_.load();
        return frame >= first && frame - first < count_;
    }
    std::atomic_uint64_t dropped_ = 0;
    std::atomic_bool stopped_ = false, outputFailed_ = false;
    // Reserve up to one present per selected frame even when graph bookkeeping
    // is saturated. This also bounds the extra queue space to 120 small batches.
    size_t reservedPresents_ = 0;

    // SubmitJobs serializes encoding (also in inline mode). Keys must not keep
    // Metal objects alive or let reuse of a guest pointer/VA produce a match.
    NSMapTable* metal_ =
        [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsWeakMemory |
                                           NSPointerFunctionsObjectPointerPersonality
                              valueOptions:NSPointerFunctionsStrongMemory];
    using Object = std::shared_ptr<GraphicsObject>;
    using Weak = std::weak_ptr<GraphicsObject>;
    std::map<Weak, uint64_t, std::owner_less<Weak>> guest_;
    uint64_t nextID_ = 0;
    uint64_t guestFrame_ = 0;
    uint64_t identity(id object) {
        if (!object) {
            return 0;
        }
        if (NSNumber* number = [metal_ objectForKey:object]) {
            return number.unsignedLongLongValue;
        }
        [metal_ setObject:@(++nextID_) forKey:object];
        return nextID_;
    }
    uint64_t guestID(const Object& object) {
        if (!object) {
            return 0;
        }
        auto [it, added] = guest_.try_emplace(object, 0);
        if (added) {
            it->second = ++nextID_;
        }
        return it->second;
    }
    // Keys and tags are literals. Variable strings (hashes and reasons) are
    // copied while valid; all escaping, formatting and file I/O happen off-thread.
    struct Fields {
        std::vector<std::pair<const char*, uint64_t>> numbers;
        std::vector<std::pair<const char*, const char*>> tags;
        void number(const char* key, uint64_t value) {
            numbers.emplace_back(key, value);
        }
        void tag(const char* key, const char* value) {
            tags.emplace_back(key, value);
        }
        void append(NSMutableDictionary* row) const {
            for (auto [key, value] : numbers) {
                row[@(key)] = @(value);
            }
            for (auto [key, value] : tags) {
                row[@(key)] = @(value);
            }
        }
    };
    struct Access : Fields {
        uint64_t resource = 0, width = 0, height = 0, format = 0;
        bool physical = false, buffer = false;
        const char* mode = "binding";
        const char* evidence = nullptr;
        int target = -1;
        void requested(GuestRecording& owner, const Object& object) {
            if (!object) {
                return;
            }
            const auto& desc = object->data().resource;
            resource = owner.guestID(object);
            buffer = desc.dimension == 1;
            width = desc.width;
            height = desc.height;
            format = desc.format;
            number("guest_resource", resource);
            if (!buffer) {
                number("guest_format", format);
            }
        }
        void texture(GuestRecording& owner, id<MTLTexture> tex, uint64_t level = 0,
                     uint64_t slice = 0) {
            if (!tex) {
                return;
            }
            number("view", owner.identity(tex));
            number("view_format", tex.pixelFormat);
            number("view_levels", tex.mipmapLevelCount);
            number("view_layers", tex.arrayLength);
            while (auto parent = tex.parentTexture) {
                level += tex.parentRelativeLevel;
                slice += tex.parentRelativeSlice;
                tex = parent;
            }
            number("mip", level);
            number("slice", slice);
            if (auto storage = tex.buffer) {
                // A texture subresource isn't a contiguous byte interval. Keep
                // this alias evidence separate from buffer dependency keys.
                number("backing_buffer", owner.identity(storage));
                number("buffer_offset", tex.bufferOffset);
                number("row_bytes", tex.bufferBytesPerRow);
            }
            resource = owner.identity(tex);
            physical = true;
            buffer = false;
            width = tex.width;
            height = tex.height;
            format = tex.pixelFormat;
            number("samples", tex.sampleCount);
        }
        void bytes(GuestRecording& owner, const auto& slice, uint64_t length) {
            if (!slice.buffer || !length || slice.offset > slice.buffer.length ||
                length > slice.buffer.length - slice.offset) {
                return;
            }
            physical = buffer = true;
            resource = owner.identity(slice.buffer);
            width = slice.buffer.length;
            number("offset", slice.offset);
            number("length", length);
        }
    };
    enum class Images { off, frames, passes } images_ = Images::off;
    static constexpr size_t MiB = 1024 * 1024;
    // The counters survive a dropped batch, a watchdog refund and recorder teardown.
    // A frame never competes with an attachment for slots or staging bytes.
    struct Pool {
        std::atomic_size_t live = 0;
        size_t bytes = 0, count = 0;
    };
    std::shared_ptr<Pool> composites_, attachments_;
    struct Snapshot {
        std::shared_ptr<Pool> pool;
        size_t width, height, pitch;
        MTLPixelFormat format;
        int slot;
        id<MTLBuffer> data = nil;
        Snapshot(const std::shared_ptr<Pool>& storage, id<MTLTexture> tex, size_t stride, int index)
            : pool(storage), width(tex.width), height(tex.height), pitch(stride),
              format(tex.pixelFormat), slot(index) {
            pool->live += pitch * height;
        }
        ~Snapshot() {
            pool->live -= pitch * height;
        }
        static unsigned pixelSize(MTLPixelFormat format) {
            switch (format) {
            case MTLPixelFormatR8Unorm:
                return 1;
            case MTLPixelFormatRG8Unorm:
            case MTLPixelFormatR16Unorm:
            case MTLPixelFormatR16Float:
            case MTLPixelFormatDepth16Unorm:
                return 2;
            case MTLPixelFormatRGBA8Unorm:
            case MTLPixelFormatRGBA8Unorm_sRGB:
            case MTLPixelFormatBGRA8Unorm:
            case MTLPixelFormatBGRA8Unorm_sRGB:
            case MTLPixelFormatRGB10A2Unorm:
            case MTLPixelFormatBGR10A2Unorm:
            case MTLPixelFormatRG16Float:
            case MTLPixelFormatR32Float:
            case MTLPixelFormatDepth32Float:
            case MTLPixelFormatDepth32Float_Stencil8:
                return 4;
            case MTLPixelFormatRGBA16Unorm:
            case MTLPixelFormatRGBA16Float:
            case MTLPixelFormatRG32Float:
                return 8;
            case MTLPixelFormatRGBA32Float:
                return 16;
            default:
                return 0;
            }
        }
        // Opaque diagnostic RGB. No alpha compositing or HDR/display transform.
        static uint8_t channel(float v) {
            return !(v > 0) ? 0 : v >= 1 ? 255 : uint8_t(v * 255 + 0.5f);
        }
        void rgb(const uint8_t* src, uint8_t* dst) const {
            auto word = [&](unsigned i) {
                uint16_t n;
                std::memcpy(&n, src + i * 2, 2);
                return n;
            };
            auto real = [&](unsigned i) {
                float n;
                std::memcpy(&n, src + i * 4, 4);
                return channel(n);
            };
            auto halfValue = [&](unsigned i) {
                return channel(float(std::bit_cast<_Float16>(word(i))));
            };
            auto gray = [&](uint8_t v) { dst[0] = dst[1] = dst[2] = v; };
            switch (format) {
            case MTLPixelFormatR8Unorm:
                gray(src[0]);
                break;
            case MTLPixelFormatRG8Unorm:
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = 0;
                break;
            case MTLPixelFormatR16Unorm:
            case MTLPixelFormatDepth16Unorm:
                gray(word(0) >> 8);
                break;
            case MTLPixelFormatRGBA16Unorm:
                for (unsigned i = 0; i < 3; ++i) {
                    dst[i] = word(i) >> 8;
                }
                break;
            case MTLPixelFormatR16Float:
                gray(halfValue(0));
                break;
            case MTLPixelFormatRG16Float:
            case MTLPixelFormatRGBA16Float:
                dst[0] = halfValue(0);
                dst[1] = halfValue(1);
                dst[2] = format == MTLPixelFormatRG16Float ? 0 : halfValue(2);
                break;
            case MTLPixelFormatRG32Float:
            case MTLPixelFormatRGBA32Float:
                dst[0] = real(0);
                dst[1] = real(1);
                dst[2] = format == MTLPixelFormatRG32Float ? 0 : real(2);
                break;
            case MTLPixelFormatR32Float:
            case MTLPixelFormatDepth32Float:
            case MTLPixelFormatDepth32Float_Stencil8:
                gray(real(0));
                break;
            case MTLPixelFormatBGRA8Unorm:
            case MTLPixelFormatBGRA8Unorm_sRGB:
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
                break;
            case MTLPixelFormatRGB10A2Unorm:
            case MTLPixelFormatBGR10A2Unorm: {
                uint32_t v;
                std::memcpy(&v, src, 4);
                unsigned r = format == MTLPixelFormatRGB10A2Unorm ? 0 : 2;
                dst[r] = uint8_t(v >> 2);
                dst[1] = uint8_t(v >> 12);
                dst[2 - r] = uint8_t(v >> 22);
                break;
            }
            default:
                std::memcpy(dst, src, 3);
                break;
            }
        }
        // Single IDAT, RGB8, Sub filter. zlib is already linked by xbox-host.
        NSData* png() const {
            auto src = static_cast<const uint8_t*>(data.contents);
            if (!src) {
                return nil;
            }
            size_t row = 1 + width * 3;
            std::vector<uint8_t> pixels(row * height);
            auto step = pixelSize(format);
            for (size_t y = 0; y < height; ++y) {
                auto line = pixels.data() + y * row;
                line[0] = 1;
                for (size_t x = 0; x < width; ++x) {
                    rgb(src + y * pitch + x * step, line + 1 + x * 3);
                }
                for (size_t x = row - 1; x > 3; --x) {
                    line[x] -= line[x - 3];
                }
            }
            uLongf length = compressBound(pixels.size());
            std::vector<uint8_t> compressed(length);
            if (compress2(compressed.data(), &length, pixels.data(), pixels.size(), Z_BEST_SPEED) !=
                Z_OK) {
                return nil;
            }
            auto encoded = [NSMutableData dataWithCapacity:length + 57];
            auto bytes = [&](const void* block, size_t n) {
                if (n) {
                    [encoded appendBytes:block length:n];
                }
            };
            auto chunk = [&](const char* name, const uint8_t* payload, uint32_t n) {
                auto crc = crc32(0, reinterpret_cast<const Bytef*>(name), 4);
                if (n) {
                    crc = crc32(crc, payload, n);
                }
                auto sizeBE = __builtin_bswap32(n);
                auto crcBE = __builtin_bswap32(uint32_t(crc));
                bytes(&sizeBE, 4);
                bytes(name, 4);
                bytes(payload, n);
                bytes(&crcBE, 4);
            };
            uint8_t header[13] = {0, 0, uint8_t(width >> 8),  uint8_t(width),
                                  0, 0, uint8_t(height >> 8), uint8_t(height),
                                  8, 2};
            bytes("\x89PNG\r\n\x1a\n", 8);
            chunk("IHDR", header, 13);
            chunk("IDAT", compressed.data(), uint32_t(length));
            chunk("IEND", nullptr, 0);
            return encoded;
        }
    };
    struct Pass : Fields {
        const char* type = "unknown";
        const char* label = nullptr;
        const char* outcome = nullptr;
        std::string reason;
        uint64_t ts = 0, cpu = 0, drawsBefore = 0;
        bool shaderWork = false, raster = false, mesh = false, truncated = false;
        unsigned missingImages = 0, walks = 0;
        id<MTLBuffer> grid = nil;
        size_t gridOffset = 0;
        const char* rayPath = nullptr;
        Fields pipeline;
        std::vector<std::pair<const char*, std::string>> hashes;
        std::vector<Access> uses;
        std::vector<std::shared_ptr<Snapshot>> snapshots;
        const char* imageNote = nullptr;
        size_t runDraws = 0;
        const char* imageStage(bool fragment) const {
            if (!raster) {
                return "compute";
            }
            if (fragment) {
                return "fragment";
            }
            return mesh ? "mesh" : "vertex";
        }
        void finish(bool ok, bool deferred, uint64_t draws, bool batched) {
            if (!outcome) {
                if (!ok) {
                    result("refused", "encoder rejected operation");
                } else if (shaderWork && deferred) {
                    result("deferred", "pipeline unavailable or held");
                } else if (raster && draws == drawsBefore) {
                    result("skipped", "no raster work issued (targets or scissor)");
                }
            }
            if (!raster) {
                return;
            }
            number("draws", draws - drawsBefore);
            if (outcome) {
                return;
            }
            tagAttachments(batched);
        }
        void tagAttachments(bool batched) {
            const char* evidence = batched ? "render run attachment" : "render attachment";
            const char* load = batched ? "run_load" : "load";
            const char* store = batched ? "run_store" : "store";
            for (auto& a : uses) {
                if (a.target >= 0 && a.physical) {
                    a.evidence = evidence;
                    a.tag(load, "load");
                    a.tag(store, "store");
                }
            }
        }
        void result(const char* status, const char* why) {
            outcome = status;
            reason.assign(why, strnlen(why, 512));
        }
    };
    // A retirement callback only owns this small receipt, never the device,
    // recorder, writer queue or pass data. A lost callback is not success.
    struct Receipt {
        std::atomic_bool ready = false;
        const char* status = "unknown";
        uint64_t ts = 0, start = 0, end = 0;
        NSInteger error = 0;
        void append(NSMutableDictionary* row) const {
            if (error) {
                row[@"command_error"] = @(error);
            }
            if (ts) {
                row[@"command_retired_ns"] = @(ts);
            }
            if (end) {
                row[@"command_gpu_start_ns"] = @(start);
                row[@"command_gpu_end_ns"] = @(end);
            }
        }
        void retire(id<MTLCommandBuffer> work) {
            ts = now();
            if (work && work.status == MTLCommandBufferStatusCompleted) {
                status = "completed";
                double a = work.GPUStartTime, b = work.GPUEndTime;
                if (a > 0 && b > a && b < 1.0e10) {
                    start = uint64_t(a * 1e9);
                    end = uint64_t(b * 1e9);
                }
            } else if (work && work.status == MTLCommandBufferStatusError) {
                status = "failed";
                error = work.error.code;
            }
            ready.store(true, std::memory_order_release);
        }
    };

  public:
    struct Batch {
        GuestRecording& owner;
        uint64_t frame, queue, command = 0, presentation = 0;
        std::vector<Pass> passes;
        std::shared_ptr<Receipt> receipt = std::make_shared<Receipt>();
        size_t attempted = 0;
        Pass* current = nullptr;
        bool reservedPresent = false;
        const char* rasterStage = nullptr;
        Batch(GuestRecording& recorder, uint64_t token, id<MTLCommandQueue> metalQueue)
            : owner(recorder), frame(token), queue(recorder.identity(metalQueue)) {}
        void observe(auto&& take) noexcept {
            if (current) {
                try {
                    take(*current);
                } catch (...) {
                    owner.stopped_ = true;
                    ++owner.dropped_;
                    passes.pop_back();
                    current = nullptr;
                }
            }
        }
        Access& use(Pass& pass, const char* mode, const char* evidence, const Object& obj = {}) {
            auto& a = pass.uses.emplace_back();
            a.mode = mode;
            a.evidence = evidence;
            a.requested(owner, obj);
            return a;
        }
        void attachment(Pass& pass, const Attachment& view, int slot, const char* mode) {
            auto& a = use(pass, mode, "guest attachment request", view.resource);
            a.target = slot;
            if (slot < 8) {
                a.number("attachment", slot);
            } else {
                a.tag("attachment", "depth_stencil");
            }
            a.number("guest_mip", view.level);
            a.number("guest_slice", view.first);
            a.number("slices", view.count);
            a.number("guest_view_format", view.format);
        }
        void arguments(Pass& pass, const ShaderWork& work) {
            auto& fields = pass.pipeline;
            auto& records = work.records;
            fields.number("indirect", bool(records.args));
            if (records.args) {
                fields.number("stride", records.stride);
                fields.number("limit", records.limit);
                auto& args = use(pass, "binding", "indirect arguments", records.args);
                args.number("guest_offset", records.offset);
                if (records.limit) {
                    args.number("guest_length", uint64_t(records.limit - 1) * records.stride +
                                                    uint64_t(records.words) * 4);
                }
                if (records.counter) {
                    auto& count = use(pass, "binding", "indirect count", records.counter);
                    count.number("guest_offset", records.countOffset);
                    count.number("guest_length", 4);
                }
            } else {
                static constexpr const char* keys[] = {"arg0", "arg1", "arg2", "arg3", "arg4"};
                for (size_t i = 0; i < work.args.size(); ++i) {
                    fields.number(keys[i], work.args[i]);
                }
            }
        }
        void describe(Pass& pass, const ShaderWork& work) {
            pass.shaderWork = true;
            pass.raster = work.kind != ShaderWork::dispatch;
            pass.mesh = work.kind == ShaderWork::mesh;
            pass.type = pass.raster ? "render" : "compute";
            static constexpr const char* names[] = {"draw", "indexed", "dispatch", "mesh"};
            pass.label = names[work.kind];
            arguments(pass, work);
            if (!work.pipeline || !work.pipeline->data().program) {
                return;
            }
            auto& program = *work.pipeline->data().program;
            pass.pipeline.number("guest_pipeline", owner.guestID(work.pipeline));
            static constexpr const char* stages[] = {"vs", "ps", "ds", "hs",
                                                     "gs", "as", "ms", "cs"};
            for (auto& part : program.shaders) {
                if (pass.hashes.size() == 16) {
                    pass.truncated = true;
                    ++owner.dropped_;
                    break;
                }
                if (part && unsigned(part->stage) < std::size(stages)) {
                    pass.hashes.emplace_back(stages[unsigned(part->stage)],
                                             part->hash.substr(0, 128));
                }
            }
            // Compute dispatches can still have guest graphics targets in the snapshot.
            if (pass.raster) {
                rasterState(pass, work, program.settings);
            }
        }
        void rasterState(Pass& pass, const ShaderWork& work, const GraphicsSettings& settings) {
            auto& fields = pass.pipeline;
            const auto& bindings = *work.bindings.raster;
            fields.number("topology", bindings.topology);
            fields.number("rectangle", bindings.topology == 17);
            fields.number("depth_test", settings.depth[0]);
            fields.number("depth_write", settings.depth[1]);
            fields.number("depth_compare", settings.depth[2]);
            fields.number("stencil_test", settings.depth[3]);
            fields.number("samples", settings.samples);
            fields.number("sample_mask", settings.sampleMask);
            fields.number("guest_sample_mask", bindings.sampleMask);
            fields.number("stencil_ref", bindings.stencil);
            fields.number("alpha_to_coverage", settings.blend[0]);
            fields.number("viewports", bindings.viewports.size());
            fields.number("scissors", bindings.scissors.size());
            if (work.kind == ShaderWork::indexed) {
                fields.number("index_format", bindings.index.layout);
                fields.number("index_bytes", bindings.index.size);
            }
            attachments(pass, bindings, settings);
        }
        void attachments(Pass& pass, const RasterBindings& bindings,
                         const GraphicsSettings& settings) {
            for (unsigned i = 0; i < bindings.colors.size(); ++i) {
                auto& color = bindings.colors[i];
                if (color.resource) {
                    auto blend = settings.blend.data() + 2 + (settings.blend[1] ? i * 10 : 0);
                    attachment(pass, color, i, (blend[9] & 15) ? "read_write" : "read");
                    auto& a = pass.uses.back();
                    a.number("write_mask", blend[9] & 15);
                    a.number("blend", blend[0]);
                }
            }
            if (bindings.depth.resource) {
                bool writes = (settings.depth[0] && settings.depth[1]) ||
                              (settings.depth[3] && (settings.depth[4] & 0xff00));
                attachment(pass, bindings.depth, 8, writes ? "read_write" : "read");
            }
        }
        void describe(Pass& pass, const ClearTarget& clear) {
            pass.type = "clear";
            pass.label = clear.twinPlane ? "clear plane"
                         : clear.flags   ? "clear depth/stencil"
                                         : "clear color";
            pass.number("flags", clear.flags);
            pass.number("rects", clear.rects.size());
            if (clear.twinPlane) {
                pass.number("plane", *clear.twinPlane);
            }
            // Preserve NaNs, signed zero, etc. without emitting non-JSON floats.
            if (clear.flags & 1) {
                pass.number("depth_bits", std::bit_cast<uint32_t>(clear.depth));
            }
            if (clear.flags & 2) {
                pass.number("stencil", clear.stencil);
            }
            if (!clear.flags) {
                static constexpr const char* keys[] = {"r_bits", "g_bits", "b_bits", "a_bits"};
                for (unsigned i = 0; i < 4; ++i) {
                    pass.number(keys[i], std::bit_cast<uint64_t>(clear.color[i]));
                }
            }
            attachment(pass, clear.view, clear.flags ? 8 : 0, "write");
        }
        void describe(Pass& pass, const TextureCopy& copy) {
            pass.type = "copy";
            pass.label = copy.source.buffer ? "upload"
                         : copy.dest.buffer ? "readback"
                                            : "texture copy";
            auto endpoint = [&](const CopyEndpoint& point, auto area, const char* mode) {
                auto& a = use(pass, mode, "texture transfer", point.resource);
                a.number("x", point.origin[0]);
                a.number("y", point.origin[1]);
                a.number("z", point.origin[2]);
                a.number("copy_width", area[0]);
                a.number("copy_height", area[1]);
                a.number("copy_depth", area[2]);
                if (point.buffer) {
                    a.number("footprint_offset", point.footprint.offset);
                    a.number("row_pitch", point.footprint.rowPitch);
                } else {
                    a.number("guest_mip", point.level);
                    a.number("guest_slice", point.slice);
                }
            };
            endpoint(copy.source, copy.area, "read");
            endpoint(copy.dest, copy.destinationArea, "write");
        }
        void describe(Pass& pass, const BufferCopy& copy) {
            pass.type = "copy";
            pass.label = "buffer copy";
            pass.number("bytes", copy.bytes);
            use(pass, "read", "buffer copy", copy.source).number("guest_offset", copy.from);
            use(pass, "write", "buffer copy", copy.dest).number("guest_offset", copy.to);
        }
        void describe(Pass& pass, const MemoryCopy& copy) {
            pass.type = "copy";
            pass.label = "memory copy";
            pass.number("bytes", copy.bytes);
            use(pass, "read", "memory copy");
            use(pass, "write", "memory copy");
        }
        void describe(Pass& pass, const BufferFill& fill) {
            pass.type = "clear";
            pass.label = "buffer fill";
            pass.number("bytes", fill.length);
            pass.number("byte", fill.byte);
            auto& a = use(pass, "write", "buffer fill", fill.dest);
            if (fill.dest) {
                a.number("guest_offset", fill.offset);
            }
        }
        void describe(Pass& pass, const QueryWrite& query) {
            pass.type = "query";
            pass.label = "resolve guest queries";
            pass.number("query_type", query.type);
            pass.number("bytes", query.length);
            use(pass, "write", "guest query destination", query.destination)
                .number("guest_offset", query.offset);
        }
        void describe(Pass& pass, const Barrier& barrier) {
            pass.type = "barrier";
            pass.number("flags", barrier.flags);
            pass.number("control", barrier.control);
            pass.number("bytes", barrier.size);
            if (barrier.discard) {
                use(pass, "binding", "guest discard request", barrier.discard);
            }
        }
        void describe(Pass& pass, const MemoryPoint& point) {
            pass.type = "memory";
            static constexpr const char* names[] = {"compare", "write", "gpu time", "system time"};
            pass.label = names[point.op];
            pass.number("bytes", point.bytes);
        }
        void presentationPlanes(Pass& pass, const auto& planes, const char* why, bool skipped) {
            pass.type = "present";
            pass.label = "compose guest planes";
            if (why) {
                pass.result(skipped ? "skipped" : "refused", why);
                if (owner.composites_) {
                    pass.imageNote = "no composed output";
                }
            }
            const char* mode = why ? "binding" : "read";
            for (size_t i = 0; i < planes.size(); ++i) {
                auto& a = use(pass, mode, "selected presentation plane");
                a.texture(owner, planes[i]);
                a.number("slot", i);
                a.tag("stage", "fragment");
            }
        }
        void start() noexcept {
            current = nullptr;
            ++attempted;
            if (!reservedPresent && owner.stopped_) {
                ++owner.dropped_;
                return;
            }
            try {
                current = &passes.emplace_back();
                current->ts = now();
            } catch (...) {
                owner.stopped_ = true;
                ++owner.dropped_;
            }
        }
        void begin(const Operation& op, size_t index, uint64_t draws) noexcept {
            start();
            observe([&](Pass& pass) {
                pass.number("list_operation", index);
                pass.drawsBefore = draws;
                std::visit([&](const auto& action) { describe(pass, action); }, op);
                pass.ts = now();
                pass.cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
            });
        }
        void skip(const char* reason) noexcept {
            observe([&](Pass& pass) { pass.result("skipped", reason); });
        }
        void emptyPrefix() noexcept {
            observe([](Pass& pass) { pass.number("gpu_empty_prefix", 1); });
        }
        void refuse(const char* reason) noexcept {
            observe([&](Pass& pass) { pass.result("refused", reason); });
        }
        void end(bool ok, bool deferred, uint64_t draws, bool batched) noexcept {
            observe([&](Pass& pass) {
                pass.number("end_ns", now());
                auto finish = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
                if (pass.cpu && finish >= pass.cpu) {
                    pass.number("cpu_ns", finish - pass.cpu);
                }
                pass.finish(ok, deferred, draws, batched);
            });
            current = nullptr;
        }
        // A run belongs to its final successfully queued guest operation, never
        // the operation which happened to flush it. Indices survive vector growth.
        size_t runEnd = SIZE_MAX;
        void queuedDraw() noexcept {
            if (owner.attachments_) {
                runEnd = current ? passes.size() - 1 : SIZE_MAX;
            }
        }
        struct Copies {
            id<MTLCommandBuffer> work;
            EncoderOrder* order;
            id<MTLBlitCommandEncoder> blit = nil;
            bool begin() {
                if (!blit) {
                    blit = [work blitCommandEncoder];
                    if (blit && order) {
                        order->barrier();
                        order->wait(blit);
                    }
                }
                return blit != nil;
            }
            ~Copies() {
                if (blit && order) {
                    order->finish(blit);
                    order->barrier();
                } else if (blit) {
                    [blit endEncoding];
                }
            }
        };
        static size_t readbackPitch(id<MTLTexture> tex, Pass& pass) {
            if (!tex) {
                pass.imageNote = "missing composed target";
                return 0;
            }
            auto step = Snapshot::pixelSize(tex.pixelFormat);
            if (!step || tex.framebufferOnly || tex.storageMode == MTLStorageModeMemoryless ||
                tex.sampleCount != 1 ||
                (tex.textureType != MTLTextureType2D && tex.textureType != MTLTextureType2DArray)) {
                pass.imageNote = "unsupported texture format, type, samples or storage";
                return 0;
            }
            if (!tex.width || !tex.height || tex.width > 8192 || tex.height > 8192 ||
                tex.width * tex.height > 16 * MiB) {
                pass.imageNote = "image dimensions exceed limit";
                return 0;
            }
            return (tex.width * step + 255) & ~size_t(255);
        }
        void snapshot(Pass& pass, Copies& copies, id<MTLTexture> tex, int slot) noexcept {
            bool frameImage = slot < 0;
            auto& pool = frameImage ? owner.composites_ : owner.attachments_;
            if (!pool) {
                return;
            }
            size_t pitch = readbackPitch(tex, pass);
            if (!pitch) {
                return;
            }
            size_t bytes = pitch * tex.height;
            if (bytes > 64 * MiB || pool->live.load() + bytes > (frameImage ? 256 : 96) * MiB ||
                pool->count >= (frameImage ? 120 : 256) ||
                (!frameImage && pool->bytes + bytes > 512 * MiB)) {
                pass.imageNote = frameImage ? "frame readback budget exhausted"
                                            : "attachment readback budget exhausted";
                return;
            }
            try {
                auto shot = std::make_shared<Snapshot>(pool, tex, pitch, slot);
                shot->data = [copies.work.device newBufferWithLength:bytes
                                                             options:MTLResourceStorageModeShared];
                if (!shot->data) {
                    pass.imageNote = "readback allocation failed";
                    return;
                }
                pass.snapshots.push_back(shot);
                if (!copies.begin()) {
                    pass.snapshots.pop_back();
                    pass.imageNote = "readback encoder failed";
                    return;
                }
                // Pin each independent staging allocation against real completion,
                // even if retirement returns nil early or enqueue discards the batch.
                [copies.work addCompletedHandler:^(id<MTLCommandBuffer>) { (void)shot; }];
                auto option = shot->format == MTLPixelFormatDepth32Float_Stencil8
                                  ? MTLBlitOptionDepthFromDepthStencil
                                  : MTLBlitOptionNone;
                [copies.blit copyFromTexture:tex
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(tex.width, tex.height, 1)
                                    toBuffer:shot->data
                           destinationOffset:0
                      destinationBytesPerRow:pitch
                    destinationBytesPerImage:0
                                     options:option];
                pool->bytes += bytes;
                ++pool->count;
            } catch (...) {
                pass.imageNote = "readback preparation failed";
            }
        }
        void rendered(id<MTLCommandBuffer> work, EncoderOrder& order, MTLRenderPassDescriptor* desc,
                      size_t run = 0) noexcept {
            if (!owner.attachments_) {
                return;
            }
            auto index =
                run ? std::exchange(runEnd, SIZE_MAX) : (current ? passes.size() - 1 : SIZE_MAX);
            if (index >= passes.size()) {
                return;
            }
            auto& pass = passes[index];
            if (pass.outcome || !pass.raster) {
                return;
            }
            pass.runDraws = run;
            captureAttachments(pass, work, order, desc);
        }
        void captureAttachments(Pass& pass, id<MTLCommandBuffer> work, EncoderOrder& order,
                                MTLRenderPassDescriptor* desc) noexcept {
            Copies copies{work, &order};
            for (const auto& a : pass.uses) {
                if (a.target < 0 || !a.physical) {
                    continue;
                }
                MTLRenderPassAttachmentDescriptor* slot =
                    a.target == 8 ? (MTLRenderPassAttachmentDescriptor*)desc.depthAttachment
                                  : desc.colorAttachments[a.target];
                if (!slot.texture || slot.storeAction != MTLStoreActionStore || slot.level ||
                    slot.slice || slot.depthPlane) {
                    pass.imageNote = "attachment not stored or unsupported subresource";
                    continue;
                }
                if (desc.renderTargetArrayLength > 1) {
                    pass.imageNote = "first array layer only";
                }
                snapshot(pass, copies, slot.texture, a.target);
            }
        }
        void cleared(id<MTLCommandBuffer> work, EncoderOrder& order, id<MTLTexture> tex,
                     const ClearTarget& action) noexcept {
            if (!owner.attachments_ || !current || current->outcome) {
                return;
            }
            if (!action.view.count) {
                return;
            }
            if (action.flags && !(action.flags & 1)) {
                current->imageNote = "stencil-only clear";
                return;
            }
            if (action.view.count > 1) {
                current->imageNote = "first array layer only";
            }
            Copies copies{work, &order};
            snapshot(*current, copies, tex, action.flags ? 8 : 0);
        }
        void targets(const std::array<id<MTLTexture>, 8>& colors, id<MTLTexture> depth) noexcept {
            observe([&](Pass& pass) {
                for (auto& a : pass.uses) {
                    if (a.target >= 0) {
                        auto texture = a.target == 8 ? depth : colors[a.target];
                        a.texture(owner, texture);
                    }
                }
            });
        }
        void outputs(uint32_t mask) noexcept {
            observe([&](Pass& pass) {
                pass.pipeline.number("fragment_targets", mask);
                for (auto& a : pass.uses) {
                    if (a.target >= 0 && a.target < 8 && !(mask & (1u << a.target))) {
                        a.mode = "read";
                    }
                }
            });
        }
        void clear(const ClearTarget& action, id<MTLTexture> tex, bool direct) noexcept {
            observe([&](Pass& pass) {
                auto& a = pass.uses.front();
                bool volume = tex.textureType == MTLTextureType3D;
                a.texture(owner, tex, volume ? action.view.level : 0,
                          volume ? action.view.first : 0);
                if (direct) {
                    a.evidence = "attachment clear";
                    a.tag("load", "clear");
                    a.tag("store", "store");
                } else {
                    a.evidence = "staged clear blit";
                }
            });
        }
        void copyTexture(bool dest, id<MTLTexture> tex, const CopyEndpoint& point) noexcept {
            observe([&](Pass& pass) {
                auto& a = pass.uses.at(dest);
                a.texture(owner, tex, point.level, point.slice);
                a.number("resolved_owner", owner.guestID(point.resource));
            });
        }
        void buffer(size_t index, const auto& slice, uint64_t length) noexcept {
            observe([&](Pass& pass) { pass.uses.at(index).bytes(owner, slice, length); });
        }
        void grid(id<MTLBuffer> buffer, size_t offset) noexcept {
            observe([&](Pass& pass) {
                pass.grid = buffer;
                pass.gridOffset = offset;
            });
        }
        void transfer(const auto& slice, uint64_t length) noexcept {
            observe([&](Pass& pass) {
                auto& a = pass.uses.at(pass.uses.front().buffer ? 0 : 1);
                a.bytes(owner, slice, length);
                a.evidence = "texture transfer footprint (includes row gaps)";
            });
        }
        void layout(const shader::MetalProgram& program) noexcept {
            observe([&](Pass& pass) {
                if (!pass.raster) {
                    ++pass.walks;
                    pass.rayPath = program.rayPathName();
                }
                // Dynamic heaps and VA lists are not a list of resources touched by a shader.
                if (!program.heapTextures.empty()) {
                    pass.pipeline.tag("indexed_images", "dynamic");
                }
                if (program.heapBuffers) {
                    pass.pipeline.tag("indexed_buffers", "dynamic");
                }
                if (program.globalMemory) {
                    pass.pipeline.tag("global_memory", "dynamic");
                }
                if (program.heapBufferWrites || program.globalWrites) {
                    pass.pipeline.tag("indirect_buffer_writes", "possible");
                }
            });
        }
        void image(id<MTLTexture> tex, const shader::ImageBinding& ref, size_t index,
                   bool fragment) noexcept {
            observe([&](Pass& pass) {
                if (ref.metadataOnly) {
                    return;
                }
                if (!tex) {
                    ++pass.missingImages;
                    return;
                }
                auto& a = use(pass, "binding", "resolved shader texture");
                a.texture(owner, tex);
                a.tag("stage", pass.imageStage(fragment));
                if (pass.walks) {
                    a.number("walk", pass.walks);
                }
                a.number("sampled", ref.sampled);
                a.number("slot", index);
                a.number("origin_slot", ref.origin.slot);
                a.number("origin_offset", ref.origin.offset);
                a.number("heap", ref.origin.heap);
                a.number("writable", ref.writable);
                a.number("atomic", ref.atomic);
                a.number("comparison", ref.comparison);
            });
        }
        void shaderBuffer(const auto& slice, uint64_t length, const shader::MetalProgram& program,
                          unsigned index) noexcept {
            observe([&](Pass& pass) {
                if (length && slice.buffer) {
                    auto& a = use(pass, "binding", "resolved shader buffer");
                    a.bytes(owner, slice, length);
                    a.tag("stage", pass.raster ? rasterStage : "compute");
                    if (pass.walks) {
                        a.number("walk", pass.walks);
                    }
                    a.number("vertex", program.buffers[index].vertex);
                    a.number("attribute", program.buffers[index].attribute);
                    a.number("slot", index);
                    a.number("origin_slot", program.buffers[index].slot);
                    a.number("origin_offset", program.buffers[index].offset);
                    a.number("table", program.bufferTable);
                    if (index < 64) {
                        a.number("writable", (program.writableBuffers >> index) & 1u);
                    }
                }
            });
        }
    };

    // Input can arrive mid-frame. Select the next complete frame and publish
    // its number before the writer emits the capture header.
    void routeStarted(uint64_t frame) {
        if (onRoute_ && frame <= UINT64_MAX - count_) {
            std::scoped_lock guard(lock_);
            if (first_ == UINT64_MAX) {
                first_ = frame + 1;
                changed_->notify_all();
            }
        }
    }
    using Pending = std::unique_ptr<Batch>;
    Pending begin(uint64_t frame, id<MTLCommandQueue> queue, bool reserve = false) noexcept {
        // For reconstruction studies, record the composed frames alone.
        // Full resource histories can cost tens of MiB per frame.
        if ((sequenceOnly_ && !reserve) || !selected(frame) ||
            (reserve ? outputFailed_ : stopped_)) {
            return {};
        }
        try {
            // Preserve IDs for live resources across frames, without retaining every
            // expired guest control block for the duration of a long capture.
            if (guestFrame_ != frame) {
                std::erase_if(guest_, [](const auto& entry) { return entry.first.expired(); });
                guestFrame_ = frame;
            }
            return std::make_unique<Batch>(*this, frame, queue);
        } catch (...) {
            ++dropped_;
            stopped_ = true;
            return {};
        }
    }
    void submitted(Pending batch, id<MTLCommandBuffer> command, uint64_t sequence) noexcept {
        if (!batch || batch->passes.empty()) {
            return;
        }
        batch->command = sequence;
        auto receipt = batch->receipt;
        auto signal = changed_;
        try {
            // Match trackCompletion's join key even when telemetry is off.
            command.label = [NSString
                stringWithFormat:@"Martini frame=%llu command=%llu", batch->frame, sequence];
            MetalQueue::onRetire(command, ^(id<MTLCommandBuffer> work) {
                receipt->retire(work);
                signal->notify_one();
            });
        } catch (...) {
            stopped_ = true;
            dropped_ += batch->passes.size();
            return;
        }
        enqueue(std::move(batch));
    }
    void abandoned(Pending batch, const auto& lists, const char* reason) noexcept {
        if (!batch) {
            return;
        }
        // A bad tail, including deferred mesh replay, cancels even earlier
        // encodings. Keep individual refusals but never advertise a producer.
        size_t seen = 0;
        for (auto& slice : lists) {
            for (size_t i = slice.first; i < slice.end; ++i) {
                if (++seen > batch->attempted) {
                    batch->begin((*slice.list)[i], i, 0);
                }
            }
        }
        for (auto& pass : batch->passes) {
            if (!pass.outcome) {
                pass.outcome = "failed";
            }
        }
        auto& receipt = *batch->receipt;
        receipt.status = "abandoned";
        receipt.ready = true;
        if (!batch->passes.empty() && batch->passes.front().reason.empty()) {
            auto& first = batch->passes.front();
            try {
                first.reason.assign(reason, strnlen(reason, 512));
            } catch (...) {
                ++dropped_;
            }
        }
        enqueue(std::move(batch));
    }
    bool wantsFrame(uint64_t frame) const noexcept {
        return composites_ && selected(frame) && !outputFailed_ &&
               (!stopped_ || reservedPresents_ < count_);
    }
    void present(uint64_t frame, uint64_t number, id<MTLCommandBuffer> command, const auto& planes,
                 uint64_t sequence, const char* why = nullptr, bool skipped = false,
                 id<MTLTexture> composed = nil) noexcept {
        bool reserve = !why && composites_ && reservedPresents_ < count_;
        auto batch = begin(frame, command.commandQueue, reserve);
        if (!batch) {
            return;
        }
        if (reserve) {
            ++reservedPresents_;
            batch->reservedPresent = true;
        }
        batch->presentation = number;
        batch->start();
        batch->observe([&](Pass& pass) { batch->presentationPlanes(pass, planes, why, skipped); });
        if (why) {
            batch->receipt->status = "unsubmitted";
            batch->receipt->ready = true;
            enqueue(std::move(batch));
        } else {
            if (composites_ && batch->current) {
                Batch::Copies copies{command, nullptr};
                batch->snapshot(*batch->current, copies, composed, -1);
            }
            submitted(std::move(batch), command, sequence);
        }
    }

  private:
    std::mutex lock_;
    std::shared_ptr<std::condition_variable> changed_ = std::make_shared<std::condition_variable>();
    std::deque<Pending> pending_;
    bool closing_ = false;
    std::thread writer_;
    void enqueue(Pending batch) noexcept {
        auto n = batch->passes.size();
        if (!n) {
            return;
        }
        try {
            std::unique_lock guard(lock_);
            // A slow JSON writer can catch up on retired work. Never wait for GPU
            // retirement here: the caller hasn't committed this command yet.
            constexpr size_t backlog = 256;
            while (!closing_ && !outputFailed_ && !batch->reservedPresent &&
                   pending_.size() >= backlog && pending_.front()->receipt->ready.load()) {
                changed_->wait_for(guard, std::chrono::milliseconds(25));
            }
            if (closing_ || outputFailed_ ||
                (!batch->reservedPresent && pending_.size() >= backlog)) {
                stopped_ = true;
                dropped_ += n;
                return;
            }
            pending_.push_back(std::move(batch));
            changed_->notify_one();
        } catch (...) {
            stopped_ = true;
            dropped_ += n;
        }
    }
    Pending next() {
        std::unique_lock guard(lock_);
        changed_->wait(guard, [&] { return closing_ || !pending_.empty(); });
        if (pending_.empty()) {
            return {};
        }
        // No callback takes the queue lock. Recheck after a lost wakeup, and
        // on close drain any unconfirmed commands with unknown status.
        while (!closing_ && !pending_.front()->receipt->ready.load(std::memory_order_acquire)) {
            changed_->wait_for(guard, std::chrono::milliseconds(25));
        }
        auto batch = std::move(pending_.front());
        pending_.pop_front();
        changed_->notify_all();
        return batch;
    }
    struct Output {
        FILE* file;
        uint64_t serial = 0, imageCount = 0, imageIssues = 0;
        std::unordered_set<uint64_t> declared{};
        void write(NSDictionary* row) const {
            auto bytes = [NSJSONSerialization dataWithJSONObject:row options:0 error:nullptr];
            if (!bytes || std::fwrite(bytes.bytes, 1, bytes.length, file) != bytes.length ||
                std::fputc('\n', file) == EOF) {
                throw std::runtime_error("write graph.jsonl");
            }
        }
        void declareResource(const Access& a) const {
            auto resource = [NSMutableDictionary dictionary];
            resource[@"event"] = @"resource";
            resource[@"id"] = @(a.resource);
            resource[@"type"] = a.buffer ? @"buffer" : @"texture";
            resource[@"width"] = @(a.width);
            if (!a.buffer) {
                resource[@"height"] = @(a.height);
                resource[@"format"] = [NSString
                    stringWithFormat:@"%@:%llu", a.physical ? @"MTL" : @"guest", a.format];
            }
            if (a.physical) {
                resource[@"allocation"] = @(a.resource);
            } else {
                resource[@"identity"] = @"guest object only";
            }
            write(resource);
        }
        void access(const Access& a, bool completed, NSString* after) {
            if (!a.resource) {
                return;
            }
            if (declared.insert(a.resource).second) {
                declareResource(a);
            }
            auto row = [NSMutableDictionary dictionary];
            row[@"event"] = @"access";
            row[@"pass"] = @(serial);
            row[@"resource"] = @(a.resource);
            row[@"evidence"] = @(a.evidence);
            if (completed && a.physical) {
                row[@"access"] = @(a.mode);
            } else {
                row[@"access"] = @"binding";
                row[@"requested_access"] = @(a.mode);
            }
            if (after) {
                row[@"after"] = after;
            }
            a.append(row);
            write(row);
        }
        NSMutableDictionary* passRow(const Batch& batch, const Receipt& receipt, const Pass& pass,
                                     size_t index) const {
            auto row = [NSMutableDictionary dictionary];
            row[@"event"] = @"pass";
            row[@"pass"] = @(serial);
            row[@"layer"] = @"guest";
            row[@"frame"] = @(batch.frame);
            row[@"operation"] = @(index);
            row[@"type"] = @(pass.type);
            row[@"status"] = @(pass.outcome ?: receipt.status);
            row[@"command_status"] = @(receipt.status);
            row[@"ts_ns"] = @(pass.ts);
            if (batch.command) {
                row[@"command"] = @(batch.command);
            }
            if (batch.queue) {
                row[@"queue"] = @(batch.queue);
            }
            if (batch.presentation) {
                row[@"presentation"] = @(batch.presentation);
            }
            if (pass.label) {
                row[@"label"] = @(pass.label);
            }
            if (!pass.reason.empty()) {
                row[@"reason"] = [NSString stringWithUTF8String:pass.reason.c_str()]
                                     ?: @"invalid or truncated reason";
            }
            if (pass.missingImages) {
                row[@"unresolved_images"] = @(pass.missingImages);
            }
            if (pass.walks) {
                row[@"compute_walks"] = @(pass.walks);
            }
            if (pass.truncated) {
                row[@"truncated"] = @YES;
            }
            receipt.append(row);
            pass.append(row);
            return row;
        }
        struct PassImages {
            std::array<NSString*, 9> after{};
            std::array<NSData*, 9> payloads{};
            size_t count = 0;
            bool encode(const Snapshot& shot, const char*& note) {
                @autoreleasepool {
                    try {
                        payloads[count] = [shot.png() base64EncodedDataWithOptions:0];
                    } catch (...) {
                        note = "PNG allocation failed";
                        return false;
                    }
                }
                if (!payloads[count].length) {
                    note = "PNG encoding failed";
                    return false;
                }
                return true;
            }
            bool append(NSMutableDictionary* row, const Pass& pass, bool complete,
                        uint64_t firstID) {
                const char* note = pass.imageNote;
                if (pass.runDraws) {
                    row[@"image_scope"] = @"end of render run";
                    row[@"image_run_draws"] = @(pass.runDraws);
                }
                for (const auto& shot : pass.snapshots) {
                    if (!complete) {
                        note = "image requires successful command and pass";
                        break;
                    }
                    if (count == payloads.size()) {
                        note = "too many attachments";
                        break;
                    }
                    if (!encode(*shot, note)) {
                        continue;
                    }
                    ++count;
                    auto ref = [NSString stringWithFormat:@"image:%llu", firstID + uint64_t(count)];
                    if (shot->slot < 0) {
                        row[@"frame_image"] = ref;
                    } else {
                        after[shot->slot] = ref;
                        if (!row[@"preview"]) {
                            row[@"preview"] = ref;
                        }
                    }
                }
                if (note) {
                    row[@"image_note"] = @(note);
                    return true;
                }
                return false;
            }
        };
        void writeImages(const PassImages& images) {
            // Base64 has no quotes, escapes or line breaks. Stream the ASCII payload
            // directly after its owner rather than serializing a second giant string.
            for (size_t i = 0; i < images.count; ++i) {
                auto bytes = images.payloads[i];
                if (std::fprintf(file, "{\"event\":\"image\",\"pass\":%llu,\"id\":%llu,\"png\":\"",
                                 serial, ++imageCount) < 0 ||
                    std::fwrite(bytes.bytes, 1, bytes.length, file) != bytes.length ||
                    std::fputs("\"}\n", file) == EOF) {
                    throw std::runtime_error("write inline image");
                }
            }
        }
        void writePipeline(const Pass& pass) const {
            auto pipeline = [NSMutableDictionary dictionary];
            pipeline[@"event"] = @"pipeline";
            pipeline[@"pass"] = @(serial);
            pass.pipeline.append(pipeline);
            for (auto& [stage, hash] : pass.hashes) {
                NSString* key = @(stage);
                if (pipeline[key]) {
                    pipeline[key] = [pipeline[key] stringByAppendingFormat:@",%s", hash.c_str()];
                } else {
                    pipeline[key] = @(hash.c_str());
                }
            }
            write(pipeline);
        }
        void emit(const Batch& batch, const Receipt& receipt, const Pass& pass, size_t index) {
            ++serial;
            auto row = passRow(batch, receipt, pass, index);
            bool complete = !pass.outcome && std::string_view(receipt.status) == "completed";
            // The writer reads GPU-produced arguments only after real retirement.
            // A paired dispatch can have different grids and paths for each walk.
            if (complete && pass.walks <= 1) {
                if (pass.rayPath) {
                    row[@"ray_path"] = @(pass.rayPath);
                }
                if (pass.grid) {
                    auto bytes = static_cast<const uint8_t*>(pass.grid.contents);
                    uint32_t groups[3];
                    std::memcpy(groups, bytes + pass.gridOffset, sizeof(groups));
                    row[@"metal_groups_x"] = @(groups[0]);
                    row[@"metal_groups_y"] = @(groups[1]);
                    row[@"metal_groups_z"] = @(groups[2]);
                }
            }
            PassImages images;
            if (images.append(row, pass, complete, imageCount)) {
                ++imageIssues;
            }
            write(row);
            writeImages(images);
            if (pass.shaderWork) {
                writePipeline(pass);
            }
            for (const auto& a : pass.uses) {
                @autoreleasepool {
                    access(a, complete, a.target >= 0 ? images.after[a.target] : nil);
                }
            }
        }
        void flush() const {
            if (std::fflush(file)) {
                throw std::runtime_error("flush graph.jsonl");
            }
        }
    };
    void writeFile(FILE* file) {
        Output out{file};
        if (onRoute_) {
            std::unique_lock guard(lock_);
            changed_->wait(guard, [&] { return closing_ || first_ != UINT64_MAX; });
        }
        out.write(@{
            @"event" : @"capture",
            @"capture" : NSUUID.UUID.UUIDString,
            @"sequence_only" : @(sequenceOnly_),
            @"images" : images_ == Images::frames ? @"frames"
            : images_ == Images::passes           ? @"passes"
                                                  : @"off",
            @"pid" : @(getpid()),
            @"source" : @"Martini guest",
            @"first_frame" : @(first_.load()),
            @"frame_count" : @(count_),
            @"clock" : @"CLOCK_UPTIME_RAW",
            @"cpu_clock" : @"CLOCK_THREAD_CPUTIME_ID"
        });
        out.flush();
        while (auto batch = next()) {
            Receipt unconfirmed;
            auto& receipt = batch->receipt->ready.load(std::memory_order_acquire) ? *batch->receipt
                                                                                  : unconfirmed;
            for (size_t i = 0; i < batch->passes.size(); ++i) {
                @autoreleasepool {
                    out.emit(*batch, receipt, batch->passes[i], i);
                    batch->passes[i].snapshots.clear();
                }
            }
            out.flush();
        }
        out.write(@{
            @"event" : @"end",
            @"dropped" : @(dropped_.load()),
            @"passes" : @(out.serial),
            @"images_saved" : @(out.imageCount),
            @"image_issues" : @(out.imageIssues)
        });
        out.flush();
    }
    void run(const char* path) noexcept {
        @autoreleasepool {
            int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            FILE* file = fd >= 0 ? fdopen(fd, "w") : nullptr;
            if (!file) {
                if (fd >= 0) {
                    close(fd);
                }
                stopped_ = true;
                outputFailed_ = true;
                std::perror("Martini guest graph: exclusive create");
                return;
            }
            try {
                writeFile(file);
            } catch (...) {
                stopped_ = true;
                outputFailed_ = true;
                std::fputs("Martini guest graph: incomplete output\n", stderr);
            }
            if (std::fclose(file)) {
                std::perror("Martini guest graph: close");
            }
        }
    }
    static bool number(std::string_view text, uint64_t& value) {
        auto last = text.data() + text.size();
        auto [p, ec] = std::from_chars(text.data(), last, value);
        return ec == std::errc{} && p == last;
    }

  public:
    static std::unique_ptr<GuestRecording> open() noexcept {
        auto path = std::getenv("MARTINI_FRAME_GRAPH");
        if (!path || !*path) {
            return {};
        }
        auto selection = std::getenv("MARTINI_FRAME_GRAPH_FRAMES");
        std::string_view range(selection ?: "");
        auto comma = range.find(',');
        uint64_t first = 0, count = 1;
        bool route = range.substr(0, comma) == "route";
        if (*path != '/' || (!route && !number(range.substr(0, comma), first)) ||
            (comma != range.npos && !number(range.substr(comma + 1), count)) || !count ||
            count > 120 || first > UINT64_MAX - (count - 1)) {
            std::fputs("Martini guest graph: expected absolute file and FIRST[,COUNT] or "
                       "route[,COUNT] (1..120 frames)\n",
                       stderr);
            return {};
        }
        try {
            auto graph = std::make_unique<GuestRecording>();
            graph->onRoute_ = route;
            graph->first_ = route ? UINT64_MAX : first;
            graph->count_ = count;
            auto env = std::getenv("MARTINI_FRAME_GRAPH_IMAGES");
            std::string_view mode(env ?: "");
            graph->sequenceOnly_ = mode == "sequence";
            if (graph->sequenceOnly_ || mode == "frames" || mode == "passes") {
                graph->images_ = mode == "passes" ? Images::passes : Images::frames;
                graph->composites_ = std::make_shared<Pool>();
                if (graph->images_ == Images::passes) {
                    graph->attachments_ = std::make_shared<Pool>();
                }
            } else if (!mode.empty()) {
                std::fputs("Martini guest graph: images disabled, use sequence, frames or passes\n",
                           stderr);
            }
            graph->writer_ = std::thread(
                [self = graph.get(), dest = std::string(path)] { self->run(dest.c_str()); });
            return graph;
        } catch (...) {
            std::fputs("Martini guest graph: cannot start writer\n", stderr);
            return {};
        }
    }
    ~GuestRecording() {
        if (writer_.joinable()) {
            {
                std::scoped_lock guard(lock_);
                closing_ = true;
            }
            changed_->notify_one();
            writer_.join();
        }
    }
};
} // namespace martini::xbox
