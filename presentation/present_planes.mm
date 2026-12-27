#import "present_planes.hpp"

#include <chrono>
#include <cstdlib>
#include <deque>
#include <optional>
#include <string_view>
#include <thread>
namespace martini {
namespace {
constexpr auto compositor = R"metal(
#include <metal_stdlib>
using namespace metal;
struct Corner { float4 position [[position]]; float2 uv; };
vertex Corner fullPlane(uint id [[vertex_id]]) {
    float2 uv = float2((id << 1) & 2, id & 2);
    return { float4(uv * float2(2,-2) + float2(-1,1), 0, 1), uv };
}
fragment float4 planeColor(Corner in [[stage_in]], texture2d<float> plane [[texture(0)]]) {
    constexpr sampler filtering(coord::normalized, address::clamp_to_edge, filter::linear);
    return plane.sample(filtering,in.uv);
}
)metal";
bool enabled(const char* name) {
    auto* value = std::getenv(name);
    return value && std::string_view(value) == "1";
}
id<MTLTexture> displayValues(id<MTLTexture> plane) {
    MTLPixelFormat format = MTLPixelFormatInvalid;
    switch (plane.pixelFormat) {
    case MTLPixelFormatRGBA8Unorm_sRGB:
        format = MTLPixelFormatRGBA8Unorm;
        break;
    case MTLPixelFormatBGRA8Unorm_sRGB:
        format = MTLPixelFormatBGRA8Unorm;
        break;
    default:
        return plane;
    }
    auto view = [plane newTextureViewWithPixelFormat:format];
    return view ? view : plane;
}
id<MTLRenderPipelineState> makeState(id<MTLDevice> device, id<MTLLibrary> library, bool blend,
                                     MTLPixelFormat format) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"fullPlane"];
    desc.fragmentFunction = [library newFunctionWithName:@"planeColor"];
    auto target = desc.colorAttachments[0];
    target.pixelFormat = format;
    target.blendingEnabled = blend;
    target.sourceRGBBlendFactor =
        enabled("BAREMETAL_INTERFACE_PLANE") ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
    target.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    target.sourceAlphaBlendFactor = MTLBlendFactorOne;
    target.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    NSError* error = nil;
    auto pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) {
        std::fprintf(stderr, "presentation pipeline: %s\n", error.localizedDescription.UTF8String);
    }
    return pipeline;
}
} // namespace
struct PresentPlanes::Pacing {
    struct Probe {
        id<MTLCommandBuffer> command;
        id<MTLBuffer> data;
        uint64_t number;
    };
    std::deque<Probe> probes;
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now(), last = start;
    Clock::duration longest{};
    uint64_t second = 0, total = 0;
    unsigned presents = 0, green = 0, partly = 0;
    std::optional<uint64_t> black;
    void capture(id<MTLCommandBuffer> command, id<MTLTexture> target, uint64_t number) {
        if (!target || target.framebufferOnly) {
            return;
        }
        switch (target.pixelFormat) {
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatBGRA8Unorm_sRGB:
            break;
        default:
            return;
        }
        auto data = [command.device newBufferWithLength:36 options:MTLResourceStorageModeShared];
        if (!data) {
            return;
        }
        auto blit = [command blitCommandEncoder];
        if (!blit) {
            return;
        }
        for (unsigned i = 0; i < 9; ++i) {
            auto origin =
                MTLOriginMake(target.width * (1 + i % 3) / 4, target.height * (1 + i / 3) / 4, 0);
            [blit copyFromTexture:target
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:origin
                              sourceSize:MTLSizeMake(1, 1, 1)
                                toBuffer:data
                       destinationOffset:i * 4
                  destinationBytesPerRow:4
                destinationBytesPerImage:4];
        }
        [blit endEncoding];
        probes.push_back({command, data, number});
    }
    void classify(const Probe& probe) {
        auto pixels = static_cast<const uint8_t*>(probe.data.contents);
        unsigned tinted = 0, lit = 0;
        for (unsigned i = 0; i < 36; i += 4) {
            auto other = std::max(pixels[i], pixels[i + 2]);
            tinted += pixels[i + 1] >= other + 80;
            lit += unsigned(other | pixels[i + 1]) != 0;
        }
        green += tinted >= 5;
        partly += tinted > 0 && tinted < 5;
        if (!lit) {
            black = black.value_or(probe.number);
        } else if (black) {
            std::fprintf(stderr, "present: the pictures %llu to %llu were black\n",
                         (unsigned long long)*black, (unsigned long long)(probe.number - 1));
            black.reset();
        }
    }
    void tick() {
        auto current = Clock::now();
        longest = std::max(longest, current - last);
        last = current;
        ++presents;
        while (!probes.empty()) {
            auto status = probes.front().command.status;
            if (status == MTLCommandBufferStatusCompleted) {
                classify(probes.front());
            } else if (status != MTLCommandBufferStatusError) {
                break;
            }
            probes.pop_front();
        }
        auto elapsed =
            uint64_t(std::chrono::duration_cast<std::chrono::seconds>(current - start).count());
        if (elapsed == second) {
            return;
        }
        total += green;
        std::fprintf(stderr,
                     "present pacing t=%llu presents=%u longest_ms=%.1f green=%u partly_green=%u "
                     "green_total=%llu\n",
                     (unsigned long long)second, presents,
                     std::chrono::duration<double, std::milli>(longest).count(), green, partly,
                     (unsigned long long)total);
        presents = green = partly = 0;
        longest = {};
        second = elapsed;
    }
};
void PresentPlanes::presented(id<MTLCommandBuffer> command, id<MTLTexture> target) {
    auto number = ++frames_;
    static const bool count = std::getenv("BAREMETAL_COUNT_GREEN") != nullptr;
    if (count) {
        if (!pacing_) {
            pacing_ = std::make_shared<Pacing>();
        }
        pacing_->capture(command, target, number);
        pacing_->tick();
    }
}
struct PresentPlanes::Acquisition : std::enable_shared_from_this<Acquisition> {
    CAMetalLayer* surface;
    MTLPixelFormat format;
    CGColorSpaceRef colors;
    bool extended, hdr = false;
    std::mutex lock;
    bool pending = false, returned = false;
    id<CAMetalDrawable> result = nil;
    explicit Acquisition(CAMetalLayer* layer)
        : surface(layer), format(layer.pixelFormat), colors(CGColorSpaceRetain(layer.colorspace)),
          extended(layer.wantsExtendedDynamicRangeContent) {}
    ~Acquisition() {
        if (colors) {
            CGColorSpaceRelease(colors);
        }
    }
    bool configure(bool wanted) {
        if (hdr == wanted) {
            return true;
        }
        auto space = wanted ? CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ) : colors;
        if (wanted && !space) {
            return false;
        }
        surface.pixelFormat = wanted ? MTLPixelFormatBGR10A2Unorm : format;
        surface.colorspace = space;
        surface.wantsExtendedDynamicRangeContent = wanted || extended;
        if (wanted) {
            CGColorSpaceRelease(space);
        }
        hdr = wanted;
        return true;
    }
    void request(bool wanted) {
        pending = true;
        auto self = shared_from_this();
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                auto drawable = self->configure(wanted) ? [self->surface nextDrawable] : nil;
                std::scoped_lock guard(self->lock);
                self->result = drawable;
                self->returned = true;
            }
        });
    }
};
void PresentPlanes::attach(CAMetalLayer* layer) {
    worker_ = layer ? std::make_shared<Acquisition>(layer) : nullptr;
    shown_ = std::make_shared<std::atomic_bool>(false);
}
bool PresentPlanes::build(id<MTLDevice> device, Events* events, Tick frame, MTLPixelFormat format) {
    Interval shader(events, Stage::shader, frame);
    NSError* error = nil;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:compositor]
                                        options:nil
                                          error:&error];
    if (!library) {
        std::fprintf(stderr, "presentation shader: %s\n", error.localizedDescription.UTF8String);
        return false;
    }
    shader.end();
    Interval pipeline(events, Stage::pipeline, frame);
    base_ = makeState(device, library, false, format);
    overlay_ = makeState(device, library, true, format);
    format_ = format;
    return base_ && overlay_;
}
bool PresentPlanes::prepareOutput(id<MTLTexture> source, Events* events) {
    if (output_ && output_.width == source.width && output_.height == source.height) {
        return true;
    }
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                   width:source.width
                                                                  height:source.height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    output_ = [source.device newTextureWithDescriptor:desc];
    if (events && output_) {
        bytes_ = std::make_unique<Allocation>(*events, Owner::target, output_.allocatedSize);
    }
    return output_ != nil;
}
PresentPlanes::Result PresentPlanes::acquire(id<MTLTexture> source,
                                             id<CAMetalDrawable> __strong& drawable) {
    drawable = nil;
    if (!source || closed_) {
        return Result::failed;
    }
    if (!worker_) {
        return Result::available;
    }
    const bool hdr =
        enabled("BAREMETAL_REPORT_HDR") && source.pixelFormat == MTLPixelFormatRGB10A2Unorm;
    std::scoped_lock guard(worker_->lock);
    if (!worker_->pending) {
        if (hidden_) {
            presented(nil, nil);
            return Result::hidden;
        }
        worker_->request(hdr);
        return Result::waiting;
    }
    if (!worker_->returned) {
        return Result::waiting;
    }
    worker_->pending = worker_->returned = false;
    id<CAMetalDrawable> result = worker_->result;
    worker_->result = nil;
    if (hidden_) {
        presented(nil, nil);
        return Result::hidden;
    }
    if (!result) {
        return Result::failed;
    }
    if (worker_->hdr != hdr) {
        return Result::waiting;
    }
    drawable = result;
    return Result::available;
}
bool PresentPlanes::compose(id<MTLCommandBuffer> command, std::span<const id<MTLTexture>> planes,
                            id<CAMetalDrawable> __strong& drawable, Events* events, Tick frame) {
    if (planes.empty()) {
        return false;
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        auto state = acquire(planes.front(), drawable);
        if (state == Result::available) {
            return composeReady(command, planes, drawable, events, frame);
        }
        if (state != Result::waiting) {
            return state == Result::hidden;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}
bool PresentPlanes::composeReady(id<MTLCommandBuffer> command,
                                 std::span<const id<MTLTexture>> planes,
                                 id<CAMetalDrawable> drawable, Events* events, Tick frame) {
    std::scoped_lock lock(lock_);
    if (planes.empty() || !command) {
        return false;
    }
    if (!drawable && !prepareOutput(planes.front(), events)) {
        return false;
    }
    auto target = drawable ? drawable.texture : output_;
    if (!target) {
        return false;
    }
    if ((!base_ || !overlay_ || format_ != target.pixelFormat) &&
        !build(command.device, events, frame, target.pixelFormat)) {
        return false;
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto color = pass.colorAttachments[0];
    color.texture = target;
    color.loadAction = MTLLoadActionDontCare;
    color.storeAction = MTLStoreActionStore;
    auto encoder = [command renderCommandEncoderWithDescriptor:pass];
    if (!encoder) {
        return false;
    }
    bool first = true;
    for (auto plane : planes) {
        [encoder setRenderPipelineState:first ? base_ : overlay_];
        [encoder setFragmentTexture:displayValues(plane) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        first = false;
    }
    [encoder endEncoding];
    watch(drawable);
    output_ = target;
    presented(command, target);
    return true;
}
void PresentPlanes::watch(id<CAMetalDrawable> drawable) {
    if (drawable && !*shown_) {
        auto displayed = shown_;
        [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
            if (shown.presentedTime > 0) {
                displayed->store(true);
            }
        }];
    }
}
} // namespace martini
