#import "present_planes.hpp"

#import <MetalFX/MetalFX.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <functional>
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
                                     MTLPixelFormat format, bool premultiplied = false) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"fullPlane"];
    desc.fragmentFunction = [library newFunctionWithName:@"planeColor"];
    auto target = desc.colorAttachments[0];
    target.pixelFormat = format;
    target.blendingEnabled = blend;
    target.sourceRGBBlendFactor = premultiplied ? MTLBlendFactorOne : MTLBlendFactorSourceAlpha;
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
namespace {
using Texture = id<MTLTexture>;
bool sameExtent(Texture a, Texture b) {
    return a && b && a.width == b.width && a.height == b.height;
}
bool acceptedColor(Texture t) {
    if (t.textureType != MTLTextureType2D || t.sampleCount != 1) {
        return false;
    }
    switch (t.pixelFormat) {
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatRGBA16Float:
        return true;
    default:
        return false;
    }
}
Texture makePicture(id<MTLDevice> device, NSUInteger width, NSUInteger height,
                    MTLPixelFormat format, MTLTextureUsage usage) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = usage | MTLTextureUsageShaderRead;
    return [device newTextureWithDescriptor:desc];
}
struct API_AVAILABLE(macos(26.0)) Midpoint {
    id<MTLFXFrameInterpolator> engine = nil;
    Texture depth = nil, motion = nil, output = nil, images[2]{};
    unsigned next = 0, encodes = 0;
    double before = 0;
    bool setup(Texture color, Texture z, Texture velocity) {
        auto device = color.device;
        if (![MTLFXFrameInterpolatorDescriptor supportsDevice:device]) {
            return false;
        }
        auto d = [MTLFXFrameInterpolatorDescriptor new];
        d.outputWidth = color.width;
        d.outputHeight = color.height;
        d.inputWidth = z ? z.width : (color.width * 2 + 2) / 3;
        d.inputHeight = z ? z.height : (color.height * 2 + 2) / 3;
        d.colorTextureFormat = color.pixelFormat;
        d.outputTextureFormat = color.pixelFormat;
        d.depthTextureFormat = z ? z.pixelFormat : MTLPixelFormatDepth32Float;
        d.motionTextureFormat = velocity ? velocity.pixelFormat : MTLPixelFormatRG16Float;
        engine = [d newFrameInterpolatorWithDevice:device];
        if (!engine) {
            return false;
        }
        for (auto& image : images) {
            image = makePicture(device, color.width, color.height, color.pixelFormat,
                                engine.colorTextureUsage);
        }
        output = makePicture(device, color.width, color.height, color.pixelFormat,
                             engine.outputTextureUsage);
        if (!z) {
            depth = makePicture(device, d.inputWidth, d.inputHeight, d.depthTextureFormat,
                                engine.depthTextureUsage | MTLTextureUsageRenderTarget);
            motion = makePicture(device, d.inputWidth, d.inputHeight, d.motionTextureFormat,
                                 engine.motionTextureUsage | MTLTextureUsageRenderTarget);
        }
        return output && images[0] && images[1] && (z || (depth && motion));
    }
    bool matches(Texture color, Texture z) const {
        return sameExtent(output, color) && output.pixelFormat == color.pixelFormat &&
               (z ? (z.pixelFormat == engine.depthTextureFormat && z.width == engine.inputWidth &&
                     z.height == engine.inputHeight)
                  : depth != nil);
    }
    bool clear(id<MTLCommandBuffer> cb) const {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        pass.depthAttachment.clearDepth = 0.5;
        auto c = pass.colorAttachments[0];
        c.texture = motion;
        c.loadAction = MTLLoadActionClear;
        c.storeAction = MTLStoreActionStore;
        c.clearColor = MTLClearColorMake(0, 0, 0, 0);
        auto encoder = [cb renderCommandEncoderWithDescriptor:pass];
        [encoder endEncoding];
        return encoder != nil;
    }
    Texture generate(id<MTLCommandBuffer> cb, Texture color, Texture z, Texture velocity) {
        if (!before && depth && !clear(cb)) {
            return nil;
        }
        auto copy = [cb blitCommandEncoder];
        if (!copy) {
            return nil;
        }
        unsigned current = next;
        next ^= 1;
        [copy copyFromTexture:color
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(color.width, color.height, 1)
                    toTexture:images[current]
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [copy endEncoding];
        double now = CACurrentMediaTime();
        double elapsed = now - std::exchange(before, now);
        if (elapsed >= 0.250 || elapsed <= 0) {
            encodes = 0;
            return nil;
        }
        engine.colorTexture = images[current];
        engine.prevColorTexture = images[next];
        engine.motionTexture = velocity ? velocity : motion;
        engine.depthTexture = z ? z : depth;
        engine.outputTexture = output;
        engine.motionVectorScaleX = engine.motionVectorScaleY = 1;
        engine.jitterOffsetX = engine.jitterOffsetY = 0;
        engine.depthReversed = YES;
        engine.deltaTime = float(elapsed);
        engine.nearPlane = 0.1f;
        engine.farPlane = 1000;
        engine.fieldOfView = 60;
        engine.aspectRatio = float(color.width) / float(color.height);
        engine.shouldResetHistory = encodes == 0;
        [engine encodeToCommandBuffer:cb];
        engine.motionTexture = engine.depthTexture = engine.outputTexture = engine.colorTexture =
            engine.prevColorTexture = nil;
        return ++encodes > 2 ? output : nil;
    }
};
} // namespace
namespace {
struct Layers {
    id<MTLRenderPipelineState> base, over, premultiplied;
    static void paint(id<MTLRenderCommandEncoder> encoder, Texture src,
                      id<MTLRenderPipelineState> state) {
        [encoder setRenderPipelineState:state];
        [encoder setFragmentTexture:displayValues(src) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    bool draw(id<MTLCommandBuffer> cb, Texture target, Texture source,
              std::span<const Texture> overlays = {},
              std::optional<std::pair<Texture, bool>> interface = {}) const {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto color = pass.colorAttachments[0];
        color.texture = target;
        color.loadAction = MTLLoadActionDontCare;
        color.storeAction = MTLStoreActionStore;
        auto encoder = [cb renderCommandEncoderWithDescriptor:pass];
        if (!encoder) {
            return false;
        }
        paint(encoder, source, base);
        if (interface) {
            paint(encoder, interface->first, interface->second ? premultiplied : over);
        }
        auto state = enabled("BAREMETAL_INTERFACE_PLANE") ? premultiplied : over;
        for (auto layer : overlays) {
            paint(encoder, layer, state);
        }
        [encoder endEncoding];
        return true;
    }
};
struct Pictures {
    Texture real = nil, generated = nil;
    bool withGenerated = false;
    bool prepare(id<MTLDevice> device, NSUInteger w, NSUInteger h, MTLPixelFormat format) {
        withGenerated = false;
        if (!real || real.width != w || real.height != h || real.pixelFormat != format) {
            real = makePicture(device, w, h, format, MTLTextureUsageRenderTarget);
            generated = makePicture(device, w, h, format, MTLTextureUsageRenderTarget);
        }
        return real && generated;
    }
};
} // namespace
struct PresentPlanes::Interpolation {
    enum Mode { off, check, on, scene } mode = off;
    std::shared_ptr<void> history;
    std::array<std::shared_ptr<Pictures>, 3> spares{};
    id<MTLCommandQueue> copies = nil;
    std::shared_ptr<Pictures> take(id<MTLDevice> device, CGSize size, MTLPixelFormat format) {
        if (!copies) {
            copies = [device newCommandQueue];
        }
        if (!copies || size.width < 1 || size.height < 1) {
            return {};
        }
        for (auto& spare : spares) {
            if (!spare) {
                spare = std::make_shared<Pictures>();
            }
            if (spare.use_count() == 1 &&
                spare->prepare(device, NSUInteger(size.width), NSUInteger(size.height), format)) {
                return spare;
            }
        }
        return {};
    }
    bool busy() const {
        return std::ranges::all_of(spares, [](const auto& pair) { return pair.use_count() > 1; });
    }
    std::atomic_uint64_t shown = 0, ready = 0, submitted = 0;
    static bool valid(const Inputs& data, Texture first) {
        if (data.drawnOn != first || !sameExtent(data.scene, first) || !acceptedColor(data.scene)) {
            return false;
        }
        if (data.interface && !sameExtent(data.interface->first, first)) {
            return false;
        }
        auto z = data.depth;
        auto motion = data.motion;
        if (!sameExtent(z, motion) || motion.pixelFormat != MTLPixelFormatRG16Float) {
            return false;
        }
        if (z.textureType != MTLTextureType2D || motion.textureType != MTLTextureType2D) {
            return false;
        }
        auto f = z.pixelFormat;
        return f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth32Float_Stencil8 ||
               f == MTLPixelFormatR32Float;
    }
    bool showing() const {
        return mode == on || mode == scene;
    }
    Texture real(id<MTLCommandBuffer> cb, Texture first, const std::optional<Inputs>& data) {
        if (mode == off) {
            return nil;
        }
        bool separate = mode == scene;
        if (separate && (!data || !valid(*data, first))) {
            history.reset();
            return nil;
        }
        Texture color = displayValues(separate ? data->scene : first);
        Texture z = separate ? data->depth : nil;
        Texture motion = separate ? data->motion : nil;
        if (!acceptedColor(color)) {
            return nil;
        }
        return encode(cb, color, z, motion);
    }
    Texture encode(id<MTLCommandBuffer> cb, Texture color, Texture z, Texture motion) {
        if (@available(macOS 26.0, *)) {
            auto fx = std::static_pointer_cast<Midpoint>(history);
            if (!fx || !fx->matches(color, z)) {
                fx = std::make_shared<Midpoint>();
                if (!fx->setup(color, z, motion)) {
                    return nil;
                }
                history = fx;
            }
            Texture generated = fx->generate(cb, color, z, motion);
            return showing() ? generated : nil;
        }
        return nil;
    }
    Interpolation() {
        const char* text = std::getenv("BAREMETAL_PRESENT_INTERPOLATION");
        std::string_view value = text ? text : "";
        if (value == "scene") {
            mode = scene;
        } else if (value == "on" || value == "1") {
            mode = on;
        } else if (value == "check") {
            mode = check;
        }
    }
};
PresentPlanes::PresentPlanes() : interpolation_(std::make_shared<Interpolation>()) {}
uint64_t PresentPlanes::generatedShown() const {
    return interpolation_->shown.load();
}
uint64_t PresentPlanes::generatedReady() const {
    return interpolation_->ready.load();
}
uint64_t PresentPlanes::generatedSubmitted() const {
    return interpolation_->submitted.load();
}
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
    dispatch_queue_t requests = dispatch_queue_create("martini.drawables", DISPATCH_QUEUE_SERIAL);
    using Frames = std::shared_ptr<Pictures>;
    using State = std::shared_ptr<Interpolation>;
    using Flag = std::shared_ptr<std::atomic_bool>;
    void show(Frames pair, State state, Flag displayed, Layers layers, bool interpolated) {
        auto drawable = [surface nextDrawable];
        if (!drawable) {
            return;
        }
        auto command = [state->copies commandBuffer];
        if (!command ||
            !layers.draw(command, drawable.texture, interpolated ? pair->generated : pair->real)) {
            return;
        }
        [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
            if (shown.presentedTime > 0) {
                displayed->store(true);
                if (interpolated) {
                    ++state->shown;
                }
            }
        }];
        [command addCompletedHandler:^(id<MTLCommandBuffer>) { (void)pair; }];
        [command presentDrawable:drawable];
        [command commit];
        if (interpolated) {
            ++state->submitted;
        }
    }
    double previous = 0, lastReal = 0;
    std::deque<double> gaps;
    std::function<void()> pendingReal;
    uint64_t generation = 0;
    double halfGap(double done) {
        double last = std::exchange(previous, done);
        if (!last || done - last > 0.250) {
            gaps.clear();
            return 0;
        }
        if (gaps.size() == 4) {
            gaps.pop_front();
        }
        gaps.push_back(std::max(0.0, done - last));
        if (gaps.size() < 2) {
            return 0;
        }
        auto sorted = gaps;
        std::ranges::sort(sorted);
        return (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) * 0.25;
    }
    void flushReal() {
        if (auto showReal = std::exchange(pendingReal, {})) {
            lastReal = CACurrentMediaTime();
            showReal();
        }
    }
    void space(Frames pair, State state, Flag displayed, Layers layers, bool wanted, double done) {
        flushReal();
        if (!configure(wanted)) {
            return;
        }
        double now = CACurrentMediaTime(), half = halfGap(done);
        bool stands =
            pair->withGenerated && half > 0 && now - done <= half / 2 && now - lastReal >= half / 2;
        if (stands) {
            show(pair, state, displayed, layers, true);
        }
        pendingReal = [this, pair, state, displayed, layers] {
            show(pair, state, displayed, layers, false);
        };
        auto ticket = ++generation;
        auto self = shared_from_this();
        auto delay = std::max(0.0, (stands ? now : done) + half - CACurrentMediaTime());
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, int64_t(delay * 1e9)), requests, ^{
            @autoreleasepool {
                if (ticket == self->generation) {
                    self->flushReal();
                }
            }
        });
    }
    void after(id<MTLCommandBuffer> command, Frames pair, State state, Flag displayed,
               Layers layers, bool wanted) {
        auto self = shared_from_this();
        [command addCompletedHandler:^(id<MTLCommandBuffer> work) {
            if (work.status != MTLCommandBufferStatusCompleted) {
                return;
            }
            double done = work.GPUEndTime > 0 ? work.GPUEndTime : CACurrentMediaTime();
            dispatch_async(self->requests, ^{
                @autoreleasepool {
                    self->space(pair, state, displayed, layers, wanted, done);
                }
            });
        }];
    }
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
        dispatch_async(requests, ^{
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
bool PresentPlanes::prepare(id<MTLDevice> device, Events* events) {
    // The title can switch between SDR and HDR planes during playback.
    auto format = worker_ ? worker_->format : MTLPixelFormatBGRA8Unorm;
    if (!composite(device, events, 0, format) ||
        (worker_ && enabled("BAREMETAL_REPORT_HDR") &&
         !composite(device, events, 0, MTLPixelFormatBGR10A2Unorm))) {
        return false;
    }
    prepared_ = true;
    return true;
}
const PresentPlanes::Composite* PresentPlanes::composite(id<MTLDevice> device, Events* events,
                                                         Tick frame, MTLPixelFormat format) {
    auto& result = format == MTLPixelFormatBGR10A2Unorm ? hdr_ : standard_;
    if (result.format == format) {
        return &result;
    }
    if (prepared_) {
        std::fprintf(stderr, "unprepared presentation format %lu\n", (unsigned long)format);
        return nullptr;
    }
    Interval shader(events, Stage::shader, frame);
    NSError* error = nil;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:compositor]
                                        options:nil
                                          error:&error];
    if (!library) {
        std::fprintf(stderr, "presentation shader: %s\n", error.localizedDescription.UTF8String);
        return nullptr;
    }
    shader.end();
    Interval pipeline(events, Stage::pipeline, frame);
    Composite states{format, makeState(device, library, false, format),
                     makeState(device, library, true, format),
                     makeState(device, library, true, format, true)};
    if (!states.base || !states.overlay || !states.premultiplied) {
        return nullptr;
    }
    result = states;
    return &result;
}
bool PresentPlanes::prepareOutput(id<MTLTexture> source, Events* events) {
    // A previous window drawable belongs to Core Animation after presentation.
    // Never use it as the private readback target when the window is hidden.
    if (privateOutput_ && privateOutput_.width == source.width &&
        privateOutput_.height == source.height) {
        return true;
    }
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                   width:source.width
                                                                  height:source.height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    privateOutput_ = [source.device newTextureWithDescriptor:desc];
    if (events && privateOutput_) {
        bytes_ = std::make_unique<Allocation>(*events, Owner::target, privateOutput_.allocatedSize);
    }
    return privateOutput_ != nil;
}
PresentPlanes::Result PresentPlanes::startRequest(bool hdr, bool inspectHidden) {
    if (hidden_) {
        if (!inspectHidden) {
            presented(nil, nil);
        }
        return Result::hidden;
    }
    if (interpolation_->showing()) {
        return interpolation_->busy() ? Result::waiting : Result::available;
    }
    worker_->request(hdr);
    return Result::waiting;
}
PresentPlanes::Result PresentPlanes::acquire(id<MTLTexture> source,
                                             id<CAMetalDrawable> __strong& drawable,
                                             bool inspectHidden) {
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
        return startRequest(hdr, inspectHidden);
    }
    if (!worker_->returned) {
        return Result::waiting;
    }
    worker_->pending = worker_->returned = false;
    id<CAMetalDrawable> result = worker_->result;
    worker_->result = nil;
    if (hidden_) {
        if (!inspectHidden) {
            presented(nil, nil);
        }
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
bool PresentPlanes::presentPair(id<MTLCommandBuffer> command, std::span<const Texture> planes,
                                Events* events, Tick frame) {
    const bool hdr =
        enabled("BAREMETAL_REPORT_HDR") && planes.front().pixelFormat == MTLPixelFormatRGB10A2Unorm;
    auto format = hdr ? MTLPixelFormatBGR10A2Unorm : worker_->format;
    auto* pipeline = composite(command.device, events, frame, format);
    if (!pipeline) {
        return false;
    }
    auto pair = interpolation_->take(command.device, worker_->surface.drawableSize, format);
    if (!pair) {
        return false;
    }
    auto inputs = std::exchange(inputs_, std::nullopt);
    auto generated = interpolation_->real(command, planes.front(), inputs);
    Layers states{pipeline->base, pipeline->overlay, pipeline->premultiplied};
    if (!states.draw(command, pair->real, displayValues(planes.front()), planes.subspan(1))) {
        return false;
    }
    if (generated) {
        auto interface =
            inputs && Interpolation::valid(*inputs, planes.front()) ? inputs->interface : std::nullopt;
        if (!states.draw(command, pair->generated, generated, planes.subspan(1), interface)) {
            return false;
        }
        pair->withGenerated = true;
        ++interpolation_->ready;
    }
    worker_->after(command, pair, interpolation_, shown_, states, hdr);
    output_ = pair->real;
    presented(command, output_);
    return true;
}
bool PresentPlanes::composeReady(id<MTLCommandBuffer> command,
                                 std::span<const id<MTLTexture>> planes,
                                 id<CAMetalDrawable> drawable, Events* events, Tick frame,
                                 bool offscreenOnly) {
    std::scoped_lock lock(lock_);
    if (planes.empty() || !command) {
        return false;
    }
    if (!offscreenOnly && worker_ && interpolation_->showing()) {
        return presentPair(command, planes, events, frame);
    }
    if (!drawable && !prepareOutput(planes.front(), events)) {
        return false;
    }
    auto target = drawable ? drawable.texture : privateOutput_;
    if (!target) {
        return false;
    }
    auto* pipeline = composite(command.device, events, frame, target.pixelFormat);
    if (!pipeline) {
        return false;
    }
    Layers states{pipeline->base, pipeline->overlay, pipeline->premultiplied};
    if (interpolation_->mode == Interpolation::check) {
        interpolation_->real(command, planes.front(), {});
    }
    if (!states.draw(command, target, planes.front(), planes.subspan(1))) {
        return false;
    }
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
