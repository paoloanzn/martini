#import "presentation/metal_window.h"
#import "telemetry/frame_events.hpp"

#include <cstring>
#include <stdexcept>

namespace martini {
namespace {
constexpr NSUInteger width = 640, height = 360, stride = width * 4;
constexpr auto format = MTLPixelFormatBGRA8Unorm;
constexpr auto shaderSource = R"metal(
#include <metal_stdlib>
using namespace metal;
vertex float4 triangle(uint i [[vertex_id]]) {
    constexpr float2 corners[]={{-1,-1},{3,-1},{-1,3}};
    return float4(corners[i],0,1);
}
fragment float4 pattern(float4 pos [[position]],constant uint& frame [[buffer(0)]]) {
    uint2 xy=uint2(pos.xy);
    uint3 rgb=uint3(xy.x+frame,xy.y+3*frame,(xy.x^xy.y)+7*frame)&255u;
    return float4(float3(rgb)/255.0f,1.0f);
}
)metal";
void require(bool ok, const char* why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}
struct Capture {
    bool active = false;
    void start(id<MTLCommandQueue> queue, const std::string& path) {
        if (path.empty()) {
            return;
        }
        MTLCaptureDescriptor* descriptor = [MTLCaptureDescriptor new];
        descriptor.captureObject = queue;
        descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
        descriptor.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        NSError* error = nil;
        active = [MTLCaptureManager.sharedCaptureManager startCaptureWithDescriptor:descriptor
                                                                              error:&error];
        if (!active) {
            throw std::runtime_error(error.localizedDescription.UTF8String
                                         ?: "capture unavailable");
        }
    }
    void stop() {
        if (active) {
            [MTLCaptureManager.sharedCaptureManager stopCapture];
            active = false;
        }
    }
    ~Capture() {
        stop();
    }
};
id<MTLRenderPipelineState> makePipeline(Events* events, id<MTLDevice> device) {
    NSError* error = nil;
    Interval shader(events, Stage::shader);
    id<MTLLibrary> library =
        [device newLibraryWithSource:[NSString stringWithUTF8String:shaderSource]
                             options:nil
                               error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String ?: "MSL compilation failed");
    }
    auto* config = [MTLRenderPipelineDescriptor new];
    config.vertexFunction = [library newFunctionWithName:@"triangle"];
    config.fragmentFunction = [library newFunctionWithName:@"pattern"];
    config.colorAttachments[0].pixelFormat = format;
    shader.end();
    Interval pipeline(events, Stage::pipeline);
    auto state = [device newRenderPipelineStateWithDescriptor:config error:&error];
    if (!state) {
        throw std::runtime_error(error.localizedDescription.UTF8String
                                     ?: "pipeline creation failed");
    }
    return state;
}
void encode(id<MTLCommandBuffer> commands, id<MTLRenderPipelineState> pipeline,
            id<MTLTexture> texture, id<MTLBuffer> data, StageSamples* samples) {
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto* color = pass.colorAttachments[0];
    color.texture = texture;
    color.loadAction = MTLLoadActionDontCare;
    color.storeAction = MTLStoreActionStore;
    auto encoder =
        [commands renderCommandEncoderWithDescriptor:samples ? samples->render(pass) : pass];
    require(encoder != nil, "no render encoder");
    [encoder setRenderPipelineState:pipeline];
    [encoder setFragmentBuffer:data offset:0 atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];
}
void copyPixels(id<MTLCommandBuffer> commands, id<MTLTexture> texture, id<MTLBuffer> buffer) {
    auto blit = [commands blitCommandEncoder];
    require(blit != nil, "no blit encoder");
    [blit copyFromTexture:texture
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(width, height, 1)
                        toBuffer:buffer
               destinationOffset:0
          destinationBytesPerRow:stride
        destinationBytesPerImage:stride * height];
    [blit endEncoding];
}
Tick verifyPixels(id<MTLBuffer> buffer, uint32_t frame) {
    const auto* pixels = static_cast<const uint8_t*>(buffer.contents);
    Tick digest = 0;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const auto* pixel = pixels + y * stride + x * 4;
            const uint8_t expected[] = {static_cast<uint8_t>((x ^ y) + 7 * frame),
                                        static_cast<uint8_t>(y + 3 * frame),
                                        static_cast<uint8_t>(x + frame), 255};
            require(std::memcmp(pixel, expected, 4) == 0, "Metal readback mismatch");
            digest = digest * 131 + pixel[0] + 257 * pixel[1] + 65537 * pixel[2];
        }
    }
    return digest;
}
struct Flight {
    dispatch_semaphore_t available = dispatch_semaphore_create(3);
    dispatch_group_t submitted = dispatch_group_create();
    dispatch_group_t callbacks = dispatch_group_create();
    std::atomic_uint completed = 0;
    void drain() {
        dispatch_group_wait(submitted, DISPATCH_TIME_FOREVER);
    }
    ~Flight() {
        drain();
    }
    void retire(id<MTLCommandBuffer> commands, std::shared_ptr<Allocation> upload) {
        dispatch_group_enter(submitted);
        if (upload) {
            upload->defer();
        }
        __block auto pending = std::move(upload);
        [commands addCompletedHandler:^(id<MTLCommandBuffer> work) {
            if (work.status == MTLCommandBufferStatusCompleted) {
                completed.fetch_add(1, std::memory_order_relaxed);
            }
            // Lifetime ends on completion; no separate token for the shared CPU mapping.
            pending.reset();
            dispatch_semaphore_signal(available);
            dispatch_group_leave(submitted);
        }];
    }
};
struct Renderer {
    const RenderOptions& options;
    id<MTLDevice> device;
    std::shared_ptr<Events> events;
    id<MTLCommandQueue> queue = nil;
    id<MTLRenderPipelineState> pipeline = nil;
    NSWindow* window = nil;
    id<MTLTexture> texture = nil;
    id<MTLBuffer> readback = nil;
    std::unique_ptr<Allocation> targetBytes, readbackBytes;
    Flight flight;
    Capture capture;
    Renderer(const RenderOptions& config, id<MTLDevice> gpu, std::shared_ptr<Events> report)
        : options(config), device(gpu), events(std::move(report)) {}
    void load() {
        Interval loading(events.get(), Stage::loading);
        queue = [device newCommandQueue];
        require(queue != nil, "no command queue");
        queue.label = @"Martini renderer";
        capture.start(queue, options.capture);
        pipeline = makePipeline(events.get(), device);
        if (options.windowed) {
            window = create_metal_window(device, CGSizeMake(width, height));
            return;
        }
        auto* config = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                          width:width
                                                                         height:height
                                                                      mipmapped:NO];
        config.storageMode = MTLStorageModePrivate;
        config.usage = MTLTextureUsageRenderTarget;
        texture = [device newTextureWithDescriptor:config];
        require(texture != nil, "no render target");
        if (events) {
            targetBytes =
                std::make_unique<Allocation>(*events, Owner::target, texture.allocatedSize);
        }
        if (options.verify) {
            readback = [device newBufferWithLength:stride * height
                                           options:MTLResourceStorageModeShared];
            require(readback != nil, "no readback buffer");
            if (events) {
                readbackBytes =
                    std::make_unique<Allocation>(*events, Owner::readback, readback.allocatedSize);
            }
        }
    }
    bool submit(unsigned frame) {
        if (window && !pump_window(window)) {
            return false;
        }
        Interval waiting(events.get(), Stage::wait, frame);
        dispatch_semaphore_wait(flight.available, DISPATCH_TIME_FOREVER);
        auto* layer = (CAMetalLayer*)window.contentView.layer.sublayers.firstObject;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        waiting.end();
        require(!window || drawable != nil, "no drawable");
        auto commands = [queue commandBuffer];
        require(commands != nil, "no command buffer");
        Interval upload(events.get(), Stage::upload, frame);
        auto data = [device newBufferWithBytes:&frame
                                        length:sizeof(frame)
                                       options:MTLResourceStorageModeShared];
        require(data != nil, "no upload buffer");
        std::shared_ptr<Allocation> allocation;
        if (events) {
            allocation = std::make_shared<Allocation>(*events, Owner::upload, data.allocatedSize);
            events->upload(sizeof(frame));
        }
        upload.end();
        Interval encoding(events.get(), Stage::encoding, frame);
        auto stages = StageSamples::make(events.get(), device);
        encoding.link(1);
        encode(commands, pipeline, drawable ? drawable.texture : texture, data, stages.get());
        if (readback && frame == options.frames) {
            copyPixels(commands, texture, readback);
        }
        encoding.end();
        if (events) {
            trackCompletion(events, commands, drawable, frame, flight.callbacks, 1, true, stages);
        }
        if (drawable) {
            Interval present(events.get(), Stage::presentation, frame);
            [commands presentDrawable:drawable];
        }
        flight.retire(commands, std::move(allocation));
        Interval submission(events.get(), Stage::submission, frame);
        if (events) {
            events->push({Event::submitted, frame, now(), 0, 0, events->takeUploads(),
                          Stage::submission, true, 1, 1, width, height});
        }
        [commands commit];
        return true;
    }
    RenderResult run() {
        Interval first(events.get(), Stage::firstFrame, 1);
        RenderResult result;
        while (result.frames < options.frames) {
            @autoreleasepool {
                if (!submit(result.frames + 1)) {
                    break;
                }
                ++result.frames;
                if (result.frames == 1) {
                    first.end();
                    capture.stop();
                }
            }
        }
        flight.drain();
        if (events) {
            require(dispatch_group_wait(flight.callbacks,
                                        dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0,
                    "missing presentation or GPU callback");
        }
        [window close];
        result.completed = flight.completed.load();
        require(result.completed == result.frames, "GPU command failed");
        if (readback) {
            result.digest = verifyPixels(readback, result.frames);
        }
        return result;
    }
};
} // namespace
RenderResult render(const RenderOptions& options) {
    const bool profiling = options.mode != Mode::off;
    const auto start = profiling ? now() : 0;
    require(options.frames != 0, "expected a positive frame count");
    require(!options.windowed || !options.verify, "readback requires offscreen rendering");
    require(options.capture.empty() || options.mode == Mode::deep,
            "GPU capture requires deep mode");
    auto device = MTLCreateSystemDefaultDevice();
    require(device != nil, "no Metal device");
    std::shared_ptr<Events> events;
    if (profiling) {
        events = std::make_shared<Events>(options.mode, options.report, describe(device));
    }
    Interval startup(events.get(), Stage::startup, 0, start);
    RenderResult result;
    {
        Renderer renderer(options, device, events);
        renderer.load();
        startup.end();
        result = renderer.run();
    }
    require(!events || events->finish(), "dropped telemetry or log write failure");
    return result;
}
} // namespace martini
