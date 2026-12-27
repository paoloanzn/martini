#pragma once
#import "telemetry/frame_events.hpp"

#import <QuartzCore/CAMetalLayer.h>
#include <mutex>
#include <span>
namespace martini {
class PresentPlanes {
    std::mutex lock_;
    std::atomic_bool closed_ = false;
    id<MTLRenderPipelineState> base_ = nil, overlay_ = nil;
    id<MTLTexture> output_ = nil;
    std::unique_ptr<Allocation> bytes_;
    CAMetalLayer* layer_ = nil;
    struct Acquisition;
    std::shared_ptr<Acquisition> worker_;
    MTLPixelFormat format_ = MTLPixelFormatInvalid;
    bool build(id<MTLDevice> device, Events* events, Tick frame, MTLPixelFormat format);
    bool prepareOutput(id<MTLTexture> source, Events* events);

  public:
    bool closed() const {
        return closed_.load();
    }
    void close() {
        closed_ = true;
    }
    void attach(CAMetalLayer* layer) {
        layer_ = layer;
    }
    bool compose(id<MTLCommandBuffer> command, std::span<const id<MTLTexture>> planes,
                 id<CAMetalDrawable> __strong& drawable, Events* events, Tick frame);
    id<MTLTexture> offscreen() const {
        return output_;
    }
};
} // namespace martini
