#pragma once
#import "telemetry/frame_events.hpp"

#import <QuartzCore/CAMetalLayer.h>
#include <mutex>
#include <span>
namespace martini {
class PresentPlanes {
    mutable std::mutex lock_;
    std::atomic_bool hidden_ = false;
    std::shared_ptr<std::atomic_bool> shown_ = std::make_shared<std::atomic_bool>(false);
    std::atomic_uint64_t frames_ = 0;
    std::atomic_bool closed_ = false;
    id<MTLRenderPipelineState> base_ = nil, overlay_ = nil;
    id<MTLTexture> output_ = nil;
    std::unique_ptr<Allocation> bytes_;
    struct Pacing;
    std::shared_ptr<Pacing> pacing_;
    void presented(id<MTLCommandBuffer> command, id<MTLTexture> target);
    struct Acquisition;
    std::shared_ptr<Acquisition> worker_;
    MTLPixelFormat format_ = MTLPixelFormatInvalid;
    bool build(id<MTLDevice> device, Events* events, Tick frame, MTLPixelFormat format);
    void watch(id<CAMetalDrawable> drawable);
    bool prepareOutput(id<MTLTexture> source, Events* events);

  public:
    bool closed() const {
        return closed_.load();
    }
    void close() {
        closed_ = true;
    }
    void attach(CAMetalLayer* layer);
    void hide(bool hidden) {
        hidden_ = hidden;
    }
    bool firstWindowDrawablePresented() const {
        return *shown_;
    }
    uint64_t frames() const {
        return frames_.load();
    }
    enum class Result { waiting, available, hidden, failed };
    Result acquire(id<MTLTexture> source, id<CAMetalDrawable> __strong& drawable);
    bool composeReady(id<MTLCommandBuffer> command, std::span<const id<MTLTexture>> planes,
                      id<CAMetalDrawable> drawable, Events* events, Tick frame);
    bool compose(id<MTLCommandBuffer> command, std::span<const id<MTLTexture>> planes,
                 id<CAMetalDrawable> __strong& drawable, Events* events, Tick frame);
    id<MTLTexture> offscreen() const {
        std::scoped_lock guard(lock_);
        return output_;
    }
};
} // namespace martini
