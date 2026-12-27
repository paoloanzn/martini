#pragma once
#include "pipeline_shaders.hpp"
#include "shader_translation/metal_program.hpp"
#include "telemetry/frame_events.hpp"

#import <Metal/Metal.h>
#include <map>
#include <shared_mutex>
namespace martini::xbox {
id<MTLSamplerState> heapSampler(id<MTLDevice> device, const std::array<uint32_t, 30>& words,
                                bool console, bool comparison, bool argumentBuffer);
struct RenderVariant {
    std::array<MTLPixelFormat, 8> colors{};
    MTLPixelFormat depth = MTLPixelFormatInvalid, stencil = MTLPixelFormatInvalid;
    uint32_t samples = 1;
    bool rectangle = false;
    auto operator<=>(const RenderVariant&) const = default;
};
// A snapshot is immutable once published. The writer never holds the lookup
// lock while asking Metal to add a descriptor or to serialize an archive.
class PipelineArchive {
    struct Storage;
    std::shared_ptr<Storage> storage_;

  public:
    void open(id<MTLDevice> device);
    void finish();
    struct Search {
        std::shared_lock<std::shared_mutex> reading;
        NSArray<id<MTLBinaryArchive>>* list = nil;
    };
    Search archives() const;
    void add(id descriptor) const;
    void looked(bool found) const;
    void bound(const Pipeline& pipeline);
    bool known(const PipelineShader& stage) const;
    bool enabled() const {
        return bool(storage_);
    }
};
struct ComputePipeline {
    shader::MetalProgram translated;
    id<MTLComputePipelineState> state;
    std::vector<id<MTLSamplerState>> samplers;
    MTLSize group{};
    ComputePipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame,
                    const PipelineArchive* archive = nullptr);
};
class RenderPipeline {
    std::map<RenderVariant, id<MTLRenderPipelineState>> states_;
    std::array<std::shared_ptr<const RasterStage>, 2> stages_;
    id<MTLDepthStencilState> depth_ = nil;
    std::string stageKey_;

  public:
    unsigned meshThreads() const;
    const shader::MetalProgram& stage(bool fragment) const;
    std::span<const id<MTLSamplerState>> samplers(bool fragment) const;
    RenderPipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame);
    id<MTLRenderPipelineState> variant(id<MTLDevice> device, const GraphicsSettings& settings,
                                       const RenderVariant& variant, Events* events, uint64_t frame,
                                       const PipelineArchive* archive = nullptr);
    bool ready(const RenderVariant& key) const {
        return states_.contains(key);
    }
    // Fixed state only. Samplers are bindings like any other.
    void bind(id<MTLRenderCommandEncoder> enc, const GraphicsSettings& settings) const;
};
struct PipelineJob;
struct CompiledWork {
    std::shared_ptr<ComputePipeline> compute;
    std::shared_ptr<RenderPipeline> render;
    id<MTLRenderPipelineState> variant = nil;
    explicit operator bool() const {
        return bool(compute) || variant != nil;
    }
};
// Holds no host or guest-lifetime pointers. Dropping a command list while Metal
// is compiling must not dangle a descriptor or retain the guest's address space.
class PipelineCompiler {
    struct Pool;
    std::mutex access_;
    std::shared_ptr<Pool> pool_;
    bool interrupted_ = false;
    std::shared_ptr<Pool> current();

  public:
    void open(id<MTLDevice> device, const std::shared_ptr<Events>& events, bool diagnostic);
    void prewarm(std::shared_ptr<PipelineJob>& job, const std::shared_ptr<const Pipeline>& pipeline,
                 uint64_t frame, bool priority);
    CompiledWork acquire(std::shared_ptr<PipelineJob>& job,
                         const std::shared_ptr<const Pipeline>& pipeline, uint64_t frame,
                         const RenderVariant& variant = {});
    void interrupt();
    void finish();
};
} // namespace martini::xbox
