#pragma once
#include "pipeline_shaders.hpp"
#include "shader_translation/metal_program.hpp"
#include "telemetry/frame_events.hpp"

#import <Metal/Metal.h>
#include <map>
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
struct ComputePipeline {
    shader::MetalProgram translated;
    id<MTLComputePipelineState> state;
    std::vector<id<MTLSamplerState>> samplers;
    MTLSize group{};
    ComputePipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame);
};
class RenderPipeline {
    std::map<RenderVariant, id<MTLRenderPipelineState>> states_;
    std::array<std::shared_ptr<const RasterStage>, 2> stages_;
    id<MTLDepthStencilState> depth_ = nil;

  public:
    unsigned meshThreads() const;
    const shader::MetalProgram& stage(bool fragment) const;
    RenderPipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame);
    id<MTLRenderPipelineState> variant(id<MTLDevice> device, const GraphicsSettings& settings,
                                       const RenderVariant& variant, Events* events,
                                       uint64_t frame);
    void bind(id<MTLRenderCommandEncoder> enc, const GraphicsSettings& settings) const;
};
} // namespace martini::xbox
