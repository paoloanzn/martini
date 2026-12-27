#include "render_pipeline.hpp"

#include <bit>
namespace martini::xbox {
namespace {
using shader::Error;
uint32_t index(uint32_t value, uint32_t max) {
    if (!value || value > max) {
        throw Error("invalid graphics setting");
    }
    return value - 1;
}
MTLStencilDescriptor* face(const uint32_t* p, uint32_t mask) {
    auto face = [MTLStencilDescriptor new];
    face.stencilFailureOperation = MTLStencilOperation(index(p[0], 8));
    face.depthFailureOperation = MTLStencilOperation(index(p[1], 8));
    face.depthStencilPassOperation = MTLStencilOperation(index(p[2], 8));
    face.stencilCompareFunction = MTLCompareFunction(index(p[3], 8));
    face.readMask = mask & 255;
    face.writeMask = mask >> 8 & 255;
    return face;
}
id<MTLDepthStencilState> depthState(id<MTLDevice> device, const GraphicsSettings& settings) {
    auto d = [MTLDepthStencilDescriptor new];
    auto p = settings.depth.data();
    if (p[0]) {
        d.depthCompareFunction = MTLCompareFunction(index(p[2], 8));
        d.depthWriteEnabled = p[1] != 0;
    }
    if (p[3]) {
        d.frontFaceStencil = face(p + 5, p[4]);
        d.backFaceStencil = face(p + 9, p[4]);
    }
    return [device newDepthStencilStateWithDescriptor:d];
}
MTLBlendFactor factor(uint32_t value, bool alpha) {
    if (value >= 1 && value <= 11) {
        return MTLBlendFactor(value - 1);
    }
    if (value == 15) {
        return alpha ? MTLBlendFactorBlendAlpha : MTLBlendFactorBlendColor;
    }
    if (value == 16) {
        return alpha ? MTLBlendFactorOneMinusBlendAlpha : MTLBlendFactorOneMinusBlendColor;
    }
    if (value >= 17 && value <= 20) {
        return MTLBlendFactor(value - 2);
    }
    throw Error("unsupported blend factor");
}
void colorState(MTLRenderPipelineColorAttachmentDescriptor* d, const uint32_t* p) {
    if (p[1]) {
        throw Error("unsupported logic op");
    }
    d.writeMask = MTLColorWriteMask(((p[9] & 1) << 3) | ((p[9] & 2) << 1) | ((p[9] & 4) >> 1) |
                                    ((p[9] & 8) >> 3));
    if (!p[0]) {
        return;
    }
    d.blendingEnabled = YES;
    d.sourceRGBBlendFactor = factor(p[2], false);
    d.destinationRGBBlendFactor = factor(p[3], false);
    d.rgbBlendOperation = MTLBlendOperation(index(p[4], 5));
    d.sourceAlphaBlendFactor = factor(p[5], true);
    d.destinationAlphaBlendFactor = factor(p[6], true);
    d.alphaBlendOperation = MTLBlendOperation(index(p[7], 5));
}
} // namespace
static const shader::Program& computeStage(const Pipeline& pipeline) {
    for (auto& obj : pipeline.shaders) {
        if (obj) {
            for (auto& part : obj->stages) {
                if (part.program.stage == shader::Program::cs) {
                    return part.program;
                }
            }
        }
    }
    throw Error("missing compute stage");
}
static MTLSamplerAddressMode addressMode(uint32_t field) {
    switch (field & 7) {
    case 0:
        return MTLSamplerAddressModeRepeat;
    case 1:
        return MTLSamplerAddressModeMirrorRepeat;
    case 2:
        return MTLSamplerAddressModeClampToEdge;
    case 3:
        return MTLSamplerAddressModeMirrorClampToEdge;
    case 6:
        return MTLSamplerAddressModeClampToBorderColor;
    default:
        throw Error("sampler address mode");
    }
}
static id<MTLSamplerState> samplerState(id<MTLDevice> device,
                                        const std::array<uint32_t, 4>& words) {
    auto [modes, lod, filters, border] = words;
    if ((modes & 0x60000000u) || (filters & 0x3fffu) || ((filters >> 26 & 3) == 3)) {
        throw Error("unsupported sampler filtering");
    }
    auto desc = [MTLSamplerDescriptor new];
    desc.sAddressMode = addressMode(modes);
    desc.tAddressMode = addressMode(modes >> 3);
    desc.rAddressMode = addressMode(modes >> 6);
    desc.magFilter = MTLSamplerMinMagFilter(filters >> 20 & 1);
    desc.minFilter = MTLSamplerMinMagFilter(filters >> 22 & 1);
    desc.mipFilter = MTLSamplerMipFilter(filters >> 26 & 3);
    desc.lodMinClamp = (lod & 4095) / 256.f;
    desc.lodMaxClamp = (lod >> 12 & 4095) / 256.f;
    if (filters & (10u << 20)) {
        desc.maxAnisotropy = 1u << std::min(4u, modes >> 9 & 7);
    }
    if ((border >> 30) == 3) {
        throw Error("custom sampler border");
    }
    desc.borderColor = MTLSamplerBorderColor(border >> 30);
    auto state = [device newSamplerStateWithDescriptor:desc];
    if (!state) {
        throw Error("cannot create sampler");
    }
    return state;
}
ComputePipeline::ComputePipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                                 uint64_t frame) {
    id<MTLLibrary> library = nil;
    NSError* failure = nil;
    auto& cs = computeStage(pipeline);
    {
        Interval timer(events, Stage::shader, frame);
        auto values = shader::buildValues(cs.code, cs.waveSize == 64, cs.vectorRegisters);
        translated = shader::computeProgram(cs, values);
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        library =
            [device newLibraryWithSource:[NSString stringWithUTF8String:translated.source.c_str()]
                                 options:options
                                   error:&failure];
        if (!library) {
            throw Error(failure.localizedDescription.UTF8String ?: "Metal compute shader");
        }
    }
    Interval timer(events, Stage::pipeline, frame);
    auto function = [library newFunctionWithName:@"guest_compute"];
    if (!function) {
        throw Error("missing compute function");
    }
    state = [device newComputePipelineStateWithFunction:function error:&failure];
    if (!state) {
        throw Error(failure.localizedDescription.UTF8String ?: "Metal compute pipeline");
    }
    auto t = cs.threads;
    if (t[0] * t[1] * t[2] > state.maxTotalThreadsPerThreadgroup ||
        state.threadExecutionWidth != 32) {
        throw Error("unsupported compute group");
    }
    for (auto& words : translated.samplers) {
        samplers.push_back(samplerState(device, words));
    }
    group = MTLSizeMake(t[0], t[1], t[2]);
}
void RenderPipeline::compile(id<MTLDevice> device, const shader::Program& stage) {
    bool mesh = stage.stage == shader::Program::ms;
    if (!mesh && stage.stage != shader::Program::ps && stage.stage != shader::Program::vs) {
        throw Error("unsupported raster stage");
    }
    auto slot = unsigned(stage.stage == shader::Program::ps);
    auto values = shader::buildValues(stage.code, stage.waveSize == 64, stage.vectorRegisters);
    auto& program = translated_[slot];
    if (mesh) {
        meshThreads_ = stage.mesh.threads;
    }
    program = mesh ? shader::computeProgram(stage, values)
                   : shader::metalProgram(stage.stage, values, stage.roots, stage.pixelAddress,
                                          stage.attributes, stage.pixelInputs);
    auto options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    NSError* failure = nil;
    libraries_[slot] =
        [device newLibraryWithSource:[NSString stringWithUTF8String:program.source.c_str()]
                             options:options
                               error:&failure];
    if (!libraries_[slot]) {
        throw Error(failure.localizedDescription.UTF8String ?: "Metal shader");
    }
}
RenderPipeline::RenderPipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                               uint64_t frame) {
    Interval timer(events, Stage::shader, frame);
    for (auto& obj : pipeline.shaders) {
        if (!obj) {
            continue;
        }
        for (auto& part : obj->stages) {
            compile(device, part.program);
        }
    }
    for (auto& words : translated_[1].samplers) {
        samplers_.push_back(samplerState(device, words));
    }
    if (!libraries_[0] || (translated_[1].attributes & ~translated_[0].parameters)) {
        throw Error("unmatched raster stages");
    }
    depth_ = depthState(device, pipeline.settings);
    if (!depth_) {
        throw Error("Metal depth state");
    }
}
template <class Descriptor>
void configureRaster(Descriptor* d, id<MTLLibrary> fragment, const GraphicsSettings& settings,
                     const RenderVariant& variant) {
    d.fragmentFunction = [fragment newFunctionWithName:@"guest_fragment"];
    d.rasterSampleCount = variant.samples;
    d.alphaToCoverageEnabled = settings.blend[0];
    d.depthAttachmentPixelFormat = variant.depth;
    d.stencilAttachmentPixelFormat = variant.stencil;
    for (unsigned i = 0; i < 8; i++) {
        if (variant.colors[i] != MTLPixelFormatInvalid) {
            auto target = d.colorAttachments[i];
            target.pixelFormat = variant.colors[i];
            colorState(target, settings.blend.data() + 2 + (settings.blend[1] ? i * 10 : 0));
        }
    }
}
id<MTLRenderPipelineState> RenderPipeline::variant(id<MTLDevice> device,
                                                   const GraphicsSettings& settings,
                                                   const RenderVariant& variant, Events* events,
                                                   uint64_t frame) {
    if (auto it = states_.find(variant); it != states_.end()) {
        return it->second;
    }
    Interval timer(events, Stage::pipeline, frame);
    NSError* failure = nil;
    id<MTLRenderPipelineState> state;
    if (meshThreads_) {
        auto d = [MTLMeshRenderPipelineDescriptor new];
        d.meshFunction = [libraries_[0] newFunctionWithName:@"guest_mesh"];
        d.maxTotalThreadsPerMeshThreadgroup = meshThreads_;
        configureRaster(d, libraries_[1], settings, variant);
        state = [device newRenderPipelineStateWithMeshDescriptor:d
                                                         options:MTLPipelineOptionNone
                                                      reflection:nil
                                                           error:&failure];
    } else {
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [libraries_[0]
            newFunctionWithName:variant.rectangle ? @"guest_rectangle" : @"guest_vertex"];
        configureRaster(d, libraries_[1], settings, variant);
        state = [device newRenderPipelineStateWithDescriptor:d error:&failure];
    }
    if (!state) {
        throw Error(failure.localizedDescription.UTF8String ?: "Metal pipeline");
    }
    states_.emplace(variant, state);
    return state;
}
void RenderPipeline::bind(id<MTLRenderCommandEncoder> enc, const GraphicsSettings& settings) const {
    auto& p = settings.raster;
    for (size_t i = 0; i < samplers_.size(); i++) {
        [enc setFragmentSamplerState:samplers_[i] atIndex:i];
    }
    [enc setDepthStencilState:depth_];
    [enc setCullMode:MTLCullMode(p[1] ? index(p[1], 3) : 0)];
    [enc setFrontFacingWinding:p[2] ? MTLWindingCounterClockwise : MTLWindingClockwise];
    [enc setDepthBias:float(int32_t(p[3]))
           slopeScale:std::bit_cast<float>(p[5])
                clamp:std::bit_cast<float>(p[4])];
    [enc setTriangleFillMode:p[0] == 2 ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
}
} // namespace martini::xbox
