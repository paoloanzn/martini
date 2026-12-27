#include "render_pipeline.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string_view>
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
    switch (field) {
    case 1:
        return MTLSamplerAddressModeRepeat;
    case 2:
        return MTLSamplerAddressModeMirrorRepeat;
    case 4:
        return MTLSamplerAddressModeClampToBorderColor;
    case 5:
        return MTLSamplerAddressModeMirrorClampToEdge;
    default:
        return MTLSamplerAddressModeClampToEdge;
    }
}
// gfx.rs::set_sampler_reduction. Mixed filters still need shader emulation;
// Metal only applies minimum/maximum when all three filters are linear.
static void samplerReduction(id<MTLDevice> device, MTLSamplerDescriptor* desc, unsigned mode) {
    if (!mode || mode > 2 || desc.magFilter != MTLSamplerMinMagFilterLinear ||
        desc.minFilter != MTLSamplerMinMagFilterLinear ||
        desc.mipFilter != MTLSamplerMipFilterLinear) {
        return;
    }
    static const bool enabled = [] {
        auto value = std::getenv("BAREMETAL_SAMPLER_REDUCTION");
        return value && std::string_view(value) == "1";
    }();
    if (@available(macOS 26.0, *)) {
        if (enabled && [device supportsFamily:MTLGPUFamilyApple10]) {
            desc.reductionMode = MTLSamplerReductionMode(mode);
        }
    }
}
static std::optional<MTLSamplerBorderColor> samplerBorder(const uint32_t* p) {
    auto zero = [](auto x) { return std::bit_cast<float>(x) == 0.f; };
    if (std::all_of(p, p + 3, zero)) {
        if (zero(p[3])) {
            return MTLSamplerBorderColorTransparentBlack;
        }
        if (p[3] == 0x3f800000) {
            return MTLSamplerBorderColorOpaqueBlack;
        }
    }
    if (std::all_of(p, p + 4, [](auto x) { return x == 0x3f800000; })) {
        return MTLSamplerBorderColorOpaqueWhite;
    }
    return {};
}
static void heapFilters(id<MTLDevice> device, MTLSamplerDescriptor* desc, const uint32_t* p,
                        bool console) {
    auto aniso = console ? (p[1] >= 2 || p[2] >= 2) : (p[0] & 64u) != 0;
    unsigned mag = console ? p[1] : (aniso || (p[0] & 4u));
    unsigned min = console ? p[2] : (aniso || (p[0] & 16u));
    unsigned mip = console ? p[3] : 1u + (aniso || (p[0] & 1u));
    desc.magFilter = MTLSamplerMinMagFilter(mag & 1u);
    desc.minFilter = MTLSamplerMinMagFilter(min & 1u);
    desc.mipFilter = mip == 2 ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
    if (aniso) {
        desc.maxAnisotropy = std::clamp(p[console ? 13 : 5], 1u, 16u);
    }
    constexpr unsigned modes[] = {0, 0, 1, 2};
    samplerReduction(device, desc, console ? p[5] : modes[(p[0] >> 7) & 3]);
}
static void heapLod(MTLSamplerDescriptor* d, const uint32_t* p, bool console) {
    auto bounded = [](uint32_t word, float minimum) {
        return std::min(std::max(minimum, std::bit_cast<float>(word)), FLT_MAX);
    };
    d.lodMinClamp = bounded(p[console ? 9 : 11], 0.f);
    d.lodMaxClamp = console && !p[3] ? d.lodMinClamp : bounded(p[console ? 10 : 12], d.lodMinClamp);
    // Immediate sampler bias is emitted by the shader translator. Heap bias
    // is supplied at descriptor creation, not compiled into the shader.
    if (@available(macOS 26.0, *)) {
        auto bias = std::bit_cast<float>(p[console ? 11 : 4]);
        d.lodBias = std::isfinite(bias) ? std::clamp(bias, -16.f, 15.999f) : 0.f;
    }
}
static MTLCompareFunction samplerComparison(const uint32_t* p, bool console) {
    // sampler.rs: absent comparison fields encode D3D's default LESS_EQUAL.
    uint32_t function = 4;
    if (console && p[16] >= 2 && p[16] <= 8) {
        function = p[16];
    } else if (!console && ((p[0] >> 7) & 3) == 1) {
        function = std::clamp(p[6], 1u, 8u);
    }
    return MTLCompareFunction(function - 1);
}
id<MTLSamplerState> heapSampler(id<MTLDevice> device, const std::array<uint32_t, 30>& words,
                                bool console, bool comparison, bool argumentBuffer) {
    auto d = [MTLSamplerDescriptor new];
    auto p = words.data();
    d.supportArgumentBuffers = argumentBuffer;
    heapFilters(device, d, p, console);
    heapLod(d, p, console);
    if (comparison) {
        d.compareFunction = samplerComparison(p, console);
    }
    auto border = samplerBorder(p + (console ? 17 : 7));
    auto address = [&](uint32_t field) { return addressMode(field == 4 && !border ? 3 : field); };
    auto modes = p + (console ? 6 : 1);
    d.sAddressMode = address(modes[0]);
    d.tAddressMode = address(modes[1]);
    d.rAddressMode = address(modes[2]);
    d.borderColor = border.value_or(MTLSamplerBorderColorTransparentBlack);
    auto state = [device newSamplerStateWithDescriptor:d];
    if (!state) {
        throw Error("failed to create heap sampler");
    }
    return state;
}
static id<MTLSamplerState> samplerState(id<MTLDevice> device, const std::array<uint32_t, 4>& words,
                                        bool comparison) {
    auto sampler = shader::StaticSampler::fromWords(words);
    auto filter = sampler.hostFilter(false);
    auto desc = [MTLSamplerDescriptor new];
    desc.sAddressMode = addressMode(sampler.address[0]);
    desc.tAddressMode = addressMode(sampler.address[1]);
    desc.rAddressMode = addressMode(sampler.address[2]);
    desc.magFilter = MTLSamplerMinMagFilter(filter >> 2 & 1);
    desc.minFilter = MTLSamplerMinMagFilter(filter >> 4 & 1);
    desc.mipFilter = MTLSamplerMipFilter(1 + (filter & 1));
    if (filter & 256) {
        samplerReduction(device, desc, 1 + ((filter >> 7) & 1));
    }
    desc.lodMinClamp = sampler.minLod;
    desc.lodMaxClamp = sampler.maxLod;
    if (filter & 64) {
        desc.maxAnisotropy = sampler.anisotropy;
    }
    if (comparison) {
        desc.compareFunction = MTLCompareFunction(index(sampler.comparison, 8));
    }
    desc.borderColor = MTLSamplerBorderColor(sampler.border);
    auto state = [device newSamplerStateWithDescriptor:desc];
    if (!state) {
        throw Error("cannot create sampler");
    }
    return state;
}
static std::vector<id<MTLSamplerState>> staticSamplers(id<MTLDevice> device,
                                                       const shader::MetalProgram& program) {
    std::vector<id<MTLSamplerState>> states;
    states.reserve(program.samplers.size());
    for (auto& words : program.samplers) {
        bool compare = (program.comparisonSamplers >> states.size()) & 1u;
        states.push_back(samplerState(device, words, compare));
    }
    return states;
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
    samplers = staticSamplers(device, translated);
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
                                          stage.attributes, stage.pixelInputs, stage.depthControl,
                                          shader::earlyDepthEnabled());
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
    geometrySamplers_ = staticSamplers(device, translated_[0]);
    samplers_ = staticSamplers(device, translated_[1]);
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
    for (size_t i = 0; i < geometrySamplers_.size(); i++) {
        if (meshThreads_) {
            [enc setMeshSamplerState:geometrySamplers_[i] atIndex:i];
        } else {
            [enc setVertexSamplerState:geometrySamplers_[i] atIndex:i];
        }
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
