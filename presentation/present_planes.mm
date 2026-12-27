#import "present_planes.hpp"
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
id<MTLRenderPipelineState> makeState(id<MTLDevice> device, id<MTLLibrary> library, bool blend) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"fullPlane"];
    desc.fragmentFunction = [library newFunctionWithName:@"planeColor"];
    auto target = desc.colorAttachments[0];
    target.pixelFormat = MTLPixelFormatBGRA8Unorm;
    target.blendingEnabled = blend;
    target.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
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
bool PresentPlanes::build(id<MTLDevice> device, Events* events, Tick frame) {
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
    base_ = makeState(device, library, false);
    overlay_ = makeState(device, library, true);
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
bool PresentPlanes::compose(id<MTLCommandBuffer> command, std::span<const id<MTLTexture>> planes,
                            id<CAMetalDrawable> __strong& drawable, Events* events, Tick frame) {
    std::scoped_lock lock(lock_);
    if (planes.empty()) {
        return false;
    }
    if (!base_ && !build(command.device, events, frame)) {
        return false;
    }
    if (!layer_ && !prepareOutput(planes.front(), events)) {
        return false;
    }
    drawable = [layer_ nextDrawable];
    if (layer_ && !drawable) {
        return false;
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto color = pass.colorAttachments[0];
    color.texture = drawable ? drawable.texture : output_;
    color.loadAction = MTLLoadActionDontCare;
    color.storeAction = MTLStoreActionStore;
    auto encoder = [command renderCommandEncoderWithDescriptor:pass];
    if (!encoder) {
        return false;
    }
    bool first = true;
    for (auto plane : planes) {
        [encoder setRenderPipelineState:first ? base_ : overlay_];
        [encoder setFragmentTexture:plane atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        first = false;
    }
    [encoder endEncoding];
    return true;
}
} // namespace martini
