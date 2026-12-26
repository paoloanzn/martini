#include "compiler.h"
#include "live.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <objc/runtime.h>
#include <string_view>
#include <unordered_map>

namespace {
// graphics_args.kind and the command stream's draw opcodes are distinct.
constexpr uint64_t vertexPSO = 1, meshPSO = 2, geometryPSO = 3;
constexpr uint64_t K_DRAW = 14, K_DRAW_INDEXED = 15, K_DRAW_MESH = 16, K_DRAW_GEOMETRY = 19;
char graphicsKey;

bool nativeEnabled() {
    static const bool enabled = std::string_view(getenv("MARTINI_NATIVE") ?: "1") != "0";
    return enabled;
}

std::string shaderID(const MartiniShader *shader) {
    if (!shader || std::ranges::all_of(shader->hash, [](uint8_t b) { return b == 0; }))
        return "unknown";
    constexpr char hex[] = "0123456789abcdef";
    std::string name;
    name.reserve(64);
    for (auto byte : shader->hash) {
        name += hex[byte >> 4];
        name += hex[byte & 15];
    }
    return name;
}

// Only the stock PSOs own the snapshots. Share CPU compilation (including
// negative results) across variants, never the device-specific Metal state.
struct Stage {
    std::vector<uint8_t> original;
    std::once_flag once;
    std::unique_ptr<native::Kernel> kernel;

    const native::Kernel *compile() {
        std::call_once(once, [&] {
            auto k = native::compile(original, {});
            if (k.route == native::Route::Vertex || k.route == native::Route::Fragment)
                kernel = std::make_unique<native::Kernel>(std::move(k));
        });
        return kernel.get();
    }
};

std::shared_ptr<Stage> snapshot(const std::string &name, const MartiniShader &shader) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<Stage>> stages;
    std::span bytes(static_cast<const uint8_t *>(shader.bytes), shader.length);
    std::lock_guard lock(mutex);
    auto &entry = stages[name];
    if (auto existing = entry.lock(); existing && std::ranges::equal(existing->original, bytes))
        return existing;
    auto stage = std::make_shared<Stage>();
    stage->original.assign(bytes.begin(), bytes.end());
    entry = stage;
    return stage;
}
} // namespace

@interface MartiniGraphics : NSObject {
  @public
    uint64_t kind;
    std::string first, pixel;
    const char *rejection;
    bool hasPixel;
    MTLPixelFormat format;
    MTLColorWriteMask mask;
    std::shared_ptr<Stage> vertex, fragment;
    std::once_flag once;
    id<MTLRenderPipelineState> pipeline;
}
@end
@implementation MartiniGraphics
@end

extern "C" void martini_graphics(id<MTLRenderPipelineState> stock, uint64_t kind, const MartiniShader *first,
                                 const MartiniShader *pixel, const uint64_t *colors, const uint64_t *blend,
                                 uint64_t depth, uint64_t stencil, uint64_t samples, uint64_t alphaToCoverage,
                                 uint64_t topology, uint64_t inputs, bool wire) {
    if (!stock || !martini_aggressive())
        return;
    auto p = [MartiniGraphics new];
    p->kind = kind;
    p->first = shaderID(first);
    p->pixel = shaderID(pixel);
    p->hasPixel = wire || p->pixel != "unknown" || (pixel && pixel->length);
    // Reject before copying either container. Replacements and linked stages
    // can retain the title's IDs but do not supply both original programs.
    if (!nativeEnabled())
        p->rejection = "baseline";
    else if (wire)
        p->rejection = "wire";
    else if (kind != vertexPSO)
        p->rejection = kind == meshPSO ? "mesh" : kind == geometryPSO ? "geometry" : "pipeline-kind";
    else if (inputs)
        p->rejection = "vertex-inputs";
    else if (topology != MTLPrimitiveTopologyClassTriangle)
        p->rejection = "topology";
    else if (depth || stencil)
        p->rejection = "depth-stencil";
    else if (samples != 1 || alphaToCoverage)
        p->rejection = "coverage";
    else if (!colors || !blend)
        p->rejection = "attachments";
    else if (std::any_of(colors + 1, colors + 8, [](uint64_t format) { return format != 0; }))
        p->rejection = "mrt";
    else if (colors[0] != MTLPixelFormatR32Float && colors[0] != MTLPixelFormatRGBA32Float)
        p->rejection = "color-format";
    else if (blend[0] & 1)
        p->rejection = "blend";
    else if (!first || !pixel || p->first == "unknown" || p->pixel == "unknown")
        p->rejection = "unknown";
    else if (!first->bytes || !first->length || !pixel->bytes || !pixel->length)
        p->rejection = "no-original";
    else {
        // graphics_args.blend packs Metal's mask (red = 8) at bits 27..30.
        p->format = MTLPixelFormat(colors[0]);
        p->mask = MTLColorWriteMask((blend[0] >> 27) & 15);
        if (p->mask != (p->format == MTLPixelFormatR32Float ? MTLColorWriteMaskRed : MTLColorWriteMaskAll))
            p->rejection = "write-mask";
        else {
            p->vertex = snapshot(p->first, *first);
            p->fragment = snapshot(p->pixel, *pixel);
        }
    }
    objc_setAssociatedObject(stock, &graphicsKey, p, OBJC_ASSOCIATION_RETAIN);
}

static id<MTLRenderPipelineState> makeFullscreen(id<MTLDevice> device, MartiniGraphics *p,
                                                 const native::Kernel &vertex,
                                                 const native::Kernel &fragment) {
    auto failed = [&](const char *where, NSError *error) {
        fprintf(stderr, "martini: graphics vertex=%s pixel=%s failed at %s: %s\n", p->first.c_str(),
                p->pixel.c_str(), where, error.localizedDescription.UTF8String ?: "invalid function or PSO");
        abort();
    };
    auto options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    auto function = [&](const native::Kernel &k, NSString *entry) {
        NSError *error = nil;
        auto library = [device newLibraryWithSource:@(k.source.c_str()) options:options error:&error];
        auto fn = [library newFunctionWithName:entry];
        if (!fn)
            failed(entry.UTF8String, error);
        return fn;
    };
    auto descriptor = [MTLRenderPipelineDescriptor new];
    descriptor.vertexFunction = function(vertex, @"fullscreen");
    descriptor.fragmentFunction = function(fragment, @"specialized");
    descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    descriptor.rasterSampleCount = 1;
    descriptor.colorAttachments[0].pixelFormat = p->format;
    descriptor.colorAttachments[0].writeMask = p->mask;
    descriptor.colorAttachments[0].blendingEnabled = NO;
    NSError *error = nil;
    auto state = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!state)
        failed("pipeline", error);
    fprintf(stderr, "martini: native graphics vertex=%s pixel=%s\n", p->first.c_str(), p->pixel.c_str());
    return state;
}

extern "C" id<MTLRenderPipelineState> martini_draw(id<MTLRenderPipelineState> stock, uint64_t kind,
                                                   uint64_t records, uint64_t firstVertex,
                                                   uint64_t vertexCount, uint64_t instances, bool triangles,
                                                   bool noCull, bool indirect) {
    if (!martini_aggressive())
        return nil;
    MartiniGraphics *p = objc_getAssociatedObject(stock, &graphicsKey);
    auto record = [&](const char *reason) -> id<MTLRenderPipelineState> {
        const char *route = reason ? "winmac" : "martini";
        const char *why = reason ?: "fullscreen";
        bool geometry = p ? p->kind == geometryPSO : kind == K_DRAW_GEOMETRY;
        const char *stage = "unknown";
        if (p ? p->kind == meshPSO : kind == K_DRAW_MESH)
            stage = "mesh";
        else if (geometry || (p ? p->kind == vertexPSO : kind == K_DRAW || kind == K_DRAW_INDEXED))
            stage = "vertex";
        martini_decision(stage, p ? p->first.c_str() : "unknown", route, why, records);
        if (geometry)
            martini_decision("geometry", "unknown", route, why, records);
        // A depth-only PSO may have no pixel program at all.
        if (!p || p->hasPixel)
            martini_decision("pixel", p ? p->pixel.c_str() : "unknown", route, why, records);
        return reason ? nil : p->pipeline;
    };
    if (!nativeEnabled())
        return record("baseline");
    if (!p)
        return record("unregistered");
    if (p->rejection)
        return record(p->rejection);
    if (indirect)
        return record("indirect");
    if (kind != K_DRAW)
        return record(kind == K_DRAW_INDEXED ? "indexed" : "draw-kind");
    if (records != 1 || instances != 1)
        return record("multiplicity");
    if (!triangles || firstVertex != 0 || vertexCount != 3)
        return record("triangle");
    if (!noCull)
        return record("cull");

    auto vertex = p->vertex->compile();
    if (!vertex || vertex->route != native::Route::Vertex)
        return record("vertex-compiler");
    auto fragment = p->fragment->compile();
    if (!fragment || fragment->route != native::Route::Fragment)
        return record("pixel-compiler");
    // The bridge's plain vertex pipeline and K_DRAW have no stream capture.
    // The other fixed-function facts were checked before taking the snapshots.
    native::FullscreenDraw draw{.firstVertex = unsigned(firstVertex),
                                .vertexCount = unsigned(vertexCount),
                                .samples = 1,
                                .nonIndexedTriangle = triangles,
                                .noCull = noCull,
                                .noCapture = true,
                                .onlyR32Float = p->format == MTLPixelFormatR32Float,
                                .redOnly = p->mask == MTLColorWriteMaskRed,
                                .noBlend = true,
                                .noDepthStencil = true,
                                .onlyRGBA32Float = p->format == MTLPixelFormatRGBA32Float,
                                .rgbaWrites = p->mask == MTLColorWriteMaskAll};
    if (!native::canLinkFullscreen(*vertex, *fragment, draw))
        return record("fullscreen-link");
    std::call_once(p->once, [&] { p->pipeline = makeFullscreen(stock.device, p, *vertex, *fragment); });
    return record(nullptr);
}
