#include "archive.h"
#include "compiler.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
namespace fs = std::filesystem;
extern "C" bool winmac_fallback(const uint8_t *, size_t, void *, bool (*)(void *, const uint8_t *, size_t));
static bool writeDXIL(void *ctx, const uint8_t *bytes, size_t n) {
    auto &file = *static_cast<std::ofstream *>(ctx);
    file.write(reinterpret_cast<const char *>(bytes), n);
    file.close();
    return file.good();
}
static void verifyGraphics(id<MTLDevice> device, const native::Kernel &k) {
    NSError *error = nil;
    MTLCompileOptions *options = nil;
    if (k.route == native::Route::FlowVertex || k.route == native::Route::FlowFragment ||
        k.route == native::Route::EntityMask || k.route == native::Route::Mesh ||
        k.route == native::Route::TileVertex || k.attributeTransform) {
        options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
    }
    auto library = [device newLibraryWithSource:@(k.source.c_str()) options:options error:&error];
    bool attribute = k.route == native::Route::AttributeVertex;
    bool tile = k.route == native::Route::TileVertex;
    bool vertex = attribute || tile || k.route == native::Route::Vertex;
    auto function = [library newFunctionWithName:tile        ? @"tiles"
                                                 : attribute ? @"attributes"
                                                 : vertex    ? @"fullscreen"
                                                             : @"specialized"];
    auto type = k.route == native::Route::Mesh                     ? MTLFunctionTypeMesh
                : (vertex || k.route == native::Route::FlowVertex) ? MTLFunctionTypeVertex
                                                                   : MTLFunctionTypeFragment;
    if (!function || function.functionType != type)
        throw std::runtime_error(error ? error.localizedDescription.UTF8String : "missing graphics function");
}
static int one(id<MTLDevice> device, const fs::path &root, std::string_view prefix,
               std::span<const uint32_t> constants) {
    if (prefix.size() < 2 || prefix.find_first_not_of("0123456789abcdef") != prefix.npos)
        throw std::runtime_error("expected a lowercase Xbox container prefix");
    fs::path file;
    for (auto &entry : fs::directory_iterator(root / prefix.substr(0, 2))) {
        if (entry.path().extension() != ".bin" || !entry.path().stem().string().starts_with(prefix))
            continue;
        if (!file.empty())
            throw std::runtime_error("ambiguous Xbox container prefix");
        file = entry.path();
    }
    if (file.empty())
        throw std::runtime_error("no matching Xbox container");
    auto bytes = native::read(file);
    native::Coverage stats;
    auto k = native::compile(bytes, constants, native::Reduction::Direct, &stats);
    if (k.route == native::Route::Fallback) {
        printf("fallback: %s (%zu instructions, %zu blocks, %zu phis)\n", stats.rejection.c_str(),
               stats.counts["instructions"], stats.counts["blocks"], stats.counts["phis"]);
        constexpr std::string_view rejected = "flow.reject.";
        for (const auto &[key, count] : stats.counts)
            if (count && key.starts_with(rejected))
                printf("  general flow: %s\n", key.c_str() + rejected.size());
    }
    if (k.route == native::Route::Invalid)
        throw std::runtime_error("invalid container");
    if (k.route == native::Route::Mesh && device) {
        verifyGraphics(device, k);
        printf("position-only mesh: use meshThreads (32 or 128), table 9 + %u/%u/%u, root SRV %u\n",
               k.meshlets.offset, k.meshObject.offset, k.meshView.offset, k.meshVertexRoot);
        if (k.meshPackedSkin)
            printf("  packed skin: root %u, palette user[8]+%u, base/IDs/visibility/overrides "
                   "user[9]+%u/%u/%u/%u\n",
                   k.meshConstantRoot, k.meshPalette.offset, k.meshBoneBase.offset, k.meshObjectIDs.offset,
                   k.meshVisibility.offset, k.meshOverrides.offset);
        else if (k.meshSelected)
            printf("  packed remap only; object IDs user[9]+%u visibility user[9]+%u\n",
                   k.meshObjectIDs.offset, k.meshVisibility.offset);
        else if (k.meshSkin)
            printf("  direct only; full single influence, palette user[8]+%u, bone base user[9]+%u\n",
                   k.meshPalette.offset, k.meshBoneBase.offset);
        else
            printf("  root word %u%s\n", k.meshConstantRoot,
                   k.meshIndirectSource.empty() ? ", direct only" : "");
        if (k.meshLinear)
            printf("  origin user[9]+%u at slot %u\n", k.meshOrigin.offset,
                   k.meshPackedSkin ? 9u
                   : k.meshSelected ? 7u
                   : k.meshSkin     ? 6u
                                    : 4u);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::TileVertex && device) {
        verifyGraphics(device, k);
        printf("tile vertex: type %u, require tileVertexBase and six vertices per instance\n", k.tileType);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::AttributeVertex && device) {
        verifyGraphics(device, k);
        if (k.batchStride)
            printf("batch vertex: use batchPositions with CBV user[%u]+%u, stride %u\n", k.uniform.table,
                   k.uniform.offset, k.batchStride);
        else
            printf("attribute vertex: %u position components; require attributeLayout for external fetch\n",
                   k.positionWords);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::Vertex && device) {
        verifyGraphics(device, k);
        puts("native fullscreen vertex: IDs 0..2, no capture or culling, requires canLinkFullscreen");
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::UniformFragment && device) {
        verifyGraphics(device, k);
        if (k.glareZero)
            printf("glare: require raw zero at CBV user[9]+64 byte %u; no fragment arguments\n",
                   k.uniform.step - 4);
        else
            printf("uniform fragment: require canLinkUniform; CBV user[%u]+%u at fragment buffer(0)\n",
                   k.uniform.table, k.uniform.offset);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::Material && device) {
        verifyGraphics(device, k);
        printf("material: require canLinkMaterial, %u textures in MRT order\n", k.materialCount);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::AlphaDepth) {
        printf("alpha depth: require canLinkAlpha; index offset user[%u], scale user[9]+%u, threshold "
               "user[9]+%u; vertex only\n",
               k.alphaIndexWord, k.alphaScale.offset, k.alphaThreshold.offset);
        return 0;
    }
    if (k.route == native::Route::Radial && device) {
        verifyGraphics(device, k);
        if (k.radialBypass)
            puts("requires finite CBV float at byte 424 <= 0 to skip sampling");
        printf("radial depth: require canLinkRadial with row 1 UV and CBV user[%u]+%u\n", k.uniform.table,
               k.uniform.offset);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::FlowVertex && device) {
        verifyGraphics(device, k);
        puts("vertex flow: require acceptsVertex and verified Generic linkage; stream at slot 30");
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::FlowFragment && device) {
        verifyGraphics(device, k);
        puts("fragment flow: require acceptsFragment, verified Generic linkage and safe math");
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::EntityMask && device) {
        verifyGraphics(device, k);
        printf("%s: ID and flags at table 9 + %u/%u; params at buffer(0), masks at textures 0/1\n",
               k.entityDirect ? "directEntityMask" : "entityMask", k.entityID.offset, k.entityFlags.offset);
        if (k.entityDirect)
            puts("  bind raw BA, exclusion and depth at textures 2–4");
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::Parity && device) {
        verifyGraphics(device, k);
        printf("parity fragment: require parityMask from SRV user[%u]+%u; bind mask at fragment buffer(0)\n",
               k.uniform.table, k.uniform.offset);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::Depth && device) {
        verifyGraphics(device, k);
        printf("depth candidate: require canLinkDepth; frame user[%u]+%u, threshold user[%u]+%u >= 1\n",
               k.depthFrame.table, k.depthFrame.offset, k.depthThreshold.table, k.depthThreshold.offset);
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::Fragment && device) {
        verifyGraphics(device, k);
        printf("native fragment: one %s attachment, single sample, no blending or depth/stencil\n",
               k.colorWords == 4 ? "RGBA32Float (all channels)" : "R32Float (red only)");
        puts(k.source.c_str());
        return 0;
    }
    if (k.route == native::Route::Metal && device) {
        try {
            auto m = native::compileMetal(device, k.source);
            printf("native %s, %ux%ux%u %s: %s.metal\n",
                   k.halfSize.step
                       ? (k.mipChannels == 1 ? "R32Float Q10 mip chain" : "RGBA32Float Q10 mip chain")
                   : k.isFlow() ? "control-flow kernel"
                   : k.d16Copy  ? "RGBA16Uint packed buffer copy"
                   : k.tileFill ? "RGBA32Float tile fill"
                   : k.scatter  ? "checked scatter"
                   : k.columns  ? "R32Uint column sum"
                   : k.sampled  ? (k.array ? "RGBA8Unorm array center" : "RGBA8Unorm center")
                   : k.image    ? "RGBA16Uint"
                                : "linear buffers",
                   k.threads, k.rows, k.depth, m.hit ? "archive hit" : "compiled", m.path.c_str());
            if (k.isFlow()) {
                puts("  require acceptsFlow with verified access bounds and exclusive writes");
                if (k.flowLoop)
                    puts("  require verified loop termination for the original dispatch");
                if (k.flowFP32)
                    puts("  require safe FP32 mode, operands and conversions");
                for (size_t i = 0; i < k.flowTextures.size(); ++i) {
                    auto &s = k.flowTextures[i];
                    printf("  texture(%zu) %s user[%u]+%u R32Uint, mip zero\n", i, s.write ? "write" : "read",
                           s.binding.table, s.binding.offset);
                }
                for (size_t i = 0; i < k.flow.size(); ++i) {
                    auto &s = k.flow[i];
                    printf("  buffer(%zu) %s user[%u]+%u stride %u minimum %u%s\n", i,
                           s.write ? "write" : "read", s.binding.table, s.binding.offset, s.binding.step,
                           s.minimumBytes, s.typed ? " identity R32Uint" : "");
                }
            }
            for (auto [role, b] : {std::pair{"input", k.input}, std::pair{"output", k.output}})
                if (b.step)
                    printf("  %s: user[%u] + %u bytes, %u B%s\n", role, b.table, b.offset, b.step,
                           k.initializer ? "" : "/lane");
            if (k.uniform.step)
                printf("  params: user[%u] + %u bytes, %u B minimum\n", k.uniform.table, k.uniform.offset,
                       k.uniform.step);
            if (k.initializer)
                printf("  exactly one group of %u; fixed output span %u B\n", k.threads, k.output.step);
            else if (k.single)
                printf("  one thread only%s\n", k.r32Input ? ", identity R32Uint input" : "");
            if (k.imageOutput2.step)
                puts("  requires acceptsImagePair and distinct RGBA16Uint textures at 0->1 and 2->3");
            if (k.secondOutput.step)
                printf("  second output: user[%u] + %u bytes, %u B minimum; check acceptsPair\n",
                       k.secondOutput.table, k.secondOutput.offset, k.secondOutput.step);
            if (k.r32Output)
                puts("  requires identity R32Uint output view; check accepts with identityR32Output");
            if (k.scatter)
                puts("  requires acceptsScatter on immutable pairs before dispatch");
            if (k.d16Copy)
                puts("  check acceptsCopy with frozen CBV and identity RGBA16Uint views; groups 64x1x1");
            if (k.tileFill)
                puts("  check acceptsTiles on frozen R32Uint list; Metal groups 16x16x1");
            if (k.columns)
                printf("  single group; check acceptsColumns with height in params[%u]\n", k.countWord);
            if (k.sourceMip)
                printf("  bind original mipmapped source; check dimensions and snapshot of square level %u\n",
                       k.sourceMip);
            if (k.eighthSize.step) {
                auto tail = native::compileMetal(device, k.mipTail);
                printf("  required second dispatch at eighth extents: texture(3) -> texture(4), user[%u] + "
                       "%u, %s.metal\n",
                       k.eighthSize.table, k.eighthSize.offset, tail.path.c_str());
            }
            if (k.quarterSize.step) {
                auto [gx, gy] = k.mipGroup();
                printf("  quarter size: user[%u] + %u bytes at texture(3), SIMD32, exact %ux%ux1 groups\n",
                       k.quarterSize.table, k.quarterSize.offset, gx, gy);
            }
            if (k.halfSize.step)
                printf("  half size: user[%u] + %u bytes; requires acceptsMip, dispatch at half extents%s\n",
                       k.halfSize.table, k.halfSize.offset, k.array ? " per array layer" : "");
            else if (k.sampled)
                printf("  check acceptsCenters: reciprocal XY words %u,%u, level zero, single mip\n",
                       k.reciprocalX, k.reciprocalY);
            if (k.atomicBytes)
                printf("  atomic target: %u B minimum\n", k.atomicBytes);
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "native compile: %s\n", e.what());
        }
    }
    std::string path = ".build/native/" + native::digest(bytes) + ".dxbc";
    std::ofstream out(path, std::ios::binary);
    if (!out || !winmac_fallback(bytes.data(), bytes.size(), &out, writeDXIL))
        throw std::runtime_error("WinMac fallback failed");
    printf("WinMac default DXIL fallback: %s\n", path.c_str());
    return 0;
}
// Count affected containers, not instruction occurrences. A single large
// shader should not determine which shared operations to implement first.
struct FallbackFeatures {
    unsigned programs = 0, graphs = 0, cycles = 0, lane = 0, uniform = 0, joins = 0, unknown = 0;
    std::map<std::string, unsigned> opcodes;
    void add(const native::Coverage &ir) {
        ++programs;
        if (ir.blocks.empty())
            return;
        ++graphs;
        auto present = [&](const char *key) {
            auto it = ir.counts.find(key);
            return it != ir.counts.end() && it->second;
        };
        cycles += present("dfs_back_edges");
        joins += present("phis");
        lane += present("lane_branches");
        uniform += present("uniform_branches");
        unknown += ir.conditions.empty();
        for (auto &op : ir.opcodes)
            ++opcodes[op]; // interned once per program
    }
    void print(const std::string &stage) const {
        printf("%s: %u/%u fallback graphs, %u cycles, %u joins, %u uniform branches, %u lane branches, %u "
               "unstructured\n",
               stage.c_str(), graphs, programs, cycles, joins, uniform, lane, unknown);
        std::vector<std::pair<std::string, unsigned>> ranked(opcodes.begin(), opcodes.end());
        std::ranges::stable_sort(ranked, [](auto &a, auto &b) { return a.second > b.second; });
        printf("  frequent operations by container:");
        for (size_t i = 0; i < ranked.size() && i < 12; ++i)
            printf(" %s=%u", ranked[i].first.c_str(), ranked[i].second);
        puts("");
    }
};
static const char *routeLabel(const native::Kernel &k) {
    switch (k.route) {
    case native::Route::Metal:
        return k.isFlow() ? "native-flow" : "native";
    case native::Route::UniformFragment:
        return "uniform-fragment";
    case native::Route::FlowVertex:
        return "vertex-flow";
    case native::Route::FlowFragment:
        return "pixel-flow";
    case native::Route::Material:
        return "material";
    case native::Route::AlphaDepth:
        return "alpha-depth";
    case native::Route::Radial:
        return k.radialBypass ? "radial-bypass" : "radial-depth";
    case native::Route::EntityMask:
        return k.entityDirect ? "entity-direct" : "entity-mask";
    case native::Route::Parity:
        return "parity";
    case native::Route::Depth:
        return "depth";
    case native::Route::Fragment:
        return "fragment";
    case native::Route::PixelFallback:
        return "pixel-fallback";
    case native::Route::TileVertex:
        return "tile-vertex";
    case native::Route::AttributeVertex:
        return k.batchStride          ? "vertex-batch"
               : k.attributeTransform ? "attribute-affine"
                                      : "attribute-vertex";
    case native::Route::Vertex:
        return "vertex";
    case native::Route::Mesh:
        return k.meshSelected  ? "mesh-selected"
               : k.meshSkin    ? "mesh-skin"
               : k.meshLinear  ? "mesh-linear"
               : k.meshCascade ? "mesh-cascade"
               : k.meshAffine  ? "mesh-affine"
                               : "mesh-position";
    case native::Route::MeshFallback:
        return "mesh-fallback";
    case native::Route::VertexFallback:
        return "vertex-fallback";
    case native::Route::Fallback:
        return "fallback";
    case native::Route::Invalid:
        return "invalid";
    case native::Route::OtherStage:
        return "other-stage";
    }
}
static constexpr char coverageHeader[] = "container\troute\tfirst_blocker\tstatic_counts\n";
static void writeCoverage(std::ostream &report, std::string_view container, const char *label,
                          native::Coverage &stats) {
    report << container << '\t' << label << '\t' << stats.rejection << '\t';
    for (auto w : stats.swizzles)
        ++stats.counts["swizzle." + std::to_string(w)];
    for (auto &[key, n] : stats.counts)
        report << key << '=' << n << ' ';
    report << '\n';
}
static int encountered(const fs::path &root, std::span<const uint32_t> roots) {
    std::set<std::string> ids;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.ends_with('\r'))
            line.pop_back();
        ids.insert(line);
    }
    if (std::cin.bad() || !std::cin.eof())
        throw std::runtime_error("cannot read container IDs");
    const char *audit = std::getenv("MARTINI_AUDIT");
    std::cout << coverageHeader;
    for (const auto &container : ids) {
        native::Coverage stats;
        if (container.size() != 64 || container.find_first_not_of("0123456789abcdef") != container.npos) {
            auto invalid = container;
            std::ranges::replace_if(invalid, [](unsigned char c) { return c < 32 || c >= 127; }, '?');
            stats.rejection = "input:invalid-id";
            writeCoverage(std::cout, invalid, "invalid", stats);
            continue;
        }
        const char *label;
        try {
            auto bytes = native::read(root / container.substr(0, 2) / (container + ".bin"));
            auto k = native::compile(bytes, roots, native::Reduction::Direct, &stats);
            label = routeLabel(k);
            if (stats.rejection.empty()) {
                if (k.route == native::Route::Invalid)
                    stats.rejection = "front:malformed-container";
                else if (k.route == native::Route::OtherStage || k.route == native::Route::Fallback)
                    stats.rejection = "front:unmatched-program";
            }
            // Only constant inputs can specialize lowering on the offline root values.
            if (audit && std::string_view(audit) == "1" &&
                std::ranges::any_of(stats.operations,
                                    [](const auto &r) { return std::string_view(r.name) == "constant"; }))
                stats.counts["audit.info.root-dependent"] = 1;
        } catch (const fs::filesystem_error &e) {
            bool missing = e.code() == std::errc::no_such_file_or_directory;
            label = missing ? "missing" : "error";
            stats.rejection = missing ? "read:missing-container" : "read:filesystem-error";
        } catch (const std::exception &e) {
            label = "error";
            stats.rejection = e.what();
            std::ranges::replace_if(
                stats.rejection, [](char c) { return c == '\t' || c == '\n' || c == '\r'; }, ' ');
        }
        writeCoverage(std::cout, container, label, stats);
    }
    return !std::cout.flush();
}
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 2 && argc != 3)
            throw std::runtime_error("usage: native-scan CONTAINERS [PREFIX|--coverage|--encountered]");
        // Fixed offline specialization. Only root constants, not table addresses.
        uint32_t roots[9] = {0, 0, 0, 0, 0, 16, 0, 0, 4};
        if (argc == 3 && std::string_view(argv[2]) == "--encountered")
            return encountered(argv[1], roots);
        auto device = MTLCreateSystemDefaultDevice();
        unsigned compiled = 0, fallback = 0, invalid = 0;
        unsigned pixels = 0, pixelFallback = 0, uniforms = 0, parity = 0, radial = 0, alpha = 0,
                 materials = 0, depths = 0, entities = 0, flowPixels = 0, flowVertices = 0;
        std::string verifiedFragment, verifiedVertices[2];
        bool verifiedMesh[2][5]{}, verifiedUniform[2]{}, verifiedEntity[2]{};
        unsigned vertices = 0, attributes = 0, tileVertices = 0, vertexFallback = 0, meshes = 0,
                 meshCandidates = 0;
        fs::create_directories(".build/native");
        bool census = argc == 3 && std::string_view(argv[2]) == "--coverage";
        std::ofstream report;
        std::map<std::string, unsigned> reasons;
        std::map<std::string, FallbackFeatures> features;
        if (census) {
            report.exceptions(std::ios::failbit | std::ios::badbit);
            report.open(".build/native/coverage.tsv");
            report << coverageHeader;
        }
        if (argc == 3 && !census)
            return one(device, argv[1], argv[2], roots);
        if (!device)
            throw std::runtime_error("no Metal device");
        for (const auto &entry : fs::recursive_directory_iterator(argv[1])) {
            @autoreleasepool {
                const auto &path = entry.path();
                if (path.extension() != ".bin" || !entry.is_regular_file())
                    continue;
                native::Coverage stats;
                auto k = native::compile(native::read(path), roots, native::Reduction::Direct,
                                         census ? &stats : nullptr);
                if (census && k.route != native::Route::OtherStage && k.route != native::Route::Invalid) {
                    auto blocks = stats.counts.find("blocks");
                    if (stats.counts.contains("graph_error") ||
                        (blocks != stats.counts.end() && stats.blocks.size() != blocks->second))
                        throw std::runtime_error("invalid control-flow transfer for " + path.stem().string());
                    if (k.route == native::Route::Fallback)
                        features["compute"].add(stats);
                    if (k.route == native::Route::PixelFallback)
                        features["pixel"].add(stats);
                    if (k.route == native::Route::MeshFallback)
                        features["mesh"].add(stats);
                    if (k.route == native::Route::VertexFallback)
                        features["vertex"].add(stats);
                    writeCoverage(report, path.stem().string(), routeLabel(k), stats);
                    if (k.route == native::Route::Fallback)
                        ++reasons[stats.rejection];
                }
                switch (k.route) {
                case native::Route::Mesh: {
                    unsigned variant = (k.meshSelected || k.meshPackedSkin) ? (k.meshLinear ? 4 : 3)
                                       : k.meshLinear                       ? 2
                                                                            : k.meshAffine;
                    if (!verifiedMesh[k.meshSkin][variant]) {
                        verifyGraphics(device, k);
                        verifiedMesh[k.meshSkin][variant] = true;
                    }
                    ++meshCandidates;
                    continue;
                }
                case native::Route::MeshFallback:
                    ++meshes;
                    continue;
                case native::Route::VertexFallback:
                    ++vertexFallback;
                    continue;
                case native::Route::TileVertex:
                    if (!tileVertices)
                        verifyGraphics(device, k);
                    ++tileVertices;
                    continue;
                case native::Route::AttributeVertex:
                    verifyGraphics(device, k);
                    ++attributes;
                    continue;
                case native::Route::Vertex:
                    if (verifiedVertices[k.fullscreenFar] != k.source) {
                        verifyGraphics(device, k);
                        verifiedVertices[k.fullscreenFar] = k.source;
                    }
                    ++vertices;
                    continue;
                case native::Route::PixelFallback:
                    ++pixelFallback;
                    continue;
                case native::Route::UniformFragment:
                    if (!verifiedUniform[k.glareZero]) {
                        verifyGraphics(device, k);
                        verifiedUniform[k.glareZero] = true;
                    }
                    ++uniforms;
                    continue;
                case native::Route::FlowVertex:
                    verifyGraphics(device, k);
                    ++flowVertices;
                    continue;
                case native::Route::FlowFragment:
                    verifyGraphics(device, k);
                    ++flowPixels;
                    continue;
                case native::Route::Material:
                    verifyGraphics(device, k);
                    ++materials;
                    continue;
                case native::Route::AlphaDepth:
                    ++alpha;
                    continue;
                case native::Route::Radial:
                    if (!radial)
                        verifyGraphics(device, k);
                    ++radial;
                    continue;
                case native::Route::EntityMask:
                    if (!verifiedEntity[k.entityDirect]) {
                        verifyGraphics(device, k);
                        verifiedEntity[k.entityDirect] = true;
                    }
                    ++entities;
                    continue;
                case native::Route::Parity:
                    if (!parity)
                        verifyGraphics(device, k);
                    ++parity;
                    continue;
                case native::Route::Depth:
                    if (!depths)
                        verifyGraphics(device, k);
                    ++depths;
                    continue;
                case native::Route::Fragment:
                    if (verifiedFragment != k.source) {
                        verifyGraphics(device, k);
                        verifiedFragment = k.source;
                    }
                    ++pixels;
                    continue;
                case native::Route::OtherStage:
                    continue;
                case native::Route::Fallback:
                    ++fallback;
                    continue;
                case native::Route::Invalid:
                    ++invalid;
                    continue;
                case native::Route::Metal:
                    break;
                }
                auto pipeline = native::compileMetal(device, k.source);
                if (k.eighthSize.step)
                    native::compileMetal(device, k.mipTail);
                printf("%.16s threads %ux%ux%u SIMD %zu in %u B out %u B per lane %s\n", path.stem().c_str(),
                       k.threads, k.rows, k.depth, size_t(pipeline.state.threadExecutionWidth), k.input.step,
                       k.output.step, pipeline.hit ? "archive hit" : "compiled");
                ++compiled;
            }
        }
        if (census) {
            report.close();
            for (auto &[stage, counts] : features)
                counts.print(stage);
            for (auto &[key, n] : reasons)
                printf("%u blocked at %s\n", n, key.c_str());
        }
        printf("%u position-only mesh candidates, %u mesh fallbacks\n", meshCandidates, meshes);
        printf("%u tile, %u fullscreen and %u attribute vertex candidates, %u vertex fallbacks\n",
               tileVertices, vertices, attributes, vertexFallback);
        printf("%u general flow vertex and %u general flow pixel candidates\n", flowVertices, flowPixels);
        printf("%u literal, %u material, %u uniform color, %u parity, %u conditional entity mask, %u "
               "conditional alpha, %u conditional "
               "radial and %u "
               "conditional depth "
               "candidates, %u pixel "
               "fallbacks\n",
               pixels, materials, uniforms, parity, entities, alpha, radial, depths, pixelFallback);
        printf("%u native compute candidates, %u compute fallbacks, %u invalid containers\n", compiled,
               fallback, invalid);
        unsigned candidates = flowVertices + flowPixels + tileVertices + compiled + pixels + uniforms +
                              parity + materials + entities + alpha + radial + vertices + attributes +
                              depths + meshCandidates;
        unsigned scanned = candidates + fallback + pixelFallback + vertexFallback + meshes;
        printf("%u/%u (%.2f%%) offline native candidates across supported stages\n", candidates, scanned,
               scanned ? 100.0 * candidates / scanned : 0.0);
        return invalid || !candidates;
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
