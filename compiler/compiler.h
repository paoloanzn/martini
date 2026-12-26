#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace native {
// Fragment is a pixel-stage function, never a compute pipeline. Requires one
// single-sample R32Float (red only) or RGBA32Float (all channels), blending off,
// no depth or stencil attachment. Unknown state must retain WinMac.
enum class Route {
    Invalid,
    OtherStage,
    Fallback,
    Metal,
    PixelFallback,
    Fragment,
    VertexFallback,
    Vertex,
    MeshFallback,
    Mesh,
    Depth,
    UniformFragment,
    Parity,
    Radial,
    AttributeVertex,
    TileVertex,
    AlphaDepth,
    Material,
    EntityMask,
    FlowFragment,
    FlowVertex
};
// One non-aliasing linear buffer per role, bound at offset zero. Table
// offsets are in bytes; step is the number of bytes reserved per grid lane.
struct Binding {
    unsigned table, offset, step;
    bool operator==(const Binding &) const = default;
};
enum class Reduction { Direct, SIMD, Group, Tiled, Tiled8, Packed };
struct ClearPass;
struct MipView {
    unsigned selected = 0, base = 0, count = 0, width = 0, height = 0;
};
struct CopyView {
    uint64_t allocation; // Stable backing identity, not a view handle.
    size_t offset, bytes, allocationBytes;
    bool identityRGBA16Uint;
};
// Position-only triangle mesh draw. The spans are the frozen contents of the
// original views, in Metal binding order; view includes the 352-byte prefix.
struct MeshDraw {
    unsigned groups = 0;
    uint32_t root = 0;
    bool directGrid = false, verifiedBindings = false, immutable = false;
    bool depthOnly = false, noFragment = false, matchingRaster = false, preciseMath = false;
    bool verifiedAlphaLink =
        false; // Compatible root and UV linkage, finite center UVs, no capture, late unobserved sampling.
    bool unobservedParameters = false; // No capture, parameter consumers or observable attribute reads.
};
struct MeshRemap {
    unsigned heapRoot = 0, descriptorOffset = 0;
    size_t heapBytes = 0;
    bool identityR32Uint = false;
    std::span<const uint32_t> words{};
};
struct MeshSelection {
    std::span<const uint32_t> objectIDs{}, visibility{};
};
struct SkinBindings {
    std::span<const float> palette{}; // Three float4 rows per bone.
    std::span<const uint32_t> base{};
    std::span<const uint32_t> overrides{}; // Indexed by object key; UINT32_MAX means base[12].
    bool exactReciprocal = false;          // Original rcp_iflag of the meshlet count is correctly rounded.
};
// A flow binding occupies one Metal buffer slot, in first-use order. The
// offset in Binding is the original descriptor-table offset, not a byte bias.
struct FlowBinding {
    Binding binding;
    bool write, typed;
    uint32_t minimumBytes;
    // Raw store proof: lane x owns [x * laneStride, (x + 1) * laneStride).
    // A zero stride means unproven. laneLimit is an exclusive upper bound.
    uint32_t laneStride = 0, laneLimit = UINT32_MAX;
};
struct FlowView {
    uint64_t allocation; // Stable backing identity, not a view handle.
    size_t bytes;
    bool identityR32Uint;
    size_t offset = 0; // Byte offset of the view in that allocation.
};
struct FlowTexture {
    uint64_t allocation;
    unsigned width, height;
    bool identityR32Uint, singleLevel2D;
};
struct FlowDispatch {
    std::array<unsigned, 3> groups{}, threads{};
    bool verifiedDescriptors = false, immutableInputs = false;
    // Proof for this exact grid: all effective addresses are aligned, in the
    // corresponding view, without wrap, and no two lanes write the same word.
    bool boundedAddresses = false, exclusiveWrites = false;
    bool verifiedFP32 = false; // RNE, normal or signed zero throughout and all conversions in range.
    bool terminates = false;   // Independent proof for this dispatch, required for cyclic control flow.
};
struct FlowSample {
    uint64_t allocation;
    unsigned width, height;
    bool identityRGBA32Float, singleLevel2D;
    bool exactCenters; // Every final XY is an in-bounds texel center with bit-exact filtering.
};
struct FlowRaster {
    bool singleSample = false, fullWrites = false, noBlend = false, noDepthStencil = false,
         noAlphaOverrides = false;
    bool unobserved = false, verifiedViews = false, verifiedLink = false, verifiedFP32 = false;
    std::span<const unsigned> colorWidths{}; // distinct float32 attachments in MRT order
    std::span<const FlowSample> samples{};   // in flowTextures order
};
struct FlowFetch {
    unsigned first = 0, count = 0, stride = 0;    // bytes; interleaved buffer at Metal slot 30
    std::array<unsigned, 32> offsets{}, widths{}; // byte offset and float component count by attribute
    FlowView stream{};
    bool pureFloatFetch = false, singleInstance = false, nonIndexed = false, immutable = false;
    bool noCapture = false, verifiedViews = false, verifiedLink = false, verifiedFP32 = false;
};
struct Kernel {
    Route route;
    std::vector<FlowBinding> flow{}, flowTextures{};
    bool flowLoop = false, flowFP32 = false;
    std::vector<unsigned> flowColors{};
    // Generic rows mapped to [[user(locnN)]], low four bits are channels.
    std::array<unsigned, 32> flowInputs{};
    uint32_t flowFlat = 0;
    std::array<unsigned, 32> flowOutputs{}; // Generic channel masks; position always XYZW.
    bool acceptsVertex(const FlowFetch &fetch, std::span<const FlowView> views) const;
    bool acceptsFragment(const FlowRaster &raster, std::span<const FlowView> views) const;
    bool acceptsFlow(const FlowDispatch &dispatch, std::span<const FlowView> views,
                     std::span<const FlowTexture> textures = {}) const;
    // Direct 1D store-only dispatch. verifiedDescriptors certifies frozen roots,
    // resident raw views and aligned allocation bases. Supply exact view offsets
    // and lengths in flow slot order; no caller-supplied address proof is used.
    bool acceptsRawFlow(FlowDispatch dispatch, std::span<const FlowView> views) const;
    bool isFlow() const { return route == Route::Metal && (!flow.empty() || !flowTextures.empty()); }
    Binding meshlets{}, meshObject{}, meshView{}, meshOrigin{};
    Binding meshPalette{}, meshBoneBase{}, meshOverrides{};
    bool meshPackedSkin = false;
    Binding meshObjectIDs{}, meshVisibility{};
    bool meshSelected = false;
    bool meshSkin = false;
    bool meshAffine = false, meshCascade = false, meshLinear = false, meshNoUV = false;
    // For remapped meshes bind the bit-28 view at ((root >> 6) & 0x1ffff0) words at slot 4.
    // Packed skin ignores bit 28: slots 4-8 are palette, base, IDs, visibility and overrides;
    // slot 9 is the optional linear origin.
    std::string meshIndirectSource{};
    unsigned meshVertexRoot = 0, meshConstantRoot = 0;
    // Zero rejects the draw. Dispatch the returned width, never fewer threads.
    unsigned meshThreads(const MeshDraw &draw, std::span<const uint32_t> geometry,
                         std::span<const uint32_t> vertices, std::span<const float> object,
                         std::span<const float> view, MeshRemap remap = {},
                         std::span<const uint32_t> origin = {}, SkinBindings skin = {},
                         MeshSelection selection = {}) const;
    // Depth is a candidate only. Bindings describe the original immutable
    // SRV spans required by canLinkDepth, not Metal arguments.
    Binding depthFrame{}, depthThreshold{};
    Binding entityID{}, entityFlags{};
    bool entityDirect = false;
    unsigned colorWords = 0;
    std::array<uint32_t, 4> colorBits{}; // Exact R32Float or RGBA32Float bits.
    std::array<unsigned, 4> attributeWidths{};
    unsigned tileType = 0;
    unsigned batchRow = 0, batchStride = 0;
    bool batchNormalized = false;
    unsigned positionWords = 0, positionRow = 0, attributeTransform = 0, matrixWord = 0;
    // Alpha depth is a conditional, fragment-free plan. The offset word
    // addresses alphaIndices; the texture/sampler heaps follow it in order.
    unsigned alphaIndexWord = 0;
    unsigned alphaGuard = 0; // ABI values in alpha_extra::Guard; zero is the original scale/cutoff plan.
    Binding alphaFactor{};
    Binding alphaIndices{}, alphaScale{}, alphaThreshold{}, alphaSampler{}, alphaTextures{};
    // A skip-only proof on an otherwise unsupported pixel program.
    bool parityReject = false;
    bool glareZero = false;
    bool canSkipParity(std::span<const uint32_t> params, bool immutableIdentitySrv,
                       bool noExternalEffects) const;
    bool radialBypass = false;  // Require a uniform branch around all dynamic sampling.
    bool fullscreenUV2 = false; // Row 1 is clip position, row 2 is UV.
    bool rasterMaterial = false;
    unsigned materialHeap = 0;
    unsigned materialCount = 0;
    std::array<unsigned, 5> materialOffsets{};
    bool fullscreenUV = false;  // Original Generic row 1 is (U,V,0,1).
    bool fullscreenFar = false; // Position.Z is 1 instead of 0 for fullscreen vertices.
    unsigned threads = 0, rows = 1, depth = 1;
    // D16 copies use view-relative eight-byte elements and frozen CBV words.
    unsigned d16Copy = 0;
    // Live typed views, with the original CBV evaluated by the GPU at dispatch.
    std::string_view typedCopySource() const;
    bool acceptsCopy(unsigned groupsX, unsigned groupsY, CopyView src, CopyView dst,
                     std::span<const uint32_t> params) const;
    // Guarded packed zero store. Resolve output from the same frozen roots.
    // Bind the verified resident identity RGBA16Uint texture buffer at texture(0)
    // (no shadow or stand-in). The returned {firstElement, activeLanes} at
    // buffer(2) is relative to that view. Direct 64x1x1 groups only.
    unsigned d16ZeroRoot = 0;
    std::optional<std::array<uint32_t, 2>> d16ZeroRange(std::array<unsigned, 3> groups, CopyView dst,
                                                        std::span<const uint32_t> roots) const;
    // RGBA16Uint or center-sampled RGBA8Unorm: source components 0..3, or 4 for constant zero.
    bool image = false;
    // Immutable identity R32Uint tile list at buffer(0), disjoint from
    // RGBA32Float texture(1) and optional base in params[6] at buffer(2).
    // Original grid (groups,1,1); dispatch 16x16 Metal threads per group.
    bool tileFill = false;
    uint32_t tileBits = 0;
    bool acceptsTiles(unsigned width, unsigned height, unsigned baseMip, size_t groups,
                      std::span<const uint32_t> indices, std::span<const uint32_t> params) const;
    std::optional<double> tileClear(unsigned width, unsigned height, unsigned baseMip, size_t groups,
                                    std::span<const uint32_t> indices, std::span<const uint32_t> params,
                                    const ClearPass &pass) const;
    bool acceptsZeroClear(unsigned width, unsigned height, const ClearPass &pass) const;
    // One Xbox group, one output row. R32Uint views, width == threads.
    // Direct launches one group of that width. Parallel modes require
    // SIMD32. SIMD and Group use one group per column: exactly 32 threads
    // (SIMD) or a multiple of 32 up to 1024 (Group). Tiled uses ceil(width/4)
    // full groups, each a multiple of 32 threads up to 1024.
    // Tiled8 uses ceil(width/8) full groups of exactly 512 threads.
    bool columns = false;
    unsigned countWord = 0;
    bool acceptsColumns(unsigned width, unsigned height, std::span<const uint32_t> params) const;
    bool sampled = false, array = false;
    // Non-aliasing mip pair (textures 1 and 2), R32Float for one sampled
    // channel or RGBA32Float for 2..4 sampled channels. Immutable Q10
    // input snapshot; dispatch one thread per 2x2 quad, not per pixel.
    Binding halfSize{}, quarterSize{}, eighthSize{};
    // Mandatory second dispatch for four levels: read slot 3, write slot 4
    // over the eighth-size grid after synchronizing the quarter output.
    std::string mipTail{};
    // Third output at texture(3): SIMD32, full mipGroup() groups over the half grid.
    std::array<unsigned, 2> mipGroup() const;
    // Bind the entire source texture. Width, height and texels describe
    // the selected level, not the base level, when sourceMip is nonzero.
    unsigned mipChannels = 0, sourceMip = 0;
    bool acceptsMip(unsigned w, unsigned h, std::span<const uint32_t> params, std::span<const float> texels,
                    unsigned layers = 1, unsigned simdWidth = 0, MipView view = {}) const;
    unsigned reciprocalX = 0, reciprocalY = 0, lod = UINT32_MAX;
    // Matched one-mip RGBA8Unorm views, no swizzle or aliasing. Check
    // immutable parameter snapshot before using the center specialization.
    bool acceptsCenters(unsigned width, unsigned height, unsigned layers,
                        std::span<const uint32_t> params) const;
    std::array<unsigned, 4> channels{};
    Binding input{}, output{};
    // Two independent same-pixel transforms: texture slots 0->1 and 2->3.
    // Equal-sized RGBA16Uint views backed by disjoint allocations. Pass the
    // backing allocation IDs in texture slot order (zero for unbound inputs),
    // never IDs of views that might alias the same underlying allocation.
    Binding imageInput2{}, imageOutput2{};
    std::array<unsigned, 4> channels2{};
    bool acceptsImagePair(unsigned width, unsigned height, std::array<uint64_t, 4> allocations) const;
    // Fixed stores in a single thread, no inputs. Separate, non-aliasing
    // raw buffers at indices 1 and 3, in order of first use.
    Binding secondOutput{};
    bool acceptsPair(size_t firstBytes, size_t secondBytes) const;
    // Immutable scalar reads at buffer(2), or fragment buffer(0) for UniformFragment. step is total required
    // bytes.
    Binding uniform{};
    // A nonzero size denotes a single atomic target, not a lane array.
    unsigned atomicBytes = 0;
    // Packed atomic sum: 16-byte aligned input, original lanes multiple of
    // 256. Launch lanes/4 threads in groups of 64, SIMD32 only.
    bool packed = false;
    // Frozen non-aliasing index/value pairs. Caller must keep this exact
    // snapshot immutable until GPU completion. Ordinary accepts rejects it.
    bool scatter = false;
    // Dispatch exactly one thread. For images this only clears texel (0,0).
    // Formatted buffer reads require an identity R32Uint view of the same bytes.
    bool single = false, r32Input = false;
    // Exactly one original group. Only local lane zero writes; output.step
    // is the full fixed span, not a byte stride per dispatched thread.
    bool initializer = false;
    // Typed XYZW stores require an identity R32Uint UAV. Only X is written.
    bool r32Output = false;
    bool acceptsScatter(size_t lanes, std::span<const uint32_t> pairs, size_t outBytes,
                        size_t paramBytes) const;
    bool guarded = false;
    unsigned limitX = 0, limitY = 0;
    // Alternative for large 32-byte records. The widened store reads and
    // rewrites the fourth word. It requires exclusive, initialized storage.
    std::string preservedSource{};
    bool acceptsPreserved(size_t lanes, size_t inBytes, size_t outBytes, uint64_t address,
                          bool exclusiveReadWrite) const;
    // Optional raw fill for clamped indirect grids (<= 2^20 total groups).
    // Bind the original view at buffer(1), with the direct store's alignment.
    // Require whole records: buffer(2) is uint(viewBytes / output.step), not
    // allocation capacity. A partial trailing record requires fallback.
    std::string indirectSource{};
    std::string source{};
    // Optional acyclic compute Flow variant: same slots (up to 7 buffers, 8 textures).
    // When buffers are present, bind their exact uint byte lengths in flow order at
    // buffer(7). Bind word-aligned, resident view bases, not allocation bases.
    // Bounds checks do not prove descriptor identity, FP32 safety or race freedom;
    // the original grid, immutable inputs and disjoint, exclusive outputs still apply.
    std::string boundedSource{};
    bool accepts(size_t lanes, size_t inBytes, size_t outBytes, size_t uniformBytes = 0,
                 bool identityR32Output = false) const;
};
// Only position is retained. Link to the input-free fragment contract above,
// no stream capture, no culling, one nonindexed triangle with vertex IDs 0..2.
struct FullscreenDraw {
    unsigned firstVertex = 0, vertexCount = 0, samples = 0;
    bool nonIndexedTriangle = false, noCull = false, noCapture = false;
    bool onlyR32Float = false, redOnly = false, noBlend = false, noDepthStencil = false;
    bool onlyRGBA32Float = false, rgbaWrites = false;
};
struct TileDraw {
    FullscreenDraw raster;
    unsigned firstInstance = 0, instances = 0;
    bool verifiedBindings = false, preciseMath = false;
    // Certify exact binary32 dimension reciprocals and correctly rounded rcp_iflag(6).
    bool exactReciprocals = false;
};
std::optional<unsigned> tileVertexBase(const Kernel &vertex, const Kernel &fragment, const TileDraw &draw,
                                       std::span<const uint32_t> dims, std::span<const uint32_t> divisor,
                                       std::span<const uint32_t> origins);
// One interleaved stream starting at buffer(0), offsets and stride in bytes.
// verifiedFloatFetch certifies that the external fetch is pure per-vertex
// float32, identity row/channel mapping, no indexing or instance adjustment.
struct AttributeDraw {
    FullscreenDraw raster;
    unsigned stride = 0;
    std::array<unsigned, 4> offsets{}, widths{};
    bool verifiedFloatFetch = false, singleInstance = false, immutable = false, preciseMath = false;
    bool verifiedCBV = false;     // Exact immutable view at vertex.uniform through GPU completion.
    bool linearFloat4CBV = false; // Indexed CBV addresses linear 16-byte elements.
    bool verifiedBatchFetch =
        false; // Same-vertex float32 XY and an exact byte selector, no instance adjustment.
};
// Upload the returned XY stream at slot zero, starting the Metal draw at vertex zero.
std::optional<std::vector<std::array<float, 2>>> batchPositions(const Kernel &vertex, const Kernel &fragment,
                                                                const AttributeDraw &draw,
                                                                std::span<const float> stream,
                                                                std::span<const float> params);
// Upload this exact uint2 at vertex buffer(1) and keep the stream immutable.
std::optional<std::array<uint32_t, 2>> attributeLayout(const Kernel &vertex, const Kernel &fragment,
                                                       const AttributeDraw &draw,
                                                       std::span<const float> stream,
                                                       std::span<const float> params = {});
bool canLinkFullscreen(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw);
// Supply a frozen copy of the exact bound CBV. Bind its first four words
// unchanged at fragment buffer(0) until GPU completion.
bool canLinkUniform(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw,
                    std::span<const uint32_t> params);
// All views matching the full viewport, one level, identity RGBA32Float,
// positive zero or finite normal values. Verify the original heap, UV center
// mapping and point-wrap sampler. Bind resolved textures in MRT order.
struct MaterialDraw {
    unsigned width = 0, height = 0, firstVertex = 0, vertexCount = 0;
    size_t textureHeapBytes = 0;
    bool nonIndexedTriangle = false, unitViewport = false, noCull = false, noCapture = false,
         singleSampleRGBA32 = false, fullWrites = false, noBlend = false, noDepthStencil = false,
         noAlphaToOne = false, verifiedPointViews = false, immutable = false;
    bool blitCompatible = false; // All textures support exact full-surface copies.
};
struct MaterialSlot {
    uint32_t index;
    uint64_t source, target;
}; // backing allocation IDs
bool canLinkMaterial(const Kernel &vertex, const Kernel &fragment, const MaterialDraw &draw,
                     std::span<const uint32_t> params, std::span<const MaterialSlot> slots);
// Only the measured three-attachment layouts without an alpha overwrite.
bool canBlitMaterial(const Kernel &vertex, const Kernel &fragment, const MaterialDraw &draw,
                     std::span<const uint32_t> params, std::span<const MaterialSlot> slots,
                     const ClearPass &pass);
// The five image extents are the original views in table 8 order
// +1856 RGBA8Unorm, +1760 R8Unorm, +1792 R32Float, +1472/+1888 R32Uint.
struct EntityBindings {
    std::span<const uint32_t> ids{}, flags{}, indices{}, records{}, dimensions{};
    std::array<std::array<unsigned, 2>, 5> extents{};
    bool verifiedViews = false, immutable = false, disjoint = false, depthAllZero = false;
    // Direct only: normal finite or zero depth; original BA conversion recovers the raw bytes.
    bool safeDepth = false, exactBA = false;
};
struct EntityDraw {
    unsigned width = 0, height = 0, firstVertex = 0, vertexCount = 0;
    bool nonIndexedTriangle = false, noCull = false, unobserved = false, unitViewport = false,
         singleSampleRGBA32RG32 = false, fullWrites = false, noBlend = false, noDepthStencil = false,
         noAlphaOverrides = false, preciseMath = false;
};
// Bind returned {RGBA bytes, RG bytes, mask width, mask height} at fragment
// buffer(0) and the two frozen R32Uint masks at textures 0 and 1.
std::optional<std::array<uint32_t, 4>> entityMask(const Kernel &vertex, const Kernel &fragment,
                                                  const EntityDraw &draw, const EntityBindings &bindings);
// Direct path: first four words as above followed by ID, flags, record byte 6, zero.
// Also bind raw RGBA8Uint BA, R8Unorm exclusion and R32Float depth at textures 2–4.
std::optional<std::array<uint32_t, 8>> directEntityMask(const Kernel &vertex, const Kernel &fragment,
                                                        const EntityDraw &draw,
                                                        const EntityBindings &bindings);
// Two distinct RGBA32Float targets; raster XY must address the same pixels
// as the original draw. No target may alias the immutable SRV snapshot.
struct ParityDraw {
    unsigned width = 0, height = 0, firstVertex = 0, vertexCount = 0;
    bool nonIndexedTriangle = false, noCull = false, noCapture = false, singleSampleRGBA32Pair = false;
    bool fullWrites = false, noBlend = false, noDepthStencil = false, noAlphaToOne = false,
         matchingPixelCenters = false;
};
// Bind only the returned word at fragment buffer(0). A zero mask is valid.
std::optional<uint32_t> parityMask(const Kernel &vertex, const Kernel &fragment, const ParityDraw &draw,
                                   std::span<const uint32_t> params);
// Both targets must be exclusive. Clear all channels to zero at slot 0 and one at slot 1.
bool canClearParity(const Kernel &vertex, const Kernel &fragment, const ParityDraw &draw,
                    std::span<const uint32_t> params, const ClearPass &pass);
// Finite viewport-bounded position XY, matching rasterization, no stencil,
// no early tests. Keep the original depth comparison and write state.
struct DepthDraw {
    unsigned width = 0, height = 0, firstVertex = 0, vertexCount = 0;
    bool nonIndexedFullscreen = false, noCull = false, noCapture = false, singleSampleDepth32Only = false;
    bool noBias = false, lateTests = false, immutableInputs = false;
    // Additional facts required to substitute an unconditional depth clear.
    bool alwaysCompare = false, depthWrites = false, noDepthBounds = false, unitDepthRange = false;
    bool unobservedFragment = false; // No queries or counters observing fragment execution.
    bool unitViewport = false;       // Origin (0,0), size width x height, ordinary pixel centers.
};
// All bindings describe the original frozen draw. verifiedDescriptors
// certifies table/heap provenance and bounds, including the resolved texture
// index. Require resident 2D RGBA8Unorm, identity alpha throughout all mips,
// ordinary noncomparison filtering with nonnegative border, no feedback.
struct AlphaBindings {
    unsigned indexOffset = 0, textureIndex = 0;
    size_t textureHeapBytes = 0, samplerHeapBytes = 0;
    std::span<const uint32_t> indices{}, scale{}, threshold{};
    bool residentRGBA8 = false, standardSampler = false, verifiedDescriptors = false, unaliased = false;
    std::span<const uint32_t> factor{};
    float minimumSampledAlpha = 0; // Proven bound including filtering, LODs, border and rounding.
    bool verifiedRow2W = false, arrayLayerZero = false; // Linked perspective W in [0,1]; verified array view.
};
// Success: use the original vertex alone with unchanged depth state.
bool canLinkAlpha(const Kernel &vertex, const Kernel &alpha, const DepthDraw &draw, const AlphaBindings &b);
unsigned meshAlphaThreads(const Kernel &mesh, const Kernel &alpha, MeshDraw draw,
                          std::span<const uint32_t> geometry, std::span<const uint32_t> vertices,
                          std::span<const float> object, std::span<const float> view,
                          const AlphaBindings &bindings);
enum class RadialPlan { Fallback, Fragment, VertexOnly, Clear };
// VertexOnly uses fullscreenSource(true) without a fragment function.
// Clear always writes 1, including for near-plane vertices.
std::string fullscreenSource(bool far);
RadialPlan radialPlan(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw, const ClearPass &pass,
                      std::span<const uint32_t> params);
bool canLinkRadial(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw,
                   std::span<const uint32_t> params);
bool canLinkDepth(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw,
                  std::span<const uint32_t> frame, std::span<const uint32_t> threshold);
std::optional<double> depthClear(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw,
                                 const ClearPass &pass, std::span<const uint32_t> frame,
                                 std::span<const uint32_t> threshold);
// A standalone stored pass over a single exclusive target. No visibility
// queries, counters, side effects or other observers of the draw itself.
struct ClearPass {
    bool fullViewport = false, fullScissor = false, fullRenderArea = false;
    bool solidRasterization = false, unconditionalCoverage = false, onlyDraw = false;
    bool unobserved = false, exclusiveTarget = false, store = false;
    bool singleLayer = false, noAlphaToOne = false;
    bool renderableRGBA16Uint = false, renderableRGBA32Float = false;
    // Original compute grid in threads, not the texture or group size.
    std::array<unsigned, 3> grid{};
    bool fullOverwrite() const;
};
// On success widen each colorBits channel from binary32 to binary64 for
// MTLClearColor. The IR only admits positive zero or finite normal values.
bool canClearFullscreen(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw,
                        const ClearPass &pass);
// Never use a uniform fragment's static colorBits. Return the exact Metal
// clear components from this draw's validated CBV snapshot, or no clear.
std::optional<std::array<double, 4>> uniformClear(const Kernel &vertex, const Kernel &fragment,
                                                  const FullscreenDraw &draw, const ClearPass &pass,
                                                  std::span<const uint32_t> params);
// Closed offline graph: one distinct allocation per nonzero ID. Only
// whole, single-level RGBA16Uint textures. No views, external aliases or
// unlisted commands. A transient has no external readers or initial state.
struct ImageResource {
    uint64_t id;
    unsigned width, height;
    bool transient = false;
};
struct ImagePass {
    const Kernel *kernel;   // null with zero IDs denotes a barrier
    uint64_t input, output; // input zero for a clear
};
// Replace adjacent producer and consumer with one dispatch using the
// producer input and consumer output, or return Fallback without edits.
Kernel fuseImagePasses(std::span<const ImageResource> resources, std::span<const ImagePass> passes,
                       size_t producer);
std::vector<uint8_t> read(const std::filesystem::path &path);
// Independent scalar execution over exported SSA, only for one-lane fixtures.
bool interpretSingle(std::span<const uint8_t> container, std::span<const uint32_t> constants,
                     std::span<const uint32_t> input, std::span<const uint32_t> params,
                     std::span<uint32_t> output);
// WinMac register effects, including implicit operands. Scalar dwords
// 0..127, vector dwords 256..511, SCC 512. Value zero is a valid SSA ID.
struct RegisterValue {
    uint32_t reg, value;
};
// WinMac's per-lane decision DAG. Nodes 0 and 1 are false and true;
// UINT32_MAX means unavailable, never permission to execute unguarded.
struct Condition {
    enum class Atom { Lane, Uniform, Phi, Quad, Opaque, Constant } atom;
    uint64_t argument; // SSA ID, or all 64 bits for a constant lane mask
    uint32_t low, high;
    bool uniform;
};
struct Instruction {
    uint32_t opcode;
    std::vector<RegisterValue> reads, writes;
    uint32_t guard = UINT32_MAX;
};
struct Join {
    RegisterValue result;
    std::vector<uint32_t> incoming;
};
struct Block {
    std::vector<Instruction> instructions;
    bool indirect = false;
    uint32_t branch = UINT32_MAX; // true selects successors[0]
    std::vector<uint32_t> successors, predecessors;
    std::vector<Join> joins;
};
// compiler/frontend.rs: only POD crosses the ABI; all storage is caller-owned.
struct Record {
    char name[32];
    uint32_t dst[4];
    uint64_t src[6];
    uint32_t width, table, offset, stride, displacement;
    uint32_t block, index; // UINT32_MAX for the compute header and synthetic inputs
    uint32_t packedXY;     // A16 image store: both coordinates in src[0]
};
// Lowerable operations refer to their original instruction sites. The graph
// also retains instructions folded into bindings and unsupported programs.
struct ShaderIR {
    std::vector<Record> operations;
    std::vector<Condition> conditions;
    std::vector<RegisterValue> inputs;
    std::vector<std::string> opcodes;
    std::vector<Block> blocks;
    bool validSSA() const;
    bool validSites() const;
};
struct Coverage : ShaderIR {
    std::map<std::string, size_t> counts;
    std::string rejection;
    std::vector<uint16_t> swizzles;
};
Kernel compile(std::span<const uint8_t> container, std::span<const uint32_t> constants,
               Reduction mode = Reduction::Direct, Coverage *coverage = nullptr);
} // namespace native
