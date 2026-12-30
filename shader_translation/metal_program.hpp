#pragma once
#include "shader_translation/register_values.hpp"

#include <optional>
#include <string>
namespace martini::shader {
// A scalar descriptor offset is a path from a root constant or zero through
// integer arithmetic and uniform buffer reads. Keep 32-bit ISA wrapping.
struct DescriptorStep {
    enum Code { add, multiply, left, right, mask, combine, read } code;
    unsigned value, source = UINT32_MAX;
    bool operator==(const DescriptorStep&) const = default;
};
struct DescriptorPath {
    unsigned user = 128;
    std::vector<DescriptorStep> steps{};
    bool operator==(const DescriptorPath&) const = default;
    uint32_t evaluate(uint32_t initial, const auto& read) const {
        uint32_t v = initial;
        for (auto step : steps) {
            switch (step.code) {
            case DescriptorStep::add:
                v += step.value;
                break;
            case DescriptorStep::multiply:
                v *= step.value;
                break;
            case DescriptorStep::left:
                v <<= step.value & 31u;
                break;
            case DescriptorStep::right:
                v >>= step.value & 31u;
                break;
            case DescriptorStep::mask:
                v &= step.value;
                break;
            case DescriptorStep::combine:
                v |= step.value;
                break;
            case DescriptorStep::read:
                v = read(step.source, v + step.value);
                break;
            }
        }
        return v;
    }
};
struct BufferBinding {
    bool vertex;
    unsigned offset;
    unsigned slot = 0;
    bool direct = false;
    bool attribute = false;
    bool heap = false;
    DescriptorPath index{};
    bool samplerHeap = false;
    bool operator==(const BufferBinding&) const = default;
};
struct ImageBinding {
    static constexpr unsigned cube = 3, cubeArray = 8;
    BufferBinding origin;
    unsigned dimension;
    bool writable;
    bool sampled = false;
    bool comparison = false;
    bool atomic = false;
    bool wideAtomic = false;
    bool metadataOnly = false;
    bool byteOr = false;
    bool operator==(const ImageBinding&) const = default;
};
struct StaticSampler {
    unsigned filter;
    std::array<unsigned, 3> address;
    float bias;
    unsigned anisotropy, comparison, border;
    float minLod, maxLod;
    static StaticSampler fromWords(std::array<uint32_t, 4> words);
    unsigned hostFilter(bool anisoPointMip) const;
    bool operator==(const StaticSampler&) const = default;
};
struct SamplerIndex {
    unsigned offset;
    DescriptorPath index{};
    bool operator==(const SamplerIndex&) const = default;
};
// A single argument buffer of GPUResourceIDs in ascending guest loop order.
// Evaluate image.origin.index with the counter instead of a root as input.
struct LoopBinding {
    unsigned buffer;
    DescriptorPath first, end;
    bool sampler;
    ImageBinding image;
    std::optional<DescriptorPath> nextLimit{};
};
// A root-enabled counted loop reads one heap index per record. Buffer offsets
// and the record stride are bytes; word selects a 32-bit root constant.
struct TextureReach {
    unsigned slot, word, mask;
    BufferBinding count, records;
    unsigned stride, offset;
};
// indices[offset + i*stride] supplies a byte offset into records. The two
// record pointers there lead to texture indices at firstField/secondField.
struct TextureList {
    BufferBinding records, indices;
    unsigned stride, offset, firstField, secondField;
};
struct FixedRead {
    unsigned slot, entry, bytes;
    bool operator==(const FixedRead&) const = default;
};
// A buffer whose descriptor load lies on just one edge of a root bit test.
// A zero mask means the host must always bind the view.
struct BufferGuard {
    uint32_t mask = 0;
    bool nonzero = false;
    bool accepts(uint32_t word) const {
        return !mask || bool(word & mask) == nonzero;
    }
};
struct MetalProgram {
    // The encoder and generated MSL must agree on view and format representations.
    static constexpr bool packedBufferFormats = true, heightOneTextures = true;
    std::vector<BufferBinding> buffers;
    std::vector<BufferGuard> bufferGuards;
    std::vector<ImageBinding> images;
    std::vector<std::array<uint32_t, 4>> samplers;
    std::vector<SamplerIndex> samplerIndices;
    std::vector<LoopBinding> loopBindings;
    std::vector<RootParameter> constants;
    std::string source;
    // Only the in-memory fragment comparison carries a second implementation.
    std::string referenceSource;
    // In-memory verification programs never enter the translation cache.
    bool checksLightness = false;
    unsigned groupsPerDispatch = 1;
    uint16_t comparisonSamplers = 0;
    bool quadSampleMask = false;
    uint32_t attributes = 0, parameters = 0, targets = 0;
    // Access belongs to the slot, not the descriptor identity: a UAV may be
    // both loaded and stored through the same buffer argument.
    uint64_t formatted = 0, writableBuffers = 0;
    // Large compute layouts bind their views in program order through a
    // headerless array of 48-byte BufferEntry records at buffer(24).
    bool bufferTable = false;
    // Device-indexed views at buffer(29): a uint4 count header followed by
    // {GPU address, padding, uint4 range, uint4 descriptor} per heap slot.
    bool heapBuffers = false;
    bool heapBufferWrites = false;
    // Guest VA ranges in buffer(26): count in header.x, followed by sorted
    // {guest start, guest end (exclusive), GPU address} 64-bit triples.
    bool globalMemory = false;
    bool globalWrites = false;
    // Runtime sampler lookups use buffer(25): uint4 count header, then one
    // GPUResourceID per 16-byte guest descriptor and a final fallback slot.
    bool heapSamplers = false;
    // Guest-visible descriptor dwords, separate from Metal resource IDs.
    // Direct image words use one uint4 per image at buffer(23). For sampler
    // slots header.y at buffer(25) gives the byte offset to their uint4s.
    bool imageWords = false, samplerWords = false;
    // Runtime texture lookups share a GPUResourceID array in buffer(27).
    std::vector<ImageBinding> heapTextures;
    // A raw descriptor load can observe words even without a bound Metal texture.
    bool heapImageWords = false;
    std::optional<TextureReach> textureReach{};
    std::optional<TextureList> textureList{};
    // Undeclared live-in SGPR pairs: seed words n,n+1 in buffer(28) from
    // this command's inline root snapshot before applying declared roots.
    std::vector<uint8_t> memoryInputs;
    // The translated node operation says nothing about how many lanes reach it.
    enum class RayPath : uint8_t { none, emptyNode, synthetic, software };
    RayPath rayPath = RayPath::none;
    // Only for emitted hardware queries: slots 14+i and 18+i carry the
    // places buffer and the TLAS registered to the same guest SRV.
    std::vector<BufferBinding> querySources;
    const char* rayPathName() const noexcept {
        if (!querySources.empty()) {
            return "metal";
        }
        switch (rayPath) {
        case RayPath::emptyNode:
            return "empty_node";
        case RayPath::synthetic:
            return "synthetic";
        case RayPath::software:
            return "software";
        case RayPath::none:
            return nullptr;
        }
    }
    // Buffer 21 is the lock table, so only three TLAS slots coexist with it.
    bool atomicLocks = false;
    std::optional<std::vector<FixedRead>> fixedReads;
    bool typedUnchecked = false;
    // The frame interval is an inline word, not a write into the guest CBV.
    bool frameSeconds = false;
    bool needsRoots() const {
        return frameSeconds || !constants.empty() || !memoryInputs.empty();
    }
};
constexpr uint32_t quadMask(uint64_t samples) {
    uint32_t bits = 0;
    for (unsigned n = 0; n < 4; ++n) {
        bits |= ((samples >> (16 * n)) & 1u) << n;
    }
    return bits;
}
// Include the effective native translation options in persistent MSL cache keys.
uint64_t nativeOptionKey();
bool builderRuns();
void setImageAtomics64(bool supported);
bool locksWanted(std::string_view value, bool supported);
bool useAtomicLocks();
bool quadMaskEnabled();
bool earlyDepthEnabled();
// Shared by the two stages of an oversized mesh pipeline. Each entry is
// the width required by the actual pixel reads of a signature row.
using RasterWidths = std::array<unsigned, 32>;
MetalProgram computeProgram(const Program& stage, const RegisterValues& values,
                            const RasterWidths* link = nullptr);
// Optional per-command software BVH instrumentation. Each static instruction
// gets one row. The last row includes any excess sites. Distances use four
// buckets per exponent starting at 2^-10, with saturated end buckets.
struct BvhCounterLayout {
    static constexpr unsigned programs = 32, sites = 16, words = 128;
    static constexpr unsigned stride = sites * words, capacity = programs * stride;
    static constexpr unsigned histogram = 4, firstBucket = (127 - 10) << 2;
};
// Shader options are per translation: compiling B must not change A or other workers.
struct ComputeOptions {
    uint32_t additional = 0;
    std::optional<unsigned> rayCounters;
    bool builder = false;
    bool secondUnchecked = false;
    bool waveVotes = false;
    bool waveRegions = false;
    // The pipeline must validate the full shader digest before enabling this
    // operation. The local matcher checks execution and binding variants.
    bool tileLightness = false;
    bool verifyLightness = false;
};
MetalProgram computeProgram(const Program& stage, const RegisterValues& values,
                            const RasterWidths* link, ComputeOptions options);
enum class PixelFlow { configured, original, reduced };
MetalProgram metalProgram(Program::Stage stage, const RegisterValues& values,
                          std::span<const RootParameter> roots = {}, uint32_t pixelAddress = 0,
                          std::span<const VertexAttribute> attributes = {},
                          std::span<const PixelInput> pixels = {}, uint32_t depthControl = 0,
                          bool enableEarlyDepth = false, bool quadMask = quadMaskEnabled(),
                          std::span<const ParameterOutput> outputs = {},
                          RasterWidths* link = nullptr, Bytes code = {},
                          std::optional<uint32_t> frameSecondsAt = {},
                          PixelFlow pixelFlow = PixelFlow::configured);
} // namespace martini::shader
