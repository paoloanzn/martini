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
struct MetalProgram {
    std::vector<BufferBinding> buffers;
    std::vector<ImageBinding> images;
    std::vector<std::array<uint32_t, 4>> samplers;
    std::vector<SamplerIndex> samplerIndices;
    std::vector<LoopBinding> loopBindings;
    std::vector<RootParameter> constants;
    std::string source;
    unsigned groupsPerDispatch = 1;
    uint16_t comparisonSamplers = 0;
    bool quadSampleMask = false;
    uint32_t attributes = 0, parameters = 0, targets = 0, formatted = 0;
};
constexpr uint32_t quadMask(uint64_t samples) {
    uint32_t bits = 0;
    for (unsigned n = 0; n < 4; ++n) {
        bits |= ((samples >> (16 * n)) & 1u) << n;
    }
    return bits;
}
bool quadMaskEnabled();
bool earlyDepthEnabled();
MetalProgram computeProgram(const Program& stage, const RegisterValues& values);
MetalProgram metalProgram(Program::Stage stage, const RegisterValues& values,
                          std::span<const RootParameter> roots = {}, uint32_t pixelAddress = 0,
                          std::span<const VertexAttribute> attributes = {},
                          std::span<const PixelInput> pixels = {}, uint32_t depthControl = 0,
                          bool enableEarlyDepth = false, bool quadMask = quadMaskEnabled());
} // namespace martini::shader
