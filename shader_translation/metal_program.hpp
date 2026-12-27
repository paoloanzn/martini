#pragma once
#include "shader_translation/register_values.hpp"

#include <string>
namespace martini::shader {
struct BufferBinding {
    bool vertex;
    unsigned offset;
    unsigned slot = 0;
    bool direct = false;
    bool attribute = false;
    bool heap = false;
    unsigned user = 128, shift = 0;
    unsigned source = UINT32_MAX, byteOffset = 0, mask = UINT32_MAX;
    bool samplerHeap = false;
    bool operator==(const BufferBinding&) const = default;
};
struct ImageBinding {
    BufferBinding origin;
    unsigned dimension;
    bool writable;
    bool sampled = false;
    bool operator==(const ImageBinding&) const = default;
};
struct SamplerIndex {
    unsigned offset, user, shift;
    unsigned source = UINT32_MAX, byteOffset = 0, mask = UINT32_MAX;
    bool operator==(const SamplerIndex&) const = default;
};
struct MetalProgram {
    std::vector<BufferBinding> buffers;
    std::vector<ImageBinding> images;
    std::vector<std::array<uint32_t, 4>> samplers;
    std::vector<SamplerIndex> samplerIndices;
    std::vector<RootParameter> constants;
    std::string source;
    unsigned groupsPerDispatch = 1;
    uint32_t attributes = 0, parameters = 0, targets = 0, formatted = 0;
};
MetalProgram computeProgram(const Program& stage, const RegisterValues& values);
MetalProgram metalProgram(Program::Stage stage, const RegisterValues& values,
                          std::span<const RootParameter> roots = {}, uint32_t pixelAddress = 0,
                          std::span<const VertexAttribute> attributes = {},
                          std::span<const PixelInput> pixels = {});
} // namespace martini::shader
