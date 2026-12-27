#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace martini::shader {
using Bytes = std::span<const uint8_t>;
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Part {
    std::string_view tag;
    Bytes data;
    size_t offset = 0;
};
// Views borrow the original immutable buffer, including the FourCC bytes.
struct Container {
    std::array<uint8_t, 16> digest;
    uint16_t major, minor;
    std::vector<Part> parts;
    static Container parse(Bytes data);
    const Part* part(std::string_view tag) const;
    std::optional<std::array<uint32_t, 3>> threads() const;
};
std::vector<uint8_t> build(std::span<const Part> parts);
struct RootParameter {
    uint32_t type, offset, words, base;
    uint8_t user, slot;
};
struct UsedResource {
    uint8_t kind, type;
    uint32_t offset, base, stride;
    uint8_t words, user, slot;
};
using HalfSlots = std::array<uint8_t, 8>;
struct PixelInput {
    uint8_t row, mask, index, flags;
    HalfSlots halves{};
};
struct VertexAttribute {
    uint8_t usage, row, mask, vgpr;
};
struct ParameterOutput {
    uint8_t usage, row, target, flags;
    HalfSlots halves{};
};
struct MeshLimits {
    uint16_t threads = 0, vertices = 0, primitives = 0;
    uint8_t topology = 0;
    uint32_t clip = 0, localBytes = 0, stride = 0;
};
struct Program {
    enum Stage { ls, hs, es, gs, vs, ps, ms, cs } stage;
    uint32_t waveSize, vectorRegisters, scalarRegisters;
    std::vector<uint8_t> code;
    std::array<uint32_t, 3> threads{};
    uint32_t configuration = 0;
    std::vector<RootParameter> roots{};
    std::vector<UsedResource> resources{};
    std::vector<VertexAttribute> attributes{};
    uint32_t pixelAddress = 0;
    std::vector<PixelInput> pixelInputs{};
    std::vector<ParameterOutput> outputs{};
    MeshLimits mesh{};
    uint32_t depthControl = 0;
    struct ExportPatch {
        unsigned target;
        uint32_t offset;
        std::vector<uint8_t> bytes;
    };
    std::vector<ExportPatch> exports{};
};
Program graphicsRecord(Program::Stage stage, Bytes code);
std::vector<Program> programs(Bytes dxil);
std::vector<Program> nativeStages(const Container& container, Bytes payload);
} // namespace martini::shader
