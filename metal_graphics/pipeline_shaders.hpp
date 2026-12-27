#pragma once
#include "shader_translation/dxbc.hpp"

#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace martini::xbox {
struct Bytecode {
    const uint8_t* data;
    size_t size;
};
std::vector<uint8_t> computeContainer(std::span<const Bytecode, 4> codes, shader::Bytes root);
std::vector<uint8_t> graphicsContainer(bool pixel, shader::Bytes code, shader::Bytes meta,
                                       shader::Bytes image, shader::Bytes root);
struct RasterStage;
struct PipelineShader {
    std::vector<uint8_t> container;
    std::vector<shader::Program> stages;
    // A ShaderCache belongs to one device. Variants share translations but
    // their attachment formats, depth and blend state are still per pipeline.
    mutable std::once_flag compileRaster;
    mutable std::array<std::shared_ptr<const RasterStage>, 2> raster;
    explicit PipelineShader(shader::Bytes bytes);
};
struct GraphicsSettings {
    struct Input {
        std::string name;
        uint32_t index, format, slot, offset, instance, step;
    };
    std::vector<Input> inputs;
    std::array<uint32_t, 82> blend{};
    std::array<uint32_t, 11> raster{};
    std::array<uint32_t, 14> depth{};
    std::array<uint32_t, 8> colors{};
    uint32_t colorCount = 0, depthFormat = 0, samples = 1, quality = 0, topology = 0,
             sampleMask = UINT32_MAX;
    void registers(shader::Bytes image);
    void read(unsigned kind, shader::Bytes data);
    void inputLayout(const uint8_t* data, uint32_t count);
};
struct PipelineStream {
    void* root = nullptr;
    std::array<Bytecode, 7> codes{};
    bool compute = false;
    GraphicsSettings settings;
    explicit PipelineStream(shader::Bytes stream);
};
struct Pipeline {
    GraphicsSettings settings;

    std::vector<uint8_t> root;
    std::array<std::shared_ptr<const PipelineShader>, 7> shaders;
    bool compute = false;
};
class ShaderCache {
    std::mutex lock_;
    std::unordered_multimap<size_t, std::weak_ptr<const PipelineShader>> cache_;
    std::shared_ptr<const PipelineShader> lookup(size_t hash, shader::Bytes bytes);

  public:
    std::shared_ptr<const PipelineShader> load(Bytecode code);
};
} // namespace martini::xbox
