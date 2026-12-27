#pragma once
#include "shader_translation/dxbc.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace martini::xbox {
struct Bytecode {
    const uint8_t* data;
    size_t size;
};
std::vector<uint8_t> computeContainer(std::span<const Bytecode, 4> codes, shader::Bytes root);
std::vector<uint8_t> graphicsContainer(bool pixel, shader::Bytes code, shader::Bytes meta,
                                       shader::Bytes image, shader::Bytes root);
// Wall time since the frame first needed a new pipeline, shared across queues.
class FrameBudget {
  public:
    using Duration = std::chrono::nanoseconds;
    static constexpr Duration firstBind = std::chrono::seconds(10);
    Duration left(uint64_t frame, uint64_t now, Duration limit = firstBind);
    void spend(uint64_t frame, uint64_t now);
    bool crashed() const {
        return crashed_;
    }

  private:
    uint64_t frame_ = 0;
    std::optional<uint64_t> started_;
    bool crashed_ = false;
};
class FirstBinds {
    std::unordered_set<std::string> known_;
    std::string order_;
    size_t written_ = 0;

  public:
    void parse(std::string_view text);
    bool add(std::string_view hash);
    bool contains(const std::string& hash) const {
        return known_.contains(hash);
    }
    std::optional<std::string> due(bool flush = false);
    size_t size() const {
        return known_.size();
    }
};
struct RetainedShaders {
    using Path = std::filesystem::path;
    using Pair = std::pair<std::string, std::optional<std::string>>;
    static std::string hash(shader::Bytes bytes);
    static bool valid(std::string_view name);
    static std::vector<uint8_t> read(const Path& file);
    void keep(shader::Bytes bytes) const;
    std::vector<Path> kept() const;
    void link(const Pair& pair) const;
    std::vector<Pair> pairs() const;
    Path directory;
};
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
