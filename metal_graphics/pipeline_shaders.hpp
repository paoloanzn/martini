#pragma once
#include "shader_translation/metal_program.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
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
    bool keep(shader::Bytes bytes) const;
    std::vector<Path> kept() const;
    void link(const Pair& pair) const;
    std::vector<Pair> pairs() const;
    Path directory;
};
// The stream selects the logical stage, even when two subobjects refer to the
// same multi-program container. Keep it separate from the hardware stage.
enum class ShaderStage : uint8_t {
    vertex,
    pixel,
    domain,
    hull,
    geometry,
    amplification,
    mesh,
    compute
};
struct ShaderCode {
    ShaderStage stage;
    Bytecode code;
};
enum class AmbientRole { resolve, reflection, radiance, air, sky, alpha };
std::vector<std::string> parseSkipHashes(std::string_view value);
std::array<size_t, 4> heldByKind();
std::array<size_t, 3> readBacks();
std::vector<std::string_view> unreadStages(std::span<const Bytecode, 16> pieces);
void dumpDescription(unsigned slot, const void* desc);
struct GraphicsSettings;
struct ShaderStats {
    struct Counts {
        uint64_t pipelines = 0, cached = 0, putOff = 0, meshOverLimit = 0, refusedPastCap = 0,
                 meshSplit = 0, formsLate = 0, shaderHits = 0, shaderMisses = 0, solidAhead = 0,
                 solidLate = 0;
        std::vector<std::pair<std::string, uint64_t>> refused;
        uint64_t refusals() const;
    };
    void made(bool split = false);
    void countSolid(const GraphicsSettings& settings, unsigned colors, bool integer, bool ready);
    void hit();
    void deferred();
    void translated(bool cached, bool form);
    void refuse(std::string_view what, std::string_view reason);
    void meshLimit(std::string_view name, unsigned bytes);
    Counts snapshot() const;

  private:
    mutable std::mutex lock_;
    Counts counts_;
    std::unordered_set<std::string> meshLimits_;
};
ShaderStats& shaderStats();
struct RayCount : shader::BvhCounterLayout {
    uint32_t visits = 0, triangles = 0, boxes = 0, nonempty = 0;
    uint64_t candidates = 0;
    double mean = 0;
    std::array<double, 3> at{};
    static RayCount of(std::span<const uint32_t> data);
};
void noteRayCounts(std::span<const uint32_t> data, uint64_t frame);
void registerSecondForm(std::string_view hash);
void registerSecondForm(std::string_view hash, const shader::MetalProgram& first,
                        const shader::MetalProgram& second,
                        std::span<const shader::Program> stages);
struct ComputeDispatch {
    // When both are recorded, insert a barrier before the selected final walk.
    bool both = false, secondLast = false;
};
struct FixedView {
    uint64_t bytes;
    bool nullView;
};
bool secondFits(std::string_view hash, const shader::MetalProgram& program,
                const std::function<std::optional<FixedView>(const shader::FixedRead&)>& lookup);
uint64_t secondShortCount();
void shaderPresent(bool shown);
uint32_t shaderFrameStep();
ComputeDispatch computeDispatch(std::string_view hash, const shader::MetalProgram& primary,
                                const shader::MetalProgram* second, bool structuresReady);
ComputeDispatch computeDispatch(std::string_view hash, const shader::MetalProgram& primary,
                                const shader::MetalProgram* second, bool structuresReady,
                                bool queriesEnabled, bool secondEnabled, size_t phase);
bool secondFormSelected(std::string_view hash, bool enabled, size_t phase = 0);
std::optional<std::string> secondFormsByPlace();
struct RasterStage;
struct ComputePipeline;
struct PipelineShader;
using ShaderRef = std::shared_ptr<const PipelineShader>;
using ShaderDigest = std::array<uint8_t, 32>;
// Some pixel shaders use an offset in a small parameter buffer to select
// one material in a large SRV. Each pixel chooses one of eight layers.
// Resolve the texture arrays without enumerating unrelated materials.
struct MaterialTextures {
    unsigned bank, parameters;
    static std::optional<MaterialTextures> match(const ShaderDigest& digest);
    static constexpr unsigned recordSize = 3840;
    static constexpr unsigned bankSize = 1280 * recordSize;
    static constexpr unsigned parameterSize = 48;
    static constexpr unsigned pointerOffset = 28;
    static constexpr unsigned textureOffset = 1936;
    using Entries = std::array<uint32_t, 64>;
    static_assert(textureOffset + sizeof(Entries) <= recordSize);
    bool matchesBuffers(const shader::MetalProgram& program) const {
        return bank < program.buffers.size() && parameters < program.buffers.size() &&
               program.buffers[bank] == shader::BufferBinding{false, 640, 0} &&
               program.buffers[parameters] == shader::BufferBinding{false, 224, 1} &&
               !(program.writableBuffers & ((1ull << bank) | (1ull << parameters)));
    }
    static std::optional<uint64_t> address(uint64_t bank, uint64_t size, uint32_t offset) {
        if (!bank || size != bankSize || offset % recordSize || offset > size - recordSize ||
            bank > UINT64_MAX - size) {
            return {};
        }
        return bank + offset + textureOffset;
    }
    static void visit(const Entries& entries, auto&& add) {
        for (size_t layer = 0; layer < 8; ++layer) {
            // Roughness, normal, then the four overlay channels. Adjacent
            // scalar parameters are not descriptor indices.
            for (auto channel : {0u, 1u, 32u, 33u, 34u, 35u}) {
                add(entries[4 * layer + channel] & 0x07ffffffu);
            }
        }
    }
};
ShaderDigest computeInterfaceKey(const shader::MetalProgram& program);
using MetalShader = std::shared_ptr<const shader::MetalProgram>;
struct LinkedShaders {
    enum Fit { asLinked, reordered, split, tooLarge } fit = asLinked;
    std::vector<MetalShader> passes;
    MetalShader pixel;
};
unsigned dispatchCountSlot(const shader::MetalProgram& program);
MetalShader integerOutputs(const MetalShader& input, uint8_t mask);
struct ShaderForm {
    bool rectangle = false, threadCounts = false;
    uint8_t integer = 0;
    uint32_t step = 0, first = 0, extra = 0;
    std::array<uint8_t, 32> copy{};
    std::optional<std::pair<uint32_t, uint64_t>> reads{};
    std::string settings() const;
};
struct TranslationSlot {
    mutable std::mutex lock;
    std::atomic_bool populated = false;
    std::string refusal;
    LinkedShaders result;
    const LinkedShaders& get() const;
};
struct PipelineShader {
    const ShaderStage stage;
    const ShaderDigest digest;
    const std::string hash;
    const size_t size;
    std::array<uint8_t, 16> dxbc{};
    bool builder = false, builderCopy = false, hitShading = false;
    std::optional<AmbientRole> ambient;
    std::vector<shader::Program> stages;
    std::string refusal;
    mutable std::atomic_uintptr_t at = 0;
    mutable std::atomic_bool wanted = false;
    std::string_view name() const;
    PipelineShader(ShaderStage selected, shader::Bytes bytes, ShaderDigest key,
                   RetainedShaders files);
    ~PipelineShader();
    const shader::Program& program() const;
    using Source = std::shared_ptr<const std::vector<uint8_t>>;
    Source containerAgain() const;
    Source forCapture() const;
    void retain(const RetainedShaders& files) const;
    bool walksInSoftware() const {
        return software_.load(std::memory_order_relaxed);
    }
    bool nativeReady() const;
    bool reducedPixelFlow() const;
    bool nativeInMemory() const;
    bool rectReady() const;
    bool threadsReady() const;
    bool linkedReady(const PipelineShader* pixel, bool memoryOnly = false) const;
    MetalShader native() const;
    MetalShader nativeThreads() const;
    MetalShader nativeSecond(const MetalShader& first, bool threadCounts = false) const;
    std::optional<unsigned> rayCounterBase() const;
    void checkRectangle(const GraphicsSettings& settings, bool guessed = false) const;
    void checkMesh(const LinkedShaders& linked) const;
    MetalShader nativeRect() const;
    MetalShader translate(const ShaderForm& form) const;
    bool cached(const ShaderForm& form) const;
    LinkedShaders nativeLinked(const PipelineShader* pixel) const;
    std::pair<bool, std::optional<LinkedShaders>> linkCached(const PipelineShader* pixel,
                                                             bool make) const;
    std::optional<LinkedShaders> linkChanged(
        const PipelineShader* pixel,
        const std::function<std::optional<std::vector<uint8_t>>(shader::Bytes)>& change) const;
    void warm() const;
    static constexpr bool keepsTranslation(bool priority, bool disk, bool dumping) {
        return priority || !disk || dumping;
    }
    // The device owns this cache. Attachment formats, depth and blend state
    // remain per pipeline and are never part of standalone stage identity.
    mutable std::once_flag compileRaster;
    mutable std::array<std::shared_ptr<const RasterStage>, 2> raster;

  private:
    const RetainedShaders files_;
    mutable TranslationSlot native_, rect_, threads_;
    mutable std::atomic_bool ahead_ = false, software_ = false;
    void noteSoftware(const TranslationSlot& slot) const;
    mutable std::mutex linksLock_;
    mutable std::map<std::optional<ShaderDigest>, TranslationSlot> links_;
    MetalShader standalone(bool warming) const;
    MetalShader variant(TranslationSlot& slot, const ShaderForm& form) const;
    void translated(bool refused) const;
    mutable std::mutex sourceLock_;
    mutable Source held_;
    mutable std::filesystem::path kept_;
    void release() const;
};
class ShaderCache {
    std::mutex lock_;
    std::map<std::pair<ShaderStage, ShaderDigest>, ShaderRef> cache_;

  public:
    RetainedShaders files;
    ShaderRef load(ShaderCode source, bool inTitle = true);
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
struct GraphicsContainers {
    std::vector<uint8_t> vertex, pixel;
    GraphicsSettings settings;
    GraphicsContainers(std::span<const Bytecode, 16> pieces, shader::Bytes root);
};
struct PipelineStream {
    void* root = nullptr;
    std::vector<ShaderCode> codes;
    bool compute = false;
    GraphicsSettings settings;
    explicit PipelineStream(shader::Bytes stream);
    void note(shader::Bytes stream, const RetainedShaders& files) const;
    static std::vector<uint8_t> plainState(shader::Bytes stream);
    static std::vector<uint8_t> compiledState(shader::Bytes stream);
};
struct Pipeline {
    Pipeline() = default;
    Pipeline(const Pipeline& base)
        : settings(base.settings), root(base.root), shaders(base.shaders), compute(base.compute),
          hasGraphics(base.hasGraphics), guessed(base.guessed) {}
    GraphicsSettings settings;
    std::vector<uint8_t> root;
    std::vector<ShaderRef> shaders;
    bool compute = false, hasGraphics = false, guessed = false;
    void applyDepthOverride();
    void checkGraphicsBindings() const;
    ShaderRef computeShader() const;
    ShaderRef hitShading() const;
    bool walksInSoftware() const;
    bool isBuilder() const;
    bool isBuilderCopy() const;
    std::optional<AmbientRole> ambientRole() const;
    bool hasShader(std::span<const std::string> hashes) const;
    bool skipped() const;
    mutable std::atomic_bool firstBind = true;
    bool bound(const void* object, uint64_t frame) const;
    struct ColdMeshStages {
        ShaderRef mesh, pixel;
        std::vector<ShaderRef> translate;
    };
    std::optional<ColdMeshStages> coldMeshStages() const;
};
} // namespace martini::xbox
