#pragma once
#include "pipeline_shaders.hpp"
#include "shader_translation/metal_program.hpp"
#include "telemetry/frame_events.hpp"

#import <Metal/Metal.h>
#include <map>
#include <shared_mutex>
namespace martini::xbox {
class Host;
void prepareGraphics(Host& host);
bool pipelinesReady(Host& host);
id<MTLSamplerState> heapSampler(id<MTLDevice> device, const std::array<uint32_t, 30>& words,
                                bool console, bool comparison, bool argumentBuffer);
struct RenderVariant {
    std::array<MTLPixelFormat, 8> colors{};
    MTLPixelFormat depth = MTLPixelFormatInvalid, stencil = MTLPixelFormatInvalid;
    uint32_t samples = 1;
    bool rectangle = false, threadCounts = false;
    auto operator<=>(const RenderVariant&) const = default;
};
// A snapshot is immutable once published. The writer never holds the lookup
// lock while asking Metal to add a descriptor or to serialize an archive.
class PipelineArchive {
    struct Storage;
    std::shared_ptr<Storage> storage_;
    struct Batch;
    std::shared_ptr<Batch> batch_;

  public:
    void open(id<MTLDevice> device);
    PipelineArchive builder() const;
    id<MTLBinaryArchive> precompile(id descriptor) const;
    void checkpoint() const;
    void finishPreparation() const;
    void finish();
    struct Search {
        std::shared_lock<std::shared_mutex> reading;
        NSArray<id<MTLBinaryArchive>>* list = nil;
    };
    Search archives() const;
    void add(id descriptor) const;
    void looked(bool found) const;
    void bound(const Pipeline& pipeline);
    bool known(const PipelineShader& stage) const;
    RetainedShaders files() const;
    bool enabled() const {
        return bool(storage_);
    }
};
struct ComputePipeline {
    MetalShader translated;
    id<MTLComputePipelineState> state;
    std::vector<id<MTLSamplerState>> samplers;
    MTLSize group{};
    std::shared_ptr<ComputePipeline> second;
    id<MTLComputePipelineState> packCandidate = nil;
    id<MTLComputePipelineState> reconstruction = nil;
    struct PackSamples {
        std::mutex lock;
        unsigned attempts = 0;
        uint64_t lastFrame = 0;
        std::vector<std::array<uint32_t, 3>> shapes;
        bool select(uint64_t frame, std::array<uint32_t, 3> shape);
    };
    std::unique_ptr<PackSamples> samples;
    ComputePipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame,
                    const PipelineArchive* archive = nullptr, bool threadCounts = false);

  private:
    ComputePipeline() = default;
    bool preparePack(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame,
                     const PipelineArchive* archive, const MetalShader& first,
                     const PipelineShader& stage);
    void compile(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame,
                 const PipelineArchive* archive, const MetalShader& program);
};
class RenderPipeline {
  public:
    struct Comparison {
        id<MTLRenderPipelineState> candidate;
        std::string hash;
    };

  private:
    using Passes = std::vector<id<MTLRenderPipelineState>>;
    struct States {
        Passes passes;
        std::unique_ptr<Comparison> comparison;
    };
    mutable std::shared_mutex statesLock_;
    std::map<RenderVariant, States> states_;
    std::array<std::shared_ptr<const RasterStage>, 2> stages_;
    std::vector<std::shared_ptr<const RasterStage>> meshPasses_;
    ShaderRef vertex_, pixel_;
    std::optional<MaterialTextures> materials_;
    MetalShader linkedPixel_;
    void compileRaster(States& states, id<MTLDevice> device, MTLRenderPipelineDescriptor* d,
                       const RasterStage* pixel, const PipelineArchive* archive) const;
    std::shared_ptr<const RasterStage> fragment(id<MTLDevice> device,
                                                const GraphicsSettings& settings,
                                                const RenderVariant& variant) const;
    id<MTLDepthStencilState> depth_ = nil;
    std::string stageKey_;
    bool guessed_ = false;

  public:
    const auto& materials() const {
        return materials_;
    }
    unsigned meshThreads() const;
    const shader::MetalProgram& stage(bool fragment) const;
    RenderPipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events, uint64_t frame);
    id<MTLRenderPipelineState> variant(id<MTLDevice> device, const GraphicsSettings& settings,
                                       const RenderVariant& variant, Events* events, uint64_t frame,
                                       const PipelineArchive* archive = nullptr);
    bool ready(const RenderVariant& key) const {
        std::shared_lock lock(statesLock_);
        return states_.contains(key);
    }
    std::span<const id<MTLRenderPipelineState>> remainingPasses(const RenderVariant& key) const;
    const Comparison* comparison(const RenderVariant& key) const;
    void bind(id<MTLRenderCommandEncoder> enc, const GraphicsSettings& settings) const;
};
struct PipelineJob;
struct CompiledWork {
    std::shared_ptr<ComputePipeline> compute;
    std::shared_ptr<RenderPipeline> render;
    id<MTLRenderPipelineState> variant = nil;
    explicit operator bool() const {
        return bool(compute) || variant != nil;
    }
};
// Holds no host or guest-lifetime pointers. Dropping a command list while Metal
// is compiling must not dangle a descriptor or retain the guest's address space.
class PipelineCompiler {
    struct Pool;
    std::mutex access_;
    std::shared_ptr<Pool> pool_;
    bool interrupted_ = false;
    std::shared_ptr<Pool> current();

  public:
    void open(id<MTLDevice> device, const std::shared_ptr<Events>& events, bool diagnostic);
    RetainedShaders files();
    void prepare(ShaderCache& shaders, std::atomic_size_t& remaining, std::atomic_size_t& total,
                 std::shared_ptr<std::atomic_size_t> collecting = {});
    bool ready();
    void bound(const Pipeline& pipeline, const void* object, uint64_t frame);
    void prewarm(std::shared_ptr<PipelineJob>& job, const std::shared_ptr<const Pipeline>& pipeline,
                 uint64_t frame, bool priority);
    CompiledWork acquire(std::shared_ptr<PipelineJob>& job,
                         const std::shared_ptr<const Pipeline>& pipeline, uint64_t frame,
                         const RenderVariant& variant = {},
                         std::unique_lock<std::mutex>* lookup = nullptr);
    size_t compilesOpen();
    void moreCompilers(unsigned threads);
    bool makeAhead(const std::shared_ptr<const Pipeline>& pipeline, bool threadCounts = false);
    void interrupt();
    void finish();
};
} // namespace martini::xbox
