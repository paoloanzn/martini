#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <os/log.h>
#include <os/signpost.h>
#include <string>
#include <string_view>
#include <time.h>

namespace martini {
using Tick = std::uint64_t;
inline Tick now() {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}
enum class Mode { off, light, deep };
enum class Owner : unsigned { upload, target, readback, descriptor, heap, count };
enum class Stage {
    startup,
    firstFrame,
    loading,
    shader,
    pipeline,
    upload,
    encoding,
    wait,
    submission,
    presentation
};
struct DeviceMemory {
    Tick allocated;
    Tick recommended;
};
struct DeviceInfo {
    std::function<DeviceMemory()> memory;
    bool timestamps = false;
    bool statistics = false;
    bool utilization = false;
    bool stageSampling = false;
    bool drawSampling = false;
    bool dispatchSampling = false;
    bool blitSampling = false;
    bool capture = false;
};
struct Event {
    enum Kind {
        interval,
        submitted,
        completed,
        displayed,
        missed,
        commandSubmit,
        commandComplete,
        routeStart,
        routeEnd
    } kind;
    Tick frame;
    Tick timestamp;
    Tick start = 0;
    Tick end = 0;
    Tick upload = 0;
    Stage stage = Stage::startup;
    bool success = true;
    Tick command = 0;
    Tick draws = 0;
    uint32_t width = 0, height = 0;
    Tick cpu = 0; // Encoding thread delta or process clock at presentation submission.
    Tick thread = 0;
    Tick queue = 0;
};

// IDs on disk are strings, never these enum ordinals. GPU spans use the same
// uptime domain as the CPU, not the timestamp of their completion callback.
enum class Activity : unsigned {
    guestWait,
    semaphore,
    guestLock,
    record,
    mapping,
    preparation,
    discovery,
    heap,
    images,
    buffers,
    global,
    raster,
    compute,
    replay,
    meshWorker,
    textureWorker,
    mipWorker,
    fence,
    pacing,
    lock,
    queue,
    residency,
    barrier,
    allocation,
    release,
    transfer,
    dispatch,
    gpuVertex,
    gpuFragment,
    gpuCompute,
    gpuBlit,
    descriptorScan,
    cacheHits,
    cacheMisses,
    missingGPU,
    count
};

// One token per backing allocation, never per texture view, alias, or CPU mapping.
class Events;
class Allocation {
  public:
    Allocation(Events& events, Owner owner, Tick bytes);
    ~Allocation();
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    void defer();

  private:
    Events& events_;
    Owner owner_;
    Tick bytes_;
    bool pending_ = false;
};

class Events {
  public:
    Events(Mode mode, const std::string& path, DeviceInfo info);
    ~Events();
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;
    [[nodiscard]] bool enabled() const {
        return mode_ != Mode::off;
    }
    [[nodiscard]] bool deep() const {
        return mode_ == Mode::deep;
    }
    [[nodiscard]] os_log_t log() const {
        return log_;
    }
    void push(Event event) noexcept;
    void upload(Tick bytes) noexcept;
    void detail(Activity activity, Tick frame, Tick command, Tick start, Tick end, Tick cpu,
                Tick amount = 0) noexcept;
    void mark(Activity activity, Tick amount) noexcept;
    Tick takeUploads() noexcept;
    void expectDisplay() noexcept;
    void displayResult(Event event) noexcept;
    bool finish(); // only after draining the last application frame, never from the render loop
  private:
    friend class Allocation;
    friend class GuestThread;
    struct Writer;
    Mode mode_;
    os_log_t log_ = nullptr;
    std::unique_ptr<Writer> writer_;
};

// Only threads executing a translated entry point enroll. CPU deltas include
// time spent in host calls on that thread; a sleeping thread contributes zero.
class GuestThread {
  public:
    explicit GuestThread(Events* events);
    ~GuestThread();
    GuestThread(const GuestThread&) = delete;
    GuestThread& operator=(const GuestThread&) = delete;
    static Events* current() {
        return active_;
    }

  private:
    static inline thread_local Events* active_ = nullptr;
    Events* prior_;
};

// Scoped details are local to the executing thread. A queued job is never
// represented as CPU time merely because its owner has not yet retired it.
class DetailSpan {
  public:
    DetailSpan(Events* events, Activity activity, Tick frame, Tick command = 0, Tick amount = 0)
        : events_(events && events->deep() ? events : nullptr), activity_(activity), frame_(frame),
          command_(command), amount_(amount) {
        if (events_) {
            start_ = now();
            cpu_ = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        }
    }
    DetailSpan(const DetailSpan&) = delete;
    DetailSpan& operator=(const DetailSpan&) = delete;
    ~DetailSpan() {
        end();
    }
    void end() {
        if (events_) {
            auto end = now();
            events_->detail(activity_, frame_, command_, start_, end,
                            clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu_, amount_);
            events_ = nullptr;
        }
    }

  private:
    Events* events_;
    Activity activity_;
    Tick frame_, command_, amount_, start_ = 0, cpu_ = 0;
};

class Interval {
  public:
    Interval(Events* events, Stage stage, Tick frame = 0, Tick start = 0);
    Interval(const Interval&) = delete;
    Interval& operator=(const Interval&) = delete;
    ~Interval();
    void link(Tick command) {
        command_ = command;
    }
    void end();

  private:
    Events* events_;
    Stage stage_;
    Tick frame_;
    Tick start_, cpuStart_ = 0, thread_ = 0, command_ = 0;
    os_signpost_id_t id_ = OS_SIGNPOST_ID_NULL;
};

struct RenderOptions {
    Mode mode = Mode::off;
    std::string report;
    std::string capture;
    unsigned frames = 120;
    bool windowed = false;
    bool verify = false;
};
struct RenderResult {
    std::uint64_t digest = 0;
    unsigned frames = 0;
    unsigned completed = 0;
};
RenderResult render(const RenderOptions& options);
} // namespace martini
#ifdef __OBJC__
#import <Metal/Metal.h>
namespace martini {
// A pair of isolated, unblended MRT draws. Keep both pairs alive until the
// command completes. Comparing raw stores preserves integer IDs and every
// half bit, including alpha, subnormals and the sign of zero.
class FragmentCheck {
    struct Outputs {
        id<MTLTexture> hdr = nil, ids = nil;
    };
    std::array<Outputs, 2> targets_{};

  public:
    struct Result {
        size_t hdrDiff = 0, idDiff = 0;
        std::array<size_t, 2> covered{}, incomplete{}, nonfinite{};
        size_t x = 0, y = 0;
        std::array<uint64_t, 2> hdr{};
        std::array<uint32_t, 2> ids{};
        const char* status() const;
    };
    bool prepare(id<MTLDevice> device, NSUInteger width, NSUInteger height);
    void attach(MTLRenderPassDescriptor* pass, bool candidate) const;
    Result compare() const;
    void report(id<MTLCommandBuffer> done, const std::string& name) const;
};
// Timestamp attachments don't split encoders or add barriers. A command owns
// its sample buffer until the completion callback resolves it.
class StageSamples {
  public:
    static std::shared_ptr<StageSamples> make(Events* events, id<MTLDevice> device);
    MTLRenderPassDescriptor* render(MTLRenderPassDescriptor* pass);
    MTLComputePassDescriptor* compute(MTLDispatchType type);
    MTLBlitPassDescriptor* blit();
    // One-based index exported as the GPU interval's amount. Several
    // dispatches can belong to one encoder. Never attribute overflow to its predecessor.
    unsigned computeIndex() const {
        return !missing && used && stages[used - 1] == Activity::gpuCompute ? used : 0;
    }
    void finish(Events& events, id<MTLCommandBuffer> work, Tick frame, Tick sequence) const;

  private:
    static constexpr unsigned capacity = 1024;
    struct Anchor {
        Tick ns, ticks;
    };
    static Anchor sample(id<MTLDevice> device);
    bool reserve(unsigned count);
    Anchor before{};
    id<MTLCounterSampleBuffer> buffer = nil;
    unsigned used = 0, missing = 0;
    std::array<Activity, capacity> stages{};
};
DeviceInfo describe(id<MTLDevice> device);
void trackCompletion(std::shared_ptr<Events> events, id<MTLCommandBuffer> commands,
                     id<MTLDrawable> drawable, Tick frame, dispatch_group_t callbacks,
                     Tick sequence = 1, bool render = true,
                     std::shared_ptr<StageSamples> samples = {});
} // namespace martini
#endif
