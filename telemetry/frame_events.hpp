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
    Tick takeUploads() noexcept;
    void expectDisplay() noexcept;
    void displayResult(Event event) noexcept;
    bool finish(); // only after draining the last application frame, never from the render loop
  private:
    friend class Allocation;
    struct Writer;
    Mode mode_;
    os_log_t log_ = nullptr;
    std::unique_ptr<Writer> writer_;
};

class Interval {
  public:
    Interval(Events* events, Stage stage, Tick frame = 0, Tick start = 0);
    Interval(const Interval&) = delete;
    Interval& operator=(const Interval&) = delete;
    ~Interval();
    void end();

  private:
    Events* events_;
    Stage stage_;
    Tick frame_;
    Tick start_, cpuStart_ = 0;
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
DeviceInfo describe(id<MTLDevice> device);
void trackCompletion(std::shared_ptr<Events> events, id<MTLCommandBuffer> commands,
                     id<MTLDrawable> drawable, Tick frame, dispatch_group_t callbacks,
                     Tick sequence = 1, bool render = true);
} // namespace martini
#endif
