#include "telemetry/frame_events.hpp"

#include "telemetry/process_memory.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <mutex>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace martini {
namespace {
using namespace std::chrono_literals;
constexpr auto relaxed = std::memory_order_relaxed;
constexpr std::array names = {"startup", "first_frame", "loading", "shader",     "pipeline",
                              "upload",  "encoding",    "wait",    "submission", "presentation"};
constexpr std::array kinds = {"interval",         "submit",      "complete",
                              "display",          "miss",        "command_submit",
                              "command_complete", "route_start", "route_end"};
constexpr size_t capacity = 16384;
static_assert(std::atomic<Tick>::is_always_lock_free);
struct Slot {
    std::atomic<bool> ready = false;
    Event event{};
};
FILE* createLog(const std::string& path) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), path);
    }
    auto* out = fdopen(fd, "w");
    if (!out) {
        const int error = errno;
        close(fd);
        throw std::system_error(error, std::generic_category(), path);
    }
    return out;
}
// Keep each signpost name static so Instruments can index and filter it.
#define REGION(tag, name)                                                                          \
    void tag(os_log_t log, os_signpost_id_t id, Tick frame, bool begin) {                          \
        if (begin) {                                                                               \
            os_signpost_interval_begin(log, id, name, "frame=%{public}llu", frame);                \
        } else {                                                                                   \
            os_signpost_interval_end(log, id, name, "frame=%{public}llu", frame);                  \
        }                                                                                          \
    }
REGION(startup, "Startup")
REGION(firstFrame, "First Frame")
REGION(loading, "Loading")
REGION(shader, "Shader Creation")
REGION(pipeline, "Pipeline Creation")
REGION(upload, "Upload")
REGION(encoding, "CPU Encoding")
REGION(waiting, "CPU Wait")
REGION(submission, "Submission")
REGION(presentation, "Presentation")
#undef REGION
void signpost(os_log_t log, os_signpost_id_t id, Stage stage, Tick frame, bool begin) {
    constexpr std::array dispatch = {startup, firstFrame, loading, shader,     pipeline,
                                     upload,  encoding,   waiting, submission, presentation};
    dispatch[static_cast<size_t>(stage)](log, id, frame, begin);
}
} // namespace

struct Events::Writer {
    std::atomic<Tick> outstanding = 0;
    std::mutex displayLock;
    std::condition_variable observed;
    bool sealed = false;

    DeviceInfo info;
    std::unique_ptr<FILE, decltype(&fclose)> output;
    std::array<Slot, capacity> slots;
    alignas(64) std::atomic<Tick> head = 0;
    alignas(64) std::atomic<Tick> tail = 0;
    std::atomic<Tick> dropped = 0, uploaded = 0, frameUploads = 0, pending = 0;
    std::array<std::atomic<Tick>, static_cast<size_t>(Owner::count)> bytes{};
    int64_t previousSwap = -1;
    std::jthread worker;

    Writer(Mode mode, const std::string& path, DeviceInfo device)
        : info(std::move(device)), output(createLog(path), fclose) {
        std::fprintf(output.get(),
                     "{\"event\":\"device\",\"ts_ns\":%llu,\"pid\":%d,\"mode\":\"%s\","
                     "\"timestamp\":%d,\"statistics\":%d,\"utilization\":%d,\"stage\":%d,\"draw\":%"
                     "d,\"dispatch\":%d,\"blit\":%d,\"capture\":%d}\n",
                     now(), getpid(), mode == Mode::light ? "light" : "deep", info.timestamps,
                     info.statistics, info.utilization, info.stageSampling, info.drawSampling,
                     info.dispatchSampling, info.blitSampling, info.capture);
        sample();
        worker = std::jthread([this](std::stop_token token) { run(token); });
    }
    void sample() {
        const auto memory = sample_process_memory();
        const auto metal = info.memory();
        const auto swap = memory.swap_used_bytes;
        const auto delta = previousSwap < 0 || swap < 0 ? 0 : swap - previousSwap;
        previousSwap = swap;
        std::fprintf(
            output.get(),
            "{\"event\":\"memory\",\"ts_ns\":%llu,\"process_bytes\":%lld,\"process_peak_bytes\":%"
            "lld,\"pressure\":%d,\"swap_bytes\":%lld,\"swap_delta_bytes\":%lld,\"metal_bytes\":%"
            "llu,\"recommended_bytes\":%llu,\"owners\":{\"upload\":%llu,\"target\":%llu,"
            "\"readback\":%llu,\"descriptor\":%llu,\"heap\":%llu},\"pending_bytes\":%llu,"
            "\"uploaded_bytes\":%llu}\n",
            now(), memory.footprint_bytes, memory.peak_footprint_bytes, memory.pressure, swap,
            delta, metal.allocated, metal.recommended, bytes[0].load(relaxed),
            bytes[1].load(relaxed), bytes[2].load(relaxed), bytes[3].load(relaxed),
            bytes[4].load(relaxed), pending.load(relaxed), uploaded.load(relaxed));
        std::fflush(output.get());
    }
    // Reserve without creating a hole on overflow. Producers never wait for the consumer.
    void enqueue(Event event) noexcept {
        Tick position = tail.load(relaxed);
        for (int retry = 0; retry < 8; ++retry) {
            if (position - head.load(std::memory_order_acquire) >= capacity) {
                break;
            }
            if (tail.compare_exchange_weak(position, position + 1, relaxed)) {
                auto& slot = slots[position % capacity];
                slot.event = event;
                slot.ready.store(true, std::memory_order_release);
                return;
            }
        }
        dropped.fetch_add(1, relaxed);
    }
    bool consume() {
        const auto position = head.load(relaxed);
        auto& slot = slots[position % capacity];
        if (!slot.ready.load(std::memory_order_acquire)) {
            return false;
        }
        const auto event = slot.event;
        slot.ready.store(false, relaxed);
        head.store(position + 1, std::memory_order_release);
        auto* out = output.get();
        std::fprintf(out, "{\"event\":\"%s\",\"ts_ns\":%llu,\"frame\":%llu", kinds[event.kind],
                     event.timestamp, event.frame);
        if (event.command) {
            std::fprintf(out, ",\"command\":%llu", event.command);
        }
        switch (event.kind) {
        case Event::interval:
            std::fprintf(out, ",\"stage\":\"%s\",\"duration_ns\":%llu",
                         names[static_cast<size_t>(event.stage)], event.end - event.start);
            if (event.stage == Stage::encoding) {
                std::fprintf(out, ",\"thread_cpu_ns\":%llu", event.cpu);
            }
            break;
        case Event::submitted:
            std::fprintf(out, ",\"upload_bytes\":%llu,\"draws\":%llu,\"process_cpu_ns\":%llu",
                         event.upload, event.draws, event.cpu);
            if (event.width) {
                std::fprintf(out, ",\"width\":%u,\"height\":%u", event.width, event.height);
            }
            break;
        case Event::commandComplete:
        case Event::completed:
            std::fprintf(out, ",\"ok\":%d,\"gpu_start_ns\":%llu,\"gpu_end_ns\":%llu", event.success,
                         event.start, event.end);
            break;
        case Event::routeStart:
        case Event::routeEnd:
        case Event::displayed:
        case Event::commandSubmit:
        case Event::missed:
            break;
        }
        std::fputs("}\n", out);
        return true;
    }
    void run(std::stop_token token) {
        auto next = std::chrono::steady_clock::now() + 250ms;
        while (!token.stop_requested()) {
            for (int i = 0; i < 1024 && consume(); ++i) {}
            if (std::chrono::steady_clock::now() >= next) {
                sample();
                next = std::chrono::steady_clock::now() + 250ms;
            }
            if (head.load(relaxed) == tail.load(relaxed)) {
                std::this_thread::sleep_for(2ms);
            }
        }
        while (consume()) {}
        sample();
        std::fprintf(
            output.get(),
            "{\"event\":\"end\",\"ts_ns\":%llu,\"dropped\":%llu,\"unconfirmed_displays\":%llu}\n",
            now(), dropped.load(), outstanding.load());
    }
};

Events::Events(Mode mode, const std::string& path, DeviceInfo info) : mode_(mode) {
    if (enabled()) {
        writer_ = std::make_unique<Writer>(mode, path, std::move(info));
    }
    if (deep()) {
        log_ = os_log_create("dev.martini.render", "PointsOfInterest");
    }
}
Events::~Events() {
    finish();
    if (log_) {
        os_release(log_);
    }
}
void Events::push(Event event) noexcept {
    if (writer_) {
        if (event.kind == Event::submitted) {
            event.cpu = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
        }
        writer_->enqueue(event);
    }
}
void Events::upload(Tick bytes) noexcept {
    if (writer_) {
        writer_->uploaded.fetch_add(bytes, relaxed);
        writer_->frameUploads.fetch_add(bytes, relaxed);
    }
}
Tick Events::takeUploads() noexcept {
    return writer_ ? writer_->frameUploads.exchange(0, relaxed) : 0;
}
void Events::expectDisplay() noexcept {
    writer_->outstanding.fetch_add(1, relaxed);
}
void Events::displayResult(Event event) noexcept {
    std::scoped_lock lock(writer_->displayLock);
    if (writer_->sealed) {
        return;
    }
    writer_->enqueue(event);
    if (writer_->outstanding.fetch_sub(1, relaxed) == 1) {
        writer_->observed.notify_all();
    }
}
bool Events::finish() {
    if (!writer_) {
        return true;
    }
    if (writer_->worker.joinable()) {
        // Core Animation can retire the last drawable without ever reporting a display time.
        {
            std::unique_lock lock(writer_->displayLock);
            writer_->observed.wait_for(lock, std::chrono::milliseconds(150),
                                       [&] { return writer_->outstanding.load() == 0; });
            writer_->sealed = true;
        }
        writer_->worker.request_stop();
        writer_->worker.join();
    }
    return std::fflush(writer_->output.get()) == 0 && !std::ferror(writer_->output.get()) &&
           writer_->dropped.load() == 0;
}
Allocation::Allocation(Events& events, Owner owner, Tick bytes)
    : events_(events), owner_(owner), bytes_(bytes) {
    if (events_.writer_) {
        events_.writer_->bytes[static_cast<size_t>(owner_)].fetch_add(bytes_, relaxed);
    }
}
void Allocation::defer() {
    if (!pending_ && events_.writer_) {
        pending_ = true;
        events_.writer_->pending.fetch_add(bytes_, relaxed);
    }
}
Allocation::~Allocation() {
    if (!events_.writer_) {
        return;
    }
    if (pending_) {
        events_.writer_->pending.fetch_sub(bytes_, relaxed);
    }
    events_.writer_->bytes[static_cast<size_t>(owner_)].fetch_sub(bytes_, relaxed);
}
Interval::Interval(Events* events, Stage stage, Tick frame, Tick start)
    : events_(events), stage_(stage), frame_(frame), start_(start) {
    if (!events_) {
        return;
    }
    if (!start_) {
        start_ = now();
    }
    // Only encoding is guaranteed to begin and end on the same thread.
    if (stage_ == Stage::encoding) {
        cpuStart_ = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    }
    if (events_->deep()) {
        id_ = os_signpost_id_generate(events_->log());
        signpost(events_->log(), id_, stage_, frame_, true);
    }
}
Interval::~Interval() {
    end();
}
void Interval::end() {
    if (!events_) {
        return;
    }
    const auto stop = now();
    if (events_->deep()) {
        signpost(events_->log(), id_, stage_, frame_, false);
    }
    Event event{Event::interval, frame_, stop, start_, stop, 0, stage_};
    if (stage_ == Stage::encoding) {
        event.cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpuStart_;
    }
    events_->push(event);
    events_ = nullptr;
}
} // namespace martini
