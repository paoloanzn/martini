#include "telemetry/frame_events.hpp"

#include "telemetry/process_memory.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace martini {
namespace {
using namespace std::chrono_literals;
constexpr auto relaxed = std::memory_order_relaxed;
constexpr std::array names = {"startup", "first_frame", "loading", "shader",     "pipeline",
                              "upload",  "encoding",    "wait",    "submission", "presentation"};
constexpr std::array kinds = {"interval",         "submit",      "complete",
                              "display",          "miss",        "command_submit",
                              "command_complete", "route_start", "route_end"};
constexpr std::array activityNames = {
    "guest_wait",     "semaphore",       "guest_lock", "guest_record", "mapping",
    "preparation",    "discovery",       "heap",       "images",       "buffers",
    "global",         "raster",          "compute",    "replay",       "mesh_worker",
    "texture_worker", "mip_worker",      "fence",      "pacing",       "lock",
    "queue",          "residency",       "barrier",    "allocation",   "release",
    "transfer",       "dispatch",        "gpu_vertex", "gpu_fragment", "gpu_compute",
    "gpu_blit",       "descriptor_scan", "cache_hits", "cache_misses", "missing_gpu"};
static_assert(activityNames.size() == static_cast<size_t>(Activity::count));
Tick threadID() {
    uint64_t id = 0;
    pthread_threadid_np(nullptr, &id);
    return id;
}
struct Detail {
    Activity activity;
    Tick frame, command, start, end, cpu, amount;
    int depth;
    void* pcs[20];
};
// One producer per ring; a worker never takes a lock or needs to allocate in
// steady state. The writer owns the storage even after a producer exits.
struct ThreadLog {
    Tick id = threadID(), nextSample = 0;
    std::atomic<mach_port_t> guest = MACH_PORT_NULL;
    std::atomic_bool enrolled = false;
    Tick snapshot = 0, cpu = 0;
    ~ThreadLog() {
        if (auto port = guest.load()) {
            mach_port_deallocate(mach_task_self(), port);
        }
    }
    std::atomic<Tick> cost = 0;
    // A single Metal completion can deliver up to 1,024 stage pairs at once.
    std::array<Detail, 2048> entries;
    alignas(64) std::atomic<Tick> write = 0;
    alignas(64) std::atomic<Tick> read = 0;
};
std::string symbolName(void* pc) {
    Dl_info image{};
    dladdr(pc, &image);
    std::string result;
    if (image.dli_sname) {
        char* pretty = abi::__cxa_demangle(image.dli_sname, nullptr, nullptr, nullptr);
        result = pretty ? pretty : image.dli_sname;
        std::free(pretty);
    } else if (image.dli_fbase) {
        auto file = image.dli_fname ? image.dli_fname : "image";
        auto slash = std::strrchr(file, '/');
        result = slash ? slash + 1 : file;
        char offset[32];
        std::snprintf(offset, sizeof(offset), " + 0x%zx",
                      reinterpret_cast<uintptr_t>(pc) -
                          reinterpret_cast<uintptr_t>(image.dli_fbase));
        result += offset;
    } else {
        result = "Unknown";
    }
    return result;
}
std::string symbol(void* pc) {
    std::string quoted = "\"";
    for (char c : symbolName(pc)) {
        if (c == '"' || c == '\\') {
            quoted += '\\';
        }
        quoted += c >= 32 && c < 127 ? c : '?';
    }
    quoted += '"';
    return quoted;
}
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
    static inline std::atomic<Tick> nextSession = 1;
    const Tick session = nextSession.fetch_add(1, relaxed);
    std::array<std::atomic<ThreadLog*>, 128> logs{};
    std::atomic<size_t> logCount = 0;
    std::atomic<Tick> lost = 0;
    Tick records = 0, samples = 0, writeCost = 0;
    std::jthread worker;
    ~Writer() {
        if (worker.joinable()) {
            worker.request_stop();
            worker.join();
        }
        for (auto& log : logs) {
            delete log.load();
        }
    }
    ThreadLog* local() noexcept {
        static thread_local Tick seen = 0;
        static thread_local ThreadLog* ring = nullptr;
        if (seen != session) {
            seen = session;
            const size_t index = logCount.fetch_add(1, relaxed);
            ring = nullptr;
            if (index < logs.size()) {
                ring = new (std::nothrow) ThreadLog;
                logs[index].store(ring, std::memory_order_release);
            }
        }
        return ring;
    }
    Tick sampleAfter = 0;
    void guestCPU(ThreadLog& ring, Tick time) {
        if (!ring.enrolled.load(std::memory_order_acquire)) {
            ring.snapshot = 0;
            return;
        }
        thread_basic_info_data_t usage{};
        mach_msg_type_number_t size = THREAD_BASIC_INFO_COUNT;
        if (thread_info(ring.guest.load(relaxed), THREAD_BASIC_INFO,
                        reinterpret_cast<thread_info_t>(&usage), &size) != KERN_SUCCESS) {
            return;
        }
        auto nanos = [](time_value_t t) {
            return Tick(t.seconds) * 1'000'000'000 + Tick(t.microseconds) * 1000;
        };
        auto cpu = nanos(usage.user_time) + nanos(usage.system_time);
        if (ring.snapshot && cpu > ring.cpu) {
            std::fprintf(output.get(),
                         "{\"event\":\"profile\",\"stage\":\"guest_cpu\",\"frame\":0,\"thread\":%"
                         "llu,\"start_ns\":%llu,\"ts_ns\":%llu,\"cpu_ns\":%llu}\n",
                         ring.id, ring.snapshot, time, cpu - ring.cpu);
            ++records;
        }
        ring.cpu = cpu;
        ring.snapshot = time;
    }
    // Owned by the writer for this recording only. Resolving each occurrence
    // against a large translated image can starve the command event queue.
    std::unordered_map<void*, std::string> symbols;
    // A definition travels with its first sample. File-local references keep
    // high-frequency worker waits from repeating kilobytes of identical text.
    std::unordered_map<std::string, size_t> stacks;
    void writeStack(FILE* out, const Detail& d) {
        std::string key(reinterpret_cast<const char*>(d.pcs + 2), (d.depth - 2) * sizeof(void*));
        if (auto found = stacks.find(key); found != stacks.end()) {
            std::fprintf(out, ",\"stack_id\":%zu", found->second);
            return;
        }
        if (stacks.size() < 16384) {
            auto index = stacks.size() + 1;
            stacks.emplace(std::move(key), index);
            std::fprintf(out, ",\"stack_id\":%zu", index);
        }
        std::fputs(",\"stack\":[", out);
        for (int i = d.depth - 1; i >= 2; --i) {
            if (i != d.depth - 1) {
                std::fputc(',', out);
            }
            auto pc = d.pcs[i];
            auto entry = symbols.find(pc);
            if (entry == symbols.end()) {
                if (symbols.size() >= 16384) {
                    symbols.clear();
                }
                entry = symbols.emplace(pc, symbol(pc)).first;
            }
            std::fputs(entry->second.c_str(), out);
        }
        std::fputc(']', out);
    }
    void writeDetail(FILE* out, const Detail& d, Tick id) {
        std::fprintf(
            out,
            "{\"event\":\"profile\",\"ts_ns\":%llu,\"start_ns\":%llu,\"frame\":%llu,\"thread\":%"
            "llu,\"command\":%llu,\"stage\":\"%s\",\"cpu_ns\":%llu,\"amount\":%llu",
            d.end, d.start, d.frame, id, d.command, activityNames[static_cast<size_t>(d.activity)],
            d.cpu, d.amount);
        if (d.depth > 2) {
            writeStack(out, d);
            ++samples;
        }
        std::fputs("}\n", out);
        ++records;
    }
    void details() {
        const auto count = std::min(logs.size(), logCount.load(relaxed));
        if (!count) {
            return;
        }
        const auto began = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        auto out = output.get();
        auto time = now();
        bool inspect = time >= sampleAfter;
        if (inspect) {
            sampleAfter = time + 20'000'000;
        }
        for (size_t n = 0; n < count; ++n) {
            auto ring = logs[n].load(std::memory_order_acquire);
            if (!ring) {
                continue;
            }
            if (inspect) {
                guestCPU(*ring, time);
            }
            auto w = ring->write.load(std::memory_order_acquire);
            for (auto r = ring->read.load(relaxed); r < w; ++r) {
                auto& d = ring->entries[r % ring->entries.size()];
                writeDetail(out, d, ring->id);
                ring->read.store(r + 1, std::memory_order_release);
            }
        }
        writeCost += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - began;
    }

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
        if (event.thread) {
            std::fprintf(out, ",\"thread\":%llu", event.thread);
        }
        if (event.queue) {
            std::fprintf(out, ",\"queue\":%llu", event.queue);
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
            for (size_t i = 0; i < capacity && consume(); ++i) {}
            details();
            if (std::chrono::steady_clock::now() >= next) {
                sample();
                next = std::chrono::steady_clock::now() + 250ms;
            }
            if (head.load(relaxed) == tail.load(relaxed)) {
                std::this_thread::sleep_for(2ms);
            }
        }
        details();
        if (logCount.load()) {
            Tick cost = 0;
            for (auto& slot : logs) {
                if (auto log = slot.load()) {
                    cost += log->cost.load(relaxed);
                }
            }
            std::fprintf(output.get(),
                         "{\"event\":\"overhead\",\"ts_ns\":%llu,\"records\":%llu,\"samples\":%llu,"
                         "\"producer_ns\":%llu,\"writer_cpu_ns\":%llu,\"lost\":%llu}\n",
                         now(), records, samples, cost, writeCost, lost.load());
        }
        while (consume()) {}
        sample();
        std::fprintf(
            output.get(),
            "{\"event\":\"end\",\"ts_ns\":%llu,\"dropped\":%llu,\"unconfirmed_displays\":%llu}\n",
            now(), dropped.load(), outstanding.load());
    }
};

GuestThread::GuestThread(Events* events) : prior_(active_) {
    active_ = events && events->deep() ? events : nullptr;
    if (active_ && !prior_) {
        if (auto ring = active_->writer_->local()) {
            if (!ring->guest.load(relaxed)) {
                ring->guest.store(mach_thread_self(), relaxed);
            }
            ring->enrolled.store(true, std::memory_order_release);
        }
    }
}
GuestThread::~GuestThread() {
    if (active_ && !prior_) {
        if (auto ring = active_->writer_->local()) {
            ring->enrolled.store(false, std::memory_order_release);
        }
    }
    active_ = prior_;
}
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
void Events::detail(Activity activity, Tick frame, Tick command, Tick start, Tick end, Tick cpu,
                    Tick amount) noexcept {
    if (!deep() || end < start || activity >= Activity::count) {
        return;
    }
    auto began = now();
    auto* ring = writer_->local();
    auto n = ring ? ring->write.load(relaxed) : 0;
    if (!ring || n - ring->read.load(std::memory_order_acquire) >= ring->entries.size()) {
        writer_->lost.fetch_add(1, relaxed);
        return;
    }
    auto& d = ring->entries[n % ring->entries.size()];
    d.activity = activity;
    d.frame = frame;
    d.command = command;
    d.start = start;
    d.end = end;
    d.cpu = cpu;
    d.amount = amount;
    d.depth = 0;
    // Cooperative samples: collect PCs only at scoped CPU boundaries. Do not
    // suspend the guest or symbolize stacks under renderer locks.
    if (activity < Activity::gpuVertex && end > start && began >= ring->nextSample) {
        ring->nextSample = began + 4'000'000;
        d.depth = backtrace(d.pcs, static_cast<int>(std::size(d.pcs)));
    }
    ring->write.store(n + 1, std::memory_order_release);
    ring->cost.fetch_add(now() - began, relaxed);
}
void Events::mark(Activity activity, Tick amount) noexcept {
    if (deep()) {
        auto t = now();
        detail(activity, 0, 0, t, t, 0, amount);
    }
}
void Events::upload(Tick bytes) noexcept {
    mark(Activity::transfer, bytes);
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
    events_.mark(Activity::allocation, bytes);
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
    events_.mark(Activity::release, bytes_);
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
    thread_ = threadID();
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
    event.command = command_;
    event.thread = threadID() == thread_ ? thread_ : 0;
    events_->push(event);
    events_ = nullptr;
}
} // namespace martini
