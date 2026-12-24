#include "profiler.h"

#include "scenario/recorder.h"

#include <_time.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/host_info.h>
#include <mach/kern_return.h>
#include <mach/mach_host.h>
#include <mach/mach_init.h>
#include <mach/mach_port.h>
#include <mach/message.h>
#include <mach/vm_statistics.h>
#include <mutex>
#include <pthread.h>
#include <sys/fcntl.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace martini::profile {

MartiniBlock schedule(uint64_t age, bool cycle, bool freeze) {
    constexpr auto warm = 12 * second;
    if (!cycle && !freeze) {
        return {MpAdaptive, 0, false};
    }
    if (age < warm) {
        return {MpAdaptive, 0, true};
    }
    const auto since = age - warm;
    if (!cycle) {
        return {MpFrozen, 1, since < second};
    }
    // Counterbalance the ordering of the treatments. Wall-time blocks don't
    // accelerate in fast scenes. Exclude one second for in-flight work.
    constexpr auto length = 8 * second;
    constexpr std::array order{
        MpInterpreter, MpFrozen, MpAdaptive, MpFrozen, MpInterpreter, MpAdaptive};
    const auto index = since / length;
    return {order[index % order.size()], static_cast<uint32_t>(index + 1), since % length < second};
}

} // namespace martini::profile

namespace {
using martini::profile::second;

bool option(const char* key, const char* expected) {
    const auto* value = std::getenv(key);
    return value != nullptr && std::strcmp(value, expected) == 0;
}

std::atomic<bool> enabled{};
std::atomic<uint64_t> treatment{};
bool cycle = false;
bool freeze = false;
bool jit = false;

void select_block(uint64_t age) {
    auto plan = martini::profile::schedule(age, cycle, freeze);
    if (const int arm = scene_arm(); arm >= 0) {
        plan = {arm != 0 ? MpAdaptive : MpInterpreter, 0, false}; // A scene run picks the side.
    }
    if (!jit) {
        plan = {MpInterpreter, 0, false};
    }
    treatment.store((uint64_t{plan.number} << 8U) | (plan.exclude ? 4U : 0U) | plan.mode);
}

uint64_t thread_id() {
    uint64_t id = 0;
    pthread_threadid_np(nullptr, &id);
    return id;
}

uint64_t cpu_clock() {
    return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
}

bool write_all(int fd, const void* data, size_t size) {
    auto* bytes = static_cast<const char*>(data);
    while (size != 0) {
        const auto written = write(fd, bytes, size);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            enabled.store(false);
            std::perror("martini: trace write failed");
            return false;
        }
        bytes += written;
        size -= static_cast<size_t>(written);
    }
    return true;
}

// Only the writer touches the file. The lock protects a buffer swap or a
// single fixed-size copy, never allocation, a system query or disk I/O.
class Recorder {
public:
    ~Recorder() {
        if (writer_.joinable()) {
            enabled.store(false);
            writer_.join();
        }
        if (fd_ >= 0) {
            close(fd_);
        }
    }

    void start(const char* path) {
        fd_ = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            std::perror("martini: cannot create new trace");
            return;
        }
        const auto now = martini_clock();
        const MartiniEvent header{now,
                                  now,
                                  clock_gettime_nsec_np(CLOCK_REALTIME),
                                  thread_id(),
                                  martini::profile::magic,
                                  static_cast<uint64_t>(getpid()),
                                  MpHeader,
                                  sizeof(MartiniEvent)};
        if (!write_all(fd_, &header, sizeof(header))) {
            return;
        }
        enabled.store(true);
        writer_ = std::thread([this] {
            run();
        });
        std::fprintf(stderr, "martini: profiling %s (uptime ns, thread CPU ns)\n", path);
    }

    void append(MartiniEvent event) {
        const std::lock_guard lock(mutex_);
        auto& current = buffers_[active_];
        if (used_ == current.size()) {
            ++lost_;
            return;
        }
        current[used_++] = event;
    }

private:
    void system_sample() {
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        const auto host = mach_host_self();
        const auto ok =
            host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
        mach_port_deallocate(mach_task_self(), host);
        const auto now = martini_clock();
        if (ok == KERN_SUCCESS) {
            append({now,
                    now,
                    vm.decompressions,
                    vm.swapins,
                    vm.pageins,
                    vm.compressions,
                    MpSystem,
                    vm.compressor_page_count});
        }
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            append({now,
                    now,
                    static_cast<uint64_t>(usage.ru_nvcsw),
                    static_cast<uint64_t>(usage.ru_nivcsw),
                    static_cast<uint64_t>(usage.ru_majflt),
                    static_cast<uint64_t>(usage.ru_minflt),
                    MpProcess,
                    0});
        }
        xsw_usage swap{};
        size_t bytes = sizeof(swap);
        if (sysctlbyname("vm.swapusage", &swap, &bytes, nullptr, 0) == 0) {
            append({now, now, 0, 0, vm.swapouts, swap.xsu_used, MpSwap, 0});
        }
    }

    bool flush(bool last) {
        std::unique_lock lock(mutex_);
        const auto& batch = buffers_[active_];
        const auto size = used_;
        const auto lost = lost_;
        active_ ^= 1U;
        used_ = 0;
        lock.unlock();
        const auto now = martini_clock();
        const MartiniEvent health{
            now, now, cpu_clock(), thread_id(), lost, size, last ? MpEnd : MpHealth, 0};
        return write_all(fd_, batch.data(), size * sizeof(MartiniEvent)) &&
               write_all(fd_, &health, sizeof(health));
    }

    void run() {
        pthread_setname_np("martini.trace");
        unsigned tick = 0;
        while (enabled.load()) {
            if (tick++ % 10 == 0) {
                system_sample();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            if (!flush(false)) {
                return;
            }
        }
        flush(true);
    }

    int fd_ = -1;
    std::mutex mutex_;
    std::thread writer_;
    std::array<std::array<MartiniEvent, 16384>, 2> buffers_{};
    size_t active_ = 0;
    size_t used_ = 0;
    uint64_t lost_ = 0;
};

Recorder& recorder() {
    static Recorder sink;
    return sink;
}

void initialize() {
    jit = option("MARTINI_JIT", "1");
    cycle = option("MARTINI_MODE", "blocks");
    freeze = option("MARTINI_MODE", "frozen");
    select_block(0);
    const auto* path = std::getenv("MARTINI_TRACE");
    if (path == nullptr || *path == '\0') {
        return;
    }
    recorder().start(path);
    if (!enabled.load()) {
        return;
    }
    const auto start = martini_clock();
    for (unsigned i = 0; i < 128; ++i) {
        martini_end_span(martini_begin_span(), MpCalibration, i, 0);
    }
    const auto end = martini_clock();
    martini_event({start, end, 0, 0, 128, end - start, MpCalibration, 1});
}
} // namespace

void martini_profile_init() try {
    static std::once_flag once;
    std::call_once(once, initialize);
} catch (...) {
    enabled.store(false);
    std::fputs("martini: trace initialization failed\n", stderr);
}

bool martini_tracing() {
    return enabled.load(std::memory_order_relaxed);
}

MartiniBlock martini_block() {
    const auto state = treatment.load();
    return {
        static_cast<uint32_t>(state & 3U), static_cast<uint32_t>(state >> 8U), (state & 4U) != 0};
}

void martini_event(MartiniEvent event) {
    if (!martini_tracing()) {
        return;
    }
    if (event.start == 0) {
        event.end = event.start = martini_clock();
    }
    event.thread = thread_id();
    recorder().append(event);
}

MartiniStamp martini_begin_span() {
    if (!martini_tracing()) {
        return {};
    }
    return {martini_clock(), cpu_clock()};
}

void martini_end_span(MartiniStamp stamp, uint32_t phase, uint64_t id, uint64_t value) {
    if (stamp.wall != 0) {
        const auto cpu = cpu_clock();
        martini_event({stamp.wall, martini_clock(), cpu - stamp.cpu, 0, id, value, phase, 0});
    }
}

void martini_rust(uint64_t request[6]) {
    if (request == nullptr || request[0] != 0x4d505201 || request[1] > MpRecording ||
        !martini_tracing()) {
        return;
    }
    if (request[4] == 0) {
        const auto stamp = martini_begin_span();
        request[4] = stamp.wall;
        request[5] = stamp.cpu;
        return;
    }
    martini_end_span(
        {request[4], request[5]}, static_cast<uint32_t>(request[1]), request[2], request[3]);
}

void martini_gpu(
    uint32_t phase, uint64_t id, uint64_t commit, double start, double end, int error) {
    if (commit == 0) {
        return;
    }
    const auto now = martini_clock();
    const bool valid = start > 0 && end > start && end <= static_cast<double>(now) / second + 0.001;
    if (error != 0 || !valid) {
        martini_event({now, now, 0, 0, id, commit, MpGpuInvalid, phase});
        return;
    }
    martini_event({static_cast<uint64_t>(start * second),
                   static_cast<uint64_t>(end * second),
                   0,
                   0,
                   id,
                   commit,
                   phase,
                   0});
}

void martini_presented(uint64_t frame) {
    const auto now = martini_clock();
    static const auto epoch = now;
    const auto block = martini_block();
    martini_event(
        {now, now, 0, 0, frame, block.number, MpFrame, block.mode | (block.exclude ? 4U : 0U)});
    select_block(now - epoch);
}
