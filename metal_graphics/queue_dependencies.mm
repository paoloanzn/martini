#include "queue_dependencies.hpp"

#include "telemetry/frame_events.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mach/mach_vm.h>
#include <map>
#include <objc/runtime.h>
#include <pthread.h>
#include <semaphore>
#include <set>
#include <sstream>
#include <string_view>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <system_error>
#include <utility>

// A command can outlive the guest queue and the device which recorded it.
// Retain the counters and event in the handler, never the device or queue.
@interface MartiniQueueSerial : NSObject {
  @public
    id<MTLSharedEvent> order;
    std::atomic_bool ordered;
    std::atomic_uint64_t submitted, pending;
    std::shared_ptr<std::atomic_uint64_t> committed;
}
@end
@implementation MartiniQueueSerial
@end
struct MartiniOwedFill {
    id<MTLBuffer> buffer;
    size_t offset, length;
    uint8_t value;
};
@interface MartiniCommandOwed : NSObject {
  @public
    id<MTLSharedEvent> progress;
    std::vector<std::string> marks;
    std::vector<MTLCommandBufferHandler> callbacks;
    std::vector<MartiniOwedFill> fills;
    std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> signals;
}
@end
@implementation MartiniCommandOwed
@end
// native/title.rs: shadow just the writes that can overlap a memory wait.
// Associate them with the command so an abandoned encoding drops them too.
namespace {
using WriteRange = martini::xbox::QueueDependencies::WriteRange;
} // namespace
@interface MartiniTitleWrites : NSObject {
  @public
    std::vector<WriteRange> ranges;
}
@end
@implementation MartiniTitleWrites
@end
namespace martini::xbox {
namespace {
std::atomic_uint64_t queuesMade = 0;
MartiniQueueSerial* serialFor(id<MTLCommandQueue> queue) {
    return objc_getAssociatedObject(queue, &queuesMade);
}
MartiniCommandOwed* owedBy(id<MTLCommandBuffer> command) {
    static char key;
    MartiniCommandOwed* owed = objc_getAssociatedObject(command, &key);
    if (!owed) {
        owed = [MartiniCommandOwed new];
        objc_setAssociatedObject(command, &key, owed, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return owed;
}
// gfx.rs::Flight. The first path to remove a serial owns its callbacks;
// neither a late GPU report nor a second watchdog pass can pay them twice.
struct MetalFlights {
    struct Flight {
        uint64_t queue, since;
        MartiniCommandOwed* owed;
        uintptr_t identity;
        __weak id<MTLCommandBuffer> native;
        NSString* label;
        std::shared_ptr<std::atomic_uint64_t> scheduled;
        // A timeout supplies nil to the host callbacks. Capture the driver's
        // actual state separately, without retaining a command until recovery.
        void reportProgress(uint64_t serial) const {
            if (!owed->progress) {
                return;
            }
            auto completed = owed->progress.signaledValue;
            const auto& marks = owed->marks;
            std::fprintf(stderr,
                         "Metal checkpoints: serial=%llu completed=%llu total=%zu last=%s next=%s\n",
                         serial, completed, marks.size(),
                         completed && completed <= marks.size() ? marks[completed - 1].c_str() : "-",
                         completed < marks.size() ? marks[completed].c_str() : "-");
        }
        void report(uint64_t serial, uint64_t stamp) const {
            reportProgress(serial);
            id<MTLCommandBuffer> command = native;
            auto status = command ? long(command.status) : -1L;
            auto error = status == MTLCommandBufferStatusError ? command.error : nil;
            auto observed = scheduled ? scheduled->load(std::memory_order_relaxed) : 0;
            std::fprintf(stderr,
                         "Metal unreported: serial=%llu queue=%#llx buffer=%#lx "
                         "begin_ns=%llu elapsed_ns=%llu trace_schedule=%d scheduled_ns=%llu "
                         "native_status=%ld error=%ld label=%s detail=%s\n",
                         serial, queue, identity, since, stamp - since, int(bool(scheduled)),
                         observed, status, long(error.code), label.UTF8String ?: "-",
                         error.localizedDescription.UTF8String ?: "-");
            MetalQueue::encoderErrors(error, label.UTF8String ?: "-");
        }
        void pay(id<MTLCommandBuffer> command) const {
            // Only a terminal driver report can authorize recovery writes.
            // A missing callback does not mean the GPU stopped reading.
            if (command && command.status == MTLCommandBufferStatusError) {
                for (const auto& fill : owed->fills) {
                    auto* bytes = static_cast<uint8_t*>(fill.buffer.contents);
                    std::memset(bytes + fill.offset, fill.value, fill.length);
                }
                std::atomic_thread_fence(std::memory_order_release);
                for (auto& [event, value] : owed->signals) {
                    if (event.signaledValue < value) {
                        event.signaledValue = value;
                    }
                }
            }
            if (!command) {
                // The command still owns these captures until Metal releases
                // it. Notify the host without recycling their backing early.
                for (auto handler : owed->callbacks) {
                    handler(nil);
                }
                return;
            }
            owed->fills.clear();
            owed->signals.clear();
            auto callbacks = std::move(owed->callbacks);
            for (auto handler : callbacks) {
                handler(command);
            }
        }
    };
    std::mutex lock;
    std::condition_variable_any changed;
    uint64_t next = 1;
    std::set<uint64_t> unfinished;
    std::map<uint64_t, Flight> active;
    struct Failure {
        uint64_t queue, serial, stamp;
    };
    std::deque<Failure> failures;
    std::deque<std::pair<uint64_t, double>> ends;
    std::jthread watch;
    void run(std::stop_token stop) {
        pthread_setname_np("martini Metal completions");
        std::unique_lock guard(lock);
        while (!stop.stop_requested()) {
            changed.wait(guard, stop, [&] { return !active.empty(); });
            if (stop.stop_requested()) {
                break;
            }
            auto until = active.begin()->second.since + 30'000'000'000ULL;
            if (!failures.empty()) {
                until = std::min<uint64_t>(until, now() + 250'000'000);
            }
            auto at = now();
            if (at < until) {
                changed.wait_for(guard, std::chrono::nanoseconds(until - at));
            }
            if (!active.empty()) {
                guard.unlock();
                @autoreleasepool {
                    recover(false);
                }
                guard.lock();
            }
        }
    }
    ~MetalFlights() {
        if (watch.joinable()) {
            watch.request_stop();
            changed.notify_all();
            watch.join();
        }
    }
    uint64_t begin(id<MTLCommandBuffer> command) {
        static const bool trace =
            std::string_view(std::getenv("MARTINI_TRACE_COMMAND_SCHEDULE") ?: "") == "1";
        std::shared_ptr<std::atomic_uint64_t> scheduled;
        if (trace) {
            scheduled = std::make_shared<std::atomic_uint64_t>(0);
            [command addScheduledHandler:^(id<MTLCommandBuffer>) {
                scheduled->store(now(), std::memory_order_relaxed);
            }];
        }
        NSString* label = [command.label copy];
        auto identity = reinterpret_cast<uintptr_t>((__bridge void*)command);
        std::scoped_lock guard(lock);
        auto queue = reinterpret_cast<uint64_t>((__bridge void*)command.commandQueue);
        auto owed = owedBy(command);
        if (!watch.joinable()) {
            watch = std::jthread([this](std::stop_token token) { run(token); });
        }
        active.emplace(next,
                       Flight{queue, now(), owed, identity, command, label, std::move(scheduled)});
        if (active.size() == 1) {
            changed.notify_all();
        }
        unfinished.insert(next);
        return next++;
    }
    void finish(uint64_t serial, id<MTLCommandBuffer> command) {
        static const bool trace =
            std::getenv("MARTINI_TRACE_EARLY_REUSE") || std::getenv("MARTINI_TRACE_DRAW_TABLES");
        std::unique_lock guard(lock);
        auto entry = active.extract(serial);
        if (entry.empty()) {
            // The watchdog already notified the host. This is the first
            // actual completion, not a second payment of those callbacks.
            unfinished.erase(serial);
            changed.notify_all();
            return;
        }
        if (command.status == MTLCommandBufferStatusError) {
            failures.push_back({entry.mapped().queue, serial, now()});
        }
        if (trace) {
            if (ends.size() == 512) {
                ends.pop_front();
            }
            auto end = command.GPUEndTime;
            ends.emplace_back(serial, end > 0 ? end : double(now()) / 1e9);
        }
        guard.unlock();
        if (command.status == MTLCommandBufferStatusError) {
            entry.mapped().reportProgress(serial);
        }
        entry.mapped().pay(command);
        guard.lock();
        unfinished.erase(serial);
        changed.notify_all();
    }
    bool expired(uint64_t serial, const Flight& f, uint64_t stamp) const {
        if (stamp - f.since >= 30'000'000'000ULL) {
            return true;
        }
        return std::ranges::any_of(failures, [&](const Failure& error) {
            return f.queue == error.queue && serial < error.serial &&
                   stamp - error.stamp >= 5'000'000'000ULL;
        });
    }
    size_t recover(bool all) {
        std::vector<std::pair<uint64_t, Flight>> lost;
        std::unique_lock guard(lock);
        auto stamp = now();
        for (auto it = active.begin(); it != active.end();) {
            if (!all && !expired(it->first, it->second, stamp)) {
                ++it;
                continue;
            }
            // Keep the command in unfinished until the native callback.
            lost.emplace_back(it->first, std::move(it->second));
            it = active.erase(it);
        }
        while (!failures.empty() &&
               (active.empty() || failures.front().serial <= active.begin()->first)) {
            failures.pop_front();
        }
        guard.unlock();
        if (!lost.empty()) {
            std::fprintf(stderr,
                         "Metal: recovering %zu unreported command buffers; their draws are lost\n",
                         lost.size());
            for (auto& [serial, item] : lost) {
                item.report(serial, stamp);
                item.pay(nil);
            }
            changed.notify_all();
        }
        return lost.size();
    }
};
const auto flights = std::make_shared<MetalFlights>();
} // namespace
uint64_t MetalQueue::made() {
    return queuesMade.load(std::memory_order_relaxed);
}
id<MTLCommandQueue> MetalQueue::make(id<MTLDevice> device, bool ordered) {
    auto queue = [device newCommandQueueWithMaxCommandBufferCount:256] ?: [device newCommandQueue];
    if (!queue) {
        return nil;
    }
    auto n = ++queuesMade;
    if (n >= 64 && !(n & (n - 1))) {
        std::fprintf(stderr, "Metal command queues made: %llu\n", n);
    }
    auto state = [MartiniQueueSerial new];
    state->order = [device newSharedEvent];
    if (!state->order) {
        return nil;
    }
    state->ordered = ordered;
    objc_setAssociatedObject(queue, &queuesMade, state, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return queue;
}
void MetalQueue::onRetire(id<MTLCommandBuffer> command, MTLCommandBufferHandler handler) {
    owedBy(command)->callbacks.push_back(handler);
}
void MetalQueue::owe(id<MTLCommandBuffer> command, id<MTLSharedEvent> event, uint64_t value) {
    owedBy(command)->signals.emplace_back(event, value);
}
void MetalQueue::oweFill(id<MTLCommandBuffer> command, id<MTLBuffer> buffer, size_t offset,
                         size_t length, uint8_t value) {
    if (buffer.storageMode == MTLStorageModeShared && length && offset <= buffer.length &&
        length <= buffer.length - offset && buffer.contents) {
        owedBy(command)->fills.push_back({buffer, offset, length, value});
    }
}
// Only GPU execution advances this event. Keep it separate from guest
// signals, which recovery may satisfy on the CPU to unblock dependent work.
id<MTLSharedEvent> MetalQueue::checkpoint(id<MTLCommandBuffer> command, std::string label) {
    auto state = owedBy(command);
    if (!state->progress) {
        state->progress = [command.device newSharedEvent];
        if (!state->progress) {
            return nil;
        }
    }
    state->marks.push_back(std::move(label));
    [command encodeSignalEvent:state->progress value:state->marks.size()];
    return state->progress;
}
// The driver can report an error before invoking the completion handler.
// Share encoder evidence between the native and timed-out retirement paths.
void MetalQueue::encoderErrors(NSError* error, const char* command) {
    id<MTLCommandBufferEncoderInfo> lastCompleted = nil, firstPending = nil;
    auto report = [&](id<MTLCommandBufferEncoderInfo> item) {
        if (item) {
            std::fprintf(stderr, "Metal encoder state=%ld %s (%s)\n", long(item.errorState),
                         item.label.UTF8String ?: "unlabeled", command);
        }
    };
    for (id<MTLCommandBufferEncoderInfo> item in error
             .userInfo[MTLCommandBufferEncoderInfoErrorKey]) {
        auto state = item.errorState;
        if (state == MTLCommandEncoderErrorStateFaulted ||
            state == MTLCommandEncoderErrorStateAffected) {
            report(item);
        } else if (state == MTLCommandEncoderErrorStateCompleted) {
            lastCompleted = item;
        } else if (state == MTLCommandEncoderErrorStatePending && !firstPending) {
            firstPending = item;
        }
    }
    report(lastCompleted);
    report(firstPending);
}
size_t MetalQueue::recoverLost() {
    return flights->recover(false);
}
bool MetalQueue::drain(const std::function<void()>& service) {
    using namespace std::chrono;
    auto deadline = steady_clock::now() + seconds(30);
    std::unique_lock guard(flights->lock);
    while (!flights->unfinished.empty()) {
        if (steady_clock::now() >= deadline) {
            std::fprintf(stderr, "Metal: %zu commands have no native completion at shutdown\n",
                         flights->unfinished.size());
            guard.unlock();
            flights->recover(true);
            return false;
        }
        if (service) {
            guard.unlock();
            service();
            guard.lock();
        }
        auto until = service ? std::min(deadline, steady_clock::now() + milliseconds(1)) : deadline;
        flights->changed.wait_until(guard, until, [] { return flights->unfinished.empty(); });
    }
    return true;
}
void MetalQueue::committing(id<MTLCommandBuffer> command) {
    if (!command) {
        return;
    }
    auto owner = serialFor(command.commandQueue);
    if (owner) {
        ++owner->pending;
        if (owner->ordered) {
            auto value = ++owner->submitted;
            [command encodeSignalEvent:owner->order value:value];
            owe(command, owner->order, value);
        }
    }
    auto work = flights;
    auto serial = work->begin(command);
    [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (owner) {
            --owner->pending;
        }
        work->finish(serial, done);
    }];
}
std::optional<std::pair<uint64_t, uint64_t>> MetalQueue::progress(id<MTLCommandQueue> queue) {
    auto owner = serialFor(queue);
    if (!owner || !owner->ordered) {
        return {};
    }
    return std::pair{owner->submitted.load(), owner->order.signaledValue};
}
uint64_t MetalQueue::inFlight(id<MTLCommandQueue> queue) {
    if (auto pair = progress(queue)) {
        return pair->first - std::min(pair->first, pair->second);
    }
    auto owner = serialFor(queue);
    return owner ? owner->pending.load() : 0;
}
uint64_t MetalQueue::workMark() {
    std::scoped_lock guard(flights->lock);
    return flights->next;
}
bool MetalQueue::workDone(uint64_t before) {
    std::scoped_lock guard(flights->lock);
    return flights->unfinished.empty() || *flights->unfinished.begin() >= before;
}
size_t MetalQueue::unfinished(uint64_t begin, uint64_t end) {
    if (begin >= end) {
        return 0;
    }
    std::scoped_lock guard(flights->lock);
    return std::distance(flights->unfinished.lower_bound(begin),
                         flights->unfinished.lower_bound(end));
}
std::optional<double> MetalQueue::lastEnd(uint64_t begin, uint64_t end) {
    std::scoped_lock guard(flights->lock);
    std::optional<double> latest;
    for (auto [serial, time] : flights->ends) {
        if (begin <= serial && serial < end) {
            latest = std::max(latest.value_or(0), time);
        }
    }
    return latest;
}
uint64_t MetalQueue::globalInFlight() {
    std::scoped_lock guard(flights->lock);
    return flights->unfinished.size();
}
namespace {
std::string_view trimmed(const char* setting) {
    constexpr std::string_view space = " \t\n\v\r\f";
    std::string_view text(setting ? setting : "");
    auto first = text.find_first_not_of(space);
    return first == text.npos ? std::string_view{}
                              : text.substr(first, text.find_last_not_of(space) - first + 1);
}
bool metalOption(const char* key) {
    auto text = trimmed(std::getenv(key));
    if (text.starts_with('-') || text.starts_with('+')) {
        text.remove_prefix(1);
    }
    return text.find_first_not_of("0123456789") == text.npos &&
           text.find_first_not_of('0') != text.npos;
}
uint64_t unsignedValue(std::string_view text) {
    if (text.empty()) {
        return 0;
    }
    uint64_t value = 0;
    auto end = text.data() + text.size();
    auto [rest, error] = std::from_chars(text.data(), end, value);
    return rest == end && error == std::errc{} ? value : 0;
}
uint64_t pretendMemory() {
    static auto size = unsignedValue(trimmed(std::getenv("MARTINI_PRETEND_MEMORY_GB")));
    return size <= 1024 ? size << 30 : 0;
}
std::atomic_uint64_t evictions = 0, outsideBuffers = 0;
} // namespace
struct MetalResidency {
    // Pool buffers retain the allocation, not the guest virtual mapping. Keep
    // only weak references here, so cache entries never pin physical pages.
    struct Registration {
        std::weak_ptr<uint8_t> owner;
        std::weak_ptr<MetalBuffer> wrapped;
    };
    std::mutex registrationsLock;
    std::map<std::pair<uintptr_t, size_t>, Registration> registrations;
    unsigned registered = 0;
    // Key by physical end and length: roots at different offsets in the same
    // mapped run have a common end. Exact registrations remain distinct.
    MetalBackend::Buffer lookup(uintptr_t end, size_t bytes, const std::shared_ptr<uint8_t>& owner,
                                bool allowSuffix) {
        for (auto it = registrations.lower_bound({end, bytes}); it != registrations.end(); ++it) {
            auto [limit, length] = it->first;
            if (limit != end || (!allowSuffix && length != bytes) || length - bytes > UINT32_MAX) {
                break;
            }
            auto& entry = it->second;
            if (entry.owner.owner_before(owner) || owner.owner_before(entry.owner)) {
                continue;
            }
            if (auto match = entry.wrapped.lock()) {
                return match;
            }
        }
        return {};
    }
    std::mutex lock;
    id<MTLResidencySet> pool = nil;
    bool request = metalOption("MARTINI_METAL_REQUEST_RESIDENCY");
    MetalBackend::Counts counts;
    std::shared_ptr<std::atomic_uint64_t> committed = std::make_shared<std::atomic_uint64_t>(0);
    bool reportsPasses = false;
    std::unordered_map<uint64_t, std::string> fills;
    std::unordered_map<uint32_t, std::string> pipelines;
    uint64_t gateStamp = 0;
    std::atomic_uint64_t gateDispatches = 0;
    std::unordered_map<uint64_t, MetalBackend::Prepared> structures;
    std::once_flag createRayPipeline;
    id<MTLComputePipelineState> rayPipeline = nil;
    uint64_t lastTitle = 0;
    uint32_t topRefits = 0;
};
uint64_t MetalBuffer::evicted() {
    return evictions.load(std::memory_order_relaxed);
}
uint64_t MetalBuffer::outside() {
    return outsideBuffers.load(std::memory_order_relaxed);
}
MetalBuffer::MetalBuffer(id<MTLBuffer> memory, bool isPool)
    : buffer(memory), base(reinterpret_cast<uint64_t>(memory.contents)), length(memory.length),
      pool(isPool) {}
uint64_t MetalBuffer::address(uint64_t location) const {
    auto start = gpu.load(std::memory_order_relaxed);
    if (!start) {
        start = buffer.gpuAddress;
        gpu.store(start, std::memory_order_relaxed);
    }
    auto offset = location - base;
    if (offset >= length) {
        ++outsideBuffers;
    }
    return start + offset;
}
namespace {
struct ResidencyTimer {
    static bool enabled() {
        static const bool trace = metalOption("MARTINI_TRACE_RESIDENCY");
        return trace;
    }
    struct Measurement {
        size_t count = 0;
        double total = 0, longest = 0;
    };
    std::mutex lock;
    uint64_t previous = now();
    size_t size = 0, allocations = 0;
    std::map<std::string_view, Measurement> calls;
    void record(std::string_view name, id<MTLResidencySet> set, uint64_t start) {
        auto stamp = now();
        auto ms = double(stamp - start) / 1e6;
        std::scoped_lock guard(lock);
        auto& m = calls[name];
        ++m.count;
        m.total += ms;
        m.longest = std::max(m.longest, ms);
        if (ms > 50) {
            std::fprintf(stderr, "Metal residency: slow %s %.1f ms\n", name.data(), ms);
        }
        if (set) {
            size = set.allocatedSize >> 20;
            allocations = set.allocationCount;
        }
        if (stamp > previous && stamp - previous >= 1'000'000'000) {
            std::fprintf(stderr, "Metal residency: %zu MiB %zu allocations", size, allocations);
            for (auto& [kind, entry] : calls) {
                std::fprintf(stderr, " %s %zux %.0f/%.0fms", kind.data(), entry.count, entry.total,
                             entry.longest);
            }
            std::fputc('\n', stderr);
            calls.clear();
            previous = stamp;
        }
    }
};
ResidencyTimer& residencyTimer() {
    static ResidencyTimer timer;
    return timer;
}
void residencyTimed(const char* name, id<MTLResidencySet> set, auto operation) {
    if (!ResidencyTimer::enabled()) {
        return operation();
    }
    auto& timer = residencyTimer();
    auto start = now();
    operation();
    timer.record(name, set, start);
}
// Count registrations, not unique pages: overlapping Metal buffers each contribute
// their own length, even after the last C++ wrapper has been dropped.
struct PoolTrace {
    enum Kind { wrap, alias, stitch };
    struct Counts {
        size_t live = 0, peak = 0, active = 0, registrations = 0;
        void record(size_t bytes, bool added) {
            if (added) {
                live += bytes;
                peak = std::max(peak, live);
                ++active;
                ++registrations;
            } else {
                live -= bytes;
                --active;
            }
        }
    };
    std::mutex lock;
    Counts total, kinds[3];
    uint64_t previous = 0;
    void record(Kind kind, size_t bytes, bool added) {
        std::unique_lock guard(lock);
        auto bucket = total.peak >> 29;
        total.record(bytes, added);
        kinds[kind].record(bytes, added);
        auto stamp = now();
        if (bucket == (total.peak >> 29) && stamp - previous < 1'000'000'000) {
            return;
        }
        previous = stamp;
        auto all = total, w = kinds[wrap], a = kinds[alias], s = kinds[stitch];
        guard.unlock();
        std::fprintf(stderr,
                     "Metal pool: ns=%llu live_bytes/peak_bytes/active/registrations "
                     "total=%zu/%zu/%zu/%zu wrap=%zu/%zu/%zu/%zu alias=%zu/%zu/%zu/%zu "
                     "stitch=%zu/%zu/%zu/%zu\n",
                     stamp, all.live, all.peak, all.active, all.registrations, w.live, w.peak,
                     w.active, w.registrations, a.live, a.peak, a.active, a.registrations, s.live,
                     s.peak, s.active, s.registrations);
    }
};
id<MTLBuffer> newPoolBuffer(id<MTLDevice> device, void* base, size_t bytes, PoolTrace::Kind kind,
                            void (^done)(void*, NSUInteger)) NS_RETURNS_RETAINED {
    static const bool trace = trimmed(std::getenv("MARTINI_TRACE_POOL")) == "1";
    if (!trace) {
        return [device newBufferWithBytesNoCopy:base
                                         length:bytes
                                        options:MTLResourceStorageModeShared
                                    deallocator:done];
    }
    // Metal callbacks can outlive the backend. Arm the debit only after a successful creation.
    [[clang::no_destroy]] static PoolTrace stats;
    __block bool registered = false;
    auto memory = [device newBufferWithBytesNoCopy:base
                                            length:bytes
                                           options:MTLResourceStorageModeShared
                                       deallocator:^(void* ptr, NSUInteger length) {
                                           if (registered) {
                                               stats.record(kind, bytes, false);
                                           }
                                           if (done) {
                                               done(ptr, length);
                                           }
                                       }];
    if (memory) {
        stats.record(kind, bytes, true);
        registered = true;
    }
    return memory;
}
void noteAddress(id<MTLBuffer> buffer, const char* name) {
    static const bool watch = [] {
        auto text = trimmed(std::getenv("MARTINI_TRACE_GPU_FAILS"));
        auto mode = text.substr(0, text.find('/'));
        return mode == "times" || mode == "encoders";
    }();
    if (watch && buffer.length >= (16u << 20)) {
        std::fprintf(stderr, "Metal GPU watch: %s %llx %zu MiB\n", name, buffer.gpuAddress,
                     size_t(buffer.length >> 20));
    }
}
} // namespace
void MetalQueue::commit(id<MTLCommandBuffer> command) {
    committing(command);
    residencyTimed("commit", nil, [&] { [command commit]; });
    if (auto owner = serialFor(command.commandQueue); owner && owner->committed) {
        owner->committed->fetch_add(1, std::memory_order_relaxed);
    }
}
MetalBuffer::~MetalBuffer() {
    if (alive->exchange(false, std::memory_order_release)) {
        ++evictions;
    }
    if (resident) {
        std::scoped_lock guard(resident->lock);
        auto set = resident->pool;
        [set removeAllocation:buffer];
        residencyTimed("pool_commit", set, [&] { [set commit]; });
    }
}
MetalBackend::Buffer MetalBackend::registered(uintptr_t start, size_t bytes,
                                              const std::shared_ptr<uint8_t>& owner) const {
    if (!start || !owner || bytes > UINTPTR_MAX - start) {
        return {};
    }
    std::scoped_lock lock(sets_->registrationsLock);
    return sets_->lookup(start + bytes, bytes, owner, false);
}
MetalBackend::Buffer MetalBackend::wrap(void* base, size_t bytes, std::shared_ptr<uint8_t> owner,
                                        bool allowSuffix) const {
    if (!base || bytes > UINTPTR_MAX - uintptr_t(base)) {
        return {};
    }
    std::unique_lock lock(sets_->registrationsLock, std::defer_lock);
    MetalResidency::Registration* entry = nullptr;
    if (owner) {
        lock.lock();
        if (++sets_->registered % 1024 == 0) {
            std::erase_if(sets_->registrations,
                          [](const auto& pair) { return pair.second.wrapped.expired(); });
        }
        auto end = uintptr_t(base) + bytes;
        if (auto hit = sets_->lookup(end, bytes, owner, allowSuffix)) {
            return hit;
        }
        entry = &sets_->registrations[{end, bytes}];
    }
    auto memory =
        newPoolBuffer(device_, base, bytes, PoolTrace::wrap, ^(void*, NSUInteger) { (void)owner; });
    noteAddress(memory, "title memory");
    auto buffer = memory ? std::make_shared<MetalBuffer>(memory, true) : nullptr;
    if (entry) {
        *entry = {owner, buffer};
    }
    return buffer;
}
id<MTLBuffer> MetalBackend::alias(void* base, size_t bytes,
                                  std::shared_ptr<std::atomic_bool> released,
                                  std::shared_ptr<uint8_t> owner) const {
    if (!base) {
        return nil;
    }
    void (^done)(void*, NSUInteger) = nil;
    if (released || owner) {
        done = ^(void*, NSUInteger) {
            (void)owner;
            if (released) {
                released->store(true, std::memory_order_release);
            }
        };
    }
    auto memory = newPoolBuffer(device_, base, bytes, PoolTrace::alias, done);
    noteAddress(memory, "alias");
    return memory;
}
MetalBackend::Buffer MetalBackend::stitch(size_t bytes, std::span<const Piece> pieces) const {
    auto task = mach_task_self();
    mach_vm_address_t base = 0;
    if (!bytes || mach_vm_allocate(task, &base, bytes, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) {
        return {};
    }
    // The final Metal reference owns the remaps. A refused piece or buffer also unmaps them.
    std::shared_ptr<void> range(reinterpret_cast<void*>(base), [bytes](void* ptr) {
        mach_vm_deallocate(mach_task_self(), reinterpret_cast<uint64_t>(ptr), bytes);
    });
    for (auto [offset, source, length] : pieces) {
        if (offset > bytes || length > bytes - offset ||
            ((offset | length | uintptr_t(source)) % vm_page_size)) {
            return {};
        }
        auto dest = base + offset;
        vm_prot_t current = 0, maximum = 0;
        auto result = mach_vm_remap(task, &dest, length, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                                    task, reinterpret_cast<uint64_t>(source), false, &current,
                                    &maximum, VM_INHERIT_SHARE);
        if (result != KERN_SUCCESS || dest != base + offset) {
            return {};
        }
    }
    auto memory = newPoolBuffer(device_, range.get(), bytes, PoolTrace::stitch,
                                ^(void*, NSUInteger) { (void)range; });
    return memory ? std::make_shared<MetalBuffer>(memory) : nullptr;
}
MetalBackend::Buffer MetalBackend::host(size_t bytes) const {
    auto memory = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    noteAddress(memory, "host buffer");
    return memory ? std::make_shared<MetalBuffer>(memory) : nullptr;
}
MetalBackend::Mode MetalBackend::residencyMode(const char* setting, bool supported,
                                               uint64_t bytes) {
    if (!supported) {
        return {};
    }
    if (!setting) {
        return {true, bytes >= (48ull << 30)};
    }
    std::string_view mode(setting);
    if (mode == "0") {
        return {};
    }
    return {true, mode == "pool" || (mode != "heap" && bytes > (16ull << 30))};
}
uint64_t MetalBackend::physicalMemory() {
    if (auto size = pretendMemory()) {
        return size;
    }
    uint64_t bytes = 0;
    size_t size = sizeof(bytes);
    return sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) ? 0 : bytes;
}
std::optional<uint32_t> MetalBackend::freeMemory(uint64_t plainBytes) const {
    if (auto bytes = pretendMemory()) {
        auto available = bytes - std::min<uint64_t>(bytes, 5ull << 30);
        available -= std::min(available, plainBytes);
        available -= std::min(available, allocatedBytes());
        return uint32_t(available * 100 / bytes);
    }
    uint32_t level = 0;
    size_t size = sizeof(level);
    if (sysctlbyname("kern.memorystatus_level", &level, &size, nullptr, 0)) {
        return {};
    }
    return level;
}
std::optional<uint64_t> MetalBackend::freeDisk(const char* path) {
    struct statvfs space{};
    if (!path || statvfs(path, &space)) {
        return {};
    }
    return uint64_t(space.f_bavail) * space.f_frsize;
}
uint64_t MetalBackend::workingSet() const {
    uint64_t bytes = device_.recommendedMaxWorkingSetSize;
    return pretendMemory() ? std::min(bytes, pretendMemory() / 100 * 74) : bytes;
}
size_t MetalBackend::passLimit(std::optional<size_t> explicitCount, bool overlap, size_t passes) {
    return explicitCount.value_or(overlap && passes >= 16 ? passes / 2 + passes % 2 : 0);
}
size_t MetalBackend::passesPerBuffer(size_t passes) const {
    return passLimit(passes_, overlap_ && !reportsPasses() && MetalQueue::globalInFlight() < 20,
                     passes);
}
bool MetalBackend::reportsPasses() const {
    return sets_->reportsPasses;
}
uint64_t MetalBackend::commandBuffers() const {
    return sets_->committed->load(std::memory_order_relaxed);
}
size_t MetalBackend::alignment(MTLPixelFormat format, size_t element) {
    auto index = size_t(format);
    if (index >= alignments_.size()) {
        return std::max<size_t>(element,
                                [device_ minimumTextureBufferAlignmentForPixelFormat:format]);
    }
    auto& cached = alignments_[index];
    if (auto value = cached.load(std::memory_order_relaxed)) {
        return std::max<size_t>(element, value);
    }
    size_t value = [device_ minimumTextureBufferAlignmentForPixelFormat:format];
    if (value <= UINT16_MAX) {
        cached.store(std::max<size_t>(value, 1), std::memory_order_relaxed);
    }
    return std::max(element, value);
}
void MetalBackend::readOptions() {
    if (auto passes = std::getenv("MARTINI_PASSES_PER_BUFFER")) {
        passes_ = unsignedValue(passes);
    }
    overlap_ = trimmed(std::getenv("MARTINI_FRAME_OVERLAP")) == "1";
    auto timing = trimmed(std::getenv("MARTINI_PASS_TIMING"));
    sets_->reportsPasses = !timing.empty() && timing != "0" &&
                           [device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
    auto trace = std::getenv("MARTINI_TRACE_GPU_FAILS");
    auto text = trimmed(trace);
    auto slash = text.find('/');
    auto mode = text.substr(0, slash);
    if (mode == "times" || mode == "encoders") {
        every_ =
            slash == text.npos ? 1 : std::max<uint64_t>(1, unsignedValue(text.substr(slash + 1)));
        status_ = mode == "encoders";
    } else {
        fails_ = trace != nullptr;
        status_ = text != "names";
    }
}
bool MetalBackend::traceFails(uint64_t frame, bool status) const {
    return (!status || status_) && (fails_ || (every_ && frame % every_ == 0));
}
bool MetalBackend::open(id<MTLDevice> device) {
    device_ = device;
    bool supported = [device respondsToSelector:@selector(newResidencySetWithDescriptor:error:)];
    mode_ = residencyMode(std::getenv("MARTINI_METAL_RESIDENCY_SETS"), supported, physicalMemory());
    sets_ = std::make_shared<MetalResidency>();
    auto limit = unsignedValue(trimmed(std::getenv("MARTINI_METAL_RT_TOP_REFIT")));
    sets_->topRefits = limit > UINT32_MAX ? 0 : uint32_t(limit);
    readOptions();
    if (metalOption("MARTINI_TRACE_GATE")) {
        // Two five-word maximums followed by the four mesh record counters in selectRecords.
        gateStats_ = [device newBufferWithLength:14 * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
        if (gateStats_) {
            std::memset(gateStats_.contents, 0, gateStats_.length);
        }
    }
    defaultDepth_ = [device newDepthStencilStateWithDescriptor:[MTLDepthStencilDescriptor new]];
    return defaultDepth_ != nil;
}
void MetalBackend::withResidencySets(bool on, bool includePool) {
    bool supported =
        on && [device_ respondsToSelector:@selector(newResidencySetWithDescriptor:error:)];
    mode_ = {supported, supported && includePool};
}
void MetalBackend::withRequestedResidency(bool on) {
    sets_->request = on;
}
namespace {
bool finitePosition(const MetalBackend::Position& p) {
    return std::ranges::all_of(p, [](float x) { return std::isfinite(x); });
}
bool validRay(const MetalBackend::Ray& ray) {
    return finitePosition(ray.origin) && finitePosition(ray.direction) &&
           std::isfinite(ray.minimum) && std::isfinite(ray.maximum) && ray.minimum >= 0 &&
           ray.maximum >= ray.minimum && ray.mask <= 255 &&
           std::ranges::any_of(ray.direction, [](float x) { return std::isnormal(x); });
}
bool validInstance(const MetalBackend::Instance& instance) {
    const auto& m = instance.transform;
    if (instance.id > 0xffffff || instance.mask > 255 || instance.contribution > 0xffffff ||
        !std::ranges::all_of(m, [](float x) { return std::isfinite(x); })) {
        return false;
    }
    const float det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
                      m[2] * (m[4] * m[9] - m[5] * m[8]);
    return std::isfinite(det) && std::abs(det) > 1e-12f;
}
using Corners = std::array<uint32_t, 3>;
using Position = MetalBackend::Position;
using GeometryInput = MetalBackend::GeometryInput;
struct TriangleReader {
    const GeometryInput& input;
    const GeometryInput::Read& read;
    template <class T> bool fetch(uint64_t at, uint64_t delta, T& value) const {
        return at && delta <= UINT64_MAX - at && sizeof(value) <= UINT64_MAX - (at + delta) &&
               read(at + delta, {reinterpret_cast<uint8_t*>(&value), sizeof(value)});
    }
    bool packed(uint32_t primitive, Corners& corners) const {
        // Packed indices have a block table, one word per triangle and a
        // 16-bit index stream. Three seven-bit offsets select its corners.
        auto ib = input.indices;
        uint32_t header[3], word, record[4];
        if (!fetch(ib, 0, header) || primitive >= header[1]) {
            return false;
        }
        auto blocks = header[0] & 0x1ffff;
        uint64_t base = 12 + 16 * blocks;
        if (!fetch(ib, base + 4ull * primitive, word) || (word >> 21) >= blocks ||
            !fetch(ib, 12 + 16 * (word >> 21), record)) {
            return false;
        }
        base += 4ull * header[1];
        auto first = ((record[0] & 0x4000) << 2) | (record[1] & 0xffff);
        for (auto& index : corners) {
            uint16_t value;
            if (!fetch(ib, base + 2 * (first + (word & 127)), value)) {
                return false;
            }
            index = value;
            word >>= 7;
        }
        return true;
    }
    bool indices(uint32_t primitive, Corners& result) const {
        const auto count = input.indexFormat ? input.indexCount : input.vertexCount;
        if (primitive >= count / 3) {
            return false;
        }
        switch (input.indexFormat) {
        case 0:
            result = {3 * primitive, 3 * primitive + 1, 3 * primitive + 2};
            return true;
        case 42:
            return fetch(input.indices, 12ull * primitive, result);
        case 53:
            return packed(primitive, result);
        case 57: {
            uint16_t shortIndices[3];
            if (!fetch(input.indices, 6ull * primitive, shortIndices)) {
                return false;
            }
            std::ranges::copy(shortIndices, result.begin());
            return true;
        }
        default:
            return false;
        }
    }
    struct Quantization {
        Position offset;
        uint32_t mode;
        Position scale;
        uint32_t spare;
        Position decode(const uint32_t* words) const {
            uint32_t q[]{words[0] >> 8, (words[0] & 255) | ((words[1] & 65535) << 8),
                         words[1] >> 16};
            Position p;
            for (unsigned j = 0; j < 3; ++j) {
                p[j] = offset[j] + scale[j] * q[j];
            }
            if (mode == 0) {
                return {p[2], p[1], p[0]};
            }
            return mode == 1 ? Position{p[1], p[2], p[0]} : p;
        }
    } quant{};
    std::array<float, 12> matrix{};
    bool layout() {
        auto step = input.stride & 0x7fff;
        if (input.transform && !fetch(input.transform, 0, matrix)) {
            return false;
        }
        if (input.vertexFormat == 6) {
            return step >= sizeof(Position);
        }
        return input.vertexFormat == 16 && step >= 8 && input.vertices >= sizeof(quant) &&
               fetch(input.vertices - sizeof(quant), 0, quant);
    }
    bool vertex(uint32_t index, Position& p) const {
        auto delta = (input.stride & 0x7fff) * index;
        if (index >= input.vertexCount) {
            return false;
        }
        if (input.vertexFormat == 16) {
            uint32_t words[2];
            if (!fetch(input.vertices, delta, words)) {
                return false;
            }
            p = quant.decode(words);
        } else if (!fetch(input.vertices, delta, p)) {
            return false;
        }
        if (input.transform) {
            auto [x, y, z] = p;
            for (unsigned j = 0; j < 3; ++j) {
                const auto* row = matrix.data() + j * 4;
                p[j] = x * row[0] + y * row[1] + z * row[2] + row[3];
            }
        }
        return finitePosition(p);
    }
};
size_t validatedCount(std::span<const MetalBackend::Geometry> geometries) {
    size_t triangles = 0;
    for (auto geometry : geometries) {
        if (geometry.empty() || geometry.size() > (1u << 20) - triangles) {
            return 0;
        }
        for (const auto& triangle : geometry) {
            if (!std::ranges::all_of(triangle, finitePosition)) {
                return 0;
            }
        }
        triangles += geometry.size();
    }
    return triangles;
}
} // namespace
bool MetalBackend::GeometryInput::triangle(const Read& read, uint32_t primitive,
                                           Triangle& result) const {
    static_assert(sizeof(GeometryInput) == 56);
    TriangleReader reader{*this, read};
    Corners corners;
    if (type != 0 || !vertices || vertexCount < 3 || !reader.indices(primitive, corners) ||
        !reader.layout()) {
        return false;
    }
    if (stride & 0x8000) {
        std::swap(corners[0], corners[2]);
    }
    Triangle points;
    for (unsigned i = 0; i < 3; ++i) {
        if (!reader.vertex(corners[i], points[i])) {
            return false;
        }
    }
    result = points;
    return true;
}
MetalBackend::Prepared MetalBackend::buildTriangles(id<MTLCommandBuffer> command, uint64_t title,
                                                    std::span<const Geometry> geometries,
                                                    std::span<const Instance> instances) const {
    // Limit this path to a bounded, independently verifiable opaque scene.
    if (!device_.supportsRaytracing || command.device != device_ || !title || geometries.empty() ||
        geometries.size() > 4096 || instances.empty() || instances.size() > 65536 ||
        !std::ranges::all_of(instances, validInstance)) {
        return {};
    }
    auto triangles = validatedCount(geometries);
    if (!triangles) {
        return {};
    }

    auto bottom = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    auto parts = [NSMutableArray<MTLAccelerationStructureGeometryDescriptor*> array];
    auto vertices = [device_ newBufferWithLength:triangles * sizeof(Triangle)
                                         options:MTLResourceStorageModeShared];
    if (!vertices) {
        return {};
    }
    size_t offset = 0;
    for (auto geometry : geometries) {
        std::memcpy(static_cast<uint8_t*>(vertices.contents) + offset, geometry.data(),
                    geometry.size_bytes());
        auto part = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        part.vertexBuffer = vertices;
        part.vertexBufferOffset = offset;
        part.vertexFormat = MTLAttributeFormatFloat3;
        part.vertexStride = sizeof(Position);
        part.triangleCount = geometry.size();
        part.opaque = YES;
        [parts addObject:part];
        offset += geometry.size_bytes();
    }
    bottom.geometryDescriptors = parts;
    auto sizes = [device_ accelerationStructureSizesWithDescriptor:bottom];
    auto leaf = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    if (!leaf) {
        return {};
    }
    using Record = MTLAccelerationStructureUserIDInstanceDescriptor;
    std::vector<Record> records(instances.size());
    struct Header {
        MTLResourceID structure;
        uint64_t contributions;
    };
    auto side = [device_ newBufferWithLength:sizeof(Header) + instances.size() * sizeof(uint32_t)
                                     options:MTLResourceStorageModeShared];
    if (!side) {
        return {};
    }
    auto* header = static_cast<Header*>(side.contents);
    auto* contributions = reinterpret_cast<uint32_t*>(header + 1);
    for (size_t i = 0; i < instances.size(); ++i) {
        auto& record = records[i];
        const auto& m = instances[i].transform;
        for (unsigned c = 0; c < 4; ++c) {
            record.transformationMatrix.columns[c] = MTLPackedFloat3Make(m[c], m[c + 4], m[c + 8]);
        }
        record.mask = instances[i].mask;
        record.userID = instances[i].id;
        record.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
        record.intersectionFunctionTableOffset = 0;
        record.accelerationStructureIndex = 0;
        contributions[i] = instances[i].contribution;
    }

    auto top = [MTLInstanceAccelerationStructureDescriptor descriptor];
    top.instancedAccelerationStructures = @[ leaf ];
    top.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    top.instanceDescriptorStride = sizeof(Record);
    top.instanceCount = records.size();
    top.instanceDescriptorBuffer = [device_ newBufferWithBytes:records.data()
                                                        length:records.size() * sizeof(Record)
                                                       options:MTLResourceStorageModeShared];
    if (!top.instanceDescriptorBuffer) {
        return {};
    }
    auto upper = [device_ accelerationStructureSizesWithDescriptor:top];
    auto root = [device_ newAccelerationStructureWithSize:upper.accelerationStructureSize];
    auto scratch = [device_
        newBufferWithLength:std::max(sizes.buildScratchBufferSize, upper.buildScratchBufferSize)
                    options:MTLResourceStorageModePrivate];
    if (!root || !scratch) {
        return {};
    }
    // Tracked resources and distinct encoders order the dependency and
    // scratch reuse. The command retains build inputs through completion.
    auto build = [command accelerationStructureCommandEncoder];
    if (!build) {
        return {};
    }
    [build buildAccelerationStructure:leaf
                           descriptor:bottom
                        scratchBuffer:scratch
                  scratchBufferOffset:0];
    [build endEncoding];
    build = [command accelerationStructureCommandEncoder];
    if (!build) {
        return {};
    }
    [build buildAccelerationStructure:root
                           descriptor:top
                        scratchBuffer:scratch
                  scratchBufferOffset:0];
    [build endEncoding];
    *header = {root.gpuResourceID, side.gpuAddress + sizeof(Header)};
    auto result = std::make_shared<TopLevel>();
    result->title = title;
    result->header = side.gpuAddress;
    result->structure = root;
    result->places = side;
    result->offset = sizeof(Header);
    result->children.push_back(leaf);
    result->instanceCount = instances.size();
    result->recording = command;
    [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
        result->ready.store(done.status == MTLCommandBufferStatusCompleted);
    }];
    return result;
}
bool MetalBackend::TopLevel::valid(id<MTLDevice> device) const {
    return title && header && structure.device == device && places.device == device &&
           offset % sizeof(uint32_t) == 0 && offset < places.length && instanceCount &&
           instanceCount <= (places.length - offset) / sizeof(uint32_t) &&
           instanceCount <= UINT32_MAX && !children.empty() &&
           std::ranges::all_of(children, [&](auto child) { return child.device == device; });
}
void MetalBackend::TopLevel::bind(id<MTLComputeCommandEncoder> encoder, unsigned slot) const {
    [encoder setAccelerationStructure:structure atBufferIndex:18 + slot];
    [encoder setBuffer:places offset:offset atIndex:14 + slot];
    for (auto child : children) {
        [encoder useResource:child usage:MTLResourceUsageRead];
    }
}
id<MTLBuffer> MetalBackend::traceRays(id<MTLCommandBuffer> command, const Prepared& top,
                                      std::span<const Ray> rays) const {
    if (!device_.supportsRaytracing || command.device != device_ || !top || !top->valid(device_) ||
        (!top->ready.load() && command != top->recording) || rays.empty() ||
        rays.size() > (1u << 20)) {
        return nil;
    }
    if (!std::ranges::all_of(rays, validRay)) {
        return nil;
    }
    static_assert(sizeof(Ray) == 36 && sizeof(Hit) == 32);
    static NSString* const source = @R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Input { packed_float3 origin; float tmin; packed_float3 direction; float tmax; uint mask; };
struct Hit { float t, u, v; uint primitive, geometry, instance, user, contribution; };
kernel void closest(device const Input* rays [[buffer(0)]], device Hit* hits [[buffer(1)]],
                    constant uint& instanceCount [[buffer(2)]],
                    device const uint* contributions [[buffer(14)]],
                    instance_acceleration_structure scene [[buffer(18)]],
                    uint i [[thread_position_in_grid]]) {
    Input r = rays[i];
    intersector<triangle_data, instancing> search;
    search.assume_geometry_type(geometry_type::triangle);
    auto hit = search.intersect(ray(r.origin, r.direction, r.tmin, r.tmax), scene, r.mask);
    if (hit.type == intersection_type::none || hit.instance_id >= instanceCount) {
        hits[i] = Hit{-1, 0, 0, ~0u, ~0u, ~0u, ~0u, ~0u};
        return;
    }
    auto uv = hit.triangle_barycentric_coord;
    hits[i] = Hit{hit.distance, uv.x, uv.y, hit.primitive_id, hit.geometry_id, hit.instance_id,
                  hit.user_instance_id, contributions[hit.instance_id]};
}
)";
    std::call_once(sets_->createRayPipeline, [&] {
        NSError* error = nil;
        auto library = [device_ newLibraryWithSource:source options:nil error:&error];
        auto function = [library newFunctionWithName:@"closest"];
        if (function) {
            sets_->rayPipeline = [device_ newComputePipelineStateWithFunction:function
                                                                        error:&error];
        }
        if (!sets_->rayPipeline) {
            std::fprintf(stderr, "Metal ray query compile failed: %s\n",
                         error.localizedDescription.UTF8String);
        }
    });
    auto pipeline = sets_->rayPipeline;
    if (!pipeline) {
        return nil;
    }
    auto inputs = [device_ newBufferWithBytes:rays.data()
                                       length:rays.size_bytes()
                                      options:MTLResourceStorageModeShared];
    auto hits = [device_ newBufferWithLength:rays.size() * sizeof(Hit)
                                     options:MTLResourceStorageModeShared];
    if (!inputs || !hits) {
        return nil;
    }
    auto encoder = [command computeCommandEncoder];
    if (!encoder) {
        return nil;
    }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:inputs offset:0 atIndex:0];
    [encoder setBuffer:hits offset:0 atIndex:1];
    uint32_t count = uint32_t(top->instanceCount);
    [encoder setBytes:&count length:sizeof(count) atIndex:2];
    top->bind(encoder, 0);
    [encoder dispatchThreads:MTLSizeMake(rays.size(), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
    return hits;
}
bool MetalBackend::prepareStructures(std::span<const Prepared> ops) {
    if (!device_.supportsRaytracing || ops.empty()) {
        return false;
    }
    for (const auto& op : ops) {
        if (!op || !op->ready.load() || !op->valid(device_)) {
            return false;
        }
    }
    std::scoped_lock guard(sets_->lock);
    for (const auto& op : ops) {
        sets_->structures[op->title] = op;
        sets_->lastTitle = op->title;
    }
    return true;
}
MetalBackend::Prepared MetalBackend::topLevel(uint64_t title) const {
    std::scoped_lock guard(sets_->lock);
    auto found = sets_->structures.find(title);
    return found == sets_->structures.end() ? nullptr : found->second;
}
std::optional<uint64_t> MetalBackend::structureHeader(std::optional<uint64_t> title) const {
    std::scoped_lock guard(sets_->lock);
    auto found = sets_->structures.find(title.value_or(sets_->lastTitle));
    if (found == sets_->structures.end()) {
        return {};
    }
    return found->second->header;
}
void MetalBackend::withTopRefits(uint32_t count) {
    sets_->topRefits = count;
}
uint32_t MetalBackend::topRefits() const {
    return sets_->topRefits;
}
namespace {
std::optional<uint64_t> programNumber(std::string_view text) {
    if (text.size() != 16) {
        return {};
    }
    uint64_t number;
    auto end = text.data() + text.size();
    auto [rest, error] = std::from_chars(text.data(), end, number, 16);
    if (rest != end || error != std::errc{}) {
        return {};
    }
    return number;
}
const std::set<uint64_t>& barrierPrograms() {
    static const auto list = [] {
        auto text = trimmed(std::getenv("MARTINI_COMPUTE_BARRIER_AFTER"));
        if (text == "1") {
            return std::set<uint64_t>{0xd511'f57a'b09c'0a90, 0xa1f6'cdf8'8749'60a9};
        }
        std::set<uint64_t> programs;
        std::istringstream input{std::string(text)};
        std::string item;
        while (std::getline(input, item, ',')) {
            std::istringstream words(item);
            for (std::string word; words >> word;) {
                if (auto number = programNumber(word)) {
                    programs.insert(*number);
                    break;
                }
            }
        }
        return programs;
    }();
    return list;
}
} // namespace
bool MetalBackend::barrierAfter(std::string_view hash) {
    auto id = programNumber(hash);
    return id && barrierPrograms().contains(*id);
}
bool MetalBackend::readsDispatchRanges() const {
    static const std::string mode(trimmed(std::getenv("MARTINI_COMPUTE_DEP_BARRIERS")));
    return !mode_.heaps || barrierPrograms().empty() || mode == "1" || mode == "verify";
}
id<MTLCommandQueue> MetalBackend::makeQueue() const {
    auto queue = MetalQueue::make(device_, mode_.heaps && !mode_.pool);
    if (auto owner = serialFor(queue)) {
        owner->committed = sets_->committed;
    }
    return queue;
}
bool MetalBackend::makeResident(id<MTLCommandQueue> queue, std::span<const Buffer> buffers) {
    if (!mode_.pool) {
        return true;
    }
    std::scoped_lock guard(sets_->lock);
    if (!sets_->pool) {
        sets_->pool = [device_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                       error:nil];
    }
    auto set = sets_->pool;
    auto owner = serialFor(queue);
    if (!set || !owner) {
        return false;
    }
    std::vector<__unsafe_unretained id<MTLAllocation>> additions;
    for (auto& item : buffers) {
        if (item->pool && !item->isResident.exchange(true)) {
            additions.push_back(item->buffer);
            item->resident = sets_;
        }
    }
    if (!additions.empty()) {
        [set addAllocations:additions.data() count:additions.size()];
        sets_->counts.added += additions.size();
        residencyTimed("pool_commit", set, [&] { [set commit]; });
    }
    if (!owner->ordered.exchange(true)) {
        [queue addResidencySet:set];
        ++sets_->counts.queues;
    }
    return true;
}
struct MetalBackend::StableSet {
    id<MTLResidencySet> set = nil;
    // Each layer excludes its predecessors. The last one's identity proves
    // the entire prefix, without keeping any retired pool alive.
    std::weak_ptr<StableSet> previous;
    std::mutex lock;
    size_t requests = 0;
};
bool MetalBackend::CommandHeaps::covered(id<MTLAllocation> allocation) const {
    return std::ranges::any_of(
        stable, [&](const auto& layer) { return [layer->set containsAllocation:allocation]; });
}
bool MetalBackend::collectStableHeap(CommandHeaps& heaps, StableHeap& cache, Resources resources) {
    if (!mode_.heaps || resources.empty()) {
        return false;
    }
    std::scoped_lock lock(cache.lock);
    auto& stable = cache.layer;
    if (stable && std::ranges::contains(heaps.stable, stable)) {
        return true;
    }
    // Bound membership probes and bindings across repeated mirror revisions.
    // Already attached sets remain usable; overflow joins the transient union.
    constexpr size_t maxLayers = 4;
    if (heaps.stable.size() >= maxLayers) {
        return false;
    }
    std::shared_ptr<StableSet> previous;
    if (!heaps.stable.empty()) {
        previous = heaps.stable.back();
    }
    // A replacement can carry registrations from a still-active base. An
    // expired predecessor must not compare equal to an empty prefix.
    if (!stable || stable->previous.owner_before(previous) ||
        previous.owner_before(stable->previous)) {
        auto layer = std::make_shared<StableSet>();
        layer->previous = previous;
        auto descriptor = [MTLResidencySetDescriptor new];
        descriptor.initialCapacity = resources.size();
        auto set = [device_ newResidencySetWithDescriptor:descriptor error:nil];
        if (!set) {
            return false;
        }
        std::vector<__unsafe_unretained id<MTLAllocation>> additions;
        additions.reserve(resources.size());
        std::ranges::copy_if(resources, std::back_inserter(additions),
                             [&](auto resource) { return !heaps.covered(resource); });
        if (!additions.empty()) {
            [set addAllocations:additions.data() count:additions.size()];
            residencyTimed("heap_commit", set, [&] { [set commit]; });
            layer->set = set;
            std::scoped_lock guard(sets_->lock);
            sets_->counts.setAdds += additions.size();
            sets_->counts.entryWrites += additions.size();
        }
        stable = std::move(layer);
    }
    heaps.stable.push_back(stable);
    return true;
}
bool MetalBackend::collectHeap(CommandHeaps& heaps, HeapCursor& cursor, id<MTLBuffer> data,
                               Resources reads, Resources writes) {
    if (!mode_.heaps || !data) {
        std::scoped_lock guard(sets_->lock);
        sets_->counts.heapResources += reads.size() + writes.size();
        return false;
    }
    if (cursor.added && reads.size() == cursor.reads && writes.size() == cursor.writes) {
        return true;
    }
    if (!heaps.set) {
        heaps.set = [device_ newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                     error:nil];
        if (!heaps.set) {
            return false;
        }
    }
    auto set = heaps.set;
    if (!cursor.added) {
        [set addAllocation:data];
        ++heaps.tables;
    }
    // Texture tables can grow between binds. Defer the transient union until
    // all stable layers (including remaps) are known.
    for (auto resource : reads.subspan(cursor.reads)) {
        heaps.pending.push_back(resource);
    }
    for (auto resource : writes.subspan(cursor.writes)) {
        heaps.pending.push_back(resource);
    }
    cursor = {reads.size(), writes.size(), true};
    return true;
}
void MetalBackend::commitHeaps(CommandHeaps& heaps) {
    auto set = heaps.set;
    if (!set && heaps.stable.empty()) {
        return;
    }
    auto& pending = heaps.pending;
    if (!heaps.stable.empty()) {
        std::erase_if(pending, [&](auto resource) { return heaps.covered(resource); });
    }
    if (!pending.empty()) {
        [set addAllocations:pending.data() count:pending.size()];
    }
    if (set) {
        residencyTimed("heap_commit", set, [&] { [set commit]; });
    }
    heaps.bytes = set.allocatedSize;
    heaps.entries = pending.size();
    size_t allocations = set.allocationCount;
    for (const auto& layer : heaps.stable) {
        auto count = layer->set.allocationCount;
        heaps.bytes += layer->set.allocatedSize;
        heaps.entries += count;
        allocations += count;
    }
    std::scoped_lock guard(sets_->lock);
    auto& c = sets_->counts;
    c.setAdds += heaps.tables + pending.size();
    c.entryWrites += pending.size();
    c.heapEntries = std::max<uint64_t>(c.heapEntries, heaps.entries);
    c.heapAllocations = std::max<uint64_t>(c.heapAllocations, allocations);
    c.heapSetBytes = std::max<uint64_t>(c.heapSetBytes, heaps.bytes);
}
void MetalBackend::bindHeaps(id<MTLCommandBuffer> command, const CommandHeaps& heaps) {
    auto request = [&](id<MTLResidencySet> set) {
        residencyTimed("request", set, [&] { [set requestResidency]; });
        std::scoped_lock guard(sets_->lock);
        ++sets_->counts.requests;
    };
    if (auto set = heaps.set) {
        if (sets_->request) {
            request(set);
            [command addCompletedHandler:^(id<MTLCommandBuffer>) { [set endResidency]; }];
        }
        [command useResidencySet:set];
    }
    for (const auto& layer : heaps.stable) {
        auto set = layer->set;
        if (!set) {
            continue;
        }
        if (sets_->request) {
            // Only the last overlapping command releases the request. Dropping
            // an unsubmitted command also destroys its completion capture.
            struct Request {
                std::shared_ptr<StableSet> layer;
                ~Request() {
                    std::scoped_lock guard(layer->lock);
                    if (!--layer->requests) {
                        [layer->set endResidency];
                    }
                }
            };
            __block auto hold = std::make_shared<Request>(layer);
            {
                std::scoped_lock guard(layer->lock);
                if (!layer->requests++) {
                    request(set);
                }
            }
            [command addCompletedHandler:^(id<MTLCommandBuffer>) { hold.reset(); }];
        }
        [command useResidencySet:set];
    }
}
MetalBackend::Counts MetalBackend::counts() const {
    std::scoped_lock guard(sets_->lock);
    return sets_->counts;
}
void MetalBackend::namePipeline(uint32_t tag, std::string_view name) const {
    std::scoped_lock guard(sets_->lock);
    sets_->pipelines.insert_or_assign(tag, name);
}
void MetalBackend::noteFill(uint64_t address, std::string name) {
    std::scoped_lock guard(sets_->lock);
    if (sets_->fills.size() >= 4096) {
        sets_->fills.clear();
    }
    sets_->fills[address] = std::move(name);
}
void MetalBackend::encodedFill(id<MTLCommandBuffer> command, uint64_t address) {
    std::scoped_lock guard(sets_->lock);
    if (auto note = sets_->fills.extract(address)) {
        auto what = std::move(note.mapped());
        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                std::fprintf(stderr, "Metal failed fill: %s\n", what.c_str());
            }
        }];
    }
}
id<MTLComputePipelineState> MetalBackend::recordFilter(id<MTLDevice> device, bool trace) {
    static constexpr auto code = R"metal(
#include <metal_stdlib>
using namespace metal;
// gfx.rs::GATE: unfinished indirect records must not launch unbounded
// work. Counts and record data can both be produced earlier on the GPU.
kernel void selectRecords(device const uint* source [[buffer(0)]],
                          device const uint* count [[buffer(1)]],
                          device uint* result [[buffer(2)]],
                          constant uint4* params [[buffer(3)]],
#if TRACE_GATE
                          device atomic_uint* stats [[buffer(4)]],
                          constant uint& tag [[buffer(5)]],
#endif
                          uint i [[thread_position_in_grid]]) {
    uint4 spec = params[0];
    if (spec.w & 16u) {
        // Independent, uncounted records. Each has its own record zero.
        uint4 offsets = params[i + 1];
        source += offsets.x;
        result += offsets.y;
        i = 0;
    }
    bool active = !(spec.w & 1u) || i < *count;
    uint r[5] = {};
    for (uint w = 0; w < spec.y; ++w) {
        r[w] = source[ulong(i) * spec.x + w];
    }
    if (spec.y == 3) {
        if ((spec.w & 2u) && r[0] && !r[1] && !r[2]) {
            r[1] = r[2] = 1u;
        }
        ulong plane = ulong(r[0]) * r[1];
        active = active && plane <= 4194304ul && plane * r[2] <= 4194304ul &&
                 ulong(r[0]) * spec.z <= 0xfffffffful;
#if TRACE_GATE
        // The largest indirect dispatch can be compute even when every mesh is empty.
        if (spec.w & 2u) {
            bool masked = (spec.w & 1u) && i >= *count;
            uint bucket = masked ? 3u : !active ? 2u : (!plane || !r[2]) ? 1u : 0u;
            atomic_fetch_add_explicit(stats + 10u + bucket, 1u, memory_order_relaxed);
        }
        if (!(spec.w & 1u) || i < *count) {
            uint base = active ? 0u : 5u;
            uint groups = uint(min(min(plane, 0xfffffffful) * r[2], 0xfffffffful));
            if (atomic_fetch_max_explicit(stats + base, groups, memory_order_relaxed) < groups) {
                atomic_store_explicit(stats + base + 1u, tag, memory_order_relaxed);
                for (uint w = 0; w < 3; ++w) {
                    atomic_store_explicit(stats + base + 2u + w, r[w], memory_order_relaxed);
                }
            }
        }
#endif
        r[0] *= spec.z;
    } else {
        active = active && r[1] <= (1u << 20) && ulong(r[0]) * r[1] <= (1ul << 26);
    }
    if (spec.w & 8u) {
        active = active && r[0] >= 3 && r[0] <= 5 && long(r[2]) + int(r[3]) == 0;
        r[0] = 6;
        r[2] = 0;
        r[3] = r[4];
    } else if (spec.w & 4u) {
        // Each rectangle is three guest vertices expanded to two triangles.
        ulong vertices = ulong(r[0] / 3u) * 6u;
        ulong first = ulong(r[2]) * 2u;
        active = active && r[2] % 3u == 0 && first + vertices <= 0xfffffffful;
        r[0] = uint(vertices);
        r[2] = uint(first);
    }
    for (uint w = 0; w < spec.y; ++w) {
        result[ulong(i) * 10u + w] = active ? r[w] : 0u;
    }
}
)metal";
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    options.preprocessorMacros = @{@"TRACE_GATE" : @(int(trace))};
    auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:code]
                                    options:options
                                      error:&error];
    auto fn = [lib newFunctionWithName:@"selectRecords"];
    return fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
}
void MetalBackend::gatherGates(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> input,
                               id<MTLBuffer> output, GateParams* params, size_t count) {
    params[0][3] |= 16u;
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:input offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBytes:params length:(count + 1) * sizeof(params[0]) atIndex:3];
}
id<MTLComputePipelineState> MetalBackend::dispatchScanner(id<MTLDevice> device) {
    static constexpr auto code = R"metal(
#include <metal_stdlib>
using namespace metal;
// Multiple argument buffers can contribute to one prefix. A zero in any
// dimension is conclusive only for compute, before the first possible writer.
kernel void firstLiveDispatch(device const uint* args [[buffer(0)]],
                              device atomic_uint* result [[buffer(1)]],
                              constant uint2* records [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    uint2 entry = records[i];
    device const uint* grid = args + entry.x;
    if (grid[0] && grid[1] && grid[2]) {
        atomic_fetch_min_explicit(result, entry.y, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(result + 1, 1u, memory_order_relaxed);
}
)metal";
    NSError* error = nil;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:code]
                                        options:nil
                                          error:&error];
    auto function = [library newFunctionWithName:@"firstLiveDispatch"];
    auto pipeline =
        function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!pipeline) {
        std::fprintf(stderr, "Metal dispatch scanner disabled: %s\n",
                     error.localizedDescription.UTF8String ?: "missing kernel");
    }
    return pipeline;
}
uint64_t MetalBackend::gateDispatches() const {
    return sets_->gateDispatches.load(std::memory_order_relaxed);
}
void MetalBackend::encodeGate(id<MTLComputeCommandEncoder> encoder, uint32_t tag) {
    sets_->gateDispatches.fetch_add(1, std::memory_order_relaxed);
    if (!gateStats_) {
        return;
    }
    [encoder setBuffer:gateStats_ offset:0 atIndex:4];
    [encoder setBytes:&tag length:sizeof(tag) atIndex:5];
    std::scoped_lock guard(sets_->lock);
    auto stamp = now();
    if (stamp - sets_->gateStamp < 1'000'000'000) {
        return;
    }
    sets_->gateStamp = stamp;
    // Like the GPU writers, report a best-effort sample of each five-word record.
    auto words = static_cast<uint32_t*>(gateStats_.contents);
    uint32_t mesh[4];
    for (unsigned i = 0; i < 4; ++i) {
        mesh[i] = std::atomic_ref(words[10 + i]).exchange(0, std::memory_order_relaxed);
    }
    if (std::ranges::any_of(mesh, std::identity{})) {
        std::fprintf(stderr, "Metal mesh records: nonempty=%u empty=%u rejected=%u masked=%u\n",
                     mesh[0], mesh[1], mesh[2], mesh[3]);
    }
    for (unsigned base : {0u, 5u}) {
        uint32_t record[5];
        for (unsigned i = 0; i < 5; ++i) {
            record[i] = std::atomic_ref(words[base + i]).exchange(0, std::memory_order_relaxed);
        }
        if (record[0]) {
            auto stage = sets_->pipelines.find(record[1]);
            auto name = stage == sets_->pipelines.end() ? "unknown" : stage->second.c_str();
            std::fprintf(stderr, "Metal gate %s groups=%u pipeline=%08x %s record=%u,%u,%u\n",
                         base ? "stopped" : "ran", record[0], record[1], name, record[2], record[3],
                         record[4]);
        }
    }
}
MetalFence::MetalFence(id<MTLSharedEvent> event, uint64_t initial) : original_(event) {
    event.signaledValue = initial;
    epochs_.push_back({event, 0, initial, initial});
}
void MetalFence::Epoch::advance(uint64_t value) {
    last = std::max(last, value);
    std::erase_if(waits, [value](uint64_t want) { return want <= value; });
}
uint64_t MetalFence::collect() {
    size_t landed = 0;
    uint64_t current = 0;
    for (size_t i = 0; i < epochs_.size(); ++i) {
        auto& run = epochs_[i];
        auto raw = run.event.signaledValue;
        if (raw >= run.offset) {
            landed = i;
            current = raw >= (1ull << 62) ? run.last : raw - run.offset;
        }
    }
    epochs_.erase(epochs_.begin(), epochs_.begin() + landed);
    std::erase_if(carry_, [](const Carried& item) { return item.point.reached(); });
    return current;
}
void MetalFence::retire() {
    auto& run = epochs_.back();
    for (auto want : run.waits) {
        Point point{run.event, run.raw(want)};
        if (!point.reached()) {
            carry_.push_back({point, want});
        }
    }
    run.waits.clear();
}
void MetalFence::satisfy(uint64_t value, std::vector<Point>* gpu) {
    std::erase_if(carry_, [&](const Carried& item) {
        if (item.point.reached()) {
            return true;
        }
        if (value < item.target) {
            return false;
        }
        if (gpu) {
            gpu->push_back(item.point);
        } else {
            item.point.event.signaledValue = item.point.raw;
        }
        return true;
    });
}
uint64_t MetalFence::completed() {
    if (initial_.load(std::memory_order_acquire)) {
        auto raw = original_.signaledValue;
        if (raw < (1ull << 62)) {
            return raw;
        }
    }
    std::scoped_lock guard(lock_);
    return collect();
}
MetalFence::Point MetalFence::encodeWait(uint64_t value) {
    if (!value) {
        return {};
    }
    if (initial_.load(std::memory_order_acquire)) {
        auto raw = original_.signaledValue;
        if (raw < (1ull << 62) && raw >= value) {
            return {};
        }
    }
    std::scoped_lock guard(lock_);
    if (collect() >= value &&
        std::all_of(epochs_.begin() + 1, epochs_.end(),
                    [value](const Epoch& run) { return run.first > value; })) {
        return {};
    }
    auto& run = epochs_.back();
    Point point{run.event, run.raw(value)};
    if (point.reached()) {
        return {};
    }
    if (!std::ranges::contains(run.waits, value)) {
        run.waits.push_back(value);
    }
    return point;
}
std::vector<MetalFence::Point> MetalFence::encodeSignal(uint64_t value) {
    std::scoped_lock guard(lock_);
    collect();
    if (value <= epochs_.back().last) {
        auto event = [original_.device newSharedEvent];
        if (!event) {
            return {};
        }
        initial_.store(false, std::memory_order_release);
        retire();
        epochs_.push_back({event, 1, value, value});
    } else {
        epochs_.back().advance(value);
    }
    auto& run = epochs_.back();
    std::vector<Point> points{{run.event, run.raw(value)}};
    satisfy(value, &points);
    return points;
}
bool MetalFence::signal(uint64_t value) {
    std::scoped_lock guard(lock_);
    collect();
    auto& run = epochs_.back();
    auto raw = run.raw(value);
    if (epochs_.size() == 1 && run.event.signaledValue <= raw) {
        if (run.event.signaledValue < raw) {
            run.event.signaledValue = raw;
        }
        run.advance(value);
    } else {
        auto event = [original_.device newSharedEvent];
        if (!event) {
            return false;
        }
        initial_.store(false, std::memory_order_release);
        while (!epochs_.empty()) {
            retire();
            epochs_.pop_back();
        }
        event.signaledValue = value;
        epochs_.push_back({event, 0, value, value});
    }
    satisfy(value, nullptr);
    return true;
}
SubmitJobs::Options SubmitJobs::Options::launch() {
    Options result;
    if (auto text = std::getenv("MARTINI_SUBMIT_THREAD")) {
        result.threaded = std::string_view(text) != "0";
    }
    if (auto text = std::getenv("MARTINI_SUBMIT_LOOKAHEAD")) {
        result.frame = std::string_view(text) == "frame";
    }
    if (auto text = std::getenv("MARTINI_SUBMIT_LEAD")) {
        std::string_view value(text);
        constexpr std::string_view spaces = " \t\n\v\r\f";
        auto start = value.find_first_not_of(spaces);
        if (start != value.npos) {
            auto end = value.data() + value.find_last_not_of(spaces) + 1;
            auto [ptr, error] = std::from_chars(value.data() + start, end, result.lead);
            if (error != std::errc{} || ptr != end) {
                result.lead = 0;
            }
        }
    }
    return result;
}
void SubmitJobs::start() {
    if (options_.threaded && !worker_.joinable()) {
        try {
            worker_ = std::thread([this] { serve(); });
        } catch (const std::system_error&) {
            options_.threaded = false;
        }
    }
}
bool SubmitJobs::room(Kind kind) const {
    if (jobs_.size() >= (options_.frame || options_.lead ? 1024u : 48u)) {
        return false;
    }
    if (kind == Kind::present && options_.frame && presents_) {
        return false;
    }
    return kind == Kind::flush || !options_.lead || work_ < options_.lead;
}
bool SubmitJobs::send(Kind kind, std::function<void()> run) {
    std::unique_lock lock(lock_);
    if (closing_) {
        return false;
    }
    start();
    if (!options_.threaded) {
        run();
        return true;
    }
    changed_.wait(lock, [&] { return closing_ || room(kind); });
    if (closing_) {
        return false;
    }
    jobs_.push_back({kind, std::move(run)});
    presents_ += kind == Kind::present;
    work_ += kind != Kind::flush;
    changed_.notify_all();
    return true;
}
// A timer wake must not park behind a full queue: the work at its head
// can itself depend on a memory write serviced by the same timer.
bool SubmitJobs::tryResume(std::function<void()> run) {
    std::unique_lock lock(lock_, std::try_to_lock);
    if (!lock || closing_ || !room(Kind::work)) {
        return false;
    }
    start();
    if (!options_.threaded) {
        run();
    } else {
        jobs_.push_back({Kind::work, std::move(run)});
        ++work_;
        changed_.notify_all();
    }
    return true;
}
void SubmitJobs::serve() {
    pthread_setname_np("martini submit");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    std::unique_lock lock(lock_);
    for (;;) {
        changed_.wait(lock, [this] { return closing_ || !jobs_.empty(); });
        if (jobs_.empty()) {
            return;
        }
        auto job = std::move(jobs_.front());
        jobs_.pop_front();
        work_ -= job.kind != Kind::flush;
        changed_.notify_all();
        lock.unlock();
        @autoreleasepool {
            job.run();
            job.run = {};
        }
        lock.lock();
        if (job.kind == Kind::present) {
            --presents_;
            changed_.notify_all();
        }
    }
}
void SubmitJobs::flush() {
    std::binary_semaphore done(0);
    if (send(Kind::flush, [&] { done.release(); })) {
        done.acquire();
    }
}
void SubmitJobs::finish() {
    {
        std::scoped_lock lock(lock_);
        if (closing_) {
            return;
        }
        closing_ = true;
        changed_.notify_all();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
}
SubmitJobs::~SubmitJobs() {
    finish();
}
namespace {
uint64_t holdLimit() {
    const char* text = std::getenv("MARTINI_HOLD_LIMIT");
    if (!text) {
        return 0;
    }
    std::string_view value(text);
    constexpr std::string_view spaces = " \t\n\v\r\f";
    auto begin = value.find_first_not_of(spaces);
    if (begin == value.npos) {
        return 0;
    }
    auto end = value.data() + value.find_last_not_of(spaces) + 1;
    uint64_t seconds = 0;
    auto [ptr, ec] = std::from_chars(value.data() + begin, end, seconds);
    if (ec != std::errc{} || ptr != end || seconds > UINT64_MAX / 1'000'000'000) {
        return 0;
    }
    return seconds * 1'000'000'000;
}
bool compareValue(uint32_t condition, uint64_t value, uint64_t ref) {
    switch (condition) {
    case 1:
        return false;
    case 2:
        return value < ref;
    case 3:
        return value == ref;
    case 4:
        return value <= ref;
    case 5:
        return value > ref;
    case 6:
        return value != ref;
    case 7:
        return value >= ref;
    default:
        return condition == 8;
    }
}
} // namespace
namespace {
struct Producer {
    id<MTLCommandQueue> queue = nil;
    std::optional<uint64_t> serial{};
    void submitted(id<MTLCommandQueue> q) {
        queue = q;
        if (auto pair = MetalQueue::progress(q)) {
            serial = pair->first;
        }
    }
    std::optional<uint64_t> ahead() const {
        if (auto pair = MetalQueue::progress(queue); serial && pair) {
            return *serial - std::min(*serial, pair->second);
        }
        return {};
    }
    bool bounded(bool far = false) const {
        if (MetalQueue::globalInFlight() >= 48) {
            return false;
        }
        if (auto n = ahead()) {
            return far || *n <= 8;
        }
        return MetalQueue::inFlight(queue) <= 2;
    }
};
constexpr uint64_t retryDelay = 4'000'000;
uint64_t readPoolAtomic(uint8_t* ptr, size_t n) {
    if (n == 8 && !(uintptr_t(ptr) & 7)) {
        return __atomic_load_n(reinterpret_cast<uint64_t*>(ptr), __ATOMIC_ACQUIRE);
    }
    if (n == 4 && !(uintptr_t(ptr) & 3)) {
        return __atomic_load_n(reinterpret_cast<uint32_t*>(ptr), __ATOMIC_ACQUIRE);
    }
    uint64_t result = 0;
    for (size_t i = 0; i < n; ++i) {
        result |= uint64_t(__atomic_load_n(ptr + i, __ATOMIC_ACQUIRE)) << (i * 8);
    }
    return result;
}
} // namespace
class QueueDependencies::Fence {
  public:
    Fence(id<MTLDevice> device, uint64_t initial) : device_(device), initial_(initial) {
        ensure();
    }
    uint64_t completed() const {
        std::scoped_lock guard(lock_);
        return made_ ? made_->completed() : initial_;
    }
    // Only the queue pump mutates the committed producer. Readers on the
    // completion thread need the timeline itself, never that producer.
    std::optional<Producer> producer;
    uint64_t value = 0;
    MetalFence::Point point{};
    void submitted(id<MTLCommandQueue> queue, uint64_t target) {
        if (producer && target < value) {
            producer.reset();
        } else {
            producer.emplace().submitted(queue);
        }
        value = target;
    }
    bool signalCpu(uint64_t target) {
        std::scoped_lock guard(lock_);
        if (made_ && !made_->signal(target)) {
            return false;
        }
        initial_ = target;
        if (target < value) {
            producer.reset();
        }
        return true;
    }
    MetalFence* ensure() {
        std::scoped_lock guard(lock_);
        if (made_) {
            return made_.get();
        }
        if (now() < retry_) {
            return nullptr;
        }
        auto event = [device_ newSharedEvent];
        if (!event) {
            retry_ = now() + retryDelay;
            return nullptr;
        }
        made_ = std::make_unique<MetalFence>(event, initial_);
        return made_.get();
    }

  private:
    mutable std::mutex lock_;
    id<MTLDevice> device_;
    uint64_t initial_, retry_ = 0;
    std::unique_ptr<MetalFence> made_;
};
namespace {
char titleWrites;
MartiniTitleWrites* writesFor(id<MTLCommandBuffer> command) {
    MartiniTitleWrites* writes = objc_getAssociatedObject(command, &titleWrites);
    if (!writes) {
        writes = [MartiniTitleWrites new];
        objc_setAssociatedObject(command, &titleWrites, writes, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return writes;
}
std::span<const WriteRange> rangesOf(id<MTLCommandBuffer> command) {
    if (MartiniTitleWrites* writes = objc_getAssociatedObject(command, &titleWrites)) {
        return writes->ranges;
    }
    return {};
}
bool overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) {
    return n && m && (a <= b ? b - a < n : a - b < m);
}
bool valueHolds(const MemoryPoint& wait, uint64_t value) {
    return wait.comparison < 1 || wait.comparison > 8 ||
           compareValue(wait.comparison, value & wait.mask, wait.value);
}
bool fullGe(const MemoryPoint& wait) {
    return wait.comparison == 7 && wait.mask == (wait.bytes == 4 ? UINT32_MAX : UINT64_MAX);
}
unsigned valueEvents() {
    static const unsigned mode = [] {
        auto text = trimmed(std::getenv("MARTINI_VALUE_EVENTS"));
        return text == "2" || text == "verify" ? 2u : text == "1" ? 1u : 0u;
    }();
    return mode;
}
struct WrittenValue {
    uint64_t address, bytes, value;
    bool ambiguous = false, chain = false;
    std::optional<uint64_t> observed{};
    Producer producer{};
    MetalFence::Point event{};
    bool same(const auto& item) const {
        return address == item.address && bytes == item.bytes;
    }
    bool intersects(const auto& item) const {
        return overlaps(address, bytes, item.address, item.bytes);
    }
};
using Writes = std::vector<WrittenValue>;
void appendValue(Writes& out, WrittenValue entry) {
    for (auto& previous : out) {
        if (previous.intersects(entry)) {
            previous.ambiguous = entry.ambiguous = true;
        }
    }
    out.push_back(std::move(entry));
}
Writes trailingFills(std::span<const WriteRange> ranges) {
    auto byte = [](const auto& range) { return range.fill && range.bytes == 1; };
    size_t i = ranges.size();
    while (i && byte(ranges[i - 1])) {
        --i;
    }
    Writes result;
    while (i < ranges.size()) {
        auto base = ranges[i].address;
        auto begin = i++;
        while (i < ranges.size() && ranges[i].address - base == i - begin) {
            ++i;
        }
        auto n = i - begin;
        if (n == 4 || n == 8) {
            uint64_t value = 0;
            for (size_t j = 0; j < n; ++j) {
                value |= uint64_t(*ranges[begin + j].fill) << (j * 8);
            }
            appendValue(result, {base, n, value});
        }
    }
    return result;
}
Writes trailingWrites(std::span<const WriteRange> ranges) {
    Writes result;
    for (auto& range : ranges) {
        if (range.value) {
            appendValue(result, {range.address, range.bytes, *range.value});
        }
    }
    if (result.empty()) {
        return trailingFills(ranges);
    }
    for (auto& write : result) {
        write.ambiguous |= std::ranges::any_of(
            ranges, [&](const auto& range) { return !range.value && write.intersects(range); });
    }
    return result;
}
} // namespace
void QueueDependencies::noteWrite(id<MTLCommandBuffer> command, uint64_t address, uint64_t bytes,
                                  std::optional<uint8_t> fill) {
    if (command && bytes) {
        writesFor(command)->ranges.push_back({address, bytes, fill, {}});
    }
}
class QueueDependencies::Unmade {
  public:
    Factory make;
    id<MTLCommandQueue> queue = nil;
    std::deque<Step> work;
    uint64_t retryAt = now() + retryDelay;
};
struct QueueDependencies::Lowering {
    std::vector<Ticket> unmade;
    void forgetUnmade() {
        // Retained lists own their queue, which can still own this ticket.
        for (auto& ticket : unmade) {
            ticket->work.clear();
        }
        unmade.clear();
    }
    // Sleeping for a completion must never require reacquiring the title lock.
    std::mutex alarmLock;
    bool alarm = false;
    std::atomic_bool refreshDue = false;
    unsigned defers = 0;
    static bool timerFlag(const char* name) {
        const char* text = std::getenv(name);
        return !text || std::string_view(text) != "0";
    }
    const bool idle = timerFlag("MARTINI_TIMER_IDLE");
    const bool nonblock = timerFlag("MARTINI_TIMER_NONBLOCK");
    SubmitJobs* jobs = nullptr;
    bool taking = false, wanted = false;
    std::atomic_bool posted = false;
    std::shared_ptr<Segment> selected;
    bool selectNow() {
        if (selected) {
            return false;
        }
        if (!taking) {
            wanted = true;
        }
        return taking;
    }
    struct Check {
        Producer consumer;
        Points waits;
        Inspect compare;
        bool ready() const {
            return std::ranges::all_of(waits, &MetalFence::Point::reached);
        }
    };
    std::vector<Check> checks;
    LateCounts late{};
    Points valueWaits(id<MTLCommandQueue> queue, std::span<const MetalFence::Point> points) const {
        Points waits;
        for (auto& point : points) {
            if (std::ranges::any_of(sequences, [&](const auto& pair) {
                    return pair.second.last.event == point.event;
                })) {
                waits.push_back(point);
            }
        }
        if (waits.empty()) {
            auto last = std::find_if(checks.rbegin(), checks.rend(), [&](auto& check) {
                return check.consumer.queue == queue && !check.ready();
            });
            if (last != checks.rend()) {
                waits = last->waits;
            }
        }
        return waits;
    }
    void verify(const Segment& part, id<MTLCommandQueue> queue, Inspect compare) {
        if (!compare) {
            return;
        }
        auto waits = valueWaits(queue, part.points);
        if (waits.empty()) {
            return;
        }
        Producer consumer;
        consumer.submitted(queue);
        checks.push_back({consumer, std::move(waits), std::move(compare)});
    }
    struct Requested {
        std::weak_ptr<Fence> fence;
        uint64_t target, since;
    };
    std::unordered_map<const Fence*, Requested> requested;
    void request(const Timeline& timeline, uint64_t value) {
        auto& pending = requested[timeline.get()];
        if (pending.fence.expired() || value > pending.target) {
            pending = {timeline, value, now()};
        }
        if (requested.size() > 256) {
            forgetReached();
        }
    }
    void forgetReached() {
        std::erase_if(requested, [](const auto& entry) {
            auto timeline = entry.second.fence.lock();
            return !timeline || timeline->completed() >= entry.second.target;
        });
    }
    std::atomic_uint approaching = 0;
    bool handedOff = false;
    bool shouldPump(bool mayDefer) {
        if (!mayDefer || !approaching.load(std::memory_order_relaxed)) {
            return true;
        }
        return std::exchange(handedOff, true);
    }
    struct Plan {
        std::vector<MetalFence::Point> points;
        std::vector<Producer> sentAhead;
        uint64_t fences = 0, values = 0;
        void add(MetalFence::Point point) {
            if (point.reached()) {
                return;
            }
            for (auto& previous : points) {
                if (previous.event == point.event) {
                    previous.raw = std::max(previous.raw, point.raw);
                    return;
                }
            }
            points.push_back(point);
        }
        bool fenceWait(const Step& step) {
            auto& f = step.fence;
            if (!f) {
                return false;
            }
            if (f->completed() >= step.target) {
                return true;
            }
            if (!f->producer || f->value < step.target || !f->producer->bounded()) {
                return false;
            }
            auto* made = f->ensure();
            if (!made) {
                return false;
            }
            auto point = made->encodeWait(step.target);
            if (point.event && (point.event != f->point.event || point.raw > f->point.raw)) {
                return false;
            }
            add(point);
            ++fences;
            return true;
        }
        bool deliver(Lowering& lower, Step& next, id<MTLCommandQueue> queue) {
            if (!next.segment) {
                return submit(queue);
            }
            // Descriptor reads during encoding precede any GPU wait in the
            // consumer. Leave this FIFO on the CPU and let others advance.
            if ((next.segment->readsGuest && !points.empty()) || !next.segment->canEncode()) {
                return false;
            }
            // CPU rewinds must be able to revoke the entire prefix until a
            // submit-thread turn can consume it with the following segment.
            if (!lower.selectNow()) {
                return false;
            }
            next.segment->points = std::move(points);
            return true;
        }
        bool submit(id<MTLCommandQueue> queue) const {
            if (points.empty()) {
                return true;
            }
            // The guest segment is already encoded. Its wait must precede
            // every encoder in it, never be appended to the segment itself.
            auto command = [queue commandBuffer];
            if (!command) {
                return false;
            }
            for (auto& point : points) {
                [command encodeWaitForEvent:point.event value:point.raw];
            }
            MetalQueue::commit(command);
            return true;
        }
    };
    struct Slot {
        const MemoryPoint& wait;
        std::vector<const MemoryPoint*> observers;
        std::vector<const WrittenValue*> producers;
        bool matches(const auto& item) const {
            return item.address == wait.address && item.bytes == wait.bytes;
        }
        bool collect(const Writes& committed) {
            for (auto& w : committed) {
                if (!w.intersects(wait)) {
                    continue;
                }
                if (!matches(w) || w.ambiguous || w.event.reached()) {
                    return false;
                }
                if (!producers.empty() && (!producers.front()->chain || !w.chain ||
                                           producers.front()->producer.queue != w.producer.queue)) {
                    return false;
                }
                producers.push_back(&w);
            }
            return !producers.empty();
        }
        void observe(const std::vector<Held>& queues) {
            for (auto& queue : queues) {
                for (auto& step : queue.work) {
                    for (auto& w : step.waits) {
                        if (matches(w)) {
                            observers.push_back(&w);
                        }
                    }
                }
            }
        }
        bool allGe() const {
            return std::ranges::all_of(observers, [](auto* w) { return fullGe(*w); });
        }
        bool conflict(const Held& queue, const WrittenValue& candidate, bool monotonic) const {
            for (auto& step : queue.work) {
                // The consumer's own post-wait writes cannot race this wait.
                if (std::ranges::any_of(step.waits, [this](const auto& w) { return matches(w); })) {
                    break;
                }
                auto ranges = step.segment ? std::span<const WriteRange>(step.segment->writes)
                                           : rangesOf(step.command);
                if (conflictsWith(ranges, candidate,
                                  monotonic && queue.queue == candidate.producer.queue)) {
                    return true;
                }
            }
            return false;
        }
        static bool conflictsWith(std::span<const WriteRange> ranges, const WrittenValue& candidate,
                                  bool monotonic) {
            bool covered = false;
            for (auto& range : ranges) {
                if (candidate.intersects(range)) {
                    if (!monotonic || covered || !candidate.same(range) || !range.value ||
                        *range.value <= candidate.value) {
                        return true;
                    }
                    covered = true;
                }
            }
            return false;
        }
        const WrittenValue* choose(uint64_t current, bool ge) const {
            auto chain = producers.front()->chain;
            if (chain && !ge) {
                return nullptr;
            }
            const WrittenValue* best = nullptr;
            for (auto* item : producers) {
                if (!item->observed || !item->producer.bounded(valueEvents() == 2)) {
                    continue;
                }
                bool stable = !chain && *item->observed == current;
                if (stable || (ge && current >= *item->observed && current < item->value)) {
                    best = item;
                }
            }
            return best;
        }
        const WrittenValue* writer(const std::vector<Held>& queues, uint64_t current) const {
            auto ge = allGe();
            auto* candidate = choose(current, ge);
            if (!candidate || !valueHolds(wait, candidate->value)) {
                return nullptr;
            }
            for (auto* other : observers) {
                if (valueHolds(*other, current) && !valueHolds(*other, candidate->value)) {
                    return nullptr;
                }
            }
            for (auto& queue : queues) {
                if (conflict(queue, *candidate, ge)) {
                    return nullptr;
                }
            }
            // A monotonic chain can be waited on at the earliest sufficient
            // value; later work on that queue must not hold back the consumer.
            for (auto* item : producers) {
                if (valueHolds(wait, item->value)) {
                    return item;
                }
            }
            return nullptr;
        }
    };
    bool memoryWait(QueueDependencies& owner, const MemoryPoint& wait, Plan& plan) const {
        if (wait.comparison < 1 || wait.comparison > 8) {
            return true;
        }
        auto value = owner.readTitle(wait.address, wait.bytes);
        if (!value) {
            return false;
        }
        if (valueHolds(wait, *value)) {
            return true;
        }
        Slot slot{wait, {}, {}};
        if (!slot.collect(writes)) {
            return false;
        }
        slot.observe(owner.held_);
        auto* writer = slot.writer(owner.held_, *value);
        if (!writer) {
            return false;
        }
        plan.add(writer->event);
        ++plan.values;
        if (writer->producer.ahead().value_or(0) > 8) {
            plan.sentAhead.push_back(writer->producer);
        }
        return true;
    }
    bool canLower(QueueDependencies& owner, const Step& step, Plan& plan) const {
        if (step.kind == Kind::fence) {
            return plan.fenceWait(step);
        }
        if (!step.ready || !step.ready()) {
            return false;
        }
        return std::ranges::all_of(step.waits,
                                   [&](const auto& w) { return memoryWait(owner, w, plan); });
    }
    Writes writes;
    struct Sequence {
        __weak id<MTLCommandQueue> queue = nil;
        MetalFence::Point last{};
    };
    std::unordered_map<uintptr_t, Sequence> sequences;
    std::vector<std::pair<Producer, uint64_t>> sentAhead;
    MetalFence::Point next(id<MTLCommandBuffer> command, Pumped& stats) {
        // Shared events are monotonic. A later write on another queue must
        // never satisfy a wait for this producer, even with bounded lookahead.
        auto queue = command.commandQueue;
        auto key = reinterpret_cast<uintptr_t>((__bridge void*)queue);
        auto& sequence = sequences[key];
        if (sequence.queue != queue || !sequence.last.event) {
            sequence.queue = queue;
            sequence.last = {[command.device newSharedEvent], 0};
            if (!sequence.last.event) {
                return {};
            }
        }
        auto& point = sequence.last;
        ++point.raw;
        [command encodeSignalEvent:point.event value:point.raw];
        MetalQueue::owe(command, point.event, point.raw);
        stats.valueEvents += key != 0;
        return point;
    }
    void dropReached(Pumped& stats) {
        std::erase_if(writes, [&](const WrittenValue& item) {
            bool reached = item.event.reached();
            if (reached && item.producer.ahead().value_or(0)) {
                ++stats.early;
            }
            return reached;
        });
        std::erase_if(sentAhead, [&](const auto& pair) {
            if (pair.first.ahead().value_or(0) > 8) {
                return false;
            }
            stats.aheadSaved += now() - pair.second;
            return true;
        });
    }
    void invalidate(const Producer& producer, std::span<const WriteRange> ranges,
                    const Writes& added) {
        for (auto& old : writes) {
            auto later = [&](const WrittenValue& w) {
                return !w.ambiguous && w.same(old) && w.value > old.value;
            };
            bool monotonic =
                producer.queue == old.producer.queue && std::ranges::any_of(added, later);
            for (auto& range : ranges) {
                if (old.intersects(range) &&
                    !(monotonic && (range.bytes == 1 || old.same(range)))) {
                    old.ambiguous = true;
                }
            }
        }
    }
    void retain(WrittenValue item) {
        bool overlap = false;
        for (auto& old : writes) {
            if (!old.intersects(item)) {
                continue;
            }
            if (!old.ambiguous && !item.ambiguous && old.same(item) &&
                old.producer.queue == item.producer.queue && item.value > old.value) {
                old.chain = item.chain = true;
            } else {
                old.ambiguous = overlap = true;
            }
        }
        item.ambiguous |= overlap;
        writes.push_back(std::move(item));
    }
    void commit(QueueDependencies& owner, id<MTLCommandBuffer> command) {
        auto ranges = rangesOf(command);
        if (ranges.empty()) {
            MetalQueue::commit(command);
            return;
        }
        auto added = trailingWrites(ranges);
        auto event = added.empty() ? MetalFence::Point{} : next(command, owner.pumped_);
        for (auto& value : added) {
            value.observed = owner.readTitle(value.address, value.bytes);
        }
        MetalQueue::commit(command);
        Producer producer;
        producer.submitted(command.commandQueue);
        dropReached(owner.pumped_);
        invalidate(producer, ranges, added);
        if (event.event) {
            for (auto& value : added) {
                value.event = event;
                value.producer = producer;
                retain(std::move(value));
            }
        }
    }
};
QueueDependencies::QueueDependencies(std::function<uint64_t()> counter, Pool pool)
    : lower_(std::make_unique<Lowering>()), pool_(std::move(pool)), counter_(std::move(counter)) {
    if (!lower_->idle) {
        wake();
    }
}
std::optional<uint64_t> QueueDependencies::readTitle(uint64_t address, size_t bytes) const {
    auto n = std::min<size_t>(bytes, 8);
    if (!n) {
        return 0;
    }
    if (pool_) {
        if (auto data = pool_(address, n)) {
            return readPoolAtomic(data.get(), n);
        }
    }
    uint64_t value = 0;
    mach_vm_size_t size = 0;
    if (mach_vm_read_overwrite(mach_task_self(), address, n,
                               reinterpret_cast<mach_vm_address_t>(&value),
                               &size) == KERN_SUCCESS &&
        size == n) {
        return value;
    }
    return {};
}
QueueDependencies::Timeline QueueDependencies::fence(id<MTLDevice> device, uint64_t initial) {
    return std::make_shared<Fence>(device, initial);
}
uint64_t QueueDependencies::completed(const Timeline& timeline) {
    return timeline->completed();
}
// Equivalent to a contended TitleGuard drop. Fence publication is independent
// (completion callbacks); only the queue pump has to be handed off here.
struct QueueDependencies::TimerGuard {
    QueueDependencies& owner;
    std::unique_lock<std::mutex> guard;
    explicit TimerGuard(QueueDependencies& q) : owner(q), guard(q.lock_) {}
    ~TimerGuard() {
        auto& state = *owner.lower_;
        if (owner.closed_ || !state.refreshDue.load(std::memory_order_acquire)) {
            return;
        }
        if (!state.approaching.load(std::memory_order_relaxed) || state.defers++ >= 4) {
            state.refreshDue.store(false, std::memory_order_release);
            state.defers = 0;
            owner.pumpTimer();
        }
        owner.notifyTimer();
    }
};
bool QueueDependencies::signalCpu(const Timeline& timeline, uint64_t value) {
    TimerGuard guard(*this);
    if (!timeline->signalCpu(value)) {
        return false;
    }
    // Observe the signal now, even when the title immediately rewinds the fence.
    advance();
    notifyTimer();
    return true;
}
QueueDependencies::Ticket QueueDependencies::retryQueue(Factory make) {
    auto ticket = std::make_shared<Unmade>();
    ticket->make = std::move(make);
    return ticket;
}
id<MTLCommandQueue> QueueDependencies::resolve(const Ticket& ticket, bool force) {
    if (ticket->queue || (!force && now() < ticket->retryAt)) {
        return ticket->queue;
    }
    ticket->queue = ticket->make();
    if (!ticket->queue) {
        ticket->retryAt = now() + retryDelay;
        ++pumped_.retries;
        return nil;
    }
    ticket->make = {};
    while (!ticket->work.empty()) {
        enqueue(ticket->queue, std::move(ticket->work.front()));
        ticket->work.pop_front();
    }
    return ticket->queue;
}
id<MTLCommandQueue> QueueDependencies::ensureQueue(const Ticket& ticket) {
    TimerGuard guard(*this);
    return ticket ? resolve(ticket, true) : nil;
}
void QueueDependencies::queueEvent(id<MTLCommandQueue> queue, Timeline timeline, uint64_t target,
                                   Command signal, const Ticket& unmade) {
    TimerGuard guard(*this);
    if (closed_) {
        return;
    }
    if (signal) {
        lower_->request(timeline, target);
        wake();
    }
    Step step{nil,
              {},
              0,
              signal ? Kind::signal : Kind::fence,
              reinterpret_cast<uintptr_t>(timeline.get()),
              target};
    step.fence = std::move(timeline);
    step.create = std::move(signal);
    enqueue(queue, std::move(step), unmade);
}
void QueueDependencies::signalInternal(id<MTLCommandQueue> queue, uint64_t value) {
    TimerGuard guard(*this);
    if (!internal_) {
        internal_ = fence(queue.device, 0);
    }
    Step step{nil, {}, 0, Kind::signal, 0, value};
    step.fence = internal_;
    step.create = [](id<MTLCommandQueue> q) { return [q commandBuffer]; };
    enqueue(queue, std::move(step));
}
uint64_t QueueDependencies::pollInternal() {
    TimerGuard guard(*this);
    advance();
    return internal_ ? completed(internal_) : 0;
}
bool QueueDependencies::armSignal(Step& step) {
    if (!step.create) {
        return true;
    }
    if (now() < step.retryAt) {
        return false;
    }
    auto timeline = step.fence->ensure();
    if (timeline && !step.command) {
        step.command = step.create(step.signalQueue);
    }
    if (timeline && step.command) {
        auto points = timeline->encodeSignal(step.target);
        if (!points.empty()) {
            for (auto& point : points) {
                [step.command encodeSignalEvent:point.event value:point.raw];
                MetalQueue::owe(step.command, point.event, point.raw);
            }
            step.signalPoint = points.front();
            step.create = {};
            return true;
        }
    }
    ++pumped_.retries;
    step.retryAt = now() + retryDelay;
    return false;
}
bool QueueDependencies::ready(Pending& item) {
    if (!item.event.signaledValue) {
        return false;
    }
    if (item.action) {
        if (!item.action()) {
            failed_ = true;
        }
        return true;
    }
    auto& p = item.point;
    if (p.op == MemoryPoint::compare) {
        return test(p);
    }
    uint64_t value = p.op == MemoryPoint::write ? p.value : counter_();
    if (p.op == MemoryPoint::gpuTime) {
        value = gpuTicks(value);
    }
    writeTitle(p.address, p.bytes, value);
    return true;
}
void QueueDependencies::writeTitle(uint64_t address, size_t bytes, uint64_t value) {
    if (!bytes || bytes > sizeof(value)) {
        failed_ = true;
        return;
    }
    auto pool = pool_ ? pool_(address, bytes) : nullptr;
    if (!pool) {
        if (mach_vm_write(mach_task_self(), address, reinterpret_cast<vm_offset_t>(&value),
                          bytes) != KERN_SUCCESS) {
            failed_ = true;
        }
        return;
    }
    // Pair with readPoolAtomic, including when a pool is visible at a second VA.
    auto* data = pool.get();
    if (bytes == 8 && !(uintptr_t(data) & 7)) {
        __atomic_store_n(reinterpret_cast<uint64_t*>(data), value, __ATOMIC_RELEASE);
    } else if (bytes == 4 && !(uintptr_t(data) & 3)) {
        __atomic_store_n(reinterpret_cast<uint32_t*>(data), uint32_t(value), __ATOMIC_RELEASE);
    } else {
        for (size_t i = 0; i < bytes; ++i) {
            __atomic_store_n(data + i, uint8_t(value >> (8 * i)), __ATOMIC_RELEASE);
        }
    }
}
bool QueueDependencies::test(const MemoryPoint& point) const {
    if (point.comparison < 1 || point.comparison > 8) {
        return true;
    }
    auto value = readTitle(point.address, point.bytes);
    return value && valueHolds(point, *value);
}
void QueueDependencies::notifyTimer() {
    std::scoped_lock guard(lower_->alarmLock);
    lower_->alarm = true;
    changed_.notify_one();
}
void QueueDependencies::wake() {
    if (!worker_.joinable()) {
        worker_ = std::jthread([this] { run(); });
    }
    notifyTimer();
}
QueueDependencies::Pumped QueueDependencies::counters() const {
    std::scoped_lock lock(lock_);
    return pumped_;
}
bool QueueDependencies::empty() const {
    std::scoped_lock lock(lock_);
    return held_.empty() && lower_->unmade.empty();
}
bool QueueDependencies::holdsWork(id<MTLCommandQueue> queue) const {
    std::scoped_lock lock(lock_);
    return std::ranges::any_of(held_, [queue](const Held& entry) { return entry.queue == queue; });
}
std::vector<id<MTLCommandBuffer>> QueueDependencies::segments() const {
    std::scoped_lock lock(lock_);
    std::vector<id<MTLCommandBuffer>> result;
    for (auto& q : held_) {
        for (auto& step : q.work) {
            if (step.command && step.kind == Kind::action) {
                result.push_back(step.command);
            }
        }
    }
    return result;
}
std::vector<QueueDependencies::Hold> QueueDependencies::holds() const {
    std::scoped_lock lock(lock_);
    std::vector<Hold> result;
    for (auto& queue : held_) {
        auto& step = queue.work.front();
        if (!step.since) {
            continue;
        }
        Hold h{queue.queue, step.kind, queue.work.size(), step.since, step.key, step.target, {}};
        std::ranges::copy_if(step.waits, std::back_inserter(h.unmet),
                             [this](const auto& w) { return !test(w); });
        result.push_back(std::move(h));
    }
    return result;
}
bool QueueDependencies::timerNeeded() const {
    std::scoped_lock guard(lock_);
    lower_->forgetReached();
    return !held_.empty() || !lower_->unmade.empty() || !pending_.empty() ||
           !lower_->checks.empty() || !lower_->requested.empty();
}
bool QueueDependencies::timerPollNeeded() const {
    std::scoped_lock guard(lock_);
    return fastPoll();
}
std::string QueueDependencies::describe(const Step& step) const {
    std::ostringstream text;
    if (step.kind == Kind::memory) {
        text << "value wait";
        for (auto& w : step.waits) {
            text << " 0x" << std::hex << w.address << " cmp " << std::dec << w.comparison
                 << " ref 0x" << std::hex << w.value << " mask 0x" << w.mask << " now ";
            if (auto actual = readTitle(w.address, w.bytes)) {
                text << "0x" << *actual;
            } else {
                text << "unmapped";
            }
        }
    } else if (step.kind == Kind::fence && step.fence) {
        text << "fence " << step.fence.get() << " wait for " << step.target << ", GPU at "
             << completed(step.fence);
    } else {
        text << "a signal or present not queued yet";
    }
    return text.str();
}
std::vector<std::string> QueueDependencies::stuck(uint64_t limitNs) const {
    std::scoped_lock guard(lock_);
    auto stamp = now();
    std::vector<std::string> result;
    lower_->forgetReached();
    for (auto& [key, request] : lower_->requested) {
        if (auto timeline = request.fence.lock(); timeline && stamp - request.since >= limitNs) {
            std::ostringstream text;
            text << "fence " << key << ": signal of " << request.target << " requested "
                 << double(stamp - request.since) / 1e6 << " ms ago, GPU at "
                 << completed(timeline);
            result.push_back(text.str());
        }
    }
    for (auto& queue : held_) {
        auto& head = queue.work.front();
        if (head.since && stamp - head.since >= limitNs) {
            std::ostringstream text;
            text << "queue " << (__bridge void*)queue.queue << ": " << queue.work.size()
                 << " held, head for " << double(stamp - head.since) / 1e6 << " ms, "
                 << describe(head);
            result.push_back(text.str());
        }
    }
    return result;
}
void QueueDependencies::traceHold(const Step& step, size_t depth, uint64_t elapsed, bool ok,
                                  bool broken) const {
    bool action = step.kind == Kind::action || step.kind == Kind::signal;
    if (action && (!ok || elapsed < 1'000'000'000)) {
        return;
    }
    auto disposition = broken ? "broken" : ok ? "released" : "waiting";
    std::fprintf(stderr, "Metal hold %s depth=%zu ms=%.2f %s\n", disposition, depth,
                 double(elapsed) / 1e6, describe(step).c_str());
}
bool QueueDependencies::Step::matches(const QueueDependencies& dependencies) const {
    auto satisfied = [&](const auto& w) { return dependencies.test(w); };
    if (!std::ranges::all_of(waits, satisfied)) {
        return false;
    }
    // A producer can revoke an earlier predicate while the later address is read.
    return waits.size() < 2 || std::all_of(waits.rbegin(), waits.rend(), satisfied);
}
bool QueueDependencies::checkHead(Step& step) {
    if (!step.fence) {
        return !step.ready || (step.ready() && step.matches(*this));
    }
    if (step.kind == Kind::signal) {
        return armSignal(step);
    }
    step.fence->ensure();
    return completed(step.fence) >= step.target;
}
bool QueueDependencies::runnable(Step& step, size_t depth) {
    static const auto limit = holdLimit();
    static const bool trace = std::getenv("MARTINI_TRACE_HOLD") != nullptr;
    bool ok = checkHead(step);
    if (ok && !step.since) {
        return true;
    }
    auto stamp = now();
    bool first = !step.since;
    if (first) {
        step.since = stamp;
        ++pumped_.holds;
        pumped_.waits += step.kind == Kind::memory;
    }
    auto elapsed = stamp - step.since;
    bool broken =
        !ok && limit && elapsed >= limit && (step.kind == Kind::memory || step.kind == Kind::fence);
    if (ok || broken) {
        ++pumped_.released;
        pumped_.broken += broken;
        pumped_.waited += elapsed;
    }
    if (broken || (trace && (first || ok))) {
        traceHold(step, depth, elapsed, ok, broken);
    }
    return ok || broken;
}
QueueDependencies::Backlog QueueDependencies::backlog(id<MTLCommandQueue> queue) {
    auto& count = outstanding_[reinterpret_cast<uintptr_t>((__bridge void*)queue)];
    if (!count) {
        count = std::make_shared<std::atomic_uint64_t>(0);
    }
    return count;
}
bool QueueDependencies::issue(const Step& step, bool first) {
    if (step.prepare) {
        step.prepare();
    }
    // Encoding runs unlocked. If a native failure arrived while preparing
    // this command, keep it at the FIFO head for cancellation by finish().
    if (step.command && halted_.test()) {
        return false;
    }
    // A fence token is retired by dropping its retained event, not GPU work.
    if (step.kind == Kind::fence) {
        ++pumped_.retired;
    } else if (step.command && step.kind == Kind::action) {
        pumped_.pieces += first;
        ++pumped_.segments;
    }
    if (step.command) {
        auto count = backlog(step.command.commandQueue);
        ++*count;
        MetalQueue::onRetire(step.command, ^(id<MTLCommandBuffer>) { --*count; });
        lower_->commit(*this, step.command);
        if (step.kind == Kind::signal && step.fence) {
            step.fence->point = step.signalPoint;
            step.fence->submitted(step.command.commandQueue, step.target);
        }
    }
    return true;
}
void QueueDependencies::enqueue(id<MTLCommandQueue> queue, Step step, const Ticket& unmade) {
    if (closed_) {
        return;
    }
    if (!queue && unmade) {
        queue = resolve(unmade, false);
    }
    if (!queue && unmade) {
        if (unmade->work.empty()) {
            lower_->unmade.push_back(unmade);
        }
        unmade->work.push_back(std::move(step));
        wake();
        return;
    }
    // A CPU predicate must not see the value preceding an outstanding GPU
    // write on its own queue. Bind after resolving a deferred queue, and
    // check the count only at the FIFO head so all predecessors are included.
    if (step.kind == Kind::memory && !step.ready) {
        step.ready = [count = backlog(queue)] { return *count == 0; };
    }
    if (step.kind == Kind::signal) {
        step.signalQueue = queue;
    }
    auto pending = std::ranges::find(held_, queue, &Held::queue);
    if (pending != held_.end()) {
        pending->work.push_back(std::move(step));
        notifyTimer();
        return;
    }
    if (!halted_.test() && !step.segment && runnable(step, 1) && issue(step)) {
        return;
    }
    held_.push_back({queue, {std::move(step)}});
    wake();
}
// Only the submission thread encodes title lists. The timer may find work, but
// never blocks a CPU signal or a value callback on SubmitJobs back-pressure.
void QueueDependencies::releaseWork(std::unique_lock<std::mutex>& lock) {
    if (!lower_->jobs || lower_->posted || lower_->selected) {
        return;
    }
    if (!lower_->wanted && !std::ranges::any_of(lower_->checks, &Lowering::Check::ready)) {
        return;
    }
    lower_->posted = true;
    auto* jobs = lower_->jobs;
    lock.unlock();
    if (!jobs->tryResume([this] { drainSegments(true); })) {
        lower_->posted = false;
    }
}
void QueueDependencies::schedule(SubmitJobs& jobs, id<MTLCommandQueue> queue,
                                 std::vector<Segment> pieces, const Ticket& unmade) {
    lower_->approaching.fetch_add(1, std::memory_order_relaxed);
    {
        TimerGuard guard(*this);
        lower_->approaching.fetch_sub(1, std::memory_order_relaxed);
        if (closed_) {
            return;
        }
        lower_->jobs = &jobs;
        for (auto& piece : pieces) {
            if (!piece.waits.empty()) {
                auto& w = piece.waits.front();
                pumped_.unknown += std::ranges::count_if(piece.waits, [](const MemoryPoint& p) {
                    return p.comparison < 1 || p.comparison > 8;
                });
                enqueue(queue,
                        {nil, {}, 0, Kind::memory, w.address, w.value, std::move(piece.waits)},
                        unmade);
            }
            Step step{nil, {}};
            step.segment = std::make_shared<Segment>(std::move(piece));
            enqueue(queue, std::move(step), unmade);
        }
    }
    drainSegments(false);
}
void QueueDependencies::finishSegment(const std::shared_ptr<Segment>& segment, Encoded result) {
    auto it = std::ranges::find_if(held_, [&](const Held& queue) {
        return !queue.work.empty() && queue.work.front().segment == segment;
    });
    if (it == held_.end()) {
        return;
    }
    auto& head = it->work.front();
    head.segment.reset();
    auto queue = it->queue;
    if (result.present) {
        auto count = backlog(queue);
        head.ready = [count, present = std::move(result.present)] {
            return *count < 64 && present();
        };
        return;
    }
    if (result.recover) {
        // A refused piece's fills cannot become visible ahead of either its
        // producers or earlier commands on this queue. Never wait here.
        head.ready = [queue, points = segment->points, recover = std::move(result.recover)] {
            if (MetalQueue::inFlight(queue) ||
                !std::ranges::all_of(points, &MetalFence::Point::reached)) {
                return false;
            }
            recover();
            return true;
        };
        return;
    }
    if (!result.command && !segment->points.empty()) {
        // An empty presentation still consumes a position in the FIFO. Without
        // a Metal command carry its waits forward at the head of the queue.
        head.ready = [points = segment->points] {
            return std::ranges::all_of(points, &MetalFence::Point::reached);
        };
        return;
    }
    head.command = result.command;
    if (!issue(head)) {
        return;
    }
    lower_->verify(*segment, queue, std::move(result.verify));
    it->work.pop_front();
    if (it->work.empty()) {
        held_.erase(it);
    }
}
bool QueueDependencies::verifyHeld(id<MTLCommandQueue> queue,
                                   std::span<const MetalFence::Point> points) const {
    static const bool enabled = trimmed(std::getenv("MARTINI_VALUE_EVENTS")) == "verify";
    if (!enabled) {
        return false;
    }
    std::scoped_lock guard(lock_);
    return !lower_->valueWaits(queue, points).empty();
}
QueueDependencies::LateCounts QueueDependencies::lateCounts() const {
    std::scoped_lock guard(lock_);
    return std::exchange(lower_->late, LateCounts{});
}
void QueueDependencies::drainSegments(bool posted) {
    std::unique_lock guard(lock_);
    if (posted) {
        lower_->posted = false;
    }
    while (!closed_ && !halted_.test()) {
        lower_->wanted = false;
        lower_->taking = true;
        advance();
        lower_->taking = false;
        auto segment = lower_->selected;
        std::vector<Lowering::Check> check;
        std::erase_if(lower_->checks, [&](Lowering::Check& item) {
            if (!item.ready()) {
                return false;
            }
            check.push_back(std::move(item));
            return true;
        });
        guard.unlock();
        for (auto& item : check) {
            auto counts = item.compare(
                item.consumer.ahead().value_or(MetalQueue::inFlight(item.consumer.queue)) == 0);
            std::scoped_lock update(lock_);
            for (size_t i = 0; i < counts.size(); ++i) {
                lower_->late[i] += counts[i];
            }
        }
        if (!segment) {
            return;
        }
        check.clear();
        // Drain temporary Metal views after each submission, not after the
        // entire queue pump. Release title lists outside the scheduler lock.
        @autoreleasepool {
            auto result = segment->encode(segment->points);
            guard.lock();
            finishSegment(segment, std::move(result));
            lower_->selected.reset();
            guard.unlock();
            segment.reset();
        }
        guard.lock();
    }
}
void QueueDependencies::ordered(id<MTLCommandQueue> queue, std::function<bool()> action) {
    TimerGuard lock(*this);
    if (!closed_) {
        advance();
        auto count = backlog(queue);
        enqueue(queue,
                {nil, [count, action = std::move(action)] { return *count < 64 && action(); }});
    }
}
void QueueDependencies::submit(id<MTLCommandBuffer> command, std::span<const MemoryPoint> waitAfter,
                               std::function<void()> prepare) {
    lower_->approaching.fetch_add(1, std::memory_order_relaxed);
    TimerGuard lock(*this);
    lower_->approaching.fetch_sub(1, std::memory_order_relaxed);
    lower_->handedOff = false;
    Step segment{command, {}};
    segment.prepare = std::move(prepare);
    if (waitAfter.empty()) {
        return enqueue(command.commandQueue, std::move(segment));
    }
    auto event = [command.device newSharedEvent];
    if (event) {
        [command encodeSignalEvent:event value:1];
        MetalQueue::owe(command, event, 1);
    }
    enqueue(command.commandQueue, std::move(segment));
    // Do not put an unresolved value wait on Metal. Its producer may still
    // be compiling a pipeline when the five-second GPU watchdog fires.
    pumped_.unknown += std::ranges::count_if(
        waitAfter, [](const MemoryPoint& p) { return p.comparison < 1 || p.comparison > 8; });
    auto ready = [this, command, event] {
        if (command.status == MTLCommandBufferStatusError) {
            failed_ = true;
            return true;
        }
        return event ? event.signaledValue != 0 : command.status == MTLCommandBufferStatusCompleted;
    };
    enqueue(command.commandQueue, {nil,
                                   std::move(ready),
                                   0,
                                   Kind::memory,
                                   waitAfter.front().address,
                                   waitAfter.front().value,
                                   {waitAfter.begin(), waitAfter.end()}});
}
// A wait, fence or ordered action separates two pieces. Finish the current
// piece's resource preparation in order, never crossing a still-held head.
void QueueDependencies::preparePiece(Held& queue) {
    for (auto& step : queue.work) {
        if (!step.command || step.kind != Kind::action || step.ready) {
            break;
        }
        if (step.prepare) {
            auto prepare = std::exchange(step.prepare, {});
            prepare();
        }
    }
}
bool QueueDependencies::tryLower(Held& queue) {
    Lowering::Plan plan;
    size_t n = 0;
    for (auto& step : queue.work) {
        if (step.kind != Kind::fence && step.kind != Kind::memory) {
            break;
        }
        if (!lower_->canLower(*this, step, plan)) {
            return false;
        }
        ++n;
    }
    if (!n || n == queue.work.size()) {
        return false;
    }
    auto& next = queue.work[n];
    if (next.kind == Kind::signal && !armSignal(next)) {
        return false;
    }
    if (!plan.deliver(*lower_, next, queue.queue)) {
        return false;
    }
    pumped_.loweredFences += plan.fences;
    pumped_.loweredValues += plan.values;
    pumped_.ahead += plan.sentAhead.size();
    for (auto& producer : plan.sentAhead) {
        lower_->sentAhead.emplace_back(producer, now());
    }
    while (n--) {
        auto& step = queue.work.front();
        if (step.since) {
            ++pumped_.released;
            pumped_.waited += now() - step.since;
        }
        issue(step);
        queue.work.pop_front();
    }
    return true;
}
bool QueueDependencies::issueReady(Held& queue) {
    bool moved = false;
    bool first = true;
    while (!queue.work.empty() && !queue.work.front().segment) {
        auto& step = queue.work.front();
        if (!runnable(step, queue.work.size())) {
            if (!tryLower(queue)) {
                break;
            }
            moved = first = true;
            continue;
        }
        if (step.prepare) {
            preparePiece(queue);
        }
        if (!issue(step, first)) {
            break;
        }
        first = !step.command || step.kind != Kind::action;
        queue.work.pop_front();
        moved = true;
    }
    auto* next = queue.work.empty() ? nullptr : queue.work.front().segment.get();
    if (next && next->canEncode() && lower_->selectNow()) {
        lower_->selected = queue.work.front().segment;
    }
    return moved;
}
void QueueDependencies::advance() {
    if (halted_.test()) {
        return;
    }
    lower_->handedOff = false;
    std::erase_if(lower_->unmade,
                  [&](const Ticket& ticket) { return resolve(ticket, false) != nil; });
    lower_->dropReached(pumped_);
    bool moved;
    do {
        moved = false;
        for (auto& queue : held_) {
            moved |= issueReady(queue);
        }
        std::erase_if(held_, [](const Held& queue) { return queue.work.empty(); });
    } while (moved && !held_.empty());
}
bool QueueDependencies::fastPoll() const {
    return !pending_.empty() || !lower_->unmade.empty() ||
           std::ranges::any_of(
               held_, [](const Held& queue) { return queue.work.front().kind != Kind::fence; });
}
void QueueDependencies::pumpTimer() {
    static const auto limit = holdLimit();
    if (lower_->shouldPump(!limit && pending_.empty())) {
        advance();
    }
    servicePending();
}
void QueueDependencies::servicePending() {
    std::erase_if(pending_, [this](Pending& item) {
        if (!ready(item)) {
            return false;
        }
        item.event.signaledValue = 2;
        return true;
    });
}
void QueueDependencies::waitTimer(unsigned micros) {
    std::unique_lock alarm(lower_->alarmLock);
    auto ready = [&] { return lower_->alarm; };
    if (micros) {
        changed_.wait_for(alarm, std::chrono::microseconds(micros), ready);
    } else {
        changed_.wait(alarm, ready);
    }
    lower_->alarm = false;
}
bool QueueDependencies::tickTimer(unsigned& delay) {
    std::unique_lock guard(lock_, std::defer_lock);
    if (!lower_->nonblock) {
        guard.lock();
    } else if (!guard.try_lock()) {
        lower_->refreshDue.store(true, std::memory_order_release);
        delay = 1000;
        return true;
    }
    if (closed_) {
        return false;
    }
    lower_->refreshDue.store(false, std::memory_order_release);
    lower_->defers = 0;
    pumpTimer();
    lower_->forgetReached();
    bool pending = !pending_.empty() || !held_.empty() || !lower_->unmade.empty() ||
                   !lower_->checks.empty() || !lower_->requested.empty();
    delay = lower_->idle && !pending ? 0u : (fastPoll() ? 20u : 1000u);
    releaseWork(guard);
    return true;
}
void QueueDependencies::run() {
    unsigned delay = 0;
    for (;;) {
        waitTimer(delay);
        @autoreleasepool {
            if (!tickTimer(delay)) {
                return;
            }
        }
    }
}
bool QueueDependencies::encode(id<MTLCommandBuffer> command, const MemoryPoint& point,
                               std::function<bool()> action) {
    auto event = [command.device newSharedEvent];
    if (!event) {
        return false;
    }
    TimerGuard lock(*this);
    if (closed_) {
        return false;
    }
    [command encodeSignalEvent:event value:1];
    [command encodeWaitForEvent:event value:2];
    MetalQueue::owe(command, event, 1);
    if (!action && point.op == MemoryPoint::write) {
        writesFor(command)->ranges.push_back({point.address, point.bytes, {}, point.value});
    }
    pending_.push_back({event, command, point, std::move(action)});
    wake();
    return true;
}
void QueueDependencies::abandon(id<MTLCommandBuffer> command) {
    TimerGuard guard(*this);
    std::erase_if(pending_, [command](const Pending& item) { return item.command == command; });
}
// A zero event value means Metal has not reported reaching this point.
// The queue may still be submitting an earlier command.
static void reportDrain(bool drained, const auto& pending) {
    if (drained) {
        return;
    }
    constexpr const char* names[] = {"compare", "write", "gpuTime", "systemTime"};
    std::fprintf(stderr, "Metal drain: pending=%zu\n", pending.size());
    for (const auto& item : std::span(pending).first(std::min<size_t>(8, pending.size()))) {
        id<MTLCommandBuffer> command = item.command;
        const auto& point = item.point;
        auto op = item.action ? "action" : names[point.op];
        std::fprintf(stderr,
                     "Metal pending: buffer=%p event=%p observed=%llu wait=2 op=%s "
                     "address=%#llx value=%llu\n",
                     (__bridge void*)command, (__bridge void*)item.event, item.event.signaledValue,
                     op, point.address, point.value);
    }
}
bool QueueDependencies::finish() {
    std::vector<Held> cancelled;
    {
        std::scoped_lock lock(lock_);
        if (closed_) {
            return MetalQueue::globalInFlight() == 0;
        }
        closed_ = true;
        notifyTimer();
        cancelled.swap(held_);
        lower_->forgetUnmade();
        lower_->checks.clear();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    // Never submit a held consumer past an unsatisfied wait. An already
    // constructed signal can own host bookkeeping even before submission.
    for (auto& queue : cancelled) {
        for (auto& step : queue.work) {
            if (step.command) {
                abandon(step.command);
                auto callbacks = std::move(owedBy(step.command)->callbacks);
                for (auto handler : callbacks) {
                    handler(step.command);
                }
            }
        }
    }
    cancelled.clear();
    // Submitted commands may still need a query or timestamp written by
    // the CPU. Service only those requests, never advance a guest fence.
    if (pending_.empty()) {
        auto drained = MetalQueue::drain();
        reportDrain(drained, pending_);
        return drained;
    }
    auto drained = MetalQueue::drain([this] { servicePending(); });
    reportDrain(drained, pending_);
    pending_.clear();
    return drained;
}
QueueDependencies::~QueueDependencies() {
    finish();
}
} // namespace martini::xbox
