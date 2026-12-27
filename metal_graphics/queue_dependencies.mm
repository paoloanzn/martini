#include "queue_dependencies.hpp"

#include "telemetry/frame_events.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <semaphore>
#include <system_error>
#include <utility>
namespace martini::xbox {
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
    if (collect() >= value && std::all_of(epochs_.begin() + 1, epochs_.end(),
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
    if (auto text = std::getenv("BAREMETAL_SUBMIT_THREAD")) {
        result.threaded = std::string_view(text) != "0";
    }
    if (auto text = std::getenv("BAREMETAL_SUBMIT_LOOKAHEAD")) {
        result.frame = std::string_view(text) == "frame";
    }
    if (auto text = std::getenv("BAREMETAL_SUBMIT_LEAD")) {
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
    const char* text = std::getenv("BAREMETAL_HOLD_LIMIT");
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
    if (mach_vm_write(mach_task_self(), p.address, reinterpret_cast<vm_offset_t>(&value),
                      p.bytes) != KERN_SUCCESS) {
        failed_ = true;
    }
    return true;
}
bool QueueDependencies::test(const MemoryPoint& point) const {
    if (point.comparison < 1 || point.comparison > 8) {
        return true;
    }
    uint64_t value = 0;
    mach_vm_size_t size = 0;
    return mach_vm_read_overwrite(mach_task_self(), point.address, point.bytes,
                                  reinterpret_cast<mach_vm_address_t>(&value),
                                  &size) == KERN_SUCCESS &&
           size == point.bytes && compareValue(point.comparison, value & point.mask, point.value);
}
void QueueDependencies::wake() {
    if (!worker_.joinable()) {
        worker_ = std::jthread([this] { run(); });
    }
    changed_.notify_one();
}
QueueDependencies::Pumped QueueDependencies::counters() const {
    std::scoped_lock lock(lock_);
    return pumped_;
}
bool QueueDependencies::empty() const {
    std::scoped_lock lock(lock_);
    return held_.empty();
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
bool QueueDependencies::Step::matches(const QueueDependencies& dependencies) const {
    auto satisfied = [&](const auto& w) { return dependencies.test(w); };
    if (!std::ranges::all_of(waits, satisfied)) {
        return false;
    }
    // A producer can revoke an earlier predicate while the later address is read.
    return waits.size() < 2 || std::all_of(waits.rbegin(), waits.rend(), satisfied);
}
bool QueueDependencies::runnable(Step& step, size_t depth) {
    static const auto limit = holdLimit();
    static const bool trace = std::getenv("BAREMETAL_TRACE_HOLD") != nullptr;
    if (!step.ready) {
        return true;
    }
    auto ok = step.ready() && step.matches(*this);
    if (ok && !step.since) {
        return true;
    }
    auto stamp = now();
    bool first = !step.since;
    if (first) {
        step.since = stamp;
        ++pumped_.holds;
    }
    auto elapsed = stamp - step.since;
    bool broken = !ok && limit && elapsed >= limit && step.kind != Kind::action;
    if (ok || broken) {
        ++pumped_.released;
        pumped_.broken += broken;
        pumped_.waited += elapsed;
    }
    if (broken || (trace && (first || ok))) {
        auto disposition = std::array{"waiting", "released", "broken"};
        std::fprintf(stderr, "Metal hold %s kind=%u key=%llx target=%llu depth=%zu ms=%.2f\n",
                     disposition[unsigned(ok) + 2 * unsigned(broken)], unsigned(step.kind),
                     (unsigned long long)step.key, (unsigned long long)step.target, depth,
                     double(elapsed) / 1e6);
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
void QueueDependencies::issue(const Step& step, bool first) {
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
        [step.command addCompletedHandler:^(id<MTLCommandBuffer>) { --*count; }];
        [step.command commit];
    }
}
void QueueDependencies::enqueue(id<MTLCommandQueue> queue, Step step) {
    for (auto& held : held_) {
        if (held.queue == queue) {
            held.work.push_back(std::move(step));
            return;
        }
    }
    if (closed_ || runnable(step, 1)) {
        if (step.prepare) {
            step.prepare();
        }
        issue(step);
        return;
    }
    held_.push_back({queue, {std::move(step)}});
    wake();
}
void QueueDependencies::ordered(id<MTLCommandQueue> queue, std::function<bool()> action) {
    std::scoped_lock lock(lock_);
    if (!closed_) {
        advance();
        auto count = backlog(queue);
        enqueue(queue,
                {nil, [count, action = std::move(action)] { return *count < 64 && action(); }});
    }
}
void QueueDependencies::submit(id<MTLCommandBuffer> command, std::span<const MemoryPoint> waitAfter,
                               std::function<void()> prepare) {
    std::scoped_lock lock(lock_);
    Step segment{command, {}};
    segment.prepare = std::move(prepare);
    if (waitAfter.empty()) {
        return enqueue(command.commandQueue, std::move(segment));
    }
    auto event = [command.device newSharedEvent];
    if (event) {
        [command encodeSignalEvent:event value:1];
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
void QueueDependencies::signal(id<MTLCommandBuffer> command) {
    std::scoped_lock lock(lock_);
    enqueue(command.commandQueue, {command, {}, 0, Kind::signal});
}
void QueueDependencies::wait(id<MTLCommandBuffer> command, id<MTLSharedEvent> event,
                             uint64_t value) {
    std::scoped_lock lock(lock_);
    enqueue(command.commandQueue,
            {command, [event, value] { return event.signaledValue >= value; }, 0, Kind::fence,
             reinterpret_cast<uintptr_t>((__bridge void*)event), value});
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
bool QueueDependencies::issueReady(Held& queue) {
    bool moved = false;
    bool first = true;
    while (!queue.work.empty()) {
        auto& step = queue.work.front();
        if (!runnable(step, queue.work.size())) {
            break;
        }
        if (step.prepare) {
            preparePiece(queue);
        }
        issue(step, first);
        first = !step.command || step.kind != Kind::action;
        queue.work.pop_front();
        moved = true;
    }
    return moved;
}
void QueueDependencies::advance() {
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
    return !pending_.empty() || std::ranges::any_of(held_, [](const Held& queue) {
        return queue.work.front().kind != Kind::fence;
    });
}
void QueueDependencies::run() {
    std::unique_lock lock(lock_);
    while (!closed_) {
        changed_.wait(lock, [&] { return closed_ || !pending_.empty() || !held_.empty(); });
        @autoreleasepool {
            advance();
            std::erase_if(pending_, [&](Pending& item) {
                if (!ready(item)) {
                    return false;
                }
                item.event.signaledValue = 2;
                return true;
            });
        }
        if (!closed_ && (!pending_.empty() || !held_.empty())) {
            changed_.wait_for(lock, std::chrono::microseconds(fastPoll() ? 20 : 500));
        }
    }
}
bool QueueDependencies::encode(id<MTLCommandBuffer> command, const MemoryPoint& point,
                               std::function<bool()> action) {
    auto event = [command.device newSharedEvent];
    if (!event) {
        return false;
    }
    std::scoped_lock lock(lock_);
    if (closed_) {
        return false;
    }
    [command encodeSignalEvent:event value:1];
    [command encodeWaitForEvent:event value:2];
    pending_.push_back({event, point, std::move(action)});
    wake();
    return true;
}
void QueueDependencies::finish() {
    {
        std::scoped_lock lock(lock_);
        if (closed_) {
            return;
        }
        closed_ = true;
        changed_.notify_all();
        for (auto& p : pending_) {
            p.event.signaledValue = 2;
        }
        pending_.clear();
        for (auto& queue : held_) {
            for (auto& step : queue.work) {
                if (step.prepare) {
                    step.prepare();
                }
                [step.command commit];
            }
        }
        held_.clear();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
}
QueueDependencies::~QueueDependencies() {
    finish();
}
} // namespace martini::xbox
