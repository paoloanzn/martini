#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <list>
#include <thread>
#include <utility>
namespace martini::xbox {
namespace {
using Clock = std::chrono::steady_clock;
using Delay = std::chrono::milliseconds;
using Callback = std::function<void(bool)>;
constexpr uint32_t invalid = 0x80070057, aborted = 0x80004004;
} // namespace
class GameRuntime::TaskQueues {
    enum Mode : uint32_t { manual, parallel, serial, immediate };
    struct Port {
        Mode mode;
        bool started = false;
    };
    using Route = std::shared_ptr<Port>;
    struct Monitor {
        uint64_t context, callback;
    };
    struct Queue {
        std::array<Route, 2> ports;
        uint64_t id;
        std::map<uint64_t, Monitor> monitors;
        uint32_t refs = 1;
        bool terminated = false;
    };
    using Handle = std::shared_ptr<Queue>;
    struct Job {
        Handle owner;
        uint32_t index;
        Callback execute;
        uint64_t submitted = 0;
        Route port() const {
            return owner->ports[index];
        }
    };
    Host& host_;
    std::mutex lock_;
    std::condition_variable changed_;
    uint64_t next_ = 0x71000000;
    std::map<uint64_t, Handle> open_;
    std::map<uint64_t, std::weak_ptr<Port>> ports_;
    Handle process_;
    std::list<Job> ready_;
    std::multimap<Clock::time_point, Job> delayed_;
    std::list<TranslatedWorker> pool_, serialWorkers_;
    size_t active_ = 0;
    bool closing_ = false;
    Handle find(uint64_t id) {
        if (!id) {
            return process_;
        }
        auto it = open_.find(id);
        return it == open_.end() ? nullptr : it->second;
    }
    Handle make(Route a, Route b) {
        auto q = std::make_shared<Queue>();
        q->ports = {a, b};
        q->id = next_++;
        return q;
    }
    uint32_t publish(const Handle& q, uint64_t* out) {
        if (!q || !out) {
            return invalid;
        }
        if (!open_.emplace(q->id, q).second) {
            ++q->refs;
        } else {
            q->refs = 1;
        }
        *out = q->id;
        return 0;
    }
    void call(uint64_t fn, std::initializer_list<uint64_t> args) {
        if (!host_.invokeAddress(fn, args)) {
            host_.requestExit(0xc0000005);
        }
    }
    void deliver(Job j) {
        auto q = j.owner;
        auto index = j.index;
        auto now = j.port()->mode == immediate;
        Callback direct;
        bool canceled;
        {
            std::lock_guard guard(lock_);
            if (closing_) {
                return;
            }
            canceled = q->terminated;
            if (canceled || now) {
                direct = std::move(j.execute);
            }
            if (!canceled && !now) {
                auto port = j.port();
                if (port->mode == serial && !std::exchange(port->started, true)) {
                    serialWorkers_.emplace_back([this, port] { worker(port); });
                }
                ready_.push_back(std::move(j));
                wake();
            }
        }
        if (direct) {
            direct(canceled);
        }
        if (!canceled) {
            std::map<uint64_t, Monitor> monitors;
            {
                std::lock_guard guard(lock_);
                monitors = q->monitors;
            }
            for (auto& [_, m] : monitors) {
                call(m.callback, {m.context, q->id, index});
            }
        }
    }
    void wake() {
        // As in XTaskQueue's pool, a callback waiting on another callback
        // must not use up the worker needed to run it. Count only ready work.
        size_t demand = !delayed_.empty();
        for (const auto& job : ready_) {
            if (job.port()->mode == parallel) {
                ++demand;
            }
        }
        if (active_ + demand > pool_.size()) {
            pool_.emplace_back([this] { worker(); });
        }
        changed_.notify_all();
    }
    Callback take(const Route& port) {
        auto it = delayed_.begin();
        if (!port && it != delayed_.end() && it->first <= Clock::now()) {
            auto node = delayed_.extract(it);
            return [this, j = std::move(node.mapped())](bool) mutable { deliver(std::move(j)); };
        }
        auto ready = std::ranges::find_if(ready_, [&](const Job& j) {
            return port ? j.port() == port : j.port()->mode == parallel;
        });
        if (ready == ready_.end()) {
            return {};
        }
        auto task = std::move(ready->execute);
        ready_.erase(ready);
        return task;
    }
    Callback nextJob(std::unique_lock<std::mutex>& lock, const Route& port) {
        while (!closing_) {
            if (auto task = take(port)) {
                return task;
            }
            if (port) {
                if (port.use_count() == 1) {
                    return {};
                }
                changed_.wait_for(lock, std::chrono::seconds(1));
            } else if (delayed_.empty()) {
                changed_.wait(lock);
            } else {
                auto due = delayed_.begin()->first;
                changed_.wait_until(lock, due);
            }
        }
        return {};
    }
    void worker(const Route& port = {}) {
        bool initialized = false;
        std::unique_lock lock(lock_);
        while (auto fn = nextJob(lock, port)) {
            active_ += !port;
            lock.unlock();
            try {
                if (!initialized) {
                    initialized = host_.threadLibraries(true);
                }
                if (initialized) {
                    fn(false);
                } else {
                    host_.requestExit(0xc0000142);
                }
            } catch (...) {
                host_.requestExit(0xc0000017);
            }
            lock.lock();
            active_ -= !port;
        }
        lock.unlock();
        if (initialized) {
            host_.threadLibraries(false);
        }
        host_.finishThread();
    }

  public:
    explicit TaskQueues(Host& host) : host_(host) {
        process_ = make(std::make_shared<Port>(parallel), std::make_shared<Port>(parallel));
    }
    ~TaskQueues() {
        shutdown();
    }
    void interrupt() {
        std::lock_guard guard(lock_);
        closing_ = true;
        changed_.notify_all();
    }
    void shutdown() {
        interrupt();
        pool_.clear();
        serialWorkers_.clear();
    }
    uint32_t create(uint32_t a, uint32_t b, uint64_t* out) {
        if (a > 3 || b > 3 || !out) {
            return invalid;
        }
        std::lock_guard guard(lock_);
        auto q = make(std::make_shared<Port>(Mode(a)), std::make_shared<Port>(Mode(b)));
        return publish(q, out);
    }
    uint32_t composite(uint64_t a, uint64_t b, uint64_t* out) {
        std::lock_guard guard(lock_);
        if (!ports_.contains(a) || !ports_.contains(b)) {
            return invalid;
        }
        auto x = ports_[a].lock(), y = ports_[b].lock();
        if (!x || !y) {
            return invalid;
        }
        return publish(make(x, y), out);
    }
    uint32_t port(uint64_t id, uint32_t index, uint64_t* out) {
        std::lock_guard guard(lock_);
        auto q = find(id);
        if (!q || index > 1 || !out) {
            return invalid;
        }
        auto p = q->ports[index];
        for (auto& [key, weak] : ports_) {
            if (weak.lock() == p) {
                *out = key;
                return 0;
            }
        }
        *out = next_++;
        ports_[*out] = p;
        return 0;
    }
    uint32_t duplicate(uint64_t id, uint64_t* out) {
        std::lock_guard guard(lock_);
        return publish(find(id), out);
    }
    void close(uint64_t id) {
        std::lock_guard guard(lock_);
        auto q = find(id);
        if (id && q && !--q->refs) {
            open_.erase(id);
        }
    }
    uint8_t process(uint64_t* out) {
        std::lock_guard guard(lock_);
        if (out) {
            *out = 0;
            if (process_) {
                publish(process_, out);
            }
        }
        return bool(process_);
    }
    void select(uint64_t id) {
        std::lock_guard guard(lock_);
        process_ = id ? find(id) : nullptr;
    }
    // Host dialog work must run even when the title has a manual dispatch queue.
    bool background(Callback fn) {
        std::lock_guard guard(lock_);
        if (closing_) {
            return false;
        }
        auto port = std::make_shared<Port>(parallel);
        ready_.push_back({make(port, port), 0, std::move(fn)});
        wake();
        return true;
    }
    uint32_t submit(uint64_t id, uint32_t index, uint32_t delay, Callback fn) {
        std::unique_lock lock(lock_);
        auto q = find(id);
        if (!q || index > 1 || !fn) {
            return invalid;
        }
        if (q->terminated || closing_) {
            return aborted;
        }
        Job j{q, index, std::move(fn)};
        if (delay) {
            j.submitted = next_++;
            delayed_.emplace(Clock::now() + Delay(delay), std::move(j));
            wake();
        } else {
            lock.unlock();
            deliver(std::move(j));
        }
        return 0;
    }
    uint32_t post(uint64_t id, uint32_t index, uint32_t delay, uint64_t ctx, uint64_t fn) {
        if (!fn) {
            return invalid;
        }
        return submit(id, index, delay,
                      [this, ctx, fn](bool canceled) { call(fn, {ctx, canceled}); });
    }
    uint8_t dispatch(uint64_t id, uint32_t index, uint32_t timeout) {
        std::unique_lock lock(lock_);
        auto q = find(id);
        if (!q || index > 1) {
            return 0;
        }
        auto p = q->ports[index];
        if (p->mode != manual) {
            return 0;
        }
        auto due = timeout == UINT32_MAX ? Clock::time_point::max() : Clock::now() + Delay(timeout);
        while (!closing_ && !q->terminated) {
            auto it = std::ranges::find_if(ready_, [&](auto& job) { return job.port() == p; });
            if (it != ready_.end()) {
                auto task = std::move(it->execute);
                ready_.erase(it);
                lock.unlock();
                task(false);
                return 1;
            }
            if (Clock::now() >= due) {
                return 0;
            }
            changed_.wait_until(lock, due);
        }
        return 0;
    }
    uint32_t monitor(uint64_t id, uint64_t ctx, uint64_t fn, uint64_t* out) {
        std::lock_guard guard(lock_);
        auto q = find(id);
        if (!q || !fn || !out) {
            return invalid;
        }
        *out = next_++;
        q->monitors[*out] = {ctx, fn};
        return 0;
    }
    void unmonitor(uint64_t id, uint64_t token) {
        std::lock_guard guard(lock_);
        if (auto q = find(id)) {
            q->monitors.erase(token);
        }
    }
    uint32_t terminate(uint64_t id, uint64_t ctx, uint64_t fn) {
        std::unique_lock lock(lock_);
        auto q = find(id);
        if (!q) {
            return invalid;
        }
        q->terminated = true;
        std::vector<Callback> canceled;
        // A composite shares the actual port. Termination drains each manual
        // or serial port, but does not pull tasks back out of the thread pool.
        for (const auto& port : q->ports) {
            if (port->mode == parallel) {
                continue;
            }
            ready_.remove_if([&](Job& job) {
                if (job.port() != port) {
                    return false;
                }
                canceled.push_back(std::move(job.execute));
                return true;
            });
        }
        std::map<uint64_t, Callback> waiting;
        std::erase_if(delayed_, [&](auto& pair) {
            auto& job = pair.second;
            if (job.owner != q) {
                return false;
            }
            waiting.emplace(job.submitted, std::move(job.execute));
            return true;
        });
        lock.unlock();
        changed_.notify_all();
        for (auto& task : canceled) {
            task(true);
        }
        for (auto& [_, task] : waiting) {
            task(true);
        }
        if (fn) {
            call(fn, {ctx});
        }
        return 0;
    }
};
void GameRuntime::interruptQueues() {
    {
        std::lock_guard guard(lock_);
        interrupted_ = true;
    }
    published_.notify_all();
    if (queues_) {
        queues_->interrupt();
    }
}
void GameRuntime::stopQueues() {
    interruptQueues();
    if (queues_) {
        queues_->shutdown();
    }
}
// A zeroed block can reuse the address of an abandoned completed call.
// A pending block or a block with unconsumed bytes still belongs to its provider.
bool GameRuntime::prepare(AsyncBlock* b, std::unique_lock<std::mutex>& guard) {
    if (dialogs_.contains(b)) {
        return false;
    }
    auto it = calls_.find(b);
    if (it == calls_.end() && !results_.contains(b)) {
        return true;
    }
    if (std::ranges::any_of(b->internal, [](auto x) { return x != 0; })) {
        return false;
    }
    if (it == calls_.end()) {
        results_.erase(b);
        return true;
    }
    if (!it->second->done) {
        return false;
    }
    auto prior = it->second;
    calls_.erase(it);
    guard.unlock();
    invoke(prior, 4, b);
    guard.lock();
    return !calls_.contains(b) && !dialogs_.contains(b) && !results_.contains(b);
}
void GameRuntime::postCompletion(Completion target) {
    if (!target.callback) {
        return;
    }
    // The title can recycle the block as soon as it sees completion. Never
    // fetch a callback or a queue from its new contents.
    auto deliver = [this, target](bool) {
        if (!host_.invokeAddress(target.callback,
                                 std::array{reinterpret_cast<uint64_t>(target.block)})) {
            host_.requestExit(0xc0000005);
        }
    };
    if (queues_->submit(target.queue, 1, 0, deliver) != 0) {
        deliver(true);
    }
}
namespace {
constexpr uint32_t pending = 0x8000000a;
}
uint32_t GameRuntime::textEntry(AsyncBlock* b, TextRequest input) {
    if (!b) {
        return invalid;
    }
    auto request = std::make_shared<TextRequest>(std::move(input));
    {
        std::unique_lock guard(lock_);
        if (!prepare(b, guard)) {
            return invalid;
        }
        dialogs_.emplace(b, request);
        b->internal[1] = pending;
        b->internal[2] = 0;
    }
    if (!queues_->background([this, b, request](bool) { endDialog(b, request, request->ask()); })) {
        endDialog(b, request, {Operation::textEntry, SaveStatus(aborted), {}});
    }
    return 0;
}
void GameRuntime::endDialog(AsyncBlock* b, const std::shared_ptr<TextRequest>& request,
                            Result value) {
    Completion target{};
    {
        std::lock_guard guard(lock_);
        auto found = dialogs_.find(b);
        if (found == dialogs_.end() || found->second != request) {
            return;
        }
        target = {b, b->queue, b->callback};
        dialogs_.erase(found);
        b->internal[1] = uint32_t(value.status);
        b->internal[2] = value.data.size();
        if (!value.data.empty()) {
            results_.insert_or_assign(b, std::move(value));
        }
    }
    published_.notify_all();
    postCompletion(target);
}
uint32_t GameRuntime::asyncStatus(AsyncBlock* b, bool wait) {
    if (!b) {
        return invalid;
    }
    std::unique_lock lock(lock_);
    if (wait) {
        published_.wait(lock, [&] { return interrupted_ || uint32_t(b->internal[1]) != pending; });
    }
    return uint32_t(b->internal[1]);
}
uint32_t GameRuntime::invoke(const Call& call, uint32_t op, AsyncBlock* b, size_t size,
                             uint64_t buffer) {
    uint64_t block = reinterpret_cast<uint64_t>(b);
    if (call->work) {
        if (op == 0) {
            return schedule(b, 0);
        }
        if (op != 1) {
            return 0;
        }
        auto status = host_.invokeAddress(call->provider, std::array{block});
        return status ? uint32_t(status->r[0]) : aborted;
    }
    uint64_t args[] = {block, size, buffer, call->context};
    auto status = host_.invokeAddress(
        call->provider, std::array<uint64_t, 2>{op, reinterpret_cast<uint64_t>(args)});
    return status ? uint32_t(status->r[0]) : aborted;
}
uint32_t GameRuntime::begin(AsyncBlock* b, uint64_t ctx, uint64_t identity, uint64_t provider,
                            bool work) {
    if (!b || !provider) {
        return invalid;
    }
    auto call = std::make_shared<AsyncCall>(ctx, identity, provider, work);
    {
        std::unique_lock guard(lock_);
        if (!prepare(b, guard)) {
            return invalid;
        }
        calls_.emplace(b, call);
        b->internal[1] = pending;
        b->internal[2] = 0;
    }
    auto status = invoke(call, 0, b);
    if (int32_t(status) < 0) {
        publish(b, status, 0, call);
    }
    return 0;
}
uint32_t GameRuntime::schedule(AsyncBlock* b, uint32_t delay) {
    Call call;
    {
        std::lock_guard guard(lock_);
        auto it = calls_.find(b);
        if (it == calls_.end()) {
            return invalid;
        }
        call = it->second;
    }
    return queues_->submit(b->queue, 0, delay, [this, b, call](bool canceled) {
        {
            std::lock_guard guard(lock_);
            auto it = calls_.find(b);
            if (it == calls_.end() || it->second != call || call->done) {
                return;
            }
        }
        publish(b, canceled ? aborted : invoke(call, 1, b), 0, call);
    });
}
void GameRuntime::publish(AsyncBlock* b, uint32_t status, size_t size, Call expected) {
    if (status == pending) {
        return;
    }
    bool cleanup = int32_t(status) < 0 || !size;
    std::unique_lock guard(lock_);
    auto it = calls_.find(b);
    if (it == calls_.end() || it->second->done || (expected && it->second != expected)) {
        return;
    }
    auto call = it->second;
    call->done = true;
    Completion target{b, b->queue, b->callback};
    if (cleanup) {
        // Cleanup can re-enter the host and may still need the old block.
        guard.unlock();
        invoke(call, 4, b);
        guard.lock();
        calls_.erase(b);
    }
    b->internal[2] = size;
    b->internal[1] = status;
    guard.unlock();
    published_.notify_all();
    postCompletion(target);
}
void GameRuntime::cancel(AsyncBlock* b) {
    std::shared_ptr<TextRequest> dialog;
    {
        std::lock_guard guard(lock_);
        if (auto it = dialogs_.find(b); it != dialogs_.end()) {
            dialog = it->second;
        }
    }
    if (dialog) {
        endDialog(b, dialog, {Operation::textEntry, SaveStatus(aborted), {}});
        return;
    }
    Call call;
    {
        std::lock_guard guard(lock_);
        auto it = calls_.find(b);
        if (it == calls_.end() || it->second->done) {
            return;
        }
        call = it->second;
    }
    invoke(call, 3, b);
    publish(b, aborted, 0, call);
}
uint32_t GameRuntime::result(AsyncBlock* b, uint64_t identity, size_t n, uint64_t out,
                             uint64_t* used) {
    if (!b) {
        return invalid;
    }
    std::unique_lock lock(lock_);
    uint32_t status = b->internal[1];
    auto size = b->internal[2];
    if (int32_t(status) < 0) {
        return status;
    }
    if (!size) {
        if (used) {
            *used = 0;
        }
        return status;
    }
    auto it = calls_.find(b);
    if (it == calls_.end()) {
        return results_.contains(b) ? invalid : 0x8000000e;
    }
    if (it->second->identity != identity) {
        return invalid;
    }
    if (n < size || !out) {
        return 0x8007007a;
    }
    auto call = it->second;
    calls_.erase(it);
    lock.unlock();
    status = invoke(call, 2, b, n, out);
    if (used) {
        *used = size;
    }
    invoke(call, 4, b);
    return status;
}
void GameRuntime::providerMethodsAsync() {
    auto& m = taskMethods_;
    m[3] = host_.method(
        "iib>w",
        +[](Area* a, AsyncBlock* b, uint8_t wait) { return a->owner->asyncStatus(b, wait); });
    m[4] = networkMethods_[9];
    m[5] = host_.method("ii>v", +[](Area* a, AsyncBlock* b) { a->owner->cancel(b); });
    m[6] = host_.method(
        "iii>w",
        +[](Area* a, AsyncBlock* b, uint64_t fn) { return a->owner->begin(b, 0, 0, fn, true); });
    m[7] = host_.method(
        "iiiiii>w", +[](Area* a, AsyncBlock* b, uint64_t ctx, uint64_t id, uint64_t, uint64_t fn) {
            return a->owner->begin(b, ctx, id, fn);
        });
    m[9] = host_.method(
        "iiw>w",
        +[](Area* a, AsyncBlock* b, uint32_t delay) { return a->owner->schedule(b, delay); });
    m[10] = host_.method(
        "iiwi>v", +[](Area* a, AsyncBlock* b, uint32_t status, uint64_t n) {
            a->owner->publish(b, status, n);
        });
    m[11] = host_.method(
        "iiiiii>w", +[](Area* a, AsyncBlock* b, uint64_t identity, uint64_t n, uint64_t out,
                        uint64_t* used) { return a->owner->result(b, identity, n, out, used); });
}
void GameRuntime::bindTasks() {
    constexpr Guid id = {0xcb, 0x7d, 0x3b, 7,    0xcf, 0x1f, 0x30, 0x40,
                         0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28};
    interfaces_[{id, id}] = &taskArea_;
    queues_ = std::make_shared<TaskQueues>(host_);
    auto& m = taskMethods_;
    m[1] = m[2] = methods_[1];
    providerMethodsAsync();
    m[12] = host_.method(
        "iwwi>w", +[](Area* a, uint32_t w, uint32_t c, uint64_t* out) {
            return a->owner->queues_->create(w, c, out);
        });
    m[13] = host_.method(
        "iiii>w", +[](Area* a, uint64_t w, uint64_t c, uint64_t* out) {
            return a->owner->queues_->composite(w, c, out);
        });
    m[14] = host_.method(
        "iiwi>w", +[](Area* a, uint64_t q, uint32_t p, uint64_t* out) {
            return a->owner->queues_->port(q, p, out);
        });
    m[15] = host_.method(
        "iii>w",
        +[](Area* a, uint64_t q, uint64_t* out) { return a->owner->queues_->duplicate(q, out); });
    m[16] = host_.method(
        "iiww>b", +[](Area* a, uint64_t q, uint32_t p, uint32_t ms) {
            return a->owner->queues_->dispatch(q, p, ms);
        });
    m[17] = host_.method("ii>v", +[](Area* a, uint64_t q) { a->owner->queues_->close(q); });
    m[18] = host_.method(
        "iiwii>w", +[](Area* a, uint64_t q, uint32_t p, uint64_t ctx, uint64_t fn) {
            return a->owner->queues_->post(q, p, 0, ctx, fn);
        });
    m[19] = host_.method(
        "iiwwii>w", +[](Area* a, uint64_t q, uint32_t p, uint32_t ms, uint64_t ctx, uint64_t fn) {
            return a->owner->queues_->post(q, p, ms, ctx, fn);
        });
    m[22] = host_.method(
        "iibii>w", +[](Area* a, uint64_t q, uint8_t, uint64_t ctx, uint64_t fn) {
            return a->owner->queues_->terminate(q, ctx, fn);
        });
    m[23] = host_.method(
        "iiiii>w", +[](Area* a, uint64_t q, uint64_t ctx, uint64_t fn, uint64_t* out) {
            return a->owner->queues_->monitor(q, ctx, fn, out);
        });
    m[24] = host_.method(
        "iii>v",
        +[](Area* a, uint64_t q, uint64_t token) { a->owner->queues_->unmonitor(q, token); });
    m[25] = host_.method(
        "ii>b", +[](Area* a, uint64_t* out) { return a->owner->queues_->process(out); });
    m[26] = host_.method("ii>v", +[](Area* a, uint64_t q) { a->owner->queues_->select(q); });
    m[29] = host_.method("i>v", +[](Area*) {});
}
} // namespace martini::xbox
