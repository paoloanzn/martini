#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <condition_variable>
#include <list>
#include <thread>

namespace martini::xbox {
namespace {
using namespace std::chrono;
using Instant = steady_clock::time_point;
Instant deadline(int64_t fileTime) {
    // Negative FILETIME is relative; positive values count 100 ns from 1601.
    using Units = duration<int64_t, std::ratio<1, 10000000>>;
    auto now = steady_clock::now();
    auto epoch =
        duration_cast<Units>(system_clock::now().time_since_epoch()).count() + 116444736000000000LL;
    uint64_t ticks =
        fileTime < 0 ? 0 - uint64_t(fileTime) : uint64_t(fileTime > epoch ? fileTime - epoch : 0);
    if (ticks >= uint64_t(duration_cast<Units>(Instant::max() - now).count())) {
        return Instant::max();
    }
    return now + Units(ticks);
}
enum class Type { work, timer, wait, legacy };
struct Task {
    Type type;
    uint64_t id, function, context;
    unsigned pending = 0, running = 0;
    uint64_t version = 0;
    Instant due = Instant::max();
    milliseconds period{};
    std::stop_source arm;
};
using Ticket = std::shared_ptr<Task>;
struct Invocation {
    Ticket ticket;
    uint32_t result;
};
struct Instance {
    Ticket ticket;
    bool detached = false;
    std::vector<uint64_t> modules;
};
thread_local Instance* executing = nullptr;
} // namespace
class CallbackPool {
    Host& host_;
    std::mutex lock_;
    std::condition_variable changed_;
    std::deque<Invocation> queue_;
    std::map<uint64_t, Ticket> objects_;
    std::list<TranslatedWorker> workers_;
    struct Watch {
        std::atomic_bool finished = false;
        std::jthread thread;
    };
    std::list<Watch> waits_;
    std::jthread timer_;
    unsigned active_ = 0;
    uint64_t next_ = 0x61000000;
    bool closing_ = false;
    static CallbackPool& current() {
        return *ThreadEnvironment::currentHost().callbacks_;
    }
    Ticket lookup(uint64_t id) {
        auto it = objects_.find(id);
        return it == objects_.end() ? nullptr : it->second;
    }
    static void release(Instance* item) {
        if (!executing || executing != item || item->detached) {
            return;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        item->detached = true;
        --item->ticket->running;
        self.changed_.notify_all();
    }
    void invoke(Instance& instance, uint32_t result) {
        auto& t = *instance.ticket;
        uint64_t args[] = {reinterpret_cast<uint64_t>(&instance), t.context, t.id, result};
        std::span<const uint64_t> input(args);
        if (t.type == Type::legacy) {
            input = input.subspan(1, 1);
        } else if (t.type != Type::wait) {
            input = input.first(3);
        }
        if (!host_.invokeAddress(t.function, input)) {
            host_.requestExit(0xc0000005);
        }
        for (auto module : instance.modules) {
            host_.retainModule(module, false);
        }
    }
    void worker() {
        bool initialized = false;
        std::unique_lock lock(lock_);
        for (;;) {
            changed_.wait(lock, [&] { return closing_ || !queue_.empty(); });
            if (closing_) {
                break;
            }
            auto job = std::move(queue_.front());
            queue_.pop_front();
            --job.ticket->pending;
            ++job.ticket->running;
            ++active_;
            lock.unlock();
            Instance instance{job.ticket, false, {}};
            executing = &instance;
            try {
                if (!initialized) {
                    initialized = host_.threadLibraries(true);
                }
                if (initialized) {
                    invoke(instance, job.result);
                } else {
                    host_.requestExit(0xc0000142);
                }
            } catch (...) {
                host_.requestExit(0xc0000017);
            }
            executing = nullptr;
            lock.lock();
            --active_;
            if (!instance.detached) {
                --job.ticket->running;
            }
            changed_.notify_all();
        }
        lock.unlock();
        if (initialized) {
            host_.threadLibraries(false);
        }
        host_.finishThread();
    }
    void enqueue(const Ticket& ticket, uint32_t result = 0) {
        if (closing_ || !ticket) {
            return;
        }
        if (active_ + queue_.size() >= workers_.size() && workers_.size() < 32) {
            workers_.emplace_back([this] { worker(); });
        }
        ++ticket->pending;
        queue_.push_back({ticket, result});
        changed_.notify_all();
    }
    void timers() {
        std::unique_lock lock(lock_);
        while (!closing_) {
            auto now = steady_clock::now(), next = Instant::max();
            for (auto& [_, t] : objects_) {
                if (t->due <= now) {
                    enqueue(t);
                    t->due = t->period.count() ? std::max(now, t->due) + t->period : Instant::max();
                }
                next = std::min(next, t->due);
            }
            if (next == Instant::max()) {
                changed_.wait(lock);
            } else {
                changed_.wait_until(lock, next);
            }
        }
    }
    static void armTimer(uint64_t id, const int64_t* due, uint32_t period, uint32_t) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto t = self.lookup(id);
        if (!t || self.closing_) {
            return;
        }
        t->due = due ? deadline(*due) : Instant::max();
        t->period = milliseconds(period);
        if (due && !self.timer_.joinable()) {
            self.timer_ = std::jthread([&self] { self.timers(); });
        }
        self.changed_.notify_all();
    }
    static void armWait(uint64_t id, uint64_t handle, const int64_t* due) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto t = self.lookup(id);
        if (!t || self.closing_) {
            return;
        }
        ++t->version;
        t->arm.request_stop();
        if (!handle) {
            return;
        }
        self.waits_.remove_if([](Watch& w) { return w.finished.load(); });
        auto& watch = self.waits_.emplace_back();
        auto limit = due ? deadline(*due) : Instant::max();
        watch.thread = std::jthread(
            [&self, t, handle, limit, version = t->version, &watch](std::stop_token stop) {
                auto status = self.host_.waitCallback(handle, stop, limit);
                {
                    std::scoped_lock guard(self.lock_);
                    if (t->version == version && status != UINT32_MAX) {
                        self.enqueue(t, status);
                    }
                }
                watch.finished = true;
            });
        t->arm = watch.thread.get_stop_source();
    }
    void cancel(const Ticket& t) {
        std::erase_if(queue_, [&](const auto& job) { return job.ticket == t; });
        t->pending = 0;
    }
    static void drain(uint64_t id, uint32_t cancel) {
        auto& self = current();
        std::unique_lock lock(self.lock_);
        auto t = self.lookup(id);
        if (!t) {
            return;
        }
        if (cancel) {
            self.cancel(t);
        }
        self.changed_.wait(lock, [&] { return self.closing_ || (!t->pending && !t->running); });
    }
    static void close(uint64_t id) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto t = self.lookup(id);
        if (!t) {
            return;
        }
        ++t->version;
        t->arm.request_stop();
        self.objects_.erase(id);
        self.changed_.notify_all();
    }
    template <Type kind>
    static uint64_t create(uint64_t fn, uint64_t context, uint64_t environment) {
        if (!fn || environment) {
            ThreadEnvironment::setError(fn ? 50 : 87);
            return 0;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (self.closing_) {
            return 0;
        }
        auto t = std::make_shared<Task>();
        t->type = kind;
        t->id = self.next_++;
        t->function = fn;
        t->context = context;
        if constexpr (kind == Type::legacy) {
            self.enqueue(t);
        } else {
            self.objects_.emplace(t->id, t);
        }
        return t->id;
    }
    static void submit(uint64_t id) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        self.enqueue(self.lookup(id));
    }
    static uint32_t legacy(uint64_t fn, uint64_t context, uint32_t flags) {
        if (flags & ~0x10u) {
            ThreadEnvironment::setError(50);
            return 0;
        }
        return create<Type::legacy>(fn, context, 0) != 0;
    }
    static uint32_t longTask(Instance* instance) {
        if (!executing || instance != executing) {
            return 0;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (self.closing_ || self.workers_.size() >= 32) {
            return 0;
        }
        if (self.active_ == self.workers_.size()) {
            self.workers_.emplace_back([&self] { self.worker(); });
        }
        return 1;
    }

  public:
    explicit CallbackPool(Host& host) : host_(host) {
        host.bind("QueueUserWorkItem", "iiw>w", legacy);
        host.bind("CreateThreadpoolWork", "iii>i", create<Type::work>);
        host.bind("SubmitThreadpoolWork", "i>v", submit);
        host.bind("CreateThreadpoolTimer", "iii>i", create<Type::timer>);
        host.bind("SetThreadpoolTimer", "iiww>v", armTimer);
        host.bind("CreateThreadpoolWait", "iii>i", create<Type::wait>);
        host.bind("SetThreadpoolWait", "iii>v", armWait);
        for (std::string name : {"Work", "Timer", "Wait"}) {
            host.bind("CloseThreadpool" + name, "i>v", close);
            host.bind("WaitForThreadpool" + name + "Callbacks", "iw>v", drain);
        }
        host.bind("DisassociateCurrentThreadFromCallback", "i>v", release);
        host.bind("CallbackMayRunLong", "i>w", longTask);
        host.bind(
            "FreeLibraryWhenCallbackReturns", "ii>v", +[](Instance* item, uint64_t module) {
                if (executing && item == executing) {
                    item->modules.push_back(module);
                }
            });
    }
    void interrupt() {
        std::scoped_lock lock(lock_);
        closing_ = true;
        changed_.notify_all();
    }
    void finish() {
        interrupt();
        if (timer_.joinable()) {
            timer_.join();
        }
        waits_.clear();
        workers_.clear();
    }
};
void Host::interruptCallbacks() {
    callbacks_->interrupt();
}
void Host::stopCallbacks() {
    callbacks_->finish();
}
std::shared_ptr<CallbackPool> bindCallbacks(Host& host) {
    return std::make_shared<CallbackPool>(host);
}
} // namespace martini::xbox
