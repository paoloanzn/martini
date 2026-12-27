#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <bit>
#include <condition_variable>
#include <list>
#include <pthread.h>
#include <thread>
#include <utility>

namespace martini::xbox {
namespace {
using namespace std::chrono;
using Id = std::thread::id;
constexpr uint32_t invalidHandle = 6, invalidParameter = 87, timedOut = 258, failed = UINT32_MAX;
enum class Kind { automatic, manual, mutex, semaphore, thread };
uint64_t cpuMask() {
    return UINT64_MAX >> (64 - std::clamp(std::thread::hardware_concurrency(), 1u, 64u));
}
struct Object {
    Kind kind;
    int32_t count = 0, limit = 1;
    Id owner{};
    uint32_t threadId = 0, status = 259;
    bool suspended = false;
    int priority = 0;
    uint64_t mask = cpuMask();
    uint8_t ideal = 0;
    bool available() const {
        if (kind == Kind::mutex) {
            return !count || owner == std::this_thread::get_id();
        }
        return count > 0;
    }
    void take() {
        if (kind == Kind::mutex) {
            owner = std::this_thread::get_id();
            ++count;
        } else if (kind != Kind::manual && kind != Kind::thread) {
            --count;
        }
    }
};
using Handle = std::shared_ptr<Object>;
using Set = std::span<const Handle>;
std::optional<uint32_t> acquire(Set wait, bool all) {
    if (all) {
        for (const auto& item : wait) {
            if (!item->available()) {
                return {};
            }
        }
        for (const auto& item : wait) {
            item->take();
        }
        return 0;
    }
    for (size_t i = 0; i < wait.size(); ++i) {
        if (wait[i]->available()) {
            wait[i]->take();
            return static_cast<uint32_t>(i);
        }
    }
    return {};
}
uint32_t error(uint32_t code) {
    ThreadEnvironment::setError(code);
    return 0;
}
// The title reads this switch multiple times while building a frame. Only
// change it at the render graph release, after recording has completed.
struct AsyncPlaces {
    uint64_t byte = 0, recorded = 0, fence = 0, context = 0, lists = 0, built = 0, graph = 0,
             first = 0;
    struct Site {
        uint32_t at;
        const char* name;
        int behind;
        unsigned length;
        std::array<uint8_t, 16> expected;
        constexpr uint64_t resolve(uint64_t base) const {
            uint32_t delta = 0;
            for (unsigned i = 0; i < 4; ++i) {
                delta |= uint32_t(expected[length - 4 + i]) << (i * 8);
            }
            return behind < 0 ? uint64_t(delta) : base + at + length + int32_t(delta) + behind;
        }
        constexpr bool matches(Bytes code) const {
            return code.size() >= length &&
                   std::equal(expected.begin(), expected.begin() + length, code.begin());
        }
    };
    // Signature and displacement rules from baremetal-loader/title_async.rs.
    static constexpr std::array<Site, 8> sites{
        {{0x522ddf7, "the async compute byte", 0, 6, {0x8a, 0x05, 0x5c, 0x5b, 0x71, 0x05}},
         {0x23ceeb0,
          "the end of a recorded frame",
          0,
          7,
          {0x48, 0x8b, 0x0d, 0x41, 0x1e, 0xe4, 0x07}},
         {0x25c4d94,
          "a fence of the second queue",
          0,
          7,
          {0x48, 0x8b, 0x0d, 0xcd, 0xf1, 0x0e, 0x05}},
         {0x43c38c0, "the recording threads", 0x30, 7, {0x4c, 0x8d, 0x2d, 0xa9, 0x9d, 0x87, 0x05}},
         {0x23cf4c6, "the draw lists", 0, 7, {0x48, 0x8b, 0x05, 0x73, 0xc2, 0x86, 0x07}},
         {0x23cf4d0,
          "the wait for the draw lists",
          -1,
          7,
          {0x48, 0x8b, 0x88, 0xc0, 0x04, 0x00, 0x00}},
         {0x3d97315, "the render graph", 0, 7, {0x48, 0x8b, 0x0d, 0x0c, 0xc3, 0x65, 0x05}},
         {0x3d973c1,
          "the render graph's end",
          -1,
          16,
          {0xe8, 0x7a, 0xa6, 0x77, 0xfc, 0x66, 0xb8, 0x01, 0x00, 0x66, 0x89, 0x86, 0xe0, 0x0f, 0x00,
           0x00}}}};
    static constexpr bool checkSites() {
        constexpr std::array<uint32_t, 8> values{0xa943959, 0xa210cf8, 0x76b3f68, 0x9c3d6a0,
                                                 0x9c3b740, 0x4c0,     0x93f3628, 0xfe0};
        for (size_t i = 0; i < sites.size(); ++i) {
            auto& site = sites[i];
            auto wrong = site.expected;
            wrong[site.length - 1] ^= 1;
            if (!site.matches(site.expected) || site.matches(wrong) || site.matches({}) ||
                site.resolve(0) != values[i]) {
                return false;
            }
        }
        return true;
    }
    static AsyncPlaces requested(Host& host) {
        const auto* value = std::getenv("BAREMETAL_TITLE_ASYNC");
        if (!value || std::string_view(value) != "0") {
            return {};
        }
        auto image = host.mapping();
        std::array<uint64_t, 8> found{};
        for (size_t i = 0; i < sites.size(); ++i) {
            const auto& site = sites[i];
            if (site.at > image.size() || !site.matches(image.subspan(site.at))) {
                std::fprintf(stderr,
                             "BAREMETAL_TITLE_ASYNC: mismatch at %s (+%x), keeping title mode\n",
                             site.name, site.at);
                return {};
            }
            found[i] = site.resolve(host.address(0));
        }
        if (image.size() <= 0xa943959) {
            return {};
        }
        return {found[0], found[1], found[2], found[3], found[4], found[5], found[6], found[7]};
    }
};
static_assert(AsyncPlaces::checkSites());
} // namespace
class WaitHandles {
    friend class Host;
    std::mutex lock_;
    std::condition_variable_any changed_;
    uint64_t next_ = 0x20000000;
    std::map<uint64_t, Handle> objects_;
    std::map<uint64_t, Handle> sections_;
    static WaitHandles& current() {
        return *ThreadEnvironment::currentHost().waits;
    }
    Handle lookup(uint64_t id) {
        auto it = objects_.find(id);
        return it == objects_.end() ? Handle{} : it->second;
    }
    static uint64_t create(Object value) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        uint64_t id = self.next_;
        self.next_ += 4;
        self.objects_.emplace(id, std::make_shared<Object>(value));
        return id;
    }
    static uint32_t close(uint64_t id) {
        if (ThreadEnvironment::currentHost().closeFile(id)) {
            return 1;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return self.objects_.erase(id) ? 1 : error(invalidHandle);
    }
    static uint64_t event(uint64_t, int manual, int initial, uint64_t) {
        return create({manual ? Kind::manual : Kind::automatic, initial != 0});
    }
    static uint32_t change(uint64_t id, bool signaled) {
        return current().setEvent(id, signaled) ? 1 : error(invalidHandle);
    }
    // Metal completions run on a system thread with no guest TEB.
    bool setEvent(uint64_t id, bool signaled) {
        std::scoped_lock guard(lock_);
        auto item = lookup(id);
        if (!item || (item->kind != Kind::automatic && item->kind != Kind::manual)) {
            return false;
        }
        item->count = signaled;
        if (signaled) {
            changed_.notify_all();
        }
        return true;
    }
    static uint64_t semaphore(uint64_t, int initial, int maximum, uint64_t) {
        if (initial < 0 || maximum < 1 || initial > maximum) {
            return error(invalidParameter);
        }
        return create({Kind::semaphore, initial, maximum});
    }
    AsyncPlaces async_;
    steady_clock::time_point retry_{};
    Handle recordedFrame(uint64_t id) {
        if (!guest_load(async_.byte, 8) || !guest_load(async_.fence, 64) ||
            !guest_load(async_.context, 64)) {
            return {};
        }
        auto lists = guest_load(async_.lists, 64);
        if (!lists || guest_load(lists + async_.built, 64) != id) {
            return {};
        }
        auto graph = guest_load(async_.graph, 64);
        if (!graph || guest_load(graph + async_.first, 16) || steady_clock::now() < retry_) {
            return {};
        }
        return lookup(guest_load(async_.recorded, 64));
    }
    void finishGraph(std::unique_lock<std::mutex>& lock, uint64_t id) {
        auto frame = recordedFrame(id);
        if (!frame) {
            return;
        }
        // Observe the count under lock; the title must still consume it on
        // the next frame, equivalent to BareMetalVI's wait and give_back.
        bool idle = changed_.wait_for(lock, milliseconds(250),
                                      [&] { return interrupted_ || frame->available(); });
        if (idle && !interrupted_) {
            guest_store(async_.byte, 8, 0);
            retry_ = {};
        } else {
            retry_ = steady_clock::now() + seconds(1);
        }
        if (ThreadEnvironment::currentHost().diagnostic()) {
            std::fprintf(stderr, "title async compute: idle=%d\n", int(idle));
        }
    }
    static uint32_t post(uint64_t id, int n, int* previous) {
        auto& self = current();
        std::unique_lock guard(self.lock_);
        auto item = self.lookup(id);
        if (!item || item->kind != Kind::semaphore) {
            return error(invalidHandle);
        }
        if (n < 1) {
            return error(invalidParameter);
        }
        if (n > item->limit - item->count) {
            return error(298);
        }
        if (previous) {
            *previous = item->count;
        }
        item->count += n;
        self.changed_.notify_all();
        if (self.async_.byte) {
            self.finishGraph(guard, id);
        }
        return 1;
    }
    static uint64_t mutex(uint64_t, int initial, uint64_t) {
        Object obj{Kind::mutex};
        if (initial) {
            obj.take();
        }
        return create(obj);
    }
    uint32_t unlock(const Handle& item) {
        if (!item || item->kind != Kind::mutex) {
            return error(invalidHandle);
        }
        if (item->owner != std::this_thread::get_id()) {
            return error(288);
        }
        if (--item->count == 0) {
            item->owner = {};
            changed_.notify_all();
        }
        return 1;
    }
    static uint32_t release(uint64_t id) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return self.unlock(self.lookup(id));
    }
    static uint32_t multiple(uint32_t count, const uint64_t* ids, int all, uint32_t ms) {
        if (!ids || count == 0 || count > 64) {
            error(invalidParameter);
            return failed;
        }
        auto& self = current();
        std::unique_lock guard(self.lock_);
        std::array<Handle, 64> items;
        for (unsigned i = 0; i < count; ++i) {
            items[i] = self.lookup(ids[i]);
            if (!items[i]) {
                error(invalidHandle);
                return failed;
            }
            if (all && std::find(ids, ids + i, ids[i]) != ids + i) {
                error(invalidParameter);
                return failed;
            }
        }
        return self.wait(guard, {items.data(), count}, all, ms);
    }
    uint32_t wait(std::unique_lock<std::mutex>& guard, Set items, bool all, uint32_t ms) {
        // Testing and consuming a wait-all set must be indivisible. Hold the same
        // lock for signaling, and retain every object until a waiter has left.
        std::optional<uint32_t> index;
        auto ready = [&] {
            index = interrupted_ ? std::optional{failed} : acquire(items, all);
            return index.has_value();
        };
        if (ms == UINT32_MAX) {
            changed_.wait(guard, ready);
        } else if (!changed_.wait_for(guard, milliseconds(ms), ready)) {
            return timedOut;
        }
        return *index;
    }
    static uint32_t single(uint64_t id, uint32_t ms) {
        return multiple(1, &id, 0, ms);
    }
    static void enter(uint64_t address) {
        auto& self = current();
        std::unique_lock guard(self.lock_);
        auto& slot = self.sections_[address];
        if (!slot) {
            slot = std::make_shared<Object>(Object{Kind::mutex});
        }
        Handle item = slot;
        self.wait(guard, {&item, 1}, true, UINT32_MAX);
    }
    static void leave(uint64_t address) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        if (auto it = self.sections_.find(address); it != self.sections_.end()) {
            self.unlock(it->second);
        }
    }
    static void erase(uint64_t address) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        self.sections_.erase(address);
    }

    static uint32_t tryEnter(uint64_t address) {
        auto& self = current();
        std::unique_lock guard(self.lock_);
        auto& item = self.sections_[address];
        if (!item) {
            item = std::make_shared<Object>(Object{Kind::mutex});
        }
        return self.wait(guard, {&item, 1}, true, 0) == 0;
    }
    // Host kernel locks cannot be abandoned by a guest worker when ExitProcess
    // interrupts it. Model ownership inside the same wait set as events instead.
    struct Slim {
        std::mutex lock;
        std::condition_variable changed;
        unsigned shared = 0, writers = 0;
        bool exclusive = false, closed = false;
        bool acquire(bool reader, bool attempt) {
            std::unique_lock guard(lock);
            auto available = [&] {
                return closed || (!exclusive && (reader ? !writers : !shared));
            };
            if (attempt && !available()) {
                return false;
            }
            if (!reader) {
                ++writers;
            }
            changed.wait(guard, available);
            if (!reader) {
                --writers;
            }
            if (closed) {
                return false;
            }
            if (reader) {
                ++shared;
            } else {
                exclusive = true;
            }
            return true;
        }
        void release(bool reader) {
            std::scoped_lock guard(lock);
            if (reader) {
                if (shared) {
                    --shared;
                }
            } else {
                exclusive = false;
            }
            changed.notify_all();
        }
        void interrupt() {
            std::scoped_lock guard(lock);
            closed = true;
            changed.notify_all();
        }
    };
    struct Condition {
        struct Waiter {
            std::condition_variable cv;
            bool notified = false;
            uint64_t address = 0;
        };
        std::mutex mutex;
        std::list<Waiter> waiting;
        bool closed = false;
        void wake(bool all, bool stop = false, uint64_t target = 0) {
            std::scoped_lock guard(mutex);
            closed |= stop;
            for (auto& waiter : waiting) {
                if (waiter.notified || (!stop && waiter.address != target)) {
                    continue;
                }
                waiter.notified = true;
                waiter.cv.notify_one();
                if (!all) {
                    break;
                }
            }
        }
    };
    std::map<uint64_t, Slim> slim_;
    std::map<uint64_t, Condition> conditions_;
    static Slim& slim(uint64_t address) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto& value = self.slim_[address];
        if (self.interrupted_) {
            value.interrupt();
        }
        return value;
    }
    static Condition& condition(uint64_t address) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto& value = self.conditions_[address];
        if (self.interrupted_) {
            value.wake(true, true);
        }
        return value;
    }
    struct GuestLock {
        uint64_t address;
        enum Mode { critical, exclusive, shared } mode;
        void lock() const {
            if (mode == critical) {
                enter(address);
            } else {
                slim(address).acquire(mode == shared, false);
            }
        }
        void unlock() const {
            if (mode == critical) {
                leave(address);
            } else {
                slim(address).release(mode == shared);
            }
        }
    };
    std::array<Condition, 64> addresses_;
    static Condition& addressQueue(uint64_t a) {
        return current().addresses_[(a ^ (a >> 6)) & 63];
    }
    static uint32_t awaitAddress(uint64_t address, uint64_t compare, uint64_t bytes, uint32_t ms) {
        if (!address || !compare || bytes > 8 || !std::has_single_bit(bytes)) {
            return error(invalidParameter);
        }
        auto& cv = addressQueue(address);
        std::unique_lock lock(cv.mutex);
        if (cv.closed) {
            return error(995);
        }
        if (guest_load(address, unsigned(bytes * 8)) != guest_load(compare, unsigned(bytes * 8))) {
            return 1;
        }
        if (!ms) {
            return error(1460);
        }
        auto waiter = cv.waiting.emplace(cv.waiting.end());
        waiter->address = address;
        auto ready = [&] { return waiter->notified; };
        if (ms == UINT32_MAX) {
            waiter->cv.wait(lock, ready);
        } else {
            waiter->cv.wait_for(lock, milliseconds(ms), ready);
        }
        bool woke = waiter->notified;
        cv.waiting.erase(waiter);
        if (cv.closed) {
            return error(995);
        }
        return woke ? 1 : error(1460);
    }
    static uint32_t sleepCondition(uint64_t address, GuestLock lock, uint32_t ms) {
        auto& cv = condition(address);
        std::unique_lock guard(cv.mutex);
        if (cv.closed) {
            return error(995);
        }
        auto item = cv.waiting.emplace(cv.waiting.end());
        // Register while the guest lock is held, but never nest its internal
        // registry mutex under the condition mutex (exit takes the reverse order).
        guard.unlock();
        lock.unlock();
        guard.lock();
        auto wake = [&] { return item->notified; };
        if (ms == UINT32_MAX) {
            item->cv.wait(guard, wake);
        } else {
            item->cv.wait_for(guard, milliseconds(ms), wake);
        }
        bool notified = item->notified, closed = cv.closed;
        cv.waiting.erase(item);
        guard.unlock();
        if (closed) {
            return error(995);
        }
        lock.lock();
        return notified ? 1 : error(1460);
    }
    static uint32_t sleepSlim(uint64_t address, uint64_t lock, uint32_t ms, uint32_t flags) {
        if (flags > 1) {
            return error(invalidParameter);
        }
        return sleepCondition(address, {lock, flags ? GuestLock::shared : GuestLock::exclusive},
                              ms);
    }
    static void bindLocks(Host& host) {
        host.bind("WaitOnAddress", "iiiw>w", awaitAddress);
        host.bind(
            "WakeByAddressSingle", "i>v",
            +[](uint64_t a) { addressQueue(a).wake(false, false, a); });
        host.bind(
            "WakeByAddressAll", "i>v", +[](uint64_t a) { addressQueue(a).wake(true, false, a); });
        host.bind(
            "AcquireSRWLockExclusive", "i>v", +[](uint64_t id) { slim(id).acquire(false, false); });
        host.bind("ReleaseSRWLockExclusive", "i>v", +[](uint64_t id) { slim(id).release(false); });
        host.bind(
            "TryAcquireSRWLockExclusive", "i>b",
            +[](uint64_t id) { return uint8_t(slim(id).acquire(false, true)); });
        host.bind(
            "AcquireSRWLockShared", "i>v", +[](uint64_t id) { slim(id).acquire(true, false); });
        host.bind("ReleaseSRWLockShared", "i>v", +[](uint64_t id) { slim(id).release(true); });
        host.bind(
            "TryAcquireSRWLockShared", "i>b",
            +[](uint64_t id) { return uint8_t(slim(id).acquire(true, true)); });
        host.bind(
            "InitializeSRWLock", "i>v", +[](uint64_t* id) {
                *id = 0;
                slim(reinterpret_cast<uint64_t>(id));
            });
        host.bind(
            "InitializeConditionVariable", "i>v", +[](uint64_t* id) {
                *id = 0;
                condition(reinterpret_cast<uint64_t>(id));
            });
        host.bind("WakeConditionVariable", "i>v", +[](uint64_t id) { condition(id).wake(false); });
        host.bind(
            "WakeAllConditionVariable", "i>v", +[](uint64_t id) { condition(id).wake(true); });
        host.bind("SleepConditionVariableSRW", "iiww>w", sleepSlim);
        host.bind(
            "SleepConditionVariableCS", "iiw>w", +[](uint64_t id, uint64_t lock, uint32_t ms) {
                return sleepCondition(id, {lock, GuestLock::critical}, ms);
            });
        host.bind(
            "InitializeCriticalSectionEx", "iww>w", +[](uint64_t id, uint32_t, uint32_t flags) {
                if (flags & ~0x01000000u) {
                    return error(invalidParameter);
                }
                erase(id);
                return 1u;
            });
        host.bind("TryEnterCriticalSection", "i>w", tryEnter);
    }

    struct Worker {
        Handle state;
        TranslatedWorker thread;
        Worker(Handle item, std::function<void()> run)
            : state(std::move(item)), thread(std::move(run)) {}
    };
    struct Launch {
        Host& host;
        uint64_t entry, arg;
        size_t stack;
    };
    std::list<Worker> workers_;
    bool closing_ = false, interrupted_ = false;
    void interrupt() {
        std::scoped_lock guard(lock_);
        if (interrupted_) {
            return;
        }
        interrupted_ = true;
        for (auto& [_, item] : slim_) {
            item.interrupt();
        }
        for (auto& q : addresses_) {
            q.wake(true, true);
        }
        for (auto& [_, cv] : conditions_) {
            cv.wake(true, true);
        }
        changed_.notify_all();
    }
    static void sleepGuest(uint32_t ms) {
        if (!ms) {
            std::this_thread::yield();
            return;
        }
        auto& self = current();
        std::unique_lock lock(self.lock_);
        self.changed_.wait_for(lock, milliseconds(ms), [&] { return self.interrupted_; });
    }
    static uint32_t run(const Launch& launch) {
        auto& host = launch.host;
        if (!host.threadLibraries(true)) {
            return 0xc0000142;
        }
        auto result = host.invokeAddress(launch.entry, std::array{launch.arg}, 0, launch.stack);
        host.threadLibraries(false);
        host.finishThread();
        return result ? uint32_t(result->r[0]) : 0xc0000005;
    }
    void worker(Handle item, Launch launch) {
        uint64_t id = 0;
        pthread_threadid_np(nullptr, &id);
        std::unique_lock guard(lock_);
        item->threadId = id;
        changed_.notify_all();
        changed_.wait(guard, [&] { return interrupted_ || !item->suspended; });
        if (!interrupted_) {
            guard.unlock();
            uint32_t code = 0xc0000017;
            try {
                code = run(launch);
            } catch (...) {
                launch.host.requestExit(code);
            }
            guard.lock();
            item->status = code;
        }
        item->count = 1;
        changed_.notify_all();
    }
    uint64_t spawn(Launch launch, bool suspended, uint32_t* id) {
        std::unique_lock guard(lock_);
        if (interrupted_) {
            return error(1115);
        }
        workers_.remove_if([](auto& worker) { return worker.state->count > 0; });
        auto item = std::make_shared<Object>(Object{Kind::thread});
        item->suspended = suspended;
        uint64_t handle = next_;
        next_ += 4;
        objects_.emplace(handle, item);
        try {
            workers_.emplace_back(item, [this, item, launch] { worker(item, launch); });
        } catch (...) {
            objects_.erase(handle);
            return error(8);
        }
        changed_.wait(guard, [&] { return item->threadId != 0; });
        if (id) {
            *id = item->threadId;
        }
        return handle;
    }
    static uint64_t createThread(uint64_t, size_t stack, uint64_t entry, uint64_t arg,
                                 uint32_t flags, uint32_t* id) {
        if (!entry || (flags & ~0x10004u)) {
            return error(invalidParameter);
        }
        return current().spawn(
            {ThreadEnvironment::currentHost(), entry, arg, stack ? stack : 1 << 20}, flags & 4, id);
    }
    static uint32_t resume(uint64_t id) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.lookup(id);
        if (!item || item->kind != Kind::thread) {
            error(invalidHandle);
            return failed;
        }
        uint32_t previous = std::exchange(item->suspended, false);
        self.changed_.notify_all();
        return previous;
    }
    static uint32_t queryExit(uint64_t id, uint32_t* status) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.lookup(id);
        if (!item || item->kind != Kind::thread) {
            return error(invalidHandle);
        }
        if (!status) {
            return error(invalidParameter);
        }
        *status = item->status;
        return 1;
    }
    // Group masks and priorities are guest scheduling hints, not authority to
    // change the priority or affinity of unrelated macOS threads.
    std::map<uint32_t, Handle> borrowed_;
    bool boostDisabled_ = false;
    static uint32_t currentId() {
        return uint32_t(guest_load(Binding::caller().gs + 0x48, 64));
    }
    Handle byThreadId(uint32_t tid) {
        for (const auto& worker : workers_) {
            if (worker.state->threadId == tid) {
                return worker.state;
            }
        }
        if (tid == currentId() && !borrowed_.contains(tid)) {
            auto item = std::make_shared<Object>(Object{Kind::thread});
            item->threadId = tid;
            borrowed_.emplace(tid, item);
        }
        auto it = borrowed_.find(tid);
        return it == borrowed_.end() ? Handle{} : it->second;
    }
    Handle thread(uint64_t id) {
        auto item = id == UINT64_MAX - 1 ? byThreadId(currentId()) : lookup(id);
        if (!item || item->kind != Kind::thread) {
            error(invalidHandle);
            return {};
        }
        return item;
    }
    static uint64_t openThread(unsigned, int, uint32_t tid) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.byThreadId(tid);
        if (!item) {
            return error(invalidParameter);
        }
        auto key = self.next_;
        self.next_ += 4;
        self.objects_.emplace(key, item);
        return key;
    }
    static int priority(uint64_t id) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.thread(id);
        return item ? item->priority : INT32_MAX;
    }
    static int setPriority(uint64_t id, int value) {
        if ((value < -2 || value > 2) && value != -15 && value != 15) {
            return error(invalidParameter);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.thread(id);
        if (!item) {
            return 0;
        }
        item->priority = value;
        return 1;
    }
    struct Group {
        uint64_t mask, group;
    };
    static uint32_t affinity(uint64_t id, const Group* in, Group* out) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.thread(id);
        if (!item) {
            return 0;
        }
        auto mask = in ? in->mask : item->mask;
        if (!mask || (mask & ~cpuMask()) || (in && uint16_t(in->group))) {
            return error(invalidParameter);
        }
        if (out) {
            *out = {item->mask, 0};
        }
        item->mask = mask;
        return 1;
    }
    struct Processor {
        uint16_t group;
        uint8_t number, reserved;
    };
    static uint32_t setIdeal(uint64_t id, const Processor* in, Processor* out) {
        if (!in || in->group || in->reserved || in->number >= 64 ||
            !(cpuMask() & (1ull << in->number))) {
            return error(invalidParameter);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto item = self.thread(id);
        if (!item) {
            return 0;
        }
        auto old = std::exchange(item->ideal, in->number);
        if (out) {
            *out = {0, old, 0};
        }
        return 1;
    }
    static int setBoost(uint64_t id, int disabled) {
        if (id != UINT64_MAX) {
            return error(invalidHandle);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        self.boostDisabled_ = disabled;
        return 1;
    }
    static void bindScheduling(Host& host) {
        host.bind("SetThreadIdealProcessorEx", "iii>w", setIdeal);
        host.bind("OpenThread", "www>i", openThread);
        host.bind("GetThreadPriority", "i>w", priority);
        host.bind("SetThreadPriority", "iw>w", setPriority);
        host.bind("SetProcessPriorityBoost", "iw>w", setBoost);
        host.bind(
            "SetThreadGroupAffinity", "iii>w", +[](uint64_t id, const Group* in, Group* old) {
                return in ? affinity(id, in, old) : error(invalidParameter);
            });
        host.bind(
            "GetThreadGroupAffinity", "ii>w", +[](uint64_t id, Group* out) {
                return out ? affinity(id, nullptr, out) : error(invalidParameter);
            });
        host.bind(
            "SetThreadAffinityMask", "ii>i", +[](uint64_t id, uint64_t mask) {
                Group in{mask, 0}, out{};
                affinity(id, &in, &out);
                return out.mask;
            });
    }
    static void bindThreads(Host& host) {
        host.bind("CreateThread", "iiiiwi>i", createThread);
        host.bind("ResumeThread", "i>w", resume);
        host.bind("GetExitCodeThread", "ii>w", queryExit);
        host.bind("CreateMutexW", "iwi>i", mutex);
        host.bind(
            "CreateEventExW", "iiww>i",
            +[](uint64_t attrs, uint64_t name, unsigned flags, unsigned) {
                return event(attrs, flags & 1, flags & 2, name);
            });
        host.bind(
            "WaitForMultipleObjectsEx", "wiwww>w",
            +[](unsigned count, const uint64_t* ids, int all, unsigned ms, int) {
                return multiple(count, ids, all, ms);
            });
    }

  public:
    void shutdown() {
        std::list<Worker> workers;
        {
            std::scoped_lock guard(lock_);
            if (closing_) {
                return;
            }
            closing_ = true;
            workers.swap(workers_);
            changed_.notify_all();
        }
    }
    explicit WaitHandles(Host& host) : async_(AsyncPlaces::requested(host)) {
        host.bind("Sleep", "w>v", sleepGuest);
        bindScheduling(host);
        bindThreads(host);
        host.bind("CreateEventA", "iwwi>i", event);
        host.bind("CreateEventW", "iwwi>i", event);
        host.bind("SetEvent", "i>w", +[](uint64_t id) { return change(id, true); });
        host.bind("ResetEvent", "i>w", +[](uint64_t id) { return change(id, false); });
        host.bind("CreateSemaphoreW", "iwwi>i", semaphore);
        host.bind(
            "CreateSemaphoreExW", "iwwiww>i",
            +[](uint64_t a, int n, int m, uint64_t name, int, int) {
                return semaphore(a, n, m, name);
            });
        host.bind("ReleaseSemaphore", "iwi>w", post);
        host.bind("CreateMutexA", "iwi>i", mutex);
        host.bind("ReleaseMutex", "i>w", release);
        host.bind("WaitForSingleObject", "iw>w", single);
        host.bind(
            "WaitForSingleObjectEx", "iww>w",
            +[](uint64_t id, uint32_t ms, int) { return single(id, ms); });
        host.bind("WaitForMultipleObjects", "wiww>w", multiple);
        host.bind("CloseHandle", "i>w", close);
        bindLocks(host);
        host.bind("InitializeCriticalSection", "i>v", erase);
        host.bind(
            "InitializeCriticalSectionAndSpinCount", "iw>w", +[](uint64_t address, int) {
                erase(address);
                return 1;
            });
        host.bind("DeleteCriticalSection", "i>v", erase);
        host.bind("EnterCriticalSection", "i>v", enter);
        host.bind("LeaveCriticalSection", "i>v", leave);
    }
};
uint32_t Host::waitCallback(uint64_t handle, std::stop_token stop,
                            std::chrono::steady_clock::time_point deadline) {
    auto& set = *waits;
    std::unique_lock guard(set.lock_);
    auto item = set.lookup(handle);
    if (!item || item->kind == Kind::mutex) {
        return failed;
    }
    auto ready = [&] { return set.interrupted_ || item->available(); };
    auto signaled = set.changed_.wait_until(guard, stop, deadline, ready);
    if (set.interrupted_ || stop.stop_requested()) {
        return failed;
    }
    if (!signaled) {
        return timedOut;
    }
    item->take();
    return 0;
}
uint64_t Host::createAutoEvent() {
    return WaitHandles::event(0, 0, 0, 0);
}
void Host::closeEvent(uint64_t id) {
    WaitHandles::close(id);
}
bool Host::signalFileEvent(uint64_t id) {
    return waits->setEvent(id, true);
}
void Host::requestExit(uint32_t code) {
    uint64_t initial = UINT64_MAX;
    if (exit_.compare_exchange_strong(initial, code)) {
        waits->interrupt();
        interruptGraphics();
        interruptCallbacks();
        runtime().interruptQueues();
    }
}
void Host::stopThreads() {
    waits->interrupt();
    interruptGraphics();
    runtime().stopQueues();
    stopCallbacks();
    stopInput();
    stopStorage();
    waits->shutdown();
    stopAudio();
    finishGraphics();
}
std::shared_ptr<WaitHandles> bindWaits(Host& host) {
    return std::make_shared<WaitHandles>(host);
}
} // namespace martini::xbox
