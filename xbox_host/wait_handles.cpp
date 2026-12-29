#include "telemetry/frame_events.hpp"
#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <bit>
#include <condition_variable>
#include <format>
#include <list>
#include <mach/mach.h>
#include <mach/mach_vm.h>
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
// Like host_posix.rs's handle ledger, keep the history on the object, so a
// long wait can distinguish an absent signal from one another waiter took.
struct EventHistory {
    uint64_t sets = 0, coalesced = 0, clears = 0, takes = 0;
    uint64_t lastSet = 0, lastTake = 0;
    void change(bool signaled, bool before) {
        if (signaled) {
            ++sets;
            coalesced += before;
            pthread_threadid_np(nullptr, &lastSet);
        } else {
            clears += before;
        }
    }
    void consume() {
        ++takes;
        pthread_threadid_np(nullptr, &lastTake);
    }
};
struct Object {
    std::unique_ptr<EventHistory> history;
    std::condition_variable_any wake;
    Object(Kind kind, int32_t count = 0, int32_t limit = 1)
        : kind(kind), count(count), limit(limit) {}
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
            if (history) {
                history->consume();
            }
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
    // Signallers and multi-waiters already share lock_, so a condition variable
    // under that lock provides the epoch/check-and-sleep ordering of sync.rs.
    unsigned multiWaiters_ = 0;
    struct Registration {
        unsigned& count;
        bool multiple;
        Registration(unsigned& n, bool multi) : count(n), multiple(multi) {
            count += multiple;
        }
        ~Registration() {
            count -= multiple;
        }
    };
    uint64_t next_ = 0x20000000;
    std::map<uint64_t, Handle> objects_;
    static WaitHandles& current() {
        return *ThreadEnvironment::currentHost().waits;
    }
    Handle lookup(uint64_t id) {
        auto it = objects_.find(id);
        return it == objects_.end() ? Handle{} : it->second;
    }
    static uint64_t create(Handle value) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        uint64_t id = self.next_;
        self.next_ += 4;
        self.objects_.emplace(id, std::move(value));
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
        auto item = std::make_shared<Object>(manual ? Kind::manual : Kind::automatic, initial != 0);
        if (!manual && current().traceWaits_ && ThreadEnvironment::currentHost().diagnostic()) {
            item->history = std::make_unique<EventHistory>();
        }
        return create(std::move(item));
    }
    static uint32_t change(uint64_t id, bool signaled) {
        return current().setEvent(id, signaled) ? 1 : error(invalidHandle);
    }
    // macos/sync.rs: a single wait sleeps on its own object. Multi-waits
    // must recheck the full set on any signal (host_posix/sync.rs: signalled).
    void signal(const Handle& item, bool all = false) {
        if (all) {
            item->wake.notify_all();
        } else {
            item->wake.notify_one();
        }
        if (multiWaiters_) {
            changed_.notify_all();
        }
    }
    // Metal completions run on a system thread with no guest TEB.
    bool setEvent(uint64_t id, bool signaled) {
        std::scoped_lock guard(lock_);
        auto item = lookup(id);
        if (!item || (item->kind != Kind::automatic && item->kind != Kind::manual)) {
            return false;
        }
        if (item->history) {
            item->history->change(signaled, item->count != 0);
        }
        item->count = signaled;
        if (signaled) {
            signal(item, item->kind == Kind::manual);
        }
        return true;
    }
    static uint64_t semaphore(uint64_t, int initial, int maximum, uint64_t) {
        if (initial < 0 || maximum < 1 || initial > maximum) {
            return error(invalidParameter);
        }
        return create(std::make_shared<Object>(Kind::semaphore, initial, maximum));
    }
    AsyncPlaces async_;
    steady_clock::time_point retry_{};
    // Keep diagnostics off the normal semaphore path. Report the first
    // occurrence of each unmet prerequisite, without logging title pointers.
    unsigned seenGraph_ = 0;
    bool inspectGraph_ = std::getenv("MARTINI_INSPECT_PLANES") != nullptr;
    Handle graphState(unsigned step, const char* name, Handle frame = {}) {
        if (inspectGraph_ && !(seenGraph_ & (1u << step)) &&
            ThreadEnvironment::currentHost().diagnostic()) {
            seenGraph_ |= 1u << step;
            std::fprintf(stderr, "title async stage=%s\n", name);
        }
        return frame;
    }
    Handle recordedFrame(uint64_t id) {
        // The title publishes these fields without taking the handles lock.
        if (!guest_acquire(async_.byte, 8)) {
            return graphState(0, "single-queue");
        }
        if (!guest_acquire(async_.fence, 64)) {
            return graphState(1, "await-fence");
        }
        if (!guest_acquire(async_.context, 64)) {
            return graphState(2, "await-context");
        }
        auto lists = guest_acquire(async_.lists, 64);
        if (!lists) {
            return graphState(3, "await-lists");
        }
        if (guest_acquire(lists + async_.built, 64) != id) {
            return graphState(4, "other-semaphore");
        }
        auto graph = guest_acquire(async_.graph, 64);
        if (!graph) {
            return graphState(5, "await-graph");
        }
        if (guest_acquire(graph + async_.first, 16)) {
            return graphState(6, "building");
        }
        if (steady_clock::now() < retry_) {
            return {};
        }
        auto frame = lookup(guest_acquire(async_.recorded, 64));
        if (!frame) {
            return graphState(7, "no-recorded-handle");
        }
        return graphState(8, "frame-end", frame);
    }
    void giveBack(const Handle& item) {
        if (item->kind == Kind::mutex) {
            unlock(item);
        } else if (item->kind == Kind::automatic || item->kind == Kind::semaphore) {
            ++item->count;
            signal(item);
        }
    }
    void finishGraph(std::unique_lock<std::mutex>& lock, uint64_t id) {
        auto frame = recordedFrame(id);
        if (!frame) {
            return;
        }
        // Wait on the recording thread's semaphore, then return its permit
        // for the title's own wait. Loading can require the main thread first.
        bool idle = wait(lock, {&frame, 1}, false, 250) == 0;
        if (idle) {
            guest_release(async_.byte, 8, 0);
            retry_ = {};
            giveBack(frame);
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
        self.signal(item, n > 1);
        if (self.async_.byte) {
            self.finishGraph(guard, id);
        }
        return 1;
    }
    static uint64_t mutex(uint64_t, int initial, uint64_t) {
        auto obj = std::make_shared<Object>(Kind::mutex);
        if (initial) {
            obj->take();
        }
        return create(std::move(obj));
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
            signal(item);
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
    const bool traceWaits_ = [] {
        auto value = std::getenv("MARTINI_TRACE_WAITS");
        return value && std::string_view(value) == "1";
    }();
    // Report only long waits when tracing. Identify synthetic handles and guest
    // call sites, never the contents of the guest stack or host addresses.
    static bool snapshot(uint64_t at, auto& value) {
        mach_vm_size_t size = 0;
        return mach_vm_read_overwrite(mach_task_self(), at, sizeof(value),
                                      reinterpret_cast<mach_vm_address_t>(&value),
                                      &size) == KERN_SUCCESS &&
               size == sizeof(value);
    }
    static uint32_t waitSite(unsigned stackOffset = 0) {
        uint64_t address = 0;
        if (!snapshot(Binding::caller().r[4] + stackOffset, address)) {
            return 0;
        }
        auto& host = ThreadEnvironment::currentHost();
        auto offset = address - host.address(0);
        return offset < host.mapping().size() ? uint32_t(offset) : 0;
    }
    // stream_stop.rs: eight priority rings. The producer reserves the tail
    // before it publishes a job, so a nonempty ring need not have a ready head.
    struct RingCursor {
        uint32_t tail, head;
    };
    static std::string pendingJob(Host& host, uint64_t ring, uint32_t head) {
        auto slot = head & 0x7ffu;
        auto cell = ring + 8 + 4 * slot;
        uint32_t sequence = 0;
        if (!snapshot(cell, sequence)) {
            return ":fn=unreadable";
        }
        if (sequence != head + 1u) {
            return std::format(":seq={}:fn=unpublished", sequence);
        }
        uint64_t job = 0, fn = 0;
        if (!snapshot(ring + 0x2008 + 8 * slot, job) || !job || !snapshot(job, fn)) {
            return ":fn=unreadable";
        }
        // A consumer may already have taken the job while we read its function.
        uint32_t current = 0;
        if (!snapshot(cell, sequence) || sequence != head + 1u || !snapshot(ring + 4, current) ||
            current != head) {
            return ":fn=changed";
        }
        auto rva = fn - host.address(0);
        return rva < host.mapping().size() ? std::format(":fn=+{:x}", rva) : ":fn=outside-image";
    }
    static std::string jobRings() {
        auto& host = ThreadEnvironment::currentHost();
        constexpr uint32_t queues = 0x71bfd08, stride = 0x6008;
        uint64_t base = 0;
        if (host.mapping().size() < queues + sizeof(base) ||
            !snapshot(host.address(queues), base) || !base || base > UINT64_MAX - 8 * stride) {
            return ":rings=unreadable";
        }
        std::string details;
        for (unsigned i = 0; i < 8; ++i) {
            auto ring = base + i * stride;
            RingCursor cursor{};
            if (!snapshot(ring, cursor)) {
                details += std::format(" q{}:unreadable", i);
                continue;
            }
            details += std::format(" q{}:head={}:tail={}", i, cursor.head, cursor.tail);
            if (cursor.tail != cursor.head) {
                details += pendingJob(host, ring, cursor.head);
            }
        }
        return details;
    }
    // Only decode the two wait layouts seen in the title. Validate the handle
    // before reporting counters; never emit the object, queue or stack addresses.
    static std::string waitContext(uint32_t site, uint64_t id) {
        const auto& cpu = Binding::caller();
        uint64_t handle = 0;
        if (site == 0x509898d || site == 0x509b6fb || site == 0x1a3ac76) {
            // LOCK XADD 0x80000000 marks a join. The last job signals the
            // event when its decrement observes 0x80000001.
            uint32_t jobs = 0;
            if (snapshot(cpu.r[6] + 0x50, handle) && handle == id &&
                snapshot(cpu.r[6] + 0x48, jobs)) {
                return std::format(":jobs={}:joining={}", jobs & 0x7fffffffu, jobs >> 31);
            }
        }
        return site == 0x221957f ? workerContext(cpu.r[13], id) : std::string{};
    }
    static std::string workerContext(uint64_t worker, uint64_t id) {
        // The helper reserves 0x28 bytes before calling WaitForSingleObject.
        auto parent = waitSite(0x30);
        auto details = std::format(":parent=+{:x}", parent);
        uint64_t handle = 0;
        if (parent != 0x25933da || !snapshot(worker, handle) || handle != id) {
            return details;
        }
        unsigned pending = 0;
        for (unsigned offset : {0x278u, 0x2f0u, 0x398u}) {
            uint64_t head = 0;
            if (!snapshot(worker + offset, head)) {
                return details;
            }
            pending += head != 0;
        }
        return details + std::format(":nonempty_queues={}", pending);
    }
    std::string blockedObjects(Set items, unsigned& eventId) const {
        constexpr const char* names[] = {"auto", "manual", "mutex", "semaphore", "thread"};
        std::string details;
        for (auto& obj : items) {
            auto it = std::ranges::find_if(objects_,
                                           [&](const auto& entry) { return entry.second == obj; });
            auto id = it == objects_.end() ? 0u : unsigned(it->first);
            details += std::format(" {}:{:x}:count={}:tid={}", names[unsigned(obj->kind)], id,
                                   obj->count, obj->threadId);
            if (auto* h = obj->history.get()) {
                details += std::format(
                    ":sets={}:coalesced={}:clears={}:takes={}:setter={}:taker={}", h->sets,
                    h->coalesced, h->clears, h->takes, h->lastSet, h->lastTake);
                if (items.size() == 1) {
                    eventId = id;
                }
            }
        }
        return details;
    }
    // A blocked join can have ready items left behind after the workers
    // sleep. Ask the title's own picker to choose eligible jobs. Never
    // synthesize a completion or change a dependency or reservation.
    struct ReadyJobs {
        uint32_t capacity = 256, count = 0;
        std::array<uint64_t, 256> jobs{};
    };
    static void publishReady(Host& host, const ReadyJobs& batch) {
        std::array<uint64_t, 256> jobs{};
        std::array<bool, 256> queued{};
        for (unsigned i = 0; i < batch.count; ++i) {
            if (queued[i]) {
                continue;
            }
            auto group = guest_load(batch.jobs[i] + 11, 8);
            unsigned count = 0;
            for (unsigned j = i; j < batch.count; ++j) {
                if (guest_load(batch.jobs[j] + 11, 8) == group) {
                    jobs[count++] = batch.jobs[j];
                    queued[j] = true;
                }
            }
            host.invoke(0x4da40e0,
                        std::array<uint64_t, 2>{reinterpret_cast<uint64_t>(jobs.data()), count});
        }
    }
    static void resumeReady(unsigned id) {
        static const bool enabled = std::getenv("MARTINI_RESUME_READY") != nullptr;
        uint64_t owner = Binding::caller().r[6], event = 0, scheduler = 0;
        uint32_t join = 0, lock = 0;
        if (!enabled || !id || !snapshot(owner + 0x50, event) || event != id ||
            !snapshot(owner + 0x48, join) || join != 0x80000001 ||
            !snapshot(owner + 0xb8, scheduler) || !scheduler || (scheduler & 7) ||
            !snapshot(scheduler + 0x308, lock) || lock) {
            return;
        }
        auto* mutex = reinterpret_cast<uint32_t*>(scheduler + 0x308);
        if (!__atomic_compare_exchange_n(mutex, &lock, 1, false, __ATOMIC_SEQ_CST,
                                         __ATOMIC_SEQ_CST)) {
            return;
        }
        auto& host = ThreadEnvironment::currentHost();
        ReadyJobs batch;
        pickReady(host, scheduler, batch);
        __atomic_exchange_n(mutex, 0, __ATOMIC_SEQ_CST);
        if (batch.count && batch.count <= batch.capacity) {
            publishReady(host, batch);
        }
    }
    // The title maintains seven bit-sliced reservation counters. Only the
    // cached OR is derived; never discard a nonzero reservation or alter its
    // count. The secondary mask is refreshed by the title when dirty.
    static uint64_t refreshReservations(uint64_t scheduler, unsigned offset, uint64_t bits) {
        uint64_t occupied = 0;
        unsigned count = 0;
        auto first = std::bit_floor(bits);
        for (unsigned plane = 0; plane < 7; ++plane) {
            auto word = guest_load(scheduler + 0x310 + plane * 0x220 + offset, 64);
            occupied |= word;
            count |= unsigned((word & first) != 0) << plane;
        }
        auto cached = guest_load(scheduler + 0x11f0 + offset, 64);
        if (cached != occupied) {
            guest_store(scheduler + 0x11f0 + offset, 64, occupied);
            guest_store(scheduler + 0x1850, 8, 1);
        }
        if (bits) {
            std::fprintf(stderr,
                         "guest reservation id=%u count=%u cache=%d changed=%d pending_ctx=%u\n",
                         offset * 8 + unsigned(std::countl_zero(bits)), count,
                         int((cached & first) != 0), int(cached != occupied),
                         unsigned(guest_load(scheduler, 32) - guest_load(scheduler + 4, 32)));
        }
        return occupied;
    }
    static void pickReady(Host& host, uint64_t scheduler, ReadyJobs& batch) {
        auto pending = guest_load(scheduler + 0x1a94, 16);
        auto mode = guest_load(scheduler + 0x1851, 8);
        auto masks = mode == 1 ? 0x1410u : 0x11f0u;
        unsigned eligible = 0, ready = 0;
        for (unsigned offset = 0; offset < 0x220; offset += 8) {
            auto bits = guest_load(scheduler + 0x1870 + offset, 64);
            ready += std::popcount(bits);
            auto occupied = refreshReservations(scheduler, offset, bits);
            auto blocked = mode == 1 ? guest_load(scheduler + masks + offset, 64) : occupied;
            eligible += std::popcount(bits & ~blocked);
        }
        if (pending && pending == ready && pending <= batch.capacity && eligible) {
            host.invoke(0x4e53ef0, std::array<uint64_t, 5>{
                                       scheduler, reinterpret_cast<uint64_t>(&batch), 0, 7, 4});
        }
        std::fprintf(stderr, "guest scheduler pending=%u ready=%u eligible=%u picked=%u mode=%u\n",
                     unsigned(pending), ready, eligible, batch.count, unsigned(mode));
    }
    std::stop_source stopWaits_;
    std::condition_variable_any& waitQueue(Set items) {
        return items.size() == 1 ? items.front()->wake : changed_;
    }
    bool tracePending(std::unique_lock<std::mutex>& guard, Set items, bool all, uint32_t ms,
                      const auto& ready) {
        auto start = steady_clock::now();
        auto deadline =
            ms == UINT32_MAX ? steady_clock::time_point::max() : start + milliseconds(ms);
        auto report = start + seconds(3);
        while (!waitQueue(items).wait_until(guard, stopWaits_.get_token(),
                                            std::min(report, deadline), ready)) {
            auto now = steady_clock::now();
            if (now >= deadline) {
                return false;
            }
            unsigned eventId = 0;
            auto objects = blockedObjects(items, eventId);
            guard.unlock();
            auto site = waitSite();
            if (eventId) {
                objects += waitContext(site, eventId);
            }
            if (site == 0x509898d) {
                objects += jobRings();
                if (ThreadEnvironment::currentHost().diagnostic()) {
                    resumeReady(eventId);
                }
            }
            std::fprintf(
                stderr, "guest wait tid=%u caller=+%x pending_ms=%lld timeout=%u all=%d:%s\n",
                currentId(), site, (long long)duration_cast<milliseconds>(now - start).count(), ms,
                int(all), objects.c_str());
            guard.lock();
            report = now + seconds(site == 0x509898d ? 4 : 20);
        }
        return true;
    }
    uint32_t wait(std::unique_lock<std::mutex>& guard, Set items, bool all, uint32_t ms) {
        // Testing and consuming a wait-all set must be indivisible. Hold the same
        // lock for signaling, and retain every object until a waiter has left.
        std::optional<uint32_t> index;
        auto ready = [&] {
            index = interrupted_ ? std::optional{failed} : acquire(items, all);
            return index.has_value();
        };
        if (ready()) {
            return *index;
        }
        if (!ms) {
            return timedOut;
        }
        auto kind = items.size() == 1 ? items.front()->kind : Kind::automatic;
        DetailSpan pause(GuestThread::current(),
                         kind == Kind::semaphore ? Activity::semaphore
                         : kind == Kind::mutex   ? Activity::guestLock
                                                 : Activity::guestWait,
                         0, 0, items.size());
        Registration registration(multiWaiters_, items.size() > 1);
        if (traceWaits_ && ms > 3000) {
            return tracePending(guard, items, all, ms, ready) ? *index : timedOut;
        }
        if (ms == UINT32_MAX) {
            waitQueue(items).wait(guard, stopWaits_.get_token(), ready);
        } else if (!waitQueue(items).wait_for(guard, stopWaits_.get_token(), milliseconds(ms),
                                              ready)) {
            return timedOut;
        }
        return *index;
    }
    static uint32_t single(uint64_t id, uint32_t ms) {
        return multiple(1, &id, 0, ms);
    }
    // WakeByAddress has no size. Register against the exact address before
    // reading its value, so a concurrent wake either sees us or precedes the read.
    struct AddressQueue {
        struct Waiter {
            uint64_t address;
            std::condition_variable cv;
            bool notified = false;
            explicit Waiter(uint64_t key) : address(key) {}
        };
        std::mutex mutex;
        std::list<Waiter> waiting;
        std::atomic_uint count{0};
        bool closed = false;
        enum Result { signalled, timeout, stopped };
        Result wait(uint64_t address, steady_clock::time_point deadline, auto&& changed) {
            std::unique_lock lock(mutex);
            if (closed) {
                return stopped;
            }
            count.fetch_add(1);
            if (changed()) {
                count.fetch_sub(1, std::memory_order_release);
                return signalled;
            }
            if (deadline <= steady_clock::now()) {
                count.fetch_sub(1, std::memory_order_release);
                return timeout;
            }
            DetailSpan pause(GuestThread::current(), Activity::guestWait, 0);
            auto item = waiting.emplace(waiting.end(), address);
            auto ready = [&] { return item->notified; };
            if (deadline == steady_clock::time_point::max()) {
                item->cv.wait(lock, ready);
            } else {
                item->cv.wait_until(lock, deadline, ready);
            }
            auto result = item->notified ? signalled : timeout;
            waiting.erase(item);
            count.fetch_sub(1, std::memory_order_release);
            return closed ? stopped : result;
        }
        void wake(uint64_t address, bool all, bool stop = false) {
            if (!stop && !count.load()) {
                return;
            }
            std::scoped_lock guard(mutex);
            closed |= stop;
            for (auto& waiter : waiting) {
                if (waiter.notified || (!stop && waiter.address != address)) {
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
    // Internal lock wakes must not consume explicit WakeByAddressSingle calls.
    std::array<AddressQueue, 32> addresses_, locks_;
    static AddressQueue& queue(uint64_t address, bool internal) {
        auto& self = current();
        auto index = ((address >> 2) ^ (address >> 12)) & 31;
        return (internal ? self.locks_ : self.addresses_)[index];
    }
    static steady_clock::time_point deadlineFor(uint32_t ms) {
        return ms == UINT32_MAX ? steady_clock::time_point::max()
                                : steady_clock::now() + milliseconds(ms);
    }
    static uint64_t readAddress(uint64_t address, uint64_t bytes) {
        if (address % bytes) {
            return guest_load(address, unsigned(bytes * 8));
        }
        switch (bytes) {
        case 1:
            return __atomic_load_n(reinterpret_cast<const uint8_t*>(address), __ATOMIC_SEQ_CST);
        case 2:
            return __atomic_load_n(reinterpret_cast<const uint16_t*>(address), __ATOMIC_SEQ_CST);
        case 4:
            return __atomic_load_n(reinterpret_cast<const uint32_t*>(address), __ATOMIC_SEQ_CST);
        default:
            return __atomic_load_n(reinterpret_cast<const uint64_t*>(address), __ATOMIC_SEQ_CST);
        }
    }
    static uint32_t awaitAddress(uint64_t address, uint64_t compare, uint64_t bytes, uint32_t ms) {
        if (!address || !compare || bytes > 8 || !std::has_single_bit(bytes)) {
            return error(invalidParameter);
        }
        auto result = queue(address, false).wait(address, deadlineFor(ms), [&] {
            return readAddress(address, bytes) != guest_load(compare, unsigned(bytes * 8));
        });
        return result == AddressQueue::signalled
                   ? 1
                   : error(result == AddressQueue::timeout ? 1460 : 995);
    }
    // Existing callers may supply opaque IDs in the unmappable low page. Real
    // guest pointers always use the word in the caller's own structure.
    std::map<uint64_t, std::array<uint64_t, 5>> opaqueLocks_;
    static uint64_t lockAddress(uint64_t address) {
        if (address >= 65536) {
            return address;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return reinterpret_cast<uint64_t>(self.opaqueLocks_[address].data());
    }
    static std::atomic_ref<uint32_t> word(uint64_t address) {
        return std::atomic_ref(*reinterpret_cast<uint32_t*>(address));
    }
    static bool waitWord(uint64_t address, uint32_t value) {
        auto changed = [=] { return word(address).load(std::memory_order_acquire) != value; };
        return queue(address, true).wait(address, steady_clock::time_point::max(), changed) !=
               AddressQueue::stopped;
    }
    struct Critical {
        uint64_t address;
        explicit Critical(uint64_t id) : address(lockAddress(id)) {}
        auto owner() const {
            return std::atomic_ref(*reinterpret_cast<uint64_t*>(address + 16));
        }
        uint32_t& depth() const {
            return *reinterpret_cast<uint32_t*>(address + 12);
        }
        auto spin() const {
            return word(address + 32);
        }
        uint32_t initialize(uint32_t spins) const {
            std::memset(reinterpret_cast<void*>(address), 0, 40);
            spin().store(spins, std::memory_order_relaxed);
            return 1;
        }
        bool take(bool attempt) const {
            auto state = word(address + 8);
            uint32_t expected = 0;
            if (state.compare_exchange_strong(expected, 1, std::memory_order_acquire)) {
                return true;
            }
            if (attempt) {
                return false;
            }
            auto spins = std::min(spin().load(std::memory_order_relaxed) & 0xffffu, 256u);
            for (unsigned n = 0; n < spins; ++n) {
                expected = 0;
                if (!state.load(std::memory_order_relaxed) &&
                    state.compare_exchange_weak(expected, 1, std::memory_order_acquire)) {
                    return true;
                }
                __asm__ volatile("yield" ::: "memory");
            }
            while (state.exchange(2, std::memory_order_acquire)) {
                if (!waitWord(address + 8, 2)) {
                    return false;
                }
            }
            return true;
        }
        bool enter(bool attempt, uint32_t levels = 1) const {
            auto id = currentId();
            if (owner().load(std::memory_order_relaxed) == id) {
                ++depth();
                return true;
            }
            if (!take(attempt)) {
                return false;
            }
            owner().store(id, std::memory_order_relaxed);
            depth() = levels;
            return true;
        }
        void release() const {
            owner().store(0, std::memory_order_relaxed);
            depth() = 0;
            if (word(address + 8).exchange(0, std::memory_order_release) == 2) {
                queue(address + 8, true).wake(address + 8, false);
            }
        }
        void leave() const {
            if (--depth() == 0) {
                release();
            }
        }
    };
    struct Slim {
        static constexpr uint32_t exclusive = 1u << 31, waiters = 1u << 30, readers = waiters - 1;
        uint64_t address;
        explicit Slim(uint64_t id) : address(lockAddress(id)) {}
        bool acquire(bool shared, bool attempt) const {
            auto state = word(address);
            uint32_t conflict = shared ? exclusive : exclusive | readers;
            for (;;) {
                auto seen = state.load(std::memory_order_relaxed);
                if (!(seen & conflict)) {
                    auto next = shared ? seen + 1 : seen | exclusive;
                    if (state.compare_exchange_strong(seen, next, std::memory_order_acquire)) {
                        return true;
                    }
                }
                if (attempt) {
                    return false;
                }
                if (!wait(seen, conflict)) {
                    return false;
                }
            }
        }
        bool wait(uint32_t seen, uint32_t conflict) const {
            // A failed CAS can observe an unlocked word. Nobody will wake a
            // thread sleeping on that value, so retry without parking.
            if (!(seen & conflict)) {
                return true;
            }
            auto marked = seen | waiters;
            if (!(seen & waiters) &&
                !word(address).compare_exchange_strong(seen, marked, std::memory_order_relaxed)) {
                return true;
            }
            return waitWord(address, marked);
        }
        void release(bool shared) const {
            auto state = word(address);
            auto before = shared ? state.fetch_sub(1, std::memory_order_release)
                                 : state.exchange(0, std::memory_order_release);
            if ((before & waiters) && (!shared || (before & readers) == 1)) {
                queue(address, true).wake(address, true);
            }
        }
    };
    static void wakeCondition(uint64_t id, bool all) {
        auto address = lockAddress(id);
        word(address).fetch_add(1);
        if (word(address + 4).load()) {
            queue(address, true).wake(address, all);
        }
    }
    static uint32_t sleepCondition(uint64_t id, uint32_t ms, auto release, auto reacquire) {
        auto address = lockAddress(id);
        auto waiting = word(address + 4);
        waiting.fetch_add(1);
        const auto ticket = word(address).load();
        release();
        auto changed = [=] { return word(address).load(std::memory_order_acquire) != ticket; };
        auto result = ms ? queue(address, true).wait(address, deadlineFor(ms), changed)
                         : AddressQueue::timeout;
        bool held = result != AddressQueue::stopped && reacquire();
        waiting.fetch_sub(1);
        if (!held) {
            return error(995);
        }
        return result == AddressQueue::signalled ? 1 : error(1460);
    }
    static uint32_t sleepCritical(uint64_t id, uint64_t cs, uint32_t ms) {
        const Critical section(cs);
        const auto depth = section.depth();
        return sleepCondition(
            id, ms, [&] { section.release(); }, [&] { return section.enter(false, depth); });
    }
    static uint32_t sleepSlim(uint64_t id, uint64_t lock, uint32_t ms, uint32_t flags) {
        const Slim slim(lock);
        bool shared = flags & 1;
        return sleepCondition(
            id, ms, [&] { slim.release(shared); }, [&] { return slim.acquire(shared, false); });
    }
    static void bindCritical(Host& host) {
        host.bind(
            "InitializeCriticalSection", "i>v", +[](uint64_t id) { Critical(id).initialize(0); });
        host.bind(
            "InitializeCriticalSectionAndSpinCount", "iw>w",
            +[](uint64_t id, uint32_t spin) { return Critical(id).initialize(spin); });
        host.bind(
            "InitializeCriticalSectionEx", "iww>w",
            +[](uint64_t id, uint32_t spin, uint32_t) { return Critical(id).initialize(spin); });
        host.bind(
            "SetCriticalSectionSpinCount", "iw>w", +[](uint64_t id, uint32_t spin) {
                return Critical(id).spin().exchange(spin, std::memory_order_relaxed);
            });
        host.bind("DeleteCriticalSection", "i>v", +[](uint64_t) {});
        host.bind("EnterCriticalSection", "i>v", +[](uint64_t id) { Critical(id).enter(false); });
        host.bind(
            "TryEnterCriticalSection", "i>w",
            +[](uint64_t id) { return uint32_t(Critical(id).enter(true)); });
        host.bind("LeaveCriticalSection", "i>v", +[](uint64_t id) { Critical(id).leave(); });
    }
    static void bindLocks(Host& host) {
        bindCritical(host);
        host.bind("WaitOnAddress", "iiiw>w", awaitAddress);
        host.bind(
            "WakeByAddressSingle", "i>v", +[](uint64_t a) { queue(a, false).wake(a, false); });
        host.bind("WakeByAddressAll", "i>v", +[](uint64_t a) { queue(a, false).wake(a, true); });
        host.bind(
            "AcquireSRWLockExclusive", "i>v", +[](uint64_t id) { Slim(id).acquire(false, false); });
        host.bind("ReleaseSRWLockExclusive", "i>v", +[](uint64_t id) { Slim(id).release(false); });
        host.bind(
            "TryAcquireSRWLockExclusive", "i>b",
            +[](uint64_t id) { return uint8_t(Slim(id).acquire(false, true)); });
        host.bind(
            "AcquireSRWLockShared", "i>v", +[](uint64_t id) { Slim(id).acquire(true, false); });
        host.bind("ReleaseSRWLockShared", "i>v", +[](uint64_t id) { Slim(id).release(true); });
        host.bind(
            "TryAcquireSRWLockShared", "i>b",
            +[](uint64_t id) { return uint8_t(Slim(id).acquire(true, true)); });
        auto initialize = +[](uint64_t id) { guest_store(lockAddress(id), 64, 0); };
        host.bind("InitializeSRWLock", "i>v", initialize);
        host.bind("InitializeConditionVariable", "i>v", initialize);
        host.bind("WakeConditionVariable", "i>v", +[](uint64_t id) { wakeCondition(id, false); });
        host.bind("WakeAllConditionVariable", "i>v", +[](uint64_t id) { wakeCondition(id, true); });
        host.bind("SleepConditionVariableSRW", "iiww>w", sleepSlim);
        host.bind("SleepConditionVariableCS", "iiw>w", sleepCritical);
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
        // Closed handles can still be retained by blocked guests.
        stopWaits_.request_stop();
        for (auto& q : addresses_) {
            q.wake(0, true, true);
        }
        for (auto& q : locks_) {
            q.wake(0, true, true);
        }
        changed_.notify_all();
    }
    // Sleep(0) is normally a handoff. A worker polling the same condition
    // for a whole frame can otherwise occupy a core in swtch_pri. Leave
    // isolated yields alone and back off only during sustained bursts.
    struct YieldBurst {
        steady_clock::time_point last{};
        unsigned count = 0;
        void pause() {
            auto now = steady_clock::now();
            if (now - last > microseconds(200)) {
                count = 0;
            }
            last = now;
            if (count < 32) {
                ++count;
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(microseconds(40));
            }
        }
    };
    static void sleepGuest(uint32_t ms) {
        static thread_local YieldBurst burst;
        if (!ms) {
            burst.pause();
            return;
        }
        burst.count = 0;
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
    static void reportFailure(const Launch& launch, uint64_t id) {
        if (!launch.host.diagnostic()) {
            return;
        }
        try {
            throw;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "guest worker tid=%llu exception: %.300s\n", id, e.what());
        } catch (...) {
            std::fprintf(stderr, "guest worker tid=%llu non-C++ exception\n", id);
        }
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
                reportFailure(launch, id);
                launch.host.requestExit(code);
            }
            guard.lock();
            item->status = code;
        }
        item->count = 1;
        signal(item, true);
    }
    uint64_t spawn(Launch launch, bool suspended, uint32_t* id) {
        std::unique_lock guard(lock_);
        if (interrupted_) {
            return error(1115);
        }
        workers_.remove_if([](auto& worker) { return worker.state->count > 0; });
        auto item = std::make_shared<Object>(Kind::thread);
        item->suspended = suspended;
        uint64_t handle = next_;
        next_ += 4;
        objects_.emplace(handle, item);
        try {
            workers_.emplace_back(item, [this, item, launch, events = GuestThread::current()] {
                GuestThread guest(events);
                worker(item, launch);
            });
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
            auto item = std::make_shared<Object>(Kind::thread);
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
        host.bind(
            "SleepEx", "ww>w", +[](uint32_t ms, uint32_t) {
                sleepGuest(ms);
                return 0u;
            });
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
    WaitHandles::Registration registration(set.multiWaiters_, true);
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
