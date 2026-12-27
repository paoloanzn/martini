#pragma once
#import <Metal/Metal.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>
namespace martini::xbox {
struct MemoryPoint {
    enum Operation { compare, write, gpuTime, systemTime } op;
    uint32_t bytes;
    uint64_t address, value;
    uint64_t mask = UINT64_MAX;
    uint32_t comparison = 0;
};
// A GPU signal makes preceding writes visible before testing a guest predicate.
// A second signal resumes that queue, leaving other queues free to satisfy it.
class QueueDependencies {
  public:
    enum class Kind { action, fence, memory, signal };
    struct Hold {
        id<MTLCommandQueue> queue;
        Kind kind;
        size_t depth;
        uint64_t since, key, target;
        std::vector<MemoryPoint> unmet;
    };
    struct Pumped {
        uint64_t pieces = 0, segments = 0, unknown = 0, holds = 0, released = 0, broken = 0,
                 waited = 0, retired = 0;
    };
    Pumped counters() const;
    std::vector<Hold> holds() const;
    bool holdsWork(id<MTLCommandQueue> queue) const;
    bool empty() const;
    std::vector<id<MTLCommandBuffer>> segments() const;

  private:
    Pumped pumped_;
    using Backlog = std::shared_ptr<std::atomic_uint64_t>;
    std::unordered_map<uintptr_t, Backlog> outstanding_;
    Backlog backlog(id<MTLCommandQueue> queue);
    std::function<uint64_t()> counter_;
    struct Pending {
        id<MTLSharedEvent> event;
        MemoryPoint point;
        std::function<bool()> action;
    };
    // native/title.rs and hold.rs: a blocked queue cannot prevent the
    // producer on another queue from making the value visible.
    struct Step {
        id<MTLCommandBuffer> command;
        std::function<bool()> ready;
        uint64_t since = 0;
        Kind kind = Kind::action;
        uint64_t key = 0, target = 0;
        std::vector<MemoryPoint> waits{};
        std::function<void()> prepare{};
        bool matches(const QueueDependencies& dependencies) const;
    };
    struct Held {
        id<MTLCommandQueue> queue;
        std::deque<Step> work;
    };
    std::vector<Held> held_;
    bool runnable(Step& step, size_t depth);
    void enqueue(id<MTLCommandQueue> queue, Step step);
    void issue(const Step& step, bool first = true);
    bool test(const MemoryPoint& point) const;
    void wake();
    void advance();
    void preparePiece(Held& queue);
    bool issueReady(Held& queue);
    bool fastPoll() const;
    mutable std::mutex lock_;
    std::condition_variable changed_;
    std::vector<Pending> pending_;
    std::jthread worker_;
    bool closed_ = false;
    std::atomic_bool failed_ = false;
    void run();
    bool ready(Pending& item);

  public:
    static constexpr uint64_t gpuFrequency = 100'000'000;
    static constexpr uint64_t gpuTicks(uint64_t counter) {
        return counter / (1'000'000'000 / gpuFrequency);
    }
    explicit QueueDependencies(std::function<uint64_t()> counter) : counter_(std::move(counter)) {}
    ~QueueDependencies();
    bool encode(id<MTLCommandBuffer> command, const MemoryPoint& point,
                std::function<bool()> action = {});
    void ordered(id<MTLCommandQueue> queue, std::function<bool()> action);
    void submit(id<MTLCommandBuffer> command, std::span<const MemoryPoint> waitAfter = {},
                std::function<void()> prepare = {});
    void signal(id<MTLCommandBuffer> command);
    void wait(id<MTLCommandBuffer> command, id<MTLSharedEvent> event, uint64_t value);
    bool failed() const {
        return failed_.load();
    }
    void finish();
};
} // namespace martini::xbox
