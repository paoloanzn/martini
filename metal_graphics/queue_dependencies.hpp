#pragma once
#import <Metal/Metal.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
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
    struct Pending {
        id<MTLSharedEvent> event;
        MemoryPoint point;
        std::function<bool()> action;
    };
    std::mutex lock_;
    std::condition_variable changed_;
    std::vector<Pending> pending_;
    std::jthread worker_;
    bool closed_ = false;
    std::atomic_bool failed_ = false;
    void run();
    bool ready(Pending& item);

  public:
    ~QueueDependencies();
    bool encode(id<MTLCommandBuffer> command, const MemoryPoint& point,
                std::function<bool()> action = {});
    bool failed() const {
        return failed_.load();
    }
    void finish();
};
} // namespace martini::xbox
