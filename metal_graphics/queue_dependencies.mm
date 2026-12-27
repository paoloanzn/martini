#include "queue_dependencies.hpp"

#include "telemetry/frame_events.hpp"

#include <mach/mach_vm.h>
namespace martini::xbox {
namespace {
bool holds(uint32_t condition, uint64_t value, uint64_t ref) {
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
    uint64_t value = p.op == MemoryPoint::write ? p.value : now();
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
           size == point.bytes && holds(point.comparison, value & point.mask, point.value);
}
void QueueDependencies::wake() {
    if (!worker_.joinable()) {
        worker_ = std::jthread([this] { run(); });
    }
    changed_.notify_one();
}
void QueueDependencies::enqueue(id<MTLCommandQueue> queue, Step step) {
    for (auto& held : held_) {
        if (held.queue == queue) {
            held.work.push_back(std::move(step));
            return;
        }
    }
    if (closed_ || !step.ready || step.ready()) {
        [step.command commit];
        return;
    }
    held_.push_back({queue, {std::move(step)}});
    wake();
}
void QueueDependencies::submit(id<MTLCommandBuffer> command, const MemoryPoint* waitAfter) {
    std::scoped_lock lock(lock_);
    if (!waitAfter) {
        return enqueue(command.commandQueue, {command, {}});
    }
    auto event = [command.device newSharedEvent];
    if (event) {
        [command encodeSignalEvent:event value:1];
    }
    enqueue(command.commandQueue, {command, {}});
    // Do not put an unresolved value wait on Metal. Its producer may still
    // be compiling a pipeline when the five-second GPU watchdog fires.
    enqueue(command.commandQueue, {nil, [this, command, event, point = *waitAfter] {
                                       bool done = event ? event.signaledValue != 0
                                                         : command.status ==
                                                               MTLCommandBufferStatusCompleted;
                                       return done && test(point);
                                   }});
}
void QueueDependencies::wait(id<MTLCommandBuffer> command, id<MTLSharedEvent> event,
                             uint64_t value) {
    std::scoped_lock lock(lock_);
    enqueue(command.commandQueue,
            {command, [event, value] { return event.signaledValue >= value; }});
}
void QueueDependencies::advance() {
    std::erase_if(held_, [](Held& queue) {
        while (!queue.work.empty()) {
            auto& step = queue.work.front();
            if (step.ready && !step.ready()) {
                return false;
            }
            [step.command commit];
            queue.work.pop_front();
        }
        return true;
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
            changed_.wait_for(lock, std::chrono::microseconds(20));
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
