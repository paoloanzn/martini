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
    uint64_t value = 0;
    if (p.op == MemoryPoint::compare) {
        mach_vm_size_t size = 0;
        if (mach_vm_read_overwrite(mach_task_self(), p.address, p.bytes,
                                   reinterpret_cast<mach_vm_address_t>(&value),
                                   &size) == KERN_SUCCESS &&
            size == p.bytes) {
            return holds(p.comparison, value & p.mask, p.value);
        }
        failed_ = true;
        return true;
    }
    value = p.op == MemoryPoint::write ? p.value : now();
    if (mach_vm_write(mach_task_self(), p.address, reinterpret_cast<vm_offset_t>(&value),
                      p.bytes) != KERN_SUCCESS) {
        failed_ = true;
    }
    return true;
}
void QueueDependencies::run() {
    std::unique_lock lock(lock_);
    while (!closed_) {
        changed_.wait(lock, [&] { return closed_ || !pending_.empty(); });
        @autoreleasepool {
            std::erase_if(pending_, [&](Pending& item) {
                if (!ready(item)) {
                    return false;
                }
                item.event.signaledValue = 2;
                return true;
            });
        }
        if (!closed_ && !pending_.empty()) {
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
    if (!worker_.joinable()) {
        worker_ = std::jthread([this] { run(); });
    }
    [command encodeSignalEvent:event value:1];
    [command encodeWaitForEvent:event value:2];
    pending_.push_back({event, point, std::move(action)});
    changed_.notify_one();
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
    }
    if (worker_.joinable()) {
        worker_.join();
    }
}
QueueDependencies::~QueueDependencies() {
    finish();
}
} // namespace martini::xbox
