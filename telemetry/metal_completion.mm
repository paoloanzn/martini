#import "telemetry/frame_events.hpp"

#include <cstdio>

namespace martini {
DeviceInfo describe(id<MTLDevice> device) {
    DeviceInfo info;
    info.memory = [device] {
        return DeviceMemory{device.currentAllocatedSize, device.recommendedMaxWorkingSetSize};
    };
    for (id<MTLCounterSet> set in device.counterSets) {
        info.timestamps |= [set.name isEqualToString:MTLCommonCounterSetTimestamp];
        info.statistics |= [set.name isEqualToString:MTLCommonCounterSetStatistic];
        info.utilization |= [set.name isEqualToString:MTLCommonCounterSetStageUtilization];
    }
    info.stageSampling = [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
    info.drawSampling = [device supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary];
    info.dispatchSampling =
        [device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
    info.blitSampling = [device supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
    info.capture = [MTLCaptureManager.sharedCaptureManager
        supportsDestination:MTLCaptureDestinationGPUTraceDocument];
    return info;
}
namespace {
Tick nanoseconds(double seconds) {
    return seconds > 0 ? static_cast<Tick>(seconds * 1e9) : 0;
}
void gpuDone(const std::shared_ptr<Events>& events, Tick frame, id<MTLCommandBuffer> work,
             Tick sequence, bool render) {
    const bool success = work.status == MTLCommandBufferStatusCompleted;
    events->push({render ? Event::completed : Event::commandComplete, frame, now(),
                  nanoseconds(work.GPUStartTime), nanoseconds(work.GPUEndTime), 0,
                  Stage::submission, success, sequence});
    if (events->deep()) {
        os_signpost_event_emit(events->log(), OS_SIGNPOST_ID_EXCLUSIVE, "GPU Completed",
                               "frame=%{public}llu command=%{public}llu ok=%{public}d", frame,
                               sequence, success);
    }
}
} // namespace
void trackCompletion(std::shared_ptr<Events> events, id<MTLCommandBuffer> commands,
                     id<MTLDrawable> drawable, Tick frame, dispatch_group_t callbacks,
                     Tick sequence, bool render) {
    if (!events || !events->enabled()) {
        return;
    }
    commands.label =
        [NSString stringWithFormat:@"Martini frame=%llu command=%llu", frame, sequence];
    if (!render) {
        events->push(
            {Event::commandSubmit, frame, now(), 0, 0, 0, Stage::submission, true, sequence});
    }
    dispatch_group_enter(callbacks);
    [commands addCompletedHandler:^(id<MTLCommandBuffer> work) {
        gpuDone(events, frame, work, sequence, render);
        dispatch_group_leave(callbacks);
    }];
    if (!drawable) {
        return;
    }
    events->expectDisplay();
    std::weak_ptr<Events> recipient = events;
    [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
        const auto timestamp = nanoseconds(shown.presentedTime);
        if (auto log = recipient.lock()) {
            log->displayResult({timestamp ? Event::displayed : Event::missed, frame,
                                timestamp ? timestamp : now()});
        }
    }];
}
} // namespace martini
