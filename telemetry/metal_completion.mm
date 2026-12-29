#import "telemetry/frame_events.hpp"

#include <algorithm>
#include <cstdio>
#include <format>
#include <mach/mach_time.h>
#include <objc/runtime.h>
#include <vector>

namespace martini {
namespace {
// Both clears are exactly representable. Treat a collision as insufficient
// evidence, never as proof that an unwritten attachment matched.
constexpr uint16_t untouchedHalf = 0xfbff; // -65504
constexpr uint32_t untouchedId = 0xbada55;
void countStores(FragmentCheck::Result& result, size_t side, uint64_t hdr, uint32_t idBits) {
    unsigned missing = idBits == untouchedId;
    bool nonfinite = false;
    for (unsigned shift = 0; shift < 64; shift += 16) {
        auto half = uint16_t(hdr >> shift);
        missing += half == untouchedHalf;
        nonfinite |= (half & 0x7c00) == 0x7c00;
    }
    result.nonfinite[side] += nonfinite;
    result.covered[side] += !missing;
    result.incomplete[side] += missing && missing < 5;
}
} // namespace
bool FragmentCheck::prepare(id<MTLDevice> device, NSUInteger width, NSUInteger height) {
    if (!width || !height) {
        return false;
    }
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModeShared;
    for (auto& target : targets_) {
        desc.pixelFormat = MTLPixelFormatRGBA16Float;
        target.hdr = [device newTextureWithDescriptor:desc];
        desc.pixelFormat = MTLPixelFormatR32Uint;
        target.ids = [device newTextureWithDescriptor:desc];
        if (!target.hdr || !target.ids) {
            return false;
        }
    }
    return true;
}
void FragmentCheck::attach(MTLRenderPassDescriptor* pass, bool candidate) const {
    const auto& target = targets_[candidate];
    auto set = [](MTLRenderPassColorAttachmentDescriptor* slot, id<MTLTexture> texture,
                  MTLClearColor poison) {
        slot.texture = texture;
        slot.loadAction = MTLLoadActionClear;
        slot.clearColor = poison;
        slot.storeAction = MTLStoreActionStore;
    };
    set(pass.colorAttachments[0], target.hdr, MTLClearColorMake(-65504, -65504, -65504, -65504));
    set(pass.colorAttachments[1], target.ids, MTLClearColorMake(untouchedId, 0, 0, 0));
}
const char* FragmentCheck::Result::status() const {
    if (hdrDiff || idDiff) {
        return "mismatch";
    }
    if (incomplete[0] || incomplete[1]) {
        return "incomplete";
    }
    if (nonfinite[0] || nonfinite[1]) {
        return "nonfinite";
    }
    return covered[0] && covered[1] ? "equal" : "empty";
}
FragmentCheck::Result FragmentCheck::compare() const {
    Result result;
    const auto width = targets_.front().hdr.width, height = targets_.front().hdr.height;
    // Read strips to keep the callback's scratch space independent of height.
    constexpr NSUInteger rows = 32;
    std::array<std::vector<uint64_t>, 2> hdr;
    std::array<std::vector<uint32_t>, 2> ids;
    for (NSUInteger y = 0; y < height; y += rows) {
        auto strip = MTLRegionMake2D(0, y, width, std::min(rows, height - y));
        auto count = strip.size.height * width;
        auto read = [&](auto& pixels, id<MTLTexture> texture) {
            pixels.resize(count);
            [texture getBytes:pixels.data()
                  bytesPerRow:width * sizeof(pixels[0])
                   fromRegion:strip
                  mipmapLevel:0];
        };
        for (size_t side = 0; side < 2; ++side) {
            read(hdr[side], targets_[side].hdr);
            read(ids[side], targets_[side].ids);
        }
        for (size_t i = 0; i < count; ++i) {
            bool color = hdr[0][i] != hdr[1][i], integer = ids[0][i] != ids[1][i];
            if ((color || integer) && !result.hdrDiff && !result.idDiff) {
                result.x = i % width;
                result.y = y + i / width;
                result.hdr = {hdr[0][i], hdr[1][i]};
                result.ids = {ids[0][i], ids[1][i]};
            }
            result.hdrDiff += color;
            result.idDiff += integer;
            countStores(result, 0, hdr[0][i], ids[0][i]);
            countStores(result, 1, hdr[1][i], ids[1][i]);
        }
    }
    return result;
}
void FragmentCheck::report(id<MTLCommandBuffer> done, const std::string& name) const {
    if (done.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "%s status=gpu_error\n", name.c_str());
        return;
    }
    auto r = compare();
    auto line = std::format("{} status={} covered={}/{} incomplete={}/{} nonfinite={}/{} "
                            "hdr_diff={} id_diff={}",
                            name, r.status(), r.covered[0], r.covered[1], r.incomplete[0],
                            r.incomplete[1], r.nonfinite[0], r.nonfinite[1], r.hdrDiff, r.idDiff);
    if (r.hdrDiff || r.idDiff) {
        line += std::format(" first={},{} hdr={:016x}/{:016x} id={:08x}/{:08x}", r.x, r.y, r.hdr[0],
                            r.hdr[1], r.ids[0], r.ids[1]);
    }
    std::fprintf(stderr, "%s\n", line.c_str());
}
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
// Never include Metal or host addresses in portable captures. Associated IDs
// follow queue lifetime without retaining queues or growing a process registry.
Tick queueNumber(id<MTLCommandQueue> queue) {
    static char key;
    static std::atomic<Tick> next{1};
    @synchronized(queue) {
        NSNumber* number = objc_getAssociatedObject(queue, &key);
        if (!number) {
            number = @(next.fetch_add(1, std::memory_order_relaxed));
            objc_setAssociatedObject(queue, &key, number, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        return number.unsignedLongLongValue;
    }
}
void display(const std::shared_ptr<Events>& events, id<MTLDrawable> drawable, Tick frame) {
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
StageSamples::Anchor StageSamples::sample(id<MTLDevice> device) {
    MTLTimestamp host = 0, gpu = 0;
    auto low = now();
    [device sampleTimestamps:&host gpuTimestamp:&gpu];
    auto high = now();
    if (!host || !gpu || gpu == MTLCounterErrorValue) {
        return {};
    }
    if (host < low || host > high) {
        mach_timebase_info_data_t ratio{};
        if (mach_timebase_info(&ratio) != KERN_SUCCESS || !ratio.denom) {
            return {};
        }
        host = static_cast<Tick>((__uint128_t(host) * ratio.numer) / ratio.denom);
    }
    if (host < low || host > high) {
        return {};
    }
    return {host, gpu};
}
std::shared_ptr<StageSamples> StageSamples::make(Events* events, id<MTLDevice> device) {
    if (!events || !events->deep() ||
        ![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        return {};
    }
    for (id<MTLCounterSet> set in device.counterSets) {
        if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            continue;
        }
        auto desc = [MTLCounterSampleBufferDescriptor new];
        desc.sampleCount = capacity * 2;
        desc.storageMode = MTLStorageModeShared;
        desc.counterSet = set;
        auto result = std::make_shared<StageSamples>();
        result->buffer = [device newCounterSampleBufferWithDescriptor:desc error:nil];
        if (!result->buffer) {
            break;
        }
        result->before = sample(device);
        if (result->before.ns) {
            return result;
        }
        break;
    }
    events->mark(Activity::missingGPU, 1);
    return {};
}
bool StageSamples::reserve(unsigned count) {
    if (used + count <= capacity) {
        return true;
    }
    missing += count;
    return false;
}
MTLRenderPassDescriptor* StageSamples::render(MTLRenderPassDescriptor* pass) {
    if (!reserve(2)) {
        return pass;
    }
    MTLRenderPassDescriptor* copy = [pass copy];
    auto a = copy.sampleBufferAttachments[0];
    a.sampleBuffer = buffer;
    a.startOfVertexSampleIndex = 2 * used;
    a.endOfVertexSampleIndex = 2 * used + 1;
    stages[used++] = Activity::gpuVertex;
    a.startOfFragmentSampleIndex = 2 * used;
    a.endOfFragmentSampleIndex = 2 * used + 1;
    stages[used++] = Activity::gpuFragment;
    return copy;
}
MTLComputePassDescriptor* StageSamples::compute(MTLDispatchType type) {
    auto pass = [MTLComputePassDescriptor computePassDescriptor];
    pass.dispatchType = type;
    if (reserve(1)) {
        auto a = pass.sampleBufferAttachments[0];
        a.sampleBuffer = buffer;
        a.startOfEncoderSampleIndex = 2 * used;
        a.endOfEncoderSampleIndex = 2 * used + 1;
        stages[used++] = Activity::gpuCompute;
    }
    return pass;
}
MTLBlitPassDescriptor* StageSamples::blit() {
    auto pass = [MTLBlitPassDescriptor blitPassDescriptor];
    if (reserve(1)) {
        auto a = pass.sampleBufferAttachments[0];
        a.sampleBuffer = buffer;
        a.startOfEncoderSampleIndex = 2 * used;
        a.endOfEncoderSampleIndex = 2 * used + 1;
        stages[used++] = Activity::gpuBlit;
    }
    return pass;
}
void StageSamples::finish(Events& events, id<MTLCommandBuffer> work, Tick frame,
                          Tick sequence) const {
    if (!used) {
        return;
    }
    auto after = sample(work.device);
    auto start = nanoseconds(work.GPUStartTime), end = nanoseconds(work.GPUEndTime);
    auto values = work.status == MTLCommandBufferStatusCompleted
                      ? [buffer resolveCounterRange:NSMakeRange(0, 2 * used)]
                      : nil;
    unsigned lost = missing;
    auto timestamps = static_cast<const MTLCounterResultTimestamp*>(values.bytes);
    if (!timestamps || values.length != 2 * used * sizeof(MTLCounterResultTimestamp) || !start ||
        end <= start || after.ns <= before.ns || after.ticks <= before.ticks) {
        events.mark(Activity::missingGPU, missing + used);
        return;
    }
    auto ns = [&](Tick t) -> Tick {
        if (t < before.ticks || t > after.ticks || t == MTLCounterErrorValue) {
            return 0;
        }
        return before.ns + Tick(__uint128_t(t - before.ticks) * (after.ns - before.ns) /
                                (after.ticks - before.ticks));
    };
    // Round-off in command timestamps can put the first/last sample just
    // outside the envelope. Reject drift beyond a microsecond.
    for (unsigned i = 0; i < used; ++i) {
        auto a = ns(timestamps[2 * i].timestamp), b = ns(timestamps[2 * i + 1].timestamp);
        if (!a || a + 1000 < start || b > end + 1000 || std::max(a, start) >= std::min(b, end)) {
            ++lost;
            continue;
        }
        events.detail(stages[i], frame, sequence, std::max(a, start), std::min(b, end), 0, i + 1);
    }
    if (lost) {
        events.detail(Activity::missingGPU, frame, sequence, end, end, 0, lost);
    }
}
void trackCompletion(std::shared_ptr<Events> events, id<MTLCommandBuffer> commands,
                     id<MTLDrawable> drawable, Tick frame, dispatch_group_t callbacks,
                     Tick sequence, bool render, std::shared_ptr<StageSamples> samples) {
    if (!events || !events->enabled()) {
        return;
    }
    commands.label =
        [NSString stringWithFormat:@"Martini frame=%llu command=%llu", frame, sequence];
    if (!render) {
        Event submit{Event::commandSubmit, frame, now(),   0, 0, 0,
                     Stage::submission,    true,  sequence};
        if (events->deep()) {
            submit.queue = queueNumber(commands.commandQueue);
        }
        events->push(submit);
    }
    dispatch_group_enter(callbacks);
    [commands addCompletedHandler:^(id<MTLCommandBuffer> work) {
        gpuDone(events, frame, work, sequence, render);
        if (samples) {
            samples->finish(*events, work, frame, sequence);
        }
        dispatch_group_leave(callbacks);
    }];
    display(events, drawable, frame);
}
} // namespace martini
