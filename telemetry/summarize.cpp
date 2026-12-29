#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using Time = int64_t;
using Samples = std::vector<Time>;
struct Distribution {
    double fps = 0, median = 0, p95 = 0, p99 = 0, maximum = 0;
};
Distribution distribution(Samples times) {
    if (times.empty()) {
        return {};
    }
    std::ranges::sort(times);
    auto rank = [&](size_t percent) {
        return times[(times.size() * percent + 99) / 100 - 1] / 1e6;
    };
    const size_t middle = times.size() / 2;
    return {0, (times[middle] + static_cast<double>(times[(times.size() - 1) / 2])) / 2e6, rank(95),
            rank(99), times.back() / 1e6};
}
Distribution intervals(Samples times) {
    if (times.size() < 2) {
        return {};
    }
    std::ranges::sort(times);
    const Time span = times.back() - times.front();
    Samples deltas;
    for (size_t i = 1; i < times.size(); ++i) {
        deltas.push_back(times[i] - times[i - 1]);
    }
    auto result = distribution(std::move(deltas));
    if (span) {
        result.fps = (times.size() - 1) * 1e9 / span;
    }
    return result;
}
void printStats(const char* label, Distribution stats) {
    std::cout << label << " median_ms=" << stats.median << " p95_ms=" << stats.p95
              << " p99_ms=" << stats.p99 << " max_ms=" << stats.maximum;
    if (stats.fps) {
        std::cout << " fps=" << stats.fps;
    }
    std::cout << '\n';
}
struct Memory {
    Time first = -1, last = -1, peak = -1, begin = 0, end = 0;
    void add(Time value, Time timestamp) {
        if (value < 0) {
            return;
        }
        if (first < 0) {
            first = value;
            begin = timestamp;
        }
        peak = std::max(peak, value);
        last = value;
        end = timestamp;
    }
    double growth() const {
        return end > begin ? (last - first) * 60e9 / (end - begin) : 0;
    }
};
Time number(NSDictionary* row, NSString* key) {
    id value = row[key];
    if (![value isKindOfClass:NSNumber.class]) {
        throw std::runtime_error("missing numeric field");
    }
    return [value longLongValue];
}
// A frame can have several encoders and command queues. Count overlapping wall-clock
// intervals once, even when their callbacks reach the writer in reverse order.
struct Activity {
    std::vector<std::pair<Time, Time>> spans;
    void add(Time start, Time end) {
        if (start < 0 || end < start) {
            throw std::runtime_error("invalid activity interval");
        }
        spans.emplace_back(start, end);
    }
    Time duration() {
        std::ranges::sort(spans);
        Time total = 0, covered = 0;
        for (auto [start, end] : spans) {
            if (end > covered) {
                total += end - std::max(covered, start);
                covered = end;
            }
        }
        return total;
    }
};
struct Frame {
    Time submit = 0, callback = 0, gpuEnd = 0, display = 0;
    Time submittedCommand = 0, completedCommand = 0, uploads = 0;
    Activity gpu, encoding, waits;
    Time encodingCpu = 0, processCpu = -1;
    bool missingGpu = false, missingEncodingCpu = false;
    void recordGpu(Time start, Time end) {
        if (!start && !end) {
            missingGpu = true;
            return;
        }
        if (!start) {
            throw std::runtime_error("missing GPU start time");
        }
        gpu.add(start, end);
    }
};
struct FrameStats {
    Samples submissions, completions, gpuEnds, displayed, gpu, encoding, waits;
    Samples encodingCpu, processCpu;
    void add(Frame& frame) {
        submissions.push_back(frame.submit);
        completions.push_back(frame.callback);
        if (frame.gpuEnd) {
            gpuEnds.push_back(frame.gpuEnd);
        }
        if (frame.display > 0) {
            displayed.push_back(frame.display);
        }
        if (!frame.missingGpu) {
            gpu.push_back(frame.gpu.duration());
        }
        encoding.push_back(frame.encoding.duration());
        if (!frame.missingEncodingCpu && !frame.encoding.spans.empty()) {
            encodingCpu.push_back(frame.encodingCpu);
        }
        if (frame.processCpu >= 0) {
            processCpu.push_back(frame.processCpu);
        }
        waits.push_back(frame.waits.duration());
    }
    void print() const {
        if (completions.empty()) {
            return;
        }
        const bool hardware = gpuEnds.size() == completions.size();
        printStats("submitted", intervals(submissions));
        printStats(hardware ? "rendered_gpu_end" : "rendered_callback",
                   intervals(hardware ? gpuEnds : completions));
        if (!displayed.empty()) {
            printStats("displayed", intervals(displayed));
        }
        if (!gpu.empty()) {
            printStats("gpu_work", distribution(gpu));
        }
        printStats("cpu_encoding", distribution(encoding));
        if (!encodingCpu.empty()) {
            printStats("encoder_thread_cpu", distribution(encodingCpu));
        }
        if (processCpu.size() == submissions.size() && processCpu.size() > 1) {
            // Processor time is cumulative across all threads, not a frame rate.
            Samples deltas;
            std::adjacent_difference(processCpu.begin(), processCpu.end(),
                                     std::back_inserter(deltas));
            deltas.erase(deltas.begin());
            printStats("process_core_time", distribution(std::move(deltas)));
        }
        printStats("cpu_wait", distribution(waits));
    }
};
struct Report {
    std::map<Time, Frame> frames;
    std::set<std::pair<Time, Time>> queued, done;
    Samples commandGpu;
    void command(NSDictionary* item, bool completion) {
        auto key = std::pair(number(item, @"frame"), number(item, @"command"));
        if (!(completion ? done : queued).insert(key).second) {
            throw std::runtime_error("duplicate GPU command");
        }
        if (!completion) {
            return;
        }
        if (!number(item, @"ok")) {
            throw std::runtime_error("GPU command failed");
        }
        auto start = number(item, @"gpu_start_ns"), end = number(item, @"gpu_end_ns");
        frames[key.first].recordGpu(start, end);
        if (start) {
            commandGpu.push_back(end - start);
        }
    }
    Time missed = 0, unconfirmed = 0, uploaded = 0, swap = 0, processPeak = -1;
    Memory process, metal;
    Time routeStart = 0, routeEnd = 0;
    bool finished = false;
    void route(bool start, Time stamp) {
        auto& boundary = start ? routeStart : routeEnd;
        if (boundary || (!start && (!routeStart || stamp <= routeStart))) {
            throw std::runtime_error("invalid route boundary");
        }
        boundary = stamp;
    }
    void submit(NSDictionary* row, Time stamp) {
        auto& frame = frames[number(row, @"frame")];
        if (frame.submit) {
            throw std::runtime_error("duplicate frame");
        }
        frame.submit = stamp;
        if (row[@"process_cpu_ns"]) {
            frame.processCpu = number(row, @"process_cpu_ns");
        }
        // Older offscreen probes always used command 1 but omitted it on submit.
        frame.submittedCommand = row[@"command"] ? number(row, @"command") : 1;
        frame.uploads = number(row, @"upload_bytes");
        uploaded += frame.uploads;
    }
    void complete(NSDictionary* row, Time stamp) {
        auto& frame = frames[number(row, @"frame")];
        if (!number(row, @"ok") || frame.callback) {
            throw std::runtime_error("failed or duplicate completion");
        }
        frame.callback = stamp;
        frame.completedCommand = number(row, @"command");
        frame.gpuEnd = number(row, @"gpu_end_ns");
        frame.recordGpu(number(row, @"gpu_start_ns"), frame.gpuEnd);
    }
    void display(NSDictionary* row, Time stamp) {
        auto& frame = frames[number(row, @"frame")];
        if (frame.display) {
            throw std::runtime_error("duplicate display result");
        }
        frame.display = stamp;
        missed += stamp < 0;
    }
    void memory(NSDictionary* row, Time stamp) {
        process.add(number(row, @"process_bytes"), stamp);
        processPeak = std::max(processPeak, number(row, @"process_peak_bytes"));
        metal.add(number(row, @"metal_bytes"), stamp);
        swap += number(row, @"swap_delta_bytes");
    }
    void stage(NSDictionary* row, Time stamp) {
        id name = row[@"stage"];
        const bool encoding = [name isEqual:@"encoding"];
        if (!encoding && ![name isEqual:@"wait"]) {
            return;
        }
        auto& frame = frames[number(row, @"frame")];
        auto& activity = encoding ? frame.encoding : frame.waits;
        const Time duration = number(row, @"duration_ns");
        if (duration < 0 || duration > stamp) {
            throw std::runtime_error("invalid CPU interval");
        }
        activity.add(stamp - duration, stamp);
        // Active CPU times are additive even if multiple threads overlap.
        if (encoding) {
            if (row[@"thread_cpu_ns"]) {
                const Time delta = number(row, @"thread_cpu_ns");
                if (delta < 0 || delta > INT64_MAX - frame.encodingCpu) {
                    throw std::runtime_error("invalid encoder thread time");
                }
                frame.encodingCpu += delta;
            } else {
                frame.missingEncodingCpu = true;
            }
        }
    }
    void finish(NSDictionary* item) {
        if (number(item, @"dropped") != 0) {
            throw std::runtime_error("dropped telemetry events");
        }
        finished = true;
        unconfirmed = [item[@"unconfirmed_displays"] longLongValue];
    }
    void row(NSDictionary* item) {
        if (finished) {
            throw std::runtime_error("extra data after end");
        }
        id kind = item[@"event"];
        const auto stamp = number(item, @"ts_ns");
        if ([kind isEqual:@"interval"]) {
            stage(item, stamp);
        } else if ([kind isEqual:@"command_submit"]) {
            command(item, false);
        } else if ([kind isEqual:@"command_complete"]) {
            command(item, true);
        } else if ([kind isEqual:@"memory"]) {
            memory(item, stamp);
        } else if ([kind isEqual:@"submit"]) {
            submit(item, stamp);
        } else if ([kind isEqual:@"complete"]) {
            complete(item, stamp);
        } else if ([kind isEqual:@"display"]) {
            display(item, stamp);
        } else if ([kind isEqual:@"miss"]) {
            display(item, -1);
        } else if ([kind isEqual:@"end"]) {
            finish(item);
        } else if ([kind isEqual:@"route_start"] || [kind isEqual:@"route_end"]) {
            route([kind isEqual:@"route_start"], stamp);
        } else if (![kind isEqual:@"device"] && ![kind isEqual:@"profile"] &&
                   ![kind isEqual:@"overhead"]) {
            throw std::runtime_error("unknown event");
        }
    }
    FrameStats statistics() {
        if (!finished || queued != done) {
            throw std::runtime_error("incomplete command telemetry");
        }
        FrameStats stats;
        for (auto& [id, frame] : frames) {
            if (!frame.submit && !frame.callback && !frame.display) {
                continue; // Work outside a presented frame, e.g. a shutdown fence.
            }
            if (!frame.submit || !frame.callback ||
                frame.submittedCommand != frame.completedCommand ||
                queued.contains({id, frame.submittedCommand})) {
                throw std::runtime_error("incomplete or mismatched frame telemetry");
            }
            stats.add(frame);
        }
        if (stats.completions.empty() && queued.empty()) {
            throw std::runtime_error("no completed work");
        }
        return stats;
    }
    void print() {
        const auto stats = statistics();
        std::cout << "completed=" << stats.completions.size()
                  << " displayed=" << stats.displayed.size() << " missed=" << missed
                  << " unconfirmed=" << unconfirmed << " upload_bytes=" << uploaded
                  << " gpu_frames_timed=" << stats.gpu.size() << '\n';
        if (!done.empty()) {
            std::cout << "commands_completed=" << done.size()
                      << " command_timestamps=" << commandGpu.size() << '\n';
        }
        if (!commandGpu.empty()) {
            printStats("command_gpu_time", distribution(commandGpu));
        }
        stats.print();
        std::cout << "process_peak_bytes=" << std::max(process.peak, processPeak)
                  << " process_growth_bytes_per_min=" << process.growth()
                  << " metal_sampled_peak_bytes=" << metal.peak
                  << " metal_growth_bytes_per_min=" << metal.growth()
                  << " swap_delta_bytes=" << swap << '\n';
    }
};
void readFile(const char* path) {
    std::ifstream input(path);
    std::string line;
    Report report;
    while (std::getline(input, line)) {
        @autoreleasepool {
            NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
            id item = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (![item isKindOfClass:NSDictionary.class]) {
                throw std::runtime_error("invalid JSONL");
            }
            report.row(item);
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("cannot read report");
    }
    report.print();
}
bool testFrames() {
    Report report;
    report.command(@{@"frame" : @7, @"command" : @1}, false);
    report.complete(
        @{@"frame" : @7,
          @"command" : @2,
          @"ok" : @1,
          @"gpu_start_ns" : @8,
          @"gpu_end_ns" : @12},
        14);
    report.submit(@{@"frame" : @7, @"command" : @2, @"upload_bytes" : @32}, 5);
    report.command(
        @{@"frame" : @7,
          @"command" : @1,
          @"ok" : @1,
          @"gpu_start_ns" : @6,
          @"gpu_end_ns" : @10},
        true);
    report.stage(@{@"frame" : @7, @"stage" : @"encoding", @"duration_ns" : @3}, 5);
    report.stage(@{@"frame" : @7, @"stage" : @"encoding", @"duration_ns" : @2}, 3);
    report.stage(@{@"frame" : @7, @"stage" : @"wait", @"duration_ns" : @1}, 2);
    report.display(@{@"frame" : @7}, 20);
    report.finish(@{@"dropped" : @0});
    const auto stats = report.statistics();
    if (stats.gpu != Samples{6} || stats.encoding != Samples{4} || stats.waits != Samples{1} ||
        stats.displayed != Samples{20} || stats.gpuEnds != Samples{12}) {
        return false;
    }
    report.frames.at(7).recordGpu(0, 0);
    if (!report.statistics().gpu.empty()) {
        return false;
    }
    report.frames.at(7).completedCommand = 3;
    try {
        report.statistics();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}
bool selfTest() {
    Samples times;
    for (int i = 1; i <= 100; ++i) {
        times.push_back(i * 1000000);
    }
    const auto stats = distribution(times);
    const auto rendered = intervals({6000000, 1000000, 3000000});
    Memory memory;
    memory.add(50, 0);
    memory.add(60, 30000000000LL);
    memory.add(55, 60000000000LL);
    return stats.median == 50.5 && stats.p95 == 95 && stats.p99 == 99 && stats.maximum == 100 &&
           rendered.fps == 400 && rendered.median == 2.5 && memory.peak == 60 &&
           memory.growth() == 5;
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        @autoreleasepool {
            if (std::string_view(argv[1]) == "--self-test") {
                return selfTest() && testFrames() ? 0 : 1;
            }
            readFile(argv[1]);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
