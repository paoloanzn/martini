#include "profiler.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using Event = MartiniEvent;
using Time = std::uint64_t;
constexpr std::array names{"header",
                           "execute",
                           "descriptor_sync",
                           "shadow",
                           "dirty_bitmap",
                           "full_refresh",
                           "dirty_scan",
                           "convert_join",
                           "new_refresh",
                           "late_patches",
                           "resolve",
                           "enqueue",
                           "batch",
                           "flush_wait",
                           "depth_wait",
                           "queue_empty",
                           "pump",
                           "list_close",
                           "fence_wait",
                           "detile_worker",
                           "rust_present",
                           "staging",
                           "allocate",
                           "frame_tick",
                           "queue_present",
                           "record_sample",
                           "submit",
                           "submit_lock",
                           "prepare",
                           "ring_wait",
                           "encode",
                           "residency_lock",
                           "residency",
                           "commit",
                           "drawable",
                           "present",
                           "frame",
                           "gpu_submit",
                           "gpu_mid",
                           "gpu_fx",
                           "gpu_generated",
                           "gpu_real",
                           "invalid_gpu",
                           "encoder",
                           "compile",
                           "replay_sample",
                           "probe_sample",
                           "fallback_sample",
                           "jit",
                           "opcode",
                           "filtered",
                           "system",
                           "process",
                           "swap",
                           "calibration",
                           "health",
                           "end",
                           "tile_plan",
                           "tile_score",
                           "operation",
                           "governor",
                           "eviction",
                           "pressure",
                           "cache",
                           "footprint",
                           "thread",
                           "pc",
                           "dispatch",
                           "grid",
                           "binding",
                           "flight",
                           "admission",
                           "clamp",
                           "producer",
                           "pipeline",
                           "dependency",
                           "wave_build",
                           "wave"};
static_assert(names.size() == MpCount);
constexpr std::array modes{"interpreter", "frozen", "adaptive"};
constexpr double ms(Time ns) {
    return static_cast<double>(ns) / 1e6;
}

bool gpu(const Event& e) {
    return e.phase >= MpGpu && e.phase <= MpGpuReal;
}
bool host(const Event& e) {
    return (e.phase >= MpExecute && e.phase <= MpPresent) || e.phase == MpCompile;
}

struct Trace {
    std::vector<Event> events;
    std::array<Time, MpCount> counts{};
    Time lost = 0;
    bool closed = false;

    std::string_view selection;
    bool keep(const Event& e) const {
        if (selection == "--dispatches") {
            return (e.phase >= MpDispatch && e.phase <= MpFlight) || e.phase == MpPipeline ||
                   e.phase == MpDependency || e.phase == MpWave ||
                   (e.phase == MpCommands && e.detail == 24);
        }
        if (selection == "--gaps") {
            if (e.phase == MpCache) {
                return e.detail <= 2;
            }
            return gpu(e) || gap_phase(e.phase);
        }
        return true;
    }
    static bool gap_phase(uint32_t p) {
        constexpr std::array phases{MpFrame,
                                    MpEnqueue,
                                    MpEncode,
                                    MpIdle,
                                    MpThread,
                                    MpPc,
                                    MpProcess,
                                    MpFootprint,
                                    MpCache,
                                    MpExecute,
                                    MpEviction,
                                    MpGovernor};
        return std::ranges::find(phases, p) != phases.end();
    }

    void read(const char* path) {
        std::ifstream input(path, std::ios::binary);
        Event e{};
        input.read(reinterpret_cast<char*>(&e), sizeof(e));
        if (!input || e.phase != MpHeader || e.id != martini::profile::magic ||
            e.detail != sizeof(e)) {
            throw std::runtime_error("missing or incompatible Martini trace");
        }
        std::cerr << "pid=" << e.value << " uptime_ns=" << e.start << " unix_ns=" << e.cpu << '\n';
        while (input.read(reinterpret_cast<char*>(&e), sizeof(e))) {
            add(e);
        }
        if (!input.eof() || input.gcount() != 0 || !closed) {
            std::cerr << "INCOMPLETE: missing footer or partial record; tail may be lost\n";
        }
        report();
    }

    void add(const Event& e) {
        if (closed || e.phase == 0 || e.phase >= MpCount || e.end < e.start) {
            throw std::runtime_error("corrupt event");
        }
        ++counts[e.phase];
        closed = e.phase == MpEnd;
        if (closed || e.phase == MpHealth) {
            lost = e.id;
        }
        if (e.phase == MpCalibration && e.detail == 1) {
            std::cerr << "native empty span ns/event=" << e.value / 128 << '\n';
        }
        if (keep(e)) {
            events.push_back(e);
        }
    }

    void report() const {
        std::cerr << "drops=" << lost << " invalid_gpu=" << counts[MpGpuInvalid] << '\n';
        for (auto phase : {MpExecute,
                           MpBatch,
                           MpFrame,
                           MpGpu,
                           MpGpuReal,
                           MpEncoder,
                           MpProcess,
                           MpSystem,
                           MpSwap}) {
            if (counts[phase] == 0) {
                std::cerr << "unobserved: " << names[phase] << '\n';
            }
        }
        std::cerr << "Scheduler states, FEX stacks and DRAM bandwidth require external evidence.\n";
    }
};

// Inputs are sorted by start; take the union, even for nested and concurrent spans.
struct Coverage {
    Time until = 0;
    Time total = 0;
    void add(Time start, Time end) {
        if (end > until) {
            total += end - std::max(start, until);
            until = end;
        }
    }
};

struct Window {
    Event frame;
    Time start;
    Coverage known, metal, lane, idle;
    std::array<Coverage, MpCount> phases{};
    Time longest_queue = 0;
    Time longest_gpu = 0;
    Time cpu = 0;
    Time words = 0;
    bool exclude;

    Window(const Event& previous, const Event& current)
        : frame(current), start(previous.start),
          exclude(previous.value != current.value || current.detail != previous.detail ||
                  (current.detail & 4U) != 0 || current.start <= previous.start) {}

    void add(const Event& e) {
        const auto a = std::max(e.start, start);
        const auto b = std::min(e.end, frame.start);
        if (a >= b) {
            return;
        }
        phases[e.phase].add(a, b);
        if (gpu(e)) {
            metal.add(a, b);
        }
        if (host(e) || gpu(e)) {
            known.add(a, b);
        }
        add_lane(e, a, b);
        if (e.phase == MpCompile && (frame.detail & 3U) != MpAdaptive) {
            exclude = true;
        }
    }

    void add_lane(const Event& e, Time a, Time b) {
        if (e.phase == MpIdle) {
            idle.add(a, b);
        }
        if (e.phase == MpSubmit || e.phase == MpPresent) {
            lane.add(a, b);
            if (a == e.start && b == e.end) {
                cpu += e.cpu;
            }
        }
    }

    void print() const {
        const Time elapsed = frame.start - start;
        std::cout << frame.id << ',' << frame.start << ',' << modes.at(frame.detail & 3U) << ','
                  << frame.value << ',' << exclude << ',' << ms(elapsed) << ',' << ms(lane.total)
                  << ',' << ms(cpu) << ',' << ms(idle.total) << ',' << ms(metal.total) << ','
                  << ms(elapsed - metal.total) << ',' << ms(elapsed - known.total) << ','
                  << ms(longest_queue) << ',' << ms(longest_gpu) << ',' << words;
        for (std::size_t phase = MpExecute; phase <= MpCompile; ++phase) {
            std::cout << ',' << ms(phases[phase].total);
        }
        std::cout << '\n';
    }
};

struct Summary {
    std::vector<Time> times;
    Time duration = 0;
    void add(const Window& window) {
        const auto ns = window.frame.start - window.start;
        duration += ns;
        times.push_back(ns);
    }
    void print(const char* mode) {
        if (times.empty()) {
            return;
        }
        std::sort(times.begin(), times.end());
        std::cerr << mode << " frames=" << times.size()
                  << " fps=" << static_cast<double>(times.size()) * 1000 / ms(duration)
                  << " p50_ms=" << ms(times[times.size() / 2])
                  << " p95_ms=" << ms(times[times.size() * 95 / 100]) << '\n';
    }
};

struct Analysis {
    std::vector<Window> windows;
    std::map<Time, Time> queued;
    Time missing_jobs = 0;

    void index(const std::vector<Event>& events) {
        Event previous{};
        for (const auto& e : events) {
            if (e.phase == MpEnqueue) {
                queued[e.id] = e.start;
            }
            if (e.phase != MpFrame) {
                continue;
            }
            if (previous.start != 0) {
                windows.emplace_back(previous, e);
            }
            previous = e;
        }
    }

    // WinMac merges adjacent jobs and publishes the greatest sequence number.
    // Link every enqueue through that high watermark, including merged uploads.
    void link(const Event& e, Window& window) {
        if (e.phase == MpBatch) {
            if (!queued.contains(e.id)) {
                ++missing_jobs;
            }
            while (!queued.empty() && queued.begin()->first <= e.id) {
                const auto at = queued.begin()->second;
                window.longest_queue =
                    std::max(window.longest_queue, e.start - std::min(at, e.start));
                queued.erase(queued.begin());
            }
        }
        if (e.phase == MpSubmit) {
            window.words += e.value;
        }
        if (gpu(e) && e.start > e.value) {
            window.longest_gpu = std::max(window.longest_gpu, e.start - e.value);
        }
    }

    void measure(const std::vector<Event>& events) {
        auto first = windows.begin();
        for (const auto& e : events) {
            while (first != windows.end() && first->frame.start <= e.start) {
                ++first;
            }
            if (first == windows.end()) {
                break;
            }
            link(e, *first);
            for (auto it = first; it != windows.end() && it->start < e.end; ++it) {
                it->add(e);
            }
        }
    }

    void print(bool reliable) const {
        std::cout << "frame,uptime_ns,mode,block,exclude,frame_ms,submit_present_union_ms,"
                     "contained_lane_cpu_ms,"
                     "worker_idle_ms,gpu_union_ms,no_observed_gpu_ms,unobserved_ms,max_queue_ms,"
                     "max_feedback_lead_ms,words";
        for (std::size_t phase = MpExecute; phase <= MpCompile; ++phase) {
            std::cout << ',' << (phase == MpFrame ? "marker" : names[phase]) << "_ms";
        }
        std::cout << '\n';
        std::array<Summary, 3> summaries;
        for (const auto& window : windows) {
            window.print();
            if (reliable && !window.exclude) {
                summaries.at(window.frame.detail & 3U).add(window);
            }
        }
        std::cerr << "Inclusive wall intervals; columns overlap. Gaps are not proof of GPU "
                     "starvation. Missing enqueue links="
                  << missing_jobs << '\n';
        for (std::size_t i = 0; i < summaries.size(); ++i) {
            summaries[i].print(modes[i]);
        }
    }
};

struct LayoutCost {
    Summary replay;
    Summary interpreter;
    Time compilation = 0;
    Time commands = 0;

    void sample(const Event& e) {
        if (e.phase == MpCompile) {
            compilation += e.end - e.start;
            return;
        }
        commands = e.value;
        auto& samples = e.phase == MpReplay ? replay : interpreter;
        samples.times.push_back(e.end - e.start);
        samples.duration += e.end - e.start;
    }
};

void layouts(const Trace& capture) {
    std::map<Time, LayoutCost> costs;
    for (const auto& event : capture.events) {
        if (event.phase == MpCompile || event.phase == MpReplay ||
            (event.phase == MpFallback && event.detail == 1)) {
            costs[event.id].sample(event);
        }
    }
    std::cout << "layout,commands,compile_ns,native_samples,native_total_ns,holdout_samples,"
                 "holdout_total_ns\n";
    for (const auto& [id, cost] : costs) {
        std::cout << id << ',' << cost.commands << ',' << cost.compilation << ','
                  << cost.replay.times.size() << ',' << cost.replay.duration << ','
                  << cost.interpreter.times.size() << ',' << cost.interpreter.duration << '\n';
    }
}

// A counter pair covers a whole encoder, including possible waits and overlaps.
// Rank observed intervals, but do not assign the duration to its first bound PSO.
struct OperationCost {
    Summary intervals;
    Time key = 0;
    Time batch = 0;
    unsigned flags = 0;

    void sample(const Event& e, Time ambient) {
        key = e.cpu;
        flags = e.detail;
        batch = ambient;
        intervals.times.push_back(e.value);
        intervals.duration += e.value;
    }

    void print() {
        auto& times = intervals.times;
        std::sort(times.begin(), times.end());
        const auto count = times.size();
        std::cout << batch << ',' << key << ',' << (flags & 1U) << ',' << (flags >> 1U) << ','
                  << count << ',' << intervals.duration / count << ',' << times[count / 2] << ','
                  << times[count * 95 / 100] << ',' << times.back() << '\n';
    }
};

void operations(const Trace& capture) {
    std::map<Time, Time> ambient;
    for (const auto& e : capture.events) {
        if (e.phase == MpCommands && e.detail == 24) {
            ambient[e.id] = e.value;
        }
    }
    std::map<std::array<Time, 3>, OperationCost> grouped;
    for (const auto& e : capture.events) {
        if (e.phase == MpOperation && e.value != 0) {
            const Time batch = ambient[e.id];
            grouped[{batch, e.cpu, e.detail}].sample(e, batch);
        }
    }
    std::vector<OperationCost*> ranked;
    ranked.reserve(grouped.size());
    for (auto& item : grouped) {
        ranked.push_back(&item.second);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto* a, const auto* b) {
        return a->intervals.duration > b->intervals.duration;
    });
    std::cout << "ambient_count,encoder_key,render,binds,samples,mean_ns,p50_ns,p95_ns,max_ns\n";
    for (auto* cost : ranked) {
        cost->print();
    }
    std::cerr
        << "Run-local encoder groups; timings may overlap. Ambient count 5=A, 3=B in combat.\n";
}

void plans(const Trace& capture) {
    std::map<Time, Event> scores;
    for (const auto& e : capture.events) {
        if (e.phase == MpTileScore) {
            scores[e.id] = e;
        }
    }
    std::cout << "context,pairs,promoted,baseline_ns,optimized_ns,estimated_gain_ns\n";
    for (const auto& [key, e] : scores) {
        std::cout << key << ',' << (e.detail & 0x7fffffffU) << ',' << (e.detail >> 31U) << ','
                  << e.cpu << ',' << e.value << ',';
        if (e.cpu && e.value) {
            std::cout << static_cast<double>(e.cpu) - static_cast<double>(e.value);
        }
        std::cout << '\n';
    }
}

struct DispatchRow {
    Time key = 0, duration = 0, grid = 0, z = 0, threads = 0, encoder = 0, packet = 0, pipe = 0,
         args = 0, barriers = 0;
    unsigned mask = 0;
    void add(const Event& e) {
        switch (e.phase) {
        case MpDispatch:
            key = e.cpu;
            duration = e.value;
            mask |= 1U;
            break;
        case MpGrid:
            grid = e.cpu;
            z = e.value & 0xffffffffU;
            mask |= 2U;
            break;
        case MpBinding:
            encoder = e.cpu;
            packet = e.value;
            mask |= 4U;
            break;
        case MpPipeline:
            pipe = e.cpu;
            args = e.value;
            mask |= 8U;
            break;
        case MpDependency:
            threads = e.value;
            barriers = e.cpu;
            mask |= 16U;
            break;
        default:
            break;
        }
    }
    void print(Time serial, Time ordinal, Time ambient, int wave) const {
        constexpr Time low = 0xffffffffU;
        std::cout << serial << ',' << ambient << ',' << (encoder & low) << ',' << ordinal << ','
                  << key << ',' << pipe << ',' << duration << ',' << (grid & low) << ','
                  << (grid >> 32U) << ',' << z << ',' << (threads & 2047U) << ','
                  << ((threads >> 11U) & 2047U) << ',' << (threads >> 22U) << ','
                  << (encoder >> 32U) << ',' << (packet & low) << ',' << (packet >> 32U) << ','
                  << args << ',' << barriers << ',' << (mask == 31) << ',' << wave << '\n';
    }
};

void dispatches(const Trace& capture) {
    std::map<std::pair<Time, Time>, DispatchRow> rows;
    std::map<Time, Time> ambient;
    std::map<Time, int> wave;
    Time incomplete = 0;
    for (const auto& e : capture.events) {
        if (e.phase == MpCommands) {
            ambient[e.id] = e.value;
        } else if (e.phase == MpWave) {
            wave[e.id] = static_cast<int>(e.detail);
        } else if (e.phase == MpFlight) {
            incomplete += e.detail != 0;
        } else {
            rows[{e.id, e.detail}].add(e);
        }
    }
    std::cout << "serial,ambient,encoder,ordinal,dxil_fnv,pipeline,progress_ns,gx,gy,gz,tx,ty,tz,"
                 "flags,packet,record,arg_bytes,barriers,complete,submission_wave_arm\n";
    for (const auto& [id, row] : rows) {
        row.print(id.first,
                  id.second,
                  ambient[id.first],
                  wave.contains(id.first) ? wave.at(id.first) : -1);
    }
    std::cerr << "flight warnings=" << incomplete
              << "; 0 ns=invalid, flags 4=unknown grid. Precise markers perturb overlap.\n";
}

// The next interval, including the serial and precommit, must be chosen by GPU
// time, not feedback order. All span columns are clipped unions, never sums.
struct GapIndex {
    std::array<std::vector<Event>, MpCount> spans;
    std::vector<Event> device;
    explicit GapIndex(const Trace& capture) {
        for (const auto& e : capture.events) {
            if (gpu(e)) {
                device.push_back(e);
            } else {
                spans[e.phase].push_back(e);
            }
        }
        std::ranges::sort(device, {}, &Event::start);
        for (auto& list : spans) {
            std::ranges::sort(list, {}, &Event::start);
        }
    }
    const Event* previous(MartiniPhase p, Time t) const {
        const auto& list = spans[p];
        auto it = std::ranges::upper_bound(list, t, {}, &Event::start);
        return it == list.begin() ? nullptr : &*--it;
    }
    Time next(MartiniPhase p, Time t, bool frame = false) const {
        const auto& list = spans[p];
        auto it = std::ranges::lower_bound(list, t, {}, &Event::start);
        if (it == list.end()) {
            return 0;
        }
        return frame ? it->id : it->start;
    }
    // These are serialized lanes. For overlapping workers keep the maximum
    // observed span as a look-back so no interval crossing the gap is lost.
    std::array<Time, MpCount> longest{};
    void bounds() {
        for (const auto& list : spans) {
            for (const auto& e : list) {
                longest[e.phase] = std::max(longest[e.phase], e.end - e.start);
            }
        }
    }
    Time covered(MartiniPhase p, Time a, Time b) const {
        const auto& list = spans[p];
        auto it = std::ranges::lower_bound(list, a - std::min(a, longest[p]), {}, &Event::start);
        Coverage result;
        for (; it != list.end() && it->start < b; ++it) {
            if (it->end > a) {
                result.add(std::max(a, it->start), std::min(it->end, b));
            }
        }
        return result.total;
    }
    void samples(Time a, Time b) const {
        std::array<unsigned, 3> count{};
        std::array<unsigned, 3> waiting{};
        const auto& list = spans[MpThread];
        auto it = std::ranges::lower_bound(list, a, {}, &Event::start);
        for (; it != list.end() && it->start < b; ++it) {
            auto role = it->detail >> 8U;
            if (role < 3) {
                ++count[role];
                waiting[role] += (it->detail & 255U) == 3;
            }
        }
        std::cout << ',' << count[1] << ',' << waiting[1] << ',' << count[2] << ',' << waiting[2];
    }
    void fault_rate(Time a, Time b) const {
        const auto* before = previous(MpProcess, a);
        const auto& list = spans[MpProcess];
        const auto after = std::ranges::lower_bound(list, b, {}, &Event::start);
        if (!before || after == list.end() || after->start <= before->start ||
            after->value < before->value || after->id < before->id) {
            std::cout << ",,,";
            return;
        }
        const auto duration = ms(after->start - before->start);
        std::cout << ',' << duration << ','
                  << static_cast<double>(after->value - before->value) * 1000 / duration << ','
                  << static_cast<double>(after->id - before->id) * 1000 / duration;
    }
    void sampled_state(Time a, Time b) const {
        const auto* cache = previous(MpCache, a);
        if (cache) {
            std::cout << ',' << cache->value << ',' << cache->detail;
        } else {
            std::cout << ",,";
        }
        const auto& list = spans[MpPc];
        auto it = std::ranges::lower_bound(list, a, {}, &Event::start);
        std::array<Time, 3> pc{};
        for (; it != list.end() && it->start < b; ++it) {
            const auto role = it->detail >> 8U;
            if (role < pc.size() && !pc[role]) {
                pc[role] = it->value;
            }
        }
        std::cout << ',' << pc[1] << ',' << pc[2];
    }
    void print(Time a, const Event& e) const {
        const auto b = e.start;
        const auto enqueue = next(MpEnqueue, a);
        const auto* memory = previous(MpFootprint, a);
        std::cout << next(MpFrame, a, true) << ',' << a << ',' << b << ',' << ms(b - a) << ','
                  << names[e.phase] << ',' << e.id << ',' << ms(std::clamp(e.value, a, b) - a)
                  << ',';
        if (enqueue && enqueue < b) {
            std::cout << ms(enqueue - a);
        }
        for (auto p : {MpIdle, MpEncode, MpExecute, MpGovernor, MpEviction}) {
            std::cout << ',' << ms(covered(p, a, b));
        }
        samples(a, b);
        if (memory) {
            std::cout << ',' << memory->id << ',' << memory->cpu << ',' << memory->detail;
        } else {
            std::cout << ",,,";
        }
        fault_rate(a, b);
        sampled_state(a, b);
        std::cout << '\n';
    }
};

void gaps(const Trace& capture) {
    GapIndex index(capture);
    index.bounds();
    std::cout << "frame,start_ns,end_ns,gap_ms,next_phase,next_id,precommit_ms,enqueue_ms,idle_ms,"
                 "encode_ms,execute_ms,governor_ms,eviction_ms,producer_samples,producer_waiting,"
                 "worker_samples,worker_waiting,footprint_bytes,compressed_bytes,pressure,"
                 "fault_window_ms,minor_faults_per_s,major_faults_per_s,cache_bytes,cache_level,"
                 "first_producer_pc,first_worker_pc\n";
    Time end = 0;
    for (const auto& e : index.device) {
        if (end && e.start > end) {
            index.print(end, e);
        }
        end = std::max(end, e.end);
    }
}

void raw(const Trace& capture) {
    std::cout << "phase,start_ns,end_ns,cpu_ns_or_counter,thread_or_counter,id,value,detail\n";
    for (const auto& e : capture.events) {
        std::cout << names[e.phase] << ',' << e.start << ',' << e.end << ',' << e.cpu << ','
                  << e.thread << ',' << e.id << ',' << e.value << ',' << e.detail << '\n';
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string_view report = argc == 3 ? argv[2] : "";
    using Report = void (*)(const Trace&);
    const std::map<std::string_view, Report> reports{{"--events", raw},
                                                     {"--layouts", layouts},
                                                     {"--operations", operations},
                                                     {"--plans", plans},
                                                     {"--gaps", gaps},
                                                     {"--dispatches", dispatches}};
    if (argc < 2 || argc > 3 || (argc == 3 && !reports.contains(report))) {
        throw std::runtime_error("usage: .build/analyze TRACE "
                                 "[--gaps|--dispatches|--events|--layouts|--operations|--plans]");
    }
    Trace capture;
    capture.selection = report;
    capture.read(argv[1]);
    if (!report.empty()) {
        reports.at(report)(capture);
        return 0;
    }
    std::sort(capture.events.begin(), capture.events.end(), [](const Event& a, const Event& b) {
        return a.start < b.start;
    });
    Analysis analysis;
    analysis.index(capture.events);
    analysis.measure(capture.events);
    analysis.print(capture.lost == 0);
    return analysis.windows.empty() ? 2 : 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
