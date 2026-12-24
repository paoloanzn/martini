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
#include <vector>

namespace {
using Event = MartiniEvent;
using Time = std::uint64_t;
constexpr std::array names{"header",        "execute",        "descriptor_sync",
                           "shadow",        "dirty_bitmap",   "full_refresh",
                           "dirty_scan",    "convert_join",   "new_refresh",
                           "late_patches",  "resolve",        "enqueue",
                           "batch",         "flush_wait",     "depth_wait",
                           "queue_empty",   "pump",           "list_close",
                           "fence_wait",    "detile_worker",  "rust_present",
                           "staging",       "allocate",       "frame_tick",
                           "queue_present", "record_sample",  "submit",
                           "submit_lock",   "prepare",        "ring_wait",
                           "encode",        "residency_lock", "residency",
                           "commit",        "drawable",       "present",
                           "frame",         "gpu_submit",     "gpu_mid",
                           "gpu_fx",        "gpu_generated",  "gpu_real",
                           "invalid_gpu",   "encoder",        "compile",
                           "replay_sample", "probe_sample",   "fallback_sample",
                           "jit",           "opcode",         "filtered",
                           "system",        "process",        "swap",
                           "calibration",   "health",         "end"};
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
        events.push_back(e);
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
            std::cout << ',' << names[phase] << "_ms";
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
    if (argc < 2 || argc > 3 ||
        (!report.empty() && report != "--events" && report != "--layouts")) {
        throw std::runtime_error("usage: .build/analyze TRACE [--events|--layouts]");
    }
    Trace capture;
    capture.read(argv[1]);
    if (report == "--layouts") {
        layouts(capture);
        return 0;
    }
    if (report == "--events") {
        raw(capture);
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
