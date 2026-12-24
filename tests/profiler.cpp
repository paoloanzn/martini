#include "profiler/profiler.h"

#include "render_pass/bridge.h"
#include "render_pass/compiler.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {
using martini::Word;
using martini::profile::schedule;
using martini::profile::second;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

void blocks() {
    require(schedule(10 * second, true, false).exclude, "warmup");
    require(schedule(12 * second, true, false).exclude, "transition");
    const auto first = schedule(13 * second, true, false);
    require(!first.exclude && first.mode == MpInterpreter, "interpreter block");
    require(schedule(21 * second, true, false).mode == MpFrozen, "frozen block");
    require(schedule(29 * second, true, false).mode == MpAdaptive, "adaptive block");
    require(schedule(50 * second, false, true).mode == MpFrozen, "fixed freeze");
    require(schedule(0, false, false).mode == MpAdaptive, "fixed adaptive");
}

void pressure() {
    martini::profile::Pressure p;
    require(!p.update(0, 0, 0, 0), "unknown VM state");
    require(p.update(second, 1, 960, 1000) == 1, "footprint");
    require(p.update(second, 2, 1100, 1000) == 2, "warning plus high footprint");
    require(p.update(10 * second, 1, 500, 1000) == 2, "cache hysteresis");
    require(p.update(16 * second, 1, 500, 1000) == 1, "paced recovery");
    require(!p.update(31 * second, 1, 500, 1000), "normal cache budget");
    require(p.update(32 * second, 4, 0, 0) == 2, "critical VM");
}

void filter() {
    constexpr std::array<Word, 7> long_run{
        0x10007, 0x10007, 0x10007, 0x10007, 0x10007, 0x1000e, 0x10006};
    require(martini_worth_probe(long_run.data(), long_run.size()) != 0, "long candidate");
    for (unsigned n = 0; n < 7; ++n) {
        require(martini_worth_probe(long_run.data(), n) == 0, "truncated candidate");
    }
    for (const Word boundary : {2U, 6U, 19U, 21U}) {
        auto split = long_run;
        split[4] = boundary + 65536;
        require(martini_worth_probe(split.data(), split.size()) == 0, "short boundary");
    }
}

void noop(void*, const Word*) noexcept {}

void freeze_cache() {
    martini::Encoders table{};
    table.fill(noop);
    martini::PassCompiler compiler(table);
    constexpr std::array<Word, 10> packet{0x30007, 1, 0, 0x6000e, 3, 0, 3, 1, 0, 0x10006};
    compiler.realtime(true);
    for (int i = 0; i < 200; ++i) {
        require(compiler.try_encode(packet, nullptr) == 0, "cold frozen replay");
    }
    compiler.finish_compilation();
    require(compiler.stats().compiled == 0, "frozen cache admitted new work");
    compiler.realtime(false);
    for (int i = 0; i < 64; ++i) {
        require(compiler.try_encode(packet, nullptr) == 0, "premature admission");
    }
    compiler.finish_compilation();
    compiler.realtime(true);
    const auto sample = compiler.inspect(packet, martini::Entry::Begin);
    require(!sample.replayed && sample.words == 9 && compiler.stats().replays == 0,
            "diagnostic holdout executed callbacks");
    const auto replay = compiler.try_segment(packet, nullptr, martini::Entry::Begin);
    require(replay.replayed && replay.words == 9 && replay.fingerprint == sample.fingerprint,
            "frozen cache lost resident");
}

void paired_samples() {
    martini::Encoders table{};
    table.fill(noop);
    auto* lane = martini_init(table.data());
    require(martini_submission(lane) != 0, "missing adaptive lane");
    constexpr std::array<Word, 10> packet{0x30007, 1, 0, 0x6000e, 3, 0, 3, 1, 0, 0x10006};
    unsigned samples = 0;
    for (unsigned i = 0; i < 30000; ++i) {
        auto run = martini_try_segment(lane, packet.data(), packet.size(), nullptr, MartiniBegin);
        if (run.fallback_start_ns) {
            martini_finish_fallback(lane, run.fallback_start_ns);
            ++samples;
        }
    }
    require(samples != 0, "no sampled controls");
}

void guest() {
    for (unsigned n = 0; n < 100; ++n) {
        std::array<Word, 6> request{0x4d505201, MpExecute, n, 2, 0, 0};
        martini_rust(request.data());
        require(request[4] != 0, "missing guest clock");
        martini_rust(request.data());
    }
}

void overlap() {
    // Feed the analyzer overlapping command buffers, nested spans and a merged batch.
    const auto base = martini_clock() + second;
    const auto emit = [base](MartiniPhase phase, Word start, Word end, Word id) {
        martini_event({base + start * 1000000, base + end * 1000000, 0, 0, id, 0, phase, 0});
    };
    emit(MpFrame, 0, 0, 1);
    emit(MpEnqueue, 0, 0, 5);
    emit(MpEnqueue, 1, 1, 6);
    emit(MpBatch, 2, 5, 6);
    emit(MpSubmit, 0, 5, 1);
    emit(MpGpuReal, 20, 30, 1);
    emit(MpGpu, 5, 25, 1);
    emit(MpGpu, 33, 34, 2);
    emit(MpEnqueue, 31, 31, 7);
    emit(MpFrame, 40, 40, 2);
    martini_event({0, 0, 123, 0, 1, 125000, MpOperation, 4});
    martini_event({0, 0, 456, 0, 1, 7, MpWave, 1});
    martini_event({0, 0, 456, 0, 1, 1234, MpDispatch, 0});
    martini_event({0, 0, 0, 0, 1, 3, MpCommands, 24});
    martini_event({0, 0, 2100000, 0, 19, 2000000, MpTileScore, 0x80000008U});
}
} // namespace

int main() {
    blocks();
    pressure();
    filter();
    martini_profile_init();
    require(martini_tracing(), "trace not open");
    freeze_cache();
    paired_samples();
    std::array threads{
        std::thread(guest), std::thread(guest), std::thread(guest), std::thread(guest)};
    for (auto& thread : threads) {
        thread.join();
    }
    std::array<Word, 6> memory{0x4d505202, 123, 600, 700, 400, 0};
    martini_rust(memory.data());
    require(memory[5] <= 2, "memory level");
    std::array<Word, 6> worker{0x4d505201, MpIdle, 0, 0, 0, 0};
    martini_rust(worker.data());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    martini_rust(worker.data());
    overlap();
    std::puts("PASS: treatment blocks, filtering, freeze, multi-thread trace and Rust ABI");
}
