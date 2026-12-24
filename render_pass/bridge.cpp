#include "bridge.h"

#include "compiler.h"
#include "profiler/profiler.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>

namespace {

bool enabled(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "1") == 0;
}

martini::Encoders copy_handlers(const martini_encode* handlers) noexcept {
    static_assert(martini::kind_count == MARTINI_KIND_COUNT);
    martini::Encoders result{};
    std::copy_n(handlers, result.size(), result.begin());
    return result;
}

std::uint64_t now_ns() noexcept {
    return martini_clock();
}

struct Timing {
    std::uint64_t samples = 0;
    std::uint64_t ns = 0;
    std::uint64_t commands = 0;

    void record(std::uint64_t start, std::uint16_t count) noexcept {
        ns += now_ns() - start;
        commands += count;
        ++samples;
    }
};

struct Diagnostics {
    // Avoid always sampling the same position in a repeating sequence of passes.
    std::uint32_t random = 1;
    Timing replay;
    Timing probe;
    Timing fallback;
    std::uint16_t pending_commands = 0;

    void record(std::uint64_t start, const martini::Segment& result) noexcept {
        (result.replayed ? replay : probe).record(start, result.commands);
        // WinMac finishes this sample before the next probe on the same lane.
        pending_commands = result.commands;
    }

    bool sample() noexcept {
        random ^= random << 13U;
        random ^= random >> 17U;
        random ^= random << 5U;
        return (random & 255U) == 0;
    }

    void report(const martini::PassStats& stats) const noexcept {
        std::fprintf(
            stderr,
            "martini: passes=%" PRIu64 " attempts=%" PRIu64 " eligible=%" PRIu64
            " rejected=%" PRIu64 " no_draw=%" PRIu64 " cold=%" PRIu64 " saturated=%" PRIu64
            " unavailable=%" PRIu64 " evictions=%" PRIu64 " compiled=%" PRIu64 " failures=%" PRIu64
            " compile_us=%" PRIu64 " replays=%" PRIu64 " partial_replays=%" PRIu64
            " prediction_hits=%" PRIu64 " length_hits=%" PRIu64 " prediction_misses=%" PRIu64
            " guard_failures=%" PRIu64 " commands=%" PRIu64 " fallback_commands=%" PRIu64
            " comparisons=%" PRIu64 " elided=%" PRIu64 " replay_samples=%" PRIu64
            " replay_ns=%" PRIu64 " replay_sample_commands=%" PRIu64 " probe_samples=%" PRIu64
            " probe_ns=%" PRIu64 " probe_sample_commands=%" PRIu64 " fallback_samples=%" PRIu64
            " fallback_ns=%" PRIu64 " fallback_sample_commands=%" PRIu64 "\n",
            stats.passes,
            stats.attempts,
            stats.attempts - stats.rejected,
            stats.rejected,
            stats.no_draw,
            stats.cold,
            stats.saturated,
            stats.unavailable,
            stats.evictions,
            stats.compiled,
            stats.failures,
            stats.compile_us,
            stats.replays,
            stats.partial_replays,
            stats.prediction_hits,
            stats.length_hits,
            stats.prediction_misses,
            stats.guard_failures,
            stats.commands,
            stats.fallback_commands,
            stats.comparisons,
            stats.elided,
            replay.samples,
            replay.ns,
            replay.commands,
            probe.samples,
            probe.ns,
            probe.commands,
            fallback.samples,
            fallback.ns,
            fallback.commands);
    }
};

} // namespace

struct MartiniLane {
    martini::PassCompiler compiler;
    bool logging = enabled("MARTINI_JIT_STATS");
    bool tracing = martini_tracing();
    uint64_t sampled_layout = 0;
    bool holdout = false;
    unsigned interval = 0;
    bool first_replay = true;
    Diagnostics diagnostics{};

    void report_if_due(bool replayed) noexcept {
        if (++interval % 4096 == 0 || (first_replay && replayed)) {
            diagnostics.report(compiler.stats());
            first_replay = first_replay && !replayed;
        }
    }

    void record_sample(uint64_t start, const martini::Segment& result) noexcept {
        const auto end = martini_clock();
        diagnostics.record(start, result);
        if (tracing) {
            sampled_layout = result.fingerprint;
            martini_event({start,
                           end,
                           0,
                           0,
                           result.fingerprint,
                           result.commands,
                           result.replayed ? MpReplay : MpProbe,
                           0});
        }
    }

    // Randomized interpreter holdout, separate from ordinary cold misses. Compare
    // only matching fingerprints. Never run either set of callbacks twice.
    MartiniRun control(std::span<const martini::Word> body, martini::Entry entry) noexcept {
        const auto result = compiler.inspect(body, entry);
        holdout = true;
        sampled_layout = result.fingerprint;
        diagnostics.pending_commands = result.commands;
        return {result.words, 0, result.more, result.words ? martini_clock() : 0};
    }

    MartiniRun
    attempt(std::span<const martini::Word> body, void* context, martini::Entry entry) noexcept {
        const bool sample = (logging || tracing) && diagnostics.sample();
        if (sample && tracing && entry != martini::Entry::Whole && (diagnostics.random & 256U)) {
            return control(body, entry);
        }
        holdout = false;
        const auto start = sample ? martini_clock() : 0;
        const auto result = compiler.try_segment(body, context, entry);
        if (sample) {
            record_sample(start, result);
        }
        if (logging) {
            report_if_due(result.replayed);
        }
        // Time only validated interpreter work. Exclude the JIT probe, printing,
        // the boundary itself and any continuation on the far side of the boundary.
        const bool fallback = sample && !result.replayed && result.words != 0;
        return {result.words, result.replayed, result.more, fallback ? now_ns() : 0};
    }
};

MartiniLane* martini_init(const martini_encode handlers[MARTINI_KIND_COUNT]) noexcept try {
    martini_profile_init();
    if (handlers == nullptr || !enabled("MARTINI_JIT")) {
        return nullptr;
    }
    static MartiniLane lane{martini::PassCompiler(copy_handlers(handlers))};
    std::fputs("martini: Metal 4 render-pass JIT enabled\n", stderr);
    return &lane;
} catch (...) {
    std::fputs("martini: initialization failed; using WinMac interpreter\n", stderr);
    return nullptr;
}

int martini_submission(MartiniLane* lane) noexcept {
    const auto block = martini_block();
    if (lane == nullptr || block.mode == MpInterpreter) {
        return 0;
    }
    lane->compiler.realtime(block.mode == MpFrozen);
    if (lane->tracing) {
        const auto stats = lane->compiler.stats();
        martini_event({0, 0, stats.no_draw, 0, stats.attempts, stats.replays, MpJit, block.mode});
    }
    return 1;
}

std::size_t martini_try_encode(MartiniLane* lane,
                               const std::uint64_t* body,
                               std::size_t words,
                               void* context) noexcept {
    if (lane == nullptr || body == nullptr) {
        return 0;
    }
    const auto run = lane->attempt({body, words}, context, martini::Entry::Whole);
    return run.replayed != 0 ? run.words : 0;
}

MartiniRun martini_try_segment(MartiniLane* lane,
                               const uint64_t* body,
                               size_t words,
                               void* context,
                               MartiniEntry entry) noexcept {
    if (lane == nullptr || body == nullptr) {
        return {};
    }
    auto mode = martini::Entry::Begin;
    if (entry != MartiniBegin) {
        mode = entry == MartiniBound ? martini::Entry::Bound : martini::Entry::Resume;
    }
    return lane->attempt({body, words}, context, mode);
}

void martini_finish_fallback(MartiniLane* lane, uint64_t start_ns) noexcept {
    if (lane == nullptr || start_ns == 0) {
        return;
    }
    const auto end = martini_clock();
    if (!lane->holdout) {
        lane->diagnostics.fallback.record(start_ns, lane->diagnostics.pending_commands);
    }
    if (lane->tracing) {
        martini_event({start_ns,
                       end,
                       0,
                       0,
                       lane->sampled_layout,
                       lane->diagnostics.pending_commands,
                       MpFallback,
                       lane->holdout ? 1U : 0U});
    }
}
