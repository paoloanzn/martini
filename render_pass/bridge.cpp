#include "bridge.h"

#include "compiler.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

void report(const martini::PassStats& stats) noexcept {
    std::fprintf(stderr,
                 "martini: passes=%" PRIu64 " eligible=%" PRIu64 " rejected=%" PRIu64
                 " cold=%" PRIu64 " saturated=%" PRIu64 " unavailable=%" PRIu64 " compiled=%" PRIu64
                 " failures=%" PRIu64 " compile_us=%" PRIu64 " replays=%" PRIu64
                 " prediction_misses=%" PRIu64 " commands=%" PRIu64 " elided=%" PRIu64 "\n",
                 stats.attempts,
                 stats.attempts - stats.rejected,
                 stats.rejected,
                 stats.cold,
                 stats.saturated,
                 stats.unavailable,
                 stats.compiled,
                 stats.failures,
                 stats.compile_us,
                 stats.replays,
                 stats.prediction_misses,
                 stats.commands,
                 stats.elided);
}

} // namespace

struct MartiniLane {
    martini::PassCompiler compiler;
    bool logging = enabled("MARTINI_JIT_STATS");
    unsigned interval = 0;
    bool first_replay = true;
};

MartiniLane* martini_init(const martini_encode handlers[MARTINI_KIND_COUNT]) noexcept try {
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

std::size_t martini_try_encode(MartiniLane* lane,
                               const std::uint64_t* body,
                               std::size_t words,
                               void* context) noexcept {
    if (lane == nullptr || body == nullptr) {
        return 0;
    }
    const auto consumed = lane->compiler.try_encode({body, words}, context);
    if (!lane->logging) {
        return consumed;
    }
    if (++lane->interval % 4096 == 0 || (lane->first_replay && consumed != 0)) {
        report(lane->compiler.stats());
        lane->first_replay = lane->first_replay && consumed == 0;
    }
    return consumed;
}
