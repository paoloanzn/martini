#include "tile_graph/model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
using martini::tile::Model;
using Time = std::uint64_t;
constexpr Time base = 1'000'000;
constexpr Time fast = 800'000;
constexpr Time slow = 1'200'000;
constexpr std::size_t memory_limit = 1'000'000;
static_assert(sizeof(Model) < memory_limit);

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

void warm(Model& model, Time key = 0, Time cost = base) {
    for (unsigned i = 0; i < 4; ++i) {
        const auto d = model.select(key, true);
        require(!d.optimized && model.complete(d.ticket, cost), "baseline warmup");
    }
}

void observe() {
    Model model;
    require(!model.complete(0, base), "no-ticket feedback");
    require(!model.complete(42, base), "unknown ticket");
    const auto bad = model.select(0, false);
    require(!model.complete(bad.ticket, 0), "invalid sample");
    require(!model.complete(bad.ticket, base), "invalid sample consumed");
    require(model.estimate(0).baseline_ns == 0, "invalid sample changed estimate");
    for (unsigned i = 0; i < 100; ++i) {
        const auto d = model.select(0, false);
        require(!d.optimized && model.complete(d.ticket, base), "observation only");
        require(!model.complete(d.ticket, slow), "duplicate feedback");
    }
    const auto e = model.estimate(0);
    require(e.baseline_ns == base && e.optimized_ns == 0, "observation costs");
    require(e.pairs == 0 && !e.promoted, "observation promoted");
}

bool pair(Model& model, Time optimized, Time baseline = base) {
    const auto a = model.select(0, true);
    const auto b = model.select(0, true);
    require(a.optimized != b.optimized, "not an adjacent pair");
    const auto before = model.estimate(0);
    require(model.complete(b.ticket, b.optimized ? optimized : baseline), "second arm");
    require(!model.complete(b.ticket, slow), "duplicate arm");
    require(model.estimate(0).pairs == before.pairs, "half pair counted");
    require(model.estimate(0).promoted == before.promoted, "premature decision");
    require(model.complete(a.ticket, a.optimized ? optimized : baseline), "first arm");
    require(model.estimate(0).pairs == before.pairs + 1, "pair not counted once");
    return a.optimized;
}

void promote(Model& model) {
    unsigned first = 0;
    for (unsigned i = 0; i < 8; ++i) {
        require(!model.estimate(0).promoted, "early promotion");
        if (pair(model, fast)) {
            ++first;
        }
    }
    require(first > 0 && first < 8, "trial order never varied");
    const auto e = model.estimate(0);
    require(e.promoted && e.baseline_ns == base, "promotion");
    require(e.optimized_ns >= fast && e.optimized_ns < base, "smoothed optimized estimate");
}

void incumbent(Model& model, unsigned count, bool optimized) {
    for (unsigned i = 0; i < count; ++i) {
        const auto d = model.select(0, true);
        require(d.ticket == 0 && d.optimized == optimized, "unexpected incumbent");
    }
}

void rollback() {
    Model model;
    warm(model);
    promote(model);
    const auto d = model.select(0, false);
    require(!d.optimized && model.complete(d.ticket, base), "forced baseline after promotion");
    incumbent(model, 12, true);
    pair(model, slow);
    require(model.estimate(0).promoted, "one miss rolled back");
    pair(model, fast);
    incumbent(model, 12, true);
    pair(model, slow);
    pair(model, slow);
    require(!model.estimate(0).promoted, "regression not rolled back");
    incumbent(model, 32, false);
    promote(model);
}

void reject_small(Time baseline, Time optimized) {
    Model model;
    warm(model, 0, baseline);
    pair(model, optimized, baseline);
    pair(model, optimized, baseline);
    incumbent(model, 32, false);
    require(!model.estimate(0).promoted, "insufficient benefit");
}

void noise() {
    reject_small(base, base);
    reject_small(base, slow);
    reject_small(base, base - 20'000);
    reject_small(100'000, 90'000);
    Model model;
    warm(model);
    for (unsigned i = 0; i < 7; ++i) {
        pair(model, fast);
    }
    pair(model, 1'600'000); // Seven wins and positive mean, but too much variance.
    require(!model.estimate(0).promoted, "noisy gain");
    incumbent(model, 32, false);
}

void lost_feedback() {
    Model model;
    warm(model);
    const auto a = model.select(0, true);
    const auto b = model.select(0, true);
    require(model.complete(a.ticket, base), "first arm before timeout");
    incumbent(model, 14, false);
    incumbent(model, 32, false);
    const auto c = model.select(0, true);
    const auto d = model.select(0, true);
    require(!model.complete(b.ticket, slow), "expired arm joined a later trial");
    require(!model.complete(c.ticket, 0), "zero trial time");
    require(!model.complete(d.ticket, base), "aborted trial accepted sibling");
    require(model.estimate(0).pairs == 0, "lost half pair counted");
    incumbent(model, 32, false);
    promote(model);
}

struct Feedback {
    Time ticket;
    Time elapsed;
};

using Timeline = std::array<std::array<Feedback, 8>, 68>;

void submit(Model& model, Timeline& due, std::size_t frame) {
    for (std::size_t key = 0; key < 4; ++key) {
        const auto d = model.select(key, true);
        const Time alternative = key % 2 == 0 ? fast : slow;
        const Time cost = d.optimized ? alternative : base;
        if (cost == fast) {
            due[frame + 1][key] = {d.ticket, cost};
        } else {
            due[frame + 4][key + 4] = {d.ticket, cost};
        }
    }
}

// Four recurrent workloads per frame. Fast arms overtake slow arms on the same key.
void delayed() {
    Model model;
    Timeline due{};
    for (std::size_t frame = 0; frame < due.size(); ++frame) {
        if (frame < 64) {
            submit(model, due, frame);
        }
        for (const auto& event : due[frame]) {
            if (event.ticket != 0) {
                require(model.complete(event.ticket, event.elapsed), "delayed callback");
            }
        }
    }
    constexpr std::array expected{fast, slow, fast, slow};
    for (std::size_t key = 0; key < expected.size(); ++key) {
        const auto e = model.estimate(key);
        require(e.promoted == (expected[key] == fast), "delayed learning");
        require(e.optimized_ns == expected[key], "cross-key attribution");
    }
}

void bounded() {
    Model model;
    const auto stale = model.select(0, false);
    for (Time key = 1; key <= 2048; ++key) {
        model.select(key, false);
    }
    const auto fresh = model.select(0, false);
    require(!model.complete(stale.ticket, slow), "eviction and readmission");
    require(model.complete(fresh.ticket, base), "readmitted key");
    const auto old = model.select(0, false);
    for (unsigned i = 1; i < 4096; ++i) {
        model.select(1, false);
    }
    constexpr Time maximum = std::numeric_limits<Time>::max();
    const auto current = model.select(maximum, false);
    require(!model.complete(old.ticket, fast), "overwritten ticket");
    require(model.complete(current.ticket, maximum), "ring reuse");
    require(model.estimate(maximum).baseline_ns == maximum, "maximum key and cost");
}
} // namespace

int main() {
    observe();
    rollback();
    noise();
    lost_feedback();
    delayed();
    bounded();
    std::printf("PASS: paired learner, delays, rollback, eviction (%zu bytes)\n", sizeof(Model));
}
