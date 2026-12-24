#include "compiler.h"

#include "model.h"
#include "profiler/profiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string_view>

namespace {
using Word = std::uint64_t;
using Stream = std::span<const Word>;
using martini::tile::Estimate;
using martini::tile::Model;

thread_local uint32_t reasons = 0;

// A streaming graph: retain only the last observable resource version. Unknown nodes
// observe everything, so a version never lives past them. Edges keep offsets, not handles.
enum Opcode : std::uint8_t {
    Opaque = 0,
    Dispatch = 1,
    Barrier = 2,
    Pass = 5,
    EndPass = 6,
    Pipeline = 7,
    Mesh = 16,
    Geometry = 19,
    Indirect = 21,
    Vertices = 22,
    Ambient = 24,
    Temporal = 28,
    Drain = 42,
    Wire = 45
};
constexpr Word packet(Opcode kind, Word length) {
    return kind | (length << 16U);
}

struct Version {
    Word offset;
    Opcode producer;
    unsigned barriers;
};

// A load reads the prior version, a full clear kills it. Never infer a full overwrite
// from a draw, or from the absence of an explicit binding in a bindless command list.
bool discards(Stream before, Stream after, std::size_t channel) {
    const auto i = channel * 5;
    const auto resource = before[i];
    if (!resource || before[i + 1] != 0 || before[i + 2] > 2) {
        return false;
    }
    return after[i] == resource && after[i + 1] == 0 && after[i + 2] == 1;
}

std::uint32_t dead_colors(Stream before, Stream after) {
    if (before[50] != 1 || before[51] != 1 ||
        !std::equal(before.begin() + 48, before.begin() + 52, after.begin() + 48)) {
        return 0;
    }
    std::uint32_t mask = 0;
    for (unsigned i = 0; i < 8; ++i) {
        if (discards(before, after, i)) {
            mask |= 1U << i;
        }
    }
    return mask;
}

bool distinct_inputs(Stream t, Stream w) {
    std::array resources{t[1], t[2], t[5], w[0], w[1]};
    std::sort(resources.begin(), resources.end());
    return resources.front() &&
           std::adjacent_find(resources.begin(), resources.end()) == resources.end();
}

// Wire reads only its own destination pixel. Its other inputs can be arbitrary
// neighborhoods, but may not alias the output. The live guard checks physical storage.
bool pixel_local(Stream t, Stream w) {
    return t[0] && t[5] == w[2] && t[7] == w[3] && w[9] && distinct_inputs(t, w);
}

struct Work {
    Word passes = 0, dispatches = 0, indirect = 0, ambient = 0;
    Word largest = 0, shape = 0;

    void count(Word kind, Stream op) {
        passes += kind == Pass;
        dispatches += kind == Dispatch;
        indirect += kind == Indirect;
        ambient += kind == Ambient;
        // Coarse dynamic context: dominant direct dispatch operands, excluding PSO
        // pointers, and workload buckets. Indirect records are not thread counts.
        if (kind == Dispatch && op.size() == 12) {
            const auto groups = op[6] * op[7] * op[8];
            if (groups > largest) {
                largest = groups;
                shape = (op[6] << 32U) ^ (op[7] << 16U) ^ op[8] ^ (op[9] * op[10] * op[11] << 48U);
            }
        }
    }
    Word bucket() const {
        const auto counts = (passes / 8) | ((dispatches / 32) << 12U) | ((indirect / 128) << 28U) |
                            (ambient << 48U);
        return counts ^ (shape * 1099511628211ULL);
    }
};

struct Candidate {
    TileRegion region;
    Word key;
    Word area;
};

Word combine(Word code, Word field) {
    return (code ^ field) * 1099511628211ULL;
}

// Bound compile time and memory independently of the size of the submission. A
// saturated frontier loses opportunities, never state necessary for correct encoding.
struct Graph {
    Stream stream;
    TileGuard guard;
    Work work{};
    Version live{};
    bool inside = false;
    std::array<Candidate, 16> candidates{};
    std::size_t size = 0;

    void emit(TileRegion edge, Word width, Word height) {
        if (!width || !height || width > 32768 || height > 32768 || size == candidates.size()) {
            tile_reject(TileLimit);
            return;
        }
        const auto format = guard(&edge, stream.data());
        if (!format) {
            return;
        }
        const auto shape = (width << 32U) | height;
        auto key = combine(combine(shape, format), edge.rewrite);
        key = combine(key, edge.colors);
        const auto outputs = static_cast<Word>(std::max(1, std::popcount(edge.colors)));
        candidates[size++] = {edge, key, width * height * outputs};
    }

    void render(Word at) {
        const auto next = stream.subspan(at + 1, 52);
        if (live.producer == Pass) {
            const auto mask = dead_colors(stream.subspan(live.offset + 1, 52), next);
            if (mask) {
                emit({live.offset, at, TileDiscard, mask}, next[48], next[49]);
            } else {
                tile_reject(TileAttachment);
            }
        }
        live = {at, Pass, 0};
        inside = true;
    }

    void resolve(Word at) {
        if (live.producer != Temporal || live.barriers == 0 || live.barriers > 2 ||
            stream.size() - at < 13 || stream[at + 12] != packet(Barrier, 1)) {
            tile_reject(TileAdjacency);
            return;
        }
        const auto t = stream.subspan(live.offset + 1, 15);
        if (pixel_local(t, stream.subspan(at + 1, 11))) {
            emit({live.offset, at, TileFinishWire, 0}, t[7] & 0xffffffffU, t[7] >> 32U);
        } else {
            tile_reject(TileIdentity);
        }
    }

    // Draws within a pass belong to its producer. A split, opaque helper, or
    // side-effecting EndPass cuts the edge; never discard a store used for a reopen.
    bool body(Word header) {
        if (header == packet(EndPass, 1) || header == packet(EndPass, 2)) {
            inside = false;
            return header == packet(EndPass, 1);
        }
        const auto kind = header & 0xffffU;
        return (kind >= Pipeline && kind <= Mesh) || kind == Vertices || kind == Geometry ||
               kind == Indirect;
    }

    void observe_body(Word header) {
        if (!body(header)) {
            tile_reject(inside ? TileSplit : TileSideEffect);
            live = {};
        }
    }

    void visit(Word at, Word header) {
        if (inside) {
            observe_body(header);
        } else if (header == packet(Pass, 53)) {
            render(at);
        } else if (header == packet(Temporal, 16)) {
            live = {at, Temporal, 0};
        } else if (header == packet(Barrier, 1)) {
            ++live.barriers;
        } else {
            if (header == packet(Wire, 12)) {
                resolve(at);
            }
            live = {};
        }
    }

    bool build() {
        for (Word at = 0; at < stream.size();) {
            const auto header = stream[at];
            const auto kind = header & 0xffffU;
            const auto length = header >> 16U;
            if (!length || length > 65535 || length > stream.size() - at || kind == Drain) {
                tile_reject(kind == Drain ? TileDrain : TileMalformed);
                return false;
            }
            work.count(kind, stream.subspan(at, length));
            visit(at, header);
            at += length;
        }
        return !inside && size;
    }
};

// Production has one submission lane, but completion blocks can overlap. Never
// hold the model lock while inspecting Metal objects or writing to the trace.
Model model;
std::mutex lock;
std::atomic<bool> halted{};

// Score a counterfactual change to the whole submission. No summation of
// encoder timings. Prefer measured gains, probing unmeasured regions by area.
Word priority(const Candidate& c) {
    const auto e = model.estimate(c.key);
    if (!e.pairs) {
        return (Word{1} << 40U) + c.area;
    }
    const auto gain = e.baseline_ns - std::min(e.baseline_ns, e.optimized_ns);
    return (static_cast<Word>(e.promoted) << 48U) + gain;
}

TilePlan select(Graph& graph, TileMode mode) {
    const std::lock_guard guard(lock);
    Candidate best{};
    Word highest = 0;
    for (auto& c : std::span(graph.candidates).first(graph.size)) {
        c.key = combine(c.key, graph.work.bucket());
        const auto value = priority(c);
        if (!best.region.rewrite || value > highest) {
            best = c;
            highest = value;
        }
    }
    if (mode == TileVerify) {
        return {best.region, best.key, 0, true};
    }
    const auto decision = model.select(best.key, mode == TileAdaptive);
    return {best.region, best.key, decision.ticket, decision.optimized};
}

Word elapsed(double start, double end) {
    const auto limit = static_cast<double>(martini_clock()) / 1e9 + 0.001;
    if (start > 0 && end > start && end <= limit && end - start < 10) {
        return static_cast<Word>((end - start) * 1e9);
    }
    return 0;
}

void report(TilePlan plan, Word serial, Word ns, Estimate score) {
    const auto flags = plan.region.rewrite | (plan.optimized ? 4U : 0U) | (plan.ticket ? 8U : 0U);
    martini_event({0, 0, plan.key, 0, serial, ns, MpTilePlan, flags});
    const auto pairs = std::min(score.pairs, 0x7fffffffU);
    martini_event({0,
                   0,
                   score.baseline_ns,
                   0,
                   plan.key,
                   score.optimized_ns,
                   MpTileScore,
                   pairs | (score.promoted ? 0x80000000U : 0U)});
}
} // namespace

TileMode tile_mode(const char* setting) {
    const std::string_view value = setting ? setting : "";
    if (value == "adaptive") {
        return TileAdaptive;
    }
    if (value == "verify") {
        return TileVerify;
    }
    return value == "observe" ? TileObserve : TileOff;
}

void tile_reject(uint32_t reason) {
    reasons |= reason;
}
uint32_t tile_reasons() {
    return reasons;
}

TilePlan tile_compile(const Word* words, Word count, TileMode mode, TileGuard guard) {
    reasons = 0;
    if (!mode || !words || !guard || count < 30 || count > 4'194'304 ||
        halted.load(std::memory_order_relaxed)) {
        tile_reject(TileSkipped);
        return {};
    }
    Graph graph{Stream(words, count), guard};
    return graph.build() ? select(graph, mode) : TilePlan{};
}

void tile_feedback(TilePlan plan, Word serial, double start, double end, bool valid, bool fault) {
    if (fault) {
        halted.store(true, std::memory_order_relaxed);
    }
    if (!plan.region.rewrite) {
        return;
    }
    const auto ns = valid && !fault ? elapsed(start, end) : 0;
    Estimate score{};
    {
        const std::lock_guard guard(lock);
        model.complete(plan.ticket, ns);
        score = model.estimate(plan.key);
    }
    if (martini_tracing()) {
        report(plan, serial, ns, score);
    }
}
