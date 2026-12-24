#include "render_pass/bridge.h"
#include "render_pass/cache.h"
#include "render_pass/compiler.h"
#include "render_pass/layout.h"
#include "stream.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <span>
#include <string_view>
#include <thread>

namespace martini::test {
namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

// Record the actual handler selected as well as every live operand it received.
template <Kind kind> void record(void* context, const Word* operands) noexcept {
    auto& output = *static_cast<std::span<Word>*>(context);
    const auto length = operands[-1] >> 16U;
    require(length > 0 && length <= output.size(), "unexpected encoder callback");
    output.front() = (length << 16U) | static_cast<Word>(kind);
    std::copy_n(operands, length - 1, output.data() + 1);
    output = output.subspan(length);
}

Encoders handlers() {
    Encoders table{};
    table[7] = record<Kind::Pipeline>;
    table[8] = record<Kind::Raster>;
    table[9] = record<Kind::Viewports>;
    table[10] = record<Kind::Scissors>;
    table[11] = record<Kind::BlendColor>;
    table[12] = record<Kind::StencilRef>;
    table[13] = record<Kind::Args>;
    table[14] = record<Kind::Draw>;
    table[15] = record<Kind::DrawIndexed>;
    table[16] = record<Kind::DrawMesh>;
    table[22] = record<Kind::VertexBuffers>;
    return table;
}

void expect_fallback(PassCompiler& compiler, std::span<const Word> stream) {
    std::span<Word> empty;
    require(compiler.try_encode(stream, &empty) == 0, "unexpected consumption");
}

void warm(PassCompiler& compiler, const Stream& stream) {
    for (unsigned i = 0; i < 3; ++i) {
        expect_fallback(compiler, stream);
    }
    compiler.finish_compilation();
}

void expect_replay(PassCompiler& compiler,
                   const Stream& stream,
                   std::size_t end,
                   const Stream& expected) {
    Stream observed(expected.size());
    std::span<Word> pending{observed};
    require(compiler.try_encode(stream, &pending) == end, "wrong end cursor or failed compilation");
    require(pending.empty() && observed == expected, "wrong callback order, state or operands");
}

void live_operands(PassCompiler& compiler) {
    Stream stream;
    append(stream, Kind::Pipeline, {1, 0});
    append(stream, Kind::Raster, {1, 1, 0, 0, 0, 0, 0});
    append(stream, Kind::Viewports, {1, 0, 0, 0});
    append(stream, Kind::Scissors, {1, 0, 0});
    append(stream, Kind::BlendColor, {5, 6});
    append(stream, Kind::StencilRef, {2, 3});
    const auto slots = append(stream, Kind::VertexBuffers, {1, 0, 3, 0, 16});
    const auto args = append(stream, Kind::Args, {0, 42, 16, 11, 12});
    append(stream, Kind::Draw, {3, 0, 5, 1, 0});
    const auto indexed = append(stream, Kind::DrawIndexed, {3, 6, 1, 8, 0, 1, 0, 0});
    append(stream, Kind::DrawMesh, {2, 1, 1, 32, 1, 1});
    const auto end = append(stream, Kind::EndPass, {1});
    warm(compiler, stream);

    Stream changed = stream;
    changed[1] = 91;
    changed[slots + 3] = 29;
    changed[args + 1] = 3;
    changed[args + 2] = 73;
    changed[indexed + 4] = 17;
    const Stream expected(changed.begin(), changed.end() - 2);
    append(changed, Kind::Pipeline, {44, 5});
    expect_replay(compiler, changed, end, expected);

    for (std::size_t length = 0; length < stream.size(); ++length) {
        expect_fallback(compiler, std::span{stream}.first(length));
    }
    for (const auto offset : {slots + 1, args + 1, indexed, end}) {
        auto corrupt = stream;
        corrupt[offset] = 0xffff;
        expect_fallback(compiler, corrupt);
    }
    stream[end] = (Word{1} << 16U) | 2U; // A late barrier cannot be ignored.
    expect_fallback(compiler, stream);
}

void state_changes(PassCompiler& compiler) {
    Stream stream;
    append(stream, Kind::Pipeline, {1, 0});
    append(stream, Kind::Scissors, {1, 0, 64});
    append(stream, Kind::Draw, {3, 0, 6, 1, 0});
    Stream expected = stream;
    const auto repeated = append(stream, Kind::Scissors, {1, 0, 64});
    append(stream, Kind::Draw, {3, 6, 6, 1, 0});
    append(expected, Kind::Draw, {3, 6, 6, 1, 0});
    const auto end = append(stream, Kind::EndPass, {});
    warm(compiler, stream);
    const auto before = compiler.stats();
    expect_replay(compiler, stream, end, expected);
    const auto after = compiler.stats();
    require(after.replays == before.replays + 1 && after.commands == before.commands + 5,
            "replay counters");
    require(after.elided == before.elided + 1, "unchanged command must be counted");
    stream[repeated + 3] = 32;
    expected.assign(stream.begin(), stream.end() - 1);
    expect_replay(compiler, stream, end, expected);
    require(compiler.stats().elided == after.elided, "changed state must not count as elided");
}

void invalid_layouts(PassCompiler& compiler) {
    // Fixed wire IDs exercise the actual ABI independently of the enum and packet builder.
    const Stream packet{0x30007, 1, 0, 0x6000e, 3, 0, 3, 1, 0, 0x10006};
    auto no_draw = packet;
    no_draw[3] = 0x6000d;
    expect_fallback(compiler, no_draw);
    expect_fallback(compiler, std::span{packet}.subspan(3));
    warm(compiler, packet);
    expect_replay(compiler, packet, 9, Stream(packet.begin(), packet.end() - 1));
    for (const Word bad : {0U, 0x30107U, 0x30000U, 0x300ffU, 0xffff0007U}) {
        auto malformed = packet;
        malformed.front() = bad;
        expect_fallback(compiler, malformed);
    }
    Stream oversized;
    append(oversized, Kind::Pipeline, {1, 0});
    for (unsigned i = 0; i < 128; ++i) {
        append(oversized, Kind::Draw, {3, i, 3, 1, 0});
    }
    append(oversized, Kind::EndPass, {});
    warm(compiler, oversized);
    expect_fallback(compiler, oversized);
    auto incomplete = handlers();
    incomplete[14] = nullptr;
    PassCompiler missing(incomplete);
    warm(missing, packet);
    expect_fallback(missing, packet);
}

void check_segment(PassCompiler& compiler,
                   std::span<const Word> body,
                   Entry entry,
                   std::size_t words,
                   bool more = false) {
    Stream observed(words);
    std::span<Word> pending{observed};
    const auto run = compiler.try_segment(body, &pending, entry);
    require(run.replayed && run.words == words && run.more == more, "incorrect segment cursor");
    require(pending.empty() && std::equal(observed.begin(), observed.end(), body.begin()),
            "segment changed commands or operands");
}

void warm_segment(PassCompiler& compiler,
                  std::span<const Word> body,
                  Entry entry,
                  std::size_t words,
                  bool more = false) {
    std::span<Word> empty;
    for (unsigned i = 0; i < 3; ++i) {
        const auto run = compiler.try_segment(body, &empty, entry);
        require(!run.replayed && run.words == words && run.more == more, "cold segment cursor");
    }
    compiler.finish_compilation();
}

void mixed_passes() {
    PassCompiler compiler(handlers());
    Stream stream;
    append(stream, Kind::Pipeline, {5, 0});
    append(stream, Kind::Scissors, {1, 0, 64});
    append(stream, Kind::Draw, {3, 0, 3, 1, 0});
    const auto barrier = append(stream, Kind::Barrier, {0x188});
    const auto tail = append(stream, Kind::Scissors, {1, 0, 64});
    const auto args = append(stream, Kind::Args, {1, 42, 16, 11, 12});
    append(stream, Kind::Draw, {3, 3, 3, 1, 0});
    const auto end = append(stream, Kind::EndPass, {1});
    append(stream, Kind::Pipeline, {77, 1});
    const auto suffix = std::span{stream}.subspan(tail);
    warm_segment(compiler, stream, Entry::Begin, barrier);
    warm_segment(compiler, suffix, Entry::Bound, end - tail);
    stream[args + 2] = 777;
    check_segment(compiler, stream, Entry::Begin, barrier);
    check_segment(compiler, suffix, Entry::Bound, end - tail);
    const auto before = compiler.stats();
    require(before.partial_replays == 2 && before.elided == 0, "state leaked across a barrier");
    require(before.commands == 6 && before.fallback_commands == 18, "incorrect segment weighting");
    expect_fallback(compiler, stream);
    expect_fallback(compiler, suffix);
    std::span<Word> empty;
    require(!compiler.try_segment(suffix, &empty, Entry::Resume).replayed, "missing pipeline");
    const auto cut = std::span{stream}.first(barrier + 1);
    require(!compiler.try_segment(cut, &empty, Entry::Begin).replayed, "truncated barrier");
    stream[args + 1] = 4;
    require(!compiler.try_segment(suffix, &empty, Entry::Bound).replayed, "late invalid stage");
    require(compiler.stats().prediction_misses == before.prediction_misses,
            "rejection counted as prediction miss");
}

void other_boundaries() {
    PassCompiler compiler(handlers());
    for (const Word header : {0x10002U, 0xb0013U, 0x110015U}) {
        Stream stream{0x30007, 1, 0, 0x6000e, 3, 0, 3, 1, 0, header};
        stream.resize(9 + (header >> 16U));
        append(stream, Kind::EndPass, {});
        warm_segment(compiler, stream, Entry::Begin, 9);
        check_segment(compiler, stream, Entry::Begin, 9);
        expect_fallback(compiler, stream);
        stream[9] += (Word{1} << 16U);
        std::span<Word> empty;
        require(!compiler.try_segment(stream, &empty, Entry::Begin).replayed,
                "bad boundary length");
    }
}

void long_pass() {
    PassCompiler compiler(handlers());
    Stream stream;
    append(stream, Kind::Pipeline, {1, 0});
    for (unsigned i = 0; i < Layout::capacity; ++i) {
        append(stream, Kind::Draw, {3, i, 3, 1, 0});
    }
    const auto end = append(stream, Kind::EndPass, {});
    constexpr auto split = 3 + (Layout::capacity - 2) * 6;
    const auto suffix = std::span{stream}.subspan(split);
    warm_segment(compiler, stream, Entry::Begin, split, true);
    warm_segment(compiler, suffix, Entry::Bound, end - split);
    check_segment(compiler, stream, Entry::Begin, split, true);
    check_segment(compiler, suffix, Entry::Bound, end - split);
    expect_fallback(compiler, stream);
    require(compiler.stats().commands == Layout::capacity + 1, "lost or duplicate draw at split");
}

Stream variant(std::size_t id) {
    Stream stream;
    append(stream, Kind::Pipeline, {id + 1, 0});
    // Encode the index in the command kinds, never in the lookup key's operands.
    for (unsigned bit = 0; bit < 9; ++bit) {
        const auto kind = ((id >> bit) & 1U) != 0 ? Kind::BlendColor : Kind::StencilRef;
        append(stream, kind, {id, bit});
    }
    append(stream, Kind::Draw, {3, 0, 3, 1, 0});
    append(stream, Kind::EndPass, {});
    return stream;
}

void prediction_collisions() {
    PassCompiler compiler(handlers());
    const auto left = variant(0);
    const auto right = variant(1);
    const Stream short_pass{0x30007, 1, 0, 0x6000e, 3, 0, 3, 1, 0, 0x10006};
    warm(compiler, left);
    warm(compiler, right);
    warm(compiler, short_pass);
    for (const auto* stream : {&left, &short_pass, &right, &short_pass, &right, &left}) {
        expect_replay(
            compiler, *stream, stream->size() - 1, Stream(stream->begin(), stream->end() - 1));
    }
    const auto stats = compiler.stats();
    require(stats.guard_failures > 0 && stats.length_hits > 0, "did not exercise competing hints");
    require(stats.prediction_hits + stats.prediction_misses + 1 == stats.replays,
            "first replay has no predecessor");
}

void cache_turnover() {
    PassCompiler compiler(handlers());
    for (std::size_t id = 0; id <= PassCache::capacity; ++id) {
        const auto stream = variant(id);
        const Stream expected(stream.begin(), stream.end() - 1);
        Stream observed(expected.size());
        for (unsigned attempt = 0; attempt < 16; ++attempt) {
            std::span<Word> pending{observed};
            if (compiler.try_encode(stream, &pending) != 0) {
                require(pending.empty() && observed == expected, "wrong code during eviction");
                break;
            }
            require(pending.size() == observed.size(), "partial fallback during eviction");
        }
        compiler.finish_compilation();
        expect_replay(compiler, stream, expected.size(), expected);
    }
    const auto stats = compiler.stats();
    require(stats.compiled > PassCache::capacity && stats.evictions != 0, "cache never adapted");
    require(stats.failures == 0 && stats.saturated == 0, "code replacement failed");
    require(stats.comparisons == 0, "duplicated bridge state checks");
    require(stats.replays + stats.cold + stats.unavailable == stats.attempts, "attempt accounting");
}

void bridge_sampling(MartiniLane* lane, const Stream& packet) {
    Stream observed(9);
    const Stream state{0x30007, 1, 0, 0x10002};
    std::span<Word> empty;
    unsigned samples = 0;
    for (unsigned i = 0; i < 4096; ++i) {
        std::span<Word> pending{observed};
        const auto hit =
            martini_try_segment(lane, packet.data(), packet.size(), &pending, MartiniBegin);
        require(hit.replayed != 0 && pending.empty() && hit.words == 9, "bridge segment hit");
        const auto miss =
            martini_try_segment(lane, state.data(), state.size(), &empty, MartiniBegin);
        require(miss.replayed == 0 && miss.words == 3 && miss.more == 0, "bridge segment fallback");
        if (miss.fallback_start_ns != 0) {
            ++samples;
            martini_finish_fallback(lane, miss.fallback_start_ns);
        }
    }
    const char* setting = std::getenv("MARTINI_JIT_STATS");
    const bool logging = setting != nullptr && std::string_view(setting) == "1";
    require((samples != 0) == logging, "fallback timing must be opt-in");
}

void bridge_contract() {
    auto table = handlers();
    auto* lane = martini_init(table.data());
    const char* setting = std::getenv("MARTINI_JIT");
    if (setting == nullptr || std::string_view(setting) != "1") {
        require(lane == nullptr, "disabled bridge must not initialize");
        return;
    }
    require(lane != nullptr, "failed to initialize bridge");
    table.fill(nullptr); // The temporary registration table is no longer live.
    const Stream packet{0x30007, 1, 0, 0x6000e, 3, 0, 3, 1, 0, 0x20006, 1};
    std::span<Word> empty;
    require(martini_try_encode(nullptr, packet.data(), packet.size(), &empty) == 0,
            "null lane must fall back");
    require(martini_try_encode(lane, nullptr, 0, &empty) == 0, "empty submission");
    for (unsigned i = 0; i < 3; ++i) {
        require(martini_try_encode(lane, packet.data(), packet.size(), &empty) == 0,
                "cold bridge must fall back");
    }
    Stream observed(9);
    std::span<Word> pending{observed};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::size_t consumed = 0;
    while (consumed == 0) {
        require(std::chrono::steady_clock::now() < deadline, "bridge compilation timeout");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        consumed = martini_try_encode(lane, packet.data(), packet.size(), &pending);
    }
    require(consumed == observed.size(), "bridge consumed EndPass or skipped a command");
    require(pending.empty() && std::equal(observed.begin(), observed.end(), packet.begin()),
            "bridge replay changed live operands");
    require(martini_try_encode(lane, packet.data(), packet.size() - 1, &empty) == 0,
            "truncated EndPass must fall back");
    bridge_sampling(lane, packet);
}

} // namespace
} // namespace martini::test

int main() try {
    martini::PassCompiler compiler(martini::test::handlers());
    martini::test::live_operands(compiler);
    martini::test::state_changes(compiler);
    martini::test::invalid_layouts(compiler);
    martini::test::mixed_passes();
    martini::test::other_boundaries();
    martini::test::long_pass();
    martini::test::prediction_collisions();
    martini::test::cache_turnover();
    martini::test::bridge_contract();
    std::puts("PASS: replay, state, boundaries, split passes, cache turnover and bridge");
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return EXIT_FAILURE;
}
