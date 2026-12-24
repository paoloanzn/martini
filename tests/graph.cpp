#include "profiler/profiler.h"
#include "tile_graph/compiler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <span>

namespace {
using Word = std::uint64_t;
using Stream = std::span<const Word>;

void require(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "TileGraph failure at %s:%u\n", where.file_name(), where.line());
        std::abort();
    }
}

constexpr Word packet(Word kind, Word size) {
    return kind | (size << 16U);
}
Word allow(const TileRegion*, const Word*) {
    return 53;
}
Word veto(const TileRegion*, const Word*) {
    return 0;
}
TilePlan compile(Stream words, TileMode mode = TileVerify, TileGuard guard = allow) {
    return tile_compile(words.data(), words.size(), mode, guard);
}

auto temporal(Word target = 23) {
    std::array<Word, 31> s{};
    s[0] = packet(28, 16);
    s[1] = 1;
    s[2] = 2;
    s[3] = 3;
    s[6] = target;
    s[8] = 1920U | (1080ULL << 32U);
    s[16] = s[17] = s[30] = packet(2, 1);
    s[18] = packet(45, 12);
    s[19] = 10;
    s[20] = 11;
    s[21] = target;
    s[22] = s[8];
    s[28] = 44;
    return s;
}

void fusion() {
    const auto s = temporal();
    const auto p = compile(s);
    require(p.optimized && p.region.rewrite == TileFinishWire);
    require(p.region.from == 0 && p.region.to == 18);
    require(compile(temporal(999)).key == p.key);
    auto single = s;
    for (unsigned i = 17; i < 30; ++i) {
        single[i] = s[i + 1];
    }
    require(compile(Stream(single).first(30)).region.to == 17);
    require(!compile(s, TileOff).region.rewrite);
    require(!compile(s, TileVerify, veto).region.rewrite);
    require(!compile(s, TileVerify, nullptr).region.rewrite);
    for (std::size_t n = 0; n < s.size(); ++n) {
        require(!compile(Stream(s).first(n)).region.rewrite);
    }
}

void reject_fusion() {
    for (unsigned index : {0U, 1U, 2U, 3U, 6U, 8U, 16U, 17U, 18U, 19U, 20U, 21U, 22U, 28U, 30U}) {
        auto s = temporal();
        s[index] = 0;
        require(!compile(s).region.rewrite);
    }
    auto s = temporal();
    s[19] = s[6];
    require(!compile(s).region.rewrite);
    s = temporal();
    s[16] = packet(48, 1); // intervening rain
    require(!compile(s).region.rewrite);
    require(tile_reasons() & TileAdjacency);
    s[16] = packet(2, 2); // scoped barrier
    require(!compile(s).region.rewrite);
    s = temporal();
    s[0] |= 1ULL << 48U;
    require(!compile(s).region.rewrite);
}

auto passes() {
    std::array<Word, 109> s{};
    for (unsigned offset : {0U, 55U}) {
        s[offset] = packet(5, 53);
        s[offset + 1] = 7;
        s[offset + 3] = 1;
        s[offset + 6] = 8;
        s[offset + 8] = 1;
        s[offset + 49] = 1920;
        s[offset + 50] = 1080;
        s[offset + 51] = s[offset + 52] = 1;
        s[offset + 53] = packet(6, 1);
    }
    s[54] = packet(2, 1);
    return s;
}

void stores() {
    const auto original = passes();
    const auto plan = compile(original);
    require(plan.optimized && plan.region.rewrite == TileDiscard && plan.region.colors == 3);
    for (unsigned i : {1U, 2U, 3U, 56U, 57U, 58U}) {
        auto s = original;
        s[i] ^= 0x100U;
        require(compile(s).region.colors == 2);
    }
    for (unsigned i : {49U, 50U, 51U, 52U, 53U, 54U, 104U, 105U, 106U, 107U, 108U}) {
        auto s = original;
        s[i] = i == 54 ? packet(3, 1) : 0;
        require(!compile(s).region.rewrite);
    }
    auto s = original;
    s[53] = packet(6, 2);
    require(!compile(s).region.rewrite);
    s[53] = packet(2, 1);
    s[54] = packet(6, 1);
    require(!compile(s).region.rewrite);
    for (std::size_t n = 0; n < original.size(); ++n) {
        require(!compile(Stream(original).first(n)).optimized);
    }
}

void train() {
    const auto s = temporal();
    for (unsigned i = 0; i < 20; ++i) {
        const auto plan = compile(s, TileAdaptive);
        tile_feedback(plan, i, 1.0, plan.optimized ? 1.001 : 1.002, true, false);
    }
    const auto winner = compile(s, TileAdaptive);
    require(winner.optimized && !winner.ticket);
    require(!compile(s, TileAdaptive, veto).optimized);
    require(!compile(s, TileObserve).optimized);
    tile_feedback(winner, 99, 1, 1, false, true);
    require(!compile(s).optimized);
}
} // namespace

int main() {
    require(tile_mode(nullptr) == TileOff && tile_mode("1") == TileOff);
    require(tile_mode("adaptive") == TileAdaptive && tile_mode("observe") == TileObserve);
    require(tile_mode("verify") == TileVerify);
    martini_profile_init();
    fusion();
    reject_fusion();
    stores();
    train();
    std::puts("PASS: TileGraph resource versions, fusion, store masks, guards, promotion and fault "
              "fallback");
}
