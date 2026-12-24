// Replays command streams saved from real scenes, without the title or a GPU. Every render
// pass goes through the pass compiler as the bridge drives it, and what it encodes must be
// what plain interpretation encodes. Usage: streams [FILE.mmstream ...]; none: self-test.
#include "render_pass/compiler.h"
#include "render_pass/layout.h"
#include "scenario/recorder.h"
#include "stream.h"

#if __has_include("tile_graph/compiler.h")
#include "tile_graph/compiler.h"

#include <array>
#include <cstdint>
#define STREAMS_TILE_GRAPH 1
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <ios>
#include <iterator>
#include <ratio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace martini::test {
namespace {

using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;

struct Submission {
    std::vector<SceneTexture> textures;
    std::vector<Word> words;
};

std::vector<Submission> load(std::string_view bytes) {
    std::vector<Submission> result;
    const auto take = [&](void* out, std::size_t size) {
        if (size > bytes.size()) {
            throw std::runtime_error("the stream file is cut short");
        }
        std::memcpy(out, bytes.data(), size);
        bytes.remove_prefix(size);
    };
    while (!bytes.empty()) {
        SceneSubmission head{};
        take(&head, sizeof(head));
        if (head.magic != SCENE_STREAM_MAGIC || head.words > bytes.size() / sizeof(Word) ||
            head.textures > bytes.size() / sizeof(SceneTexture)) {
            throw std::runtime_error("not a stream file of this version");
        }
        auto& submission = result.emplace_back();
        submission.textures.resize(head.textures);
        submission.words.resize(head.words);
        take(submission.textures.data(), head.textures * sizeof(SceneTexture));
        take(submission.words.data(), head.words * sizeof(Word));
    }
    return result;
}

// Where the pass compiler gets a chance in a submission, as in the Metal 4 bridge.
struct Chance {
    std::span<const Word> body;
    Entry entry;
};

constexpr Word begin_pass = 5;

bool is(Word kind, Kind expected) {
    return kind == static_cast<Word>(expected);
}

class Walk {
public:
    void step(Word kind, std::span<const Word> rest, std::vector<Chance>& out) {
        if (kind == begin_pass) {
            in_pass_ = true;
            bound_ = false;
            out.push_back({rest, Entry::Begin});
            return;
        }
        in_pass_ = in_pass_ && !is(kind, Kind::EndPass);
        bound_ = bound_ || is(kind, Kind::Pipeline);
        if (in_pass_ && is_boundary(static_cast<Kind>(kind))) {
            out.push_back({rest, bound_ ? Entry::Bound : Entry::Resume});
        }
    }

private:
    bool in_pass_ = false;
    bool bound_ = false;
};

void chances_in(std::span<const Word> words, std::vector<Chance>& out) {
    Walk walk;
    while (!words.empty()) {
        const auto kind = words.front() & 0xffffU;
        const auto length = words.front() >> 16U & 0xffffU;
        if (length == 0 || length > words.size()) {
            throw std::runtime_error("a command does not fit its stream");
        }
        words = words.subspan(length);
        walk.step(kind, words, out);
    }
}

// What the encoder callbacks were given. They must not throw, so the room is fixed.
struct Log {
    std::vector<Word> words = std::vector<Word>(std::size_t{1} << 18U);
    std::size_t used = 0;
    bool full = false;

    [[nodiscard]] std::span<const Word> seen() const {
        return std::span{words}.first(used);
    }
};

template <std::size_t kind> void record(void* context, const Word* operands) noexcept {
    auto& log = *static_cast<Log*>(context);
    const auto length = operands[-1] >> 16U;
    log.full = log.full || length > log.words.size() - log.used;
    if (!log.full) {
        log.words[log.used] = length << 16U | kind;
        std::copy_n(operands, length - 1, log.words.data() + log.used + 1);
        log.used += length;
    }
}

template <std::size_t... kinds> Encoders recorders(std::index_sequence<kinds...>) {
    Encoders table{record<kinds>...};
    for (const auto kind : {0, 1, 2, 3, 4, 5, 6, 17, 18, 19, 20, 21}) {
        table.at(static_cast<std::size_t>(kind)) = nullptr;
    }
    return table;
}

// Setting the same viewport or scissor again changes nothing, and the compiler drops it.
std::vector<Word> effective(std::span<const Word> words) {
    std::vector<Word> result;
    std::unordered_map<Word, std::span<const Word>> last;
    while (!words.empty()) {
        const auto packet = words.first(words.front() >> 16U & 0xffffU);
        words = words.subspan(packet.size());
        const auto kind = packet.front() & 0xffffU;
        const bool state =
            kind == static_cast<Word>(Kind::Viewports) || kind == static_cast<Word>(Kind::Scissors);
        const auto before = last.find(kind);
        if (state && before != last.end() && std::ranges::equal(before->second, packet)) {
            continue;
        }
        last[kind] = packet;
        result.insert(result.end(), packet.begin(), packet.end());
    }
    return result;
}

struct Outcome {
    std::size_t segments = 0, replayed = 0, commands = 0;
    double replay_us = 0;
};

void compare(const Chance& chance, const Segment& segment, const Log& log, Outcome& outcome) {
    outcome.segments += segment.words != 0;
    if (log.full) {
        throw std::runtime_error("a segment is longer than this test can hold");
    }
    if (!segment.replayed && log.used != 0) {
        throw std::runtime_error("a segment that was not replayed encoded something");
    }
    if (!segment.replayed) {
        return;
    }
    ++outcome.replayed;
    outcome.commands += segment.commands;
    if (effective(log.seen()) != effective(chance.body.first(segment.words))) {
        throw std::runtime_error("the pass compiler changed what a pass encodes");
    }
}

Outcome replay(const std::vector<Chance>& chances) {
    PassCompiler compiler(recorders(std::make_index_sequence<kind_count>{}));
    Log log;
    for (unsigned round = 0; round < 4; ++round) { // Layouts compile once they recur.
        for (const auto& chance : chances) {
            log.used = 0;
            static_cast<void>(compiler.try_segment(chance.body, &log, chance.entry));
        }
        compiler.finish_compilation();
    }
    Outcome outcome;
    for (const auto& chance : chances) {
        log.used = 0;
        const auto start = Clock::now();
        const auto segment = compiler.try_segment(chance.body, &log, chance.entry);
        const Microseconds took = Clock::now() - start;
        outcome.replay_us += segment.replayed ? took.count() : 0;
        compare(chance, segment, log, outcome);
    }
    return outcome;
}

#ifdef STREAMS_TILE_GRAPH
const std::vector<SceneTexture>* facts = nullptr;

// The recorded part of the bridge's guard: private, unshared, single-sample 2D textures.
bool plain(Word handle) {
    const auto found = std::ranges::find(*facts, handle, &SceneTexture::handle);
    return found != facts->end() && found->type == 2 && found->samples == 1 && found->flags == 0 &&
           found->storage == 2;
}

std::uint64_t recorded_guard(const TileRegion* region, const Word* words) {
    const auto* operands = words + region->from + 1;
    if (region->rewrite != TileDiscard) {
        return plain(operands[5]) && plain(operands[1]) && plain(operands[2]) ? 1 : 0;
    }
    for (unsigned i = 0; i < 8; ++i) {
        const auto slot = std::size_t{i} * 5;
        if ((region->colors >> i & 1U) != 0 && !plain(operands[slot])) {
            return 0;
        }
    }
    return 1;
}

void tile_plans(const std::vector<Submission>& submissions) {
    std::array<std::size_t, 3> plans{};
    Microseconds took{};
    for (const auto& submission : submissions) {
        facts = &submission.textures;
        const auto start = Clock::now();
        const auto plan = tile_compile(
            submission.words.data(), submission.words.size(), TileVerify, recorded_guard);
        took += Clock::now() - start;
        ++plans.at(plan.region.rewrite);
    }
    std::printf("  tile graph: %zu none, %zu discard, %zu fuse; %.1f us a submission\n",
                plans[TileOriginal],
                plans[TileDiscard],
                plans[TileFinishWire],
                took.count() / static_cast<double>(std::max<std::size_t>(submissions.size(), 1)));
}
#else
void tile_plans(const std::vector<Submission>& /*submissions*/) {}
#endif

Outcome check(const char* name, std::string_view bytes) {
    const auto submissions = load(bytes);
    std::vector<Chance> chances;
    std::size_t words = 0;
    for (const auto& submission : submissions) {
        words += submission.words.size();
        chances_in(submission.words, chances);
    }
    const auto outcome = replay(chances);
    std::printf("%s: %zu submissions, %zu words\n"
                "  pass compiler: %zu of %zu segments replayed, %zu commands, %.1f us\n",
                name,
                submissions.size(),
                words,
                outcome.replayed,
                outcome.segments,
                outcome.commands,
                outcome.replay_us);
    tile_plans(submissions);
    return outcome;
}

template <typename T> void put(std::string& bytes, const T* values, std::size_t count) {
    bytes.append(reinterpret_cast<const char*>(values), count * sizeof(T));
}

void self_test() {
    Stream stream(53, 0);
    stream[0] = Word{53} << 16U | 5U;
    append(stream, Kind::Pipeline, {1, 0});
    for (Word draw = 0; draw < 8; ++draw) {
        append(stream, Kind::Scissors, {1, 0, 64});
        append(stream, Kind::Draw, {3, draw, 6, 1, 0});
    }
    append(stream, Kind::EndPass, {});
    const SceneSubmission head{SCENE_STREAM_MAGIC, 1, stream.size(), 1, 0};
    const SceneTexture texture{};
    std::string bytes;
    for (unsigned i = 0; i < 2; ++i) {
        put(bytes, &head, 1);
        put(bytes, &texture, 1);
        put(bytes, stream.data(), stream.size());
    }
    const auto outcome = check("self-test", bytes);
    if (outcome.replayed != 2 || outcome.segments != 2) {
        throw std::runtime_error("two identical passes must replay");
    }
    bool refused = false;
    try {
        static_cast<void>(load(std::string_view(bytes).substr(0, bytes.size() - 8)));
    } catch (const std::runtime_error&) {
        refused = true;
    }
    if (!refused) {
        throw std::runtime_error("a cut file must be refused");
    }
}

} // namespace
} // namespace martini::test

int main(int argc, char** argv) try {
    if (argc < 2) {
        martini::test::self_test();
    }
    for (int i = 1; i < argc; ++i) {
        std::ifstream file(argv[i], std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::string("cannot open ") + argv[i]);
        }
        const std::string bytes{std::istreambuf_iterator<char>(file), {}};
        martini::test::check(argv[i], bytes);
    }
    std::puts("PASS: streams");
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return EXIT_FAILURE;
}
