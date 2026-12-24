#include "render_pass/compiler.h"
#include "stream.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <ratio>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace martini::test {
namespace {

// Synthetic CPU dispatch only. No driver, GPU, assets or gameplay timing.
struct Encoder {
    Word pipeline = 0;
    Word clip = 0;
    Word checksum = 0;
};

void pipeline(void* context, const Word* args) noexcept {
    static_cast<Encoder*>(context)->pipeline = args[0];
}

void scissors(void* context, const Word* args) noexcept {
    static_cast<Encoder*>(context)->clip = args[2];
}

void draw(void* context, const Word* args) noexcept {
    auto& encoder = *static_cast<Encoder*>(context);
    encoder.checksum += encoder.pipeline + encoder.clip + args[1] + args[2];
}

Stream workload(Word draws) {
    Stream stream;
    append(stream, Kind::Pipeline, {1, 0});
    for (Word i = 0; i < draws; ++i) {
        append(stream, Kind::Scissors, {1, 0, (Word{640} << 32U) | (480 + i / 4)});
        append(stream, Kind::Draw, {3, 3 * i, 3, 1, 0});
    }
    append(stream, Kind::EndPass, {});
    return stream;
}

// The same host callbacks as the JIT, dispatched directly from the wire headers.
std::size_t interpret(std::span<const Word> stream, Encoder& encoder) {
    std::size_t at = 0;
    while (at < stream.size()) {
        const auto length = stream[at] >> 16U;
        if (length == 0 || length > stream.size() - at) {
            return 0;
        }
        const auto* operands = stream.data() + at + 1;
        switch (static_cast<Kind>(stream[at] & 0xffffU)) {
        case Kind::Pipeline:
            pipeline(&encoder, operands);
            break;
        case Kind::Scissors:
            scissors(&encoder, operands);
            break;
        case Kind::Draw:
            draw(&encoder, operands);
            break;
        case Kind::EndPass:
            return at;
        default:
            return 0;
        }
        at += length;
    }
    return 0;
}

using Clock = std::chrono::steady_clock;
using Samples = std::array<double, 9>;

struct Result {
    double ns;
    Word checksum;
};

template <typename EncodePass> Result measure(std::span<Stream> inputs, EncodePass encode) {
    constexpr std::size_t iterations = 100000;
    Encoder encoder;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        auto& stream = inputs[i % inputs.size()];
        stream[1] = i + 1;
        if (encode(stream, encoder) != stream.size() - 1) {
            throw std::runtime_error("unexpected fallback");
        }
    }
    const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
    return {elapsed.count() / iterations, encoder.checksum};
}

double median(Samples samples) {
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

// A short, irregular stream: changing scissors and no redundant state to hide
// dispatch costs. Use a fixed sequence so changes to the predictor are comparable.
std::vector<Stream> shuffled() {
    std::vector<Stream> inputs;
    unsigned seed = 7;
    for (unsigned i = 0; i < 1024; ++i) {
        seed = seed * 1664525U + 1013904223U;
        Stream stream;
        append(stream, Kind::Pipeline, {1, 0});
        for (unsigned j = 0; j < 1 + (seed >> 29U); ++j) {
            append(stream, Kind::Scissors, {1, 0, j + 1});
            append(stream, Kind::Draw, {3, i, 3, 1, 0});
        }
        append(stream, Kind::EndPass, {});
        inputs.push_back(std::move(stream));
    }
    return inputs;
}

void benchmark(PassCompiler& compiler, const char* name, std::vector<Stream> inputs) {
    Encoder scratch;
    for (const auto& stream : inputs) {
        for (int i = 0; i < 3; ++i) {
            (void)compiler.try_encode(stream, &scratch);
        }
    }
    compiler.finish_compilation();
    const auto initial = compiler.stats();
    Samples baseline{};
    Samples compiled{};
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        const auto before = measure(inputs, interpret);
        const auto after = measure(inputs, [&](const Stream& stream, Encoder& encoder) {
            return compiler.try_encode(stream, &encoder);
        });
        if (before.checksum != after.checksum) {
            throw std::runtime_error("draw results differ");
        }
        baseline[i] = before.ns;
        compiled[i] = after.ns;
    }
    const auto stats = compiler.stats();
    const auto hits = static_cast<double>(stats.prediction_hits - initial.prediction_hits);
    const auto replays = static_cast<double>(stats.replays - initial.replays);
    std::printf("%s: switch %.1f ns/pass, JIT %.1f ns/pass (median of 9, matching results, %.1f%% "
                "predicted)\n",
                name,
                median(baseline),
                median(compiled),
                100.0 * hits / replays);
}

} // namespace
} // namespace martini::test

int main() try {
    martini::Encoders handlers{};
    handlers[7] = martini::test::pipeline;
    handlers[10] = martini::test::scissors;
    handlers[14] = martini::test::draw;
    martini::PassCompiler compiler(handlers);
    std::puts("Synthetic CPU dispatch only; excludes JIT warmup and Metal.");
    using martini::test::workload;
    martini::test::benchmark(compiler, "Repeated 32 draws", {workload(32), workload(32)});
    martini::test::benchmark(compiler, "Alternating 32/16 draws", {workload(32), workload(16)});
    martini::test::benchmark(compiler, "Shuffled 1-8 draws", martini::test::shuffled());
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return EXIT_FAILURE;
}
