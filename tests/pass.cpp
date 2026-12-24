#include "render_pass/compiler.h"
#include "stream.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <span>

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
    expect_replay(compiler, stream, end, expected);
    stream[repeated + 3] = 32;
    expected.assign(stream.begin(), stream.end() - 1);
    expect_replay(compiler, stream, end, expected);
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

} // namespace
} // namespace martini::test

int main() try {
    martini::PassCompiler compiler(martini::test::handlers());
    martini::test::live_operands(compiler);
    martini::test::state_changes(compiler);
    martini::test::invalid_layouts(compiler);
    std::puts("PASS: native replay, live operands, state changes, boundaries and fallback");
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return EXIT_FAILURE;
}
