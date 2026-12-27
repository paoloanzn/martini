#include "shader_translation/control_flow.hpp"
#include "shader_translation/dxbc.hpp"
#include "shader_translation/instruction_operands.hpp"
#include "shader_translation/register_values.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <zlib.h>

namespace {
using namespace martini::shader;
void check(bool value) {
    if (!value) {
        throw std::runtime_error("unexpected DXBC result");
    }
}
void rejects(auto parse, std::string_view why) {
    try {
        parse();
    } catch (const Error& e) {
        check(e.what() == why);
        return;
    }
    throw std::runtime_error("accepted invalid data");
}
void testContainer() {
    constexpr std::array<uint8_t, 3> data = {1, 2, 3};
    const std::array parts = {Part{"DXIL", data}, Part{"DXIL", {}}, Part{"PRIV", data}};
    auto blob = build(parts);
    blob[6] = 75;
    blob[22] = 4;
    blob.push_back(1);
    auto parsed = Container::parse(blob);
    check(parsed.major == 1 && parsed.minor == 4 && parsed.digest[2] == 75);
    check(parsed.parts.size() == 3 && !parsed.part("ACCC"));
    check(parsed.part("DXIL")->offset == 44 && parsed.parts[1].offset == 55);
    check(std::ranges::equal(parsed.part("DXIL")->data, data));
    check(Container::parse(build({})).parts.empty());
    for (size_t n = 0; n < blob.size() - 1; ++n) {
        rejects([&] { Container::parse(Bytes(blob).first(n)); },
                n < 32 ? "not DXBC" : "container size disagrees with data");
    }
    blob[48] = 255;
    rejects([&] { Container::parse(blob); }, "part data out of bounds");
    blob[32] = 255;
    rejects([&] { Container::parse(blob); }, "part header out of bounds");
    blob[29] = 1;
    rejects([&] { Container::parse(blob); }, "implausible part count");
    blob[29] = 0;
    blob[24] = 32;
    rejects([&] { Container::parse(blob); }, "truncated");
}
std::vector<Instruction> decodeWords(std::initializer_list<uint32_t> code) {
    return decode({reinterpret_cast<const uint8_t*>(code.begin()), code.size() * 4});
}
void testDecoder() {
    constexpr uint32_t stop = 0xbf810000, branch = 0xbf820001, conditional = 0xbf840001;
    auto reached = decodeWords({branch, 0xffffffff, stop, 0xffffffff});
    check(reached.size() == 2 && reached.front().target == 8 && reached.back().offset == 8);
    check(decodeWords({conditional, stop, stop}).size() == 3);
    check(decodeWords({0xbf82ffff}).size() == 1);
    auto literal = decodeWords({0x7e0000ff, 0xffffffff, stop});
    check(literal.size() == 2 && literal[0].length == 2 && literal[0].encoding == Encoding::vop1);
    auto image = decodeWords({0xf0000007, 0, 0, 0, 0, stop});
    check(image[0].length == 5 && image[0].opcode == 128);
    rejects([&] { decodeWords({branch, stop}); }, "branch target outside the code");
    rejects([&] { decodeWords({conditional, 0x7e0000ff, stop, stop}); },
            "a branch lands inside an instruction");
    rejects([&] { decodeWords({0xf0000007}); }, "instruction runs past the end of the code");
    rejects([&] { decodeWords({0xdc00c000, 0}); }, "reserved FLAT segment");
    auto far = decodeWords({0xbe801f00, 0x8000ff00, 20, 0x82018001, 0xbe802000, 0xffffffff, stop});
    check(far.back().offset == 24 && far[3].target == 24);
    auto entered = decodeWords(
        {conditional, 0xbe801f00, 0x8000ff00, 20, 0x82018001, 0xbe802000, 0xffffffff, stop});
    check(entered.back().flow == Instruction::stop && entered.back().offset == 20);
}
void testFlow() {
    constexpr uint32_t stop = 0xbf810000, branch = 0xbf840001;
    auto graph = controlFlow(decodeWords({branch, 0xbf800000, stop}));
    check(graph.blocks.size() == 3 && graph.blocks[0].exit == Block::branch &&
          graph.blocks[2].predecessors == std::vector<size_t>{0, 1});
    check(graph.dominator[2] == 0 && graph.order.front() == 0);
    auto empty = controlFlow(decodeWords({0xbf840000, stop}));
    check(empty.blocks.size() == 2 && empty.blocks[0].last == 0 &&
          empty.blocks[0].exit == Block::jump);
    auto split = controlFlow(decodeWords({branch, 0xbf820000, 0xbf84fffe, stop}));
    check(split.blocks.size() == 5 && split.blocks.back().offset == 4);
    check(split.blocks[0].targets[1] == 4 && split.blocks[4].targets[0] == 2 &&
          split.blocks[2].targets[1] == 3);
    rejects([&] { controlFlow(decodeWords({0xbf82ffff})); }, "a branch to the program entry");
}
void testRegisterValues() {
    auto buildWords = [](std::initializer_list<uint32_t> words, bool wave64) {
        return buildValues({reinterpret_cast<const uint8_t*>(words.begin()), words.size() * 4},
                           wave64, 256);
    };
    for (bool wide : {false, true}) {
        auto joined = buildWords(
            {0xbf060100, 0xbf850001, 0xbe820380, 0x7e000202, 0x7e020200, 0xbf810000}, wide);
        auto& body = joined.bodies.at(2);
        check(body.merges.size() == 1 && body.merges[0].result.reg == 2);
        check(body.operations[0].reads.front().value == body.merges[0].result.value);
        check(body.merges[0].arguments[1] == joined.bodies[1].operations[0].writes[0].value);
        check(std::ranges::any_of(joined.inputs, [](auto input) { return input.reg == 127; }) ==
              wide);
        check(std::ranges::any_of(joined.inputs,
                                  [](auto input) { return input.reg == firstVector; }));
    }
    auto loop = buildWords({0xbe800380, 0x80008100, 0xbf078400, 0xbf85fffd, 0xbf810000}, true);
    check(loop.inputs.empty() && loop.bodies.at(1).merges.size() == 1);
    auto& merge = loop.bodies[1].merges[0];
    auto& step = loop.bodies[1].operations[0];
    check(merge.arguments.size() == 2 && merge.arguments[1] == step.writes[0].value);
    check(step.reads[0].value == merge.result.value && merge.result.reg == 0);
}
void testOperands() {
    auto fields = [](Encoding enc, unsigned opcode, std::initializer_list<uint32_t> words,
                     bool wave64 = false) {
        Instruction ins{enc, opcode, unsigned(words.size())};
        return operands(ins, {reinterpret_cast<const uint8_t*>(words.begin()), words.size() * 4},
                        wave64);
    };
    auto scalar = std::get<ScalarAlu>(fields(Encoding::sop2, 0, {0x0002ff03, 19}));
    check(scalar.dst == Operand{Operand::scalar, 1, 2} &&
          scalar.src[1] == Operand{Operand::literal, 0, 19});
    auto mask = std::get<VectorAlu>(fields(Encoding::vopc, 0, {0x04}, true));
    check(mask.dst.words == 2 && mask.src[0].value == 4 && mask.src[1].kind == Operand::vector);
    auto compact = std::get<VectorAlu>(fields(Encoding::vop1, 1, {0xfa, 0xdeadbeef}));
    check(compact.mode == VectorAlu::row && compact.src[0].value == 239 && compact.rowMask == 13);
    auto global = std::get<FlatAccess>(fields(Encoding::global, 0, {0xffe, 125 << 16}));
    auto flat = std::get<FlatAccess>(fields(Encoding::flat, 0, {0xffe, 125 << 16}));
    check(global.offset == -2 && flat.offset == 2046 && global.addr.words == 2 && !flat.saddr);
    auto exp = std::get<Export>(fields(Encoding::exp, 0, {0xc0b, 0x04030201}));
    check(exp.compressed && exp.done && exp.src[0] == exp.src[1] && !exp.src[2] &&
          exp.src[3].value == 2);
    rejects([&] { operands({Encoding::exp, 0, 2}, {}, false); }, "instruction truncated");
}
void testMeshLayout() {
    // The FSPG metadata gives offsets relative to the mesh user-data base.
    std::array<uint32_t, 22> data = {0x47505346, 0,          24,         48, 0x2c0a0a87,
                                     0xd8d80008, 0x06000001, 0xf8000941, 5,  0xbf810000};
    data[14] = 0x41;
    data[15] = 0x300;
    data[19] = 0x10901;
    auto payload = Bytes(reinterpret_cast<const uint8_t*>(data.data()), sizeof(data));
    auto program = programs(payload).at(0);
    check(program.stage == Program::ms && program.mesh.threads == 128 &&
          program.mesh.localBytes == 24);
    check(program.roots.size() == 1 && program.roots[0].user == 17);
    data[4] = 0x2c0a0887;
    check(programs(payload).at(0).mesh.threads == 0);
}
void testGraphicsLayout() {
    // One two-word root constant followed by a directly indexed sampler heap.
    std::array<uint8_t, 132> data{};
    auto put = [&](size_t pos, uint32_t value) { std::memcpy(data.data() + pos, &value, 4); };
    std::memcpy(data.data(), "FSPG", 4);
    put(4, 1);
    put(8, 4);
    put(12, 48);
    put(16, 0xbf810000);
    put(36, 0x41);
    put(56, 0x901);
    put(68, 0x302);
    put(72, 12);
    put(76, 1);
    put(80, 1);
    put(84, 24);
    put(96, 0x800);
    put(100, 1);
    put(108, 36);
    put(120, 2);
    put(124, 48);
    std::memcpy(data.data() + 128, "RTS0", 4);
    auto program = programs(data).at(0);
    check(program.pixelAddress == 0x302 && program.roots.size() == 2);
    check(program.roots[0].words == 2 && program.roots[1].type == 6 && program.roots[1].user == 11);
    put(72, 13);
    auto gap = programs(data).at(0);
    check(gap.roots.size() == 1 && gap.roots.front().words == 2);
    put(124, 49);
    rejects([&] { programs(data); }, "FSPG root size");
}
void testCompute() {
    std::array<uint8_t, 104> data = {};
    auto put = [&](size_t pos, uint32_t value) { std::memcpy(data.data() + pos, &value, 4); };
    std::memcpy(data.data(), "FSPX", 4);
    put(4, 1);
    put(8, 3);
    put(20, 64);
    put(24, 24);
    put(32, 6);
    put(36, 88);
    put(40, 4);
    put(48, 7);
    put(52, 92);
    put(56, 12);
    put(80, 16 << 16);
    put(84, 3);
    put(88, 0xbf810000);
    put(100, 1);
    auto program = programs(data).at(0);
    check(program.stage == Program::cs && program.vectorRegisters == 32 && program.waveSize == 32);
    check(decode(program.code).size() == 1);
    put(100, 2);
    rejects([&] { programs(data); }, "FSPX code size disagrees");
}
void testNative() {
    std::array<uint8_t, 208> decoded{};
    std::memcpy(decoded.data(), "FSSM", 4);
    decoded[4] = 1;
    decoded[5] = 1;
    decoded[8] = 192;
    decoded[16] = 6;
    constexpr uint64_t absent = 0xdeadbeefdeadbeefULL;
    for (unsigned at : {8, 16, 24, 32, 40, 48, 72}) {
        std::memcpy(decoded.data() + 16 + at, &absent, 8);
    }
    decoded[16 + 96] = 104;
    auto* record = decoded.data() + 16 + 104;
    record[0] = 188;
    record[8] = 4;
    record[0x14] = 32;
    record[0x50] = 16;
    record[0x52] = 64;
    record[84] = 42;
    std::array<uint8_t, 512> part{};
    std::memcpy(part.data() + 24, "XDAT", 4);
    part[28] = 1;
    part[36] = 13;
    part[40] = 48;
    auto* blob = part.data() + 48;
    std::memcpy(blob, "XBCH", 4);
    blob[4] = 3;
    blob[16] = decoded.size();
    uLongf length = part.size() - 72;
    check(compress(blob + 24, &length, decoded.data(), decoded.size()) == Z_OK && length < 232);
    blob[8] = length;
    part[44] = 24 + length;
    auto result = programs(part);
    check(result.size() == 1 && result[0].stage == Program::cs && result[0].code[0] == 42);
    check(result[0].waveSize == 32 && result[0].vectorRegisters == 16 &&
          result[0].scalarRegisters == 4);
    blob[16]--;
    rejects([&] { programs(part); }, "XBCH stream does not inflate to its stated size");
    blob[4] = 2;
    rejects([&] { programs(part); }, "unknown XBCH version");
    part[28] = 65;
    rejects([&] { programs(part); }, "implausible XDAT entry count");
    check(programs({}).empty());
}
} // namespace
int main() {
    try {
        testContainer();
        testNative();
        testCompute();
        testMeshLayout();
        testGraphicsLayout();
        testDecoder();
        testOperands();
        testFlow();
        testRegisterValues();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
