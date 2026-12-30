#include "shader_translation/control_flow.hpp"
#include "shader_translation/dxbc.hpp"
#include "shader_translation/instruction_operands.hpp"
#include "shader_translation/metal_program.hpp"
#include "shader_translation/register_values.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
void testRootAddressPair() {
    // Copy low/high separately, set the stride in the high word, then
    // issue a scalar load. A write to the NULL scalar register has no result.
    const uint32_t words[] = {0xbefd0381, 0xbe83030c, 0xbe82030b, 0xbe8c0302, 0x880dff03,
                              0x10000,    0xbe8e03c1, 0xbe8f0380, 0xf4200006, 0xfa000000,
                              0x7e080200, 0xf80000cf, 0x04040404, 0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 8);
    RootParameter address{1, 0, 2, 0, 11, 3};
    auto src = metalProgram(Program::vs, ssa, {&address, 1});
    check(src.buffers.size() == 1 && src.buffers.front().direct && src.buffers.front().slot == 3);
    check(src.source.contains("ranges[1][1]") && src.source.contains("read32(b0"));
}
void testVertexHalfExports() {
    // Two packed words carry the four channels of row 8. The next row has
    // its own export, one low half per word, even if it shares a packed slot.
    const uint32_t words[] = {0x7e080280, 0x7e0a0281, 0xf800020f, 0x04040504, 0xf800021f,
                              0x05050505, 0xf80008cf, 0x04040404, 0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 8);
    ParameterOutput rows[] = {{6, 8, 0, 3, {33, 34, 35, 36, 37, 38, 39, 40}}, {6, 9, 1, 1}};
    auto translate = [&] {
        return metalProgram(Program::vs, ssa, {}, 0, {}, {}, 0, false, false, rows);
    };
    auto vs = translate();
    check(vs.parameters == 0x300u);
    check(vs.source.contains("half4 p8 [[user(locn8)]];"));
    check(vs.source.contains("half4 p9 [[user(locn9)]];"));
    check(vs.source.contains("out.p8[1]=as_type<half2>(") && vs.source.contains(")[1];"));
    check(vs.source.find("out.p9[0]=") == vs.source.rfind("out.p9[0]="));
    rows[0].halves = {};
    rejects([&] { translate(); }, "missing packed output signature");
    rows[0].flags = 0;
    check(translate().source.contains("float4 p8 [[user(locn8)]];"));
}
void testPixelCoverage(bool wave64) {
    // v_cmpx_gt_f32 1.0, v0 keeps only the first column. An empty wave takes
    // the null export, but mixed waves reach the color or depth export.
    auto masked = [&](uint32_t second) {
        const uint32_t words[] = {0x7e0802f2, 0x7c2800f2, 0xbf880005, 0xf800000f,
                                  0x04040404, second,     0x04040404, 0xbf810000,
                                  0xf8001890, 0,          0xbf810000};
        auto values =
            buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, wave64, 8);
        auto mask = values.bodies.at(0).operations.at(1).writes.front().value;
        auto source = metalProgram(Program::ps, values, {}, 1u << 8).source;
        auto guard = "if(!((t" + std::to_string(mask) + "!=0u)))discard_fragment();";
        auto first = source.find(guard);
        check(first != std::string::npos && source.find("out.c0[0]=") < first);
        return first != source.rfind(guard);
    };
    check(masked(0xf800181f));  // MRT1 with valid mask
    check(masked(0xf8001881));  // MRTZ with valid mask
    check(!masked(0xf800081f)); // DONE alone does not supply coverage
}
void testFlatHalfInputs() {
    // A flat MOV returns the bits of a whole word, not the float value of
    // a converted half. The packed high channel can live on a different row.
    const uint32_t words[] = {0xc81a0002, 0xf800080f, 0x06060606, 0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 8);
    PixelInput input{9, 15, 0, 9};
    auto translate = [&] { return metalProgram(Program::ps, ssa, {}, 0, {}, {&input, 1}); };
    auto low = translate();
    check(low.attributes == (1u << 9));
    check(low.source.contains("half4 p9 [[user(locn9), flat]];"));
    check(low.source.contains("uint(as_type<ushort>(in.p9[0]))"));
    input.flags = 25;
    input.halves = {37, 41};
    auto packed = translate();
    check(packed.attributes == (3u << 9));
    check(packed.source.contains("half4 p10 [[user(locn10), flat]];"));
    check(packed.source.contains("uint(as_type<ushort>(in.p10[0]))<<16u"));
    input.flags = 1;
    check(translate().source.contains("float4 p9 [[user(locn9), flat]];"));
}
void testRasterSavedMaskReuse() {
    // s18:s19 hold saved EXEC on the bypass and two buffer words on the
    // other path. The shift and AND after the join must see the actual words.
    uint32_t words[] = {0xf4080504, 0xfa000000, 0xf420060a, 0xfa000000, 0xbe92047e, 0xbf068018,
                        0xbf850002, 0xf424048a, 0xfa0003a0, 0x8f128512, 0x87138113, 0x7e080213,
                        0x7e0a0212, 0xf800080f, 0x04050405, 0xbf810000};
    auto translate = [&](bool mixed) {
        auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 48);
        RootParameter table{3, 0, 1, 0, 8, 0};
        auto source = metalProgram(Program::ps, ssa, {&table, 1}).source;
        auto& joins = ssa.bodies.at(2).merges;
        check(joins.size() == 2 && joins[0].result.reg == 18 && joins[1].result.reg == 19);
        auto lo = std::to_string(joins[0].result.value);
        auto hi = std::to_string(joins[1].result.value);
        if (mixed) {
            check(source.contains("edge" + lo + "=maskBits"));
            check(source.contains("edge" + hi + "=0u;"));
            check(source.contains("(t" + lo + "<<(5u&31u))"));
            check(source.contains("(t" + hi + "&1u)"));
        } else {
            check(source.contains("(maskBits" + lo + "<<(5u&31u))"));
            check(source.contains("(0u&1u)"));
        }
    };
    translate(true);
    // Two actual predicates still merge as a lane mask.
    words[7] = 0xbe9204c1;
    words[8] = 0xbf800000;
    translate(false);
}
void testExposureInterval() {
    // A two-dword CBV read at 0x3a0. Replace only the high dword with the
    // measured step and leave the stock translation free of the extra root.
    const uint32_t words[] = {0xf4080504, 0xfa000000, 0xf424048a, 0xfa0003a0, 0x7e080213,
                              0x7e0a0212, 0xf800080f, 0x04050405, 0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 48);
    RootParameter table{3, 0, 1, 0, 8, 0};
    auto stock = metalProgram(Program::ps, ssa, {&table, 1});
    auto measured = metalProgram(Program::ps, ssa, {&table, 1}, 0, {}, {}, 0, false, false, {},
                                 nullptr, {}, 0x3a4u);
    check(!stock.frameSeconds && stock.source.contains("0u+932u"));
    check(measured.frameSeconds && measured.needsRoots());
    check(measured.source.contains("0u+928u") && measured.source.contains("roots[127]") &&
          !measured.source.contains("0u+932u"));
}
void testLoopBindings() {
    // Synthetic PS: visit [start,end), reading texture and sampler numbers
    // from a table of pairs. Return the last sample, or black on an empty range.
    const uint32_t words[] = {0xf4080504, 0xfa000000, 0xf424048a, 0xfa000000, 0x7e0402f0,
                              0x7e0602f0, 0x7e080280, 0x7e0a0280, 0x7e0c0280, 0x7e0e0280,
                              0xbf0a1312, 0xbf84000e, 0x8f098312, 0xf424070a, 0x12000008,
                              0x8f1e851c, 0x8f1f841d, 0xf40c0806, 0x3c000000, 0xf4080a07,
                              0x3e000000, 0xf09c0f08, 0x1480402,  0x80128112, 0xbf0a1312,
                              0xbf85fff2, 0xf800080f, 0x7060504,  0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 48);
    RootParameter roots[] = {{3, 0, 1, 0, 8, 0}, {5, 0, 1, 0, 12, 252}, {6, 0, 1, 0, 14, 254}};
    auto result = metalProgram(Program::ps, ssa, roots);
    check(result.loopBindings.size() == 2 && result.images.empty() &&
          result.samplerIndices.empty());
    auto data = [](unsigned src, unsigned at) {
        check(src == 0 && at % 4 == 0);
        return at / 4 + 5;
    };
    auto& tex = result.loopBindings[0];
    auto& sampler = result.loopBindings[1];
    check(!tex.nextLimit && !sampler.nextLimit);
    check(tex.buffer == 27 && !tex.sampler && sampler.buffer == 26 && sampler.sampler);
    check(tex.first.evaluate(0, data) == 5 && tex.end.evaluate(0, data) == 6);
    check(tex.image.origin.index.evaluate(5, data) == 17 * 32);
    check(sampler.image.origin.index.evaluate(5, data) == 18 * 16);
    // Introduce a raw load using s[2:3] ahead of the same loop. Slot 26
    // is now the page map and the second loop argument must move to 25.
    std::vector<uint32_t> withMemory{0xf4000b81, 0xfa000000};
    withMemory.append_range(words);
    auto withRaw = buildValues(
        {reinterpret_cast<const uint8_t*>(withMemory.data()), withMemory.size() * 4}, true, 48);
    auto mixed = metalProgram(Program::ps, withRaw, roots);
    check(mixed.globalMemory && mixed.loopBindings[1].buffer == 25 &&
          mixed.source.contains("items26 [[buffer(25)]]"));
    // Both vertex entry points have to forward the loop tables to runVertex.
    // Export position instead of the pixel color, keeping the remapped slot.
    withMemory[withMemory.size() - 3] = 0xf80000cf;
    auto vertex = metalProgram(
        Program::vs,
        buildValues({reinterpret_cast<const uint8_t*>(withMemory.data()), withMemory.size() * 4},
                    true, 48),
        roots);
    check(vertex.source.contains("struct Item27{") &&
          vertex.source.contains("constant Item26* items26){Raster out=") &&
          vertex.source.contains("items26 [[buffer(25)]]){return runVertex(") &&
          vertex.source.contains("items26 [[buffer(25)]]){\nuint first=") &&
          vertex.source.contains(",items27,items26);"));
}
void testNextRecordBindings() {
    // s22 = i + 1. Only a taken s22 < end path can read either descriptor.
    const uint32_t words[] = {
        0xf4080504, 0xfa000000, 0xf424048a, 0xfa000000, 0x7e0402f0, 0x7e0602f0, 0x7e080280,
        0x7e0a0280, 0x7e0c0280, 0x7e0e0280, 0xbf0a1312, 0xbf840011, 0x80168112, 0xbf0a1316,
        0xbf84000b, 0x8f098316, 0xf424070a, 0x12000008, 0x8f1e851c, 0x8f1f841d, 0xf40c0806,
        0x3c000000, 0xf4080a07, 0x3e000000, 0xf09c0f08, 0x1480402,  0x80128112, 0xbf0a1312,
        0xbf85ffef, 0xf800080f, 0x7060504,  0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, true, 48);
    RootParameter roots[] = {{3, 0, 1, 0, 8, 0}, {5, 0, 1, 0, 12, 252}, {6, 0, 1, 0, 14, 254}};
    auto result = metalProgram(Program::ps, ssa, roots);
    check(result.loopBindings.size() == 2);
    for (auto& table : result.loopBindings) {
        check(table.nextLimit == table.end);
        auto data = [](unsigned src, unsigned at) {
            check(src == 0 && at % 4 == 0);
            return at / 4 + 5;
        };
        check(table.image.origin.index.evaluate(5, data) == (table.sampler ? 20 * 16 : 19 * 32));
    }
}
void testDescriptorPaths() {
    // s6 + 8 is the byte address of an index in a CBV at slot one.
    // Shift the index by 5 for the resource heap's 32-byte stride.
    uint32_t words[] = {0x81078806, 0xf42001c4, 0x0e000000, 0x8f078507, 0xf40c0406,
                        0x0e000000, 0xf0000108, 0x00040200, 0xbf810000};
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.vectorRegisters = 8;
    p.threads = {8, 4, 1};
    p.configuration = (2u << 11);
    p.roots = {{0, 0, 1, 0, 6, 0}, {1, 0, 2, 0, 8, 1}, {5, 0, 1, 0, 12, 2}};
    p.code.resize(sizeof(words));
    std::memcpy(p.code.data(), words, sizeof(words));
    auto result = computeProgram(p, buildValues(p.code, false, 8));
    check(result.rayPath == MetalProgram::RayPath::none);
    check(result.images.size() == 1 && result.buffers.size() == 1 && result.buffers[0].direct &&
          result.buffers[0].slot == 1);
    auto& ix = result.images[0].origin.index;
    check(ix.user == 6);
    auto read = [](unsigned source, unsigned at) {
        check(source == 0);
        return at + 1;
    };
    check(ix.evaluate(28, read) == 37 * 32);
    check(ix.evaluate(0xfffffffcu, read) == 5 * 32);
}
void testBvhCounters(Program p) {
    using Layout = BvhCounterLayout;
    // The highest valid base must fit even when several instructions share
    // the final overflow row. The instruction writes back to its node VGPR.
    std::vector<uint32_t> words;
    for (unsigned i = 0; i <= Layout::sites; ++i) {
        words.insert(words.end(), {0xf1980f01, 0});
    }
    words.push_back(0xbf810000);
    p.code.resize(words.size() * sizeof(uint32_t));
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto values = buildValues(p.code, false, 16);
    auto emit = [&](unsigned base) {
        return computeProgram(p, values, nullptr, {.rayCounters = base}).source;
    };
    constexpr unsigned base = Layout::capacity - Layout::stride;
    auto source = emit(base);
    check(source.contains("bvhCounts [[buffer(22)]]") == builderRuns());
    if (!builderRuns()) {
        check(!source.contains("countBvhNode"));
        return;
    }
    auto row = [](unsigned at) { return "countBvhNode(bvhCounts+" + std::to_string(at) + "u,"; };
    auto start = source.find("bvhIntersect(memoryMap");
    auto first = source.find(row(base));
    auto last = row(Layout::capacity - Layout::words);
    auto tail = source.find(last);
    check(start < first && first < source.find("v[0]=hit[0]", start));
    check(tail != std::string::npos && source.find(last, tail + 1) != std::string::npos);
    check(!source.contains(row(Layout::capacity)));
    rejects([&] { emit(1); }, "invalid BVH counter offset");
    rejects([&] { emit(Layout::capacity); }, "invalid BVH counter offset");
}
void testRayPath() {
    // One image_bvh_intersect_ray with overlapping input and result registers.
    uint32_t words[] = {0xf1980f01, 0, 0xbf810000};
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.vectorRegisters = 16;
    p.threads = {8, 1, 1};
    p.code.resize(sizeof(words));
    std::memcpy(p.code.data(), words, sizeof(words));
    auto result = computeProgram(p, buildValues(p.code, false, 16));
    using RayPath = MetalProgram::RayPath;
    check(result.querySources.empty());
    check(!result.source.contains("bvhCounts"));
    testBvhCounters(p);
    check((result.rayPath == RayPath::software) == builderRuns());
    check(result.source.contains("bvhIntersect(memoryMap") == builderRuns());
    if (!builderRuns()) {
        check(result.source.contains("uint4 hit=kind<4u"));
        check(result.rayPath ==
              (result.source.contains("extent*0.996f") ? RayPath::synthetic : RayPath::emptyNode));
    }
}
MetalProgram translated(std::initializer_list<uint32_t> words,
                        const std::vector<RootParameter>& roots) {
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.vectorRegisters = 8;
    p.threads = {8, 1, 1};
    p.roots = roots;
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.begin(), p.code.size());
    return computeProgram(p, buildValues(p.code, false, 8));
}
void testBufferGuards() {
    // Index the heap with the low bits of s6 only on one arm of (s6 & 64) == 0.
    const std::vector<RootParameter> roots{{0, 0, 2, 0, 6, 0}, {5, 0, 1, 0, 12, 1}};
    auto load = [&](uint32_t branch, uint32_t compare) {
        return translated({0x8704c006, compare, branch, 0x87058f06, 0x8f058505, 0xf4080006,
                           0x0a000000, 0xbf810000},
                          roots);
    };
    auto zero = load(0xbf840004, 0xbf068004);
    auto set = load(0xbf850004, 0xbf068004);
    check(zero.bufferGuards.size() == 1 && set.bufferGuards.size() == 1);
    for (unsigned word = 0; word < 256; ++word) {
        check(zero.bufferGuards[0].accepts(word) == !(word & 64));
        check(set.bufferGuards[0].accepts(word) == bool(word & 64));
    }
    check(load(0xbf840004, 0xbf068007).bufferGuards.empty());
    auto merged =
        translated({0x8704c006, 0xbf068004, 0xbf840004, 0x87058f06, 0x8f058505, 0xf4080006,
                    0x0a000000, 0x87058f06, 0x8f058505, 0xf4080006, 0x0a000000, 0xbf810000},
                   roots);
    check(merged.buffers.size() == 1 && merged.bufferGuards.empty());
}
void testLaneTransfers() {
    // v_writelane_b32 v2,s0,3 followed by a variable-index read must
    // preserve v2 on every other lane, even if EXEC has narrowed.
    uint32_t words[] = {0xd7610002, 0x02010600, 0xd7600007, 0x02000902, 0xbf810000};
    auto values = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, false, 8);
    const std::vector<RootParameter> roots{{0, 0, 5, 0, 0, 0}};
    auto pixel = metalProgram(Program::ps, values, roots);
    check(pixel.source.contains("pixelLane==(3u&31u)") && pixel.source.contains("simd_shuffle("));
    // Packed shifts select the two halves independently; FMAC also
    // consumes both halves of the old destination, not a third operand.
    auto packed = translated({0x78040300, 0xcc054003, 0x1a020300, 0xbf810000}, {});
    check(packed.source.contains("v[2]>>16u") && packed.source.contains("v[2]>>0u") &&
          packed.source.contains("v[1]>>16u") && packed.source.contains("&15u)"));
}
void testFragmentReduction(bool wave64, uint32_t opcode, std::string reduction) {
    // Save EXEC to s4[:s5], mask the seed and combine pairs, quads, octets and rows.
    auto op = opcode << 25;
    auto seed = opcode == 19 ? 0x001200c1u : 0x00120080u; // UINT_MAX for min, zero otherwise
    std::vector<uint32_t> code{wave64 ? 0xbe8425c1u : 0xbe843dc1u,
                               0xd5010001,
                               seed,
                               op | 0x202e9,
                               0xde54c101,
                               op | 0x202e9,
                               0x93601201,
                               op | 0x202e9,
                               0x00092401,
                               op | 0x202fa,
                               0xff094001,
                               0xd7780002,
                               0x02010101,
                               op | 0x20302};
    const std::initializer_list<uint32_t> crossHalf{0xd7600006, 0x00014101, op | 0x20206};
    if (wave64) {
        code.insert(code.end(), crossHalf);
    }
    code.insert(code.end(), {0xd7600006, 0x00010101, wave64 ? 0xbefe0404u : 0xbefe0304u, 0x7e080206,
                             0xf800080f, 0x04040404, 0xbf810000});
    auto translate = [&](const auto& words) {
        return buildValues({reinterpret_cast<const uint8_t*>(words.data()), words.size() * 4},
                           wave64, 8);
    };
    auto graph = translate(code);
    auto id = graph.bodies.at(0).operations.at(1).writes.front().value;
    auto source = metalProgram(Program::ps, graph).source;
    check(source.contains(reduction + "(t" + std::to_string(id) + ");"));
    // Sparse fragment groups need not have a physical lane zero.
    check(!source.contains("ushort(0u&31u)"));
    auto reject = [&](auto change) {
        auto altered = code;
        change(altered);
        auto invalid = metalProgram(Program::ps, translate(altered)).source;
        check(!invalid.contains("simd_min(") && !invalid.contains("simd_max(") &&
              !invalid.contains("simd_or("));
    };
    reject([](auto& w) { w[0] ^= 0x41; });      // Partial EXEC, not the whole wave
    reject([](auto& w) { w[4] = 0xfac68801; }); // DPP8 identity misses half the lanes
    reject([](auto& w) { w[2] ^= 0x41; });      // Wrong neutral element
    reject([&](auto& w) { w[5] = ((opcode == 19 ? 20u : 19u) << 25) | 0x202e9; });
    // Repeat the full EXEC write mid-tree. The root and seed now use different definitions.
    reject([](auto& w) { w.insert(w.begin() + 5, w[0] + (4u << 16)); });
    if (wave64) {
        reject([](auto& w) { w[15] = 0x00010101; }); // Only the low half
    } else {
        reject([&](auto& w) { w.insert(w.begin() + 14, crossHalf); }); // No lane 32
    }
}
void testScaledIndex() {
    // s_mulk_i32 reads the old s6. s_addk_i32 sign extends its immediate.
    auto program = translated({0xb8060020, 0xb786fffc, 0xf42001c4, 0x0c000000, 0x8f078507,
                               0xf40c0406, 0x0e000000, 0xf0000108, 0x00040200, 0xbf810000},
                              {{0, 0, 1, 0, 6, 0}, {1, 0, 2, 0, 8, 1}, {5, 0, 1, 0, 12, 2}});
    check(program.images.size() == 1);
    auto& ix = program.images[0].origin.index;
    check(ix.user == 6);
    auto read = [](unsigned source, unsigned at) {
        check(source == 0);
        return at;
    };
    check(ix.evaluate(2, read) == 60u * 32u);
    check(ix.evaluate(0, read) == 0xffffff80u);
}
void testSplitTileReduction() {
    // Lane zero clears two words. All lanes reduce both words, then only
    // lane zero reads them in a successor. Each barrier must ignore EXEC.
    constexpr uint32_t wait = 0xbf8cc07f, barrier = 0xbf8a0000;
    auto translate = [](unsigned wave, unsigned rows, uint32_t sync, uint32_t reduce) {
        uint32_t code[] = {0xbefe0481,  0xd8380100, 0x00000000, 0xbefe04c1, sync,
                           reduce | 4u, 0x00000100, reduce,     0x00000200, 0xbefe0481,
                           sync,        0xbf880002, 0xd8dc0100, 0x04000000, 0xbf810000};
        Program p{};
        p.stage = Program::cs;
        p.threads = {8, rows, 1};
        p.waveSize = wave;
        p.vectorRegisters = 8;
        p.configuration = 1u << 15;
        p.code.resize(sizeof(code));
        std::memcpy(p.code.data(), code, sizeof(code));
        return computeProgram(p, buildValues(p.code, wave == 64, 8)).source;
    };
    constexpr std::string_view fence = "\nthreadgroup_barrier(mem_flags::mem_threadgroup);\n";
    // ds_or_b32, ds_min_u32, ds_max_u32
    for (auto op : {0xd8280000u, 0xd81c0000u, 0xd8200000u}) {
        auto src = translate(64, 8, wait, op);
        auto first = src.find(fence), last = src.rfind(fence);
        check(src.rfind("atomic_store_explicit(lds") < first && first < src.find("atomic_fetch_"));
        check(src.rfind("atomic_fetch_") < last && last < src.find("previous=0u;pc="));
        check(src.contains("atomic_load_explicit(lds") &&
              src.find("previous=0u;pc=") < src.find("atomic_load_explicit(lds"));
        check(src.find(fence, first + 1) == last);
        check(src == translate(64, 8, barrier, op));
        check(!translate(64, 4, wait, op).contains(fence));
        check(!translate(32, 4, wait, op).contains(fence));
    }
}
void testWaveVotes() {
    // v_cmp_gt_u32 32, v0 and v_cndmask_b32 v1, 0, v0, vcc.
    constexpr uint32_t cmp = 0x7d8800a0, select = 0x02020080, end = 0xbf810000;
    auto source = [](std::initializer_list<uint32_t> words, bool enabled = true, unsigned wave = 64,
                     unsigned lanes = 64, unsigned lds = 0) {
        Program p{};
        p.stage = Program::cs;
        p.waveSize = wave;
        p.vectorRegisters = 8;
        p.threads = {lanes, 1, 1};
        p.configuration = lds << 15;
        p.code.resize(words.size() * 4);
        std::memcpy(p.code.data(), words.begin(), p.code.size());
        ComputeOptions options;
        options.waveVotes = enabled;
        return computeProgram(p, buildValues(p.code, wave == 64, 8), nullptr, options).source;
    };
    auto local = source({cmp, select, end});
    check(local.contains("s[106]=test?~0u:0u;") && local.contains("s[107]=test?~0u:0u;"));
    check(!local.contains("threadgroup_barrier(") && !local.contains("simd_or("));
    auto original = source({cmp, select, end}, false);
    check(original.contains("votes[0]") && !original.contains("voteBase"));
    // Reusing VCC as selector and as data in the same instruction requires
    // the whole ballot. A partial second half must still contribute its bits.
    auto both = source({cmp, 0x0202006a, end}, true, 64, 37);
    auto barrier = both.find("threadgroup_barrier(");
    auto upper = both.find("s[107]=count>32u?votes[voteBase+1u]:0u;");
    auto toggle = both.find("voteBase^=2u;");
    check(both.find("votes[voteBase+(tid>>5u)]=vote") < barrier &&
          barrier == both.rfind("threadgroup_barrier(") && barrier < upper && upper < toggle &&
          toggle != std::string::npos);
    // A selector at s[105:106] reads VCC_LO from upper lanes. Conversely
    // a compare into s[105:106] can feed two aligned but shifted selectors.
    auto oddUse = source({cmp, select, 0xd5010002, 0x01a60080, end});
    auto oddDef = source({0xd4c40069, 0x000200a0, 0xd5010002, 0x01a20080, select, end});
    check(oddUse.contains("s[106]=votes[voteBase];") && oddUse.contains("?s[106]:s[105]"));
    check(oddDef.contains("s[105]=votes[voteBase];") && oddDef.contains("?s[105]:s[104]"));
    // A branch or a join on another path must reject the lane-only rewrite.
    auto branch = source({cmp, select, 0xbf860001, select, end});
    auto join = source({cmp, select, 0xbf880001, cmp, select, end});
    check(branch.contains("simd_or(") && !join.contains("test?~0u:0u"));
    check(source({cmp, select, end}, true, 64, 128).contains("s[107]=test?~0u:0u;"));
    check(source({cmp, select, end}, true, 32, 32) == source({cmp, select, end}, false, 32, 32));
    check(source({cmp, select, end}, true, 64, 128, 1) ==
          source({cmp, select, end}, false, 64, 128, 1));
}
void testFullShared() {
    uint32_t words[] = {0xbf8a0000, 0xbf810000};
    Program p{};
    p.stage = Program::cs;
    p.vectorRegisters = 8;
    p.threads = {9, 9, 1};
    p.configuration = 64u << 15;
    p.code.resize(sizeof(words));
    std::memcpy(p.code.data(), words, sizeof(words));
    for (unsigned wave : {32u, 64u}) {
        p.waveSize = wave;
        auto program = computeProgram(p, buildValues(p.code, wave == 64, 8));
        check(program.source.contains("lds[8192]") &&
              program.source.contains("uint saved=saving?") &&
              program.source.contains("lds[tid]=saved") &&
              !program.source.contains("threadgroup uint votes"));
    }
}
void testAtomicResults() {
    const std::vector<RootParameter> roots{{3, 0, 1, 0, 8, 0}};
    // A replacement and compare word are a single 32-bit exchange.
    auto cas = translated({0xf40c0404, 0xfa000000, 0xf0402310, 0x00040400, 0xbf810000}, roots);
    check(cas.images.size() == 1 && !cas.images[0].wideAtomic && !cas.atomicLocks);
    check(cas.source.contains("atomic_compare_exchange_weak") &&
          cas.source.contains("compare=v[5]") && cas.source.contains("expected.x==compare"));
    // A returning 64-bit max needs a read-modify-write; native atomic_max is void.
    uint32_t words[] = {0xf40c0404, 0xfa000000, 0xf05c2308, 0x00040400, 0xbf810000};
    auto values = buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, false, 8);
    auto pixel = metalProgram(Program::ps, values, roots);
    check(pixel.images.size() == 1 && pixel.images[0].wideAtomic && pixel.atomicLocks);
    check(pixel.source.contains("thread_scope_device") && pixel.source.contains("=pair;") &&
          !pixel.source.contains(".atomic_max("));
}
void testByteOrBinding() {
    constexpr uint32_t bitOr = 0xf0640108, returning = bitOr | 0x2000, add = 0xf0440108;
    const std::vector<RootParameter> roots{{3, 0, 1, 0, 8, 0}};
    auto eligible = [&](uint32_t a, uint32_t b) {
        uint32_t words[]{0xf40c0404, 0xfa000000, a, 0x00040400, b, 0x00040400, 0xbf810000};
        auto values =
            buildValues({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, false, 8);
        auto pixel = metalProgram(Program::ps, values, roots);
        check(pixel.images.size() == 1 && pixel.images[0].atomic);
        check(pixel.source.contains("tex0.atomic_fetch_or("));
        return pixel.images[0].byteOr;
    };
    check(eligible(bitOr, bitOr));
    for (auto op : {returning, add}) {
        check(!eligible(bitOr, op) && !eligible(op, bitOr));
    }
    auto cs = translated({0xf40c0404, 0xfa000000, bitOr, 0x00040400, 0xbf810000}, roots);
    check(cs.images.size() == 1 && !cs.images[0].byteOr);
}
void testImageViewControls() {
    // s[16:23] is a direct image. Mips follow the last address component,
    // not the extra Y coordinate used to represent Metal height-one views.
    auto image = [](uint32_t operation, uint32_t operands = 0x00040400u) {
        return translated({0xf40c0404, 0xfa000000, operation, operands, 0xbf810000},
                          {{3, 0, 1, 0, 8, 0}});
    };
    auto line = image(0xf0040100);
    check(line.source.contains("texture2d<float,access::read>") &&
          line.source.contains("tex0.read(uint2(v[0],0u),v[1])"));
    auto array = image(0xf0040120);
    check(array.source.contains("texture2d_array<float,access::read>") &&
          array.source.contains("tex0.read(uint2(v[0],0u),v[1],v[2])"));
    auto size = image(0xf0380f20);
    check(size.imageWords && size.source.contains("tex0.get_array_size()") &&
          size.source.contains("imageWords[0].w&0x100000u"));
    auto store = image(0xf0200520, 0x80040400);
    check(store.source.contains("float(as_type<half2>(v[4])[1])") &&
          store.source.contains("uint2(v[0],0u),v[1]"));
    rejects([&] { image(0xf0200020); }, "an image store of no channel");
    auto volume = image(0xf0000110);
    if (volume.imageWords) {
        check(volume.source.contains("imageWords[viewCount+0u].x") &&
              volume.source.contains("pos.z<bounds.y") &&
              volume.source.contains("pos.z+=bounds.x"));
    }
}
void testSamplingOperands() {
    // s[16:23] texture, s[24:27] sampler. v0 is either a packed texel
    // displacement or the first gradient. Coordinates occupy the next VGPRs.
    auto sample = [](uint32_t op, uint32_t addr, uint32_t first = 0x7e000281u) {
        return translated(
            {0xf40c0404, 0xfa000000, 0xf4080604, 0xfa000020, first, op, addr, 0xbf810000},
            {{3, 0, 1, 0, 8, 0}});
    };
    auto line = sample(0xf09c0100, 0x00c40400);
    check(line.imageWords && line.source.contains(",0.5f),level(max(0.0f,") &&
          line.source.contains("imageWords[viewCount+0u].x"));
    auto offset = sample(0xf0dc0108, 0x00c40400);
    check(offset.source.contains("int2(1,0)") && offset.source.contains("as_type<float>(v[1])"));
    rejects([&] { sample(0xf0dc0108, 0x00c40400, 0x7e000288); }, "a sample offset past -8..7");
    auto grad = sample(0xf08c0108, 0x40c40600);
    check(grad.source.contains("gradient2d(float2(as_type<float>(v[0])") &&
          grad.source.contains("min_lod_clamp(float(as_type<half2>(v[5])[0]))"));
    auto layer = sample(0xf09c1120, 0x00c40400);
    check(layer.source.contains("/float(tex0.get_width())") &&
          !layer.source.contains("/float(tex0.get_height())") &&
          layer.source.contains("toUnsigned(rint(as_type<float>(v[1])))"));
    // An immediate sampler supplies -0.5 even when image_sample has no bias operand.
    auto tiled = [](uint32_t op, uint32_t filter) {
        uint32_t words[]{0xf40c0404, 0xfa000000, 0xbe980380, 0xbe9903ff, 0x00c00000, 0xbe9a03ff,
                         filter,     0xbe9b0380, op,         0x00c40400, 0xbf810000};
        Program p{};
        p.stage = Program::cs;
        p.waveSize = 32;
        p.vectorRegisters = 8;
        p.threads = {8, 4, 1};
        p.roots = {{3, 0, 1, 0, 8, 0}};
        p.code.resize(sizeof(words));
        std::memcpy(p.code.data(), words, sizeof(words));
        return computeProgram(p, buildValues(p.code, false, 8)).source;
    };
    check(tiled(0xf0800108, 0x18503f80).contains("exp2(-0.50000000f)"));
    check(tiled(0xf0940108, 0x18503f80).contains("+(-0.50000000f)"));
    check(!tiled(0xf0800108, 0x18500000).contains("exp2(-0.50000000f)"));
    check(!tiled(0xf09c0108, 0x18503f80).contains("exp2(-0.50000000f)"));
}
void testRawBufferOperations() {
    auto buffer = [](uint32_t operation, uint32_t operand = 0x80020400u) {
        return translated({0xf4080202, 0xfa000000, operation, operand, 0xbf810000},
                          {{3, 0, 1, 0, 4, 0}});
    };
    auto signedByte = buffer(0xe0240000);
    check(signedByte.source.contains("as_type<int>(read8(b0,") &&
          signedByte.source.contains("<<24u)>>24u"));
    auto signedHalf = buffer(0xe02c0003);
    check(signedHalf.source.contains("as_type<int>(read16(b0,") &&
          signedHalf.source.contains("<<16u)>>16u"));
    auto sub = buffer(0xe0cc4000);
    check(sub.writableBuffers == 1 && sub.source.contains("v[4]=atomic32(") &&
          sub.source.contains("(0u-v[4]),0u,0u"));
    auto compare = buffer(0xe0c44000);
    check(compare.source.contains(",v[4],v[5],9u)"));
    // Explicit R8_UINT -> XYZW supplies 0/0/1 when channels do not exist.
    auto integer = buffer(0xe82b0000, 0x80220400);
    check(integer.source.contains("v[5]=0u|(1u<<16u)") && integer.source.contains("read8(b0,"));
    auto normalized = buffer(0xe80b0000, 0x80220400);
    check(normalized.source.contains("fma(float(((read8(b0,") &&
          normalized.source.contains("v[5]=0u|(0x3c00u<<16u)"));
}
void testMemoryInputs() {
    // s[10:11] are root constants containing a guest pointer; the first load
    // returns the pointer used by the second. Neither address is a heap index.
    auto compute = translated({0xf4040105, 0xfa000000, 0xf4000182, 0xfa000008, 0xbf810000},
                              {{0, 0, 2, 0, 10, 0}});
    check(compute.globalMemory && compute.memoryInputs.empty() && compute.needsRoots());
    check(compute.source.contains("memoryMap [[buffer(26)]]") &&
          compute.source.contains("s[10]=roots[10]"));
    // No declared root supplies s[2:3]. Capture its two inline words even
    // when the unused descriptor table is the only declared root.
    const uint32_t code[] = {0xf4080001, 0xfa000000, 0xbf810000};
    auto values = buildValues({reinterpret_cast<const uint8_t*>(code), sizeof(code)}, false, 256);
    RootParameter table{3, 0, 1, 0, 9, 0};
    auto ps = metalProgram(Program::ps, values, {&table, 1});
    check(ps.globalMemory && ps.constants.empty() && ps.memoryInputs == std::vector<uint8_t>{2});
    check(ps.source.contains("memoryMap [[buffer(26)]]") &&
          ps.source.contains("roots [[buffer(28)]]") &&
          ps.source.contains("guestRead(memoryMap,") && ps.source.contains("roots[2]") &&
          ps.source.contains("roots[3]"));
}
void testBuiltMemory() {
    // Descriptor over root constants s10:s11, high address tag cleared,
    // 16-byte stride. A scalar load may overwrite the descriptor itself.
    std::vector<RootParameter> roots{{0, 0, 2, 0, 10, 0}};
    auto result = translated({0x8701ff0b, 0x0000ffff, 0x8801ff01, 0x00100000, 0xbe80030a,
                              0xbe8203c1, 0xbe8303ff, 0x11014fac, 0xe0302000, 0x80000000,
                              0xe0702000, 0x80000000, 0xf4300000, 0xfa000000, 0xbf810000},
                             roots);
    check(result.globalMemory && result.globalWrites && result.buffers.empty());
    check(result.source.contains("guestWrite(memoryMap,viewAddress(") &&
          result.source.contains("guestRead(memoryMap,viewAddress(") &&
          result.source.contains("uint raw15=") && result.source.contains(",v[0],false)"));
    auto invalidated = translated({0xe1c40000, 0x80000000, 0xe1c80000, 0x80000000, 0xbf810000}, {});
    check(invalidated.buffers.empty() && !invalidated.globalMemory && !invalidated.needsRoots());
}
void testImplicitTable() {
    // Programs without a root signature use the implicit pixel descriptor
    // table at s8, not a guest-memory address supplied through s[8:9].
    const uint32_t shader[] = {0xf40c0604, 0xfa000000, 0x7e040281, 0x7e060281, 0xf0000708,
                               0x80060402, 0xf8000c0f, 0x00000504, 0xbf810000};
    auto ssa = buildValues({reinterpret_cast<const uint8_t*>(shader), sizeof(shader)}, true, 8);
    auto ps = metalProgram(Program::ps, ssa);
    check(!ps.globalMemory && !ps.needsRoots() && ps.images.size() == 1);
}
void testRawDescriptor() {
    // Convert a structured SRD to raw. Only the complete conversion and a
    // plain stride clear are equivalent to this view's untyped byte access.
    const std::vector<RootParameter> roots{{3, 0, 1, 0, 4, 0}};
    auto raw = [&](uint32_t mask) {
        return translated({0xbe880304, 0xbe890380, 0xf4080204, 0xfa000160, 0xbf8cc07f, 0x938cff09,
                           0x000e0010, 0x848c810c, 0x8709ff09, mask, 0x870bff0b, 0xcfffffff,
                           0x930a0c0a, 0x880bff0b, 0x30000000, 0xe0781000, 0x80020007, 0xbf810000},
                          roots);
    };
    auto valid = raw(0xc000ffff);
    check(valid.buffers.size() == 1 && valid.buffers[0].offset == 0x160 &&
          valid.writableBuffers == 1);
    rejects(
        [&] { raw(0xc000fffe); },
        "a descriptor changed after loading: dword 1 masked or merged (s_and_b32 with 0xc000fffe)");
    // Preserve the upper two SRD words when they are saved temporarily in VCC.
    auto saved = translated({0xbe880304, 0xbe890380, 0xf4080204, 0xfa000160, 0xbeea040a, 0xbe8a046a,
                             0xe0781000, 0x80020007, 0xbf810000},
                            roots);
    check(saved.buffers.size() == 1 && saved.buffers[0].offset == 0x160 &&
          saved.writableBuffers == 1);
    auto plain = translated({0xbe880304, 0xbe890380, 0xf4080204, 0xfa000160, 0x8709ff09, 0xc000ffff,
                             0xe0703000, 0x80020005, 0xbf810000},
                            roots);
    check(plain.source.contains("+v[6]") && !plain.source.contains("ulong(v[5])"));
    rejects(
        [&] {
            translated({0xbe880304, 0xbe890380, 0xf4080204, 0xfa000160, 0xbe8a03c0, 0xe0781000,
                        0x80020007, 0xbf810000},
                       roots);
        },
        "a descriptor changed after loading: dword 2 is a constant");
}
MetalProgram waterfall(std::span<const uint32_t> words, unsigned wave) {
    Program p{};
    p.stage = Program::cs;
    p.waveSize = wave;
    p.threads = {wave, 1, 1};
    p.vectorRegisters = 32;
    p.configuration = 1u << 15;
    p.roots = {{3, 0, 1, 0, 0, 0}, {3, 0, 1, 0, 1, 1}};
    p.code.resize(words.size_bytes());
    std::memcpy(p.code.data(), words.data(), words.size_bytes());
    return computeProgram(p, buildValues(p.code, wave == 64, 32));
}
void testScalarPairs() {
    // s[4:5] supplies both the source and destination of each pair operation.
    auto masks = translated({0xbe8404c1, 0xbe840c04, 0x91849f04, 0xbe841ea1, 0xbe843b04, 0xbe861804,
                             0xbe842d04, 0xb104ffff, 0xbf810000},
                            {});
    check(masks.source.contains("ulong(reverse_bits(s[4]))<<32u") &&
          masks.source.contains("as_type<long>(((ulong(s[5])<<32u)|ulong(s[4])))"));
    check(masks.source.contains("|(1ul<<(33u&63u))") &&
          masks.source.contains("repeatBits(s[4]>>16u)"));
    check(masks.source.contains("leadingPair(s[4],s[5],true)") &&
          masks.source.contains("quadBits(s[5])<<8u") &&
          masks.source.contains("scc?4294967295u:s[4]"));
    auto words = translated({0xbe8419c1, 0xbe851a04, 0x96040504, 0x9b040504, 0xbf810000}, {});
    check(words.source.contains("as_type<int>(s[4]<<16u)>>16u") &&
          words.source.contains("(s[4]-s[5])") &&
          words.source.contains("mulhi(as_type<int>(s[4]),as_type<int>(s[5]))"));
}
// emit/lower.rs: the volumetric reduction uses pairs of 32-bit registers.
// A non-nearest MODE may not be silently treated as round-to-nearest-even.
void testDoubleSums() {
    constexpr uint32_t add = 0xd5640005u, inputs = 0x02020701u, convert = 0x7e001f05u,
                       end = 0xbf810000u;
    auto sum = waterfall(std::array{add, inputs, convert, end}, 64);
    check(sum.source.contains("ulong pair=add64bits("));
    check(sum.source.contains("bits64to32(((ulong(v[6])<<32u)|ulong(v[5])))"));
    constexpr uint32_t zero = 0xbfa4000cu, nearest = 0xbfa40000u;
    auto restored = waterfall(std::array{zero, nearest, add, inputs, convert, end}, 64);
    check(restored.source.contains("ulong pair=add64bits("));
    rejects([&] { waterfall(std::array{zero, add, inputs, convert, end}, 64); },
            "a double sum rounded other than to nearest even");
    rejects([&] { waterfall(std::array{add | 0x8000u, inputs, convert, end}, 64); },
            "64-bit float output modifiers");
}
void testLaneLoads() {
    // resource.rs WATERFALL_FETCHED: each lane fetches the two halves of one
    // descriptor, then the matching lanes sample together until EXEC empties.
    constexpr std::array wave32 = {
        0xbe840300u, 0xbe850380u, 0xbe860301u, 0xbe870380u, 0x34020085u, 0xdc388000u, 0x04040001u,
        0xdc388010u, 0x08040001u, 0xf4080203u, 0xfa000000u, 0x7e040d00u, 0x7e060302u, 0xbf8c0070u,
        0xbe94037eu, 0x7e180504u, 0x7e1a0505u, 0x7e1c0506u, 0x7e1e0507u, 0x7e200508u, 0x7e220509u,
        0x7e24050au, 0x7e26050bu, 0xd4e20015u, 0x0002080cu, 0xd4e20016u, 0x00020c0eu, 0x87151615u,
        0xd4e20016u, 0x00021010u, 0x87151615u, 0xd4e20016u, 0x00021412u, 0x87151615u, 0xbe953c15u,
        0xbf800000u, 0xf09c0f08u, 0x00430c02u, 0xbf8c3f70u, 0x897e157eu, 0xbf89ffe6u, 0xbefe0314u,
        0xd8340000u, 0x00000c00u, 0xbf810000u};
    constexpr std::array wave64 = {
        0xbe840300u, 0xbe850380u, 0xbe860301u, 0xbe870380u, 0x34020085u, 0xdc388000u, 0x04040001u,
        0xdc388010u, 0x08040001u, 0xf4080203u, 0xfa000000u, 0x7e040d00u, 0x7e060302u, 0xbf8c0070u,
        0xbe94047eu, 0x7e180504u, 0x7e1a0505u, 0x7e1c0506u, 0x7e1e0507u, 0x7e200508u, 0x7e220509u,
        0x7e24050au, 0x7e26050bu, 0xd4e20016u, 0x0002080cu, 0xd4e20018u, 0x00020c0eu, 0x87961816u,
        0xd4e20018u, 0x00021010u, 0x87961816u, 0xd4e20018u, 0x00021412u, 0x87961816u, 0xbe962416u,
        0xbf800000u, 0xf09c0f08u, 0x00430c02u, 0xbf8c3f70u, 0x89fe167eu, 0xbf89ffe6u, 0xbefe0414u,
        0xd8340000u, 0x00000c00u, 0xbf810000u};
    for (auto& sample : {waterfall(wave32, 32), waterfall(wave64, 64)}) {
        check(!sample.globalMemory && sample.heapSamplers && sample.heapTextures.size() == 1);
        check(sample.heapImageWords && sample.source.contains("textureHeap->header.y"));
        check(sample.source.contains("textureHeap->header.z") &&
              sample.source.contains("textureHeap->header.x)].z;"));
        check(sample.constants.size() == 2 && sample.source.contains("descriptorAt") &&
              sample.source.contains("==~0u?~0u:"));
    }
    auto wrong = [](auto words, unsigned wave, uint32_t from, uint32_t to, std::string_view why) {
        auto at = std::ranges::find(words, from);
        check(at != words.end());
        *at = to;
        rejects([&] { waterfall(words, wave); }, why);
    };
    auto retry = "incorrect waterfall retry mask";
    auto selected = "waterfall compares do not select the access lanes";
    wrong(wave32, 32, 0xbf89ffe6, 0xbf800000, "first lane descriptor outside a waterfall");
    wrong(wave32, 32, 0xbe953c15, 0xbe95037e, selected);
    wrong(wave32, 32, 0xbf800000, 0x877e6a7e, selected);
    wrong(wave32, 32, 0x897e157e, 0xbefe0380, retry);
    wrong(wave32, 32, 0x897e157e, 0x8a7e7e6a, retry);
    wrong(wave64, 64, 0x89fe167e, 0x897e167e, retry);
    wrong(wave64, 64, 0xbf800000, 0xbeff03c1, selected);
    // The same selected set after AND with -1, then retry with saved EXEC
    // AND-NOT selected instead of the compiler's equivalent XOR.
    auto equivalent = wave32;
    std::ranges::replace(equivalent, 0xbf800000u, 0x877ec17eu);
    std::ranges::replace(equivalent, 0x897e157eu, 0x8a7e7e15u);
    check(waterfall(equivalent, 32).heapTextures.size() == 1);
    auto missing = wave32;
    missing[23] = missing[24] = 0xbf800000u;
    rejects([&] { waterfall(missing, 32); }, selected);
    auto crossed = wave32;
    crossed[7] += 16;
    rejects([&] { waterfall(crossed, 32); }, "misaligned lane descriptor loads");
}
void testInferredHeaps() {
    // s9 is a declared constant, s10 the single undeclared address base.
    // Its high word consumes SCC from the same ADD. s11 supplies a sampler.
    auto sample =
        translated({0x800c090a, 0x800dfd80, 0xf40c0406, 0xfa000000, 0xbe8e030b, 0xbe8f0380,
                    0xf4080607, 0xfa000010, 0xf09c0f08, 0x00c40400, 0xbf810000},
                   {{0, 0, 1, 0, 9, 0}});
    check(!sample.globalMemory && sample.heapTextures.size() == 1 &&
          sample.samplerIndices.size() == 1);
    check(!sample.heapImageWords && !sample.source.contains("textureHeap->header.y"));
}
void testDescriptorCarry() {
    // Table base + 32, high dword from a carry, masked to the 40-bit address.
    auto withHigh = [](uint32_t high, uint32_t mask) {
        return translated({0x8004a004, high, 0x8705ff05, mask, 0xf4080202, 0xfa000000, 0xe0700000,
                           0x80020000, 0xbf810000},
                          {{3, 0, 1, 0, 4, 0}});
    };
    for (auto high : {0x82058080u, 0x8005fd80u, 0x800580fdu}) {
        auto table = withHigh(high, 0xff);
        check(table.buffers.size() == 1 && table.buffers[0].offset == 32 && !table.globalMemory);
    }
    auto why = "an address into a descriptor heap with an untracked high half";
    rejects([&] { withHigh(0x82058080, 0xfe); }, why);
    rejects([&] { withHigh(0xbe850300, 0xff); }, why);
}
void testDescriptorSelection() {
    // resource.rs: The first pair selects the address and stride. The second
    // must pick the records and format from the very same load on both paths.
    const std::vector<RootParameter> roots{{3, 0, 1, 0, 9, 0}, {0, 0, 1, 0, 14, 1}};
    auto choose = [&](uint32_t upper) {
        return translated({0xbe8c0309, 0xbe8d0380, 0xf4080006, 0xfa000000, 0xf4080106, 0xfa000010,
                           0xbf06800e, 0x85880400, upper, 0xbf06800d, 0xf4200404, 0xfa000000,
                           0xbf810000},
                          roots);
    };
    auto selected = choose(0x858a0602);
    check(selected.buffers.size() == 2 && selected.buffers[0].offset == 0 &&
          selected.buffers[1].offset == 16);
    check(selected.source.contains("=scc?0u:1u;") && selected.source.contains("read32(b0,") &&
          selected.source.contains("read32(b1,"));
    auto nested =
        translated({0xbe8c0309, 0xbe8d0380, 0xf4080006, 0xfa000000, 0xf4080106, 0xfa000010,
                    0xbf06800e, 0x85880400, 0x858a0602, 0xf4080106, 0xfa000020, 0xbf06800d,
                    0x85880408, 0x858a060a, 0xf4200404, 0xfa000000, 0xbf810000},
                   roots);
    check(nested.buffers.size() == 3 && nested.source.contains("=scc?(choice") &&
          nested.source.contains("+0u):2u;") && nested.source.contains("read32(b2,"));
    auto joined =
        translated({0xbe820309, 0xbe830380, 0xbf06800e, 0xbf850003, 0xf4080001, 0xfa000000,
                    0xbf820002, 0xf4080001, 0xfa000010, 0xf4200100, 0xfa000000, 0xbf810000},
                   roots);
    check(joined.buffers.size() == 2 && joined.source.contains("read32(b0,") &&
          joined.source.contains("read32(b1,"));
    rejects([&] { choose(0x858a0202); },
            "a descriptor changed after loading: dword 2 comes from another load or place in it");
}
void testDescriptorData() {
    // A numeric use of a descriptor word must expose guest metadata alongside
    // its binding. The query consumes a mip field, not a Metal texture ID.
    const std::vector<RootParameter> roots{{3, 0, 1, 0, 8, 0}, {6, 0, 1, 0, 14, 254}};
    auto image = translated({0xf40c0404, 0xfa000000, 0x87018315, 0xbf810000}, roots);
    check(image.imageWords && !image.samplerWords && image.images.size() == 1);
    check(image.images[0].metadataOnly);
    check(image.source.contains("imageWords [[buffer(23)]]") && image.source.contains("0x400000u"));
    // A numeric read of s20 (descriptor word 4) selects the volume
    // extent from the control table, even without a sampled image.
    auto depth = translated({0xf40c0404, 0xfa000000, 0x87018314, 0xbf810000}, roots);
    check(depth.imageWords && depth.images.size() == 1 && depth.images[0].metadataOnly);
    check(depth.source.contains("s[20]=imageWords[viewCount+0u].z;"));
    auto sampler = translated({0xf4080407, 0xfa000030, 0x87018311, 0xbf810000}, roots);
    check(sampler.samplerWords && sampler.heapSamplers && !sampler.imageWords);
    check(sampler.source.contains("samplerHeap [[buffer(25)]]") &&
          sampler.source.contains("header.y>>4u"));
    auto plain = translated({0xf40c0404, 0xfa000000, 0xbf810000}, roots);
    check(!plain.imageWords && !plain.samplerWords && plain.images.empty());
}
void testImageWordAliases() {
    const std::vector<RootParameter> roots{{3, 0, 1, 0, 8, 0}};
    // s[16:23] is consumed as both descriptor bits and a sampled texture.
    // Re-load the same table offset to exercise both discovery orders.
    auto metadataFirst = translated({0xf40c0404, 0xfa000000, 0x87018315, 0xf4080604, 0xfa000020,
                                     0xf09c0108, 0x00c40400, 0xbf810000},
                                    roots);
    auto sampleFirst = translated({0xf40c0404, 0xfa000000, 0xf4080604, 0xfa000020, 0xf09c0108,
                                   0x00c40400, 0xf40c0404, 0xfa000000, 0x87018315, 0xbf810000},
                                  roots);
    for (auto* p : {&metadataFirst, &sampleFirst}) {
        check(p->images.size() == 1 && !p->images[0].metadataOnly);
        check(p->source.contains("imageWords[0]") && p->source.contains("tex0.sample("));
    }
    // A real volume read has a different Metal argument type. Keep both
    // slots and the original order; only the placeholder skips texture binding.
    auto volume =
        translated({0xf40c0404, 0xfa000000, 0x87018315, 0xf0000110, 0x00040400, 0xbf810000}, roots);
    check(volume.images.size() == 2 && volume.images[0].metadataOnly);
    check(!volume.images[1].metadataOnly && volume.images[1].dimension == 2);
    check(volume.source.contains("texture2d<float,access::sample> tex0") &&
          volume.source.contains("texture3d<float,access::read> tex1"));
}
void testRasterImageWordAliases() {
    // One descriptor at table 1 + 288 supplies mip metadata and a sample.
    // Reload it on either side of the sample to vary the discovery order.
    auto pixel = [](bool wordsFirst, uint32_t sample) {
        std::vector<uint32_t> code;
        auto metadata = [&] {
            code.insert(code.end(), {0xf40c0404, 0xfa000120, 0x87018315, 0x87028314});
        };
        if (wordsFirst) {
            metadata();
        }
        // Load s[16:23] and use a static sampler in s[24:27].
        code.insert(code.end(), {0xf40c0404, 0xfa000120, 0xbe980380, 0xbe990380, 0xbe9a0380,
                                 0xbe9b0380, sample, 0x00c40400});
        if (!wordsFirst) {
            metadata();
        }
        code.insert(code.end(), {0xf800080f, 0x04040404, 0xbf810000});
        RootParameter table{3, 0, 1, 0, 8, 1};
        auto ssa =
            buildValues({reinterpret_cast<const uint8_t*>(code.data()), code.size() * 4}, false, 8);
        return metalProgram(Program::ps, ssa, {&table, 1});
    };
    for (bool first : {true, false}) {
        auto flat = pixel(first, 0xf09c0108);
        check(flat.images.size() == 1 && !flat.images[0].metadataOnly);
        check(flat.source.contains("imageWords[0]") && flat.source.contains("tex0.sample("));
        auto volume = pixel(first, 0xf09c0110);
        check(volume.images.size() == 2);
        auto& placeholder = volume.images[!first];
        auto& texture = volume.images[first];
        check(placeholder.origin.slot == 1 && placeholder.origin.offset == 288);
        check(placeholder.metadataOnly && placeholder.origin == texture.origin);
        check(!texture.metadataOnly && texture.dimension == 2);
        auto slot = std::to_string(!first);
        check(volume.source.contains("tex" + std::to_string(first) + ".sample("));
        check(volume.source.contains("imageWords[" + slot + "]"));
        check(volume.source.contains("imageWords[viewCount+" + slot + "u].z"));
    }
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
void testCompactDispatch() {
    // Identical conditional branches have different targets. The final one
    // jumps back to block 1; falling through it terminates the wave.
    std::vector<uint32_t> words(4094, 0xbf840001u);
    words.front() = 0xbf820000u; // Single entry into the loop at block 1.
    words.push_back(0xbf84f002u);
    words.push_back(0xbf810000u);
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.threads = {32, 1, 1};
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto graph = buildValues(p.code, false, 8);
    auto source = computeProgram(p, graph).source;
    check(source.contains("constant uint blockMap[]={65536u,196609u,262145u,"));
    check(source.contains(",65537u,2u,};"));
    check(source.contains("previous=pc;pc=(!scc)?(entry>>16u):pc+1u;"));
    check(!source.contains("case 3u:{"));
    // A scheduled multi-wave kernel must retain its per-wave resume labels.
    p.threads[0] = 64;
    auto scheduled = computeProgram(p, graph).source;
    check(!scheduled.contains("blockMap") && scheduled.contains("case 4095u:{"));
}
bool reduceGuards() {
    return (nativeOptionKey() & (1ull << 20)) != 0;
}
bool reducePixelGuards() {
    return (nativeOptionKey() & (1ull << 22)) != 0;
}
void testBlockLoops() {
    // Backward edges 3 -> 1 and 5 -> 2 cross. The outer loop must wait
    // for both latches. Jumping straight to 1 must skip blocks 4 and 5.
    std::vector<uint32_t> words{0xbf068080u};
    auto start = words.size();
    words.insert(words.end(), 512, 0xbf820000u);
    words[start + 3] = 0xbf84fffdu;
    words[start + 5] = 0xbf84fffcu;
    words.back() = 0xbf810000u;
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.threads = {32, 1, 1};
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto graph = buildValues(p.code, false, 8);
    auto compute = computeProgram(p, graph).source;
    auto pixel = metalProgram(Program::ps, graph, {}).source;
    for (auto* source : {&compute, &pixel}) {
        check(!source->contains("switch(pc)"));
        check(source->contains("}while(pc==2u);\n}while(pc==1u);\n"));
        bool guarded = source == &pixel ? !reducePixelGuards() : !reduceGuards();
        check(source->contains("do{\nif(pc==1u)") == guarded);
        check(source->contains("do{\nif(pc==2u)") == guarded);
        check(source->contains("if(pc==6u)") == guarded);
    }
    check(compute.contains("previous=3u;pc=(!scc)?1u:4u;"));
    check(pixel.contains("pc=~0u;"));

    // Like a split entry, block 2 precedes block 1 despite its larger ID.
    // The branch to 1 is forward in the graph and must not form a loop.
    words[start] = 0xbf840001u;
    words[start + 1] = 0xbf820001u;
    words[start + 2] = 0xbf84fffeu;
    words[start + 3] = words[start + 5] = 0xbf820000u;
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto reordered = computeProgram(p, buildValues(p.code, false, 8)).source;
    check(!reordered.contains("while(pc=="));
    check(reordered.contains("previous=2u;pc=(!scc)?1u:3u;"));
    check(reordered.find("if(pc==2u)") < reordered.find("if(pc==1u)"));
    check(reordered.contains("if(pc==1u)"));
    check(reordered.contains("if(pc==3u)") != reduceGuards());
}
void testLightnessFallback() {
    // The upscaler dimensions alone cannot identify its tap computation.
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.vectorRegisters = 8;
    p.threads = {8, 8, 1};
    uint32_t words[] = {0x7d8800a0, 0x02020080, 0xbf810000};
    p.code.resize(sizeof(words));
    std::memcpy(p.code.data(), words, sizeof(words));
    auto graph = buildValues(p.code, false, 8);
    ComputeOptions options;
    options.tileLightness = true;
    auto reference = computeProgram(p, graph).source;
    check(!reference.contains("tapCache"));
    check(computeProgram(p, graph, nullptr, options).source == reference);
}
void testWaveRegions() {
    // EXEC/VCC decisions remain wave-wide even when both SIMD groups enter
    // structured code. A loop can exit through either half's comparison.
    std::vector<uint32_t> words(40, 0xbf820000u);
    words[1] = 0x7d8800a0u;
    words[2] = 0xbf860001u;
    words[4] = 0xbf87fffcu;
    words.back() = 0xbf810000u;
    auto translate = [&](bool regions, unsigned count, unsigned lds) {
        Program p{};
        p.stage = Program::cs;
        p.waveSize = 64;
        p.vectorRegisters = 8;
        p.threads = {count, 1, 1};
        p.configuration = lds << 15;
        p.code.resize(words.size() * 4);
        std::memcpy(p.code.data(), words.data(), p.code.size());
        ComputeOptions options;
        options.waveRegions = regions;
        return computeProgram(p, buildValues(p.code, true, 8), nullptr, options).source;
    };
    auto region = translate(true, 64, 0);
    check(region.contains("}while(pc==1u);") && !region.contains("switch(pc)"));
    check(region.contains("s[106]|s[107]") && region.contains("threadgroup_barrier("));
    check(translate(false, 64, 0).contains("switch(pc)"));
    // Shared storage and multiple guest waves require the resume scheduler.
    auto scheduled = translate(true, 128, 1);
    check(scheduled.contains("switch(pc)") && scheduled == translate(false, 128, 1));
    words.resize(513, 0xbf820000u);
    words[39] = 0xbf820000u;
    words.back() = 0xbf810000u;
    check(translate(true, 64, 0) == translate(false, 64, 0));
}
void testWavePhases() {
    constexpr uint32_t barrier = 0xbf8a0000, end = 0xbf810000, branch = 0xbf840001;
    auto translate = [](std::vector<uint32_t> words, bool enabled, unsigned threads = 64) {
        Program p{};
        p.stage = Program::cs;
        p.waveSize = 32;
        p.vectorRegisters = 8;
        p.threads = {threads, 1, 1};
        p.configuration = 1u << 15;
        p.code.resize(words.size() * 4);
        std::memcpy(p.code.data(), words.data(), p.code.size());
        ComputeOptions options;
        options.waveRegions = enabled;
        return computeProgram(p, buildValues(p.code, false, 8), nullptr, options).source;
    };
    auto split = translate({barrier, end}, true);
    check(split.contains("phase<2u") && !split.contains("states[wave]"));
    check(split.find("threadgroup_barrier(") == split.rfind("threadgroup_barrier(") &&
          split.contains("threadgroup_barrier("));
    check(!translate({barrier, end}, false).contains("phase<2u"));
    check(!translate({barrier, end}, true, 63).contains("phase<2u"));
    // One branch skips the barrier, a backedge revisits it, or a second
    // barrier is needed. All three must keep the original wave scheduler.
    for (const auto& words : {std::vector{0xbf068080u, branch, barrier, end},
                              std::vector{0xbf820000u, barrier, 0xbf068080u, 0xbf84fffdu, end},
                              std::vector{barrier, barrier, end}}) {
        check(translate(words, true) == translate(words, false));
    }
}
void testGuardFallback() {
    // Thirty-three nested loops exceed the reduction depth limit. The
    // original guards must survive intact, even with reduction enabled.
    std::vector<uint32_t> words(512, 0xbf820000u);
    for (unsigned head = 1; head <= 33; ++head) {
        unsigned latch = 67 - head;
        words[latch] = 0xbf840000u | ((head - latch - 1) & 0xffffu);
    }
    words.front() = 0xbf068080u;
    words.insert(words.begin() + 1, 0xbf820000u);
    words.back() = 0xbf810000u;
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.threads = {32, 1, 1};
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto graph = buildValues(p.code, false, 8);
    auto pixel = metalProgram(Program::ps, graph, {}).source;
    check(pixel.contains("if(pc==511u){\npc=~0u;"));
    auto text = computeProgram(p, graph).source;
    check(text.contains("uint pc=0;if(pc==0u){"));
    check(text.contains("do{\nif(pc==33u){"));

    // A medium kernel without a verified guard plan must keep the switch.
    words.resize(128);
    words.back() = 0xbf810000u;
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto fallback = computeProgram(p, buildValues(p.code, false, 8)).source;
    check(fallback.contains("uint pc=0;while(true){switch(pc)"));
    check(fallback.contains("case 33u:{"));
    p.waveSize = 64;
    p.threads = {64, 1, 1};
    ComputeOptions options;
    options.waveRegions = true;
    auto wide = buildValues(p.code, true, 8);
    check(computeProgram(p, wide, nullptr, options).source == computeProgram(p, wide).source);
    check(text.contains("}while(pc==1u);\nif(pc==67u)"));
    check(text.contains("if(pc==511u){\nreturn;"));
}
void testPixelExitLayout() {
    // Block 0 can jump over a terminal block at 1. Whether 1 is last in
    // layout depends on the final edge, not its numeric ID.
    std::vector<uint32_t> words(129, 0xbf820000u);
    words[0] = 0xbf068080u;
    words[1] = 0xbf840001u;
    words[2] = 0xbf810000u;
    auto translate = [&](PixelFlow flow = PixelFlow::configured) {
        std::vector<uint8_t> code(words.size() * 4);
        std::memcpy(code.data(), words.data(), code.size());
        return metalProgram(Program::ps, buildValues(code, false, 8), {}, 0, {}, {}, 0, false,
                            false, {}, nullptr, code, {}, flow)
            .source;
    };
    words.back() = 0xbf810000u; // Two exits.
    check(translate().contains("switch(pc)"));
    check(translate(PixelFlow::reduced) == translate(PixelFlow::original));
    words.back() = 0xbf82ffffu; // Sole exit, followed by a self-loop.
    check(translate().contains("switch(pc)"));
    words.back() = 0xbf82ff81u; // Jump to block 1, now the final block in layout.
    auto source = translate();
    check(source.contains("switch(pc)") != reducePixelGuards());
    check(source.contains("pc=~0u;") == reducePixelGuards());
    check(source.contains("uint pc=0;{\n") == reducePixelGuards());
    // A targeted comparison must produce both layouts in one process, even
    // when the global switch would otherwise choose the opposite layout.
    auto original = translate(PixelFlow::original);
    auto reduced = translate(PixelFlow::reduced);
    check(original.contains("switch(pc)") && !reduced.contains("switch(pc)"));
    check(source == (reducePixelGuards() ? reduced : original));
    check(original == translate(PixelFlow::original));
    words.resize(513, 0xbf820000u);
    words[128] = 0xbf820000u;
    words.back() = 0xbf810000u;
    // Large fragments already use a guarded layout. Retain every original guard.
    auto multiple = translate();
    check(multiple.contains("uint pc=0;if(pc==0u){"));
    check(multiple.contains("if(pc==1u){\npc=~0u;"));
    check(multiple.contains("if(pc==511u){\npc=~0u;"));
}
void testActiveGroups() {
    auto enabled = [](const char* key) {
        auto value = std::getenv(key);
        return value && std::string_view(value) == "1";
    };
    check(reduceGuards() == enabled("MARTINI_REDUCE_PC_GUARDS"));
    check(reducePixelGuards() == enabled("MARTINI_REDUCE_PS_GUARDS"));
    bool group = enabled("MARTINI_GROUP_ACTIVE");
    check(((nativeOptionKey() >> 21) & 1u) == group);
    // Two adjacent vector writes followed by a scalar write, then one
    // vector write, an EXEC update and another vector write.
    std::vector<uint32_t> words{0x7e080200u, 0x7e0a0201u, 0xbe880381u,
                                0x7e0c0202u, 0xbefe0380u, 0x7e0e0203u};
    words.insert(words.end(), 511, 0xbf820000u);
    words.push_back(0xbf810000u);
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.threads = {32, 1, 1};
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto text = computeProgram(p, buildValues(p.code, false, 8)).source;
    check(text.contains("if(active){\nv[4]=s[0];\nv[5]=s[1];\n}\ns[8]=") == group);
    check(text.contains("if(active)v[4]=s[0];\nif(active)v[5]=s[1];") != group);
    check(text.contains("if(active)v[6]=s[2];"));
    check(text.contains("if(active)v[7]=s[3];"));
}
void testCompactRegisters() {
    // Unrolled copies alternate s8/v10 and s9/v11. Repeated reads must use
    // the same column as the write, without folding the two register banks.
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 512; ++i) {
        auto n = i & 1u;
        for (unsigned j = 0; j < 8; ++j) {
            words.push_back(0xbe880381u + (n << 16));
            words.push_back(0x7e140208u + (n << 17) + n);
        }
        words.push_back(0xbf820000u);
    }
    words.push_back(0xbf810000u);
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 64;
    p.threads = {64, 1, 1};
    p.code.resize(words.size() * 4);
    std::memcpy(p.code.data(), words.data(), p.code.size());
    auto source = computeProgram(p, buildValues(p.code, true, 16)).source;
    check(source.contains("constant ushort regOffset[]={0u,2u,4u,6u,"));
    check(source.contains("constant uchar regTable[]={8u,10u,9u,11u,"));
    check(source.contains("v[regTable[opBase+1u]]=s[regTable[opBase+0u]];"));
    check(!source.contains("case 2u:{"));
    p.waveSize = 32;
    p.threads[0] = 32;
    auto direct = computeProgram(p, buildValues(p.code, false, 16)).source;
    check(!direct.contains("regTable"));
    check(direct.contains("if(pc==512u){") != reduceGuards());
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
void testStaticSamplers() {
    auto decode = StaticSampler::fromWords;
    check(decode({0x3088, 0x00540100, 0x14000080, 0x80000000}) ==
          StaticSampler{0, {1, 2, 3}, .5f, 1, 4, 2, 1, 5.25f});
    check(decode({0x369e, 0x00fff000, 0x18f03e00, 0x80000000}) ==
          StaticSampler{0x55, {4, 5, 3}, -2, 8, 4, 2, 0, 4095.f / 256});
    auto cmp = decode({0x3006, 0xfff000, 0x14500000, 0x40000000});
    check(cmp.filter == 0x14 && cmp.border == 1 && cmp.address == std::array<unsigned, 3>{4, 1, 1});
    auto max = decode({0x40003800, 0xfff000, 0x18f00f00, 0x80000000});
    check(max.filter == 0x1d5 && max.anisotropy == 16 && max.bias == 15);
    check(decode({0x20003003, 0xfff000, 0x18500000, 0x80000000}).filter == 0x115);
    check(decode({0x3002, 0, 0x18100000, 0x80000000}).filter == 5);
    check(decode({0, 0, (1 << 26) | (1 << 22) | (2 << 20), 0}).filter == 0x54);
}
void testMipFilters() {
    for (auto reduction : {0u, 1u, 2u}) {
        auto base = std::array{0x54u, 0x154u, 0x1d4u}[reduction];
        for (unsigned mip = 0; mip < 3; mip++) {
            auto s =
                StaticSampler::fromWords({reduction << 29, 0x00540100, (mip << 26) | 0xf00000, 0});
            check(s.hostFilter(true) == (base | unsigned(mip == 2)));
            check(s.hostFilter(false) == (base | 1));
            check(s.minLod == (mip ? 1.f : 0.f) && s.maxLod == (mip ? 5.25f : 0.f));
        }
    }
    StaticSampler sampler{};
    for (unsigned i = 0; i < 512; i++) {
        sampler.filter = i;
        check(sampler.hostFilter(false) == (i + unsigned((i & 127) == 0x54)));
    }
}
void testAlternateBindings() {
    // shader_tests.rs: load dword at offset 2048 from table entry 1, then
    // store the result through entry 0. Only B can rely on the host check.
    std::array<uint32_t, 14> words{0xbe8a0304, 0xbe8b0380, 0xf4080305, 0xfa000000, 0xf4080405,
                                   0xfa000020, 0xbf8cc07f, 0x7e000281, 0xe0300800, 0x80040100,
                                   0xbf8c3f70, 0xe0102000, 0x80030100, 0xbf810000};
    Program p{};
    p.stage = Program::cs;
    p.waveSize = 32;
    p.vectorRegisters = 8;
    p.threads = {8, 1, 1};
    p.roots = {{3, 0, 1, 0, 4, 0}};
    p.code.resize(sizeof(words));
    auto run = [&](uint32_t bits, bool unchecked = false) {
        std::memcpy(p.code.data(), words.data(), sizeof(words));
        auto values = buildValues(p.code, false, 8);
        return computeProgram(p, values, nullptr, {bits, {}, false, unchecked});
    };
    auto first = run(0), checked = run(8192), typed = run(0, true);
    check(!first.fixedReads && !typed.fixedReads);
    check(checked.fixedReads == std::vector<FixedRead>{{0, 1, 2052}});
    check(!first.typedUnchecked && checked.typedUnchecked && typed.typedUnchecked);
    check(first.buffers == checked.buffers && first.buffers == typed.buffers);
    check(checked.source.contains("fixed32(") && !first.source.contains("fixed32("));
    // An atomic in place of the load does its own range check instead.
    words[8] = 0xe0c84800;
    auto atomic = run(8192);
    check(atomic.fixedReads && atomic.fixedReads->empty());
}
void testNativeOptions() {
    for (bool supported : {false, true}) {
        check(locksWanted("", supported) != supported);
        check(locksWanted("yes", supported) != supported);
        check(locksWanted(" 1 ", supported));
        check(!locksWanted(" 0 ", supported));
    }
}
void testGroupDimensions() {
    Container container{};
    check(!container.threads());
    std::array<uint32_t, 13> info{48};
    info[10] = 8;
    info[11] = 4;
    info[12] = 2;
    Bytes bytes{reinterpret_cast<const uint8_t*>(info.data()), sizeof(info)};
    container.parts.push_back({"PSV0", bytes});
    check(container.threads() == std::array{8u, 4u, 2u});
    info[0] = 40;
    check(!container.threads());
    info[0] = 48;
    for (auto& axis : std::span(info).last(3)) {
        auto value = axis;
        axis = 0;
        check(!container.threads());
        axis = value;
    }
    container.parts[0].data = bytes.first(51);
    check(!container.threads());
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
void testMeshContraction() {
    auto mesh = [](std::initializer_list<uint32_t> product) {
        // (1 + 2^-23) * (1 - 2^-23) - 1 rounds to zero only when split.
        // Export the product in v2 and the explicit FMA in v3 as position components.
        std::vector<uint32_t> words{0x7e0002ff, 0x3f800001, 0x7e0202ff, 0x3f7ffffe, 0x7e0402f3};
        words.insert(words.end(), product);
        words.insert(words.end(), {0xd54b0003, 0x040a0300, 0x7e0802ff, 0x00200400, 0xf80000cf,
                                   0x00010203, 0xf8000941, 0x00000004, 0xbf810000});
        Program p{};
        p.stage = Program::ms;
        p.waveSize = 32;
        p.vectorRegisters = 8;
        p.mesh = {64, 3, 1, 2};
        p.code.resize(words.size() * 4);
        std::memcpy(p.code.data(), words.data(), p.code.size());
        return computeProgram(p, buildValues(p.code, false, 8)).source;
    };
    constexpr auto directive = "#pragma clang fp contract(off)";
    constexpr auto fused = "v[3]=as_type<uint>(fma(";
    auto separate = [&](std::initializer_list<uint32_t> product) {
        auto source = mesh(product);
        check(source.find(directive) < source.find("[[mesh]]"));
        check(source.contains("v[2]=as_type<uint>((as_type<float>(v[0])*") &&
              source.contains(fused));
    };
    separate({0x3e040300});             // v_mac_f32
    separate({0xd5410002, 0x040a0300}); // v_mad_f32
    separate({0x40040500, 0x3f7ffffe}); // v_madmk_f32
    separate({0x42040300, 0xbf800000}); // v_madak_f32
    auto onlyFused = mesh({});
    check(!onlyFused.contains(directive) && onlyFused.contains(fused));
    auto compute = translated({0x7e0002f2, 0x7e0202f4, 0x7e0402f3, 0x3e040300, 0xbf810000}, {});
    check(!compute.source.contains(directive) && compute.source.contains("v[2]=as_type<uint>(("));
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
std::vector<uint8_t> pixelContainer(uint32_t words, uint32_t offset) {
    std::array<uint8_t, 4096> decoded{};
    auto put = [&](size_t at, uint32_t value) { std::memcpy(decoded.data() + at, &value, 4); };
    std::memcpy(decoded.data(), "FSSM", 4);
    put(4, 257);
    put(8, decoded.size() - 16);
    put(16, 6);
    for (auto at : {8, 16, 24, 32, 40, 72, 96}) {
        put(16 + at, 0xdeadbeef);
        put(20 + at, 0xdeadbeef);
    }
    put(16 + 48, 104);
    constexpr size_t record = 16 + 104, tail = record + 0x54;
    put(record, 4048);
    put(record + 8, 12);
    put(record + 0x50, 8);
    put(4064, 0x11111111);
    put(tail + 0x138, 4096);
    put(tail + 0x148, words);
    for (unsigned i = 0; i < 8; i++) {
        put(tail + 0x14c + 404 * i, UINT32_MAX);
    }
    auto patch = tail + 0x14c + 404;
    put(patch, offset);
    put(patch + 4, 0x1234);
    put(patch + 364, 0x4567);
    put(patch + 368, 0x89ab);
    std::vector<uint8_t> data(1024);
    std::memcpy(data.data() + 24, "XDAT", 4);
    data[28] = 1;
    data[36] = 13;
    data[40] = 48;
    std::memcpy(data.data() + 48, "XBCH", 4);
    data[52] = 3;
    uint32_t raw = decoded.size();
    std::memcpy(data.data() + 64, &raw, 4);
    uLongf length = data.size() - 72;
    check(compress(data.data() + 72, &length, decoded.data(), decoded.size()) == Z_OK);
    uint32_t bytes = length;
    std::memcpy(data.data() + 56, &bytes, 4);
    bytes += 24;
    std::memcpy(data.data() + 44, &bytes, 4);
    return data;
}
void testPixelExports() {
    auto blob = pixelContainer(2, 1);
    auto raw = programs(blob).at(0);
    auto patched = nativeStages({}, blob).at(0);
    check(raw.stage == Program::ps && raw.depthControl == 4096 && raw.exports.size() == 1 &&
          raw.exports[0].target == 1);
    check(raw.code[4] == 0 && patched.code[0] == 0x11 && patched.code[4] == 0x67 &&
          patched.code[8] == 0xab);
    rejects([] { programs(pixelContainer(2, 2)); }, "export patch outside the code");
    rejects([] { programs(pixelContainer(11, 0)); }, "implausible export patch size");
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
        testPixelExports();
        testCompute();
        testStaticSamplers();
        testMipFilters();
        testMeshLayout();
        testMeshContraction();
        testAlternateBindings();
        testNativeOptions();
        testGroupDimensions();
        testGraphicsLayout();
        testDecoder();
        testDescriptorPaths();
        testRayPath();
        testBufferGuards();
        testDescriptorData();
        testImageWordAliases();
        testRasterImageWordAliases();
        testLaneTransfers();
        for (bool wave64 : {false, true}) {
            testPixelCoverage(wave64);
            testFragmentReduction(wave64, 19, "simd_min");
            testFragmentReduction(wave64, 20, "simd_max");
            testFragmentReduction(wave64, 28, "simd_or");
        }
        testScaledIndex();
        testSplitTileReduction();
        testWaveVotes();
        testFullShared();
        testAtomicResults();
        testByteOrBinding();
        testImageViewControls();
        testSamplingOperands();
        testRawBufferOperations();
        testDescriptorSelection();
        testDescriptorCarry();
        testInferredHeaps();
        testLaneLoads();
        testScalarPairs();
        testDoubleSums();
        testBuiltMemory();
        testImplicitTable();
        testMemoryInputs();
        testRawDescriptor();
        testRasterSavedMaskReuse();
        testExposureInterval();
        testLoopBindings();
        testNextRecordBindings();
        testRootAddressPair();
        testVertexHalfExports();
        testFlatHalfInputs();
        testOperands();
        testFlow();
        testCompactDispatch();
        testCompactRegisters();
        testBlockLoops();
        testActiveGroups();
        testLightnessFallback();
        testWaveRegions();
        testWavePhases();
        testGuardFallback();
        testPixelExitLayout();
        testRegisterValues();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
