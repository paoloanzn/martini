#include "metal_graphics/render_targets.hpp"
#include "shader_translation/control_flow.hpp"
#include "shader_translation/dxbc.hpp"
#include "shader_translation/instruction_operands.hpp"
#include "shader_translation/metal_program.hpp"
#include "shader_translation/register_values.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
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
size_t occurrences(std::string_view text, std::string_view part) {
    size_t count = 0;
    for (auto at = text.find(part); at != text.npos; at = text.find(part, at + part.size())) {
        ++count;
    }
    return count;
}
void testLaneExchange() {
    // v_cmp_gt_u32 vcc, 5, v0; s_and_saveexec; v_mov v1, v0; s_andn2_saveexec
    // s4, s4; v_readfirstlane s2, v0; v_mov v2, s2.
    constexpr std::array narrow = {0x7d880085u, 0xbe843c6au, 0x7e020300u, 0xbe843f04u,
                                   0x7e040500u, 0x7e040202u, 0xbf810000u};
    auto wide = narrow;
    wide[1] = 0xbe84246a;
    wide[3] = 0xbe842704;
    auto one = waterfall(narrow, 32), two = waterfall(wide, 64);
    // One SIMD group reads its own lanes. Two halves meet once per exchange:
    // the compare and the read of the first lane.
    check(one.source.contains("simd_ballot") && one.source.contains("simd_shuffle") &&
          !occurrences(one.source, "threadgroup_barrier("));
    check(occurrences(two.source, "threadgroup_barrier(") == 2);
    for (auto& program : {one, two}) {
        check(program.source.contains("rhs0&~old0"));
    }
}
void testSeparateHalves() {
    // Three rounds of a loop that lanes leave one by one at v_cmp_lt_u32 vcc,
    // v6, v1, each followed by a read of the first lane.
    std::vector<uint32_t> rounds = {0x7e0e0280, 0xbe98047e, 0xbe9a0383, 0x7e0c0280,
                                    0x4a0c0c81, 0x7d820306, 0x87fe6a7e, 0xbf89fffc,
                                    0xbefe0418, 0x7e360506, 0x4a0e0d07, 0x4a0e0e1b,
                                    0x811ac11a, 0xbf07801a, 0xbf85fff4, 0xbf810000};
    auto alone = waterfall(rounds, 64);
    check(occurrences(alone.source, "threadgroup_barrier(") == 1 &&
          alone.source.contains("if(s[126u+halfWave]!=0u)"));
    // s_bcnt1_i32_b64 s28, vcc counts the lanes of both halves in the loop.
    rounds.insert(rounds.begin() + 6, 0xbe9c106a);
    rounds[8] -= 1;
    rounds[15] -= 1;
    auto joint = waterfall(rounds, 64);
    check(occurrences(joint.source, "threadgroup_barrier(") == 2 &&
          !joint.source.contains("if(s[126u+halfWave]!=0u)"));
}
void testSharedOrder() {
    // ds_write_b32 v0, v1, two times; ds_read_b32 v2, v1.
    std::vector<uint32_t> words = {0xd8340000, 0x00000100, 0xd8340004, 0x00000100,
                                   0xd8d80000, 0x02000001, 0xbf810000};
    auto barriers = [&](unsigned wave) {
        auto source = waterfall(words, wave).source;
        return std::pair(occurrences(source, "simdgroup_barrier("),
                         occurrences(source, "threadgroup_barrier("));
    };
    check(barriers(32) == std::pair(1uz, 0uz) && barriers(64) == std::pair(0uz, 1uz));
    // An s_barrier in the program says where the order matters.
    words.insert(words.begin() + 4, 0xbf8a0000);
    check(barriers(64) == std::pair(0uz, 1uz));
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
    check(image.source.contains("imageWords [[buffer(23)]]") && image.source.contains("0x400000u"));
    auto sampler = translated({0xf4080407, 0xfa000030, 0x87018311, 0xbf810000}, roots);
    check(sampler.samplerWords && sampler.heapSamplers && !sampler.imageWords);
    check(sampler.source.contains("samplerHeap [[buffer(25)]]") &&
          sampler.source.contains("header.y>>4u"));
    auto plain = translated({0xf40c0404, 0xfa000000, 0xbf810000}, roots);
    check(!plain.imageWords && !plain.samplerWords && plain.images.empty());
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
using Planner = martini::xbox::PassPlanner;
// Runs guest work through the planner and records where each piece would sit in
// a Metal command buffer, so any two pieces can be compared for a real order.
struct PlannedFrame {
    static constexpr unsigned images = 6, resources = 9;
    std::array<char, resources> storage{};
    // A read-only depth attachment can be sampled by the same draw.
    enum Use { read = 1, write = 2, attachment = 4, sampled = 8 };
    using Uses = std::array<uint8_t, resources>;
    struct Place {
        size_t encoder = 0, group = 0, index = 0;
        Uses uses{};
        size_t guest = 0, epoch = 0;
    };
    Planner planner;
    std::vector<Place> places, compute, filters, pass;
    std::map<unsigned, Place> clears;
    size_t encoders = 0, passes = 0, group = 0, guest = 0, epoch = 0;
    const void* image(unsigned i) const {
        return &storage[i];
    }
    void close(std::vector<Place>& work) {
        if (!work.empty()) {
            ++encoders;
        }
        for (auto& place : work) {
            place.encoder = encoders;
            places.push_back(place);
        }
        work.clear();
    }
    void submit() {
        close(compute);
        close(filters);
        passes += !pass.empty();
        close(pass);
        group = 0;
    }
    void encodeClears(const std::vector<unsigned>& ids) {
        for (auto id : ids) {
            std::vector work{clears.at(id)};
            close(work);
            ++passes;
        }
    }
    void follow(const Planner::Step& step) {
        if (step.submit) {
            submit();
        }
        encodeClears(step.early);
    }
    Place place(const Uses& uses) {
        return {0, 0, 0, uses, guest++, epoch};
    }
    void barrier() {
        planner.barrier();
        ++epoch;
    }
    void draw(const Planner::Targets& targets, const Planner::Access& access, const Uses& uses,
              const Uses& arguments = {}) {
        auto step = planner.draw(targets, access);
        follow(step);
        for (auto id : step.folded) {
            auto clear = clears.at(id);
            pass.push_back(clear);
        }
        auto work = place(uses);
        if (arguments != Uses{}) {
            filters.push_back(work);
            filters.back().uses = arguments;
        }
        work.index = pass.size();
        pass.push_back(work);
    }
    void dispatch(const Planner::Access& access, const Uses& uses) {
        auto step = planner.dispatch(access);
        follow(step);
        group += step.begin;
        auto work = place(uses);
        work.group = group;
        compute.push_back(work);
    }
    void clear(unsigned target, bool foldable) {
        Uses uses{};
        uses[target] = write | attachment;
        auto work = place(uses);
        auto id = unsigned(work.guest);
        clears[id] = work;
        // Odd images are depth targets.
        planner.clear({id, image(target), image(target), target & 1, 1, foldable});
    }
    void serial(const Uses& uses) {
        finish();
        std::vector work{place(uses)};
        close(work);
    }
    void finish() {
        submit();
        planner.submitted();
        encodeClears(planner.takeClears());
    }
    static bool conflict(uint8_t a, uint8_t b) {
        return a && b && ((a | b) & write);
    }
    static bool raster(uint8_t a, uint8_t b) {
        return (a & b & attachment) && !((a | b) & sampled);
    }
    static bool ordered(const Place& a, const Place& b, bool attachments) {
        if (a.encoder != b.encoder) {
            return a.encoder < b.encoder;
        }
        return a.group < b.group || (attachments && a.index <= b.index);
    }
    bool sound() const {
        for (auto& a : places) {
            for (auto& b : places) {
                for (unsigned i = 0; a.guest < b.guest && i < resources; ++i) {
                    if (conflict(a.uses[i], b.uses[i]) &&
                        !ordered(a, b, raster(a.uses[i], b.uses[i]))) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
};
// A random but legal D3D12 stream. The generator knows every resource that the
// work touches; the planner learns only what a real encoder can see.
struct RandomFrame {
    PlannedFrame frame;
    std::mt19937 random;
    std::shared_ptr<Planner::Table> table = std::make_shared<Planner::Table>();
    std::array<uint8_t, PlannedFrame::resources> since{};
    using Uses = PlannedFrame::Uses;
    explicit RandomFrame(unsigned seed) : random(seed) {}
    unsigned pick(unsigned n) {
        return unsigned(random() % n);
    }
    // The title must separate conflicting uses, but attachments of successive
    // draws and clears need nothing between them.
    void synchronize(const Uses& uses) {
        bool hazard = !pick(12);
        for (unsigned i = 0; i < uses.size(); ++i) {
            hazard |= PlannedFrame::conflict(since[i], uses[i]) &&
                      !PlannedFrame::raster(since[i], uses[i]);
        }
        if (hazard) {
            frame.barrier();
            since = {};
        }
        for (unsigned i = 0; i < uses.size(); ++i) {
            // One plain use makes the attachment order no longer sufficient.
            auto both = uint8_t(since[i] | uses[i]);
            bool mixed = since[i] && uses[i] && ((since[i] ^ uses[i]) & PlannedFrame::attachment);
            since[i] = mixed ? uint8_t(both & ~PlannedFrame::attachment) : both;
        }
    }
    // Half of the images are reached by an index computed on the GPU.
    void expose(Planner::Access& access, Planner::Texture image, bool indexed) {
        if (indexed) {
            table->insert(image);
            access.tables = {table};
        } else {
            access.textures.push_back(image);
        }
    }
    Planner::Access access(Uses& uses) {
        Planner::Access result;
        for (unsigned i = 0; i < uses.size(); ++i) {
            if ((uses[i] & PlannedFrame::write) || pick(4)) {
                continue;
            }
            bool stores = !uses[i] && !pick(6);
            uses[i] |= uses[i]  ? PlannedFrame::sampled
                       : stores ? PlannedFrame::write
                                : PlannedFrame::read;
            result.stores |= stores;
            if (i < PlannedFrame::images) {
                expose(result, frame.image(i), !stores && pick(2));
            }
        }
        return result;
    }
    void draw() {
        Uses uses{}, arguments{};
        Planner::Targets targets;
        targets.whole = pick(8);
        targets.layers = targets.samples = 1;
        auto first = pick(2) * 2;
        for (unsigned i = 0; i < 2; ++i) {
            auto image = first + i;
            bool written = !i || pick(3);
            auto slot = i ? Planner::depthSlot : 0;
            targets.slots[slot] = {frame.image(image), frame.image(image), written};
            uses[image] =
                PlannedFrame::attachment | (written ? PlannedFrame::write : PlannedFrame::read);
        }
        auto reads = access(uses);
        if (!pick(3)) {
            arguments[PlannedFrame::images + pick(3)] = PlannedFrame::read;
        }
        auto all = uses;
        for (unsigned i = 0; i < all.size(); ++i) {
            all[i] |= arguments[i];
        }
        synchronize(all);
        frame.draw(targets, reads, uses, arguments);
    }
    void step() {
        auto kind = pick(16);
        Uses uses{};
        if (kind < 8) {
            draw();
        } else if (kind < 12) {
            auto reads = access(uses);
            synchronize(uses);
            frame.dispatch(reads, uses);
        } else if (kind < 15) {
            auto target = pick(4);
            uses[target] = PlannedFrame::write | PlannedFrame::attachment;
            synchronize(uses);
            frame.clear(target, pick(4));
        } else {
            access(uses);
            synchronize(uses);
            frame.serial(uses);
        }
    }
};
void testPassOrder() {
    size_t work = 0, encoders = 0;
    for (unsigned seed = 0; seed < 4000; ++seed) {
        RandomFrame random(seed);
        for (unsigned i = 0; i < 40; ++i) {
            random.step();
        }
        random.frame.finish();
        check(random.frame.sound());
        work += random.frame.guest;
        encoders += random.frame.encoders;
    }
    check(encoders < work);
}
Planner::Targets sceneTargets(const PlannedFrame& frame, bool depth) {
    Planner::Targets targets;
    targets.whole = true;
    targets.layers = targets.samples = 1;
    targets.slots[0] = {frame.image(0), frame.image(0), true};
    targets.slots[Planner::depthSlot] = {frame.image(1), frame.image(1), depth};
    return targets;
}
void testPassGroups() {
    // Clears become load actions, and barriers alone do not split a pass.
    PlannedFrame scene;
    auto targets = sceneTargets(scene, true);
    scene.clear(0, true);
    scene.clear(1, true);
    for (unsigned i = 0; i < 100; ++i) {
        scene.barrier();
        scene.draw(targets, {{scene.image(3)}}, {});
    }
    // A dispatch with no barrier runs beside the ones before it, ahead of the
    // pass that is still open only if nothing separates them.
    scene.finish();
    check(scene.passes == 1);
    PlannedFrame mixed;
    mixed.dispatch({}, {});
    mixed.dispatch({}, {});
    check(mixed.group == 0);
    mixed.barrier();
    mixed.dispatch({}, {});
    check(mixed.group == 1);
    mixed.draw(targets, {}, {});
    mixed.dispatch({}, {});
    mixed.draw(targets, {}, {});
    mixed.finish();
    check(mixed.passes == 1);
    // Sampling a target needs the tiles stored, with or without a barrier.
    PlannedFrame feedback;
    auto fixed = sceneTargets(feedback, false), writes = sceneTargets(feedback, true);
    feedback.draw(fixed, {{feedback.image(1)}}, {});
    feedback.draw(fixed, {{feedback.image(1)}}, {});
    feedback.draw(writes, {}, {});
    feedback.draw(writes, {{feedback.image(0)}}, {});
    feedback.finish();
    check(feedback.passes == 3);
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
        testAlternateBindings();
        testNativeOptions();
        testGroupDimensions();
        testGraphicsLayout();
        testDecoder();
        testDescriptorPaths();
        testDescriptorData();
        testImageViewControls();
        testSamplingOperands();
        testRawBufferOperations();
        testDescriptorSelection();
        testDescriptorCarry();
        testInferredHeaps();
        testLaneLoads();
        testLaneExchange();
        testSeparateHalves();
        testSharedOrder();
        testDoubleSums();
        testBuiltMemory();
        testImplicitTable();
        testMemoryInputs();
        testRawDescriptor();
        testExposureInterval();
        testLoopBindings();
        testNextRecordBindings();
        testRootAddressPair();
        testOperands();
        testFlow();
        testRegisterValues();
        testPassGroups();
        testPassOrder();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
