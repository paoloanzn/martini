#include "cpu_translation/lift_to_c.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
// A synthetic AMD64 PE with file offsets equal to RVAs. Keep function starts
// unaligned unless the test specifically exercises the padding pass.
struct DiscoveryImage {
    std::vector<uint8_t> bytes = std::vector<uint8_t>(0x3000);
    void put(size_t at, uint32_t word) {
        std::memcpy(bytes.data() + at, &word, sizeof word);
    }
    void code(size_t at, std::initializer_list<uint8_t> data) {
        std::ranges::copy(data, bytes.begin() + at);
    }
    DiscoveryImage() {
        put(0, 0x5a4d);
        put(0x3c, 0x80);
        put(0x80, 0x4550);
        put(0x84, 0x28664);
        put(0x94, 0xf0);
        put(0x98, 0x20b);
        put(0xa8, 0x1000);
        put(0xb0, 0x400000);
        put(0xb8, 0x1000);
        put(0xbc, 0x200);
        put(0xd0, 0x3000);
        put(0xd4, 0x200);
        put(0x104, 16);
        put(0x120, 0x2000);
        put(0x124, 12);
        for (size_t section : {0x188, 0x1b0}) {
            auto base = section == 0x188 ? 0x1000 : 0x2000;
            put(section + 8, 0x1000);
            put(section + 12, base);
            put(section + 16, 0x1000);
            put(section + 20, base);
            put(section + 36, section == 0x188 ? 0x60000020 : 0x40000040);
        }
        // Call a thunk, then take the address of a leaf callback.
        code(0x1000, {0xe8, 0x9c, 0, 0, 0, 0x48, 0x8d, 0x05, 0x85, 0, 0, 0, 0xc3});
        code(0x100d, {0xcc, 0x66, 0x90, 0x31, 0xc0, 0xc3});
        code(0x10a1, {0xe9, 0x5f, 0xff, 0xff, 0xff}); // Jump back into the parent.
        for (auto rva : {0x1091, 0x10b1, 0x10c1, 0x10d1, 0x10e1}) {
            bytes[rva] = 0xc3;
        }
        put(0x2000, 0x1000);
        put(0x2004, 0x100d);
        put(0x2008, 0x2040);
        put(0x2040, 9); // EHANDLER, zero unwind codes
        put(0x2044, 0x10b1);
        put(0x2048, 0x2050);
        put(0x2050, 0x19930522); // FH3 with one cleanup action and one catch
        put(0x2054, 1);
        put(0x2058, 0x2070);
        put(0x205c, 1);
        put(0x2060, 0x2080);
        put(0x2074, 0x10c1);
        put(0x208c, 1);
        put(0x2090, 0x20a0);
        put(0x20ac, 0x10d1);
    }
};
void verifySwitches() {
    // CMP/JA; LEA RDX, [RIP + table]; MOVSXD; ADD; JMP. The cases lie beyond
    // the default return. Only the checked entries belong to this switch.
    DiscoveryImage test;
    test.put(0x10a2, 0x1201 - 0x10a6);
    test.code(0x1201, {0x83, 0xf9, 2, 0x77, 0x19, 0x48, 0x8d, 0x15});
    test.put(0x1209, 0x2300 - 0x120d);
    test.code(0x120d, {0x48, 0x63, 0x04, 0x8a, 0x48, 0x01, 0xd0, 0xff, 0xe0});
    std::fill(test.bytes.begin() + 0x1216, test.bytes.begin() + 0x1250, 0xcc);
    for (auto pc : {0x121f, 0x1221, 0x1231, 0x1241}) {
        test.code(pc, {0x90, 0xc3});
    }
    auto verify = [&](uint32_t expected) {
        auto image = martini::xbox::Image::parse(test.bytes);
        auto functions = martini::cpu::discover(image);
        if (functions.back().begin != 0x1201 || functions.back().end != expected) {
            throw std::runtime_error("incorrect bounded switch extent");
        }
    };
    test.put(0x2300, 0x1221u - 0x2300);
    test.put(0x2304, 0x1000u - 0x2300); // External tail call between two local cases.
    test.put(0x2308, 0x1241u - 0x2300);
    verify(0x1243);
    test.put(0x2304, 0x2000u - 0x2300); // Non-code terminates even a checked table.
    verify(0x1223);
    test.put(0x2304, 0x1231u - 0x2300);
    test.code(0x1214, {0x31, 0xc0, 0xff, 0xe0}); // Clobbered target.
    verify(0x1221);
    test.code(0x120d,
              {0x0f, 0xb6, 0x4c, 0x0a, 0x40, 0x48, 0x63, 0x04, 0x8a, 0x48, 0x01, 0xd0, 0xff, 0xe0});
    test.code(0x2340, {0, 1, 1}); // Three selectors, only two offsets.
    verify(0x1233);
    test.code(0x120d, {0x0f, 0xb7, 0x04, 0x8a, 0x48, 0x01, 0xd0, 0xff, 0xe0});
    verify(0x1243);
}
void verifyDiscovery() {
    auto image = martini::xbox::Image::parse(DiscoveryImage{}.bytes);
    auto functions = martini::cpu::discover(image);
    auto seeds = martini::cpu::discoverSeeds(image);
    auto edges = martini::cpu::escapingTargets(image, seeds);
    if (seeds.size() != 6 || !edges.uncovered.empty() ||
        edges.interior != std::set<uint32_t>{0x1005}) {
        throw std::runtime_error("unexpected synthetic PE discovery seeds or interior targets");
    }
    constexpr std::array<uint32_t, 3> extra{0x10e1, 0x100c, 0x1006};
    auto extended = martini::cpu::discover(image, extra);
    auto aliases = martini::cpu::innerEntries(image, extended, extra);
    if (extended.size() != 8 || extended.back().begin != 0x10e1 ||
        aliases != martini::cpu::InnerEntries{{0x1000, {0x1005, 0x100c}}}) {
        throw std::runtime_error("runtime entries must land at instruction boundaries");
    }
    std::vector<uint32_t> starts;
    for (auto& f : functions) {
        starts.push_back(f.begin);
    }
    if (starts != std::vector<uint32_t>{0x1000, 0x1010, 0x1091, 0x10a1, 0x10b1, 0x10c1, 0x10d1}) {
        throw std::runtime_error("unexpected synthetic PE function starts");
    }
}
void emit(std::ostream& out, uint32_t rva, std::initializer_list<uint8_t> instructions) {
    auto translated = martini::cpu::lift({instructions.begin(), instructions.size()}, rva);
    if (!translated.failure.empty()) {
        throw std::runtime_error("fixture did not lift: " + translated.failure);
    }
    out << translated.source;
}
void orderingFixtures(std::ostream& out) {
    auto verify = [&](uint32_t rva, std::initializer_list<uint8_t> bytes,
                      std::initializer_list<std::string_view> expected) {
        auto result = martini::cpu::lift({bytes.begin(), bytes.size()}, rva);
        if (!result.failure.empty()) {
            throw std::runtime_error("memory fixture did not lift: " + result.failure);
        }
        for (auto part : expected) {
            if (!result.source.contains(part)) {
                throw std::runtime_error("missing memory operation: " + std::string(part));
            }
        }
        out << result.source;
    };
    // A worker updates a counter on the waiter's stack. Plain CMP/JNE optimizes to `b .`.
    verify(0x2600, {0x83, 0x7c, 0x24, 0x38, 3, 0x75, 0xf9, 0xc3}, {"guest_acquire("});
    // The local read after the poll is not shared.
    verify(0x2610,
           {0x8b, 0x44, 0x24, 0x38, 0x83, 0xf8, 3, 0x75, 0xf7, 0x8b, 0x4c, 0x24, 0x40, 0xc3},
           {"guest_acquire(", "guest_load("});
    // A loop doing its own increment doesn't depend on a worker.
    verify(0x2620, {0xff, 0x44, 0x24, 0x38, 0x83, 0x7c, 0x24, 0x38, 3, 0x75, 0xf5, 0xc3},
           {"guest_load(", "guest_store("});
    verify(0x2630, {0xf3, 0x90, 0x89, 0x11, 0x8b, 0x01, 0xc3},
           {"\"yield\" ::: \"memory\"", "guest_release(", "guest_acquire("});
    verify(0x2640, {0xc5, 0xfa, 0x10, 0x01, 0xc5, 0xfa, 0x11, 0x02, 0xc3},
           {"guest_acquire(", "guest_release("});
    out << "const GuestEntry ordering[]={";
    for (unsigned i = 0x2600; i <= 0x2640; i += 16) {
        out << "{" << i << ",fn_" << i << "},";
    }
    out << "};\n";
}
void integerFixtures(std::ostream& out) {
    // Compare until mismatch or match, then snapshot flags without changing the count.
    emit(out, 0x2700, {0xfc, 0xf3, 0xa6, 0x9f, 0xc3});
    emit(out, 0x2710, {0xf2, 0x66, 0xa7, 0x9f, 0xc3});
    emit(out, 0x2720, {0xf3, 0xa7, 0x9f, 0xc3});
    emit(out, 0x2730, {0x48, 0xa7, 0x9f, 0xc3});
    // Narrow LODS preserves the high bits. A dword load zero-extends to RAX.
    emit(out, 0x2740, {0xf3, 0xac, 0xc3});
    emit(out, 0x2750, {0x66, 0xad, 0xc3});
    emit(out, 0x2760, {0xf3, 0xad, 0xc3});
    emit(out, 0x2770, {0x48, 0xad, 0xc3});
    // LOCK NEG updates flags, LOCK NOT leaves them intact.
    emit(out, 0x2780, {0x66, 0xf0, 0xf7, 0x19, 0x9f, 0x0f, 0x90, 0xc0, 0xc3});
    emit(out, 0x2790, {0x9e, 0xf0, 0xf6, 0x11, 0x9f, 0xc3});
    emit(out, 0x27a0, {0x0f, 0xc1, 0xd0, 0x0f, 0x92, 0xc1, 0xc3});
    emit(out, 0x27b0, {0x48, 0x0f, 0xc1, 0x11, 0x9f, 0xc3});
    emit(out, 0x27c0, {0x0f, 0x31, 0xc3});
    // SAHF preserves OF, and aliases of XADD must leave the sum in the destination.
    emit(out, 0x27d0, {0x80, 0xc1, 1, 0x9e, 0x9f, 0x0f, 0x90, 0xc0, 0xc3});
    emit(out, 0x27e0, {0x48, 0x0f, 0xc1, 0xc0, 0xc3});
    out << "const GuestEntry integers[]={";
    for (unsigned i = 0x2700; i <= 0x27e0; i += 16) {
        out << "{" << i << ",fn_" << i << "},";
    }
    out << "};\n";
}
void chainedFixture(std::ostream& out) {
    // JMP RCX transfers to one of two noncontiguous fragments of the same function.
    constexpr std::array<uint8_t, 2> jump = {0xff, 0xe1};
    constexpr std::array<uint8_t, 6> one = {0xb8, 1, 0, 0, 0, 0xc3};
    constexpr std::array<uint8_t, 6> two = {0xb8, 2, 0, 0, 0, 0xc3};
    const std::array<martini::cpu::Fragment, 3> fragments = {
        {{jump, 0x2300}, {one, 0x2350}, {two, 0x2390}}};
    auto translation = martini::cpu::lift(fragments);
    if (!translation.failure.empty()) {
        throw std::runtime_error("chained fixture did not lift");
    }
    out << translation.source << "const GuestEntry branches[]={{8960,fn_8960}};\n";
}
void generate(std::ostream& out) {
    out << "#include \"cpu_translation/vector_lanes.h\"\n";
    verifyDiscovery();
    verifySwitches();
    orderingFixtures(out);
    integerFixtures(out);
    chainedFixture(out);
    // QueryApiImpl through the import table; initialize and read through a COM vtable.
    emit(out, 0x2500, {0xff, 0x25, 0xfa, 0x02, 0, 0});
    emit(out, 0x2510, {0x48, 0x8b, 0x01, 0xff, 0x60, 0x20});
    emit(out, 0x2520, {0x48, 0x8b, 0x01, 0xff, 0xa0, 0xa0, 0, 0, 0});
    // Two guest callbacks increment their context and sum container/blob sizes.
    emit(out, 0x2530,
         {0x48, 0xff, 0x02, 0x48, 0x8b, 0x41, 0x18, 0x48, 0x01, 0x42, 8, 0xb8, 1, 0, 0, 0, 0xc3});
    emit(out, 0x2540,
         {0x48, 0xff, 0x02, 0x8b, 0x41, 8, 0x48, 0x01, 0x42, 8, 0xb8, 1, 0, 0, 0, 0xc3});
    out << "const GuestEntry "
           "saveCalls[]={{9472,fn_9472},{9488,fn_9488},{9504,fn_9504},{9520,fn_9520},{9536,fn_9536}"
           "};\n";
    // Sum 1..n in a register loop; zero takes the forward branch.
    emit(out, 0x1000,
         {0x31, 0xc0, 0x85, 0xc9, 0x74, 0x06, 0x01, 0xc8, 0xff, 0xc9, 0x75, 0xfa, 0xc3});
    // Allocate home space, copy the fifth argument, then call [rip + 0xeec] (IAT slot 0x2000).
    emit(out, 0x1100, {0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x44, 0x24, 0x50, 0x48, 0x89, 0x44, 0x24,
                       0x20, 0xff, 0x15, 0xec, 0x0e, 0,    0,    0x48, 0x83, 0xc4, 0x28, 0xc3});
    // Signed compare, conditional move, partial register, zero extension.
    emit(out, 0x1200,
         {0x89, 0xc8, 0x39, 0xd1, 0x0f, 0x4c, 0xc2, 0xb4, 0x42, 0x0f, 0xb7, 0xc0, 0xc3});
    // Read the guest TEB self pointer and compare it to the address in GS.
    emit(out, 0x1300, {0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0, 0, 0, 0xc3});
    // A translated call to another translated function.
    emit(out, 0x1400,
         {0x48, 0x83, 0xec, 0x28, 0xe8, 0xf7, 0xfb, 0xff, 0xff, 0x48, 0x83, 0xc4, 0x28, 0xc3});
    // Tail call via a second IAT slot. The native arguments mix floating-point and narrow integers.
    emit(out, 0x1500, {0xff, 0x25, 0x02, 0x0b, 0, 0});
    // Two scalar lanes from the Microsoft x64 FP argument registers.
    emit(out, 0x1600, {0xc5, 0xfa, 0x58, 0xc1, 0xc3});
    // YMM xor must clear the upper half, too.
    emit(out, 0x1700, {0xc5, 0xfc, 0x57, 0xc0, 0xc3});
    // Signed 64-bit division with CQO.
    emit(out, 0x1800, {0x48, 0x89, 0xc8, 0x49, 0x89, 0xd1, 0x48, 0x99, 0x49, 0xf7, 0xf9, 0xc3});
    // Atomic exchange and compare-exchange against a shared host word.
    emit(out, 0x1900, {0x48, 0x87, 0x11, 0x48, 0x89, 0xd0, 0xc3});
    emit(out, 0x1a00, {0x48, 0x89, 0xd0, 0xf0, 0x4c, 0x0f, 0xb1, 0x01, 0xc3});
    emit(out, 0x1b00, {0xf0, 0x48, 0xff, 0x01, 0x48, 0x8b, 0x01, 0xc3});
    // VFMADD213SS xmm0, xmm1, xmm2
    emit(out, 0x1c00, {0xc4, 0xe2, 0x71, 0xa9, 0xc2, 0xc3});
    // Mask, reciprocal, variable blend, signed shuffle and test.
    emit(out, 0x2200, {0xc5, 0xf9, 0xd7, 0xc0, 0xc3});
    emit(out, 0x2210, {0xc5, 0xfa, 0x52, 0xc0, 0xc3});
    emit(out, 0x2220, {0xc4, 0xe3, 0x79, 0x4a, 0xc1, 0x20, 0xc3});
    emit(out, 0x2230, {0xc5, 0xf9, 0x72, 0xe0, 0x03, 0xc3});
    emit(out, 0x2240, {0xc4, 0xe2, 0x79, 0x22, 0xc0, 0xc3});
    emit(out, 0x2250, {0xc4, 0xe2, 0x79, 0x0e, 0xc1, 0x0f, 0x94, 0xc0, 0x0f, 0x92, 0xc2, 0xc3});
    emit(out, 0x2260, {0xc5, 0xf8, 0x53, 0xc0, 0xc3});
    emit(out, 0x2270, {0xc5, 0xfa, 0x16, 0xc0, 0xc3});
    // Masked memory, lane-local shuffles, variable shifts and integer operations.
    emit(out, 0x2280, {0xc4, 0xe2, 0x71, 0x8c, 0x01, 0xc3});
    emit(out, 0x2290, {0xc4, 0xe2, 0xf1, 0x8e, 0x11, 0xc3});
    emit(out, 0x22a0, {0xc4, 0xe2, 0x79, 0x00, 0xc1, 0xc3});
    emit(out, 0x22b0, {0xc5, 0xfb, 0x70, 0xc0, 0x1b, 0xc3});
    emit(out, 0x22c0, {0xc4, 0xe2, 0x79, 0x45, 0xc1, 0xc3});
    emit(out, 0x22d0, {0xc4, 0xe2, 0x79, 0x3e, 0xc1, 0xc3});
    emit(out, 0x22e0, {0xf0, 0x48, 0x0f, 0xb3, 0x11, 0x0f, 0x92, 0xc0, 0xc3});
    emit(out, 0x22f0, {0xf3, 0x48, 0x0f, 0xb8, 0xc1, 0xc3});
    emit(out, 0x2400, {0x48, 0x0f, 0x38, 0xf0, 0x01, 0xc3});
    emit(out, 0x2410, {0x89, 0xc8, 0x98, 0xc3});
    emit(out, 0x2420, {0xc4, 0xe2, 0x38, 0xf7, 0x04, 0x91, 0xc3});
    emit(out, 0x2430, {0xc5, 0xfd, 0xe3, 0xc1, 0xc3});
    emit(out, 0x2440, {0xc5, 0xfd, 0xe0, 0xc1, 0xc3});
    emit(out, 0x2450, {0xc4, 0xe2, 0x7d, 0x04, 0xc1, 0xc3});
    emit(out, 0x2460, {0x39, 0xd1, 0x9c, 0x31, 0xc0, 0x9d, 0x9c, 0x58, 0xc3});
    emit(out, 0x2470, {0x48, 0x89, 0xd7, 0x44, 0x89, 0xc0, 0xf2, 0xae, 0x0f, 0x94, 0xc0, 0xc3});
    emit(out, 0x2480, {0x48, 0x89, 0xd7, 0x44, 0x89, 0xc0, 0xf3, 0xaf, 0x0f, 0x94, 0xc0, 0xc3});
    out << "const GuestEntry endian[]={";
    for (unsigned i = 0x2400; i <= 0x2480; i += 16) {
        out << "{" << i << ",fn_" << i << "},";
    }
    out << "};\n";
    out << "const GuestEntry lanes[]={\n";
    for (unsigned i = 0x2200; i < 0x2300; i += 16) {
        out << "{" << i << ",fn_" << i << "},\n";
    }
    out << "};\n";
    // Import thunks exercise Win64 -> native calls using the actual guest IAT.
    for (unsigned i = 0; i < 13; ++i) {
        const auto thunk = 0x1d00 + 16 * i;
        const auto offset = 0x2100 + 8 * i - thunk - 6;
        emit(out, thunk, {0xff, 0x25, uint8_t(offset), uint8_t(offset >> 8), 0, 0});
    }
    out << "const GuestEntry imports[]={\n";
    for (unsigned i = 0; i < 13; ++i) {
        const auto thunk = 0x1d00 + 16 * i;
        out << "{" << thunk << ",fn_" << thunk << "},\n";
    }
    out << "};\n";
    out << "const GuestEntry fixtures[]={\n";
    for (unsigned i = 0x1000; i <= 0x1c00; i += 0x100) {
        out << "{" << i << ",fn_" << i << "},\n";
    }
    out << "};\n";
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        std::ofstream out(argv[1]);
        generate(out);
        out.close();
        return out ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
