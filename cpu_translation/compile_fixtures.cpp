#include "cpu_translation/lift_to_c.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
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
    auto image = martini::xbox::Image::parse(test.bytes);
    auto targets = martini::cpu::recoveryTargets(image, {0x1201, 0x1243}, {});
    if (targets.cases[0x1214] != std::vector<uint32_t>{0x1221, 0x1000, 0x1241}) {
        throw std::runtime_error("register switch lost external tail call");
    }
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
void verifyImageChecks() {
    DiscoveryImage test;
    test.code(0x1100, {0xe8, 0x3b, 0, 0, 0, 0xc3}); // call 1140; ret
    test.code(0x1140, {0xc3});
    test.code(0x1160, {0x90, 0x90, 0xc3});
    auto image = martini::xbox::Image::parse(test.bytes);
    using martini::xbox::Function;
    auto check = [&](std::initializer_list<Function> functions,
                     std::span<const uint32_t> seeds = {}) {
        return martini::cpu::translate(image, functions, nullptr,
                                       {.seeds = seeds, .checkOnly = true})
            .findings;
    };
    const Function caller{0x1100, 0x1106}, callee{0x1140, 0x1141};
    constexpr uint32_t invalid[]{0x4000};
    if (!check({caller, callee}).empty() || !check({caller}).contains(callee.begin) ||
        !check({callee}, invalid).contains(invalid[0]) ||
        !check({{0x1160, 0x1161}}).contains(0x1161) ||
        !check({{0x1160, 0x1163}, {0x1161, 0x1163}}).contains(0x1161)) {
        throw std::runtime_error("unexpected whole-image validation result");
    }
}
void verifyAdjacentSwitches() {
    DiscoveryImage test;
    // Two tables with different relative bases sit next to each other. The
    // second table's address is saved in RBX across a call and restored.
    test.code(0x1100, {0x48, 0x8d, 0x15});
    test.put(0x1103, 0x2300 - 0x1107);
    test.code(0x1107, {0x48, 0x63, 4, 0x8a, 0x48, 1, 0xd0, 0xff, 0xe0});
    test.code(0x1110, {0x48, 0x8d, 0x15});
    test.put(0x1113, 0x2308 - 0x1117);
    test.code(0x1117, {0x48, 0x89, 0xd3, 0xe8, 0,    0,    0, 0,    0x48, 0x89,
                       0xda, 0x48, 0x63, 4,    0x8a, 0x48, 1, 0xd0, 0xff, 0xe0});
    test.code(0x1130, {0xc3, 0xc3, 0xc3, 0xc3});
    test.put(0x2300, 0x1130u - 0x2300);
    test.put(0x2304, 0x1131u - 0x2300);
    test.put(0x2308, 0x1132u - 0x2308);
    test.put(0x230c, 0x1133u - 0x2308);
    auto image = martini::xbox::Image::parse(test.bytes);
    auto targets = martini::cpu::recoveryTargets(image, {0x1100, 0x1134}, {});
    if (targets.cases[0x110e] != std::vector<uint32_t>{0x1130, 0x1131} ||
        targets.cases[0x1129] != std::vector<uint32_t>{0x1132, 0x1133}) {
        throw std::runtime_error("adjacent switch tables overlapped or lost a saved base");
    }
}
void verifySplitSwitch() {
    // Synthetic MSVC layout: the bounded dispatch, cases and final return are
    // separate chained .pdata entries. The table tails the last range.
    DiscoveryImage test;
    test.code(0x1100, {0x83, 0xf9, 2, 0x77, 0x13, 0x48, 0x8d, 0x15});
    test.put(0x1108, 0u - 0x110c);
    test.code(0x110c, {0x8b, 0x84, 0x8a, 0x40, 0x11, 0, 0, 0x48, 1, 0xd0, 0xff, 0xe0, 0xc3});
    test.code(0x1120, {0x31, 0xc0, 0xc3});
    test.code(0x1130, {0xff, 0xc0, 0xc3});
    test.code(0x1138, {0x31, 0xd2, 0xc3, 0x06}); // Unreachable padding must not hide the owner.
    test.put(0x1140, 0x1120);
    test.put(0x1144, 0x1130);
    test.put(0x1148, 0x1138);
    auto image = martini::xbox::Image::parse(test.bytes);
    image.functions = {{0x1100, 0x1119},
                       {0x1120, 0x1123, 0, 0x1100},
                       {0x1130, 0x1133, 0, 0x1100},
                       {0x1138, 0x114c, 0, 0x1130}};
    auto targets = martini::cpu::recoveryTargets(image, image.functions.front(),
                                                 std::span(image.functions).subspan(1));
    std::ostringstream unit;
    auto report = martini::cpu::translate(image, image.functions, &unit);
    if (targets.cases[0x1116] != std::vector<uint32_t>{0x1120, 0x1130, 0x1138} ||
        report.lifted != 1 || !unit.str().contains("{4352,fn_4352}")) {
        throw std::runtime_error("chained switch lost its function or cold cases");
    }
}
void verifyContinuations() {
    DiscoveryImage test;
    test.code(0x1000, {0xc3, 0x90, 0xd9, 0xe8, 0xc3}); // RET; NOP; FLD1; RET
    test.put(0x2004, 0x1005);
    test.put(0x2048, 1);
    test.put(0x204c, 0x1000);
    test.put(0x2050, 0x1001);
    test.put(0x2054, 1);
    test.put(0x2058, 0x1002);
    auto verify = [&](size_t expected) {
        auto image = martini::xbox::Image::parse(test.bytes);
        auto report = martini::cpu::translate(image, image.functions, nullptr);
        if (report.lifted != expected) {
            throw std::runtime_error("incorrect exception continuation reachability");
        }
    };
    verify(0); // An unsupported instruction at the SEH landing pad must stay live.
    test.put(0x2058, 0x1004);
    verify(1);
    test.code(0x1000, {0x8b, 0x01, 0x90, 0xc3, 0xc3}); // Faultable load with an SEH continuation.
    auto image = martini::xbox::Image::parse(test.bytes);
    std::ostringstream unit;
    auto report = martini::cpu::translate(image, image.functions, &unit);
    auto code = unit.str();
    if (report.lifted != 1 || !code.contains("body_4096") || !code.contains("guest->rip=") ||
        !code.contains("case 4100ULL:goto pc_4100;") || !code.contains("fn_4100(")) {
        throw std::runtime_error("missing resumable landing pad");
    }
    test.code(0x1000, {0xc3, 0x90, 0xd9, 0xe8, 0xc3});
    test.put(0x2058, 0);
    test.bytes[0x1001] = 0xd9;
    test.bytes[0x1002] = 0xe8;
    verify(0); // A non-padding orphan immediately after RET has its own entry.
}
void verifyDiscoveryEdges() {
    // The sweep must cross a return and an invalid byte. The local branch and
    // non-code LEA are not escapes; the call enters another function midway.
    DiscoveryImage test;
    test.code(0x1100, {0xeb, 0x00, 0xc3, 0x06, 0xe8});
    test.put(0x1105, 0x1005u - 0x1109);
    test.code(0x1109, {0x48, 0x8d, 0x05});
    test.put(0x110c, 0x2000 - 0x1110);
    test.code(0x1110, {0x48, 0x8d, 0x05});
    test.put(0x1113, 0x11a3 - 0x1117);
    test.code(0x1117, {0xe9});
    test.put(0x1118, 0x1000u - 0x111c);
    auto image = martini::xbox::Image::parse(test.bytes);
    auto targets = martini::cpu::sweep(image, 0x1100, 0x111c);
    const std::array<martini::xbox::Function, 2> extents{{{0x1100, 0x111c}, {0x1000, 0x100d}}};
    auto edges = martini::cpu::escapingTargets(image, extents);
    if (targets != std::vector<uint32_t>{0x1102, 0x1005, 0x11a3, 0x1000} ||
        edges.interior != std::set<uint32_t>{0x1005} ||
        edges.uncovered != std::set<uint32_t>{0x1091, 0x10a1, 0x11a3}) {
        throw std::runtime_error("linear sweep lost an instruction or misclassified a target");
    }
}
void verifyDiscoveryAddressSize() {
    DiscoveryImage test;
    test.code(0x1100, {0x67, 0x48, 0x8d, 0x05});
    test.put(0x1104, 0x1171 - 0x1108);
    test.code(0x1108, {0xe9});
    test.put(0x1109, 0u - 0x110d);
    auto image = martini::xbox::Image::parse(test.bytes);
    auto low = martini::cpu::sweep(image, 0x1100, 0x110d);
    image.base += 1ull << 32;
    auto high = martini::cpu::sweep(image, 0x1100, 0x110d);
    if (low != std::vector<uint32_t>{0x1171, 0} || high != std::vector<uint32_t>{0}) {
        throw std::runtime_error("incorrect EIP-relative address or zero direct target");
    }
}
void verifyDiscoverySources() {
    DiscoveryImage test;
    test.code(0x1151, {0xc3});
    test.code(0x1161, {0xc3});
    test.code(0x1171, {0xc3});
    test.code(0x1181, {0x06});
    test.put(0x2320, 0x401171);
    test.put(0x2328, 0x401181);
    test.put(0x2330, 0x401191);
    auto image = martini::xbox::Image::parse(test.bytes);
    image.callbacks.push_back(0x1151);
    image.exports.push_back({"leaf", 0x1161, 1, {}});
    image.relocations = {0x2320, 0x2328, 0x2330};
    image.functions.push_back(image.functions.front());
    auto functions = martini::cpu::discoverSeeds(image);
    if (functions.size() != 9 || functions[6].begin != 0x1151 || functions[7].begin != 0x1161 ||
        functions[8].begin != 0x1171 || martini::cpu::plausibleStart(image, 0x1181) ||
        martini::cpu::plausibleStart(image, 0x1191)) {
        throw std::runtime_error("TLS/export/DIR64 discovery or duplicate pdata filtering failed");
    }
}
void verifyDiscoveryPadding() {
    DiscoveryImage test;
    std::fill(test.bytes.begin() + 0x1101, test.bytes.begin() + 0x1140, 0xcc);
    test.code(0x110e, {0x66, 0x90, 0x31, 0xc0, 0xc3});
    test.code(0x1120, {0xff, 0xe0});
    test.code(0x1130, {0x75, 0x02, 0xc3, 0xcc, 0xc3}); // Skipped INT3 still spoils a clean gap.
    test.bytes[0x1fff] = 0xc3;
    auto image = martini::xbox::Image::parse(test.bytes);
    const std::array<martini::xbox::Function, 2> extents{{{0x1100, 0x1101}, {0x1140, 0x1141}}};
    if (martini::cpu::paddingStarts(image, extents) != std::vector<uint32_t>{0x1110, 0x1120} ||
        !martini::cpu::plausibleStart(image, 0x1fff)) {
        throw std::runtime_error("padding walk crossed a dirty gap or missed a clean function");
    }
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
void verifyDescriptorCopy() {
    // AND EAX,7fe0; VMOVUPS YMM0,[RCX]; VMOVUPS [RDX+RAX],YMM0; RET.
    std::array<uint8_t, 15> bytes{0x25, 0xe0, 0x7f, 0,    0,    0xc5, 0xfc, 0x10,
                                  0x01, 0xc5, 0xfc, 0x11, 0x04, 0x02, 0xc3};
    auto verify = [&](bool mark) {
        auto translation = martini::cpu::lift(bytes, 0x1000);
        auto call = translation.source.find("guest_mark_descriptor(");
        if (!translation.failure.empty() || translation.descriptorStores != size_t(mark) ||
            (call != std::string::npos) != mark ||
            (mark && translation.source.find("vector_store(") >= call)) {
            throw std::runtime_error("incorrect shader-visible descriptor store");
        }
    };
    verify(true);
    bytes[1] = 0xc0;
    verify(false);
    bytes[1] = 0xe0;
    bytes[12] = 0x0c; // Store from a different YMM register.
    verify(false);
}
void verifyRegisterFlow() {
    // Keep RBX and the arguments across a vtable call. R10 only supplies the
    // call address, so it is neither spilled nor reloaded after the call.
    constexpr std::array<uint8_t, 29> bytes{
        0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xcb, 0x4c, 0x8b, 0x11, 0xba, 7,    0,   0,
        0,    0x41, 0xff, 0x52, 0x40, 0x03, 0x43, 8,    0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3};
    auto code = martini::cpu::lift(bytes, 0x1000).source;
    auto at = code.find("if(d->call(d,guest,a))return -1;");
    if (at == code.npos) {
        throw std::runtime_error("missing indirect call");
    }
    auto before = code.substr(0, at);
    auto after = code.substr(at, code.find('\n', at) - at);
    if (!before.contains("guest->r[3]=c->r[3];") || !before.contains("guest->r[4]=c->r[4];") ||
        !before.contains("guest->r[2]=c->r[2];") || before.contains("guest->r[10]=") ||
        !after.contains("c->r[0]=guest->r[0];") || !after.contains("c->r[3]=guest->r[3];") ||
        !after.contains("c->r[4]=guest->r[4];") || after.contains("guest->r[10]") ||
        after.contains("guest->r[1]") || after.contains("guest->r[2]")) {
        throw std::runtime_error("incorrect call spill or reload set");
    }
}
void verifyLiftAudit() {
    // Both unreachable FLD1s are diagnosed. The fall-through at the end
    // is reachable only from the branch and is legal only with a successor.
    constexpr std::array<uint8_t, 9> bytes{0xeb, 4, 0xd9, 0xe8, 0xd9, 0xe8, 0x83, 0xc0, 2};
    const std::array<martini::cpu::Fragment, 1> parts{{{bytes, 0x1000}}};
    auto audit = martini::cpu::inspectLift(parts, {});
    if (audit.reachable != std::set<uint32_t>{0x1000, 0x1006} || audit.unsupported.size() != 2 ||
        !audit.unsupported.contains(0x1002) || !audit.unsupported.contains(0x1004) ||
        audit.fallOffs != std::vector<uint32_t>{0x1009}) {
        throw std::runtime_error("incorrect unsupported or fall-through audit");
    }
    const std::array<martini::xbox::Function, 1> known{{{0x1009, 0x100a}}};
    if (!martini::cpu::inspectLift(parts, {}, known).fallOffs.empty()) {
        throw std::runtime_error("tail call reported as fall-through");
    }
}
void verifyFaultSpills(const std::string& code) {
    auto start = code.find("int body_7744(GuestDispatch* d,");
    if (start == code.npos) {
        throw std::runtime_error("missing guarded function");
    }
    auto body = code.substr(start);
    auto fault = body.find("guest->rip=");
    if (fault == body.npos || body.find("guest->r[0]=c->r[0];") > fault ||
        body.find("guest->r[2]=c->r[2];") > fault ||
        !body.contains("guest_divide_fault(d,guest,") ||
        !body.contains("case 7755ULL:goto pc_7755;") ||
        !body.contains("case 7762ULL:goto pc_7762;")) {
        throw std::runtime_error("divide did not publish its input state before the fault");
    }
}
void verifyLinkedUnit(std::ostream& out) {
    DiscoveryImage test;
    // Unknown fall-through is a trap. A known successor is a direct tail call.
    test.code(0x1e00, {0xb8, 1, 0, 0, 0, 0x83, 0xc0, 2, 0xc3});
    test.code(0x1e10, {0xe8, 0xeb, 0xff, 0xff, 0xff, 0xc3});
    test.code(0x1e20, {0xd9, 0xe8, 0xc3}); // Unsupported FLD1 retains its table entry.
    test.code(0x1e30, {0x48, 0x8d, 0x15, 0xc9, 4, 0, 0, 0xff, 0x24, 0xca, 0x90, 0xc3, 0xc3});
    test.put(0x2300, 0x401e3b);
    test.put(0x2308, 0x401e3c);
    // Guarded 100 / ECX, with an alternate landing pad returning 777.
    test.code(0x1e40, {0x48, 0x83, 0xec, 0x20, 0xb8, 100, 0, 0, 0, 0x31, 0xd2, 0xf7, 0xf1, 0x48,
                       0x83, 0xc4, 0x20, 0xc3, 0xb8, 9,   3, 0, 0, 0x48, 0x83, 0xc4, 0x20, 0xc3});
    test.put(0x2048, 1);
    test.put(0x204c, 0x1e40);
    test.put(0x2050, 0x1e4d);
    test.put(0x2054, 1);
    test.put(0x2058, 0x1e52);
    auto image = martini::xbox::Image::parse(test.bytes);
    image.functions = {{0x1e00, 0x1e08}, {0x1e08, 0x1e09}, {0x1e10, 0x1e16},
                       {0x1e20, 0x1e23}, {0x1e30, 0x1e3d}, {0x1e40, 0x1e5c, 0x2040}};
    std::ostringstream single;
    martini::cpu::translate(image, std::span(image.functions).first(1), &single);
    if (single.str().contains("run_7688") || !single.str().contains("return -3;")) {
        throw std::runtime_error("unknown fall-through was not trapped");
    }
    std::ostringstream unit;
    auto report = martini::cpu::translate(image, image.functions, &unit);
    auto code = unit.str();
    verifyFaultSpills(code);
    if (report.lifted != 5 || !code.contains("return run_7688(d,guest);") ||
        !code.contains("if(run_7680(d,guest))") || !code.contains("{7712,fn_7712}") ||
        !code.contains("goto resolve_target;") || !code.contains("case 7739ULL:goto pc_7739;") ||
        !code.contains("case 7740ULL:goto pc_7740;") || code.contains("case 7738ULL:")) {
        throw std::runtime_error("incorrect split calls, failed entry or address switch");
    }
    out << code;
}
void verifyImageLoads() {
    DiscoveryImage test;
    // Two RIP-relative reads from a read-only section; the second overlaps the IAT.
    test.code(0x1000, {0x8b, 5, 0xfa, 0x10, 0, 0, 0x8b, 0x0d, 0xfc, 0x10, 0, 0, 0xc3});
    test.put(0x108 + 12 * 8, 0x2108);
    test.put(0x10c + 12 * 8, 8);
    auto verify = [&](bool immutable) {
        auto image = martini::xbox::Image::parse(test.bytes);
        std::ostringstream unit;
        auto report = martini::cpu::translate(image, image.functions, &unit);
        auto code = unit.str();
        if (report.lifted != 1 || code.contains("guest_load(") != immutable ||
            !code.contains("guest_acquire(")) {
            throw std::runtime_error("incorrect immutable image access");
        }
    };
    verify(true);
    test.put(0x1b0 + 36, 0xc0000040);
    verify(false);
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
    // A genuine frame is local, a heap pointer in RBP is not. Keep polls ordered for both.
    verify(0x2650, {0x55, 0x48, 0x89, 0xe5, 0x89, 0x4d, 0xf8, 0x8b, 0x45, 0xf8, 0x5d, 0xc3},
           {"guest_store((0ULL+c->r[5]", "guest_load((0ULL+c->r[5]"});
    verify(0x2660, {0x55, 0x48, 0x89, 0xcd, 0x8b, 0x45, 8, 0x5d, 0xc3}, {"guest_acquire("});
    verify(0x2670, {0x55, 0x48, 0x89, 0xe5, 0x83, 0x7d, 0xf8, 3, 0x75, 0xfa, 0x5d, 0xc3},
           {"guest_acquire("});
    verify(0x2680, {0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0xcd, 0x89, 0x55, 8, 0x5d, 0xc3},
           {"guest_release("});
    out << "const GuestEntry ordering[]={";
    for (unsigned i = 0x2600; i <= 0x2680; i += 16) {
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
void bitFixtures(std::ostream& out) {
    // CMPXCHG register, locked memory, and destination aliasing the accumulator.
    emit(out, 0x2a00, {0x0f, 0xb1, 0xd1, 0x41, 0x0f, 0x94, 0xc3, 0xc3});
    emit(out, 0x2a10, {0xf0, 0x0f, 0xb1, 0x11, 0x41, 0x0f, 0x94, 0xc3, 0xc3});
    emit(out, 0x2a20, {0x0f, 0xb1, 0xd0, 0x41, 0x0f, 0x94, 0xc3, 0xc3});
    // Read the result flags with LAHF after each BMI operation and 16-bit double shift.
    emit(out, 0x2a30, {0xc4, 0xe2, 0xe8, 0xf3, 0xd9, 0x9f, 0xc3});
    emit(out, 0x2a40, {0xc4, 0xe2, 0xe8, 0xf3, 0xc9, 0x9f, 0xc3});
    emit(out, 0x2a50, {0xc4, 0xe2, 0xe8, 0xf3, 0xd1, 0x9f, 0xc3});
    emit(out, 0x2a60, {0xc4, 0xe2, 0xb8, 0xf7, 0xd1, 0x9f, 0xc3});
    emit(out, 0x2a70, {0xc4, 0xe2, 0xb8, 0xf5, 0xd1, 0x9f, 0xc3});
    emit(out, 0x2a80, {0x9e, 0x66, 0x0f, 0xa5, 0xda, 0x9f, 0xc3});
    emit(out, 0x2a90, {0x9e, 0x66, 0x0f, 0xad, 0xda, 0x9f, 0xc3});
    // CMOVE with a 32-bit destination clears its high half on either path.
    emit(out, 0x2aa0, {0x85, 0xd2, 0x0f, 0x44, 0xc1, 0xc3});
    emit(out, 0x2ab0, {0x85, 0xd2, 0x0f, 0x44, 0x01, 0xc3});
    out << "const GuestEntry bitCases[]={";
    for (unsigned i = 0x2a00; i <= 0x2ab0; i += 16) {
        out << "{" << i << ",fn_" << i << "},";
    }
    out << "};\n";
}
void simdFixtures(std::ostream& out) {
    // CRC32C over CL, CX, ECX and RCX with the running checksum in EAX.
    emit(out, 0x2800, {0xf2, 0x0f, 0x38, 0xf0, 0xc1, 0xc3});
    emit(out, 0x2810, {0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1, 0xc3});
    emit(out, 0x2820, {0xf2, 0x0f, 0x38, 0xf1, 0xc1, 0xc3});
    emit(out, 0x2830, {0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1, 0xc3});
    // Rounded high product, saturating horizontal add/sub and masked dot products.
    emit(out, 0x2840, {0xc4, 0xe2, 0x75, 0x0b, 0xc2, 0xc3});
    emit(out, 0x2850, {0xc4, 0xe2, 0x75, 0x03, 0xc2, 0xc3});
    emit(out, 0x2860, {0xc4, 0xe2, 0x75, 0x07, 0xc2, 0xc3});
    emit(out, 0x2870, {0xc4, 0xe3, 0x75, 0x40, 0xc2, 0xf5, 0xc3});
    emit(out, 0x2880, {0x66, 0x0f, 0x3a, 0x41, 0xc1, 0x33, 0xc3});
    // EXTRQ with immediate and register controls, rounded scalar conversions and CMPSS.
    emit(out, 0x2890, {0x66, 0x0f, 0x78, 0xc0, 7, 5, 0xc3});
    emit(out, 0x28a0, {0x66, 0x0f, 0x79, 0xc1, 0xc3});
    emit(out, 0x28b0, {0xc5, 0xfa, 0x2d, 0xc1, 0xc3});
    emit(out, 0x28c0, {0xc4, 0xe1, 0xfb, 0x2d, 0xc1, 0xc3});
    emit(out, 0x28d0, {0xf3, 0x0f, 0xc2, 0xc1, 0x0e, 0xc3});
    // Streaming copies, unaligned load, vector register reset and x87 control state.
    emit(out, 0x28e0, {0xc4, 0xe2, 0x7d, 0x2a, 0x01, 0xc5, 0xfd, 0x2b, 0x02, 0xc3});
    emit(out, 0x28f0, {0x66, 0x0f, 0x38, 0x2a, 0x01, 0x66, 0x0f, 0x2b, 0x02, 0xc3});
    emit(out, 0x2900, {0x48, 0x0f, 0xc3, 0x11, 0xc3});
    emit(out, 0x2910, {0xc5, 0xff, 0xf0, 0x01, 0xc3});
    emit(out, 0x2920, {0xc5, 0xfc, 0x77, 0xc3});
    emit(out, 0x2930, {0xdb, 0xe3, 0xd9, 0x29, 0xd9, 0x39, 0xc3});
    // Decode-style packed pixels: interleave bytes, add words, sign shift and narrow.
    // Distinct upper and lower input halves catch accidental cross-lane packing.
    emit(out, 0x2940,
         {0xc5, 0xf5, 0x60, 0xc2, 0xc5, 0xfd, 0xfd, 0xc3, 0xc5, 0xfd, 0xe1, 0xc4, 0xc3});
    emit(out, 0x2950,
         {0xc5, 0xf5, 0x69, 0xc2, 0xc5, 0xfd, 0xf9, 0xc3, 0xc5, 0xfd, 0x67, 0xc4, 0xc3});
    // Signed high product clamped between two vectors, with upper YMM cleared.
    emit(out, 0x2960,
         {0xc5, 0xf1, 0xe5, 0xc2, 0xc5, 0xf9, 0xee, 0xc3, 0xc5, 0xf9, 0xea, 0xc4, 0xc3});
    // AVX-512VL qword extrema, unmasked register and memory sources.
    emit(out, 0x2970, {0x62, 0xf2, 0xf5, 0x28, 0x39, 0xc2, 0xc3});
    emit(out, 0x2980, {0x62, 0xf2, 0xf5, 0x08, 0x3f, 0xc2, 0xc3});
    emit(out, 0x2990, {0x62, 0xf2, 0xf5, 0x28, 0x3b, 0x01, 0xc3});
    emit(out, 0x29a0, {0x62, 0xf2, 0xf5, 0x08, 0x3d, 0x01, 0xc3});
    // CVTTSD2SI, CVTSD2SI, CVTTSS2SI, CVTSS2SI with no XMM operands.
    emit(out, 0x29b0, {0xf2, 0x48, 0x0f, 0x2c, 1, 0xc3});
    emit(out, 0x29c0, {0xf2, 0x48, 0x0f, 0x2d, 1, 0xc3});
    emit(out, 0x29d0, {0xf3, 0x0f, 0x2c, 1, 0xc3});
    emit(out, 0x29e0, {0xf3, 0x0f, 0x2d, 1, 0xc3});
    out << "const GuestEntry simd[]={";
    for (unsigned i = 0x2800; i <= 0x29e0; i += 16) {
        out << "{" << i << ",fn_" << i << "},";
    }
    out << "};\n";
}
void recoveryFixtures(std::ostream& out) {
    // Jump over a constant that decodes as FLD1. Fallthrough still returns 7.
    emit(out, 0x2b00, {0x85, 0xc9, 0x74, 8, 0xb8, 7, 0, 0, 0, 0xc3, 0xd9, 0xe8, 0x31, 0xc0, 0xc3});
    // Resynchronize at the jump target, even when the data begins with an invalid opcode.
    emit(out, 0x2b10, {0xeb, 2, 0x06, 0x06, 0x89, 0xc8, 0xc3});
    emit(out, 0x2b20, {0x89, 0xc8, 0xc3, 0x0f});
    out << "const GuestEntry recovered[]={{11008,fn_11008},{11024,fn_11024},{11040,fn_11040}};\n";
    auto reject = [](std::initializer_list<uint8_t> bytes) {
        if (martini::cpu::lift({bytes.begin(), bytes.size()}, 0x2b40).failure.empty()) {
            throw std::runtime_error("unsafe unreachable-code pruning");
        }
    };
    reject({0x74, 1, 0xc3, 0xd9, 0xe8, 0xc3}); // Branch into FLD1.
    reject({0x74, 1, 0x31, 0xc0, 0xc3, 0x0f}); // Overlapping instructions.
    reject({0xff, 0xe1, 0xc3, 0x0f});          // Unknown computed jump.
    reject({0x90, 0x0f});                      // Reachable truncated instruction.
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
    verifyDiscoverySources();
    verifyDiscoveryAddressSize();
    verifyDiscoveryEdges();
    verifyDiscoveryPadding();
    verifyContinuations();
    recoveryFixtures(out);
    verifySwitches();
    verifyAdjacentSwitches();
    verifyImageChecks();
    verifySplitSwitch();
    verifyImageLoads();
    verifyDescriptorCopy();
    verifyRegisterFlow();
    verifyLiftAudit();
    verifyLinkedUnit(out);
    orderingFixtures(out);
    integerFixtures(out);
    simdFixtures(out);
    bitFixtures(out);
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
