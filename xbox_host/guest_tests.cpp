#include "cpu_translation/lift_to_c.hpp"
#include "metal_graphics/descriptor_views.hpp"
#include "metal_graphics/pipeline_shaders.hpp"
#include "metal_graphics/render_targets.hpp"
#include "metal_graphics/resource_footprints.hpp"
#include "metal_graphics/root_signature.hpp"
#include "metal_graphics/texture_computer.hpp"
#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/mouse_look.hpp"

#include <algorithm>
#include <barrier>
#include <bit>
#include <format>
#include <fstream>
#include <iostream>
#include <opus/opus.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <zlib.h>

namespace {
using namespace martini;
extern "C" const GuestEntry fixtures[13], imports[13], lanes[16], branches[1], endian[9];
void check(bool valid, const char* why) {
    if (!valid) {
        throw std::runtime_error(why);
    }
}
extern "C" uint64_t combine(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e) {
    return a + 10 * b + 100 * c + 1000 * d + 10000 * e;
}
extern "C" double numeric(double a, uint8_t b, float c, uint16_t d, double e) {
    return a + b + c + d + e;
}
struct SystemCalls {
    xbox::Host& host;
    uint64_t operator()(unsigned index, uint64_t a = 0, uint64_t b = 0) const {
        return host.invoke(imports[index].rva, std::array{a, b}).value().r[0];
    }
};
void testTLS(SystemCalls call) {
    auto slot = call(9);
    check(slot == 0 && call(12, slot, 97) == 1, "allocate and set TLS");
    call(1, 17);
    std::barrier sync(2);
    bool isolated = false, cleared = false;
    std::jthread worker([&]() {
        isolated =
            call(0) == 0 && call(11, slot) == 0 && call(12, slot, 34) == 1 && call(11, slot) == 34;
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        cleared = call(11, slot) == 0;
    });
    sync.arrive_and_wait();
    bool mainOK = call(0) == 17 && call(11, slot) == 97 && call(0) == 0 && call(10, slot) == 1;
    sync.arrive_and_wait();
    worker.join();
    check(mainOK && isolated && cleared, "TLS isolation and clearing on free");
    check(!call(10, slot) && call(0) == 87, "double TLS free");
    for (unsigned i = 0; i < 64; ++i) {
        check(call(9) == i, "TLS slot order");
    }
    check(call(9) == UINT32_MAX && call(0) == 259, "TLS exhaustion");
}
void testCRuntime() {
    xbox::Image image;
    image.size = 0x3000;
    constexpr std::array names = {"_itoa",  "_set_errno", "_errno", "strtol", "strtoul",
                                  "malloc", "free",       "srand",  "rand",   "pow",
                                  "modff",  "_fdtest",    "memset"};
    for (unsigned i = 0; i < names.size(); i++) {
        image.imports.push_back({"ucrtbase.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(image);
    host.attach(imports);
    check(host.link(image) == names.size(), "CRT import link");
    auto run = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, unsigned fp = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c}, fp).value();
    };
    auto address = run(5, 64).r[0];
    check(address, "malloc");
    run(12, address, 42, 64);
    check(guest_load(address + 63, 8) == 42, "memset");
    auto result = run(0, INT32_MIN, address, 10);
    check(result.r[0] == address &&
              std::string_view(reinterpret_cast<char*>(address)) == "-2147483648",
          "itoa minimum");
    check(run(3, address, 0, 10).r[0] == 0x80000000, "Windows long is 32 bit");
    run(6, address);
    run(1, 0);
    auto huge = reinterpret_cast<uint64_t>("4294967296");
    check(run(4, huge, 0, 10).r[0] == UINT32_MAX && guest_load(run(2).r[0], 32) == 34,
          "Windows strtoul and errno");
    run(7, 1);
    check(run(8).r[0] == 41 && run(8).r[0] == 18467, "CRT rand");
    check(run(9, std::bit_cast<uint64_t>(2.), std::bit_cast<uint64_t>(4.), 0, 3).x[0].d[0] == 16.,
          "double CRT call");
    float integer = 0;
    auto fraction =
        run(10, std::bit_cast<uint32_t>(-2.5F), reinterpret_cast<uint64_t>(&integer), 0, 1);
    check(fraction.x[0].f[0] == -0.5F && integer == -2.F, "mixed float pointer call");
    check(run(11, reinterpret_cast<uint64_t>(&integer)).r[0] == 65535, "finite classification");
}
void testLibraries() {
    xbox::Image main, lib;
    main.size = lib.size = 0x3000;
    main.imports = {{"LIB.DLL", "increment", 0x2100}, {"lib.dll", "", 0x2108, 37}};
    lib.exports = {{"increment", 0x1d00, 37, {}}};
    lib.imports = {{"kernel32.dll", "GetCurrentProcessId", 0x2100}};
    lib.tls = {0x1000, 8, 24, 0x2000, 16};
    xbox::Host host(main);
    host.attach(imports);
    auto base = host.addLibrary("lib.dll", lib, imports);
    check(host.module("LiB") == base && guest_load(base + 0x2000, 32) == 1,
          "module and TLS registry");
    check(host.linkLibraries().count == 1 && host.link(main) == 2, "DLL dependency resolution");
    auto result = host.invoke(imports[0].rva).value();
    check(result.r[0] == uint64_t(getpid()) && host.invoke(imports[1].rva)->r[0] == result.r[0],
          "named and ordinal DLL cross-calls");
    check(guest_load(guest_load(result.gs + 0x58, 64) + 8, 64) != 0, "DLL TLS not allocated");
}
void testMissingImports(xbox::Host::Unimplemented policy) {
    xbox::Image main, library;
    main.size = library.size = 0x3000;
    main.imports = {{"optional.dll", "", 0x2100, 7}, {"kernel32", "GetCurrentProcessId", 0x2108}};
    library.imports = {{"Optional.DLL", "", 0x2100, 7}};
    xbox::Host host(main);
    host.attach(imports);
    const auto base = host.addLibrary("test.dll", library, imports);
    check(host.linkLibraries().count == 0 && host.link(main) == 1, "unresolved import counts");
    host.installMissingImports(main, policy, false);
    check(!host.diagnostic() && host.invoke(imports[1].rva)->r[0] == uint64_t(getpid()),
          "unused imports must not prevent startup");
    check(guest_load(host.address(0x2100), 64) == guest_load(base + 0x2100, 64),
          "one thunk per missing import");
    auto result = host.invoke(imports[0].rva);
    if (policy == xbox::Host::Unimplemented::trap) {
        check(!result && host.exitCode() == 0xc0000139, "stop on missing call");
    } else {
        check(result && !result->r[0] && !host.exitCode(), "reference launcher missing call");
        std::array<uint64_t, 1> methods{};
        host.requireMethods(methods, "unknown");
        check(!host.invokeAddress(methods[0]) && host.exitCode() == 0xc0000139,
              "an unknown interface method is not an import");
    }
}
thread_local unsigned notifications;
template <unsigned Digit> int notify(GuestDispatch*, GuestCpu* cpu) {
    notifications = notifications * 10 + Digit + unsigned(!cpu->r[2]) * 4;
    cpu->r[0] = Digit != 4;
    cpu->r[4] += 8;
    return 0;
}
void testNotifications() {
    xbox::Image main, lib;
    main.size = lib.size = 0x3000;
    lib.entry = 0x1000;
    main.imports = {{"kernel32", "LoadLibraryExW", 0x2100},
                    {"kernel32", "FreeLibrary", 0x2108},
                    {"kernel32", "DisableThreadLibraryCalls", 0x2110}};
    constexpr GuestEntry entries[] = {{0x1000, notify<1>}};
    xbox::Host host(main);
    host.attach(imports);
    auto origin = host.addLibrary("origin.dll", lib, entries);
    lib.tls.zeros = 16;
    auto other = host.addLibrary("other.dll", lib, entries);
    check(host.link(main) == 3, "module management");
    host.startLibraries();
    auto call = [&](unsigned i, uint64_t base) {
        return host.invoke(imports[i].rva, std::array{base}).value().r[0];
    };
    check(call(0, reinterpret_cast<uint64_t>(u"ORIGIN.DLL")) == origin && call(1, origin) &&
              call(1, origin) && !call(1, 0) && !call(1, origin + 1),
          "mapped modules stay loaded");
    check(call(2, origin) && !call(2, other), "thread notification opt-out");
    notifications = 0;
    check(host.threadLibraries(true) && host.threadLibraries(false) && notifications == 11,
          "static TLS notifications");
    host.stopLibraries();
}
void testModuleOrder() {
    xbox::Image main, first, dependency;
    main.size = first.size = dependency.size = 0x3000;
    first.imports = {{"Z.dll", "symbol", 0x2100}};
    first.exports = {{"through", 0x1500, 7, "Z.#3"}, {"loop", 0x1510, 8, "a.loop"}};
    dependency.exports = {{"symbol", 0x1000, 3, {}}};
    first.entry = 0x1100;
    dependency.entry = 0x1000;
    dependency.callbacks = {0x1200};
    constexpr GuestEntry entries[] = {
        {0x1000, notify<2>}, {0x1100, notify<3>}, {0x1200, notify<1>}, {0x1300, notify<4>}};
    xbox::Host host(main);
    auto base = host.addLibrary("a.dll", first, entries);
    auto z = host.addLibrary("z.dll", dependency, entries);
    check(host.linkLibraries().count == 1 && host.procedure(base, "through") == z + 0x1000 &&
              !host.procedure(base, "loop"),
          "forwarding and cycles");
    notifications = 0;
    host.startLibraries();
    host.startLibraries();
    check(notifications == 123, "dependency and TLS order");
    host.stopLibraries();
    check(notifications == 123765, "reverse detach");
    first.entry = 0x1300;
    xbox::Host failed(main);
    failed.addLibrary("a.dll", first, entries);
    failed.addLibrary("z.dll", dependency, entries);
    notifications = 0;
    bool rejected = false;
    try {
        failed.startLibraries();
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected && notifications == 12465, "DLL rollback");
}
void testModuleLookup() {
    xbox::Image main, lib;
    main.size = lib.size = 0x3000;
    main.imports = {{"kernel32", "GetModuleHandleW", 0x2100},
                    {"kernel32", "GetProcAddress", 0x2108},
                    {"lib", "GetCurrentProcessId", 0x2110},
                    {"kernel32", "GetModuleHandleExA", 0x2118}};
    lib.exports = {{"GetCurrentProcessId", 0x1280, 2, {}}};
    xbox::Host host(main);
    host.attach(imports);
    auto base = host.addLibrary("lib.dll", lib, {});
    check(host.link(main) == 4 && guest_load(host.address(0x2110), 64) == base + 0x1280,
          "prefer specific guest export");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c}).value().r[0];
    };
    check(call(0) == host.address(0) && call(0, reinterpret_cast<uint64_t>(u"Lib")) == base,
          "guest image handles");
    auto kernel = call(0, reinterpret_cast<uint64_t>(u"KERNEL32.dll"));
    check(kernel && guest_load(kernel, 16) == 0x5a4d &&
              call(1, kernel, reinterpret_cast<uint64_t>("GetModuleHandleW")) ==
                  guest_load(host.address(0x2100), 64),
          "system module lookup");
    uint64_t containing = 0;
    check(call(1, base, 2) == base + 0x1280 &&
              call(3, 6, base + 0x111, reinterpret_cast<uint64_t>(&containing)) == 1 &&
              containing == base,
          "address lookup");
}
template <typename T> uint64_t pointer(T* p) {
    return reinterpret_cast<uint64_t>(p);
}
struct GuestObject {
    xbox::Host& host;
    uint64_t object;
    uint64_t operator()(size_t slot, std::array<uint64_t, 7> params = {}) const {
        std::array<uint64_t, 8> args{object};
        std::copy(params.begin(), params.end(), args.begin() + 1);
        auto target = guest_load(guest_load(object, 64) + 8 * slot, 64);
        return host.invokeAddress(target, args).value().r[0];
    }
};
struct DriveRoot {
    std::filesystem::path dir;
    DriveRoot() {
        auto tmp = (std::filesystem::temp_directory_path() / "martini-drive.XXXXXXXX").string();
        check(mkdtemp(tmp.data()), "drive root");
        dir = tmp;
    }
    ~DriveRoot() {
        std::error_code error;
        std::filesystem::remove_all(dir, error);
    }
};
void testCrtFiles() {
    DriveRoot root, other;
    std::ofstream(other.dir / "readonly.bin") << "keep";
    std::filesystem::create_symlink(other.dir / "readonly.bin", root.dir / "escape.bin");
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"_wfopen",  "fclose", "fread", "fwrite", "fgetpos", "_fseeki64",
                                  "_wstat64", "_wopen", "_read", "_close", "_wremove"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"ucrtbase.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    host.mountDrive('T', root.dir, true);
    host.mountDrive('G', other.dir, false);
    check(host.link(main) == names.size(), "CRT file imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    auto name = pointer(u"T:\\data.bin");
    auto file = call(0, name, pointer(u"w+b"));
    uint64_t pos = 0, st[7]{};
    char text[9]{};
    check(file && call(3, pointer("sample"), 2, 3, file) == 3 && !call(4, file, pointer(&pos)) &&
              pos == 6,
          "stream cursor");
    check(!call(5, file, -4, 2) && call(2, pointer(text), 1, 4, file) == 4 &&
              !strcmp(text, "mple") && !call(1, file),
          "stream seek and close");
    check(!call(6, name, pointer(st)) && st[3] == 6 && uint32_t(st[0]) == 19 && st[5] > 0,
          "stat64 ABI");
    auto id = call(7, name, 0x8000);
    check(id >= 3 && call(8, id, pointer(text), 6) == 6 && !strcmp(text, "sample") && !call(9, id),
          "descriptor read");
    check(!call(10, name) && call(6, name, pointer(st)) == UINT32_MAX, "remove and stat");
    check(!call(0, pointer(u"G:\\readonly.bin"), pointer(u"wb")) &&
              !call(0, pointer(u"T:\\escape.bin"), pointer(u"wb")) &&
              std::filesystem::file_size(other.dir / "readonly.bin") == 4,
          "CRT write containment");
}
void testDirectoryScan() {
    DriveRoot root, other;
    std::ofstream(root.dir / "asset.BIN") << "sample";
    std::ofstream(root.dir / "asset2.bin") << "second";
    std::filesystem::create_directory(root.dir / "folder");
    std::ofstream(other.dir / "outside.bin") << "outside";
    std::filesystem::create_directory_symlink(other.dir, root.dir / "escape");
    std::filesystem::create_symlink(other.dir / "outside.bin", root.dir / "link.bin");
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"FindFirstFileW", "FindFirstFileExW", "FindNextFileW",
                                  "FindClose", "GetLastError"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    host.mountDrive('G', root.dir, false);
    check(host.link(main) == names.size(), "directory imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array<uint64_t, 6>{a, b, c, d}).value().r[0];
    };
    alignas(8) char16_t result[296]{};
    auto out = pointer(result);
    auto handle = call(0, pointer(u"G:\\*.bin"), out);
    check(handle != UINT64_MAX && guest_load(out, 32) == 1 && guest_load(out + 32, 32) == 6,
          "readonly directory data");
    std::u16string first(result + 22);
    check(call(2, handle, out) && first != result + 22 && !call(2, handle, out) && call(4) == 18,
          "directory iteration");
    check(call(3, handle) && !call(3, handle) && call(4) == 6, "directory search lifetime");
    check(call(0, pointer(u"G:\\escape\\*.bin"), out) == UINT64_MAX, "no link traversal");
    handle = call(1, pointer(u"G:\\*.*"), 1, out, 1);
    check(handle != UINT64_MAX && std::u16string_view(result + 22) == u"folder" &&
              !call(2, handle, out) && call(3, handle),
          "directory-only wildcard");
}
void testTextureStreaming(const GuestObject& lane, const GuestObject& state) {
    // Synthetic lane streams and expected blocks from the upstream decoder with
    // its shipped tables. No game textures or files are required.
    struct Sample {
        unsigned format, length;
        uint64_t data[20], block[2];
    };
    static constexpr Sample samples[]{
        {1,
         104,
         {0, 0x303030303030404, 0x2040202040200101, 0x400000000000000, 0x6050e04c80b5a1,
          0x500000000000000, 0, 0x101000000000000, 0x10101010101, 0, 0x101010104040404,
          0x867ec23700000000},
         {0xb891543f6347cb5f}},
        {3,
         87,
         {0, 0x404040404050404, 0x410101010010101, 0, 0xe8aca0907439d0c1, 0x70c88cf4240a7000, 2,
          0x505040400000000, 0x401010410, 0x750729d1f1950400},
         {0xf0c471aca9476382, 0x4953fbaa4c25a7ce}},
        {4,
         104,
         {0, 0x303030304040404, 0x4040404001010101, 0, 0x4804acc848f03501, 0, 0, 0,
          0x101010101010101, 0, 0x303030300000000, 0x40404040, 0xdc540ce8},
         {0x70b27950105057fd}},
        {5,
         86,
         {0, 0x404040405050404, 0x1010101001010101, 0, 0xc86820889321a070, 0x10509c549680e0a0, 0,
          0x404040400000000, 0x10101010, 0x60ec2050f0f08cfc},
         {0xfee92c512a5e6964, 0x9c913ce734b16316}},
        {6,
         119,
         {0, 0x404040505050404, 0x404040101010101, 0, 0x689840679c4ad070, 0x8b840497d8ad070, 0, 0,
          0x405050505040404, 0x401010101101010, 0, 0x4a67c0f522cbc74, 0x91603f6b3420a810},
         {0x4b29117368fc8cc8, 0x26f91f805824863}},
        {7,
         160,
         {0,
          0x405050505050404,
          0x4001010101010101,
          0x10000000000,
          0x8c7f00be43f51040,
          0x6603453eb17e020,
          0,
          0,
          0x405050505040404,
          0x401010101100440,
          0x100000000000000,
          0xaf0467a9d82846,
          0x2e4f1834cf030ea,
          0x500000000000000,
          0,
          0,
          0x101010101010101,
          0,
          0,
          0x10101},
         {0xe2db2cb51054bf80, 0x6551f0007f9af17a}}};
    for (const auto& sample : samples) {
        uint8_t input[256]{};
        uLongf length = sizeof(input);
        check(compress(input, &length, reinterpret_cast<const uint8_t*>(sample.data),
                       sample.length) == Z_OK,
              "BCPack compression");
        uint64_t output[3][2]{};
        uint64_t capacity = sample.format == 1 || sample.format == 4 ? 8 : 16;
        uint64_t req[] = {0x400000u | sample.format << 1,
                          pointer(output[0]),
                          0,
                          capacity,
                          pointer(sample.data),
                          0,
                          sample.length,
                          0,
                          0};
        lane(3, {pointer(req)});
        lane(4, {state.object, 0});
        req[1] = pointer(output[1]);
        req[6] = 4;
        lane(3, {pointer(req)});
        lane(4, {state.object, 1});
        req[0] |= 1;
        req[1] = pointer(output[2]);
        req[4] = pointer(input);
        req[6] = length | (uint64_t(sample.length) << 32);
        lane(3, {pointer(req)});
        lane(4, {state.object, 2});
        lane(6);
        for (int i = 0; i < 1000 && !state(3, {2}); ++i) {
            usleep(1000);
        }
        check(!state(4, {0}) && state(4, {1}) == 0x8007000d && !state(4, {2}),
              "truncated BCPack error must not poison later requests");
        check(!std::memcmp(output[0], sample.block, 16) &&
                  !std::memcmp(output[2], sample.block, 16),
              "raw and zlib-wrapped BCPack texture");
    }
}
void testStoragePages(const GuestObject& make, const GuestObject& state) {
    auto call = [&](unsigned i, std::array<uint64_t, 5> args) {
        return make.host.invoke(imports[i].rva, args).value().r[0];
    };
    uint64_t count = 2, ids[2]{}, pendingIds[2]{}, queue = 0;
    check(call(1, {0, pointer(&count), pointer(ids)}), "allocate streaming pages");
    auto base = call(4, {0, 131072, 0x20402000, 3, 4});
    check(base && call(3, {base, 2, pointer(ids)}) == base, "map streaming pages");
    std::array<uint64_t, 4> desc{1, 4};
    check(!make(10, {pointer(&desc), 0, pointer(&queue)}), "small streaming queue");
    GuestObject lane{make.host, queue};
    uint64_t input = 0xfedcba9876543210;
    uint64_t request[]{0x600000, pointer(pendingIds), 65532, 8, pointer(&input), 0, 8, 0, 0};
    lane(3, {pointer(request)});
    // Half-full auto-submit precedes the guest writing the page list. The
    // marker must remain pending until the explicit submit below.
    lane(4, {state.object, 0});
    check(!state(3, {0}), "hold page read across automatic submission");
    std::memcpy(pendingIds, ids, sizeof(ids));
    lane(6);
    for (int i = 0; i < 1000 && !state(3, {0}); ++i) {
        usleep(1000);
    }
    check(!state(4, {0}) && guest_load(base + 65532, 64) == input,
          "read across two physical pages");
    lane(8);
    lane(2);
    check(call(2, {2, pointer(ids)}) && call(5, {base, 0, 0x8000}), "release streaming pages");
}
void verifyBlockMap(const DriveRoot& cache) {
    bool complete = false;
    for (auto& item : std::filesystem::directory_iterator(cache.dir)) {
        if (item.path().extension() == ".map") {
            std::ifstream map(item.path(), std::ios::binary);
            std::string bytes(5, 0);
            map.read(bytes.data(), 5);
            complete = bytes == std::string(5, 1);
        }
    }
    check(complete, "persistent cache validity bytes");
}
void testReadCache(DriveRoot& root, const GuestObject& make, const GuestObject& lane,
                   const GuestObject& status) {
    DriveRoot cache;
    std::vector<uint8_t> data(300000);
    for (size_t n = 0; n < data.size(); ++n) {
        data[n] = uint8_t(n * 7 % 251);
    }
    {
        std::ofstream src(root.dir / "blocks.bin", std::ios::binary);
        src.write(reinterpret_cast<char*>(data.data()), data.size());
    }
    std::string option = cache.dir.string() + ":" + root.dir.string();
    auto* prior = getenv("MARTINI_READ_CACHE");
    std::string saved = prior ? prior : "";
    for (int pass = 0; pass < 2; ++pass) {
        uint64_t file = 0;
        setenv("MARTINI_READ_CACHE", option.c_str(), 1);
        auto opened = make(4, {pointer(u"G:\\blocks.bin"), 0, pointer(&file)});
        if (!saved.empty()) {
            setenv("MARTINI_READ_CACHE", saved.c_str(), 1);
        } else {
            unsetenv("MARTINI_READ_CACHE");
        }
        check(!opened && file, "cache source");
        constexpr std::pair<size_t, size_t> cases[] = {
            {0, 10}, {70000, 200000}, {299990, 10}, {65536, 65536}};
        for (auto [at, n] : cases) {
            std::vector<uint8_t> out(n);
            uint64_t request[] = {0, pointer(out.data()), 0, n, file, at, n, 0, 0};
            lane(3, {pointer(request)});
            lane(4, {status.object, 0});
            lane(6);
            for (int i = 0; i < 1000 && !status(3, {0}); ++i) {
                usleep(1000);
            }
            check(status(3, {0}) && !status(4, {0}) &&
                      std::equal(out.begin(), out.end(), data.begin() + at),
                  "cold and warm block reads");
        }
        GuestObject{make.host, file}(2);
    }
    verifyBlockMap(cache);
}
void testStorage() {
    DriveRoot root;
    uint8_t input[] = {7, 31, 16, 5, 1, 6, 24, 8};
    uint8_t packed[256]{};
    uLongf size = sizeof(packed);
    check(compress(packed, &size, input, sizeof(input)) == Z_OK, "test compression");
    {
        std::ofstream file(root.dir / "Packed.bin", std::ios::binary);
        file.put(0);
        file.write(reinterpret_cast<char*>(packed), size);
    }
    std::filesystem::create_symlink(root.dir / "Packed.bin", root.dir / "link");
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"XCRDAPI.dll", "DStorageGetFactory", 0x2100},
                    {"xmem.dll", "XMemAllocatePhysicalPages", 0x2108},
                    {"xmem.dll", "XMemFreePhysicalPages", 0x2110},
                    {"xmem.dll", "XMemMapPhysicalPages", 0x2118},
                    {"xmem.dll", "XMemVirtualAlloc", 0x2120},
                    {"kernel32.dll", "VirtualFree", 0x2128}};
    xbox::Host host(main);
    host.mountDrive('G', root.dir, false);
    host.attach(imports);
    check(host.link(main) == main.imports.size(), "storage imports");
    auto ptr = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    uint64_t factory = 0, array = 0, file = 0, queue = 0;
    check(host.invoke(imports[0].rva, std::array<uint64_t, 2>{0, ptr(&factory)})->r[0] == 0 &&
              factory,
          "storage factory");
    GuestObject make{host, factory};
    std::array<uint64_t, 4> desc{0, 16};
    check(make(4, {ptr(u"G:\\link"), 0, ptr(&file)}) != 0 && !file, "reject link");
    check(!make(4, {ptr(u"G:\\packed.BIN"), 0, ptr(&file)}) && file,
          "case insensitive storage file");
    check(!make(5, {3, 0, 0, ptr(&array)}) && !make(10, {ptr(&desc), 0, ptr(&queue)}),
          "storage objects");
    GuestObject state{host, array}, lane{host, queue};
    uint8_t output[12]{};
    uint64_t req[] = {1, ptr(output), 0, sizeof(input), file, 1, size, 0, 0};
    lane(3, {ptr(req)});
    lane(4, {array, 0});
    GuestObject{host, file}(2);
    req[0] = 0x400001;
    req[4] = ptr(input);
    req[6] = sizeof(input);
    uint8_t bad[8]{};
    req[1] = ptr(bad);
    lane(3, {ptr(req)});
    lane(4, {array, 1});
    req[0] = 0x400000;
    req[1] = ptr(output + 8);
    req[6] = 4;
    lane(3, {ptr(req)});
    lane(4, {array, 2});
    check(!state(3, {0}) && state(4, {0}) == 0x8000000a, "status pending before submit");
    lane(6);
    for (int i = 0; i < 1000 && !state(3, {2}); ++i) {
        usleep(1000);
    }
    check(state(3, {2}) && !state(4, {0}) && state(4, {1}) == 0x8007000d && !state(4, {2}),
          "ordered status and scoped error");
    check(!std::memcmp(output, input, 8) && !std::memcmp(output + 8, input, 4),
          "file zlib and plain memory bytes");
    testTextureStreaming(lane, state);
    testStoragePages(make, state);
    testReadCache(root, make, lane, state);
    lane(8);
    lane(2);
    state(2);
}
void testFormatting() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"__stdio_common_vsprintf",
                                  "__stdio_common_vswprintf",
                                  "__stdio_common_vsnprintf_s",
                                  "__stdio_common_vsscanf",
                                  "__stdio_common_vswscanf",
                                  "qsort",
                                  "bsearch",
                                  "CompareByte"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"ucrtbase.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    host.bind(
        "CompareByte", "ii>w",
        +[](const uint8_t* a, const uint8_t* b) { return int(*a) - int(*b); });
    check(host.link(main) == names.size(), "scanf and comparator imports");
    auto ptr = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    auto call = [&](unsigned index, std::array<uint64_t, 7> args) {
        return host.invoke(imports[index].rva, args).value().r[0];
    };
    uint64_t args[] = {0x100000001ull, UINT64_MAX, 0x100000002ull, ptr(u"ok")};
    char out[64]{};
    char16_t wide[20]{};
    check(call(0, {0, ptr(out), 64, ptr("%ld %lld %I64u %ls"), 0, ptr(args)}) == 18 &&
              std::string(out) == "1 -1 4294967298 ok",
          "Windows integer widths");
    check(call(1, {0, ptr(wide), 20, ptr(u"%s"), 0, ptr(args + 3)}) == 2 &&
              std::u16string(wide) == u"ok",
          "wide arguments");
    check(call(2, {0, ptr(out), 4, UINT64_MAX, ptr("abcdef"), 0, 0}) == UINT32_MAX &&
              std::string(out) == "abc",
          "secure truncation");
    uint64_t x = UINT64_MAX, y = 0;
    uint64_t scan[] = {ptr(&x), ptr(&y), ptr(out), sizeof(out)};
    check(call(3, {1, ptr("25 ff discard:ABC9"), SIZE_MAX, ptr("%ld %I64x %*[^:]:%[A-Z]"), 0,
                   ptr(scan)}) == 3 &&
              x == 0xffffffff00000019 && y == 255 && std::string(out) == "ABC",
          "scan format and suppression");
    scan[0] = ptr(wide);
    check(call(4, {2, ptr(u"wide!"), 4, ptr(u"%s"), 0, ptr(scan)}) == 1 &&
              std::u16string(wide) == u"wide",
          "bounded wide scan");
    uint8_t data[] = {4, 2, 1, 1, 3}, key = 3;
    auto callback = host.address(imports[7].rva);
    call(5, {ptr(data), 5, 1, callback});
    check(std::ranges::is_sorted(data) &&
              call(6, {ptr(&key), ptr(data), 5, 1, callback}) == ptr(data + 3),
          "qsort and bsearch callback");
}
void fillTexture(std::span<uint8_t> in, unsigned depth, unsigned slice, unsigned pitch) {
    for (unsigned z = 0; z < depth; ++z) {
        for (unsigned y = 0; y < 69; ++y) {
            for (unsigned i = 0; i < 131 * 4; ++i) {
                in[z * slice + y * pitch + i] = (z * 73 + 11 * y + i * 19) % 251;
            }
        }
    }
}
void testTexture(bool volume) {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"xg_xs.dll", "XGCreateTextureComputer", 0x2100},
                    {"xg_xs.dll", "XGSuggestSwizzleMode", 0x2108}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 2, "XG imports");
    xbox::ResourceDesc desc{volume ? 4u : 3u, 0, 131, 69, 3, 5, 28, 1, 0, 0, 0};
    uint32_t mode = 0;
    check(host.invoke(imports[1].rva, std::array<uint64_t, 3>{pointer(&desc), 0, pointer(&mode)})
                      ->r[0] == 0 &&
              mode == 261,
          "swizzle selection");
    if (!volume) {
        desc.layout = 0x11b;
    }
    uint64_t object = 0;
    SystemCalls call{host};
    check(!call(0, pointer(&desc), pointer(&object)) && object, "texture computer");
    GuestObject c{host, object};
    xbox::TextureLayout layout{};
    check(c(0) == 2 && c(1) == 1 && !c(2, {pointer(&layout)}) && layout.levels == 5 &&
              layout.count == 1,
          "texture dimensions");
    constexpr unsigned pitch = 544, slice = pitch * 70;
    unsigned depth = volume ? 3 : 1;
    std::vector<uint8_t> in(slice * depth, 0xa9), out(in), tiled(layout.size, 0x55);
    fillTexture(in, depth, slice, pitch);
    uint32_t sub = volume ? 0 : 10;
    check(!c(8, {pointer(tiled.data()), 0, sub, pointer(in.data()), pitch, slice}), "XG tile");
    check(!c(9, {pointer(out.data()), 0, sub, 0, pointer(tiled.data()), pitch, slice}) && in == out,
          "XG detile with row padding");
    uint32_t bit = 1;
    auto at = c(6, {0, 0, 130, 68, 2, 0, pointer(&bit)});
    check(!bit && at + 4 <= tiled.size() && tiled[at] == in[(depth - 1) * slice + 68 * pitch + 520],
          "texture coordinate");
    check(c(8, {pointer(tiled.data()), 0, sub, pointer(in.data()), 1, slice}) == 0x80070057 &&
              !c(1),
          "XG short row");
}
using GuestIid = std::array<uint64_t, 2>;
constexpr GuestIid resourceId{0x4059a72e696442be, 0xad0f04985c5b79bc};
constexpr GuestIid allocatorId{0x4b09af596102dee4, 0x249bf0734db499b9};
constexpr GuestIid listId{0x47cee7e47116d91c, 0xe537f46881ecc6b8};
void testSpatialStream(GuestObject stream, uint64_t event) {
    auto& host = stream.host;
    uint32_t available = 0, frames = 0, bytes = 0;
    uint64_t channel = 0;
    float* samples = nullptr;
    check(stream(9) == 0x88890101, "end without begin");
    check(!stream(8, {pointer(&available), pointer(&frames)}) && available == 1 && frames == 480,
          "spatial period");
    check(!stream(10, {1, pointer(&channel)}) && channel, "dynamic object");
    GuestObject object{host, channel};
    check(stream(10, {1, pointer(&channel)}) == 0x88890103, "dynamic limits");
    check(!object(3, {pointer(&samples), pointer(&bytes)}) && bytes == 480 * 4, "mono buffer");
    check(!object(4, {100}) && !stream(9) &&
              object(3, {pointer(&samples), pointer(&bytes)}) == 0x88890101,
          "partial end");
    check(!object(5, {pointer(&bytes)}) && !bytes && !object(2), "inactive then released");
    check(!stream(5), "start audio");
    auto ready = [&] {
        return host.invoke(imports[2].rva, std::array<uint64_t, 2>{event, 1000}).value().r[0] == 0;
    };
    check(ready() && ready(), "start and hardware render events");
    check(!stream(6) && !stream(7) && !stream(2), "stop reset release");
}
void testDsp() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"XDspConnectWithMaximumStreamLimit", "XDspActivate",
                                  "XDspSubmitCommand", "XDspDeactivate", "XDspDisconnect"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"chad.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "DSP imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0,
                    uint64_t e = 0, uint64_t f = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d, e, f}).value().r[0];
    };
    uint64_t dev = 0, stream = 0, status = 0;
    uint32_t desc[] = {1, 0, 512, 2, 0, 0, 0}, ticket = 0;
    std::array<float, 16384> samples{};
    struct {
        float gains[2];
        float* in;
        float* out;
        uint64_t pad;
    } cmd{{1, 0.5f}, samples.data(), samples.data(), 0};
    check(!call(0, pointer(samples.data()), 65536, 1, 1, 2, pointer(&dev)), "DSP connect");
    auto start = [&] { return call(1, dev, pointer(desc), pointer(&status), pointer(&stream)); };
    unsetenv("MARTINI_GUESS_DSP");
    check(!start() && start() == 0x8007000e, "DSP limit");
    samples.fill(1);
    check(!call(2, stream, pointer(&cmd), pointer(&ticket)) && ticket == 1 &&
              guest_load(status + 4, 32) == 1 && samples[1023] == 0 && samples[1024] == 1,
          "default DSP");
    setenv("MARTINI_GUESS_DSP", "0", 1);
    samples.fill(1);
    check(!call(2, stream, pointer(&cmd), pointer(&ticket)) && samples[0] == 0, "disabled DSP");
    setenv("MARTINI_GUESS_DSP", "1", 1);
    samples.fill(1);
    check(!call(2, stream, pointer(&cmd), pointer(&ticket)) && samples[0] != 0, "live DSP opt-in");
    check(!call(3, stream), "DSP stop");
    check(!start(), "DSP convolution");
    unsetenv("MARTINI_GUESS_DSP");
    samples.fill(0);
    samples[0] = samples[1] = 1;
    uint32_t seed = 0x9e3779b9;
    for (unsigned k = 0; k < 10; ++k) {
        check(!call(2, stream, pointer(&cmd), pointer(&ticket)) && ticket == k + 1, "DSP ticket");
        for (unsigned j = 0; j < 512; ++j) {
            auto i = k * 512 + j;
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            auto value =
                i >= 4800 ? 0.f
                          : (float(seed) / float(UINT32_MAX) * 2 - 1) * std::exp(-float(i) / 960.f);
            check(std::abs(samples[2 * j] - value) < 2e-6 &&
                      std::abs(samples[2 * j + 1] - value * 0.5f) < 2e-6,
                  "DSP impulse");
        }
        samples.fill(0);
    }
    check(!call(3, stream) && !call(4, dev), "DSP disconnect");
}
void testOpus() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"XApuConnect",       "XApuEnqueueCommand", "XApuGetResultCount",
                                  "XApuDequeueResult", "XApuDisconnect",     "WaitForSingleObject"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({i == 5 ? "kernel32.dll" : "xapu.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "Opus imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c}).value().r[0];
    };
    uint32_t cfg[] = {1, 1, 1, 4096, 0, 12}, cmd[16] = {1, 0, 21, 1, 23, 0, 2}, result[20]{},
             count = 0;
    uint64_t answers[2]{}, connection = 0;
    check(!call(0, pointer(cfg), pointer(answers), pointer(&connection)) && answers[0] &&
              answers[1],
          "connect Opus");
    check(!call(1, connection, pointer(cmd), pointer(&count)) && count == 1 &&
              call(1, connection, pointer(cmd)) == 0x8ac81000,
          "Opus queue depth");
    check(call(2, connection, pointer(&count)) == 1 && !count && !call(5, answers[1]) &&
              call(5, answers[1]) == 258,
          "Opus event");
    check(!call(3, connection, pointer(result)) && !result[11] && result[4] == 23, "activate Opus");
    int status = 0;
    auto enc = opus_encoder_create(48000, 2, OPUS_APPLICATION_AUDIO, &status);
    check(enc, "Opus encoder");
    float samples[1920]{}, decoded[1920]{}, output[513]{};
    samples[300] = 0.5f;
    samples[489] = -0.5f;
    uint8_t packet[4096]{};
    int n = opus_encode_float(enc, samples, 960, packet, sizeof packet);
    opus_encoder_destroy(enc);
    check(n > 0, "encode test impulses");
    auto dec = opus_decoder_create(48000, 2, &status);
    check(dec && opus_decode_float(dec, packet, n, decoded, 960, 0) == 960, "direct Opus decode");
    opus_decoder_destroy(dec);
    cmd[0] = 3;
    cmd[8] = 288;
    cmd[9] = 360;
    cmd[10] = n;
    guest_store(pointer(cmd + 11), 64, pointer(packet));
    cmd[13] = 2048;
    guest_store(pointer(cmd + 14), 64, pointer(output));
    output[512] = 1000;
    check(!call(1, connection, pointer(cmd)) && !call(3, connection, pointer(result)) &&
              !result[11] && result[12] == 256 && result[13] == 2048,
          "Opus clipping");
    for (int i = 0; i < 256; ++i) {
        check(output[i] == decoded[576 + 2 * i] && output[256 + i] == decoded[577 + 2 * i],
              "Opus sample order");
    }
    check(output[512] == 1000 && call(3, connection, pointer(result)) == 0x8ac81001 &&
              !call(4, connection) && call(4, connection) == 0x80070057,
          "Opus disconnect");
}
void testRpcGuids() {
    xbox::Image main;
    main.size = 0x3000;
    for (auto name : {"UuidCreate", "UuidCreateSequential", "UuidFromStringA", "UuidFromStringW",
                      "UuidToStringA", "UuidToStringW", "RpcStringFreeA", "RpcStringFreeW"}) {
        main.imports.push_back({"rpcrt4.dll", name, 0x2100u + uint32_t(main.imports.size()) * 8});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 8, "RPC imports");
    auto call = [&](unsigned i, uint64_t a, uint64_t b = 0) {
        return host.invoke(imports[i].rva, std::array<uint64_t, 2>{a, b}).value().r[0];
    };
    std::array<uint8_t, 16> x{}, y{};
    for (int n = 0; n < 64; ++n) {
        check(!call(n % 2, pointer(&x)) && (x[7] >> 4) == 4 && (x[8] >> 6) == 2, "version 4 GUID");
    }
    const char* text = "1234abcd-00ef-4a5b-8012-3456789abcde";
    auto wide = u"1234abcd-00ef-4a5b-8012-3456789abcde";
    check(!call(2, pointer(text), pointer(&x)) &&
              !call(3, pointer(u"{1234ABCD-00EF-4A5B-8012-3456789ABCDE}"), pointer(&y)) && x == y &&
              x[0] == 0xcd && x[7] == 0x4a,
          "GUID byte order");
    for (auto invalid :
         {"1234", "1234abcd-00ef-4a5b-8012-3456789abcde-", "{1234abcd-00ef-4a5b-8012-3456789abcde",
          "{1234abcd-00ef-4a5b-8012-3456789abcde}extra"}) {
        check(call(2, pointer(invalid), pointer(&y)) == 1705 && x == y, "reject GUID string");
    }
    char* a = nullptr;
    char16_t* w = nullptr;
    check(!call(4, pointer(&x), pointer(&a)) && std::string_view(a) == text &&
              !call(5, pointer(&x), pointer(&w)) && std::u16string_view(w) == wide,
          "GUID output");
    check(!call(7, pointer(&a)) && !a && !call(6, pointer(&w)) && !w && !call(6, 0),
          "free either string width");
}
void testTimeFormats() {
    xbox::Image main;
    main.size = 0x3000;
    for (auto name : {"_Getdays", "_W_Getmonths", "_Gettnames", "_Strftime", "_Wcsftime",
                      "strftime", "_ftime64_s", "_gmtime64_s", "free", "_errno"}) {
        main.imports.push_back({"ucrtbase.dll", name, 0x2100u + uint32_t(main.imports.size()) * 8});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 10, "time imports");
    auto call = [&](unsigned i, std::array<uint64_t, 7> args = {}) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    auto days = call(0), months = call(1), loc = call(2);
    check(std::string_view(reinterpret_cast<char*>(days)).starts_with(":Sun:Sunday:Mon:Monday") &&
              std::u16string_view(reinterpret_cast<char16_t*>(months)).ends_with(u":Dec:December"),
          "locale table strings");
    int32_t date[9]{};
    int64_t seconds = 0;
    char text[100] = {};
    char16_t wide[100] = {};
    check(!call(7, {pointer(date), pointer(&seconds)}), "UTC epoch");
    auto n = call(3, {pointer(text), 100, pointer("%#x %X"), pointer(date), loc});
    check(std::string_view(text, n) == "Thursday, January 01, 1970 00:00:00", "guest long date");
    n = call(4, {pointer(wide), 100, pointer(u"%F %r %a %#d"), pointer(date), loc});
    check(std::u16string_view(wide, n) == u"1970-01-01 12:00:00 AM Thu 1", "guest wide date");
    check(!call(5, {pointer(text), 4, pointer("%Y"), pointer(date)}) && !*text &&
              guest_load(call(9), 32) == 34,
          "short date buffer");
    date[4] = 12;
    check(!call(5, {pointer(text), 100, pointer("%B"), pointer(date)}) &&
              guest_load(call(9), 32) == 22,
          "invalid month");
    uint8_t stamp[16] = {};
    stamp[14] = 42;
    check(!call(6, {pointer(stamp)}) && stamp[14] == 42 &&
              guest_load(pointer(stamp + 8), 16) < 1000,
          "ftime layout");
    for (auto allocation : {days, months, loc}) {
        call(8, {allocation});
    }
}
void testOfflineHttp() {
    xbox::Image main;
    main.size = 0x3000;
    for (auto name : {"WinHttpOpen", "WinHttpConnect", "WinHttpOpenRequest", "WinHttpSendRequest",
                      "WinHttpQueryOption", "WinHttpCloseHandle", "WinHttpCrackUrl",
                      "WinHttpSetStatusCallback", "Closing"}) {
        main.imports.push_back({"winhttp.dll", name, 0x2100u + uint32_t(main.imports.size()) * 8});
    }
    xbox::Host host(main);
    host.attach(imports);
    host.bind(
        "Closing", "iiwiw>v",
        +[](uint64_t handle, uint64_t* context, uint32_t status, uint64_t* closing, uint32_t size) {
            if (status == 0x800 && size == 8 && *closing == handle) {
                *context = handle;
            }
        });
    check(host.link(main) == 9, "offline HTTP imports");
    auto call = [&](unsigned i, std::array<uint64_t, 7> args) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    uint64_t closed = 0, context = 0;
    uint32_t bytes = 4;
    auto session = call(0, {});
    auto server = call(1, {session, pointer(u"example.invalid"), 443});
    check(server && !call(7, {server, host.address(imports[8].rva), 0x800}), "HTTP connection");
    auto request = call(2, {server});
    check(request && !call(3, {request, 0, 0, 0, 0, 0, pointer(&closed)}), "no HTTP transport");
    check(!call(4, {request, 45, pointer(&context), pointer(&bytes)}) && bytes == 8 && !context,
          "HTTP short option");
    check(call(4, {request, 45, pointer(&context), pointer(&bytes)}) && context == pointer(&closed),
          "HTTP context");
    check(call(5, {request}) && closed == request && !call(5, {request}),
          "inherited close callback");
    call(7, {server, 0, 0});
    call(5, {server});
    call(5, {session});
    uint32_t fields[26] = {104};
    fields[8] = fields[20] = fields[24] = 1;
    constexpr auto address = u"HTTPS://[::1]:8443/path?q";
    check(call(6, {pointer(address), 0, 0, pointer(fields)}) && fields[5] == 2 &&
              fields[9] == 8443 && fields[8] == 3 && fields[20] == 5 && fields[24] == 2,
          "HTTP URL components");
}
void testLoopback() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array<uint16_t, 13> ordinals{115, 23, 2, 6, 20, 17, 18, 10, 111, 3, 7, 21, 116};
    for (unsigned i = 0; i < ordinals.size(); ++i) {
        main.imports.push_back({"WS2_32.dll", "", 0x2100 + 8 * i, ordinals[i]});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == ordinals.size(), "datagram socket ordinals");
    auto call = [&](unsigned i, std::array<uint64_t, 6> args = {}) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    check(call(1, {2, 2}) == UINT64_MAX && call(8) == 10093 && !call(0, {0x202}), "socket startup");
    auto rx = call(1, {2, 2}), tx = call(1, {2, 2});
    uint32_t address[4]{2}, size = 16;
    check(!call(2, {rx, pointer(address), 16}) &&
              !call(3, {rx, pointer(address), pointer(&size)}) && address[1] == 0x0100007f &&
              (address[0] >> 16),
          "wildcard narrows to loopback");
    uint32_t mode = 1, optionLength = 4;
    check(!call(7, {rx, 0x8004667e, pointer(&mode)}) &&
              !call(11, {rx, 65535, 4, pointer(&mode), 4}) &&
              !call(10, {rx, 65535, 0x1008, pointer(&mode), pointer(&optionLength)}) && mode == 2,
          "nonblocking socket options");
    char data[8]{};
    check(call(5, {rx, pointer(data), 8}) == UINT32_MAX && call(8) == 10035,
          "nonblocking empty receive");
    address[1] = 0x010200c0;
    check(call(4, {tx, pointer("offline"), 7, 0, pointer(address), 16}) == UINT32_MAX &&
              call(8) == 10051,
          "reject non-local datagram");
    address[1] = 0x0100007f;
    check(call(4, {tx, pointer("local"), 5, 0, pointer(address), 16}) == 5, "send local datagram");
    uint64_t set[]{2, tx, rx}, timeout = 1;
    check(call(6, {0, pointer(set), 0, 0, pointer(&timeout)}) == 1 && set[0] == 1 && set[1] == rx,
          "guest socket readiness");
    check(!call(7, {rx, 0x4004667f, pointer(&mode)}) &&
              call(5, {rx, pointer(data), 8, 0, pointer(address), pointer(&size)}) == 5 &&
              std::string_view(data) == "local",
          "receive local datagram");
    check(!call(9, {rx}) && call(9, {rx}) == UINT32_MAX && call(8) == 10038 && !call(12),
          "retire socket handles");
}
void testResolver() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"WS2_32.dll", "", 0x2100, 115},        {"WS2_32.dll", "", 0x2108, 57},
                    {"WS2_32.dll", "", 0x2110, 52},         {"WS2_32.dll", "getaddrinfo", 0x2118},
                    {"WS2_32.dll", "freeaddrinfo", 0x2120}, {"WS2_32.dll", "", 0x2128, 116}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 6, "resolver imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    char data[416]{};
    uint64_t head = 0;
    check(call(1, pointer(data), 256) == UINT32_MAX && !call(0, 0x202, pointer(data)) &&
              !call(1, pointer(data), 256),
          "Winsock activation");
    auto entry = call(2, pointer("localhost"));
    check(entry && guest_load(guest_load(guest_load(entry + 24, 64), 64), 32) == 0x0100007f,
          "host entry");
    int hints[] = {4, 2, 1, 6};
    check(!call(3, pointer("127.0.0.1"), pointer("8181"), pointer(hints), pointer(&head)),
          "numeric address");
    auto dataPtr = guest_load(head + 32, 64);
    check(guest_load(dataPtr, 16) == 2 && guest_load(dataPtr + 2, 16) == 0xf51f,
          "Windows address translation");
    call(4, head);
    check(call(3, pointer("no-dns.invalid"), 0, 0, pointer(&head)) == 11001 && !head && !call(5),
          "offline lookup");
}
void testRandom() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"BCryptOpenAlgorithmProvider", "BCryptGenRandom",
                                  "BCryptCloseAlgorithmProvider"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"bcrypt.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "random imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    uint64_t handle = 0;
    uint8_t out[34]{};
    out[0] = 1;
    out[33] = 2;
    check(!call(0, pointer(&handle), pointer(u"RNG")) && handle, "open RNG");
    check(!call(1, handle, pointer(out + 1), 32) && out[0] == 1 && out[33] == 2, "RNG bounds");
    check(!call(2, handle) && call(1, handle, pointer(out + 1), 32) == 0xc0000008,
          "closed RNG handle");
    check(!call(1, 0, pointer(out + 1), 32, 2) && call(1, 0, 0, 32, 2) == 0xc000000d, "system RNG");
}
void testProcessor() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"ApuCreateHeap",
                                  "ApuAlloc",
                                  "ApuFree",
                                  "ApuMapVirtualAddress",
                                  "ApuMapApuAddress",
                                  "ApuIsVirtualAddressValid",
                                  "AcpHalAllocateShapeContexts",
                                  "AcpHalReleaseShapeContexts",
                                  "AcpHalCreate"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"AcpHal.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "APU imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0,
                    uint64_t e = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d, e}).value().r[0];
    };
    uint64_t first = 0, second = 0, third = 0, port = 0;
    uint32_t a = 0, b = 0, c = 0;
    check(call(0, 0) == 0x80070057 && !call(0, 0x10000) && call(0, 1) == 0x8aca0001,
          "APU creation");
    check(call(1, pointer(&first), 0, 3, 7) == 0x80070057 &&
              !call(1, pointer(&first), pointer(&a), 251, 256) &&
              !call(1, pointer(&second), pointer(&b), 256, 256),
          "APU allocation");
    check(first % 256 == 0 && a == 65536 && b == a + 256 && call(3, first + 250) == a + 250 &&
              call(4, a + 250) == first + 250,
          "APU interior address");
    check(!call(3, first + 251) && !call(4, a + 251) && call(5, first, 128) &&
              !call(5, first + 1, 128),
          "APU padding");
    call(2, first);
    call(2, second);
    check(!call(3, first) && !call(4, b) && !call(1, pointer(&third), pointer(&c), 512, 256) &&
              c == a,
          "APU coalescing");
    std::array<uint32_t, 24> shape{1, 1, 1, 1, 2, 1};
    check(!call(6, pointer(&shape)) && call(6, pointer(&shape)) == 0x80004005 &&
              call(4, shape[22]) == guest_load(pointer(&shape[14]), 64),
          "SHAPE contexts");
    check(!call(7) && !call(4, shape[22]) && call(7) == 0x80004005, "SHAPE release");
    check(!call(8, pointer(&port)), "audio coprocessor");
    GuestObject api{host, port};
    uint32_t mask[] = {0x92, 177}, msg[7]{};
    constexpr uint64_t id = 0x83722de3654100ab;
    check(!api(0, {4, 2}) && !api(2, {2, 0, 0, pointer(mask), 0}) &&
              !api(2, {1, id, 0, pointer(mask), a}) && guest_load(third, 32) == 1,
          "APU submit and notify");
    check(api(4) == 2 && api(3, {pointer(msg)}) && msg[0] == 2 && msg[3] == 177, "APU flow graph");
    check(api(3, {pointer(msg)}) && msg[0] == 16 && msg[3] == 1 &&
              guest_load(pointer(&msg[4]), 64) == id,
          "APU command complete");
    check(!api(1) && api(3, {pointer(msg)}) && msg[0] == 128 && !api(4), "APU disconnected");
    api(5);
    call(2, third);
}
void testAudio() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"CoCreateInstance", "CreateEventW", "WaitForSingleObject",
                                  "CoTaskMemFree"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "audio imports");
    constexpr GuestIid cls{0x467ce52fbcde0395, 0x2e69919257c43d8e},
        enumId{0x4f359614a95664d2, 0xe61736b68dde46a7},
        clientId{0x49beaaaabbf8e066, 0x7fa28e852afd4d9a},
        streamId{0x477bb423bab5f473, 0x5341a032a3b5f585};
    uint64_t e = 0, d = 0, c = 0, f = 0, w = 0, s = 0;
    check(!host.invoke(imports[0].rva,
                       std::array<uint64_t, 5>{pointer(&cls), 0, 1, pointer(&enumId), pointer(&e)})
               .value()
               .r[0],
          "create enumerator");
    GuestObject devices{host, e};
    check(!devices(4, {0, 0, pointer(&d)}), "default endpoint");
    GuestObject device{host, d};
    check(!device(3, {pointer(&clientId), 1, 0, pointer(&c)}), "spatial client");
    GuestObject client{host, c};
    check(!client(6, {pointer(&f)}), "object formats");
    GuestObject formats{host, f};
    check(!formats(4, {0, pointer(&w)}), "float wave");
    auto event = host.invoke(imports[1].rva, std::array<uint64_t, 4>{}).value().r[0];
    uint64_t blob[] = {w, 6, 1, event, 0}, params[] = {0x41, sizeof blob, pointer(blob)};
    if (std::getenv("MARTINI_AUDIO_TEST")) {
        check(!client(10, {pointer(params), pointer(&streamId), pointer(&s)}), "activate stream");
        testSpatialStream({host, s}, event);
    }
    host.invoke(imports[3].rva, std::array{w});
    check(!formats(2) && !client(2) && !device(2) && !devices(2), "endpoint objects released");
}
void testCommands(GuestObject root, bool newer) {
    uint64_t allocator = 0, list = 0;
    check(!root(9, {3, pointer(&allocatorId), pointer(&allocator)}) && allocator, "copy allocator");
    check(!root(12, {1, 3, allocator, 0, pointer(&listId), pointer(&list)}) && list, "copy list");
    GuestObject a{root.host, allocator}, l{root.host, list};
    check(l(8) == 3 && guest_load(list + 0x18, 64) == 0 && guest_load(list + 0x544, 32) == 0,
          "inline list state");
    uint64_t upload = 0;
    if (newer) {
        upload = l(148, {300, 256});
        check(upload && upload % 256 == 0 && !guest_load(upload, 64) && !l(148, {128, 33}),
              "aligned list uploads");
        guest_store(upload, 64, 537);
    }
    l(newer ? 132 : 130, {});
    check(!l(9) && l(10, {0, 0}) == 0x80070057 && !l(10, {allocator, 0}), "list close and reset");
    if (upload) {
        check(guest_load(upload, 64) == 537, "allocator owns upload past list reset");
    }
    check(!l(9) && !a(8) && !l(2) && !a(2), "allocator release");
}
void testFeatureQueries(GuestObject root) {
    struct Levels {
        uint32_t count;
        const uint32_t* requested;
        uint32_t highest;
    };
    uint32_t requested[] = {0xc000, 0xc300, 0xc100};
    Levels levels{3, requested, 0};
    auto ask = [&](uint32_t kind, void* out, size_t bytes) {
        return root(13, {kind, reinterpret_cast<uint64_t>(out), bytes});
    };
    check(!ask(2, &levels, sizeof(levels)) && levels.highest == 0xc100, "guest feature level");
    uint32_t data[6] = {};
    check(!ask(8, data, sizeof(data)) && data[1] == 32 && data[2] == 64 && data[3] == 1280,
          "Series S waves");
    check(ask(8, data, 4) == 0x80070057u && ask(100, data, 4) == 0x80004001u,
          "feature query bounds");
}
void testFrameClock(GuestObject root) {
    uint64_t token = 99;
    check(!root(78, {0, 10000000}) && root(80, {0, 0, 0, 0, pointer(&token)}) == 1 && token == 99,
          "timeout does not generate a frame");
    check(root(80, {0, 0, 0, 2, pointer(&token)}) == 1 && token == 1, "timeout token");
    check(!root(78, {0, 500}) && !root(80, {0, 300, 0, 0, pointer(&token)}) && token == 2,
          "frame pacing");
    uint32_t count = 2;
    uint64_t stats[14]{};
    check(!root(81, {token, 0x11100, pointer(&count), pointer(stats)}) && count == 2 &&
              stats[0] == 0x10000 && stats[2] == token && stats[3] && stats[7] == 0x1000,
          "event statistics bounded output");
}
void testMaterialTextures() {
    using Layout = xbox::MaterialTextures;
    constexpr uint64_t start = 0x100000000ull;
    constexpr auto size = Layout::bankSize;
    check(Layout::address(start, size, 15360) == start + 15360 + 1936 &&
              Layout::address(start, size, size - 3840) == start + size - 3840 + 1936,
          "resolve a material record from the parameter byte offset");
    check(!Layout::address(start, size, size) && !Layout::address(start, size, 1) &&
              !Layout::address(start, size - 1, 0) && !Layout::address(0, size, 0) &&
              !Layout::address(UINT64_MAX - size + 1, size, 0),
          "ignore an invalid material bank or offset");
    Layout::Entries entries{};
    entries.fill(34);
    entries[0] = 0xf8000000u | 35822;
    entries[1] = 35783;
    entries[2] = entries[3] = 999;
    entries.back() = 35951;
    std::vector<uint32_t> slots;
    Layout::visit(entries, [&](uint32_t slot) { slots.push_back(slot); });
    check(slots.size() == 48 && slots[0] == 35822 && slots[1] == 35783 && slots.back() == 35951 &&
              std::ranges::count(slots, 34u) == 45,
          "select only texture channels from all eight layers");
    xbox::ShaderDigest key{0x94, 0xd2, 0x81, 0x15, 0x1c, 0xa5, 0x8b, 0x4f, 0xfc, 0xcf, 0x2c,
                           0xec, 0x90, 0xb3, 0xbe, 0x4f, 0xa9, 0x5e, 0x6b, 0xa8, 0x98, 0xf4,
                           0x81, 0x18, 0xf3, 0xda, 0x34, 0xbe, 0x8d, 0x4a, 0xb4, 0xe5};
    auto match = Layout::match(key);
    check(match && match->bank == 0 && match->parameters == 4, "known material texture layout");
    shader::MetalProgram program{};
    program.buffers.resize(5);
    program.buffers[0] = {false, 640, 0};
    program.buffers[4] = {false, 224, 1};
    check(match->matchesBuffers(program), "verify material buffer roots");
    program.writableBuffers = 1u << 4;
    check(!match->matchesBuffers(program), "reject writable material offsets");
    program.writableBuffers = 0;
    program.buffers[4].offset += 32;
    check(!match->matchesBuffers(program), "reject different material roots");
    key.back() ^= 1;
    check(!Layout::match(key), "reject a matching prefix with a different digest");
    xbox::ShaderDigest hat{0x81, 0x8a, 0x9a, 0x0e, 0xc6, 0xa5, 0x3a, 0xbb, 0xb3, 0xc7, 0xa0,
                           0x25, 0x6b, 0x7c, 0xc3, 0xfa, 0xcd, 0x36, 0x61, 0x84, 0x5e, 0x18,
                           0x62, 0x55, 0x77, 0x43, 0x59, 0x85, 0xa4, 0x93, 0x6f, 0xcb};
    match = Layout::match(hat);
    check(match && match->bank == 0 && match->parameters == 4, "hat material texture layout");
    hat.back() ^= 1;
    check(!Layout::match(hat), "reject an unknown hat shader variant");
}
void testMaterialLodBias() {
    std::array<uint32_t, 27> words{};
    words[1] = words[2] = 3;
    words[3] = 2;
    words[10] = std::bit_cast<uint32_t>(12.f);
    words[12] = 0xbfc00000; // Captured material sampler, secondary bias -1.5.
    words[13] = 4;
    words[16] = 1;
    auto captured = words;
    auto bias = [&] { return xbox::samplerLodBias(words.data(), true, false, true); };
    check(bias() == -1.5f && words == captured, "use the material bias without changing metadata");
    check(xbox::samplerLodBias(words.data(), true, false, false) == 0.f &&
              xbox::samplerLodBias(words.data(), true, true, true) == 0.f,
          "default and comparison samplers retain primary bias");
    words[4] = std::bit_cast<uint32_t>(0.5f);
    check(xbox::samplerLodBias(words.data(), false, false, true) == 0.5f,
          "standard sampler word 12 is not a bias");
    words[11] = std::bit_cast<uint32_t>(0.25f);
    check(bias() == -1.25f, "combine material and primary bias once");
    words[11] = std::bit_cast<uint32_t>(-15.f);
    check(bias() == -16.f, "combined bias respects Metal limits");
    constexpr std::pair<unsigned, unsigned> invalid[] = {
        {5, 1},           {3, 0},  {3, 3},           {1, 4},          {10, 0},
        {11, 0x7fc00000}, {12, 0}, {12, 0x7fc00000}, {12, 0x3f800000}};
    for (auto [slot, value] : invalid) {
        words = captured;
        words[slot] = value;
        check(bias() == 0.f, "ineligible material sampler preserves primary bias");
    }
}
void testDescriptorHandoff() {
    using Views = xbox::DescriptorViews;
    Views::Handoff pending;
    Views::View view{Views::placedShader, true};
    view.words[0] = 3;
    pending.watch(4096, 2);
    pending.write(4096, &view, true);
    pending.write(4096, &view, false);
    pending.write(4096, nullptr, false);
    pending.write(4128, &view, false);
    pending.write(4128, &view, false);
    pending.write(4160, &view, false);
    pending.write(4160, &view, false);
    std::vector<uint64_t> order;
    auto consume = [&](const auto& change) { order.push_back(change.handle + change.created); };
    pending.drain(consume);
    check(order == std::vector<uint64_t>{4097, 4128, 4160, 4160},
          "descriptor placement and last copy");
    pending.forget(4096);
    pending.write(4096, &view, false);
    pending.write(4096, nullptr, false);
    pending.drain(consume);
    pending.drain(consume);
    check(order.size() == 5 && order.back() == 4096, "retired heap no longer coalesces copies");
    uint64_t slots[3][4]{};
    auto base = pointer(slots);
    Views views;
    pending.watch(base, 3);
    views.record(base, view);
    views.record(base + 64, view);
    pending.batch(views, base, 3);
    views.record(base + 32, view);
    slots[0][0] = 0;
    slots[2][1] ^= 1; // Change only the generation, not the descriptor index.
    pending.batch(views, base, 3);
    order.clear();
    pending.drain(consume);
    check(order == std::vector<uint64_t>{base + 32}, "batch removes null and stale copies");
}
void testBufferDecodes() {
    using Views = xbox::DescriptorViews;
    Views views;
    Views::BufferDecodes<Views::Buffer> decodes;
    std::array<std::array<uint64_t, 4>, 2> slots{};
    auto at = pointer(slots.data());
    Views::View view{Views::unordered, false, 1, 2};
    views.record(at, view);
    slots[1] = slots[0];
    auto snapshot = views.snapshot<Views::Mirror>(at, slots.size());
    auto id = snapshot.slots[0].identity;
    auto epoch = snapshot.objectEpoch;
    auto range = Views::Buffer::whole(0x1000, 64u << 20);
    check(!decodes.find(id, epoch), "unseen descriptor must be decoded");
    decodes.remember(id, epoch, range);
    auto* hit = decodes.find(snapshot.slots[1].identity, epoch);
    check(hit && hit->words() == range.words(), "guest copy reuses a decoded range");
    views.erase(2);
    check(!decodes.find(id, views.objectEpoch()), "counter release invalidates a decoded UAV");
    views.record(at, view);
    auto next = views.snapshot<Views::Mirror>(at, slots.size());
    check(!decodes.find(next.slots[0].identity, epoch),
          "republished view does not inherit a stale range");
    decodes.remember(id + 256, epoch, Views::Buffer::whole(0x2000, 128));
    check(!decodes.find(id, epoch) && decodes.find(id + 256, epoch),
          "colliding identities cannot return each other's ranges");
    decodes.remember(0, epoch, range);
    check(!decodes.find(0, epoch), "identity exhaustion disables range reuse");
}
void testBufferRetirement() {
    using Views = xbox::DescriptorViews;
    Views views;
    std::vector<std::array<uint32_t, 8>> heap(65536);
    auto snap = [&] {
        return views.snapshot<Views::Mirror>(pointer(heap.data()), uint32_t(heap.size()));
    };
    auto at = pointer(heap.data());
    Views::View texture{Views::shader, true, 1};
    texture.words[1] = 4;
    views.record(at, texture);
    views.record(at + 32, {Views::unordered, false, 2, 3});
    auto before = snap();
    views.erase(1);
    check(before.objectEpoch != views.objectEpoch() && before.bufferEpoch == views.bufferEpoch(),
          "image retirement invalidates decodes independently of buffer bindings");
    views.record(at + 64, {Views::shader, false, 4});
    views.erase(4);
    check(before.bufferEpoch == views.bufferEpoch(), "unpublished view cannot invalidate a page");
    views.erase(3);
    check(before.bufferEpoch != views.bufferEpoch() && !snap().size() && before.find(1),
          "retiring a published counter invalidates the paged buffer snapshot");
    views.record(at + 64, {Views::shader, false, 5});
    auto reused = snap();
    views.erase(5);
    check(reused.bufferEpoch != views.bufferEpoch() && reused.find(2),
          "a reused slot tracks the lifetime of its new generation");
}
void testHandleWords() {
    using Views = xbox::DescriptorViews;
    Views views;
    std::vector<std::array<uint32_t, 8>> heap(65537);
    auto snap = [&] {
        return views.snapshot<Views::Mirror>(pointer(heap.data()), uint32_t(heap.size()));
    };
    views.record(pointer(heap[7].data()), {Views::shader, false, 1});
    heap[8] = heap.back() = heap[7];
    auto before = snap();
    // Unmarked guest stores at both ends of a scan group and in the scalar tail.
    heap[7][1] ^= 0x80000000u;
    heap[8][2] ^= 0x80000000u;
    heap.back()[0] = 0;
    auto cleared = snap();
    check(before.size() == 3 && !cleared.size() && before.find(7) && before.find(8) &&
              before.find(65536),
          "tag, index and generation independently invalidate a view");
    heap[7][1] ^= 0x80000000u;
    heap[8] = heap.back() = heap[7];
    check(snap().size() == 3 && snap().reusedSlots == heap.size(),
          "restored handles are live and reusable on the next scan");
}
void testViewSlots() {
    xbox::DescriptorViews views;
    uint64_t slots[3][4]{};
    auto at = pointer(slots[0]);
    xbox::DescriptorViews::View original{xbox::DescriptorViews::unordered, false, 1, 2};
    views.record(at, original);
    views.record(at + 32, original);
    check(slots[0][0] == slots[1][0] && views.lookup(at + 32) == original, "view interning");
    std::array sources{at, at + 32, at + 64};
    auto selected = views.select(sources, true);
    auto traced = views.select(sources, false);
    check(selected.views[0] && !selected.views[1] && !selected.views[2] &&
              traced.views[0] == selected.views[0] && traced.views[1] == traced.views[0],
          "preflight deduplicates views while tracing preserves repeated sources");
    auto before = views.snapshot<xbox::DescriptorViews::Mirror>(at, 3);
    views.erase(2);
    views.record(at + 64, original);
    check(!views.lookup(at) && views.lookup(at + 64) == original, "stale descriptor generation");
    auto live = views.select(sources, true);
    check(!live.views[0] && !live.views[1] && live.views[2] && live.views[2] != selected.views[0] &&
              *selected.views[0] == original,
          "a later selection resolves republished slots without invalidating the first");
    auto after = views.snapshot<xbox::DescriptorViews::Mirror>(at, 3);
    views.erase(1);
    check(!views.lookup(at + 64), "resource release invalidates UAV");
    check(before.slots.size() == 2 && before.slots[0].second == before.slots[1].second &&
              before.slots[0].identity == before.slots[1].identity && after.slots.size() == 1 &&
              after.slots[0].first == 2 && before.slots[0].identity != after.slots[0].identity &&
              *before.slots[0].second == original && *after.slots[0].second == original,
          "in-flight descriptors survive release and slot reuse");
    std::vector<std::array<uint64_t, 4>> heap(65536);
    auto base = pointer(heap.data());
    views.record(base + 32, original);
    auto snap = [&] { return views.snapshot<xbox::DescriptorViews::Mirror>(base, 65536); };
    auto first = snap();
    heap[1][1] ^= uint64_t{1} << 32; // Inline check, outside the view token.
    heap[63][0] = 17;                // A different hole remains a hole.
    auto same = snap();
    check(first.revision && same.revision == first.revision &&
              same.pages.version == first.pages.version && same.reusedSlots == heap.size(),
          "non-view writes preserve the logical heap snapshot");
    heap[1024] = heap[1];
    auto changed = snap();
    check(changed.revision != first.revision && changed.pages[0] == first.pages[0] &&
              changed.pages[1] != first.pages[1] && changed.images() == 2,
          "a logical edit replaces only the affected index");
    check(changed.size() == 2 && changed.find(1024) && !first.find(1024) &&
              changed.reusedSlots == 65536 - 1024,
          "unmarked copy refreshes the changed block");
    views.record(at, {xbox::DescriptorViews::unordered, false, 3, 0});
    views.erase(3);
    check(snap().reusedSlots == heap.size(), "unrelated release preserves decoded pages");
    views.erase(2);
    auto empty = snap();
    check(!empty.size() && empty.reusedSlots == heap.size() - 2048 &&
              *first.find(1)->second == original,
          "released descriptors expire even with identical heap bytes");
    check(snap().reusedSlots == heap.size(), "retired handles remain invalid between scans");
    ++heap[1][1];
    auto pending = snap();
    check(!pending.size() && pending.revision == empty.revision,
          "not-yet-issued handle stays empty without revising the page");
    check(snap().reusedSlots == heap.size(), "pending handle preserves an unchanged page");
    views.record(at, original);
    auto issued = snap();
    check(issued.find(1) && issued.revision != pending.revision && !pending.find(1),
          "newly issued handle resolves without a heap write");
    heap.back() = heap[1];
    views.record(base + 1024 * 32, {xbox::DescriptorViews::shader, false, 4});
    auto spread = snap();
    views.erase(1);
    auto remaining = snap();
    check(remaining.size() == 1 && remaining.find(1024) && remaining.images() == 1 &&
              remaining.pages[1] == spread.pages[1] &&
              remaining.reusedSlots == heap.size() - 2048 &&
              *spread.find(65535)->second == original,
          "retiring distant copies preserves intervening pages and in-flight views");
}
void testDescriptorHeap(GuestObject root) {
    constexpr GuestIid id{0x4f49616c8efb471d, 0x51fa63b77b12f790};
    uint64_t heap = 0;
    uint64_t desc[]{4ull << 32, 1, 0, 0};
    check(root(15, {0}) == 32 && root(15, {1}) == 16 && root(15, {3}) == 128 && !root(15, {4}),
          "descriptor stride");
    check(!root(14, {pointer(desc), pointer(&id), pointer(&heap)}) && heap, "view heap");
    GuestObject views{root.host, heap};
    auto start = views(9);
    check(start && views(10) == start && !(start % 64) && start < (1ULL << 40),
          "shared descriptor base");
    root(18, {0, 0, start});
    root(19, {0, 0, 0, start + 32});
    auto first = guest_load(start, 64), second = guest_load(start + 32, 64);
    check(uint32_t(first) == 0x45495676 && first != second, "typed view records");
    root(24, {2, start + 32, start, 0});
    check(guest_load(start + 32, 64) == first && guest_load(start + 64, 64) == second,
          "overlap-safe descriptor copy");
    uint64_t src[]{start + 64, start};
    uint64_t dst = start + 32;
    uint32_t count = 2;
    root(23, {1, pointer(&dst), pointer(&count), 2, pointer(src), 0, 0});
    check(guest_load(dst, 64) == second && guest_load(dst + 32, 64) == first && !views(2),
          "ranged descriptors");
    uint64_t owned[16]{};
    desc[2] = pointer(owned);
    desc[3] = sizeof(owned);
    check(!root(14, {pointer(desc), pointer(&id), pointer(&heap)}) && heap, "placed descriptors");
    GuestObject placed{root.host, heap};
    check(placed(9) == pointer(owned) && !placed(2), "borrowed backing");
}
void testHeapRanges(GuestObject root) {
    constexpr GuestIid heapId{0x45b36e516b3b2502, 0xf38d5e268498ee90};
    uint64_t heap = 0, placed = 0;
    uint64_t desc[]{131072, 2, 1ull << 32, 1, 65536, 0};
    xbox::ResourceDesc buffer{1, 0, 500, 1, 1, 1, 0, 1, 0, 1, 0};
    check(!root(28, {pointer(desc), pointer(&heapId), pointer(&heap)}) && heap,
          "shared heap creation");
    GuestObject backing{root.host, heap};
    auto place = [&](uint64_t offset) {
        return root(29,
                    {heap, offset, pointer(&buffer), 0, 0, pointer(&resourceId), pointer(&placed)});
    };
    check(place(65535) == 0x80070057 && place(131072) == 0x80070057,
          "reject misaligned and oversized resources");
    check(!place(65536) && placed, "second heap page");
    GuestObject first{root.host, placed};
    check(!place(65536), "alias placement");
    GuestObject second{root.host, placed};
    auto at = first(11);
    check(at && at == second(11) && !backing(2), "placed resource keeps storage alive");
    guest_store(at, 64, 472);
    check(!first(2) && guest_load(second(11), 64) == 472 && !second(2),
          "alias contents after release");
}
GuestObject testBuffer(GuestObject root, unsigned kind, uint64_t width = 512) {
    uint32_t heap[] = {kind, 0, 0, 1, 1};
    xbox::ResourceDesc buffer{1, 0, width, 1, 1, 1, 0, 1, 0, 1, 0};
    uint64_t address = 0;
    check(!root(27, {pointer(heap), 0, pointer(&buffer), 0, 0, pointer(&resourceId),
                     pointer(&address)}) &&
              address,
          "committed buffer");
    return {root.host, address};
}
// Copy a guest-tiled array with a different number of mips per slice and
// reinterpret the raw output of a block encoder as an edge-clipped BC1 mip.
struct CopyImages {
    GuestObject output;
    uint64_t beforeCopies = 0;
    std::array<uint64_t, 4> objects{};
    void* memory = nullptr;
    uint64_t sparse = 0;
    size_t reserved = 0;
    struct Location {
        uint64_t object, kind;
        xbox::PlacedFootprint footprint;
    };
    void sparseRead(GuestObject root, GuestObject list) {
        // A streamed texture may contain a nonresident page between two
        // resident mip regions. The gap contributes zeros, not a read fault.
        xbox::ResourceDesc image{3, 0, 128, 128, 1, 1, 28, 1, 0, 1, 0};
        xbox::TextureLayout layout{};
        check(xbox::textureLayout(image, layout), "sparse layout");
        xbox::TextureAddress texel(image, layout, 0, 0);
        reserved = layout.size;
        auto page = size_t(getpagesize());
        memory = mmap(nullptr, reserved, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        check(memory != MAP_FAILED && reserved >= 3 * page, "sparse texture allocation");
        auto base = pointer(memory);
        check(!root(133, {base, pointer(&image), 0, 0, pointer(&resourceId), pointer(&sparse)}),
              "guest texture over sparse pages");
        Location src{sparse, 0, {0}}, dst{output.object, 1, {2560, 28, 1, 3, 1, 256}};
        for (unsigned i = 0; i < 3; ++i) {
            auto y = unsigned(i * page / texel.offset(0, 1, 0));
            guest_store(base + texel.offset(0, y, 0), 32, 0x11223000u + i);
            uint32_t box[] = {0, y, 0, 1, y + 1, 1};
            list(16, {pointer(&dst), 0, i, 0, pointer(&src), pointer(box)});
        }
        check(!mprotect(static_cast<char*>(memory) + page, page, PROT_NONE), "evict middle page");
    }
    void record(GuestObject root, GuestObject list) {
        sparseRead(root, list);
        xbox::textureWrittenSince(beforeCopies, output(11), 4096);
        uint32_t heap[] = {1, 0, 0, 1, 1};
        xbox::ResourceDesc images[] = {{3, 0, 8, 8, 2, 2, 28, 1, 0, 261, 0},
                                       {3, 0, 8, 8, 2, 1, 28, 1, 0, 261, 0},
                                       {3, 0, 2, 2, 1, 1, 17, 1, 0, 261, 0},
                                       {3, 0, 7, 5, 1, 1, 71, 1, 0, 261, 0}};
        for (size_t i = 0; i < objects.size(); ++i) {
            check(!root(27, {pointer(heap), 0, pointer(images + i), 0, 0, pointer(&resourceId),
                             pointer(&objects[i])}),
                  "copy image allocation");
        }
        for (auto i : {0, 2}) {
            xbox::TextureLayout layout{};
            check(xbox::textureLayout(images[i], layout), "copy image layout");
            xbox::TextureAddress texel(images[i], layout, 0, 0);
            auto base = GuestObject{root.host, objects[i]}(11);
            for (unsigned y = 0; y < 2; ++y) {
                guest_store(base + texel.offset(1, y, i == 0), 8 * texel.bytes,
                            0xabcd123456781234ull + y);
            }
        }
        list(17, {objects[1], objects[0]});
        Location src{objects[1], 0, {1}}, dst{output.object, 1, {0, 28, 8, 8, 1, 256}};
        list(16, {pointer(&dst), 0, 0, 0, pointer(&src), 0});
        src = {objects[2], 0, {0}};
        dst = {objects[3], 0, {0}};
        list(16, {pointer(&dst), 0, 0, 0, pointer(&src), 0});
        src = dst;
        dst = {output.object, 1, {2048, 71, 8, 8, 1, 256}};
        list(16, {pointer(&dst), 0, 0, 0, pointer(&src), 0});
    }
    void verify() {
        auto base = output(11);
        auto cursor = beforeCopies;
        check(xbox::textureWrittenSince(cursor, base + 3072, 4),
              "readback publishes aliased bytes");
        check(!xbox::textureWrittenSince(beforeCopies, base + 3076, 4),
              "readback excludes row padding");
        for (unsigned y = 0; y < 2; ++y) {
            check(guest_load(base + 4 + 256 * y, 32) == 0x56781234u + y, "array copy mip strides");
            check(guest_load(base + 2056 + 256 * y, 64) == 0xabcd123456781234ull + y,
                  "compressed block byte preservation");
        }
        check(guest_load(base + 2560, 32) == 0x11223000 && guest_load(base + 2816, 32) == 0 &&
                  guest_load(base + 3072, 32) == 0x11223002,
              "nonresident page does not hide resident texture tail");
        check(!GuestObject{output.host, sparse}(2) && !munmap(memory, reserved),
              "release sparse image");
        for (auto obj : objects) {
            check(!GuestObject{output.host, obj}(2), "release copy image");
        }
        check(!output(2), "release texture readback");
    }
};
void testTextureAlias(GuestObject root, GuestObject queue, GuestObject fence, unsigned offset) {
    xbox::ResourceDesc image{3, 0, 8, 8, 1, 1, 28, 1, 0, 261, 0};
    xbox::TextureLayout layout{};
    check(xbox::textureLayout(image, layout), "alias image layout");
    std::vector<uint8_t> pixels(layout.size);
    uint64_t textures[2]{};
    for (auto& obj : textures) {
        check(!root(133, {pointer(pixels.data()), pointer(&image), 0, 0, pointer(&resourceId),
                          pointer(&obj)}),
              "two views of one guest texture");
    }
    auto src = testBuffer(root, 2, 2048), dst = testBuffer(root, 3, 2048);
    guest_store(src(11), 32, 0xff321abc);
    uint64_t allocator = 0, list = 0;
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "texture alias list");
    GuestObject l{root.host, list}, a{root.host, allocator};
    auto submit = [&](uint64_t value) {
        check(!l(9), "close texture alias list");
        queue(10, {1, pointer(&list)});
        check(!queue(14 + offset, {fence.object, value}) && !fence(9, {value, 0}), "alias fence");
    };
    CopyImages::Location original{textures[0], 0, {0}}, alias{textures[1], 0, {0}};
    CopyImages::Location input{src.object, 1, {0, 28, 8, 8, 1, 256}};
    CopyImages::Location output{dst.object, 1, {0, 28, 8, 8, 1, 256}};
    l(16, {pointer(&output), 0, 0, 0, pointer(&original), 0});
    l(16, {pointer(&alias), 0, 0, 0, pointer(&input), 0});
    submit(59);
    check(!l(10, {allocator, 0}), "reset texture alias list");
    l(16, {pointer(&output), 0, 0, 0, pointer(&alias), 0});
    submit(60);
    check(guest_load(dst(11), 32) == 0xff321abc, "GPU texture write survives alias resubmission");
    const auto composed = root.host.drawn()[2];
    uint64_t plane[]{13, 1, pointer(&textures[1]), 0, 0, 0, 0, 0};
    check(!queue(30 + offset, {1, pointer(plane), 0}) && !queue(14 + offset, {fence.object, 61}) &&
              !fence(9, {61, 0}),
          "present texture alias and fence");
    check(root.host.drawn()[2] == composed + 1, "present resolves the GPU-written texture alias");
    for (auto obj : textures) {
        check(!GuestObject{root.host, obj}(2), "release texture alias");
    }
    check(!l(2) && !a(2) && !src(2) && !dst(2), "release alias copies");
}
void testMappedTarget(GuestObject root, GuestObject queue, GuestObject fence, unsigned offset) {
    xbox::ResourceDesc image{3, 0, 1, 1, 1, 1, 2, 1, 0, 261, 1};
    xbox::TextureLayout layout{};
    check(xbox::textureLayout(image, layout), "mapped target layout");
    std::vector<uint8_t> pixels(layout.size);
    uint64_t object = 0, allocator = 0, list = 0;
    check(!root(133, {pointer(pixels.data()), pointer(&image), 0, 0, pointer(&resourceId),
                      pointer(&object)}),
          "mapped render target");
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "mapped target list");
    auto src = testBuffer(root, 2, 256), dst = testBuffer(root, 3, 256);
    GuestObject texture{root.host, object}, l{root.host, list}, a{root.host, allocator};
    auto submit = [&](uint64_t value) {
        check(!l(9), "close mapped target list");
        queue(10, {1, pointer(&list)});
        check(!queue(14 + offset, {fence.object, value}) && !fence(9, {value, 0}), "map fence");
    };
    CopyImages::Location target{object, 0, {0}};
    CopyImages::Location input{src.object, 1, {0, 2, 1, 1, 1, 256}};
    CopyImages::Location output{dst.object, 1, {0, 2, 1, 1, 1, 256}};
    float values[4] = {0.00017f, -12.54f, -12.55f, 0.0f};
    std::memcpy(reinterpret_cast<void*>(src(11)), values, sizeof(values));
    l(16, {pointer(&target), 0, 0, 0, pointer(&input), 0});
    auto first = fence(8) + 1;
    submit(first);
    for (unsigned edit = 0; edit < 2; ++edit) {
        uint64_t address = 0;
        check(!texture(8, {0, 0, pointer(&address)}) && address, "map GPU render target");
        auto* pixel = reinterpret_cast<void*>(
            address + xbox::TextureAddress(image, layout, 0, 0).offset(0, 0, 0));
        check(!std::memcmp(pixel, values, sizeof(values)), "map reads previous GPU pixel");
        if (edit) {
            values[1] = -4;
            std::memcpy(pixel, values, sizeof(values));
        }
        texture(9, {0, 0});
        check(!l(10, {allocator, 0}), "reset mapped target");
        l(16, {pointer(&output), 0, 0, 0, pointer(&target), 0});
        submit(first + 1 + edit);
        check(!std::memcmp(reinterpret_cast<void*>(dst(11)), values, sizeof(values)),
              "round trip mapped GPU pixel and CPU edit");
    }
    check(!texture(2) && !l(2) && !a(2) && !src(2) && !dst(2), "release mapped target");
}
void testResubmit(GuestObject root, GuestObject queue, GuestObject fence, unsigned offset) {
    uint64_t allocator = 0, list = 0;
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "resubmitted command list");
    GuestObject l{root.host, list}, a{root.host, allocator};
    uint64_t mark = 0;
    l(70 + offset, {pointer(&mark), 0x1234, 0, 0});
    check(!l(9), "close resubmitted list");
    queue(10, {1, pointer(&list)});
    check(!queue(14 + offset, {fence.object, 57}) && !fence(9, {57, 0}) && mark == 0x1234,
          "first recording");
    mark = 0;
    queue(10, {1, pointer(&list)});
    check(!l(10, {allocator, 0}) && !l(9), "reset queued recording");
    queue(10, {1, pointer(&list)});
    check(!queue(14 + offset, {fence.object, 58}) && !fence(9, {58, 0}) && mark == 0x1234,
          "queued replay survived reset");
    check(!l(2) && !a(2), "release resubmitted list");
}
void testCopies(GuestObject root, GuestObject queue, GuestObject fence, unsigned n) {
    auto src = testBuffer(root, 2), mid = testBuffer(root, 1), dst = testBuffer(root, 3);
    uint64_t allocator = 0, list = 0;
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "copy command list");
    GuestObject l{root.host, list}, a{root.host, allocator};
    auto source = src(11), destination = dst(11);
    guest_store(source + 8, 64, 0x76543210abcdefff);
    guest_store(destination + 126, 64, 0xa500000000000000ull);
    uint64_t gate = 0, other = 0, done = 0;
    uint64_t gpuStart = 0, cpuStart = 0, gpuDone = 0, cpuDone = 0;
    check(!queue(17 + n, {pointer(&gpuStart), pointer(&cpuStart)}), "initial calibration");
    // Two invalid ranges followed by a valid one; neither may poison the list.
    l(15, {mid.object, UINT64_MAX - 3, src.object, 0, 8});
    l(15, {mid.object, 0, src.object, 8, UINT64_MAX});
    l(15, {mid.object, 12, src.object, 8, 64});
    l(71 + n, {pointer(&gate), 3, 5, 7, 0});
    l(72 + n, {pointer(&other), 7, 3, 0});
    l(15, {dst.object, 48, mid.object, 12, 64});
    l(60 + n, {destination + 126, destination + 49, 7, 0});
    l(30, {0, 1, 0, 2, dst.object, 144});
    l(30, {0, 2, 0, 1, dst.object, 160});
    l(30, {0, 0, 0, 2, dst.object, UINT64_MAX - 7});
    CopyImages images{testBuffer(root, 3, 4096)};
    images.record(root, l);
    l(70 + n, {pointer(&done), 0x123456789abcdef0, 0, 0});
    l(70 + n, {pointer(&gpuDone), 0, 0, 1});
    l(70 + n, {pointer(&cpuDone), 0, 0, 2});
    check(!l(9), "close copy list");
    queue(33 + n, {1, pointer(&list), 3, 0});
    check(!queue(14 + n, {fence.object, 43}), "signal after ordered writes");
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    check(fence(8) == 42 && guest_load(destination + 48, 64) == 0,
          "memory gate holds later GPU writes");
    check(!guest_load(destination + 144, 64), "query waits for prior commands");
    std::atomic_ref(gate).store(13);
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    std::atomic_ref(gate).store(0);
    std::atomic_ref(other).store(3);
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    check(fence(8) == 42 && done == 0, "all predicates must hold together");
    std::atomic_ref(gate).store(13);
    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (fence(8) != 43 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(fence(8) == 43 && guest_load(destination + 48, 64) == 0x76543210abcdefff &&
              done == 0x123456789abcdef0,
          "GPU writes and fence completion");
    check(guest_load(destination + 144, 64) == 1 && guest_load(destination + 152, 64) == 1 &&
              guest_load(destination + 160, 64) > 0,
          "ordered query resolution");
    check(guest_load(destination + 126, 64) == 0xa576543210abcdefull,
          "unaligned seven-byte memory blit");
    uint64_t gpuEnd = 0, cpuEnd = 0;
    check(!queue(17 + n, {pointer(&gpuEnd), pointer(&cpuEnd)}) && gpuStart <= gpuDone &&
              gpuDone <= gpuEnd && cpuStart <= cpuDone && cpuDone <= cpuEnd &&
              gpuDone <= cpuDone / 10,
          "ordered CPU and GPU timestamps between calibrations");
    images.verify();
    check(!l(2) && !a(2) && !src(2) && !mid(2) && !dst(2), "copy objects release");
}
void validateFootprints() {
    xbox::ResourceDesc desc{3, 0, 17, 9, 2, 2, 28, 1, 0, 0, 1};
    xbox::PlacedFootprint layout[4];
    uint32_t rows[4];
    uint64_t sizes[4], total;
    xbox::copyableFootprints(&desc, 0, 4, 13, layout, rows, sizes, &total);
    check(layout[0].offset == 512 && layout[1].offset == 3072 && layout[2].offset == 4096 &&
              layout[3].offset == 6656 && total == 7443 && sizes[1] == 32 && rows[1] == 4,
          "unaligned base and last row");
    desc.format = 45;
    xbox::copyableFootprints(&desc, 3, 2, 0, layout, rows, sizes, &total);
    check(layout[0].format == 39 && layout[1].format == 60 && layout[1].rowPitch == 512 &&
              sizes[1] == 17,
          "separate depth and stencil footprints");
    desc.format = 71;
    xbox::copyableFootprints(&desc, 0, 1, 0, layout, rows, sizes, &total);
    check(layout[0].width == 20 && layout[0].height == 12 && sizes[0] == 40 && rows[0] == 3 &&
              total == 552,
          "BC block footprint");
}
GuestObject testSamplerHeap(GuestObject root, GuestObject list, unsigned mode) {
    constexpr GuestIid id{0x4f49616c8efb471d, 0x51fa63b77b12f790};
    uint64_t heap = 0, desc[] = {1ull | (2ull << 32), 1, 0, 0};
    check(!root(14, {pointer(desc), pointer(&id), pointer(&heap)}) && heap, "sampler heap");
    GuestObject views{root.host, heap};
    auto at = views(9);
    uint32_t point[13] = {0, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, 0x41700000};
    uint32_t linear[27] = {0, 1, 1, 1, 0, 0, 3, 3, 3, 0, 0x41700000};
    if (mode == 3) {
        // Heap bias, custom border and nearest mip clamping must be valid
        // even on this single-level, in-bounds sample.
        linear[3] = 0;
        linear[6] = 4;
        linear[11] = 0x3f000000;
        linear[17] = 0x3f000000;
    }
    if (mode >= 6) {
        point[0] = 0x80;
        point[6] = 4;   // LESS_EQUAL
        linear[16] = 5; // GREATER
    }
    root(22, {pointer(point), at});
    root(61, {pointer(linear), at + 16});
    list(32, {1, pointer(&heap)});
    list(38, {1, mode & 1, 0});
    return views;
}
struct GuessGraphics {
    static constexpr auto key = "MARTINI_GUESS_GRAPHICS";
    std::optional<std::string> saved;
    explicit GuessGraphics(bool enabled) {
        if (auto* value = std::getenv(key)) {
            saved = value;
        }
        if (enabled) {
            setenv(key, "1", 1);
        } else {
            unsetenv(key);
        }
    }
    ~GuessGraphics() {
        if (saved) {
            setenv(key, saved->c_str(), 1);
        } else {
            unsetenv(key);
        }
    }
};
GuestObject testRasterPipeline(GuestObject device, unsigned sampled) {
    // Fetch an xyz float triple from slot zero. Each position is followed by
    // RGBA8 UNORM; a separate parameter export carries those four components.
    uint32_t vertex[] = {0xf4080100, 0xfa000000, 0xe03c2000, 0x80010100, 0xe9c3200c, 0x80010400,
                         0x7e1002f2, 0xf80000cf, 0x08030201, 0xf8000a0f, 0x07060504, 0xbf810000};
    uint32_t pixel[] = {0xc8080000, 0xc8090001, 0xc80c0100, 0xc80d0101, 0xc8100200, 0xc8110201,
                        0xc8140300, 0xc8150301, 0xf800080f, 0x05040302, 0xbf810000};
    uint32_t textured[] = {0xf40c0404, 0xfa000000, 0xb0180092, 0x92199682, 0xbe9a04ff,
                           0x14500000, 0x7e0002f0, 0x7e0202f0, 0xf0800f08, 0x00c40200,
                           0xf800180f, 0x05040302, 0xbf810000};
    uint32_t dynamic[] = {0x8f0e8409, 0xf4080605, 0x1c000000, 0xf40c0404, 0xfa000000,
                          0x7e0002ff, 0x3ef00000, 0x7e0202f0, 0xf0800f08, 0x00c40200,
                          0xf800180f, 0x05040302, 0xbf810000};
    // image_sample_c_lz: compare 0.5 against a constant depth map, then
    // write the comparison result to all channels. Heap index in s9.
    uint32_t shadow[] = {0x8f0e8409, 0xf4080605, 0x1c000000, 0xf40c0404, 0xfa000000,
                         0x7e0002f0, 0x7e0202f0, 0x7e0402f0, 0xf0bc0108, 0x00c40300,
                         0xf800180f, 0x03030303, 0xbf810000};
    uint32_t metadata[28] = {0, 0,       0, 0, 0x41, 0x300, 0, 0, 0, 0x801,   0, 0, 0x41, 0, 0, 0,
                             0, 0x10901, 0, 0, 0x41, 0x600, 0, 0, 0, 0x20a01, 0, 0};
    uint32_t indirect[] = {0xf4080706, 0xfa000000, 0xf420024e, 0xfa000020, 0x8f0e8509, 0xf4080605,
                           0xfa000000, 0xf40c0404, 0x1c000000, 0x7e0002ff, 0x3ef00000, 0x7e0202f0,
                           0xf0800f08, 0x00c40200, 0xf800180f, 0x05040302, 0xbf810000};
    // Uniform [first,end) loop, loading one texture/sampler index pair per
    // iteration from a buffer at s8. Export the last sample, or zero if empty.
    uint32_t loop[] = {0xf4080504, 0xfa000000, 0xf424048a, 0xfa000000, 0x7e0402f0, 0x7e0602f0,
                       0x7e080280, 0x7e0a0280, 0x7e0c0280, 0x7e0e0280, 0xbf0a1312, 0xbf84000e,
                       0x8f098312, 0xf424070a, 0x12000008, 0x8f1e851c, 0x8f1f841d, 0xf40c0806,
                       0x3c000000, 0xf4080a07, 0x3e000000, 0xf09c0f08, 0x01480402, 0x80128112,
                       0xbf0a1312, 0xbf85fff2, 0xf800080f, 0x07060504, 0xbf810000};
    uint32_t registers[64]{}, meta = 0;
    registers[1] = 4;
    registers[0xcc / 4] = 15;
    registers[0xf0 / 4] = UINT32_MAX;
    struct {
        uint64_t root;
        std::array<uint64_t, 32> pieces;
    } desc{0,
           {pointer(registers), sizeof(registers), pointer(&meta), 4,
            pointer(sampled ? textured : pixel), sampled ? sizeof(textured) : sizeof(pixel),
            pointer(&meta), 4, pointer(vertex), sizeof(vertex), pointer(&meta), 4}};
    if (sampled == 4 || sampled == 5) {
        // S8 is a directly indexed resource heap. S9 indexes the second entry.
        dynamic[0] = 0x8f0e8509;
        dynamic[2] = 0xfa000000;
        dynamic[4] = 0x1c000000;
        metadata[5] = 0x500;
        if (sampled == 5) {
            metadata[13] = 0x300;
            metadata[17] = 0x10c01;
        }
    }
    if (sampled >= 2) {
        desc.pieces[4] = sampled == 5 ? pointer(indirect) : pointer(dynamic);
        desc.pieces[5] = sampled == 5 ? sizeof(indirect) : sizeof(dynamic);
        desc.pieces[6] = pointer(metadata);
        desc.pieces[7] = sizeof(metadata);
    }
    // Index row two of a table CBV. A missing GPU byte stride aliases it to row zero.
    uint32_t indexed[] = {0xf4080504, 0xfa000000, 0x7e120282, 0xe0382000,
                          0x80050409, 0xf800080f, 0x07060504, 0xbf810000};
    // Two non-returning atomic ORs to pixel (0,0) from every covered fragment.
    uint32_t byteMask[] = {0xf40c0404, 0xfa000000, 0x7e000280, 0x7e020280, 0x7e080281,
                           0xf0640108, 0x00040400, 0x7e080282, 0xf0640108, 0x00040400,
                           0x7e0402f2, 0xf800180f, 0x02020202, 0xbf810000};
    switch (sampled) {
    case 13:
        desc.pieces[4] = pointer(byteMask);
        desc.pieces[5] = sizeof(byteMask);
        break;
    case 14:
    case 12:
        // A direct CBV or raw SRV starting 256 bytes before a noncontiguous page.
        // Read from s8 (not from the table descriptor in s20).
        metadata[5] = 0x100;
        indexed[2] = 0x7e120290;
        indexed[4] = 0x80020409;
        if (sampled == 14) {
            indexed[3] = 0xe0380100; // byte offset 256, no indexing
        }
        desc.pieces[4] = pointer(indexed + 2);
        desc.pieces[5] = sizeof(indexed) - 8;
        break;
    case 9:
        desc.pieces[4] = pointer(indexed);
        desc.pieces[5] = sizeof(indexed);
        break;
    case 8:
        desc.pieces[4] = pointer(loop);
        desc.pieces[5] = sizeof(loop);
        metadata[13] = 0x500;
        metadata[17] = 0x10c01;
        metadata[25] = 0x20e01;
        break;
    case 6:
    case 7:
    case 10:
    case 11:
        desc.pieces[4] = pointer(shadow);
        desc.pieces[5] = sizeof(shadow);
        break;
    }
    constexpr GuestIid pipelineId{0x4c6ff624765a30f3, 0x45246248e9ac28a8};
    uint64_t pipeline = 0;
    GuessGraphics guess(true);
    check(!device(57, {pointer(&desc), pointer(&pipelineId), pointer(&pipeline)}) && pipeline,
          "raster pipeline");
    return {device.host, pipeline};
}
void bindTiledSample(GuestObject root, GuestObject l, uint64_t* table, std::vector<uint8_t>& pixels,
                     unsigned mode = 1) {
    xbox::ResourceDesc image{3, 0, 8, 8, 1, 1, 28, 1, 0, 261, 0};
    bool depth = mode == 6 || mode == 7;
    if (depth) {
        image.format = mode == 6 ? 39 : 53;
        image.flags = 2;
    }
    xbox::TextureLayout layout{};
    check(xbox::textureLayout(image, layout), "texture sample layout");
    xbox::TextureAddress addr(image, layout, 0, 0);
    pixels.resize(layout.size);
    uint32_t srv[16] = {28, 4, 5768, 0, 0, 1};
    uint32_t tint[] = {0xff0000fe, 0xfffe0000};
    if (depth) {
        srv[0] = mode == 6 ? 41 : 56;
        tint[0] = tint[1] = mode == 6 ? 0x3f400000u : 0x4000u; // D32 0.75 or D16 0.25
    }
    if (mode >= 10) {
        // LESS_EQUAL on .75 red, or GREATER on .25 blue mapped into red.
        tint[0] = tint[1] = 0xff4000bf;
        if (mode == 11) {
            srv[2] = (srv[2] & ~7u) | 2;
        }
    }
    for (unsigned y = 0; y < 8; ++y) {
        for (unsigned x = 0; x < 8; ++x) {
            std::memcpy(pixels.data() + addr.offset(x, y, 0), &tint[x / 4], addr.bytes);
        }
    }
    auto base = pointer(pixels.data());
    std::memcpy(srv + 10, &base, 8);
    root(70, {pointer(&image), pointer(srv), pointer(table)});
    l(36, {0, pointer(table)});
}
GuestObject bindSamples(GuestObject root, GuestObject l, unsigned mode, bool placedBuffer,
                        std::vector<uint8_t>& pixels, uint64_t* table, uint64_t rootView) {
    if (rootView) {
        l(mode == 14 ? 44 : 42, {0, rootView});
        return {root.host, 0};
    }
    if (mode < 2) {
        if (mode) {
            bindTiledSample(root, l, table, pixels);
        }
        return {root.host, 0};
    }
    if (mode < 4 || mode >= 6) {
        bindTiledSample(root, l, table, pixels, mode);
        return testSamplerHeap(root, l, mode);
    }
    auto sampler = testSamplerHeap(root, l, 2);
    constexpr GuestIid id{0x4f49616c8efb471d, 0x51fa63b77b12f790};
    uint64_t heaps[] = {0, sampler.object}, desc[] = {2ull << 32, 1, 0, 0};
    check(!root(14, {pointer(desc), pointer(&id), pointer(heaps)}) && heaps[0],
          "directly indexed heap");
    GuestObject views{root.host, heaps[0]};
    bindTiledSample(root, l, reinterpret_cast<uint64_t*>(views(9) + 32), pixels);
    l(32, {2, pointer(heaps)});
    if (mode == 5) {
        thread_local std::array<uint32_t, 64> constants{};
        constants.fill(0);
        if (placedBuffer) {
            // Read the heap index at byte 32 within a raw placed UAV that
            // starts 16 bytes into the allocation. SRV offsets give zero.
            constants[12] = 1;
            xbox::ResourceDesc storage{1, 0, sizeof(constants), 1, 1, 1, 0, 1, 0, 1, 4};
            uint32_t uav[16] = {39, 1, 4, 0, 60, 0, 0, 0, 1};
            auto address = pointer(constants.data());
            std::memcpy(uav + 10, &address, 8);
            root(71, {pointer(&storage), pointer(uav), pointer(table)});
        } else {
            constants[8] = 1;
            uint64_t cbv[] = {pointer(constants.data()), sizeof(constants)};
            root(17, {pointer(cbv), pointer(table)});
        }
        l(36, {1, pointer(table)});
    } else {
        l(38, {1, 1, 0});
    }
    check(!sampler(2), "retain bound sampler");
    return views;
}
void verifyRectangle(const uint32_t* out, uint32_t expected, bool masked, uint32_t background = 0) {
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            bool inside = x >= 1 && y >= 2 && x < 7 && y < 5;
            auto color = masked && ((x ^ y) & 1) ? background : expected;
            uint32_t wanted = inside ? color : 0;
            if (out[64 * y + x] != wanted) {
                throw std::runtime_error(std::format("rectangle ({},{}): {:08x} expected {:08x}", x,
                                                     y, out[64 * y + x], wanted));
            }
        }
    }
}
void indirectRectangle(GuestObject root, GuestObject list, GuestObject args, unsigned offset,
                       bool indexed = false) {
    constexpr GuestIid iid{0x4f0aec80c36a797c, 0xd1825047b2a78589};
    uint32_t argument[4] = {unsigned(indexed)};
    struct {
        uint32_t stride, count;
        uint64_t args, nodes;
    } desc{indexed ? 20u : 16u, 1, pointer(argument), 0};
    uint64_t signature = 0;
    check(!root(41, {pointer(&desc), 0, pointer(&iid), pointer(&signature)}) && signature,
          "indirect rectangle signature");
    auto buffer = args(11);
    guest_store(buffer, 64, 0x100000003ull);
    guest_store(buffer + 8, 64, 0);
    if (indexed) {
        guest_store(buffer + 16, 32, 1);
    }
    list(59 + offset, {signature, 1, args.object, 0, 0, 0});
    check(!GuestObject{root.host, signature}(2), "release rectangle signature");
}
void submitRectangle(GuestObject root, GuestObject list, GuestObject args, unsigned offset,
                     unsigned mode) {
    if (mode == 2 || mode == 4) {
        auto base = args(11) + 128;
        constexpr std::array<uint32_t, 6> wide = {0, 1, 2, 3, 4, 0};
        constexpr std::array<uint16_t, 3> narrow = {0, 1, 2};
        uint64_t view[2] = {base, 0};
        if (mode == 2) {
            // Exactly three 16-bit indices, first + base vertex cancels.
            std::memcpy(reinterpret_cast<void*>(base), narrow.data(), sizeof(narrow));
            view[1] = sizeof(narrow) | (57ull << 32);
        } else {
            // Five wide indices and one incomplete trailing byte, as on the pin.
            std::memcpy(reinterpret_cast<void*>(base), wide.data(), 21);
            view[1] = 21 | (42ull << 32);
        }
        list(47, {pointer(view)});
        if (mode == 2) {
            list(13, {3, 1, 1, 0xffffffff, 0});
            return;
        }
        return indirectRectangle(root, list, args, offset, true);
    }
    if (mode == 3) {
        return indirectRectangle(root, list, args, offset);
    }
    list(12, {3, 1, 0, 0});
}
void meshRectangle(GuestObject root, GuestObject l, GuestObject args, unsigned offset) {
    // Synthetic covering triangle. The FSPG group offset in v5 is shifted
    // by six, supplying the compact packet's 64-thread layout. Group
    // offset zero selects position W=1; later groups are clipped.
    uint32_t mesh[] = {0xbefe04c1, 0x2c100a86, 0x7e0c0505, 0xbf068006, 0x850780f2, 0xbefc03ff,
                       0x1003,     0xbf900009, 0xd7650001, 0x020100c1, 0xd7660001, 0x020202c1,
                       0x36040281, 0x36060282, 0x7e040d02, 0x7e060d03, 0xd54b0002, 0x03cded02,
                       0xd54b0003, 0x03cde903, 0x7e080280, 0x7e0a0207, 0x7e0c02ff, 0x200400,
                       0xf80008cf, 0x05040302, 0xf8000941, 0x6,        0xbf810000};
    uint32_t pixel[] = {0x7e0002f2, 0x7e020280, 0xf800080f, 0x00010100, 0xbf810000};
    uint32_t registers[64]{}, meta = 0;
    registers[1] = 4;
    registers[0xcc / 4] = 15;
    registers[0xf0 / 4] = UINT32_MAX;
    uint64_t pieces[33] = {0, pointer(registers), sizeof(registers), pointer(&meta),
                           4, pointer(pixel),     sizeof(pixel),     pointer(&meta),
                           4, pointer(mesh),      sizeof(mesh),      pointer(&meta),
                           4};
    constexpr GuestIid pipelineId{0x4c6ff624765a30f3, 0x45246248e9ac28a8};
    uint64_t pipeline = 0;
    GuessGraphics guess(true);
    check(!root(57, {pointer(pieces), pointer(&pipelineId), pointer(&pipeline)}) && pipeline,
          "mesh pipeline");
    l(25, {pipeline});
    l(20, {4});
    if (!offset) {
        l(98, {1, 0, 0, 0});
    } else {
        constexpr GuestIid iid{0x4f0aec80c36a797c, 0xd1825047b2a78589};
        uint32_t argument[4] = {10};
        uint64_t desc[] = {12 | (1ull << 32), pointer(argument), 0};
        uint64_t signature = 0;
        check(!root(41, {pointer(desc), 0, pointer(&iid), pointer(&signature)}) && signature,
              "mesh indirect signature");
        argument[0] = 2; // The signature owns an immutable snapshot.
        auto base = args(11);
        guest_store(base, 64, 1);
        guest_store(base + 8, 32, 0); // Console (X,0,0) form.
        guest_store(base + 96, 64, 0);
        guest_store(base + 104, 32, 0);
        guest_store(base + 160, 64, 0x100000001ull);
        guest_store(base + 168, 32, 1);
        // Only the two live records may paint. Empty records target the
        // background and push the last draw past both batch and page limits.
        auto draw = [&](unsigned at, int left, int right) {
            int32_t scissor[] = {left, 2, right, 5};
            l(22, {1, pointer(scissor)});
            l(59 + offset, {signature, 1, args.object, at, 0, 0});
        };
        draw(160, 1, 3);
        draw(96, 0, 1);
        draw(0, 3, 5);
        for (unsigned i = 0; i < 253; ++i) {
            draw(96, 0, 1);
        }
        draw(160, 5, 7);
        check(!GuestObject{root.host, signature}(2), "release mesh signature");
    }
    check(!GuestObject{root.host, pipeline}(2), "release recorded mesh pipeline");
}
struct LoopSamples {
    std::vector<uint8_t> pixels;
    void bindMips(GuestObject root, uint64_t at) {
        // Both views name one backing. The coarse binding must not prevent
        // the finer binding later in the same list from faulting in mip zero.
        xbox::ResourceDesc image{3, 0, 256, 256, 1, 9, 28, 1, 0, 261, 0};
        xbox::TextureLayout layout{};
        check(xbox::textureLayout(image, layout) && layout.residentMips(2).bytes < layout.size,
              "separate coarse mip prefix");
        pixels.resize(layout.size, 0xff);
        xbox::TextureAddress addr(image, layout, 0, 0);
        uint32_t tint[] = {0xff0000fe, 0xfffe0000};
        for (unsigned y = 0; y < addr.height; ++y) {
            for (unsigned x = 0; x < addr.width; ++x) {
                std::memcpy(pixels.data() + addr.offset(x, y, 0), &tint[x / 128], 4);
            }
        }
        uint32_t srv[16] = {28, 4, 5768, 0, 2, 1};
        auto base = pointer(pixels.data());
        std::memcpy(srv + 10, &base, 8);
        root(70, {pointer(&image), pointer(srv), at});
        srv[4] = 0;
        root(70, {pointer(&image), pointer(srv), at + 32});
    }
    std::array<std::array<uint64_t, 4>, 5> table{};
    // Pair zero is intentionally invalid. Both arrays must start at one.
    std::array<uint32_t, 12> indices{1, 3, 99, 99, 0, 0, 1, 1, 0, 0x3f800000, 0, 0x3f800000};
    void bindBounds(GuestObject root) {
        uint64_t first[] = {pointer(indices.data()), sizeof(indices)};
        uint64_t empty[] = {pointer(indices.data() + 2), 8}; // first == end == 99
        uint64_t nullConstant[] = {0, 256};
        uint32_t srv[] = {39, 1, 5768, 0, 0, 0, 8, 0, 1, 0};
        uint32_t uav[] = {39, 1, 0, 0, 8, 0, 0, 0, 1, 0};
        root(17, {pointer(first), pointer(table[0].data())});
        root(17, {pointer(empty), pointer(table[1].data())});
        // Both CPU index evaluation and GPU loads see [0,0) on null views.
        root(17, {pointer(nullConstant), pointer(table[2].data())});
        root(18, {0, pointer(srv), pointer(table[3].data())});
        root(19, {0, 0, pointer(uav), pointer(table[4].data())});
    }
    std::array<uint64_t, 4> atomicView{};
    uint64_t atomicTarget = 0;
    void recordByteOr(GuestObject root, GuestObject l, auto src, auto dst) {
        uint32_t heap[] = {1, 0, 0, 1, 1};
        xbox::ResourceDesc desc{3, 0, 8, 8, 1, 1, 62, 1, 0, 0, 4};
        uint64_t texture = 0;
        check(!root(27, {pointer(heap), 0, pointer(&desc), 0, 0, pointer(&resourceId),
                         pointer(&texture)}),
              "byte mask target");
        uint32_t uav[10] = {62, 4}, initial[4] = {128};
        root(19, {texture, 0, pointer(uav), pointer(atomicView.data())});
        l(53, {0, pointer(atomicView.data()), texture, pointer(initial), 0, 0});
        auto pipeline = testRasterPipeline(root, 13);
        l(25, {pipeline.object});
        l(36, {0, pointer(atomicView.data())});
        l(12, {3, 1, 0, 0});
        src.obj = texture;
        dst.footprint = {16384, 62, 8, 8, 1, 256};
        l(16, {pointer(&dst), 0, 0, 0, pointer(&src), 0});
        atomicTarget = texture;
        check(!pipeline(2), "release byte mask pipeline");
    }
    static void verifyByteOr(const uint8_t* result) {
        for (size_t y = 0; y < 8; ++y) {
            for (size_t x = 0; x < 8; ++x) {
                auto byte = result[256 * y + x];
                if (byte != (x || y ? 0x80 : 0x83)) {
                    std::fprintf(stderr, "byte OR (%zu,%zu) got %02x, first pair %02x %02x\n", x, y,
                                 byte, result[0], result[1]);
                    check(false, "byte atomic OR readback");
                }
            }
        }
    }
    void record(GuestObject root, GuestObject l, uint64_t handle, const auto& source, auto dest) {
        auto pipeline = testRasterPipeline(root, 8);
        auto sampler = testSamplerHeap(root, l, 2);
        constexpr GuestIid iid{0x4f49616c8efb471d, 0x51fa63b77b12f790};
        uint64_t heaps[] = {0, sampler.object}, desc[] = {2ull << 32, 1, 0, 0};
        check(!root(14, {pointer(desc), pointer(&iid), pointer(heaps)}), "loop resource heap");
        GuestObject views{root.host, heaps[0]};
        bindMips(root, views(9));
        bindBounds(root);
        l(32, {2, pointer(heaps)});
        l(25, {pipeline.object});
        // Force a visible distinction between an empty draw and an empty loop.
        float blue[] = {0, 0, 1, 1};
        int32_t scissor[] = {1, 2, 7, 5};
        for (size_t i = 0; i < table.size(); ++i) {
            if (i) {
                l(52, {handle, pointer(blue), 1, pointer(scissor)});
            }
            l(36, {0, pointer(table[i].data())});
            l(12, {3, 1, 0, 0});
            dest.footprint.offset = 2048 * (i + 1);
            l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
        }
        auto indexed = testRasterPipeline(root, 9);
        l(25, {indexed.object});
        l(36, {0, pointer(table[0].data())});
        l(12, {3, 1, 0, 0});
        dest.footprint.offset = 14336;
        l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
        check(!indexed(2), "release indexed CBV pipeline");
        check(!sampler(2) && !views(2) && !pipeline(2), "release recorded loop resources");
    }
    void verify(const uint32_t* out, bool masked, bool mesh) {
        verifyRectangle(out + 512, 0xff7f007f, masked);
        for (size_t i = 1; i < table.size(); ++i) {
            verifyRectangle(out + 512 * (i + 1), 0, masked, 0xffff0000);
        }
        if (mesh) {
            verifyRectangle(out + 3072, 0xff0000ff, masked);
        }
        verifyRectangle(out + 3584, 0xff00ff00, masked);
        verifyByteOr(reinterpret_cast<const uint8_t*>(out + 4096));
    }
};
void testPresentQueue(GuestObject root, GuestObject queue, unsigned offset, uint64_t texture) {
    struct Plane {
        uint64_t token, count, resources, padding[5];
    };
    uint64_t resources[]{texture, texture};
    Plane planes[] = {
        {11, 2, pointer(resources), {}}, {11, 1, pointer(resources), {}}, {11, 1, 0, {}}};
    auto [presents, draws, before] = queue.host.drawn();
    check(draws && !queue(30 + offset, {3, pointer(planes), 0}), "present valid plane prefix");
    resources[1] = 0;
    check(!queue(30 + offset, {1, pointer(planes), 0}), "invalid secondary plane resource");
    // A valid but never drawn base plane is different from an invalid resource.
    // Its missing host backing must not suppress the rendered overlay.
    uint64_t empty = 0;
    uint32_t heap[] = {1, 0, 0, 1, 1};
    xbox::ResourceDesc desc{3, 0, 8, 8, 1, 1, 28, 1, 0, 0, 1};
    check(
        !root(27, {pointer(heap), 0, pointer(&desc), 0, 0, pointer(&resourceId), pointer(&empty)}),
        "untouched present target");
    planes[0] = {12, 1, pointer(&empty), {}};
    planes[1] = {12, 1, pointer(resources), {}};
    check(!queue(30 + offset, {2, pointer(planes), 0}), "present overlay without base");
    check(!GuestObject{root.host, empty}(2), "release untouched present target");
    auto [updated, recorded, submitted] = queue.host.drawn();
    check(updated == presents + 3 && recorded == draws && submitted - before <= 2,
          "PresentX counters with tracing off");
}
void testRectangle(GuestObject root, GuestObject queue, GuestObject fence, unsigned n,
                   unsigned sampled, uint64_t cbv = 0) {
    auto dst = testBuffer(root, 3, sampled == 7 ? 18432 : 2048), vertices = testBuffer(root, 2),
         pipeline = testRasterPipeline(root, sampled);
    uint64_t texture = 0, allocator = 0, list = 0;
    uint32_t heap[] = {1, 0, 0, 1, 1};
    xbox::ResourceDesc desc{3, 0, 8, 8, 1, 1, 28, 1, 0, 0, 1};
    check(!root(27,
                {pointer(heap), 0, pointer(&desc), 0, 0, pointer(&resourceId), pointer(&texture)}),
          "draw target");
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "draw list");
    GuestObject l{root.host, list}, a{root.host, allocator}, t{root.host, texture};
    uint64_t view[16]{}, handle = pointer(view);
    uint32_t rtv[] = {28, 4, 0, 0, 0, 0};
    root(20, {texture, pointer(rtv), handle});
    float black[4]{}, viewport[] = {0, 0, 8, 8, 0, 1};
    int32_t scissor[] = {1, 2, 7, 5};
    l(52, {handle, pointer(black), 0, 0});
    l(50, {1, pointer(&handle), 0, 0});
    l(25, {pipeline.object});
    l(20, {17});
    l(21, {1, pointer(viewport)});
    l(22, {1, pointer(scissor)});
    constexpr uint32_t color = 0xff4a23bb;
    struct Vertex {
        float x, y, z;
        uint32_t rgba;
    };
    Vertex data[] = {{1, 1, 0, color}, {-1, 1, 0, color}, {-1, -1, 0, color}};
    uint64_t buffer[] = {vertices(11) + 32, sizeof(data) | (16ull << 32)};
    std::memcpy(reinterpret_cast<void*>(buffer[0]), data, sizeof(data));
    l(48, {0, 1, pointer(buffer)});
    std::vector<uint8_t> pixels;
    uint64_t table[4]{};
    auto sampler = bindSamples(root, l, sampled, n != 0, pixels, table, cbv);
    if (n) {
        l(142, {0x0001000000000001ull}); // samples 0 and 3 of every pixel quad
    }
    submitRectangle(root, l, vertices, n, sampled);
    struct Location {
        uint64_t obj, type;
        xbox::PlacedFootprint footprint;
    };
    Location source{texture, 0, {0}}, dest{dst.object, 1, {0, 28, 8, 8, 1, 256}};
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
    LoopSamples loops;
    const bool mesh = sampled == 7 && xbox::defaultDeviceSupportsMesh();
    if (sampled == 7) {
        loops.record(root, l, handle, source, dest);
        loops.recordByteOr(root, l, source, dest);
    }
    if (mesh) {
        l(52, {handle, pointer(black), 0, 0});
        meshRectangle(root, l, vertices, n);
        dest.footprint.offset = 12288;
        l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
    }
    check(!l(9), "draw recorded");
    queue(10, {1, pointer(&list)});
    uint64_t done = sampled ? 49 + sampled : 45;
    if (sampled >= 10) {
        done = std::max<uint64_t>(52 + sampled, fence(8) + 1);
    }
    check(!queue(14 + n, {fence.object, done}) && !fence(9, {done, 0}), "draw fence");
    auto out = reinterpret_cast<uint32_t*>(dst(11));
    constexpr uint32_t colors[] = {color,      0xff7f007f, 0xff0000fe, 0xff4000be, 0xff0000fe,
                                   0xff0000fe, 0xffffffff, 0xffffffff, 0,          0,
                                   0xffffffff, 0xffffffff, 0xff00ff00, 0,          0xff00ff00};
    uint32_t expected = colors[sampled];
    if (sampler.object) {
        check(!sampler(2), "sampler lifetime");
    }
    auto* mask = std::getenv("MARTINI_SAMPLE_MASK");
    bool masked = n && mask && std::string_view(mask) == "1";
    verifyRectangle(out, expected, masked);
    if (sampled == 7) {
        loops.verify(out, masked, mesh);
        check(!GuestObject{root.host, loops.atomicTarget}(2), "release byte mask");
    }
    if (!sampled) {
        testPresentQueue(root, queue, n, texture);
    }
    check(!l(2) && !a(2) && !t(2) && !dst(2) && !vertices(2) && !pipeline(2), "raster lifetime");
}
void testClearValues() {
    using xbox::clearByte;
    using xbox::ClearColor;
    using xbox::clearColorBits;
    using xbox::ClearWords;
    auto color = [](unsigned f, ClearWords v) { return clearColorBits(f, v, false).value(); };
    check(color(42, {0x1000001, 9, 9, 9}) == ClearColor{16777217, 0, 0, 0}, "R32 precision");
    check(color(43, {0xf0000001})[0] == -268435455, "signed clear");
    check(color(32, {0x17f, 0x180, 0x1ff, 0x100}) == ClearColor{127, -128, -1, 0},
          "signed channels");
    check(color(25, {0x7ff, 3, 0x400, 7}) == ClearColor{1023, 3, 0, 3}, "10:10:10:2 clear");
    check(color(87, {0x33, 0x1ff, 0, 0x100}) == ClearColor{.2, 1, 0, 0}, "BGRA channels");
    check(color(31, {127, 129, 255, 128}) == ClearColor{1, -1, -1. / 127, -1}, "snorm");
    check(color(10, {0x3c00, 0xc000, 1, 0x7c00}) == ClearColor{1, -2, 0x1p-24, INFINITY},
          "half channels");
    for (auto f : {29, 91, 65, 86, 115}) {
        check(color(f, {~0u, 0, ~0u, ~0u}) == ClearColor{1, 0, 1, 1} &&
                  !clearColorBits(f, {255}, false),
              "binary unorm");
    }
    for (auto f : {26, 67, 40, 71}) {
        check(!clearColorBits(f, {}, false), "unsupported channel format");
    }
    check(clearByte(30, {0x1ab, 0xab, 0x2ab, 0xab}, false) == 171 &&
              !clearByte(30, {171, 171, 171, 172}, false),
          "typed buffer packing");
    check(clearByte(42, {0x80000000, 9}, true) == 0 && !clearByte(42, {0x3f800000}, true),
          "float to integer");
    check(clearByte(6, {0x05050505, 0x05050505, 0x05050505, 7}, false) == 5, "three-channel fill");
    check(clearByte(12, {0x404, 0x10404, 0x404, 0x404}, false) == 4, "half-width fill");
    check(clearByte(0, {0xabababab, 1, 2, 3}, false) == 171 && !clearByte(0, {171}, false),
          "raw buffer fill");
}
void testAttachments() {
    xbox::Attachment a;
    xbox::ResourceDesc desc{3, 0, 20, 6, 5, 3, 28, 1, 0, 0, 1};
    xbox::TargetRecord r{0x56545276, 0, nullptr, {29, 5, 1, 1, UINT32_MAX, 0}};
    check(a.describe(r, desc) && !a.level && !a.first && a.count == 1 && a.format == 28,
          "default attachment is base slice");
    r.specified = 1;
    check(a.describe(r, desc) && a.level == 1 && a.first == 1 && a.count == 4 && a.format == 29,
          "layered sRGB view");
    r.words[0] = 30;
    check(a.describe(r, desc) && a.format == 30, "typed family cast");
    r.words[0] = 42;
    check(a.describe(r, desc) && a.format == 28, "unrelated format uses resource");
    r.words[5] = 1;
    check(!a.describe(r, desc), "color plane one");
    r.words[5] = 0;
    r.words[4] = 5;
    check(!a.describe(r, desc), "overlong layer span");
    desc.flags = 2;
    desc.format = 39;
    r = {0x56534476, 1, nullptr, {40, 4, 0, 2, 2, UINT32_MAX}};
    check(a.describe(r, desc) && a.level == 2 && a.first == 2 && a.count == 3 && a.format == 40,
          "typeless depth array");
    r.words[0] = 55;
    check(!a.describe(r, desc), "incompatible depth view");
    check(xbox::imageViewFormat(desc, 41, true) == 40 &&
              xbox::imageViewFormat(desc, 41, false) == 40 &&
              !xbox::imageViewFormat(desc, 56, true),
          "Depth32 SRV");
    desc.format = 53;
    check(xbox::imageViewFormat(desc, 56, true) == 55 &&
              xbox::imageViewFormat(desc, 56, false) == 55,
          "Depth16 SRV");
    desc.format = 118;
    check(xbox::imageViewFormat(desc, 119, true) == 118 &&
              xbox::imageViewFormat(desc, 120, false) == 120 &&
              !xbox::imageViewFormat(desc, 120, true),
          "depth/stencil SRV planes");
}
void verifyClear(const unsigned char* out) {
    constexpr unsigned char expected[]{255, 0, 128, 255};
    constexpr unsigned char resolved[] = {4, 73, 246, 255}, cleared[] = {0, 0, 128, 255};
    for (size_t i = 0; i < 2048; ++i) {
        uint8_t want = 0xa5;
        if (i < 1576 && i % 256 < 40) {
            want = (i < 768 ? expected : i < 1536 ? resolved : cleared)[i % 4];
        }
        if (i >= 1920 && i < 1936) {
            want = 0x12;
        }
        check(out[i] == want, "clear values, resolve and readback padding");
    }
}
GuestObject stagedLayers(GuestObject root, GuestObject l, GuestObject dst) {
    xbox::ResourceDesc desc{3, 0, 20, 6, 3, 2, 28, 1, 0, 0, 4};
    uint32_t heap[] = {1, 0, 0, 1, 1};
    uint64_t texture = 0;
    check(!root(27,
                {pointer(heap), 0, pointer(&desc), 0, 0, pointer(&resourceId), pointer(&texture)}),
          "UAV-only texture");
    uint32_t uav[10] = {28, 5, 1, 1, UINT32_MAX};
    uint64_t handle[4]{};
    uint32_t color[] = {19, 93, 252, 131};
    root(19, {texture, 0, pointer(uav), pointer(handle)});
    l(53, {0, pointer(handle), texture, pointer(color), 0, 0});
    xbox::TargetRect rects[] = {{-2, 1, 3, 7}, {7, -5, 20, 1}, {5, 2, 4, 0}};
    uint32_t cover[] = {37, 45, 91, 16};
    l(53, {0, pointer(handle), texture, pointer(cover), 3, pointer(rects)});
    for (unsigned layer = 1; layer < 3; layer++) {
        struct Location {
            uint64_t object, type;
            xbox::PlacedFootprint footprint;
        };
        Location source{texture, 0, {layer * 2 + 1}},
            dest{dst.object, 1, {2048 + 768ull * (layer - 1), 28, 10, 3, 1, 256}};
        l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
    }
    return {root.host, texture};
}
void verifyRegions(const uint8_t* out) {
    constexpr unsigned char tintBytes[] = {19, 93, 252, 131}, cover[] = {37, 45, 91, 16};
    for (unsigned i = 2048; i < 3584; i++) {
        unsigned x = i % 256 / 4, y = (i - 2048) / 256 % 3;
        auto bytes = ((x < 3 && y >= 1) || (x >= 7 && !y)) ? cover : tintBytes;
        check(out[i] == (x < 10 ? bytes[i % 4] : 0xa5), "staged clipped clear layers");
    }
}
void testClear(GuestObject root, GuestObject queue, GuestObject fence, unsigned n) {
    auto dst = testBuffer(root, 3, 3584);
    uint64_t texture = 0, allocator = 0, list = 0;
    uint32_t heap[] = {1, 0, 0, 1, 1};
    xbox::ResourceDesc desc{3, 0, 20, 6, 2, 2, 28, 1, 0, 0, 5};
    check(!root(27,
                {pointer(heap), 0, pointer(&desc), 0, 0, pointer(&resourceId), pointer(&texture)}),
          "render texture allocation");
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "clear list creation");
    GuestObject l{root.host, list}, a{root.host, allocator}, t{root.host, texture};
    uint32_t rtv[]{28, 5, 1, 0, UINT32_MAX, 0};
    uint64_t view[16]{};
    root(20, {texture, pointer(rtv), pointer(view)});
    float tint[]{1, 0, 0.5f, 1};
    l(52, {pointer(view), pointer(tint), 0, 0});
    auto* out = reinterpret_cast<unsigned char*>(dst(11));
    std::memset(out, 0xa5, 3584);
    auto staged = stagedLayers(root, l, dst);
    struct Location {
        uint64_t obj, type;
        xbox::PlacedFootprint footprint;
    };
    Location source{texture, 0, {3}}, dest{dst.object, 1, {0, 28, 10, 3, 1, 256}};
    // Refused or empty texture copies cannot discard the valid clear and readback.
    uint32_t empty[] = {4, 0, 0, 4, 3, 1}, reversed[] = {7, 0, 0, 6, 3, 1};
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), pointer(empty)});
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), pointer(reversed)});
    l(16, {pointer(&dest), 3, 0, 0, pointer(&source), 0});
    l(19, {texture, 1, texture, 4, 28});
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
    uint32_t uav[10] = {28, 5, 1, 1, 1};
    root(19, {texture, 0, pointer(uav), pointer(view)});
    uint32_t bits[] = {4, 73, 246, 255};
    l(53, {0, pointer(view), texture, pointer(bits), 0, 0});
    l(19, {texture, 1, texture, 3, 28});
    tint[0] = 0.f;
    l(54, {0, pointer(view), texture, pointer(tint), 0, 0});
    source.footprint.offset = 1;
    dest.footprint.offset = 768;
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
    source.footprint.offset = 3;
    dest.footprint.offset = 1536;
    uint32_t region[] = {0, 0, 0, 10, 1, 1};
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), pointer(region)});
    uint32_t raw[10] = {39, 1, 480, 0, 4, 0, 0, 0, 1};
    root(19, {dst.object, 0, pointer(raw), pointer(view)});
    bits[0] = 0x12121212u;
    l(53, {0, pointer(view), dst.object, pointer(bits), 0, 0});
    check(!l(9), "clear and readback recorded");
    queue(10, {1, pointer(&list)});
    check(!queue(14 + n, {fence.object, 44}) && !fence(9, {44, 0}), "clear and readback fence");
    verifyClear(out);
    verifyRegions(out);
    check(!staged(2), "release staged texture");
    check(!l(2) && !a(2) && !t(2) && !dst(2), "clear resource lifetime");
}
GuestObject testComputePipeline(GuestObject device) {
    constexpr GuestIid pipelineId{0x4c6ff624765a30f3, 0x45246248e9ac28a8};
    uint32_t registers[] = {0, 0, 0, 8 | (8 << 16), 1 | (16 << 16), 3, 6 | (1 << 11)};
    // Copy RGB from the tiled image. Source alpha from s2, a root constant,
    // so descriptor reads alone cannot produce a passing readback.
    uint32_t code[] = {0xf40c0200, 0xfa000000, 0xf40c0400, 0xfa000020, 0xf0001f08,
                       0x00020200, 0x7e0a0202, 0xf0201f08, 0x00040200, 0xbf810000};
    uint32_t metadata[30] = {0, 0,      std::size(code), 0, 0, 0, 0x41, 0x300, 0, 0,    0, 8, 0,
                             0, 0x41,   0x303,           8, 0, 0, 8,    0,     0, 0x41, 2, 0, 0,
                             0, 0x10201};
    std::array<uint64_t, 9> pieces{0,
                                   pointer(registers),
                                   sizeof(registers),
                                   pointer(metadata),
                                   sizeof(metadata),
                                   pointer(code),
                                   sizeof(code),
                                   pointer(metadata),
                                   sizeof(metadata)};
    uint64_t pipeline = 0;
    check(!device(67, {pointer(&pieces), pointer(&pipelineId), pointer(&pipeline)}) && pipeline,
          "compute image pipeline");
    return {device.host, pipeline};
}
void signatureLifetime(GuestObject root, const GuestIid& iid) {
    uint64_t object = 0;
    uint64_t desc[] = {16 | (1ull << 32), 0, 0};
    auto create = [&](uint64_t id, uint64_t out) { return root(41, {pointer(desc), 0, id, out}); };
    check(root(41, {0, 0, pointer(&iid), pointer(&object)}) == 0x80070057 &&
              create(pointer(&iid), pointer(&object)) == 0x80070057,
          "null command signature arguments");
    desc[0] = 16;
    check(create(pointer(&iid), 0) == 1, "command signature probe");
    object = UINT64_MAX;
    check(create(0, pointer(&object)) == 0x80004002 && !object, "signature null interface");
    check(!create(pointer(&iid), pointer(&object)) && object, "empty signature");
    GuestObject sig{root.host, object};
    GuestIid ids[] = {iid,
                      {0x4835126863ee58fb, 0xd6f062ce08f0da86},
                      {0x4140a00c905db94b, 0x57a39eca642bf59d},
                      {0x4e957966c4fec28f, 0xb8c356cb31f4949f}};
    uint64_t acquired = 0;
    for (auto& id : ids) {
        check(!sig(0, {pointer(&id), pointer(&acquired)}) && acquired == object,
              "signature pageable interface");
    }
    GuestIid bad{};
    check(sig(0, {pointer(&bad), pointer(&acquired)}) == 0x80004002 && !acquired &&
              sig(0, {0, pointer(&acquired)}) == 0x80004002 && !acquired &&
              sig(0, {pointer(&iid), 0}) == 0x80004003,
          "signature query errors");
    check(sig(1) == 6, "signature acquired reference count");
    for (unsigned left = 6; left; --left) {
        check(sig(2) == left - 1, "signature release");
    }
}
void dispatchRecords(GuestObject root, GuestObject list, GuestObject args, unsigned n) {
    constexpr GuestIid iid{0x4f0aec80c36a797c, 0xd1825047b2a78589};
    signatureLifetime(root, iid);
    uint32_t argument[4] = {105, 0x8000, 60000, 0};
    struct {
        uint32_t stride, count;
        uint64_t args, nodes;
    } desc{16, 1, pointer(argument), 0};
    uint64_t sig = 0;
    check(!root(41, {pointer(&desc), 0, pointer(&iid), pointer(&sig)}) && sig,
          "indirect dispatch signature");
    argument[1] = 0x20; // Modifying the original memory must not change the command.
    auto buffer = args(11);
    guest_store(buffer + 4, 32, 1);
    guest_store(buffer + 32, 64, 0x100000001ull);
    guest_store(buffer + 40, 32, 1);
    // Alpha zero would overwrite the preceding draw if the GPU ignored a zero count.
    list(59 + n, {sig, 1, args.object, 32, args.object, 4});
    list(37, {1, 0, 0});
    list(59 + n, {sig, 1, args.object, 32, args.object, 8});
    if (n) {
        // The first submission has an entirely empty run. On replay its
        // last dispatch becomes live and must replace alpha with zero.
        check(!list(26, {1, pointer(argument)}), "dispatch argument barrier");
        for (auto offset : {64, 96}) {
            guest_store(buffer + offset, 64, 1ull << 32);
            guest_store(buffer + offset + 8, 32, 1);
        }
        for (unsigned i = 0; i < 128; ++i) {
            list(59 + n, {sig, 1, args.object, 64, 0, 0});
        }
        list(59 + n, {sig, 1, args.object, 96, 0, 0});
    }
    check(!GuestObject{root.host, sig}(2), "recorded signature released");
}
void testDispatch(GuestObject root, GuestObject queue, GuestObject fence, unsigned n) {
    auto dst = testBuffer(root, 3, 2048), pipeline = testComputePipeline(root);
    uint64_t texture = 0, allocator = 0, list = 0;
    uint32_t heap[] = {1, 0, 0, 1, 1};
    xbox::ResourceDesc desc{3, 0, 8, 8, 1, 1, 28, 1, 0, 261, 4};
    check(!root(27,
                {pointer(heap), 0, pointer(&desc), 0, 0, pointer(&resourceId), pointer(&texture)}),
          "compute output");
    check(!root(9, {0, pointer(&allocatorId), pointer(&allocator)}) &&
              !root(12, {1, 0, allocator, 0, pointer(&listId), pointer(&list)}),
          "compute list");
    GuestObject l{root.host, list}, a{root.host, allocator}, t{root.host, texture};
    xbox::TextureLayout layout{};
    check(xbox::textureLayout(desc, layout), "compute layout");
    xbox::TextureAddress addr(desc, layout, 0, 0);
    std::vector<uint8_t> in(layout.size);
    auto color = [](unsigned x, unsigned y) { return 0x7f0080a0u | (x << 16) | (y << 8); };
    for (unsigned y = 0; y < 8; y++) {
        for (unsigned x = 0; x < 8; x++) {
            uint32_t pixel = color(x, y);
            std::memcpy(in.data() + addr.offset(x, y, 0), &pixel, 4);
        }
    }
    uint32_t srv[16] = {28, 4, 5768, 0, 0, 1};
    uint32_t uav[10] = {28, 4};
    auto address = pointer(in.data());
    std::memcpy(srv + 10, &address, 8);
    uint64_t table[8]{};
    // The same image_load may target an SRV or a read-only use of a UAV.
    if (n) {
        srv[2] = 0;
    }
    root(n ? 71 : 70, {pointer(&desc), pointer(srv), pointer(table)});
    root(19, {texture, 0, pointer(uav), pointer(table + 4)});
    l(25, {pipeline.object});
    l(35, {0, pointer(table)});
    l(37, {1, 0x3f800000, 0});
    auto arguments = testBuffer(root, 2);
    dispatchRecords(root, l, arguments, n);

    struct Location {
        uint64_t obj, type;
        xbox::PlacedFootprint footprint;
    };
    Location source{texture, 0, {0}}, dest{dst.object, 1, {0, 28, 8, 8, 1, 256}};
    l(16, {pointer(&dest), 0, 0, 0, pointer(&source), 0});
    check(!l(9), "compute recorded");
    queue(10, {1, pointer(&list)});
    check(!queue(14 + n, {fence.object, 48}) && !fence(9, {48, 0}), "compute fence");
    auto* out = reinterpret_cast<uint32_t*>(dst(11));
    for (unsigned y = 0; y < 8; y++) {
        for (unsigned x = 0; x < 8; x++) {
            check(out[64 * y + x] == (color(x, y) | 0xff000000u), "tiled compute copy");
        }
    }
    // Reuse the recorded work, replacing its object UAV with a placed view
    // of the same memory. A private duplicate would leave the readback stale.
    std::ranges::fill(in, 0);
    // Select constant one for G. The placed SRV has the mapping after
    // its ResourceDesc, not at word two of the placement itself.
    srv[2] = 4096 | (5 << 3) | (2 << 6) | (3 << 9);
    root(70, {pointer(&desc), pointer(srv), pointer(table)});
    uint32_t placed[16] = {28, 4};
    auto backing = t(11);
    std::memcpy(placed + 10, &backing, 8);
    root(71, {pointer(&desc), pointer(placed), pointer(table + 4)});
    if (n) {
        guest_store(arguments(11) + 96, 32, 1);
    }
    queue(10, {1, pointer(&list)});
    check(!queue(14 + n, {fence.object, 49}) && !fence(9, {49, 0}), "repeat texture fence");
    auto expected = n ? 0x0000ff00u : 0xff00ff00u;
    check(out[0] == expected && out[7 * 64 + 7] == expected,
          "updated CPU texture and component mapping through aliased UAV");
    check(!arguments(2) && !l(2) && !a(2) && !t(2) && !dst(2) && !pipeline(2), "compute lifetime");
}
void testRetainedShaders() {
    DriveRoot scratch;
    xbox::RetainedShaders saved{scratch.dir};
    std::vector<uint8_t> abc{'a', 'b', 'c'};
    const std::string mesh = "6437b3ac38465133", pixel = "0123456789abcdef";
    check(saved.hash(abc) == mesh, "prewarm BLAKE3 name");
    saved.keep(abc);
    saved.keep(abc);
    saved.keep({});
    auto paths = saved.kept();
    check(paths.size() == 1 && saved.read(paths.front()) == abc,
          "retained shader read and deduplication");
    std::ofstream(paths.front(), std::ios::binary) << "ab";
    check(saved.read(paths.front()).empty(), "reject a damaged shader container");
    saved.link({mesh, pixel});
    saved.link({mesh, pixel});
    saved.link({mesh, std::nullopt});
    saved.link({mesh, "broken"});
    using Pair = xbox::RetainedShaders::Pair;
    check(saved.pairs() == std::vector<Pair>{{mesh, std::nullopt}, {mesh, pixel}},
          "linked mesh variants");
}
void testPipelineIdentity() {
    using enum xbox::ShaderStage;
    xbox::ShaderCache cache;
    uint8_t bytes[] = {1, 2, 3}, other[] = {4, 5};
    xbox::Bytecode code{bytes, sizeof(bytes)};
    auto ms = cache.load({mesh, code}), ps = cache.load({pixel, code});
    auto different = cache.load({pixel, {other, sizeof(other)}});
    check(ms != ps && ms == cache.load({mesh, code}) && ms->hash == ps->hash,
          "logical stage and full container identify a shader");
    check(!ms->linkedReady(ps.get()), "cold mesh pair");
    try {
        ms->nativeLinked(ps.get());
        check(false, "malformed mesh link must fail");
    } catch (const shader::Error&) {
        check(ms->linkedReady(ps.get()) && !ms->linkedReady(different.get()) &&
                  !ms->linkedReady(nullptr),
              "mesh refusal is pair-specific");
    }
    xbox::Pipeline pipeline;
    pipeline.guessed = pipeline.hasGraphics = true;
    pipeline.shaders = {cache.load({vertex, code}), ps};
    auto cold = pipeline.coldMeshStages();
    check(cold && cold->translate == pipeline.shaders, "cold guessed vertex and pixel stages");
    for (auto& part : pipeline.shaders) {
        part->warm();
    }
    check(!pipeline.coldMeshStages(), "refused stages do not repeat cold work");
    check(xbox::parseSkipHashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,") ==
              std::vector<std::string>{"0123456789abcdef", "0011223344556677"},
          "only complete skip hashes");
}
void testPipelineStateBytes() {
    std::array<uint8_t, 24 + 24 + 336 + 64 + 8 + 8> stream{};
    uint8_t code[] = {7};
    xbox::Bytecode bytes{code, sizeof(code)};
    stream[0] = 24;
    stream[24] = 2;
    std::memcpy(&stream[8], &bytes, sizeof(bytes));
    std::memcpy(&stream[32], &bytes, sizeof(bytes));
    stream[48] = 8;
    stream[48 + 49] = 17;
    stream[48 + 49 + 7 * 40] = 23;
    stream[384] = 21;
    stream[384 + 22] = 65;
    stream[448] = 14;
    stream[452] = 3;
    stream[456] = 25;
    xbox::PipelineStream parsed(stream);
    check(parsed.codes.size() == 2 && parsed.codes[0].stage == xbox::ShaderStage::mesh &&
              parsed.codes[1].stage == xbox::ShaderStage::pixel && parsed.settings.topology == 3,
          "stream order survives unknown suffix");
    auto plain = xbox::PipelineStream::plainState(stream);
    auto compiled = xbox::PipelineStream::compiledState(stream);
    check(plain.size() == 408 && !plain[49] && !plain[329] && !plain[358] &&
              compiled.size() == 344 && compiled[336] == 14,
          "portable pipeline state padding");
    std::array<xbox::Bytecode, 16> pieces{};
    pieces[11] = pieces[12] = bytes;
    check(xbox::unreadStages(pieces) == std::vector<std::string_view>{"HS", "LS"},
          "unread graphics pieces");
}
std::vector<uint8_t> pipelineComputeCode(bool copy) {
    uint32_t registers[] = {0, 0, 0, 32 | (1 << 16), 1 | (16 << 16), 1, 10};
    uint32_t hash[5]{}, code = 0xbf810000;
    uint32_t metadata[6 + 4 * 8] = {0x403, 0, 1, 0, 0, 0x40};
    if (copy) {
        metadata[6] = metadata[14] = metadata[22] = 0x41;
        metadata[7] = 0x100;
        metadata[11] = 0x1004;
        metadata[15] = 0x103;
        metadata[19] = 0x11204;
        metadata[23] = 2;
        metadata[27] = 0x21404;
    }
    metadata[copy ? 30 : 6] = 0x43;
    auto part = [](const auto& data) {
        return xbox::Bytecode{reinterpret_cast<const uint8_t*>(&data), sizeof(data)};
    };
    return xbox::computeContainer(
        std::array{part(registers), part(hash), part(code), part(metadata)}, {});
}
void testPipelineContainers() {
    using enum xbox::ShaderStage;
    auto before = xbox::heldByKind();
    auto counts = xbox::readBacks();
    DriveRoot scratch;
    auto bytes = pipelineComputeCode(false);
    auto builder = pipelineComputeCode(true);
    xbox::ShaderCache cache;
    cache.files.directory = scratch.dir;
    auto make = [&](xbox::ShaderStage stage, const auto& data) {
        return cache.load({stage, {data.data(), data.size()}});
    };
    auto cs = make(compute, bytes);
    check(!cs->builder && !cs->nativeReady(), "cold compute shader");
    cs->warm();
    check(cs->nativeReady() && !cs->nativeInMemory() && xbox::heldByKind() == before,
          "unwanted prewarm persists only on disk");
    check(cs->native()->source.contains("guest_compute") && cs->nativeInMemory(),
          "cached compute shader translates after release");
    check(cs->nativeThreads()->source.contains("dispatchCount") && cs->threadsReady(),
          "thread-count translation is independent");
    check(xbox::readBacks()[0] > counts[0], "thread-count variant reads disk");
    xbox::Pipeline pipeline;
    pipeline.shaders = {make(compute, builder)};
    check(pipeline.isBuilder() && pipeline.isBuilderCopy() && !make(pixel, builder)->builder,
          "spilled SRV to UAV builder copy is compute only");
    std::ofstream(scratch.dir / "containers" / cs->hash, std::ios::binary) << "bad";
    check(*cs->containerAgain() == bytes && xbox::readBacks()[1] > counts[1],
          "damaged shader cache falls back to unchanged title memory");
    bytes.back() ^= 1;
    check(!cs->forCapture() && xbox::readBacks()[2] > counts[2], "reject changed title memory");
    cs->at.store(16);
    check(!cs->forCapture(), "reject unmapped title memory");
}
void testGraphicsContainers() {
    uint32_t vertex[] = {0x7e0002f2, 0xf80008cf, 0, 0xbf810000};
    uint32_t pixel[] = {0xf800100f, 0x00010100, 0xf8001811, 2, 0xbf810000};
    uint32_t meta[] = {0, 0, 0, 0x40};
    auto part = [](const auto& data) {
        return xbox::Bytecode{reinterpret_cast<const uint8_t*>(&data), sizeof(data)};
    };
    std::array<xbox::Bytecode, 16> pieces{};
    pieces[2] = part(pixel);
    pieces[3] = part(meta);
    check(xbox::GraphicsContainers(pieces, {}).pixel.empty(), "skip vertexless guessed pipeline");
    pieces[4] = part(vertex);
    try {
        xbox::GraphicsContainers invalid(pieces, {});
        check(false, "incomplete vertex pair must fail");
    } catch (const shader::Error& e) {
        check(std::string_view(e.what()).contains("vertex"), "report missing vertex metadata");
    }
    pieces[2] = pieces[3] = {};
    pieces[5] = part(meta);
    xbox::GraphicsContainers depth(pieces, {});
    check(!depth.vertex.empty() && depth.pixel.empty(), "depth-only pipeline keeps vertex");
    DriveRoot scratch;
    xbox::ShaderCache cache;
    cache.files.directory = scratch.dir;
    auto load = [&](xbox::ShaderStage stage, const auto& data) {
        return cache.load({stage, {data.data(), data.size()}}, false);
    };
    auto vs = load(xbox::ShaderStage::vertex, depth.vertex);
    check(vs->native()->source.contains("guest_vertex") && !vs->rectReady(), "depth vertex");
    check(vs->nativeRect()->source.contains("guest_rectangle") && vs->rectReady(),
          "rectangle form");
    auto extra = vs->translate({.step = 2, .first = 1, .extra = 4});
    check(extra->source.contains("out.layer=1u+2u*instanceId") && extra->parameters == 4,
          "instance layer and extra vertex output");
    pieces[2] = part(pixel);
    pieces[3] = part(meta);
    pieces[6] = std::exchange(pieces[4], {});
    pieces[7] = std::exchange(pieces[5], {});
    xbox::GraphicsContainers pair(pieces, {});
    check(pair.vertex == depth.vertex, "fallback graphics slot");
    auto ps = load(xbox::ShaderStage::pixel, pair.pixel);
    check(ps->native()->targets == 3 && !ps->at.load(), "host-built two-target pixel shader");
    auto integer = ps->translate({.integer = 2});
    check(integer->source.contains("float4 c0") && integer->source.contains("uint4 c1") &&
              integer->source.contains("out.c1[0]=as_type<uint>(") && ps->cached({.integer = 2}),
          "integer export preserves bits after container release");
    auto paired = std::make_shared<shader::MetalProgram>(*ps->native());
    paired->referenceSource = paired->source + "// reference";
    auto specialized = xbox::integerOutputs(paired, 2);
    check(specialized->source == integer->source &&
              specialized->referenceSource == integer->source + "// reference" &&
              paired->referenceSource.contains("float4 c1") && integer->referenceSource.empty(),
          "paired integer exports preserve the reference and the cached original");
    std::array<uint8_t, 4> root{1, 2, 3, 4};
    xbox::GraphicsContainers rooted(pieces, root);
    for (auto* bytes : {&rooted.vertex, &rooted.pixel}) {
        auto container = shader::Container::parse(*bytes);
        auto payload = container.part("ACCC")->data;
        check(std::ranges::equal(payload.last(12).first(4), root) &&
                  !std::memcmp(payload.last(4).data(), "RTS0", 4),
              "graphics root suffix");
    }
}
void testFirstBindBudget() {
    testGraphicsContainers();
    testRetainedShaders();
    testPipelineIdentity();
    testPipelineStateBytes();
    testPipelineContainers();
    using namespace std::chrono_literals;
    xbox::FrameBudget budget;
    check(budget.left(5, 0) == 10s && budget.left(5, 8'000'000'000) == 2s, "time since first bind");
    check(budget.left(5, 11'000'000'000) == 0s && !budget.crashed(), "spent frame");
    check(budget.left(6, 12'000'000'000) == 10s, "next frame budget");
    budget.spend(6, 12'100'000'000);
    check(budget.crashed() && budget.left(6, 12'100'000'001) == 0s, "compiler crash budget");
    check(budget.left(7, 13'000'000'000, 20ms) == 20ms && !budget.crashed(), "compiler recovery");
    xbox::FirstBinds entries;
    entries.parse(" abcdef0123456789 \nabcdef0123456789\nnone\nnot-a-short-hash\n");
    check(entries.size() == 1 && entries.contains("abcdef0123456789"), "first bind parse");
    for (unsigned i = 0; i < 63; ++i) {
        entries.add(std::format("{:016x}", i));
    }
    check(!entries.due(), "only new binds count toward checkpoint");
    entries.add("ffffffffffffffff");
    auto checkpoint = entries.due();
    check(checkpoint && checkpoint->starts_with("abcdef0123456789\n0000000000000000\n") &&
              checkpoint->ends_with("ffffffffffffffff\n") && !entries.due(),
          "first bind checkpoint order");
    for (unsigned i = 63; i < 16384; ++i) {
        entries.add(std::format("{:016x}", i));
    }
    check(entries.size() == 16384 && !entries.add("000000000000ffff"), "bounded first binds");
}
void testPipeline(GuestObject device, uint64_t signature) {
    constexpr GuestIid pipelineId{0x4c6ff624765a30f3, 0x45246248e9ac28a8};
    uint32_t registers[] = {1, 1, 1, 0, 16 << 16, 3}, code = 0xbf810000, metadata[] = {0, 0, 1};
    struct {
        uint64_t root;
        std::array<uint64_t, 8> parts;
    } pieces{signature,
             {pointer(registers), sizeof(registers), pointer(metadata), sizeof(metadata),
              pointer(&code), sizeof(code), pointer(metadata), sizeof(metadata)}};
    uint64_t pipeline = 0;
    auto create = [&] {
        return device(67, {pointer(&pieces), pointer(&pipelineId), pointer(&pipeline)});
    };
    check(!create() && pipeline, "compute pieces");
    std::array<uint32_t, 8> empty{};
    check(std::memcmp(reinterpret_cast<void*>(pipeline + 16), empty.data(), sizeof(empty)) == 0,
          "guest-visible pipeline packet");
    check(!GuestObject{device.host, pipeline}(2), "pipeline release");
    pipeline = 0;
    metadata[2] = 2;
    check(!create() && pipeline, "malformed shader refusal deferred until translation");
    check(!GuestObject{device.host, pipeline}(2), "release deferred compute pipeline");
    GuessGraphics guess(false);
    pipeline = 0;
    uint64_t graphics[33]{};
    check(!device(57, {pointer(graphics), pointer(&pipelineId), pointer(&pipeline)}) && pipeline,
          "graphics inference disabled still hands out an empty pipeline");
    check(!GuestObject{device.host, pipeline}(2), "release empty graphics pipeline");
}
void testSignature(GuestObject device) {
    constexpr GuestIid rootId{0x4ee872dfc54a6b66, 0x149242a146a9e58b},
        readerId{0x46ac3cc834ab647b, 0x46c0455696c01b84};
    uint32_t range[] = {1, 4, 3, 7, 9, 23};
    auto address = pointer(range);
    xbox::RootParameter params[] = {{0, 0, 1, 0, uint32_t(address), uint32_t(address >> 32), 5},
                                    {1, 0, 8, 7, 3, 0, 1}};
    xbox::VersionedRoot desc{2, {2, params, 0, nullptr, 0xcf000012}};
    uint64_t blob = 0, errors = 1, reader = 0, signature = 0;
    auto call = [&](size_t index, std::array<uint64_t, 4> args) {
        return device.host.invoke(imports[index].rva, args).value().r[0];
    };
    check(!call(4, {pointer(&desc), pointer(&blob), pointer(&errors)}) && blob && !errors,
          "root serialize");
    GuestObject data{device.host, blob};
    auto bytes = data(3), length = data(4);
    check(call(5, {bytes, length - 1, pointer(&readerId), pointer(&reader)}) == 0x80070057 &&
              !reader,
          "truncated root");
    check(!call(5, {bytes, length, pointer(&readerId), pointer(&reader)}) && reader, "root read");
    GuestObject object{device.host, reader};
    const auto& result = *reinterpret_cast<const xbox::RootDesc*>(object(3));
    check(result.flags == 0x12 && result.count == 2 && result.parameters[1] == params[1],
          "root flags and constants");
    auto* out =
        reinterpret_cast<const uint32_t*>(guest_load(pointer(&result.parameters[0][4]), 64));
    check(out && out[4] == 23 && out[3] == 7 && out[2] == 3, "root table version conversion");
    check(!device(16, {0, bytes, length, pointer(&rootId), pointer(&signature)}) && signature,
          "create root");
    check(!object(2) && !data(2), "root blob and reader lifetime");
    testPipeline(device, signature);
    check(!GuestObject{device.host, signature}(2), "root release");
}
void testPageMapping(GuestObject queue, GuestObject fence, unsigned offset) {
    constexpr uint64_t page = 65536;
    auto reserve = [&](uint64_t pages) {
        return queue.host
            .invoke(imports[6].rva, std::array<uint64_t, 4>{0, page * pages, 0x3000, 4})
            .value()
            .r[0];
    };
    auto pool = reserve(2), dest = reserve(6);
    check(pool && dest, "tile reservations");
    guest_store(pool, 32, 12);
    guest_store(pool + page, 32, 18);
    guest_store(dest + 4 * page, 32, 8);
    uint32_t ranges[] = {0, 0, 2, 1, 1, 2, 3, 0, 1, 2, 0, 1};
    uint64_t batch[] = {dest, 4, pointer(ranges)};
    auto submit = [&](uint32_t count) {
        return queue(29 + offset, {1, pointer(batch), pool, count, 0});
    };
    check(queue(29 + offset, {1, 0, pool, 2, 0}) == 0x80070057, "missing page batches");
    check(!submit(1) && !guest_load(dest, 32), "out-of-pool ranges do not map");
    check(!queue(15 + offset, {fence.object, 46}) && !submit(2), "queue mapping");
    check(guest_load(dest, 32) == 12, "pool alias visible before queued wait completes");
    check(!fence(10, {46}) && !queue(14 + offset, {fence.object, 47}) && !fence(9, {47, 0}),
          "mapping fence");
    check(guest_load(dest, 32) == 12 && guest_load(dest + page, 32) == 18 &&
              guest_load(dest + 4 * page, 32) == 8,
          "sequential and preserved pages");
    guest_store(dest + 3 * page, 32, 24);
    check(guest_load(dest + 2 * page, 32) == 24 && guest_load(pool + page, 32) == 24,
          "shared page alias");
}
void testSplitRootBuffers(GuestObject root, GuestObject queue, GuestObject fence, unsigned offset) {
    auto& host = root.host;
    auto call = [&](unsigned i, std::array<uint64_t, 5> args) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    constexpr uint64_t page = 65536;
    uint64_t count = 3, ids[3]{};
    check(call(7, {0, pointer(&count), pointer(ids)}), "allocate CBV pages");
    std::swap(ids[0], ids[2]);
    auto base = call(9, {0, 2 * page, 0x20402000, 3, 4});
    check(base && call(8, {base, 2, pointer(ids)}) == base, "map reversed CBV pages");
    auto split = base + page;
    auto mapping = host.gpuMappingAt(split - 256);
    check(mapping && mapping->size == 256 && host.gpuMappingAt(split), "split CBV mapping");
    auto draw = [&] {
        guest_store(split, 64, 0x3f80000000000000ull);
        guest_store(split + 8, 64, 0x3f80000000000000ull);
        testRectangle(root, queue, fence, offset, 12, split - 256);
    };
    draw();
    draw(); // Warm the same stitched physical range on another submission.
    guest_store(split, 64, 0);
    check(call(8, {split, 1, pointer(ids + 2)}) == split, "remap CBV tail");
    draw(); // The old tail now contains zero and must not be used.
    testRectangle(root, queue, fence, offset, 14, split - 256);
}
void testStoppedFence(GuestObject queue, GuestObject fence, unsigned offset) {
    auto& host = fence.host;
    auto before = fence(8);
    check(!queue(15 + offset, {fence.object, before + 100}), "queue blocked on unsubmitted signal");
    std::jthread interrupt([&host] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        host.stopThreads();
    });
    check(fence(9, {before + 100, 0}) == 0x887a0005, "interrupted CPU fence wait");
    interrupt.join();
    check(fence(8) == before, "shutdown never completes guest work");
}
void testConsoleQueue(GuestObject root, uint64_t iid, unsigned offset) {
    uint32_t desc[] = {2, 4, 1, 0};
    uint64_t object = 0;
    check(root(48, {0, iid, pointer(&object)}) == 0x80070057 &&
              !root(48, {pointer(desc), iid, pointer(&object)}) && object,
          "console compute queue creation");
    GuestObject queue{root.host, object};
    uint32_t result[4] = {};
    queue(26 + offset, {pointer(result)});
    check(guest_load(object + 16, 32) == 2 && result[0] == 2 && !result[1] && result[2] == 4 &&
              result[3] == 1,
          "queue layout and console description");
    queue(10, {1, 0});
    queue(33 + offset, {1, 0, 0, 0});
    check(!queue(30 + offset, {0, 0, 0}) && !queue(30 + offset, {1, 1, 0}),
          "empty and unreadable present planes");
    check(!queue(2), "release console queue");
}
void testQueueClock(GuestObject queue, unsigned offset) {
    uint64_t frequency = 0, cpu = 0, gpu = 0;
    check(!queue(16 + offset, {pointer(&frequency)}) && frequency == 100'000'000,
          "GPU timestamp frequency");
    check(!queue(17 + offset, {pointer(&gpu), pointer(&cpu)}) && cpu && gpu == cpu / 10,
          "calibration uses one guest clock sample");
    check(queue(16 + offset, {0}) == 0x80070057 &&
              queue(17 + offset, {pointer(&gpu), 0}) == 0x80070057,
          "invalid calibration pointers");
}
void testMetalQueue(bool newer) {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"d3d12_xs.dll", "D3D12XboxCreateDevice", 0x2100},
                    {"kernel32.dll", "CreateEventW", 0x2108},
                    {"kernel32.dll", "WaitForSingleObject", 0x2110},
                    {"kernel32.dll", "CloseHandle", 0x2118},
                    {"d3d12_xs.dll", "D3D12SerializeVersionedRootSignature", 0x2120},
                    {"d3d12_xs.dll", "D3D12CreateRootSignatureDeserializer", 0x2128},
                    {"kernel32.dll", "VirtualAlloc", 0x2130},
                    {"xmem.dll", "XMemAllocatePhysicalPages", 0x2138},
                    {"xmem.dll", "XMemMapPhysicalPages", 0x2140},
                    {"xmem.dll", "XMemVirtualAlloc", 0x2148}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 10, "graphics imports");
    auto ptr = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    auto call = [&](unsigned index, std::array<uint64_t, 4> args) {
        return host.invoke(imports[index].rva, args).value().r[0];
    };
    uint32_t version = 0x20004;
    const uint64_t ids[][2] = {{0x4b571db6189819f1, 0xf7859b33211854be},
                               {0x444ed4575405c344, 0x39ee5ae46623ddb4},
                               {0x4c225d7e0ec870a6, 0xed1676e0aa5bfc8c},
                               {0x4b91c4d80a753dcf, 0x765ad9605abef6ad}};
    uint64_t device = 0, queue = 0, fence = 0;
    uint32_t desc[4] = {0, 0, 0, 1};
    check(call(0, {0, ptr(&version), ptr(ids[newer]), ptr(&device)}) == 0 && device,
          "guest Metal device");
    GuestObject root{host, device};
    testSignature(root);
    testCommands(root, newer);
    testFrameClock(root);
    testFeatureQueries(root);
    testDescriptorHeap(root);
    testHeapRanges(root);
    check(root(7) == 1 && !root(8, {ptr(desc), ptr(ids[2]), ptr(&queue)}) && queue,
          "guest Metal queue");
    check(!root(36, {7, 1, ptr(ids[3]), ptr(&fence)}) && fence, "guest Metal fence");
    GuestObject q{host, queue}, f{host, fence};
    uint64_t wake = call(1, {});
    check(wake && f(8) == 7 && f(11) == 1 && guest_load(f(12), 64) == 7, "initial fence data");
    check(!f(9, {42, wake}) && call(2, {wake, 0}) == 258, "pending guest wait");
    unsigned offset = newer ? 2 : 0;
    check(!q(15 + offset, {fence, 14}) && !f(10, {14}) && !q(14 + offset, {fence, 42}),
          "GPU wait and signal");
    check(!call(2, {wake, 5000}) && f(8) == 42 && guest_load(f(12), 64) == 42,
          "GPU completion and guest wake");
    testConsoleQueue(root, ptr(ids[2]), offset);
    testQueueClock(q, offset);
    testCopies(root, q, f, offset);
    testClear(root, q, f, offset);
    testRectangle(root, q, f, offset, 0);
    testPageMapping(q, f, offset);
    check(host.drawn()[2] == 2, "both valid pictures were composed before the fence");
    testDispatch(root, q, f, offset);
    for (unsigned mode = 1; mode <= 7; mode++) {
        testRectangle(root, q, f, offset, mode);
    }
    check(call(3, {wake}), "close fence event");
    testResubmit(root, q, f, offset);
    testTextureAlias(root, q, f, offset);
    testRectangle(root, q, f, offset, 10);
    testRectangle(root, q, f, offset, 11);
    testSplitRootBuffers(root, q, f, offset);
    testMappedTarget(root, q, f, offset);
    testStoppedFence(q, f, offset);
    check(!f(2) && !q(2), "guest queue release");
}
void testMouseLook() {
    xbox::MouseLook m;
    m.motion(2.5, -4.25);
    m.motion(-0.5, 1.25);
    m.motion(INFINITY, 4);
    auto sample = m.sample(0.125);
    check(sample.rx == 0.25f && sample.ry == 0.375f && m.sample(0.125) == xbox::MouseLook::Sample{},
          "mouse motion and reset");
    m.motion(12, 3);
    m.motion(-9, 10);
    sample = m.sample(0.25);
    check(sample.rx == 0.75 && sample.ry == -1, "clamp after accumulation");
    m.motion(-10, -10);
    sample = m.sample(0.25);
    check(sample.rx == -1 && sample.ry == 1, "clamp and invert y");
    m.button(0, true);
    m.button(0, false);
    m.button(1, true);
    m.scroll(1);
    sample = m.sample(.025);
    check(sample.leftTrigger == 1 && sample.rightTrigger == 1 && sample.buttons == 1024,
          "short click and wheel");
    m.scroll(1);
    sample = m.sample(.025);
    check(sample.leftTrigger == 0 && sample.rightTrigger == 1 && !sample.buttons &&
              m.sample(.025).buttons == 1024,
          "release between wheel events");
    m.scroll(-1);
    check(m.sample(.025).buttons == 2048, "other shoulder");
    m.motion(1, 1);
    m.clear();
    check(m.sample(.025) == xbox::MouseLook::Sample{}, "focus loss");
}
void testGameInput() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"GameInput.dll", "", 0x2100, 1}, {"kernel32.dll", "DeviceSeen", 0x2108}};
    setenv("MARTINI_KEYS", "0:W:0.060:0.75,0:Enter:0.060", 1);
    xbox::Host host(main);
    unsetenv("MARTINI_KEYS");
    host.attach(imports);
    host.bind(
        "DeviceSeen", "iiiiww>v",
        +[](uint64_t token, uint64_t* result, uint64_t device, uint64_t time, uint32_t now,
            uint32_t was) {
            if (token && time && now == 3 && !was) {
                *result = device;
            }
        });
    check(host.link(main) == 2, "GameInput ordinal");
    auto ptr = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    uint64_t input = 0, device = 0, token = 0;
    check(host.invoke(imports[0].rva, std::array{ptr(&input)})->r[0] == 0 && input,
          "input creation");
    GuestObject hub{host, input};
    uint64_t optional = 42;
    check(hub(14, {ptr(&optional)}) == 0x80004001u && !optional, "dispatcher unsupported");
    check(!hub(10, {0, 0, 0, ptr(&optional)}) && optional && hub(13, {optional, 0}),
          "system callback token");
    constexpr uint32_t pad = 0x40000;
    check(hub(9, {0, pad, 3, 2, ptr(&device), host.address(imports[1].rva), ptr(&token)}) == 0 &&
              device && token,
          "synchronous device enumeration");
    check(hub(13, {token, 0}) == 1, "unregister callback");
    GuestObject controller{host, device};
    float rumble[] = {0.5, 1.5, 0, 0};
    controller(10, {ptr(rumble)});
    controller(10, {0});
    uint64_t first = 0, second = 0, previous = 0;
    check(hub(4, {pad, device, ptr(&first)}) == 0 && first, "read controller");
    struct Pad {
        uint32_t buttons;
        float lt, rt, x, y, rx, ry;
    } data{};
    GuestObject reading{host, first};
    check(reading(22, {ptr(&data)}) && data.buttons == 4 && data.y == 0.75f,
          "scripted input magnitude");
    for (int i = 0; i < 100 && !second; ++i) {
        usleep(4000);
        hub(5, {first, pad, device, ptr(&second)});
    }
    check(second && hub(6, {second, pad, device, ptr(&previous)}) == 0 && previous == first,
          "relative readings");
    GuestObject next{host, second};
    check(next(22, {ptr(&data)}) && !data.buttons && data.y == 0 && reading(22, {ptr(&data)}) &&
              data.buttons == 4,
          "immutable samples");
    next(2);
    reading(2);
    reading(2);
}
void testInputHandoff() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"GameInput.dll", "", 0x2100, 1}};
    setenv("MARTINI_KEYS", "0:Enter", 1);
    setenv("MARTINI_LIVE_AFTER_KEYS", "1", 1);
    xbox::Host host(main);
    unsetenv("MARTINI_KEYS");
    unsetenv("MARTINI_LIVE_AFTER_KEYS");
    host.attach(imports);
    check(host.link(main) == 1, "handoff input ordinal");
    auto& keys = xbox::WindowKeys::window();
    keys.set('X', true);
    uint64_t input = 0;
    check(!host.invoke(imports[0].rva, std::array{reinterpret_cast<uint64_t>(&input)})->r[0] &&
              input,
          "handoff input creation");
    GuestObject hub{host, input};
    auto held = [&] {
        uint64_t address = 0;
        check(!hub(4, {16, 0, reinterpret_cast<uint64_t>(&address)}) && address, "read keyboard");
        GuestObject reading{host, address};
        struct {
            uint32_t scan, code;
            uint8_t vk, dead;
        } key{};
        auto count = reading(14);
        reading(15, {1, reinterpret_cast<uint64_t>(&key)});
        reading(2);
        return count == 1 ? key.vk : 0;
    };
    check(held() == 13, "ignore live input during scripted Enter");
    for (int i = 0; i < 150 && held() != 'X'; ++i) {
        usleep(4000);
    }
    auto last = held();
    keys.clear();
    check(last == 'X', "accept live keyboard after the last untimed key");
}
void testWindowsText() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"MultiByteToWideChar", "WideCharToMultiByte", "wcscpy_s",
                                  "wcsncpy_s", "GetLastError"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "text imports");
    auto call = [&](unsigned i, std::array<uint64_t, 8> args) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    auto ptr = [](auto* a) { return reinterpret_cast<uint64_t>(a); };
    char16_t wide[12]{};
    char bytes[16]{};
    constexpr char input[] = "a\0é🚕";
    check(call(0, {65001, 0, ptr(input), sizeof(input)}) == 6,
          "query length including embedded zero");
    check(call(0, {65001, 0, ptr(input), sizeof(input), ptr(wide), 6}) == 6 && wide[2] == 0xe9,
          "UTF-8 decode");
    check(call(1, {65001, 0, ptr(wide), 6, ptr(bytes), 16}) == sizeof(input) &&
              !std::memcmp(bytes, input, sizeof(input)),
          "UTF-16 roundtrip");
    int used = 0;
    check(call(1, {1252, 0, ptr(wide), 6, ptr(bytes), 16, ptr("!"), ptr(&used)}) == 5 && used &&
              bytes[3] == '!',
          "code page replacement");
    check(!call(0, {65001, 8, ptr("\xc0"), 1, ptr(wide), 12}) && call(4, {}) == 1113,
          "strict invalid UTF-8");
    check(call(2, {ptr(wide), 4, ptr(u"abcd")}) == 34 && !wide[0], "secure copy failure");
    check(call(3, {ptr(wide), 4, ptr(u"abcd"), UINT64_MAX}) == 80 &&
              std::u16string_view(wide) == u"abc",
          "secure copy truncation");
}
void testConsoleMemory() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"XMemAllocDefault",   "XMemFreeDefault",
                                  "XMemVirtualQuery",   "XMemGetWorkingSetStatistics",
                                  "XMemTransferMemory", "XMemIsToolsMemAvailable"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"xmem.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "XMem default imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c}).value().r[0];
    };
    constexpr uint64_t graphics = 128 << 16;
    for (auto bits : {0, 4, 12, 16, 22}) {
        auto alignment = 1ULL << std::max(bits, 4);
        uint64_t attr = (bits << 24) | (bits == 22 ? graphics : 0);
        auto p = call(0, 15, attr);
        check(p && p % alignment == 0 && guest_load(p - 16, 64) == alignment + 15 &&
                  guest_load(p - 8, 64) == alignment,
              "XMem aligned allocation header");
        call(1, p, attr);
    }
    for (uint64_t attr : std::array<uint64_t, 3>{graphics, graphics | (17 << 24), 1ULL << 33}) {
        uint64_t info[8]{};
        auto p = call(0, 55, attr);
        auto alignment = (attr >> 24 & 31) ? 2 << 20 : 65536;
        check(p >= (1ULL << 32) && p < (1ULL << 40) && !(p % alignment) && !guest_load(p, 64),
              "XMem graphics address and contents");
        auto query = [&]() { return call(2, 0, p, reinterpret_cast<uint64_t>(info)); };
        check(query() && info[1] == p && info[6] == (attr >> 33 ? 7 : 3), "XMem virtual flags");
        call(1, p, attr & ~graphics);
        check(query() && !info[1], "XMem reservation release");
    }
    host.runtime().console(xbox::GameRuntime::Console::seriesX);
    uint64_t stats[10]{};
    auto read = [&]() { return call(3, 0x20000001, reinterpret_cast<uint64_t>(stats)); };
    check(!call(5) && read() && stats[0] == (13824ULL << 20) && stats[5] == (10ULL << 30),
          "Series X standard and GPU-optimal budgets");
    check(call(4, 2, 0) && !call(4, 2, 1) && !call(4, 0, UINT64_MAX) &&
              call(4, 0, (3584ULL << 20) - 1) && !call(4, 0, 1) && read() && stats[0] == stats[5],
          "only transfer standard memory in whole 2 MiB pages");
}
void testHeap() {
    xbox::Image main;
    main.size = 0x3000;
    main.exports = {{"__XMemAllocationHooks__", 0x2000, 1, {}}};
    constexpr std::array names = {
        "GetProcessHeap",         "HeapAlloc",     "HeapReAlloc", "HeapFree",
        "_aligned_offset_malloc", "_aligned_free", "XMemAlloc",   "XMemFree"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "heap imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    auto heap = call(0), block = call(1, heap, 8, 32);
    check(block && !guest_load(block, 64), "initial zeroing");
    guest_store(block, 64, 567);
    check(!call(2, heap, 0, block, UINT64_MAX) && guest_load(block, 64) == 567,
          "resize failure preservation");
    auto bigger = call(2, heap, 8, block, 128);
    check(bigger && guest_load(bigger, 64) == 567 && !guest_load(bigger + 32, 64),
          "resize zero tail");
    check(call(3, heap, 0, bigger) && !call(3, heap, 0, bigger), "heap stale release");
    auto p = call(4, 128, 64, 7);
    check(p && !((p + 7) % 64) && !call(3, heap, 0, p), "alignment and ownership");
    call(5, p);
    p = call(6, 4096, 12 << 24);
    check(p && !(p % 4096), "XMem attribute alignment");
    call(7, p, 12 << 24);
    auto callback = host.method("ii>i", +[](uint64_t size, uint64_t tag) { return size + tag; });
    guest_store(host.address(0x2000), 64, callback);
    check(call(6, 15, 2) == 17, "XMem custom allocator");
}
void testNestedStack() {
    xbox::Image main;
    main.size = 0x3000;
    xbox::Host host(main);
    auto child = host.method(
        "iiiii>i", +[](uint64_t sp, uint64_t gs, uint64_t top, uint64_t base, uint64_t extra) {
            const auto& guest = xbox::Binding::caller();
            GuestCpu parent{};
            uint64_t ip = 0, after = 0;
            auto slot = guest.r[4];
            bool bounds =
                guest.gs == gs && guest_load(gs + 8, 64) == top && guest_load(gs + 16, 64) == base;
            bool frame =
                slot == ((sp - 0x200) & ~15ULL) - 0x38 && !guest_load(slot, 64) && extra == 55;
            bool found = xbox::Binding::callbackContext(slot, parent, ip, after);
            return uint64_t(bounds && frame && found && parent.r[4] == sp && after == sp + 8 &&
                            ip == 0);
        });
    auto outer = host.method(
        "ii>i", +[](xbox::Host* owner, uint64_t target) {
            const auto& guest = xbox::Binding::caller();
            auto sp = guest.r[4], gs = guest.gs;
            std::array<uint64_t, 5> args{sp, gs, guest_load(gs + 8, 64), guest_load(gs + 16, 64),
                                         55};
            auto result = owner->invokeAddress(target, args);
            return uint64_t(result && result->r[0] && xbox::Binding::caller().r[4] == sp);
        });
    auto result = host.invokeAddress(outer, std::array{reinterpret_cast<uint64_t>(&host), child});
    check(result && result->r[0], "nested callback stack and parent frame");
}
void testCallbacks() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"CreateThreadpoolWork",
                                  "SubmitThreadpoolWork",
                                  "WaitForThreadpoolWorkCallbacks",
                                  "CloseThreadpoolWork",
                                  "CreateThreadpoolTimer",
                                  "SetThreadpoolTimer",
                                  "WaitForThreadpoolTimerCallbacks",
                                  "CloseThreadpoolTimer",
                                  "CreateThreadpoolWait",
                                  "SetThreadpoolWait",
                                  "WaitForThreadpoolWaitCallbacks",
                                  "CloseThreadpoolWait",
                                  "CreateEventW"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "pool imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        return host.invoke(imports[i].rva, std::array<uint64_t, 4>{a, b, c, 0}).value().r[0];
    };
    struct Data {
        std::atomic_uint n = 0, status = 0;
        uint64_t token = 0;
    } data;
    auto run = host.method(
        "iii>v", +[](uint64_t id, Data* p, uint64_t token) {
            if (id && p->token == token) {
                ++p->n;
            }
        });
    data.token = call(0, run, pointer(&data));
    for (unsigned i = 0; i < 6; i++) {
        call(1, data.token);
    }
    call(2, data.token);
    call(3, data.token);
    check(data.n == 6, "drained all submitted work");
    int64_t delay = -10000;
    data.token = call(4, run, pointer(&data));
    call(5, data.token, pointer(&delay));
    auto until = [&](unsigned count) {
        for (unsigned n = 0; data.n < count && n < 500; n++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    };
    until(7);
    call(6, data.token);
    delay = -1000000;
    call(5, data.token, pointer(&delay));
    call(5, data.token);
    call(6, data.token, 1);
    call(7, data.token);
    check(data.n == 7, "one-shot relative timer");
    auto wait = host.method(
        "iiiw>v", +[](uint64_t, Data* p, uint64_t, uint32_t status) {
            p->status = status;
            ++p->n;
        });
    data.token = call(8, wait, pointer(&data));
    auto event = call(12);
    call(9, data.token, event);
    check(host.signalFileEvent(event), "signal registered wait");
    until(8);
    call(10, data.token);
    check(data.n == 8 && !data.status, "one-shot wait callback");
    delay = -50000;
    call(9, data.token, event, pointer(&delay));
    until(9);
    call(10, data.token);
    call(11, data.token);
    check(data.n == 9 && data.status == 258, "auto reset then wait timeout");
}
[[gnu::noinline]] uint32_t workerStackProbe() {
    // Force independent native stack probes across 1 MiB while this worker
    // was requested with a guest stack of only 64 KiB.
    volatile uint8_t bytes[1 << 20];
    for (size_t n = 0; n < sizeof(bytes); n += 16384) {
        bytes[n] = uint8_t(n / 16384);
    }
    uint32_t sum = 0;
    for (size_t n = sizeof(bytes); n > 0; n -= 16384) {
        sum += bytes[n - 16384];
    }
    return sum;
}
void testWorker() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"CreateThread",        "ResumeThread", "GetExitCodeThread",
                                  "WaitForSingleObject", "CloseHandle",  "FlsAlloc",
                                  "FlsGetValue",         "FlsSetValue",  "FlsFree",
                                  "GetCurrentThreadId",  "OpenThread",   "GetThreadPriority",
                                  "SetThreadPriority"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "worker imports");
    auto call = [&](unsigned i, std::array<uint64_t, 6> args) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    struct Data {
        xbox::Host* host;
        uint64_t slot = 0, value = 0, observed = 0;
    } data{&host};
    auto ideal = host.procedure(host.module("kernel32.dll"), "SetThreadIdealProcessorEx");
    uint32_t processor = 1 << 16, old = UINT32_MAX;
    auto setIdeal = [&] {
        return host
            .invokeAddress(
                ideal, std::array<uint64_t, 3>{UINT64_MAX - 1, pointer(&processor), pointer(&old)})
            .value()
            .r[0];
    };
    check(setIdeal() && old == 0, "set ideal processor");
    processor = 0;
    check(setIdeal() && old == (1 << 16), "restore ideal processor");
    processor = 1;
    check(!setIdeal(), "invalid processor group");
    auto destroy = host.method("i>v", +[](Data* info) { ++info->value; });
    data.slot = call(5, {destroy});
    auto entry = host.method(
        "i>w", +[](Data* info) {
            if (workerStackProbe() != 2016) {
                return 2u;
            }
            info->observed = info->host->invoke(imports[9].rva).value().r[0];
            std::array args = {info->slot, reinterpret_cast<uint64_t>(info)};
            auto ok = info->host->invoke(imports[7].rva, args).value().r[0];
            return ok ? 53u : 1u;
        });
    uint32_t id = 0, status = 0;
    auto out = reinterpret_cast<uint64_t>(&status);
    auto handle = call(0, {0, 65536, entry, reinterpret_cast<uint64_t>(&data), 4,
                           reinterpret_cast<uint64_t>(&id)});
    check(handle && id && call(2, {handle, out}) && status == 259 && call(3, {handle, 0}) == 258,
          "suspended worker");
    auto another = call(10, {0, 0, id});
    check(another && another != handle && call(12, {another, 2}) && call(11, {handle}) == 2 &&
              call(4, {another}),
          "thread aliases and priority");
    check(call(1, {handle}) == 1 && call(3, {handle, 3000}) == 0 && call(3, {handle, 0}) == 0,
          "resume and persistent wait");
    check(call(2, {handle, out}) && status == 53 && data.value == 1 && id == data.observed,
          "worker exit, ID and destructor");
    check(!call(6, {data.slot}) && call(8, {data.slot}) && call(4, {handle}),
          "FLS isolation and close");
}
void testHostStartup() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"GetLogicalProcessorInformationEx",
                                  "GetLastError",
                                  "InterlockedPopEntrySList",
                                  "InterlockedPushEntrySList",
                                  "InterlockedFlushSList",
                                  "QueryDepthSList",
                                  "__acrt_iob_func",
                                  "_get_stream_buffer_pointers",
                                  "EventRegister",
                                  "EventUnregister",
                                  "__pctype_func"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "host startup imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    auto ptr = [](auto* a) { return reinterpret_cast<uint64_t>(a); };
    uint32_t length = 0;
    check(!call(0, 0, 0, ptr(&length)) && length % 48 == 0 && call(1) == 122,
          "core buffer discovery");
    std::vector<uint8_t> records(length);
    check(call(0, 0, ptr(records.data()), ptr(&length)), "core enumeration");
    for (unsigned j = 0; j < length / 48; ++j) {
        check(guest_load(ptr(records.data()) + j * 48 + 32, 64) == (1ULL << j),
              "processor affinity");
    }
    alignas(16) uint64_t header[2]{}, nodes[4]{};
    auto h = ptr(header), first = ptr(nodes), second = ptr(nodes + 2);
    check(!call(3, h, first) && call(3, h, second) == first && call(5, h) == 2, "list append");
    check(call(2, h) == second && call(4, h) == first && !call(5, h), "list pop and drain");
    auto input = call(6, 0), output = call(6, 1), errors = call(6, 2);
    check(input && output && errors && input != output && input != errors && output != errors &&
              call(6, 2) == errors && !call(6, 3),
          "stream identity");
    uint64_t buffer = UINT64_MAX, cursor = UINT64_MAX, id = 0;
    int count[2]{-1, -1};
    check(!call(7, errors, ptr(&buffer), ptr(&cursor), ptr(count)) && !buffer && !cursor &&
              !count[0] && count[1] == -1,
          "opaque streams expose no CRT buffer internals");
    check(!call(8, h, 0, 0, ptr(&id)) && id && !call(9, id) && call(9, id) == 6,
          "event registration lifetime");
    check(guest_load(call(10) + 2 * 'A', 16) == 0x181, "guest character class bits");
}
void testUploadReplacement(xbox::Host& host, const auto& call) {
    constexpr uint64_t page = 65536;
    auto base = call(0, 0, page * 3, 0x3000, 4);
    check(base != 0, "allocate upload replacement views");
    guest_store(base + page, 64, 31);
    guest_store(base + page * 2, 64, 47);
    auto texture = xbox::UploadPin::texture(host, base + 1, 2 * page - 1);
    check(texture.backing && texture.independentView && !texture.current.expired(),
          "ordinary texture alias retains independent pages");
    auto prior = xbox::UploadPin::acquire(host, base, 2 * page);
    check(prior && prior->backing, "pin multi-page upload");
    const xbox::Host::PageRun swap{base + page, base + 2 * page, page};
    check(host.mapPool({&swap, 1}) && prior->current.expired() && prior->backing.get()[page] == 31,
          "partial replacement retires the whole old pin");
    check(texture.current.expired() && texture.backing.get()[page - 1] == 31,
          "partial remap revokes old texture without unmapping its bytes");
    auto next = xbox::UploadPin::acquire(host, base + page, page);
    check(next && next->backing && *next->backing == 47, "new pin sees remapped bytes");
    check(call(0, base + page, page, 0x1000, 1) && next->current.expired(),
          "protection change invalidates reuse");
    auto denied = xbox::UploadPin::acquire(host, base + page, page);
    check(denied && !denied->backing, "protected upload does not fall back to a raw alias");
    check(call(1, base, 0, 0x8000), "free upload replacement views");
}
void testReservations() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"kernel32", "VirtualAlloc", 0x2100},
                    {"kernel32", "VirtualFree", 0x2108},
                    {"kernel32", "VirtualQueryEx", 0x2110}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 3, "virtual memory imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    testUploadReplacement(host, call);
    auto base = call(0, 0, 3 * 65536, 0x2000, 4);
    check(base && !(base % 65536), "aligned reservation");
    uint64_t info[6];
    auto query = [&](uint64_t at) {
        return call(2, UINT64_MAX, at, reinterpret_cast<uint64_t>(info), 48);
    };
    auto second = base + 65536;
    check(call(1, second, 65536, 0x8002) && call(1, base, 196608, 0x8001),
          "split/coalesce reserved range");
    check(!call(1, second, 196608, 0x8002) && !call(1, second, UINT64_MAX, 0x8001),
          "preserve bounded placeholders");
    check(call(0, second, 16, 0x1000, 4) == second && query(base) == 48 && info[3] == 65536,
          "split reservation");
    guest_store(second, 64, 123);
    auto old = xbox::UploadPin::acquire(host, second, 65536);
    check(old && old->backing && !old->current.expired() && *old->backing == 123,
          "committed upload has a live independent alias");
    guest_store(second, 64, 124);
    check(*old->backing == 124, "upload pin is not a copy");
    guest_store(second, 64, 123);
    check(!call(0, second, 16, 0x3000, 4) && guest_load(second, 64) == 123,
          "fixed overlap rejected");
    check(call(1, second, 65536, 0x4000) && query(base) == 48 && info[3] == 3 * 65536,
          "decommit coalesces runs");
    check(call(0, second, 16, 0x1000, 4) == second && !guest_load(second, 64),
          "fresh backing on recommit");
    auto fresh = xbox::UploadPin::acquire(host, second, 65536);
    check(old->current.expired() && *old->backing == 123 && fresh && fresh->backing &&
              !fresh->current.expired() && !*fresh->backing,
          "recommit invalidates reuse without destroying the earlier pin");
    check(!call(1, second, 0, 0x8000) && call(1, base, 0, 0x8000),
          "release requires allocation base");
    check(fresh->current.expired() && !*fresh->backing, "release retires only the guest view");
}
void testPageRelease(xbox::Host& host, const auto& call, const auto& ptr, uint64_t base,
                     uint64_t* ids, uint64_t* dest, uint64_t* info, const auto& window) {
    constexpr uint64_t page = 65536;
    uint64_t forward[]{dest[1], dest[0]};
    check(call(2, base, 0, ptr(ids)) == base && call(2, base, 2, ptr(ids)) == base &&
              guest_load(base, 64) == 123,
          "empty and repeated mappings retain their views");
    const xbox::Host::PageRun alias{dest[0], base, page};
    check(host.mapPool({&alias, 1}) && guest_load(dest[0], 64) == 123, "physical page GPU alias");
    uint64_t cursor = 0;
    xbox::textureWrittenSince(cursor, base, page);
    auto second = host.pageWindow(ids, 128, 1);
    check(second != nullptr, "second storage window");
    second.get()[0] = 3;
    second.reset();
    check(xbox::textureWrittenSince(cursor, dest[0], page), "decompression updates GPU alias");
    auto generation = host.gpuMappingGeneration();
    check(call(1, 2, ptr(ids)) && call(1, 2, ptr(ids)) && guest_load(base, 64) == 123,
          "returned pages remain mapped");
    check(host.gpuMappingGeneration() == generation, "returning IDs preserves the GPU mappings");
    check(window.get()[0] == 4 && !host.pageWindow(ids, 0, 1), "live storage window outlasts IDs");
    auto mapped = host.gpuMappingAt(dest[0]);
    auto backing = host.gpuBacking(base, page);
    check(mapped && backing && mapped->backing == backing && *backing == 123,
          "returned physical pages remain visible to GPU aliases");
    check(std::ranges::any_of(host.gpuMappings(),
                              [&](const auto& range) {
                                  return range.address <= dest[0] &&
                                         dest[0] - range.address < range.size;
                              }),
          "GPU address table retains the mapped alias");
    uint64_t extra = 0;
    uint64_t count = 1;
    check(call(0, 0, ptr(&count), ptr(&extra)) && extra != ids[0] && extra != ids[1],
          "no number reuse while mapped");
    uint64_t partial[]{extra, ids[0]};
    check(!call(2, base, 2, ptr(partial)) && call(8, 0, base, ptr(info)) && info[3] == page,
          "unknown contiguous ID clears the invalid suffix");
    check(!call(3, ptr(forward), 2, ptr(ids)) && guest_load(dest[0], 64) == 123,
          "failed scatter clears only the failing address");
    uint64_t recycled = 0;
    check(call(0, 0, ptr(&count), ptr(&recycled)) && recycled == ids[1],
          "GPU alias retains first number");
    generation = host.gpuMappingGeneration();
    check(call(7, base, 0, 0x8000), "free aliased memory");
    check(host.gpuMappingGeneration() != generation, "unmapping invalidates GPU views");
    check(call(0, 0, ptr(&count), ptr(&extra)) && extra == ids[0], "release recycles last alias");
}
void testPhysicalRunSplit(xbox::Host& host, const auto& call, const auto& ptr, uint64_t base,
                          uint64_t* ids) {
    constexpr uint64_t page = 65536;
    auto mappedSize = [&] {
        auto view = host.gpuMappingAt(base + 3);
        return view ? view->size : 0;
    };
    auto both = host.gpuBacking(base, page * 2);
    check(both && call(2, base + page, 1, ptr(ids)) == base + page &&
              !host.gpuBacking(base + page - 1, 2) && mappedSize() == page - 3,
          "replacing the second physical page splits the GPU range");
    check(call(2, base + page, 1, ptr(ids + 1)) == base + page &&
              host.gpuBacking(base, 2 * page) == both && mappedSize() == 2 * page - 3,
          "mapping the adjacent physical page again rejoins the GPU range");
}
void testTexturePins(xbox::Host& host, const auto& call, uint64_t base) {
    constexpr uint64_t page = 65536;
    auto stream = xbox::ResidentTexture::acquire(host, base + page + 1, 2 * page);
    check(stream && !stream->current.expired() && stream->pieces.size() == 1 &&
              stream->pieces[0].offset == 0 && stream->pieces[0].size == page - 1 &&
              stream->pieces[0].bytes == host.gpuBacking(base + page + 1, page - 1),
          "sparse texture keeps the readable suffix and skips the uncommitted tail");
    auto direct = xbox::UploadPin::texture(host, base + 3, 5);
    check(direct.backing && !direct.independentView && !direct.current.expired(),
          "interior physical texture pin is job-local");
    auto dst = call(6, 0, page, 0x2000, 3, 4);
    check(dst && call(6, base, page, 0x1000, 3, 1) == base && direct.current.expired(),
          "protecting physical page revokes pin");
    auto protectedPrefix = xbox::ResidentTexture::acquire(host, base + 3, 2 * page);
    check(stream->current.expired() && protectedPrefix && protectedPrefix->pieces.size() == 1 &&
              protectedPrefix->pieces[0].offset == page - 3 &&
              protectedPrefix->pieces[0].size == page,
          "permission change revokes old spans; an unreadable prefix hides no readable bytes");
    check(!xbox::UploadPin::texture(host, base, page).backing,
          "unreadable physical page cannot bypass permission through backing");
    const xbox::Host::PageRun alias{dst, base, page};
    if (host.mapPool({&alias, 1})) {
        check(!xbox::UploadPin::texture(host, dst, page).backing,
              "alias of protected physical page must also refuse direct reads");
    }
    check(call(7, dst, 0, 0x8000) && call(6, base, page, 0x1000, 3, 4) == base,
          "release texture alias and restore physical access");
}
void testPhysicalPages() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"XMemAllocatePhysicalPages", "XMemFreePhysicalPages",
                                  "XMemMapPhysicalPages",      "XMemMapPhysicalPagesScatter",
                                  "XMemTransferMemory",        "XMemGetWorkingSetStatistics",
                                  "XMemVirtualAlloc",          "VirtualFree",
                                  "XMemVirtualQuery"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"xmem.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "page imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0,
                    uint64_t e = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d, e}).value().r[0];
    };
    auto ptr = [](auto* a) { return reinterpret_cast<uint64_t>(a); };
    constexpr uint64_t page = 65536;
    uint64_t count = 2, ids[2]{}, stats[10]{}, info[8]{};
    check(call(0, 0, ptr(&count), ptr(ids)) && ids[0] != ids[1], "physical allocation");
    check(ids[0] == 0x100000 && ids[1] == ids[0] + 16, "physical numbers use 4 KiB frames");
    // Guest pools store the aligned number, dropping the four subpage bits.
    for (auto& id : ids) {
        id &= ~uint64_t{15};
    }
    auto base = call(6, 0, page * 4, 0x20402000, 3, 4);
    check(base && call(2, base, 2, ptr(ids)) == base, "physical map");
    testPhysicalRunSplit(host, call, ptr, base, ids);
    testTexturePins(host, call, base);
    auto window = host.pageWindow(ids, page - 1, 2);
    uint64_t reverse[] = {ids[1], ids[0]};
    check(window && !host.pageWindow(reverse, page - 1, 2), "contiguous storage window");
    window.get()[0] = 4;
    window.get()[1] = 3;
    check(guest_load(base + page - 1, 16) == 0x304, "page window crosses into next slice");
    uint8_t bytes[] = {5, 6};
    check(host.writePhysical(reverse, page - 1, bytes) && guest_load(base + 2 * page - 1, 8) == 5 &&
              guest_load(base, 8) == 6,
          "scattered physical write");
    uint64_t dest[2] = {base + 3 * page, base + 2 * page};
    check(call(3, ptr(dest), 2, ptr(ids)), "scatter alias");
    guest_store(base, 64, 123);
    guest_store(dest[1], 64, 456);
    check(guest_load(dest[0], 64) == 123 && guest_load(base + page, 64) == 456, "two-way alias");
    check(call(8, 0, base, ptr(info)) && info[3] == 4 * page && info[6] == 3,
          "reported physical run");
    uint64_t forward[]{dest[1], dest[0]}, mixed[] = {ids[1], 0};
    check(call(3, ptr(forward), 2, ptr(mixed)) && guest_load(dest[1], 64) == 456 &&
              call(8, 0, base, ptr(info)) && info[3] == 3 * page,
          "mixed page and adjacent unmap");
    check(call(2, base, 2, 0) && call(2, base, 2, ptr(ids)) && guest_load(base, 64) == 123,
          "unmap and restore");
    check(call(4, 0, 1) && call(5, 0, ptr(stats)) && stats[0] == (7774ULL << 20) && stats[1],
          "title working set");
    auto origin = ptr(host.gpuBacking(base, 1).get());
    auto tail = host.gpuBacking(dest[1] + page - 1, 1);
    check(origin && tail && ptr(tail.get()) == origin + 2 * page - 1,
          "last physical byte via scatter");
    testPageRelease(host, call, ptr, base, ids, dest, info, window);
    window.reset();
    auto allocation = xbox::gpuAllocation(tail);
    check(allocation && allocation->size == 2 * page && ptr(allocation->backing.get()) == origin &&
              !tail.owner_before(allocation->backing) && !allocation->backing.owner_before(tail),
          "retained slice recovers the full physical allocation after unmap and ID reuse");
    check(!xbox::gpuAllocation({tail, tail.get() + 1}) &&
              !xbox::gpuAllocation({tail, reinterpret_cast<uint8_t*>(origin - 1)}) &&
              !xbox::gpuAllocation({std::make_shared<uint8_t>(), tail.get()}),
          "physical lookup rejects out-of-range aliases and unrelated owners");
    std::weak_ptr<uint8_t> owner = tail;
    tail.reset();
    allocation.reset();
    check(owner.expired(), "no physical allocation retained after the last alias drops");
}
void testDates() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"SystemTimeToFileTime",    "FileTimeToSystemTime",
                                  "FileTimeToLocalFileTime", "LocalFileTimeToFileTime",
                                  "GetStartupInfoW",         "GetProcessId"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "calendar imports");
    auto call = [&](unsigned i, auto* in, auto* out) {
        return host
            .invoke(imports[i].rva,
                    std::array{reinterpret_cast<uint64_t>(in), reinterpret_cast<uint64_t>(out)})
            .value()
            .r[0];
    };
    std::array<uint16_t, 8> date{1970, 1, 4, 1, 0, 0, 0, 1}, copy{};
    uint64_t ticks = 0, local = 0, utc = 0;
    check(call(0, &date, &ticks) && ticks == 116444736000010000ULL, "Windows epoch");
    check(call(1, &ticks, &copy) && copy == date, "file time inverse");
    date = {1900, 2, 0, 29};
    check(!call(0, &date, &ticks), "Gregorian century");
    date[0] = 2000;
    check(call(0, &date, &ticks), "leap day");
    ticks += 777;
    check(call(2, &ticks, &local) && call(3, &local, &utc) && utc == ticks,
          "local conversion precision");
    uint32_t startup[26]{};
    check((call(4, startup, &ticks), startup[0] == 104), "guest startup record");
    check(host.invoke(imports[5].rva, std::array{uint64_t(UINT64_MAX)}).value().r[0] ==
              uint32_t(getpid()),
          "process handle");
}
void testExit() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"GetSystemInfo",
                                  "IsDebuggerPresent",
                                  "TerminateProcess",
                                  "EncodePointer",
                                  "DecodePointer",
                                  "_set_new_handler",
                                  "_callnewh",
                                  "SetUnhandledExceptionFilter",
                                  "UnhandledExceptionFilter"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "termination imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0) {
        return host.invoke(imports[i].rva, std::array{a, b}).value().r[0];
    };
    uint32_t info[12]{};
    call(0, reinterpret_cast<uint64_t>(info));
    check(info[0] == 9 && info[1] == 4096 && info[8] > 0 && info[10] == 65536, "guest system info");
    check(!call(1) && !call(2, 0) && !host.exitCode(), "invalid process rejected");
    check(call(4, call(3, 1234567)) == 1234567, "encoded pointer roundtrip");
    auto handler = host.method("i>w", +[](uint64_t arg) { return uint32_t(arg == 11); });
    call(5, handler);
    call(7, handler);
    check(call(6, 11) && !call(6, 12) && call(8, 11), "nested guest handlers");
    check(!host.invoke(imports[2].rva, std::array<uint64_t, 2>{UINT64_MAX, 42}) &&
              host.exitCode() == 42,
          "isolated process termination");
}
void testHandlers() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"kernel32.dll", "AddVectoredExceptionHandler", 0x2100},
                    {"kernel32.dll", "RemoveVectoredExceptionHandler", 0x2108},
                    {"kernel32.dll", "RaiseException", 0x2110}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 3, "link exception handlers");
    auto call = [&](unsigned i, std::array<uint64_t, 4> args) {
        return host.invoke(imports[i].rva, args).value().r[0];
    };
    auto next = host.method(
        "i>w", +[](uint64_t* pointers) {
            auto record = pointers[0];
            auto out = guest_load(record + 32, 64);
            guest_store(out, 32, guest_load(out, 32) * 10 + 1);
            return 0u;
        });
    auto handle = host.method(
        "i>w", +[](uint64_t* pointers) {
            auto record = pointers[0];
            auto out = guest_load(record + 32, 64);
            guest_store(out, 32, guest_load(out, 32) * 10 + 2);
            return UINT32_MAX;
        });
    auto last = call(0, {0, handle}), first = call(0, {1, next});
    uint32_t seen = 0;
    uint64_t args[] = {pointer(&seen)};
    call(2, {0x2345, 0, 1, pointer(args)});
    check(seen == 12 && first && last && !host.exitCode(), "ordered handler continuation");
    check(call(1, {first}) && !call(1, {first}), "remove handler");
    call(2, {0x2345, 0, 1, pointer(args)});
    check(seen == 122 && call(1, {last}), "remaining handler");
    host.invoke(imports[2].rva, std::array<uint64_t, 4>{0x2345});
    check(host.exitCode() == 0x2345, "unhandled guest exception");
}
void testUnwind() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"ntdll.dll", "RtlCaptureContext", 0x2100},
                    {"ntdll.dll", "RtlLookupFunctionEntry", 0x2108},
                    {"ntdll.dll", "RtlVirtualUnwind", 0x2110}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 3, "unwind link");
    uint64_t context[154]{}, stack[] = {0, 0, 0, 0, 0x3535, 0x9988}, loc[32]{}, frame = 0, data = 0,
                             image = 0;
    auto ptr = [](auto* a) { return reinterpret_cast<uint64_t>(a); };
    auto after = host.invoke(imports[0].rva, std::array{ptr(context)}).value();
    check(context[16] == ptr(context) && context[19] == after.r[4] && context[31] == 0,
          "caller capture");
    auto base = host.address(0), pc = base + 0x100c;
    guest_store(base + 60, 32, 128);
    guest_store(base + 128 + 24 + 112 + 24, 64, 0x0000000c00000400ULL);
    guest_store(base + 0x400, 64, 0x0000104000001000ULL);
    guest_store(base + 0x408, 32, 0x800);
    auto found = host.invoke(imports[1].rva, std::array{pc, ptr(&image), uint64_t{0}}).value().r[0];
    check(image == base && found == base + 0x400, "binary search pdata");
    // push rbx; sub rsp,32. Handler starts at RVA 0x1200.
    guest_store(base + 0x800, 64, 0x3001320500020509ULL);
    guest_store(base + 0x808, 32, 0x1200);
    auto walk = [&](uint64_t location) {
        return host
            .invoke(imports[2].rva, std::array{uint64_t{1}, base, location, found, ptr(context),
                                               ptr(&data), ptr(&frame), ptr(loc)})
            .value()
            .r[0];
    };
    context[19] = ptr(stack);
    check(walk(pc) == base + 0x1200 && data == base + 0x80c && frame == ptr(stack),
          "exception handler metadata");
    check(context[18] == 0x3535 && context[31] == 0x9988 && loc[19] == ptr(stack + 4) &&
              context[19] == ptr(stack + 6),
          "restore rbx and rip");
    context[19] = ptr(stack + 4);
    context[18] = 7;
    guest_store(pc, 16, 0xc35b); // pop rbx; ret
    check(!walk(pc) && context[18] == 0x3535 && context[31] == 0x9988 && data == 0,
          "partially executed epilogue");
    context[19] = ptr(stack + 4);
    context[18] = 7;
    guest_store(pc, 16, 0);
    guest_store(base + 0x800, 8, 7);
    check(!walk(pc) && context[18] == 7 && context[19] == ptr(stack + 4),
          "malformed unwind rollback");
}
void testRuntimeStrings() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {
        "WindowsCreateStringReference", "WindowsDuplicateString",      "WindowsGetStringRawBuffer",
        "WindowsStringHasEmbeddedNull", "WindowsGetStringLen",         "WindowsDeleteString",
        "WindowsIsStringEmpty",         "WindowsCompareStringOrdinal", "WindowsCreateString"};
    for (unsigned i = 0; i < names.size(); i++) {
        main.imports.push_back(
            {"api-ms-win-core-winrt-string-l1-1-0.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "winrt string imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    char16_t src[] = {u'X', 0, u'Y', 0};
    uint64_t header[3]{}, ref = 0, copy = 0, dup = 0;
    check(call(0, pointer(src), 2, pointer(header), pointer(&ref)) == 0x80000017,
          "runtime string terminator");
    check(!call(0, pointer(src), 3, pointer(header), pointer(&ref)) && call(2, ref) == pointer(src),
          "runtime string reference");
    check(!call(1, ref, pointer(&copy)) && copy != ref && !call(1, copy, pointer(&dup)) &&
              dup == copy,
          "runtime duplicate");
    src[2] = u'Z';
    uint32_t embedded = 0, n = 0;
    int32_t order = 0;
    check(!call(7, ref, copy, pointer(&order)) && order == 1 && call(4, dup) == 3 &&
              !call(3, dup, pointer(&embedded)) && embedded,
          "embedded null comparison");
    call(5, ref);
    call(5, copy);
    check(guest_load(call(2, dup, pointer(&n)) + 4, 16) == 'Y' && n == 3,
          "runtime duplicate lifetime");
    call(5, dup);
    check(!call(8, 0, 0, pointer(&copy)) && !copy && call(6, copy), "empty HSTRING");
}
void testApartments() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"CoInitializeEx", "CoUninitialize", "CoGetApartmentType",
                                  "RoInitialize",   "RoUninitialize", "CoCreateGuid",
                                  "StringFromGUID2"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"combase.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "apartment imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0) {
        return host.invoke(imports[i].rva, std::array{a, b}).value().r[0];
    };
    uint32_t type = 10, q = 15;
    check(!call(0) && call(3, 1) == 1 && call(0, 0, 2) == 0x80010106,
          "apartment nesting and conflict");
    call(1);
    check(!call(2, pointer(&type), pointer(&q)) && type == 1 && !q, "multithreaded apartment");
    bool isolated = false;
    std::jthread sta([&] {
        isolated = !call(3) && !call(2, pointer(&type), pointer(&q)) && !type;
        call(4);
    });
    sta.join();
    check(isolated, "thread local apartment");
    call(4);
    check(call(2, pointer(&type), pointer(&q)) == 0x800401f0, "final apartment release");
    uint8_t bytes[16]{};
    check(!call(5, pointer(bytes)) && (bytes[7] >> 4) == 4 && (bytes[8] >> 6) == 2,
          "GUID in Win64 layout");
    uint8_t fixed[16] = {0x78, 0x56, 0x34, 0x12, 0xcd, 0xab, 0xef, 0x90, 1, 2, 3, 4, 5, 6, 7, 8};
    char16_t text[39]{};
    auto format = [&](uint64_t size) {
        return host.invoke(imports[6].rva, std::array{pointer(fixed), pointer(text), size})
            .value()
            .r[0];
    };
    check(!format(38) && !text[0] && format(39) == 39 &&
              std::u16string_view(text) == u"{12345678-ABCD-90EF-0102-030405060708}",
          "GUID text layout");
}
void testRvaSuffix() {
    uint8_t bytes[] = {0xff, 0xe1, 0x90, 0xc3, 0x6f, 0x10, 0x00, 0x00};
    auto valid = martini::cpu::lift(bytes, 0x106c);
    check(valid.failure.empty() && valid.instructions == 3, "known local jump table");
    uint8_t indexed[] = {0x0f, 0xb6, 0x8c, 0x08, 0x74, 0x10, 0x00, 0x00, 0xff, 0xe1,
                         0xc3, 0x90, 0x6e, 0x10, 0,    0,    0,    0,    0};
    // MOVZX references a selector table directly after the RVA array.
    auto mapped = martini::cpu::lift(indexed, 0x1064);
    check(mapped.failure.empty(), "padded selector table");
    indexed[17] = 1;
    check(!martini::cpu::lift(indexed, 0x1064).failure.empty(), "selector bound");
    bytes[4] = 0x6d;
    check(!martini::cpu::lift(bytes, 0x106c).failure.empty(), "mid-instruction table target");
}
void testConditions() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"AcquireSRWLockExclusive",
                                  "ReleaseSRWLockExclusive",
                                  "SleepConditionVariableSRW",
                                  "WakeConditionVariable",
                                  "GetLastError",
                                  "AcquireSRWLockShared",
                                  "ReleaseSRWLockShared",
                                  "TryAcquireSRWLockExclusive",
                                  "TryAcquireSRWLockShared"};
    for (unsigned i = 0; i < names.size(); i++) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "condition variable imports");
    auto call = [&](unsigned i, uint64_t a = 15, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    bool ready = false;
    call(0);
    std::jthread signal([&] {
        call(0);
        ready = true;
        call(3, 16);
        call(1);
    });
    auto woke = call(2, 16, 15, 3000, 0);
    auto observed = ready;
    call(1);
    signal.join();
    check(woke && observed, "atomic release and wake");
    call(5);
    check(!call(2, 16, 15, 0, 1) && call(4) == 1460, "shared timeout");
    bool readers = false;
    std::jthread reader([&] {
        readers = !call(7) && call(8);
        if (readers) {
            call(6);
        }
    });
    reader.join();
    call(6);
    check(readers, "shared reacquired after timeout");
}
void testAddressWaits() {
    xbox::Image main;
    main.size = 0x3000;
    main.imports = {{"kernel32.dll", "WaitOnAddress", 0x2100},
                    {"kernel32.dll", "WakeByAddressSingle", 0x2108},
                    {"kernel32.dll", "WakeByAddressAll", 0x2110}};
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == 3, "address wake imports");
    alignas(4096) uint64_t cells[513] = {};
    uint64_t compare = 1;
    auto wait = [&](uint64_t n, uint64_t ms) {
        return host.invoke(imports[0].rva, std::array{pointer(cells), pointer(&compare), n, ms});
    };
    check(wait(8, 0)->r[0] && !wait(3, 0)->r[0], "changed and invalid words");
    compare = 0;
    check(!wait(1, 0)->r[0], "immediate timeout");
    std::atomic<bool> done = false;
    std::jthread worker([&] { done = wait(4, 2000)->r[0] != 0; });
    auto wake = [&](unsigned method, uint64_t* addr) {
        host.invoke(imports[method].rva, std::array{pointer(addr)});
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    wake(2, cells + 512);
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    check(!done, "unrelated address on the same queue");
    for (int retry = 0; retry < 100 && !done; ++retry) {
        wake(1, cells);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    worker.join();
    check(done, "single address waiter");
    std::jthread blocked([&] { done = !wait(8, UINT32_MAX); });
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    host.requestExit(7);
    blocked.join();
    check(done, "shutdown during address wait");
}
void testExitWakes() {
    xbox::Image main;
    main.size = 0x3000;
    constexpr std::array names = {"Sleep", "WaitForSingleObject", "CreateEventW",
                                  "AcquireSRWLockExclusive", "SleepConditionVariableSRW"};
    for (unsigned i = 0; i < names.size(); ++i) {
        main.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(main);
    host.attach(imports);
    check(host.link(main) == names.size(), "termination wait imports");
    auto event = host.invoke(imports[2].rva, std::array<uint64_t, 4>{}).value().r[0];
    std::atomic_uint ready = 0;
    auto call = [&](unsigned i, uint64_t a, uint64_t b = 0, uint64_t c = 0) {
        ++ready;
        return host.invoke(imports[i].rva, std::array<uint64_t, 4>{a, b, c, 0});
    };
    bool first = false, second = false, third = false;
    std::jthread a([&] { first = !call(0, 2000); });
    std::jthread b([&] { second = !call(1, event, 2000); });
    std::jthread c([&] {
        call(3, 10);
        third = !call(4, 11, 10, 2000);
    });
    while (ready < 4) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    auto start = std::chrono::steady_clock::now();
    host.requestExit(7);
    host.requestExit(8);
    a.join();
    b.join();
    c.join();
    check(first && second && third && host.exitCode() == 7,
          "exit propagates through outstanding waits");
    check(std::chrono::steady_clock::now() - start < std::chrono::seconds(1),
          "interrupted waits should not time out");
}
void testWaits() {
    xbox::Image image;
    image.size = 0x3000;
    constexpr std::array names = {
        "CreateEventW",        "SetEvent",         "ResetEvent",
        "CreateSemaphoreW",    "ReleaseSemaphore", "WaitForMultipleObjects",
        "WaitForSingleObject", "CloseHandle",      "GetLastError",
        "CreateMutexA",        "ReleaseMutex"};
    for (unsigned i = 0; i < names.size(); i++) {
        image.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(image);
    host.attach(imports);
    check(host.link(image) == names.size(), "synchronization imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c, d}).value().r[0];
    };
    uint64_t event = call(0, 0, 0, 1), gate = call(3, 0, 0, 2);
    const uint64_t pair[]{event, gate};
    auto address = reinterpret_cast<uint64_t>(pair);
    check(call(5, 2, address, 1) == 258 && call(6, event) == 0 && call(6, event) == 258,
          "wait-all rollback and auto release");
    int previous = -1;
    check(call(4, gate, 2, reinterpret_cast<uint64_t>(&previous)) == 1 && previous == 0,
          "release count");
    check(call(4, gate, 1) == 0 && call(8) == 298, "semaphore limit");
    check(call(5, 2, address) == 1, "wait-any index");
    std::jthread signal([&]() { call(1, event); });
    check(call(5, 2, address, 1, 2000) == 0 && call(6, gate) == 258, "wait-all consumption");
    signal.join();
    auto mutex = call(9, 0, 1);
    check(call(6, mutex) == 0 && call(10, mutex) && call(10, mutex), "recursive mutex");
    check(!call(10, mutex) && call(8) == 288, "mutex released without ownership");
    check(call(7, event) && call(6, event) == UINT32_MAX && call(8) == 6, "stale handle");
}
thread_local unsigned callOrder;
void testStartup() {
    xbox::Image image;
    image.size = 0x3000;
    constexpr std::array names = {"_initterm_e",
                                  "_initterm",
                                  "_initialize_onexit_table",
                                  "_register_onexit_function",
                                  "_execute_onexit_table",
                                  "GetSystemTimeAsFileTime",
                                  "GetSystemTime",
                                  "IsProcessorFeaturePresent"};
    for (unsigned i = 0; i < names.size(); i++) {
        image.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(image);
    host.attach(imports);
    check(host.link(image) == names.size(), "startup imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0) {
        return host.invoke(imports[i].rva, std::array{a, b}).value().r[0];
    };
    auto one = host.method(
        ">w", +[]() {
            callOrder = callOrder * 10 + 1;
            return 0;
        });
    auto two = host.method(
        ">w", +[]() {
            callOrder = callOrder * 10 + 2;
            return 7;
        });
    auto initializers = std::array<uint64_t, 4>{one, 0, two, one};
    auto start = reinterpret_cast<uint64_t>(initializers.data());
    callOrder = 0;
    check(call(0, start, start + 32) == 7 && callOrder == 12, "initializer stopped at failure");
    callOrder = 0;
    call(1, start, start + 32);
    check(callOrder == 121, "C++ initializer order");
    uint64_t table[3]{};
    auto exitTable = reinterpret_cast<uint64_t>(table);
    check(call(2, exitTable) == 0 && call(3, exitTable, one) == 0 && call(3, exitTable, two) == 0,
          "exit registration");
    callOrder = 0;
    check(call(4, exitTable) == 0 && callOrder == 21, "reverse exit order");
    check(call(4, exitTable) == 0 && callOrder == 21, "exit callbacks consumed");
    uint64_t time = 0;
    uint16_t clock[8]{};
    call(5, reinterpret_cast<uint64_t>(&time));
    call(6, reinterpret_cast<uint64_t>(clock));
    check(time >= 116444736000000000ULL && clock[0] >= 2020 && clock[1] <= 12 && clock[2] < 7,
          "Windows date fields");
    check(call(7, 40) && !call(7, 41), "AVX2 but not AVX512");
}
void testArguments() {
    xbox::Image image;
    image.size = 0x3000;
    constexpr std::array names = {"__p___argc",
                                  "__p___argv",
                                  "__p___wargv",
                                  "GetCommandLineW",
                                  "_configure_narrow_argv",
                                  "_initialize_narrow_environment",
                                  "SetEnvironmentVariableW",
                                  "GetEnvironmentVariableA",
                                  "_wgetenv",
                                  "GetLastError",
                                  "GetEnvironmentVariableW"};
    for (unsigned i = 0; i < names.size(); i++) {
        image.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(image, {}, "München demo.exe");
    host.attach(imports);
    check(host.link(image) == names.size(), "process imports");
    auto call = [&](unsigned i, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        return host.invoke(imports[i].rva, std::array{a, b, c}).value().r[0];
    };
    check(call(4, 1) == 0 && call(5) == 0 && *reinterpret_cast<int*>(call(0)) == 1,
          "CRT argument initialization");
    auto** argv = *reinterpret_cast<char***>(call(1));
    auto** wide = *reinterpret_cast<char16_t***>(call(2));
    check(!argv[1] && !wide[1] && std::string_view(argv[0]) == "München demo.exe" &&
              std::u16string_view(wide[0]) == u"München demo.exe",
          "UTF-16 arguments");
    check(std::u16string_view(reinterpret_cast<char16_t*>(call(3))) == u"\"München demo.exe\"",
          "quoted command line");
    auto ptr = [](auto* p) { return reinterpret_cast<uint64_t>(p); };
    constexpr auto* key = u"MARTINI_GUEST_LOCAL_TEST";
    auto lower = ptr("martini_guest_local_test");
    check(call(6, ptr(key), ptr(u"pâté")) == 1 && call(7, lower) == 7, "environment query bytes");
    char out[8]{};
    check(call(7, lower, ptr(out), sizeof(out)) == 6 && std::string_view(out) == "pâté" &&
              call(10, ptr(key)) == 5,
          "wide environment query");
    check(call(6, ptr(key)) == 1 && !call(8, ptr(key)) && !call(7, lower) && call(9) == 203,
          "unset variable");
}
void testEnvironment() {
    xbox::Image image;
    image.size = 0x3000;
    image.tls = {0x1000, 8, 56, 0x2000, 64};
    constexpr std::array names = {"GetLastError",
                                  "SetLastError",
                                  "GetCurrentProcessId",
                                  "GetCurrentThreadId",
                                  "QueryPerformanceFrequency",
                                  "QueryPerformanceCounter",
                                  "GetTickCount64",
                                  "GetTickCount",
                                  "Sleep",
                                  "TlsAlloc",
                                  "TlsFree",
                                  "TlsGetValue",
                                  "TlsSetValue"};
    for (unsigned i = 0; i < names.size(); ++i) {
        image.imports.push_back({"kernel32.dll", names[i], 0x2100 + 8 * i});
    }
    xbox::Host host(image);
    host.attach(imports);
    check(host.link(image) == names.size(), "system import link");
    SystemCalls call{host};
    auto gs = host.invoke(imports[0].rva)->gs;
    check(guest_load(gs + 0x40, 64) == uint64_t(getpid()) && call(2) == uint64_t(getpid()),
          "process ID");
    check(call(3) == guest_load(gs + 0x48, 64) && call(3), "thread ID");
    check(guest_load(guest_load(gs + 0x60, 64) + 16, 64) == host.address(0), "process image base");
    auto block = guest_load(guest_load(gs + 0x58, 64), 64);
    check(block && block % 64 == 0 && !guest_load(block + 56, 64), "TLS block");
    call(1, 71);
    check(guest_load(gs + 0x68, 32) == 71 && call(0) == 71, "TEB last error");
    uint64_t time = 0;
    auto p = reinterpret_cast<uint64_t>(&time);
    check(call(4, p) && time == 1000000000, "counter frequency");
    check(call(5, p), "counter");
    auto before = time;
    call(8, 1);
    check(call(5, p) && time > before && call(6) >= time / 1000000, "counter monotonicity");
    testTLS(call);
}
void testMaskedPage(xbox::Host& host) {
    const auto page = static_cast<size_t>(getpagesize());
    void* memory = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(memory != MAP_FAILED, "allocate guard pages");
    auto boundary = reinterpret_cast<uint64_t>(memory) + page;
    check(mprotect(reinterpret_cast<void*>(boundary), page, PROT_NONE) == 0, "protect second page");
    auto run = [&](uint32_t rva, uint64_t pointer, uint64_t mask, uint64_t value = 0) {
        return host.invoke(rva, std::array{pointer, mask, value}, 6).value();
    };
    guest_store(boundary - 4, 32, 0xcafe);
    auto loaded = run(0x2280, boundary - 4, 1u << 31);
    check(loaded.x[0].q[0] == 0xcafe && loaded.x[0].q[1] == 0, "masked off crossing load");
    run(0x2290, boundary - 8, 1ULL << 63, 9876);
    run(0x2290, boundary - 8, 1, 333);
    check(guest_load(boundary - 8, 64) == 9876, "masked off crossing store");
    check(run(0x2280, boundary, 0).x[0].q[0] == 0, "inactive masked load");
    check(munmap(memory, 2 * page) == 0, "unmap guard pages");
}
void testExtract(xbox::Host& host) {
    // 32-bit memory source, byte-granularity start/length selectors and R8D control.
    std::array<uint32_t, 3> source = {0x12489811, 0x829531ff, 0xa5000021};
    auto extract = [&](uint64_t control) {
        return host.invoke(0x2420, std::array<uint64_t, 3>{pointer(source.data()), 1, control})
            .value()
            .r[0];
    };
    check(extract((9 << 8) | 15) == ((source[1] >> 15) & 511), "indexed extract");
    check(extract((63 << 8) | 30) == 2 && extract((8 << 8) | 32) == 0 && extract(3) == 0,
          "extract boundaries");
}
void testBitStrings(xbox::Host& host) {
    host.attach(endian);
    auto round = [&](uint32_t rva, uint64_t a, uint64_t b) {
        return host.invoke(rva, std::array{a, b}, 3).value().x[0].q[0];
    };
    check(round(0x2430, 0xffff00010000, 0xffff00020001) == 0xffff00020001, "rounded word average");
    check(round(0x2440, 0xff0100, 0xff0201) == 0xff0201, "rounded byte average");
    check(round(0x2450, 0x0203ffffffff, 0x050780807f7f) == 0x001f80007fff,
          "signed byte multiply-add saturation");
    auto flags = host.invoke(0x2460, std::array<uint64_t, 2>{1, 2}).value().r[0];
    check(flags == 0x297, "save and restore status bits");
    uint8_t bytes[] = {3, 4, 5, 6};
    uint32_t ints[] = {33, 33, 1, 33};
    auto found = host.invoke(0x2470, std::array<uint64_t, 3>{4, pointer(bytes), 5}).value();
    check(found.r[0] == 1 && found.r[1] == 1 && found.r[7] == pointer(bytes + 3), "REPNE SCASB");
    auto mismatch = host.invoke(0x2480, std::array<uint64_t, 3>{4, pointer(ints), 33}).value();
    check(!mismatch.r[0] && mismatch.r[1] == 1 && mismatch.r[7] == pointer(ints + 3), "REPE SCASD");
    testExtract(host);
    uint64_t words[] = {1ULL << 63, 0, 9};
    auto reset = [&](uint64_t bit) {
        return host.invoke(0x22e0, std::array{reinterpret_cast<uint64_t>(&words[1]), bit})
            .value()
            .r[0];
    };
    check(reset(-1) == 1 && words[0] == 0 && reset(-1) == 0, "negative bit offset");
    check(reset(67) == 1 && words[2] == 1, "positive bit offset");
    check(host.invoke(0x22f0, std::array<uint64_t, 1>{0x8000000000000033}).value().r[0] == 5,
          "popcount");
    auto pointer = reinterpret_cast<uint64_t>(&words[2]);
    check(host.invoke(0x2400, std::array{pointer}).value().r[0] == 1ULL << 56, "movbe");
    check(host.invoke(0x2410, std::array<uint64_t, 1>{0x8000}).value().r[0] == 0xffff8000, "cwde");
}
extern "C" const GuestEntry simd[31];
void testVectorInputs(xbox::Host& host) {
    host.attach(simd);
    uint64_t rhs[4]{7, 0, 0, 0};
    auto op = [&](uint32_t rva) {
        std::array<uint64_t, 3> args{reinterpret_cast<uint64_t>(rhs), UINT64_MAX, 7};
        return host.invoke(rva, args, 6).value().x[0].q[0];
    };
    check(op(0x2970) == UINT64_MAX && op(0x2980) == UINT64_MAX, "signed min and unsigned max");
    check(op(0x2990) == 7 && op(0x29a0) == 7, "unsigned min and signed max from memory");
    auto convert = [&](uint32_t rva, auto value) {
        return host.invoke(rva, std::array{reinterpret_cast<uint64_t>(&value)}).value().r[0];
    };
    check(convert(0x29b0, -3.75) == uint64_t(-3) && convert(0x29c0, -3.5) == uint64_t(-4),
          "memory double truncation and rounding");
    check(convert(0x29d0, -3.75f) == uint32_t(-3) && convert(0x29e0, 2.5f) == 2,
          "memory float zero extension and ties to even");
}
void testVector(xbox::Host& host) {
    host.attach(lanes);
    auto run = [&](uint32_t rva, uint64_t a, uint64_t b = 0, uint64_t mask = 0) {
        return host.invoke(rva, std::array{a, b, mask}, 7).value();
    };
    check(run(0x2200, 0xff00005502010080).r[0] == 129, "pmovmskb");
    auto four = std::bit_cast<uint32_t>(4.0f);
    check(run(0x2210, four).x[0].f[0] == 0x1.ffep-2f, "reciprocal square root");
    check(run(0x2220, 0x0000000500000006, 0x0000000700000008, 0x80000000).x[0].q[0] ==
              0x0000000500000008,
          "blend by sign");
    check(run(0x2230, 0xfffffff800000008).x[0].q[0] == 0xffffffff00000001, "arithmetic shift");
    auto wide = run(0x2240, 0x7f80);
    check(wide.x[0].q[0] == uint64_t(-128) && wide.x[0].q[1] == 127, "wide sign extension");
    auto disjoint = run(0x2250, 1, 0x80000001);
    check(disjoint.r[0] == 1 && disjoint.r[2] == 0, "test sign bit only");
    check(run(0x2260, four).x[0].f[0] == 0x1.ffep-3f, "reciprocal");
    check(run(0x2270, 0x1234567800000001).x[0].q[0] == 0x1234567812345678, "duplicate odd lanes");
    check((run(0x22a0, 0x44332211, 0x80010302).x[0].q[0] & 0xffffffff) == 0x00224433,
          "byte shuffle");
    check(run(0x22b0, 0x0004000300020001).x[0].q[0] == 0x0001000200030004, "word shuffle");
    check(run(0x22c0, 0xffffffff00000020, 0x0000002000000003).x[0].q[0] == 4, "shift out of range");
    check(run(0x22d0, 0x0010ffff, 0xffff0010).x[0].q[0] == 0xffffffff, "unsigned lane maximum");
    testMaskedPage(host);
    testBitStrings(host);
}
void testAtomics(xbox::Host& host) {
    uint64_t shared = 27;
    auto pointer = reinterpret_cast<uint64_t>(&shared);
    auto exchange = host.invoke(0x1900, std::array<uint64_t, 2>{pointer, 16}).value();
    check(shared == 16 && exchange.r[0] == 27, "xchg");
    auto equal = host.invoke(0x1a00, std::array<uint64_t, 3>{pointer, 16, 5}).value();
    check(shared == 5 && equal.r[0] == 16, "cmpxchg success");
    auto unequal = host.invoke(0x1a00, std::array<uint64_t, 3>{pointer, 16, 1}).value();
    check(shared == 5 && unequal.r[0] == 5, "cmpxchg failure");
    auto increment = host.invoke(0x1b00, std::array{pointer}).value();
    check(shared == 6 && increment.r[0] == 6, "atomic inc");
}
void testExecution() {
    xbox::Image image;
    image.size = 0x3000;
    image.imports = {{"synthetic", "combine", 0x2000}, {"synthetic", "numeric", 0x2008}};
    xbox::Host host(image);
    host.attach(fixtures);
    host.attach(branches);
    check(host.invoke(0x2300, std::array{host.address(0x2350)}).value().r[0] == 1,
          "first switch case");
    check(host.invoke(0x2300, std::array{host.address(0x2390)}).value().r[0] == 2,
          "second switch case");
    check(!host.invoke(0x2300, std::array{host.address(0x2391)}), "misaligned indirect branch");
    host.bind("combine", "iiiii>i", combine);
    host.bind("numeric", "dbfhd>d", numeric);
    check(host.link(image) == 2, "failed to link imports");
    const std::array<uint64_t, 5> args = {1, 2, 3, 4, 5};
    check(host.invoke(0x1100, args).value().r[0] == 54321, "native call or stack argument failed");
    for (uint64_t count = 0; count <= 100; ++count) {
        auto result = host.invoke(0x1400, std::array{count});
        check(result.value().r[0] == count * (count + 1) / 2, "translated call/branch failed");
    }
    auto teb = host.invoke(0x1300).value();
    check(teb.r[0] == teb.gs && teb.gs, "GS access");
    check(host.invoke(0x1200, std::array<uint64_t, 2>{0xffffffff, 0x3377}).value().r[0] == 0x4277,
          "signed comparison");
    const std::array<uint64_t, 5> fp = {std::bit_cast<uint64_t>(1.25), 0x102,
                                        std::bit_cast<uint32_t>(2.5f), 65539,
                                        std::bit_cast<uint64_t>(4.5)};
    auto result = host.invoke(0x1500, fp, 0b10101).value();
    check(std::bit_cast<double>(result.x[0].q[0]) == 13.25, "mixed floating point ABI");
    const std::array<uint64_t, 2> floats = {std::bit_cast<uint32_t>(2.25f),
                                            std::bit_cast<uint32_t>(4.5f)};
    auto sum = host.invoke(0x1600, floats, 3).value();
    check(sum.x[0].f[0] == 6.75f, "scalar AVX result");
    auto cleared = host.invoke(0x1700, floats, 3).value();
    check(cleared.x[0].q[0] == 0 && cleared.high[0].q[0] == 0, "AVX zero");
    auto division = host.invoke(0x1800, std::array<uint64_t, 2>{uint64_t(-21), 4}).value();
    check(division.r[0] == uint64_t(-5) && division.r[2] == uint64_t(-1), "integer division");
    check(!host.invoke(0x1800, std::array<uint64_t, 2>{8, 0}), "division by zero");
    testVector(host);
    testVectorInputs(host);
    testAtomics(host);
    auto fused =
        host.invoke(0x1c00, std::array<uint64_t, 3>{floats[0], floats[1], floats[0]}, 7).value();
    check(fused.x[0].f[0] == 12.375f, "fused multiply add");
    check(!host.invoke(0x1590), "unresolved call should fail");
}
void testCarry(unsigned a, unsigned b) {
    unsigned add = GUEST_CARRY, sub = GUEST_CARRY;
    int x = int8_t(a), y = int8_t(b);
    check(guest_carry(a, b, 8, 0, &add) == uint8_t(a + b + 1), "ADC result");
    check(guest_carry(a, b, 8, 1, &sub) == uint8_t(a - b - 1), "SBB result");
    check(bool(add & GUEST_CARRY) == (a + b + 1 > 255) && bool(sub & GUEST_CARRY) == (a <= b),
          "ADC/SBB carry");
    check(bool(add & GUEST_OVERFLOW) == (x + y + 1 > 127 || x + y + 1 < -128), "ADC overflow");
    check(bool(sub & GUEST_OVERFLOW) == (x - y - 1 > 127 || x - y - 1 < -128), "SBB overflow");
}
void testFlags() {
    for (unsigned a = 0; a < 256; ++a) {
        for (unsigned b = 0; b < 256; ++b) {
            testCarry(a, b);
            auto add = guest_arithmetic(a, b, a + b, 8, 0),
                 sub = guest_arithmetic(a, b, a - b, 8, 1);
            auto sa = static_cast<int8_t>(a), sb = static_cast<int8_t>(b);
            check(bool(add & GUEST_CARRY) == (a + b > 255) && bool(sub & GUEST_CARRY) == (a < b),
                  "carry");
            check(bool(add & GUEST_OVERFLOW) == (sa + sb > 127 || sa + sb < -128), "add overflow");
            check(bool(sub & GUEST_OVERFLOW) == (sa - sb > 127 || sa - sb < -128), "sub overflow");
            check(bool(add & GUEST_AUXILIARY) == ((a & 15) + (b & 15) > 15) &&
                      bool(sub & GUEST_AUXILIARY) == ((a & 15) < (b & 15)),
                  "auxiliary carry");
            check(bool(sub & GUEST_ZERO) == (a == b), "zero");
        }
    }
}
void testCallTargets() {
    auto left = +[](GuestDispatch*, GuestCpu* cpu) {
        cpu->r[0] = 23;
        return 0;
    };
    auto right = +[](GuestDispatch*, GuestCpu* cpu) {
        cpu->r[0] = 45;
        return 0;
    };
    std::array<GuestEntry, 6> entries = {
        {{1024, right}, {0, left}, {32, right}, {1008, left}, {31, right}, {4096, left}}};
    xbox::AlignedTargets table;
    table.build(entries, 0x2000);
    for (unsigned i = 0; i < 0x2000; i++) {
        auto it = std::ranges::find(entries, i, &GuestEntry::rva);
        auto expected = (i & 15) || it == entries.end() ? nullptr : it->function;
        check(table.find(i) == expected, "alignment and target bitmap");
    }
    check(!table.find(UINT64_MAX - 15), "out-of-module target");
    xbox::Image main;
    main.size = 0x2000;
    xbox::Host host(main);
    host.attach(entries);
    std::array<GuestEntry, 2> extra = {{{1025, left}, {16, right}}};
    host.attach(extra);
    check(host.invoke(31)->r[0] == 45 && host.invoke(1024)->r[0] == 45 &&
              host.invoke(1025)->r[0] == 23 && host.invoke(16)->r[0] == 45,
          "aligned, unaligned and supplemental targets");
    bool duplicate = false;
    try {
        host.attach(entries);
    } catch (const std::runtime_error&) {
        duplicate = true;
    }
    check(duplicate, "duplicate precompiled entries");
}
void testImage(const char* exportFixture) {
    std::vector<uint8_t> file(0x600);
    auto put = [&](size_t at, uint32_t value) { std::memcpy(file.data() + at, &value, 4); };
    put(0, 0x5a4d);
    put(0x3c, 0x80);
    put(0x80, 0x4550);
    put(0x84, 0x18664);
    put(0x94, 240);
    constexpr size_t header = 0x98, section = header + 240;
    put(header, 0x20b);
    put(header + 16, 0x1000);
    put(header + 24, 0x400000);
    put(header + 56, 0x2000);
    put(header + 60, 0x200);
    put(header + 108, 16);
    put(section + 8, 0x400);
    put(section + 12, 0x1000);
    put(section + 16, 0x400);
    put(section + 20, 0x200);
    put(section + 36, 0x60000020);
    put(header + 112 + 5 * 8, 0x1100);
    put(header + 112 + 5 * 8 + 4, 12);
    put(0x300, 0x1000);
    put(0x304, 12);
    put(0x308, 0xa050);
    put(0x250, 0x401010);
    put(0x200, 0x2ab8); // mov eax, 42
    // Tail jump to RET, deliberately skipping the other routine's MOV.
    put(0x205, 0x0eeb);
    put(0x210, 0x63b8);
    put(0x215, 0xc3);
    put(header + 112 + 3 * 8, 0x1120);
    put(header + 112 + 3 * 8 + 4, 12);
    put(0x320, 0x1010);
    put(0x324, 0x1016);
    put(0x328, 0x1130);
    put(0x330, 1);
    if (exportFixture) {
        std::ofstream out(exportFixture, std::ios::binary);
        check(bool(out.write(reinterpret_cast<const char*>(file.data()), file.size())),
              "write fixture");
    }
    const auto image = xbox::Image::parse(file);
    check(image.executable(0x1000) && image.bytes(0x13ff, 2).empty(), "section bounds");
    auto functions = cpu::discover(image);
    check(functions.size() == 2, "entry and relocation seeds");
    xbox::Host host(image);
    check(guest_load(host.address(0x1050), 64) == host.address(0x1010), "DIR64 relocation");
    auto coverage = cpu::translate(image, functions, nullptr);
    check(coverage.lifted == 2 && coverage.total == 2 && coverage.additional == 1,
          "coverage with one interior entry");
    put(0x205, 0x0deb);
    check(cpu::innerEntries(xbox::Image::parse(file), functions).empty(),
          "reject branch into immediate");
    put(0x304, 0x2000);
    try {
        xbox::Image::parse(file);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid relocation accepted");
}
void testCpuTranslation() {
    testFlags();
    testCallTargets();
    testImage(nullptr);
    testExecution();
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--make-fixture") {
            testImage(argv[2]);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-translation") {
            testCpuTranslation();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--game-input") {
            testMouseLook();
            testGameInput();
            testInputHandoff();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--metal-queue") {
            testFirstBindBudget();
            testMaterialTextures();
            testMaterialLodBias();
            testDescriptorHandoff();
            testMetalQueue(false);
            testMetalQueue(true);
            return 0;
        }
        testEnvironment();
        testCRuntime();
        testLibraries();
        testMissingImports(xbox::Host::Unimplemented::trap);
        testMissingImports(xbox::Host::Unimplemented::zero);
        testModuleOrder();
        testNotifications();
        testModuleLookup();
        testWaits();
        testConditions();
        testApartments();
        testRuntimeStrings();
        testDsp();
        testOpus();
        testResolver();
        testLoopback();
        testRpcGuids();
        testTimeFormats();
        testOfflineHttp();
        testRandom();
        testProcessor();
        testAudio();
        testRvaSuffix();
        testExitWakes();
        testAddressWaits();
        testUnwind();
        testHandlers();
        testExit();
        testMaterialTextures();
        testMaterialLodBias();
        testDescriptorHandoff();
        testBufferDecodes();
        testBufferRetirement();
        testHandleWords();
        testViewSlots();
        testTexture(false);
        testTexture(true);
        validateFootprints();
        testFirstBindBudget();
        testMetalQueue(false);
        testMetalQueue(true);
        testFormatting();
        testCrtFiles();
        testDirectoryScan();
        testStorage();
        testClearValues();
        testAttachments();
        testMouseLook();
        testGameInput();
        testInputHandoff();
        testDates();
        testPhysicalPages();
        testReservations();
        testHostStartup();
        testWorker();
        testNestedStack();
        testCallbacks();
        testConsoleMemory();
        testHeap();
        testWindowsText();
        testStartup();
        testArguments();
        testCpuTranslation();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
