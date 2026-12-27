#include "cpu_translation/lift_to_c.hpp"
#include "xbox_host/import_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <zlib.h>

namespace {
using namespace martini;
int auditImports(const xbox::Image& image) {
    xbox::Host host(image);
    size_t bound = host.link(image);
    std::map<std::string, size_t> missing;
    for (const auto& item : image.imports) {
        if (!guest_load(host.address(item.slot), 64)) {
            ++missing[item.module];
        }
    }
    std::cout << "bound=" << bound << " imports=" << image.imports.size()
              << " missing_modules=" << missing.size() << '\n';
    for (auto& [key, count] : missing) {
        std::cout << key << ' ' << count << '\n';
    }
    return 0;
}
// A diagnostic build starts at the title TLS callbacks and entry point. The
// normal translator still emits the entire image. Missing dynamic destinations
// stop the probe and can be supplied as extra roots on the next iteration.
std::vector<xbox::Function> startup(const xbox::Image& image,
                                    const std::vector<xbox::Function>& all) {
    std::set<uint32_t> seen;
    std::vector<uint32_t> pending;
    auto add = [&](uint32_t rva) {
        if (!rva || seen.contains(rva)) {
            return;
        }
        auto it = std::ranges::lower_bound(all, rva, {}, &xbox::Function::begin);
        if (it != all.end() && it->begin == rva && !it->parent) {
            pending.push_back(rva);
            seen.insert(rva);
        }
    };
    add(image.entry);
    for (auto cb : image.callbacks) {
        add(cb);
    }
    uint32_t extra;
    while (std::cin >> extra) {
        add(extra);
    }
    const auto visitLimit = pending.size() + 640;
    for (size_t i = 0; i < pending.size() && i < visitLimit; ++i) {
        auto it = std::ranges::lower_bound(all, pending[i], {}, &xbox::Function::begin);
        auto bytes = image.bytes(it->begin, it->end - it->begin);
        cpu::Instruction ins;
        while (!bytes.empty() && ins.decode(bytes)) {
            add(ins.target(it->end - bytes.size()));
            bytes = bytes.subspan(ins.op.length);
        }
    }
    std::vector<xbox::Function> result;
    std::ranges::copy_if(all, std::back_inserter(result),
                         [&](const auto& f) { return seen.contains(f.begin) || f.parent; });
    return result;
}
int printExtents(const xbox::Image& image, const std::vector<xbox::Function>& functions,
                 std::string_view command) {
    if (command == "interiors") {
        for (auto& [owner, entries] : cpu::innerEntries(image, functions)) {
            for (auto pc : entries) {
                std::cout << owner << ' ' << pc << '\n';
            }
        }
        return std::cout ? 0 : 1;
    }
    {
        for (const auto& function : functions) {
            std::cout << function.begin << ' ' << function.end << '\n';
        }
        return std::cout ? 0 : 1;
    }
}
int printReport(const xbox::Image& image, const cpu::Coverage& report) {
    std::cerr << "sections=" << image.sections.size() << " imports=" << image.imports.size()
              << " relocations=" << image.relocations.size() << " tls=" << image.callbacks.size()
              << " functions=" << report.total << " emitted=" << report.lifted
              << " additional=" << report.additional << " instructions=" << report.instructions
              << '\n';
    std::vector<std::pair<size_t, std::string>> failures;
    for (auto& [key, count] : report.failures) {
        failures.emplace_back(count, key);
    }
    std::ranges::sort(failures, std::greater{});
    for (size_t i = 0; i < std::min<size_t>(16, failures.size()); ++i) {
        std::cerr << failures[i].second << '=' << failures[i].first << '\n';
    }
    if (!std::cout) {
        throw std::runtime_error("cannot write generated C");
    }
    return report.failures.empty() ? 0 : 3;
}
// BareMetalVI loader/resolution.rs, Series S with its separate 4K interface plane.
// Translate only the affected functions, so changing a display setting does not
// require rebuilding the other ~440,000 entries. The source image is read-only.
struct Display {
    uint32_t width = 1920, height = 1080, kind = 6;
    float scale = 0.6667f;
    static Display requested() {
        Display d;
        if (const char* size = std::getenv("BAREMETAL_OUTPUT")) {
            constexpr std::pair<uint32_t, uint32_t> modes[]{
                {1280, 720}, {1664, 936}, {1920, 1080}, {2560, 1440}, {3840, 2160}};
            auto match = std::ranges::find_if(modes, [size](auto mode) {
                return std::to_string(mode.first) + "x" + std::to_string(mode.second) == size;
            });
            if (match == std::end(modes)) {
                throw std::invalid_argument("unsupported Series S output size");
            }
            d.width = match->first;
            d.height = match->second;
        }
        if (const char* text = std::getenv("BAREMETAL_RENDER_SCALE")) {
            char* end = nullptr;
            d.scale = std::strtof(text, &end);
            if (*end || !(d.scale >= 0.5f && d.scale <= 1.0f)) {
                throw std::invalid_argument("render scale must be in [0.5, 1]");
            }
        }
        if (const char* text = std::getenv("BAREMETAL_UPSCALER")) {
            std::string_view kind(text);
            if (kind != "6" && kind != "7") {
                throw std::invalid_argument("expected upscaler 6 or 7");
            }
            d.kind = kind == "6" ? 6 : 7;
        }
        return d;
    }
    uint32_t poolSize() const {
        auto tiles = [](unsigned w, unsigned h) { return ((w + 127) / 128) * ((h + 127) / 128); };
        auto bytes = 2 * (tiles(width, height) + tiles(3840, 2160)) * 65536;
        return (bytes + 0x1fffff) & ~0x1fffffu;
    }
    void configure(uint32_t begin, std::span<uint8_t> code) const {
        auto write = [&](uint32_t rva, uint32_t value) {
            std::memcpy(code.data() + (rva - begin), &value, sizeof(value));
        };
        switch (begin) {
        case 0x7e93f0:
            code[0] = 0xb8; // Return the chosen upscaler.
            write(begin + 1, kind);
            code[5] = 0xc3;
            break;
        case 0x28f1e70:
            write(0x28f1e7e, std::bit_cast<uint32_t>(scale));
            break;
        case 0x247ad10:
            write(0x247ad46, poolSize());
            write(0x247ad4b, poolSize());
            if (width != 3840) {
                // The original assertion assumes a fixed-size 4K allocation.
                code[0x247af2b - begin] = 0xeb;
            }
            break;
        case 0x22434a0: {
            // Populate the two plane sizes before the title's screen setter,
            // preserving its height-change notification.
            constexpr uint32_t site = 0x224352b;
            constexpr uint8_t apply[]{
                0x48, 0x8d, 0xbe, 0xe8, 1,    0,    0, 0xc6, 7, 1,    0x66, 0xc7, 0x47,
                4,    0,    15,   0x66, 0xc7, 0x47, 8, 0x70, 8, 0xb9, 0,    0,    0,
                0,    0x89, 0x4f, 0x1c, 0xba, 0,    0, 0,    0, 0x89, 0x57, 0x20, 0x8b,
                0x2d, 0,    0,    0,    0,    0xe8, 0, 0,    0, 0,    0x3b, 0x6f, 0x20,
                0x74, 7,    0xb1, 1,    0xe8, 0,    0, 0,    0};
            static_assert(sizeof(apply) == 61);
            std::memcpy(code.data() + (site - begin), apply, sizeof(apply));
            write(site + 23, width);
            write(site + 31, height);
            write(site + 40, 0xa9438d0 - (site + 44));
            write(site + 45, 0x2478130 - (site + 49));
            write(site + 57, 0xd8c3a0 - (site + 61));
            break;
        }
        }
    }
};
int emitDisplay(const xbox::Image& image) {
    struct Site {
        uint32_t begin, length, checksum;
    };
    // Check complete function extents from the supported build, not just the
    // immediate values. Do not mix display settings across image revisions.
    constexpr Site sites[]{{0x7e93f0, 75, 0x2a7a7c8e},
                           {0x22434a0, 765, 0xbe2d67d5},
                           {0x247ad10, 584, 0x70783661},
                           {0x28f1e70, 45, 0x599d6573}};
    const auto display = Display::requested();
    std::string source = "#include \"cpu_translation/vector_lanes.h\"\n";
    for (auto [begin, length, checksum] : sites) {
        auto original = image.bytes(begin, length);
        if (!image.executable(begin) || crc32(0, original.data(), length) != checksum) {
            throw std::runtime_error("Series S display preset does not match this image");
        }
        std::vector<uint8_t> code(original.begin(), original.end());
        display.configure(begin, code);
        if (begin == 0x7e93f0) {
            code.resize(6);
        }
        auto function = cpu::lift(code, begin);
        if (!function.failure.empty()) {
            throw std::runtime_error("could not translate display setup: " + function.failure);
        }
        source += function.source;
    }
    std::cout << source << "const GuestEntry martini_entries[]={\n";
    for (const auto& site : sites) {
        std::cout << '{' << site.begin << ",fn_" << site.begin << "},\n";
    }
    std::cout << "{0,0}};\n";
    std::cerr << "Series S display: output=" << display.width << 'x' << display.height
              << " interface=3840x2160 scale=" << display.scale << " upscaler=" << display.kind
              << " buffer_pool=" << display.poolSize() << '\n';
    return std::cout ? 0 : 1;
}
int run(int argc, char** argv) {
    if (argc != 3) {
        throw std::runtime_error("usage: translate-image "
                                 "coverage|emit|startup|boundaries|interiors|emit-interiors|emit-"
                                 "display|imports PE_FILE");
    }
    std::string_view command = argv[1];
    if (command == "emit-display") {
        return emitDisplay(xbox::Image::open(argv[2]));
    }
    if (command == "imports") {
        return auditImports(xbox::Image::open(argv[2]));
    }
    if (command != "startup" && command != "emit" && command != "coverage" &&
        command != "boundaries" && command != "interiors" && command != "emit-interiors") {
        throw std::runtime_error("unknown translation mode");
    }
    auto image = xbox::Image::open(argv[2]);
    auto functions = cpu::discover(image);
    if (command == "startup") {
        functions = startup(image, functions);
        command = "emit";
    }
    if (command == "interiors" || command == "boundaries") {
        return printExtents(image, functions, command);
    }
    bool innerOnly = command == "emit-interiors";
    auto report = cpu::translate(image, functions,
                                 command == "emit" || innerOnly ? &std::cout : nullptr, innerOnly);
    return printReport(image, report);
}
} // namespace
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
