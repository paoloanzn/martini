#include "cpu_translation/lift_to_c.hpp"
#include "xbox_host/import_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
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
// baremetal-loader/frame_delta.rs. The existing constant has other users;
// redirect exactly three RIP-relative loads, never the constant itself.
struct StepClamp {
    float seconds;
    uint32_t target;
    static constexpr uint32_t original = 0x6159ec0;
    static std::optional<StepClamp> parse(std::string_view text) {
        constexpr std::string_view space = " \r\n\t\v\f";
        auto first = text.find_first_not_of(space);
        if (first == text.npos) {
            return {};
        }
        text = text.substr(first, text.find_last_not_of(space) - first + 1);
        if (text.find_first_not_of("0123456789.+-eE") != text.npos) {
            return {};
        }
        std::string number(text);
        char* end = nullptr;
        float value = std::strtof(number.c_str(), &end);
        if (*end) {
            return {};
        }
        constexpr StepClamp choices[] = {{0.0667f, original}, {0.1f, 0x5fc7020},
                                         {0.125f, 0x615a6b8}, {0.1333f, 0x617a8e0},
                                         {0.2f, 0x6159f8c},   {0.25f, 0x6159ca4}};
        for (auto choice : choices) {
            if (std::abs(value - choice.seconds) < 0.0005f) {
                return choice;
            }
        }
        return {};
    }
    static StepClamp requested() {
        if (const auto* raw = std::getenv("BAREMETAL_MAX_FRAME_DELTA")) {
            if (auto step = parse(raw)) {
                return *step;
            }
            std::cerr
                << "Unsupported BAREMETAL_MAX_FRAME_DELTA; keeping the title's 1/15 s limit\n";
        }
        return {0.0667f, original};
    }
    uint32_t displacement(uint32_t site) const {
        return target - (site + 8);
    }
};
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
struct PresetSite {
    uint32_t begin, length, checksum;
    bool matches(const xbox::Image& image) const {
        auto bytes = image.bytes(begin, length);
        return image.executable(begin) && bytes.size() == length &&
               crc32(0, bytes.data(), length) == checksum;
    }
};
// Validate the full functions as a group before changing any timer load.
struct Preset {
    const Display display = Display::requested();
    const StepClamp step = StepClamp::requested();
    std::vector<PresetSite> sites{{0x7e93f0, 75, 0x2a7a7c8e},
                                  {0x22434a0, 765, 0xbe2d67d5},
                                  {0x247ad10, 584, 0x70783661},
                                  {0x28f1e70, 45, 0x599d6573}};
    void select(const xbox::Image& image) {
        auto matches = [&](auto site) { return site.matches(image); };
        if (!std::ranges::all_of(sites, matches)) {
            throw std::runtime_error("Series S display preset does not match this image");
        }
        constexpr PresetSite watchdog{0x2215a60, 937, 0x37d1219f};
        const char* off = std::getenv("BAREMETAL_NO_HANG_WATCHDOG");
        if ((!off || std::string_view(off) != "0") && matches(watchdog)) {
            sites.push_back(watchdog);
        }
        if (step.target == StepClamp::original) {
            return;
        }
        constexpr PresetSite timers[] = {{0x8df00, 320, 0xc415934c},
                                         {0x2226040, 230, 0x04ce85f4},
                                         {0x22264d0, 1205, 0x4ee8b625}};
        if (std::ranges::all_of(timers, matches)) {
            sites.insert(sites.end(), std::begin(timers), std::end(timers));
            std::cerr << "Frame delta clamp: " << step.seconds << " s\n";
        } else {
            std::cerr << "Frame delta clamp sites differ; keeping the original limit\n";
        }
    }
    void configure(uint32_t begin, std::span<uint8_t> code) const {
        if (begin == 0x2215a60) {
            for (uint32_t at : {0x2215bdc, 0x2215c70, 0x2215d84}) {
                code[at - begin] = 0x66;
                code[at - begin + 1] = 0x90;
            }
            std::cerr << "Title hang watchdog: off\n";
            return;
        }
        for (uint32_t at : {0x2226045, 0x2226833, 0x8df76}) {
            if (at - begin < code.size()) {
                auto offset = step.displacement(at);
                std::memcpy(code.data() + (at - begin + 4), &offset, sizeof offset);
                return;
            }
        }
        display.configure(begin, code);
    }
};
int emitDisplay(const xbox::Image& image) {
    Preset preset;
    preset.select(image);
    const auto& display = preset.display;
    std::string source = "#include \"cpu_translation/vector_lanes.h\"\n";
    for (auto [begin, length, checksum] : preset.sites) {
        auto original = image.bytes(begin, length);
        std::vector<uint8_t> code(original.begin(), original.end());
        preset.configure(begin, code);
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
    for (const auto& site : preset.sites) {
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
