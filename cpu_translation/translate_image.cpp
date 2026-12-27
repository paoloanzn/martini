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
                 std::string_view command, std::span<const uint32_t> seeds) {
    if (command == "interiors") {
        for (auto& [owner, entries] : cpu::innerEntries(image, functions, seeds)) {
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
              << " findings=" << report.findings.size() << " additional=" << report.additional
              << " instructions=" << report.instructions << '\n';
    std::vector<std::pair<size_t, std::string>> failures;
    for (auto& [key, count] : report.failures) {
        failures.emplace_back(count, key);
    }
    std::ranges::sort(failures, std::greater{});
    for (size_t i = 0; i < std::min<size_t>(16, failures.size()); ++i) {
        std::cerr << failures[i].second << '=' << failures[i].first << '\n';
    }
    size_t shown = 0;
    for (auto& [pc, reason] : report.findings) {
        if (++shown > 20) {
            break;
        }
        std::cerr << "  +0x" << std::hex << pc << std::dec << ": " << reason << '\n';
    }
    if (!std::cout) {
        throw std::runtime_error("cannot write generated C");
    }
    return report.findings.empty() ? 0 : 3;
}
// baremetal-loader/frame_delta.rs. The existing constant has other users;
// redirect exactly three RIP-relative loads, never the constant itself.
struct StepClamp {
    float seconds;
    uint32_t target;
    static constexpr uint32_t original = 0x6159ec0;
    static StepClamp requested() {
        constexpr StepClamp choices[] = {{0.0667f, original}, {0.1f, 0x5fc7020},
                                         {0.125f, 0x615a6b8}, {0.1333f, 0x617a8e0},
                                         {0.2f, 0x6159f8c},   {0.25f, 0x6159ca4}};
        auto seconds = cpu::LiftSettings::frameDelta();
        for (auto choice : choices) {
            if (choice.seconds == seconds) {
                return choice;
            }
        }
        return choices[0];
    }
    uint32_t displacement(uint32_t site) const {
        return target - (site + 8);
    }
};
// BareMetalVI loader/resolution.rs and lift_input.rs. Patch the private image
// before discovery so linked calls and dispatch entries use the same bytes.
struct Display : cpu::LiftSettings {
    uint32_t poolSize() const {
        auto tiles = [](unsigned w, unsigned h) { return ((w + 127) / 128) * ((h + 127) / 128); };
        auto bytes = 2 * (tiles(width, height) + tiles(3840, 2160)) * 65536;
        return (bytes + 0x1fffff) & ~0x1fffffu;
    }
    void singlePlane(std::span<uint8_t> code) const {
        constexpr uint32_t at = 0x224352b;
        constexpr uint8_t apply[]{0xb8, 0,    0,    0,    0, 0x89, 0x86, 4,    2,    0,
                                  0,    0xbf, 0,    0,    0, 0,    0x89, 0xbe, 8,    2,
                                  0,    0,    0x8b, 0x2d, 0, 0,    0,    0,    0x89, 0xc1,
                                  0x89, 0xfa, 0xe8, 0,    0, 0,    0,    0x39, 0xfd, 0x74,
                                  20,   0xb1, 1,    0xe8, 0, 0,    0,    0,    0xeb, 11};
        std::ranges::fill(code, 0xcc);
        std::ranges::copy(apply, code.begin());
        auto put = [&](size_t offset, uint32_t word) {
            std::memcpy(code.data() + offset, &word, 4);
        };
        put(1, width);
        put(12, height);
        put(24, 0xa9438d0 - (at + 28));
        put(33, 0x2478130 - (at + 37));
        put(44, 0xd8c3a0 - (at + 48));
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
            // The original picker site ends at its first RET, not the end of .pdata.
            std::fill(code.begin() + 6, code.begin() + 62, 0x90);
            break;
        case 0x28f1e70:
            write(0x28f1e7e, std::bit_cast<uint32_t>(scale));
            break;
        case 0x247ad10:
            if (interfacePlane) {
                write(0x247ad46, poolSize());
                write(0x247ad4b, poolSize());
            }
            if (width != 3840) {
                // The original assertion assumes a fixed-size 4K allocation.
                code[0x247af2b - begin] = 0xeb;
            }
            break;
        case 0x22434a0: {
            if (!interfacePlane) {
                singlePlane(code.subspan(0x224352b - begin, 61));
                break;
            }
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
    const Display display{cpu::LiftSettings::requested()};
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
        if (display.disableWatchdog && matches(watchdog)) {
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
void applyPreset(xbox::Image& image) {
    // Unknown images (including the synthetic guest used in CI) are unmodified.
    if (image.isDll() || !PresetSite{0x7e93f0, 75, 0x2a7a7c8e}.matches(image)) {
        return;
    }
    Preset preset;
    preset.select(image);
    for (auto site : preset.sites) {
        preset.configure(site.begin, image.patchSite(site.begin, site.length));
    }
    std::cerr << "Baked display: " << preset.display.width << 'x' << preset.display.height
              << " interface_plane=" << preset.display.interfacePlane
              << " scale=" << preset.display.scale << " upscaler=" << preset.display.kind << '\n';
}
int translateImage(std::string_view command, const std::filesystem::path& path) {
    auto image = xbox::Image::open(path);
    auto seeds = cpu::readSeeds(cpu::seedFile(path.parent_path()), cpu::imageStem(path));
    auto key = cpu::translationKey(image.fileBytes(), seeds, image.isDll());
    applyPreset(image);
    auto functions = cpu::discover(image, seeds);
    if (command == "interiors" || command == "boundaries") {
        return printExtents(image, functions, command, seeds);
    }
    if (command == "startup") {
        functions = startup(image, functions);
    }
    bool emit = command == "emit" || command == "startup" || command == "emit-interiors";
    cpu::LiftOptions options{seeds, command == "emit" || command == "coverage", command == "check",
                             command == "emit-interiors"};
    auto report = cpu::translate(image, functions, emit ? &std::cout : nullptr, options);
    if (command == "emit" && report.findings.empty()) {
        std::cout << "// martini-inputs " << key << '\n';
    }
    return printReport(image, report);
}
int run(int argc, char** argv) {
    if (argc != 3) {
        throw std::runtime_error(
            "usage: translate-image "
            "check|coverage|emit|startup|boundaries|interiors|emit-interiors|imports PE_FILE");
    }
    std::string_view command = argv[1];
    if (command == "imports") {
        return auditImports(xbox::Image::open(argv[2]));
    }
    if (command != "startup" && command != "emit" && command != "coverage" && command != "check" &&
        command != "boundaries" && command != "interiors" && command != "emit-interiors") {
        throw std::runtime_error("unknown translation mode");
    }
    return translateImage(command, argv[2]);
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
