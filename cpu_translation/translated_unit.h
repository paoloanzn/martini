#pragma once
#include "cpu_translation/guest_registers.h"

// Each translated module exports its guest image identity and function table.
typedef struct {
    uint32_t timestamp, size;
    uint64_t header_hash;
} ImageIdentity;
typedef struct {
    ImageIdentity identity;
    const GuestEntry* entries;
    uint32_t count;
} TranslatedUnit;

#if defined(__cplusplus) && defined(MARTINI_TRANSLATOR_ID)
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace martini::cpu {
inline std::string imageStem(const std::filesystem::path& pe) {
    auto stem = pe.stem().string();
    std::ranges::transform(stem, stem.begin(), [](unsigned char c) { return std::tolower(c); });
    return stem;
}
inline std::filesystem::path seedFile(const std::filesystem::path& directory) {
    if (const auto* path = std::getenv("MARTINI_RUNTIME_SEEDS")) {
        return path;
    }
    return directory / "runtime-seeds.txt";
}
// BMVI's runtime-seeds.txt contains <lowercase stem> <hex RVA> [caller ...].
inline std::vector<uint32_t> readSeeds(const std::filesystem::path& path, const std::string& stem) {
    if (!std::filesystem::exists(path)) {
        return {};
    }
    std::ifstream input(path);
    std::set<uint32_t> result;
    std::string line, name, address;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        if (!(row >> name >> address) || name != stem) {
            continue;
        }
        std::string_view text(address);
        if (text.starts_with("0x")) {
            text.remove_prefix(2);
        }
        uint32_t rva;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), rva, 16);
        if (error == std::errc{} && end == text.data() + text.size()) {
            result.insert(rva);
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("cannot read runtime seeds");
    }
    return {result.begin(), result.end()};
}
inline std::string digest(std::span<const uint8_t> data) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), hash);
    constexpr std::string_view hex = "0123456789abcdef";
    std::string result;
    for (auto byte : hash) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}
// Key the values that the lift actually bakes, not their spelling. The
// launcher and translator must agree, e.g. 9-check and 7 use the same code.
struct LiftSettings {
    uint32_t width = 1280, height = 720, kind = 6;
    float scale = 2.0f / 3.0f;
    bool interfacePlane = false, disableWatchdog = true;
    static std::string option(const char* name, const char* fallback = "") {
        const auto* raw = std::getenv(name);
        std::string value = raw && *raw ? raw : fallback;
        std::erase_if(value, [](unsigned char ch) { return std::isspace(ch); });
        return value;
    }
    static float frameDelta() {
        const auto text = option("BAREMETAL_MAX_FRAME_DELTA");
        char* end = nullptr;
        float value = std::strtof(text.c_str(), &end);
        if (!*end) {
            for (float seconds : {0.1f, 0.125f, 0.1333f, 0.2f, 0.25f}) {
                if (std::abs(value - seconds) < 0.0005f) {
                    return seconds;
                }
            }
        }
        return 0.0667f;
    }
    static uint32_t upscaler() {
        auto value = option("BAREMETAL_UPSCALER", "6");
        if (value == "9" || value == "9-check") {
            return 7;
        }
        auto first = value.find_first_not_of('0', value.starts_with('+') ? 1 : 0);
        if (first < value.size() && first + 1 == value.size() &&
            (value[first] == '6' || value[first] == '7')) {
            return value[first] - '0';
        }
        throw std::invalid_argument("expected upscaler 6, 7, 9 or 9-check");
    }
    static LiftSettings requested() {
        LiftSettings d;
        d.kind = upscaler();
        d.interfacePlane = option("BAREMETAL_INTERFACE_PLANE") == "1";
        d.disableWatchdog = option("BAREMETAL_NO_HANG_WATCHDOG") != "0";
        auto size = option("BAREMETAL_OUTPUT", "1280x720");
        std::ranges::replace(size, 'X', 'x');
        constexpr std::pair<uint32_t, uint32_t> modes[]{
            {1280, 720}, {1664, 936}, {1920, 1080}, {2560, 1440}, {3840, 2160}};
        auto match = std::ranges::find_if(
            modes, [&](auto m) { return std::format("{}x{}", m.first, m.second) == size; });
        if (match == std::end(modes)) {
            throw std::invalid_argument("unsupported Series S output size");
        }
        d.width = match->first;
        d.height = match->second;
        if (auto text = option("BAREMETAL_RENDER_SCALE"); !text.empty()) {
            char* end = nullptr;
            d.scale = std::strtof(text.c_str(), &end);
            if (*end || !(d.scale >= 0.5f && d.scale <= 1.0f)) {
                throw std::invalid_argument("render scale must be in [0.5, 1]");
            }
        }
        return d;
    }
};
inline std::string translationKey(std::span<const uint8_t> file, std::span<const uint32_t> seeds,
                                  bool dll) {
    std::string inputs = MARTINI_TRANSLATOR_ID;
    if (!dll) {
        auto d = LiftSettings::requested();
        inputs += std::format(":{}x{}:{}:{}:{}:{}:{}", d.width, d.height, d.kind, d.scale,
                              d.interfacePlane, d.disableWatchdog, LiftSettings::frameDelta());
    }
    for (auto pc : seeds) {
        inputs += ":" + std::to_string(pc);
    }
    return digest(file) + digest({reinterpret_cast<const uint8_t*>(inputs.data()), inputs.size()});
}
} // namespace martini::cpu
#endif
