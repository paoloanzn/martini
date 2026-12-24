#include "plan.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace martini::scene {
namespace {

using Words = std::vector<std::string>;

// A script owns at most 120 people and 98 vehicles in the title; stay clear of both.
constexpr unsigned most_peds = 100;
constexpr unsigned most_vehicles = 80;

std::string lower(std::string_view text) {
    std::string result(text);
    std::ranges::transform(result, result.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return result;
}

Words split(const std::string& line) {
    std::istringstream input(line.substr(0, line.find('#')));
    Words words;
    for (std::string word; input >> word;) {
        words.push_back(std::move(word));
    }
    return words;
}

bool number(const std::string& text, float low, float high, float& out) {
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (text.empty() || *end != '\0' || !std::isfinite(value) || value < low || value > high) {
        return false;
    }
    out = value;
    return true;
}

bool whole(const std::string& text, unsigned low, unsigned high, unsigned& out) {
    float value = 0;
    if (!number(text, static_cast<float>(low), static_cast<float>(high), value) ||
        value != std::floor(value)) {
        return false;
    }
    out = static_cast<unsigned>(value);
    return true;
}

bool vector(const Words& words, std::size_t at, Vec& out) {
    constexpr float reach = 20000;
    return at + 3 <= words.size() && number(words[at], -reach, reach, out.x) &&
           number(words[at + 1], -reach, reach, out.y) &&
           number(words[at + 2], -reach, reach, out.z);
}

bool clock_time(const std::string& text, Scene& scene) {
    const auto colon = text.find(':');
    unsigned hour = 0;
    unsigned minute = 0;
    if (colon == std::string::npos || !whole(text.substr(0, colon), 0, 23, hour) ||
        !whole(text.substr(colon + 1), 0, 59, minute)) {
        return false;
    }
    scene.hour = static_cast<int>(hour);
    scene.minute = static_cast<int>(minute);
    return true;
}

// Trailing "key value" pairs of an event.
bool option(const std::string& key, const std::string& value, Event& event) {
    if (key == "heading") {
        return number(value, -360, 360, event.heading);
    }
    if (key == "count") {
        return whole(value, 1, most_peds, event.count);
    }
    if (key == "spacing") {
        return number(value, 0.5F, 50, event.spacing);
    }
    if (key == "arm" && event.action == Action::Ped) {
        event.other = value;
        return true;
    }
    return false;
}

bool options(const Words& words, std::size_t at, Event& event) {
    for (; at + 1 < words.size(); at += 2) {
        if (!option(words[at], words[at + 1], event)) {
            return false;
        }
    }
    return at == words.size();
}

bool explosion(const std::string& name, int& out) {
    using Known = std::pair<std::string_view, int>;
    static constexpr std::array<Known, 7> known{{{"grenade", 0},
                                                 {"molotov", 2},
                                                 {"car", 5},
                                                 {"petrol_pump", 7},
                                                 {"smoke", 13},
                                                 {"rocket", 38},
                                                 {"tanker", 39}}};
    for (const auto& [label, tag] : known) {
        if (label == name) {
            out = tag;
            return true;
        }
    }
    return false;
}

// at SECONDS ped GROUP MODEL X Y Z [heading D] [count N] [spacing M] [arm LOADOUT]
// at SECONDS vehicle MODEL X Y Z [heading D] [count N] [spacing M]
// at SECONDS fight GROUP GROUP
// at SECONDS explode KIND X Y Z
bool actor(const Words& words, std::size_t model, Event& event) {
    if (words.size() < model + 4) {
        return false;
    }
    event.model = words[model];
    return vector(words, model + 1, event.offset) && options(words, model + 4, event);
}

bool event_line(const Words& words, Event& event) {
    if (words.size() < 5 || !number(words[1], 0, 600, event.at)) {
        return false;
    }
    const auto& verb = words[2];
    if (verb == "ped") {
        event.action = Action::Ped;
        event.group = words[3];
        return actor(words, 4, event);
    }
    if (verb == "vehicle") {
        event.action = Action::Vehicle;
        return actor(words, 3, event);
    }
    if (verb == "fight") {
        event.action = Action::Fight;
        event.group = words[3];
        event.other = words[4];
        return words.size() == 5 && event.group != event.other;
    }
    event.action = Action::Explode;
    return verb == "explode" && words.size() == 7 && explosion(words[3], event.explosion) &&
           vector(words, 4, event.offset);
}

// camera X Y Z look X Y Z fov DEGREES
bool camera_line(const Words& words, Scene& scene) {
    return words.size() == 10 && words[4] == "look" && words[8] == "fov" &&
           vector(words, 1, scene.camera) && vector(words, 5, scene.look) &&
           number(words[9], 1, 130, scene.fov);
}

bool look_line(const Words& words, Scene& scene) {
    const auto& key = words[0];
    if (key == "place") {
        return words.size() == 4 && vector(words, 1, scene.place);
    }
    if (key == "camera") {
        return camera_line(words, scene);
    }
    if (key == "time") {
        return words.size() == 2 && clock_time(words[1], scene);
    }
    if (key == "weather" && words.size() == 2) {
        scene.weather = words[1];
        return true;
    }
    return false;
}

bool scene_line(const Words& words, Scene& scene) {
    const auto& key = words[0];
    if (key == "at") {
        return event_line(words, scene.events.emplace_back());
    }
    if (key == "density") {
        return words.size() == 3 && number(words[1], 0, 3, scene.peds) &&
               number(words[2], 0, 3, scene.traffic);
    }
    if (key == "settle") {
        return words.size() == 2 && number(words[1], 1, 120, scene.settle);
    }
    if (key == "measure") {
        return words.size() == 2 && number(words[1], 1, 300, scene.measure);
    }
    return look_line(words, scene);
}

bool session_line(const Words& words, Session& session) {
    unsigned compare = 0;
    if (words.size() != 2) {
        return false;
    }
    if (words[0] == "runs") {
        return whole(words[1], 1, 100, session.runs);
    }
    if (words[0] == "streams") {
        return whole(words[1], 0, 120, session.streams);
    }
    const bool valid = words[0] == "compare" && whole(words[1], 0, 1, compare);
    session.compare = compare != 0;
    return valid;
}

bool line(const Words& words, Session& session) {
    if (words[0] == "scene") {
        const bool valid = words.size() == 2;
        session.scenes.emplace_back().name = valid ? words[1] : "";
        return valid;
    }
    return session.scenes.empty() ? session_line(words, session)
                                  : scene_line(words, session.scenes.back());
}

bool has_group(const Scene& scene, const std::string& group) {
    return std::ranges::any_of(scene.events, [&](const Event& event) {
        return event.action == Action::Ped && event.group == group;
    });
}

std::string event_problem(const Scene& scene, const Event& event) {
    if (event.at >= scene.measure) {
        return "an event starts after the measurement ends";
    }
    if (event.action == Action::Fight &&
        (!has_group(scene, event.group) || !has_group(scene, event.other))) {
        return "a fight names a group with no people in it";
    }
    return "";
}

std::string problem(const Scene& scene) {
    unsigned peds = 0;
    unsigned vehicles = 0;
    for (const auto& event : scene.events) {
        peds += event.action == Action::Ped ? event.count : 0;
        vehicles += event.action == Action::Vehicle ? event.count : 0;
        if (auto text = event_problem(scene, event); !text.empty()) {
            return text;
        }
    }
    return peds > most_peds || vehicles > most_vehicles ? "too many people or vehicles" : "";
}

std::uint64_t mix(std::uint64_t k) {
    k = (k ^ (k >> 33U)) * 0xff51afd7ed558ccdULL;
    k = (k ^ (k >> 33U)) * 0xc4ceb9fe1a85ec53ULL;
    return k ^ (k >> 33U);
}

// Little-endian load of up to eight bytes; the rest reads as zero.
std::uint64_t load(std::string_view bytes, std::size_t at) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < 8 && at + i < bytes.size(); ++i) {
        value |= std::uint64_t{static_cast<unsigned char>(bytes[at + i])} << (8 * i);
    }
    return value;
}

} // namespace

std::string parse(std::string_view text, Session& session) {
    std::istringstream input{std::string(text)};
    unsigned at = 0;
    for (std::string raw; std::getline(input, raw);) {
        ++at;
        const auto words = split(raw);
        if (!words.empty() && !line(words, session)) {
            return "line " + std::to_string(at) + ": cannot use '" + raw + "'";
        }
    }
    for (const auto& scene : session.scenes) {
        if (const auto why = problem(scene); !why.empty()) {
            return "scene " + scene.name + ": " + why;
        }
    }
    return session.scenes.empty() ? "no scenes" : "";
}

std::uint32_t name_hash(std::string_view name) {
    std::uint32_t hash = 0;
    for (const char c : lower(name)) {
        hash += static_cast<unsigned char>(c);
        hash += hash << 10U;
        hash ^= hash >> 6U;
    }
    hash += hash << 3U;
    hash ^= hash >> 11U;
    return hash + (hash << 15U);
}

// The low half of MurmurHash3 x64_128 with seed zero (Austin Appleby, public domain).
std::uint64_t model_key(std::string_view model) {
    if (model.size() == 18 && model.starts_with("0x")) {
        return std::strtoull(std::string(model).c_str(), nullptr, 16);
    }
    constexpr std::uint64_t c1 = 0x87c37b91114253d5ULL;
    constexpr std::uint64_t c2 = 0x4cf5ad432745937fULL;
    const auto name = lower(model);
    std::uint64_t h1 = 0;
    std::uint64_t h2 = 0;
    std::size_t at = 0;
    for (; at + 16 <= name.size(); at += 16) {
        h1 ^= std::rotl(load(name, at) * c1, 31) * c2;
        h1 = (std::rotl(h1, 27) + h2) * 5 + 0x52dce729;
        h2 ^= std::rotl(load(name, at + 8) * c2, 33) * c1;
        h2 = (std::rotl(h2, 31) + h1) * 5 + 0x38495ab5;
    }
    h2 ^= std::rotl(load(name, at + 8) * c2, 33) * c1;
    h1 ^= std::rotl(load(name, at) * c1, 31) * c2;
    h1 ^= name.size();
    h2 ^= name.size();
    h1 += h2;
    h2 += h1;
    return mix(h1) + mix(h2);
}

} // namespace martini::scene
