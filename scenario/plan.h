#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace martini::scene {

struct Vec {
    float x = 0, y = 0, z = 0;
};

enum class Action : std::uint8_t { Ped, Vehicle, Fight, Explode };

// Positions are offsets from the scene's place, so a scene can move as a whole.
struct Event {
    Action action = Action::Ped;
    float at = 0; // Seconds into the measurement. Zero: made before the scene settles.
    std::string group;
    std::string other; // Fight: the opposing group. Ped: the loadout, if any.
    std::string model;
    Vec offset;
    float heading = 0; // Degrees here, radians in the title.
    unsigned count = 1;
    float spacing = 2;
    int explosion = 0;
};

struct Scene {
    std::string name;
    Vec place;
    Vec camera{0, -12, 4};
    Vec look{0, 0, 1};
    float fov = 50;
    int hour = 12, minute = 0;
    std::string weather = "am_clear";
    float peds = 1, traffic = 1;
    float settle = 8, measure = 12;
    std::vector<Event> events;
};

// What one launch does: every scene, `runs` times for each arm.
struct Session {
    unsigned runs = 1;
    unsigned streams = 0;
    bool compare = false;
    std::vector<Scene> scenes;

    [[nodiscard]] unsigned total_runs() const {
        return compare ? runs * 2 : runs;
    }

    // ABBA ordering: a drift that is linear over time costs both arms the same.
    [[nodiscard]] unsigned arm(unsigned run) const {
        return !compare || run % 4 == 1 || run % 4 == 2 ? 1 : 0;
    }
};

// Returns an empty string, or the first problem with its line number.
std::string parse(std::string_view text, Session& session);

// The title's two name hashes, both over the lower-case name.
std::uint32_t name_hash(std::string_view name);  // Weather, loadouts, groups, cameras.
std::uint64_t model_key(std::string_view model); // Models. "0x" and 16 digits pass through.

} // namespace martini::scene
