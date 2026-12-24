#pragma once

#include "control.h"
#include "plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace martini::scene {

// Script functions of build 1.0.2.1, by the 64-bit id each one carries in its own code.
// Names and argument layouts: VISE and ViceHook documentation (both MIT). The plugin checks
// every id against the running image before it installs anything.
struct Native {
    const char* name;
    std::uint64_t id;
    std::uint32_t rva;
};

namespace native {
inline constexpr Native player{"PLAYER_PED_ID", 0x6471f11ff69d8a77, 0x4504480};
inline constexpr Native frame_count{"GET_FRAME_COUNT", 0x030eff3e882056a7, 0x3e85700};
inline constexpr Native faded_in{"IS_SCREEN_FADED_IN", 0x0430b50dc8065bd9, 0x3cd48c0};
inline constexpr Native switching{"IS_PLAYER_SWITCH_IN_PROGRESS", 0xad6886e212df34e0, 0x445fe00};
inline constexpr Native exists{"DOES_ENTITY_EXIST", 0xd1f0e9882bd42914, 0x3c07510};
inline constexpr Native set_coords{"SET_ENTITY_COORDS", 0xf9f5fd94f97bc258, 0x3c13760};
inline constexpr Native freeze{"FREEZE_ENTITY_POSITION", 0x294e68ab82610485, 0x3c08a00};
inline constexpr Native invincible{"SET_ENTITY_INVINCIBLE", 0x3bd903475a3c78c9, 0x3c14370};
inline constexpr Native visible{"SET_ENTITY_VISIBLE", 0x37b27ed0e86b4b03, 0x3c14f80};
inline constexpr Native alpha{"SET_ENTITY_ALPHA", 0xe2618458f20896d4, 0x3c12e30};
inline constexpr Native mission{"SET_ENTITY_AS_MISSION_ENTITY", 0xf7d1a79123e63d77, 0x3c12f00};
inline constexpr Native remove{"DELETE_ENTITY", 0x42e65b68b32c7387, 0x3c06ff0};
inline constexpr Native clock{"SET_CLOCK_TIME", 0x04d21127c5ad3a60, 0x3cd69a0};
inline constexpr Native pause_clock{"PAUSE_CLOCK", 0x6d40c881b2e5a6f3, 0x3cd53c0};
inline constexpr Native weather{"SET_WEATHER_TYPE", 0x01f6a4a5a6e8b0e5, 0x3e920d0};
inline constexpr Native max_wanted{"SET_MAX_WANTED_LEVEL", 0x11dc91e6d75b42d3, 0x3e90b70};
inline constexpr Native peds{"SET_PED_DENSITY_THIS_FRAME", 0x20e10293d13add21, 0x4bd8960};
inline constexpr Native traffic{"SET_VEHICLE_DENSITY_THIS_FRAME", 0x03d84ecc9f9c8b14, 0x4a92990};
inline constexpr Native focus{"SET_FOCUS_POS_AND_VEL", 0x99babf1dda091077, 0x446a220};
inline constexpr Native clear_focus{"CLEAR_FOCUS", 0x1b6c104179335083, 0x445c750};
inline constexpr Native collision{"REQUEST_COLLISION_AT_COORD", 0x9d5fcc36f5c8df0e, 0x4469e80};
inline constexpr Native load_start{"LOAD_SCENE_START_SPHERE", 0x40d0e830aec0755a, 0x4460840};
inline constexpr Native load_ready{"IS_LOAD_SCENE_LOADED", 0xa3f8f868f6f608e4, 0x445fa60};
inline constexpr Native load_stop{"LOAD_SCENE_STOP", 0x63c1863ca574fee6, 0x44608b0};
inline constexpr Native camera{"CREATE_CAMERA_WITH_PARAMS", 0xd81d29f467466460, 0x3ccfee0};
inline constexpr Native camera_look{"POINT_CAM_AT_COORD", 0xe3c5bf3d6b74c6cb, 0x3cd5500};
inline constexpr Native camera_render{"RENDER_SCRIPT_CAMS", 0x1b6bd1b0ccd7ee98, 0x3cd5ee0};
inline constexpr Native camera_destroy{"DESTROY_CAM", 0x2802aebab1981f49, 0x3cd00e0};
inline constexpr Native group{"SET_PED_RELATIONSHIP_GROUP_HASH", 0x7d62226d37f58b53, 0x4bda5d0};
inline constexpr Native add_group{"ADD_RELATIONSHIP_GROUP", 0xd6a6dbc9c781cf9a, 0x4bc66a0};
inline constexpr Native relation{"SET_RELATIONSHIP_BETWEEN_GROUPS", 0xc8a5c85240da1476, 0x4bdb410};
inline constexpr Native loadout{"GIVE_WEAPON_COLLECTION_TO_PED", 0x338da2fb7665fb50, 0x4a87ea0};
inline constexpr Native combat_trait{"SET_PED_COMBAT_ATTRIBUTES", 0xf86a1fe660886b8c, 0x3cd7a40};
inline constexpr Native combat{"TASK_COMBAT_PED", 0xf8453b7b0e991b7b, 0x44c4990};
inline constexpr Native explode{"ADD_EXPLOSION", 0x6256dacf8290a709, 0x3c04930};
inline constexpr Native create_ped{"CREATE_PED_ASYNC", 0x84fac91ed5fe7b56, 0x4bc8cf0};
inline constexpr Native create_vehicle{"CREATE_VEHICLE_ASYNC", 0xe964952958def7b3, 0x4a80260};

inline constexpr std::array all{
    player,     frame_count,   faded_in,  switching, exists,       set_coords,    freeze,
    invincible, visible,       alpha,     mission,   remove,       clock,         pause_clock,
    weather,    max_wanted,    peds,      traffic,   focus,        clear_focus,   collision,
    load_start, load_ready,    load_stop, camera,    camera_look,  camera_render, camera_destroy,
    group,      add_group,     relation,  loadout,   combat_trait, combat,        explode,
    create_ped, create_vehicle};
} // namespace native

// An entity is a 16-byte reference in two cells. All zero means none.
struct Entity {
    std::uint64_t a = 0, b = 0;

    [[nodiscard]] bool valid() const {
        return (a | b) != 0;
    }
};

// Arguments as 8-byte script cells. Vectors take two: x and y share the first.
class Cells {
public:
    template <typename... Values> static Cells of(const Values&... values) {
        Cells cells;
        (cells.add(values), ...);
        return cells;
    }

    void add(float value);
    void add(const Vec& value);
    void add(const Entity& value);
    void add(bool value) {
        raw(value ? 1 : 0);
    }
    void add(int value) {
        raw(static_cast<std::uint32_t>(value));
    }
    void add(std::uint32_t value) {
        raw(value);
    }
    void add(std::uint64_t value) {
        raw(value);
    }
    void raw(std::uint64_t value) {
        cells_.at(count_++) = value;
    }

    [[nodiscard]] const std::uint64_t* data() const {
        return cells_.data();
    }
    [[nodiscard]] std::size_t size() const {
        return count_;
    }

private:
    std::array<std::uint64_t, 16> cells_{};
    std::size_t count_ = 0;
};

using Result = std::array<std::uint64_t, 4>;
enum class Spawn : std::uint8_t { Pending, Ready, Failed };

// The title as the director needs it: the running game in plugin.cpp, a recording double in
// tests. Every call happens on the title's script thread.
class Title {
public:
    Title() = default;
    Title(const Title&) = delete;
    Title& operator=(const Title&) = delete;
    virtual ~Title() = default;

    virtual Result call(const Native& function, const Cells& cells) = 0;
    // Creation is asynchronous. A returned ticket stays valid until poll stops being Pending.
    virtual int begin(const Native& create, const Cells& cells) = 0;
    virtual Spawn poll(int ticket, Entity& entity) = 0;
    virtual void publish(const SceneControl& control) = 0;
    virtual void log(const std::string& line) = 0;
};

// Plays a session. Call tick once per title frame with a clock in seconds.
class Director {
public:
    Director(Title& title, Session session);

    void tick(double now);
    [[nodiscard]] bool finished() const {
        return control_.stage == SceneDone || control_.stage == SceneAborted;
    }

private:
    struct Actor {
        Entity entity;
        std::string group;
    };
    struct Order {
        const Event* event;
        int ticket;
        double since;
    };

    [[nodiscard]] const Scene& scene() const {
        return session_.scenes[control_.scene];
    }
    void enter(SceneStage stage, double now);
    void fail(const std::string& why);

    void boot(double now);
    void prepare(double now);
    [[nodiscard]] bool load(double waited);
    void set_up(double now);
    void measure(double now);
    void clean_up(double now);

    void hold_world();
    void place_player();
    void start_camera();
    void stop_camera();
    void fire_events(float elapsed, double now);
    void perform(const Event& event, double now);
    void order(const Event& event, double now);
    void collect(double now);
    void welcome(const Event& event, const Entity& entity);
    void fight(const Event& event);
    [[nodiscard]] std::vector<Entity> members(const std::string& group) const;

    Title& title_;
    Session session_;
    SceneControl control_{};
    double entered_ = 0;
    double steady_since_ = -1;
    std::size_t next_event_ = 0;
    bool loaded_ = false;
    Entity player_;
    std::uint64_t camera_ = 0;
    std::vector<Actor> actors_;
    std::vector<Order> orders_;
};

} // namespace martini::scene
