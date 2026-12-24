#include "director.h"

#include "control.h"
#include "plan.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace martini::scene {
namespace {

// Seconds. A scene that takes longer than these is reported instead of measured.
constexpr double steady = 5;
constexpr double boot_limit = 300;
constexpr double load_least = 1;
constexpr double load_limit = 20;
constexpr double spawn_limit = 20;
constexpr double shot_time = 0.5;
constexpr double stream_time = 0.05; // More for each frame whose streams are saved.
constexpr double clean_time = 1;

constexpr float load_radius = 60;
constexpr int infinite_clips = 107;
constexpr int always_fight = 5; // Meaning carried over from earlier titles, not verified here.
constexpr int hate = 5;

float radians(float degrees) {
    return degrees * std::numbers::pi_v<float> / 180;
}

Vec plus(const Vec& a, const Vec& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

bool is_spawn(const Event& event) {
    return event.action == Action::Ped || event.action == Action::Vehicle;
}

// Rows of five, so a crowd is a block and not a queue.
Vec in_formation(const Event& event, unsigned index) {
    constexpr unsigned width = 5;
    const auto column = index % width;
    const auto row = index / width;
    return {event.offset.x + static_cast<float>(column) * event.spacing,
            event.offset.y + static_cast<float>(row) * event.spacing,
            event.offset.z};
}

// Cells as the title's own scripts fill them. The plugin appends the program's type token.
Cells ped_cells(const Event& event, const Vec& at) {
    constexpr int unnamed = -15793149;
    return Cells::of(model_key(event.model),
                     at,
                     radians(event.heading),
                     true,
                     false,
                     true,
                     0,
                     0,
                     unnamed,
                     true,
                     0,
                     0);
}

Cells vehicle_cells(const Event& event, const Vec& at) {
    constexpr std::uint64_t flags = 0x10100;
    constexpr std::uint64_t no_id = 0xffffffff00000000;
    constexpr std::uint64_t minus_one = 0xbf80000000000000;
    return Cells::of(model_key(event.model),
                     0,
                     0,
                     no_id,
                     at,
                     radians(event.heading),
                     flags,
                     0,
                     0,
                     minus_one,
                     0,
                     0);
}

} // namespace

void Cells::add(float value) {
    raw(std::bit_cast<std::uint32_t>(value));
}

void Cells::add(const Vec& value) {
    raw(std::uint64_t{std::bit_cast<std::uint32_t>(value.y)} << 32U |
        std::bit_cast<std::uint32_t>(value.x));
    add(value.z);
}

void Cells::add(const Entity& value) {
    raw(value.a);
    raw(value.b);
}

Director::Director(Title& title, Session session) : title_(title), session_(std::move(session)) {
    for (auto& scene : session_.scenes) {
        std::ranges::stable_sort(scene.events, [](const Event& a, const Event& b) {
            return a.at != b.at ? a.at < b.at : is_spawn(a) && !is_spawn(b);
        });
    }
    control_.magic = SCENE_MAGIC;
    enter(SceneBoot, 0);
}

void Director::enter(SceneStage stage, double now) {
    control_.stage = stage;
    control_.streams = stage == SceneShot ? session_.streams : 0;
    ++control_.sequence;
    control_.check = scene_check(&control_);
    entered_ = now;
    title_.publish(control_);
}

void Director::fail(const std::string& why) {
    if (control_.failed == 0) {
        title_.log("scene " + scene().name + " run " + std::to_string(control_.run) + ": " + why);
    }
    control_.failed = 1;
}

void Director::tick(double now) {
    switch (control_.stage) {
    case SceneBoot:
        return boot(now);
    case SceneSetup:
        hold_world();
        return set_up(now);
    case SceneSettle:
        hold_world();
        if (now - entered_ >= scene().settle) {
            enter(SceneMeasure, now);
        }
        return;
    case SceneMeasure:
        hold_world();
        return measure(now);
    case SceneShot:
        hold_world();
        if (now - entered_ >= shot_time + stream_time * session_.streams) {
            clean_up(now);
        }
        return;
    case SceneCleanup:
        if (now - entered_ >= clean_time) {
            prepare(now);
        }
        return;
    default:
        return;
    }
}

void Director::boot(double now) {
    if (steady_since_ < 0) {
        steady_since_ = entered_ = now;
    }
    const auto player = title_.call(native::player, {});
    player_ = {player[0], player[1]};
    const bool ready = player_.valid() && title_.call(native::faded_in, {})[0] != 0 &&
                       title_.call(native::switching, {})[0] == 0;
    if (!ready) {
        steady_since_ = now;
    }
    if (now - steady_since_ >= steady) {
        prepare(now);
    } else if (now - entered_ >= boot_limit) {
        title_.log("the title never reached a playable world");
        enter(SceneAborted, now);
    }
}

void Director::prepare(double now) {
    const auto player = title_.call(native::player, {});
    player_ = {player[0], player[1]};
    control_.arm = session_.arm(control_.run);
    control_.failed = 0;
    next_event_ = 0;
    loaded_ = false;
    title_.call(native::max_wanted, Cells::of(0));
    title_.call(native::pause_clock, Cells::of(true, false));
    title_.call(native::clock, Cells::of(scene().hour, scene().minute, 0, false));
    title_.call(native::weather,
                Cells::of(name_hash(scene().weather), true, true, true, 0.0F, true, false));
    place_player();
    start_camera();
    enter(SceneSetup, now);
}

void Director::hold_world() {
    title_.call(native::peds, Cells::of(scene().peds));
    title_.call(native::traffic, Cells::of(scene().traffic));
}

// The player only anchors streaming: frozen, unseen and out of the fight.
void Director::place_player() {
    const auto& place = scene().place;
    title_.call(native::freeze, Cells::of(player_, true));
    title_.call(native::invincible, Cells::of(player_, true));
    title_.call(native::visible, Cells::of(player_, false));
    title_.call(native::focus, Cells::of(place, Vec{}));
    title_.call(native::set_coords, Cells::of(player_, place, false, false, false, false, 0.0F));
    title_.call(native::load_stop, {});
    title_.call(native::load_start, Cells::of(place, load_radius, 0));
}

void Director::start_camera() {
    stop_camera();
    const auto eye = plus(scene().place, scene().camera);
    const auto target = plus(scene().place, scene().look);
    camera_ = title_.call(
        native::camera,
        Cells::of(name_hash("DEFAULT_SCRIPTED_CAMERA"), eye, Vec{}, scene().fov, true, 2))[0];
    if (static_cast<std::int32_t>(camera_) <= 0) {
        fail("the title made no camera");
        return;
    }
    title_.call(native::camera_look, Cells::of(camera_, target));
    title_.call(native::camera_render, Cells::of(true, false, 0, true, false, 0));
}

void Director::stop_camera() {
    if (static_cast<std::int32_t>(camera_) > 0) {
        title_.call(native::camera_render, Cells::of(false, false, 0, true, false, 0));
        title_.call(native::camera_destroy, Cells::of(camera_, false));
    }
    camera_ = 0;
}

bool Director::load(double waited) {
    title_.call(native::collision, Cells::of(scene().place));
    const bool ready = title_.call(native::load_ready, {})[0] != 0;
    if (waited < load_least || (!ready && waited < load_limit)) {
        return false;
    }
    if (!ready) {
        title_.log("scene " + scene().name + ": the area was still loading, going on");
    }
    title_.call(native::load_stop, {});
    title_.call(native::clear_focus, {});
    return true;
}

void Director::set_up(double now) {
    if (!loaded_) {
        loaded_ = load(now - entered_);
        if (!loaded_) {
            return;
        }
        const auto& events = scene().events;
        while (next_event_ < events.size() && events[next_event_].at <= 0 &&
               is_spawn(events[next_event_])) {
            perform(events[next_event_++], now);
        }
    }
    collect(now);
    if (orders_.empty()) {
        enter(SceneSettle, now);
    }
}

void Director::measure(double now) {
    const double elapsed = now - entered_;
    fire_events(static_cast<float>(elapsed), now);
    collect(now);
    if (elapsed >= scene().measure) {
        if (!orders_.empty()) {
            fail("people or vehicles were still being made when the measurement ended");
        }
        enter(SceneShot, now);
    }
}

void Director::fire_events(float elapsed, double now) {
    const auto& events = scene().events;
    while (next_event_ < events.size() && events[next_event_].at <= elapsed) {
        perform(events[next_event_++], now);
    }
}

void Director::perform(const Event& event, double now) {
    if (is_spawn(event)) {
        order(event, now);
    } else if (event.action == Action::Fight) {
        fight(event);
    } else {
        title_.call(
            native::explode,
            Cells::of(plus(scene().place, event.offset), event.explosion, 1.0F, true, false, 0.0F));
    }
}

void Director::order(const Event& event, double now) {
    const bool ped = event.action == Action::Ped;
    for (unsigned i = 0; i < event.count; ++i) {
        const auto at = plus(scene().place, in_formation(event, i));
        const int ticket = title_.begin(ped ? native::create_ped : native::create_vehicle,
                                        ped ? ped_cells(event, at) : vehicle_cells(event, at));
        if (ticket < 0) {
            fail("the title refused to start making " + event.model);
            return;
        }
        orders_.push_back({&event, ticket, now});
    }
}

void Director::collect(double now) {
    std::erase_if(orders_, [&](const Order& order) {
        Entity entity;
        const auto state = title_.poll(order.ticket, entity);
        if (state == Spawn::Ready) {
            welcome(*order.event, entity);
            return true;
        }
        if (state == Spawn::Pending && now - order.since < spawn_limit) {
            return false;
        }
        fail("could not make " + order.event->model);
        return true;
    });
}

// New people arrive hidden, and the title may delete what no script claims.
void Director::welcome(const Event& event, const Entity& entity) {
    actors_.push_back({entity, event.group});
    title_.call(native::mission, Cells::of(entity, true, true));
    title_.call(native::visible, Cells::of(entity, true));
    if (event.action != Action::Ped) {
        return;
    }
    title_.call(native::alpha, Cells::of(entity, 255, false));
    const auto group = name_hash(event.group);
    alignas(16) std::array<std::uint32_t, 4> unused{};
    title_.call(native::add_group,
                Cells::of(group, std::uint64_t{reinterpret_cast<std::uintptr_t>(&unused)}));
    title_.call(native::group, Cells::of(entity, group));
    if (!event.other.empty()) {
        title_.call(native::loadout,
                    Cells::of(entity, name_hash(event.other), name_hash("LoadOut")));
        title_.call(native::combat_trait, Cells::of(entity, infinite_clips, true));
        title_.call(native::combat_trait, Cells::of(entity, always_fight, true));
    }
}

std::vector<Entity> Director::members(const std::string& group) const {
    std::vector<Entity> result;
    for (const auto& actor : actors_) {
        if (actor.group == group) {
            result.push_back(actor.entity);
        }
    }
    return result;
}

void Director::fight(const Event& event) {
    const auto left = members(event.group);
    const auto right = members(event.other);
    if (left.empty() || right.empty()) {
        fail("a fight started before both groups were there");
        return;
    }
    const auto a = name_hash(event.group);
    const auto b = name_hash(event.other);
    title_.call(native::relation, Cells::of(hate, a, b));
    title_.call(native::relation, Cells::of(hate, b, a));
    const auto attack = [&](const std::vector<Entity>& from, const std::vector<Entity>& to) {
        for (std::size_t i = 0; i < from.size(); ++i) {
            title_.call(native::combat, Cells::of(from[i], to[i % to.size()], 0, 16, 0, 0));
        }
    };
    attack(left, right);
    attack(right, left);
}

void Director::clean_up(double now) {
    for (const auto& actor : actors_) {
        if (title_.call(native::exists, Cells::of(actor.entity))[0] != 0) {
            // The title writes through this pointer with a 16-byte store.
            alignas(16) Entity entity = actor.entity;
            title_.call(native::remove,
                        Cells::of(std::uint64_t{reinterpret_cast<std::uintptr_t>(&entity)}));
        }
    }
    actors_.clear();
    orders_.clear();
    if (++control_.run >= session_.total_runs()) {
        control_.run = 0;
        ++control_.scene;
    }
    control_.failed = 0;
    if (control_.scene < session_.scenes.size()) {
        enter(SceneCleanup, now);
        return;
    }
    stop_camera();
    enter(SceneDone, now);
}

} // namespace martini::scene
