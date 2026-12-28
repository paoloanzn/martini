#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/mouse_look.hpp"
#include "xbox_host/thread_environment.hpp"

#import <CoreHaptics/CoreHaptics.h>
#import <GameController/GameController.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace martini::xbox {
namespace {
using namespace std::chrono;
using View = std::string_view;
using Keys = std::array<float, 256>;
constexpr uint32_t padKind = 0x40000, keyboardKind = 16, invalid = 0x80070057, absent = 0x838a0002,
                   noReading = 0x838a0003;
uint64_t micros() {
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
struct Pad {
    uint32_t buttons = 0;
    float leftTrigger = 0, rightTrigger = 0, x = 0, y = 0, rx = 0, ry = 0;
    bool operator==(const Pad&) const = default;
};
struct Key {
    uint32_t scan, code;
    uint8_t vk, dead;
    bool operator==(const Key&) const = default;
};
static_assert(sizeof(Key) == 12 && sizeof(Pad) == 28);
Pad controller(const Keys& held) {
    constexpr std::array<uint8_t, 16> buttons{9,  'V', 13, 32, 27,  8,   'X', 'Y',
                                              38, 40,  37, 39, 'Q', 'E', 'F', 'H'};
    constexpr std::array<uint16_t, 16> bits{1,  2,   4,   4,   8,    8,    16,   32,
                                            64, 128, 256, 512, 1024, 2048, 4096, 8192};
    uint32_t state = 0;
    for (size_t i = 0; i < buttons.size(); ++i) {
        if (held[buttons[i]]) {
            state |= bits[i];
        }
    }
    return {state,
            held['Z'],
            held['C'],
            held['D'] - held['A'],
            held['W'] - held['S'],
            held['L'] - held['J'],
            held['I'] - held['K']};
}
Pad mergePad(Pad pad, const Pad& extra) {
    pad.buttons |= extra.buttons;
    pad.leftTrigger = std::max(pad.leftTrigger, extra.leftTrigger);
    pad.rightTrigger = std::max(pad.rightTrigger, extra.rightTrigger);
    pad.x = std::clamp(pad.x + extra.x, -1.f, 1.f);
    pad.y = std::clamp(pad.y + extra.y, -1.f, 1.f);
    pad.rx = std::clamp(pad.rx + extra.rx, -1.f, 1.f);
    pad.ry = std::clamp(pad.ry + extra.ry, -1.f, 1.f);
    return pad;
}
uint8_t key(View value) {
    static constexpr std::pair<View, uint8_t> special[] = {
        {"Enter", 13}, {"Esc", 27},  {"Tab", 9},   {"Back", 8},
        {"Up", 38},    {"Down", 40}, {"Left", 37}, {"Right", 39}};
    for (auto [name, code] : special) {
        if (name == value) {
            return code;
        }
    }
    if (value.size() == 1 && std::isalnum(static_cast<unsigned char>(value[0]))) {
        return std::toupper(value[0]);
    }
    throw std::invalid_argument("invalid scripted key");
}
View take(View& data, char delimiter) {
    auto at = data.find(delimiter);
    auto part = data.substr(0, at);
    data = at == View::npos ? View{} : data.substr(at + 1);
    return part;
}
double number(View value, double limit = 86400) {
    std::string input(value);
    char* end = nullptr;
    double result = std::strtod(input.c_str(), &end);
    if (value.empty() || end != input.c_str() + input.size() || !(result >= 0 && result <= limit)) {
        throw std::invalid_argument("invalid input timing or magnitude");
    }
    return result;
}
struct Feedback {
    CHHapticEngine* engine = nil;
    id<CHHapticAdvancedPatternPlayer> player = nil;
    uint16_t last = 0;
    void stop() {
        [player stopAtTime:CHHapticTimeImmediate error:nil];
        [engine stopWithCompletionHandler:nil];
        engine = nil;
        player = nil;
        last = 0;
    }
    void level(GCDeviceHaptics* haptics, GCHapticsLocality locality, uint16_t value,
               float sharpness) {
        if (last == value) {
            return;
        }
        [player stopAtTime:CHHapticTimeImmediate error:nil];
        player = nil;
        last = value;
        if (!value) {
            return;
        }
        if (!engine) {
            engine = [haptics createEngineWithLocality:locality];
            if (![engine startAndReturnError:nil]) {
                engine = nil;
                return;
            }
        }
        auto intensity = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticIntensity
                          value:float(value) / 65535.f];
        auto sharp = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticSharpness
                          value:sharpness];
        auto event = [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                                   parameters:@[ intensity, sharp ]
                                                 relativeTime:0
                                                     duration:1];
        auto pattern = [[CHHapticPattern alloc] initWithEvents:@[ event ] parameters:@[] error:nil];
        if (!pattern) {
            return;
        }
        player = [engine createAdvancedPlayerWithPattern:pattern error:nil];
        player.loopEnabled = YES;
        player.loopEnd = 1;
        [player startAtTime:CHHapticTimeImmediate error:nil];
    }
};
struct Controller {
    GCController* current = nil;
    Feedback low, high;
    void stop() {
        low.stop();
        high.stop();
        current = nil;
    }
    Pad sample(uint32_t motors) {
        @autoreleasepool {
            GCController* next = GCController.current ?: GCController.controllers.firstObject;
            if (next != current) {
                stop();
                current = next;
            }
            GCExtendedGamepad* pad = current.extendedGamepad;
            if (!pad) {
                return {};
            }
            auto h = current.haptics;
            if (h) {
                low.level(h, GCHapticsLocalityLeftHandle, motors & 65535, 0);
                high.level(h, GCHapticsLocalityRightHandle, motors >> 16, 1);
            }
            GCControllerButtonInput* buttons[] = {pad.buttonMenu,
                                                  pad.buttonOptions,
                                                  pad.buttonA,
                                                  pad.buttonB,
                                                  pad.buttonX,
                                                  pad.buttonY,
                                                  pad.dpad.up,
                                                  pad.dpad.down,
                                                  pad.dpad.left,
                                                  pad.dpad.right,
                                                  pad.leftShoulder,
                                                  pad.rightShoulder,
                                                  pad.leftThumbstickButton,
                                                  pad.rightThumbstickButton};
            uint32_t bits = 0;
            for (unsigned i = 0; i < std::size(buttons); ++i) {
                bits |= uint32_t(buttons[i].pressed) << i;
            }
            return {bits,
                    pad.leftTrigger.value,
                    pad.rightTrigger.value,
                    pad.leftThumbstick.xAxis.value,
                    pad.leftThumbstick.yAxis.value,
                    pad.rightThumbstick.xAxis.value,
                    pad.rightThumbstick.yAxis.value};
        }
    }
};
struct Press {
    uint64_t from, to;
    uint8_t vk;
    float amount;
};
class Playback {
    std::vector<Press> keys_;
    uint64_t start_ = UINT64_MAX, end_ = 0, last_ = 0, elapsed_ = 0;
    void add(View data) {
        uint64_t from = number(take(data, ':')) * 1e6;
        auto vk = key(take(data, ':'));
        bool timed = !data.empty();
        uint64_t length = timed ? number(take(data, ':')) * 1e6 : 200000;
        float amount = data.empty() ? 1.f : float(number(data, 1));
        keys_.push_back({from, from + length, vk, amount});
        if (timed) {
            start_ = std::min(start_, from);
            end_ = std::max(end_, from + length);
        }
    }

  public:
    explicit Playback(View script) {
        while (!script.empty()) {
            add(take(script, ','));
        }
    }
    bool finished() const {
        return std::ranges::all_of(keys_, [&](const Press& key) { return elapsed_ >= key.to; });
    }
    Keys sample(uint64_t now, uint64_t read, Host& host) {
        auto previous = elapsed_;
        if (last_ && (elapsed_ < start_ || elapsed_ >= end_ || now - read < 100000)) {
            elapsed_ += now - last_;
        }
        if ((previous < start_ || (!last_ && !start_)) && elapsed_ >= start_) {
            host.inputBoundary(true);
        }
        if (previous < end_ && elapsed_ >= end_) {
            host.inputBoundary(false);
        }
        last_ = now;
        Keys values{};
        for (auto& k : keys_) {
            if (k.from <= elapsed_ && elapsed_ < k.to) {
                values[k.vk] = k.amount;
            }
        }
        return values;
    }
};
using Id = std::array<uint8_t, 32>;
struct Info {
    uint32_t size = sizeof(Info);
    uint16_t metadata[14]{};
    Id id{}, root{};
    uint32_t family = 0, caps = 0, kind = 0, motors = 0;
    uint64_t extra[26]{};
};
static_assert(offsetof(Info, id) == 32 && sizeof(Info) == 320);
} // namespace
class GameInput {
    struct Object {
        uint64_t* table;
        GameInput* owner;
    };
    struct Device {
        uint64_t* table;
        GameInput* owner;
        uint64_t index;
        Info info;
    };
    struct Reading {
        uint64_t* table;
        std::atomic_uint32_t refs{1};
        Device* device = nullptr;
        uint64_t time = 0, sequence = 0;
        const char* trace = nullptr;
        Pad pad{};
        std::vector<Key> keys;
        void tracePad(const char* action) const {
            if (trace) {
                std::fprintf(stderr, "%s gamepad %s sequence=%llu buttons=%u\n", trace, action,
                             (unsigned long long)sequence, pad.buttons);
            }
        }
        uint32_t kind() const {
            return device->info.kind;
        }
        auto order() const {
            return std::tuple(time, device->index, sequence);
        }
    };
    struct Callback {
        uint64_t id, context, target;
    };
    struct Notice {
        Callback cb;
        Device* device;
        uint64_t time;
    };
    Host& host_;
    std::array<uint64_t, 22> methods_{};
    std::array<uint64_t, 21> deviceMethods_{};
    std::array<uint64_t, 25> readingMethods_{};
    Object object_{methods_.data(), this};
    std::array<Device, 2> devices_{};
    std::array<std::deque<Reading*>, 2> history_;
    std::unordered_map<Reading*, std::unique_ptr<Reading>> readings_;
    std::map<uint64_t, Callback> subscribers_;
    std::multimap<uint64_t, std::thread::id> running_;
    std::vector<Notice> pending_;
    std::mutex lock_;
    std::condition_variable returned_;
    Playback replay_;
    Controller controller_;
    bool physical_ = std::getenv("MARTINI_KEYS") == nullptr;
    const bool liveAfterKeys_ = !physical_ && WindowKeys::liveAfterKeys();
    double sensitivity_ = physical_ ? MouseLook::sensitivity() : 0;
    bool padActive_ = false;
    std::optional<Pad> base_;
    std::atomic_uint32_t motors_ = 0;
    uint64_t next_ = 1, read_ = 0;
    std::atomic_uint32_t policy_{0};
    std::jthread worker_;
    static uint32_t create(Object** out) {
        if (!out) {
            return invalid;
        }
        auto& self = *ThreadEnvironment::currentHost().input_;
        std::scoped_lock guard(self.lock_);
        if (!self.worker_.joinable()) {
            self.update(micros());
            self.worker_ = std::jthread([&self](std::stop_token stop) { self.poll(stop); });
        }
        *out = &self.object_;
        return 0;
    }
    void push(size_t index, uint64_t time, const Pad& pad, std::vector<Key> keys) {
        auto& list = history_[index];
        if (!list.empty() && list.back()->pad == pad && list.back()->keys == keys) {
            return;
        }
        auto data = std::make_unique<Reading>();
        auto* r = data.get();
        r->table = readingMethods_.data();
        r->device = &devices_[index];
        r->time = time;
        r->sequence = list.empty() ? 1 : list.back()->sequence + 1;
        r->pad = pad;
        if (index == 0 && host_.diagnostic() && (!physical_ || liveAfterKeys_)) {
            r->trace = physical_ ? "live" : "scripted";
            r->tracePad("change");
        }
        r->keys = std::move(keys);
        readings_.emplace(r, std::move(data));
        list.push_back(r);
        if (list.size() > 32) {
            drop(list.front());
            list.pop_front();
        }
    }
    uint32_t drop(Reading* reading) {
        uint32_t count = --reading->refs;
        if (!count) {
            readings_.erase(reading);
        }
        return count;
    }
    void handOffInput() {
        if (!physical_ && liveAfterKeys_ && replay_.finished()) {
            // Discard motion that accumulated behind the account picker.
            MouseLook::window().clear();
            sensitivity_ = MouseLook::sensitivity();
            physical_ = true;
            if (host_.diagnostic()) {
                std::fputs("script complete; live controller and window input enabled\n", stderr);
            }
        }
    }
    void update(uint64_t now) {
        auto held = replay_.sample(now, read_, host_);
        handOffInput();
        const auto live = WindowKeys::window().sample();
        std::vector<Key> keys;
        for (unsigned vk = 0; vk < held.size(); ++vk) {
            if (physical_ && live[vk]) {
                held[vk] = 1.f;
            }
            if (held[vk]) {
                keys.push_back({0, 0, uint8_t(vk), 0});
            }
        }
        auto base = physical_ ? controller_.sample(motors_.load()) : Pad{};
        padActive_ =
            physical_ && (base.buttons || std::max(base.leftTrigger, base.rightTrigger) > .02f ||
                          std::max(std::hypot(base.x, base.y), std::hypot(base.rx, base.ry)) > .1f);
        base = mergePad(base, controller(held));
        if (sensitivity_ && padActive_) {
            MouseLook::window().clear(false);
        }
        if (!sensitivity_ || base_ != base || padActive_) {
            push(0, now, base, {});
        }
        base_ = base;
        push(1, now, {}, std::move(keys));
    }
    void poll(std::stop_token stop) {
        while (!stop.stop_requested() && !host_.exitCode()) {
            std::this_thread::sleep_for(milliseconds(8));
            std::vector<Notice> notices;
            {
                std::scoped_lock guard(lock_);
                update(micros());
                pending_.swap(notices);
            }
            for (auto& n : notices) {
                deliver(n);
            }
        }
        @autoreleasepool {
            controller_.stop();
        }
        host_.finishThread();
    }
    bool owns(Device* d) const {
        return d == &devices_[0] || d == &devices_[1];
    }
    static uint32_t hand(Reading** out, Reading* found) {
        if (!out) {
            return invalid;
        }
        *out = found;
        if (!found) {
            return noReading;
        }
        ++found->refs;
        return 0;
    }
    void sampleMouse(uint32_t kind, Device* device) {
        if (!sensitivity_ || !(kind & padKind) || (device && device != &devices_[0])) {
            return;
        }
        auto& mouse = MouseLook::window();
        if (padActive_) {
            return mouse.clear(false);
        }
        auto pad = *base_;
        auto sample = mouse.sample(sensitivity_);
        pad.buttons |= sample.buttons;
        pad.leftTrigger = std::max(pad.leftTrigger, sample.leftTrigger);
        pad.rightTrigger = std::max(pad.rightTrigger, sample.rightTrigger);
        pad.rx = std::clamp(pad.rx + sample.rx, -1.f, 1.f);
        pad.ry = std::clamp(pad.ry + sample.ry, -1.f, 1.f);
        push(0, read_, pad, {});
    }
    static uint32_t latest(Object* obj, uint32_t kind, Device* device, Reading** out) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        self.read_ = micros();
        self.sampleMouse(kind, device);
        if (device && !self.owns(device)) {
            return invalid;
        }
        Reading* result = nullptr;
        for (auto& history : self.history_) {
            auto* last = history.back();
            if ((!device || device == last->device) && (kind & last->kind()) &&
                (!result || result->order() < last->order())) {
                result = last;
            }
        }
        return hand(out, result);
    }
    template <bool forward> static Reading* choose(Reading* best, Reading* item, Reading* from) {
        auto closer = [](Reading* a, Reading* b) {
            return forward ? a->order() < b->order() : a->order() > b->order();
        };
        return closer(from, item) && (!best || closer(item, best)) ? item : best;
    }
    template <bool forward>
    static uint32_t relative(Object* obj, Reading* from, uint32_t kind, Device* device,
                             Reading** out) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        if (!self.readings_.contains(from) || (device && device != from->device)) {
            return invalid;
        }
        if (from->sequence < self.history_[from->device->index].front()->sequence) {
            return 0x838a0004;
        }
        Reading* result = nullptr;
        for (auto& history : self.history_) {
            auto* tail = history.back();
            if ((device && tail->device != device) || !(kind & tail->kind())) {
                continue;
            }
            for (auto* item : history) {
                result = choose<forward>(result, item, from);
            }
        }
        return hand(out, result);
    }
    static uint32_t temporal(Object* obj, uint64_t time, Device* device, Reading** out) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        if (!self.owns(device)) {
            return invalid;
        }
        auto& list = self.history_[device->index];
        auto it = std::find_if(list.rbegin(), list.rend(),
                               [&](Reading* item) { return item->time <= time; });
        return hand(out, it == list.rend() ? nullptr : *it);
    }
    void deliver(Notice n) {
        std::multimap<uint64_t, std::thread::id>::iterator it;
        {
            std::scoped_lock guard(lock_);
            if (!subscribers_.contains(n.cb.id)) {
                return;
            }
            it = running_.emplace(n.cb.id, std::this_thread::get_id());
        }
        auto args = std::array<uint64_t, 6>{
            n.cb.id, n.cb.context, reinterpret_cast<uint64_t>(n.device), n.time, 3, 0};
        if (!host_.invokeAddress(n.cb.target, args)) {
            host_.requestExit(0xc0000005);
        }
        {
            std::scoped_lock guard(lock_);
            running_.erase(it);
        }
        returned_.notify_all();
    }
    void enumerate(Callback cb, Device* device, uint32_t kind, std::vector<Notice>& notifications) {
        auto time = micros();
        for (auto& d : devices_) {
            if ((!device || device == &d) && (kind & d.info.kind)) {
                notifications.push_back({cb, &d, time});
            }
        }
    }
    static uint32_t subscribe(Object* obj, Device* device, uint32_t kind, uint32_t status,
                              uint32_t mode, uint64_t ctx, uint64_t target, uint64_t* out) {
        if (!target) {
            return invalid;
        }
        auto& self = *obj->owner;
        std::vector<Notice> notices;
        {
            std::scoped_lock guard(self.lock_);
            Callback cb{self.next_++, ctx, target};
            self.subscribers_.emplace(cb.id, cb);
            if (out) {
                *out = cb.id;
            }
            if (mode && (status & 3)) {
                self.enumerate(cb, device, kind, mode == 1 ? self.pending_ : notices);
            }
        }
        for (auto& n : notices) {
            self.deliver(n);
        }
        return 0;
    }
    static void stop(Object* obj, uint64_t token) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        self.subscribers_.erase(token);
    }
    static uint8_t remove(Object* obj, uint64_t token, uint64_t timeout) {
        auto& self = *obj->owner;
        std::unique_lock guard(self.lock_);
        self.subscribers_.erase(token);
        auto [first, last] = self.running_.equal_range(token);
        if (std::any_of(first, last, [](const auto& pair) {
                return pair.second == std::this_thread::get_id();
            })) {
            return 0;
        }
        auto ready = [&] { return !self.running_.contains(token); };
        if (timeout > uint64_t(INT64_MAX / 2000)) {
            self.returned_.wait(guard, ready);
            return 1;
        }
        return self.returned_.wait_for(guard, microseconds(timeout), ready);
    }
    static uint32_t find(Object* obj, const Id* id, Device** out) {
        if (!id || !out) {
            return invalid;
        }
        for (auto& dev : obj->owner->devices_) {
            if (dev.info.id == *id) {
                *out = &dev;
                return 0;
            }
        }
        *out = nullptr;
        return absent;
    }
    static uint32_t token(Object* obj, uint64_t* out) {
        if (out) {
            auto& self = *obj->owner;
            std::scoped_lock lock(self.lock_);
            *out = self.next_++;
        }
        return 0;
    }
    static uint32_t fail(uint64_t* out, uint32_t code) {
        if (out) {
            *out = 0;
        }
        return code;
    }
    void optionalDevices() {
        // The reference registers reading/system callbacks but only dispatches device events.
        auto& m = methods_;
        m[8] = host_.method(
            "iiwfiii>w", +[](Object* obj, uint64_t, uint32_t, float, uint64_t, uint64_t,
                             uint64_t* out) { return token(obj, out); });
        m[10] = m[11] = host_.method(
            "iiiii>w", +[](Object* obj, uint64_t, uint64_t, uint64_t, uint64_t* out) {
                return token(obj, out);
            });
        m[14] =
            host_.method("ii>w", +[](Object*, uint64_t* out) { return fail(out, 0x80004001u); });
        m[15] = host_.method(
            "iwi>w", +[](Object*, uint32_t, uint64_t* out) { return fail(out, 0x80004001u); });
        m[17] = m[18] = m[19] = host_.method(
            "iii>w", +[](Object*, uint64_t, uint64_t* out) { return fail(out, absent); });
        m[20] = host_.method(
            "iwwbb>w", +[](Object*, uint32_t, uint32_t, uint8_t, uint8_t) { return 0u; });
    }
    void readings() {
        auto& m = readingMethods_;
        auto empty = host_.method("i>i", +[](Reading*) { return uint64_t(0); });
        for (auto index : {7, 8, 9, 10, 11, 12, 13, 17, 18, 19, 20, 21, 23, 24}) {
            m[index] = empty;
        }
        // Neither the gamepad nor the keyboard supplies a mouse state.
        m[16] = host_.method("ii>b", +[](Reading*, void*) { return uint8_t(0); });
        m[1] = host_.method("i>w", +[](Reading* r) { return ++r->refs; });
        m[2] = host_.method(
            "i>w", +[](Reading* r) {
                auto& self = *r->device->owner;
                std::scoped_lock guard(self.lock_);
                return self.drop(r);
            });
        m[3] = host_.method("i>w", +[](Reading* r) { return r->kind(); });
        m[4] = host_.method(
            "iw>i", +[](Reading* r, uint32_t kind) { return r->kind() & kind ? r->sequence : 0; });
        m[5] = host_.method("i>i", +[](Reading* r) { return r->time; });
        m[6] = host_.method(
            "ii>v", +[](Reading* r, Device** d) {
                if (d) {
                    *d = r->device;
                }
            });
        m[14] = host_.method("i>w", +[](Reading* r) { return uint32_t(r->keys.size()); });
        m[15] = host_.method(
            "iwi>w", +[](Reading* r, uint32_t count, Key* out) {
                if (!out) {
                    return 0u;
                }
                auto n = std::min(count, uint32_t(r->keys.size()));
                std::copy_n(r->keys.begin(), n, out);
                return n;
            });
        m[22] = host_.method(
            "ii>b", +[](Reading* r, Pad* out) -> uint8_t {
                if (!out || r->kind() != padKind) {
                    return 0;
                }
                if (r->pad.buttons) {
                    r->tracePad("read");
                }
                *out = r->pad;
                return 1;
            });
    }
    void devices() {
        auto& m = deviceMethods_;
        m[3] = host_.method("i>i", +[](Device* d) { return &d->info; });
        m[4] = host_.method("i>w", +[](Device*) { return 3u; });
        m[10] = host_.method(
            "ii>v", +[](Device* d, const float* levels) {
                if (d->index) {
                    return;
                }
                auto speed = [](float x) {
                    return x > 0 ? uint32_t(std::min(x, 1.f) * 65535.f) : 0u;
                };
                d->owner->motors_.store(levels ? speed(levels[0]) | (speed(levels[1]) << 16) : 0u);
            });
        for (size_t n = 0; n < devices_.size(); ++n) {
            auto& d = devices_[n];
            d.table = m.data();
            d.index = n;
            d.owner = this;
            d.info.kind = n ? keyboardKind : padKind;
            std::memcpy(d.info.id.data(), "victory", 7);
            d.info.id.back() = 5 + n;
            d.info.root = d.info.id;
        }
    }

  public:
    explicit GameInput(Host& host)
        : host_(host), replay_(std::getenv("MARTINI_KEYS") ? std::getenv("MARTINI_KEYS") : "") {
        host.bind("GameInputCreate", "i>w", create);
        methods_[0] = readingMethods_[0] = deviceMethods_[0] = host.method(
            "iii>w", +[](uint64_t, uint64_t, uint64_t* out) {
                if (out) {
                    *out = 0;
                }
                return 0x80004002u;
            });
        methods_[1] = methods_[2] = deviceMethods_[1] = deviceMethods_[2] =
            host.method("i>w", +[](uint64_t) { return 1u; });
        methods_[3] = host.method("i>i", +[](Object*) { return micros(); });
        methods_[4] = host.method("iwii>w", latest);
        methods_[5] = host.method("iiwii>w", relative<true>);
        methods_[6] = host.method("iiwii>w", relative<false>);
        methods_[7] = host.method("iiii>w", temporal);
        optionalDevices();
        methods_[9] = host.method("iiwwwiii>w", subscribe);
        methods_[12] = host.method("ii>v", stop);
        methods_[13] = host.method("iii>b", remove);
        methods_[16] = host.method("iii>w", find);
        methods_[21] = host.method(
            "iw>v", +[](Object* self, uint32_t value) { self->owner->policy_ = value; });
        devices();
        readings();
        host.requireMethods(methods_, "GameInput");
        host.requireMethods(readingMethods_, "GameInputReading");
        host.requireMethods(deviceMethods_, "GameInputDevice");
    }
    void shutdown() {
        if (worker_.joinable()) {
            worker_.request_stop();
            worker_.join();
        }
    }
};
void Host::stopInput() {
    input_->shutdown();
}
std::shared_ptr<GameInput> bindGameInput(Host& host) {
    return std::make_shared<GameInput>(host);
}
} // namespace martini::xbox
