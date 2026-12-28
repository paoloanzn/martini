#pragma once
#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <utility>

namespace martini::xbox {
// AppKit and the GameInput poller run on different threads. Keep keyboard
// state separate from mouse capture: losing focus releases both.
class WindowKeys {
    std::mutex lock_;
    std::bitset<256> down_;

  public:
    static WindowKeys& window() {
        static WindowKeys keys;
        return keys;
    }
    static bool liveAfterKeys() {
        const char* value = std::getenv("MARTINI_LIVE_AFTER_KEYS");
        return value && std::string_view(value) == "1";
    }
    void set(uint8_t key, bool pressed) {
        std::scoped_lock lock(lock_);
        down_.set(key, pressed);
    }
    auto sample() {
        std::scoped_lock lock(lock_);
        return down_;
    }
    void clear() {
        std::scoped_lock lock(lock_);
        down_.reset();
    }
};
// gameinput_mouse_look.rs. The window produces edges; a title read, not the
// polling thread, consumes them. A click between two reads must survive.
class MouseLook {
    mutable std::mutex lock_;
    double dx_ = 0, dy_ = 0;
    uint32_t held_ = 0, pressed_ = 0, wheel_ = 0, lastWheel_ = 0;

  public:
    struct Sample {
        uint32_t buttons;
        float leftTrigger, rightTrigger, rx, ry;
        bool operator==(const Sample&) const = default;
    };
    static MouseLook& window() {
        static MouseLook instance;
        return instance;
    }
    static double sensitivity() {
        const char* mode = std::getenv("MARTINI_MOUSE");
        const char* enabled = std::getenv("MARTINI_MOUSE_LOOK");
        if ((enabled && std::string_view(enabled) == "0") ||
            (mode && std::string_view(mode) == "only")) {
            return 0;
        }
        if (const char* text = std::getenv("MARTINI_MOUSE_LOOK_SENSITIVITY")) {
            char* end = nullptr;
            double v = std::strtod(text, &end);
            while (*end == ' ' || *end == '\t') {
                ++end;
            }
            if (!*end && std::isfinite(v) && v > 0) {
                return v;
            }
        }
        return 0.025;
    }
    void motion(double dx, double dy) {
        if (std::isfinite(dx) && std::isfinite(dy)) {
            std::scoped_lock lock(lock_);
            dx_ += dx;
            dy_ += dy;
        }
    }
    void button(unsigned index, bool down) {
        if (index >= 2) {
            return;
        }
        std::scoped_lock lock(lock_);
        uint32_t bit = 1u << index;
        if (down) {
            pressed_ |= bit;
            held_ |= bit;
        } else {
            held_ &= ~bit;
        }
    }
    void scroll(double dy) {
        std::scoped_lock lock(lock_);
        if (dy > 0) {
            wheel_ |= 0x400;
        }
        if (dy < 0) {
            wheel_ |= 0x800;
        }
    }
    Sample sample(double sensitivity) {
        std::scoped_lock lock(lock_);
        auto buttons = held_ | std::exchange(pressed_, 0);
        auto wheel = wheel_ & ~lastWheel_;
        wheel_ &= ~wheel;
        lastWheel_ = wheel;
        return {wheel, float(bool(buttons & 1)), float(bool(buttons & 2)),
                float(std::clamp(std::exchange(dx_, 0.) * sensitivity, -1., 1.)),
                float(std::clamp(-std::exchange(dy_, 0.) * sensitivity, -1., 1.))};
    }
    void clear(bool release = true) {
        std::scoped_lock lock(lock_);
        dx_ = dy_ = 0;
        pressed_ = wheel_ = lastWheel_ = 0;
        if (release) {
            held_ = 0;
        }
    }
};
} // namespace martini::xbox
