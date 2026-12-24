#pragma once

#include "compiler.h"
#include "layout.h"
#include "native.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <memory>
#include <span>

namespace martini {

// A single submission lane owns all lookups, replacement and calls into native code.
// A pending slot cannot be evicted. Only the serial worker touches the LLVM session.
class PassCache {
public:
    static constexpr std::size_t ways = 8;
    static constexpr std::size_t capacity = 256;

    explicit PassCache(const Encoders& encoders);
    ~PassCache();
    PassCache(const PassCache&) = delete;
    PassCache& operator=(const PassCache&) = delete;

    struct Slot {
        Layout layout;
        PassCache* owner = nullptr;
        Slot* successor = nullptr;
        std::uint64_t last_use = 0;
        std::size_t comparisons = 0;
        NativePass run = nullptr;
        std::atomic<bool> pending{false};
    };

    [[nodiscard]] Slot* lookup(const Layout& layout, PassStats& stats);
    // Called by the serialized bridge lane, never by the compilation worker.
    void realtime(bool frozen) {
        realtime_ = true;
        frozen_ = frozen;
    }
    void finish();
    void snapshot(PassStats& stats) const;

private:
    struct Observation {
        std::uint64_t key = 0;
        unsigned sightings = 0;
    };

    [[nodiscard]] Slot* victim(std::span<Slot> group);
    void admit(std::span<Slot> group, const Layout& layout, PassStats& stats);
    static void publish(void* context) noexcept;
    NativePass compile(const Slot& slot) noexcept;

    Encoders encoders_;
    std::array<Slot, capacity> slots_{};
    std::array<Observation, 1024> observations_{};
    dispatch_queue_t queue_;
    std::unique_ptr<NativeCompiler> compiler_;
    bool realtime_ = false;
    bool frozen_ = false;
    std::atomic<std::uint64_t> next_admission_{0};
    std::atomic<unsigned> outstanding_{0};
    std::atomic<std::uint64_t> compiled_{0};
    std::atomic<std::uint64_t> failures_{0};
    std::atomic<std::uint64_t> compile_us_{0};
};

} // namespace martini
