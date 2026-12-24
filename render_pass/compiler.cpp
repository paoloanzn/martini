#include "compiler.h"

#include "layout.h"
#include "native.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <memory>
#include <span>

namespace martini {
namespace {

struct Slot {
    Layout layout;
    std::atomic<NativePass> entry{nullptr};
    Slot* successor = nullptr; // Submission lane only: predict A -> B -> C across frames.

    [[nodiscard]] std::size_t
    replay(std::span<const Word> body, void* context, PassStats& stats) const noexcept {
        const auto run = entry.load(std::memory_order_acquire);
        const auto& end = layout.commands[layout.count - 1];
        if (run == nullptr || body.size() < layout.body_words + end.length) {
            return 0;
        }
        const auto result = run(context, body.data());
        if (result == 0) {
            return 0;
        }
        ++stats.replays;
        stats.commands += layout.count - 1;
        stats.elided += result - 1;
        return layout.body_words;
    }
};

struct Observation {
    std::uint64_t fingerprint = 0;
    unsigned sightings = 0;

    bool hot(std::uint64_t key) {
        if (fingerprint != key) {
            *this = {key, 0};
        }
        return ++sightings >= 3;
    }
};

} // namespace

struct PassCompiler::State {
    explicit State(const Encoders& handlers) : encoders(handlers) {}

    const Encoders encoders;
    // Fixed addresses: no eviction or reclamation while a generated function can run.
    std::array<Slot, 64> slots{};
    std::size_t reserved = 0;
    std::array<Observation, 256> observations{};
    Slot* last = nullptr;

    // Only the serial queue touches these two fields. Publish the result, never a partial function.
    std::unique_ptr<NativeCompiler> compiler;
    std::size_t next = 0;
    dispatch_queue_t queue = dispatch_queue_create("martini.render_pass", DISPATCH_QUEUE_SERIAL);

    PassStats counts;
    std::atomic<std::uint64_t> compiled{0};
    std::atomic<std::uint64_t> failures{0};
    std::atomic<std::uint64_t> compile_us{0};

    NativePass compile(std::size_t id) noexcept try {
        if (!compiler) {
            compiler = std::make_unique<NativeCompiler>();
        }
        return compiler->compile(slots[id].layout, encoders, id);
    } catch (...) {
        // Never unwind through libdispatch. A null entry keeps the interpreter in charge.
        return nullptr;
    }

    static void compile_next(void* opaque) noexcept {
        auto& self = *static_cast<State*>(opaque);
        const auto id = self.next++;
        const auto start = std::chrono::steady_clock::now();
        const auto run = self.compile(id);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
        self.compile_us.fetch_add(static_cast<std::uint64_t>(micros), std::memory_order_relaxed);
        auto& counter = run != nullptr ? self.compiled : self.failures;
        counter.fetch_add(1, std::memory_order_relaxed);
        self.slots[id].entry.store(run, std::memory_order_release);
    }

    void remember(Slot& current) {
        if (last != nullptr) {
            last->successor = &current;
        }
        last = &current;
    }

    std::size_t miss(std::span<const Word> body, void* context) {
        Layout layout;
        if (!decode(body, encoders, layout)) {
            ++counts.rejected;
            return 0;
        }
        const auto key = layout.fingerprint;
        for (auto& slot : std::span{slots}.first(reserved)) {
            if (slot.layout.fingerprint == key) {
                remember(slot);
                const auto consumed = slot.replay(body, context, counts);
                counts.unavailable += consumed == 0;
                return consumed;
            }
        }
        if (reserved == slots.size()) {
            ++counts.saturated;
            return 0;
        }
        ++counts.cold;
        if (observations[key % observations.size()].hot(key)) {
            auto& slot = slots[reserved++];
            slot.layout = layout;
            slot.successor = &slot;
            remember(slot);
            dispatch_async_f(queue, this, compile_next);
        }
        return 0;
    }
};

PassCompiler::PassCompiler(const Encoders& encoders) : state_(std::make_unique<State>(encoders)) {}

PassCompiler::~PassCompiler() {
    finish_compilation();
    dispatch_release(state_->queue);
}

std::size_t PassCompiler::try_encode(std::span<const Word> body, void* context) noexcept {
    ++state_->counts.attempts;
    if (state_->last != nullptr) {
        auto* predicted = state_->last->successor;
        const auto consumed = predicted->replay(body, context, state_->counts);
        if (consumed != 0) {
            state_->last = predicted;
            return consumed;
        }
        ++state_->counts.prediction_misses;
    }
    return state_->miss(body, context);
}

PassStats PassCompiler::stats() const noexcept {
    auto snapshot = state_->counts;
    snapshot.compiled = state_->compiled.load(std::memory_order_relaxed);
    snapshot.failures = state_->failures.load(std::memory_order_relaxed);
    snapshot.compile_us = state_->compile_us.load(std::memory_order_relaxed);
    return snapshot;
}

void PassCompiler::finish_compilation() {
    dispatch_sync_f(state_->queue, nullptr, [](void*) {});
}

} // namespace martini
