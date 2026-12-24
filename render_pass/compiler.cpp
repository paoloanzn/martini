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
namespace {

struct Slot {
    Layout layout;
    std::atomic<NativePass> entry{nullptr};
    Slot* successor = nullptr; // Submission lane only: predict A -> B -> C across frames.

    [[nodiscard]] std::size_t replay(std::span<const Word> body, void* context) const {
        const auto run = entry.load(std::memory_order_acquire);
        const auto& end = layout.commands[layout.count - 1];
        if (run == nullptr || body.size() < layout.body_words + end.length) {
            return 0;
        }
        return run(context, body.data()) != 0 ? layout.body_words : 0;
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

    static void compile_next(void* opaque) {
        auto& self = *static_cast<State*>(opaque);
        if (!self.compiler) {
            self.compiler = std::make_unique<NativeCompiler>();
        }
        const auto id = self.next++;
        auto& slot = self.slots[id];
        const auto run = self.compiler->compile(slot.layout, self.encoders, id);
        slot.entry.store(run, std::memory_order_release);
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
            return 0;
        }
        const auto key = layout.fingerprint;
        for (auto& slot : std::span{slots}.first(reserved)) {
            if (slot.layout.fingerprint == key) {
                remember(slot);
                return slot.replay(body, context);
            }
        }
        if (reserved < slots.size() && observations[key % observations.size()].hot(key)) {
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

std::size_t PassCompiler::try_encode(std::span<const Word> body, void* context) {
    if (state_->last != nullptr) {
        auto* predicted = state_->last->successor;
        const auto consumed = predicted->replay(body, context);
        if (consumed != 0) {
            state_->last = predicted;
            return consumed;
        }
    }
    return state_->miss(body, context);
}

void PassCompiler::finish_compilation() {
    dispatch_sync_f(state_->queue, nullptr, [](void*) {});
}

} // namespace martini
