#include "compiler.h"

#include "cache.h"
#include "layout.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <span>

namespace martini {
namespace {

// Cheap rejection before a speculative call into a large unrolled guard. The native
// guard still checks every header and dynamic count before the first callback.
bool candidate(const Layout& layout, std::span<const Word> body, Entry entry) {
    const auto& end = layout.boundary();
    if (entry == Entry::Whole && end.kind != Kind::EndPass) {
        return false;
    }
    if (layout.needs_pipeline && entry != Entry::Bound) {
        return false;
    }
    return body.size() >= layout.body_words + end.length &&
           body.front() == layout.commands.front().header() &&
           body[layout.body_words] == end.header();
}

} // namespace

struct PassCompiler::State {
    explicit State(const Encoders& handlers) : encoders(handlers), cache(handlers) {}

    const Encoders encoders;
    PassCache cache;
    // Reuse storage instead of clearing 128 commands on every miss.
    Layout scratch;
    PassCache::Slot* last = nullptr;
    // WinMac already finds EndPass in its split scan. Length discriminates variable
    // draw counts even if the previous pass offers no clue. Hints name stable slots,
    // never code pointers: replacements still require a fresh guard and acquire.
    std::array<PassCache::Slot*, 1024> lengths{};
    PassStats counts;

    Segment replay(PassCache::Slot& slot, std::span<const Word> body, void* context, Entry entry) {
        const auto& layout = slot.layout;
        if (!candidate(layout, body, entry) || slot.pending.load(std::memory_order_acquire) ||
            slot.run == nullptr) {
            return {};
        }
        const auto result = slot.run(context, body.data());
        if (result == 0) {
            ++counts.guard_failures;
            return {};
        }
        slot.last_use = counts.attempts;
        ++counts.replays;
        counts.partial_replays += entry == Entry::Resume || entry == Entry::Bound ||
                                  layout.boundary().kind != Kind::EndPass;
        counts.comparisons += slot.comparisons;
        counts.commands += layout.count - 1;
        counts.elided += result - 1;
        return {layout.body_words, true, layout.more(), layout.body_count(), layout.fingerprint};
    }

    Segment fallback() {
        counts.fallback_commands += scratch.body_count();
        return {
            scratch.body_words, false, scratch.more(), scratch.body_count(), scratch.fingerprint};
    }

    Segment lookup(std::span<const Word> body, void* context, Entry entry) {
        const auto status = decode(body, encoders, entry, scratch);
        if (status == Decoded::Invalid) {
            ++counts.rejected;
            return {};
        }
        if (status == Decoded::NoDraw) {
            ++counts.no_draw;
            ++counts.rejected;
            return fallback();
        }
        auto* slot = cache.lookup(scratch, counts);
        if (slot == nullptr) {
            return fallback();
        }
        const auto result = replay(*slot, body, context, entry);
        if (!result.replayed) {
            ++counts.unavailable;
            return fallback();
        }
        if (last != nullptr) {
            ++counts.prediction_misses;
            last->successor = slot;
        }
        last = slot;
        return result;
    }
};

PassCompiler::PassCompiler(const Encoders& encoders) : state_(std::make_unique<State>(encoders)) {}

PassCompiler::~PassCompiler() = default;

std::size_t PassCompiler::try_encode(std::span<const Word> body, void* context) noexcept {
    const auto result = try_segment(body, context, Entry::Whole);
    return result.replayed ? result.words : 0;
}

Segment PassCompiler::try_segment(std::span<const Word> body, void* context, Entry entry) noexcept {
    ++state_->counts.attempts;
    state_->counts.passes += entry == Entry::Whole || entry == Entry::Begin;
    auto*& hint = state_->lengths[body.size() % state_->lengths.size()];
    if (state_->last == nullptr) {
        const auto first = state_->lookup(body, context, entry);
        hint = state_->last;
        return first;
    }
    auto* predicted = state_->last->successor;
    const auto fast = state_->replay(*predicted, body, context, entry);
    if (fast.replayed) {
        state_->last = predicted;
        ++state_->counts.prediction_hits;
        return fast;
    }
    if (hint != nullptr && hint != predicted) {
        const auto result = state_->replay(*hint, body, context, entry);
        if (result.replayed) {
            state_->last->successor = hint;
            state_->last = hint;
            ++state_->counts.length_hits;
            ++state_->counts.prediction_hits;
            return result;
        }
    }
    const auto result = state_->lookup(body, context, entry);
    if (result.replayed) {
        hint = state_->last;
    }
    return result;
}

PassStats PassCompiler::stats() const noexcept {
    auto snapshot = state_->counts;
    state_->cache.snapshot(snapshot);
    return snapshot;
}

Segment PassCompiler::inspect(std::span<const Word> body, Entry entry) noexcept {
    auto& layout = state_->scratch;
    if (decode(body, state_->encoders, entry, layout) != Decoded::Ready) {
        return {};
    }
    return {layout.body_words, false, layout.more(), layout.body_count(), layout.fingerprint};
}

void PassCompiler::realtime(bool frozen) noexcept {
    state_->cache.realtime(frozen);
}

void PassCompiler::finish_compilation() {
    state_->cache.finish();
}

} // namespace martini
