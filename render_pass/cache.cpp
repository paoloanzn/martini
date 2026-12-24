#include "cache.h"

#include "compiler.h"
#include "layout.h"
#include "native.h"
#include "profiler/profiler.h"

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

// Mix packet lengths into the index too: they live above bit 15 in the wire header.
std::size_t bucket(std::uint64_t key) {
    return ((key ^ (key >> 32U)) * 0x9e3779b97f4a7c15ULL) >> 32U;
}

std::size_t comparisons(const Layout& layout) {
    std::array<unsigned, kind_count> lengths{};
    std::size_t count = 0;
    for (const auto& command : layout.sequence().first(layout.count - 1)) {
        auto& last = lengths[static_cast<std::size_t>(command.kind)];
        count += comparable(command) && last == command.length;
        last = command.length;
    }
    return count;
}

} // namespace

PassCache::PassCache(const Encoders& encoders)
    : encoders_(encoders),
      queue_(dispatch_queue_create("martini.render_pass", DISPATCH_QUEUE_SERIAL)) {}

PassCache::~PassCache() {
    finish();
    dispatch_release(queue_);
}

void PassCache::finish() {
    dispatch_sync_f(queue_, nullptr, [](void*) {});
}

void PassCache::snapshot(PassStats& stats) const {
    stats.compiled = compiled_.load(std::memory_order_relaxed);
    stats.failures = failures_.load(std::memory_order_relaxed);
    stats.compile_us = compile_us_.load(std::memory_order_relaxed);
}

NativePass PassCache::compile(const Slot& slot) noexcept try {
    if (!compiler_) {
        compiler_ = std::make_unique<NativeCompiler>();
    }
    const auto id = static_cast<std::size_t>(&slot - slots_.data());
    return compiler_->compile(slot.layout, encoders_, id);
} catch (...) {
    return nullptr;
}

void PassCache::publish(void* context) noexcept {
    auto& slot = *static_cast<Slot*>(context);
    auto& cache = *slot.owner;
    const auto start = std::chrono::steady_clock::now();
    const auto stamp = martini_begin_span();
    slot.run = cache.compile(slot);
    martini_end_span(stamp, MpCompile, slot.layout.fingerprint, slot.run != nullptr);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    // Repay measured wall time before admitting another job: target <=5% duty
    // over a full work/cooldown cycle, not a hard deadline on any one LLVM call.
    const auto cost = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    cache.next_admission_.store(martini_clock() + 19U * static_cast<Word>(cost),
                                std::memory_order_relaxed);
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
    cache.compile_us_.fetch_add(static_cast<std::uint64_t>(micros), std::memory_order_relaxed);
    auto& counter = slot.run != nullptr ? cache.compiled_ : cache.failures_;
    counter.fetch_add(1, std::memory_order_relaxed);
    slot.pending.store(false, std::memory_order_release);
    cache.outstanding_.fetch_sub(1, std::memory_order_release);
}

PassCache::Slot* PassCache::victim(std::span<Slot> group) {
    Slot* oldest = nullptr;
    for (auto& slot : group) {
        if (slot.pending.load(std::memory_order_acquire)) {
            continue;
        }
        if (slot.run == nullptr) {
            return &slot;
        }
        if (oldest == nullptr || slot.last_use < oldest->last_use) {
            oldest = &slot;
        }
    }
    return oldest;
}

void PassCache::admit(std::span<Slot> group, const Layout& layout, PassStats& stats) {
    // Avoid a backlog of expensive LLVM jobs when a new scene floods the cache.
    const unsigned max_pending = realtime_ ? 1 : 8;
    auto* slot = victim(group);
    if (slot == nullptr || outstanding_.load(std::memory_order_acquire) >= max_pending) {
        ++stats.saturated;
        return;
    }
    if (realtime_ && martini_clock() < next_admission_.load(std::memory_order_relaxed)) {
        ++stats.saturated;
        return;
    }
    stats.evictions += slot->owner != nullptr;
    slot->pending.store(true, std::memory_order_relaxed);
    slot->run = nullptr;
    slot->owner = this;
    slot->layout = layout;
    slot->last_use = stats.attempts;
    slot->successor = slot;
    slot->comparisons = comparisons(layout);
    outstanding_.fetch_add(1, std::memory_order_relaxed);
    dispatch_async_f(queue_, slot, publish);
    ++stats.cold;
}

PassCache::Slot* PassCache::lookup(const Layout& layout, PassStats& stats) {
    const auto index = bucket(layout.fingerprint);
    auto group = std::span{slots_}.subspan(index % (capacity / ways) * ways, ways);
    for (auto& slot : group) {
        if (slot.owner != nullptr && slot.layout.fingerprint == layout.fingerprint) {
            return &slot;
        }
    }
    if (frozen_) {
        ++stats.cold;
        return nullptr;
    }
    auto& seen = observations_[index % observations_.size()];
    if (seen.key != layout.fingerprint) {
        seen = {layout.fingerprint, 0};
    }
    // Require more evidence before displacing a resident in a full set. Reset on
    // admission so an evicted layout cannot immediately evict its replacement.
    const bool full = group.back().owner != nullptr;
    const unsigned replace = realtime_ ? 1024 : 16;
    const unsigned enter = realtime_ ? 64 : 3;
    const unsigned threshold = full ? replace : enter;
    if (++seen.sightings < threshold) {
        ++stats.cold;
        return nullptr;
    }
    seen.sightings = 0;
    admit(group, layout, stats);
    return nullptr;
}

} // namespace martini
