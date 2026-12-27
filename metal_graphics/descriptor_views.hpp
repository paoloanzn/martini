#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <vector>

namespace martini::xbox {
// Descriptors can be copied by the guest with ordinary memory instructions.
// A slot identifies the immutable view, not the location where it was created.
class DescriptorViews {
  public:
    enum Kind : uint32_t {
        constant,
        shader,
        unordered,
        sampler,
        consoleSampler,
        placedShader,
        placedUnordered
    };
    struct View {
        Kind kind;
        bool described = false;
        uint64_t resource = 0, counter = 0;
        std::array<uint32_t, 30> words{};
        auto operator<=>(const View&) const = default;
        bool placed() const {
            return kind == placedShader || kind == placedUnordered;
        }
        bool isUav() const {
            return kind == unordered || kind == placedUnordered;
        }
        // Both ABIs use the same SRV/UAV union. Only placed views prefix
        // it with a ResourceDesc and append the guest address after it.
        const uint32_t* descriptor() const {
            return words.data() + (placed() ? 14 : 0);
        }
        uint64_t placementAddress() const {
            auto d = descriptor();
            return d[10] | (uint64_t(d[11]) << 32);
        }
    };
    void record(uint64_t at, View view) {
        if (!at) {
            return;
        }
        std::scoped_lock guard(lock_);
        auto [it, created] = indices_.try_emplace(view, 0u);
        if (created) {
            it->second = allocate(&it->first);
        }
        uint32_t record[3]{tag, it->second, slots_[it->second].generation};
        std::memcpy(reinterpret_cast<void*>(at), record, sizeof(record));
    }
    void erase(uint64_t resource) {
        std::scoped_lock guard(lock_);
        auto it = byObject_.find(resource);
        if (it == byObject_.end()) {
            return;
        }
        auto stale = std::move(it->second);
        byObject_.erase(it);
        for (auto index : stale) {
            auto& entry = slots_[index];
            for (auto other : {entry.view->resource, entry.view->counter}) {
                if (other && other != resource) {
                    byObject_[other].erase(index);
                }
            }
            indices_.erase(*entry.view);
            entry.view = nullptr;
            if (++entry.generation) {
                free_.push_back(index);
            }
        }
    }
    std::optional<View> lookup(uint64_t at) {
        if (!at) {
            return {};
        }
        std::scoped_lock guard(lock_);
        return lookupLocked(at);
    }
    // A heap can be populated by guest memcpy. Resolve the generation of
    // each live slot under one lock, then drop it before looking up objects.
    using Snapshot = std::vector<std::pair<uint32_t, View>>;
    Snapshot snapshot(uint64_t at, uint32_t count, size_t stride = 32) {
        std::scoped_lock guard(lock_);
        Snapshot result;
        for (uint32_t n = 0; n < count; ++n) {
            if (auto view = lookupLocked(at + stride * n)) {
                result.emplace_back(n, *view);
            }
        }
        return result;
    }
    struct Ranges {
        uint32_t remaining;
        const uint64_t* starts;
        const uint32_t* counts;
        uint32_t used = 0;
        uint32_t available() {
            while (remaining && used == (counts ? *counts : 1u)) {
                --remaining;
                ++starts;
                if (counts) {
                    ++counts;
                }
                used = 0;
            }
            return remaining ? (counts ? *counts : 1u) - used : 0;
        }
        uint64_t take(uint32_t length, size_t stride) {
            auto address = *starts + stride * used;
            used += length;
            return address;
        }
    };
    static void copy(Ranges destination, Ranges source, size_t stride) {
        if (!stride || !destination.starts || !source.starts) {
            return;
        }
        while (auto count = std::min(destination.available(), source.available())) {
            auto dst = destination.take(count, stride), src = source.take(count, stride);
            if (dst && src) {
                std::memmove(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
                             stride * count);
            }
        }
    }

  private:
    static constexpr uint32_t tag = 0x45495676; // vVIE
    struct Entry {
        const View* view = nullptr;
        uint32_t generation = 1;
    };
    std::mutex lock_;
    std::map<View, uint32_t> indices_;
    std::vector<Entry> slots_;
    std::vector<uint32_t> free_;
    std::map<uint64_t, std::set<uint32_t>> byObject_;
    std::optional<View> lookupLocked(uint64_t at) const {
        uint32_t data[3];
        std::memcpy(data, reinterpret_cast<const void*>(at), sizeof(data));
        if (data[0] != tag || data[1] >= slots_.size()) {
            return {};
        }
        auto& slot = slots_[data[1]];
        if (!slot.view || slot.generation != data[2]) {
            return {};
        }
        return *slot.view;
    }
    uint32_t allocate(const View* view) {
        uint32_t index = slots_.size();
        if (free_.empty()) {
            slots_.emplace_back();
        } else {
            index = free_.back();
            free_.pop_back();
        }
        slots_[index].view = view;
        for (auto object : {view->resource, view->counter}) {
            if (object) {
                byObject_[object].insert(index);
            }
        }
        return index;
    }
};
} // namespace martini::xbox
