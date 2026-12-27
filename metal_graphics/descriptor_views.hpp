#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

namespace martini::xbox {
struct GraphicsObject;
// One native/twin.rs index per resource-heap snapshot. A descriptor can be
// mirrored before its first writable view creates a twin. The source lists
// therefore outlive the filtered lists, even if a refresh found no twins.
class CachedTwinIndex {
  public:
    enum Kind { depthSrv, colorSrv, colorUav };
    struct Entry {
        uint32_t slot;
        std::shared_ptr<GraphicsObject> resource;
    };
    using Resource = std::shared_ptr<GraphicsObject>;

    void record(Kind kind, uint32_t slot, const Resource& resource) {
        for (auto k : {depthSrv, colorSrv, colorUav}) {
            if (k != kind || !resource) {
                versions_[k] += sources_[k].erase(slot);
            }
        }
        if (resource && sources_[kind][slot] != resource) {
            sources_[kind][slot] = resource;
            ++versions_[kind];
        }
    }
    bool isCurrent(uint64_t generation) const {
        return valid_ && generation == generation_ && versions_ == mirrored_;
    }
    void refresh(uint64_t generation, const auto& hasTwin) {
        if (isCurrent(generation)) {
            return;
        }
        low_ = UINT32_MAX;
        high_ = 0;
        for (size_t i = 0; i < active_.size(); ++i) {
            auto& out = active_[i];
            if (!valid_ || generation != generation_ || mirrored_[i] != versions_[i]) {
                out.clear();
                for (auto& [slot, resource] : sources_[i]) {
                    if (hasTwin(resource)) {
                        out.push_back({slot, resource});
                    }
                }
                mirrored_[i] = versions_[i];
            }
            if (!out.empty()) {
                low_ = std::min(low_, out.front().slot);
                high_ = std::max(high_, out.back().slot + 1);
            }
        }
        generation_ = generation;
        valid_ = true;
    }
    void visit(uint32_t first, uint32_t end, const auto& use) const {
        if (first >= high_ || end <= low_) {
            return;
        }
        for (auto kind : {depthSrv, colorSrv, colorUav}) {
            const auto& entries = active_[kind];
            auto i = std::ranges::lower_bound(entries, first, {}, &Entry::slot);
            for (; i != entries.end() && i->slot < end; ++i) {
                use(i->resource, kind);
            }
        }
    }

  private:
    std::array<std::map<uint32_t, Resource>, 3> sources_;
    std::array<std::vector<Entry>, 3> active_;
    std::array<uint64_t, 3> versions_{}, mirrored_{};
    uint64_t generation_ = 0;
    uint32_t low_ = UINT32_MAX, high_ = 0;
    bool valid_ = false;
};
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
    using Words = std::array<uint32_t, 4>;
    struct Buffer {
        uint64_t address = 0;
        uint32_t size = 0, stride = 0, count = 0, type = 0;
        static constexpr uint32_t constantType = 0x2403c;
        static constexpr uint32_t structured =
            4 | (5 << 3) | (6 << 6) | (7 << 9) | (22 << 12) | (1 << 24);
        static constexpr uint32_t raw = structured | (3u << 28);
        constexpr Words words() const {
            auto hi = uint32_t(address >> 32) & 0xffff;
            return {uint32_t(address), hi | ((stride & 0x3fff) << 16), count, type};
        }
        static constexpr Buffer constant(uint64_t base, uint32_t length) {
            return {base, length, 16, length / 16 + unsigned(length % 16 != 0), constantType};
        }
        static constexpr Buffer whole(uint64_t base, uint64_t width) {
            auto length = uint32_t(std::min<uint64_t>(width, UINT32_MAX));
            return {base, length, 0, length, raw};
        }
    };
    struct View {
        Kind kind;
        bool described = false;
        uint64_t resource = 0, counter = 0;
        std::array<uint32_t, 30> words{};
        auto operator<=>(const View&) const = default;
        constexpr bool placed() const {
            return kind == placedShader || kind == placedUnordered;
        }
        constexpr bool isUav() const {
            return kind == unordered || kind == placedUnordered;
        }
        // Both ABIs use the same SRV/UAV union. Only placed views prefix
        // it with a ResourceDesc and append the guest address after it.
        constexpr const uint32_t* descriptor() const {
            return words.data() + (placed() ? 14 : 0);
        }
        constexpr uint64_t placementAddress() const {
            auto d = descriptor();
            return d[10] | (uint64_t(d[11]) << 32);
        }
        constexpr uint64_t structureLocation() const {
            auto d = descriptor();
            if (kind != shader || !described || d[1] != 11) {
                return 0;
            }
            return d[4] | (uint64_t(d[5]) << 32);
        }
        constexpr Buffer bufferView(uint64_t base, uint64_t width, uint32_t bytes) const {
            if (kind == constant) {
                return Buffer::constant(words[0] | (uint64_t(words[1]) << 32), words[2]);
            }
            if (auto location = structureLocation()) {
                return Buffer::whole(location, UINT32_MAX);
            }
            if (!described) {
                return Buffer::whole(base, width);
            }
            auto d = descriptor();
            auto fields = d + (isUav() ? 2 : 4);
            auto first = fields[0] | (uint64_t(fields[1]) << 32);
            auto count = fields[2];
            bool raw = !fields[3] && (d[8] & 1);
            auto stride = fields[3] ? fields[3] : (raw ? 4u : bytes);
            if (!stride || first > (UINT64_MAX - base) / stride) {
                return {};
            }
            auto size = uint32_t(std::min<uint64_t>(uint64_t(count) * stride, UINT32_MAX));
            auto element = count ? size / count : fields[3];
            return {base + first * stride, size, raw ? 0u : element, raw ? size : count,
                    raw ? Buffer::raw : Buffer::structured};
        }
        constexpr bool isBuffer() const {
            if (placed()) {
                return words[0] == 1;
            }
            return (kind == shader || kind == unordered) && (!described || descriptor()[1] == 1);
        }
        // Only views whose shader-visible shape is fully described by a V#
        // can bypass the host mirror. Typed formats and counters need it.
        constexpr Words guestWords(uint64_t base, uint64_t width, bool owned) const {
            if (owned || counter || !base) {
                return {};
            }
            if (kind == constant) {
                if (words[2] % 16 != 0) {
                    return {};
                }
            } else if (!isBuffer() || (described && descriptor()[1] == 11)) {
                return {};
            }
            auto record = bufferView(base, width, 0).words();
            if (described && kind != constant &&
                descriptor()[isUav() ? 5 : 7] != (record[1] >> 16)) {
                return {};
            }
            return (record[0] || (record[1] & 0xffff)) && record[2] ? record : Words{};
        }
        struct ImageRange {
            uint32_t first = 0, mips = UINT32_MAX, slice = 0, count = UINT32_MAX;
            constexpr bool operator==(const ImageRange&) const = default;
        };
        constexpr std::optional<ImageRange> imageRange() const {
            if (!described) {
                return isUav() ? std::nullopt : std::optional{ImageRange{}};
            }
            auto d = descriptor();
            auto range =
                isUav() ? ImageRange{d[2], 1, d[3], d[4]} : ImageRange{d[4], d[5], d[6], d[7]};
            switch (d[1]) {
            case 2:
            case 4:
                return ImageRange{range.first, range.mips, 0, 1};
            case 3:
            case 5:
                break;
            case 6:
                return ImageRange{0, 1, 0, 1};
            case 7:
                range = isUav() ? ImageRange{0, 1, d[2], d[3]} : ImageRange{0, 1, d[4], d[5]};
                break;
            case 8:
                return ImageRange{range.first, range.mips};
            case 9:
                range.slice = 0;
                range.count = 6;
                break;
            case 10:
                range.count = range.count > UINT32_MAX / 6 ? UINT32_MAX : range.count * 6;
                break;
            default:
                return placed() ? std::nullopt : std::optional{ImageRange{}};
            }
            if (!range.mips || !range.count || (d[1] >= 9 && isUav())) {
                return {};
            }
            return range;
        }
        // ResourceMinLODClamp is relative to resource mip zero, not the
        // beginning of the view or the trimmed physical texture.
        float minLod(uint32_t dropped = 0) const {
            if (!described || isUav()) {
                return 0;
            }
            constexpr uint32_t fields[] = {0, 0, 6, 8, 7, 9, 0, 0, 6, 6, 8};
            auto d = descriptor();
            if (d[1] >= std::size(fields) || !fields[d[1]]) {
                return 0;
            }
            auto clamp = std::bit_cast<float>(d[fields[d[1]]]);
            return std::isfinite(clamp) ? std::max(0.f, clamp - float(std::max(d[4], dropped)))
                                        : 0.f;
        }
        uint32_t imageWord(uint32_t dropped, bool volumeRange) const {
            if (!described) {
                return 0;
            }
            auto d = descriptor();
            if (isUav() && d[1] == 8 && volumeRange) {
                // Zero encodes the whole volume. Preserve an empty range.
                auto first = std::min(d[3], 0xffffu), count = std::min(d[4], 0xffffu);
                return count ? first | (count << 16) : 0xffffu;
            }
            return uint32_t(
                std::min(std::round(double(minLod(dropped)) * 256), double(UINT32_MAX)));
        }
        static constexpr uint32_t componentKind(uint32_t format) {
            constexpr uint32_t integer = 1u << 31, sign = 1u << 30;
            constexpr uint32_t unsignedFormats[] = {3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62};
            constexpr uint32_t signedFormats[] = {4, 8, 14, 18, 32, 38, 43, 52, 59, 64};
            if (std::ranges::contains(signedFormats, format)) {
                return integer | sign;
            }
            return std::ranges::contains(unsignedFormats, format) ? integer : 0;
        }
        constexpr uint32_t strideWord(bool buffer, uint32_t elementBytes) const {
            if (kind == constant) {
                return 4;
            }
            if (!described) {
                return buffer ? 4 : 0;
            }
            auto d = descriptor();
            if (placed() ? words[0] != 1 : d[1] != 1) {
                return componentKind(d[0]);
            }
            if (!buffer) {
                return 0;
            }
            if (auto stride = d[isUav() ? 5 : 7]) {
                return stride & 0x3fffffffu;
            }
            return d[8] & 1 ? 4 : std::max(elementBytes, 1u) | componentKind(d[0]);
        }
    };
    static constexpr uint32_t slotCheck(uint32_t index, uint32_t generation, const Words& v) {
        uint32_t hash = 0x811c9dc5;
        for (auto word : {index, generation, v[0], v[1], v[2], v[3]}) {
            for (unsigned shift = 0; shift < 32; shift += 8) {
                hash = (hash ^ ((word >> shift) & 255)) * 0x01000193;
            }
        }
        return hash | 1;
    }
    void record(uint64_t at, View view, std::optional<Words> guest = {}) {
        if (!at) {
            return;
        }
        std::scoped_lock guard(lock_);
        auto [it, created] = indices_.try_emplace(view, 0u);
        if (created) {
            it->second = allocate(&it->first);
        }
        auto index = it->second, generation = slots_[index].generation;
        std::array<uint32_t, 8> slot{tag, index, generation};
        size_t count = 3;
        if (guest) {
            count = view.kind == sampler || view.kind == consoleSampler ? 4 : 8;
            if (count == 8 && (*guest)[2]) {
                slot[3] = slotCheck(index, generation, *guest);
                std::copy(guest->begin(), guest->end(), slot.begin() + 4);
            }
        }
        std::memcpy(reinterpret_cast<void*>(at), slot.data(), count * sizeof(uint32_t));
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
    // A placed view has two effects. Creating it establishes physical coverage even
    // if its staging slot is reused. Copying it only exposes the last live heap slot.
    class Handoff {
      public:
        struct Update {
            uint64_t handle;
            View view;
            bool created;
        };
        void watch(uint64_t start, uint32_t count) {
            std::scoped_lock lock(mutex_);
            heaps_[start] = uint64_t(count) * 32;
        }
        void forget(uint64_t start) {
            std::scoped_lock lock(mutex_);
            heaps_.erase(start);
        }
        void write(uint64_t handle, const View* view, bool created) {
            if (!handle) {
                return;
            }
            std::scoped_lock lock(mutex_);
            writeLocked(handle, view, created);
        }
        // CopyDescriptors has already copied contiguous 32-byte records. Resolve their
        // generations together so a replacement (including a null) cannot be lost.
        void batch(DescriptorViews& views, uint64_t start, uint32_t count) {
            if (!start || !count || (count - 1) > (UINT64_MAX - start) / 32) {
                return;
            }
            std::scoped_lock lock(mutex_, views.lock_);
            for (uint32_t n = 0; n < count; ++n) {
                auto at = start + uint64_t(n) * 32;
                auto view = views.lookupLocked(at);
                writeLocked(at, view ? &*view : nullptr, false);
            }
        }
        template <class Apply> void drain(Apply apply) {
            // Serialize swapping and applying batches; producers never wait on Metal work.
            std::scoped_lock drainGuard(drainOrder_);
            {
                std::scoped_lock lock(mutex_);
                if (changes_.empty()) {
                    return;
                }
                copied_.clear();
                scratch_.swap(changes_);
            }
            for (const auto& item : scratch_) {
                if (item.handle) {
                    apply(item);
                }
            }
            scratch_.clear();
        }

      private:
        void writeLocked(uint64_t handle, const View* view, bool created) {
            auto end = heaps_.upper_bound(handle);
            bool heap =
                end != heaps_.begin() && handle - std::prev(end)->first < std::prev(end)->second;
            if (heap && !copied_.empty()) {
                auto pos = copied_.find(handle);
                if (pos != copied_.end()) {
                    changes_[pos->second].handle = 0;
                    copied_.erase(pos);
                }
            }
            if (!view || !view->placed() || view->words[0] < 2 || view->words[0] > 4) {
                return;
            }
            if (heap && !created) {
                copied_.emplace(handle, changes_.size());
            }
            changes_.push_back({handle, *view, created});
        }
        std::mutex mutex_, drainOrder_;
        std::vector<Update> changes_, scratch_;
        std::map<uint64_t, uint64_t> heaps_;
        std::unordered_map<uint64_t, size_t> copied_;
    };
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
        copy(destination, source, stride, [](uint64_t, uint32_t) {});
    }
    template <class Capture>
    static void copy(Ranges destination, Ranges source, size_t stride, Capture capture) {
        if (!stride || !destination.starts || !source.starts) {
            return;
        }
        while (auto count = std::min(destination.available(), source.available())) {
            auto dst = destination.take(count, stride), src = source.take(count, stride);
            if (dst && src) {
                std::memmove(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
                             stride * count);
                capture(dst, count);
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
