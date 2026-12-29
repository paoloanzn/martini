#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace martini::xbox {
struct GraphicsObject;
class Host;
// The reservation owns the validity token. The independently held Mach view
// keeps earlier descriptor bindings alive across changes to the guest VA.
struct UploadPin {
    std::weak_ptr<const uint8_t> current;
    std::shared_ptr<uint8_t> backing;
    bool independentView = false;
    static std::optional<UploadPin> acquire(Host& host, uint64_t address, size_t bytes);
    // CPU verification only. Never use as a replacement for a GPU registration.
    static UploadPin texture(Host& host, uint64_t address, size_t bytes);
};
// A short-lived CPU read lease for a streamed texture. The reservation
// proves which gaps are zero. Every other byte must have a physical owner.
struct ResidentTexture {
    struct Piece {
        size_t offset, size;
        std::shared_ptr<uint8_t> bytes;
    };
    std::weak_ptr<const uint8_t> current;
    std::vector<Piece> pieces;
    static std::unique_ptr<ResidentTexture> acquire(Host&, uint64_t address, size_t bytes);
};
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
        // A placed buffer has no image words. A deliberately different view
        // dimension can still carry image controls, so keep those candidates.
        constexpr bool needsImageMetadata() const {
            return kind != constant &&
                   (!placed() || !isBuffer() || (described && descriptor()[1] >= 2));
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
        auto key = viewKey(view);
        std::scoped_lock guard(lock_);
        auto index = intern(key);
        auto generation = slots_[index].generation;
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
        // Only erase can retire a successful tag/index/generation decode.
        // Publish invalidation before changing slots, under the resolver lock.
        ++decodeEpoch_;
        auto stale = std::move(it->second);
        byObject_.erase(it);
        for (auto index : stale) {
            auto& entry = slots_[index];
            invalidatePages(entry);
            for (auto other : {entry.view->resource, entry.view->counter}) {
                if (other && other != resource) {
                    byObject_[other].erase(index);
                }
            }
            indices_.erase(viewKey(*entry.view));
            // Invalidate the handle immediately, but do not invalidate a
            // snapshot's pointers while an encoder is still reading them.
            if (auto held = readers_.lock()) {
                held->push_back(std::move(entry.view));
            } else {
                entry.view.reset();
            }
            if (++entry.generation) {
                free_.push_back(index);
            }
        }
    }
    // A command keeps one read lease, not one refcount per descriptor. Values
    // in the index are immutable. Only erased values need to be retained.
    using Retired = std::vector<std::unique_ptr<const View>>;
    // One encoder, one registry. The live token and the erase epoch are
    // checked at each bind. Earlier results stay readable until this lease
    // ends, even when another lookup displaces the cache entry.
    struct DecodeCache {
        struct Hit {
            uint64_t epoch = 0;
            uint32_t index = 0, generation = 0;
            const View* view = nullptr;
        };
        std::shared_ptr<Retired> retired;
        std::vector<Hit> hits;
    };
    const View* decode(const std::array<uint32_t, 3>& record, DecodeCache& cache) {
        if (record[0] != tag) {
            return nullptr;
        }
        if (cache.hits.empty()) {
            cache.hits.resize(128);
        }
        auto& hit = cache.hits[record[1] % cache.hits.size()];
        if (hit.index == record[1] && hit.generation == record[2] && hit.epoch == objectEpoch()) {
            return hit.view;
        }
        std::scoped_lock guard(lock_);
        auto* view = lookupLocked(reinterpret_cast<uint64_t>(record.data()));
        if (view) {
            if (!cache.retired) {
                cache.retired = readLease();
            }
            hit = {decodeEpoch_.load(std::memory_order_relaxed), record[1], record[2], view};
        }
        return view;
    }
    std::optional<View> lookup(uint64_t at) {
        if (at) {
            std::scoped_lock guard(lock_);
            if (auto* view = lookupLocked(at)) {
                return *view;
            }
        }
        return {};
    }
    // A heap can be populated by guest memcpy. Resolve the generation of
    // each live slot under one lock, then drop it before looking up objects.
    using Snapshot = std::vector<std::pair<uint32_t, View>>;
    // The caller pins all source records until selection returns. Never take
    // a VM or device lock while holding the registry lock. A null result keeps
    // its position so that source-specific filters can run after unlocking.
    struct Selection {
        std::shared_ptr<Retired> retired;
        std::vector<const View*> views;
    };
    Selection select(std::span<const uint64_t> sources, bool unique) {
        Selection result;
        if (sources.empty()) {
            return result;
        }
        result.views.reserve(sources.size());
        std::scoped_lock guard(lock_);
        result.retired = readLease();
        if (unique && !++selection_) {
            for (auto& entry : slots_) {
                entry.selection = 0;
            }
            ++selection_;
        }
        for (auto source : sources) {
            auto* entry = entryLocked(source);
            if (!entry || (unique && entry->selection == selection_)) {
                result.views.push_back(nullptr);
                continue;
            }
            if (unique) {
                entry->selection = selection_;
            }
            result.views.push_back(entry->view.get());
        }
        return result;
    }
    static constexpr uint32_t blockSlots = 1024;
    struct Index {
        uint64_t revision = 0;
        struct Entry {
            uint32_t first, identity;
            const View* second;
        };
        std::vector<Entry> slots;
        std::vector<uint32_t> imageEntries;
        void append(uint32_t slot, uint32_t identity, const View& view, bool image) {
            if (image) {
                imageEntries.push_back(uint32_t(slots.size()));
            }
            slots.emplace_back(slot, identity, &view);
        }
    };
    // A mirror (including a saved audit) takes a single reference to the
    // published directory. Neither the directory nor its pages own a read lease.
    struct Pages {
        struct Version {
            std::vector<std::shared_ptr<const Index>> indices;
            size_t count = 0, entries = 0, images = 0;
            uint64_t revision = 0;
        };
        std::shared_ptr<const Version> version;
        std::span<const std::shared_ptr<const Index>> indices() const {
            if (!version) {
                return {};
            }
            return version->indices;
        }
        size_t size() const {
            return indices().size();
        }
        bool empty() const {
            return indices().empty();
        }
        auto begin() const {
            return indices().begin();
        }
        auto end() const {
            return indices().end();
        }
        const auto& operator[](size_t i) const {
            return indices()[i];
        }
    };
    // A snapshot keeps retired views readable, but does not keep the guest
    // objects they name alive. Check before reusing resolved object addresses.
    uint64_t objectEpoch() const {
        return decodeEpoch_.load(std::memory_order_acquire);
    }
    struct Mirror : Index {
        std::deque<View> copies;
        std::shared_ptr<Retired> retired;
        Pages pages;
        uint64_t objectEpoch = 0;
        size_t reusedSlots = 0;
        Mirror() = default;
        Mirror(Mirror&&) = default;
        Mirror& operator=(Mirror&&) = default;
        size_t size() const {
            return pages.empty() ? slots.size() : pages.version->entries;
        }
        size_t images() const {
            return pages.empty() ? imageEntries.size() : pages.version->images;
        }
        void eachIndex(const auto& visit) const {
            if (pages.empty()) {
                visit(static_cast<const Index&>(*this));
                return;
            }
            for (const auto& page : pages) {
                visit(*page);
            }
        }
        void eachImage(const auto& visit) const {
            eachIndex([&](const Index& index) {
                for (auto i : index.imageEntries) {
                    visit(index.slots[i]);
                }
            });
        }
        std::span<const Entry> range(uint32_t first, uint32_t count) const {
            // Caller limits each lookup to one page.
            if (!pages.empty() && first / blockSlots >= pages.size()) {
                return {};
            }
            const auto& group = pages.empty() ? slots : pages[first / blockSlots]->slots;
            auto begin = std::ranges::lower_bound(group, first, {}, &Entry::first);
            auto end = begin;
            while (end != group.end() && end->first - first < count) {
                ++end;
            }
            return {begin, end};
        }
        const Entry* find(uint32_t slot) const {
            auto result = range(slot, 1);
            return result.empty() ? nullptr : result.data();
        }
        void flatten() {
            if (pages.empty()) {
                return;
            }
            slots.reserve(size());
            imageEntries.reserve(images());
            for (const auto& page : pages) {
                auto base = uint32_t(slots.size());
                slots.append_range(page->slots);
                for (auto index : page->imageEntries) {
                    imageEntries.push_back(base + index);
                }
            }
            pages = {};
            revision = 0;
        }
    };
    // A write is a change to the token itself. Publishing or retiring an object
    // can change the resolved view without writing any guest bytes. Conversely,
    // two different pending generations can both resolve to an empty slot.
    struct Journal {
        static constexpr size_t slotsPerChunk = 4096 / 32;
        std::vector<uint8_t> chunks, observed;
        size_t changed = 0, late = 0, unmarked = 0;
        uint64_t previous = 0;
        bool compared = false;
        explicit Journal(size_t count)
            : chunks((count + slotsPerChunk - 1) / slotsPerChunk), observed(chunks.size()) {}
        // Sample before any checked copies of the backing. A notification after
        // this cut stays armed for the following scan, even if it is seen here.
        void beginScan() {
            compared = false;
            changed = late = unmarked = 0;
            for (size_t i = 0; i < chunks.size(); ++i) {
                observed[i] = __atomic_load_n(&chunks[i], __ATOMIC_ACQUIRE) &&
                              __atomic_exchange_n(&chunks[i], 0, __ATOMIC_ACQ_REL);
            }
        }
        static Journal* matching(Journal* journal, uint64_t serial, bool resized, size_t count) {
            if (!journal) {
                return nullptr;
            }
            // Another heap may have replaced this directory between cuts.
            auto last = std::exchange(journal->previous, serial);
            journal->compared =
                !resized && last && last == serial - 1 &&
                journal->chunks.size() == (count + slotsPerChunk - 1) / slotsPerChunk;
            return journal->compared ? journal : nullptr;
        }
        void edit(size_t slot) {
            auto index = slot / slotsPerChunk;
            ++changed;
            if (observed[index]) {
                return;
            }
            if (__atomic_load_n(&chunks[index], __ATOMIC_ACQUIRE)) {
                ++late;
            } else {
                ++unmarked;
            }
        }
    };
    struct Run {
        uint64_t address;
        uint32_t count;
    };
    template <class Result = Snapshot>
    Result snapshot(uint64_t at, uint32_t count, size_t stride = 32, Journal* journal = nullptr) {
        const Run run{at, count};
        return snapshot<Result>({&run, 1}, stride, journal);
    }
    template <class Result = Snapshot>
    Result snapshot(std::span<const Run> runs, size_t stride, Journal* journal = nullptr) {
        std::scoped_lock guard(lock_);
        Result result;
        if constexpr (std::is_same_v<Result, Mirror>) {
            if (setupMirror(result, runs, stride, journal)) {
                return result;
            }
        }
        uint32_t slot = 0;
        for (auto run : runs) {
            for (uint32_t n = 0; n < run.count; ++n) {
                if (auto* entry = entryLocked(run.address + stride * n)) {
                    if constexpr (std::is_same_v<Result, Mirror>) {
                        result.append(slot + n, entry->identity, *entry->view, entry->image);
                    } else {
                        result.emplace_back(slot + n, *entry->view);
                    }
                }
            }
            slot += run.count;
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
                writeLocked(at, views.lookupLocked(at), false);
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
        std::unique_ptr<const View> view;
        uint32_t generation = 1, identity = 0;
        uint16_t firstPage = UINT16_MAX, endPage = 0;
        uint16_t selection = 0;
        bool image = false;
    };
    uint16_t selection_ = 0;
    std::shared_ptr<Retired> readLease() {
        auto held = readers_.lock();
        if (!held) {
            held = std::make_shared<Retired>();
            readers_ = held;
        }
        return held;
    }
    bool setupMirror(Mirror& result, std::span<const Run> runs, size_t stride, Journal* journal) {
        size_t count = 0;
        result.objectEpoch = objectEpoch();
        bool aligned = stride == 32;
        for (auto run : runs) {
            aligned &= count % blockSlots == 0;
            count += run.count;
        }
        result.retired = readLease();
        if (aligned && count >= 65536 && count <= (2u << 20)) {
            scanBlocks(result, runs, count, journal);
            return true;
        }
        if (journal) {
            // No block baseline was captured for the notifications we consumed.
            journal->previous = 0;
        }
        result.slots.reserve(count - count / 4);
        result.imageEntries.reserve(count / 4);
        return false;
    }
    // The directory resolves only tagged handles. Ordinary guest stores can
    // replace them with arbitrary free-list or inline data. All such records
    // mean empty here; retain the complete index and generation of every tag,
    // including tags not yet published by the registry.
    struct Handle {
        uint32_t index, generation;
        static Handle read(uint64_t at) {
            std::array<uint32_t, 3> words;
            std::memcpy(words.data(), reinterpret_cast<const void*>(at), sizeof(words));
            return words[0] == tag ? Handle{words[1], words[2]} : Handle{};
        }
        bool operator==(const Handle&) const = default;
    };
    struct DecodedBlock {
        std::array<Handle, blockSlots> handles;
        std::array<uint64_t, blockSlots / 64> live{}, pending{};
        uint16_t invalidUntil = 0;
        uint32_t count = 0;
    };
    uint64_t nextRevision_ = 1;
    // Only interning a new generation can turn a pending token into a live one.
    uint64_t publication_ = 1, lastScan_ = 0;
    std::vector<std::unique_ptr<DecodedBlock>> blocks_;
    std::shared_ptr<Pages::Version> directory_;
    void invalidatePages(Entry& entry) {
        // Coalesce all retired intervals during the next forward scan. A handle
        // copied across the heap need not invalidate every intervening index.
        if (entry.firstPage < blocks_.size()) {
            auto& until = blocks_[entry.firstPage]->invalidUntil;
            until = std::max(until, entry.endPage);
        }
        entry.firstPage = UINT16_MAX;
        entry.endPage = 0;
    }
    bool resolveHandle(const Handle& head, uint16_t page, uint64_t bit, uint64_t& live,
                       uint64_t& pending, bool edited) {
        bool wasLive = live & bit;
        live &= ~bit;
        pending &= ~bit;
        if (!head.generation) {
            return wasLive;
        }
        if (head.index >= slots_.size()) {
            pending |= bit;
            return wasLive;
        }
        auto& entry = slots_[head.index];
        if (entry.view && entry.generation == head.generation) {
            live |= bit;
            entry.firstPage = std::min(entry.firstPage, page);
            entry.endPage = std::max(entry.endPage, uint16_t(page + 1));
            // Live tokens uniquely name immutable views. A retired generation
            // never returns, even when the slot or allocator address is reused.
            return !wasLive || edited;
        }
        if (entry.generation && head.generation >= entry.generation) {
            pending |= bit;
        }
        return wasLive;
    }
    // Capture a small group at a time so even a changed page needs only one
    // guest read. Only changed tokens and registry transitions need resolving.
    template <unsigned N>
    bool checkHandles(DecodedBlock& block, uint16_t page, uint32_t offset, uint64_t at,
                      bool invalidated, Journal* journal) {
        std::array<Handle, N> incoming;
        auto* old = block.handles.data() + offset;
        bool extending = offset + N > block.count;
        uint32_t different = extending;
        for (unsigned i = 0; i < N; ++i) {
            incoming[i] = Handle::read(at + 32 * i);
            if (!extending) {
                different |= old[i] != incoming[i];
            }
        }
        auto& live = block.live[offset / 64];
        auto& pending = block.pending[offset / 64];
        auto recheck = (invalidated ? live : 0) | (publication_ != lastScan_ ? pending : 0);
        auto bit = uint64_t{1} << (offset % 64);
        auto group = uint64_t((1u << N) - 1) << (offset % 64);
        if (!different && !(recheck & group)) {
            return false;
        }
        bool changed = false;
        for (unsigned i = 0; i < N; ++i, bit <<= 1) {
            const auto& head = incoming[i];
            bool edited = offset + i >= block.count || old[i] != head;
            if (!edited && !(recheck & bit)) {
                continue;
            }
            if (journal && edited && offset + i < block.count) {
                journal->edit(size_t(page) * blockSlots + offset + i);
            }
            old[i] = head;
            changed |= resolveHandle(head, page, bit, live, pending, edited);
        }
        return changed;
    }
    bool refresh(DecodedBlock& block, uint16_t page, Run run, bool invalidated, Journal* journal) {
        bool changed = !block.count;
        if (run.count < block.count) {
            // Shortening the last page only changes its index if live slots fall off.
            uint64_t removed = UINT64_MAX << (run.count % 64);
            for (size_t i = run.count / 64; i < block.live.size(); ++i) {
                changed |= (block.live[i] & removed) != 0;
                block.live[i] &= ~removed;
                block.pending[i] &= ~removed;
                removed = UINT64_MAX;
            }
        }
        uint32_t i = 0;
        for (; i + 8 <= run.count; i += 8) {
            changed |= checkHandles<8>(block, page, i, run.address + 32 * i, invalidated, journal);
        }
        for (; i < run.count; ++i) {
            changed |= checkHandles<1>(block, page, i, run.address + 32 * i, invalidated, journal);
        }
        block.count = run.count;
        return changed;
    }
    uint64_t takeRevision() {
        return nextRevision_ ? nextRevision_++ : 0;
    }
    void replacePage(const DecodedBlock& block, uint32_t page) {
        auto& prior = directory_->indices[page];
        if (prior) {
            directory_->entries -= prior->slots.size();
            directory_->images -= prior->imageEntries.size();
        }
        // All pages originate here. Recycle their storage only after the last
        // published directory and any independently retained page let go.
        auto index = prior.use_count() == 1 ? std::const_pointer_cast<Index>(std::move(prior))
                                            : std::make_shared<Index>();
        index->revision = takeRevision();
        index->slots.clear();
        index->imageEntries.clear();
        for (uint32_t word = 0; word < block.live.size(); ++word) {
            for (auto bits = block.live[word]; bits; bits &= bits - 1) {
                auto i = 64 * word + std::countr_zero(bits);
                const auto& entry = slots_[block.handles[i].index];
                index->append(page * blockSlots + i, entry.identity, *entry.view, entry.image);
            }
        }
        directory_->entries += index->slots.size();
        directory_->images += index->imageEntries.size();
        prior = std::move(index);
    }
    void editDirectory() {
        if (directory_.use_count() > 1) {
            directory_ = std::make_shared<Pages::Version>(*directory_);
        }
    }
    bool resizeDirectory(size_t count) {
        static_assert((2u << 20) / blockSlots < UINT16_MAX);
        blocks_.resize((count + blockSlots - 1) / blockSlots);
        if (!directory_) {
            directory_ = std::make_shared<Pages::Version>();
        }
        if (directory_->count == count) {
            return false;
        }
        editDirectory();
        auto& pages = directory_->indices;
        for (size_t i = blocks_.size(); i < pages.size(); ++i) {
            directory_->entries -= pages[i]->slots.size();
            directory_->images -= pages[i]->imageEntries.size();
        }
        pages.resize(blocks_.size());
        directory_->count = count;
        return true;
    }
    uint64_t scanSerial_ = 0;
    void scanBlocks(Mirror& result, std::span<const Run> runs, size_t count, Journal* journal) {
        bool changed = resizeDirectory(count);
        journal = Journal::matching(journal, ++scanSerial_, changed, count);
        uint16_t page = 0, invalidUntil = 0;
        for (auto run : runs) {
            while (run.count) {
                auto size = std::min(run.count, blockSlots);
                auto& block = blocks_[page];
                if (!block) {
                    block = std::make_unique_for_overwrite<DecodedBlock>();
                }
                invalidUntil = std::max(invalidUntil, block->invalidUntil);
                block->invalidUntil = 0;
                if (refresh(*block, page, {run.address, size}, page < invalidUntil, journal)) {
                    if (!changed) {
                        editDirectory();
                        changed = true;
                    }
                    replacePage(*block, page);
                } else {
                    result.reusedSlots += size;
                }
                ++page;
                run.count -= size;
                run.address += size * 32;
            }
        }
        lastScan_ = publication_;
        if (changed) {
            directory_->revision = takeRevision();
        }
        result.revision = directory_->revision;
        result.pages.version = directory_;
    }
    // Hash the incoming value before taking the snapshot lock. Only an immutable,
    // slot-owned pointer is ever inserted; hash collisions still compare every field.
    struct ViewKey {
        const View* view;
        size_t digest;
        bool operator==(const ViewKey& other) const {
            return *view == *other.view;
        }
    };
    struct ViewHash {
        size_t operator()(const ViewKey& key) const noexcept {
            return key.digest;
        }
    };
    static ViewKey viewKey(const View& view) {
        // Do not hash padding between described and resource.
        uint64_t header[] = {uint64_t(view.kind) * 2 + view.described, view.resource, view.counter};
        char bytes[sizeof(header) + sizeof(view.words)];
        std::memcpy(bytes, header, sizeof(header));
        std::memcpy(bytes + sizeof(header), &view.words, sizeof(view.words));
        return {&view, std::hash<std::string_view>{}({bytes, sizeof(bytes)})};
    }
    std::mutex lock_;
    // Distinguish re-interned handles even when the allocator reuses a View's
    // address. After exhaustion new handles are simply ineligible for reuse.
    uint32_t nextIdentity_ = 1;
    std::atomic<uint64_t> decodeEpoch_{1};
    std::weak_ptr<Retired> readers_;
    std::unordered_map<ViewKey, uint32_t, ViewHash> indices_;
    std::vector<Entry> slots_;
    std::vector<uint32_t> free_;
    std::map<uint64_t, std::set<uint32_t>> byObject_;
    const View* lookupLocked(uint64_t at) {
        auto* entry = entryLocked(at);
        return entry ? entry->view.get() : nullptr;
    }
    Entry* entryLocked(uint64_t at) {
        uint32_t data[3];
        std::memcpy(data, reinterpret_cast<const void*>(at), sizeof(data));
        if (data[0] != tag || data[1] >= slots_.size()) {
            return {};
        }
        auto& slot = slots_[data[1]];
        if (!slot.view || slot.generation != data[2]) {
            return {};
        }
        return &slot;
    }
    uint32_t intern(ViewKey key) {
        if (auto it = indices_.find(key); it != indices_.end()) {
            return it->second;
        }
        const auto& view = *key.view;
        uint32_t index = slots_.size();
        if (free_.empty()) {
            slots_.emplace_back();
        } else {
            index = free_.back();
            free_.pop_back();
        }
        slots_[index].view = std::make_unique<const View>(view);
        ++publication_;
        slots_[index].identity = nextIdentity_ ? nextIdentity_++ : 0u;
        slots_[index].image = view.needsImageMetadata();
        key.view = slots_[index].view.get();
        indices_.emplace(key, index);
        for (auto object : {view.resource, view.counter}) {
            if (object) {
                byObject_[object].insert(index);
            }
        }
        return index;
    }
};
} // namespace martini::xbox
