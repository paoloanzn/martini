#include "metal_graphics/descriptor_views.hpp"
#include "metal_graphics/texture_computer.hpp"
#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <set>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <thread>
#include <zlib.h>

namespace martini::xbox {
namespace {
constexpr uint32_t commit = 0x1000, reserve = 0x2000, decommit = 0x4000, release = 0x8000,
                   available = 0x10000;
constexpr uint64_t granule = 65536, large = 2 << 20;
uint64_t fail(uint32_t code) {
    ThreadEnvironment::setError(code);
    return 0;
}
int protection(unsigned code) {
    // Guest instructions execute from a separate AOT image, never from data pages.
    switch (code & 255) {
    case 1:
        return VM_PROT_NONE;
    case 2:
    case 16:
    case 32:
        return VM_PROT_READ;
    case 4:
    case 8:
    case 64:
    case 128:
        return VM_PROT_READ | VM_PROT_WRITE;
    default:
        return -1;
    }
}
struct PageDeleter {
    const uintptr_t origin;
    const size_t size;
    void operator()(uint8_t*) const noexcept {
        mach_vm_deallocate(mach_task_self(), origin, size);
    }
};
struct Basic {
    uint64_t base = 0, allocation = 0;
    uint32_t original = 0, partition = 0;
    uint64_t size = 0;
    uint32_t state = available, access = 1, type = 0, padding = 0;
};
struct Extended {
    Basic info;
    uint64_t flags = 0;
    uint32_t code = 0, tag = 0;
};
static_assert(sizeof(Basic) == 48 && sizeof(Extended) == 64);
struct Region {
    uint64_t end, flags;
    uint32_t initial;
    std::map<uint64_t, uint32_t> runs;
    // Never hand out a strong reference. Invalidate before changing even a
    // subrange: a cached registration may straddle either boundary.
    std::shared_ptr<const uint8_t> uploads{};
    // Pool aliases retain source permissions even though guest metadata
    // reports read/write. Reject direct reads if a remap was not all readable.
    bool trustedTextureReads = true;
    std::weak_ptr<const uint8_t> uploadLease() {
        if (!uploads) {
            uploads = std::make_shared<uint8_t>(0);
        }
        return uploads;
    }
    bool readable(uint64_t start, uint64_t last) const {
        auto it = std::prev(runs.upper_bound(start));
        for (; it != runs.end() && it->first < last; ++it) {
            if (protection(it->second) <= 0) {
                return false;
            }
        }
        return true;
    }
    void update(uint64_t start, uint64_t last, uint32_t access) {
        // A scatter can touch thousands of disjoint ranges. Only the two
        // boundaries of this replacement can join an existing run.
        auto first = runs.lower_bound(start);
        auto after = runs.upper_bound(last);
        auto next = std::prev(after)->second;
        bool split = first == runs.begin() || std::prev(first)->second != access;
        auto following = runs.erase(first, after);
        if (split) {
            runs.emplace_hint(following, start, access);
        }
        if (last < end && next != access) {
            runs.emplace_hint(following, last, next);
        }
    }
};
} // namespace
class VirtualMemory {
    friend class Host;
    std::mutex lock_;
    std::map<uint64_t, Region> regions_;
    static VirtualMemory& current() {
        return *ThreadEnvironment::currentHost().memoryManager_;
    }
    auto region(uint64_t start, uint64_t end) {
        auto it = regions_.upper_bound(start);
        if (it == regions_.begin()) {
            return regions_.end();
        }
        --it;
        return it->second.end >= end ? it : regions_.end();
    }
    uint64_t create(uint64_t at, uint64_t size, unsigned kind, uint64_t flags, unsigned access) {
        auto alignment = (kind & 0x20400000) == 0x20000000 ? large : granule;
        auto bits = (flags & 4) ? 0 : (flags >> 12) & 7;
        auto limit = 1ULL << (bits ? 47 - bits : 40);
        mach_vm_address_t ptr = at ? at : 1ULL << 32;
        if (at % granule || size > limit) {
            return fail(487);
        }
        int prot = kind & commit ? protection(access) : VM_PROT_NONE;
        // A fixed request is allowed to claim empty space only. Never replace
        // an existing mapping belonging to another allocation or host component.
        auto status = mach_vm_map(mach_task_self(), &ptr, size, alignment - 1,
                                  at ? VM_FLAGS_FIXED : VM_FLAGS_ANYWHERE, MACH_PORT_NULL, 0, false,
                                  prot, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
        if (status != KERN_SUCCESS) {
            return fail(8);
        }
        if (ptr > limit - size && !at) {
            mach_vm_deallocate(mach_task_self(), ptr, size);
            return fail(8);
        }
        regions_.emplace(ptr,
                         Region{ptr + size, flags, access, {{ptr, kind & commit ? access : 0}}});
        return ptr;
    }
    uint64_t change(uint64_t start, uint64_t size, unsigned access, bool report = true) {
        auto it = region(start, start + size);
        if (it == regions_.end()) {
            return report ? fail(487) : 0;
        }
        it->second.uploads.reset();
        auto task = mach_task_self();
        if (!access) {
            // Return pages without destroying the reservation. A recommit
            // must read as zero, even when macOS has not reclaimed old pages.
            mach_vm_address_t ptr = start;
            if (mach_vm_map(task, &ptr, size, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                            MACH_PORT_NULL, 0, false, VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE,
                            VM_INHERIT_NONE) != KERN_SUCCESS) {
                return report ? fail(8) : 0;
            }
            forgetViews(start, size);
        } else if (mach_vm_protect(task, start, size, false, protection(access)) != KERN_SUCCESS) {
            return report ? fail(487) : 0;
        }
        it->second.update(start, start + size, access);
        return start;
    }
    static uint64_t allocate(uint64_t at, uint64_t size, unsigned kind, uint64_t flags,
                             unsigned access) {
        if (!size || size > UINT64_MAX - granule || protection(access) < 0) {
            return fail(87);
        }
        auto n = (size + granule - 1) & ~(granule - 1);
        if (at > UINT64_MAX - n) {
            return fail(87);
        }
        auto& self = current();
        MappingChange guard(self);
        constexpr unsigned largePlaceholder = 0x20400000;
        bool placeholder = (kind & largePlaceholder) == largePlaceholder && !(kind & commit);
        if (placeholder && (kind & 0x4000)) {
            return self.region(at, at + n) != self.regions_.end() ? at : fail(487);
        }
        if (!at || (kind & reserve) || placeholder) {
            return self.create(at, n, kind, flags, access);
        }
        if (!(kind & commit) || at % vm_page_size) {
            return fail(87);
        }
        return self.change(at, n, access);
    }
    static uint64_t windowsAlloc(uint64_t at, uint64_t size, unsigned kind, unsigned access) {
        return allocate(at, size, kind, 0, access);
    }
    uint32_t dropPages(uint64_t at, uint64_t size) {
        auto it = region(at, at + size);
        if (it == regions_.end()) {
            return fail(487);
        }
        const uint64_t mask = vm_page_size - 1;
        auto start = at & ~mask;
        auto end = size ? ((at + size + mask) & ~mask) : it->second.end;
        if (end <= start) {
            return fail(487);
        }
        return change(start, end - start, 0) != 0;
    }
    static uint32_t free(uint64_t at, uint64_t size, unsigned mode) {
        auto& self = current();
        MappingChange guard(self);
        if (size > UINT64_MAX - at) {
            return fail(87);
        }
        if (!(mode & release)) {
            return (mode & decommit) ? self.dropPages(at, size) : fail(87);
        }
        if (mode & 3) {
            // PRESERVE_PLACEHOLDER and COALESCE_PLACEHOLDERS change the
            // guest's suballocation boundaries, not the host reservation.
            return self.region(at, at + size) != self.regions_.end() ? 1 : fail(87);
        }
        auto it = self.regions_.find(at);
        if (it == self.regions_.end()) {
            return fail(87);
        }
        it->second.uploads.reset();
        if (mach_vm_deallocate(mach_task_self(), at, it->second.end - at) != KERN_SUCCESS) {
            return fail(487);
        }
        self.forgetViews(at, it->second.end - at);
        self.regions_.erase(it);
        return 1;
    }
    Extended describe(uint64_t at) {
        Extended value{};
        auto& m = value.info;
        auto it = region(at, at + 1);
        m.base = at & ~uint64_t(vm_page_size - 1);
        if (it == regions_.end()) {
            auto next = regions_.upper_bound(at);
            auto limit = next == regions_.end() ? 0x800000000000ULL : next->first;
            m.size = limit - m.base;
            return value;
        }
        auto& r = it->second;
        auto after = r.runs.upper_bound(at);
        auto currentRun = std::prev(after);
        m.size = (after == r.runs.end() ? r.end : after->first) - m.base;
        m.allocation = it->first;
        m.original = r.initial;
        m.state = currentRun->second ? commit : reserve;
        m.access = currentRun->second;
        m.type = 0x20000;
        value.flags = r.flags;
        return value;
    }
    static int query(uint64_t, uint64_t at, Extended* out) {
        if (!out || at >= 0x800000000000ULL) {
            return fail(87);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        *out = self.describe(at);
        return 1;
    }
    static size_t windowsQuery(uint64_t process, uint64_t at, Basic* out, size_t length) {
        if (!out || length < sizeof(Basic)) {
            return fail(87);
        }
        Extended data;
        if (!query(process, at, &data)) {
            return 0;
        }
        *out = data.info;
        return sizeof(Basic);
    }

    struct Budget {
        uint64_t standard, optimal;
        uint64_t total() const {
            return standard + optimal;
        }
    };
    static Budget titleBudget() {
        auto console = ThreadEnvironment::currentHost().runtime().console();
        return console == GameRuntime::Console::seriesX ? Budget{3584ULL << 20, 10ULL << 30}
                                                        : Budget{7776ULL << 20, 0};
    }
    // A guest physical page number is a 4 KiB frame number, even though
    // mappings have 64 KiB granularity. Low bits are not an allocation index.
    static constexpr uint64_t frames = granule >> 12;
    uint64_t transferred_ = 0, firstUnused_ = 0x100000;
    std::set<uint64_t> recycled_;
    uint64_t takePageNumber() {
        if (!recycled_.empty()) {
            return recycled_.extract(recycled_.begin()).value();
        }
        auto id = firstUnused_;
        firstUnused_ += frames;
        return id;
    }
    // Every slice shares the allocation. A decompressor can retain a window
    // while the mapping lock is released, even if the guest returns its IDs.
    using Page = std::shared_ptr<uint8_t>;
    std::unordered_map<uint64_t, Page> pages_;
    // A guest may return a number while the same backing is still visible
    // through CPU or GPU aliases. Reuse it only after the final unmap.
    struct View {
        uint64_t number;
        Page backing;
    };
    std::map<uint64_t, View> views_;
    // Keep maximal physical runs alongside the page-number index. A sparse
    // remap splits at most two runs. Snapshotting the GPU address table no
    // longer walks every page of the title for each change of generation.
    std::map<uint64_t, Host::GpuMapping> gpuRuns_;
    void splitRun(uint64_t at) {
        auto after = gpuRuns_.upper_bound(at);
        if (after == gpuRuns_.begin()) {
            return;
        }
        auto& run = std::prev(after)->second;
        auto offset = at - run.address;
        if (!offset || offset >= run.size) {
            return;
        }
        Page tail(run.backing, run.backing.get() + offset);
        gpuRuns_.emplace_hint(after, at, Host::GpuMapping{at, run.size - offset, std::move(tail)});
        run.size = offset;
    }
    void removeRuns(uint64_t start, uint64_t end) {
        splitRun(start);
        splitRun(end);
        gpuRuns_.erase(gpuRuns_.lower_bound(start), gpuRuns_.lower_bound(end));
    }
    void showPage(uint64_t at, const Page& page) {
        auto next = gpuRuns_.lower_bound(at);
        auto prev = next == gpuRuns_.begin() ? gpuRuns_.end() : std::prev(next);
        if (prev != gpuRuns_.end() && prev->first + prev->second.size == at &&
            adjacent(prev->second.backing, page, prev->second.size)) {
            prev->second.size += granule;
        } else {
            prev = gpuRuns_.emplace_hint(next, at, Host::GpuMapping{at, granule, page});
        }
        if (next != gpuRuns_.end() && next->first == at + granule &&
            adjacent(page, next->second.backing, granule)) {
            prev->second.size += next->second.size;
            gpuRuns_.erase(next);
        }
    }
    const Host::GpuMapping* runAt(uint64_t at) const {
        auto after = gpuRuns_.upper_bound(at);
        if (after == gpuRuns_.begin()) {
            return nullptr;
        }
        auto& run = std::prev(after)->second;
        return at - run.address < run.size ? &run : nullptr;
    }
    bool texturePieces(ResidentTexture& source, const Region& region, uint64_t address,
                       uint64_t end) const {
        auto permission = std::prev(region.runs.upper_bound(address));
        // Guest permissions, not missing GPU pages, distinguish a hole from
        // committed private RAM. Leave mixed backing to the normal guarded read.
        for (auto at = address; at < end;) {
            auto access = permission->second;
            auto prot = access ? protection(access) : VM_PROT_NONE;
            if (prot < 0) {
                return false;
            }
            ++permission;
            auto stop = permission == region.runs.end() ? end : std::min(end, permission->first);
            if (!(prot & VM_PROT_READ)) {
                at = stop;
                continue;
            }
            while (at < stop) {
                auto* run = runAt(at);
                if (!run) {
                    return false;
                }
                auto offset = at - run->address;
                auto length = std::min(stop - at, run->size - offset);
                source.pieces.push_back(
                    {at - address, length, {run->backing, run->backing.get() + offset}});
                at += length;
            }
        }
        return true;
    }
    uint64_t mappingGeneration_ = 1;
    std::weak_ptr<const Host::GpuAddressMap> gpuMap_;
    std::atomic<uint64_t> publishedGeneration_{1};
    // The guest VA can change before show() updates the physical run index.
    // Readers observing zero take the mutex until both agree. Publish on all
    // exits, including a failure after a partially completed scatter.
    class MappingChange {
        VirtualMemory& memory_;
        std::scoped_lock<std::mutex> guard_;

      public:
        explicit MappingChange(VirtualMemory& memory) : memory_(memory), guard_(memory.lock_) {
            memory_.publishedGeneration_.exchange(0, std::memory_order_acq_rel);
        }
        ~MappingChange() {
            memory_.publishedGeneration_.store(memory_.mappingGeneration_,
                                               std::memory_order_release);
        }
    };
    std::unordered_map<uint64_t, std::vector<uint64_t>> shown_;
    void forgetViews(uint64_t at, uint64_t length) {
        auto first = views_.lower_bound(at & ~(granule - 1));
        if (first != views_.end() && first->first < at + length) {
            removeRuns(first->first, (at + length + granule - 1) & ~(granule - 1));
            ++mappingGeneration_;
        }
        while (first != views_.end() && first->first < at + length) {
            auto id = first->second.number;
            auto count = shown_.find(id);
            std::erase(count->second, first->first);
            if (count->second.empty()) {
                shown_.erase(count);
                if (!pages_.contains(id)) {
                    recycled_.insert(id);
                }
            }
            first = views_.erase(first);
        }
    }
    void show(uint64_t at, size_t count, auto source) {
        forgetViews(at, count * granule);
        noteTextureWrite(at, count * granule);
        ++mappingGeneration_;
        auto hint = views_.lower_bound(at);
        for (size_t i = 0; i < count; ++i) {
            auto view = source(i);
            if (auto id = view.number) {
                // An overlapping alias can replace the last view of a returned
                // number. No allocator can observe the intermediate state.
                if (!pages_.contains(id)) {
                    recycled_.erase(id);
                }
                showPage(at, view.backing);
                shown_[id].push_back(at);
                views_.emplace_hint(hint, at, std::move(view));
            }
            at += granule;
        }
    }
    // As in xmem_physical::shown_at, use the aliases at completion, not the
    // ones in place before asynchronous decompression started.
    void written(std::span<const uint64_t> ids) {
        std::vector<uint64_t> addresses;
        {
            std::scoped_lock lock(lock_);
            for (auto id : ids) {
                if (auto it = shown_.find(id); it != shown_.end()) {
                    addresses.insert(addresses.end(), it->second.begin(), it->second.end());
                }
            }
        }
        std::ranges::sort(addresses);
        for (size_t i = 0; i < addresses.size();) {
            auto start = addresses[i++];
            auto end = start + granule;
            while (i < addresses.size() && addresses[i] <= end) {
                end = addresses[i++] + granule;
            }
            noteTextureWrite(start, end - start);
        }
    }
    View viewAt(uint64_t at) const {
        auto it = views_.find(at);
        return it == views_.end() ? View{} : it->second;
    }
    static bool adjacent(const Page& first, const Page& page, size_t distance) {
        return !first.owner_before(page) && !page.owner_before(first) &&
               reinterpret_cast<uint64_t>(first.get()) + distance ==
                   reinterpret_cast<uint64_t>(page.get());
    }
    struct GraphicsMemory {
        uint32_t flags, tablePages, preservedBytes, padding;
        uint64_t lowest, highest;
    };
    static_assert(sizeof(GraphicsMemory) == 32);
    // Graphics addresses use the same address range as guest CPU pointers.
    static uint32_t configure(GraphicsMemory* info) {
        if (!info) {
            return 0x80070057;
        }
        info->lowest = granule;
        info->highest = 0x7ffffffeffff;
        return 0;
    }
    struct MemoryStatus {
        uint32_t length, load;
        uint64_t total, remaining, pageFile, pageAvailable, virtualBytes, virtualAvailable,
            extended;
    };
    static uint32_t memoryStatus(MemoryStatus* status) {
        if (!status || status->length != sizeof(MemoryStatus)) {
            return fail(87);
        }
        // Match the reference's guest-visible budget. Actual process footprint
        // comes from task_info, never this console compatibility structure.
        auto titleBytes = titleBudget().total();
        *status = {64,
                   25,
                   titleBytes,
                   3 * titleBytes / 4,
                   titleBytes,
                   3 * titleBytes / 4,
                   0x7ffffffe0000,
                   0x7fff00000000,
                   0};
        return 1;
    }
    struct WorkingSet {
        uint64_t titleLimit, titleUsed, toolsLimit, toolsUsed;
        uint32_t stackUsed, pageCount;
        uint64_t optimalLimit, optimalUsed, toolsOptimalLimit, toolsOptimalUsed;
        uint32_t kernelUsed, kernelLimit;
    };
    static_assert(sizeof(WorkingSet) == 80 && offsetof(WorkingSet, optimalLimit) == 0x28);
    static uint32_t workingSet(uint32_t, WorkingSet* out) {
        if (!out) {
            return 0;
        }
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info),
                      &count) != KERN_SUCCESS) {
            return fail(8);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        *out = {};
        auto budget = titleBudget();
        out->titleLimit = budget.total() - self.transferred_;
        out->titleUsed = info.phys_footprint;
        out->optimalLimit = budget.optimal;
        return 1;
    }
    static uint32_t transfer(unsigned direction, uint64_t bytes) {
        if (!bytes) {
            return 1;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        if (direction || bytes > titleBudget().standard - self.transferred_) {
            return 0;
        }
        self.transferred_ += (bytes + large - 1) & ~(large - 1);
        return 1;
    }
    // BareMetalVI's low-memory preset keeps the title's physical page IDs but
    // trims the free list and the ten budgets together on its first scatter.
    // Mach allocations are demand paged: retaining the unused virtual tail
    // lets the original pool keep working if the title's books don't match.
    struct StreamingPool {
        static constexpr uint32_t budget = 0x9c3e060, used = 0x98d26d8, categories = 0x98d26e0;
        static constexpr uint32_t links = 0x71bfcd0, freeList = 0x71bfcd8, ready = 0x71bfab0;
        static constexpr uint32_t mutex = 0x71bfad8, take = 0x4b40, give = 0x4d9dab0,
                                  end = 0x1fffff;
        static constexpr uint32_t peak = 0x75ddb98, refused = 0x98d26d0, held = 0x9c3e120;
        static constexpr uint32_t regulator = 0x7455e68, waits = 0x7446278, forced = 0xab731e0;
        static constexpr uint32_t squeezed = 0x98cc2a6, room = 0x98d2730;
        static constexpr uint32_t passes[]{0xca3370, 0x110c740};
        static constexpr uint32_t step = 1024; // 64 MiB per growth step
        using Clock = std::chrono::steady_clock;
        using Time = Clock::time_point;
        std::atomic<uint64_t> calls{}, pictures{}, draws{};
        std::atomic<uint32_t> pending = 0;
        uint32_t keep = 0, maximum = 0, pages = 0, all = 0, limit = 0, attempts = 0;
        uint64_t floor = 0;
        bool goOn = false, measureLevels = false;
        std::array<uint64_t, 10> original{};
        GuestFunction originalPass[2]{};
        Time since{}, fed{}, report{};
        std::mutex growth;
        struct Watch {
            Time since = Clock::now();
            uint64_t calls = 0, pictures = 0, draws = 0, average = 0;
            bool starved(Time now, uint64_t count, uint64_t frameCount, uint64_t total, bool full,
                         bool exhausted) {
                // A blocked frame produces no new samples. Retain the last
                // classification across polls so the two-second timer can fire.
                if (frameCount != pictures) {
                    average = (total - draws) / (frameCount - pictures);
                }
                bool waiting =
                    full && count == calls && (exhausted || (average >= 50 && average < 2000));
                calls = count;
                pictures = frameCount;
                draws = total;
                bool stalled = waiting && now - since >= std::chrono::seconds(2);
                if (stalled || !waiting) {
                    since = now;
                }
                return stalled;
            }
        };
        std::jthread watcher;

        static constexpr uint32_t number(std::string_view text) {
            constexpr auto space = " \r\n\t\f\v";
            text.remove_prefix(std::min(text.size(), text.find_first_not_of(space)));
            text = text.substr(0, text.find_last_not_of(space) + 1);
            if (text.starts_with('+')) {
                text.remove_prefix(1);
            }
            uint32_t mb = 0;
            const auto* last = text.data() + text.size();
            auto [p, ec] = std::from_chars(text.data(), last, mb);
            return ec == std::errc{} && p == last ? mb : 0;
        }
        static constexpr std::pair<uint32_t, uint32_t> range(std::string_view text) {
            auto split = text.find('-');
            auto first = number(text.substr(0, split));
            auto last = split == text.npos ? first : number(text.substr(split + 1));
            if (!first || first > last || last > 1u << 20) {
                return {};
            }
            return {first * 16, last * 16};
        }
        struct Site {
            uint32_t start, length, crc;
        };
        static bool matches(Bytes image, std::span<const Site> sites, const char* setting) {
            for (auto [start, length, crc] : sites) {
                if (start + length > image.size() ||
                    crc32(0, image.data() + start, length) != crc) {
                    std::fprintf(stderr, "%s disabled: unexpected streaming code at title+%#x\n",
                                 setting, start);
                    return false;
                }
            }
            return true;
        }
        void configure(Bytes image) {
            static constexpr Site books[]{
                {0x2479690, 0xc2, 0x0481a28e}, {0x1e6c110, 0x3b7, 0xc297f0b3},
                {0xf2c470, 0x8a8, 0xc8901f2b}, {0x14c640, 0x23a, 0x240578d4},
                {take, 0xc9, 0x9927135d},      {give, 0x33, 0x97fec5e2},
                {0x4fd51b0, 0xe, 0xd8d1c29a}};
            static constexpr Site stop[]{{0x2279a30, 0x37d, 0xefe149b7},
                                         {0x2279e50, 0x4cf, 0x1ae1fc63},
                                         {0x48ebc0, 7, 0x2832f7f8},
                                         {passes[0], 0x25, 0xcb5e51b1},
                                         {passes[1], 0x21, 0x0f9c34e8}};
            static constexpr Site squeeze[]{{0x3e446e0, 0x11e, 0x01a09f7b},
                                            {0x3e44840, 0x176, 0x66722a82},
                                            {0x5097550, 0xe, 0x649358e0}};
            const auto* requested = std::getenv("BAREMETAL_STREAM_POOL_MB");
            if (image.size() < held + 80) {
                if (requested) {
                    std::fprintf(stderr, "BAREMETAL_STREAM_POOL_MB disabled: short title image\n");
                }
                return;
            }
            uint64_t ram = 0;
            size_t len = sizeof(ram);
            bool small = !sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) && ram < (24ULL << 30);
            if (!requested && !small) {
                return;
            }
            auto [first, last] = range(requested ? requested : "2000");
            if (!first) {
                std::fprintf(stderr, "BAREMETAL_STREAM_POOL_MB disabled: expected MB or MB-MB\n");
                return;
            }
            if (!matches(image, books, "BAREMETAL_STREAM_POOL_MB")) {
                return;
            }
            keep = first;
            maximum = last;
            configurePasses(image, small, stop, squeeze);
        }
        void configurePasses(Bytes image, bool small, std::span<const Site> stop,
                             std::span<const Site> squeeze) {
            const auto* enabled = std::getenv("BAREMETAL_STREAM_POOL_GO_ON");
            const auto* value = std::getenv("BAREMETAL_STREAM_SQUEEZE_FLOOR_MB");
            bool requested = enabled ? std::string_view(enabled) == "1" : small;
            if ((!requested && !value && !small) || image.size() <= forced ||
                !matches(image, stop, "streaming regulator")) {
                return;
            }
            goOn = requested;
            measureLevels = matches(image, squeeze, "BAREMETAL_STREAM_SQUEEZE_FLOOR_MB");
            if (measureLevels) {
                floor = uint64_t(value ? number(value) : (small ? 256 : 0)) << 20;
            }
        }
        static void setNext(uint64_t* words, uint32_t page, uint32_t next) {
            auto& word = words[page / 3];
            auto shift = (page % 3) * 21;
            word = (word & ~(uint64_t(end) << shift)) | (uint64_t(next) << shift);
        }
        static bool shorten(uint64_t* words, uint32_t* list, uint32_t keepPages, uint32_t total) {
            if (!words || list[2] > total || total <= keepPages) {
                return false;
            }
            // A link occupies 21 bits, three per word. Validate first so failure
            // never leaves a half rewritten list or loses a page in use.
            std::vector<uint32_t> retained;
            retained.reserve(keepPages);
            uint32_t last = end, count = 0;
            for (auto at = list[0]; at != end; at = (words[at / 3] >> ((at % 3) * 21)) & end) {
                if (at >= total || count == list[2]) {
                    return false;
                }
                if (at < keepPages) {
                    retained.push_back(at);
                }
                last = at;
                ++count;
            }
            if (retained.empty() || last != list[1] || count != list[2] ||
                count - retained.size() != total - keepPages) {
                return false;
            }
            for (size_t i = 1; i < retained.size(); ++i) {
                setNext(words, retained[i - 1], retained[i]);
            }
            setNext(words, retained.back(), end);
            list[0] = retained.front();
            list[1] = retained.back();
            list[2] = retained.size();
            return true;
        }
        void budgets(uint64_t base, uint32_t count) {
            guest_store(base + budget, 64, count * granule);
            for (size_t i = 0; i < original.size(); ++i) {
                uint64_t own = original[i];
                auto scaled = (own * count / all) & ~(granule - 1);
                guest_store(base + categories + i * 8, 64,
                            std::max(scaled, std::min<uint64_t>(own, 16 << 20)));
            }
            pages = count;
        }
        bool lower(uint64_t base, uint32_t total) {
            if (guest_load(base + budget, 64) != total * granule ||
                guest_load(base + used, 64) > keep * granule) {
                return false;
            }
            auto* words = reinterpret_cast<uint64_t*>(guest_load(base + links, 64));
            if (!shorten(words, reinterpret_cast<uint32_t*>(base + freeList), keep, total)) {
                return false;
            }
            all = total;
            maximum = std::min(maximum, total);
            limit = std::min(total, maximum + 4 * step);
            for (size_t i = 0; i < original.size(); ++i) {
                original[i] = guest_load(base + categories + i * 8, 64);
            }
            budgets(base, keep);
            since = Clock::now();
            return true;
        }
        static bool lengthen(uint64_t* words, uint32_t* list, uint32_t from, uint32_t to) {
            if (!words || from >= to || list[2] > from ||
                (list[2] ? list[1] >= from : list[1] != end)) {
                return false;
            }
            if (list[1] == end) {
                list[0] = from;
            } else {
                setNext(words, list[1], from);
            }
            for (auto page = from; page < to; ++page) {
                setNext(words, page, page + 1 == to ? end : page + 1);
            }
            list[1] = to - 1;
            list[2] += to - from;
            return true;
        }
        void resize(Host& host, uint32_t total, uint32_t to) {
            // No host mapping lock can be held over the title's recursive lock.
            std::array args{host.address(mutex)};
            if (!host.invoke(take, args)) {
                return;
            }
            auto base = host.address(0);
            if (total) {
                lower(base, total);
            } else if (lengthen(reinterpret_cast<uint64_t*>(guest_load(base + links, 64)),
                                reinterpret_cast<uint32_t*>(base + freeList), pages, to)) {
                budgets(base, to);
                maximum = std::max(maximum, to);
            }
            host.invoke(give, args);
            if (host.diagnostic()) {
                std::fprintf(stderr, "stream pool: original_mib=%u active_mib=%u\n",
                             (all ? all : total) / 16, (pages ? pages : total) / 16);
            }
        }
        bool due(Time now) {
            ++attempts;
            auto elapsed = std::chrono::duration<double>(now - since).count();
            if (elapsed < 1) {
                return false;
            }
            bool circles = attempts >= 200 * elapsed;
            attempts = 0;
            since = now;
            return circles && pages < maximum;
        }
        void onScatter(Host& host) {
            if (!keep) {
                return;
            }
            calls.fetch_add(1, std::memory_order_relaxed);
            if (!guest_load(host.address(ready), 64)) {
                return;
            }
            std::unique_lock lock(growth, std::try_to_lock);
            if (!lock) {
                return;
            }
            if (auto total = pending.exchange(0)) {
                resize(host, total, keep);
            }
            if (pages && guest_load(host.address(refused), 8) && due(Clock::now())) {
                resize(host, 0, std::min(maximum, pages + step));
            }
        }
        void reportIdlePool(Host& host, const Watch& seen) {
            if (!host.diagnostic() || Clock::now() < report ||
                calls.load(std::memory_order_relaxed) != seen.calls) {
                return;
            }
            report = Clock::now() + std::chrono::seconds(5);
            auto base = host.address(0);
            std::fprintf(
                stderr,
                "stream idle: used_mib=%llu free_pages=%u budget_mib=%llu refused=%u "
                "wait=%u forced=%u scatters=%llu\n",
                guest_load(base + used, 64) >> 20, unsigned(guest_load(base + freeList + 8, 32)),
                guest_load(base + budget, 64) >> 20, unsigned(guest_load(base + refused, 8)),
                unsigned(guest_load(base + waits, 8)), unsigned(guest_load(base + forced, 8)),
                seen.calls);
        }
        bool inspect(Host& host, Watch& seen) {
            std::scoped_lock lock(growth);
            if (!pages) {
                return true;
            }
            reportIdlePool(host, seen);
            bool full = guest_load(host.address(refused), 8) &&
                        guest_load(host.address(used), 64) / granule + 2 * step > pages;
            // A single free page cannot satisfy a multi-page scatter. The
            // full/refused and no-progress checks still gate bounded growth.
            bool exhausted = pages < limit && guest_load(host.address(freeList + 8), 32) <= 1;
            if (seen.starved(Clock::now(), calls.load(std::memory_order_relaxed),
                             pictures.load(std::memory_order_relaxed),
                             draws.load(std::memory_order_relaxed), full, exhausted)) {
                if (pages >= limit) {
                    return false;
                }
                resize(host, 0, std::min(pages + step, pages < maximum ? maximum : limit));
            }
            return true;
        }
        void watch(Host& host) {
            const auto* enabled = std::getenv("BAREMETAL_STREAM_POOL_STARVED");
            if (!keep || watcher.joinable() || (enabled && std::string_view(enabled) == "0")) {
                return;
            }
            watcher = std::jthread([this, &host](std::stop_token stop) {
                Watch seen;
                std::condition_variable_any wake;
                std::mutex sleep;
                std::unique_lock lock(sleep);
                do {
                    wake.wait_for(lock, stop, std::chrono::milliseconds(500), [] { return false; });
                } while (!stop.stop_requested() && !host.exitCode() && inspect(host, seen));
            });
        }
        static uint64_t allowance(uint64_t total, uint64_t busy, uint64_t levels,
                                  uint64_t minimum) {
            return std::min(total, busy + minimum - std::min(busy + minimum, levels));
        }
        void relief(Host& host, Time now) {
            bool beyond = pages >= limit;
            auto wait = std::chrono::milliseconds(beyond ? 2000 : 500);
            if (pages >= all || (fed != Time{} && now - fed < wait)) {
                return;
            }
            fed = now;
            if (beyond) {
                limit = std::min(all, pages + step);
            }
            resize(host, 0, std::min(pages + step, pages < maximum ? maximum : limit));
        }
        static uint64_t stopping(uint64_t base) {
            if (!guest_load(base + refused, 8) ||
                (guest_load(base + waits, 8) < 2 && !guest_load(base + forced, 8))) {
                return 0;
            }
            auto object = guest_load(base + regulator, 64);
            return object && guest_load(object + 0xdf0, 32) >= 3 ? object : 0;
        }
        void reportPass(Host& host, uint64_t base, uint64_t busy, uint64_t levels) {
            if (!host.diagnostic() || Clock::now() < report) {
                return;
            }
            report = Clock::now() + std::chrono::seconds(5);
            std::fprintf(
                stderr,
                "stream pass: used_mib=%llu peak_mib=%llu levels_mib=%llu refused=%u "
                "squeezed=%u wait=%u forced=%u\n",
                busy >> 20, guest_load(base + peak, 64) >> 20, levels >> 20,
                unsigned(guest_load(base + refused, 8)), unsigned(guest_load(base + squeezed, 8)),
                unsigned(guest_load(base + waits, 8)), unsigned(guest_load(base + forced, 8)));
        }
        void beforePass(Host& host) {
            auto base = host.address(0);
            auto stop = goOn ? stopping(base) : 0;
            std::unique_lock lock(growth, std::try_to_lock);
            if (lock) {
                uint64_t levels = 0;
                for (unsigned i = 0; i < original.size(); ++i) {
                    levels += guest_load(base + held + i * 8, 64);
                }
                auto busy = guest_load(base + used, 64);
                reportPass(host, base, busy, levels);
                if (floor) {
                    guest_store(base + room, 64,
                                allowance(guest_load(base + budget, 64), busy, levels, floor));
                }
                if (stop) {
                    relief(host, Clock::now());
                }
            }
            if (stop) {
                guest_store(stop + 0xdf0, 32, 0);
            }
        }
        template <size_t I> static int pass(GuestDispatch* d, GuestCpu* cpu) {
            auto& host = *static_cast<Host*>(d->host);
            auto& pool = host.memoryManager_->pool_;
            pool.beforePass(host);
            return pool.originalPass[I](d, cpu);
        }
        void install(AlignedTargets& targets) {
            if ((!goOn && !measureLevels) || originalPass[0]) {
                return;
            }
            if (!targets.find(passes[0]) || !targets.find(passes[1])) {
                std::fprintf(stderr, "streaming regulator disabled: missing translated pass\n");
                return;
            }
            originalPass[0] = targets.replace(passes[0], pass<0>);
            originalPass[1] = targets.replace(passes[1], pass<1>);
        }
    } pool_;
    static uint32_t allocatePages(uint64_t, uint64_t* count, uint64_t* ids) {
        if (!count || !ids || !*count) {
            return fail(87);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        const auto n = *count;
        if (n > (titleBudget().total() - self.transferred_) / granule ||
            n > self.recycled_.size() + ((1ULL << 25) - self.firstUnused_) / frames) {
            *count = 0;
            return fail(8);
        }
        mach_vm_address_t ptr = 0;
        if (mach_vm_allocate(mach_task_self(), &ptr, n * granule, VM_FLAGS_ANYWHERE) !=
            KERN_SUCCESS) {
            *count = 0;
            return fail(8);
        }
        auto& pool = self.pool_;
        if (pool.keep && n > pool.keep &&
            guest_load(ThreadEnvironment::currentHost().address(StreamingPool::budget), 64) ==
                n * granule) {
            pool.pending.store(n, std::memory_order_release);
        }
        Page allocation(reinterpret_cast<uint8_t*>(ptr), PageDeleter{ptr, n * granule});
        for (uint64_t i = 0; i < n; ++i) {
            auto id = self.takePageNumber();
            ids[i] = id;
            self.pages_.emplace(id, Page(allocation, allocation.get() + granule * i));
        }
        return 1;
    }
    static uint32_t freePages(uint64_t n, const uint64_t* ids) {
        if (!ids) {
            return fail(87);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        for (uint64_t i = 0; i < n; ++i) {
            auto pos = self.pages_.find(ids[i]);
            if (pos == self.pages_.end()) {
                continue;
            }
            if (!self.shown_.contains(pos->first)) {
                self.recycled_.insert(pos->first);
            }
            // Returning an ID only revokes future page lookups. Existing
            // mappings retain the backing and are invalidated on remap/unmap.
            self.pages_.erase(pos);
        }
        return 1;
    }
    struct Mapping {
        uint64_t at, src, length;
    };
    bool replace(const Mapping& run) {
        if (!run.src) {
            return change(run.at, run.length, 0, false) != 0;
        }
        auto task = mach_task_self();
        auto& target = region(run.at, run.at + run.length)->second;
        target.uploads.reset();
        mach_vm_address_t where = run.at;
        vm_prot_t currentProt = 0, maxProt = 0;
        if (mach_vm_remap(task, &where, run.length, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, task,
                          run.src, false, &currentProt, &maxProt,
                          VM_INHERIT_NONE) != KERN_SUCCESS) {
            return false;
        }
        if (!(currentProt & VM_PROT_READ)) {
            target.trustedTextureReads = false;
        }
        target.update(run.at, run.at + run.length, 4);
        return true;
    }
    bool alias(const Host::PageRun& run) {
        std::vector<View> views;
        if (run.source) {
            for (size_t i = 0; i < run.size; i += granule) {
                views.push_back(viewAt(run.source + i));
            }
        }
        if (!replace({run.destination, run.source, run.size})) {
            return false;
        }
        if (run.source) {
            show(run.destination, views.size(), [&](size_t i) { return std::move(views[i]); });
        }
        return true;
    }
    struct PageList {
        uint64_t base;
        const uint64_t* addresses;
        const uint64_t* ids;
        uint64_t at(size_t i) const {
            return addresses ? addresses[i] : base + granule * i;
        }
        bool clears(size_t i) const {
            return !ids || (addresses && !ids[i]);
        }
    };
    size_t mapRun(const PageList& list, size_t i, size_t n) {
        auto at = list.at(i);
        auto pos = region(at, at + granule);
        if (at % granule || at >= (1ULL << 47) || pos == regions_.end()) {
            return 0;
        }
        bool clear = list.clears(i);
        auto first = clear ? pages_.end() : pages_.find(list.ids[i]);
        if (!clear && first == pages_.end()) {
            change(at, list.addresses ? granule : (n - i) * granule, 0, false);
            return 0;
        }
        auto count = consecutive(list, i, std::min(n - i, size_t((pos->second.end - at) / granule)),
                                 clear ? nullptr : &first->second);
        if (clear) {
            return change(at, count * granule, 0, false) ? count : 0;
        }
        std::span ids(list.ids + i, count);
        if (sameViews(at, ids)) {
            return count;
        }
        if (!replace({at, reinterpret_cast<uint64_t>(first->second.get()), count * granule})) {
            return 0;
        }
        show(at, count, [&](size_t j) { return View{ids[j], pages_.at(ids[j])}; });
        return count;
    }
    size_t consecutive(const PageList& list, size_t start, size_t limit, const Page* first) const {
        for (size_t count = 1; count < limit; ++count) {
            auto i = start + count;
            if (list.at(i) != list.at(start) + count * granule || list.clears(i) != !first) {
                return count;
            }
            if (first) {
                auto entry = pages_.find(list.ids[i]);
                if (entry == pages_.end() || !adjacent(*first, entry->second, count * granule)) {
                    return count;
                }
            }
        }
        return limit;
    }
    bool sameViews(uint64_t at, std::span<const uint64_t> ids) const {
        auto it = views_.lower_bound(at);
        for (auto number : ids) {
            if (it == views_.end() || it->first != at || it->second.number != number) {
                return false;
            }
            ++it;
            at += granule;
        }
        return true;
    }
    static bool mapPages(uint64_t base, const uint64_t* addresses, uint64_t n,
                         const uint64_t* ids) {
        if (base % granule || n > titleBudget().total() / granule || base >= 1ULL << 47) {
            return false;
        }
        auto& self = current();
        MappingChange guard(self);
        PageList list{base, addresses, ids};
        for (size_t i = 0; i < n;) {
            auto mapped = self.mapRun(list, i, n);
            if (!mapped) {
                return false;
            }
            i += mapped;
        }
        return true;
    }
    static uint64_t contiguous(uint64_t at, uint64_t n, const uint64_t* ids) {
        return mapPages(at, nullptr, n, ids) ? at : 0;
    }
    static uint32_t scatter(const uint64_t* addresses, uint64_t n, const uint64_t* ids) {
        if (addresses && ids) {
            current().pool_.onScatter(ThreadEnvironment::currentHost());
        }
        return addresses && (!n || mapPages(0, addresses, n, ids));
    }

  public:
    static std::optional<UploadPin> pin(Host& host, uint64_t address, size_t bytes);
    static std::unique_ptr<ResidentTexture> resident(Host&, uint64_t address, size_t bytes);
    static UploadPin texturePin(Host& host, uint64_t address, size_t bytes);
    static uint64_t graphics(size_t size, size_t alignment, bool low) {
        // arm64 macOS reserves the first 4 GiB. Keep requests for the low
        // address space in the same 40-bit range as the reference host.
        if (!low && alignment > large) {
            return 0;
        }
        auto kind = reserve | commit | (alignment > granule && !low ? 0x20000000u : 0u);
        return allocate(0, size, kind, low ? 7 : 3, 4);
    }
    static void freeGraphics(uint64_t at) {
        free(at, 0, release);
    }
    explicit VirtualMemory(Host& host) {
        pool_.configure(host.mapping());
        host.bind("D3D12ConfigureVirtualMemoryX", "i>w", configure);
        host.bind("GlobalMemoryStatusEx", "i>w", memoryStatus);
        host.bind("XMemAllocatePhysicalPages", "iii>w", allocatePages);
        host.bind("XMemFreePhysicalPages", "ii>w", freePages);
        host.bind("XMemMapPhysicalPages", "iii>i", contiguous);
        host.bind("XMemMapPhysicalPagesScatter", "iii>w", scatter);
        host.bind("XMemIsToolsMemAvailable", ">w", +[]() { return 0u; }); // Retail console.
        host.bind("XMemGetWorkingSetStatistics", "wi>w", workingSet);
        host.bind("XMemTransferMemory", "wi>w", transfer);
        host.bind("VirtualAlloc", "iiww>i", windowsAlloc);
        host.bind("VirtualFree", "iiw>w", free);
        host.bind("VirtualQueryEx", "iiii>i", windowsQuery);
        host.bind("XMemVirtualAlloc", "iiwiw>i", allocate);
        host.bind("XMemVirtualQuery", "iii>w", query);
    }
    ~VirtualMemory() {
        for (auto& [base, r] : regions_) {
            r.uploads.reset();
            mach_vm_deallocate(mach_task_self(), base, r.end - base);
        }
    }
};
uint64_t reserveGraphics(size_t size, size_t alignment, bool low) {
    return VirtualMemory::graphics(size, alignment, low);
}
void releaseGraphics(uint64_t at) {
    VirtualMemory::freeGraphics(at);
}
std::shared_ptr<VirtualMemory> bindMemory(Host& host) {
    return std::make_shared<VirtualMemory>(host);
}
void Host::observeStreamingFrame(uint64_t draws) {
    auto& pool = memoryManager_->pool_;
    pool.draws.fetch_add(draws, std::memory_order_relaxed);
    pool.pictures.fetch_add(1, std::memory_order_relaxed);
}
void Host::watchStreaming(bool start) {
    auto& pool = memoryManager_->pool_;
    if (start) {
        pool.watch(*this);
    } else {
        pool.watcher = {};
    }
}
void Host::installStreamingPasses() {
    memoryManager_->pool_.install(primary_);
}
bool Host::mapPool(std::span<const PageRun> plan) {
    auto& memory = *memoryManager_;
    VirtualMemory::MappingChange guard(memory);
    auto owns = [&](uint64_t address, uint64_t size) {
        return address % granule == 0 && address < (1ULL << 47) &&
               memory.region(address, address + size) != memory.regions_.end();
    };
    for (auto& run : plan) {
        if (!run.size || run.size % granule || run.size > (1ULL << 47)) {
            return false;
        }
        if (!owns(run.destination, run.size)) {
            return false;
        }
        if (run.source && !owns(run.source, run.size)) {
            return false;
        }
    }
    for (auto& run : plan) {
        if (!memory.alias(run)) {
            return false;
        }
    }
    return true;
}
// nullopt means ordinary host memory (the existing command-local path).
// Never fall through to borrowing a guest pointer when a pin fails.
std::optional<UploadPin> UploadPin::acquire(Host& host, uint64_t address, size_t bytes) {
    return VirtualMemory::pin(host, address, bytes);
}
std::unique_ptr<ResidentTexture> ResidentTexture::acquire(Host& host, uint64_t address,
                                                          size_t bytes) {
    return VirtualMemory::resident(host, address, bytes);
}
std::unique_ptr<ResidentTexture> VirtualMemory::resident(Host& host, uint64_t address,
                                                         size_t bytes) {
    if (!address || !bytes || bytes > UINT64_MAX - address) {
        return {};
    }
    auto& memory = *host.memoryManager_;
    std::unique_lock lock(memory.lock_, std::try_to_lock);
    if (!lock) {
        return {};
    }
    auto end = address + bytes;
    auto it = memory.region(address, end);
    if (it == memory.regions_.end() || !it->second.trustedTextureReads) {
        return {};
    }
    auto& region = it->second;
    if (region.readable(address, end)) {
        return {};
    }
    auto source = std::make_unique<ResidentTexture>();
    if (!memory.texturePieces(*source, region, address, end)) {
        return {};
    }
    source->current = region.uploadLease();
    return source;
}
UploadPin UploadPin::texture(Host& host, uint64_t address, size_t bytes) {
    auto mask = uint64_t(vm_page_size) - 1;
    if (!address || !bytes || address > UINT64_MAX - mask || bytes > UINT64_MAX - mask - address) {
        return {};
    }
    auto base = address & ~mask;
    auto extent = ((address + bytes + mask) & ~mask) - base;
    auto pin = VirtualMemory::texturePin(host, base, extent);
    if (!pin.backing) {
        return {};
    }
    auto* start = pin.backing.get() + (address - base);
    pin.backing = {std::move(pin.backing), start};
    return pin;
}
static UploadPin pinAlias(Region& region, uint64_t address, size_t bytes) {
    mach_vm_address_t view = 0;
    vm_prot_t current = 0, maximum = 0;
    auto task = mach_task_self();
    if (mach_vm_remap(task, &view, bytes, 0, VM_FLAGS_ANYWHERE, task, address, false, &current,
                      &maximum, VM_INHERIT_NONE) != KERN_SUCCESS) {
        return UploadPin{};
    }
    std::shared_ptr<uint8_t> backing(reinterpret_cast<uint8_t*>(view), [bytes](uint8_t* p) {
        mach_vm_deallocate(mach_task_self(), reinterpret_cast<uint64_t>(p), bytes);
    });
    if (!(current & VM_PROT_READ)) {
        return UploadPin{};
    }
    return UploadPin{region.uploadLease(), std::move(backing), true};
}
UploadPin VirtualMemory::texturePin(Host& host, uint64_t address, size_t bytes) {
    auto& memory = *host.memoryManager_;
    std::unique_lock guard(memory.lock_, std::try_to_lock);
    if (!guard) {
        return {};
    }
    auto end = address + bytes;
    auto it = memory.region(address, end);
    if (it == memory.regions_.end() || !it->second.trustedTextureReads ||
        !it->second.readable(address, end)) {
        return {};
    }
    // A linear allocation can be borrowed until this job finishes. Any
    // reservation mutation revokes the token before changing the mapping.
    if (auto* run = memory.runAt(address); run && bytes <= run->size - (address - run->address)) {
        return {it->second.uploadLease(),
                {run->backing, run->backing.get() + (address - run->address)}};
    }
    // Avoid remapping thousands of tiny non-linear or private sources.
    if (bytes <= granule || bytes > (8u << 20)) {
        return {};
    }
    return pinAlias(it->second, address, bytes);
}
std::optional<UploadPin> VirtualMemory::pin(Host& host, uint64_t address, size_t bytes) {
    if (!bytes || bytes > UINT64_MAX - address || (address | bytes) % vm_page_size) {
        return UploadPin{};
    }
    auto& memory = *host.memoryManager_;
    std::scoped_lock guard(memory.lock_);
    auto end = address + bytes;
    auto it = memory.region(address, end);
    if (it == memory.regions_.end()) {
        auto after = memory.regions_.lower_bound(end);
        if (after != memory.regions_.begin() && std::prev(after)->second.end > address) {
            return UploadPin{};
        }
        return std::nullopt;
    }
    if (!it->second.readable(address, end)) {
        return UploadPin{};
    }
    // Physical pages have their own mapping snapshot and GPU identity.
    auto next = memory.gpuRuns_.lower_bound(end);
    if (next != memory.gpuRuns_.begin()) {
        auto& run = std::prev(next)->second;
        if (run.address + run.size > address) {
            return UploadPin{};
        }
    }
    return pinAlias(it->second, address, bytes);
}
// A title wait needs one live linear mapping, not a snapshot of all GPU pages.
std::shared_ptr<uint8_t> Host::gpuBacking(uint64_t address, size_t bytes) const {
    if (!bytes || bytes - 1 > UINT64_MAX - address) {
        return {};
    }
    auto& memory = *memoryManager_;
    std::scoped_lock guard(memory.lock_);
    auto* run = memory.runAt(address);
    if (!run || bytes > run->size - (address - run->address)) {
        return {};
    }
    return {run->backing, run->backing.get() + (address - run->address)};
}
std::optional<PhysicalAllocation> gpuAllocation(const std::shared_ptr<uint8_t>& backing) {
    // Aliases share the deleter even after an unmap, but can point outside its allocation.
    const auto* pages = std::get_deleter<PageDeleter>(backing);
    auto address = reinterpret_cast<uintptr_t>(backing.get());
    if (!backing || !pages || address < pages->origin || address - pages->origin >= pages->size) {
        return {};
    }
    auto* origin = reinterpret_cast<uint8_t*>(pages->origin);
    return PhysicalAllocation{{backing, origin}, pages->size};
}
std::optional<Host::GpuMapping> Host::gpuMappingAt(uint64_t address) const {
    auto& memory = *memoryManager_;
    std::scoped_lock guard(memory.lock_);
    auto* run = memory.runAt(address);
    if (!run) {
        return {};
    }
    auto offset = address - run->address;
    return GpuMapping{address, run->size - offset, {run->backing, run->backing.get() + offset}};
}
uint64_t Host::gpuMappingGeneration() const {
    auto& memory = *memoryManager_;
    if (auto epoch = memory.publishedGeneration_.load(std::memory_order_acquire)) {
        return epoch;
    }
    std::scoped_lock guard(memory.lock_);
    return memory.mappingGeneration_;
}
std::shared_ptr<const Host::GpuAddressMap> Host::gpuMappings() const {
    auto& memory = *memoryManager_;
    std::scoped_lock guard(memory.lock_);
    // Capture the epoch with its runs. A separate generation query can race
    // a remap. Readers hold the physical pages; the VM owns no extra lease.
    if (auto map = memory.gpuMap_.lock(); map && map->generation == memory.mappingGeneration_) {
        return map;
    }
    auto map = std::make_shared<GpuAddressMap>();
    map->generation = memory.mappingGeneration_;
    map->ranges.reserve(memory.gpuRuns_.size());
    for (const auto& [address, run] : memory.gpuRuns_) {
        map->ranges.push_back(run);
    }
    memory.gpuMap_ = map;
    return map;
}
std::shared_ptr<uint8_t> Host::pageWindow(const uint64_t* ids, size_t offset, size_t length) {
    if (!ids || !length || offset >= granule || length > SIZE_MAX - offset) {
        return {};
    }
    auto& memory = *memoryManager_;
    std::unique_lock guard(memory.lock_);
    auto first = memory.pages_.find(ids[0]);
    if (first == memory.pages_.end()) {
        return {};
    }
    for (size_t i = 1; i <= (offset + length - 1) / granule; ++i) {
        auto page = memory.pages_.find(ids[i]);
        if (page == memory.pages_.end() ||
            !VirtualMemory::adjacent(first->second, page->second, i * granule)) {
            return {};
        }
    }
    auto retained = first->second;
    auto* data = retained.get() + offset;
    std::vector<uint64_t> numbers(ids, ids + (offset + length - 1) / granule + 1);
    guard.unlock();
    return {data, [owner = memoryManager_, retained = std::move(retained),
                   numbers = std::move(numbers)](uint8_t*) { owner->written(numbers); }};
}
bool Host::writePhysical(const uint64_t* ids, size_t offset, Bytes data) {
    auto& memory = *memoryManager_;
    std::unique_lock guard(memory.lock_);
    if (!ids || offset >= granule) {
        return false;
    }
    std::vector<VirtualMemory::Page> targets;
    for (size_t n = 0; n < (offset + data.size() + granule - 1) / granule; ++n) {
        auto it = memory.pages_.find(ids[n]);
        if (it == memory.pages_.end()) {
            return false;
        }
        targets.push_back(it->second);
    }
    std::vector<uint64_t> numbers(ids, ids + targets.size());
    guard.unlock();
    for (const auto& target : targets) {
        auto size = std::min<size_t>(data.size(), granule - offset);
        std::memcpy(target.get() + offset, data.data(), size);
        data = data.subspan(size);
        offset = 0;
    }
    memory.written(numbers);
    return true;
}
} // namespace martini::xbox
