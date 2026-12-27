#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <charconv>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <set>
#include <sys/mman.h>
#include <sys/sysctl.h>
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
    void update(uint64_t start, uint64_t last, uint32_t access) {
        auto next = std::prev(runs.upper_bound(last))->second;
        runs.erase(runs.lower_bound(start), runs.lower_bound(last));
        runs[start] = access;
        if (last < end) {
            runs[last] = next;
        }
        auto it = runs.begin();
        for (auto after = std::next(it); after != runs.end();) {
            if (it->second == after->second) {
                after = runs.erase(after);
            } else {
                it = after++;
            }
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
        auto bits = (flags >> 12) & 7;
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
        std::scoped_lock guard(self.lock_);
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
        std::scoped_lock guard(self.lock_);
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
        if (mach_vm_deallocate(mach_task_self(), at, it->second.end - at) != KERN_SUCCESS) {
            return fail(487);
        }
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

    // Series S title budget. Physical pages have one backing address, and
    // mappings below are shared Mach aliases rather than copies of that data.
    static constexpr uint64_t titleBytes = 7776ULL << 20;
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
    std::unordered_map<uint64_t, uint64_t> pages_;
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
    static_assert(sizeof(WorkingSet) == 80);
    static uint32_t workingSet(uint32_t, WorkingSet* out) {
        if (!out) {
            return fail(87);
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
        out->titleLimit = titleBytes - self.transferred_;
        out->titleUsed = info.phys_footprint;
        out->pageCount = uint32_t(self.pages_.size());
        return 1;
    }
    static uint32_t transfer(unsigned direction, uint64_t bytes) {
        if (!bytes) {
            return 1;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        if (direction || bytes > titleBytes - self.transferred_) {
            return fail(87);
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
        std::atomic<uint32_t> pending = 0;
        uint32_t keep = 0;
        static uint32_t requested() {
            if (const char* value = std::getenv("BAREMETAL_STREAM_POOL_MB")) {
                uint32_t mb = 0;
                auto last = value + std::strlen(value);
                auto [p, ec] = std::from_chars(value, last, mb);
                return ec == std::errc{} && p == last && mb <= 1u << 20 ? mb * 16 : 0;
            }
            uint64_t ram = 0;
            size_t len = sizeof(ram);
            return !sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) && ram < (24ULL << 30)
                       ? 2000 * 16
                       : 0;
        }
        static bool matches(std::span<const uint8_t> image) {
            // Same seven complete code ranges as baremetal-loader/stream_pool.
            struct Site {
                uint32_t start, length, crc;
            };
            static constexpr Site sites[]{
                {0x2479690, 0xc2, 0x0481a28e}, {0x1e6c110, 0x3b7, 0xc297f0b3},
                {0xf2c470, 0x8a8, 0xc8901f2b}, {0x14c640, 0x23a, 0x240578d4},
                {take, 0xc9, 0x9927135d},      {give, 0x33, 0x97fec5e2},
                {0x4fd51b0, 0xe, 0xd8d1c29a}};
            if (image.size() < budget + 8) {
                return false;
            }
            for (auto [start, length, crc] : sites) {
                if (crc32(0, image.data() + start, length) != crc) {
                    return false;
                }
            }
            return true;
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
        bool lower(uint64_t base, uint32_t total) const {
            auto bytes = keep * granule;
            if (guest_load(base + budget, 64) != total * granule ||
                guest_load(base + used, 64) > bytes) {
                return false;
            }
            auto* words = reinterpret_cast<uint64_t*>(guest_load(base + links, 64));
            if (!shorten(words, reinterpret_cast<uint32_t*>(base + freeList), keep, total)) {
                return false;
            }
            guest_store(base + budget, 64, bytes);
            for (unsigned i = 0; i < 10; ++i) {
                auto at = base + categories + i * 8;
                uint64_t own = guest_load(at, 64);
                auto scaled = (own * keep / total) & ~(granule - 1);
                guest_store(at, 64, std::max(scaled, std::min<uint64_t>(own, 16 << 20)));
            }
            return true;
        }
        void onScatter(Host& host) {
            if (!pending.load(std::memory_order_acquire) || !guest_load(host.address(ready), 64)) {
                return;
            }
            auto total = pending.exchange(0);
            if (!total) {
                return;
            }
            // Do not call into title code with the host's mappings lock held.
            std::array args{host.address(mutex)};
            if (host.invoke(take, args)) {
                bool done = lower(host.address(0), total);
                host.invoke(give, args);
                if (host.diagnostic()) {
                    std::fprintf(stderr, "stream pool: original_mib=%u active_mib=%u\n", total / 16,
                                 (done ? keep : total) / 16);
                }
            }
        }
    } pool_;
    static uint32_t allocatePages(uint64_t, uint64_t* count, uint64_t* ids) {
        if (!count || !ids || !*count) {
            return fail(87);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        const auto n = *count;
        if (n > (titleBytes - self.transferred_) / granule ||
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
        for (uint64_t i = 0; i < n; ++i) {
            auto id = self.takePageNumber();
            ids[i] = id;
            self.pages_.emplace(id, ptr + granule * i);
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
                return fail(87);
            }
            mach_vm_deallocate(mach_task_self(), pos->second, granule);
            self.recycled_.insert(pos->first);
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
        mach_vm_address_t where = run.at;
        vm_prot_t currentProt = 0, maxProt = 0;
        if (mach_vm_remap(task, &where, run.length, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, task,
                          run.src, false, &currentProt, &maxProt,
                          VM_INHERIT_NONE) != KERN_SUCCESS) {
            return false;
        }
        region(run.at, run.at + run.length)->second.update(run.at, run.at + run.length, 4);
        return true;
    }
    bool append(std::vector<Mapping>& plan, uint64_t at, const uint64_t* id) {
        if (at % granule || at >= 1ULL << 47) {
            return false;
        }
        auto pos = region(at, at + granule);
        if (pos == regions_.end()) {
            return false;
        }
        uint64_t src = 0;
        if (id) {
            auto it = pages_.find(*id);
            if (it == pages_.end()) {
                return false;
            }
            src = it->second;
        }
        if (!plan.empty()) {
            auto& prev = plan.back();
            if (prev.at + prev.length == at && prev.at >= pos->first &&
                (src ? (prev.src && src == prev.src + prev.length) : !prev.src)) {
                prev.length += granule;
                return true;
            }
        }
        plan.push_back({at, src, granule});
        return true;
    }
    static bool mapPages(uint64_t base, const uint64_t* addresses, uint64_t n,
                         const uint64_t* ids) {
        if (!n || n > titleBytes / granule || base >= 1ULL << 47) {
            return false;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        std::vector<Mapping> plan;
        for (uint64_t i = 0; i < n; ++i) {
            if (!self.append(plan, addresses ? addresses[i] : base + granule * i,
                             ids && (!addresses || ids[i]) ? ids + i : nullptr)) {
                return false;
            }
        }
        for (auto& run : plan) {
            if (!self.replace(run)) {
                return false;
            }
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
    explicit VirtualMemory(Host& host) {
        if (StreamingPool::matches(host.mapping())) {
            pool_.keep = StreamingPool::requested();
        }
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
        for (auto& [id, source] : pages_) {
            mach_vm_deallocate(mach_task_self(), source, granule);
        }
        for (auto& [base, r] : regions_) {
            mach_vm_deallocate(mach_task_self(), base, r.end - base);
        }
    }
};
std::shared_ptr<VirtualMemory> bindMemory(Host& host) {
    return std::make_shared<VirtualMemory>(host);
}
bool Host::mapPool(std::span<const PageRun> plan) {
    auto& memory = *memoryManager_;
    std::scoped_lock guard(memory.lock_);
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
        if (!memory.replace({run.destination, run.source, run.size})) {
            return false;
        }
    }
    return true;
}
bool Host::writePhysical(const uint64_t* ids, size_t offset, Bytes data) {
    auto& memory = *memoryManager_;
    std::scoped_lock guard(memory.lock_);
    if (!ids || offset >= granule) {
        return false;
    }
    std::vector<uint64_t> targets;
    for (size_t n = 0; n < (offset + data.size() + granule - 1) / granule; ++n) {
        auto it = memory.pages_.find(ids[n]);
        if (it == memory.pages_.end()) {
            return false;
        }
        targets.push_back(it->second);
    }
    for (auto target : targets) {
        auto size = std::min<size_t>(data.size(), granule - offset);
        std::memcpy(reinterpret_cast<void*>(target + offset), data.data(), size);
        data = data.subspan(size);
        offset = 0;
    }
    return true;
}
} // namespace martini::xbox
