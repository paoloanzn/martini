#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace martini::xbox {
uint64_t reserveGraphics(size_t size, size_t alignment, bool low);
void releaseGraphics(uint64_t at);
class GuestHeap {
    enum class Family { heap, aligned, local, graphics, xmem };
    struct Block {
        std::unique_ptr<void, decltype(&std::free)> allocation;
        size_t size;
        Family family;
    };
    std::mutex lock_;
    std::unordered_map<uint64_t, Block> live_;
    uint64_t hooks_{};
    static GuestHeap& current() {
        return *ThreadEnvironment::currentHost().heap_;
    }
    static uint64_t handle() {
        return reinterpret_cast<uint64_t>(&current());
    }
    static uint64_t error(uint32_t code) {
        ThreadEnvironment::setError(code);
        return 0;
    }
    uint64_t allocate(size_t n, size_t align, size_t offset, Family type, bool zero = false) {
        if (!std::has_single_bit(align) || (offset && offset >= n)) {
            return error(87);
        }
        if (n > PTRDIFF_MAX - align) {
            return error(8);
        }
        auto total = std::max(n, size_t(1)) + align - 1;
        auto* raw = zero ? std::calloc(1, total) : std::malloc(total);
        if (!raw) {
            return error(8);
        }
        auto user =
            ((reinterpret_cast<uint64_t>(raw) + offset + align - 1) & ~(align - 1)) - offset;
        Block b{{raw, &std::free}, n, type};
        try {
            live_.emplace(user, std::move(b));
        } catch (...) {
            return error(8);
        }
        return user;
    }
    static uint64_t reserve(size_t n, size_t align, size_t offset, Family type, bool zero = false) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return self.allocate(n, align, offset, type, zero);
    }
    static bool release(uint64_t at, Family type) {
        if (!at) {
            return true;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto it = self.live_.find(at);
        if (it == self.live_.end() || it->second.family != type) {
            error(87);
            return false;
        }
        self.live_.erase(it);
        return true;
    }
    static uint64_t alloc(uint64_t heap, unsigned flags, size_t n) {
        if (heap != handle()) {
            return error(6);
        }
        return reserve(n, 16, 0, Family::heap, flags & 8);
    }
    static uint32_t freeBlock(uint64_t heap, unsigned, uint64_t p) {
        if (heap != handle()) {
            return error(6);
        }
        return release(p, Family::heap);
    }
    static uint64_t resize(uint64_t heap, unsigned flags, uint64_t at, size_t n) {
        if (heap != handle()) {
            return error(6);
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto it = self.live_.find(at);
        if (it == self.live_.end() || it->second.family != Family::heap) {
            return error(87);
        }
        if (n <= it->second.size) {
            it->second.size = n;
            return at;
        }
        if (flags & 16) {
            return error(8);
        }
        auto old = it->second.size;
        auto dest = self.allocate(n, 16, 0, Family::heap, flags & 8);
        if (dest) {
            std::memcpy(reinterpret_cast<void*>(dest), reinterpret_cast<void*>(at), old);
            self.live_.erase(at);
        }
        return dest;
    }
    static uint64_t aligned(size_t n, size_t align, size_t offset) {
        return reserve(n, align, offset, Family::aligned);
    }
    static uint64_t hook(unsigned which) {
        auto p = current().hooks_;
        return p ? guest_load(p + 8 * which, 64) : 0;
    }
    static uint64_t xDefault(size_t n, uint64_t attributes) {
        auto alignment = size_t(1) << ((attributes >> 24) & 31);
        bool low = attributes & (1ULL << 33);
        if (low || ((attributes >> 16) & 255) == 128) {
            auto at = reserveGraphics(n, alignment, low);
            if (at) {
                auto& self = current();
                std::scoped_lock guard(self.lock_);
                self.live_.emplace(at, Block{{nullptr, &std::free}, n, Family::graphics});
                return at;
            }
            if (low) {
                return 0;
            }
        }
        return xHeap(n, std::max<size_t>(16, alignment));
    }
    static uint64_t xHeap(size_t size, size_t alignment) {
        void* raw = nullptr;
        if (size > PTRDIFF_MAX - alignment || posix_memalign(&raw, alignment, size + alignment)) {
            return error(8);
        }
        Block b{{raw, &std::free}, size, Family::xmem};
        auto at = reinterpret_cast<uint64_t>(raw) + alignment;
        guest_store(at - 16, 64, size + alignment);
        guest_store(at - 8, 64, alignment);
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        self.live_.emplace(at, std::move(b));
        return at;
    }
    static uint64_t xAlloc(size_t n, uint64_t attributes) {
        auto callback = hook(0);
        if (!callback) {
            return xDefault(n, attributes);
        }
        auto result = ThreadEnvironment::currentHost().invokeAddress(
            callback, std::array<uint64_t, 2>{n, attributes});
        return result ? result->r[0] : error(87);
    }
    static void xFreeDefault(uint64_t at, uint64_t) {
        if (!at) {
            return;
        }
        auto& self = current();
        std::unique_lock lock(self.lock_);
        auto it = self.live_.find(at);
        if (it == self.live_.end() ||
            (it->second.family != Family::xmem && it->second.family != Family::graphics)) {
            error(87);
            return;
        }
        bool mapped = it->second.family == Family::graphics;
        self.live_.erase(it);
        lock.unlock();
        if (mapped) {
            releaseGraphics(at);
        }
    }
    static void xFree(uint64_t at, uint64_t attributes) {
        auto callback = hook(1);
        if (!callback) {
            xFreeDefault(at, attributes);
            return;
        }
        ThreadEnvironment::currentHost().invokeAddress(callback, std::array{at, attributes});
    }
    static uint64_t localFree(uint64_t ptr) {
        return release(ptr, Family::local) ? 0 : ptr;
    }

  public:
    explicit GuestHeap(Host& host) {
        hooks_ = host.procedure(host.address(0), "__XMemAllocationHooks__");
        host.bind("GetProcessHeap", ">i", handle);
        host.bind("HeapAlloc", "iwi>i", alloc);
        host.bind("HeapReAlloc", "iwii>i", resize);
        host.bind("HeapFree", "iwi>w", freeBlock);
        host.bind(
            "LocalAlloc", "wi>i", +[](unsigned flags, size_t n) {
                if (flags & 2) {
                    return error(50);
                }
                return reserve(n, 16, 0, Family::local, flags & 64);
            });
        host.bind("LocalFree", "i>i", localFree);
        host.bind("GlobalFree", "i>i", localFree);
        host.bind("_aligned_malloc", "ii>i", +[](size_t n, size_t a) { return aligned(n, a, 0); });
        host.bind("_aligned_offset_malloc", "iii>i", aligned);
        host.bind("_aligned_free", "i>v", +[](uint64_t at) { release(at, Family::aligned); });
        host.bind("_calloc_base", "ii>i", ::calloc);
        host.bind("_free_base", "i>v", ::free);
        host.bind("CoTaskMemAlloc", "i>i", ::malloc);
        host.bind("CoTaskMemFree", "i>v", ::free);
        host.bind("XMemAlloc", "ii>i", xAlloc);
        host.bind("XMemAllocDefault", "ii>i", xDefault);
        host.bind("XMemFree", "ii>v", xFree);
        host.bind("XMemFreeDefault", "ii>v", xFreeDefault);
    }
};
std::shared_ptr<GuestHeap> bindHeap(Host& host) {
    return std::make_shared<GuestHeap>(host);
}
} // namespace martini::xbox
