#include "descriptor_views.hpp"
#include "pipeline_shaders.hpp"
#import "presentation/present_planes.hpp"
#include "queue_dependencies.hpp"
#include "render_pipeline.hpp"
#include "render_targets.hpp"
#include "resource_footprints.hpp"
#include "root_signature.hpp"
#include "shader_translation/dxbc.hpp"
#include "shader_translation/metal_program.hpp"
#import "telemetry/frame_events.hpp"
#include "telemetry/process_memory.h"
#include "texture_computer.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <set>
#include <thread>
#include <utility>

namespace martini::xbox {
namespace {
using Iid = std::array<uint8_t, 16>;
constexpr uint32_t invalid = 0x80070057, noInterface = 0x80004002, fail = 0x80004005,
                   removed = 0x887a0005;
// COM interface identifiers, in the guest's little-endian memory layout.
constexpr Iid deviceIds[] = {
    {0xf1, 0x19, 0x98, 0x18, 0xb6, 0x1d, 0x57, 0x4b, 0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85,
     0xf7},
    {0x80, 0xce, 0xac, 0x77, 0x8e, 0x63, 0x65, 0x4e, 0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86,
     0x3e},
    {0x1e, 0xa4, 0xba, 0x30, 0x5b, 0xb1, 0x5c, 0x47, 0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43,
     0x28},
    {0x15, 0xdc, 0xda, 0x81, 0xad, 0x2b, 0x92, 0x43, 0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa,
     0x98},
    {0x17, 0xdf, 0x65, 0xe8, 0xee, 0xa9, 0xf9, 0x46, 0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2,
     0xe5},
    {0x3b, 0x17, 0x4f, 0x8b, 0xea, 0x2f, 0x80, 0x4b, 0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9,
     0x5d},
    {0x1b, 0x22, 0x0b, 0xc7, 0xe4, 0x40, 0x17, 0x4a, 0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6,
     0xdc},
    {0x53, 0x4b, 0x01, 0x5c, 0xa1, 0x68, 0x9b, 0x4b, 0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35,
     0x8b},
    {0xa2, 0x1f, 0x8f, 0x72, 0x11, 0xea, 0x9f, 0x4a, 0x9b, 0x52, 0x9b, 0x42, 0xa4, 0x84, 0xd5,
     0xc9},
    {0x44, 0xc3, 0x05, 0x54, 0x57, 0xd4, 0x4e, 0x44, 0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee,
     0x39},
};
constexpr Iid queueIds[] = {
    {0xa6, 0x70, 0xc8, 0x0e, 0x7e, 0x5d, 0x22, 0x4c, 0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16,
     0xed},
};
constexpr Iid fenceIds[] = {
    {0xcf, 0x3d, 0x75, 0x0a, 0xd8, 0xc4, 0x91, 0x4b, 0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a,
     0x76},
    {0xfe, 0x85, 0x36, 0x43, 0x2b, 0xe2, 0xa0, 0x4c, 0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e,
     0x4a},
};
constexpr Iid pageableIds[] = {
    {0xfb, 0x58, 0xee, 0x63, 0x68, 0x12, 0x35, 0x48, 0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0,
     0xd6},
    {0x4b, 0xb9, 0x5d, 0x90, 0x0c, 0xa0, 0x40, 0x41, 0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3,
     0x57},
    {0x8f, 0xc2, 0xfe, 0xc4, 0x66, 0x79, 0x95, 0x4e, 0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3,
     0xb8},
};
constexpr Iid unknown{0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46};
bool accepts(const Iid* iid, std::span<const Iid> ids) {
    return iid && (*iid == unknown || std::ranges::contains(ids, *iid));
}
struct QueueDesc {
    uint32_t kind, priority, flags, nodes;
};
constexpr Iid allocatorIds[] = {
    {0xe4, 0xde, 0x02, 0x61, 0x59, 0xaf, 0x09, 0x4b, 0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b,
     0x24},
};
constexpr Iid listIds[] = {
    {0x1c, 0xd9, 0x16, 0x71, 0xe4, 0xe7, 0xce, 0x47, 0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37,
     0xe5},
    {0x0f, 0x0d, 0x16, 0x5b, 0x1b, 0xac, 0x85, 0x41, 0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4,
     0x55},
    {0xfb, 0x03, 0x31, 0x55, 0xe7, 0x1f, 0x57, 0x45, 0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c,
     0xa7},
    {0x85, 0xe5, 0xc3, 0x38, 0x17, 0xff, 0x2c, 0x41, 0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a,
     0x28},
    {0xa7, 0x83, 0xda, 0x6f, 0x4c, 0xb8, 0x38, 0x4e, 0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b,
     0x3d},
    {0x8e, 0x31, 0x54, 0x87, 0xa9, 0xd3, 0x41, 0x45, 0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48,
     0x74},
    {0x59, 0x08, 0x05, 0x55, 0x24, 0x40, 0x4c, 0x47, 0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48,
     0x74},
    {0x90, 0x78, 0x82, 0xc3, 0x24, 0x40, 0x4c, 0x47, 0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48,
     0x74},
};
constexpr Iid descriptorIds[] = {
    {0x1d, 0x47, 0xfb, 0x8e, 0x6c, 0x61, 0x49, 0x4f, 0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa,
     0x51},
};
// D3D guest pointers are also GPU virtual addresses: queue commands and the
// title must refer to the very same pages, and the address must fit in 40 bits.
struct Pages {
    mach_vm_address_t base = 1ULL << 32;
    size_t bytes = 0;
    std::shared_ptr<Events> events;
    std::unique_ptr<Allocation> token;
    ~Pages() {
        if (bytes) {
            mach_vm_deallocate(mach_task_self(), base, bytes);
        }
    }
};
id<MTLBuffer> allocateBuffer(id<MTLDevice> device, const std::shared_ptr<Events>& events,
                             Owner owner, size_t size, size_t alignment = 65536) {
    constexpr size_t limit = 1ULL << 40;
    if (!size || size > limit || size > device.maxBufferLength || !std::has_single_bit(alignment)) {
        return nil;
    }
    auto pages = std::make_shared<Pages>();
    auto bytes = (size + vm_page_size - 1) & ~size_t(vm_page_size - 1);
    if (mach_vm_map(mach_task_self(), &pages->base, bytes, alignment - 1, VM_FLAGS_ANYWHERE,
                    MACH_PORT_NULL, 0, false, VM_PROT_READ | VM_PROT_WRITE,
                    VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE) != KERN_SUCCESS) {
        return nil;
    }
    pages->bytes = bytes;
    if (pages->base > limit - bytes) {
        return nil;
    }
    if (events) {
        pages->events = events;
        pages->token = std::make_unique<Allocation>(*events, owner, bytes);
    }
    return [device newBufferWithBytesNoCopy:reinterpret_cast<void*>(pages->base)
                                     length:bytes
                                    options:MTLResourceStorageModeShared
                                deallocator:^(void*, NSUInteger) { (void)pages; }];
}
// Command-list uploads use graphics addresses, not host malloc pointers. Keep
// free links in host memory, away from late writes by completed command lists.
class UploadBlocks {
    static constexpr size_t page = 64 << 10, chunk = 64 << 20, large = 1 << 20;
    static constexpr auto sizes = [] {
        std::array<size_t, 64> result{};
        size_t index = 0;
        for (size_t size = 16; size <= 256; size += 16) {
            result[index++] = size;
        }
        for (size_t size = 256; size < large; size *= 2) {
            for (size_t i = 1; i <= 4; ++i) {
                result[index++] = size + size / 4 * i;
            }
        }
        return result;
    }();
    struct Span {
        uint16_t first, slot;
    };
    struct Chunk {
        id<MTLBuffer> buffer;
        std::array<Span, chunk / page> spans{};
        size_t used = 0;
    };
    std::mutex lock_;
    std::vector<Chunk> chunks_;
    std::array<std::vector<uint64_t>, sizes.size()> free_;
    std::map<uint64_t, id<MTLBuffer>> big_;
    template <class Create> bool carve(size_t slot, Create& create) {
        auto size = sizes[slot];
        auto span = (size * 4 + page - 1) & ~(page - 1);
        if (chunks_.empty() || chunks_.back().used + span > chunk) {
            auto buffer = create(chunk, page);
            if (!buffer) {
                return false;
            }
            chunks_.push_back({buffer});
        }
        auto& current = chunks_.back();
        auto at = reinterpret_cast<uint64_t>(current.buffer.contents) + current.used;
        auto first = current.used / page;
        std::fill_n(current.spans.begin() + first, span / page,
                    Span{uint16_t(first), uint16_t(slot)});
        current.used += span;
        auto& blocks = free_[slot];
        for (auto n = span / size; n; --n) {
            blocks.push_back(at + (n - 1) * size);
        }
        return true;
    }

  public:
    template <class Create> void* take(size_t length, size_t alignment, Create create) {
        alignment = std::max<size_t>(16, alignment);
        length = std::max<size_t>(1, length);
        if (!std::has_single_bit(alignment) || alignment > (2 << 20) ||
            length > SIZE_MAX - std::max(page, alignment)) {
            return nullptr;
        }
        std::scoped_lock lock(lock_);
        auto need = length + alignment - 16;
        if (need > large) {
            auto buffer =
                create((length + page - 1) & ~(page - 1), alignment > page ? 2 << 20 : page);
            if (!buffer) {
                return nullptr;
            }
            big_.emplace(reinterpret_cast<uint64_t>(buffer.contents), buffer);
            return buffer.contents;
        }
        auto slot = std::lower_bound(sizes.begin(), sizes.end(), need) - sizes.begin();
        auto& blocks = free_[slot];
        if (blocks.empty() && !carve(slot, create)) {
            return nullptr;
        }
        auto next = blocks.back();
        blocks.pop_back();
        return reinterpret_cast<void*>((next + alignment - 1) & ~(alignment - 1));
    }
    bool release(void* ptr) {
        auto address = reinterpret_cast<uint64_t>(ptr);
        std::scoped_lock lock(lock_);
        for (const auto& current : chunks_) {
            auto base = reinterpret_cast<uint64_t>(current.buffer.contents);
            auto offset = address - base;
            if (offset >= current.used) {
                continue;
            }
            auto [first, slot] = current.spans[offset / page];
            auto start = base + first * page;
            free_[slot].push_back(start + ((address - start) / sizes[slot]) * sizes[slot]);
            return true;
        }
        return big_.erase(address) != 0;
    }
    struct Return {
        std::shared_ptr<UploadBlocks> pool;
        void operator()(void* ptr) const {
            pool->release(ptr);
        }
    };
};
struct DescriptorDesc {
    uint32_t kind, count, flags, nodes;
};
struct Placement {
    uint64_t address, bytes;
};
constexpr Iid heapIds[] = {
    {0x02, 0x25, 0x3b, 0x6b, 0x51, 0x6e, 0xb3, 0x45, 0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d,
     0xf3},
};
constexpr Iid resourceIds[] = {
    {0xbe, 0x42, 0x64, 0x69, 0x2e, 0xa7, 0x59, 0x40, 0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f,
     0xad},
};
struct HeapProperties {
    uint32_t kind = 1, pages = 0, pool = 0, creation = 1, visible = 1;
};
struct HeapDesc {
    uint64_t size;
    HeapProperties properties;
    uint64_t alignment;
    uint32_t flags;
};
static_assert(sizeof(HeapDesc) == 48 && sizeof(ResourceDesc) == 56);
constexpr Iid rootIds[] = {
    {0x66, 0x6b, 0x4a, 0xc5, 0xdf, 0x72, 0xe8, 0x4e, 0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92,
     0x14},
};
constexpr Iid blobIds[] = {
    {0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01,
     0x02},
};
constexpr Iid readerIds[] = {
    {0x7b, 0x64, 0xab, 0x34, 0xc8, 0x3c, 0xac, 0x46, 0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0,
     0x46},
};
constexpr Iid pipelineIds[] = {
    {0xf3, 0x30, 0x5a, 0x76, 0x24, 0xf6, 0x6f, 0x4c, 0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24,
     0x45},
};
constexpr Iid queryIds[] = {
    {0xae, 0x58, 0x96, 0x0d, 0x45, 0xed, 0x9e, 0x46, 0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca,
     0xb4},
};
constexpr Iid signatureIds[] = {
    {0x7c, 0x79, 0x6a, 0xc3, 0x80, 0xec, 0x0a, 0x4f, 0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82,
     0xd1},
};
} // namespace
struct Payload;
struct GraphicsObject {
    uint64_t* methods = nullptr;
    uint32_t bits = 0;
    std::atomic_uint32_t refs{1};
    // Queue kind or CPU-visible fence value at guest offset 0x10.
    std::atomic_uint64_t value{0};
    Payload& data();
};
struct Barrier {
    uint32_t flags = 0, control = 0;
    uint64_t address = 0, size = 0;
    std::shared_ptr<GraphicsObject> discard{};
};
struct QueryDesc {
    uint32_t kind, count, nodes;
};
using IndirectArgument = std::array<uint32_t, 4>;
struct SignatureDesc {
    uint32_t stride, count;
    const IndirectArgument* arguments;
    uint32_t nodes;
};
// Portable content hash from BareMetalVI native/content_hash.rs. This is a
// change detector for live mappings, not a persistent texture identity.
using TextureHash = std::array<uint64_t, 2>;
TextureHash textureHash(std::span<const uint8_t> bytes) {
    constexpr uint64_t p1 = 0x9e3779b185ebca87ull, p2 = 0xc2b2ae3d27d4eb4full,
                       p3 = 0x165667b19e3779f9ull, p4 = 0x85ebca77c2b2ae63ull;
    uint64_t l[] = {p1 + p2, p2, 0, 0 - p1};
    auto block = [&](const void* at, uint64_t tail) {
        uint64_t w[4];
        std::memcpy(w, at, sizeof(w));
        for (unsigned i = 0; i < 4; i++) {
            l[i] = std::rotl(l[i] + (w[i] ^ tail) * p2, 31) * p1;
        }
    };
    auto len = bytes.size() * p4;
    while (bytes.size() >= 32) {
        block(bytes.data(), 0);
        bytes = bytes.subspan(32);
    }
    std::array<uint8_t, 32> tail{};
    std::ranges::copy(bytes, tail.begin());
    block(tail.data(), bytes.size() * p3);
    auto mix = [](uint64_t x) {
        x = (x ^ (x >> 33)) * p2;
        x = (x ^ (x >> 29)) * p3;
        return x ^ (x >> 32);
    };
    auto a = std::rotl(l[0], 1) ^ std::rotl(l[1], 7) ^ std::rotl(l[2], 12) ^ std::rotl(l[3], 18);
    auto b = (l[0] + l[1] * p4) ^ (l[2] * p1) ^ std::rotl(l[3], 29);
    return {mix(a ^ len), mix((b + len) ^ p3)};
}
struct GuestRegion {
    uint64_t base = 0, end = 0;
    bool readable = false;
};
GuestRegion nextRegion(uint64_t at) {
    mach_vm_address_t base = at;
    mach_vm_size_t length = 0;
    vm_region_basic_info_data_64_t info{};
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    auto status = mach_vm_region(mach_task_self(), &base, &length, VM_REGION_BASIC_INFO_64,
                                 reinterpret_cast<vm_region_info_t>(&info), &count, &object);
    if (object) {
        mach_port_deallocate(mach_task_self(), object);
    }
    if (status != KERN_SUCCESS || length > UINT64_MAX - base) {
        return {};
    }
    return {base, base + length, (info.protection & VM_PROT_READ) != 0};
}
struct TextureProbe {
    TextureHash samples{}, full{};
    uint64_t cursor = 0, residentBytes = 0;
    unsigned skipped = 0, backoff = 0, first = UINT32_MAX;
    bool loaded = false, partial = false, sparse = false;
    static bool tryRead(uint64_t source, std::span<uint8_t> bytes) {
        mach_vm_size_t copied = 0;
        return mach_vm_read_overwrite(mach_task_self(), source, bytes.size(),
                                      reinterpret_cast<mach_vm_address_t>(bytes.data()),
                                      &copied) == KERN_SUCCESS &&
               copied == bytes.size();
    }
    static void readPages(uint64_t at, std::span<uint8_t> bytes) {
        while (!bytes.empty()) {
            size_t n = std::min<size_t>(vm_page_size - (at % vm_page_size), bytes.size());
            if (!tryRead(at, bytes.first(n))) {
                std::memset(bytes.data(), 0, n);
            }
            bytes = bytes.subspan(n);
            at += n;
        }
    }
    // native/textures.rs::read_texture_chunk. A streamed resource can have
    // holes before its resident mips. Never let a hole hide the readable tail.
    static bool read(uint64_t source, std::span<uint8_t> bytes, bool knownPartial = false) {
        if (bytes.size() > UINT64_MAX - source) {
            throw shader::Error("texture address overflow");
        }
        if (!knownPartial && tryRead(source, bytes)) {
            return true;
        }
        std::ranges::fill(bytes, 0);
        uint64_t end = source + bytes.size(), at = source;
        size_t readable = 0;
        while (at < end) {
            auto region = nextRegion(at);
            if (region.end <= at || region.base >= end) {
                break;
            }
            auto start = std::max(at, region.base);
            at = std::min(end, region.end);
            if (region.readable) {
                auto span = bytes.subspan(start - source, at - start);
                if (tryRead(start, span)) {
                    readable += span.size();
                } else {
                    readPages(start, span);
                }
            }
        }
        return readable == bytes.size();
    }
    // native/textures.rs::probe_read: eight spread pages plus mip centers.
    TextureHash sample(const ResourceDesc& desc, const TextureLayout& layout, uint64_t address,
                       std::span<const uint8_t> snapshot = {}) const {
        std::array<uint8_t, 32 * 256> data;
        size_t used = 0;
        std::array<size_t, 32> seen;
        unsigned count = 0;
        auto take = [&](size_t offset) {
            if (offset >= layout.size || count == seen.size() ||
                std::ranges::contains(std::span(seen).first(count), offset)) {
                return;
            }
            seen[count++] = offset;
            size_t len = std::min<size_t>(layout.size - offset, 256);
            auto dest = std::span(data).subspan(used, len);
            used += len;
            if (snapshot.empty()) {
                read(address + offset, dest);
            } else {
                std::memcpy(dest.data(), snapshot.data() + offset, len);
            }
        };
        size_t pages = (layout.size + 4095) / 4096;
        for (unsigned k = 0; k < 8; ++k) {
            take(k * pages / 8 * 4096);
        }
        if (layout.levels > 1) {
            for (unsigned i = first; i < layout.levels; ++i) {
                TextureAddress mip(desc, layout, 0, i);
                take(mip.offset(mip.width / 2, mip.height / 2, 0) & ~size_t(255));
            }
        }
        return textureHash(std::span(data).first(used));
    }
    bool changed(const ResourceDesc& desc, const TextureLayout& layout, uint64_t address,
                 std::vector<uint8_t>& snapshot, bool notified = false) {
        // XG can update a block between every sampled page. Check its journal
        // before any sampling or size shortcut, including the first load.
        residentBytes = layout.size;
        bool whole = textureWrittenSince(cursor, address, layout.size) || notified ||
                     layout.size <= 65536 ||
                     ((partial || desc.format == 65) && layout.size <= 4u * 1024 * 1024);
        bool same = loaded && !whole && samples == sample(desc, layout, address);
        if (same && ++skipped < (8u << backoff)) {
            return false;
        }
        skipped = 0;
        snapshot.resize(layout.size);
        sparse = !read(address, snapshot, sparse);
        auto hash = textureHash(snapshot);
        if (loaded && full == hash) {
            backoff = std::min(backoff + 1, 5u);
            return false;
        }
        samples = sample(desc, layout, address, snapshot);
        full = hash;
        backoff = 0;
        loaded = true;
        partial |= same;
        return true;
    }
};
// textures.rs::Budget counts physical allocations, not descriptor views.
// A command and its parent share one charge until the GPU retires it, even
// when a new placement replaces the parent while the command is executing.
struct TextureCharge {
    std::shared_ptr<std::atomic_uint64_t> live;
    uint64_t bytes;
    std::shared_ptr<Events> events;
    std::unique_ptr<Allocation> token;
    TextureCharge(const std::shared_ptr<std::atomic_uint64_t>& counter, uint64_t size,
                  const std::shared_ptr<Events>& telemetry)
        : live(counter), bytes(size), events(telemetry) {
        if (events && events->enabled()) {
            token = std::make_unique<Allocation>(*events, Owner::target, bytes);
        }
        live->fetch_add(bytes, std::memory_order_relaxed);
    }
    void defer() {
        if (token) {
            token->defer();
        }
    }
    ~TextureCharge() {
        live->fetch_sub(bytes, std::memory_order_relaxed);
    }
};
struct Payload {
    uint32_t stride = 0;
    std::vector<IndirectArgument> arguments;
    QueryDesc queryDesc{};
    std::shared_ptr<Pipeline> program;
    std::shared_ptr<PipelineJob> compilation;
    std::atomic_flag reportedRefusal{};
    std::vector<uint8_t> blob;
    std::unique_ptr<RootSignature> reader;
    std::shared_ptr<GraphicsObject> parentHeap;
    uint64_t bufferOffset = 0;
    uint64_t freeHook = 0, attributes = 0;
    std::unique_ptr<Allocation> allocation;
    ResourceDesc resource{};
    HeapDesc heap{};
    id<MTLTexture> texture = nil;
    std::map<std::array<unsigned, 4>, id<MTLTexture>> targetViews;
    std::map<std::array<NSUInteger, 7>, id<MTLTexture>> imageViews;
    std::shared_ptr<TextureCharge> textureBytes, twinBytes;
    std::shared_ptr<DepthTwin> twin;
    void forgetTwin() {
        if (twinBytes) {
            twinBytes->defer();
            twinBytes.reset();
        }
        twin.reset();
    }
    uint64_t used = 0, heapRead = 0;
    bool everUnordered = false;
    std::atomic_bool gpuOwned = false;
    TextureProbe probe;
    bool sampledPlacement = false;
    unsigned droppedLevels = 0;
    DescriptorDesc descriptors{};
    uint64_t address = 0;
    id<MTLBuffer> buffer = nil;

    GraphicsDevice* device = nullptr;
    std::shared_ptr<GraphicsObject> allocator, pipeline;
    uint64_t generation = 0, allocationCallback = 0;
    bool closed = false, invalidCommands = false;
    std::vector<std::unique_ptr<void, UploadBlocks::Return>> uploads;
    std::mutex lock;
    std::map<Iid, std::vector<uint8_t>> metadata;
    std::u16string name;
    QueueDesc desc{};
    id<MTLCommandQueue> queue = nil;
    id<MTLSharedEvent> event = nil;
    std::multimap<uint64_t, uint64_t> waits;
    std::condition_variable_any reached;
};
// The guest receives a pointer to the ABI base. Private host data precedes
// it; only command lists need space for inline command recording after it.
struct Record : Payload, GraphicsObject {};
Payload& GraphicsObject::data() {
    return static_cast<Record&>(*this);
}
// The pipeline's packet starts at guest byte 16, including the two words
// already reserved by GraphicsObject::value. The guest copies all eight.
struct PipelineRecord : Record {
    std::array<uint32_t, 6> tail{};
};
static_assert(sizeof(PipelineRecord) == sizeof(Payload) + 0x30);
struct ListBytes {
    uint64_t put[5];
    uint32_t reserved[64], cpu, graphics[128], compute[128], shadow[8], extended[256];
};
struct Argument {
    bool table = false, constantBuffer = false;
    uint64_t address = 0;
    std::vector<uint32_t> values;
};
struct StageArguments {
    std::shared_ptr<GraphicsObject> root;
    std::vector<Argument> args;
};
using Viewport = std::array<float, 6>;
struct BufferView {
    uint64_t address = 0;
    uint32_t size = 0, layout = 0;
};
struct Bindings {
    uint32_t rate = 0, depthOrder = 0;
    std::array<uint32_t, 2> combiners{};
    std::array<float, 2> bounds{0, 1};
    uint32_t topology = 0, stencil = 0;
    std::array<float, 4> factor{1, 1, 1, 1};
    std::vector<Viewport> viewports;
    std::vector<TargetRect> scissors;
    BufferView index;
    std::array<BufferView, 32> vertex;

    std::array<std::shared_ptr<GraphicsObject>, 2> heaps;
    StageArguments stages[2];
    std::array<Attachment, 8> colors{};
    Attachment depth;
    uint64_t sampleMask = UINT64_MAX;
};
struct IndirectRecords {
    std::shared_ptr<GraphicsObject> args, counter;
    uint64_t offset = 0, countOffset = 0;
    unsigned stride = 0, limit = 0, words = 0;
};
struct ShaderWork {
    enum Kind { draw, indexed, dispatch, mesh } kind;
    std::array<uint32_t, 5> args;
    std::shared_ptr<GraphicsObject> pipeline;
    Bindings bindings;
    std::array<uint32_t, 128> inlineRoot;
    IndirectRecords records;
};
// signature.rs::command. Flags after a plain dispatch are padding. For
// DISPATCH_L2, only USE_THREAD_DIMENSIONS changes the record's interpretation.
struct IndirectCommand {
    ShaderWork::Kind kind;
    unsigned words;
    static constexpr std::optional<IndirectCommand> decode(uint32_t stride,
                                                           std::span<const IndirectArgument> args) {
        if (args.size() != 1) {
            return {};
        }
        auto& arg = args.front();
        IndirectCommand result{ShaderWork::dispatch, 3};
        switch (arg[0]) {
        case 0:
            result = {ShaderWork::draw, 4};
            break;
        case 1:
            result = {ShaderWork::indexed, 5};
            break;
        case 2:
            break;
        case 10:
            result.kind = ShaderWork::mesh;
            break;
        case 105:
            if (arg[1] & 0x20) {
                return {};
            }
            break;
        default:
            return {};
        }
        return stride >= result.words * 4 ? std::optional(result) : std::nullopt;
    }
};
static_assert(IndirectCommand::decode(16, std::array<IndirectArgument, 1>{{{0, 1, 8, 0}}})->kind ==
              ShaderWork::draw);
static_assert(IndirectCommand::decode(20, std::array<IndirectArgument, 1>{{{1}}})->kind ==
              ShaderWork::indexed);
static_assert(IndirectCommand::decode(12, std::array<IndirectArgument, 1>{{{2, 0x20}}})->kind ==
              ShaderWork::dispatch);
static_assert(IndirectCommand::decode(12, std::array<IndirectArgument, 1>{{{10}}})->kind ==
              ShaderWork::mesh);
static_assert(IndirectCommand::decode(12, std::array<IndirectArgument, 1>{{{105, 0xc80}}})->kind ==
              ShaderWork::dispatch);
static_assert(!IndirectCommand::decode(12, std::array<IndirectArgument, 1>{{{105, 0x8020}}}));
static_assert(!IndirectCommand::decode(16, std::array<IndirectArgument, 1>{{{1}}}));
static_assert(!IndirectCommand::decode(24, std::array<IndirectArgument, 2>{{{5}, {0}}}));
static_assert(!IndirectCommand::decode(16, {}));
struct QueryWrite {
    std::shared_ptr<GraphicsObject> destination;
    uint64_t offset, length;
    uint32_t type;
};
struct MemoryCopy {
    uint64_t dest, source;
    uint32_t bytes;
};
struct BufferCopy {
    std::shared_ptr<GraphicsObject> dest, source;
    uint64_t to, from, bytes;
};
struct BufferFill {
    std::shared_ptr<GraphicsObject> dest;
    uint64_t offset, length;
    uint8_t byte;
};
using Operation = std::variant<Barrier, BufferFill, QueryWrite, MemoryPoint, MemoryCopy, BufferCopy,
                               ClearTarget, TextureCopy, ShaderWork>;
// One failure record per Metal submission, including every skipped pass and
// the first reason. Never report earlier refusals as committed on abandonment.
struct SubmitFailure {
    bool committed = false;
    std::vector<size_t> refused;
    std::string error;
    static SubmitFailure uncommitted(std::string why) {
        return {false, {}, std::move(why)};
    }
    void refuse(size_t pass, const char* reason) {
        if (refused.empty()) {
            error = reason;
        }
        refused.push_back(pass);
    }
    std::string message() const {
        if (!committed) {
            return "nothing was committed: " + error;
        }
        std::string list;
        for (auto index : refused) {
            if (!list.empty()) {
                list += ", ";
            }
            list += std::to_string(index);
        }
        return std::format("passes [{}] were refused: {}", list, error);
    }
    void report() const {
        std::fprintf(stderr, "Metal submission: %s\n", message().c_str());
    }
};
struct ListRecord : Record {

    ListBytes commands{};
    Bindings bindings;
    std::vector<Operation> operations;
};
static_assert(offsetof(GraphicsObject, value) == 16 && sizeof(GraphicsObject) == 24);
static_assert(offsetof(ListBytes, shadow) + sizeof(GraphicsObject) == 0x544);
static_assert(sizeof(Record) == sizeof(Payload) + sizeof(GraphicsObject));
class GraphicsDevice {
    using Object = GraphicsObject;
    Host& host_;
    std::mutex lock_;
    std::array<uint64_t, 160> methods_{};
    std::array<uint64_t, 36> queues_{}, newQueues_{};
    std::array<uint64_t, 24> fences_{};
    std::array<uint64_t, 24> descriptors_{};
    std::array<uint64_t, 32> resources_{};
    std::array<uint64_t, 24> heaps_{};
    std::array<uint64_t, 24> roots_{};
    std::array<uint64_t, 8> blobs_{};
    std::array<uint64_t, 4> readers_{};
    std::array<uint64_t, 24> pipelines_{};
    std::array<uint64_t, 24> queries_{};
    std::array<uint64_t, 24> signatures_{};
    Record root_;
    std::array<uint64_t, 24> allocators_{};
    std::array<uint64_t, 160> lists_{}, newLists_{};
    id<MTLDevice> metal_ = nil;
    std::atomic_bool newer_ = false, removed_ = false;
    std::shared_ptr<Events> events_;
    std::shared_ptr<UploadBlocks> uploadBlocks_ = std::make_shared<UploadBlocks>();
    std::shared_ptr<PresentPlanes> presenter_ = std::make_shared<PresentPlanes>();
    std::atomic_bool initial_ = true;
    std::stop_source shutdown_;
    std::unordered_map<Object*, std::shared_ptr<Object>> objects_;
    dispatch_group_t callbacks_ = dispatch_group_create();
    PipelineCompiler compiler_;
    // Compare the guest's command stream with Metal encoding. A list can
    // legally be reset before submission or executed more than once.
    struct WorkCounts {
        std::atomic_uint64_t draws{}, mesh{}, indirect{}, dispatches{};
        void add(const ShaderWork& work) {
            if (work.kind == ShaderWork::dispatch) {
                dispatches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            draws.fetch_add(1, std::memory_order_relaxed);
            if (work.kind == ShaderWork::mesh) {
                mesh.fetch_add(1, std::memory_order_relaxed);
            }
            if (work.records.args) {
                indirect.fetch_add(1, std::memory_order_relaxed);
            }
        }
        void report(uint64_t frame, const char* stage) const {
            std::fprintf(stderr,
                         "native draws frame=%llu stage=%s draws=%llu mesh=%llu indirect=%llu "
                         "dispatches=%llu\n",
                         frame, stage, draws.load(), mesh.load(), indirect.load(),
                         dispatches.load());
        }
    } recorded_, encoded_, refused_, deferred_;
    // Metal encoders that the recorded work needed.
    struct EncoderCounts {
        std::atomic_uint64_t passes{}, compute{};
    } planned_;
    std::atomic_flag capturedBatch_;
    // A boot probe needs to distinguish an empty guest stream from missing
    // Metal commands without enabling plane readbacks on every probe.
    bool inspectWork_ =
        std::getenv("MARTINI_INSPECT_PLANES") || std::getenv("MARTINI_FAILED_BATCH");
    void inspectWork(uint64_t frame) const {
        if (inspectWork_ && host_.diagnostic() && frame % 64 == 0) {
            recorded_.report(frame, "recorded");
            encoded_.report(frame, "encoded");
            refused_.report(frame, "refused");
            deferred_.report(frame, "deferred");
            std::fprintf(stderr, "Metal encoders frame=%llu render=%llu compute=%llu\n", frame,
                         planned_.passes.load(), planned_.compute.load());
        }
    }
    std::atomic_uint64_t command_{0}, frame_{0}, draws_{0}, presents_{0};
    static GraphicsDevice& current() {
        return *ThreadEnvironment::currentHost().graphics_;
    }
    static uint32_t retain(Object* obj) {
        return obj == &obj->data().device->root_ ? 1 : ++obj->refs;
    }
    static uint32_t release(Object* obj) {
        auto& self = *obj->data().device;
        if (obj == &self.root_) {
            return 1;
        }
        auto remaining = --obj->refs;
        if (!remaining) {
            if (obj->methods == self.resources_.data()) {
                self.views_.erase(reinterpret_cast<uint64_t>(obj));
            }
            // A guest deallocator can reenter this device.
            auto& data = obj->data();
            if (data.freeHook) {
                data.buffer = nil;
                self.host_.invokeAddress(data.freeHook, std::array{data.address, data.attributes});
            }
            std::scoped_lock guard(self.lock_);
            self.forgetDescriptors(obj);
            self.forgetTexture(obj);
            self.objects_.erase(obj);
        }
        return remaining;
    }
    std::shared_ptr<Object> keep(Object* obj) {
        std::scoped_lock guard(lock_);
        auto it = objects_.find(obj);
        return it == objects_.end() ? nullptr : it->second;
    }
    uint32_t expose(std::shared_ptr<Object> obj, uint64_t* methods, Object** out) {
        obj->methods = methods;
        obj->data().device = this;
        std::scoped_lock guard(lock_);
        *out = obj.get();
        if (methods == resources_.data() && obj->data().resource.dimension > 1) {
            texturesAt_[obj->data().address].push_back(*out);
        }
        objects_.emplace(*out, std::move(obj));
        return 0;
    }
    static bool supports(Object* obj, const Iid* iid) {
        auto& self = *obj->data().device;
        if (obj == &self.root_) {
            return accepts(iid, deviceIds);
        }
        if (obj->methods == self.roots_.data()) {
            return accepts(iid, rootIds) || accepts(iid, std::span(pageableIds).subspan(1));
        }
        if (obj->methods == self.blobs_.data()) {
            return accepts(iid, blobIds);
        }
        if (obj->methods == self.readers_.data()) {
            return accepts(iid, readerIds);
        }
        if (obj->methods == self.lists_.data() || obj->methods == self.newLists_.data()) {
            return accepts(iid, listIds) || accepts(iid, std::span(pageableIds).subspan(1));
        }
        return accepts(iid, pageableIds) || accepts(iid, self.pageableInterfaces(obj));
    }
    std::span<const Iid> pageableInterfaces(Object* obj) const {
        if (obj->methods == descriptors_.data()) {
            return descriptorIds;
        }
        if (obj->methods == resources_.data()) {
            return resourceIds;
        }
        if (obj->methods == heaps_.data()) {
            return heapIds;
        }
        if (obj->methods == allocators_.data()) {
            return allocatorIds;
        }
        if (obj->methods == fences_.data()) {
            return fenceIds;
        }
        if (obj->methods == pipelines_.data()) {
            return pipelineIds;
        }
        if (obj->methods == queries_.data()) {
            return queryIds;
        }
        if (obj->methods == signatures_.data()) {
            return signatureIds;
        }
        return queueIds;
    }
    static uint32_t query(Object* obj, const Iid* iid, Object** out) {
        if (!out) {
            return 0x80004003; // E_POINTER
        }
        if (!iid || !supports(obj, iid)) {
            *out = nullptr;
            return noInterface;
        }
        retain(obj);
        *out = obj;
        return 0;
    }
    static uint32_t parent(Object* obj, const Iid* iid, Object** out) {
        return query(&obj->data().device->root_, iid, out);
    }
    static uint32_t create(uint64_t, const uint32_t* params, const Iid* iid, Object** out) {
        if (!params || !iid) {
            return invalid;
        }
        if (!accepts(iid, deviceIds)) {
            return noInterface;
        }
        if (!out) {
            return 1;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        if (!self.metal_) {
            self.metal_ = MTLCreateSystemDefaultDevice();
            if (self.metal_) {
                self.compiler_.open(self.metal_, self.events_, self.host_.diagnostic());
            }
        }
        if (!self.metal_) {
            return fail;
        }
        self.newer_ = *iid == deviceIds[9];
        *out = &self.root_;
        if (self.host_.diagnostic()) {
            std::fprintf(stderr, "Metal guest device (new queue layout=%u)\n",
                         unsigned(self.newer_.load()));
        }
        return 0;
    }
    static uint32_t featureLevels(uint32_t* words) {
        uint64_t address = uint64_t(words[2]) | (uint64_t(words[3]) << 32);
        if (!address || words[0] > 65536) {
            return invalid;
        }
        std::optional<uint32_t> highest;
        for (uint32_t i = 0; i < words[0]; ++i) {
            uint32_t level = 0;
            if (!readGuest(address + 4 * i, level)) {
                return invalid;
            }
            if (level <= 0xc200) {
                highest = std::max(highest.value_or(0), level);
            }
        }
        if (!highest) {
            return 0x887a0004;
        }
        words[4] = *highest;
        return 0;
    }
    static uint32_t featureSupport(Object*, uint32_t feature, void* data, uint32_t size) {
        // Series S guest capabilities, not measurements of the host Metal device.
        static constexpr unsigned sizes[] = {64, 16, 24, 12, 16, 0, 0, 4, 24};
        unsigned expected = feature < std::size(sizes) ? sizes[feature] : feature == 23 ? 12 : 0;
        if (!expected) {
            return 0x80004001;
        }
        if (!data || size != expected) {
            return invalid;
        }
        std::array<uint32_t, 16> fields{};
        std::memcpy(fields.data(), data, size);
        auto status = featureFields(feature, fields);
        if (!status) {
            std::memcpy(data, fields.data(), size);
        }
        return status;
    }
    static uint32_t featureFields(uint32_t feature, std::array<uint32_t, 16>& fields) {
        switch (feature) {
        case 0:
            fields = {1, 1, 2, 3, 3, 1, 1, 1, 3, 40, 0, 0, 0, 0, 1, 2};
            break;
        case 1:
            if (fields[0]) {
                return invalid;
            }
            fields = {0, 0, 1, 1};
            break;
        case 2:
            return featureLevels(fields.data());
        case 3:
            fields[1] = 0x7fffffff;
            fields[2] = 0xffff;
            break;
        case 4:
            fields[3] = std::has_single_bit(fields[1]) && fields[1] <= 8;
            break;
        case 7:
            fields[0] = std::min(fields[0], 0x66u);
            break;
        case 8:
            fields = {1, 32, 64, 20 * 64, 1, 1};
            break;
        case 23:
            fields = {0, 0, 1};
            break;
        default:
            return invalid;
        }
        return 0;
    }
    static uint32_t makeQueue(Object* device, const QueueDesc* desc, const Iid* iid, Object** out) {
        if (!out || !desc || !iid) {
            return invalid;
        }
        if (!(accepts(iid, queueIds) || accepts(iid, pageableIds))) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto queue = std::make_shared<Record>();
        queue->value = desc->kind;
        queue->data().desc = *desc;
        queue->data().queue = [self.metal_ newCommandQueue];
        if (!queue->data().queue) {
            return fail;
        }
        auto& methods = self.newer_ ? self.newQueues_ : self.queues_;
        return self.expose(std::move(queue), methods.data(), out);
    }
    static uint32_t makeQueueX(Object* device, const QueueDesc* desc, const Iid* iid,
                               Object** out) {
        if (!desc) {
            return invalid;
        }
        QueueDesc copy{desc->kind, 0, desc->priority, 1};
        return makeQueue(device, &copy, iid, out);
    }
    static uint32_t makeFence(Object* device, uint64_t value, uint32_t flags, const Iid* iid,
                              Object** out) {
        if (!out || !iid) {
            return invalid;
        }
        if (!(accepts(iid, fenceIds) || accepts(iid, pageableIds))) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto fence = std::make_shared<Record>();
        fence->value = value;
        fence->data().desc.flags = flags;
        fence->data().event = [self.metal_ newSharedEvent];
        if (!fence->data().event) {
            return fail;
        }
        fence->data().event.signaledValue = value;
        return self.expose(std::move(fence), self.fences_.data(), out);
    }
    static void publish(Object* obj, uint64_t value) {
        std::unique_lock lock(obj->data().lock);
        obj->value.store(value, std::memory_order_release);
        while (!obj->data().waits.empty() && obj->data().waits.begin()->first <= value) {
            obj->data().device->host_.signalFileEvent(obj->data().waits.begin()->second);
            obj->data().waits.erase(obj->data().waits.begin());
        }
        lock.unlock();
        obj->data().reached.notify_all();
    }
    static uint32_t signal(Object* obj, uint64_t value) {
        obj->data().event.signaledValue = value;
        publish(obj, value);
        return 0;
    }
    static uint32_t arm(Object* obj, uint64_t value, uint64_t handle) {
        auto& self = *obj->data().device;
        std::unique_lock lock(obj->data().lock);
        if (!handle) {
            Interval interval(self.events_.get(), Stage::wait, self.frame_.load());
            obj->data().reached.wait(lock, self.shutdown_.get_token(), [&] {
                return obj->value.load() >= value || self.removed_.load();
            });
            return self.removed_ || self.shutdown_.stop_requested() ? removed : 0;
        }
        if (obj->value >= value) {
            return self.host_.signalFileEvent(handle) ? 0 : invalid;
        }
        obj->data().waits.emplace(value, handle);
        return 0;
    }
    void track(id<MTLCommandBuffer> command, uint64_t frame) {
        if (events_) {
            trackCompletion(events_, command, nil, frame, callbacks_, ++command_, false);
        }
    }
    id<MTLCommandBuffer> guestCommand(id<MTLCommandQueue> queue) const {
        if (!inspectWork_ || !host_.diagnostic()) {
            return [queue commandBuffer];
        }
        auto desc = [MTLCommandBufferDescriptor new];
        desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
        return [queue commandBufferWithDescriptor:desc];
    }
    void labelWork(id<MTLCommandEncoder> encoder, const Pipeline& pipeline) const {
        if (!inspectWork_ || !host_.diagnostic()) {
            return;
        }
        auto label = [NSMutableString stringWithString:pipeline.compute ? @"compute" : @"render"];
        for (auto& part : pipeline.shaders) {
            if (part && part->container.size() >= 12) {
                uint64_t key;
                std::memcpy(&key, part->container.data() + 4, sizeof(key));
                [label appendFormat:@" %016llx/%zu", key, part->container.size()];
            }
        }
        encoder.label = label;
    }
    static void encoderErrors(NSError* error) {
        for (id<MTLCommandBufferEncoderInfo> item in error
                 .userInfo[MTLCommandBufferEncoderInfoErrorKey]) {
            if (item.errorState == MTLCommandEncoderErrorStateFaulted ||
                item.errorState == MTLCommandEncoderErrorStateAffected) {
                std::fprintf(stderr, "Metal encoder state=%ld %s\n", long(item.errorState),
                             item.label.UTF8String ?: "unlabeled");
            }
        }
    }
    void commandFailed(id<MTLCommandBuffer> work) {
        if (removed_.exchange(true)) {
            return;
        }
        if (host_.diagnostic()) {
            auto error = work.error;
            encoderErrors(error);
            std::fprintf(stderr, "Metal guest command failed %s status=%lu error=%ld %.240s\n",
                         work.label.UTF8String ?: "unlabeled", (unsigned long)work.status,
                         (long)error.code,
                         error.localizedDescription.UTF8String ?: "queue dependency");
        }
        // Blocking CPU fence waits must also wake if a different command
        // buffer fails before the signal can reach the GPU.
        shutdown_.request_stop();
        compiler_.interrupt();
    }
    static uint32_t queueEvent(Object* queue, Object* obj, uint64_t value, bool write) {
        auto& self = *queue->data().device;
        auto fence = self.keep(obj);
        if (!fence || !fence->data().event) {
            return invalid;
        }
        @autoreleasepool {
            std::scoped_lock lock(queue->data().lock);
            auto command = [queue->data().queue commandBuffer];
            if (!command) {
                return fail;
            }
            if (write) {
                [command encodeSignalEvent:fence->data().event value:value];
            }
            self.track(command, self.frame_.load());
            auto callbacks = self.callbacks_;
            dispatch_group_enter(callbacks);
            [command addCompletedHandler:^(id<MTLCommandBuffer> work) {
                if (work.status != MTLCommandBufferStatusCompleted) {
                    fence->data().device->commandFailed(work);
                    fence->data().reached.notify_all();
                } else if (write) {
                    publish(fence.get(), value);
                }
                dispatch_group_leave(callbacks);
            }];
            if (write) {
                self.dependencies_.signal(command);
            } else {
                self.dependencies_.wait(command, fence->data().event, value);
            }
        }
        return 0;
    }
    static uint32_t getData(Object* obj, const Iid* key, uint32_t* size, void* data) {
        if (!key || !size) {
            return invalid;
        }
        std::scoped_lock guard(obj->data().lock);
        auto it = obj->data().metadata.find(*key);
        if (it == obj->data().metadata.end()) {
            *size = 0;
            return 0x887a0002;
        }
        auto count = std::exchange(*size, uint32_t(it->second.size()));
        if (data && count < *size) {
            return 0x887a0003;
        }
        if (data && *size) {
            std::memcpy(data, it->second.data(), *size);
        }
        return 0;
    }
    static uint32_t setData(Object* obj, const Iid* key, uint32_t size, const uint8_t* data) {
        if (!key) {
            return invalid;
        }
        std::scoped_lock guard(obj->data().lock);
        if (!data) {
            obj->data().metadata.erase(*key);
        } else {
            obj->data().metadata[*key].assign(data, data + size);
        }
        return 0;
    }
    static uint32_t setName(Object* obj, const char16_t* name) {
        std::scoped_lock guard(obj->data().lock);
        obj->data().name = name ? name : u"";
        if (obj->data().queue) {
            obj->data().queue.label = [NSString
                stringWithCharacters:reinterpret_cast<const unichar*>(obj->data().name.data())
                              length:obj->data().name.size()];
        }
        return 0;
    }
    // Win64 ABI places the hidden return buffer before the device pointer.
    static HeapProperties* heapProperties(HeapProperties* out, Object*, uint32_t nodes,
                                          uint32_t kind) {
        nodes = std::max(1u, nodes);
        uint32_t pages = kind == 1 ? 1 : (kind == 2 || kind == 3 ? 3 : 0);
        if (out) {
            *out = {4, pages, pages ? 1u : 0u, nodes, nodes};
        }
        return out;
    }
    static uint32_t makeAllocator(Object* device, uint32_t kind, const Iid* iid, Object** out) {
        if (!out || !iid) {
            return invalid;
        }
        if (!(accepts(iid, allocatorIds) || accepts(iid, pageableIds))) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->value = kind;
        return self.expose(std::move(obj), self.allocators_.data(), out);
    }
    static uint32_t allocatorReset(Object* obj) {
        auto& p = obj->data();
        std::scoped_lock guard(p.lock);
        p.uploads.clear();
        ++p.generation;
        return 0;
    }
    static void sync(Object* list, uint32_t flags, uint32_t control, uint64_t address,
                     uint64_t size) {
        auto& p = list->data();
        std::scoped_lock guard(p.lock);
        recording(list).operations.emplace_back(Barrier{flags, control, address, size});
    }
    static uint32_t reset(Object* list, Object* allocator, Object* pipeline) {
        auto& p = list->data();
        auto& self = *p.device;
        auto a = self.keep(allocator);
        auto state = self.keep(pipeline);
        if (!a || a->methods != self.allocators_.data() || (pipeline && !state)) {
            return invalid;
        }
        std::scoped_lock guard(p.lock);
        p.allocator = std::move(a);
        p.pipeline = std::move(state);
        recording(list).operations.clear();
        static_cast<ListRecord*>(list)->bindings = {};
        p.invalidCommands = false;
        p.closed = false;
        ++p.generation;
        return 0;
    }
    static uint32_t makeList(Object* device, uint32_t, uint32_t kind, Object* allocator,
                             Object* pipeline, const Iid* iid, Object** out) {
        if (!out || !iid || !allocator) {
            return invalid;
        }
        if (!(accepts(iid, listIds) || accepts(iid, std::span(pageableIds).subspan(1)))) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<ListRecord>();
        obj->value = kind;
        obj->device = &self;
        if (auto status = reset(obj.get(), allocator, pipeline)) {
            return status;
        }
        auto& methods = self.newer_ ? self.newLists_ : self.lists_;
        return self.expose(std::move(obj), methods.data(), out);
    }
    static uint32_t makeListX(Object* device, const uint32_t* desc, Object* allocator,
                              Object* pipeline, const Iid* iid, Object** out) {
        if (!desc) {
            return invalid;
        }
        return makeList(device, desc[2], desc[0], allocator, pipeline, iid, out);
    }
    static void* allocateUpload(Object* list, size_t length, size_t alignment) {
        auto& p = list->data();
        auto& self = *p.device;
        std::scoped_lock listLock(p.lock);
        auto& owner = p.allocator->data();
        Interval interval(self.events_.get(), Stage::upload, self.frame_.load());
        auto create = [&](size_t bytes, size_t align) {
            return self.trackBuffer(
                allocateBuffer(self.metal_, self.events_, Owner::upload, bytes, align));
        };
        auto* address = self.uploadBlocks_->take(length, alignment, create);
        if (!address) {
            return nullptr;
        }
        {
            std::scoped_lock guard(owner.lock);
            owner.uploads.emplace_back(address, UploadBlocks::Return{self.uploadBlocks_});
        }
        if (self.events_) {
            self.events_->upload(length);
        }
        return address;
    }
    static void setHeaps(Object* list, uint32_t count, Object* const* objects) {
        auto& payload = list->data();
        std::scoped_lock lock(payload.lock);
        if (count > 2 || (count && !objects)) {
            payload.invalidCommands = true;
            return;
        }
        static_cast<ListRecord*>(list)->bindings.heaps = {};
        for (unsigned i = 0; i < count; ++i) {
            auto heap = payload.device->keep(objects[i]);
            if (!heap || heap->methods != payload.device->descriptors_.data() ||
                heap->data().descriptors.kind > 1) {
                payload.invalidCommands = true;
                return;
            }
            auto kind = heap->data().descriptors.kind;
            static_cast<ListRecord*>(list)->bindings.heaps[kind] = std::move(heap);
        }
    }
    template <bool Compute> static void signature(Object* list, Object* root) {
        auto& p = list->data();
        auto obj = p.device->keep(root);
        std::scoped_lock lock(p.lock);
        auto& stage = static_cast<ListRecord*>(list)->bindings.stages[Compute];
        if (root && (!obj || obj->methods != p.device->roots_.data())) {
            p.invalidCommands = true;
            return;
        }
        if (stage.root != obj) {
            stage.args.clear();
            stage.root = std::move(obj);
        }
    }
    template <bool Compute, bool Table, bool Constant = false>
    static void bindAddress(Object* list, uint32_t slot, uint64_t address) {
        auto& p = list->data();
        std::scoped_lock lock(p.lock);
        auto& args = static_cast<ListRecord*>(list)->bindings.stages[Compute].args;
        if (slot >= 128) {
            p.invalidCommands = true;
            return;
        }
        if (args.size() <= slot) {
            args.resize(slot + 1);
        }
        args[slot] = {Table, Constant, address, {}};
    }
    template <bool Compute>
    static void constants(Object* list, uint32_t slot, uint32_t count, const uint32_t* values,
                          uint32_t offset) {
        auto& p = list->data();
        std::scoped_lock lock(p.lock);
        auto& args = static_cast<ListRecord*>(list)->bindings.stages[Compute].args;
        if (slot >= 128 || count > 128 || offset > 128 - count || (count && !values)) {
            p.invalidCommands = true;
            return;
        }
        if (args.size() <= slot) {
            args.resize(slot + 1);
        }
        auto& arg = args[slot];
        arg.table = arg.constantBuffer = false;
        arg.address = 0;
        if (arg.values.size() < offset + count) {
            arg.values.resize(offset + count);
        }
        if (count) {
            std::copy_n(values, count, arg.values.begin() + offset);
        }
    }
    template <bool Compute> void rootMethods(std::span<uint64_t> slots) {
        constexpr size_t n = Compute ? 0 : 1;
        slots[33 + n] = host_.method("ii>v", signature<Compute>);
        slots[35 + n] = host_.method("iwi>v", bindAddress<Compute, true>);
        slots[37 + n] = host_.method(
            "iwww>v", +[](Object* list, uint32_t slot, uint32_t value, uint32_t offset) {
                constants<Compute>(list, slot, 1, &value, offset);
            });
        slots[39 + n] = host_.method("iwwiw>v", constants<Compute>);
        slots[41 + n] = host_.method("iwi>v", bindAddress<Compute, false, true>);
        slots[43 + n] = slots[45 + n] = host_.method("iwi>v", bindAddress<Compute, false>);
    }
    static ListRecord& recording(Object* list) {
        return *static_cast<ListRecord*>(list);
    }
    static void append(Object* list, Operation op) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (p.closed) {
            p.invalidCommands = true;
            return;
        }
        p.operations.push_back(std::move(op));
    }
    void memoryMethods(std::span<uint64_t> slots, size_t n) {
        slots[n + 69] = host_.method(
            "iiwww>v", +[](Object* l, uint64_t a, uint32_t v, uint32_t, uint32_t) {
                append(l, MemoryPoint{MemoryPoint::write, 4, a, v});
            });
        slots[n + 70] = host_.method(
            "iiiww>v", +[](Object* l, uint64_t a, uint64_t v, uint32_t, uint32_t f) {
                auto op = f == 1   ? MemoryPoint::gpuTime
                          : f == 2 ? MemoryPoint::systemTime
                                   : MemoryPoint::write;
                append(l, MemoryPoint{op, 8, a, v});
            });
        slots[n + 71] = host_.method(
            "iiwwww>v",
            +[](Object* l, uint64_t a, uint32_t what, uint32_t v, uint32_t mask, uint32_t) {
                append(l, MemoryPoint{MemoryPoint::compare, 4, a, v, mask, what});
            });
        slots[n + 72] = host_.method(
            "iiwiw>v", +[](Object* l, uint64_t a, uint32_t what, uint64_t v, uint32_t) {
                append(l, MemoryPoint{MemoryPoint::compare, 8, a, v, UINT64_MAX, what});
            });
    }
    static void copyRegion(Object* list, Object* dest, uint64_t to, Object* src, uint64_t from,
                           uint64_t length) {
        auto& self = *list->data().device;
        auto d = self.keep(dest), s = self.keep(src);
        if (!d || !s || !validRange(d->data(), to, length) ||
            !validRange(s->data(), from, length)) {
            auto& p = list->data();
            std::scoped_lock lock(p.lock);
            p.invalidCommands = true;
            return;
        }
        if (length) {
            append(list, BufferCopy{d, s, to, from, length});
        }
    }
    static bool validRange(Payload& p, uint64_t offset, uint64_t bytes) {
        return p.resource.dimension == 1 && offset <= p.resource.width &&
               bytes <= p.resource.width - offset;
    }
    static bool endpoint(CopyEndpoint& point, GraphicsDevice& device,
                         const CopyLocation* location) {
        if (!location) {
            return false;
        }
        point.resource = device.keep(location->resource);
        return point.resource && point.resource->methods == device.resources_.data() &&
               point.describe(*location, point.resource->data().resource);
    }
    static void copyTexture(Object* list, const CopyLocation* d, uint32_t x, uint32_t y, uint32_t z,
                            const CopyLocation* s, const uint32_t* box) {
        auto& self = *list->data().device;
        TextureCopy copy;
        copy.dest.origin = {x, y, z};
        if (!endpoint(copy.source, self, s) || !endpoint(copy.dest, self, d) || !copy.region(box)) {
            return invalidate(list);
        }
        append(list, std::move(copy));
    }
    // native/glue.rs::resolve selects the intersection of the two mip extents.
    static void resolve(Object* list, Object* dst, uint32_t dsub, Object* src, uint32_t ssub,
                        uint32_t) {
        auto& self = *list->data().device;
        CopyLocation d{dst, 0, {dsub}}, s{src, 0, {ssub}};
        TextureCopy copy;
        if (!endpoint(copy.source, self, &s) || !endpoint(copy.dest, self, &d)) {
            return invalidate(list);
        }
        auto& a = copy.source.footprint;
        auto& b = copy.dest.footprint;
        uint32_t box[] = {0,
                          0,
                          0,
                          std::min(a.width, b.width),
                          std::min(a.height, b.height),
                          std::min(a.depth, b.depth)};
        if (!copy.region(box)) {
            return invalidate(list);
        }
        append(list, std::move(copy));
    }
    static void copyTextureX(Object* list, const CopyLocation* d, uint32_t x, uint32_t y,
                             uint32_t z, const CopyLocation* s, const uint32_t* box, uint32_t) {
        copyTexture(list, d, x, y, z, s, box);
    }
    static void footprints(Object*, const ResourceDesc* desc, uint32_t first, uint32_t count,
                           uint64_t base, PlacedFootprint* layouts, uint32_t* rows, uint64_t* sizes,
                           uint64_t* total) {
        copyableFootprints(desc, first, count, base, layouts, rows, sizes, total);
    }
    static void copyResource(Object* list, Object* dest, Object* source) {
        auto src = list->data().device->keep(source);
        if (!src || src->data().resource.dimension == 1) {
            return copyRegion(list, dest, 0, source, 0, src ? src->data().resource.width : 0);
        }
        auto dst = list->data().device->keep(dest);
        if (!dst || dst->data().resource.dimension == 1) {
            return invalidate(list);
        }
        auto& from = src->data().resource;
        auto& to = dst->data().resource;
        auto slices = [](const ResourceDesc& d) { return d.dimension == 4 ? 1u : d.depth; };
        auto sm = mipCount(from), dm = mipCount(to);
        for (uint32_t slice = 0; slice < std::min(slices(from), slices(to)); ++slice) {
            for (uint32_t level = 0; level < std::min(sm, dm); ++level) {
                resolve(list, dest, slice * dm + level, source, slice * sm + level, 0);
            }
        }
    }
    static uint32_t barrier(Object* list, uint32_t count, const uint8_t* barriers) {
        if (count && !barriers) {
            return invalid;
        }
        if (count) {
            append(list, Barrier{});
        }
        return 0;
    }
    struct BarrierGroup {
        uint32_t kind, count;
        const void* items;
    };
    struct TextureTransition {
        uint32_t sync[2], access[2], before, after;
        Object* resource;
        uint32_t range[6], flags;
    };
    static_assert(sizeof(BarrierGroup) == 16 && sizeof(TextureTransition) == 64);
    static void invalidateTexture(Object* list, const TextureTransition& t) {
        if (t.before != UINT32_MAX && !(t.flags & 1)) {
            return;
        }
        auto texture = list->data().device->keep(t.resource);
        if (texture) {
            // Recorded lists may be reset, discarded or submitted in another
            // order. Transfer ownership only when this operation executes.
            append(list, Barrier{.discard = std::move(texture)});
        }
    }
    static void enhancedBarrier(Object* list, uint32_t count, const BarrierGroup* groups) {
        if (!count) {
            return;
        }
        // Tracked Metal resources synchronize across encoder boundaries, including aliases.
        append(list, Barrier{});
        if (!groups || count > 65536) {
            return;
        }
        for (const auto& group : std::span(groups, count)) {
            if (group.kind != 1 || !group.items || group.count > 65536) {
                continue;
            }
            auto items = static_cast<const TextureTransition*>(group.items);
            for (const auto& t : std::span(items, group.count)) {
                invalidateTexture(list, t);
            }
        }
    }
    static void invalidate(Object* list) {
        auto& p = list->data();
        std::scoped_lock lock(p.lock);
        p.invalidCommands = true;
    }
    static Attachment target(Object* list, uint64_t slot, bool depth) {
        TargetRecord record{};
        if (!slot) {
            return {};
        }
        std::memcpy(&record, reinterpret_cast<const void*>(slot), sizeof(record));
        if (record.marker != (depth ? 0x56534476u : 0x56545276u)) {
            return {};
        }
        auto& self = *list->data().device;
        Attachment view{self.keep(record.object)};
        if (!view.resource || view.resource->methods != self.resources_.data() ||
            !view.describe(record, view.resource->data().resource)) {
            return {};
        }
        return view;
    }
    static void bindTargets(Object* list, uint32_t count, const uint64_t* slots, uint32_t range,
                            const uint64_t* depth) {
        if ((!slots && count) || count > 8) {
            return invalidate(list);
        }
        std::array<Attachment, 8> colors{};
        for (unsigned i = 0; i < count; ++i) {
            colors[i] = target(list, range ? slots[0] + 128ull * i : slots[i], false);
        }
        auto dsv = target(list, depth ? *depth : 0, true);
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        p.bindings.colors = std::move(colors);
        p.bindings.depth = std::move(dsv);
    }
    static void clear(Object* list, ClearTarget action, uint32_t count, const TargetRect* rects) {
        if (!action.view.resource || count > 65536 || (count && !rects)) {
            return invalidate(list);
        }
        if (count) {
            action.rects.assign(rects, rects + count);
        }
        append(list, std::move(action));
    }
    static void clearColor(Object* list, uint64_t handle, const float* color, uint32_t count,
                           const TargetRect* rects) {
        if (!color) {
            return invalidate(list);
        }
        ClearTarget action;
        action.view = target(list, handle, false);
        std::copy_n(color, 4, action.color.begin());
        clear(list, std::move(action), count, rects);
    }
    static bool isBufferClear(const DescriptorViews::View& view) {
        if (view.kind == DescriptorViews::placedUnordered) {
            return view.words[0] == 1 && view.descriptor()[1] == 1;
        }
        return view.kind == DescriptorViews::unordered && view.described && view.words[1] == 1;
    }
    static void bufferClear(Object* list, const DescriptorViews::View& v, const uint32_t* words,
                            bool fp, uint32_t count) {
        auto& self = *list->data().device;
        BufferFill fill{};
        auto d = v.descriptor();
        uint64_t size;
        if (v.kind == DescriptorViews::placedUnordered) {
            fill.offset = v.placementAddress();
            size = v.words[4] | uint64_t(v.words[5]) << 32;
        } else {
            fill.dest = self.keep(reinterpret_cast<Object*>(v.resource));
            if (!fill.dest || fill.dest->methods != self.resources_.data() ||
                fill.dest->data().resource.dimension != 1) {
                return invalidate(list);
            }
            size = fill.dest->data().resource.width;
        }
        if (count || !bufferFill(fill, d, size, {words[0], words[1], words[2], words[3]}, fp)) {
            return invalidate(list);
        }
        if (fill.length) {
            append(list, std::move(fill));
        }
    }
    static bool bufferFill(BufferFill& fill, const uint32_t* d, uint64_t size,
                           const ClearWords& words, bool fp) {
        auto first = d[2] | uint64_t(d[3]) << 32;
        auto format = d[5] || d[8] & 1 ? 0u : d[0];
        auto stride = d[5] ? d[5] : (format ? copyElement(format).bytes : 4u);
        if (format >= 5 && format <= 8) {
            stride = 12;
        }
        auto value = clearByte(format, words, fp);
        if (!value || !stride || first > size / stride || d[4] > size / stride - first) {
            return false;
        }
        if (fill.offset > UINT64_MAX - first * stride) {
            return false;
        }
        fill.offset += first * stride;
        fill.length = uint64_t(d[4]) * stride;
        fill.byte = *value;
        return fill.dest || fill.length <= UINT32_MAX;
    }
    struct PlaneView {
        unsigned plane, format;
    };
    static std::optional<PlaneView> twinView(MTLPixelFormat storage,
                                             const DescriptorViews::View& v) {
        if (!depthFormat(storage) || !v.described || v.descriptor()[1] != 4) {
            return {};
        }
        static const bool enabled = [] {
            auto setting = std::getenv("BAREMETAL_DEPTH_TWINS");
            return !setting || std::string_view(setting) != "0";
        }();
        auto d = v.descriptor();
        auto mip = d[v.isUav() ? 2 : 4];
        if (!enabled || (mip && v.isUav())) {
            return {};
        }
        auto plane = d[v.isUav() ? 3 : 6];
        if (auto format = DepthTwin::viewFormat(storage, plane, d[0])) {
            return PlaneView{plane, format};
        }
        return {};
    }
    static unsigned clearFormat(ClearTarget& action, const ResourceDesc& desc,
                                const DescriptorViews::View& v) {
        auto storage = pixelFormat(targetStorageFormat(desc));
        auto plane = twinView(storage, v);
        if (!plane) {
            return action.view.format;
        }
        action.twinPlane = plane->plane;
        action.view.count = 1;
        auto physical = DepthTwin::planeFormat(storage, plane->plane);
        // Preserve the console's unorm clear even though this depth value
        // is stored as a float on the host.
        return physical == 41 && pixelFormat(action.view.format) == MTLPixelFormatR16Unorm
                   ? 56
                   : physical;
    }
    template <bool floating>
    static void clearUnordered(Object* list, uint64_t, uint64_t cpu, Object*,
                               const uint32_t* values, uint32_t count, const TargetRect* rects) {
        auto& self = *list->data().device;
        auto v = self.views_.lookup(cpu);
        if (!values || !v) {
            return invalidate(list);
        }
        if (isBufferClear(*v)) {
            return bufferClear(list, *v, values, floating, count);
        }
        try {
            auto obj = self.imageObject(*v, true);
            if (!obj || obj->methods != self.resources_.data()) {
                return invalidate(list);
            }
            ClearTarget action;
            auto& desc = obj->data().resource;
            auto d = v->descriptor();
            action.view = {obj, v->described && d[0] ? d[0] : desc.format, 0, 0, UINT32_MAX};
            if (v->described) {
                action.view.level = d[2];
                if (d[1] == 3 || d[1] == 5 || d[1] == 8) {
                    action.view.first = d[3];
                    action.view.count = d[4];
                }
            }
            if (!action.view.validRange(desc)) {
                return invalidate(list);
            }
            auto color = clearColorBits(clearFormat(action, desc, *v),
                                        {values[0], values[1], values[2], values[3]}, floating);
            if (!color) {
                return invalidate(list);
            }
            action.color = *color;
            clear(list, std::move(action), count, rects);
        } catch (const shader::Error&) {
            invalidate(list);
        }
    }
    static void clearDepth(Object* list, uint64_t handle, uint32_t flags, float depth,
                           uint8_t stencil, uint32_t count, const TargetRect* rects) {
        if (!flags || flags > 3) {
            return invalidate(list);
        }
        ClearTarget action;
        action.view = target(list, handle, true);
        action.flags = flags;
        action.depth = depth;
        action.stencil = stencil;
        clear(list, std::move(action), count, rects);
    }
    static void topology(Object* list, uint32_t kind) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        p.bindings.topology = kind;
    }
    static void stencil(Object* list, uint32_t ref) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        p.bindings.stencil = ref;
    }
    static void blend(Object* list, const float* factor) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (factor) {
            std::copy_n(factor, 4, p.bindings.factor.begin());
        } else {
            p.bindings.factor.fill(1);
        }
    }
    static void indexBuffer(Object* list, const BufferView* buffer) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        p.bindings.index = buffer ? *buffer : BufferView{};
    }
    static void vertexBuffers(Object* list, uint32_t start, uint32_t count,
                              const BufferView* buffers) {
        if (start >= 32 || count > 32 - start || (count && !buffers)) {
            return invalidate(list);
        }
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (count) {
            std::copy_n(buffers, count, p.bindings.vertex.begin() + start);
        }
    }
    template <typename T> static void regions(Object* list, uint32_t count, const T* values) {
        if (count > 16 || (!values && count)) {
            return invalidate(list);
        }
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        std::vector<T> range;
        if (count) {
            range.assign(values, values + count);
        }
        if constexpr (std::is_same_v<T, Viewport>) {
            p.bindings.viewports = std::move(range);
        } else {
            p.bindings.scissors = std::move(range);
        }
    }
    void rasterMethods(std::span<uint64_t> slots) {
        slots[20] = host_.method("iw>v", topology);
        slots[21] = host_.method("iwi>v", regions<Viewport>);
        slots[22] = host_.method("iwi>v", regions<TargetRect>);
        slots[23] = host_.method("ii>v", blend);
        slots[24] = host_.method("iw>v", stencil);
        slots[47] = host_.method("ii>v", indexBuffer);
        slots[48] = host_.method("iwwi>v", vertexBuffers);
    }
    static void issue(Object* list, ShaderWork::Kind kind, std::array<uint32_t, 5> args,
                      IndirectRecords records = {}) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (!p.pipeline || !p.pipeline->data().program || p.closed) {
            p.invalidCommands = true;
            return;
        }
        auto& program = *p.pipeline->data().program;
        if (program.compute != (kind == ShaderWork::dispatch)) {
            p.invalidCommands = true;
            return;
        }
        ShaderWork work{kind, args, p.pipeline, p.bindings, {}, std::move(records)};
        auto* base = program.compute ? p.commands.compute : p.commands.graphics;
        std::copy_n(base, work.inlineRoot.size(), work.inlineRoot.begin());
        p.device->recorded_.add(work);
        p.operations.emplace_back(std::move(work));
    }
    static bool validRecords(const IndirectRecords& r, bool counted) {
        if (!r.words || r.stride < r.words * 4 || ((r.stride | r.offset) & 3) || !r.args) {
            return false;
        }
        if (counted && (!r.counter || (r.countOffset & 3) ||
                        !validRange(r.counter->data(), r.countOffset, 4))) {
            return false;
        }
        return validRange(r.args->data(), r.offset, uint64_t(r.limit - 1) * r.stride + 4 * r.words);
    }
    static void indirect(Object* list, Object* sig, uint32_t limit, Object* args, uint64_t offset,
                         Object* counter, uint64_t countOffset) {
        if (!limit) {
            return;
        }
        auto& self = *list->data().device;
        auto signature = self.keep(sig);
        if (!signature || signature->methods != self.signatures_.data()) {
            return invalidate(list);
        }
        auto& data = signature->data();
        auto command = IndirectCommand::decode(data.stride, data.arguments);
        if (!command) {
            return invalidate(list);
        }
        IndirectRecords r{self.keep(args), self.keep(counter), offset, countOffset, data.stride,
                          limit,           command->words};
        if (!validRecords(r, counter != nullptr)) {
            return invalidate(list);
        }
        issue(list, command->kind, {}, std::move(r));
    }
    static void draw(Object* l, uint32_t vertices, uint32_t count, uint32_t base,
                     uint32_t instance) {
        issue(l, ShaderWork::draw, {vertices, count, base, instance});
    }
    static void indexed(Object* l, uint32_t indices, uint32_t count, uint32_t first,
                        uint32_t vertex, uint32_t instance) {
        issue(l, ShaderWork::indexed, {indices, count, first, vertex, instance});
    }
    static void dispatch(Object* l, uint32_t x, uint32_t y, uint32_t z) {
        issue(l, ShaderWork::dispatch, {x, y, z});
    }
    static void dispatchX(Object* l, uint32_t x, uint32_t y, uint32_t z, uint32_t flags) {
        issue(l, ShaderWork::dispatch, {x, y, z, flags});
    }
    static void mesh(Object* l, uint32_t x, uint32_t y, uint32_t z) {
        issue(l, ShaderWork::mesh, {x, y, z});
    }
    static void meshX(Object* l, uint32_t x, uint64_t flags, uint64_t indirectAddress,
                      uint64_t payload) {
        // list.rs::mesh_x: the two addresses are never Y and Z counts.
        // Amplification writes indirect records and a payload; the normal
        // mesh shader cannot substitute for that stage.
        if (flags || indirectAddress || payload) {
            if (l->data().device->host_.diagnostic()) {
                std::fprintf(stderr,
                             "unsupported DispatchMeshX flags=%llu indirect=%d payload=%d\n", flags,
                             bool(indirectAddress), bool(payload));
            }
            return invalidate(l);
        }
        mesh(l, x, 1, 1);
    }
    void issueMethods(std::span<uint64_t> slots, size_t offset) {
        slots[12] = host_.method("iwwww>v", draw);
        slots[13] = host_.method("iwwwww>v", indexed);
        slots[14] = host_.method("iwww>v", dispatch);
        slots[78 + offset] = host_.method("iwwww>v", dispatchX);
        slots[127 + offset] = host_.method("iwww>v", mesh);
        slots[98 + offset] = host_.method("iwiii>v", meshX);
        slots[124 + offset] = host_.method(
            "iwi>v", +[](Object* l, uint32_t rate, uint64_t combiners) {
                auto& p = recording(l);
                std::scoped_lock lock(p.lock);
                p.bindings.rate = rate;
                if (combiners && !readGuest(combiners, p.bindings.combiners)) {
                    p.invalidCommands = true;
                }
            });
        slots[68 + offset] = host_.method(
            "iff>v", +[](Object* l, float low, float high) {
                auto& p = recording(l);
                std::scoped_lock lock(p.lock);
                p.bindings.bounds = {low, high};
            });
        slots[73 + offset] = host_.method(
            "iw>v", +[](Object* l, uint32_t order) {
                auto& p = recording(l);
                std::scoped_lock lock(p.lock);
                p.bindings.depthOrder = order;
            });
    }
    static void copyMemory(Object* list, uint64_t dest, uint64_t src, uint64_t count, uint32_t) {
        if (!count || dest == src) {
            return;
        }
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (!src || !dest || count > UINT32_MAX || std::max(src, dest) > UINT64_MAX - count ||
            std::max(src, dest) - std::min(src, dest) < count) {
            p.invalidCommands = true;
            return;
        }
        p.operations.emplace_back(MemoryCopy{dest, src, uint32_t(count)});
    }
    static void resolveQueries(Object* list, Object*, uint32_t type, uint32_t, uint32_t count,
                               Object* buffer, uint64_t offset) {
        constexpr unsigned lengths[] = {8, 8, 8, 88};
        uint64_t bytes = uint64_t(count) * (type < std::size(lengths) ? lengths[type] : 16);
        auto dest = list->data().device->keep(buffer);
        if (dest && bytes && validRange(dest->data(), offset, bytes)) {
            append(list, QueryWrite{dest, offset, bytes, type});
        }
    }
    void copyMethods(std::span<uint64_t> slots, size_t offset) {
        slots[28] = slots[29] =
            host_.method("iiww>v", +[](Object*, Object*, uint32_t, uint32_t) {});
        slots[30] = host_.method("iiwwwii>v", resolveQueries);
        slots[59 + offset] = host_.method("iiwiiii>v", indirect);
        slots[60 + offset] = host_.method("iiiiw>v", copyMemory);
        slots[15] = host_.method("iiiiii>v", copyRegion);
        slots[16] = host_.method("iiwwwii>v", copyTexture);
        slots[19] = host_.method("iiwiww>v", resolve);
        slots[offset + 83] = host_.method("iiwwwiiw>v", copyTextureX);
        slots[17] = host_.method("iii>v", copyResource);
        slots[50] = host_.method("iwiwi>v", bindTargets);
        slots[51] = host_.method("iiwfbwi>v", clearDepth);
        slots[52] = host_.method("iiiwi>v", clearColor);
        slots[53] = host_.method("iiiiiwi>v", clearUnordered<false>);
        slots[54] = host_.method("iiiiiwi>v", clearUnordered<true>);
        slots[26] = host_.method("iwi>w", barrier);
        slots[offset + 84] = host_.method(
            "iiiw>v", +[](Object* l, Object* d, Object* s, uint32_t) { copyResource(l, d, s); });
    }
    void listMethods(std::span<uint64_t> slots, bool newer) {
        std::copy_n(queues_.begin(), 8, slots.begin());
        slots[8] = host_.method("i>w", +[](Object* list) { return uint32_t(list->value.load()); });
        slots[9] = host_.method(
            "i>w", +[](Object* list) {
                std::scoped_lock guard(list->data().lock);
                list->data().closed = true;
                return list->data().invalidCommands ? invalid : 0u;
            });
        slots[10] = host_.method("iii>w", reset);
        slots[55] = host_.method("iii>v", +[](Object*, Object*, void*) {});
        slots[newer ? 101 : 99] =
            host_.method("iii>i", +[](Object*, uint64_t, uint64_t) { return uint64_t(0); });
        memoryMethods(slots, newer ? 2 : 0);
        copyMethods(slots, newer ? 2 : 0);
        issueMethods(slots, newer ? 2 : 0);
        rasterMethods(slots);
        slots[32] = host_.method("iwi>v", setHeaps);
        rootMethods<true>(slots);
        rootMethods<false>(slots);
        slots[25] = host_.method("ii>v", setPipeline);
        slots[newer ? 131 : 129] = slots[newer ? 132 : 130] = host_.method("iwwii>v", sync);
        slots[newer ? 139 : 137] = host_.method(
            "iiiw>w",
            +[](Object* list, Object* a, Object* p, uint32_t) { return reset(list, a, p); });
        if (newer) {
            slots[142] = host_.method(
                "ii>v", +[](Object* list, uint64_t mask) {
                    auto& p = recording(list);
                    std::scoped_lock lock(p.lock);
                    p.bindings.sampleMask = mask;
                });
            slots[146] = host_.method("iwi>v", enhancedBarrier);
            slots[148] = host_.method("iii>i", allocateUpload);
        }
        host_.requireMethods(slots, "D3D12List");
    }
    void allocatorMethods() {
        methods_[9] = host_.method("iwii>w", makeAllocator);
        methods_[12] = host_.method("iwwiiii>w", makeList);
        methods_[73] = host_.method("iiiiii>w", makeListX);
        std::copy_n(queues_.begin(), 8, allocators_.begin());
        allocators_[8] = host_.method("i>w", allocatorReset);
        allocators_[9] = host_.method(
            "ii>v", +[](Object* obj, uint64_t callback) {
                auto& p = obj->data();
                std::scoped_lock guard(p.lock);
                p.allocationCallback = callback;
            });
        host_.requireMethods(allocators_, "D3D12Allocator");
        listMethods(lists_, false);
        listMethods(newLists_, true);
    }
    struct FrameClock {
        std::mutex lock;
        uint64_t epoch = now(), start = epoch, interval = 16667000, first = 0;
        std::array<uint64_t, 3> last{};
        uint64_t reserve(uint32_t kind, uint64_t limit) {
            std::scoped_lock guard(lock);
            auto& previous = last[std::min(kind, 2u)];
            auto elapsed = now() - start;
            auto tick = std::max(first + elapsed / interval, previous + 1);
            auto target = (tick - first) * interval;
            auto delay = target > elapsed ? target - elapsed : 0;
            if (delay <= limit) {
                previous = tick;
            }
            return delay;
        }
    } clock_;
    static uint32_t setInterval(Object* device, Object*, uint32_t micros, uint32_t, uint32_t) {
        auto& clock = device->data().device->clock_;
        std::scoped_lock guard(clock.lock);
        clock.start = now();
        clock.first = std::ranges::max(clock.last);
        clock.interval = uint64_t(micros ? micros : 16667) * 1000;
        return 0;
    }
    static uint32_t waitFrame(Object* device, uint32_t kind, uint32_t timeout, uint64_t,
                              uint32_t flags, uint64_t* token) {
        auto& self = *device->data().device;
        uint64_t limit = uint64_t(timeout) * 1000000;
        auto delay = self.clock_.reserve(kind, limit);
        if (delay) {
            Interval interval(self.events_.get(), Stage::wait, self.frame_.load());
            std::this_thread::sleep_for(std::chrono::nanoseconds(std::min(delay, limit)));
        }
        if (!kind && (delay <= limit || (flags & 2))) {
            auto value = ++self.frame_;
            if (token) {
                *token = value;
            }
        }
        return delay > limit;
    }
    static uint32_t statistics(Object* device, uint64_t token, uint32_t kinds, uint32_t* count,
                               uint8_t* out) {
        if (!count || !out) {
            return 0;
        }
        auto stamp = now() - device->data().device->clock_.epoch + 1;
        uint32_t written = 0;
        for (uint32_t key : {0x10000, 0x1000, 0x100}) {
            if ((kinds & key) && written < *count) {
                uint64_t record[7]{key, 0, token, stamp};
                std::memcpy(out + sizeof(record) * written++, record, sizeof(record));
            }
        }
        *count = written;
        return 0;
    }
    void frameMethods() {
        methods_[78] = host_.method("iiwww>w", setInterval);
        // Scheduling does not reserve a tick. The title asks for the next one at Wait.
        methods_[79] = host_.method(
            "iwwiw>w", +[](Object*, uint32_t, uint32_t, uint64_t, uint32_t) { return 0u; });
        methods_[80] = host_.method("iwwiwi>w", waitFrame);
        methods_[81] = host_.method("iiwii>w", statistics);
    }
    static uint32_t increment(Object*, uint32_t kind) {
        constexpr uint32_t sizes[] = {32, 16, 128, 128};
        return kind < std::size(sizes) ? sizes[kind] : 0;
    }
    // A translated 32-byte descriptor store publishes slot then chunk. A
    // thread may already have acquired the pointer on heap release, so keep
    // the arrays and headers until Host has stopped all guest workers.
    struct DescriptorMarks {
        Object* heap;
        std::vector<uint8_t> slots, chunks;
        GuestDescriptorMarks marks;
        explicit DescriptorMarks(Object* object)
            : heap(object), slots(object->data().descriptors.count),
              chunks((slots.size() + 127) / 128),
              marks{object->data().address, slots.size() * 32, slots.data(), chunks.data()} {}
    };
    std::vector<std::unique_ptr<DescriptorMarks>> descriptorOwners_;
    std::atomic<const GuestDescriptorMarks*> activeMarks_{};
    void publishMarks() {
        const GuestDescriptorMarks* active = nullptr;
        for (auto& owner : descriptorOwners_) {
            if (owner->heap && (!active || active->length <= owner->marks.length)) {
                active = &owner->marks;
            }
        }
        activeMarks_.store(active, std::memory_order_release);
        host_.setDescriptorMarks(active);
    }
    void watchDescriptors(Object* heap) {
        auto& desc = heap->data().descriptors;
        if (desc.kind || !(desc.flags & 1) || !desc.count) {
            return;
        }
        std::scoped_lock guard(lock_);
        descriptorOwners_.push_back(std::make_unique<DescriptorMarks>(heap));
        publishMarks();
    }
    void forgetDescriptors(Object* heap) {
        if (heap->methods != descriptors_.data()) {
            return;
        }
        for (auto& owner : descriptorOwners_) {
            if (owner->heap == heap) {
                owner->heap = nullptr;
                publishMarks();
                return;
            }
        }
    }
    void markDescriptors(uint64_t at, uint32_t count) {
        auto* m = activeMarks_.load(std::memory_order_acquire);
        if (!m || !count || at - m->start >= m->length) {
            return;
        }
        auto first = (at - m->start) >> 5;
        auto end = std::min(first + count, m->length >> 5);
        for (auto slot = first; slot < end; ++slot) {
            __atomic_store_n(m->slots + slot, 1, __ATOMIC_RELEASE);
        }
        for (auto chunk = first >> 7; chunk <= (end - 1) >> 7; ++chunk) {
            __atomic_store_n(m->chunks + chunk, 1, __ATOMIC_RELEASE);
        }
    }
    static uint32_t makeDescriptor(Object* device, const DescriptorDesc* desc, const Iid* iid,
                                   Object** out) {
        if (!out || !iid || !desc) {
            return invalid;
        }
        auto bytes = uint64_t(std::max(desc->count, 1u)) * increment(device, desc->kind);
        if (!bytes) {
            return invalid;
        }
        if (!(accepts(iid, descriptorIds) || accepts(iid, pageableIds))) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->descriptors = *desc;
        Placement place{};
        std::memcpy(&place, desc + 1, sizeof(place));
        if (place.address && place.bytes == bytes) {
            if (place.address > UINT64_MAX - bytes) {
                return invalid;
            }
            obj->address = place.address;
        } else {
            obj->buffer = self.trackBuffer(
                allocateBuffer(self.metal_, self.events_, Owner::descriptor, bytes));
            if (!obj->buffer) {
                return 0x8007000e;
            }
            obj->address = reinterpret_cast<uint64_t>(obj->buffer.contents);
        }
        auto result = self.expose(std::move(obj), self.descriptors_.data(), out);
        if (!result) {
            self.watchDescriptors(*out);
        }
        return result;
    }
    void descriptorMethods() {
        methods_[14] = host_.method("iiii>w", makeDescriptor);
        methods_[15] = host_.method("iw>w", increment);
        std::copy_n(queues_.begin(), 8, descriptors_.begin());
        descriptors_[8] = host_.method(
            "ii>v", +[](Object* obj, DescriptorDesc* desc) {
                if (desc) {
                    *desc = obj->data().descriptors;
                }
            });
        descriptors_[9] = descriptors_[10] =
            host_.method("i>i", +[](Object* obj) { return obj->data().address; });
        host_.requireMethods(descriptors_, "D3D12DescriptorHeap");
    }
    static uint32_t atAddress(Object* device, uint64_t address, const ResourceDesc* desc,
                              uint32_t layout, uint64_t, const Iid* iid, Object** out) {
        if (!out || !address || !desc || !iid) {
            return invalid;
        }
        if (!accepts(iid, resourceIds) && !accepts(iid, pageableIds)) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->resource = *desc;
        obj->address = address;
        obj->gpuOwned = desc->dimension != 1 && layout == UINT32_MAX;
        return self.expose(std::move(obj), self.resources_.data(), out);
    }
    static uint32_t mapResource(Object* obj, uint32_t, uint64_t, uint64_t* out) {
        if (out) {
            *out = obj->data().address;
        }
        return 0;
    }
    static void unmapResource(Object* obj, uint32_t, const uint64_t* written) {
        auto& p = obj->data();
        if (written && written[0] >= written[1]) {
            return;
        }
        {
            std::scoped_lock lock(p.lock);
            p.probe.loaded = false;
            p.gpuOwned = false;
        }
        auto& events = p.device->events_;
        if (events && p.heap.properties.kind != 3) {
            events->upload(written                     ? written[1] - written[0]
                           : p.resource.dimension == 1 ? p.resource.width
                                                       : 0);
        }
    }
    static uint32_t properties(Object* obj, HeapProperties* props, uint32_t* flags) {
        auto& heap = obj->data().heap;
        if (props) {
            *props = heap.properties;
        }
        if (flags) {
            *flags = heap.flags;
        }
        return 0;
    }
    void resourceMethods() {
        methods_[25] = host_.method(
            "iiwwi>i",
            +[](AllocationInfo* out, Object*, uint32_t, uint32_t count, const ResourceDesc* descs) {
                if (out) {
                    *out = packResources(count, descs, nullptr, nullptr);
                }
                return out;
            });
        methods_[108] = host_.method(
            "iiwwii>i", +[](AllocationInfo* out, Object*, uint32_t, uint32_t count,
                            const ResourceDesc1* descs, ResourceOffset* each) {
                if (out) {
                    *out = packResources(count, nullptr, descs, each);
                }
                return out;
            });
        methods_[38] = host_.method("iiwwiiiii>v", footprints);
        methods_[133] = host_.method("iiiwiii>w", atAddress);
        std::copy_n(queues_.begin(), 8, resources_.begin());
        resources_[8] = host_.method("iwii>w", mapResource);
        resources_[9] = host_.method("iwi>v", unmapResource);
        resources_[10] = host_.method(
            "ii>v", +[](Object* obj, ResourceDesc* out) {
                if (out) {
                    *out = obj->data().resource;
                }
            });
        resources_[11] = host_.method("i>i", +[](Object* obj) { return obj->data().address; });
        resources_[14] = host_.method("iii>w", properties);
        host_.requireMethods(resources_, "D3D12Resource");
    }
    struct TexturePlacement {
        uint64_t address;
        std::array<uint32_t, 14> desc;
        auto operator<=>(const TexturePlacement&) const = default;
    };
    static uint64_t textureLimit() {
        auto value = std::getenv("BAREMETAL_METAL_TEXTURE_BUDGET_MB");
        if (!value) {
            return 0;
        }
        char* end = nullptr;
        auto amount = std::strtoull(value, &end, 10);
        while (*end && std::isspace(static_cast<unsigned char>(*end))) {
            ++end;
        }
        return *end || amount > (UINT64_MAX >> 20) ? 0 : amount << 20;
    }
    const uint64_t textureLimit_ = textureLimit();
    std::shared_ptr<std::atomic_uint64_t> liveTextures_ = std::make_shared<std::atomic_uint64_t>();
    std::atomic_uint64_t syncSerial_ = 0;
    uint64_t lastBudgetFrame_ = 0, nextBudgetCheck_ = 0;
    std::map<TexturePlacement, std::shared_ptr<Record>> placed_;
    // Guarded by lock_, like objects_. Values are in creation order; avoid
    // holding resources alive after an object or its memory pool is released.
    std::unordered_map<uint64_t, std::vector<Object*>> texturesAt_;
    void forgetTexture(Object* obj) {
        if (obj->methods != resources_.data() || obj->data().resource.dimension <= 1) {
            return;
        }
        auto it = texturesAt_.find(obj->data().address);
        if (it != texturesAt_.end()) {
            std::erase(it->second, obj);
            if (it->second.empty()) {
                texturesAt_.erase(it);
            }
        }
    }
    std::shared_ptr<Object> placedOwner(uint64_t address, const ResourceDesc& desc, bool write) {
        auto it = texturesAt_.find(address);
        if (it == texturesAt_.end()) {
            return {};
        }
        for (auto pos = it->second.rbegin(); pos != it->second.rend(); ++pos) {
            auto& data = (*pos)->data();
            if (write && !(data.resource.flags & 4)) {
                continue;
            }
            if (sharesPlacedTexture(data.resource, desc, data.gpuOwned)) {
                return objects_.at(*pos);
            }
        }
        return {};
    }
    static TexturePlacement placementKey(const DescriptorViews::View& v) {
        TexturePlacement key{v.placementAddress(), {}};
        std::copy_n(v.words.begin(), 14, key.desc.begin());
        key.desc[1] = 0;
        key.desc[13] = 0;
        return key;
    }
    unsigned trimmedLevels(const DescriptorViews::View& v) {
        if (!v.placed() || !v.minLod()) {
            return 0;
        }
        std::scoped_lock guard(lock_);
        auto it = placed_.find(placementKey(v));
        if (it == placed_.end()) {
            return 0;
        }
        std::scoped_lock lock(it->second->lock);
        return it->second->droppedLevels;
    }
    std::shared_ptr<Object> imageObject(const DescriptorViews::View& v, bool write) {
        // The instruction determines access, not descriptor layout. image_load
        // can read a UAV, including a mip also named by image_store.
        if (v.kind == DescriptorViews::shader || v.kind == DescriptorViews::unordered) {
            return keep(reinterpret_cast<Object*>(v.resource));
        }
        if (!v.placed()) {
            throw shader::Error(
                std::format("not an image descriptor kind={} write={}", unsigned(v.kind), write));
        }
        auto key = placementKey(v);
        if (!key.address || key.desc[0] < 2 || key.desc[0] > 4) {
            throw shader::Error("invalid texture placement");
        }
        auto desc = std::bit_cast<ResourceDesc>(key.desc);
        std::scoped_lock guard(lock_);
        if (auto owner = placedOwner(key.address, desc, write)) {
            placed_.erase(key);
            return owner;
        }
        auto& existing = placed_[key];
        if (existing) {
            return existing;
        }
        existing = std::make_shared<Record>();
        existing->resource = desc;
        existing->sampledPlacement = !(desc.flags & 7) && !write && !v.isUav();
        existing->methods = resources_.data();
        existing->address = key.address;
        existing->device = this;
        return existing;
    }
    DescriptorViews::Snapshot snapshotHeap(const Payload& heap, uint32_t first = 0,
                                           uint32_t limit = UINT32_MAX) {
        auto count = std::min(heap.descriptors.count - first, limit);
        auto stride = increment(nullptr, heap.descriptors.kind);
        auto address = heap.address + uint64_t(first) * stride;
        if (heap.buffer) {
            return views_.snapshot(address, count, stride);
        }
        // A placed descriptor heap can span unmapped pages in guest VA.
        // A hole must not invalidate readable descriptors farther along.
        std::vector<uint8_t> slots(size_t(count) * stride);
        TextureProbe::read(address, slots);
        return views_.snapshot(reinterpret_cast<uint64_t>(slots.data()), count, stride);
    }
    // textures.rs::evictable. A pending command shares the physical charge;
    // a texture with a live heap entry must stay in memory even when idle.
    static bool evictable(const Payload& data, uint64_t serial) {
        if (!data.texture || !data.textureBytes || data.textureBytes.use_count() != 1 ||
            data.gpuOwned || data.everUnordered || (data.resource.flags & 7)) {
            return false;
        }
        auto format = data.texture.pixelFormat;
        if (format == MTLPixelFormatDepth32Float || format == MTLPixelFormatDepth16Unorm ||
            format == MTLPixelFormatDepth32Float_Stencil8) {
            return false;
        }
        return data.used < serial && (!data.heapRead || data.heapRead + 512 < serial);
    }
    struct Eviction {
        uint64_t used, address;
        Payload* data;
    };
    using Candidates = std::vector<Eviction>;
    static void candidate(Candidates& candidates, Payload& data, uint64_t serial) {
        std::unique_lock lock(data.lock, std::try_to_lock);
        if (lock && evictable(data, serial)) {
            candidates.push_back({data.used, data.address, &data});
        }
    }
    Candidates textureCandidates(uint64_t serial) {
        Candidates candidates;
        for (auto& [key, record] : placed_) {
            if (record.use_count() == 1) {
                candidate(candidates, *record, serial);
            }
        }
        for (auto& [obj, owner] : objects_) {
            if (obj->methods == resources_.data() && owner.use_count() == 1 &&
                obj->data().resource.dimension > 1) {
                candidate(candidates, obj->data(), serial);
            }
        }
        return candidates;
    }
    void noteShown(std::set<uint64_t>& addresses, const DescriptorViews::View& view) {
        if (view.placed()) {
            if (view.words[0] > 1) {
                addresses.insert(view.placementAddress());
            }
            return;
        }
        auto obj = reinterpret_cast<Object*>(view.resource);
        if (obj && objects_.contains(obj) && obj->data().resource.dimension > 1) {
            addresses.insert(obj->data().address);
        }
    }
    std::set<uint64_t> shownTextures() {
        std::set<uint64_t> addresses;
        for (auto& [obj, owner] : objects_) {
            if (obj->methods != descriptors_.data() || obj->data().descriptors.kind != 0) {
                continue;
            }
            for (auto& [slot, view] : snapshotHeap(obj->data())) {
                noteShown(addresses, view);
            }
        }
        return addresses;
    }
    void evictTextures(Candidates& candidates, uint64_t serial) {
        auto shown = shownTextures();
        std::ranges::sort(candidates, {},
                          [](const Eviction& e) { return std::pair{e.used, e.address}; });
        auto low = textureLimit_ / 10 * 9 + textureLimit_ % 10 * 9 / 10;
        for (auto& item : candidates) {
            auto& data = *item.data;
            std::unique_lock lock(data.lock, std::try_to_lock);
            if (!lock || !evictable(data, serial)) {
                continue;
            }
            if (shown.contains(item.address)) {
                data.used = serial;
                continue;
            }
            if (liveTextures_->load(std::memory_order_relaxed) <= low) {
                break;
            }
            data.imageViews.clear();
            data.targetViews.clear();
            if (data.twin) {
                data.forgetTwin();
                ++twinGeneration_;
            }
            data.texture = nil;
            data.textureBytes.reset();
            data.droppedLevels = 0;
            data.probe = {};
        }
    }
    void keepToBudget(uint64_t frame, uint64_t serial) {
        if (!textureLimit_ || liveTextures_->load(std::memory_order_relaxed) <= textureLimit_) {
            return;
        }
        std::unique_lock lock(lock_, std::try_to_lock);
        if (!lock ||
            (nextBudgetCheck_ && (frame ? frame == lastBudgetFrame_ : serial < nextBudgetCheck_))) {
            return;
        }
        auto candidates = textureCandidates(serial);
        if (!candidates.empty()) {
            evictTextures(candidates, serial);
        }
        lastBudgetFrame_ = frame;
        nextBudgetCheck_ = serial + 64;
    }
    DescriptorViews views_;
    std::atomic_uint64_t twinGeneration_ = 0;
    std::mutex samplerLock_;
    std::map<std::tuple<DescriptorViews::View, bool, bool>, id<MTLSamplerState>> samplers_;
    DescriptorViews::Words guestWords(const DescriptorViews::View& v) {
        if (v.kind == DescriptorViews::constant || (v.placed() && v.isBuffer())) {
            auto address =
                v.placed() ? v.placementAddress() : v.words[0] | (uint64_t(v.words[1]) << 32);
            return v.guestWords(address, 0, findBuffer(address, 1) != nil);
        }
        if (!v.resource || !v.isBuffer()) {
            return {};
        }
        auto obj = keep(reinterpret_cast<Object*>(v.resource));
        if (!obj || obj->methods != resources_.data() || obj->data().resource.dimension != 1) {
            return {};
        }
        auto& data = obj->data();
        return v.guestWords(data.address, data.resource.width,
                            data.buffer != nil || data.freeHook != 0);
    }
    void recordView(uint64_t at, const DescriptorViews::View& v) {
        static const auto* mode = std::getenv("BAREMETAL_GUEST_DESCRIPTORS");
        if (mode && std::string_view(mode) == "0") {
            views_.record(at, v);
        } else {
            views_.record(at, v, guestWords(v));
        }
        markDescriptors(at, 1);
    }
    template <DescriptorViews::Kind kind, size_t count>
    static void stateView(Object* device, const uint32_t* words, uint64_t at) {
        if (words) {
            DescriptorViews::View view{kind, true};
            std::memcpy(view.words.data(), words, count * 4);
            device->data().device->recordView(at, view);
        }
    }
    template <DescriptorViews::Kind kind>
    static void placedView(Object* device, const uint32_t* resource, const uint32_t* desc,
                           uint64_t at) {
        if (resource && desc) {
            DescriptorViews::View view{kind, true};
            std::memcpy(view.words.data(), resource, 56);
            std::memcpy(view.words.data() + 14, desc, 64);
            device->data().device->recordView(at, view);
        }
    }
    template <uint32_t tag>
    static void targetView(Object*, Object* resource, const uint32_t* desc, void* out) {
        if (!out) {
            return;
        }
        TargetRecord record{tag, desc != nullptr, resource, {}};
        if (desc) {
            std::memcpy(record.words, desc, 24);
        }
        std::memcpy(out, &record, sizeof(record));
    }
    static void resourceView(Object* device, uint64_t resource, uint64_t counter,
                             const uint32_t* desc, uint64_t at, DescriptorViews::Kind kind) {
        DescriptorViews::View view{kind, desc != nullptr, resource, counter};
        if (desc) {
            std::memcpy(view.words.data(), desc, 40);
        }
        device->data().device->recordView(at, view);
    }
    static void copyRanges(Object* device, uint32_t nd, const uint64_t* dst, const uint32_t* sizes,
                           uint32_t ns, const uint64_t* src, const uint32_t* counts,
                           uint32_t kind) {
        DescriptorViews::copy({nd, dst, sizes}, {ns, src, counts}, increment(device, kind));
        if (!kind && dst) {
            for (uint32_t i = 0; i < nd; ++i) {
                device->data().device->markDescriptors(dst[i], sizes ? sizes[i] : 1);
            }
        }
    }
    void viewMethods() {
        methods_[17] = host_.method("iii>v", stateView<DescriptorViews::constant, 4>);
        methods_[18] = host_.method(
            "iiii>v", +[](Object* d, uint64_t r, const uint32_t* desc, uint64_t at) {
                resourceView(d, r, 0, desc, at, DescriptorViews::shader);
            });
        methods_[19] = host_.method(
            "iiiii>v", +[](Object* d, uint64_t r, uint64_t c, const uint32_t* desc, uint64_t at) {
                resourceView(d, r, c, desc, at, DescriptorViews::unordered);
            });
        methods_[20] = host_.method("iiii>v", targetView<0x56545276>);
        methods_[21] = host_.method("iiii>v", targetView<0x56534476>);
        methods_[22] = host_.method("iii>v", stateView<DescriptorViews::sampler, 13>);
        methods_[23] = host_.method("iwiiwiiw>v", copyRanges);
        methods_[24] = host_.method(
            "iwiiw>v", +[](Object* d, uint32_t count, uint64_t dst, uint64_t src, uint32_t kind) {
                copyRanges(d, 1, &dst, &count, 1, &src, &count, kind);
            });
        methods_[61] = host_.method("iii>v", stateView<DescriptorViews::consoleSampler, 27>);
        methods_[70] = host_.method("iiii>v", placedView<DescriptorViews::placedShader>);
        methods_[71] = host_.method("iiii>v", placedView<DescriptorViews::placedUnordered>);
    }
    static uint32_t makeHeap(Object* device, const HeapDesc* desc, const Iid* iid, Object** out) {
        if (!out || !desc || !iid || !desc->size ||
            (desc->alignment && !std::has_single_bit(desc->alignment))) {
            return invalid;
        }
        if (!accepts(iid, heapIds) && !accepts(iid, pageableIds)) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->heap = *desc;
        obj->buffer =
            self.trackBuffer(allocateBuffer(self.metal_, self.events_, Owner::heap, desc->size,
                                            std::max<uint64_t>(65536, desc->alignment)));
        if (!obj->buffer) {
            return 0x8007000e;
        }
        obj->address = reinterpret_cast<uint64_t>(obj->buffer.contents);
        return self.expose(std::move(obj), self.heaps_.data(), out);
    }
    bool commit(Record& obj, Owner owner, AllocationInfo info, uint32_t kind) {
        auto hooks = host_.procedure(host_.address(0), "__XMemAllocationHooks__");
        auto allocate = hooks ? guest_load(hooks, 64) : 0;
        if (!allocate) {
            obj.buffer = trackBuffer(allocateBuffer(metal_, events_, owner, info.size,
                                                    std::max<uint64_t>(65536, info.alignment)));
            obj.address = reinterpret_cast<uint64_t>(obj.buffer.contents);
            return obj.address != 0;
        }
        uint64_t pages = info.size >= 2097152 ? 2 : 1, cache = kind == 1 ? 1 : 3;
        obj.attributes = (128ull << 16) | (pages << 14) |
                         (uint64_t(std::countr_zero(info.alignment)) << 24) | (cache << 29);
        auto result = host_.invokeAddress(allocate, std::array{info.size, obj.attributes});
        if (!result || !result->r[0]) {
            return false;
        }
        obj.address = result->r[0];
        obj.freeHook = guest_load(hooks + 8, 64);
        std::memset(reinterpret_cast<void*>(obj.address), 0, info.size);
        if (events_) {
            obj.allocation = std::make_unique<Allocation>(*events_, owner, info.size);
        }
        return true;
    }
    static uint32_t makeResource(Object* device, const HeapProperties* heap, uint32_t flags,
                                 const ResourceDesc* desc, uint32_t, uint64_t, const Iid* iid,
                                 Object** out) {
        if (!out || !heap || !desc || !iid) {
            return invalid;
        }
        if (!accepts(iid, resourceIds) && !accepts(iid, pageableIds)) {
            return noInterface;
        }
        auto info = footprint(*desc);
        if (!info.alignment) {
            return invalid;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        if (self.host_.diagnostic()) {
            std::fprintf(
                stderr,
                "committed dim=%u width=%llu height=%u size=%llu kind=%u format=%u layout=%u\n",
                desc->dimension, desc->width, desc->height, info.size, heap->kind, desc->format,
                desc->layout);
        }
        obj->heap = {info.size, *heap, info.alignment, flags};
        obj->resource = *desc;
        auto owner = heap->kind == 2   ? Owner::upload
                     : heap->kind == 3 ? Owner::readback
                                       : Owner::target;
        if (!self.commit(*obj, owner, info, heap->kind)) {
            return 0x8007000e;
        }
        return self.expose(std::move(obj), self.resources_.data(), out);
    }
    static uint32_t makeResource3(Object* device, const HeapProperties* heap, uint32_t flags,
                                  const ResourceDesc* desc, uint32_t, uint64_t clear, uint64_t,
                                  uint32_t, uint64_t, const Iid* iid, Object** out) {
        return makeResource(device, heap, flags, desc, 0, clear, iid, out);
    }
    static uint32_t placeResource(Object* device, Object* heap, uint64_t offset,
                                  const ResourceDesc* desc, uint32_t, uint64_t, const Iid* iid,
                                  Object** out) {
        if (!out || !heap || !desc || !iid) {
            return invalid;
        }
        if (!accepts(iid, resourceIds) && !accepts(iid, pageableIds)) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto owner = self.keep(heap);
        if (!owner || owner->methods != self.heaps_.data()) {
            return invalid;
        }
        auto info = footprint(*desc);
        auto& p = owner->data();
        if (!info.alignment || offset % info.alignment || offset > p.heap.size ||
            info.size > p.heap.size - offset) {
            return invalid;
        }
        auto obj = std::make_shared<Record>();
        obj->resource = *desc;
        obj->heap = p.heap;
        obj->address = p.address + offset;
        obj->parentHeap = std::move(owner);
        obj->buffer = p.buffer;
        obj->bufferOffset = offset;
        return self.expose(std::move(obj), self.resources_.data(), out);
    }
    std::vector<Placement> pools_;
    static uint32_t registerPool(Object* device, uint64_t address, uint32_t pages, uint64_t* out) {
        if (!out || !pages || (address & 65535)) {
            return invalid;
        }
        auto& self = *device->data().device;
        std::scoped_lock guard(self.lock_);
        self.pools_.push_back({address, uint64_t(pages) * 65536});
        *out = self.pools_.size();
        return 0;
    }
    static uint32_t unregisterPool(Object* device, uint64_t index) {
        auto& self = *device->data().device;
        std::scoped_lock guard(self.lock_);
        if (!index || index > self.pools_.size() || !self.pools_[index - 1].bytes) {
            return invalid;
        }
        auto pool = self.pools_[index - 1];
        auto first = self.placed_.lower_bound({pool.address, {}});
        auto last = first;
        while (last != self.placed_.end() && last->first.address - pool.address < pool.bytes) {
            ++last;
        }
        self.placed_.erase(first, last);
        self.pools_[index - 1] = {};
        return 0;
    }
    void memoryMethods() {
        methods_[27] = methods_[76] = host_.method("iiwiwiii>w", makeResource);
        methods_[127] = host_.method("iiwiwiiwiii>w", makeResource3);
        methods_[28] = host_.method("iiii>w", makeHeap);
        methods_[29] = host_.method("iiiiwiii>w", placeResource);
        methods_[74] = host_.method("iiwi>w", registerPool);
        methods_[75] = host_.method("ii>w", unregisterPool);
        std::copy_n(queues_.begin(), 8, heaps_.begin());
        heaps_[8] = host_.method(
            "ii>v", +[](Object* obj, HeapDesc* out) {
                if (out) {
                    *out = obj->data().heap;
                }
            });
        host_.requireMethods(heaps_, "D3D12Heap");
    }
    static uint32_t serialize(const RootDesc* desc, uint32_t version, Object** out,
                              Object** error) {
        if (!desc) {
            return invalid;
        }
        if (!out) {
            return 0x80004003;
        }
        if (error) {
            *error = nullptr;
        }
        if (version != 1 && version != 2) {
            return 0x80004001;
        }
        auto& self = current();
        auto obj = std::make_shared<Record>();
        try {
            obj->blob = serializeRoot(*desc, version);
        } catch (const shader::Error&) {
            return invalid;
        }
        return self.expose(std::move(obj), self.blobs_.data(), out);
    }
    static uint32_t versioned(const VersionedRoot* desc, Object** out, Object** error) {
        return desc ? serialize(&desc->desc, desc->version, out, error) : invalid;
    }
    static uint32_t deserialize(const uint8_t* bytes, size_t length, const Iid* iid, Object** out) {
        if (!out || !iid || !bytes || !length) {
            return invalid;
        }
        if (!accepts(iid, readerIds)) {
            return noInterface;
        }
        auto& self = current();
        auto obj = std::make_shared<Record>();
        try {
            obj->reader = std::make_unique<RootSignature>(Bytes{bytes, length});
        } catch (const shader::Error&) {
            return invalid;
        }
        return self.expose(std::move(obj), self.readers_.data(), out);
    }
    static uint32_t makeRoot(Object* device, uint32_t, const uint8_t* bytes, size_t length,
                             const Iid* iid, Object** out) {
        if (!out || !iid || !bytes || !length) {
            return invalid;
        }
        if (!accepts(iid, rootIds) && !accepts(iid, std::span(pageableIds).subspan(1))) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->blob.assign(bytes, bytes + length);
        return self.expose(std::move(obj), self.roots_.data(), out);
    }
    void signatureMethods() {
        host_.bind("D3D12SerializeVersionedRootSignature", "iii>w", versioned);
        host_.bind("D3D12SerializeRootSignature", "iwii>w", serialize);
        host_.bind("D3D12CreateRootSignatureDeserializer", "iiii>w", deserialize);
        methods_[16] = host_.method("iwiiii>w", makeRoot);
        std::copy_n(queues_.begin(), 8, roots_.begin());
        std::copy_n(queues_.begin(), 3, blobs_.begin());
        std::copy_n(queues_.begin(), 3, readers_.begin());
        blobs_[3] = host_.method("i>i", +[](Object* obj) { return obj->data().blob.data(); });
        blobs_[4] = host_.method("i>i", +[](Object* obj) { return obj->data().blob.size(); });
        readers_[3] =
            host_.method("i>i", +[](Object* obj) { return &obj->data().reader->description(); });
        host_.requireMethods(roots_, "D3D12RootSignature");
        host_.requireMethods(blobs_, "ID3DBlob");
        host_.requireMethods(readers_, "ID3D12RootSignatureDeserializer");
    }
    TextureComputers computers_{host_};
    // prewarm.rs: prioritize stages bound on an earlier run. The private
    // capture supplies only membership hints, never code to execute.
    using StageId = std::array<uint8_t, 16>;
    static std::set<StageId> previousBinds() {
        std::set<StageId> result;
        auto path = std::getenv("MARTINI_PREWARM_BATCH");
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
            path ? std::fopen(path, "rb") : nullptr, std::fclose);
        if (!file) {
            return result;
        }
        uint64_t size;
        for (size_t i = 0; i < 16384 && std::fread(&size, sizeof(size), 1, file.get()); ++i) {
            std::array<uint8_t, 20> header{};
            if (size < header.size() || size > (256u << 20) ||
                !std::fread(header.data(), header.size(), 1, file.get()) ||
                std::memcmp(header.data(), "DXBC", 4) ||
                std::fseek(file.get(), long(size - header.size()), SEEK_CUR)) {
                break;
            }
            StageId id;
            std::memcpy(id.data(), header.data() + 4, id.size());
            result.insert(id);
        }
        return result;
    }
    const std::set<StageId> previous_ = previousBinds();
    void startKnownPipeline(const std::shared_ptr<Object>& obj) {
        auto& data = obj->data();
        bool priority = std::ranges::any_of(data.program->shaders, [&](const auto& part) {
            StageId id;
            if (!part || part->container.size() < 4 + id.size()) {
                return false;
            }
            std::memcpy(id.data(), part->container.data() + 4, id.size());
            return previous_.contains(id);
        });
        compiler_.prewarm(data.compilation, data.program, frame_.load(), priority);
    }
    ShaderCache shaders_;
    struct ComputeHead {
        Object* root;
        Bytecode code;
    };
    struct GraphicsHead {
        Object* root;
        std::array<Bytecode, 5> codes;
    };
    std::shared_ptr<const PipelineShader> readShader(Bytecode code) {
        Interval interval(events_.get(), Stage::shader, frame_.load());
        auto stage = shaders_.load(code);
        if (host_.diagnostic()) {
            for (auto& program : stage->stages) {
                std::fprintf(stderr, "guest shader: kind=%u wave=%u bytes=%zu\n",
                             unsigned(program.stage), program.waveSize, program.code.size());
            }
        }
        return stage;
    }
    uint32_t makePipeline(Object* root, std::span<const Bytecode> stages, bool compute,
                          const Iid* iid, Object** out, GraphicsSettings settings = {}) {
        if (!out || !iid) {
            return invalid;
        }
        if (!accepts(iid, pipelineIds) && !accepts(iid, pageableIds)) {
            return noInterface;
        }
        Interval interval(events_.get(), Stage::pipeline, frame_.load());
        auto obj = std::make_shared<PipelineRecord>();
        obj->program = std::make_shared<Pipeline>();
        auto& program = *obj->program;
        program.compute = compute;
        program.settings = std::move(settings);
        if (auto signature = keep(root)) {
            program.root = signature->data().blob;
        }
        try {
            for (size_t i = 0; i < stages.size(); ++i) {
                if (stages[i].size) {
                    program.shaders[i] = readShader(stages[i]);
                }
            }
        } catch (const shader::Error& e) {
            if (host_.diagnostic()) {
                std::fprintf(stderr, "pipeline error: %s\n", e.what());
            }
            return invalid;
        }
        if (!program.shaders[0] && !program.shaders[6]) {
            return invalid;
        }
        startKnownPipeline(obj);
        return expose(std::move(obj), pipelines_.data(), out);
    }
    static uint32_t compute(Object* d, const ComputeHead* desc, const Iid* iid, Object** out) {
        return desc ? d->data().device->makePipeline(desc->root, {&desc->code, 1}, true, iid, out)
                    : invalid;
    }
    static uint32_t graphics(Object* d, const GraphicsHead* desc, const Iid* iid, Object** out) {
        return desc ? d->data().device->makePipeline(desc->root, desc->codes, false, iid, out)
                    : invalid;
    }
    // pipeline.rs and variant.rs: E_NOTIMPL tells the guest to retry with
    // a stream whose stage descriptions distinguish mesh from vertex code.
    static bool consolePipelines() {
        static const auto* value = std::getenv("BAREMETAL_CONSOLE_PIPELINES");
        static const bool enabled = !value || std::string_view(value) != "0";
        return enabled;
    }
    static bool consoleCompute() {
        static const bool enabled = consolePipelines() || [] {
            auto* raw = std::getenv("BAREMETAL_CONSOLE_COMPUTE");
            std::string_view value = raw ? raw : "";
            constexpr auto space = " \t\n\r\f\v";
            auto first = value.find_first_not_of(space);
            if (first == value.npos) {
                return false;
            }
            value = value.substr(first, value.find_last_not_of(space) - first + 1);
            if (value.front() == '-' || value.front() == '+') {
                value.remove_prefix(1);
            }
            if (value.empty() || value.find_first_not_of("0123456789") != value.npos) {
                std::fputs("BAREMETAL_CONSOLE_COMPUTE: expected 1 or 0, keeping off\n", stderr);
                return false;
            }
            return value.find_first_not_of('0') != value.npos;
        }();
        return enabled;
    }
    using StateRecord = std::array<uint32_t, 83>;
    static uint32_t variant(Object* device, Object* base, uint32_t count,
                            const StateRecord* records, const Iid* iid, Object** out) {
        if (!consolePipelines()) {
            return 0x80004001;
        }
        if (!out || !iid || !records || count > 8) {
            return invalid;
        }
        if (!accepts(iid, pipelineIds) && !accepts(iid, pageableIds)) {
            return noInterface;
        }
        auto& self = *device->data().device;
        auto parent = self.keep(base);
        if (!parent || !parent->data().program) {
            return invalid;
        }
        Interval timer(self.events_.get(), Stage::pipeline, self.frame_.load());
        auto obj = std::make_shared<PipelineRecord>();
        obj->program = std::make_shared<Pipeline>(*parent->data().program);
        constexpr unsigned kinds[] = {11, 10, 8};
        for (const auto& record : std::span(records, count)) {
            auto tag = record[0];
            if (tag < std::size(kinds)) {
                obj->program->settings.read(
                    kinds[tag], {reinterpret_cast<const uint8_t*>(record.data() + 1), 82 * 4});
            } else if (self.host_.diagnostic()) {
                std::fprintf(stderr, "unknown graphics variant tag=%u\n", tag);
            }
        }
        return self.expose(std::move(obj), self.pipelines_.data(), out);
    }
    static void setPipeline(Object* list, Object* pipeline) {
        auto& p = list->data();
        auto owner = p.device->keep(pipeline);
        std::scoped_lock guard(p.lock);
        p.pipeline = std::move(owner);
    }
    static uint32_t queryHeap(Object* device, const QueryDesc* desc, const Iid* iid, Object** out) {
        if (!desc || desc->count > 1048576) {
            return invalid;
        }
        if (!iid || (!accepts(iid, queryIds) && !accepts(iid, pageableIds))) {
            return noInterface;
        }
        if (!out) {
            return 1;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->queryDesc = *desc;
        if (self.host_.diagnostic()) {
            std::fprintf(stderr, "query heap: kind=%u count=%u\n", desc->kind, desc->count);
        }
        return self.expose(std::move(obj), self.queries_.data(), out);
    }
    static uint32_t commandSignature(Object* device, const SignatureDesc* desc, Object*,
                                     const Iid* iid, Object** out) {
        if (!desc || desc->count > 4096 || (desc->count && !desc->arguments)) {
            return invalid;
        }
        if (!accepts(iid, signatureIds) && !accepts(iid, pageableIds)) {
            if (!out) {
                return 0x80004003;
            }
            *out = nullptr;
            return noInterface;
        }
        if (!out) {
            return 1;
        }
        auto& self = *device->data().device;
        auto obj = std::make_shared<Record>();
        obj->stride = desc->stride;
        if (desc->count) {
            obj->arguments.assign(desc->arguments, desc->arguments + desc->count);
        }
        return self.expose(std::move(obj), self.signatures_.data(), out);
    }
    struct Stream {
        size_t size;
        const uint8_t* data;
    };
    static uint32_t stream(Object* d, const Stream* desc, const Iid* iid, Object** out) {
        if (!desc || !desc->data || desc->size > 1048576) {
            return invalid;
        }
        auto& self = *d->data().device;
        try {
            PipelineStream parsed({desc->data, desc->size});
            return self.makePipeline(static_cast<Object*>(parsed.root), parsed.codes,
                                     parsed.compute, iid, out, std::move(parsed.settings));
        } catch (const shader::Error& e) {
            if (self.host_.diagnostic()) {
                std::fprintf(stderr, "stream error: %s\n", e.what());
            }
            return invalid;
        }
    }
    static uint32_t suggest(const ResourceDesc* desc, uint32_t, uint32_t* out) {
        if (!out || !desc) {
            return invalid;
        }
        *out = 256 | suggestSwizzle(*desc);
        return 0;
    }
    struct ComputePieces {
        Object* root;
        Bytecode codes[4];
    };
    static uint32_t computePieces(Object* d, const ComputePieces* desc, const Iid* iid,
                                  Object** out) {
        if (!consoleCompute()) {
            return 0x80004001;
        }
        if (!desc) {
            return invalid;
        }
        auto& self = *d->data().device;
        auto root = self.keep(desc->root);
        try {
            auto bytes = computeContainer(desc->codes, root ? Bytes{root->data().blob} : Bytes{});
            ComputeHead head{desc->root, {bytes.data(), bytes.size()}};
            return compute(d, &head, iid, out);
        } catch (const shader::Error&) {
            return invalid;
        }
    }
    struct GraphicsPieces {
        Object* root;
        Bytecode pieces[16];
    };
    static Bytes piece(const Bytecode& b) {
        if (!b.data || !b.size || b.size > 4194304) {
            throw shader::Error("invalid graphics piece");
        }
        return {b.data, b.size};
    }
    uint32_t loadGraphics(const GraphicsPieces& desc, const Iid* iid, Object** out) {
        auto root = keep(desc.root);
        auto bytes = root ? Bytes{root->data().blob} : Bytes{};
        auto& p = desc.pieces;
        auto image = piece(p[0]);
        GraphicsSettings settings;
        settings.registers(image);
        auto vertex = p[4].size ? 4 : 6;
        auto vs = graphicsContainer(false, piece(p[vertex]), piece(p[vertex + 1]), image, bytes);
        std::vector<uint8_t> ps;
        if (p[2].size || p[3].size) {
            ps = graphicsContainer(true, piece(p[2]), piece(p[3]), image, bytes);
        }
        Bytecode stages[] = {{vs.data(), vs.size()}, {ps.data(), ps.size()}};
        return makePipeline(desc.root, stages, false, iid, out, std::move(settings));
    }
    static uint32_t graphicsPieces(Object* d, const GraphicsPieces* desc, const Iid* iid,
                                   Object** out) {
        if (!consolePipelines()) {
            return 0x80004001;
        }
        if (!desc) {
            return invalid;
        }
        auto& self = *d->data().device;
        try {
            return self.loadGraphics(*desc, iid, out);
        } catch (const shader::Error& e) {
            if (self.host_.diagnostic()) {
                std::fprintf(stderr, "graphics record error: %s\n", e.what());
            }
            return invalid;
        }
    }
    void pipelineMethods() {
        methods_[55] = host_.method("iiwiii>w", variant);
        methods_[57] = host_.method("iiii>w", graphicsPieces);
        methods_[67] = host_.method("iiii>w", computePieces);
        host_.bind("XGSuggestSwizzleMode", "iwi>w", suggest);
        host_.bind(
            "XGCreateTextureComputer", "ii>w", +[](const ResourceDesc* desc, void** out) {
                return current().computers_.create(desc, out);
            });
        methods_[86] = host_.method("iiii>w", stream);
        std::copy_n(queues_.begin(), 8, signatures_.begin());
        host_.requireMethods(signatures_, "D3D12CommandSignature");
        methods_[41] = host_.method("iiiii>w", commandSignature);

        std::copy_n(queues_.begin(), 8, queries_.begin());
        host_.requireMethods(queries_, "D3D12QueryHeap");
        methods_[39] = host_.method("iiii>w", queryHeap);

        methods_[10] = host_.method("iiii>w", graphics);
        methods_[11] = host_.method("iiii>w", compute);
        methods_[62] = host_.method(
            "iiwiii>w", +[](Object* d, const ComputeHead* desc, uint32_t, uint64_t, const Iid* iid,
                            Object** out) { return compute(d, desc, iid, out); });
        std::copy_n(queues_.begin(), 8, pipelines_.begin());
        host_.requireMethods(pipelines_, "D3D12Pipeline");
    }
    void objects() {
        methods_[0] = host_.method("iii>w", query);
        methods_[1] = host_.method("i>w", retain);
        methods_[2] = host_.method("i>w", release);
        methods_[3] = host_.method("iiii>w", getData);
        methods_[4] = host_.method("iiwi>w", setData);
        methods_[6] = host_.method("ii>w", setName);
        std::copy_n(methods_.begin(), 7, queues_.begin());
        queues_[7] = host_.method("iii>w", parent);
        std::copy_n(queues_.begin(), 8, newQueues_.begin());
        std::copy_n(queues_.begin(), 8, fences_.begin());
    }
    QueueDependencies dependencies_{[this] { return host_.environment_->counterTicks(); }};
    // Resolving a title address must preserve resource identity. A second
    // no-copy view of the same pages would be independent to Metal's tracker.
    std::mutex bufferLock_;
    struct WeakBuffer {
        __weak id<MTLBuffer> buffer = nil;
    };
    std::map<uint64_t, WeakBuffer> mappedBuffers_;
    id<MTLBuffer> trackBuffer(id<MTLBuffer> value) {
        if (!value.contents) {
            return value;
        }
        std::scoped_lock lock(bufferLock_);
        auto base = reinterpret_cast<uint64_t>(value.contents);
        mappedBuffers_[base].buffer = value;
        if ((++registeredBuffers_ & 511) == 0) {
            std::erase_if(mappedBuffers_,
                          [](const auto& pair) { return pair.second.buffer == nil; });
        }
        return value;
    }
    uint32_t registeredBuffers_ = 0;
    id<MTLBuffer> findBuffer(uint64_t address, uint64_t size) {
        std::scoped_lock lock(bufferLock_);
        auto it = mappedBuffers_.upper_bound(address);
        while (it != mappedBuffers_.begin()) {
            --it;
            id<MTLBuffer> result = it->second.buffer;
            if (!result) {
                it = mappedBuffers_.erase(it);
                continue;
            }
            if (size <= result.length && address - it->first <= result.length - size) {
                return result;
            }
            break;
        }
        return nil;
    }
    // native/host.rs::null_view: a real page in Metal, with a zero-length
    // guest range. Reads return zero and stores cannot hit a previous binding.
    id<MTLBuffer> nullPage_ = nil;
    id<MTLBuffer> nullPage() {
        std::scoped_lock lock(bufferLock_);
        if (!nullPage_) {
            nullPage_ = allocateBuffer(metal_, events_, Owner::descriptor, vm_page_size);
            if (!nullPage_) {
                throw shader::Error("null descriptor page allocation");
            }
        }
        return nullPage_;
    }
    struct BufferSlice {
        id<MTLBuffer> buffer = nil;
        size_t offset = 0;
    };
    BufferSlice slice(Payload& data, uint64_t offset, uint64_t bytes) {
        std::scoped_lock lock(data.lock);
        if (!data.buffer) {
            auto address = data.address;
            auto extra = address % vm_page_size;
            if (!address || data.resource.width > metal_.maxBufferLength - extra) {
                return {};
            }
            auto size =
                (data.resource.width + extra + vm_page_size - 1) & ~size_t(vm_page_size - 1);
            data.buffer = [metal_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(address - extra)
                                                    length:size
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
            trackBuffer(data.buffer);
            data.bufferOffset = extra;
        }
        if (!data.buffer || data.bufferOffset + offset + bytes > data.buffer.length) {
            return {};
        }
        return {data.buffer, data.bufferOffset + offset};
    }
    // textures/shown.rs: retain guest offsets for deswizzling, but leave
    // unshown fine levels out of the host allocation. Never shrink a live
    // allocation. A finer request replaces it and invalidates derived views.
    static unsigned droppedMips(const Payload& data, unsigned requested) {
        if (!requested || !data.sampledPlacement || data.gpuOwned || data.resource.dimension != 3 ||
            data.resource.depth != 1 || data.resource.samples > 1) {
            return 0;
        }
        TextureLayout layout{};
        if (!textureLayout(data.resource, layout) || layout.count != 1) {
            return 0;
        }
        return layout.residentMips(requested).first;
    }
    void allocateTexture(Payload& data, uint32_t format, unsigned first) {
        auto desc = data.resource;
        if (first) {
            desc.mips = mipCount(desc) - first;
            desc.width = std::max<uint64_t>(1, desc.width >> first);
            desc.height = std::max(1u, desc.height >> first);
        }
        auto texture = newTexture(metal_, desc, format);
        if (!texture) {
            throw shader::Error(
                std::format("Metal texture allocation format={} storage={} dimension={} {}x{}x{} "
                            "levels={} samples={} flags={:#x}",
                            desc.format, format, desc.dimension, desc.width, desc.height,
                            desc.depth, mipCount(desc), desc.samples, desc.flags));
        }
        data.imageViews.clear();
        data.targetViews.clear();
        data.probe = {};
        data.droppedLevels = first;
        if (data.twin) {
            data.forgetTwin();
            ++twinGeneration_;
        }
        data.texture = texture;
        if (data.textureBytes) {
            data.textureBytes->defer();
        }
        if (textureLimit_ || (events_ && events_->enabled())) {
            data.textureBytes =
                std::make_shared<TextureCharge>(liveTextures_, texture.allocatedSize, events_);
        }
    }
    id<MTLTexture> texture(Payload& data, uint32_t format, unsigned firstShown = 0) {
        std::scoped_lock lock(data.lock);
        if (!data.texture || firstShown < data.droppedLevels) {
            allocateTexture(data, format, droppedMips(data, firstShown));
        }
        if (data.texture.pixelFormat != pixelFormat(format)) {
            if (!canView(data.texture.pixelFormat, pixelFormat(format))) {
                throw shader::Error("incompatible Metal texture view");
            }
            return [data.texture newTextureViewWithPixelFormat:pixelFormat(format)];
        }
        return data.texture;
    }
    // textures/attachments.rs: clears and draws resolve the same narrow,
    // cached view. A view shares the parent's storage and accounting token.
    id<MTLTexture> target(const Attachment& a) {
        auto& data = a.resource->data();
        auto own = targetStorageFormat(data.resource);
        if (!pixelFormat(own) && pixelFormat(a.format)) {
            own = a.format;
        }
        auto parent = texture(data, own);
        if (!parent) {
            return nil;
        }
        if (parent.textureType == MTLTextureType3D) {
            return texture(data, a.format);
        }
        auto fmt = pixelFormat(a.format);
        if (!a.first && !a.level && a.count == 1 && fmt == parent.pixelFormat) {
            return parent;
        }
        std::scoped_lock lock(data.lock);
        auto& view = data.targetViews[{a.format, a.level, a.first, a.count}];
        if (!view) {
            view = makeView(parent, a, fmt);
        }
        return view;
    }
    static id<MTLTexture> makeView(id<MTLTexture> parent, const Attachment& a, MTLPixelFormat fmt) {
        if (!canView(parent.pixelFormat, fmt) || a.level >= parent.mipmapLevelCount ||
            a.first >= parent.arrayLength || !a.count || a.count > parent.arrayLength - a.first) {
            throw shader::Error("invalid Metal attachment view");
        }
        bool legacy = !extendedTargetViews();
        if (legacy && !a.first && !a.level && a.count == 1) {
            id<MTLTexture> result = [parent newTextureViewWithPixelFormat:fmt];
            return result ?: parent;
        }
        auto type = parent.textureType;
        if (a.count == 1 && type == MTLTextureType2DArray) {
            type = MTLTextureType2D;
        }
        if (a.count == 1 && type == MTLTextureType1DArray) {
            type = MTLTextureType1D;
        }
        auto narrow = [&](MTLPixelFormat f) {
            return [parent newTextureViewWithPixelFormat:f
                                             textureType:type
                                                  levels:NSMakeRange(a.level, 1)
                                                  slices:NSMakeRange(a.first, a.count)];
        };
        id<MTLTexture> result = narrow(fmt);
        if (!result && legacy && fmt != parent.pixelFormat) {
            return narrow(parent.pixelFormat);
        }
        return result;
    }
    std::mutex indirectLock_;
    id<MTLComputePipelineState> filter_ = nil;
    id<MTLComputePipelineState> recordFilter() {
        std::scoped_lock lock(indirectLock_);
        if (filter_) {
            return filter_;
        }
        static constexpr auto code = R"metal(
#include <metal_stdlib>
using namespace metal;
// gfx.rs::GATE: unfinished indirect records must not launch unbounded
// work. Counts and record data can both be produced earlier on the GPU.
kernel void selectRecords(device const uint* source [[buffer(0)]],
                          device const uint* count [[buffer(1)]],
                          device uint* result [[buffer(2)]],
                          constant uint4& spec [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    bool active = !(spec.w & 1u) || i < *count;
    uint r[5] = {};
    for (uint w = 0; w < spec.y; ++w) {
        r[w] = source[ulong(i) * spec.x + w];
    }
    if (spec.y == 3) {
        if ((spec.w & 2u) && r[0] && !r[1] && !r[2]) {
            r[1] = r[2] = 1u;
        }
        ulong plane = ulong(r[0]) * r[1];
        active = active && plane <= 4194304ul && plane * r[2] <= 4194304ul &&
                 ulong(r[0]) * spec.z <= 0xfffffffful;
        r[0] *= spec.z;
    } else {
        active = active && r[1] <= (1u << 20) && ulong(r[0]) * r[1] <= (1ul << 26);
    }
    if (spec.w & 4u) {
        // Each rectangle is three guest vertices expanded to two triangles.
        ulong vertices = ulong(r[0] / 3u) * 6u;
        ulong first = ulong(r[2]) * 2u;
        active = active && r[2] % 3u == 0 && first + vertices <= 0xfffffffful;
        r[0] = uint(vertices);
        r[2] = uint(first);
    }
    for (uint w = 0; w < spec.y; ++w) {
        result[ulong(i) * spec.y + w] = active ? r[w] : 0u;
    }
}
)metal";
        NSError* error = nil;
        auto lib = [metal_ newLibraryWithSource:[NSString stringWithUTF8String:code]
                                        options:nil
                                          error:&error];
        auto fn = [lib newFunctionWithName:@"selectRecords"];
        if (fn) {
            filter_ = [metal_ newComputePipelineStateWithFunction:fn error:&error];
        }
        if (!filter_) {
            throw shader::Error("indirect count filter");
        }
        return filter_;
    }
    struct Encoder {
        GraphicsDevice& device;
        id<MTLCommandBuffer> command;
        id<MTLBlitCommandEncoder> blit = nil;
        void endBlit() {
            [blit endEncoding];
            blit = nil;
        }
        bool openBlit() {
            if (!blit) {
                blit = [command blitCommandEncoder];
            }
            return blit != nil;
        }
        // Everything recorded so far is in the command buffer afterwards.
        void end() {
            flush();
            endBlit();
        }
        // A command sees the newest physical plane. Defer marking a shader
        // write until it was actually encoded; rejected bindings and deferred
        // pipelines leave the last writer intact.
        id<MTLBuffer> twinScratch = nil;
        using TwinWrite = std::pair<std::shared_ptr<DepthTwin>, DepthTwin::Side>;
        std::vector<TwinWrite> twinWrites{};
        void publishTwins() {
            for (auto& [twin, side] : twinWrites) {
                twin->newer = side;
            }
            twinWrites.clear();
        }
        void makeTwin(Payload& data, id<MTLTexture> base, MTLPixelFormat comparison) {
            auto twin = std::make_shared<DepthTwin>();
            if (!twin->create(base, comparison)) {
                throw shader::Error("Metal depth twin allocation");
            }
            if (data.textureBytes) {
                data.twinBytes = std::make_shared<TextureCharge>(device.liveTextures_, twin->bytes,
                                                                 device.events_);
            }
            data.twin = std::move(twin);
            ++device.twinGeneration_;
        }
        void synchronize(Payload& data, DepthTwin::Side side, bool writes) {
            auto& twin = *data.twin;
            if (data.twinBytes) {
                usedTextures.insert(data.twinBytes);
            }
            if (twin.needsCopy(side)) {
                flush();
                openBlit();
                auto previous = twinScratch;
                if (!twin.synchronize(blit, side, twinScratch)) {
                    throw shader::Error("Metal depth twin transfer");
                }
                if (previous != twinScratch) {
                    countScratch(twinScratch, Owner::target);
                }
            }
            if (writes) {
                twinWrites.emplace_back(data.twin, side);
            }
        }
        struct TwinHeap {
            CachedTwinIndex index;
            std::map<uint32_t, uint32_t> checked;
        };
        std::map<const Object*, TwinHeap> twinHeaps{};
        static unsigned twinExtent(const shader::MetalProgram& program, unsigned slot) {
            auto count = parameterEntries(program, slot);
            for (auto& image : program.images) {
                auto& b = image.origin;
                if (!b.heap && !b.direct && b.slot == slot) {
                    count = std::max(count, b.offset / 32 + 1);
                }
            }
            return count;
        }
        static bool twinCandidate(const DescriptorViews::View& view) {
            if (view.descriptor()[1] == 1) {
                return false;
            }
            if (view.placed()) {
                return view.words[0] == 3 && view.placementAddress();
            }
            return view.resource && (view.kind == DescriptorViews::shader || view.isUav());
        }
        void indexTwin(CachedTwinIndex& index, uint32_t slot, const DescriptorViews::View& view) {
            if (!twinCandidate(view)) {
                return;
            }
            auto obj = device.imageObject(view, view.isUav());
            if (!obj || obj->methods != device.resources_.data()) {
                return;
            }
            auto& data = obj->data();
            auto format = targetStorageFormat(data.resource);
            auto storage = pixelFormat(format);
            if (!depthFormat(storage)) {
                return;
            }
            auto plane = twinView(storage, view);
            if (!view.isUav()) {
                index.record(plane ? CachedTwinIndex::colorSrv : CachedTwinIndex::depthSrv, slot,
                             obj);
            } else if (plane) {
                auto base = device.texture(data, format);
                std::scoped_lock lock(data.lock);
                if (!data.twin) {
                    makeTwin(data, base, MTLPixelFormatInvalid);
                }
                index.record(CachedTwinIndex::colorUav, slot, obj);
            }
        }
        using TwinRange = std::pair<uint32_t, uint32_t>;
        void indexTwinRange(TwinHeap& cache, const Payload& heap, TwinRange range) {
            auto [first, endSlot] = range;
            auto& checkedEnd = cache.checked[first];
            auto from = std::max(checkedEnd, first);
            if (from >= endSlot) {
                return;
            }
            for (auto& [i, v] : device.snapshotHeap(heap, from, endSlot - from)) {
                indexTwin(cache.index, from + i, v);
            }
            checkedEnd = endSlot;
        }
        static bool hasNativeTwin(const std::shared_ptr<Object>& obj) {
            auto& data = obj->data();
            std::scoped_lock lock(data.lock);
            return data.twin && data.twin->primary == DepthTwin::depth;
        }
        const Payload* boundDepth = nullptr;
        void useTwinSlot(const std::shared_ptr<Object>& obj, CachedTwinIndex::Kind kind) {
            if (&obj->data() == boundDepth) {
                return;
            }
            auto& data = obj->data();
            std::scoped_lock lock(data.lock);
            if (data.twin) {
                auto side = kind == CachedTwinIndex::depthSrv ? DepthTwin::depth : DepthTwin::color;
                synchronize(data, side, kind == CachedTwinIndex::colorUav);
            }
        }
        void twinTables(const Bindings& bindings, const shader::MetalProgram& program,
                        const shader::MetalProgram* pixel) {
            boundDepth =
                pixel && bindings.depth.resource ? &bindings.depth.resource->data() : nullptr;
            auto* heap = bindings.heaps[0].get();
            if (!heap) {
                return;
            }
            auto& cache = twinHeaps[heap];
            auto& h = heap->data();
            auto& args = bindings.stages[!pixel].args;
            std::vector<TwinRange> ranges;
            for (unsigned slot = 0; slot < args.size(); ++slot) {
                auto offset = args[slot].address - h.address;
                if (!args[slot].table || offset % 32 || offset / 32 >= h.descriptors.count) {
                    continue;
                }
                auto first = uint32_t(offset / 32);
                auto count = twinExtent(program, slot);
                if (pixel) {
                    count = std::max(count, twinExtent(*pixel, slot));
                }
                auto last = first + std::min(count, h.descriptors.count - first);
                indexTwinRange(cache, h, ranges.emplace_back(first, last));
            }
            cache.index.refresh(device.twinGeneration_.load(), hasNativeTwin);
            for (auto [first, last] : ranges) {
                cache.index.visit(first, last,
                                  [&](const auto& obj, auto kind) { useTwinSlot(obj, kind); });
            }
        }
        void usePrimary(Payload& data, bool writes) {
            std::scoped_lock lock(data.lock);
            if (data.textureBytes) {
                usedTextures.insert(data.textureBytes);
            }
            if (data.twin) {
                synchronize(data, data.twin->primary, writes);
            }
        }
        bool encode(const BufferFill& fill) {
            submit();
            auto dest = fill.dest ? device.slice(fill.dest->data(), fill.offset, fill.length)
                                  : mapped({fill.offset, uint32_t(fill.length), 0});
            if (!dest.buffer) {
                return false;
            }
            if (!openBlit()) {
                return false;
            }
            [blit fillBuffer:dest.buffer
                       range:NSMakeRange(dest.offset, fill.length)
                       value:fill.byte];
            return true;
        }
        bool encode(const BufferCopy& copy) {
            submit();
            auto src = device.slice(copy.source->data(), copy.from, copy.bytes);
            auto dst = device.slice(copy.dest->data(), copy.to, copy.bytes);
            return copyBytes(src, dst, copy.bytes);
        }
        bool encode(const MemoryCopy& copy) {
            submit();
            endBlit();
            try {
                auto src = mapped({copy.source, copy.bytes, 0});
                auto dst = mapped({copy.dest, copy.bytes, 0});
                bool ok = copyBytes(src, dst, copy.bytes);
                endBlit();
                return ok;
            } catch (const shader::Error& e) {
                std::fprintf(stderr, "Metal raw copy: %s\n", e.what());
                return false;
            }
        }
        bool copyBytes(BufferSlice src, BufferSlice dst, uint64_t bytes) {
            if (!src.buffer || !dst.buffer) {
                return false;
            }
            if (!openBlit()) {
                return false;
            }
            [blit copyFromBuffer:src.buffer
                     sourceOffset:src.offset
                         toBuffer:dst.buffer
                destinationOffset:dst.offset
                             size:bytes];
            return true;
        }
        static MTLOrigin origin(const CopyEndpoint& point) {
            return MTLOriginMake(point.origin[0], point.origin[1], point.origin[2]);
        }
        BufferSlice transfer(const CopyEndpoint& p, MTLSize size) {
            auto f = p.element();
            auto block = f.block;
            auto rows = (size.height + block - 1) / block;
            auto length = (size.depth - 1) * p.imagePitch() + (rows - 1) * p.footprint.rowPitch +
                          ((size.width + block - 1) / block) * f.bytes;
            auto& data = p.resource->data();
            if (!validRange(data, p.offset(), length)) {
                return {};
            }
            return device.slice(data, p.offset(), length);
        }
        id<MTLTexture> select(const CopyEndpoint& point, bool preserve, bool writes = false) {
            auto& data = point.resource->data();
            auto tex = device.texture(data, targetStorageFormat(data.resource));
            if (tex && preserve) {
                initializeTexture(data, tex);
            }
            usePrimary(data, writes);
            return tex;
        }
        static bool partialWrite(const CopyEndpoint& d, MTLSize size) {
            auto& desc = d.resource->data().resource;
            return size.width != desc.width || size.height != desc.height ||
                   size.depth != desc.depth || mipCount(desc) != 1;
        }
        bool upload(const CopyEndpoint& s, const CopyEndpoint& d, MTLSize from, MTLSize size) {
            auto src = transfer(s, from);
            auto dst = select(d, partialWrite(d, size), true);
            if (!src.buffer || !dst) {
                return false;
            }
            [blit copyFromBuffer:src.buffer
                       sourceOffset:src.offset
                  sourceBytesPerRow:s.footprint.rowPitch
                sourceBytesPerImage:size.depth > 1 ? s.imagePitch() : 0
                         sourceSize:size
                          toTexture:dst
                   destinationSlice:d.slice
                   destinationLevel:d.level
                  destinationOrigin:origin(d)
                            options:depthPlane(dst)];
            d.resource->data().gpuOwned = true;
            return true;
        }
        bool readback(const CopyEndpoint& s, const CopyEndpoint& d, MTLSize size, MTLSize to) {
            auto src = select(s, true);
            auto dst = transfer(d, to);
            if (!src || !dst.buffer) {
                return false;
            }
            [blit copyFromTexture:src
                             sourceSlice:s.slice
                             sourceLevel:s.level
                            sourceOrigin:origin(s)
                              sourceSize:size
                                toBuffer:dst.buffer
                       destinationOffset:dst.offset
                  destinationBytesPerRow:d.footprint.rowPitch
                destinationBytesPerImage:size.depth > 1 ? d.imagePitch() : 0
                                 options:depthPlane(src)];
            return true;
        }
        bool encode(const TextureCopy& action) {
            flush();
            twinWrites.clear();
            try {
                if (!transferTexture(action)) {
                    return false;
                }
                publishTwins();
                return true;
            } catch (const shader::Error& e) {
                if (device.host_.diagnostic()) {
                    std::fprintf(stderr, "Metal texture transfer: %s\n", e.what());
                }
                return false;
            }
        }
        bool transferTexture(const TextureCopy& action) {
            auto& s = action.source;
            auto& d = action.dest;
            auto size = MTLSizeMake(action.area[0], action.area[1], action.area[2]);
            auto& area = action.destinationArea;
            auto converted = MTLSizeMake(area[0], area[1], area[2]);
            if (!openBlit()) {
                return false;
            }
            if (s.buffer) {
                return upload(s, d, size, converted);
            }
            if (d.buffer) {
                return readback(s, d, size, converted);
            }
            auto src = select(s, true);
            auto dst = select(d, partialWrite(d, converted), true);
            id<MTLBuffer> scratch = nil;
            if (!src || !dst || !action.encode(blit, src, dst, scratch)) {
                return false;
            }
            if (scratch) {
                countScratch(scratch, Owner::target);
            }
            d.resource->data().gpuOwned = true;
            return true;
        }
        struct Pass {
            struct Slot {
                id<MTLTexture> view = nil;
                // Set when a pending clear became this attachment's load.
                std::optional<ClearColor> clear{};
            };
            std::array<Slot, 10> slots{};
            RenderVariant key;
            NSUInteger width = NSUIntegerMax, height = NSUIntegerMax, layers = 0;
            bool whole = true;
            void add(size_t slot, const Attachment& target, id<MTLTexture> tex) {
                if (!tex || !target.count || (layers > 1 && layers != target.count)) {
                    throw shader::Error("invalid raster target");
                }
                slots[slot].view = tex;
                layers = target.count;
                whole = whole &&
                        (width == NSUIntegerMax || (width == tex.width && height == tex.height));
                width = std::min(width, tex.width);
                height = std::min(height, tex.height);
                key.samples = tex.sampleCount;
            }
            // parallel_submit.rs::prepare_render_pass_desc: the light masks are
            // UAVs. With no attachments the viewport defines the raster extent.
            bool targetless(const ShaderWork& work, id<MTLDevice> metal) {
                auto& settings = work.pipeline->data().program->settings;
                if (work.kind == ShaderWork::mesh || settings.colorCount || settings.depthFormat) {
                    throw shader::Error("raster without targets");
                }
                if (work.bindings.viewports.empty()) {
                    return false;
                }
                auto& v = work.bindings.viewports.front();
                if (!(v[0] >= 0 && v[1] >= 0 && v[2] > 0 && v[3] > 0)) {
                    return false;
                }
                width = NSUInteger(std::ceil(std::min(v[0] + v[2], 16384.f)));
                height = NSUInteger(std::ceil(std::min(v[1] + v[3], 16384.f)));
                // gfx.rs::targetless_samples approximates conservative coverage
                // with four sample positions. The pass and PSO must agree.
                key.samples = [metal supportsTextureSampleCount:4] ? 4 : 1;
                return true;
            }
            void fold(const ClearTarget& clear, id<MTLTexture> view) {
                if (clear.flags & 1) {
                    slots[PassPlanner::depthSlot].clear = {clear.depth};
                }
                if (clear.flags & 2) {
                    slots[PassPlanner::stencilSlot].clear = {double(clear.stencil)};
                }
                for (auto& slot : std::span(slots).first(clear.flags ? 0 : 8)) {
                    if (slot.view == view) {
                        slot.clear = clear.color;
                    }
                }
            }
            // The pass is still open for draws that need a larger area.
            void widen(const Pass& other) {
                if (!layers) {
                    width = std::max(width, other.width);
                    height = std::max(height, other.height);
                }
            }
            static void attach(MTLRenderPassAttachmentDescriptor* out, const Slot& slot) {
                out.texture = slot.view;
                out.loadAction = slot.clear ? MTLLoadActionClear : MTLLoadActionLoad;
                out.storeAction = MTLStoreActionStore;
            }
            MTLRenderPassDescriptor* descriptor() const {
                auto desc = [MTLRenderPassDescriptor renderPassDescriptor];
                desc.renderTargetArrayLength = layers;
                for (unsigned i = 0; i < 8; ++i) {
                    if (slots[i].view) {
                        attach(desc.colorAttachments[i], slots[i]);
                        auto c = slots[i].clear.value_or(ClearColor{});
                        desc.colorAttachments[i].clearColor =
                            MTLClearColorMake(c[0], c[1], c[2], c[3]);
                    }
                }
                if (auto& depth = slots[PassPlanner::depthSlot]; depth.view) {
                    attach(desc.depthAttachment, depth);
                    desc.depthAttachment.clearDepth = depth.clear ? depth.clear->front() : 1;
                }
                if (auto& stencil = slots[PassPlanner::stencilSlot]; stencil.view) {
                    attach(desc.stencilAttachment, stencil);
                    desc.stencilAttachment.clearStencil =
                        stencil.clear ? uint32_t(stencil.clear->front()) : 0;
                }
                if (!layers) {
                    desc.renderTargetWidth = width;
                    desc.renderTargetHeight = height;
                    desc.defaultRasterSampleCount = key.samples;
                }
                return desc;
            }
        };
        bool targets(const ShaderWork& work, Pass& p) {
            auto& b = work.bindings;
            p.key.rectangle = b.topology == 17;
            for (unsigned i = 0; i < 8; i++) {
                auto& a = b.colors[i];
                if (!a.resource) {
                    continue;
                }
                auto tex = device.target(a);
                usePrimary(a.resource->data(), true);
                p.add(i, a, tex);
                p.key.colors[i] = tex.pixelFormat;
            }
            auto& depth = b.depth;
            if (depth.resource) {
                auto tex = device.target(depth);
                usePrimary(depth.resource->data(), true);
                p.add(PassPlanner::depthSlot, depth, tex);
                p.key.depth = tex.pixelFormat;
                if (tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
                    p.add(PassPlanner::stencilSlot, depth, tex);
                    p.key.stencil = tex.pixelFormat;
                }
            }
            return p.width != NSUIntegerMax || p.targetless(work, device.metal_);
        }
        // Two views of one allocation must compare equal in the planner.
        static PassPlanner::Texture allocation(id<MTLTexture> texture) {
            while (id<MTLTexture> parent = texture.parentTexture) {
                texture = parent;
            }
            return (__bridge const void*)texture;
        }
        static PassPlanner::Targets planned(const Pass& p, const GraphicsSettings& settings) {
            PassPlanner::Targets result{{}, p.whole, p.layers, p.key.samples};
            for (size_t i = 0; i < p.slots.size(); ++i) {
                if (auto view = p.slots[i].view) {
                    bool written = i < PassPlanner::depthSlot || writesDepth(settings);
                    result.slots[i] = {(__bridge const void*)view, allocation(view), written};
                }
            }
            return result;
        }
        static bool writesDepth(const GraphicsSettings& settings) {
            return settings.depth[1] || settings.depth[3];
        }
        // State that is not a resource. Absent when the scissor is empty.
        struct RasterState {
            MTLViewport viewport;
            MTLScissorRect scissor;
            std::array<float, 4> factor;
            uint32_t stencil;
            void bind(id<MTLRenderCommandEncoder> enc) const {
                [enc setViewport:viewport];
                [enc setScissorRect:scissor];
                [enc setBlendColorRed:factor[0] green:factor[1] blue:factor[2] alpha:factor[3]];
                [enc setStencilReferenceValue:stencil];
            }
            bool operator==(const RasterState& other) const {
                return !std::memcmp(this, &other, sizeof(*this));
            }
        };
        static std::optional<RasterState> rasterState(const Bindings& b, const Pass& p) {
            if (b.viewports.size() != 1 || b.scissors.size() > 1) {
                throw shader::Error("viewport count");
            }
            RasterState state;
            std::memset(&state, 0, sizeof(state));
            auto& v = b.viewports[0];
            state.viewport = {v[0], v[1], v[2], v[3], v[4], v[5]};
            // An earlier draw of the same pass may have left a smaller one.
            state.scissor = {0, 0, p.width, p.height};
            if (!b.scissors.empty()) {
                auto r = b.scissors[0];
                auto x = std::max(0, r.left), y = std::max(0, r.top);
                auto endX = std::min(int(p.width), r.right),
                     endY = std::min(int(p.height), r.bottom);
                if (endX <= x || endY <= y) {
                    return {};
                }
                state.scissor = {NSUInteger(x), NSUInteger(y), NSUInteger(endX - x),
                                 NSUInteger(endY - y)};
            }
            std::copy_n(b.factor.begin(), 4, state.factor.begin());
            state.stencil = b.stencil;
            return state;
        }
        struct ResolvedBuffer : BufferView {
            DescriptorViews::Words descriptor{};
            uint32_t type = 0, format = 0;
            ResolvedBuffer(uint64_t a, uint32_t len, uint32_t stride, uint32_t tag = 0,
                           uint32_t fmt = 0)
                : BufferView{a, len, stride}, type(tag), format(fmt) {}
            ResolvedBuffer(BufferView v) : BufferView(v) {}
        };
        static ResolvedBuffer inlineBuffer(uint64_t at, unsigned offset) {
            std::array<uint32_t, 4> d{};
            if (!readGuest(at, d)) {
                throw shader::Error("unmapped buffer descriptor");
            }
            auto address = d[0] | (uint64_t(d[1] & 65535) << 32);
            auto stride = d[1] >> 16 & 16383;
            if (d[3] == 0x2403c && d[2] <= UINT32_MAX / 16) {
                ResolvedBuffer result{address, d[2] * 16, 0, 0x2403c};
                result.descriptor = d;
                return result;
            }
            constexpr uint32_t standard =
                4 | (5 << 3) | (6 << 6) | (7 << 9) | (22 << 12) | (1 << 24);
            if ((d[3] & ~(3u << 28)) != standard || d[1] >> 30 ||
                d[2] > UINT32_MAX / std::max(1u, stride)) {
                throw shader::Error(std::format(
                    "unrecognized buffer descriptor offset={} format={} type={} stride={}", offset,
                    d[3] >> 12 & 127, d[3] >> 28, stride));
            }
            ResolvedBuffer result{address, d[2] * std::max(1u, stride), stride, d[3]};
            result.descriptor = d;
            return result;
        }
        struct Prefetch {
            uint32_t counter, table;
            bool outside = false;
        };
        unsigned indexDiagnostics = 0;
        uint32_t indexWord(const ResolvedBuffer& view, const shader::BufferBinding& input,
                           unsigned source, unsigned at, Prefetch* prefetch) {
            // Match generated read32: the whole dword must be in range.
            // A loop's speculative i+1 load can cross the end of the last
            // record. A missing record is not a request for heap slot zero.
            bool outside = !view.address || uint64_t(at) + 4 > view.size;
            uint32_t word = 0;
            if (!outside && view.address <= UINT64_MAX - at && readGuest(view.address + at, word)) {
                return word;
            }
            if (!outside || (device.host_.diagnostic() && indexDiagnostics++ < 12)) {
                auto message = std::format(
                    "descriptor index {} source={} slot={} offset={} address={:#x} size={} "
                    "stride={} table={} iteration={} direct={} heap={} descriptor={}",
                    outside ? "out of bounds" : "unmapped", source, input.slot, at, view.address,
                    view.size, view.layout, prefetch ? int(prefetch->table) : -1,
                    prefetch ? int64_t(prefetch->counter) : -1, input.direct, input.heap,
                    input.offset);
                if (!outside) {
                    throw shader::Error(message);
                }
                std::fprintf(stderr, "%s\n", message.c_str());
            }
            if (prefetch) {
                prefetch->outside = true;
            }
            return 0;
        }
        uint32_t descriptorValue(const Bindings& bindings, bool compute,
                                 const shader::MetalProgram& program,
                                 const shader::DescriptorPath& expression,
                                 Prefetch* prefetch = nullptr) {
            uint32_t initial = prefetch ? prefetch->counter : 0;
            if (!prefetch && expression.user < 128) {
                initial = inlineValues(bindings.stages[compute], program)[expression.user];
            }
            auto readWord = [&](unsigned source, unsigned at) {
                auto& input = program.buffers.at(source);
                auto view = resolveBuffer(bindings, compute, program, input);
                return indexWord(view, input, source, at, prefetch);
            };
            return expression.evaluate(initial, readWord);
        }
        uint32_t descriptorOffset(const Bindings& bindings, bool compute,
                                  const shader::MetalProgram& program, const auto& index,
                                  Prefetch* prefetch = nullptr) {
            return index.offset +
                   descriptorValue(bindings, compute, program, index.index, prefetch);
        }
        static uint64_t heapEntry(const Bindings& b, bool sampler, uint32_t offset) {
            if (!b.heaps[sampler]) {
                throw shader::Error(sampler ? "missing sampler heap" : "missing resource heap");
            }
            auto& heap = b.heaps[sampler]->data();
            auto stride = sampler ? 16u : 32u;
            if (offset % 16 || offset / stride >= heap.descriptors.count) {
                throw shader::Error(std::format("{} index outside heap offset={} count={}",
                                                sampler ? "sampler" : "resource", offset,
                                                heap.descriptors.count));
            }
            return heap.address + offset;
        }
        uint64_t bindingAddress(const Bindings& bindings, bool compute,
                                const shader::MetalProgram& program,
                                const shader::BufferBinding& binding) {
            auto& root = bindings.stages[compute];
            if (binding.heap) {
                return heapEntry(bindings, false,
                                 descriptorOffset(bindings, compute, program, binding));
            }
            if (binding.direct || binding.slot >= root.args.size()) {
                throw shader::Error("missing descriptor table");
            }
            auto& arg = root.args[binding.slot];
            if (!arg.table || !arg.address || arg.address > UINT64_MAX - binding.offset) {
                throw shader::Error("unbound descriptor table");
            }
            return arg.address + binding.offset;
        }
        ResolvedBuffer directBuffer(const StageArguments& root, unsigned slot) {
            if (slot >= root.args.size() || root.args[slot].table ||
                !root.args[slot].values.empty()) {
                throw shader::Error(std::format("invalid direct root buffer slot={}", slot));
            }
            auto address = root.args[slot].address;
            // A null root SRV/UAV selects the zero-sized view pair, not VA 0.
            if (!address) {
                return {0, 0, 0};
            }
            // The 64 KiB window applies to CBVs only. A raw root SRV/UAV
            // can address the rest of the buffer (mesh data in particular).
            bool constant = root.args[slot].constantBuffer;
            uint64_t size = constant ? 65536u : UINT32_MAX;
            if (auto buffer = device.findBuffer(address, 1)) {
                auto offset = address - reinterpret_cast<uint64_t>(buffer.contents);
                size = std::min<uint64_t>(size, buffer.length - offset);
            } else {
                auto region = nextRegion(address);
                if (!region.readable || region.base > address) {
                    throw shader::Error("unmapped direct buffer");
                }
                auto available = device.metal_.maxBufferLength - address % vm_page_size;
                size = std::min<uint64_t>({size, region.end - address, available});
            }
            return {address, uint32_t(size), 0, constant ? 0x2403cu : 0u};
        }
        ResolvedBuffer resolveBuffer(const Bindings& bindings, bool compute,
                                     const shader::MetalProgram& program,
                                     shader::BufferBinding binding) {
            if (binding.direct) {
                return directBuffer(bindings.stages[compute], binding.slot);
            }
            auto at = bindingAddress(bindings, compute, program, binding);
            auto v = device.views_.lookup(at);
            if (!v) {
                return inlineBuffer(at, binding.offset);
            }
            return heapBuffer(*v);
        }
        // Static table accesses and computed heap indices see the same buffer
        // entry. A texture or empty slot has no buffer view: bind the null
        // page with a zero byte range (native/host.rs::write_null_buffers).
        ResolvedBuffer heapBuffer(const DescriptorViews::View& v) {
            if (v.kind == DescriptorViews::constant) {
                auto cb = v.bufferView(0, 0, 0);
                return {cb.address, cb.address ? cb.size : 0u, 0, cb.type};
            }
            if (auto location = v.structureLocation()) {
                // The probe tracer reads Location as data. It does not get
                // a four-gigabyte mapping starting at the structure.
                ResolvedBuffer result{0, 0, 0};
                result.descriptor = DescriptorViews::Buffer::whole(location, UINT32_MAX).words();
                return result;
            }
            if (!v.isBuffer()) {
                return {0, 0, 0};
            }
            if (v.placed()) {
                auto width = v.words[4] | (uint64_t(v.words[5]) << 32);
                return subrange(v, v.placementAddress(), width);
            }
            auto obj = device.keep(reinterpret_cast<Object*>(v.resource));
            if (!obj || obj->methods != device.resources_.data() ||
                obj->data().resource.dimension != 1) {
                return {0, 0, 0};
            }
            return subrange(v, obj->data().address, obj->data().resource.width);
        }
        static ResolvedBuffer subrange(const DescriptorViews::View& v, uint64_t address,
                                       uint64_t size) {
            if (!address || address > UINT64_MAX - size) {
                return {0, 0, 0};
            }
            auto d = v.descriptor();
            auto fmt = v.described ? d[0] : 0u;
            auto requested = v.bufferView(address, size, copyElement(fmt).bytes);
            // V# reports the requested records, but a shader must not be able
            // to access bytes outside the registered backing allocation.
            uint64_t offset = requested.address - address;
            auto available = offset < size ? size - offset : 0;
            auto unit = std::max(1u, requested.stride);
            auto length = uint32_t(std::min<uint64_t>(requested.size, available / unit * unit));
            if (!requested.stride || d[v.isUav() ? 5 : 7]) {
                fmt = 0;
            }
            ResolvedBuffer result{requested.address, length, requested.stride, requested.type, fmt};
            result.descriptor = requested.words();
            return result;
        }
        ResolvedBuffer resolve(const Bindings& b, const shader::MetalProgram& program,
                               shader::BufferBinding binding) {
            if (binding.vertex) {
                if (binding.offset % 16 || binding.offset / 16 >= b.vertex.size()) {
                    throw shader::Error("invalid vertex slot");
                }
                return b.vertex[binding.offset / 16];
            }
            return resolveBuffer(b, false, program, binding);
        }
        std::map<std::pair<uint64_t, size_t>, id<MTLBuffer>> aliases{};
        BufferSlice shaderSlice(const ResolvedBuffer& view) {
            if (!view.address || !view.size) {
                return {device.nullPage(), 0};
            }
            return mapped(view);
        }
        BufferSlice mapped(BufferView view) {
            uint64_t address = view.address, length = view.size;
            if (!address || !length || address > UINT64_MAX - length) {
                throw shader::Error("invalid buffer view");
            }
            if (auto buffer = device.findBuffer(address, length)) {
                return {buffer, address - reinterpret_cast<uint64_t>(buffer.contents)};
            }
            auto extra = address % vm_page_size;
            auto bytes = (length + extra + vm_page_size - 1) & ~size_t(vm_page_size - 1);
            auto& alias = aliases[{address - extra, bytes}];
            if (!alias) {
                uint8_t sample;
                if (!readGuest(address, sample) || !readGuest(address + length - 1, sample)) {
                    throw shader::Error("unmapped buffer view");
                }
                alias =
                    [device.metal_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(address - extra)
                                                     length:bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
                if (!alias) {
                    throw shader::Error("Metal buffer alias");
                }
            }
            return {alias, extra};
        }
        using InlineValues = std::array<uint32_t, 128>;
        static InlineValues inlineValues(const StageArguments& root,
                                         const shader::MetalProgram& program) {
            InlineValues words{};
            for (auto& c : program.constants) {
                if (c.slot >= root.args.size()) {
                    throw shader::Error("missing root constants");
                }
                auto& arg = root.args[c.slot];
                if (arg.table || arg.address || c.user >= words.size() ||
                    c.words > words.size() - c.user) {
                    throw shader::Error(
                        std::format("invalid root constants slot={} words={} set={}", c.slot,
                                    c.words, arg.values.size()));
                }
                // host.rs::translated_args reads unset trailing dwords as zero.
                auto count = std::min<size_t>(c.words, arg.values.size());
                std::copy_n(arg.values.begin(), count, words.begin() + c.user);
            }
            return words;
        }
        enum class StageSlot : uint8_t { vertex, fragment, mesh, compute };
        // What the draws or dispatches of one encoder bind, in order. Encoder
        // state persists, so a value that is already bound is not recorded
        // again. Objects stay alive here until the encoder has retained them.
        struct BindingList {
            enum Kind : uint8_t { buffer, offset, bytes, image, sampler };
            struct Entry {
                id object;
                size_t offset, size;
                Kind kind;
                StageSlot stage;
                uint8_t index;
            };
            std::vector<Entry> entries{};
            std::vector<uint8_t> data{};
            // Position after the entry that last filled each slot. Inline bytes
            // take a buffer slot.
            std::array<std::array<uint32_t, 192>, 4> held{};
            void forget() {
                held = {};
            }
            uint32_t& holder(Kind kind, StageSlot stage, unsigned index) {
                auto first = kind == image ? 32u : kind == sampler ? 160u : 0u;
                auto limit = kind == image ? 128u : 32u;
                if (index >= limit) {
                    throw shader::Error("Metal binding index");
                }
                return held[size_t(stage)][first + index];
            }
            void push(Kind kind, StageSlot stage, unsigned index, id object, size_t offset,
                      size_t size) {
                holder(kind, stage, index) = uint32_t(entries.size() + 1);
                entries.push_back({object, offset, size, kind, stage, uint8_t(index)});
            }
            void bindBuffer(StageSlot stage, unsigned index, id<MTLBuffer> object, size_t at = 0) {
                auto kind = buffer;
                if (auto last = holder(buffer, stage, index)) {
                    auto& entry = entries[last - 1];
                    if (object && entry.kind != bytes && entry.object == object) {
                        if (entry.offset == at) {
                            return;
                        }
                        kind = offset;
                    }
                }
                push(kind, stage, index, object, at, 0);
            }
            void bindBytes(StageSlot stage, unsigned index, const void* values, size_t size) {
                if (auto last = holder(bytes, stage, index)) {
                    auto& entry = entries[last - 1];
                    if (entry.kind == bytes && entry.size == size &&
                        !std::memcmp(data.data() + entry.offset, values, size)) {
                        return;
                    }
                }
                // Metal copies inline constants from an aligned address.
                auto at = (data.size() + 15) & ~size_t(15);
                data.resize(at + size);
                std::memcpy(data.data() + at, values, size);
                push(bytes, stage, index, nil, at, size);
            }
            void bindObject(Kind kind, StageSlot stage, unsigned index, id object) {
                auto last = holder(kind, stage, index);
                if (!last || entries[last - 1].object != object) {
                    push(kind, stage, index, object, 0, 0);
                }
            }
            void vertex(id<MTLRenderCommandEncoder> enc, const Entry& e) const {
                switch (e.kind) {
                case buffer:
                    return [enc setVertexBuffer:e.object offset:e.offset atIndex:e.index];
                case offset:
                    return [enc setVertexBufferOffset:e.offset atIndex:e.index];
                case bytes:
                    return [enc setVertexBytes:&data[e.offset] length:e.size atIndex:e.index];
                case image:
                    return [enc setVertexTexture:e.object atIndex:e.index];
                case sampler:
                    return [enc setVertexSamplerState:e.object atIndex:e.index];
                }
            }
            void mesh(id<MTLRenderCommandEncoder> enc, const Entry& e) const {
                switch (e.kind) {
                case buffer:
                    return [enc setMeshBuffer:e.object offset:e.offset atIndex:e.index];
                case offset:
                    return [enc setMeshBufferOffset:e.offset atIndex:e.index];
                case bytes:
                    return [enc setMeshBytes:&data[e.offset] length:e.size atIndex:e.index];
                case image:
                    return [enc setMeshTexture:e.object atIndex:e.index];
                case sampler:
                    return [enc setMeshSamplerState:e.object atIndex:e.index];
                }
            }
            void fragment(id<MTLRenderCommandEncoder> enc, const Entry& e) const {
                switch (e.kind) {
                case buffer:
                    return [enc setFragmentBuffer:e.object offset:e.offset atIndex:e.index];
                case offset:
                    return [enc setFragmentBufferOffset:e.offset atIndex:e.index];
                case bytes:
                    return [enc setFragmentBytes:&data[e.offset] length:e.size atIndex:e.index];
                case image:
                    return [enc setFragmentTexture:e.object atIndex:e.index];
                case sampler:
                    return [enc setFragmentSamplerState:e.object atIndex:e.index];
                }
            }
            void replay(id<MTLRenderCommandEncoder> enc, size_t from, size_t to) const {
                for (auto& entry : std::span(entries).subspan(from, to - from)) {
                    if (entry.stage == StageSlot::fragment) {
                        fragment(enc, entry);
                    } else if (entry.stage == StageSlot::mesh) {
                        mesh(enc, entry);
                    } else {
                        vertex(enc, entry);
                    }
                }
            }
            void replay(id<MTLComputeCommandEncoder> enc, size_t from, size_t to) const {
                for (auto& e : std::span(entries).subspan(from, to - from)) {
                    switch (e.kind) {
                    case buffer:
                        [enc setBuffer:e.object offset:e.offset atIndex:e.index];
                        break;
                    case offset:
                        [enc setBufferOffset:e.offset atIndex:e.index];
                        break;
                    case bytes:
                        [enc setBytes:&data[e.offset] length:e.size atIndex:e.index];
                        break;
                    case image:
                        [enc setTexture:e.object atIndex:e.index];
                        break;
                    case sampler:
                        [enc setSamplerState:e.object atIndex:e.index];
                        break;
                    }
                }
            }
        };
        static void rasterConstants(BindingList& list, const Bindings& b,
                                    const shader::MetalProgram& program, StageSlot slot) {
            if (program.constants.empty()) {
                return;
            }
            auto values = inlineValues(b.stages[0], program);
            list.bindBytes(slot, 28, values.data(), sizeof(values));
        }
        static std::array<uint32_t, 8> bufferRange(const ResolvedBuffer& view,
                                                   const BufferSlice& src) {
            auto words = view.descriptor;
            if (!words[3] && view.address && view.size) {
                using Buffer = DescriptorViews::Buffer;
                auto buffer = Buffer::whole(view.address, view.size);
                if (view.type == Buffer::constantType) {
                    buffer = Buffer::constant(view.address, view.size);
                } else if (view.layout) {
                    buffer = {view.address, view.size, view.layout, view.size / view.layout,
                              Buffer::structured};
                }
                words = buffer.words();
            }
            return {uint32_t(src.offset),
                    view.size,
                    view.layout,
                    0,
                    words[0],
                    words[1],
                    words[2],
                    words[3]};
        }
        static ResolvedBuffer attributeBuffer(const Bindings& b,
                                              const GraphicsSettings::Input& attr) {
            if (attr.slot >= b.vertex.size() || attr.instance > 1) {
                throw shader::Error("invalid vertex element slot");
            }
            auto v = b.vertex[attr.slot];
            if (attr.offset >= v.size || v.address > UINT64_MAX - attr.offset) {
                throw shader::Error("invalid vertex element offset");
            }
            return {v.address + attr.offset, v.size - attr.offset, v.layout, 0, attr.format};
        }
        static const GraphicsSettings::Input& attribute(const ShaderWork& work, unsigned row) {
            auto& layout = work.pipeline->data().program->settings.inputs;
            if (row >= layout.size()) {
                throw shader::Error("missing input element");
            }
            return layout[row];
        }
        std::array<uint32_t, 8> shaderRange(const shader::MetalProgram& program, unsigned i,
                                            const ResolvedBuffer& view, const BufferSlice& slice) {
            auto range = bufferRange(view, slice);
            if ((program.formatted >> i) & 1u) {
                range[3] = fetchFormat(view);
                if (!range[3]) {
                    noteTypedUse(program, i, view.format);
                    if (!shader::MetalProgram::packedBufferFormats) {
                        range[1] = 0;
                        range[3] = 0x104;
                    }
                }
            }
            if ((program.writableBuffers >> i) & 1u) {
                bufferWrites.push_back(view);
            }
            return range;
        }
        BufferSlice rasterBuffer(const ShaderWork& work, const shader::MetalProgram& program,
                                 unsigned i, std::array<uint32_t, 8>& range) {
            auto& ref = program.buffers[i];
            auto& b = work.bindings;
            auto view = ref.attribute ? attributeBuffer(b, attribute(work, ref.slot))
                                      : resolve(b, program, ref);
            auto src = shaderSlice(view);
            range = shaderRange(program, i, view, src);
            if (ref.attribute) {
                auto& a = attribute(work, ref.slot);
                range[4] = a.instance;
                range[5] = a.step;
            }
            return src;
        }
        void buffers(const ShaderWork& work, const shader::MetalProgram& program, StageSlot slot) {
            const auto& b = work.bindings;
            auto& list = passWork.bindings;
            rasterConstants(list, b, program, slot);
            if (program.imageWords) {
                auto words = directImageWords(b, false, program);
                list.bindBuffer(slot, 23, words.buffer, words.offset);
            }
            if (program.heapSamplers || program.samplerWords) {
                list.bindBuffer(slot, 25, indexedSamplers(b, program.samplerWords));
            }
            if (program.bufferTable) {
                return rasterBufferTable(work, program, slot);
            }
            std::array<std::array<uint32_t, 8>, 29> ranges{};
            unsigned i = 0;
            for (; i < program.buffers.size(); ++i) {
                auto src = rasterBuffer(work, program, i, ranges.at(i));
                list.bindBuffer(slot, i, src.buffer);
            }
            if (i) {
                list.bindBytes(slot, 30, ranges.data(), i * 32);
            }
        }
        // Counts and sizes come from the GPU, so every indirect record passes
        // through a small filter. All that one barrier admits run together.
        struct Filter {
            BufferSlice input, count, output;
            unsigned records;
            std::array<uint32_t, 4> info;
        };
        void encodeFilters(id<MTLComputeCommandEncoder> enc, std::span<const Filter> filters) {
            [enc setComputePipelineState:device.recordFilter()];
            for (auto& f : filters) {
                [enc setBuffer:f.input.buffer offset:f.input.offset atIndex:0];
                [enc setBuffer:f.count.buffer offset:f.count.offset atIndex:1];
                [enc setBuffer:f.output.buffer offset:f.output.offset atIndex:2];
                [enc setBytes:f.info.data() length:sizeof(f.info) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(f.records, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        struct Batch {
            BufferSlice args;
            unsigned count = 0, stride = 0;
        };
        void countScratch(id<MTLResource> scratch, Owner owner = Owner::descriptor) {
            auto events = device.events_;
            if (!events || !events->enabled()) {
                return;
            }
            auto pending = std::make_shared<Allocation>(*events, owner, scratch.allocatedSize);
            pending->defer();
            [command addCompletedHandler:^(id<MTLCommandBuffer>) {
                (void)events;
                (void)pending;
            }];
        }
        // Filled by the GPU. Metal tracks whole buffers, so a page serves one
        // submission of pending work; sharing it wider would chain passes.
        BufferSlice recordPage{};
        Batch records(const ShaderWork& work, std::vector<Filter>& filters,
                      unsigned multiplier = 1) {
            const auto& r = work.records;
            if (!r.args) {
                return {};
            }
            auto input = device.slice(r.args->data(), r.offset,
                                      uint64_t(r.limit - 1) * r.stride + r.words * 4);
            if (!input.buffer) {
                throw shader::Error("indirect argument buffer");
            }
            auto count = r.counter ? device.slice(r.counter->data(), r.countOffset, 4) : input;
            size_t bytes = uint64_t(r.limit) * r.words * 4;
            if (!count.buffer || bytes > device.metal_.maxBufferLength) {
                throw shader::Error("indirect count buffer");
            }
            device.recordFilter();
            auto output = pageSpace(recordPage, bytes, MTLResourceStorageModePrivate);
            unsigned flags =
                unsigned(bool(r.counter)) | (unsigned(work.kind == ShaderWork::mesh) << 1) |
                (unsigned(work.kind == ShaderWork::draw && work.bindings.topology == 17) << 2);
            filters.push_back(
                {input, count, output, r.limit, {r.stride / 4, r.words, multiplier, flags}});
            return {output, r.limit, 4 * r.words};
        }
        // One resolved draw. Everything that can refuse it has already run.
        struct Call {
            ShaderWork::Kind kind = ShaderWork::draw;
            MTLPrimitiveType type = MTLPrimitiveTypeTriangle;
            BufferSlice index{};
            MTLIndexType indexType = MTLIndexTypeUInt16;
            uint64_t first = 0, count = 0;
            uint32_t instances = 0, base = 0, instance = 0;
            MTLSize groups{};
            unsigned lanes = 0;
            Batch batch{};
            void indirect(id<MTLRenderCommandEncoder> enc, size_t offset) const {
                if (kind == ShaderWork::mesh) {
                    [enc drawMeshThreadgroupsWithIndirectBuffer:batch.args.buffer
                                           indirectBufferOffset:offset
                                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                      threadsPerMeshThreadgroup:MTLSizeMake(lanes, 1, 1)];
                } else if (kind == ShaderWork::draw) {
                    [enc drawPrimitives:type
                              indirectBuffer:batch.args.buffer
                        indirectBufferOffset:offset];
                } else {
                    [enc drawIndexedPrimitives:type
                                     indexType:indexType
                                   indexBuffer:index.buffer
                             indexBufferOffset:index.offset
                                indirectBuffer:batch.args.buffer
                          indirectBufferOffset:offset];
                }
            }
            void encode(id<MTLRenderCommandEncoder> enc) const {
                for (unsigned i = 0; i < batch.count; i++) {
                    indirect(enc, batch.args.offset + size_t(i) * batch.stride);
                }
                if (batch.count) {
                    return;
                }
                if (kind == ShaderWork::mesh) {
                    [enc drawMeshThreadgroups:groups
                        threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(lanes, 1, 1)];
                } else if (kind == ShaderWork::draw) {
                    [enc drawPrimitives:type
                            vertexStart:first
                            vertexCount:count
                          instanceCount:instances
                           baseInstance:base];
                } else {
                    [enc drawIndexedPrimitives:type
                                    indexCount:count
                                     indexType:indexType
                                   indexBuffer:index.buffer
                             indexBufferOffset:index.offset
                                 instanceCount:instances
                                    baseVertex:int32_t(base)
                                  baseInstance:instance];
                }
            }
        };
        static MTLPrimitiveType primitive(uint32_t topology, const char* refused) {
            if (!topology || topology > 5) {
                throw shader::Error(refused);
            }
            return MTLPrimitiveType(topology - 1);
        }
        Call meshCall(const ShaderWork& work, const Batch& batch, unsigned lanes) {
            if (!batch.count && work.args[3]) {
                throw shader::Error("mesh dispatch flags");
            }
            return {.kind = ShaderWork::mesh,
                    .groups = MTLSizeMake(work.args[0], work.args[1], work.args[2]),
                    .lanes = lanes,
                    .batch = batch};
        }
        // Each rectangle is three guest vertices, drawn as two triangles.
        Call rectangleCall(const ShaderWork& work, const Batch& batch) {
            auto [count, instances, first, base, instance] = work.args;
            if (!batch.count && count % 3) {
                throw shader::Error("incomplete rectangle");
            }
            uint32_t start = batch.count ? 0 : first;
            passWork.bindings.bindBytes(StageSlot::vertex, 29, &start, sizeof(start));
            return {.count = 2ull * count, .instances = instances, .base = base, .batch = batch};
        }
        Call indexedCall(const ShaderWork& work, const Batch& batch) {
            auto [count, instances, first, base, instance] = work.args;
            auto& view = work.bindings.index;
            auto type = primitive(work.bindings.topology,
                                  batch.count ? "indirect topology" : "unsupported topology");
            auto size = view.layout == 57 ? 2u : 4u;
            if (size == 4 && view.layout != 42) {
                throw shader::Error(batch.count ? "indirect index format" : "invalid index range");
            }
            auto index = mapped(view);
            if (!batch.count) {
                if (uint64_t(first) + count > view.size / size) {
                    throw shader::Error("invalid index range");
                }
                index.offset += size_t(first) * size;
            }
            return {.kind = ShaderWork::indexed,
                    .type = type,
                    .index = index,
                    .indexType = size == 2 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32,
                    .count = count,
                    .instances = instances,
                    .base = base,
                    .instance = instance,
                    .batch = batch};
        }
        Call resolveCall(const ShaderWork& work, const Batch& batch, unsigned lanes) {
            if (work.kind == ShaderWork::mesh) {
                return meshCall(work, batch, lanes);
            }
            if (work.kind == ShaderWork::indexed) {
                return indexedCall(work, batch);
            }
            if (work.bindings.topology == 17) {
                return rectangleCall(work, batch);
            }
            auto [count, instances, first, base, instance] = work.args;
            return {.type = primitive(work.bindings.topology,
                                      batch.count ? "indirect topology" : "unsupported topology"),
                    .first = first,
                    .count = count,
                    .instances = instances,
                    .base = base,
                    .batch = batch};
        }
        uint64_t drawCount = 0;
        id<MTLSamplerState> dynamicSampler(uint64_t address, bool comparison, bool argumentBuffer) {
            auto v = device.views_.lookup(address);
            if (!v) {
                throw shader::Error("unresolved sampler heap entry");
            }
            return samplerState(*v, comparison, argumentBuffer);
        }
        id<MTLSamplerState> samplerState(const DescriptorViews::View& v, bool comparison,
                                         bool argumentBuffer) {
            bool console = v.kind == DescriptorViews::consoleSampler;
            if (!console && v.kind != DescriptorViews::sampler) {
                throw shader::Error("not a sampler descriptor");
            }
            std::scoped_lock lock(device.samplerLock_);
            auto& state = device.samplers_[{v, comparison, argumentBuffer}];
            if (!state) {
                state = heapSampler(device.metal_, v.words, console, comparison, argumentBuffer);
            }
            return state;
        }
        void samplerHeap(const Bindings& b, const shader::MetalProgram& program, bool compute,
                         const auto& bind) {
            unsigned slot = 15;
            for (auto& index : program.samplerIndices) {
                auto offset = descriptorOffset(b, compute, program, index);
                auto address = heapEntry(b, true, offset);
                bool comparison = (program.comparisonSamplers >> slot) & 1u;
                bind(dynamicSampler(address, comparison, false), slot--);
            }
        }
        struct FragmentTable {
            BufferSlice storage;
            unsigned slot;
            bool writable;
            std::vector<id<MTLTexture>> textures{};
        };
        // Each command owns a small arena. No CPU reuse or wait on in-flight tables.
        BufferSlice tablePage{};
        NSMutableSet* indirectResources = nil;
        void retainIndirect() {
            if (!indirectResources) {
                indirectResources = [NSMutableSet new];
                auto retained = indirectResources;
                [command addCompletedHandler:^(id<MTLCommandBuffer>) { (void)retained; }];
            }
        }
        BufferSlice pageSpace(BufferSlice& page, size_t bytes, MTLResourceOptions options) {
            auto size = (bytes + 15) & ~size_t(15);
            if (size > page.buffer.length - page.offset) {
                auto buffer = [device.metal_ newBufferWithLength:std::max<size_t>(size, 16384)
                                                         options:options];
                if (!buffer) {
                    throw shader::Error("argument table allocation");
                }
                countScratch(buffer);
                page = {buffer, 0};
            }
            auto result = page;
            page.offset += size;
            return result;
        }
        BufferSlice tableSpace(uint32_t count, size_t stride = sizeof(MTLResourceID)) {
            static_assert(sizeof(MTLResourceID) == 8);
            auto size = size_t(std::max(count, 1u)) * stride;
            if (size > device.metal_.maxBufferLength) {
                throw shader::Error("argument table too large");
            }
            return pageSpace(tablePage, size, MTLResourceStorageModeShared);
        }
        MTLResourceID loopResource(const Bindings& b, const shader::MetalProgram& program,
                                   const shader::LoopBinding& loop, uint32_t i,
                                   FragmentTable& table) {
            Prefetch prefetch{i, loop.buffer};
            auto offset = descriptorOffset(b, false, program, loop.image.origin, &prefetch);
            if (prefetch.outside) {
                return {};
            }
            auto address = heapEntry(b, loop.sampler, offset);
            if (loop.sampler) {
                auto sampler = dynamicSampler(address, loop.image.comparison, true);
                [indirectResources addObject:sampler];
                return sampler.gpuResourceID;
            }
            auto texture = imageTexture(address, loop.image);
            if (!texture) {
                return {};
            }
            [indirectResources addObject:texture];
            table.textures.push_back(texture);
            return texture.gpuResourceID;
        }
        std::vector<FragmentTable> fragmentTables(const Bindings& b,
                                                  const shader::MetalProgram& program) {
            if (program.loopBindings.empty()) {
                return {};
            }
            retainIndirect();
            std::vector<FragmentTable> tables;
            tables.reserve(program.loopBindings.size());
            for (auto& loop : program.loopBindings) {
                auto first = descriptorValue(b, false, program, loop.first);
                auto stop = descriptorValue(b, false, program, loop.end);
                auto count = stop > first ? stop - first : 0u;
                auto storage = tableSpace(count);
                auto& table =
                    tables.emplace_back(FragmentTable{storage, loop.buffer, loop.image.writable});
                auto ids = reinterpret_cast<MTLResourceID*>(
                    static_cast<uint8_t*>(storage.buffer.contents) + storage.offset);
                ids[0] = {};
                // The shader only follows the i+1 prefetch when i+1 < limit.
                // Keep the table dense without evaluating the dead heap index.
                auto limit = loop.nextLimit && count
                                 ? descriptorValue(b, false, program, *loop.nextLimit)
                                 : UINT32_MAX;
                for (auto i = first; i < stop; ++i) {
                    if (loop.nextLimit && i + 1 >= limit) {
                        ids[i - first] = {};
                        continue;
                    }
                    ids[i - first] = loopResource(b, program, loop, i, table);
                }
            }
            return tables;
        }
        void rasterResources(const Bindings& b, const RenderPipeline& render, StageSlot geometry) {
            auto& list = passWork.bindings;
            for (auto stage : {StageSlot::fragment, geometry}) {
                bool fragment = stage == StageSlot::fragment;
                auto bind = [&](id<MTLSamplerState> state, unsigned i) {
                    list.bindObject(BindingList::sampler, stage, i, state);
                };
                auto fixed = render.samplers(fragment);
                for (unsigned i = 0; i < fixed.size(); ++i) {
                    bind(fixed[i], i);
                }
                samplerHeap(b, render.stage(fragment), false, bind);
            }
            if (render.stage(true).quadSampleMask) {
                uint32_t mask = shader::quadMask(b.sampleMask);
                list.bindBytes(StageSlot::fragment, 29, &mask, sizeof(mask));
            }
        }
        bool putOff = false;
        CompiledWork compiled(const ShaderWork& work, const RenderVariant& key = {}) {
            auto& data = work.pipeline->data();
            std::scoped_lock lock(data.lock);
            auto state =
                device.compiler_.acquire(data.compilation, data.program, device.frame_.load(), key);
            if (!state) {
                putOff = true;
                device.deferred_.add(work);
            }
            return state;
        }
        struct HeapTable {
            id<MTLBuffer> data = nil;
            // useResources takes a non-owning C array. Keep its unique objects
            // alive in the command's completion block, not just this encoder.
            using Resources = std::vector<__unsafe_unretained id<MTLResource>>;
            Resources resources{}, writable{};
            NSMutableSet* retained = nil;
            void add(id<MTLResource> resource, bool canWrite = false) {
                if (![retained containsObject:resource]) {
                    [retained addObject:resource];
                    (canWrite ? writable : resources).push_back(resource);
                }
            }
        };
        struct HeapMirror {
            DescriptorViews::Snapshot slots;
            HeapTable buffers, textures;
            std::set<uint32_t> visited;
            // Allocations that the texture table has ever exposed.
            PassPlanner::Table shown;
            std::map<unsigned, uint32_t> untyped;
            std::vector<BufferView> writes;
            bool published = false, allBuffers = false;
        };
        // Resources that shaders reach through tables. An encoder declares them
        // once, before its first command, however many commands share them.
        struct Residency {
            struct Table {
                const HeapTable* table;
                unsigned slot;
                MTLResourceUsage usage;
                MTLRenderStages stages;
                bool operator==(const Table&) const = default;
            };
            using Access = std::pair<MTLResourceUsage, MTLRenderStages>;
            std::vector<Table> tables{};
            std::map<Access, HeapTable::Resources> single{};
            std::set<std::pair<Access, const void*>> seen{};
            void add(const Table& use) {
                if (std::ranges::find(tables, use) == tables.end()) {
                    tables.push_back(use);
                }
            }
            void add(id<MTLResource> resource, MTLResourceUsage usage, MTLRenderStages stages) {
                Access access{usage, stages};
                if (seen.emplace(access, (__bridge const void*)resource).second) {
                    single[access].push_back(resource);
                }
            }
            void declare(const auto& use) const {
                for (auto& t : tables) {
                    declareHeap(*t.table, t.slot, t.usage, [&](const auto& views, auto usage) {
                        use(views, usage, t.stages);
                    });
                }
                for (auto& [access, resources] : single) {
                    use(resources, access.first, access.second);
                }
            }
        };
        static constexpr MTLRenderStages renderStage(StageSlot stage) {
            constexpr MTLRenderStages stages[] = {MTLRenderStageVertex, MTLRenderStageFragment,
                                                  MTLRenderStageMesh, 0};
            return stages[size_t(stage)];
        }
        struct Draw {
            // Owns the settings that the pipeline's fixed state comes from.
            std::shared_ptr<Object> owner;
            CompiledWork pipeline;
            RasterState state;
            Call call;
            size_t bindings;
        };
        struct PassWork {
            Pass pass;
            std::vector<Filter> filters{};
            std::vector<Draw> draws{};
            BindingList bindings{};
            Residency residency{};
            bool open = false;
        } passWork{};
        struct Dispatch {
            std::shared_ptr<Object> owner;
            CompiledWork pipeline;
            MTLSize grid{}, group{};
            // The grid counts threads instead of groups.
            bool threads = false;
            Batch batch;
            size_t bindings;
            void encode(id<MTLComputeCommandEncoder> enc) const {
                for (unsigned i = 0; i < batch.count; i++) {
                    [enc dispatchThreadgroupsWithIndirectBuffer:batch.args.buffer
                                           indirectBufferOffset:batch.args.offset +
                                                                size_t(i) * batch.stride
                                          threadsPerThreadgroup:group];
                }
                if (batch.count) {
                    return;
                }
                if (threads) {
                    [enc dispatchThreads:grid threadsPerThreadgroup:group];
                } else {
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
                }
            }
        };
        // Dispatches between two guest barriers. They may overlap.
        struct DispatchGroup {
            std::vector<Filter> filters{};
            std::vector<Dispatch> dispatches{};
        };
        struct ComputeWork {
            std::vector<DispatchGroup> groups{};
            BindingList bindings{};
            Residency residency{};
            DispatchGroup& start() {
                // Filters bind their own buffers before the group's dispatches.
                bindings.forget();
                return groups.emplace_back();
            }
        } computeWork{};
        PassPlanner planner{};
        struct WaitingClear {
            ClearTarget action;
            id<MTLTexture> view;
        };
        std::map<unsigned, WaitingClear> waitingClears{};
        void lost(const char* what) const {
            if (device.host_.diagnostic()) {
                std::fprintf(stderr, "Metal refused pending %s\n", what);
            }
        }
        id<MTLComputeCommandEncoder> concurrentEncoder() {
            auto enc = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) {
                lost("compute work");
            }
            device.planned_.compute.fetch_add(1, std::memory_order_relaxed);
            return enc;
        }
        void encodeGroup(id<MTLComputeCommandEncoder> enc, const DispatchGroup& group,
                         size_t& bound) {
            if (!group.filters.empty()) {
                encodeFilters(enc, group.filters);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            const ComputePipeline* current = nullptr;
            for (auto& work : group.dispatches) {
                if (current != work.pipeline.compute.get()) {
                    current = work.pipeline.compute.get();
                    [enc setComputePipelineState:current->state];
                }
                computeWork.bindings.replay(enc, bound, work.bindings);
                bound = work.bindings;
                work.encode(enc);
            }
        }
        void encodeCompute() {
            auto enc = concurrentEncoder();
            auto& first = computeWork.groups.front();
            if (!first.dispatches.empty()) {
                device.labelWork(enc, *first.dispatches.front().owner->data().program);
            }
            computeWork.residency.declare([&](const auto& views, auto usage, MTLRenderStages) {
                [enc useResources:views.data() count:views.size() usage:usage];
            });
            size_t bound = 0;
            for (auto& group : computeWork.groups) {
                if (&group != &first) {
                    // The concurrent encoder orders nothing by itself.
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                }
                encodeGroup(enc, group, bound);
            }
            [enc endEncoding];
            computeWork = {};
        }
        static void bindFixed(id<MTLRenderCommandEncoder> enc, const Draw& draw, const Draw* last) {
            auto& pipeline = draw.pipeline;
            if (!last || last->pipeline.variant != pipeline.variant) {
                [enc setRenderPipelineState:pipeline.variant];
            }
            if (!last || last->owner != draw.owner || last->pipeline.render != pipeline.render) {
                pipeline.render->bind(enc, draw.owner->data().program->settings);
            }
            if (!last || last->state != draw.state) {
                draw.state.bind(enc);
            }
        }
        void encodeDraws(id<MTLRenderCommandEncoder> enc) {
            passWork.residency.declare([&](const auto& views, auto usage, MTLRenderStages stages) {
                [enc useResources:views.data() count:views.size() usage:usage stages:stages];
            });
            const Draw* last = nullptr;
            size_t bound = 0;
            for (auto& draw : passWork.draws) {
                bindFixed(enc, draw, last);
                passWork.bindings.replay(enc, bound, draw.bindings);
                bound = draw.bindings;
                draw.call.encode(enc);
                last = &draw;
            }
        }
        void encodePass() {
            if (!passWork.filters.empty()) {
                auto enc = concurrentEncoder();
                encodeFilters(enc, passWork.filters);
                [enc endEncoding];
            }
            auto enc = [command renderCommandEncoderWithDescriptor:passWork.pass.descriptor()];
            if (!enc) {
                lost("draws");
            }
            device.planned_.passes.fetch_add(1, std::memory_order_relaxed);
            if (!passWork.draws.empty()) {
                device.labelWork(enc, *passWork.draws.front().owner->data().program);
            }
            encodeDraws(enc);
            [enc endEncoding];
            passWork = {};
        }
        // Encodes pending dispatches and draws. Clears of other textures wait
        // for a pass that can absorb them.
        void submit() {
            if (computeWork.groups.empty() && !passWork.open) {
                return;
            }
            endBlit();
            if (!computeWork.groups.empty()) {
                encodeCompute();
            }
            if (passWork.open) {
                encodePass();
            }
            recordPage = {};
            planner.submitted();
        }
        void encodeClears(std::span<const unsigned> ids) {
            for (auto id : ids) {
                auto clear = waitingClears.extract(id);
                endBlit();
                device.planned_.passes.fetch_add(1, std::memory_order_relaxed);
                if (!clear.mapped().action.encode(command, clear.mapped().view)) {
                    lost("clear");
                }
            }
        }
        // For work that may look at any texture.
        void flush() {
            submit();
            encodeClears(planner.takeClears());
        }
        void follow(const PassPlanner::Step& step) {
            if (step.submit) {
                submit();
            }
            encodeClears(step.early);
        }
        void openPass(const Pass& pass, std::span<const unsigned> folded) {
            passWork.pass = pass;
            passWork.open = true;
            for (auto id : folded) {
                auto clear = waitingClears.extract(id);
                passWork.pass.fold(clear.mapped().action, clear.mapped().view);
            }
        }
        // What a shader could touch, for the planner. Heap slots are chosen on
        // the GPU, so those count as everything the heap table exposes.
        static void observe(PassPlanner::Access& access, const shader::MetalProgram& program,
                            std::span<const id<MTLTexture>> images, const HeapMirror* heap) {
            for (auto image : images) {
                if (image) {
                    access.textures.push_back(allocation(image));
                }
            }
            auto writes = &shader::ImageBinding::writable;
            access.stores |= program.writableBuffers || program.heapBufferWrites ||
                             program.globalWrites || std::ranges::any_of(program.images, writes) ||
                             std::ranges::any_of(program.heapTextures, writes);
            if (heap && !program.heapTextures.empty()) {
                access.tables.push_back(&heap->shown);
            }
        }
        static PassPlanner::Access tableAccess(std::span<const FragmentTable> tables) {
            PassPlanner::Access access;
            for (auto& table : tables) {
                access.stores |= table.writable;
                for (auto texture : table.textures) {
                    access.textures.push_back(allocation(texture));
                }
            }
            return access;
        }
        void raster(const ShaderWork& work) {
            auto& data = work.pipeline->data();
            auto& b = work.bindings;
            Pass p;
            if (!targets(work, p)) {
                return;
            }
            auto prepared = compiled(work, p.key);
            if (!prepared) {
                return;
            }
            auto& render = *prepared.render;
            auto& settings = data.program->settings;
            bool mesh = work.kind == ShaderWork::mesh;
            if (mesh != (render.meshThreads() != 0)) {
                throw shader::Error("mesh pipeline mismatch");
            }
            twinTables(b, render.stage(false), &render.stage(true));
            auto textures = sampledImages(b, false, render.stage(true));
            auto geometry = sampledImages(b, false, render.stage(false));
            auto heap = prepareHeap(b, render.stage(false), false);
            auto fragmentHeap = prepareHeap(b, render.stage(true), false, true);
            auto tables = fragmentTables(b, render.stage(true));
            auto state = rasterState(b, p);
            if (!state) {
                return;
            }
            auto access = tableAccess(tables);
            observe(access, render.stage(true), textures, fragmentHeap);
            observe(access, render.stage(false), geometry, heap);
            auto step = planner.draw(planned(p, settings), access);
            follow(step);
            if (step.begin) {
                openPass(p, step.folded);
            }
            passWork.pass.widen(p);
            auto batch = records(work, passWork.filters);
            auto stage = mesh ? StageSlot::mesh : StageSlot::vertex;
            bindImages(textures, StageSlot::fragment);
            bindImages(geometry, stage);
            rasterResources(b, render, stage);
            bindHeap(passWork, heap, render.stage(false), stage);
            bindHeap(passWork, fragmentHeap, render.stage(true), StageSlot::fragment);
            buffers(work, render.stage(false), stage);
            buffers(work, render.stage(true), StageSlot::fragment);
            bindTables(tables);
            auto call = resolveCall(work, batch, render.meshThreads());
            passWork.draws.push_back({work.pipeline, std::move(prepared), *state, std::move(call),
                                      passWork.bindings.entries.size()});
            ++drawCount;
            publishTwins();
            markAttachments(b, settings);
        }
        void bindImages(std::span<const id<MTLTexture>> images, StageSlot stage) {
            for (unsigned i = 0; i < images.size(); ++i) {
                passWork.bindings.bindObject(BindingList::image, stage, i, images[i]);
            }
        }
        void bindTables(std::span<const FragmentTable> tables) {
            for (auto& table : tables) {
                passWork.bindings.bindBuffer(StageSlot::fragment, table.slot, table.storage.buffer,
                                             table.storage.offset);
                auto usage = table.writable ? MTLResourceUsageRead | MTLResourceUsageWrite
                                            : MTLResourceUsageRead;
                for (auto texture : table.textures) {
                    passWork.residency.add(texture, usage, MTLRenderStageFragment);
                }
            }
        }
        static void markAttachments(const Bindings& b, const GraphicsSettings& settings) {
            for (auto& color : b.colors) {
                if (color.resource) {
                    color.resource->data().gpuOwned = true;
                }
            }
            if (b.depth.resource && writesDepth(settings)) {
                b.depth.resource->data().gpuOwned = true;
            }
        }
        DescriptorViews::View descriptor(uint64_t at, shader::BufferBinding ref) {
            auto view = device.views_.lookup(at);
            if (!view) {
                throw shader::Error(std::format("unresolved compute descriptor slot {} offset {}",
                                                ref.slot, ref.offset));
            }
            return *view;
        }
        // gfx.rs::upload_texture_raw. The first upload cannot race an old
        // draw. One CPU scratch mip serves the entire submission instead of
        // retaining an MTLBuffer for every level until the command completes.
        std::vector<uint8_t> mipScratch{};
        void replaceMip(id<MTLTexture> tex, const TextureAddress& addr, unsigned n,
                        std::span<const uint8_t> src) {
            size_t pitch = size_t(addr.width) * addr.bytes;
            auto slice = pitch * addr.height;
            mipScratch.resize(slice * addr.depth);
            if (!detileTexture(addr, src.data(), src.size(), mipScratch.data(), pitch)) {
                throw shader::Error("swizzle outside texture");
            }
            auto depth = tex.textureType == MTLTextureType3D ? addr.depth : 1u;
            auto region = MTLRegionMake3D(0, 0, 0, std::max(tex.width >> n, 1UL),
                                          std::max(tex.height >> n, 1UL), depth);
            bool line =
                tex.textureType == MTLTextureType1D || tex.textureType == MTLTextureType1DArray;
            for (unsigned k = 0; k < tex.arrayLength; k++) {
                [tex replaceRegion:region
                       mipmapLevel:n
                             slice:k
                         withBytes:mipScratch.data() + k * slice
                       bytesPerRow:line ? 0 : pitch
                     bytesPerImage:line ? 0 : slice];
            }
        }
        void blitMip(id<MTLTexture> tex, const TextureAddress& addr, unsigned n,
                     std::span<const uint8_t> src) {
            auto pitch = (size_t(addr.width) * addr.bytes + 255) & ~size_t(255);
            auto slice = pitch * addr.height;
            auto buf =
                allocateBuffer(device.metal_, device.events_, Owner::upload, slice * addr.depth);
            if (!buf) {
                throw shader::Error("texture staging memory");
            }
            if (!detileTexture(addr, src.data(), src.size(), static_cast<uint8_t*>(buf.contents),
                               pitch)) {
                throw shader::Error("swizzle outside texture");
            }
            // Ahead of the pending work. The bytes are the guest's as of now,
            // and nothing pending has written a texture that is still uploaded.
            if (!openBlit()) {
                throw shader::Error("texture upload blit");
            }
            auto depth = tex.textureType == MTLTextureType3D ? addr.depth : 1u;
            auto size =
                MTLSizeMake(std::max(tex.width >> n, 1UL), std::max(tex.height >> n, 1UL), depth);
            for (unsigned k = 0; k < tex.arrayLength; k++) {
                [blit copyFromBuffer:buf
                           sourceOffset:k * slice
                      sourceBytesPerRow:pitch
                    sourceBytesPerImage:depth > 1 ? slice : 0
                             sourceSize:size
                              toTexture:tex
                       destinationSlice:k
                       destinationLevel:n
                      destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
        }
        void uploadMip(const Payload& data, id<MTLTexture> tex, const TextureLayout& layout,
                       std::span<const uint8_t> src, unsigned n, bool direct) {
            TextureAddress addr(data.resource, layout, 0, n);
            if (!addr.width || !addr.depth || !addr.height || !addr.bytes ||
                addr.bytes > layout.size || tex.arrayLength > addr.depth) {
                throw shader::Error("unknown compute texture swizzle");
            }
            if (direct) {
                replaceMip(tex, addr, n - data.droppedLevels, src);
            } else {
                blitMip(tex, addr, n - data.droppedLevels, src);
            }
            if (device.events_) {
                device.events_->upload(size_t(addr.width) * addr.bytes * addr.height * addr.depth);
            }
        }
        // A finer placement can replace the parent while an earlier draw
        // still reads a cached view. Account that allocation until retirement.
        std::set<std::shared_ptr<TextureCharge>> usedTextures{};
        std::set<const Payload*> checked{};
        bool alreadyChecked(Payload& data, unsigned firstShown) {
            return !checked.emplace(&data).second && data.probe.loaded &&
                   firstShown >= data.probe.first;
        }
        uint64_t serial = ++device.syncSerial_;
        void touchTexture(Payload& data, bool heapRead, bool unordered) {
            data.used = std::max(data.used, serial);
            if (heapRead) {
                data.heapRead = std::max(data.heapRead, serial);
            }
            data.everUnordered |= unordered;
            if (data.textureBytes) {
                usedTextures.insert(data.textureBytes);
            }
        }
        void initializeTexture(Payload& data, id<MTLTexture> tex, unsigned firstShown = 0,
                               bool heapRead = false, bool unordered = false) {
            std::scoped_lock lock(data.lock);
            touchTexture(data, heapRead, unordered);
            if (data.gpuOwned || data.texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
                return;
            }
            auto& probe = data.probe;
            // A second view in this list can expose finer mips. Never let a
            // prior narrow check skip their upload, or a later view shrink it.
            bool repeat = alreadyChecked(data, firstShown);
            if (repeat && !textureWrittenSince(probe.cursor, data.address, probe.residentBytes)) {
                return;
            }
            TextureLayout layout{};
            if (!textureLayout(data.resource, layout) || layout.count != 1 ||
                layout.size > device.metal_.maxBufferLength) {
                throw shader::Error("unsupported texture layout");
            }
            auto [first, bytes] = layout.residentMips(std::min(firstShown, probe.first));
            layout.size = bytes;
            bool direct = probe.first == UINT32_MAX && tex.storageMode == MTLStorageModeShared;
            if (first < probe.first) {
                probe.first = first;
                probe.loaded = false;
            }
            std::vector<uint8_t> snapshot;
            if (!probe.changed(data.resource, layout, data.address, snapshot, repeat)) {
                return;
            }
            Interval timer(device.events_.get(), Stage::upload, device.frame_.load());
            probe.loaded = false;
            for (unsigned n = first; n < layout.levels; n++) {
                uploadMip(data, tex, layout, snapshot, n, direct);
            }
            probe.loaded = true;
            if (data.twin) {
                data.twin->newer = data.twin->primary;
            }
        }
        id<MTLTexture> imageTexture(uint64_t address, const shader::ImageBinding& ref) {
            auto v = descriptor(address, ref.origin);
            try {
                return resolveImage(v, ref);
            } catch (const shader::Error& e) {
                auto d = v.descriptor();
                throw shader::Error(std::format("{} (slot={} offset={} heap={} write={} dim={} "
                                                "kind={} format={} view={} mip={} null={})",
                                                e.what(), ref.origin.slot, ref.origin.offset,
                                                ref.origin.heap, ref.writable, ref.dimension,
                                                unsigned(v.kind), d[0], d[1], d[v.isUav() ? 2 : 4],
                                                !v.placed() && !v.resource));
            }
        }
        static unsigned firstShown(const Payload& data, const DescriptorViews::View& v,
                                   const shader::ImageBinding& ref) {
            if (!data.sampledPlacement || v.isUav() || ref.writable || ref.comparison ||
                !v.described) {
                return 0;
            }
            auto first = v.imageRange()->first;
            if (first >= mipCount(data.resource)) {
                throw shader::Error("placed view mip out of range");
            }
            return first;
        }
        // A late UINT alias of a packed UAV can follow GPU writes in this
        // very command. Copy all subresources through the UINT view, in order,
        // and keep both physical allocations alive through command completion.
        id<MTLTexture> atomicTexture(Payload& data, uint32_t format) {
            std::scoped_lock lock(data.lock);
            auto old = data.texture;
            if (!(data.resource.flags & 4)) {
                throw shader::Error("missing atomic UAV texture usage");
            }
            if (!old) {
                device.allocateTexture(data, format, 0);
                return data.texture;
            }
            // newTexture always requests ShaderAtomic for UINT UAV parents.
            // Metal need not report that creation hint back in texture.usage.
            if (old.pixelFormat == pixelFormat(format)) {
                return old;
            }
            if (!canView(old.pixelFormat, pixelFormat(format))) {
                throw shader::Error("incompatible atomic texture format");
            }
            auto source = [old newTextureViewWithPixelFormat:pixelFormat(format)];
            flush();
            if (!source || !openBlit() || data.droppedLevels) {
                throw shader::Error("incompatible atomic UAV backing");
            }
            if (data.textureBytes) {
                usedTextures.insert(data.textureBytes);
            }
            auto probe = data.probe;
            device.allocateTexture(data, format, 0);
            data.probe = probe;
            [blit copyFromTexture:source toTexture:data.texture];
            return data.texture;
        }
        id<MTLTexture> shaderTexture(Payload& data, uint32_t format, unsigned first,
                                     const shader::ImageBinding& ref) {
            if (ref.atomic) {
                auto required = ref.wideAtomic ? MTLPixelFormatRG32Uint : MTLPixelFormatR32Uint;
                if (pixelFormat(format) != required) {
                    throw shader::Error(
                        std::format("invalid atomic UAV format={} resource={} flags={:#x}", format,
                                    data.resource.format, data.resource.flags));
                }
                return atomicTexture(data, format);
            }
            // The first user of a resource does not choose its backing. A
            // comparison read of a colour resource uses a depth twin below.
            return device.texture(data, targetStorageFormat(data.resource), first);
        }
        static void checkTextureUsage(id<MTLTexture> tex, MTLPixelFormat format,
                                      const shader::ImageBinding& ref) {
            if (ref.writable && !(tex.usage & MTLTextureUsageShaderWrite)) {
                throw shader::Error("missing UAV texture usage");
            }
            if (ref.atomic && tex.pixelFormat != format) {
                throw shader::Error("atomic UAV parent format mismatch");
            }
        }
        // native/host.rs::Decoded::Image: clear the entry for a D3D12
        // null texture. A one-texel substitute would report a nonzero size.
        static bool nullImage(const DescriptorViews::View& v) {
            return !v.resource && v.described &&
                   (v.kind == DescriptorViews::shader || v.kind == DescriptorViews::unordered) &&
                   v.descriptor()[1] >= 2 && v.descriptor()[1] <= 10;
        }
        struct ImageSource {
            id<MTLTexture> texture;
            MTLPixelFormat format;
            bool plane = false;
        };
        // The native twin is driven by bound tables and attachments. Merely
        // publishing a GPU-indexed slot must not copy or claim a plane.
        void useImageSide(Payload& data, DepthTwin::Side side, bool writes, bool indexed) {
            if (data.twin->primary == DepthTwin::depth && (indexed || &data == boundDepth)) {
                return;
            }
            synchronize(data, side, writes);
        }
        ImageSource imageSource(Payload& data, id<MTLTexture> base, const DescriptorViews::View& v,
                                const shader::ImageBinding& ref, uint32_t format, bool indexed) {
            auto plane = ref.comparison ? std::nullopt : twinView(base.pixelFormat, v);
            auto requested = pixelFormat(format);
            bool comparison = ref.comparison && !depthFormat(base.pixelFormat);
            std::scoped_lock lock(data.lock);
            if (!data.twin && (comparison || (plane && v.isUav()))) {
                makeTwin(data, base, requested);
            }
            if (data.twin && plane) {
                useImageSide(data, DepthTwin::color, v.isUav(), indexed);
                return {data.twin->planes[plane->plane], pixelFormat(plane->format), true};
            }
            if (comparison) {
                synchronize(data, DepthTwin::depth, false);
                return {data.twin->target, requested};
            }
            if (data.twin) {
                useImageSide(data, data.twin->primary, ref.writable, indexed);
            }
            return {base, requested};
        }
        static bool tracingFormats() {
            static const auto* value = std::getenv("BAREMETAL_TRACE_FORMATS");
            return value && std::string_view(value) != "0";
        }
        static void noteUnmapped(uint32_t format) {
            if (!tracingFormats()) {
                return;
            }
            static std::mutex lock;
            static std::map<uint32_t, uint64_t> seen;
            std::scoped_lock guard(lock);
            auto count = ++seen[format], significant = count;
            while (significant >= 10 && significant % 10 == 0) {
                significant /= 10;
            }
            if (significant == 1) {
                std::fprintf(stderr, "Metal unmapped image format dxgi=%u count=%llu\n", format,
                             count);
            }
        }
        static void noteTypedUse(const shader::MetalProgram& program, unsigned i, uint32_t format) {
            if (!format || !tracingFormats()) {
                return;
            }
            static std::mutex lock;
            static std::set<size_t> seen;
            std::scoped_lock guard(lock);
            if (seen.size() < 200) {
                auto key = std::hash<std::string>{}(program.source);
                if (seen.insert(key).second) {
                    std::fprintf(
                        stderr,
                        "Metal unsupported typed view pipeline=%zx table_entry=%u dxgi=%u\n", key,
                        i, format);
                }
            }
        }
        static bool mappedFormat(uint32_t dxgi) {
            static const auto* extended = std::getenv("BAREMETAL_IMAGE_FORMATS");
            constexpr uint32_t extra[] = {4,  12, 14, 18, 25, 31, 32, 37, 38,
                                          43, 52, 58, 59, 63, 64, 81, 84};
            if (extended && std::string_view(extended) == "0" &&
                std::ranges::contains(extra, dxgi)) {
                return false;
            }
            return pixelFormat(dxgi) != MTLPixelFormatInvalid;
        }
        static uint32_t imageFormat(const Payload& data, const DescriptorViews::View& v,
                                    const shader::ImageBinding& ref, bool heapRead) {
            auto requested = v.described ? v.descriptor()[0] : 0;
            if (!requested && v.placed()) {
                requested = v.words[8];
            }
            if (requested && !mappedFormat(requested)) {
                noteUnmapped(requested);
                throw shader::Error(std::format("unmapped shader view format={}", requested));
            }
            auto format = imageViewFormat(data.resource, requested, ref.comparison, heapRead);
            if (!format && !ref.comparison &&
                twinView(pixelFormat(targetStorageFormat(data.resource)), v)) {
                return targetStorageFormat(data.resource);
            }
            if (!format) {
                throw shader::Error(
                    std::format("incompatible shader view resource={} requested={} comparison={}",
                                data.resource.format, requested, ref.comparison));
            }
            return format;
        }
        id<MTLTexture> resolveImage(const DescriptorViews::View& v, const shader::ImageBinding& ref,
                                    bool heapRead = false) {
            if (nullImage(v)) {
                return nil;
            }
            if (!v.imageRange()) {
                throw shader::Error("empty or invalid texture view");
            }
            auto obj = device.imageObject(v, ref.writable);
            if (!obj || obj->methods != device.resources_.data()) {
                throw shader::Error("missing image resource");
            }
            auto& data = obj->data();
            auto format = imageFormat(data, v, ref, heapRead);
            auto first = firstShown(data, v, ref);
            auto base = shaderTexture(data, format, first, ref);
            if (!base || !compatibleImage(base.textureType, ref.dimension)) {
                throw shader::Error(
                    std::format("incompatible shader texture format={} type={} dimension={}",
                                format, unsigned(base.textureType), ref.dimension));
            }
            // Upload to the primary before copying to any derived plane.
            initializeTexture(data, base, first, heapRead, v.isUav() || ref.writable);
            auto source = imageSource(data, base, v, ref, format, heapRead || ref.origin.heap);
            checkTextureUsage(source.texture, source.format, ref);
            auto view = imageLevels(data, source, v, ref);
            if (ref.writable) {
                data.gpuOwned = true;
            }
            return view;
        }
        static unsigned hostDimension(unsigned dimension) {
            // Texture1D is lowered to a height-one texture2d when the stage
            // also supports explicit LOD and filtering on those views.
            if (shader::MetalProgram::heightOneTextures && (dimension == 0 || dimension == 4)) {
                return dimension + 1;
            }
            return dimension;
        }
        static bool compatibleImage(MTLTextureType type, unsigned dimension) {
            dimension = hostDimension(dimension);
            if (dimension == 4) {
                return type == MTLTextureType1DArray;
            }
            if (dimension == 6 || dimension == 7) {
                return type == (dimension == 6 ? MTLTextureType2DMultisample
                                               : MTLTextureType2DMultisampleArray);
            }
            if (dimension == shader::ImageBinding::cube ||
                dimension == shader::ImageBinding::cubeArray) {
                return type == MTLTextureType2DArray;
            }
            if (dimension == 5 || dimension == 1) {
                return type == MTLTextureType2DArray || type == MTLTextureType2D;
            }
            static constexpr MTLTextureType types[] = {MTLTextureType1D, MTLTextureType2D,
                                                       MTLTextureType3D};
            return dimension < std::size(types) && type == types[dimension];
        }
        using ImageRange = DescriptorViews::View::ImageRange;
        static NSRange cubeSlices(id<MTLTexture> tex, ImageRange range, bool array) {
            // Xbox cube counts are decoded into face counts once. Metal
            // ranges on the backing texture are in individual 2D slices.
            if (tex.width != tex.height || range.slice >= tex.arrayLength || range.slice % 6) {
                throw shader::Error("invalid cube face range");
            }
            auto available = tex.arrayLength - range.slice;
            auto faces = std::min<size_t>(array ? range.count : 6u, available);
            faces -= faces % 6;
            if (!faces) {
                throw shader::Error("invalid cube array size");
            }
            return NSMakeRange(range.slice, faces);
        }
        static MTLTextureType viewType(id<MTLTexture> tex, unsigned dim) {
            switch (hostDimension(dim)) {
            case shader::ImageBinding::cube:
                return MTLTextureTypeCube;
            case shader::ImageBinding::cubeArray:
                return MTLTextureTypeCubeArray;
            case 5:
                return MTLTextureType2DArray;
            case 1:
                return MTLTextureType2D;
            default:
                return tex.textureType;
            }
        }
        static NSRange sliceRange(id<MTLTexture> tex, ImageRange range,
                                  const shader::ImageBinding& ref) {
            if (ref.dimension == shader::ImageBinding::cube ||
                ref.dimension == shader::ImageBinding::cubeArray) {
                return cubeSlices(tex, range, ref.dimension == shader::ImageBinding::cubeArray);
            }
            if (range.slice >= tex.arrayLength) {
                throw shader::Error("array slice offset");
            }
            auto available = tex.arrayLength - range.slice;
            auto count =
                hostDimension(ref.dimension) == 1 ? 1UL : std::min<size_t>(range.count, available);
            return NSMakeRange(range.slice, count);
        }
        static NSRange mipRange(id<MTLTexture> tex, ImageRange range, unsigned dropped) {
            if (range.first < dropped || range.first - dropped >= tex.mipmapLevelCount) {
                throw shader::Error("compute view mip");
            }
            auto first = range.first - dropped;
            auto remaining = tex.mipmapLevelCount - first;
            return NSMakeRange(first,
                               range.mips ? std::min<size_t>(range.mips, remaining) : remaining);
        }
        static unsigned componentMapping(MTLPixelFormat format, const DescriptorViews::View& v) {
            if (format == MTLPixelFormatX32_Stencil8) {
                // Console stencil reads use green, Metal exposes red.
                return 0u | (0u << 3) | (4u << 6) | (5u << 9);
            }
            if (format == MTLPixelFormatDepth32Float || format == MTLPixelFormatDepth16Unorm ||
                format == MTLPixelFormatDepth32Float_Stencil8 || !v.described ||
                (v.kind != DescriptorViews::shader && v.kind != DescriptorViews::placedShader)) {
                return 0x688;
            }
            auto mapping = v.descriptor()[2];
            return (mapping & 4096) ? (mapping & 4095) : 0x688;
        }
        static MTLTextureSwizzleChannels channels(unsigned mapping) {
            static constexpr MTLTextureSwizzle values[] = {
                MTLTextureSwizzleRed,   MTLTextureSwizzleGreen, MTLTextureSwizzleBlue,
                MTLTextureSwizzleAlpha, MTLTextureSwizzleZero,  MTLTextureSwizzleOne};
            auto channel = [&](unsigned shift) {
                return values[std::min(5u, (mapping >> shift) & 7)];
            };
            return MTLTextureSwizzleChannelsMake(channel(0), channel(3), channel(6), channel(9));
        }
        static id<MTLTexture> imageLevels(Payload& data, ImageSource source,
                                          const DescriptorViews::View& v,
                                          const shader::ImageBinding& ref) {
            auto [tex, format, plane] = source;
            if (!canView(tex.pixelFormat, format)) {
                throw shader::Error("incompatible Metal image view");
            }
            bool identity = plane && !DepthTwin::preserveView();
            auto range = v.imageRange().value();
            auto mips = identity ? NSMakeRange(0, 1) : mipRange(tex, range, data.droppedLevels);
            auto slices = plane ? NSMakeRange(0, 1) : sliceRange(tex, range, ref);
            auto type = plane ? tex.textureType : viewType(tex, ref.dimension);
            auto mapping = identity ? 0x688u : componentMapping(format, v);
            if (mips.length == tex.mipmapLevelCount && type == tex.textureType &&
                slices.length == tex.arrayLength && mapping == 0x688 && format == tex.pixelFormat) {
                return tex;
            }
            std::scoped_lock lock(data.lock);
            auto& view = data.imageViews[{format, type, mips.location, mips.length, slices.location,
                                          slices.length, mapping}];
            if (!view) {
                view = [tex newTextureViewWithPixelFormat:format
                                              textureType:type
                                                   levels:mips
                                                   slices:slices
                                                  swizzle:channels(mapping)];
            }
            if (!view) {
                throw shader::Error("compute image view");
            }
            return view;
        }
        static uint32_t typedBufferFormat(const ResolvedBuffer& view) {
            // A 32-bit signed channel transfers its bits unchanged as UINT.
            // Narrow SINT cannot: zero extension would change its value.
            switch (view.format) {
            case 4:
            case 18:
            case 43:
                return view.format - 1;
            case 14:
            case 32:
            case 38:
            case 52:
            case 59:
            case 64:
            case 81:
            case 84:
                return UINT32_MAX;
            default:
                return view.format;
            }
        }
        static uint32_t channelFormat(uint32_t format) {
            // DXGI formats with equal-width components, in DXGI numeric order.
            struct Group {
                unsigned start, count, bytes;
                std::string_view types;
            };
            static constexpr Group groups[] = {
                {2, 4, 4, "012"},     {6, 3, 4, "012"},    {10, 4, 2, "03142"}, {16, 2, 4, "012"},
                {28, 4, 1, "3-142"},  {34, 2, 2, "03142"}, {41, 1, 4, "012"},   {49, 2, 1, "3142"},
                {54, 1, 2, "0-3142"}, {61, 1, 1, "3142"}};
            for (auto& g : groups) {
                auto delta = format - g.start;
                if (delta < g.types.size() && g.types[delta] != '-') {
                    return g.bytes | (g.count << 8) | ((g.types[delta] - '0') << 16);
                }
            }
            return 0;
        }
        static uint32_t fetchFormat(const ResolvedBuffer& view) {
            if (!view.address || !view.size) {
                return (1 << 8) | 4; // bounds check precedes channel conversion
            }
            // descriptors.rs::typed_buffer_format treats structured V# entries
            // as 1, 2 or 4 dwords for formatted loads and stores.
            if (!view.format && (view.layout == 4 || view.layout == 8 || view.layout == 16)) {
                return ((view.layout / 4) << 8) | 4;
            }
            auto format = view.format;
            if (shader::MetalProgram::packedBufferFormats && view.type) {
                format = typedBufferFormat(view);
                if (format == 24 || format == 25) {
                    return 4 | (1 << 8) | ((format - 19) << 16);
                }
            }
            return channelFormat(format);
        }
        // A guest buffer can alias a placed texture. Publish the affected views
        // only after Metal made them visible to the CPU, before fence completion.
        std::vector<BufferView> bufferWrites{};
        MTLCommandBufferHandler pendingResources() {
            if (usedTextures.empty() && bufferWrites.empty()) {
                return nil;
            }
            auto retained = std::move(usedTextures);
            auto writes = std::move(bufferWrites);
            return ^(id<MTLCommandBuffer> finished) {
                (void)retained;
                if (finished.status == MTLCommandBufferStatusCompleted) {
                    for (auto& view : writes) {
                        noteTextureWrite(view.address, view.size);
                    }
                }
            };
        }
        // A submission mirrors the guest heap once. Direct descriptor copies
        // write the records themselves, so the snapshot belongs to the command,
        // not to the CPU object that originally created the descriptor.
        void retainTable(HeapTable& table) {
            auto retained = table.retained = [NSMutableSet new];
            [command addCompletedHandler:^(id<MTLCommandBuffer>) { (void)retained; }];
        }
        // native/addr.rs and host.rs::memory_args. The table belongs to this
        // submission. The Metal buffers wrap retained physical allocations,
        // never the guest VA that may already have been remapped on the CPU.
        struct GuestSpan {
            uint64_t start, end, gpu;
        };
        static_assert(sizeof(GuestSpan) == 24);
        HeapTable globalTable{};
        static constexpr uint64_t guestPage = 65536;
        using PoolBuffers = std::map<uint64_t, id<MTLBuffer>>;
        void wrapPool(PoolBuffers& buffers, std::shared_ptr<uint8_t> backing, uint64_t size) {
            auto chunk =
                std::min<uint64_t>(1ull << 31, device.metal_.maxBufferLength) & ~(guestPage - 1);
            if (!chunk) {
                throw shader::Error("Metal pool buffer limit");
            }
            for (uint64_t offset = 0; offset < size; offset += chunk) {
                auto* ptr = backing.get() + offset;
                auto length = std::min(chunk, size - offset);
                auto buffer = [device.metal_
                    newBufferWithBytesNoCopy:ptr
                                      length:length
                                     options:MTLResourceStorageModeShared
                                 deallocator:^(void*, NSUInteger) { (void)backing; }];
                if (!buffer) {
                    throw shader::Error("Metal guest pool allocation");
                }
                buffers.emplace(reinterpret_cast<uint64_t>(ptr), buffer);
                globalTable.add(buffer);
            }
        }
        // Multiple guest aliases can show the same page. Union contiguous
        // physical spans of one allocation to give the aliases one GPU identity.
        PoolBuffers poolBuffers(std::span<const Host::GpuMapping> mappings) {
            std::vector<const Host::GpuMapping*> sorted;
            for (auto& range : mappings) {
                sorted.push_back(&range);
            }
            std::ranges::sort(sorted, {}, [](auto* range) {
                return reinterpret_cast<uint64_t>(range->backing.get());
            });
            PoolBuffers buffers;
            for (size_t i = 0; i < sorted.size();) {
                auto& first = *sorted[i++];
                auto start = reinterpret_cast<uint64_t>(first.backing.get());
                auto end = start + first.size;
                while (i < sorted.size()) {
                    auto& next = *sorted[i];
                    auto at = reinterpret_cast<uint64_t>(next.backing.get());
                    if (at > end || next.backing.owner_before(first.backing) ||
                        first.backing.owner_before(next.backing)) {
                        break;
                    }
                    end = std::max(end, at + next.size);
                    ++i;
                }
                wrapPool(buffers, first.backing, end - start);
            }
            return buffers;
        }
        static void mapRange(const PoolBuffers& buffers, const Host::GpuMapping& range,
                             std::vector<GuestSpan>& spans) {
            auto address = range.address;
            if (address < spans.back().end || range.size > UINT64_MAX - address ||
                ((address | range.size) & (guestPage - 1))) {
                throw shader::Error("invalid guest VA range");
            }
            auto ptr = reinterpret_cast<uint64_t>(range.backing.get());
            auto stop = address + range.size;
            while (address < stop) {
                auto it = buffers.upper_bound(ptr);
                if (it == buffers.begin()) {
                    throw shader::Error("unmapped guest pool");
                }
                --it;
                auto offset = ptr - it->first;
                auto buffer = it->second;
                if (offset >= buffer.length) {
                    throw shader::Error("invalid guest pool offset");
                }
                auto size = std::min<uint64_t>(buffer.length - offset, stop - address);
                spans.push_back({address, address + size, buffer.gpuAddress + offset});
                address += size;
                ptr += size;
            }
        }
        void buildGlobalTable() {
            auto mappings = device.host_.gpuMappings();
            retainTable(globalTable);
            auto buffers = poolBuffers(mappings);
            std::vector<GuestSpan> spans(1);
            spans.reserve(mappings.size() + 1);
            for (auto& range : mappings) {
                mapRange(buffers, range, spans);
            }
            spans[0] = {spans.size() - 1, 0, 0};
            globalTable.data = [device.metal_ newBufferWithBytes:spans.data()
                                                          length:spans.size() * sizeof(GuestSpan)
                                                         options:MTLResourceStorageModeShared];
            if (!globalTable.data) {
                throw shader::Error("Metal guest VA table allocation");
            }
            countScratch(globalTable.data);
        }
        void bindGlobalMemory(const shader::MetalProgram& program) {
            if (!program.globalMemory) {
                return;
            }
            if (!globalTable.data) {
                buildGlobalTable();
            }
            computeWork.bindings.bindBuffer(StageSlot::compute, 26, globalTable.data);
            auto usage = program.globalWrites ? MTLResourceUsageRead | MTLResourceUsageWrite
                                              : MTLResourceUsageRead;
            computeWork.residency.add({&globalTable, 26, usage, 0});
        }
        using ImageWords = std::array<uint32_t, 4>;
        static void samplerBounds(SamplerDesc& d, const uint32_t* lod, const uint32_t* border) {
            constexpr float maxLod = std::numeric_limits<float>::max();
            d.lodMin = std::min(maxLod, std::max(0.f, std::bit_cast<float>(lod[0])));
            auto limit = std::max(d.lodMin, std::bit_cast<float>(lod[1]));
            d.lodMax = d.mip ? std::min(maxLod, limit) : d.lodMin;
            if (!std::ranges::contains(d.address, 4u)) {
                return;
            }
            std::array<float, 4> color{};
            std::memcpy(color.data(), border, sizeof(color));
            if (color == std::array{1.f, 1.f, 1.f, 1.f}) {
                d.border = 2;
            } else if (color == std::array{0.f, 0.f, 0.f, 1.f}) {
                d.border = 1;
            } else if (color != std::array<float, 4>{}) {
                std::ranges::replace(d.address, 4u, 3u);
            }
        }
        static SamplerDesc samplerFields(const DescriptorViews::View& v) {
            auto& w = v.words;
            bool console = v.kind == DescriptorViews::consoleSampler;
            SamplerDesc d;
            auto mode = (w[0] >> 7) & 3;
            bool aniso = w[0] & 64;
            d.mag = console ? w[1] : ((w[0] >> 2) & 1) | (aniso << 1);
            d.min = console ? w[2] : ((w[0] >> 4) & 1) | (aniso << 1);
            d.mip = console ? w[3] : 1 + (w[0] & 1);
            constexpr uint32_t reductions[] = {0, 0, 1, 2};
            d.reduction = console ? w[5] : reductions[mode];
            std::copy_n(w.data() + (console ? 6 : 1), 3, d.address.begin());
            if (d.mag >= 2 || d.min >= 2) {
                d.anisotropy = std::clamp(w[console ? 13 : 5], 1u, 16u);
            }
            auto compare = w[console ? 16 : 6];
            if (!d.reduction && (console || mode == 1) && compare - 1u < 8u) {
                d.compare = compare;
            }
            auto lod = w.data() + 11 - 2 * unsigned(console);
            auto border = w.data() + 7 + 10 * unsigned(console);
            samplerBounds(d, lod, border);
            return d;
        }
        static ImageWords samplerRecord(const DescriptorViews::View& v) {
            auto d = samplerFields(v);
            constexpr uint32_t modes[] = {2, 0, 1, 2, 6, 3};
            uint32_t flags = (std::bit_width(d.anisotropy) - 1) << 9;
            flags |= (std::clamp(d.compare.value_or(4), 1u, 8u) - 1) << 12;
            flags |= (d.reduction & 3) << 29;
            for (unsigned i = 0; i < 3; ++i) {
                auto m = d.address[i];
                flags |= (m < std::size(modes) ? modes[m] : 2u) << (3 * i);
            }
            auto fixed = [](float x) {
                return uint32_t(std::clamp(std::fmax(x, 0.f) * 256, 0.f, 4095.f));
            };
            auto bias =
                std::bit_cast<float>(v.words[v.kind == DescriptorViews::consoleSampler ? 11 : 4]);
            auto filter =
                uint32_t(int32_t(std::clamp(std::isnan(bias) ? 0.f : bias, -16.f, 15.99f) * 256)) &
                0x3fffu;
            filter |= ((d.mag & 3) << 20) | ((d.min & 3) << 22) | ((d.mip & 3) << 26);
            return {flags, fixed(d.lodMin) | (fixed(d.lodMax) << 12), filter, d.border << 30};
        }
        std::map<std::pair<const Object*, bool>, HeapTable> samplerTables{};
        id<MTLBuffer> indexedSamplers(const Bindings& bindings, bool metadata) {
            auto* heap = bindings.heaps[1].get();
            auto& table = samplerTables[{heap, metadata}];
            if (table.data) {
                return table.data;
            }
            auto count = heap ? heap->data().descriptors.count : 0u;
            auto words = metadata ? makeWordTable(table, count) : nullptr;
            auto entries = metadata ? reinterpret_cast<MTLResourceID*>(
                                          static_cast<uint32_t*>(table.data.contents) + 4)
                                    : makeTable<MTLResourceID>(table, count);
            if (!heap) {
                return table.data;
            }
            for (auto& [slot, v] : device.snapshotHeap(heap->data())) {
                if (v.kind != DescriptorViews::sampler &&
                    v.kind != DescriptorViews::consoleSampler) {
                    continue;
                }
                auto sampler = samplerState(v, false, true);
                entries[slot] = sampler.gpuResourceID;
                [table.retained addObject:sampler];
                if (words) {
                    words[slot] = samplerRecord(v);
                }
            }
            return table.data;
        }
        std::map<const Object*, HeapMirror> mirrors{};
        struct alignas(16) BufferEntry {
            uint64_t address, padding;
            std::array<uint32_t, 8> words;
        };
        static_assert(sizeof(BufferEntry) == 48);
        template <class Entry>
        Entry* makeTable(HeapTable& table, uint32_t count, size_t extra = 0) {
            auto size = 16 + (size_t(count) + 1) * sizeof(Entry) + extra;
            if (size > device.metal_.maxBufferLength) {
                throw shader::Error("resource heap table too large");
            }
            table.data = [device.metal_ newBufferWithLength:size
                                                    options:MTLResourceStorageModeShared];
            if (!table.data) {
                throw shader::Error("resource heap table allocation");
            }
            countScratch(table.data);
            retainTable(table);
            // New Metal buffers are zeroed, including holes and the final
            // null slot selected by min(heapOffset >> 5, header.x).
            auto header = static_cast<uint32_t*>(table.data.contents);
            header[0] = count;
            return reinterpret_cast<Entry*>(header + 4);
        }
        static void noteUntyped(HeapMirror& mirror, unsigned index, const DescriptorViews::View& v,
                                uint32_t typed) {
            if (!tracingFormats() || typed || v.placed() || !v.described) {
                return;
            }
            auto d = v.descriptor();
            if (d[1] == 1 && !d[v.isUav() ? 5 : 7] && !(d[8] & 1)) {
                mirror.untyped.try_emplace(index, d[0]);
            }
        }
        void mapEntry(HeapMirror& mirror, BufferEntry* entries, unsigned index,
                      const DescriptorViews::View& v) {
            auto& entry = entries[index];
            if (entry.address) {
                return;
            }
            try {
                auto view = heapBuffer(v);
                if (!view.size && !view.descriptor[3]) {
                    return;
                }
                auto slice = shaderSlice(view);
                auto words = bufferRange(view, slice);
                words[3] = fetchFormat(view);
                noteUntyped(mirror, index, v, words[3]);
                entry = {slice.buffer.gpuAddress, 0, words};
                mirror.buffers.add(slice.buffer);
                if (v.isUav()) {
                    mirror.writes.push_back(view);
                }
            } catch (const shader::Error&) {
                // Unmapped descriptors in unrelated heap regions stay null.
                return;
            }
        }
        static auto slotAt(const HeapMirror& mirror, uint32_t slot) {
            return std::ranges::lower_bound(mirror.slots, slot, {},
                                            &DescriptorViews::Snapshot::value_type::first);
        }
        void bufferTable(HeapMirror& mirror, uint32_t count, const std::set<uint32_t>* selected) {
            if (mirror.allBuffers) {
                return;
            }
            auto& table = mirror.buffers;
            if (!table.data) {
                makeTable<BufferEntry>(table, count);
            }
            auto entries =
                reinterpret_cast<BufferEntry*>(static_cast<uint32_t*>(table.data.contents) + 4);
            if (selected) {
                for (auto slot : *selected) {
                    auto it = slotAt(mirror, slot);
                    if (it != mirror.slots.end() && it->first == slot) {
                        mapEntry(mirror, entries, slot, it->second);
                    }
                }
                return;
            }
            for (auto& [slot, v] : mirror.slots) {
                mapEntry(mirror, entries, slot, v);
            }
            mirror.allBuffers = true;
        }
        // native/textures/bake.rs::HeapDrawScan. Heap access does not imply
        // that all resident slots can be reached by this shader. Only look at
        // the words in its root constants, CBVs and small parameter buffers.
        struct TextureSlots {
            uint32_t count;
            unsigned groups = UINT32_MAX;
            std::set<uint32_t> indices{}, buffers{};
            void add(uint32_t slot) {
                if (slot < count) {
                    indices.insert(slot);
                }
            }
            void scan(BufferView view) {
                if (!view.address || view.size < 4) {
                    return;
                }
                std::array<uint32_t, 1024> words;
                auto size = std::min<size_t>(view.size, sizeof(words));
                auto buf = std::span(reinterpret_cast<uint8_t*>(words.data()), size);
                if (!TextureProbe::tryRead(view.address, buf)) {
                    size = std::min<size_t>(size, 256);
                    if (!TextureProbe::tryRead(view.address, buf.first(size))) {
                        return;
                    }
                }
                for (auto v : std::span(words).first(size / 4)) {
                    if (v) {
                        add(v);
                    }
                }
            }
        };
        static unsigned parameterEntries(const shader::MetalProgram& program, unsigned slot) {
            unsigned count = 16;
            for (auto& b : program.buffers) {
                if (!b.heap && !b.direct && b.slot == slot) {
                    count = std::max(count, b.offset / 32 + 1);
                }
            }
            return count;
        }
        void scanPixelParameters(TextureSlots& slots, const Bindings& bindings,
                                 const shader::MetalProgram& program) {
            for (unsigned i = 0; i < program.buffers.size(); ++i) {
                auto& b = program.buffers[i];
                if (b.direct || b.heap || b.vertex || b.attribute ||
                    ((program.writableBuffers >> i) & 1u)) {
                    continue;
                }
                auto at = bindingAddress(bindings, false, program, b);
                auto v = device.views_.lookup(at);
                if (v && !v->isUav() && v->described && v->descriptor()[1] == 1) {
                    auto view = heapBuffer(*v);
                    if (view.size <= 512) {
                        slots.scan(view);
                    }
                }
            }
        }
        void scanTable(TextureSlots& slots, const HeapMirror& mirror, const Payload& heap,
                       uint64_t address, unsigned entries) {
            auto delta = address - heap.address;
            if (delta % 32 || delta / 32 >= slots.count) {
                return;
            }
            auto start = uint32_t(delta / 32);
            auto it = std::ranges::lower_bound(mirror.slots, start, {},
                                               &DescriptorViews::Snapshot::value_type::first);
            for (; it != mirror.slots.end() && it->first - start < entries; ++it) {
                if (it->second.kind == DescriptorViews::constant) {
                    slots.scan(heapBuffer(it->second));
                }
            }
        }
        void heapDrawScan(TextureSlots& slots, const HeapMirror& mirror, const Bindings& bindings,
                          const shader::MetalProgram& program, bool compute) {
            auto& args = bindings.stages[compute].args;
            auto& heap = bindings.heaps[0]->data();
            for (unsigned slot = 0; slot < args.size(); ++slot) {
                auto& arg = args[slot];
                for (auto word : arg.values) {
                    slots.add(word);
                }
                if (arg.table) {
                    scanTable(slots, mirror, heap, arg.address, parameterEntries(program, slot));
                } else if (arg.constantBuffer) {
                    slots.scan({arg.address, 4096, 0});
                }
            }
        }
        static bool reachEnabled(const StageArguments& root, const shader::TextureReach& reach) {
            if (!reach.mask) {
                return true;
            }
            if (reach.slot >= root.args.size()) {
                return false;
            }
            auto& args = root.args[reach.slot].values;
            return reach.word < args.size() && (args[reach.word] & reach.mask);
        }
        static uint32_t readIndex(BufferView view, uint64_t at) {
            uint32_t value = 0;
            if (view.address && at + 4 <= view.size && readGuest(view.address + at, value)) {
                return value;
            }
            return 0;
        }
        void countedTextures(TextureSlots& slots, const Bindings& bindings,
                             const shader::MetalProgram& program, bool compute) {
            auto& reach = *program.textureReach;
            if (!reachEnabled(bindings.stages[compute], reach)) {
                return;
            }
            auto count = resolveBuffer(bindings, compute, program, reach.count);
            auto n = readIndex(count, 0);
            if (!n) {
                return;
            }
            auto records = resolveBuffer(bindings, compute, program, reach.records);
            for (uint64_t i = 0; i < n; ++i) {
                uint64_t at = i * reach.stride + reach.offset;
                if (at + 4 > records.size) {
                    slots.add(0);
                    break;
                }
                slots.add(readIndex(records, at) & 0x07ffffff);
            }
        }
        // A lane-selected list record has two byte pointers into a second
        // buffer. Take the union of reachable entries, keeping GPU slot numbers.
        void listTextures(TextureSlots& slots, const Bindings& bindings,
                          const shader::MetalProgram& program, bool compute) {
            auto& list = *program.textureList;
            auto indices = resolveBuffer(bindings, compute, program, list.indices);
            auto records = resolveBuffer(bindings, compute, program, list.records);
            if (!list.stride) {
                throw shader::Error("zero texture list stride");
            }
            std::set<uint32_t> seen{};
            auto extent = uint64_t(list.offset) + uint64_t(slots.groups) * list.stride;
            for (uint64_t at = list.offset; at < extent && at + 4 <= indices.size;
                 at += list.stride) {
                auto record = readIndex(indices, at);
                if (!seen.insert(record).second) {
                    continue;
                }
                auto a = readIndex(records, record);
                auto c = readIndex(records, uint64_t(record) + 4);
                auto raw = readIndex(records, uint64_t(record) + 40);
                if (raw) {
                    slots.buffers.insert(raw & 0x07ffffff);
                }
                auto preferred = readIndex(records, uint64_t(a) + list.secondField);
                if (!preferred) {
                    preferred = readIndex(records, uint64_t(a) + list.firstField);
                }
                slots.add(preferred & 0x07ffffff);
                slots.add(readIndex(records, uint64_t(c) + list.firstField) & 0x07ffffff);
                slots.add(readIndex(records, uint64_t(c) + list.secondField) & 0x07ffffff);
            }
        }
        void referencedTextures(TextureSlots& slots, const HeapMirror& mirror,
                                const Bindings& bindings, const shader::MetalProgram& program,
                                bool compute, bool fragment) {
            if (program.textureReach) {
                countedTextures(slots, bindings, program, compute);
            } else if (program.textureList) {
                listTextures(slots, bindings, program, compute);
            } else {
                heapDrawScan(slots, mirror, bindings, program, compute);
                if (fragment) {
                    scanPixelParameters(slots, bindings, program);
                }
            }
        }
        // native/descriptors.rs::texture_view: placed and ordinary views use
        // the same dimension word. A single heap can contain several shapes;
        // never decide a slot's shape from the first instruction in a shader.
        static unsigned heapViewDimension(const DescriptorViews::View& v) {
            switch (v.descriptor()[1]) {
            case 2:
                return 0;
            case 3:
                return 4;
            case 4:
                return 1;
            case 5:
                return 5;
            case 6:
                return 6;
            case 7:
                return 7;
            case 8:
                return 2;
            case 9:
                return shader::ImageBinding::cube;
            case 10:
                return shader::ImageBinding::cubeArray;
            default:
                return UINT32_MAX;
            }
        }
        id<MTLTexture> indexedTexture(const DescriptorViews::View& v,
                                      std::span<const shader::ImageBinding> refs) {
            if (v.kind == DescriptorViews::constant || nullImage(v)) {
                return nil;
            }
            for (auto& ref : refs) {
                if (v.described && heapViewDimension(v) != ref.dimension) {
                    continue;
                }
                if (ref.writable && !v.isUav()) {
                    continue;
                }
                // An indexed load and store may name the same UAV. Resolve
                // it as writable even when the load appears first in MSL.
                if (!ref.writable && v.isUav() && std::ranges::any_of(refs, [&](const auto& other) {
                        return other.dimension == ref.dimension && other.writable;
                    })) {
                    continue;
                }
                try {
                    return resolveImage(v, ref, true);
                } catch (const shader::Error&) {
                    // Scanned parameter words may name a non-image or an
                    // unrelated view. Leave that slot null until a match.
                }
            }
            return nil;
        }
        // descriptor.rs::image_words. The query describes guest level zero,
        // even when a cropped Metal allocation begins several levels later.
        static uint32_t imageType(const ResourceDesc& desc, const DescriptorViews::View& v) {
            if (v.described) {
                constexpr uint32_t types[] = {0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11};
                auto dim = v.descriptor()[1];
                return dim < std::size(types) ? types[dim] : 0;
            }
            auto array = uint32_t(desc.depth > 1);
            if (desc.dimension == 2) {
                return 8 + 4 * array;
            }
            if (desc.dimension == 3) {
                return desc.samples > 1 ? 14 + array : 9 + 4 * array;
            }
            return 10;
        }
        static ImageWords imageWords(const ResourceDesc& desc, const DescriptorViews::View& v,
                                     uint64_t address) {
            auto type = imageType(desc, v);
            if (!type || desc.dimension < 2 || !desc.width || !desc.height) {
                return {};
            }
            auto d = v.descriptor();
            uint32_t first = 0, count = v.isUav() ? 1u : mipCount(desc);
            if (v.described && type >= 14) {
                count = 1;
            } else if (v.described && v.isUav()) {
                first = d[2];
            } else if (v.described) {
                first = d[4];
                count = d[5] == UINT32_MAX ? count - std::min(first, count) : d[5];
            }
            auto last = first + std::max(count, 1u) - 1;
            auto w = uint32_t(desc.width - 1), h = desc.height - 1;
            return {uint32_t(address), ((uint32_t(address >> 32) & 0x7fff) << 1) | 1 | (w << 30),
                    ((w >> 2) & 0x3fff) | ((h & 0xffff) << 14),
                    0xfac | ((first & 15) << 12) | ((last & 15) << 16) |
                        (uint32_t(v.isUav()) << 20) | (type << 28)};
        }
        ImageWords textureWords(const DescriptorViews::View& v) {
            if (v.placed()) {
                ResourceDesc desc{};
                std::memcpy(&desc, v.words.data(), sizeof(desc));
                return imageWords(desc, v, v.placementAddress());
            }
            if (!v.resource || (v.described && v.descriptor()[1] == 1)) {
                return {};
            }
            auto obj = device.keep(reinterpret_cast<Object*>(v.resource));
            if (!obj || obj->methods != device.resources_.data()) {
                return {};
            }
            return imageWords(obj->data().resource, v, obj->data().address);
        }
        ImageWords imageControl(const DescriptorViews::View& v) {
            static const auto enabled = [](const char* name) {
                auto value = std::getenv(name);
                return !value || std::string_view(value) != "0";
            };
            static const auto* range = std::getenv("BAREMETAL_VOLUME_UAV_RANGE");
            static const bool volume = range && std::string_view(range) == "1";
            static const bool trim = enabled("BAREMETAL_TEXTURE_TRIMMED_LOD");
            if (v.kind == DescriptorViews::constant || !v.described || v.descriptor()[1] < 2) {
                return {};
            }
            return {v.imageWord(trim ? device.trimmedLevels(v) : 0, volume), v.strideWord(false, 0),
                    0, 0};
        }
        BufferSlice directImageWords(const Bindings& b, bool compute,
                                     const shader::MetalProgram& program) {
            auto storage = tableSpace(2 * program.images.size(), sizeof(ImageWords));
            auto words = reinterpret_cast<ImageWords*>(
                static_cast<uint8_t*>(storage.buffer.contents) + storage.offset);
            auto controls = words + program.images.size();
            for (auto& image : program.images) {
                auto& ref = image.origin;
                std::optional<DescriptorViews::View> view;
                if (!ref.heap || b.heaps[0]) {
                    view = device.views_.lookup(bindingAddress(b, compute, program, ref));
                }
                *words++ = view ? textureWords(*view) : ImageWords{};
                *controls++ = view ? imageControl(*view) : ImageWords{};
            }
            return storage;
        }
        ImageWords* makeWordTable(HeapTable& table, uint32_t count, bool image = false) {
            auto entries = size_t(count) + 1;
            auto bytes = 16 + entries * sizeof(MTLResourceID);
            auto offset = (bytes + 15) & ~size_t(15);
            auto size = entries * sizeof(ImageWords);
            if (offset + size > UINT32_MAX) {
                throw shader::Error("texture heap metadata offset too large");
            }
            makeTable<MTLResourceID>(table, count, offset - bytes + size * (image ? 2 : 1));
            auto header = static_cast<uint32_t*>(table.data.contents);
            header[1] = uint32_t(offset);
            header[2] = image ? uint32_t(offset + size) : 0;
            return reinterpret_cast<ImageWords*>(header + offset / 4);
        }
        void makeTextureTable(HeapMirror& mirror, uint32_t count) {
            auto words = makeWordTable(mirror.textures, count, true);
            auto controls = words + size_t(count) + 1;
            // Reading descriptor data does not require making a texture resident.
            for (auto& [slot, v] : mirror.slots) {
                words[slot] = textureWords(v);
                controls[slot] = imageControl(v);
            }
        }
        void textureTable(HeapMirror& mirror, const TextureSlots& slots,
                          std::span<const shader::ImageBinding> refs) {
            auto& table = mirror.textures;
            if (!table.data) {
                makeTextureTable(mirror, slots.count);
            }
            auto entries =
                reinterpret_cast<MTLResourceID*>(static_cast<uint32_t*>(table.data.contents) + 4);
            for (auto slot : slots.indices) {
                if (mirror.visited.contains(slot)) {
                    continue;
                }
                auto it = slotAt(mirror, slot);
                if (it == mirror.slots.end() || it->first != slot) {
                    continue;
                }
                if (auto tex = indexedTexture(it->second, refs)) {
                    entries[slot] = tex.gpuResourceID;
                    mirror.shown.insert(allocation(tex));
                    table.add(tex, (tex.usage & MTLTextureUsageShaderWrite) != 0);
                    // A UAV or depth slot may transition between consecutive
                    // uses. Do not treat publication as a permanent read.
                    if (!it->second.isUav() && !depthFormat(tex.pixelFormat)) {
                        mirror.visited.insert(slot);
                    }
                }
            }
        }
        HeapMirror* nullHeap(const shader::MetalProgram& program) {
            auto& empty = mirrors[nullptr];
            if (program.heapBuffers && !empty.buffers.data) {
                makeTable<BufferEntry>(empty.buffers, 0);
            }
            if (!program.heapTextures.empty() && !empty.textures.data) {
                makeTextureTable(empty, 0);
            }
            return &empty;
        }
        HeapMirror* prepareHeap(const Bindings& bindings, const shader::MetalProgram& program,
                                bool compute, bool fragment = false, unsigned groups = UINT32_MAX) {
            if (!program.heapBuffers && program.heapTextures.empty()) {
                return nullptr;
            }
            auto* heap = bindings.heaps[0].get();
            if (!heap) {
                return nullHeap(program);
            }
            auto [it, first] = mirrors.try_emplace(heap);
            auto& mirror = it->second;
            auto count = heap->data().descriptors.count;
            if (first) {
                mirror.slots = device.snapshotHeap(heap->data());
            }
            TextureSlots slots{count, groups};
            if (!program.heapTextures.empty()) {
                referencedTextures(slots, mirror, bindings, program, compute, fragment);
                textureTable(mirror, slots, program.heapTextures);
            }
            if (program.heapBuffers) {
                bufferTable(mirror, count,
                            program.textureList && !program.heapBufferWrites ? &slots.buffers
                                                                             : nullptr);
            }
            if (program.formatted && !mirror.untyped.empty()) {
                auto [index, dxgi] = *mirror.untyped.begin();
                noteTypedUse(program, index, dxgi);
            }
            publishHeapWrites(mirror, program.heapBufferWrites);
            return &mirror;
        }
        void publishHeapWrites(HeapMirror& mirror, bool writes) {
            if (writes && !mirror.published) {
                bufferWrites.insert(bufferWrites.end(), mirror.writes.begin(), mirror.writes.end());
                mirror.published = true;
            }
        }
        static void bindHeap(auto& pending, HeapMirror* mirror, const shader::MetalProgram& program,
                             StageSlot stage) {
            if (!mirror) {
                return;
            }
            auto bind = [&](const HeapTable& table, unsigned slot, bool writes) {
                auto usage =
                    writes ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead;
                pending.bindings.bindBuffer(stage, slot, table.data);
                pending.residency.add({&table, slot, usage, renderStage(stage)});
            };
            if (program.heapBuffers) {
                bind(mirror->buffers, 29, program.heapBufferWrites);
            }
            if (!program.heapTextures.empty()) {
                bind(mirror->textures, 27,
                     std::ranges::any_of(program.heapTextures, &shader::ImageBinding::writable));
            }
        }
        static void declareHeap(const HeapTable& table, unsigned slot, MTLResourceUsage usage,
                                const auto& declare) {
            // gfx.rs::use_heaps_encoder splits texture residency by the
            // physical view's writability. Never request write access for a
            // depth SRV or a read-only compressed texture in the same heap.
            if (!table.resources.empty()) {
                declare(table.resources, slot == 27 ? MTLResourceUsageRead : usage);
            }
            if (!table.writable.empty()) {
                declare(table.writable, usage);
            }
        }
        // A stage can name more views than Metal has buffer slots. Unlike the
        // heap at 29 these records have no header; range.x holds the offset.
        BufferSlice compactViews(const shader::MetalProgram& program, const auto& resolveView,
                                 const auto& declare) {
            if (program.buffers.size() > 64) {
                throw shader::Error("view table limit");
            }
            auto storage = tableSpace(program.buffers.size(), sizeof(BufferEntry));
            auto* entries = reinterpret_cast<BufferEntry*>(
                static_cast<uint8_t*>(storage.buffer.contents) + storage.offset);
            retainIndirect();
            std::array<std::vector<__unsafe_unretained id<MTLResource>>, 2> resources;
            for (unsigned i = 0; i < program.buffers.size(); ++i) {
                auto& entry = entries[i];
                auto src = resolveView(i, entry.words);
                entry.address = src.buffer.gpuAddress;
                entry.padding = 0;
                [indirectResources addObject:src.buffer];
                resources[(program.writableBuffers >> i) & 1u].push_back(src.buffer);
            }
            for (unsigned write = 0; write < resources.size(); ++write) {
                auto& group = resources[write];
                if (!group.empty()) {
                    auto usage =
                        write ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead;
                    declare(group, usage);
                }
            }
            return storage;
        }
        void rasterBufferTable(const ShaderWork& work, const shader::MetalProgram& program,
                               StageSlot stage) {
            auto storage = compactViews(
                program,
                [&](unsigned i, auto& range) { return rasterBuffer(work, program, i, range); },
                [&](const auto& group, MTLResourceUsage usage) {
                    for (auto resource : group) {
                        passWork.residency.add(resource, usage, renderStage(stage));
                    }
                });
            passWork.bindings.bindBuffer(stage, 24, storage.buffer, storage.offset);
        }
        void computeBufferTable(const Bindings& bindings, const shader::MetalProgram& program) {
            auto storage = compactViews(
                program,
                [&](unsigned i, auto& range) {
                    auto view = resolveBuffer(bindings, true, program, program.buffers[i]);
                    auto src = shaderSlice(view);
                    range = shaderRange(program, i, view, src);
                    return src;
                },
                [&](const auto& group, MTLResourceUsage usage) {
                    for (auto resource : group) {
                        computeWork.residency.add(resource, usage, 0);
                    }
                });
            computeWork.bindings.bindBuffer(StageSlot::compute, 24, storage.buffer, storage.offset);
        }
        void computeResources(const Bindings& bindings, const shader::MetalProgram& program) {
            constexpr auto stage = StageSlot::compute;
            auto& list = computeWork.bindings;
            if (program.imageWords) {
                auto words = directImageWords(bindings, true, program);
                list.bindBuffer(stage, 23, words.buffer, words.offset);
            }
            if (program.heapSamplers || program.samplerWords) {
                list.bindBuffer(stage, 25, indexedSamplers(bindings, program.samplerWords));
            }
            if (!program.constants.empty()) {
                auto values = inlineValues(bindings.stages[1], program);
                list.bindBytes(stage, 28, values.data(), sizeof(values));
            }
            if (program.bufferTable) {
                return computeBufferTable(bindings, program);
            }
            std::array<std::array<uint32_t, 8>, 29> ranges{};
            unsigned i = 0;
            for (auto& binding : program.buffers) {
                auto view = resolveBuffer(bindings, true, program, binding);
                auto src = shaderSlice(view);
                ranges.at(i) = shaderRange(program, i, view, src);
                list.bindBuffer(stage, i, src.buffer);
                ++i;
            }
            if (i) {
                list.bindBytes(stage, 30, ranges.data(), i * 32);
            }
        }
        std::vector<id<MTLTexture>> sampledImages(const Bindings& b, bool compute,
                                                  const shader::MetalProgram& program) {
            std::vector<id<MTLTexture>> images(program.images.size());
            // A load/store and an atomic can have separate shader arguments
            // for the same UAV. Establish its backing before taking any views.
            for (bool atomic : {true, false}) {
                for (size_t i = 0; i < program.images.size(); ++i) {
                    auto& image = program.images[i];
                    if (image.atomic == atomic && (!image.origin.heap || b.heaps[0])) {
                        auto at = bindingAddress(b, compute, program, image.origin);
                        images[i] = imageTexture(at, image);
                    }
                }
            }
            return images;
        }
        void dispatchWork(const ShaderWork& work) {
            auto prepared = compiled(work);
            if (!prepared) {
                return;
            }
            auto& pipeline = *prepared.compute;
            twinTables(work.bindings, pipeline.translated, nullptr);
            auto images = sampledImages(work.bindings, true, pipeline.translated);
            auto groups = work.records.args ? UINT32_MAX : work.args[0];
            if (!work.records.args && (work.args[3] & 0x20)) {
                groups = (uint64_t(groups) + pipeline.group.width - 1) / pipeline.group.width;
            }
            auto heap = prepareHeap(work.bindings, pipeline.translated, true, false, groups);
            PassPlanner::Access access;
            observe(access, pipeline.translated, images, heap);
            auto step = planner.dispatch(access);
            follow(step);
            auto& group = step.begin || computeWork.groups.empty() ? computeWork.start()
                                                                   : computeWork.groups.back();
            auto waves = pipeline.translated.groupsPerDispatch;
            Dispatch dispatch{
                work.pipeline, prepared, {}, {}, false, records(work, group.filters, waves), 0};
            dispatch.group = waves > 1 ? MTLSizeMake(64, 1, 1) : pipeline.group;
            if (!dispatch.batch.count) {
                launchGroups(dispatch, pipeline, work);
            }
            auto& list = computeWork.bindings;
            auto sampler = [&](id<MTLSamplerState> state, unsigned i) {
                list.bindObject(BindingList::sampler, StageSlot::compute, i, state);
            };
            for (unsigned i = 0; i < pipeline.samplers.size(); ++i) {
                sampler(pipeline.samplers[i], i);
            }
            samplerHeap(work.bindings, pipeline.translated, true, sampler);
            computeResources(work.bindings, pipeline.translated);
            bindHeap(computeWork, heap, pipeline.translated, StageSlot::compute);
            bindGlobalMemory(pipeline.translated);
            for (unsigned i = 0; i < images.size(); ++i) {
                list.bindObject(BindingList::image, StageSlot::compute, i, images[i]);
            }
            dispatch.bindings = list.entries.size();
            group.dispatches.push_back(std::move(dispatch));
            publishTwins();
        }
        static void launchGroups(Dispatch& dispatch, const ComputePipeline& pipeline,
                                 const ShaderWork& work) {
            auto grid = MTLSizeMake(work.args[0], work.args[1], work.args[2]);
            auto waves = pipeline.translated.groupsPerDispatch;
            bool threads = work.args[3] & 0x20;
            if (waves > 1) {
                if (threads) {
                    auto t = pipeline.group;
                    if (grid.width % t.width || grid.height % t.height || grid.depth % t.depth) {
                        throw shader::Error("nonuniform wave dispatch");
                    }
                    grid = MTLSizeMake(grid.width / t.width, grid.height / t.height,
                                       grid.depth / t.depth);
                }
                grid.width *= waves;
            }
            dispatch.grid = grid;
            dispatch.threads = threads && waves <= 1;
        }
        // A refused title pipeline drops its own work, not the command list.
        // Retry binding failures on later draws; only translation is immutable.
        bool encode(const ShaderWork& work) {
            twinWrites.clear();
            putOff = false;
            try {
                if (work.kind == ShaderWork::dispatch) {
                    dispatchWork(work);
                } else {
                    raster(work);
                }
                if (putOff) {
                    return true;
                }
                if (device.inspectWork_) {
                    device.encoded_.add(work);
                }
                return true;
            } catch (const shader::Error& e) {
                refuse(work, e);
                return false;
            }
        }
        size_t passCount = 0;
        SubmitFailure failure{};
        // Compare against one encoder for each command when a picture differs.
        static bool merging() {
            static const auto* mode = std::getenv("MARTINI_MERGE_PASSES");
            return !mode || std::string_view(mode) != "0";
        }
        bool encodeOperation(const Operation& op) {
            ++passCount;
            auto ok = std::visit([&](auto& item) { return encode(item); }, op);
            if (!merging()) {
                end();
            }
            return ok;
        }
        void reportSubmission() {
            if (!failure.refused.empty()) {
                failure.committed = true;
                failure.report();
            }
        }
        void refuse(const ShaderWork& work, const shader::Error& e) {
            if (device.host_.diagnostic()) {
                failure.refuse(passCount - 1, e.what());
            }
            auto& data = work.pipeline->data();
            device.refused_.add(work);
            if (device.host_.diagnostic() && !data.reportedRefusal.test_and_set()) {
                std::fprintf(stderr, "shader work kind=%u topology=%u error=%.230s\n",
                             unsigned(work.kind), work.bindings.topology, e.what());
                reportBindings(work);
                for (const auto& part : work.pipeline->data().program->shaders) {
                    if (part) {
                        diagnose(*part);
                    }
                }
            }
        }
        static void reportBindings(const ShaderWork& work) {
            {
                std::fprintf(stderr, "dispatch dimensions=%ux%ux%u threads=%u roots:", work.args[0],
                             work.args[1], work.args[2], work.args[3]);
                for (auto& argument :
                     work.bindings.stages[work.kind == ShaderWork::dispatch].args) {
                    std::fprintf(stderr, " %s:%zu",
                                 argument.table     ? "table"
                                 : argument.address ? "address"
                                                    : "constant",
                                 argument.values.size());
                }
                std::fputc('\n', stderr);
            }
        }
        // A failed command list can already contain the next several shader
        // variants. Preserve them in order without executing later commands.
        static bool savePrograms(std::FILE* file, const Pipeline& pipeline,
                                 std::set<const PipelineShader*>& saved) {
            for (const auto& part : pipeline.shaders) {
                if (!part || !saved.insert(part.get()).second) {
                    continue;
                }
                uint64_t size = part->container.size();
                if (std::fwrite(&size, sizeof(size), 1, file) != 1 ||
                    std::fwrite(part->container.data(), 1, size, file) != size) {
                    return false;
                }
            }
            return true;
        }
        static bool saveList(std::FILE* file, const ListRecord& list,
                             std::set<const PipelineShader*>& saved) {
            for (const auto& op : list.operations) {
                auto* work = std::get_if<ShaderWork>(&op);
                if (work && work->pipeline && work->pipeline->data().program &&
                    !savePrograms(file, *work->pipeline->data().program, saved)) {
                    return false;
                }
            }
            return true;
        }
        std::vector<std::shared_ptr<Object>> otherLists(const ListRecord& list) {
            std::vector<std::shared_ptr<Object>> result;
            std::unique_lock lock(device.lock_, std::try_to_lock);
            if (lock) {
                for (auto& [obj, held] : device.objects_) {
                    if (obj != &list && (obj->methods == device.lists_.data() ||
                                         obj->methods == device.newLists_.data())) {
                        result.push_back(held);
                    }
                }
            }
            return result;
        }
        void saveBatch(const ListRecord& list) {
            auto path = std::getenv("MARTINI_FAILED_BATCH");
            auto* file = path ? std::fopen(path, "wbx") : nullptr;
            if (!file) {
                return;
            }
            std::set<const PipelineShader*> saved;
            if (saveList(file, list, saved)) {
                std::fprintf(stderr, "shader batch: failed list=%zu\n", saved.size());
                for (const auto& obj : otherLists(list)) {
                    auto& other = recording(obj.get());
                    std::unique_lock guard(other.lock, std::try_to_lock);
                    if (guard && !saveList(file, other, saved)) {
                        break;
                    }
                }
            }
            bool failed = std::ferror(file);
            failed |= std::fclose(file) != 0;
            std::fprintf(stderr, "shader batch: distinct=%zu incomplete=%d\n", saved.size(),
                         failed);
        }
        static void saveShader(const PipelineShader& part) {
            auto path = std::getenv("MARTINI_FAILED_SHADER");
            if (!path) {
                return;
            }
            auto filename = std::string(path);
            if (!part.stages.empty() && part.stages.front().stage == shader::Program::ps) {
                filename += ".ps";
            }
            if (auto* file = std::fopen(filename.c_str(), "wbx")) {
                auto size = std::fwrite(part.container.data(), 1, part.container.size(), file);
                auto result = std::fclose(file);
                if (result || size != part.container.size()) {
                    std::fputs("failed shader capture incomplete\n", stderr);
                }
            }
        }
        static void diagnoseStage(const shader::Program& stage) {
            auto values =
                shader::buildValues(stage.code, stage.waveSize == 64, stage.vectorRegisters);
            size_t operations = 0;
            for (const auto& body : values.bodies) {
                operations += body.operations.size();
            }
            std::set<std::string_view> names;
            for (const auto& op : shader::decode(stage.code)) {
                names.insert(op.name());
            }
            std::fprintf(stderr, "shader requirements stage=%u blocks=%zu ops=%zu",
                         unsigned(stage.stage), values.bodies.size(), operations);
            for (auto name : names) {
                std::fprintf(stderr, " %.*s", int(name.size()), name.data());
            }
            std::fputc('\n', stderr);
        }
        static void diagnose(const PipelineShader& part) {
            saveShader(part);
            for (const auto& stage : part.stages) {
                try {
                    diagnoseStage(stage);
                } catch (const shader::Error& e) {
                    std::fprintf(stderr, "shader requirements stage=%u unavailable=%.230s\n",
                                 unsigned(stage.stage), e.what());
                }
            }
        }
        static bool scratchFormat(MTLPixelFormat fmt) {
            constexpr MTLPixelFormat formats[] = {
                MTLPixelFormatR8Unorm,     MTLPixelFormatR8Uint,     MTLPixelFormatR8Sint,
                MTLPixelFormatR16Float,    MTLPixelFormatR16Uint,    MTLPixelFormatR16Sint,
                MTLPixelFormatR32Float,    MTLPixelFormatR32Uint,    MTLPixelFormatR32Sint,
                MTLPixelFormatRGBA8Unorm,  MTLPixelFormatRGBA8Uint,  MTLPixelFormatRGBA8Sint,
                MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA16Uint, MTLPixelFormatRGBA16Sint,
                MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Uint, MTLPixelFormatRGBA32Sint};
            return std::ranges::find(formats, fmt) != std::end(formats);
        }
        // uav_clear_regions.rs: the write-only destination need not be renderable.
        void clearRegion(id<MTLTexture> scratch, id<MTLTexture> dest, uint32_t slice,
                         TargetRect rect) {
            int x = std::max(rect.left, 0), y = std::max(rect.top, 0);
            int w = std::min(rect.right, int(dest.width)) - x,
                h = std::min(rect.bottom, int(dest.height)) - y;
            if (w <= 0 || h <= 0) {
                return;
            }
            [blit copyFromTexture:scratch
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, 1)
                        toTexture:dest
                 destinationSlice:slice
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(x, y, 0)];
        }
        bool stagedClear(const ClearTarget& action, id<MTLTexture> dest) {
            if ((!(dest.usage & MTLTextureUsageRenderTarget) && !scratchFormat(dest.pixelFormat)) ||
                action.flags || dest.sampleCount != 1 || dest.textureType == MTLTextureType3D) {
                return false;
            }
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:dest.pixelFormat
                                                                        width:dest.width
                                                                       height:dest.height
                                                                    mipmapped:NO];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageRenderTarget;
            auto scratch = [device.metal_ newTextureWithDescriptor:d];
            if (!scratch) {
                return false;
            }
            countScratch(scratch, Owner::target);
            ClearTarget clear;
            clear.color = action.color;
            if (!clear.encode(command, scratch)) {
                return false;
            }
            if (!openBlit()) {
                return false;
            }
            for (unsigned slice = 0; slice < action.view.count; ++slice) {
                if (action.rects.empty()) {
                    clearRegion(scratch, dest, slice, {0, 0, INT32_MAX, INT32_MAX});
                }
                for (auto r : action.rects) {
                    clearRegion(scratch, dest, slice, r);
                }
            }
            return true;
        }
        bool encode(const ClearTarget& action) {
            try {
                return clearTarget(action);
            } catch (const shader::Error& e) {
                // A failed attachment has no target to modify. Leave the ownership
                // and all later work, including the list's signal, intact.
                if (device.host_.diagnostic()) {
                    std::fprintf(stderr, "Metal refused clear view=%u level=%u: %.240s\n",
                                 action.view.format, action.view.level, e.what());
                }
                return true;
            }
        }
        id<MTLTexture> clearTexture(Payload& data, const ClearTarget& action) {
            if (!action.twinPlane) {
                auto tex = device.target(action.view);
                usePrimary(data, true);
                return tex;
            }
            auto primary = device.texture(data, targetStorageFormat(data.resource));
            std::scoped_lock lock(data.lock);
            touchTexture(data, false, true);
            if (!data.twin) {
                makeTwin(data, primary, MTLPixelFormatInvalid);
            }
            synchronize(data, DepthTwin::color, true);
            return data.twin->planes.at(*action.twinPlane);
        }
        bool clearTarget(const ClearTarget& action) {
            twinWrites.clear();
            auto& data = action.view.resource->data();
            auto texture = clearTexture(data, action);
            if (!texture) {
                return false;
            }
            bool direct = (texture.usage & MTLTextureUsageRenderTarget) &&
                          (action.flags || action.rects.empty());
            if (direct) {
                if (!action.covers(texture)) {
                    return false;
                }
                bool foldable = !action.twinPlane && texture.textureType != MTLTextureType3D;
                auto id = unsigned(passCount);
                waitingClears[id] = {action, texture};
                planner.clear({id, (__bridge const void*)texture, allocation(texture), action.flags,
                               action.view.count, foldable});
            } else {
                end();
                if (!stagedClear(action, texture)) {
                    return false;
                }
            }
            data.gpuOwned = true;
            publishTwins();
            return true;
        }
        bool encode(const Barrier& barrier) {
            // Copies of aliased memory rely on the encoder boundary.
            endBlit();
            planner.barrier();
            if (barrier.discard) {
                barrier.discard->data().gpuOwned = true;
            }
            return true;
        }
        bool encode(const QueryWrite& action) {
            end();
            auto dest = device.slice(action.destination->data(), action.offset, action.length);
            if (!dest.buffer) {
                return false;
            }
            // Match list.rs::resolve_queries. Guest visibility estimates are never telemetry.
            return device.dependencies_.encode(
                command, {},
                [dest, type = action.type, length = action.length,
                 env = device.host_.environment_.get()] {
                    auto* bytes = static_cast<uint8_t*>(dest.buffer.contents) + dest.offset;
                    uint64_t value = type == 0 ? 1u << 20 : type == 1 ? 1u : 0u;
                    for (size_t i = 0; i < length; i += 8) {
                        if (type == 2) {
                            value = QueueDependencies::gpuTicks(env->counterTicks());
                        }
                        std::memcpy(bytes + i, &value, sizeof(value));
                    }
                    return true;
                });
        }
        bool encode(const MemoryPoint& point) {
            end();
            return device.dependencies_.encode(command, point);
        }
    };
    void submitSegment(Encoder& encoder, uint64_t frame,
                       std::span<const MemoryPoint> waitAfter = {}) {
        auto command = encoder.command;
        Interval submit(events_.get(), Stage::submission, frame);
        if (encoder.drawCount) {
            draws_.fetch_add(encoder.drawCount, std::memory_order_relaxed);
        }
        track(command, frame);
        auto group = callbacks_;
        dispatch_group_enter(group);
        auto resources = encoder.pendingResources();
        MTLCommandBufferHandler complete = ^(id<MTLCommandBuffer> work) {
            if (resources) {
                resources(work);
            }
            if (work.status != MTLCommandBufferStatusCompleted || dependencies_.failed()) {
                commandFailed(work);
            }
            --flights_;
            dispatch_group_leave(group);
        };
        dependencies_.submit(command, waitAfter, [this, command, complete] {
            ++flights_;
            [command addCompletedHandler:complete];
        });
        encoder.reportSubmission();
        keepToBudget(frame, encoder.serial);
    }
    void captureRefusal(Encoder& encoder, const ListRecord& list) {
        if (host_.diagnostic() && !capturedBatch_.test_and_set()) {
            encoder.saveBatch(list);
        }
    }
    static std::vector<MemoryPoint> waitGroup(const ListRecord& list, size_t& index) {
        std::vector<MemoryPoint> waits;
        // Adjacent predicates guard the same segment and must hold together.
        for (auto i = index; i < list.operations.size(); ++i) {
            auto point = std::get_if<MemoryPoint>(&list.operations[i]);
            if (!point || point->op != MemoryPoint::compare) {
                break;
            }
            waits.push_back(*point);
            index = i;
        }
        return waits;
    }
    bool encodeList(ListRecord& list, std::optional<Encoder>& encoder, uint64_t frame) {
        std::scoped_lock lock(list.lock);
        if (!list.closed || list.invalidCommands) {
            return false;
        }
        for (size_t i = 0; i < list.operations.size(); ++i) {
            auto& op = list.operations[i];
            auto point = std::get_if<MemoryPoint>(&op);
            if (point && point->op == MemoryPoint::compare) {
                encoder->end();
                auto queue = encoder->command.commandQueue;
                auto waits = waitGroup(list, i);
                submitSegment(*encoder, frame, waits);
                encoder.emplace(Encoder{*this, guestCommand(queue)});
                if (!encoder->command) {
                    return false;
                }
            } else if (!encoder->encodeOperation(op)) {
                captureRefusal(*encoder, list);
                if (!std::holds_alternative<ShaderWork>(op)) {
                    return false;
                }
            }
        }
        // Separate lists may be recorded without a barrier between them.
        encoder->planner.barrier();
        return true;
    }
    void runLists(Object* queue, std::span<Object* const> lists, uint64_t token) {
        std::scoped_lock lock(queue->data().lock);
        auto frame = token ? token : frame_.load();
        Interval encode(events_.get(), Stage::encoding, frame);
        auto command = guestCommand(queue->data().queue);
        if (!command) {
            if (host_.diagnostic()) {
                SubmitFailure::uncommitted("Metal command buffer allocation").report();
            }
            removed_ = true;
            return;
        }
        std::optional<Encoder> encoder(Encoder{*this, command});
        for (auto* obj : lists) {
            auto list = keep(obj);
            if (!list || (obj->methods != lists_.data() && obj->methods != newLists_.data()) ||
                !encodeList(recording(obj), encoder, frame)) {
                encoder->end();
                removed_ = true;
                if (host_.diagnostic()) {
                    SubmitFailure::uncommitted("Metal guest list encoding failed").report();
                    host_.requestExit(removed);
                }
                return;
            }
        }
        encoder->end();
        encode.end();
        submitSegment(*encoder, frame);
    }
    static void executeX(Object* queue, uint32_t count, Object* const* lists, uint64_t token,
                         uint32_t) {
        if (!lists || !count) {
            return;
        }
        @autoreleasepool {
            queue->data().device->runLists(queue, {lists, count}, token);
        }
    }
    struct Plane {
        uint64_t token;
        uint32_t count;
        Object* const* resources;
    };
    template <typename T> static bool readGuest(uint64_t at, T& out) {
        mach_vm_size_t size = 0;
        return mach_vm_read_overwrite(mach_task_self(), at, sizeof(T),
                                      reinterpret_cast<mach_vm_address_t>(&out),
                                      &size) == KERN_SUCCESS &&
               size == sizeof(T);
    }
    using Planes = std::vector<id<MTLTexture>>;
    id<MTLTexture> planeTexture(uint64_t at) {
        Plane plane{};
        if (!readGuest(at, plane) || !plane.count || plane.count > 16 || !plane.resources) {
            return nil;
        }
        auto base = reinterpret_cast<uint64_t>(plane.resources);
        std::shared_ptr<Object> first;
        for (unsigned i = 0; i < plane.count; ++i) {
            Object* resource = nullptr;
            if (!readGuest(base + sizeof(uint64_t) * i, resource)) {
                return nil;
            }
            auto obj = keep(resource);
            if (!obj || obj->methods != resources_.data()) {
                return nil;
            }
            if (i == 0) {
                first = std::move(obj);
            }
        }
        std::scoped_lock lock(first->data().lock);
        return first->data().texture;
    }
    static void selectPlanes(Planes& result) {
        const char* value = std::getenv("BAREMETAL_PRESENT_PLANE");
        if (!value || !*value) {
            return;
        }
        size_t index = 0;
        auto end = value + std::strlen(value);
        auto [p, ec] = std::from_chars(value, end, index);
        if (p == end && ec == std::errc{} && index < result.size()) {
            auto selected = result[index];
            result = {selected};
        }
    }
    Planes gather(uint32_t count, uint64_t base, uint64_t token) {
        auto first = planeTexture(base);
        if (!first) {
            return {};
        }
        Planes result{first};
        if (count < 2) {
            return result;
        }
        for (size_t stride = 24; stride <= 256; stride += 8) {
            uint64_t next = 0;
            if (!readGuest(base + stride, next) || next != token) {
                continue;
            }
            if (auto second = planeTexture(base + stride)) {
                result.push_back(second);
                for (uint32_t i = 2; i < std::min(count, 4u); ++i) {
                    auto extra = planeTexture(base + stride * i);
                    if (!extra) {
                        break;
                    }
                    result.push_back(extra);
                }
                break;
            }
        }
        selectPlanes(result);
        return result;
    }
    // Opt-in diagnostic only. Sample 16 scanlines in the submitting command
    // and inspect them on completion, never on a guest or presentation thread.
    static void inspectPlane(id<MTLCommandBuffer> command, id<MTLTexture> tex, uint64_t frame,
                             unsigned index) {
        if (!tex || tex.framebufferOnly || tex.sampleCount != 1) {
            return;
        }
        auto bytes = tex.pixelFormat == MTLPixelFormatRGBA16Float ? 8u : 4u;
        if (bytes == 4 && tex.pixelFormat != MTLPixelFormatRGBA8Unorm &&
            tex.pixelFormat != MTLPixelFormatBGRA8Unorm &&
            tex.pixelFormat != MTLPixelFormatBGRA8Unorm_sRGB &&
            tex.pixelFormat != MTLPixelFormatRGBA8Unorm_sRGB) {
            return;
        }
        auto pitch = (tex.width * bytes + 255) & ~size_t(255);
        auto rows = [command.device newBufferWithLength:pitch * 16
                                                options:MTLResourceStorageModeShared];
        if (!rows) {
            return;
        }
        auto copy = [command blitCommandEncoder];
        for (size_t n = 0; n < 16; n++) {
            auto origin = MTLOriginMake(0, (2 * n + 1) * tex.height / 32, 0);
            [copy copyFromTexture:tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:origin
                              sourceSize:MTLSizeMake(tex.width, 1, 1)
                                toBuffer:rows
                       destinationOffset:n * pitch
                  destinationBytesPerRow:pitch
                destinationBytesPerImage:pitch];
        }
        [copy endEncoding];
        auto w = tex.width;
        [command addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.status != MTLCommandBufferStatusCompleted) {
                return;
            }
            const auto* src = static_cast<const uint8_t*>(rows.contents);
            size_t rgb = 0, alpha = 0;
            for (size_t y = 0; y < 16; y++) {
                for (size_t x = 0; x < w; x += 8) {
                    uint64_t word = 0;
                    std::memcpy(&word, src + pitch * y + bytes * x, bytes);
                    auto shift = bytes * 6;
                    rgb += (word & ((1ull << shift) - 1)) != 0;
                    alpha += (word >> shift) != 0;
                }
            }
            std::fprintf(stderr, "plane sample frame=%llu index=%u rgb=%zu alpha=%zu width=%zu\n",
                         (unsigned long long)frame, index, rgb, alpha, size_t(w));
        }];
    }
    void inspectPlanes(id<MTLCommandBuffer> command, const Planes& planes, uint64_t frame) {
        if (!host_.diagnostic() || frame % 128 || !std::getenv("MARTINI_INSPECT_PLANES")) {
            return;
        }
        unsigned n = 0;
        for (auto plane : planes) {
            inspectPlane(command, plane, frame, n++);
        }
        inspectPlane(command, presenter_->offscreen(), frame, n);
    }
    std::pair<Planes, uint64_t> presentSources(uint32_t count, const Plane* plane) {
        auto base = reinterpret_cast<uint64_t>(plane);
        uint64_t token = 0;
        if (!plane || !count || !readGuest(base, token)) {
            return {};
        }
        auto planes = gather(count, base, token);
        if (host_.diagnostic()) {
            std::fprintf(stderr, "Metal present planes=%zu/%u\n", planes.size(), count);
        }
        return {std::move(planes), token ? token : frame_.load()};
    }
    std::atomic_uint64_t flights_ = 0;
    struct Picture {
        id<MTLCommandBuffer> command;
        Planes planes;
        uint64_t frame, draws, uploads;
    };
    bool tryPresent(const Picture& picture) {
        if (presenter_->closed() || shutdown_.stop_requested() || removed_) {
            return true;
        }
        if (flights_ >= 48) {
            return false;
        }

        id<CAMetalDrawable> drawable = nil;
        auto state = presenter_->acquire(picture.planes.front(), drawable);
        if (state == PresentPlanes::Result::waiting) {
            return false;
        }
        if (state == PresentPlanes::Result::failed) {
            removed_ = true;
            return true;
        }
        return state == PresentPlanes::Result::hidden || commitPicture(picture, drawable);
    }
    bool commitPicture(const Picture& picture, id<CAMetalDrawable> drawable) {
        auto& [command, planes, frame, draws, uploads] = picture;
        std::shared_ptr<Interval> first;
        if (events_ && initial_.exchange(false)) {
            first = std::make_shared<Interval>(events_.get(), Stage::firstFrame, frame);
        }
        Interval presentation(events_.get(), Stage::presentation, frame);
        if (!presenter_->composeReady(command, planes, drawable, events_.get(), frame)) {
            removed_ = true;
            return true;
        }
        inspectPlanes(command, planes, frame);
        auto seq = ++command_;
        if (events_) {
            trackCompletion(events_, command, drawable, frame, callbacks_, seq);
            events_->push({Event::submitted, frame, now(), 0, 0, uploads, Stage::submission, true,
                           seq, draws, uint32_t(planes.front().width),
                           uint32_t(planes.front().height)});
        }
        if (drawable) {
            [command presentDrawable:drawable];
        }
        auto group = callbacks_;
        dispatch_group_enter(group);
        ++flights_;

        [command addCompletedHandler:^(id<MTLCommandBuffer> work) {
            if (work.status != MTLCommandBufferStatusCompleted) {
                commandFailed(work);
            }
            if (first) {
                first->end();
            }
            --flights_;
            dispatch_group_leave(group);
        }];
        [command commit];
        return true;
    }
    uint32_t presentPlanes(Object* queue, uint32_t count, const Plane* plane) {
        std::scoped_lock lock(queue->data().lock);
        if (presenter_->closed()) {
            host_.requestExit(0);
            return removed;
        }
        auto number = presents_.fetch_add(1, std::memory_order_relaxed) + 1;
        inspectWork(number);
        auto [planes, frame] = presentSources(count, plane);
        if (planes.empty()) {
            return 0;
        }
        auto metal = queue->data().queue;
        auto command = [metal commandBuffer];
        if (!command) {
            return fail;
        }
        auto draws = draws_.exchange(0, std::memory_order_relaxed);
        host_.observeStreamingFrame(draws);
        Picture picture{command, std::move(planes), frame, draws,
                        events_ ? events_->takeUploads() : 0};
        dependencies_.ordered(metal,
                              [this, work = std::move(picture)] { return tryPresent(work); });
        return removed_ ? removed : 0;
    }
    static uint32_t present(Object* queue, uint32_t count, const Plane* plane, uint64_t) {
        @autoreleasepool {
            return queue->data().device->presentPlanes(queue, count, plane);
        }
    }
    struct PageRange {
        uint32_t kind, first, count;
    };
    struct PageBatch {
        uint64_t destination;
        uint32_t count;
        const PageRange* ranges;
    };
    static_assert(sizeof(PageRange) == 12 && sizeof(PageBatch) == 24);
    // queue.rs::copy_page_mappings publishes aliases on the calling thread.
    // The streamer can recycle a pool page as soon as the call returns, even
    // when an earlier queue wait is outstanding.
    struct PageMapper {
        Host& host;
        uint64_t pool, pages;
        static constexpr uint64_t page = 65536;
        bool map(uint64_t at, uint64_t source, uint64_t bytes) const {
            Host::PageRun run{at, source, bytes};
            return host.mapPool({&run, 1});
        }
        bool apply(uint64_t at, PageRange range) const {
            auto [kind, first, count] = range;
            if (kind == 3 || !count) {
                return true;
            }
            if (kind == 2) {
                return map(at, 0, page * count);
            }
            if (kind > 1 || uint64_t(first) + (kind ? 1 : count) > pages) {
                return false;
            }
            auto source = pool + first * page;
            if (!kind) {
                return map(at, source, page * count);
            }
            for (uint32_t i = 0; i < count; ++i) {
                if (!map(at + i * page, source, page)) {
                    return false;
                }
            }
            return true;
        }
        bool batch(const PageBatch& batch) const {
            if (!batch.ranges) {
                return true;
            }
            bool ok = true;
            auto at = batch.destination;
            for (auto range : std::span(batch.ranges, batch.count)) {
                auto bytes = page * range.count;
                if (at > UINT64_MAX - bytes) {
                    return false;
                }
                ok &= apply(at, range);
                at += bytes;
            }
            return ok;
        }
    };
    static uint32_t mapPages(Object* q, uint32_t count, const PageBatch* batches, uint64_t pool,
                             uint32_t pages, uint32_t) {
        if ((!batches && count) || pool > UINT64_MAX - pages * PageMapper::page) {
            return invalid;
        }
        PageMapper mapper{q->data().device->host_, pool, pages};
        bool ok = true;
        for (auto& batch : std::span(batches, count)) {
            ok &= mapper.batch(batch);
        }
        // A bad range does not discard the rest of the batch or remove the device.
        if (!ok) {
            static std::once_flag warning;
            std::call_once(warning,
                           [] { std::fprintf(stderr, "Metal guest page mapping failed\n"); });
        }
        return 0;
    }
    void bindQueue(std::span<uint64_t> slots, size_t offset) {
        slots[10] = host_.method(
            "iwi>v",
            +[](Object* q, uint32_t n, Object* const* lists) { executeX(q, n, lists, 0, 0); });
        slots[11] = slots[12] = slots[13] = host_.method("i>v", +[](Object*) {});
        slots[29 + offset] = host_.method("iwiiww>w", mapPages);
        slots[30 + offset] = host_.method("iwii>w", present);
        slots[33 + offset] = host_.method("iwiiw>v", executeX);
        slots[14 + offset] = host_.method(
            "iii>w", +[](Object* q, Object* f, uint64_t v) { return queueEvent(q, f, v, true); });
        slots[15 + offset] = host_.method(
            "iii>w", +[](Object* q, Object* f, uint64_t v) { return queueEvent(q, f, v, false); });
        slots[16 + offset] = host_.method(
            "ii>w", +[](Object*, uint64_t* out) -> uint32_t {
                if (!out) {
                    return invalid;
                }
                *out = QueueDependencies::gpuFrequency;
                return 0;
            });
        slots[17 + offset] = host_.method(
            "iii>w", +[](Object* q, uint64_t* gpu, uint64_t* cpu) -> uint32_t {
                if (!gpu || !cpu) {
                    return invalid;
                }
                auto count = q->data().device->host_.environment_->counterTicks();
                *gpu = QueueDependencies::gpuTicks(count);
                *cpu = count;
                return 0;
            });
        slots[26 + offset] = host_.method(
            "ii>i", +[](Object* q, QueueDesc* desc) {
                if (desc) {
                    *desc = q->data().desc;
                }
                return desc;
            });
        slots[32 + offset] = host_.method(
            "iiiii>w", +[](Object* q, Object* f, uint64_t v, uint64_t, uint64_t) {
                return queueEvent(q, f, v, true);
            });
        host_.requireMethods(slots, "D3D12Queue");
    }
    void bindFence() {
        fences_[8] = host_.method("i>i", +[](Object* obj) { return obj->value.load(); });
        fences_[9] = host_.method("iii>w", arm);
        fences_[10] = host_.method("ii>w", signal);
        fences_[11] = host_.method("i>w", +[](Object* obj) { return obj->data().desc.flags; });
        fences_[12] = host_.method("i>i", +[](Object* obj) { return &obj->value; });
        host_.requireMethods(fences_, "D3D12Fence");
    }

  public:
    explicit GraphicsDevice(Host& host) : host_(host) {
        root_.methods = methods_.data();
        root_.device = this;
        host_.bind("D3D12XboxCreateDevice", "iiii>w", create);
        objects();
        allocatorMethods();
        frameMethods();
        pipelineMethods();
        signatureMethods();
        memoryMethods();
        resourceMethods();
        descriptorMethods();
        viewMethods();
        bindFence();
        bindQueue(queues_, 0);
        bindQueue(newQueues_, 2);
        methods_[7] = host_.method("i>w", +[](Object*) { return 1u; });
        methods_[8] = host_.method("iiii>w", makeQueue);
        methods_[13] = host_.method("iwiw>w", featureSupport);
        methods_[69] = host_.method("i>v", +[](Object*) {});
        methods_[26] = host_.method("iiww>i", heapProperties);
        methods_[36] = host_.method("iiwii>w", makeFence);
        methods_[37] = host_.method(
            "i>w", +[](Object* obj) { return obj->data().device->removed_ ? removed : 0; });
        methods_[48] = host_.method("iiii>w", makeQueueX);
        host_.requireMethods(methods_, "D3D12Device");
    }
    std::array<uint64_t, 2> drawn() const {
        return {presents_.load(std::memory_order_relaxed),
                recorded_.draws.load(std::memory_order_relaxed)};
    }
    std::array<uint64_t, 2> encoders() const {
        return {planned_.passes.load(std::memory_order_relaxed),
                planned_.compute.load(std::memory_order_relaxed)};
    }
    void setDisplay(std::shared_ptr<PresentPlanes> presenter) {
        presenter_ = std::move(presenter);
    }
    void inputBoundary(bool start) {
        if (events_) {
            events_->push({start ? Event::routeStart : Event::routeEnd, frame_.load(), now()});
        }
    }
    void setTelemetry(std::shared_ptr<Events> events) {
        events_ = std::move(events);
    }
    void diagnosticReadback() {
        auto dest = std::getenv("MARTINI_FINAL_FRAME");
        auto texture = presenter_->offscreen();
        if (!dest || !texture || !host_.diagnostic()) {
            return;
        }
        auto w = texture.width, h = texture.height;
        auto pitch = (w * 4 + 255) & ~size_t(255);
        auto bytes = [metal_ newBufferWithLength:pitch * h options:MTLResourceStorageModeShared];
        if (!bytes) {
            return;
        }
        auto queue = [metal_ newCommandQueue];
        auto cmd = [queue commandBuffer];
        auto blit = [cmd blitCommandEncoder];
        if (!blit) {
            return;
        }
        [blit copyFromTexture:texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(w, h, 1)
                            toBuffer:bytes
                   destinationOffset:0
              destinationBytesPerRow:pitch
            destinationBytesPerImage:pitch * h];
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            return;
        }
        std::vector<uint8_t> rgb(3 * w);
        auto* file = std::fopen(dest, "wbx");
        if (!file) {
            return;
        }
        std::fprintf(file, "P6\n%zu %zu\n255\n", size_t(w), size_t(h));
        for (size_t y = 0; y < h; ++y) {
            auto* src = static_cast<uint8_t*>(bytes.contents) + pitch * y;
            for (size_t x = 0; x < w; ++x) {
                rgb[3 * x] = src[x * 4 + 2];
                rgb[3 * x + 1] = src[x * 4 + 1];
                rgb[3 * x + 2] = src[x * 4];
            }
            if (std::fwrite(rgb.data(), 1, rgb.size(), file) != rgb.size()) {
                break;
            }
        }
        std::fclose(file);
    }
    void interrupt() {
        shutdown_.request_stop();
        compiler_.interrupt();
    }
    void finish() {
        interrupt();
        dependencies_.finish();
        compiler_.finish();
        dispatch_group_wait(callbacks_, DISPATCH_TIME_FOREVER);
        diagnosticReadback();
    }
};
std::array<uint64_t, 2> Host::drawn() const {
    return graphics_->drawn();
}
std::array<uint64_t, 2> Host::encoders() const {
    return graphics_->encoders();
}
void Host::setDisplay(std::shared_ptr<PresentPlanes> presenter) {
    graphics_->setDisplay(std::move(presenter));
}
void Host::inputBoundary(bool start) {
    graphics_->inputBoundary(start);
}
void Host::setTelemetry(std::shared_ptr<Events> events) {
    graphics_->setTelemetry(std::move(events));
}
void Host::interruptGraphics() {
    graphics_->interrupt();
}
void Host::finishGraphics() {
    graphics_->finish();
}
std::shared_ptr<GraphicsDevice> bindGraphics(Host& host) {
    return std::make_shared<GraphicsDevice>(host);
}
} // namespace martini::xbox
