#include "descriptor_views.hpp"
#include "metalfx_temporal.hpp"
#include "metalfx_upscaling.hpp"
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
#include "temporal_reconstruction.hpp"
#include "texture_computer.hpp"
#include "verify_shader_pack.hpp"
#include "xbox_host/game_runtime.hpp"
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
#include <exception>
#include <format>
#include <list>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <map>
#include <ranges>
#include <set>
#include <simd/simd.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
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
struct TextureHasher {
    static constexpr uint64_t p1 = 0x9e3779b185ebca87ull, p2 = 0xc2b2ae3d27d4eb4full,
                              p3 = 0x165667b19e3779f9ull, p4 = 0x85ebca77c2b2ae63ull;
    uint64_t l[4] = {p1 + p2, p2, 0, 0 - p1};
    void block(const void* at, uint64_t tail) {
        uint64_t w[4];
        std::memcpy(w, at, sizeof(w));
        for (unsigned i = 0; i < 4; i++) {
            l[i] = std::rotl(l[i] + (w[i] ^ tail) * p2, 31) * p1;
        }
    }
    // Every intermediate block must be a multiple of 32 bytes. Only the
    // final chunk carries a length-tagged tail, as in content_hash.rs.
    void blocks(std::span<const uint8_t> bytes) {
        while (bytes.size() >= 32) {
            block(bytes.data(), 0);
            bytes = bytes.subspan(32);
        }
    }
    TextureHash finish(std::span<const uint8_t> bytes, uint64_t total) {
        auto len = total * p4;
        blocks(bytes);
        bytes = bytes.last(bytes.size() % 32);
        std::array<uint8_t, 32> tail{};
        std::ranges::copy(bytes, tail.begin());
        block(tail.data(), bytes.size() * p3);
        auto mix = [](uint64_t x) {
            x = (x ^ (x >> 33)) * p2;
            x = (x ^ (x >> 29)) * p3;
            return x ^ (x >> 32);
        };
        auto a =
            std::rotl(l[0], 1) ^ std::rotl(l[1], 7) ^ std::rotl(l[2], 12) ^ std::rotl(l[3], 18);
        auto b = (l[0] + l[1] * p4) ^ (l[2] * p1) ^ std::rotl(l[3], 29);
        return {mix(a ^ len), mix((b + len) ^ p3)};
    }
};
TextureHash textureHash(std::span<const uint8_t> bytes) {
    return TextureHasher{}.finish(bytes, bytes.size());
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
struct TextureWatch {
    uint64_t address, length;
    bool target;
    std::mutex lock;
    std::optional<TextureHash> seen;
    uint64_t epoch = 0;
    bool sparse = false;
    std::atomic_bool dirty = false;
    TextureWatch(uint64_t at, size_t size, bool rt) : address(at), length(size), target(rt) {}
    void saw(TextureHash hash, bool partial) {
        std::scoped_lock guard(lock);
        ++epoch;
        seen = hash;
        sparse = partial;
        dirty.store(false, std::memory_order_release);
    }
};
// native/textures.rs::probe_round. Charge only the time reading probes, not
// shader compilation or command encoding between texture binds.
struct ProbeRound {
    uint64_t serial, frame;
    bool seriesX;
    size_t whole = 0, spare = 0, glyphBytes = 0;
    unsigned glyphs = 0, films = 0;
    struct Budget {
        unsigned probes = 0;
        uint64_t nanos = 0;
    } hot{}, blank{};
    static bool enabled(const char* key, bool fallback = false) {
        auto value = std::getenv(key);
        return value ? std::string_view(value) == "1" : fallback;
    }
    bool glyph(size_t size) {
        if (glyphs >= 16 || glyphBytes + size > (16u << 20)) {
            return false;
        }
        ++glyphs;
        glyphBytes += size;
        return true;
    }
    bool periodic(size_t bytes, bool seen) {
        if (seen && spare >= (1u << 20)) {
            return false;
        }
        whole += bytes;
        if (seen) {
            spare += bytes;
        }
        return true;
    }
    struct Time {
        std::mutex lock;
        uint64_t frame = 0, spent = 0;
        uint64_t reserve(uint64_t current, uint64_t elapsed) {
            std::scoped_lock guard(lock);
            if (current > frame) {
                frame = current;
                spent = 0;
            }
            if (current != frame) {
                return 400000;
            }
            spent += elapsed;
            return 400000 - std::min<uint64_t>(400000, spent / 2);
        }
    };
    Time* shared = nullptr;
    uint64_t allowance = 400000;
    void charge(bool empty, uint64_t nanos) {
        (empty ? blank : hot).nanos += nanos;
        if (shared) {
            shared->reserve(frame, nanos);
        }
    }
    bool available(bool empty) {
        auto& budget = empty ? blank : hot;
        return budget.probes++ < 32 || (budget.nanos < allowance && whole < (8u << 20));
    }
};
// The watch compares every logical row. Multiple disconnected changes
// require the complete level, including any page the title never reported.
struct WatchedRows {
    struct Band {
        unsigned first, count;
    };
    std::vector<TextureHash> last;
    Band compare(const uint8_t* src, size_t pitch, size_t width, unsigned count) {
        Band all{0, count};
        bool partial = last.size() == count;
        last.resize(count);
        unsigned first = count, end = 0;
        for (unsigned y = 0; y < count; ++y) {
            auto hash = textureHash({src + pitch * y, width});
            if (last[y] != hash) {
                if (end && end != y) {
                    partial = false;
                }
                first = std::min(first, y);
                end = y + 1;
                last[y] = hash;
            }
        }
        return partial && end ? Band{first, end - first} : all;
    }
};
// Keep only the bytes' identities between submissions. Physical pins last
// through the reader batch; an old probe cannot retain a page allocation.
struct ResidentContent {
    struct Piece {
        size_t offset, size;
        TextureHash content;
    };
    TextureHash full;
    size_t extent;
    std::vector<Piece> pieces;
    ResidentContent(const ResidentTexture& source, std::span<const uint8_t> image, TextureHash hash)
        : full(hash), extent(image.size()) {
        pieces.reserve(source.pieces.size());
        for (const auto& part : source.pieces) {
            pieces.push_back(
                {part.offset, part.size, textureHash(image.subspan(part.offset, part.size))});
        }
    }
    bool matches(const ResidentTexture& source) const {
        return std::ranges::equal(
            pieces, source.pieces, [](const Piece& then, const ResidentTexture::Piece& now) {
                return then.offset == now.offset && then.size == now.size &&
                       then.content == textureHash({now.bytes.get(), now.size});
            });
    }
};
struct TextureProbe {
    TextureHash samples{}, full{};
    std::shared_ptr<const ResidentContent> resident{};
    WatchedRows rows{};
    uint64_t cursor = 0, residentBytes = 0;
    unsigned skipped = 0, backoff = 0, first = UINT32_MAX;
    uint32_t uploaded = 0;
    std::shared_ptr<TextureWatch> watch{};
    bool loaded = false, sparse = false, forceWhole = false, sampledWrites = true, blank = false;
    bool seriesX = false, targetBaseline = false;
    uint64_t lastFrame = 0, uploads = 0, hotUntil = 0;
    uint8_t partialRewrites = 0;
    static constexpr size_t wholeLimit = 4u << 20;
    bool atlas(const ResourceDesc& desc) const {
        return desc.dimension == 3 && desc.depth == 1 && desc.format == 65 && mipCount(desc) == 1 &&
               !(desc.flags & 7) && residentBytes >= (256u << 10) && residentBytes <= wholeLimit;
    }
    bool glyph(const ResourceDesc& desc) const {
        return desc.dimension == 3 && desc.depth == 1 && mipCount(desc) == 1 && !(desc.flags & 7) &&
               uploads && residentBytes <= wholeLimit && (partialRewrites >= 2 || atlas(desc));
    }
    static bool awaitsWrite(const ResourceDesc& desc) {
        return mipCount(desc) == 1 && copyElement(desc.format).bytes <= 2 && !(desc.flags & 7);
    }
    bool film(const ResourceDesc& desc) const {
        return uploads && residentBytes >= (128u << 10) && awaitsWrite(desc) && !atlas(desc);
    }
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
                auto mip = textureAddressForConsole(desc, layout, 0, i, seriesX);
                take(mip.offset(mip.width / 2, mip.height / 2, 0) & ~size_t(255));
            }
        }
        return textureHash(std::span(data).first(used));
    }
    bool periodic(ProbeRound& round) {
        if (uploads < 2 || residentBytes > wholeLimit) {
            return false;
        }
        auto every = sampledWrites ? (8u << backoff) : 1u;
        skipped = std::min(every, skipped + 1);
        return skipped >= every && round.periodic(residentBytes, sampledWrites);
    }
    TextureHash samplePinned(const ResourceDesc& desc, const TextureLayout& layout,
                             uint64_t address, const UploadPin* lease) const {
        if (lease && lease->backing && !lease->current.expired()) {
            auto value = sample(desc, layout, address, {lease->backing.get(), layout.size});
            std::atomic_thread_fence(std::memory_order_acq_rel);
            if (!lease->current.expired()) {
                return value;
            }
        }
        return sample(desc, layout, address);
    }
    template <class Pin>
    bool due(const ResourceDesc& desc, const TextureLayout& layout, uint64_t address,
             ProbeRound& round, Pin&& pin) {
        static const bool once = ProbeRound::enabled("MARTINI_PROBE_ONCE_A_FRAME", true);
        static const bool everyFilm = ProbeRound::enabled("MARTINI_FILMS_EACH_SUBMISSION");
        bool video = everyFilm && film(desc) && round.films++ < 64;
        if (round.frame && round.frame == lastFrame && !video && once) {
            return false;
        }
        lastFrame = round.frame;
        if (glyph(desc) && round.glyph(residentBytes)) {
            hotUntil = round.serial + 600;
            return true;
        }
        if (!video && (!blank && round.serial > hotUntil)) {
            return false;
        }
        if (!video && !round.available(blank)) {
            return false;
        }
        auto start = now();
        bool differs = samples != samplePinned(desc, layout, address, pin());
        round.charge(blank, now() - start);
        return differs || (!blank && periodic(round));
    }
    void unchanged() {
        if (sampledWrites) {
            backoff = std::min(backoff + 1, 5u);
        } else {
            sampledWrites = true;
        }
    }
    void newContent(const ResourceDesc& desc, TextureHash hash, TextureHash probe, bool empty,
                    uint64_t serial) {
        sampledWrites = !loaded || samples != probe;
        if (!empty && uploads > 0 && !sampledWrites && partialRewrites < UINT8_MAX) {
            ++partialRewrites;
        }
        if (!empty && !(desc.flags & 3)) {
            if (uploads) {
                hotUntil = serial + 600;
            } else if (awaitsWrite(desc)) {
                hotUntil = UINT64_MAX;
            }
        }
        blank = empty;
        samples = probe;
        full = hash;
        backoff = 0;
        loaded = true;
    }
    bool requiresCopy(const TextureLayout& layout, uint64_t address, ProbeRound& round,
                      bool notified) {
        // Always consume the write journal first. A reported page overrides
        // frame throttling, even for an otherwise cold, unreadable mip.
        residentBytes = layout.size;
        seriesX = round.seriesX;
        notified |= std::exchange(forceWhole, false);
        notified |= textureWrittenSince(cursor, address, layout.size);
        return !loaded || notified;
    }
    bool compare(const ResourceDesc& desc, const TextureLayout& layout, uint64_t address,
                 std::span<const uint8_t> snapshot, uint64_t serial,
                 const ResidentTexture* source) {
        skipped = 0;
        auto hash = textureHash(snapshot);
        resident = source ? std::make_shared<ResidentContent>(*source, snapshot, hash) : nullptr;
        if (loaded && full == hash) {
            unchanged();
            return false;
        }
        newContent(desc, hash, sample(desc, layout, address, snapshot),
                   std::ranges::all_of(snapshot, [](uint8_t v) { return !v; }), serial);
        return true;
    }
};
// The scan thread holds only weak subscriptions. It never retains a Metal
// resource or dereferences a guest pointer; guest ranges can disappear in a
// scan. A newer upload invalidates the result by advancing the entry epoch.
class TextureScanner {
    using Entry = std::weak_ptr<TextureWatch>;
    std::vector<Entry> entries_;
    std::mutex lock_;
    std::condition_variable changed_;
    bool stopping_ = false;
    std::thread thread_;
    static uint64_t scanRate(std::string_view value) {
        auto first = value.find_first_not_of(" \t\n\r");
        if (first == value.npos) {
            return 300;
        }
        auto last = value.find_last_not_of(" \t\n\r");
        uint64_t result = 0;
        auto* end = value.data() + last + 1;
        auto [p, error] = std::from_chars(value.data() + first, end, result);
        return p == end && error == std::errc{} ? result : 0;
    }
    bool pause(std::chrono::nanoseconds interval) {
        std::unique_lock guard(lock_);
        return changed_.wait_for(guard, interval, [&] { return stopping_; });
    }
    bool pace(size_t bytes) {
        static const auto rate = [] {
            auto* raw = std::getenv("MARTINI_TEXTURE_SCAN_MBPS");
            return scanRate(raw ? raw : "");
        }();
        return rate && pause(std::chrono::nanoseconds(((bytes * 1000000000ull) >> 20) / rate));
    }
    bool scan(TextureWatch& entry, std::span<uint8_t> buffer) {
        std::unique_lock guard(entry.lock);
        auto epoch = entry.epoch;
        bool partial = entry.sparse;
        guard.unlock();
        TextureHasher hash;
        bool sparse = false;
        TextureHash result{};
        for (size_t offset = 0; offset < entry.length; offset += buffer.size()) {
            auto part = buffer.first(std::min<size_t>(buffer.size(), entry.length - offset));
            sparse |= !TextureProbe::read(entry.address + offset, part, partial);
            if (offset + part.size() == entry.length) {
                result = hash.finish(part, entry.length);
            } else {
                hash.blocks(part);
            }
            if (pace(part.size())) {
                return false;
            }
        }
        guard.lock();
        if (epoch == entry.epoch) {
            if (entry.seen != result && (!entry.target || entry.seen)) {
                entry.dirty.store(true, std::memory_order_release);
            }
            entry.seen = result;
            entry.sparse = sparse;
        }
        return true;
    }
    void run() {
        std::vector<uint8_t> block(1u << 20);
        std::vector<Entry> snapshot;
        while (!pause(std::chrono::milliseconds(5))) {
            {
                std::scoped_lock guard(lock_);
                std::erase_if(entries_, [](const auto& entry) { return entry.expired(); });
                snapshot = entries_;
            }
            for (const auto& weak : snapshot) {
                if (auto entry = weak.lock(); entry && !scan(*entry, block)) {
                    return;
                }
            }
        }
    }

  public:
    ~TextureScanner() {
        if (thread_.joinable()) {
            {
                std::scoped_lock guard(lock_);
                stopping_ = true;
            }
            changed_.notify_one();
            thread_.join();
        }
    }
    void follow(TextureProbe& probe, uint64_t address, size_t length, bool target) {
        static const bool scanTargets = [] {
            auto* raw = std::getenv("MARTINI_SCAN_TARGETS");
            return raw && *raw && std::string_view(raw) != "0";
        }();
        if ((target && !scanTargets) || !length || !address || length > UINT64_MAX - address) {
            return;
        }
        if (probe.watch && probe.watch->address == address && probe.watch->length == length) {
            return;
        }
        probe.watch = std::make_shared<TextureWatch>(address, length, target);
        std::scoped_lock guard(lock_);
        entries_.push_back(probe.watch);
        if (!thread_.joinable()) {
            thread_ = std::thread([this] { run(); });
        }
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
    // Encoders can overlap. A racing stamp can only cause a redundant retain;
    // each encoder keeps its own references until actual Metal completion.
    std::atomic_uint64_t retainedBy = 0;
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
// Two generations per backing. Fit ranges before looking up the view;
// draw tables retain evicted child views until the command completes.
struct ImageViews {
    using Key = std::array<NSUInteger, 8>;
    std::map<Key, id<MTLTexture>> hot, cold;
    void clear() {
        hot.clear();
        cold.clear();
    }
    id<MTLTexture> get(const Key& key, const auto& make) {
        if (auto hit = hot.find(key); hit != hot.end()) {
            return hit->second;
        }
        auto previous = cold.extract(key);
        id<MTLTexture> view = previous.empty() ? make() : previous.mapped();
        if (!view) {
            throw shader::Error("compute image view");
        }
        if (hot.size() >= 128) {
            hot.swap(cold);
            hot.clear();
        }
        hot.emplace(key, view);
        return view;
    }
};
// A linked shader can be used by thousands of draws. Compile the addresses
// it names as (root, offset) operations, not guest or host pointers. Retain
// the immutable program, never its heap or any previous draw's values.
struct ImageOperands {
    MetalShader stage;
    struct Operand {
        unsigned slot, offset;
    };
    std::vector<Operand> direct;
    std::vector<unsigned> indexed;
    bool usesHeap;
    explicit ImageOperands(const MetalShader& program) : stage(program) {
        for (unsigned i = 0; i < stage->images.size(); ++i) {
            const auto& origin = stage->images[i].origin;
            if (origin.heap) {
                indexed.push_back(i);
            } else if (!origin.direct && origin.index.user >= 128) {
                direct.push_back({origin.slot, origin.offset});
            }
        }
        usesHeap = !indexed.empty() || !stage->loopBindings.empty() || stage->textureReach ||
                   stage->textureList;
    }
};
// A pipeline owns its shader list for its lifetime. Only the serial submitter
// fills these plans, and only after the translation has actually been published.
// A variant missing from the first draw may still be available at a later draw.
struct ImageWiring {
    struct Part {
        const PipelineShader& shader;
        std::unique_ptr<ImageOperands> native, rect, threads;
    };
    std::vector<Part> parts;
    const PipelineShader *raster = nullptr, *pixel = nullptr;
    std::optional<std::vector<ImageOperands>> linked;
    explicit ImageWiring(const Pipeline& pipeline) {
        parts.reserve(pipeline.shaders.size());
        for (const auto& part : pipeline.shaders) {
            parts.push_back({*part, {}, {}, {}});
            if (part->stage == ShaderStage::mesh || part->stage == ShaderStage::vertex) {
                raster = part.get();
            }
            if (part->stage == ShaderStage::pixel) {
                pixel = part.get();
            }
        }
    }
};
struct Payload {
    struct TextureOrigin {
        uint64_t address;
        bool pool;
        auto operator<=>(const TextureOrigin&) const = default;
    };
    // A placed alias can name the owner's GPU-only contents across submissions.
    // The device index lock protects this link. Do not retain freed owners.
    struct Alias {
        std::weak_ptr<GraphicsObject> owner;
        TextureOrigin origin{};
        uint64_t guestCursor = 0, ownerCursor = 0;
    } alias;
    // Only the serial lowering thread uses these indices. An alias belongs to
    // the guest name; a prepared request belongs to its physical owner. Neither
    // keeps a pointer into a retired command (or retains the guest object).
    struct TextureRows {
        uint64_t serial = 0;
        uint32_t alias = UINT32_MAX, request = UINT32_MAX;
        TextureRows& forCommand(uint64_t current) {
            if (serial != current) {
                *this = {current};
            }
            return *this;
        }
    } textureRows;
    uint32_t stride = 0;
    std::vector<IndirectArgument> arguments;
    QueryDesc queryDesc{};
    std::shared_ptr<Pipeline> program;
    std::unique_ptr<ImageWiring> imageWiring;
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
    ImageViews imageViews;
    std::shared_ptr<TextureCharge> textureBytes, twinBytes;
    std::shared_ptr<DepthTwin> twin;
    void forgetTwin() {
        if (twinBytes) {
            twinBytes->defer();
            twinBytes.reset();
        }
        twin.reset();
    }
    uint64_t used = 0, heapRead = 0, backRevision = 0;
    uint64_t checkedBy = 0; // guarded by lock, like probe
    bool everUnordered = false, evicted = false;
    std::atomic_bool gpuOwned = false;
    bool barrierOwned = false, barrierMapped = false;
    uint64_t writeSerial = 0, copiedWrite = 0, aliasDue = 0, aliasSync = 0;
    std::weak_ptr<GraphicsObject> blockSource;
    TextureProbe probe;
    bool sampledPlacement = false, placedView = false;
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
    QueueDependencies::Ticket unmadeQueue;
    QueueDependencies::Timeline fenceTimeline;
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
struct RasterBindings {
    uint32_t rate = 0, depthOrder = 0;
    std::array<uint32_t, 2> combiners{};
    std::array<float, 2> bounds{0, 1};
    uint32_t topology = 0, stencil = 0;
    std::array<float, 4> factor{1, 1, 1, 1};
    std::vector<Viewport> viewports;
    std::vector<TargetRect> scissors;
    BufferView index;
    std::array<BufferView, 32> vertex;

    std::array<Attachment, 8> colors{};
    Attachment depth;
    uint64_t sampleMask = UINT64_MAX;
};
using RootWords = std::array<uint32_t, 128>;
struct Bindings {
    std::shared_ptr<const RasterBindings> raster;
    std::array<std::shared_ptr<GraphicsObject>, 2> heaps;
    std::shared_ptr<const StageArguments> stage;
    std::shared_ptr<const RootWords> inlineRoot;
};
// List setters and issue share the list lock. A setter detaches only the
// portion already referenced by a draw. Captured state owns its resources;
// guest descriptors and the memory behind root addresses are still read late.
struct ListBindings {
    std::array<std::shared_ptr<GraphicsObject>, 2> heaps;
    RasterBindings& raster() {
        return edit(raster_);
    }
    StageArguments& stage(bool compute) {
        return edit(stages_[compute]);
    }
    Bindings capture(bool compute, const ListBytes& commands) {
        // Unlike the setters, writes to these guest registers bypass the host.
        const auto& words = compute ? commands.compute : commands.graphics;
        auto& root = words_[compute];
        if (!root || std::memcmp(root->data(), words, sizeof(RootWords))) {
            root = std::make_shared<const RootWords>(std::to_array(words));
        }
        return {raster_, heaps, stages_[compute], root};
    }

  private:
    template <class T> static T& edit(std::shared_ptr<T>& state) {
        if (state.use_count() != 1) {
            state = std::make_shared<T>(*state);
        }
        return *state;
    }
    std::shared_ptr<RasterBindings> raster_ = std::make_shared<RasterBindings>();
    std::array<std::shared_ptr<StageArguments>, 2> stages_{std::make_shared<StageArguments>(),
                                                           std::make_shared<StageArguments>()};
    std::array<std::shared_ptr<const RootWords>, 2> words_{};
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
using Recording = std::vector<Operation>;
using ClosedList = std::shared_ptr<const Recording>;
struct ListRecord : Record {

    ListBytes commands{};
    ListBindings bindings;
    Recording operations;
    ClosedList submitted;
    const Recording& commandsToSave() const {
        return submitted ? *submitted : operations;
    }
};
static_assert(offsetof(GraphicsObject, value) == 16 && sizeof(GraphicsObject) == 24);
static_assert(offsetof(ListBytes, shadow) + sizeof(GraphicsObject) == 0x544);
static_assert(sizeof(Record) == sizeof(Payload) + sizeof(GraphicsObject));
} // namespace martini::xbox
#include "guest_recording.hpp"
namespace martini::xbox {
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
    id<MTLBuffer> atomicLocks_ = nil;
    std::mutex shaderWordsLock_;
    id<MTLBuffer> shaderWords(id<MTLBuffer> __strong& buffer, NSString* name) {
        std::scoped_lock guard(shaderWordsLock_);
        if (!buffer) {
            constexpr uint64_t bytes = 65536 * sizeof(uint32_t);
            buffer = allocateBuffer(metal_, events_, Owner::descriptor, bytes);
            if (!buffer) {
                throw shader::Error("shader word buffer");
            }
            std::memset(buffer.contents, 0, bytes);
            buffer.label = name;
        }
        return buffer;
    }
    id<MTLBuffer> atomicLocks() {
        return shaderWords(atomicLocks_, @"Martini atomic image locks");
    }
    MetalBackend backend_;
    struct RayProbe;
    std::shared_ptr<RayProbe> rayProbe_;
    friend void installRayProbe(Host&, const Image&);
    std::atomic_bool newer_ = false, removed_ = false;
    std::atomic_bool builderHeld_ = false;
    std::shared_ptr<Events> events_;
    std::unique_ptr<GuestRecording> graph_ = GuestRecording::open();
    std::shared_ptr<UploadBlocks> uploadBlocks_ = std::make_shared<UploadBlocks>();
    std::shared_ptr<PresentPlanes> presenter_ = std::make_shared<PresentPlanes>();
    std::atomic_bool initial_ = true;
    std::stop_source shutdown_;
    std::unordered_map<Object*, std::shared_ptr<Object>> objects_;
    dispatch_group_t callbacks_ = dispatch_group_create();
    // Trace handlers only own Events. A lost command must not keep the
    // guest alive solely for a GPU timestamp which will never arrive.
    dispatch_group_t traceCallbacks_ = dispatch_group_create();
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
    std::atomic_uint64_t previousMeshCount_ = 0;
    std::atomic_flag capturedBatch_;
    // A boot probe needs to distinguish an empty guest stream from missing
    // Metal commands without enabling plane readbacks on every probe.
    bool inspectWork_ =
        std::getenv("MARTINI_INSPECT_PLANES") || std::getenv("MARTINI_FAILED_BATCH");
    void reportHeldWrites(uint64_t frame) const {
        static const bool verify = [] {
            auto mode = std::getenv("MARTINI_VALUE_EVENTS");
            return mode && std::string_view(mode) == "verify";
        }();
        if (!verify || frame % 64) {
            return;
        }
        auto [pieces, slots, changes, named, missed, unjudged] = dependencies_.lateCounts();
        if (pieces) {
            std::fprintf(stderr,
                         "held tables: frame=%llu pieces=%llu slots=%llu changes=%llu "
                         "named=%llu missed=%llu unjudged=%llu\n",
                         frame, pieces, slots, changes, named, missed, unjudged);
        }
    }
    void inspectWork(uint64_t frame) const {
        reportHeldWrites(frame);
        static const bool cacheTrace = [] {
            auto value = std::getenv("MARTINI_TRACE_SHADER_CACHE");
            return value && *value && std::string_view(value) != "0";
        }();
        if (cacheTrace && frame % 64 == 0) {
            auto stats = shaderStats().snapshot();
            std::fprintf(stderr,
                         "native shader cache: frame=%llu cached=%llu translated=%llu "
                         "pipelines_cached=%llu pipelines_built=%llu deferred=%llu\n",
                         frame, stats.shaderHits, stats.shaderMisses, stats.cached, stats.pipelines,
                         stats.putOff);
        }
        if (inspectWork_ && host_.diagnostic() && frame % 64 == 0) {
            recorded_.report(frame, "recorded");
            encoded_.report(frame, "encoded");
            refused_.report(frame, "refused");
            deferred_.report(frame, "deferred");
        }
    }
    std::atomic_uint64_t command_{0}, frame_{0}, draws_{0}, presents_{0}, composed_{0};
    std::mutex fragmentChecksLock_;
    std::unordered_map<std::string, uint64_t> fragmentChecks_;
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
            if (obj->methods == self.descriptors_.data() && !obj->data().descriptors.kind) {
                self.pendingViews_.forget(obj->data().address);
                self.drainViews();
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
    void openMetal() {
        if (!metal_) {
            metal_ = MTLCreateSystemDefaultDevice();
            if (metal_ && !backend_.open(metal_)) {
                metal_ = nil;
            }
            if (metal_) {
                shader::setImageAtomics64([metal_ supportsFamily:MTLGPUFamilyApple8]);
                compiler_.open(metal_, events_, host_.diagnostic());
                shaders_.files = compiler_.files();
                precompileGate();
                if (emptyDispatchMode() == "1" || emptyDispatchMode() == "verify") {
                    firstLive_ = MetalBackend::dispatchScanner(metal_);
                }
            }
        }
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
        self.openMetal();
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
        queue->data().queue = self.backend_.makeQueue();
        if (!queue->data().queue) {
            queue->data().unmadeQueue =
                QueueDependencies::retryQueue([&self] { return self.backend_.makeQueue(); });
        }
        auto& methods = self.newer_ ? self.newQueues_ : self.queues_;
        return self.expose(std::move(queue), methods.data(), out);
    }
    id<MTLCommandQueue> ensureQueue(Object* queue) {
        auto& payload = queue->data();
        return payload.queue ?: dependencies_.ensureQueue(payload.unmadeQueue);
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
        fence->data().fenceTimeline = QueueDependencies::fence(self.metal_, value);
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
        if (!obj->data().device->dependencies_.signalCpu(obj->data().fenceTimeline, value)) {
            return fail;
        }
        publish(obj, value);
        return 0;
    }
    static uint32_t arm(Object* obj, uint64_t value, uint64_t handle) {
        auto& self = *obj->data().device;
        std::unique_lock lock(obj->data().lock);
        if (!handle) {
            Interval interval(self.events_.get(), Stage::wait, self.frame_.load());
            DetailSpan fence(self.events_.get(), Activity::fence, self.frame_.load(), 0, value);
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
    uint64_t track(id<MTLCommandBuffer> command, uint64_t frame, Tick sequence = 0,
                   std::shared_ptr<StageSamples> stages = {}) {
        static const bool times = ProbeRound::enabled("MARTINI_SUBMIT_TIMING");
        if ((times || backend_.traceFails(frame, false)) && !command.label) {
            command.label = [NSString stringWithFormat:@"guest frame %llu", frame];
        }
        if (!sequence && (events_ || graph_)) {
            sequence = ++command_;
        }
        if (events_) {
            trackCompletion(events_, command, nil, frame, traceCallbacks_, sequence, false,
                            std::move(stages));
        }
        return sequence;
    }
    // Keep diagnostics independent of the full pipeline trace, which changes
    // parallel render encoding and writes every shader name at submission.
    static bool encoderStatus() {
        static const bool enabled = ProbeRound::enabled("MARTINI_ENCODER_STATUS");
        return enabled;
    }
    id<MTLCommandBuffer> guestCommand(id<MTLCommandQueue> queue) const {
        if (!encoderStatus() && (!inspectWork_ || !host_.diagnostic()) &&
            !backend_.traceFails(frame_.load(), true)) {
            return [queue commandBuffer];
        }
        auto desc = [MTLCommandBufferDescriptor new];
        desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
        return [queue commandBufferWithDescriptor:desc];
    }
    void labelWork(id<MTLCommandEncoder> encoder, const Pipeline& pipeline,
                   std::string& labels) const {
        bool trace = backend_.traceFails(frame_.load(), false);
        bool renderLabel = encoderStatus() && !pipeline.compute;
        if (!renderLabel && !trace && !backend_.tracesFills() &&
            (!inspectWork_ || !host_.diagnostic())) {
            return;
        }
        auto label = [NSMutableString stringWithString:pipeline.compute ? @"compute" : @"render"];
        for (auto& part : pipeline.shaders) {
            if (part) {
                [label appendFormat:@" %s/%zu", part->hash.c_str(), part->size];
            }
        }
        encoder.label = label;
        if (trace) {
            // A firmware lockup may never deliver encoder status. Keep the
            // sequence, including changes within a reused compute encoder.
            if (!labels.empty()) {
                labels += ';';
            }
            labels += label.UTF8String;
        }
        if (backend_.tracesFills()) {
            backend_.namePipeline(uint32_t(uintptr_t(&pipeline)), label.UTF8String);
        }
    }
    void commandFailed(id<MTLCommandBuffer> work) {
        // Even a command discarded during another client's GPU reset has
        // lost its writes. A successful retirement with a failed dependency
        // is handled separately below, as are cancelled, unsubmitted signals.
        bool fatal = !work || work.status == MTLCommandBufferStatusError;
        bool requestExit = fatal && dependencies_.halt();
        bool alreadyRemoved = removed_.exchange(true);
        if (!fatal && alreadyRemoved) {
            return;
        }
        // A discarded command can retire before the command that caused a reset.
        // Keep the encoder evidence for each error, but request exit only once.
        if (fatal || host_.diagnostic() || backend_.traceFails(frame_.load(), false) ||
            backend_.tracesFills()) {
            auto error = work.error;
            auto label = work.label;
            const char* command = label.UTF8String ?: "unlabeled";
            MetalQueue::encoderErrors(error, command);
            std::fprintf(stderr, "Metal guest command failed %s status=%lu error=%ld %.240s\n",
                         command, (unsigned long)work.status, (long)error.code,
                         work ? (error.localizedDescription.UTF8String ?: "queue dependency")
                              : "no GPU completion");
        }
        // An event tied to an unsubmitted GPU fence can never signal. Interrupt
        // guest waits too, without publishing a successful fence or joining here.
        if (fatal) {
            if (requestExit) {
                host_.requestExit(removed);
            }
            return;
        }
        // Blocking CPU fence waits must also wake if a different command
        // buffer fails before the signal can reach the GPU.
        shutdown_.request_stop();
        compiler_.interrupt();
    }
    static uint32_t queueEvent(Object* queue, Object* obj, uint64_t value, bool write) {
        auto& self = *queue->data().device;
        auto fence = self.keep(obj);
        if (!fence || !fence->data().fenceTimeline) {
            return invalid;
        }
        auto held = self.keep(queue);
        if (!held) {
            return invalid;
        }
        auto queued =
            self.jobs_.send(SubmitJobs::Kind::work,
                            [owner = std::move(held), fence = std::move(fence), value, write] {
                                if (encodeQueueEvent(owner.get(), fence, value, write) != 0) {
                                    owner->data().device->removed_ = true;
                                }
                            });
        return queued ? 0 : removed;
    }
    // A held signal may outlive both title handles. Keep the fence and the
    // backend queue, and create its command only when it reaches the FIFO head.
    id<MTLCommandBuffer> fenceCommand(id<MTLCommandQueue> queue, std::shared_ptr<Object> fence) {
        auto command = [queue commandBuffer];
        if (!command) {
            return nil;
        }
        track(command, frame_.load());
        auto callbacks = callbacks_;
        dispatch_group_enter(callbacks);
        MetalQueue::onRetire(command, ^(id<MTLCommandBuffer> work) {
            if (work && work.status == MTLCommandBufferStatusNotEnqueued) {
                // This signal was cancelled behind an unresolved wait.
                dispatch_group_leave(callbacks);
                return;
            }
            if (!work || work.status != MTLCommandBufferStatusCompleted) {
                fence->data().device->commandFailed(work);
                fence->data().reached.notify_all();
            } else {
                publish(fence.get(), QueueDependencies::completed(fence->data().fenceTimeline));
            }
            dispatch_group_leave(callbacks);
        });
        return command;
    }
    static uint32_t encodeQueueEvent(Object* queue, std::shared_ptr<Object> fence, uint64_t value,
                                     bool write) {
        auto& self = *queue->data().device;
        @autoreleasepool {
            std::scoped_lock lock(queue->data().lock);
            auto metal = queue->data().queue;
            QueueDependencies::Command make;
            if (write) {
                make = [&self, fence](id<MTLCommandQueue> q) {
                    return self.fenceCommand(q, fence);
                };
            }
            self.dependencies_.queueEvent(metal, fence->data().fenceTimeline, value,
                                          std::move(make), queue->data().unmadeQueue);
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
    // Each list owns its recording, including target records. The slow path serializes
    // recording across lists when requested without holding the registry through a lookup.
    std::mutex recordingOrder_;
    enum class RecordPath {
        plain,
        binding,
        draw,
        mesh,
        dispatch,
        threads,
        indirectDraw,
        indirectDispatch
    };
    std::atomic_bool capturingPasses_ = false, capturingFlow_ = false;
    static bool sharedRecording() {
        constexpr const char* all[] = {"MARTINI_TRACE_TARGETS",    "MARTINI_TRACE_ROOT_MEMORY",
                                       "MARTINI_SKIP_PIPELINES",   "MARTINI_SKIP_DRAWS",
                                       "MARTINI_TRACE_RECORDS",    "MARTINI_TRACE_IC",
                                       "MARTINI_TRACE_BVH_COPIES", "MARTINI_DEBUG_FILL_INPUT"};
        return std::ranges::any_of(all,
                                   [](const char* key) { return std::getenv(key) != nullptr; }) ||
               (ProbeRound::enabled("MARTINI_AMBIENT") &&
                !ProbeRound::enabled("MARTINI_AMBIENT_FAST"));
    }
    bool serialized(RecordPath path) const {
        static const bool plain = !ProbeRound::enabled("MARTINI_LIST_LOCAL", true);
        static const bool bindings = !ProbeRound::enabled("MARTINI_LIST_BINDS_LOCAL", true);
        static const bool all = sharedRecording();
        if (plain || path == RecordPath::plain) {
            return plain;
        }
        if (bindings || path == RecordPath::binding) {
            return bindings;
        }
        return all || capturingPasses_.load(std::memory_order_relaxed) ||
               capturingFlow_.load(std::memory_order_relaxed) || traceRecording(path);
    }
    static bool traceRecording(RecordPath path) {
        static const bool draws = std::getenv("MARTINI_TRACE_RECTS") != nullptr;
        static const bool flags = std::getenv("MARTINI_TRACE_DISPATCH_FLAGS") != nullptr;
        static const bool writers = std::getenv("MARTINI_TRACE_RECORD_WRITERS") != nullptr;
        static const bool present = std::getenv("MARTINI_TRACE_PRESENT") != nullptr;
        switch (path) {
        case RecordPath::dispatch:
            return writers;
        case RecordPath::indirectDispatch:
            return writers || flags;
        case RecordPath::draw:
            return draws || present;
        case RecordPath::indirectDraw:
            return draws;
        case RecordPath::mesh:
            return present;
        default:
            return false;
        }
    }
    static std::unique_lock<std::mutex> orderedList(Payload& data, RecordPath path) {
        std::unique_lock guard(data.device->recordingOrder_, std::defer_lock);
        if (data.device->serialized(path)) {
            guard.lock();
        }
        return guard;
    }
    static RecordPath recordPath(ShaderWork::Kind kind, bool indirectCall) {
        if (kind == ShaderWork::dispatch) {
            return indirectCall ? RecordPath::indirectDispatch : RecordPath::dispatch;
        }
        if (kind == ShaderWork::mesh) {
            return RecordPath::mesh;
        }
        return indirectCall ? RecordPath::indirectDraw : RecordPath::draw;
    }
    static void sync(Object* list, uint32_t flags, uint32_t control, uint64_t address,
                     uint64_t size) {
        auto& p = list->data();
        auto order = orderedList(p, RecordPath::plain);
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
        if (state && state->data().program) {
            self.compiler_.bound(*state->data().program, state.get(), self.frame_.load());
        }
        p.pipeline = std::move(state);
        recording(list).submitted.reset();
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
        auto order = orderedList(payload, RecordPath::binding);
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
        auto order = orderedList(p, RecordPath::binding);
        std::scoped_lock lock(p.lock);
        auto& stage = static_cast<ListRecord*>(list)->bindings.stage(Compute);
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
        auto order = orderedList(p, RecordPath::binding);
        std::scoped_lock lock(p.lock);
        auto& args = static_cast<ListRecord*>(list)->bindings.stage(Compute).args;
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
        auto order = orderedList(p, RecordPath::binding);
        std::scoped_lock lock(p.lock);
        auto& args = static_cast<ListRecord*>(list)->bindings.stage(Compute).args;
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
    static void tracePoint(Object* list, const MemoryPoint& point) {
        if (point.op == MemoryPoint::write) {
            auto owner = list->data().device->host_.gpuBacking(point.address, point.bytes);
            std::fprintf(stderr, "list write %#llx (%u bytes) at %#llx pool=%d list=%p\n",
                         point.value, point.bytes, point.address, bool(owner), (void*)list);
        } else if (point.op == MemoryPoint::compare) {
            std::fprintf(stderr, "list wait at %#llx cmp=%u ref=%#llx list=%p\n", point.address,
                         point.comparison, point.value, (void*)list);
        }
    }
    static void append(Object* list, Operation op) {
        static const bool trace = std::getenv("MARTINI_TRACE_WRITES") != nullptr;
        if (trace && std::holds_alternative<MemoryPoint>(op)) {
            tracePoint(list, std::get<MemoryPoint>(op));
        }
        auto& p = recording(list);
        auto order = orderedList(p, RecordPath::plain);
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
        if (!d || !s) {
            return;
        }
        if (!validRange(d->data(), to, length) || !validRange(s->data(), from, length)) {
            // native/glue.rs::copy_buffer drops just this transfer. Later work on
            // the same list (including its completion writes) must still execute.
            if (self.host_.diagnostic()) {
                std::fprintf(stderr, "copy outside its buffer: %llu bytes\n", length);
            }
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
    // CopyTextureRegion and ResolveSubresource refuse only the current operation.
    // The guest must still be able to close and submit subsequent commands.
    static void droppedCopy(const char* operation) {
        static const bool trace = std::getenv("MARTINI_TRACE_TARGETS") != nullptr;
        static std::atomic_uint64_t rejected = 0;
        auto n = ++rejected;
        if (trace && (n <= 16 || std::has_single_bit(n))) {
            std::fprintf(stderr, "native texture copy dropped: %s total=%llu\n", operation, n);
        }
    }
    static void copyTexture(Object* list, const CopyLocation* d, uint32_t x, uint32_t y, uint32_t z,
                            const CopyLocation* s, const uint32_t* box) {
        auto& self = *list->data().device;
        TextureCopy copy;
        copy.dest.origin = {x, y, z};
        if (box && (box[0] == box[3] || box[1] == box[4] || box[2] == box[5])) {
            return;
        }
        if (!endpoint(copy.source, self, s) || !endpoint(copy.dest, self, d) || !copy.region(box)) {
            return droppedCopy("CopyTextureRegion");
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
            return droppedCopy("ResolveSubresource");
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
            return droppedCopy("ResolveSubresource");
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
            return droppedCopy("CopyResource");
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
        p.bindings.raster().colors = std::move(colors);
        static const bool noDepth = std::getenv("MARTINI_DEBUG_NO_DEPTH_ATTACH") != nullptr;
        p.bindings.raster().depth = noDepth ? decltype(dsv){} : std::move(dsv);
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
            auto setting = std::getenv("MARTINI_DEPTH_TWINS");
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
        p.bindings.raster().topology = kind;
    }
    static void stencil(Object* list, uint32_t ref) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        p.bindings.raster().stencil = ref;
    }
    static void blend(Object* list, const float* factor) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (factor) {
            std::copy_n(factor, 4, p.bindings.raster().factor.begin());
        } else {
            p.bindings.raster().factor.fill(1);
        }
    }
    static void indexBuffer(Object* list, const BufferView* buffer) {
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        p.bindings.raster().index = buffer ? *buffer : BufferView{};
    }
    static void vertexBuffers(Object* list, uint32_t start, uint32_t count,
                              const BufferView* buffers) {
        if (start >= 32 || count > 32 - start || (count && !buffers)) {
            return invalidate(list);
        }
        auto& p = recording(list);
        std::scoped_lock lock(p.lock);
        if (count) {
            std::copy_n(buffers, count, p.bindings.raster().vertex.begin() + start);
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
            p.bindings.raster().viewports = std::move(range);
        } else {
            p.bindings.raster().scissors = std::move(range);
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
    bool skippedDraw(const Pipeline& pipeline, ShaderWork::Kind kind) const {
        static const bool indexed = std::getenv("MARTINI_DEBUG_ONLY_INDEXED") != nullptr;
        static const bool alternate = std::getenv("MARTINI_SKIP_DRAWS_ALTERNATE") != nullptr;
        static const auto hashes = [] {
            auto input = std::getenv("MARTINI_SKIP_DRAWS");
            return parseSkipHashes(input ? input : "");
        }();
        if (kind == ShaderWork::draw && indexed) {
            return true;
        }
        if (hashes.empty() || (alternate && presents_.load(std::memory_order_relaxed) % 2)) {
            return false;
        }
        return pipeline.hasShader(hashes);
    }
    struct MeshCounts {
        std::atomic_uint64_t recorded{}, empty{}, past{}, unread{}, total{};
        void count(std::array<uint32_t, 3> groups, uint64_t address, unsigned index,
                   std::optional<unsigned> limit) {
            auto n = ++recorded;
            bool readable = !address || readGuest(address, groups);
            if (!readable) {
                ++unread;
            } else if (std::ranges::contains(groups, 0u)) {
                ++empty;
            } else {
                total += uint64_t(groups[0]) * groups[1] * groups[2];
            }
            if (limit && index >= *limit) {
                ++past;
            }
            if (n <= 24) {
                std::fprintf(stderr,
                             "mesh dispatch %llu groups=%ux%ux%u readable=%d record=%#llx "
                             "index=%u count=%lld\n",
                             n, groups[0], groups[1], groups[2], readable, address, index,
                             limit ? int64_t(*limit) : -1ll);
            }
            if (n % 20000 == 0) {
                std::fprintf(stderr,
                             "mesh dispatches=%llu no_groups=%llu past_count=%llu "
                             "unread=%llu groups=%llu\n",
                             n, empty.load(), past.load(), unread.load(), total.load());
            }
        }
        void trace(const ShaderWork& work) {
            auto& args = work.args;
            auto& r = work.records;
            if (!r.args) {
                return count({args[0], args[1], args[2]}, 0, 0, std::nullopt);
            }
            std::optional<unsigned> limit;
            uint32_t value = 0;
            if (r.counter && readGuest(r.counter->data().address + r.countOffset, value)) {
                limit = value;
            }
            auto at = r.args->data().address + r.offset;
            for (unsigned i = 0; i < r.limit; ++i, at += r.stride) {
                count({}, at, i, limit);
            }
        }
    };
    static void traceDispatchFlags(const ShaderWork& work) {
        static const bool trace = std::getenv("MARTINI_TRACE_DISPATCH_FLAGS") != nullptr;
        auto& records = work.records;
        if (!trace || !records.args || work.kind != ShaderWork::dispatch) {
            return;
        }
        static std::mutex guard;
        static std::map<std::pair<uintptr_t, bool>, unsigned> seen;
        std::scoped_lock lock(guard);
        auto counted = bool(records.counter);
        auto& logged = seen[{reinterpret_cast<uintptr_t>(work.pipeline.get()), counted}];
        auto address = records.args->data().address + records.offset;
        for (unsigned i = 0; i < records.limit && logged < 3; ++i, ++logged) {
            std::array<uint32_t, 3> dims{};
            auto at = address + uint64_t(i) * records.stride;
            bool ok = TextureProbe::tryRead(at, {reinterpret_cast<uint8_t*>(dims.data()), 12});
            auto& stage = work.pipeline->data().program->shaders;
            std::fprintf(stderr,
                         "indirect dispatch: shader=%s counted=%d stride=%u record=%#llx "
                         "read=%d groups=%u,%u,%u\n",
                         stage.empty() ? "?" : stage.front()->hash.c_str(), counted, records.stride,
                         at, ok, dims[0], dims[1], dims[2]);
        }
    }
    static void issue(Object* list, ShaderWork::Kind kind, std::array<uint32_t, 5> args,
                      IndirectRecords records = {}) {
        auto& p = recording(list);
        auto order = orderedList(p, recordPath(kind, bool(records.args)));
        std::scoped_lock lock(p.lock);
        if (!p.pipeline || !p.pipeline->data().program || p.closed) {
            p.invalidCommands = true;
            return;
        }
        auto& program = *p.pipeline->data().program;
        if (program.isBuilder() && (!shader::builderRuns() || p.device->builderHeld_)) {
            return;
        }
        if (program.skipped() || (!program.compute && p.device->skippedDraw(program, kind))) {
            return;
        }
        if (program.compute != (kind == ShaderWork::dispatch)) {
            p.invalidCommands = true;
            return;
        }
        ShaderWork work{kind, args, p.pipeline, p.bindings.capture(program.compute, p.commands),
                        std::move(records)};
        static const bool counts = std::getenv("MARTINI_TRACE_MESH_COUNTS") != nullptr;
        if (counts && kind == ShaderWork::mesh) {
            static MeshCounts tally;
            tally.trace(work);
        }
        traceDispatchFlags(work);
        p.device->traceRootMemory(work);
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
        static const bool trace = std::getenv("MARTINI_TRACE_DISPATCH_FLAGS") != nullptr;
        if (trace) {
            static std::mutex guard;
            static std::set<uint32_t> seen;
            std::scoped_lock lock(guard);
            if (seen.insert(flags).second) {
                std::fprintf(stderr, "DispatchX: flags=%#x unknown=%#x groups=%u,%u,%u\n", flags,
                             flags & ~0x8020u, x, y, z);
            }
        }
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
                p.bindings.raster().rate = rate;
                if (combiners && !readGuest(combiners, p.bindings.raster().combiners)) {
                    p.invalidCommands = true;
                }
            });
        slots[68 + offset] = host_.method(
            "iff>v", +[](Object* l, float low, float high) {
                auto& p = recording(l);
                std::scoped_lock lock(p.lock);
                p.bindings.raster().bounds = {low, high};
            });
        slots[73 + offset] = host_.method(
            "iw>v", +[](Object* l, uint32_t order) {
                auto& p = recording(l);
                std::scoped_lock lock(p.lock);
                p.bindings.raster().depthOrder = order;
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
                    p.bindings.raster().sampleMask = mask;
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
        std::mutex auditLock;
        DescriptorViews::Mirror audited;
        explicit DescriptorMarks(Object* object)
            : heap(object), slots(object->data().descriptors.count),
              chunks((slots.size() + 127) / 128),
              marks{object->data().address, slots.size() * 32, slots.data(), chunks.data()} {}
    };
    std::vector<std::unique_ptr<DescriptorMarks>> descriptorOwners_;
    std::atomic<DescriptorMarks*> activeWatch_{};
    void publishMarks() {
        const GuestDescriptorMarks* active = nullptr;
        DescriptorMarks* watch = nullptr;
        for (auto& owner : descriptorOwners_) {
            if (owner->heap && (!active || active->length <= owner->marks.length)) {
                active = &owner->marks;
                watch = owner.get();
            }
        }
        activeWatch_.store(watch, std::memory_order_release);
        host_.setDescriptorMarks(active);
    }
    void watchDescriptors(Object* heap) {
        auto& desc = heap->data().descriptors;
        if (!desc.kind && desc.count) {
            pendingViews_.watch(heap->data().address, desc.count);
        }
        static const bool audit = std::getenv("MARTINI_CHECK_DIRTY");
        if (!audit || desc.kind || !(desc.flags & 1) || !desc.count) {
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
        auto& data = heap->data();
        if (!data.descriptors.kind && !shownSlots_.empty()) {
            auto end = data.address + uint64_t(data.descriptors.count) * 32;
            shownSlots_.erase(shownSlots_.lower_bound(data.address), shownSlots_.lower_bound(end));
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
        auto* watch = activeWatch_.load(std::memory_order_acquire);
        const auto* m = watch ? &watch->marks : nullptr;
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
    static bool barrierOwnership() {
        static const bool on = [] {
            auto* raw = std::getenv("MARTINI_BARRIER_OWNERSHIP");
            return raw && std::string_view(raw) == "1";
        }();
        return on;
    }
    static bool writtenBeforeSync() {
        static const bool early =
            barrierOwnership() || ProbeRound::enabled("MARTINI_WRITTEN_BEFORE_SYNC");
        return early;
    }
    // Floating point controls often carry state across two or more frames.
    // Trace ownership as well as IDs: the same texture may be rebound through a view.
    static void controlEvent(const Payload& data, const char* action, unsigned line = 0) {
        static const bool watch = std::getenv("MARTINI_TRACE_CONTROLS");
        if (!watch || data.resource.width != 1 || data.resource.height != 1 ||
            data.resource.format != 2) {
            return;
        }
        auto tex = data.texture;
        std::fprintf(stderr,
                     "CONTROL present=%llu action=%s line=%u key=%p va=%#llx "
                     "id=%#llx parent=%#llx writes=%llu gpu=%u flags=%#x\n",
                     data.device->presents_.load() + 1, action, line, &data, data.address,
                     std::bit_cast<uint64_t>(tex.gpuResourceID),
                     std::bit_cast<uint64_t>(tex.parentTexture.gpuResourceID), data.writeSerial,
                     unsigned(data.gpuOwned), data.resource.flags);
    }
    static void gpuWritten(Payload& data, bool barrier = false, unsigned line = __builtin_LINE()) {
        std::scoped_lock lock(data.lock);
        gpuWrittenLocked(data, barrier, line);
    }
    static void gpuWrittenLocked(Payload& data, bool barrier, unsigned line = __builtin_LINE()) {
        controlEvent(data, barrier ? "discard" : "write", line);
        data.gpuOwned = true;
        data.barrierOwned |= barrier;
        data.barrierMapped = false;
        data.probe.hotUntil = 0;
        data.probe.blank = false;
        data.probe.watch.reset();
        ++data.writeSerial;
    }
    // A mapped one-texel control surface must expose the pixel last written by
    // Metal. The guest layout may include a large tiled allocation; only the
    // texel itself belongs to the caller, not the surrounding page padding.
    static void readMappedPixel(Payload& data) {
        auto tex = data.texture;
        if (!data.gpuOwned || !tex || tex.storageMode != MTLStorageModeShared ||
            tex.textureType != MTLTextureType2D || tex.mipmapLevelCount != 1 || tex.width != 1 ||
            tex.height != 1 || depthFormat(tex.pixelFormat)) {
            return;
        }
        TextureLayout layout{};
        if (!textureLayout(data.resource, layout) || layout.count != 1) {
            return;
        }
        bool seriesX = data.device->host_.runtime().console() == GameRuntime::Console::seriesX;
        auto level = textureAddressForConsole(data.resource, layout, 0, 0, seriesX);
        auto offset = level.offset(0, 0, 0);
        std::array<uint8_t, 16> pixel{};
        if (!level.bytes || level.bytes > pixel.size() || offset > layout.size ||
            level.bytes > layout.size - offset ||
            level.bytes != textureBlock(tex.pixelFormat).bytes) {
            return;
        }
        [tex getBytes:pixel.data()
            bytesPerRow:level.bytes
             fromRegion:MTLRegionMake2D(0, 0, 1, 1)
            mipmapLevel:0];
        auto address = data.address + offset;
        if (mach_vm_write(mach_task_self(), address, reinterpret_cast<vm_offset_t>(pixel.data()),
                          level.bytes) == KERN_SUCCESS) {
            noteTextureWrite(address, level.bytes);
            controlEvent(data, "read-map");
        }
    }
    static void mappedTexture(Payload& data, bool reads) {
        std::scoped_lock lock(data.lock);
        controlEvent(data, reads ? "map-read" : "map-write");
        if (reads) {
            readMappedPixel(data);
        }
        if (!data.barrierOwned) {
            return;
        }
        data.barrierOwned = false;
        data.barrierMapped = true;
        controlEvent(data, "map");
        data.gpuOwned = false;
        TextureLayout layout{};
        if (!textureLayout(data.resource, layout) || (data.resource.flags & 2) ||
            layout.size > data.device->metal_.maxBufferLength) {
            return;
        }
        std::vector<uint8_t> tiled(layout.size);
        auto& probe = data.probe;
        probe.sparse = !TextureProbe::read(data.address, tiled, probe.sparse);
        probe.full = textureHash(tiled);
        probe.loaded = true;
        probe.first = 0;
        probe.uploaded = UINT32_MAX;
        probe.residentBytes = layout.size;
        data.device->textureScanner_.follow(probe, data.address, layout.size,
                                            data.resource.flags & 1);
        if (probe.watch) {
            probe.watch->saw(probe.full, probe.sparse);
        }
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
        if (desc->dimension != 1 && layout == UINT32_MAX && barrierOwnership()) {
            gpuWritten(*obj, true);
        }
        return self.expose(std::move(obj), self.resources_.data(), out);
    }
    static uint32_t mapResource(Object* obj, uint32_t, const uint64_t* read, uint64_t* out) {
        if (obj->data().resource.dimension != 1) {
            mappedTexture(obj->data(), !read || read[0] < read[1]);
        }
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
            p.barrierOwned = p.barrierMapped = false;
            p.probe.loaded = false;
            p.probe.forceWhole = true;
            p.probe.uploaded = UINT32_MAX;
            p.probe.watch.reset();
            controlEvent(p, written ? "unmap-range" : "unmap-all");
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
    // gfx.rs::encode_color_clear_rects. Queues execute independently; share
    // scratch across ordered commands only, retaining it through completion.
    struct ClearScratch {
        id<MTLTexture> tex = nil;
        std::unique_ptr<Allocation> charge;
    };
    std::mutex clearCacheLock_;
    using ClearKey = std::array<NSUInteger, 4>;
    std::map<ClearKey, std::shared_ptr<ClearScratch>> clearCache_;
    void trimClearCache() {
        if (clearCache_.size() < 64) {
            return;
        }
        for (auto& [_, old] : clearCache_) {
            if (old->charge) {
                old->charge->defer();
            }
        }
        clearCache_.clear();
    }
    id<MTLTexture> clearScratch(id<MTLCommandBuffer> command, MTLPixelFormat format, size_t w,
                                size_t h) {
        auto width = std::bit_ceil(w), height = std::bit_ceil(h);
        ClearKey key{reinterpret_cast<NSUInteger>((__bridge void*)command.commandQueue), format,
                     width, height};
        std::scoped_lock lock(clearCacheLock_);
        auto it = clearCache_.find(key);
        if (it == clearCache_.end()) {
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                        width:width
                                                                       height:height
                                                                    mipmapped:NO];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageRenderTarget;
            auto entry = std::make_shared<ClearScratch>();
            entry->tex = [metal_ newTextureWithDescriptor:d];
            if (!entry->tex) {
                return nil;
            }
            if (events_ && events_->enabled()) {
                entry->charge =
                    std::make_unique<Allocation>(*events_, Owner::target, entry->tex.allocatedSize);
            }
            trimClearCache();
            it = clearCache_.emplace(key, entry).first;
        }
        auto held = it->second;
        auto events = events_;
        [command addCompletedHandler:^(id<MTLCommandBuffer>) {
            (void)events;
            (void)held;
        }];
        return held->tex;
    }
    // gfx.rs::detile_from_pool / detile_batch. Each grid point is one
    // format element (a 4x4 block for BC). The same XG bit equations drive
    // DetilePlan::offset and this kernel, including the packed tail.
    std::once_flag detileOnce_;
    id<MTLComputePipelineState> detileState_ = nil;
    id<MTLComputePipelineState> detileState() {
        std::call_once(detileOnce_, [this] {
            static constexpr auto source = R"msl(
#include <metal_stdlib>
using namespace metal;
struct Mip {
    ulong start, limit, destination;
    uint row, bytes, blockW, blockH, shift, blocks, tailX, tailY, baseXor, rotateNibbles;
    uint xBits[12], yBits[12];
};
kernel void untile(device const uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                   constant Mip& m [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    uint x = id.x + m.tailX, y = id.y + m.tailY, bits = m.baseXor;
    for (uint i = 0; i < 12; ++i) {
        if ((x >> i) & 1u) bits ^= m.xBits[i];
        if ((y >> i) & 1u) bits ^= m.yBits[i];
    }
    ulong tile = ulong(y / m.blockH) * m.blocks + x / m.blockW;
    ulong offset = m.start + (tile << m.shift) + bits;
    ulong outAt = m.destination + ulong(id.y) * m.row + ulong(id.x) * m.bytes;
    if (offset > m.limit || m.limit - offset < m.bytes) return;
    if (m.rotateNibbles) {
        uint v = src[offset] | (uint(src[offset + 1]) << 8);
        dst[outAt] = uchar((v << 4) | (v >> 12));
        dst[outAt + 1] = uchar(v >> 4);
        return;
    }
    for (uint i = 0; i < m.bytes; ++i) dst[outAt + i] = src[offset + i];
}
)msl";
            NSError* failure = nil;
            auto library = [metal_ newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                options:nil
                                                  error:&failure];
            auto fn = [library newFunctionWithName:@"untile"];
            if (fn) {
                detileState_ = [metal_ newComputePipelineStateWithFunction:fn error:&failure];
            }
            if (!detileState_) {
                std::fprintf(stderr, "Metal texture detile unavailable: %s\n",
                             failure.localizedDescription.UTF8String ?: "missing kernel");
            }
        });
        return detileState_;
    }
    // Metal texture atomics require a UINT32 parent. For a byte-wise OR without
    // a returned value, only the low eight bits can affect the guest texture.
    std::once_flag byteTransferOnce_;
    id<MTLComputePipelineState> byteTransfer_ = nil;
    id<MTLComputePipelineState> byteTransferState() {
        std::call_once(byteTransferOnce_, [this] {
            static constexpr auto source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void copy_low_byte(texture2d<uint, access::read> src [[texture(0)]],
                          texture2d<uint, access::write> dst [[texture(1)]],
                          uint2 xy [[thread_position_in_grid]]) {
    dst.write(uint4(src.read(xy).x & 255u, 0u, 0u, 0u), xy);
}
)msl";
            NSError* failure = nil;
            auto library = [metal_ newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                options:nil
                                                  error:&failure];
            auto fn = [library newFunctionWithName:@"copy_low_byte"];
            if (fn) {
                byteTransfer_ = [metal_ newComputePipelineStateWithFunction:fn error:&failure];
            }
            if (!byteTransfer_) {
                std::fprintf(stderr, "Metal byte transfer unavailable: %s\n",
                             failure.localizedDescription.UTF8String ?: "missing shader");
            }
        });
        return byteTransfer_;
    }
    // A comparison sampler needs a Metal depth texture. A raw copy of
    // RGBA8 bits would treat the packed color as an unrelated floating value.
    std::once_flag comparisonOnce_;
    id<MTLRenderPipelineState> comparisonState_ = nil;
    id<MTLDepthStencilState> comparisonWrite_ = nil;
    id<MTLRenderPipelineState> comparisonState() {
        std::call_once(comparisonOnce_, [this] {
            static constexpr auto source = R"msl(
#include <metal_stdlib>
using namespace metal;
vertex float4 cover(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3.0f : -1.0f, i == 2 ? 3.0f : -1.0f, 0, 1);
}
struct Result { float value [[depth(any)]]; };
fragment Result copy_red(float4 position [[position]],
                         texture2d<float, access::read> color [[texture(0)]],
                         constant uint& mip [[buffer(0)]]) {
    return Result{color.read(uint2(position.xy), mip).r};
}
)msl";
            NSError* failure = nil;
            auto library = [metal_ newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                options:nil
                                                  error:&failure];
            auto depth = [MTLDepthStencilDescriptor new];
            depth.depthCompareFunction = MTLCompareFunctionAlways;
            depth.depthWriteEnabled = YES;
            comparisonWrite_ = [metal_ newDepthStencilStateWithDescriptor:depth];
            auto desc = [MTLRenderPipelineDescriptor new];
            desc.vertexFunction = [library newFunctionWithName:@"cover"];
            desc.fragmentFunction = [library newFunctionWithName:@"copy_red"];
            desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (comparisonWrite_ && desc.vertexFunction && desc.fragmentFunction) {
                comparisonState_ = [metal_ newRenderPipelineStateWithDescriptor:desc
                                                                          error:&failure];
            }
            if (!comparisonState_) {
                std::fprintf(stderr, "Metal comparison view unavailable: %s\n",
                             failure.localizedDescription.UTF8String ?: "missing shader");
            }
        });
        return comparisonState_;
    }
    struct TexturePlacement {
        uint64_t address;
        std::array<uint32_t, 14> desc;
        auto operator<=>(const TexturePlacement&) const = default;
    };
    // native/textures.rs::CoveredHistory. A -> B -> A and a copy that
    // names a covered placement are evidence both pictures are still live.
    struct CoveredHistory {
        using Pair = std::pair<uint64_t, uint64_t>;
        using Order = std::list<Pair>;
        // Both directions name the same overlap. Exemptions are symmetric;
        // a release and its position in the eviction queue are directional.
        struct Edge {
            bool allowed = false;
            std::optional<Order::iterator> release;
        };
        std::map<Pair, Edge> edges;
        Order order;
        void remove(Edge& edge) {
            if (edge.release) {
                order.erase(*edge.release);
                edge.release.reset();
            }
        }
        void exempt(uint64_t by, uint64_t old) {
            auto& edge = edges[{by, old}];
            remove(edge);
            edge.allowed = true;
            edges[{old, by}].allowed = true;
        }
        bool placedOver(uint64_t by, uint64_t old) {
            auto it = edges.find({old, by});
            if (it == edges.end()) {
                return true;
            }
            if (it->second.release) {
                exempt(old, by);
            }
            return !it->second.allowed;
        }
        void record(uint64_t by, uint64_t old) {
            auto& edge = edges[{by, old}];
            if (edge.release) {
                return;
            }
            edges.try_emplace({old, by});
            edge.release = order.emplace(order.end(), by, old);
            if (order.size() > 16384) {
                auto [a, b] = order.front();
                auto& first = edges.at({a, b});
                remove(first);
                if (!first.allowed && !edges.at({b, a}).release) {
                    edges.erase({a, b});
                    edges.erase({b, a});
                }
            }
        }
        void revived(uint64_t previous) {
            for (auto it = edges.lower_bound({previous, 0});
                 it != edges.end() && it->first.first == previous; ++it) {
                auto by = it->first.second;
                if (edges.at({by, previous}).release) {
                    exempt(by, previous);
                }
            }
        }
        void forget(uint64_t start, uint64_t bytes) {
            auto it = edges.lower_bound({start, 0});
            while (it != edges.end() && it->first.first - start < bytes) {
                auto [by, old] = it->first;
                auto other = edges.find({old, by});
                if (other != it) {
                    remove(other->second);
                    edges.erase(other);
                }
                remove(it->second);
                it = edges.erase(it);
            }
        }
    } history_;
    struct PlacementExtent {
        TexturePlacement key;
        uint64_t bytes;
        unsigned last;
    };
    std::map<uint64_t, PlacementExtent> extents_;
    std::map<uint64_t, uint64_t> covered_;
    std::set<uint64_t> givenUp_;
    uint64_t largestExtent_ = 0, coveredCursor_ = 0;
    static bool clearCovered() {
        static const bool on = ProbeRound::enabled("MARTINI_COVERED_CLEAR", true);
        return on;
    }
    void copiedWhileCovered(uint64_t address) {
        if (!clearCovered()) {
            return;
        }
        auto it = covered_.find(address);
        if (it != covered_.end()) {
            history_.exempt(it->second, address);
            covered_.erase(it);
        }
        if (givenUp_.erase(address)) {
            history_.revived(address);
        }
    }
    void coverOverlaps(uint64_t address, uint64_t size) {
        auto first = address - std::min(address, largestExtent_);
        auto end = address + std::min(size, UINT64_MAX - address);
        for (auto it = extents_.lower_bound(first); it != extents_.end() && it->first < end; ++it) {
            auto old = it->first;
            if (old == address || (old < address && address - old >= it->second.bytes)) {
                continue;
            }
            if (!clearCovered() || history_.placedOver(address, old)) {
                covered_[old] = address;
            } else {
                covered_.erase(old);
            }
        }
    }
    uint64_t viewCoverage(const TextureLayout& layout, unsigned last, unsigned before) const {
        static const bool levels = ProbeRound::enabled("MARTINI_COVERED_LEVELS");
        auto sure = liveTextures_->load(std::memory_order_relaxed) < (9ull << 30)
                        ? std::max(last, before)
                        : last;
        if (!levels || !sure) {
            return layout.size;
        }
        auto size = layout.bytesFrom(sure);
        return size == layout.size ? std::min(size, layout.alignment) : size;
    }
    void notePlacement(const DescriptorViews::View& view) {
        auto key = placementKey(view);
        if (!key.address || key.desc[0] < 2 || key.desc[0] > 4) {
            return;
        }
        TextureLayout layout{};
        if (!textureLayout(std::bit_cast<ResourceDesc>(key.desc), layout) || !layout.levels) {
            return;
        }
        auto last = std::min(view.imageRange().value_or(DescriptorViews::View::ImageRange{}).first,
                             layout.levels - 1);
        std::scoped_lock guard(lock_);
        auto it = extents_.find(key.address);
        unsigned before = layout.levels - 1;
        if (it != extents_.end()) {
            if (it->second.key == key) {
                before = it->second.last;
            } else {
                noteReplaced(it->second.key);
                placed_.erase(it->second.key);
                history_.forget(key.address, 1);
            }
        }
        auto size = viewCoverage(layout, last, before);
        copiedWhileCovered(key.address);
        covered_.erase(key.address);
        if (clearCovered() || it == extents_.end() || it->second.key != key) {
            coverOverlaps(key.address, size);
        }
        extents_.insert_or_assign(key.address, PlacementExtent{key, size, last});
        largestExtent_ = std::max(largestExtent_, size);
    }
    void forgetPlacements(uint64_t address, uint64_t bytes) {
        auto it = extents_.lower_bound(address);
        while (it != extents_.end() && it->first - address < bytes) {
            it = extents_.erase(it);
        }
        std::erase_if(covered_, [&](const auto& entry) {
            return entry.first - address < bytes || entry.second - address < bytes;
        });
        std::erase_if(givenUp_, [&](auto key) { return key - address < bytes; });
        history_.forget(address, bytes);
    }
    static uint64_t suggestedTextureBudget(uint64_t workingSet, uint64_t titleBytes) {
        return std::max<uint64_t>(1536ull << 20, workingSet - std::min(workingSet, titleBytes));
    }
    using TitleRanges = std::vector<std::pair<uint64_t, uint64_t>>;
    static uint64_t distinctBytes(TitleRanges ranges) {
        std::ranges::sort(ranges);
        uint64_t total = 0, end = 0;
        for (auto [start, length] : ranges) {
            auto stop = start + std::min(length, UINT64_MAX - start);
            if (stop > end) {
                total += stop - std::max(end, start);
                end = stop;
            }
        }
        return total;
    }
    static uint64_t memoryPeriod() {
        static const auto period = tracePeriod("MARTINI_TRACE_MEMORY", 10);
        return period;
    }
    static uint64_t tracePeriod(const char* key, uint64_t fallback) {
        auto value = std::getenv(key);
        if (!value) {
            return 0;
        }
        char* end = nullptr;
        auto seconds = std::strtoull(value, &end, 10);
        while (*end && std::isspace(static_cast<unsigned char>(*end))) {
            ++end;
        }
        if (*end || !seconds || seconds > UINT64_MAX / 1000000000) {
            seconds = fallback;
        }
        return seconds * 1000000000;
    }
    static uint64_t textureLimit() {
        auto value = std::getenv("MARTINI_METAL_TEXTURE_BUDGET_MB");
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
    // Only the submitter transfers these between successive encoders. Keep the
    // write identity, not a raw address which could name a recycled texture.
    struct DispatchWrite {
        std::weak_ptr<Object> owner;
        uint64_t revision, resourceID;
        bool matches(const Payload& data) const {
            return data.texture && data.writeSerial == revision &&
                   std::bit_cast<uint64_t>(data.texture.gpuResourceID) == resourceID;
        }
    };
    std::unordered_map<Object*, DispatchWrite> dispatchWrites_;
    uint64_t lastBudgetFrame_ = 0, nextBudgetCheck_ = 0, memoryLogged_ = 0;
    TextureScanner textureScanner_;
    ProbeRound::Time probeTimes_;
    // native/glue.rs::ProbeWorker. Only already loaded, clean candidates are sampled
    // off-thread. The submitter never waits for the previous round or sends a second.
    struct ProbeRead {
        std::weak_ptr<Object> owner;
        ResourceDesc desc;
        uint64_t address, writeSerial;
        TextureProbe next;
        bool changed = false;
        void read(ProbeRound& round) {
            TextureLayout layout{};
            if (!textureLayout(desc, layout) || layout.size < next.residentBytes) {
                changed = true;
                return;
            }
            layout.size = next.residentBytes;
            try {
                changed = next.due(desc, layout, address, round,
                                   []() -> const UploadPin* { return nullptr; });
            } catch (const shader::Error&) {
                changed = true;
            }
        }
        void apply() const {
            auto obj = owner.lock();
            if (!obj) {
                return;
            }
            auto& data = obj->data();
            std::scoped_lock lock(data.lock);
            auto& current = data.probe;
            if (data.gpuOwned || !current.loaded || data.address != address ||
                writeSerial != data.writeSerial || current.uploads != next.uploads ||
                current.first != next.first || current.cursor != next.cursor) {
                return;
            }
            current.forceWhole |= changed;
            current.lastFrame = std::max(current.lastFrame, next.lastFrame);
            current.hotUntil = std::max(current.hotUntil, next.hotUntil);
            current.skipped = next.skipped;
        }
    };
    struct ProbeReads {
        std::vector<ProbeRead> jobs;
        std::atomic_bool ready = false;
    };
    std::shared_ptr<ProbeReads> runningProbes_;
    // CPU-only views: retain no guest VA. Only the reservation owns the strong
    // validity token. The cache bounds live aliases to 64 x 8 MiB requested.
    struct NamedLease {
        uint64_t address = 0;
        size_t bytes = 0;
        UploadPin pin{};
    };
    std::array<NamedLease, 64> namedLeases_{};
    std::mutex namedLeaseLock_;
    UploadPin namedLease(uint64_t at, size_t bytes) {
        if (bytes <= (64u << 10) || bytes > (8u << 20)) {
            return UploadPin::texture(host_, at, bytes);
        }
        auto& slot = namedLeases_[((at >> 14) * 11400714819323198485ull) >> 58];
        {
            std::scoped_lock lock(namedLeaseLock_);
            if (slot.address == at && slot.bytes == bytes && !slot.pin.current.expired()) {
                return slot.pin;
            }
        }
        auto pin = UploadPin::texture(host_, at, bytes);
        // An aliasing shared_ptr to a single physical slice owns the whole
        // page allocation, possibly far larger than the requested range.
        if (pin.independentView && pin.backing && !pin.current.expired()) {
            NamedLease retired{at, bytes, pin};
            std::scoped_lock lock(namedLeaseLock_);
            std::swap(retired, slot);
        }
        return pin;
    }
    uint64_t lastProbeFrame_ = 0;
    static bool asyncProbes() {
        static const bool enabled = ProbeRound::enabled("MARTINI_PROBES_ASYNC") &&
                                    ProbeRound::enabled("MARTINI_SYNC_PROBES_OFFLOCK", true);
        return enabled;
    }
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
    // native/textures.rs::identical_copy and refresh_pool_aliases. Never
    // retain physical pool storage in this index. A guest VA can be mapped to
    // another page between two appearances of the same recorded list.
    using TextureOrigin = Payload::TextureOrigin;
    std::mutex textureOwnerLock_;
    std::multimap<TextureOrigin, std::weak_ptr<Object>> textureOwners_;
    uint64_t lastOwnerSweep_ = 0;
    static bool sharePlaced() {
        static const bool on = [] {
            auto* raw = std::getenv("MARTINI_PLACED_SHARE");
            return raw && std::string_view(raw) == "1";
        }();
        return on;
    }
    std::shared_ptr<Object> compressedSource(uint64_t address, const ResourceDesc& desc) {
        auto it = texturesAt_.find(address);
        if (!sharePlaced() || it == texturesAt_.end() || copyElement(desc.format).block <= 1) {
            return {};
        }
        for (auto* object : std::views::reverse(it->second)) {
            auto& data = object->data();
            if ((data.gpuOwned || (data.resource.flags & 5)) &&
                compressedPlacement(data.resource, desc)) {
                return objects_.at(object);
            }
        }
        return {};
    }
    // A placed UAV can directly name the existing writable allocation. This
    // is an exact placement, not the optional wider reinterpretation path.
    static bool identicalTexture(const ResourceDesc& a, const ResourceDesc& b) {
        return !(a.flags & 3) && !(b.flags & 3) && !((a.flags ^ b.flags) & 4) &&
               a.dimension == b.dimension && a.width == b.width && a.height == b.height &&
               a.depth == b.depth && a.samples == b.samples && mipCount(a) == mipCount(b) &&
               a.layout == b.layout && (a.format == 115) == (b.format == 115) &&
               pixelFormat(a.format) && !depthFormat(pixelFormat(a.format)) &&
               pixelFormat(a.format) == pixelFormat(b.format);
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
            if (identicalTexture(data.resource, desc)) {
                return objects_.at(*pos);
            }
            if ((sharePlaced() || (data.resource.format == 42 && desc.format == 67)) &&
                sharesPlacedTexture(data.resource, desc, data.gpuOwned)) {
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
    // A read-only slot may keep the previous compatible image for the
    // retry. Never carry it over a write, a null, or a freed allocation.
    static bool keepPlacedSrv() {
        static const bool enabled = ProbeRound::enabled("MARTINI_TEXTURE_KEEP_PLACED_SRV");
        return enabled;
    }
    using SlotView = DescriptorViews::View;
    std::map<uint64_t, SlotView> shownSlots_;
    std::map<TexturePlacement, SlotView> wantedViews_;
    std::vector<SlotView> takeWantedViews() {
        std::vector<SlotView> wanted;
        std::scoped_lock guard(lock_);
        for (auto& [key, view] : wantedViews_) {
            if (placed_.contains(key) && !covered_.contains(key.address)) {
                wanted.push_back(view);
            }
        }
        wantedViews_.clear();
        return wanted;
    }
    static bool compatiblePlaced(const SlotView& old, const SlotView& next) {
        return old.kind == DescriptorViews::placedShader && next.kind == old.kind &&
               next.words[0] > 1 && next.words[0] == old.words[0] &&
               std::equal(next.words.begin() + 2, next.words.begin() + 13, old.words.begin() + 2) &&
               std::equal(next.descriptor(), next.descriptor() + 10, old.descriptor());
    }
    bool deferPlacedSrv(const SlotView& old, const SlotView& next) {
        if (!compatiblePlaced(old, next) || covered_.contains(next.placementAddress())) {
            return false;
        }
        auto previous = placed_.find(placementKey(old)),
             replacement = placed_.find(placementKey(next));
        if (previous == placed_.end() || replacement == placed_.end() || previous == replacement) {
            return false;
        }
        auto& current = previous->second;
        auto& requested = replacement->second;
        std::scoped_lock lock(current->lock, requested->lock);
        return current->texture && requested->evicted && !requested->texture;
    }
    void mirrorPlaced(uint64_t at, SlotView& view) {
        if (view.kind != DescriptorViews::placedShader || view.words[0] < 2 ||
            !view.placementAddress()) {
            shownSlots_.erase(at);
            return;
        }
        auto [it, inserted] = shownSlots_.try_emplace(at, view);
        if (!inserted && it->second != view) {
            if (deferPlacedSrv(it->second, view)) {
                wantedViews_.try_emplace(placementKey(view), view);
                view = it->second;
            } else {
                it->second = view;
            }
        }
    }
    DescriptorViews::Mirror mirrorHeap(const Payload& heap) {
        auto records = snapshotHeap<DescriptorViews::Mirror>(heap);
        if (!keepPlacedSrv()) {
            return records;
        }
        records.flatten();
        std::scoped_lock guard(lock_);
        auto cursor = heap.address;
        for (auto& [slot, identity, view] : records.slots) {
            auto at = heap.address + uint64_t(slot) * 32;
            shownSlots_.erase(shownSlots_.lower_bound(cursor), shownSlots_.lower_bound(at));
            auto v = *view;
            mirrorPlaced(at, v);
            if (v != *view) {
                view = &records.copies.emplace_back(v);
            }
            cursor = at + 32;
        }
        auto end = heap.address + uint64_t(heap.descriptors.count) * 32;
        shownSlots_.erase(shownSlots_.lower_bound(cursor), shownSlots_.lower_bound(end));
        return records;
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
        copiedWhileCovered(key.address);
        if (auto owner = placedOwner(key.address, desc, write)) {
            placed_.erase(key);
            return owner;
        }
        auto& existing = placed_[key];
        if (!existing) {
            existing = std::make_shared<Record>();
            existing->resource = desc;
            existing->sampledPlacement = !(desc.flags & 7) && !write && !v.isUav();
            existing->placedView = true;
            existing->methods = resources_.data();
            existing->address = key.address;
            existing->device = this;
        }
        if (auto src = compressedSource(key.address, desc)) {
            std::scoped_lock lock(existing->lock);
            if (existing->blockSource.lock() != src) {
                existing->blockSource = src;
                existing->copiedWrite = existing->aliasDue = existing->aliasSync = 0;
            }
        }
        return existing;
    }
    // A placed heap can cross many physically disjoint pool runs. Keep the
    // owning mapping snapshot alive through the scan. A missing page or a
    // descriptor straddling a boundary requires the checked copy instead.
    std::optional<DescriptorViews::Mirror> scanMappedHeap(uint64_t address, size_t bytes,
                                                          uint32_t stride) {
        const auto maps = mappingList();
        const auto& ranges = maps->ranges;
        auto it = std::ranges::upper_bound(ranges, address, {}, &Host::GpuMapping::address);
        if (it == ranges.begin()) {
            return {};
        }
        std::vector<DescriptorViews::Run> runs;
        for (--it; bytes; ++it) {
            if (it == ranges.end() || address - it->address >= it->size) {
                return {};
            }
            auto offset = address - it->address;
            auto length = std::min<uint64_t>(bytes, it->size - offset);
            if (length % stride) {
                return {};
            }
            auto start = reinterpret_cast<uint64_t>(it->backing.get() + offset);
            runs.push_back({start, uint32_t(length / stride)});
            address += length;
            bytes -= length;
        }
        return views_.snapshot<DescriptorViews::Mirror>(runs, stride);
    }
    template <class Result = DescriptorViews::Snapshot>
    Result snapshotHeap(const Payload& heap, uint32_t first = 0, uint32_t limit = UINT32_MAX) {
        if (first >= heap.descriptors.count || !limit) {
            return {};
        }
        auto count = std::min(heap.descriptors.count - first, limit);
        auto stride = increment(nullptr, heap.descriptors.kind);
        auto address = heap.address + uint64_t(first) * stride;
        if (heap.buffer) {
            return views_.snapshot<Result>(address, count, stride);
        }
        // A placed descriptor heap can span unmapped pages in guest VA.
        // A hole must not invalidate readable descriptors farther along.
        // read() fills the entire span, including zeroing every unmapped hole.
        auto bytes = size_t(count) * stride;
        if (auto backing = host_.gpuBacking(address, bytes)) {
            return views_.snapshot<Result>(reinterpret_cast<uint64_t>(backing.get()), count,
                                           stride);
        }
        if constexpr (std::is_same_v<Result, DescriptorViews::Mirror>) {
            if (bytes > 65536) {
                if (auto records = scanMappedHeap(address, bytes, stride)) {
                    return std::move(*records);
                }
            }
        }
        auto slots = std::make_unique_for_overwrite<uint8_t[]>(bytes);
        TextureProbe::read(address, {slots.get(), bytes});
        return views_.snapshot<Result>(reinterpret_cast<uint64_t>(slots.get()), count, stride);
    }
    // textures.rs::evictable. A pending command shares the physical charge;
    // a texture with a live heap entry must stay in memory even when idle.
    static bool evictable(const Payload& data, uint64_t serial) {
        if (!data.texture || !data.textureBytes || data.textureBytes.use_count() != 1 ||
            data.gpuOwned || data.everUnordered || (data.resource.flags & 3)) {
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
    void giveUpTexture(Payload& data) {
        data.imageViews.clear();
        data.targetViews.clear();
        if (data.twin) {
            data.forgetTwin();
            ++twinGeneration_;
        }
        data.texture = nil;
        data.evicted = true;
        data.textureBytes.reset();
        data.droppedLevels = 0;
        data.probe = {};
    }
    bool giveUpCovered(uint64_t address, uint64_t by, uint64_t serial) {
        auto it = extents_.find(address);
        if (it == extents_.end()) {
            return true;
        }
        auto entry = placed_.find(it->second.key);
        if (entry == placed_.end()) {
            return true;
        }
        auto& data = *entry->second;
        std::unique_lock lock(data.lock, std::try_to_lock);
        if (!lock || entry->second.use_count() > 1 || !evictable(data, serial)) {
            return false;
        }
        giveUpTexture(data);
        if (clearCovered()) {
            history_.record(by, address);
            givenUp_.insert(address);
        }
        return true;
    }
    void sweepCovered(uint64_t serial) {
        // At most 512 checks per submission, rotating past busy entries.
        if (covered_.empty()) {
            return;
        }
        auto it = covered_.upper_bound(coveredCursor_);
        auto checks = std::min<size_t>(covered_.size(), 512);
        auto visible = clearCovered() ? std::set<uint64_t>{} : shownTextures();
        for (size_t n = 0; n < checks; ++n) {
            if (it == covered_.end()) {
                it = covered_.begin();
            }
            auto current = it++;
            coveredCursor_ = current->first;
            if (!visible.contains(current->first) &&
                giveUpCovered(current->first, current->second, serial)) {
                covered_.erase(current);
            }
        }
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
            giveUpTexture(data);
        }
    }
    struct AuditEntry {
        ResourceDesc desc;
        TextureProbe probe;
        explicit AuditEntry(const Payload& data) : desc(data.resource), probe(data.probe) {
            probe.watch.reset();
        }
        bool changed(uint64_t at) const {
            TextureLayout layout{};
            if (!probe.loaded || !textureLayout(desc, layout) ||
                probe.residentBytes > layout.size) {
                return false;
            }
            layout.size = probe.residentBytes;
            return probe.samples != probe.sample(desc, layout, at);
        }
    };
    static uint64_t stalePeriod() {
        static const auto period = tracePeriod("MARTINI_TRACE_STALE", 5);
        return period;
    }
    uint64_t staleChecked_ = 0, forgotten_ = 0;
    std::map<TexturePlacement, AuditEntry> replaced_;
    std::map<TexturePlacement, uint64_t> differed_;
    void noteReplaced(const TexturePlacement& key) {
        if (!stalePeriod()) {
            return;
        }
        ++forgotten_;
        auto it = placed_.find(key);
        if (it == placed_.end()) {
            return;
        }
        std::unique_lock lock(it->second->lock, std::try_to_lock);
        if (lock && it->second->probe.loaded) {
            replaced_.insert_or_assign(key, AuditEntry(*it->second));
        }
    }
    std::set<TexturePlacement> shownPlacements() {
        std::set<TexturePlacement> shown;
        for (auto& [obj, owner] : objects_) {
            if (obj->methods != descriptors_.data() || obj->data().descriptors.kind != 0) {
                continue;
            }
            for (auto& [slot, v] : snapshotHeap(obj->data())) {
                if (v.placed() && v.words[0] > 1) {
                    shown.insert(placementKey(v));
                }
            }
        }
        return shown;
    }
    void staleAudit() {
        auto interval = stalePeriod();
        if (!interval || (staleChecked_ && now() - staleChecked_ < interval)) {
            return;
        }
        staleChecked_ = now();
        auto shown = shownPlacements();
        std::erase_if(replaced_, [&](const auto& entry) { return !shown.contains(entry.first); });
        size_t frozen = 0, late = 0, unwatched = 0;
        for (auto& [key, entry] : replaced_) {
            frozen += entry.changed(key.address);
        }
        std::map<TexturePlacement, uint64_t> differing;
        for (auto& [key, record] : placed_) {
            if (!shown.contains(key)) {
                continue;
            }
            std::unique_lock lock(record->lock, std::try_to_lock);
            if (!lock || record->gpuOwned || (record->resource.flags & 3) ||
                !record->probe.loaded) {
                continue;
            }
            unwatched += !record->probe.watch;
            if (AuditEntry(*record).changed(key.address)) {
                auto count = record->probe.uploads;
                differing.emplace(key, count);
                auto old = differed_.find(key);
                late += old != differed_.end() && old->second == count;
            }
        }
        differed_.swap(differing);
        std::fprintf(stderr,
                     "texture stale: forgotten=%llu shown=%zu replaced=%zu frozen_changed=%zu "
                     "differ=%zu late=%zu unwatched=%zu\n",
                     forgotten_, shown.size(), replaced_.size(), frozen, differed_.size(), late,
                     unwatched);
    }
    struct TextureMemory {
        TitleRanges ranges{};
        uint64_t host = 0, render = 0, written = 0, blank = 0, covered = 0, unloaded = 0;
        void count(Payload& data, bool hidden) {
            std::unique_lock lock(data.lock, std::try_to_lock);
            if (!lock) {
                return;
            }
            if (!data.texture) {
                ++unloaded;
                return;
            }
            TextureLayout layout{};
            if (textureLayout(data.resource, layout)) {
                ranges.emplace_back(data.address, layout.bytesFrom(data.droppedLevels));
            }
            auto bytes = data.texture.allocatedSize;
            host += bytes;
            covered += hidden ? bytes : 0;
            if (data.resource.flags & 3) {
                render += bytes;
            } else if (data.gpuOwned) {
                written += bytes;
            } else if (data.probe.blank) {
                blank += bytes;
            }
        }
    };
    void traceTextureMemory() {
        auto every = memoryPeriod();
        if (!every || (memoryLogged_ && now() - memoryLogged_ < every)) {
            return;
        }
        memoryLogged_ = now();
        TextureMemory m;
        for (auto& [key, record] : placed_) {
            m.count(*record, covered_.contains(key.address));
        }
        for (auto& [address, objects] : texturesAt_) {
            for (auto* obj : objects) {
                m.count(obj->data(), false);
            }
        }
        auto guest = distinctBytes(std::move(m.ranges));
        std::fprintf(stderr,
                     "texture bytes: host=%llu guest_distinct=%llu targets=%llu gpu_written=%llu "
                     "blank=%llu covered=%llu pending_keys=%llu budget=%llu\n",
                     m.host, guest, m.render, m.written, m.blank, m.covered, m.unloaded,
                     textureLimit_);
    }
    void keepToBudget(uint64_t frame, uint64_t serial) {
        std::unique_lock lock(lock_, std::try_to_lock);
        if (!lock) {
            return;
        }
        traceTextureMemory();
        staleAudit();
        sweepCovered(serial);
        if (!textureLimit_ || liveTextures_->load(std::memory_order_relaxed) <= textureLimit_) {
            return;
        }
        if (nextBudgetCheck_ && (frame ? frame == lastBudgetFrame_ : serial < nextBudgetCheck_)) {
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
    DescriptorViews::Handoff pendingViews_;
    static bool deferMirrors() {
        static const char* mode = std::getenv("MARTINI_MIRROR_DEFER");
        return !mode || std::string_view(mode) != "0";
    }
    void drainViews() {
        pendingViews_.drain([this](const DescriptorViews::Handoff::Update& op) {
            if (op.created) {
                notePlacement(op.view);
                return;
            }
            auto key = placementKey(op.view);
            {
                std::scoped_lock lock(lock_);
                copiedWhileCovered(key.address);
                if (placed_.contains(key) || extents_.contains(key.address)) {
                    return;
                }
            }
            notePlacement(op.view);
        });
    }
    void copiedViews(uint64_t at, uint32_t count) {
        markDescriptors(at, count);
        static const char* mode = std::getenv("MARTINI_MIRROR_BATCH");
        if (count > 1 && (!mode || std::string_view(mode) != "0")) {
            pendingViews_.batch(views_, at, count);
            if (!deferMirrors()) {
                drainViews();
            }
            return;
        }
        for (uint32_t n = 0; n < count; ++n) {
            auto handle = at + uint64_t(n) * 32;
            auto view = views_.lookup(handle);
            pendingViews_.write(handle, view ? &*view : nullptr, false);
            if (!deferMirrors()) {
                drainViews();
            }
        }
    }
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
        static const auto* mode = std::getenv("MARTINI_GUEST_DESCRIPTORS");
        if (mode && std::string_view(mode) == "0") {
            views_.record(at, v);
        } else {
            views_.record(at, v, guestWords(v));
        }
        markDescriptors(at, 1);
        if (v.kind != DescriptorViews::sampler && v.kind != DescriptorViews::consoleSampler) {
            pendingViews_.write(at, &v, true);
            if (!deferMirrors()) {
                drainViews();
            }
        }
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
        DescriptorViews::copy({nd, dst, sizes}, {ns, src, counts}, increment(device, kind),
                              [device, kind](uint64_t at, uint32_t count) {
                                  if (!kind) {
                                      device->data().device->copiedViews(at, count);
                                  }
                              });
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
        self.forgetPlacements(pool.address, pool.bytes);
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
            return part && previous_.contains(part->dxbc);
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
    std::shared_ptr<const PipelineShader> readShader(ShaderCode code, bool inTitle) {
        Interval interval(events_.get(), Stage::shader, frame_.load());
        auto stage = shaders_.load(code, inTitle);
        if (stage && host_.diagnostic()) {
            for (auto& program : stage->stages) {
                std::fprintf(stderr, "guest shader: kind=%u wave=%u bytes=%zu\n",
                             unsigned(program.stage), program.waveSize, program.code.size());
            }
        }
        return stage;
    }
    static uint32_t pipelineResult(const Iid* iid, Object** out) {
        if (accepts(iid, pipelineIds) || accepts(iid, pageableIds)) {
            return out ? 0 : 1;
        }
        if (!out) {
            return 0x80004003;
        }
        *out = nullptr;
        return noInterface;
    }
    uint32_t makePipeline(Object* root, std::span<const ShaderCode> stages, bool compute,
                          const Iid* iid, Object** out,
                          std::optional<GraphicsSettings> settings = {}, bool pieces = false) {
        if (auto result = pipelineResult(iid, out)) {
            return result;
        }
        Interval interval(events_.get(), Stage::pipeline, frame_.load());
        auto obj = std::make_shared<PipelineRecord>();
        obj->program = std::make_shared<Pipeline>();
        auto& program = *obj->program;
        program.compute = compute;
        program.hasGraphics = settings.has_value();
        program.guessed = pieces && program.hasGraphics;
        if (settings) {
            program.settings = std::move(*settings);
        }
        if (auto signature = keep(root)) {
            program.root = signature->data().blob;
        }
        for (auto code : stages) {
            if (code.code.data && code.code.size) {
                program.shaders.push_back(readShader(code, !pieces));
            }
        }
        if (!program.shaders.empty()) {
            program.applyDepthOverride();
            startKnownPipeline(obj);
        }
        return expose(std::move(obj), pipelines_.data(), out);
    }
    static uint32_t compute(Object* d, const ComputeHead* desc, const Iid* iid, Object** out) {
        if (!desc) {
            return invalid;
        }
        ShaderCode stage{ShaderStage::compute, desc->code};
        return d->data().device->makePipeline(desc->root, {&stage, 1}, true, iid, out);
    }
    static uint32_t graphics(Object* d, const GraphicsHead* desc, const Iid* iid, Object** out) {
        if (!desc) {
            return invalid;
        }
        std::array<ShaderCode, 5> stages;
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i] = {ShaderStage(i), desc->codes[i]};
        }
        return d->data().device->makePipeline(desc->root, stages, false, iid, out);
    }
    // pipeline.rs and variant.rs: E_NOTIMPL tells the guest to retry with
    // a stream whose stage descriptions distinguish mesh from vertex code.
    static bool consolePipelines() {
        static const auto* value = std::getenv("MARTINI_CONSOLE_PIPELINES");
        static const bool enabled = !value || std::string_view(value) != "0";
        return enabled;
    }
    static bool consoleCompute() {
        static const bool enabled = consolePipelines() || [] {
            auto* raw = std::getenv("MARTINI_CONSOLE_COMPUTE");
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
                std::fputs("MARTINI_CONSOLE_COMPUTE: expected 1 or 0, keeping off\n", stderr);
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
        if (!base || !records || count > 8) {
            return invalid;
        }
        if (auto result = pipelineResult(iid, out)) {
            return result;
        }
        auto& self = *device->data().device;
        auto parent = self.keep(base);
        if (!parent || !parent->data().program) {
            return invalid;
        }
        Interval timer(self.events_.get(), Stage::pipeline, self.frame_.load());
        auto obj = std::make_shared<PipelineRecord>();
        obj->program = std::make_shared<Pipeline>(*parent->data().program);
        obj->program->hasGraphics = true;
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
        obj->program->applyDepthOverride();
        return self.expose(std::move(obj), self.pipelines_.data(), out);
    }
    static void setPipeline(Object* list, Object* pipeline) {
        auto& p = list->data();
        auto owner = p.device->keep(pipeline);
        if (owner && owner->data().program) {
            p.device->compiler_.bound(*owner->data().program, owner.get(), p.device->frame_.load());
        }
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
        if (!desc || !desc->data) {
            return invalid;
        }
        auto& self = *d->data().device;
        try {
            PipelineStream parsed({desc->data, desc->size});
            parsed.note({desc->data, desc->size}, self.shaders_.files);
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
            ShaderCode stage{ShaderStage::compute, {bytes.data(), bytes.size()}};
            return self.makePipeline(desc->root, {&stage, 1}, true, iid, out, {}, true);
        } catch (const shader::Error&) {
            dumpDescription(0x218, desc);
            return self.makePipeline(nullptr, {}, true, iid, out);
        }
    }
    struct GraphicsPieces {
        Object* root;
        Bytecode pieces[16];
    };
    uint32_t loadGraphics(const GraphicsPieces& desc, const Iid* iid, Object** out) {
        auto root = keep(desc.root);
        GraphicsContainers parts(desc.pieces, root ? Bytes{root->data().blob} : Bytes{});
        ShaderCode stages[] = {{ShaderStage::vertex, {parts.vertex.data(), parts.vertex.size()}},
                               {ShaderStage::pixel, {parts.pixel.data(), parts.pixel.size()}}};
        return makePipeline(desc.root, stages, false, iid, out, std::move(parts.settings), true);
    }
    static uint32_t graphicsPieces(Object* d, const GraphicsPieces* desc, const Iid* iid,
                                   Object** out) {
        if (!consolePipelines()) {
            return 0x80004001;
        }
        auto& self = *d->data().device;
        if (desc && self.host_.diagnostic()) {
            for (auto name : unreadStages(desc->pieces)) {
                std::fprintf(stderr, "graphics stage not read: %s\n", name.data());
            }
        }
        if (desc && std::getenv("MARTINI_GUESS_GRAPHICS")) {
            try {
                return self.loadGraphics(*desc, iid, out);
            } catch (const shader::Error& e) {
                static std::atomic_uint shown;
                if (shown.fetch_add(1, std::memory_order_relaxed) < 12) {
                    std::fprintf(stderr, "graphics record error: %s\n", e.what());
                }
            }
        }
        dumpDescription(0x1c8, desc);
        return self.makePipeline(nullptr, {}, false, iid, out);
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
    SubmitJobs jobs_;
    QueueDependencies dependencies_{
        [this] { return host_.environment_->counterTicks(); },
        [this](uint64_t address, size_t bytes) { return host_.gpuBacking(address, bytes); }};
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
    // Never combine a host alias with an upload that already has a Metal
    // allocation. A stale weak entry is a conservative boundary too.
    bool overlapsBuffer(uint64_t start, uint64_t end) {
        std::scoped_lock lock(bufferLock_);
        auto it = mappedBuffers_.lower_bound(start);
        if (it != mappedBuffers_.end() && it->first < end) {
            return true;
        }
        if (it == mappedBuffers_.begin()) {
            return false;
        }
        --it;
        id<MTLBuffer> previous = it->second.buffer;
        return !previous || start - it->first < previous.length;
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
    // Pin the physical allocation just for the read. Guest placement VAs can
    // be remapped between reads, even within a single command list.
    using ViewRecord = std::array<uint32_t, 3>;
    bool readViewBytes(uint64_t at, std::span<uint8_t> bytes) {
        if (!at || bytes.size() > UINT64_MAX - at) {
            return false;
        }
        if (auto backing = host_.gpuBacking(at, bytes.size())) {
            std::memcpy(bytes.data(), backing.get(), bytes.size());
            return true;
        }
        if (auto buffer = findBuffer(at, bytes.size())) {
            auto delta = at - reinterpret_cast<uint64_t>(buffer.contents);
            std::memcpy(bytes.data(), static_cast<const uint8_t*>(buffer.contents) + delta,
                        bytes.size());
            return true;
        }
        return TextureProbe::tryRead(at, bytes);
    }
    template <typename Record> bool readDescriptor(uint64_t at, Record& record) {
        return readViewBytes(at, {reinterpret_cast<uint8_t*>(&record), sizeof(record)});
    }
    // textures/shown.rs: retain guest offsets for deswizzling, but leave
    // unshown fine levels out of the host allocation. Never shrink a live
    // allocation. A finer request replaces it and invalidates derived views.
    static unsigned dropTopMips(const ResourceDesc& desc) {
        static const unsigned setting = [] {
            auto* raw = std::getenv("MARTINI_TEXTURE_DROP_TOP_MIP");
            std::string_view value = raw ? raw : "";
            if (value == "2") {
                return 2u;
            }
            return unsigned(value == "1");
        }();
        auto side = std::max<uint64_t>(desc.width, desc.height);
        auto levels = mipCount(desc);
        if (setting == 2 && side >= 4096 && levels >= 3) {
            return 2;
        }
        return unsigned(setting && side >= 1024 && levels >= 2);
    }
    static unsigned mappedLevels(const TextureLayout& layout, uint64_t address, unsigned first,
                                 const auto& mapped) {
        const auto& plane = layout.planes[0];
        auto limit = std::min(plane.standard, layout.levels - 1);
        if (!plane.sliceSize || !mapped(address, layout.size)) {
            return first;
        }
        for (; first < limit; ++first) {
            auto start = plane.levels[first].offset;
            auto end = first ? plane.levels[first - 1].offset : plane.sliceSize;
            if (end <= start) {
                break;
            }
            for (uint64_t at = 0; at < plane.size; at += plane.sliceSize) {
                if (mapped(address + at + start, end - start)) {
                    return first;
                }
            }
        }
        return first;
    }
    void targetBaseline(Payload& data, id<MTLTexture> tex) {
        if (data.gpuOwned || !(data.resource.flags & 3) || depthFormat(tex.pixelFormat)) {
            return;
        }
        auto& probe = data.probe;
        TextureLayout layout{};
        if (!textureLayout(data.resource, layout) || !layout.size) {
            return;
        }
        probe.targetBaseline = true;
        probe.residentBytes = layout.size;
        textureWrittenSince(probe.cursor, data.address, layout.size);
        textureScanner_.follow(probe, data.address, layout.size, true);
        static const bool magenta = ProbeRound::enabled("MARTINI_MAGENTA");
        if (!magenta || tex.storageMode != MTLStorageModeShared ||
            tex.textureType != MTLTextureType2D) {
            return;
        }
        auto row = copyElement(data.resource.format).rowBytes(tex.width);
        if (row) {
            std::vector<uint32_t> pixels((row * tex.height + 3) / 4, 0xffff00ffu);
            [tex replaceRegion:MTLRegionMake2D(0, 0, tex.width, tex.height)
                   mipmapLevel:0
                     withBytes:pixels.data()
                   bytesPerRow:row];
        }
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
        auto cpuWritten = data.probe.forceWhole;
        data.probe = {};
        data.probe.forceWhole = cpuWritten;
        targetBaseline(data, texture);
        data.probe.uploaded = desc.flags & 7 ? UINT32_MAX : 0;
        data.droppedLevels = first;
        if (data.twin) {
            data.forgetTwin();
            ++twinGeneration_;
        }
        data.texture = texture;
        data.evicted = false;
        if (data.textureBytes) {
            data.textureBytes->defer();
        }
        if (textureLimit_ || data.placedView || (events_ && events_->enabled())) {
            data.textureBytes =
                std::make_shared<TextureCharge>(liveTextures_, texture.allocatedSize, events_);
        }
    }
    id<MTLTexture> texture(Payload& data, uint32_t format, unsigned firstShown = 0) {
        std::scoped_lock lock(data.lock);
        if (!data.texture || firstShown < data.droppedLevels) {
            allocateTexture(data, format, firstShown);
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
    struct GateRing {
        std::mutex lock;
        std::vector<id<MTLBuffer>> ready;
        id<MTLBuffer> take(size_t bytes) {
            std::scoped_lock guard(lock);
            auto pos = std::ranges::find_if(ready, [&](auto b) { return b.length >= bytes; });
            if (pos == ready.end()) {
                return nil;
            }
            auto result = *pos;
            *pos = ready.back();
            ready.pop_back();
            return result;
        }
        void put(id<MTLBuffer> buffer) {
            std::scoped_lock guard(lock);
            ready.push_back(buffer);
        }
    };
    std::shared_ptr<GateRing> gates_ = std::make_shared<GateRing>();
    std::mutex indirectLock_;
    id<MTLComputePipelineState> filter_ = nil;
    static std::string_view emptyDispatchMode() {
        static const std::string_view mode = std::getenv("MARTINI_EMPTY_DISPATCH") ?: "0";
        return mode;
    }
    id<MTLComputePipelineState> firstLive_ = nil;
    void precompileGate() {
        // Pre-warm once at device creation. A compiler refusal must not keep
        // direct draws from running; report it if an indirect gate is used.
        try {
            (void)recordFilter();
        } catch (const shader::Error& e) {
            if (host_.diagnostic()) {
                std::fprintf(stderr, "Metal indirect gate: %s\n", e.what());
            }
        }
    }
    id<MTLComputePipelineState> recordFilter() {
        std::scoped_lock lock(indirectLock_);
        if (filter_) {
            return filter_;
        }
        filter_ = MetalBackend::recordFilter(metal_, backend_.tracesFills());
        if (!filter_) {
            throw shader::Error("indirect count filter");
        }
        return filter_;
    }
    // Exclusive CPU intervals for nested operations, e.g. the table work
    // inside a dispatch belongs to the heap, not to both totals.
    struct CpuProfile {
        enum Part {
            other,
            preparation,
            discovery,
            heap,
            images,
            buffers,
            global,
            raster,
            compute,
            replay,
            count
        };
        std::array<uint64_t, count> ns{};
        Part current = other;
        uint64_t last = 0;
        Events* sink = nullptr;
        Tick frame = 0, sequence = 0, wall = 0;
        void begin(uint64_t start) {
            static const bool enabled = ProbeRound::enabled("MARTINI_CPU_PHASES");
            if (sink) {
                wall = martini::now();
                last = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
                current = preparation;
                return;
            }
            last = enabled ? start : 0;
            current = preparation;
        }
        void enter(Part next) {
            if (last) {
                auto now = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
                if (sink) {
                    static constexpr std::array phases = {
                        Activity::record, Activity::preparation, Activity::discovery,
                        Activity::heap,   Activity::images,      Activity::buffers,
                        Activity::global, Activity::raster,      Activity::compute,
                        Activity::replay};
                    static_assert(phases.size() == count);
                    auto end = martini::now();
                    // Exclude short fragments from the timeline, not the enclosing encoding clock.
                    if (current != other && end - wall >= 20'000) {
                        sink->detail(phases[current], frame, sequence, wall, end, now - last);
                    }
                    wall = end;
                }
                ns[current] += now - last;
                last = now;
                current = next;
            }
        }
        struct Scope {
            CpuProfile& profile;
            Part back;
            Scope(CpuProfile& target, Part part) : profile(target), back(target.current) {
                profile.enter(part);
            }
            ~Scope() {
                profile.enter(back);
            }
        };
        std::string report() const {
            if (!last) {
                return {};
            }
            return std::format(
                " prep_cpu={:.4f} heap_cpu={:.4f} images_cpu={:.4f} buffers_cpu={:.4f}"
                " global_cpu={:.4f} raster_cpu={:.4f} compute_cpu={:.4f} replay_cpu={:.4f}"
                " discovery_cpu={:.4f}",
                ns[preparation] / 1e6, ns[heap] / 1e6, ns[images] / 1e6, ns[buffers] / 1e6,
                ns[global] / 1e6, ns[raster] / 1e6, ns[compute] / 1e6, ns[replay] / 1e6,
                ns[discovery] / 1e6);
        }
    };
    struct HeapTimes {
        std::chrono::nanoseconds scan{}, buffers{}, images{};
        std::chrono::nanoseconds validate{}, map{}, bind{}, publish{};
        size_t imageHits = 0, imageViews = 0, sharedImages = 0;
        size_t retainedImages = 0;
        size_t slotPages = 0, copiedPages = 0;
        size_t scannedSlots = 0, unchangedSlots = 0, recycledBuffers = 0, staticSlots = 0;
        size_t snapshots = 0, tables = 0, candidates = 0, grouped = 0, runs = 0;
        size_t spaceHits = 0, spaceBuilds = 0, spaceBytes = 0, reads = 0, live = 0;
        size_t reused = 0, cached = 0, hostViews = 0, rebased = 0;
        size_t decodedHits = 0, spanHits = 0, checkedBindings = 0;
        size_t splitHits = 0, checkedSplits = 0;
        size_t uploadHits = 0, uploadExpired = 0, uploadEvictions = 0;
        size_t evictedBytes = 0, uploadBytes = 0, inFlightHits = 0;
    };
    static std::string submitTimingLine(size_t lists, size_t commands, uint64_t prepNs,
                                        uint64_t submitNs, const HeapTimes& heap) {
        return std::format(
            "submit timing: lists={} cmds={} prep={:.1f}ms encode_submit={:.1f}ms total={:.1f}ms"
            " heap_scan={:.3f}ms snapshots={} full_buffers={:.3f}ms tables={} grouped={}/{} "
            "runs={} reused={} cached={} host_views={} "
            "rebased={} images={:.3f}ms image_hits={} image_views={} shared_images={} "
            "retained_images={} "
            "scanned_slots={} unchanged_slots={} slot_pages={} copied_pages={} "
            "recycled_buffers={} static_slots={} validate={:.3f}ms map={:.3f}ms bind={:.3f}ms "
            "publish={:.3f}ms space_hits={} space_builds={} space_bytes={} fast_reads={} reads={}"
            " decoded_hits={} span_hits={} checked_bindings={} split_hits={} checked_splits={}"
            " upload_hits={} upload_expired={} upload_evictions={} evicted_bytes={} "
            "registered_bytes={} in_flight_hits={}",
            lists, commands, prepNs / 1e6, submitNs / 1e6, (prepNs + submitNs) / 1e6,
            heap.scan.count() / 1e6, heap.snapshots, heap.buffers.count() / 1e6, heap.tables,
            heap.grouped, heap.candidates, heap.runs, heap.reused, heap.cached, heap.hostViews,
            heap.rebased, heap.images.count() / 1e6, heap.imageHits, heap.imageViews,
            heap.sharedImages, heap.retainedImages, heap.scannedSlots, heap.unchangedSlots,
            heap.slotPages, heap.copiedPages, heap.recycledBuffers, heap.staticSlots,
            heap.validate.count() / 1e6, heap.map.count() / 1e6, heap.bind.count() / 1e6,
            heap.publish.count() / 1e6, heap.spaceHits, heap.spaceBuilds, heap.spaceBytes,
            heap.live, heap.reads, heap.decodedHits, heap.spanHits, heap.checkedBindings,
            heap.splitHits, heap.checkedSplits, heap.uploadHits, heap.uploadExpired,
            heap.uploadEvictions, heap.evictedBytes, heap.uploadBytes, heap.inFlightHits);
    }
    struct PoolSpan {
        MetalBackend::Buffer allocation;
        size_t bias = 0;
        explicit operator bool() const {
            return bool(allocation);
        }
        BufferSlice slice(size_t offset) const {
            return allocation ? BufferSlice{allocation->buffer, bias + offset} : BufferSlice{};
        }
    };
    using MappingList = std::vector<Host::GpuMapping>;
    // An immutable GPU address space for a single mapping epoch. The snapshot
    // itself cannot pin registrations through unrelated descriptor caches.
    struct AddressSpace {
        id<MTLBuffer> data = nil;
        std::vector<MetalBackend::Buffer> allocations;
    };
    struct MappingSnapshot {
        uint64_t generation;
        MappingList ranges;
        mutable std::weak_ptr<const AddressSpace> active;
        // A descriptor names a guest VA, but Metal registers a physical allocation.
        // Build this union once per mapping version, independent of which alias or
        // table is encountered first. Only the live address map needs this directory;
        // the smaller snapshots retained for sameBacking have no registrations.
        struct PhysicalRun {
            uintptr_t start, end, origin;
            const std::shared_ptr<uint8_t>* owner;
            static constexpr uintptr_t window = 128u << 10;
            // End interior chunks on allocation-aligned window boundaries.
            // A short final registration must not expand into its predecessor.
            size_t chunkLength(uintptr_t at, size_t limit) const {
                return end - at <= limit ? end - at : limit - (at + limit - origin) % window;
            }
            std::pair<uintptr_t, uintptr_t> clip(uintptr_t address) const {
                auto aligned = address - (address - origin) % window;
                return {std::max(aligned, start), std::min(aligned + window, end)};
            }
        };
        std::vector<PhysicalRun> physical;
        struct Registration {
            std::weak_ptr<uint8_t> owner;
            MetalBackend::Buffer buffer;
        };
        mutable std::mutex lock;
        mutable std::unordered_map<uintptr_t, Registration> windows;
        mutable uint64_t bytes = 0, hits = 0, misses = 0;
        void planPools() {
            physical.reserve(ranges.size());
            for (const auto& range : ranges) {
                auto start = uintptr_t(range.backing.get());
                auto allocation = gpuAllocation(range.backing);
                auto origin = allocation ? uintptr_t(allocation->backing.get()) : start;
                if (allocation && range.size > allocation->size - (start - origin)) {
                    throw shader::Error("guest pool range exceeds physical allocation");
                }
                physical.push_back({start, start + range.size, origin, &range.backing});
            }
            std::ranges::sort(physical, {}, &PhysicalRun::start);
            size_t count = 0;
            for (const auto& run : physical) {
                if (count) {
                    auto& last = physical[count - 1];
                    if (run.start <= last.end && !run.owner->owner_before(*last.owner) &&
                        !last.owner->owner_before(*run.owner)) {
                        last.end = std::max(last.end, run.end);
                        continue;
                    }
                }
                physical[count++] = run;
            }
            physical.resize(count);
        }
        const PhysicalRun* physicalRange(uintptr_t start, size_t length) const {
            auto end = std::ranges::upper_bound(physical, start, {}, &PhysicalRun::start);
            if (end == physical.begin()) {
                return nullptr;
            }
            const auto& run = *--end;
            return start < run.end && length <= run.end - start ? &run : nullptr;
        }
        // A guest span can cover thousands of non-adjacent physical pages.
        // Precompute the next hole once per mapping generation, not per root.
        std::vector<uint64_t> limits;
        MappingSnapshot(uint64_t revision, MappingList list)
            : generation(revision), ranges(std::move(list)), limits(ranges.size()) {
            for (size_t i = ranges.size(); i-- > 0;) {
                auto end = ranges[i].address + ranges[i].size;
                limits[i] =
                    i + 1 < ranges.size() && ranges[i + 1].address == end ? limits[i + 1] : end;
            }
        }
        const Host::GpuMapping* find(uint64_t at) const {
            auto it = std::ranges::upper_bound(ranges, at, {}, &Host::GpuMapping::address);
            if (it == ranges.begin()) {
                return nullptr;
            }
            const auto& range = *--it;
            return at - range.address < range.size ? &range : nullptr;
        }
        uint64_t coveredUntil(const Host::GpuMapping& range) const {
            return limits[&range - ranges.data()];
        }
        // An unrelated remap must not force another Mach registration of
        // every scattered buffer. Compare the entire requested slice, including
        // ownership: an allocator can reuse the same address for new storage.
        bool sameBacking(const MappingSnapshot& other, uint64_t at, size_t length) const {
            auto* a = find(at);
            return a && length && length <= coveredUntil(*a) - at && other.matches(a, at, length);
        }
        // The source is already proven contiguous for this span.
        bool matches(const Host::GpuMapping* a, uint64_t at, size_t length) const {
            auto* b = find(at);
            if (!b || length > coveredUntil(*b) - at) {
                return false;
            }
            for (;;) {
                auto left = at - a->address;
                auto right = at - b->address;
                if (a->backing.get() + left != b->backing.get() + right ||
                    a->backing.owner_before(b->backing) || b->backing.owner_before(a->backing)) {
                    return false;
                }
                auto step = std::min(a->size - left, b->size - right);
                if (length <= step) {
                    return true;
                }
                length -= step;
                at += step;
                a += left + step == a->size;
                b += right + step == b->size;
            }
        }
        // gpuMappings joins pages only when they are physically adjacent and
        // share an owner. A virtual span alone is insufficient for a wrap.
        std::shared_ptr<uint8_t> linearBacking(uint64_t at, size_t length) const {
            auto* run = find(at);
            if (!run || !length || length > run->size - (at - run->address)) {
                return {};
            }
            return {run->backing, run->backing.get() + (at - run->address)};
        }
        // Small slices share allocation-relative windows, clipped to mapped pages.
        // Never register an entire large pool for a single root. A cross-window
        // request falls through to one contiguous, exact registration.
        MetalBackend::Buffer registration(MetalBackend& backend, uintptr_t start, size_t length,
                                          const std::shared_ptr<uint8_t>& owner) const {
            constexpr uint64_t budget = 384ull << 20;
            if (length > PhysicalRun::window) {
                return {};
            }
            auto* run = physicalRange(start, length);
            if (!run || run->owner->owner_before(owner) || owner.owner_before(*run->owner)) {
                return {};
            }
            auto [first, end] = run->clip(start);
            if (length > end - start) {
                return {};
            }
            std::scoped_lock guard(lock);
            if (auto it = windows.find(first); it != windows.end()) {
                ++hits;
                return it->second.buffer;
            }
            ++misses;
            auto size = end - first;
            if (bytes + size > budget) {
                return {};
            }
            auto buffer = backend.wrap(reinterpret_cast<void*>(first), size, owner);
            if (buffer) {
                windows.emplace(first, Registration{owner, buffer});
                bytes += size;
            }
            return buffer;
        }
        // A registration covers a guest address interval, not a particular
        // descriptor. Keep only maximal intervals: sorted starts then imply
        // strictly increasing ends and one predecessor lookup suffices.
        struct Region {
            uint64_t start;
            MetalBackend::Buffer buffer;
        };
        // Builder roots often start a few pages apart and each name nearly
        // a GiB. Keep one shared registration only for this mapping epoch.
        // Unlike the smaller LRU entries it never transfers to a new snapshot.
        mutable Region builderWindow{};
        mutable std::list<Region> recency;
        mutable std::map<uint64_t, std::list<Region>::iterator> joined;
        mutable uint64_t joinedBytes = 0, joinedHits = 0, joinedMisses = 0;
        static constexpr size_t stitchBudget = 512ull << 20;
        void rememberRegion(uint64_t start, const MetalBackend::Buffer& buffer) const {
            auto size = buffer->length;
            if (size > (32u << 20)) {
                return;
            }
            auto next = joined.lower_bound(start);
            while (next != joined.end() &&
                   next->first + next->second->buffer->length <= start + size) {
                joinedBytes -= next->second->buffer->length;
                recency.erase(next->second);
                next = joined.erase(next);
            }
            recency.push_front({start, buffer});
            joined.emplace_hint(next, start, recency.begin());
            joinedBytes += size;
            // Eviction releases only this snapshot's reference. Already
            // encoded work owns the original allocation until completion.
            while (joinedBytes > stitchBudget) {
                auto& last = recency.back();
                joined.erase(last.start);
                joinedBytes -= last.buffer->length;
                recency.pop_back();
            }
        }
        // A VM edit replaces address translations, not the physical registrations.
        // Move the lookup indices as a unit. Old commands own their buffers; a
        // reader of a retired snapshot can still populate its own empty index.
        void takeRegistrations(const MappingSnapshot& previous) {
            {
                std::unique_lock guard(previous.lock, std::try_to_lock);
                if (!guard) {
                    return;
                }
                windows.swap(previous.windows);
                recency.swap(previous.recency);
                joined.swap(previous.joined);
                previous.bytes = previous.joinedBytes = 0;
            }
            // No range can survive on an address alone. Require the complete
            // clipped window and the same allocation, even on pointer reuse.
            std::erase_if(windows, [&](const auto& pair) {
                const auto& [first, entry] = pair;
                auto length = entry.buffer->length;
                auto* run = physicalRange(first, length);
                if (!run || run->clip(first) != std::pair{first, first + length} ||
                    entry.owner.owner_before(*run->owner) ||
                    run->owner->owner_before(entry.owner)) {
                    return true;
                }
                bytes += length;
                return false;
            });
            recency.remove_if([&](const Region& region) {
                if (!previous.sameBacking(*this, region.start, region.buffer->length)) {
                    joined.erase(region.start);
                    return true;
                }
                joinedBytes += region.buffer->length;
                return false;
            });
        }
        PoolSpan stitch(MetalBackend& backend, uint64_t start, size_t size,
                        const auto& gather) const {
            std::scoped_lock guard(lock);
            auto after = joined.upper_bound(start);
            if (after != joined.begin()) {
                const auto& [base, region] = *std::prev(after);
                const auto& allocation = region->buffer;
                auto bias = start - base;
                if (bias <= allocation->length && size <= allocation->length - bias) {
                    recency.splice(recency.begin(), recency, region);
                    ++joinedHits;
                    return {allocation, bias};
                }
            }
            ++joinedMisses;
            static const bool traceSpans = std::getenv("MARTINI_TRACE_SPANS");
            auto pieces = gather();
            if (traceSpans && joinedMisses <= 4096) {
                std::fprintf(stderr, "Metal span: gen=%llu start=%llx bytes=%zu pieces=%zu\n",
                             generation, start, size, pieces.size());
            }
            if (pieces.empty()) {
                return {};
            }
            auto buffer = backend.stitch(size, pieces);
            // Every byte must alias the physical allocation. A hole has private
            // zero-filled storage and must not carry writes to a later command.
            if (buffer &&
                std::ranges::fold_left(pieces, size_t{}, [](size_t sum, const auto& piece) {
                    return sum + piece.bytes;
                }) == size) {
                rememberRegion(start, buffer);
            }
            return {buffer};
        }
        ~MappingSnapshot() {
            static const bool trace = std::getenv("MARTINI_TRACE_POOL");
            if (trace && (joinedHits || joinedMisses)) {
                std::fprintf(stderr,
                             "Metal stitched: generation=%llu bytes=%llu hits=%llu misses=%llu\n",
                             generation, joinedBytes, joinedHits, joinedMisses);
            }
            if (trace && (hits || misses)) {
                std::fprintf(stderr,
                             "Metal mappings: generation=%llu bytes=%llu hits=%llu misses=%llu\n",
                             generation, bytes, hits, misses);
            }
        }
    };
    std::mutex mappingLock_;
    std::shared_ptr<const MappingSnapshot> mappings_;
    // Keep one working set warm for the next frame. Only the matching
    // MappingSnapshot::active can supply a VA table. After a remap this
    // reference merely keeps physical registrations available for exact lookup.
    std::shared_ptr<const AddressSpace> currentSpace_;
    uint64_t cachedPoolBytes_ = 0;
    bool usedSpace_ = false;
    void forgetSpace(bool present = false) {
        std::shared_ptr<const AddressSpace> retired;
        std::scoped_lock guard(mappingLock_);
        if (present && std::exchange(usedSpace_, false)) {
            auto budget = backend_.workingSet();
            if (budget && backend_.allocatedBytes() < budget - budget / 6) {
                return;
            }
        }
        retired = std::move(currentSpace_);
        cachedPoolBytes_ = 0;
        usedSpace_ = false;
    }
    void cacheSpace(const MappingSnapshot& maps, const std::shared_ptr<const AddressSpace>& space) {
        auto budget = backend_.workingSet();
        if (!budget || backend_.allocatedBytes() >= budget - budget / 6) {
            return;
        }
        uint64_t bytes = 0;
        for (const auto& allocation : space->allocations) {
            bytes += allocation->length;
        }
        std::scoped_lock guard(mappingLock_);
        if (&maps == mappings_.get() && !currentSpace_ && bytes <= budget / 2) {
            currentSpace_ = space;
            cachedPoolBytes_ = bytes;
            usedSpace_ = true;
        }
    }
    // Capture the epoch before walking the guest table. A concurrent remap
    // invalidates this snapshot on next use.
    std::shared_ptr<const MappingSnapshot> mappingList() {
        std::shared_ptr<const MappingSnapshot> retired;
        std::scoped_lock guard(mappingLock_);
        auto generation = host_.gpuMappingGeneration();
        if (!mappings_ || mappings_->generation != generation) {
            auto updated = std::make_shared<MappingSnapshot>(generation, host_.gpuMappings());
            updated->planPools();
            if (mappings_) {
                updated->takeRegistrations(*mappings_);
            }
            retired = std::exchange(mappings_, std::move(updated));
        }
        return mappings_;
    }
    static TextureOrigin poolOrigin(std::span<const Host::GpuMapping> ranges, uint64_t address,
                                    uint64_t bytes) {
        auto it = std::ranges::upper_bound(ranges, address, {}, &Host::GpuMapping::address);
        if (it != ranges.begin()) {
            const auto& range = *--it;
            uint64_t offset = address - range.address;
            if (offset < range.size && bytes <= range.size - offset) {
                return {reinterpret_cast<uintptr_t>(range.backing.get()) + offset, true};
            }
        }
        return {address, false};
    }
    static std::shared_ptr<Object> previousOwner(Payload& data, TextureOrigin origin,
                                                 uint64_t bytes, const MappingList& ranges) {
        auto& alias = data.alias;
        auto owner = alias.owner.lock();
        if (!owner || alias.origin != origin ||
            poolOrigin(ranges, owner->data().address, bytes) != origin ||
            textureWrittenSince(alias.guestCursor, data.address, bytes) ||
            (owner->data().address != data.address &&
             textureWrittenSince(alias.ownerCursor, owner->data().address, bytes))) {
            alias = {};
            return {};
        }
        return owner;
    }
    using UploadKey = std::pair<uint64_t, size_t>;
    struct RegisteredUpload {
        std::weak_ptr<const uint8_t> current;
        id<MTLBuffer> buffer = nil;
    };
    // Exact page-rounded intervals only. This preserves the run-relative
    // offsets stored by captureUpload and allows a fresh command to reuse
    // the same GPU address without borrowing the guest mapping itself.
    struct UploadCache {
        struct Entry {
            UploadKey key;
            RegisteredUpload upload;
        };
        std::mutex lock;
        std::list<Entry> recent;
        std::map<UploadKey, std::list<Entry>::iterator> index;
        size_t bytes = 0;
        // A command may still own an evicted registration. Preserve its Metal
        // identity on an exact hit without extending either lifetime. Revocation
        // of the guest reservation always wins, even at the same address.
        struct Evicted {
            std::weak_ptr<const uint8_t> current;
            __weak id<MTLBuffer> buffer = nil;
        };
        std::map<UploadKey, Evicted> evicted;
        unsigned removals = 0, admissions = 0;
        void remember(const Entry& entry) {
            static const bool enabled = ProbeRound::enabled("MARTINI_INFLIGHT_UPLOADS");
            if (!enabled) {
                return;
            }
            if (++removals % 512 == 0) {
                std::erase_if(evicted, [](const auto& pair) {
                    return pair.second.current.expired() || !pair.second.buffer;
                });
            }
            evicted[entry.key] = {entry.upload.current, entry.upload.buffer};
        }
        std::optional<RegisteredUpload> borrow(UploadKey key) {
            auto it = evicted.find(key);
            if (it == evicted.end()) {
                return {};
            }
            auto& pin = it->second;
            id<MTLBuffer> buffer = pin.buffer;
            if (!buffer || pin.current.expired()) {
                evicted.erase(it);
                return {};
            }
            return RegisteredUpload{pin.current, buffer};
        }
        void drop(std::list<Entry>::iterator it) {
            bytes -= it->key.second;
            index.erase(it->key);
            recent.erase(it);
        }
        void insert(UploadKey key, const RegisteredUpload& upload, HeapTimes& times) {
            constexpr size_t budget = 512ull << 20;
            auto size = key.second;
            times.uploadBytes += size;
            if (size > budget || upload.current.expired()) {
                return;
            }
            bool full = bytes > budget - size;
            while (bytes > budget - size) {
                times.evictedBytes += recent.back().key.second;
                remember(recent.back());
                drop(std::prev(recent.end()));
                ++times.uploadEvictions;
            }
            // Bimodal insertion protects frequently reused exact ranges when
            // one sequential scan exceeds the cache. A hit always promotes.
            static const bool bimodal = ProbeRound::enabled("MARTINI_INFLIGHT_UPLOADS") &&
                                        ProbeRound::enabled("MARTINI_UPLOAD_BIP");
            auto cold = bimodal && full && (++admissions % 32);
            auto it = recent.insert(cold ? recent.end() : recent.begin(), Entry{key, upload});
            index.emplace(key, it);
            bytes += size;
        }
    } uploadCache_;
    static bool cacheUploads(bool grouped) {
        // Metal tracks hazards by resource identity. Separate no-copy buffers
        // over the same guest pages can let a mesh draw race its producer.
        static const bool enabled = ProbeRound::enabled("MARTINI_CACHE_UPLOADS", true);
        return grouped || enabled;
    }
    // A readable guest interval can remap to multiple Mach regions. Keep one
    // such independent view for the duration of a heap build. Always recheck
    // its reservation lease and VM boundary, after the positive cache lookup.
    struct SplitUpload {
        UploadKey key{};
        UploadPin pin{};
        HeapTimes* timing;
        bool verify;
        bool mismatch = false;
        static bool multiple(GuestRegion region, uint64_t at, size_t bytes) {
            return region.readable && region.base <= at && region.end < at + bytes;
        }
        bool matches(UploadKey request) const {
            if (request != key || pin.current.expired()) {
                return false;
            }
            auto at = reinterpret_cast<uint64_t>(pin.backing.get());
            auto region = nextRegion(at);
            return multiple(region, at, key.second) && !pin.current.expired();
        }
        void check(const std::optional<UploadPin>& fresh, bool stillSplit) {
            // nullopt would have selected a host alias instead of a null view.
            if (!fresh || !stillSplit || !fresh->independentView ||
                pin.current.owner_before(fresh->current) ||
                fresh->current.owner_before(pin.current) || pin.current.expired()) {
                mismatch = true;
                return;
            }
            ++timing->checkedSplits;
        }
    };
    std::optional<UploadPin> pinUpload(UploadKey key, SplitUpload* split) {
        auto [base, bytes] = key;
        bool repeated = split && split->matches(key);
        if (repeated) {
            ++split->timing->splitHits;
            if (!split->verify) {
                return UploadPin{};
            }
        }
        auto pin = UploadPin::acquire(host_, base, bytes);
        auto at = pin ? reinterpret_cast<uint64_t>(pin->backing.get()) : 0;
        auto region = at ? nextRegion(at) : GuestRegion{};
        bool multiple = SplitUpload::multiple(region, at, bytes);
        if (repeated) {
            split->check(pin, multiple);
        }
        if (!pin || !pin->backing) {
            return pin;
        }
        if (!region.readable || region.base > at) {
            return UploadPin{};
        }
        if (multiple) {
            if (split && pin->independentView) {
                split->key = key;
                split->pin = std::move(*pin);
            }
            return UploadPin{};
        }
        return pin;
    }
    std::optional<RegisteredUpload> registeredUpload(UploadKey key, HeapTimes& times,
                                                     bool grouped = false,
                                                     SplitUpload* split = nullptr) {
        if (!cacheUploads(grouped)) {
            return std::nullopt;
        }
        auto& cache = uploadCache_;
        std::scoped_lock guard(cache.lock);
        if (auto match = cache.index.find(key); match != cache.index.end()) {
            auto it = match->second;
            if (!it->upload.current.expired()) {
                ++times.uploadHits;
                cache.recent.splice(cache.recent.begin(), cache.recent, it);
                return it->upload;
            }
            ++times.uploadExpired;
            cache.drop(it);
        }
        if (auto active = cache.borrow(key)) {
            ++times.inFlightHits;
            return active;
        }
        auto bytes = key.second;
        auto pin = pinUpload(key, split);
        if (!pin) {
            return std::nullopt;
        }
        if (!pin->backing) {
            return RegisteredUpload{};
        }
        auto buffer = backend_.alias(pin->backing.get(), bytes, {}, pin->backing);
        RegisteredUpload result{pin->current, buffer};
        if (buffer) {
            cache.insert(key, result, times);
        }
        return result;
    }
    // Layouts depend on the resource description, not the view or its
    // current mapping. Keep full extents for alias and mip checks; a
    // shorter resident prefix must never change another job's layout.
    struct TexturePlan {
        TextureLayout full;
        bool ready = false;
        std::map<uint64_t, TextureLayout> prefixes;
        const TextureLayout& backing(const ResourceDesc& desc) {
            if (!ready) {
                ready = textureLayout(desc, full);
            }
            return full;
        }
        const TextureLayout& resident(uint64_t bytes) {
            if (bytes == full.size) {
                return full;
            }
            auto [it, inserted] = prefixes.try_emplace(bytes, full);
            if (inserted) {
                it->second.size = bytes;
            }
            return it->second;
        }
    };
    struct NamedPlans {
        struct Shape {
            ResourceDesc desc;
            auto fields() const {
                const auto& d = desc;
                return std::tie(d.dimension, d.alignment, d.width, d.height, d.depth, d.mips,
                                d.format, d.samples, d.quality, d.layout, d.flags);
            }
            bool operator<(const Shape& other) const {
                return fields() < other.fields();
            }
        };
        std::map<Shape, TexturePlan> plans;
        TexturePlan& forResource(const ResourceDesc& desc) {
            return plans[Shape{desc}];
        }
    };
    struct SubmissionResources {
        NamedPlans textures;
        uint64_t serial = 0;
    };
    struct Encoder {
        GraphicsDevice& device;
        id<MTLCommandBuffer> command;
        GuestRecording::Pending graph{};
        EncoderOrder order{device.backend_.residencySets() ? device.metal_ : nil};
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLComputeCommandEncoder> activeCompute = nil;
        std::string pipelineLabels{};
        bool computeImages = false;
        struct ComputePolicy {
            static bool on(const char* key) {
                auto flag = std::getenv(key);
                return !flag || std::string_view(flag) != "0";
            }
            bool concurrent = on("MARTINI_CONCURRENT_COMPUTE");
            bool batchGates = on("MARTINI_COMPUTE_BATCH_GATES");
            bool gridWriter = ProbeRound::enabled("MARTINI_COMPUTE_GRID_WRITER");
            bool bufferBarriers = concurrent && on("MARTINI_COMPUTE_BUFFER_BARRIERS");
            static std::string_view narrow() {
                auto flag = std::getenv("MARTINI_COMPUTE_NARROW_BARRIERS");
                return flag ? std::string_view(flag) : std::string_view{};
            }
            std::string_view mode = narrow();
            std::string_view grids = std::getenv("MARTINI_COMPUTE_GRID_BATCH") ?: "0";
            bool verifyGrids = grids == "verify";
            bool batchGrids = batchGates && (verifyGrids || grids == "1");
        };
        static const ComputePolicy& computePolicy() {
            static const ComputePolicy p;
            return p;
        }
        struct HeldCompute {
            static bool enabled() {
                static const auto* flag = std::getenv("MARTINI_ENCODE_DEDUP");
                return flag && std::string_view(flag) == "1";
            }
            std::optional<std::array<uint32_t, 128>> roots;
            std::set<std::pair<uintptr_t, NSUInteger>> used;
            bool changed(const std::array<uint32_t, 128>& values) {
                if (!enabled()) {
                    return true;
                }
                if (roots == values) {
                    return false;
                }
                roots = values;
                return true;
            }
            void declare(id<MTLComputeCommandEncoder> enc, const auto& resources,
                         MTLResourceUsage usage) {
                if (!enabled()) {
                    [enc useResources:resources.data() count:resources.size() usage:usage];
                    return;
                }
                for (auto resource : resources) {
                    auto key = reinterpret_cast<uintptr_t>((__bridge void*)resource);
                    if (used.emplace(key, usage).second) {
                        [enc useResource:resource usage:usage];
                    }
                }
            }
        } heldCompute{};
        size_t narrowCandidates = 0;
        void computeBarrier(bool bufferOnly) {
            const auto& policy = computePolicy();
            if (!policy.batchGates && !policy.concurrent) {
                return;
            }
            if (bufferOnly && policy.mode == "verify") {
                ++narrowCandidates;
            }
            auto scope = bufferOnly && policy.mode == "1"
                             ? MTLBarrierScopeBuffers
                             : MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
            if (profile.sink) {
                auto t = now();
                profile.sink->detail(Activity::barrier, profile.frame, profile.sequence, t, t, 0,
                                     scope);
            }
            [activeCompute memoryBarrierWithScope:scope];
        }
        id<MTLComputeCommandEncoder> computeEncoder(bool images) {
            endBlit();
            if (activeCompute) {
                computeBarrier(!computeImages && !images);
            } else {
                order.barrier();
                auto dispatch =
                    computePolicy().concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
                activeCompute =
                    samples
                        ? [command computeCommandEncoderWithDescriptor:samples->compute(dispatch)]
                        : [command computeCommandEncoderWithDispatchType:dispatch];
                if (!activeCompute) {
                    throw shader::Error("compute encoder");
                }
                order.wait(activeCompute);
            }
            computeImages |= images;
            return activeCompute;
        }
        // An encoder may hold multiple payloads. Its last pipeline alone
        // does not identify a faulting shader. Report the full guest range.
        struct ComputeRange {
            size_t first = 0, last = 0;
            ShaderRef start{}, end{};
            void record(size_t pass, const ShaderRef& stage) {
                if (!start) {
                    first = pass;
                    start = stage;
                }
                last = pass;
                end = stage;
            }
            NSString* label() const {
                if (!start) {
                    return @"indirect argument checks";
                }
                return [NSString stringWithFormat:@"compute ops=%zu...%zu shaders=%s...%s", first,
                                                  last, start->hash.c_str(), end->hash.c_str()];
            }
        } computeRange{};
        void endCompute() {
            if (activeCompute) {
                if (encoderStatus()) {
                    activeCompute.label = computeRange.label();
                    computeRange = {};
                }
                grids.clear();
                order.finish(activeCompute);
                activeCompute = nil;
                heldCompute = {};
                computeImages = false;
            }
        }
        void endBlit() {
            if (blit) {
                order.finish(blit);
                blit = nil;
                order.barrier();
            }
        }
        void beginBlit() {
            finishMeshes();
            endCompute();
            order.barrier();
            blit = samples ? [command blitCommandEncoderWithDescriptor:samples->blit()]
                           : [command blitCommandEncoder];
            if (blit) {
                order.wait(blit);
            }
        }
        void end() {
            finishMeshes();
            endCompute();
            endBlit();
        }
        // A command sees the newest physical plane. Defer marking a shader
        // write until it was actually encoded; rejected bindings and deferred
        // pipelines leave the last writer intact.
        id<MTLBuffer> twinScratch = nil;
        using TwinWrite = std::pair<std::shared_ptr<DepthTwin>, DepthTwin::Side>;
        std::vector<TwinWrite> twinWrites{};
        void publishWrite(const std::shared_ptr<Object>& obj, bool dispatch) {
            auto& data = obj->data();
            if (!dispatch || writtenBeforeSync() || !data.address) {
                return gpuWritten(data);
            }
            std::scoped_lock lock(data.lock);
            auto& writes = device.dispatchWrites_;
            auto last = writes.find(obj.get());
            const bool consecutive = last != writes.end() && last->second.matches(data) &&
                                     last->second.owner.lock() == obj;
            const bool pending = !data.gpuOwned || consecutive;
            gpuWrittenLocked(data, false);
            if (pending && data.probe.loaded && data.texture) {
                writes[obj.get()] = {obj, data.writeSerial,
                                     std::bit_cast<uint64_t>(data.texture.gpuResourceID)};
            }
        }
        void publishTwins(bool dispatch = false) {
            for (auto& [key, owner] : boundWrites) {
                if (auto obj = owner.lock()) {
                    publishWrite(obj, dispatch);
                    if (backEnabled(obj->data().resource)) {
                        textureWrites[key] = owner;
                    }
                }
            }
            boundWrites.clear();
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
            retainTexture(data.twinBytes);
            if (twin.needsCopy(side)) {
                if (!blit) {
                    beginBlit();
                }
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
        // native/host.rs::table_declared_count and table_check_count. Both
        // geometry and pixel stages can extend the same resource table.
        static unsigned tableDeclared(const shader::MetalProgram& program, unsigned slot) {
            unsigned count = 0;
            auto visit = [&](const shader::BufferBinding& b) {
                if (!b.heap && !b.direct && !b.vertex && !b.attribute && b.slot == slot) {
                    count = std::max(count, b.offset / 32 + 1);
                }
            };
            for (const auto& b : program.buffers) {
                visit(b);
            }
            for (const auto& b : program.querySources) {
                visit(b);
            }
            for (const auto& image : program.images) {
                visit(image.origin);
            }
            return count;
        }
        static unsigned tableCheckCount(const shader::MetalProgram& program, unsigned slot,
                                        const shader::MetalProgram* pixel = nullptr,
                                        unsigned floor = 16) {
            return std::max(
                {floor, tableDeclared(program, slot), pixel ? tableDeclared(*pixel, slot) : 0u});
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
            CpuProfile::Scope timed(profile, CpuProfile::images);
            boundDepth = pixel && bindings.raster->depth.resource
                             ? &bindings.raster->depth.resource->data()
                             : nullptr;
            auto* heap = bindings.heaps[0].get();
            if (!heap) {
                return;
            }
            auto& cache = twinHeaps[heap];
            auto& h = heap->data();
            auto& args = bindings.stage->args;
            std::vector<TwinRange> ranges;
            for (unsigned slot = 0; slot < args.size(); ++slot) {
                auto offset = args[slot].address - h.address;
                if (!args[slot].table || offset % 32 || offset / 32 >= h.descriptors.count) {
                    continue;
                }
                auto first = uint32_t(offset / 32);
                auto count = tableCheckCount(program, slot, pixel);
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
            retainTexture(data.textureBytes);
            if (data.twin) {
                synchronize(data, data.twin->primary, writes);
            }
        }
        bool encode(const BufferFill& fill) {
            auto dest = fill.dest ? resourceSlice(fill.dest->data(), fill.offset, fill.length)
                                  : mapped({fill.offset, uint32_t(fill.length), 0});
            if (!dest.buffer) {
                return false;
            }
            if (!blit) {
                beginBlit();
            }
            if (!blit) {
                return false;
            }
            if (device.backend_.tracesFills()) {
                auto address = reinterpret_cast<uint64_t>(dest.buffer.contents) + dest.offset;
                device.backend_.noteFill(address, std::format("{:#x} {} bytes of {:#x}", address,
                                                              fill.length, fill.byte));
                device.backend_.encodedFill(command, address);
            }
            QueueDependencies::noteWrite(command, ListPiece::address(fill.dest, fill.offset),
                                         fill.length, fill.byte);
            if (graph) {
                graph->buffer(0, dest, fill.length);
            }
            MetalQueue::oweFill(command, dest.buffer, dest.offset, fill.length, fill.byte);
            [blit fillBuffer:dest.buffer
                       range:NSMakeRange(dest.offset, fill.length)
                       value:fill.byte];
            return true;
        }
        bool encode(const BufferCopy& copy) {
            auto src = resourceSlice(copy.source->data(), copy.from, copy.bytes);
            auto dst = resourceSlice(copy.dest->data(), copy.to, copy.bytes);
            return copyBytes(src, dst, copy.bytes, ListPiece::address(copy.dest, copy.to));
        }
        bool encode(const MemoryCopy& copy) {
            end();
            try {
                auto src = mapped({copy.source, copy.bytes, 0});
                auto dst = mapped({copy.dest, copy.bytes, 0});
                bool ok = copyBytes(src, dst, copy.bytes, copy.dest);
                end();
                return ok;
            } catch (const shader::Error& e) {
                if (graph) {
                    graph->refuse(e.what());
                }
                std::fprintf(stderr, "Metal raw copy: %s\n", e.what());
                return false;
            }
        }
        MetalFXTemporal::Upload cameraUpload{};
        bool copyBytes(BufferSlice src, BufferSlice dst, uint64_t bytes, uint64_t address) {
            if (!src.buffer || !dst.buffer) {
                return false;
            }
            if (!blit) {
                beginBlit();
            }
            if (!blit) {
                return false;
            }
            if (graph) {
                graph->buffer(0, src, bytes);
                graph->buffer(1, dst, bytes);
            }
            if (device.metalFXTemporal_ && bytes == 208) {
                cameraUpload.source = {src.buffer, src.offset, bytes};
                cameraUpload.dest = {dst.buffer, dst.offset, bytes};
            }
            QueueDependencies::noteWrite(command, address, bytes);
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
        static std::optional<CopySpan> transferSpan(const CopyEndpoint& point,
                                                    std::array<uint32_t, 3> area) {
            auto footprint = point.footprint;
            if (pixelFormat(footprint.format) == MTLPixelFormatDepth32Float_Stencil8) {
                footprint.format = 39;
            }
            auto span = footprint.span(point.origin, area);
            if (!span || !validRange(point.resource->data(), footprint.offset, span->end)) {
                return {};
            }
            return CopySpan{footprint.offset + span->begin, footprint.offset + span->end};
        }
        struct TransferRows : BufferSlice {
            size_t row = 0, image = 0;
            CopySpan range{};
        };
        // gfx.rs::fits_buffer_transfer. Validate the guest footprint before
        // converting it to the physical texture's dimensions and pitches.
        TransferRows transfer(const CopyEndpoint& p, MTLSize size, id<MTLTexture> tex,
                              MTLSize region) {
            auto span = transferSpan(
                p, {uint32_t(size.width), uint32_t(size.height), uint32_t(size.depth)});
            if (!span) {
                return {};
            }
            auto length = span->end - span->begin;
            auto bytes = resourceSlice(p.resource->data(), span->begin, length);
            if (graph) {
                graph->transfer(bytes, length);
            }
            if (!bytes.buffer || bytes.offset > bytes.buffer.length ||
                length > bytes.buffer.length - bytes.offset) {
                return {};
            }
            auto format = tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8
                              ? Element{4}
                              : textureBlock(tex.pixelFormat);
            size_t row = p.footprint.rowPitch, image = p.imagePitch();
            if (!transferNeed(format, {region.width, region.height, region.depth}, row, image,
                              length) ||
                bytes.offset % format.bytes || row % format.bytes) {
                return {};
            }
            if (tex.textureType == MTLTextureType1D || tex.textureType == MTLTextureType1DArray) {
                return {bytes, 0, 0, *span};
            }
            return {bytes, row, region.depth > 1 || tex.textureType == MTLTextureType3D ? image : 0,
                    *span};
        }
        id<MTLTexture> select(const CopyEndpoint& point, bool preserve, bool writes = false) {
            auto& data = point.resource->data();
            auto tex = device.texture(data, targetStorageFormat(data.resource));
            if (tex && preserve) {
                initializeTexture(data, tex);
            }
            if (graph) {
                graph->copyTexture(writes, tex, point);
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
            auto dst = select(d, partialWrite(d, size), true);
            if (!d.fits(dst, size)) {
                return false;
            }
            auto src = transfer(s, from, dst, size);
            if (!src.buffer) {
                return false;
            }
            [blit copyFromBuffer:src.buffer
                       sourceOffset:src.offset
                  sourceBytesPerRow:src.row
                sourceBytesPerImage:src.image
                         sourceSize:size
                          toTexture:dst
                   destinationSlice:d.slice
                   destinationLevel:d.level
                  destinationOrigin:origin(d)
                            options:depthPlane(dst)];
            gpuWritten(d.resource->data());
            return true;
        }
        bool readback(const CopyEndpoint& s, const CopyEndpoint& d, MTLSize size, MTLSize to) {
            auto src = select(s, true);
            if (!s.fits(src, size)) {
                return false;
            }
            auto dst = transfer(d, to, src, size);
            if (!dst.buffer) {
                return false;
            }
            [blit copyFromTexture:src
                             sourceSlice:s.slice
                             sourceLevel:s.level
                            sourceOrigin:origin(s)
                              sourceSize:size
                                toBuffer:dst.buffer
                       destinationOffset:dst.offset
                  destinationBytesPerRow:dst.row
                destinationBytesPerImage:dst.image
                                 options:depthPlane(src)];
            auto at = ListPiece::address(d.resource, dst.range.begin);
            auto length = dst.range.end - dst.range.begin;
            QueueDependencies::noteWrite(command, at, length);
            while (length) {
                auto chunk = uint32_t(std::min<uint64_t>(length, UINT32_MAX));
                bufferWrites.push_back({at, chunk});
                at += chunk;
                length -= chunk;
            }
            return true;
        }
        bool encode(const TextureCopy& action) {
            boundWrites.clear();
            twinWrites.clear();
            try {
                if (!transferTexture(action)) {
                    return false;
                }
                publishTwins();
                return true;
            } catch (const shader::Error& e) {
                if (graph) {
                    graph->refuse(e.what());
                }
                if (device.host_.diagnostic()) {
                    std::fprintf(stderr, "Metal texture transfer: %s\n", e.what());
                }
                return false;
            }
        }
        bool transferTexture(TextureCopy action) {
            auto& s = action.source;
            auto& d = action.dest;
            if (!s.buffer) {
                s.resource = textureOwner(s.resource);
            }
            if (!d.buffer) {
                d.resource = textureOwner(d.resource);
            }
            auto size = MTLSizeMake(action.area[0], action.area[1], action.area[2]);
            auto& area = action.destinationArea;
            auto converted = MTLSizeMake(area[0], area[1], area[2]);
            if (!blit) {
                beginBlit();
            }
            if (!blit) {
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
            gpuWritten(d.resource->data());
            return true;
        }
        struct Pass {
            // Resolve the live views for every draw, but materialize Metal's
            // descriptor only when a serial or parallel pass actually opens.
            std::array<id<MTLTexture>, 8> colors{};
            id<MTLTexture> depth = nil;
            RenderVariant key;
            NSUInteger width = NSUIntegerMax, height = NSUIntegerMax, layers = 1;
            void add(const Attachment& target, id<MTLTexture> tex) {
                if (!tex || !target.count || (layers > 1 && layers != target.count)) {
                    throw shader::Error("invalid raster target");
                }
                layers = target.count;
                width = std::min(width, tex.width);
                height = std::min(height, tex.height);
                key.samples = tex.sampleCount;
            }
            bool operator==(const Pass&) const = default;
            MTLRenderPassDescriptor* descriptor() const {
                auto* desc = [MTLRenderPassDescriptor renderPassDescriptor];
                desc.renderTargetArrayLength = layers;
                auto attach = [](MTLRenderPassAttachmentDescriptor* slot, id<MTLTexture> tex) {
                    slot.texture = tex;
                    slot.loadAction = MTLLoadActionLoad;
                    slot.storeAction = MTLStoreActionStore;
                };
                bool attached = false;
                for (unsigned i = 0; i < colors.size(); ++i) {
                    if (colors[i]) {
                        attach(desc.colorAttachments[i], colors[i]);
                        attached = true;
                    }
                }
                if (depth) {
                    attach(desc.depthAttachment, depth);
                    if (key.stencil != MTLPixelFormatInvalid) {
                        attach(desc.stencilAttachment, depth);
                    }
                } else if (!attached) {
                    desc.renderTargetWidth = width;
                    desc.renderTargetHeight = height;
                    desc.defaultRasterSampleCount = key.samples;
                }
                return desc;
            }
            // parallel_submit.rs::prepare_render_pass_desc: the light masks are
            // UAVs. With no attachments the viewport defines the raster extent.
            bool targetless(const ShaderWork& work, id<MTLDevice> metal) {
                auto& settings = work.pipeline->data().program->settings;
                if (work.kind == ShaderWork::mesh || settings.colorCount || settings.depthFormat) {
                    throw shader::Error("raster without targets");
                }
                if (work.bindings.raster->viewports.empty()) {
                    return false;
                }
                auto& v = work.bindings.raster->viewports.front();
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
        };
        bool targets(const ShaderWork& work, Pass& p) {
            auto& b = work.bindings;
            p.key.rectangle = b.raster->topology == 17;
            for (unsigned i = 0; i < 8; i++) {
                auto& a = b.raster->colors[i];
                if (!a.resource) {
                    continue;
                }
                auto tex = device.target(a);
                usePrimary(a.resource->data(), true);
                p.add(a, tex);
                p.colors[i] = tex;
                p.key.colors[i] = tex.pixelFormat;
            }
            auto& depth = b.raster->depth;
            if (depth.resource) {
                auto tex = device.target(depth);
                usePrimary(depth.resource->data(), true);
                p.add(depth, tex);
                p.depth = tex;
                p.key.depth = tex.pixelFormat;
                if (tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
                    p.key.stencil = tex.pixelFormat;
                }
            }
            return p.width != NSUIntegerMax || p.targetless(work, device.metal_);
        }
        // State that is not a resource. Absent when the scissor is empty.
        struct RasterState {
            MTLViewport viewport;
            MTLScissorRect scissor;
            std::array<float, 4> factor;
            uint32_t stencil;
            void bind(id<MTLRenderCommandEncoder> enc, bool resetScissor = true) const {
                [enc setViewport:viewport];
                if (resetScissor) {
                    [enc setScissorRect:scissor];
                }
                [enc setBlendColorRed:factor[0] green:factor[1] blue:factor[2] alpha:factor[3]];
                [enc setStencilReferenceValue:stencil];
            }
        };
        static std::optional<RasterState> rasterState(const Bindings& b, const Pass& p) {
            if (b.raster->viewports.size() != 1 || b.raster->scissors.size() > 1) {
                throw shader::Error("viewport count");
            }
            RasterState state{};
            auto& v = b.raster->viewports[0];
            state.viewport = {v[0], v[1], v[2], v[3], v[4], v[5]};
            // An earlier draw of the same pass may have left a smaller one.
            state.scissor = {0, 0, p.width, p.height};
            if (!b.raster->scissors.empty()) {
                auto r = b.raster->scissors[0];
                auto x = std::max(0, r.left), y = std::max(0, r.top);
                auto endX = std::min(int(p.width), r.right),
                     endY = std::min(int(p.height), r.bottom);
                if (endX <= x || endY <= y) {
                    return {};
                }
                state.scissor = {NSUInteger(x), NSUInteger(y), NSUInteger(endX - x),
                                 NSUInteger(endY - y)};
            }
            std::copy_n(b.raster->factor.begin(), 4, state.factor.begin());
            state.stencil = b.raster->stencil;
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
        static ResolvedBuffer inlineBuffer(const DescriptorViews::Words& d, uint64_t at,
                                           const shader::BufferBinding& binding) {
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
                    "unrecognized buffer descriptor offset={} format={} type={} stride={} "
                    "address={:#x} heap={} root={} words={:08x},{:08x},{:08x},{:08x}",
                    binding.offset, d[3] >> 12 & 127, d[3] >> 28, stride, at, binding.heap,
                    binding.slot, d[0], d[1], d[2], d[3]));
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
            if (!outside && view.address <= UINT64_MAX - at &&
                device.readDescriptor(view.address + at, word)) {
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
        uint32_t descriptorValue(const Bindings& bindings, const shader::MetalProgram& program,
                                 const shader::DescriptorPath& expression,
                                 Prefetch* prefetch = nullptr) {
            uint32_t initial = prefetch ? prefetch->counter : 0;
            if (!prefetch && expression.user < 128) {
                initial = inlineValues(bindings, program)[expression.user];
            }
            auto readWord = [&](unsigned source, unsigned at) {
                auto& input = program.buffers.at(source);
                auto view = resolveBuffer(bindings, program, input);
                return indexWord(view, input, source, at, prefetch);
            };
            return expression.evaluate(initial, readWord);
        }
        uint32_t descriptorOffset(const Bindings& bindings, const shader::MetalProgram& program,
                                  const auto& index, Prefetch* prefetch = nullptr) {
            return index.offset + descriptorValue(bindings, program, index.index, prefetch);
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
        uint64_t bindingAddress(const Bindings& bindings, const shader::MetalProgram& program,
                                const shader::BufferBinding& binding) {
            auto& root = *bindings.stage;
            if (binding.heap) {
                return heapEntry(bindings, false, descriptorOffset(bindings, program, binding));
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
        std::map<uint64_t, ViewRecord> mirroredRecords{};
        // Acquire once after the queue waits. Every root, heap and copy in this
        // segment uses that address space; a later segment takes a fresh lease.
        std::shared_ptr<const MappingSnapshot> poolMaps{};
        // A command already pins every mapped physical run. Reuse its last
        // descriptor run, never the contents: guest ring slots can be rewritten.
        const Host::GpuMapping* descriptorRun = nullptr;
        const Host::GpuMapping* descriptorMapping(uint64_t at, size_t bytes) {
            auto& run = descriptorRun;
            if (!run || at - run->address >= run->size) {
                run = poolMaps->find(at);
            }
            if (run && bytes <= run->size - (at - run->address) &&
                poolMaps->generation == device.host_.gpuMappingGeneration()) {
                return run;
            }
            return nullptr;
        }
        template <class T> bool readSlot(uint64_t at, T& record) {
            ++heapTimes.reads;
            if (auto* run = descriptorMapping(at, sizeof(T))) {
                std::memcpy(&record, run->backing.get() + (at - run->address), sizeof(T));
                std::atomic_thread_fence(std::memory_order_acquire);
                if (poolMaps->generation == device.host_.gpuMappingGeneration()) {
                    ++heapTimes.live;
                    return true;
                }
            }
            return device.readDescriptor(at, record);
        }
        DescriptorViews::DecodeCache decoded{};
        std::deque<SlotView> substitutions{};
        const SlotView* entryView(uint64_t at, const DescriptorViews::Words* words = nullptr) {
            ViewRecord record{};
            if (words) {
                std::copy_n(words->begin(), record.size(), record.begin());
            } else if (!readSlot(at, record)) {
                record = {};
            }
            auto view = device.views_.decode(record, decoded);
            if (keepPlacedSrv()) {
                std::scoped_lock guard(device.lock_);
                if (view) {
                    auto shown = *view;
                    device.mirrorPlaced(at, shown);
                    if (shown != *view) {
                        view = &substitutions.emplace_back(shown);
                    }
                } else {
                    device.shownSlots_.erase(at);
                }
            }
            if (view && (device.tracePasses_ || device.flow_)) {
                mirroredRecords[at] = record;
            }
            return view;
        }
        using PoolRange = Host::GpuMapping;
        // The size of one physical run. Only untracked host regions and
        // ordinary Metal buffers are bounded by that run alone.
        uint64_t hostExtent(uint64_t address) {
            if (auto buffer = device.findBuffer(address, 1)) {
                return buffer.length - (address - reinterpret_cast<uint64_t>(buffer.contents));
            }
            auto region = nextRegion(address);
            if (!region.readable || region.base > address || region.end <= address) {
                return 0;
            }
            return region.end - address;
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
            bool constant = root.args[slot].constantBuffer;
            // Roots name guest virtual addresses. A physical discontinuity is
            // not the end of a raw view: only a hole or the Metal limit is.
            uint64_t limit = std::min<uint64_t>(device.metal_.maxBufferLength, UINT32_MAX);
            limit -= address % guestPage;
            if (constant) {
                limit = std::min<uint64_t>(limit, 65536);
            } else if (auto* mapping = poolMaps->find(address)) {
                auto linear = mapping->size - (address - mapping->address);
                limit = std::min(limit, std::max(linear, spanLimit - address % guestPage));
            }
            auto size = mappedPrefix({address, uint32_t(limit)});
            if (!size) {
                return {0, 0, 0};
            }
            return {address, uint32_t(size), 0, constant ? 0x2403cu : 0u};
        }
        ResolvedBuffer resolveBuffer(const Bindings& bindings, const shader::MetalProgram& program,
                                     const shader::BufferBinding& binding) {
            if (binding.direct) {
                return directBuffer(*bindings.stage, binding.slot);
            }
            auto at = bindingAddress(bindings, program, binding);
            // Decode inline bytes and heap tags from one snapshot. A 12-byte
            // heap tag can still be valid at the very end of a mapping.
            DescriptorViews::Words words{};
            bool complete = readSlot(at, words);
            if (auto v = entryView(at, complete ? &words : nullptr)) {
                return heapBuffer(*v);
            }
            if (!complete) {
                throw shader::Error("unmapped buffer descriptor");
            }
            return inlineBuffer(words, at, binding);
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
                               const shader::BufferBinding& binding) {
            if (binding.vertex) {
                if (binding.offset % 16 || binding.offset / 16 >= b.raster->vertex.size()) {
                    throw shader::Error("invalid vertex slot");
                }
                return b.raster->vertex[binding.offset / 16];
            }
            return resolveBuffer(b, program, binding);
        }
        using AliasKey = UploadKey;
        std::map<AliasKey, id<MTLBuffer>> aliases{};
        std::map<UploadKey, RegisteredUpload> pinnedUploads{};
        std::map<AliasKey, PoolSpan> poolSpans{};
        std::map<AliasKey, MetalBackend::Buffer> poolWraps{};
        std::vector<MetalBackend::Buffer> retainedWraps{};
        // Different guest VAs can point to the same physical pool. Both the
        // global address table and the direct bindings use the same Metal ID.
        MetalBackend::Buffer poolWrap(uint8_t* source, size_t bytes,
                                      const std::shared_ptr<uint8_t>& owner,
                                      bool allowSuffix = false) {
            auto at = uintptr_t(source);
            if (auto hit = poolWraps.find({at, bytes}); hit != poolWraps.end()) {
                return hit->second;
            }
            auto buffer = poolMaps->registration(device.backend_, at, bytes, owner);
            if (!buffer) {
                buffer = device.backend_.wrap(source, bytes, owner, allowSuffix);
            }
            if (buffer &&
                poolWraps.emplace(AliasKey{buffer->base, buffer->length}, buffer).second) {
                retainedWraps.push_back(buffer);
            }
            return buffer;
        }
        // A no-copy registration pins its physical owner. A contained slice
        // of a live registration needs neither a new buffer nor a new GPU ID.
        // Use the nearest predecessor only; nested misses take the exact path.
        PoolSpan poolSlice(uint8_t* source, size_t bytes, const std::shared_ptr<uint8_t>& owner,
                           bool allowSuffix = false) {
            auto at = reinterpret_cast<uint64_t>(source);
            auto after = poolWraps.upper_bound({at, SIZE_MAX});
            if (after != poolWraps.begin()) {
                const auto& buffer = std::prev(after)->second;
                auto bias = at - buffer->base;
                if (bias <= buffer->length && bytes <= buffer->length - bias) {
                    return {buffer, bias};
                }
            }
            auto buffer = poolWrap(source, bytes, owner, allowSuffix);
            return {buffer, buffer ? at - buffer->base : 0};
        }
        static constexpr uint64_t spanLimit = 1ULL << 30;
        static bool readableRange(uint64_t start, uint64_t size) {
            if (!start || size > UINT64_MAX - start) {
                return false;
            }
            auto end = start + size;
            while (start < end) {
                auto region = nextRegion(start);
                if (!region.readable || region.base > start || region.end <= start) {
                    return false;
                }
                start = region.end;
            }
            return true;
        }
        static constexpr uint64_t hostPage = 1u << 14;
        static bool oneRegion(uint64_t base, uint64_t bytes) {
            auto region = nextRegion(base);
            return region.readable && region.base <= base && region.end >= base + bytes;
        }
        // Only direct slices can take an interior offset. Keep grouped heap
        // runs exact: their cached layouts are relative to the original base.
        std::optional<RegisteredUpload> directUpload(UploadKey& key, SplitUpload* split) {
            auto [base, bytes] = key;
            auto covers = [&](UploadKey range, const RegisteredUpload& pin) {
                auto [first, size] = range;
                return bytes <= size && base - first <= size - bytes && !pin.current.expired();
            };
            auto local = pinnedUploads.upper_bound({base, SIZE_MAX});
            if (local != pinnedUploads.begin()) {
                const auto& [range, pin] = *std::prev(local);
                if (covers(range, pin)) {
                    key = range;
                    return pin;
                }
            }
            auto& cache = device.uploadCache_;
            {
                std::scoped_lock guard(cache.lock);
                auto after = cache.index.upper_bound({base, SIZE_MAX});
                if (after != cache.index.begin()) {
                    auto it = std::prev(after)->second;
                    if (covers(it->key, it->upload)) {
                        ++heapTimes.uploadHits;
                        cache.recent.splice(cache.recent.begin(), cache.recent, it);
                        key = it->key;
                        return it->upload;
                    }
                }
            }
            // Widen only within one guest page. UploadPin rejects holes,
            // mixed ownership and physical mappings. Retry the original
            // interval if any part of the wider pin is unavailable.
            UploadKey chunk{base & ~(guestPage - 1), guestPage};
            if (bytes < guestPage && base - chunk.first <= guestPage - bytes &&
                chunk.first <= UINT64_MAX - guestPage &&
                guestPage <= device.metal_.maxBufferLength &&
                !device.overlapsBuffer(chunk.first, chunk.first + guestPage)) {
                auto pin = device.registeredUpload(chunk, heapTimes);
                if (pin && pin->buffer) {
                    key = chunk;
                    return pin;
                }
            }
            return device.registeredUpload(key, heapTimes, false, split);
        }
        BufferSlice hostAlias(uint64_t address, uint64_t length, bool singleRegion = false,
                              SplitUpload* split = nullptr) {
            constexpr uint64_t page = hostPage;
            if (!address || !length || length > UINT64_MAX - address ||
                address + length > UINT64_MAX - (page - 1)) {
                return {};
            }
            uint64_t extra = address % page;
            uint64_t bytes = (length + extra + page - 1) & ~(page - 1);
            auto base = address - extra;
            if (bytes > device.metal_.maxBufferLength) {
                return {};
            }
            UploadKey key{base, bytes};
            if (auto it = pinnedUploads.find(key);
                it != pinnedUploads.end() && !it->second.current.expired()) {
                return {it->second.buffer, extra};
            }
            static const bool chunks =
                cacheUploads(false) &&
                ProbeRound::enabled("MARTINI_UPLOAD_CHUNKS", shader::builderRuns());
            auto pinned = chunks && !singleRegion
                              ? directUpload(key, split)
                              : device.registeredUpload(key, heapTimes, singleRegion, split);
            if (pinned) {
                if (!pinned->buffer) {
                    return {};
                }
                // The cache may evict or replace this entry during encoding.
                // Every command independently retains each version it uses.
                retainIndirect();
                [indirectResources addObject:pinned->buffer];
                aliases.erase({base, bytes});
                pinnedUploads.insert_or_assign(key, *pinned);
                return {pinned->buffer, address - key.first};
            }
            auto& alias = aliases[key];
            if (!alias && (singleRegion ? oneRegion(base, bytes) : readableRange(base, bytes))) {
                alias = device.backend_.alias(reinterpret_cast<void*>(base), bytes);
            }
            return {alias, extra};
        }
        // A pool-backed buffer keeps the physical backing, independent of
        // changes to the guest virtual mapping before the command retires.
        BufferSlice linearPool(const PoolRange& mapping, uint64_t at, uint64_t length) {
            auto limit =
                std::min<uint64_t>(1ULL << 31, device.metal_.maxBufferLength) & ~(guestPage - 1);
            if (!limit || length > limit) {
                return {};
            }
            auto start = at - mapping.address;
            auto offset = start & ~(guestPage - 1);
            auto bytes = (start - offset + length + guestPage - 1) & ~(guestPage - 1);
            if (bytes > limit || offset > mapping.size || bytes > mapping.size - offset) {
                return {};
            }
            auto* source = mapping.backing.get() + offset;
            return poolSlice(source, bytes, mapping.backing, true).slice(start - offset);
        }
        BufferSlice stitchedPool(uint64_t at, uint64_t length) {
            auto start = at & ~(guestPage - 1);
            auto offset = at - start;
            auto size = (offset + length + guestPage - 1) & ~(guestPage - 1);
            if (size > spanLimit || size > UINT64_MAX - start ||
                size > device.metal_.maxBufferLength) {
                return {};
            }
            auto& span = poolSpans[{start, size}];
            if (!span) {
                auto gather = [&] { return spanPieces(start, start + size); };
                static const bool reuse = !std::getenv("MARTINI_NO_STITCH_CACHE");
                if (reuse) {
                    span = poolMaps->stitch(device.backend_, start, size, gather);
                } else if (auto pieces = gather(); !pieces.empty()) {
                    span.allocation = device.backend_.stitch(size, pieces);
                }
            }
            return span.slice(offset);
        }
        std::vector<MetalBackend::Piece> spanPieces(uint64_t first, uint64_t end) {
            const auto& maps = poolMaps->ranges;
            auto it = std::ranges::upper_bound(maps, first, {}, &PoolRange::address);
            if (it == maps.begin()) {
                return {};
            }
            std::vector<MetalBackend::Piece> pieces;
            for (--it; it != maps.end() && it->address < end; ++it) {
                auto start = std::max(it->address, first);
                auto delta = start - it->address;
                if (delta >= it->size) {
                    return {};
                }
                auto length = std::min(it->size - delta, end - start);
                if (((start - first) | length) & (guestPage - 1)) {
                    return {};
                }
                pieces.push_back({start - first, it->backing.get() + delta, length});
            }
            return pieces;
        }
        BufferSlice resolvePool(uint64_t address, uint64_t length) {
            auto base = address & ~(guestPage - 1);
            auto bytes = (address - base + length + guestPage - 1) & ~(guestPage - 1);
            if (bytes > device.metal_.maxBufferLength || bytes > UINT64_MAX - base) {
                return {};
            }
            auto it = poolSpans.find({base, bytes});
            if (it != poolSpans.end() && it->second) {
                return it->second.slice(address - base);
            }
            auto backing = poolMaps->linearBacking(base, bytes);
            if (!backing) {
                return {};
            }
            auto span = poolSlice(backing.get(), bytes, backing);
            if (span) {
                poolSpans[{base, bytes}] = span;
            }
            return span.slice(address - base);
        }
        BufferSlice resolveBytes(uint64_t address, uint64_t length, SplitUpload* split = nullptr) {
            if (!address || !length || length > device.metal_.maxBufferLength ||
                address > UINT64_MAX - length) {
                return {};
            }
            if (auto linear = resolvePool(address, length); linear.buffer) {
                return linear;
            }
            if (auto buffer = device.findBuffer(address, length)) {
                return {buffer, address - reinterpret_cast<uint64_t>(buffer.contents)};
            }
            if (poolMaps->find(address)) {
                return stitchedPool(address, length);
            }
            return hostAlias(address, length, false, split);
        }
        BufferSlice resolveView(BufferView view) {
            return resolveBytes(view.address, view.size);
        }
        BufferSlice resourceSlice(Payload& data, uint64_t offset, uint64_t bytes) {
            if (offset > data.resource.width || bytes > data.resource.width - offset ||
                offset > UINT64_MAX - data.address) {
                return {};
            }
            if (!data.buffer) {
                return resolveBytes(data.address + offset, bytes);
            }
            auto length = data.buffer.length;
            if (data.bufferOffset > length || offset > length - data.bufferOffset ||
                bytes > length - data.bufferOffset - offset) {
                return {};
            }
            return {data.buffer, data.bufferOffset + offset};
        }
        // A vertex, index or constant view can declare a longer span than the part
        // mapped by this draw. Stop at the first hole, even if a later tile
        // is live. Ordinary SRVs retain the zero-filled sparse span behavior.
        uint32_t mappedPrefix(const BufferView& view) {
            if (!view.address || !view.size || view.address > UINT64_MAX - view.size) {
                return 0;
            }
            auto* mapping = poolMaps->find(view.address);
            if (!mapping) {
                return uint32_t(std::min<uint64_t>(view.size, hostExtent(view.address)));
            }
            auto covered = poolMaps->coveredUntil(*mapping) - view.address;
            return uint32_t(std::min<uint64_t>(covered, view.size));
        }
        BufferSlice indexSpan(BufferView view) {
            view.size = mappedPrefix(view);
            return mapped(view);
        }
        BufferSlice builderSlice(const BufferView& view) {
            const auto* mapping = poolMaps->find(view.address);
            if (!mapping || view.size <= mapping->size - (view.address - mapping->address)) {
                return {};
            }
            // All adjacent mappings have the same precomputed end. Clip the
            // registration to that run. Never share private pages across holes.
            auto limit = poolMaps->coveredUntil(*mapping);
            auto index =
                std::ranges::lower_bound(poolMaps->limits, limit) - poolMaps->limits.begin();
            constexpr uint64_t block = spanLimit / 8;
            auto base = view.address & ~(block - 1);
            auto start = std::max(base, poolMaps->ranges[index].address);
            auto end = base + std::min(limit - base, spanLimit + block);
            auto bytes = end - start;
            if (view.address >= end || view.size > end - view.address ||
                bytes > device.metal_.maxBufferLength || bytes > UINT32_MAX) {
                return {};
            }
            std::scoped_lock guard(poolMaps->lock);
            auto& window = poolMaps->builderWindow;
            if (!window.buffer || window.start != start || window.buffer->length != bytes) {
                auto pieces = spanPieces(start, end);
                if (std::ranges::fold_left(pieces, size_t{}, [](size_t sum, const auto& piece) {
                        return sum + piece.bytes;
                    }) != bytes) {
                    return {};
                }
                auto buffer = device.backend_.stitch(bytes, pieces);
                if (!buffer) {
                    return {};
                }
                window = {start, std::move(buffer)};
            }
            return {window.buffer->buffer, view.address - start};
        }
        BufferSlice shaderSlice(ResolvedBuffer& view, const ShaderWork* direct = nullptr,
                                SplitUpload* split = nullptr) {
            // Only the backing changes. The guest address and range still
            // bound every load, store and atomic in the translated shader.
            static const bool reuse = !std::getenv("MARTINI_NO_STITCH_CACHE");
            if (reuse && direct && view.size > spanLimit / 2 &&
                direct->pipeline->data().program->isBuilder()) {
                if (auto window = builderSlice(view); window.buffer) {
                    return window;
                }
            }
            auto slice = resolveBytes(view.address, view.size, split);
            if (slice.buffer) {
                return slice;
            }
            // Preserve a structure descriptor passed as raw words; its buffer
            // length was already zero. A missing physical view reads as null.
            if (view.size) {
                view = {0, 0, 0};
            }
            return {device.nullPage(), 0};
        }
        BufferSlice mapped(BufferView view) {
            auto slice = resolveView(view);
            if (!slice.buffer) {
                throw shader::Error("unmapped buffer view");
            }
            return slice;
        }
        static uint32_t tableBytes(const Bindings& bindings, const Argument& arg) {
            for (const auto& heap : bindings.heaps) {
                if (!arg.table || !heap) {
                    continue;
                }
                const auto& data = heap->data();
                auto bytes = arg.address - data.address;
                auto stride = increment(nullptr, data.descriptors.kind);
                if (stride && bytes < UINT32_MAX && bytes / stride < data.descriptors.count &&
                    !(bytes % 16)) {
                    return uint32_t(bytes);
                }
            }
            return UINT32_MAX;
        }
        static void inlineArgument(std::span<uint32_t> words, const Bindings& bindings,
                                   const Argument& arg, const shader::RootParameter& c) {
            if (c.type == 3) {
                words[0] = tableBytes(bindings, arg);
                return;
            }
            if (c.type == 1 && !arg.table) {
                words[0] = uint32_t(arg.address);
                words[1] = uint32_t(arg.address >> 32);
                return;
            }
            if (c.type != 0 || arg.table || arg.address) {
                throw shader::Error(std::format("invalid root constants slot={} words={} set={}",
                                                c.slot, c.words, arg.values.size()));
            }
            // host.rs::translated_args reads unset trailing dwords as zero.
            std::copy_n(arg.values.begin(), std::min(words.size(), arg.values.size()),
                        words.begin());
        }
        static RootWords rawRoots(const shader::MetalProgram& program, const RootWords& root) {
            RootWords words{};
            for (unsigned n : program.memoryInputs) {
                if (n + 1 >= words.size()) {
                    throw shader::Error("invalid memory input pair");
                }
                words[n] = root[n];
                words[n + 1] = root[n + 1];
            }
            return words;
        }
        static size_t registerCount(const shader::RootParameter& root) {
            switch (root.type) {
            case 3:
                return 1;
            case 1:
                return 2;
            default:
                return root.words;
            }
        }
        static RootWords inlineValues(const Bindings& bindings, const shader::MetalProgram& program,
                                      const RootWords* root = nullptr) {
            RootWords words = root ? rawRoots(program, *root) : RootWords{};
            const auto& args = bindings.stage->args;
            for (auto& c : program.constants) {
                auto count = registerCount(c);
                if (c.user >= words.size() || count > words.size() - c.user) {
                    throw shader::Error("invalid root register range");
                }
                auto registers = std::span(words).subspan(c.user, count);
                std::ranges::fill(registers, 0);
                if (c.slot >= args.size()) {
                    if (c.type == 3) {
                        words[c.user] = UINT32_MAX;
                    }
                    continue;
                }
                inlineArgument(registers, bindings, args[c.slot], c);
            }
            return words;
        }
        enum class StageSlot { vertex, fragment, mesh };
        static void stageBytes(id<MTLRenderCommandEncoder> enc, StageSlot slot, const void* bytes,
                               size_t size, unsigned index) {
            switch (slot) {
            case StageSlot::mesh:
                [enc setMeshBytes:bytes length:size atIndex:index];
                break;
            case StageSlot::vertex:
                [enc setVertexBytes:bytes length:size atIndex:index];
                break;
            case StageSlot::fragment:
                [enc setFragmentBytes:bytes length:size atIndex:index];
                break;
            }
        }
        static void stageBuffer(id<MTLRenderCommandEncoder> enc, StageSlot slot,
                                id<MTLBuffer> buffer, unsigned index, size_t offset = 0) {
            switch (slot) {
            case StageSlot::mesh:
                [enc setMeshBuffer:buffer offset:offset atIndex:index];
                break;
            case StageSlot::vertex:
                [enc setVertexBuffer:buffer offset:offset atIndex:index];
                break;
            case StageSlot::fragment:
                [enc setFragmentBuffer:buffer offset:offset atIndex:index];
                break;
            }
        }
        // Only the Metal calls are delayed. Resolve every guest view at its original
        // draw, and own the exact arguments until Metal has retained them. Never
        // save pointers into a replaceable heap mirror or the image scratch lists.
        struct MeshBindings {
            struct Entry {
                id object;
                size_t offset, size;
                StageSlot stage;
                unsigned index;
            };
            std::vector<Entry> entries{};
            std::vector<uint8_t> data{};
            struct Usage {
                std::vector<__unsafe_unretained id<MTLResource>> resources;
                MTLResourceUsage access;
                MTLRenderStages stages;
            };
            // The heap and compact table completion blocks pin these resources.
            std::vector<Usage> uses{};
            void replay(id<MTLRenderCommandEncoder> enc, size_t from, size_t to) const {
                for (auto& e : std::span(entries).subspan(from, to - from)) {
                    if (e.size) {
                        stageBytes(enc, e.stage, data.data() + e.offset, e.size, e.index);
                    } else {
                        stageBuffer(enc, e.stage, e.object, e.index, e.offset);
                    }
                }
            }
        };
        static void stageBytes(MeshBindings& list, StageSlot stage, const void* values, size_t size,
                               unsigned index) {
            auto at = (list.data.size() + 15) & ~size_t(15);
            list.data.resize(at + size);
            std::memcpy(list.data.data() + at, values, size);
            list.entries.push_back({nil, at, size, stage, index});
        }
        static void stageBuffer(MeshBindings& list, StageSlot stage, id<MTLBuffer> buffer,
                                unsigned index, size_t offset = 0) {
            list.entries.push_back({buffer, offset, 0, stage, index});
        }
        static void rasterUse(id<MTLRenderCommandEncoder> enc, const auto& group,
                              MTLResourceUsage usage, MTLRenderStages stages) {
            [enc useResources:group.data() count:group.size() usage:usage stages:stages];
        }
        static void rasterUse(MeshBindings& list, const auto& group, MTLResourceUsage usage,
                              MTLRenderStages stages) {
            list.uses.push_back({group, usage, stages});
        }
        static void rasterConstants(auto& enc, const ShaderWork& work,
                                    const shader::MetalProgram& program, StageSlot slot) {
            if (!program.needsRoots()) {
                return;
            }
            auto values = inlineValues(work.bindings, program, work.bindings.inlineRoot.get());
            if (program.frameSeconds) {
                values[127] = shaderFrameStep();
            }
            stageBytes(enc, slot, values.data(), sizeof(values), 28);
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
            // CBVs are indexed in 16-byte rows. Keep the shader's byte stride
            // in sync with its descriptor, including for direct and inline CBVs.
            auto stride = view.type == DescriptorViews::Buffer::constantType
                              ? DescriptorViews::Buffer::constant(view.address, view.size).stride
                              : view.layout;
            return {
                uint32_t(src.offset), view.size, stride, 0, words[0], words[1], words[2], words[3]};
        }
        static ResolvedBuffer attributeBuffer(const Bindings& b,
                                              const GraphicsSettings::Input& attr) {
            if (attr.slot >= b.raster->vertex.size() || attr.instance > 1) {
                throw shader::Error("invalid vertex element slot");
            }
            auto v = b.raster->vertex[attr.slot];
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
                                            const ResolvedBuffer& view, const BufferSlice& slice,
                                            bool raster) {
            if (graph) {
                graph->shaderBuffer(slice, view.size, program, i);
            }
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
                if (!raster && view.size) {
                    argumentWriters.push_back({view, slice});
                }
            }
            return range;
        }
        BufferSlice shaderBuffer(const ShaderWork& work, const shader::MetalProgram& program,
                                 unsigned i, std::array<uint32_t, 8>& range) {
            auto& ref = program.buffers[i];
            auto& b = work.bindings;
            if (i < program.bufferGuards.size() && program.bufferGuards[i].mask) {
                auto roots = inlineValues(b, program, b.inlineRoot.get());
                if (!program.bufferGuards[i].accepts(roots.at(ref.index.user))) {
                    range = {};
                    return {device.nullPage(), 0};
                }
            }
            bool raster = work.kind != ShaderWork::dispatch;
            auto view = !raster         ? resolveBuffer(b, program, ref)
                        : ref.attribute ? attributeBuffer(b, attribute(work, ref.slot))
                                        : resolve(b, program, ref);
            if (raster && (ref.vertex || ref.attribute)) {
                view.size = mappedPrefix(view);
            }
            auto src = shaderSlice(view, ref.direct ? &work : nullptr);
            range = shaderRange(program, i, view, src, raster);
            if (raster && device.flow_ && device.flow_->remaining &&
                namedStage(work, device.flow_->dump)) {
                auto line = std::format(
                    "flow: bind b{} slot={} address={:#x} size={} offset={} stride={} fmt={:#x}\n",
                    i, ref.slot, view.address, view.size, src.offset, range[2], range[3]);
                std::fputs(line.c_str(), stderr);
            }
            if (raster && ref.attribute) {
                auto& a = attribute(work, ref.slot);
                range[4] = a.instance;
                range[5] = a.step;
            }
            return src;
        }
        // Scratch belongs to this encoder. Refill for every draw/dispatch,
        // even if the same root table is still bound: guest slots can change.
        using ImageRecords = std::vector<const SlotView*>;
        ImageRecords stageRecords{}, fragmentRecords{};
        void buffers(auto& enc, const ShaderWork& work, const shader::MetalProgram& program,
                     StageSlot slot) {
            CpuProfile::Scope timed(profile, CpuProfile::buffers);
            const auto& b = work.bindings;
            if (graph) {
                graph->rasterStage = slot == StageSlot::fragment ? "fragment"
                                     : slot == StageSlot::mesh   ? "mesh"
                                                                 : "vertex";
            }
            rasterConstants(enc, work, program, slot);
            bindRasterMemory(enc, program, slot);
            if (program.atomicLocks) {
                stageBuffer(enc, slot, device.atomicLocks(), 21);
            }
            if (program.imageWords) {
                auto words =
                    directImageWords(slot == StageSlot::fragment ? fragmentRecords : stageRecords);
                stageBuffer(enc, slot, words.buffer, 23, words.offset);
            }
            if (program.heapSamplers || program.samplerWords) {
                stageBuffer(enc, slot, indexedSamplers(b, program.samplerWords), 25);
            }
            if (program.bufferTable) {
                auto storage =
                    compactViews(work, program, [&](const auto& group, MTLResourceUsage usage) {
                        static constexpr MTLRenderStages stages[] = {
                            MTLRenderStageVertex, MTLRenderStageFragment, MTLRenderStageMesh};
                        rasterUse(enc, group, usage, stages[unsigned(slot)]);
                    });
                stageBuffer(enc, slot, storage.buffer, 24, storage.offset);
                return;
            }
            std::array<std::array<uint32_t, 8>, 29> ranges{};
            unsigned i = 0;
            for (; i < program.buffers.size(); ++i) {
                auto src = shaderBuffer(work, program, i, ranges.at(i));
                stageBuffer(enc, slot, src.buffer, i);
            }
            if (i) {
                stageBytes(enc, slot, ranges.data(), i * 32, 30);
            }
        }
        // Counts and sizes come from the GPU, so every indirect record passes
        // through a small filter. Only independent gates run together.
        struct Filter {
            BufferSlice input, count, output;
            unsigned records;
            std::array<uint32_t, 4> info;
            uint32_t tag;
        };
        id<MTLComputePipelineState> filterPipeline = nil;
        size_t gateDispatches = 0;
        using GateParams = MetalBackend::GateParams;
        // A mesh pass already validates all its arguments before the first draw.
        // Gather arbitrary offsets in the same pair of buffers without reading
        // GPU-produced counts or moving a check across a pass boundary.
        static size_t meshGates(id<MTLComputeCommandEncoder> enc, std::span<const Filter> filters) {
            const auto& first = filters.front();
            if (filters.size() < 2 || first.records != 1 || first.info[3] != 2u) {
                return 0;
            }
            // One header plus up to 255 pairs of word offsets fits in setBytes.
            GateParams params[256];
            params[0] = first.info;
            size_t count = 0;
            for (const auto& f : filters) {
                if (count == std::size(params) - 1 || f.records != 1 || f.info != first.info ||
                    f.input.buffer != first.input.buffer ||
                    f.output.buffer != first.output.buffer ||
                    (f.input.offset | f.output.offset) % 4 || f.input.offset / 4 > UINT32_MAX ||
                    f.output.offset / 4 > UINT32_MAX) {
                    break;
                }
                params[++count] = {uint32_t(f.input.offset / 4), uint32_t(f.output.offset / 4)};
            }
            if (count < 2) {
                return 0;
            }
            MetalBackend::gatherGates(enc, first.input.buffer, first.output.buffer, params, count);
            return count;
        }
        void encodeFilters(id<MTLComputeCommandEncoder> enc, std::span<const Filter> filters) {
            [enc setComputePipelineState:filterPipeline];
            while (!filters.empty()) {
                const auto& f = filters.front();
                auto batch = meshGates(enc, filters);
                if (!batch) {
                    [enc setBuffer:f.input.buffer offset:f.input.offset atIndex:0];
                    [enc setBuffer:f.count.buffer offset:f.count.offset atIndex:1];
                    [enc setBuffer:f.output.buffer offset:f.output.offset atIndex:2];
                    [enc setBytes:f.info.data() length:sizeof(f.info) atIndex:3];
                }
                device.backend_.encodeGate(enc, f.tag);
                ++gateDispatches;
                [enc dispatchThreads:MTLSizeMake(batch ? batch : f.records, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                filters = filters.subspan(batch ? batch : 1);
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
        BufferSlice gatePage{}, capturePage{};
        static constexpr unsigned gateStride = 40;
        BufferSlice gateBuffer(uint32_t count) {
            auto bytes = (size_t(count) * gateStride + 255) & ~size_t(255);
            if (!bytes || bytes > device.metal_.maxBufferLength) {
                throw shader::Error("gate buffer overflow");
            }
            if (bytes > gatePage.buffer.length - gatePage.offset) {
                auto pool = device.gates_;
                auto page = pool->take(bytes);
                if (!page) {
                    auto size = std::bit_ceil(std::max<size_t>(bytes, 65536));
                    page = [device.metal_
                        newBufferWithLength:std::min<size_t>(size, device.metal_.maxBufferLength)
                                    options:MTLResourceStorageModePrivate];
                }
                if (!page) {
                    throw shader::Error("indirect scratch storage");
                }
                countScratch(page);
                // Only a real Metal completion makes the slab reusable. A
                // watchdog refund does not imply the hardware stopped using it.
                [command addCompletedHandler:^(id<MTLCommandBuffer>) { pool->put(page); }];
                gatePage = {page, 0};
            }
            auto slice = gatePage;
            gatePage.offset += bytes;
            return slice;
        }
        // A captured single dispatch has a fixed three-word Metal grid. Give its
        // regular GPU filter a unique shared slot, with no extra commands or waits.
        // Pooled private pages could be reused before graph output.
        BufferSlice captureGrid(unsigned count = 1) {
            auto stride = (size_t(count) * gateStride + 255) & ~size_t(255);
            if (stride > capturePage.buffer.length - capturePage.offset) {
                capturePage = {[device.metal_ newBufferWithLength:65536
                                                          options:MTLResourceStorageModeShared],
                               0};
                if (!capturePage.buffer) {
                    return gateBuffer(count);
                }
                countScratch(capturePage.buffer);
            }
            auto output = capturePage;
            capturePage.offset += stride;
            if (graph && count == 1) {
                graph->grid(output.buffer, output.offset);
            }
            return output;
        }
        struct ArgumentWriter {
            BufferView view;
            BufferSlice output;
        };
        std::vector<ArgumentWriter> argumentWriters{};
        const RegisteredUpload* liveUpload(const BufferSlice& slice, uint64_t at) const {
            if (at < slice.offset) {
                return nullptr;
            }
            auto it = pinnedUploads.find({at - slice.offset, slice.buffer.length});
            if (it == pinnedUploads.end() || it->second.buffer != slice.buffer ||
                it->second.current.expired()) {
                return nullptr;
            }
            return &it->second;
        }
        bool sameUpload(const BufferSlice& a, const BufferSlice& b, uint64_t at) const {
            // Separate pins remap the same bytes at different host addresses.
            // Match both guest offsets and the live mapping generation.
            auto first = liveUpload(a, at);
            auto second = liveUpload(b, at);
            return first && second && !first->current.owner_before(second->current) &&
                   !second->current.owner_before(first->current);
        }
        BufferSlice writerArguments(BufferSlice input, uint64_t address) const {
            // A compute UAV can span several pages while its indirect grid occupies
            // only twelve bytes. Keep Metal's dependency on that exact writer.
            constexpr size_t bytes = 3 * sizeof(uint32_t);
            for (const auto& [view, output] : std::views::reverse(argumentWriters)) {
                if (address < view.address ? view.address - address >= bytes
                                           : address - view.address >= view.size) {
                    continue;
                }
                // Never look through a newer partial write to an older writer.
                if (output.buffer == input.buffer || address < view.address ||
                    view.size - (address - view.address) < bytes) {
                    return input;
                }
                BufferSlice writer{output.buffer, output.offset + (address - view.address)};
                return sameUpload(input, writer, address) ? writer : input;
            }
            return input;
        }
        size_t writerCandidates = 0, writerRedirects = 0;
        void bindGridWriter(const ShaderWork& work, BufferSlice& input) {
            const bool probe = work.kind == ShaderWork::dispatch && computePolicy().gridWriter;
            if (work.kind != ShaderWork::mesh && !probe) {
                return;
            }
            const auto& r = work.records;
            if (r.limit != 1 || r.counter || r.words != 3 || !r.args->data().address ||
                r.args->data().buffer) {
                return;
            }
            // Only choose the registration. The normal GPU gate still validates
            // and scales every selected grid, including a zero-sized dispatch.
            auto writer = writerArguments(input, r.args->data().address + r.offset);
            if (probe) {
                ++writerCandidates;
                writerRedirects += writer.buffer != input.buffer;
            }
            input = writer;
        }
        Filter filterArguments(const ShaderWork& work, unsigned multiplier) {
            const auto& r = work.records;
            auto input = resourceSlice(r.args->data(), r.offset,
                                       uint64_t(r.limit - 1) * r.stride + r.words * 4);
            if (!input.buffer) {
                throw shader::Error("indirect argument buffer");
            }
            bindGridWriter(work, input);
            auto count = r.counter ? resourceSlice(r.counter->data(), r.countOffset, 4) : input;
            if (!count.buffer) {
                throw shader::Error("indirect count buffer");
            }
            if (graph) {
                graph->buffer(0, input, uint64_t(r.limit - 1) * r.stride + r.words * 4);
                if (r.counter) {
                    graph->buffer(1, count, 4);
                }
            }
            if (!filterPipeline) {
                filterPipeline = device.recordFilter();
            }
            unsigned flags =
                unsigned(bool(r.counter)) | (unsigned(work.kind == ShaderWork::mesh) << 1) |
                (unsigned(work.kind == ShaderWork::draw && work.bindings.raster->topology == 17)
                 << 2);
            if (work.kind == ShaderWork::indexed && work.bindings.raster->topology == 17) {
                flags |= 8u;
            }
            return {input,
                    count,
                    {},
                    r.limit,
                    {r.stride / 4, r.words, multiplier, flags},
                    uint32_t(uintptr_t(work.pipeline->data().program.get()))};
        }
        Filter prepareFilter(const ShaderWork& work, unsigned multiplier) {
            auto filter = filterArguments(work, multiplier);
            const auto& r = work.records;
            filter.output =
                graph && r.limit == 1 && r.words == 3 ? captureGrid() : gateBuffer(r.limit);
            return filter;
        }
        // The output slots are speculative until the corresponding payload is
        // encoded. Never reuse one across an unproven writer, encoder boundary,
        // new walk, remap or change to the translated dispatch multiplier.
        struct GridRun {
            struct Entry {
                const ShaderWork* work;
                uint32_t word;
            };
            std::vector<Entry> entries;
            size_t next = 0;
            id<MTLBuffer> source = nil;
            unsigned multiplier = 0;
            BufferSlice output{};
            void clear() {
                entries.clear();
                next = 0;
            }
            BufferSlice consume(const ShaderWork& work, const Filter& filter) {
                if (next == entries.size()) {
                    return {};
                }
                auto& e = entries[next];
                if (e.work != &work || source != filter.input.buffer ||
                    size_t(e.word) * 4 != filter.input.offset || multiplier != filter.info[2]) {
                    clear();
                    return {};
                }
                return {output.buffer, output.offset + next++ * gateStride};
            }
        } grids{};
        std::span<const Operation> upcoming{};
        struct GridCheck {
            BufferSlice batched, original;
        };
        std::vector<GridCheck> gridChecks{};
        size_t gridBatches = 0, gridsUsed = 0;
        static bool preservesGrids(const shader::MetalProgram& program,
                                   const std::vector<id<MTLTexture>>& images) {
            if (program.writableBuffers || program.heapBufferWrites || program.globalWrites ||
                program.atomicLocks || !program.loopBindings.empty() ||
                images.size() != program.images.size()) {
                return false;
            }
            auto writes = [](const auto& image) {
                return image.writable || image.atomic || image.wideAtomic || image.byteOr;
            };
            if (std::ranges::any_of(program.heapTextures, writes)) {
                return false;
            }
            for (size_t i = 0; i < images.size(); ++i) {
                if (writes(program.images[i])) {
                    auto root = rootTexture(images[i]);
                    if (!root || root.buffer || root.heap || root.iosurface) {
                        return false;
                    }
                }
            }
            return true;
        }
        static bool gridCandidate(const ShaderWork& work) {
            auto& r = work.records;
            return work.kind == ShaderWork::dispatch && r.args && !r.counter && r.limit == 1 &&
                   r.words == 3;
        }
        // Don't resolve future guest resources or acquire new mappings. Restrict
        // the gather to this validated Metal allocation and a single guest page.
        // Each eventual consumer still takes its ordinary resourceSlice path.
        void planGrids(const ShaderWork& work, const BufferSlice& input) {
            grids.clear();
            auto& first = work.records;
            auto& data = first.args->data();
            auto length = input.buffer.length;
            if (input.offset % 4 || input.offset / 4 > UINT32_MAX || input.offset + 12 > length) {
                return;
            }
            auto available =
                std::min<uint64_t>(length - input.offset, data.resource.width - first.offset);
            if (!data.buffer) {
                auto within = (data.address + first.offset) % guestPage;
                available = std::min<uint64_t>(available, guestPage - within);
            }
            grids.entries.push_back({&work, uint32_t(input.offset / 4)});
            for (const auto& op : upcoming.first(std::min<size_t>(upcoming.size(), 254))) {
                auto next = std::get_if<ShaderWork>(&op);
                if (!next || !gridCandidate(*next) || next->records.args != first.args) {
                    break;
                }
                auto delta = next->records.offset - first.offset;
                if (delta > available || available - delta < 12 || delta % 4 ||
                    (input.offset + delta) / 4 > UINT32_MAX) {
                    break;
                }
                grids.entries.push_back({next, uint32_t((input.offset + delta) / 4)});
            }
        }
        BufferSlice beginGrids(const ShaderWork& work, const Filter& filter) {
            planGrids(work, filter.input);
            auto count = grids.entries.size();
            if (count < 2) {
                grids.clear();
                return {};
            }
            grids.source = filter.input.buffer;
            grids.multiplier = filter.info[2];
            grids.output =
                graph || computePolicy().verifyGrids ? captureGrid(count) : gateBuffer(count);
            GateParams params[256];
            params[0] = filter.info;
            for (size_t i = 0; i < count; ++i) {
                auto word = (grids.output.offset + gateStride * i) / 4;
                params[i + 1] = {grids.entries[i].word, uint32_t(word)};
            }
            auto enc = computeEncoder(false);
            [enc setComputePipelineState:filterPipeline];
            MetalBackend::gatherGates(enc, grids.source, grids.output.buffer, params, count);
            device.backend_.encodeGate(enc, filter.tag);
            [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            ++gateDispatches;
            ++gridBatches;
            return grids.consume(work, filter);
        }
        Batch computeRecords(const ShaderWork& work, const shader::MetalProgram& program,
                             const std::vector<id<MTLTexture>>& images) {
            auto& policy = computePolicy();
            if (!policy.batchGrids || !gridCandidate(work) || device.backend_.tracesFills() ||
                device.firstLive_) {
                return records(work, program.groupsPerDispatch);
            }
            auto filter = filterArguments(work, program.groupsPerDispatch);
            auto output = grids.consume(work, filter);
            if (!preservesGrids(program, images)) {
                // This dispatch may generate the next grid. Keep its own
                // sanitized input but force the following check behind it.
                grids.clear();
            } else if (!output.buffer && !upcoming.empty()) {
                output = beginGrids(work, filter);
            }
            if (output.buffer) {
                ++gridsUsed;
                if (!policy.verifyGrids) {
                    if (graph && output.buffer.storageMode == MTLStorageModeShared) {
                        graph->grid(output.buffer, output.offset);
                    }
                    return {output, 1, gateStride};
                }
            }
            filter.output = graph || output.buffer ? captureGrid() : gateBuffer(1);
            encodeFilters(computeEncoder(false), {&filter, 1});
            if (output.buffer) {
                gridChecks.push_back({output, filter.output});
            }
            return {filter.output, 1, gateStride};
        }
        void reportGrids() {
            if (!gridBatches) {
                return;
            }
            if (gridChecks.empty()) {
                if (ProbeRound::enabled("MARTINI_SUBMIT_TIMING")) {
                    std::fprintf(stderr, "Metal grid batch: command=%s batches=%zu used=%zu\n",
                                 command.label.UTF8String ?: "-", gridBatches, gridsUsed);
                }
                return;
            }
            auto checks = std::make_shared<std::vector<GridCheck>>(std::move(gridChecks));
            auto batches = gridBatches;
            [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                size_t live = 0, errors = 0;
                for (auto& pair : *checks) {
                    if (done.status != MTLCommandBufferStatusCompleted ||
                        pair.batched.buffer.storageMode != MTLStorageModeShared ||
                        pair.original.buffer.storageMode != MTLStorageModeShared) {
                        ++errors;
                        continue;
                    }
                    auto read = [](BufferSlice slice) {
                        return static_cast<const uint32_t*>(slice.buffer.contents) +
                               slice.offset / 4;
                    };
                    auto actual = read(pair.batched);
                    auto expected = read(pair.original);
                    errors += std::memcmp(actual, expected, 12) != 0;
                    live += expected[0] && expected[1] && expected[2];
                }
                std::fprintf(stderr,
                             "Metal grid batch: command=%s batches=%zu checked=%zu "
                             "live=%zu mismatches=%zu\n",
                             done.label.UTF8String ?: "-", batches, checks->size(), live, errors);
            }];
        }
        Batch records(const ShaderWork& work, unsigned multiplier = 1) {
            if (!work.records.args) {
                return {};
            }
            auto filter = prepareFilter(work, multiplier);
            auto enc = computeEncoder(false);
            encodeFilters(enc, {&filter, 1});
            if (work.kind != ShaderWork::dispatch || !computePolicy().batchGates) {
                endCompute();
                order.barrier();
            }
            return {filter.output, filter.records, gateStride};
        }
        static MTLPrimitiveType indirectTopology(id<MTLRenderCommandEncoder> enc,
                                                 const ShaderWork& work) {
            auto topology = work.bindings.raster->topology;
            if (work.kind == ShaderWork::mesh) {
                return MTLPrimitiveTypeTriangle;
            }
            if (topology == 17) {
                if (work.kind == ShaderWork::indexed &&
                    !oneRectangle(work.bindings.raster->index)) {
                    traceRectangle(work, true);
                    throw shader::Error("indirect indexed rectangle list");
                }
                uint32_t start = 0;
                [enc setVertexBytes:&start length:sizeof(start) atIndex:29];
                return MTLPrimitiveTypeTriangle;
            }
            if (!topology || topology > 5) {
                throw shader::Error("indirect topology");
            }
            return MTLPrimitiveType(topology - 1);
        }
        void drawBatch(id<MTLRenderCommandEncoder> enc, const ShaderWork& work, Batch batch,
                       unsigned lanes) {
            const auto& b = work.bindings;
            auto kind = b.raster->topology == 17 && work.kind == ShaderWork::indexed
                            ? ShaderWork::draw
                            : work.kind;
            auto type = indirectTopology(enc, work);
            BufferSlice index;
            if (kind == ShaderWork::indexed) {
                index = indexSpan(b.raster->index);
                if (b.raster->index.layout != 57 && b.raster->index.layout != 42) {
                    throw shader::Error("indirect index format");
                }
            }
            for (unsigned i = 0; i < batch.count; i++) {
                auto offset = batch.args.offset + size_t(i) * batch.stride;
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
                                     indexType:b.raster->index.layout == 57 ? MTLIndexTypeUInt16
                                                                            : MTLIndexTypeUInt32
                                   indexBuffer:index.buffer
                             indexBufferOffset:index.offset
                                indirectBuffer:batch.args.buffer
                          indirectBufferOffset:offset];
                }
            }
        }
        static void dispatchMesh(id<MTLRenderCommandEncoder> enc, const ShaderWork& work,
                                 unsigned lanes) {
            if (work.args[3]) {
                throw shader::Error("mesh dispatch flags");
            }
            auto groups = MTLSizeMake(work.args[0], work.args[1], work.args[2]);
            [enc drawMeshThreadgroups:groups
                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                  threadsPerMeshThreadgroup:MTLSizeMake(lanes, 1, 1)];
        }
        static bool oneRectangle(BufferView index) {
            unsigned width = index.layout == 57 ? 2 : 4;
            if ((index.layout != 42 && index.layout != 57) || index.size / width < 3 ||
                index.size / width > 5) {
                return false;
            }
            std::array<uint8_t, 23> bytes{};
            if (!TextureProbe::tryRead(index.address, std::span(bytes).first(index.size))) {
                return false;
            }
            for (unsigned i = 0; i < index.size / width; ++i) {
                uint32_t value = 0;
                std::memcpy(&value, bytes.data() + i * width, width);
                if (value != i) {
                    return false;
                }
            }
            return true;
        }
        static bool recordRectangle(const ShaderWork& work, bool dropped) {
            static const bool trace = ProbeRound::enabled("MARTINI_TRACE_RECTS");
            if (!trace) {
                return false;
            }
            static std::mutex guard;
            static std::unordered_map<uintptr_t, unsigned> seen;
            std::scoped_lock lock(guard);
            auto key = reinterpret_cast<uintptr_t>(work.pipeline.get());
            if (seen[dropped ? 0 : key]++ >= (dropped ? 16u : 3u)) {
                return false;
            }
            return true;
        }
        static void rectangleValues(std::string& line, std::span<const uint8_t> bytes,
                                    uint64_t stride, bool dropped) {
            size_t width = dropped ? stride : sizeof(float);
            for (size_t i = 0; i + width <= bytes.size(); i += width) {
                uint32_t v = 0;
                std::memcpy(&v, bytes.data() + i, width);
                line +=
                    dropped ? std::format(" {}", v) : std::format(" {}", std::bit_cast<float>(v));
            }
        }
        static void traceRectangle(const ShaderWork& work, bool dropped) {
            if (!recordRectangle(work, dropped)) {
                return;
            }
            auto key = reinterpret_cast<uintptr_t>(work.pipeline.get());
            auto view = dropped ? work.bindings.raster->index : work.bindings.raster->vertex[0];
            uint64_t stride = dropped ? (view.layout == 57 ? 2u : 4u) : view.layout;
            auto offset = stride * work.args[2];
            std::array<uint8_t, 192> bytes{};
            auto size = dropped ? 12 * stride : std::clamp<uint64_t>(3 * stride, 12, bytes.size());
            auto valid = view.address && offset <= UINT64_MAX - view.address &&
                         TextureProbe::tryRead(view.address + offset, std::span(bytes).first(size));
            auto line = std::format("rect: dropped={} pipeline={:#x} count={} first={} "
                                    "instances={} address={:#x} size={} stride={} read={}",
                                    dropped, key, work.args[0], work.args[2], work.args[1],
                                    view.address, view.size, stride, valid);
            for (auto& stage : work.pipeline->data().program->shaders) {
                line += " " + stage->hash;
            }
            if (valid) {
                rectangleValues(line, std::span(bytes).first(size), stride, dropped);
            }
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        static void indexedRectangle(id<MTLRenderCommandEncoder> enc, const ShaderWork& work) {
            auto [count, instances, first, base, start] = work.args;
            if (count < 3 || count > 5 || int64_t(first) + int32_t(base) != 0 ||
                !oneRectangle(work.bindings.raster->index)) {
                traceRectangle(work, true);
                throw shader::Error("indexed rectangle list");
            }
            uint32_t corner = 0;
            [enc setVertexBytes:&corner length:4 atIndex:29];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                    vertexStart:0
                    vertexCount:6
                  instanceCount:instances
                   baseInstance:start];
        }
        BufferSlice directIndices(const ShaderWork& work) {
            auto& b = work.bindings;
            auto count = work.args[0], first = work.args[2];
            auto size = b.raster->index.layout == 57 ? 2u : 4u;
            auto indices = b.raster->index;
            indices.size = mappedPrefix(indices);
            if ((size == 4 && b.raster->index.layout != 42) ||
                uint64_t(first) + count > indices.size / size) {
                throw shader::Error("invalid index range");
            }
            return mapped(indices);
        }
        void submit(id<MTLRenderCommandEncoder> enc, const ShaderWork& work,
                    const BufferSlice* captured) {
            auto [count, instances, first, base, instance] = work.args;
            const auto& b = work.bindings;
            if (b.raster->topology == 17 && work.kind == ShaderWork::indexed) {
                return indexedRectangle(enc, work);
            }
            if (b.raster->topology == 17 && work.kind == ShaderWork::draw) {
                traceRectangle(work, false);
                if (count % 3) {
                    throw shader::Error("incomplete rectangle");
                }
                [enc setVertexBytes:&first length:4 atIndex:29];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:2ull * count
                      instanceCount:instances
                       baseInstance:base];
                return;
            }
            if (!b.raster->topology || b.raster->topology > 5) {
                throw shader::Error("unsupported topology");
            }
            auto type = MTLPrimitiveType(b.raster->topology - 1);
            if (work.kind == ShaderWork::draw) {
                [enc drawPrimitives:type
                        vertexStart:first
                        vertexCount:count
                      instanceCount:instances
                       baseInstance:base];
                return;
            }
            auto index = captured ? *captured : directIndices(work);
            auto size = b.raster->index.layout == 57 ? 2u : 4u;
            [enc drawIndexedPrimitives:type
                            indexCount:count
                             indexType:size == 2 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32
                           indexBuffer:index.buffer
                     indexBufferOffset:index.offset + first * size
                         instanceCount:instances
                            baseVertex:int32_t(base)
                          baseInstance:instance];
        }
        uint64_t drawCount = 0;
        id<MTLSamplerState> dynamicSampler(uint64_t address, bool comparison, bool argumentBuffer) {
            auto v = entryView(address);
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
        void samplerHeap(const Bindings& b, const shader::MetalProgram& program, const auto& bind) {
            unsigned slot = 15;
            for (auto& index : program.samplerIndices) {
                auto offset = descriptorOffset(b, program, index);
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
            void bind(id<MTLRenderCommandEncoder> draw) const {
                [draw setFragmentBuffer:storage.buffer offset:storage.offset atIndex:slot];
                auto usage =
                    writable ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead;
                for (auto texture : textures) {
                    [draw useResource:texture usage:usage stages:MTLRenderStageFragment];
                }
            }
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
        BufferSlice tableSpace(uint32_t count, size_t stride = sizeof(MTLResourceID)) {
            static_assert(sizeof(MTLResourceID) == 8);
            auto size = (size_t(std::max(count, 1u)) * stride + 15) & ~size_t(15);
            if (size > device.metal_.maxBufferLength) {
                throw shader::Error("argument table too large");
            }
            if (size > tablePage.buffer.length - tablePage.offset) {
                auto buffer = [device.metal_ newBufferWithLength:std::max<size_t>(size, 16384)
                                                         options:MTLResourceStorageModeShared];
                if (!buffer) {
                    throw shader::Error("argument table allocation");
                }
                countScratch(buffer);
                tablePage = {buffer, 0};
            }
            auto result = tablePage;
            tablePage.offset += size;
            return result;
        }
        MTLResourceID loopResource(const Bindings& b, const shader::MetalProgram& program,
                                   const shader::LoopBinding& loop, uint32_t i,
                                   FragmentTable& table) {
            Prefetch prefetch{i, loop.buffer};
            auto offset = descriptorOffset(b, program, loop.image.origin, &prefetch);
            if (prefetch.outside) {
                return {};
            }
            auto address = heapEntry(b, loop.sampler, offset);
            if (loop.sampler) {
                auto sampler = dynamicSampler(address, loop.image.comparison, true);
                [indirectResources addObject:sampler];
                return sampler.gpuResourceID;
            }
            auto texture = imageTexture(descriptor(address, loop.image.origin), loop.image);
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
                auto first = descriptorValue(b, program, loop.first);
                auto stop = descriptorValue(b, program, loop.end);
                auto count = stop > first ? stop - first : 0u;
                auto storage = tableSpace(count);
                auto& table =
                    tables.emplace_back(FragmentTable{storage, loop.buffer, loop.image.writable});
                auto ids = reinterpret_cast<MTLResourceID*>(
                    static_cast<uint8_t*>(storage.buffer.contents) + storage.offset);
                ids[0] = {};
                // The shader only follows the i+1 prefetch when i+1 < limit.
                // Keep the table dense without evaluating the dead heap index.
                auto limit = loop.nextLimit && count ? descriptorValue(b, program, *loop.nextLimit)
                                                     : UINT32_MAX;
                for (auto i = first; i < stop; ++i) {
                    if (loop.nextLimit && i + 1 >= limit) {
                        ids[i - first] = {};
                        continue;
                    }
                    ids[i - first] = loopResource(b, program, loop, i, table);
                }
            }
            end();
            return tables;
        }
        static void geometryTextures(id<MTLRenderCommandEncoder> draw, const auto& geometry,
                                     bool mesh) {
            for (size_t i = 0; i < geometry.size(); i++) {
                if (mesh) {
                    [draw setMeshTexture:geometry[i] atIndex:i];
                } else {
                    [draw setVertexTexture:geometry[i] atIndex:i];
                }
            }
        }
        void rasterResources(id<MTLRenderCommandEncoder> draw, const Bindings& b,
                             const RenderPipeline& render, bool mesh) {
            if (render.stage(true).quadSampleMask) {
                uint32_t mask = shader::quadMask(b.raster->sampleMask);
                [draw setFragmentBytes:&mask length:sizeof(mask) atIndex:29];
            }
            samplerHeap(b, render.stage(true), [&](id<MTLSamplerState> state, unsigned i) {
                [draw setFragmentSamplerState:state atIndex:i];
            });
            samplerHeap(b, render.stage(false), [&](id<MTLSamplerState> state, unsigned i) {
                if (mesh) {
                    [draw setMeshSamplerState:state atIndex:i];
                } else {
                    [draw setVertexSamplerState:state atIndex:i];
                }
            });
        }
        bool putOff = false;
        CompiledWork acquireBuilder(auto&& compile) {
            if (device.builderHeld_ || !shader::builderRuns()) {
                putOff = true;
                return {};
            }
            try {
                auto made = compile();
                if (!made.compute) {
                    throw shader::Error("incomplete structure builder pipeline");
                }
                return made;
            } catch (const shader::Error&) {
                device.builderHeld_ = true;
                throw;
            }
        }
        CompiledWork compiled(const ShaderWork& work, const RenderVariant& key = {}) {
            auto& data = work.pipeline->data();
            std::unique_lock lock(data.lock);
            auto compiler = [&] {
                return device.compiler_.acquire(data.compilation, data.program,
                                                device.frame_.load(), key, &lock);
            };
            // Discovery deliberately returns no PSO. Do not interpret that as
            // a builder failure and suppress the rest of the builder family.
            if (data.program->isBuilder() && !device.presenter_->collecting) {
                return acquireBuilder(compiler);
            }
            auto state = compiler();
            if (!state) {
                putOff = true;
                device.deferred_.add(work);
            }
            return state;
        }
        id<MTLTexture> byteTarget = nil, byteScratch = nil;
        void transferByte(id<MTLTexture> from, id<MTLTexture> to) {
            auto pipeline = device.byteTransferState();
            end();
            order.barrier();
            auto encoder =
                samples ? [command computeCommandEncoderWithDescriptor:samples->compute(
                                                                           MTLDispatchTypeSerial)]
                        : [command computeCommandEncoder];
            if (!encoder || !pipeline) {
                [encoder endEncoding];
                throw shader::Error("missing byte atomic transfer");
            }
            encoder.label = @"Martini byte atomic transfer";
            order.wait(encoder);
            [encoder setComputePipelineState:pipeline];
            [encoder setTexture:from atIndex:0];
            [encoder setTexture:to atIndex:1];
            [encoder dispatchThreads:MTLSizeMake(from.width, from.height, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            order.finish(encoder);
            order.barrier();
        }
        id<MTLTexture> expandByte(id<MTLTexture> target) {
            if (!target || target.textureType != MTLTextureType2D || target.sampleCount != 1 ||
                target.pixelFormat != MTLPixelFormatR8Uint || byteTarget) {
                throw shader::Error("unsupported byte atomic view");
            }
            if (!byteScratch || byteScratch.width != target.width ||
                byteScratch.height != target.height) {
                auto desc =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                       width:target.width
                                                                      height:target.height
                                                                   mipmapped:NO];
                desc.storageMode = MTLStorageModePrivate;
                desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                             MTLTextureUsageShaderAtomic;
                byteScratch = [command.device newTextureWithDescriptor:desc];
                if (!byteScratch) {
                    throw shader::Error("byte atomic scratch allocation");
                }
            }
            byteTarget = target;
            transferByte(target, byteScratch);
            return byteScratch;
        }
        void finishByteOr() {
            if (byteTarget) {
                transferByte(byteScratch, byteTarget);
                byteTarget = nil;
            }
        }
        struct HeapMirror;
        // Adjacent read-only draws may share a pass within one draw family. In
        // particular a gate reads only buffers; no earlier draw in the pass
        // can produce its arguments or count. The private output slices are
        // disjoint. Attachment loads/stores stay at the two ends of the run.
        struct MeshDraw {
            const ShaderWork* work; // ListSlice retains the recording until end().
            CompiledWork pipeline;
            RasterState state;
            std::vector<id<MTLTexture>> textures, geometry;
            std::vector<id<MTLSamplerState>> pixelSamplers{}, geometrySamplers{};
            BufferSlice indices{};
            size_t bound = 0, used = 0;
        };
        struct MeshPass {
            std::optional<Pass> pass{};
            MeshBindings bindings{};
            std::vector<Filter> filters{};
            std::vector<MeshDraw> draws{};
            bool mesh() const {
                return !filters.empty();
            }
        } meshes{};
        static id<MTLTexture> rootTexture(id<MTLTexture> view) {
            while (auto parent = view.parentTexture) {
                view = parent;
            }
            return view;
        }
        static bool readOnly(const shader::MetalProgram& program) {
            auto writes = [](const auto& image) {
                return image.writable || image.atomic || image.byteOr;
            };
            return !program.writableBuffers && !program.heapBufferWrites && !program.globalWrites &&
                   !program.atomicLocks && program.loopBindings.empty() &&
                   !std::ranges::any_of(program.images, writes) &&
                   !std::ranges::any_of(program.heapTextures, writes);
        }
        static bool batchCandidate(const ShaderWork& work) {
            static const bool raster = ProbeRound::enabled("MARTINI_BATCH_RASTER");
            if (work.kind == ShaderWork::mesh) {
                return bool(work.records.args);
            }
            // Leave targetless passes, rectangle expansion and indirect calls on
            // the immediate path. Only ordinary primitive lists/strips can join.
            const auto& b = work.bindings;
            if (!raster || (work.kind != ShaderWork::draw && work.kind != ShaderWork::indexed) ||
                work.records.args || b.raster->topology < 1 || b.raster->topology > 5) {
                return false;
            }
            return b.raster->depth.resource ||
                   std::ranges::any_of(b.raster->colors,
                                       [](const auto& a) { return bool(a.resource); });
        }
        // Reject a change of attachment before capturing a new batch. This
        // only inspects the recording; pass equality checks the Metal views.
        static bool sameAttachments(const Bindings& a, const Bindings& b) {
            auto same = [](const Attachment& x, const Attachment& y) {
                return x.resource == y.resource && x.format == y.format && x.level == y.level &&
                       x.first == y.first && x.count == y.count;
            };
            return a.raster == b.raster ||
                   (same(a.raster->depth, b.raster->depth) &&
                    std::ranges::equal(a.raster->colors, b.raster->colors, same));
        }
        const Operation* following = nullptr;
        bool hasBatchNeighbor(const ShaderWork& work) const {
            if (meshes.pass) {
                return true;
            }
            // Start with a pair using the same pipeline so that the next
            // draw also passes the read-only shader check. Subsequent draws
            // may change pipelines once they pass that check themselves.
            auto* next = following ? std::get_if<ShaderWork>(following) : nullptr;
            return next && next->pipeline == work.pipeline && batchCandidate(*next) &&
                   sameAttachments(work.bindings, next->bindings);
        }
        bool canBatch(const ShaderWork& work) const {
            return batchCandidate(work) && hasBatchNeighbor(work) && !byteTarget &&
                   !device.traceInputs_ && !device.traceColors_ && !device.flow_ &&
                   !device.tracePasses_ && !device.backend_.tracesFills() &&
                   !device.backend_.reportsPasses();
        }
        static bool noFeedback(const Pass& pass, const auto& textures, const auto& geometry,
                               const HeapMirror* heap, const HeapMirror* pixel) {
            auto safe = [&](id<MTLTexture> view) {
                if (!view) {
                    return true;
                }
                auto root = rootTexture(view);
                auto samples = [&](id<MTLTexture> image) { return rootTexture(image) == root; };
                // Reject buffer-backed attachments and all views of the same
                // allocation, including images reachable by heap indexing.
                return !root.buffer && !std::ranges::any_of(textures, samples) &&
                       !std::ranges::any_of(geometry, samples) &&
                       !(heap && [heap->textures.retained containsObject:root]) &&
                       !(pixel && [pixel->textures.retained containsObject:root]);
            };
            return std::ranges::all_of(pass.colors, safe) && safe(pass.depth);
        }
        void captureDraw(MeshDraw& item, MeshBindings& list, HeapMirror* heap, HeapMirror* pixel) {
            const auto& work = *item.work;
            auto& b = work.bindings;
            const bool mesh = work.kind == ShaderWork::mesh;
            auto& render = *item.pipeline.render;
            samplerHeap(b, render.stage(true),
                        [&](id<MTLSamplerState> s, unsigned) { item.pixelSamplers.push_back(s); });
            samplerHeap(b, render.stage(false), [&](id<MTLSamplerState> s, unsigned) {
                item.geometrySamplers.push_back(s);
            });
            auto entries = list.entries.size(), bytes = list.data.size(), uses = list.uses.size();
            try {
                auto slot = mesh ? StageSlot::mesh : StageSlot::vertex;
                bindRasterHeap(list, heap, render.stage(false), slot);
                bindRasterHeap(list, pixel, render.stage(true), StageSlot::fragment);
                buffers(list, work, render.stage(false), slot);
                buffers(list, work, render.stage(true), StageSlot::fragment);
                if (work.kind == ShaderWork::indexed) {
                    item.indices = directIndices(work);
                }
            } catch (const shader::Error&) {
                // A failed view or index check must not leak bindings into the next draw.
                list.entries.resize(entries);
                list.data.resize(bytes);
                list.uses.resize(uses);
                throw;
            }
            item.bound = list.entries.size();
            item.used = list.uses.size();
        }
        void queueMesh(const ShaderWork& work, const Pass& pass, CompiledWork pipeline,
                       std::vector<id<MTLTexture>> textures, std::vector<id<MTLTexture>> geometry,
                       HeapMirror* heap, HeapMirror* pixel) {
            auto& b = work.bindings;
            auto state = rasterState(b, pass);
            if (!state) {
                return;
            }
            const bool mesh = work.kind == ShaderWork::mesh;
            auto filter = mesh ? prepareFilter(work, 1) : Filter{};
            MeshDraw item{&work, std::move(pipeline), *state, std::move(textures),
                          std::move(geometry)};
            captureDraw(item, meshes.bindings, heap, pixel);
            if (!meshes.pass) {
                meshes.pass = pass;
            }
            if (mesh) {
                meshes.filters.push_back(filter);
            }
            meshes.draws.push_back(std::move(item));
            if (graph) {
                graph->queuedDraw();
            }
            ++drawCount;
            publishTwins();
            markAttachments(b, work.pipeline->data().program->settings);
        }
        void replayMesh(id<MTLRenderCommandEncoder> draw, const MeshDraw& item, const Batch& batch,
                        const MeshBindings& list, size_t from, const RenderVariant& key) {
            const auto& work = *item.work;
            auto& pipeline = *work.pipeline->data().program;
            auto& render = *item.pipeline.render;
            item.state.bind(draw);
            [draw setRenderPipelineState:item.pipeline.variant];
            render.bind(draw, pipeline.settings);
            if (render.stage(true).quadSampleMask) {
                uint32_t mask = shader::quadMask(work.bindings.raster->sampleMask);
                [draw setFragmentBytes:&mask length:sizeof(mask) atIndex:29];
            }
            for (size_t i = 0; i < item.pixelSamplers.size(); ++i) {
                [draw setFragmentSamplerState:item.pixelSamplers[i] atIndex:15 - i];
            }
            const bool mesh = work.kind == ShaderWork::mesh;
            for (size_t i = 0; i < item.geometrySamplers.size(); ++i) {
                if (mesh) {
                    [draw setMeshSamplerState:item.geometrySamplers[i] atIndex:15 - i];
                } else {
                    [draw setVertexSamplerState:item.geometrySamplers[i] atIndex:15 - i];
                }
            }
            for (size_t i = 0; i < item.textures.size(); ++i) {
                [draw setFragmentTexture:item.textures[i] atIndex:i];
            }
            geometryTextures(draw, item.geometry, mesh);
            list.replay(draw, from, item.bound);
            issueDraw(draw, work, batch, render, key, &item.indices);
        }
        void replayRange(id<MTLRenderCommandEncoder> draw, const MeshPass& pending, size_t first,
                         size_t last, bool label) {
            // Resource declarations belong to the child encoding their draws.
            size_t used = first ? pending.draws[first - 1].used : 0;
            for (; used < pending.draws[last - 1].used; ++used) {
                const auto& use = pending.bindings.uses[used];
                rasterUse(draw, use.resources, use.access, use.stages);
            }
            size_t from = first ? pending.draws[first - 1].bound : 0;
            for (size_t i = first; i < last; ++i) {
                const auto& item = pending.draws[i];
                if (label) {
                    device.labelWork(draw, *item.work->pipeline->data().program, pipelineLabels);
                }
                Batch batch;
                if (pending.mesh()) {
                    const auto& filter = pending.filters[i];
                    batch = {filter.output, filter.records, gateStride};
                }
                replayMesh(draw, item, batch, pending.bindings, from, pending.pass->key);
                from = item.bound;
            }
        }
        static uint64_t workerClock(pthread_t submitter) {
            // dispatch_apply can replay a child on the thread already timed by cpu_ms.
            if (!submitter || pthread_equal(pthread_self(), submitter)) {
                return 0;
            }
            return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        }
        struct MeshChild {
            id<MTLRenderCommandEncoder> draw = nil;
            std::exception_ptr error;
            uint64_t workerNs = 0;
        };
        void replayChildren(id<MTLParallelRenderCommandEncoder> parent, const MeshPass& pending,
                            std::span<MeshChild> children) {
            // Metal executes children in creation order, not worker completion order.
            // Only the owner touches the command buffer and the pass's fence chain.
            for (size_t i = 0; i < children.size(); ++i) {
                children[i].draw = [parent renderCommandEncoder];
                if (!children[i].draw) {
                    children = children.first(i);
                    break;
                }
            }
            if (children.empty()) {
                [parent endEncoding];
                throw shader::Error("mesh render encoder");
            }
            order.wait(children.front().draw);
            const bool timing = SubmissionTimes::stamp() != SubmissionTimes::Clock::time_point{};
            auto submitter = timing ? pthread_self() : nullptr;
            dispatch_apply(children.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t i) {
                               @autoreleasepool {
                                   DetailSpan worker(profile.sink, Activity::meshWorker,
                                                     profile.frame, profile.sequence);
                                   auto& child = children[i];
                                   const auto count = pending.draws.size();
                                   auto start = workerClock(submitter);
                                   try {
                                       replayRange(child.draw, pending, i * count / children.size(),
                                                   (i + 1) * count / children.size(), false);
                                   } catch (...) {
                                       child.error = std::current_exception();
                                   }
                                   child.workerNs = workerClock(submitter) - start;
                               }
                           });
            for (size_t i = 0; i + 1 < children.size(); ++i) {
                [children[i].draw endEncoding];
            }
            order.finish(children.back().draw);
            [parent endEncoding];
            for (const auto& child : children) {
                if (child.error) {
                    std::rethrow_exception(child.error);
                }
                meshWorkerNs += child.workerNs;
            }
            if (children.size() > 1) {
                ++parallelMeshRuns;
                parallelMeshes += pending.draws.size();
            }
        }
        MTLRenderPassDescriptor* renderPass(MTLRenderPassDescriptor* pass) {
            return samples ? samples->render(pass) : pass;
        }
        void encodeMeshPass(const MeshPass& pending, MTLRenderPassDescriptor* descriptor) {
            descriptor = renderPass(descriptor);
            // Keep short runs, direct raster and ordered diagnostic labels serial.
            constexpr size_t minDraws = 24, maxChildren = 4;
            auto count = std::min(maxChildren, pending.draws.size() / minDraws);
            if (pending.mesh() && count > 1 && !device.inspectWork_ &&
                !device.backend_.tracesFills() &&
                !device.backend_.traceFails(device.frame_.load(), false)) {
                auto parent = [command parallelRenderCommandEncoderWithDescriptor:descriptor];
                if (parent) {
                    std::array<MeshChild, maxChildren> children;
                    return replayChildren(parent, pending, std::span(children).first(count));
                }
            }
            auto draw = [command renderCommandEncoderWithDescriptor:descriptor];
            if (!draw) {
                throw shader::Error("mesh render encoder");
            }
            order.wait(draw);
            replayRange(draw, pending, 0, pending.draws.size(), true);
            order.finish(draw);
        }
        size_t batchedMeshes = 0, meshRuns = 0;
        size_t parallelMeshRuns = 0, parallelMeshes = 0;
        uint64_t meshWorkerNs = 0;
        size_t batchedRaster = 0, rasterRuns = 0;
        bool meshFailure = false;
        void finishMeshes() {
            CpuProfile::Scope timed(profile, CpuProfile::replay);
            if (!meshes.pass) {
                // A failed binding may have appended a partial first draw.
                if (!meshes.bindings.entries.empty() || !meshes.bindings.uses.empty()) {
                    meshes = {};
                }
                return;
            }
            auto pending = std::exchange(meshes, {});
            meshFailure = true;
            if (pending.mesh()) {
                auto gates = computeEncoder(false);
                encodeFilters(gates, pending.filters);
                endCompute();
            }
            order.barrier();
            auto* descriptor = pending.pass->descriptor();
            encodeMeshPass(pending, descriptor);
            if (graph) {
                graph->rendered(command, order, descriptor, pending.draws.size());
            }
            if (pending.mesh()) {
                batchedMeshes += pending.draws.size();
                ++meshRuns;
            } else {
                batchedRaster += pending.draws.size();
                ++rasterRuns;
            }
            meshFailure = false;
        }
        void issueDraw(id<MTLRenderCommandEncoder> draw, const ShaderWork& work, const Batch& batch,
                       const RenderPipeline& render, const RenderVariant& key,
                       const BufferSlice* captured = nullptr) {
            auto issuePass = [&] {
                if (batch.count) {
                    drawBatch(draw, work, batch, render.meshThreads());
                } else if (work.kind == ShaderWork::mesh) {
                    dispatchMesh(draw, work, render.meshThreads());
                } else {
                    submit(draw, work, captured);
                }
            };
            issuePass();
            for (auto next : render.remainingPasses(key)) {
                [draw setRenderPipelineState:next];
                issuePass();
            }
        }
        bool batchCompatible(const ShaderWork& work, const Pass& pass,
                             const RenderPipeline& render) {
            if (!batchCandidate(work)) {
                return false;
            }
            // Flush preceding draws before preparing views for a writer or
            // different Metal target, even if its bindings later fail.
            bool safe = readOnly(render.stage(false)) && readOnly(render.stage(true));
            if (meshes.pass && (!safe || *meshes.pass != pass)) {
                finishMeshes();
            }
            return safe;
        }
        struct FragmentReplay {
            const RenderPipeline::Comparison& pair;
            RasterState state;
        };
        std::optional<FragmentReplay> nextComparison(const RenderPipeline& render,
                                                     const ShaderWork& work, const Pass& p) {
            static const auto* enabled = std::getenv("MARTINI_VERIFY_FRAGMENT");
            if (!enabled) {
                return {};
            }
            auto paired = render.comparison(p.key);
            if (!paired || !comparable(work, p, render)) {
                return {};
            }
            auto state = rasterState(work.bindings, p);
            if (!state) {
                return {};
            }
            static const auto limit = [] {
                const auto* count = std::getenv("MARTINI_VERIFY_FRAGMENT_COUNT");
                return PassWindow::number(count ? count : "").value_or(1);
            }();
            std::scoped_lock lock(device.fragmentChecksLock_);
            auto& checked = device.fragmentChecks_[paired->hash];
            if (checked >= limit) {
                return {};
            }
            ++checked;
            return FragmentReplay{*paired, *state};
        }
        struct CheckedDraw {
            MeshDraw item;
            MeshBindings bindings;
        };
        void replayCheck(id<MTLRenderCommandEncoder> draw, const CheckedDraw& captured,
                         const Batch& batch, const Pass& pass) {
            for (const auto& use : captured.bindings.uses) {
                rasterUse(draw, use.resources, use.access, use.stages);
            }
            replayMesh(draw, captured.item, batch, captured.bindings, 0, pass.key);
        }
        static bool comparable(const ShaderWork& work, const Pass& p,
                               const RenderPipeline& render) {
            const auto& settings = work.pipeline->data().program->settings;
            // A second record could overwrite a mismatch from the first.
            if (work.kind != ShaderWork::draw || !work.records.args || work.records.limit != 1 ||
                !p.key.rectangle || p.layers != 1 || p.key.samples != 1 || settings.depth[1] ||
                settings.depth[3] || p.key.colors[0] != MTLPixelFormatRGBA16Float ||
                p.key.colors[1] != MTLPixelFormatR32Uint || render.stage(true).targets != 3 ||
                !readOnly(render.stage(false)) || !readOnly(render.stage(true))) {
                return false;
            }
            if (std::ranges::any_of(std::span(p.colors).subspan(2),
                                    [](id<MTLTexture> tex) { return tex != nil; })) {
                return false;
            }
            for (unsigned i : {0u, 1u}) {
                auto blend = settings.blend.data() + 2 + (settings.blend[1] ? i * 10 : 0);
                if (blend[0] || blend[1] || (blend[9] & 15) != 15 || p.colors[i].width != p.width ||
                    p.colors[i].height != p.height) {
                    return false;
                }
            }
            return true;
        }
        // The two replays cannot alter live colors, depth, indirect counts or
        // shader resources. Resolve bindings once, including inline root words,
        // and use the exact same gated draw for both checks and the guest.
        std::unique_ptr<CheckedDraw> checkFragment(const FragmentReplay& replay,
                                                   const ShaderWork& work, const Pass& p,
                                                   const CompiledWork& prepared, const Batch& batch,
                                                   const auto& textures, const auto& geometry,
                                                   HeapMirror* heap, HeapMirror* pixel) {
            const auto& paired = replay.pair;
            auto name = std::format("MRTVERIFY ps={} frame={} command={} size={}x{}", paired.hash,
                                    device.frame_.load(), profile.sequence, p.width, p.height);
            auto check = std::make_shared<FragmentCheck>();
            if (!check->prepare(command.device, p.width, p.height)) {
                std::fprintf(stderr, "%s status=allocation_error\n", name.c_str());
                return {};
            }
            auto held = std::make_unique<CheckedDraw>(
                MeshDraw{&work, prepared, replay.state, textures, geometry}, MeshBindings{});
            captureDraw(held->item, held->bindings, heap, pixel);
            for (bool candidate : {false, true}) {
                auto scratch = p.descriptor();
                check->attach(scratch, candidate);
                auto draw = [command renderCommandEncoderWithDescriptor:scratch];
                if (!draw) {
                    std::fprintf(stderr, "%s status=encoder_error\n", name.c_str());
                    break;
                }
                draw.label = candidate ? @"Martini MRT candidate" : @"Martini MRT reference";
                order.wait(draw);
                held->item.pipeline.variant = candidate ? paired.candidate : prepared.variant;
                replayCheck(draw, *held, batch, p);
                order.finish(draw);
                order.barrier();
                if (candidate) {
                    [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                        check->report(done, name);
                    }];
                }
            }
            held->item.pipeline.variant = prepared.variant;
            return held;
        }
        void issueImmediate(id<MTLRenderCommandEncoder> draw, const ShaderWork& work,
                            const CompiledWork& prepared, const Pass& p, const Batch& batch,
                            const auto& textures, const auto& geometry, HeapMirror* heap,
                            HeapMirror* fragmentHeap, const auto& tables) {
            const auto& b = work.bindings;
            auto& render = *prepared.render;
            const bool mesh = work.kind == ShaderWork::mesh;
            auto slot = mesh ? StageSlot::mesh : StageSlot::vertex;
            [draw setRenderPipelineState:prepared.variant];
            render.bind(draw, work.pipeline->data().program->settings);
            rasterResources(draw, b, render, mesh);
            for (size_t i = 0; i < textures.size(); i++) {
                [draw setFragmentTexture:textures[i] atIndex:i];
            }
            geometryTextures(draw, geometry, mesh);
            bindRasterHeap(draw, heap, render.stage(false), slot);
            bindRasterHeap(draw, fragmentHeap, render.stage(true), StageSlot::fragment);
            buffers(draw, work, render.stage(false), slot);
            buffers(draw, work, render.stage(true), StageSlot::fragment);
            for (auto& table : tables) {
                table.bind(draw);
            }
            issueDraw(draw, work, batch, render, p.key);
        }
        void raster(const ShaderWork& work) {
            CpuProfile::Scope timed(profile, CpuProfile::raster);
            auto& data = work.pipeline->data();
            auto& b = work.bindings;
            bool mesh = work.kind == ShaderWork::mesh;
            Pass p;
            if (!targets(work, p)) {
                return;
            }
            if (graph) {
                graph->targets(p.colors, p.depth);
            }
            endBlit();
            auto prepared = compiled(work, p.key);
            if (!prepared) {
                return;
            }
            auto& render = *prepared.render;
            auto& settings = data.program->settings;
            if (mesh != (render.meshThreads() != 0)) {
                throw shader::Error("mesh pipeline mismatch");
            }
            if (graph) {
                graph->outputs(render.stage(true).targets);
            }
            auto compatible = batchCompatible(work, p, render);
            twinTables(b, render.stage(false), &render.stage(true));
            auto textures = sampledImages(b, render.stage(true), fragmentRecords);
            auto geometry = sampledImages(b, render.stage(false), stageRecords);
            if (device.traceInputs_) {
                device.traceInputs(*this, work, textures, true);
                device.traceInputs(*this, work, geometry, false);
            }
            auto heap = prepareHeap(b, render.stage(false));
            auto fragmentHeap = prepareHeap(b, render.stage(true), &render);
            auto tables = fragmentTables(b, render.stage(true));
            auto paired = nextComparison(render, work, p);
            if (!paired && compatible && canBatch(work) &&
                noFeedback(p, textures, geometry, heap, fragmentHeap)) {
                return queueMesh(work, p, std::move(prepared), std::move(textures),
                                 std::move(geometry), heap, fragmentHeap);
            }
            finishMeshes();
            auto batch = records(work);
            order.barrier();
            std::unique_ptr<CheckedDraw> checked;
            if (paired) {
                checked = checkFragment(*paired, work, p, prepared, batch, textures, geometry, heap,
                                        fragmentHeap);
            }
            auto* descriptor = p.descriptor();
            descriptor = renderPass(descriptor);
            auto draw = [command renderCommandEncoderWithDescriptor:descriptor];
            if (!draw) {
                throw shader::Error("failed to create encoder");
            }
            order.wait(draw);
            {
                struct Finish {
                    id<MTLRenderCommandEncoder> enc;
                    EncoderOrder& fences;
                    ~Finish() {
                        fences.finish(enc);
                    }
                } finish{draw, order};
                device.labelWork(draw, *data.program, pipelineLabels);
                if (checked) {
                    replayCheck(draw, *checked, batch, p);
                } else if (auto viewport = rasterState(b, p)) {
                    viewport->bind(draw, !b.raster->scissors.empty());
                    issueImmediate(draw, work, prepared, p, batch, textures, geometry, heap,
                                   fragmentHeap, tables);
                } else {
                    return;
                }
            }
            if (graph) {
                graph->rendered(command, order, descriptor);
            }
            finishByteOr();
            ++drawCount;
            publishTwins();
            markAttachments(b, settings);
        }
        static void markAttachments(const Bindings& b, const GraphicsSettings& settings) {
            for (auto& color : b.raster->colors) {
                if (color.resource) {
                    gpuWritten(color.resource->data());
                }
            }
            if (b.raster->depth.resource && (settings.depth[1] || settings.depth[3])) {
                gpuWritten(b.raster->depth.resource->data());
            }
        }
        const SlotView& descriptor(uint64_t at, const shader::BufferBinding& ref) {
            auto view = entryView(at);
            if (!view) {
                throw shader::Error(std::format("unresolved compute descriptor slot {} offset {}",
                                                ref.slot, ref.offset));
            }
            return *view;
        }
        // native/textures.rs::prepare_with. Only the source and disjoint
        // linear destinations go to workers. The encoder applies ready levels
        // in order and never publishes a partially detiled parent.
        struct PreparedMip {
            TextureAddress addr;
            unsigned level;
            size_t start, pitch, bytes;
            bool ready = false;
        };
        uint64_t probeWorkerNs = 0, mipWorkerNs = 0;
        // dispatch_apply is synchronous, but its workers are not charged to
        // the submit thread. Measure only callbacks running on other threads.
        uint64_t runReaders(auto& batch, size_t count, Activity phase) {
            if (count <= 1) {
                batch.read();
                return 0;
            }
            constexpr size_t limit = 6;
            const bool timing = SubmissionTimes::stamp() != SubmissionTimes::Clock::time_point{};
            auto submitter = timing ? pthread_self() : nullptr;
            std::array<uint64_t, limit> costs{};
            auto* times = costs.data();
            dispatch_apply(std::min(count, limit),
                           dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                               auto start = workerClock(submitter);
                               DetailSpan worker(profile.sink, phase, profile.frame,
                                                 profile.sequence);
                               batch.read();
                               times[i] = workerClock(submitter) - start;
                           });
            uint64_t sum = 0;
            for (auto cpu : costs) {
                sum += cpu;
            }
            return sum;
        }
        struct PrepareMips {
            uint32_t format;
            std::span<const uint8_t> snapshot;
            std::span<PreparedMip> jobs;
            std::span<uint8_t> output;
            std::atomic_size_t next = 0;
            void read() {
                for (size_t n = next++; n < jobs.size(); n = next++) {
                    auto& job = jobs[n];
                    job.ready = detileHostTexture(job.addr, format, snapshot,
                                                  output.subspan(job.start, job.bytes), job.pitch);
                }
            }
        };
        std::vector<uint8_t> mipScratch{};
        static void replaceMip(id<MTLTexture> tex, const PreparedMip& job, unsigned n,
                               const uint8_t* src) {
            const auto& addr = job.addr;
            auto pitch = job.pitch;
            auto slice = pitch * addr.height;
            auto depth = tex.textureType == MTLTextureType3D ? addr.depth : 1u;
            auto width = std::max(tex.width >> n, 1UL), height = std::max(tex.height >> n, 1UL);
            if (!transferNeed(textureBlock(tex.pixelFormat), {width, height, depth}, pitch, slice,
                              job.bytes / tex.arrayLength)) {
                throw shader::Error("undersized texture upload");
            }
            auto region = MTLRegionMake3D(0, 0, 0, width, height, depth);
            bool line =
                tex.textureType == MTLTextureType1D || tex.textureType == MTLTextureType1DArray;
            for (unsigned k = 0; k < tex.arrayLength; k++) {
                [tex replaceRegion:region
                       mipmapLevel:n
                             slice:k
                         withBytes:src + k * slice
                       bytesPerRow:line ? 0 : pitch
                     bytesPerImage:line ? 0 : slice];
            }
        }
        void blitMip(id<MTLTexture> tex, const PreparedMip& job, unsigned n, id<MTLBuffer> buf,
                     WatchedRows::Band rows, unsigned block) {
            const auto& addr = job.addr;
            auto pitch = job.pitch;
            auto slice = pitch * addr.height;
            if (!blit) {
                beginBlit();
            }
            if (!blit) {
                throw shader::Error("texture upload blit");
            }
            auto depth = tex.textureType == MTLTextureType3D ? addr.depth : 1u;
            auto start = rows.first * block;
            auto height =
                std::min<NSUInteger>(std::max(tex.height >> n, 1UL) - start, rows.count * block);
            auto width = std::max(tex.width >> n, 1UL);
            auto span = job.bytes / tex.arrayLength;
            if (rows.first >= addr.height || rows.first * pitch >= span ||
                !transferNeed(textureBlock(tex.pixelFormat), {width, height, depth}, pitch, slice,
                              span - rows.first * pitch)) {
                throw shader::Error("undersized texture blit");
            }
            auto size = MTLSizeMake(width, height, depth);
            for (unsigned k = 0; k < tex.arrayLength; k++) {
                [blit copyFromBuffer:buf
                           sourceOffset:job.start + k * slice + rows.first * pitch
                      sourceBytesPerRow:pitch
                    sourceBytesPerImage:depth > 1 ? slice : 0
                             sourceSize:size
                              toTexture:tex
                       destinationSlice:k
                       destinationLevel:n
                      destinationOrigin:MTLOriginMake(0, start, 0)];
            }
        }
        static WatchedRows::Band uploadRows(Payload& data, const PreparedMip& job,
                                            const uint8_t* src) {
            const auto& d = data.resource;
            const auto& addr = job.addr;
            if (job.level || d.dimension != 3 || d.depth != 1 || d.flags & 7 ||
                data.probe.residentBytes > TextureProbe::wholeLimit) {
                return {0, addr.height};
            }
            return data.probe.rows.compare(src, job.pitch, size_t(addr.width) * addr.bytes,
                                           addr.height);
        }
        void applyMips(Payload& data, id<MTLTexture> tex, std::span<const uint8_t> snapshot,
                       std::span<PreparedMip> batch, size_t bytes, bool direct) {
            if (batch.empty()) {
                return;
            }
            id<MTLBuffer> buf = nil;
            if (direct) {
                mipScratch.resize(bytes);
            } else {
                buf = allocateBuffer(device.metal_, device.events_, Owner::upload, bytes);
                if (!buf) {
                    throw shader::Error("texture staging memory");
                }
            }
            auto* dst = direct ? mipScratch.data() : static_cast<uint8_t*>(buf.contents);
            PrepareMips mips{data.resource.format, snapshot, batch, {dst, bytes}};
            mipWorkerNs +=
                runReaders(mips, bytes >= (1u << 20) ? batch.size() : 1, Activity::mipWorker);
            if (!std::ranges::all_of(batch, &PreparedMip::ready)) {
                throw shader::Error("swizzle outside texture");
            }
            for (const auto& job : batch) {
                auto hostLevel = job.level - data.droppedLevels;
                auto rows = uploadRows(data, job, dst + job.start);
                if (direct) {
                    replaceMip(tex, job, hostLevel, dst + job.start);
                } else {
                    blitMip(tex, job, hostLevel, buf, rows,
                            copyElement(data.resource.format).block);
                }
                data.probe.uploaded |= 1u << job.level;
                if (device.events_) {
                    const auto& addr = job.addr;
                    device.events_->upload(size_t(addr.width) * addr.bytes * rows.count *
                                           addr.depth);
                }
            }
            if (mipScratch.capacity() > (8u << 20)) {
                std::vector<uint8_t>{}.swap(mipScratch);
            }
        }
        PreparedMip prepareMip(const Payload& data, id<MTLTexture> tex, const TextureLayout& layout,
                               unsigned n, bool direct) const {
            auto addr = textureAddressForConsole(data.resource, layout, 0, n, probes.seriesX);
            if (!addr.width || !addr.height || !addr.depth || !addr.bytes ||
                addr.bytes > layout.size || tex.arrayLength > addr.depth) {
                throw shader::Error("unknown compute texture swizzle");
            }
            size_t pitch = size_t(addr.width) * addr.bytes;
            if (!direct) {
                pitch = (pitch + 255) & ~size_t(255);
            }
            if (pitch > SIZE_MAX / addr.height / addr.depth) {
                throw shader::Error("texture size overflow");
            }
            return {addr, n, 0, pitch, pitch * addr.height * addr.depth};
        }
        // A pool-backed source is one continuous allocation. The retained
        // pointer is an alias of host-owned memory, never a guest address.
        struct PoolSource {
            std::shared_ptr<uint8_t> bytes;
            size_t length, offset;
        };
        using PoolEntry = PoolUpload<PoolSource, id<MTLTexture>>;
        struct DetileArgs {
            uint64_t start, limit, destination;
            uint32_t row, bytes, blockW, blockH, shift, blocks, tailX, tailY, baseXor,
                rotateNibbles;
            std::array<uint32_t, 12> xBits, yBits;
        };
        static_assert(sizeof(DetileArgs) == 160);
        struct DetileRegion {
            id<MTLBuffer> source;
            id<MTLTexture> dest;
            DetileMip mip;
            DetileArgs params;
        };
        id<MTLBuffer> detileScratch = nil;
        PoolSource detileSource(uint64_t at, size_t size) {
            auto& pool = poolMaps->ranges;
            auto it = std::ranges::upper_bound(pool, at, {}, &Host::GpuMapping::address);
            if (it == pool.begin()) {
                return {};
            }
            const auto& range = *--it;
            auto offset = at - range.address;
            if (offset >= range.size || size > range.size - offset) {
                return {};
            }
            return {range.backing, range.size, offset};
        }
        id<MTLBuffer> detileBuffer(const PoolEntry& entry, size_t& offset) {
            auto storage = entry.buffer.bytes;
            auto base = reinterpret_cast<uintptr_t>(storage.get());
            auto ptr = reinterpret_cast<uintptr_t>(entry.title);
            auto page = vm_page_size;
            if (!base || ptr < base || ptr - base >= entry.buffer.length || (base % page)) {
                return nil;
            }
            offset = (ptr - base) % page;
            auto start = ptr - base - offset;
            auto available = (entry.buffer.length - start) / page * page;
            if (offset > available || entry.plan.tiledSize > available - offset) {
                return nil;
            }
            auto length = (offset + entry.plan.tiledSize + page - 1) / page * page;
            if (length > device.metal_.maxBufferLength) {
                return nil;
            }
            return [device.metal_ newBufferWithBytesNoCopy:storage.get() + start
                                                    length:length
                                                   options:MTLResourceStorageModeShared
                                               deallocator:^(void*, NSUInteger) { (void)storage; }];
        }
        bool detileRegions(const PoolEntry& entry, std::vector<DetileRegion>& regions,
                           size_t& size) {
            size_t offset = 0;
            auto src = detileBuffer(entry, offset);
            auto tex = entry.texture;
            const auto& p = entry.plan;
            auto format = textureBlock(tex.pixelFormat);
            if (!src || p.elementBytes != format.bytes || !p.blockW || !p.blockH) {
                return false;
            }
            for (const auto& mip : p.mips) {
                auto row = (size_t(mip.elemW) * p.elementBytes + 255) & ~size_t(255);
                auto bytes = row * mip.elemH;
                if (mip.hostMip >= tex.mipmapLevelCount || mip.hostSlice >= tex.arrayLength ||
                    row > UINT32_MAX || bytes > device.metal_.maxBufferLength - size ||
                    !transferNeed(format, {mip.texW, mip.texH, 1}, row, 0, bytes)) {
                    return false;
                }
                DetileArgs args{offset + mip.srcOffset,
                                offset + p.tiledSize,
                                size,
                                uint32_t(row),
                                p.elementBytes,
                                p.blockW,
                                p.blockH,
                                p.blockLog2,
                                mip.pitchBlocks,
                                mip.tailX,
                                mip.tailY,
                                mip.baseXor,
                                p.rotateB4G4R4A4,
                                p.xBits,
                                p.yBits};
                regions.push_back({src, tex, mip, args});
                size += bytes;
            }
            return true;
        }
        bool detileBatch(std::span<const PoolEntry> uploads) {
            std::vector<DetileRegion> regions;
            size_t size = 0;
            for (const auto& entry : uploads) {
                if (!detileRegions(entry, regions, size)) {
                    return false;
                }
            }
            if (!size) {
                return true;
            }
            auto state = device.detileState();
            if (!state) {
                return false;
            }
            if (detileScratch.length < size) {
                detileScratch = allocateBuffer(device.metal_, device.events_, Owner::upload, size);
            }
            if (!detileScratch) {
                return false;
            }
            end();
            auto enc =
                samples ? [command computeCommandEncoderWithDescriptor:samples->compute(
                                                                           MTLDispatchTypeSerial)]
                        : [command computeCommandEncoder];
            if (!enc) {
                return false;
            }
            order.wait(enc);
            enc.label = @"Texture detile";
            [enc setComputePipelineState:state];
            [enc setBuffer:detileScratch offset:0 atIndex:1];
            for (const auto& region : regions) {
                [enc setBuffer:region.source offset:0 atIndex:0];
                [enc setBytes:&region.params length:sizeof(DetileArgs) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(region.mip.elemW, region.mip.elemH, 1)
                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            }
            order.finish(enc);
            order.barrier();
            beginBlit();
            if (!blit) {
                return false;
            }
            for (const auto& region : regions) {
                const auto& mip = region.mip;
                [blit copyFromBuffer:detileScratch
                           sourceOffset:region.params.destination
                      sourceBytesPerRow:region.params.row
                    sourceBytesPerImage:0
                             sourceSize:MTLSizeMake(mip.texW, mip.texH, 1)
                              toTexture:region.dest
                       destinationSlice:mip.hostSlice
                       destinationLevel:mip.hostMip
                      destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
            return true;
        }
        bool tryPoolDetile(Payload& data, id<MTLTexture> tex, const TextureLayout& layout,
                           std::span<const uint8_t> snapshot) {
            const auto& desc = data.resource;
            if (data.probe.sparse || data.probe.first > data.droppedLevels ||
                layout.size < (16u << 10) || desc.dimension != 3 || desc.samples != 1 ||
                desc.layout == 1 || depthFormat(tex.pixelFormat)) {
                return false;
            }
            auto source = detileSource(data.address, layout.size);
            if (!source.bytes) {
                return false;
            }
            auto plan = DetilePlan::build(desc, layout, snapshot, data.droppedLevels,
                                          data.probe.uploaded, probes.seriesX);
            if (!plan) {
                return false;
            }
            if (textureWrittenSince(data.probe.cursor, data.address, layout.size)) {
                data.probe.forceWhole = true;
                return false;
            }
            PoolEntry entry{source, source.bytes.get() + source.offset, tex, std::move(*plan)};
            if (!detileBatch({&entry, 1})) {
                return false;
            }
            data.probe.rows.last.clear();
            data.probe.uploaded |= entry.plan.uploaded;
            if (device.events_) {
                for (auto& mip : entry.plan.mips) {
                    device.events_->upload(size_t(mip.elemW) * mip.elemH * entry.plan.elementBytes);
                }
            }
            return true;
        }
        void uploadChanged(Payload& data, id<MTLTexture> tex, const TextureLayout& layout,
                           std::span<const uint8_t> snapshot, bool direct) {
            if (tryPoolDetile(data, tex, layout, snapshot)) {
                return;
            }
            const auto& probe = data.probe;
            std::vector<PreparedMip> jobs;
            size_t bytes = 0;
            constexpr size_t limit = 256u << 20;
            for (unsigned n = std::max(probe.first, data.droppedLevels); n < layout.levels; ++n) {
                if (!(probe.uploaded & (1u << n)) && zeroTextureLevel(layout, n, snapshot)) {
                    continue;
                }
                auto job = prepareMip(data, tex, layout, n, direct);
                if (bytes && (bytes >= limit || job.bytes > limit - bytes)) {
                    applyMips(data, tex, snapshot, jobs, bytes, direct);
                    jobs.clear();
                    bytes = 0;
                }
                job.start = bytes;
                bytes += job.bytes;
                jobs.push_back(job);
            }
            applyMips(data, tex, snapshot, jobs, bytes, direct);
        }
        // A finer placement can replace the parent while an earlier draw
        // still reads a cached view. Account that allocation until retirement.
        uint64_t serial = ++device.syncSerial_;
        std::vector<std::shared_ptr<TextureCharge>> usedTextures{};
        void retainTexture(const std::shared_ptr<TextureCharge>& charge) {
            if (charge && charge->retainedBy.load(std::memory_order_relaxed) != serial) {
                usedTextures.push_back(charge);
                charge->retainedBy.store(serial, std::memory_order_relaxed);
            }
        }
        bool alreadyChecked(Payload& data, unsigned firstShown) const {
            return std::exchange(data.checkedBy, serial) == serial && data.probe.loaded &&
                   firstShown >= data.probe.first;
        }
        ProbeRound makeProbeRound() {
            ProbeRound round{serial, device.frame_.load(),
                             device.host_.runtime().console() == GameRuntime::Console::seriesX};
            static const bool sharing = ProbeRound::enabled("MARTINI_PROBE_PER_FRAME");
            if (sharing) {
                round.shared = &device.probeTimes_;
                round.allowance = round.shared->reserve(round.frame, 0);
            }
            return round;
        }
        ProbeRound probes = makeProbeRound();
        void touchTexture(Payload& data, bool heapRead, bool unordered) {
            data.used = std::max(data.used, serial);
            if (heapRead) {
                data.heapRead = std::max(data.heapRead, serial);
            }
            data.everUnordered |= unordered;
            retainTexture(data.textureBytes);
        }
        static bool dirtyWatch(const TextureProbe& probe) {
            return probe.watch && probe.watch->dirty.load(std::memory_order_acquire);
        }
        bool checkMemory(Payload& data, unsigned firstShown, bool finalSync) {
            auto& probe = data.probe;
            // An unowned placed SRV can be the only description of CPU-written
            // D16/D32 data. Its single plane matches the Metal texel exactly;
            // combined depth/stencil and real depth targets must stay GPU-only.
            auto format = data.texture.pixelFormat;
            bool placedDepth = data.placedView && (format == MTLPixelFormatDepth32Float ||
                                                   format == MTLPixelFormatDepth16Unorm);
            if ((data.gpuOwned && !finalSync) || (depthFormat(format) && !placedDepth)) {
                probe.watch.reset();
                return false;
            }
            if (!probe.targetBaseline && !alreadyChecked(data, firstShown)) {
                // placed_again: the title can rewrite the bytes directly
                // between submissions without issuing a mapped write.
                if (data.placedView && probe.loaded) {
                    probe.forceWhole |= probe.residentBytes <= (64u << 10);
                    probe.hotUntil = std::max(probe.hotUntil, serial + 600);
                    probe.lastFrame = 0;
                }
                return true;
            }
            if (dirtyWatch(probe) || probe.forceWhole) {
                return true;
            }
            if (!textureWrittenSince(probe.cursor, data.address, probe.residentBytes)) {
                return false;
            }
            probe.forceWhole = true;
            return true;
        }
        struct WatchTrace {
            using Key = std::tuple<uint32_t, uint64_t, uint32_t, bool, bool, bool>;
            std::mutex lock;
            std::map<Key, uint64_t> counts;
            uint64_t uploads = 0, dirty = 0, fresh = 0, logged = 0;
            void record(const Payload& data) {
                std::scoped_lock guard(lock);
                auto& d = data.resource;
                bool unloaded = !(d.flags & 3) && !data.probe.uploads;
                ++counts[{d.format, d.width, d.height, bool(d.flags & 3), bool(d.flags & 4),
                          unloaded}];
                ++uploads;
                if (d.dimension == 3 && d.width == 853 && d.height == 480 && d.format == 26) {
                    ++(unloaded ? fresh : dirty);
                }
                if (!logged || now() - logged >= 5000000000) {
                    summary();
                }
            }
            void summary() {
                logged = now();
                std::vector<std::pair<uint64_t, Key>> top;
                for (auto& [key, count] : counts) {
                    top.emplace_back(count, key);
                }
                std::ranges::sort(top, std::greater{});
                std::fprintf(stderr,
                             "watch uploads=%llu f26_853x480_watch_dirty=%llu unloaded=%llu",
                             uploads, dirty, fresh);
                for (auto& [count, key] : top | std::views::take(16)) {
                    auto [fmt, w, h, rt, uav, unloaded] = key;
                    std::fprintf(stderr, " f%u:%llux%u:rt=%d:uav=%d:%s=%llu", fmt, w, h, rt, uav,
                                 unloaded ? "unloaded" : "watch-dirty", count);
                }
                std::fputc('\n', stderr);
            }
        };
        static void noteUpload(const Payload& data) {
            static const bool watch = std::getenv("MARTINI_TRACE_WATCH");
            if (watch) {
                static WatchTrace trace;
                trace.record(data);
            }
        }
        // An Execute shares only layout math. Standalone encoders own their
        // plans for the same lifetime as the synchronous jobs borrowing them.
        NamedPlans localPlans{};
        TexturePlan& texturePlan(const ResourceDesc& desc) {
            return (submitResources ? submitResources->textures : localPlans).forResource(desc);
        }
        struct TextureJob {
            Payload& data;
            id<MTLTexture> texture;
            const TextureLayout& layout;
            ResourceDesc desc;
            uint64_t address;
            TextureProbe next;
            uint64_t writes;
            bool direct;
            std::unique_ptr<uint8_t[]> snapshot{};
            bool changed = false;
            bool error = false;
            UploadPin lease{};
            std::unique_ptr<ResidentTexture> source{};
            bool verified = false;
            bool revoked() const {
                return source ? source->current.expired() : verified && lease.current.expired();
            }
            bool matches() const {
                if (source) {
                    return next.resident && next.resident->extent == layout.size &&
                           next.resident->full == next.full && next.resident->matches(*source);
                }
                return lease.backing && !lease.current.expired() &&
                       textureHash({lease.backing.get(), next.residentBytes}) == next.full;
            }
            void prepare(uint64_t submission) {
                // No Metal or mutable device state on the readers. The watch
                // sees a new baseline only after the parent is revalidated.
                next.watch.reset();
                verified = matches();
                if (verified) {
                    std::atomic_thread_fence(std::memory_order_acq_rel);
                    if (!revoked()) {
                        next.skipped = 0;
                        next.unchanged();
                        return;
                    }
                    verified = false;
                }
                // Materialize a dense image only for a new upload candidate.
                // A missing physical run is not proof of an unreadable page.
                // A pinned sparse image needs zeros in the gaps. A direct
                // read fills the whole span, including any unreadable pages.
                snapshot = source ? std::make_unique<uint8_t[]>(layout.size)
                                  : std::make_unique_for_overwrite<uint8_t[]>(layout.size);
                std::span bytes(snapshot.get(), layout.size);
                if (source) {
                    for (const auto& part : source->pieces) {
                        std::memcpy(bytes.data() + part.offset, part.bytes.get(), part.size);
                    }
                    std::atomic_thread_fence(std::memory_order_acq_rel);
                    if (revoked()) {
                        source.reset();
                    }
                }
                if (!source) {
                    next.sparse = !TextureProbe::read(address, bytes, next.sparse);
                }
                changed = next.compare(desc, layout, address, bytes, submission, source.get());
            }
        };
        std::shared_ptr<ProbeReads> nextReads{};
        template <class Pin>
        bool probeDue(Payload& data, const TextureLayout& layout,
                      const std::shared_ptr<Object>& owner, Pin&& pin) {
            auto& probe = data.probe;
            if (probe.requiresCopy(layout, data.address, probes, dirtyWatch(probe))) {
                return true;
            }
            if (!owner || !asyncProbes()) {
                return probe.due(data.resource, layout, data.address, probes, pin);
            }
            if (nextReads) {
                nextReads->jobs.push_back(
                    {owner, data.resource, data.address, data.writeSerial, probe});
                auto& snapshot = nextReads->jobs.back().next;
                snapshot.watch.reset();
                snapshot.rows = {};
            }
            return false;
        }
        std::optional<TextureJob> textureJob(Payload& data, id<MTLTexture> tex, unsigned firstShown,
                                             const std::shared_ptr<Object>& owner = {},
                                             bool finalSync = false) {
            if (!checkMemory(data, firstShown, finalSync)) {
                return {};
            }
            auto& probe = data.probe;
            auto& plan = texturePlan(data.resource);
            const auto& full = plan.backing(data.resource);
            if (!plan.ready || full.count != 1 || full.size > device.metal_.maxBufferLength) {
                throw shader::Error("unsupported texture layout");
            }
            auto [first, bytes] = full.residentMips(std::min(firstShown, probe.first));
            const auto& layout = plan.resident(bytes);
            bool direct = probe.first == UINT32_MAX && tex.storageMode == MTLStorageModeShared;
            if (first < probe.first) {
                probe.first = first;
                probe.loaded = false;
            }
            if (!depthFormat(tex.pixelFormat)) {
                device.textureScanner_.follow(probe, data.address, layout.size,
                                              data.resource.flags & 1);
            }
            UploadPin lease{};
            bool tryPin =
                owner && probe.loaded && !probe.sparse && probe.residentBytes == layout.size;
            auto pin = [&] {
                if (std::exchange(tryPin, false)) {
                    lease = device.namedLease(data.address, layout.size);
                }
                return &lease;
            };
            if (!probeDue(data, layout, owner, pin)) {
                return {};
            }
            pin();
            TextureJob job{data,         tex,   layout,           data.resource,
                           data.address, probe, data.writeSerial, direct};
            job.lease = std::move(lease);
            if (owner && probe.loaded && probe.sparse) {
                job.source = ResidentTexture::acquire(device.host_, data.address, layout.size);
            }
            return job;
        }
        void applyTexture(TextureJob& job) {
            auto& data = job.data;
            auto& probe = data.probe;
            job.next.watch = probe.watch;
            probe = std::move(job.next);
            if (probe.watch) {
                probe.watch->saw(probe.full, probe.sparse);
            }
            if (!job.changed) {
                return;
            }
            Interval timer(device.events_.get(), Stage::upload, device.frame_.load());
            probe.loaded = false;
            controlEvent(data, "upload");
            uploadChanged(data, job.texture, job.layout, {job.snapshot.get(), job.layout.size},
                          job.direct);
            noteUpload(data);
            ++probe.uploads;
            probe.targetBaseline = false;
            probe.loaded = true;
            if (data.twin) {
                data.twin->newer = data.twin->primary;
            }
        }
        void initializeTexture(Payload& data, id<MTLTexture> tex, unsigned firstShown = 0,
                               bool heapRead = false, bool unordered = false) {
            std::scoped_lock lock(data.lock);
            controlEvent(data, unordered ? "bind-uav" : "bind");
            touchTexture(data, heapRead, unordered);
            if (auto job = textureJob(data, tex, firstShown)) {
                job->prepare(serial);
                applyTexture(*job);
            }
        }
        struct NamedTexture {
            std::shared_ptr<Object> owner;
            unsigned first;
            bool unordered;
        };
        static bool namedView(const DescriptorViews::View& v) {
            if (!v.placed() && v.kind != DescriptorViews::shader &&
                v.kind != DescriptorViews::unordered) {
                return false;
            }
            return v.imageRange().has_value() && !nullImage(v) &&
                   (!v.placed() || (v.words[0] >= 2 && v.words[0] <= 4 && v.placementAddress()));
        }
        void namedTextures(std::vector<NamedTexture>& names, const auto& views) {
            // Retry-only views can merge with one another, never with a
            // current request (which wins even if its first mip is coarser).
            auto start = names.size();
            names.reserve(start + views.size());
            for (const auto& v : views) {
                if (!namedView(v)) {
                    continue;
                }
                auto range = v.imageRange();
                auto obj = device.imageObject(v, v.isUav());
                if (!obj || obj->methods != device.resources_.data() ||
                    obj->data().resource.dimension < 2) {
                    continue;
                }
                auto owner = textureOwner(obj);
                auto& index = owner->data().textureRows.forCommand(serial).request;
                auto first = owner->data().sampledPlacement && !v.isUav() ? range->first : 0;
                if (index == UINT32_MAX) {
                    names.push_back({std::move(owner), first, v.isUav()});
                    index = names.size() - 1;
                } else if (index >= start) {
                    auto& named = names[index];
                    named.first = std::min(named.first, first);
                    named.unordered |= v.isUav();
                }
            }
        }
        struct TextureBatch {
            std::span<TextureJob> jobs;
            uint64_t serial;
            std::atomic_size_t next = 0;
            void read() {
                for (;;) {
                    auto n = next.fetch_add(1, std::memory_order_relaxed);
                    if (n >= jobs.size()) {
                        return;
                    }
                    try {
                        jobs[n].prepare(serial);
                    } catch (...) {
                        jobs[n].error = true;
                    }
                }
            }
        };
        void syncApply(TextureJob& job) {
            auto& data = job.data;
            std::scoped_lock lock(data.lock);
            auto& probe = data.probe;
            if (job.revoked() || job.error || data.gpuOwned || data.texture != job.texture ||
                data.address != job.address || job.writes != data.writeSerial ||
                probe.uploads != job.next.uploads || probe.first != job.next.first ||
                probe.forceWhole ||
                textureWrittenSince(job.next.cursor, data.address, job.layout.size)) {
                data.checkedBy = 0;
                probe.forceWhole = true;
                return;
            }
            applyTexture(job);
        }
        void syncBatch(std::vector<TextureJob>& jobs) {
            if (jobs.empty()) {
                return;
            }
            TextureBatch batch{jobs, serial};
            probeWorkerNs += runReaders(batch, jobs.size(), Activity::textureWorker);
            for (auto& job : jobs) {
                try {
                    syncApply(job);
                } catch (const shader::Error&) {
                    // A speculative slot may never be used by this list. Its
                    // first actual binding reports any persistent refusal.
                    retryTexture(job.data);
                }
            }
            jobs.clear();
        }
        void retryTexture(Payload& data) {
            std::scoped_lock lock(data.lock);
            data.checkedBy = 0;
            data.probe.forceWhole = true;
        }
        std::optional<TextureJob> namedJob(const NamedTexture& name) {
            try {
                return prepareOwner(name);
            } catch (const shader::Error&) {
                retryTexture(name.owner->data());
                return {};
            }
        }
        std::optional<TextureJob> prepareOwner(const NamedTexture& name) {
            auto& data = name.owner->data();
            if (name.first >= mipCount(data.resource) || !data.address ||
                data.resource.samples > 1) {
                return {};
            }
            auto tex = device.texture(data, targetStorageFormat(data.resource),
                                      droppedMips(data, name.first));
            std::scoped_lock lock(data.lock);
            if (data.texture != tex || !data.blockSource.expired()) {
                return {};
            }
            touchTexture(data, false, name.unordered);
            return textureJob(data, tex, name.first, name.owner);
        }
        // The default ownership transfer occurs after the next memory sync. Keep
        // the GPU copy authoritative for all other binds, including aliases.
        void takeDispatchWrites() {
            auto writes = std::exchange(device.dispatchWrites_, {});
            for (const auto& [key, write] : writes) {
                if (auto owner = write.owner.lock()) {
                    syncDispatch(owner->data(), write);
                }
            }
        }
        void syncDispatch(Payload& data, const DispatchWrite& write) {
            std::scoped_lock lock(data.lock);
            if (!write.matches(data) || !data.gpuOwned || !data.probe.loaded || data.barrierOwned) {
                return;
            }
            if (auto job = textureJob(data, data.texture, data.probe.first, {}, true)) {
                job->prepare(serial);
                applyTexture(*job);
            }
            data.probe.watch.reset();
        }
        void takeProbes() {
            if (!asyncProbes()) {
                return;
            }
            auto& current = device.runningProbes_;
            if (current && !current->ready.load(std::memory_order_acquire)) {
                return;
            }
            if (current) {
                for (auto& job : current->jobs) {
                    job.apply();
                }
                current.reset();
            }
            static const bool once = ProbeRound::enabled("MARTINI_PROBE_ONCE_A_FRAME", true);
            if (!once || !probes.frame || probes.frame != device.lastProbeFrame_) {
                nextReads = std::make_shared<ProbeReads>();
            }
        }
        void handOverProbes() {
            auto batch = std::move(nextReads);
            if (!batch || batch->jobs.empty()) {
                return;
            }
            device.runningProbes_ = batch;
            device.lastProbeFrame_ = probes.frame;
            auto round = probes;
            round.shared = nullptr;
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                auto budget = round;
                for (auto& job : batch->jobs) {
                    job.read(budget);
                }
                batch->ready.store(true, std::memory_order_release);
            });
        }
        // native/textures.rs::batches, prepare_with, sync_apply. Owners pin
        // named resources through the entire pass, including the last batch.
        void prepareNamedTextures(const DescriptorViews::Selection& selected) {
            takeProbes();
            std::vector<NamedTexture> names;
            namedTextures(names, selected.views | std::views::transform(
                                                      [](auto* v) -> const auto& { return *v; }));
            if (keepPlacedSrv()) {
                auto retry = device.takeWantedViews();
                if (!retry.empty()) {
                    namedTextures(names, retry);
                }
            }
            std::vector<TextureJob> jobs;
            constexpr uint64_t limit = 256ull << 20;
            uint64_t bytes = 0;
            for (const auto& name : names) {
                auto job = namedJob(name);
                if (!job) {
                    continue;
                }
                if (bytes && (bytes >= limit || job->layout.size > limit - bytes)) {
                    syncBatch(jobs);
                    bytes = 0;
                }
                bytes += job->layout.size;
                jobs.push_back(std::move(*job));
            }
            handOverProbes();
            syncBatch(jobs);
        }
        id<MTLTexture> imageTexture(const DescriptorViews::View& v,
                                    const shader::ImageBinding& ref) {
            // A dynamically indexed heap slot may be an SRV on a path that
            // never stores. Match indexedTexture: never grant it write access.
            if (ref.origin.heap && ref.writable && !v.isUav()) {
                return nil;
            }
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
            // Native atomics request ShaderAtomic when creating a UINT parent.
            // Metal need not report that creation hint back in texture.usage.
            if (old.pixelFormat == pixelFormat(format)) {
                return old;
            }
            if (!canView(old.pixelFormat, pixelFormat(format))) {
                throw shader::Error("incompatible atomic texture format");
            }
            auto source = [old newTextureViewWithPixelFormat:pixelFormat(format)];
            if (!blit) {
                beginBlit();
            }
            if (!source || !blit || data.droppedLevels) {
                throw shader::Error("incompatible atomic UAV backing");
            }
            retainTexture(data.textureBytes);
            auto probe = data.probe;
            device.allocateTexture(data, format, 0);
            data.probe = probe;
            [blit copyFromTexture:source toTexture:data.texture];
            return data.texture;
        }
        bool poolMapped(uint64_t at, uint64_t length) {
            auto& pool = poolMaps->ranges;
            auto pos = std::ranges::upper_bound(pool, at, {}, &Host::GpuMapping::address);
            if (pos != pool.end() && pos->address - at < length) {
                return true;
            }
            return pos != pool.begin() && at - pos[-1].address < pos[-1].size;
        }
        struct TextureAlias {
            std::shared_ptr<Object> owner;
            uint64_t bytes, guestCursor = 0, ownerCursor = 0;
            bool modified(uint64_t guest) {
                auto source = owner->data().address;
                bool changed = textureWrittenSince(guestCursor, guest, bytes);
                if (source != guest) {
                    changed |= textureWrittenSince(ownerCursor, source, bytes);
                }
                return changed;
            }
        };
        std::vector<TextureAlias> textureAliases{};
        std::shared_ptr<Object> canonicalTexture(const std::shared_ptr<Object>& obj,
                                                 TextureOrigin origin, const TextureAlias& local) {
            auto bytes = local.bytes;
            auto& index = device.textureOwners_;
            std::scoped_lock guard(device.textureOwnerLock_);
            auto& data = obj->data();
            if (auto owner = previousOwner(data, origin, bytes, poolMaps->ranges)) {
                return owner;
            }
            if (serial > device.lastOwnerSweep_ + 512) {
                std::erase_if(index, [](const auto& entry) { return entry.second.expired(); });
                device.lastOwnerSweep_ = serial;
            }
            auto [first, last] = index.equal_range(origin);
            for (auto it = first; it != last;) {
                auto owner = it->second.lock();
                if (!owner) {
                    it = index.erase(it);
                    continue;
                }
                const auto& other = owner->data();
                // A shorter mapping can cover another texture at this address.
                // Only invalidate an entry using its own resource extent.
                if (owner == obj) {
                    return owner;
                }
                if (!identicalTexture(other.resource, obj->data().resource)) {
                    ++it;
                    continue;
                }
                if (poolOrigin(poolMaps->ranges, other.address, bytes) != origin) {
                    it = index.erase(it);
                    continue;
                }
                if (!other.gpuOwned || sharePlaced()) {
                    data.alias = {owner, origin, local.guestCursor, local.ownerCursor};
                    return owner;
                }
                ++it;
            }
            index.emplace(origin, obj);
            return obj;
        }
        std::shared_ptr<Object> textureOwner(const std::shared_ptr<Object>& obj) {
            const auto& data = obj->data();
            if (!data.address || (data.resource.flags & 3) ||
                depthFormat(pixelFormat(data.resource.format))) {
                return obj;
            }
            auto& index = obj->data().textureRows.forCommand(serial).alias;
            if (index != UINT32_MAX) {
                auto& alias = textureAliases[index];
                if (alias.owner && !alias.modified(data.address)) {
                    return alias.owner;
                }
                alias.owner.reset();
            }
            auto& plan = texturePlan(data.resource);
            const auto& layout = plan.backing(data.resource);
            if (!plan.ready || !layout.size) {
                return obj;
            }
            TextureAlias alias{obj, layout.size};
            alias.modified(data.address);
            alias.ownerCursor = alias.guestCursor;
            auto origin = poolOrigin(poolMaps->ranges, data.address, layout.size);
            alias.owner = canonicalTexture(obj, origin, alias);
            if (index == UINT32_MAX) {
                textureAliases.push_back(std::move(alias));
                index = textureAliases.size() - 1;
            } else {
                textureAliases[index] = std::move(alias);
            }
            return textureAliases[index].owner;
        }
        unsigned droppedMips(Payload& data, unsigned first) {
            std::scoped_lock lock(data.lock);
            const auto& desc = data.resource;
            if ((desc.flags & 7) || data.gpuOwned || desc.dimension == 4 || desc.samples > 1 ||
                mipCount(desc) < 2 || (data.texture && !data.droppedLevels)) {
                return 0;
            }
            unsigned floor = dropTopMips(desc);
            auto& plan = texturePlan(desc);
            const auto& layout = plan.backing(desc);
            if (!plan.ready || layout.count != 1) {
                return floor;
            }
            if (data.sampledPlacement) {
                floor = std::max(floor, layout.residentMips(first).first);
            }
            if (depthFormat(pixelFormat(targetStorageFormat(desc)))) {
                return floor;
            }
            return mappedLevels(layout, data.address, floor,
                                [&](auto at, auto length) { return poolMapped(at, length); });
        }
        static bool aliasRegion(TextureCopy& copy, const ResourceDesc& from, const ResourceDesc& to,
                                unsigned mip) {
            CopyLocation location{};
            location.footprint.offset = mip;
            if (!copy.source.describe(location, from) || !copy.dest.describe(location, to)) {
                return false;
            }
            const auto& d = copy.dest.footprint;
            const auto& f = copy.source.footprint;
            auto block = copy.dest.element().block;
            return f.width == (d.width + block - 1) / block &&
                   f.height == (d.height + block - 1) / block && copy.region(nullptr);
        }
        void copyAlias(Payload& src, Payload& dst) {
            controlEvent(src, "alias-from");
            controlEvent(dst, "alias-to");
            if (!blit) {
                beginBlit();
            }
            if (!blit) {
                throw shader::Error("placed alias blit");
            }
            auto levels = std::min(mipCount(src.resource), mipCount(dst.resource));
            auto layers = std::min(src.texture.arrayLength, dst.texture.arrayLength);
            for (unsigned n = std::max(src.droppedLevels, dst.droppedLevels); n < levels; ++n) {
                TextureCopy copy{};
                if (!aliasRegion(copy, src.resource, dst.resource, n)) {
                    break;
                }
                copy.source.level -= src.droppedLevels;
                copy.dest.level -= dst.droppedLevels;
                for (unsigned slice = 0; slice < layers; ++slice) {
                    copy.source.slice = copy.dest.slice = slice;
                    id<MTLBuffer> scratch = nil;
                    if (!copy.encode(blit, src.texture, dst.texture, scratch)) {
                        throw shader::Error("placed compressed copy");
                    }
                    countScratch(scratch, Owner::target);
                }
            }
        }
        void syncAlias(Payload& dst) {
            std::shared_ptr<Object> owner;
            {
                std::scoped_lock lock(dst.lock);
                owner = dst.blockSource.lock();
            }
            if (!owner) {
                return;
            }
            auto& src = owner->data();
            std::scoped_lock lock(dst.lock, src.lock);
            if (!src.texture || !src.writeSerial || !src.gpuOwned) {
                return;
            }
            if (src.writeSerial != dst.copiedWrite) {
                dst.aliasDue = serial + 3;
            } else if (dst.aliasSync == serial || serial > dst.aliasDue) {
                return;
            }
            if (!dst.texture || dst.droppedLevels) {
                device.allocateTexture(dst, targetStorageFormat(dst.resource), 0);
            }
            touchTexture(src, false, false);
            copyAlias(src, dst);
            dst.gpuOwned = true;
            dst.copiedWrite = src.writeSerial;
            dst.aliasSync = serial;
            dst.probe.watch.reset();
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
                // Software 64-bit atomics use an ordinary RG32Uint read/write
                // view. They synchronize via buffer 21, not a Metal texture atomic.
                if (!ref.wideAtomic || !shader::useAtomicLocks()) {
                    return atomicTexture(data, format);
                }
            }
            // The first user of a resource does not choose its backing. A
            // comparison read of a colour resource uses a depth twin below.
            return device.texture(data, targetStorageFormat(data.resource),
                                  droppedMips(data, first));
        }
        static void checkTextureUsage(id<MTLTexture> tex, MTLPixelFormat format,
                                      const shader::ImageBinding& ref) {
            if (ref.writable && !(tex.usage & MTLTextureUsageShaderWrite)) {
                throw shader::Error("missing UAV texture usage");
            }
            if (ref.atomic && !(ref.wideAtomic && shader::useAtomicLocks()) &&
                tex.pixelFormat != format) {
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
            static const auto* value = std::getenv("MARTINI_TRACE_FORMATS");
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
            static const auto* extended = std::getenv("MARTINI_IMAGE_FORMATS");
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
                if (heapRead) {
                    return 0;
                }
                throw shader::Error(std::format("unmapped shader view format={}", requested));
            }
            auto format = imageViewFormat(data.resource, requested, ref.comparison, heapRead);
            // A wide atomic operates on the bits of both channels. The same
            // RG32 allocation can still have float views for non-atomic use.
            if (ref.atomic && ref.wideAtomic && v.isUav() && (data.resource.flags & 4) &&
                format == 16) {
                return 17; // RG32_UINT
            }
            if (!format && !ref.comparison &&
                twinView(pixelFormat(targetStorageFormat(data.resource)), v)) {
                return targetStorageFormat(data.resource);
            }
            if (!format && !heapRead) {
                throw shader::Error(
                    std::format("incompatible shader view resource={} requested={} comparison={}",
                                data.resource.format, requested, ref.comparison));
            }
            return format;
        }
        id<MTLTexture> comparisonView(id<MTLTexture> color) {
            auto state = device.comparisonState();
            if (!state || color.textureType != MTLTextureType2D || color.sampleCount != 1) {
                throw shader::Error("unsupported comparison view");
            }
            auto desc = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                             width:color.width
                                            height:color.height
                                         mipmapped:color.mipmapLevelCount > 1];
            desc.mipmapLevelCount = color.mipmapLevelCount;
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            auto depth = [device.metal_ newTextureWithDescriptor:desc];
            if (!depth) {
                throw shader::Error("comparison view allocation");
            }
            end();
            for (uint32_t mip = 0; mip < color.mipmapLevelCount; ++mip) {
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.depthAttachment.texture = depth;
                pass.depthAttachment.level = mip;
                pass.depthAttachment.loadAction = MTLLoadActionDontCare;
                pass.depthAttachment.storeAction = MTLStoreActionStore;
                order.barrier();
                auto draw = [command renderCommandEncoderWithDescriptor:renderPass(pass)];
                if (!draw) {
                    throw shader::Error("comparison view encoder");
                }
                order.wait(draw);
                [draw setRenderPipelineState:state];
                [draw setDepthStencilState:device.comparisonWrite_];
                [draw setFragmentTexture:color atIndex:0];
                [draw setFragmentBytes:&mip length:sizeof(mip) atIndex:0];
                [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                order.finish(draw);
            }
            return depth;
        }
        static bool byteOrView(const DescriptorViews::View& v, const shader::ImageBinding& ref,
                               uint32_t format) {
            return ref.byteOr && ref.atomic && !ref.wideAtomic && !ref.origin.heap && v.isUav() &&
                   format == 62 && ref.dimension == 1;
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
            obj = textureOwner(obj);
            auto& data = obj->data();
            if (ref.comparison && !ref.writable && !heapRead && ref.dimension == 1 &&
                data.resource.format == 28 && v.described && v.descriptor()[0] == 28) {
                // Resolve mips and component mapping before selecting the comparison channel.
                auto color = ref;
                color.comparison = false;
                return comparisonView(resolveImage(v, color));
            }
            auto format = imageFormat(data, v, ref, heapRead);
            // Speculative heap candidates may have a different format. Only
            // direct bindings need to format diagnostics and unwind the stack.
            if (!format) {
                return nil;
            }
            if (byteOrView(v, ref, format)) {
                auto ordinary = ref;
                ordinary.atomic = ordinary.byteOr = false;
                return expandByte(resolveImage(v, ordinary));
            }
            auto first = firstShown(data, v, ref);
            if (v.placed() && sharePlaced()) {
                syncAlias(data);
            }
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
                boundWrites[obj.get()] = obj;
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
                return type == MTLTextureType2DMultisample ||
                       type == MTLTextureType2DMultisampleArray;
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
            auto faces =
                std::min<size_t>(range.count, array ? available : std::min<size_t>(6, available));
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
            case 6:
                return MTLTextureType2DMultisample;
            case 7:
                return MTLTextureType2DMultisampleArray;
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
            if (tex.textureType == MTLTextureType3D) {
                // The shader applies FirstWSlice/WSize within the volume.
                return NSMakeRange(0, 1);
            }
            if (range.slice >= tex.arrayLength) {
                throw shader::Error("array slice offset");
            }
            auto available = tex.arrayLength - range.slice;
            auto count = hostDimension(ref.dimension) == 1 || ref.dimension == 6
                             ? 1UL
                             : std::min<size_t>(range.count, available);
            return NSMakeRange(range.slice, count);
        }
        static NSRange mipRange(id<MTLTexture> tex, ImageRange range, unsigned dropped) {
            size_t levels = tex.mipmapLevelCount;
            if (!levels || size_t(range.first) >= levels + dropped) {
                throw shader::Error("compute view mip");
            }
            auto end = size_t(range.first) + (range.mips ? range.mips : UINT32_MAX);
            end = std::clamp<size_t>(end > dropped ? end - dropped : 0, 1, levels);
            auto first =
                std::min<size_t>(range.first > dropped ? range.first - dropped : 0, end - 1);
            return NSMakeRange(first, end - first);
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
            ImageViews::Key key{reinterpret_cast<NSUInteger>((__bridge void*)tex),
                                format,
                                type,
                                mips.location,
                                mips.length,
                                slices.location,
                                slices.length,
                                mapping};
            return data.imageViews.get(key, [&] {
                return [tex newTextureViewWithPixelFormat:format
                                              textureType:type
                                                   levels:mips
                                                   slices:slices
                                                  swizzle:channels(mapping)];
            });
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
        // native/textures.rs::BackMode. Only opt-in, CPU-visible UAVs may
        // write back; the default keeps GPU writes entirely on the GPU.
        static bool backEnabled(const ResourceDesc& desc) {
            static const auto mode = [] {
                auto* raw = std::getenv("MARTINI_TEXTURE_BACK");
                return std::string_view(raw ? raw : "");
            }();
            if (!(desc.flags & 4) || desc.samples > 1) {
                return false;
            }
            if (mode == "all") {
                return !(desc.flags & 3);
            }
            if ((mode != "1" && mode != "water") || desc.dimension != 3 || desc.depth != 1 ||
                desc.width != desc.height) {
                return false;
            }
            switch (desc.width) {
            case 256:
                return desc.format == 41 || desc.format == 16;
            case 64:
                return desc.format == 16;
            case 128:
                return desc.format == 36;
            default:
                return false;
            }
        }
        struct BackTarget {
            std::weak_ptr<Object> owner;
            id<MTLTexture> tex;
            std::shared_ptr<uint8_t> bytes;
            uint64_t address, revision;
            TextureLayout layout;
            bool seriesX;
            static bool accepts(const ResourceDesc& desc, uint64_t address,
                                const TextureLayout& info) {
                static const bool alignWater = [] {
                    auto* raw = std::getenv("MARTINI_TEXTURE_BACK_WATER_ALIGNED");
                    return raw && std::string_view(raw) == "1";
                }();
                if (info.count != 1 || !info.size || info.size > (4u << 20)) {
                    return false;
                }
                return !alignWater || desc.dimension != 3 || desc.depth != 1 || desc.width != 256 ||
                       desc.height != 256 || desc.format != 41 || info.levels != 1 ||
                       info.planes[0].levels[0].swizzle != 27 || !(address % 65536);
            }
            static std::shared_ptr<uint8_t> mapping(std::span<const Host::GpuMapping> mappings,
                                                    uint64_t at, size_t size) {
                auto entry = std::ranges::upper_bound(mappings, at, {}, &Host::GpuMapping::address);
                if (entry == mappings.begin()) {
                    return {};
                }
                const auto& range = *std::prev(entry);
                auto offset = at - range.address;
                if (offset >= range.size || size > range.size - offset) {
                    return {};
                }
                return {range.backing, range.backing.get() + offset};
            }
            bool current(std::span<const Host::GpuMapping> mappings) const {
                auto now = mapping(mappings, address, layout.size);
                return now.get() == bytes.get() && !now.owner_before(bytes) &&
                       !bytes.owner_before(now);
            }
            bool readSlice(std::span<uint8_t> linear, unsigned level, size_t slice, size_t row,
                           size_t slicePitch) const {
                auto width = std::max(1UL, tex.width >> level);
                auto height = std::max(1UL, tex.height >> level);
                auto depth = std::max(1UL, tex.depth >> level);
                if (!transferNeed(textureBlock(tex.pixelFormat), {width, height, depth}, row,
                                  slicePitch, linear.size())) {
                    return false;
                }
                bool line =
                    tex.textureType == MTLTextureType1D || tex.textureType == MTLTextureType1DArray;
                auto region = MTLRegionMake3D(0, 0, 0, width, height, depth);
                // A failed getBytes can leave the destination untouched. Try
                // both sentinels, so solid 0xa5 is a valid result too.
                for (uint8_t pattern : {0xa5, 0x5a}) {
                    std::ranges::fill(linear, pattern);
                    [tex getBytes:linear.data()
                          bytesPerRow:line ? 0 : row
                        bytesPerImage:line ? 0 : slicePitch
                           fromRegion:region
                          mipmapLevel:level
                                slice:slice];
                    if (std::ranges::any_of(linear, [&](auto v) { return v != pattern; })) {
                        return true;
                    }
                }
                return false;
            }
            bool download(const ResourceDesc& desc, std::span<uint8_t> tiled) const {
                std::vector<uint8_t> linear;
                for (unsigned level = 0; level < layout.levels; ++level) {
                    auto a = textureAddressForConsole(desc, layout, 0, level, seriesX);
                    if (!a.width || !a.height || !a.depth ||
                        a.bytes != textureBlock(tex.pixelFormat).bytes) {
                        return false;
                    }
                    auto row = size_t(a.width) * a.bytes;
                    auto pitch = row * a.height;
                    linear.resize(pitch * a.depth);
                    size_t slab = linear.size() / tex.arrayLength;
                    for (size_t z = 0; z < tex.arrayLength; ++z) {
                        if (!readSlice(std::span(linear).subspan(z * slab, slab), level, z, row,
                                       pitch)) {
                            return false;
                        }
                    }
                    if (!tileHostTexture(a, desc.format, linear, tiled, row)) {
                        return false;
                    }
                }
                return true;
            }
            // A remap cannot turn a reference into an unsafe guest pointer:
            // bytes aliases the retained physical allocation, never the VA.
            void write(Host& host, std::span<const Host::GpuMapping> mappings) const {
                auto obj = owner.lock();
                if (!obj || !current(mappings)) {
                    return;
                }
                auto& data = obj->data();
                std::scoped_lock lock(data.lock);
                if (data.texture != tex || data.backRevision != revision || !data.gpuOwned) {
                    return;
                }
                auto live = std::span(bytes.get(), layout.size);
                std::vector<uint8_t> tiled(live.begin(), live.end());
                auto before = textureHash(tiled);
                if ((data.probe.loaded && data.probe.full != before) ||
                    !download(data.resource, tiled)) {
                    return;
                }
                auto hash = textureHash(tiled);
                if (hash == before || !current(host.gpuMappings()) || textureHash(live) != before) {
                    return;
                }
                std::memcpy(live.data(), tiled.data(), tiled.size());
                data.probe.full = hash;
                noteTextureWrite(address, layout.size);
            }
        };
        using Written = std::map<Object*, std::weak_ptr<Object>>;
        Written textureWrites{}, boundWrites{};
        std::vector<BackTarget> pendingBack() {
            std::vector<BackTarget> targets;
            if (textureWrites.empty()) {
                return targets;
            }
            auto mappings = device.host_.gpuMappings();
            auto seriesX = device.host_.runtime().console() == GameRuntime::Console::seriesX;
            for (auto& [key, weak] : textureWrites) {
                auto obj = weak.lock();
                if (!obj) {
                    continue;
                }
                auto& data = obj->data();
                std::scoped_lock lock(data.lock);
                TextureLayout layout{};
                if (!data.texture || data.texture.storageMode != MTLStorageModeShared ||
                    !textureLayout(data.resource, layout) ||
                    !BackTarget::accepts(data.resource, data.address, layout)) {
                    continue;
                }
                if (auto bytes = BackTarget::mapping(mappings, data.address, layout.size)) {
                    targets.push_back({weak, data.texture, bytes, data.address, ++data.backRevision,
                                       layout, seriesX});
                }
            }
            textureWrites.clear();
            return targets;
        }
        // A guest buffer can alias a placed texture. Publish the affected views
        // only after Metal made them visible to the CPU, before fence completion.
        std::vector<BufferView> bufferWrites{};
        MTLCommandBufferHandler pendingResources() {
            auto back = pendingBack();
            auto* host = &device.host_;
            if (usedTextures.empty() && bufferWrites.empty() && back.empty()) {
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
                    if (!back.empty()) {
                        auto mappings = host->gpuMappings();
                        for (const auto& target : back) {
                            target.write(*host, mappings);
                        }
                    }
                }
            };
        }
        // A submission mirrors the guest heap once. Direct descriptor copies
        // write the records themselves, so the snapshot belongs to the command,
        // not to the CPU object that originally created the descriptor.
        // A retired table has no live texture bindings. Keep the written IDs
        // to clear, and sorted metadata keys to patch against the next snapshot.
        using ImageWords = std::array<uint32_t, 4>;
        struct ImageStorage {
            id<MTLBuffer> data = nil;
            uint32_t count = 0;
            std::vector<uint32_t> bound;
            struct Page {
                uint64_t revision = 0;
                std::vector<uint64_t> keys;
            };
            std::vector<Page> pages;
            // Sampling reads only the LOD clamp of a bound ID. Undo temporary
            // clamps before reusing the immutable metadata page revisions.
            std::vector<std::pair<uint32_t, uint32_t>> clamps;
            ImageWords* words() const {
                auto header = static_cast<uint32_t*>(data.contents);
                return reinterpret_cast<ImageWords*>(header + header[1] / 4);
            }
            ImageWords* controls() const {
                return words() + size_t(count) + 1;
            }
            void setClamp(uint32_t slot, uint32_t clamp) {
                auto& value = controls()[slot][0];
                if (value != clamp) {
                    clamps.emplace_back(slot, value);
                    value = clamp;
                }
            }
            void restoreClamps() {
                auto* base = controls();
                for (auto [slot, value] : std::views::reverse(clamps)) {
                    base[slot][0] = value;
                }
                clamps.clear();
            }
        };
        struct BoundPages {
            id<MTLBuffer> data = nil;
            uint32_t count = 0;
            std::vector<uint64_t> stamps, bases;
        };
        // A burst can need several copies before any of its commands finish.
        // Both heaps compete for one idle budget. Only storage and its byte
        // revisions are recycled; owners and residency belong to the command.
        struct TableReplicas {
            using Storage =
                std::variant<std::shared_ptr<ImageStorage>, std::shared_ptr<BoundPages>>;
            struct Idle {
                Storage storage;
                size_t bytes;
            };
            explicit TableReplicas(uint64_t budget)
                : limit(std::min<uint64_t>(budget / 16, 640ull << 20)) {}
            std::mutex lock;
            std::list<Idle> idle;
            size_t bytes = 0;
            const size_t limit;
            // Only completed commands can be in this list. Prefer its oldest
            // spare replicas to dropping the entire guest VA registration.
            void releaseSpare(size_t needed, const std::shared_ptr<BoundPages>& published) {
                std::list<Idle> retired;
                std::scoped_lock guard(lock);
                if (bytes < needed) {
                    return;
                }
                auto it = idle.end();
                while (needed && it != idle.begin()) {
                    --it;
                    auto* slot = std::get_if<std::shared_ptr<BoundPages>>(&it->storage);
                    if (slot && *slot == published) {
                        continue;
                    }
                    bytes -= it->bytes;
                    needed -= std::min(needed, it->bytes);
                    retired.splice(retired.end(), idle, it++);
                }
            }
            template <class T> std::shared_ptr<T> take(uint32_t count) {
                std::scoped_lock guard(lock);
                for (auto it = idle.begin(); it != idle.end(); ++it) {
                    auto* slot = std::get_if<std::shared_ptr<T>>(&it->storage);
                    if (slot && (*slot)->count == count) {
                        auto storage = std::move(*slot);
                        bytes -= it->bytes;
                        idle.erase(it);
                        return storage;
                    }
                }
                auto storage = std::make_shared<T>();
                storage->count = count;
                return storage;
            }
            template <class T> void put(const std::shared_ptr<T>& storage) {
                auto size = std::max(storage->data.length, storage->data.allocatedSize);
                if (!size || size > limit) {
                    return;
                }
                std::list<Idle> retired;
                std::scoped_lock guard(lock);
                if (bytes > limit - size && SubmissionTimes::enabled()) {
                    std::fprintf(stderr, "table eviction: idle=%zu incoming=%zu limit=%zu\n", bytes,
                                 size_t(size), limit);
                }
                while (bytes > limit - size) {
                    bytes -= idle.back().bytes;
                    retired.splice(retired.end(), idle, std::prev(idle.end()));
                }
                bytes += size;
                idle.push_front({storage, size});
            }
        };
        template <class T> std::shared_ptr<T> takeReplica(uint32_t count) {
            auto& pool = device.replicas_;
            if (!pool) {
                pool = std::make_shared<TableReplicas>(device.backend_.workingSet());
            }
            return pool->take<T>(count);
        }
        template <class T> void returnReplica(std::shared_ptr<T> storage) {
            // Dropping the pool under pressure also revokes returns from old
            // commands. Their blocks still own the tables until real completion.
            std::weak_ptr<TableReplicas> target = device.replicas_;
            [command addCompletedHandler:^(id<MTLCommandBuffer> work) {
                if (auto pool = target.lock();
                    pool && work.status == MTLCommandBufferStatusCompleted) {
                    pool->put(storage);
                }
            }];
        }
        struct HeapTable {
            id<MTLBuffer> data = nil;
            std::shared_ptr<ImageStorage> images;
            // useResources takes a non-owning C array. Keep its unique objects
            // alive in the command's completion block, not just this encoder.
            using Resources = std::vector<__unsafe_unretained id<MTLResource>>;
            Resources resources{}, writable{};
            struct StablePins {
                MetalBackend::StableHeap cache;
                NSMutableSet* retained = nil;
                Resources resources;
            };
            std::vector<std::shared_ptr<StablePins>> pendingPins;
            MetalBackend::HeapCursor residency{};
            NSMutableSet* retained = nil;
            void addTexture(id<MTLTexture> view) {
                id<MTLTexture> root = view;
                while (auto parent = root.parentTexture) {
                    root = parent;
                }
                id<MTLResource> allocation = root.buffer;
                if (!allocation) {
                    allocation = root;
                }
                add(allocation, (view.usage & MTLTextureUsageShaderWrite) != 0);
                if (allocation != view) {
                    [retained addObject:view];
                }
            }
            void add(id<MTLResource> resource, bool canWrite = false) {
                if (![retained containsObject:resource]) {
                    [retained addObject:resource];
                    (canWrite ? writable : resources).push_back(resource);
                } else if (canWrite) {
                    auto found = std::find(resources.begin(), resources.end(), resource);
                    if (found != resources.end()) {
                        // A not-yet-collected read can move into the prefix.
                        residency.reads =
                            std::min(residency.reads, size_t(found - resources.begin()));
                        *found = resources.back();
                        resources.pop_back();
                        writable.push_back(resource);
                    }
                }
            }
        };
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
        using PoolBuffers = std::map<uint64_t, MetalBackend::Buffer>;
        PoolBuffers poolBuffers(const MappingSnapshot& mappings) {
            auto chunk =
                std::min<uint64_t>(1ull << 31, device.metal_.maxBufferLength) & ~(guestPage - 1);
            if (chunk < MappingSnapshot::PhysicalRun::window) {
                throw shader::Error("Metal pool buffer limit");
            }
            // Hold each exact registration through admission. A weak hit that expires
            // while we wait would undercount the memory needed for the new space.
            struct Missing {
                uintptr_t first;
                size_t length;
                const std::shared_ptr<uint8_t>* owner;
            };
            std::vector<Missing> missing;
            size_t required = 0;
            PoolBuffers buffers;
            for (const auto& run : mappings.physical) {
                for (auto start = run.start; start < run.end;) {
                    auto length = run.chunkLength(start, chunk);
                    if (auto existing = device.backend_.registered(start, length, *run.owner)) {
                        buffers.emplace(start, std::move(existing));
                    } else {
                        missing.push_back({start, length, run.owner});
                        required += length;
                    }
                    start += length;
                }
            }
            // Exact hits are now held by buffers. Release the old map and
            // any unmatched allocations before admitting the missing ranges.
            device.forgetSpace();
            // Timing accumulates across retries. Admission only needs the ranges
            // that are missing on this attempt.
            heapTimes.spaceBytes += required;
            if (!missing.empty() && !device.admitMemory(device.frame_.load(), 0, required)) {
                throw shader::Error("Metal guest pool working set");
            }
            for (const auto& [first, length, owner] : missing) {
                auto buffer = poolWrap(reinterpret_cast<uint8_t*>(first), length, *owner);
                if (!buffer) {
                    throw shader::Error("Metal guest pool allocation");
                }
                buffers.emplace(buffer->base, std::move(buffer));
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
                auto& buffer = *it->second;
                if (offset >= buffer.length) {
                    throw shader::Error("invalid guest pool offset");
                }
                auto size = std::min<uint64_t>(buffer.length - offset, stop - address);
                spans.push_back({address, address + size, buffer.address(ptr)});
                address += size;
                ptr += size;
            }
        }
        std::shared_ptr<const AddressSpace> addressSpace(const MappingSnapshot& mappings) {
            auto space = std::make_shared<AddressSpace>();
            auto buffers = poolBuffers(mappings);
            auto& allocations = space->allocations;
            allocations.reserve(buffers.size());
            for (auto& [base, memory] : buffers) {
                allocations.push_back(memory);
            }
            std::vector<GuestSpan> spans(1);
            spans.reserve(mappings.ranges.size() + 1);
            for (auto& range : mappings.ranges) {
                mapRange(buffers, range, spans);
            }
            spans[0] = {spans.size() - 1, 0, 0};
            space->data = [device.metal_ newBufferWithBytes:spans.data()
                                                     length:spans.size() * sizeof(GuestSpan)
                                                    options:MTLResourceStorageModeShared];
            if (!space->data) {
                throw shader::Error("Metal guest VA table allocation");
            }
            return space;
        }
        void buildGlobalTable() {
            CpuProfile::Scope timed(profile, CpuProfile::global);
            retainTable(globalTable);
            std::shared_ptr<const AddressSpace> space;
            {
                std::scoped_lock guard(poolMaps->lock);
                space = poolMaps->active.lock();
            }
            if (space) {
                ++heapTimes.spaceHits;
                std::scoped_lock guard(device.mappingLock_);
                if (device.currentSpace_ == space) {
                    device.usedSpace_ = true;
                }
            } else {
                ++heapTimes.spaceBuilds;
                space = addressSpace(*poolMaps);
                {
                    std::scoped_lock guard(poolMaps->lock);
                    poolMaps->active = space;
                }
                device.cacheSpace(*poolMaps, space);
            }
            for (auto& allocation : space->allocations) {
                poolWraps.try_emplace(AliasKey{allocation->base, allocation->length}, allocation);
                globalTable.add(allocation->buffer);
            }
            if (!device.backend_.makeResident(command.commandQueue, space->allocations)) {
                throw shader::Error("Metal pool residency");
            }
            [command addCompletedHandler:^(id<MTLCommandBuffer>) { (void)space; }];
            globalTable.data = space->data;
            countScratch(globalTable.data);
        }
        MTLResourceUsage globalUsage(const shader::MetalProgram& program) {
            if (!globalTable.data) {
                buildGlobalTable();
            }
            return program.globalWrites ? MTLResourceUsageRead | MTLResourceUsageWrite
                                        : MTLResourceUsageRead;
        }
        void bindRasterMemory(auto& enc, const shader::MetalProgram& program, StageSlot stage) {
            if (!program.globalMemory) {
                return;
            }
            constexpr MTLRenderStages stages[] = {MTLRenderStageVertex, MTLRenderStageFragment,
                                                  MTLRenderStageMesh};
            auto usage = globalUsage(program);
            stageBuffer(enc, stage, globalTable.data, 26);
            if (!globalTable.resources.empty()) {
                rasterUse(enc, globalTable.resources, usage, stages[unsigned(stage)]);
            }
        }
        void bindGlobalMemory(id<MTLComputeCommandEncoder> enc,
                              const shader::MetalProgram& program) {
            if (!program.globalMemory) {
                return;
            }
            auto usage = globalUsage(program);
            [enc setBuffer:globalTable.data offset:0 atIndex:26];
            if (!globalTable.resources.empty()) {
                heldCompute.declare(enc, globalTable.resources, usage);
            }
        }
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
        struct HeapMirror {
            DescriptorViews::Mirror records;
            HeapTable buffers, textures;
            std::set<uint32_t> visited;
            std::map<unsigned, uint32_t> untyped;
            std::vector<BufferView> writes;
            // A later heap revision can replace the page before this command writes.
            std::vector<std::shared_ptr<const std::vector<BufferView>>> borrowedWrites;
            bool captured = false, published = false, allBuffers = false;
            __unsafe_unretained id<MTLBuffer> lastBuffer = nil;
            uint64_t lastAddress = 0;
            uint64_t addBuffer(id<MTLBuffer> buffer) {
                // The retained set keeps this allocation alive through completion.
                if (buffer != lastBuffer) {
                    buffers.add(buffer);
                    lastBuffer = buffer;
                    lastAddress = buffer.gpuAddress;
                }
                return lastAddress;
            }
        };
        SubmissionResources* submitResources = nullptr;
        std::map<const Object*, HeapMirror> mirrors{};
        bool needsHeapSnapshot = false;
        HeapTimes heapTimes{};
        CpuProfile profile{};
        std::shared_ptr<StageSamples> samples{};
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
        void bindEntry(HeapMirror& mirror, BufferEntry* entries, unsigned index,
                       const DescriptorViews::View& v, ResolvedBuffer view, BufferSlice slice,
                       uint64_t pinned = 0, SplitUpload* split = nullptr) {
            auto& entry = entries[index];
            try {
                if (!slice.buffer) {
                    slice = shaderSlice(view, nullptr, split);
                }
                auto words = bufferRange(view, slice);
                words[3] = fetchFormat(view);
                noteUntyped(mirror, index, v, words[3]);
                // BufferHeap uses byte addressing even for formatted operations.
                // The second ulong is ABI padding, not a Metal texture handle.
                entry = {pinned ? pinned : mirror.addBuffer(slice.buffer), 0, words};
                if (v.isUav()) {
                    mirror.writes.push_back(view);
                }
            } catch (const shader::Error&) {
                // Unmapped descriptors in unrelated heap regions stay null.
                return;
            }
        }
        struct HeapBinding {
            uint32_t index, identity;
            const DescriptorViews::View* descriptor;
            ResolvedBuffer view;
            uint64_t first(uint64_t page) const {
                return view.address & ~(page - 1);
            }
            uint64_t end(uint64_t page) const {
                return (view.address + view.size + page - 1) & ~(page - 1);
            }
        };
        enum class DescriptorReuse { off, on, verify };
        static DescriptorReuse descriptorReuse() {
            static const auto mode = [] {
                auto* raw = std::getenv("MARTINI_DESCRIPTOR_REUSE");
                std::string_view value = raw ? raw : "1";
                if (value == "verify") {
                    return DescriptorReuse::verify;
                }
                return value == "1" ? DescriptorReuse::on : DescriptorReuse::off;
            }();
            return mode;
        }
        void verifyDecode(uint32_t slot, const DescriptorViews::View& descriptor,
                          const ResolvedBuffer& cached) {
            auto fresh = heapBuffer(descriptor);
            if (fresh.address != cached.address || fresh.size != cached.size ||
                fresh.layout != cached.layout || fresh.descriptor != cached.descriptor ||
                fresh.type != cached.type || fresh.format != cached.format) {
                throw shader::Error(std::format("heap decode mismatch at slot {}", slot));
            }
        }
        // Return false only for slots that stay empty until the descriptor changes.
        // Missing mappings and object-backed views must be retried on reuse.
        bool mapEntry(HeapMirror& mirror, BufferEntry* entries, unsigned index,
                      const DescriptorViews::View& v, std::vector<HeapBinding>* batch = nullptr,
                      uint32_t identity = 0) {
            if (entries[index].address) {
                return true;
            }
            try {
                auto view = heapBuffer(v);
                if (batch && view.size && view.address &&
                    view.address <= UINT64_MAX - view.size - guestPage) {
                    batch->push_back({index, identity, &v, view});
                } else if (view.size || view.descriptor[3]) {
                    bindEntry(mirror, entries, index, v, view, {});
                } else {
                    return !v.placed() && v.kind != DescriptorViews::constant && v.resource;
                }
            } catch (const shader::Error&) {
                // Unmapped descriptors in unrelated heap regions stay null.
            }
            return true;
        }
        struct HeapRun {
            uint64_t base;
            size_t count = 1;
            BufferSlice slice{};
            uint64_t bytes = 0;
        };
        static constexpr uint64_t heapRunLimit = 16u << 20;
        // Coalesce only contiguous page unions. Do not bridge a guest hole,
        // cross into an upload, or wrap the unused suffix of a host region.
        HeapRun heapRun(const PoolRange* mapping, uint64_t covered,
                        std::span<const HeapBinding> batch) {
            auto page = mapping ? guestPage : hostPage;
            auto base = batch.front().first(page);
            auto end = batch.front().end(page);
            const auto limit = std::min(covered - base, heapRunLimit);
            if (end - base > limit) {
                return {base};
            }
            size_t next = 1;
            while (next < batch.size() && batch[next].first(page) <= end &&
                   batch[next].end(page) - base <= limit) {
                end = std::max(end, batch[next++].end(page));
            }
            if (next == 1) {
                // A single, physically contiguous view is as reusable as a
                // grouped run. Never retain a new stitched span for it: those
                // pins would accumulate past the registration cache budget.
                if (!mapping || end > mapping->address + mapping->size) {
                    return {base};
                }
            }
            if (!mapping) {
                return hostRun(base, end, next);
            }
            auto slice = end <= mapping->address + mapping->size
                             ? linearPool(*mapping, base, end - base)
                             : stitchedPool(base, end - base);
            return {base, next, slice, end - base};
        }
        HeapRun hostRun(uint64_t base, uint64_t end, size_t count) {
            if (device.overlapsBuffer(base, end)) {
                return {base, count};
            }
            return {base, count, hostAlias(base, end - base, true), end - base};
        }
        // A region owns the physical registration, never the guest mapping snapshot.
        // Uploads have no permanent registration: each command acquires its own alias.
        struct BindingRegion {
            uint64_t base = 0, bytes = 0, bias = 0;
            id<MTLBuffer> buffer = nil;
            MappingList backing;
            bool invalid = false;
            uint32_t users = 0;
            void cover(const PoolRange* range) {
                do {
                    backing.push_back(*range);
                    if (range->address + range->size >= base + bytes) {
                        return;
                    }
                    ++range;
                } while (true);
            }
        };
        // Rows identify grouped bindings from the last published table. Patches
        // are command-local, including nulls due to holes. Never borrow a patch.
        struct BindingPage {
            uint64_t revision = 0, stamp = 0;
            struct Upload {
                uint32_t slot, region;
            };
            struct Row {
                uint32_t identity = 0, region = 0, write = 0;
            };
            std::unique_ptr<Row[]> rows;
            std::vector<uint16_t> patches;
            std::vector<uint32_t> regions;
            std::vector<Upload> uploads;
            std::shared_ptr<std::vector<BufferView>> writes;
            size_t hits = 0;
        };
        // Only the serial submitter mutates this directory. Metal sees separate
        // dense snapshots; commands hold the exact residency membership they used.
        struct BindingDirectory {
            static constexpr unsigned width = DescriptorViews::blockSlots;
            uint32_t count;
            // The Metal table itself is read-only to shaders. Borrow its bytes
            // until the next publication, without keeping idle storage alive.
            std::weak_ptr<BoundPages> published;
            std::unique_ptr<BufferEntry[]> scratch;
            std::vector<BindingPage> pages;
            std::vector<BindingRegion> regions;
            std::vector<uint32_t> available;
            std::vector<uint64_t> bases;
            std::shared_ptr<HeapTable::StablePins> pins;
            DescriptorViews::BufferDecodes<ResolvedBuffer> decodes;
            uint64_t generation = 0;
            explicit BindingDirectory(uint32_t size)
                : count(size), pages((size + width - 1) / width) {}
            size_t pageBytes(uint32_t first) const {
                return sizeof(BufferEntry) * std::min(count - first, width);
            }
            void discard(BindingPage& page) {
                for (auto id : page.regions) {
                    auto& region = regions[id];
                    if (--region.users == 0) {
                        if (region.buffer) {
                            pins.reset();
                        }
                        region = {};
                        bases[id] = 0;
                        available.push_back(id);
                    }
                }
                page = {};
            }
            uint32_t create(const HeapRun& run, const PoolRange* mapping) {
                auto id = uint32_t(regions.size());
                if (available.empty()) {
                    regions.emplace_back();
                    bases.push_back(0);
                } else {
                    id = available.back();
                    available.pop_back();
                }
                auto& region = regions[id];
                region.base = run.base;
                region.bytes = run.bytes;
                if (mapping) {
                    region.cover(mapping);
                    region.buffer = run.slice.buffer;
                    region.bias = run.slice.offset;
                    pins.reset();
                } else {
                    bases[id] = run.slice.buffer.gpuAddress;
                }
                return id;
            }
            void link(uint32_t id, uint32_t slot, uint32_t identity, const BufferView* write) {
                auto& page = pages[slot / width];
                auto& region = regions[id];
                if (page.regions.empty() || page.regions.back() != id) {
                    page.regions.push_back(id);
                    ++region.users;
                }
                if (!page.rows) {
                    page.rows = std::make_unique<BindingPage::Row[]>(width);
                }
                auto& row = page.rows[slot % width];
                row = {identity, id, 0};
                if (!region.buffer) {
                    page.uploads.push_back({slot, id});
                }
                if (write) {
                    if (!page.writes) {
                        page.writes = std::make_shared<std::vector<BufferView>>();
                    }
                    page.writes->push_back(*write);
                    row.write = uint32_t(page.writes->size());
                }
                ++page.hits;
            }
            void save(uint32_t id, const HeapBinding& item) {
                link(id, item.index, item.identity,
                     item.descriptor->isUav() ? &item.view : nullptr);
            }
            // Retain a row before dropping its old page's registration references.
            // Position alone is not proof: copies and erasures change the identity.
            bool transfer(const BindingPage& previous, uint32_t slot, uint32_t identity,
                          HeapMirror& mirror, const BufferEntry* source, BufferEntry* target) {
                if (!previous.rows || !identity) {
                    return false;
                }
                auto row = previous.rows[slot % width];
                if (row.identity != identity || regions[row.region].invalid) {
                    return false;
                }
                auto* write = row.write ? &(*previous.writes)[row.write - 1] : nullptr;
                link(row.region, slot, identity, write);
                target[slot] = source[slot % width];
                if (!regions[row.region].buffer) {
                    target[slot].address = bases[row.region];
                }
                if (write) {
                    mirror.writes.push_back(*write);
                }
                return true;
            }
            void declare(HeapMirror& mirror, id<MTLCommandBuffer> work) {
                if (!pins) {
                    pins = std::make_shared<HeapTable::StablePins>();
                    auto owners = pins->retained = [NSMutableSet new];
                    for (const auto& region : regions) {
                        if (region.buffer && ![owners containsObject:region.buffer]) {
                            [owners addObject:region.buffer];
                            pins->resources.push_back(region.buffer);
                        }
                    }
                }
                auto retained = pins->retained;
                [work addCompletedHandler:^(id<MTLCommandBuffer>) { (void)retained; }];
                mirror.buffers.pendingPins.push_back(pins);
            }
        };
        // Unchanged pages often name the same physical spans as edited pages.
        // Sweep sorted requests against the surviving registrations before forming
        // new unions. Holding two registrations for that overlap defeats residency.
        void reuseRanges(HeapMirror& mirror, BufferEntry* entries, std::vector<HeapBinding>& batch,
                         BindingDirectory& plan) {
            if (std::ranges::none_of(batch, [&](const HeapBinding& item) {
                    return !plan.pages[item.index / BindingDirectory::width].stamp;
                })) {
                return;
            }
            std::vector<uint32_t> active;
            active.reserve(plan.regions.size());
            for (uint32_t i = 0; i < plan.regions.size(); ++i) {
                if (plan.regions[i].buffer) {
                    active.push_back(i);
                }
            }
            std::ranges::sort(active, {}, [&](uint32_t id) { return plan.regions[id].base; });
            auto next = active.begin();
            uint32_t best = 0;
            uint64_t end = 0;
            std::erase_if(batch, [&](const HeapBinding& item) {
                auto start = item.view.address;
                while (next != active.end() && plan.regions[*next].base <= start) {
                    auto id = *next++;
                    const auto& region = plan.regions[id];
                    if (region.base + region.bytes > end) {
                        best = id;
                        end = region.base + region.bytes;
                    }
                }
                if (start + item.view.size > end || !item.identity ||
                    plan.pages[item.index / BindingDirectory::width].stamp) {
                    return false;
                }
                const auto& region = plan.regions[best];
                BufferSlice slice{region.buffer, region.bias + (start - region.base)};
                bindEntry(mirror, entries, item.index, *item.descriptor, item.view, slice,
                          region.buffer.gpuAddress);
                if (entries[item.index].address) {
                    plan.save(best, item);
                    ++heapTimes.reused;
                }
                return true;
            });
        }
        void verifySpan(const HeapBinding& item, const BufferEntry& entry, const HeapMirror& mirror,
                        size_t priorWrites) {
            auto view = heapBuffer(*item.descriptor);
            auto slice = shaderSlice(view);
            auto words = bufferRange(view, slice);
            words[3] = fetchFormat(view);
            bool write = item.descriptor->isUav();
            if (entry.address != slice.buffer.gpuAddress || entry.padding || entry.words != words ||
                ![mirror.buffers.retained containsObject:slice.buffer] ||
                mirror.writes.size() != priorWrites + write ||
                (write && (mirror.writes.back().address != view.address ||
                           mirror.writes.back().size != view.size ||
                           mirror.writes.back().layout != view.layout))) {
                throw shader::Error(std::format("heap binding mismatch at slot {}", item.index));
            }
            ++heapTimes.checkedBindings;
        }
        // A span too large to publish can still occur thousands of times in
        // this table. The first regular binding pins it in this command's
        // poolSpans. Share only that exact page interval, preserving individual
        // byte bounds, formats and UAV writes. Never share a hole or upload.
        size_t sharePoolSpan(HeapMirror& mirror, BufferEntry* entries,
                             std::span<const HeapBinding> batch, uint64_t base) {
            auto end = batch.front().end(guestPage);
            auto hit = poolSpans.find({base, end - base});
            if (hit == poolSpans.end() || !hit->second) {
                return 1;
            }
            const auto& span = hit->second;
            auto address = mirror.addBuffer(span.allocation->buffer);
            size_t count = 1;
            while (count < batch.size()) {
                const auto& item = batch[count];
                if (item.first(guestPage) != base || item.end(guestPage) != end) {
                    break;
                }
                auto before = mirror.writes.size();
                auto slice = span.slice(item.view.address - base);
                bindEntry(mirror, entries, item.index, *item.descriptor, item.view, slice, address);
                if (descriptorReuse() == DescriptorReuse::verify) {
                    verifySpan(item, entries[item.index], mirror, before);
                }
                ++count;
            }
            heapTimes.spanHits += count - 1;
            return count;
        }
        // A heap can name the same pages thousands of times. Share only fully
        // mapped runs: holes require independent zero storage, and uploads have
        // their own backing. The shader still sees the original view bounds.
        void bindRuns(HeapMirror& mirror, BufferEntry* entries, std::span<HeapBinding> batch,
                      BindingDirectory* directory) {
            const auto& maps = poolMaps->ranges;
            const auto mode = descriptorReuse();
            SplitUpload split{.timing = &heapTimes, .verify = mode == DescriptorReuse::verify};
            auto* retry = directory && mode != DescriptorReuse::off ? &split : nullptr;
            auto mapping = maps.begin();
            while (!batch.empty()) {
                auto base = batch.front().first(guestPage);
                while (mapping != maps.end() && mapping->address + mapping->size <= base) {
                    ++mapping;
                }
                const PoolRange* pool = nullptr;
                auto stop = mapping == maps.end() ? UINT64_MAX : mapping->address;
                if (stop <= base) {
                    pool = &*mapping;
                    stop = poolMaps->coveredUntil(*pool);
                }
                auto run = heapRun(pool, stop, batch);
                bindRunEntries(mirror, entries, batch.first(run.count), run, directory, pool,
                               retry);
                if (retry && pool && batch.size() > 1 && batch.front().end(guestPage) <= stop &&
                    batch.front().end(guestPage) - base > heapRunLimit) {
                    run.count = sharePoolSpan(mirror, entries, batch, base);
                }
                batch = batch.subspan(run.count);
            }
            if (split.mismatch) {
                throw shader::Error("heap upload region mismatch");
            }
        }
        void bindRunEntries(HeapMirror& mirror, BufferEntry* entries,
                            std::span<const HeapBinding> items, const HeapRun& run,
                            BindingDirectory* directory, const PoolRange* mapping,
                            SplitUpload* split) {
            if (run.slice.buffer) {
                ++heapTimes.runs;
                heapTimes.grouped += run.count;
                heapTimes.hostViews += size_t(!mapping) * run.count;
            }
            std::optional<uint32_t> group;
            auto address = run.slice.buffer.gpuAddress;
            if (address && !mapping) {
                mirror.addBuffer(run.slice.buffer);
            }
            for (const auto& item : items) {
                BufferSlice slice{run.slice.buffer,
                                  run.slice.offset + item.view.address - run.base};
                // Only an initial page build can publish bindings. Retry slots
                // keep their per-command lifetime until the next revision.
                auto cache = address && directory && item.identity &&
                             !directory->pages[item.index / BindingDirectory::width].stamp;
                bindEntry(mirror, entries, item.index, *item.descriptor, item.view, slice,
                          cache ? address : 0, split);
                if (!cache || !entries[item.index].address) {
                    continue;
                }
                if (!group) {
                    group = directory->create(run, mapping);
                }
                directory->save(*group, item);
                ++heapTimes.cached;
            }
        }
        uint64_t uploadAddress(HeapMirror& mirror, uint64_t base, size_t size) {
            const auto& maps = poolMaps->ranges;
            auto end = base + size;
            auto after = std::ranges::lower_bound(maps, end, {}, &PoolRange::address);
            if (after != maps.begin()) {
                auto& last = *std::prev(after);
                if (last.address + last.size > base) {
                    return 0;
                }
            }
            auto slice = hostRun(base, end, 1).slice;
            return slice.buffer ? mirror.addBuffer(slice.buffer) : 0;
        }
        bool canRecycle(const HeapMirror& mirror, uint32_t count) const {
            if (mirror.records.pages.empty() || count > (2u << 20)) {
                return false;
            }
            // A registry change after snapshot forces an uncached walk. Give
            // that walk its own zeroed destination, or it can overwrite the
            // last published replica and force another full walk immediately.
            if (keepHeapTables() && mirror.records.bufferEpoch != device.views_.bufferEpoch()) {
                if (SubmissionTimes::enabled()) {
                    std::fprintf(stderr, "table bypass: frame=%llu command=%llu cause=retired\n",
                                 profile.frame, profile.sequence);
                }
                return false;
            }
            return true;
        }
        // The replica's stamps describe bytes only. All live registrations, writes
        // and retry decisions belong to the directory, not a particular GPU copy.
        std::shared_ptr<BoundPages> beginBuffers(HeapMirror& mirror, uint32_t count) {
            auto& table = mirror.buffers;
            if (table.data) {
                return {};
            }
            std::shared_ptr<BoundPages> storage;
            if (canRecycle(mirror, count)) {
                storage = takeReplica<BoundPages>(count);
            }
            if (storage) {
                storage->stamps.resize(mirror.records.pages.size());
                if (storage->data) {
                    table.data = storage->data;
                    countScratch(table.data);
                    retainTable(table);
                    ++heapTimes.recycledBuffers;
                    return storage;
                }
            }
            makeTable<BufferEntry>(table, count);
            if (storage) {
                storage->data = table.data;
            }
            return storage;
        }
        static BufferEntry* bufferEntries(id<MTLBuffer> data) {
            return reinterpret_cast<BufferEntry*>(static_cast<uint32_t*>(data.contents) + 4);
        }
        void bufferTable(HeapMirror& mirror, uint32_t count) {
            if (mirror.allBuffers) {
                return;
            }
            auto started = SubmissionTimes::stamp();
            auto& table = mirror.buffers;
            auto reusable = beginBuffers(mirror, count);
            fullBufferTable(mirror, count, bufferEntries(table.data), reusable);
            if (reusable) {
                returnReplica(std::move(reusable));
            }
            mirror.allBuffers = true;
            heapTimes.buffers += SubmissionTimes::stamp() - started;
            ++heapTimes.tables;
        }
        void validateRegions(HeapMirror& mirror, BindingDirectory& plan) {
            bool lostRegion = false;
            for (size_t i = 0; i < plan.regions.size(); ++i) {
                auto& region = plan.regions[i];
                if (!region.users) {
                    continue;
                }
                if (!region.buffer) {
                    plan.bases[i] = uploadAddress(mirror, region.base, region.bytes);
                    if (plan.bases[i]) {
                        continue;
                    }
                } else if (plan.generation == poolMaps->generation ||
                           poolMaps->matches(region.backing.data(), region.base, region.bytes)) {
                    continue;
                }
                region.invalid = true;
                lostRegion = true;
            }
            plan.generation = poolMaps->generation;
            if (!lostRegion) {
                return;
            }
            for (auto& page : plan.pages) {
                if (std::ranges::any_of(page.regions,
                                        [&](auto id) { return plan.regions[id].invalid; })) {
                    page.revision = 0;
                }
            }
        }
        // Unregistered ranges, including missing mappings, are command-local.
        void rebuildPage(BindingDirectory& plan, uint32_t i, const DescriptorViews::Index& index,
                         HeapMirror& mirror, BufferEntry* entries, const BufferEntry* published,
                         std::vector<HeapBinding>* batch) {
            auto& page = plan.pages[i];
            auto previous = std::exchange(page, {});
            page.revision = index.revision;
            auto first = i * BindingDirectory::width;
            auto bytes = plan.pageBytes(first);
            const BufferEntry* source = published + first;
            // A retired table can be its own successor. Preserve only this
            // page while clearing holes and transferring unchanged rows.
            if (previous.rows && published == entries) {
                if (!plan.scratch) {
                    plan.scratch =
                        std::make_unique_for_overwrite<BufferEntry[]>(BindingDirectory::width);
                }
                std::memcpy(plan.scratch.get(), source, bytes);
                source = plan.scratch.get();
            }
            std::memset(entries + first, 0, bytes);
            for (uint32_t j = 0; j < index.slots.size(); ++j) {
                auto [slot, identity, view] = index.slots[j];
                if (!view->inBufferTable()) {
                    continue;
                }
                if (plan.transfer(previous, slot, identity, mirror, source, entries)) {
                    ++heapTimes.reused;
                } else if (mapEntry(mirror, entries, slot, *view, batch, identity)) {
                    page.patches.push_back(uint16_t(j));
                }
            }
            plan.discard(previous);
            ++heapTimes.slotPages;
        }
        void materialize(const BindingDirectory& plan, BoundPages& replica, uint32_t i,
                         BufferEntry* entries, const BufferEntry* published, bool sameBases) {
            const auto& page = plan.pages[i];
            bool copy = replica.stamps[i] != page.stamp;
            if (copy) {
                auto first = i * BindingDirectory::width;
                std::memcpy(entries + first, published + first, plan.pageBytes(first));
                replica.stamps[i] = page.stamp;
                ++heapTimes.copiedPages;
            } else {
                heapTimes.staticSlots += page.hits;
            }
            if (copy || !sameBases) {
                for (auto [slot, region] : page.uploads) {
                    if (copy || replica.bases[region] != plan.bases[region]) {
                        entries[slot].address = plan.bases[region];
                        ++heapTimes.rebased;
                    }
                }
            }
        }
        void retryPatch(BindingDirectory& plan, HeapMirror& mirror, BufferEntry* entries,
                        const DescriptorViews::Index::Entry& patch,
                        std::vector<HeapBinding>& batch) {
            auto [slot, identity, view] = patch;
            entries[slot] = {};
            const auto reuse = descriptorReuse();
            const auto epoch = mirror.records.objectEpoch;
            if (reuse == DescriptorReuse::off || !identity ||
                device.views_.objectEpoch() != epoch) {
                mapEntry(mirror, entries, slot, *view, &batch, identity);
                return;
            }
            if (auto* hit = plan.decodes.find(identity, epoch)) {
                if (reuse == DescriptorReuse::verify) {
                    verifyDecode(slot, *view, *hit);
                }
                batch.push_back({slot, identity, view, *hit});
                ++heapTimes.decodedHits;
                return;
            }
            auto before = batch.size();
            mapEntry(mirror, entries, slot, *view, &batch, identity);
            if (batch.size() != before) {
                plan.decodes.remember(identity, epoch, batch.back().view);
            }
        }
        void resolvePages(BindingDirectory& plan, BoundPages& replica, HeapMirror& mirror,
                          BufferEntry* entries, const BufferEntry* published,
                          std::vector<HeapBinding>& batch) {
            const bool sameBases = replica.bases == plan.bases;
            for (uint32_t i = 0; i < plan.pages.size(); ++i) {
                const auto& index = *mirror.records.pages[i];
                auto& page = plan.pages[i];
                if (!page.stamp || !page.revision || page.revision != index.revision) {
                    rebuildPage(plan, i, index, mirror, entries, published, &batch);
                    continue;
                }
                materialize(plan, replica, i, entries, published, sameBases);
                heapTimes.reused += page.hits;
                if (page.writes) {
                    mirror.borrowedWrites.push_back(page.writes);
                }
                for (auto position : page.patches) {
                    retryPatch(plan, mirror, entries, index.slots[position], batch);
                }
            }
        }
        void publishPages(BindingDirectory& plan, BoundPages& replica, HeapMirror& mirror) {
            for (uint32_t i = 0; i < plan.pages.size(); ++i) {
                auto& page = plan.pages[i];
                if (page.stamp) {
                    continue;
                }
                const auto& index = *mirror.records.pages[i];
                std::erase_if(page.patches, [&](auto j) {
                    return page.rows &&
                           page.rows[index.slots[j].first % BindingDirectory::width].identity != 0;
                });
                replica.stamps[i] = page.stamp = ++device.bindingSerial_;
            }
            replica.bases = plan.bases;
            plan.declare(mirror, command);
        }
        void mapUncached(HeapMirror& mirror, uint32_t count, BufferEntry* entries,
                         BoundPages* reusable, std::vector<HeapBinding>* batch) {
            if (reusable) {
                std::memset(entries, 0, count * sizeof(BufferEntry));
                std::ranges::fill(reusable->stamps, 0);
            }
            mirror.records.eachIndex([&](const auto& index) {
                for (auto [slot, identity, view] : index.slots) {
                    mapEntry(mirror, entries, slot, *view, batch, identity);
                }
            });
        }
        void traceRebuild(const BindingDirectory* directory, const BoundPages* previous,
                          uint32_t count) const {
            if (SubmissionTimes::enabled()) {
                auto* reason = !directory ? "cold" : previous ? "resized" : "expired";
                std::fprintf(stderr, "table rebuild: frame=%llu command=%llu cause=%s slots=%u\n",
                             profile.frame, profile.sequence, reason, count);
            }
        }
        bool currentBufferTable(const DescriptorViews::Mirror& records) const {
            if (!keepHeapTables()) {
                return records.objectEpoch == device.views_.objectEpoch();
            }
            if (!records.bufferEpoch || records.bufferEpoch != device.views_.bufferEpoch()) {
                return false;
            }
            if (SubmissionTimes::enabled() && records.objectEpoch != device.views_.objectEpoch()) {
                std::fprintf(stderr, "table retained: frame=%llu command=%llu cause=unrelated\n",
                             profile.frame, profile.sequence);
            }
            return true;
        }
        std::unique_ptr<BindingDirectory>
        acquireDirectory(HeapMirror& mirror, const std::shared_ptr<BoundPages>& reusable,
                         bool coalesce, std::shared_ptr<BoundPages>& previous) {
            static const bool cache = !std::getenv("MARTINI_NO_POOL_BINDINGS");
            previous = device.bindings_ ? device.bindings_->published.lock() : nullptr;
            if (!reusable || !coalesce || !cache || tracingFormats() || keepPlacedSrv() ||
                mirror.records.size() < 16384 || !currentBufferTable(mirror.records)) {
                // An uncached build overwrites the bytes of its destination, too.
                if (previous && previous == reusable) {
                    device.bindings_.reset();
                }
                return {};
            }
            auto directory = std::move(device.bindings_);
            if (!previous || directory->count != reusable->count) {
                traceRebuild(directory.get(), previous.get(), reusable->count);
                previous.reset();
                directory = std::make_unique<BindingDirectory>(reusable->count);
            }
            validateRegions(mirror, *directory);
            return directory;
        }
        void fullBufferTable(HeapMirror& mirror, uint32_t count, BufferEntry* entries,
                             const std::shared_ptr<BoundPages>& reusable) {
            static const bool coalesce = !std::getenv("MARTINI_NO_HEAP_RUNS");
            auto start = SubmissionTimes::stamp();
            // Publish only after every registration has been validated. A rejected
            // command must not expose a partially rebuilt directory to the next one.
            std::shared_ptr<BoundPages> previous;
            auto directory = acquireDirectory(mirror, reusable, coalesce, previous);
            auto validated = SubmissionTimes::stamp();
            std::vector<HeapBinding> batch;
            if (directory) {
                auto* published = previous ? bufferEntries(previous->data) : entries;
                resolvePages(*directory, *reusable, mirror, entries, published, batch);
            } else {
                mapUncached(mirror, count, entries, reusable.get(), coalesce ? &batch : nullptr);
            }
            auto mapped = SubmissionTimes::stamp();
            if (!batch.empty()) {
                std::ranges::sort(batch, {},
                                  [](const HeapBinding& item) { return item.view.address; });
                if (directory) {
                    reuseRanges(mirror, entries, batch, *directory);
                }
                bindRuns(mirror, entries, batch, directory.get());
            }
            auto bound = SubmissionTimes::stamp();
            if (directory) {
                publishPages(*directory, *reusable, mirror);
                directory->published = reusable;
                device.bindings_ = std::move(directory);
            }
            heapTimes.validate += validated - start;
            heapTimes.map += mapped - validated;
            heapTimes.bind += bound - mapped;
            heapTimes.publish += SubmissionTimes::stamp() - bound;
            heapTimes.candidates += batch.size();
        }
        // native/textures/bake.rs::HeapDrawScan. Heap access does not imply
        // that all resident slots can be reached by this shader. Only look at
        // the words in its root constants, CBVs and small parameter buffers.
        struct TextureSlots {
            uint32_t count;
            unsigned groups = UINT32_MAX;
            std::set<uint32_t> indices{};
            void add(uint32_t slot) {
                if (slot < count) {
                    indices.insert(slot);
                }
            }
            void scan(GraphicsDevice& graphics, BufferView view) {
                if (!view.address || view.size < 4) {
                    return;
                }
                std::array<uint32_t, 1024> words;
                auto size = std::min<size_t>(view.size, sizeof(words));
                auto buf = std::span(reinterpret_cast<uint8_t*>(words.data()), size);
                if (!graphics.readViewBytes(view.address, buf)) {
                    size = std::min<size_t>(size, 256);
                    if (!graphics.readViewBytes(view.address, buf.first(size))) {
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
        void materialTextures(TextureSlots& slots, const HeapMirror& mirror,
                              const Bindings& bindings, const shader::MetalProgram& program,
                              MaterialTextures layout) {
            // Discovery is additive. If a table is temporarily unavailable,
            // leave the normal shader binding and its diagnostics in charge.
            auto read = [&](unsigned index) -> std::optional<ResolvedBuffer> {
                try {
                    return resolveBuffer(bindings, program, program.buffers[index]);
                } catch (const shader::Error&) {
                    return {};
                }
            };
            auto params = read(layout.parameters);
            uint32_t offset = 0;
            if (!params || params->size != MaterialTextures::parameterSize || !params->address ||
                params->address > UINT64_MAX - params->size ||
                !readSlot(params->address + MaterialTextures::pointerOffset, offset)) {
                return;
            }
            auto bank = read(layout.bank);
            if (!bank) {
                return;
            }
            auto at = MaterialTextures::address(bank->address, bank->size, offset);
            MaterialTextures::Entries entries;
            if (!at || !readSlot(*at, entries)) {
                return;
            }
            auto first = bindings.heaps[0]->data().address;
            MaterialTextures::visit(entries, [&](uint32_t slot) {
                if (!slot || slot >= slots.count || slots.indices.contains(slot)) {
                    return;
                }
                auto* view = textureSlot(mirror, first, slot);
                if (view && !view->isUav() && imageCandidate(*view)) {
                    slots.add(slot);
                }
            });
        }
        void scanPixelParameters(TextureSlots& slots, const Bindings& bindings,
                                 const shader::MetalProgram& program) {
            for (unsigned i = 0; i < program.buffers.size(); ++i) {
                auto& b = program.buffers[i];
                if (b.direct || b.heap || b.vertex || b.attribute ||
                    ((program.writableBuffers >> i) & 1u)) {
                    continue;
                }
                auto at = bindingAddress(bindings, program, b);
                auto v = entryView(at);
                if (v && !v->isUav() && v->described && v->descriptor()[1] == 1) {
                    auto view = heapBuffer(*v);
                    if (view.size <= 512) {
                        slots.scan(device, view);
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
            entries = std::min(entries, slots.count - start);
            if (!mirror.captured) {
                for (unsigned i = 0; i < entries; ++i) {
                    auto* view = entryView(address + 32ull * i);
                    if (view && view->kind == DescriptorViews::constant) {
                        slots.scan(device, heapBuffer(*view));
                    }
                }
                return;
            }
            while (entries) {
                auto size = std::min(entries, DescriptorViews::blockSlots -
                                                  start % DescriptorViews::blockSlots);
                for (auto& entry : mirror.records.range(start, size)) {
                    if (entry.second->kind == DescriptorViews::constant) {
                        slots.scan(device, heapBuffer(*entry.second));
                    }
                }
                start += size;
                entries -= size;
            }
        }
        void heapDrawScan(TextureSlots& slots, const HeapMirror& mirror, const Bindings& bindings,
                          const shader::MetalProgram& program) {
            auto& args = bindings.stage->args;
            auto& heap = bindings.heaps[0]->data();
            for (unsigned slot = 0; slot < args.size(); ++slot) {
                auto& arg = args[slot];
                for (auto word : arg.values) {
                    slots.add(word);
                }
                if (arg.table) {
                    scanTable(slots, mirror, heap, arg.address, tableCheckCount(program, slot));
                } else if (arg.constantBuffer) {
                    slots.scan(device, {arg.address, 4096, 0});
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
        uint32_t readIndex(BufferView view, uint64_t at) {
            uint32_t value = 0;
            if (view.address && at <= view.size && view.size - at >= 4 &&
                view.address <= UINT64_MAX - at && readSlot(view.address + at, value)) {
                return value;
            }
            return 0;
        }
        void countedTextures(TextureSlots& slots, const Bindings& bindings,
                             const shader::MetalProgram& program) {
            auto& reach = *program.textureReach;
            if (!reachEnabled(*bindings.stage, reach)) {
                return;
            }
            auto count = resolveBuffer(bindings, program, reach.count);
            auto n = readIndex(count, 0);
            if (!n) {
                return;
            }
            auto records = resolveBuffer(bindings, program, reach.records);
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
                          const shader::MetalProgram& program) {
            auto& list = *program.textureList;
            auto indices = resolveBuffer(bindings, program, list.indices);
            auto records = resolveBuffer(bindings, program, list.records);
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
                auto preferred = readIndex(records, uint64_t(a) + list.secondField);
                if (!preferred) {
                    preferred = readIndex(records, uint64_t(a) + list.firstField);
                }
                slots.add(preferred & 0x07ffffff);
                slots.add(readIndex(records, uint64_t(c) + list.firstField) & 0x07ffffff);
                slots.add(readIndex(records, uint64_t(c) + list.secondField) & 0x07ffffff);
            }
        }
        void collectLoopTextures(TextureSlots& slots, const Bindings& bindings,
                                 const shader::MetalProgram& program,
                                 const shader::LoopBinding& loop) {
            if (loop.sampler) {
                return;
            }
            auto first = descriptorValue(bindings, program, loop.first);
            auto stop = descriptorValue(bindings, program, loop.end);
            if (first >= stop || stop - first > slots.count) {
                return;
            }
            if (loop.nextLimit) {
                auto limit = descriptorValue(bindings, program, *loop.nextLimit);
                stop = std::min(stop, limit ? limit - 1 : 0);
            }
            for (auto i = first; i < stop; ++i) {
                Prefetch prefetch{i, loop.buffer};
                auto offset = descriptorOffset(bindings, program, loop.image.origin, &prefetch);
                if (!prefetch.outside && !(offset % 32)) {
                    slots.add(offset / 32);
                }
            }
        }
        void indexedSlots(TextureSlots& slots, const ShaderWork& work, const ImageOperands& plan) {
            const auto& program = *plan.stage;
            const auto& b = work.bindings;
            bool compute = work.kind == ShaderWork::dispatch;
            for (auto i : plan.indexed) {
                auto offset = descriptorOffset(b, program, program.images[i].origin);
                if (!(offset % 32)) {
                    slots.add(offset / 32);
                }
            }
            for (const auto& loop : program.loopBindings) {
                collectLoopTextures(slots, b, program, loop);
            }
            if (program.textureReach) {
                countedTextures(slots, b, program);
            }
            if (program.textureList && compute && !work.records.args && !(work.args[3] & 0x20)) {
                listTextures(slots, b, program);
            }
        }
        void referencedTextures(TextureSlots& slots, const HeapMirror& mirror,
                                const Bindings& bindings, const shader::MetalProgram& program,
                                bool fragment) {
            if (program.textureReach) {
                countedTextures(slots, bindings, program);
            } else if (program.textureList) {
                listTextures(slots, bindings, program);
            } else {
                heapDrawScan(slots, mirror, bindings, program);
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
        // A scanned parameter is only a candidate, not an instruction to
        // access this descriptor. Reject non-images before trying each
        // shader reference. A direct image binding still diagnoses errors.
        static bool imageCandidate(const DescriptorViews::View& v) {
            if (v.placed()) {
                return v.placementAddress() && v.words[0] >= 2 && v.words[0] <= 4;
            }
            return v.kind == DescriptorViews::shader || v.kind == DescriptorViews::unordered;
        }
        static bool matchesImageAccess(const DescriptorViews::View& v,
                                       const shader::ImageBinding& ref,
                                       std::span<const shader::ImageBinding> refs) {
            if (v.described && heapViewDimension(v) != ref.dimension) {
                return false;
            }
            if (ref.writable || !v.isUav()) {
                return !ref.writable || v.isUav();
            }
            // Resolve a UAV as writable even when the load precedes the store.
            return std::ranges::none_of(refs, [&](const auto& other) {
                return other.dimension == ref.dimension && other.writable;
            });
        }
        id<MTLTexture> indexedTexture(const DescriptorViews::View& v,
                                      std::span<const shader::ImageBinding> refs) {
            if (!imageCandidate(v) || nullImage(v) || !v.imageRange()) {
                return nil;
            }
            for (auto& ref : refs) {
                if (!matchesImageAccess(v, ref, refs)) {
                    continue;
                }
                try {
                    if (auto match = resolveImage(v, ref, true)) {
                        return match;
                    }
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
                                     uint64_t address, ImageWords& control) {
            auto type = imageType(desc, v);
            if (!type || desc.dimension < 2 || !desc.width || !desc.height) {
                return {};
            }
            // The low half of guest image descriptor word 4 holds the volume's
            // level-zero depth minus one. Keep it independent of the UAV slice
            // window in control.x and of any trimmed Metal allocation.
            if (type == 10 && desc.dimension == 4 && desc.depth) {
                control[2] = desc.depth - 1u;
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
        ImageWords textureWords(const DescriptorViews::View& v, ImageWords& control) {
            if (v.placed()) {
                ResourceDesc desc{};
                std::memcpy(&desc, v.words.data(), sizeof(desc));
                return imageWords(desc, v, v.placementAddress(), control);
            }
            if (!v.resource || (v.described && v.descriptor()[1] == 1)) {
                return {};
            }
            auto obj = device.keep(reinterpret_cast<Object*>(v.resource));
            if (!obj || obj->methods != device.resources_.data()) {
                return {};
            }
            return imageWords(obj->data().resource, v, obj->data().address, control);
        }
        ImageWords imageControl(const DescriptorViews::View& v) {
            static const auto enabled = [](const char* name) {
                auto value = std::getenv(name);
                return !value || std::string_view(value) != "0";
            };
            static const auto* range = std::getenv("MARTINI_VOLUME_UAV_RANGE");
            static const bool volume = range && std::string_view(range) == "1";
            static const bool trim = enabled("MARTINI_TEXTURE_TRIMMED_LOD");
            if (v.kind == DescriptorViews::constant || !v.described || v.descriptor()[1] < 2) {
                return {};
            }
            return {v.imageWord(trim ? device.trimmedLevels(v) : 0, volume), v.strideWord(false, 0),
                    0, 0};
        }
        std::optional<uint64_t> imageAddress(const Bindings& b, const shader::MetalProgram& program,
                                             const shader::ImageBinding& image) {
            const auto& ref = image.origin;
            if (!ref.heap) {
                return bindingAddress(b, program, ref);
            }
            if (!b.heaps[0]) {
                return {};
            }
            auto offset = descriptorOffset(b, program, ref);
            // Dynamic reads may be speculatively bound even if their branch is
            // never entered. Use the same null slot as the GPU heap lookup.
            if (!image.writable && !image.atomic && offset % 32 == 0 &&
                offset / 32 >= b.heaps[0]->data().descriptors.count &&
                std::ranges::any_of(ref.index.steps, [](const auto& step) {
                    return step.code == shader::DescriptorStep::read;
                })) {
                return {};
            }
            return heapEntry(b, false, offset);
        }
        BufferSlice directImageWords(const ImageRecords& records) {
            auto storage = tableSpace(2 * records.size(), sizeof(ImageWords));
            auto words = reinterpret_cast<ImageWords*>(
                static_cast<uint8_t*>(storage.buffer.contents) + storage.offset);
            auto controls = words + records.size();
            for (auto& view : records) {
                auto& control = *controls++;
                control = view ? imageControl(*view) : ImageWords{};
                *words++ = view ? textureWords(*view, control) : ImageWords{};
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
        struct ImageLayout {
            uint32_t identity = 0;
            ImageWords words{}, control{};
        };
        void bindTexture(HeapMirror& mirror, uint32_t slot, const SlotView& view,
                         id<MTLTexture> tex) {
            auto& table = mirror.textures;
            if (!mirror.captured) {
                table.images->setClamp(slot, imageControl(view)[0]);
            }
            if (table.images) {
                table.images->bound.push_back(slot);
            }
            auto base = static_cast<uint8_t*>(table.data.contents) + 16;
            reinterpret_cast<MTLResourceID*>(base)[slot] = tex.gpuResourceID;
            table.addTexture(tex);
            // A UAV or depth slot may transition between consecutive
            // uses. Do not treat publication as a permanent read.
            if (!view.isUav() && !depthFormat(tex.pixelFormat)) {
                mirror.visited.insert(slot);
            }
        }
        ImageWords* beginImageTable(HeapTable& table, uint32_t count, bool cache) {
            if (!cache) {
                return makeWordTable(table, count, true);
            }
            auto storage = table.images = takeReplica<ImageStorage>(count);
            returnReplica(storage);
            if (!storage->data) {
                auto words = makeWordTable(table, count, true);
                storage->data = table.data;
                return words;
            }
            table.data = storage->data;
            retainTable(table);
            countScratch(table.data);
            auto header = static_cast<uint32_t*>(table.data.contents);
            auto entries = reinterpret_cast<MTLResourceID*>(header + 4);
            for (auto slot : storage->bound) {
                entries[slot] = {};
            }
            storage->bound.clear();
            storage->restoreClamps();
            ++heapTimes.sharedImages;
            return reinterpret_cast<ImageWords*>(header + header[1] / 4);
        }
        // Both lists are sorted by slot. Clear holes, including the tail, even
        // when a former image has become a buffer or an invalid generation.
        struct ImagePatch {
            ImageWords* words;
            ImageWords* controls;
            std::span<const uint64_t> old;
            void write(size_t slot, const ImageWords& value, const ImageWords& control) {
                words[slot] = value;
                controls[slot] = control;
            }
            void clearBefore(uint32_t slot) {
                while (!old.empty() && (old.front() >> 32) < slot) {
                    auto i = old.front() >> 32;
                    write(i, {}, {});
                    old = old.subspan(1);
                }
            }
            bool matches(uint32_t slot, uint32_t identity) {
                clearBefore(slot);
                if (old.empty() || (old.front() >> 32) != slot) {
                    return false;
                }
                auto previous = uint32_t(old.front());
                old = old.subspan(1);
                return identity && previous == identity;
            }
        };
        std::vector<uint64_t> imageKeys{};
        uint32_t updateLayout(const DescriptorViews::Mirror::Entry& entry, ImagePatch& patch) {
            auto [slot, identity, v] = entry;
            auto* layout = identity ? device.imageLayout(slot) : nullptr;
            if (layout && layout->identity == identity) {
                patch.write(slot, layout->words, layout->control);
                ++heapTimes.imageHits;
                return identity;
            }
            auto control = imageControl(*v);
            auto words = textureWords(*v, control);
            patch.write(slot, words, control);
            if (!layout || (v->placed() && v->minLod())) {
                return 0;
            }
            *layout = {identity, words, control};
            return identity;
        }
        void updateImagePage(const DescriptorViews::Index& index, ImageStorage::Page& page,
                             ImagePatch& patch) {
            // Revisions change on byte edits and handle retirement. Only
            // immutable metadata can skip the merge. Texture IDs and usage
            // declarations are still resolved independently for every table.
            if (page.revision && page.revision == index.revision) {
                heapTimes.imageHits += page.keys.size();
                heapTimes.retainedImages += page.keys.size();
                return;
            }
            patch.old = page.keys;
            imageKeys.clear();
            imageKeys.reserve(index.imageEntries.size());
            bool stable = true;
            for (auto i : index.imageEntries) {
                const auto& entry = index.slots[i];
                auto identity = entry.identity;
                if (patch.matches(entry.first, identity)) {
                    ++heapTimes.retainedImages;
                    ++heapTimes.imageHits;
                } else {
                    identity = updateLayout(entry, patch);
                }
                stable &= identity != 0;
                imageKeys.push_back((uint64_t(entry.first) << 32) | identity);
            }
            patch.clearBefore(UINT32_MAX);
            page.keys.swap(imageKeys);
            page.revision = stable ? index.revision : 0;
        }
        void fillImageTable(HeapMirror& mirror, ImagePatch patch) {
            auto& records = mirror.records;
            auto storage = mirror.textures.images;
            auto& pages = storage->pages;
            auto count = std::max<size_t>(1, records.pages.size());
            if (pages.size() != count) {
                // A discontiguous heap can switch to a flat snapshot. Remove
                // all previous entries before changing the page boundaries.
                for (auto& page : pages) {
                    patch.old = page.keys;
                    patch.clearBefore(UINT32_MAX);
                }
                pages.clear();
                pages.resize(count);
            }
            size_t page = 0;
            records.eachIndex(
                [&](const auto& index) { updateImagePage(index, pages[page++], patch); });
        }
        void makeTextureTable(HeapMirror& mirror, uint32_t count) {
            auto started = SubmissionTimes::stamp();
            auto images = mirror.records.images();
            auto& table = mirror.textures;
            bool cache =
                table.images || (images >= 4096 && count <= (2u << 20) && !keepPlacedSrv());
            if (table.images) {
                // A later shader needs arbitrary metadata. Upgrade in place
                // so earlier encoders see the same union of texture IDs.
                table.images->restoreClamps();
            }
            auto words =
                table.images ? table.images->words() : beginImageTable(table, count, cache);
            auto controls = words + size_t(count) + 1;
            if (cache) {
                DetailSpan waiting(profile.sink, Activity::lock, profile.frame, profile.sequence);
                std::scoped_lock lock(device.layoutLock_);
                waiting.end();
                device.imageLayouts_.resize((count + 1023) / 1024);
                fillImageTable(mirror, {words, controls, {}});
            } else {
                mirror.records.eachImage([&](const auto& entry) {
                    auto& control = controls[entry.first];
                    control = imageControl(*entry.second);
                    words[entry.first] = textureWords(*entry.second, control);
                });
            }
            heapTimes.images += SubmissionTimes::stamp() - started;
            heapTimes.imageViews += images;
        }
        const SlotView* textureSlot(const HeapMirror& mirror, uint64_t address, uint32_t slot) {
            if (!mirror.captured) {
                return entryView(address + 32ull * slot);
            }
            auto* entry = mirror.records.find(slot);
            return entry ? entry->second : nullptr;
        }
        void textureTable(HeapMirror& mirror, const TextureSlots& slots, uint64_t address,
                          std::span<const shader::ImageBinding> refs) {
            auto& table = mirror.textures;
            if (!table.data) {
                if (mirror.captured) {
                    makeTextureTable(mirror, slots.count);
                } else {
                    beginImageTable(table, slots.count, true);
                }
            }
            for (auto slot : slots.indices) {
                if (mirror.visited.contains(slot)) {
                    continue;
                }
                auto* view = textureSlot(mirror, address, slot);
                if (!view) {
                    continue;
                }
                if (auto tex = indexedTexture(*view, refs)) {
                    bindTexture(mirror, slot, *view, tex);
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
        static void checkDirtyPages(const DescriptorViews::Mirror& old,
                                    const DescriptorViews::Mirror& now,
                                    std::span<const uint32_t> dirty) {
            if (old.pages.empty() || old.pages.size() != now.pages.size()) {
                return;
            }
            unsigned changed = 0, missed = 0, bufferMisses = 0;
            for (size_t i = 0; i < old.pages.size(); ++i) {
                const auto& a = *old.pages[i];
                const auto& b = *now.pages[i];
                if (&a == &b) {
                    continue;
                }
                ++changed;
                auto first = i * DescriptorViews::blockSlots;
                auto page = std::ranges::lower_bound(dirty, first);
                if (page == dirty.end() || *page >= first + DescriptorViews::blockSlots) {
                    ++missed;
                    bufferMisses += !std::ranges::equal(a.slots, b.slots, [](auto& x, auto& y) {
                        return x.first == y.first && x.identity == y.identity;
                    });
                }
            }
            std::fprintf(stderr, "Metal dirty: pages=%zu changed=%u missed=%u records=%u\n",
                         dirty.size(), changed, missed, bufferMisses);
        }
        static void auditDescriptors(DescriptorMarks& watch, const DescriptorViews::Mirror& now) {
            if (now.pages.empty()) {
                return;
            }
            std::scoped_lock audit(watch.auditLock);
            std::vector<uint32_t> dirty;
            for (size_t i = 0; i < watch.chunks.size(); ++i) {
                if (__atomic_load_n(&watch.chunks[i], __ATOMIC_ACQUIRE) &&
                    __atomic_exchange_n(&watch.chunks[i], 0, __ATOMIC_ACQ_REL)) {
                    dirty.push_back(uint32_t(i * 128));
                }
            }
            checkDirtyPages(watch.audited, now, dirty);
            watch.audited.pages = now.pages;
        }
        void captureHeap(Object* heap, DescriptorViews::Mirror& records) {
            auto& data = heap->data();
            // API marks do not cover ordinary guest stores. Recheck all token
            // heads after waits, sharing the immutable directory and unchanged
            // pages across commands, even across different guest submits.
            auto begin = profile.sink ? now() : 0;
            records = device.mirrorHeap(data);
            if (profile.sink) {
                auto end = now();
                profile.sink->detail(Activity::descriptorScan, profile.frame, profile.sequence,
                                     begin, end, 0, data.descriptors.count);
                profile.sink->detail(Activity::cacheHits, profile.frame, profile.sequence, end, end,
                                     0, records.reusedSlots);
                profile.sink->detail(Activity::cacheMisses, profile.frame, profile.sequence, end,
                                     end, 0, data.descriptors.count - records.reusedSlots);
            }
            auto* watch = device.activeWatch_.load(std::memory_order_acquire);
            if (watch && watch->marks.start == data.address) {
                auditDescriptors(*watch, records);
            }
            heapTimes.scannedSlots += data.descriptors.count;
            heapTimes.unchangedSlots += records.reusedSlots;
            ++heapTimes.snapshots;
        }
        static bool samplesOnly(const shader::MetalProgram& program) {
            // Metadata loads can name slots that never acquire a texture ID.
            // Only sampling is closed over the set of IDs we actually bind.
            return !program.heapBuffers && !program.heapImageWords &&
                   std::ranges::all_of(program.heapTextures, [](const auto& image) {
                       return image.sampled && !image.writable && !image.metadataOnly;
                   });
        }
        HeapMirror& currentMirror(Object* heap, const shader::MetalProgram& program) {
            auto& mirror = mirrors[heap];
            auto count = heap->data().descriptors.count;
            if (!mirror.captured && (needsHeapSnapshot || count < 65536 || count > (2u << 20) ||
                                     keepPlacedSrv() || !samplesOnly(program))) {
                auto started = SubmissionTimes::stamp();
                captureHeap(heap, mirror.records);
                heapTimes.scan += SubmissionTimes::stamp() - started;
                mirror.captured = true;
                if (mirror.textures.data) {
                    makeTextureTable(mirror, count);
                }
            }
            return mirror;
        }
        HeapMirror* prepareHeap(const Bindings& bindings, const shader::MetalProgram& program,
                                const RenderPipeline* render = nullptr,
                                unsigned groups = UINT32_MAX) {
            CpuProfile::Scope timed(profile, CpuProfile::heap);
            if (!program.heapBuffers && program.heapTextures.empty()) {
                return nullptr;
            }
            auto* heap = bindings.heaps[0].get();
            if (!heap) {
                return nullHeap(program);
            }
            auto& mirror = currentMirror(heap, program);
            auto count = heap->data().descriptors.count;
            TextureSlots slots{count, groups};
            if (!program.heapTextures.empty()) {
                {
                    CpuProfile::Scope scan(profile, CpuProfile::discovery);
                    referencedTextures(slots, mirror, bindings, program, render != nullptr);
                    if (render && render->materials()) {
                        materialTextures(slots, mirror, bindings, program, *render->materials());
                    }
                }
                textureTable(mirror, slots, heap->data().address, program.heapTextures);
                endBlit();
            }
            if (program.heapBuffers) {
                // A texture discovery list is not proof of buffer reach. The GPU
                // can produce indices after this CPU pass, including slot zero.
                bufferTable(mirror, count);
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
                auto size = bufferWrites.size() + mirror.writes.size();
                for (const auto& page : mirror.borrowedWrites) {
                    size += page->size();
                }
                bufferWrites.reserve(size);
                bufferWrites.insert(bufferWrites.end(), mirror.writes.begin(), mirror.writes.end());
                for (const auto& page : mirror.borrowedWrites) {
                    bufferWrites.insert(bufferWrites.end(), page->begin(), page->end());
                }
                mirror.published = true;
            }
        }
        static void bindHeap(HeapMirror* mirror, const shader::MetalProgram& program,
                             const auto& bind) {
            if (!mirror) {
                return;
            }
            if (program.heapBuffers) {
                auto usage = program.heapBufferWrites ? MTLResourceUsageRead | MTLResourceUsageWrite
                                                      : MTLResourceUsageRead;
                bind(mirror->buffers, 29, usage);
            }
            if (!program.heapTextures.empty()) {
                auto writes =
                    std::ranges::any_of(program.heapTextures, &shader::ImageBinding::writable);
                auto usage =
                    writes ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead;
                bind(mirror->textures, 27, usage);
            }
        }
        // A remap replaces the table, not the command. Keep one union of all
        // revisions until retirement, including those no longer in mirrors.
        MetalBackend::CommandHeaps heaps{};
        void declareHeap(HeapTable& table, unsigned slot, MTLResourceUsage usage,
                         const auto& declare) {
            // Preparation can precede a rejected draw. Charge only declared tables,
            // keeping fallback resources on the table for every subsequent bind.
            for (const auto& pins : table.pendingPins) {
                if (!device.backend_.collectStableHeap(heaps, pins->cache, pins->resources)) {
                    for (auto buffer : pins->resources) {
                        table.add(buffer);
                    }
                }
            }
            table.pendingPins.clear();
            if (device.backend_.collectHeap(heaps, table.residency, table.data, table.resources,
                                            table.writable)) {
                return;
            }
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
        void bindComputeHeap(id<MTLComputeCommandEncoder> enc, HeapMirror* mirror,
                             const shader::MetalProgram& program) {
            bindHeap(mirror, program, [&](HeapTable& table, unsigned slot, MTLResourceUsage usage) {
                [enc setBuffer:table.data offset:0 atIndex:slot];
                declareHeap(table, slot, usage, [&](const auto& views, MTLResourceUsage access) {
                    heldCompute.declare(enc, views, access);
                });
            });
        }
        void bindRasterHeap(auto& enc, HeapMirror* mirror, const shader::MetalProgram& program,
                            StageSlot stage) {
            constexpr MTLRenderStages stages[] = {MTLRenderStageVertex, MTLRenderStageFragment,
                                                  MTLRenderStageMesh};
            bindHeap(mirror, program, [&](HeapTable& table, unsigned slot, MTLResourceUsage usage) {
                stageBuffer(enc, stage, table.data, slot);
                declareHeap(table, slot, usage, [&](const auto& views, MTLResourceUsage access) {
                    rasterUse(enc, views, access, stages[unsigned(stage)]);
                });
            });
        }
        // A stage can name more views than Metal has buffer slots. Unlike the
        // heap at 29 these records have no header; range.x holds the offset.
        BufferSlice compactViews(const ShaderWork& work, const shader::MetalProgram& program,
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
                auto src = shaderBuffer(work, program, i, entry.words);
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
        void computeResources(id<MTLComputeCommandEncoder> enc, const ShaderWork& work,
                              const shader::MetalProgram& program, bool boundSeparately,
                              MetalFXTemporal::Upload* upload) {
            CpuProfile::Scope timed(profile, CpuProfile::buffers);
            const auto& bindings = work.bindings;
            if (program.imageWords) {
                auto words = directImageWords(stageRecords);
                [enc setBuffer:words.buffer offset:words.offset atIndex:23];
            }
            if (program.heapSamplers || program.samplerWords) {
                [enc setBuffer:indexedSamplers(bindings, program.samplerWords) offset:0 atIndex:25];
            }
            if (program.needsRoots()) {
                auto values = inlineValues(bindings, program, work.bindings.inlineRoot.get());
                if (heldCompute.changed(values)) {
                    [enc setBytes:values.data() length:sizeof(values) atIndex:28];
                }
            } else {
                // A direct view or a dispatch-count constant can occupy 28.
                heldCompute.roots.reset();
            }
            if (boundSeparately) {
                return;
            }
            if (program.bufferTable) {
                auto storage =
                    compactViews(work, program, [&](const auto& group, MTLResourceUsage usage) {
                        heldCompute.declare(enc, group, usage);
                    });
                [enc setBuffer:storage.buffer offset:storage.offset atIndex:24];
                return;
            }
            std::array<std::array<uint32_t, 8>, 29> ranges{};
            unsigned i = 0;
            for (; i < program.buffers.size(); ++i) {
                auto src = shaderBuffer(work, program, i, ranges.at(i));
                if (upload) {
                    upload->bind(i, {src.buffer, src.offset, ranges.at(i)[1]});
                }
                [enc setBuffer:src.buffer offset:0 atIndex:i];
            }
            if (i) {
                [enc setBytes:ranges.data() length:i * 32 atIndex:30];
            }
        }
        id<MTLTexture> sampleImage(uint64_t at, const shader::ImageBinding& image,
                                   ImageRecords& records, size_t i) {
            if (image.metadataOnly) {
                records[i] = entryView(at);
                return nil;
            }
            const auto& view = descriptor(at, image.origin);
            if (!records.empty()) {
                records[i] = &view;
            }
            auto texture = imageTexture(view, image);
            if (graph) {
                graph->image(texture, image, i, &records == &fragmentRecords);
            }
            return texture;
        }
        std::vector<id<MTLTexture>> sampledImages(const Bindings& b,
                                                  const shader::MetalProgram& program,
                                                  ImageRecords& records) {
            CpuProfile::Scope timed(profile, CpuProfile::images);
            if (graph) {
                graph->layout(program);
            }
            std::vector<id<MTLTexture>> images(program.images.size());
            records.clear();
            if (program.imageWords) {
                records.resize(images.size());
            }
            // Atomics establish backing first. The texture and its shader
            // metadata must refer to the same descriptor, even on a ring heap.
            for (bool atomic : {true, false}) {
                for (size_t i = 0; i < program.images.size(); ++i) {
                    const auto& image = program.images[i];
                    if (image.atomic != atomic || (image.metadataOnly && !program.imageWords)) {
                        continue;
                    }
                    if (auto at = imageAddress(b, program, image)) {
                        images[i] = sampleImage(*at, image, records, i);
                    }
                }
            }
            // Resolving a placed texture can begin a blit, including on the first draw.
            endBlit();
            return images;
        }
        uint64_t queryTitle(const Bindings& bindings, const shader::MetalProgram& program,
                            const shader::BufferBinding& source) {
            if (!source.direct) {
                auto location = bindingAddress(bindings, program, source);
                auto v = entryView(location);
                if (v && v->structureLocation()) {
                    return v->structureLocation();
                }
            }
            return resolveBuffer(bindings, program, source).address;
        }
        void bindStructures(id<MTLComputeCommandEncoder> enc, const Bindings& bindings,
                            const shader::MetalProgram& program) {
            if (program.querySources.empty()) {
                return;
            }
            if (program.querySources.size() > 4 || !device.metal_.supportsRaytracing) {
                throw shader::Error("unsupported acceleration structure query");
            }
            unsigned slot = 0;
            for (const auto& source : program.querySources) {
                auto title = queryTitle(bindings, program, source);
                auto top = device.backend_.topLevel(title);
                if (!top) {
                    throw shader::Error("missing top-level acceleration structure");
                }
                top->bind(enc, slot);
                ++slot;
            }
        }
        void traceCompute(const ShaderRef& stage) const {
            static const bool enabled = ProbeRound::enabled("MARTINI_TRACE_COMPUTE");
            if (!enabled || !stage || !samples) {
                return;
            }
            if (auto sample = samples->computeIndex()) {
                std::fprintf(stderr, "compute stage: frame=%llu command=%llu sample=%u shader=%s\n",
                             profile.frame, profile.sequence, sample, stage->hash.c_str());
            }
        }
        void checkLightness(id<MTLComputeCommandEncoder> enc) {
            auto counters = [command.device newBufferWithLength:12
                                                        options:MTLResourceStorageModeShared];
            if (!counters) {
                throw shader::Error("lightness verification counters");
            }
            std::memset(counters.contents, 0, 12);
            [enc setBuffer:counters offset:0 atIndex:24];
            auto frame = profile.frame;
            [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                auto* words = static_cast<const uint32_t*>(counters.contents);
                std::fprintf(
                    stderr,
                    "lightness check: frame=%llu completed=%d taps=%u differences=%u fallback=%u\n",
                    frame, done.status == MTLCommandBufferStatusCompleted, words[0], words[1],
                    words[2]);
            }];
        }
        // A per-command allocation keeps the CPU reader away from concurrent
        // GPU writers, including dispatches recorded on other guest queues.
        id<MTLBuffer> bvhCounts = nil;
        void bindCounts(id<MTLComputeCommandEncoder> enc, const ShaderRef& stage,
                        const shader::MetalProgram& program) {
            if (program.rayPath != shader::MetalProgram::RayPath::software || !stage ||
                !stage->rayCounterBase()) {
                return;
            }
            if (!bvhCounts) {
                constexpr size_t bytes = RayCount::capacity * sizeof(uint32_t);
                auto counters = [command.device newBufferWithLength:bytes
                                                            options:MTLResourceStorageModeShared];
                if (!counters) {
                    throw shader::Error("BVH node counters");
                }
                std::memset(counters.contents, 0, bytes);
                auto frame = profile.frame;
                [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    if (done.status == MTLCommandBufferStatusCompleted) {
                        auto data = static_cast<const uint32_t*>(counters.contents);
                        noteRayCounts({data, RayCount::capacity}, frame);
                    }
                }];
                bvhCounts = counters;
            }
            [enc setBuffer:bvhCounts offset:0 atIndex:22];
        }
        struct InputFill {
            std::string hash;
            uint64_t slot, entry;
            uint8_t byte;
            static std::optional<InputFill> parse(const char* setting) {
                if (!setting) {
                    return {};
                }
                auto text = std::string_view(setting);
                auto first = text.find(':');
                auto dot = text.find('.', first);
                auto last = text.find(':', dot);
                if (!first || last == text.npos) {
                    return {};
                }
                auto slot = PassWindow::number(text.substr(first + 1, dot - first - 1));
                auto entry = PassWindow::number(text.substr(dot + 1, last - dot - 1));
                auto byte = PassWindow::number(text.substr(last + 1));
                if (!slot || !entry || !byte || *byte > 255) {
                    return {};
                }
                return InputFill{std::string(text.substr(0, first)), *slot, *entry, uint8_t(*byte)};
            }
        };
        void debugFill(const ShaderWork& work) {
            static const auto request = InputFill::parse(std::getenv("MARTINI_DEBUG_FILL_INPUT"));
            if (!request || !namedStage(work, request->hash)) {
                return;
            }
            auto& args = work.bindings.stage->args;
            if (request->slot >= args.size()) {
                return;
            }
            auto& root = args[request->slot];
            if (!root.table || request->entry > (UINT64_MAX - root.address) / 32) {
                return;
            }
            auto view = entryView(root.address + 32 * request->entry);
            if (!view || view->placed()) {
                return;
            }
            auto obj = device.keep(reinterpret_cast<Object*>(view->resource));
            if (obj) {
                fillShared(obj->data().texture, request->byte);
            }
        }
        static void fillShared(id<MTLTexture> tex, uint8_t byte) {
            if (!tex || tex.storageMode != MTLStorageModeShared || tex.sampleCount != 1) {
                return;
            }
            auto block = textureBlock(tex.pixelFormat);
            if (!block.bytes || block.block != 1) {
                return;
            }
            auto row = tex.width * block.bytes;
            std::vector<uint8_t> bytes(row * tex.height, byte);
            auto region = MTLRegionMake2D(0, 0, tex.width, tex.height);
            [tex replaceRegion:region
                   mipmapLevel:0
                         slice:0
                     withBytes:bytes.data()
                   bytesPerRow:row
                 bytesPerImage:bytes.size()];
        }
        std::optional<FixedView> fixedView(const Bindings& bindings, const shader::FixedRead& r) {
            auto& args = bindings.stage->args;
            if (r.slot >= args.size() || !args[r.slot].table) {
                return {};
            }
            auto base = args[r.slot].address;
            if (!base) {
                return FixedView{0, true};
            }
            auto offset = uint64_t(r.entry) * 32;
            if (offset > UINT64_MAX - base) {
                return {};
            }
            auto item = entryView(base + offset);
            if (!item || !(item->isBuffer() || item->kind == DescriptorViews::constant)) {
                return {};
            }
            auto view = heapBuffer(*item);
            return FixedView{view.size, !view.address};
        }
        void dispatchWork(const ShaderWork& work) {
            CpuProfile::Scope timed(profile, CpuProfile::compute);
            auto& data = work.pipeline->data();
            RenderVariant key;
            key.threadCounts = !work.records.args && (work.args[3] & 0x20);
            auto prepared = compiled(work, key);
            if (!prepared) {
                return;
            }
            auto stage = data.program->computeShader();
            const auto& primary = *prepared.compute;
            const auto* other = primary.second ? primary.second->translated.get() : nullptr;
            auto choice = stage ? computeDispatch(stage->hash, *primary.translated, other, false)
                                : ComputeDispatch{};
            if (choice.secondLast && primary.translated->querySources.empty()) {
                choice.secondLast = secondFits(stage->hash, *other, [&](const auto& read) {
                    return fixedView(work.bindings, read);
                });
            }
            if (choice.both) {
                encodeWalk(work, stage, choice.secondLast ? primary : *primary.second);
                encode(Barrier{});
            }
            encodeWalk(work, stage, choice.secondLast ? *primary.second : primary);
        }
        std::unique_ptr<PackCheck> preparePackCheck(const ComputePipeline& pipeline,
                                                    const ShaderWork& work, const ShaderRef& stage,
                                                    const std::vector<id<MTLTexture>>& images) {
            if (!pipeline.packCandidate ||
                !pipeline.samples->select(profile.frame,
                                          {work.args[0], work.args[1], work.args[2]})) {
                return {};
            }
            const auto& p = *pipeline.translated;
            if (work.records.args || !PackCheck::supported(p)) {
                std::fprintf(stderr, "shader check: skipped=%s unsupported dispatch\n",
                             stage->hash.c_str());
                return {};
            }
            auto check = std::make_unique<PackCheck>();
            for (unsigned i = 0; i < p.buffers.size(); ++i) {
                check->inputs[i] = shaderBuffer(work, p, i, check->ranges[i]).buffer;
            }
            check->grid = {work.args[0], work.args[1], work.args[2]};
            check->ready = check->prepare(p, images);
            if (check->ready) {
                beginBlit();
                check->initialize(blit);
                endBlit();
            } else {
                std::fprintf(stderr, "shader check: skipped=%s unsupported output\n",
                             stage->hash.c_str());
            }
            return check;
        }
        static void comparePack(const ComputePipeline& pipeline, id<MTLComputeCommandEncoder> enc,
                                const ShaderWork& work, const std::vector<id<MTLTexture>>& images,
                                const PackCheck& check) {
            auto count = unsigned(pipeline.translated->buffers.size());
            if (check.ready) {
                [enc setComputePipelineState:pipeline.packCandidate];
                check.bind(enc, count, images, true);
                launchGroups(enc, pipeline, work);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [enc setComputePipelineState:pipeline.state];
            }
            check.bind(enc, count, images, false);
        }
        uint32_t computeGroups(const ShaderWork& work, const ShaderRef& stage,
                               const ComputePipeline& pipeline) const {
            auto& program = *pipeline.translated;
            auto groups = work.records.args ? UINT32_MAX : work.args[0];
            if (!work.records.args && (work.args[3] & 0x20)) {
                groups = (uint64_t(groups) + pipeline.group.width - 1) / pipeline.group.width;
            }
            if (program.globalMemory && traceCoverage()) {
                std::fprintf(stderr,
                             "Metal global: shader=%s ops=%zu heap=%u writes=%u groups=%ux%ux%u "
                             "indirect=%u\n",
                             stage->hash.c_str(), passCount, unsigned(program.heapBuffers),
                             unsigned(program.globalWrites), groups, work.args[1], work.args[2],
                             unsigned(bool(work.records.args)));
            }
            return groups;
        }
        void compareUpscaling(const ShaderWork& work, const ShaderRef& stage,
                              const shader::MetalProgram& program,
                              const std::vector<id<MTLTexture>>& images) {
            using T = TemporalReconstruction;
            if ((!device.metalFX_ && !device.metalFXTemporal_) || !stage ||
                stage->digest != T::shaderID) {
                return;
            }
            if (!matchesUpscale(*stage, program, work, images)) {
                static std::once_flag skipped;
                std::call_once(skipped, [] {
                    std::fprintf(stderr, "MetalFX: unmatched inputs, retaining translation\n");
                });
                return;
            }
            end();
            if (device.metalFXTemporal_) {
                auto encoded =
                    device.metalFXTemporal_->encode(command, images, cameraUpload, order);
                static std::once_flag temporal, rejected;
                std::call_once(encoded ? temporal : rejected, [encoded] {
                    std::fprintf(stderr, "MetalFX: %s\n",
                                 encoded
                                     ? "encoded temporal, subject to GPU camera and exposure checks"
                                     : "no matching temporal upload, retaining translation");
                });
                return;
            }
            auto ok = device.metalFX_->encode(command, images[T::input], images[T::output], order);
            static std::once_flag applied, failed;
            std::call_once(ok ? applied : failed, [ok] {
                std::fprintf(stderr, "MetalFX: %s\n",
                             ok ? "encoded HDR spatial reference"
                                : "unavailable, retaining translation");
            });
        }
        static id<MTLComputePipelineState>
        computeStateForWork(const ComputePipeline& pipeline, const ShaderWork& work,
                            const ShaderRef& stage, const std::vector<id<MTLTexture>>& images) {
            if (!pipeline.reconstruction || !stage) {
                return pipeline.state;
            }
            auto match = matchesUpscale(*stage, *pipeline.translated, work, images);
            static std::once_flag applied, skipped;
            std::call_once(match ? applied : skipped, [match] {
                std::fprintf(stderr, "Leonida: %s\n",
                             match ? "encoded temporal reconstruction"
                                   : "unmatched inputs, retaining translation");
            });
            return match ? pipeline.reconstruction : pipeline.state;
        }
        void encodeWalk(const ShaderWork& work, const ShaderRef& stage,
                        const ComputePipeline& pipeline) {
            auto& data = work.pipeline->data();
            const auto& program = *pipeline.translated;
            twinTables(work.bindings, program, nullptr);
            auto images = sampledImages(work.bindings, program, stageRecords);
            if (device.traceInputs_) {
                device.traceInputs(*this, work, images, false);
            }
            auto groups = computeGroups(work, stage, pipeline);
            auto heap = prepareHeap(work.bindings, program, nullptr, groups);
            static const std::string_view target(std::getenv("MARTINI_WATCH_DISPATCH") ?: "");
            bool watch = !target.empty() && stage && stage->hash == target;
            if (watch) {
                end();
                MetalQueue::checkpoint(command, std::format("before-{}-{}", passCount, target));
            }
            auto batch = computeRecords(work, program, images);
            auto check = preparePackCheck(pipeline, work, stage, images);
            auto enc = computeEncoder(!images.empty() || !program.heapTextures.empty());
            traceCompute(stage);
            if (encoderStatus() && stage) {
                computeRange.record(passCount, stage);
            }
            device.labelWork(enc, *data.program, pipelineLabels);
            [enc setComputePipelineState:computeStateForWork(pipeline, work, stage, images)];
            for (size_t i = 0; i < pipeline.samplers.size(); ++i) {
                [enc setSamplerState:pipeline.samplers[i] atIndex:i];
            }
            samplerHeap(work.bindings, program, [&](id<MTLSamplerState> state, unsigned i) {
                [enc setSamplerState:state atIndex:i];
            });
            auto upload = device.metalFXTemporal_ && stage &&
                                  stage->digest == TemporalReconstruction::shaderID
                              ? &cameraUpload
                              : nullptr;
            if (upload) {
                upload->gain = {};
                upload->camera = {};
            }
            computeResources(enc, work, program, bool(check), upload);
            bindCounts(enc, stage, program);
            if (program.checksLightness) {
                checkLightness(enc);
            }
            if (program.atomicLocks) {
                [enc setBuffer:device.atomicLocks() offset:0 atIndex:21];
            }
            bindStructures(enc, work.bindings, program);
            bindComputeHeap(enc, heap, program);
            bindGlobalMemory(enc, program);
            for (size_t i = 0; i < images.size(); ++i) {
                [enc setTexture:images[i] atIndex:i];
            }
            if (check) {
                comparePack(pipeline, enc, work, images, *check);
            }
            debugFill(work);
            DetailSpan dispatch(profile.sink, Activity::dispatch, profile.frame, profile.sequence,
                                std::max(1u, batch.count));
            launchBatch(enc, pipeline, work, batch);
            dispatch.end();
            if (check && check->ready) {
                beginBlit();
                check->finish(command, blit, profile.frame, stage->hash);
                endBlit();
            }
            compareUpscaling(work, stage, program, images);
            publishTwins(true);
            if (watch) {
                end();
                MetalQueue::checkpoint(command, std::format("after-{}-{}", passCount, target));
            } else if (stage && MetalBackend::barrierAfter(stage->hash)) {
                endCompute();
            }
        }
        void launchBatch(id<MTLComputeCommandEncoder> enc, const ComputePipeline& pipeline,
                         const ShaderWork& work, const Batch& batch) {
            if (batch.count) {
                auto t = pipeline.translated->groupsPerDispatch > 1 ? MTLSizeMake(64, 1, 1)
                                                                    : pipeline.group;
                for (unsigned i = 0; i < batch.count; i++) {
                    if (i) {
                        computeBarrier(!computeImages && computePolicy().bufferBarriers);
                    }
                    [enc dispatchThreadgroupsWithIndirectBuffer:batch.args.buffer
                                           indirectBufferOffset:batch.args.offset +
                                                                size_t(i) * batch.stride
                                          threadsPerThreadgroup:t];
                }
            } else {
                launchGroups(enc, pipeline, work);
            }
        }
        static void launchGroups(id<MTLComputeCommandEncoder> enc, const ComputePipeline& pipeline,
                                 const ShaderWork& work) {
            auto grid = MTLSizeMake(work.args[0], work.args[1], work.args[2]);
            auto group = pipeline.group;
            if (work.args[3] & 0x20) {
                auto slot = dispatchCountSlot(*pipeline.translated);
                [enc setBytes:work.args.data() length:16 atIndex:slot];
                grid = MTLSizeMake((grid.width + group.width - 1) / group.width,
                                   (grid.height + group.height - 1) / group.height,
                                   (grid.depth + group.depth - 1) / group.depth);
            }
            auto waves = pipeline.translated->groupsPerDispatch;
            if (waves > 1) {
                grid.width *= waves;
                group = MTLSizeMake(64, 1, 1);
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
        }
        // A refused title pipeline drops its own work, not the command list.
        // Retry binding failures on later draws; only translation is immutable.
        size_t encodedPasses = 0, deferredPasses = 0, refusedPasses = 0;
        bool encode(const ShaderWork& work) {
            endBlit();
            twinWrites.clear();
            boundWrites.clear();
            byteTarget = nil;
            putOff = false;
            auto writers = argumentWriters.size();
            try {
                if (work.kind == ShaderWork::dispatch) {
                    dispatchWork(work);
                } else {
                    endCompute();
                    raster(work);
                }
                if (putOff) {
                    ++deferredPasses;
                    return true;
                }
                ++encodedPasses;
                if (device.inspectWork_) {
                    device.encoded_.add(work);
                }
                return true;
            } catch (const shader::Error& e) {
                argumentWriters.resize(writers);
                ++refusedPasses;
                if (graph) {
                    graph->refuse(e.what());
                }
                // Ordinary shader refusals are local. Failed memory admission
                // removes the device, so the rest of this list cannot run.
                if (device.removed_) {
                    throw;
                }
                refuse(work, e);
                return false;
            }
        }
        size_t passCount = 0, verifyEmpty = 0;
        SubmitFailure failure{};
        bool encodePass(const Operation& op) {
            if (meshes.pass) {
                auto* work = std::get_if<ShaderWork>(&op);
                if (!work || !batchCandidate(*work) ||
                    meshes.mesh() != (work->kind == ShaderWork::mesh) ||
                    !sameAttachments(meshes.draws.back().work->bindings, work->bindings)) {
                    finishMeshes();
                }
            }
            ++passCount;
            return std::visit([&](auto& item) { return encode(item); }, op);
        }
        // Compare registration lengths with the union of their address ranges.
        // Wraps use host addresses; spans and aliases use separate guest ranges.
        static void reportCoverage(std::string& line, const char* name, const auto& ranges) {
            uint64_t bytes = 0, covered = 0, end = 0;
            size_t runs = 0;
            for (const auto& [range, buffer] : ranges) {
                if (!buffer) {
                    continue;
                }
                auto [base, length] = range;
                bytes += length;
                runs += base > end;
                auto top = std::max(end, base + length);
                covered += top - std::max(end, base);
                end = top;
            }
            std::format_to(std::back_inserter(line), " {}={}/{}/{}/{}", name, ranges.size(), runs,
                           bytes, covered);
        }
        static bool traceCoverage() {
            static const bool trace = ProbeRound::enabled("MARTINI_TRACE_COVERAGE");
            return trace;
        }
        void reportCoverage() const {
            if (!traceCoverage() || (poolSpans.empty() && aliases.empty() && poolWraps.empty())) {
                return;
            }
            auto line = std::format("Metal coverage: {} draws={} ops={} globals={} heaps={}",
                                    command.label.UTF8String ?: "-", drawCount, passCount,
                                    globalTable.resources.size(), mirrors.size());
            reportCoverage(line, "spans", poolSpans);
            reportCoverage(line, "wraps", poolWraps);
            reportCoverage(line, "aliases", aliases);
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        void reportSubmission() {
            reportGrids();
            if (writerCandidates) {
                std::fprintf(stderr,
                             "Metal grid writer: candidates=%zu redirects=%zu gates=%zu %s\n",
                             writerCandidates, writerRedirects, gateDispatches,
                             command.label.UTF8String ?: "-");
            }
            if (!pipelineLabels.empty()) {
                std::fprintf(stderr, "Metal pipelines: %s %s\n", command.label.UTF8String ?: "-",
                             pipelineLabels.c_str());
            }
            reportCoverage();
            // Direct bindings retain MTLBuffer, but the per-device registration
            // also needs its wrapper until overlapping command buffers retire.
            if (!retainedWraps.empty()) {
                auto held = std::make_shared<decltype(retainedWraps)>(std::move(retainedWraps));
                [command addCompletedHandler:^(id<MTLCommandBuffer>) { (void)held; }];
            }
            if (!failure.refused.empty()) {
                failure.committed = true;
                failure.report();
            }
        }
        void refuse(const ShaderWork& work, const shader::Error& e) {
            if (device.host_.diagnostic() ||
                SubmissionTimes::stamp() != SubmissionTimes::Clock::time_point{}) {
                failure.refuse(passCount - 1, e.what());
            }
            auto& data = work.pipeline->data();
            end();
            device.refused_.add(work);
            if (device.host_.diagnostic() && !data.reportedRefusal.test_and_set()) {
                std::fprintf(stderr, "shader work kind=%u topology=%u error=%.230s\n",
                             unsigned(work.kind), work.bindings.raster->topology, e.what());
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
                for (auto& argument : work.bindings.stage->args) {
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
                auto bytes = part->forCapture();
                uint64_t size = part->size;
                if (!bytes || std::fwrite(&size, sizeof(size), 1, file) != 1 ||
                    std::fwrite(bytes->data(), 1, size, file) != size) {
                    return false;
                }
            }
            return true;
        }
        static bool saveList(std::FILE* file, const Recording& list,
                             std::set<const PipelineShader*>& saved) {
            for (const auto& op : list) {
                auto* work = std::get_if<ShaderWork>(&op);
                if (work && work->pipeline && work->pipeline->data().program &&
                    !savePrograms(file, *work->pipeline->data().program, saved)) {
                    return false;
                }
            }
            return true;
        }
        std::vector<std::shared_ptr<Object>> otherLists() {
            std::vector<std::shared_ptr<Object>> result;
            std::unique_lock lock(device.lock_, std::try_to_lock);
            if (lock) {
                for (auto& [obj, held] : device.objects_) {
                    if ((obj->methods == device.lists_.data() ||
                         obj->methods == device.newLists_.data())) {
                        result.push_back(held);
                    }
                }
            }
            return result;
        }
        void saveBatch(const Recording& list) {
            auto path = std::getenv("MARTINI_FAILED_BATCH");
            auto* file = path ? std::fopen(path, "wbx") : nullptr;
            if (!file) {
                return;
            }
            std::set<const PipelineShader*> saved;
            if (saveList(file, list, saved)) {
                std::fprintf(stderr, "shader batch: failed list=%zu\n", saved.size());
                for (const auto& obj : otherLists()) {
                    auto& other = recording(obj.get());
                    std::unique_lock guard(other.lock, std::try_to_lock);
                    if (guard && &other.commandsToSave() != &list &&
                        !saveList(file, other.commandsToSave(), saved)) {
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
            auto bytes = part.forCapture();
            if (!bytes) {
                return;
            }
            if (auto* file = std::fopen(filename.c_str(), "wbx")) {
                auto size = std::fwrite(bytes->data(), 1, bytes->size(), file);
                auto result = std::fclose(file);
                if (result || size != bytes->size()) {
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
            int x = std::clamp(rect.left, 0, int(dest.width)),
                y = std::clamp(rect.top, 0, int(dest.height));
            int w = std::clamp(rect.right, 0, int(dest.width)) - x,
                h = std::clamp(rect.bottom, 0, int(dest.height)) - y;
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
        static std::array<size_t, 2> clearExtent(std::span<const TargetRect> rects,
                                                 id<MTLTexture> dest) {
            if (rects.empty()) {
                return {dest.width, dest.height};
            }
            size_t w = 0, h = 0;
            for (const auto& rect : rects) {
                auto width = std::clamp(rect.right, 0, int(dest.width)) -
                             std::clamp(rect.left, 0, int(dest.width));
                auto height = std::clamp(rect.bottom, 0, int(dest.height)) -
                              std::clamp(rect.top, 0, int(dest.height));
                if (width > 0 && height > 0) {
                    w = std::max(w, size_t(width));
                    h = std::max(h, size_t(height));
                }
            }
            return {w, h};
        }
        bool stagedClear(const ClearTarget& action, id<MTLTexture> dest) {
            if ((!(dest.usage & MTLTextureUsageRenderTarget) && !scratchFormat(dest.pixelFormat)) ||
                action.flags || dest.sampleCount != 1 || dest.textureType == MTLTextureType3D) {
                return false;
            }
            auto [w, h] = clearExtent(action.rects, dest);
            if (!w || !h) {
                if (graph) {
                    graph->skip("empty clear region");
                }
                return true;
            }
            auto scratch = device.clearScratch(command, dest.pixelFormat, w, h);
            if (!scratch) {
                return false;
            }
            ClearTarget clear;
            clear.color = action.color;
            if (!clear.encode(command, scratch, order)) {
                return false;
            }
            beginBlit();
            if (!blit) {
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
            end();
            try {
                return clearTarget(action);
            } catch (const shader::Error& e) {
                end();
                if (graph) {
                    graph->refuse(e.what());
                }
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
            boundWrites.clear();
            twinWrites.clear();
            auto& data = action.view.resource->data();
            auto texture = clearTexture(data, action);
            end();
            bool direct = (texture.usage & MTLTextureUsageRenderTarget) &&
                          (action.flags || action.rects.empty());
            if (graph) {
                graph->clear(action, texture, direct);
            }
            if (!texture ||
                !(direct ? action.encode(command, texture, order) : stagedClear(action, texture))) {
                return false;
            }
            if (graph && direct) {
                graph->cleared(command, order, texture, action);
            }
            gpuWritten(data);
            publishTwins();
            return true;
        }
        bool encode(const Barrier& barrier) {
            end();
            order.barrier();
            if (barrier.discard && barrierOwnership()) {
                gpuWritten(barrier.discard->data(), true);
            }
            return true;
        }
        bool encode(const QueryWrite& action) {
            end();
            auto dest = resourceSlice(action.destination->data(), action.offset, action.length);
            if (!dest.buffer) {
                return false;
            }
            if (graph) {
                graph->buffer(0, dest, action.length);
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
    std::shared_ptr<Encoder::TableReplicas> replicas_;
    std::mutex layoutLock_;
    std::vector<std::unique_ptr<Encoder::ImageLayout[]>> imageLayouts_;
    Encoder::ImageLayout* imageLayout(uint32_t slot) {
        auto& page = imageLayouts_[slot / 1024];
        if (!page) {
            page = std::make_unique<Encoder::ImageLayout[]>(1024);
        }
        return &page[slot % 1024];
    }
    std::unique_ptr<Encoder::BindingDirectory> bindings_;
    uint64_t bindingSerial_ = 0;
    using Encoded = QueueDependencies::Encoded;
    using Segment = QueueDependencies::Segment;
    using WaitPoints = std::span<const MetalFence::Point>;
    struct ListSlice {
        ClosedList list;
        size_t first, end;
        std::span<const Operation> operations() const {
            return std::span(*list).subspan(first, end - first);
        }
    };
    static void waitBefore(id<MTLCommandBuffer> command, WaitPoints waits) {
        for (auto& point : waits) {
            if (!point.reached()) {
                [command encodeWaitForEvent:point.event value:point.raw];
            }
        }
    }
    Encoded submitSegment(Encoder& encoder, uint64_t frame) {
        auto command = encoder.command;
        Interval submit(events_.get(), Stage::submission, frame);
        if (encoder.drawCount) {
            draws_.fetch_add(encoder.drawCount, std::memory_order_relaxed);
        }
        auto sequence = track(command, frame, encoder.profile.sequence, encoder.samples);
        submit.link(sequence);
        if (encoder.graph) {
            graph_->submitted(std::move(encoder.graph), command, sequence);
        }
        auto group = callbacks_;
        dispatch_group_enter(group);
        auto resources = encoder.pendingResources();
        MTLCommandBufferHandler complete = ^(id<MTLCommandBuffer> work) {
            if (work && SubmissionTimes::stamp() != SubmissionTimes::Clock::time_point{}) {
                std::fprintf(stderr, "gpu timing: frame=%llu start=%.9f end=%.9f\n",
                             static_cast<unsigned long long>(frame), work.GPUStartTime,
                             work.GPUEndTime);
            }
            if (work && resources) {
                resources(work);
            }
            if (!work || work.status != MTLCommandBufferStatusCompleted || dependencies_.failed()) {
                commandFailed(work);
            }
            retireFlight();
            dispatch_group_leave(group);
        };
        ++flights_;
        MetalQueue::onRetire(command, complete);
        encoder.reportSubmission();
        keepToBudget(frame, encoder.serial);
        // QueueDependencies owns the FIFO head until it commits this command.
        return {.command = command};
    }
    void captureRefusal(Encoder& encoder, const Recording& list) {
        if (host_.diagnostic() && !capturedBatch_.test_and_set()) {
            encoder.saveBatch(list);
        }
    }
    static std::vector<MemoryPoint> waitGroup(const Recording& list, size_t& index) {
        std::vector<MemoryPoint> waits;
        // Adjacent predicates guard the same segment and must hold together.
        for (auto i = index; i < list.size(); ++i) {
            auto point = std::get_if<MemoryPoint>(&list[i]);
            if (!point || point->op != MemoryPoint::compare) {
                break;
            }
            waits.push_back(*point);
            index = i;
        }
        return waits;
    }
    // Named images are immediate table operands. Scanning a whole GPU-indexed heap here
    // would page in the world before the GPU had even picked a texture.
    // Pass windows count world presents, never loading-screen frames. The submitter
    // owns the window; only the key press crosses from the AppKit thread.
    struct PassWindow {
        std::string directory;
        uint64_t skip = 100, world = 0, seen = 0, num = 0;
        int64_t duration = 4, left = -1;
        std::optional<uint64_t> opened, every;
        const char* trigger = std::getenv("MARTINI_TRACE_PASSES_WHEN");
        bool key = ProbeRound::enabled("MARTINI_TRACE_PASSES_KEY");
        std::chrono::steady_clock::time_point start{};
        std::map<Object*, std::weak_ptr<Object>> targets;
        static std::optional<uint64_t> number(std::string_view text) {
            auto at = text.find_first_not_of(" \t\n");
            if (at == text.npos) {
                return {};
            }
            text = text.substr(at, text.find_last_not_of(" \t\n") - at + 1);
            uint64_t n = 0;
            auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
            if (error == std::errc{} && end == text.data() + text.size()) {
                return n;
            }
            return {};
        }
        explicit PassWindow(std::string_view text) {
            auto first = text.find(',');
            directory = text.substr(0, first);
            if (directory.empty()) {
                directory = ".";
            }
            if (auto value = std::getenv("MARTINI_TRACE_PASSES_EVERY")) {
                every = number(value);
            }
            if (first == text.npos) {
                return;
            }
            text.remove_prefix(first + 1);
            auto second = text.find(',');
            skip = number(text.substr(0, second)).value_or(skip);
            if (second != text.npos) {
                duration = std::min<uint64_t>(INT64_MAX,
                                              number(text.substr(second + 1)).value_or(duration));
            }
        }
        bool due(uint64_t elapsed, bool pressed) const {
            if (pressed && key) {
                return true;
            }
            if (world < skip) {
                return false;
            }
            if (!trigger && !every) {
                return !key && !opened;
            }
            return (trigger && access(trigger, F_OK) == 0) ||
                   (every && (!opened || elapsed - *opened >= *every));
        }
    };
    std::unique_ptr<PassWindow> tracePasses_ = []() -> std::unique_ptr<PassWindow> {
        auto text = std::getenv("MARTINI_TRACE_PASSES");
        return text ? std::make_unique<PassWindow>(text) : nullptr;
    }();
    static float unsignedFloat(uint32_t value, unsigned mantissa) {
        uint16_t half = uint16_t(value << (10 - mantissa));
        return float(std::bit_cast<_Float16>(half));
    }
    using PassRGB = std::array<float, 3>;
    static PassRGB packedRGB(uint32_t format, uint32_t v) {
        if (format == 26) {
            return {unsignedFloat(v & 2047, 6), unsignedFloat((v >> 11) & 2047, 6),
                    unsignedFloat(v >> 22, 5)};
        }
        if (format == 67) {
            auto scale = std::ldexp(1.f, int(v >> 27) - 24);
            return {float(v & 511) * scale, float(v >> 9 & 511) * scale,
                    float(v >> 18 & 511) * scale};
        }
        return {float(v & 1023) / 1023, float(v >> 10 & 1023) / 1023, float(v >> 20 & 1023) / 1023};
    }
    template <typename T> static T passValue(const uint8_t* p) {
        T v{};
        std::memcpy(&v, p, sizeof(T));
        return v;
    }
    static PassRGB passPixel(uint32_t format, const uint8_t* p) {
        switch (format) {
        case 2:
            return passValue<PassRGB>(p);
        case 10:
        case 34:
        case 54: {
            auto n = format == 10 ? 3u : (format == 34 ? 2u : 1u);
            PassRGB result{};
            for (unsigned i = 0; i < n; ++i) {
                result[i] = float(passValue<_Float16>(p + 2 * i));
            }
            return result;
        }
        case 11:
            return {float(passValue<uint16_t>(p)) / 65535,
                    float(passValue<uint16_t>(p + 2)) / 65535,
                    float(passValue<uint16_t>(p + 4)) / 65535};
        case 16:
            return {passValue<float>(p), passValue<float>(p + 4), 0};
        case 24:
        case 26:
        case 67:
            return packedRGB(format, passValue<uint32_t>(p));
        case 41:
            return {passValue<float>(p), 0, 0};
        case 42:
            return {float(passValue<uint32_t>(p)), 0, 0};
        case 49:
            return {p[0] / 255.f, p[1] / 255.f, 0};
        case 56:
        case 57:
            return {passValue<uint16_t>(p) / 65535.f, 0, 0};
        case 61:
        case 62:
        case 65:
            return {p[0] / 255.f, p[0] / 255.f, p[0] / 255.f};
        case 87:
        case 91:
            return {p[2] / 255.f, p[1] / 255.f, p[0] / 255.f};
        default:
            return {p[0] / 255.f, p[1] / 255.f, p[2] / 255.f};
        }
    }
    // Diagnostic copies can survive a GPU completion while their file is encoded.
    // Account for those copies until the final asynchronous owner lets go.
    struct ReadbackBudget {
        static inline std::atomic_size_t inUse = 0;
        size_t bytes = 0;
        explicit ReadbackBudget(size_t n) {
            constexpr size_t limit = 256ull << 20;
            if (n > limit) {
                return;
            }
            if (inUse.fetch_add(n) > limit - n) {
                inUse.fetch_sub(n);
                return;
            }
            bytes = n;
        }
        ~ReadbackBudget() {
            inUse.fetch_sub(bytes);
        }
    };
    struct PassDump {
        std::string file;
        size_t pitch, width, height, layers, bytes;
        uint32_t format;
        uint64_t key, frame;
        static uint8_t channel(float v) {
            return std::isfinite(v) ? uint8_t(std::clamp(v, 0.f, 1.f) * 255.f + 0.5f) : 0;
        }
        void floatSamples(const uint8_t* base) const {
            // Single-pixel exposure and other floating point controls lose both
            // their scale and alpha when converted to a displayable image.
            if (format != 2 || width * height * layers > 16 || bytes != 16) {
                return;
            }
            for (size_t y = 0; y < height * layers; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    auto p = base + y * pitch + x * bytes;
                    std::fprintf(
                        stderr, "PASSFLOAT present=%llu key=%#llx pixel=%zu,%zu rgba=%g,%g,%g,%g\n",
                        frame, key, x, y, passValue<float>(p), passValue<float>(p + 4),
                        passValue<float>(p + 8), passValue<float>(p + 12));
                }
            }
        }
        void write(id<MTLBuffer> data) const {
            auto stream = file.empty() ? nullptr : std::fopen(file.c_str(), "wb");
            if (stream) {
                std::fprintf(stream, "P6\n%zu %zu\n255\n", width, height * layers);
            }
            auto base = static_cast<const uint8_t*>(data.contents);
            floatSamples(base);
            std::vector<uint8_t> rgb(3 * width);
            size_t lit = 0, nonFinite = 0;
            for (size_t row = 0; row < height * layers; ++row) {
                for (size_t x = 0; x < width; ++x) {
                    auto pixel = passPixel(format, base + row * pitch + x * bytes);
                    lit += pixel != PassRGB{};
                    for (size_t c = 0; c < 3; ++c) {
                        float v = pixel[c];
                        nonFinite += !std::isfinite(v);
                        rgb[3 * x + c] = channel(v);
                    }
                }
                if (stream && std::fwrite(rgb.data(), 1, rgb.size(), stream) != rgb.size()) {
                    break;
                }
            }
            if (stream) {
                std::fclose(stream);
            }
            std::fprintf(
                stderr,
                "PASSTEX present=%llu key=%#llx fmt=%u %zux%zu layers=%zu lit=%zu nonFinite=%zu\n",
                frame, key, format, width, height, layers, lit, nonFinite);
        }
        void capture(id<MTLTexture> tex, id<MTLCommandBuffer> command) const {
            auto volume = tex.textureType == MTLTextureType3D;
            auto count = volume ? 1 : layers;
            auto size = MTLSizeMake(width, height, volume ? layers : 1);
            auto total = pitch * height * layers;
            if (total > command.device.maxBufferLength) {
                return;
            }
            auto budget = std::make_shared<ReadbackBudget>(total);
            if (!budget->bytes) {
                return;
            }
            auto dst = [command.device newBufferWithLength:total
                                                   options:MTLResourceStorageModeShared];
            if (!dst) {
                return;
            }
            auto blit = [command blitCommandEncoder];
            if (!blit) {
                return;
            }
            for (size_t i = 0; i < count; ++i) {
                [blit copyFromTexture:tex
                                 sourceSlice:i
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:size
                                    toBuffer:dst
                           destinationOffset:i * pitch * height
                      destinationBytesPerRow:pitch
                    destinationBytesPerImage:pitch * height];
            }
            [blit endEncoding];
            auto dump = *this;
            [command addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                if (completed.status == MTLCommandBufferStatusCompleted) {
                    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                        (void)budget;
                        dump.write(dst);
                    });
                }
            }];
        }
    };
    void captureTarget(Object& object, id<MTLCommandBuffer> command, uint64_t number,
                       const std::string& directory) {
        auto& payload = object.data();
        std::scoped_lock lock(payload.lock);
        auto tex = payload.texture;
        if (!tex || tex.framebufferOnly || tex.sampleCount != 1 ||
            tex.storageMode == MTLStorageModeMemoryless) {
            return;
        }
        auto fmt = payload.resource.format;
        static constexpr unsigned accepted[] = {2,  10, 11, 16, 24, 26, 28, 29, 34, 41, 42,
                                                49, 54, 56, 57, 61, 62, 65, 67, 87, 91};
        if (!std::ranges::contains(accepted, fmt) || pixelFormat(fmt) != tex.pixelFormat) {
            return;
        }
        auto element = textureBlock(tex.pixelFormat);
        if (element.block != 1 || !element.bytes) {
            return;
        }
        auto key = reinterpret_cast<uint64_t>(&object);
        auto file = std::format("{}/p{}_{:x}_f{}_{}x{}.ppm", directory, number, key, fmt, tex.width,
                                tex.height);
        if (directory.empty()) {
            file.clear();
        }
        auto pitch = (tex.width * element.bytes + 255) & ~size_t(255);
        auto slices = tex.depth * tex.arrayLength;
        if (tex.textureType == MTLTextureTypeCube || tex.textureType == MTLTextureTypeCubeArray) {
            slices *= 6;
        }
        PassDump{file, pitch, tex.width, tex.height, slices, element.bytes, fmt, key, number}
            .capture(tex, command);
    }
    static void consumePassTrigger(const char* trigger) {
        struct stat marker{};
        if (trigger && !lstat(trigger, &marker) && S_ISREG(marker.st_mode) && !marker.st_size) {
            unlink(trigger);
        }
    }
    void presentPasses(id<MTLCommandBuffer> command, const std::shared_ptr<Object>& first) {
        if (!tracePasses_) {
            return;
        }
        auto& window = *tracePasses_;
        auto n = window.num++;
        auto clock = std::chrono::steady_clock::now();
        if (!n) {
            window.start = clock;
        }
        auto seconds =
            std::chrono::duration_cast<std::chrono::seconds>(clock - window.start).count();
        auto recorded = recorded_.draws.load(std::memory_order_relaxed);
        window.world += recorded - std::exchange(window.seen, recorded) >= 500;
        bool pressed = presenter_->passKey.exchange(false);
        if (window.left < 0) {
            if (!window.due(seconds, pressed)) {
                return;
            }
            window.opened = seconds;
            consumePassTrigger(window.trigger);
            window.targets.clear();
            window.left = window.duration;
            capturingPasses_ = true;
            std::fprintf(stderr, "PASSWINDOW start present=%llu t=%lld\n", n,
                         static_cast<long long>(seconds));
            return;
        }
        std::fprintf(stderr, "PASSPRESENT present=%llu left=%lld resource=%p\n", n, window.left,
                     static_cast<void*>(first.get()));
        window.targets[first.get()] = first;
        bool more = window.left-- > 0;
        capturingPasses_ = more;
        if (more && !std::getenv("MARTINI_TRACE_PASSES_DUMP_EACH")) {
            return;
        }
        for (const auto& [_, weak] : window.targets) {
            if (auto obj = weak.lock()) {
                captureTarget(*obj, command, n, window.directory);
            }
        }
    }
    struct TargetTrace {
        struct Stats {
            std::weak_ptr<Object> target;
            uint64_t draws = 0, clears = 0, drops = 0;
        };
        std::map<Object*, Stats> entries;
        uint64_t refused = 0, dispatches = 0;
        void record(const std::shared_ptr<Object>& obj, bool clear, bool ok) {
            if (!obj) {
                return;
            }
            auto& current = entries[obj.get()];
            current.target = obj;
            current.draws += !clear && ok;
            current.clears += clear && ok;
            current.drops += !ok;
        }
        void note(const Operation& op, bool ok) {
            refused += !ok;
            if (auto work = std::get_if<ShaderWork>(&op)) {
                dispatches += work->kind == ShaderWork::dispatch;
                for (const auto& item : work->bindings.raster->colors) {
                    record(item.resource, false, ok);
                }
                record(work->bindings.raster->depth.resource, false, ok);
            }
            if (auto clear = std::get_if<ClearTarget>(&op)) {
                record(clear->view.resource, true, ok);
            }
        }
        void show(uint64_t frame, Object* first) const {
            std::fprintf(stderr, "TARGETS frame=%llu refused=%llu dispatches=%llu\n", frame,
                         refused, dispatches);
            for (const auto& [key, entry] : entries) {
                auto obj = entry.target.lock();
                if (!obj) {
                    continue;
                }
                auto& d = obj->data();
                auto msg = std::format("{} fmt {} {}x{} at {:#x} draws {} clears {} dropped {}{}",
                                       static_cast<void*>(key), d.resource.format, d.resource.width,
                                       d.resource.height, d.address, entry.draws, entry.clears,
                                       entry.drops, key == first ? " PRESENTED" : "");
                std::fprintf(stderr, "%s\n", msg.c_str());
            }
        }
    };
    struct DumpSchedule {
        std::string dir;
        std::vector<uint64_t> times;
        std::optional<uint64_t> repeat;
        explicit DumpSchedule(const char* key, bool periodic) {
            auto input = std::getenv(key);
            if (!input) {
                return;
            }
            auto text = std::string_view(input);
            auto comma = text.find(',');
            dir = text.substr(0, comma);
            if (dir.empty()) {
                dir = ".";
            }
            if (comma != text.npos) {
                for (auto field : text.substr(comma + 1) | std::views::split(',')) {
                    if (auto t = PassWindow::number({field.begin(), field.end()})) {
                        times.push_back(*t);
                    }
                }
            }
            if (!periodic) {
                return;
            }
            if (times.empty()) {
                times.push_back(25);
            }
            if (times.size() > 1) {
                repeat = times[1];
                times.resize(1);
            }
        }
        std::optional<uint64_t> tick(uint64_t t) {
            auto at = std::ranges::find_if(times, [&](auto v) { return t >= v; });
            if (at == times.end()) {
                return {};
            }
            auto fire = *at;
            if (repeat) {
                *at = t + *repeat;
            } else {
                std::erase(times, fire);
            }
            return fire;
        }
    };
    struct TargetCapture {
        TargetTrace trace;
        DumpSchedule title{"MARTINI_DUMP_TITLE", false}, gpu{"MARTINI_DUMP_TARGETS", true};
        std::optional<std::chrono::steady_clock::time_point> start;
        bool verbose = std::getenv("MARTINI_TRACE_TARGETS") || std::getenv("MARTINI_TRACE_PRESENT");
    };
    std::unique_ptr<TargetCapture> targets_ = []() -> std::unique_ptr<TargetCapture> {
        if (std::getenv("MARTINI_TRACE_TARGETS") || std::getenv("MARTINI_TRACE_PRESENT") ||
            std::getenv("MARTINI_DUMP_TARGETS") || std::getenv("MARTINI_DUMP_TITLE")) {
            return std::make_unique<TargetCapture>();
        }
        return {};
    }();
    void captureTitle(Object& object, const std::string& path) {
        auto& payload = object.data();
        const auto& d = payload.resource;
        if (d.format != 28 && d.format != 29 && d.format != 87 && d.format != 91) {
            return;
        }
        TextureLayout layout{};
        if (!payload.address || !textureLayout(d, layout) || !layout.size) {
            return;
        }
        auto seriesX = host_.runtime().console() == GameRuntime::Console::seriesX;
        auto mip = textureAddressForConsole(d, layout, 0, 0, seriesX);
        if (!mip.width || !mip.height || !mip.depth || mip.bytes != 4) {
            return;
        }
        auto row = size_t(mip.width) * 4;
        auto size = row * mip.height * mip.depth;
        if (size > layout.size || layout.size > metal_.maxBufferLength) {
            return;
        }
        auto data = [metal_ newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!data) {
            return;
        }
        std::vector<uint8_t> source(layout.size);
        TextureProbe::read(payload.address, source);
        if (!detileTexture(mip, source.data(), source.size(), static_cast<uint8_t*>(data.contents),
                           row)) {
            return;
        }
        PassDump{path,
                 row,
                 mip.width,
                 mip.height,
                 mip.depth,
                 4,
                 d.format,
                 reinterpret_cast<uint64_t>(&object),
                 presents_.load()}
            .write(data);
    }
    void dumpTargets(id<MTLCommandBuffer> command, const std::shared_ptr<Object>& first,
                     uint64_t frame) {
        if (!targets_) {
            return;
        }
        auto& state = *targets_;
        if (state.verbose) {
            state.trace.show(frame, first.get());
        }
        auto clock = std::chrono::steady_clock::now();
        if (!state.start) {
            state.start = clock;
        }
        auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(clock - *state.start).count();
        auto host = state.title.tick(elapsed), gpu = state.gpu.tick(elapsed);
        unsigned n = 0;
        for (const auto& [_, stats] : state.trace.entries) {
            auto obj = stats.target.lock();
            if (!obj) {
                continue;
            }
            if (host) {
                captureTitle(*obj, std::format("{}/m{}_{}.ppm", state.title.dir, *host, n));
            }
            if (gpu) {
                captureTarget(*obj, command, frame, state.gpu.dir);
            }
            ++n;
        }
        state.trace = {};
    }
    // MARTINI_VALUE_EVENTS=verify. Keep the table ranges actually declared by
    // a program separate from the wider constant-buffer scan. A word that looks
    // like a slot number need not be an index the program reads.
    struct LateSlots {
        using RecordBytes = std::array<uint8_t, 32>;
        std::map<uint64_t, RecordBytes> slots;
        std::set<uint64_t> names, images;
        void remember(uint64_t at) {
            auto [entry, first] = slots.try_emplace(at);
            if (first) {
                TextureProbe::read(at, entry->second);
            }
        }
        void constants(Encoder::TextureSlots& found, Encoder& encoder, const Payload& heap,
                       const Argument& arg, unsigned declared) {
            for (auto word : arg.values) {
                found.add(word);
            }
            if (!arg.table) {
                if (arg.constantBuffer) {
                    found.scan(encoder.device, {arg.address, 4096, 0});
                }
                return;
            }
            auto delta = arg.address - heap.address;
            if (delta % 32 || delta / 32 >= heap.descriptors.count) {
                return;
            }
            auto first = uint32_t(delta / 32);
            auto length = std::min(heap.descriptors.count - first, declared);
            for (uint32_t slot = 0; slot < length; ++slot) {
                remember(arg.address + 32ull * slot);
            }
            auto scan = encoder.device.snapshotHeap(heap, first, std::max(declared, 16u));
            for (auto& [slot, view] : scan) {
                if (view.kind == DescriptorViews::constant) {
                    found.scan(encoder.device, encoder.heapBuffer(view));
                }
            }
        }
        void collect(Encoder& encoder, const ShaderWork& work, const ImageOperands& plan) {
            auto& bindings = work.bindings;
            if (!bindings.heaps[0]) {
                return;
            }
            auto& heap = bindings.heaps[0]->data();
            auto& args = bindings.stage->args;
            Encoder::TextureSlots found{heap.descriptors.count};
            for (unsigned i = 0; i < args.size(); ++i) {
                constants(found, encoder, heap, args[i], Encoder::tableDeclared(*plan.stage, i));
            }
            for (auto slot : found.indices) {
                auto at = heap.address + uint64_t(slot) * 32;
                names.insert(at);
                remember(at);
            }
            Encoder::TextureSlots used{heap.descriptors.count, work.args[0]};
            encoder.indexedSlots(used, work, plan);
            for (auto slot : used.indices) {
                images.insert(heap.address + 32ull * slot);
            }
        }
        bool namedImage(GraphicsDevice& device, uint64_t address) const {
            if (!images.contains(address)) {
                return false;
            }
            auto it = slots.find(address);
            if (it == slots.end()) {
                return false;
            }
            auto view = device.views_.lookup(reinterpret_cast<uint64_t>(it->second.data()));
            return view && Encoder::namedView(*view);
        }
        QueueDependencies::LateCounts compare(GraphicsDevice& device, const LateSlots& after,
                                              bool complete) const {
            QueueDependencies::LateCounts counts{1, slots.size()};
            for (auto& [at, before] : slots) {
                RecordBytes current{};
                TextureProbe::read(at, current);
                counts[2] += current != before;
            }
            for (auto at : after.names) {
                if (!names.contains(at)) {
                    ++counts[3];
                    counts[4] += after.namedImage(device, at);
                }
            }
            if (complete) {
                counts[5] = counts[2] || counts[4];
                counts[2] = counts[3] = counts[4] = 0;
            }
            return counts;
        }
    };
    struct NamedImages {
        LateSlots* verify = nullptr;
        // Sources live until the end of preflight. Native heaps are held by
        // the list; guest runs are held by the encoder's mapping snapshot.
        // For everything else retain only a private copy of the live header.
        std::vector<uint64_t> sources;
        std::deque<ViewRecord> copies;
        std::unordered_set<uint64_t> seen;
        std::vector<size_t> indexed;
        void add(Encoder& encoder, const Payload* heap, uint64_t at, bool indirect) {
            uint64_t source = 0;
            if (heap && heap->buffer && (at - heap->address) % 32 == 0 &&
                (at - heap->address) / 32 < heap->descriptors.count) {
                source = at;
            } else if (auto* run = encoder.descriptorMapping(at, sizeof(ViewRecord))) {
                source = reinterpret_cast<uint64_t>(run->backing.get() + (at - run->address));
            }
            if (!source) {
                auto& slot = copies.emplace_back();
                if (!encoder.device.readDescriptor(at, slot)) {
                    if (indirect) {
                        return;
                    }
                    TextureProbe::read(at, {reinterpret_cast<uint8_t*>(slot.data()), sizeof(slot)});
                }
                source = reinterpret_cast<uint64_t>(slot.data());
            }
            if (indirect) {
                indexed.push_back(sources.size());
            }
            sources.push_back(source);
        }
        DescriptorViews::Selection resolve(GraphicsDevice& device, bool unique) const {
            auto selected = device.views_.select(sources, unique);
            // Preflight filters all non-images during owner resolution. Traces
            // also show direct buffer references, but never speculative indices.
            if (!unique) {
                for (auto i : indexed) {
                    auto& view = selected.views[i];
                    if (view && !Encoder::namedView(*view)) {
                        view = nullptr;
                    }
                }
            }
            std::erase(selected.views, nullptr);
            return selected;
        }
        void direct(Encoder& encoder, const Bindings& bindings, const Payload* heap,
                    const ImageOperands& plan) {
            const auto& args = bindings.stage->args;
            for (auto b : plan.direct) {
                if (b.slot >= args.size()) {
                    continue;
                }
                const auto& arg = args[b.slot];
                if (!arg.table || !arg.address || arg.address > UINT64_MAX - b.offset) {
                    continue;
                }
                auto at = arg.address + b.offset;
                if (seen.emplace(at).second) {
                    add(encoder, heap, at, false);
                }
            }
        }
        void collect(Encoder& encoder, const ShaderWork& work, const ImageOperands& plan) {
            if (verify) {
                verify->collect(encoder, work, plan);
                return;
            }
            const auto& bindings = work.bindings;
            auto* heap = bindings.heaps[0] ? &bindings.heaps[0]->data() : nullptr;
            // Mixed commands need a single snapshot from their first bind.
            // A shader can become resident after this pass, so currentMirror
            // also checks the actual program before each bind.
            if (heap && !encoder.needsHeapSnapshot && !Encoder::samplesOnly(*plan.stage)) {
                encoder.needsHeapSnapshot = true;
            }
            if (heap && plan.usesHeap) {
                Encoder::TextureSlots slots{heap->descriptors.count, work.args[0]};
                encoder.indexedSlots(slots, work, plan);
                for (auto slot : slots.indices) {
                    auto offset = uint64_t(slot) * 32;
                    if (offset > UINT64_MAX - heap->address) {
                        break;
                    }
                    add(encoder, heap, heap->address + offset, true);
                }
            }
            if (!plan.direct.empty()) {
                direct(encoder, bindings, heap, plan);
            }
        }
        // A missing form can become resident between draws. Cache successful
        // translations only and preserve stage order even on partial failures.
        void resident(Encoder& encoder, const ShaderWork& work, ImageWiring::Part& part) {
            auto visit = [&](auto& plan, auto ready, auto load) {
                if (!plan && (part.shader.*ready)()) {
                    plan = std::make_unique<ImageOperands>((part.shader.*load)());
                }
                if (plan) {
                    collect(encoder, work, *plan);
                }
            };
            visit(part.native, &PipelineShader::nativeInMemory, &PipelineShader::native);
            visit(part.rect, &PipelineShader::rectReady, &PipelineShader::nativeRect);
            visit(part.threads, &PipelineShader::threadsReady, &PipelineShader::nativeThreads);
        }
        void scan(Encoder& encoder, const ShaderWork& work) {
            if (!work.pipeline || !work.pipeline->data().program) {
                return;
            }
            auto& data = work.pipeline->data();
            // Held-list inspection can run on a different thread from submission.
            std::unique_ptr<ImageWiring> audit;
            auto& wiring = verify ? audit : data.imageWiring;
            if (!wiring) {
                wiring = std::make_unique<ImageWiring>(*data.program);
            }
            for (auto& part : wiring->parts) {
                resident(encoder, work, part);
            }
            if (!wiring->raster) {
                return;
            }
            if (!wiring->linked) {
                if (!wiring->raster->linkedReady(wiring->pixel, true)) {
                    return;
                }
                auto linked = wiring->raster->nativeLinked(wiring->pixel);
                std::vector<ImageOperands> stages;
                stages.reserve(linked.passes.size() + bool(linked.pixel));
                for (const auto& pass : linked.passes) {
                    stages.emplace_back(pass);
                }
                if (linked.pixel) {
                    stages.emplace_back(linked.pixel);
                }
                wiring->linked.emplace(std::move(stages));
            }
            for (const auto& plan : *wiring->linked) {
                collect(encoder, work, plan);
            }
        }
        void prepare(Encoder& encoder, std::span<const ListSlice> lists) {
            for (auto& list : lists) {
                for (auto& op : list.operations()) {
                    auto work = std::get_if<ShaderWork>(&op);
                    if (!work) {
                        continue;
                    }
                    try {
                        scan(encoder, *work);
                    } catch (const shader::Error&) {
                        encoder.needsHeapSnapshot = true; // Retry during the final bind.
                    }
                }
            }
            if (!verify) {
                try {
                    auto selected = resolve(encoder.device, true);
                    encoder.takeDispatchWrites();
                    encoder.prepareNamedTextures(selected);
                } catch (const shader::Error&) { /* a transient mapping is resolved again on bind */
                }
            }
        }
    };
    static bool namedStage(const ShaderWork& work, std::string_view names) {
        if (names.empty() || !work.pipeline || !work.pipeline->data().program) {
            return false;
        }
        for (auto& stage : work.pipeline->data().program->shaders) {
            for (auto name : names | std::views::split(',')) {
                auto hash = std::string_view(name.begin(), name.end());
                if (!hash.empty() && stage->hash.ends_with(hash)) {
                    return true;
                }
            }
        }
        return false;
    }
    using TraceMappings = std::span<const Host::GpuMapping>;
    static uint64_t traceLength(TraceMappings mappings, uint64_t address) {
        for (auto& item : mappings) {
            if (address - item.address < item.size) {
                return item.size - (address - item.address);
            }
        }
        return 0;
    }
    static std::string traceSpan(TraceMappings mappings, uint64_t at) {
        uint64_t mapped = std::min<uint64_t>(16 << 20, traceLength(mappings, at));
        auto base = at & ~65535ull;
        unsigned missing = 0;
        std::string first;
        for (unsigned offset = 0; offset < (16 << 20); offset += 65536) {
            if (!traceLength(mappings, base + offset) && ++missing <= 8) {
                std::format_to(std::back_inserter(first), " +{:#x}", offset);
            }
        }
        return std::format("mapped={} unmapped={} first={}", mapped, missing, first);
    }
    static std::string traceWords(uint64_t at, unsigned maxBytes) {
        std::array<uint32_t, 96> words{};
        auto bytes = std::span(reinterpret_cast<uint8_t*>(words.data()), sizeof(words));
        for (auto n = std::min<size_t>(maxBytes, bytes.size()); n >= 32; n /= 2) {
            if (!TextureProbe::tryRead(at, bytes.first(n))) {
                continue;
            }
            std::string text;
            for (auto v : std::span(words).first(n / 4)) {
                std::format_to(std::back_inserter(text), " {:08x}", v);
            }
            return text;
        }
        return "unreadable";
    }
    static std::string describeArgument(const Argument& arg, TraceMappings mappings, bool compute,
                                        unsigned bytes) {
        std::string out;
        if (!arg.values.empty()) {
            for (auto w : arg.values) {
                std::format_to(std::back_inserter(out), " {:08x}", w);
            }
            return out;
        }
        if (arg.table) {
            return std::format("table={:#x}", arg.address);
        }
        if (!arg.address) {
            return {};
        }
        if (!compute) {
            return traceSpan(mappings, arg.address);
        }
        return std::format("mapped={} head={}", traceLength(mappings, arg.address),
                           traceWords(arg.address, bytes));
    }
    void traceRootMemory(const ShaderWork& work) {
        static const auto names = [] {
            auto value = std::getenv("MARTINI_TRACE_ROOT_MEMORY");
            return std::string(value ? value : "");
        }();
        if (!namedStage(work, names)) {
            return;
        }
        bool compute = work.kind == ShaderWork::dispatch;
        static std::atomic_uint seen[2]{};
        auto n = seen[compute].fetch_add(1, std::memory_order_relaxed);
        if (n >= 400) {
            return;
        }
        auto maps = host_.gpuMappings();
        auto& root = *work.bindings.stage;
        std::string log = std::format("ROOT present={} kind={} index={}", presents_.load(),
                                      unsigned(work.kind), n);
        for (auto arg : work.args) {
            std::format_to(std::back_inserter(log), " {}", arg);
        }
        for (size_t i = 0; i < root.args.size(); ++i) {
            const auto& arg = root.args[i];
            auto word = describeArgument(arg, maps, compute, 256);
            if (!word.empty()) {
                std::format_to(std::back_inserter(log), "\n slot={} address={:#x} {}", i,
                               arg.address, word);
            }
        }
        std::fprintf(stderr, "%s\n", log.c_str());
    }
    void passResource(std::string& note, const char* label, const std::shared_ptr<Object>& obj) {
        if (!obj) {
            return;
        }
        auto& payload = obj->data();
        auto& r = payload.resource;
        if (tracePasses_ && tracePasses_->left >= 0) {
            tracePasses_->targets[obj.get()] = obj;
        }
        if (flow_ && flow_->remaining && (flow_->collect || r.format == 41)) {
            flow_->textures[obj.get()] = obj;
        }
        std::format_to(std::back_inserter(note), " {}={}:f{}:{}x{}@{:#x}", label,
                       static_cast<void*>(obj.get()), r.format, r.width, r.height, payload.address);
    }
    void passShader(std::string& note, Encoder& encoder, const ShaderWork& work) {
        static constexpr std::array names = {"draw", "indexed", "dispatch", "mesh"};
        std::format_to(std::back_inserter(note), " kind={} n={} topo={}", names[work.kind],
                       work.args[0], work.bindings.raster->topology);
        if (work.pipeline && work.pipeline->data().program) {
            for (const auto& part : work.pipeline->data().program->shaders) {
                std::format_to(std::back_inserter(note), " sh={}", part->hash);
            }
        }
        for (const auto& color : work.bindings.raster->colors) {
            passResource(note, "tg", color.resource);
        }
        passResource(note, "depth", work.bindings.raster->depth.resource);
        passViews(note, encoder, work);
    }
    struct PassTables {
        std::map<unsigned, unsigned> entries;
        static constexpr unsigned passTableCap = 4096, passReadsListed = 24;
        void declare(const shader::BufferBinding& binding) {
            if (binding.heap || binding.direct || binding.vertex || binding.attribute) {
                return;
            }
            auto& count = entries[binding.slot];
            count = std::max(count, std::min(passTableCap, binding.offset / 32 + 1));
        }
        void collect(const shader::MetalProgram& program) {
            for (const auto& b : program.buffers) {
                declare(b);
            }
            for (const auto& b : program.querySources) {
                declare(b);
            }
            for (const auto& image : program.images) {
                declare(image.origin);
            }
        }
        unsigned listed(unsigned slot) const {
            auto it = entries.find(slot);
            if (it != entries.end()) {
                return it->second;
            }
            return entries.empty() ? passReadsListed : 0;
        }
        static bool listedRead(unsigned entry, bool compute) {
            return !compute || entry < passReadsListed;
        }
        bool mirrorNoted(unsigned slot, unsigned entry) const {
            auto it = entries.find(slot);
            return entry < std::max(16u, it == entries.end() ? 0u : it->second);
        }
    };
    static std::string untexturedSrv(uint64_t resource, bool buffer, const uint32_t* desc) {
        if (resource) {
            return std::format("{:#x}:{}", resource, buffer ? "buf" : "untracked");
        }
        return desc ? std::format("null:f{}:dim{}", desc[0], desc[1]) : "null";
    }
    static std::string_view mirrorNote(const ViewRecord* mirrored, const ViewRecord* current) {
        if (!current) {
            return {};
        }
        if (!mirrored) {
            return ":mir=none";
        }
        return *mirrored != *current ? ":mir=stale" : "";
    }
    std::string passEntry(const DescriptorViews::View& view) {
        if (view.kind == DescriptorViews::constant) {
            auto cb = view.bufferView(0, 0, 0);
            return std::format("cbv:{:#x}+{}", cb.address, cb.size);
        }
        if (view.placed()) {
            auto r = std::bit_cast<ResourceDesc>(placementKey(view).desc);
            return std::format("placed:{:#x}:f{}:{}x{}", view.placementAddress(), r.format, r.width,
                               r.height);
        }
        auto obj = keep(reinterpret_cast<Object*>(view.resource));
        if (!obj || obj->data().resource.dimension <= 1) {
            return untexturedSrv(view.resource, bool(obj),
                                 view.described ? view.descriptor() : nullptr);
        }
        auto& payload = obj->data();
        auto& r = payload.resource;
        return std::format("{:#x}:f{}:{}x{}@{:#x}", view.resource, r.format, r.width, r.height,
                           payload.address);
    }
    struct PassRange {
        unsigned slot, first, count;
        bool compute;
    };
    static std::string_view entryMirrorNote(const Encoder& encoder, uint64_t address) {
        ViewRecord current{};
        auto it = encoder.mirroredRecords.find(address);
        return mirrorNote(it == encoder.mirroredRecords.end() ? nullptr : &it->second,
                          readGuest(address, current) ? &current : nullptr);
    }
    void listEntries(std::string& note, Encoder& encoder, const Payload& heap,
                     const PassTables& limits, PassRange range) {
        auto [slot, first, count, compute] = range;
        if (count > heap.descriptors.count - first) {
            auto past = count - (heap.descriptors.count - first);
            std::format_to(std::back_inserter(note), " {}.past-heap={}@{}/{}", slot, past, first,
                           heap.descriptors.count);
        }
        for (auto& [entry, v] : snapshotHeap(heap, first, count)) {
            if (!v.isUav() && !PassTables::listedRead(entry, compute)) {
                continue;
            }
            auto text = passEntry(v);
            if (limits.mirrorNoted(slot, entry) && !text.starts_with("null")) {
                auto at = heap.address + uint64_t(first + entry) * 32;
                text += entryMirrorNote(encoder, at);
            }
            std::format_to(std::back_inserter(note), " {}=\"{}.{}={}\"", v.isUav() ? "wr" : "rd",
                           slot, entry, text);
        }
    }
    void listPassTables(std::string& note, Encoder& encoder, const ShaderWork& work) {
        auto& b = work.bindings;
        if (!b.heaps[0]) {
            return;
        }
        PassTables limits;
        if (work.pipeline && work.pipeline->data().program) {
            for (const auto& part : work.pipeline->data().program->shaders) {
                if (part->nativeInMemory()) {
                    limits.collect(*part->native());
                }
            }
        }
        auto& heap = b.heaps[0]->data();
        bool compute = work.kind == ShaderWork::dispatch;
        auto& args = b.stage->args;
        for (unsigned slot = 0; slot < args.size(); ++slot) {
            auto delta = args[slot].address - heap.address;
            if (!args[slot].table || delta % 32 || delta / 32 >= heap.descriptors.count) {
                continue;
            }
            listEntries(note, encoder, heap, limits,
                        {slot, uint32_t(delta / 32), limits.listed(slot), compute});
        }
    }
    void passViews(std::string& note, Encoder& encoder, const ShaderWork& work) {
        NamedImages named;
        try {
            listPassTables(note, encoder, work);
            named.scan(encoder, work);
        } catch (const shader::Error&) {
            note += " unresolved";
        }
        auto selected = named.resolve(*this, false);
        for (auto* value : selected.views) {
            const auto& view = *value;
            if (view.placed()) {
                std::format_to(std::back_inserter(note), " {}={:#x}", view.isUav() ? "wr" : "rd",
                               view.placementAddress());
            } else {
                passResource(note, view.isUav() ? "wr" : "rd",
                             keep(reinterpret_cast<Object*>(view.resource)));
            }
        }
    }
    struct RecordWriters {
        struct Counts {
            uint64_t all = 0, zero = 0;
            void add(Counts other) {
                all += other.all;
                zero += other.zero;
            }
        };
        struct Dispatch {
            std::set<std::pair<uint64_t, uint64_t>> buffers;
            std::set<uint64_t> reads, writes;
            bool covers(uint64_t at) const {
                return std::ranges::any_of(buffers, [at](auto range) {
                    return at >= range.first && at - range.first < range.second;
                });
            }
        };
        std::map<std::string, Dispatch> dispatches;
        std::map<uint64_t, Counts> executions;
        std::string hashes;
        explicit RecordWriters(std::string_view selected) {
            if (selected.size() >= 16) {
                hashes = selected;
            }
        }
        void records(const ShaderWork& work) {
            auto& r = work.records;
            bool mesh = work.kind == ShaderWork::mesh;
            if (!r.args || mesh != hashes.empty() || (!mesh && !namedStage(work, hashes))) {
                return;
            }
            auto base = r.args->data().address + r.offset;
            auto at = base;
            for (unsigned i = 0; i < r.limit; ++i, at += r.stride) {
                uint32_t first = 0;
                auto& n = executions[mesh ? base : at];
                ++n.all;
                n.zero += !readGuest(at, first) || first == 0;
            }
        }
        Counts held(const Dispatch* holder) const {
            Counts count;
            for (auto [base, n] : executions) {
                if (!holder || holder->covers(base)) {
                    count.add(n);
                }
            }
            return count;
        }
        static void noteView(Dispatch& out, Encoder& encoder, const DescriptorViews::View& view) {
            if (view.isUav() && view.isBuffer()) {
                auto buf = encoder.heapBuffer(view);
                if (buf.address && buf.size) {
                    out.buffers.emplace(buf.address, buf.size);
                    return;
                }
            }
            auto key = view.placed() ? view.placementAddress() : view.resource;
            if (key && view.kind != DescriptorViews::constant) {
                (view.isUav() ? out.writes : out.reads).insert(key);
            }
        }
        void dispatch(Encoder& encoder, const ShaderWork& work, bool ran) {
            const auto& b = work.bindings;
            auto part = work.pipeline->data().program->computeShader();
            if (!b.heaps[0] || !part) {
                return;
            }
            auto& out = dispatches[part->hash + (ran ? " ran" : " refused")];
            auto& heap = b.heaps[0]->data();
            auto& args = b.stage->args;
            PassTables limits;
            if (part->nativeInMemory()) {
                limits.collect(*part->native());
            }
            for (unsigned slot = 0; slot < args.size(); ++slot) {
                auto offset = args[slot].address - heap.address;
                if (!args[slot].table || offset % 32 || offset / 32 >= heap.descriptors.count) {
                    continue;
                }
                auto views =
                    encoder.device.snapshotHeap(heap, uint32_t(offset / 32), limits.listed(slot));
                for (auto& [entry, v] : views) {
                    noteView(out, encoder, v);
                }
            }
        }
        void report() const {
            auto total = held(nullptr);
            if (!total.all) {
                return;
            }
            std::fprintf(stderr, "mesh records=%llu zero=%llu\n", total.all, total.zero);
            std::set<uint64_t> inputs;
            for (auto& [name, holder] : dispatches) {
                auto count = held(&holder);
                if (count.all) {
                    inputs.insert(holder.reads.begin(), holder.reads.end());
                    std::fprintf(stderr, "holder=%s records=%llu zero=%llu reads=%zu\n",
                                 name.c_str(), count.all, count.zero, holder.reads.size());
                }
            }
            for (auto key : inputs) {
                for (auto& [name, holder] : dispatches) {
                    if (holder.writes.contains(key)) {
                        std::fprintf(stderr, "record input=%#llx writer=%s\n", key, name.c_str());
                    }
                }
            }
        }
        void finish() {
            report();
            executions.clear();
            dispatches.clear();
        }
    };
    std::unique_ptr<RecordWriters> writers_ = []() {
        auto value = std::getenv("MARTINI_TRACE_RECORD_WRITERS");
        return value ? std::make_unique<RecordWriters>(value) : nullptr;
    }();
    void recordWriters(Encoder& encoder, const Operation& op, bool ok) {
        auto work = std::get_if<ShaderWork>(&op);
        if (!writers_ || !work) {
            return;
        }
        if (work->kind == ShaderWork::mesh || work->kind == ShaderWork::dispatch) {
            writers_->records(*work);
        }
        if (work->kind == ShaderWork::dispatch) {
            try {
                writers_->dispatch(encoder, *work, ok && !encoder.putOff);
            } catch (const shader::Error& e) {
                std::fprintf(stderr, "record table unreadable: %s\n", e.what());
            }
        }
    }
    struct FlowCapture {
        uint64_t delay = 0, frames = 2, remaining = 0, late = 0, sequence = 0;
        bool started = false, collect = false;
        std::optional<std::chrono::steady_clock::time_point> first;
        const char* trigger = std::getenv("MARTINI_TRACE_FLOW_WHEN");
        const char* images = std::getenv("MARTINI_TRACE_FLOW_IMAGES");
        bool draws = std::getenv("MARTINI_TRACE_FLOW_DRAWS");
        std::map<Object*, std::weak_ptr<Object>> textures;
        std::map<std::string, size_t> drawCounts;
        std::set<std::string> computeSeen;
        std::vector<std::pair<uint64_t, uint64_t>> records;
        std::vector<uint64_t> snapAt;
        static std::string option(const char* name) {
            auto val = std::getenv(name);
            return val ? val : "";
        }
        const std::string snap = option("MARTINI_TRACE_FLOW_SNAP"),
                          dump = option("MARTINI_TRACE_FLOW_DUMP"),
                          read = option("MARTINI_TRACE_FLOW_TEXTURES");
        explicit FlowCapture(std::string_view text) {
            auto comma = text.find(',');
            delay = PassWindow::number(text.substr(0, comma)).value_or(UINT64_MAX);
            if (comma != text.npos) {
                frames = PassWindow::number(text.substr(comma + 1)).value_or(2);
            }
            auto at = option("MARTINI_TRACE_FLOW_SNAP_AT");
            for (auto field : at | std::views::split(',')) {
                if (auto n = PassWindow::number({field.begin(), field.end()})) {
                    if (*n > 0 && snapAt.size() < 16) {
                        snapAt.push_back(*n);
                    }
                }
            }
            if (snapAt.empty()) {
                snapAt = {1, 30, 60, 90, 120};
            }
        }
    };
    std::unique_ptr<FlowCapture> flow_ = []() {
        auto val = std::getenv("MARTINI_TRACE_FLOW");
        return val ? std::make_unique<FlowCapture>(val) : nullptr;
    }();
    static std::string flowRecord(uint64_t at) {
        std::array<uint32_t, 3> v{};
        if (!TextureProbe::tryRead(at, {reinterpret_cast<uint8_t*>(v.data()), sizeof(v)})) {
            return "unreadable";
        }
        return std::format("{}x{}x{}", v[0], v[1], v[2]);
    }
    void finishFlow(id<MTLCommandBuffer> command, uint64_t frame) {
        auto& flow = *flow_;
        if (++flow.late > 3) {
            flow_.reset();
            return;
        }
        for (auto [sequence, at] : flow.records) {
            auto value = flowRecord(at);
            std::fprintf(stderr, "flow: late=%llu seq=%llu record=%#llx %s\n", flow.late, sequence,
                         at, value.c_str());
        }
        for (auto& [key, weak] : flow.textures) {
            if (auto obj = weak.lock()) {
                captureTarget(*obj, command, frame, flow.images ? flow.images : "");
            }
        }
    }
    void presentFlow(id<MTLCommandBuffer> command, uint64_t frame) {
        if (!flow_) {
            return;
        }
        auto& flow = *flow_;
        if (flow.started) {
            if (flow.remaining) {
                capturingFlow_ = --flow.remaining > 0;
            } else {
                finishFlow(command, frame);
            }
            return;
        }
        auto clock = std::chrono::steady_clock::now();
        if (!flow.first) {
            flow.first = clock;
        }
        auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(clock - *flow.first).count();
        if (uint64_t(elapsed) < flow.delay) {
            return;
        }
        if (flow.trigger && access(flow.trigger, F_OK) != 0) {
            return;
        }
        consumePassTrigger(flow.trigger);
        flow.started = true;
        flow.remaining = flow.frames;
        capturingFlow_ = flow.remaining != 0;
        std::fprintf(stderr, "flow: capture starts, %llu frames\n", flow.frames);
    }
    static void flowVertices(std::string& note, const ShaderWork& work) {
        const auto& b = work.bindings;
        auto first = int64_t(work.args[2]);
        if (work.kind == ShaderWork::indexed) {
            auto size = b.raster->index.layout == 57 ? 2u : 4u;
            auto at = b.raster->index.address + first * size;
            uint32_t index = 0;
            if (!TextureProbe::tryRead(at, {reinterpret_cast<uint8_t*>(&index), size})) {
                return;
            }
            first = int64_t(index) + int32_t(work.args[3]);
            std::format_to(std::back_inserter(note), " first={} indices={}", first,
                           traceWords(at, 32));
        }
        for (const auto& a : work.pipeline->data().program->settings.inputs) {
            if (a.slot >= b.raster->vertex.size() || first < 0) {
                continue;
            }
            auto view = b.raster->vertex[a.slot];
            auto offset = a.offset + uint64_t(a.instance ? 0 : first) * view.layout;
            std::format_to(std::back_inserter(note), " {}{}:f{} stride={} at={:#x} data={}", a.name,
                           a.index, a.format, view.layout, view.address + offset,
                           traceWords(view.address + offset, 48));
        }
    }
    void flowArguments(std::string& note, const ShaderWork& work) {
        auto& flow = *flow_;
        auto& records = work.records;
        if (records.args) {
            auto at = records.args->data().address + records.offset;
            for (unsigned i = 0; i < records.limit; ++i, at += records.stride) {
                flow.records.emplace_back(flow.sequence, at);
                std::format_to(std::back_inserter(note), " record={:#x}:{}", at, flowRecord(at));
            }
        }
        if (!namedStage(work, flow.dump)) {
            return;
        }
        if (work.kind == ShaderWork::indexed || work.kind == ShaderWork::draw) {
            flowVertices(note, work);
        }
        auto maps = host_.gpuMappings();
        unsigned slot = 0;
        for (auto& arg : work.bindings.stage->args) {
            auto text = describeArgument(arg, maps, true, 384);
            if (!text.empty()) {
                std::format_to(std::back_inserter(note), " s{}={}", slot, text);
            }
            ++slot;
        }
    }
    using Snapshots = std::vector<std::shared_ptr<Object>>;
    Snapshots computeViews(Encoder& encoder, const ShaderWork& work) {
        Snapshots targets;
        NamedImages named;
        try {
            named.scan(encoder, work);
        } catch (const shader::Error&) {
            return targets;
        }
        auto selected = named.resolve(*this, false);
        for (auto* value : selected.views) {
            const auto& view = *value;
            if (!view.isUav() || !view.resource) {
                continue;
            }
            auto object = keep(reinterpret_cast<Object*>(view.resource));
            if (!object || std::ranges::contains(targets, object)) {
                continue;
            }
            const auto& desc = object->data().resource;
            if (desc.dimension <= 1 || !desc.width || !desc.height || !desc.depth ||
                desc.width > (1u << 22) / desc.height / desc.depth) {
                continue;
            }
            targets.push_back(std::move(object));
            if (targets.size() == 4) {
                break;
            }
        }
        return targets;
    }
    void captureCompute(Encoder& encoder, const Snapshots& targets, bool after) {
        if (targets.empty()) {
            return;
        }
        auto& flow = *flow_;
        encoder.end();
        auto id = (flow.sequence + 1) * 2 + unsigned(after);
        std::fprintf(stderr, "flow: seq=%llu %s compute snapshot=%llu textures=%zu\n",
                     flow.sequence + 1, after ? "after" : "before", id, targets.size());
        for (auto& obj : targets) {
            captureTarget(*obj, encoder.command, id, flow.images ? flow.images : "");
        }
    }
    void flowCopy(const Operation& op) {
        auto trace = [&](uint64_t dst, uint64_t src, uint64_t bytes) {
            std::fprintf(stderr, "flow: seq=%llu copy dst=%#llx src=%#llx len=%llu\n",
                         ++flow_->sequence, dst, src, bytes);
        };
        if (auto* memory = std::get_if<MemoryCopy>(&op)) {
            trace(memory->dest, memory->source, memory->bytes);
        } else if (auto* copy = std::get_if<BufferCopy>(&op); copy && copy->dest && copy->source) {
            trace(copy->dest->data().address + copy->to, copy->source->data().address + copy->from,
                  copy->bytes);
        }
    }
    bool flowPass(Encoder& encoder, const Operation& op) {
        auto* work = std::get_if<ShaderWork>(&op);
        if (!work) {
            flowCopy(op);
            return encoder.encodePass(op);
        }
        if (work->kind != ShaderWork::dispatch || !namedStage(*work, flow_->snap)) {
            return encoder.encodePass(op);
        }
        auto& key = work->pipeline->data().program->shaders.front()->hash;
        if (!flow_->computeSeen.insert(key).second) {
            return encoder.encodePass(op);
        }
        auto& args = work->args;
        if (!work->records.args && !(args[0] && args[1] && args[2])) {
            std::fprintf(stderr, "flow: snapshot dispatch %s zero groups\n", key.c_str());
            return encoder.encodePass(op);
        }
        auto targets = computeViews(encoder, *work);
        captureCompute(encoder, targets, false);
        auto ok = encoder.encodePass(op);
        if (ok && !encoder.putOff) {
            captureCompute(encoder, targets, true);
        } else {
            std::fprintf(stderr, "flow: snapshot dispatch %s refused or deferred\n", key.c_str());
        }
        return ok;
    }
    void snapFlow(Encoder& encoder, const ShaderWork& work) {
        auto& flow = *flow_;
        if (!namedStage(work, flow.snap)) {
            return;
        }
        auto& stages = work.pipeline->data().program->shaders;
        auto n = ++flow.drawCounts[stages.front()->hash];
        if (!std::ranges::contains(flow.snapAt, n)) {
            return;
        }
        encoder.end();
        for (auto& color : work.bindings.raster->colors) {
            if (color.resource) {
                captureTarget(*color.resource, encoder.command, flow.sequence,
                              flow.images ? flow.images : "");
            }
        }
    }
    void noteFlow(Encoder& encoder, const ShaderWork& work, bool ok) {
        auto& flow = *flow_;
        bool compute = work.kind == ShaderWork::dispatch;
        if (!compute && ok) {
            snapFlow(encoder, work);
        }
        if (!compute && !flow.draws && work.kind != ShaderWork::mesh) {
            return;
        }
        std::string note =
            std::format("flow: seq={} out={} groups={}x{}x{}", ++flow.sequence,
                        ok ? "ran" : "refused", work.args[0], work.args[1], work.args[2]);
        flow.collect = namedStage(work, flow.read);
        passShader(note, encoder, work);
        flow.collect = false;
        flowArguments(note, work);
        std::fprintf(stderr, "%s\n", note.c_str());
    }
    void notePass(Encoder& encoder, const Operation& op, size_t index, bool ok) {
        if (!tracePasses_ || tracePasses_->left < 0) {
            return;
        }
        bool deferred = std::holds_alternative<ShaderWork>(op) && encoder.putOff;
        auto outcome = !ok ? "refused" : deferred ? "deferred" : "ran";
        std::string note = std::format("PASS present={} at={} out={} op={}", tracePasses_->num,
                                       index, outcome, op.index());
        if (auto work = std::get_if<ShaderWork>(&op)) {
            passShader(note, encoder, *work);
        }
        if (auto clear = std::get_if<ClearTarget>(&op)) {
            passResource(note, "clear", clear->view.resource);
        }
        if (auto copy = std::get_if<TextureCopy>(&op)) {
            passResource(note, "src", copy->source.resource);
            passResource(note, "dst", copy->dest.resource);
        }
        std::fprintf(stderr, "%s\n", note.c_str());
    }
    std::unique_ptr<MetalFXTemporal> metalFXTemporal_ =
        std::string_view(std::getenv("MARTINI_RECONSTRUCTION") ?: "") == "metalfx-temporal" &&
                std::string_view(std::getenv("MARTINI_VERIFY_SHADER_PACK") ?: "") != "1"
            ? std::make_unique<MetalFXTemporal>()
            : nullptr;
    std::unique_ptr<MetalFXUpscaling> metalFX_ =
        std::string_view(std::getenv("MARTINI_RECONSTRUCTION") ?: "") == "metalfx" &&
                std::string_view(std::getenv("MARTINI_VERIFY_SHADER_PACK") ?: "") != "1"
            ? std::make_unique<MetalFXUpscaling>()
            : nullptr;
    const char* traceInputs_ = std::getenv("MARTINI_TRACE_INPUTS");
    void traceInputs(Encoder& encoder, const ShaderWork& work,
                     const std::vector<id<MTLTexture>>& images, bool fragment) {
        if (images.empty() || !namedStage(work, traceInputs_)) {
            return;
        }
        auto& stages = work.pipeline->data().program->shaders;
        auto stage = (fragment ? stages.back() : stages.front())->hash.c_str();
        auto frame = presents_.load(std::memory_order_relaxed) + 1;
        encoder.end();
        encoder.beginBlit();
        for (size_t i = 0; i < images.size(); ++i) {
            auto tex = images[i];
            if (!tex || tex.textureType != MTLTextureType2D || tex.framebufferOnly ||
                tex.storageMode == MTLStorageModeMemoryless || tex.sampleCount != 1) {
                continue;
            }
            traceInput(encoder, tex, frame, stage, i);
        }
        encoder.endBlit();
    }
    static unsigned inputRows(id<MTLTexture> tex) {
        // Sample the original 1/6, 1/2, 5/6 rows plus the spaces between
        // them on screen-sized textures, so captures stay comparable.
        return tex.width >= 320 && tex.height >= 180 ? 15 : 3;
    }
    static void traceInput(Encoder& encoder, id<MTLTexture> tex, uint64_t frame, const char* stage,
                           size_t index) {
        auto element = textureBlock(tex.pixelFormat);
        if (!encoder.blit || element.block != 1 || !element.bytes || element.bytes > 16) {
            return;
        }
        // Sample actual mip-zero bindings before the draw, not the later contents
        // of a guest alias. Keep the bytes intact for HDR, depth and integer views.
        auto rows = inputRows(tex);
        auto dst = [encoder.command.device newBufferWithLength:256 * 3 * rows
                                                       options:MTLResourceStorageModeShared];
        if (!dst) {
            return;
        }
        auto width = tex.width, height = tex.height;
        for (unsigned j = 0; j < 3 * rows; ++j) {
            auto x = width <= 9 && height == 1 ? j % width : width * (2 * (j % 3) + 1) / 6;
            auto y = height * (2 * (j / 3) + 1) / (2 * rows);
            [encoder.blit copyFromTexture:tex
                              sourceSlice:0
                              sourceLevel:0
                             sourceOrigin:MTLOriginMake(x, y, 0)
                               sourceSize:MTLSizeMake(1, 1, 1)
                                 toBuffer:dst
                        destinationOffset:256 * j
                   destinationBytesPerRow:256
                 destinationBytesPerImage:256];
        }
        auto key = tex.gpuResourceID._impl;
        auto format = NSUInteger(tex.pixelFormat);
        auto name = std::string(stage);
        [encoder.command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status != MTLCommandBufferStatusCompleted) {
                return;
            }
            auto bytes = static_cast<const uint8_t*>(dst.contents);
            auto log =
                std::format("PASSINPUT present={} shader={} index={} id={:#x} metal={} {}x{}",
                            frame, name, index, key, format, width, height);
            for (unsigned j = 0; j < 3 * rows; ++j) {
                log += ' ';
                for (unsigned k = 0; k < element.bytes; ++k) {
                    std::format_to(std::back_inserter(log), "{:02x}", bytes[256 * j + k]);
                }
            }
            std::fprintf(stderr, "%s\n", log.c_str());
        }];
    }
    const char* traceColors_ = std::getenv("MARTINI_TRACE_COLORS");
    void traceColors(Encoder& encoder, const Operation& op) {
        auto work = std::get_if<ShaderWork>(&op);
        if (!work || encoder.putOff || work->kind == ShaderWork::dispatch ||
            !namedStage(*work, traceColors_)) {
            return;
        }
        encoder.end();
        auto frame = presents_.load(std::memory_order_relaxed) + 1;
        for (auto& color : work->bindings.raster->colors) {
            if (color.resource) {
                captureTarget(*color.resource, encoder.command, frame, {});
            }
        }
    }
    bool tracePass(Encoder& encoder, const Recording& list, size_t i) {
        auto& op = list[i];
        if (encoder.graph) {
            encoder.graph->begin(op, i, encoder.drawCount);
            if (i < encoder.verifyEmpty) {
                encoder.graph->emptyPrefix();
            }
        }
        auto ok = flow_ && flow_->remaining ? flowPass(encoder, op) : encoder.encodePass(op);
        if (encoder.graph) {
            encoder.graph->end(ok, encoder.putOff, encoder.drawCount, bool(encoder.meshes.pass));
        }
        if (targets_) {
            targets_->trace.note(op, ok);
        }
        if (auto work = std::get_if<ShaderWork>(&op); work && flow_ && flow_->remaining) {
            noteFlow(encoder, *work, ok && !encoder.putOff);
        }
        if (traceColors_ && ok) {
            traceColors(encoder, op);
        }
        recordWriters(encoder, op, ok);
        notePass(encoder, op, i, ok);
        if (!ok) {
            captureRefusal(encoder, list);
        }
        return ok || std::holds_alternative<ShaderWork>(op);
    }
    // Sample one uninterrupted run after its producers, on the same queue.
    // A live dispatch could rewrite any later argument, so only the leading
    // zero grids may bypass pipeline lookup, descriptor discovery and encoding.
    struct DispatchPrefix {
        ListSlice span;
        std::shared_ptr<const MappingSnapshot> maps;
        std::vector<std::weak_ptr<const uint8_t>> leases;
        std::atomic_bool pending = false;
        std::chrono::steady_clock::time_point deadline{};
        std::optional<size_t> empty;
        explicit DispatchPrefix(ListSlice slice) : span(std::move(slice)) {}
        static bool candidate(const Operation& op) {
            auto* work = std::get_if<ShaderWork>(&op);
            return work && Encoder::gridCandidate(*work);
        }
        static size_t length(const Recording& list, size_t i, size_t limit) {
            constexpr size_t minimum = 128, maximum = 256;
            auto count = std::min({list.size() - i, maximum, limit ? limit : maximum});
            if (!i || count < minimum || !candidate(list[i]) || !candidate(list[i + minimum - 1])) {
                return 0;
            }
            auto& previous = list[i - 1];
            auto point = std::get_if<MemoryPoint>(&previous);
            if (!std::holds_alternative<Barrier>(previous) &&
                !(point && point->op == MemoryPoint::write)) {
                return 0;
            }
            size_t n = 1;
            while (n < count && candidate(list[i + n])) {
                ++n;
            }
            return n >= minimum ? n : 0;
        }
        struct Source {
            id<MTLBuffer> buffer;
            std::vector<std::array<uint32_t, 2>> records;
        };
        bool trackSource(Encoder& encoder, const Payload& data, uint64_t offset,
                         id<MTLBuffer> buffer) {
            auto at = data.address + offset;
            if (data.buffer || maps->find(at) || encoder.device.findBuffer(at, 12) == buffer) {
                return true;
            }
            // Use the lease of the actual buffer being scanned. Looking up
            // the guest address again could acquire a newer mapping.
            auto& uploads = encoder.pinnedUploads;
            auto pin = std::ranges::find_if(
                uploads, [&](const auto& entry) { return entry.second.buffer == buffer; });
            if (pin == uploads.end() || pin->second.current.expired()) {
                return false;
            }
            leases.push_back(pin->second.current);
            return true;
        }
        bool gather(Encoder& encoder, std::vector<Source>& sources) {
            uint32_t index = 0;
            maps = encoder.poolMaps;
            for (auto& op : span.operations()) {
                auto& r = std::get<ShaderWork>(op).records;
                auto& data = r.args->data();
                auto input = encoder.resourceSlice(data, r.offset, 12);
                if (!input.buffer || input.offset % 4 || input.offset / 4 > UINT32_MAX) {
                    return false;
                }
                auto source = std::ranges::find(sources, input.buffer, &Source::buffer);
                if (source == sources.end()) {
                    if (!trackSource(encoder, data, r.offset, input.buffer)) {
                        return false;
                    }
                    sources.push_back({input.buffer, {}});
                    source = sources.end() - 1;
                }
                source->records.push_back({uint32_t(input.offset / 4), index++});
            }
            return true;
        }
        id<MTLBuffer> scan(Encoder& encoder) {
            std::vector<Source> sources;
            if (!gather(encoder, sources)) {
                return nil;
            }
            auto result = [encoder.device.metal_ newBufferWithLength:8
                                                             options:MTLResourceStorageModeShared];
            if (!result) {
                return nil;
            }
            auto count = uint32_t(span.operations().size());
            auto* words = static_cast<uint32_t*>(result.contents);
            words[0] = count;
            words[1] = 0;
            auto enc = encoder.computeEncoder(false);
            [enc setComputePipelineState:encoder.device.firstLive_];
            [enc setBuffer:result offset:0 atIndex:1];
            for (const auto& source : sources) {
                auto& offsets = source.records;
                [enc setBuffer:source.buffer offset:0 atIndex:0];
                [enc setBytes:offsets.data() length:offsets.size() * sizeof(offsets[0]) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(offsets.size(), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            encoder.endCompute();
            return result;
        }
        static void publish(id<MTLCommandBuffer> command, id<MTLBuffer> result,
                            std::shared_ptr<DispatchPrefix> self) {
            if (!result) {
                return;
            }
            auto count = self->span.operations().size();
            self->deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            self->pending = true;
            MetalQueue::onRetire(command, ^(id<MTLCommandBuffer> work) {
                if (work && work.status == MTLCommandBufferStatusCompleted) {
                    auto* output = static_cast<const uint32_t*>(result.contents);
                    if (output[1] == count && output[0] <= count) {
                        self->empty = output[0];
                    }
                }
                self->pending.store(false, std::memory_order_release);
            });
        }
        bool ready() const {
            // The scan is an optimization, never a guest dependency. Fall
            // back to normal encoding if the producer cannot retire promptly.
            return !pending.load(std::memory_order_acquire) ||
                   std::chrono::steady_clock::now() >= deadline;
        }
        bool unchanged(const Encoder& encoder, size_t count) const {
            if (std::ranges::any_of(leases, [](const auto& lease) { return lease.expired(); })) {
                return false;
            }
            if (maps == encoder.poolMaps) {
                return true;
            }
            for (auto& op : span.operations().first(count)) {
                auto& r = std::get<ShaderWork>(op).records;
                auto& data = r.args->data();
                auto at = data.address + r.offset;
                if (!data.buffer && (maps->find(at) || encoder.poolMaps->find(at)) &&
                    !maps->sameBacking(*encoder.poolMaps, at, 12)) {
                    return false;
                }
            }
            return true;
        }
        void apply(Encoder& encoder, ListSlice& list, uint64_t frame) const {
            bool valid =
                !pending.load(std::memory_order_acquire) && empty && unchanged(encoder, *empty);
            auto omit = valid ? *empty : 0;
            bool verify = emptyDispatchMode() == "verify";
            if (verify || ProbeRound::enabled("MARTINI_SUBMIT_TIMING")) {
                std::fprintf(
                    stderr,
                    "Metal dispatch prefix: frame=%llu first=%zu checked=%zu empty=%zu verify=%d\n",
                    static_cast<unsigned long long>(frame), span.first,
                    valid ? span.operations().size() : 0, omit, int(verify));
            }
            if (verify) {
                encoder.verifyEmpty = list.first + omit;
                return;
            }
            if (encoder.graph) {
                for (auto i = list.first; i < list.first + omit; ++i) {
                    encoder.graph->begin((*list.list)[i], i, encoder.drawCount);
                    encoder.graph->emptyPrefix();
                    encoder.graph->skip("GPU confirmed empty dispatch");
                    encoder.graph->end(true, false, encoder.drawCount, false);
                }
            }
            list.first += omit;
            encoder.passCount += omit;
        }
    };
    // The late material list places a barrier immediately after the grid
    // producer. Keep that dependency explicit across native command buffers:
    // residency alone does not track aliases of the guest argument bytes.
    struct MaterialSplit {
        size_t first;
        id<MTLSharedEvent> event;
        bool armed = false;
        static bool stage(const Operation& op, std::string_view hash) {
            if (!DispatchPrefix::candidate(op)) {
                return false;
            }
            auto& pipeline = std::get<ShaderWork>(op).pipeline;
            if (!pipeline || !pipeline->data().program) {
                return false;
            }
            auto shader = pipeline->data().program->computeShader();
            return shader && shader->hash == hash;
        }
        static size_t boundary(const Recording& list, size_t limit) {
            // The number of material PSOs varies with the scene. The run
            // alternates argument resources, which remain individually bound.
            constexpr size_t minimum = 128, maximum = 255;
            if (list.size() < minimum + 2 || !stage(list.back(), "130d3d04172e5456")) {
                return 0;
            }
            auto first = list.size();
            while (first && DispatchPrefix::candidate(list[first - 1])) {
                --first;
            }
            auto count = list.size() - first;
            if (first < 2 || count < minimum || count > maximum || (limit && limit < count)) {
                return 0;
            }
            if (!std::holds_alternative<Barrier>(list[first - 1]) ||
                !stage(list[first - 2], "f41afb810c1e29c6") ||
                !stage(list[first], "2bf91065944bcff4")) {
                return 0;
            }
            return first;
        }
        void signal(id<MTLCommandBuffer> command) {
            [command encodeSignalEvent:event value:1];
            MetalQueue::owe(command, event, 1);
            armed = true;
        }
        void wait(id<MTLCommandBuffer> command) const {
            // The submission thread encodes each queue in FIFO order. If a
            // predecessor was refused, there is no GPU signal to wait for.
            if (!armed) {
                throw shader::Error("missing material grid producer");
            }
            [command encodeWaitForEvent:event value:1];
        }
    };
    std::shared_ptr<MaterialSplit> materialSplit(const Recording& list, size_t limit) {
        static const bool enabled = ProbeRound::enabled("MARTINI_COMPUTE_GRID_SPLIT");
        if (!enabled || firstLive_) {
            return {};
        }
        auto first = MaterialSplit::boundary(list, limit);
        if (!first) {
            return {};
        }
        auto event = [metal_ newSharedEvent];
        return event ? std::make_shared<MaterialSplit>(MaterialSplit{first, event}) : nullptr;
    }
    struct ListPiece {
        std::shared_ptr<SubmissionResources> submission;
        std::shared_ptr<MaterialSplit> gridProducer, gridConsumer;
        std::shared_ptr<DispatchPrefix> incoming, outgoing;
        size_t ordinal = 0, comparisons = 0, destinations = 0;
        size_t passes = 0;
        std::vector<ListSlice> lists;
        std::vector<MemoryPoint> waits;
        std::vector<QueueDependencies::WriteRange> writes;
        void publish(id<MTLCommandBuffer> command, id<MTLBuffer> prefix, uint64_t frame,
                     uint64_t sequence) const {
            DispatchPrefix::publish(command, prefix, outgoing);
            if (gridProducer) {
                gridProducer->signal(command);
                if (SubmissionTimes::enabled()) {
                    std::fprintf(stderr, "Metal grid split: frame=%llu producer=%llu first=%zu\n",
                                 frame, sequence, gridProducer->first);
                }
            }
        }
        void prepare(Encoder& encoder, uint64_t frame) {
            if (gridConsumer) {
                gridConsumer->wait(encoder.command);
            }
            // Keep the same residency decisions as an unfiltered submission.
            // Even an unused binding can keep a shared texture from eviction.
            NamedImages{}.prepare(encoder, lists);
            if (incoming) {
                incoming->apply(encoder, lists.front(), frame);
            }
        }
        static uint64_t address(const std::shared_ptr<Object>& obj, uint64_t offset) {
            if (!obj) {
                return offset;
            }
            auto& data = obj->data();
            return (data.address ?: uintptr_t(data.buffer.contents) + data.bufferOffset) + offset;
        }
        void note(const Operation& op) {
            if (auto* value = std::get_if<MemoryPoint>(&op)) {
                auto written =
                    value->op == MemoryPoint::write ? std::optional(value->value) : std::nullopt;
                writes.push_back({value->address, value->bytes, {}, written});
            } else if (auto* fill = std::get_if<BufferFill>(&op)) {
                writes.push_back({address(fill->dest, fill->offset), fill->length, fill->byte});
            } else if (auto* copy = std::get_if<BufferCopy>(&op)) {
                writes.push_back({address(copy->dest, copy->to), copy->bytes});
            } else if (auto* raw = std::get_if<MemoryCopy>(&op)) {
                writes.push_back({raw->dest, raw->bytes});
            } else if (auto* transfer = std::get_if<TextureCopy>(&op);
                       transfer && transfer->dest.buffer) {
                // Exclude an earlier known flag value before a texture readback
                // overwrites it, including while this command is still held.
                auto& dest = transfer->dest;
                if (auto span = Encoder::transferSpan(dest, transfer->destinationArea)) {
                    writes.push_back(
                        {address(dest.resource, span->begin), span->end - span->begin});
                }
            }
        }
        void append(const ClosedList& list, size_t first, size_t end) {
            if (end > first) {
                lists.push_back({list, first, end});
            }
        }
    };
    static void nextPiece(std::vector<ListPiece>& pieces, const ClosedList& list, size_t first,
                          size_t end, size_t prefix = 0,
                          const std::shared_ptr<MaterialSplit>& split = {}) {
        auto& current = pieces.back();
        current.append(list, first, end);
        if (!current.lists.empty()) {
            if (prefix) {
                current.outgoing =
                    std::make_shared<DispatchPrefix>(ListSlice{list, end, end + prefix});
            }
            pieces.emplace_back();
            auto& previous = pieces[pieces.size() - 2];
            pieces.back().incoming = previous.outgoing;
            if (split && split->first == end) {
                previous.gridProducer = split;
                pieces.back().gridConsumer = split;
            }
        }
    }
    static bool isPass(const Operation& op) {
        return std::holds_alternative<ShaderWork>(op) || std::holds_alternative<ClearTarget>(op);
    }
    bool scanDispatches() const {
        return firstLive_ && !presenter_->collecting && !traceInputs_ && !traceColors_ && !flow_ &&
               !tracePasses_ && !targets_ && !backend_.tracesFills() && !backend_.reportsPasses();
    }
    void splitList(std::vector<ListPiece>& pieces, const ClosedList& list) {
        // A submission can concatenate many short lists. Keep the pass budget
        // on the Metal command, not on the list: each revision pins resources
        // until that command actually retires. Preserve smaller per-list splits.
        constexpr size_t commandLimit = 384;
        auto limit = backend_.passesPerBuffer(std::ranges::count_if(*list, isPass));
        bool scan = scanDispatches();
        auto split = materialSplit(*list, limit);
        auto boundary = split ? split->first : list->size();
        size_t first = 0, used = 0;
        for (size_t i = 0; i < list->size(); ++i) {
            auto& op = (*list)[i];
            auto point = std::get_if<MemoryPoint>(&op);
            if (point && point->op == MemoryPoint::compare) {
                nextPiece(pieces, list, first, i);
                pieces.back().waits.append_range(waitGroup(*list, i));
                first = i + 1;
                used = 0;
                continue;
            }
            bool pass = isPass(op);
            auto prefix = scan && pass ? DispatchPrefix::length(*list, i, limit) : 0;
            if (i == boundary || prefix ||
                (pass && (pieces.back().passes >= commandLimit || (limit && used == limit)))) {
                nextPiece(pieces, list, first, i, prefix, split);
                first = i;
                used = 0;
            }
            used += pass;
            pieces.back().passes += pass;
            pieces.back().note(op);
        }
        pieces.back().append(list, first, list->size());
    }
    bool encodeList(const ListSlice& slice, Encoder& encoder) {
        for (size_t i = slice.first; i < slice.end; ++i) {
            encoder.following = i + 1 < slice.end ? &(*slice.list)[i + 1] : nullptr;
            if (Encoder::computePolicy().batchGrids) {
                encoder.upcoming = std::span(*slice.list).subspan(i + 1, slice.end - i - 1);
            }
            if (!tracePass(encoder, *slice.list, i) || encoder.meshFailure) {
                return false;
            }
        }
        encoder.verifyEmpty = 0;
        encoder.end();
        return true;
    }
    ClosedList takeList(Object* obj) {
        auto held = keep(obj);
        if (!held || (obj->methods != lists_.data() && obj->methods != newLists_.data())) {
            return {};
        }
        auto& list = recording(obj);
        std::scoped_lock lock(list.lock);
        if (!list.closed || list.invalidCommands) {
            return {};
        }
        if (!list.submitted) {
            list.submitted = std::make_shared<Recording>(std::move(list.operations));
        }
        return list.submitted;
    }
    struct SubmissionTimes {
        static bool enabled() {
            static const bool timing = ProbeRound::enabled("MARTINI_SUBMIT_TIMING");
            return timing;
        }
        using Clock = std::chrono::steady_clock;
        static Clock::time_point stamp() {
            return enabled() ? Clock::now() : Clock::time_point{};
        }
        Clock::time_point start = stamp(), ready{};
        uint64_t cpu =
            start == Clock::time_point{} ? 0 : clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        void finish(const ListPiece& piece, const Encoder& encoder) const {
            const auto& lists = piece.lists;
            if (start == Clock::time_point{}) {
                return;
            }
            auto end = Clock::now();
            auto threadNs = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu;
            size_t commands = 0;
            for (auto& list : lists) {
                commands += list.end - list.first;
            }
            using std::chrono::nanoseconds;
            auto line = submitTimingLine(lists.size(), commands, nanoseconds(ready - start).count(),
                                         nanoseconds(end - ready).count(), encoder.heapTimes);
            line += encoder.profile.report();
            line +=
                std::format(" probe_workers_ms={:.3f} mip_workers_ms={:.3f}",
                            double(encoder.probeWorkerNs) / 1e6, double(encoder.mipWorkerNs) / 1e6);
            line += std::format(" execute={} piece={} predicates={} destinations={} passes={}",
                                piece.submission->serial, piece.ordinal, piece.comparisons,
                                piece.destinations, piece.passes);
            std::fprintf(stderr,
                         "%s cpu_ms=%.3f encoded=%zu deferred=%zu refused=%zu sets=%d "
                         "heap_tables=%zu heap_bytes=%llu batched_meshes=%zu mesh_runs=%zu "
                         "parallel_mesh_runs=%zu parallel_meshes=%zu mesh_workers_ms=%.3f "
                         "batched_raster=%zu raster_runs=%zu gate_dispatches=%zu %s\n",
                         line.c_str(), double(threadNs) / 1e6, encoder.encodedPasses,
                         encoder.deferredPasses, encoder.refusedPasses, encoder.heaps.set != nil,
                         encoder.heaps.tables, encoder.heaps.bytes, encoder.batchedMeshes,
                         encoder.meshRuns, encoder.parallelMeshRuns, encoder.parallelMeshes,
                         double(encoder.meshWorkerNs) / 1e6, encoder.batchedRaster,
                         encoder.rasterRuns, encoder.gateDispatches,
                         encoder.command.label.UTF8String ?: "-");
        }
    };
    void recoverFill(const BufferFill& fill) {
        size_t length = fill.length;
        auto byte = fill.byte;
        if (fill.dest) {
            auto& data = fill.dest->data();
            auto bytes = data.buffer.length;
            if (data.bufferOffset <= bytes && fill.offset <= bytes - data.bufferOffset &&
                length <= bytes - data.bufferOffset - fill.offset && data.buffer.contents) {
                auto* base = static_cast<uint8_t*>(data.buffer.contents);
                std::memset(base + data.bufferOffset + fill.offset, byte, length);
                return;
            }
        }
        auto at = ListPiece::address(fill.dest, fill.offset);
        if (auto pool = host_.gpuBacking(at, length)) {
            std::memset(pool.get(), byte, length);
            return;
        }
        std::array<uint8_t, 4096> block;
        block.fill(byte);
        while (length) {
            auto n = std::min(length, block.size());
            if (mach_vm_write(mach_task_self(), at, reinterpret_cast<vm_offset_t>(block.data()),
                              n) != KERN_SUCCESS) {
                return;
            }
            length -= n;
            at += n;
        }
    }
    void recoverWrites(const ListPiece& piece) {
        for (auto& list : piece.lists) {
            for (auto& op : list.operations()) {
                if (auto* fill = std::get_if<BufferFill>(&op)) {
                    recoverFill(*fill);
                } else if (auto* value = std::get_if<MemoryPoint>(&op);
                           value && value->op == MemoryPoint::write) {
                    dependencies_.writeTitle(value->address, value->bytes, value->value);
                }
            }
        }
    }
    Encoded refusedPiece(std::shared_ptr<ListPiece> piece, const char* reason) {
        if (host_.diagnostic()) {
            SubmitFailure::uncommitted(reason).report();
        }
        return {.recover = [this, piece = std::move(piece)] { recoverWrites(*piece); }};
    }
    QueueDependencies::Inspect inspectHeld(const std::vector<ListSlice>& lists) {
        auto snapshot = [this, lists] {
            LateSlots slots;
            Encoder scratch{
                .device = *this, .command = nil, .order = EncoderOrder(nil), .serial = 0};
            scratch.poolMaps = mappingList();
            NamedImages audit;
            audit.verify = &slots;
            audit.prepare(scratch, lists);
            return slots;
        };
        auto before = snapshot();
        return [this, snapshot = std::move(snapshot), before = std::move(before)](bool complete) {
            return before.compare(*this, snapshot(), complete);
        };
    }
    static bool keepHeapTables() {
        static const bool enabled = ProbeRound::enabled("MARTINI_KEEP_HEAP_TABLES");
        return enabled;
    }
    // Dropping the pool revokes in-flight returns as well as idle storage.
    // Test actual Metal allocations at each step. An in-flight command can
    // still hold a registration or a table after the cache lets go.
    void trimForAdmission(uint64_t frame, uint64_t heapBytes, uint64_t additional,
                          uint64_t allocated, uint64_t high) {
        auto limit =
            keepHeapTables() && heapBytes < high && additional < high ? high - additional : 0;
        if (limit && allocated >= limit && replicas_) {
            replicas_->releaseSpare(allocated - limit + 1,
                                    bindings_ ? bindings_->published.lock() : nullptr);
        }
        auto trimmed = backend_.allocatedBytes();
        auto after = trimmed;
        if (trimmed >= limit) {
            forgetSpace();
            after = backend_.allocatedBytes();
        }
        bool reset = after >= limit;
        if (reset) {
            replicas_.reset();
        }
        if (SubmissionTimes::enabled()) {
            auto line = std::format(
                "memory admission: frame={} command={} used={} heap={} additional={} high={} "
                "after_spares={} after_space={} after_tables={} reset={}\n",
                frame, command_.load(), allocated, heapBytes, additional, high, trimmed, after,
                backend_.allocatedBytes(), int(reset));
            std::fputs(line.c_str(), stderr);
        }
    }
    // Current allocations include other in-flight command buffers. Let those
    // retire under pressure before handing another large resource list to
    // Metal. A command over budget can reset the whole GPU without a callback.
    bool admitMemory(uint64_t frame, uint64_t heapBytes, uint64_t additional) {
        if (removed_) {
            return false;
        }
        auto budget = backend_.workingSet();
        if (!budget) {
            return true;
        }
        // Waiting cannot reduce the footprint of this command's own tables.
        // Leave headroom for direct bindings and driver allocations.
        auto high = budget - budget / 8;
        auto fits = [&](uint64_t used, uint64_t limit) {
            return additional < limit && used < limit - additional;
        };
        auto initial = backend_.allocatedBytes();
        if (heapBytes < high && fits(initial, high)) {
            return true;
        }
        trimForAdmission(frame, heapBytes, additional, initial, high);
        if (heapBytes < high && !fits(backend_.allocatedBytes(), high)) {
            paceFlights(0, std::chrono::milliseconds(500));
        }
        auto allocated = backend_.allocatedBytes();
        if (heapBytes < high && fits(allocated, budget - budget / 16)) {
            return true;
        }
        std::fprintf(stderr,
                     "Metal working set exceeded: frame=%llu heap_bytes=%llu "
                     "allocated=%llu additional=%llu budget=%llu\n",
                     frame, heapBytes, allocated, additional, budget);
        removed_ = true;
        host_.requestExit(removed);
        return false;
    }
    void paceEncoding(const ListPiece& piece) {
        if (flights_ >= 42) {
            paceFlights(38, std::chrono::milliseconds(500));
        }
        // A heap-heavy segment may register several GiB while encoding.
        // Leave room before creating its buffers, not just before commit.
        if (piece.passes && flights_ > 1) {
            auto budget = backend_.workingSet();
            auto limit = budget * 3 / 5;
            if (budget && backend_.allocatedBytes() > limit) {
                // Waiting for prior commands cannot free the cached pool.
                // Keep the cache admission ceiling and the full preflight
                // checks for new registrations and completed resource lists.
                {
                    std::scoped_lock guard(mappingLock_);
                    limit = std::min(limit + cachedPoolBytes_, budget - budget / 6);
                }
                if (backend_.allocatedBytes() > limit) {
                    paceFlights(1, std::chrono::milliseconds(125));
                }
            }
        }
    }
    void beginProfile(Encoder& encoder, Interval& encode, Tick frame) {
        auto& profile = encoder.profile;
        profile.sink = events_ && events_->deep() ? events_.get() : nullptr;
        profile.frame = frame;
        profile.sequence = events_ || graph_ ? ++command_ : 0;
        encode.link(profile.sequence);
        encoder.samples = StageSamples::make(profile.sink, metal_);
    }
    Encoded encodePiece(id<MTLCommandQueue> queue, const std::shared_ptr<ListPiece>& piece,
                        uint64_t frame, WaitPoints waits) {
        // Admission can fail while other pieces of this submission are queued.
        // Avoid rebuilding the guest address space once the device is lost.
        if (removed_) {
            if (graph_) {
                graph_->abandoned(graph_->begin(frame, queue), piece->lists, "device removed");
            }
            return {};
        }
        paceEncoding(*piece);
        SubmissionTimes timing;
        drainViews();
        Interval encode(events_.get(), Stage::encoding, frame);
        auto command = guestCommand(queue);
        if (!command) {
            if (graph_) {
                graph_->abandoned(graph_->begin(frame, queue), piece->lists, "command allocation");
            }
            return refusedPiece(piece, "Metal command buffer allocation");
        }
        waitBefore(command, waits);
        Encoder encoder{*this, command};
        beginProfile(encoder, encode, frame);
        auto& profile = encoder.profile;
        if (graph_) {
            encoder.graph = graph_->begin(frame, queue);
        }
        encoder.submitResources = piece->submission.get();
        id<MTLBuffer> prefix = nil;
        try {
            // Look up live table records only after all CPU waits have passed.
            // No operation after the next predicate can enter this scan.
            DetailSpan mapping(profile.sink, Activity::mapping, frame, profile.sequence);
            encoder.poolMaps = mappingList();
            mapping.end();
            encoder.profile.begin(timing.cpu);
            piece->prepare(encoder, frame);
            encoder.profile.enter(CpuProfile::other);
            timing.ready = SubmissionTimes::stamp();
            for (auto& list : piece->lists) {
                if (!encodeList(list, encoder)) {
                    throw shader::Error("Metal guest list encoding failed");
                }
            }
            prefix = piece->outgoing ? piece->outgoing->scan(encoder) : nil;
        } catch (const shader::Error& e) {
            encoder.end();
            dependencies_.abandon(command);
            if (encoder.graph) {
                graph_->abandoned(std::move(encoder.graph), piece->lists, e.what());
            }
            if (removed_) {
                return {};
            }
            return refusedPiece(piece, e.what());
        }
        encode.end();
        DetailSpan residency(profile.sink, Activity::residency, frame, profile.sequence,
                             encoder.heaps.bytes);
        backend_.commitHeaps(encoder.heaps);
        if (!admitMemory(frame, encoder.heaps.bytes, 0)) {
            if (encoder.graph) {
                graph_->abandoned(std::move(encoder.graph), piece->lists,
                                  "device removed before submission");
            }
            dependencies_.abandon(command);
            return {};
        }
        backend_.bindHeaps(command, encoder.heaps);
        residency.end();
        piece->publish(command, prefix, frame, profile.sequence);
        auto result = submitSegment(encoder, frame);
        if (dependencies_.verifyHeld(queue, waits)) {
            result.verify = inspectHeld(piece->lists);
        }
        timing.finish(*piece, encoder);
        return result;
    }
    uint64_t executeSerial_ = 0;
    void runLists(const std::shared_ptr<Object>& owner, std::span<const ClosedList> lists,
                  uint64_t frame) {
        DetailSpan record(events_.get(), Activity::record, frame, 0, lists.size());
        std::vector<ListPiece> pieces(1);
        for (auto& list : lists) {
            if (!list) {
                removed_ = true;
                return;
            }
            splitList(pieces, list);
        }
        auto queue = ensureQueue(owner.get());
        std::vector<Segment> segments;
        segments.reserve(pieces.size());
        auto scope = std::make_shared<SubmissionResources>();
        scope->serial = ++executeSerial_;
        for (auto& piece : pieces) {
            piece.submission = scope;
            piece.ordinal = segments.size();
            piece.comparisons = piece.waits.size();
            piece.destinations = piece.writes.size();
            auto& segment = segments.emplace_back();
            segment.waits = std::move(piece.waits);
            segment.writes = std::move(piece.writes);
            if (piece.incoming) {
                segment.ready = [run = piece.incoming] { return run->ready(); };
            }
            auto retained = std::make_shared<ListPiece>(std::move(piece));
            segment.encode = [this, owner, retained, frame](WaitPoints points) {
                return encodePiece(ensureQueue(owner.get()), retained, frame, points);
            };
        }
        record.end();
        DetailSpan queued(events_.get(), Activity::queue, frame, 0, segments.size());
        dependencies_.schedule(jobs_, queue, std::move(segments), owner->data().unmadeQueue);
    }
    static void executeX(Object* queue, uint32_t count, Object* const* lists, uint64_t token,
                         uint32_t) {
        if (!lists || !count) {
            return;
        }
        @autoreleasepool {
            auto& self = *queue->data().device;
            auto owner = self.keep(queue);
            if (!owner) {
                return;
            }
            std::vector<ClosedList> captured;
            captured.reserve(count);
            for (auto* obj : std::span(lists, count)) {
                if (obj) {
                    captured.push_back(self.takeList(obj));
                }
            }
            auto frame = token ? token : self.frame_.load();
            self.jobs_.send(SubmitJobs::Kind::work,
                            [&self, owner = std::move(owner), recordings = std::move(captured),
                             frame] { self.runLists(owner, recordings, frame); });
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
    using PlaneKeys = std::vector<std::shared_ptr<Object>>;
    std::shared_ptr<Object> planeResource(uint64_t at) {
        Plane plane{};
        if (!readGuest(at, plane) || !plane.count || plane.count > 16 || !plane.resources) {
            return {};
        }
        auto base = reinterpret_cast<uint64_t>(plane.resources);
        std::shared_ptr<Object> first;
        for (unsigned i = 0; i < plane.count; ++i) {
            Object* resource = nullptr;
            if (!readGuest(base + sizeof(uint64_t) * i, resource)) {
                return {};
            }
            auto obj = keep(resource);
            if (!obj || obj->methods != resources_.data()) {
                return {};
            }
            if (i == 0) {
                first = std::move(obj);
            }
        }
        return first;
    }
    static void selectPlanes(PlaneKeys& result) {
        const char* value = std::getenv("MARTINI_PRESENT_PLANE");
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
    PlaneKeys gather(uint32_t count, uint64_t base, uint64_t token) {
        auto first = planeResource(base);
        if (!first) {
            return {};
        }
        PlaneKeys result{first};
        if (count < 2) {
            return result;
        }
        for (size_t stride = 24; stride <= 256; stride += 8) {
            uint64_t next = 0;
            if (!readGuest(base + stride, next) || next != token) {
                continue;
            }
            if (auto second = planeResource(base + stride)) {
                result.push_back(second);
                for (uint32_t i = 2; i < std::min(count, 4u); ++i) {
                    auto extra = planeResource(base + stride * i);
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
    struct PlaneSamples {
        size_t rgb = 0, alpha = 0, white = 0, invalid = 0, count = 0;
        double sum = 0;
        void sample(const uint8_t* src, unsigned bytes) {
            uint64_t word = 0;
            std::memcpy(&word, src, bytes);
            auto shift = bytes * 6;
            rgb += (word & ((1ull << shift) - 1)) != 0;
            alpha += (word >> shift) != 0;
            auto [r, g, b] = passPixel(bytes == 8 ? 10 : 28, src);
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                ++invalid;
                return;
            }
            ++count;
            sum += (r + g + b) / 3.0;
            white += std::min({r, g, b}) >= 245.f / 255.f;
        }
    };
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
            PlaneSamples samples;
            for (size_t y = 0; y < 16; y++) {
                for (size_t x = 0; x < w; x += 8) {
                    samples.sample(src + pitch * y + bytes * x, bytes);
                }
            }
            std::fprintf(stderr,
                         "plane sample frame=%llu index=%u rgb=%zu alpha=%zu width=%zu "
                         "mean=%.5f white=%zu invalid=%zu samples=%zu\n",
                         (unsigned long long)frame, index, samples.rgb, samples.alpha, size_t(w),
                         samples.sum / double(std::max<size_t>(samples.count, 1)), samples.white,
                         samples.invalid, samples.count + samples.invalid);
        }];
    }
    uint64_t sampledWorld_ = 0;
    void inspectPlanes(id<MTLCommandBuffer> command, const Planes& planes, uint64_t frame,
                       uint64_t draws) {
        if (!inspectWork_ || !host_.diagnostic() || !std::getenv("MARTINI_INSPECT_PLANES")) {
            return;
        }
        // Sample the transition, then reduce readback frequency during steady playback.
        auto world = draws >= 500 ? ++sampledWorld_ : 0;
        if (world ? (world > 8 && (world - 1) % 16) : frame % 128) {
            return;
        }
        unsigned n = 0;
        for (auto plane : planes) {
            inspectPlane(command, plane, frame, n++);
        }
        inspectPlane(command, presenter_->offscreen(), frame, n);
    }
    std::pair<PlaneKeys, uint64_t> presentSources(uint32_t count, const Plane* plane) {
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
    std::mutex paceLock_;
    std::condition_variable_any paceChanged_;
    std::atomic_uint paceWaiters_ = 0;
    static uint64_t frameTarget() {
        if (const auto* raw = std::getenv("MARTINI_FRAME_PACE_TARGET")) {
            char* end = nullptr;
            auto value = std::strtoull(raw, &end, 10);
            while (*end && std::isspace(static_cast<unsigned char>(*end))) {
                ++end;
            }
            if (end != raw && !*end && value <= 42 && std::strpbrk(raw, "0123456789")) {
                return value;
            }
        }
        return 8;
    }
    void retireFlight() {
        --flights_;
        if (paceWaiters_) {
            std::scoped_lock lock(paceLock_);
            paceChanged_.notify_all();
        }
    }
    void paceFlights(uint64_t target, std::chrono::milliseconds timeout) {
        if (flights_ <= target) {
            return;
        }
        std::unique_lock lock(paceLock_);
        DetailSpan pace(events_.get(), Activity::pacing, frame_.load(), 0, target);
        ++paceWaiters_;
        paceChanged_.wait_for(lock, shutdown_.get_token(), timeout,
                              [&] { return flights_ <= target; });
        --paceWaiters_;
    }
    std::atomic_uint64_t flights_ = 0;
    struct Picture {
        id<MTLCommandBuffer> command;
        Planes planes;
        uint64_t frame, draws, uploads, number;
    };
    bool inspectHiddenFrame(uint64_t frame) const {
        return (inspectWork_ && host_.diagnostic()) || (graph_ && graph_->wantsFrame(frame));
    }
    bool tryPresent(const Picture& picture) {
        if (presenter_->closed() || shutdown_.stop_requested() || removed_) {
            return true;
        }
        if (flights_ >= 48) {
            return false;
        }

        id<CAMetalDrawable> drawable = nil;
        bool inspectHidden = inspectHiddenFrame(picture.frame);
        auto state = presenter_->acquire(picture.planes.front(), drawable, inspectHidden);
        if (state == PresentPlanes::Result::waiting) {
            return false;
        }
        if (state == PresentPlanes::Result::failed) {
            if (graph_) {
                graph_->present(picture.frame, picture.number, picture.command, picture.planes, 0,
                                "drawable acquisition failed");
            }
            removed_ = true;
            return true;
        }
        if (state == PresentPlanes::Result::hidden) {
            if (!inspectHidden) {
                if (graph_) {
                    graph_->present(picture.frame, picture.number, picture.command, picture.planes,
                                    0, "hidden", true);
                }
                return true;
            }
            // Occlusion should suppress window display, not the diagnostic render.
            std::fprintf(stderr, "Metal hidden frame=%llu; inspecting offscreen\n", picture.frame);
        }
        return commitPicture(picture, drawable, state == PresentPlanes::Result::hidden);
    }
    bool commitPicture(const Picture& picture, id<CAMetalDrawable> drawable, bool offscreenOnly) {
        auto& [command, planes, frame, draws, uploads, number] = picture;
        std::shared_ptr<Interval> first;
        if (events_ && initial_.exchange(false)) {
            first = std::make_shared<Interval>(events_.get(), Stage::firstFrame, frame);
        }
        Interval presentation(events_.get(), Stage::presentation, frame);
        if (!presenter_->composeReady(command, planes, drawable, events_.get(), frame,
                                      offscreenOnly)) {
            if (graph_) {
                graph_->present(frame, number, command, planes, 0, "composition failed");
            }
            removed_ = true;
            return true;
        }
        inspectPlanes(command, planes, frame, draws);
        auto seq = ++command_;
        if (graph_) {
            graph_->present(frame, number, command, planes, seq, nullptr, false,
                            graph_->wantsFrame(frame) ? presenter_->offscreen() : nil);
        }
        if (events_) {
            trackCompletion(events_, command, drawable, frame, traceCallbacks_, seq);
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

        MetalQueue::onRetire(command, ^(id<MTLCommandBuffer> work) {
            if (!work || work.status != MTLCommandBufferStatusCompleted) {
                commandFailed(work);
            }
            if (first) {
                first->end();
            }
            retireFlight();
            dispatch_group_leave(group);
        });
        MetalQueue::commit(command);
        composed_.fetch_add(1, std::memory_order_relaxed);
        shaderPresent(true);
        return true;
    }
    uint32_t presentPlanes(Object* queue, uint32_t count, const Plane* plane) {
        if (presenter_->closed()) {
            host_.requestExit(0);
            return removed;
        }
        static const uint64_t delay = []() -> uint64_t {
            auto text = std::getenv("MARTINI_PRESENT_DELAY_MS");
            if (!text) {
                return 0;
            }
            uint64_t value = 0;
            auto end = text + std::strlen(text);
            auto [p, ec] = std::from_chars(text, end, value);
            return p == end && ec == std::errc{} ? value : 0;
        }();
        if (delay) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }
        presenter_->requested(now());
        auto number = presents_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (presenter_->collecting) {
            const auto mesh = recorded_.mesh.load(std::memory_order_relaxed);
            if (mesh > previousMeshCount_.exchange(mesh)) {
                ++presenter_->meshFrames;
            }
        }
        inspectWork(number);
        auto [planes, frame] = presentSources(count, plane);
        if (planes.empty()) {
            return 0;
        }
        auto owner = keep(queue);
        if (!owner) {
            return invalid;
        }
        auto queued =
            jobs_.send(SubmitJobs::Kind::present, [this, owner = std::move(owner),
                                                   sources = std::move(planes), frame, number] {
                submitPresent(owner, sources, frame, number);
                static const auto target = frameTarget();
                paceFlights(target, std::chrono::milliseconds(2000));
            });
        return !queued || removed_ ? removed : 0;
    }
    void submitPresent(const std::shared_ptr<Object>& owner, const PlaneKeys& keys, uint64_t frame,
                       uint64_t number) {
        std::vector<Segment> pieces(1);
        pieces.front().encode = [this, owner, keys, frame, number](WaitPoints waits) {
            return preparePresent(owner.get(), keys, frame, number, waits);
        };
        dependencies_.schedule(jobs_, ensureQueue(owner.get()), std::move(pieces),
                               owner->data().unmadeQueue);
    }
    std::shared_ptr<Object> presentOwner(const std::shared_ptr<Object>& obj) {
        auto& data = obj->data();
        if (!data.address || (data.resource.flags & 3)) {
            return obj;
        }
        // Presentation must follow the same write as a copy from this alias.
        // Do not infer new links from an address that may already be recycled.
        std::scoped_lock guard(textureOwnerLock_);
        TextureLayout layout{};
        if (!data.alias.owner.expired() && textureLayout(data.resource, layout)) {
            auto mapping = mappingList();
            auto origin = poolOrigin(mapping->ranges, data.address, layout.size);
            if (auto owner = previousOwner(data, origin, layout.size, mapping->ranges)) {
                return owner;
            }
        }
        return obj;
    }
    Planes backedPlanes(const PlaneKeys& keys, std::shared_ptr<Object>& first) {
        // Presentation names resources, not the texture they contained when the guest called.
        // A preceding draw on the submit worker can create or replace the backing.
        Planes planes;
        planes.reserve(keys.size());
        // An untouched plane has no host backing. It must not hide a later
        // rendered plane, or become the target of that plane's diagnostics.
        for (auto& key : keys) {
            auto obj = presentOwner(key);
            std::scoped_lock guard(obj->data().lock);
            if (auto current = obj->data().texture) {
                if (planes.empty()) {
                    first = obj;
                }
                planes.push_back(current);
            }
        }
        return planes;
    }
    Encoded preparePresent(Object* queue, const PlaneKeys& keys, uint64_t frame, uint64_t number,
                           WaitPoints waits) {
        forgetSpace(true);
        drainViews();
        std::shared_ptr<Object> first;
        auto planes = backedPlanes(keys, first);
        if (planes.empty() && inspectWork_ && host_.diagnostic()) {
            std::fprintf(stderr, "Metal no backed planes frame=%llu\n", frame);
        }
        if (planes.empty()) {
            if (graph_) {
                graph_->present(frame, number, nil, planes, 0, "no backed planes");
            }
            return {};
        }
        std::scoped_lock lock(queue->data().lock);
        auto metal = ensureQueue(queue);
        auto command = [metal commandBuffer];
        if (!command) {
            if (graph_) {
                graph_->present(frame, number, nil, planes, 0, "command allocation");
            }
            removed_ = true;
            return {};
        }
        waitBefore(command, waits);
        auto draws = draws_.exchange(0, std::memory_order_relaxed);
        host_.observeStreamingFrame(draws);
        presentPasses(command, first);
        dumpTargets(command, first, frame);
        presentFlow(command, frame);
        if (writers_) {
            writers_->finish();
        }
        Picture picture{
            command, std::move(planes), frame, draws, events_ ? events_->takeUploads() : 0, number};
        return {.present = [this, work = std::move(picture)] { return tryPresent(work); }};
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
    static GraphicsDevice& forHost(Host& host) {
        return *host.graphics_;
    }
    void prepareGraphics() {
        openMetal();
        if (!metal_ || !filter_ || !detileState() || !comparisonState() || !byteTransferState() ||
            !presenter_->prepare(metal_, events_.get())) {
            throw std::runtime_error("Metal preparation failed");
        }
        compiler_.prepare(shaders_, presenter_->preparing, presenter_->pipelineCount,
                          presenter_->collecting);
    }
    bool pipelinesReady() {
        return compiler_.ready();
    }
    std::array<uint64_t, 3> drawn() const {
        return {presents_.load(std::memory_order_relaxed),
                recorded_.draws.load(std::memory_order_relaxed),
                composed_.load(std::memory_order_relaxed)};
    }
    void setDisplay(std::shared_ptr<PresentPlanes> presenter) {
        presenter_ = std::move(presenter);
    }
    void inputBoundary(bool start) {
        auto frame = frame_.load();
        if (start && graph_) {
            graph_->routeStarted(frame);
        }
        if (events_) {
            events_->push({start ? Event::routeStart : Event::routeEnd, frame, now()});
        }
    }
    void setTelemetry(std::shared_ptr<Events> events) {
        events_ = std::move(events);
    }
    void diagnosticReadback() {
        // A final blit on a failed device can block in the driver even on a
        // fresh queue. Only a normally drained frame is usable evidence.
        if (removed_) {
            return;
        }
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
        jobs_.finish();
        // No more encoders can discover variants. Release the recording lock
        // before waiting for GPU retirement, which can run to the watchdog.
        compiler_.finish();
        bool drained = dependencies_.finish();
        dispatch_group_wait(callbacks_, DISPATCH_TIME_FOREVER);
        dispatch_group_wait(traceCallbacks_, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC));
        graph_.reset();
        if (drained) {
            diagnosticReadback();
        }
    }
};
// Observe one opaque geometry and one instance of its BLAS at the builder
// imports. This is a recording-time snapshot, not a reconstruction of list
// execution order. It never publishes an incomplete scene to a game shader.
struct GraphicsDevice::RayProbe {
    struct Hook {
        uint64_t address = 0, target = 0;
    } build, rehydrate, copy;
    struct Description {
        uint64_t dest;
        uint32_t type, flags, count, layout;
        uint64_t data;
    };
    struct Placement {
        std::array<float, 12> transform;
        uint32_t idMask, contributionFlags;
        uint64_t leaf;
    };
    struct Sample {
        MetalBackend::Triangle triangle;
        uint32_t geometry, primitive;
        MetalBackend::GeometryInput input;
        uint32_t triangleCount() const {
            return (input.indexFormat ? input.indexCount : input.vertexCount) / 3;
        }
    };
    std::mutex lock;
    std::unordered_map<uint64_t, Sample> samples;
    unsigned batches = 0, tops = 0, bottoms = 0;
    bool stopped = false;

    void stop() {
        for (auto hook : {build, rehydrate, copy}) {
            if (hook.address) {
                guest_release(hook.address, 64, hook.target);
            }
        }
        stopped = true;
        std::fprintf(stderr, "Metal RT probe: batches=%u BLAS=%u TLAS=%u samples=%zu\n", batches,
                     bottoms, tops, samples.size());
        samples.clear();
    }
    using Point = simd_float3;
    using Face = std::array<Point, 3>;
    struct Case {
        MetalBackend::Ray ray;
        Point origin, direction;
        float distance = 2;
        uint32_t primitive = UINT32_MAX;
        bool aim(const Face& face) {
            auto [a, b, c] = face;
            auto normal = simd_cross(b - a, c - a);
            auto length = simd_length(normal);
            if (!std::isfinite(length) || length < 0.001f) {
                return false;
            }
            direction = normal / length;
            origin = (a + b + c) / 3.0f - direction;
            return true;
        }
        // Independent, two-sided Möller–Trumbore reference. Other triangles
        // in the geometry may lie between the origin and the aimed-at one.
        void consider(const Face& face, uint32_t index) {
            auto [a, b, c] = face;
            auto e = b - a, f = c - a;
            auto p = simd_cross(direction, f);
            auto det = simd_dot(e, p);
            if (std::abs(det) < 1e-10f) {
                return;
            }
            auto q = simd_cross(origin - a, e);
            auto u = simd_dot(origin - a, p) / det;
            auto v = simd_dot(direction, q) / det;
            auto t = simd_dot(f, q) / det;
            if (u >= 0 && v >= 0 && u + v <= 1 && t >= 0 && t < distance) {
                distance = t;
                primitive = index;
            }
        }
        bool matches(const MetalBackend::Hit& hit, const MetalBackend::Instance& instance) const {
            return std::abs(hit.distance - distance) <= 0.01f && hit.instance == 0 &&
                   hit.geometry == 0 && hit.primitive == primitive && hit.user == instance.id &&
                   hit.contribution == instance.contribution;
        }
    };
    static Face transformed(const MetalBackend::Triangle& tri, const Placement& instance) {
        Face result;
        for (unsigned i = 0; i < 3; ++i) {
            auto [x, y, z] = tri[i];
            for (unsigned j = 0; j < 3; ++j) {
                auto* row = instance.transform.data() + j * 4;
                result[i][j] = row[0] * x + row[1] * y + row[2] * z + row[3];
            }
        }
        return result;
    }
    static std::vector<MetalBackend::Triangle> range(GraphicsDevice& device, const Sample& sample) {
        // The title can reuse a mapping between the two recorded calls.
        // Never mix the earlier sampled triangle with a changed buffer.
        auto& input = sample.input;
        auto count = sample.triangleCount();
        if (count > 8192) {
            return {};
        }
        auto read = [&](uint64_t at, std::span<uint8_t> bytes) {
            return device.readViewBytes(at, bytes);
        };
        std::vector<MetalBackend::Triangle> triangles(count);
        for (unsigned i = 0; i < count; ++i) {
            if (!input.triangle(read, i, triangles[i])) {
                return {};
            }
        }
        if (sample.primitive >= count || triangles[sample.primitive] != sample.triangle) {
            return {};
        }
        return triangles;
    }
    static std::vector<Case> reference(MetalBackend::Geometry geometry,
                                       const Placement& placement) {
        std::vector<Case> cases;
        for (size_t i = 0; i < geometry.size() && cases.size() < 8;
             i += std::max<size_t>(1, geometry.size() / 8)) {
            Case check{};
            if (!check.aim(transformed(geometry[i], placement))) {
                continue;
            }
            for (unsigned j = 0; j < geometry.size(); ++j) {
                check.consider(transformed(geometry[j], placement), j);
            }
            if (check.primitive != UINT32_MAX) {
                auto o = check.origin, d = check.direction;
                check.ray = {{o.x, o.y, o.z}, 0, {d.x, d.y, d.z}, 2, placement.idMask >> 24};
                cases.push_back(check);
            }
        }
        return cases;
    }
    static void run(GraphicsDevice& device, uint64_t address, const Sample& sample,
                    const Placement& placement) {
        @autoreleasepool {
            MetalBackend::Instance instance{placement.transform, placement.idMask & 0xffffff,
                                            placement.idMask >> 24,
                                            placement.contributionFlags & 0xffffff};
            auto triangles = range(device, sample);
            std::fprintf(stderr, "Metal RT probe: %s triangles=%zu\n",
                         triangles.empty() ? "single-triangle fallback" : "full geometry",
                         std::max<size_t>(1, triangles.size()));
            if (triangles.empty()) {
                triangles.push_back(sample.triangle);
            }
            auto checks = reference(triangles, placement);
            if (checks.empty()) {
                std::fprintf(stderr, "Metal RT probe: no CPU reference hits\n");
                return;
            }
            std::vector<MetalBackend::Ray> rays;
            for (const auto& test : checks) {
                rays.push_back(test.ray);
            }
            rays.push_back(checks.front().ray);
            rays.back().mask = 0;
            auto& backend = device.backend_;
            auto queue = [device.metal_ newCommandQueue];
            auto command = [queue commandBuffer];
            MetalBackend::Geometry geometry{triangles};
            auto top = backend.buildTriangles(command, address, {&geometry, 1}, {&instance, 1});
            auto output = backend.traceRays(command, top, rays);
            if (!output) {
                std::fprintf(stderr, "Metal RT probe: could not encode guest sample\n");
                return;
            }
            [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "Metal RT probe: command failed\n");
                    return;
                }
                const auto* hits = static_cast<const MetalBackend::Hit*>(output.contents);
                auto& hit = hits[0];
                unsigned matched = 0;
                for (unsigned i = 0; i < checks.size(); ++i) {
                    matched += checks[i].matches(hits[i], instance);
                }
                auto masked = hits[checks.size()].distance;
                bool ok = matched == checks.size() && masked == -1;
                std::fprintf(stderr,
                             "Metal RT probe: %s guest CPU reference=%u/%zu t=%.6f cpu_t=%.6f "
                             "user=%u expected=%u contribution=%u masked_t=%.1f\n",
                             ok ? "matched" : "mismatch", matched, checks.size(), hit.distance,
                             checks.front().distance, hit.user, instance.id, hit.contribution,
                             masked);
            }];
            [command commit];
        }
    }
    void bottom(GraphicsDevice& device, const Description& desc) {
        ++bottoms;
        if (samples.size() >= 512) {
            return;
        }
        auto read = [&](uint64_t at, std::span<uint8_t> bytes) {
            return device.readViewBytes(at, bytes);
        };
        for (unsigned i = 0; i < std::min(desc.count, 8u); ++i) {
            MetalBackend::GeometryInput input{};
            if (!device.readDescriptor(desc.data + sizeof(input) * i, input) ||
                !(input.flags & 1)) {
                continue;
            }
            MetalBackend::Triangle triangle;
            for (unsigned j = 0; j < 4; ++j) {
                if (input.triangle(read, j, triangle)) {
                    samples.emplace(desc.dest, Sample{triangle, i, j, input});
                    return;
                }
            }
        }
    }
    const Placement* selectInstance(std::span<const Placement> list) const {
        const Placement* fallback = nullptr;
        for (const auto& instance : list) {
            if (!(instance.idMask >> 24) || (instance.contributionFlags & 0x08000000)) {
                continue;
            }
            auto entry = samples.find(instance.leaf);
            Case test{};
            if (entry == samples.end() ||
                !test.aim(transformed(entry->second.triangle, instance))) {
                continue;
            }
            auto count = entry->second.triangleCount();
            if (count >= 64 && count <= 8192) {
                return &instance;
            }
            if (!fallback) {
                fallback = &instance;
            }
        }
        return fallback;
    }
    void top(GraphicsDevice& device, const Description& desc) {
        ++tops;
        if (samples.empty() || !desc.count || desc.count > (1u << 20)) {
            return;
        }
        std::vector<Placement> list(std::min(desc.count, 65536u));
        auto bytes =
            std::span(reinterpret_cast<uint8_t*>(list.data()), list.size() * sizeof(Placement));
        if (desc.data > UINT64_MAX - bytes.size() || !device.readViewBytes(desc.data, bytes)) {
            return;
        }
        if (const auto* instance = selectInstance(list)) {
            auto sample = samples.at(instance->leaf);
            stop();
            std::fprintf(stderr,
                         "Metal RT probe: source geometry=%u primitive=%u formats=%u/%u mask=%u\n",
                         sample.geometry, sample.primitive, sample.input.indexFormat,
                         sample.input.vertexFormat, instance->idMask >> 24);
            run(device, desc.dest, sample, *instance);
        }
    }
    void replacement(GraphicsDevice& device, const Description& desc) {
        // A TLAS or an unsupported geometry can reuse a previous BLAS address.
        // Never compare a ray against the old geometry after a rebuild.
        samples.erase(desc.dest);
        if (desc.layout || !desc.data || desc.data > UINT64_MAX - 8 * 56) {
            return;
        }
        if (desc.type == 0) {
            top(device, desc);
        } else if (desc.type == 1) {
            bottom(device, desc);
        }
    }
    void observe(uint32_t count, uint64_t descriptions, unsigned stride) {
        static_assert(sizeof(Description) == 32 && sizeof(Placement) == 64);
        std::scoped_lock guard(lock);
        if (stopped || !descriptions || count > 4096 ||
            descriptions > UINT64_MAX - count * stride) {
            return;
        }
        auto& device = current();
        for (unsigned i = 0; !stopped && i < count; ++i) {
            Description desc{};
            if (device.readDescriptor(descriptions + i * stride, desc) && desc.dest) {
                replacement(device, desc);
            }
        }
        if (!stopped && (++batches >= 2048 || tops >= 32)) {
            std::fprintf(stderr, "Metal RT probe: no matching opaque instance\n");
            stop();
        }
    }
    static void buildCall(uint64_t self, uint64_t list, uint64_t count, uint64_t descs) {
        auto& probe = *current().rayProbe_;
        if (current().host_.invokeAddress(probe.build.target,
                                          std::array{self, list, count, descs})) {
            probe.observe(uint32_t(count), descs, 80);
        }
    }
    static uint32_t rehydrateCall(uint64_t self, uint64_t list, uint64_t count, uint64_t descs,
                                  uint64_t cpu) {
        auto& probe = *current().rayProbe_;
        auto result = current().host_.invokeAddress(probe.rehydrate.target,
                                                    std::array{self, list, count, descs, cpu});
        if (!result) {
            return fail;
        }
        if (int32_t(result->r[0]) >= 0) {
            probe.observe(uint32_t(count), descs, 48);
        }
        return uint32_t(result->r[0]);
    }
    static void copyCall(uint64_t self, uint64_t list, uint64_t dest, uint64_t src, uint64_t mode) {
        auto& probe = *current().rayProbe_;
        if (current().host_.invokeAddress(probe.copy.target,
                                          std::array{self, list, dest, src, mode})) {
            std::scoped_lock guard(probe.lock);
            auto it = probe.samples.find(src);
            if (it != probe.samples.end() && probe.samples.size() < 1024) {
                auto copy = it->second;
                probe.samples[dest] = copy;
            } else {
                probe.samples.erase(dest);
            }
        }
    }
};
void installRayProbe(Host& host, const Image& image) {
    if (!ProbeRound::enabled("MARTINI_RT_PROBE")) {
        return;
    }
    auto& device = GraphicsDevice::forHost(host);
    auto dll = host.module("XboxBvhBuilder.dll");
    using Probe = GraphicsDevice::RayProbe;
    auto probe = std::make_shared<Probe>();
    for (const auto& item : image.imports) {
        if (!dll || host.module(item.module) != dll) {
            continue;
        }
        uint64_t address = host.address(item.slot);
        uint64_t target = guest_acquire(address, 64);
        if (!target || host.containingModule(target) != dll) {
            continue;
        }
        // A different overload can have a different guest calling convention.
        // Match all argument types before installing any of the three observers.
        constexpr std::string_view build =
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12"
            "GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_"
            "BATCHED_DESC2@@@Z";
        constexpr std::string_view rehydrate =
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12"
            "GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@"
            "Z";
        constexpr std::string_view copy =
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@"
            "QEAAXPEAUID3D12GraphicsCommandList"
            "4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
        if (item.name == build) {
            probe->build = {address, target};
        } else if (item.name == rehydrate) {
            probe->rehydrate = {address, target};
        } else if (item.name == copy) {
            probe->copy = {address, target};
        }
    }
    if (!probe->build.target || !probe->rehydrate.target || !probe->copy.target) {
        std::fprintf(stderr, "Metal RT probe: missing builder imports\n");
        return;
    }
    device.rayProbe_ = probe;
    guest_release(probe->build.address, 64, host.method("iiii>v", Probe::buildCall));
    guest_release(probe->rehydrate.address, 64, host.method("iiiii>w", Probe::rehydrateCall));
    guest_release(probe->copy.address, 64, host.method("iiiii>v", Probe::copyCall));
    std::fprintf(stderr, "Metal RT probe: observing XboxBvhBuilder calls\n");
}
void prepareGraphics(Host& host) {
    GraphicsDevice::forHost(host).prepareGraphics();
}
bool pipelinesReady(Host& host) {
    return GraphicsDevice::forHost(host).pipelinesReady();
}
std::array<uint64_t, 3> Host::drawn() const {
    return graphics_->drawn();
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
