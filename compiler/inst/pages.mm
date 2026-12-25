#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
// Model the read side of WinMac memory_page + memory_entry. Reorder the
// second level by virtual page rather than physical block. On a miss retain
// the original block number for the host's missing-page bit, including L1=0.
constexpr char source[] = R"(
#include <metal_stdlib>
using namespace metal;
inline uint2 decode(uint code,device const uint2* exceptions){
    uint index=code&65535u;
    if(index==65535u)return exceptions[code>>16];
    return index==0?uint2(NULL_ID,0):uint2(BIAS+2*(index-1),code&0xffff0000u);
}
kernel void expand(device const uint* codes [[buffer(0)]],device const uint2* exceptions [[buffer(1)]],device uint2* output [[buffer(2)]],uint i [[thread_position_in_grid]]){
    output[i]=decode(codes[i],exceptions);
}
kernel void walk(device const uint* l1 [[buffer(0)]],device const uint2* blocks [[buffer(1)]],
                 device const uint2* linear [[buffer(2)]],device const uint2* addresses [[buffer(3)]],
                 device uint4* out [[buffer(4)]], device const uint* compact [[buffer(5)]],
                 device const uint *codes [[buffer(6)]],device const uint2 *exceptions [[buffer(7)]],
                 uint tid [[thread_position_in_grid]], uint stride [[threads_per_grid]]) {
#if PERSISTENT
    // Each residue class is owned by just one thread. Never assume that
    // Metal's recommended grid divides the logical work count.
    for (uint i = tid; i < LANES; i += stride) {
#else
    uint i = tid;
#endif
    uint2 addr=addresses[i];
    uint sum=0,marks=0;
    for(uint step=0;step<12;++step){
        bool valid=addr.y<256;
        uint region=valid ? ((addr.y<<4)|(addr.x>>28)) : 0;
        uint page=(addr.x>>16)&4095u;
        uint2 entry;
        if(valid && region<WINDOW){
#if PACKED
            uint pair=compact[(region<<12)|page];
            entry=uint2(pair&65535u,pair&0xffff0000u);
#else
            entry=linear[(region<<12)|page];
#endif
        }else{
            uint block=valid?l1[region]:0;
#if PACKED == 3
            uint code=codes[(block<<12)|page];
            // Low 16 bits = 1-based pair relative to the heap bias.
            // Zero is the null entry; 65535 is an exact exception.
            entry=decode(code,exceptions);
#elif PACKED == 2
            uint pair=compact[(block<<12)|page];
            entry=uint2(pair&65535u,pair&0xffff0000u);
#else
            entry=blocks[(block<<12)|page];
#endif
        }
        if(entry.x==NULL_ID){
            uint block=valid?l1[region]:0;
            marks+=block ? ((block<<12)|page) : region;
        }
        sum+=addr.x-entry.y;
        // Force dependent accesses, like chasing pointers. This recurrence
        // is synthetic, not a reconstruction of a game's address trace.
        addr.x+=entry.y;
        addr.y=(addr.y+entry.x)&HIGH_MASK;
    }
    out[i]=uint4(addr,sum,marks);
#if PERSISTENT
    }
#endif
})";
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
struct Pair {
    uint32_t x, y;
};
constexpr unsigned regions = 4096, pages = 4096, window = 64, lanes = 1 << 17;
// Exact only if every view fits 16 bits and every base is 64 KiB aligned.
// A real snapshot with any unrepresentable pair must retain the original table.
bool pack(Pair entry, uint32_t &out) {
    if (entry.x > 65535 || (entry.y & 65535))
        return false;
    out = entry.x | entry.y;
    return true;
}
// Pairs allocated beyond the dynamic heap often occupy a dense range.
// A dynamic slot, unaligned start or unrelated pair needs both full words.
// Never truncate; exceeding the exception pool rejects the entire snapshot.
constexpr unsigned bias = 0x180000, nullView = 0x170003;
// A slot is owned by exactly one exceptional entry. Recycle the old slots
// for the entire dirty interval before encoding it, so even a full pool
// allows an exception to move earlier in the interval. Only update between
// submissions after the last GPU reader completes. Failure invalidates the
// candidate; the original two-word table remains the authoritative fallback.
struct Snapshot {
    unsigned *codes;
    Pair *exceptions;
    unsigned allocated = 0;
    std::vector<uint16_t> recycled{};
    std::array<std::vector<uint16_t>, 513> owned{};
    bool valid = true;
    unsigned live() const { return allocated - recycled.size(); }
    bool update(const Pair *entries, unsigned first, unsigned end) {
        if (!valid || first > end || end > 513 * pages || first % pages || end % pages) {
            valid = false;
            return false;
        }
        for (auto b = first / pages; b < end / pages; ++b) {
            recycled.insert(recycled.end(), owned[b].begin(), owned[b].end());
            owned[b].clear();
        }
        for (auto i = first; i < end; ++i) {
            auto p = entries[i];
            auto delta = p.x - bias;
            if (p.x == nullView && p.y == 0)
                codes[i] = 0;
            else if (delta < 2 * 65534 && !(delta & 1) && !(p.y & 65535))
                codes[i] = p.y | (delta / 2 + 1);
            else {
                unsigned slot;
                if (!recycled.empty()) {
                    slot = recycled.back();
                    recycled.pop_back();
                } else if (allocated < 65536)
                    slot = allocated++;
                else {
                    valid = false;
                    return false;
                }
                owned[i / pages].push_back(slot);
                codes[i] = 65535 | (slot << 16);
                exceptions[slot] = p;
            }
        }
        return true;
    }
};
void checkPool() {
    constexpr unsigned end = 65536 + pages;
    std::vector<unsigned> codes(end);
    std::vector<Pair> entries(end, Pair{1, 1}), exceptions(65536);
    Snapshot s{codes.data(), exceptions.data()};
    if (!s.update(entries.data(), pages, end) || s.live() != 65536 || codes.back() != UINT32_MAX)
        throw std::runtime_error("last escape slot rejected");
    entries.back() = {nullView, 0};
    std::fill_n(entries.begin(), pages, Pair{nullView, 0});
    entries.front() = {123, 123};
    if (!s.update(entries.data(), 0, end) || s.live() != 65536 || codes.back() ||
        exceptions[codes.front() >> 16].x != 123)
        throw std::runtime_error("escape move at capacity failed");
    entries.back() = {1, 1};
    if (s.update(entries.data(), 65536, end) || s.valid || s.update(entries.data(), 0, pages))
        throw std::runtime_error("escape overflow accepted");
}
void compare(id<MTLDevice> d, unsigned samples, bool wide = false) {
    auto queue = [d newCommandQueue];
    if (!queue)
        throw std::runtime_error("no queue");
    auto alloc = [&](size_t size) {
        auto b = [d newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("page allocation failed");
        return b;
    };
    auto l1 = alloc(regions * 4), blocks = alloc(513 * pages * 8),
         linear = alloc(wide ? blocks.length : regions * pages * 8);
    auto packed = alloc(window * pages * 4), nativePacked = alloc(513 * pages * 4);
    auto codes = alloc(513 * pages * 4), exceptions = alloc(65536 * 8);
    auto addresses = alloc(lanes * 8), output = alloc(lanes * 16);
    auto *map = static_cast<uint32_t *>(l1.contents);
    auto *entries = static_cast<Pair *>(blocks.contents);
    auto *inputs = static_cast<Pair *>(addresses.contents);
    if (!map || !entries || !inputs)
        throw std::runtime_error("missing CPU mapping for page buffers");
    std::mt19937 rng(173);
    for (unsigned i = 0; i < regions; ++i)
        map[i] = i < 512 && i % 101 ? (i * 37 % 512) + 1 : 0;
    for (unsigned i = 0; i < 513 * pages; ++i) {
        entries[i] = i < pages || i % 97 == 0
                         ? Pair{0, 0}
                         : Pair{unsigned(rng() & 0xffu) + 1, unsigned(rng() & 0xffff0000u)};
    }
    if (wide) {
        for (unsigned i = 0; i < 513 * pages; ++i) {
            auto &p = entries[i];
            if (!p.x)
                p = {nullView, 0};
            else if (i % 101 == 0)
                p = {unsigned(rng()), unsigned(rng() | 1)};
            else
                p.x = bias + 2 * p.x;
        }
        entries[pages] = {bias, 0};
        entries[pages + 1] = {bias + 2 * 65533, 0xffff0000};
        entries[pages + 2] = {bias + 2 * 65534, 0};
        entries[pages + 3] = {UINT32_MAX, UINT32_MAX};
        Snapshot snapshot{static_cast<unsigned *>(codes.contents), static_cast<Pair *>(exceptions.contents)};
        auto start = std::chrono::steady_clock::now();
        if (!snapshot.update(entries, 0, 513 * pages))
            throw std::runtime_error("snapshot fallback");
        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        printf("Wide views: %u exact escapes; full CPU rebuild %.2f ms; two-level vs biased+escapes (us)\n",
               snapshot.live(), ms);
        // Exercise more exception allocations than the pool can hold without
        // reuse, alternating aligned, null, and unaligned views across blocks.
        std::vector<double> cost;
        for (unsigned batch = 0; batch < 501; ++batch) {
            unsigned first = pages * (1 + (batch * 11) % 500);
            entries[first + 7] = {0x170005, 0x10001 + batch};
            entries[first + pages + 7] = {nullView, 0};
            entries[first + 2 * pages + 7] = {bias, 0};
            auto begin = std::chrono::steady_clock::now();
            if (!snapshot.update(entries, first, first + 8 * pages))
                throw std::runtime_error("dirty snapshot fallback");
            cost.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
        }
        std::sort(cost.begin(), cost.end());
        printf("8 changed blocks: %.2f us CPU median over %zu updates; %u live, %u/65536 slots allocated\n",
               cost[cost.size() / 2], cost.size(), snapshot.live(), snapshot.allocated);
    } else {
        // Build immutable snapshots once. Updating this mirror is not timed.
        for (unsigned i = 0; i < regions; ++i)
            memcpy(static_cast<Pair *>(linear.contents) + i * pages, entries + map[i] * pages, pages * 8);
        unsigned sentinel = 0;
        if (pack({65536, 0}, sentinel) || pack({0, 1}, sentinel))
            throw std::runtime_error("lossy entry accepted");
        for (unsigned i = 0; i < window * pages; ++i) {
            if (!pack(static_cast<Pair *>(linear.contents)[i], static_cast<uint32_t *>(packed.contents)[i]))
                throw std::runtime_error("unrepresentable window");
        }
        for (unsigned i = 0; i < 513 * pages; ++i) {
            if (!pack(entries[i], static_cast<uint32_t *>(nativePacked.contents)[i]))
                throw std::runtime_error("unrepresentable block");
        }
    }
    unsigned nullID = wide ? nullView : 0;
    unsigned variants = wide ? 2 : 5;
    std::vector<std::array<unsigned, 4>> expected(lanes);
    for (unsigned highMask : {0u, 3u, 15u, 31u, 255u}) {
        for (unsigned i = 0; i < lanes; ++i) {
            Pair addr{unsigned(rng()), unsigned(rng() & highMask)};
            if (i % 257 == 0)
                addr.y = 256;
            inputs[i] = addr;
            unsigned sum = 0, marks = 0;
            for (unsigned step = 0; step < 12; ++step) {
                auto region = addr.y < 256 ? (addr.y << 4 | addr.x >> 28) : 0;
                auto block = addr.y < 256 ? map[region] : 0;
                auto index = block * pages + (addr.x >> 16) % pages;
                auto [view, start] = entries[index];
                if (view == nullID)
                    marks += block ? index : region;
                sum += addr.x - start;
                addr.x += start;
                addr.y = (addr.y + view) & highMask;
            }
            expected[i] = {addr.x, addr.y, sum, marks};
        }
        struct Launch {
            Pipeline pipeline;
            unsigned threads = 32, groups = lanes / 32;
        };
        std::vector<Launch> launches(variants);
        unsigned width[] = {0, window, regions, window, 0};
        for (unsigned k = 0; k < variants; ++k) {
            NSError *err = nil;
            NSString *src =
                [NSString stringWithFormat:@"#define HIGH_MASK %uu\n#define WINDOW %uu\n#define PACKED "
                                           @"%u\n#define BIAS %uu\n#define NULL_ID %uu\n%s",
                                           highMask, wide ? 0 : width[k], wide ? k * 3 : (k >= 3 ? k - 2 : 0),
                                           bias, nullID, source];
            auto lib = [d newLibraryWithSource:src options:nil error:&err];
            if (!lib)
                throw std::runtime_error(err.localizedDescription.UTF8String);
            if (wide && highMask == 0 && k == 1) {
                auto expand = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"expand"]
                                                               error:&err];
                if (!expand)
                    throw std::runtime_error(err.localizedDescription.UTF8String);
                auto cb = [queue commandBuffer];
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:expand];
                [e setBuffer:codes offset:0 atIndex:0];
                [e setBuffer:exceptions offset:0 atIndex:1];
                [e setBuffer:linear offset:0 atIndex:2];
                [e dispatchThreads:MTLSizeMake(513 * pages, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted ||
                    memcmp(linear.contents, blocks.contents, blocks.length))
                    throw std::runtime_error("GPU snapshot roundtrip mismatch");
            }
            launches[k].pipeline = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"walk"]
                                                                    error:&err];
            if (!launches[k].pipeline)
                throw std::runtime_error(err.localizedDescription.UTF8String);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
            if (@available(macOS 27.0, *)) {
                if (!wide || k != 1)
                    continue;
                auto text =
                    [NSString stringWithFormat:@"#define PERSISTENT 1\n#define LANES %uu\n%@", lanes, src];
                auto persistent = [d newLibraryWithSource:text options:nil error:&err];
                auto desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = [persistent newFunctionWithName:@"walk"];
                if (!desc.computeFunction)
                    continue;
                desc.optimizeForPersistentKernel = YES;
                auto tuned = [d newComputePipelineStateWithDescriptor:desc
                                                              options:MTLPipelineOptionNone
                                                           reflection:nil
                                                                error:&err];
                if (!tuned)
                    continue;
                for (unsigned threads : {32u, 128u, 256u, 512u}) {
                    if (threads > tuned.maxTotalThreadsPerThreadgroup ||
                        threads > launches[1].pipeline.maxTotalThreadsPerThreadgroup)
                        continue;
                    auto groups = [tuned
                        recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(threads,
                                                                                                     1, 1)];
                    if (!groups || groups > (UINT32_MAX - lanes) / threads)
                        continue;
                    // Pair with ordinary dispatch at the same group size.
                    launches.push_back({launches[1].pipeline, threads, lanes / threads});
                    launches.push_back({tuned, threads, unsigned(groups)});
                }
            }
#endif
        }
        auto run = [&](unsigned k) {
            @autoreleasepool {
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                auto &launch = launches[k];
                [enc setComputePipelineState:launch.pipeline];
                Buffer bindings[] = {
                    l1, blocks, linear, addresses, output, k == 4 ? nativePacked : packed, codes, exceptions};
                for (unsigned i = 0; i < 8; ++i)
                    [enc setBuffer:bindings[i] offset:0 atIndex:i];
                [enc dispatchThreadgroups:MTLSizeMake(launch.groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(launch.threads, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                    throw std::runtime_error("page lookup failed");
                return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
            }
        };
        unsigned count = launches.size();
        for (unsigned k = 0; k < count; ++k) {
            memset(output.contents, 0xa5, output.length);
            run(k);
            if (memcmp(expected.data(), output.contents, output.length))
                throw std::runtime_error("page output mismatch");
        }
        std::vector<std::vector<double>> times(count);
        for (unsigned i = 0; i < samples + 3; ++i)
            for (unsigned j = 0; j < count; ++j) {
                unsigned k = (i + (i % 2 ? count - 1 - j : j)) % count;
                double t = run(k);
                if (i >= 3)
                    times[k].push_back(t);
            }
        printf("%4u GiB span", 4 * (highMask + 1));
        std::vector<double> gains;
        if (wide)
            for (unsigned j = 0; j < samples; ++j)
                gains.push_back(100 * (1 - times[1][j] / times[0][j]));
        for (unsigned k = 0; k < variants; ++k) {
            auto &v = times[k];
            std::sort(v.begin(), v.end());
            printf(" %8.1f", v[samples / 2]);
        }
        if (wide) {
            std::sort(gains.begin(), gains.end());
            printf(" paired %+.1f%% [%.1f,%.1f]", gains[samples / 2], gains[(samples - 1) / 10],
                   gains[(samples - 1) * 9 / 10]);
        }
        puts("");
        for (unsigned k = variants; k < count; k += 2) {
            gains.clear();
            for (unsigned j = 0; j < samples; ++j)
                gains.push_back(100 * (1 - times[k + 1][j] / times[k][j]));
            std::sort(gains.begin(), gains.end());
            for (unsigned j : {k, k + 1})
                std::sort(times[j].begin(), times[j].end());
            printf("  compact %3u threads: ordinary %.1f us vs persistent %u groups %.1f us (%+.1f%% p10 "
                   "%+.1f%%)\n",
                   launches[k].threads, times[k][samples / 2], launches[k + 1].groups,
                   times[k + 1][samples / 2], gains[samples / 2], gains[(samples - 1) / 10]);
        }
        if (wide && count == variants)
            puts("  persistent dispatch unavailable; ordinary only");
    }
}
} // namespace
int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::runtime_error("usage: pages SAMPLES");
    unsigned samples = 0;
    std::string_view arg(argv[1]);
    auto [end, error] = std::from_chars(arg.begin(), arg.end(), samples);
    if (error != std::errc{} || end != arg.end() || samples < 3 || samples > 501)
        throw std::runtime_error("expected 3..501 samples");
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        if (!d)
            throw std::runtime_error("no Metal device");
        puts("Synthetic dependent walks (us): two-level, 2 MiB window, 128 MiB flat, packed 1 MiB window, "
             "packed two-level");
        checkPool();
        compare(d, samples);
        compare(d, samples, true);
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
