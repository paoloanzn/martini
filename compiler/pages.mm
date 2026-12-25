#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
// Model the read side of WinMac memory_page + memory_entry. Reorder the
// second level by virtual page rather than physical block. On a miss retain
// the original block number for the host's missing-page bit, including L1=0.
constexpr char source[] = R"(
#include <metal_stdlib>
using namespace metal;
kernel void walk(device const uint* l1 [[buffer(0)]],device const uint2* blocks [[buffer(1)]],
                 device const uint2* linear [[buffer(2)]],device const uint2* addresses [[buffer(3)]],
                 device uint4* out [[buffer(4)]], device const uint* compact [[buffer(5)]],uint i [[thread_position_in_grid]]) {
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
#if PACKED == 2
            uint pair=compact[(block<<12)|page];
            entry=uint2(pair&65535u,pair&0xffff0000u);
#else
            entry=blocks[(block<<12)|page];
#endif
        }
        if(entry.x==0){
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
void compare(id<MTLDevice> d, unsigned samples) {
    auto queue = [d newCommandQueue];
    if (!queue)
        throw std::runtime_error("no queue");
    auto alloc = [&](size_t size) {
        auto b = [d newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("page allocation failed");
        return b;
    };
    auto l1 = alloc(regions * 4), blocks = alloc(513 * pages * 8), linear = alloc(regions * pages * 8);
    auto packed = alloc(window * pages * 4), nativePacked = alloc(513 * pages * 4);
    auto addresses = alloc(lanes * 8), output = alloc(lanes * 16);
    auto *map = static_cast<uint32_t *>(l1.contents);
    auto *entries = static_cast<Pair *>(blocks.contents);
    auto *inputs = static_cast<Pair *>(addresses.contents);
    std::mt19937 rng(173);
    for (unsigned i = 0; i < regions; ++i)
        map[i] = i < 512 && i % 101 ? (i * 37 % 512) + 1 : 0;
    for (unsigned i = 0; i < 513 * pages; ++i) {
        entries[i] = i < pages || i % 97 == 0
                         ? Pair{0, 0}
                         : Pair{unsigned(rng() & 0xffu) + 1, unsigned(rng() & 0xffff0000u)};
    }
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
                if (!view)
                    marks += block ? index : region;
                sum += addr.x - start;
                addr.x += start;
                addr.y = (addr.y + view) & highMask;
            }
            expected[i] = {addr.x, addr.y, sum, marks};
        }
        std::array<Pipeline, 5> states;
        unsigned width[] = {0, window, regions, window, 0};
        for (unsigned k = 0; k < 5; ++k) {
            NSError *err = nil;
            NSString *src = [NSString
                stringWithFormat:@"#define HIGH_MASK %uu\n#define WINDOW %uu\n#define PACKED %d\n%s",
                                 highMask, width[k], k >= 3 ? k - 2 : 0, source];
            auto lib = [d newLibraryWithSource:src options:nil error:&err];
            if (!lib)
                throw std::runtime_error(err.localizedDescription.UTF8String);
            states[k] = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"walk"] error:&err];
            if (!states[k])
                throw std::runtime_error(err.localizedDescription.UTF8String);
        }
        auto run = [&](unsigned k) {
            @autoreleasepool {
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:states[k]];
                Buffer bindings[] = {l1, blocks, linear, addresses, output, k == 4 ? nativePacked : packed};
                for (unsigned i = 0; i < 6; ++i)
                    [enc setBuffer:bindings[i] offset:0 atIndex:i];
                [enc dispatchThreads:MTLSizeMake(lanes, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                    throw std::runtime_error("page lookup failed");
                return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
            }
        };
        for (unsigned k = 0; k < 5; ++k) {
            memset(output.contents, 0xa5, output.length);
            run(k);
            if (memcmp(expected.data(), output.contents, output.length))
                throw std::runtime_error("page output mismatch");
        }
        std::array<std::vector<double>, 5> times;
        for (unsigned i = 0; i < samples + 3; ++i)
            for (unsigned j = 0; j < 5; ++j) {
                unsigned k = (i + (i % 2 ? 4 - j : j)) % 5;
                double t = run(k);
                if (i >= 3)
                    times[k].push_back(t);
            }
        printf("%4u GiB span", 4 * (highMask + 1));
        for (auto &v : times) {
            std::sort(v.begin(), v.end());
            printf(" %8.1f", v[samples / 2]);
        }
        puts("");
    }
}
} // namespace
void pagesBenchmark(unsigned samples) {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        if (!d)
            throw std::runtime_error("no Metal device");
        puts("Synthetic dependent walks (us): two-level, 2 MiB window, 128 MiB flat, packed 1 MiB window, "
             "packed two-level");
        compare(d, samples);
    }
}
