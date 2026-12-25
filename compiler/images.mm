#include "archive.h"
#include "native.h"
#include <algorithm>
#include <random>
#include <vector>

namespace {
using Texture = id<MTLTexture>;
struct Case {
    const char *path, *sha;
    std::array<unsigned, 4> channels;
};
// CPU oracle from the original GFX10 source and destination registers.
constexpr Case cases[] = {
    {"df/dff23b06e1a65b77c622c578eea0a2ab11a30fe168b7e7e4a4ac7b2f3f9f1016.bin",
     "58456ec7a074fa2d225f77c75e45a9353308fec5660c048c739fa38038a81fb7",
     {0, 1, 0, 0}},
    {"cd/cd17bdaf45969d7f099c213deb929b19e6ab5cc564c3d77e3f76cc6dc8d727c8.bin",
     "0c251097b12775b01feee87882f572f3a3d3c9e945f641801bb15eecffdfb51a",
     {0, 0, 0, 0}},
    {"e3/e3060eb595e4972ec958ada35604a9262be0abd2a60ed9d5731eb0cf61b8964f.bin",
     "f4c8e2b60930f652c7a918428f095cf6bb1b710d8b41afcb1d7c4abfb6f0ede1",
     {0, 0, 0, 0}},
    {"b6/b6f96675c747d36abe6b1480bdd2a1ae790ace55ba7976e80efe48be29cd6592.bin",
     "9e1d929d89d7b8a1463245e134abfe1b835ef0bb8ed1a4242de0c42cd94018db",
     {0, 1, 2, 3}},
    {"dc/dc33a831d92addd1727e77cf9c2d66e802d8dcc96dc536099032e9357c3bd0dd.bin",
     "6cc7691e5c16c5c4be4d1535463d192eb661862d4abf65788cd5b2b57a9e712c",
     {0, 1, 2, 3}},
    {"89/899f64092bf8442a64dd346e32acc67ca39e74c95fa3353e6a072cc3a9327cd2.bin",
     "623977ad2eede78a274534d75da4aefffcf83d06317aafaf195e6502b302b312",
     {4, 4, 4, 4}},
    {"d1/d101b70715dbf2ce01c9081ac8a86c75ca17ee4f25e6a7f9e5b89f94b94690c1.bin",
     "3a862550c571f5988c7054dc6e5aafcf80053dbca997afb392b72e55ab4cfafa",
     {4, 4, 4, 4}},
    {"d4/d45605a5d90e5ab7937b7e4e38dff807b2d9c150e1bdc78ed65e70d75ea03dd0.bin",
     "714fd7dae3c7c172e57986d5c0fba31ab145c307605ba8004a571b8ecf1d74d5",
     {4, 4, 4, 4}},
    {"e6/e6e2cc350fd853c8b9cc981e2f94facdf0a1b238f7fa51948b84f022e8543d16.bin",
     "ab75e11d26448672ad5eb5e0cb7e671627992c08fcba523e245024f6711978d0",
     {4, 4, 4, 4}},
};
struct Pass {
    native::Kernel kernel;
    native::Compiled pipeline;
    Pass(id<MTLDevice> device, native::Kernel k) : kernel(std::move(k)) {
        if (kernel.route != native::Route::Metal || !kernel.image)
            throw std::runtime_error("unsupported image");
        pipeline = native::compileMetal(device, kernel.source);
        if (kernel.threads * kernel.rows > pipeline.state.maxTotalThreadsPerThreadgroup)
            throw std::runtime_error("group too large");
    }
    void encode(id<MTLComputeCommandEncoder> enc, Texture src, Texture dst) const {
        if (!src || !dst || src == dst || src.pixelFormat != MTLPixelFormatRGBA16Uint ||
            dst.pixelFormat != src.pixelFormat || src.width != dst.width || src.height != dst.height ||
            src.width % kernel.threads || src.height % kernel.rows)
            throw std::runtime_error("unsupported image binding or geometry");
        [enc setComputePipelineState:pipeline.state];
        [enc setTexture:src atIndex:0];
        [enc setTexture:dst atIndex:1];
        [enc dispatchThreads:MTLSizeMake(dst.width, dst.height, 1)
            threadsPerThreadgroup:MTLSizeMake(kernel.threads, kernel.rows, 1)];
    }
};
void run(id<MTLDevice> device, const std::filesystem::path &root, unsigned samples) {
    auto queue = [device newCommandQueue];
    if (!queue)
        throw std::runtime_error("no queue");
    std::vector<Pass> passes;
    for (auto &test : cases) {
        auto bytes = native::read(root / test.path);
        if (native::digest(bytes) != test.sha)
            throw std::runtime_error("unexpected Xbox image program");
        auto k = native::compile(bytes, {});
        if (k.channels != test.channels)
            throw std::runtime_error("unexpected channel mapping");
        passes.emplace_back(device, k);
    }
    // Two actual programs, synthetic dependency: RG -> RGRR, then R -> RRRR.
    // All resources are separate fresh allocations, never texture views.
    Pass fused(device, native::fusePrivateImage(passes[0].kernel, passes[1].kernel));
    for (auto [width, height] : {std::pair{1120u, 624u}, std::pair{1920u, 1080u}, std::pair{2560u, 1440u}}) {
        @autoreleasepool {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Uint
                                                                           width:width
                                                                          height:height
                                                                       mipmapped:NO];
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            auto src = [device newTextureWithDescriptor:desc];
            auto tmp = [device newTextureWithDescriptor:desc];
            auto dst = [device newTextureWithDescriptor:desc];
            if (!src || !tmp || !dst)
                throw std::runtime_error("missing texture");
            auto region = MTLRegionMake2D(0, 0, width, height);
            using Pixel = std::array<uint16_t, 4>;
            std::vector<Pixel> input(width * height), result(input.size());
            std::mt19937 rng(width);
            for (auto &p : input)
                for (auto &v : p)
                    v = rng();
            input[0] = {0, 65535, 1, 32768};
            [src replaceRegion:region mipmapLevel:0 withBytes:input.data() bytesPerRow:width * 8];
            auto submit = [&](const Pass *single) {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    if (single)
                        single->encode(enc, src, dst);
                    else {
                        passes[0].encode(enc, src, tmp);
                        passes[1].encode(enc, tmp, dst);
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                        throw std::runtime_error("image dispatch failed");
                    return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
                }
            };
            auto check = [&](const Pass *single, const Case &test) {
                std::fill(result.begin(), result.end(), Pixel{17, 19, 23, 29});
                [dst replaceRegion:region mipmapLevel:0 withBytes:result.data() bytesPerRow:width * 8];
                submit(single);
                [dst getBytes:result.data() bytesPerRow:width * 8 fromRegion:region mipmapLevel:0];
                for (size_t i = 0; i < result.size(); ++i)
                    for (unsigned j = 0; j < 4; ++j) {
                        auto c = test.channels[j];
                        if (result[i][j] != (c == 4 ? 0 : input[i][c]))
                            throw std::runtime_error("image output mismatch");
                    }
            };
            // All nine are checked at the first resolution. Only launch full
            // original groups (1080 isn't a multiple of 16).
            for (size_t i = 0; i < passes.size(); ++i)
                if (height % passes[i].kernel.rows == 0)
                    check(&passes[i], cases[i]);
            check(nullptr, cases[1]);
            check(&fused, cases[1]);
            std::vector<double> separate, combined, gain;
            for (unsigned i = 0; i < samples + 5; ++i) {
                double a, b;
                if (i % 2) {
                    a = submit(nullptr);
                    b = submit(&fused);
                } else {
                    b = submit(&fused);
                    a = submit(nullptr);
                }
                if (i >= 5) {
                    separate.push_back(a);
                    combined.push_back(b);
                    gain.push_back(100 * (1 - b / a));
                }
            }
            for (auto *v : {&separate, &combined, &gain})
                std::sort(v->begin(), v->end());
            printf("%ux%u separate %.2f us fused %.2f us paired %+.1f%% [%+.1f,%+.1f] avoided %.2f MiB "
                   "logical traffic\n",
                   width, height, separate[samples / 2], combined[samples / 2], gain[samples / 2],
                   gain[(samples - 1) / 10], gain[(samples - 1) * 9 / 10], width * height * 16. / 1048576);
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 3)
            throw std::runtime_error("usage: images CONTAINERS SAMPLES");
        int n = std::stoi(argv[2]);
        if (n < 3 || n > 501)
            throw std::runtime_error("expected 3..501 samples");
        run(MTLCreateSystemDefaultDevice(), argv[1], n);
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
