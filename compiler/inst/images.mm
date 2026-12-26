#include "archive.h"
#include "compiler.h"
#include "floating.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <vector>

namespace {
using Texture = id<MTLTexture>;
struct Case {
    const char *path, *sha;
    std::array<unsigned, 4> channels;
    bool single = false;
    unsigned limitX = 0, limitY = 0; // Unguarded unless bounds are specified.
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
    {"1d/1d449fb6a212a0440ebcd639a355046416dbe7fd22035e535ef0d6be9aee689f.bin",
     "de171479d54e306a14fcccd944357dcc28ab69e220c7b77eb410f9f0fe27e337",
     {4, 4, 4, 4},
     false,
     240,
     135},
    {"40/407e2119439e40e1291b65d48a07141f529f562185f6913df28a1cdc1678cd17.bin",
     "33b672f818b04beef7dbc58ad2daa5a41f76efaf579ee236c187f43e17e95c81",
     {4, 4, 4, 4},
     false,
     137,
     93},
    {"14/14bebd164d6d99e3f04b0caeac393f362ba766c65f8c365b668ea425fefa3322.bin",
     "7596cd922481903c2e01869a0f537d4a80205b3055dbec033c2fb8df6d376858",
     {4, 4, 4, 4}},
    {"b4/b4a08f79669b9393e8e0923237bd09831d0d4c7cb85f46712360cd184b1ed58c.bin",
     "f12a390546ff451ca0e1781fbeec5a766d5050e0ec78dabd2513395690fd827a",
     {4, 4, 4, 4}},
    {"16/1674f1c286402b92146a010099e1c3bed28a0b387d9887f620f5bd249fc33cf4.bin",
     "da12277d9ac331c5d984be10ae60024b8d5c69afb8a050a0ec22a0ca31fbde49",
     {4, 4, 4, 4},
     true},
    {"2c/2cab2d57fe43ec0a1faf3186cb6796c2a9ec6320c6c06d796264972c194d3ab7.bin",
     "1f77e9d0485f84eea334eef5de4e8cad09f334ceecd4b7cb6e9ba4aabd625f7f",
     {4, 4, 4, 4},
     true},
    {"61/61987b954d3ef789a305cf2d4861766be0585cf0cc68258e07d1f24654d48133.bin",
     "bd0c76c3324c762afb0514f41bec44342189e05d22b1660c9eba6515075bdcb3",
     {4, 4, 4, 4},
     true},
    {"91/91a2a69f10bd3d4bb94e9513f952e09e94037d42c330bcee27875293343e8b3c.bin",
     "99848c2b4e66af7ee370f6ecf63fac5f6703c81c28ac5ad2e3dd78bcb9bded32",
     {4, 4, 4, 4},
     true},
    {"12/1284e5cc4106687fcce37b37979acd3a848de54833f323ce95a70bec5967fcf3.bin",
     "6a775c3882fd9d9117dd0b9d9c010f1a24fa1b6f77922f6f7299d0362e70391b",
     {0, 0, 0, 0}},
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
        if (kernel.imageOutput2.step || !src || !dst || src == dst ||
            src.pixelFormat != MTLPixelFormatRGBA16Uint || dst.pixelFormat != src.pixelFormat ||
            src.width != dst.width || src.height != dst.height || src.width % kernel.threads ||
            src.height % kernel.rows)
            throw std::runtime_error("unsupported image binding or geometry");
        [enc setComputePipelineState:pipeline.state];
        [enc setTexture:src atIndex:0];
        [enc setTexture:dst atIndex:1];
        auto grid = kernel.single ? MTLSizeMake(1, 1, 1) : MTLSizeMake(dst.width, dst.height, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(kernel.threads, kernel.rows, 1)];
    }
};
void imagePairs(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    // Bindings in instruction order, not descriptor offset order. Empty inputs denote a clear.
    struct Pair {
        const char *path, *sha;
        native::Binding src, dst, src2, dst2;
        unsigned secondChannel;
    };
    constexpr Pair pairs[] = {
        {"28/2818f3c910f74e7065ddd810c3fe6905ccadf10e7532d00dcd43aba2f0782094.bin",
         "adc63ca579ef0462b790cd6f1b0be7c5184bb2c7057f057a3ac6c64198874ea1",
         {5, 32, 8},
         {5, 64, 8},
         {5, 0, 8},
         {5, 96, 8},
         0},
        {"19/19b170273f54a47ef7938da8b024fe4ee9ed46c320ef0c6ad7fea607ae5a792f.bin",
         "3829c57b287ef0b435c9af022fd25d44fb8be54e2c7933ae5fce6eb72ca9a0d3",
         {4, 0, 8},
         {4, 96, 8},
         {4, 32, 8},
         {4, 64, 8},
         1},
        {"2f/2f0101814913d7df01adb68ff3fb90ece309c93846481ed6da454383615ce51c.bin",
         "9d57e83305406d96a050bef1893f0434c186fabb39f00832d9a70e419b6990f3",
         {5, 0, 8},
         {5, 96, 8},
         {5, 32, 8},
         {5, 64, 8},
         0},
        {"a2/a2fb6be0a03db27c1affae2726846b01cae15d7df40cebb21f1f8b41bbc58f95.bin",
         "06d2f4007450834e4c853be2b65a49e1fd7f1a8ff019f674b96495e24348555a",
         {},
         {4, 32, 8},
         {},
         {4, 0, 8},
         0},
    };
    constexpr unsigned size = 64;
    using Pixel = std::array<uint16_t, 4>;
    auto region = MTLRegionMake2D(0, 0, size, size);
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Uint
                                                                   width:size
                                                                  height:size
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    std::mt19937 rng(83);
    for (const auto &test : pairs) {
        auto bytes = native::read(root / test.path);
        if (native::digest(bytes) != test.sha)
            throw std::runtime_error("unexpected paired image program");
        Pass pass(device, native::compile(bytes, {}));
        const auto &k = pass.kernel;
        if (k.input != test.src || k.output != test.dst || k.imageInput2 != test.src2 ||
            k.imageOutput2 != test.dst2)
            throw std::runtime_error(std::string("paired image contract mismatch: ") + test.path);
        Texture textures[4] = {};
        std::array<uint64_t, 4> allocations{};
        std::vector<Pixel> inputs[2], result(size * size, Pixel{17, 19, 23, 29});
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pass.pipeline.state];
        for (unsigned slot = 0; slot < 4; ++slot) {
            bool input = slot % 2 == 0;
            if (input && !test.src.step)
                continue;
            auto tex = textures[slot] = [device newTextureWithDescriptor:desc];
            if (!tex)
                throw std::runtime_error("missing paired image texture");
            // Each texture is a fresh allocation, not a view or heap alias.
            allocations[slot] = tex.gpuResourceID._impl;
            auto &pixels = input ? inputs[slot / 2] : result;
            if (input) {
                pixels.resize(size * size);
                for (auto &pixel : pixels)
                    for (auto &c : pixel)
                        c = rng();
            }
            [tex replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:size * sizeof(Pixel)];
            [enc setTexture:tex atIndex:slot];
        }
        if (!k.acceptsImagePair(size, size, allocations) || k.acceptsImagePair(size - 1, size, allocations))
            throw std::runtime_error("invalid paired image launch");
        [enc dispatchThreads:MTLSizeMake(size, size, 1)
            threadsPerThreadgroup:MTLSizeMake(k.threads, k.rows, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("paired image dispatch failed");
        for (unsigned j = 0; j < 2; ++j) {
            [textures[2 * j + 1] getBytes:result.data()
                              bytesPerRow:size * sizeof(Pixel)
                               fromRegion:region
                              mipmapLevel:0];
            for (size_t i = 0; i < result.size(); ++i) {
                Pixel expected{};
                if (test.src.step)
                    expected.fill(inputs[j][i][j ? test.secondChannel : 0]);
                if (result[i] != expected)
                    throw std::runtime_error("paired output " + std::to_string(j) +
                                             " mismatch: " + test.path);
            }
        }
    }
    puts("4 paired image programs passed binding and CPU checks");
}
void centers(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root,
             unsigned samples) {
    constexpr Case sampled[] = {
        {"e1/e11233923e92d901852a3185931da179659b1bd3426843985b2a5b36f4017ad0.bin",
         "9db794d95f1c9f73b135661cfcc3d8f93fb3c5fb2fd0b76fbff43865d1e538f4",
         {0, 1, 2, 3}},
        {"cf/cf221d361747421d98a5faca5c308d90d1c5d91c43b73b2ef51ae59f147f4fe5.bin",
         "940506a4f4a5c35df44dc779db1bf8102b2727d7ed7fa2076cd73a10691da38e",
         {0, 1, 2, 0}},
        {"ce/cedbff472d562f548cefefe56c9e13837d8da99b213727b59cf0323acd30e501.bin",
         "84d618806e51d7829eefdf7af938e0de8512b72bccd81840589395723f560939",
         {0, 1, 0, 0}},
        {"59/59c954da37bd8ee75f42e3a0fa78bf28fc74cabed4ac789637d6affe7f48bf56.bin",
         "2f6d32104984abcbf846e27be88c1a71791a9d3336fbcd24cd738dac110f41fb",
         {0, 0, 0, 0}},
        {"9c/9c264b3402cfedba7efb4792a1cf1e69df805bf30e10fca1b0db8ca7aa5992e3.bin",
         "96e5756907f71671826a712671a3cdacd0d2673848e0135d82ab505a86ca6983",
         {0, 1, 2, 3}},
        {"79/79ad50d3044e9b2fa0a94e2b9f44d3a1eaea02cc6c5404b44c8c1d1736456113.bin",
         "d348bd5b523f189eac14e2adedc44727f05d205b0947bc5b53d48c3e285fd765",
         {0, 1, 2, 0}},
        {"6a/6ab847c8ba37983319a7496252df67a69b9d148eea737709b958bf91e916e23b.bin",
         "d5ab2ff45c3e5472717808e17f235ca99560b6a3a3e50d3965c0cc85799f7334",
         {0, 1, 0, 0}},
        {"40/40f2f9ed6d702c113c6225093e2dcce7a52830bfaacddb0583d4ce1422ba08b5.bin",
         "fb4907be7aceec60c7e0f2cc1ab8aa0be6086cc7ba9ef82f308074e3ea77d865",
         {0, 0, 0, 0}},
        {"04/04a194a335f14776515b22ca5718388e8e20d57ed5e6f9c40dd4de66e9d7baac.bin",
         "4f64a1c535ed3bd4e2e97a280356c8156b3f4b9ccaa7abbb2c5bb73209502142",
         {0, 0, 0, 0}},
    };
    for (unsigned j = 0; j < std::size(sampled); ++j)
        @autoreleasepool {
            const auto &test = sampled[j];
            auto bytes = native::read(root / test.path);
            if (native::digest(bytes) != test.sha)
                throw std::runtime_error("unexpected sampler program");
            auto k = native::compile(bytes, {});
            bool array = j >= 4 && j < 8;
            unsigned width = 1024, height = 512, layers = array ? 3 : 1;
            uint32_t params[8] = {};
            unsigned base = j == 8 ? 6 : 0;
            params[base] = std::bit_cast<uint32_t>(1.f / width);
            params[base + 1] = std::bit_cast<uint32_t>(1.f / height);
            if (k.channels != test.channels || k.array != array ||
                !k.acceptsCenters(width, height, layers, params) ||
                k.acceptsCenters(width + 8, height, layers, params) ||
                k.acceptsCenters(width, height / 2, layers, params) ||
                k.acceptsCenters(width, height, layers, {}))
                throw std::runtime_error("sample specialization contract mismatch");
            if (j != 8) {
                params[2] = 0x3f800000;
                if (k.acceptsCenters(width, height, layers, params))
                    throw std::runtime_error("accepted nonzero LOD");
                params[2] = 0;
            }
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                           width:width
                                                                          height:height
                                                                       mipmapped:NO];
            desc.textureType = array ? MTLTextureType2DArray : MTLTextureType2D;
            desc.arrayLength = layers;
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            auto src = [device newTextureWithDescriptor:desc], dst = [device newTextureWithDescriptor:desc];
            if (!src || !dst)
                throw std::runtime_error("missing sampler resources");
            using Pixel = std::array<uint8_t, 4>;
            std::vector<Pixel> input(width * height * layers), result(input.size());
            std::mt19937 rng(3737);
            for (auto &pixel : input)
                for (auto &c : pixel)
                    c = rng();
            auto transfer = [&](Texture tex, auto &pixels, bool upload) {
                for (unsigned z = 0; z < layers; ++z) {
                    auto ptr = pixels.data() + width * height * z;
                    auto region = MTLRegionMake2D(0, 0, width, height);
                    if (upload)
                        [tex replaceRegion:region
                               mipmapLevel:0
                                     slice:z
                                 withBytes:ptr
                               bytesPerRow:width * 4
                             bytesPerImage:width * height * 4];
                    else
                        [tex getBytes:ptr
                              bytesPerRow:width * 4
                            bytesPerImage:width * height * 4
                               fromRegion:region
                              mipmapLevel:0
                                    slice:z];
                }
            };
            transfer(src, input, true);
            std::string tex = array ? "texture2d_array" : "texture2d";
            std::string sample =
                "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(" + tex +
                "<float> a [[texture(0)]], " + tex +
                "<float,access::write> b [[texture(1)]], constant float2 &scale [[buffer(0)]], uint3 p "
                "[[thread_position_in_grid]]) {constexpr sampler s(coord::normalized, "
                "address::clamp_to_edge,filter::linear,mip_filter::nearest);float4 "
                "c=a.sample(s,(float2(p.xy)+0.5f)*scale," +
                (array ? "p.z," : "") + "level(0.f));b.write(c.";
            for (auto c : test.channels)
                sample += "rgba"[c];
            sample += array ? ",p.xy,p.z);}" : ",p.xy);}";
            native::Compiled variants[] = {native::compileMetal(device, sample),
                                           native::compileMetal(device, k.source)};
            auto launch = [&](unsigned v) {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto e = [cb computeCommandEncoder];
                    [e setComputePipelineState:variants[v].state];
                    [e setTexture:src atIndex:0];
                    [e setTexture:dst atIndex:1];
                    if (!v)
                        [e setBytes:params + base length:8 atIndex:0];
                    [e dispatchThreads:MTLSizeMake(width, height, layers)
                        threadsPerThreadgroup:MTLSizeMake(k.threads, k.rows, 1)];
                    [e endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                        throw std::runtime_error("sampler dispatch failed");
                    return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
                }
            };
            for (unsigned v : {0, 1}) {
                std::fill(result.begin(), result.end(), Pixel{17, 19, 23, 29});
                transfer(dst, result, true);
                launch(v);
                transfer(dst, result, false);
                for (size_t i = 0; i < result.size(); ++i)
                    for (unsigned c = 0; c < 4; ++c)
                        if (result[i][c] != input[i][test.channels[c]])
                            throw std::runtime_error("sampled output mismatch");
            }
            if (j == 0 || j == 4) {
                std::vector<double> savings;
                for (unsigned i = 0; i < samples + 4; ++i) {
                    double t[2];
                    t[i % 2] = launch(i % 2);
                    t[1 - i % 2] = launch(1 - i % 2);
                    if (i >= 4)
                        savings.push_back(100 * (1 - t[1] / t[0]));
                }
                std::sort(savings.begin(), savings.end());
                printf("center %ux%ux%u direct vs linear %+.1f%% [%.1f,%.1f]\n", width, height, layers,
                       savings[samples / 2], savings[(samples - 1) / 10], savings[(samples - 1) * 9 / 10]);
            }
        }
    puts("9 center sample programs passed filtered and CPU checks");
}
void columns(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root,
             unsigned samples) {
    auto bytes =
        native::read(root / "d7/d7b041be3fa7152a6c285699e5a4e515d9ba1b73324657c0f529f703e60107dc.bin");
    if (native::digest(bytes) != "29ea12399503983451c7583383a4ce9e76bbec45ee6891304f7107fd34d33be7")
        throw std::runtime_error("unexpected column shader");
    constexpr unsigned width = 256, height = 2048;
    using native::Reduction;
    uint32_t params[23] = {};
    params[22] = height + 1;
    auto compileVariant = [&](Reduction mode) {
        auto k = native::compile(bytes, {}, mode);
        if (!k.columns || k.countWord != 22 || k.acceptsColumns(width, height, params) ||
            k.acceptsColumns(width, height, {}) || k.input != native::Binding{4, 0, 4} ||
            k.output != native::Binding{4, 32, 4} || k.uniform != native::Binding{4, 64, 92})
            throw std::runtime_error("invalid column contract");
        return native::compileMetal(device, k.source);
    };
    struct Launch {
        native::Compiled pipeline;
        unsigned groups, threads;
    };
    std::vector<Launch> variants{{compileVariant(Reduction::Direct), 1, width}};
    if (variants[0].pipeline.state.maxTotalThreadsPerThreadgroup < width)
        throw std::runtime_error("insufficient group capacity");
    auto supported = [](const native::Compiled &pipeline, unsigned threads) {
        return pipeline.state.threadExecutionWidth == 32 &&
               pipeline.state.maxTotalThreadsPerThreadgroup >= threads;
    };
    auto simd = compileVariant(Reduction::SIMD);
    if (supported(simd, 32)) {
        variants.push_back({simd, width, 32});
        auto group = compileVariant(Reduction::Group);
        for (unsigned threads : {64u, 128u, 256u, 512u})
            if (supported(group, threads))
                variants.push_back({group, width, threads});
    }
    auto tiled = compileVariant(Reduction::Tiled);
    for (unsigned threads : {128u, 256u, 512u, 1024u})
        if (supported(tiled, threads))
            variants.push_back({tiled, (width + 3) / 4, threads});
    auto tiled8 = compileVariant(Reduction::Tiled8);
    if (supported(tiled8, 512)) {
        variants.push_back({tiled8, (width + 7) / 8, 512});
    }
    const unsigned available = variants.size();
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto src = [device newTextureWithDescriptor:desc];
    desc.height = 2;
    auto dst = [device newTextureWithDescriptor:desc];
    if (!src || !dst)
        throw std::runtime_error("missing column textures");
    std::vector<uint32_t> input(width * height);
    std::mt19937 rng(37);
    for (auto &u : input)
        u = rng();
    // Force uint32 wrap within a SIMD group, across groups and across loop iterations in Tiled8.
    for (size_t y = 0; y < 65; ++y) {
        std::fill_n(input.data() + y * width, 3, 0u);
    }
    input[0] = input[1] = input[2] = UINT32_MAX;
    input[width] = input[4 * width + 1] = input[64 * width + 2] = 1;
    [src replaceRegion:MTLRegionMake2D(0, 0, width, height)
           mipmapLevel:0
             withBytes:input.data()
           bytesPerRow:width * 4];
    auto launch = [&](const Launch &v, unsigned repeats) {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:v.pipeline.state];
            [e setTexture:src atIndex:0];
            [e setTexture:dst atIndex:1];
            [e setBytes:params length:sizeof(params) atIndex:2];
            for (unsigned t = 0; t < repeats; ++t)
                [e dispatchThreadgroups:MTLSizeMake(v.groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(v.threads, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                throw std::runtime_error("column dispatch failed");
            return 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / repeats;
        }
    };
    auto k = native::compile(bytes, {});
    for (unsigned rows : {0u,  1u,  2u,  3u,  4u,   5u,   7u,   8u,   9u,   31u,   32u,
                          33u, 63u, 64u, 65u, 127u, 128u, 129u, 135u, 511u, height}) {
        params[22] = rows;
        if (!k.acceptsColumns(width, height, params))
            throw std::runtime_error("column contract rejected");
        std::vector<uint32_t> expected(2 * width, 0xa5a5a5a5), result;
        for (unsigned x = 0; x < width; ++x) {
            expected[x] = 0;
            for (unsigned y = 0; y < rows; ++y)
                expected[x] += input[y * width + x];
        }
        auto check = [&](const Launch &v) {
            result.assign(2 * width, 0xa5a5a5a5);
            [dst replaceRegion:MTLRegionMake2D(0, 0, width, 2)
                   mipmapLevel:0
                     withBytes:result.data()
                   bytesPerRow:width * 4];
            launch(v, 1);
            [dst getBytes:result.data()
                bytesPerRow:width * 4
                 fromRegion:MTLRegionMake2D(0, 0, width, 2)
                mipmapLevel:0];
            if (result != expected)
                throw std::runtime_error("column sum mismatch at " + std::to_string(rows) + " rows, " +
                                         std::to_string(v.groups) + " groups of " +
                                         std::to_string(v.threads));
        };
        for (const auto &v : variants)
            check(v);
        if (rows < 135)
            continue;
        auto confirmAgainstSerial = [&](const Launch &candidate) {
            std::vector<double> confirm, times;
            for (unsigned n = 0; n < samples; ++n) {
                double a, b;
                if (n % 2) {
                    b = launch(candidate, 4);
                    a = launch(variants[0], 4);
                } else {
                    a = launch(variants[0], 4);
                    b = launch(candidate, 4);
                }
                times.push_back(b);
                confirm.push_back(100 * (1 - b / a));
            }
            std::sort(confirm.begin(), confirm.end());
            double p10 = confirm[(samples - 1) / 10], mid = confirm[samples / 2];
            std::sort(times.begin(), times.end());
            return std::array{mid, p10, times[samples / 2]};
        };
        if (available < 2)
            continue;
        std::string file = variants[0].pipeline.path + "-columns-" + std::to_string(rows) + ".json";
        NSDictionary *identity = @{
            @"schema" : @3,
            @"original" : @(native::digest(bytes).c_str()),
            @"serial" : @(variants[0].pipeline.path.c_str()),
            @"width" : @(width),
            @"height" : @(height),
            @"rows" : @(rows),
            @"format" : @"R32Uint"
        };
        // Offline only. Treat the record as a hint into the already validated
        // set, never as a path, dispatch size or permission to skip validation.
        if (samples >= 9 &&
            [NSProcessInfo.processInfo.environment[@"MARTINI_REUSE_COLUMNS"] isEqualToString:@"1"]) {
            NSData *data = [NSData dataWithContentsOfFile:@(file.c_str())];
            NSDictionary *hint = data && data.length <= 4096
                                     ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil]
                                     : nil;
            auto number = [&](NSString *key) {
                id value = hint[key];
                return [value isKindOfClass:NSNumber.class] ? [value doubleValue] : 0.;
            };
            if ([hint isKindOfClass:NSDictionary.class] && [hint[@"identity"] isEqual:identity] &&
                [hint[@"parallel"] isEqual:@YES] && number(@"samples") >= 9 && number(@"selection") > 3 &&
                number(@"confirmation") > 3 && number(@"p10") > 0) {
                bool accepted = false;
                for (unsigned j = 1; j < available; ++j) {
                    const auto &path = variants[j].pipeline.path;
                    if (number(@"groups") != variants[j].groups ||
                        number(@"threads") != variants[j].threads ||
                        ![hint[@"candidate"] isEqual:@(path.c_str())])
                        continue;
                    auto [mid, p10, us] = confirmAgainstSerial(variants[j]);
                    accepted = mid > 3 && p10 > 0;
                    printf("256x%u columns cached %ux%u confirm %.2f us %+.1f%% p10 %+.1f%% %s\n", rows,
                           variants[j].groups, variants[j].threads, us, mid, p10,
                           accepted ? "reused" : "retuning");
                    break;
                }
                if (accepted)
                    continue;
            }
        }
        std::vector<std::vector<double>> times(available);
        for (unsigned i = 0; i < samples + 4; ++i)
            for (unsigned j = 0; j < available; ++j) {
                unsigned v = (i + (i % 2 ? available - 1 - j : j)) % available;
                double t = launch(variants[v], 4);
                if (i >= 4)
                    times[v].push_back(t);
            }
        auto median = [&](auto v) {
            std::sort(v.begin(), v.end());
            return v[samples / 2];
        };
        unsigned best = 0;
        double gain = 3;
        printf("256x%u columns %.2f us", rows, median(times[0]));
        for (unsigned j = 1; j < available; ++j) {
            auto savings = times[j];
            for (unsigned i = 0; i < samples; ++i)
                savings[i] = 100 * (1 - savings[i] / times[0][i]);
            std::sort(savings.begin(), savings.end());
            if (savings[(samples - 1) / 10] > 0 && savings[samples / 2] > gain) {
                gain = savings[samples / 2];
                best = j;
            }
            printf(" %ux%u: %.2f us (%+.1f%% p10 %+.1f%%)", variants[j].groups, variants[j].threads,
                   median(times[j]), savings[samples / 2], savings[(samples - 1) / 10]);
        }
        if (!best || samples < 9) {
            puts(" no selection");
            continue;
        }
        auto [mid, p10, us] = confirmAgainstSerial(variants[best]);
        bool use = mid > 3 && p10 > 0;
        printf(" confirm %.2f us %+.1f%% p10 %+.1f%% %s %ux%u\n", us, mid, p10, use ? "parallel" : "serial",
               use ? variants[best].groups : 1, use ? variants[best].threads : width);
        const auto &pipeline = variants[best].pipeline.path;
        NSDictionary *decision = @{
            @"identity" : identity,
            @"candidate" : @(pipeline.c_str()),
            @"samples" : @(samples),
            @"selection" : @(gain),
            @"confirmation" : @(mid),
            @"p10" : @(p10),
            @"parallel" : @(use),
            @"threads" : @(use ? variants[best].threads : width),
            @"groups" : @(use ? variants[best].groups : 1)
        };
        auto json = [NSJSONSerialization dataWithJSONObject:decision
                                                    options:NSJSONWritingSortedKeys
                                                      error:nil];
        if (![json writeToFile:@(file.c_str()) atomically:YES])
            throw std::runtime_error("column tuning write failed");
    }
}
void materialChecks(id<MTLDevice> device, id<MTLCommandQueue> queue, const auto &compile) {
    auto vertex = compile("61/61035531f438567cbd89955542c3a79b572db820fd1e2cf1fb8a233170283d6e.bin",
                          "e76a11e1acc191f8f23be0b7d92dc8598a5d0454ed9bf55631cf9be2b50ab77c",
                          native::Route::Vertex, @"fullscreen");
    if (!vertex.kernel.fullscreenUV2)
        throw std::runtime_error("missing material UV producer");
    // CBV byte offsets in export order, independently decoded from the original shaders.
    constexpr struct {
        const char *path, *sha;
        std::array<unsigned, 5> offsets;
        bool raster = false;
    } programs[] = {
        {"02/02e297d5288e24b0ba6377ce26a6cde3bc0b6f1632f1acc63de3cb76e9c4b8b6.bin",
         "e7e7d28f7cdc25f1e3c7d57bbda730dcaada1684d976e6c09c021da919365c24",
         {32}},
        {"04/04d4092f9b76973ce3ddd2e4006500066b41082023f005fba7e709ec43b244f6.bin",
         "350e1efd6ac9b102878c41bb01b3850b4e8ac35e9be1a77270a7ec6cc06f29fd",
         {32, 48}},
        {"05/05f96becf9c4e3416f523d381c4c42ae8317c86996e00983ad43d05b16592bd6.bin",
         "eb2b7c1aa3084000fb21104fa0f46cdc14c645661bcf7760312e3e0b6ec98c52",
         {32, 64}},
        {"0a/0ad3724567c563b1c36a008c34f473adae5a4b171a6b48bf0869686893acd7e0.bin",
         "9f7d2e56bf402a1b9c439df46c5024b577c1cceb02c9e380e4699af8578731c6",
         {32, 80}},
        {"0d/0d2f4e89f13dde98f7ea29bb160bfea7fbfc445fd868c2259b805a4ed01837a2.bin",
         "bd01ee0e6e80ed214c97e7ce45190eefc0452af1ac44da31f6d798216b74cde3",
         {32, 96}},
        {"00/0007edff6531e906a33df72a4c18e22d4609e135b4214590ff38ddf9826ce7ce.bin",
         "9facdc4f9f43f91024ef20705ea0253dffe679289c0590bcdc240b18de98e0a4",
         {32, 48, 64}},
        {"61/6165239867942290fe4bb00c07aaba2393e8df9e31b0e7bc21ee89bc81fd8043.bin",
         "98716a8ad61a71d1ab1b73c4d5d0c719e0087dfbcae01d68d5ad26779cdd7b9a",
         {32, 48, 80}},
        {"16/16b025221415c1496cb566facf45e349062b91946ebc9df0167c76eaaa8d55f0.bin",
         "8301fd528f4ec07ad6223f8a69c89099980391461cdb2cd62ce1d2c5673f7d40",
         {32, 48, 96}},
        {"09/09655186803e25a8637b8c89d1066abff77e6e1f992c607702249cd13615d914.bin",
         "fd7702918b88079a47a36cf3179aa19a94566e653e223524e0e370792c1fd687",
         {32, 64, 80}},
        {"01/013cec26864cbd96dada2e9497deb1c328ff70ca0ff0ad21f278ede8ac3b256b.bin",
         "020de16a2e0538aebdbb17748560c1951f146822265ba09bb2c14caec630dd2e",
         {32, 64, 96}},
        {"26/26fa47489ed79e2c3054c4f4246e0c94deebb49a270ac5cbc9eaf5e71ec6a292.bin",
         "d570127c5ac5c41bb302ae61f2f8181addaf09baf799a2c764dc62c806ce0668",
         {32, 80, 96}},
        {"0b/0ba011716ffeeff128c75aa35a01f44e76a00ad4a408f11e42a04e67dcf4299b.bin",
         "10884ef1882e9e26f5b2e7932451e89aa50cd13513aeb0fdc6d014bfae69a6a7",
         {32, 48, 64, 80}},
        {"0e/0e5b35cb0d397825c5bd0b232536f7335c8474b2fb2901ea97f9a3d6590f3605.bin",
         "dc2fe4aaa706cbe78de1fe34f61364848b81d78974ff51e51283e8ab4888dac7",
         {32, 48, 64, 96}},
        {"34/34e92f387d0125c2913f9b6098929694db0bcf9f75f83bc5b7bbe48b19b72be5.bin",
         "c3cf8d1ef31c0ae8cd7e9d4bd93ba77d224ea25fda460fa342364066161691d6",
         {32, 48, 80, 96}},
        {"04/04357bdd338e36d9ca7d33b7b616b0c22858120632c6ec5666f4b53b2da21e00.bin",
         "33e9ed9a01e3db532def739dad5e9f2641b5766566882ad95cedf38f0ab30127",
         {32, 48, 64, 80, 96}},
        // Raster-position variants share one reciprocal for X and Y.
        {"d1/d126bcae5d5d8d265bc488b28b2b25ed311c9c2c611e5feffd68fc79633a2169.bin",
         "7701df719f1fa351c6038dd6d467f46baf4d5fcbe98f7484739bfeedeaf8da59",
         {32},
         true},
        {"fa/fa455c8a3c32577b4cd66e1d740d47af3d4dfb4c1483028eae1c5d797ea71a19.bin",
         "cd0bfb80b232b13e08039eec260798a8aadd99c927722d55542b3473b5ca3a4a",
         {32, 48},
         true},
        {"0d/0d1575a396dfe513750361b2a074e51b143e6e1cb3a95f6a640186db5d2ecc31.bin",
         "eabe3f77918002bdb698fd1529f3d3d30c16334491a7c59656dd3fd521efa1b4",
         {32, 64},
         true},
        {"39/3964e455e27fddc9bcc50eb115552e8c9c5cc35069e9065dc743d288a3d9d163.bin",
         "4887bcbb8c113cc1bde762fee92e91c1d26d7b44bc633786132c36cd7ebc2d4b",
         {32, 80},
         true},
        {"b7/b7cfd8dda91ebb6b6fe869c85ed2b2639d38b7b6f3885a48c4f6dfab6f204d9c.bin",
         "cbc8baa3a09cca2ab19aa2342142ee3bafbe4767b2c833300c913f613279e943",
         {32, 96},
         true},
        {"fc/fcee612943c008e066ee64fbb93fc743df14f1d577f460bc0ee07976dd02ff5b.bin",
         "d6721e16b1a7932b47ff46c82bb15f7632f373b087b1d48c26d6f12889a37b29",
         {32, 48, 64},
         true},
        {"6f/6f6a36032a2d216dd4009d4b6c0507cc3b6112f382bc932e755439bd6f26f865.bin",
         "63dbd9e796f39e3e7a62fcb45111e26603ba60bb2a86fbf9a64b00b58d30bfaa",
         {32, 48, 80},
         true},
        {"2f/2f973dc467bf0cab3ccd87be3a983b50ee0668b5342628e2c9f12f11a4096603.bin",
         "d2f3898c989710813b173d55d8226e5946282797712e1a824cc830c7529c1633",
         {32, 48, 96},
         true},
        {"b9/b948b9d8a45811ee3d638afa0c9ed9e188a2b53ed6d9acf65abf1f559345a7ee.bin",
         "b018c43618d968e6ca28adcbd1c0795be7157d5786d0ed5eb148bc48c530599a",
         {32, 64, 80},
         true},
        {"28/280967ad158cee0b8b4c4137e2dac7a80f66005ad419b6569d91e856680c51da.bin",
         "35c0787a9e28d9f95673294dcc94dfdcac4e9cb2de91c8355b0d3c86554c2eac",
         {32, 64, 96},
         true},
        {"f0/f02418839edb26508593399add44eb0ac24947dad1f58fceec8d2a9d31a52f50.bin",
         "987b9d7c8670f73c816bbe6916f70f979576516f1618376b5075ee237f5323ed",
         {32, 80, 96},
         true},
        {"99/994eedc5d4fa12015e240793fdf73e55de2b3c968fe902956e89415b9ea5c59a.bin",
         "5fb9d4ad5b86cfa0aa4fbdab3f3f8a6f097d1d595d12a0e38fe3ad5c2b4d2e30",
         {32, 48, 64, 80},
         true},
        {"22/22d21ee7c2852275ec13642c23eca61b67448b91960f2c1a6cbb77ee7fc8e39a.bin",
         "5699e5ba007b78b034b6a20ecba02eaf8e35229f12ea5ec9c388553fc426691e",
         {32, 48, 64, 96},
         true},
        {"5c/5c472b7d17c39392a6a35cd3e2d93dd1e5d5720a81bd3a8bcb31c3aa3cb7b3e0.bin",
         "dd23138be92c06fe4dae8609fe7ba91de121241db33069149f7746fb27d057c9",
         {32, 48, 80, 96},
         true},
        {"bc/bcc8d92a0bd59d1cb13153076bb4620fee89b74973557f8abe94a8373b9d32a4.bin",
         "413a90444d53122e9c48c07b510eeeb60f529de49d71a2b20756cfc90e1349e1",
         {32, 64, 80, 96},
         true},
        {"8c/8cc145f51766de800931356ea1be0eddbb5ff4c3bdb440af4f2303fe1630e089.bin",
         "a9e8dc80fd41a80e5f8334aa11e8619e3edeab3629db7895877f15fb4119da43",
         {32, 48, 64, 80, 96},
         true},
    };
    constexpr unsigned w = 64;
    constexpr MTLScissorRect rect{5, 3, 51, 23};
    // Distinct normal floats per attachment, coordinate and channel, with positive zero mixed in.
    auto input = [](unsigned t, unsigned i) { return i % 19 ? 0xbf000000u + (t << 16) + i : 0u; };
    auto seed = [](unsigned t, unsigned i) { return 0x40000000u + (t << 16) + i; };
    for (auto [path, sha, offsets, raster] : programs)
        @autoreleasepool {
            auto fragment = compile(path, sha, native::Route::Material, @"specialized");
            const auto &k = fragment.kernel;
            unsigned count = std::find(offsets.begin(), offsets.end(), 0u) - offsets.begin();
            if (k.rasterMaterial != raster || k.materialCount != count || k.materialOffsets != offsets)
                throw std::runtime_error(std::string("unexpected material layout: ") + path);
            const unsigned h = raster ? w : 32;
            const native::MaterialDraw draw{.width = w,
                                            .height = h,
                                            .vertexCount = 3,
                                            .textureHeapBytes = 16 * 32,
                                            .nonIndexedTriangle = true,
                                            .unitViewport = true,
                                            .noCull = true,
                                            .noCapture = true,
                                            .singleSampleRGBA32 = true,
                                            .fullWrites = true,
                                            .noBlend = true,
                                            .noDepthStencil = true,
                                            .noAlphaToOne = true,
                                            .verifiedPointViews = true,
                                            .immutable = true};
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                           width:w
                                                                          height:h
                                                                       mipmapped:NO];
            desc.storageMode = MTLStorageModeShared;
            auto region = MTLRegionMake2D(0, 0, w, h);
            std::vector<uint32_t> words(w * h * 4);
            auto pipeline = [MTLRenderPipelineDescriptor new];
            pipeline.vertexFunction = vertex.function;
            pipeline.fragmentFunction = fragment.function;
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            Texture sources[5]{};
            // The unsigned layer range [start, end) at bytes 120 and 124 is empty.
            std::vector<uint32_t> params(raster ? 34 : 32);
            if (raster) {
                params[4] = w;
                params[32] = 4; // Other flags do not enable RGB normalization.
            }
            params[30] = 7;
            params[31] = 5;
            std::vector<native::MaterialSlot> slots;
            for (unsigned t = 0; t < count; ++t) {
                desc.usage = MTLTextureUsageShaderRead;
                sources[t] = [device newTextureWithDescriptor:desc];
                desc.usage = MTLTextureUsageRenderTarget;
                auto target = [device newTextureWithDescriptor:desc];
                if (!sources[t] || !target)
                    throw std::runtime_error("missing material texture");
                for (unsigned i = 0; i < words.size(); ++i)
                    words[i] = input(t, i);
                [sources[t] replaceRegion:region mipmapLevel:0 withBytes:words.data() bytesPerRow:w * 16];
                for (unsigned i = 0; i < words.size(); ++i)
                    words[i] = seed(t, i);
                [target replaceRegion:region mipmapLevel:0 withBytes:words.data() bytesPerRow:w * 16];
                uint32_t index = 3 + t * 2;
                params[offsets[t] / 4] = index;
                slots.push_back({.index = index,
                                 .source = sources[t].gpuResourceID._impl,
                                 .target = target.gpuResourceID._impl});
                pipeline.colorAttachments[t].pixelFormat = target.pixelFormat;
                auto color = pass.colorAttachments[t];
                color.texture = target;
                color.loadAction = MTLLoadActionLoad;
                color.storeAction = MTLStoreActionStore;
            }
            auto live = params;
            live[30] = live[31] - 1;
            if (native::canLinkMaterial(vertex.kernel, k, draw, live, slots))
                throw std::runtime_error(std::string("accepted live material loop: ") + path);
            if (raster) {
                auto wrongSize = params, normalize = params;
                wrongSize[4] = w / 2;
                normalize[32] |= 8;
                auto rectangle = draw;
                rectangle.height = h / 2;
                if (native::canLinkMaterial(vertex.kernel, k, draw, wrongSize, slots) ||
                    native::canLinkMaterial(vertex.kernel, k, draw, normalize, slots) ||
                    native::canLinkMaterial(vertex.kernel, k, rectangle, params, slots) ||
                    native::canLinkMaterial(vertex.kernel, k, draw, std::span(params).first(33), slots))
                    throw std::runtime_error(std::string("accepted invalid raster material: ") + path);
            }
            if (!native::canLinkMaterial(vertex.kernel, k, draw, params, slots))
                throw std::runtime_error(std::string("unsupported material draw: ") + path);
            NSError *error = nil;
            auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
            if (!state)
                throw std::runtime_error(error.localizedDescription.UTF8String);
            auto cb = [queue commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:state];
            [enc setViewport:MTLViewport{0, 0, w, double(h), 0, 1}];
            [enc setCullMode:MTLCullModeNone];
            [enc setScissorRect:rect];
            for (unsigned t = 0; t < count; ++t)
                [enc setFragmentTexture:sources[t] atIndex:t];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:draw.vertexCount];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error(std::string("material draw failed: ") + path);
            for (unsigned t = 0; t < count; ++t) {
                [pass.colorAttachments[t].texture getBytes:words.data()
                                               bytesPerRow:w * 16
                                                fromRegion:region
                                               mipmapLevel:0];
                for (unsigned i = 0; i < words.size(); ++i) {
                    unsigned x = i / 4 % w, y = i / 4 / w;
                    bool inside =
                        x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height;
                    uint32_t value = offsets[t] == 48 && i % 4 == 3 ? 0x3f800000u : input(t, i);
                    if (words[i] != (inside ? value : seed(t, i)))
                        throw std::runtime_error("material MRT" + std::to_string(t) + " mismatch at word " +
                                                 std::to_string(i) + ": " + path);
                }
            }
        }
    printf("%zu material layouts matched exact samples and untouched pixels\n", std::size(programs));
}
constexpr char alphaPath[] = "92/922686a34c7b220d027153230f6e6a3a21c3c2dd18d61062b5276e79a8f4054b.bin";
constexpr char alphaSHA[] = "82fd94a645365527715dd5362e6d6d4380a165fddf175cb61c2c5a3e0d96c7d2";
// Frozen SRV snapshots. Both the index and threshold have decoy words at byte zero.
constexpr uint32_t alphaIndices[] = {99, 3};
constexpr uint32_t alphaScale[] = {std::bit_cast<uint32_t>(1.f)};
constexpr uint32_t alphaThreshold[] = {0x3f800000u, 0};
constexpr uint32_t negativeThreshold[] = {0x3f800000u, std::bit_cast<uint32_t>(-0.25f)};
constexpr uint32_t positiveThreshold[] = {0x3f800000u, std::bit_cast<uint32_t>(0.25f)};
constexpr native::AlphaBindings alphaBindings{.indexOffset = 4,
                                              .textureIndex = alphaIndices[1],
                                              .textureHeapBytes = (alphaIndices[1] + 1) * 32,
                                              .samplerHeapBytes = 1072 + 16,
                                              .indices = alphaIndices,
                                              .scale = alphaScale,
                                              .threshold = alphaThreshold,
                                              .residentRGBA8 = true,
                                              .standardSampler = true,
                                              .verifiedDescriptors = true,
                                              .unaliased = true};

uint8_t alphaTexel(unsigned i) { return uint8_t(i * 73 + 29); }
Texture makeAlphaTexture(id<MTLDevice> device, unsigned width, unsigned height) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    auto texture = [device newTextureWithDescriptor:desc];
    if (!texture)
        throw std::runtime_error("missing alpha texture");
    std::vector<std::array<uint8_t, 4>> texels(width * height);
    for (unsigned i = 0; i < texels.size(); ++i)
        texels[i] = {17, 93, 251, alphaTexel(i)};
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:texels.data()
               bytesPerRow:width * 4];
    return texture;
}
void bindAlpha(id<MTLRenderCommandEncoder> enc, Texture texture, const native::AlphaBindings &inputs) {
    [enc setFragmentTexture:texture atIndex:0];
    [enc setFragmentBytes:inputs.scale.data() length:inputs.scale.size_bytes() atIndex:0];
    [enc setFragmentBytes:inputs.threshold.data() length:inputs.threshold.size_bytes() atIndex:1];
}
// Sample at pixel centers so the CPU can identify the exact texel, including zero alpha.
constexpr char alphaOracle[] = R"(#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float2 uv; };
vertex V triangle(uint i [[vertex_id]], constant float &z [[buffer(0)]]) {
    float2 uv = float2(i & 2, (i << 1) & 2);
    return {float4(uv * float2(2, -2) + float2(-1, 1), z, 1), uv};
}
vertex V indexedUV(device const float4 *positions [[buffer(0)]], uint i [[vertex_id]]) {
    float4 p = positions[i]; // Affine cascade: W = 1, so center UVs map directly to texels.
    return {p, p.xy * float2(0.5f, -0.5f) + 0.5f};
}
fragment void sampleAlpha(V v [[stage_in]], texture2d<float> tex [[texture(0)]],
                          constant float &scale [[buffer(0)]], constant float *threshold [[buffer(1)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    if (threshold[1] > scale * tex.sample(s, v.uv).a) discard_fragment();
})";

void flowVertex(id<MTLDevice> device, const auto &compile, const auto &metalFunction,
                MTLCompileOptions *precise, const auto &renderRGBA) {
    constexpr auto path = "04/042d5f1faac4e052dddc74e50196bb36d3b3c77e456f600d269a6fab237f6cd5.bin";
    auto vertex = compile(path, "501b0a46deec8613e823e8d74a7a733a99de621faa91bee4666c9a801ff2fd57",
                          native::Route::FlowVertex, @"specialized");
    const auto &k = vertex.kernel;
    if (k.flowInputs != std::array<unsigned, 32>{7, 7, 3} ||
        k.flowOutputs != std::array<unsigned, 32>{0, 15, 15, 15} || !k.flowFP32 || k.flowLoop ||
        !k.flowTextures.empty() || k.flow.size() != 2 || k.flow[0].binding != native::Binding{8, 0, 64} ||
        k.flow[1].binding != native::Binding{8, 32, 0} || k.flow[0].minimumBytes != 64 ||
        k.flow[1].minimumBytes != 128 || k.flow[0].write || k.flow[1].write || k.flow[0].typed ||
        k.flow[1].typed)
        throw std::runtime_error("unexpected vertex flow layout");

    // Cancel a large translation in the first FMA so a split multiply/add moves the triangle.
    constexpr float shift = 0x1p20f;
    constexpr float vertices[][8] = {
        {}, // Skip vertex zero to exercise firstVertex and per-vertex stepping.
        {shift - .75f, -.64f, .23f, .91f, .16f, .32f, .11f, .28f},
        {shift + .75f, -.53f, .65f, .23f, .86f, .49f, .97f, .19f},
        {shift - .125f, .81f, .42f, .38f, .27f, .78f, .34f, .84f},
    };
    constexpr float object[][4] = {{.931f, -.13f, .07f, 4},
                                   {.12f, .89f, -.11f, 5},
                                   {-.17f, .09f, .77f, 6},
                                   {-.931f * shift, .13f * shift, -.07f * shift, 7}};
    constexpr float camera[][4] = {{.92f, .14f, -.04f, 8},    {-.15f, .96f, .08f, 9},
                                   {.07f, .12f, .83f, 10},    {.05f, -.07f, .11f, 11},
                                   {1.03f, .07f, .13f, .09f}, {-.08f, .93f, -.06f, -.12f},
                                   {.12f, -.11f, .56f, .15f}, {-.03f, .02f, .24f, 1.04f}};
    auto buffer = [&](const auto &data) {
        auto b = [device newBufferWithBytes:data length:sizeof(data) options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("missing vertex flow buffer");
        return b;
    };
    auto stream = buffer(vertices), srv = buffer(object), cbv = buffer(camera);
    const native::FlowView views[] = {{srv.gpuAddress, srv.length, false},
                                      {cbv.gpuAddress, cbv.length, false}};
    const native::FlowFetch fetch{.first = 1,
                                  .count = 3,
                                  .stride = sizeof(vertices[0]),
                                  .offsets = {0, 12, 24},
                                  .widths = {3, 3, 2},
                                  .stream = {stream.gpuAddress, stream.length, false},
                                  .pureFloatFetch = true,
                                  .singleInstance = true,
                                  .nonIndexed = true,
                                  .immutable = true,
                                  .noCapture = true,
                                  .verifiedViews = true,
                                  .verifiedLink = true,
                                  .verifiedFP32 = true};
    if (!k.acceptsVertex(fetch, views))
        throw std::runtime_error("rejected vertex flow draw");
    auto layout = [MTLVertexDescriptor vertexDescriptor];
    layout.layouts[30].stride = fetch.stride;
    layout.layouts[30].stepFunction = MTLVertexStepFunctionPerVertex;
    for (unsigned row = 0; row < 3; ++row) {
        auto attr = layout.attributes[row];
        attr.bufferIndex = 30;
        attr.format = fetch.widths[row] == 3 ? MTLVertexFormatFloat3 : MTLVertexFormatFloat2;
        attr.offset = fetch.offsets[row];
    }

    // The decoded affine chains accumulate XYZ then ZYX. Projection starts with legacy MUL
    // and ends with a separate translation, not a fourth FMA.
    struct Output {
        std::array<float, 4> clip, color, uv;
    } expected[std::size(vertices)]{};
    for (unsigned i = fetch.first; i < fetch.first + fetch.count; ++i) {
        const auto &v = vertices[i];
        float world[3], eye[3];
        for (unsigned j = 0; j < 3; ++j) {
            float x = std::fma(object[0][j], v[0], object[3][j]);
            world[j] = std::fma(object[2][j], v[2], std::fma(object[1][j], v[1], x));
        }
        for (unsigned j = 0; j < 3; ++j) {
            float z = std::fma(camera[2][j], world[2], camera[3][j]);
            eye[j] = std::fma(camera[0][j], world[0], std::fma(camera[1][j], world[1], z));
        }
        for (unsigned j = 0; j < 4; ++j) {
            float x = eye[0] == 0 || camera[4][j] == 0 ? 0.f : camera[4][j] * eye[0];
            expected[i].clip[j] =
                camera[7][j] + std::fma(camera[6][j], eye[2], std::fma(camera[5][j], eye[1], x));
        }
        expected[i].color = {v[3], v[4], v[5], 1};
        expected[i].uv = {v[6], v[7], 0, 1};
    }
    const std::string source = R"(#include <metal_stdlib>
using namespace metal;
struct Link {
    float4 position [[position]];
    float4 rgb [[user(locn1)]];
    float4 uv [[user(locn2)]];
    float4 clip [[user(locn3)]];
};
vertex Link reference(uint i [[vertex_id]], constant float4 *rows [[buffer(0)]]) {
    return {rows[3*i], rows[3*i+1], rows[3*i+2], rows[3*i]};
}
fragment float4 probe(Link v [[stage_in]], constant uint &row [[buffer(0)]]) {
    return row == 0 ? v.position : row == 1 ? v.rgb : row == 2 ? v.uv : v.clip;
})";
    auto reference = metalFunction(source, @"reference", path, precise);
    auto probe = metalFunction(source, @"probe", path, precise);
    for (unsigned row = 0; row < 4; ++row) {
        auto draw = [&](bool oracle) {
            return renderRGBA(
                oracle ? reference : vertex.function, probe, path,
                [&](id<MTLRenderCommandEncoder> enc) {
                    if (oracle) {
                        [enc setVertexBytes:expected length:sizeof(expected) atIndex:0];
                    } else {
                        [enc setVertexBuffer:srv offset:0 atIndex:0];
                        [enc setVertexBuffer:cbv offset:0 atIndex:1];
                        [enc setVertexBuffer:stream offset:0 atIndex:30];
                    }
                    [enc setFragmentBytes:&row length:sizeof(row) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle
                            vertexStart:fetch.first
                            vertexCount:fetch.count];
                },
                oracle ? nil : layout);
        };
        auto pixels = draw(true);
        unsigned covered = 0;
        for (unsigned i = 0; i < pixels.size(); i += 4)
            covered += pixels[i] != 0x40000000u + i;
        if (!covered || covered == pixels.size() / 4 || pixels != draw(false))
            throw std::runtime_error("042d5f1faac4 vertex flow mismatch on row " + std::to_string(row));
    }
    puts("042d5f1faac4: vertex flow matched raster position, RGB1, UV01 and clip");
}
void flowFragments(id<MTLDevice> device, id<MTLCommandQueue> queue, const auto &compile,
                   id<MTLFunction> vertex) {
    enum class Output { Zero, Premultiply, UV, Sample };
    const struct {
        const char *path, *sha;
        Output output;
        std::vector<unsigned> widths;
    } programs[] = {
        {"6f/6f6ca857de104306b821c24cbf77e7db0d1084ced8a9f465f160a408b81dad54.bin",
         "6cad34bdd3a0a77038321bb9e182e0e5a07cc586898e3d2b2c3d293e5b94fc21",
         Output::Zero,
         {4, 2, 4}},
        {"fe/fe52586276af82cd5dea172d67ce124a9b89e1010717253402cd30c1b8067564.bin",
         "20d29835fd6e8f6e3ac8ca084023246836fff5a53d36088d5f40f8505c6fb68d",
         Output::Premultiply,
         {4}},
        {"a5/a54e88ef01b8d4ae22c24a3a43ed749be5713604d2ccbd21f79d9b38707d00b3.bin",
         "bd46a82dc80d9c114188f7b3c14dea964c8de73df1bb60dd8d1ed4716608629d",
         Output::UV,
         {4, 4}},
        {"67/67f588b19deb97a17f4d2a984bc846c0b7bc1e41e757ecac715270e60eab6ab1.bin",
         "d3c945007d931f9cafe95e883ce2b9c114cffbb8b916a456fb960187c812484f",
         Output::Sample,
         {4}},
    };
    constexpr MTLScissorRect scissor{1, 1, 5, 6};
    constexpr std::array color{-1.375f, 0.7123f, -0.f, 0.357f};
    for (const auto &[path, sha, output, widths] : programs)
        @autoreleasepool {
            auto fragment = compile(path, sha, native::Route::FlowFragment, @"specialized");
            const auto &k = fragment.kernel;
            bool uniform = output == Output::Premultiply, sampled = output == Output::Sample;
            const unsigned width = sampled ? 8 : 64, height = sampled ? 8 : 32;
            std::array<unsigned, 32> inputs{};
            inputs[1] = sampled ? 3 : output == Output::UV ? 15 : 0;
            if (k.flowColors != widths || k.flowInputs != inputs || k.flowFlat || k.flowLoop ||
                k.flowFP32 != (uniform || sampled) || k.flowTextures.size() != unsigned(sampled) ||
                k.flow.size() != (sampled ? 2u : unsigned(uniform)))
                throw std::runtime_error(std::string("unexpected fragment flow layout: ") + path);
            id<MTLBuffer> buffers[2]{};
            std::vector<native::FlowView> views;
            auto bind = [&](native::Binding binding, const auto &data) {
                auto slot = views.size();
                auto &b = k.flow.at(slot);
                if (b.binding != binding || b.write || b.typed || b.minimumBytes != sizeof(data))
                    throw std::runtime_error(std::string("unexpected fragment buffer: ") + path);
                auto buffer = [device newBufferWithBytes:data.data()
                                                  length:sizeof(data)
                                                 options:MTLResourceStorageModeShared];
                if (!buffer)
                    throw std::runtime_error("missing fragment flow buffer");
                buffers[slot] = buffer;
                views.push_back({buffer.gpuAddress, buffer.length, false});
            };
            if (uniform)
                bind({8, 32, 0}, color);
            Texture texture = nil;
            std::vector<native::FlowSample> samples;
            std::array<std::array<float, 4>, 64> texels{};
            if (sampled) {
                const auto &image = k.flowTextures[0];
                if (image.binding != native::Binding{9, 64, 4} || image.write || !image.typed)
                    throw std::runtime_error("unexpected sample_lz texture");
                // CBV loads first. SRV bytes 72..79 give V' = .5 - .5*(2*V) + .5 = 1 - V.
                bind({9, 96, 0}, std::array{.125f, 0.f});
                std::array<float, 20> params{};
                params[18] = 2.f;
                params[19] = -.5f;
                bind({9, 0, 288}, params);
                auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                               width:width
                                                                              height:height
                                                                           mipmapped:NO];
                desc.storageMode = MTLStorageModeShared;
                desc.usage = MTLTextureUsageShaderRead;
                texture = [device newTextureWithDescriptor:desc];
                if (!texture)
                    throw std::runtime_error("missing sample_lz texture");
                for (unsigned y = 0; y < height; ++y)
                    for (unsigned x = 0; x < width; ++x)
                        texels[y * width + x] = {x / 8.f, y / 8.f, (x + 2 * y + 2) / 16.f,
                                                 1.f - (x ^ y) / 8.f};
                [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                           mipmapLevel:0
                             withBytes:texels.data()
                           bytesPerRow:width * sizeof(texels[0])];
                // Exact dyadic centers (2x+1, 2y+1)/16 map to texels (x+1, 7-y).
                // The scissor restricts x to 1..5 and y to 1..6, entirely in bounds.
                samples.push_back({texture.gpuResourceID._impl, width, height, true, true, true});
            }
            const native::FlowRaster raster{.singleSample = true,
                                            .fullWrites = true,
                                            .noBlend = true,
                                            .noDepthStencil = true,
                                            .noAlphaOverrides = true,
                                            .unobserved = true,
                                            .verifiedViews = true,
                                            .verifiedLink = true,
                                            .verifiedFP32 = true,
                                            .colorWidths = widths,
                                            .samples = samples};
            if (!k.acceptsFragment(raster, views))
                throw std::runtime_error(std::string("rejected fragment flow: ") + path);
            auto pipeline = [MTLRenderPipelineDescriptor new];
            pipeline.vertexFunction = vertex;
            pipeline.fragmentFunction = fragment.function;
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            for (unsigned t = 0; t < widths.size(); ++t) {
                auto format = widths[t] == 2 ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA32Float;
                pipeline.colorAttachments[t].pixelFormat = format;
                auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                               width:width
                                                                              height:height
                                                                           mipmapped:NO];
                desc.usage = MTLTextureUsageRenderTarget;
                desc.storageMode = MTLStorageModeShared;
                auto target = pass.colorAttachments[t];
                target.texture = [device newTextureWithDescriptor:desc];
                if (!target.texture)
                    throw std::runtime_error("missing fragment flow target");
                target.loadAction = MTLLoadActionClear;
                target.clearColor = MTLClearColorMake(2, 3, 4, 5);
                target.storeAction = MTLStoreActionStore;
            }
            NSError *error = nil;
            auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
            if (!state)
                throw std::runtime_error(error.localizedDescription.UTF8String);
            auto cb = [queue commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:state];
            [enc setViewport:MTLViewport{0, 0, double(width), double(height), 0, 1}];
            for (unsigned slot = 0; slot < views.size(); ++slot)
                [enc setFragmentBuffer:buffers[slot] offset:0 atIndex:slot];
            if (sampled) {
                [enc setFragmentTexture:texture atIndex:0];
                [enc setScissorRect:scissor];
            }
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error(std::string("fragment flow draw failed: ") + path);
            for (unsigned t = 0; t < widths.size(); ++t) {
                unsigned channels = widths[t];
                std::vector<uint32_t> pixels(width * height * channels);
                [pass.colorAttachments[t].texture getBytes:pixels.data()
                                               bytesPerRow:width * channels * 4
                                                fromRegion:MTLRegionMake2D(0, 0, width, height)
                                               mipmapLevel:0];
                for (unsigned i = 0; i < width * height; ++i) {
                    std::array<float, 4> expected{};
                    if (sampled) {
                        unsigned x = i % width, y = i / width;
                        bool inside = x >= scissor.x && x < scissor.x + scissor.width && y >= scissor.y &&
                                      y < scissor.y + scissor.height;
                        expected = inside ? texels[(7 - y) * width + x + 1] : std::array{2.f, 3.f, 4.f, 5.f};
                    } else if (uniform) {
                        expected[3] = color[3];
                        for (unsigned j = 0; j < 3; ++j)
                            expected[j] = color[j] == 0 || color[3] == 0 ? 0.f : color[j] * color[3];
                    } else if (output == Output::UV && !t)
                        expected = {(i % width + 0.5f) / width, (i / width + 0.5f) / height, 0.f, 1.f};
                    for (unsigned j = 0; j < channels; ++j)
                        if (pixels[i * channels + j] != std::bit_cast<uint32_t>(expected[j]))
                            throw std::runtime_error(std::string(path) + " fragment flow mismatch at MRT " +
                                                     std::to_string(t) + " word " +
                                                     std::to_string(i * channels + j));
                }
            }
            printf("%.12s: fragment flow matched all MRT words\n", path + 3);
        }
}
void constantFragments(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root,
                       unsigned samples) {
    struct Stage {
        const char *path;
        native::Kernel kernel;
        id<MTLFunction> function;
    };
    auto precise = [MTLCompileOptions new];
    precise.mathMode = MTLMathModeSafe;
    auto metalFunction = [&](const std::string &source, NSString *entry, const char *path,
                             MTLCompileOptions *options = nil) {
        NSError *error = nil;
        auto library = [device newLibraryWithSource:@(source.c_str()) options:options error:&error];
        if (!library)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        auto function = [library newFunctionWithName:entry];
        if (!function)
            throw std::runtime_error(std::string("missing render entry point: ") + path);
        return function;
    };
    auto compile = [&](const char *path, const char *sha, native::Route route, NSString *entry) {
        auto bytes = native::read(root / path);
        if (native::digest(bytes) != sha)
            throw std::runtime_error(std::string("unexpected fullscreen program: ") + path);
        auto k = native::compile(bytes, {});
        if (k.route != route)
            throw std::runtime_error(std::string("unexpected fullscreen route: ") + path);
        auto options = route == native::Route::AttributeVertex || route == native::Route::TileVertex ||
                               route == native::Route::EntityMask || route == native::Route::FlowFragment ||
                               route == native::Route::FlowVertex
                           ? precise
                           : nil;
        auto function =
            route == native::Route::AlphaDepth ? nil : metalFunction(k.source, entry, path, options);
        return Stage{path, std::move(k), function};
    };
    // Use two unclipped triangles: clipping an oversized triangle can change
    // interpolant rounding near the viewport boundary even with constant W.
    auto linked = metalFunction(R"(#include <metal_stdlib>
using namespace metal;
struct Link { float4 position [[position]]; float4 row1 [[user(locn1)]]; };
vertex Link fullscreen(uint i [[vertex_id]]) {
    float2 uv = float2(i & 1u, i >> 1u);
    return {float4(uv * float2(2,-2) + float2(-1,1), 0, 1), float4(uv, 0, 1)};
})",
                                @"fullscreen", "flow vertex", precise);
    flowFragments(device, queue, compile, linked);
    materialChecks(device, queue, compile);
    constexpr struct {
        const char *path, *sha;
        bool far, uv;
    } vertexPrograms[] = {
        {"50/506b9f66f23c9c0aaa0f1ab16ad785250acd0eb32349855b2c77b2208596e6cf.bin",
         "68abd88f60a9f3d0876f3514ee0f67fd2518d390da022b7e86f02664b55432a4", false, true},
        {"66/66d484832187660b2c96bf5e0d83509ef11a1ffece7f86de6eee1c974092aa3a.bin",
         "b76f1ada9c2dd3988db2e0fdc69e90a6e50f5d3f054c660f9df3a3fe5a34a5b8", false, false},
        {"66/666e62924089f924dedf7f06c6178b9e9f3c3eb89ffb1c37a14f3618c686dcb6.bin",
         "467b147d537d2619529cae688a8f572a921489e24ebe8ab1242df002b2a8b6e9", true, false},
        {"e2/e2d6ef45c2cec15925beb91d21bb207e4badb93bdff47a4ec0b8c170eb8e4826.bin",
         "bf44f167959d523687e2a3fe64a56445d89c001998f6499ca0c2a20445e940fc", true, true},
    };
    constexpr float splat = std::bit_cast<float>(0x3b808081u);
    constexpr std::array cbvColor{-3.125f, splat, 0.75f, 1.0000001f};
    constexpr struct {
        const char *path, *sha;
        std::array<float, 4> expected{};
        unsigned words = 1;
        native::Binding uniform{};
    } fragmentPrograms[] = {
        {"61/612ac8dd504cd5d59d30b9556f40b1d07c6ec604bf74327fafc9220f2971ee6e.bin",
         "6bd7dc9dfdcbad93a3bd9941842d2b5ae411ac0fd6f2cd4958bbb9d59db3dfab"},
        {"61/61047f69eac04fa4f5278643413ddb5d924c63b157880bc8d55e519fbb9a39f3.bin",
         "427656ba6b0dc645a8387455e16909e590e4153c638c9514db6104c31189b0c0"},
        {"66/667252bc2564e04b37683377b688231777bc23a4dec3b047ceb0a3fc8e9f85dc.bin",
         "017b67457927b68e9fed00903d6331a48b39ca8967e6d6af906d3a7834017631"},
        {"82/82ba4eb84558220fa9b6e020d53041aba68a1c111d9168b6be3ce8cf370aa6bd.bin",
         "7b5991778439a8ae3fb8ea4f89f3d9f417a96213f7dc46b8a789eea22b9647e5",
         {1.f}},
        {"e3/e37a8900bdb9b0ab2941c99e686cecf67d48192c92e5c9c75ce2cefcba576920.bin",
         "a4f38dad6f4f423cc0999ea7810625e6a7f05481b2088c19f5e75f43fc01c475",
         {-10000.f}},
        {"db/db32feb83686b241b9e1a2f641f2cdf1180ca75524955e5e10c41e7f6e0632c6.bin",
         "76b3575ef26a52ab7745ddc69533666f59942cbeb33c009741abac779cf51911",
         {1.f, 1.f, 1.f, 1.f},
         4},
        {"48/48ae33fc96848ad86c2546e9b64326aea59e7d59b1d9a6e45db6f4b23ddf76f2.bin",
         "5903de9ee78aa310ea5177bd736c2086a09d1625c455a4dd94d43a59bc9094dc",
         {splat, splat, splat, splat},
         4},
        {"6f/6f78fe33516373283a21e558f0a9f96793b136020d91d86d2be49a6be0d8f60b.bin",
         "c74b6cdcb79e793c7b4ac14cf25a87c4821e549be618ef152f0bd56a6195b454",
         {0.f, 1.f, 0.f, 0.f},
         4},
        {"e2/e2945217ae6bb2deae9ffe76c116cb676420176636e4ce9457a994fe8ab324fd.bin",
         "2cca8ebfb3b0547caa2448315cb1367dad83b174495fce397168b361eb842c95",
         {0.5f, 0.5f, 1.f, 0.f},
         4},
        {"a3/a34f9860df76e466dce080910c06adecc88f737d141bf7a23840a4e46e164b02.bin",
         "854e6ac43ce43af13cb8f2cc74ac43da171905279a3cf57ec94cb16ab65a1b59",
         cbvColor,
         4,
         {8, 32, 16}},
        {"d6/d6cb1d3aba5b797151bca5f4c3eff1834898d813ab9efa8a5849c7fb961aa537.bin",
         "e0dc9a7491f0110ccc0d0af4ef4db9eadaeb6875aeb6f36f7a927a0978cadb49",
         cbvColor,
         4,
         {8, 32, 16}},
        {"3f/3f4c3756a459177c6238a4c1f1bfbf50405fed370b3c1d45d2bccb79f103c670.bin",
         "f925146994a8c95761e0bf9d15f7a81344724b02431e317a7e4d7350b1a4ab3f",
         cbvColor,
         4,
         {8, 32, 16}},
        {"6c/6cbeb4763b08b2e4e15e526d4a6f4605aefd83c4b489d729d7504e46bf6734f0.bin",
         "dc778a2d3898e29b9b65b46c26225388ecaca82aad103eec21319d223e5d567e",
         cbvColor,
         4,
         {9, 0, 16}},
    };
    constexpr unsigned width = 73, height = 41;
    constexpr MTLScissorRect scissor{7, 5, 53, 29};
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget;
    auto redTarget = [device newTextureWithDescriptor:desc];
    MTLTextureDescriptor *rgbaDesc = [desc copy];
    rgbaDesc.pixelFormat = MTLPixelFormatRGBA32Float;
    auto rgbaTarget = [device newTextureWithDescriptor:rgbaDesc];
    if (!redTarget || !rgbaTarget)
        throw std::runtime_error("missing fullscreen render target");
    auto region = MTLRegionMake2D(0, 0, width, height);
    constexpr struct {
        const char *path, *sha;
        std::array<unsigned, 4> widths;
        unsigned positionWords, row = 0, transform = 0, matrixWord = 0;
        native::Binding uniform{};
        bool far = false;
    } attributePrograms[] = {
        {"58/58d926085fca4999bcd90e36030e1b3a98bfcadd51de877cfe5e6de0da688e12.bin",
         "672f389b67f217e8cf805442d2c77fab415b0b01f69241d18386639a313e1298",
         {3, 4, 2, 0},
         3},
        {"9c/9c817639bbab62ecdc587e54483d637876db07561453f6a16b2a2722e6e67cdf.bin",
         "cb59a7e7d17e113b312bddd33d488b90d4c191cf998ca3f4790aeacb6d1ce0da",
         {3, 4, 0, 0},
         2},
        {"67/6719e1bc1f82443acd9c86af95c125583d1e8f3123f4dae929ba36c18e4e5f8a.bin",
         "1cc31822133d45a29549294825b8e3aa09ee1735d794e808f91c4a7a03985e85",
         {4, 2},
         2,
         1,
         1,
         8,
         {8, 64, 96}},
        {"1f/1f6307d6bdfde96a52e5d0bfba3abc8ed800173f17d14ddc66101a8c25f773e1.bin",
         "b21c121867fd5875b1ed53cfce50c8144918365d0eaf13024ecc1227ffc2138d",
         {2, 2},
         2,
         1,
         1,
         8,
         {8, 64, 64}},
        {"90/90055859ed3eed31300a0008e199bc9da4f3e2e2f2eb5432e22161651702cf20.bin",
         "5f25ef37524e221d3f555afa0ca7c1bd4263fe34dd9edf01240c1fa5acd81f34",
         {4, 4, 2},
         2,
         2,
         1,
         16,
         {8, 64, 128}},
        {"d7/d7ac2cc93ea6ea94dfb39b110b436fa9951167a1448039024af258b2afc1189d.bin",
         "628ef5cac5349dca15c74a52e100e6c9705ffa9cedb5b8a50438887321183321",
         {2},
         2,
         0,
         1,
         0,
         {8, 0, 32},
         true},
        {"0d/0d007b998ee2d8b202ed34c0f016df79d20ec6e398557fc2033e91521850312b.bin",
         "47619217b5c893709a01256c3b0819b0bce8665a8d348fdfa17f8874e3fb1b65",
         {2},
         2,
         0,
         2,
         0,
         {9, 192, 32}},
    };
    const auto &literal = fragmentPrograms[8];
    auto colorPS = compile(literal.path, literal.sha, native::Route::Fragment, @"specialized");
    auto renderRGBA = [&](id<MTLFunction> vertex, id<MTLFunction> fragment, const char *path,
                          const auto &encode, MTLVertexDescriptor *layout = nil) {
        auto pipeline = [MTLRenderPipelineDescriptor new];
        pipeline.vertexDescriptor = layout;
        pipeline.vertexFunction = vertex;
        pipeline.fragmentFunction = fragment;
        pipeline.colorAttachments[0].pixelFormat = rgbaTarget.pixelFormat;
        NSError *error = nil;
        auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
        if (!state)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        std::vector<uint32_t> pixels(width * height * 4);
        for (unsigned i = 0; i < pixels.size(); ++i)
            pixels[i] = 0x40000000u + i;
        [rgbaTarget replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:width * 16];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = rgbaTarget;
        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto cb = [queue commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
        [enc setRenderPipelineState:state];
        [enc setCullMode:MTLCullModeNone];
        encode(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(std::string("RGBA draw failed: ") + path);
        [rgbaTarget getBytes:pixels.data() bytesPerRow:width * 16 fromRegion:region mipmapLevel:0];
        return pixels;
    };
    flowVertex(device, compile, metalFunction, precise, renderRGBA);
    constexpr struct {
        const char *path, *sha;
        unsigned type;
    } tileVertices[] = {
        {"0c/0cb180e8e0a447f0f7ee5bc9db1339b7a724c837808bbcf64b9a03645247026e.bin",
         "893daf39c81242b1de9137557d37a9699dc7ad5a7831dfd38248657a9495eec3", 38},
        {"a2/a200eee5c17e3d3953f11a0e6e09da62fcdc57a1593e5490b6608d3de7f7e4e8.bin",
         "9731eeaa05f396e481d363e16a76690170811d08a0a8df3e84bd79978404ef21", 2},
        {"16/167501e87c35655180a2b88fbc93f922401aa8f89288064b822c82319bc0d60f.bin",
         "5065d3343ba9d8a5b8fb1aa9e94da0e144d08b57bcdd546ae209830d088e913d", 0},
    };
    const native::TileDraw tileDraw{.raster = {.firstVertex = 0,
                                               .vertexCount = 6,
                                               .samples = 1,
                                               .nonIndexedTriangle = true,
                                               .noCull = true,
                                               .noCapture = true,
                                               .noBlend = true,
                                               .noDepthStencil = true,
                                               .onlyRGBA32Float = true,
                                               .rgbaWrites = true},
                                    .firstInstance = 0,
                                    .instances = 1,
                                    .verifiedBindings = true,
                                    .preciseMath = true,
                                    .exactReciprocals = true};
    // Two columns by four rows. Origin scales are distinct from the dimension reciprocals.
    std::array<uint32_t, 21> dims{};
    dims[17] = std::bit_cast<uint32_t>(64.f);
    dims[18] = std::bit_cast<uint32_t>(128.f);
    dims[19] = std::bit_cast<uint32_t>(3.f / 256);
    dims[20] = std::bit_cast<uint32_t>(3.f / 512);
    constexpr std::array<uint32_t, 3> divisor{1, 2, 6};
    for (auto [path, sha, type] : tileVertices) {
        auto vertex = compile(path, sha, native::Route::TileVertex, @"tiles");
        const auto &k = vertex.kernel;
        if (k.tileType != type)
            throw std::runtime_error(std::string("unexpected tile type: ") + path);
        // Force a full-span lookup: only the last word describes a visible tile.
        unsigned expectedBase = type * 2 * 4;
        std::vector<uint32_t> origins(expectedBase + 1, 0xffffffffu);
        for (auto [ox, oy] : {std::pair{28u, 60u}, std::pair{60u, 120u}}) {
            origins.back() = ox | (oy << 16);
            auto base = native::tileVertexBase(k, colorPS.kernel, tileDraw, dims, divisor, origins);
            if (base != expectedBase || native::tileVertexBase(k, colorPS.kernel, tileDraw, dims, divisor,
                                                               std::span(origins).first(expectedBase)))
                throw std::runtime_error(std::string("incorrect tile origin range: ") + path);
            auto pixels =
                renderRGBA(vertex.function, colorPS.function, path, [&](id<MTLRenderCommandEncoder> enc) {
                    [enc setVertexBytes:origins.data() length:std::span(origins).size_bytes() atIndex:0];
                    [enc setVertexBytes:dims.data() length:sizeof(dims) atIndex:1];
                    [enc setVertexBytes:&*base length:sizeof(*base) atIndex:2];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle
                            vertexStart:tileDraw.raster.firstVertex
                            vertexCount:tileDraw.raster.vertexCount
                          instanceCount:tileDraw.instances
                           baseInstance:tileDraw.firstInstance];
                });
            // In normalized screen space the 32-pixel quad starts 8 pixels left and above
            // the scaled origin. Metal flips Y. The second rectangle clips at the right edge.
            float left = ox * (3.f / 256) - 8.f / 64;
            float top = 1.f - oy * (3.f / 512) - 8.f / 128;
            for (unsigned i = 0; i < pixels.size(); ++i) {
                float x = (i / 4 % width + 0.5f) / width, y = (i / 4 / width + 0.5f) / height;
                bool inside = x >= left && x < left + 32.f / 64 && y >= top && y < top + 32.f / 128;
                uint32_t expected =
                    inside ? std::bit_cast<uint32_t>(literal.expected[i % 4]) : 0x40000000u + i;
                if (pixels[i] != expected)
                    throw std::runtime_error(std::string("tile vertex raster mismatch: ") + path);
            }
        }
    }
    puts("Tile vertex types 38, 2 and 0 matched exact colors, clipped edges and untouched background");
    // A constant fragment cannot distinguish the near and far planes. Probe raster Z separately
    // without enabling depth/stencil or consuming any exported vertex parameters.
    const std::string attributeOracle = R"(#include <metal_stdlib>
using namespace metal;
vertex float4 projected(uint i [[vertex_id]], constant float4 *clip [[buffer(0)]]) {
    return clip[i];
}
fragment float4 probeZ(float4 p [[position]]) { return float4(p.z); }
)";
    auto projected = metalFunction(attributeOracle, @"projected", "attribute oracle", precise);
    auto probeZ = metalFunction(attributeOracle, @"probeZ", "attribute depth probe", precise);
    for (auto [path, sha, widths, words, row, transform, matrixWord, uniform, far] : attributePrograms) {
        auto vertex = compile(path, sha, native::Route::AttributeVertex, @"attributes");
        const auto &v = vertex.kernel;
        if (v.attributeWidths != widths || v.positionWords != words || v.positionRow != row ||
            v.attributeTransform != transform || v.matrixWord != matrixWord || v.fullscreenFar != far ||
            (transform && v.uniform != uniform))
            throw std::runtime_error(std::string("unexpected attribute fetch: ") + path);
        native::AttributeDraw draw{.raster = {.firstVertex = 1,
                                              .vertexCount = 6,
                                              .samples = 1,
                                              .nonIndexedTriangle = true,
                                              .noCull = true,
                                              .noCapture = true,
                                              .noBlend = true,
                                              .noDepthStencil = true,
                                              .onlyRGBA32Float = true,
                                              .rgbaWrites = true},
                                   .stride = 44,
                                   .offsets = {4, 20, 36, 0},
                                   .widths = widths,
                                   .verifiedFloatFetch = true,
                                   .singleInstance = true,
                                   .immutable = true,
                                   .preciseMath = true,
                                   .verifiedCBV = true};
        // Leave decoys in every unused row and in all parameter-only CBV words.
        unsigned stride = draw.stride / 4, xy = draw.offsets[row] / 4;
        std::vector<float> stream(7 * stride, 3.f), params(uniform.step / 4, 7.f);
        // Cancel a large X translation so splitting or reordering the FMAs moves raster edges.
        constexpr float shift = 0x1p20f;
        constexpr float nested[] = {0.931f,  0.273f, 4.f, -0.931f * shift - 0.07f,
                                    -0.219f, 1.137f, 5.f, 0.219f * shift + 0.103f};
        constexpr float diagonal[] = {1.125f, -0.817f, -1.125f * shift + 0.125f, -0.137f};
        if (transform == 1)
            std::ranges::copy(nested, params.begin() + matrixWord);
        if (transform == 2)
            std::ranges::copy(diagonal, params.begin() + matrixWord);
        std::array<std::array<float, 4>, 7> clip{};
        unsigned index = 1;
        for (unsigned corner : {0, 1, 2, 2, 1, 3}) {
            auto *p = stream.data() + index * stride + xy;
            float x = (transform ? shift : 0.f) + (corner & 1 ? 0.5f : -0.5f);
            float y = corner & 2 ? 0.5f : -0.5f;
            p[0] = x;
            p[1] = y;
            if (transform == 1) {
                // The original FMAC adds X to the rounded Y+bias result.
                auto axis = [&](const float *m) { return std::fma(m[0], x, std::fma(m[1], y, m[3])); };
                clip[index] = {axis(nested), axis(nested + 4), far ? 1.f : 0.f, 1.f};
            } else if (transform == 2) {
                clip[index] = {std::fma(diagonal[0], x, diagonal[2]), std::fma(diagonal[1], y, diagonal[3]),
                               0.f, 1.f};
            } else {
                p[2] = words == 2 ? 2.f : 0.5f; // XY ignores the fetched out-of-clip Z.
                clip[index] = {x, y, words == 2 ? 0.f : p[2], 1.f};
            }
            ++index;
        }
        auto layout = native::attributeLayout(v, colorPS.kernel, draw, stream, params);
        if (!layout || *layout != std::array<uint32_t, 2>{stride, xy})
            throw std::runtime_error(std::string("incorrect attribute layout: ") + path);
        if (transform) {
            auto unsafe = draw;
            unsafe.preciseMath = false;
            auto truncated = std::span(params).first(params.size() - 1);
            if (native::attributeLayout(v, colorPS.kernel, unsafe, stream, params) ||
                native::attributeLayout(v, colorPS.kernel, draw, stream, truncated))
                throw std::runtime_error(std::string("accepted unsafe affine draw: ") + path);
        }
        auto invalid = stream;
        for (uint32_t bits : {0x7f800000u, 0x7fc00000u}) {
            invalid[6 * stride + xy + words - 1] = std::bit_cast<float>(bits);
            if (native::attributeLayout(v, colorPS.kernel, draw, invalid, params))
                throw std::runtime_error("accepted nonfinite vertex position");
        }
        auto render = [&](bool reference, id<MTLFunction> fragment) {
            return renderRGBA(reference ? projected : vertex.function, fragment, path,
                              [&](id<MTLRenderCommandEncoder> enc) {
                                  if (reference) {
                                      [enc setVertexBytes:clip.data() length:sizeof(clip) atIndex:0];
                                  } else {
                                      [enc setVertexBytes:stream.data()
                                                   length:stream.size() * sizeof(float)
                                                  atIndex:0];
                                      [enc setVertexBytes:layout->data() length:sizeof(*layout) atIndex:1];
                                      if (transform)
                                          [enc setVertexBytes:params.data()
                                                       length:params.size() * sizeof(float)
                                                      atIndex:2];
                                  }
                                  [enc drawPrimitives:MTLPrimitiveTypeTriangle
                                          vertexStart:draw.raster.firstVertex
                                          vertexCount:draw.raster.vertexCount];
                              });
        };
        auto reference = render(true, probeZ);
        if (reference != render(false, probeZ))
            throw std::runtime_error(std::string("attribute coverage or depth mismatch: ") + path);
        auto pixels = render(false, colorPS.function);
        unsigned covered = 0;
        for (unsigned i = 0; i < pixels.size(); ++i) {
            bool inside = reference[i] != 0x40000000u + i;
            if (!transform) {
                unsigned x = i / 4 % width, y = i / 4 / width;
                bool central =
                    x >= width / 4 && x < width - width / 4 && y >= height / 4 && y < height - height / 4;
                if (inside != central)
                    throw std::runtime_error(std::string("attribute reference mismatch: ") + path);
            }
            covered += inside;
            uint32_t expected = inside ? std::bit_cast<uint32_t>(literal.expected[i % 4]) : 0x40000000u + i;
            if (pixels[i] != expected)
                throw std::runtime_error(std::string("attribute raster mismatch: ") + path);
        }
        if (!covered || covered == pixels.size())
            throw std::runtime_error(std::string("invalid attribute coverage: ") + path);
    }
    puts("XY, XYZ and affine attribute vertices matched depth, colors and untouched background");
    constexpr struct {
        const char *path, *sha;
        bool normalized;
    } batchPrograms[] = {
        {"d8/d8b317ee8b83d55d5aa411483bdb89229197abbb1cc7d8ff006548770152c29e.bin",
         "a9b1d966e9a490ac2b93482507201bcfffe75986fd445db7514c86a19284c745", false},
        {"3e/3ef752f6888e50a93e0b228bfc2c69f1cbdbb2b8b35658aa8795b7d31299d0e6.bin",
         "fc6bbe9c466506924fded033775e33f52eb7e7165b69322702981387e1004aa6", true},
    };
    for (auto [path, sha, normalized] : batchPrograms) {
        auto vertex = compile(path, sha, native::Route::AttributeVertex, @"attributes");
        const auto &v = vertex.kernel;
        auto widths = normalized ? std::array{4u, 2u, 0u, 0u} : std::array{2u, 1u, 0u, 0u};
        if (v.attributeWidths != widths || v.positionRow != (normalized ? 1u : 0u) ||
            v.batchRow != (normalized ? 0u : 1u) || v.batchNormalized != normalized || v.batchStride != 96 ||
            v.matrixWord != 8)
            throw std::runtime_error(std::string("unexpected VBatch layout: ") + path);
        native::AttributeDraw draw{.raster = tileDraw.raster,
                                   .stride = 32,
                                   .offsets = {4, 20, 0, 0},
                                   .widths = widths,
                                   .verifiedFloatFetch = false,
                                   .singleInstance = true,
                                   .immutable = true,
                                   .preciseMath = true,
                                   .verifiedCBV = true};
        draw.linearFloat4CBV = draw.verifiedBatchFetch = true;
        draw.raster.firstVertex = 1; // Skip a decoy record in the original interleaved stream.
        draw.raster.vertexCount = 9;
        unsigned xyWord = draw.offsets[v.positionRow] / 4;
        unsigned selectorWord = draw.offsets[v.batchRow] / 4 + (normalized ? 2 : 0);
        std::array<float, 10 * 8> stream{};
        stream.fill(3.f);
        std::vector<float> params(256 * v.batchStride / 4, 7.f);
        std::array<std::array<float, 4>, 9> clip{};
        unsigned index = 0;
        for (uint32_t batch : {0u, 127u, 255u}) {
            float center = batch == 0 ? -0.625f : batch == 127 ? 0.f : 0.625f;
            const float matrix[] = {0.411f, 0.074f, 5.f, center, -0.113f, 0.897f, 6.f, center / 4};
            std::ranges::copy(matrix, params.begin() + batch * v.batchStride / 4 + v.matrixWord);
            for (auto [x, y] :
                 {std::pair{-0.57f, -0.61f}, std::pair{0.51f, -0.43f}, std::pair{0.13f, 0.63f}}) {
                auto *record = stream.data() + (index + 1) * 8;
                auto *xy = record + xyWord;
                xy[0] = x;
                xy[1] = y;
                // The verified fetch gives either normalized Z or the raw uint bits in X.
                record[selectorWord] = normalized ? float(batch) / 255.f : std::bit_cast<float>(batch);
                clip[index++] = {std::fma(x, 0.411f, std::fma(y, 0.074f, center)),
                                 std::fma(x, -0.113f, std::fma(y, 0.897f, center / 4)), 0.f, 1.f};
            }
        }
        auto packed = native::batchPositions(v, colorPS.kernel, draw, stream, params);
        if (!packed || packed->size() != clip.size())
            throw std::runtime_error(std::string("unexpected VBatch position count: ") + path);
        for (unsigned i = 0; i < clip.size(); ++i)
            if ((*packed)[i] != std::array{clip[i][0], clip[i][1]})
                throw std::runtime_error(std::string("VBatch projection mismatch: ") + path);
        auto invalid = stream;
        invalid[9 * 8 + selectorWord] = normalized ? 0.5f : 1.f;
        auto truncated = std::span(params).first(params.size() - 1);
        if (native::batchPositions(v, colorPS.kernel, draw, invalid, params) ||
            native::batchPositions(v, colorPS.kernel, draw, stream, truncated))
            throw std::runtime_error(std::string("accepted invalid VBatch selector or CBV: ") + path);
        auto render = [&](id<MTLFunction> function, const auto &positions) {
            return renderRGBA(function, colorPS.function, path, [&](id<MTLRenderCommandEncoder> enc) {
                [enc setVertexBytes:positions.data() length:std::span(positions).size_bytes() atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:positions.size()];
            });
        };
        auto reference = render(projected, clip);
        // Each triangle spans its own third of the target and crosses the middle scanline.
        for (auto x : {3 * width / 16, width / 2, 13 * width / 16})
            if (reference[4 * (width * (height / 2) + x)] != std::bit_cast<uint32_t>(literal.expected[0]))
                throw std::runtime_error(std::string("missing VBatch reference triangle: ") + path);
        if (render(vertex.function, *packed) != reference)
            throw std::runtime_error(std::string("VBatch raster mismatch: ") + path);
    }
    puts("Raw and normalized VBatch selectors matched projected vertices across three batches");
    std::vector<Stage> vertices;
    for (auto [path, sha, far, uv] : vertexPrograms) {
        auto vertex = compile(path, sha, native::Route::Vertex, @"fullscreen");
        if (vertex.kernel.fullscreenFar != far || vertex.kernel.fullscreenUV != uv)
            throw std::runtime_error(std::string("unexpected fullscreen depth or UV: ") + path);
        vertices.push_back(std::move(vertex));
    }
    auto inScissor = [&](unsigned x, unsigned y) {
        return x >= scissor.x && x < scissor.x + scissor.width && y >= scissor.y &&
               y < scissor.y + scissor.height;
    };
    @autoreleasepool {
        auto fragment = compile("95/9563f2de8e846c9388941ccf4225491076180ad6047c91839c58d12a9eb0365f.bin",
                                "19c0d50279a508ad14a4c11e61ee7d23da883418da27ab5f01c93f4deb33838f",
                                native::Route::EntityMask, @"specialized");
        auto direct = compile("0d/0df87774f7865ac49be915e6e89e1959bd6d5bc0e7ac3c9912fec64ec9714cc8.bin",
                              "19d1400c1017add78e73796cc5b669af27d829d140ecb4e73cad6763fcff8d7f",
                              native::Route::EntityMask, @"specialized");
        if (fragment.kernel.entityDirect || !direct.kernel.entityDirect)
            throw std::runtime_error("unexpected entity mask specialization");
        const native::EntityDraw draw{.width = width,
                                      .height = height,
                                      .vertexCount = 3,
                                      .nonIndexedTriangle = true,
                                      .noCull = true,
                                      .unobserved = true,
                                      .unitViewport = true,
                                      .singleSampleRGBA32RG32 = true,
                                      .fullWrites = true,
                                      .noBlend = true,
                                      .noDepthStencil = true,
                                      .noAlphaOverrides = true,
                                      .preciseMath = true};
        // WQM helpers reach the next even pixel. Pad both mask axes beyond the logical clamp.
        constexpr unsigned quadW = (width + 1) & ~1u, quadH = (height + 1) & ~1u;
        constexpr unsigned rows = (quadH + 15) / 16, maskW = 37, maskH = 2;
        std::array<uint32_t, 6> ids{};
        std::array<uint32_t, 28> flags{};
        constexpr unsigned entity = 0x0102;
        std::array<uint32_t, (entity + 1) * 12> indices{};
        std::array<uint32_t, 32> records{};
        std::array<uint32_t, 227> dimensions{};
        ids[5] = entity;
        flags[27] = 6;
        indices[entity * 12 + 3] = 0x00030001;
        records[3 * 8 + 4] = 0xffc97f03;
        records[3 * 8] = 0xbafead35;
        dimensions[225] = maskW;
        dimensions[226] = maskH;
        const native::EntityBindings bindings{
            .ids = ids,
            .flags = flags,
            .indices = indices,
            .records = records,
            .dimensions = dimensions,
            .extents = {{{quadW, quadH}, {quadW, quadH}, {quadW, quadH}, {quadW, rows}, {quadW, rows}}},
            .verifiedViews = true,
            .immutable = true,
            .disjoint = true,
            .depthAllZero = true};
        auto maskDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                           width:quadW
                                                                          height:rows
                                                                       mipmapped:NO];
        maskDesc.storageMode = MTLStorageModeShared;
        maskDesc.usage = MTLTextureUsageShaderRead;
        Texture masks[] = {[device newTextureWithDescriptor:maskDesc],
                           [device newTextureWithDescriptor:maskDesc]};
        MTLTextureDescriptor *rgDesc = [rgbaDesc copy];
        rgDesc.pixelFormat = MTLPixelFormatRG32Float;
        Texture targets[] = {rgbaTarget, [device newTextureWithDescriptor:rgDesc]};
        if (!masks[0] || !masks[1] || !targets[1])
            throw std::runtime_error("missing entity mask textures");
        std::array<uint32_t, quadW * rows> a{}, b{};
        for (unsigned i = 0; i < a.size(); ++i) {
            a[i] = 0x9e3779b9u * (i + 1);
            b[i] = 0x85ebca6bu * (i + 7);
        }
        for (unsigned t = 0; t < 2; ++t)
            [masks[t] replaceRegion:MTLRegionMake2D(0, 0, quadW, rows)
                        mipmapLevel:0
                          withBytes:t ? b.data() : a.data()
                        bytesPerRow:quadW * 4];
        // Direct reads use covered pixels, not the padded helper extent. Vary each ID byte
        // independently and include equality at both fullscreen depths (zero and one).
        std::array<uint32_t, width * height> ba{};
        std::array<uint8_t, width * height> exclusion{};
        std::array<float, width * height> depth{};
        for (unsigned i = 0; i < ba.size(); ++i) {
            unsigned id = i % 3 == 0 ? entity : i % 3 == 1 ? entity ^ 1u : entity ^ 0x100u;
            ba[i] = (id << 16) | 0x7fa5u;
            exclusion[i] = i % 5 == 0 ? 1 : 0;
            depth[i] = float(i % 4) * 0.5f;
        }
        auto input = [&](MTLPixelFormat format, const auto &data) {
            MTLTextureDescriptor *d = [desc copy];
            d.pixelFormat = format;
            d.usage = MTLTextureUsageShaderRead;
            auto texture = [device newTextureWithDescriptor:d];
            if (!texture)
                throw std::runtime_error("missing direct entity texture");
            [texture replaceRegion:region
                       mipmapLevel:0
                         withBytes:data.data()
                       bytesPerRow:width * sizeof(data[0])];
            return texture;
        };
        auto raw = input(MTLPixelFormatRGBA8Uint, ba);
        auto excluded = input(MTLPixelFormatR8Unorm, exclusion);
        auto depths = input(MTLPixelFormatR32Float, depth);
        auto compare = [&](const Stage &vertex, const Stage &shader, std::span<const uint32_t> params) {
            // No value means discard: both seeded targets must survive, even on mask disagreement.
            auto scaleAt = [&](unsigned pixel) -> std::optional<float> {
                if (!shader.kernel.entityDirect)
                    return splat;
                bool same = ba[pixel] >> 16 == entity;
                uint8_t alpha = records[3 * 8 + 1] >> 16;
                bool behind = !same && (vertex.kernel.fullscreenFar ? 1.f : 0.f) < depth[pixel];
                if ((same && (flags[27] & 1)) || (alpha && exclusion[pixel]) || (behind && !alpha))
                    return std::nullopt;
                float fade = behind ? splat * float(alpha) : 0.f;
                return splat * (1.f - fade);
            };
            auto pipeline = [MTLRenderPipelineDescriptor new];
            pipeline.vertexFunction = vertex.function;
            pipeline.fragmentFunction = shader.function;
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            for (unsigned t = 0; t < 2; ++t) {
                pipeline.colorAttachments[t].pixelFormat = targets[t].pixelFormat;
                auto color = pass.colorAttachments[t];
                color.texture = targets[t];
                color.loadAction = MTLLoadActionLoad;
                color.storeAction = MTLStoreActionStore;
            }
            NSError *error = nil;
            auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
            if (!state)
                throw std::runtime_error(error.localizedDescription.UTF8String);
            auto seed = [](unsigned t, unsigned i) { return 0x40000000u + (t << 20) + i; };
            std::vector<uint32_t> pixels(width * height * 4);
            for (bool full : {true, false}) {
                for (unsigned t = 0; t < 2; ++t) {
                    for (unsigned i = 0; i < pixels.size(); ++i)
                        pixels[i] = seed(t, i);
                    [targets[t] replaceRegion:region
                                  mipmapLevel:0
                                    withBytes:pixels.data()
                                  bytesPerRow:width * (t ? 8 : 16)];
                }
                auto cb = [queue commandBuffer];
                auto enc = [cb renderCommandEncoderWithDescriptor:pass];
                [enc setRenderPipelineState:state];
                [enc setCullMode:MTLCullModeNone];
                if (!full)
                    [enc setScissorRect:scissor];
                [enc setFragmentBytes:params.data() length:params.size_bytes() atIndex:0];
                for (unsigned t = 0; t < 2; ++t)
                    [enc setFragmentTexture:masks[t] atIndex:t];
                if (shader.kernel.entityDirect) {
                    [enc setFragmentTexture:raw atIndex:2];
                    [enc setFragmentTexture:excluded atIndex:3];
                    [enc setFragmentTexture:depths atIndex:4];
                }
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("entity mask draw failed");
                for (unsigned t = 0; t < 2; ++t) {
                    unsigned channels = t ? 2 : 4;
                    [targets[t] getBytes:pixels.data()
                             bytesPerRow:width * channels * 4
                              fromRegion:region
                             mipmapLevel:0];
                    for (unsigned i = 0; i < width * height * channels; ++i) {
                        unsigned x = i / channels % width, y = i / channels / width;
                        uint32_t expected = seed(t, i);
                        if (auto scale = scaleAt(i / channels); scale && (full || inScissor(x, y))) {
                            unsigned j = std::min(y / 16, maskH - 1) * quadW + std::min(x, maskW - 1);
                            bool equal = ((a[j] ^ b[j]) & (1u << (y % 16))) == 0;
                            uint8_t byte = records[3 * 8 + (t ? 0 : 4)] >> (8 * (i % channels));
                            expected = equal ? std::bit_cast<uint32_t>(float(byte) * *scale) : 0u;
                        }
                        if (pixels[i] != expected)
                            throw std::runtime_error(std::string(shader.path) + " entity mask MRT" +
                                                     std::to_string(t) + " mismatch at word " +
                                                     std::to_string(i));
                    }
                }
            }
        };
        for (const auto &vertex : vertices) {
            auto packed = native::entityMask(vertex.kernel, fragment.kernel, draw, bindings);
            if (packed.has_value() != vertex.kernel.fullscreenUV)
                throw std::runtime_error(std::string("unexpected entity mask link: ") + vertex.path);
            if (!packed)
                continue;
            auto shortView = bindings;
            shortView.extents[2][1] = height;
            if (native::entityMask(vertex.kernel, fragment.kernel, draw, shortView))
                throw std::runtime_error("accepted truncated entity WQM view");
            compare(vertex, fragment, *packed);
        }
        auto exact = bindings;
        for (unsigned i = 0; i < 3; ++i)
            exact.extents[i] = {width, height};
        exact.depthAllZero = false;
        exact.safeDepth = exact.exactBA = true;
        for (unsigned alpha : {0u, 103u}) {
            records[3 * 8 + 1] = 0xc3007e45u | (alpha << 16);
            for (unsigned bits : {4u, 5u}) {
                flags[27] = bits;
                for (const auto &vertex : vertices) {
                    auto packed = native::directEntityMask(vertex.kernel, direct.kernel, draw, exact);
                    if (!packed)
                        throw std::runtime_error(std::string("unexpected direct entity mask link: ") +
                                                 vertex.path);
                    compare(vertex, direct, *packed);
                }
            }
        }
        puts("Entity masks matched both targets byte-for-byte with clamping, discards, fade and partial "
             "scissor");
    }
    constexpr struct {
        const char *path, *sha;
    } parityPrograms[] = {
        {"61/61839024e1b350254d497d619ad8c36276319db0009f174c8d6f89fb708bb199.bin",
         "df7e72752171e0821449fc78e59109d520d4af0a83fdf9924f5a98db11f08453"},
        {"59/59a1c8de5ac9ad6c11b1a490073706f9e2279145687e65bf1246c77ef8c8a2a2.bin",
         "ba590c9a4c2e10f7ac7a19ca2a1103eec22de90e9eda396446bfcc7d5db980ee"},
    };
    Texture mrt[] = {rgbaTarget, [device newTextureWithDescriptor:rgbaDesc]};
    if (!mrt[1] || mrt[0] == mrt[1])
        throw std::runtime_error("missing distinct parity targets");
    const native::ParityDraw parityDraw{.width = width,
                                        .height = height,
                                        .firstVertex = 0,
                                        .vertexCount = 3,
                                        .nonIndexedTriangle = true,
                                        .noCull = true,
                                        .noCapture = true,
                                        .singleSampleRGBA32Pair = true,
                                        .fullWrites = true,
                                        .noBlend = true,
                                        .noDepthStencil = true,
                                        .noAlphaToOne = true,
                                        .matchingPixelCenters = true};
    const native::ClearPass parityPass{.fullViewport = true,
                                       .fullScissor = true,
                                       .fullRenderArea = true,
                                       .solidRasterization = true,
                                       .unconditionalCoverage = true,
                                       .onlyDraw = true,
                                       .unobserved = true,
                                       .exclusiveTarget = true, // Both distinct MRT allocations.
                                       .store = true,
                                       .singleLayer = true,
                                       .noAlphaToOne = true};
    for (auto [path, sha] : parityPrograms) {
        auto fragment = compile(path, sha, native::Route::Parity, @"specialized");
        if (fragment.kernel.uniform != native::Binding{9, 0, 32})
            throw std::runtime_error(std::string("unexpected parity binding: ") + path);
        for (const auto &vertex : vertices) {
            auto pair = std::string(vertex.path) + " + " + path;
            auto pipeline = [MTLRenderPipelineDescriptor new];
            pipeline.vertexFunction = vertex.function;
            pipeline.fragmentFunction = fragment.function;
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            for (unsigned t = 0; t < 2; ++t) {
                pipeline.colorAttachments[t].pixelFormat = mrt[t].pixelFormat;
                auto color = pass.colorAttachments[t];
                color.texture = mrt[t];
                color.clearColor = MTLClearColorMake(t, t, t, t);
                color.storeAction = MTLStoreActionStore;
            }
            NSError *error = nil;
            auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
            if (!state)
                throw std::runtime_error(error.localizedDescription.UTF8String);
            std::vector<uint32_t> pixels(width * height * 4);
            auto seed = [](unsigned t, unsigned i) { return 0x40000000u + (t << 20) + i; };
            auto render = [&](uint32_t mask, bool full, bool clear) {
                for (unsigned t = 0; t < 2; ++t) {
                    pass.colorAttachments[t].loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
                    for (unsigned i = 0; i < pixels.size(); ++i)
                        pixels[i] = seed(t, i);
                    [mrt[t] replaceRegion:region
                              mipmapLevel:0
                                withBytes:pixels.data()
                              bytesPerRow:width * 16];
                }
                auto cb = [queue commandBuffer];
                auto enc = [cb renderCommandEncoderWithDescriptor:pass];
                if (!clear) {
                    [enc setRenderPipelineState:state];
                    [enc setCullMode:MTLCullModeNone];
                    if (!full)
                        [enc setScissorRect:scissor];
                    [enc setFragmentBytes:&mask length:sizeof(mask) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("parity pass failed: " + pair);
            };
            for (uint32_t bits = 0; bits < 16; ++bits) {
                uint32_t params[8] = {};
                for (unsigned j = 0; j < 4; ++j)
                    params[4 + j] = bits & (1u << j) ? 0x3f800000u : 0x3f7fffffu;
                auto mask = native::parityMask(vertex.kernel, fragment.kernel, parityDraw, params);
                if (!mask || *mask != bits)
                    throw std::runtime_error("incorrect parity mask: " + pair);
                auto eligible = [&](const native::ClearPass &coverage) {
                    return native::canClearParity(vertex.kernel, fragment.kernel, parityDraw, params,
                                                  coverage);
                };
                auto partial = parityPass;
                partial.fullScissor = false;
                if (eligible(partial) || eligible(parityPass) != (bits == 15))
                    throw std::runtime_error("unexpected parity clear eligibility: " + pair);
                render(*mask, false, false);
                for (unsigned t = 0; t < 2; ++t) {
                    [mrt[t] getBytes:pixels.data() bytesPerRow:width * 16 fromRegion:region mipmapLevel:0];
                    for (unsigned i = 0; i < pixels.size(); ++i) {
                        unsigned x = i / 4 % width, y = i / 4 / width;
                        unsigned index = (x & 1) | ((y & 1) << 1);
                        bool written = inScissor(x, y) && (bits & (1u << index));
                        if (pixels[i] != (written ? (t ? 0x3f800000u : 0u) : seed(t, i)))
                            throw std::runtime_error("parity MRT" + std::to_string(t) + " mask " +
                                                     std::to_string(bits) + " mismatch: " + pair);
                    }
                }
                if (bits != 15)
                    continue;
                auto shared = parityPass;
                shared.exclusiveTarget = false;
                if (eligible(shared))
                    throw std::runtime_error("accepted shared parity clear: " + pair);
                std::array<std::vector<uint32_t>, 2> reference;
                render(*mask, true, false);
                for (unsigned t = 0; t < 2; ++t) {
                    reference[t].resize(pixels.size());
                    [mrt[t] getBytes:reference[t].data()
                         bytesPerRow:width * 16
                          fromRegion:region
                         mipmapLevel:0];
                }
                render(*mask, true, true);
                for (unsigned t = 0; t < 2; ++t) {
                    [mrt[t] getBytes:pixels.data() bytesPerRow:width * 16 fromRegion:region mipmapLevel:0];
                    if (pixels != reference[t])
                        throw std::runtime_error("parity clear MRT" + std::to_string(t) +
                                                 " mismatch: " + pair);
                }
            }
        }
    }
    printf("%zu parity pairs matched both targets for all 16 masks and fullscreen clears\n",
           vertices.size() * std::size(parityPrograms));
    constexpr struct {
        const char *path, *sha;
        unsigned offset;
        bool radial = false, bypass = false;
        unsigned alphaIndexWord = 0;
    } depthPrograms[] = {
        {"61/614f1d30ab9f88c05f75999e1999d5c0dcf7a606cf05b52b7f3a8e923f1c250d.bin",
         "2777d88d0fd8ddffd00dc966689c202970bf59c534fdf3faaeb60b0f39338939", 0},
        {"0b/0b9cc83d7ced6dbdff74258dcff818707975abb31873394fe32f84a97c4bfbb4.bin",
         "ae635931e94381bcd1a10aca26d8e7bbf1315c199bd3618071a007ca69706df5", 32},
        {"61/6137c843ffc869ebd34e05a25d4aa0d91c23d55f586b87ac34c9bfd8dc990fa3.bin",
         "f20b4faa360722c8243ab78cd2794150e7eaf756374adc3c043bc8b0b9b00f87", 160, true},
        {"61/61eb9a7f423e7ced6f8c63a6c555cc57e03b608a157d9b231d6a72eed60a6cc4.bin",
         "0696d74baae44cedf38f9d85a3beaa3eca32dc82a744f53193c86b7f73ba9b45", 96, true, true},
        {alphaPath, alphaSHA, 0, false, false, 13},
        {"68/684955a4402c8b689310733392355343a44a7b03a93accf2f5bddafd3d222f3d.bin",
         "c88858e9a3442d49ad872eb22a6be40f1cc061ee96413e57d06394e554762425", 0, false, false, 14},
    };
    MTLTextureDescriptor *depthDesc = [desc copy];
    depthDesc.pixelFormat = MTLPixelFormatDepth32Float;
    auto depth = [device newTextureWithDescriptor:depthDesc];
    if (!depth)
        throw std::runtime_error("missing depth target");
    using Plan = native::RadialPlan;
    auto depthPipeline = [&](id<MTLFunction> vs, id<MTLFunction> ps) {
        auto pipeline = [MTLRenderPipelineDescriptor new];
        pipeline.vertexFunction = vs;
        pipeline.fragmentFunction = ps;
        pipeline.depthAttachmentPixelFormat = depth.pixelFormat;
        NSError *error = nil;
        auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
        if (!state)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        return state;
    };
    auto farVertex = metalFunction(native::fullscreenSource(true), @"fullscreen", "far vertex");
    auto vertexOnly = depthPipeline(farVertex, nil);
    const native::DepthDraw depthDraw{.width = width,
                                      .height = height,
                                      .firstVertex = 0,
                                      .vertexCount = 3,
                                      .nonIndexedFullscreen = true,
                                      .noCull = true,
                                      .noCapture = true,
                                      .singleSampleDepth32Only = true,
                                      .noBias = true,
                                      .lateTests = true,
                                      .immutableInputs = true,
                                      .unitViewport = true};
    std::array<uint32_t, 432 / 4> params{};
    params[412 / 4] = std::bit_cast<uint32_t>(1.5f);
    params[416 / 4] = std::bit_cast<uint32_t>(1.f);
    params[420 / 4] = std::bit_cast<uint32_t>(-2.f);
    params[428 / 4] = std::bit_cast<uint32_t>(1.f);
    auto alphaTexture = makeAlphaTexture(device, width, height);
    auto sampledAlpha = depthPipeline(metalFunction(alphaOracle, @"triangle", "alpha oracle"),
                                      metalFunction(alphaOracle, @"sampleAlpha", "alpha oracle"));
    const auto &bindings = alphaBindings;
    auto alphaDraw = depthDraw;
    alphaDraw.noDepthBounds = alphaDraw.unitDepthRange = alphaDraw.unobservedFragment = true;
    size_t depthPairs = 0;
    for (auto [path, sha, offset, radial, bypass, alphaIndexWord] : depthPrograms) {
        bool alpha = alphaIndexWord != 0;
        auto route = alpha    ? native::Route::AlphaDepth
                     : radial ? native::Route::Radial
                              : native::Route::Depth;
        auto fragment = compile(path, sha, route, @"specialized");
        const auto &k = fragment.kernel;
        if (k.radialBypass != bypass)
            throw std::runtime_error(std::string("unexpected radial bypass flag: ") + path);
        if (alpha) {
            if (k.alphaIndexWord != alphaIndexWord || !k.source.empty())
                throw std::runtime_error(std::string("unexpected alpha depth kernel: ") + path);
        } else if (radial ? k.uniform != native::Binding{9, offset, 432}
                          : k.depthThreshold != native::Binding{9, offset, 4} ||
                                k.depthFrame != native::Binding{8, 1152, 1524})
            throw std::runtime_error(std::string("unexpected depth bindings: ") + path);
        std::array<uint32_t, 1524 / 4> frame{};
        frame.back() = 54;
        const uint32_t threshold[] = {std::bit_cast<uint32_t>(offset ? 1.25f : 1.f)};
        for (const auto &vertex : vertices) {
            auto pair = std::string(vertex.path) + " + " + path;
            if (alpha) {
                if (native::canLinkAlpha(vertex.kernel, k, alphaDraw, bindings) != vertex.kernel.fullscreenUV)
                    throw std::runtime_error("unexpected alpha link: " + pair);
                if (!vertex.kernel.fullscreenUV)
                    continue;
                auto invalid = bindings;
                invalid.indexOffset = 0;
                if (native::canLinkAlpha(vertex.kernel, k, alphaDraw, invalid))
                    throw std::runtime_error("accepted wrong texture index: " + pair);
            } else if (radial) {
                if (native::canLinkRadial(vertex.kernel, k, depthDraw, params) != vertex.kernel.fullscreenUV)
                    throw std::runtime_error("unexpected radial link: " + pair);
                if (!vertex.kernel.fullscreenUV)
                    continue;
            } else if (!native::canLinkDepth(vertex.kernel, k, depthDraw, frame, threshold))
                throw std::runtime_error("unsupported depth pair: " + pair);
            auto state = depthPipeline(vertex.function, fragment.function);
            bool far = radial || vertex.kernel.fullscreenFar;
            auto check = [&](Plan plan, const auto &snapshot, MTLCompareFunction compare, bool write,
                             bool changed, bool full = false, std::span<const uint32_t> cutoff = {}) {
                auto inputs = bindings;
                if (!cutoff.empty())
                    inputs.threshold = cutoff;
                bool sample = alpha && plan == Plan::Fragment;
                auto test = [MTLDepthStencilDescriptor new];
                test.depthCompareFunction = compare;
                test.depthWriteEnabled = write;
                auto ds = [device newDepthStencilStateWithDescriptor:test];
                if (!ds)
                    throw std::runtime_error("missing depth state: " + pair);
                // Distinct depths strictly between the near and far planes.
                std::vector<uint32_t> pixels(width * height);
                for (unsigned i = 0; i < pixels.size(); ++i)
                    pixels[i] = 0x3f000000u + i;
                [depth replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:width * 4];
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.depthAttachment.texture = depth;
                auto draw = alpha ? alphaDraw : depthDraw;
                draw.alwaysCompare = compare == MTLCompareFunctionAlways;
                draw.depthWrites = write;
                draw.noDepthBounds = draw.unitDepthRange = true;
                draw.unobservedFragment = alpha || plan != Plan::Fragment;
                native::ClearPass coverage{.fullViewport = true,
                                           .fullScissor = full,
                                           .fullRenderArea = true,
                                           .solidRasterization = true,
                                           .unconditionalCoverage = true,
                                           .onlyDraw = true,
                                           .unobserved = !radial || plan != Plan::Fragment,
                                           .exclusiveTarget = true,
                                           .store = true,
                                           .singleLayer = true,
                                           .noAlphaToOne = true};
                if (alpha) {
                    bool eligible = std::bit_cast<float>(inputs.threshold[1]) <= 0;
                    if (native::canLinkAlpha(vertex.kernel, k, draw, inputs) != eligible ||
                        (!eligible && !sample))
                        throw std::runtime_error("unexpected alpha eligibility: " + pair);
                }
                auto value = native::depthClear(vertex.kernel, k, draw, coverage, frame, threshold);
                if (value.has_value() != (full && !radial && !alpha))
                    throw std::runtime_error("unexpected depth clear eligibility: " + pair);
                if (radial) {
                    auto expectPlan = [&](const auto &cb, Plan expected) {
                        if (native::canLinkRadial(vertex.kernel, k, draw, cb) !=
                                (expected != Plan::Fallback) ||
                            native::radialPlan(vertex.kernel, k, draw, coverage, cb) != expected)
                            throw std::runtime_error("unexpected radial plan: " + pair);
                    };
                    expectPlan(snapshot, plan);
                    auto invalid = snapshot;
                    invalid[412 / 4] = std::bit_cast<uint32_t>(-1.f);
                    expectPlan(invalid, Plan::Fallback);
                    if (bypass) {
                        invalid = snapshot;
                        for (uint32_t control : {0x3f800000u, 0x7fc00000u, 0xff800000u}) {
                            invalid[424 / 4] = control;
                            expectPlan(invalid, Plan::Fallback);
                        }
                    }
                }
                bool clear = plan == Plan::Clear;
                pass.depthAttachment.loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
                if (clear)
                    pass.depthAttachment.clearDepth = radial ? 1.0 : value.value();
                pass.depthAttachment.storeAction = MTLStoreActionStore;
                auto cb = [queue commandBuffer];
                auto enc = [cb renderCommandEncoderWithDescriptor:pass];
                if (!clear) {
                    if (sample) {
                        float z = far ? 1.f : 0.f;
                        [enc setRenderPipelineState:sampledAlpha];
                        [enc setVertexBytes:&z length:sizeof z atIndex:0];
                        bindAlpha(enc, alphaTexture, inputs);
                    } else
                        [enc setRenderPipelineState:radial && plan == Plan::VertexOnly ? vertexOnly : state];
                    [enc setDepthStencilState:ds];
                    [enc setViewport:MTLViewport{0, 0, width, height, 0, 1}];
                    [enc setCullMode:MTLCullModeNone];
                    if (!full)
                        [enc setScissorRect:scissor];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error("depth pass failed: " + pair);
                [depth getBytes:pixels.data() bytesPerRow:width * 4 fromRegion:region mipmapLevel:0];
                for (unsigned i = 0; i < pixels.size(); ++i) {
                    bool inside = full || inScissor(i % width, i / width);
                    if (alpha) {
                        float a = alphaTexel(i) / 255.f * std::bit_cast<float>(inputs.scale[0]);
                        inside &= a >= std::bit_cast<float>(inputs.threshold[1]);
                    }
                    uint32_t expected = changed && inside ? (far ? 0x3f800000u : 0u) : 0x3f000000u + i;
                    if (pixels[i] != expected)
                        throw std::runtime_error("depth mismatch at pixel " + std::to_string(i) + ": " +
                                                 pair);
                }
                return pixels;
            };
            auto verifyDepth = [&](const auto &snapshot) {
                for (auto plan : {Plan::Fragment, Plan::VertexOnly}) {
                    if ((alpha && plan == Plan::Fragment) || (!alpha && !radial && plan == Plan::VertexOnly))
                        continue;
                    check(plan, snapshot, MTLCompareFunctionLess, true, !far);
                    check(plan, snapshot, MTLCompareFunctionGreater, true, far);
                    check(plan, snapshot, MTLCompareFunctionAlways, false, false);
                    check(plan, snapshot, MTLCompareFunctionAlways, true, true);
                }
                if (alpha) {
                    for (bool full : {false, true}) {
                        auto render = [&](Plan plan, std::span<const uint32_t> cutoff) {
                            return check(plan, snapshot, MTLCompareFunctionAlways, true, true, full, cutoff);
                        };
                        for (auto cutoff : {std::span(alphaThreshold), std::span(negativeThreshold)}) {
                            auto sampled = render(Plan::Fragment, cutoff);
                            if (sampled != render(Plan::VertexOnly, cutoff))
                                throw std::runtime_error("alpha vertex-only mismatch: " + pair);
                        }
                        render(Plan::Fragment, positiveThreshold);
                    }
                    return;
                }
                check(Plan::Fragment, snapshot, MTLCompareFunctionAlways, true, true, true);
                check(Plan::Clear, snapshot, MTLCompareFunctionAlways, true, true, true);
            };
            verifyDepth(params);
            if (bypass) {
                auto negative = params;
                negative[424 / 4] = std::bit_cast<uint32_t>(-1.f);
                verifyDepth(negative);
            }
            ++depthPairs;
        }
    }
    printf("%zu depth pairs matched scissor, compare and write checks\n", depthPairs);
    bool firstPair = true, firstUniform = true;
    for (auto [path, sha, expected, words, binding] : fragmentPrograms) {
        bool uniform = binding.step != 0;
        auto route = uniform ? native::Route::UniformFragment : native::Route::Fragment;
        auto fragment = compile(path, sha, route, @"specialized");
        if (fragment.kernel.colorWords != words || fragment.kernel.uniform != binding)
            throw std::runtime_error(std::string("unexpected fragment width or binding: ") + path);
        const auto params = std::bit_cast<std::array<uint32_t, 4>>(expected);
        bool rgba = words == 4;
        auto target = rgba ? rgbaTarget : redTarget;
        unsigned rowBytes = width * words * 4;
        for (const auto &vertex : vertices)
            @autoreleasepool {
                auto pair = std::string(vertex.path) + " + " + fragment.path;
                NSError *error = nil;
                auto pipeline = [MTLRenderPipelineDescriptor new];
                pipeline.vertexFunction = vertex.function;
                pipeline.fragmentFunction = fragment.function;
                pipeline.rasterSampleCount = 1;
                pipeline.colorAttachments[0].pixelFormat = target.pixelFormat;
                pipeline.colorAttachments[0].writeMask = rgba ? MTLColorWriteMaskAll : MTLColorWriteMaskRed;
                pipeline.colorAttachments[0].blendingEnabled = NO;
                auto color = pipeline.colorAttachments[0];
                // Fresh pipeline and render pass, no other targets or capture.
                native::FullscreenDraw draw{
                    .firstVertex = 0,
                    .vertexCount = 3,
                    .samples = unsigned(pipeline.rasterSampleCount),
                    .nonIndexedTriangle = true,
                    .noCull = true,
                    .noCapture = true,
                    .onlyR32Float = target.pixelFormat == MTLPixelFormatR32Float &&
                                    color.pixelFormat == target.pixelFormat,
                    .redOnly = color.writeMask == MTLColorWriteMaskRed,
                    .noBlend = !color.blendingEnabled,
                    .noDepthStencil = pipeline.depthAttachmentPixelFormat == MTLPixelFormatInvalid &&
                                      pipeline.stencilAttachmentPixelFormat == MTLPixelFormatInvalid,
                    .onlyRGBA32Float = target.pixelFormat == MTLPixelFormatRGBA32Float &&
                                       color.pixelFormat == target.pixelFormat,
                    .rgbaWrites = color.writeMask == MTLColorWriteMaskAll};
                if (native::canLinkFullscreen(vertex.kernel, fragment.kernel, draw) == uniform)
                    throw std::runtime_error("unexpected plain fullscreen link: " + pair);
                auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
                if (!state)
                    throw std::runtime_error(error.localizedDescription.UTF8String);

                native::ClearPass coverage{.fullViewport = true,
                                           .fullScissor = false,
                                           .fullRenderArea = true,
                                           .solidRasterization = true,
                                           .unconditionalCoverage = true,
                                           .onlyDraw = true,
                                           .unobserved = true,
                                           .exclusiveTarget = true,
                                           .store = true,
                                           .singleLayer = target.textureType == MTLTextureType2D,
                                           .noAlphaToOne = !pipeline.alphaToOneEnabled};
                if (native::canClearFullscreen(vertex.kernel, fragment.kernel, draw, coverage))
                    throw std::runtime_error("accepted partial scissor clear: " + pair);
                auto &bits = fragment.kernel.colorBits;
                auto clearColor =
                    MTLClearColorMake(std::bit_cast<float>(bits[0]), std::bit_cast<float>(bits[1]),
                                      std::bit_cast<float>(bits[2]), std::bit_cast<float>(bits[3]));
                auto render = [&](Texture dst, MTLScissorRect rect, bool clear,
                                  std::span<const uint32_t> snapshot = {}) {
                    @autoreleasepool {
                        if (uniform &&
                            !native::canLinkUniform(vertex.kernel, fragment.kernel, draw, snapshot))
                            throw std::runtime_error("unsupported uniform link: " + pair);
                        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                        pass.renderTargetArrayLength = 1;
                        auto attachment = pass.colorAttachments[0];
                        attachment.texture = dst;
                        attachment.loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
                        if (uniform && clear) {
                            auto color = native::uniformClear(vertex.kernel, fragment.kernel, draw, coverage,
                                                              snapshot);
                            if (!color)
                                throw std::runtime_error("unsupported uniform clear: " + pair);
                            auto [r, g, b, a] = *color;
                            attachment.clearColor = MTLClearColorMake(r, g, b, a);
                        } else
                            attachment.clearColor = clearColor;
                        attachment.storeAction = MTLStoreActionStore;
                        auto cb = [queue commandBuffer];
                        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
                        if (!clear) {
                            [enc setRenderPipelineState:state];
                            if (uniform)
                                [enc setFragmentBytes:snapshot.data() length:snapshot.size_bytes() atIndex:0];
                            [enc setCullMode:MTLCullModeNone];
                            [enc setScissorRect:rect];
                            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                                    vertexStart:draw.firstVertex
                                    vertexCount:draw.vertexCount];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                            throw std::runtime_error("fullscreen pass failed: " + pair);
                        return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
                    }
                };
                // Distinct finite sentinels detect writes or discarded contents outside the scissor.
                std::vector<uint32_t> pixels(width * height * words);
                for (unsigned i = 0; i < pixels.size(); ++i)
                    pixels[i] = 0x40000000u + i;
                [target replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:rowBytes];
                render(target, scissor, false, params);
                [target getBytes:pixels.data() bytesPerRow:rowBytes fromRegion:region mipmapLevel:0];
                for (unsigned y = 0; y < height; ++y)
                    for (unsigned x = 0; x < width; ++x) {
                        bool inside = inScissor(x, y);
                        for (unsigned c = 0; c < words; ++c) {
                            unsigned i = (y * width + x) * words + c;
                            uint32_t bits = inside ? std::bit_cast<uint32_t>(expected[c]) : 0x40000000u + i;
                            if (pixels[i] != bits)
                                throw std::runtime_error("MRT0 mismatch at word " + std::to_string(i) + ": " +
                                                         pair);
                        }
                    }

                coverage.fullScissor = true;
                bool clearable = native::canClearFullscreen(vertex.kernel, fragment.kernel, draw, coverage);
                if (clearable == uniform)
                    throw std::runtime_error("unexpected fullscreen clear contract: " + pair);
                // Reuse the pipeline with a different immutable CBV, never a static clear.
                constexpr std::array<uint32_t, 4> second{0x3eaaaaab, 0, 0xc0180000, 0x3f123457};
                const auto &fullColor = uniform ? second : params;
                std::fill(pixels.begin(), pixels.end(), 0x40000000u);
                [target replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:rowBytes];
                render(target, {0, 0, width, height}, clearable, fullColor);
                [target getBytes:pixels.data() bytesPerRow:rowBytes fromRegion:region mipmapLevel:0];
                for (size_t i = 0; i < pixels.size(); ++i)
                    if (pixels[i] != fullColor[i % words])
                        throw std::runtime_error("fullscreen color mismatch: " + pair);
                if (uniform) {
                    std::fill(pixels.begin(), pixels.end(), 0x40000000u);
                    [target replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:rowBytes];
                    render(target, {0, 0, width, height}, true, fullColor);
                    [target getBytes:pixels.data() bytesPerRow:rowBytes fromRegion:region mipmapLevel:0];
                    for (size_t i = 0; i < pixels.size(); ++i)
                        if (pixels[i] != fullColor[i % words])
                            throw std::runtime_error("uniform clear mismatch: " + pair);
                }
                bool &first = uniform ? firstUniform : firstPair;
                if (!first)
                    continue;
                first = false;
                constexpr std::array<uint32_t, 4> extremes{0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff};
                for (auto [w, h] : {std::pair{1920u, 1080u}, std::pair{2560u, 1440u}}) {
                    auto timedDesc = uniform ? rgbaDesc : desc;
                    timedDesc.width = w;
                    timedDesc.height = h;
                    auto full = [device newTextureWithDescriptor:timedDesc];
                    if (!full)
                        throw std::runtime_error("missing fullscreen target");
                    auto area = MTLRegionMake2D(0, 0, w, h);
                    std::vector<uint32_t> seed(w * h * words);
                    for (unsigned i = 0; i < seed.size(); ++i)
                        seed[i] = 0x3f800000u + i;
                    pixels.resize(seed.size());
                    std::vector<double> draws, clears, gains;
                    for (unsigned i = 0; i < samples + 4; ++i) {
                        double us[2];
                        for (unsigned j = 0; j < 2; ++j) {
                            bool clear = (i + j) % 2;
                            const auto &snapshot = uniform && i % 3 == 0 ? extremes : params;
                            [full replaceRegion:area
                                    mipmapLevel:0
                                      withBytes:seed.data()
                                    bytesPerRow:w * words * 4];
                            us[clear] =
                                render(full, {.x = 0, .y = 0, .width = w, .height = h}, clear, snapshot);
                            if (i < 2) {
                                [full getBytes:pixels.data()
                                    bytesPerRow:w * words * 4
                                     fromRegion:area
                                    mipmapLevel:0];
                                for (size_t c = 0; c < pixels.size(); ++c)
                                    if (pixels[c] != snapshot[c % words])
                                        throw std::runtime_error("fullscreen benchmark mismatch: " + pair);
                            }
                        }
                        if (i >= 4) {
                            draws.push_back(us[0]);
                            clears.push_back(us[1]);
                            gains.push_back(100 * (1 - us[1] / us[0]));
                        }
                    }
                    for (auto *times : {&draws, &clears, &gains})
                        std::ranges::sort(*times);
                    printf("%ux%u %s draw %.2f us clear %.2f us paired %+.1f%% p10 %+.1f%%\n", w, h,
                           uniform ? "uniform RGBA" : "fullscreen", draws[samples / 2], clears[samples / 2],
                           gains[samples / 2], gains[(samples - 1) / 10]);
                }
            }
    }
    printf("%zu fullscreen pairs matched exact constants and untouched pixels\n",
           vertices.size() * std::size(fragmentPrograms));
}
void checkMeshDepth(id<MTLDevice> device, id<MTLCommandQueue> queue, const native::Kernel &k,
                    const std::filesystem::path &root) {
    auto options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_0;
    options.mathMode = MTLMathModeSafe;
    auto function = [&](NSString *source, NSString *name) {
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:source options:options error:&error];
        if (!lib)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        auto fn = [lib newFunctionWithName:name];
        if (!fn)
            throw std::runtime_error("missing mesh test function");
        return fn;
    };
    NSError *error = nil;
    auto md = [MTLMeshRenderPipelineDescriptor new];
    md.maxTotalThreadsPerMeshThreadgroup = 128;
    md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    auto pipeline = [&](const std::string &source) {
        md.meshFunction = function(@(source.c_str()), @"specialized");
        auto state = [device newRenderPipelineStateWithMeshDescriptor:md
                                                              options:MTLPipelineOptionNone
                                                           reflection:nil
                                                                error:&error];
        if (!state)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        if (state.maxTotalThreadsPerMeshThreadgroup < 128)
            throw std::runtime_error("unsupported mesh group size");
        return state;
    };
    auto mesh = pipeline(k.source);
    const bool hasParameters = k.meshCascade || k.meshLinear;
    const bool mappedObjects = k.meshSelected || k.meshPackedSkin;
    const bool directOnly = (hasParameters || k.meshSkin) && !k.meshSelected;
    const bool testAlpha = k.meshCascade && !k.meshSkin && !k.meshSelected;
    auto remapped = directOnly || k.meshSelected ? nil : pipeline(k.meshIndirectSource);
    auto vd = [MTLRenderPipelineDescriptor new];
    vd.vertexFunction = function(@R"(#include <metal_stdlib>
using namespace metal;
vertex float4 indexed(device const float4 *positions [[buffer(0)]], uint i [[vertex_id]]) {
    return positions[i];
})", @"indexed");
    vd.depthAttachmentPixelFormat = md.depthAttachmentPixelFormat;
    auto indexed = [device newRenderPipelineStateWithDescriptor:vd error:&error];
    if (!indexed)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    constexpr unsigned width = 256, height = 128;
    std::optional<native::Kernel> alpha;
    id<MTLRenderPipelineState> sampled = nil;
    Texture alphaTexture = nil;
    if (testAlpha) {
        auto bytes = native::read(root / alphaPath);
        if (native::digest(bytes) != alphaSHA)
            throw std::runtime_error("unexpected cascade alpha fixture");
        alpha = native::compile(bytes, {});
        if (alpha->route != native::Route::AlphaDepth || alpha->alphaIndexWord != 13)
            throw std::runtime_error("unexpected cascade alpha specialization");
        vd.vertexFunction = function(@(alphaOracle), @"indexedUV");
        vd.fragmentFunction = function(@(alphaOracle), @"sampleAlpha");
        sampled = [device newRenderPipelineStateWithDescriptor:vd error:&error];
        if (!sampled)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        alphaTexture = makeAlphaTexture(device, width, height);
    }
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                   width:width
                                                                  height:height
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget;
    auto depth = [device newTextureWithDescriptor:desc];
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionAlways;
    ds.depthWriteEnabled = YES;
    auto state = [device newDepthStencilStateWithDescriptor:ds];
    if (!depth || !state)
        throw std::runtime_error("missing mesh depth resources");
    auto buffer = [&](const auto &data) {
        auto b = [device newBufferWithBytes:data.data()
                                     length:std::span(data).size_bytes()
                                    options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("mesh buffer allocation failed");
        return b;
    };
    native::MeshDraw draw{.groups = 2,
                          .directGrid = true,
                          .verifiedBindings = true,
                          .immutable = true,
                          .depthOnly = true,
                          .noFragment = true,
                          .matchingRaster = true,
                          .preciseMath = true};
    draw.unobservedParameters = hasParameters || k.meshPackedSkin;
    // The fallback starts at entry one. Only the packed override uses entry zero.
    constexpr std::array<float, 36> palette{
        1,           0,          0,        0.03125f, 0,         1,        0,          -0.015625f, 0,
        0,           0.9375f,    0.0625f,  1,        0.015625f, 0,        0.0078125f, 0,          1,
        0,           -0.015625f, 0.01731f, -0.0367f, 0.9371f,   0.042f,   1,          0,          -0.015625f,
        -0.0078125f, 0.015625f,  1,        0,        0.015625f, -0.0231f, 0.0167f,    0.973f,     -0.031f};
    std::array<uint32_t, 32> boneBase{};
    boneBase[48 / 4] = 1;
    auto paletteBuffer = k.meshSkin ? buffer(palette) : nil;
    auto baseBuffer = k.meshSkin ? buffer(boneBase) : nil;
    // Linear depth uses the original camera and origin CBVs. Both truncated camera cells
    // differ from the packed signed cells, and the large X subtraction loses low bits.
    constexpr std::array<float, 3> camera{65571.25f, -99.5f, 64.125f};
    constexpr std::array<float, 3> offset{35.283f, -35.516f, 64.0625f};
    constexpr int16_t cellX = 2048, cellY = -2;
    std::vector<uint32_t> origin(k.meshLinear ? 56 : 0);
    std::vector<float> view(k.meshLinear ? 132 : 104);
    std::array<float, 16> transform{1, 0.125f, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -0.03125f, 0, 0.12713f, 1};
    // Selected records have three float4 columns with translations in their W lanes.
    // Packed instances use the fallback (3), an explicit zero base (37), then a hidden object (63).
    constexpr std::array<uint32_t, 4> selectedIDs{0xffffu, 0x1234003fu, 0xabcd0025u, 0x76540003u};
    constexpr std::array<uint32_t, 3> packedIDs{selectedIDs[3], selectedIDs[2], selectedIDs[1]};
    std::span<const uint32_t> objectIDs = selectedIDs;
    if (k.meshPackedSkin)
        objectIDs = packedIDs;
    std::array<uint32_t, 64> overrides{};
    overrides.fill(UINT32_MAX);
    overrides[37] = 0;
    constexpr std::array<uint32_t, 2> visibility{0, 1u << 31};
    std::vector<float> objects;
    if (mappedObjects) {
        objects.resize(64 * 16);
        auto setObject = [&](unsigned id, float tx, float ty, float tz, float scale) {
            std::array<float, 12> columns{1, 0, 0, tx, 0.0625f, 0.5f, 0.03457f, ty, 0, 0, scale, tz};
            std::copy(columns.begin(), columns.end(), objects.begin() + 16 * id);
        };
        setObject(3, 65571.34375f, -99.641f, 64.5625f, 0.47351f);
        setObject(37, 65571.234375f, k.meshPackedSkin ? -98.781f : -99.599f, 64.53125f, 0.41237f);
        setObject(63, 65571.8125f, -99.5f, 64.625f, 0.375f);
        // Selected LinearDepth reads the separate origin for both transforms. Leave V+208 zero.
        if (!k.meshLinear) {
            std::copy(offset.begin(), offset.end(), view.begin() + 208 / 4);
            view[220 / 4] = std::bit_cast<float>(uint16_t(cellX) | (uint32_t(uint16_t(cellY)) << 16));
        }
    }
    if (k.meshLinear) {
        std::copy(camera.begin(), camera.end(), view.begin() + 400 / 4);
        for (unsigned j = 0; j < 3; ++j)
            origin[208 / 4 + j] = std::bit_cast<uint32_t>(offset[j]);
        origin[220 / 4] = uint16_t(cellX) | (uint32_t(uint16_t(cellY)) << 16);
    }
    if (k.meshLinear || mappedObjects) {
        // Make both relative axes visible in the exact depth comparison.
        transform[2] = 0.06371f;
        transform[6] = -0.03419f;
        transform[10] = 0.95213f;
    }
    std::copy(transform.begin(), transform.end(), view.begin() + (k.meshLinear ? 464 : 352) / 4);
    // Two disjoint grids: 9 vertices/8 triangles, then 81/128 (both waves).
    // Local triangle triplets precede the halfword vertex IDs, starting on an odd halfword.
    constexpr unsigned base = 3 + 4 * 2, triangles = 8 + 128, count = 9 + 81;
    std::vector<uint32_t> geometry(base + triangles + (count + 2) / 2);
    geometry[0] = 2;
    geometry[1] = triangles;
    std::vector<uint16_t> indices;
    std::vector<std::array<float, 4>> positions;
    std::vector<std::array<unsigned, 3>> coords;
    // Repeat the two grids for the second visible instance in the indexed reference only.
    auto visible = draw;
    if (k.meshPackedSkin) {
        visible.groups = 4;
        visible.root = 1u << 28; // No remap for packed skin, even with this bit set.
    }
    std::array<size_t, 4> indexCounts{};
    for (unsigned g = 0; g < visible.groups; ++g) {
        unsigned group = g % draw.groups;
        bool overrideInstance = g >= draw.groups;
        unsigned objectKey = (overrideInstance || (k.meshSelected && group)) ? 37 : 3;
        unsigned edge = group ? 8 : 2;
        unsigned first = positions.size(), primitive = indices.size() / 3;
        if (!overrideInstance) {
            geometry[3 + group * 4] = edge * (edge + 2) | ((2 * edge * edge - 1) << 7);
            geometry[4 + group * 4] = (first + 1) | (primitive << 16);
        }
        for (unsigned y = 0; y <= edge; ++y) {
            for (unsigned x = 0; x <= edge; ++x) {
                unsigned i = positions.size() % count;
                unsigned id = count - 1 - i;
                if (!overrideInstance)
                    geometry[base + triangles + (i + 1) / 2] |= id << (16 * ((i + 1) & 1));
                unsigned a = 32 + group * 128 + x * 64 / edge;
                unsigned b = 32 + y * 192 / edge;
                unsigned c = 32 + group * 64 + (x * 7 + y * 3) % 64;
                if (!overrideInstance)
                    coords.push_back({a, b, c});
                // Independent clip coordinates, with varying W and rounding-sensitive depth.
                float u = a / 128.f - 1, v = b / 128.f - 1, w = c / 128.f - 1;
                if (k.meshSkin) {
                    unsigned bone = (overrideInstance ? 0 : 1) + (id & 1);
                    auto row = [&](unsigned j) {
                        auto r = palette.data() + 12 * bone + 4 * j;
                        float x = r[0] == 0 || u == 0 ? 0.f : r[0] * u;
                        return std::fma(r[2], w, std::fma(r[1], v, x)) + r[3];
                    };
                    std::array<float, 3> skinned{row(0), row(1), row(2)};
                    u = skinned[0];
                    v = skinned[1];
                    w = skinned[2];
                }
                float rx = u + v / 16 + 0.0625f, ry = v / 2 - 0.125f,
                      rz = std::fma(w, 0.47351f, v * 0.03457f) + 0.5f;
                // Keep varying object W in the buffer even when the shader must ignore it.
                float rw = 1.f + u / 16;
                if (mappedObjects) {
                    // Independent of the packed remap and instance lookup. Tile is derived from
                    // translation, not camera, and the offset rounds before adding rotation.
                    auto translation = [&](float tr, float origin, int16_t cell) {
                        float tile = std::trunc(tr * 0.03125f);
                        if (k.meshPackedSkin) {
                            float local = tile * 32.f, delta = (tile - cell) * 32.f;
                            return ((tr - origin) - local) + delta;
                        }
                        return std::fma(32.f, tile - cell, std::fma(-32.f, tile, tr - origin));
                    };
                    auto columns = objects.data() + 16 * objectKey;
                    rx = translation(columns[3], offset[0], cellX) + std::fma(0.0625f, v, u);
                    ry = translation(columns[7], offset[1], cellY) + v * 0.5f;
                    rz = std::fma(w, columns[10], v * 0.03457f) + (columns[11] - offset[2]);
                }
                // Camera adjustment follows selection; the two cell corrections round separately.
                if (k.meshLinear) {
                    auto relative = [](float r, float origin, float cam, int16_t cell) {
                        float t = std::trunc(cam * 0.03125f);
                        float h = (origin + r) - cam;
                        return std::fma(-32.f, t - cell, std::fma(32.f, t, h));
                    };
                    rx = relative(rx, offset[0], camera[0], cellX);
                    ry = relative(ry, offset[1], camera[1], cellY);
                    rz -= camera[2] - offset[2];
                }
                if (k.meshLinear || mappedObjects) {
                    float depth = std::fma(-0.03419f, ry, 0.06371f * rx);
                    depth = std::fma(0.95213f, rz, depth) + 0.12713f;
                    positions.push_back({rx - 0.03125f, std::fma(1.f, ry, rx * 0.125f), depth, 1.f});
                } else if (k.meshAffine)
                    positions.push_back({rx - 0.03125f, ry + rx / 8, rz + 0.12713f, 1.f});
                else
                    positions.push_back({rx - 0.03125f * rw, ry + rx / 8, std::fma(0.12713f, rw, rz), rw});
            }
        }
        auto triangle = [&](unsigned a, unsigned b, unsigned c) {
            if (!overrideInstance)
                geometry[base + indices.size() / 3] = a | (b << 7) | (c << 14);
            for (auto corner : {a, b, c})
                indices.push_back(uint16_t(first + corner));
        };
        for (unsigned y = 0; y < edge; ++y)
            for (unsigned x = 0; x < edge; ++x) {
                unsigned a = y * (edge + 1) + x, b = a + edge + 1;
                triangle(a, a + 1, b);
                triangle(b, a + 1, b + 1);
            }
        indexCounts[g] = indices.size();
    }
    const std::array<float, 16> object{1, 0, 0,        0.0625f, 0.0625f, 0.5f,    0.03457f, 0,
                                       0, 0, 0.47351f, 0,       0.0625f, -0.125f, 0.5f,     1};
    auto badIndex = geometry;
    badIndex[base + triangles - 1] = 81; // First invalid local ID in group 1's last triangle.
    auto pos = buffer(positions), idx = buffer(indices);
    auto transforms = mappedObjects ? std::span<const float>(objects) : std::span<const float>(object);
    auto m = buffer(geometry), a = buffer(transforms), b = buffer(view);
    auto objectIDBuffer = mappedObjects ? buffer(objectIDs) : nil;
    auto visibilityBuffer = mappedObjects ? buffer(visibility) : nil;
    auto overrideBuffer = k.meshPackedSkin ? buffer(overrides) : nil;
    // Word zero is a decoy. The two selected ranges map to [0,0] and [1,0], with high bits set.
    std::array<uint32_t, 130> words{};
    words[0] = words[1] = 1;
    words[64] = words[65] = 0xabc00000u;
    words[128] = 0xffff0001u;
    words[129] = 0x12340000u;
    if (k.meshSelected) {
        // [small, large, hidden small] and [hidden small, large]. The third group reuses
        // geometry under another instance; the number of groups exceeds the record count.
        words[64] = 3u << 16;
        words[65] = words[129] = (2u << 16) | 1;
        words[66] = words[128] = 1u << 16;
    }
    auto ids = directOnly ? nil : buffer(words);
    auto originBuffer = k.meshLinear ? buffer(origin) : nil;
    auto repeated = draw, reversed = draw;
    constexpr unsigned descriptor = 0x145;
    repeated.root = (1u << 28) | (64u << 6) | descriptor;
    reversed.root = (1u << 28) | (128u << 6) | descriptor;
    auto large = reversed;
    large.groups = 1;
    const native::MeshRemap remap{.heapRoot = k.meshConstantRoot + 2,
                                  .descriptorOffset = descriptor * 32,
                                  .heapBytes = (descriptor + 1) * 32,
                                  .identityR32Uint = true,
                                  .words = words};
    auto render = [&](const native::MeshDraw &grid, id<MTLBuffer> vertices, unsigned threads,
                      size_t firstIndex = 0, const native::AlphaBindings *inputs = nullptr) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        auto cb = [queue commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
        bool indirect = !k.meshPackedSkin && (grid.root & (1u << 28));
        [enc setDepthStencilState:state];
        [enc setCullMode:MTLCullModeNone];
        if (vertices) {
            [enc setRenderPipelineState:indirect && !k.meshSelected ? remapped : mesh];
            [enc setMeshBuffer:m offset:0 atIndex:0];
            [enc setMeshBuffer:vertices offset:0 atIndex:1];
            [enc setMeshBuffer:a offset:0 atIndex:2];
            [enc setMeshBuffer:b offset:0 atIndex:3];
            if (k.meshSkin) {
                [enc setMeshBuffer:paletteBuffer offset:0 atIndex:4];
                [enc setMeshBuffer:baseBuffer offset:0 atIndex:5];
            }
            if (k.meshPackedSkin) {
                [enc setMeshBuffer:objectIDBuffer offset:0 atIndex:6];
                [enc setMeshBuffer:visibilityBuffer offset:0 atIndex:7];
                [enc setMeshBuffer:overrideBuffer offset:0 atIndex:8];
            }
            if (k.meshLinear) {
                unsigned slot = k.meshPackedSkin ? 9 : k.meshSelected ? 7 : k.meshSkin ? 6 : 4;
                [enc setMeshBuffer:originBuffer offset:0 atIndex:slot];
            }
            if (indirect) {
                unsigned start = (grid.root >> 6) & 0x1ffff0u;
                [enc setMeshBuffer:ids offset:start * sizeof(uint32_t) atIndex:4];
                if (k.meshSelected) {
                    [enc setMeshBuffer:objectIDBuffer offset:0 atIndex:5];
                    [enc setMeshBuffer:visibilityBuffer offset:0 atIndex:6];
                }
            }
            [enc drawMeshThreadgroups:MTLSizeMake(grid.groups, 1, 1)
                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                  threadsPerMeshThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            [enc setRenderPipelineState:inputs ? sampled : indexed];
            if (inputs)
                bindAlpha(enc, alphaTexture, *inputs);
            [enc setVertexBuffer:pos offset:0 atIndex:0];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:indexCounts[grid.groups - 1] - firstIndex
                             indexType:MTLIndexTypeUInt16
                           indexBuffer:idx
                     indexBufferOffset:firstIndex * sizeof(uint16_t)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("mesh depth draw failed");
        std::vector<uint32_t> result(width * height);
        [depth getBytes:result.data()
            bytesPerRow:width * 4
             fromRegion:MTLRegionMake2D(0, 0, width, height)
            mipmapLevel:0];
        return result;
    };
    // Only the first meshlet is dispatched in the small draw, even though both are bound.
    auto small = draw;
    small.groups = 1;
    auto first = render(small, nil, 0);
    auto second = directOnly ? std::vector<uint32_t>{} : render(draw, nil, 0, indexCounts[0]);
    auto expected = render(draw, nil, 0);
    auto instanced = k.meshPackedSkin ? render(visible, nil, 0) : std::vector<uint32_t>{};
    if (k.meshPackedSkin && instanced == expected)
        throw std::runtime_error("empty packed override reference");
    if (!directOnly && (second == expected || second[height / 2 * width + 3 * width / 4] >= 0x3f800000u))
        throw std::runtime_error("invalid large mesh reference");
    if (first == expected || first[height / 2 * width + width / 4] >= 0x3f800000u)
        throw std::runtime_error("invalid small mesh reference");
    for (auto x : {width / 4, 3 * width / 4})
        if (expected[height / 2 * width + x] >= 0x3f800000u)
            throw std::runtime_error("empty indexed mesh reference");
    if (testAlpha) {
        // Negative control: the same indexed geometry must lose precisely the low-alpha samples.
        auto inputs = alphaBindings;
        inputs.threshold = positiveThreshold;
        auto masked = render(draw, nil, 0, 0, &inputs);
        if (masked == expected)
            throw std::runtime_error("positive cascade alpha cutoff discarded nothing");
        float cutoff = std::bit_cast<float>(inputs.threshold[1]);
        for (unsigned i = 0; i < masked.size(); ++i)
            if (masked[i] != (alphaTexel(i) / 255.f < cutoff ? 0x3f800000u : expected[i]))
                throw std::runtime_error("cascade alpha mask mismatch at pixel " + std::to_string(i));
    }
    for (uint32_t mode : {0u, 1u, 2u}) {
        std::vector<uint32_t> vertices(32 + count * 3);
        vertices[0] = (128u << 7) | (12u << 3);
        for (unsigned j = 0; j < 3; ++j) {
            float scale = j == 2 ? 0x1p-14f : 0x1p-22f;
            vertices[24 + j] = std::bit_cast<uint32_t>(-1.f - float(17 + j) * scale);
            vertices[28 + j] = std::bit_cast<uint32_t>(scale);
        }
        vertices[27] = mode;
        for (unsigned i = 0; i < count; ++i) {
            auto [u, v, w] = coords[i];
            // Invert ZYX, YZX and XYZ so each mode must produce the same image.
            uint32_t x = ((mode == 2 ? u : w) << 15) + 17;
            uint32_t y = ((mode == 1 ? u : v) << 15) + 18;
            uint32_t z = ((mode == 0 ? u : mode == 1 ? v : w) << 7) + 19;
            unsigned off = 32 + (count - 1 - i) * 3;
            vertices[off] = (x << 8) | (y & 255u);
            vertices[off + 1] = (y >> 8) | (z << 16);
        }
        auto checkParameters = [&](const native::MeshDraw &grid, std::span<const float> transforms,
                                   native::MeshRemap mapping, native::SkinBindings skin,
                                   native::MeshSelection selection) {
            // Place each elided read for ID count-1 exactly at the end of the original view.
            auto attribute = [&](unsigned stride, unsigned bytes, unsigned format) {
                uint32_t base = vertices.size() * sizeof(uint32_t) - (count - 1) * stride - bytes;
                return (base << 7) | (stride << 3) | format;
            };
            // Poison absent streams: Depth reads neither, LinearDepth only reads UVs.
            vertices[1] = vertices[3] = UINT32_MAX;
            if (hasParameters && !k.meshNoUV)
                vertices[3] = mode == 0 ? attribute(8, 8, 2) : attribute(8, 4, 0);
            if (k.meshCascade)
                vertices[1] = mode == 1 ? attribute(4, 4, 6) : attribute(4, 16, 0);
            auto observed = grid;
            observed.unobservedParameters = false;
            if (draw.unobservedParameters && k.meshThreads(observed, geometry, vertices, transforms, view,
                                                           mapping, origin, skin, selection))
                throw std::runtime_error("accepted observed mesh parameters");
            if (k.meshLinear && k.meshThreads(grid, geometry, vertices, transforms, view, mapping,
                                              std::span(origin).first(55), skin, selection))
                throw std::runtime_error("accepted truncated linear origin");
            for (unsigned slot : {1u, 3u}) {
                if (vertices[slot] == UINT32_MAX)
                    continue;
                auto outside = vertices;
                outside[slot] += 4u << 7;
                if (k.meshThreads(grid, geometry, outside, transforms, view, mapping, origin, skin,
                                  selection))
                    throw std::runtime_error("accepted out-of-bounds mesh attribute");
            }
        };
        native::MeshSelection selection;
        if (mappedObjects)
            selection = {objectIDs, visibility};
        if (k.meshSelected) {
            auto single = repeated, mixed = repeated, hidden = reversed;
            single.groups = hidden.groups = 1;
            mixed.groups = 3;
            // Even the masked instance must fetch the original parameters in bounds.
            checkParameters(hidden, objects, remap, {}, selection);
            auto threads = [&](const native::MeshDraw &grid, const native::MeshRemap &mapping) {
                return k.meshThreads(grid, geometry, vertices, objects, view, mapping, origin, {}, selection);
            };
            auto alternate = mixed, shifted = mixed;
            alternate.root |= 1u << 27;
            shifted.root |= 1u << 29;
            auto negative = words;
            negative[66] |= 1u << 31;
            auto badRemap = remap;
            badRemap.words = negative;
            if (threads(draw, remap) || threads(alternate, remap) || threads(shifted, remap) ||
                threads(mixed, badRemap) ||
                k.meshThreads(mixed, geometry, vertices, objects, view, remap, origin, {},
                              {objectIDs.first(3), visibility}) ||
                k.meshThreads(hidden, geometry, vertices, objects, view, remap, origin, {},
                              {objectIDs, std::span(visibility).first(1)}) ||
                k.meshThreads(hidden, geometry, vertices, std::span(objects).first(objects.size() - 1), view,
                              remap, origin, {}, selection))
                throw std::runtime_error("accepted unsafe selected mesh draw");
            auto packed = buffer(vertices);
            auto checkSelection = [&](const native::MeshDraw &grid, unsigned groupWidth,
                                      const auto &reference) {
                auto n = threads(grid, remap);
                if (n != groupWidth || render(grid, packed, n) != reference)
                    throw std::runtime_error("selected mesh depth mismatch for mode " + std::to_string(mode));
            };
            checkSelection(single, 32, first);
            checkSelection(mixed, 128, expected);
            checkSelection(reversed, 128, second);
            checkSelection(hidden, 32, std::vector<uint32_t>(width * height, 0x3f800000u));
            continue;
        }
        auto checkInputs = [&](native::SkinBindings skin) {
            auto invalid = reversed;
            if (k.meshPackedSkin)
                invalid.root = 1u << 29;
            if (k.meshThreads(invalid, geometry, vertices, transforms, view, {}, origin, skin, selection) ||
                k.meshThreads(draw, badIndex, vertices, transforms, view, {}, origin, skin, selection) ||
                k.meshThreads(draw, geometry, vertices, transforms.first(15), view, {}, origin, skin,
                              selection) ||
                k.meshThreads(draw, std::span(geometry).first(geometry.size() - 1), vertices, transforms,
                              view, {}, origin, skin, selection) ||
                k.meshThreads(draw, geometry,
                              std::span(vertices).first(vertices.size() - (k.meshSkin ? 1 : 2)), transforms,
                              view, {}, origin, skin, selection) ||
                k.meshThreads(draw, geometry, vertices, transforms, std::span(view).first(view.size() - 1),
                              {}, origin, skin, selection))
                throw std::runtime_error("unexpected mesh draw contract");
        };
        auto checkDirect = [&](native::SkinBindings skin) {
            checkParameters(draw, transforms, {}, skin, selection);
            auto indirectGrid = draw;
            indirectGrid.directGrid = false;
            if (k.meshThreads(indirectGrid, geometry, vertices, transforms, view, {}, origin, skin,
                              selection) ||
                k.meshThreads(reversed, geometry, vertices, transforms, view, remap, origin, skin, selection))
                throw std::runtime_error("accepted unsafe direct-only mesh draw");
        };
        if (k.meshSkin) {
            // Interleave UNORM8x4 weights with positions. Append the complete original index
            // stream, including three inactive lanes, ending exactly at the view boundary.
            vertices[6] = (136u << 7) | (12u << 3);
            for (unsigned id = 0; id < count; ++id)
                vertices[34 + id * 3] = 0xff;
            const unsigned start = vertices.size();
            native::SkinBindings skin{palette, boneBase};
            if (k.meshPackedSkin)
                skin = {palette, boneBase, overrides, true};
            for (bool bytes : {true, false}) {
                unsigned stride = bytes ? 1 : 4;
                vertices[8] = (start * 4 << 7) | (stride * 4 << 3) | (bytes ? 5u : 0u);
                vertices.resize(start + count * stride, UINT32_MAX);
                for (unsigned id = 0; id < count; ++id)
                    vertices[start + id * stride] = (bytes ? 0xffffff00u : 0xabcd0000u) | (id & 1);
                checkDirect(skin);
                checkInputs(skin);
                auto threads = [&](const native::MeshDraw &grid, std::span<const uint32_t> stream) {
                    return k.meshThreads(grid, geometry, stream, transforms, view, {}, origin, skin,
                                         selection);
                };
                auto badWeight = vertices, badBone = vertices;
                badWeight[34] = 0x01fe;               // ID zero belongs to the second meshlet only.
                badBone[start] = bytes ? 2u : 0x100u; // Raw indices use all twelve low bits.
                auto shortPalette = skin, shortBase = skin;
                shortPalette.palette = skin.palette.first(palette.size() - 1);
                shortBase.base = skin.base.first(12);
                if (threads(draw, badWeight) || threads(small, badWeight) != 32 || threads(draw, badBone) ||
                    k.meshThreads(draw, geometry, vertices, transforms, view, {}, origin, shortPalette,
                                  selection) ||
                    k.meshThreads(draw, geometry, vertices, transforms, view, {}, origin, shortBase,
                                  selection))
                    throw std::runtime_error("unexpected skinned mesh draw contract");
                auto packed = buffer(vertices);
                auto smallThreads = threads(small, vertices), mixedThreads = threads(draw, vertices);
                if (smallThreads != 32 || mixedThreads != 128 ||
                    render(small, packed, smallThreads) != first ||
                    render(draw, packed, mixedThreads) != expected)
                    throw std::runtime_error(std::string("skinned mesh depth mismatch for ") +
                                             (bytes ? "byte" : "raw") + " indices, mode " +
                                             std::to_string(mode));
                if (k.meshPackedSkin) {
                    auto masked = visible;
                    masked.groups += 2;
                    auto inexact = skin, shortOverrides = skin;
                    inexact.exactReciprocal = false;
                    shortOverrides.overrides = skin.overrides.first(63);
                    if (k.meshThreads(draw, geometry, vertices, objects, view, {}, origin, inexact,
                                      selection) ||
                        k.meshThreads(masked, geometry, vertices, objects, view, {}, origin, shortOverrides,
                                      selection) ||
                        k.meshThreads(masked, geometry, vertices, objects, view, {}, origin, skin,
                                      {objectIDs.first(2), visibility}) ||
                        k.meshThreads(masked, geometry, vertices, objects, view, {}, origin, skin,
                                      {objectIDs, std::span(visibility).first(1)}))
                        throw std::runtime_error("accepted unsafe packed skin draw");
                    for (auto grid : {visible, masked}) {
                        auto n = threads(grid, vertices);
                        if (n != 128 || render(grid, packed, n) != instanced)
                            throw std::runtime_error("packed skin depth mismatch for " +
                                                     std::to_string(grid.groups) + " groups, mode " +
                                                     std::to_string(mode));
                    }
                }
            }
            continue;
        }
        if (directOnly)
            checkDirect({});
        checkInputs({});
        auto smallThreads = k.meshThreads(small, geometry, vertices, object, view, {}, origin);
        auto mixedThreads = k.meshThreads(draw, geometry, vertices, object, view, {}, origin);
        if (smallThreads != 32 || mixedThreads != 128)
            throw std::runtime_error("unexpected mesh thread count");
        auto packed = buffer(vertices);
        if (render(small, packed, smallThreads) != first)
            throw std::runtime_error("small mesh depth mismatch for mode " + std::to_string(mode));
        if (render(draw, packed, mixedThreads) != expected)
            throw std::runtime_error("mixed mesh depth mismatch for mode " + std::to_string(mode));
        if (k.meshLinear)
            continue;
        if (testAlpha) {
            for (auto linked : {small, draw}) {
                linked.noFragment = false;
                linked.unobservedParameters = false;
                auto threads = [&](const native::AlphaBindings &inputs) {
                    return native::meshAlphaThreads(k, *alpha, linked, geometry, vertices, object, view,
                                                    inputs);
                };
                if (threads(alphaBindings))
                    throw std::runtime_error("accepted unverified cascade alpha link");
                // Assume independently verified linkage, finite center UVs and late, unobserved sampling.
                // The indexed oracle supplies synthetic UVs, not the original attribute decoding.
                linked.verifiedAlphaLink = true;
                auto inputs = alphaBindings;
                inputs.threshold = positiveThreshold;
                if (threads(inputs))
                    throw std::runtime_error("accepted positive cascade alpha cutoff");
                for (auto cutoff : {std::span(alphaThreshold), std::span(negativeThreshold)}) {
                    inputs.threshold = cutoff;
                    auto groupWidth = threads(inputs);
                    if (groupWidth != (linked.groups == 1 ? 32u : 128u))
                        throw std::runtime_error("unexpected cascade alpha thread count");
                    auto reference = render(linked, nil, 0, 0, &inputs);
                    if (render(linked, packed, groupWidth) != reference)
                        throw std::runtime_error("cascade alpha depth mismatch for mode " +
                                                 std::to_string(mode));
                }
            }
            continue;
        }
        auto remapThreads = [&](const native::MeshDraw &grid, const native::MeshRemap &mapping) {
            return k.meshThreads(grid, geometry, vertices, object, view, mapping);
        };
        auto badWords = words;
        badWords[129] = 2;
        auto wrongHeap = remap, wrongOffset = remap, shortHeap = remap, wrongFormat = remap;
        auto truncated = remap, badID = remap;
        --wrongHeap.heapRoot;
        wrongOffset.descriptorOffset -= 32;
        --shortHeap.heapBytes;
        wrongFormat.identityR32Uint = false;
        truncated.words = std::span(words).first(129);
        badID.words = badWords;
        for (const auto &invalid : {wrongHeap, wrongOffset, shortHeap, wrongFormat, truncated, badID})
            if (remapThreads(reversed, invalid))
                throw std::runtime_error("accepted invalid mesh remap");
        auto checkRemap = [&](const native::MeshDraw &grid, unsigned width, const auto &reference) {
            auto threads = remapThreads(grid, remap);
            if (threads != width || render(grid, packed, threads) != reference)
                throw std::runtime_error("remapped mesh mismatch for mode " + std::to_string(mode));
        };
        checkRemap(repeated, 32, first);
        checkRemap(large, 128, second);
        checkRemap(reversed, 128, expected);
    }
}
void meshDepth(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    enum class Layout { Projective, Affine, Cascade, LinearDepth, Depth };
    constexpr struct {
        const char *path, *sha;
        Layout layout;
        unsigned vertexRoot, meshlets, skinPalette = 0, skinObject = 0;
        unsigned selectedIDs = 0, selectedView = 0;
    } programs[] = {
        {"0d/0d437e1790b1959ed921d29e0ee2677920c0038d5c63163fe0025a44b30b8fce.bin",
         "b1935b3570dd4d0b9aceb3d341687e7750df32ea20568089d23c7614cec91844", Layout::Projective, 11, 64},
        {"61/6147414a47c716d2a6dd7307e77b9284437cb3194b931987d4d9273e79e7a245.bin",
         "a56870cc3ad489e3b2aab187e8d699c3c80a14b7a18e9ef5712e4a40f2b6d2a6", Layout::Affine, 11, 32},
        {"51/51ac2cddc9a90c46559a3ade03878e64267f9aac3264e87a76baad0ac212965d.bin",
         "4c635f7d813053e02d0aa61f60a40f7b2adab2d16b075a9f1b1e94abed335f8a", Layout::Affine, 10, 32},
        {"32/32f670d4894b0ecd41b45f57f38d89ff5a5c70c196e7e43d5610ccb07496a904.bin",
         "26b853a4d7b751759b4556ef2b3bea632220268e4b0b126351e07f629768295d", Layout::Cascade, 10, 64},
        {"a4/a459a9fcc203bda929d42919a7eecd232330672c41e79db922bb29c8bbb40e19.bin",
         "e1aac639409c58618a00ccf42951f779a893f5355dcb88fdc8a75b554aa3d2e3", Layout::Cascade, 11, 64},
        {"9e/9e1ee0dd6f5cfd3da787d02fffa8dd27551b050690cbdb576c1af4a5c36087d3.bin",
         "51302acab3a8a0c9bf0055b76157b4489031b22ffbbabec5930f467b87c4e01b", Layout::LinearDepth, 11, 32},
        {"59/592bb3685a5fc043c55161590ee1ef82b3d68260801a75e5180726c975187d99.bin",
         "ae7ae86e1f5ae81e22c0d762d8fcccb25feeb45b713cdb93c9fb3005ff13f4ee", Layout::Depth, 11, 0},
        {"61/614c41c3a24dfe63cfaf9e607dc39a1537940b1e06b19122b7e326353015352d.bin",
         "d614aa0c6ff3808893853f290b35e09dc86f9c158ddce4a54a9e1552f936ebb0", Layout::Projective, 11, 64, 128,
         128},
        {"57/573dc0116b4efb022f91019208e0394c16e076e0bd5522a404a32845cacddeb8.bin",
         "518f3d381f505cf155fbdc34254d1f633448b68bcc0b5b8a0314395616a89848", Layout::Projective, 11, 32, 64,
         64},
        {"0c/0c10d777fc2853903b337bb4232de9b8cd9c7b55b2d123b5c9cefb4a9abdce68.bin",
         "fc42d366ba56a172dbf598176a9f35e80dc6b6d2eb6ef263b0026a08067084bb", Layout::Projective, 10, 32, 64,
         64},
        {"95/95077ed39ae8a0101e0f4e88cc9594f864125bddd55f83da8c4f5ea16c533b8c.bin",
         "072d28d035fcba06ff25520776693ef52e7fd51a2df4feae2b55011eabf5182e", Layout::Affine, 11, 64, 128,
         128},
        {"50/507c7f9f4fa483ba1b591992264e12bdcb73f29605af1c8134916171418c485c.bin",
         "8b0835ec600ea21b9a69e6f9ebe83990223b249a4cb19c69707b2c85488e3d1e", Layout::LinearDepth, 11, 32, 160,
         64},
        {"68/6879167529f2f22692b092139316f48a8a2e83f6cd6c3983dc11b40a29fda71a.bin",
         "d1b3c505010239ee887594bff1467bc764b6340dbd397ceea125a59380dc5027", Layout::Cascade, 10, 64, 64, 96},
        {"03/0385670703a43b567db158945626206edb88535aaaa4336c84ecd4f2246321ec.bin",
         "efbcd389ff169f8598f7d0b9da000d17218a43b8c6dea19216e3ed0640ccfbff", Layout::Affine, 11, 96, 0, 0,
         160, 256},
        {"66/66c8e4889af6d2dae4c2f545a627f9fcc362f6c06e2f9469fa96cff163c252e0.bin",
         "1582d6a3729b9ce1df93831ccd4aa87a4452bed26d213c36fee0adeff9629870", Layout::LinearDepth, 11, 64, 0,
         0, 96, 192},
        {"68/6895da77ea379f23f132f3f1979886f5b220ac9326f89bf0bc56b09bd902dae7.bin",
         "85c1b4c562e63a51a3479adbdb15d2d9e9d0deff1055e34f6dab8a7ac4861850", Layout::Cascade, 10, 96, 0, 0,
         128, 192},
        {"95/9551fb365d568b7a1960dd80632e907bd203c5cacbfdb84060e09ab1490f5dd8.bin",
         "dbaffa11b46937adc1cf6350fdff65ba361ead9348ea016b12e8a30d73d0347b", Layout::Affine, 11, 160, 64, 128,
         256, 320},
        {"50/50f057b61a596d6a798a90e8a724c02e6439422243b038fe341cb9c6383168f0.bin",
         "12cec1376f77ef63e91471ce1b3deb3fde3a748cda32d6fe944b172d94491008", Layout::LinearDepth, 11, 64, 160,
         32, 128, 224},
        {"03/03ffbde4886f14eb22d487cf53f7643412cd073c83b60edef4226ce47be8c259.bin",
         "3b2a59a7afc5cee9ef9e15c4c453333b087ebf2f7126a8ee8bdb8ab7cf1ef87f", Layout::Cascade, 10, 96, 64, 64,
         160, 224},
    };
    for (auto [path, sha, layout, vertexRoot, meshlets, skinPalette, skinObject, selectedIDs, selectedView] :
         programs)
        @autoreleasepool {
            auto bytes = native::read(root / path);
            if (native::digest(bytes) != sha)
                throw std::runtime_error(std::string("unexpected mesh fixture: ") + path);
            auto k = native::compile(bytes, {});
            bool skin = skinObject != 0; // Skinned layouts supply explicit palette and object offsets.
            bool affine = layout != Layout::Projective;
            bool cascade = layout == Layout::Cascade;
            bool noUV = layout == Layout::Depth;
            bool linear = layout == Layout::LinearDepth || noUV;
            bool packedSkin = skin && selectedIDs;
            bool selected = !skin && selectedIDs;
            unsigned object = selected ? meshlets - 32 : skin ? skinObject : meshlets + (affine ? 32u : 64u);
            unsigned view = selectedIDs ? selectedView : object + 32;
            if (k.route != native::Route::Mesh || k.meshAffine != affine || k.meshCascade != cascade ||
                k.meshLinear != linear || k.meshNoUV != noUV || k.meshVertexRoot != vertexRoot ||
                k.meshSkin != skin || k.meshConstantRoot != (skin && !packedSkin ? 0u : vertexRoot + 2) ||
                k.meshSelected != selected || k.meshPackedSkin != packedSkin ||
                k.meshIndirectSource.empty() != (cascade || linear || skin || selected) ||
                (packedSkin && k.meshOverrides != native::Binding{9, selectedIDs - 32, 4}) ||
                (selectedIDs && (k.meshObjectIDs != native::Binding{9, selectedIDs, 4} ||
                                 k.meshVisibility != native::Binding{9, selectedIDs + 32, 4})) ||
                (skin && (k.meshPalette != native::Binding{8, skinPalette, 48} ||
                          k.meshBoneBase != native::Binding{9, 0, 52})) ||
                k.meshlets != native::Binding{9, meshlets, 1} ||
                k.meshObject != native::Binding{9, object, 64} ||
                k.meshView != native::Binding{9, view, linear ? 528u : 416u} ||
                (linear && k.meshOrigin != native::Binding{9, view + 32, 224}))
                throw std::runtime_error(std::string("unexpected mesh specialization: ") + path);
            checkMeshDepth(device, queue, k, root);
            printf("%.12s: direct%s 32/128-thread draws matched indexed depth in all modes\n", path + 3,
                   packedSkin ? " packed skinned (fallback, override and masked)"
                   : selected ? " selected (visible and masked)"
                   : skin     ? " skinned (byte and raw indices)"
                   : cascade  ? " and sampled alpha (922686a34c7b)"
                   : linear   ? " linear"
                              : " and remapped");
        }
}
void tileFills(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    // Literal words from the four original image stores, independent of the Metal lowering.
    constexpr struct {
        const char *path, *sha;
        uint32_t bits;
        bool guarded, based;
    } programs[] = {
        {"7c/7cd148448c6f5f5ef5c1334397f3b13eb032661dbb576c47d94e391779c41fb8.bin",
         "a6acef28001f4fe40d2ae8afc6b3c1b847ed418052fcb5402666fb3ec454b988", 0u, false, false},
        {"73/73bff42d583e64fd965abb3b0adfdb5dfd3e3396f3bddca960a479c08570f86b.bin",
         "57c67bec537ce85e0edee7f57b21959155c00a196865c39e38839b6f0c1b4874", 0x3f008081u, false, false},
        {"aa/aa1b3f9d32f16240a3001fd0d61c4d4e717afbff1cf333b81e4334579e5b7291.bin",
         "8106fdb8e367fefcd26765447e924a0b97b0c4328e87fa560f8cf0e67803f9c1", 0x3b808081u, false, true},
        {"75/75dc007a3ece4f08246eac1a2b3dddfae2d529844a5579a0ef60b83e0ab73271.bin",
         "925c165f7406a560cb84d6f1eb56fa2893fad0c0d641e959a24e08c5a2e638b7", 0x3f018182u, false, true},
        {"d6/d650520811a54b130a9a362b4018ce52603975af7692db5739927f7215b4e5c3.bin",
         "0e96362d67fb3b4cc7eda1689e5bab41929f974289cef10365f00e2e1e684251", 0u, true, false},
        {"d0/d042b7d14bd179f0d29938a7f8c4da3b341e1a47a8ba37e773be559e63d1307d.bin",
         "e24cca4bf62daaa78347a9ccfd157773d9e503824e4541f79784749075180fe0", 0x3f008081u, true, false},
        {"d6/d6328cc01ebc602684da35ff74d86844e598850c55b36aaa9147719f2667e63c.bin",
         "0233b296e1b5fcefb568ecb4292eecfe879adc226a798df46b833299e18e4e70", 0x3b808081u, true, true},
        {"7d/7d214b57f5f65a78efdf8be4c24e03519b4ff99d91394b64fca744842b715f29.bin",
         "105122eced51926948d1f5eb0a6791aa2d59b1af10dee3ac15970a94eb6585ff", 0x3f018182u, true, true},
    };
    for (auto [path, sha, bits, guarded, based] : programs)
        @autoreleasepool {
            auto bytes = native::read(root / path);
            if (native::digest(bytes) != sha)
                throw std::runtime_error(std::string("unexpected tile program: ") + path);
            auto k = native::compile(bytes, {});
            auto uniform = based ? native::Binding{5, 64, 28} : native::Binding{};
            if (k.route != native::Route::Metal || !k.tileFill || k.tileBits != bits ||
                k.guarded != guarded || k.input != native::Binding{5, 0, 4} ||
                k.output != native::Binding{5, 32, 16} || k.uniform != uniform)
                throw std::runtime_error(std::string("unexpected tile contract: ") + path);
            auto pipeline = native::compileMetal(device, k.source);
            if (pipeline.state.maxTotalThreadsPerThreadgroup < 256)
                throw std::runtime_error("insufficient tile group capacity");
            // Low/high halves select tile X/Y. The based variants must skip a valid decoy at (1,1).
            std::vector<uint32_t> indices{0x00020003, 0x00010000, 2, 3, 0x00020001};
            const unsigned groups = indices.size();
            std::vector<uint32_t> params;
            if (based) {
                indices.insert(indices.begin(), 0x00010001);
                params.resize(7);
                params[6] = 2;
                if (k.acceptsTiles(64, 48, 0, groups, indices, params))
                    throw std::runtime_error("accepted tile list overrun");
                params[6] = 1;
            }
            auto tiles = [device newBufferWithBytes:indices.data()
                                             length:indices.size() * sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
            if (!tiles)
                throw std::runtime_error("missing tile list");
            auto invalid = indices;
            invalid.back() = invalid[invalid.size() - 2];
            if (k.acceptsTiles(64, 48, 0, groups, invalid, params))
                throw std::runtime_error("accepted duplicate tile");
            invalid.back() = 4;
            if (k.acceptsTiles(64, 48, 0, groups, invalid, params))
                throw std::runtime_error("accepted outside tile origin");
            for (auto [w, h] : {std::pair{64u, 48u}, std::pair{53u, 37u}}) {
                // Clip the last column, last row and corner independently.
                bool allowed = guarded || w == 64;
                if (k.acceptsTiles(w, h, 0, groups, indices, params) != allowed)
                    throw std::runtime_error(std::string("unexpected tile eligibility: ") + path);
                if (!allowed)
                    continue;
                auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                               width:w
                                                                              height:h
                                                                           mipmapped:NO];
                desc.storageMode = MTLStorageModeShared;
                desc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
                auto dst = [device newTextureWithDescriptor:desc];
                if (!dst)
                    throw std::runtime_error("missing tile target");
                auto region = MTLRegionMake2D(0, 0, w, h);
                std::vector<uint32_t> words(w * h * 4);
                for (unsigned i = 0; i < words.size(); ++i)
                    words[i] = 0x40000000u + i;
                [dst replaceRegion:region mipmapLevel:0 withBytes:words.data() bytesPerRow:w * 16];
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline.state];
                [enc setBuffer:tiles offset:0 atIndex:0];
                [enc setTexture:dst atIndex:1];
                if (based)
                    [enc setBytes:params.data() length:uniform.step atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted)
                    throw std::runtime_error(std::string("tile dispatch failed: ") + path);
                [dst getBytes:words.data() bytesPerRow:w * 16 fromRegion:region mipmapLevel:0];
                for (unsigned i = 0; i < words.size(); ++i) {
                    unsigned x = i / 4 % w / 16, y = i / 4 / w / 16;
                    bool filled = (y == 0 && x >= 2) || (y == 1 && x == 0) || (y == 2 && (x == 1 || x == 3));
                    if (words[i] != (filled ? bits : 0x40000000u + i))
                        throw std::runtime_error("tile mismatch at word " + std::to_string(i) + ": " + path);
                }
                native::ClearPass full{.fullViewport = true,
                                       .fullScissor = true,
                                       .fullRenderArea = true,
                                       .solidRasterization = true,
                                       .unconditionalCoverage = true,
                                       .onlyDraw = true,
                                       .unobserved = true,
                                       .exclusiveTarget = true,
                                       .store = true,
                                       .singleLayer = true,
                                       .noAlphaToOne = true,
                                       .renderableRGBA32Float = true};
                if (k.tileClear(w, h, 0, groups, indices, params, full))
                    throw std::runtime_error("accepted sparse clear");
                std::vector<uint32_t> all;
                if (based)
                    all.push_back(UINT32_MAX);
                for (unsigned y = 0; y < 3; ++y)
                    for (unsigned x = 0; x < 4; ++x)
                        all.push_back((y << 16) | x);
                auto value = k.tileClear(w, h, 0, 12, all, params, full);
                if (!value)
                    throw std::runtime_error("rejected complete tile grid");
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                auto color = pass.colorAttachments[0];
                color.texture = dst;
                color.loadAction = MTLLoadActionClear;
                color.clearColor = MTLClearColorMake(*value, *value, *value, *value);
                color.storeAction = MTLStoreActionStore;
                auto clear = [queue commandBuffer];
                [[clear renderCommandEncoderWithDescriptor:pass] endEncoding];
                [clear commit];
                [clear waitUntilCompleted];
                [dst getBytes:words.data() bytesPerRow:w * 16 fromRegion:region mipmapLevel:0];
                if (clear.status != MTLCommandBufferStatusCompleted ||
                    !std::ranges::all_of(words, [&](auto v) { return v == bits; }))
                    throw std::runtime_error("tile clear mismatch");
            }
        }
    printf("%zu tile fills matched exact colors, clipped edges and untouched cells\n", std::size(programs));
}
void floatExpressions(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    // Runtime operands: the rounded product is 1, but fused subtraction retains -2^-26.
    constexpr float a = 1.f + 0x1p-13f, b = 1.f - 0x1p-13f, x = -3.75f;
    constexpr float product = a * b;
    constexpr std::array inputs{a, b, -1.f, -0.f, x};
    auto bits = [](float f) { return std::bit_cast<uint32_t>(f); };
    auto expr = [](const char *op, std::initializer_list<std::string> args, unsigned abs = 0,
                   unsigned neg = 0) {
        auto value = native::floatExpression(op, args, abs, neg, 0, false);
        if (!value)
            throw std::runtime_error(std::string("missing float expression: ") + op);
        return *value;
    };
    std::string source = "// native:math-safe\n#include <metal_stdlib>\nusing namespace metal;\n";
    source += native::orderedFloatHelpers;
    source += R"(kernel void specialized(constant uint *v [[buffer(0)]], device uint *out [[buffer(1)]]) {
)";
    std::vector<uint32_t> expected;
    auto emit = [&](const std::string &value, uint32_t reference) {
        source += "    out[" + std::to_string(expected.size()) + "] = " + value + ";\n";
        expected.push_back(reference);
    };
    emit(expr("v_med3_f32", {"0x80000000u", "0u", "v[0]"}), bits(0.f));
    emit(expr("v_med3_f32", {"v[2]", "0u", "0x80000000u"}), bits(-0.f));
    emit(expr("v_min_f32", {"0x80000000u", "0u"}), bits(-0.f));
    emit(expr("v_max_f32", {"0x80000000u", "0u"}), bits(0.f));
    emit(expr("v_mul_legacy_f32", {"v[3]", "v[0]"}), bits(0.f));
    emit(expr("v_mul_f32", {"v[3]", "v[0]"}), bits(-0.f));
    emit(expr("v_add_f32", {"v[4]", "v[2]"}, 3, 1), bits(-std::abs(x) + 1.f));
    emit(expr("v_fma_f32", {"v[0]", "v[1]", "v[2]"}), bits(std::fma(a, b, -1.f)));
    emit(expr("v_add_f32", {expr("v_mul_f32", {"v[0]", "v[1]"}), "v[2]"}), bits(product - 1.f));
    emit(expr("v_cmp_lt_f32", {"v[4]", "v[2]"}), x < -1.f);
    emit(expr("v_cmp_lt_f32", {"v[2]", "v[4]"}), -1.f < x);
    emit(expr("v_cvt_i32_f32", {"v[4]"}), std::bit_cast<uint32_t>(int32_t(x)));
    auto pipeline = native::compileMetal(device, source + "}\n");
    auto output = [device newBufferWithLength:std::span(expected).size_bytes()
                                      options:MTLResourceStorageModeShared];
    if (!output)
        throw std::runtime_error("missing float expression buffer");
    auto actual = static_cast<uint32_t *>(output.contents);
    std::fill_n(actual, expected.size(), 0xdeadbeefu);
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline.state];
    [enc setBytes:inputs.data() length:sizeof(inputs) atIndex:0];
    [enc setBuffer:output offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("float expression dispatch failed");
    for (unsigned i = 0; i < expected.size(); ++i)
        if (actual[i] != expected[i])
            throw std::runtime_error("float expression mismatch at word " + std::to_string(i));
    printf("%zu safe float expressions matched CPU bits\n", expected.size());
}
void computeFlow(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    // Descriptor offsets in original memory-site order, not sorted by table position.
    struct Slot {
        native::Binding binding;
        unsigned words;
        bool write, typed = false;
        std::span<const uint32_t> input{};
    };
    auto check = [&](const char *path, const char *sha, std::span<const uint32_t> constants, unsigned blocks,
                     unsigned groups, unsigned threads, std::initializer_list<Slot> slots,
                     std::initializer_list<unsigned> counts, const auto &reference,
                     bool verifiedLoop = false) {
        auto bytes = native::read(root / path);
        if (native::digest(bytes) != sha)
            throw std::runtime_error(std::string("unexpected flow fixture: ") + path);
        native::Coverage graph;
        auto k = native::compile(bytes, constants, native::Reduction::Direct, &graph);
        if (k.route != native::Route::Metal || k.flow.size() != slots.size() || k.threads != threads ||
            k.rows != 1 || graph.blocks.size() != blocks || k.flowLoop != verifiedLoop)
            throw std::runtime_error(std::string("unexpected flow specialization: ") + path);
        auto pipeline = native::compileMetal(device, k.source);
        if (threads > pipeline.state.maxTotalThreadsPerThreadgroup)
            throw std::runtime_error("insufficient flow group capacity");
        const native::FlowDispatch dispatch{.groups = {groups, 1, 1},
                                            .threads = {threads, 1, 1},
                                            .verifiedDescriptors = true,
                                            .immutableInputs = true,
                                            .boundedAddresses = true,
                                            .exclusiveWrites = true};
        for (auto count : counts) {
            std::vector<id<MTLBuffer>> buffers;
            std::vector<native::FlowView> views;
            std::vector<std::vector<uint32_t>> expected;
            for (auto [binding, words, write, typed, input] : slots) {
                unsigned slot = buffers.size();
                const auto &actual = k.flow[slot];
                if (actual.binding != binding || actual.write != write || actual.typed != typed)
                    throw std::runtime_error(std::string("unexpected flow binding: ") + path);
                auto &data = expected.emplace_back(words);
                for (unsigned i = 0; i < words; ++i)
                    data[i] = 0xa0000000u | (slot << 24) | i;
                if (!input.empty()) {
                    if (write || input.size() != words)
                        throw std::runtime_error("invalid flow input");
                    std::ranges::copy(input, data.begin());
                }
                if (binding == native::Binding{4, 128, 0}) // CBV count, loaded in blocks 1 and 4.
                    data[140 / 4] = count;
                auto buffer = [device newBufferWithBytes:data.data()
                                                  length:words * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];
                if (!buffer)
                    throw std::runtime_error("missing flow buffer");
                buffers.push_back(buffer);
                views.push_back({buffer.gpuAddress, buffer.length, typed});
            }
            reference(expected, count);
            auto launch = dispatch;
            if (verifiedLoop) {
                if (k.acceptsFlow(launch, views))
                    throw std::runtime_error("accepted flow loop without termination proof");
                launch.terminates = true;
            }
            if (!k.acceptsFlow(launch, views))
                throw std::runtime_error(std::string("rejected flow dispatch: ") + path);
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.state];
            for (unsigned i = 0; i < buffers.size(); ++i)
                [enc setBuffer:buffers[i] offset:0 atIndex:i];
            [enc dispatchThreadgroups:MTLSizeMake(launch.groups[0], 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error(std::string("flow dispatch failed: ") + path);
            // Include the frozen inputs, inter-record padding, inactive lanes and trailing guards.
            for (unsigned i = 0; i < buffers.size(); ++i) {
                auto actual = static_cast<const uint32_t *>(buffers[i].contents);
                for (unsigned j = 0; j < expected[i].size(); ++j)
                    if (actual[j] != expected[i][j])
                        throw std::runtime_error(std::string(path) + " flow mismatch at slot " +
                                                 std::to_string(i) + " word " + std::to_string(j) +
                                                 " count " + std::to_string(count));
            }
        }
        printf("%.12s: %u-block compute flow matched all buffers and guards\n", path + 3, blocks);
    };
    check("6a/6a00f3f2f3518924d4edaf0fd90998cde96bbc521b7efbf618a8d63eb44f81e3.bin",
          "b6468dc1c8078b7335b6c86014ab5fb0030d44640401ac62ad01289dbda526f5", {}, 7, 2, 32,
          {{{5, 64, 1}, 520, true}, {{5, 0, 1}, 520, true}, {{5, 32, 1}, 520, true}}, {32},
          [](auto &data, unsigned count) {
              // The second store tests a joined -1/0 flag from the first guard. Only IDs 0,1
              // reach the third store. Each record occupies eight words, not three.
              for (unsigned slot = 0; slot < 3; ++slot)
                  for (unsigned i = 0; i < (slot == 2 ? 2u : count); ++i) {
                      data[slot][8 * i] = 0;
                      data[slot][8 * i + 1] = data[slot][8 * i + 2] = 1;
                  }
          });
    check("13/1374616d04451041e86750c1617edd84c65ff43da92ca36bf43378e9221307fd.bin",
          "c2a53085f5b6a1c4da311738d3231c55c117203e78f698efc83323259f1f7d6d", {}, 7, 2, 1024,
          {{{4, 128, 0}, 40, false},
           {{4, 64, 4}, 8, true},
           {{4, 0, 4}, 40, true},
           {{4, 96, 4}, 2056, true},
           {{4, 32, 4}, 2056, true}},
          {0, 17, 1037, 2048}, [](auto &data, unsigned count) {
              // Lane zero and the first 32 lanes initialize the headers even for an empty list.
              data[1][0] = 0;
              data[2][0] = count;
              std::fill_n(data[2].begin() + 1, 32, 0u);
              for (unsigned i = 0; i < count; ++i) {
                  data[3][i] = i;
                  data[4][i] = UINT32_MAX;
              }
          });
    // The guarded copy uses root words 5,6,7 as source, destination and count in 16-byte records.
    constexpr std::array<uint32_t, 8> roots{0, 0, 0, 0, 0, 3, 7, 93};
    check("90/90cde7f4b4620dfed7819ed44abc0105580e38f56c082de01470f144b1d9bf1f.bin",
          "197af4616cb34b3a7913ab8b8591b6307de457592825226820c809c5f8b08faf", roots, 3, 2, 64,
          {{{4, 0, 16}, 544, false}, {{4, 32, 16}, 544, true}}, {roots[7]}, [&](auto &data, unsigned count) {
              std::copy_n(data[0].begin() + 4 * roots[5], 4 * count, data[1].begin() + 4 * roots[6]);
          });
    // ((root[6] + 49) << 4) | 8 addresses CBV byte 792. Each unit enables eight lanes.
    constexpr std::array<uint32_t, 7> smemRoots{};
    std::array<uint32_t, 199> cbv{};
    cbv[198] = 3;
    check("50/50e8544533433879473553a8b40f967a719c42cc07fa91cc042fce688bdb38a6.bin",
          "7cf2ed8de925a3d3da57e65cee35bf530ac1f40cbf18ac5e3ec3ed91fa7e44af", smemRoots, 3, 1, 64,
          {{{4, 4128, 0}, cbv.size(), false, false, cbv}, {{5, 0, 4}, 64, true, true}}, {24},
          [](auto &data, unsigned count) { std::fill_n(data[1].begin(), count, 0u); });
    // Two lanes read triples six words apart from the immutable UAV and subtract lane + 2*component.
    constexpr std::array<uint32_t, 9> uavRoots{0, 0, 0, 0, 0, 2, 0, 0, 1};
    constexpr std::array<uint32_t, 9> input{10, 20, 30, 0, 0, 0, 40, 50, 60};
    check("ab/abe16b564fbf47aad7016fd197c6037863c82c4253e306a54fea0ce1a81a581a.bin",
          "f9892838fbc6d78cffe1e1402a27d1bfad814b6d62ee4f3cc95169e077bd639c", uavRoots, 3, 1, 32,
          {{{4, 0, 4}, input.size(), false, true, input}, {{4, 32, 4}, 32, true, true}}, {6},
          [](auto &data, unsigned) {
              constexpr std::array<uint32_t, 6> result{10, 18, 26, 39, 47, 55};
              std::ranges::copy(result, data[1].begin());
          });
    // No data inputs. B3 and B6 each start s11 at zero and exit after +4 reaches 16.
    // B3 handles rows 0,2,4; B4 increments s9 and exits at 5. Otherwise B6 handles
    // rows 1,3 and B1 increments s9 again. Each inner iteration clears 16 R32Uint
    // words at 4*(80*group + 16*row + s11), giving disjoint 320-word group ranges.
    constexpr unsigned loopGroups = 2, cleared = loopGroups * 320;
    check(
        "ee/ee4d2ad5058141a18ac2217ea22222dc17655b28b0d698cda6261b289ac5551a.bin",
        "b3c79306fc683a913f73c180a03b0b8af11bb916e30cc580618a4257b201693c", {}, 9, loopGroups, 1,
        {{{4, 0, 4}, cleared + 8, true, true}}, {cleared},
        [](auto &data, unsigned count) { std::fill_n(data[0].begin(), count, 0u); }, true);
}
void flowImages(id<MTLDevice> device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    enum class Op { Mask, Copy, Conditional };
    constexpr struct {
        const char *path, *sha;
        Op op;
    } programs[] = {
        {"16/16a299aaa23d8bfb532304a55903af122902d234651024e751c99af8ed2c2aec.bin",
         "f4841fc45b12a0d90670ea92a82ae4a825c4ed78ba1840fc192f2f2b6e7a2440", Op::Mask},
        {"9d/9d31a7a37881cad773c48542c8b00b8410858e5e1cdeac54ae7acf82e7fc75c0.bin",
         "0e2f29f91f610bb4d5e1c01b4caa948e0944be8df8c6a7c5920cbdfd825604e0", Op::Copy},
        {"40/40652a3ede00185a48eed428e1f171dda4c7e838b92d82a5138924e8c938c7a8.bin",
         "7c1b72a132a3843f71cf6711c9d5472dacfdb94e5ff22879a7ce1db9ff98d9ca", Op::Conditional},
    };
    for (auto [path, sha, op] : programs)
        @autoreleasepool {
            auto bytes = native::read(root / path);
            if (native::digest(bytes) != sha)
                throw std::runtime_error(std::string("unexpected image flow fixture: ") + path);
            auto k = native::compile(bytes, {});
            bool mask = op == Op::Mask, copy = op == Op::Copy, fp = op == Op::Conditional;
            unsigned threads = copy ? 16 : 8, tile = copy ? 256 : 8;
            if (k.route != native::Route::Metal || k.flowLoop != copy || k.flowFP32 != fp ||
                k.threads != threads || k.rows != threads || k.flowTextures.size() != (mask ? 3u : 2u) ||
                k.flow.size() != unsigned(fp))
                throw std::runtime_error(std::string("unexpected image flow specialization: ") + path);
            // Each copy lane owns 16x16 texels: B2/B4 advance X by 8 until 16, B5 advances
            // Y by 2 until 16. Group bases are 256 apart. Pad both axes outside the grid.
            constexpr unsigned gx = 3, gy = 2;
            unsigned w = gx * tile, h = gy * tile, width = w + 3, height = h + 5;
            native::FlowDispatch dispatch{.groups = {gx, gy, 1},
                                          .threads = {threads, threads, 1},
                                          .verifiedDescriptors = true,
                                          .immutableInputs = true,
                                          .boundedAddresses = true,
                                          .exclusiveWrites = true,
                                          .verifiedFP32 = fp,
                                          .terminates = copy};
            // FP coordinates truncate 64 * coord * (3/256). These products are exact and
            // in range. The loaded bits are signed zero or finite normal, tested against zero.
            constexpr std::array<uint32_t, 8> params{
                std::bit_cast<uint32_t>(3.f / 256.f), 0, 0, 0, 0, 0, 0x1234abcdu, 0x87654321u};
            id<MTLBuffer> cbv = nil;
            std::vector<native::FlowView> views;
            if (fp) {
                if (k.flow[0].binding != native::Binding{4, 64, 0} || k.flow[0].write || k.flow[0].typed)
                    throw std::runtime_error("unexpected image flow CBV");
                cbv = [device newBufferWithBytes:params.data()
                                          length:sizeof(params)
                                         options:MTLResourceStorageModeShared];
                if (!cbv)
                    throw std::runtime_error("missing image flow CBV");
                views.push_back({cbv.gpuAddress, cbv.length, false});
            }
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                           width:width
                                                                          height:height
                                                                       mipmapped:NO];
            desc.storageMode = MTLStorageModeShared;
            auto region = MTLRegionMake2D(0, 0, width, height);
            Texture textures[3]{};
            std::vector<native::FlowTexture> images;
            std::vector<uint32_t> expected[3];
            // The mask writes +64 before +32. Texture and buffer slots are independent.
            const unsigned offsets[]{0, mask ? 64u : 32u, 32};
            for (unsigned slot = 0; slot < k.flowTextures.size(); ++slot) {
                auto &binding = k.flowTextures[slot];
                if (binding.binding != native::Binding{mask ? 5u : 4u, offsets[slot], 4} ||
                    binding.write != (slot != 0) || !binding.typed)
                    throw std::runtime_error(std::string("unexpected flow texture binding: ") + path);
                desc.usage = slot ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
                auto tex = textures[slot] = [device newTextureWithDescriptor:desc];
                if (!tex)
                    throw std::runtime_error("missing flow texture");
                images.push_back({tex.gpuResourceID._impl, width, height, true, true});
                auto &pixels = expected[slot];
                pixels.resize(width * height);
                for (unsigned i = 0; i < pixels.size(); ++i) {
                    constexpr std::array<float, 5> samples{0.f, -0.f, -3.25f, 0.125f, 1.f};
                    pixels[i] = slot ? 0xa0000000u | (slot << 24) | i
                                : fp ? std::bit_cast<uint32_t>(samples[i % samples.size()])
                                     : (i + 1) * 0x9e3779b9u;
                }
                [tex replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:width * 4];
            }
            if (!k.acceptsFlow(dispatch, views, images))
                throw std::runtime_error(std::string("rejected image flow: ") + path);
            auto pipeline = native::compileMetal(device, k.source);
            if (threads * threads > pipeline.state.maxTotalThreadsPerThreadgroup)
                throw std::runtime_error("insufficient image flow group capacity");
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.state];
            if (fp)
                [enc setBuffer:cbv offset:0 atIndex:0];
            for (unsigned i = 0; i < images.size(); ++i)
                [enc setTexture:textures[i] atIndex:i];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, threads, 1)];
            [enc endEncoding];
            [cb commit];
            for (unsigned y = 0; y < h; ++y)
                for (unsigned x = 0; x < w; ++x) {
                    unsigned i = y * width + x;
                    if (mask) {
                        expected[1][i] = expected[0][i] & 2u;
                        expected[2][i] = 0;
                    } else if (copy)
                        expected[1][i] = expected[0][i];
                    else if (expected[0][(3 * y / 4) * width + 3 * x / 4] & 0x7fffffffu)
                        expected[1][i] = params[6];
                }
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error(std::string("image flow dispatch failed: ") + path);
            if (fp && !std::equal(params.begin(), params.end(), static_cast<const uint32_t *>(cbv.contents)))
                throw std::runtime_error("modified image flow CBV");
            std::vector<uint32_t> actual(width * height);
            for (unsigned i = 0; i < images.size(); ++i) {
                [textures[i] getBytes:actual.data() bytesPerRow:width * 4 fromRegion:region mipmapLevel:0];
                if (actual != expected[i])
                    throw std::runtime_error(std::string(path) + " image flow mismatch at slot " +
                                             std::to_string(i));
            }
            printf("%.12s: image flow matched all texels, guards and inputs\n", path + 3);
        }
}
void run(id<MTLDevice> device, const std::filesystem::path &root, unsigned samples) {
    auto queue = [device newCommandQueue];
    if (!queue)
        throw std::runtime_error("no queue");
    floatExpressions(device, queue);
    computeFlow(device, queue, root);
    flowImages(device, queue, root);
    meshDepth(device, queue, root);
    constantFragments(device, queue, root, samples);
    columns(device, queue, root, samples);
    centers(device, queue, root, samples);
    imagePairs(device, queue, root);
    tileFills(device, queue, root);
    std::vector<Pass> passes;
    for (auto &test : cases) {
        auto bytes = native::read(root / test.path);
        if (native::digest(bytes) != test.sha)
            throw std::runtime_error("unexpected Xbox image program");
        uint32_t roots[7] = {0, 0, 0, 0, 0, 137, 93};
        auto k = native::compile(bytes, roots);
        if (k.single != test.single || k.guarded != (test.limitX != 0) || k.limitX != test.limitX ||
            k.limitY != test.limitY)
            throw std::runtime_error("unexpected mask bounds");
        if (k.channels != test.channels)
            throw std::runtime_error("unexpected channel mapping");
        passes.emplace_back(device, k);
    }
    // Two actual programs, synthetic dependency: RG -> RGRR, then R -> RRRR.
    // All resources are separate fresh allocations, never texture views.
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
            desc.usage |= MTLTextureUsageRenderTarget;
            auto dst = [device newTextureWithDescriptor:desc];
            if (!src || !tmp || !dst)
                throw std::runtime_error("missing texture");
            auto resource = [](Texture t, bool transient = false) {
                return native::ImageResource{t.gpuResourceID._impl, unsigned(t.width), unsigned(t.height),
                                             transient};
            };
            const native::ImageResource resources[] = {resource(src), resource(tmp, true), resource(dst)};
            const native::ImagePass graph[] = {{&passes[0].kernel, resources[0].id, resources[1].id},
                                               {&passes[1].kernel, resources[1].id, resources[2].id}};
            Pass fused(device, native::fuseImagePasses(resources, graph, 0));
            auto region = MTLRegionMake2D(0, 0, width, height);
            using Pixel = std::array<uint16_t, 4>;
            std::vector<Pixel> input(width * height), result(input.size());
            std::mt19937 rng(width);
            for (auto &p : input)
                for (auto &v : p)
                    v = rng();
            // Exercise every possible bit pattern folded by v_cmp_gt_f32.
            for (unsigned i = 0; i <= UINT16_MAX; ++i)
                input[i][0] = uint16_t(i);
            input[0] = {0, 65535, 1, 32768};
            [src replaceRegion:region mipmapLevel:0 withBytes:input.data() bytesPerRow:width * 8];
            const native::ClearPass full{.fullViewport = true,
                                         .fullScissor = true,
                                         .fullRenderArea = true,
                                         .solidRasterization = true,
                                         .unconditionalCoverage = true,
                                         .onlyDraw = true,
                                         .unobserved = true,
                                         .exclusiveTarget = true,
                                         .store = true,
                                         .singleLayer = dst.textureType == MTLTextureType2D,
                                         .noAlphaToOne = true,
                                         .renderableRGBA16Uint =
                                             dst.pixelFormat == MTLPixelFormatRGBA16Uint &&
                                             (dst.usage & MTLTextureUsageRenderTarget),
                                         .grid = {width, height, 1}};
            auto submit = [&](const Pass *single, bool clear = false) {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    if (clear) {
                        if (!single || !single->kernel.acceptsZeroClear(width, height, full))
                            throw std::runtime_error("ineligible zero clear");
                        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                        auto color = pass.colorAttachments[0];
                        color.texture = dst;
                        color.loadAction = MTLLoadActionClear;
                        color.clearColor = MTLClearColorMake(0, 0, 0, 0);
                        color.storeAction = MTLStoreActionStore;
                        [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
                    } else {
                        auto enc = [cb computeCommandEncoder];
                        if (single)
                            single->encode(enc, src, dst);
                        else {
                            passes[0].encode(enc, src, tmp);
                            passes[1].encode(enc, tmp, dst);
                        }
                        [enc endEncoding];
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                        throw std::runtime_error("image dispatch failed");
                    return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
                }
            };
            auto seed = [&] {
                std::fill(result.begin(), result.end(), Pixel{17, 19, 23, 29});
                [dst replaceRegion:region mipmapLevel:0 withBytes:result.data() bytesPerRow:width * 8];
            };
            auto check = [&](const Pass *single, const Case &test, bool clear = false) {
                seed();
                submit(single, clear);
                [dst getBytes:result.data() bytesPerRow:width * 8 fromRegion:region mipmapLevel:0];
                for (size_t i = 0; i < result.size(); ++i)
                    for (unsigned j = 0; j < 4; ++j) {
                        if ((test.single && i != 0) ||
                            (test.limitX && (i % width >= test.limitX || i / width >= test.limitY))) {
                            if (result[i] != Pixel{17, 19, 23, 29})
                                throw std::runtime_error("inactive pixel overwritten");
                            continue;
                        }
                        auto c = test.channels[j];
                        if (result[i][j] != (c == 4 ? 0 : input[i][c]))
                            throw std::runtime_error("image output mismatch");
                    }
            };
            // All cases run at the first resolution. Only launch full
            // original groups (1080 isn't a multiple of 16).
            const Pass *zero = nullptr;
            unsigned verified = 0;
            for (size_t i = 0; i < passes.size(); ++i) {
                const auto &k = passes[i].kernel;
                const auto &test = cases[i];
                bool groups = width % k.threads == 0 && height % k.rows == 0;
                bool expected = groups && !test.single && !test.limitX &&
                                test.channels == std::array<unsigned, 4>{4, 4, 4, 4};
                if (k.acceptsZeroClear(width, height, full) != expected)
                    throw std::runtime_error(std::string("zero clear eligibility mismatch: ") + test.path);
                if (groups)
                    check(&passes[i], test);
                if (expected) {
                    check(&passes[i], test, true);
                    ++verified;
                    if (!zero && k.threads == 8 && k.rows == 8)
                        zero = &passes[i];
                }
            }
            if (!zero || verified != (height == 1080 ? 5u : 6u))
                throw std::runtime_error("unexpected zero clear coverage");
            check(nullptr, cases[1]);
            check(&fused, cases[1]);
            auto measure = [&](auto run) {
                std::vector<double> baseline, candidate, gain;
                for (unsigned i = 0; i < samples + 5; ++i) {
                    double us[2];
                    for (unsigned j = 0; j < 2; ++j) {
                        bool alternate = (i + j) % 2;
                        us[alternate] = run(alternate);
                    }
                    if (i >= 5) {
                        baseline.push_back(us[0]);
                        candidate.push_back(us[1]);
                        gain.push_back(100 * (1 - us[1] / us[0]));
                    }
                }
                for (auto *v : {&baseline, &candidate, &gain})
                    std::sort(v->begin(), v->end());
                return std::array{baseline[samples / 2], candidate[samples / 2], gain[samples / 2],
                                  gain[(samples - 1) / 10], gain[(samples - 1) * 9 / 10]};
            };
            auto [separate, combined, gain, low, high] =
                measure([&](bool combine) { return submit(combine ? &fused : nullptr); });
            printf("%ux%u separate %.2f us fused %.2f us paired %+.1f%% [%+.1f,%+.1f] avoided %.2f MiB "
                   "logical traffic\n",
                   width, height, separate, combined, gain, low, high, width * height * 16. / 1048576);
            if (height >= 1080) {
                auto [compute, clear, savings, p10, p90] = measure([&](bool useClear) {
                    seed();
                    return submit(zero, useClear);
                });
                double kb = width * height * 8. / 1000;
                printf("%ux%u zero 8x8 compute %.2f us clear %.2f us paired %+.1f%% [%+.1f,%+.1f] "
                       "logical %.1f -> %.1f GB/s\n",
                       width, height, compute, clear, savings, p10, p90, kb / compute, kb / clear);
            }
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
