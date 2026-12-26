#include "archive.h"
#include "compiler.h"
#include <algorithm>
#include <bit>
#include <iostream>
#include <objc/runtime.h>
#include <random>

namespace {
using Device = id<MTLDevice>;
// Diagnostic getters only. Check availability and the complete Objective-C
// calling convention before invoking any undocumented selector.
template <typename T> void query(Device d, const char *name) {
    SEL sel = sel_registerName(name);
    Method method = class_getInstanceMethod(object_getClass(d), sel);
    if (!method || method_getNumberOfArguments(method) != 2)
        return;
    char type[32];
    method_getReturnType(method, type, sizeof type);
    if (strcmp(type, @encode(T)))
        return;
    @try {
        auto fn = reinterpret_cast<T (*)(id, SEL)>(method_getImplementation(method));
        std::cout << name << "=" << +fn(d, sel) << "\n";
    } @catch (NSException *) {
        printf("%s unavailable\n", name);
    }
}
struct Fixture {
    const char *path, *sha;
    unsigned stride;
};
constexpr Fixture fixtures[] = {
    {"61/61d8a116e56938ed8c5b8c96020280d2b1ffcd1be24877d4cdef537b20a45b19.bin",
     "adee9d4dd42d31895db40c5c103a7e5583f5f28127f60a18d4cfcd0e6f925285", 0},
    {"3e/3e7c51f5a390d0f025ea1c401b1f85f5343b7d619d78323ac035b87acabfc942.bin",
     "693fbad72ddaea236ec05e3a686f0bd5e74d6a845ec7aecd3147601dd714db94", 8},
    {"0b/0b55f84463e59abd8b5997c96e87c555bfe592171410c10c3fd976b989dc14ef.bin",
     "74ecaec5604bab502289f61af3bad616dbde84c7b92676c993ba38984d308f50", 1},
    {"05/05e074ad67e0d6d6464755000d45e1644191732fb2f2764dacc34497c816fdbf.bin",
     "5ca07c5fef8dc0d540bd06588e6b326008e70114e179c7d77e36ee26dee287ca", 1},
    {"d6/d6c823b136947b108c05c6a0411fda89c9c468437f55df8c4a6353279e5dced6.bin",
     "38b8f37cdb1e7bd553b930cfbfcea5be0978906091f3d1f8ff67bce3459f1353", 12},
    {"28/28153514665eb0adecb35a8a45fd3ec27d8439cad217b3708db0618b44f91812.bin",
     "2e3b959a0a0296c95bef47b177f9ffe3c3edf2959d4a484cbbd31738b6b76a9a", 4},
    {"36/362753554f3ad60b6afa7869bd10b01455ca99281385a62a7da482249f38f07f.bin",
     "da9fdb8e588f06820ccc9e7f7a130181409528c22602adad6faa7f97fd604aa7", 2},
    {"98/9854c48c240515f73b3ec0876e9c4a12495011ae85daedbaa423e7e1a607d95b.bin",
     "bd95648a1345a7b7037641878117bb02a71b660003c5a5d916f9006fa7d19265", 8},
    {"e0/e060e18427b8cf338a0dd9df35b59782bde4917cf15ec87da737a075d53d6549.bin",
     "91370169eed32f25bf385dabe80afe5b662187c86115a18b7468c6a1c7a9553c", 1},
    {"1e/1e2975e51218868a769565b736a03e599a3e1ed7d64bb412a9bd23039dd0d416.bin",
     "faac5e5ee0e5e12494c2cf93ea3b69a31a63c4a2a8613ebe76676ba84f0f7283", 2},
    {"9f/9f1f02d6a35cd506b53faf314ee7848100a4a28ebdba611ed7543c7a641d7c45.bin",
     "ebf6a068462badbf24e40d2f17ae562ffd134ed723633147597ee2be76747622", 1},
};
// CPU expressions derived independently from the audited GFX10 operations.
void reference(unsigned test, unsigned i, unsigned limit, const uint32_t *src, const uint32_t *params,
               uint32_t *dst) {
    switch (test) {
    case 0:
        if (i < limit)
            dst[3] += src[i];
        break;
    case 1:
    case 7:
        if (i < (test == 1 ? 2 : 8)) {
            dst[0] = test == 1 ? 0 : src[i];
            dst[1] = dst[2] = 1;
        }
        break;
    case 2:
        if (i < params[0])
            dst[0] = src[i];
        break;
    case 3:
        if (i < params[13] * params[14])
            dst[0] = 0;
        break;
    case 4:
        if (i < params[11])
            std::fill_n(dst, 4, 0u);
        break;
    case 5:
        if (i < 120) {
            dst[0] = params[2] * params[4] * params[5];
            std::fill_n(dst + 1, 3, 0u);
        }
        break;
    case 6:
        if (i < params[12]) {
            dst[0] = 0;
            dst[1] = 3840;
        }
        break;
    case 8:
        if (i < 8)
            dst[0] = 0;
        break;
    case 9:
        if (i < params[0])
            std::copy_n(src + 2 * i, 2, dst);
        break;
    default:
        throw std::runtime_error("unknown case");
    }
}
void check_mip_writers(unsigned w, unsigned channels, std::span<const float> input,
                       std::span<const float> full, std::span<const float> half) {
    unsigned components = channels == 1 ? 1 : 4;
    auto bits = [](float x) { return std::bit_cast<uint32_t>(x); };
    // Replay every original writer, including the red copies in both stores.
    for (unsigned i = 0; i < full.size(); ++i) {
        unsigned pixel = i / components;
        unsigned c = i % components;
        auto sample = [&](unsigned p) { return input[p * components + (c < channels ? c : 0)]; };
        float x = sample(pixel);
        float avg = 0.25f * (((sample(pixel ^ 1u) + x) + sample(pixel ^ w)) + sample(pixel ^ w ^ 1u));
        unsigned quad = (pixel / w / 2) * (w / 2) + (pixel % w) / 2;
        if (bits(x) != bits(full[i]) || bits(avg) != bits(half[quad * components + c])) {
            throw std::runtime_error("mip output mismatch");
        }
    }
}
void check_mip_input(const native::Kernel &k, unsigned w, unsigned h, unsigned layers,
                     std::vector<float> &input, unsigned simdWidth, native::MipView view) {
    uint32_t words[] = {std::bit_cast<uint32_t>(1.f / w), std::bit_cast<uint32_t>(1.f / h), 0, 0};
    // TrailMap uses one reciprocal for both axes and a literal LOD.
    std::span<const uint32_t> params(words, k.sourceMip ? 1 : 4);
    auto accepts = [&](std::span<const float> texels, unsigned count) {
        return k.acceptsMip(w, h, params, texels, count, simdWidth, view);
    };
    input.back() = 0x1p-24f;
    if (accepts(input, layers) || k.acceptsCenters(w, h, layers, params)) {
        throw std::runtime_error("invalid mip contract");
    }
    std::mt19937 rng(373); // NOLINT(bugprone-random-generator-seed): reproducible Q10 fixture.
    // Disjoint Q10 ranges make even the averaged results distinguishable across slices.
    for (size_t i = 0; i < input.size(); ++i) {
        auto z = i / (input.size() / layers);
        unsigned raw = k.sourceMip ? 768 + rng() % 257 : 342 * z + rng() % (layers == 1 ? 1025 : 341);
        input[i] = float(raw) / 1024.f;
    }
    if (!accepts(input, layers) || accepts(std::span(input).first(input.size() - 1), layers) ||
        accepts(input, layers + 1) || accepts({}, 0)) {
        throw std::runtime_error("unexpected mip size contract");
    }
    if (k.sourceMip && k.acceptsMip(w, h, params, input, layers, simdWidth, {})) {
        throw std::runtime_error("TrailMap accepted source level zero");
    }
    input.push_back(0.f);
    if (accepts(input, layers)) {
        throw std::runtime_error("oversized mip input accepted");
    }
    input.pop_back();
    if (k.sourceMip) {
        words[0] = std::bit_cast<uint32_t>(1.f / (w << k.sourceMip));
    } else {
        words[2] = std::bit_cast<uint32_t>(1.f);
    }
    if (accepts(input, layers)) {
        throw std::runtime_error("invalid mip parameters accepted");
    }
}
void check_mips(Device device, id<MTLCommandQueue> queue, const native::Kernel &k, unsigned channels) {
    unsigned w = k.sourceMip ? 256 : 512;
    constexpr unsigned h = 256;
    unsigned layers = k.array ? 3 : 1;
    size_t row_bytes = size_t(w) * k.input.step;
    auto format = channels == 1 ? MTLPixelFormatR32Float : MTLPixelFormatRGBA32Float;
    unsigned levels = 2u + bool(k.quarterSize.step) + bool(k.eighthSize.step);
    size_t slice_size = row_bytes * h / sizeof(float);
    std::vector<float> input(slice_size * layers);
    auto texture = [&](unsigned width, unsigned height, unsigned mips = 1) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                       width:width
                                                                      height:height
                                                                   mipmapped:NO];
        desc.mipmapLevelCount = mips;
        desc.textureType = k.array ? MTLTextureType2DArray : MTLTextureType2D;
        desc.arrayLength = layers;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        auto t = [device newTextureWithDescriptor:desc];
        if (!t) {
            throw std::runtime_error("missing mip texture");
        }
        return t;
    };
    auto src = texture(w << k.sourceMip, h << k.sourceMip, k.sourceMip + 1);
    // Bind the original texture, with independently seeded data below the sampled LOD.
    for (unsigned level = 0; level < k.sourceMip; ++level) {
        size_t width = src.width >> level;
        size_t height = src.height >> level;
        std::vector<float> data(width * height * k.input.step / sizeof(float));
        std::mt19937 rng(715 + level);
        for (auto &x : data) {
            x = float(level * 256 + rng() % 256) / 1024.f;
        }
        [src replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:level
                 withBytes:data.data()
               bytesPerRow:width * k.input.step];
    }
    id<MTLTexture> outputs[4];
    std::array<std::vector<float>, 4> pixels;
    for (unsigned level = 0; level < levels; ++level) {
        outputs[level] = texture(w >> level, h >> level);
        pixels[level].resize(slice_size >> (2 * level));
    }
    auto p = native::compileMetal(device, k.source);
    check_mip_input(
        k, w, h, layers, input, p.state.threadExecutionWidth,
        {k.sourceMip, 0, unsigned(src.mipmapLevelCount), unsigned(src.width), unsigned(src.height)});
    auto slice = [&](unsigned z) { return std::span(input).subspan(z * slice_size, slice_size); };
    for (unsigned z = 0; z < layers; ++z) {
        [src replaceRegion:MTLRegionMake2D(0, 0, w, h)
               mipmapLevel:k.sourceMip
                     slice:z
                 withBytes:slice(z).data()
               bytesPerRow:row_bytes
             bytesPerImage:row_bytes * h];
    }
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p.state];
    [e setTexture:src atIndex:0];
    for (unsigned level = 0; level < levels; ++level) {
        [e setTexture:outputs[level] atIndex:level + 1];
    }
    auto [gx, gy] = k.mipGroup();
    [e dispatchThreads:MTLSizeMake(w / 2, h / 2, layers) threadsPerThreadgroup:MTLSizeMake(gx, gy, 1)];
    if (levels == 4) {
        auto tail = native::compileMetal(device, k.mipTail);
        [e memoryBarrierWithScope:MTLBarrierScopeTextures];
        [e setComputePipelineState:tail.state];
        [e dispatchThreads:MTLSizeMake(w / 8, h / 8, layers) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("mip shader failed");
    }
    for (unsigned z = 0; z < layers; ++z) {
        for (unsigned level = 0; level < levels; ++level) {
            auto tex = outputs[level];
            std::span out(pixels[level]);
            [tex getBytes:out.data()
                  bytesPerRow:tex.width * k.input.step
                bytesPerImage:out.size_bytes()
                   fromRegion:MTLRegionMake2D(0, 0, tex.width, tex.height)
                  mipmapLevel:0
                        slice:z];
        }
        check_mip_writers(w, channels, slice(z), pixels[0], pixels[1]);
        // Each verified level is an exact input for the next (Q12, Q14, Q16).
        for (unsigned level = 2; level < levels; ++level) {
            auto &prev = pixels[level - 1];
            check_mip_writers(w >> (level - 1), channels, prev, prev, pixels[level]);
        }
    }
    printf("%u-channel Xbox mip shader matched %u levels in %u layer(s)\n", channels, levels, layers);
}
std::vector<uint16_t> check_mip_shader(Device device, id<MTLCommandQueue> queue,
                                       const std::filesystem::path &path, const char *sha, unsigned channels,
                                       unsigned full, unsigned half, bool array = false, unsigned quarter = 0,
                                       unsigned eighth = 0, unsigned source_mip = 0) {
    auto bytes = native::read(path);
    if (native::digest(bytes) != sha) {
        throw std::runtime_error("unexpected swizzle shader");
    }
    native::Coverage stats;
    auto k = native::compile(bytes, {}, native::Reduction::Direct, &stats);
    std::vector<uint16_t> expected;
    for (auto mask : {0x041f, 0x201f, 0x241f}) {
        expected.insert(expected.end(), channels, mask);
    }
    if (quarter) {
        // RGB and RGBA interleave channels within each swizzle stage.
        for (auto mask : {0x081f, 0x401f, 0x481f}) {
            expected.insert(expected.end(), channels, mask);
        }
        if (stats.swizzles.size() == expected.size()) {
            auto mid = stats.swizzles.begin() + 3 * channels;
            std::sort(stats.swizzles.begin(), mid);
            std::sort(mid, stats.swizzles.end());
        }
    }
    if (stats.swizzles != expected || stats.counts["wave"] != 64) {
        throw std::runtime_error("unexpected swizzles");
    }
    unsigned step = channels == 1 ? 4 : 16;
    if (k.sourceMip != source_mip || k.array != array || k.mipChannels != channels ||
        k.input != native::Binding{4, 0, step} || k.output != native::Binding{4, full, step} ||
        k.halfSize != native::Binding{4, half, step} ||
        k.quarterSize != (quarter ? native::Binding{4, quarter, step} : native::Binding{}) ||
        k.eighthSize != (eighth ? native::Binding{4, eighth, step} : native::Binding{}) ||
        k.uniform !=
            native::Binding{4, 96u + 32u * bool(quarter) + 32u * bool(eighth), source_mip ? 4u : 16u}) {
        throw std::runtime_error("unexpected mip bindings");
    }
    if (bool(eighth) != !k.mipTail.empty()) {
        throw std::runtime_error("unexpected four-level mip pipeline");
    }
    check_mips(device, queue, k, channels);
    return stats.swizzles;
}
void swizzles(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    auto masks = check_mip_shader(
        device, queue, root / "1d/1d877ce3d6275b08865f64e1d58c6fcc026b36573e601df930367e283dd3aec2.bin",
        "6ac8ff3c3c2b6f3a9280549e6b6dc0ae045fb1e6fb92b9df874b513227f60416", 1, 32, 64);
    check_mip_shader(device, queue,
                     root / "1b/1bdddac2bd0b6ad8b1fdac759fc7fe1620c0dc4afa058bf366250331ea21e5e1.bin",
                     "074b60dd4d3d2480cddd641fa83d0deabc8c5afe3aa586158808cbe5690020bd", 2, 32, 64);
    check_mip_shader(device, queue,
                     root / "de/de525ef36ccc39a7e187bf4fa12429dbdf7056eea0b8c9c3ee32c11fac5cc263.bin",
                     "b1504d95fc310e95feeefbddf674c6aeef75fa8489d6de171075759ba33d7d0a", 3, 32, 64);
    check_mip_shader(device, queue,
                     root / "b6/b68f0931f1f47e6166f669d46b742117f8622cba861252dbc9a044df06e1742d.bin",
                     "39a67ce2784bc75846f6767c57b7fd9e7f60664005305c36a4fc8e3855e35233", 4, 64, 32);
    check_mip_shader(device, queue,
                     root / "6e/6ef74cd68c18dc17c0110a388fb25b16ab81f0feeb368d792bd8c30bcd9faf1b.bin",
                     "27ad68e6fee0795ee8c59495b1fb72642dfdbd26a53bf6077480fc04a2060417", 1, 32, 64, true);
    check_mip_shader(device, queue,
                     root / "73/739dabc239f1dfcaa111ab582d55760846ca60d34b98c6219fa4d0f209cc592e.bin",
                     "83d89e67c809cd17e1a99afcf2e7cc0c06878c6215d87e1c161f6b414cf4841f", 2, 32, 64, true);
    check_mip_shader(device, queue,
                     root / "42/42dc3971291738cce8ccfe0551ca92b0622032bfea3a1a3f3cf308aa0a7f6ad1.bin",
                     "fb8de8380302b4ce04c328ab8882ef74bd6caa1fa49aeedbeaa632d1aaa0541c", 3, 64, 32, true);
    check_mip_shader(device, queue,
                     root / "e7/e726596d7b069af9337b8c385f7b90f5e76210100c943ef371fa4eb08964cbd7.bin",
                     "a9a4faca4c4d0921f626f9c52e848fbcafadffa744d35396bf5f0b11acd3ca28", 4, 64, 32, true);
    check_mip_shader(
        device, queue, root / "56/567be080f5758afefec2fd94c4bad40eb4f93798355bbea310c5c75cab165780.bin",
        "2869e5a3f79ca404789bac2234649431a6b01821c9306512ce4c92fb1f987716", 1, 32, 64, false, 96);
    check_mip_shader(
        device, queue, root / "ad/ad3385fef83fdf3c53ad9c74ed609bf356265cfa51df1e9c7fde67efed553c94.bin",
        "dde1c0a2b513b37c4b4709b5a59fd86d18938ead51edd8b9852810c0fdae55e3", 2, 32, 96, false, 64);
    check_mip_shader(
        device, queue, root / "1e/1eebe60198db43ed7befd675b069c71e9498d5c55a2be8222bf50a8ebef84960.bin",
        "742e78585ae97a3b246a5aa01a42c5af39906f169b0d4f4c56d7034ad17d4eed", 3, 32, 96, false, 64);
    check_mip_shader(
        device, queue, root / "88/88994c3496045f5136ca9c9194107903d755a9a66b72e76ec14d468de2cb6463.bin",
        "eb16d6c4c6cfa365cfd9dd1e95b5add0980ab0c56766db567d1ba4221e1d5b8a", 4, 96, 64, false, 32);
    check_mip_shader(device, queue,
                     root / "6e/6e4749fc291098b47d0bcee7eb2a09c5475e0f78e1906d60ffb161ad904b181f.bin",
                     "d00f6c76c66509aedf73b536b5dd06253e4325887844f7e46cc043b5e2f6be4a", 1, 64, 96, true, 32);
    check_mip_shader(device, queue,
                     root / "59/598df1887bc9ef690f2e667d67ecebc192931432baaa02c5f590ccd2e25e5647.bin",
                     "6306a674f3cd8425c1050fb1b72961342a0b8f48d09ee91458f0466eb45abffe", 2, 32, 96, true, 64);
    check_mip_shader(device, queue,
                     root / "ce/ce9f02bd6f8ba5d9100deac984b5f760a7705b9eac4ce614ac47917f2ea51009.bin",
                     "913e955f5de3d69b5652240061a5600a391782b18cbc78f16b47f64586a17aef", 3, 64, 32, true, 96);
    check_mip_shader(device, queue,
                     root / "ac/ac0c08c9f3f6e2b07b066712c7850dae94d4998239daf291e4f82a65d883f39b.bin",
                     "d1a0370f064cd5a61742fb512189879a85cf6e0c5b9d02a52ee22da0dd6a7de1", 4, 64, 32, true, 96);
    check_mip_shader(
        device, queue, root / "ab/abf6be71893a92761cfc0c643cdd7553ebea36cde2f43dada567944245c371d6.bin",
        "200a4ec9022d9df70145a78251821b46feccfbcb75c0f92a996930c4b781e9f1", 1, 64, 96, false, 128, 32);
    check_mip_shader(
        device, queue, root / "75/754e38ca2378a43e58d29447874b5691743be83b7d9a4ec0fc8c04f8cec88129.bin",
        "cd1006be910f8c0938001b0b0a011d6ea6d3029064eabcd3105643e57b52bb8f", 2, 64, 128, false, 96, 32);
    check_mip_shader(
        device, queue, root / "3c/3c2bb29e903fdb3839fbd8014e05e86b4788b295ff224235743065a4c242f0e9.bin",
        "1b66981e96bc7da37c55bb22a3fb0c0abff1feb14c0abb06b2f70fd44cd1360b", 3, 64, 128, false, 96, 32);
    check_mip_shader(
        device, queue, root / "13/13dfdd3b1136e407b53ca7173bb78fe85dc4a094812f3c397b96a62f6839a27e.bin",
        "d33da892d1839f5b417206caa5efc0c17dc5cbb7d5ac432bb83b02dcac326af2", 4, 128, 96, false, 64, 32);
    check_mip_shader(
        device, queue, root / "d2/d2232744ac33b9b2c5ebc290f3fcb815944de8454d3d17dc613e6bb0d7491391.bin",
        "b87b7fdf37b271c972e0707617ee9d43e1593223fe2a371cd05ccb94b4e3478d", 1, 64, 128, true, 32, 96);
    check_mip_shader(
        device, queue, root / "7f/7f6bccdca1b81e79368cf5414600c17832b505d35a9f110bc084102651be1fec.bin",
        "afa1cc9b52adee3c95050689073b991a92f85ad537efbcc2c33151ba9326db7c", 2, 64, 128, true, 96, 32);
    check_mip_shader(
        device, queue, root / "25/25a22c5683e1d1e85e85c387b74c3046ef1b788ec0b7f1e7ff5c7d2100840be4.bin",
        "bf1c1832ebd8ce0ae3db32815bb3fe4156f5658c9cb1386188c75517d5bc3432", 3, 96, 64, true, 128, 32);
    check_mip_shader(
        device, queue, root / "9f/9f663c16f4ba7f3719f4312913ee7965e989f4e01241a99220f2a834297980af.bin",
        "3f0e2ab6461544a1d0127b9cdfdf17174bb16c4f7210a95ff0d1789bca436d84", 4, 64, 32, true, 96, 128);
    check_mip_shader(
        device, queue, root / "d3/d38c615b0678be12f25e90d788fe51157fa512e8c466bf9ecaa88976adac13d9.bin",
        "19241685d33d8d7fce51880d8ef4720db7a2ef497378dd565e905d2270e0f070", 2, 32, 128, false, 96, 64, 3);
    // A full Wave64 consists of two independent halves for ds_swizzle_b32.
    // This validates the operation, not the shader's overlapping mip stores.
    std::string source = R"(#include <metal_stdlib>
using namespace metal;
kernel void specialized(device const uint* input [[buffer(0)]],device uint* output [[buffer(1)]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    uint i=group*64+sg*32+lane;
    uint x=input[i];
)";
    for (unsigned j = 0; j < 3; ++j) {
        auto w = masks[j];
        source += "    output[3*i+" + std::to_string(j) + "]=simd_shuffle(x,ushort(((lane&" +
                  std::to_string(w & 31) + "u)|" + std::to_string((w >> 5) & 31) + "u)^" +
                  std::to_string(w >> 10) + "u));\n";
    }
    auto pipeline = native::compileMetal(device, source + "}\n");
    if (pipeline.state.threadExecutionWidth != 32 || pipeline.state.maxTotalThreadsPerThreadgroup < 64)
        return;
    constexpr unsigned count = 65536;
    auto input = [device newBufferWithLength:count * 4 options:MTLResourceStorageModeShared],
         output = [device newBufferWithLength:count * 12 options:MTLResourceStorageModeShared];
    if (!input || !output)
        throw std::runtime_error("swizzle allocation failed");
    auto src = static_cast<uint32_t *>(input.contents), dst = static_cast<uint32_t *>(output.contents);
    std::mt19937 rng(154);
    for (unsigned i = 0; i < count; ++i)
        src[i] = rng();
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipeline.state];
    [e setBuffer:input offset:0 atIndex:0];
    [e setBuffer:output offset:0 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(count / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("swizzle dispatch failed");
    for (unsigned i = 0; i < count; ++i)
        if (dst[3 * i] != src[i ^ 1] || dst[3 * i + 1] != src[i ^ 8] || dst[3 * i + 2] != src[i ^ 9])
            throw std::runtime_error("Wave64 swizzle error");
    puts("3 Wave64 swizzle sites matched 1024 full waves (isolated operations)");
}
// A single owner may replace overlapping stores only if every possible
// writer produces the same bits. This is a restricted arithmetic experiment,
// not authorization to rewrite arbitrary floating-point mip chains.
void mipAgreement(Device device, id<MTLCommandQueue> queue) {
    const auto average = [](const float *v, unsigned i) {
        return ((v[i] + v[i ^ 1]) + v[i ^ 2] + v[i ^ 3]) * 0.25f;
    };
    float counterexample[] = {1.f, 0x1p-24f, 0x1p-24f, 0x1p-24f};
    if (average(counterexample, 0) == average(counterexample, 2))
        throw std::runtime_error("floating-point regression lost");
    auto p = native::compileMetal(device, R"(
#include <metal_stdlib>
using namespace metal;
kernel void specialized(device const float* src [[buffer(0)]],device float* out [[buffer(1)]],uint lane [[thread_index_in_simdgroup]],uint group [[threadgroup_position_in_grid]]) {
    float x=src[32*group+lane];
    float a=simd_shuffle_xor(x,1),b=simd_shuffle_xor(x,8),c=simd_shuffle_xor(x,9);
    // All four inputs are nonnegative multiples of 2^-10 no larger
    // than one. The numerator needs at most 13 bits, including 4096.
    out[32*group+lane]=((a+x)+b+c)*0.25f;
})");
    if (p.state.threadExecutionWidth != 32)
        return;
    constexpr unsigned count = 65536;
    auto in = [device newBufferWithLength:count * 4 options:MTLResourceStorageModeShared],
         out = [device newBufferWithLength:count * 4 options:MTLResourceStorageModeShared];
    if (!in || !out)
        throw std::runtime_error("mip allocation failed");
    auto src = static_cast<float *>(in.contents), dst = static_cast<float *>(out.contents);
    std::mt19937 rng(249);
    for (unsigned i = 0; i < count; ++i)
        src[i] = float(rng() % 1025) * 0x1p-10f;
    auto cb = [queue commandBuffer];
    auto e = [cb computeCommandEncoder];
    [e setComputePipelineState:p.state];
    [e setBuffer:in offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(count / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("mip probe failed");
    for (unsigned i = 0; i < count; ++i) {
        unsigned base = i & ~9u;
        float texels[] = {src[base], src[base + 1], src[base + 8], src[base + 9]};
        float expected = average(texels, 0);
        if (memcmp(&expected, dst + i, sizeof(float)))
            throw std::runtime_error("conflicting mip average");
    }
    puts("mip writers agree on exact Q10 fixtures; unrestricted float rejected");
}
void maskedShuffles(Device device, id<MTLCommandQueue> queue) {
    // Keep hardware lanes converged and carry both EXEC and old VGPR bits
    // explicitly. No shuffle ever crosses a 32-lane half, including Wave64.
    auto p = native::compileMetal(device, R"(
#include <metal_stdlib>
using namespace metal;
kernel void specialized(device const uint* input [[buffer(0)]],device const uint* exec [[buffer(1)]],device uint* output [[buffer(2)]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    uint halfID=2*group+sg, i=halfID*32+lane;
    uint pattern=group;
    uint src=(pattern&32768u)?((lane&~3u)|((pattern>>(2*(lane&3u)))&3u)):(((lane&pattern&31u)|((pattern>>5)&31u))^(pattern>>10));
    uint active=exec[halfID];
    uint result=simd_shuffle(input[i],ushort(src));
    if((active>>lane)&1u)output[i]=((active>>src)&1u)?result:0u;
})");
    if (p.state.threadExecutionWidth != 32 || p.state.maxTotalThreadsPerThreadgroup < 64)
        return;
    constexpr unsigned count = 65536 * 64;
    auto make = [&](size_t size) {
        auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("shuffle allocation failed");
        return b;
    };
    auto source = make(count * 4), output = make(count * 4), mask = make(count / 8);
    auto src = static_cast<uint32_t *>(source.contents), dst = static_cast<uint32_t *>(output.contents),
         exec = static_cast<uint32_t *>(mask.contents);
    std::mt19937 rng(273);
    for (unsigned i = 0; i < count; ++i)
        src[i] = rng();
    for (unsigned round = 0; round < 2; ++round) {
        memset(dst, 0xa5, count * 4);
        for (unsigned j = 0; j < count / 32; ++j)
            exec[j] = round ? (j % 97 ? rng() : 0) : UINT32_MAX;
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:p.state];
        [e setBuffer:source offset:0 atIndex:0];
        [e setBuffer:mask offset:0 atIndex:1];
        [e setBuffer:output offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("masked shuffle dispatch failed");
        for (unsigned i = 0; i < count; ++i) {
            unsigned op = i / 64, lane = i % 32, from = lane;
            if (op >= 32768)
                from = lane / 4 * 4 + (op >> (lane % 4 * 2)) % 4;
            else {
                from &= op % 32;
                from |= (op / 32) % 32;
                from ^= op / 1024;
            }
            auto active = exec[i / 32];
            unsigned expected = 0xa5a5a5a5;
            if (active & (1u << lane))
                expected = active & (1u << from) ? src[i - lane + from] : 0;
            if (dst[i] != expected)
                throw std::runtime_error("masked shuffle mismatch");
        }
    }
    puts("65536 swizzle immediates passed full and masked Wave64 checks");
}
void branchInitializers(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    auto check = [&](const char *path, const char *sha, unsigned lanes, unsigned outputBytes,
                     unsigned paramBytes, auto reference) {
        auto bytes = native::read(root / path);
        if (native::digest(bytes) != sha)
            throw std::runtime_error(std::string("unexpected initializer: ") + path);
        auto k = native::compile(bytes, {}, native::Reduction::Direct);
        std::array<uint32_t, 64> expected;
        if (!k.accepts(lanes, 0, outputBytes, paramBytes) ||
            k.accepts(lanes, 0, outputBytes - 1, paramBytes) ||
            !k.accepts(lanes, 0, sizeof(expected), paramBytes) ||
            k.accepts(lanes - 1, 0, sizeof(expected), paramBytes) ||
            k.accepts(lanes * 2, 0, 2 * sizeof(expected), paramBytes) ||
            (paramBytes && k.accepts(lanes, 0, outputBytes, paramBytes - 1)))
            throw std::runtime_error(std::string("unexpected initializer contract: ") + path);
        auto pipeline = native::compileMetal(device, k.source);
        auto out = [device newBufferWithLength:sizeof(expected) options:MTLResourceStorageModeShared];
        if (!out)
            throw std::runtime_error("initializer allocation failed");
        for (uint32_t param : {0u, 1u, 2u, UINT32_MAX}) {
            // Preserve distinct sentinels in skipped words, record gaps and trailing padding.
            for (unsigned i = 0; i < expected.size(); ++i)
                expected[i] = 0xdead0000u + i + 37 * param;
            memcpy(out.contents, expected.data(), out.length);
            reference(expected, param);
            auto cb = [queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:pipeline.state];
            [e setBuffer:out offset:0 atIndex:1];
            if (paramBytes)
                [e setBytes:&param length:paramBytes atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                memcmp(out.contents, expected.data(), out.length))
                throw std::runtime_error(std::string("initializer mismatch: ") + path);
        }
    };
    check("da/da72acbf805a315d74562fe1179db6361c7ca1b11fd0de3a26f0768b7a413d34.bin",
          "bf7a876d757015454ad0f312ef45e76878a782ee31ed7399f0bd332cca2f71d2", 32, 24, 0,
          [](auto &dst, uint32_t) {
              dst[0] = dst[1] = dst[3] = dst[5] = 0;
              dst[2] = dst[4] = 0x46800000;
          });
    check("a1/a13866a15dcd0efbcfb0893d1da1c044f58bac68fda61070d7c81920f3955f32.bin",
          "300f1cf7154684abd42597431fe57bce489938b67207d6eeda884b4de25cb2a4", 1, 176, 0,
          [](auto &dst, uint32_t) {
              for (unsigned i = 0; i < 48; i += 8) {
                  dst[i] = dst[i + 3] = 0;
                  dst[i + 1] = dst[i + 2] = 1;
              }
          });
    check("a8/a80558ee7a6a21907c5fad87b4013887030f8df576fa2bc55a6860b2768a1e03.bin",
          "ab71e8e21e62e04a5bd2080deb543f10adffca5ea731e19303ff718324bd021c", 1, 16, 4,
          [](auto &dst, uint32_t param) {
              if (param == 1) {
                  dst[0] = 0;
                  dst[1] = dst[2] = 1;
              } else {
                  dst[0] = 384;
                  dst[1] = dst[2] = dst[3] = 0;
              }
          });
    puts("3 branch initializers passed CPU and padding checks");
}
void materialBlit(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root,
                  unsigned samples) {
    auto stage = [&](const char *path, const char *sha) {
        auto bytes = native::read(root / path);
        if (native::digest(bytes) != sha)
            throw std::runtime_error(std::string("unexpected material blit fixture: ") + path);
        return native::compile(bytes, {});
    };
    auto vertex = stage("61/61035531f438567cbd89955542c3a79b572db820fd1e2cf1fb8a233170283d6e.bin",
                        "e76a11e1acc191f8f23be0b7d92dc8598a5d0454ed9bf55631cf9be2b50ab77c");
    auto fragment = stage("9b/9b6da9769b446f0bb0afeac97fc714661c893420bc5318c3ece87755edd46627.bin",
                          "276763d15f58b697b4a8a5ad9a4943932f8ff63acf3ce31354b59a21b5ffc0e8");
    constexpr std::array<unsigned, 5> offsets{32, 64, 80}; // No byte-48 alpha replacement.
    if (!vertex.fullscreenUV2 || fragment.materialCount != 3 || fragment.materialOffsets != offsets ||
        fragment.materialHeap != 15 || fragment.uniform != native::Binding{9, 96, 128})
        throw std::runtime_error("unexpected material blit layout");
    constexpr unsigned side = 1024;
    const native::MaterialDraw draw{.width = side,
                                    .height = side,
                                    .vertexCount = 3,
                                    .textureHeapBytes = 8 * 32,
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
    const native::ClearPass coverage{.fullViewport = true,
                                     .fullScissor = true,
                                     .fullRenderArea = true,
                                     .solidRasterization = true,
                                     .unconditionalCoverage = true,
                                     .onlyDraw = true,
                                     .unobserved = true,
                                     .exclusiveTarget = true,
                                     .store = true,
                                     .singleLayer = true,
                                     .noAlphaToOne = true};
    auto function = [&](const native::Kernel &k, NSString *name) {
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:@(k.source.c_str()) options:nil error:&error];
        if (!lib)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        auto fn = [lib newFunctionWithName:name];
        if (!fn)
            throw std::runtime_error("missing material blit stage");
        return fn;
    };
    auto pipeline = [MTLRenderPipelineDescriptor new];
    pipeline.vertexFunction = function(vertex, @"fullscreen");
    pipeline.fragmentFunction = function(fragment, @"specialized");
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                   width:side
                                                                  height:side
                                                               mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    auto region = MTLRegionMake2D(0, 0, side, side);
    id<MTLTexture> src[3], rendered[3], copied[3];
    std::array<native::MaterialSlot, 3> slots{};
    std::array<uint32_t, 32> params{}; // Equal range endpoints bypass the layer loop.
    std::vector<uint32_t> words(side * side * 4);
    auto seed = [](unsigned t, unsigned i) {
        return (0x3e000000u + (t << 23)) | ((i * 2654435761u) & 0x807fffffu);
    };
    for (unsigned t = 0; t < 3; ++t) {
        desc.usage = MTLTextureUsageShaderRead;
        src[t] = [device newTextureWithDescriptor:desc];
        desc.usage = MTLTextureUsageRenderTarget;
        rendered[t] = [device newTextureWithDescriptor:desc];
        copied[t] = [device newTextureWithDescriptor:desc];
        if (!src[t] || !rendered[t] || !copied[t])
            throw std::runtime_error("material blit allocation failed");
        for (unsigned i = 0; i < words.size(); ++i)
            words[i] = seed(t, i);
        [src[t] replaceRegion:region mipmapLevel:0 withBytes:words.data() bytesPerRow:side * 16];
        uint32_t index = 3 + 2 * t;
        params[offsets[t] / 4] = index;
        slots[t] = {index, src[t].gpuResourceID._impl, rendered[t].gpuResourceID._impl};
        pipeline.colorAttachments[t].pixelFormat = desc.pixelFormat;
        auto color = pass.colorAttachments[t];
        color.texture = rendered[t];
        color.loadAction = MTLLoadActionDontCare;
        color.storeAction = MTLStoreActionStore;
    }
    if (!native::canLinkMaterial(vertex, fragment, draw, params, slots))
        throw std::runtime_error("material reference draw rejected");
    for (unsigned t = 0; t < 3; ++t)
        slots[t].target = copied[t].gpuResourceID._impl;
    auto copyDraw = draw;
    copyDraw.blitCompatible = true;
    if (!native::canBlitMaterial(vertex, fragment, copyDraw, params, slots, coverage) ||
        native::canBlitMaterial(vertex, fragment, draw, params, slots, coverage))
        throw std::runtime_error("unexpected material blit eligibility");
    auto partial = coverage;
    partial.fullScissor = false;
    if (native::canBlitMaterial(vertex, fragment, copyDraw, params, slots, partial))
        throw std::runtime_error("accepted partial material blit");
    NSError *error = nil;
    auto state = [device newRenderPipelineStateWithDescriptor:pipeline error:&error];
    if (!state)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    auto measure = [&](bool blit) {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            if (blit) {
                auto enc = [cb blitCommandEncoder];
                for (unsigned t = 0; t < 3; ++t)
                    [enc copyFromTexture:src[t] toTexture:copied[t]];
                [enc endEncoding];
            } else {
                auto enc = [cb renderCommandEncoderWithDescriptor:pass];
                [enc setRenderPipelineState:state];
                for (unsigned t = 0; t < 3; ++t)
                    [enc setFragmentTexture:src[t] atIndex:t];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:draw.vertexCount];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                throw std::runtime_error("material blit probe failed");
            return 1e6 * (cb.GPUEndTime - cb.GPUStartTime);
        }
    };
    std::vector<double> times[2];
    for (unsigned i = 0; i < samples + 3; ++i)
        for (bool blit : {bool(i & 1), !bool(i & 1)}) {
            double us = measure(blit);
            if (i >= 3)
                times[blit].push_back(us);
        }
    for (unsigned t = 0; t < 3; ++t)
        for (auto texture : {rendered[t], copied[t]}) {
            [texture getBytes:words.data() bytesPerRow:side * 16 fromRegion:region mipmapLevel:0];
            for (unsigned i = 0; i < words.size(); ++i)
                if (words[i] != seed(t, i))
                    throw std::runtime_error(std::string(texture == rendered[t] ? "draw" : "blit") +
                                             " mismatch at MRT " + std::to_string(t) + " word " +
                                             std::to_string(i));
        }
    for (auto &v : times)
        std::sort(v.begin(), v.end());
    printf("1024x1024 material 3 MRT bit-exact: draw %.2f us, blit %.2f us (GPU medians)\n",
           times[0][samples / 2], times[1][samples / 2]);
}
void pairedOutputs(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    auto check = [&](const char *path, const char *sha, native::Binding first, native::Binding second,
                     auto reference) {
        auto bytes = native::read(root / path);
        if (native::digest(bytes) != sha)
            throw std::runtime_error(std::string("unexpected paired output shader: ") + path);
        auto k = native::compile(bytes, {});
        std::array<uint32_t, 32> a, b;
        if (!k.single || k.threads != 1 || k.rows != 1 || k.input.step || k.uniform.step ||
            k.output != first || k.secondOutput != second || k.accepts(1, 0, sizeof(a)) ||
            !k.acceptsPair(first.step, second.step) || !k.acceptsPair(sizeof(a), sizeof(b)) ||
            k.acceptsPair(first.step - 1, sizeof(b)) || k.acceptsPair(sizeof(a), second.step - 1))
            throw std::runtime_error(std::string("unexpected paired output contract: ") + path);
        auto pipeline = native::compileMetal(device, k.source);
        auto out = [device newBufferWithLength:sizeof(a) options:MTLResourceStorageModeShared];
        auto other = [device newBufferWithLength:sizeof(b) options:MTLResourceStorageModeShared];
        if (!out || !other)
            throw std::runtime_error("paired output allocation failed");
        // Distinct sentinels expose writes into record gaps and either buffer's tail.
        for (unsigned i = 0; i < a.size(); ++i) {
            a[i] = 0xdead0000u + i;
            b[i] = 0xbeef0000u + i;
        }
        memcpy(out.contents, a.data(), out.length);
        memcpy(other.contents, b.data(), other.length);
        reference(a, b);
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipeline.state];
        [e setBuffer:out offset:0 atIndex:1];
        [e setBuffer:other offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || memcmp(out.contents, a.data(), out.length) ||
            memcmp(other.contents, b.data(), other.length))
            throw std::runtime_error(std::string("paired output mismatch: ") + path);
    };
    // Both x3 shaders write the descriptor at +32 first, leaving each fourth word intact.
    auto triples = [](auto &a, auto &b) {
        for (unsigned i : {0u, 8u}) {
            a[i] = b[i] = 0;
            a[i + 1] = a[i + 2] = b[i + 1] = b[i + 2] = 1;
        }
    };
    check("5a/5af5bbc0c326779959909b79f1ece8ee6a53016d7c516472cd60e3d8a86849b7.bin",
          "280f18906c0eb963f7ea09b4b4b1a84a93837e5b3a2e847d975e88765281eeaf", {4, 32, 44}, {4, 0, 44},
          triples);
    check("fa/fa76832b6ac79c3645079b72249af2f67bbd5454751864d44f9063264e0a4e06.bin",
          "9858c288752b8f57439362bea09693472eb70250630f43a4906351239ba5a0c2", {4, 32, 44}, {4, 0, 44},
          triples);
    check("e7/e74cb994939d4c263079e046a56fa4e3b1feaf1c64467b588147b17ef79e7c7f.bin",
          "df12e42346b1a53188526c8ef874715dd9ae4ba90ffc0f060c9cbc9e8bb331e9", {5, 0, 80}, {5, 32, 48},
          [](auto &a, auto &b) {
              a[0] = 158;
              a[1] = a[2] = a[3] = 0;
              a[8] = a[11] = 0;
              a[9] = a[10] = 1;
              a[16] = a[17] = a[18] = a[19] = 0;
              for (unsigned i : {0u, 8u}) {
                  b[i] = b[i + 3] = 0;
                  b[i + 1] = b[i + 2] = 1;
              }
          });
    puts("3 paired raw outputs passed CPU and padding checks");
}
void d16Copies(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    // CPU ranges in eight-byte elements, decoded independently of the Metal address expressions.
    constexpr struct {
        const char *path, *sha;
        unsigned variant;
        std::array<uint32_t, 9> params;
        unsigned source, destination, count, pitch = 0, rows = 1;
    } programs[] = {
        {"7d/7dfd9a07e164f0119b807c5f75c64c5c02e244b1d06bc13fa1c7a02c759bb7a8.bin",
         "c316e8ea23a1c1eeccc7572bfb878f2c41b32e38f56a45513f65cc28c60dced4",
         1,
         {12, 28, 268},
         7,
         3,
         67},
        {"17/17fba369586b4b791d09eebd72ca07d285048f9b5cff41803b60445b975efc7b.bin",
         "fffab0c824514a9c98bc92bb762071b071e6d06261663b8ce8ac22e1ad335698",
         2,
         {3, 7, 268},
         14,
         6,
         67},
        {"1c/1c149749f2e451237030cfd6f69fe7095c8a8b4d54af330840646c377670a63d.bin",
         "823e33fd1b179ee3ee3b46b2a994d1734ac332e2c40e6bbf42e5a7deb5f45616",
         3,
         {3, 33, 7},
         14,
         6,
         66},
        {"91/918081d4df02c5bc4ea958dbe19a2e6b0bbafe9428dc37b67b9c3c9796345fe6.bin",
         "e2d7f6c55a08c26d0a150de81b9f80cd26da8e4dc96deb1088ba7b34c3ccc2b2",
         4,
         {3, 7, 0, 268, 0, 320, 2, 12, 0},
         177,
         6,
         67,
         80,
         3},
    };
    constexpr unsigned groupsX = 2, viewBytes = 4096, allocationBytes = viewBytes + 768;
    std::mt19937_64 rng(16);
    for (const auto &test : programs)
        @autoreleasepool {
            auto bytes = native::read(root / test.path);
            if (native::digest(bytes) != test.sha)
                throw std::runtime_error(std::string("unexpected D16 program: ") + test.path);
            auto k = native::compile(bytes, {});
            if (k.route != native::Route::Metal || k.d16Copy != test.variant || k.threads != 64)
                throw std::runtime_error(std::string("unexpected D16 kernel: ") + test.path);
            // Independent random bits in all four channels and the padding before and after each view.
            std::vector<uint64_t> input(allocationBytes / 8), expected(input.size());
            for (auto &word : input)
                word = rng();
            for (auto &word : expected)
                word = rng();
            auto in = [device newBufferWithBytes:input.data()
                                          length:allocationBytes
                                         options:MTLResourceStorageModeShared];
            auto out = [device newBufferWithBytes:expected.data()
                                           length:allocationBytes
                                          options:MTLResourceStorageModeShared];
            if (!in || !out)
                throw std::runtime_error("D16 allocation failed");
            auto view = [](id<MTLBuffer> buffer, size_t offset) {
                return native::CopyView{.allocation = buffer.gpuAddress,
                                        .offset = offset,
                                        .bytes = viewBytes,
                                        .allocationBytes = buffer.length,
                                        .identityRGBA16Uint = true};
            };
            auto src = view(in, 256), dst = view(out, 512);
            auto params = std::span(test.params).first(test.variant == 4 ? 9 : 4);
            if (!k.acceptsCopy(groupsX, test.rows, src, dst, params))
                throw std::runtime_error(std::string("unsupported D16 copy: ") + test.path);
            // The second group has only two or three live lanes. All other words must retain their seed.
            for (unsigned y = 0; y < test.rows; ++y)
                std::copy_n(input.begin() + src.offset / 8 + test.source + y * test.pitch, test.count,
                            expected.begin() + dst.offset / 8 + test.destination + y * test.count);
            auto pipeline = native::compileMetal(device, k.source);
            if (pipeline.state.maxTotalThreadsPerThreadgroup < 64)
                throw std::runtime_error("insufficient D16 group capacity");
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.state];
            [enc setBuffer:in offset:src.offset atIndex:0];
            [enc setBuffer:out offset:dst.offset atIndex:1];
            [enc setBytes:params.data() length:params.size_bytes() atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(groupsX, test.rows, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                memcmp(in.contents, input.data(), in.length) ||
                memcmp(out.contents, expected.data(), out.length))
                throw std::runtime_error(std::string("D16 copy or padding mismatch: ") + test.path);
        }
    puts("4 D16 copies matched raw bits, guarded tails and view padding");
}
void d16Zero(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    auto bytes =
        native::read(root / "6a/6a04b371a8e268536803c5935e56aafebd35d671528a393e3fa27d9249cf8a32.bin");
    if (native::digest(bytes) != "37b45fdcc94a33f6a137acc7d916ef4b73cb359f13105deb38ebe0cbd1eb2bde")
        throw std::runtime_error("unexpected D16 zero program");
    auto k = native::compile(bytes, {});
    if (k.route != native::Route::Metal || k.d16ZeroRoot != 5 || k.output != native::Binding{4, 0, 8})
        throw std::runtime_error("unexpected D16 zero kernel");
    auto pipeline = native::compileMetal(device, k.source);
    if (pipeline.state.maxTotalThreadsPerThreadgroup < 64)
        throw std::runtime_error("insufficient D16 group capacity");
    constexpr auto format = MTLPixelFormatRGBA16Uint;
    auto alignment = [device minimumTextureBufferAlignmentForPixelFormat:format];
    if (!alignment)
        throw std::runtime_error("D16 texture buffers unavailable");
    size_t padding = std::max<NSUInteger>(256, alignment);
    std::mt19937_64 rng(16);
    for (unsigned groups : {1u, 8u, 61u}) {
        unsigned lanes = 64 * groups;
        size_t viewBytes = lanes * 8 + padding;
        auto desc = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:format
                                                                           width:viewBytes / 8
                                                                 resourceOptions:MTLResourceStorageModeShared
                                                                           usage:MTLTextureUsageShaderWrite];
        for (unsigned limit : {33u, lanes - 1, lanes + 1}) {
            std::vector<uint64_t> expected((viewBytes + 2 * padding) / 8);
            for (auto &word : expected)
                word = rng();
            auto out = [device newBufferWithBytes:expected.data()
                                           length:expected.size() * 8
                                          options:MTLResourceStorageModeShared];
            if (!out)
                throw std::runtime_error("D16 allocation failed");
            auto view = [out newTextureWithDescriptor:desc offset:padding bytesPerRow:viewBytes];
            if (!view)
                throw std::runtime_error("D16 RGBA16Uint texture buffer creation failed");
            native::CopyView dst{out.gpuAddress, padding, viewBytes, out.length, true};
            uint32_t roots[] = {0, 0, 0, 0, 32, 3, limit};
            auto range = k.d16ZeroRange({groups, 1, 1}, dst, roots);
            if (!range)
                throw std::runtime_error("unsupported D16 zero range");
            // Replay the original unsigned predicate and address, including the view offset.
            for (unsigned x = 0; x < lanes; ++x)
                if (roots[6] > x)
                    expected[dst.offset / 8 + (((roots[5] << 3) + (x << 2)) >> 2)] = 0;
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.state];
            [enc setTexture:view atIndex:0];
            [enc setBytes:range->data() length:sizeof(*range) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted ||
                memcmp(out.contents, expected.data(), out.length))
                throw std::runtime_error("D16 zero or padding mismatch");
        }
    }
    puts("Typed D16 zero matched raw bits, guarded tails and view padding");
}
void r32Outputs(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    enum Writes { ClearOne, ResetFour, Sparse, CopyCount, ClearAll, RootLimit, ProductLimit };
    struct Program {
        const char *path, *sha;
        Writes writes;
        unsigned singleBytes, paramBytes;
    };
    constexpr Program programs[] = {
        {"1f/1f32b2302bce7ce478f84e13e93e624713ea66312858fdcd1649d9f5c8e49d38.bin",
         "dad88f4fe4dbd9d62c55dacfdec03eb1030b46801492ddb6ea7639967c90930a", ClearOne, 4, 0},
        {"9d/9d3ff491fc2f5d847da796dee674315dc5cdcb373c0925e172c90bf0c565540f.bin",
         "302194621852cb9df35d1ffab84c35acf030f5eabee003048168c2c87ddc6bb0", ResetFour, 16, 0},
        {"65/654ee96fe022c59d1110e54d9d0b0a5275f5414af5e2cc7e5cce9b269f8d84a9.bin",
         "533818eddf7bd83e2f45139439a7cb8d7b22e36d694d8c44a1837dfac76d8ea8", Sparse, 44, 0},
        {"1c/1c7e5f3b44c8904084707f2e2460756c2005dadbdd79398c36f903f0311dbcba.bin",
         "36c3c801a4c15a534e3014a302cfa32c72af9c279ff40a28e6634cc0a68e4e78", CopyCount, 16, 4},
        {"84/84c6f4ea5aeb0dde05d0c6311db3ea5988bc928abeb9b32e3e4143e0c702c2ec.bin",
         "973aa106328b404bec1e6450529754b98f2686eaa25cf14e05cd6955dcfcf50e", ClearAll, 0, 0},
        {"15/1580e5a72e54fcdf2dc13a3c8a419d92f02d7374d7ffb3c7295ad351ac5b1fc2.bin",
         "2125e59bb094a42e48a9bff967ad190c8c87802e54ce3c83df777b9ea5361d82", ClearAll, 0, 0},
        {"91/91b10a73e48b21924879a9619e20a7c0bfac13a60b9b03b556de7e098d7412c4.bin",
         "a483b272c6437729bc7a21586282a756697db28a7aa17819a23cac1749ed99dd", RootLimit, 0, 0},
        {"de/dede4add85d1b30065f881bca4ce61a3d75c45deacaae16556c63bc04c4a8d83.bin",
         "1297e2947fd870facb8edc225b72df46c5d57fed21d74a43cc2b43859d478d92", RootLimit, 0, 0},
        {"76/76fdb58dbf701cbed15eb784b74a5579d4f3875fe57de74165eb819f1b0ef62d.bin",
         "ba76b8c48bdc1f2303751127ccf0a90c1f5be294181390839832d9a3921fff35", ProductLimit, 0, 152},
    };
    std::mt19937 rng(32);
    for (auto [path, sha, writes, singleBytes, paramBytes] : programs) {
        auto bytes = native::read(root / path);
        if (native::digest(bytes) != sha)
            throw std::runtime_error(std::string("unexpected R32Uint program: ") + path);
        unsigned lanes = singleBytes ? 1 : 192;
        unsigned size = singleBytes ? singleBytes : lanes * 4;
        // Identity R32Uint: one unconverted X word per element, no view gap or alias.
        auto out = [device newBufferWithLength:size + 256 options:MTLResourceStorageModeShared];
        if (!out)
            throw std::runtime_error("R32Uint output allocation failed");
        native::Compiled pipeline{};
        for (uint32_t limit : {0u, 1u, 63u, 64u, 65u, 191u, 192u, UINT32_MAX})
            @autoreleasepool {
                uint32_t roots[] = {0, 0, 0, 0, 0, limit};
                auto k = native::compile(bytes, roots, native::Reduction::Direct);
                if (!k.r32Output || k.single != bool(singleBytes) || k.threads != (singleBytes ? 1u : 64u) ||
                    k.accepts(lanes, 0, out.length, paramBytes) ||
                    !k.accepts(lanes, 0, size, paramBytes, true) ||
                    k.accepts(lanes, 0, size - 1, paramBytes, true) ||
                    k.accepts(lanes + 1, 0, out.length, paramBytes, true) ||
                    (paramBytes && k.accepts(lanes, 0, size, paramBytes - 1, true)))
                    throw std::runtime_error(std::string("unexpected R32Uint contract: ") + path);
                if (!pipeline.state || writes == RootLimit)
                    pipeline = native::compileMetal(device, k.source);
                uint32_t params[38];
                for (auto &word : params)
                    word = rng();
                std::vector<uint32_t> expected(out.length / 4);
                for (auto &word : expected)
                    word = rng() | 1u;
                memcpy(out.contents, expected.data(), out.length);
                switch (writes) {
                case ClearOne:
                    expected[0] = 0;
                    break;
                case ResetFour:
                    expected[0] = expected[1] = expected[3] = 0;
                    expected[2] = UINT32_MAX;
                    break;
                case Sparse:
                    expected[0] = expected[8] = 0;
                    expected[1] = expected[2] = expected[9] = expected[10] = 1;
                    break;
                case CopyCount:
                    expected[0] = 6;
                    expected[1] = params[0];
                    expected[2] = expected[3] = 0;
                    break;
                case ClearAll:
                    std::fill_n(expected.begin(), lanes, 0);
                    break;
                case RootLimit:
                    std::fill_n(expected.begin(), std::min(lanes, limit), 0);
                    break;
                case ProductLimit:
                    // Exercise partial groups and wraparound in both multiply and shift.
                    if (limit == UINT32_MAX) {
                        params[36] = params[37] = UINT32_MAX;
                    } else if (limit < lanes) {
                        params[36] = limit == 64 ? 0x20000001u : limit % 8;
                        params[37] = 3;
                    }
                    std::fill_n(expected.begin(), std::min(lanes, (params[36] * params[37]) << 3), 0);
                    break;
                }
                auto cb = [queue commandBuffer];
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:pipeline.state];
                [e setBuffer:out offset:0 atIndex:1];
                if (paramBytes)
                    [e setBytes:params length:paramBytes atIndex:2];
                [e dispatchThreads:MTLSizeMake(lanes, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(k.threads, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted ||
                    memcmp(out.contents, expected.data(), out.length))
                    throw std::runtime_error(std::string("R32Uint output mismatch: ") + path);
            }
    }
    puts("9 identity R32Uint outputs matched CPU references including padding");
}
void singleLane(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root) {
    struct Program {
        const char *path, *sha;
        bool atomicAdd = false;
    };
    constexpr Program programs[] = {
        {"59/59728d809ca6f4fd5f0c3c2a52a7f2a689730ad92d40d541c65bd4ee4c1db3c8.bin",
         "c03a8535cbd50ab81adccec3466fca6b0b1ab152f99775bc64383c2239c78f58"},
        {"3e/3ead96ab96fd64119ebb7975f734927c88fd64eb8b24742d1e6515502b1de371.bin",
         "22a80d85c46f2364dbf8b95a8ccc676272311a2bf402aeeef22f8bd6a34f6e35"},
        {"9b/9bbdbf2eacc821d06cbf3e9348126bee555bcc94b598b7da213f73ed472da2b4.bin",
         "558a02972f49a3bfe3957ea68f8e5e423dca5785e9b8a50eba6f032864418668"},
        {"ac/ac0a990d1e4100f97e33f9d5fb297c0cd931ec911ae730df71fb247060e3ce16.bin",
         "4a6c2eee59e7644ea71edb844e6d7f979a7dd6d6b44a7959a69571fa1a76fbcf"},
        {"ee/ee829cccf8062061786d07e4ff28bd10916a037144726f026154f415dd1c4815.bin",
         "b9e54b4503810b68ec14af53ea0e523129f24951eb26055c660209ca21ad601c"},
        {"ca/ca7946cd9fb13845ccb3b8da3e0692362684874d30cc644da05d5c1d4e523931.bin",
         "840ce9227fe586133346dc8de20bc31e1451162743ec0ffc659e4e9c0e57942f"},
        {"6b/6b48bef1005f4f2fea215cd16159a052887d0af2da2f097843baab3d90d56d5d.bin",
         "ab26f30fad5e43d7c863bd8059f2251c27ddc964622d607f2480ef68ded2166d"},
        {"00/00e6aef268b1ef81cfe821f158d7a6b978234ee2685335917d697e7aba8a03c7.bin",
         "60167f5d51654bfc27e4280ea2ec41699b9b218900b98a6bf9891ed59839f602"},
        {"9a/9ad0d85d14319fb9d5d08140df114ce9848dadc38987dd54bfcdf6d1dae38a48.bin",
         "506c799efe97eec08f26fea83904fa8e82768dc0e612699e2b70834298ea0f9d"},
        {"3a/3ae51cc2b30eae9f0519bbddc929c5b12a049493307563f7e77ee9996916aad0.bin",
         "3190e44b5f26918cd019b14a0fba6d03556ee877d00d08fe8424323f4d1cb4b0"},
        {"5b/5b659025dbf3781d2e2658f663b353b115269fcfba7faf0144fda3569f910783.bin",
         "dc8577abd03f37ea13c5d9253478c44bcd76f5032bcb822b560054adbd273cbf"},
        {"dd/dd300c5b7ad5fad27dcca6d0bbe6670eee8a28b39cb63e693951ad4dd6e69f7e.bin",
         "460774b9c81729c3b5a149e1b3af7bfe6f4fa1a7c5c9de8d26e0df35f4b1ea8d"},
        {"a9/a911dd8e66cfd838518b2f28aaef99255b386ac360b0b87b7f3713d939c16fd1.bin",
         "f5e65c068570e1e961786221f37d966c4e9c26a8f601deb4fbe0deff603ba4e5"},
        {"a1/a119712dc08b0171e16541f0e25011a4de3773643d596e16b224f9860e1407ed.bin",
         "956e0e2d4d00fd848a706807c28d737e17eb4d64fecb191bdc5c6ae0f1e61b9f"},
        {"c3/c331a83aa58c3d3326164d1a711985bca37aa9ffc1f942bff18b36d61b032a0c.bin",
         "21a0d0e8327d6377d6d6455b0689dcd342f9e640548d1c9dc86cffb4726d58ae"},
        {"e1/e127e3469993ae803a4147bb772e51b84c21ead96afde9c58c22b6c524bea49d.bin",
         "e9c1b8b382a2ac6df578f4dcb2ef42f8c7b2b2ffa9c70325b21e93dcc8adcba3"},
        {"f6/f65c5d533661c96e9e1bdce1973f26fa5ad19cf9f8b61a609b39e5bed385d7fe.bin",
         "86698402d67c82ff8c61dcb9486ab17d5c855b1374d6c1b8faf6c2f8b16ca3b7"},
        {"e9/e947e7be26d05c577b496be210c1d8cbd5757d4bafe9a0d7dffeee7a1c1a1ca5.bin",
         "4bb607a9183891389b0625d6c067634804644d0bc34f795b1f50fe743473e238"},
        {"1b/1b6fe0fd2e81c2dc43aa0a406b0496af4487e2e9c749e8cce705ef582cf0ad40.bin",
         "20756688c26201483327372f99f6f7a9c082aa5713d87b9243d7ae3ba68c8d8f"},
        {"48/4848dd3d7139514c6aba0e1f7191911ee8a42ffe09fe9bed4481f9eb18bc315e.bin",
         "b9cf231d16bf73fcc8524d2954a536bf3f2ec679515cd23420086b9e75b3c27a"},
        {"84/8463df89f38deca110407b9c045ad441096e7a37986b32efc24c5cf1d1d8c516.bin",
         "b2cd490860211244454a65d4debe2f7253d28cc95d17049a2b2ab8dd4d342add"},
        {"24/24317e785c8688e327506ac82e13d091facf8cf20cd20ab858a039d4b37b8a8f.bin",
         "cbcac8d4e1c0e11b7542c66a3d51e4b3287f09aea031bfe6db9360d2c6ecacb4"},
        {"7a/7aa76c3da3af43d6be582e1d4ccc1ccdb69de0994e687049632fece202f43938.bin",
         "b19d2ab0219337ec9c938ff98c1fe15e6e006d3b0d13553b603a2d2bf3eefda4"},
        {"f6/f6678ddd3d0a6e2401688c864bfc5c3add5a323d2be9cddba91a63854c3657c0.bin",
         "ca3abb5a8666d8ea948b46dd36a769b149ef57c755933582c753688053fb4142", true},
    };
    uint32_t roots[9] = {0, 0, 0, 0, 0, 16, 0, 0, 4};
    std::mt19937 rng(44);
    for (auto &program : programs)
        @autoreleasepool {
            auto bytes = native::read(root / program.path);
            if (native::digest(bytes) != program.sha)
                throw std::runtime_error("unexpected single lane program");
            auto k = native::compile(bytes, roots);
            if (program.atomicAdd && (k.atomicBytes != 68 || !k.accepts(1, 0, 68, 4) ||
                                      k.accepts(1, 0, 67, 4) || k.accepts(1, 0, 68, 3)))
                throw std::runtime_error("unexpected single lane atomic bounds");
            if (!k.single || k.accepts(2, 4096, 4096, 4096) || !k.accepts(1, 4096, 4096, 4096) ||
                k.accepts(1, 4096, k.output.step - 1, 4096))
                throw std::runtime_error("unexpected single lane contract");
            auto p = native::compileMetal(device, k.source);
            auto make = [&]() {
                auto b = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                if (!b)
                    throw std::runtime_error("buffer allocation failed");
                return b;
            };
            auto in = make(), out = make(), params = make();
            for (unsigned round = 0; round < 6; ++round) {
                auto inputs = std::span(static_cast<uint32_t *>(in.contents), 1024);
                auto uniforms = std::span(static_cast<uint32_t *>(params.contents), 1024);
                std::vector<uint32_t> expected(1024);
                for (auto &x : inputs)
                    x = round == 0 ? 0 : round == 1 ? UINT32_MAX : rng();
                for (auto &x : uniforms)
                    x = rng();
                for (auto &x : expected)
                    x = rng();
                bool wrap = program.atomicAdd && round == 0;
                if (wrap) {
                    uniforms[0] = 3;
                    expected[16] = UINT32_MAX - 1;
                }
                uint32_t addend = uniforms[0];
                memcpy(out.contents, expected.data(), out.length);
                if (!native::interpretSingle(bytes, roots, inputs, uniforms, expected))
                    throw std::runtime_error(std::string("unsupported reference: ") + program.path);
                if (program.atomicAdd) {
                    auto before = static_cast<const uint32_t *>(out.contents);
                    uint32_t sum = wrap ? 1u : before[16] + addend;
                    for (size_t i = 0; i < expected.size(); ++i)
                        if (expected[i] != (i == 16 ? sum : before[i]))
                            throw std::runtime_error("single lane atomic reference mismatch");
                }
                auto cb = [queue commandBuffer];
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:p.state];
                [e setBuffer:in offset:0 atIndex:0];
                [e setBuffer:out offset:0 atIndex:1];
                [e setBuffer:params offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted ||
                    (program.atomicAdd && uniforms[0] != addend) ||
                    memcmp(out.contents, expected.data(), out.length))
                    throw std::runtime_error(std::string("single lane mismatch: ") + program.path);
            }
        }
    printf("%zu one-lane programs matched SSA interpreter\n", std::size(programs));
}
void run(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root, unsigned test,
         unsigned count, unsigned limit, unsigned samples) {
    auto f = fixtures[test];
    auto bytes = native::read(root / f.path);
    if (native::digest(bytes) != f.sha)
        throw std::runtime_error("unknown Xbox payload");
    uint32_t roots[9] = {0, 0, 0, 0, 0, limit, 3, 0, 4};
    auto make = [&](size_t size) {
        auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("allocation failed");
        return b;
    };
    auto in = make(count * 8), out = make(count * f.stride * 4 + 256), params = make(256);
    auto src = static_cast<uint32_t *>(in.contents), u = static_cast<uint32_t *>(params.contents);
    if (!src || !u)
        throw std::runtime_error("missing CPU mapping for probe inputs");
    std::mt19937 rng(count);
    for (unsigned j = 0; j < count * 2; ++j)
        src[j] = rng();
    for (unsigned j = 0; j < 64; ++j)
        u[j] = rng();
    u[0] = u[11] = u[12] = u[13] = limit;
    u[14] = 1;
    if (test == 10) {
        u[2] = limit;
        for (unsigned i = 0; i < count; ++i)
            src[i * 2] = (i * 73 + 29) % count;
    }
    std::vector<uint32_t> expected(out.length / 4, 0xa5a5a5a5);
    for (unsigned i = 0; i < count; ++i)
        if (test == 10) {
            if (i < limit)
                expected[src[2 * i]] = src[2 * i + 1];
        } else
            reference(test, i, limit, src, u, expected.data() + i * f.stride);
    std::vector<native::Compiled> variants;
    for (auto mode : {native::Reduction::Direct, native::Reduction::SIMD, native::Reduction::Group}) {
        if (test && mode != native::Reduction::Direct)
            break;
        auto k = native::compile(bytes, roots, mode);
        if (test == 10) {
            auto valid = [&] {
                return k.acceptsScatter(count, {src, count * 2}, out.length - 256, params.length);
            };
            if (!valid() || k.accepts(count, in.length, out.length, params.length))
                throw std::runtime_error("invalid scatter contract");
            auto first = src[0];
            src[0] = src[2];
            if (valid())
                throw std::runtime_error("duplicate destination");
            src[0] = count;
            if (valid())
                throw std::runtime_error("destination overrun");
            src[0] = first;
            if (!valid())
                throw std::runtime_error("snapshot changed");
        } else if (!k.guarded || !k.accepts(count, in.length, test ? out.length - 256 : 16, params.length) ||
                   (test == 0 && k.atomicBytes != 16) || (test && k.output.step != 4 * f.stride))
            throw std::runtime_error(std::string("unexpected contract: ") + f.path);
        auto p = native::compileMetal(device, k.source);
        if (mode != native::Reduction::Direct && p.state.threadExecutionWidth != 32)
            break;
        if (p.state.maxTotalThreadsPerThreadgroup < k.threads)
            throw std::runtime_error("group too large");
        variants.push_back(p);
    }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *)) {
        if (!test && samples && variants.size() == 3) {
            auto k = native::compile(bytes, roots);
            auto lib = [device newLibraryWithSource:@(k.source.c_str()) options:nil error:nil];
            auto desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = [lib newFunctionWithName:@"specialized"];
            desc.contentionRelief = MTLContentionReliefNone;
            auto p = [device newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:nil];
            if (p && p.maxTotalThreadsPerThreadgroup >= k.threads)
                variants.push_back({p, {}, false});
        }
    }
#endif
    // Packed is diagnostic only. The contract counts original lanes, not uint4 loads.
    const unsigned packed = variants.size();
    if (!test && (!samples || count == 262144) && count % 256 == 0 && in.gpuAddress % 16 == 0) {
        auto k = native::compile(bytes, roots, native::Reduction::Packed);
        if (!k.guarded || k.atomicBytes != 16 || !k.accepts(count, in.length, 16, params.length))
            throw std::runtime_error("unexpected packed atomic contract");
        auto p = native::compileMetal(device, k.source);
        if (p.state.threadExecutionWidth == 32 && p.state.maxTotalThreadsPerThreadgroup >= 64)
            variants.push_back(p);
    }
    auto launch = [&](unsigned variant, unsigned group, unsigned repeats) {
        const unsigned lanes = variant == packed ? count / 4 : count;
        if (variant == packed)
            group = 64;
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:variants[variant].state];
            [e setBuffer:in offset:0 atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e setBuffer:params offset:0 atIndex:2];
            for (unsigned n = 0; n < repeats; ++n)
                [e dispatchThreads:MTLSizeMake(lanes, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                throw std::runtime_error("dispatch error");
            return 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / repeats;
        }
    };
    auto original = native::compile(bytes, roots).threads;
    for (unsigned group : {original, 256u}) {
        if (group != original && (test || !samples))
            continue;
        if (std::any_of(variants.begin(), variants.begin() + packed,
                        [&](auto &v) { return group > v.state.maxTotalThreadsPerThreadgroup; }))
            continue;
        for (unsigned j = 0; j < variants.size(); ++j) {
            memset(out.contents, 0xa5, out.length);
            launch(j, group, 1);
            if (memcmp(out.contents, expected.data(), out.length))
                throw std::runtime_error(std::string("mismatch: ") + f.path);
        }
        if (!samples)
            break;
        std::vector<std::vector<double>> times(variants.size());
        for (unsigned i = 0; i < samples + 3; ++i)
            for (unsigned j = 0; j < variants.size(); ++j) {
                unsigned k = (i + (i % 2 ? variants.size() - 1 - j : j)) % variants.size();
                auto t = launch(k, group, count < 65536 ? 32 : 4);
                if (i >= 3)
                    times[k].push_back(t);
            }
        printf("%u lanes %u group", count, group);
        const char *label[] = {"atomic", "simd", "shared", "relief-off"};
        for (unsigned j = 0; j < times.size(); ++j) {
            auto v = times[j];
            std::sort(v.begin(), v.end());
            printf(" %s %.2f us", j == packed ? "packed64" : label[j], v[samples / 2]);
            auto savings = [&](unsigned candidate, unsigned baseline, const char *prefix) {
                for (unsigned n = 0; n < samples; ++n)
                    v[n] = 100 * (1 - times[candidate][n] / times[baseline][n]);
                std::sort(v.begin(), v.end());
                printf(" (%s%+.1f%% p10 %+.1f%%)", prefix, v[samples / 2], v[(samples - 1) / 10]);
            };
            if (j)
                savings(j, 0, "");
            if (j && j < packed && packed < times.size())
                savings(packed, j, "packed64 vs this ");
        }
        puts("");
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 4)
            throw std::runtime_error("usage: probe CONTAINERS SAMPLES PRIVATE");
        int n = std::stoi(argv[2]);
        if (n < 3 || n > 501)
            throw std::runtime_error("expected 3..501 samples");
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        if (!queue)
            throw std::runtime_error("no Metal queue");
        printf("%s, %zu bytes shared memory\n", device.name.UTF8String,
               size_t(device.maxThreadgroupMemoryLength));
        if (std::string_view(argv[3]) == "1") {
            query<unsigned>(device, "gpuCoreCount");
            query<NSUInteger>(device, "maxComputeThreadgroupMemoryAlignmentBytes");
            for (auto name : {"supportsGPUStatistics", "supportsBufferPrefetchStatistics",
                              "supportsSIMDReduction", "supportsSIMDGroupParallelForwardProgress",
                              "supportsSetThreadgroupPackingDisabled", "supportsMXUNarrowTileSizes"})
                query<BOOL>(device, name);
        }
        swizzles(device, queue, argv[1]);
        maskedShuffles(device, queue);
        mipAgreement(device, queue);
        branchInitializers(device, queue, argv[1]);
        @autoreleasepool {
            materialBlit(device, queue, argv[1], n);
        }
        pairedOutputs(device, queue, argv[1]);
        d16Copies(device, queue, argv[1]);
        d16Zero(device, queue, argv[1]);
        r32Outputs(device, queue, argv[1]);
        singleLane(device, queue, argv[1]);
        for (unsigned test = 0; test < std::size(fixtures); ++test)
            for (unsigned limit : {0u, 1u, 31u, 32u, 33u, 65u, 2048u})
                @autoreleasepool {
                    run(device, queue, argv[1], test, 2048, limit, 0);
                }
        for (unsigned limit : {2u, 3u, 4u, 5u, 127u, 128u, 129u, 255u, 256u, 257u, 2045u, 2046u, 2047u})
            @autoreleasepool {
                run(device, queue, argv[1], 0, 2048, limit, 0);
            }
        puts("11 guarded kernels passed all CPU and padding checks");
        for (unsigned count : {4096u, 262144u, 1048576u})
            @autoreleasepool {
                run(device, queue, argv[1], 0, count, count - 13, n);
            }
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
