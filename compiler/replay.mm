#include "native.h"
#include <CommonCrypto/CommonDigest.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <metal_irconverter/metal_irconverter.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Bytes = std::vector<uint8_t>;
namespace fs = std::filesystem;

// Audited straight-line programs only. Bindings, address ranges and the
// reference expressions below apply to these exact DXBC payloads, not filenames.
enum class Op { FillPair, FillFirst, FillQuad, Dispatch };
struct Recipe {
    const char *prefix;
    const char *digest;
    const char *container, *originalDigest;
    Op op;
    unsigned threads, stride;
};
constexpr Recipe recipes[] = {
    {"8264fa75", "bcdc2551d6022a141f58bed98f6ad96fc4e0ce95fa078a57dca72b0f3f2f4755",
     "0f0b95cf52ddeb266d32cd7f91ead0713c2f4003813d0230a5ea8b8f82b52319",
     "0507a09e85293c6064daeb4e63c2031d5a2c06cf967d8554c0d10082dade282f", Op::FillPair, 64, 2},
    {"ad8b7c5b", "a141d8834bfcf420656abd20b2e896bd20e8408c4d44e37a8914a3c0d7857c03",
     "e4918eaa6752a8a04ce834bcf8ffda8c3bad60520e4054ebad7963775bfd15a5",
     "e5faefabfe58dcaf012d631eabaf837f98de9ccb06b6d589d306b783e2a1303c", Op::FillFirst, 32, 2},
    {"9853581a", "5cd426e6db09c75aa567b8be7324b4b1f840c63bca48ddead64eec9dcf749f48",
     "9146291b38ea9ce1a9eb99f73eeb4e32903b1deee20171e75e0fcb2a68d51903",
     "3be4277983981cfd5b4fdd05505cf44e3a91b7149be735fc2f0243e4cb212926", Op::FillQuad, 64, 4},
    {"96ebd0e8", "13ee23d71fb541c45c2c44c39fd5f577c6067f127096ab0483495de83401afca",
     "d03e92d301ccb71e7a40d3c5d74d38b8c8d286684be2a89a0c1f6a6a965d1ec3",
     "14fbdec23a3bde1c0b230ddda159f8633e2183ff5a2cd74ad22b079da153d45e", Op::Dispatch, 64, 8}};
std::string digest(std::span<const uint8_t> b) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(b.data(), b.size(), hash);
    std::string hex;
    for (auto byte : hash) {
        char pair[3];
        snprintf(pair, 3, "%02x", byte);
        hex += pair;
    }
    return hex;
}
Bytes read(const fs::path &path, const Recipe &r) {
    std::ifstream input(path, std::ios::binary);
    uint32_t header[3];
    if (!input.read(reinterpret_cast<char *>(header), 12) || memcmp(header, "VSH2", 4) || header[1] != 7 ||
        header[2] > 4096)
        throw std::runtime_error("invalid compute record");
    Bytes b(header[2]);
    if (!input.read(reinterpret_cast<char *>(b.data()), b.size()))
        throw std::runtime_error("truncated compute record");
    if (digest(b) != r.digest)
        throw std::runtime_error("unrecognized shader payload; refusing dispatch");
    return b;
}
Pipeline pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSString *name) {
    auto f = [lib newFunctionWithName:name];
    if (!f)
        throw std::runtime_error("missing entry point");
    NSError *error = nil;
    auto state = [device newComputePipelineStateWithFunction:f error:&error];
    if (!state)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return state;
}
template <auto destroy, class T> auto own(T *p) {
    if (!p)
        throw std::runtime_error("Metal Shader Converter failed");
    return std::unique_ptr<T, decltype(destroy)>(p, destroy);
}
Pipeline convert(id<MTLDevice> device, const Bytes &dxbc, IRGPUFamily family) {
    auto compiler = own<IRCompilerDestroy>(IRCompilerCreate());
    IRRootParameter1 constants{};
    constants.ParameterType = IRRootParameterType32BitConstants;
    constants.Constants = {0, 0, 8};
    IRVersionedRootSignatureDescriptor desc{};
    desc.version = IRRootSignatureVersion_1_1;
    desc.desc_1_1 = {1, &constants, 0, nullptr, static_cast<IRRootSignatureFlags>(0xc00)};
    auto root = own<IRRootSignatureDestroy>(IRRootSignatureCreateFromDescriptor(&desc, nullptr));
    IRCompilerSetGlobalRootSignature(compiler.get(), root.get());
    IRCompilerSetMinimumGPUFamily(compiler.get(), family);
    auto in = own<IRObjectDestroy>(IRObjectCreateFromDXIL(dxbc.data(), dxbc.size(), IRBytecodeOwnershipNone));
    auto out = own<IRObjectDestroy>(IRCompilerAllocCompileAndLink(compiler.get(), "main", in.get(), nullptr));
    auto binary = own<IRMetalLibBinaryDestroy>(IRMetalLibBinaryCreate());
    if (!IRObjectGetMetalLibBinary(out.get(), IRShaderStageCompute, binary.get()))
        throw std::runtime_error("no compute library");
    NSError *err = nil;
    auto lib = [device newLibraryWithData:IRMetalLibGetBytecodeData(binary.get()) error:&err];
    if (!lib)
        throw std::runtime_error(err.localizedDescription.UTF8String);
    return pipeline(device, lib, @"main");
}
Pipeline direct(id<MTLDevice> device, const native::Kernel &kernel) {
    auto src = @(kernel.source.c_str());
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:src options:nil error:&error];
    if (!lib)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return pipeline(device, lib, @"specialized");
}
void run(id<MTLDevice> device, const Recipe &r, const Bytes &bytes, const fs::path &containers,
         unsigned samples) {
    auto original =
        native::read(containers / std::string(r.container, 2) / (std::string(r.container) + ".bin"));
    if (digest(original) != r.originalDigest)
        throw std::runtime_error("unexpected Xbox program");
    uint32_t constants[8] = {};
    if (r.op == Op::FillQuad)
        constants[5] = 16;
    auto kernel = native::compile(original, constants);
    native::Binding input{}, output{4, 0, r.stride * 4};
    if (r.op == Op::FillFirst)
        output = {5, 64, 8};
    if (r.op == Op::Dispatch) {
        input = {4, 0, 8};
        output.offset = 32;
    }
    if (kernel.route != native::Route::Metal || kernel.threads != r.threads || kernel.input != input ||
        kernel.output != output)
        throw std::runtime_error("unsupported native binding contract");
    std::array<Pipeline, 3> states = {convert(device, bytes, IRGPUFamilyApple10),
                                      convert(device, bytes, IRGPUFamilyApple11), direct(device, kernel)};
    auto queue = [device newCommandQueue];
    if (!queue)
        throw std::runtime_error("no command queue");
    for (unsigned count : {4096u, 262144u, 1048576u}) {
        @autoreleasepool {
            auto make = [&](size_t n) {
                auto buffer = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
                if (!buffer)
                    throw std::runtime_error("allocation failed");
                return buffer;
            };
            Buffer in = make(count * 8), out = make(count * r.stride * 4 + 256);
            auto *data = static_cast<uint32_t *>(in.contents);
            std::mt19937 rng(count);
            for (unsigned i = 0; i < 2 * count; ++i)
                data[i] = rng();
            data[1] = 0;
            data[3] = UINT32_MAX;
            data[5] = 65;
            std::vector<uint32_t> expected(out.length / 4, 0xa5a5a5a5);
            for (unsigned i = 0; i < count; ++i) {
                auto *p = &expected[i * r.stride];
                switch (r.op) {
                case Op::FillPair:
                    p[0] = 65535;
                    p[1] = 0;
                    break;
                case Op::FillFirst:
                    p[0] = 0x7f7fffff;
                    break;
                case Op::FillQuad:
                    p[0] = p[3] = 0;
                    p[1] = p[2] = 1;
                    break;
                case Op::Dispatch:
                    p[0] = (data[2 * i + 1] + 63u) / 64;
                    p[1] = p[2] = 1;
                    break;
                }
            }
            struct Descriptor {
                uint64_t address, texture, length;
            };
            Descriptor heap[3]{};
            for (auto &d : heap)
                d = {out.gpuAddress, 0, count * r.stride * 4};
            if (r.op == Op::Dispatch)
                heap[0] = {in.gpuAddress, 0, in.length};
            if (in == out || !kernel.accepts(count, in.length, out.length - 256))
                throw std::runtime_error("unsafe native launch");
            auto measure = [&](unsigned variant, unsigned repeats) {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:states[variant]];
                    if (variant == 2) {
                        [enc setBuffer:in offset:0 atIndex:0];
                        [enc setBuffer:out offset:0 atIndex:1];
                    } else {
                        [enc setBytes:heap length:sizeof heap atIndex:0];
                        [enc setBytes:constants length:sizeof constants atIndex:2];
                        [enc useResource:out usage:MTLResourceUsageWrite];
                        if (r.op == Op::Dispatch)
                            [enc useResource:in usage:MTLResourceUsageRead];
                    }
                    for (unsigned n = 0; n < repeats; ++n)
                        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(variant == 2 ? 256 : r.threads, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                        throw std::runtime_error("dispatch failed");
                    return 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / repeats;
                }
            };
            for (unsigned k = 0; k < 3; ++k) {
                memset(out.contents, 0xa5, out.length);
                measure(k, 1);
                if (memcmp(out.contents, expected.data(), out.length))
                    throw std::runtime_error(std::string(r.prefix) + " mismatch at variant " +
                                             std::to_string(k));
            }
            std::array<std::vector<double>, 3> times;
            for (unsigned i = 0; i < samples + 3; ++i)
                for (unsigned j = 0; j < 3; ++j) {
                    unsigned k = (i + (i % 2 ? 2 - j : j)) % 3;
                    double t = measure(k, count < 65536 ? 64 : 4);
                    if (i >= 3)
                        times[k].push_back(t);
                }
            for (auto &v : times)
                std::sort(v.begin(), v.end());
            printf("%s %7u lanes Apple10 %7.2f us Apple11 %7.2f us native %7.2f us\n", r.prefix, count,
                   times[0][samples / 2], times[1][samples / 2], times[2][samples / 2]);
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 4)
            throw std::runtime_error("usage: replay CACHE SAMPLES CONTAINERS");
        int n = std::stoi(argv[2]);
        if (n < 3 || n > 501)
            throw std::runtime_error("expected 3..501 samples");
        auto device = MTLCreateSystemDefaultDevice();
        if (![device supportsFamily:MTLGPUFamilyApple11])
            throw std::runtime_error("requires Apple 11");
        for (auto &r : recipes) {
            fs::path file;
            for (auto &entry : fs::recursive_directory_iterator(argv[1])) {
                const auto &p = entry.path();
                if ((p.parent_path().filename().string() + p.filename().string()).starts_with(r.prefix)) {
                    if (!file.empty())
                        throw std::runtime_error("ambiguous cache entry");
                    file = p;
                }
            }
            if (file.empty())
                throw std::runtime_error(std::string("missing cache entry ") + r.prefix);
            run(device, r, read(file, r), argv[3], n);
        }
        return 0;
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
