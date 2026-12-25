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
    Op op;
    unsigned threads, stride;
};
constexpr Recipe recipes[] = {
    {"8264fa75", "bcdc2551d6022a141f58bed98f6ad96fc4e0ce95fa078a57dca72b0f3f2f4755", Op::FillPair, 64, 2},
    {"ad8b7c5b", "a141d8834bfcf420656abd20b2e896bd20e8408c4d44e37a8914a3c0d7857c03", Op::FillFirst, 32, 2},
    {"9853581a", "5cd426e6db09c75aa567b8be7324b4b1f840c63bca48ddead64eec9dcf749f48", Op::FillQuad, 64, 4},
    {"96ebd0e8", "13ee23d71fb541c45c2c44c39fd5f577c6067f127096ab0483495de83401afca", Op::Dispatch, 64, 8}};
Bytes read(const fs::path &path, const Recipe &r) {
    std::ifstream input(path, std::ios::binary);
    uint32_t header[3];
    if (!input.read(reinterpret_cast<char *>(header), 12) || memcmp(header, "VSH2", 4) || header[1] != 7 ||
        header[2] > 4096)
        throw std::runtime_error("invalid compute record");
    Bytes b(header[2]);
    if (!input.read(reinterpret_cast<char *>(b.data()), b.size()))
        throw std::runtime_error("truncated compute record");
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(b.data(), b.size(), hash);
    std::string hex;
    for (auto byte : hash) {
        char pair[3];
        snprintf(pair, 3, "%02x", byte);
        hex += pair;
    }
    if (hex != r.digest)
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
Pipeline direct(id<MTLDevice> device, Op op) {
    const char *body = nullptr;
    switch (op) {
    case Op::FillPair:
        body = "((device uint2*)out)[i]=uint2(65535,0);";
        break;
    case Op::FillFirst:
        body = "out[2*i]=0x7f7fffffu;";
        break;
    case Op::FillQuad:
        body = "((device uint4*)out)[i]=uint4(0,1,1,0);";
        break;
    case Op::Dispatch:
        body = "out[8*i]=(in[i].y+63u)>>6;out[8*i+1]=1;out[8*i+2]=1;";
        break;
    }
    auto src = [NSString
        stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal; kernel void specialized(device const uint2* in "
            @"[[buffer(0)]],device uint* out [[buffer(1)]],uint i [[thread_position_in_grid]]){%s}",
            body];
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:src options:nil error:&error];
    if (!lib)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return pipeline(device, lib, @"specialized");
}
void run(id<MTLDevice> device, const Recipe &r, const Bytes &bytes, unsigned samples) {
    std::array<Pipeline, 3> states = {convert(device, bytes, IRGPUFamilyApple10),
                                      convert(device, bytes, IRGPUFamilyApple11), direct(device, r.op)};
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
            uint32_t constants[8] = {};
            if (r.op == Op::FillQuad)
                constants[5] = 16;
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
            printf("%s %7u lanes Apple10 %7.2f us Apple11 %7.2f us direct %7.2f us\n", r.prefix, count,
                   times[0][samples / 2], times[1][samples / 2], times[2][samples / 2]);
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 3)
            throw std::runtime_error("usage: replay CACHE SAMPLES");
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
            run(device, r, read(file, r), n);
        }
        return 0;
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
