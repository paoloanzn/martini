#pragma once
#include <CommonCrypto/CommonDigest.h>
#import <Metal/Metal.h>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>

namespace native {
inline std::string digest(std::span<const uint8_t> bytes) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), bytes.size(), hash);
    std::string hex;
    for (auto byte : hash) {
        char pair[3];
        snprintf(pair, 3, "%02x", byte);
        hex += pair;
    }
    return hex;
}
struct Compiled {
    id<MTLComputePipelineState> state;
    std::string path;
    bool hit;
};
// Binary archives accelerate the device compilation step. Metal still needs
// the function from the source library to match its pipeline descriptor.
inline Compiled compileMetal(id<MTLDevice> device, const std::string &source) {
    std::filesystem::create_directories(".build/native");
    auto identity = std::to_string(device.registryID) + ":" +
                    NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String + ":" + source;
    std::string path =
        ".build/native/" + digest({reinterpret_cast<const uint8_t *>(identity.data()), identity.size()});
    NSString *base = @(path.c_str());
    NSURL *url = [NSURL fileURLWithPath:[base stringByAppendingPathExtension:@"archive"]];
    NSError *error = nil;
    NSString *text = @(source.c_str());
    // The marker is part of the archive key: never reuse a fast-math pipeline
    // for a graph whose operation order and signed-zero behavior are observable.
    MTLCompileOptions *options = nil;
    if (source.starts_with("// native:math-safe\n")) {
        options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
    }
    auto library = [device newLibraryWithSource:text options:options error:&error];
    if (!library)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    auto desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = [library newFunctionWithName:@"specialized"];
    if (!desc.computeFunction)
        throw std::runtime_error("missing native entry");
    auto archiveDesc = [MTLBinaryArchiveDescriptor new];
    if ([url checkResourceIsReachableAndReturnError:nil]) {
        archiveDesc.url = url;
        auto archive = [device newBinaryArchiveWithDescriptor:archiveDesc error:nil];
        if (archive) {
            desc.binaryArchives = @[ archive ];
            auto hit = [device newComputePipelineStateWithDescriptor:desc
                                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                          reflection:nil
                                                               error:nil];
            if (hit)
                return {hit, path, true};
            desc.binaryArchives = @[];
        }
        archiveDesc.url = nil;
    }
    auto state = [device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&error];
    if (!state)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    auto archive = [device newBinaryArchiveWithDescriptor:archiveDesc error:&error];
    if (!archive || ![archive addComputePipelineFunctionsWithDescriptor:desc error:&error] ||
        ![archive serializeToURL:url error:&error])
        fprintf(stderr, "Metal archive unavailable: %s\n", error.localizedDescription.UTF8String);
    if (![text writeToFile:[base stringByAppendingPathExtension:@"metal"]
                atomically:YES
                  encoding:NSUTF8StringEncoding
                     error:&error])
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return {state, path, false};
}
} // namespace native
