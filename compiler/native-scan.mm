#include "native.h"
#import <Metal/Metal.h>
#include <array>
#include <fstream>
#include <stdexcept>
namespace fs = std::filesystem;
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 2)
            throw std::runtime_error("usage: native-scan CONTAINERS");
        auto device = MTLCreateSystemDefaultDevice();
        if (!device)
            throw std::runtime_error("no Metal device");
        unsigned compiled = 0, fallback = 0, invalid = 0;
        fs::create_directories(".build/native");
        // Controlled snapshot shared with replay; not title bindings.
        uint32_t roots[8] = {0, 0, 0, 0, 0, 16, 0, 0};
        for (const auto &entry : fs::recursive_directory_iterator(argv[1])) {
            @autoreleasepool {
                const auto &path = entry.path();
                if (path.extension() != ".bin" || !entry.is_regular_file())
                    continue;
                auto k = native::compile(native::read(path), roots);
                switch (k.route) {
                case native::Route::OtherStage:
                    continue;
                case native::Route::Fallback:
                    ++fallback;
                    continue;
                case native::Route::Invalid:
                    ++invalid;
                    continue;
                case native::Route::Metal:
                    break;
                }
                NSError *err = nil;
                auto lib = [device newLibraryWithSource:@(k.source.c_str()) options:nil error:&err];
                auto fn = [lib newFunctionWithName:@"specialized"];
                auto pso = [device newComputePipelineStateWithFunction:fn error:&err];
                if (!pso)
                    throw std::runtime_error(err ? err.localizedDescription.UTF8String : "no function");
                auto key = path.stem().string();
                std::ofstream out(".build/native/" + key + ".metal");
                out << k.source;
                out.close();
                if (!out)
                    throw std::runtime_error("source write failed");
                printf("%.16s threads %u SIMD %zu in %u B out %u B per lane\n", key.c_str(), k.threads,
                       size_t(pso.threadExecutionWidth), k.input.step, k.output.step);
                ++compiled;
            }
        }
        printf("%u native compute pipelines, %u compute fallbacks, %u invalid containers\n", compiled,
               fallback, invalid);
        return invalid || !compiled;
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
