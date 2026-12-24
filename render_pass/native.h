#pragma once

#include "compiler.h"
#include "layout.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace llvm::orc {
class LLJIT;
}

namespace martini {

// Zero on guard failure, otherwise 1 + elided command count. Caller checks span length.
using NativePass = std::uint32_t (*)(void*, const Word*);

class NativeCompiler {
public:
    NativeCompiler();
    ~NativeCompiler();
    NativeCompiler(const NativeCompiler&) = delete;
    NativeCompiler& operator=(const NativeCompiler&) = delete;

    [[nodiscard]] NativePass
    compile(const Layout& layout, const Encoders& encoders, std::size_t id);

private:
    std::unique_ptr<llvm::orc::LLJIT> jit_;
};

} // namespace martini
