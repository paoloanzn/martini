#pragma once

#include "compiler.h"
#include "layout.h"

#include <cstddef>
#include <cstdint>
#include <memory>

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
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace martini
