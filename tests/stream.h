#pragma once

#include "render_pass/compiler.h"

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace martini::test {

using Stream = std::vector<Word>;

// Synthetic packets in the Rust writer's wire format, independent of the JIT decoder.
inline std::size_t append(Stream& stream, Kind kind, std::initializer_list<Word> operands) {
    const auto offset = stream.size();
    stream.push_back(((operands.size() + 1) << 16U) | static_cast<Word>(kind));
    stream.insert(stream.end(), operands);
    return offset;
}

} // namespace martini::test
