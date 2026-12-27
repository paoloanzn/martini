#pragma once
#include "shader_translation/control_flow.hpp"
#include "shader_translation/instruction_operands.hpp"

#include <unordered_map>
namespace martini::shader {
// Scalar registers 0..127, the scalar carry/condition, then vector lanes 0..255.
using Register = uint16_t;
inline constexpr Register condition = 128, firstVector = 129, registerCount = 385;
using Value = uint32_t;
struct Binding {
    Register reg;
    Value value = UINT32_MAX;
};
struct Operation {
    Instruction machine;
    Fields fields;
    std::vector<Binding> reads, writes;
};
struct Merge {
    Binding result;
    std::vector<Value> arguments;
};
struct Body {
    std::vector<Operation> operations;
    std::vector<Merge> merges;
};
struct RegisterValues {
    ControlFlow flow;
    std::vector<Body> bodies;
    std::vector<Binding> inputs;
    bool wave64;
    unsigned vectorRegisters;
};
using RelativeLimits = std::unordered_map<uint32_t, uint8_t>;
RegisterValues buildValues(Bytes code, bool wave64, unsigned vectorRegisters,
                           const RelativeLimits& limits = {});
} // namespace martini::shader
