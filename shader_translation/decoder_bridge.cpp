#include "shader_translation/gfx10.hpp"

// Differential builds only. The caller owns both buffers; no C++ allocations
// or exceptions cross the ABI. One output record per reachable instruction.
namespace {
struct Record {
    uint32_t offset, target;
    uint16_t opcode;
    uint8_t encoding, length, flow;
};
static_assert(sizeof(Record) == 16);
} // namespace
extern "C" size_t martini_decode(const uint8_t* bytes, size_t length, Record* out,
                                 size_t capacity) noexcept {
    try {
        auto decoded = martini::shader::decode({bytes, length});
        if (decoded.size() > capacity) {
            return SIZE_MAX;
        }
        for (const auto& item : decoded) {
            *out++ = {item.offset,
                      item.target,
                      static_cast<uint16_t>(item.opcode),
                      static_cast<uint8_t>(item.encoding),
                      static_cast<uint8_t>(item.length),
                      static_cast<uint8_t>(item.flow)};
        }
        return decoded.size();
    } catch (...) {
        return SIZE_MAX;
    }
}
