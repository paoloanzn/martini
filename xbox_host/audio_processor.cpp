#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <mach/vm_statistics.h>
#include <numbers>
#include <pthread.h>
#include <set>
#include <sys/mman.h>
#include <thread>

namespace martini::xbox {
// XMA2 packet and frame decoding follows BareMetalVI 9e50e77 (xma.rs),
// derived from FFmpeg wmaprodec.c and wmaprodata.h (LGPL-2.1-or-later,
// used here under GPL-3.0-or-later). All bit offsets are MSB first.
namespace xma {
inline constexpr size_t packetBytes = 2048, packetBits = packetBytes * 8, frameSamples = 512,
                        subframeSamples = 128;
struct Frame {
    std::array<uint8_t, 4096> bytes;
    size_t bits = 0, start = 0, next = 0;
};
class Packets {
    std::span<const uint8_t> data_;
    uint32_t header(size_t packet) const {
        if (packet >= data_.size() / packetBytes) {
            return 0;
        }
        uint32_t word;
        std::memcpy(&word, data_.data() + packet * packetBytes, 4);
        return std::byteswap(word);
    }
    size_t first(size_t packet) const {
        return packet * packetBits + 32 + ((header(packet) >> 11) & 0x7fff);
    }
    size_t following(size_t packet) const {
        return packet + 1 + (header(packet) & 255);
    }
    uint32_t read(size_t& at, unsigned n) const {
        uint32_t value = 0;
        while (n) {
            if (at % packetBits == 0) {
                size_t index = at / packetBits;
                at = (index ? following(index - 1) : 0) * packetBits + 32;
            }
            if (at / 8 >= data_.size()) {
                return 0;
            }
            auto take = std::min(n, 8 - unsigned(at % 8));
            value = (value << take) | ((data_[at / 8] >> (8 - at % 8 - take)) & ((1u << take) - 1));
            n -= take;
            at += take;
        }
        return value;
    }
    size_t nextFrame(size_t start, size_t end) const {
        auto index = start / packetBits;
        size_t number = 1;
        for (auto at = first(index); at < start; ++number) {
            auto pos = at;
            auto length = read(pos, 15);
            if (length <= 15) {
                return 0;
            }
            at += length;
        }
        bool last = number >= (header(index) >> 26);
        bool continuation = end / packetBits != index && !(header(end / packetBits) >> 26);
        if (end % packetBits == 0 || (last && end / packetBits == index) || continuation) {
            size_t packet = following((end - 1) / packetBits);
            while (packet < data_.size() / packetBytes && !(header(packet) >> 26)) {
                packet = following(packet);
            }
            end = first(packet);
        }
        return end / 8 < data_.size() ? end : 0;
    }

  public:
    explicit Packets(std::span<const uint8_t> data) : data_(data) {}
    bool gather(size_t start, Frame& frame) const {
        auto at = start < 32 ? first(0) : start;
        frame.start = at;
        frame.bits = read(at, 15);
        if (frame.bits <= 15 || frame.bits == 0x7fff) {
            return false;
        }
        at = frame.start;
        size_t i = 0;
        for (; i < frame.bits / 8; ++i) {
            if (at / 8 >= data_.size()) {
                return false;
            }
            frame.bytes[i] = read(at, 8);
        }
        if (unsigned tail = frame.bits % 8) {
            frame.bytes[i] = read(at, tail) << (8 - tail);
        }
        if (at > data_.size() * 8) {
            return false;
        }
        frame.next = nextFrame(frame.start, at);
        return true;
    }
};
struct Bits {
    std::span<const uint8_t> data;
    size_t pos, end;
    uint32_t peek() const {
        uint64_t word = 0;
        auto byte = pos / 8;
        if (byte < data.size()) {
            std::memcpy(&word, data.data() + byte, std::min<size_t>(8, data.size() - byte));
        }
        return (std::byteswap(word) << (pos % 8)) >> 32;
    }
    uint32_t read(unsigned n) {
        if (!n) {
            return 0;
        }
        auto value = peek() >> (32 - n);
        pos += n;
        return value;
    }
    bool bit() {
        return read(1);
    }
    uint32_t large() {
        unsigned n = 8;
        while (n < 32 && bit()) {
            n += 8;
        }
        return read(std::min(n, 31u));
    }
};
struct Symbol {
    int value;
    unsigned length;
};
struct Code {
    uint32_t prefix;
    int value;
    unsigned length;
};
template <size_t N> struct Book {
    std::array<Code, N> codes;
    consteval explicit Book(const Symbol (&entries)[N]) {
        uint64_t prefix = 0;
        for (size_t i = 0; i < N; ++i) {
            auto [value, length] = entries[i];
            codes[i] = {uint32_t(prefix), value, length};
            prefix += uint64_t(1) << (32 - length);
        }
    }
    int read(Bits& bits) const {
        auto entry = std::prev(std::ranges::upper_bound(codes, bits.peek(), {}, &Code::prefix));
        bits.pos += entry->length;
        return entry->value;
    }
};

// Canonical code order, signed scale deltas and vector escape offsets.
inline constexpr Book<121> scaleDelta(
    {{-2, 5},   {4, 6},    {6, 7},    {5, 7},    {2, 5},    {3, 6},    {8, 9},    {9, 10},
     {-6, 15},  {-41, 19}, {-40, 19}, {-39, 19}, {-38, 19}, {-37, 19}, {-36, 19}, {-35, 19},
     {-34, 19}, {-33, 19}, {-32, 19}, {-31, 19}, {-30, 19}, {-29, 19}, {-28, 19}, {-27, 19},
     {-26, 19}, {-43, 19}, {-24, 19}, {-23, 19}, {-22, 19}, {-21, 19}, {-20, 19}, {-19, 19},
     {-18, 19}, {-17, 19}, {-16, 19}, {-15, 19}, {-14, 19}, {-13, 19}, {-12, 19}, {-11, 19},
     {-10, 19}, {-9, 19},  {-8, 19},  {-45, 19}, {-44, 19}, {-46, 19}, {-47, 19}, {-48, 19},
     {-49, 19}, {-50, 19}, {-60, 19}, {-51, 19}, {-52, 19}, {-53, 19}, {-54, 19}, {-55, 19},
     {-56, 19}, {-5, 13},  {10, 13},  {-57, 19}, {-58, 19}, {-59, 19}, {-25, 19}, {11, 19},
     {12, 19},  {13, 19},  {14, 19},  {15, 19},  {16, 19},  {17, 19},  {18, 19},  {19, 19},
     {20, 19},  {21, 19},  {22, 19},  {23, 19},  {24, 19},  {25, 19},  {26, 19},  {27, 19},
     {28, 19},  {29, 19},  {30, 19},  {31, 19},  {32, 19},  {33, 19},  {34, 19},  {35, 19},
     {36, 19},  {37, 19},  {38, 19},  {39, 19},  {40, 19},  {41, 19},  {42, 19},  {43, 19},
     {44, 19},  {45, 19},  {46, 19},  {47, 19},  {48, 19},  {49, 19},  {50, 19},  {51, 19},
     {52, 19},  {53, 19},  {54, 19},  {55, 19},  {56, 19},  {57, 19},  {58, 19},  {59, 19},
     {60, 19},  {-42, 18}, {-7, 16},  {-4, 11},  {-3, 8},   {7, 7},    {1, 3},    {-1, 2},
     {0, 1}});
inline constexpr Book<120> scaleRun(
    {{103, 7},  {80, 11},  {60, 11},  {18, 10},  {56, 10},  {21, 12},  {90, 12},  {58, 11},
     {27, 11},  {69, 12},  {84, 15},  {48, 15},  {86, 14},  {47, 13},  {19, 10},  {32, 9},
     {78, 6},   {5, 5},    {28, 4},   {53, 5},   {9, 7},    {31, 8},   {38, 8},   {10, 7},
     {88, 11},  {25, 12},  {105, 12}, {118, 11}, {23, 12},  {82, 14},  {98, 16},  {110, 16},
     {108, 15}, {93, 13},  {68, 10},  {72, 12},  {97, 12},  {81, 12},  {42, 12},  {64, 8},
     {4, 4},    {1, 2},    {7, 6},    {14, 7},   {0, 9},    {55, 9},   {61, 9},   {117, 10},
     {24, 12},  {44, 12},  {67, 12},  {70, 16},  {99, 18},  {96, 21},  {95, 21},  {2, 21},
     {77, 21},  {52, 21},  {111, 21}, {102, 20}, {101, 17}, {46, 15},  {73, 15},  {109, 15},
     {51, 14},  {92, 14},  {30, 7},   {11, 7},   {66, 7},   {15, 8},   {16, 8},   {116, 9},
     {65, 9},   {57, 10},  {59, 10},  {115, 9},  {12, 7},   {35, 9},   {17, 9},   {41, 9},
     {20, 11},  {91, 11},  {26, 12},  {75, 15},  {45, 15},  {107, 14}, {83, 14},  {100, 15},
     {89, 15},  {43, 11},  {62, 9},   {37, 9},   {104, 8},  {6, 5},    {39, 8},   {40, 9},
     {34, 9},   {79, 7},   {8, 6},    {63, 6},   {87, 12},  {94, 14},  {49, 14},  {50, 13},
     {22, 11},  {119, 10}, {33, 9},   {36, 9},   {113, 11}, {106, 12}, {112, 13}, {71, 15},
     {85, 15},  {74, 14},  {76, 10},  {114, 7},  {29, 5},   {54, 6},   {13, 6},   {3, 2}});
inline constexpr Book<272>
    coeff0({{2, 2},    {25, 9},   {111, 14}, {94, 14},  {69, 13},  {58, 12},  {87, 13},  {93, 14},
            {136, 15}, {135, 15}, {59, 12},  {37, 10},  {34, 10},  {36, 10},  {82, 13},  {182, 14},
            {120, 15}, {138, 15}, {195, 12}, {45, 11},  {168, 13}, {216, 14}, {178, 14}, {86, 13},
            {140, 15}, {219, 15}, {186, 14}, {162, 12}, {239, 12}, {18, 8},   {156, 10}, {35, 10},
            {127, 15}, {236, 15}, {109, 14}, {85, 13},  {180, 14}, {253, 14}, {88, 13},  {147, 15},
            {268, 20}, {264, 20}, {256, 19}, {266, 21}, {270, 21}, {262, 20}, {260, 19}, {248, 17},
            {246, 17}, {252, 18}, {258, 18}, {137, 15}, {189, 15}, {230, 13}, {64, 12},  {179, 14},
            {146, 15}, {208, 15}, {101, 14}, {118, 15}, {238, 15}, {163, 12}, {46, 11},  {9, 6},
            {153, 7},  {0, 8},    {26, 9},   {247, 13}, {169, 13}, {76, 13},  {202, 14}, {131, 14},
            {194, 11}, {38, 10},  {13, 7},   {19, 8},   {132, 14}, {106, 14}, {191, 14}, {97, 14},
            {65, 12},  {198, 13}, {77, 13},  {62, 12},  {66, 12},  {164, 12}, {48, 11},  {27, 9},
            {81, 13},  {183, 14}, {102, 14}, {60, 12},  {47, 11},  {49, 11},  {159, 11}, {227, 9},
            {20, 8},   {14, 7},   {112, 14}, {263, 15}, {144, 15}, {217, 14}, {104, 14}, {63, 12},
            {79, 13},  {209, 15}, {269, 16}, {250, 17}, {254, 17}, {203, 14}, {241, 12}, {196, 12},
            {61, 12},  {220, 15}, {148, 15}, {124, 14}, {185, 14}, {100, 14}, {80, 13},  {78, 13},
            {193, 9},  {28, 9},   {50, 11},  {235, 11}, {41, 10},  {1, 7},    {10, 6},   {171, 13},
            {226, 15}, {150, 15}, {103, 14}, {114, 14}, {115, 14}, {170, 13}, {105, 14}, {211, 15},
            {149, 15}, {249, 13}, {108, 14}, {188, 14}, {107, 14}, {255, 14}, {231, 10}, {155, 9},
            {42, 10},  {40, 10},  {55, 11},  {160, 11}, {39, 10},  {21, 8},   {29, 9},   {215, 13},
            {234, 14}, {184, 14}, {228, 12}, {51, 11},  {116, 14}, {142, 15}, {145, 15}, {172, 13},
            {165, 12}, {181, 14}, {130, 14}, {113, 14}, {117, 14}, {89, 13},  {128, 14}, {204, 14},
            {3, 3},    {7, 5},    {154, 8},  {157, 10}, {43, 10},  {141, 15}, {265, 15}, {133, 14},
            {225, 14}, {271, 16}, {244, 16}, {221, 15}, {74, 12},  {54, 11},  {56, 11},  {52, 11},
            {15, 7},   {222, 8},  {22, 8},   {30, 9},   {83, 12},  {199, 13}, {173, 13}, {73, 12},
            {123, 14}, {210, 15}, {143, 15}, {175, 13}, {44, 10},  {53, 11},  {237, 11}, {174, 13},
            {139, 14}, {134, 14}, {110, 13}, {218, 14}, {129, 14}, {161, 11}, {213, 10}, {177, 13},
            {267, 15}, {151, 15}, {125, 14}, {67, 12},  {223, 11}, {5, 4},    {11, 6},   {192, 6},
            {23, 8},   {214, 12}, {243, 12}, {166, 12}, {200, 13}, {176, 13}, {68, 12},  {224, 13},
            {187, 13}, {257, 14}, {261, 14}, {232, 13}, {96, 13},  {251, 13}, {31, 9},   {16, 7},
            {32, 9},   {57, 11},  {207, 14}, {121, 14}, {91, 13},  {126, 14}, {119, 14}, {99, 13},
            {158, 10}, {24, 8},   {212, 7},  {8, 5},    {33, 9},   {70, 12},  {92, 13},  {205, 14},
            {240, 15}, {242, 15}, {75, 12},  {197, 12}, {233, 10}, {259, 14}, {190, 14}, {98, 13},
            {71, 12},  {201, 13}, {122, 14}, {206, 14}, {72, 12},  {90, 13},  {95, 13},  {84, 12},
            {167, 12}, {245, 12}, {229, 9},  {17, 7},   {12, 6},   {4, 3},    {152, 4},  {6, 4}});
inline constexpr Book<244>
    coeff1({{2, 2},    {3, 3},    {102, 3},  {4, 4},    {148, 6},  {134, 9},  {171, 10}, {18, 10},
            {11, 8},   {159, 8},  {14, 9},   {156, 14}, {235, 15}, {61, 15},  {38, 13},  {153, 13},
            {48, 14},  {49, 14},  {23, 11},  {203, 13}, {208, 19}, {204, 19}, {129, 18}, {94, 17},
            {87, 16},  {62, 15},  {174, 15}, {147, 15}, {29, 12},  {191, 12}, {64, 15},  {65, 15},
            {146, 14}, {164, 13}, {142, 5},  {132, 4},  {103, 5},  {154, 7},  {165, 9},  {181, 11},
            {109, 12}, {30, 12},  {86, 16},  {92, 16},  {239, 15}, {138, 14}, {39, 13},  {50, 14},
            {115, 15}, {238, 21}, {228, 21}, {236, 21}, {222, 21}, {216, 20}, {226, 20}, {196, 18},
            {192, 17}, {120, 16}, {221, 14}, {51, 14},  {24, 11},  {143, 8},  {7, 6},    {9, 7},
            {152, 10}, {136, 12}, {160, 12}, {241, 15}, {66, 15},  {168, 14}, {219, 14}, {113, 14},
            {193, 12}, {19, 10},  {173, 10}, {105, 8},  {149, 9},  {15, 9},   {205, 13}, {207, 13},
            {125, 17}, {190, 17}, {182, 16}, {68, 15},  {70, 15},  {67, 15},  {137, 13}, {31, 12},
            {223, 14}, {116, 15}, {210, 19}, {220, 19}, {198, 18}, {126, 17}, {88, 16},  {41, 13},
            {25, 11},  {40, 13},  {73, 15},  {243, 15}, {53, 14},  {195, 12}, {183, 11}, {225, 14},
            {52, 14},  {71, 15},  {121, 16}, {89, 16},  {170, 14}, {55, 14},  {69, 15},  {83, 15},
            {209, 13}, {108, 11}, {32, 12},  {54, 14},  {122, 16}, {184, 16}, {176, 15}, {42, 13},
            {12, 8},   {161, 8},  {6, 5},    {167, 9},  {106, 9},  {20, 10},  {145, 12}, {111, 13},
            {43, 13},  {26, 11},  {175, 10}, {107, 10}, {34, 12},  {33, 12},  {197, 12}, {74, 15},
            {128, 17}, {232, 20}, {212, 20}, {224, 19}, {202, 18}, {90, 16},  {57, 14},  {227, 14},
            {97, 16},  {93, 16},  {140, 15}, {185, 11}, {27, 11},  {16, 9},   {158, 11}, {211, 13},
            {56, 14},  {117, 15}, {72, 15},  {166, 13}, {91, 16},  {95, 16},  {80, 15},  {101, 16},
            {194, 17}, {127, 17}, {82, 15},  {21, 10},  {144, 10}, {177, 10}, {151, 6},  {10, 7},
            {157, 7},  {8, 6},    {5, 4},    {13, 8},   {0, 9},    {213, 13}, {46, 13},  {199, 12},
            {35, 12},  {162, 12}, {135, 10}, {169, 9},  {45, 13},  {59, 14},  {114, 14}, {44, 13},
            {188, 16}, {186, 16}, {75, 15},  {79, 15},  {118, 15}, {187, 11}, {112, 13}, {139, 14},
            {178, 15}, {81, 15},  {110, 12}, {28, 11},  {163, 8},  {133, 6},  {104, 6},  {17, 9},
            {22, 10},  {229, 14}, {172, 14}, {217, 13}, {201, 12}, {36, 12},  {218, 20}, {242, 22},
            {240, 22}, {234, 21}, {230, 19}, {206, 18}, {200, 18}, {214, 18}, {130, 17}, {131, 17},
            {141, 15}, {84, 15},  {76, 15},  {215, 13}, {58, 14},  {231, 14}, {233, 14}, {180, 15},
            {77, 15},  {37, 12},  {189, 11}, {179, 10}, {155, 10}, {47, 13},  {96, 16},  {99, 16},
            {119, 15}, {63, 14},  {237, 14}, {78, 15},  {85, 15},  {60, 14},  {98, 16},  {100, 16},
            {124, 16}, {123, 16}, {150, 11}, {1, 7}});
inline constexpr Book<127>
    vec4({{-1, 1},     {4369, 6},   {274, 8},    {8194, 10},  {4145, 10}, {12544, 10}, {8224, 10},
          {289, 8},    {4624, 8},   {514, 10},   {19, 10},    {8705, 9},  {8209, 8},   {4354, 8},
          {4130, 9},   {16384, 12}, {5120, 12},  {8960, 11},  {320, 12},  {1040, 12},  {50, 11},
          {4640, 9},   {545, 9},    {4609, 8},   {529, 8},    {512, 9},   {8450, 9},   {4384, 8},
          {4129, 8},   {32, 9},     {8210, 9},   {4, 12},     {65, 12},   {4160, 12},  {1280, 14},
          {80, 14},    {5, 13},     {800, 11},   {8195, 11},  {8480, 9},  {8448, 8},   {4610, 9},
          {530, 9},    {560, 11},   {768, 11},   {12289, 10}, {8225, 9},  {18, 8},     {4096, 6},
          {1, 6},      {4368, 6},   {273, 6},    {4353, 6},   {4113, 6},  {12290, 11}, {16640, 11},
          {12304, 10}, {48, 11},    {12320, 11}, {259, 10},   {4099, 10}, {515, 11},   {20, 11},
          {12545, 9},  {8465, 7},   {4352, 6},   {4370, 7},   {4625, 7},  {256, 6},    {17, 6},
          {16, 6},     {0, 5},      {4385, 7},   {8240, 11},  {770, 11},  {4864, 10},  {8704, 9},
          {8193, 8},   {4097, 6},   {12560, 9},  {275, 9},    {49, 10},   {784, 10},   {4115, 9},
          {8208, 8},   {4098, 8},   {272, 6},    {4112, 6},   {257, 6},   {258, 8},    {4608, 8},
          {34, 9},     {1025, 12},  {1024, 12},  {16400, 11}, {304, 10},  {33, 8},     {528, 8},
          {288, 8},    {769, 10},   {12288, 10}, {3, 10},     {4144, 10}, {4355, 9},   {12305, 9},
          {8192, 8},   {12800, 10}, {260, 11},   {16385, 11}, {4880, 9},  {2, 8},      {513, 8},
          {4128, 8},   {544, 9},    {305, 9},    {35, 10},    {4100, 11}, {64, 12},    {20480, 12},
          {785, 9},    {4400, 9},   {4865, 9},   {8720, 8},   {290, 8},   {8449, 7},   {8464, 7},
          {4114, 7}});
inline constexpr Book<137>
    vec2({{18, 5},   {164, 10}, {210, 11}, {45, 11},  {74, 10},  {176, 11}, {11, 11},  {85, 8},
          {82, 7},   {37, 7},   {132, 9},  {177, 10}, {27, 10},  {103, 9},  {72, 9},   {34, 5},
          {51, 6},   {112, 9},  {7, 9},    {100, 8},  {68, 7},   {-1, 3},   {70, 8},   {118, 9},
          {90, 10},  {178, 10}, {113, 8},  {165, 10}, {9, 10},   {43, 10},  {144, 10}, {65, 6},
          {20, 6},   {23, 8},   {145, 9},  {25, 9},   {64, 7},   {4, 7},    {225, 11}, {224, 12},
          {14, 12},  {179, 10}, {146, 9},  {114, 8},  {39, 8},   {88, 9},   {133, 9},  {83, 7},
          {53, 7},   {41, 9},   {59, 10},  {30, 11},  {192, 11}, {180, 10}, {75, 10},  {147, 9},
          {36, 6},   {66, 6},   {32, 6},   {2, 6},    {16, 6},   {1, 6},    {101, 8},  {86, 8},
          {115, 8},  {55, 8},   {49, 5},   {19, 5},   {119, 9},  {57, 9},   {28, 10},  {193, 10},
          {134, 9},  {96, 8},   {6, 8},    {104, 9},  {12, 11},  {240, 12}, {15, 12},  {44, 10},
          {148, 9},  {73, 9},   {97, 7},   {22, 7},   {84, 7},   {69, 7},   {194, 10}, {160, 10},
          {128, 9},  {71, 8},   {50, 5},   {35, 5},   {116, 8},  {60, 10},  {10, 10},  {161, 9},
          {0, 7},    {3, 6},    {48, 6},   {67, 6},   {8, 9},    {26, 9},   {129, 8},  {38, 7},
          {52, 6},   {98, 7},   {24, 8},   {149, 9},  {89, 9},   {102, 8},  {162, 9},  {195, 10},
          {209, 10}, {135, 9},  {120, 9},  {40, 8},   {130, 8},  {42, 9},   {163, 9},  {117, 8},
          {87, 8},   {80, 7},   {5, 7},    {54, 7},   {58, 9},   {29, 10},  {208, 11}, {13, 11},
          {150, 9},  {105, 9},  {81, 6},   {21, 6},   {99, 7},   {131, 8},  {56, 8},   {17, 4},
          {33, 4}});
inline constexpr Book<101>
    vec1({{7, 5},   {32, 8},  {59, 10}, {60, 10}, {83, 11}, {82, 11}, {62, 10}, {33, 8},  {45, 9},
          {61, 10}, {84, 11}, {85, 11}, {1, 6},   {13, 5},  {19, 6},  {25, 7},  {34, 8},  {46, 9},
          {47, 9},  {14, 5},  {6, 5},   {64, 10}, {87, 11}, {86, 11}, {63, 10}, {88, 11}, {90, 11},
          {35, 8},  {26, 7},  {0, 7},   {48, 9},  {65, 10}, {66, 10}, {36, 8},  {15, 5},  {20, 6},
          {91, 11}, {89, 11}, {67, 10}, {49, 9},  {50, 9},  {69, 10}, {92, 11}, {93, 11}, {27, 7},
          {5, 5},   {37, 8},  {68, 10}, {71, 10}, {51, 9},  {52, 9},  {70, 10}, {94, 11}, {96, 11},
          {38, 8},  {21, 6},  {16, 5},  {4, 5},   {28, 7},  {53, 9},  {95, 11}, {97, 11}, {73, 10},
          {39, 8},  {29, 7},  {72, 10}, {98, 11}, {99, 11}, {54, 9},  {40, 8},  {22, 6},  {30, 7},
          {55, 9},  {74, 10}, {76, 10}, {56, 9},  {75, 10}, {77, 10}, {17, 5},  {3, 5},   {23, 6},
          {41, 8},  {57, 9},  {78, 10}, {79, 10}, {31, 7},  {10, 4},  {9, 4},   {100, 5}, {2, 5},
          {11, 4},  {8, 4},   {18, 5},  {42, 8},  {58, 9},  {80, 10}, {81, 10}, {43, 8},  {44, 8},
          {24, 6},  {12, 4}});
inline constexpr uint16_t critical[] = {
    100,  200,  300,  400,  510,  630,  770,  920,  1080,  1270,  1480,  1720,  2000,  2320,
    2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500, 20675, 28575, 41375, 63875};
inline constexpr uint16_t scaleRunSkip[] = {
    0,  0,  0,  0,  1,  2,  3,  4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 0,  1,  2,  3, 4, 5, 6, 7, 8, 9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 0,  1,  2, 3, 4, 5, 6, 7, 8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18,
    19, 20, 21, 22, 23, 24, 0,  1, 2, 3, 4, 5, 6, 7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 0, 1, 2, 3, 4, 5, 6,  7,  8,  9,  10, 0,  1,  0,  1,  0,  1};
inline constexpr uint16_t scaleRunLevel[] = {
    0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 8, 8, 9, 9};
inline constexpr uint16_t skip0[] = {
    0,   0,   0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,
    17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,
    36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,
    55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,
    74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,
    93,  94,  95,  96,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
    131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
    0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17,  18,
    19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,
    38,  39,  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,
    17,  18,  19,  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   0,   1,   2,   3,   4,   0,
    1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,
    0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,   1,   0,
    1,   0,   1,   0,   1,   0};
inline constexpr uint16_t level0[] = {
    0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  2,  2,  2,  2,  2,  2,  2,  2,  2,
    2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,
    2,  2,  2,  2,  2,  2,  2,  2,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,
    3,  3,  3,  3,  3,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  5,  5,  5,  5,  5,  6,  6,  7,
    7,  8,  8,  9,  9,  10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
    19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28};
inline constexpr uint16_t skip1[] = {
    0,  0,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66,
    67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
    90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
    13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 0,  1,  2,  3,  4,  5,
    6,  7,  8,  9,  0,  1,  2,  3,  4,  5,  0,  1,  2,  0,  1,  2,  0,  1,  2,  0,  1,  0,  1,
    0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,
    1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
    0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,
    1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  0,  0};
inline constexpr uint16_t level1[] = {
    0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,
    2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  3,  3,  3,  3,  3,  3,
    3,  3,  3,  3,  4,  4,  4,  4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  9,  9,
    10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21,
    21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 32, 32,
    33, 33, 34, 34, 35, 35, 36, 36, 37, 37, 38, 38, 39, 39, 40, 40, 41, 41, 42, 42, 43, 43, 44,
    44, 45, 45, 46, 46, 47, 47, 48, 48, 49, 49, 50, 51, 52};

// A half IMDCT is a DCT-IV with reversed output. Cache the pre/post rotations
// and the overlap window for the three possible XMA subframe lengths.
class Transform {
    size_t n_;
    vDSP_Length bits_;
    FFTSetupD plan_;
    std::array<double, 256> preCos_{}, preSin_{}, postCos_{}, postSin_{};
    std::array<float, 512> window_{};
    explicit Transform(size_t n)
        : n_(n), bits_(std::countr_zero(n / 2)), plan_(vDSP_create_fftsetupD(bits_, kFFTRadix2)) {
        constexpr double pi = std::numbers::pi;
        for (size_t k = 0; k < n / 2; ++k) {
            double pre = -pi * k / n, post = -pi * (4 * k + 1) / (4 * n);
            preCos_[k] = std::cos(pre);
            preSin_[k] = std::sin(pre);
            postCos_[k] = std::cos(post);
            postSin_[k] = std::sin(post);
        }
        for (size_t k = 0; k < n; ++k) {
            window_[k] = std::sin((double(k) + .5) * pi / (2 * n));
        }
    }

  public:
    Transform(const Transform&) = delete;
    Transform& operator=(const Transform&) = delete;
    ~Transform() {
        if (plan_) {
            vDSP_destroy_fftsetupD(plan_);
        }
    }
    static const Transform& forLength(size_t n) {
        static const Transform shortBlock(128), medium(256), longBlock(512);
        return n == 128 ? shortBlock : (n == 256 ? medium : longBlock);
    }
    void inverse(const float* src, float* dst) const {
        if (!plan_) {
            std::fill_n(dst, n_, 0.f);
            return;
        }
        double re[256], im[256];
        for (size_t k = 0; k < n_ / 2; ++k) {
            double a = src[2 * k], b = src[n_ - 1 - 2 * k];
            re[k] = a * preCos_[k] - b * preSin_[k];
            im[k] = a * preSin_[k] + b * preCos_[k];
        }
        DSPDoubleSplitComplex z{re, im};
        vDSP_fft_zipD(plan_, &z, 1, bits_, FFT_FORWARD);
        float scale = 2.f / float(n_) / 32768.f;
        for (size_t k = 0; k < n_ / 2; ++k) {
            dst[n_ - 1 - 2 * k] = float(re[k] * postCos_[k] - im[k] * postSin_[k]) * scale;
            dst[2 * k] = -float(re[k] * postSin_[k] + im[k] * postCos_[k]) * scale;
        }
    }
    void overlap(float* block) const {
        // Round both products before the addition, as in the reference mixer.
#pragma clang fp contract(off)
        for (size_t i = 0; i < n_ / 2; ++i) {
            auto j = n_ - 1 - i;
            auto a = block[i], b = block[j];
            block[i] = a * window_[j] - b * window_[i];
            block[j] = a * window_[i] + b * window_[j];
        }
    }
};
struct Bands {
    unsigned count = 0;
    std::array<unsigned, 30> offset{};
    std::array<std::array<unsigned, 29>, 3> previous{};
    void build(unsigned length, unsigned rate) {
        for (auto frequency : critical) {
            unsigned next = ((length * 2 * frequency) / rate + 2) & ~3u;
            if (next > offset[count]) {
                offset[++count] = std::min(length, next);
            }
            if (next >= length) {
                break;
            }
        }
    }
    void map(unsigned shift, const Bands& from, unsigned source) {
        for (unsigned b = 0; b < count; ++b) {
            unsigned centre = ((offset[b] + offset[b + 1] - 1) << shift) >> 1;
            unsigned v = 0;
            while (v + 1 < 29 && (from.offset[v + 1] << source) < centre) {
                ++v;
            }
            previous[source][b] = v;
        }
    }
};
struct Channel {
    unsigned previous = frameSamples, count = 0, index = 0, decoded = 0, vectors = 0;
    std::array<unsigned, 4> lengths{};
    bool coded = false, reuse = false;
    int quant = 0, step = 1, maximum = 0;
    unsigned saved = 0, active = 0, table = 0;
    std::array<std::array<int, 29>, 2> factors{};
    std::array<float, frameSamples> coefficients{};
    std::array<float, frameSamples * 3 / 2> out{};
    static uint32_t single(Bits& bits) {
        uint32_t v = vec1.read(bits);
        return v == vec1.codes.size() - 1 ? v + bits.large() : v;
    }
    static std::array<uint32_t, 4> vector(Bits& bits) {
        int v = vec4.read(bits);
        if (v >= 0) {
            auto x = uint32_t(v);
            return {x >> 12, (x >> 8) & 15, (x >> 4) & 15, x & 15};
        }
        std::array<uint32_t, 4> values;
        for (unsigned i : {0, 2}) {
            auto pair = vec2.read(bits);
            if (pair < 0) {
                values[i] = single(bits);
                values[i + 1] = single(bits);
            } else {
                values[i] = pair >> 4;
                values[i + 1] = pair & 15;
            }
        }
        return values;
    }
    static bool escape(Bits& bits, unsigned length, unsigned& at) {
        if (!bits.bit()) {
            return true;
        }
        if (!bits.bit()) {
            at += bits.read(2) + 1;
            return true;
        }
        if (bits.bit()) {
            return false;
        }
        at += bits.read(std::bit_width(length - 1)) + 4;
        return true;
    }
    static bool runValue(Bits& bits, unsigned length, unsigned& at, bool alternate, float& value) {
        auto code = alternate ? coeff1.read(bits) : coeff0.read(bits);
        if (code == 1) {
            return false;
        }
        if (!code) {
            value = float(bits.large());
            return escape(bits, length, at);
        }
        at += (alternate ? skip1 : skip0)[code];
        value = (alternate ? level1 : level0)[code];
        return true;
    }
    bool runs(Bits& bits, unsigned length, unsigned at, bool alternate) {
        std::fill(coefficients.begin() + at, coefficients.begin() + length, 0.f);
        float value;
        while (at < length && runValue(bits, length, at, alternate, value)) {
            coefficients[at & (length - 1)] = bits.bit() ? value : -value;
            if (bits.pos > bits.end) {
                return false;
            }
            ++at;
        }
        return true;
    }
    bool unpack(Bits& bits, unsigned length, bool explicitCount) {
        bool alternate = bits.bit(), runMode = false;
        unsigned at = 0, zeros = 0;
        while ((explicitCount || !runMode) && at + 3 < vectors) {
            for (auto v : vector(bits)) {
                if (v) {
                    zeros = 0;
                    coefficients[at] = bits.bit() ? float(v) : -float(v);
                } else {
                    coefficients[at] = 0;
                    runMode |= ++zeros > (length >> 8);
                }
                ++at;
            }
            if (bits.pos > bits.end) {
                return false;
            }
        }
        return runs(bits, length, at, alternate);
    }
    bool deltas(Bits& bits, unsigned bands) {
        unsigned band = 0;
        while (band < bands) {
            auto id = scaleRun.read(bits);
            if (id == 1) {
                break;
            }
            int value;
            bool positive;
            if (id == 0) {
                auto code = bits.read(14);
                band += (code & 63) >> 1;
                value = code >> 6;
                positive = code & 1;
            } else {
                band += scaleRunSkip[id];
                value = scaleRunLevel[id];
                positive = bits.bit();
            }
            if (band >= bands) {
                return false;
            }
            factors[active][band++] += positive ? value : -value;
        }
        return true;
    }
    bool scales(Bits& bits, const Bands& bands, unsigned shift) {
        active = 1 - saved;
        auto& current = factors[active];
        if (reuse) {
            for (unsigned i = 0; i < bands.count; ++i) {
                current[i] = factors[saved][bands.previous[table][i]];
            }
        }
        if (!index || bits.bit()) {
            if (!reuse) {
                step = bits.read(2) + 1;
                int value = 45 / step;
                for (unsigned i = 0; i < bands.count; ++i) {
                    value += scaleDelta.read(bits);
                    current[i] = value;
                }
            } else if (!deltas(bits, bands.count)) {
                return false;
            }
            saved = active;
            table = shift;
            reuse = true;
        }
        maximum = *std::max_element(current.begin(), current.begin() + bands.count);
        return true;
    }
    void synthesize(unsigned offset, unsigned length, const Bands& bands, bool transmit) {
        auto* dst = out.data() + offset + frameSamples / 2;
        if (transmit) {
            for (unsigned b = 0; b < bands.count; ++b) {
                int exponent = quant - (maximum - factors[active][b]) * step;
                float gain = std::pow(10.f, float(exponent) / 20.f);
                for (unsigned j = bands.offset[b]; j < bands.offset[b + 1]; ++j) {
                    coefficients[j] *= gain;
                }
            }
            Transform::forLength(length).inverse(coefficients.data(), dst);
        } else {
            std::fill_n(dst, length, 0.f);
        }
        auto window = std::min(previous, length);
        Transform::forLength(window).overlap(dst - window / 2);
        previous = length;
        ++index;
    }
};

class Decoder {
    unsigned channels_;
    std::array<Channel, 2> ch_{};
    std::array<Bands, 3> layouts_{};
    std::array<Channel*, 2> group_{};
    unsigned count_ = 0, length_ = 0, offset_ = 0, shift_ = 0;
    std::array<bool, 29> coupled_{};
    bool stereo_ = false;
    static unsigned tileLength(Bits& bits, unsigned low) {
        if (low == 384) {
            return 128;
        }
        return bits.bit() ? 256u >> bits.read(1) : 512u;
    }
    bool tile(Bits& bits, bool fixed, unsigned& low, unsigned& count) {
        std::array<bool, 2> contains{};
        for (unsigned c = 0; c < channels_; ++c) {
            contains[c] =
                ch_[c].decoded == low && (fixed || count == 1 || low == 384 || bits.bit());
        }
        auto length = tileLength(bits, low);
        low += length;
        for (unsigned c = 0; c < channels_; ++c) {
            auto& ch = ch_[c];
            if (contains[c]) {
                ch.decoded += length;
                if (ch.decoded > frameSamples) {
                    return false;
                }
                ch.lengths[ch.count++] = length;
            } else if (ch.decoded <= low) {
                if (ch.decoded < low) {
                    count = 0;
                    low = ch.decoded;
                }
                ++count;
            }
        }
        return bits.pos <= bits.end;
    }
    bool header(Bits& bits) {
        for (auto& ch : ch_) {
            ch.count = 0;
            ch.index = 0;
            ch.decoded = 0;
            ch.reuse = false;
        }
        bool fixed = bits.bit();
        unsigned low = 0, count = channels_;
        while (low < frameSamples) {
            if (!tile(bits, fixed, low, count)) {
                return false;
            }
        }
        for (auto& ch : ch_) {
            ch.decoded = 0;
        }
        if (channels_ > 1 && bits.bit() && bits.bit()) {
            bits.read(16);
        }
        bits.read(8);
        if (bits.bit()) {
            if (bits.bit()) {
                bits.read(10);
            }
            if (bits.bit()) {
                bits.read(10);
            }
        }
        return bits.pos <= bits.end;
    }
    bool select() {
        count_ = 0;
        offset_ = frameSamples;
        for (unsigned c = 0; c < channels_; ++c) {
            auto& ch = ch_[c];
            if (ch.decoded < offset_ && ch.index < ch.count) {
                offset_ = ch.decoded;
                length_ = ch.lengths[ch.index];
            }
        }
        for (unsigned c = 0; c < channels_; ++c) {
            auto& ch = ch_[c];
            if (ch.decoded == offset_ && ch.index < ch.count && ch.lengths[ch.index] == length_) {
                group_[count_++] = &ch;
                ch.decoded += length_;
            }
        }
        if (!count_) {
            return false;
        }
        shift_ = std::countr_zero(unsigned(frameSamples) / length_);
        return true;
    }
    bool transform(Bits& bits) {
        stereo_ = false;
        if (channels_ == 1) {
            return true;
        }
        if (bits.bit()) {
            return false;
        }
        if (count_ != 2) {
            return true;
        }
        if (bits.bit()) {
            return !bits.bit();
        }
        stereo_ = true;
        bool all = bits.bit();
        for (unsigned b = 0; b < layouts_[shift_].count; ++b) {
            coupled_[b] = all || bits.bit();
        }
        return true;
    }
    static int quantization(Bits& bits) {
        int step = int(bits.read(6) << 26) >> 26;
        int quant = 90 + step;
        if (step != -32 && step != 31) {
            return quant;
        }
        bool negative = step < 0;
        int extra = 0;
        while (bits.pos + 5 < bits.end) {
            step = bits.read(5);
            if (step != 31) {
                break;
            }
            extra += 31;
        }
        return quant + (negative ? -1 : 1) * (extra + step);
    }
    bool readScales(Bits& bits, bool explicitCount) {
        for (unsigned i = 0; i < count_; ++i) {
            unsigned n = explicitCount ? bits.read(std::bit_width(length_ / 4)) * 4 : length_;
            if (n > length_) {
                return false;
            }
            group_[i]->vectors = n;
        }
        int quant = quantization(bits);
        unsigned width = count_ == 1 ? 0 : bits.read(3);
        for (unsigned i = 0; i < count_; ++i) {
            group_[i]->quant = quant;
            if (count_ > 1 && bits.bit()) {
                group_[i]->quant += bits.read(width) + 1;
            }
        }
        for (unsigned i = 0; i < count_; ++i) {
            if (!group_[i]->scales(bits, layouts_[shift_], shift_)) {
                return false;
            }
        }
        return true;
    }
    void uncouple() {
        auto& bands = layouts_[shift_];
        for (unsigned b = 0; b < bands.count; ++b) {
            for (unsigned i = bands.offset[b]; i < bands.offset[b + 1]; ++i) {
                auto& l = ch_[0].coefficients[i];
                auto& r = ch_[1].coefficients[i];
                if (coupled_[b]) {
                    auto a = l;
                    l = a - r;
                    r = a + r;
                } else {
                    l *= 181.f / 128;
                    r *= 181.f / 128;
                }
            }
        }
    }
    bool unpack(Bits& bits, bool transmit) {
        bool explicitCount = transmit && bits.bit();
        if (transmit && !readScales(bits, explicitCount)) {
            return false;
        }
        for (unsigned i = 0; i < count_; ++i) {
            auto& ch = *group_[i];
            if (ch.coded && bits.pos < bits.end) {
                if (!ch.unpack(bits, length_, explicitCount)) {
                    return false;
                }
            } else {
                std::fill_n(ch.coefficients.begin(), length_, 0.f);
            }
        }
        if (stereo_ && transmit) {
            uncouple();
        }
        return true;
    }
    bool subframe(Bits& bits) {
        if (bits.bit()) {
            auto fill = bits.read(2);
            if (!fill) {
                fill = bits.read(bits.read(4)) + 1;
            }
            bits.pos += fill;
        }
        if (bits.bit() || !transform(bits)) {
            return false;
        }
        bool transmit = false;
        for (unsigned i = 0; i < count_; ++i) {
            group_[i]->coded = bits.bit();
            transmit |= group_[i]->coded;
        }
        if (!unpack(bits, transmit)) {
            return false;
        }
        for (unsigned i = 0; i < count_; ++i) {
            group_[i]->synthesize(offset_, length_, layouts_[shift_], transmit);
        }
        return bits.pos <= bits.end;
    }
    bool parse(Bits bits) {
        auto length = bits.read(15);
        if (!header(bits)) {
            return false;
        }
        while (select()) {
            if (!subframe(bits)) {
                return false;
            }
        }
        return bits.pos <= length && bits.pos <= bits.end;
    }
    // A frame, a loop trim and the overlap tail are all whole 128-sample
    // blocks. The worker drains them before the next decode, so reuse a
    // contiguous buffer instead of pushing each sample through a queue.
    std::array<int16_t, 2 * frameSamples> samples_;
    static int16_t sample(float v) {
        auto value = std::round(v * 32768.f);
        return std::isnan(value) ? 0 : int16_t(std::clamp(value, -32768.f, 32767.f));
    }
    void emit(unsigned frames, std::span<const int16_t>& pcm) {
        if (channels_ == 1) {
            std::transform(ch_[0].out.begin(), ch_[0].out.begin() + frames, samples_.begin(),
                           sample);
        } else {
            for (unsigned i = 0; i < frames; ++i) {
                samples_[2 * i] = sample(ch_[0].out[i]);
                samples_[2 * i + 1] = sample(ch_[1].out[i]);
            }
        }
        pcm = std::span(samples_).first(frames * channels_);
    }

  public:
    Decoder(unsigned channels, unsigned rate) : channels_(channels) {
        for (unsigned i = 0; i < 3; ++i) {
            layouts_[i].build(frameSamples >> i, rate);
        }
        for (unsigned i = 0; i < 3; ++i) {
            for (unsigned j = 0; j < 3; ++j) {
                layouts_[i].map(i, layouts_[j], j);
            }
        }
    }
    bool decode(std::span<const uint8_t> data, size_t bits, std::span<const int16_t>& pcm) {
        bool ok = parse({data, 0, std::min(bits, data.size() * 8)});
        if (!ok) {
            for (auto& ch : ch_) {
                ch.out.fill(0);
            }
        }
        emit(frameSamples, pcm);
        for (auto& ch : ch_) {
            std::copy_n(ch.out.data() + frameSamples, frameSamples / 2, ch.out.data());
        }
        return ok;
    }
    void flush(std::span<const int16_t>& pcm) {
        emit(frameSamples / 2, pcm);
        ch_ = {};
    }
};

// SHAPE shares packed words with the guest. Update only the field in question:
// guest input-valid flags and our output position occupy the same word.
struct Context {
    uint32_t* words;
    uint32_t get(unsigned word) const {
        return std::atomic_ref(words[word]).load(std::memory_order_acquire);
    }
    uint32_t field(unsigned word, unsigned shift, unsigned width) const {
        return (get(word) >> shift) & ((1u << width) - 1);
    }
    void set(unsigned word, unsigned shift, unsigned width, uint32_t value) const {
        auto mask = ((1u << width) - 1) << shift;
        auto target = std::atomic_ref(words[word]);
        auto old = target.load(std::memory_order_relaxed);
        while (!target.compare_exchange_weak(old, (old & ~mask) | ((value << shift) & mask),
                                             std::memory_order_release,
                                             std::memory_order_relaxed)) {}
    }
    void advance(uint32_t blocks) const {
        auto size = std::max(field(0, 22, 5), 1u);
        set(9, 0, 5, (field(9, 0, 5) + blocks % size) % size);
        if (blocks) {
            set(1, 31, 1, 1);
        }
    }
    unsigned selectInput() const {
        auto current = field(4, 31, 1);
        auto valid = field(0, 20, 2);
        if (!valid) {
            return 2;
        }
        if (!(valid & (1u << current))) {
            current ^= 1;
            set(4, 31, 1, current);
            set(2, 0, 26, 0);
        }
        return current;
    }
    bool loopsAt(const Frame& frame) const {
        auto end = field(4, 0, 26);
        return end &&
               (frame.start == end || (frame.start < end && (!frame.next || end < frame.next)));
    }
};
inline constexpr size_t blockBytes = 256, blockSamples = blockBytes / sizeof(int16_t);
struct VoiceTrace {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    int64_t ended = -1;
    uint64_t produced = 0, taken = 0, takes = 0, partial = 0, frames = 0, bad = 0;
    int peak = 0;
    int64_t elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    }
    void decoded(uint32_t index, const Frame& frame, bool ok) {
        ++frames;
        if (!ok && ++bad <= 2) {
            std::fprintf(stderr, "XMA %u: bad frame at %zu (%zu bits)\n", index, frame.start,
                         frame.bits);
        }
    }
    void report(uint32_t index, Context ctx) const {
        auto channels = 1 + ctx.field(1, 29, 1);
        std::fprintf(stderr,
                     "XMA %u: %lld ms produced=%llu taken=%llu reads=%llu partial=%llu frames=%llu "
                     "bad=%llu peak=%d ended_ms=%lld read_bit=%u input_bits=%zu\n",
                     index, elapsed(), produced / channels, taken * blockSamples / channels, takes,
                     partial, frames, bad, peak, ended, ctx.field(2, 0, 26),
                     ctx.field(0, 0, 12) * packetBits);
    }
};
struct Voice {
    std::unique_ptr<Decoder> decoder;
    std::span<const int16_t> pcm;
    size_t skip;
    bool ended = false;
    std::optional<VoiceTrace> trace;
    explicit Voice(Context ctx) : skip(ctx.field(1, 24, 3) * subframeSamples) {
        ctx.set(2, 26, 6, 0);
    }
    bool finish(Context ctx) {
        if (decoder) {
            decoder->flush(pcm);
        }
        ended = true;
        if (trace) {
            trace->ended = trace->elapsed();
        }
        // Input invalid (4) and error present (bit 31).
        ctx.set(2, 26, 6, 0x24);
        return !pcm.empty();
    }
    void append(Context ctx, unsigned input, const Frame& frame, unsigned channels) {
        auto next = frame.next;
        auto loops = ctx.field(0, 12, 8);
        bool looping = loops && ctx.loopsAt(frame);
        if (looping) {
            auto keep = (1 + ctx.field(1, 12, 2)) * subframeSamples * channels;
            pcm = pcm.first(std::min(pcm.size(), keep));
            next = ctx.field(3, 0, 26);
            if (loops != 255) {
                ctx.set(0, 12, 8, loops - 1);
            }
        }
        auto drop = std::min(skip * channels, pcm.size());
        pcm = pcm.subspan(drop);
        skip = looping ? ctx.field(1, 17, 3) * subframeSamples : skip - drop / channels;
        if (!next) {
            ctx.set(0, 20 + input, 1, 0);
        }
        ctx.set(2, 0, 26, next);
    }
    void write(uint64_t address) {
        std::array<int16_t, blockSamples> out{};
        auto count = std::min(pcm.size(), blockSamples);
        std::copy_n(pcm.begin(), count, out.begin());
        pcm = pcm.subspan(count);
        if (trace) {
            trace->produced += blockSamples;
            for (int sample : out) {
                trace->peak = std::max(trace->peak, std::min(32767, std::abs(sample)));
            }
        }
        std::memcpy(reinterpret_cast<void*>(address), out.data(), blockBytes);
    }
};
} // namespace xma
namespace {
constexpr uint32_t invalid = 0x80070057, exhausted = 0x8007000e, fail = 0x80004005;
struct Shape {
    uint32_t counts[6];
    uint64_t arrays[6];
    uint32_t addresses[6];
};
static_assert(sizeof(Shape) == 96);
struct Block {
    struct Release {
        size_t mapping;
        void operator()(void* ptr) const {
            if (mapping) {
                munmap(ptr, mapping);
            } else {
                std::free(ptr);
            }
        }
    };
    std::unique_ptr<void, Release> data;
    uint32_t address, size;
};
} // namespace
class AudioProcessor {
    Host& host_;
    std::mutex lock_;
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    std::map<uint64_t, Block> live_;
    std::map<uint32_t, uint64_t> bases_;
    std::map<uint32_t, uint32_t> free_{{65536, UINT32_MAX}};
    bool created_ = false;
    std::optional<Shape> shape_;
    static AudioProcessor& current() {
        return *ThreadEnvironment::currentHost().processor_;
    }
    static uint32_t create(uint32_t cached, uint32_t) {
        if (!cached) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        return std::exchange(self.created_, true) ? 0x8aca0001 : 0;
    }
    uint32_t reserve(uint32_t size, uint64_t alignment) {
        created_ = true;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            auto [begin, end] = *it;
            auto at = (begin + alignment - 1) & ~(alignment - 1);
            if (at + size > end) {
                continue;
            }
            free_.erase(it);
            if (begin < at) {
                free_[begin] = at;
            }
            if (at + size < end) {
                free_[at + size] = end;
            }
            return at;
        }
        return 0;
    }
    void reclaim(uint32_t first, uint32_t last) {
        auto next = free_.lower_bound(first);
        if (next != free_.begin() && std::prev(next)->second == first) {
            first = std::prev(next)->first;
            free_.erase(std::prev(next));
        }
        if (next != free_.end() && next->first == last) {
            last = next->second;
            free_.erase(next);
        }
        free_[first] = last;
    }
    bool allocate(uint64_t* out, uint32_t* apu, uint32_t size, uint32_t alignment) {
        auto at = reserve(size, alignment);
        if (!at) {
            return false;
        }
        // A fresh mapping avoids eagerly clearing reused large malloc blocks.
        auto bytes = size_t(size) + alignment - 1;
        auto* option = size >= 1u << 20 ? std::getenv("MARTINI_FRESH_PAGES") : nullptr;
        bool fresh = option && std::string_view(option) == "1";
        auto data = fresh ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
                                 VM_MAKE_TAG(VM_MEMORY_SBRK), 0)
                          : std::calloc(bytes, 1);
        if (fresh ? data == MAP_FAILED : !data) {
            reclaim(at, at + size);
            return false;
        }
        auto address =
            (reinterpret_cast<uint64_t>(data) + alignment - 1) & ~uint64_t(alignment - 1);
        live_.emplace(address, Block{{data, Block::Release{fresh ? bytes : 0}}, at, size});
        bases_.emplace(at, address);
        *out = address;
        if (apu) {
            *apu = at;
        }
        return true;
    }
    void drop(uint64_t ptr) {
        auto it = live_.find(ptr);
        if (it == live_.end()) {
            return;
        }
        if (shape_ && ptr == shape_->arrays[4]) {
            voices_.clear();
            shape_->counts[4] = 0;
            shape_->arrays[4] = 0;
        }
        auto start = it->second.address;
        reclaim(start, start + it->second.size);
        bases_.erase(start);
        live_.erase(it);
    }
    static uint32_t alloc(uint64_t* out, uint32_t* apu, uint32_t size, uint32_t alignment,
                          uint32_t) {
        if (!out || !size || alignment < 4 || !std::has_single_bit(alignment)) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        return self.allocate(out, apu, size, alignment) ? 0 : exhausted;
    }
    static uint32_t map(uint64_t ptr) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto it = self.live_.upper_bound(ptr);
        if (it == self.live_.begin()) {
            return 0;
        }
        --it;
        auto offset = ptr - it->first;
        return offset < it->second.size ? it->second.address + offset : 0;
    }
    uint64_t resolve(uint32_t address, size_t size) {
        auto it = bases_.upper_bound(address);
        if (it == bases_.begin()) {
            return 0;
        }
        --it;
        auto offset = address - it->first;
        auto bytes = live_.at(it->second).size;
        return offset <= bytes && size <= bytes - offset ? it->second + offset : 0;
    }
    static uint32_t createShape(void* bytes) {
        if (!bytes) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (self.shape_) {
            return fail;
        }
        Shape s{};
        std::memcpy(s.counts, bytes, sizeof s.counts);
        constexpr uint64_t widths[] = {32, 256, 256, 16, 64, 256};
        for (unsigned i = 0; i < 6; ++i) {
            auto size = s.counts[i] * widths[i];
            if (!size) {
                continue;
            }
            if (size > UINT32_MAX || !self.allocate(&s.arrays[i], &s.addresses[i], size, 256)) {
                for (auto ptr : s.arrays) {
                    self.drop(ptr);
                }
                return exhausted;
            }
        }
        self.shape_ = s;
        std::memcpy(bytes, &s, sizeof s);
        return 0;
    }
    static uint32_t releaseShape() {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.shape_) {
            return fail;
        }
        for (auto ptr : self.shape_->arrays) {
            self.drop(ptr);
        }
        self.shape_.reset();
        return 0;
    }
    struct Message {
        uint32_t kind, dropped, usec;
        std::array<uint32_t, 4> data;
    };
    static_assert(sizeof(Message) == 28);
    struct Port {
        uint64_t* methods;
        std::chrono::steady_clock::time_point start;
        bool connected = false;
        uint32_t mask = 0, capacity = 0, dropped = 0;
        std::deque<Message> messages;
        void post(uint32_t type, std::array<uint32_t, 4> data = {}) {
            if (!(mask & type)) {
                return;
            }
            if (messages.size() >= capacity) {
                if (dropped < UINT32_MAX) {
                    ++dropped;
                }
                return;
            }
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (type == 16) {
                // One ACP frame is 128 samples at 48 kHz.
                using Frames = std::chrono::duration<uint64_t, std::ratio<1, 375>>;
                data[3] = std::chrono::duration_cast<Frames>(elapsed).count();
            }
            auto usec = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
            messages.push_back({type, std::exchange(dropped, 0), uint32_t(usec), data});
        }
    };
    std::array<uint64_t, 6> methods_{};
    std::set<uint32_t> reported_;
    std::map<Port*, std::unique_ptr<Port>> ports_;

    using Slot = std::shared_ptr<xma::Voice>;
    std::map<uint32_t, Slot> voices_;
    std::condition_variable_any wake_;
    uint64_t generation_ = 0;
    // Destroy the worker before any storage it can inspect.
    std::jthread worker_;
    xma::Context context(uint32_t index) const {
        return {reinterpret_cast<uint32_t*>(shape_->arrays[4]) + size_t(index) * 16};
    }
    bool gather(xma::Context ctx, unsigned input, xma::Frame& frame) {
        auto bytes = ctx.field(input, 0, 12) * xma::packetBytes;
        auto address = resolve(ctx.get(5 + input) & ~0x7ffu, bytes);
        if (!address) {
            return false;
        }
        xma::Packets packets({reinterpret_cast<const uint8_t*>(address), bytes});
        return packets.gather(ctx.field(2, 0, 26), frame);
    }
    bool decode(uint32_t index, const Slot& voice, xma::Context ctx,
                std::unique_lock<std::mutex>& lock) {
        if (voice->ended) {
            return false;
        }
        auto input = ctx.selectInput();
        if (input == 2) {
            return voice->finish(ctx);
        }
        xma::Frame frame;
        if (!gather(ctx, input, frame)) {
            ctx.set(0, 20 + input, 1, 0);
            return true;
        }
        constexpr unsigned rates[] = {24000, 32000, 44100, 48000};
        auto channels = 1 + ctx.field(1, 29, 1);
        auto rate = rates[ctx.field(1, 27, 2)];
        // Only the copied compressed frame and this worker's slot are needed
        // for synthesis. Leave ACP submissions and heap operations unblocked.
        lock.unlock();
        if (!voice->decoder) {
            voice->decoder = std::make_unique<xma::Decoder>(channels, rate);
        }
        bool ok = voice->decoder->decode({frame.bytes.data(), (frame.bits + 7) / 8}, frame.bits,
                                         voice->pcm);
        lock.lock();
        auto live = voices_.find(index);
        if (live == voices_.end() || live->second != voice) {
            return false;
        }
        if (voice->trace) {
            voice->trace->decoded(index, frame, ok);
        }
        voice->append(ctx, input, frame, channels);
        return true;
    }
    bool publish(xma::Context ctx, xma::Voice& voice, uint32_t size) {
        auto write = ctx.field(0, 27, 5) % size;
        auto address = ctx.get(7) + write * xma::blockBytes;
        auto out = address > UINT32_MAX ? 0 : resolve(address, xma::blockBytes);
        if (!out) {
            return false;
        }
        voice.write(out);
        write = (write + 1) % size;
        ctx.set(0, 27, 5, write);
        if (write == ctx.field(9, 0, 5) % size) {
            ctx.set(1, 31, 1, 0);
        }
        return true;
    }
    void pump(uint32_t index, Slot voice, std::unique_lock<std::mutex>& lock) {
        auto ctx = context(index);
        auto size = ctx.field(0, 22, 5);
        for (unsigned n = 0; n < size && ctx.field(1, 31, 1); ++n) {
            if (voice->pcm.size() < xma::blockSamples && !decode(index, voice, ctx, lock)) {
                return;
            }
            if (!publish(ctx, *voice, size)) {
                return;
            }
        }
    }
    void work(std::stop_token stop) {
        pthread_setname_np("martini XMA decoder");
        std::unique_lock lock(lock_);
        while (wake_.wait(lock, stop, [this] { return !voices_.empty(); }) &&
               !stop.stop_requested()) {
            auto pass = generation_;
            auto it = voices_.begin();
            while (it != voices_.end() && !stop.stop_requested()) {
                auto index = it->first;
                pump(index, it->second, lock);
                it = voices_.upper_bound(index);
            }
            // Guest writes without a command are visible within one mono block.
            wake_.wait_for(lock, stop, std::chrono::milliseconds(2),
                           [&] { return generation_ != pass; });
        }
    }
    void dumpVoice(uint32_t index, xma::Context ctx) {
        auto* dir = std::getenv("MARTINI_XMA_DUMP");
        if (!dir || !*dir) {
            return;
        }
        static std::atomic_uint count = 0;
        auto n = count.fetch_add(1, std::memory_order_relaxed);
        if (n >= 32) {
            return;
        }
        std::error_code error;
        std::filesystem::create_directories(dir, error);
        if (error) {
            return;
        }
        auto path = std::filesystem::path(dir) / std::format("{:02}-{}", n, index);
        auto save = [&](const char* ext, const void* data, size_t bytes) {
            if (auto* f = std::fopen(path.replace_extension(ext).c_str(), "wb")) {
                if (data) {
                    std::fwrite(data, 1, bytes, f);
                }
                std::fclose(f);
            }
        };
        uint32_t words[16];
        for (unsigned i = 0; i < 16; ++i) {
            words[i] = ctx.get(i);
        }
        save("ctx", words, sizeof words);
        auto bytes = (words[0] & 4095) * xma::packetBytes;
        auto address = resolve(words[5] & ~0x7ffu, bytes);
        save("xma", reinterpret_cast<const void*>(address), bytes);
    }
    void changeVoice(uint32_t index, bool enable) {
        if (!shape_ || index >= shape_->counts[4]) {
            return;
        }
        if (!enable) {
            auto slot = voices_.extract(index);
            if (slot && slot.mapped()->trace) {
                slot.mapped()->trace->report(index, context(index));
            }
            return;
        }
        auto& voice = voices_[index];
        voice = std::make_shared<xma::Voice>(context(index));
        if (host_.diagnostic()) {
            voice->trace.emplace();
        }
        dumpVoice(index, context(index));
        if (!worker_.joinable()) {
            worker_ = std::jthread([this](std::stop_token stop) { work(stop); });
        }
    }
    void advanceVoice(uint32_t index, uint32_t blocks) {
        if (index >= shape_->counts[4]) {
            return;
        }
        auto ctx = context(index);
        ctx.advance(blocks);
        auto voice = voices_.find(index);
        if (voice != voices_.end() && voice->second->trace) {
            auto& trace = *voice->second->trace;
            trace.taken += blocks;
            ++trace.takes;
            trace.partial += blocks < std::max(1u, ctx.field(0, 22, 5));
        }
    }
    void commandXma(uint32_t command, uint64_t data) {
        if (!shape_ || !data) {
            return;
        }
        auto word = [data](size_t k) { return uint32_t(guest_load(data + k * 4, 32)); };
        if (command == 6 || command == 8) {
            for (uint32_t base = 0; base < shape_->counts[4]; base += 32) {
                for (auto bits = word(base / 32); bits; bits &= bits - 1) {
                    changeVoice(base + std::countr_zero(bits), command == 6);
                }
            }
        } else if (command == 18) {
            advanceVoice(word(0), word(1));
        } else {
            changeVoice(word(0), command == 5);
        }
        ++generation_;
        wake_.notify_one();
    }
    static uint32_t open(Port** out) {
        if (!out) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto port = std::make_unique<Port>();
        port->methods = self.methods_.data();
        port->start = self.start_;
        *out = port.get();
        self.ports_[*out] = std::move(port);
        return 0;
    }
    static uint32_t connect(Port* port, uint32_t commands, uint32_t messages) {
        if (!commands) {
            return invalid;
        }
        std::scoped_lock lock(current().lock_);
        port->connected = true;
        port->capacity = messages;
        return 0;
    }
    static uint32_t disconnect(Port* port) {
        std::scoped_lock lock(current().lock_);
        if (!port->connected) {
            return fail;
        }
        port->post(0x80);
        port->connected = false;
        return 0;
    }
    void notify(uint32_t notification) {
        auto address = resolve(notification, sizeof(uint32_t));
        if (!address) {
            return;
        }
        // A guest worker polls this word without taking the port lock. A packed
        // destination may straddle an alignment boundary, but never a heap block.
        if (address % alignof(uint32_t) == 0) {
            std::atomic_ref(*reinterpret_cast<uint32_t*>(address))
                .store(1, std::memory_order_release);
        } else {
            auto bytes = reinterpret_cast<volatile uint8_t*>(address);
            bytes[3] = 0;
            bytes[2] = 0;
            bytes[1] = 0;
            bytes[0] = 1;
        }
    }
    static uint32_t submit(Port* port, uint32_t command, uint64_t id, uint32_t, uint64_t data,
                           uint32_t notification) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto word = [&](size_t k) { return data ? uint32_t(guest_load(data + k * 4, 32)) : 0; };
        switch (command) {
        case 1:
            port->post(2, {word(1)});
            break;
        case 2:
            port->mask |= word(0);
            break;
        case 3:
            port->mask &= ~word(0);
            break;
        case 5:
        case 6:
        case 7:
        case 8:
        case 18:
            self.commandXma(command, data);
            break;
        default:
            // SHAPE commands without a software transform are still acknowledged.
            if (self.host_.diagnostic() && self.reported_.insert(command).second) {
                std::fprintf(stderr, "acknowledging unimplemented audio command: %u\n", command);
            }
            break;
        }
        if (id) {
            port->post(16, {command, uint32_t(id), uint32_t(id >> 32)});
        }
        if (notification) {
            self.notify(notification);
        }
        return 0;
    }
    static uint8_t pop(Port* port, void* out) {
        std::scoped_lock lock(current().lock_);
        auto& queue = port->messages;
        if (queue.empty()) {
            return 0;
        }
        if (out) {
            std::memcpy(out, &queue.front(), sizeof(Message));
        }
        queue.pop_front();
        return 1;
    }
    void bindPorts() {
        host_.bind("AcpHalCreate", "i>w", open);
        methods_[0] = host_.method("iww>w", connect);
        methods_[1] = host_.method("i>w", disconnect);
        methods_[2] = host_.method("iwiwiw>w", submit);
        methods_[3] = host_.method("ii>b", pop);
        methods_[4] = host_.method(
            "i>w", +[](Port* p) {
                std::scoped_lock lock(current().lock_);
                return uint32_t(p->messages.size());
            });
        methods_[5] = host_.method(
            "i>v", +[](Port* p) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                self.ports_.erase(p);
            });
    }

  public:
    explicit AudioProcessor(Host& host) : host_(host) {
        host.bind("ApuCreateHeap", "ww>w", create);
        host.bind("ApuAlloc", "iiwww>w", alloc);
        host.bind("ApuMapVirtualAddress", "i>w", map);
        host.bind(
            "ApuFree", "i>v", +[](uint64_t ptr) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                self.drop(ptr);
            });
        host.bind(
            "ApuMapApuAddress", "w>i", +[](uint32_t address) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                return self.resolve(address, 1);
            });
        host.bind(
            "ApuIsVirtualAddressValid", "iw>b", +[](uint64_t ptr, uint32_t alignment) {
                auto apu = map(ptr);
                return uint8_t(apu && (!alignment || apu % alignment == 0));
            });
        host.bind("AcpHalAllocateShapeContexts", "i>w", createShape);
        host.bind("AcpHalReleaseShapeContexts", ">w", releaseShape);
        bindPorts();
    }
};
std::shared_ptr<AudioProcessor> bindProcessor(Host& host) {
    return std::make_shared<AudioProcessor>(host);
}
} // namespace martini::xbox
