#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <expected>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <zlib.h>

namespace martini::xbox {
namespace {
constexpr uint32_t invalid = 0x80070057, pending = 0x8000000a, unsupported = 0x80004001,
                   badData = 0x8007000d, failed = 0x80004005;
constexpr uint64_t pageDestination = 1 << 21, memorySource = 1 << 22;
constexpr uint64_t zlibFlag = 1, bcpackMask = 30;
// BCPack format and prediction rules from BareMetalVI's baremetal-formats/bcpack.rs.
// Each worker decodes a block at a time: only the current lane symbols and the
// last 256 decoded blocks are live, even on a large texture request.
namespace bcpack {
extern "C" const uint8_t tableBytes[] asm("section$start$__TEXT$__bcpack");
extern "C" const uint8_t tableEnd[] asm("section$end$__TEXT$__bcpack");
constexpr size_t tableSize =
    128 * 9 * 2 + 256 + 64 + 256 + 64 + 64 + 512 * 2 + 255 * (22 + 40 + 18 + 36 + 58 + 116);
struct Error : std::runtime_error {
    explicit Error(const char* reason) : std::runtime_error(std::string("BCPack: ") + reason) {}
};
struct Model {
    uint32_t start[10]{}, frequency[9]{};
    uint64_t reciprocal[9]{};
    uint8_t bucket[256]{};
    void initialize(const uint8_t* data, unsigned count) {
        uint32_t total = 0;
        for (unsigned i = 0; i < count; ++i) {
            uint16_t f;
            std::memcpy(&f, data + i * 2, 2);
            if (!f) {
                throw Error("a model has an empty bucket");
            }
            frequency[i] = f;
            reciprocal[i] = ((1ull << 32) + f - 1) / f;
            total += uint32_t(f) << (i ? i - 1 : 0);
            start[i + 1] = total;
        }
        if (total != 65536) {
            throw Error("a model does not tile 65536");
        }
        std::fill(std::begin(start) + count + 1, std::end(start), total);
        unsigned b = 0;
        for (unsigned i = 0; i < 256; ++i) {
            while (start[b + 1] <= i * 256) {
                ++b;
            }
            bucket[i] = b;
        }
    }
    uint8_t decode(uint32_t& x) const {
        const auto slot = x & 65535;
        unsigned b = bucket[slot >> 8];
        while (start[b + 1] <= slot) {
            ++b;
        }
        if (!b) {
            x = (x >> 16) * (frequency[0] - 1) + slot - 1;
            return 0;
        }
        const uint32_t offset = slot - start[b];
        const uint32_t q = (offset * reciprocal[b]) >> 32;
        x = ((x >> 16) - q) * frequency[b] + offset;
        return (1u << (b - 1)) + q;
    }
};
struct Stream {
    enum Phase : uint8_t { header, length, high, payload } phase = header;
    static constexpr uint32_t low = 1 << 24;
    uint32_t x = 0, left = 0;
    uint8_t width = 0, model = 0, flags = 0;
    bool need = true, stalled = false;
    int latched = -1, symbol = -1;
    void prefix(uint8_t byte) {
        need = true;
        latched = -1;
        if (phase == header) {
            flags = byte;
            model = (width - (byte >> 6)) * 16 + (byte & 15);
            phase = length;
        } else if (phase == length && (flags & 32)) {
            left = byte;
            phase = high;
        } else {
            left = phase == high ? (uint32_t(byte) << 8) + left + 257 : byte + 1;
            phase = payload;
        }
    }
    void step(const Model* models) {
        if (phase != payload) {
            if (latched >= 0) {
                prefix(latched);
            }
            return;
        }
        auto state = x;
        if (state < low && latched >= 0) {
            state = (state << 8) | uint32_t(latched);
            latched = -1;
            --left;
        }
        need = left && latched < 0;
        if (state > low) {
            symbol = models[model].decode(state);
            x = state;
        } else if (left) {
            x = state;
        } else {
            phase = header;
            need = latched < 0;
            if (flags & 16) {
                x = 0;
            }
        }
    }
};
struct Decoder {
    Stream lanes[16]{};
    Bytes source;
    const Model* models;
    unsigned count, per;
    uint8_t s[32]{};
    Decoder(Bytes input, const Model* table, Bytes widths, unsigned symbols)
        : source(input), models(table), count(widths.size()), per(symbols) {
        for (unsigned j = 0; j < count; ++j) {
            lanes[j].width = widths[j];
        }
    }
    // Eight input bytes can be distributed per round. Even an already finished
    // lane may prefetch a byte, unless it has an undelivered symbol.
    unsigned round(unsigned done, unsigned pos, unsigned& taken) {
        for (unsigned j = 0; j < count; ++j) {
            auto& lane = lanes[j];
            if (!lane.stalled) {
                lane.step(models);
            }
            const unsigned bit = 1u << j;
            lane.stalled = (lane.symbol >= 0 && (done & bit)) || (lane.need && taken == 8);
            if (lane.stalled) {
                continue;
            }
            if (lane.need && !source.empty()) {
                lane.latched = source.front();
                source = source.subspan(1);
                ++taken;
            }
            if (lane.symbol >= 0) {
                s[j * per + pos] = lane.symbol;
                lane.symbol = -1;
                done |= bit;
            }
        }
        return done;
    }
    bool record() {
        for (unsigned pos = 0; pos < per; ++pos) {
            unsigned done = 0, idle = 0;
            while (done != (1u << count) - 1) {
                unsigned taken = 0, before = done;
                done = round(done, pos, taken);
                idle = taken || before != done ? 0 : idle + 1;
                if (idle > 3) {
                    return false;
                }
            }
        }
        return true;
    }
};
struct Plain {
    uint8_t ep[8]{}, ix[32]{};
};
struct Indices {
    uint8_t bits = 0;
    int16_t values[16]{};
};
struct Hdr {
    uint16_t ep[4][3]{};
    Indices ix;
};
struct Rgba {
    uint16_t control = 0, ep[3][8]{};
    Indices ix[2];
};
struct Tables {
    Model models[128];
    uint8_t rank1[256], rank3a[64], rank3c[256], rank4[64], rank5[64];
    uint16_t control[512];
    Plain bc1[255], bc3[255], bc4[255], bc5[255];
    Hdr bc6[255];
    Rgba bc7[255];
    explicit Tables(Bytes data) {
        if (data.size() != tableSize) {
            throw Error("table file has the wrong size");
        }
        const uint8_t* src = data.data();
        auto read = [&](auto& value, size_t n) {
            std::memcpy(&value, src, n);
            src += n;
        };
        for (unsigned m = 0; m < 128; ++m) {
            models[m].initialize(src, m / 16 + 2);
            src += 18;
        }
        read(rank1, 256);
        read(rank3a, 64);
        read(rank3c, 256);
        read(rank4, 64);
        read(rank5, 64);
        read(control, sizeof(control));
        auto plain = [&](auto& blocks, unsigned endpoints, unsigned indices) {
            for (auto& block : blocks) {
                read(block.ep, endpoints);
                read(block.ix, indices);
            }
        };
        plain(bc1, 6, 16);
        plain(bc3, 8, 32);
        plain(bc4, 2, 16);
        plain(bc5, 4, 32);
        for (auto& block : bc6) {
            ++src;
            read(block.ep, sizeof(block.ep));
            const auto mode = *src++;
            block.ix.bits = mode == 0 || mode > 14 ? 0 : (mode < 11 ? 3 : 4);
            read(block.ix.values, 32);
        }
        for (auto& block : bc7) {
            read(block.control, 2);
            read(block.ep, sizeof(block.ep));
            block.ix[0].bits = *src++;
            block.ix[1].bits = *src++;
            read(block.ix[0].values, 32);
            read(block.ix[1].values, 32);
        }
    }
};
unsigned spread(unsigned v) {
    v = (v | (v << 4)) & 0x0f0f;
    v = (v | (v << 2)) & 0x3333;
    return (v | (v << 1)) & 0x5555;
}
unsigned interleave(const uint8_t* p) {
    return spread(p[0]) | (spread(p[1]) << 1);
}
unsigned residual(unsigned v) {
    return (v >> 1) ^ (0u - (v & 1));
}
using Result = std::expected<void, std::string_view>;
template <class Block> struct BlockHistory {
    const Block* dictionary;
    Block saved[256]{};
    const Block zero{};
    const Block& reference(size_t i, unsigned distance) const {
        if (!distance) {
            return zero;
        }
        return distance <= i ? saved[(i - distance) & 255] : dictionary[distance - i - 1];
    }
};
template <class Block, unsigned Size, unsigned Per>
Result blocks(Bytes input, std::span<uint8_t> output, const Model* models, Bytes widths,
              const Block* dictionary, auto unpack) {
    if (output.empty() || output.size() % Size) {
        return std::unexpected("destination is not a whole number of blocks");
    }
    Decoder decoder(input, models, widths, Per);
    BlockHistory<Block> history{dictionary};
    for (size_t i = 0; i < output.size() / Size; ++i) {
        if (!decoder.record()) {
            return std::unexpected("the stream ends early or is corrupt");
        }
        const auto* s = decoder.s;
        const unsigned delta = Per == 2 ? interleave(s) : s[0];
        const unsigned ix = Per == 2 ? interleave(s + 2) : s[1];
        auto& current = history.saved[i & 255];
        current = {};
        if (!unpack(s, history.reference(i, (ix + residual(delta)) & 255), history.reference(i, ix),
                    current, output.data() + i * Size)) {
            return std::unexpected(std::is_same_v<Block, Hdr> ? "BC6H mode out of range"
                                                              : "unused BC7 control code");
        }
    }
    return {};
}
void color(const uint8_t* ranks, const uint8_t* s, const Plain& r, Plain& out, unsigned first,
           uint8_t* bytes) {
    constexpr unsigned offsets[] = {0, 1, 4, 5};
    constexpr uint64_t codes[] = {0, 2, 3, 1};
    auto rgb = [](const uint8_t* e) -> uint64_t { return (e[0] << 11) | (e[1] << 5) | e[2]; };
    uint64_t bits = rgb(out.ep) | (rgb(out.ep + 3) << 16);
    for (unsigned q = 0; q < 4; ++q) {
        auto quad = ranks[s[q]];
        for (unsigned k = 0; k < 4; ++k) {
            unsigned p = 8 * (q >> 1) + 2 * (q & 1) + offsets[k];
            auto v = out.ix[first + p] = (r.ix[first + p] + (quad >> (2 * k))) & 3;
            bits |= codes[v] << (32 + 2 * p);
        }
    }
    std::memcpy(bytes, &bits, 8);
}
void alpha(const uint8_t* ranks, const uint8_t* s, const Plain& r, Plain& out, unsigned endpoint,
           unsigned first, uint8_t* bytes) {
    constexpr uint64_t codes[] = {0, 2, 3, 4, 5, 6, 7, 1};
    uint64_t bits = (out.ep[endpoint] ^ 128) | ((out.ep[endpoint + 1] ^ 128) << 8);
    for (unsigned p = 0; p < 16; ++p) {
        auto value = ranks[s[p / 2] & 63] >> (4 * (p & 1));
        auto v = out.ix[first + p] = (r.ix[first + p] + value) & 7;
        bits |= codes[v] << (16 + 3 * p);
    }
    std::memcpy(bytes, &bits, 8);
}
template <unsigned Format> struct BasicBlock {
    const Tables& t;
    static void colorEndpoints(const uint8_t* s, const Plain& ep, Plain& out) {
        constexpr unsigned paired[]{14, 16, 18, 15, 17, 19, 4, 5};
        constexpr unsigned masks[]{31, 63, 31, 31, 63, 31, 255, 255};
        for (unsigned k = 0; k < (Format == 1 ? 6 : 8); ++k) {
            auto offset = Format == 1 ? k + 2 : paired[k];
            out.ep[k] = (residual(s[offset]) + ep.ep[k]) & masks[k];
        }
    }
    bool operator()(const uint8_t* s, const Plain& ep, const Plain& ix, Plain& out,
                    uint8_t* bytes) const {
        if constexpr (Format == 1 || Format == 3) {
            colorEndpoints(s, ep, out);
            if constexpr (Format == 1) {
                color(t.rank1, s + 8, ix, out, 0, bytes);
            } else {
                alpha(t.rank3a, s + 6, ix, out, 6, 0, bytes);
                color(t.rank3c, s + 20, ix, out, 16, bytes + 8);
            }
        } else {
            constexpr unsigned n = Format == 4 ? 2 : 4;
            for (unsigned k = 0; k < n; ++k) {
                out.ep[k] = residual(s[n + k]) + ep.ep[k];
            }
            if constexpr (Format == 4) {
                alpha(t.rank4, s + 4, ix, out, 0, 0, bytes);
            } else {
                alpha(t.rank5, s + 8, ix, out, 0, 0, bytes);
                alpha(t.rank5, s + 16, ix, out, 2, 16, bytes + 8);
            }
        }
        return true;
    }
};
struct Bits {
    __uint128_t value = 0;
    unsigned at = 0;
    void put(unsigned field, unsigned width) {
        value |= __uint128_t(field & ((1u << width) - 1)) << at;
        at += width;
    }
    void indices(const Indices& ix, unsigned anchors, int bias = 0) {
        for (unsigned p = 0; p < 16; ++p) {
            put(ix.values[p] + bias, ix.bits - ((anchors >> p) & 1));
        }
    }
};
unsigned compact(unsigned v) {
    v &= 0x55;
    v = (v | (v >> 1)) & 0x33;
    return (v | (v >> 2)) & 0x0f;
}
void predictIndices(const uint8_t* s, const Indices& ref, Indices& out, unsigned width,
                    bool secondary = false) {
    constexpr unsigned offsets[]{12, 14, 16, 20};
    out.bits = width;
    for (unsigned p = 0; p < 16; ++p) {
        unsigned offset = secondary ? offsets[p / 4] + (p / 2) % 2 : 22 + p / 2;
        unsigned odd = (p & 1) ^ (p < 12);
        unsigned v = residual(compact(s[offset] >> odd));
        unsigned base = uint32_t(uint16_t(ref.values[p])) << (16 - ref.bits);
        out.values[p] = int16_t((v << (16 - width)) + base) >> (16 - width);
    }
}
// Public BC6H/BC7 block layouts. Channel fields are numbered by endpoint, then RGB.
constexpr uint8_t anchor2[64] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2,  8, 2,  2, 8,
    8,  15, 2,  8,  2,  2,  8,  8,  2,  2,  15, 15, 6,  8,  2,  8,  15, 15, 2, 8,  2, 2,
    2,  15, 15, 6,  6,  2,  6,  8,  15, 15, 2,  2,  15, 15, 15, 15, 15, 2,  2, 15,
};
constexpr uint8_t anchor3a[64] = {
    3,  3,  15, 15, 8, 3,  15, 15, 8,  8,  6, 6,  6, 5,  3, 3,  3,  3,  8,  15, 3,  3,
    6,  10, 5,  8,  8, 6,  8,  5,  15, 15, 8, 15, 3, 5,  6, 10, 8,  15, 15, 3,  15, 5,
    15, 15, 15, 15, 3, 15, 5,  5,  5,  8,  5, 10, 5, 10, 8, 13, 15, 12, 3,  3,
};
constexpr uint8_t anchor3b[64] = {
    15, 8, 8, 3,  15, 15, 3,  8,  15, 15, 15, 15, 15, 15, 15, 8,  15, 8,  15, 3,  15, 8,
    15, 8, 3, 15, 6,  10, 15, 15, 10, 8,  15, 3,  15, 10, 10, 8,  9,  10, 6,  15, 8,  15,
    3,  6, 6, 8,  15, 3,  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3,  15, 15, 8,
};
constexpr uint8_t hdrPrecision[15][4] = {
    {},
    {10, 5, 5, 5},
    {7, 6, 6, 6},
    {11, 5, 4, 4},
    {11, 4, 5, 4},
    {11, 4, 4, 5},
    {9, 5, 5, 5},
    {8, 6, 5, 5},
    {8, 5, 6, 5},
    {8, 5, 5, 6},
    {6, 6, 6, 6},
    {10, 10, 10, 10},
    {11, 9, 9, 9},
    {12, 8, 8, 8},
    {16, 4, 4, 4},
};
constexpr std::array<uint8_t, 4> rgbaPrecision[8] = {
    {4, 4, 4, 0}, {6, 6, 6, 0}, {5, 5, 5, 0}, {7, 7, 7, 0},
    {5, 5, 5, 6}, {7, 7, 7, 8}, {7, 7, 7, 7}, {5, 5, 5, 5},
};
struct Run {
    uint8_t field, first, width;
};
constexpr Run hdrLayout[15][25] = {
    {},
    {
        {7, 4, 1},  {8, 4, 1}, {11, 4, 1}, {0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 5},
        {10, 4, 1}, {7, 0, 4}, {4, 0, 5},  {11, 0, 1}, {10, 0, 4}, {5, 0, 5},  {11, 1, 1},
        {8, 0, 4},  {6, 0, 5}, {11, 2, 1}, {9, 0, 5},  {11, 3, 1}, {12, 0, 5},
    },
    {
        {7, 5, 1},  {10, 4, 1}, {10, 5, 1}, {0, 0, 7},  {11, 0, 1}, {11, 1, 1},
        {8, 4, 1},  {1, 0, 7},  {8, 5, 1},  {11, 2, 1}, {7, 4, 1},  {2, 0, 7},
        {11, 3, 1}, {11, 5, 1}, {11, 4, 1}, {3, 0, 6},  {7, 0, 4},  {4, 0, 6},
        {10, 0, 4}, {5, 0, 6},  {8, 0, 4},  {6, 0, 6},  {9, 0, 6},  {12, 0, 5},
    },
    {
        {0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 5},  {0, 10, 1}, {7, 0, 4},  {4, 0, 4},
        {1, 10, 1}, {11, 0, 1}, {10, 0, 4}, {5, 0, 4},  {2, 10, 1}, {11, 1, 1}, {8, 0, 4},
        {6, 0, 5},  {11, 2, 1}, {9, 0, 5},  {11, 3, 1}, {12, 0, 5},
    },
    {
        {0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 4}, {0, 10, 1}, {10, 4, 1}, {7, 0, 4},
        {4, 0, 5},  {1, 10, 1}, {10, 0, 4}, {5, 0, 4}, {2, 10, 1}, {11, 1, 1}, {8, 0, 4},
        {6, 0, 4},  {11, 0, 1}, {11, 2, 1}, {9, 0, 4}, {7, 4, 1},  {11, 3, 1}, {12, 0, 5},
    },
    {
        {0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 4},  {0, 10, 1}, {8, 4, 1},  {7, 0, 4},
        {4, 0, 4},  {1, 10, 1}, {11, 0, 1}, {10, 0, 4}, {5, 0, 5},  {2, 10, 1}, {8, 0, 4},
        {6, 0, 4},  {11, 1, 1}, {11, 2, 1}, {9, 0, 4},  {11, 4, 1}, {11, 3, 1}, {12, 0, 5},
    },
    {
        {0, 0, 9},  {8, 4, 1}, {1, 0, 9},  {7, 4, 1},  {2, 0, 9},  {11, 4, 1}, {3, 0, 5},
        {10, 4, 1}, {7, 0, 4}, {4, 0, 5},  {11, 0, 1}, {10, 0, 4}, {5, 0, 5},  {11, 1, 1},
        {8, 0, 4},  {6, 0, 5}, {11, 2, 1}, {9, 0, 5},  {11, 3, 1}, {12, 0, 5},
    },
    {
        {0, 0, 8},  {10, 4, 1}, {8, 4, 1}, {1, 0, 8}, {11, 2, 1}, {7, 4, 1},  {2, 0, 8},
        {11, 3, 1}, {11, 4, 1}, {3, 0, 6}, {7, 0, 4}, {4, 0, 5},  {11, 0, 1}, {10, 0, 4},
        {5, 0, 5},  {11, 1, 1}, {8, 0, 4}, {6, 0, 6}, {9, 0, 6},  {12, 0, 5},
    },
    {
        {0, 0, 8},  {11, 0, 1}, {8, 4, 1},  {1, 0, 8},  {7, 5, 1},  {7, 4, 1},
        {2, 0, 8},  {10, 5, 1}, {11, 4, 1}, {3, 0, 5},  {10, 4, 1}, {7, 0, 4},
        {4, 0, 6},  {10, 0, 4}, {5, 0, 5},  {11, 1, 1}, {8, 0, 4},  {6, 0, 5},
        {11, 2, 1}, {9, 0, 5},  {11, 3, 1}, {12, 0, 5},
    },
    {
        {0, 0, 8},  {11, 1, 1}, {8, 4, 1},  {1, 0, 8},  {8, 5, 1},  {7, 4, 1},
        {2, 0, 8},  {11, 5, 1}, {11, 4, 1}, {3, 0, 5},  {10, 4, 1}, {7, 0, 4},
        {4, 0, 5},  {11, 0, 1}, {10, 0, 4}, {5, 0, 6},  {8, 0, 4},  {6, 0, 5},
        {11, 2, 1}, {9, 0, 5},  {11, 3, 1}, {12, 0, 5},
    },
    {
        {0, 0, 6},  {10, 4, 1}, {11, 0, 1}, {11, 1, 1}, {8, 4, 1}, {1, 0, 6},
        {7, 5, 1},  {8, 5, 1},  {11, 2, 1}, {7, 4, 1},  {2, 0, 6}, {10, 5, 1},
        {11, 3, 1}, {11, 5, 1}, {11, 4, 1}, {3, 0, 6},  {7, 0, 4}, {4, 0, 6},
        {10, 0, 4}, {5, 0, 6},  {8, 0, 4},  {6, 0, 6},  {9, 0, 6}, {12, 0, 5},
    },
    {{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {3, 0, 10}, {4, 0, 10}, {5, 0, 10}},
    {
        {0, 0, 10},
        {1, 0, 10},
        {2, 0, 10},
        {3, 0, 9},
        {0, 10, 1},
        {4, 0, 9},
        {1, 10, 1},
        {5, 0, 9},
        {2, 10, 1},
    },
    {
        {0, 0, 10},
        {1, 0, 10},
        {2, 0, 10},
        {3, 0, 8},
        {0, 10, 2},
        {4, 0, 8},
        {1, 10, 2},
        {5, 0, 8},
        {2, 10, 2},
    },
    {
        {0, 0, 10},
        {1, 0, 10},
        {2, 0, 10},
        {3, 0, 4},
        {0, 10, 6},
        {4, 0, 4},
        {1, 10, 6},
        {5, 0, 4},
        {2, 10, 6},
    },
};
struct HdrBlock {
    static void endpoints(const uint8_t* s, unsigned mode, const Hdr& ref, Hdr& out,
                          uint16_t* fields) {
        const auto& precision = hdrPrecision[mode];
        for (unsigned e = 0; e < (mode < 11 ? 4u : 2u); ++e) {
            for (unsigned c = 0; c < 3; ++c) {
                unsigned shift = 16 - precision[e ? c + 1 : 0];
                unsigned v = e < 2 ? interleave(s + 4 + e * 6 + c * 2) : s[14 + e + 2 * c];
                out.ep[e][c] = ((ref.ep[e][c] >> shift) + residual(v)) << shift;
                fields[e * 3 + c] = (out.ep[e][c] ^ 0x8000) >> shift;
            }
        }
        if (mode >= 11) {
            for (unsigned c = 0; c < 3; ++c) {
                out.ep[2][c] = (out.ep[0][c] >> (16 - precision[0])) << (16 - precision[1]);
                out.ep[3][c] = out.ep[1][c];
            }
        }
    }
    bool operator()(const uint8_t* s, const Hdr& ep, const Hdr& ix, Hdr& out,
                    uint8_t* bytes) const {
        const unsigned mode = s[30] + 1;
        if (mode > 14) {
            return false;
        }
        constexpr unsigned codes[]{0, 0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15};
        const unsigned partition = s[31] & 31;
        uint16_t fields[13]{};
        endpoints(s, mode, ep, out, fields);
        fields[12] = partition;
        predictIndices(s, ix.ix, out.ix, mode < 11 ? 3 : 4);
        Bits w;
        w.put(codes[mode], mode <= 2 ? 2 : 5);
        for (auto run : hdrLayout[mode]) {
            if (!run.width) {
                break;
            }
            w.put(fields[run.field] >> run.first, run.width);
        }
        unsigned anchors = mode < 11 ? 1 | (1 << anchor2[partition]) : 1;
        w.indices(out.ix, anchors, mode < 11 ? 4 : 8);
        std::memcpy(bytes, &w.value, 16);
        return true;
    }
};
struct RgbaMode {
    unsigned mode, subsets, partition, rotation;
    bool pbits;
    std::array<uint8_t, 4> precision;
    unsigned order[4]{0, 1, 2, 3};
    explicit RgbaMode(uint16_t ctrl)
        : mode(ctrl & 7), subsets((ctrl >> 6) & 3), partition((ctrl >> 8) & 63),
          rotation(mode == 4 || mode == 5 ? (ctrl >> 3) & 3 : 0), pbits((0xcb >> mode) & 1),
          precision(rgbaPrecision[mode]) {
        if (rotation) {
            std::swap(precision[3], precision[rotation - 1]);
            std::swap(order[3], order[rotation - 1]);
        } else if (pbits) {
            ++precision[0];
        }
    }
    void endpoints(const uint8_t* s, const Rgba& ref, Rgba& out) const {
        constexpr unsigned lastRow[]{20, 21, 10, 11, 18, 19};
        unsigned rows = (ref.control >> 6) & 3;
        for (unsigned row = 0; row < subsets; ++row) {
            const auto& base = ref.ep[row < rows ? row : 0];
            for (unsigned c = 0; c < (precision[3] ? 8u : 6u); ++c) {
                unsigned offset = row == 2 ? lastRow[c] : 4 + 8 * row + c;
                unsigned shift = 16 - precision[c / 2];
                out.ep[row][c] = ((base[c] >> shift) + residual(s[offset])) << shift;
            }
        }
    }
    void packEndpoints(Bits& w, const Rgba& out) const {
        for (unsigned c : order) {
            unsigned width = precision[c] - (c == 0 && pbits);
            if (!width) {
                continue;
            }
            for (unsigned e = 0; e < subsets * 2; ++e) {
                w.put(out.ep[e / 2][2 * c + e % 2] >> (16 - width), width);
            }
        }
        if (pbits) {
            for (unsigned e = 0; e < subsets * 2; e += mode == 1 ? 2 : 1) {
                w.put(out.ep[e / 2][e % 2] >> (16 - precision[0]), 1);
            }
        }
    }
    void pack(const Rgba& out, uint8_t* bytes) const {
        Bits w;
        w.put(1 << mode, mode + 1);
        unsigned anchors = 1;
        if (subsets == 3) {
            w.put(partition, mode == 0 ? 4 : 6);
            anchors |= (1 << anchor3a[partition]) | (1 << anchor3b[partition]);
        } else if (subsets == 2) {
            w.put(partition, 6);
            anchors |= 1 << anchor2[partition];
        } else if (mode == 4 || mode == 5) {
            w.put(out.control >> 3, mode == 4 ? 3 : 2);
        }
        packEndpoints(w, out);
        w.indices(out.ix[mode == 4], anchors);
        if (out.ix[1].bits) {
            w.indices(out.ix[mode != 4], anchors);
        }
        std::memcpy(bytes, &w.value, 16);
    }
};
struct RgbaBlock {
    const Tables& t;
    bool operator()(const uint8_t* s, const Rgba& ep, const Rgba& ix, Rgba& out,
                    uint8_t* bytes) const {
        out.control = t.control[((s[31] & 15) << 5) | (s[30] & 31)];
        if (!out.control) {
            return false;
        }
        const RgbaMode info(out.control);
        info.endpoints(s, ep, out);
        constexpr uint8_t bits[]{3, 3, 2, 2, 3, 2, 4, 2};
        predictIndices(s, ix.ix[0], out.ix[0], bits[info.mode]);
        if (info.mode == 4 || info.mode == 5) {
            predictIndices(s, ix.ix[1], out.ix[1], 2, true);
        }
        info.pack(out, bytes);
        return true;
    }
};
Result decode(unsigned format, Bytes input, std::span<uint8_t> output, const Tables& t) {
    static constexpr uint8_t widths[][16] = {{},
                                             {7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7},
                                             {},
                                             {3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7},
                                             {7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5},
                                             {3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5},
                                             {3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4},
                                             {3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4}};
    if (format > 7) {
        return std::unexpected("unsupported BC format");
    }
    const Bytes w(widths[format], format >= 6 ? 16 : 12);
    switch (format) {
    case 1:
        return blocks<Plain, 8, 1>(input, output, t.models, w, t.bc1, BasicBlock<1>{t});
    case 3:
        return blocks<Plain, 16, 2>(input, output, t.models, w, t.bc3, BasicBlock<3>{t});
    case 4:
        return blocks<Plain, 8, 1>(input, output, t.models, w, t.bc4, BasicBlock<4>{t});
    case 5:
        return blocks<Plain, 16, 2>(input, output, t.models, w, t.bc5, BasicBlock<5>{t});
    case 6:
        return blocks<Hdr, 16, 2>(input, output, t.models, w, t.bc6, HdrBlock{});
    case 7:
        return blocks<Rgba, 16, 2>(input, output, t.models, w, t.bc7, RgbaBlock{t});
    default:
        return std::unexpected("unsupported BC format");
    }
}
Result decode(unsigned format, Bytes input, std::span<uint8_t> output) {
    static const Tables builtin(Bytes(tableBytes, uintptr_t(tableEnd) - uintptr_t(tableBytes)));
    return decode(format, input, output, builtin);
}
} // namespace bcpack
struct Request {
    uint64_t flags;
    uint8_t* output;
    uint64_t firstPageOffset;
    uint32_t capacity;
    const uint8_t* source;
    uint64_t offset;
    uint32_t length, intermediate;
    uint64_t tag, name;
};
static_assert(sizeof(Request) == 72 && offsetof(Request, source) == 32);
struct Description {
    uint64_t source;
    uint16_t capacity;
    int8_t priority;
    const char* name;
    uint64_t options;
};
// read_cache.rs: read-only source, sparse data and a separately published
// validity byte per 64 KiB block. Never create a cache unless explicitly enabled.
class BlockCache {
    static constexpr uint64_t block = 65536, run = 64, limit = 12ull << 30;
    static inline std::atomic_uint64_t added = 0;
    int data = -1, map = -1;
    uint64_t length = 0;
    std::vector<uint8_t> have;
    bool present(size_t n) {
        return std::atomic_ref(have[n]).load(std::memory_order_acquire) != 0;
    }
    static bool transfer(int file, uint8_t* bytes, size_t size, uint64_t at, bool writing) {
        while (size) {
            auto n = writing ? pwrite(file, bytes, size, at) : pread(file, bytes, size, at);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
            bytes += n;
            at += n;
            size -= n;
        }
        return true;
    }
    static int openCacheFile(const std::filesystem::path& path, int original) {
        int fd = open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
        if (fd < 0) {
            return -1;
        }
        struct stat st{}, src{};
        if (fstat(fd, &st) || fstat(original, &src) || !S_ISREG(st.st_mode) || st.st_nlink != 1 ||
            st.st_uid != geteuid() || (st.st_dev == src.st_dev && st.st_ino == src.st_ino)) {
            close(fd);
            return -1;
        }
        return fd;
    }
    bool setup(int source, std::string_view value, size_t split) {
        namespace fs = std::filesystem;
        char file[PATH_MAX] = {};
        struct stat st{};
        if (fcntl(source, F_GETPATH, file) < 0 || fstat(source, &st) || !S_ISREG(st.st_mode)) {
            return false;
        }
        std::error_code ec;
        auto path = fs::canonical(file, ec);
        if (ec) {
            return false;
        }
        auto prefix = fs::canonical(value.substr(split + 1), ec);
        if (ec) {
            return false;
        }
        auto rel = path.lexically_relative(prefix);
        if (rel.empty() || *rel.begin() == "..") {
            return false;
        }
        fs::path dir(value.substr(0, split));
        fs::create_directories(dir, ec);
        if (ec) {
            return false;
        }
        length = st.st_size;
        // Include device/inode and nanoseconds to distinguish equal file names
        // in different directories and patches made during the same second.
        auto name = std::format("{}-{}-{}-{}-{}", st.st_dev, st.st_ino, length,
                                st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec);
        data = openCacheFile(dir / (name + ".data"), source);
        map = openCacheFile(dir / (name + ".map"), source);
        if (data < 0 || map < 0) {
            return false;
        }
        return loadMap();
    }
    bool loadMap() {
        auto count = (length + block - 1) / block;
        if (ftruncate(data, length) || ftruncate(map, count)) {
            return false;
        }
        have.resize(count);
        return transfer(map, have.data(), count, 0, false);
    }
    bool fetch(int source, uint64_t start, uint64_t end) {
        std::vector<uint8_t> bytes(end - start);
        if (!transfer(source, bytes.data(), bytes.size(), start, false) ||
            !transfer(data, bytes.data(), bytes.size(), start, true) || fsync(data)) {
            return false;
        }
        auto first = start / block, count = (bytes.size() + block - 1) / block;
        std::array<uint8_t, run> valid;
        valid.fill(1);
        if (!transfer(map, valid.data(), count, first, true)) {
            return false;
        }
        for (size_t n = 0; n < count; ++n) {
            std::atomic_ref(have[first + n]).store(1, std::memory_order_release);
        }
        added.fetch_add(bytes.size(), std::memory_order_relaxed);
        return true;
    }

  public:
    BlockCache() = default;
    BlockCache(const BlockCache&) = delete;
    ~BlockCache() {
        if (data >= 0) {
            close(data);
        }
        if (map >= 0) {
            close(map);
        }
    }
    static std::unique_ptr<BlockCache> attach(int source) {
        auto* env = std::getenv("MARTINI_READ_CACHE");
        if (!env) {
            return {};
        }
        std::string_view value = env;
        auto split = value.find(':');
        if (!split || split == value.npos || split + 1 == value.size()) {
            return {};
        }
        auto cache = std::make_unique<BlockCache>();
        if (!cache->setup(source, value, split)) {
            return {};
        }
        return cache;
    }
    ssize_t readAt(int source, uint8_t* target, size_t bytes, uint64_t offset) {
        if (!bytes || offset >= length) {
            return 0;
        }
        auto first = offset / block;
        auto after = first + 1;
        auto want = offset + std::min<uint64_t>(length - offset, bytes);
        if (!present(first)) {
            if (added.load(std::memory_order_relaxed) >= limit) {
                return pread(source, target, bytes, offset);
            }
            while (after < first + run && after * block < want && !present(after)) {
                ++after;
            }
            if (!fetch(source, first * block, std::min(after * block, length))) {
                return -1;
            }
        }
        return pread(data, target, std::min(after * block, want) - offset, offset);
    }
};
struct File {
    explicit File(int fd) : cache(BlockCache::attach(fd)), descriptor(fd) {}
    std::unique_ptr<BlockCache> cache;
    ~File() {
        ::close(descriptor);
    }
    File(const File&) = delete;
    int descriptor;
    uint32_t read(uint8_t* target, size_t size, uint64_t offset) const {
        while (size) {
            auto count = cache ? cache->readAt(descriptor, target, size, offset)
                               : pread(descriptor, target, size, offset);
            if (count < 0 && errno == EINTR) {
                continue;
            }
            if (count <= 0) {
                return count == 0 ? 0x80070026 : failed;
            }
            target += count;
            size -= count;
            offset += count;
        }
        return 0;
    }
};
using Entries = std::vector<std::atomic_uint32_t>;
struct Job {
    uint64_t seq;
    Request request;
    std::shared_ptr<File> file;
    uint64_t order = 0;
    uint64_t staging() const {
        constexpr auto buffered = pageDestination | zlibFlag | bcpackMask;
        return file && (request.flags & buffered) ? request.length : 0;
    }
};
struct Marker {
    uint64_t seq;
    std::shared_ptr<Entries> values;
    uint32_t index;
};
struct Lane {
    size_t capacity = 0, unsubmitted = 0;
    int priority = 0;
    uint64_t next = 0, submitted = 0, explicitEnd = 0, clock = 0;
    bool closed = false;
    // A half-full queue releases ordinary reads; page lists are populated
    // by the guest immediately before explicit Submit. Keep them separate
    // so an unready page never stalls a later ordinary read in the batch.
    std::deque<Job> jobs, pages;
    std::deque<Marker> markers;
    std::set<uint64_t> running;
    std::map<uint64_t, uint32_t> errors;
    size_t count() const {
        return jobs.size() + pages.size() + running.size() + markers.size();
    }
    std::deque<Job>& nextQueue() {
        if (!pages.empty() && pages.front().seq < explicitEnd &&
            (jobs.empty() || pages.front().seq < jobs.front().seq)) {
            return pages;
        }
        return jobs;
    }
    bool ready() {
        auto& queue = nextQueue();
        return !queue.empty() && queue.front().seq < submitted;
    }
    void sequence(uint64_t firstOrder) {
        for (auto* queue : {&jobs, &pages}) {
            for (auto it = queue->rbegin(); it != queue->rend() && it->seq >= submitted; ++it) {
                it->order = firstOrder + (it->seq - submitted);
            }
        }
    }
    void flush() {
        while (!markers.empty() && markers.front().seq < submitted) {
            auto& marker = markers.front();
            if (!jobs.empty() && jobs.front().seq < marker.seq) {
                return;
            }
            if (!pages.empty() && pages.front().seq < marker.seq) {
                return;
            }
            if (!running.empty() && *running.begin() < marker.seq) {
                return;
            }
            auto end = errors.lower_bound(marker.seq);
            auto result = errors.begin() == end ? 0 : errors.begin()->second;
            errors.erase(errors.begin(), end);
            (*marker.values)[marker.index].store(result, std::memory_order_release);
            markers.pop_front();
        }
    }
};
} // namespace
class DirectStorage {
    struct Object {
        uint64_t* table;
        DirectStorage* owner;
        uint32_t refs = 1;
        std::shared_ptr<File> file;
        std::shared_ptr<Lane> lane;
        std::shared_ptr<Entries> values;
    };
    Host& host_;
    std::array<uint64_t, 16> factoryMethods_{}, queueMethods_{}, arrayMethods_{}, fileMethods_{};
    Object factory_{factoryMethods_.data(), this, 1, {}, {}, {}};
    std::unordered_map<Object*, std::unique_ptr<Object>> objects_;
    std::vector<std::shared_ptr<Lane>> lanes_;
    std::mutex lock_;
    std::condition_variable changed_;
    std::vector<std::jthread> workers_;
    uint64_t staged_ = 0, budget_ = 32 << 20;
    uint64_t order_ = 0, now_ = 0;
    uint64_t clocks_[3]{}, laneNow_[3]{};
    bool stopping_ = false;
    uint64_t completed_ = 0, failures_ = 0, readBytes_ = 0, textureBytes_ = 0;
    void record(const Request& r, uint32_t status) {
        ++completed_;
        if (status) {
            if (++failures_ <= 8) {
                std::fprintf(stderr,
                             "DirectStorage failure: flags=%llx input=%u output=%u status=%08x\n",
                             r.flags, r.length, r.capacity, status);
            }
        } else {
            readBytes_ += r.length;
            if (r.flags & bcpackMask) {
                textureBytes_ += r.capacity;
            }
        }
        if (completed_ % 16384 == 0) {
            report();
        }
    }
    void report() const {
        std::fprintf(stderr,
                     "DirectStorage: requests=%llu failures=%llu input_mib=%llu bcpack_mib=%llu\n",
                     completed_, failures_, readBytes_ >> 20, textureBytes_ >> 20);
    }
    static uint32_t factory(uint64_t, Object** out) {
        if (!out) {
            return invalid;
        }
        *out = &ThreadEnvironment::currentHost().storage_->factory_;
        return 0;
    }
    Object* make(uint64_t* methods) {
        auto object = std::make_unique<Object>();
        auto* ptr = object.get();
        ptr->table = methods;
        ptr->owner = this;
        objects_.emplace(ptr, std::move(object));
        return ptr;
    }
    static uint32_t retain(Object* obj) {
        std::scoped_lock guard(obj->owner->lock_);
        return ++obj->refs;
    }
    static uint32_t release(Object* obj) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        if (--obj->refs) {
            return obj->refs;
        }
        if (obj->lane) {
            self.closeLane(*obj->lane);
        }
        self.objects_.erase(obj);
        return 0;
    }
    static uint32_t open(Object* obj, const char16_t* path, uint64_t, Object** out) {
        if (!path || !out) {
            return invalid;
        }
        auto& self = *obj->owner;
        int fd = self.host_.openForStreaming(path);
        if (self.host_.diagnostic() && std::getenv("MARTINI_TRACE_PROGRESS")) {
            std::u16string_view name(path);
            name.remove_prefix(name.find_last_of(u"/\\") + 1);
            std::string leaf(name.begin(), name.end());
            std::fprintf(stderr, "DirectStorage: open=%d file=%s\n", fd >= 0, leaf.c_str());
        }
        if (fd < 0) {
            *out = nullptr;
            return 0x80070000u | uint32_t(guest_load(Binding::caller().gs + 0x68, 32));
        }
        auto file = std::make_shared<File>(fd);
        std::scoped_lock guard(self.lock_);
        *out = self.make(self.fileMethods_.data());
        (*out)->file = std::move(file);
        return 0;
    }
    static uint32_t array(Object* obj, uint32_t count, uint64_t, uint64_t, Object** out) {
        if (!out || count > 1 << 24) {
            return invalid;
        }
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        *out = self.make(self.arrayMethods_.data());
        (*out)->values = std::make_shared<Entries>(count);
        return 0;
    }
    static uint32_t status(Object* obj, uint32_t index) {
        return index < obj->values->size() ? (*obj->values)[index].load(std::memory_order_acquire)
                                           : invalid;
    }
    static uint32_t staging(Object* obj, uint32_t size) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        self.budget_ = size;
        self.changed_.notify_all();
        return 0;
    }
    static uint32_t queue(Object* obj, const Description* desc, uint64_t, Object** out) {
        if (!out || !desc) {
            return invalid;
        }
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        if (self.stopping_) {
            return failed;
        }
        if (self.workers_.empty()) {
            self.start();
        }
        auto lane = std::make_shared<Lane>();
        lane->capacity = std::max<int>(desc->capacity, 2);
        lane->priority = 1 + std::clamp<int>(desc->priority, -1, 1);
        self.lanes_.push_back(lane);
        *out = self.make(self.queueMethods_.data());
        (*out)->lane = std::move(lane);
        return 0;
    }
    static uint32_t copy(const Job& job, uint8_t* dest) {
        auto& r = job.request;
        if (r.flags & memorySource) {
            std::memmove(dest, r.source, r.length);
            return 0;
        }
        if (!job.file) {
            return invalid;
        }
        return job.file->read(dest, r.length, r.offset);
    }
    static uint32_t decode(const Job& job, uint8_t* output, size_t& written) {
        const auto& r = job.request;
        if (!(r.flags & (zlibFlag | bcpackMask))) {
            written = r.length;
            return copy(job, output);
        }
        std::vector<uint8_t> buffer;
        if (!(r.flags & memorySource)) {
            buffer.resize(r.length);
            if (auto error = copy(job, buffer.data())) {
                return error;
            }
        }
        Bytes source = r.flags & memorySource ? Bytes(r.source, r.length) : Bytes(buffer);
        return decompress(r, source, output, written);
    }
    static uint32_t decompress(const Request& r, Bytes source, uint8_t* output, size_t& written) {
        const unsigned format = (r.flags & bcpackMask) >> 1;
        std::vector<uint8_t> intermediate;
        if (r.flags & zlibFlag) {
            if (format) {
                intermediate.resize(r.intermediate);
            }
            uLongf amount = format ? r.intermediate : r.capacity;
            if (uncompress(format ? intermediate.data() : output, &amount, source.data(),
                           source.size()) != Z_OK) {
                return badData;
            }
            if (!format) {
                written = amount;
                return 0;
            }
            source = Bytes(intermediate.data(), amount);
        }
        written = r.capacity;
        return bcpack::decode(format, source, {output, written}) ? 0 : badData;
    }
    uint32_t execute(const Job& job) {
        auto& r = job.request;
        if (!r.output || !r.source) {
            return invalid;
        }
        if (r.flags & ~(memorySource | pageDestination | zlibFlag | bcpackMask)) {
            return unsupported;
        }
        size_t size = (r.flags & (zlibFlag | bcpackMask)) ? r.capacity : r.length;
        if (size > r.capacity) {
            return invalid;
        }
        if (!(r.flags & pageDestination)) {
            return decode(job, r.output, size);
        }
        return decodePages(job, size);
    }
    uint32_t decodePages(const Job& job, size_t size) {
        const auto& r = job.request;
        auto* ids = reinterpret_cast<const uint64_t*>(r.output);
        auto offset = r.firstPageOffset & 65535;
        if (auto window = host_.pageWindow(ids, offset, size)) {
            return decode(job, window.get(), size);
        }
        // Fragmented allocations need a scatter copy. The title can finish
        // filling the page list after enqueue, so retry only missing IDs.
        std::vector<uint8_t> data(size);
        if (auto error = decode(job, data.data(), size)) {
            return error;
        }
        auto count = (offset + size + 65535) / 65536;
        std::vector<uint64_t> pages(count);
        for (unsigned attempt = 0; attempt <= 8; ++attempt) {
            if (attempt) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            std::copy_n(ids, count, pages.begin());
            if (!std::ranges::contains(pages, 0)) {
                return host_.writePhysical(pages.data(), offset, Bytes(data.data(), size))
                           ? 0
                           : invalid;
            }
        }
        return invalid;
    }
    std::shared_ptr<Lane> next() {
        std::shared_ptr<Lane> result;
        auto rank = [&](Lane& lane) {
            return std::tuple(clocks_[lane.priority], lane.priority, lane.clock,
                              lane.nextQueue().front().order);
        };
        for (auto& lane : lanes_) {
            if (lane->ready() && (!result || rank(*lane) < rank(*result))) {
                result = lane;
            }
        }
        if (result && staged_ && result->nextQueue().front().staging() + staged_ > budget_) {
            return {};
        }
        return result;
    }
    Job take(Lane& lane) {
        // Priority applies to bytes across the whole class, not the number of
        // queues belonging to it. Within the class favor the least-served lane.
        static constexpr uint64_t cost[]{100, 10, 1};
        auto& jobs = lane.nextQueue();
        auto job = std::move(jobs.front());
        jobs.pop_front();
        lane.running.insert(job.seq);
        uint64_t bytes = std::max({job.request.capacity, job.request.length, 1u});
        now_ = clocks_[lane.priority];
        clocks_[lane.priority] += bytes * cost[lane.priority];
        laneNow_[lane.priority] = lane.clock;
        lane.clock += bytes;
        staged_ += job.staging();
        return job;
    }
    void worker() {
        std::unique_lock lock(lock_);
        while (!stopping_) {
            auto lane = next();
            if (!lane) {
                changed_.wait(lock);
                continue;
            }
            auto job = take(*lane);
            lock.unlock();
            uint32_t result = 0;
            try {
                result = execute(job);
            } catch (const bcpack::Error& problem) {
                std::fprintf(stderr, "%s\n", problem.what());
                result = badData;
            } catch (const std::bad_alloc&) {
                result = 0x8007000e;
            }
            lock.lock();
            if (host_.diagnostic()) {
                record(job.request, result);
            }
            staged_ -= job.staging();
            lane->running.erase(job.seq);
            if (result) {
                lane->errors.emplace(job.seq, result);
            }
            lane->flush();
            changed_.notify_all();
        }
    }
    void start() {
        auto count = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < count; ++i) {
            workers_.emplace_back([this] { worker(); });
        }
    }
    void publish(Lane& lane, bool explicitSubmit) {
        const int priority = lane.priority;
        if (!lane.ready()) {
            lane.clock = std::max(lane.clock, laneNow_[priority]);
            auto busy = [priority](const auto& other) {
                return other->priority == priority && other->ready();
            };
            if (std::ranges::none_of(lanes_, busy)) {
                clocks_[priority] = std::max(clocks_[priority], now_);
            }
        }
        lane.sequence(order_);
        order_ += lane.unsubmitted;
        lane.unsubmitted = 0;
        lane.submitted = lane.next;
        if (explicitSubmit) {
            lane.explicitEnd = lane.next;
        }
        lane.flush();
        changed_.notify_all();
    }
    bool space(std::unique_lock<std::mutex>& lock, Lane& lane) {
        while (!lane.closed && !stopping_ && lane.count() + 1 >= lane.capacity) {
            publish(lane, true);
            if (lane.count() + 1 >= lane.capacity) {
                changed_.wait(lock);
            }
        }
        return !lane.closed && !stopping_;
    }
    void added(Lane& lane) {
        if (++lane.unsubmitted >= lane.capacity / 2) {
            publish(lane, false);
        }
    }
    static void request(Object* obj, const Request* request) {
        if (!request) {
            return;
        }
        auto& self = *obj->owner;
        std::unique_lock lock(self.lock_);
        auto lane = obj->lane;
        if (!self.space(lock, *lane)) {
            return;
        }
        Job job{lane->next++, *request, {}};
        if (!(request->flags & memorySource)) {
            auto it = self.objects_.find((Object*)request->source);
            if (it != self.objects_.end()) {
                job.file = it->second->file;
            }
        }
        auto& jobs = request->flags & pageDestination ? lane->pages : lane->jobs;
        jobs.push_back(std::move(job));
        self.added(*lane);
    }
    static void mark(Object* obj, Object* array, uint32_t index) {
        if (!array || index >= array->values->size()) {
            return;
        }
        auto& self = *obj->owner;
        std::unique_lock lock(self.lock_);
        auto lane = obj->lane;
        auto values = array->values;
        (*values)[index].store(pending, std::memory_order_release);
        if (!self.space(lock, *lane)) {
            (*values)[index].store(failed);
            return;
        }
        lane->markers.push_back({lane->next++, std::move(values), index});
        self.added(*lane);
    }
    static void submit(Object* obj) {
        auto& self = *obj->owner;
        std::scoped_lock guard(self.lock_);
        self.publish(*obj->lane, true);
    }
    void closeLane(Lane& lane) {
        if (lane.closed) {
            return;
        }
        lane.closed = true;
        lane.jobs.clear();
        lane.pages.clear();
        for (auto& marker : lane.markers) {
            (*marker.values)[marker.index].store(0x80004004);
        }
        lane.markers.clear();
        std::erase_if(lanes_, [&](const auto& ptr) { return ptr.get() == &lane; });
        changed_.notify_all();
    }
    static void close(Object* obj) {
        auto& self = *obj->owner;
        std::unique_lock lock(self.lock_);
        auto lane = obj->lane;
        self.closeLane(*lane);
        self.changed_.wait(lock, [&] { return lane->running.empty(); });
    }

  public:
    explicit DirectStorage(Host& host) : host_(host) {
        host.bind("DStorageGetFactory", "ii>w", factory);
        factoryMethods_[1] = factoryMethods_[2] = host.method("i>w", +[](Object*) { return 1u; });
        factoryMethods_[4] = host.method("iiii>w", open);
        factoryMethods_[5] = host.method("iwiii>w", array);
        factoryMethods_[8] = host.method("iw>w", staging);
        factoryMethods_[10] = host.method("iiii>w", queue);
        queueMethods_[1] = arrayMethods_[1] = fileMethods_[1] = host.method("i>w", retain);
        queueMethods_[2] = arrayMethods_[2] = fileMethods_[2] = host.method("i>w", release);
        queueMethods_[3] = host.method("ii>v", request);
        queueMethods_[4] = host.method("iiw>v", mark);
        queueMethods_[6] = host.method("i>v", submit);
        queueMethods_[8] = host.method("i>v", close);
        arrayMethods_[3] = host.method(
            "iw>b",
            +[](Object* obj, uint32_t index) -> uint8_t { return status(obj, index) != pending; });
        arrayMethods_[4] = host.method("iw>w", status);
        host.requireMethods(factoryMethods_, "StorageFactory");
        host.requireMethods(queueMethods_, "StorageQueue");
        host.requireMethods(arrayMethods_, "StorageStatus");
        host.requireMethods(fileMethods_, "StorageFile");
    }
    void shutdown() {
        {
            std::scoped_lock guard(lock_);
            if (stopping_) {
                return;
            }
            stopping_ = true;
            while (!lanes_.empty()) {
                auto lane = lanes_.back();
                closeLane(*lane);
            }
        }
        changed_.notify_all();
        workers_.clear();
        if (host_.diagnostic()) {
            report();
        }
    }
};
void Host::stopStorage() {
    storage_->shutdown();
}
std::shared_ptr<DirectStorage> bindStorage(Host& host) {
    return std::make_shared<DirectStorage>(host);
}
} // namespace martini::xbox
