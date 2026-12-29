#pragma once
#include "cpu_translation/arm_rounds.h"
#include "cpu_translation/guest_registers.h"
#include "cpu_translation/packed_strings.h"

#include <math.h>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

// SSE4.2 updates a running Castagnoli CRC, without an initial or final complement.
static inline uint32_t guest_crc32c(uint32_t crc, uint64_t value, unsigned bytes) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    switch (bytes) {
    case 1:
        return __crc32cb(crc, (uint8_t)value);
    case 2:
        return __crc32ch(crc, (uint16_t)value);
    case 4:
        return __crc32cw(crc, (uint32_t)value);
    default:
        return __crc32cd(crc, value);
    }
#else
    for (unsigned i = 0; i < bytes; ++i) {
        crc ^= (uint8_t)value;
        value >>= 8;
        for (unsigned bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ ((0u - (crc & 1)) & 0x82f63b78u);
        }
    }
    return crc;
#endif
}

// A YMM value is split across two independent 128-bit register banks on Arm.
typedef struct {
    Lane128 low, high;
} Pair256;
static inline Pair256 vector_read(const GuestCpu* cpu, unsigned reg) {
    Pair256 value = {cpu->x[reg], cpu->high[reg]};
    return value;
}
static inline Pair256 vector_memory(uint64_t pointer, unsigned bytes) {
    Pair256 result = {0};
    memcpy(&result, (const void*)(uintptr_t)pointer, bytes);
    return result;
}
static inline Pair256 vector_word(uint64_t word) {
    Pair256 result = {0};
    result.low.q[0] = word;
    return result;
}
static inline void vector_write(GuestCpu* cpu, unsigned reg, Pair256 value, unsigned bytes,
                                int vex) {
    cpu->x[reg] = value.low;
    if (bytes == 32) {
        cpu->high[reg] = value.high;
    } else if (vex) {
        memset(&cpu->high[reg], 0, 16);
    }
}
static inline void vector_store(uint64_t pointer, unsigned bytes, Pair256 value) {
    memcpy((void*)(uintptr_t)pointer, &value, bytes);
}
static inline Pair256 vector_merge(Pair256 first, Pair256 second, unsigned bytes) {
    memcpy(&first.low, &second.low, bytes);
    return first;
}
static inline Pair256 vector_broadcast(Pair256 first, unsigned size) {
    Pair256 result;
    for (unsigned i = 0; i < 32; i += size) {
        memcpy((unsigned char*)&result + i, &first, size);
    }
    return result;
}
enum VecLogic { VEC_AND, VEC_ANDN, VEC_OR, VEC_XOR };
// Do each AVX half independently. The emitter supplies constant operation and width
// arguments, so even -O1 can discard the upper half for XMM destinations.
static inline Lane128 vector_logic_lane(Lane128 a, Lane128 b, enum VecLogic op) {
    uint8x16_t x = vld1q_u8(a.bytes), y = vld1q_u8(b.bytes);
    switch (op) {
    case VEC_AND:
        return __builtin_bit_cast(Lane128, x & y);
    case VEC_ANDN:
        return __builtin_bit_cast(Lane128, ~x & y);
    case VEC_OR:
        return __builtin_bit_cast(Lane128, x | y);
    case VEC_XOR:
        return __builtin_bit_cast(Lane128, x ^ y);
    }
    __builtin_unreachable();
}
static inline Pair256 vector_logic(Pair256 first, Pair256 second, enum VecLogic op) {
    Pair256 result = {vector_logic_lane(first.low, second.low, op),
                      vector_logic_lane(first.high, second.high, op)};
    return result;
}
enum VecMath { VEC_ADD, VEC_SUB, VEC_MUL, VEC_DIV, VEC_MIN, VEC_MAX, VEC_SQRT };
#define GUEST_MATH(type, fn, root)                                                                 \
    static inline type fn(type a, type b, enum VecMath op) {                                       \
        switch (op) {                                                                              \
        case VEC_ADD:                                                                              \
            return a + b;                                                                          \
        case VEC_SUB:                                                                              \
            return a - b;                                                                          \
        case VEC_MUL:                                                                              \
            return a * b;                                                                          \
        case VEC_DIV:                                                                              \
            return a / b;                                                                          \
        case VEC_MIN:                                                                              \
            return a < b ? a : b;                                                                  \
        case VEC_MAX:                                                                              \
            return a > b ? a : b;                                                                  \
        case VEC_SQRT:                                                                             \
            return root(b);                                                                        \
        }                                                                                          \
        __builtin_unreachable();                                                                   \
    }
GUEST_MATH(float, guest_float, sqrtf)
GUEST_MATH(double, guest_double, sqrt)
#undef GUEST_MATH
// Use integer comparisons: floating-point simplification may treat all NaNs
// as interchangeable. Only newly invalid operations get the x86 indefinite.
static inline float vector_nan32(float result, float a, float b) {
    uint32_t bits = __builtin_bit_cast(uint32_t, result);
    if ((bits << 1) > 0xff000000u && (__builtin_bit_cast(uint32_t, a) << 1) <= 0xff000000u &&
        (__builtin_bit_cast(uint32_t, b) << 1) <= 0xff000000u) {
        bits = 0xffc00000u;
    }
    return __builtin_bit_cast(float, bits);
}
static inline double vector_nan64(double result, double a, double b) {
    uint64_t bits = __builtin_bit_cast(uint64_t, result);
    const uint64_t infinity = 0xffe0000000000000ULL;
    if ((bits << 1) > infinity && (__builtin_bit_cast(uint64_t, a) << 1) <= infinity &&
        (__builtin_bit_cast(uint64_t, b) << 1) <= infinity) {
        bits = 0xfff8000000000000ULL;
    }
    return __builtin_bit_cast(double, bits);
}
static inline void vector_lane_math(Lane128* a, const Lane128* b, enum VecMath op, unsigned element,
                                    unsigned bytes) {
    if (element == 4) {
        for (unsigned i = 0; i < bytes / 4; ++i) {
            a->f[i] = guest_float(a->f[i], b->f[i], op);
        }
    } else {
        for (unsigned i = 0; i < bytes / 8; ++i) {
            a->d[i] = guest_double(a->d[i], b->d[i], op);
        }
    }
}
static inline Pair256 vector_math(Pair256 first, Pair256 second, enum VecMath op, unsigned element,
                                  unsigned bytes) {
    if (bytes == element) {
        Lane128 a = op == VEC_SQRT ? second.low : first.low;
        Lane128 b = second.low;
        if (element == 4) {
            first.low.f[0] = vector_nan32(guest_float(a.f[0], b.f[0], op), a.f[0], b.f[0]);
        } else {
            first.low.d[0] = vector_nan64(guest_double(a.d[0], b.d[0], op), a.d[0], b.d[0]);
        }
        return first;
    }
    vector_lane_math(&first.low, &second.low, op, element, bytes > 16 ? 16 : bytes);
    if (bytes == 32) {
        vector_lane_math(&first.high, &second.high, op, element, 16);
    }
    return first;
}
static inline Lane128 vector_dot_lane(Lane128 a, Lane128 b, unsigned mask, unsigned width) {
    Lane128 result = {0};
    if (width == 8) {
        double p = (mask & 16) ? a.d[0] * b.d[0] : 0.0;
        double q = (mask & 32) ? a.d[1] * b.d[1] : 0.0;
        result.d[0] = (mask & 1) ? p + q : 0.0;
        result.d[1] = (mask & 2) ? p + q : 0.0;
        return result;
    }
    float p[4] = {0};
    for (unsigned i = 0; i < 4; ++i) {
        if (mask & (16u << i)) {
            p[i] = vector_nan32(a.f[i] * b.f[i], a.f[i], b.f[i]);
        }
    }
    float left = vector_nan32(p[0] + p[1], p[0], p[1]);
    float right = vector_nan32(p[2] + p[3], p[2], p[3]);
    float dot = vector_nan32(left + right, left, right);
    for (unsigned i = 0; i < 4; ++i) {
        result.f[i] = (mask & (1u << i)) ? dot : 0.0f;
    }
    return result;
}
static inline Pair256 vector_dot(Pair256 a, Pair256 b, unsigned mask, unsigned width) {
    a.low = vector_dot_lane(a.low, b.low, mask, width);
    a.high = vector_dot_lane(a.high, b.high, mask, width);
    return a;
}
static inline unsigned vector_compare(double first, double second) {
    if (isnan(first) || isnan(second)) {
        return GUEST_ZERO | GUEST_PARITY | GUEST_CARRY;
    }
    if (first == second) {
        return GUEST_ZERO;
    }
    return first < second ? GUEST_CARRY : 0;
}
static inline uint64_t vector_truncate(double value, unsigned bits) {
    const double limit = bits == 32 ? 0x1p31 : 0x1p63;
    if (!(value >= -limit && value < limit)) {
        return UINT64_C(1) << (bits - 1);
    }
    return (uint64_t)(int64_t)value;
}
static inline Pair256 vector_shuffle(Pair256 first, Pair256 second, unsigned mask) {
    Pair256 result;
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned k = (mask >> (2 * i)) & 3;
        const Pair256* src = i < 2 ? &first : &second;
        memcpy(result.low.bytes + 4 * i, src->low.bytes + 4 * k, 4);
        memcpy(result.high.bytes + 4 * i, src->high.bytes + 4 * k, 4);
    }
    return result;
}
static inline uint32_t vector_byte_signs(Lane128 value) {
    const uint8x16_t bits = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t sign = vcltzq_s8(vreinterpretq_s8_u8(vld1q_u8(value.bytes)));
    uint8x16_t weighted = vandq_u8(sign, bits);
    return vaddv_u8(vget_low_u8(weighted)) | ((uint32_t)vaddv_u8(vget_high_u8(weighted)) << 8);
}
static inline uint32_t vector_signs(Pair256 source, unsigned width, unsigned bytes) {
    if (width == 1) {
        return vector_byte_signs(source.low) |
               (bytes == 32 ? vector_byte_signs(source.high) << 16 : 0);
    }
    const uint8_t* src = (const uint8_t*)&source;
    uint32_t bits = 0;
    for (unsigned i = 0; i < bytes / width; ++i) {
        bits |= (uint32_t)(src[(i + 1) * width - 1] >> 7) << i;
    }
    return bits;
}
static inline Pair256 vector_select(Pair256 first, Pair256 second, Pair256 mask, unsigned width) {
    uint32_t select = vector_signs(mask, width, 32);
    for (unsigned i = 0; i < 32 / width; ++i) {
        if ((select >> i) & 1) {
            memcpy((uint8_t*)&first + i * width, (const uint8_t*)&second + i * width, width);
        }
    }
    return first;
}
static inline unsigned vector_flags(Pair256 first, Pair256 second, unsigned width, unsigned bytes) {
    const uint8_t* a = (const uint8_t*)&first;
    const uint8_t* b = (const uint8_t*)&second;
    unsigned both = 0, other = 0, mask = width ? 128 : 255;
    const unsigned step = width ? width : 1;
    for (unsigned i = step - 1; i < bytes; i += step) {
        both |= a[i] & b[i] & mask;
        other |= ~a[i] & b[i] & mask;
    }
    return (both == 0) * GUEST_ZERO | (other == 0) * GUEST_CARRY;
}
static inline Pair256 vector_widen(Pair256 src, unsigned input, unsigned output, int sign) {
    Pair256 result;
    for (unsigned i = 0; i < 32 / output; ++i) {
        uint64_t value = 0;
        memcpy(&value, (const uint8_t*)&src + i * input, input);
        if (sign) {
            value = guest_extend(value, input * 8);
        }
        memcpy((uint8_t*)&result + i * output, &value, output);
    }
    return result;
}
// A disabled lane is not an access, even if its address is unmapped.
static inline Pair256 vector_mask_load(uint64_t pointer, Pair256 mask, unsigned bytes,
                                       unsigned width) {
    Pair256 value = {0};
    for (unsigned i = 0; i < bytes; i += width) {
        if (((uint8_t*)&mask)[i + width - 1] & 128) {
            memcpy((uint8_t*)&value + i, (const void*)(uintptr_t)(pointer + i), width);
        }
    }
    return value;
}
static inline void vector_mask_store(uint64_t pointer, Pair256 mask, Pair256 value, unsigned bytes,
                                     unsigned width) {
    for (unsigned i = 0; i < bytes; i += width) {
        if (((uint8_t*)&mask)[i + width - 1] & 128) {
            memcpy((void*)(uintptr_t)(pointer + i), (uint8_t*)&value + i, width);
        }
    }
}
static inline Lane128 vector_shuffle_bytes_lane(Lane128 input, Lane128 control) {
    // PSHUFB ignores bits 4..6. Preserve bit 7 so TBL zeroes those entries.
    uint8x16_t indices = vld1q_u8(control.bytes) & vdupq_n_u8(0x8f);
    return __builtin_bit_cast(Lane128, vqtbl1q_u8(vld1q_u8(input.bytes), indices));
}
static inline Pair256 vector_shuffle_bytes(Pair256 input, Pair256 control) {
    Pair256 result = {vector_shuffle_bytes_lane(input.low, control.low),
                      vector_shuffle_bytes_lane(input.high, control.high)};
    return result;
}
static inline Pair256 vector_shuffle_words(Pair256 input, unsigned selector, unsigned start) {
    Pair256 result = input;
    for (unsigned i = 0; i < 8; ++i) {
        unsigned offset = start + ((i & 4) << 2);
        unsigned from = (selector >> (2 * (i & 3))) & 3;
        memcpy((uint8_t*)&result + offset + 2 * (i & 3), (uint8_t*)&input + offset + 2 * from, 2);
    }
    return result;
}
static inline Pair256 vector_permute64(Pair256 input, unsigned selector) {
    Pair256 result;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned from = (selector >> (2 * i)) & 3;
        memcpy((uint8_t*)&result + 8 * i, (uint8_t*)&input + 8 * from, 8);
    }
    return result;
}
static inline Pair256 vector_permute32(Pair256 indices, Pair256 input) {
    for (unsigned i = 0; i < 32; i += 4) {
        unsigned from = ((uint8_t*)&indices)[i] & 7;
        memcpy((uint8_t*)&indices + i, (uint8_t*)&input + 4 * from, 4);
    }
    return indices;
}
static inline Pair256 vector_permute_halves(Pair256 a, Pair256 b, unsigned mask) {
    const Lane128 halves[] = {a.low, a.high, b.low, b.high};
    Pair256 result = {0};
    if (!(mask & 8)) {
        result.low = halves[mask & 3];
    }
    if (!(mask & 128)) {
        result.high = halves[(mask >> 4) & 3];
    }
    return result;
}
static inline Pair256 vector_shift_bytes(Pair256 input, unsigned count, int left) {
    Pair256 result = {0};
    if (count < 16) {
        const unsigned from = left ? 0 : count, to = left ? count : 0;
        memcpy(result.low.bytes + to, input.low.bytes + from, 16 - count);
        memcpy(result.high.bytes + to, input.high.bytes + from, 16 - count);
    }
    return result;
}
static inline Pair256 vector_sad(Pair256 a, Pair256 b) {
    Pair256 result = {0};
    for (unsigned i = 0; i < 32; i += 8) {
        uint64_t sum = 0;
        for (unsigned j = i; j < i + 8; ++j) {
            int diff = ((uint8_t*)&a)[j] - ((uint8_t*)&b)[j];
            sum += diff < 0 ? -diff : diff;
        }
        memcpy((uint8_t*)&result + i, &sum, 8);
    }
    return result;
}
static inline int16_t vector_clamp16(int value) {
    return value < INT16_MIN ? INT16_MIN : value > INT16_MAX ? INT16_MAX : (int16_t)value;
}
static inline Pair256 vector_horizontal_int(Pair256 a, Pair256 b, unsigned width, int sub,
                                            int saturate) {
    Pair256 result;
    for (unsigned i = 0; i < 32; i += width) {
        const uint8_t* src = (i & 8) ? (uint8_t*)&b : (uint8_t*)&a;
        src += (i & 16) + 2 * (i & 7);
        uint32_t first = 0, second = 0;
        memcpy(&first, src, width);
        memcpy(&second, src + width, width);
        uint32_t output = sub ? first - second : first + second;
        if (saturate) {
            int x = (int16_t)first, y = (int16_t)second;
            output = (uint16_t)vector_clamp16(sub ? x - y : x + y);
        }
        memcpy((uint8_t*)&result + i, &output, width);
    }
    return result;
}
static inline Pair256 vector_multiply_low(Pair256 a, Pair256 b, unsigned width) {
    for (unsigned i = 0; i < 32; i += width) {
        uint32_t first = 0, second = 0;
        memcpy(&first, (uint8_t*)&a + i, width);
        memcpy(&second, (uint8_t*)&b + i, width);
        first *= second;
        memcpy((uint8_t*)&a + i, &first, width);
    }
    return a;
}
static inline Lane128 vector_extreme_words(Lane128 a, Lane128 b, int maximum) {
    int16x8_t x = __builtin_bit_cast(int16x8_t, a), y = __builtin_bit_cast(int16x8_t, b);
    return __builtin_bit_cast(Lane128, maximum ? vmaxq_s16(x, y) : vminq_s16(x, y));
}
static inline Pair256 vector_extreme(Pair256 first, Pair256 second, unsigned width, int maximum,
                                     int unsign) {
    if (width == 2 && !unsign) {
        Pair256 result = {vector_extreme_words(first.low, second.low, maximum),
                          vector_extreme_words(first.high, second.high, maximum)};
        return result;
    }
    for (unsigned i = 0; i < 32; i += width) {
        uint64_t a = 0, b = 0;
        memcpy(&a, (uint8_t*)&first + i, width);
        memcpy(&b, (uint8_t*)&second + i, width);
        int less = unsign
                       ? a < b
                       : (int64_t)guest_extend(a, width * 8) < (int64_t)guest_extend(b, width * 8);
        if (less == maximum) {
            memcpy((uint8_t*)&first + i, &b, width);
        }
    }
    return first;
}
static inline uint64_t vector_shift_element(uint64_t v, uint64_t count, unsigned bits, int left,
                                            int arithmetic) {
    if (arithmetic) {
        return (uint64_t)((int64_t)guest_extend(v, bits) >> (count >= bits ? bits - 1 : count));
    }
    if (count >= bits) {
        return 0;
    }
    return left ? v << count : v >> count;
}
static inline Pair256 vector_shift_each(Pair256 src, Pair256 counts, unsigned width, int left,
                                        int arithmetic) {
    for (unsigned i = 0; i < 32; i += width) {
        uint64_t value = 0, count = 0;
        memcpy(&value, (uint8_t*)&src + i, width);
        memcpy(&count, (uint8_t*)&counts + i, width);
        value = vector_shift_element(value, count, width * 8, left, arithmetic);
        memcpy((uint8_t*)&src + i, &value, width);
    }
    return src;
}
static inline Lane128 vector_shift_lane(Lane128 a, int shift, unsigned width, int arithmetic) {
    if (width == 2) {
        int16x8_t n = vdupq_n_s16((int16_t)shift);
        if (arithmetic) {
            return __builtin_bit_cast(Lane128, vshlq_s16(__builtin_bit_cast(int16x8_t, a), n));
        }
        return __builtin_bit_cast(Lane128, vshlq_u16(__builtin_bit_cast(uint16x8_t, a), n));
    }
    if (width == 4) {
        int32x4_t n = vdupq_n_s32(shift);
        if (arithmetic) {
            return __builtin_bit_cast(Lane128, vshlq_s32(__builtin_bit_cast(int32x4_t, a), n));
        }
        return __builtin_bit_cast(Lane128, vshlq_u32(__builtin_bit_cast(uint32x4_t, a), n));
    }
    int64x2_t n = vdupq_n_s64(shift);
    if (arithmetic) {
        return __builtin_bit_cast(Lane128, vshlq_s64(__builtin_bit_cast(int64x2_t, a), n));
    }
    return __builtin_bit_cast(Lane128, vshlq_u64(vld1q_u64(a.q), n));
}
static inline Pair256 vector_shift(Pair256 src, uint64_t count, unsigned width, int left,
                                   int arithmetic) {
    // NEON uses the low signed byte of the count. Saturate the full x86 count first
    // so an oversized right shift produces zero or the sign bit, never a left shift.
    int shift = (int)(count > width * 8 ? width * 8 : count);
    if (!left) {
        shift = -shift;
    }
    Pair256 result = {vector_shift_lane(src.low, shift, width, arithmetic),
                      vector_shift_lane(src.high, shift, width, arithmetic)};
    return result;
}
// Intel reciprocal estimates sample the midpoint of a mantissa bin. Using
// full precision here changes later Newton steps and can alter control flow.
static inline uint32_t vector_estimate_bits(uint32_t input, int root) {
    const uint32_t sign = input & 0x80000000u;
    int exponent = (input >> 23) & 255;
    const unsigned fraction = input & 0x7fffff;
    if (exponent == 255 && fraction) {
        return input | 0x00400000u;
    }
    if (!exponent) {
        return sign | 0x7f800000u;
    }
    if (!root) {
        if (exponent >= 253) {
            return sign;
        }
        const double midpoint = 1.0 + ((fraction >> 12) + 0.5) * 0x1p-11;
        uint32_t mantissa = (uint32_t)__builtin_roundeven(8192.0 / midpoint);
        return sign | ((uint32_t)(253 - exponent) << 23) | ((mantissa - 4096) << 11);
    }
    if (sign) {
        return 0xffc00000u;
    }
    if (exponent == 255) {
        return 0;
    }
    const double midpoint = 1.0 + ((fraction >> 13) + 0.5) * 0x1p-10;
    const double scale = exponent & 1 ? 8192.0 : 0x1.6a09e667f3bcdp12;
    const uint32_t mantissa = (uint32_t)__builtin_roundeven(scale / sqrt(midpoint));
    const uint32_t bias = (380 - exponent) / 2;
    return (bias << 23) | ((mantissa - 4096) << 11);
}
static inline Pair256 vector_reciprocal(Pair256 initial, Pair256 input, unsigned bytes, int root) {
    for (unsigned i = 0; i < bytes; i += 4) {
        uint32_t value;
        memcpy(&value, (uint8_t*)&input + i, 4);
        value = vector_estimate_bits(value, root);
        memcpy((uint8_t*)&initial + i, &value, 4);
    }
    return initial;
}
static inline Pair256 vector_shuffle_double(Pair256 a, Pair256 b, unsigned mask) {
    Pair256 result;
    result.low.q[0] = a.low.q[mask & 1];
    result.low.q[1] = b.low.q[(mask >> 1) & 1];
    result.high.q[0] = a.high.q[(mask >> 2) & 1];
    result.high.q[1] = b.high.q[(mask >> 3) & 1];
    return result;
}
enum PackedTest { PACKED_EQUAL, PACKED_GREATER, PACKED_SIGN };
// Match the two independent 128-bit register banks. XMM operations can drop
// the second bank, including its inputs, when the result is written back.
static inline Lane128 vector_packed_compare_lane(Lane128 first, Lane128 second, unsigned width,
                                                 enum PackedTest op) {
    // Keep negation unsigned: the most negative lane wraps to itself.
#define GUEST_PACKED_CASE(widthBytes, signedType, unsignedType)                                    \
    case widthBytes: {                                                                             \
        signedType a = __builtin_bit_cast(signedType, first);                                      \
        signedType b = __builtin_bit_cast(signedType, second);                                     \
        if (op == PACKED_EQUAL)                                                                    \
            return __builtin_bit_cast(Lane128, a == b);                                            \
        if (op == PACKED_GREATER)                                                                  \
            return __builtin_bit_cast(Lane128, a > b);                                             \
        unsignedType value = __builtin_bit_cast(unsignedType, a);                                  \
        unsignedType positive = __builtin_bit_cast(unsignedType, b > 0);                           \
        unsignedType negative = __builtin_bit_cast(unsignedType, b < 0);                           \
        return __builtin_bit_cast(Lane128, (value & positive) | (-value & negative));              \
    }
    switch (width) {
        GUEST_PACKED_CASE(1, int8x16_t, uint8x16_t)
        GUEST_PACKED_CASE(2, int16x8_t, uint16x8_t)
        GUEST_PACKED_CASE(4, int32x4_t, uint32x4_t)
        GUEST_PACKED_CASE(8, int64x2_t, uint64x2_t)
    }
#undef GUEST_PACKED_CASE
    __builtin_unreachable();
}
static inline Pair256 vector_packed_compare(Pair256 a, Pair256 b, unsigned width,
                                            enum PackedTest op) {
    Pair256 result = {vector_packed_compare_lane(a.low, b.low, width, op),
                      vector_packed_compare_lane(a.high, b.high, width, op)};
    return result;
}
static inline double vector_round_to(double input, unsigned op) {
    switch ((op & 4) ? 0 : op & 3) {
    case 0:
        return __builtin_roundeven(input);
    case 1:
        return floor(input);
    case 2:
        return ceil(input);
    default:
        return trunc(input);
    }
}
static inline Pair256 vector_round(Pair256 initial, Pair256 input, unsigned width, unsigned bytes,
                                   unsigned op) {
    for (unsigned i = 0; i < bytes; i += width) {
        if (width == 4) {
            float value;
            memcpy(&value, (uint8_t*)&input + i, 4);
            value = (float)vector_round_to(value, op);
            memcpy((uint8_t*)&initial + i, &value, 4);
        } else {
            double value;
            memcpy(&value, (uint8_t*)&input + i, 8);
            value = vector_round_to(value, op);
            memcpy((uint8_t*)&initial + i, &value, 8);
        }
    }
    return initial;
}
// IEEE binary16 nearest conversion followed by a one-ULP correction for
// the directed modes. No host rounding-mode changes leak into callbacks.
static inline uint16_t vector_half(float value, unsigned mode) {
    _Float16 nearest = (_Float16)value;
    uint16_t result;
    memcpy(&result, &nearest, 2);
    if ((mode & 4) || !(mode & 3)) {
        return result;
    }
    const int negative = result >> 15;
    int down = (mode & 3) == 1 || ((mode & 3) == 3 && !negative);
    int direction = negative ? -1 : 1;
    if (down && nearest > value) {
        return result - direction;
    }
    if (!down && nearest < value) {
        return result + direction;
    }
    return result;
}
static inline Pair256 vector_halves(Pair256 input, unsigned count, unsigned mode) {
    Pair256 result = {0};
    for (unsigned i = 0; i < count; ++i) {
        float value;
        memcpy(&value, (uint8_t*)&input + 4 * i, 4);
        uint16_t half = vector_half(value, mode);
        memcpy((uint8_t*)&result + 2 * i, &half, 2);
    }
    return result;
}
static inline Lane128 vector_pack_lane(Lane128 a, Lane128 b, unsigned width, int unsign) {
    if (width == 1) {
        int16x8_t x = __builtin_bit_cast(int16x8_t, a), y = __builtin_bit_cast(int16x8_t, b);
        if (unsign) {
            return __builtin_bit_cast(Lane128, vqmovun_high_s16(vqmovun_s16(x), y));
        }
        return __builtin_bit_cast(Lane128, vqmovn_high_s16(vqmovn_s16(x), y));
    }
    int32x4_t x = __builtin_bit_cast(int32x4_t, a), y = __builtin_bit_cast(int32x4_t, b);
    if (unsign) {
        return __builtin_bit_cast(Lane128, vqmovun_high_s32(vqmovun_s32(x), y));
    }
    return __builtin_bit_cast(Lane128, vqmovn_high_s32(vqmovn_s32(x), y));
}
static inline Pair256 vector_pack(Pair256 a, Pair256 b, unsigned width, int unsign) {
    Pair256 result = {vector_pack_lane(a.low, b.low, width, unsign),
                      vector_pack_lane(a.high, b.high, width, unsign)};
    return result;
}
static inline Lane128 vector_modular_lane(Lane128 a, Lane128 b, unsigned width, int subtract) {
    switch (width) {
    case 1: {
        uint8x16_t x = vld1q_u8(a.bytes), y = vld1q_u8(b.bytes);
        return __builtin_bit_cast(Lane128, subtract ? x - y : x + y);
    }
    case 2: {
        uint16x8_t x = __builtin_bit_cast(uint16x8_t, a), y = __builtin_bit_cast(uint16x8_t, b);
        return __builtin_bit_cast(Lane128, subtract ? x - y : x + y);
    }
    case 4: {
        uint32x4_t x = __builtin_bit_cast(uint32x4_t, a), y = __builtin_bit_cast(uint32x4_t, b);
        return __builtin_bit_cast(Lane128, subtract ? x - y : x + y);
    }
    default: {
        uint64x2_t x = vld1q_u64(a.q), y = vld1q_u64(b.q);
        return __builtin_bit_cast(Lane128, subtract ? x - y : x + y);
    }
    }
}
static inline Pair256 vector_modular(Pair256 a, Pair256 b, unsigned width, int subtract) {
    Pair256 result = {vector_modular_lane(a.low, b.low, width, subtract),
                      vector_modular_lane(a.high, b.high, width, subtract)};
    return result;
}
static inline Pair256 vector_put(Pair256 a, uint64_t value, unsigned width, unsigned index) {
    memcpy(a.low.bytes + width * (index & (16 / width - 1)), &value, width);
    return a;
}
static inline uint64_t vector_get(Pair256 a, unsigned width, unsigned index) {
    uint64_t result = 0;
    memcpy(&result, a.low.bytes + width * (index & (16 / width - 1)), width);
    return result;
}
static inline Pair256 vector_reorder(Pair256 a, Pair256 control, unsigned width) {
    Pair256 result;
    for (unsigned i = 0; i < 32; i += width) {
        unsigned from = ((uint8_t*)&control)[i];
        from = width == 4 ? from & 3 : (from >> 1) & 1;
        memcpy((uint8_t*)&result + i, (const uint8_t*)&a + (i & 16) + width * from, width);
    }
    return result;
}
static inline Pair256 vector_align(Pair256 first, Pair256 second, unsigned count) {
    Pair256 result = {0};
    for (unsigned i = 0; i < 32; ++i) {
        unsigned offset = (i & 15) + count;
        if (offset < 32) {
            const uint8_t* src = offset < 16 ? (uint8_t*)&second : (uint8_t*)&first;
            ((uint8_t*)&result)[i] = src[(i & 16) + (offset & 15)];
        }
    }
    return result;
}
static inline Pair256 vector_multiply_even(Pair256 a, Pair256 b, int sign) {
    for (unsigned i = 0; i < 32; i += 8) {
        uint32_t first, second;
        memcpy(&first, (uint8_t*)&a + i, 4);
        memcpy(&second, (uint8_t*)&b + i, 4);
        uint64_t value =
            sign ? (uint64_t)((int64_t)(int32_t)first * (int32_t)second) : (uint64_t)first * second;
        memcpy((uint8_t*)&a + i, &value, 8);
    }
    return a;
}
static inline Pair256 vector_madd_words(Pair256 a, Pair256 b) {
    for (unsigned i = 0; i < 32; i += 4) {
        int16_t first[2], second[2];
        memcpy(first, (uint8_t*)&a + i, 4);
        memcpy(second, (uint8_t*)&b + i, 4);
        uint32_t result = (uint32_t)(first[0] * second[0]) + (uint32_t)(first[1] * second[1]);
        memcpy((uint8_t*)&a + i, &result, 4);
    }
    return a;
}
static inline Pair256 vector_abs(Pair256 a, unsigned width) {
    for (unsigned i = 0; i < 32; i += width) {
        uint32_t value = 0;
        memcpy(&value, (uint8_t*)&a + i, width);
        if (value >> (width * 8 - 1)) {
            value = 0u - value;
        }
        memcpy((uint8_t*)&a + i, &value, width);
    }
    return a;
}
static inline Pair256 vector_addsub(Pair256 a, Pair256 b, unsigned width) {
    for (unsigned i = 0; i < 32; i += width * 2) {
        ((uint8_t*)&b)[i + width - 1] ^= 128;
    }
    return vector_math(a, b, VEC_ADD, width, 32);
}
static inline Pair256 vector_extractq(Pair256 a, unsigned length, unsigned offset) {
    length &= 63;
    a.low.q[0] = (a.low.q[0] >> (offset & 63)) & guest_mask(length ? length : 64);
    return a;
}
static inline Pair256 vector_insertq(Pair256 a, Pair256 b, unsigned length, unsigned offset) {
    length &= 63;
    offset &= 63;
    uint64_t mask = guest_mask(length ? length : 64) << offset;
    a.low.q[0] = (a.low.q[0] & ~mask) | ((b.low.q[0] << offset) & mask);
    return a;
}
static inline Pair256 vector_round_key(Pair256 input, Pair256 key, int inverse, int last) {
    input.low = guest_round(input.low, key.low, inverse, last);
    input.high = guest_round(input.high, key.high, inverse, last);
    return input;
}
static inline Pair256 vector_min_index(Pair256 input) {
    Pair256 result = {0};
    uint16_t smallest = UINT16_MAX, index = 0;
    for (unsigned i = 0; i < 8; ++i) {
        uint16_t value;
        memcpy(&value, input.low.bytes + 2 * i, 2);
        if (value < smallest) {
            smallest = value;
            index = i;
        }
    }
    result.low.q[0] = smallest | ((uint32_t)index << 16);
    return result;
}
static inline Pair256 vector_rounded_product(Pair256 a, Pair256 b) {
    for (unsigned i = 0; i < 32; i += 2) {
        int16_t x, y;
        memcpy(&x, (uint8_t*)&a + i, 2);
        memcpy(&y, (uint8_t*)&b + i, 2);
        // Unlike saturating multiply, -32768 * -32768 wraps to -32768.
        uint16_t rounded = (uint16_t)((x * y + 0x4000) >> 15);
        memcpy((uint8_t*)&a + i, &rounded, 2);
    }
    return a;
}
static inline Lane128 vector_multiply_high_lane(Lane128 a, Lane128 b, int sign) {
    if (sign) {
        int16x8_t x = __builtin_bit_cast(int16x8_t, a), y = __builtin_bit_cast(int16x8_t, b);
        int32x4_t lo = vmull_s16(vget_low_s16(x), vget_low_s16(y));
        int32x4_t hi = vmull_high_s16(x, y);
        return __builtin_bit_cast(Lane128, vshrn_high_n_s32(vshrn_n_s32(lo, 16), hi, 16));
    }
    uint16x8_t x = __builtin_bit_cast(uint16x8_t, a), y = __builtin_bit_cast(uint16x8_t, b);
    uint32x4_t lo = vmull_u16(vget_low_u16(x), vget_low_u16(y));
    uint32x4_t hi = vmull_high_u16(x, y);
    return __builtin_bit_cast(Lane128, vshrn_high_n_u32(vshrn_n_u32(lo, 16), hi, 16));
}
static inline Pair256 vector_multiply_high(Pair256 first, Pair256 second, int sign) {
    Pair256 result = {vector_multiply_high_lane(first.low, second.low, sign),
                      vector_multiply_high_lane(first.high, second.high, sign)};
    return result;
}
static inline Lane128 vector_average_lane(Lane128 a, Lane128 b, unsigned width) {
    if (width == 1) {
        return __builtin_bit_cast(Lane128, vrhaddq_u8(vld1q_u8(a.bytes), vld1q_u8(b.bytes)));
    }
    uint16x8_t x = __builtin_bit_cast(uint16x8_t, a), y = __builtin_bit_cast(uint16x8_t, b);
    return __builtin_bit_cast(Lane128, vrhaddq_u16(x, y));
}
static inline Pair256 vector_average(Pair256 first, Pair256 second, unsigned width) {
    Pair256 result = {vector_average_lane(first.low, second.low, width),
                      vector_average_lane(first.high, second.high, width)};
    return result;
}
static inline Lane128 vector_madd_bytes_lane(Lane128 a, Lane128 b) {
    // Each unsigned-byte by signed-byte product fits in a word. Saturate only
    // the adjacent sum, after widening each operand with its own signedness.
    uint8x16_t x = vld1q_u8(a.bytes);
    int8x16_t y = __builtin_bit_cast(int8x16_t, b);
    int16x8_t lo =
        vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(x))), vmovl_s8(vget_low_s8(y)));
    int16x8_t hi = vmulq_s16(vreinterpretq_s16_u16(vmovl_high_u8(x)), vmovl_high_s8(y));
    return __builtin_bit_cast(Lane128, vqaddq_s16(vuzp1q_s16(lo, hi), vuzp2q_s16(lo, hi)));
}
static inline Pair256 vector_madd_bytes(Pair256 first, Pair256 second) {
    Pair256 result = {vector_madd_bytes_lane(first.low, second.low),
                      vector_madd_bytes_lane(first.high, second.high)};
    return result;
}
static inline Pair256 vector_saturate(Pair256 first, Pair256 second, unsigned width, int subtract,
                                      int unsign) {
    int32_t min = unsign ? 0 : -(1 << (width * 8 - 1));
    int32_t max = min + ((1 << (width * 8)) - 1);
    for (unsigned i = 0; i < 32; i += width) {
        uint32_t a = 0, b = 0;
        memcpy(&a, (uint8_t*)&first + i, width);
        memcpy(&b, (uint8_t*)&second + i, width);
        int32_t x = unsign ? (int32_t)a : (int32_t)guest_extend(a, width * 8);
        int32_t y = unsign ? (int32_t)b : (int32_t)guest_extend(b, width * 8);
        int32_t result = subtract ? x - y : x + y;
        result = result < min ? min : result > max ? max : result;
        memcpy((uint8_t*)&first + i, &result, width);
    }
    return first;
}
static inline Lane128 vector_polynomial_lane(Lane128 a, Lane128 b, unsigned mask) {
    const poly128_t product = vmull_p64(a.q[mask & 1], b.q[(mask >> 4) & 1]);
    Lane128 result;
    memcpy(&result, &product, sizeof(result));
    return result;
}
static inline Pair256 vector_polynomial(Pair256 a, Pair256 b, unsigned mask) {
    Pair256 result = {vector_polynomial_lane(a.low, b.low, mask),
                      vector_polynomial_lane(a.high, b.high, mask)};
    return result;
}
enum VecFormat { VEC_F16, VEC_F32, VEC_F64, VEC_I32, VEC_TRUNC_I32 };
static inline double vector_number(const uint8_t* src, unsigned i, enum VecFormat format) {
    switch (format) {
    case VEC_F64: {
        double d;
        memcpy(&d, src + 8 * i, 8);
        return d;
    }
    case VEC_F32: {
        float f;
        memcpy(&f, src + 4 * i, 4);
        return f;
    }
    case VEC_F16: {
        _Float16 h;
        memcpy(&h, src + 2 * i, 2);
        return h;
    }
    default: {
        int32_t v;
        memcpy(&v, src + 4 * i, 4);
        return v;
    }
    }
}
static inline void vector_set_number(uint8_t* dst, unsigned i, enum VecFormat format,
                                     double value) {
    switch (format) {
    case VEC_F64:
        memcpy(dst + 8 * i, &value, 8);
        break;
    case VEC_F32: {
        float f = (float)value;
        memcpy(dst + 4 * i, &f, 4);
        break;
    }
    case VEC_F16: {
        _Float16 h = (_Float16)value;
        memcpy(dst + 2 * i, &h, 2);
        break;
    }
    default: {
        if (format == VEC_I32) {
            value = __builtin_roundeven(value);
        }
        uint32_t v = (uint32_t)vector_truncate(value, 32);
        memcpy(dst + 4 * i, &v, 4);
        break;
    }
    }
}
static inline Pair256 vector_convert(Pair256 src, enum VecFormat input, enum VecFormat output,
                                     unsigned count) {
    Pair256 result = {0};
    for (unsigned i = 0; i < count; ++i) {
        vector_set_number((uint8_t*)&result, i, output,
                          vector_number((const uint8_t*)&src, i, input));
    }
    return result;
}
static inline Pair256 vector_blend(Pair256 first, Pair256 second, unsigned width, unsigned select) {
    for (unsigned i = 0; i < 32 / width; ++i) {
        if ((select >> (i % 8)) & 1) {
            memcpy((uint8_t*)&first + i * width, (const uint8_t*)&second + i * width, width);
        }
    }
    return first;
}
static inline Pair256 vector_insert(Pair256 a, Pair256 b, unsigned mask) {
    memcpy(a.low.bytes + 4 * ((mask >> 4) & 3), b.low.bytes + 4 * ((mask >> 6) & 3), 4);
    for (unsigned i = 0; i < 4; ++i) {
        if (mask & (1u << i)) {
            memset(a.low.bytes + 4 * i, 0, 4);
        }
    }
    return a;
}
static inline Lane128 vector_unpack_lane(Lane128 a, Lane128 b, unsigned width, int high) {
    switch (width) {
    case 1: {
        uint8x16_t x = vld1q_u8(a.bytes), y = vld1q_u8(b.bytes);
        return __builtin_bit_cast(Lane128, high ? vzip2q_u8(x, y) : vzip1q_u8(x, y));
    }
    case 2: {
        uint16x8_t x = __builtin_bit_cast(uint16x8_t, a), y = __builtin_bit_cast(uint16x8_t, b);
        return __builtin_bit_cast(Lane128, high ? vzip2q_u16(x, y) : vzip1q_u16(x, y));
    }
    case 4: {
        uint32x4_t x = __builtin_bit_cast(uint32x4_t, a), y = __builtin_bit_cast(uint32x4_t, b);
        return __builtin_bit_cast(Lane128, high ? vzip2q_u32(x, y) : vzip1q_u32(x, y));
    }
    default: {
        uint64x2_t x = vld1q_u64(a.q), y = vld1q_u64(b.q);
        return __builtin_bit_cast(Lane128, high ? vzip2q_u64(x, y) : vzip1q_u64(x, y));
    }
    }
}
static inline Pair256 vector_unpack(Pair256 a, Pair256 b, unsigned width, int high) {
    Pair256 result = {vector_unpack_lane(a.low, b.low, width, high),
                      vector_unpack_lane(a.high, b.high, width, high)};
    return result;
}
static inline int vector_predicate(double a, double b, unsigned predicate) {
    unsigned relation = 8;
    if (a < b) {
        relation = 1;
    } else if (a == b) {
        relation = 2;
    } else if (a > b) {
        relation = 4;
    }
    static const unsigned masks[] = {2, 1, 3, 8, 13, 14, 12, 7, 10, 9, 11, 0, 5, 6, 4, 15};
    return (masks[predicate & 15] & relation) != 0;
}
static inline Pair256 vector_test(Pair256 a, Pair256 b, unsigned mask, unsigned width,
                                  unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += width) {
        unsigned j = (i % 16) / width;
        Lane128* x = i >= 16 ? &a.high : &a.low;
        Lane128* y = i >= 16 ? &b.high : &b.low;
        int result = width == 4 ? vector_predicate(x->f[j], y->f[j], mask)
                                : vector_predicate(x->d[j], y->d[j], mask);
        memset(x->bytes + i % 16, result ? 255 : 0, width);
    }
    return a;
}
static inline Lane128 vector_horizontal_lane(Lane128 a, Lane128 b, unsigned size, int sub) {
    Lane128 result;
    enum VecMath op = sub ? VEC_SUB : VEC_ADD;
    if (size == 8) {
        result.d[0] = guest_double(a.d[0], a.d[1], op);
        result.d[1] = guest_double(b.d[0], b.d[1], op);
    } else {
        for (unsigned i = 0; i < 2; ++i) {
            result.f[i] = guest_float(a.f[2 * i], a.f[2 * i + 1], op);
            result.f[i + 2] = guest_float(b.f[2 * i], b.f[2 * i + 1], op);
        }
    }
    return result;
}
static inline Pair256 vector_horizontal(Pair256 a, Pair256 b, unsigned size, int sub) {
    Pair256 result = {vector_horizontal_lane(a.low, b.low, size, sub),
                      vector_horizontal_lane(a.high, b.high, size, sub)};
    return result;
}
static inline int vector_addend_sign(unsigned signs, unsigned lane) {
    int sign = (signs & 2) ? -1 : 1;
    return ((signs & 4) && (lane & 1)) ? -sign : sign;
}
static inline void vector_fused_lane(Lane128* output, Lane128 a, Lane128 b, Lane128 c,
                                     unsigned size, unsigned bytes, unsigned signs) {
    const int first = (signs & 1) ? -1 : 1;
    if (size == 4) {
        for (unsigned i = 0; i < bytes / 4; ++i) {
            output->f[i] = fmaf(first * a.f[i], b.f[i], vector_addend_sign(signs, i) * c.f[i]);
        }
    } else {
        for (unsigned i = 0; i < bytes / 8; ++i) {
            output->d[i] = fma(first * a.d[i], b.d[i], vector_addend_sign(signs, i) * c.d[i]);
        }
    }
}
static inline Pair256 vector_fused(Pair256 initial, Pair256 a, Pair256 b, Pair256 c, unsigned size,
                                   unsigned bytes, unsigned signs) {
    vector_fused_lane(&initial.low, a.low, b.low, c.low, size, bytes > 16 ? 16 : bytes, signs);
    if (bytes == 32) {
        vector_fused_lane(&initial.high, a.high, b.high, c.high, size, 16, signs);
    }
    return initial;
}
