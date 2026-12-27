#pragma once
#include <stdint.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif
// x86 register order. Keep the CPU prefix binary-compatible with the reference's Cpu.
typedef union {
    uint8_t bytes[16];
    uint64_t q[2];
    float f[4];
    double d[2];
} Lane128;
typedef struct GuestCpu {
    uint64_t r[16];
    Lane128 x[16], high[16];
    uint64_t gs, rip;
} GuestCpu;
typedef struct GuestDispatch GuestDispatch;
typedef int (*GuestCall)(GuestDispatch*, GuestCpu*, uint64_t);
// These optional services are shared by all translated modules of one host.
// A bare dispatcher can still run code that does not resume or track stores.
typedef int (*GuestBody)(GuestDispatch*, GuestCpu*, uint64_t);
typedef struct {
    uint64_t start, length;
    uint8_t *slots, *chunks;
} GuestDescriptorMarks;
typedef struct {
    int (*frame)(GuestDispatch*, GuestCpu*, GuestBody);
    GuestCall resume;
    int (*divide)(GuestDispatch*, GuestCpu*, int);
    const GuestDescriptorMarks* descriptors;
} GuestServices;
struct GuestDispatch {
    uint8_t* image;
    GuestCall call;
    void* host;
#ifdef __cplusplus
    GuestServices* services = nullptr;
#else
    GuestServices* services;
#endif
};
enum { GUEST_NOT_CONTINUATION = -6 };
static inline int guest_divide_fault(GuestDispatch* d, GuestCpu* c, uint64_t ip, int overflow) {
    c->rip = ip;
    return d->services && d->services->divide ? d->services->divide(d, c, overflow) : -4;
}
static inline void guest_mark_descriptor(GuestDispatch* d, uint64_t address) {
    if (!d->services) {
        return;
    }
    const GuestDescriptorMarks* marks =
        __atomic_load_n(&d->services->descriptors, __ATOMIC_ACQUIRE);
    if (marks && address - marks->start < marks->length) {
        uint64_t offset = address - marks->start;
        __atomic_store_n(marks->slots + (offset >> 5), 1, __ATOMIC_RELEASE);
        __atomic_store_n(marks->chunks + (offset >> 12), 1, __ATOMIC_RELEASE);
    }
}
typedef int (*GuestFunction)(GuestDispatch*, GuestCpu*);
typedef struct {
    uint32_t rva;
    GuestFunction function;
} GuestEntry;

enum {
    GUEST_CARRY = 1,
    GUEST_ZERO = 2,
    GUEST_SIGN = 4,
    GUEST_OVERFLOW = 8,
    GUEST_PARITY = 16,
    GUEST_AUXILIARY = 32
};
static inline unsigned guest_pack_flags(unsigned flags) {
    return 0x202u | (flags & 1) | ((flags & 6) << 5) | ((flags & 8) << 8) | ((flags & 16) >> 2) |
           ((flags & 32) >> 1);
}
static inline unsigned guest_unpack_flags(uint64_t image) {
    return (image & 1) | ((image >> 5) & 6) | ((image >> 8) & 8) | ((image << 2) & 16) |
           ((image << 1) & 32);
}
// CPUID as exposed by the reference host. Register order here is EAX/EBX/ECX/EDX.
typedef struct {
    uint32_t leaf, sub, values[4];
} GuestLeaf;
static inline void guest_cpuid(GuestCpu* c) {
    static const GuestLeaf leaves[] = {
        {0, 0, {0x10, 0x68747541, 0x444d4163, 0x69746e65}},
        {1, 0, {0x00870f10, 0x100800, 0x7ed8320b, 0x178bfbff}},
        {6, 0, {4}},
        {7, 0, {0, 0x219c05a9, 0x400004}},
        {11, 0, {1, 2, 0x100}},
        {11, 1, {4, 16, 0x201}},
        {13, 0, {7, 0x340, 0x340}},
        {13, 1, {15}},
        {13, 2, {0x100, 0x240}},
        {0x80000000, 0, {0x8000001f, 0x68747541, 0x444d4163, 0x69746e65}},
        {0x80000001, 0, {0x00870f10, 0, 0x75c237fb, 0x2fd3fbff}},
        {0x80000007, 0, {0, 0, 0, 256}},
        {0x80000008, 0, {0x3030, 0, 0x400f}}};
    static const char brand[48] = "AMD Custom APU (Xbox Series X, Zen 2 emulated)";
    uint32_t query = (uint32_t)c->r[0];
    uint32_t sub = (query == 7 || query == 11 || query == 13) ? (uint32_t)c->r[1] : 0;
    uint32_t values[4] = {0};
    for (size_t i = 0; i < sizeof(leaves) / sizeof(*leaves); ++i) {
        if (leaves[i].leaf == query && leaves[i].sub == sub) {
            memcpy(values, leaves[i].values, 16);
            break;
        }
    }
    if (query >= 0x80000002 && query <= 0x80000004) {
        memcpy(values, brand + 16 * (query - 0x80000002), 16);
    }
    c->r[0] = values[0];
    c->r[3] = values[1];
    c->r[1] = values[2];
    c->r[2] = values[3];
}
static inline uint64_t guest_mask(unsigned bits) {
    return UINT64_MAX >> (64 - bits);
}
static inline uint64_t guest_extend(uint64_t a, unsigned bits) {
    const uint64_t sign = UINT64_C(1) << (bits - 1);
    return ((a & guest_mask(bits)) ^ sign) - sign;
}
static inline uint64_t guest_plain_load(uint64_t p, unsigned bits) {
    uint64_t value = 0;
    memcpy(&value, (const void*)(uintptr_t)p, bits / 8);
    return value;
}
static inline void guest_plain_store(uint64_t p, unsigned bits, uint64_t value) {
    memcpy((void*)(uintptr_t)p, &value, bits / 8);
}
// x86 orders scalar accesses to shared memory. Arm acquire/release instructions
// require natural alignment; use a fence on the unaligned memcpy path instead.
static inline uint64_t guest_acquire(uint64_t p, unsigned bits) {
    if (__builtin_expect((p & (bits / 8 - 1)) != 0, 0)) {
        uint64_t result = guest_plain_load(p, bits);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        return result;
    }
    switch (bits) {
    case 8:
        return __atomic_load_n((const uint8_t*)p, __ATOMIC_ACQUIRE);
    case 16:
        return __atomic_load_n((const uint16_t*)p, __ATOMIC_ACQUIRE);
    case 32:
        return __atomic_load_n((const uint32_t*)p, __ATOMIC_ACQUIRE);
    case 64:
        return __atomic_load_n((const uint64_t*)p, __ATOMIC_ACQUIRE);
    default:
        __builtin_unreachable();
    }
}
static inline void guest_release(uint64_t p, unsigned bits, uint64_t value) {
    if (__builtin_expect((p & (bits / 8 - 1)) != 0, 0)) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        guest_plain_store(p, bits, value);
        return;
    }
    switch (bits) {
    case 8:
        __atomic_store_n((uint8_t*)p, (uint8_t)value, __ATOMIC_RELEASE);
        break;
    case 16:
        __atomic_store_n((uint16_t*)p, (uint16_t)value, __ATOMIC_RELEASE);
        break;
    case 32:
        __atomic_store_n((uint32_t*)p, (uint32_t)value, __ATOMIC_RELEASE);
        break;
    case 64:
        __atomic_store_n((uint64_t*)p, value, __ATOMIC_RELEASE);
        break;
    default:
        __builtin_unreachable();
    }
}
static inline uint64_t guest_load(uint64_t p, unsigned bits) {
#ifdef RT_TSO_ALL
    return guest_acquire(p, bits);
#else
    return guest_plain_load(p, bits);
#endif
}
static inline void guest_store(uint64_t p, unsigned bits, uint64_t value) {
#ifdef RT_TSO_ALL
    guest_release(p, bits, value);
#else
    guest_plain_store(p, bits, value);
#endif
}
// Host/test calls that populate the integer and floating banks independently.
// A full callback instead borrows the current guest stack via Host::invokeAddress.
static inline uint64_t guest_call_win64(GuestDispatch* d, uint32_t rva, uint64_t a, uint64_t b,
                                        uint64_t third, uint64_t fourth, double x, double y,
                                        double z, Lane128* xmm0) {
    static __thread uint8_t stack[1 << 20] __attribute__((aligned(16)));
    GuestCpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    cpu.r[4] = (uint64_t)(uintptr_t)(stack + sizeof(stack) - 0x48);
    guest_store(cpu.r[4], 64, 0);
    cpu.r[1] = a;
    cpu.r[2] = b;
    cpu.r[8] = third;
    cpu.r[9] = fourth;
    cpu.x[0].d[0] = x;
    cpu.x[1].d[0] = y;
    cpu.x[2].d[0] = z;
    d->call(d, &cpu, (uint64_t)(uintptr_t)(d->image + rva));
    if (xmm0) {
        *xmm0 = cpu.x[0];
    }
    return cpu.r[0];
}
static inline void guest_enter(GuestCpu* c, unsigned bytes, unsigned level) {
    c->r[4] -= 8;
    guest_store(c->r[4], 64, c->r[5]);
    uint64_t frame = c->r[4];
    for (unsigned i = 1; i < level; ++i) {
        c->r[5] -= 8;
        c->r[4] -= 8;
        guest_store(c->r[4], 64, guest_load(c->r[5], 64));
    }
    if (level) {
        c->r[4] -= 8;
        guest_store(c->r[4], 64, frame);
    }
    c->r[5] = frame;
    c->r[4] -= bytes;
}
static inline unsigned guest_logic(uint64_t result, unsigned bits) {
    const uint64_t v = result & guest_mask(bits);
    return (v == 0) * GUEST_ZERO + ((v >> (bits - 1)) & 1) * GUEST_SIGN +
           (!__builtin_parity((unsigned char)v)) * GUEST_PARITY;
}
static inline unsigned guest_arithmetic(uint64_t a, uint64_t b, uint64_t result, unsigned bits,
                                        int subtract) {
    const uint64_t mask = guest_mask(bits), sign = UINT64_C(1) << (bits - 1);
    const uint64_t signs = subtract ? (a ^ b) : ~(a ^ b);
    const unsigned carry = subtract ? (a & mask) < (b & mask) : (result & mask) < (a & mask);
    return guest_logic(result, bits) | carry | (((a ^ b ^ result) & 16) != 0) * GUEST_AUXILIARY |
           ((signs & (a ^ result) & sign) != 0) * GUEST_OVERFLOW;
}
static inline uint64_t guest_carry(uint64_t a, uint64_t b, unsigned bits, int subtract,
                                   unsigned* flags) {
    const uint64_t mask = guest_mask(bits);
    const unsigned carry = *flags & GUEST_CARRY;
    a &= mask;
    b &= mask;
    uint64_t result = (subtract ? a - b - carry : a + b + carry) & mask;
    unsigned out = guest_arithmetic(a, b, result, bits, subtract);
    if (carry && (subtract ? a == b : result == a)) {
        out |= GUEST_CARRY;
    }
    *flags = out;
    return result;
}
static inline uint64_t guest_rotate(uint64_t value, uint64_t count, unsigned bits, int left,
                                    unsigned* flags) {
    count &= bits == 64 ? 63 : 31;
    count %= bits;
    if (!count) {
        return value;
    }
    value &= guest_mask(bits);
    unsigned distance = left ? count : bits - count;
    uint64_t result = ((value << distance) | (value >> (bits - distance))) & guest_mask(bits);
    unsigned high = (unsigned)(result >> (bits - 1));
    unsigned carry = left ? result & 1 : high;
    unsigned overflow = high ^ (left ? carry : (result >> (bits - 2)) & 1);
    *flags = (*flags & ~(GUEST_CARRY | GUEST_OVERFLOW)) | carry | (overflow * GUEST_OVERFLOW);
    return result;
}
static inline unsigned guest_multiply_flags(uint64_t a, uint64_t b, unsigned bits) {
    const __int128 full = (__int128)(int64_t)guest_extend(a, bits) * (int64_t)guest_extend(b, bits);
    const int64_t truncated = (int64_t)guest_extend((uint64_t)full, bits);
    return full != truncated ? (GUEST_CARRY | GUEST_OVERFLOW) : 0;
}
static inline uint64_t guest_shift(uint64_t value, uint64_t count, unsigned bits,
                                   unsigned operation, unsigned* flags) {
    count &= bits == 64 ? 63 : 31;
    if (count == 0) {
        return value;
    }
    const unsigned left = operation == 0;
    const uint64_t operand = operation == 2 ? guest_extend(value, bits) : value;
    const uint64_t result = left             ? operand << count
                            : operation == 2 ? (uint64_t)((int64_t)operand >> count)
                                             : operand >> count;
    const unsigned carry =
        left ? (count <= bits ? (operand >> (bits - count)) & 1 : 0) : (operand >> (count - 1)) & 1;
    const unsigned overflow = left             ? ((result >> (bits - 1)) ^ carry) & 1
                              : operation == 1 ? (value >> (bits - 1)) & 1
                                               : 0;
    *flags = guest_logic(result, bits) | carry | (overflow * GUEST_OVERFLOW);
    return result;
}
static inline uint64_t guest_low_bit(uint64_t a, unsigned bits, unsigned op, unsigned* flags) {
    a &= guest_mask(bits);
    uint64_t result = op == 0 ? a & (a - 1) : op == 1 ? a ^ (a - 1) : a & (0ULL - a);
    *flags = guest_logic(result, bits) | ((op == 2 ? a != 0 : a == 0) * GUEST_CARRY);
    return result;
}
static inline uint64_t guest_rorx(uint64_t a, unsigned bits, unsigned count) {
    count &= bits - 1;
    return ((a >> count) | (a << ((bits - count) & (bits - 1)))) & guest_mask(bits);
}
static inline uint64_t guest_count(uint64_t a, unsigned bits, int leading, unsigned* flags) {
    a &= guest_mask(bits);
    if (!a) {
        *flags = GUEST_CARRY;
        return bits;
    }
    unsigned result = leading ? __builtin_clzll(a) - 64 + bits : (unsigned)__builtin_ctzll(a);
    *flags = result ? 0 : GUEST_ZERO;
    return result;
}
static inline uint64_t guest_zero_high(uint64_t value, uint64_t index, unsigned bits,
                                       unsigned* flags) {
    index &= 255;
    if (index < bits) {
        value &= (UINT64_C(1) << index) - 1;
    }
    *flags = guest_logic(value, bits) | (index >= bits ? GUEST_CARRY : 0);
    return value;
}
static inline uint64_t guest_bit(uint64_t a, uint64_t index, unsigned bits, int op,
                                 unsigned* flags) {
    uint64_t mask = UINT64_C(1) << (index & (bits - 1));
    *flags = (*flags & ~GUEST_CARRY) | ((a & mask) != 0);
    switch (op) {
    case 1:
        return a | mask;
    case 2:
        return a & ~mask;
    case 3:
        return a ^ mask;
    default:
        return a;
    }
}
static inline uint64_t guest_extract(uint64_t a, uint64_t control, unsigned bits, unsigned* flags) {
    const unsigned start = control & 255, length = (control >> 8) & 255;
    uint64_t result = start >= bits ? 0 : (a >> start);
    if (length < bits) {
        result &= (UINT64_C(1) << length) - 1;
    }
    *flags = guest_logic(result, bits);
    return result;
}
static inline uint64_t guest_double_shift(uint64_t a, uint64_t b, unsigned count, unsigned bits,
                                          int left, unsigned* flags) {
    count &= bits == 64 ? 63 : 31;
    if (!count || count >= bits) {
        return a;
    }
    const uint64_t mask = guest_mask(bits);
    a &= mask;
    b &= mask;
    unsigned carry = (a >> (left ? bits - count : count - 1)) & 1;
    uint64_t result =
        left ? (a << count) | (b >> (bits - count)) : (a >> count) | (b << (bits - count));
    result &= mask;
    unsigned overflow = ((a ^ result) >> (bits - 1)) & 1;
    *flags = guest_logic(result, bits) | carry | (overflow * GUEST_OVERFLOW);
    return result;
}
static inline uint64_t guest_scatter_bits(uint64_t a, uint64_t mask, int deposit) {
    uint64_t result = 0;
    for (uint64_t bit = 1; mask; bit <<= 1) {
        uint64_t chosen = mask & -mask;
        if (a & (deposit ? bit : chosen)) {
            result |= deposit ? chosen : bit;
        }
        mask &= mask - 1;
    }
    return result;
}
static inline uint64_t guest_scan(uint64_t a, uint64_t previous, int reverse, unsigned* flags) {
    *flags = (*flags & ~GUEST_ZERO) | ((a == 0) * GUEST_ZERO);
    if (!a) {
        return previous;
    }
    return reverse ? 63 - __builtin_clzll(a) : __builtin_ctzll(a);
}
static inline uint64_t guest_adcx(uint64_t a, uint64_t b, unsigned bits, unsigned flag,
                                  unsigned* flags) {
    unsigned __int128 full = (unsigned __int128)a + b + ((*flags & flag) != 0);
    *flags = (*flags & ~flag) | (((full >> bits) & 1) * flag);
    return (uint64_t)full & guest_mask(bits);
}
static inline void guest_compare_dwords(GuestCpu* c, uint64_t address, unsigned* flags) {
    uint64_t expected = (c->r[2] << 32) | (uint32_t)c->r[0];
    uint64_t next = (c->r[1] << 32) | (uint32_t)c->r[3];
    int equal = __atomic_compare_exchange_n((uint64_t*)(uintptr_t)address, &expected, next, 0,
                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    *flags = (*flags & ~GUEST_ZERO) | (equal * GUEST_ZERO);
    if (!equal) {
        c->r[0] = (uint32_t)expected;
        c->r[2] = expected >> 32;
    }
}
static inline int guest_compare_pair(GuestCpu* c, uint64_t address, unsigned* flags) {
    if (!address || (address & 15)) {
        return -5;
    }
    unsigned __int128 expected = ((unsigned __int128)c->r[2] << 64) | c->r[0];
    unsigned __int128 next = ((unsigned __int128)c->r[1] << 64) | c->r[3];
    int equal = __atomic_compare_exchange_n((unsigned __int128*)(uintptr_t)address, &expected, next,
                                            0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    *flags = (*flags & ~GUEST_ZERO) | (equal * GUEST_ZERO);
    if (!equal) {
        c->r[0] = (uint64_t)expected;
        c->r[2] = expected >> 64;
    }
    return 0;
}
static inline int guest_divide_byte(GuestCpu* c, uint8_t divisor, int isSigned) {
    if (!divisor) {
        return -1;
    }
    int a = isSigned ? (int16_t)c->r[0] : (uint16_t)c->r[0];
    int b = isSigned ? (int8_t)divisor : divisor;
    int quotient = a / b;
    if (isSigned ? (int8_t)quotient != quotient : (uint8_t)quotient != quotient) {
        return -1;
    }
    c->r[0] = (c->r[0] & ~65535ULL) | ((uint8_t)(a % b) << 8) | (uint8_t)quotient;
    return 0;
}
static inline int guest_divide(GuestCpu* c, uint64_t divisor, unsigned bits, int isSigned) {
    if (!divisor) {
        return -1;
    }
    const uint64_t mask = guest_mask(bits);
    unsigned __int128 full = ((unsigned __int128)(c->r[2] & mask) << bits) | (c->r[0] & mask);
    unsigned __int128 quotient;
    uint64_t remainder;
    if (isSigned) {
        __int128 top = (__int128)(int64_t)guest_extend(c->r[2], bits);
        __int128 dividend = top * ((__int128)1 << bits) + (c->r[0] & mask);
        int64_t by = (int64_t)guest_extend(divisor, bits);
        if (by == -1 && full == ((unsigned __int128)1 << (bits * 2 - 1))) {
            return -1;
        }
        const __int128 result = dividend / by;
        if (result != (int64_t)guest_extend(result, bits)) {
            return -1;
        }
        quotient = result;
        remainder = dividend % by;
    } else {
        quotient = full / divisor;
        remainder = full % divisor;
        if (quotient > mask) {
            return -1;
        }
    }
    const uint64_t keep = bits < 32 ? ~mask : 0;
    c->r[0] = (c->r[0] & keep) | (quotient & mask);
    c->r[2] = (c->r[2] & keep) | (remainder & mask);
    return 0;
}
static inline void guest_multiply(GuestCpu* c, uint64_t b, unsigned bits, int isSigned,
                                  unsigned* flags) {
    const uint64_t mask = guest_mask(bits);
    const uint64_t a = c->r[0] & mask;
    unsigned __int128 result = (unsigned __int128)a * b;
    if (isSigned) {
        result = (__int128)(int64_t)guest_extend(a, bits) * (int64_t)guest_extend(b, bits);
    }
    const uint64_t upper = (result >> bits) & mask;
    *flags = isSigned ? guest_multiply_flags(a, b, bits)
             : upper  ? (GUEST_CARRY | GUEST_OVERFLOW)
                      : 0;
    if (bits == 8) {
        c->r[0] = (c->r[0] & ~65535ULL) | (result & 65535);
        return;
    }
    const uint64_t keep = bits < 32 ? ~mask : 0;
    c->r[0] = (c->r[0] & keep) | (result & mask);
    c->r[2] = (c->r[2] & keep) | upper;
}
#ifdef __cplusplus
}
static_assert(sizeof(GuestCpu) == 656);
#endif
