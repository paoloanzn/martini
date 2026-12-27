#pragma once
#include "cpu_translation/guest_registers.h"

// SSE4.2 packed string controls select width, signedness, aggregation,
// polarity, then either mask expansion or the direction of index search.
typedef struct {
    int32_t elements[16];
    unsigned length;
} GuestString;
static inline int32_t guest_character(Lane128 lane, unsigned i, unsigned mode) {
    uint16_t u = lane.bytes[i];
    if (mode & 1) {
        memcpy(&u, lane.bytes + 2 * i, 2);
    }
    int32_t value = u;
    if (mode & 2) {
        value = (mode & 1) ? (int16_t)u : (int8_t)u;
    }
    return value;
}
static inline GuestString guest_string(Lane128 lane, uint64_t count, unsigned mode,
                                       int explicit_length, int wide) {
    unsigned n = (mode & 1) ? 8 : 16;
    GuestString text = {{0}, n};
    for (unsigned i = 0; i < n; ++i) {
        int32_t value = guest_character(lane, i, mode);
        text.elements[i] = value;
        if (!explicit_length && !value && text.length == n) {
            text.length = i;
        }
    }
    if (explicit_length) {
        int64_t number = wide ? (int64_t)count : (int32_t)count;
        uint64_t size = number < 0 ? 0 - (uint64_t)number : (uint64_t)number;
        text.length = size < n ? (unsigned)size : n;
    }
    return text;
}
static inline int guest_ordered_match(const GuestString* a, const GuestString* b, unsigned i,
                                      unsigned n) {
    for (unsigned j = 0; j < a->length && i + j < n; ++j) {
        if (i + j >= b->length || a->elements[j] != b->elements[i + j]) {
            return 0;
        }
    }
    return 1;
}
static inline int guest_set_match(const GuestString* a, const GuestString* b, unsigned i,
                                  unsigned kind) {
    const int32_t value = b->elements[i];
    if (kind == 1) {
        for (unsigned j = 1; j < a->length; j += 2) {
            if (a->elements[j - 1] <= value && value <= a->elements[j]) {
                return 1;
            }
        }
    } else {
        for (unsigned j = 0; j < a->length; ++j) {
            if (a->elements[j] == value) {
                return 1;
            }
        }
    }
    return 0;
}
static inline int guest_string_match(const GuestString* a, const GuestString* b, unsigned i,
                                     unsigned n, unsigned kind) {
    if (kind == 2) {
        if (i >= a->length || i >= b->length) {
            return i >= a->length && i >= b->length;
        }
        return a->elements[i] == b->elements[i];
    }
    if (kind == 3) {
        return guest_ordered_match(a, b, i, n);
    }
    if (i >= b->length) {
        return 0;
    }
    return guest_set_match(a, b, i, kind);
}
static inline void guest_string_result(GuestCpu* c, unsigned mode, unsigned n, unsigned bits,
                                       int mask) {
    if (!mask) {
        c->r[1] = bits ? ((mode & 64) ? 31 - __builtin_clz(bits) : __builtin_ctz(bits)) : n;
    } else if (mode & 64) {
        for (unsigned i = 0; i < 16; ++i) {
            c->x[0].bytes[i] = (bits >> (i * n / 16)) & 1 ? 255 : 0;
        }
    } else {
        c->x[0].q[0] = bits;
        c->x[0].q[1] = 0;
    }
}
static inline unsigned guest_compare_strings(GuestCpu* c, Lane128 x, Lane128 y, unsigned mode,
                                             int explicit_length, int wide, int mask) {
    GuestString a = guest_string(x, c->r[0], mode, explicit_length, wide);
    GuestString b = guest_string(y, c->r[2], mode, explicit_length, wide);
    unsigned n = (mode & 1) ? 8 : 16;
    unsigned bits = 0;
    for (unsigned i = 0; i < n; ++i) {
        bits |= (unsigned)guest_string_match(&a, &b, i, n, (mode >> 2) & 3) << i;
    }
    if (mode & 16) {
        bits ^= (1u << ((mode & 32) ? b.length : n)) - 1;
    }
    guest_string_result(c, mode, n, bits, mask);
    return (bits ? GUEST_CARRY : 0) | (a.length < n ? GUEST_SIGN : 0) |
           (b.length < n ? GUEST_ZERO : 0) | ((bits & 1) ? GUEST_OVERFLOW : 0);
}
