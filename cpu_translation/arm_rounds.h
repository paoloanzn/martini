#pragma once
#include "cpu_translation/guest_registers.h"

#include <arm_neon.h>

// AES-NI applies the supplied round key last. Arm's AESE/AESD apply it first,
// so use a zero input key, do the column operation, then XOR the guest key.
static inline Lane128 guest_round(Lane128 state, Lane128 key, int inverse, int last) {
    const uint8x16_t zero = vdupq_n_u8(0);
    uint8x16_t value = vld1q_u8(state.bytes);
    if (inverse) {
        value = vaesdq_u8(value, zero);
        if (!last) {
            value = vaesimcq_u8(value);
        }
    } else {
        value = vaeseq_u8(value, zero);
        if (!last) {
            value = vaesmcq_u8(value);
        }
    }
    vst1q_u8(state.bytes, veorq_u8(value, vld1q_u8(key.bytes)));
    return state;
}
static inline Lane128 guest_inverse_columns(Lane128 input) {
    vst1q_u8(input.bytes, vaesimcq_u8(vld1q_u8(input.bytes)));
    return input;
}
static inline Lane128 guest_key_step(Lane128 input, uint8_t constant) {
    // Select SubWord and RotWord of input words one and three, accounting for ShiftRows.
    static const uint8_t select[16] = {4, 1, 14, 11, 1, 14, 11, 4, 12, 9, 6, 3, 9, 6, 3, 12};
    uint8x16_t sub = vaeseq_u8(vld1q_u8(input.bytes), vdupq_n_u8(0));
    vst1q_u8(input.bytes, vqtbl1q_u8(sub, vld1q_u8(select)));
    input.bytes[4] ^= constant;
    input.bytes[12] ^= constant;
    return input;
}
