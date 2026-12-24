#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define MARTINI_NOEXCEPT noexcept
#else
#define MARTINI_NOEXCEPT
#endif

// Indexed by WinMac wire opcode. The table is copied at initialization; callbacks must
// remain valid, synchronous and nonthrowing. Empty entries force whole-pass fallback.
typedef void (*martini_encode)(void* context, const uint64_t* operands) MARTINI_NOEXCEPT;
#define MARTINI_KIND_COUNT 23
struct MartiniLane;

// One bridge instance, serialized by WinMac's submit_lock. Returns NULL unless
// MARTINI_JIT=1. The lane lives until the native bridge unloads.
struct MartiniLane*
martini_init(const martini_encode handlers[MARTINI_KIND_COUNT]) MARTINI_NOEXCEPT;

// Zero means the original loop must process the entire body. Never consumes EndPass.
size_t martini_try_encode(struct MartiniLane* lane,
                          const uint64_t* body,
                          size_t words,
                          void* context) MARTINI_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef MARTINI_NOEXCEPT
