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
// remain valid, synchronous, non-reentrant and nonthrowing. Empty entries are never called.
typedef void (*martini_encode)(void* context, const uint64_t* operands) MARTINI_NOEXCEPT;
#define MARTINI_KIND_COUNT 23
struct MartiniLane;

// One bridge instance, serialized by WinMac's submit_lock. Returns NULL unless
// MARTINI_JIT=1. The lane lives until the native bridge unloads.
struct MartiniLane*
martini_init(const martini_encode handlers[MARTINI_KIND_COUNT]) MARTINI_NOEXCEPT;

// Snapshot the treatment once per serialized submission. Returns 0 for the
// interpreter-only treatment; it never consults or trains the cache.
int martini_submission(struct MartiniLane* lane) MARTINI_NOEXCEPT;

// Cheap rejection before crossing the bridge: tiny segments lose to switch
// dispatch. This is only a filter; the decoder/guards still validate replay.
static inline int martini_worth_probe(const uint64_t* words, size_t count) {
    for (unsigned i = 0; i < 6; ++i) {
        if (count == 0) {
            return 0;
        }
        const uint64_t kind = *words & 65535U;
        const size_t len = (*words >> 16U) & 65535U;
        if (kind == 2 || kind == 6 || kind == 19 || kind == 21) {
            return 0;
        }
        if (len == 0 || len > count) {
            return 0;
        }
        words += len;
        count -= len;
    }
    return count != 0;
}

// Zero means the original loop must process the entire body. Never consumes EndPass.
size_t martini_try_encode(struct MartiniLane* lane,
                          const uint64_t* body,
                          size_t words,
                          void* context) MARTINI_NOEXCEPT;

// A validated span is consumed only when replayed. On a capacity split resume at
// words, after replay OR after the interpreter has processed those same words.
struct MartiniRun {
    size_t words;
    int replayed;
    int more;
    uint64_t fallback_start_ns;
};

enum MartiniEntry { MartiniBegin, MartiniResume, MartiniBound };
struct MartiniRun martini_try_segment(struct MartiniLane* lane,
                                      const uint64_t* body,
                                      size_t words,
                                      void* context,
                                      enum MartiniEntry entry) MARTINI_NOEXCEPT;

// Only for sampled spans, immediately after the last interpreted packet.
void martini_finish_fallback(struct MartiniLane* lane, uint64_t start_ns) MARTINI_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef MARTINI_NOEXCEPT
