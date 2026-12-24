#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Off is the zero-initialized state. Verify forces legal alternatives for differential tests.
enum TileMode { TileOff, TileObserve, TileAdaptive, TileVerify };
enum TileRewrite { TileOriginal, TileDiscard, TileFinishWire };
struct TileRegion {
    uint64_t from, to; // Header offsets in this submission only. Never cached.
    uint32_t rewrite, colors;
};

// Called synchronously after structural proof. Metal validates live allocation, formats,
// frame-generation side effects etc. Zero vetoes; otherwise return a nonzero format key.
typedef uint64_t (*TileGuard)(const struct TileRegion* region, const uint64_t* words);

enum TileReason {
    TileDrain = 1,
    TileMalformed = 2,
    TileSideEffect = 4,
    TileSplit = 8,
    TileAttachment = 16,
    TileAdjacency = 32,
    TileIdentity = 64,
    TileLimit = 128,
    TileProjection = 256,
    TileSnapshot = 512,
    TileStorage = 1024,
    TileFormat = 2048,
    TileAlias = 4096,
    TilePipeline = 8192,
    TileFallback = 16384,
    TileSkipped = 32768
};
void tile_reject(uint32_t reason);
uint32_t tile_reasons(void);
struct TilePlan {
    struct TileRegion region;
    uint64_t key, ticket;
    bool optimized;
};

enum TileMode tile_mode(const char* setting);
struct TilePlan
tile_compile(const uint64_t* words, uint64_t count, enum TileMode mode, TileGuard guard);
// Safe on a completion thread. Feedback belongs to the immutable plan, not the current mode.
void tile_feedback(
    struct TilePlan plan, uint64_t serial, double start, double end, bool valid, bool fault);

#ifdef __cplusplus
}
#endif
