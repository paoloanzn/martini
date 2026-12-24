#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One fixed-size file, "control", in MARTINI_SCENE_DIR. The director (an x86-64 plugin inside
// the title) is its only writer; the native bridge and the runner only read it. Every
// transition rewrites the whole record. Readers must reject a record whose check differs.
enum SceneStage {
    SceneBoot,
    SceneSetup,
    SceneSettle,
    SceneMeasure,
    SceneShot,
    SceneCleanup,
    SceneDone,
    SceneAborted
};

struct SceneControl {
    uint64_t magic;
    uint64_t sequence;
    uint32_t scene, run;
    uint32_t arm; // 0: pass compiler and tile graph off, 1: as set.
    uint32_t stage;
    uint32_t streams; // Frames to save command streams of, right after a measurement.
    uint32_t failed;  // This run did not set up as written. Never compare it.
    uint64_t check;
};

#define SCENE_MAGIC 0x314e4353544d5253ULL

static inline uint64_t scene_check(const struct SceneControl* c) {
    const uint64_t prime = 1099511628211ULL;
    uint64_t hash = (14695981039346656037ULL ^ c->magic) * prime;
    hash = (hash ^ c->sequence) * prime;
    hash = (hash ^ ((uint64_t)c->scene << 32U | c->run)) * prime;
    hash = (hash ^ ((uint64_t)c->arm << 32U | c->stage)) * prime;
    return (hash ^ ((uint64_t)c->streams << 32U | c->failed)) * prime;
}

#ifdef __cplusplus
}
#endif
