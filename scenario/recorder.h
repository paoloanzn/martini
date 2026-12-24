#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// The bridge's side of a scene session. Inert unless MARTINI_SCENE_DIR names a folder; then
// it follows the director's control file and writes frames.csv, pictures and streams there.
#ifdef __cplusplus
extern "C" {
#endif

// What Metal says about a texture a stream names. No contents, ever.
struct SceneTexture {
    uint64_t handle, resource;
    uint32_t type, format, width, height, depth, levels, layers, samples;
    uint32_t storage, usage;
    uint32_t flags; // SceneTextureFlag
    uint32_t reserved;
};
enum SceneTextureFlag {
    SceneTextureOfBuffer = 1,
    SceneTextureView = 2,
    SceneTextureShared = 4,
    SceneTextureAliasable = 8,
    SceneTexturePlaced = 16
};

// A stream file is this header, then for each submission a SceneSubmission, its textures and
// its words. All little-endian and 8-byte aligned.
#define SCENE_STREAM_MAGIC 0x314d525453524d4dULL
struct SceneSubmission {
    uint64_t magic, frame, words;
    uint32_t textures, reserved;
};

// -1 without a session, else the arm the current run measures.
int scene_arm(void);

// Serialized by WinMac's submit_lock.
void scene_submitted(const uint64_t* words, uint64_t count);
bool scene_wants_stream(void);
void scene_stream(const uint64_t* words,
                  uint64_t count,
                  const struct SceneTexture* textures,
                  uint32_t texture_count);

// Texture handles the stream names in render passes, copies, clears and upscales, each once.
// Returns how many there are and stores at most `room` of them.
size_t scene_textures(const uint64_t* words, uint64_t count, uint64_t* handles, size_t room);

// Presenting thread. gpu_ns is WinMac's running total, which it resets now and then.
bool scene_wants_picture(void);
void scene_picture(const uint8_t* bgra, uint32_t width, uint32_t height, size_t row_bytes);
void scene_presented(uint64_t frame, uint64_t gpu_ns);

#ifdef __cplusplus
}
#endif
