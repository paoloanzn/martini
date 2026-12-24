#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "scenario/control.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// The built bridge through its real unix-call ABI, without a window or the title: a clear is
// submitted and presented while control records play the director. The Make target then
// looks at the files the recorder wrote.
typedef uint64_t Word;
typedef int (*Call)(void*);
static Call* calls;
static Word done, errors, gpu;

static void check(BOOL condition, const char* message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(1);
    }
}

static void control(const char* folder, Word sequence, uint32_t stage, uint32_t streams) {
    struct SceneControl c = {.magic = SCENE_MAGIC,
                             .sequence = sequence,
                             .arm = 1,
                             .stage = stage,
                             .streams = streams};
    c.check = scene_check(&c);
    NSString* path = [@(folder) stringByAppendingPathComponent:@"control"];
    // In place, as the director does: the recorder keeps the file open.
    FILE* file = fopen(path.UTF8String, sequence == 1 ? "wb" : "r+b");
    check(file && fwrite(&c, sizeof(c), 1, file) == 1 && fclose(file) == 0, "control file");
}

static void present(Word frame, id<MTLTexture> picture) {
    Word args[12] = {frame, 0, (Word)(__bridge void*)picture};
    check(!calls[3](args), "present");
}

static void clear(id<MTLTexture> target) {
    const float color[] = {1, 0.5f, 0, 1};
    Word stream[54] = {53U << 16U | 5U, (Word)(__bridge void*)target, 0, 1};
    memcpy(stream + 4, color, sizeof(color));
    stream[49] = target.width;
    stream[50] = target.height;
    stream[51] = stream[52] = 1;
    stream[53] = 1U << 16U | 6U;
    Word args[5] = {(Word)stream, 54};
    check(!calls[7](args) && args[2], "submit");
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* folder = getenv("MARTINI_SCENE_DIR");
        check(argc == 2 && folder, "usage: MARTINI_SCENE_DIR=FOLDER bridge-test BRIDGE");
        void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        check(lib && (calls = dlsym(lib, "__wine_unix_call_funcs")), "bridge");
        Word init[128] = {40, 0, (Word)&done, (Word)&errors, (Word)&gpu};
        check(!calls[0](init) && init[1], "init");
        Word made[13] = {2,
                         MTLPixelFormatRGBA8Unorm,
                         64,
                         32,
                         1,
                         1,
                         1,
                         1,
                         MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget,
                         MTLStorageModePrivate};
        check(!calls[9](made) && made[10], "texture");
        id<MTLTexture> target = (__bridge id<MTLTexture>)(void*)made[11];

        control(folder, 1, SceneMeasure, 0);
        present(1, target);
        for (Word frame = 2; frame < 5; ++frame) {
            clear(target);
            present(frame, target);
        }
        control(folder, 2, SceneShot, 1);
        clear(target);
        present(5, target); // Takes up the shot stage.
        clear(target);
        present(6, target);
        clear(target);
        control(folder, 3, SceneDone, 0);
        present(7, target);
        check(!errors, "GPU errors");
    }
    return 0;
}
