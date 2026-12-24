#include "scenario/control.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// The built bridge through its real unix-call ABI, without a window or the title: clears are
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

static void control(const char* folder, Word sequence, uint32_t arm, uint32_t stage) {
    struct SceneControl c = {.magic = SCENE_MAGIC,
                             .sequence = sequence,
                             .arm = arm,
                             .stage = stage,
                             .streams = stage == SceneShot ? 1 : 0};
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

static void clear(Word* pass, id<MTLTexture> target) {
    const float color[] = {1, 0.5f, 0, 1};
    pass[0] = 53U << 16U | 5U;
    pass[1] = (Word)(__bridge void*)target;
    pass[3] = 1;
    memcpy(pass + 4, color, sizeof(color));
    pass[49] = target.width;
    pass[50] = target.height;
    pass[51] = pass[52] = 1;
    pass[53] = 1U << 16U | 6U;
}

// Two full clears in a row: the tile graph can drop the first one's store.
static Word draw(id<MTLTexture> target) {
    Word stream[109] = {0};
    clear(stream, target);
    stream[54] = 1U << 16U | 2U;
    clear(stream + 55, target);
    Word args[5] = {(Word)stream, 109};
    check(!calls[7](args) && args[2], "submit");
    return args[3];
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

        // Six submissions with the arm on, then three with it off. The Make target counts
        // the rewrites in the trace.
        control(folder, 1, 1, SceneMeasure);
        present(1, target);
        for (Word frame = 2; frame < 5; ++frame) {
            draw(target);
            present(frame, target);
        }
        control(folder, 2, 1, SceneShot);
        draw(target);
        present(5, target); // Takes up the shot stage.
        draw(target);
        present(6, target);
        draw(target);
        control(folder, 3, 0, SceneSettle);
        present(7, target);
        Word last = 0;
        for (Word frame = 8; frame < 11; ++frame) {
            last = draw(target);
            present(frame, target);
        }
        Word wait[3] = {last, 5000};
        check(!calls[8](wait) && wait[2] >= last, "wait");
        check(!errors, "GPU errors");
    }
    return 0;
}
