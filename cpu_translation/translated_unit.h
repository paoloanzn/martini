#pragma once
#include "cpu_translation/guest_registers.h"

// Each translated module exports its guest image identity and function table.
typedef struct {
    uint32_t timestamp, size;
    uint64_t header_hash;
} ImageIdentity;
typedef struct {
    ImageIdentity identity;
    const GuestEntry* entries;
    uint32_t count;
} TranslatedUnit;

// The hybrid launcher loads translated DLLs in the reference runtime. One
// adapter per DLL keeps image bases and dispatch tables independent. The
// standalone launcher uses TranslatedUnit directly and does not include rt.h.
#ifdef MARTINI_DLL_NAME
#include <dlfcn.h>
#include <stddef.h>
#define RT_MULTI 1
#include <rt.h>
_Static_assert(sizeof(GuestCpu) == sizeof(Cpu), "guest CPU layout");
_Static_assert(offsetof(GuestCpu, rip) == offsetof(Cpu, rip), "guest instruction pointer");
_Static_assert(sizeof(ImageIdentity) == sizeof(RtImageId), "image identity layout");

static const GuestEntry* functions;
static unsigned functionCount;
static u8* mappedImage;
static RtEntry exports[16384];
RtImageId rt_image_id;
RtUnit rt_unit = {&mappedImage, exports, &functionCount};

static int dispatchReference(GuestDispatch* dispatch, GuestCpu* cpu, uint64_t address) {
    (void)dispatch;
    rt_dispatch((Cpu*)cpu, address);
    return 0;
}

// RtFn receives just a CPU. A fixed-size arm64 entry identifies the translated
// function without mutating CPU registers or allocating executable memory.
extern const char dllEntries[];
__asm__(".text\n.p2align 3\n_dllEntries:\n.rept 16384\nadr x1, .\nb _enterDll\n.endr\n");
__attribute__((used)) static void enterDll(Cpu* cpu, const char* entry) {
    GuestDispatch dispatch = {mappedImage, dispatchReference, NULL};
    const size_t index = (size_t)(entry - dllEntries) / 8;
    if (functions[index].function(&dispatch, (GuestCpu*)cpu) != 0) {
        rt_trap("translated DLL call failed: " MARTINI_DLL_NAME);
    }
}

static int byAddress(const void* lhs, const void* rhs) {
    const uint32_t a = ((const RtEntry*)lhs)->rva;
    const uint32_t b = ((const RtEntry*)rhs)->rva;
    return (a > b) - (a < b);
}

__attribute__((constructor)) static void attachDll(void) {
    void* handle = dlopen(MARTINI_DLL_PATH, RTLD_NOW | RTLD_LOCAL);
    const TranslatedUnit* unit = handle ? dlsym(handle, "martini_unit") : NULL;
    if (!unit || !unit->entries || !unit->count ||
        unit->count > sizeof(exports) / sizeof(*exports)) {
        fprintf(stderr, "invalid translation: %s\n", MARTINI_DLL_NAME);
        abort();
    }
    memcpy(&rt_image_id, &unit->identity, sizeof(rt_image_id));
    functions = unit->entries;
    functionCount = unit->count;
    for (unsigned i = 0; i < functionCount; ++i) {
        if (!functions[i].function || functions[i].rva >= unit->identity.size) {
            abort();
        }
        exports[i] = (RtEntry){functions[i].rva, (RtFn)(dllEntries + 8 * i), 0};
    }
    qsort(exports, functionCount, sizeof(*exports), byAddress);
    for (unsigned i = 1; i < functionCount; ++i) {
        if (exports[i - 1].rva == exports[i].rva) {
            abort();
        }
    }
    fprintf(stderr, "Martini DLL: %s entries=%u (reference host)\n", MARTINI_DLL_NAME,
            functionCount);
}
#endif
