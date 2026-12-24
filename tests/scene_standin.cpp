// A stand-in for the title, to test the plugin under Wine without any game code or data.
// Built twice: with STANDIN_IMAGE as a DLL of the title's size and nothing else, and without
// it as the program that fills that image with stubs and runs script threads over it.
#ifdef STANDIN_IMAGE
extern "C" __declspec(dllexport) char standin_space[0xb060000];
char standin_space[0xb060000];
#else

#include "scenario/control.h"
#include "scenario/director.h"
#include "scenario/plan.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <windows.h>

extern "C" unsigned long _tls_index;

namespace {

using namespace martini::scene;

using Bytes = unsigned char*;
struct Context {
    std::uint64_t* arguments;
    std::uint64_t* result;
    std::int32_t count, reserved;
};
struct Task {
    std::uint64_t* object;
    int ready;
};

thread_local volatile char tls_room[0x4000];

constexpr std::uint32_t first_token = 100;
constexpr std::uint32_t ped_record = 5, vehicle_record = 7;

Bytes image;
std::map<std::string, int> calls;
std::array<Task, 256> tasks{};
int task_count = 0;
int frame = 0;
int running_unpins = 0, wrong_tokens = 0, alive = 0;
alignas(16) std::array<std::uint64_t, 256> slots{};
alignas(16) std::array<unsigned char, 0x2000> heap{};
std::array<unsigned char, 0x200> capable{}, incapable{}; // Script programs.
Bytes current_program;

template <typename T> void put(Bytes at, T value) {
    std::memcpy(at, &value, sizeof(value));
}

std::uint64_t create(const Context& context, std::uint32_t record) {
    wrong_tokens += context.arguments[13] != first_token + record || context.count != 14;
    auto* object = new std::uint64_t[8]{};
    object[2] = 3U << 16U; // Running.
    return reinterpret_cast<std::uint64_t>(object);
}

void serve(Context* context, std::uint64_t index) {
    const auto& function = native::all[index];
    const std::string name = function.name;
    ++calls[name];
    std::uint64_t answer = 1;
    if (name == native::frame_count.name) {
        answer = static_cast<std::uint64_t>(frame);
    } else if (name == native::switching.name) {
        answer = 0;
    } else if (name == native::create_ped.name) {
        answer = create(*context, ped_record);
    } else if (name == native::create_vehicle.name) {
        answer = create(*context, vehicle_record);
    } else if (name == native::remove.name) {
        --alive;
    }
    context->result[0] = answer;
}

void pin(std::uint64_t* holder, std::uint64_t* object) {
    tasks[task_count] = {object, frame + 3};
    slots[task_count] = reinterpret_cast<std::uint64_t>(object) | 1ULL << 56U;
    holder[0] = 0x80000000U | static_cast<std::uint32_t>(task_count++) << 4U | 2U;
}

void unpin(std::uint64_t* holder) {
    const auto slot = holder[0] >> 4U & 0xffffffU;
    running_unpins += (tasks[slot].object[2] >> 16U & 0xffU) != 5;
    slots[slot] = 0;
}

std::uint64_t program_of(std::uint64_t) {
    return reinterpret_cast<std::uint64_t>(current_program);
}

// The collector moves every task each frame; finished ones carry an entity.
void collect() {
    for (int i = 0; i < task_count; ++i) {
        if (slots[i] == 0) {
            continue;
        }
        auto* moved = new std::uint64_t[8];
        std::memcpy(moved, tasks[i].object, 64);
        std::memset(tasks[i].object, 0xcc, 64);
        if (tasks[i].ready == frame) {
            moved[2] = 5U << 16U;
            moved[5] = 0x1000U + static_cast<unsigned>(i);
            moved[6] = 1;
            ++alive;
        }
        tasks[i].object = moved;
        slots[i] = reinterpret_cast<std::uint64_t>(moved) | 1ULL << 56U;
    }
}

// The title's own prologue, a call to `target(rcx, index)`, and the id behind the return.
void stub(std::uint32_t rva, const void* target, std::uint64_t index, std::uint64_t id) {
    constexpr std::array<unsigned char, 7> enter{0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30};
    constexpr std::array<unsigned char, 10> leave{
        0xff, 0xd0, 0x48, 0x83, 0xc4, 0x30, 0x5b, 0x5f, 0x5e, 0xc3};
    auto* at = image + rva;
    std::memcpy(at, enter.data(), enter.size());
    at += enter.size();
    if (id != 0) {
        *at++ = 0x48;
        *at++ = 0xba; // mov rdx, index
        put(at, index);
        at += 8;
    }
    *at++ = 0x48;
    *at++ = 0xb8; // mov rax, target
    put(at, target);
    std::memcpy(at + 8, leave.data(), leave.size());
    put(at + 8 + leave.size(), id);
}

template <typename F> const void* address(F* function) {
    return reinterpret_cast<const void*>(function);
}

void build_title(bool right_build) {
    auto* header = image + reinterpret_cast<IMAGE_DOS_HEADER*>(image)->e_lfanew;
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(header);
    DWORD old = 0;
    VirtualProtect(image, 0x1000, PAGE_READWRITE, &old);
    nt->FileHeader.TimeDateStamp = right_build ? 0x6af783d4 : 1;
    nt->OptionalHeader.SizeOfImage = 0xb06d000;

    const auto open_page = [&](std::uint32_t rva) {
        DWORD before = 0;
        VirtualProtect(image + (rva & ~0xfffU), 0x2000, PAGE_EXECUTE_READWRITE, &before);
    };
    for (std::uint64_t i = 0; i < native::all.size(); ++i) {
        open_page(native::all[i].rva);
        stub(native::all[i].rva, address(serve), i, native::all[i].id);
    }
    open_page(0x381a110);
    stub(0x381a110, address(pin), 0, 0);
    open_page(0x205d410);
    stub(0x205d410, address(unpin), 0, 0);

    // A context's vtable; its fifth entry returns the running program.
    open_page(0x7000000);
    stub(0x7000100, address(program_of), 0, 0);
    put(image + 0x7000000 + 0x20, image + 0x7000100);
    FlushInstructionCache(GetCurrentProcess(), image, 0xb06d000);

    static std::array<unsigned char, 0x88 * 10> records{};
    static std::array<unsigned char, 0x40> module{};
    put(&records[0x88 * ped_record + 0x10], std::uint64_t{0x50c400f33d4a0d55});
    put(&records[0x88 * vehicle_record + 0x10], std::uint64_t{0xb160382e3f59ff92});
    put(&module[0x30], records.data());
    struct Range {
        const void* module;
        std::uint64_t unknown;
        std::uint32_t first, end;
    };
    static Range range{module.data(), 0, first_token, first_token + 10};
    put(&capable[0x144], 1U);
    put(&capable[0x148], &range);
    put(&heap[0x1610], slots.data());
    put(&heap[0x161c], 8U);
}

Bytes* tls_array() { // TEB.ThreadLocalStoragePointer, also where the process is ARM64EC.
    Bytes* array = nullptr;
    std::memcpy(&array, reinterpret_cast<Bytes>(NtCurrentTeb()) + 0x58, sizeof(array));
    return array;
}

// One pass over two script threads, the first of which cannot create anything.
void run_scripts() {
    static std::array<std::array<const void*, 2>, 2> contexts{};
    static std::array<unsigned char, 0x20> thread_a{}, thread_b{};
    contexts[0] = {image + 0x7000000, thread_a.data()};
    contexts[1] = {image + 0x7000000, thread_b.data()};
    tls_room[0] = 1;
    auto* block = tls_array()[_tls_index];
    put(block + 0x1470, heap.data());
    auto* player = reinterpret_cast<void (*)(Context*)>(image + native::player.rva);
    for (int i = 0; i < 4; ++i) {
        current_program = i % 2 == 0 ? incapable.data() : capable.data();
        put(block + 0x1478, contexts[i % 2].data());
        alignas(16) std::array<std::uint64_t, 4> result{};
        Context context{nullptr, result.data(), 0, 0};
        player(&context);
        if (result[0] != 1) {
            std::puts("FAIL: the hooked function lost its answer");
            ExitProcess(1);
        }
    }
    put(block + 0x1478, std::uint64_t{0});
}

SceneControl control(const std::string& folder) {
    SceneControl value{};
    std::ifstream(folder + "control", std::ios::binary)
        .read(reinterpret_cast<char*>(&value), sizeof(value));
    return value.check == scene_check(&value) ? value : SceneControl{};
}

int verdict(const SceneControl& last) {
    const int made = calls[native::create_ped.name] + calls[native::create_vehicle.name];
    std::printf("made %d, left %d, wrong tokens %d, early releases %d, fights %d, failed %u\n",
                made,
                alive,
                wrong_tokens,
                running_unpins,
                calls[native::combat.name],
                last.failed);
    const bool good = last.stage == SceneDone && made == 10 && alive == 0 && wrong_tokens == 0 &&
                      running_unpins == 0 && calls[native::combat.name] == 8;
    std::puts(good ? "PASS: plugin" : "FAIL: plugin");
    return good ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::puts("usage: standin IMAGE PLUGIN FOLDER [other-build]");
        return 2;
    }
    const std::string folder = argv[3];
    image = reinterpret_cast<Bytes>(LoadLibraryA(argv[1]));
    if (image == nullptr) {
        std::printf("FAIL: cannot load the image, error %lu\n", GetLastError());
        return 1;
    }
    build_title(argc == 4);
    if (LoadLibraryA(argv[2]) == nullptr) {
        std::printf("FAIL: cannot load the plugin, error %lu\n", GetLastError());
        return 1;
    }
    if (argc > 4) {
        const bool untouched = image[native::player.rva] == 0x56;
        std::puts(untouched ? "PASS: another build is left alone" : "FAIL: hooked another build");
        return untouched ? 0 : 1;
    }
    for (frame = 1; frame < 20000; ++frame) {
        collect();
        run_scripts();
        const auto now = control(folder);
        if (now.stage == SceneDone || now.stage == SceneAborted) {
            return verdict(now);
        }
        Sleep(5);
    }
    std::puts("FAIL: the session never ended");
    return 1;
}
#endif
