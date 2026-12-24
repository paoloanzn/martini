// The director inside the title: an x86-64 plugin WinMac loads before any title thread runs
// (WINMAC_MODS_DIR). It calls build 1.0.2.1 directly, so its own code must be x86-64 too.
//
// It runs from one detour, on a script function nearly every script calls each frame. There
// a real script thread is current, which creating people and vehicles needs. All addresses
// and layouts are facts about that build, from the VISE and ViceHook documentation (MIT).
#include "control.h"
#include "director.h"
#include "plan.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// clang-format off: psapi.h needs windows.h before it.
#include <windows.h>
#include <psapi.h>
// clang-format on

namespace martini::scene {
namespace {

using Address = std::uintptr_t;

namespace build {
constexpr DWORD timestamp = 0x6af783d4;
constexpr DWORD image_size = 0xb06d000;
constexpr Address pin = 0x381a110;   // (holder, object): keeps a script object alive.
constexpr Address unpin = 0x205d410; // (holder). Only for a finished task.

// The title's static TLS block.
constexpr Address heap_at = 0x1470;
constexpr Address context_at = 0x1478;
// A script program's type ranges, and the hash in each 136-byte type record.
constexpr Address range_count = 0x144;
constexpr Address ranges = 0x148;
constexpr std::size_t record_size = 0x88;
constexpr Address record_hash = 0x10;
constexpr std::uint64_t ped_task = 0x50c400f33d4a0d55;
constexpr std::uint64_t vehicle_task = 0xb160382e3f59ff92;
// Strong handles: the script heap moves objects, so a task is found again through these.
constexpr Address slots = 0x1610;
constexpr Address slot_stride = 0x161c;
constexpr unsigned task_done = 5;

// push rsi; push rdi; push rbx; sub rsp, 0x30: whole instructions, position independent.
constexpr std::array<std::uint8_t, 7> hook_start{0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30};
} // namespace build

struct CallContext {
    const std::uint64_t* arguments;
    std::uint64_t* result;
    std::int32_t count;
    std::int32_t reserved;
};
using Handler = void (*)(CallContext*);

Address image = 0;
Handler original = nullptr;
std::string folder; // Ends with a backslash.
const char* volatile last_call = "none";

void write_log(const std::string& line) {
    std::ofstream(folder + "director.log", std::ios::app) << line << '\n';
}

// Never faults: the addresses come out of the title's own structures.
template <typename T> bool read(Address at, T* out, std::size_t count = 1) {
    SIZE_T done = 0;
    return ReadProcessMemory(GetCurrentProcess(),
                             reinterpret_cast<const void*>(at),
                             out,
                             count * sizeof(T),
                             &done) != 0 &&
           done == count * sizeof(T);
}

bool in_image(Address at) {
    return at >= image && at < image + build::image_size;
}

// WinMac maps the title as a DLL, so its thread-local block has whatever index the loader
// chose. The right one is the block that holds a script context with a vtable in the image.
class Script {
public:
    // The script thread running now, or zero.
    Address thread() {
        const auto block = this->block();
        Address context = 0;
        Address thread = 0;
        return block != 0 && read(block + build::context_at, &context) && context != 0 &&
                       read(context + 8, &thread)
                   ? thread
                   : 0;
    }

    Address block() {
        if (index_ >= 0) {
            return holds_context(index_) ? at(index_) : 0;
        }
        for (int i = 0; i < 128; ++i) {
            if (holds_context(i)) {
                index_ = i;
                return at(i);
            }
        }
        return 0;
    }

    // Position of a type in the current program's table. The create functions take it last
    // and never check it: a wrong one corrupts the script heap, so zero means do not call.
    std::uint32_t token(std::uint64_t type) {
        Address context = 0;
        Address table = 0;
        Address current = 0;
        const auto block = this->block();
        if (block == 0 || !read(block + build::context_at, &context) || !read(context, &table) ||
            !read(table + 0x20, &current) || !in_image(current)) {
            return 0;
        }
        const auto program = reinterpret_cast<Address (*)(Address)>(current)(context);
        for (const auto& known : tokens_) {
            if (known.program == program && known.type == type) {
                return known.token;
            }
        }
        const auto found = search(program, type);
        tokens_.push_back({program, type, found});
        return found;
    }

private:
    struct Token {
        Address program;
        std::uint64_t type;
        std::uint32_t token;
    };
    struct Range {
        Address module;
        std::uint64_t unknown;
        std::uint32_t first, end;
    };

    static Address at(int index) {
        Address block = 0;
        return read(__readgsqword(0x58) + static_cast<Address>(index) * 8, &block) ? block : 0;
    }

    static bool holds_context(int index) {
        const auto block = at(index);
        Address context = 0;
        Address table = 0;
        return block != 0 && read(block + build::context_at, &context) && context != 0 &&
               read(context, &table) && in_image(table);
    }

    static std::uint32_t search(Address program, std::uint64_t type) {
        std::uint32_t count = 0;
        Address table = 0;
        if (program == 0 || !read(program + build::range_count, &count) || count > 256 ||
            !read(program + build::ranges, &table)) {
            return 0;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            Range range{};
            if (!read(table + i * sizeof(Range), &range)) {
                return 0;
            }
            if (const auto found = search(range, type); found != 0) {
                return found;
            }
        }
        return 0;
    }

    static std::uint32_t search(const Range& range, std::uint64_t type) {
        Address records = 0;
        if (range.end <= range.first || range.end - range.first > 200000 ||
            !read(range.module + 0x30, &records)) {
            return 0;
        }
        std::vector<std::uint8_t> bytes((range.end - range.first) * build::record_size);
        if (!read(records, bytes.data(), bytes.size())) {
            return 0;
        }
        for (std::uint32_t i = 0; i < range.end - range.first; ++i) {
            std::uint64_t hash = 0;
            std::memcpy(&hash, &bytes[i * build::record_size + build::record_hash], sizeof(hash));
            if (hash == type) {
                return range.first + i;
            }
        }
        return 0;
    }

    int index_ = -1;
    std::vector<Token> tokens_;
};

Script script;

Result invoke(const Native& function, const std::uint64_t* cells, std::size_t count) {
    alignas(16) std::array<std::uint64_t, 16> arguments{};
    alignas(16) std::array<std::uint64_t, 16> result{};
    std::memcpy(arguments.data(), cells, count * sizeof(*cells));
    CallContext context{arguments.data(), result.data(), static_cast<std::int32_t>(count), 0};
    last_call = function.name;
    const auto address = function.rva == native::player.rva
                             ? original
                             : reinterpret_cast<Handler>(image + function.rva);
    address(&context);
    return {result[0], result[1], result[2], result[3]};
}

class Game final : public Title {
public:
    Result call(const Native& function, const Cells& cells) override {
        return invoke(function, cells.data(), cells.size());
    }

    int begin(const Native& create, const Cells& cells) override {
        const auto token = script.token(create.rva == native::create_ped.rva ? build::ped_task
                                                                             : build::vehicle_task);
        if (token == 0) {
            return -1;
        }
        auto all = cells;
        all.add(token);
        const auto task = invoke(create, all.data(), all.size())[0];
        std::uint8_t probe = 0;
        if (task == 0 || !read(task, &probe)) {
            return -1;
        }
        // Held before this frame ends, or the script heap takes the task back.
        auto& holder = tasks_.emplace_back(std::make_unique<Holder>());
        reinterpret_cast<void (*)(Holder*, Address)>(image + build::pin)(holder.get(), task);
        return static_cast<int>(tasks_.size()) - 1;
    }

    Spawn poll(int ticket, Entity& entity) override {
        auto& holder = tasks_.at(static_cast<std::size_t>(ticket));
        std::array<std::uint64_t, 8> task{};
        if (!holder || !read(find(static_cast<std::uint32_t>(holder->cells[0])), task.data(), 8)) {
            return Spawn::Pending;
        }
        if ((task[2] >> 16U & 0xffU) != build::task_done) {
            return Spawn::Pending; // Letting go of a running task corrupts the script heap.
        }
        reinterpret_cast<void (*)(Holder*)>(image + build::unpin)(holder.get());
        holder.reset();
        entity = {task[5], task[6]};
        return task[4] == 0 && entity.valid() ? Spawn::Ready : Spawn::Failed;
    }

    void publish(const SceneControl& control) override {
        DWORD written = 0;
        SetFilePointer(control_, 0, nullptr, FILE_BEGIN);
        if (WriteFile(control_, &control, sizeof(control), &written, nullptr) == 0 ||
            written != sizeof(control)) {
            log("cannot write the control file");
        }
    }

    void log(const std::string& line) override {
        write_log(line);
    }

private:
    struct Holder {
        alignas(16) std::array<std::uint64_t, 4> cells{};
    };

    static Address find(std::uint32_t handle) {
        Address heap = 0;
        Address slots = 0;
        std::uint32_t stride = 0;
        std::uint64_t value = 0;
        const auto block = script.block();
        if (block == 0 || !read(block + build::heap_at, &heap) ||
            !read(heap + build::slots, &slots) || !read(heap + build::slot_stride, &stride) ||
            !read(slots + Address{handle >> 4U & 0xffffffU} * stride, &value)) {
            return 0;
        }
        return value & 0x00ffffffffffffffU;
    }

    HANDLE control_ = CreateFileA((folder + "control").c_str(),
                                  GENERIC_WRITE,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  nullptr,
                                  CREATE_ALWAYS,
                                  FILE_ATTRIBUTE_NORMAL,
                                  nullptr);
    std::vector<std::unique_ptr<Holder>> tasks_;
};

double seconds() {
    static const auto frequency = [] {
        LARGE_INTEGER value;
        QueryPerformanceFrequency(&value);
        return static_cast<double>(value.QuadPart);
    }();
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return static_cast<double>(now.QuadPart) / frequency;
}

// Entities belong to the script that made them, so one script thread plays the session.
class Stage {
public:
    explicit Stage(Session session) : director_(game_, std::move(session)) {}

    void visit() {
        const auto thread = script.thread();
        const double now = seconds();
        if (thread == 0 || (thread != owner_ && !take_over(thread, now))) {
            return;
        }
        seen_ = now;
        const auto frame = invoke(native::frame_count, nullptr, 0)[0];
        if (frame == frame_) {
            return;
        }
        frame_ = frame;
        if (!director_.finished()) {
            director_.tick(now);
            ended_ = now;
        } else if (now - ended_ > 2) {
            write_log("session over, closing the title");
            TerminateProcess(GetCurrentProcess(), 0);
        }
    }

private:
    bool take_over(Address thread, double now) {
        if (owner_ != 0 && now - seen_ < 2) {
            return false;
        }
        if (script.token(build::ped_task) == 0 || script.token(build::vehicle_task) == 0) {
            return false; // This script's program cannot make people or vehicles.
        }
        write_log(owner_ == 0 ? "running in a script of the title"
                              : "the script went away; another one goes on");
        owner_ = thread;
        return true;
    }

    Game game_;
    Director director_;
    Address owner_ = 0;
    std::uint64_t frame_ = ~std::uint64_t{0};
    double seen_ = 0;
    double ended_ = 0;
};

Stage* stage = nullptr;
std::atomic_flag visiting;

void hook(CallContext* context) {
    const bool real = context->count >= 0; // Negative asks for the function's id.
    original(context);
    if (real && !visiting.test_and_set(std::memory_order_acquire)) {
        stage->visit();
        visiting.clear(std::memory_order_release);
    }
}

// Names the last call when the title crashes. It does not catch anything.
LONG CALLBACK on_fault(EXCEPTION_POINTERS* info) {
    static std::atomic_flag once;
    const auto at = reinterpret_cast<Address>(info->ExceptionRecord->ExceptionAddress);
    if (info->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && in_image(at) &&
        visiting.test() && !once.test_and_set()) {
        write_log(std::string("access violation while the director ran, last call ") + last_call);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

Address find_image() {
    std::array<HMODULE, 1024> modules{};
    DWORD bytes = 0;
    K32EnumProcessModules(GetCurrentProcess(), modules.data(), sizeof(modules), &bytes);
    for (std::size_t i = 0; i < bytes / sizeof(HMODULE) && i < modules.size(); ++i) {
        const auto base = reinterpret_cast<Address>(modules[i]);
        IMAGE_DOS_HEADER dos{};
        IMAGE_NT_HEADERS64 nt{};
        if (read(base, &dos) && read(base + static_cast<Address>(dos.e_lfanew), &nt) &&
            nt.FileHeader.TimeDateStamp == build::timestamp &&
            nt.OptionalHeader.SizeOfImage == build::image_size) {
            return base;
        }
    }
    return 0;
}

// Every function carries its own id. Finding it proves the address before anything calls it.
bool verified(const Native& function) {
    std::array<std::uint8_t, 0x200> code{};
    if (!read(image + function.rva, code.data(), code.size())) {
        return false;
    }
    for (std::size_t i = 0; i + 8 <= code.size(); ++i) {
        if (std::memcmp(&code[i], &function.id, 8) == 0) {
            return true;
        }
    }
    return false;
}

std::uint8_t* near_page() {
    constexpr Address step = 0x10000;
    for (Address distance = step; distance < 0x40000000; distance += step) {
        auto* page = VirtualAlloc(reinterpret_cast<void*>(image + build::image_size + distance),
                                  0x1000,
                                  MEM_RESERVE | MEM_COMMIT,
                                  PAGE_EXECUTE_READWRITE);
        if (page != nullptr) {
            return static_cast<std::uint8_t*>(page);
        }
    }
    return nullptr;
}

std::uint8_t* far_jump(std::uint8_t* at, const void* target) {
    constexpr std::array<std::uint8_t, 6> jump{0xff, 0x25, 0, 0, 0, 0};
    std::memcpy(at, jump.data(), jump.size());
    std::memcpy(at + jump.size(), &target, sizeof(target));
    return at + jump.size() + sizeof(target);
}

// Runs before the title has threads, so the five bytes need no atomic write.
bool install() {
    auto* const start = reinterpret_cast<std::uint8_t*>(image + native::player.rva);
    auto* const page = near_page();
    if (page == nullptr ||
        std::memcmp(start, build::hook_start.data(), build::hook_start.size()) != 0) {
        return false;
    }
    auto* const copy = far_jump(page, reinterpret_cast<const void*>(&hook));
    std::memcpy(copy, build::hook_start.data(), build::hook_start.size());
    far_jump(copy + build::hook_start.size(), start + build::hook_start.size());
    original = reinterpret_cast<Handler>(copy);

    DWORD before = 0;
    if (VirtualProtect(start, 5, PAGE_EXECUTE_READWRITE, &before) == 0) {
        return false;
    }
    const auto distance = static_cast<std::int32_t>(page - (start + 5));
    start[0] = 0xe9;
    std::memcpy(start + 1, &distance, sizeof(distance));
    VirtualProtect(start, 5, before, &before);
    FlushInstructionCache(GetCurrentProcess(), start, 5);
    FlushInstructionCache(GetCurrentProcess(), page, 0x1000);
    return true;
}

std::string start() {
    std::ifstream file(folder + "session.txt", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    Session session;
    if (auto why = parse(text, session); !why.empty()) {
        return "session.txt: " + why;
    }
    image = find_image();
    if (image == 0) {
        return "this is not build 1.0.2.1; nothing installed";
    }
    for (const auto& function : native::all) {
        if (!verified(function)) {
            return std::string(function.name) + " is not where it should be; nothing installed";
        }
    }
    stage = new Stage(std::move(session));
    AddVectoredExceptionHandler(0, on_fault);
    return install() ? "" : "the hook point has other code; nothing installed";
}

// The runner's POSIX folder as Wine shows it.
std::string windows_folder() {
    std::array<char, 1024> value{};
    const auto length = GetEnvironmentVariableA("MARTINI_SCENE_DIR", value.data(), value.size());
    if (length == 0 || length >= value.size() || value[0] != '/') {
        return "";
    }
    std::string result = "Z:" + std::string(value.data()) + "\\";
    for (char& c : result) {
        c = c == '/' ? '\\' : c;
    }
    return result;
}

} // namespace
} // namespace martini::scene

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID) {
    using namespace martini::scene;
    if (reason == DLL_PROCESS_ATTACH) {
        folder = windows_folder();
        if (!folder.empty()) {
            const auto why = start();
            write_log(why.empty() ? "ready" : why);
        }
    }
    return TRUE;
}
