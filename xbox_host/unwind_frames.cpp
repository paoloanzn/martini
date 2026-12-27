#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdexcept>

namespace martini::xbox {
namespace {
struct alignas(16) Context {
    uint64_t home[6];
    uint32_t flags, mxcsr;
    uint16_t segments[6];
    uint32_t eflags;
    uint64_t debug[6], gpr[16], ip;
    uint8_t floating[160];
    Lane128 xmm[16];
    uint8_t reserved[96];
    Lane128 vectors[26];
    uint64_t vectorControl, debugControl, branch[4];
};
static_assert(alignof(Context) == 16 && sizeof(Context) == 0x4d0);
static_assert(offsetof(Context, flags) == 0x30 && offsetof(Context, eflags) == 0x44 &&
              offsetof(Context, gpr) == 0x78 && offsetof(Context, ip) == 0xf8);
static_assert(offsetof(Context, floating) == 0x100 && offsetof(Context, xmm) == 0x1a0 &&
              offsetof(Context, vectors) == 0x300);
struct Entry {
    uint32_t begin, end, unwind;
};
struct InvalidFrame {};
Host& current() {
    return ThreadEnvironment::currentHost();
}
template <typename T> T read(Bytes data, size_t offset) {
    if (offset > data.size() || sizeof(T) > data.size() - offset) {
        throw InvalidFrame{};
    }
    T value;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    return value;
}
// Caller-supplied contexts can refer to an alternate or a fiber stack. Read
// those through Mach so a stale stack pointer cannot fault the host unwinder.
template <typename T> T stack(uint64_t at) {
    T result{};
    mach_vm_size_t size = 0;
    auto status = mach_vm_read_overwrite(mach_task_self(), at, sizeof(T),
                                         reinterpret_cast<uint64_t>(&result), &size);
    if (status != KERN_SUCCESS || size != sizeof(T)) {
        throw InvalidFrame{};
    }
    return result;
}
void capture(void* out) {
    auto& cpu = Binding::caller();
    Context c{};
    c.flags = 0x10000f;
    c.mxcsr = 0x1f80;
    std::memcpy(c.floating + 24, &c.mxcsr, sizeof c.mxcsr);
    c.eflags = 0x246;
    constexpr uint16_t segments[] = {0x33, 0x2b, 0x2b, 0x53, 0x2b, 0x2b};
    std::memcpy(c.segments, segments, sizeof segments);
    std::memcpy(c.gpr, cpu.r, sizeof cpu.r);
    std::memcpy(c.xmm, cpu.x, sizeof cpu.x);
    c.ip = guest_load(cpu.r[4], 64);
    c.gpr[4] += 8;
    std::memcpy(out, &c, sizeof c);
}
uint64_t imageBase(uint64_t pc, uint64_t* out) {
    auto base = current().containingModule(pc);
    if (base && current().moduleBytes(base).empty()) {
        base = 0; // A synthetic system DLL header does not describe translated code.
    }
    if (out) {
        *out = base;
    }
    return base;
}
// A dynamic table can live outside the PE mapping. Probe caller-owned entries
// through Mach, but keep the usual .pdata search entirely in the mapped image.
struct Table {
    uint64_t base, entries;
    size_t count;
    uint64_t lookup(uint64_t pc, Bytes image = {}) const {
        if (pc < base || pc - base > UINT32_MAX) {
            return 0;
        }
        size_t first = 0, last = count;
        while (first < last) {
            auto mid = first + (last - first) / 2;
            auto at = entries + mid * sizeof(Entry);
            auto e = image.empty() ? stack<Entry>(at) : read<Entry>(image, at - base);
            if (pc - base < e.begin) {
                last = mid;
            } else if (pc - base >= e.end) {
                first = mid + 1;
            } else {
                return at;
            }
        }
        return 0;
    }
};
} // namespace
class FunctionTables {
    std::mutex lock_;
    std::vector<Table> added_;

  public:
    uint32_t add(uint64_t entries, uint32_t count, uint64_t base) {
        if (count && (!entries || count > (UINT64_MAX - entries) / sizeof(Entry))) {
            return 0;
        }
        std::scoped_lock lock(lock_);
        added_.push_back({base, entries, count});
        return 1;
    }
    uint32_t remove(uint64_t entries) {
        std::scoped_lock lock(lock_);
        return std::erase_if(added_, [=](const Table& t) { return t.entries == entries; }) != 0;
    }
    uint64_t find(uint64_t pc, uint64_t& base) {
        std::scoped_lock lock(lock_);
        for (const auto& table : added_) {
            if (auto entry = table.lookup(pc)) {
                base = table.base;
                return entry;
            }
        }
        return 0;
    }
};
std::shared_ptr<FunctionTables> makeFunctionTables() {
    return std::make_shared<FunctionTables>();
}
FunctionTables& currentFunctionTables();
namespace {
uint64_t mappedEntry(uint64_t pc, uint64_t base) {
    auto bytes = current().moduleBytes(base);
    if (bytes.empty()) {
        return 0;
    }
    auto pe = read<uint32_t>(bytes, 60);
    auto directory = read<Directory>(bytes, size_t(pe) + 24 + 112 + 3 * 8);
    if (!directory.rva || uint64_t(directory.rva) + directory.length > bytes.size()) {
        return 0;
    }
    Table table{base, base + directory.rva, directory.length / sizeof(Entry)};
    return table.lookup(pc, bytes);
}
uint64_t lookup(uint64_t pc, uint64_t* out, uint64_t) {
    uint64_t base = current().containingModule(pc), entry = 0;
    try {
        if (base) {
            entry = mappedEntry(pc, base);
        }
        if (!entry) {
            entry = currentFunctionTables().find(pc, base);
        }
    } catch (const InvalidFrame&) {
        entry = 0;
    }
    if (out) {
        *out = entry ? base : 0;
    }
    return entry;
}
struct Unwind {
    Bytes bytes;
    uint64_t base;
    Context& c;
    uint64_t frame;
    bool machine = false;
    uint64_t handler = 0, data = 0;
    uint64_t locations[32]{};
    template <class T> T field(size_t offset) const {
        if (!bytes.empty()) {
            return read<T>(bytes, offset);
        }
        if (offset > UINT32_MAX || offset > UINT64_MAX - base) {
            throw InvalidFrame{};
        }
        return stack<T>(base + offset);
    }
    Entry function(uint64_t at, uint64_t pc) const {
        if (at - base < bytes.size()) {
            return read<Entry>(bytes, at - base);
        }
        uint64_t owner = 0;
        if (!at || currentFunctionTables().find(pc, owner) != at || owner != base) {
            throw InvalidFrame{};
        }
        return stack<Entry>(at);
    }
    uint64_t& rsp() {
        return c.gpr[4];
    }
    void restore(unsigned reg, uint64_t address) {
        c.gpr[reg] = stack<uint64_t>(address);
        locations[16 + reg] = address;
    }
    void pop() {
        c.ip = stack<uint64_t>(rsp());
        rsp() += 8;
    }
    void execute(unsigned op, unsigned reg, uint8_t fp, uint32_t extra) {
        switch (op) {
        case 0:
            restore(reg, rsp());
            rsp() += 8;
            break;
        case 1:
            rsp() += reg ? extra : extra * 8;
            break;
        case 2:
            rsp() += 8 + reg * 8;
            break;
        case 3:
            frame = rsp() = c.gpr[fp & 15] - 16 * (fp >> 4);
            break;
        case 4:
        case 5:
            restore(reg, rsp() + extra * (op == 4 ? 8 : 1));
            break;
        case 6:
        case 7:
            break;
        case 8:
        case 9:
            locations[reg] = rsp() + extra * (op == 8 ? 16 : 1);
            c.xmm[reg] = stack<Lane128>(locations[reg]);
            break;
        case 10: {
            auto top = rsp() + (reg ? 8 : 0);
            c.ip = stack<uint64_t>(top);
            rsp() = stack<uint64_t>(top + 24);
            machine = true;
            break;
        }
        default:
            throw InvalidFrame{};
        }
    }
    static unsigned slots(unsigned op, unsigned reg) {
        if (op == 1) {
            return reg ? 3 : 2;
        }
        if (op == 4 || op == 6 || op == 8) {
            return 2;
        }
        if (op == 5 || op == 7 || op == 9) {
            return 3;
        }
        return 1;
    }
    void codes(size_t info, unsigned count, uint64_t offset) {
        auto fp = field<uint8_t>(info + 3);
        for (unsigned i = 0; i < count;) {
            auto at = info + 4 + 2 * i;
            auto word = field<uint16_t>(at);
            unsigned op = (word >> 8) & 15, reg = word >> 12;
            auto size = slots(op, reg);
            if (op > 10 || size > count - i) {
                throw InvalidFrame{};
            }
            uint32_t extra = 0;
            if (size == 2) {
                extra = field<uint16_t>(at + 2);
            }
            if (size == 3) {
                extra = field<uint32_t>(at + 2);
            }
            if (offset >= (word & 255)) {
                execute(op, reg, fp, extra);
            }
            i += size;
        }
    }
    struct ReturnStep {
        unsigned reg;
        int64_t size;
    };
    // Decode the entire suffix before changing the context; pop instructions in
    // a function body are not necessarily part of a return sequence.
    std::optional<ReturnStep> step(size_t& pc) {
        auto byte = [&](size_t k) { return field<uint8_t>(pc + k); };
        unsigned rex = byte(0) == 0x41;
        if ((byte(rex) & 0xf8) == 0x58) {
            auto reg = (byte(rex) & 7u) + 8 * rex;
            pc += 1 + rex;
            return ReturnStep{reg, 0};
        }
        if (byte(0) != 0x48) {
            return {};
        }
        auto pair = field<uint16_t>(pc + 1);
        bool add = pair == 0xc483 || pair == 0xc481;
        bool lea = pair == 0x658d || pair == 0xa58d;
        if (!add && !lea) {
            return {};
        }
        bool small = pair == 0xc483 || pair == 0x658d;
        auto offset = small ? int32_t(field<int8_t>(pc + 3)) : field<int32_t>(pc + 3);
        pc += small ? 4 : 7;
        return ReturnStep{add ? 16u : 17u, offset};
    }
    bool tail(size_t pc, bool haveSteps) {
        auto op = field<uint8_t>(pc);
        if (op == 0xc3 || (op == 0xf3 && field<uint8_t>(pc + 1) == 0xc3)) {
            return true;
        }
        return haveSteps &&
               (op == 0xe9 || op == 0xeb || (op == 0xff && field<uint8_t>(pc + 1) == 0x25));
    }
    bool epilogue(size_t pc, size_t end) {
        ReturnStep steps[12];
        unsigned count = 0;
        while (pc < end && count < std::size(steps)) {
            auto next = step(pc);
            if (!next) {
                break;
            }
            steps[count++] = *next;
        }
        if (pc >= end || !tail(pc, count != 0)) {
            return false;
        }
        for (unsigned i = 0; i < count; ++i) {
            auto [reg, size] = steps[i];
            if (reg >= 16) {
                rsp() = (reg == 16 ? rsp() : c.gpr[5]) + size;
                continue;
            }
            restore(reg, rsp());
            if (reg != 4) {
                rsp() += 8;
            }
        }
        pop();
        return true;
    }
    void walk(Entry entry, uint64_t pc, uint32_t kind) {
        uint64_t offset = pc - base - entry.begin;
        if (entry.end <= entry.begin || offset >= entry.end - entry.begin) {
            throw InvalidFrame{};
        }
        if (offset >= field<uint8_t>(size_t(entry.unwind) + 1) && epilogue(pc - base, entry.end)) {
            return;
        }
        for (unsigned depth = 0; depth < 64; depth++) {
            size_t info = entry.unwind;
            auto version = field<uint8_t>(info);
            auto flags = unsigned(version >> 3);
            if ((version & 7) < 1 || (version & 7) > 2) {
                throw InvalidFrame{};
            }
            auto count = field<uint8_t>(info + 2);
            codes(info, count, offset);
            auto after = info + 4 + ((count + 1) & ~1) * 2;
            if (flags & 4) {
                entry = field<Entry>(after);
                offset = UINT64_MAX;
                continue;
            }
            if (flags & kind) {
                handler = base + field<uint32_t>(after);
                data = base + after + 4;
            }
            if (!machine) {
                pop();
            }
            return;
        }
        throw InvalidFrame{};
    }
};
uint64_t unwind(uint32_t kind, uint64_t base, uint64_t pc, uint64_t entry, void* context,
                uint64_t* data, uint64_t* frame, uint64_t* pointers) {
    if (!context) {
        return 0;
    }
    Context copy;
    std::memcpy(&copy, context, sizeof copy);
    Unwind state{current().moduleBytes(base), base, copy, copy.gpr[4]};
    try {
        state.walk(state.function(entry, pc), pc, kind);
    } catch (const InvalidFrame&) {
        ThreadEnvironment::setError(87);
        return 0;
    }
    std::memcpy(context, &copy, sizeof copy);
    if (data) {
        *data = state.data;
    }
    if (frame) {
        *frame = state.frame;
    }
    if (pointers) {
        std::memcpy(pointers, state.locations, sizeof state.locations);
    }
    return state.handler;
}
} // namespace
void captureExceptionContext(void* out) {
    capture(out);
}
void bindUnwinding(Host& host) {
    host.bind(
        "RtlAddFunctionTable", "iwi>w", +[](uint64_t entries, uint32_t count, uint64_t base) {
            return currentFunctionTables().add(entries, count, base);
        });
    host.bind(
        "RtlDeleteFunctionTable", "i>w",
        +[](uint64_t entries) { return currentFunctionTables().remove(entries); });
    host.bind("RtlLookupFunctionEntry", "iii>i", lookup);
    host.bind("RtlCaptureContext", "i>v", capture);
    host.bind("RtlVirtualUnwind", "wiiiiiii>i", unwind);
    host.bind("RtlPcToFileHeader", "ii>i", imageBase);
}
} // namespace martini::xbox
