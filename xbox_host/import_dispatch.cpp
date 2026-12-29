#include "xbox_host/import_dispatch.hpp"

#include "xbox_host/game_runtime.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <charconv>
#include <csetjmp>
#include <csignal>
#include <cstring>
#include <dlfcn.h>
#include <format>
#include <fstream>
#include <mach-o/getsect.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <set>
#include <stdexcept>
#include <sys/ucontext.h>

namespace martini::xbox {
void bindCRuntime(Host& host);
void bindModules(Host& host);
void bindUnwinding(Host& host);
std::shared_ptr<OfflineHttp> bindOfflineHttp(Host& host);
std::shared_ptr<DspConvolution> bindDsp(Host& host);
std::shared_ptr<OpusStreams> bindOpus(Host& host);
std::shared_ptr<AudioProcessor> bindProcessor(Host& host);
std::shared_ptr<SpatialAudio> bindAudio(Host& host);
std::shared_ptr<CallbackPool> bindCallbacks(Host& host);
std::shared_ptr<GraphicsDevice> bindGraphics(Host& host);
std::shared_ptr<WindowMessages> bindWindows(Host& host);
std::shared_ptr<DirectStorage> bindStorage(Host& host);
std::shared_ptr<GameInput> bindGameInput(Host& host);
std::shared_ptr<Winsock> bindWinsock(Host& host);
void bindFormatting(Host& host);
std::shared_ptr<TitleDrives> bindDrives(Host& host);
std::shared_ptr<VirtualMemory> bindMemory(Host& host);
std::shared_ptr<EventProviders> bindProviders(Host& host);
std::shared_ptr<StandardStreams> bindStreams(Host& host);
std::shared_ptr<GuestHeap> bindHeap(Host& host);
void bindText(Host& host);
std::shared_ptr<ProcessArguments> bindArguments(Host& host, const std::string& program);
std::shared_ptr<ProcessStartup> bindStartup(Host& host);
std::shared_ptr<WaitHandles> bindWaits(Host& host);
namespace {
constexpr uint64_t trapBase = 0xfffe000000000000ULL;
// rt_host.c's imp_area: guest code treats imported functions as aligned,
// readable addresses. Every address within a slot names the same binding.
constexpr size_t importStride = 16;
alignas(importStride) std::array<std::array<uint8_t, importStride>, 16384> importArea{};
uint64_t thunk(size_t index) {
    return reinterpret_cast<uint64_t>(importArea[index].data());
}
size_t importIndex(uint64_t target) {
    return (target - thunk(0)) / importStride;
}
constexpr std::array<unsigned, 4> win64 = {1, 2, 8, 9};
ffi_type* type(char ch) {
    switch (ch) {
    case 'b':
        return &ffi_type_uint8;
    case 'h':
        return &ffi_type_uint16;
    case 'w':
        return &ffi_type_uint32;
    case 'i':
        return &ffi_type_uint64;
    case 'd':
        return &ffi_type_double;
    case 'f':
        return &ffi_type_float;
    case 'v':
        return &ffi_type_void;
    default:
        throw std::invalid_argument("unknown host ABI type");
    }
}
bool floating(char ch) {
    return ch == 'd' || ch == 'f';
}
uint64_t argument(const GuestCpu& cpu, size_t index, bool fp) {
    if (index >= 4) {
        return guest_load(cpu.r[4] + 8 * (1 + index), 64);
    }
    return fp ? cpu.x[index].q[0] : cpu.r[win64[index]];
}
} // namespace
Binding::Binding(std::string_view name, RawImport raw)
    : raw_(raw), registeredName_(name), name_(registeredName_.c_str()) {
    if (!raw) {
        throw std::invalid_argument("null raw import");
    }
}
Binding::Binding(std::string_view signature, NativeFunction function, std::string_view name)
    : function_(function), signature_(signature), registeredName_(name),
      name_(registeredName_.c_str()) {
    const auto count = signature.find('>');
    if (!function || count > arguments_.size() || count + 2 != signature.size() ||
        signature.substr(0, count).find('v') != std::string_view::npos) {
        throw std::invalid_argument("invalid host ABI signature");
    }
    for (size_t i = 0; i < count; ++i) {
        arguments_[i] = type(signature[i]);
    }
    if (ffi_prep_cif(&cif_, FFI_DEFAULT_ABI, count, type(signature.back()), arguments_.data()) !=
        FFI_OK) {
        throw std::invalid_argument("invalid native calling convention");
    }
}
namespace {
thread_local GuestCpu* activeCaller;
thread_local const char* activeImport;
struct ImportScope {
    GuestCpu* previous = activeCaller;
    const char* name = activeImport;
    ImportScope(GuestCpu& cpu, const char* current) {
        activeCaller = &cpu;
        activeImport = current;
    }
    ~ImportScope() {
        activeCaller = previous;
        activeImport = name;
    }
};
} // namespace
const char* Binding::currentImport() {
    return activeImport;
}
GuestCpu& Binding::caller() {
    return *activeCaller;
}
void Binding::invoke(GuestCpu& cpu) {
    ImportScope scope(cpu, name());
    static const bool trace = [] {
        auto value = std::getenv("BAREMETAL_TRACE_IMPORTS");
        return value && std::strcmp(value, "0");
    }();
    if (trace) {
        uint64_t tid = 0;
        pthread_threadid_np(nullptr, &tid);
        std::fprintf(stderr, "imp t%llu %s(%llx,%llx,%llx,%llx)\n", tid, activeImport, cpu.r[1],
                     cpu.r[2], cpu.r[8], cpu.r[9]);
    }
    if (raw_) {
        raw_(cpu);
    } else {
        callNative(cpu);
    }
    if (trace) {
        std::fprintf(stderr, "  = %llx\n", cpu.r[0]);
    }
}
void Binding::callNative(GuestCpu& cpu) {
    std::array<uint64_t, 24> slots;
    std::array<void*, 24> pointers;
    for (size_t i = 0; i < cif_.nargs; ++i) {
        slots[i] = argument(cpu, i, floating(signature_[i]));
        pointers[i] = &slots[i];
    }
    uint64_t result = 0;
    ffi_call(&cif_, function_, &result, pointers.data());
    const char ret = signature_.back();
    if (ret == 'f') {
        std::memcpy(&cpu.x[0].f[0], &result, sizeof(float));
    } else if (ret == 'd') {
        cpu.x[0].q[0] = result;
    } else if (ret != 'v') {
        cpu.r[0] = result;
    }
}
// A registration is immutable once published. Readers never inspect the
// deque's mutable indexing structures, or a hash table being reallocated.
struct Host::Published {
    std::recursive_mutex registration;
    std::array<Binding*, importArea.size()> imports{};
    std::atomic_size_t importCount{0};
    GuestServices services{};
    std::atomic<Fallback> fallback{nullptr};
    std::atomic<FaultHook> fault{nullptr};
    std::set<uint64_t> unresolved;
    struct Translation {
        std::string stem;
        std::filesystem::path seeds;
    };
    std::map<uint64_t, Translation> translations;
    bool recordSeed(uint64_t base, uint64_t target, uint64_t from, uint64_t caller) const {
        auto dest = translations.find(base);
        if (dest == translations.end()) {
            return false;
        }
        auto source = translations.find(from);
        auto origin = source == translations.end()
                          ? std::format("{:#x}", caller)
                          : std::format("{}+{:#x}", source->second.stem, caller - from);
        auto line = std::format("{} {:#x} caller {}\n", dest->second.stem, target - base, origin);
        std::ofstream out(dest->second.seeds, std::ios::app);
        out << line << std::flush;
        std::fprintf(stderr, "missing translation (%s): %s",
                     out ? "seed recorded" : "seed write failed", line.c_str());
        return true;
    }
    struct Table {
        GuestDispatch* dispatch = nullptr;
        size_t size = 0;
        unsigned shift = 0;
        std::vector<GuestEntry> slots;
        uintptr_t text = 0;
        unsigned long textBytes = 0;
        void locate(GuestFunction function) {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<const void*>(function), &info)) {
                return;
            }
            auto* header = static_cast<const mach_header_64*>(info.dli_fbase);
            if (header->filetype == MH_DYLIB) {
                text = reinterpret_cast<uintptr_t>(
                    getsectiondata(header, "__TEXT", "__text", &textBytes));
            }
        }
        size_t index(uint32_t rva) const {
            return (rva * 0x9e3779b1u) >> shift;
        }
        GuestFunction lookup(uint64_t address) const {
            auto rva = address - reinterpret_cast<uint64_t>(dispatch->image);
            if (rva >= size || slots.empty()) {
                return nullptr;
            }
            for (auto h = index(rva); slots[h].function; h = (h + 1) & (slots.size() - 1)) {
                if (slots[h].rva == rva) {
                    return slots[h].function;
                }
            }
            return nullptr;
        }
        void insert(GuestEntry entry) {
            auto h = index(entry.rva);
            while (slots[h].function) {
                if (slots[h].rva == entry.rva) {
                    throw std::runtime_error("duplicate lifted entry");
                }
                h = (h + 1) & (slots.size() - 1);
            }
            slots[h] = entry;
        }
        void build(std::span<const GuestEntry> entries, bool sparse) {
            auto selected = [sparse](GuestEntry entry) { return !sparse || (entry.rva & 15); };
            size_t n = std::ranges::count_if(entries, selected);
            if (!n) {
                return;
            }
            auto capacity = std::bit_ceil(std::max<size_t>(16, 2 * n));
            shift = 32 - std::countr_zero(capacity);
            slots.resize(capacity);
            for (auto entry : entries) {
                if (selected(entry)) {
                    insert(entry);
                }
            }
        }
    };
    std::array<Table, 32> tables{};
    std::atomic_size_t tableCount{0};
    std::atomic_bool primaryReady{false};
    static inline std::atomic_uint64_t generation{0};
    const uint64_t id = generation.fetch_add(1, std::memory_order_relaxed) + 1;
    bool translated(uint64_t pc) const {
        auto count = tableCount.load(std::memory_order_acquire);
        for (size_t i = 0; i < count; ++i) {
            if (pc - tables[i].text < tables[i].textBytes) {
                return true;
            }
        }
        return false;
    }
    struct Boundary {
        static thread_local Boundary* active;
        static thread_local Fault fault;
        static inline struct sigaction previous[NSIG]{};
        Boundary* outer = active;
        Published* units;
        GuestCpu* cpu;
        sigjmp_buf destination;
        Boundary(Published* owner, GuestCpu* run) : units(owner), cpu(run) {}
        static void signal(int number, siginfo_t* info, void* context) {
            auto machine = static_cast<ucontext_t*>(context)->uc_mcontext;
            auto pc = machine->__ss.__pc;
            if (!active || activeCaller || !active->units->fault.load(std::memory_order_acquire) ||
                !active->units->translated(pc)) {
                sigaction(number, &previous[number], nullptr);
                return;
            }
            fault = {number,
                     info->si_code,
                     machine->__es.__esr,
                     pc,
                     reinterpret_cast<uint64_t>(info->si_addr),
                     active->cpu};
            siglongjmp(active->destination, 1);
        }
        static void install() {
            static std::once_flag once;
            std::call_once(once, [] {
                struct sigaction action{};
                action.sa_sigaction = signal;
                action.sa_flags = SA_SIGINFO;
                sigemptyset(&action.sa_mask);
                for (int n : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP}) {
                    sigaction(n, &action, &previous[n]);
                }
            });
        }
        // Catch only a fault in an installed translated dylib. No symbol
        // lookup, allocation, exception dispatch or locks in the signal handler.
        int protect(Host& host, auto invoke) {
            if (sigsetjmp(destination, 1)) {
                active = outer;
                auto saved = fault;
                return host.deliverFault(saved);
            }
            active = this;
            int code = invoke();
            active = outer;
            return code;
        }
    };
    std::atomic_bool protectedCode{false};
    Attached lookup(uint64_t address) const {
        auto count = tableCount.load(std::memory_order_acquire);
        for (size_t i = 0; i < count; ++i) {
            if (auto function = tables[i].lookup(address)) {
                return {function, tables[i].dispatch};
            }
        }
        return {};
    }
};
thread_local Host::Published::Boundary* Host::Published::Boundary::active;
thread_local Host::Fault Host::Published::Boundary::fault;
Host::Attached Host::findTarget(uint64_t target) const {
    struct Cached {
        uint64_t owner, target;
        Attached attached;
    };
    // Table addresses may be reused by the next Host in the same process.
    // Tag each hit with its lifetime; never cache misses or replaceable hooks.
    static thread_local std::array<Cached, 4096> cache{};
    auto index = ((target >> 4) ^ (target >> 16) ^ ((target & 15) << 8)) & 4095;
    auto& hit = cache[index];
    if (hit.owner == published_->id && hit.target == target) {
        return hit.attached;
    }
    auto entry = published_->lookup(target);
    if (entry.function) {
        hit = {published_->id, target, entry};
    }
    return entry;
}
namespace {
// Return through C++ imports normally. Only generated frames participate in
// guest continuation, so locks, nested callback stacks and TLS unwind safely.
struct LiftedFrame {
    static thread_local LiftedFrame* top;
    static thread_local LiftedFrame* pending;
    LiftedFrame* parent = top;
    Host* owner;
    uint64_t entrySp;
    uint64_t pc = 0, ret = 0;
    static thread_local GuestCpu restored;
    LiftedFrame(Host* host, uint64_t sp) : owner(host), entrySp(sp) {
        top = this;
    }
    ~LiftedFrame() {
        top = parent;
    }
};
thread_local GuestCpu LiftedFrame::restored;
thread_local LiftedFrame* LiftedFrame::top;
thread_local LiftedFrame* LiftedFrame::pending;
thread_local uint64_t runningTarget;
} // namespace
void Host::trackTranslation(uint64_t base, std::string stem, std::filesystem::path seeds) {
    std::scoped_lock guard(published_->registration);
    published_->translations[base] = {std::move(stem), std::move(seeds)};
}
void Host::setFallback(Fallback fallback) {
    published_->fallback.store(fallback, std::memory_order_release);
}
size_t Host::unresolvedCount() const {
    std::scoped_lock guard(published_->registration);
    return published_->unresolved.size();
}
bool Host::resume(const GuestCpu& context, uint64_t rip, uint64_t returnAddress) {
    auto* frame = LiftedFrame::top;
    while (frame && (frame->owner != this || frame->entrySp <= context.r[4])) {
        frame = frame->parent;
    }
    if (!frame || !rip || LiftedFrame::pending) {
        return false;
    }
    frame->pc = rip;
    frame->ret = returnAddress;
    LiftedFrame::restored = context;
    LiftedFrame::pending = frame;
    return true;
}
int Host::runFrame(GuestDispatch* d, GuestCpu* cpu, GuestBody body) {
    auto* host = static_cast<Host*>(d->host);
    LiftedFrame frame(host, cpu->r[4]);
    auto enter = [&](uint64_t ip) {
        Published::Boundary boundary(host->published_.get(), cpu);
        return boundary.protect(*host, [&] { return body(d, cpu, ip); });
    };
    int status = enter(0);
    while (LiftedFrame::pending == &frame) {
        LiftedFrame::pending = nullptr;
        std::memcpy(cpu->r, LiftedFrame::restored.r, sizeof cpu->r);
        std::memcpy(cpu->x, LiftedFrame::restored.x, sizeof cpu->x);
        status = enter(frame.pc);
        if (status == GUEST_NOT_CONTINUATION) {
            // A funclet is a call rather than a local continuation. Returning
            // normally from a function entered by an unwind is invalid.
            cpu->r[4] -= 8;
            guest_store(cpu->r[4], 64, frame.ret);
            const auto target = frame.pc;
            status = host->dispatch(*cpu, target);
            if (LiftedFrame::pending == &frame && frame.pc == target) {
                LiftedFrame::pending = nullptr;
                return GUEST_NOT_CONTINUATION;
            }
            if (!status) {
                return GUEST_NOT_CONTINUATION;
            }
        }
    }
    return status;
}
void Host::setFaultHook(FaultHook hook) {
    published_->fault.store(hook, std::memory_order_release);
}
int Host::deliverFault(const Fault& fault) {
    auto hook = published_->fault.load(std::memory_order_acquire);
    if (!hook) {
        return -4;
    }
    GuestCpu below = *fault.cpu;
    below.r[4] -= 0x10000;
    ImportScope caller(below, nullptr);
    hook(*this, fault);
    return LiftedFrame::pending ? -1 : -4;
}
int Host::execute(GuestCpu& cpu, uint64_t target, Attached entry) {
    auto previous = runningTarget;
    runningTarget = target;
    auto invoke = [&] { return entry.function(entry.dispatch, &cpu); };
    auto* active = Published::Boundary::active;
    int result;
    if ((!active || active->cpu != &cpu) &&
        published_->protectedCode.load(std::memory_order_acquire)) {
        Published::Boundary boundary(published_.get(), &cpu);
        result = boundary.protect(*this, invoke);
    } else {
        result = invoke();
    }
    runningTarget = previous;
    return result;
}
Host::Host(const Image& image, const std::filesystem::path& title, const std::string& program)
    : memory_(image.size), published_(std::make_unique<Published>()) {
    image.map(memory_, address(0));
    exports_ = image.exports;
    program_ = program;
    bindModules(*this);
    bindUnwinding(*this);
    http_ = bindOfflineHttp(*this);
    dsp_ = bindDsp(*this);
    opus_ = bindOpus(*this);
    processor_ = bindProcessor(*this);
    audio_ = bindAudio(*this);
    callbacks_ = bindCallbacks(*this);
    graphics_ = bindGraphics(*this);
    windows_ = bindWindows(*this);
    storage_ = bindStorage(*this);
    input_ = bindGameInput(*this);
    sockets_ = bindWinsock(*this);
    bindFormatting(*this);
    drives_ = bindDrives(*this);
    memoryManager_ = bindMemory(*this);
    providers_ = bindProviders(*this);
    streams_ = bindStreams(*this);
    heap_ = bindHeap(*this);
    bindText(*this);
    bindCRuntime(*this);
    startup = bindStartup(*this);
    arguments_ = bindArguments(*this, title.empty() ? program : modulePath(0));
    waits = bindWaits(*this);
    environment_ = std::make_unique<ThreadEnvironment>(*this, image);
    runtime_ = std::make_unique<GameRuntime>(*this, title);
    published_->services.frame = runFrame;
    published_->services.resume = [](GuestDispatch* d, GuestCpu* cpu, uint64_t rip) {
        return static_cast<Host*>(d->host)->resume(*cpu, rip) ? -1 : -6;
    };
    published_->services.divide = [](GuestDispatch* d, GuestCpu* cpu, int overflow) {
        return static_cast<Host*>(d->host)->deliverFault(
            {SIGFPE, overflow ? FPE_INTOVF : FPE_INTDIV, 0,
             reinterpret_cast<uint64_t>(__builtin_return_address(0)), cpu->rip, cpu});
    };
    interface_ = {memory_.data(),
                  [](GuestDispatch* d, GuestCpu* cpu, uint64_t target) {
                      return static_cast<Host*>(d->host)->dispatch(*cpu, target);
                  },
                  this, &published_->services};
}
Host::~Host() {
    watchStreaming(false);
    stopThreads();
}
void Host::finishThread() {
    environment_->finishThread();
}
uint64_t Host::registerNative(std::string_view signature, NativeFunction function,
                              std::string_view name) {
    std::scoped_lock guard(published_->registration);
    if (bindings_.size() == importArea.size()) {
        throw std::length_error("too many imports");
    }
    bindings_.emplace_back(signature, function, name);
    return publishBinding();
}
uint64_t Host::publishBinding() {
    auto index = bindings_.size() - 1;
    published_->imports[index] = &bindings_.back();
    published_->importCount.store(index + 1, std::memory_order_release);
    return thunk(index);
}
void Host::bindNative(std::string name, std::string_view signature, NativeFunction function) {
    std::scoped_lock guard(published_->registration);
    if (names_.contains(name)) {
        throw std::invalid_argument("duplicate import");
    }
    registerNative(signature, function, name);
    names_.emplace(std::move(name), bindings_.size() - 1);
}
void Host::bindRaw(std::string name, RawImport raw) {
    std::scoped_lock guard(published_->registration);
    if (names_.contains(name) || bindings_.size() == importArea.size()) {
        throw std::invalid_argument("duplicate or excess raw import");
    }
    bindings_.emplace_back(name, raw);
    publishBinding();
    names_.emplace(std::move(name), bindings_.size() - 1);
}
const char* Host::importName(uint64_t target) const {
    auto index = importIndex(target);
    return index < published_->importCount.load(std::memory_order_acquire)
               ? published_->imports[index]->name()
               : nullptr;
}
void Host::setDescriptorMarks(const GuestDescriptorMarks* marks) {
    if (marks && marks->length && (!marks->slots || !marks->chunks)) {
        throw std::invalid_argument("descriptor marks need slot and chunk arrays");
    }
    __atomic_store_n(&published_->services.descriptors, marks, __ATOMIC_RELEASE);
}
void AlignedTargets::build(std::span<const GuestEntry> entries, size_t limit) {
    if (entries.empty()) {
        return;
    }
    auto highest = std::ranges::max(entries, {}, &GuestEntry::rva).rva;
    if (highest >= limit) {
        throw std::runtime_error("invalid lifted range");
    }
    std::vector<Block> blocks(1 + (highest >> 10));
    for (auto [rva, function] : entries) {
        if (!function) {
            throw std::runtime_error("null lifted entry");
        }
        if (rva & 15) {
            continue;
        }
        auto bit = uint64_t{1} << ((rva >> 4) & 63);
        auto& block = blocks[rva >> 10];
        if (block.occupied & bit) {
            throw std::runtime_error("duplicate lifted entry");
        }
        block.occupied |= bit;
    }
    unsigned count = 0;
    for (auto& block : blocks) {
        block.first = count;
        count += std::popcount(block.occupied);
    }
    std::vector<GuestFunction> functions(count);
    blocks_.swap(blocks);
    for (auto [rva, function] : entries) {
        if (!(rva & 15)) {
            functions[index(rva)] = function;
        }
    }
    functions_.swap(functions);
}
void Host::install(GuestDispatch& dispatch, size_t size, std::span<const GuestEntry> entries) {
    if (entries.empty()) {
        return;
    }
    std::scoped_lock guard(published_->registration);
    auto at = published_->tableCount.load(std::memory_order_relaxed);
    if (at == published_->tables.size()) {
        throw std::length_error("too many lifted units");
    }
    const auto base = reinterpret_cast<uint64_t>(dispatch.image);
    const bool main = &dispatch == &interface_;
    const bool first = main && !published_->primaryReady.load(std::memory_order_relaxed);
    for (auto [rva, function] : entries) {
        if (!function || rva >= size || (main && primary_.find(rva)) ||
            published_->lookup(base + rva).function) {
            throw std::runtime_error("invalid lifted entry");
        }
    }
    Published::Table table{&dispatch, size, 0, {}};
    table.build(entries, first);
    table.locate(entries.front().function);
    if (table.textBytes) {
        Published::Boundary::install();
        published_->protectedCode.store(true, std::memory_order_release);
    }
    if (first) {
        primary_.build(entries, size);
    }
    published_->tables[at] = std::move(table);
    published_->tableCount.store(at + 1, std::memory_order_release);
    if (first) {
        published_->primaryReady.store(true, std::memory_order_release);
    }
}
void Host::attach(std::span<const GuestEntry> entries) {
    install(interface_, memory_.size(), entries);
    installStreamingPasses();
}
static std::string dllName(std::string_view input) {
    std::string name(input.substr(input.find_last_of("/\\") + 1));
    for (char& c : name) {
        if (c >= 'A' && c <= 'Z') {
            c = char(c + 32);
        }
    }
    if (!name.contains('.')) {
        name += ".dll";
    }
    return name;
}
size_t Host::libraryCount() const {
    std::scoped_lock lock(loader_);
    return libraries_.size();
}
uint64_t Host::addLibrary(std::string name, const Image& image,
                          std::span<const GuestEntry> entries) {
    std::scoped_lock lock(loader_);
    auto [it, inserted] = libraries_.try_emplace(dllName(name));
    if (!inserted) {
        throw std::runtime_error("duplicate DLL name");
    }
    auto& lib = it->second;
    lib.memory.resize(image.size);
    auto base = reinterpret_cast<uint64_t>(lib.memory.data());
    image.map(lib.memory, base);
    lib.dispatch = {lib.memory.data(), interface_.call, this, interface_.services};
    lib.entry = image.entry;
    lib.staticTls = image.directories[9].rva || image.tls.length || image.tls.zeros;
    lib.callbacks = image.callbacks;
    lib.imports = image.imports;
    lib.exports = image.exports;
    environment_->addModule(image, lib.memory);
    install(lib.dispatch, image.size, entries);
    return base;
}
uint64_t Host::module(std::string_view name) const {
    std::scoped_lock lock(loader_);
    if (name.empty() || dllName(name) == dllName(program_)) {
        return address(0);
    }
    auto found = libraries_.find(dllName(name));
    if (found != libraries_.end()) {
        return reinterpret_cast<uint64_t>(found->second.memory.data());
    }
    auto system = systemModules_.find(dllName(name));
    return system == systemModules_.end() ? 0 : reinterpret_cast<uint64_t>(system->second.data());
}
void Host::registerModules(std::span<const Import> imports) {
    std::scoped_lock guard(published_->registration);
    // These are host implementations, never native code loaded from an untrusted guest path.
    auto add = [&](std::string key) {
        if (libraries_.contains(key) || systemModules_.contains(key)) {
            return;
        }
        auto& bytes = systemModules_[std::move(key)];
        bytes.resize(65536);
        uint64_t base = reinterpret_cast<uint64_t>(bytes.data());
        guest_store(base, 16, 0x5a4d);
        guest_store(base + 60, 32, 128);
        guest_store(base + 128, 32, 0x4550);
        guest_store(base + 132, 16, 0x8664);
        guest_store(base + 148, 16, 240);
        guest_store(base + 150, 16, 0x2022);
        guest_store(base + 152, 16, 0x20b);
        guest_store(base + 176, 64, base);
        guest_store(base + 208, 32, bytes.size());
    };
    for (auto name :
         {"kernel32.dll", "kernelbase.dll", "ucrtbase.dll", "ntdll.dll", "oleaut32.dll",
          "xgameruntime.dll", "ws2_32.dll", "gameinput.dll", "mfplat.dll", "mfreadwrite.dll"}) {
        add(name);
    }
    for (auto& item : imports) {
        if (names_.contains(item.name)) {
            add(dllName(item.module));
        }
    }
}
std::string Host::modulePath(uint64_t base) const {
    std::scoped_lock lock(loader_);
    if (!base || base == address(0)) {
        return program_.contains(':') ? program_ : "G:\\" + program_;
    }
    for (auto& [key, lib] : libraries_) {
        if (reinterpret_cast<uint64_t>(lib.memory.data()) == base) {
            return "G:\\" + key;
        }
    }
    for (auto& [key, header] : systemModules_) {
        if (reinterpret_cast<uint64_t>(header.data()) == base) {
            return "C:\\Windows\\System32\\" + key;
        }
    }
    return {};
}
Bytes Host::moduleBytes(uint64_t base) const {
    std::scoped_lock lock(loader_);
    if (base == address(0)) {
        return memory_;
    }
    for (auto& [key, lib] : libraries_) {
        if (reinterpret_cast<uint64_t>(lib.memory.data()) == base) {
            return lib.memory;
        }
    }
    return {};
}
uint64_t Host::containingModule(uint64_t pc) const {
    std::scoped_lock lock(loader_);
    auto contains = [pc](auto& bytes) {
        auto base = reinterpret_cast<uint64_t>(bytes.data());
        return pc - base < bytes.size() ? base : 0;
    };
    if (auto base = contains(memory_)) {
        return base;
    }
    for (auto& [key, lib] : libraries_) {
        if (auto base = contains(lib.memory)) {
            return base;
        }
    }
    for (auto& [key, header] : systemModules_) {
        if (auto base = contains(header)) {
            return base;
        }
    }
    return 0;
}
bool Host::notify(const Loaded& lib, uint32_t reason) {
    auto base = reinterpret_cast<uint64_t>(lib.memory.data());
    std::array<uint64_t, 3> args{base, reason, 0};
    auto entry = [&]() {
        if (!lib.entry) {
            return true;
        }
        auto result = invokeAddress(base + lib.entry, args);
        return result && (reason != 1 || uint32_t(result->r[0]));
    };
    bool detach = reason == 0 || reason == 3;
    if (detach && !entry()) {
        return false;
    }
    for (auto callback : lib.callbacks) {
        if (!invokeAddress(base + callback, args)) {
            return false;
        }
    }
    return detach || entry();
}
bool Host::disableThreadCalls(uint64_t module) {
    std::scoped_lock guard(loader_);
    for (auto& [key, lib] : libraries_) {
        if (reinterpret_cast<uint64_t>(lib.memory.data()) == module && !lib.staticTls) {
            lib.skipThreads = true;
            return true;
        }
    }
    return false;
}
bool Host::threadLibraries(bool start) {
    std::scoped_lock guard(loader_);
    for (size_t i = 0; i < initialized_.size(); i++) {
        auto& lib = *initialized_[start ? i : initialized_.size() - i - 1];
        if (!lib.skipThreads && !notify(lib, start ? 2 : 3)) {
            return false;
        }
    }
    return true;
}
bool Host::retainModule(uint64_t module, bool) {
    // Both title images and host modules stay mapped until process detach.
    // There is no host load count for FreeLibrary to decrement.
    return module && !modulePath(module).empty();
}
void Host::start(Loaded& lib) {
    if (lib.visited) {
        return;
    }
    lib.visited = true;
    for (auto& item : lib.imports) {
        auto next = libraries_.find(dllName(item.module));
        if (next != libraries_.end()) {
            start(next->second);
        }
    }
    if (!notify(lib, 1)) {
        throw std::runtime_error("DLL initialization failed: " +
                                 modulePath(reinterpret_cast<uint64_t>(lib.memory.data())));
    }
    initialized_.push_back(&lib);
}
void Host::startLibraries() {
    std::scoped_lock lock(loader_);
    try {
        initialized_.reserve(libraries_.size());
        for (auto& [key, lib] : libraries_) {
            start(lib);
        }
        watchStreaming(true);
    } catch (...) {
        stopLibraries();
        throw;
    }
}
void Host::stopLibraries() {
    std::scoped_lock lock(loader_);
    watchStreaming(false);
    while (!initialized_.empty()) {
        auto* lib = initialized_.back();
        initialized_.pop_back();
        notify(*lib, 0);
    }
    for (auto& [key, lib] : libraries_) {
        lib.visited = false;
    }
}
uint64_t Host::resolve(std::span<const Export> exports, uint64_t base, std::string_view name,
                       uint32_t ordinal, unsigned depth) const {
    auto found = std::ranges::find_if(exports, [&](const Export& item) {
        return name.empty() ? item.ordinal == ordinal : item.name == name;
    });
    if (found == exports.end() || !found->rva) {
        return 0;
    }
    if (found->forward.empty()) {
        return base + found->rva;
    }
    std::string_view route = found->forward;
    auto dot = route.rfind('.');
    if (dot == std::string_view::npos || !dot || dot + 1 == route.size()) {
        return 0;
    }
    auto next = module(route.substr(0, dot));
    auto symbol = route.substr(dot + 1);
    if (symbol.front() != '#') {
        return exportTarget(next, symbol, 0, depth + 1);
    }
    uint32_t id = 0;
    auto end = symbol.data() + symbol.size();
    auto parsed = std::from_chars(symbol.data() + 1, end, id);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        return 0;
    }
    return exportTarget(next, {}, id, depth + 1);
}
uint64_t Host::procedure(uint64_t base, std::string_view name, uint32_t ordinal) const {
    std::scoped_lock lock(loader_);
    return exportTarget(base, name, ordinal, 0);
}
std::string_view socketSymbol(uint32_t ordinal);
static std::string_view systemSymbol(std::string_view module, std::string_view name,
                                     uint32_t ordinal) {
    constexpr std::string_view platform[]{"MFStartup",         "MFShutdown",
                                          "MFGetSystemTime",   "MFCreateAttributes",
                                          "MFCreateMediaType", "MFCreateSourceResolver"};
    constexpr std::string_view readers[]{"MFCreateSourceReaderFromMediaSource",
                                         "MFCreateSourceReaderFromURL",
                                         "MFCreateSourceReaderFromByteStream"};
    if ((module == "mfplat.dll") != std::ranges::contains(platform, name) ||
        (module == "mfreadwrite.dll") != std::ranges::contains(readers, name)) {
        return {};
    }
    if (module == "gameinput.dll" && name.empty() && ordinal == 1) {
        return "GameInputCreate";
    }
    if (module == "ws2_32.dll" && name.empty()) {
        return socketSymbol(ordinal);
    }
    if (module == "oleaut32.dll" && name.empty()) {
        if (ordinal == 4) {
            return "SysAllocStringLen";
        }
        if (ordinal == 6) {
            return "SysFreeString";
        }
    }
    return name;
}
uint64_t Host::exportTarget(uint64_t base, std::string_view name, uint32_t ordinal,
                            unsigned depth) const {
    if (!base || depth > 32) {
        return 0;
    }
    if (base == address(0)) {
        return resolve(exports_, base, name, ordinal, depth);
    }
    for (auto& [key, lib] : libraries_) {
        if (reinterpret_cast<uint64_t>(lib.memory.data()) == base) {
            return resolve(lib.exports, base, name, ordinal, depth);
        }
    }
    for (auto& [key, header] : systemModules_) {
        if (reinterpret_cast<uint64_t>(header.data()) == base) {
            name = systemSymbol(key, name, ordinal);
            std::scoped_lock guard(published_->registration);
            auto it = names_.find(name);
            return it == names_.end() ? 0 : thunk(it->second);
        }
    }
    return 0;
}
uint64_t Host::address(uint32_t rva) const {
    if (rva >= memory_.size()) {
        throw std::out_of_range("invalid guest address");
    }
    return reinterpret_cast<uint64_t>(memory_.data() + rva);
}
size_t Host::patch(std::span<uint8_t> memory, std::span<const Import> imports) {
    size_t count = 0;
    for (auto& item : imports) {
        if (uint64_t(item.slot) + 8 > memory.size()) {
            throw std::runtime_error("IAT outside image");
        }
        auto target = procedure(module(item.module), item.name, item.ordinal);
        guest_release(reinterpret_cast<uint64_t>(memory.data() + item.slot), 64, target);
        count += target != 0;
    }
    return count;
}
std::vector<Import> Host::missingImports(const Image& image) const {
    std::scoped_lock lock(loader_);
    std::vector<Import> result;
    auto collect = [&](Bytes memory, std::span<const Import> items) {
        for (const auto& item : items) {
            if (uint64_t(item.slot) + 8 <= memory.size() &&
                !guest_acquire(reinterpret_cast<uint64_t>(memory.data() + item.slot), 64)) {
                result.push_back(item);
            }
        }
    };
    collect(memory_, image.imports);
    for (auto& [key, lib] : libraries_) {
        collect(lib.memory, lib.imports);
    }
    return result;
}
void Host::requireMethods(std::span<uint64_t> slots, std::string_view type) {
    std::scoped_lock guard(published_->registration);
    if (std::getenv("MARTINI_INSPECT_METHODS")) {
        std::string populated;
        for (auto target : slots) {
            populated += importIndex(target) < bindings_.size() ? '1' : '0';
        }
        std::fprintf(stderr, "interface %.*s %s\n", int(type.size()), type.data(),
                     populated.c_str());
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        if (!slots[i]) {
            slots[i] = trapBase + traps_.size();
            traps_.push_back({std::string(type), "method " + std::to_string(i), 0});
        } else if (importIndex(slots[i]) < bindings_.size()) {
            auto index = importIndex(slots[i]);
            auto [it, fresh] =
                methodNames_.try_emplace(index, std::string(type) + "." + std::to_string(i));
            if (fresh) {
                bindings_[index].name_.store(it->second.c_str(), std::memory_order_release);
            }
        }
    }
}
void Host::installMissingImports(const Image& image, Unimplemented policy, bool diagnostic) {
    std::scoped_lock lock(loader_, published_->registration);
    diagnose_ = diagnostic;
    // As in BareMetalVI's bind_imports, the policy applies when called, not when
    // linked. Share a reporting thunk across DLLs importing the same function.
    std::map<std::tuple<std::string, std::string, uint16_t>, uint64_t> sites;
    auto mark = [&](std::span<uint8_t> memory, std::span<const Import> items) {
        for (const auto& item : items) {
            if (uint64_t(item.slot) + 8 > memory.size()) {
                throw std::runtime_error("IAT outside image");
            }
            auto slot = reinterpret_cast<uint64_t>(memory.data() + item.slot);
            if (guest_acquire(slot, 64)) {
                continue;
            }
            auto [site, fresh] = sites.try_emplace({dllName(item.module), item.name, item.ordinal},
                                                   trapBase + traps_.size());
            guest_release(slot, 64, site->second);
            if (fresh) {
                traps_.push_back(item);
            }
        }
    };
    mark(memory_, image.imports);
    for (auto& [key, lib] : libraries_) {
        mark(lib.memory, lib.imports);
    }
    if (policy == Unimplemented::zero) {
        for (auto& [key, target] : sites) {
            zeroImports_.try_emplace(target);
        }
    }
}
size_t Host::link(const Image& image) {
    std::scoped_lock lock(loader_);
    registerModules(image.imports);
    return patch(memory_, image.imports);
}
Host::Links Host::linkLibraries() {
    std::scoped_lock lock(loader_);
    Links report;
    for (auto& [key, lib] : libraries_) {
        registerModules(lib.imports);
    }
    for (auto& [key, lib] : libraries_) {
        report.count += patch(lib.memory, lib.imports);
        report.total += lib.imports.size();
    }
    return report;
}
int Host::missingCall(GuestCpu& cpu, uint64_t target) {
    bool fresh, recorded = false;
    auto base = containingModule(target);
    auto from = containingModule(runningTarget);
    {
        std::scoped_lock guard(published_->registration);
        auto& seen = published_->unresolved;
        fresh = seen.size() == 2048 ? !seen.contains(target) : seen.insert(target).second;
        recorded = fresh && published_->recordSeed(base, target, from, runningTarget);
    }
    auto fallback = published_->fallback.load(std::memory_order_acquire);
    if (diagnose_ && fresh) {
        if (base == address(0)) {
            std::fprintf(stderr, "missing function: %u\n", uint32_t(target - base));
        } else {
            std::fprintf(stderr, "module offset: %u\n", uint32_t(target - base));
            std::fprintf(stderr, "untranslated call in %s\n",
                         base ? modulePath(base).c_str() : "unmapped region");
        }
    }
    if (fallback) {
        return fallback(cpu, target, runningTarget);
    }
    if (diagnose_ || recorded) {
        requestExit(0xc000001d);
    }
    return -1;
}
namespace {
struct ImportHistory {
    struct Item {
        size_t index;
        bool nonzero;
    };
    std::array<Item, 32> calls{};
    size_t cursor = 0;
    // The rolling call stack is thread-local. Only formatting a trace needs
    // the registry, whose method names can grow as new modules are attached.
    void record(size_t index, uint64_t result, const auto& methods,
                std::recursive_mutex& registry) {
        static const bool trace = std::getenv("MARTINI_TRACE_METHODS") != nullptr;
        push(index, result != 0);
        if (trace) {
            std::scoped_lock guard(registry);
            auto it = methods.find(index);
            if (it != methods.end()) {
                std::fprintf(stderr, "method: %s (%s)\n", it->second.c_str(),
                             result == 0                ? "zero"
                             : (result >> 16) == 0x8007 ? "invalid"
                                                        : "nonzero");
            }
        }
    }
    static std::string label(size_t index, const auto& names, const auto& methods) {
        if (auto method = methods.find(index); method != methods.end()) {
            return method->second;
        }
        auto entry =
            std::ranges::find_if(names, [index](auto& pair) { return pair.second == index; });
        return entry != names.end() ? entry->first : std::to_string(index);
    }
    using Clock = std::chrono::steady_clock;
    // Progress from a single thread cannot show a call that never returned.
    // Let other diagnostic threads report the last transition at the guest ABI.
    struct Transition {
        std::mutex lock;
        Clock::time_point changed{};
        size_t index = 0;
        uint64_t image = 0;
        uint32_t tid = 0, caller = 0;
        // One writer per thread. Keep the sequence and RVA in a single sample
        // to distinguish a tight guest loop from a busy worker between imports.
        uint32_t calls = 0;
        std::atomic_uint64_t dispatched = 0;
        Clock::time_point nextReport{};
        // A final job decrement tail-calls the SetEvent thunk. Its stack return
        // address names the caller's caller, so retain the previous dispatch.
        static constexpr size_t eventSlots = 4096;
        static inline std::array<std::atomic_uint64_t, eventSlots> producers{};
        uint32_t waiting = 0;
        // A worker can iterate for seconds without any import. Capture one
        // short sequence of calls, never the guest data or stack contents.
        uint32_t uninterrupted = 0;
        std::array<uint32_t, 40> sample{};
        void sampleDispatch(uint32_t rva) {
            constexpr uint32_t period = 1u << 28;
            auto offset = uninterrupted % period;
            if (uninterrupted < period || offset >= sample.size()) {
                return;
            }
            sample[offset] = rva;
            if (offset + 1 == sample.size()) {
                std::string sequence;
                for (auto target : sample) {
                    sequence += std::format(" {:x}", target);
                }
                std::fprintf(stderr, "guest loop tid=%u calls=%u sequence:%s\n", tid, uninterrupted,
                             sequence.c_str());
            }
        }
        // A join may still own deferred work after every priority ring drains.
        // Sample only the stalled join, with bounded reads outside guest locks.
        uint64_t join = 0;
        static bool readField(uint64_t at, auto& value) {
            mach_vm_size_t size = 0;
            return mach_vm_read_overwrite(mach_task_self(), at, sizeof(value),
                                          reinterpret_cast<mach_vm_address_t>(&value),
                                          &size) == KERN_SUCCESS &&
                   size == sizeof(value);
        }
        static void reportJoin(uint64_t object, uint32_t id, uint64_t image) {
            uint64_t event = 0, items = 0, table = 0;
            uint32_t count = 0, remaining = 0, targets = 0;
            if (!readField(object + 0x50, event) || event != id ||
                !readField(object + 0x3c, count) || !readField(object + 0x40, items) ||
                !readField(object + 0xb0, remaining) || !readField(object + 0xa8, targets)) {
                return;
            }
            readField(object, table);
            std::fprintf(stderr,
                         "guest join handle=%#x class=%#x count=%u remaining=%u targets=%u\n", id,
                         uint32_t(table - image), count, remaining, targets);
            if (count && count <= 16384 && items) {
                reportItems(items, count, object, id, image);
            }
        }
        static int readyBit(uint64_t item, unsigned index) {
            uint64_t owner = 0, scheduler = 0, word = 0;
            if (index >= 4096 || !readField(item + 0x80, owner) ||
                !readField(owner + 0xb8, scheduler) ||
                !readField(scheduler + 0x1870 + 8 * (index >> 6), word)) {
                return -1;
            }
            return int((word >> (~index & 63)) & 1);
        }
        static void reportPending(uint64_t item, unsigned index, unsigned state, unsigned mode,
                                  uint64_t image) {
            uint16_t deps = 0, ready = 0;
            uint8_t edges = 0;
            uint64_t callback = 0;
            std::array<uint8_t, 5> counts{};
            std::array<uint8_t, 4> flags{};
            readField(item + 0x50, callback);
            readField(item + 0x70, deps);
            readField(item + 0x72, edges);
            readField(item + 0xc9, counts);
            readField(item + 0xce, ready);
            readField(item + 0xf4, flags);
            std::fprintf(stderr,
                         "guest pending index=%u state=%u mode=%u deps=%u edges=%u "
                         "counts=%u/%u/%u/%u/%u ready=%u bit=%d flags=%u/%u/%u/%u fn=%#x\n",
                         index, state, mode, deps, edges, counts[0], counts[1], counts[2],
                         counts[3], counts[4], ready, readyBit(item, ready), flags[0], flags[1],
                         flags[2], flags[3],
                         callback - image < 0x6000000 ? uint32_t(callback - image) : 0);
        }
        static void reportItems(uint64_t items, uint32_t count, uint64_t object, uint32_t id,
                                uint64_t image) {
            std::array<unsigned, 5> modes{};
            std::array<unsigned, 5> states{};
            unsigned own = 0, pending = 0;
            for (unsigned i = 0; i < count; ++i) {
                uint64_t item = 0, owner = 0;
                uint8_t mode = 0;
                uint32_t state = 0;
                if (!readField(items + 8 * i, item) || !item || !readField(item + 0x80, owner) ||
                    !readField(item + 0xe0, mode) || !readField(item + 0xf0, state)) {
                    continue;
                }
                if (state && ++pending <= 12) {
                    reportPending(item, i, state, mode, image);
                }
                own += owner == object;
                ++modes[std::min<unsigned>(mode, 4)];
                ++states[std::min<unsigned>(state, 4)];
            }
            std::fprintf(
                stderr,
                "guest items handle=%#x same_owner=%u modes=%u/%u/%u/%u/%u states=%u/%u/%u/%u/%u\n",
                id, own, modes[0], modes[1], modes[2], modes[3], modes[4], states[0], states[1],
                states[2], states[3], states[4]);
        }
        void dispatch(uint32_t rva, const GuestCpu& cpu) {
            if ((++uninterrupted & 0x0fffffffu) < sample.size()) {
                sampleDispatch(rva);
            }
            if (rva == 0x5930) {
                auto id = uint32_t(cpu.r[1]);
                auto previous = uint32_t(dispatched.load(std::memory_order_relaxed));
                producers[(id >> 2) % eventSlots].store((uint64_t(id) << 32) | previous,
                                                        std::memory_order_relaxed);
            }
            dispatched.store((uint64_t(++calls) << 32) | rva, std::memory_order_relaxed);
        }
        bool inHost = false, reported = false;
        void enter(const GuestCpu& cpu, uint64_t base, size_t method, Clock::time_point now) {
            auto sp = cpu.r[4];
            uint64_t address = sp ? guest_load(sp, 64) : 0;
            std::scoped_lock guard(lock);
            changed = now;
            index = method;
            tid = uint32_t(guest_load(cpu.gs + 0x48, 32));
            image = base;
            caller = address - base <= UINT32_MAX ? uint32_t(address - base) : 0;
            uninterrupted = 0;
            join = caller == 0x509898d ? cpu.r[6] : 0;
            waiting = uint32_t(cpu.r[1]);
            dispatched.store(0, std::memory_order_relaxed);
            inHost = true;
            reported = false;
        }
        void leave(Clock::time_point now) {
            std::scoped_lock guard(lock);
            changed = now;
            inHost = false;
            reported = false;
        }
    };
    struct Observers {
        std::mutex lock;
        std::vector<std::weak_ptr<Transition>> threads;
        Clock::time_point next{};
        std::shared_ptr<Transition> attach() {
            std::scoped_lock guard(lock);
            auto entry = std::make_shared<Transition>();
            threads.emplace_back(entry);
            return entry;
        }
        void inspect(Clock::time_point now, uint64_t base, const auto& names, const auto& methods) {
            std::unique_lock guard(lock, std::try_to_lock);
            if (!guard || now < next) {
                return;
            }
            next = now + std::chrono::seconds(1);
            std::erase_if(threads, [](const auto& entry) { return entry.expired(); });
            for (const auto& weak : threads) {
                if (auto thread = weak.lock()) {
                    report(*thread, now, base, names, methods);
                }
            }
        }
        static void report(Transition& thread, Clock::time_point now, uint64_t base,
                           const auto& names, const auto& methods) {
            std::unique_lock guard(thread.lock, std::try_to_lock);
            if (!guard || thread.image != base ||
                (thread.reported && ((thread.inHost && !thread.join) || now < thread.nextReport)) ||
                now - thread.changed < std::chrono::seconds(3)) {
                return;
            }
            thread.reported = true;
            thread.nextReport = now + std::chrono::seconds(4);
            auto tid = thread.tid, caller = thread.caller;
            auto index = thread.index;
            bool inside = thread.inHost;
            auto last = thread.dispatched.load(std::memory_order_relaxed);
            auto waiting = thread.waiting;
            auto join = thread.join;
            auto producer = Transition::producers[(waiting >> 2) % Transition::eventSlots].load(
                std::memory_order_relaxed);
            guard.unlock();
            if (inside && join) {
                Transition::reportJoin(join, waiting, base);
            }
            if (inside && waiting && uint32_t(producer >> 32) == waiting) {
                std::fprintf(stderr, "guest event tid=%u caller=%#x handle=%#x producer=%#x\n", tid,
                             caller, waiting, uint32_t(producer));
            }
            std::fprintf(stderr,
                         "guest quiet tid=%u %s=%s return_rva=%#x last_guest=%#x calls=%u\n", tid,
                         inside ? "in" : "after", label(index, names, methods).c_str(), caller,
                         uint32_t(last), uint32_t(last >> 32));
        }
    };
    static Observers& observers() {
        static Observers registry;
        return registry;
    }
    std::shared_ptr<Transition> transition;
    struct ImportTime {
        Clock::duration total{}, longest{};
        size_t count = 0;
    };
    std::vector<ImportTime> timing;
    Clock::time_point since{};
    bool nested = false;
    // A guest callback can reenter dispatch. Only charge the outer call so
    // the per-thread wall time is not counted twice.
    void measure(Binding& binding, GuestCpu& cpu, size_t index, size_t count, uint64_t base) {
        static const bool timed =
            std::getenv("MARTINI_TRACE_PROGRESS") && std::getenv("MARTINI_IMPORT_TIMES");
        if (!timed || nested) {
            binding.invoke(cpu);
            return;
        }
        if (timing.size() < count) {
            timing.resize(count);
        }
        auto start = Clock::now();
        if (since == Clock::time_point{}) {
            since = start;
        }
        static const bool watch = std::getenv("MARTINI_TRACE_WAITS");
        if (watch && !transition) {
            transition = observers().attach();
        }
        if (transition) {
            transition->enter(cpu, base, index, start);
        }
        nested = true;
        binding.invoke(cpu);
        nested = false;
        auto now = Clock::now();
        if (transition) {
            transition->leave(now);
        }
        auto duration = now - start;
        auto& sample = timing[index];
        sample.longest = std::max(sample.longest, duration);
        sample.total += duration;
        ++sample.count;
    }
    void durations(Clock::time_point now, uint32_t tid, const auto& names, const auto& methods) {
        if (timing.empty() || nested || now - since < std::chrono::seconds(1)) {
            return;
        }
        auto millis = [](Clock::duration value) {
            return std::chrono::duration<double, std::milli>(value).count();
        };
        Clock::duration total{};
        std::string details;
        for (size_t i = 0; i < timing.size(); ++i) {
            const auto& sample = timing[i];
            total += sample.total;
            if (sample.total >= std::chrono::milliseconds(15)) {
                details += std::format(" {}={:.2f}ms/{}/max{:.2f}", label(i, names, methods),
                                       millis(sample.total), sample.count, millis(sample.longest));
            }
        }
        std::fprintf(
            stderr, "guest wall tid=%u window_ms=%.2f in_host_ms=%.2f outside_ms=%.2f:%s\n", tid,
            millis(now - since), millis(total), millis(now - since - total), details.c_str());
        std::ranges::fill(timing, ImportTime{});
        since = now;
    }
    void progress(const GuestCpu& cpu, const auto& names, const auto& methods,
                  std::recursive_mutex& registry) {
        static const bool enabled = std::getenv("MARTINI_TRACE_PROGRESS") != nullptr;
        if (!enabled || cursor % 128 != 1) {
            return;
        }
        static const auto start = Clock::now();
        thread_local Clock::time_point next{};
        auto now = Clock::now();
        if (now < next) {
            return;
        }
        next = now + std::chrono::seconds(4);
        std::scoped_lock guard(registry);
        if (transition) {
            observers().inspect(now, transition->image, names, methods);
        }
        durations(now, uint32_t(guest_load(cpu.gs + 0x48, 32)), names, methods);
        std::string recent;
        size_t previous = SIZE_MAX;
        for (size_t i = cursor > calls.size() ? cursor - calls.size() : 0; i < cursor; ++i) {
            auto [index, nz] = calls[i % calls.size()];
            if (previous == index) {
                continue;
            }
            previous = index;
            recent += " ";
            recent += label(index, names, methods);
            recent += nz ? '+' : '-';
        }
        std::fprintf(
            stderr, "guest progress t=%lld tid=%u calls=%zu:%s\n",
            (long long)std::chrono::duration_cast<std::chrono::seconds>(now - start).count(),
            uint32_t(guest_load(cpu.gs + 0x48, 32)), cursor, recent.c_str());
    }
    void push(size_t index, bool nonzero) {
        calls[cursor++ % calls.size()] = {index, nonzero};
    }
    void caller(Host& host, const GuestCpu& cpu, bool enabled, const auto& names,
                const auto& methods) const {
        if (!enabled) {
            return;
        }
        report(names, methods);
        uint64_t address = 0;
        mach_vm_size_t size = 0;
        if (mach_vm_read_overwrite(mach_task_self(), cpu.r[4], sizeof(address),
                                   reinterpret_cast<mach_vm_address_t>(&address),
                                   &size) != KERN_SUCCESS ||
            size != sizeof(address)) {
            return;
        }
        auto base = host.containingModule(address);
        if (base) {
            std::fprintf(stderr, "missing call return offset: %u in %s\n", uint32_t(address - base),
                         base == host.address(0) ? "main" : host.modulePath(base).c_str());
        }
    }
    void report(const auto& names, const auto& methods) const {
        for (size_t i = cursor > calls.size() ? cursor - calls.size() : 0; i < cursor; ++i) {
            auto [index, nz] = calls[i % calls.size()];
            if (auto method = methods.find(index); method != methods.end()) {
                std::fprintf(stderr, "guest API: %s (%s)\n", method->second.c_str(),
                             nz ? "nonzero" : "zero");
                continue;
            }
            auto it = std::ranges::find_if(names, [&](auto& pair) { return pair.second == index; });
            if (it != names.end()) {
                std::fprintf(stderr, "guest API: %s (%s)\n", it->first.c_str(),
                             nz ? "nonzero" : "zero");
            }
        }
    }
};
thread_local ImportHistory history;
} // namespace
int Host::dispatch(GuestCpu& cpu, uint64_t target) {
    if (exitCode() || LiftedFrame::pending) {
        return -1;
    }
    auto rva = target - reinterpret_cast<uint64_t>(interface_.image);
    const bool ready = published_->primaryReady.load(std::memory_order_acquire);
    if (auto function = ready ? primary_.find(rva) : nullptr) {
        if (diagnose_ && history.transition) {
            history.transition->dispatch(uint32_t(rva), cpu);
        }
        // A contended publication copies the completion context into the
        // scheduler's deferred ring. Keep the title's uncontended path for
        // this probe, including the original release and dispatch calls.
        if (rva == 0x560b0 && diagnose_) {
            static const bool serial = std::getenv("MARTINI_SERIAL_PUBLISH") != nullptr;
            if (serial) {
                static std::recursive_mutex publication;
                std::scoped_lock guard(publication);
                return execute(cpu, target, {function, &interface_});
            }
        }
        auto code = execute(cpu, target, {function, &interface_});
        if (code < -1 && diagnose_) {
            reportFault(cpu, target, code);
        }
        return code;
    }
    return dispatchOther(cpu, target);
}
int Host::dispatchMissing(GuestCpu& cpu, uint64_t target) {
    std::scoped_lock guard(published_->registration);
    if (target - trapBase >= traps_.size()) {
        return -1;
    }
    const auto& item = traps_[target - trapBase];
    auto site = zeroImports_.find(target);
    const bool stop = site == zeroImports_.end();
    if (stop || !site->second.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "missing import: %s!%s%s\n", item.module.c_str(),
                     item.name.empty() ? ("#" + std::to_string(item.ordinal)).c_str()
                                       : item.name.c_str(),
                     stop ? "" : "; returning zero");
    }
    if (stop) {
        requestExit(0xc0000139);
        return -1;
    }
    cpu.r[0] = 0;
    cpu.r[4] += 8;
    return 0;
}
int Host::dispatchOther(GuestCpu& cpu, uint64_t target) {
    auto count = published_->importCount.load(std::memory_order_acquire);
    if (auto index = importIndex(target); index < count) {
        auto& binding = *published_->imports[index];
        if (!diagnose_) {
            binding.invoke(cpu);
        } else {
            history.measure(binding, cpu, index, count,
                            reinterpret_cast<uint64_t>(interface_.image));
            history.record(index, cpu.r[0], methodNames_, published_->registration);
            history.progress(cpu, names_, methodNames_, published_->registration);
        }
        if (LiftedFrame::pending) {
            return -1;
        }
        cpu.r[4] += 8;
        return exitCode() ? -1 : 0;
    }
    if (target >= trapBase) {
        return dispatchMissing(cpu, target);
    }
    auto entry = findTarget(target);
    if (!entry.function) {
        if (diagnose_) {
            std::scoped_lock guard(loader_, published_->registration);
            history.caller(*this, cpu, true, names_, methodNames_);
        }
        return missingCall(cpu, target);
    }
    auto code = execute(cpu, target, entry);
    if (code < -1 && diagnose_) {
        reportFault(cpu, target, code);
    }
    return code;
}
void Host::reportFault(GuestCpu&, uint64_t target, int code) {
    requestExit(0x80000003);
    {
        std::scoped_lock guard(published_->registration);
        history.report(names_, methodNames_);
    }
    auto base = containingModule(target);
    std::fprintf(stderr, "fault %d in %s\nmodule offset: %u\n", code, modulePath(base).c_str(),
                 uint32_t(target - base));
}
std::optional<GuestCpu> Host::invoke(uint32_t rva, std::span<const uint64_t> arguments,
                                     uint32_t floatMask) {
    return invokeAddress(address(rva), arguments, floatMask);
}
namespace {
// rt_host.c::rt_call_guest: a nested import's callbacks borrow its thread's
// stack. Keep the parent accessible while the new guest frame is active.
struct CallbackFrame {
    static thread_local CallbackFrame* current;
    CallbackFrame* previous = current;
    GuestCpu* parent = activeCaller;
    const char* import = activeImport;
    uint64_t slot;
    explicit CallbackFrame(uint64_t sp) : slot(sp) {
        current = this;
        activeCaller = nullptr;
        activeImport = nullptr;
    }
    ~CallbackFrame() {
        activeCaller = parent;
        activeImport = import;
        current = previous;
    }
};
thread_local CallbackFrame* CallbackFrame::current;
} // namespace
bool Binding::callbackContext(uint64_t slot, GuestCpu& cpu, uint64_t& rip, uint64_t& rsp) {
    for (auto* frame = CallbackFrame::current; frame; frame = frame->previous) {
        if (frame->slot == slot && frame->parent) {
            cpu = *frame->parent;
            rip = guest_load(cpu.r[4], 64);
            rsp = cpu.r[4] + 8;
            return true;
        }
    }
    return false;
}
std::optional<GuestCpu> Host::enterCallback(uint64_t target, std::span<const uint64_t> arguments,
                                            uint32_t floatMask, uint64_t gs, uint64_t top) {
    auto need = (0x28 + 8 * (arguments.size() > 4 ? arguments.size() - 4 : 0) + 15) & ~uint64_t{15};
    top &= ~uint64_t{15};
    if (top < need + 8 || top - need - 8 < guest_load(gs + 16, 64) + 0x1000) {
        requestExit(0xc00000fd);
        return std::nullopt;
    }
    GuestCpu cpu{};
    cpu.gs = gs;
    cpu.r[4] = top - need - 8;
    guest_store(cpu.r[4], 64, 0);
    for (size_t i = 0; i < arguments.size(); ++i) {
        if (i >= 4) {
            guest_store(cpu.r[4] + 8 * (i + 1), 64, arguments[i]);
        } else if ((floatMask >> i) & 1) {
            cpu.x[i].q[0] = arguments[i];
        } else {
            cpu.r[win64[i]] = arguments[i];
        }
    }
    CallbackFrame frame(cpu.r[4]);
    if (dispatch(cpu, target) != 0) {
        return std::nullopt;
    }
    return cpu;
}
std::optional<GuestCpu> Host::invokeAddress(uint64_t target, std::span<const uint64_t> arguments,
                                            uint32_t floatMask, size_t stackSize) {
    if (arguments.size() > 24) {
        throw std::invalid_argument("too many guest arguments");
    }
    if (activeCaller && activeCaller->gs && &ThreadEnvironment::currentHost() == this) {
        auto sp = activeCaller->r[4];
        if (sp < 0x200 || sp > guest_load(activeCaller->gs + 8, 64)) {
            requestExit(0xc00000fd);
            return std::nullopt;
        }
        return enterCallback(target, arguments, floatMask, activeCaller->gs, sp - 0x200);
    }
    std::vector<uint64_t> stack((std::clamp<size_t>(stackSize, 65536, 128 << 20) + 15) / 16 * 2);
    ThreadEnvironment::Activation thread(*environment_, stack);
    auto top = reinterpret_cast<uint64_t>(stack.data() + stack.size());
    return enterCallback(target, arguments, floatMask, thread.address(), top - 0x100);
}
} // namespace martini::xbox
