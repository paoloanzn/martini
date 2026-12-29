#pragma once
#include "cpu_translation/guest_registers.h"
#include "xbox_host/pe_image.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <deque>
#include <ffi/ffi.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string_view>
#include <unordered_map>

namespace martini {
class Events;
class PresentPlanes;
} // namespace martini
namespace martini::xbox {
using NativeFunction = void (*)();
using RawImport = void (*)(GuestCpu&);
struct Binding {
    explicit Binding(std::string_view signature, NativeFunction function,
                     std::string_view name = "?");
    explicit Binding(std::string_view name, RawImport raw);
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;
    void invoke(GuestCpu& cpu);
    static GuestCpu& caller();
    static const char* currentImport();
    const char* name() const {
        return name_.load(std::memory_order_acquire);
    }
    static bool callbackContext(uint64_t slot, GuestCpu& cpu, uint64_t& rip, uint64_t& rsp);

  private:
    ffi_cif cif_{};
    std::array<ffi_type*, 24> arguments_{};
    friend class Host;
    void callNative(GuestCpu& cpu);
    NativeFunction function_ = nullptr;
    RawImport raw_ = nullptr;
    std::string signature_, registeredName_;
    std::atomic<const char*> name_;
};
class ThreadEnvironment;
class GameRuntime;
class WaitHandles;
class OfflineHttp;
class DspConvolution;
class OpusStreams;
class AudioProcessor;
class SpatialAudio;
class CallbackPool;
class GraphicsDevice;
class WindowMessages;
class DirectStorage;
class GameInput;
class Winsock;
class TitleDrives;
class VirtualMemory;
class EventProviders;
class StandardStreams;
class GuestHeap;
class ProcessStartup;
class ProcessArguments;
// A block covers 64 potential aligned call targets in 1 KiB of guest code.
// A rank within its occupied bits selects an entry without a sparse pointer table.
class AlignedTargets {
    struct Block {
        uint64_t occupied = 0;
        uint32_t first = 0;
    };
    std::vector<Block> blocks_;
    std::vector<GuestFunction> functions_;
    size_t index(uint64_t rva) const {
        auto& block = blocks_[rva >> 10];
        uint64_t bit = uint64_t{1} << ((rva >> 4) & 63);
        return block.first + std::popcount(block.occupied & (bit - 1));
    }

  public:
    void build(std::span<const GuestEntry> entries, size_t limit);
    GuestFunction find(uint64_t rva) const {
        if ((rva & 15) || (rva >> 10) >= blocks_.size()) {
            return nullptr;
        }
        uint64_t bit = uint64_t{1} << ((rva >> 4) & 63);
        if (!(blocks_[rva >> 10].occupied & bit)) {
            return nullptr;
        }
        return __atomic_load_n(&functions_[index(rva)], __ATOMIC_ACQUIRE);
    }
    GuestFunction replace(uint32_t rva, GuestFunction replacement) {
        if (find(rva)) {
            return __atomic_exchange_n(&functions_[index(rva)], replacement, __ATOMIC_ACQ_REL);
        }
        return nullptr;
    }
    bool empty() const {
        return functions_.empty();
    }
};
class Host {
  public:
    explicit Host(const Image& image, const std::filesystem::path& title = {},
                  const std::string& program = "title.exe");
    ~Host();
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
    template <typename T> void bind(std::string name, std::string_view signature, T function) {
        bindNative(std::move(name), signature, reinterpret_cast<NativeFunction>(function));
    }
    template <typename T> uint64_t method(std::string_view signature, T function) {
        return registerNative(signature, reinterpret_cast<NativeFunction>(function));
    }
    std::optional<GuestCpu> invokeAddress(uint64_t target, std::span<const uint64_t> arguments = {},
                                          uint32_t floatMask = 0, size_t stackSize = 1 << 20);
    GameRuntime& runtime() {
        return *runtime_;
    }
    void attach(std::span<const GuestEntry> entries);
    void bindRaw(std::string name, RawImport raw);
    const char* importName(uint64_t target) const;
    using Fallback = int (*)(GuestCpu&, uint64_t target, uint64_t caller);
    void setFallback(Fallback fallback);
    void trackTranslation(uint64_t base, std::string stem, std::filesystem::path seeds);
    size_t unresolvedCount() const;
    // These cells and the two byte arrays must outlive concurrent guest accesses.
    void setDescriptorMarks(const GuestDescriptorMarks* marks);
    struct Fault {
        int signal, code;
        uint32_t syndrome;
        uint64_t hostPc, address;
        GuestCpu* cpu;
    };
    using FaultHook = void (*)(Host&, const Fault&);
    void setFaultHook(FaultHook hook);
    // A successful request unwinds to the chosen guest frame on return from
    // the import. The caller must return immediately, without further guest calls.
    bool resume(const GuestCpu& context, uint64_t rip, uint64_t returnAddress = 0);
    size_t link(const Image& image);
    uint64_t addLibrary(std::string name, const Image& image, std::span<const GuestEntry> entries);
    struct Links {
        size_t count = 0, total = 0;
    };
    Links linkLibraries();
    std::vector<Import> missingImports(const Image& image) const;
    void startLibraries();
    void requireMethods(std::span<uint64_t> slots, std::string_view type);
    void setDisplay(std::shared_ptr<PresentPlanes> presenter);
    void setTelemetry(std::shared_ptr<Events> events);
    std::array<uint64_t, 3> drawn() const;
    void observeStreamingFrame(uint64_t draws);
    void inputBoundary(bool start);
    enum class Unimplemented { trap, zero };
    void installMissingImports(const Image& image, Unimplemented policy, bool diagnostic);
    bool diagnostic() const {
        return diagnose_;
    }
    void requestExit(uint32_t code);
    std::optional<uint32_t> exitCode() const {
        auto code = exit_.load();
        if (code != UINT64_MAX) {
            return uint32_t(code);
        }
        return {};
    }

    void stopLibraries();
    bool threadLibraries(bool start);
    void finishThread();
    void stopThreads();
    char mountStorageDrive(const std::filesystem::path& path);
    void mountDrive(char letter, const std::filesystem::path& path, bool writable);
    uint64_t installedBytes() const;
    int openForStreaming(const char16_t* path);
    struct PageRun {
        uint64_t destination, source, size;
    };
    bool mapPool(std::span<const PageRun> plan);
    struct GpuMapping {
        uint64_t address, size;
        std::shared_ptr<uint8_t> backing;
    };
    std::optional<GpuMapping> gpuMappingAt(uint64_t address) const;
    uint64_t gpuMappingGeneration() const;
    struct GpuAddressMap {
        uint64_t generation;
        std::vector<GpuMapping> ranges;
    };
    std::shared_ptr<const GpuAddressMap> gpuMappings() const;
    std::shared_ptr<uint8_t> gpuBacking(uint64_t address, size_t bytes) const;
    std::shared_ptr<uint8_t> pageWindow(const uint64_t* pages, size_t offset, size_t length);
    bool writePhysical(const uint64_t* pages, size_t offset, Bytes data);
    bool closeFile(uint64_t id);
    uint64_t createAutoEvent();
    void closeEvent(uint64_t id);
    bool signalFileEvent(uint64_t id);
    bool disableThreadCalls(uint64_t module);
    bool retainModule(uint64_t module, bool retain);
    size_t libraryCount() const;
    std::string modulePath(uint64_t module) const;
    uint64_t containingModule(uint64_t pc) const;
    Bytes moduleBytes(uint64_t base) const;
    uint64_t module(std::string_view name) const;
    uint64_t procedure(uint64_t base, std::string_view name, uint32_t ordinal = 0) const;
    uint64_t address(uint32_t rva) const;
    std::span<uint8_t> mapping() {
        return memory_;
    }
    std::optional<GuestCpu> invoke(uint32_t rva, std::span<const uint64_t> arguments = {},
                                   uint32_t floatMask = 0);

  private:
    uint64_t registerNative(std::string_view signature, NativeFunction function,
                            std::string_view name = "?");
    uint64_t publishBinding();
    void bindNative(std::string name, std::string_view signature, NativeFunction function);
    std::optional<GuestCpu> enterCallback(uint64_t target, std::span<const uint64_t> arguments,
                                          uint32_t floatMask, uint64_t gs, uint64_t top);
    int dispatch(GuestCpu& cpu, uint64_t target);
    int dispatchOther(GuestCpu& cpu, uint64_t target);
    int dispatchMissing(GuestCpu& cpu, uint64_t target);
    void reportFault(GuestCpu&, uint64_t target, int code);
    int missingCall(GuestCpu& cpu, uint64_t target);
    int deliverFault(const Fault& fault);
    static int runFrame(GuestDispatch* d, GuestCpu* cpu, GuestBody body);
    std::atomic<uint64_t> exit_{UINT64_MAX};
    std::vector<Import> traps_;
    std::map<uint64_t, std::atomic_flag> zeroImports_;
    std::map<size_t, std::string> methodNames_;
    std::atomic_bool diagnose_{false};
    std::vector<uint8_t> memory_;
    std::deque<Binding> bindings_;
    std::map<std::string, size_t, std::less<>> names_;
    struct Loaded {
        std::vector<uint8_t> memory;
        GuestDispatch dispatch;
        std::vector<Import> imports;
        std::vector<Export> exports;
        uint32_t entry = 0;
        std::vector<uint32_t> callbacks;
        bool visited = false, staticTls = false, skipThreads = false;
    };
    struct Attached {
        GuestFunction function;
        GuestDispatch* dispatch;
    };
    AlignedTargets primary_;
    struct Published;
    std::unique_ptr<Published> published_;
    Attached findTarget(uint64_t target) const;
    int execute(GuestCpu& cpu, uint64_t target, Attached entry);
    std::map<std::string, Loaded, std::less<>> libraries_;
    std::vector<Export> exports_;
    std::vector<Loaded*> initialized_;
    std::map<std::string, std::vector<uint8_t>, std::less<>> systemModules_;
    std::string program_;
    mutable std::recursive_mutex loader_;
    void start(Loaded& lib);
    bool notify(const Loaded& lib, uint32_t reason);
    void registerModules(std::span<const Import> imports);
    uint64_t exportTarget(uint64_t base, std::string_view name, uint32_t ordinal,
                          unsigned depth) const;
    void install(GuestDispatch& dispatch, size_t size, std::span<const GuestEntry> entries);
    size_t patch(std::span<uint8_t> memory, std::span<const Import> imports);
    uint64_t resolve(std::span<const Export> exports, uint64_t base, std::string_view name,
                     uint32_t ordinal, unsigned depth) const;
    GuestDispatch interface_;
    friend class ProcessArguments;
    std::shared_ptr<ProcessArguments> arguments_;
    friend class ProcessStartup;
    std::shared_ptr<ProcessStartup> startup;
    friend class EventProviders;
    std::shared_ptr<EventProviders> providers_;
    friend class VirtualMemory;
    void installStreamingPasses();
    void watchStreaming(bool start);
    std::shared_ptr<VirtualMemory> memoryManager_;
    friend class TitleDrives;
    std::shared_ptr<TitleDrives> drives_;
    friend class Winsock;
    std::shared_ptr<Winsock> sockets_;
    friend class GameInput;
    void stopInput();
    void interruptGraphics();
    void finishGraphics();
    void stopStorage();
    std::shared_ptr<GameInput> input_;
    friend class DirectStorage;
    std::shared_ptr<DirectStorage> storage_;
    friend class WindowMessages;
    std::shared_ptr<WindowMessages> windows_;
    friend class GraphicsDevice;
    std::shared_ptr<GraphicsDevice> graphics_;
    friend class CallbackPool;
    uint32_t waitCallback(uint64_t handle, std::stop_token stop,
                          std::chrono::steady_clock::time_point deadline);
    void stopCallbacks();
    void interruptCallbacks();
    std::shared_ptr<CallbackPool> callbacks_;
    void stopAudio();
    friend class SpatialAudio;
    std::shared_ptr<SpatialAudio> audio_;
    friend class AudioProcessor;
    std::shared_ptr<AudioProcessor> processor_;
    friend class OpusStreams;
    std::shared_ptr<OpusStreams> opus_;
    friend class DspConvolution;
    std::shared_ptr<DspConvolution> dsp_;
    friend class OfflineHttp;
    std::shared_ptr<OfflineHttp> http_;
    friend class WaitHandles;
    friend class StandardStreams;
    std::shared_ptr<StandardStreams> streams_;
    friend class GuestHeap;
    std::shared_ptr<GuestHeap> heap_;
    std::shared_ptr<WaitHandles> waits;
    std::unique_ptr<ThreadEnvironment> environment_;
    std::unique_ptr<GameRuntime> runtime_;
};
} // namespace martini::xbox
