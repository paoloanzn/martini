#pragma once
#import <Metal/Metal.h>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
namespace martini::xbox {
class Host;
struct Image;
void installRayProbe(Host& host, const Image& image);
// Submissions and queue fences share one ordered producer/consumer boundary. A guest reset
// drops its reference to a closed recording, never the copy retained by pending submissions.
class SubmitJobs {
  public:
    enum class Kind { work, present, flush };
    struct Options {
        bool threaded = true, frame = false;
        size_t lead = 0;
        static Options launch();
    };
    explicit SubmitJobs(Options options = Options::launch()) : options_(options) {}
    ~SubmitJobs();
    bool send(Kind kind, std::function<void()> run);
    bool tryResume(std::function<void()> run);
    void flush();
    void finish();

  private:
    struct Job {
        Kind kind;
        std::function<void()> run;
    };
    Options options_;
    std::mutex lock_;
    std::condition_variable changed_;
    std::deque<Job> jobs_;
    std::thread worker_;
    size_t presents_ = 0, work_ = 0;
    bool closing_ = false;
    void start();
    bool room(Kind kind) const;
    void serve();
};
// A D3D fence can rewind. Each monotonically increasing run has its own
// Metal event, with an offset for the unlanded zero of a new run.
class MetalFence {
  public:
    struct Point {
        id<MTLSharedEvent> event = nil;
        uint64_t raw = 0;
        bool reached() const {
            return !event || event.signaledValue >= raw;
        }
        bool wait(uint64_t ms) const {
            return !event || [event waitUntilSignaledValue:raw timeoutMS:ms];
        }
    };
    MetalFence(id<MTLSharedEvent> event, uint64_t initial);
    uint64_t completed();
    Point encodeWait(uint64_t value);
    std::vector<Point> encodeSignal(uint64_t value);
    bool signal(uint64_t value);

  private:
    struct Epoch {
        id<MTLSharedEvent> event;
        uint64_t offset, first, last;
        std::vector<uint64_t> waits{};
        uint64_t raw(uint64_t value) const {
            return value == UINT64_MAX ? value : value + offset;
        }
        void advance(uint64_t value);
    };
    struct Carried {
        Point point;
        uint64_t target;
    };
    id<MTLSharedEvent> original_;
    std::atomic_bool initial_ = true;
    std::mutex lock_;
    std::deque<Epoch> epochs_;
    std::vector<Carried> carry_;
    uint64_t collect();
    void retire();
    void satisfy(uint64_t value, std::vector<Point>* gpu);
};
// A queue's serial advances at actual commit, never while a submission is held.
class MetalQueue {
  public:
    static id<MTLCommandQueue> make(id<MTLDevice> device, bool ordered);
    static void onRetire(id<MTLCommandBuffer> command, MTLCommandBufferHandler handler);
    static void owe(id<MTLCommandBuffer> command, id<MTLSharedEvent> event, uint64_t value);
    static void oweFill(id<MTLCommandBuffer> command, id<MTLBuffer> buffer, size_t offset,
                        size_t length, uint8_t value);
    static id<MTLSharedEvent> checkpoint(id<MTLCommandBuffer> command, std::string label);
    static void encoderErrors(NSError* error, const char* command);
    static size_t recoverLost();
    static bool drain(const std::function<void()>& service = {});
    static void committing(id<MTLCommandBuffer> command);
    static void commit(id<MTLCommandBuffer> command);
    static uint64_t made();
    static uint64_t inFlight(id<MTLCommandQueue> queue);
    static std::optional<std::pair<uint64_t, uint64_t>> progress(id<MTLCommandQueue> queue);
    static uint64_t workMark();
    static bool workDone(uint64_t before);
    static size_t unfinished(uint64_t begin, uint64_t end);
    static std::optional<double> lastEnd(uint64_t begin, uint64_t end);
    static uint64_t globalInFlight();
};
struct MetalResidency;
struct MetalBuffer {
    explicit MetalBuffer(id<MTLBuffer> buffer, bool pool = false);
    MetalBuffer(const MetalBuffer&) = delete;
    ~MetalBuffer();
    id<MTLBuffer> buffer;
    const uint64_t base, length;
    const bool pool;
    std::shared_ptr<std::atomic_bool> alive = std::make_shared<std::atomic_bool>(true);
    std::shared_ptr<MetalResidency> resident;
    std::atomic_bool isResident = false;
    mutable std::atomic_uint64_t gpu = 0;
    uint64_t address(uint64_t location) const;
    static uint64_t evicted();
    static uint64_t outside();
};
// Device-scoped policy and memory adapters, independent of title list lifetime.
class MetalBackend {
  public:
    struct Mode {
        bool heaps = false, pool = false;
    };
    struct Piece {
        size_t offset;
        void* source;
        size_t bytes;
    };
    struct Counts {
        uint64_t entryWrites = 0, setAdds = 0, setRemoves = 0, useResource = 0, heapResources = 0,
                 heapEntries = 0, heapAllocations = 0, heapSetBytes = 0, added = 0, queues = 0,
                 requests = 0;
    };
    static Mode residencyMode(const char* setting, bool supported, uint64_t bytes);
    static uint64_t physicalMemory();
    std::optional<uint32_t> freeMemory(uint64_t plainBytes) const;
    static std::optional<uint64_t> freeDisk(const char* path);
    static size_t passLimit(std::optional<size_t> explicitCount, bool overlap, size_t passes);
    bool open(id<MTLDevice> device);
    id<MTLCommandQueue> makeQueue() const;
    uint64_t workingSet() const;
    bool supportsErrorSafeEventWait() const {
        return true;
    }
    bool readsDispatchRanges() const;
    static bool barrierAfter(std::string_view hash);
    bool residencySets() const {
        return mode_.heaps;
    }
    // Opaque triangle lists, one BLAS shared by the instances. The transform
    // is the guest's row-major 3x4, not Metal's three rows of packed columns.
    using Position = std::array<float, 3>;
    using Triangle = std::array<Position, 3>;
    using Geometry = std::span<const Triangle>;
    // XboxBvhBuilder's 56-byte triangle description. A host read must never
    // retain pointers into a guest mapping that can be remapped.
    struct GeometryInput {
        uint32_t type, flags;
        uint64_t transform;
        uint32_t indexFormat, vertexFormat, indexCount, vertexCount;
        uint64_t indices, vertices, stride;
        using Read = std::function<bool(uint64_t, std::span<uint8_t>)>;
        bool triangle(const Read& read, uint32_t primitive, Triangle& result) const;
    };
    struct Instance {
        std::array<float, 12> transform{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        uint32_t id = 0, mask = 255, contribution = 0;
    };
    struct Ray {
        Position origin;
        float minimum;
        Position direction;
        float maximum;
        uint32_t mask = 255;
    };
    struct Hit {
        float distance, u, v;
        uint32_t primitive, geometry, instance, user, contribution;
    };
    struct TopLevel {
        uint64_t title = 0, header = 0;
        id<MTLAccelerationStructure> structure = nil;
        id<MTLBuffer> places = nil;
        size_t offset = 0;
        std::vector<id<MTLResource>> children;
        size_t instanceCount = 0;
        __weak id<MTLCommandBuffer> recording = nil;
        std::atomic_bool ready = false;
        bool valid(id<MTLDevice> device) const;
        void bind(id<MTLComputeCommandEncoder> encoder, unsigned slot) const;
    };
    using Prepared = std::shared_ptr<const TopLevel>;
    // The returned structure is usable after the build on this queue. Only
    // publish a completed build for other queues through prepareStructures.
    Prepared buildTriangles(id<MTLCommandBuffer> command, uint64_t title,
                            std::span<const Geometry> geometries,
                            std::span<const Instance> instances) const;
    id<MTLBuffer> traceRays(id<MTLCommandBuffer> command, const Prepared& top,
                            std::span<const Ray> rays) const;
    bool prepareStructures(std::span<const Prepared> ops);
    Prepared topLevel(uint64_t title) const;
    std::optional<uint64_t> structureHeader(std::optional<uint64_t> title) const;
    uint32_t topRefits() const;
    static bool textureWindow(bool requested, bool unalignedTyped) {
        return requested && unalignedTyped;
    }
    void withResidencySets(bool on, bool includePool = true);
    void withRequestedResidency(bool on);
    void withTopRefits(uint32_t count);
    void withPassesPerBuffer(size_t count) {
        passes_ = count;
    }
    size_t passesPerBuffer(size_t passes) const;
    bool reportsPasses() const;
    uint64_t commandBuffers() const;
    size_t alignment(MTLPixelFormat format, size_t element);
    bool traceFails(uint64_t frame, bool status) const;
    bool imageAtomics64() const {
        return [device_ supportsFamily:MTLGPUFamilyApple8];
    }
    bool rasterOrderGroups() const {
        return device_.areRasterOrderGroupsSupported;
    }
    uint64_t allocatedBytes() const {
        return device_.currentAllocatedSize;
    }
    using Buffer = std::shared_ptr<MetalBuffer>;
    Buffer registered(uintptr_t start, size_t bytes, const std::shared_ptr<uint8_t>& owner) const;
    // Only callers that rebase their offsets may share a larger physical suffix.
    Buffer wrap(void* base, size_t bytes, std::shared_ptr<uint8_t> owner = {},
                bool allowSuffix = false) const;
    id<MTLBuffer> alias(void* base, size_t bytes, std::shared_ptr<std::atomic_bool> released = {},
                        std::shared_ptr<uint8_t> owner = {}) const;
    Buffer stitch(size_t bytes, std::span<const Piece> pieces) const;
    Buffer host(size_t bytes) const;
    bool makeResident(id<MTLCommandQueue> queue, std::span<const Buffer> buffers);
    struct StableSet;
    // One handle per immutable, finalized list. Its owner already pins the
    // exact allocations; neither the backend nor idle table storage caches it.
    struct StableHeap {
        std::mutex lock;
        std::shared_ptr<StableSet> layer;
    };
    struct CommandHeaps {
        id<MTLResidencySet> set = nil;
        std::vector<std::shared_ptr<StableSet>> stable;
        // The table's completion handler owns these through commit and execution.
        std::vector<__unsafe_unretained id<MTLAllocation>> pending;
        size_t tables = 0, entries = 0;
        uint64_t bytes = 0;
        bool covered(id<MTLAllocation> allocation) const;
    };
    struct HeapCursor {
        size_t reads = 0, writes = 0;
        bool added = false;
    };
    using Resources = std::span<const __unsafe_unretained id<MTLResource>>;
    bool collectStableHeap(CommandHeaps& heaps, StableHeap& cache, Resources resources);
    bool collectHeap(CommandHeaps& heaps, HeapCursor& cursor, id<MTLBuffer> data, Resources reads,
                     Resources writes);
    void commitHeaps(CommandHeaps& heaps);
    void bindHeaps(id<MTLCommandBuffer> command, const CommandHeaps& heaps);
    Counts counts() const;
    void namePipeline(uint32_t tag, std::string_view name) const;
    void noteFill(uint64_t address, std::string name);
    void encodedFill(id<MTLCommandBuffer> command, uint64_t address);
    void encodeGate(id<MTLComputeCommandEncoder> encoder, uint32_t tag);
    using GateParams = std::array<uint32_t, 4>;
    static id<MTLComputePipelineState> recordFilter(id<MTLDevice> device, bool trace);
    static void gatherGates(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> input,
                            id<MTLBuffer> output, GateParams* params, size_t count);
    static id<MTLComputePipelineState> dispatchScanner(id<MTLDevice> device);
    uint64_t gateDispatches() const;
    bool tracesFills() const {
        return bool(gateStats_);
    }
    id<MTLDepthStencilState> defaultDepth() const {
        return defaultDepth_;
    }

  private:
    id<MTLDevice> device_ = nil;
    id<MTLDepthStencilState> defaultDepth_ = nil;
    id<MTLBuffer> gateStats_ = nil;
    Mode mode_;
    std::shared_ptr<MetalResidency> sets_;
    std::array<std::atomic_uint16_t, 256> alignments_{};
    bool overlap_ = false, fails_ = false, status_ = false;
    uint64_t every_ = 0;
    std::optional<size_t> passes_;
    void readOptions();
};
struct MemoryPoint {
    enum Operation { compare, write, gpuTime, systemTime } op;
    uint32_t bytes;
    uint64_t address, value;
    uint64_t mask = UINT64_MAX;
    uint32_t comparison = 0;
};
// A GPU signal makes preceding writes visible before testing a guest predicate.
// A second signal resumes that queue, leaving other queues free to satisfy it.
class QueueDependencies {
  public:
    enum class Kind { action, fence, memory, signal };
    // Queue entries own this identity, not a guest address. A released fence can
    // therefore finish its held signals and waits even if its address is reused.
    class Fence;
    using Timeline = std::shared_ptr<Fence>;
    class Unmade;
    using Ticket = std::shared_ptr<Unmade>;
    using Factory = std::function<id<MTLCommandQueue>()>;
    using Command = std::function<id<MTLCommandBuffer>(id<MTLCommandQueue>)>;
    static Ticket retryQueue(Factory make);
    id<MTLCommandQueue> ensureQueue(const Ticket& ticket);
    using Pool = std::function<std::shared_ptr<uint8_t>(uint64_t, size_t)>;
    static Timeline fence(id<MTLDevice> device, uint64_t initial);
    static uint64_t completed(const Timeline& timeline);
    bool signalCpu(const Timeline& timeline, uint64_t value);
    void queueEvent(id<MTLCommandQueue> queue, Timeline timeline, uint64_t target,
                    Command signal = {}, const Ticket& unmade = {});
    void signalInternal(id<MTLCommandQueue> queue, uint64_t value);
    uint64_t pollInternal();
    static void noteWrite(id<MTLCommandBuffer> command, uint64_t address, uint64_t bytes,
                          std::optional<uint8_t> fill = {});
    struct WriteRange {
        uint64_t address, bytes;
        std::optional<uint8_t> fill{};
        std::optional<uint64_t> value{};
    };
    // All parts of a list are visible to the scheduler before its first draw.
    // Only the submit thread may resolve descriptors or create a command.
    using Points = std::vector<MetalFence::Point>;
    // Pieces, distinct slots, changes, newly named slots, missed images,
    // and changes seen only after the consumer had already completed.
    using LateCounts = std::array<uint64_t, 6>;
    using Inspect = std::function<LateCounts(bool)>;
    bool verifyHeld(id<MTLCommandQueue> queue, std::span<const MetalFence::Point> points) const;
    LateCounts lateCounts() const;
    struct Encoded {
        id<MTLCommandBuffer> command = nil;
        std::function<bool()> present{};
        std::function<void()> recover{};
        Inspect verify{};
    };
    struct Segment {
        std::vector<MemoryPoint> waits;
        std::vector<WriteRange> writes;
        std::function<Encoded(std::span<const MetalFence::Point>)> encode;
        Points points{};
        // A GPU event cannot protect descriptor and index reads made by
        // the CPU while encoding the consumer.
        bool readsGuest = true;
        // Optional host-side input produced by an earlier command in this FIFO.
        // The scheduler may continue draining other queues while it retires.
        std::function<bool()> ready{};
        bool canEncode() const {
            return !ready || ready();
        }
    };
    void schedule(SubmitJobs& jobs, id<MTLCommandQueue> queue, std::vector<Segment> pieces,
                  const Ticket& unmade = {});
    struct Hold {
        id<MTLCommandQueue> queue;
        Kind kind;
        size_t depth;
        uint64_t since, key, target;
        std::vector<MemoryPoint> unmet;
    };
    struct Pumped {
        uint64_t pieces = 0, segments = 0, unknown = 0, holds = 0, released = 0, broken = 0,
                 waited = 0, retired = 0, loweredFences = 0, loweredValues = 0, early = 0,
                 valueEvents = 0, ahead = 0, aheadSaved = 0, retries = 0, waits = 0;
    };
    Pumped counters() const;
    std::vector<Hold> holds() const;
    std::vector<std::string> stuck(uint64_t limitNs) const;
    bool timerNeeded() const;
    bool timerPollNeeded() const;
    bool holdsWork(id<MTLCommandQueue> queue) const;
    bool empty() const;
    std::vector<id<MTLCommandBuffer>> segments() const;

  private:
    Pumped pumped_;
    struct Lowering;
    std::unique_ptr<Lowering> lower_;
    Pool pool_;
    Timeline internal_;
    std::optional<uint64_t> readTitle(uint64_t address, size_t bytes) const;
    using Backlog = std::shared_ptr<std::atomic_uint64_t>;
    std::unordered_map<uintptr_t, Backlog> outstanding_;
    Backlog backlog(id<MTLCommandQueue> queue);
    std::function<uint64_t()> counter_;
    struct Pending {
        id<MTLSharedEvent> event;
        __weak id<MTLCommandBuffer> command;
        MemoryPoint point;
        std::function<bool()> action;
    };
    // native/title.rs and hold.rs: a blocked queue cannot prevent the
    // producer on another queue from making the value visible.
    struct Step {
        id<MTLCommandBuffer> command;
        std::function<bool()> ready;
        uint64_t since = 0;
        Kind kind = Kind::action;
        uint64_t key = 0, target = 0;
        std::vector<MemoryPoint> waits{};
        std::function<void()> prepare{};
        Timeline fence{};
        Command create{};
        id<MTLCommandQueue> signalQueue = nil;
        MetalFence::Point signalPoint{};
        uint64_t retryAt = 0;
        std::shared_ptr<Segment> segment{};
        bool matches(const QueueDependencies& dependencies) const;
    };
    struct Held {
        id<MTLCommandQueue> queue;
        std::deque<Step> work;
    };
    std::vector<Held> held_;
    id<MTLCommandQueue> resolve(const Ticket& ticket, bool force);
    bool checkHead(Step& step);
    bool runnable(Step& step, size_t depth);
    std::string describe(const Step& step) const;
    void traceHold(const Step& step, size_t depth, uint64_t elapsed, bool ok, bool broken) const;
    bool armSignal(Step& step);
    bool tryLower(Held& queue);
    void enqueue(id<MTLCommandQueue> queue, Step step, const Ticket& unmade = {});
    void drainSegments(bool posted);
    void finishSegment(const std::shared_ptr<Segment>& segment, Encoded result);
    void releaseWork(std::unique_lock<std::mutex>& lock);
    bool issue(const Step& step, bool first = true);
    bool test(const MemoryPoint& point) const;
    void wake();
    void advance();
    void preparePiece(Held& queue);
    bool issueReady(Held& queue);
    bool fastPoll() const;
    mutable std::mutex lock_;
    std::condition_variable changed_;
    std::vector<Pending> pending_;
    std::jthread worker_;
    bool closed_ = false;
    std::atomic_bool failed_ = false;
    std::atomic_flag halted_{};
    void run();
    struct TimerGuard;
    void notifyTimer();
    void pumpTimer();
    void servicePending();
    void waitTimer(unsigned micros);
    bool tickTimer(unsigned& delay);
    bool ready(Pending& item);

  public:
    static constexpr uint64_t gpuFrequency = 100'000'000;
    static constexpr uint64_t gpuTicks(uint64_t counter) {
        return counter / (1'000'000'000 / gpuFrequency);
    }
    explicit QueueDependencies(std::function<uint64_t()> counter, Pool pool = {});
    ~QueueDependencies();
    bool encode(id<MTLCommandBuffer> command, const MemoryPoint& point,
                std::function<bool()> action = {});
    void abandon(id<MTLCommandBuffer> command);
    void writeTitle(uint64_t address, size_t bytes, uint64_t value);
    void ordered(id<MTLCommandQueue> queue, std::function<bool()> action);
    void submit(id<MTLCommandBuffer> command, std::span<const MemoryPoint> waitAfter = {},
                std::function<void()> prepare = {});
    // Called on a Metal callback. Stop accepting work without taking the
    // scheduler lock or starving CPU events of commands already committed.
    bool halt() {
        return !halted_.test_and_set();
    }
    bool failed() const {
        return failed_.load();
    }
    bool finish();
};
} // namespace martini::xbox
