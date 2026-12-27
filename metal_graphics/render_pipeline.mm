#include "render_pipeline.hpp"

#include "render_targets.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <pthread.h>
#include <pthread/qos.h>
#include <set>
#include <string_view>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
namespace martini::xbox {
namespace {
namespace fs = std::filesystem;
// Cache keys are local to the MSL translator; never read DXIL cache entries as MSL.
std::string programKey(shader::Bytes bytes) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), CC_LONG(bytes.size()), hash);
    uint64_t prefix;
    std::memcpy(&prefix, hash, sizeof(prefix));
    return std::format("{:016x}", std::byteswap(prefix));
}
std::string stageHash(const PipelineShader& stage) {
    return stage.hash;
}
bool archiveFlag(const char* name) {
    const char* text = std::getenv(name);
    if (!text) {
        return false;
    }
    std::string_view value(text);
    constexpr std::string_view blank = " \t\n\v\r\f";
    auto start = value.find_first_not_of(blank);
    if (start == value.npos) {
        return false;
    }
    value = value.substr(start, value.find_last_not_of(blank) + 1 - start);
    if (value.starts_with('+') || value.starts_with('-')) {
        value.remove_prefix(1);
    }
    if (value.empty() || value.find_first_not_of("0123456789") != value.npos) {
        std::fprintf(stderr, "Metal: ignoring invalid numeric switch %s\n", name);
        return false;
    }
    return value.find_first_not_of('0') != value.npos;
}
struct CompilerClock {
    std::atomic_uint64_t started = 0;
    std::mutex lock;
    uint64_t stamp = 0, total = 0, running = 0;
    std::atomic_uint64_t overdue = 0;
    uint64_t advance(int change) {
        std::scoped_lock guard(lock);
        auto current = now();
        auto delta = current - std::min(stamp, current);
        total += running * std::min(delta, (UINT64_MAX - total) / std::max<uint64_t>(1, running));
        stamp = current;
        running += change;
        return total;
    }
};
CompilerClock compilerClock;
void removeAbandonedArchive(const fs::directory_entry& entry, const std::string& prefix) {
    const auto name = entry.path().filename().string();
    if (!name.starts_with(prefix) || !name.ends_with(".metalarchive.tmp")) {
        return;
    }
    std::error_code ec;
    if (!fs::is_regular_file(entry.symlink_status(ec))) {
        return;
    }
    auto modified = entry.last_write_time(ec);
    if (!ec && modified < fs::file_time_type::clock::now() - std::chrono::hours(1)) {
        fs::remove(entry.path(), ec);
    }
}
struct ArchiveRun {
    std::vector<fs::path> files;
    uint64_t bytes = 0;
    fs::file_time_type last = fs::file_time_type::min();
    bool large = false;
};
// archive.rs::keep_files groups the parts of a run before applying either cap.
std::vector<ArchiveRun> archiveRuns(const fs::path& directory, const std::string& prefix) {
    std::map<std::string, ArchiveRun> runs;
    std::error_code ec;
    for (fs::directory_iterator it(directory, ec), end; it != end && !ec; it.increment(ec)) {
        removeAbandonedArchive(*it, prefix);
        auto name = it->path().stem().string();
        if (!name.starts_with(prefix) || it->path().extension() != ".metalarchive" ||
            !fs::is_regular_file(it->symlink_status(ec))) {
            continue;
        }
        auto tail = std::string_view(name).substr(prefix.size());
        if (tail.empty() || tail.find_first_not_of("0123456789-") != tail.npos ||
            std::ranges::count(tail, '-') != 2) {
            continue;
        }
        auto size = it->file_size(ec);
        if (ec) {
            continue;
        }
        auto& run = runs[name.substr(0, name.rfind('-'))];
        run.files.push_back(it->path());
        run.bytes += size;
        run.large |= size >= 256u * 1024 * 1024;
        run.last = std::max(run.last, it->last_write_time(ec));
    }
    std::vector<ArchiveRun> result;
    for (auto& pair : runs) {
        auto& files = pair.second.files;
        std::ranges::sort(files, std::greater{}, [](const fs::path& path) {
            auto stem = path.stem().string();
            uint64_t number = 0;
            std::from_chars(stem.data() + stem.rfind('-') + 1, stem.data() + stem.size(), number);
            return number;
        });
        result.push_back(std::move(pair.second));
    }
    std::ranges::sort(result, [](const auto& a, const auto& b) {
        return std::tie(a.large, a.last) > std::tie(b.large, b.last);
    });
    return result;
}
struct ArchiveCapacity {
    uint64_t remaining = std::getenv("BAREMETAL_COMPUTE_AHEAD") ? 8ull << 30 : 2ull << 30;
    size_t small = 0;
    bool full = false;
    bool keep(const ArchiveRun& run) {
        size_t count = run.bytes >= (64u << 20) ? 0 : run.files.size();
        full |= small != 0 && small + count > 64;
        if ((count && full) || run.bytes > remaining) {
            return false;
        }
        small += count;
        remaining -= run.bytes;
        return true;
    }
};
NSURL* archiveUrl(const fs::path& path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str()
                                          isDirectory:NO
                                        relativeToURL:nil];
}
// GPUArchiver can leave larger scratch trees than the actual archive. Only
// sweep Martini's private bundle cache: the unbundled cache is shared with
// unrelated clients and appearance during a write does not prove ownership.
class ArchiveScratch {
    fs::path directory_;
    int fd_ = -1;
    std::set<fs::path> before_;
    std::set<fs::path> directories() const {
        std::error_code ec;
        std::set<fs::path> result;
        for (fs::directory_iterator it(directory_, ec), end; it != end && !ec; it.increment(ec)) {
            auto name = it->path().filename().string();
            if (name.starts_with("gpuarchiver-") && fs::is_directory(it->symlink_status(ec))) {
                result.insert(it->path());
            }
        }
        return result;
    }

  public:
    explicit ArchiveScratch(bool sweep = false) {
        auto bundle = NSBundle.mainBundle.bundleIdentifier;
        if (!bundle || ![bundle.lowercaseString hasSuffix:@".martini"] ||
            [bundle containsString:@"/"]) {
            return;
        }
        char path[PATH_MAX];
        auto count = confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof(path));
        if (!count || count > sizeof(path)) {
            return;
        }
        directory_ = fs::path(path) / bundle.fileSystemRepresentation / "com.apple.gpuarchiver";
        fd_ = open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (fd_ < 0) {
            return;
        }
        if (flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            close(fd_);
            fd_ = -1;
            return;
        }
        before_ = directories();
        if (sweep) {
            cleanupOld();
        }
    }
    void cleanupOld() const {
        for (auto& path : before_) {
            std::error_code ec;
            auto modified = fs::last_write_time(path, ec);
            if (!ec && modified < fs::file_time_type::clock::now() - std::chrono::hours(1)) {
                fs::remove_all(path, ec);
            }
        }
    }
    ~ArchiveScratch() {
        if (fd_ < 0) {
            return;
        }
        for (auto& path : directories()) {
            std::error_code ec;
            if (!before_.contains(path)) {
                fs::remove_all(path, ec);
            }
        }
        close(fd_);
    }
};
bool addFunctions(id<MTLBinaryArchive> archive, id descriptor) {
    if ([descriptor isKindOfClass:MTLComputePipelineDescriptor.class]) {
        return [archive addComputePipelineFunctionsWithDescriptor:descriptor error:nil];
    }
    if ([descriptor isKindOfClass:MTLMeshRenderPipelineDescriptor.class]) {
        return [archive addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
    }
    return [archive addRenderPipelineFunctionsWithDescriptor:descriptor error:nil];
}
} // namespace
struct PipelineArchive::Storage : std::enable_shared_from_this<Storage> {
    id<MTLDevice> device;
    fs::path directory;
    std::string prefix, run;
    std::mutex lock;
    NSArray<id<MTLBinaryArchive>>* settled = @[];
    FirstBinds history;
    bool binary = !archiveFlag("BAREMETAL_NO_PIPELINE_ARCHIVE");
    RetainedShaders shaders;
    std::unordered_set<std::string> used;
    void keep(std::shared_ptr<const PipelineShader> source, const std::string& hash) {
        if (!used.emplace(hash).second) {
            return;
        }
        auto files = shaders;
        dispatch_async(writer, ^{ source->retain(files); });
    }
    dispatch_queue_t writer = dispatch_queue_create(
        "martini.metal.archive",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    NSMutableArray* pending = [NSMutableArray new];
    size_t index = 0;
    unsigned writes = 0;
    bool ending = false;
    std::atomic_bool finishing = false;
    std::atomic_uint64_t hits = 0, misses = 0;
    uint64_t generation = 0;
    Storage(id<MTLDevice> dev, fs::path path) : device(dev), directory(std::move(path)) {
        prefix = std::format("martini-{:016x}-", uint64_t(device.registryID));
        run = std::format("{}{}-{}-", prefix, now(), getpid());
        auto disabled = std::getenv("BAREMETAL_NO_SHADER_CACHE");
        if (!disabled || !*disabled || std::string_view(disabled) == "0") {
            shaders.directory = directory;
        }
        std::ifstream input;
        if (!shaders.directory.empty()) {
            input.open(directory / "first-binds.txt");
        }
        if (input) {
            std::string text(16384 * 18, '\0');
            input.read(text.data(), text.size());
            history.parse(std::string_view(text.data(), input.gcount()));
        }
        if (!binary) {
            return;
        }
        ArchiveScratch sweep(true);
        load();
    }
    struct Input {
        fs::path path;
        id<MTLBinaryArchive> result = nil;
    };
    void load() {
        ArchiveCapacity capacity;
        std::vector<Input> inputs;
        std::error_code ec;
        for (auto& runFiles : archiveRuns(directory, prefix)) {
            bool keep = capacity.keep(runFiles);
            for (auto& path : runFiles.files) {
                if (keep) {
                    inputs.push_back({std::move(path)});
                } else {
                    fs::remove(path, ec);
                }
            }
        }
        // Opening hashes the whole file. Only a fixed-size slot belongs to a
        // worker. Preserve lookup priority when the opens finish out of order.
        auto slots = inputs.data();
        auto dev = device;
        dispatch_apply(inputs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t n) {
                           @autoreleasepool {
                               auto d = [MTLBinaryArchiveDescriptor new];
                               d.url = archiveUrl(slots[n].path);
                               slots[n].result = [dev newBinaryArchiveWithDescriptor:d error:nil];
                           }
                       });
        auto archives = [NSMutableArray new];
        for (auto& entry : inputs) {
            if (entry.result) {
                [archives addObject:entry.result];
            } else {
                fs::remove(entry.path, ec);
            }
        }
        settled = [archives copy];
    }
    void saveHistory(bool flush) {
        auto due = history.due(flush);
        if (!due) {
            return;
        }
        auto file = archiveUrl(directory / "first-binds.txt");
        auto bytes = [NSData dataWithBytes:due->data() length:due->size()];
        dispatch_async(writer, ^{ [bytes writeToURL:file atomically:YES]; });
    }
    std::shared_mutex changing;
    id<MTLBinaryArchive> adding = nil;
    struct Part {
        id<MTLBinaryArchive> binary;
        NSArray* batch;
        size_t at = 0;
    };
    std::deque<Part> parts;
    id<MTLBinaryArchive> fresh() const {
        return [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nil];
    }
    bool write(id<MTLBinaryArchive> archive) {
        auto path = directory / (run + std::to_string(++index) + ".metalarchive");
        auto temp = path;
        temp += ".tmp";
        NSError* error = nil;
        ArchiveScratch scratch;
        if (![archive serializeToURL:archiveUrl(temp) error:&error]) {
            std::error_code ec;
            fs::remove(temp, ec);
            auto info = std::string_view(error.localizedDescription.UTF8String ?: "");
            // A permissions or space error cannot be repaired by splitting.
            return !info.contains("XPC_ERROR_CONNECTION_INTERRUPTED") &&
                   !info.contains("Compiler encountered an internal error");
        }
        std::error_code ec;
        fs::rename(temp, path, ec);
        if (ec) {
            fs::remove(temp, ec);
        }
        return true;
    }
    // Put both halves back at the front. Retain the current partially rebuilt
    // archive between rounds, rather than recompiling its prefix every time.
    void split(NSArray* batch) {
        auto mid = batch.count / 2;
        parts.push_front({nil, [batch subarrayWithRange:NSMakeRange(mid, batch.count - mid)]});
        parts.push_front({nil, [batch subarrayWithRange:NSMakeRange(0, mid)]});
    }
    bool rebuild(Part& part, uint64_t until) {
        if (!part.binary) {
            part.binary = fresh();
        }
        if (!part.binary) {
            return true;
        }
        while (part.at < part.batch.count) {
            addFunctions(part.binary, part.batch[part.at++]);
            if (now() >= until && part.at < part.batch.count) {
                return false;
            }
        }
        return true;
    }
    void drain() {
        auto until = now() + (ending ? 8ull : 1ull) * NSEC_PER_SEC;
        do {
            auto& first = parts.front();
            if (!rebuild(first, until)) {
                break;
            }
            auto part = std::move(first);
            parts.pop_front();
            if (part.binary && !write(part.binary) && part.batch.count > 1) {
                split(part.batch);
            }
        } while (!parts.empty() && now() < until);
        if (!ending && !parts.empty()) {
            auto owner = shared_from_this();
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 50 * NSEC_PER_MSEC), writer, ^{
                if (!owner->parts.empty()) {
                    owner->drain();
                }
            });
        }
    }
    void flush() {
        ++generation;
        if (pending.count) {
            NSArray* batch = [pending copy];
            [pending removeAllObjects];
            parts.push_back({adding, batch, batch.count});
            {
                std::unique_lock freeze(changing);
                std::scoped_lock guard(lock);
                settled = [settled arrayByAddingObject:adding];
                adding = nil;
            }
            writes += !ending;
        }
        if (!parts.empty()) {
            drain();
        }
        static const bool trace = archiveFlag("BAREMETAL_TRACE_ARCHIVE");
        if (trace) {
            std::fprintf(stderr,
                         "Metal archive: hits=%llu misses=%llu parts=%zu writes=%u "
                         "compiler_ms=%.1f overdue=%llu\n",
                         (unsigned long long)hits.load(), (unsigned long long)misses.load(),
                         parts.size(), writes, double(compilerClock.advance(0)) / 1e6,
                         (unsigned long long)compilerClock.overdue.load());
        }
    }
    void enqueue(id descriptor) {
        std::unique_lock freeze(changing);
        if (!adding) {
            adding = fresh();
        }
        if (!adding || !addFunctions(adding, descriptor)) {
            return;
        }
        freeze.unlock();
        [pending addObject:descriptor];
        if (ending || pending.count >= 128) {
            flush();
            return;
        }
        if (pending.count > 1) {
            return;
        }
        auto epoch = generation;
        auto weak = weak_from_this();
        auto delay = 60LL << std::min(writes / 8, 5u);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay * NSEC_PER_SEC), writer, ^{
            if (auto owner = weak.lock(); owner && owner->generation == epoch) {
                owner->flush();
            }
        });
    }
};
void PipelineArchive::open(id<MTLDevice> device) {
    const char* configured = std::getenv("MARTINI_CACHE");
    if (!configured) {
        configured = std::getenv("BAREMETAL_CACHE_DIR");
    }
    if (!configured) {
        auto dirs = [NSFileManager.defaultManager URLsForDirectory:NSCachesDirectory
                                                         inDomains:NSUserDomainMask];
        configured = dirs.firstObject.fileSystemRepresentation;
        if (configured) {
            storage_ = std::make_shared<Storage>(device, configured);
        }
        return;
    }
    std::error_code ec;
    if (fs::is_directory(configured, ec)) {
        storage_ = std::make_shared<Storage>(device, configured);
    }
}
void PipelineArchive::finish() {
    auto store = storage_;
    if (!store || store->finishing.exchange(true)) {
        return;
    }
    {
        std::scoped_lock guard(store->lock);
        store->saveHistory(true);
    }
    auto done = dispatch_semaphore_create(0);
    dispatch_async(store->writer, ^{
        @autoreleasepool {
            store->ending = true;
            store->flush();
        }
        dispatch_semaphore_signal(done);
    });
    dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 8LL * NSEC_PER_SEC));
}
PipelineArchive::Search PipelineArchive::archives() const {
    if (!storage_ || !storage_->binary) {
        return {};
    }
    std::shared_lock reading(storage_->changing, std::try_to_lock);
    std::scoped_lock guard(storage_->lock);
    auto list = storage_->settled;
    if (reading && storage_->adding) {
        list = [list arrayByAddingObject:storage_->adding];
    }
    return {std::move(reading), list};
}
void PipelineArchive::looked(bool found) const {
    if (storage_) {
        auto& counter = found ? storage_->hits : storage_->misses;
        counter.fetch_add(1, std::memory_order_relaxed);
    }
}
void PipelineArchive::add(id descriptor) const {
    auto store = storage_;
    if (!store || !store->binary) {
        return;
    }
    id copy = [descriptor copy];
    dispatch_async(store->writer, ^{
        @autoreleasepool {
            store->enqueue(copy);
        }
    });
}
RetainedShaders PipelineArchive::files() const {
    return storage_ ? storage_->shaders : RetainedShaders{};
}
void PipelineArchive::bound(const Pipeline& pipeline) {
    if (!storage_ || storage_->shaders.directory.empty()) {
        return;
    }
    std::scoped_lock guard(storage_->lock);
    RetainedShaders::Pair pair;
    for (auto& part : pipeline.shaders) {
        if (!part) {
            continue;
        }
        auto hash = stageHash(*part);
        storage_->history.add(hash);
        storage_->keep(part, hash);
        if (part->stage == ShaderStage::mesh) {
            pair.first = hash;
        } else if (part->stage == ShaderStage::pixel) {
            pair.second = hash;
        }
    }
    if (!pair.first.empty()) {
        auto files = storage_->shaders;
        dispatch_async(storage_->writer, ^{ files.link(pair); });
    }
    storage_->saveHistory(false);
}
bool PipelineArchive::known(const PipelineShader& stage) const {
    if (!storage_) {
        return false;
    }
    auto hash = stageHash(stage);
    std::scoped_lock guard(storage_->lock);
    return storage_->history.contains(hash);
}
namespace {
using shader::Error;
uint32_t index(uint32_t value, uint32_t max) {
    if (!value || value > max) {
        throw Error("invalid graphics setting");
    }
    return value - 1;
}
MTLStencilDescriptor* face(const uint32_t* p, uint32_t mask) {
    auto face = [MTLStencilDescriptor new];
    face.stencilFailureOperation = MTLStencilOperation(index(p[0], 8));
    face.depthFailureOperation = MTLStencilOperation(index(p[1], 8));
    face.depthStencilPassOperation = MTLStencilOperation(index(p[2], 8));
    face.stencilCompareFunction = MTLCompareFunction(index(p[3], 8));
    face.readMask = mask & 255;
    face.writeMask = mask >> 8 & 255;
    return face;
}
id<MTLDepthStencilState> depthState(id<MTLDevice> device, const GraphicsSettings& settings) {
    auto d = [MTLDepthStencilDescriptor new];
    auto p = settings.depth.data();
    if (p[0]) {
        d.depthCompareFunction = MTLCompareFunction(index(p[2], 8));
        d.depthWriteEnabled = p[1] != 0;
    }
    if (p[3]) {
        d.frontFaceStencil = face(p + 5, p[4]);
        d.backFaceStencil = face(p + 9, p[4]);
    }
    return [device newDepthStencilStateWithDescriptor:d];
}
MTLBlendFactor factor(uint32_t value, bool alpha) {
    if (value >= 1 && value <= 11) {
        return MTLBlendFactor(value - 1);
    }
    if (value == 15) {
        return alpha ? MTLBlendFactorBlendAlpha : MTLBlendFactorBlendColor;
    }
    if (value == 16) {
        return alpha ? MTLBlendFactorOneMinusBlendAlpha : MTLBlendFactorOneMinusBlendColor;
    }
    if (value >= 17 && value <= 20) {
        return MTLBlendFactor(value - 2);
    }
    throw Error("unsupported blend factor");
}
void colorState(MTLRenderPipelineColorAttachmentDescriptor* d, const uint32_t* p) {
    if (p[1]) {
        throw Error("unsupported logic op");
    }
    d.writeMask = MTLColorWriteMask(((p[9] & 1) << 3) | ((p[9] & 2) << 1) | ((p[9] & 4) >> 1) |
                                    ((p[9] & 8) >> 3));
    if (!p[0] || integerFormat(d.pixelFormat)) {
        return;
    }
    d.blendingEnabled = YES;
    d.sourceRGBBlendFactor = factor(p[2], false);
    d.destinationRGBBlendFactor = factor(p[3], false);
    d.rgbBlendOperation = MTLBlendOperation(index(p[4], 5));
    d.sourceAlphaBlendFactor = factor(p[5], true);
    d.destinationAlphaBlendFactor = factor(p[6], true);
    d.alphaBlendOperation = MTLBlendOperation(index(p[7], 5));
}
} // namespace
static const shader::Program& computeStage(const Pipeline& pipeline) {
    for (auto& obj : pipeline.shaders) {
        if (obj) {
            for (auto& part : obj->stages) {
                if (part.stage == shader::Program::cs) {
                    return part;
                }
            }
        }
    }
    throw Error("missing compute stage");
}
static MTLSamplerAddressMode addressMode(uint32_t field) {
    switch (field) {
    case 1:
        return MTLSamplerAddressModeRepeat;
    case 2:
        return MTLSamplerAddressModeMirrorRepeat;
    case 4:
        return MTLSamplerAddressModeClampToBorderColor;
    case 5:
        return MTLSamplerAddressModeMirrorClampToEdge;
    default:
        return MTLSamplerAddressModeClampToEdge;
    }
}
// gfx.rs::set_sampler_reduction. Mixed filters still need shader emulation;
// Metal only applies minimum/maximum when all three filters are linear.
static void samplerReduction(id<MTLDevice> device, MTLSamplerDescriptor* desc, unsigned mode) {
    if (!mode || mode > 2 || desc.magFilter != MTLSamplerMinMagFilterLinear ||
        desc.minFilter != MTLSamplerMinMagFilterLinear ||
        desc.mipFilter != MTLSamplerMipFilterLinear) {
        return;
    }
    static const bool enabled = [] {
        auto value = std::getenv("BAREMETAL_SAMPLER_REDUCTION");
        return value && std::string_view(value) == "1";
    }();
    if (@available(macOS 26.0, *)) {
        if (enabled && [device supportsFamily:MTLGPUFamilyApple10]) {
            desc.reductionMode = MTLSamplerReductionMode(mode);
        }
    }
}
static std::optional<MTLSamplerBorderColor> samplerBorder(const uint32_t* p) {
    auto zero = [](auto x) { return std::bit_cast<float>(x) == 0.f; };
    if (std::all_of(p, p + 3, zero)) {
        if (zero(p[3])) {
            return MTLSamplerBorderColorTransparentBlack;
        }
        if (p[3] == 0x3f800000) {
            return MTLSamplerBorderColorOpaqueBlack;
        }
    }
    if (std::all_of(p, p + 4, [](auto x) { return x == 0x3f800000; })) {
        return MTLSamplerBorderColorOpaqueWhite;
    }
    return {};
}
static void heapFilters(id<MTLDevice> device, MTLSamplerDescriptor* desc, const uint32_t* p,
                        bool console) {
    auto aniso = console ? (p[1] >= 2 || p[2] >= 2) : (p[0] & 64u) != 0;
    unsigned mag = console ? p[1] : (aniso || (p[0] & 4u));
    unsigned min = console ? p[2] : (aniso || (p[0] & 16u));
    unsigned mip = console ? p[3] : 1u + (aniso || (p[0] & 1u));
    desc.magFilter = MTLSamplerMinMagFilter(mag & 1u);
    desc.minFilter = MTLSamplerMinMagFilter(min & 1u);
    desc.mipFilter = mip == 2 ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
    if (aniso) {
        desc.maxAnisotropy = std::clamp(p[console ? 13 : 5], 1u, 16u);
    }
    constexpr unsigned modes[] = {0, 0, 1, 2};
    samplerReduction(device, desc, console ? p[5] : modes[(p[0] >> 7) & 3]);
}
static void heapLod(MTLSamplerDescriptor* d, const uint32_t* p, bool console) {
    auto bounded = [](uint32_t word, float minimum) {
        return std::min(std::max(minimum, std::bit_cast<float>(word)), FLT_MAX);
    };
    d.lodMinClamp = bounded(p[console ? 9 : 11], 0.f);
    d.lodMaxClamp = console && !p[3] ? d.lodMinClamp : bounded(p[console ? 10 : 12], d.lodMinClamp);
    // Immediate sampler bias is emitted by the shader translator. Heap bias
    // is supplied at descriptor creation, not compiled into the shader.
    if (@available(macOS 26.0, *)) {
        auto bias = std::bit_cast<float>(p[console ? 11 : 4]);
        d.lodBias = std::isfinite(bias) ? std::clamp(bias, -16.f, 15.999f) : 0.f;
    }
}
static MTLCompareFunction samplerComparison(const uint32_t* p, bool console) {
    // sampler.rs: absent comparison fields encode D3D's default LESS_EQUAL.
    uint32_t function = 4;
    if (console && p[16] >= 2 && p[16] <= 8) {
        function = p[16];
    } else if (!console && ((p[0] >> 7) & 3) == 1) {
        function = std::clamp(p[6], 1u, 8u);
    }
    return MTLCompareFunction(function - 1);
}
id<MTLSamplerState> heapSampler(id<MTLDevice> device, const std::array<uint32_t, 30>& words,
                                bool console, bool comparison, bool argumentBuffer) {
    auto d = [MTLSamplerDescriptor new];
    auto p = words.data();
    d.supportArgumentBuffers = argumentBuffer;
    heapFilters(device, d, p, console);
    heapLod(d, p, console);
    if (comparison) {
        d.compareFunction = samplerComparison(p, console);
    }
    auto border = samplerBorder(p + (console ? 17 : 7));
    auto address = [&](uint32_t field) { return addressMode(field == 4 && !border ? 3 : field); };
    auto modes = p + (console ? 6 : 1);
    d.sAddressMode = address(modes[0]);
    d.tAddressMode = address(modes[1]);
    d.rAddressMode = address(modes[2]);
    d.borderColor = border.value_or(MTLSamplerBorderColorTransparentBlack);
    auto state = [device newSamplerStateWithDescriptor:d];
    if (!state) {
        throw Error("failed to create heap sampler");
    }
    return state;
}
static id<MTLSamplerState> samplerState(id<MTLDevice> device, const std::array<uint32_t, 4>& words,
                                        bool comparison) {
    auto sampler = shader::StaticSampler::fromWords(words);
    auto filter = sampler.hostFilter(false);
    auto desc = [MTLSamplerDescriptor new];
    desc.sAddressMode = addressMode(sampler.address[0]);
    desc.tAddressMode = addressMode(sampler.address[1]);
    desc.rAddressMode = addressMode(sampler.address[2]);
    desc.magFilter = MTLSamplerMinMagFilter(filter >> 2 & 1);
    desc.minFilter = MTLSamplerMinMagFilter(filter >> 4 & 1);
    desc.mipFilter = MTLSamplerMipFilter(1 + (filter & 1));
    if (filter & 256) {
        samplerReduction(device, desc, 1 + ((filter >> 7) & 1));
    }
    desc.lodMinClamp = sampler.minLod;
    desc.lodMaxClamp = sampler.maxLod;
    if (filter & 64) {
        desc.maxAnisotropy = sampler.anisotropy;
    }
    if (comparison) {
        desc.compareFunction = MTLCompareFunction(index(sampler.comparison, 8));
    }
    desc.borderColor = MTLSamplerBorderColor(sampler.border);
    auto state = [device newSamplerStateWithDescriptor:desc];
    if (!state) {
        throw Error("cannot create sampler");
    }
    return state;
}
static std::vector<id<MTLSamplerState>> staticSamplers(id<MTLDevice> device,
                                                       const shader::MetalProgram& program) {
    std::vector<id<MTLSamplerState>> states;
    states.reserve(program.samplers.size());
    for (auto& words : program.samplers) {
        bool compare = (program.comparisonSamplers >> states.size()) & 1u;
        states.push_back(samplerState(device, words, compare));
    }
    return states;
}
namespace {
bool compilerCrashed(std::string_view message);
NSString* crashMarker(NSString* key) {
    auto version = NSProcessInfo.processInfo.operatingSystemVersionString;
    return [NSString stringWithFormat:@"martini-metal-crash.%@.%@", version, key];
}
void rememberCrash(NSString* key, std::string_view message) {
    if (key && compilerCrashed(message)) {
        [NSUserDefaults.standardUserDefaults setBool:YES forKey:crashMarker(key)];
    }
}
NSString* pipelineKey(const std::string& input, const RenderVariant& variant,
                      const GraphicsSettings& settings) {
    auto bytes = input;
    bytes.append(reinterpret_cast<const char*>(variant.colors.data()), sizeof(variant.colors));
    bytes.append(reinterpret_cast<const char*>(settings.blend.data()), sizeof(settings.blend));
    bytes += std::format("-{}-{}-{}-{}", unsigned(variant.depth), unsigned(variant.stencil),
                         variant.samples, variant.rectangle);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest);
    uint64_t part = 0;
    std::memcpy(&part, digest, sizeof(part));
    return [NSString stringWithFormat:@"graphics-%016llx", (unsigned long long)part];
}
} // namespace
// Cold PSOs run outside both the render thread and archive writer. A timeout
// abandons this request, not the descriptor or the eventual cache entry.
// An overdue compile that can still yield a PSO does not own one of the
// bounded pool slots while it is waiting on the compiler service.
thread_local std::function<void(bool)> parkCompiler;
struct ColdCompilation {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id result = nil;
    std::string failure;
    static constexpr int64_t seconds = 60;
    void wait() const {
        static const bool again = archiveFlag("BAREMETAL_COMPILE_AGAIN");
        auto timeout = dispatch_time(DISPATCH_TIME_NOW, (again ? 10 : 1) * seconds * NSEC_PER_SEC);
        if (dispatch_semaphore_wait(done, timeout)) {
            if (!again) {
                throw Error("Metal compiler exceeded 60 s; refused for this run");
            }
            ++compilerClock.overdue;
            if (parkCompiler) {
                parkCompiler(true);
            }
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (parkCompiler) {
                parkCompiler(false);
            }
            --compilerClock.overdue;
        }
        if (!result) {
            throw Error(failure);
        }
    }
};
template <class Desc, class Make> auto coldPipeline(Desc* d, PipelineArchive archive, Make make) {
    using State = decltype(make(MTLPipelineOptionNone, nullptr));
    auto job = std::make_shared<ColdCompilation>();
    auto compile = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS,
                                                        QOS_CLASS_DEFAULT, -15, ^{
        @autoreleasepool {
            NSError* __autoreleasing error = nil;
            ++compilerClock.started;
            compilerClock.advance(1);
            job->result = make(MTLPipelineOptionNone, &error);
            compilerClock.advance(-1);
            if (job->result) {
                archive.add(d);
            } else {
                job->failure = error.localizedDescription.UTF8String ?: "Metal pipeline";
                rememberCrash(d.label, job->failure);
            }
            dispatch_semaphore_signal(job->done);
        }
    });
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), compile);
    job->wait();
    return (State)job->result;
}
// A miss must be explicit, otherwise Metal may compile during the lookup
// and the pipeline would never be submitted to the archive writer.
template <class Desc, class Make>
auto cachedPipeline(Desc* d, const PipelineArchive* archive, Make make) {
    if (archive) {
        auto snapshot = archive->archives();
        if (snapshot.list.count) {
            d.binaryArchives = snapshot.list;
            auto state = make(MTLPipelineOptionFailOnBinaryArchiveMiss, nullptr);
            d.binaryArchives = nil;
            if (state) {
                archive->looked(true);
                return state;
            }
        }
        archive->looked(false);
    }
    if (d.label && [NSUserDefaults.standardUserDefaults boolForKey:crashMarker(d.label)]) {
        throw Error("known Metal compiler crash on this OS build");
    }
    return coldPipeline(d, archive ? *archive : PipelineArchive{}, make);
}
static id<MTLLibrary> loadLibrary(id<MTLDevice> device, const std::string& code) {
    NSError* error = nil;
    id<MTLLibrary> library = nil;
    if (code.starts_with("MTLB")) {
        auto bytes = dispatch_data_create(code.data(), code.size(), nullptr,
                                          DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:bytes error:&error];
    } else {
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        auto source = [[NSString alloc] initWithBytes:code.data()
                                               length:code.size()
                                             encoding:NSUTF8StringEncoding];
        if (source) {
            library = [device newLibraryWithSource:source options:options error:&error];
        }
    }
    if (!library) {
        throw Error(error.localizedDescription.UTF8String ?: "Metal shader library");
    }
    return library;
}
ComputePipeline::ComputePipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                                 uint64_t frame, const PipelineArchive* archive,
                                 bool threadCounts) {
    auto stage = pipeline.computeShader();
    if (!stage) {
        throw Error("not a compute pipeline");
    }
    auto first = threadCounts ? stage->nativeThreads() : stage->native();
    compile(device, pipeline, events, frame, archive, first);
    try {
        if (auto alternative = stage->nativeSecond(first, threadCounts)) {
            auto other = std::shared_ptr<ComputePipeline>(new ComputePipeline());
            other->compile(device, pipeline, events, frame, archive, alternative);
            registerSecondForm(stage->hash, *first, *alternative, stage->stages);
            second = std::move(other);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Metal second form %s refused: %.230s\n", stage->hash.c_str(),
                     e.what());
    }
}
void ComputePipeline::compile(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                              uint64_t frame, const PipelineArchive* archive,
                              const MetalShader& program) {
    auto& cs = computeStage(pipeline);
    translated = *program;
    auto bytes = shader::Bytes(reinterpret_cast<const uint8_t*>(translated.source.data()),
                               translated.source.size());
    auto label =
        [NSString stringWithFormat:@"compute-%016llx-%s-%s", (unsigned long long)device.registryID,
                                   programKey(cs.code).c_str(), programKey(bytes).c_str()];
    if ([NSUserDefaults.standardUserDefaults boolForKey:crashMarker(label)]) {
        throw Error("known Metal compiler crash on this OS build");
    }
    id<MTLLibrary> library = nil;
    {
        Interval timer(events, Stage::shader, frame);
        library = loadLibrary(device, translated.source);
    }
    Interval timer(events, Stage::pipeline, frame);
    std::string{}.swap(translated.source);
    auto entry =
        program->source.starts_with("MTLB") ? library.functionNames.firstObject : @"guest_compute";
    auto function = entry ? [library newFunctionWithName:entry] : nil;
    if (!function) {
        throw Error("missing compute function");
    }
    auto d = [MTLComputePipelineDescriptor new];
    d.computeFunction = function;
    d.label = label;
    state = cachedPipeline(d, archive,
                           [device, d](MTLPipelineOption options, NSError* __autoreleasing* error) {
                               return [device newComputePipelineStateWithDescriptor:d
                                                                            options:options
                                                                         reflection:nil
                                                                              error:error];
                           });
    auto t = cs.threads;
    if (t[0] * t[1] * t[2] > state.maxTotalThreadsPerThreadgroup ||
        state.threadExecutionWidth != 32) {
        throw Error("unsupported compute group");
    }
    samplers = staticSamplers(device, translated);
    group = MTLSizeMake(t[0], t[1], t[2]);
}
// resources.rs::Blend::second_source. D3D12 stores SRC1 colour/alpha and
// their inverses in 17..20. A disabled blend must not alter a shared PS.
static bool secondSource(const uint32_t* blend) {
    if (!blend[0]) {
        return false;
    }
    for (auto index : {2, 3, 5, 6}) {
        if (blend[index] >= 17 && blend[index] <= 20) {
            return true;
        }
    }
    return false;
}
static bool needsDualSource(const GraphicsSettings& settings, bool hint = false) {
    if (hint) {
        return true;
    }
    auto count = settings.blend[1] ? 8u : 1u;
    for (unsigned i = 0; i < count; ++i) {
        if (secondSource(settings.blend.data() + 2 + i * 10)) {
            return true;
        }
    }
    return false;
}
static void dualSourceOutputs(std::string& msl) {
    // The guest exports MRT0 and MRT1. Only a dual-source PS routes the
    // second export to index 1 of attachment 0 instead of attachment 1.
    for (unsigned i : {0u, 1u}) {
        auto attribute = std::format("[[color({})]]", i);
        auto at = msl.find(attribute);
        if (at == std::string::npos) {
            throw Error("missing dual source colour export");
        }
        msl.replace(at, attribute.size(), std::format("[[color(0), index({})]]", i));
    }
}
struct RasterStage {
    shader::MetalProgram program;
    id<MTLLibrary> library = nil;
    std::vector<id<MTLSamplerState>> samplers;
    unsigned meshThreads = 0;

    RasterStage(id<MTLDevice> device, const shader::Program& stage,
                const MetalShader& translation, bool dualSource = false) : program(*translation) {
        bool mesh = stage.stage == shader::Program::ms;
        if (mesh) {
            meshThreads = stage.mesh.threads;
        }
        if (dualSource && stage.stage == shader::Program::ps) {
            dualSourceOutputs(program.source);
        }
        // gfx.rs::mesh_pipeline: even a depth-only Metal mesh pass requires
        // a fragment function. Keep the empty entry in the mesh library so
        // a variant with a real pixel shader can still bind its own library.
        if (mesh) {
            program.source += "\nfragment void guest_fragment() {}\n";
        }
        library = loadLibrary(device, program.source);
        std::string{}.swap(program.source);
        samplers = staticSamplers(device, program);
    }
};
unsigned RenderPipeline::meshThreads() const {
    return stages_[0]->meshThreads;
}
const shader::MetalProgram& RenderPipeline::stage(bool fragment) const {
    static const shader::MetalProgram empty{};
    return stages_[fragment] ? stages_[fragment]->program : empty;
}
// A linked result, including a refusal, belongs to exactly one pair. The
// Metal library additionally depends on dual-source blend output remapping.
static bool linkMesh(id<MTLDevice> device, const Pipeline& pipeline,
                     std::array<std::shared_ptr<const RasterStage>, 2>& stages,
                     std::vector<std::shared_ptr<const RasterStage>>& passes,
                     MetalShader& linkedPixel) {
    const PipelineShader* mesh = nullptr;
    const PipelineShader* pixel = nullptr;
    for (auto& obj : pipeline.shaders) {
        if (obj->stage == ShaderStage::mesh ||
            (obj->stage == ShaderStage::vertex && obj->program().stage == shader::Program::ms)) {
            mesh = obj.get();
        } else if (obj->stage == ShaderStage::pixel) {
            pixel = obj.get();
        }
    }
    if (!mesh) {
        return false;
    }
    if (pipeline.shaders.size() != 1 + size_t(pixel != nullptr)) {
        throw Error("unsupported mesh stage combination");
    }
    auto linked = mesh->nativeLinked(pixel);
    mesh->checkMesh(linked);
    if (pixel) {
        linkedPixel = linked.pixel;
        stages[1] = std::make_shared<RasterStage>(device, pixel->program(), linked.pixel,
                                                  needsDualSource(pipeline.settings));
    }
    for (auto& pass : linked.passes) {
        passes.push_back(std::make_shared<RasterStage>(device, mesh->program(), pass));
    }
    stages[0] = passes.front();
    return true;
}
static void translateRaster(id<MTLDevice> device, const Pipeline& pipeline,
                            std::array<std::shared_ptr<const RasterStage>, 2>& stages) {
    for (auto& obj : pipeline.shaders) {
        auto& program = obj->program();
        auto slot = program.stage == shader::Program::ps;
        if (slot && needsDualSource(pipeline.settings)) {
            stages[slot] = std::make_shared<RasterStage>(device, program, obj->native(), true);
            continue;
        }
        std::call_once(obj->compileRaster, [&] {
            obj->raster[slot] = std::make_shared<RasterStage>(device, program, obj->native());
        });
        stages[slot] = obj->raster[slot];
    }
}
RenderPipeline::RenderPipeline(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                               uint64_t frame) {
    Interval timer(events, Stage::shader, frame);
    if (!pipeline.hasGraphics) {
        throw Error("pipeline has no graphics state");
    }
    pipeline.checkGraphicsBindings();
    guessed_ = pipeline.guessed;
    stageKey_ = std::format("{:016x}", uint64_t(device.registryID));
    for (auto& part : pipeline.shaders) {
        stageKey_ += stageHash(*part);
        if (part->stage == ShaderStage::vertex) {
            vertex_ = part;
        } else if (part->stage == ShaderStage::pixel) {
            pixel_ = part;
        }
    }
    if (!linkMesh(device, pipeline, stages_, meshPasses_, linkedPixel_)) {
        translateRaster(device, pipeline, stages_);
    }
    auto missing = stage(true).attributes & ~stage(false).parameters;
    if (missing && pipeline.guessed && vertex_ && vertex_->program().stage == shader::Program::vs) {
        stages_[0] = std::make_shared<RasterStage>(device, vertex_->program(),
                                                   vertex_->translate({.extra = missing}));
    }
    if (!stages_[0] || (stage(true).attributes & ~stage(false).parameters)) {
        throw Error("unmatched raster stages");
    }
    depth_ = depthState(device, pipeline.settings);
    if (!depth_) {
        throw Error("Metal depth state");
    }
}
template <class Descriptor>
void configureRaster(Descriptor* d, id<MTLLibrary> fragment, const GraphicsSettings& settings,
                     const RenderVariant& variant) {
    d.fragmentFunction = [fragment newFunctionWithName:@"guest_fragment"];
    d.rasterSampleCount = variant.samples;
    d.alphaToCoverageEnabled = settings.blend[0];
    d.depthAttachmentPixelFormat = variant.depth;
    d.stencilAttachmentPixelFormat = variant.stencil;
    for (unsigned i = 0; i < 8; i++) {
        if (variant.colors[i] != MTLPixelFormatInvalid) {
            auto target = d.colorAttachments[i];
            target.pixelFormat = variant.colors[i];
            colorState(target, settings.blend.data() + 2 + (settings.blend[1] ? i * 10 : 0));
        }
    }
}
std::shared_ptr<const RasterStage> RenderPipeline::fragment(id<MTLDevice> device,
                                                            const GraphicsSettings& settings,
                                                            const RenderVariant& variant) const {
    uint8_t mask = 0;
    for (unsigned i = 0; i < variant.colors.size(); ++i) {
        if (integerFormat(variant.colors[i])) {
            mask |= 1u << i;
        }
    }
    mask &= stage(true).targets;
    if (!mask || !pixel_) {
        return stages_[1];
    }
    // The linked pixel program uses the mesh's reduced parameter widths.
    auto output =
        linkedPixel_ ? integerOutputs(linkedPixel_, mask) : pixel_->translate({.integer = mask});
    return std::make_shared<RasterStage>(device, pixel_->program(), output,
                                         needsDualSource(settings));
}
std::span<const id<MTLRenderPipelineState>>
RenderPipeline::remainingPasses(const RenderVariant& key) const {
    if (meshPasses_.size() < 2) {
        return {};
    }
    // Published variants are never modified or erased. The job owns the
    // pipeline while the encoder uses this view, even as new keys arrive.
    std::shared_lock lock(statesLock_);
    return std::span(states_.at(key)).subspan(1);
}
static unsigned boundColors(const RenderVariant& variant) {
    auto count = unsigned(variant.colors.size());
    while (count && variant.colors[count - 1] == MTLPixelFormatInvalid) {
        --count;
    }
    return count;
}
static void checkRasterTargets(const GraphicsSettings& settings, const RenderVariant& variant) {
    // A targetless UAV pass uses extra sample positions for coverage, not MSAA targets.
    bool targets = variant.depth != MTLPixelFormatInvalid ||
                   variant.stencil != MTLPixelFormatInvalid || boundColors(variant) != 0;
    if (settings.samples > 1 || (variant.samples > 1 && targets)) {
        throw Error("multisampled targets");
    }
}
static void tracePipeline(std::string_view name, const GraphicsSettings& settings,
                          const RenderVariant& variant, bool pageTable) {
    static const bool trace = std::getenv("BAREMETAL_TRACE_PIPES") != nullptr;
    if (!trace) {
        return;
    }
    auto fields = [](std::span<const uint32_t> words) {
        std::string result;
        for (auto word : words) {
            if (!result.empty()) {
                result += ',';
            }
            result += std::to_string(word);
        }
        return result;
    };
    auto depth = std::span(settings.depth);
    auto text = std::format("guessed pipeline state name={} stencil=[{}] depth=[{}] color_state=[",
                            name, fields(depth.subspan(3)), fields(depth.first(3)));
    auto count = boundColors(variant);
    for (unsigned i = 0; i < count; ++i) {
        auto state = std::span(settings.blend).subspan(2 + (settings.blend[1] ? i * 10 : 0), 10);
        text += std::format("{}{}:[{}]", i ? "," : "", unsigned(variant.colors[i]), fields(state));
    }
    text += std::format("] rect_strip={} page_table={}\n", variant.rectangle, pageTable);
    std::fputs(text.c_str(), stderr);
}
id<MTLRenderPipelineState> RenderPipeline::variant(id<MTLDevice> device,
                                                   const GraphicsSettings& settings,
                                                   const RenderVariant& variant, Events* events,
                                                   uint64_t frame, const PipelineArchive* archive) {
    {
        std::shared_lock lock(statesLock_);
        if (auto it = states_.find(variant); it != states_.end()) {
            return it->second.front();
        }
    }
    Interval timer(events, Stage::pipeline, frame);
    checkRasterTargets(settings, variant);
    tracePipeline(stageKey_, settings, variant, stage(false).globalMemory || stage(true).globalMemory);
    Passes passes;
    auto pixel = fragment(device, settings, variant);
    auto library = pixel ? pixel->library : nil;
    for (auto& pass : meshPasses_) {
        auto d = [MTLMeshRenderPipelineDescriptor new];
        d.meshFunction = [pass->library newFunctionWithName:@"guest_mesh"];
        d.maxTotalThreadsPerMeshThreadgroup = meshThreads();
        configureRaster(d, library ?: pass->library, settings, variant);
        d.label = pipelineKey(stageKey_ + std::to_string(passes.size()), variant, settings);
        passes.push_back(cachedPipeline(
            d, archive, [device, d](MTLPipelineOption options, NSError* __autoreleasing* error) {
                return [device newRenderPipelineStateWithMeshDescriptor:d
                                                                options:options
                                                             reflection:nil
                                                                  error:error];
            }));
    }
    if (passes.empty()) {
        // Both vertex entry points share one MSL library. Make the rectangle
        // form resident on first use, including a cached refusal.
        if (variant.rectangle && vertex_) {
            if (!guessed_) {
                vertex_->checkRectangle(settings, guessed_);
            }
            vertex_->nativeRect();
        }
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [stages_[0]->library
            newFunctionWithName:variant.rectangle ? @"guest_rectangle" : @"guest_vertex"];
        configureRaster(d, library, settings, variant);
        d.label = pipelineKey(stageKey_, variant, settings);
        passes.push_back(cachedPipeline(
            d, archive, [device, d](MTLPipelineOption options, NSError* __autoreleasing* error) {
                return [device newRenderPipelineStateWithDescriptor:d
                                                            options:options
                                                         reflection:nil
                                                              error:error];
            }));
    }
    std::unique_lock lock(statesLock_);
    return states_.emplace(variant, std::move(passes)).first->second.front();
}
void RenderPipeline::bind(id<MTLRenderCommandEncoder> enc, const GraphicsSettings& settings) const {
    auto& p = settings.raster;
    if (auto& fragment = stages_[1]) {
        for (size_t i = 0; i < fragment->samplers.size(); i++) {
            [enc setFragmentSamplerState:fragment->samplers[i] atIndex:i];
        }
    }
    auto& samplers = stages_[0]->samplers;
    for (size_t i = 0; i < samplers.size(); i++) {
        if (meshThreads()) {
            [enc setMeshSamplerState:samplers[i] atIndex:i];
        } else {
            [enc setVertexSamplerState:samplers[i] atIndex:i];
        }
    }
    [enc setDepthStencilState:depth_];
    [enc setCullMode:MTLCullMode(p[1] ? index(p[1], 3) : 0)];
    [enc setFrontFacingWinding:p[2] ? MTLWindingCounterClockwise : MTLWindingClockwise];
    [enc setDepthBias:float(int32_t(p[3]))
           slopeScale:std::bit_cast<float>(p[5])
                clamp:std::bit_cast<float>(p[4])];
    [enc setTriangleFillMode:p[0] == 2 ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
}
namespace {
using Duration = FrameBudget::Duration;
std::optional<unsigned> positiveNumber(const char* key) {
    const char* text = std::getenv(key);
    if (!text) {
        return {};
    }
    constexpr std::string_view space = " \t\n\v\r\f";
    std::string_view input(text);
    if (auto first = input.find_first_not_of(space); first != input.npos) {
        input = input.substr(first, input.find_last_not_of(space) - first + 1);
    }
    text = input.data();
    auto end = text + input.size();
    unsigned n = 0;
    auto [rest, ec] = std::from_chars(text, end, n);
    if (ec != std::errc{} || rest != end) {
        return {};
    }
    return n;
}
unsigned poolSize(bool prewarm = false) {
    auto total = std::max(1u, std::thread::hardware_concurrency());
    unsigned fast = total;
    size_t size = sizeof(fast);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &fast, &size, nullptr, 0) != 0) {
        fast = total;
    }
    auto count = prewarm ? positiveNumber("BAREMETAL_PREWARM_WORKERS").value_or(0) : 0;
    return std::min(total, count ? count : std::max(4u, fast) - 2);
}
bool screenStages(const Pipeline& pipeline) {
    for (auto& obj : pipeline.shaders) {
        if (!obj) {
            continue;
        }
        for (auto& part : obj->stages) {
            if (part.stage == shader::Program::ms ||
                (part.stage == shader::Program::vs && !part.attributes.empty())) {
                return false;
            }
        }
    }
    return true;
}
bool essential(const Pipeline& pipeline, const RenderVariant& key) {
    auto& settings = pipeline.settings;
    if (pipeline.compute || (settings.depth[0] && settings.depth[1] && settings.colorCount == 6)) {
        return true;
    }
    if (key.rectangle || !settings.inputs.empty() || settings.depth[0] || settings.depth[3] ||
        (settings.topology && settings.topology != 3)) {
        return false;
    }
    return screenStages(pipeline);
}
bool compilerCrashed(std::string_view message) {
    return message.contains("XPC_ERROR_CONNECTION_INTERRUPTED") ||
           message.contains("Compiler encountered an internal error");
}
} // namespace
struct PipelineJob {
    explicit PipelineJob(std::shared_ptr<const Pipeline> source) : program(std::move(source)) {}
    std::shared_ptr<const Pipeline> program;
    std::shared_ptr<RenderPipeline> render;
    std::string failure;
    struct Variant {
        std::shared_ptr<ComputePipeline> compute;
        id<MTLRenderPipelineState> state = nil;
        std::string error;
        bool counted = false;
    };
    std::map<RenderVariant, Variant> variants;
    bool scheduled = false;
    bool parked = false;
    bool ready(const RenderVariant& key) const {
        return !failure.empty() || variants.contains(key);
    }
    CompiledWork result(const RenderVariant& key, bool cached) {
        if (!failure.empty()) {
            throw shader::Error(failure);
        }
        auto it = variants.find(key);
        if (it == variants.end()) {
            return {};
        }
        if (!it->second.error.empty()) {
            throw shader::Error(it->second.error);
        }
        // Both result paths hold the pool lock. Only the first title draw with
        // a completed graphics variant counts, never prewarm or a deferred acquire.
        auto& variant = it->second;
        if (variant.state && !std::exchange(variant.counted, true)) {
            shaderStats().countSolid(program->settings, boundColors(key),
                                     std::ranges::any_of(key.colors, integerFormat), cached);
        }
        return {variant.compute, render, variant.state};
    }
};
struct PipelineCompiler::Pool : std::enable_shared_from_this<Pool> {
    struct Request {
        std::shared_ptr<PipelineJob> job;
        std::optional<RenderVariant> variant;
        uint64_t frame;
        bool awaited = false;
    };
    id<MTLDevice> device;
    std::shared_ptr<Events> events;
    bool diagnostic;
    PipelineArchive archive;
    std::mutex lock;
    std::condition_variable changed;
    FrameBudget budget, graphics;
    std::optional<unsigned> cap = positiveNumber("BAREMETAL_GRAPHICS_BUDGET_MS");
    unsigned workers = poolSize(), warmers = poolSize(true), extra = 0, active = 0;
    size_t open = 0;
    bool behind = false;
    using ComputeKey = std::pair<ShaderDigest, std::vector<uint8_t>>;
    std::map<ComputeKey, std::weak_ptr<PipelineJob>> computing;
    std::map<ComputeKey, std::shared_ptr<PipelineJob>> ahead;
    std::shared_ptr<PipelineJob> lookup(const std::shared_ptr<const Pipeline>& pipeline) {
        if (auto stage = pipeline->compute ? pipeline->computeShader() : nullptr) {
            ComputeKey key{stage->digest, pipeline->root};
            if (auto made = ahead.extract(key)) {
                return std::move(made.mapped());
            }
            auto& current = computing[key];
            if (auto found = current.lock()) {
                return found;
            }
            auto created = std::make_shared<PipelineJob>(pipeline);
            current = created;
            return created;
        }
        return std::make_shared<PipelineJob>(pipeline);
    }
    size_t completed = 0, refused = 0;
    bool stopped = false, past = false;
    uint64_t pastFrame = 0;
    std::deque<Request> demanded, deferred, previous, registered;
    Pool(id<MTLDevice> metal, std::shared_ptr<Events> log, bool debug)
        : device(metal), events(std::move(log)), diagnostic(debug) {
        if ([device respondsToSelector:@selector(setShouldMaximizeConcurrentCompilation:)]) {
            device.shouldMaximizeConcurrentCompilation = YES;
        }
        archive.open(device);
        if (diagnostic) {
            std::fprintf(stderr, "Metal prewarm workers=%u compilers=%zu\n", workers,
                         size_t(device.maximumConcurrentCompilationTaskCount));
        }
    }
    Duration waitFor(uint64_t frame, bool needed, bool builder) {
        if (builder) {
            return std::chrono::seconds(120);
        }
        auto stamp = now();
        auto wait = budget.left(frame, stamp);
        if (pastFrame != frame) {
            pastFrame = frame;
            past = false;
        }
        if (!wait.count() && !past && !budget.crashed()) {
            wait = std::chrono::milliseconds(20);
        }
        if (cap && !needed && frame >= 300) {
            wait = std::min(wait, graphics.left(frame, stamp, std::chrono::milliseconds(*cap)));
        }
        return wait;
    }
    size_t pending() const {
        return demanded.size() + deferred.size() + previous.size() + registered.size();
    }
    unsigned limit() {
        behind = deferred.size() > 32 || (behind && !deferred.empty());
        if (!demanded.empty()) {
            return workers + extra + unsigned(cap.has_value());
        }
        return deferred.empty() ? warmers : workers + (behind ? extra : 0);
    }
    void schedule() {
        auto available = limit();
        auto count = std::min<size_t>(available, active + pending());
        while (!stopped && active < count) {
            ++active;
            auto pool = shared_from_this();
            try {
                std::thread([pool] { pool->run(); }).detach();
            } catch (const std::system_error&) {
                --active;
                break;
            }
        }
    }
    // metal.rs::next_job uses the newest awaited request first. Translation
    // history and then the remaining registrations are FIFO (prewarm.rs).
    Request next() {
        auto& queue = !demanded.empty()   ? demanded
                      : !deferred.empty() ? deferred
                      : !previous.empty() ? previous
                                          : registered;
        Request task = std::move(queue.front());
        queue.pop_front();
        return task;
    }
    void run() {
        pthread_setname_np("pipeline-compile");
        pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, -15);
        PipelineJob* compiling = nullptr;
        parkCompiler = [this, &compiling](bool parked) {
            std::scoped_lock guard(lock);
            if (parked) {
                // One request can compile several mesh passes or both A/B forms.
                // Only its first timeout relinquishes the open-job reference.
                if (!std::exchange(compiling->parked, true)) {
                    --open;
                    changed.notify_all();
                }
                --active;
                schedule();
            } else {
                ++active;
            }
        };
        std::unique_lock guard(lock);
        while (!stopped && pending() && active <= limit()) {
            auto request = next();
            compiling = request.job.get();
            guard.unlock();
            @autoreleasepool {
                compile(request);
            }
            guard.lock();
        }
        --active;
        parkCompiler = {};
    }
    bool promote(const std::shared_ptr<PipelineJob>& job) {
        for (auto* queue : {&previous, &registered}) {
            auto it = std::ranges::find(*queue, job, &Request::job);
            if (it != queue->end()) {
                queue->erase(it);
                return true;
            }
        }
        return false;
    }
    void noteResult(PipelineJob& job, const PipelineJob::Variant& variant, uint64_t frame,
                    bool render) {
        if (!variant.error.empty()) {
            ++refused;
            const auto& stages = job.program->shaders;
            shaderStats().refuse(stages.empty() ? std::string_view("pipeline")
                                                : stages.front()->hash,
                                 variant.error);
            if (diagnostic) {
                std::fprintf(stderr, "deferred shader: %.230s\n", variant.error.c_str());
            }
            if (compilerCrashed(variant.error) && frame == pastFrame) {
                budget.spend(frame, now());
            }
            if (!render) {
                job.failure = variant.error;
            }
        }
    }
    bool submitRequest(const std::shared_ptr<PipelineJob>& job, const RenderVariant& key,
                       uint64_t frame, bool waiting) {
        if (!job->scheduled || promote(job)) {
            for (auto& part : job->program->shaders) {
                part->wanted.store(true, std::memory_order_relaxed);
            }
            job->scheduled = true;
            auto& queue = waiting ? demanded : deferred;
            queue.push_front({job, key, frame});
            ++open;
            schedule();
            return true;
        }
        return false;
    }
    bool waitForCompile(std::unique_lock<std::mutex>& guard,
                        std::unique_lock<std::mutex>* lookupLock,
                        std::chrono::steady_clock::time_point end, auto done) {
        if (lookupLock) {
            lookupLock->unlock();
        }
        bool ready = changed.wait_until(guard, end, done);
        // Reacquire in caller order. No lookup can be blocked on us here.
        if (lookupLock) {
            guard.unlock();
            lookupLock->lock();
            guard.lock();
        }
        return ready;
    }
    void compile(const Request& request);
    CompiledWork acquire(std::shared_ptr<PipelineJob> job, uint64_t frame, const RenderVariant& key,
                         std::unique_lock<std::mutex>* lookupLock);
};
void PipelineCompiler::Pool::compile(const Request& request) {
    auto& job = *request.job;
    auto& program = *job.program;
    auto frame = request.frame;
    // Registration translates each shared shader, not a Metal PSO for every
    // description. Only work with a concrete draw/dispatch variant makes one.
    if (!request.variant) {
        Interval timer(events.get(), Stage::shader, frame);
        for (auto& part : program.shaders) {
            part->warm();
        }
        std::scoped_lock guard(lock);
        ++completed;
        job.scheduled = false;
        changed.notify_all();
        return;
    }
    auto render = job.render;
    PipelineJob::Variant variant;
    try {
        if (program.compute) {
            variant.compute = std::make_shared<ComputePipeline>(
                device, program, events.get(), frame, &archive, request.variant->threadCounts);
        } else {
            if (!render) {
                render = std::make_shared<RenderPipeline>(device, program, events.get(), frame);
            }
            variant.state = render->variant(device, program.settings, *request.variant,
                                            events.get(), frame, &archive);
        }
    } catch (const std::exception& e) {
        variant.error = e.what();
    }
    std::scoped_lock guard(lock);
    if (!job.parked) {
        --open;
    }
    job.parked = false;
    if (variant.error.empty()) {
        shaderStats().made(render && !render->remainingPasses(*request.variant).empty());
    }
    noteResult(job, variant, frame, bool(render) || program.compute);
    ++completed;
    job.render = std::move(render);
    job.variants.emplace(*request.variant, std::move(variant));
    job.scheduled = false;
    changed.notify_all();
}
namespace {
bool compileOfflock(bool compute) {
    static auto on = [](const char* key) {
        const char* text = std::getenv(key);
        return !text || std::string_view(text) != "0";
    };
    static const bool computeWait = on("BAREMETAL_COMPUTE_COMPILE_OFFLOCK");
    static const bool renderWait = on("BAREMETAL_RENDER_COMPILE_OFFLOCK");
    return compute ? computeWait : renderWait;
}
} // namespace
CompiledWork PipelineCompiler::Pool::acquire(std::shared_ptr<PipelineJob> job, uint64_t frame,
                                             const RenderVariant& key,
                                             std::unique_lock<std::mutex>* lookupLock) {
    std::unique_lock guard(lock);
    if (job->ready(key)) {
        shaderStats().hit();
        return job->result(key, true);
    }
    // A one-shot builder pass is never postponed to another frame: later
    // dispatches consume its output, including during a streaming transition.
    bool builder = job->program->isBuilder();
    auto wait = waitFor(frame, essential(*job->program, key), builder);
    auto capture = builder || compileOfflock(job->program->compute) ? lookupLock : nullptr;
    bool awaited = builder || !cap || wait > std::chrono::milliseconds(*cap);
    auto end = std::chrono::steady_clock::now() + wait;
    while (!stopped && !job->ready(key)) {
        bool started = submitRequest(job, key, frame, awaited);
        if ((!started && !capture) || !wait.count() || job->parked) {
            break;
        }
        bool ready = waitForCompile(guard, capture, end, [&] {
            return stopped || !job->scheduled || job->parked || job->ready(key);
        });
        if (!ready) {
            break;
        }
    }
    if (!job->ready(key) && pastFrame == frame && !budget.left(frame, now()).count()) {
        past = true;
    }
    return job->result(key, false);
}
std::shared_ptr<PipelineCompiler::Pool> PipelineCompiler::current() {
    std::scoped_lock guard(access_);
    return pool_;
}
void PipelineCompiler::open(id<MTLDevice> device, const std::shared_ptr<Events>& events,
                            bool diagnostic) {
    auto pool = std::make_shared<Pool>(device, events, diagnostic);
    std::scoped_lock guard(access_);
    pool->stopped = interrupted_;
    pool_ = std::move(pool);
}
RetainedShaders PipelineCompiler::files() {
    auto pool = current();
    return pool ? pool->archive.files() : RetainedShaders{};
}
void PipelineCompiler::bound(const Pipeline& pipeline, const void* object, uint64_t frame) {
    if (pipeline.bound(object, frame)) {
        if (auto pool = current()) {
            pool->archive.bound(pipeline);
        }
    }
}
void PipelineCompiler::prewarm(std::shared_ptr<PipelineJob>& job,
                               const std::shared_ptr<const Pipeline>& pipeline, uint64_t frame,
                               bool priority) {
    static const auto disabled = std::getenv("BAREMETAL_NO_SHADER_PREWARM");
    if (disabled && *disabled && std::string_view(disabled) != "0") {
        return;
    }
    auto handle = current();
    if (!handle) {
        return;
    }
    auto& pool = *handle;
    bool previous = priority;
    for (auto& part : pipeline->shaders) {
        if (priority || pool.archive.known(*part)) {
            part->wanted.store(true, std::memory_order_relaxed);
            previous = true;
        }
    }
    std::scoped_lock guard(pool.lock);
    if (pool.stopped || job) {
        return;
    }
    job = pool.lookup(pipeline);
    if (job->scheduled || !job->variants.empty()) {
        return;
    }
    job->scheduled = true;
    (previous ? pool.previous : pool.registered).push_back({job, std::nullopt, frame});
    pool.schedule();
}
CompiledWork PipelineCompiler::acquire(std::shared_ptr<PipelineJob>& job,
                                       const std::shared_ptr<const Pipeline>& pipeline,
                                       uint64_t frame, const RenderVariant& variant,
                                       std::unique_lock<std::mutex>* lookupLock) {
    auto handle = current();
    if (!handle) {
        return {};
    }
    if (pipeline->firstBind.exchange(false, std::memory_order_relaxed)) {
        handle->archive.bound(*pipeline);
    }
    if (!job) {
        std::scoped_lock guard(handle->lock);
        job = handle->lookup(pipeline);
    }
    auto result = handle->acquire(job, frame, variant, lookupLock);
    if (!result) {
        shaderStats().deferred();
    }
    return result;
}
size_t PipelineCompiler::compilesOpen() {
    if (auto pool = current()) {
        std::scoped_lock guard(pool->lock);
        return pool->open;
    }
    return 0;
}
void PipelineCompiler::moreCompilers(unsigned threads) {
    if (auto pool = current()) {
        std::scoped_lock guard(pool->lock);
        pool->extra = threads - std::min(pool->workers, threads);
        pool->schedule();
    }
}
bool PipelineCompiler::makeAhead(const std::shared_ptr<const Pipeline>& pipeline,
                                 bool threadCounts) {
    auto pool = current();
    auto stage = pipeline->computeShader();
    if (!pool || !stage) {
        return false;
    }
    auto before = compilerClock.started.load();
    std::shared_ptr<ComputePipeline> made;
    try {
        made = std::make_shared<ComputePipeline>(pool->device, *pipeline, pool->events.get(), 0,
                                                  &pool->archive, threadCounts);
    } catch (const std::exception& error) {
        if (archiveFlag("BAREMETAL_TRACE_WARM_FAILS")) {
            std::fprintf(stderr, "warm: compute pipeline %s failed before the title: %s\n",
                         stage->hash.c_str(), error.what());
        }
        throw;
    }
    std::scoped_lock guard(pool->lock);
    if (!pool->stopped) {
        auto job = pool->lookup(pipeline);
        RenderVariant variant;
        variant.threadCounts = threadCounts;
        auto& baked = job->variants[variant];
        baked.error.clear();
        baked.compute = std::move(made);
        pool->ahead[{stage->digest, pipeline->root}] = job;
        pool->changed.notify_all();
    }
    return compilerClock.started.load() != before;
}
void PipelineCompiler::interrupt() {
    std::shared_ptr<Pool> pool;
    {
        std::scoped_lock guard(access_);
        interrupted_ = true;
        pool = pool_;
    }
    if (!pool) {
        return;
    }
    std::scoped_lock guard(pool->lock);
    pool->stopped = true;
    pool->open -= pool->demanded.size() + pool->deferred.size();
    pool->changed.notify_all();
    for (auto* q : {&pool->demanded, &pool->deferred, &pool->registered, &pool->previous}) {
        q->clear();
    }
}
void PipelineCompiler::finish() {
    interrupt();
    if (auto pool = current()) {
        pool->archive.finish();
    }
}
} // namespace martini::xbox
