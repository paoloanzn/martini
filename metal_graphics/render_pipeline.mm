#include "render_pipeline.hpp"

#include "render_targets.hpp"
#include "shader_pack.hpp"
#include "temporal_reconstruction.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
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
// Optional macOS extension. Reading a saved metallib always uses the public
// MTLDevice API; a runtime without this selector just uses the normal compiler.
@protocol MartiniLibraryContents
- (NSData*)libraryDataContents;
@end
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
// A registry ID identifies a live device, not a persistent target. Keep
// binaries separate by driver build, GPU model and Metal architecture.
std::string binaryTarget(id<MTLDevice> device) {
    char build[128]{};
    size_t length = sizeof(build);
    auto model = device.name.UTF8String;
    auto arch = device.architecture.name.UTF8String;
    if (!model || !*model || !arch || !*arch ||
        sysctlbyname("kern.osversion", build, &length, nullptr, 0)) {
        return std::format("session-{:016x}", uint64_t(device.registryID));
    }
    auto target = std::format("{}:{}:{}", model, arch, build);
    return programKey({reinterpret_cast<const uint8_t*>(target.data()), target.size()});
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
constexpr auto pipelinePlanFile = "martini-pipelines-v1";
struct ArchiveCapacity {
    // The title path enables AOT even without a launcher environment. Opening
    // the same plan directly must not prune a previously prepared archive.
    explicit ArchiveCapacity(const fs::path& directory) {
        std::error_code ec;
        if (std::getenv("MARTINI_COMPUTE_AHEAD") || std::getenv("MARTINI_AOT") ||
            fs::is_regular_file(directory / pipelinePlanFile, ec)) {
            remaining = 8ull << 30;
        }
    }
    uint64_t remaining = 2ull << 30;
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
// A worker can create a gpuarchiver directory while another worker serializes
// an unrelated archive. Only retire stale scratch at startup, never on a write.
void sweepArchiveScratch() {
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
    auto directory = fs::path(path) / bundle.fileSystemRepresentation / "com.apple.gpuarchiver";
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(directory, ec))) {
        return;
    }
    auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(24);
    for (fs::directory_iterator it(directory, ec), end; it != end && !ec; it.increment(ec)) {
        std::error_code error;
        if (it->path().filename().string().starts_with("gpuarchiver-") &&
            fs::is_directory(it->symlink_status(error)) &&
            fs::last_write_time(it->path(), error) < cutoff && !error) {
            fs::remove_all(it->path(), error);
        }
    }
}
void archiveTiming(const char* stage, id descriptor, uint64_t start, bool ok, NSError* error) {
    static const bool trace = archiveFlag("MARTINI_TRACE_ARCHIVE");
    if (trace || !ok) {
        std::fprintf(stderr, "Metal archive %s %s %.3fms %s\n", stage,
                     [[descriptor label] UTF8String] ?: "unnamed", double(now() - start) / 1e6,
                     ok ? "ok" : (error.localizedDescription.UTF8String ?: "failed"));
    }
}
bool addFunctions(id<MTLBinaryArchive> archive, id descriptor, const char* stage) {
    NSError* error = nil;
    auto start = now();
    bool ok;
    if ([descriptor isKindOfClass:MTLComputePipelineDescriptor.class]) {
        ok = [archive addComputePipelineFunctionsWithDescriptor:descriptor error:&error];
    } else if ([descriptor isKindOfClass:MTLMeshRenderPipelineDescriptor.class]) {
        ok = [archive addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:&error];
    } else {
        ok = [archive addRenderPipelineFunctionsWithDescriptor:descriptor error:&error];
    }
    archiveTiming(stage, descriptor, start, ok, error);
    return ok;
}
} // namespace
struct PipelineArchive::Storage : std::enable_shared_from_this<Storage> {
    id<MTLDevice> device;
    fs::path directory;
    std::string prefix, run;
    std::mutex lock;
    NSArray<id<MTLBinaryArchive>>* settled = @[];
    FirstBinds history;
    bool binary = !archiveFlag("MARTINI_NO_PIPELINE_ARCHIVE");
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
    size_t saved = 0, abandoned = 0;
    bool ending = false;
    std::atomic_bool finishing = false;
    std::atomic_uint64_t hits = 0, misses = 0;
    uint64_t generation = 0;
    Storage(id<MTLDevice> dev, fs::path path) : device(dev), directory(std::move(path)) {
        prefix = std::format("martini-gpu-{}-", binaryTarget(device));
        run = std::format("{}{}-{}-", prefix, now(), getpid());
        auto disabled = std::getenv("MARTINI_NO_SHADER_CACHE");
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
        sweepArchiveScratch();
        load();
    }
    struct Input {
        fs::path path;
        id<MTLBinaryArchive> result = nil;
    };
    void load() {
        ArchiveCapacity capacity(directory);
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
        dispatch_apply(
            inputs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
                @autoreleasepool {
                    auto d = [MTLBinaryArchiveDescriptor new];
                    d.url = archiveUrl(slots[n].path);
                    NSError* error = nil;
                    slots[n].result = [dev newBinaryArchiveWithDescriptor:d error:&error];
                    if (!slots[n].result) {
                        std::fprintf(stderr, "Metal archive open %s: %s\n", slots[n].path.c_str(),
                                     error.description.UTF8String);
                    }
                }
            });
        auto archives = [NSMutableArray new];
        for (auto& entry : inputs) {
            // An open failure can be transient. Let normal capacity eviction
            // retire old parts, never discard a whole run on a service error.
            if (entry.result) {
                [archives addObject:entry.result];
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
    enum class Write { saved, split, failed };
    Write write(id<MTLBinaryArchive> archive) {
        auto path = directory / (run + std::to_string(++index) + ".metalarchive");
        auto temp = path;
        temp += ".tmp";
        NSError* error = nil;
        if (![archive serializeToURL:archiveUrl(temp) error:&error]) {
            std::error_code ec;
            fs::remove(temp, ec);
            auto info = std::string_view(error.localizedDescription.UTF8String ?: "");
            std::fprintf(stderr, "Metal archive serialize part=%zu: %s\n", index,
                         error.description.UTF8String ?: "unknown error");
            // A permissions or space error cannot be repaired by splitting.
            bool compiler = [error.domain isEqualToString:MTLBinaryArchiveDomain] &&
                            (error.code == MTLBinaryArchiveErrorCompilationFailure ||
                             error.code == MTLBinaryArchiveErrorInternalError);
            return compiler || info.contains("XPC_ERROR_CONNECTION_INTERRUPTED") ||
                           info.contains("Compiler encountered an internal error")
                       ? Write::split
                       : Write::failed;
        }
        std::error_code ec;
        fs::rename(temp, path, ec);
        if (ec) {
            std::fprintf(stderr, "Metal archive rename part=%zu: %s\n", index,
                         ec.message().c_str());
            fs::remove(temp, ec);
            return Write::failed;
        }
        ++writes;
        return Write::saved;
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
            if (!addFunctions(part.binary, part.batch[part.at++], "recover")) {
                std::fprintf(stderr, "Metal archive rebuild failed at %zu/%zu\n", part.at,
                             size_t(part.batch.count));
                part.binary = nil;
                return true;
            }
            if (now() >= until && part.at < part.batch.count) {
                return false;
            }
        }
        return true;
    }
    void persist(const Part& part) {
        auto result = part.binary ? write(part.binary) : Write::split;
        if (result == Write::split && part.batch.count > 1) {
            split(part.batch);
        } else if (result == Write::saved) {
            saved += part.batch.count;
            if (archiveFlag("MARTINI_TRACE_ARCHIVE")) {
                std::fprintf(stderr, "Metal archive saved part=%zu descriptors=%zu\n", index,
                             size_t(part.batch.count));
            }
        } else {
            abandoned += part.batch.count;
            std::fprintf(stderr, "Metal archive not saved: %zu descriptors\n",
                         size_t(part.batch.count));
        }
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
            persist(part);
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
        }
        if (!parts.empty()) {
            drain();
        }
        static const bool trace = archiveFlag("MARTINI_TRACE_ARCHIVE");
        if (trace) {
            std::fprintf(stderr,
                         "Metal archive: hits=%llu misses=%llu parts=%zu writes=%u "
                         "saved=%zu abandoned=%zu compiler_ms=%.1f overdue=%llu\n",
                         (unsigned long long)hits.load(), (unsigned long long)misses.load(),
                         parts.size(), writes, saved, abandoned,
                         double(compilerClock.advance(0)) / 1e6,
                         (unsigned long long)compilerClock.overdue.load());
        }
    }
    void enqueue(id descriptor) {
        std::unique_lock freeze(changing);
        if (!adding) {
            adding = fresh();
        }
        if (!adding || !addFunctions(adding, descriptor, "writer")) {
            adding = nil;
            ++abandoned;
            if (pending.count) {
                ++generation;
                parts.push_back({nil, [pending copy]});
                [pending removeAllObjects];
                freeze.unlock();
                drain();
            }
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
        configured = std::getenv("MARTINI_CACHE_DIR");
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
// A preparation worker owns the only mutable reference to its archive. Build
// the PSO there first so the writer need only serialize it, not compile it again.
struct PipelineArchive::Batch {
    std::shared_ptr<Storage> store;
    id<MTLBinaryArchive> binary = nil;
    NSMutableArray* inputs = [NSMutableArray new];
    uint64_t started = 0;
    explicit Batch(std::shared_ptr<Storage> storage) : store(std::move(storage)) {}
    void publish() {
        if (!inputs.count) {
            return;
        }
        auto owner = store;
        auto archive = binary;
        NSArray* batch = [inputs copy];
        binary = nil;
        [inputs removeAllObjects];
        dispatch_async(owner->writer, ^{
            @autoreleasepool {
                owner->parts.push_back({archive, batch, batch.count});
                owner->drain();
            }
        });
    }
    ~Batch() {
        publish();
    }
};
PipelineArchive PipelineArchive::builder() const {
    auto worker = *this;
    if (storage_ && storage_->binary) {
        worker.batch_ = std::make_shared<Batch>(storage_);
    }
    return worker;
}
void PipelineArchive::checkpoint() const {
    if (batch_ && batch_->inputs.count &&
        (batch_->inputs.count >= 64 || now() - batch_->started >= 30ull * NSEC_PER_SEC)) {
        batch_->publish();
    }
}
void PipelineArchive::finishPreparation() const {
    auto store = storage_;
    if (!store || !store->binary) {
        return;
    }
    std::fprintf(stderr, "Metal AOT archives: hits=%llu misses=%llu\n",
                 (unsigned long long)store->hits.load(), (unsigned long long)store->misses.load());
    // All worker batches have been published. Drain even split retries before
    // guest entry, so the archive writer never starts a compile during play.
    dispatch_sync(store->writer, ^{
        @autoreleasepool {
            store->flush();
            while (!store->parts.empty()) {
                store->drain();
            }
        }
    });
}
id<MTLBinaryArchive> PipelineArchive::precompile(id descriptor) const {
    if (!batch_) {
        return nil;
    }
    checkpoint();
    if (!batch_->binary) {
        batch_->started = now();
        batch_->binary = storage_->fresh();
    }
    if (!batch_->binary) {
        return nil;
    }
    ++compilerClock.started;
    compilerClock.advance(1);
    bool added = addFunctions(batch_->binary, descriptor, "add");
    compilerClock.advance(-1);
    if (!added) {
        // A failed GPUArchiver session can fail every subsequent descriptor.
        // Keep any completed entries but give the next request a fresh session.
        batch_->publish();
        batch_->binary = nil;
        return nil;
    }
    [batch_->inputs addObject:[descriptor copy]];
    return batch_->binary;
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
// D3D12_BLEND leaves 12 and 13 unused. The destination colour and alpha
// entries also have a different order in Metal. In particular, 16 is the
// second fragment colour, not an inverted constant blend colour.
constexpr MTLBlendFactor factor(uint32_t value, bool alpha) {
    switch (value) {
    case 1:
        return MTLBlendFactorZero;
    case 2:
        return MTLBlendFactorOne;
    case 3:
        return MTLBlendFactorSourceColor;
    case 4:
        return MTLBlendFactorOneMinusSourceColor;
    case 5:
        return MTLBlendFactorSourceAlpha;
    case 6:
        return MTLBlendFactorOneMinusSourceAlpha;
    case 7:
        return MTLBlendFactorDestinationAlpha;
    case 8:
        return MTLBlendFactorOneMinusDestinationAlpha;
    case 9:
        return MTLBlendFactorDestinationColor;
    case 10:
        return MTLBlendFactorOneMinusDestinationColor;
    case 11:
        return MTLBlendFactorSourceAlphaSaturated;
    case 14:
        return alpha ? MTLBlendFactorBlendAlpha : MTLBlendFactorBlendColor;
    case 15:
        return alpha ? MTLBlendFactorOneMinusBlendAlpha : MTLBlendFactorOneMinusBlendColor;
    case 16:
        return MTLBlendFactorSource1Color;
    case 17:
        return MTLBlendFactorOneMinusSource1Color;
    case 18:
        return MTLBlendFactorSource1Alpha;
    case 19:
        return MTLBlendFactorOneMinusSource1Alpha;
    case 20:
        return MTLBlendFactorBlendAlpha;
    case 21:
        return MTLBlendFactorOneMinusBlendAlpha;
    default:
        throw Error("unsupported blend factor");
    }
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
        auto value = std::getenv("MARTINI_SAMPLER_REDUCTION");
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
static void heapLod(MTLSamplerDescriptor* d, const uint32_t* p, bool console, bool comparison) {
    auto bounded = [](uint32_t word, float minimum) {
        return std::min(std::max(minimum, std::bit_cast<float>(word)), FLT_MAX);
    };
    d.lodMinClamp = bounded(p[console ? 9 : 11], 0.f);
    d.lodMaxClamp = console && !p[3] ? d.lodMinClamp : bounded(p[console ? 10 : 12], d.lodMinClamp);
    // Immediate sampler bias is emitted by the shader translator. Heap bias
    // is supplied at descriptor creation, not compiled into the shader.
    if (@available(macOS 26.0, *)) {
        static const bool materialBias = [] {
            auto* mode = std::getenv("MARTINI_MATERIAL_LOD");
            return mode && std::string_view(mode) == "guest";
        }();
        d.lodBias = samplerLodBias(p, console, comparison, materialBias);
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
    heapLod(d, p, console, comparison);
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
        // Only a live worker can park a request. During offline preparation the
        // launch watchdog owns the deadline; a slow PSO must not be discarded.
        static const bool again = archiveFlag("MARTINI_COMPILE_AGAIN");
        auto timeout = parkCompiler ? dispatch_time(DISPATCH_TIME_NOW,
                                                    (again ? 10 : 1) * seconds * NSEC_PER_SEC)
                                    : DISPATCH_TIME_FOREVER;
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
    auto compile = dispatch_block_create_with_qos_class(
        DISPATCH_BLOCK_ENFORCE_QOS_CLASS, QOS_CLASS_DEFAULT, -15, ^{
            @autoreleasepool {
                NSError* __autoreleasing error = nil;
                ++compilerClock.started;
                compilerClock.advance(1);
                auto start = now();
                job->result = make(MTLPipelineOptionNone, &error);
                compilerClock.advance(-1);
                archiveTiming("fallback", d, start, job->result != nil, error);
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
    if (archive) {
        if (auto binary = archive->precompile(d)) {
            d.binaryArchives = @[ binary ];
            NSError* __autoreleasing error = nil;
            auto start = now();
            auto state = make(MTLPipelineOptionFailOnBinaryArchiveMiss, &error);
            d.binaryArchives = nil;
            archiveTiming("replay", d, start, state != nil, error);
            if (state) {
                return state;
            }
            // The worker already owns this descriptor. A second writer add
            // would compile or archive the same pipeline twice.
            return coldPipeline(d, PipelineArchive{}, make);
        }
    }
    return coldPipeline(d, archive ? *archive : PipelineArchive{}, make);
}
namespace {
// Metal's source cache can evict an earlier stage during a single large build.
// Preserve executable libraries alongside the pipeline archive, keyed on the
// exact post-link source, device, compiler environment and compile options.
struct PreparedLibraries {
    fs::path directory;
    std::string prefix;
    std::atomic_size_t hits = 0, builds = 0, saved = 0;
    using Hash = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
    static constexpr size_t maxBytes = 128u << 20;
    static Hash digest(const void* bytes, size_t count) {
        Hash hash;
        CC_SHA256(bytes, CC_LONG(count), hash.data());
        return hash;
    }
    PreparedLibraries(id<MTLDevice> device, const fs::path& dir) : directory(dir) {
        if (archiveFlag("MARTINI_NO_LIBRARY_CACHE")) {
            return;
        }
        prefix = std::format("martini-air-2-{}-safe-{}-", binaryTarget(device),
                             unsigned([MTLCompileOptions new].languageVersion));
    }
    NSURL* file(const Hash& key) const {
        std::string name = prefix;
        for (auto byte : key) {
            std::format_to(std::back_inserter(name), "{:02x}", byte);
        }
        return archiveUrl(directory / name);
    }
    id<MTLLibrary> read(id<MTLDevice> device, const Hash& key) {
        auto url = file(key);
        std::error_code ec;
        auto size = fs::file_size(url.fileSystemRepresentation, ec);
        if (ec || size < 2 * sizeof(Hash) + 4 || size > maxBytes) {
            return nil;
        }
        auto data = [NSData dataWithContentsOfURL:url];
        if (data.length != size) {
            return nil;
        }
        auto start = static_cast<const uint8_t*>(data.bytes);
        auto payload = start + 2 * sizeof(Hash);
        size_t count = size - 2 * sizeof(Hash);
        if (std::memcmp(start, key.data(), sizeof(Hash)) || std::memcmp(payload, "MTLB", 4) ||
            std::memcmp(start + sizeof(Hash), digest(payload, count).data(), sizeof(Hash))) {
            return nil;
        }
        auto bytes =
            dispatch_data_create(payload, count, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        auto lib = [device newLibraryWithData:bytes error:nil];
        if (lib) {
            ++hits;
        }
        return lib;
    }
    void publish(const fs::path& destination, const Hash& key, NSData* data) {
        // Foundation's atomic writes may stage outside the sandbox grant.
        // Create the temporary in the same private directory as the library.
        static std::atomic_uint64_t serial;
        auto temporary = destination;
        temporary += std::format(".{}.{}.tmp", getpid(), serial.fetch_add(1));
        auto check = digest(data.bytes, data.length);
        std::ofstream out(temporary, std::ios::binary);
        out.write(reinterpret_cast<const char*>(key.data()), key.size());
        out.write(reinterpret_cast<const char*>(check.data()), check.size());
        out.write(static_cast<const char*>(data.bytes), data.length);
        out.close();
        std::error_code ec;
        if (out) {
            fs::rename(temporary, destination, ec);
        }
        if (!out || ec) {
            fs::remove(temporary, ec);
            return;
        }
        ++saved;
    }
    void save(id<MTLLibrary> lib, const Hash& key) {
        if (![lib respondsToSelector:@selector(libraryDataContents)]) {
            return;
        }
        @try {
            auto data = [(id<MartiniLibraryContents>)lib libraryDataContents];
            if (![data isKindOfClass:NSData.class] || data.length < 4 ||
                data.length > maxBytes - 2 * sizeof(Hash) || std::memcmp(data.bytes, "MTLB", 4)) {
                return;
            }
            publish(file(key).fileSystemRepresentation, key, data);
        } @catch (NSException* exception) {
            std::fprintf(stderr, "Metal library export unavailable: %s\n",
                         exception.name.UTF8String);
        }
    }
};
thread_local PreparedLibraries* preparingLibraries = nullptr;
} // namespace
static id<MTLLibrary> loadLibrary(id<MTLDevice> device, const std::string& code) {
    NSError* error = nil;
    id<MTLLibrary> library = nil;
    if (code.starts_with("MTLB")) {
        auto bytes = dispatch_data_create(code.data(), code.size(), nullptr,
                                          DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:bytes error:&error];
    } else {
        auto* cache = preparingLibraries;
        PreparedLibraries::Hash key{};
        if (cache) {
            key = PreparedLibraries::digest(code.data(), code.size());
            if (auto hit = cache->read(device, key)) {
                return hit;
            }
            ++cache->builds;
        }
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        auto source = [[NSString alloc] initWithBytes:code.data()
                                               length:code.size()
                                             encoding:NSUTF8StringEncoding];
        if (source) {
            library = [device newLibraryWithSource:source options:options error:&error];
            if (library && cache) {
                cache->save(library, key);
            }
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
    if (!threadCounts && stage->stage == ShaderStage::compute && first &&
        preparePack(device, pipeline, events, frame, archive, first, *stage)) {
        return;
    }
    compile(device, pipeline, events, frame, archive, first);
    if (packCandidate || reconstruction) {
        return;
    }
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
// Cover the first three calls, then sample new grid sizes on later frames.
// A large in-place matrix can use tens of MiB per comparison. Limit extra
// readbacks to one per pipeline per frame and eight distinct sizes in total.
bool ComputePipeline::PackSamples::select(uint64_t frame, std::array<uint32_t, 3> shape) {
    std::scoped_lock guard(lock);
    if (attempts >= 3 &&
        (lastFrame == frame || shapes.size() >= 8 || std::ranges::contains(shapes, shape))) {
        return false;
    }
    if (!std::ranges::contains(shapes, shape)) {
        shapes.push_back(shape);
    }
    ++attempts;
    lastFrame = frame;
    return true;
}
static bool wantsReconstruction(const PipelineShader& stage) {
    return stage.digest == TemporalReconstruction::shaderID &&
           std::string_view(std::getenv("MARTINI_RECONSTRUCTION") ?: "") == "leonida" &&
           std::string_view(std::getenv("MARTINI_VERIFY_SHADER_PACK") ?: "") != "1";
}
// Replace after translation so an on-disk hit exposes the same interface.
// The Metal library and pipeline archive both see the resulting source.
bool ComputePipeline::preparePack(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                                  uint64_t frame, const PipelineArchive* archive,
                                  const MetalShader& first, const PipelineShader& stage) {
    auto threads = computeStage(pipeline).threads;
    try {
        // A replacement body would bypass the instrumented node operations.
        if (first->rayPath == shader::MetalProgram::RayPath::software && stage.rayCounterBase()) {
            return false;
        }
        ShaderPack::report(stage.digest, threads, *first);
        auto& selected = ShaderPack::selected();
        if (wantsReconstruction(stage) && selected.size()) {
            static const auto profile =
                ShaderPack::reconstruction(std::getenv("MARTINI_SHADER_PACK"));
            auto candidate = profile.replace(stage.digest, threads, *first);
            if (candidate) {
                compile(device, pipeline, events, frame, archive, candidate);
                reconstruction = state;
                std::fprintf(stderr, "Leonida: prepared temporal reconstruction body=%s\n",
                             profile.sourceHash(stage.digest).c_str());
            }
            // Also compile the translation for dispatches with unrecognized inputs.
            return false;
        }
        auto native = selected.replace(stage.digest, threads, *first);
        if (!native) {
            return false;
        }
        auto body = selected.sourceHash(stage.digest);
        compile(device, pipeline, events, frame, archive, native);
        bool verify = std::string_view(std::getenv("MARTINI_VERIFY_SHADER_PACK") ?: "") == "1";
        if (verify) {
            samples = std::make_unique<PackSamples>();
            packCandidate = state;
        }
        std::fprintf(stderr, "shader pack: %s=%s body=%s\n", verify ? "checking" : "applied",
                     stage.hash.c_str(), body.c_str());
        return !verify;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "shader pack: compile failed=%s, using translation: %.240s\n",
                     stage.hash.c_str(), e.what());
        return false;
    }
}
void ComputePipeline::compile(id<MTLDevice> device, const Pipeline& pipeline, Events* events,
                              uint64_t frame, const PipelineArchive* archive,
                              const MetalShader& program) {
    auto& cs = computeStage(pipeline);
    translated = program;
    auto bytes = shader::Bytes(reinterpret_cast<const uint8_t*>(program->source.data()),
                               program->source.size());
    auto label =
        [NSString stringWithFormat:@"compute-%016llx-%s-%s", (unsigned long long)device.registryID,
                                   programKey(cs.code).c_str(), programKey(bytes).c_str()];
    if ([NSUserDefaults.standardUserDefaults boolForKey:crashMarker(label)]) {
        throw Error("known Metal compiler crash on this OS build");
    }
    id<MTLLibrary> library = nil;
    {
        Interval timer(events, Stage::shader, frame);
        library = loadLibrary(device, program->source);
    }
    Interval timer(events, Stage::pipeline, frame);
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
    samplers = staticSamplers(device, *program);
    group = MTLSizeMake(t[0], t[1], t[2]);
}
// Disabled blending must not alter a shared pixel shader's output layout.
static constexpr bool secondSource(const uint32_t* blend) {
    if (!blend[0]) {
        return false;
    }
    for (auto index : {2, 3, 5, 6}) {
        if (blend[index] >= 16 && blend[index] <= 19) {
            return true;
        }
    }
    return false;
}
// Stream PSOs use the raw D3D12 enum. The glass pass transmits the
// background through source 1 using destination factors 16 and 18.
static_assert(factor(7, false) == MTLBlendFactorDestinationAlpha &&
              factor(8, false) == MTLBlendFactorOneMinusDestinationAlpha &&
              factor(9, false) == MTLBlendFactorDestinationColor &&
              factor(10, false) == MTLBlendFactorOneMinusDestinationColor);
static_assert(factor(14, false) == MTLBlendFactorBlendColor &&
              factor(15, false) == MTLBlendFactorOneMinusBlendColor &&
              factor(14, true) == MTLBlendFactorBlendAlpha &&
              factor(15, true) == MTLBlendFactorOneMinusBlendAlpha);
static_assert(factor(16, false) == MTLBlendFactorSource1Color &&
              factor(17, false) == MTLBlendFactorOneMinusSource1Color &&
              factor(18, true) == MTLBlendFactorSource1Alpha &&
              factor(19, true) == MTLBlendFactorOneMinusSource1Alpha);
static_assert(factor(20, false) == MTLBlendFactorBlendAlpha &&
              factor(21, false) == MTLBlendFactorOneMinusBlendAlpha);
static_assert([] {
    for (auto index : {2, 3, 5, 6}) {
        for (uint32_t value = 14; value <= 21; ++value) {
            uint32_t blend[10] = {1, 0, 2, 1, 1, 2, 1, 1, 4, 15};
            blend[index] = value;
            if (secondSource(blend) != (value >= 16 && value <= 19)) {
                return false;
            }
            blend[0] = 0;
            if (secondSource(blend)) {
                return false;
            }
        }
    }
    return true;
}());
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
    mutable id<MTLLibrary> library = nil;
    mutable std::once_flag fragmentOnce;
    MetalShader pixel;
    bool dual = false;
    std::vector<id<MTLSamplerState>> samplers;
    unsigned meshThreads = 0;

    RasterStage(id<MTLDevice> device, const shader::Program& stage, const MetalShader& translation,
                bool dualSource = false)
        : program(*translation) {
        bool mesh = stage.stage == shader::Program::ms;
        if (mesh) {
            meshThreads = stage.mesh.threads;
        }
        if (stage.stage == shader::Program::ps) {
            pixel = translation;
            dual = dualSource;
        }
        // gfx.rs::mesh_pipeline: even a depth-only Metal mesh pass requires
        // a fragment function. Keep the empty entry in the mesh library so
        // a variant with a real pixel shader can still bind its own library.
        if (mesh) {
            program.source += "\nfragment void guest_fragment() {}\n";
        }
        if (!pixel) {
            library = loadLibrary(device, program.source);
        }
        std::string{}.swap(program.source);
        std::string{}.swap(program.referenceSource);
        samplers = staticSamplers(device, program);
    }
    // Select the actual export types first. The ordinary float library is
    // never consumed by a pipeline whose output needs an integer variant.
    id<MTLLibrary> fragmentLibrary(id<MTLDevice> device) const {
        std::call_once(fragmentOnce, [&] {
            // Verification never substitutes the experimental program for
            // the guest draw, even when the comparison cannot be encoded.
            const auto& live =
                pixel->referenceSource.empty() ? pixel->source : pixel->referenceSource;
            if (dual) {
                auto source = live;
                dualSourceOutputs(source);
                library = loadLibrary(device, source);
            } else {
                library = loadLibrary(device, live);
            }
        });
        return library;
    }
};
bool defaultDeviceSupportsMesh() {
    return supportsMeshShaders(MTLCreateSystemDefaultDevice());
}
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
    // Unsupported devices may crash in Metal's mesh compiler instead of returning an error.
    if (!supportsMeshShaders(device)) {
        throw Error("mesh shaders require Metal 3");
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
static std::optional<MaterialTextures> materialLayout(const ShaderRef& pixel,
                                                      const shader::MetalProgram& program) {
    static const bool follow = std::string_view(std::getenv("MARTINI_MATERIAL_HEAP") ?: "1") == "1";
    if (!follow || !pixel || program.heapTextures.empty()) {
        return {};
    }
    auto layout = MaterialTextures::match(pixel->digest);
    return layout && layout->matchesBuffers(program) ? layout : std::nullopt;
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
    // A compiler crash in a reduced PSO must not blacklist the original
    // shader on this device. Verification uses the original for live draws.
    if (pixel_ && pixel_->reducedPixelFlow()) {
        stageKey_ += "-reduced-ps";
    }
    if (!linkMesh(device, pipeline, stages_, meshPasses_, linkedPixel_)) {
        translateRaster(device, pipeline, stages_);
    }
    materials_ = materialLayout(pixel_, stage(true));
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
    return std::span(states_.at(key).passes).subspan(1);
}
const RenderPipeline::Comparison* RenderPipeline::comparison(const RenderVariant& key) const {
    std::shared_lock lock(statesLock_);
    return states_.at(key).comparison.get();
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
    static const bool trace = std::getenv("MARTINI_TRACE_PIPES") != nullptr;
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
void RenderPipeline::compileRaster(States& states, id<MTLDevice> device,
                                   MTLRenderPipelineDescriptor* d, const RasterStage* pixel,
                                   const PipelineArchive* archive) const {
    auto compile = [device, d](MTLPipelineOption options, NSError* __autoreleasing* error) {
        return [device newRenderPipelineStateWithDescriptor:d
                                                    options:options
                                                 reflection:nil
                                                      error:error];
    };
    bool paired = pixel && pixel->pixel && !pixel->pixel->referenceSource.empty();
    states.passes.push_back(cachedPipeline(d, paired ? nullptr : archive, compile));
    if (!paired || pixel->dual) {
        return;
    }
    // Same integer exports, vertex function and fixed state. Keep
    // diagnostic PSOs out of the game's persistent binary archives.
    try {
        auto alternate = loadLibrary(device, pixel->pixel->source);
        d.fragmentFunction = [alternate newFunctionWithName:@"guest_fragment"];
        if (!d.fragmentFunction) {
            throw Error("missing candidate fragment function");
        }
        d.label = [d.label stringByAppendingString:@"-candidate"];
        states.comparison =
            std::make_unique<Comparison>(cachedPipeline(d, nullptr, compile), pixel_->hash);
    } catch (const Error& e) {
        std::fprintf(stderr, "MRTVERIFY ps=%s status=compile_error reason=%s\n",
                     pixel_->hash.c_str(), e.what());
    }
}
id<MTLRenderPipelineState> RenderPipeline::variant(id<MTLDevice> device,
                                                   const GraphicsSettings& settings,
                                                   const RenderVariant& variant, Events* events,
                                                   uint64_t frame, const PipelineArchive* archive) {
    {
        std::shared_lock lock(statesLock_);
        if (auto it = states_.find(variant); it != states_.end()) {
            return it->second.passes.front();
        }
    }
    Interval timer(events, Stage::pipeline, frame);
    checkRasterTargets(settings, variant);
    tracePipeline(stageKey_, settings, variant,
                  stage(false).globalMemory || stage(true).globalMemory);
    States states;
    auto& passes = states.passes;
    auto pixel = fragment(device, settings, variant);
    auto library = pixel ? pixel->fragmentLibrary(device) : nil;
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
        compileRaster(states, device, d, pixel.get(), archive);
    }
    std::unique_lock lock(statesLock_);
    return states_.emplace(variant, std::move(states)).first->second.passes.front();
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
    // Only a supplied D3D rasterizer record has DepthClipEnable. A missing
    // record has zero fill mode and uses the default clip state.
    [enc setDepthClipMode:guessed_ || !p[0] || p[6] ? MTLDepthClipModeClip : MTLDepthClipModeClamp];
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
        if (cached && (variant.state || variant.compute)) {
            shaderStats().hit();
        }
        if (variant.state && !std::exchange(variant.counted, true)) {
            shaderStats().countSolid(program->settings, boundColors(key),
                                     std::ranges::any_of(key.colors, integerFormat), cached);
        }
        return {variant.compute, render, variant.state};
    }
};
namespace {
// Persist inputs, not guest pointers or compiler output. Rebuild the exact PSOs
// (including render-target formats) on this device before entering the title.
struct PlanWriter {
    std::string bytes;
    void field(const auto& item) {
        static_assert(std::is_trivially_copyable_v<std::remove_cvref_t<decltype(item)>>);
        bytes.append(reinterpret_cast<const char*>(&item), sizeof(item));
    }
    void fields(const auto&... items) {
        (field(items), ...);
    }
    void list(const auto& items, uint32_t limit, auto visit) {
        if (items.size() > limit) {
            throw Error("oversized pipeline plan field");
        }
        field(uint32_t(items.size()));
        for (auto& item : items) {
            visit(item);
        }
    }
    void stage(const ShaderRef& part) {
        fields(part->stage, part->digest);
    }
};
struct PlanReader {
    std::string_view bytes;
    ShaderCache& cache;
    void field(auto& item) {
        if (bytes.size() < sizeof(item)) {
            throw Error("truncated pipeline plan");
        }
        std::memcpy(&item, bytes.data(), sizeof(item));
        bytes.remove_prefix(sizeof(item));
    }
    void fields(auto&... items) {
        (field(items), ...);
    }
    void list(auto& items, uint32_t limit, auto visit) {
        uint32_t count;
        field(count);
        if (count > limit) {
            throw Error("invalid pipeline plan count");
        }
        items.resize(count);
        for (auto& item : items) {
            visit(item);
        }
    }
    void stage(ShaderRef& part) {
        ShaderStage kind;
        ShaderDigest digest;
        fields(kind, digest);
        if (kind > ShaderStage::compute) {
            throw Error("invalid pipeline plan stage");
        }
        std::string name;
        for (auto byte : std::span(digest).first<8>()) {
            std::format_to(std::back_inserter(name), "{:02x}", byte);
        }
        auto file = cache.files.directory / "containers" / name;
        auto data = RetainedShaders::read(file);
        part = cache.load({kind, {data.data(), data.size()}}, false);
        if (!part || part->digest != digest) {
            throw Error("missing or stale pipeline container: " + file.string());
        }
    }
};
template <class Codec, class Program> void description(Codec& io, Program& p) {
    uint8_t flags = p.compute | (p.hasGraphics << 1) | (p.guessed << 2);
    io.field(flags);
    if constexpr (std::is_same_v<Codec, PlanReader>) {
        p.compute = flags & 1;
        p.hasGraphics = flags & 2;
        p.guessed = flags & 4;
    }
    io.list(p.shaders, 8, [&](auto& part) { io.stage(part); });
    io.list(p.root, 1 << 20, [&](auto& byte) { io.field(byte); });
    auto& g = p.settings;
    // Stream PSOs copy whole dwords, including three padding bytes after each
    // byte-sized color write mask and two after the stencil masks. These bytes
    // vary between launches. Keep the v1 layout, but never key on padding.
    if constexpr (std::is_same_v<Codec, PlanWriter>) {
        auto blend = g.blend;
        for (size_t i = 11; i < blend.size(); i += 10) {
            blend[i] &= 0xff;
        }
        auto depth = g.depth;
        depth[4] &= 0xffff;
        // Shadow bias varies with the scene. The encoder reads the live
        // draw's values in RenderPipeline::bind, never the prepared job's.
        auto raster = g.raster;
        raster[3] = raster[4] = raster[5] = 0;
        io.fields(blend, raster, depth);
    } else {
        io.fields(g.blend, g.raster, g.depth);
    }
    io.fields(g.colors, g.colorCount, g.depthFormat, g.samples, g.quality, g.topology,
              g.sampleMask);
    io.list(g.inputs, 64, [&](auto& input) {
        io.list(input.name, 4096, [&](auto& byte) { io.field(byte); });
        io.fields(input.index, input.format, input.slot, input.offset, input.instance, input.step);
    });
}
std::string pipelineKey(const Pipeline& pipeline) {
    PlanWriter out;
    description(out, pipeline);
    return std::move(out.bytes);
}
template <class Codec, class Variant> void variantFields(Codec& io, Variant& key) {
    uint8_t flags = key.rectangle | (key.threadCounts << 1);
    io.fields(key.colors, key.depth, key.stencil, key.samples, flags);
    if constexpr (std::is_same_v<Codec, PlanReader>) {
        key.rectangle = flags & 1;
        key.threadCounts = flags & 2;
    }
}
} // namespace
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
    std::optional<unsigned> cap = positiveNumber("MARTINI_GRAPHICS_BUDGET_MS");
    unsigned workers, warmers, preparationWorkers, extra = 0, active = 0;
    unsigned aheadWorkers = positiveNumber("MARTINI_COMPUTE_AHEAD").value_or(0);
    size_t open = 0;
    bool behind = false;
    using ComputeKey = std::pair<ShaderDigest, std::vector<uint8_t>>;
    std::map<ComputeKey, std::weak_ptr<PipelineJob>> computing;
    std::map<ComputeKey, std::shared_ptr<PipelineJob>> ahead;
    bool strict = false;
    size_t missed = 0, retained = 0;
    bool collectionSaved = false;
    std::shared_ptr<std::atomic_size_t> collecting;
    std::unique_ptr<FILE, decltype(&std::fclose)> plan{nullptr, std::fclose};
    std::map<std::string, std::shared_ptr<PipelineJob>, std::less<>> prepared;
    void record(PipelineJob& job, const RenderVariant& key) {
        if (!plan) {
            return;
        }
        // Console pipeline placeholders have no stages to retain or replay.
        if (job.program->shaders.empty()) {
            ++refused;
            job.failure = "cannot record a pipeline without shaders";
            throw Error(job.failure);
        }
        ++missed;
        job.variants.try_emplace(key);
        auto files = archive.files();
        for (auto& part : job.program->shaders) {
            auto bytes = part->containerAgain();
            if (!files.keep(*bytes)) {
                throw Error("could not retain AOT pipeline input");
            }
        }
        PlanWriter out{pipelineKey(*job.program)};
        variantFields(out, key);
        uint32_t size = uint32_t(out.bytes.size());
        if (std::fwrite(&size, sizeof(size), 1, plan.get()) != 1 ||
            std::fwrite(out.bytes.data(), 1, size, plan.get()) != size || std::fflush(plan.get())) {
            throw Error("could not record AOT pipeline");
        }
        if (collecting) {
            ++retained;
            ++*collecting;
        }
        if (missed <= 5 || missed % 100 == 0) {
            std::fprintf(stderr, "Metal AOT miss %zu: %s\n", missed,
                         job.program->shaders.at(0)->hash.c_str());
        }
    }
    using Group = std::pair<std::shared_ptr<PipelineJob>, std::set<RenderVariant>>;
    bool nextRecord(std::string& bytes) {
        const auto start = ftello(plan.get());
        uint32_t size = 0;
        auto header = std::fread(&size, 1, sizeof(size), plan.get());
        if (!header && std::feof(plan.get()) && !std::ferror(plan.get())) {
            return false;
        }
        if (size > (2 << 20)) {
            throw Error("invalid AOT pipeline record");
        }
        bytes.resize(size);
        if (header != sizeof(size) || std::fread(bytes.data(), 1, size, plan.get()) != size) {
            // A terminated discovery run can leave a partial final append.
            // Full but invalid records and I/O errors must still fail closed.
            if (!std::feof(plan.get()) || std::ferror(plan.get()) || start < 0 ||
                ftruncate(fileno(plan.get()), start)) {
                throw Error("cannot recover AOT pipeline plan");
            }
            std::fprintf(stderr, "Metal AOT: ignored interrupted final record\n");
            return false;
        }
        return true;
    }
    auto readPlan(ShaderCache& shaders) {
        auto path = shaders.files.directory / pipelinePlanFile;
        plan.reset(std::fopen(path.c_str(), "a+b"));
        if (!plan || flock(fileno(plan.get()), LOCK_EX | LOCK_NB)) {
            throw Error("cannot open AOT pipeline plan for exclusive recording");
        }
        std::rewind(plan.get());
        std::map<PipelineJob*, Group> groups;
        std::string bytes;
        while (nextRecord(bytes)) {
            PlanReader reader{bytes, shaders};
            auto pipeline = std::make_shared<Pipeline>();
            description(reader, *pipeline);
            RenderVariant variant;
            variantFields(reader, variant);
            if (!reader.bytes.empty() || pipeline->settings.colorCount > 8) {
                throw Error("invalid AOT pipeline description");
            }
            // Older recorders could append an empty placeholder before crashing.
            if (pipeline->shaders.empty()) {
                std::fprintf(stderr, "Metal AOT: ignored shaderless pipeline record\n");
                continue;
            }
            // Debug depth is part of the key on live pipeline creation. Apply
            // the same override to the saved plan before matching those keys.
            pipeline->applyDepthOverride();
            auto job = planned(pipeline);
            auto& group = groups[job.get()];
            group.first = std::move(job);
            open += group.second.insert(variant).second;
        }
        return groups;
    }
    void beginCollection(const std::map<PipelineJob*, Group>& groups) {
        // Discovery only records unique variants. Reuse the normal strict-miss
        // placeholders so a resumed collection never re-appends a known key.
        for (auto& [_, group] : groups) {
            for (const auto& key : group.second) {
                group.first->variants.try_emplace(key);
            }
        }
        collecting->store(open);
        std::fprintf(stderr, "Metal AOT collecting: %zu known variants\n", open);
        open = 0;
        strict = true;
    }
    void prepare(ShaderCache& shaders, std::atomic_size_t& remaining, std::atomic_size_t& total);
    std::shared_ptr<PipelineJob> planned(const std::shared_ptr<const Pipeline>& pipeline) {
        auto& job = prepared[pipelineKey(*pipeline)];
        if (!job) {
            job = std::make_shared<PipelineJob>(pipeline);
        }
        return job;
    }
    std::shared_ptr<PipelineJob> lookup(const std::shared_ptr<const Pipeline>& pipeline) {
        if (strict) {
            return planned(pipeline);
        }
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
        // AOT runs before guest entry. Translation and cache reads can use all
        // CPU tiers while Metal schedules its own compiler tasks.
        const unsigned cpus = std::max(1u, std::thread::hardware_concurrency());
        const unsigned requested = positiveNumber("MARTINI_PREWARM_WORKERS").value_or(0);
        preparationWorkers = requested ? std::min(requested, cpus) : cpus;
        // During play leave room for rendering and limit outstanding compiles.
        const unsigned compilers =
            std::max(1u, unsigned(device.maximumConcurrentCompilationTaskCount));
        workers = std::min(std::max(2u, cpus) - 1, compilers);
        aheadWorkers = std::min(aheadWorkers, workers);
        warmers = requested ? std::max(preparationWorkers, aheadWorkers) : workers;
        archive.open(device);
        if (diagnostic) {
            std::fprintf(stderr, "Metal prewarm workers=%u compilers=%zu\n", warmers,
                         size_t(device.maximumConcurrentCompilationTaskCount));
        }
    }
    bool previouslyBound(const Pipeline& pipeline, bool priority) {
        bool known = priority;
        for (auto& part : pipeline.shaders) {
            if (priority || archive.known(*part)) {
                part->wanted.store(true, std::memory_order_relaxed);
                known = true;
            }
        }
        return known;
    }
    void trackBudget(const PipelineJob& job, const RenderVariant& key, uint64_t frame) {
        if (!job.ready(key) && pastFrame == frame && !budget.left(frame, now()).count()) {
            past = true;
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
                if (it->variant) {
                    --open;
                }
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
    void compile(const Request& request, const PipelineArchive* builder = nullptr);
    void buildGroup(const Group& group, const PipelineArchive& builder,
                    std::atomic_size_t& remaining) {
        const auto& [job, keys] = group;
        for (const auto& key : keys) {
            {
                std::scoped_lock check(lock);
                if (stopped) {
                    return;
                }
            }
            @autoreleasepool {
                buildVariant(job, key, builder, remaining);
            }
        }
    }
    void buildVariant(const std::shared_ptr<PipelineJob>& job, const RenderVariant& key,
                      const PipelineArchive& builder, std::atomic_size_t& remaining) {
        static const bool trace = archiveFlag("MARTINI_TRACE_ARCHIVE");
        auto start = now();
        const auto& id = job->program->shaders.front()->hash;
        if (trace) {
            std::fprintf(stderr, "Metal AOT begin %s job=%p\n", id.c_str(), job.get());
        }
        compile({job, key, 0}, &builder);
        if (trace) {
            std::fprintf(stderr, "Metal AOT done %s job=%p elapsed_ms=%.1f\n", id.c_str(),
                         job.get(), double(now() - start) / 1e6);
        }
        builder.checkpoint();
        const auto left = remaining.fetch_sub(1, std::memory_order_relaxed) - 1;
        if (left % 16 == 0) {
            std::fprintf(stderr, "Metal AOT progress: %zu remaining\n", left);
        }
    }
    CompiledWork acquire(std::shared_ptr<PipelineJob> job, uint64_t frame, const RenderVariant& key,
                         std::unique_lock<std::mutex>* lookupLock);
};
void PipelineCompiler::Pool::prepare(ShaderCache& shaders, std::atomic_size_t& remaining,
                                     std::atomic_size_t& total) {
    auto start = now();
    if (shaders.files.directory.empty()) {
        throw Error("AOT requires a writable Metal cache");
    }
    auto groups = readPlan(shaders);
    if (collecting) {
        beginCollection(groups);
        return;
    }
    const size_t count = std::min<size_t>(preparationWorkers, groups.size());
    std::fprintf(stderr, "Metal AOT preparing %zu variants (workers=%zu, Metal limit=%zu)\n", open,
                 count, size_t(device.maximumConcurrentCompilationTaskCount));
    std::vector<std::jthread> builders;
    total = open;
    remaining = open;
    PreparedLibraries libraries(device, shaders.files.directory);
    auto* cache = libraries.prefix.empty() ? nullptr : &libraries;
    auto nextGroup = groups.begin();
    for (size_t i = 0; i < count; ++i) {
        builders.emplace_back([&] {
            preparingLibraries = cache;
            auto builder = archive.builder();
            for (;;) {
                std::unique_lock guard(lock);
                if (stopped || nextGroup == groups.end()) {
                    return;
                }
                const auto& group = (nextGroup++)->second;
                guard.unlock();
                buildGroup(group, builder, remaining);
            }
        });
    }
    builders.clear();
    archive.finishPreparation();
    std::fprintf(stderr, "Metal AOT libraries: hits=%zu compiled=%zu saved=%zu\n",
                 libraries.hits.load(), libraries.builds.load(), libraries.saved.load());
    strict = true;
    std::fprintf(stderr, "Metal AOT ready: built=%zu refused=%zu elapsed_ms=%.1f\n",
                 completed - refused, refused, double(now() - start) / 1e6);
}
void PipelineCompiler::prepare(ShaderCache& shaders, std::atomic_size_t& remaining,
                               std::atomic_size_t& total,
                               std::shared_ptr<std::atomic_size_t> collecting) {
    auto pool = current();
    pool->collecting = std::move(collecting);
    pool->prepare(shaders, remaining, total);
}
bool PipelineCompiler::ready() {
    auto pool = current();
    if (!pool || !pool->strict) {
        return true;
    }
    std::scoped_lock guard(pool->lock);
    if (pool->collecting) {
        std::fprintf(stderr, "Metal AOT collected: %zu variants (%zu new)\n",
                     pool->collecting->load(), pool->missed);
        return !pool->refused && pool->collecting->load() && pool->retained == pool->missed &&
               pool->collectionSaved;
    }
    std::fprintf(stderr, "Metal AOT playback: misses=%zu refused=%zu\n", pool->missed,
                 pool->refused);
    return !pool->missed && !pool->refused;
}
void PipelineCompiler::Pool::compile(const Request& request, const PipelineArchive* builder) {
    const auto* cache = builder ? builder : &archive;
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
                device, program, events.get(), frame, cache, request.variant->threadCounts);
        } else {
            if (!render) {
                render = std::make_shared<RenderPipeline>(device, program, events.get(), frame);
            }
            variant.state = render->variant(device, program.settings, *request.variant,
                                            events.get(), frame, cache);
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
    static const bool computeWait = on("MARTINI_COMPUTE_COMPILE_OFFLOCK");
    static const bool renderWait = on("MARTINI_RENDER_COMPILE_OFFLOCK");
    return compute ? computeWait : renderWait;
}
} // namespace
CompiledWork PipelineCompiler::Pool::acquire(std::shared_ptr<PipelineJob> job, uint64_t frame,
                                             const RenderVariant& key,
                                             std::unique_lock<std::mutex>* lookupLock) {
    std::unique_lock guard(lock);
    if (job->ready(key)) {
        return job->result(key, true);
    }
    if (strict) {
        record(*job, key);
        return {};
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
    trackBudget(*job, key, frame);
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
        if (auto pool = current(); pool && !pool->strict) {
            pool->archive.bound(pipeline);
        }
    }
}
void PipelineCompiler::prewarm(std::shared_ptr<PipelineJob>& job,
                               const std::shared_ptr<const Pipeline>& pipeline, uint64_t frame,
                               bool priority) {
    static const auto disabled = std::getenv("MARTINI_NO_SHADER_PREWARM");
    if (disabled && *disabled && std::string_view(disabled) != "0") {
        return;
    }
    auto handle = current();
    if (!handle) {
        return;
    }
    auto& pool = *handle;
    if (pool.strict) {
        return;
    }
    bool previous = pool.previouslyBound(*pipeline, priority);
    std::scoped_lock guard(pool.lock);
    if (pool.stopped || job) {
        return;
    }
    job = pool.lookup(pipeline);
    if (job->scheduled || !job->variants.empty()) {
        return;
    }
    job->scheduled = true;
    if (previous && pipeline->compute && pool.aheadWorkers) {
        ++pool.open;
        pool.previous.push_back({job, RenderVariant{}, frame});
    } else {
        (previous ? pool.previous : pool.registered).push_back({job, std::nullopt, frame});
    }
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
    if (pipeline->firstBind.exchange(false, std::memory_order_relaxed) && !handle->strict) {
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
        if (archiveFlag("MARTINI_TRACE_WARM_FAILS")) {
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
        {
            std::scoped_lock guard(pool->lock);
            if (pool->collecting && pool->plan) {
                // Host::stopThreads closes the plan before ready() is checked.
                auto* file = pool->plan.get();
                pool->collectionSaved =
                    !std::ferror(file) && !std::fflush(file) && !fsync(fileno(file));
            }
            pool->plan.reset();
        }
        pool->archive.finish();
    }
}
} // namespace martini::xbox
