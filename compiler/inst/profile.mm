#include "live.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <map>
#include <memory>
#include <mutex>
#include <objc/runtime.h>
#include <string>
#include <string_view>
#include <time.h>
#include <utility>
#include <vector>

namespace {
struct Key {
    std::string shader, route;
    std::array<NSUInteger, 3> groups, threads;
    auto operator<=>(const Key &) const = default;
};

struct Totals {
    uint64_t dispatches = 0, timings = 0;
    double gpu_ns = 0;
    bool eligible = false;
    uint64_t batches = 0;
    double peak_ns = 0;
};

struct Row {
    const Key *key;
    Totals totals;
};

unsigned setting(const char *name) {
    const char *value = getenv(name);
    if (!value)
        return 0;
    unsigned number{};
    auto end = value + strlen(value);
    auto parsed = std::from_chars(value, end, number);
    return parsed.ec == std::errc{} && parsed.ptr == end ? number : 0;
}

// Look up borrowed strings without allocating. Only a new decision owns copies.
using DecisionKey = std::array<std::string, 4>;
struct DecisionOrder {
    using is_transparent = void;
    bool operator()(const auto &a, const auto &b) const {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
    }
};

struct Decisions {
    struct Count {
        uint64_t total = 0;
        bool changed = false;
    };
    NSString *path = nil;
    dispatch_queue_t writer = dispatch_queue_create("martini.decisions", DISPATCH_QUEUE_SERIAL);
    std::mutex mutex;
    std::map<DecisionKey, Count, DecisionOrder> entries;
    bool dirty = false, scheduled = false;
    bool retrying = false; // Writer only.

    // Called with mutex held. A flush can run before the pending timer fires.
    void changed() {
        dirty = true;
        if (scheduled)
            return;
        scheduled = true;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), writer, ^{
          snapshot(true);
        });
    }

    using Rows = std::vector<std::pair<const DecisionKey *, Count>>;
    bool write(const Rows &rows) {
        std::string tsv = "stage\tshader\troute\treason\tcount\n";
        for (const auto &[key, count] : rows) {
            for (const auto &field : *key) {
                for (char c : field) {
                    if (c == '\t')
                        tsv += "\\t";
                    else if (c == '\n')
                        tsv += "\\n";
                    else if (c == '\r')
                        tsv += "\\r";
                    else if (c == '\\')
                        tsv += "\\\\";
                    else
                        tsv += c;
                }
                tsv += '\t';
            }
            tsv += std::to_string(count.total);
            tsv += '\n';
        }
        @autoreleasepool {
            NSError *error = nil;
            NSData *data = [NSData dataWithBytes:tsv.data() length:tsv.size()];
            if ([data writeToFile:path options:NSDataWritingAtomic error:&error])
                return true;
            if (!retrying)
                fprintf(stderr, "martini: cannot write %s: %s; reporting decisions to stderr and retrying\n",
                        path.UTF8String, error.localizedDescription.UTF8String ?: "I/O error");
            return false;
        }
    }

    void snapshot(bool periodic) {
        // Keys are immutable and never erased, even while the writer is doing I/O.
        Rows rows;
        {
            std::lock_guard lock(mutex);
            if (periodic)
                scheduled = false;
            if (!dirty)
                return;
            dirty = false;
            rows.reserve(entries.size());
            for (auto &[key, count] : entries) {
                if (path || count.changed)
                    rows.emplace_back(&key, count);
                count.changed = false;
            }
        }
        if (path) {
            if (write(rows)) {
                retrying = false;
                return;
            }
            // Retry even if no more decisions arrive. Only log changed counts on subsequent failures.
            std::lock_guard lock(mutex);
            changed();
        }
        for (const auto &[key, count] : rows) {
            if (retrying && !count.changed)
                continue;
            const auto &[stage, shader, route, reason] = *key;
            fprintf(stderr, "martini: decision stage=%s shader=%s route=%s reason=%s count=%llu\n",
                    stage.c_str(), shader.c_str(), route.c_str(), reason.c_str(), count.total);
        }
        retrying = path != nil;
    }

    void flush() {
        dispatch_sync(writer, ^{
          snapshot(false);
        });
    }
};

Decisions *decisions() {
    static Decisions *const instance = []() -> Decisions * {
        if (setting("MARTINI_AGGRESSIVE") != 1)
            return nullptr;
        auto *state = new Decisions;
        const char *path = std::getenv("MARTINI_PROFILE");
        if (path && *path) {
            state->path = [@(path) stringByAppendingString:@".decisions.tsv"];
            if (!state->path)
                fprintf(stderr, "martini: invalid MARTINI_PROFILE; reporting decisions to stderr\n");
        }
        std::atexit([] { decisions()->flush(); });
        return state;
    }();
    return instance;
}

struct Profile {
    NSString *path;
    FILE *frames = nullptr, *commands = nullptr, *cpu = nullptr;
    uint64_t dispatches = 0, native = 0;
    unsigned warmup = setting("MARTINI_WARMUP");
    const bool frameOnly = setting("MARTINI_FRAME_ONLY") == 1;
    const unsigned period = setting("MARTINI_SAMPLE_EVERY");
    const std::string filter = getenv("MARTINI_SHADER") ?: "";
    dispatch_queue_t writer = dispatch_queue_create("martini.profile", DISPATCH_QUEUE_SERIAL);
    std::mutex mutex;
    std::map<Key, Totals> entries;
    bool dirty = false, scheduled = false;

    // Called with mutex held. Coalesce updates, including late GPU completions.
    void changed() {
        dirty = true;
        if (scheduled) {
            return;
        }
        scheduled = true;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), writer, ^{
          snapshot(true);
        });
    }

    // Only the serial writer publishes snapshots. Never hold the update lock during I/O.
    void snapshot(bool periodic) {
        std::vector<Row> rows;
        {
            std::lock_guard lock(mutex);
            if (periodic) {
                scheduled = false;
            }
            if (!dirty) {
                return;
            }
            dirty = false;
            rows.reserve(entries.size());
            for (const auto &[key, totals] : entries) {
                rows.push_back({&key, totals});
            }
        }
        // Preserve map key order for ties.
        std::stable_sort(rows.begin(), rows.end(),
                         [](const Row &a, const Row &b) { return a.totals.gpu_ns > b.totals.gpu_ns; });
        @autoreleasepool {
            NSMutableString *tsv = [NSMutableString
                stringWithString:
                    @"shader\troute\tgroups\tthreads\tdispatches\ttimings\tgpu_ns\tbatches\tpeak_ns\n"];
            for (const auto &[key, totals] : rows) {
                const auto &[shader, route, g, t] = *key;
                [tsv appendFormat:@"%s\t%s\t%lux%lux%lu\t%lux%lux%lu\t%llu\t%llu\t%.0f\t%llu\t%.0f\n",
                                  shader.c_str(), route.c_str(), g[0], g[1], g[2], t[0], t[1], t[2],
                                  totals.dispatches, totals.timings, totals.gpu_ns, totals.batches,
                                  totals.peak_ns];
            }
            if (![tsv writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil]) {
                std::lock_guard lock(mutex);
                dirty = true;
            }
        }
    }
};

Profile *profile() {
    // Never destroy the map or erase nodes: completion handlers retain raw pointers to totals.
    static Profile *const instance = []() -> Profile * {
        const char *path = std::getenv("MARTINI_PROFILE");
        if (!path || !*path) {
            return nullptr;
        }
        auto *state = new Profile;
        state->path = [[NSString alloc] initWithUTF8String:path];
        auto file = [state->path stringByAppendingString:@".frames.tsv"];
        state->frames = fopen(file.fileSystemRepresentation, "w");
        if (state->frames) {
            fputs("frame\tpresented_ns\tcompleted_gpu_"
                  "ns\terrors\tdispatches\tnative\toutput\tdrawable\tmeasured\n",
                  state->frames);
            fflush(state->frames);
        } else {
            perror("martini: frame profile");
        }
        if (setting("MARTINI_TIMELINE")) {
            auto timeline = [state->path stringByAppendingString:@".commands.tsv"];
            state->commands = fopen(timeline.fileSystemRepresentation, "w");
            if (state->commands) {
                fputs("kind\tentry_ns\tcommit_ns\tstart_ns\tend_ns\n", state->commands);
                fflush(state->commands);
            } else {
                perror("martini: command timeline");
            }
        }
        if (setting("MARTINI_CPU")) {
            auto file = [state->path stringByAppendingString:@".cpu.tsv"];
            state->cpu = fopen(file.fileSystemRepresentation, "w");
            if (state->cpu) {
                fputs("entry_ns\tcommit_"
                      "ns\tdirect\tindirect\trender\tpasses\tbarriers\tcopies\trays\tother\tthread_ns\n",
                      state->cpu);
                fflush(state->cpu);
            } else {
                perror("martini: submission profile");
            }
        }
        std::atexit(martini_flush);
        return state;
    }();
    return instance;
}
} // namespace

extern "C" bool martini_aggressive(void) { return decisions() != nullptr; }

extern "C" void martini_decision(const char *stage, const char *shader, const char *route, const char *reason,
                                 uint64_t count) {
    auto *state = decisions();
    if (!state || !count)
        return;
    stage = stage ?: "unknown";
    shader = shader && *shader ? shader : "unattributed";
    route = route ?: "winmac";
    reason = reason ?: "unspecified";
    std::array<std::string_view, 4> key{stage, shader, route, reason};
    bool first;
    {
        std::lock_guard lock(state->mutex);
        auto &entries = state->entries;
        auto it = entries.lower_bound(key);
        first = it == entries.end() || entries.key_comp()(key, it->first);
        if (first)
            it = entries.emplace_hint(it, DecisionKey{stage, shader, route, reason}, Decisions::Count{});
        it->second.total += count;
        it->second.changed = true;
        state->changed();
    }
    if (first && key[2] == "winmac")
        fprintf(stderr, "martini: rejected stage=%s shader=%s route=%s reason=%s count=%llu\n", stage, shader,
                route, reason, count);
}

void *martini_use(const char *shader, const char *route, MTLSize groups, MTLSize threads, uint64_t count) {
    auto *state = profile();
    if (!state || !shader || !route || !count) {
        return nullptr;
    }
    std::lock_guard lock(state->mutex);
    state->dispatches += count;
    if (std::string_view(route) == "martini")
        state->native += count;
    if (state->warmup || state->frameOnly)
        return nullptr;
    Key key{shader,
            route,
            {groups.width, groups.height, groups.depth},
            {threads.width, threads.height, threads.depth}};
    auto [entry, inserted] = state->entries.try_emplace(std::move(key));
    auto &totals = entry->second;
    if (inserted)
        totals.eligible = entry->first.shader.starts_with(state->filter);
    totals.dispatches += count;
    ++totals.batches;
    state->changed();
    return &totals;
}

void martini_timing(void *token, double nanoseconds) {
    if (!token || !std::isfinite(nanoseconds) || nanoseconds <= 0) {
        return;
    }
    auto *state = profile();
    std::lock_guard lock(state->mutex);
    auto &totals = *static_cast<Totals *>(token);
    ++totals.timings;
    totals.gpu_ns += nanoseconds;
    totals.peak_ns = std::max(totals.peak_ns, nanoseconds);
    state->changed();
}

void martini_flush() {
    if (auto *state = decisions())
        state->flush();
    if (auto *state = profile()) {
        dispatch_sync(state->writer, ^{
          state->snapshot(false);
          if (state->commands)
              fflush(state->commands);
          if (state->cpu)
              fflush(state->cpu);
        });
    }
}

uint64_t martini_start_cpu() {
    auto *state = profile();
    return state && state->cpu ? clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) : 0;
}

void martini_encode_cpu(uint64_t entry, uint64_t commit, uint64_t threadStart, const MartiniCPU *cpu) {
    auto *state = profile();
    if (!state || !state->cpu || !cpu || commit <= entry)
        return;
    auto threadTime = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - threadStart;
    auto row = *cpu;
    dispatch_async(state->writer, ^{
      fprintf(state->cpu, "%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n", entry, commit,
              row.direct, row.indirect, row.render, row.passes, row.barriers, row.copies, row.rays, row.other,
              threadTime);
    });
}

void martini_interval(const char *kind, uint64_t entry, uint64_t commit, double start, double end) {
    auto *state = profile();
    if (!state || !state->commands || !kind || !commit || entry > commit || !(start > 0) || !(end > start) ||
        !std::isfinite(end))
        return;
    // The bridge passes string literals. Never block its feedback thread on I/O.
    dispatch_async(state->writer, ^{
      fprintf(state->commands, "%s\t%llu\t%llu\t%.0f\t%.0f\n", kind, entry, commit, start * 1e9, end * 1e9);
    });
}

void martini_present(id<MTLDrawable> drawable, uint64_t frame, uint64_t gpuNs, uint64_t errors,
                     NSUInteger width, NSUInteger height, NSUInteger drawableWidth,
                     NSUInteger drawableHeight) {
    auto *state = profile();
    if (!state || !drawable)
        return;
    std::lock_guard lock(state->mutex);
    auto count = std::exchange(state->dispatches, 0ull);
    auto native = std::exchange(state->native, 0ull);
    bool measured = !state->warmup;
    // Benchmark opt-in: the menus have only a handful of compute dispatches.
    if (!measured && count >= 512)
        --state->warmup;
    if (!state->frames)
        return;
    [drawable addPresentedHandler:^(id<MTLDrawable> done) {
      double time = done.presentedTime;
      dispatch_async(state->writer, ^{
        fprintf(state->frames, "%llu\t%.0f\t%llu\t%llu\t%llu\t%llu\t%lux%lu\t%lux%lu\t%d\n", frame,
                time * 1e9, gpuNs, errors, count, native, width, height, drawableWidth, drawableHeight,
                measured);
        if (state->commands)
            fflush(state->commands);
        if (state->cpu)
            fflush(state->cpu);
        fflush(state->frames);
      });
    }];
}

#if __has_include(<Metal/MTL4Compiler.h>)
namespace {
struct API_AVAILABLE(macos(26.0)) CounterPool {
    struct Slot {
        id<MTLDevice> device;
        id<MTL4CounterHeap> heap;
        uint64_t frequency;
        Slot *next;
        std::array<void *, 64> tokens;
        size_t used;

        bool prepare(id<MTLDevice> target) {
            if (device != target) {
                heap = nil;
                device = target;
                frequency = [device queryTimestampFrequency];
            }
            if (!frequency)
                return false;
            if (!heap) {
                auto descriptor = [MTL4CounterHeapDescriptor new];
                descriptor.type = MTL4CounterHeapTypeTimestamp;
                descriptor.count = 2 * tokens.size();
                heap = [device newCounterHeapWithDescriptor:descriptor error:nullptr];
            }
            used = 0;
            if (heap)
                [heap invalidateCounterRange:NSMakeRange(0, 2 * tokens.size())];
            return heap != nil;
        }
    };

    std::mutex mutex;
    std::array<Slot, 64> slots{};
    size_t used = 0;
    Slot *idle = nullptr;

    // Only the free list is shared. Keep Metal calls outside the lock.
    auto acquire() {
        auto recycle = [this](Slot *slot) {
            std::lock_guard lock(mutex);
            slot->next = idle;
            idle = slot;
        };
        std::lock_guard lock(mutex);
        Slot *slot = idle;
        if (slot)
            idle = slot->next;
        else if (used < slots.size())
            slot = &slots[used++];
        return std::unique_ptr<Slot, decltype(recycle)>(slot, recycle);
    }
};
} // namespace

void martini_measure4(id<MTLDevice> device, id<MTL4ComputeCommandEncoder> encoder, void *token,
                      NSMutableArray<void (^)(int)> *__strong *completions, void (^encode)(void)) {
    // Submission is serialized. Randomize the phase to avoid always measuring the
    // same passes in the repeating command stream. No counters on ordinary runs.
    auto *state = token ? profile() : nullptr;
    static thread_local uint32_t random = 0x93d765ab;
    if (!state || !state->period || !static_cast<Totals *>(token)->eligible) {
        encode();
        return;
    }
    random ^= random << 13;
    random ^= random >> 17;
    random ^= random << 5;
    if (random % state->period || !completions || !device || !encoder) {
        encode();
        return;
    }
    // The bridge creates a fresh completion list at each command-buffer
    // boundary, including mid-stream flushes. Lease one heap per list.
    static auto *const pool = new CounterPool;
    static char key;
    NSValue *active = *completions ? objc_getAssociatedObject(*completions, &key) : nil;
    auto *slot = static_cast<CounterPool::Slot *>(active.pointerValue);
    if (!slot) {
        __block auto pending = pool->acquire();
        if (!pending || !pending->prepare(device)) {
            encode();
            return;
        }
        slot = pending.get();
        if (!*completions)
            *completions = [NSMutableArray new];
        objc_setAssociatedObject(*completions, &key, [NSValue valueWithPointer:slot],
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        // The block owns the lease even if the submission is abandoned.
        [*completions addObject:[^(int ok) {
                        auto done = std::move(pending);
                        if (!ok || !done)
                            return;
                        NSData *bytes = [done->heap resolveCounterRange:NSMakeRange(0, 2 * done->used)];
                        if (bytes.length < 2 * done->used * sizeof(uint64_t))
                            return;
                        auto *ticks = static_cast<const uint64_t *>(bytes.bytes);
                        for (size_t i = 0; i < done->used; ++i) {
                            auto start = ticks[2 * i], end = ticks[2 * i + 1];
                            if (start && end > start && end != UINT64_MAX)
                                martini_timing(done->tokens[i], (end - start) * (1e9 / done->frequency));
                        }
                      } copy]];
    }
    if (slot->used == slot->tokens.size() || slot->device != device) {
        encode();
        return;
    }
    size_t i = slot->used++;
    slot->tokens[i] = token;
    [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:slot->heap atIndex:2 * i];
    encode();
    [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                                  intoHeap:slot->heap
                                   atIndex:2 * i + 1];
}
#endif
