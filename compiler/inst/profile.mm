#include "live.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <map>
#include <mutex>
#include <string>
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
};

struct Row {
    const Key *key;
    Totals totals;
};

struct Profile {
    NSString *path;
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
                stringWithString:@"shader\troute\tgroups\tthreads\tdispatches\ttimings\tgpu_ns\n"];
            for (const auto &[key, totals] : rows) {
                const auto &[shader, route, g, t] = *key;
                [tsv appendFormat:@"%s\t%s\t%lux%lux%lu\t%lux%lux%lu\t%llu\t%llu\t%.0f\n", shader.c_str(),
                                  route.c_str(), g[0], g[1], g[2], t[0], t[1], t[2], totals.dispatches,
                                  totals.timings, totals.gpu_ns];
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
        std::atexit(martini_flush);
        return state;
    }();
    return instance;
}
} // namespace

void *martini_use(const char *shader, const char *route, MTLSize groups, MTLSize threads, uint64_t count) {
    auto *state = profile();
    if (!state || !shader || !route || !count) {
        return nullptr;
    }
    Key key{shader,
            route,
            {groups.width, groups.height, groups.depth},
            {threads.width, threads.height, threads.depth}};
    std::lock_guard lock(state->mutex);
    auto &totals = state->entries[std::move(key)];
    totals.dispatches += count;
    state->changed();
    return &totals;
}

void martini_timing(void *token, double nanoseconds) {
    if (!token || !std::isfinite(nanoseconds) || nanoseconds < 0) {
        return;
    }
    auto *state = profile();
    std::lock_guard lock(state->mutex);
    auto &totals = *static_cast<Totals *>(token);
    ++totals.timings;
    totals.gpu_ns += nanoseconds;
    state->changed();
}

void martini_flush() {
    if (auto *state = profile()) {
        dispatch_sync(state->writer, ^{
          state->snapshot(false);
        });
    }
}
