#include "recorder.h"

#include "control.h"
#include "profiler/profiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <sys/fcntl.h>
#include <unistd.h>

namespace {

struct Close {
    void operator()(std::FILE* file) const {
        std::fclose(file);
    }
};
using File = std::unique_ptr<std::FILE, Close>;

// Never replace a file: a session folder is new, so an existing one is a mistake.
File create(const std::string& path) {
    File file(std::fopen(path.c_str(), "wbx"));
    if (!file) {
        std::perror(("martini: " + path).c_str());
    }
    return file;
}

struct Work {
    std::uint64_t draws = 0, dispatches = 0, passes = 0;
};

// Wire kinds (winmac-gpu/src/metal/stream.rs).
enum : std::uint8_t {
    Dispatch = 1,
    Pass = 5,
    Draw = 14,
    DrawIndexed = 15,
    DrawMesh = 16,
    DrawGeometry = 19,
    CopyTexture = 20,
    Indirect = 21,
    SpatialUpscale = 27,
    TemporalUpscale = 28,
    Resolve = 43,
    ClearRect = 44,
    WireResolve = 45,
    RainResolve = 48
};

using Packet = std::span<const std::uint64_t>; // Header included.

template <typename Visit>
void each_packet(const std::uint64_t* words, std::uint64_t count, Visit visit) {
    for (std::uint64_t at = 0; at < count;) {
        const auto length = (words[at] >> 16U) & 0xffffU;
        if (length == 0 || length > count - at) {
            return;
        }
        visit(words[at] & 0xffffU, Packet{words + at, length});
        at += length;
    }
}

// Word positions of texture handles, header included.
std::span<const unsigned> texture_places(std::uint64_t kind) {
    static constexpr std::array<unsigned, 10> pass{1, 6, 11, 16, 21, 26, 31, 36, 41, 45};
    static constexpr std::array<unsigned, 6> temporal{1, 2, 3, 4, 5, 6};
    static constexpr std::array<unsigned, 3> wire{1, 2, 3};
    static constexpr std::array<unsigned, 2> pair{1, 2};
    static constexpr std::array<unsigned, 2> copy{1, 10};
    static constexpr std::array<unsigned, 2> resolve{1, 4};
    static constexpr std::array<unsigned, 1> clear{1};
    switch (kind) {
    case Pass:
        return pass;
    case TemporalUpscale:
        return temporal;
    case WireResolve:
        return wire;
    case SpatialUpscale:
    case RainResolve:
        return pair;
    case CopyTexture:
        return copy;
    case Resolve:
        return resolve;
    case ClearRect:
        return clear;
    default:
        return {};
    }
}

class Recorder {
public:
    Recorder() {
        const char* folder = std::getenv("MARTINI_SCENE_DIR");
        if (folder == nullptr || *folder != '/') {
            return;
        }
        folder_ = folder;
        frames_ = create(folder_ + "/frames.csv");
        if (frames_) {
            std::fputs("scene,run,arm,stage,failed,sequence,frame,ns,gpu_ns,draws,dispatches,"
                       "passes\n",
                       frames_.get());
        }
    }

    // Read by the submitting thread, written by the presenting one.
    std::atomic<int> arm{-1};
    std::atomic<std::uint32_t> streams{};
    std::atomic<std::uint64_t> frame{};

    void submitted(Packet stream) {
        if (!frames_) {
            return;
        }
        Work work;
        each_packet(stream.data(), stream.size(), [&](std::uint64_t kind, Packet) {
            work.draws +=
                (kind >= Draw && kind <= DrawMesh) || kind == DrawGeometry || kind == Indirect;
            work.dispatches += kind == Dispatch;
            work.passes += kind == Pass;
        });
        const std::lock_guard lock(mutex_);
        work_.draws += work.draws;
        work_.dispatches += work.dispatches;
        work_.passes += work.passes;
    }

    void stream(Packet words, std::span<const SceneTexture> textures) {
        const std::lock_guard lock(mutex_);
        if (!stream_) {
            stream_ = create(name("stream", "mmstream"));
        }
        if (!stream_) {
            streams.store(0);
            return;
        }
        const SceneSubmission head{SCENE_STREAM_MAGIC,
                                   frame.load(),
                                   words.size(),
                                   static_cast<std::uint32_t>(textures.size()),
                                   0};
        std::fwrite(&head, sizeof(head), 1, stream_.get());
        std::fwrite(textures.data(), sizeof(SceneTexture), textures.size(), stream_.get());
        std::fwrite(words.data(), sizeof(std::uint64_t), words.size(), stream_.get());
    }

    [[nodiscard]] bool wants_picture() const {
        return picture_due_;
    }

    void picture(const std::uint8_t* bgra, std::uint32_t width, std::uint32_t height, size_t row) {
        picture_due_ = false;
        if (bgra == nullptr) {
            return;
        }
        if (const auto file = create(name("picture", "bgra"))) {
            const std::array size{width, height};
            std::fwrite(size.data(), sizeof(size), 1, file.get());
            for (std::uint32_t y = 0; y < height; ++y) {
                std::fwrite(bgra + y * row, 4, width, file.get());
            }
        }
    }

    void presented(std::uint64_t number, std::uint64_t gpu_total) {
        if (!frames_) {
            return;
        }
        const auto now = martini_clock();
        const auto gpu = gpu_total >= gpu_total_ ? gpu_total - gpu_total_ : gpu_total;
        gpu_total_ = gpu_total;
        const std::lock_guard lock(mutex_);
        // The stage this frame was made under; the control read below is for the next one.
        std::fprintf(frames_.get(),
                     "%u,%u,%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                     ",%" PRIu64 ",%" PRIu64 "\n",
                     control_.scene,
                     control_.run,
                     control_.arm,
                     control_.stage,
                     control_.failed,
                     control_.sequence,
                     number,
                     now,
                     gpu,
                     work_.draws,
                     work_.dispatches,
                     work_.passes);
        work_ = {};
        frame.store(number + 1);
        if (streams.load() != 0) {
            streams.fetch_sub(1);
        }
        follow();
    }

private:
    [[nodiscard]] std::string name(const char* what, const char* kind) const {
        return folder_ + "/" + what + "-" + std::to_string(control_.scene) + "-" +
               std::to_string(control_.run) + "." + kind;
    }

    // One small pread a frame. The director writes only on a transition.
    void follow() {
        if (control_fd_ < 0) {
            control_fd_ = open((folder_ + "/control").c_str(), O_RDONLY | O_CLOEXEC);
        }
        SceneControl next{};
        if (control_fd_ < 0 || pread(control_fd_, &next, sizeof(next), 0) != sizeof(next) ||
            next.magic != SCENE_MAGIC || next.check != scene_check(&next) ||
            next.sequence == control_.sequence) {
            return;
        }
        stream_.reset();
        control_ = next;
        arm.store(static_cast<int>(next.arm));
        streams.store(next.streams);
        picture_due_ = next.stage == SceneShot;
        std::fflush(frames_.get());
    }

    std::string folder_;
    std::mutex mutex_;
    File frames_;
    File stream_;
    SceneControl control_{};
    int control_fd_ = -1;
    Work work_;
    std::uint64_t gpu_total_ = 0;
    bool picture_due_ = false; // Presenting thread only.
};

// Never destroyed: a present may still run while the process exits.
Recorder& recorder() {
    static auto* instance = new Recorder;
    return *instance;
}

} // namespace

int scene_arm() {
    return recorder().arm.load(std::memory_order_relaxed);
}

void scene_submitted(const uint64_t* words, uint64_t count) {
    recorder().submitted({words, count});
}

bool scene_wants_stream() {
    return recorder().streams.load(std::memory_order_relaxed) != 0;
}

void scene_stream(const uint64_t* words,
                  uint64_t count,
                  const SceneTexture* textures,
                  uint32_t texture_count) {
    recorder().stream({words, count}, {textures, texture_count});
}

size_t scene_textures(const uint64_t* words, uint64_t count, uint64_t* handles, size_t room) {
    size_t found = 0;
    const auto add = [&](std::uint64_t handle) {
        const auto known = std::span{handles, std::min(found, room)};
        if (handle == 0 || std::ranges::find(known, handle) != known.end()) {
            return;
        }
        if (found < room) {
            handles[found] = handle;
        }
        ++found;
    };
    each_packet(words, count, [&](std::uint64_t kind, Packet packet) {
        for (const auto place : texture_places(kind)) {
            add(place < packet.size() ? packet[place] : 0);
        }
    });
    return found;
}

bool scene_wants_picture() {
    return recorder().wants_picture();
}

void scene_picture(const uint8_t* bgra, uint32_t width, uint32_t height, size_t row_bytes) {
    recorder().picture(bgra, width, height, row_bytes);
}

void scene_presented(uint64_t frame, uint64_t gpu_ns) {
    recorder().presented(frame, gpu_ns);
}
