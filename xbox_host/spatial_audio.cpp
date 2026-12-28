#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <semaphore>
#include <thread>

namespace martini::xbox {
namespace {
using Guid = std::array<uint64_t, 2>;
constexpr Guid CLSID_ENUMERATOR = {0x467ce52fbcde0395ULL, 0x2e69919257c43d8eULL};
constexpr Guid IID_UNKNOWN = {0x0ULL, 0x46000000000000c0ULL};
constexpr Guid IID_ENUMERATOR = {0x4f359614a95664d2ULL, 0xe61736b68dde46a7ULL};
constexpr Guid IID_DEVICE = {0x4e431587d666063fULL, 0x3f3607e848b9f181ULL};
constexpr Guid IID_COLLECTION = {0x44db7a1a0bd7a1beULL, 0x5e7b389253cc9783ULL};
constexpr Guid IID_PROPERTY_STORE = {0x44468cf2886d8eebULL, 0x99cfbd1dbacd028dULL};
constexpr Guid FMTID_DEVICE = {0x4efddf1ca45c254eULL, 0xe050a846d1672080ULL};
constexpr Guid FMTID_INTERFACE = {0x414bb814026e516eULL, 0x2248ef6f6d85cd83ULL};
constexpr Guid FMTID_ENGINE = {0x4e27082cf19f064dULL, 0x4c8ebba1826873bcULL};
constexpr Guid SUBTYPE_FLOAT = {0x10000000000003ULL, 0x719b3800aa000080ULL};
constexpr Guid IID_AUDIO = {0x4c32dbfa1cb9ad4cULL, 0xb203a768f5c278b1ULL};
constexpr Guid IID_AUDIO2 = {0x4edaf60a726778cdULL, 0xaa78cd1076e4de82ULL};
constexpr Guid IID_AUDIO3 = {0x4cd48e677ed4ee07ULL, 0x42ad87597a2b1a8cULL};
constexpr Guid IID_RENDER = {0x44833146f294acfcULL, 0xe260c2a7dcadbfa7ULL};
constexpr Guid IID_CLOCK = {0x4a1b3fbacd63314fULL, 0xe728873596ef2c81ULL};
constexpr Guid IID_CLIENT = {0x49beaaaabbf8e066ULL, 0x7fa28e852afd4d9aULL};
constexpr Guid IID_STREAM = {0x477bb423bab5f473ULL, 0x5341a032a3b5f585ULL};
constexpr Guid IID_STREAM_BASE = {0x450dc1d8feaaf403ULL, 0xa80275eecce005aaULL};
constexpr Guid IID_OBJECT = {0x46e5521bdde28967ULL, 0x1dabc82b6fbd008fULL};
constexpr Guid IID_OBJECT_BASE = {0x4efb8d4dcce0b8f2ULL, 0xe0301ccf6e3dcfa8ULL};
constexpr Guid IID_FORMATS = {0x4a22895adcdaa858ULL, 0x6d0906a5bd67eba5ULL};
constexpr uint32_t invalid = 0x80070057, badPointer = 0x80004003, noInterface = 0x80004002,
                   notStopped = 0x88890005, badFormat = 0x88890008, outOfOrder = 0x88890101;
constexpr uint32_t unexpectedEvent = 0x8889001f;
constexpr size_t period = 480;
// Guest GUIDs have byte alignment, including those embedded in packed blobs.
Guid readGuid(const void* ptr) {
    Guid id{};
    if (ptr) {
        std::memcpy(&id, ptr, sizeof id);
    }
    return id;
}
bool audioInterface(Guid id) {
    return id == IID_AUDIO || id == IID_AUDIO2 || id == IID_AUDIO3;
}
using Position = std::array<float, 3>;
using Stereo = std::array<float, 2>;
using Block = std::array<Stereo, period>;
constexpr float h = std::numbers::sqrt2_v<float> / 2;
Position position(uint32_t type) {
    constexpr std::array<Position, 18> xyz = {{{},
                                               {-h, 0, -h},
                                               {h, 0, -h},
                                               {0, 0, -1},
                                               {},
                                               {-1, 0, 0},
                                               {1, 0, 0},
                                               {-h, 0, h},
                                               {h, 0, h},
                                               {-h, .5f, -h},
                                               {h, .5f, -h},
                                               {-h, .5f, h},
                                               {h, .5f, h},
                                               {-h, -.5f, -h},
                                               {h, -.5f, -h},
                                               {-h, -.5f, h},
                                               {h, -.5f, h},
                                               {0, 0, 1}}};
    auto index = std::countr_zero(type);
    if (std::has_single_bit(type) && size_t(index) < xyz.size()) {
        return xyz[index];
    }
    if (type >= 512 && type <= 4096) {
        return {0, .5f, 0};
    }
    return {0, type >= 8192 && type <= 65536 ? -.5f : 0.f, 0};
}
Stereo gains(uint32_t kind, Position xyz) {
    if (kind == 1) {
        float phase = (std::sin(std::atan2(xyz[0], -xyz[2])) + 1) * std::numbers::pi_v<float> / 4;
        return {std::cos(phase), std::sin(phase)};
    }
    if (kind == 16) {
        return {.35f, .35f};
    }
    auto x = position(kind)[0];
    float scale = kind >= 512 && kind <= 4096 ? .7f : 1.f;
    if (x < 0) {
        return {scale, 0};
    }
    if (x > 0) {
        return {0, scale};
    }
    return {h * scale, h * scale};
}
struct Source {
    uint32_t type = 0;
    bool active = true;
    float level = 1;
    Position xyz{};
    std::array<float, period> samples{};
    std::optional<uint32_t> last;
    void mix(Block& out) {
        if (!active) {
            return;
        }
        auto [left, right] = gains(type, xyz);
        for (size_t n = 0; n < std::min<size_t>(last.value_or(period), period); ++n) {
            out[n][0] += samples[n] * (left * level);
            out[n][1] += samples[n] * (right * level);
        }
        if (last) {
            active = false;
        }
    }
};
// The device callback is the sole producer. If storage falls behind, lose
// diagnostic frames rather than blocking playback or growing the process.
class WaveWriter {
    static constexpr size_t capacity = 65536;
    std::array<Stereo, capacity> samples_{};
    std::atomic_uint64_t read_ = 0, write_ = 0;
    uint64_t dropped_ = 0, frames_ = 0;
    std::counting_semaphore<> ready_{0};
    std::unique_ptr<FILE, decltype(&std::fclose)> file_;
    std::jthread worker_;
    bool header() {
        constexpr uint32_t rate = 48000;
        auto bytes = uint32_t(std::min<uint64_t>(UINT32_MAX - 36, frames_ * sizeof(Stereo)));
        struct Header {
            char riff[4];
            uint32_t size;
            char format[8];
            uint32_t length;
            uint16_t encoding, channels;
            uint32_t frequency, throughput;
            uint16_t align, bits;
            char data[4];
            uint32_t bytes;
        } waveHeader{{'R', 'I', 'F', 'F'},
                     36 + bytes,
                     {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '},
                     16,
                     3,
                     2,
                     rate,
                     rate * 8,
                     8,
                     32,
                     {'d', 'a', 't', 'a'},
                     bytes};
        static_assert(sizeof(Header) == 44 && sizeof(Stereo) == 8);
        auto* f = file_.get();
        return !std::fseek(f, 0, SEEK_SET) &&
               std::fwrite(&waveHeader, sizeof waveHeader, 1, f) == 1 &&
               !std::fseek(f, 0, SEEK_END);
    }
    void drain() {
        auto head = read_.load(std::memory_order_relaxed);
        auto end = write_.load(std::memory_order_acquire);
        while (head < end) {
            size_t at = head % capacity;
            auto count = std::min<size_t>(end - head, capacity - at);
            frames_ += std::fwrite(samples_.data() + at, sizeof(Stereo), count, file_.get());
            head += count;
            read_.store(head, std::memory_order_release);
        }
    }
    void run(std::stop_token stop) {
        uint64_t last = 0;
        while (!stop.stop_requested()) {
            ready_.acquire();
            drain();
            if (frames_ - last >= 48000) {
                header();
                last = frames_;
            }
        }
        drain();
        header();
    }
    explicit WaveWriter(FILE* f) : file_(f, std::fclose) {}

  public:
    static std::unique_ptr<WaveWriter> open() {
        auto* path = std::getenv("BAREMETAL_WASAPI_WAV");
        auto* file = path ? std::fopen(path, "wb") : nullptr;
        if (!file) {
            return {};
        }
        auto out = std::unique_ptr<WaveWriter>(new WaveWriter(file));
        if (!out->header()) {
            return {};
        }
        out->worker_ =
            std::jthread([writer = out.get()](std::stop_token stop) { writer->run(stop); });
        return out;
    }
    void enqueue(std::span<const Stereo> src) {
        auto tail = write_.load(std::memory_order_relaxed);
        if (src.size() > capacity - (tail - read_.load(std::memory_order_acquire))) {
            dropped_ += src.size();
            return;
        }
        size_t at = tail % capacity;
        auto first = std::min(src.size(), capacity - at);
        std::copy_n(src.begin(), first, samples_.begin() + at);
        std::ranges::copy(src.subspan(first), samples_.begin());
        write_.store(tail + src.size(), std::memory_order_release);
        ready_.release();
    }
    ~WaveWriter() {
        if (worker_.joinable()) {
            worker_.request_stop();
            ready_.release();
            worker_.join();
        }
        if (dropped_) {
            std::fprintf(stderr, "WASAPI capture dropped %llu frames\n", dropped_);
        }
    }
};
struct ReleaseMeter {
    using Clock = std::chrono::steady_clock;
    Clock::time_point since = Clock::now();
    size_t frames = 0;
    float peak = 0;
    void record(std::span<const Stereo> samples, size_t padding) {
        frames += samples.size();
        for (auto pair : samples) {
            peak = std::max({peak, std::abs(pair[0]), std::abs(pair[1])});
        }
        auto now = Clock::now();
        if (now - since >= std::chrono::seconds(1) && frames) {
            std::fprintf(stderr, "WASAPI released=%zu peak=%.6g padding=%zu\n", frames, peak,
                         padding);
            since = now;
            frames = 0;
            peak = 0;
        }
    }
};
class Output {
    AudioUnit unit_ = nullptr;
    const bool collecting_ = std::getenv("MARTINI_COLLECTING") != nullptr;
    std::vector<Stereo> ring_;
    std::unique_ptr<WaveWriter> wav_;
    std::optional<ReleaseMeter> meter_;
    std::atomic_uint64_t read_ = 0, write_ = 0, played_ = 0, event_ = 0;
    std::atomic_bool running_ = false;
    uint32_t eventPeriod_ = 0, progress_ = 0;
    std::counting_semaphore<> ready_{0};
    std::jthread notifier_;
    static OSStatus pull(void* context, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32,
                         UInt32 frames, AudioBufferList* buffers) {
        if (!buffers || buffers->mNumberBuffers != 1) {
            return kAudio_ParamError;
        }
        auto& dst = buffers->mBuffers[0];
        if (!dst.mData || dst.mDataByteSize < frames * sizeof(Stereo)) {
            return kAudio_ParamError;
        }
        static_cast<Output*>(context)->consume({static_cast<Stereo*>(dst.mData), frames});
        return noErr;
    }
    void consume(std::span<Stereo> out) {
        if (!running_.load(std::memory_order_acquire)) {
            std::ranges::fill(out, Stereo{});
            return;
        }
        auto head = read_.load(std::memory_order_relaxed);
        auto count = std::min<size_t>(write_.load(std::memory_order_acquire) - head, out.size());
        size_t at = head % ring_.size();
        auto first = std::min(count, ring_.size() - at);
        // Preserve the audio clock and guest notifications during discovery.
        if (collecting_) {
            std::ranges::fill(out, Stereo{});
        } else {
            std::copy_n(ring_.data() + at, first, out.begin());
            std::copy_n(ring_.data(), count - first, out.begin() + first);
            std::fill(out.begin() + count, out.end(), Stereo{});
        }
        read_.store(head + count, std::memory_order_release);
        played_.fetch_add(out.size(), std::memory_order_release);
        if (wav_) {
            wav_->enqueue(out);
        }
        // Only plain WASAPI clients use device-driven events. Keep guest locks
        // off the audio callback and coalesce multiple periods in a single pull.
        progress_ += out.size();
        if (eventPeriod_ && progress_ >= eventPeriod_) {
            progress_ %= eventPeriod_;
            if (event_.load()) {
                ready_.release();
            }
        }
    }
    void signal(Host& host) const {
        if (auto id = event_.load()) {
            host.signalFileEvent(id);
        }
    }
    void notify(Host& host, std::stop_token stop) {
        for (;;) {
            ready_.acquire();
            if (stop.stop_requested()) {
                return;
            }
            signal(host);
        }
    }

  public:
    size_t padding() const {
        auto head = read_.load(std::memory_order_acquire);
        return write_.load(std::memory_order_acquire) - head;
    }
    uint64_t played() const {
        return played_.load(std::memory_order_acquire);
    }
    uint32_t setEvent(uint64_t event) {
        if (!eventPeriod_) {
            return unexpectedEvent;
        }
        event_ = event;
        return 0;
    }
    bool open(bool diagnostic, uint32_t rate = 48000, size_t capacity = period * 9,
              bool eventMode = false) {
        eventPeriod_ = eventMode ? rate / 100 : 0;
        ring_.resize(capacity);
        AudioComponentDescription spec{kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput,
                                       kAudioUnitManufacturer_Apple, 0, 0};
        auto component = AudioComponentFindNext(nullptr, &spec);
        if (!component || AudioComponentInstanceNew(component, &unit_)) {
            return false;
        }
        AudioStreamBasicDescription fmt{double(rate),
                                        kAudioFormatLinearPCM,
                                        kAudioFormatFlagsNativeFloatPacked,
                                        8,
                                        1,
                                        8,
                                        2,
                                        32,
                                        0};
        AURenderCallbackStruct cb{pull, this};
        if (AudioUnitSetProperty(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0,
                                 &fmt, sizeof fmt) ||
            AudioUnitSetProperty(unit_, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input,
                                 0, &cb, sizeof cb) ||
            AudioUnitInitialize(unit_)) {
            return false;
        }
        wav_ = WaveWriter::open();
        if (diagnostic) {
            meter_.emplace();
        }
        return true;
    }
    void push(std::span<const Stereo> block) {
        auto tail = write_.load(std::memory_order_relaxed);
        if (tail - read_.load(std::memory_order_acquire) + block.size() > ring_.size()) {
            return;
        }
        size_t at = tail % ring_.size();
        auto first = std::min(block.size(), ring_.size() - at);
        std::copy_n(block.begin(), first, ring_.data() + at);
        std::ranges::copy(block.subspan(first), ring_.begin());
        write_.store(tail + block.size(), std::memory_order_release);
        if (meter_) {
            meter_->record(block, padding());
        }
    }
    bool start(Host& host) {
        running_ = true;
        if (AudioOutputUnitStart(unit_)) {
            running_ = false;
            return false;
        }
        if (eventPeriod_) {
            signal(host);
            notifier_ = std::jthread([this, &host](std::stop_token stop) { notify(host, stop); });
        }
        return true;
    }
    void stop() {
        if (running_.exchange(false)) {
            AudioOutputUnitStop(unit_);
        }
        if (notifier_.joinable()) {
            notifier_.request_stop();
            ready_.release();
            notifier_.join();
            while (ready_.try_acquire()) {}
        }
    }
    void reset() {
        read_ = 0;
        write_ = 0;
        played_ = 0;
    }
    void close() {
        if (unit_) {
            stop();
            AudioUnitUninitialize(unit_);
            AudioComponentInstanceDispose(unit_);
            unit_ = nullptr;
            wav_.reset();
        }
    }
    ~Output() {
        close();
    }
};
struct Stream {
    Output output;
    bool updating = false, running = false;
    uint32_t maximum = 0;
    std::vector<std::shared_ptr<Source>> sources;
    std::mutex lock;
    uint64_t event = 0;
    std::jthread clock;
    // CoreAudio's 512-frame cycle can consume two 480-frame periods back to back.
    // A guest auto-reset event coalesces those wakes, so pace the producer separately.
    struct Tick {
        bool signal;
        std::chrono::microseconds wait;
    };
    static constexpr Tick schedule(size_t frames) {
        return {frames < 5 * period, std::chrono::microseconds(frames < 3 * period ? 5000 : 10000)};
    }
    void tick(Host& host, std::stop_token stop) const {
        using Clock = std::chrono::steady_clock;
        std::mutex timer;
        std::condition_variable_any wake;
        std::unique_lock guard(timer);
        auto next = Clock::now();
        auto wait = schedule(output.padding()).wait;
        while (!stop.stop_requested()) {
            // Do not deliver a burst of missed ticks after a scheduling delay.
            next = std::max(next + wait, Clock::now() + wait / 2);
            wake.wait_until(guard, stop, next, [] { return false; });
            auto due = schedule(output.padding());
            if (!stop.stop_requested() && due.signal) {
                host.signalFileEvent(event);
            }
            wait = due.wait;
        }
    }
    void stop() {
        clock = {};
        if (running) {
            output.stop();
            running = false;
        }
    }
    uint32_t available() const {
        return maximum - std::ranges::count_if(sources, [](auto& source) {
                   return source->active && source->type == 1;
               });
    }
};
static_assert(Stream::schedule(3 * period - 1).wait == std::chrono::milliseconds(5));
static_assert(Stream::schedule(3 * period).wait == std::chrono::milliseconds(10));
static_assert(Stream::schedule(5 * period - 1).signal && !Stream::schedule(5 * period).signal);
struct WaveFormat {
    uint32_t channels, rate, width;
    bool floating;
    static std::optional<WaveFormat> parse(uint64_t wave) {
        if (!wave) {
            return {};
        }
        auto tag = guest_load(wave, 16);
        if (tag == 65534 && guest_load(wave + 16, 16) >= 22) {
            tag = guest_load(wave + 24, 16);
        }
        auto bits = guest_load(wave + 14, 16);
        bool pcm = tag == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
        if (!pcm && !(tag == 3 && bits == 32)) {
            return {};
        }
        return WaveFormat{uint32_t(guest_load(wave + 2, 16)), uint32_t(guest_load(wave + 4, 32)),
                          uint32_t(bits / 8), tag == 3};
    }
    bool supported() const {
        return channels > 0 && channels <= 8 && rate >= 8000 && rate <= 384000;
    }
    float sample(const uint8_t* src) const {
        if (width == 1) {
            return (float(*src) - 128.f) / 128.f;
        }
        // Left-align signed 16/24/32-bit PCM for a common normalization.
        uint32_t word = 0;
        std::memcpy(reinterpret_cast<uint8_t*>(&word) + 4 - width, src, width);
        return floating ? std::bit_cast<float>(word)
                        : float(std::bit_cast<int32_t>(word)) / 2147483648.f;
    }
    void fold(const uint8_t* src, std::span<Stereo> out) const {
        constexpr Stereo left{1, 0}, right{0, 1}, center{h, h}, rearL{h, 0}, rearR{0, h};
        constexpr Stereo weights[8][8] = {{{1, 1}},
                                          {left, right},
                                          {left, right, {}},
                                          {left, right, rearL, rearR},
                                          {left, right, center, rearL, rearR},
                                          {left, right, center, {}, rearL, rearR},
                                          {left, right, center, {}, {.5f, .5f}, rearL, rearR},
                                          {left, right, center, {}, rearL, rearR, rearL, rearR}};
        const auto& row = weights[channels - 1];
        float sum = 0;
        for (auto weight : row) {
            sum += weight[0];
        }
        float gain = 1.f / sum;
        for (auto& frame : out) {
            Stereo mixed{};
            for (size_t i = 0; i < channels; ++i) {
                auto value = sample(src);
                src += width;
                mixed[0] += value * row[i][0];
                mixed[1] += value * row[i][1];
            }
            frame = {mixed[0] * gain, mixed[1] * gain};
        }
    }
};
struct RenderBuffer {
    Output output;
    WaveFormat format;
    std::vector<uint8_t> staging;
    std::vector<Stereo> mixed;
    std::optional<uint32_t> requested;
    bool running = false;
    RenderBuffer(WaveFormat wave, size_t frames)
        : format(wave), staging(frames * wave.channels * wave.width), mixed(frames) {}
    uint32_t get(uint32_t frames, uint8_t** out) {
        if (!out) {
            return badPointer;
        }
        if (requested) {
            return 0x88890007;
        }
        if (frames > mixed.size() - output.padding()) {
            return 0x88890006;
        }
        requested = frames;
        *out = staging.data();
        return 0;
    }
    uint32_t commit(uint32_t frames, uint32_t flags) {
        if (!requested) {
            return 0x88890007;
        }
        if (frames > *requested) {
            return 0x88890009;
        }
        auto block = std::span(mixed).first(frames);
        if (flags & 2) {
            std::ranges::fill(block, Stereo{});
        } else {
            format.fold(staging.data(), block);
        }
        output.push(block);
        requested.reset();
        return 0;
    }
};
struct AudioClient {
    std::mutex lock;
    std::unique_ptr<RenderBuffer> buffer;
};
struct Object {
    uint64_t* methods;
    Guid id;
    std::atomic_uint refs = 1;
    bool empty = false;
    std::shared_ptr<Stream> stream;
    std::shared_ptr<Source> source;
    std::shared_ptr<AudioClient> audio;
};
template <typename T> uint32_t put(T* out, T value) {
    if (!out) {
        return badPointer;
    }
    std::memcpy(out, &value, sizeof(T));
    return 0;
}
using Table = std::array<uint64_t, 11>;
#pragma pack(push, 1)
struct Variant {
    uint64_t type, length;
    uint8_t* blob;
};
#pragma pack(pop)
} // namespace
class SpatialAudio {
    Host& host_;
    Table enumerator_{}, device_{}, collection_{}, properties_{}, client_{}, formats_{}, stream_{},
        object_{};
    std::array<uint64_t, 21> shared_{};
    std::array<uint64_t, 5> render_{};
    std::array<uint64_t, 6> clock_{};
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    std::mutex lock_;
    std::map<Object*, std::unique_ptr<Object>> records_;
    static SpatialAudio& current() {
        return *ThreadEnvironment::currentHost().audio_;
    }
    Object* make(std::span<uint64_t> methods, Guid id) {
        auto object = std::make_unique<Object>();
        auto p = object.get();
        p->methods = methods.data();
        p->id = id;
        std::scoped_lock lock(lock_);
        records_[p] = std::move(object);
        return p;
    }
    static uint32_t retain(Object* object) {
        return ++object->refs;
    }
    static uint32_t release(Object* object) {
        auto n = --object->refs;
        if (n) {
            return n;
        }
        if (object->stream) {
            std::scoped_lock guard(object->stream->lock);
            if (object->source) {
                object->source->active = false;
            } else {
                object->stream->clock = {};
                object->stream->output.close();
            }
        }
        if (object->id == IID_AUDIO) {
            std::scoped_lock guard(object->audio->lock);
            if (object->audio->buffer) {
                object->audio->buffer->output.close();
            }
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        self.records_.erase(object);
        return 0;
    }
    static uint32_t query(Object* p, const Guid* id, Object** out) {
        if (!out) {
            return badPointer;
        }
        *out = nullptr;
        auto requested = readGuid(id);
        bool base = (requested == IID_STREAM_BASE && p->id == IID_STREAM) ||
                    (requested == IID_OBJECT_BASE && p->id == IID_OBJECT) ||
                    (audioInterface(requested) && p->id == IID_AUDIO);
        if (requested != p->id && requested != IID_UNKNOWN && !base) {
            return noInterface;
        }
        retain(p);
        *out = p;
        return 0;
    }
    static uint32_t create(const Guid* cls, uint64_t outer, uint32_t, const Guid* iid,
                           Object** out) {
        if (!out) {
            return badPointer;
        }
        *out = nullptr;
        if (readGuid(cls) != CLSID_ENUMERATOR) {
            return 0x80040154;
        }
        if (outer) {
            return 0x80040110;
        }
        auto requested = readGuid(iid);
        if (requested != IID_ENUMERATOR && requested != IID_UNKNOWN) {
            return noInterface;
        }
        *out = current().make(current().enumerator_, IID_ENUMERATOR);
        return 0;
    }
    static uint32_t endpoint(Object*, uint32_t flow, uint32_t, Object** out) {
        if (!out) {
            return badPointer;
        }
        *out = nullptr;
        if (flow) {
            return 0x80070490;
        }
        *out = current().make(current().device_, IID_DEVICE);
        return 0;
    }
    void enumerate() {
        enumerator_[3] = host_.method(
            "iwwi>w", +[](Object*, uint32_t flow, uint32_t mask, Object** out) {
                if (!out) {
                    return badPointer;
                }
                if (flow > 2) {
                    *out = nullptr;
                    return invalid;
                }
                auto c = current().make(current().collection_, IID_COLLECTION);
                c->empty = flow == 1 || !(mask & 1);
                *out = c;
                return 0u;
            });
        enumerator_[4] = host_.method("iwwi>w", endpoint);
        enumerator_[5] = host_.method(
            "iii>w", +[](Object* p, uint64_t, Object** out) { return endpoint(p, 0, 0, out); });
        enumerator_[6] = enumerator_[7] =
            host_.method("ii>w", +[](Object*, uint64_t) { return 0u; });
        collection_[3] = host_.method(
            "ii>w", +[](Object* p, uint32_t* n) { return put(n, uint32_t(!p->empty)); });
        collection_[4] = host_.method(
            "iwi>w", +[](Object* p, uint32_t index, Object** out) {
                return p->empty || index ? invalid : endpoint(p, 0, 0, out);
            });
    }
    template <size_t N> static char16_t* name(const char16_t (&text)[N]) {
        auto out = static_cast<char16_t*>(std::malloc(sizeof text));
        if (out) {
            std::memcpy(out, text, sizeof text);
        }
        return out;
    }
    static uint8_t* wave(bool mono) {
        uint32_t values[] = {mono ? 0x10003u : 0x2fffeu, 48000,
                             mono ? 192000u : 384000u,   mono ? 0x200004u : 0x200008u,
                             mono ? 0u : 0x200016u,      3};
        auto out = static_cast<uint8_t*>(std::malloc(40));
        if (out) {
            std::memcpy(out, values, 24);
            std::memcpy(out + 24, SUBTYPE_FLOAT.data(), 16);
        }
        return out;
    }
    static uint32_t property(Object*, const uint8_t* key, Variant* out) {
        if (!out || !key) {
            return badPointer;
        }
        *out = {};
        auto format = readGuid(key);
        if (format == FMTID_DEVICE || format == FMTID_INTERFACE) {
            out->type = 31;
            out->length = reinterpret_cast<uint64_t>(name(u"Default Output"));
        } else if (format == FMTID_ENGINE &&
                   !guest_load(reinterpret_cast<uint64_t>(key) + 16, 32)) {
            *out = {0x41, 40, wave(false)};
        }
        return 0;
    }
    static uint32_t clear(Variant* item) {
        if (!item) {
            return badPointer;
        }
        if (item->type == 31) {
            std::free(reinterpret_cast<void*>(item->length));
        } else if (item->type == 0x41) {
            std::free(item->blob);
        } else if (item->type > 23) {
            return invalid;
        }
        *item = {};
        return 0;
    }
    void device() {
        device_[3] = host_.method(
            "iiwii>w", +[](Object*, const Guid* iid, uint32_t, uint64_t, Object** out) {
                if (!out) {
                    return badPointer;
                }
                *out = nullptr;
                auto& self = current();
                auto requested = readGuid(iid);
                if (audioInterface(requested)) {
                    *out = self.make(self.shared_, IID_AUDIO);
                    (*out)->audio = std::make_shared<AudioClient>();
                } else if (requested == IID_CLIENT) {
                    *out = self.make(self.client_, IID_CLIENT);
                } else {
                    return noInterface;
                }
                return 0u;
            });
        device_[4] = host_.method(
            "iwi>w", +[](Object*, uint32_t, Object** out) {
                if (!out) {
                    return badPointer;
                }
                return put(out, current().make(current().properties_, IID_PROPERTY_STORE));
            });
        device_[5] = host_.method(
            "ii>w", +[](Object*, char16_t** out) {
                if (!out) {
                    return badPointer;
                }
                return put(out, name(u"{0.0.0.00000000}.{00000000-0000-0000-0000-000000000001}"));
            });
        device_[6] = host_.method("ii>w", +[](Object*, uint32_t* out) { return put(out, 1u); });
        properties_[3] = host_.method("ii>w", +[](Object*, uint32_t* out) { return put(out, 0u); });
        properties_[4] =
            host_.method("iwi>w", +[](Object*, uint32_t, uint8_t*) { return invalid; });
        properties_[5] = host_.method("iii>w", property);
        properties_[6] =
            host_.method("iii>w", +[](Object*, uint64_t, uint64_t) { return 0x80070005u; });
        properties_[7] = host_.method("i>w", +[](Object*) { return 0u; });
    }
    static uint32_t initialize(Object* p, uint32_t mode, uint32_t flags, int64_t duration, int64_t,
                               uint64_t wave, uint64_t) {
        auto& client = *p->audio;
        std::scoped_lock guard(client.lock);
        if (client.buffer) {
            return 0x88890002;
        }
        if (mode == 1) {
            return 0x8889000e;
        }
        auto fmt = WaveFormat::parse(wave);
        if ((flags & 0x20000) || !fmt || !fmt->supported()) {
            return badFormat;
        }
        auto requested =
            (static_cast<__uint128_t>(std::max<int64_t>(0, duration)) * fmt->rate + 9999999) /
            10000000;
        if (requested > UINT32_MAX) {
            return 0x8007000e;
        }
        auto capacity = std::max<uint32_t>(uint32_t(requested), 2 * (fmt->rate / 100));
        if (uint64_t(capacity) * fmt->channels * fmt->width > UINT32_MAX) {
            return 0x8007000e;
        }
        auto buffer = std::make_unique<RenderBuffer>(*fmt, capacity);
        if (!buffer->output.open(current().host_.diagnostic(), fmt->rate, capacity,
                                 flags & 0x40000)) {
            return badFormat;
        }
        client.buffer = std::move(buffer);
        return 0;
    }
    static uint32_t withBuffer(Object* p, auto use) {
        auto& client = *p->audio;
        std::scoped_lock guard(client.lock);
        return client.buffer ? use(*client.buffer) : 0x88890001u;
    }
    static uint32_t service(Object* p, const Guid* iid, Object** out) {
        if (!out) {
            return badPointer;
        }
        *out = nullptr;
        return withBuffer(p, [&](RenderBuffer&) {
            auto& self = current();
            auto requested = readGuid(iid);
            if (requested == IID_RENDER) {
                *out = self.make(self.render_, IID_RENDER);
            } else if (requested == IID_CLOCK) {
                *out = self.make(self.clock_, IID_CLOCK);
            } else {
                return noInterface;
            }
            (*out)->audio = p->audio;
            return 0u;
        });
    }
    static uint32_t play(Object* p) {
        return withBuffer(p, [](RenderBuffer& b) {
            if (b.running) {
                return notStopped;
            }
            b.running = b.output.start(current().host_);
            return b.running ? 0u : badFormat;
        });
    }
    static uint32_t reset(Object* p) {
        return withBuffer(p, [](RenderBuffer& b) {
            if (b.requested) {
                return 0x8889000bu;
            }
            if (b.running) {
                return notStopped;
            }
            b.output.reset();
            return 0u;
        });
    }
    static uint32_t supported(Object*, uint32_t mode, uint64_t wave, uint8_t** closest) {
        if (closest) {
            *closest = nullptr;
        }
        if (mode == 1) {
            return 0x8889000e;
        }
        auto fmt = WaveFormat::parse(wave);
        return fmt && fmt->supported() ? 0 : badFormat;
    }
    static uint32_t devicePeriod(Object*, uint64_t* normal, uint64_t* minimum) {
        put(normal, uint64_t(100000));
        put(minimum, uint64_t(30000));
        return 0;
    }
    static uint32_t enginePeriod(Object*, uint64_t, uint32_t* normal, uint32_t* step, uint32_t* low,
                                 uint32_t* high) {
        for (auto out : {normal, low, high}) {
            put(out, uint32_t(period));
        }
        return put(step, uint32_t(period));
    }
    static uint32_t currentPeriod(Object*, uint8_t** fmt, uint32_t* frames) {
        if (!fmt || !frames) {
            return badPointer;
        }
        put(fmt, wave(false));
        return put(frames, uint32_t(period));
    }
    static uint32_t clockPosition(Object* p, uint64_t* played, uint64_t* counter) {
        if (!played) {
            return badPointer;
        }
        auto frames = p->audio->buffer->output.played();
        if (counter) {
            auto elapsed = std::chrono::steady_clock::now() - current().start_;
            put(counter,
                uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() /
                         100));
        }
        return put(played, frames);
    }
    void sharedMode() {
        shared_[3] = host_.method("iwwiiii>w", initialize);
        shared_[4] = host_.method(
            "ii>w", +[](Object* p, uint32_t* out) {
                return withBuffer(
                    p, [&](RenderBuffer& b) { return put(out, uint32_t(b.mixed.size())); });
            });
        shared_[5] = host_.method(
            "ii>w", +[](Object* p, uint64_t* out) {
                return withBuffer(p, [&](RenderBuffer& b) {
                    return put(out, uint64_t(b.format.rate / 100) * 10000000 / b.format.rate);
                });
            });
        shared_[6] = host_.method(
            "ii>w", +[](Object* p, uint32_t* out) {
                return withBuffer(
                    p, [&](RenderBuffer& b) { return put(out, uint32_t(b.output.padding())); });
            });
        shared_[7] = host_.method("iwii>w", supported);
        shared_[8] = host_.method(
            "ii>w",
            +[](Object*, uint8_t** out) { return out ? put(out, wave(false)) : badPointer; });
        shared_[9] = host_.method("iii>w", devicePeriod);
        shared_[10] = host_.method("i>w", play);
        shared_[11] = host_.method(
            "i>w", +[](Object* p) {
                return withBuffer(p, [](RenderBuffer& b) {
                    b.output.stop();
                    b.running = false;
                    return 0u;
                });
            });
        shared_[12] = host_.method("i>w", reset);
        shared_[13] = host_.method(
            "ii>w", +[](Object* p, uint64_t event) {
                return withBuffer(p, [&](RenderBuffer& b) { return b.output.setEvent(event); });
            });
        shared_[14] = host_.method("iii>w", service);
        shared_[15] = properties_[3];
        shared_[16] = enumerator_[6];
        shared_[17] = host_.method(
            "iiwii>w",
            +[](Object*, uint64_t, uint32_t, uint64_t, uint64_t) { return 0x80004001u; });
        shared_[18] = host_.method("iiiiii>w", enginePeriod);
        shared_[19] = host_.method("iii>w", currentPeriod);
        shared_[20] = host_.method(
            "iwwii>w",
            +[](Object*, uint32_t, uint32_t, uint64_t, uint64_t) { return 0x80004001u; });
    }
    void services() {
        render_[3] = host_.method(
            "iwi>w", +[](Object* p, uint32_t frames, uint8_t** out) {
                return withBuffer(p, [&](RenderBuffer& b) { return b.get(frames, out); });
            });
        render_[4] = host_.method(
            "iww>w", +[](Object* p, uint32_t frames, uint32_t flags) {
                return withBuffer(p, [&](RenderBuffer& b) { return b.commit(frames, flags); });
            });
        clock_[3] = host_.method(
            "ii>w", +[](Object* p, uint64_t* out) {
                return put(out, uint64_t(p->audio->buffer->format.rate));
            });
        clock_[4] = host_.method("iii>w", clockPosition);
        clock_[5] = device_[6];
    }
    static uint32_t format(Object*, uint64_t wave) {
        auto fmt = WaveFormat::parse(wave);
        return fmt && fmt->rate && fmt->channels == 1 && fmt->floating ? 0 : badFormat;
    }
    static uint32_t activate(Object*, const Variant* params, const Guid* iid, Object** out) {
        if (!out || !params) {
            return badPointer;
        }
        *out = nullptr;
        auto requested = readGuid(iid);
        if (requested != IID_STREAM && requested != IID_STREAM_BASE) {
            return noInterface;
        }
        auto blob = reinterpret_cast<uint64_t>(params->blob);
        if (!blob || uint32_t(params->length) < 36) {
            return invalid;
        }
        if (format(nullptr, guest_load(blob, 64))) {
            return badFormat;
        }
        auto& self = current();
        auto stream = std::make_shared<Stream>();
        stream->maximum = std::min<uint32_t>(128, guest_load(blob + 16, 32));
        stream->event = guest_load(blob + 24, 64);
        if (!stream->output.open(self.host_.diagnostic())) {
            return badFormat;
        }
        *out = self.make(self.stream_, IID_STREAM);
        (*out)->stream = std::move(stream);
        return 0;
    }
    void client() {
        client_[3] = host_.method(
            "iwiii>w", +[](Object*, uint32_t type, float* x, float* y, float* z) {
                if (!x || !y || !z) {
                    return badPointer;
                }
                auto pos = position(type);
                *x = pos[0];
                *y = pos[1];
                *z = pos[2];
                return 0u;
            });
        client_[4] =
            host_.method("ii>w", +[](Object*, uint32_t* out) { return put(out, 0x1ffeu); });
        client_[5] = host_.method("ii>w", +[](Object*, uint32_t* out) { return put(out, 128u); });
        client_[6] = host_.method(
            "ii>w", +[](Object*, Object** out) {
                if (!out) {
                    return badPointer;
                }
                return put(out, current().make(current().formats_, IID_FORMATS));
            });
        client_[7] = host_.method(
            "iii>w", +[](Object*, uint64_t, uint32_t* out) { return put(out, uint32_t(period)); });
        client_[8] = host_.method("ii>w", format);
        client_[9] = host_.method("iii>w", +[](Object*, const Guid*, uint64_t) { return 0u; });
        client_[10] = host_.method("iiii>w", activate);
        formats_[3] = device_[6];
        formats_[4] = host_.method(
            "iwi>w", +[](Object*, uint32_t n, uint8_t** out) {
                if (n) {
                    return invalid;
                }
                return out ? put(out, wave(true)) : badPointer;
            });
    }
    static uint32_t begin(Object* p, uint32_t* available, uint32_t* frames) {
        if (!available || !frames) {
            return badPointer;
        }
        auto& s = *p->stream;
        std::scoped_lock lock(s.lock);
        if (s.updating) {
            return outOfOrder;
        }
        s.updating = true;
        for (auto& o : s.sources) {
            o->samples.fill(0);
        }
        *available = s.available();
        *frames = period;
        return 0;
    }
    static uint32_t end(Object* p) {
        auto& s = *p->stream;
        std::scoped_lock lock(s.lock);
        if (!s.updating) {
            return outOfOrder;
        }
        s.updating = false;
        Block block{};
        for (auto& o : s.sources) {
            o->mix(block);
        }
        std::erase_if(s.sources, [](auto& o) { return !o->active; });
        if (s.output.padding() < 8 * period) {
            s.output.push(block);
        }
        return 0;
    }
    static uint32_t channel(Object* p, uint32_t type, Object** out) {
        if (!out) {
            return badPointer;
        }
        auto& s = *p->stream;
        std::scoped_lock lock(s.lock);
        if (type == 1 && !s.available()) {
            return 0x88890103;
        }
        auto& self = current();
        auto obj = self.make(self.object_, IID_OBJECT);
        obj->stream = p->stream;
        obj->source = std::make_shared<Source>();
        obj->source->type = type;
        s.sources.push_back(obj->source);
        *out = obj;
        return 0;
    }
    static uint32_t start(Object* p) {
        auto& s = *p->stream;
        std::scoped_lock lock(s.lock);
        if (s.running) {
            return notStopped;
        }
        s.output.push(Block{});
        if (!s.output.start(current().host_)) {
            return badFormat;
        }
        s.running = true;
        if (s.event) {
            auto& host = current().host_;
            host.signalFileEvent(s.event);
            s.clock = std::jthread([&s, &host](std::stop_token stop) { s.tick(host, stop); });
        }
        return 0;
    }
    void streams() {
        stream_[3] = host_.method(
            "ii>w", +[](Object* p, uint32_t* n) {
                std::scoped_lock guard(p->stream->lock);
                return put(n, p->stream->available());
            });
        stream_[4] = host_.method(
            "iii>w", +[](Object*, uint64_t, Object** out) {
                if (out) {
                    *out = nullptr;
                }
                return noInterface;
            });
        stream_[5] = host_.method("i>w", start);
        stream_[6] = host_.method(
            "i>w", +[](Object* p) {
                auto& s = *p->stream;
                std::scoped_lock guard(s.lock);
                s.stop();
                return 0u;
            });
        stream_[7] = host_.method(
            "i>w", +[](Object* p) {
                auto& s = *p->stream;
                std::scoped_lock guard(s.lock);
                if (s.running) {
                    return notStopped;
                }
                s.output.reset();
                return 0u;
            });
        stream_[8] = host_.method("iii>w", begin);
        stream_[9] = host_.method("i>w", end);
        stream_[10] = host_.method("iwi>w", channel);
    }
    static uint32_t samples(Object* p, float** out, uint32_t* bytes) {
        if (!out || !bytes) {
            return badPointer;
        }
        std::scoped_lock guard(p->stream->lock);
        if (!p->stream->updating) {
            return outOfOrder;
        }
        *out = p->source->samples.data();
        *bytes = period * sizeof(float);
        return 0;
    }
    void objects() {
        object_[3] = host_.method("iii>w", samples);
        object_[4] = host_.method(
            "iw>w", +[](Object* p, uint32_t frames) {
                std::scoped_lock guard(p->stream->lock);
                p->source->last = frames;
                return 0u;
            });
        object_[5] = host_.method(
            "ii>w", +[](Object* p, uint32_t* out) {
                std::scoped_lock guard(p->stream->lock);
                return put(out, uint32_t(p->source->active));
            });
        object_[6] = host_.method(
            "ii>w", +[](Object* p, uint32_t* out) { return put(out, p->source->type); });
        object_[7] = host_.method(
            "ifff>w", +[](Object* p, float x, float y, float z) {
                std::scoped_lock guard(p->stream->lock);
                p->source->xyz = {x, y, z};
                return 0u;
            });
        object_[8] = host_.method(
            "if>w", +[](Object* p, float level) {
                std::scoped_lock guard(p->stream->lock);
                p->source->level = level;
                return 0u;
            });
    }

  public:
    explicit SpatialAudio(Host& host) : host_(host) {
        host.bind("CoCreateInstance", "iiwii>w", create);
        host.bind("PropVariantClear", "i>w", clear);
        enumerate();
        device();
        sharedMode();
        services();
        client();
        streams();
        objects();
        auto get = host.method("iii>w", query), add = host.method("i>w", retain),
             drop = host.method("i>w", release);
        auto bind = [&](std::span<uint64_t> table, std::string_view type) {
            table[0] = get;
            table[1] = add;
            table[2] = drop;
            host.requireMethods(table, type);
        };
        for (auto* table : {&enumerator_, &device_, &collection_, &properties_, &client_, &formats_,
                            &stream_, &object_}) {
            bind(*table, "WASAPI");
        }
        bind(shared_, "IAudioClient");
        bind(render_, "IAudioRenderClient");
        bind(clock_, "IAudioClock");
    }
    void finish() {
        std::scoped_lock lock(lock_);
        records_.clear();
    }
};
void Host::stopAudio() {
    audio_->finish();
}
std::shared_ptr<SpatialAudio> bindAudio(Host& host) {
    return std::make_shared<SpatialAudio>(host);
}
} // namespace martini::xbox
