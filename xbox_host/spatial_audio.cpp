#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <numbers>
#include <set>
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
constexpr Guid IID_CLIENT = {0x49beaaaabbf8e066ULL, 0x7fa28e852afd4d9aULL};
constexpr Guid IID_STREAM = {0x477bb423bab5f473ULL, 0x5341a032a3b5f585ULL};
constexpr Guid IID_STREAM_BASE = {0x450dc1d8feaaf403ULL, 0xa80275eecce005aaULL};
constexpr Guid IID_OBJECT = {0x46e5521bdde28967ULL, 0x1dabc82b6fbd008fULL};
constexpr Guid IID_OBJECT_BASE = {0x4efb8d4dcce0b8f2ULL, 0xe0301ccf6e3dcfa8ULL};
constexpr Guid IID_FORMATS = {0x4a22895adcdaa858ULL, 0x6d0906a5bd67eba5ULL};
constexpr uint32_t invalid = 0x80070057, badPointer = 0x80004003, noInterface = 0x80004002,
                   notStopped = 0x88890005, badFormat = 0x88890008, outOfOrder = 0x88890101;
constexpr size_t period = 480;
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
class Output {
    AudioUnit unit_ = nullptr;
    std::array<Stereo, period * 9> ring_{};
    std::atomic_uint64_t read_ = 0, write_ = 0;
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
        auto head = read_.load(std::memory_order_relaxed);
        auto count = std::min<size_t>(write_.load(std::memory_order_acquire) - head, out.size());
        for (size_t i = 0; i < count; ++i) {
            out[i] = ring_[(head + i) % ring_.size()];
        }
        std::fill(out.begin() + count, out.end(), Stereo{});
        read_.store(head + count, std::memory_order_release);
    }

  public:
    size_t padding() const {
        auto head = read_.load(std::memory_order_acquire);
        return write_.load(std::memory_order_acquire) - head;
    }
    bool open() {
        AudioComponentDescription spec{kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput,
                                       kAudioUnitManufacturer_Apple, 0, 0};
        auto component = AudioComponentFindNext(nullptr, &spec);
        if (!component || AudioComponentInstanceNew(component, &unit_)) {
            return false;
        }
        AudioStreamBasicDescription fmt{
            48000, kAudioFormatLinearPCM, kAudioFormatFlagsNativeFloatPacked, 8, 1, 8, 2, 32, 0};
        AURenderCallbackStruct cb{pull, this};
        if (AudioUnitSetProperty(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0,
                                 &fmt, sizeof fmt) ||
            AudioUnitSetProperty(unit_, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input,
                                 0, &cb, sizeof cb) ||
            AudioUnitInitialize(unit_)) {
            return false;
        }
        return true;
    }
    void push(const Block& block) {
        auto tail = write_.load(std::memory_order_relaxed);
        if (tail - read_.load(std::memory_order_acquire) + period > ring_.size()) {
            return;
        }
        std::copy(block.begin(), block.end(), ring_.begin() + tail % ring_.size());
        write_.store(tail + period, std::memory_order_release);
    }
    bool start() {
        return AudioOutputUnitStart(unit_) == noErr;
    }
    void stop() {
        AudioOutputUnitStop(unit_);
    }
    void reset() {
        read_ = 0;
        write_ = 0;
    }
    void close() {
        if (unit_) {
            stop();
            AudioUnitUninitialize(unit_);
            AudioComponentInstanceDispose(unit_);
            unit_ = nullptr;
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
struct Object {
    uint64_t* methods;
    Guid id;
    std::atomic_uint refs = 1;
    bool empty = false;
    std::shared_ptr<Stream> stream;
    std::shared_ptr<Source> source;
};
template <typename T> uint32_t put(T* out, T value) {
    if (!out) {
        return badPointer;
    }
    *out = value;
    return 0;
}
using Table = std::array<uint64_t, 11>;
struct Variant {
    uint64_t type, length;
    uint8_t* blob;
};
} // namespace
class SpatialAudio {
    Host& host_;
    Table enumerator_{}, device_{}, collection_{}, properties_{}, client_{}, formats_{}, stream_{},
        object_{};
    std::mutex lock_;
    std::map<Object*, std::unique_ptr<Object>> records_;
    std::set<uint64_t> observers_;
    static SpatialAudio& current() {
        return *ThreadEnvironment::currentHost().audio_;
    }
    Object* make(Table& methods, Guid id) {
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
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        self.records_.erase(object);
        return 0;
    }
    static uint32_t query(Object* p, const Guid* id, Object** out) {
        if (!out || !id) {
            return badPointer;
        }
        *out = nullptr;
        bool base = (*id == IID_STREAM_BASE && p->id == IID_STREAM) ||
                    (*id == IID_OBJECT_BASE && p->id == IID_OBJECT);
        if (*id != p->id && *id != IID_UNKNOWN && !base) {
            return noInterface;
        }
        retain(p);
        *out = p;
        return 0;
    }
    static uint32_t create(const Guid* cls, uint64_t outer, uint32_t, const Guid* iid,
                           Object** out) {
        if (!out || !iid || !cls) {
            return badPointer;
        }
        *out = nullptr;
        if (*cls != CLSID_ENUMERATOR) {
            return 0x80040154;
        }
        if (outer) {
            return 0x80040110;
        }
        if (*iid != IID_ENUMERATOR && *iid != IID_UNKNOWN) {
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
    template <bool add> static uint32_t observe(Object*, uint64_t observer) {
        if (!observer) {
            return badPointer;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        if constexpr (add) {
            self.observers_.insert(observer);
        } else {
            self.observers_.erase(observer);
        }
        return 0;
    }
    void enumerate() {
        enumerator_[3] = host_.method(
            "iwwi>w", +[](Object*, uint32_t flow, uint32_t mask, Object** out) {
                if (!out) {
                    return badPointer;
                }
                if (flow > 2) {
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
        enumerator_[6] = host_.method("ii>w", observe<true>);
        enumerator_[7] = host_.method("ii>w", observe<false>);
        collection_[3] = host_.method(
            "ii>w", +[](Object* p, uint32_t* n) { return put(n, uint32_t(!p->empty)); });
        collection_[4] = host_.method(
            "iwi>w", +[](Object* p, uint32_t index, Object** out) {
                return p->empty || index ? invalid : endpoint(p, 0, 0, out);
            });
    }
    static char16_t* name() {
        constexpr char16_t text[] = u"Default Output";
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
        Guid format;
        std::memcpy(&format, key, 16);
        if (format == FMTID_DEVICE || format == FMTID_INTERFACE) {
            out->type = 31;
            out->length = reinterpret_cast<uint64_t>(name());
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
                if (!out || !iid) {
                    return badPointer;
                }
                *out = nullptr;
                if (*iid != IID_CLIENT) {
                    return noInterface;
                }
                *out = current().make(current().client_, IID_CLIENT);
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
                return put(out, name());
            });
        device_[6] = properties_[3] =
            host_.method("ii>w", +[](Object*, uint32_t* out) { return put(out, 1u); });
        properties_[4] = host_.method(
            "iwi>w", +[](Object*, uint32_t i, uint8_t* k) {
                if (i || !k) {
                    return invalid;
                }
                std::memcpy(k, FMTID_DEVICE.data(), 16);
                guest_store(reinterpret_cast<uint64_t>(k) + 16, 32, 14);
                return 0u;
            });
        properties_[5] = host_.method("iii>w", property);
        properties_[6] =
            host_.method("iii>w", +[](Object*, uint64_t, uint64_t) { return 0x80070005u; });
        properties_[7] = host_.method("i>w", +[](Object*) { return 0x80070005u; });
    }
    static uint32_t format(Object*, uint64_t wave) {
        if (!wave || !guest_load(wave + 4, 32)) {
            return badFormat;
        }
        auto tag = guest_load(wave, 16);
        if (tag == 65534 && guest_load(wave + 16, 16) >= 22) {
            tag = guest_load(wave + 24, 16);
        }
        return tag == 3 && guest_load(wave + 2, 16) == 1 && guest_load(wave + 14, 16) == 32
                   ? 0
                   : badFormat;
    }
    static uint32_t activate(Object*, const Variant* params, const Guid* iid, Object** out) {
        if (!out || !params) {
            return badPointer;
        }
        *out = nullptr;
        if (!iid || (*iid != IID_STREAM && *iid != IID_STREAM_BASE)) {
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
        if (!stream->output.open()) {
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
        s.output.push({});
        if (!s.output.start()) {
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
        client();
        streams();
        objects();
        auto get = host.method("iii>w", query), add = host.method("i>w", retain),
             drop = host.method("i>w", release);
        for (auto* table : {&enumerator_, &device_, &collection_, &properties_, &client_, &formats_,
                            &stream_, &object_}) {
            (*table)[0] = get;
            (*table)[1] = add;
            (*table)[2] = drop;
            host.requireMethods(*table, "WASAPI");
        }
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
