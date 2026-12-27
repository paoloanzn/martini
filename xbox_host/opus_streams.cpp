#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <opus/opus.h>
#include <shared_mutex>

namespace martini::xbox {
namespace {
constexpr uint32_t invalid = 0x80070057, exhausted = 0x8007000e, queueFull = 0x8ac81000,
                   empty = 0x8ac81001, badCommand = 0x8ac81002, badStream = 0x8ac81003,
                   active = 0x8ac81005, badPacket = 0x8ac81008;
struct Configuration {
    uint32_t process, streams, depth, bytes, frames, options;
};
struct Allocation {
    void* memory;
    uint64_t event;
};
#pragma pack(push, 1)
struct Command {
    uint32_t kind, stream, sequence, options;
    uint64_t context;
};
struct Packet {
    Command id;
    float ramp, pitch;
    uint32_t first, count, inputSize;
    const uint8_t* input;
    uint32_t outputSize;
    uint8_t* output;
};
struct Result {
    Command id;
    uint32_t state;
    uint64_t extra, usec;
    uint32_t error, frames, outputSize;
    uint8_t* output;
    float pitch;
    uint32_t inputSize;
    const uint8_t* input;
};
#pragma pack(pop)
static_assert(sizeof(Command) == 24 && sizeof(Packet) == 64 && sizeof(Result) == 80);
struct Stream {
    uint32_t outstanding = 0, channels = 0;
    std::unique_ptr<OpusDecoder, decltype(&opus_decoder_destroy)> decoder{nullptr,
                                                                          opus_decoder_destroy};
    uint32_t start(uint32_t n) {
        if (decoder) {
            return active;
        }
        if (!n || n > 2) {
            return invalid;
        }
        int status = 0;
        decoder.reset(opus_decoder_create(48000, n, &status));
        if (!decoder) {
            return invalid;
        }
        channels = n;
        return 0;
    }
};
} // namespace
class OpusStreams {
    Host& host_;
    struct Connection {
        std::mutex lock;
        std::unique_ptr<void, decltype(&std::free)> memory{nullptr, std::free};
        uint64_t event = 0;
        uint32_t options = 0, depth = 0, submitted = 0, consumed = 0;
        std::vector<Stream> streams;
        std::deque<Result> ready;
        std::array<float, 11520> samples;
        void copy(const Packet& packet, uint32_t channels, uint32_t first, uint32_t count) {
            auto in = samples.data() + first * channels;
            if ((options & 4) && channels == 2) {
                for (size_t i = 0; i < count; ++i) {
                    std::memcpy(packet.output + 4 * i, &in[2 * i], 4);
                    std::memcpy(packet.output + 4 * (count + i), &in[2 * i + 1], 4);
                }
            } else {
                std::memcpy(packet.output, in, 4 * count * channels);
            }
        }
        uint32_t process(Stream& stream, const Packet& packet, Result& result) {
            if (!stream.decoder) {
                return badStream;
            }
            result.input = packet.input;
            result.inputSize = packet.inputSize;
            result.output = packet.output;
            if (!packet.input || !packet.output || !packet.inputSize ||
                packet.inputSize > INT32_MAX) {
                return invalid;
            }
            auto n = opus_decode_float(stream.decoder.get(), packet.input, packet.inputSize,
                                       samples.data(), 5760, 0);
            if (n < 0) {
                return badPacket;
            }
            uint32_t first = std::min(uint32_t(n), uint32_t(packet.first));
            auto frames =
                std::min({n - first, packet.count, packet.outputSize / (4 * stream.channels)});
            copy(packet, stream.channels, first, frames);
            result.frames = frames;
            result.outputSize = 4 * stream.channels * frames;
            return 0;
        }
        uint32_t command(const Command* id, uint32_t* total) {
            if (id->stream >= streams.size()) {
                return badStream;
            }
            auto& stream = streams[id->stream];
            if (stream.outstanding >= depth) {
                return queueFull;
            }
            Result result{};
            result.id = *id;
            result.pitch = 1.0f;
            switch (id->kind) {
            case 1:
                result.error = stream.start(guest_load(reinterpret_cast<uint64_t>(id + 1), 32));
                break;
            case 2:
                stream.decoder.reset();
                break;
            case 3: {
                Packet packet;
                std::memcpy(&packet, id, sizeof packet);
                result.error = process(stream, packet, result);
                break;
            }
            case 4:
                break;
            case 5:
                if (stream.decoder) {
                    opus_decoder_ctl(stream.decoder.get(), OPUS_RESET_STATE);
                }
                break;
            default:
                return badCommand;
            }
            ++stream.outstanding;
            ++submitted;
            ready.push_back(result);
            if (total) {
                *total = submitted;
            }
            return 0;
        }
    };
    // Keep a connection and its event alive through publication, without
    // serializing independent connections behind a packet decode.
    std::shared_mutex lock_;
    std::map<Connection*, std::unique_ptr<Connection>> connections_;
    static OpusStreams& current() {
        return *ThreadEnvironment::currentHost().opus_;
    }
    static uint32_t connect(const Configuration* config, Allocation* allocation, Connection** out) {
        if (!config || !allocation || !out) {
            return invalid;
        }
        auto c = *config;
        if (c.streams < 1 || c.streams > 500 || c.depth < 1 || c.depth > 16 || !c.bytes) {
            return invalid;
        }
        if (c.process != 1) {
            return 0x80004001;
        }
        if (c.frames) {
            return invalid;
        }
        auto& self = current();
        auto value = std::make_unique<Connection>();
        value->streams.resize(c.streams);
        value->depth = c.depth;
        value->options = c.options;
        value->memory.reset(std::calloc(c.bytes, 1));
        if (!value->memory) {
            return exhausted;
        }
        if (c.options & 8) {
            value->event = self.host_.createAutoEvent();
            if (!value->event) {
                return exhausted;
            }
        }
        std::scoped_lock lock(self.lock_);
        *allocation = {value->memory.get(), value->event};
        *out = value.get();
        self.connections_.emplace(*out, std::move(value));
        return 0;
    }
    static uint32_t disconnect(Connection* c) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.connections_.contains(c)) {
            return invalid;
        }
        if (c->event) {
            self.host_.closeEvent(c->event);
        }
        self.connections_.erase(c);
        return 0;
    }
    static uint32_t enqueue(Connection* c, const Command* id, uint32_t* total) {
        auto& self = current();
        std::shared_lock guard(self.lock_);
        if (!self.connections_.contains(c) || !id) {
            return invalid;
        }
        bool signal = (id->options & 1) && c->event;
        std::unique_lock lock(c->lock);
        auto code = c->command(id, total);
        lock.unlock();
        if (!code && signal) {
            self.host_.signalFileEvent(c->event);
        }
        return code;
    }
    static uint32_t dequeue(Connection* c, Result* result) {
        auto& self = current();
        std::shared_lock guard(self.lock_);
        if (!self.connections_.contains(c) || !result) {
            return invalid;
        }
        std::scoped_lock lock(c->lock);
        if (c->ready.empty()) {
            return empty;
        }
        *result = c->ready.front();
        --c->streams[result->id.stream].outstanding;
        ++c->consumed;
        c->ready.pop_front();
        return 0;
    }
    static uint32_t count(Connection* c, uint32_t* total) {
        auto& self = current();
        std::shared_lock guard(self.lock_);
        if (!self.connections_.contains(c)) {
            return 0;
        }
        std::scoped_lock lock(c->lock);
        if (total) {
            *total = c->consumed;
        }
        return c->ready.size();
    }

  public:
    explicit OpusStreams(Host& host) : host_(host) {
        host.bind("XApuConnect", "iii>w", connect);
        host.bind("XApuDisconnect", "i>w", disconnect);
        host.bind("XApuEnqueueCommand", "iii>w", enqueue);
        host.bind("XApuDequeueResult", "ii>w", dequeue);
        host.bind("XApuGetResultCount", "ii>w", count);
    }
};
std::shared_ptr<OpusStreams> bindOpus(Host& host) {
    return std::make_shared<OpusStreams>(host);
}
} // namespace martini::xbox
