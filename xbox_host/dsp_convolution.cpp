#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <shared_mutex>

namespace martini::xbox {
namespace {
constexpr uint32_t invalid = 0x80070057, nullOut = 0x80004003, exhausted = 0x8007000e;
#pragma pack(push, 1)
struct Description {
    uint32_t kind, options, frames, channels, length;
    const float* impulse;
};
#pragma pack(pop)
struct Command {
    float gains[2];
    const float* input;
    float* output;
    uint64_t reserved;
};
struct Status {
    uint32_t submitted = 0, completed = 0, reserved = 0, result = 0;
};
struct Device {
    uint32_t limit, active;
};
// The IR is the guest's data, not the optional synthetic convolution tail.
// Capture it once, separately from the per-stream block and output budget.
struct Capture {
    static constexpr size_t limit = 64u << 20;
    std::string prefix;
    size_t written = 0;
    static bool append(const std::string& path, std::span<const float> first,
                       std::span<const float> second = {}) {
        auto* file = std::fopen(path.c_str(), "ab");
        if (!file) {
            return false;
        }
        auto write = [&](auto data) {
            return data.empty() ||
                   std::fwrite(data.data(), 1, data.size_bytes(), file) == data.size_bytes();
        };
        bool ok = write(first) && write(second);
        return std::fclose(file) == 0 && ok;
    }
    void block(const char* suffix, std::span<const float> first,
               std::span<const float> second = {}) {
        auto bytes = first.size_bytes() + second.size_bytes();
        if (bytes > limit - written) {
            written = limit;
            return;
        }
        if (append(prefix + suffix, first, second)) {
            written += bytes;
        }
    }
    static std::optional<Capture> start(const Description& desc) {
        auto* dir = std::getenv("BAREMETAL_DUMP_DSP");
        if (!dir || !*dir) {
            return std::nullopt;
        }
        std::error_code error;
        std::filesystem::create_directories(dir, error);
        if (error) {
            return std::nullopt;
        }
        static std::atomic_uint next = 0;
        Capture capture{
            (std::filesystem::path(dir) / ("stream" + std::to_string(next++) + "_")).string()};
        if (desc.kind == 1 && desc.impulse) {
            append(capture.prefix + "ir.f32",
                   {desc.impulse, std::min<size_t>(size_t(desc.length), 1u << 24)});
        }
        return capture;
    }
    static void trace(const Description& desc) {
        if (desc.kind != 1 || !desc.impulse || !std::getenv("BAREMETAL_TRACE_DSP")) {
            return;
        }
        std::fprintf(stderr, "DSP impulse response (%u floats):", desc.length);
        for (uint32_t n = 0; n < desc.length && n < 8; ++n) {
            std::fprintf(stderr, " %.9g", desc.impulse[n]);
        }
        std::fputc('\n', stderr);
    }
};
// BareMetalVI's optional reverb uses a deterministic 100 ms response. Keep it
// independent of host audio device settings, and never enable it implicitly.
class Convolver {
    static constexpr size_t taps = 4800;
    struct Spectrum {
        std::vector<float> re, im;
        DSPSplitComplex view() {
            return {re.data(), im.data()};
        }
        explicit Spectrum(size_t n) : re(n), im(n) {}
    };
    size_t frames_, channels_, parts_, cursor_ = 0;
    vDSP_Length bits_;
    FFTSetup plan_;
    std::vector<Spectrum> bank_, history_;
    std::vector<float> previous_;
    Spectrum sum_, product_;
    void fft(Spectrum& s, FFTDirection direction) {
        auto split = s.view();
        vDSP_fft_zip(plan_, &split, 1, bits_, direction);
    }
    void filter() {
        uint32_t seed = 0x9e3779b9;
        for (size_t i = 0; i < taps; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            bank_[i / frames_].re[i % frames_] =
                (float(seed) / float(UINT32_MAX) * 2 - 1) * std::exp(-float(i) / 960.f);
        }
        for (auto& s : bank_) {
            fft(s, FFT_FORWARD);
        }
    }
    void channel(size_t c, const Command& cmd) {
        auto& next = history_[c * parts_ + cursor_];
        auto* tail = previous_.data() + c * frames_;
        std::copy_n(tail, frames_, next.re.data());
        for (size_t i = 0; i < frames_; ++i) {
            next.re[frames_ + i] = tail[i] = cmd.input[i * channels_ + c];
        }
        std::ranges::fill(next.im, 0.f);
        fft(next, FFT_FORWARD);
        std::ranges::fill(sum_.re, 0.f);
        std::ranges::fill(sum_.im, 0.f);
        auto sum = sum_.view(), product = product_.view();
        for (size_t k = 0; k < parts_; ++k) {
            auto signal = history_[c * parts_ + (cursor_ + parts_ - k) % parts_].view(),
                 ir = bank_[k].view();
            vDSP_zvmul(&signal, 1, &ir, 1, &product, 1, 2 * frames_, 1);
            vDSP_zvadd(&sum, 1, &product, 1, &sum, 1, 2 * frames_);
        }
        fft(sum_, FFT_INVERSE);
        float scale = cmd.gains[c] / float(2 * frames_);
        vDSP_vsmul(sum_.re.data() + frames_, 1, &scale, cmd.output + c, channels_, frames_);
    }

  public:
    Convolver(size_t frames, size_t channels)
        : frames_(frames), channels_(channels), parts_((taps + frames - 1) / frames),
          bits_(std::countr_zero(frames * 2)), plan_(vDSP_create_fftsetup(bits_, kFFTRadix2)),
          bank_(parts_, Spectrum(2 * frames)), history_(parts_ * channels, Spectrum(2 * frames)),
          previous_(frames * channels), sum_(2 * frames), product_(2 * frames) {
        if (plan_) {
            filter();
        }
    }
    bool ready() const {
        return plan_;
    }
    Convolver(const Convolver&) = delete;
    Convolver& operator=(const Convolver&) = delete;
    ~Convolver() {
        if (plan_) {
            vDSP_destroy_fftsetup(plan_);
        }
    }
    void process(const Command& cmd) {
        for (size_t c = 0; c < channels_; ++c) {
            channel(c, cmd);
        }
        cursor_ = (cursor_ + 1) % parts_;
    }
};
} // namespace
class DspConvolution {
    struct Stream {
        std::shared_ptr<Device> parent;
        size_t samples;
        std::unique_ptr<Convolver> filter;
        Status status{};
        std::mutex lock;
        std::optional<Capture> capture;
        bool configured = false;
        void process(const Command& cmd) {
            if (capture) {
                std::span<const float> input;
                if (cmd.input) {
                    input = {cmd.input, samples};
                }
                capture->block("blocks.f32", cmd.gains, input);
            }
            if (!cmd.output) {
                return;
            }
            if (cmd.input && filter && (configured || std::getenv("BAREMETAL_GUESS_DSP"))) {
                filter->process(cmd);
            } else {
                std::fill_n(cmd.output, samples, 0.f);
            }
            if (capture) {
                capture->block("out.f32", {cmd.output, samples});
            }
        }
    };
    std::shared_mutex lock_;
    std::map<Device*, std::shared_ptr<Device>> devices_;
    std::map<Stream*, std::unique_ptr<Stream>> streams_;
    static DspConvolution& current() {
        return *ThreadEnvironment::currentHost().dsp_;
    }
    static uint32_t connect(uint64_t base, uint32_t bytes, uint32_t seconds, uint32_t limit,
                            uint32_t channels, Device** out) {
        if (!base || bytes < 65536 || bytes > 0x1f400000 || seconds > 128 || limit > 256 ||
            channels > 2) {
            return invalid;
        }
        if (!out) {
            return nullOut;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto dev = std::make_shared<Device>(limit, 0u);
        *out = dev.get();
        self.devices_.emplace(*out, dev);
        return 0;
    }
    static bool valid(const Description& desc) {
        if ((desc.options & 10) && desc.channels != 2) {
            return false;
        }
        if (desc.kind == 1) {
            return desc.channels >= 1 && desc.channels <= 2 && !(desc.options & 4) &&
                   (desc.frames == 512 || desc.frames == 1024);
        }
        return desc.channels == 1 &&
               (desc.frames == 512 || desc.frames == 1024 || desc.frames == 2048);
    }
    static uint32_t activate(Device* dev, const Description* desc, Status** status, Stream** out) {
        if (!status || !out) {
            return nullOut;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto found = self.devices_.find(dev);
        if (found == self.devices_.end() || !desc || !valid(*desc)) {
            return invalid;
        }
        Capture::trace(*desc);
        auto capture = Capture::start(*desc);
        if (dev->active >= dev->limit) {
            return exhausted;
        }
        auto stream = std::make_unique<Stream>();
        stream->parent = found->second;
        stream->samples = desc->frames * desc->channels;
        stream->capture = std::move(capture);
        // Keep Martini's activation setting in addition to the reference's
        // per-command switch. Silence remains the default in both cases.
        const char* guess = std::getenv("MARTINI_GUESS_DSP");
        stream->configured = guess && std::string_view(guess) == "1";
        if (desc->kind == 1) {
            stream->filter =
                std::make_unique<Convolver>(size_t(desc->frames), size_t(desc->channels));
            if (!stream->filter->ready()) {
                return exhausted;
            }
        }
        ++dev->active;
        *status = &stream->status;
        *out = stream.get();
        self.streams_.emplace(*out, std::move(stream));
        return 0;
    }
    static uint32_t submit(Stream* stream, const Command* cmd, uint32_t* ticket) {
        auto& self = current();
        std::shared_lock guard(self.lock_);
        if (!cmd || !self.streams_.contains(stream)) {
            return invalid;
        }
        std::scoped_lock lock(stream->lock);
        stream->process(*cmd);
        auto& s = stream->status;
        auto value = std::atomic_ref(s.submitted).fetch_add(1, std::memory_order_relaxed) + 1;
        std::atomic_ref(s.result).store(0, std::memory_order_relaxed);
        std::atomic_ref(s.completed).store(value, std::memory_order_release);
        if (ticket) {
            *ticket = value;
        }
        return 0;
    }
    static uint32_t deactivate(Stream* stream) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.streams_.contains(stream)) {
            return invalid;
        }
        --stream->parent->active;
        self.streams_.erase(stream);
        return 0;
    }

  public:
    explicit DspConvolution(Host& host) {
        host.bind("XDspConnectWithMaximumStreamLimit", "iwwwwi>w", connect);
        host.bind(
            "XDspDisconnect", "i>w", +[](Device* dev) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                return self.devices_.erase(dev) ? 0u : invalid;
            });
        host.bind("XDspActivate", "iiii>w", activate);
        host.bind("XDspDeactivate", "i>w", deactivate);
        host.bind("XDspSubmitCommand", "iii>w", submit);
    }
};
std::shared_ptr<DspConvolution> bindDsp(Host& host) {
    return std::make_shared<DspConvolution>(host);
}
} // namespace martini::xbox
