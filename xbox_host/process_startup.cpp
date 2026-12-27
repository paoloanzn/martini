#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <set>
#include <thread>
#include <unistd.h>
#include <utility>

namespace martini::xbox {
namespace {
struct SystemTime {
    uint16_t year, month, weekday, day, hour, minute, second, millisecond;
};
void fileTime(uint64_t* out) {
    using namespace std::chrono;
    auto ns = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
    *out = 116444736000000000ULL + ns / 100;
}
void calendar(SystemTime* out, bool local) {
    using namespace std::chrono;
    auto now = system_clock::now();
    auto second = floor<seconds>(now);
    auto time = system_clock::to_time_t(second);
    tm fields{};
    if (local) {
        localtime_r(&time, &fields);
    } else {
        gmtime_r(&time, &fields);
    }
    *out = {uint16_t(fields.tm_year + 1900),
            uint16_t(fields.tm_mon + 1),
            uint16_t(fields.tm_wday),
            uint16_t(fields.tm_mday),
            uint16_t(fields.tm_hour),
            uint16_t(fields.tm_min),
            uint16_t(fields.tm_sec),
            uint16_t(duration_cast<milliseconds>(now - second).count())};
}
constexpr uint64_t ticksPerSecond = 10000000;
constexpr auto epoch = std::chrono::sys_days(std::chrono::January / 1 / 1601);
uint32_t invalidTime() {
    ThreadEnvironment::setError(87);
    return 0;
}
uint32_t toFileTime(const SystemTime* in, uint64_t* out) {
    using namespace std::chrono;
    if (!in || !out || in->year < 1601 || in->year > 30827 || in->hour >= 24 || in->minute >= 60 ||
        in->second >= 60 || in->millisecond >= 1000) {
        return invalidTime();
    }
    year_month_day date{year(in->year), month(in->month), day(in->day)};
    if (!date.ok()) {
        return invalidTime();
    }
    auto delta = sys_days(date) - epoch + hours(in->hour) + minutes(in->minute) +
                 seconds(in->second) + milliseconds(in->millisecond);
    *out = delta.count() * 10000;
    return 1;
}
uint32_t fromFileTime(const uint64_t* in, SystemTime* out) {
    using namespace std::chrono;
    if (!in || !out || *in > INT64_MAX) {
        return invalidTime();
    }
    auto value = epoch + milliseconds(*in / 10000);
    auto date = floor<days>(value);
    year_month_day fields(date);
    hh_mm_ss clock(value - date);
    *out = {uint16_t(int(fields.year())),         uint16_t(unsigned(fields.month())),
            uint16_t(weekday(date).c_encoding()), uint16_t(unsigned(fields.day())),
            uint16_t(clock.hours().count()),      uint16_t(clock.minutes().count()),
            uint16_t(clock.seconds().count()),    uint16_t(clock.subseconds().count())};
    return 1;
}
uint32_t offsetTime(const uint64_t* in, uint64_t* out, bool local) {
    if (!in || !out || *in > INT64_MAX) {
        return invalidTime();
    }
    constexpr int64_t unixSeconds = 11644473600;
    time_t when = int64_t(*in / ticksPerSecond) - unixSeconds;
    tm fields{};
    if (local) {
        if (!localtime_r(&when, &fields)) {
            return invalidTime();
        }
        when += fields.tm_gmtoff;
    } else {
        if (!gmtime_r(&when, &fields)) {
            return invalidTime();
        }
        fields.tm_isdst = -1;
        when = mktime(&fields);
    }
    if (when < -unixSeconds) {
        return invalidTime();
    }
    *out = (when + unixSeconds) * ticksPerSecond + *in % ticksPerSecond;
    return 1;
}
void bindDates(Host& host) {
    host.bind("SystemTimeToFileTime", "ii>w", toFileTime);
    host.bind("FileTimeToSystemTime", "ii>w", fromFileTime);
    host.bind(
        "FileTimeToLocalFileTime", "ii>w",
        +[](const uint64_t* in, uint64_t* out) { return offsetTime(in, out, true); });
    host.bind(
        "LocalFileTimeToFileTime", "ii>w",
        +[](const uint64_t* in, uint64_t* out) { return offsetTime(in, out, false); });
}
uint32_t cpuFeature(unsigned feature) {
    constexpr std::array supported = {6u,  8u,  10u, 12u, 13u, 14u, 17u,
                                      28u, 36u, 37u, 38u, 39u, 40u};
    return std::ranges::binary_search(supported, feature);
}
// Windows startup calls an array of guest addresses, not host function pointers.
int runInitializers(const uint64_t* first, const uint64_t* end, bool checkStatus) {
    auto& host = ThreadEnvironment::currentHost();
    for (auto at = first; at < end; ++at) {
        if (!*at) {
            continue;
        }
        auto value = host.invokeAddress(*at);
        if (!value) {
            return -1;
        }
        if (checkStatus && uint32_t(value->r[0])) {
            return int32_t(value->r[0]);
        }
    }
    return 0;
}
struct ExitTable {
    uint64_t* first;
    uint64_t* last;
    uint64_t* end;
};
int initialize(ExitTable* table) {
    if (!table) {
        return -1;
    }
    if (!table->first && !table->last) {
        table->end = nullptr;
    }
    return 0;
}
int append(ExitTable* table, uint64_t callback) {
    if (!table) {
        return -1;
    }
    if (table->last == table->end) {
        auto count = table->first ? size_t(table->end - table->first) : 0;
        if (count > SIZE_MAX / 16) {
            return -1;
        }
        size_t capacity = std::max(size_t(8), count * 2);
        auto* next = static_cast<uint64_t*>(std::realloc(table->first, capacity * 8));
        if (!next) {
            return -1;
        }
        *table = {next, next + count, next + capacity};
    }
    *table->last++ = callback;
    return 0;
}
int execute(ExitTable* table) {
    if (!table) {
        return -1;
    }
    auto& host = ThreadEnvironment::currentHost();
    while (table->last && table->last > table->first) {
        auto callback = *--table->last;
        if (callback && !host.invokeAddress(callback)) {
            return -1;
        }
    }
    std::free(table->first);
    *table = {};
    return 0;
}
unsigned cpuCount() {
    return std::clamp(std::thread::hardware_concurrency(), 1u, 64u);
}
using Topology = std::vector<uint8_t>;
uint64_t record(Topology& result, unsigned type, unsigned size) {
    auto old = result.size();
    result.resize(old + size);
    auto at = reinterpret_cast<uint64_t>(result.data() + old);
    guest_store(at, 32, type);
    guest_store(at + 4, 32, size);
    return at;
}
void processor(Topology& result, unsigned type, uint64_t mask) {
    auto at = record(result, type, 48);
    guest_store(at + 30, 16, 1);
    guest_store(at + 32, 64, mask);
}
void group(Topology& result, unsigned count, uint64_t mask) {
    auto at = record(result, 4, 80);
    guest_store(at + 8, 16, 1);
    guest_store(at + 10, 16, 1);
    guest_store(at + 32, 8, count);
    guest_store(at + 33, 8, count);
    guest_store(at + 72, 64, mask);
}
uint32_t sendTopology(const Topology& result, void* out, uint32_t* length) {
    if (!length || result.empty()) {
        ThreadEnvironment::setError(87);
        return 0;
    }
    auto capacity = *length;
    *length = uint32_t(result.size());
    if (!out || capacity < result.size()) {
        ThreadEnvironment::setError(122);
        return 0;
    }
    std::memcpy(out, result.data(), result.size());
    return 1;
}
uint32_t logical(void* out, uint32_t* length) {
    unsigned n = cpuCount();
    Topology data((n + 1) * 32);
    auto p = reinterpret_cast<uint64_t>(data.data());
    for (unsigned i = 0; i < n; ++i) {
        guest_store(p + 32 * i, 64, 1ULL << i);
    }
    guest_store(p + 32 * n, 64, UINT64_MAX >> (64 - n));
    guest_store(p + 32 * n + 8, 32, 3);
    return sendTopology(data, out, length);
}
uint32_t logicalEx(unsigned relation, void* out, uint32_t* length) {
    auto n = cpuCount();
    uint64_t mask = UINT64_MAX >> (64 - n);
    Topology data;
    auto include = [&](unsigned type) { return relation == type || relation == 0xffff; };
    if (include(0)) {
        for (unsigned i = 0; i < n; i++) {
            processor(data, 0, 1ULL << i);
        }
    }
    if (include(1)) {
        processor(data, 1, mask);
    }
    if (include(3)) {
        processor(data, 3, mask);
    }
    if (include(4)) {
        group(data, n, mask);
    }
    return sendTopology(data, out, length);
}
void systemInfo(void* dest) {
    struct Info {
        uint32_t arch, page;
        uint64_t min, max, mask;
        uint32_t cpus, type, granularity, level;
    };
    static_assert(sizeof(Info) == 48);
    auto count = std::clamp(std::thread::hardware_concurrency(), 1u, 64u);
    Info info{9, 4096, 65536, 0x7ffffffeffff, UINT64_MAX >> (64 - count), count, 8664, 65536, 0x17};
    std::memcpy(dest, &info, sizeof info);
}
void stop(uint32_t status) {
    ThreadEnvironment::currentHost().requestExit(status);
}
uint32_t terminateProcess(uint64_t process, uint32_t status) {
    if (process != UINT64_MAX) {
        ThreadEnvironment::setError(6);
        return 0;
    }
    stop(status);
    return 1;
}
uint32_t debugger() {
    // BeingDebugged is the guest's PEB flag, not the state of the macOS host.
    return guest_load(guest_load(Binding::caller().gs + 0x60, 64) + 2, 8) != 0;
}
// The guest gets a read-only console registry, never the host's preferences.
constexpr uint64_t machine = 0xffffffff80000002ULL, oem = 0x79000001;
bool named(const char16_t* text, std::u16string_view expected) {
    if (!text) {
        return false;
    }
    auto upper = [](char16_t ch) { return ch >= u'a' && ch <= u'z' ? ch - 32 : int(ch); };
    return std::ranges::equal(std::u16string_view(text), expected, {}, upper, upper);
}
int openKey(uint64_t parent, const char16_t* sub, uint64_t* out) {
    if (parent != machine || !out ||
        !named(sub, u"Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM")) {
        return 2;
    }
    *out = oem;
    return 0;
}
int queryValue(uint64_t key, const char16_t* name, uint64_t, uint32_t* type, void* value,
               uint32_t* length) {
    if (key != oem || !named(name, u"ConsoleMode")) {
        return 2;
    }
    if (type) {
        *type = 4;
    }
    if (!length) {
        return 0;
    }
    uint32_t capacity = *length;
    *length = 4;
    if (!value) {
        return 0;
    }
    if (capacity < 4) {
        return 234;
    }
    auto console = ThreadEnvironment::currentHost().runtime().console();
    std::memcpy(value, &console, sizeof console);
    return 0;
}
void bindRegistry(Host& host) {
    host.bind("RegOpenKeyW", "iii>w", openKey);
    host.bind(
        "RegOpenKeyExW", "iiwwi>w",
        +[](uint64_t parent, const char16_t* sub, unsigned, unsigned, uint64_t* out) {
            return openKey(parent, sub, out);
        });
    host.bind("RegQueryValueExW", "iiiiii>w", queryValue);
    host.bind(
        "RegCloseKey", "i>w", +[](uint64_t key) { return key == oem || key == machine ? 0 : 6; });
}
void bindTermination(Host& host) {
    host.bind("GetLogicalProcessorInformationEx", "wii>w", logicalEx);
    host.bind("GetLogicalProcessorInformation", "ii>w", logical);
    host.bind("GetNativeSystemInfo", "i>v", systemInfo);
    host.bind("GetSystemInfo", "i>v", systemInfo);
    host.bind("IsDebuggerPresent", ">w", debugger);
    host.bind("TerminateProcess", "iw>w", terminateProcess);
    host.bind("ExitProcess", "w>v", stop);
    host.bind("_exit", "w>v", stop);
    host.bind("abort", ">v", +[] { stop(3); });
}
// x64 SLIST_HEADER stores depth in the low word and a sequence above it;
// the upper quadword holds the 16-byte-aligned head. Use one transaction for
// the header and the link so a concurrently removed entry cannot be freed
// while another caller is reading its successor.
struct alignas(16) Header {
    uint64_t stamp, head;
};
std::mutex lists;
uint64_t push(Header* h, uint64_t node) {
    std::scoped_lock guard(lists);
    auto previous = h->head & ~15ULL;
    guest_store(node, 64, previous);
    h->head = node;
    h->stamp = ((h->stamp + 65536) & ~65535ULL) | uint16_t(h->stamp + 1);
    return previous;
}
uint64_t pop(Header* h) {
    std::scoped_lock guard(lists);
    auto node = h->head & ~15ULL;
    if (node) {
        h->head = guest_load(node, 64);
        h->stamp = (h->stamp & ~65535ULL) | uint16_t(h->stamp - 1);
    }
    return node;
}
uint64_t flush(Header* h) {
    std::scoped_lock guard(lists);
    auto first = h->head & ~15ULL;
    h->head = 0;
    h->stamp &= ~65535ULL;
    return first;
}
uint16_t depth(Header* h) {
    std::scoped_lock guard(lists);
    return uint16_t(h->stamp);
}
void bindClock(Host& host) {
    bindRegistry(host);
    bindDates(host);
    host.bind("GetSystemTimeAsFileTime", "i>v", fileTime);
    host.bind("GetSystemTimePreciseAsFileTime", "i>v", fileTime);
    host.bind("GetSystemTime", "i>v", +[](SystemTime* out) { calendar(out, false); });
    host.bind("GetLocalTime", "i>v", +[](SystemTime* out) { calendar(out, true); });
    host.bind("IsProcessorFeaturePresent", "w>w", cpuFeature);
    host.bind("InterlockedPushEntrySList", "ii>i", push);
    host.bind("InterlockedPopEntrySList", "i>i", pop);
    host.bind("InterlockedFlushSList", "i>i", flush);
    host.bind("QueryDepthSList", "i>h", depth);
    host.bind("InitializeSListHead", "i>v", +[](void* out) { std::memset(out, 0, 16); });
    host.bind(
        "GetStartupInfoW", "i>v", +[](uint32_t* info) {
            std::memset(info, 0, 104);
            *info = 104;
        });
    host.bind(
        "GetProcessId", "i>w", +[](uint64_t id) {
            if (id != UINT64_MAX) {
                ThreadEnvironment::setError(6);
                return 0u;
            }
            return uint32_t(getpid());
        });
    host.bind("GetCurrentProcess", ">i", +[]() { return UINT64_MAX; });
    host.bind("GetCurrentThread", ">i", +[]() { return UINT64_MAX - 1; });
}
} // namespace
extern thread_local int guestErrno;
void flushGuestStreams();
class ExceptionDispatch;
std::shared_ptr<ExceptionDispatch> makeExceptionDispatch();
class ProcessStartup {
    std::shared_ptr<ExceptionDispatch> exceptions_ = makeExceptionDispatch();
    std::vector<uint64_t> pending_, quick_;
    std::atomic<uint64_t> threadExit_{};
    std::mutex lock_;
    std::atomic<uint64_t> invalid_{}, pure_{}, math_{};
    std::atomic<uint64_t> newHandler_{}, terminate_{};
    uint64_t cookie_ = uint64_t(arc4random()) << 32 | arc4random();
    static ProcessStartup& current() {
        return *ThreadEnvironment::currentHost().startup;
    }
    static int record(uint64_t callback, bool quick) {
        if (!callback) {
            badParameter(22);
            return -1;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        (quick ? self.quick_ : self.pending_).push_back(callback);
        return 0;
    }
    void drain(std::vector<uint64_t>& callbacks) {
        auto& host = ThreadEnvironment::currentHost();
        // Guest code may register another handler or wait for a worker that does.
        for (;;) {
            uint64_t callback;
            {
                std::scoped_lock guard(lock_);
                if (callbacks.empty()) {
                    return;
                }
                callback = callbacks.back();
                callbacks.pop_back();
            }
            if (!host.invokeAddress(callback)) {
                return;
            }
        }
    }
    static void finish() {
        auto& self = current();
        if (auto tls = self.threadExit_.exchange(0)) {
            auto& host = ThreadEnvironment::currentHost();
            // The executable TLS destructor receives DLL_PROCESS_DETACH.
            if (!host.invokeAddress(tls, std::array<uint64_t, 3>{0, 0, 0})) {
                host.requestExit(0xc0000142);
                return;
            }
        }
        self.drain(self.pending_);
        flushGuestStreams();
    }
    static void bindExit(Host& host) {
        host.bind("_initialize_onexit_table", "i>w", initialize);
        host.bind("_register_onexit_function", "ii>w", append);
        host.bind("_execute_onexit_table", "i>w", execute);
        for (auto name : {"_crt_atexit", "atexit"}) {
            host.bind(name, "i>w", +[](uint64_t f) { return record(f, false); });
        }
        for (auto name : {"_crt_at_quick_exit", "at_quick_exit"}) {
            host.bind(name, "i>w", +[](uint64_t f) { return record(f, true); });
        }
        host.bind("_onexit", "i>i", +[](uint64_t f) { return record(f, false) ? 0 : f; });
        host.bind(
            "_register_thread_local_exe_atexit_callback", "i>v",
            +[](uint64_t tls) { current().threadExit_ = tls; });
        host.bind("_cexit", ">v", finish);
        host.bind("_c_exit", ">v", +[] {});
        host.bind(
            "exit", "w>v", +[](uint32_t status) {
                finish();
                stop(status);
            });
        host.bind(
            "quick_exit", "w>v", +[](uint32_t status) {
                auto& self = current();
                self.drain(self.quick_);
                stop(status);
            });
    }
    static int newHandler(uint64_t size) {
        auto callback = current().newHandler_.load();
        if (!callback) {
            return 0;
        }
        auto result = ThreadEnvironment::currentHost().invokeAddress(callback, std::array{size});
        return result && uint32_t(result->r[0]) != 0;
    }
    static void terminate() {
        auto callback = current().terminate_.load();
        if (callback) {
            ThreadEnvironment::currentHost().invokeAddress(callback);
        }
        stop(3);
    }
    static void invalid() {
        badParameter(22);
    }
    std::set<uint64_t> randomHandles_;
    uint64_t nextRandom_ = 0x60000000;
    static uint32_t openRandom(uint64_t* out, const char16_t* algorithm,
                               const char16_t* implementation, uint32_t flags) {
        if (!out || !algorithm || flags) {
            return 0xc000000d;
        }
        if (std::u16string_view(algorithm) != u"RNG" ||
            (implementation &&
             std::u16string_view(implementation) != u"Microsoft Primitive Provider")) {
            return 0xc0000225;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        *out = self.nextRandom_++;
        self.randomHandles_.insert(*out);
        return 0;
    }
    static uint32_t randomBytes(uint64_t handle, void* out, uint32_t bytes, uint32_t flags) {
        if ((!out && bytes) || (flags & ~3u) || (handle && (flags & 2))) {
            return 0xc000000d;
        }
        if (!(flags & 2)) {
            auto& self = current();
            std::scoped_lock lock(self.lock_);
            if (!self.randomHandles_.contains(handle)) {
                return 0xc0000008;
            }
        }
        if (bytes) {
            arc4random_buf(out, bytes);
        }
        return 0;
    }
    static void bindRandom(Host& host) {
        host.bind("BCryptOpenAlgorithmProvider", "iiiw>w", openRandom);
        host.bind("BCryptGenRandom", "iiww>w", randomBytes);
        host.bind(
            "BCryptCloseAlgorithmProvider", "iw>w", +[](uint64_t handle, uint32_t flags) {
                if (flags) {
                    return 0xc000000du;
                }
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                return self.randomHandles_.erase(handle) ? 0u : 0xc0000008u;
            });
    }
    unsigned mediaReferences_ = 0;
    static uint32_t unsupportedMedia(uint64_t* out) {
        if (out) {
            *out = 0;
        }
        return 0xc00d36c4; // MF_E_UNSUPPORTED_BYTESTREAM_TYPE
    }
    static void bindMedia(Host& host) {
        // BareMetalVI's macOS host provides the platform clock but no media
        // objects. A failed HRESULT lets the guest skip unsupported playback.
        host.bind(
            "MFStartup", "ww>w", +[](uint32_t, uint32_t) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                ++self.mediaReferences_;
                return 0u;
            });
        host.bind(
            "MFShutdown", ">w", +[] {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                if (self.mediaReferences_) {
                    --self.mediaReferences_;
                }
                return 0u;
            });
        host.bind(
            "MFGetSystemTime", ">i", +[] {
                uint64_t ticks;
                fileTime(&ticks);
                return ticks;
            });
        host.bind("MFCreateMediaType", "i>w", unsupportedMedia);
        host.bind("MFCreateSourceResolver", "i>w", unsupportedMedia);
        host.bind(
            "MFCreateAttributes", "iw>w",
            +[](uint64_t* out, uint32_t) { return unsupportedMedia(out); });
        for (auto name : {"MFCreateSourceReaderFromMediaSource", "MFCreateSourceReaderFromURL",
                          "MFCreateSourceReaderFromByteStream"}) {
            host.bind(
                name, "iii>w",
                +[](uint64_t, uint64_t, uint64_t* out) { return unsupportedMedia(out); });
        }
    }
    // These are Windows signal numbers and guest targets, never Darwin signals.
    std::array<uint64_t, 32> signals_{};
    static bool validSignal(int signal) {
        constexpr std::array supported{2, 4, 6, 8, 11, 15, 21, 22};
        if (std::ranges::contains(supported, signal)) {
            return true;
        }
        guestErrno = 22;
        return false;
    }
    static uint64_t setSignal(int signal, uint64_t handler) {
        if (!validSignal(signal)) {
            return UINT64_MAX;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return std::exchange(self.signals_[signal], handler);
    }
    static int raiseSignal(int signal) {
        if (!validSignal(signal)) {
            return -1;
        }
        auto& self = current();
        uint64_t handler;
        {
            std::scoped_lock guard(self.lock_);
            if (self.signals_[signal] == 1) { // SIG_IGN persists across raises.
                return 0;
            }
            handler = std::exchange(self.signals_[signal], 0);
        }
        if (!handler) {
            stop(3);
            return 0;
        }
        ThreadEnvironment::currentHost().invokeAddress(handler, std::array{uint64_t(signal)});
        return 0;
    }
    static void bindFailure(Host& host) {
        host.bind("signal", "wi>i", setSignal);
        host.bind("raise", "w>w", raiseSignal);
        host.bind("_getpid", ">w", +[] { return getpid(); });
        host.bind("_set_abort_behavior", "ww>w", +[](uint32_t, uint32_t) { return 0u; });
        host.bind("_set_error_mode", "w>w", +[](int) { return 0; });
        for (auto name : {"_wassert", "_assert"}) {
            host.bind(name, "iiw>v", +[](uint64_t, uint64_t, uint32_t) { stop(3); });
        }
        // Both spellings access the same per-process slot in the reference host.
        for (auto name :
             {"_set_invalid_parameter_handler", "_set_thread_local_invalid_parameter_handler"}) {
            host.bind(name, "i>i", +[](uint64_t f) { return current().invalid_.exchange(f); });
        }
        for (auto name :
             {"_get_invalid_parameter_handler", "_get_thread_local_invalid_parameter_handler"}) {
            host.bind(name, ">i", +[] { return current().invalid_.load(); });
        }
        host.bind(
            "_invalid_parameter", "iiiwi>v",
            +[](uint64_t, uint64_t, uint64_t, uint32_t, uint64_t) { invalid(); });
        host.bind(
            "_invoke_watson", "iiiwi>v",
            +[](uint64_t, uint64_t, uint64_t, uint32_t, uint64_t) { stop(0xc0000417); });
        host.bind("_invalid_parameter_noinfo", ">v", invalid);
        host.bind(
            "_invalid_parameter_noinfo_noreturn", ">v", +[] {
                invalid();
                stop(0xc0000417);
            });
    }
    static void bindHandlers(Host& host) {
        host.bind(
            "EncodePointer", "i>i",
            +[](uint64_t n) { return std::rotr(n ^ current().cookie_, 17); });
        host.bind(
            "DecodePointer", "i>i",
            +[](uint64_t n) { return std::rotl(n, 17) ^ current().cookie_; });
        host.bind(
            "_set_new_handler", "i>i",
            +[](uint64_t n) { return current().newHandler_.exchange(n); });
        host.bind("_query_new_handler", ">i", +[] { return current().newHandler_.load(); });
        host.bind("_callnewh", "i>w", newHandler);
        host.bind("terminate", ">v", terminate);
        host.bind(
            "set_terminate", "i>i", +[](uint64_t n) { return current().terminate_.exchange(n); });
    }

  public:
    static int badParameter(int error) {
        guestErrno = error;
        if (auto callback = current().invalid_.load()) {
            ThreadEnvironment::currentHost().invokeAddress(callback, std::array<uint64_t, 5>{});
        }
        return error;
    }
    static ExceptionDispatch& exceptions() {
        return *current().exceptions_;
    }
    explicit ProcessStartup(Host& host) {
        bindClock(host);
        bindMedia(host);
        bindTermination(host);
        bindRandom(host);
        bindHandlers(host);
        bindFailure(host);
        host.bind(
            "_initterm_e", "ii>w",
            +[](uint64_t* a, uint64_t* b) { return runInitializers(a, b, true); });
        host.bind(
            "_initterm", "ii>v", +[](uint64_t* a, uint64_t* b) { runInitializers(a, b, false); });
        bindExit(host);
        // Continue the SEH search: neither CRT filter handles the exception.
        for (auto name : {"_seh_filter_dll", "_seh_filter_exe", "_XcptFilter"}) {
            host.bind(name, "wi>w", +[](uint32_t, uint64_t) { return 0u; });
        }
        host.bind(
            "_set_purecall_handler", "i>i",
            +[](uint64_t f) { return current().pure_.exchange(f); });
        host.bind("__setusermatherr", "i>v", +[](uint64_t f) { current().math_.store(f); });
    }
};
int invalidProcessParameter(int error) {
    return ProcessStartup::badParameter(error);
}
ExceptionDispatch& currentExceptionDispatch() {
    return ProcessStartup::exceptions();
}
std::shared_ptr<ProcessStartup> bindStartup(Host& host) {
    return std::make_shared<ProcessStartup>(host);
}
} // namespace martini::xbox
