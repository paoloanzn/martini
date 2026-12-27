#include "xbox_host/thread_environment.hpp"

#include "xbox_host/import_dispatch.hpp"

#include <bit>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <uuid/uuid.h>

namespace martini::xbox {
void* TranslatedWorker::start(void* context) {
    std::unique_ptr<std::function<void()>> run(static_cast<std::function<void()>*>(context));
    (*run)();
    return nullptr;
}
TranslatedWorker::TranslatedWorker(std::function<void()> run) {
    auto task = std::make_unique<std::function<void()>>(std::move(run));
    pthread_attr_t attr;
    int result = pthread_attr_init(&attr);
    if (result) {
        throw std::system_error(result, std::generic_category());
    }
    result = pthread_attr_setstacksize(&attr, 16u << 20);
    if (!result) {
        result = pthread_create(&thread_, &attr, start, task.get());
    }
    pthread_attr_destroy(&attr);
    if (result) {
        throw std::system_error(result, std::generic_category());
    }
    task.release();
}
TranslatedWorker::~TranslatedWorker() {
    if (pthread_join(thread_, nullptr) != 0) {
        std::terminate();
    }
}

namespace {
constexpr unsigned lastErrorOffset = 0x68;
constexpr unsigned slotsOffset = 0x1480;
constexpr unsigned invalidParameter = 87;
uint32_t threadId() {
    thread_local const auto id = []() {
        uint64_t tid = 0;
        pthread_threadid_np(nullptr, &tid);
        return static_cast<uint32_t>(tid);
    }();
    return id;
}
uint32_t processId() {
    return getpid();
}
uint32_t frequency(uint64_t out) {
    if (!out) {
        return 0;
    }
    guest_store(out, 64, 1000000000);
    return 1;
}
} // namespace
thread_local ThreadEnvironment::Activation* ThreadEnvironment::active_ = nullptr;
ThreadEnvironment::ThreadEnvironment(Host& host, const Image& image) : host_(host) {
    guest_store(reinterpret_cast<uint64_t>(peb_.data()) + 16, 64, host.address(0));
    addModule(image, host.mapping());
    bindApartments();
    host.bind("GetLastError", ">w", lastError);
    host.bind("SetLastError", "w>v", setError);
    host.bind("GetCurrentProcessId", ">w", processId);
    host.bind("GetCurrentThreadId", ">w", threadId);
    host.bind("QueryPerformanceFrequency", "i>w", frequency);
    host.bind("QueryPerformanceCounter", "i>w", counter);
    host.bind("GetTickCount64", ">i", +[]() -> uint64_t { return elapsed() / 1000000; });
    host.bind("GetTickCount", ">w", +[]() -> uint32_t { return elapsed() / 1000000; });
    host.bind(
        "GetCurrentThreadStackLimits", "ii>v", +[](uint64_t* low, uint64_t* high) {
            auto gs = active_->address();
            *low = guest_load(gs + 16, 64);
            *high = guest_load(gs + 8, 64);
        });
    host.bind("SwitchToThread", ">w", +[] { return uint32_t(sched_yield() == 0); });
    host.bind("FlsAlloc", "i>w", flsAlloc);
    host.bind("FlsFree", "w>w", flsFree);
    host.bind("FlsGetValue", "w>i", flsGet);
    host.bind("FlsSetValue", "wi>w", flsSet);
    host.bind("TlsAlloc", ">w", allocate);
    host.bind("TlsFree", "w>w", release);
    host.bind("TlsGetValue", "w>i", get);
    host.bind("TlsSetValue", "wi>w", set);
}
uint32_t ThreadEnvironment::initializeApartment(uint64_t reserved, uint32_t mode) {
    if (reserved || (mode & ~14u)) {
        return 0x80070057;
    }
    auto& thread = active_->environment.current();
    bool sta = mode & 2;
    if (thread.apartments && thread.sta != sta) {
        return 0x80010106;
    }
    thread.sta = sta;
    return thread.apartments++ != 0;
}
void ThreadEnvironment::leaveApartment() {
    auto& t = active_->environment.current();
    if (t.apartments) {
        --t.apartments;
    }
}
uint32_t ThreadEnvironment::apartmentType(uint32_t* type, uint32_t* qualifier) {
    if (!type || !qualifier) {
        return 0x80070057;
    }
    auto& thread = active_->environment.current();
    if (!thread.apartments) {
        return 0x800401f0;
    }
    *type = thread.sta ? 0 : 1;
    *qualifier = 0;
    return 0;
}
uint32_t ThreadEnvironment::apartmentToken(uint64_t* out) {
    if (!out) {
        return 0x80070057;
    }
    auto& env = active_->environment;
    auto& thread = env.current();
    if (!thread.apartments) {
        return 0x800401f0;
    }
    *out = thread.sta ? thread.address() : reinterpret_cast<uint64_t>(&env);
    return 0;
}
static void guidOrder(uint8_t* bytes) {
    std::reverse(bytes, bytes + 4);
    std::swap(bytes[4], bytes[5]);
    std::swap(bytes[6], bytes[7]);
}
static uint32_t guidText(const uint8_t* id, char16_t* out, int32_t n) {
    if (!id || !out || n < 39) {
        return 0;
    }
    uuid_t bytes;
    std::memcpy(bytes, id, sizeof(bytes));
    guidOrder(bytes);
    uuid_string_t text;
    uuid_unparse_upper(bytes, text);
    out[0] = u'{';
    std::copy_n(text, 36, out + 1);
    out[37] = u'}';
    out[38] = 0;
    return 39;
}
// rpcrt4.rs exposes only GUID operations, not a host RPC transport.
static uint32_t createUuid(uint8_t* out) {
    if (!out) {
        return 1705;
    }
    uuid_generate_random(out);
    guidOrder(out);
    return 0;
}
static int hexDigit(uint32_t c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    c |= 32;
    return c >= 'a' && c <= 'f' ? int(c - 'a' + 10) : -1;
}
template <class C> static uint32_t parseUuid(const C* text, uint8_t* out) {
    if (!text || !out) {
        return 1705;
    }
    bool braced = *text == '{';
    text += braced;
    uuid_t bytes{};
    for (unsigned n = 0; n < 32; n++) {
        while (*text == '-') {
            ++text;
        }
        int digit = hexDigit(*text++);
        if (digit < 0) {
            return 1705;
        }
        bytes[n / 2] |= digit << (4 * (1 - n % 2));
    }
    if (braced && *text++ != '}') {
        return 1705;
    }
    if (*text) {
        return 1705;
    }
    guidOrder(bytes);
    std::memcpy(out, bytes, sizeof bytes);
    return 0;
}
template <class C> static uint32_t printUuid(const uint8_t* id, C** out) {
    if (!id || !out) {
        return 1705;
    }
    uuid_t bytes;
    std::memcpy(bytes, id, sizeof bytes);
    guidOrder(bytes);
    uuid_string_t text;
    uuid_unparse_lower(bytes, text);
    constexpr size_t length = std::size(text) * sizeof(C);
    auto* p = static_cast<uint64_t*>(std::malloc(sizeof(uint64_t) + length));
    if (!p) {
        return 14;
    }
    *p = length;
    auto* str = reinterpret_cast<C*>(p + 1);
    std::copy_n(text, sizeof text, str);
    *out = str;
    return 0;
}
static uint32_t freeRpcString(void** str) {
    if (str && *str) {
        std::free(static_cast<uint64_t*>(*str) - 1);
        *str = nullptr;
    }
    return 0;
}
static void bindRpc(Host& host) {
    host.bind("UuidCreate", "i>w", createUuid);
    host.bind("UuidCreateSequential", "i>w", createUuid);
    host.bind("UuidFromStringA", "ii>w", parseUuid<char>);
    host.bind("UuidFromStringW", "ii>w", parseUuid<char16_t>);
    host.bind("UuidToStringA", "ii>w", printUuid<char>);
    host.bind("UuidToStringW", "ii>w", printUuid<char16_t>);
    host.bind("RpcStringFreeA", "i>w", freeRpcString);
    host.bind("RpcStringFreeW", "i>w", freeRpcString);
}
void ThreadEnvironment::bindApartments() {
    bindRpc(host_);
    host_.bind("CoInitializeEx", "iw>w", initializeApartment);
    host_.bind("StringFromGUID2", "iiw>w", guidText);
    host_.bind("CoUninitialize", ">v", leaveApartment);
    host_.bind(
        "RoInitialize", "w>w", +[](uint32_t mode) {
            return mode > 1 ? 0x80070057u : initializeApartment(0, mode ? 0 : 2);
        });
    host_.bind("RoUninitialize", ">v", leaveApartment);
    host_.bind("CoGetApartmentType", "ii>w", apartmentType);
    host_.bind("CoGetContextToken", "i>w", apartmentToken);
    host_.bind("RoGetApartmentIdentifier", "i>w", apartmentToken);
    host_.bind("CoAddRefServerProcess", ">w", +[] { return ++active_->environment.servers_; });
    host_.bind("CoReleaseServerProcess", ">w", +[] { return --active_->environment.servers_; });
    host_.bind(
        "CoCreateGuid", "i>w", +[](uint8_t* out) {
            if (!out) {
                return 0x80070057u;
            }
            return createUuid(out);
        });
}
void ThreadEnvironment::addModule(const Image& image, std::span<uint8_t> memory) {
    std::lock_guard guard(lock_);
    const auto& tls = image.tls;
    const auto alignment = std::max(16u, tls.alignment);
    if (!std::has_single_bit(alignment) || uint64_t(tls.data) + tls.length > memory.size() ||
        templates_.size() >= 256) {
        throw std::runtime_error("invalid TLS template");
    }
    auto index = templates_.size();
    if (tls.index) {
        if (uint64_t(tls.index) + 4 > memory.size()) {
            throw std::runtime_error("invalid TLS index");
        }
        guest_store(reinterpret_cast<uint64_t>(memory.data() + tls.index), 32, index);
    }
    auto data = memory.subspan(tls.data, tls.length);
    templates_.push_back({std::vector<uint8_t>(data.begin(), data.end()), alignment});
    templates_.back().data.resize(size_t(tls.length) + tls.zeros);
    for (auto& entry : threads_) {
        instantiate(entry.second, index);
    }
}
void ThreadEnvironment::instantiate(Thread& thread, size_t index) {
    const auto& item = templates_[index];
    if (item.data.empty()) {
        return;
    }
    auto& storage = thread.storage.emplace_back(item.data.size() + item.alignment - 1);
    void* block = storage.data();
    size_t size = storage.size();
    std::align(item.alignment, item.data.size(), block, size);
    std::memcpy(block, item.data.data(), item.data.size());
    thread.modules[index] = reinterpret_cast<uint64_t>(block);
}
ThreadEnvironment::Thread& ThreadEnvironment::current() {
    std::lock_guard guard(lock_);
    auto [it, inserted] = threads_.try_emplace(threadId());
    auto& t = it->second;
    if (!inserted) {
        return t;
    }
    for (size_t index = 0; index < templates_.size(); ++index) {
        instantiate(t, index);
    }
    const auto gs = t.address();
    guest_store(gs + 0x30, 64, gs);
    guest_store(gs + 0x40, 64, processId());
    guest_store(gs + 0x48, 64, threadId());
    guest_store(gs + 0x58, 64, reinterpret_cast<uint64_t>(t.modules.data()));
    guest_store(gs + 0x60, 64, reinterpret_cast<uint64_t>(peb_.data()));
    return t;
}
ThreadEnvironment::Activation::Activation(ThreadEnvironment& env, std::span<uint64_t> stack)
    : environment(env), thread_(env.current()), previous_(active_),
      top_(guest_load(address() + 8, 64)), bottom_(guest_load(address() + 16, 64)) {
    active_ = this;
    guest_store(address() + 8, 64, reinterpret_cast<uint64_t>(stack.data() + stack.size()));
    guest_store(address() + 16, 64, reinterpret_cast<uint64_t>(stack.data()));
}
ThreadEnvironment::Activation::~Activation() {
    guest_store(address() + 8, 64, top_);
    guest_store(address() + 16, 64, bottom_);
    active_ = previous_;
}
uint64_t ThreadEnvironment::elapsed() {
    return active_->environment.counterTicks();
}
uint32_t ThreadEnvironment::counter(uint64_t out) {
    if (!out) {
        return 0;
    }
    guest_store(out, 64, elapsed());
    return 1;
}
uint32_t ThreadEnvironment::lastError() {
    return guest_load(active_->address() + lastErrorOffset, 32);
}
void ThreadEnvironment::setError(uint32_t code) {
    guest_store(active_->address() + lastErrorOffset, 32, code);
}
uint32_t ThreadEnvironment::flsAlloc(uint64_t callback) {
    auto& env = active_->environment;
    std::lock_guard guard(env.lock_);
    for (uint32_t i = 1; i < 128; i++) {
        if (env.destructors_.emplace(i, callback).second) {
            return i;
        }
    }
    setError(259);
    return UINT32_MAX;
}
uint32_t ThreadEnvironment::flsFree(uint32_t slot) {
    auto& env = active_->environment;
    std::vector<uint64_t> values;
    uint64_t callback = 0;
    {
        std::lock_guard guard(env.lock_);
        auto node = env.destructors_.extract(slot);
        if (!node) {
            setError(invalidParameter);
            return 0;
        }
        callback = node.mapped();
        for (auto& [key, thread] : env.threads_) {
            auto value = thread.fiber.extract(slot);
            if (value && value.mapped()) {
                values.push_back(value.mapped());
            }
        }
    }
    if (callback) {
        for (auto value : values) {
            env.host_.invokeAddress(callback, std::array{value});
        }
    }
    return 1;
}
uint64_t ThreadEnvironment::flsGet(uint32_t slot) {
    auto& env = active_->environment;
    std::lock_guard guard(env.lock_);
    if (!env.destructors_.contains(slot)) {
        setError(invalidParameter);
        return 0;
    }
    setError(0);
    return env.threads_.at(threadId()).fiber[slot];
}
uint32_t ThreadEnvironment::flsSet(uint32_t slot, uint64_t value) {
    auto& env = active_->environment;
    std::lock_guard guard(env.lock_);
    if (!env.destructors_.contains(slot)) {
        setError(invalidParameter);
        return 0;
    }
    env.threads_.at(threadId()).fiber[slot] = value;
    return 1;
}
void ThreadEnvironment::finishThread() {
    std::vector<std::pair<uint64_t, uint64_t>> calls;
    {
        std::lock_guard guard(lock_);
        auto it = threads_.find(threadId());
        if (it == threads_.end()) {
            return;
        }
        for (auto [i, value] : it->second.fiber) {
            auto callback = destructors_.at(i);
            if (callback && value) {
                calls.emplace_back(callback, value);
            }
        }
        it->second.fiber.clear();
    }
    for (auto [callback, value] : calls) {
        host_.invokeAddress(callback, std::array{value});
    }
    std::lock_guard guard(lock_);
    threads_.erase(threadId());
}
uint32_t ThreadEnvironment::allocate() {
    auto& env = active_->environment;
    std::lock_guard guard(env.lock_);
    auto slot = std::countr_one(env.slots_);
    if (slot == 64) {
        setError(259);
        return UINT32_MAX;
    }
    env.slots_ |= uint64_t{1} << slot;
    return slot;
}
uint32_t ThreadEnvironment::release(uint32_t slot) {
    auto& env = active_->environment;
    std::lock_guard guard(env.lock_);
    if (slot >= 64 || !(env.slots_ >> slot & 1)) {
        setError(invalidParameter);
        return 0;
    }
    for (auto& entry : env.threads_) {
        guest_store(entry.second.address() + slotsOffset + 8 * slot, 64, 0);
    }
    env.slots_ &= ~(uint64_t{1} << slot);
    return 1;
}
uint64_t ThreadEnvironment::get(uint32_t slot) {
    if (slot >= 64) {
        setError(invalidParameter);
        return 0;
    }
    std::lock_guard guard(active_->environment.lock_);
    setError(0);
    return guest_load(active_->address() + slotsOffset + 8 * slot, 64);
}
uint32_t ThreadEnvironment::set(uint32_t slot, uint64_t value) {
    if (slot >= 64) {
        setError(invalidParameter);
        return 0;
    }
    std::lock_guard guard(active_->environment.lock_);
    guest_store(active_->address() + slotsOffset + 8 * slot, 64, value);
    return 1;
}
} // namespace martini::xbox
