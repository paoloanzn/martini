#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <cstring>
namespace martini::xbox {
// No ETW consumer is connected on macOS. Registration and provider metadata
// still have a lifecycle; disabled writes must not dereference event payloads.
class EventProviders {
    using Guid = std::array<uint8_t, 16>;
    struct Provider {
        Guid id;
        uint64_t callback, context;
        std::map<uint32_t, std::vector<uint8_t>> metadata;
    };
    std::mutex lock_;
    std::map<uint64_t, Provider> providers_;
    uint64_t next_ = 1;
    static EventProviders& current() {
        return *ThreadEnvironment::currentHost().providers_;
    }
    static uint32_t add(const Guid* id, uint64_t callback, uint64_t context, uint64_t* handle) {
        if (!id || !handle) {
            return 87;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto key = self.next_++;
        self.providers_.emplace(key, Provider{*id, callback, context, {}});
        *handle = key;
        return 0;
    }
    struct Registration {
        const Guid* id;
        uint64_t handle;
    };
    static uint32_t classic(uint64_t callback, uint64_t context, const Guid* control,
                            uint32_t count, Registration* classes, uint64_t, uint64_t,
                            uint64_t* out) {
        if (!callback || (count && !classes)) {
            return 87;
        }
        auto status = add(control, callback, context, out);
        if (status) {
            return status;
        }
        for (unsigned i = 0; i < count; ++i) {
            classes[i].handle = *out;
        }
        return 0;
    }
    static uint32_t remove(uint64_t key) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return self.providers_.erase(key) ? 0 : 6;
    }
    static uint32_t set(uint64_t key, uint32_t kind, const uint8_t* data, uint32_t length) {
        if (!data && length) {
            return 87;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto it = self.providers_.find(key);
        if (it == self.providers_.end()) {
            return 6;
        }
        auto& value = it->second.metadata[kind];
        value.resize(length);
        if (length) {
            std::memcpy(value.data(), data, length);
        }
        return 0;
    }
    static uint32_t transfer(uint64_t key, uint64_t descriptor, uint64_t, uint64_t, uint32_t count,
                             uint64_t data) {
        if (!descriptor || count > 128 || (count && !data)) {
            return 87;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return self.providers_.contains(key) ? 0 : 6;
    }

    struct Subscription {
        uint64_t routine, context;
        bool constrained;
    };
    std::map<uint64_t, Subscription> subscribers_;
    template <bool constrained>
    static uint32_t subscribe(uint64_t routine, uint64_t context, uint64_t* out) {
        if (!routine || !out) {
            return 87;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto key = self.next_++;
        self.subscribers_.emplace(key, Subscription{routine, context, constrained});
        *out = key;
        return 0;
    }
    template <bool constrained> static void unsubscribe(uint64_t id) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto it = self.subscribers_.find(id);
        if (it != self.subscribers_.end() && it->second.constrained == constrained) {
            self.subscribers_.erase(it);
        }
    }

  public:
    explicit EventProviders(Host& host) {
        host.bind("RegisterAppStateChangeNotification", "iii>w", subscribe<false>);
        host.bind("UnregisterAppStateChangeNotification", "i>v", unsubscribe<false>);
        host.bind("RegisterAppConstrainedChangeNotification", "iii>w", subscribe<true>);
        host.bind("UnregisterAppConstrainedChangeNotification", "i>v", unsubscribe<true>);
        host.bind("RegisterTraceGuidsW", "iiiwiiii>w", classic);
        host.bind("UnregisterTraceGuids", "i>w", remove);
        host.bind("EventRegister", "iiii>w", add);
        host.bind("EventUnregister", "i>w", remove);
        host.bind("EventSetInformation", "iwiw>w", set);
        host.bind("EventWriteTransfer", "iiiiwi>w", transfer);
    }
};
std::shared_ptr<EventProviders> bindProviders(Host& host) {
    return std::make_shared<EventProviders>(host);
}
} // namespace martini::xbox
