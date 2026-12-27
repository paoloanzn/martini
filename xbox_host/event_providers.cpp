#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <set>

namespace martini::xbox {
// The offline host has no ETW listeners. Preserve the guest's registration
// lifetime checks without retaining callbacks, GUIDs or event metadata.
class EventProviders {
    std::mutex lock_;
    std::set<uint64_t> providers_;
    uint64_t next_ = 1;
    static EventProviders& current() {
        return *ThreadEnvironment::currentHost().providers_;
    }
    static uint32_t add(uint64_t id, uint64_t, uint64_t, uint64_t* handle) {
        if (!handle) {
            return 0;
        }
        if (!id) {
            *handle = 0;
            return 0;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        *handle = self.next_++;
        self.providers_.insert(*handle);
        return 0;
    }
    struct Registration {
        uint64_t id;
        uint64_t handle;
    };
    static uint32_t classic(uint64_t callback, uint64_t context, uint64_t control, uint32_t count,
                            Registration* classes, uint64_t, uint64_t, uint64_t* out) {
        if (!callback || !control || !out || (count && !classes)) {
            return 87;
        }
        add(control, callback, context, out);
        for (unsigned i = 0; i < count; ++i) {
            classes[i].handle = *out;
        }
        return 0;
    }
    static uint32_t remove(uint64_t key) {
        if (!key) {
            return 0;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return self.providers_.erase(key) ? 0 : 6;
    }
    static uint32_t set(uint64_t, uint32_t, uint64_t, uint32_t) {
        return 0;
    }
    static uint32_t transfer(uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint64_t) {
        return 0;
    }

    // No suspend/resume or resource-constraint transitions are delivered.
    static uint32_t subscribe(uint64_t, uint64_t, uint64_t* out) {
        if (out) {
            *out = 0x10;
        }
        return 0;
    }
    static void unsubscribe(uint64_t) {}

  public:
    explicit EventProviders(Host& host) {
        host.bind("RegisterAppStateChangeNotification", "iii>w", subscribe);
        host.bind("UnregisterAppStateChangeNotification", "i>v", unsubscribe);
        host.bind("RegisterAppConstrainedChangeNotification", "iii>w", subscribe);
        host.bind("UnregisterAppConstrainedChangeNotification", "i>v", unsubscribe);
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
