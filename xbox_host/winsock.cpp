#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <arpa/inet.h>
#include <cstring>
#include <netdb.h>
#include <unistd.h>

namespace martini::xbox {
std::string_view socketSymbol(uint32_t ordinal) {
    switch (ordinal) {
    case 8:
        return "htonl";
    case 9:
        return "htons";
    case 10:
        return "inet_addr";
    case 11:
        return "inet_ntoa";
    case 14:
        return "ntohl";
    case 15:
        return "ntohs";
    case 52:
        return "gethostbyname";
    case 57:
        return "gethostname";
    case 111:
        return "WSAGetLastError";
    case 112:
        return "WSASetLastError";
    case 115:
        return "WSAStartup";
    case 116:
        return "WSACleanup";
    case 151:
        return "__WSAFDIsSet";
    default:
        return {};
    }
}
class Winsock {
    unsigned references_ = 0;
    std::mutex lock_;
    static Winsock& current() {
        return *ThreadEnvironment::currentHost().sockets_;
    }
    struct Data {
        uint16_t version, highest, sockets, packet;
        uint64_t vendor;
        char description[257], status[129];
    };
    static_assert(sizeof(Data) == 408);
    static int startup(uint16_t version, Data* data) {
        unsigned major = version & 255, minor = version >> 8;
        if (!major || major > 2 || (major == 2 && minor > 2)) {
            return 10092;
        }
        if (data) {
            *data = {version, 0x0202, 32767, 65467, 0, "Martini Winsock on BSD sockets", "Running"};
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        ++self.references_;
        return 0;
    }
    static int cleanup() {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        if (!self.references_) {
            ThreadEnvironment::setError(10093);
            return -1;
        }
        --self.references_;
        return 0;
    }
    static bool active() {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.references_) {
            ThreadEnvironment::setError(10093);
        }
        return self.references_ != 0;
    }
    static int fail(uint32_t error) {
        ThreadEnvironment::setError(error);
        return -1;
    }
    static int localName(char* data, int n) {
        if (!active()) {
            return -1;
        }
        if (!data || n <= 0 || ::gethostname(data, n) < 0) {
            return fail(10014);
        }
        data[n - 1] = 0;
        return 0;
    }
    struct HostEntry {
        char* name;
        char** aliases;
        int16_t family, length;
        uint32_t padding;
        uint32_t** addresses;
        char text[64];
        char* list[1];
        uint32_t* values[2];
        uint32_t ip;
    };
    static HostEntry* lookup(const char* name) {
        if (!active()) {
            return nullptr;
        }
        thread_local HostEntry entry{};
        if (name && strcasecmp(name, "localhost") == 0) {
            entry.ip = htonl(INADDR_LOOPBACK);
        } else if (!name || inet_pton(AF_INET, name, &entry.ip) != 1) {
            fail(11001);
            return nullptr;
        }
        strlcpy(entry.text, name, sizeof entry.text);
        entry.name = entry.text;
        entry.aliases = entry.list;
        entry.family = 2;
        entry.length = 4;
        entry.addresses = entry.values;
        entry.values[0] = &entry.ip;
        return &entry;
    }
    struct Address {
        int flags, family, type, protocol;
        uint64_t size;
        char* canonical;
        uint8_t* addr;
        Address* next;
        uint8_t storage[32];
        char text[256];
    };
    static_assert(offsetof(Address, storage) == 48);
    using Records = std::vector<Address>;
    std::map<Address*, Records> records_;
    static bool numeric(const char* name) {
        uint8_t bytes[16];
        return inet_pton(AF_INET, name, bytes) == 1 || inet_pton(AF_INET6, name, bytes) == 1;
    }
    static void translateAddress(Address& out, const addrinfo& in) {
        out.flags = in.ai_flags;
        out.family = in.ai_family == AF_INET ? 2 : 23;
        out.type = in.ai_socktype;
        out.protocol = in.ai_protocol;
        out.size = in.ai_addrlen;
        out.addr = out.storage;
        std::memcpy(out.addr, in.ai_addr, out.size);
        out.addr[0] = out.family;
        out.addr[1] = 0;
        if (in.ai_canonname) {
            out.canonical = out.text;
            strlcpy(out.text, in.ai_canonname, sizeof(out.text));
        }
    }
    static int fromLookup(int code) {
        switch (code) {
        case EAI_AGAIN:
            return 11002;
        case EAI_BADFLAGS:
            return 10022;
        case EAI_FAIL:
            return 11003;
        case EAI_FAMILY:
            return 10047;
        case EAI_MEMORY:
            return 8;
        case EAI_SERVICE:
            return 10109;
        case EAI_SOCKTYPE:
            return 10044;
        default:
            return 11001;
        }
    }
    static int returnError(int code) {
        ThreadEnvironment::setError(code);
        return code;
    }
    static int collect(addrinfo* list, Address** out) {
        size_t count = 0;
        for (auto* item = list; item; item = item->ai_next) {
            if (item->ai_addrlen <= 32) {
                ++count;
            }
        }
        if (!count) {
            return returnError(11001);
        }
        Records nodes(count);
        size_t index = 0;
        for (auto* item = list; item; item = item->ai_next) {
            if (item->ai_addrlen > 32) {
                continue;
            }
            auto& target = nodes[index++];
            translateAddress(target, *item);
            if (index < count) {
                target.next = &nodes[index];
            }
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        *out = nodes.data();
        self.records_.emplace(*out, std::move(nodes));
        return 0;
    }
    static int addresses(const char* name, const char* service, const int* hints, Address** out) {
        if (!active()) {
            return 10093;
        }
        if (!out) {
            return returnError(10022);
        }
        *out = nullptr;
        if (name && *name && strcasecmp(name, "localhost") != 0 && !numeric(name)) {
            return returnError(11001);
        }
        addrinfo wanted{};
        if (hints) {
            if (hints[1] != 0 && hints[1] != 2 && hints[1] != 23) {
                return returnError(10047);
            }
            wanted.ai_family = hints[1] == 23 ? AF_INET6 : hints[1];
            wanted.ai_flags = (hints[0] & 0x507) | ((hints[0] & 8) ? AI_NUMERICSERV : 0);
            wanted.ai_socktype = hints[2];
            wanted.ai_protocol = hints[3];
        }
        addrinfo* list = nullptr;
        int error = ::getaddrinfo(name, service, &wanted, &list);
        if (error) {
            return returnError(fromLookup(error));
        }
        std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> lifetime(list, ::freeaddrinfo);
        return collect(list, out);
    }
    struct Set {
        uint32_t count, padding;
        uint64_t ids[64];
    };
    static int contains(uint64_t id, const Set* set) {
        if (!set || set->count > 64) {
            return 0;
        }
        return std::find(set->ids, set->ids + set->count, id) != set->ids + set->count;
    }

  public:
    explicit Winsock(Host& host) {
        host.bind("getaddrinfo", "iiii>w", addresses);
        host.bind(
            "freeaddrinfo", "i>v", +[](Address* results) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                self.records_.erase(results);
            });
        host.bind("gethostname", "iw>w", localName);
        host.bind("gethostbyname", "i>i", lookup);
        host.bind("WSAStartup", "hi>w", startup);
        host.bind("WSACleanup", ">w", cleanup);
        host.bind(
            "WSAGetLastError", ">w",
            +[]() { return uint32_t(guest_load(Binding::caller().gs + 0x68, 32)); });
        host.bind("WSASetLastError", "w>v", ThreadEnvironment::setError);
        host.bind("__WSAFDIsSet", "ii>w", contains);
        host.bind("htonl", "w>w", +[](uint32_t value) { return htonl(value); });
        host.bind("htons", "h>h", +[](uint16_t value) { return htons(value); });
        host.bind("ntohl", "w>w", +[](uint32_t value) { return ntohl(value); });
        host.bind("ntohs", "h>h", +[](uint16_t value) { return ntohs(value); });
        host.bind("inet_addr", "i>w", inet_addr);
        host.bind(
            "inet_ntoa", "w>i", +[](uint32_t value) {
                thread_local char text[INET_ADDRSTRLEN];
                return inet_ntop(AF_INET, &value, text, sizeof text);
            });
    }
};
std::shared_ptr<Winsock> bindWinsock(Host& host) {
    return std::make_shared<Winsock>(host);
}
} // namespace martini::xbox
