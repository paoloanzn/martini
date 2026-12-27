#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace martini::xbox {
std::string_view socketSymbol(uint32_t ordinal) {
    static constexpr std::string_view lower[]{
        "",           "accept",   "bind",  "closesocket", "connect",   "getpeername", "getsockname",
        "getsockopt", "htonl",    "htons", "ioctlsocket", "inet_addr", "inet_ntoa",   "listen",
        "ntohl",      "ntohs",    "recv",  "recvfrom",    "select",    "send",        "sendto",
        "setsockopt", "shutdown", "socket"};
    if (ordinal < std::size(lower)) {
        return lower[ordinal];
    }
    switch (ordinal) {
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
    struct Socket {
        explicit Socket(int value) : fd(value) {}
        Socket(const Socket&) = delete;
        ~Socket() {
            ::close(fd);
        }
        int fd;
    };
    using Handle = std::shared_ptr<Socket>;
    using Table = std::map<uint64_t, Handle>;
    Table sockets_;
    uint64_t nextSocket_ = 0x400;
    static void detach(Handle socket) {
        // Wake a concurrent receive but keep its descriptor pinned until it returns.
        if (socket.use_count() > 1) {
            ::shutdown(socket->fd, SHUT_RDWR);
        }
    }
    static int cleanup() {
        auto& self = current();
        Table sockets;
        {
            std::scoped_lock lock(self.lock_);
            if (!self.references_) {
                return fail(10093);
            }
            if (!--self.references_) {
                sockets.swap(self.sockets_);
            }
        }
        for (auto& [id, socket] : sockets) {
            detach(std::move(socket));
        }
        return 0;
    }
    static int errorCode(int error) {
        if (error >= 35 && error <= 66) {
            return 10000 + error;
        }
        switch (error) {
        case EINTR:
        case EBADF:
        case EACCES:
        case EFAULT:
        case EMFILE:
            return 10000 + error;
        case EPIPE:
            return 10054;
        default:
            return 10022;
        }
    }
    static int result(ssize_t value) {
        return value < 0 ? fail(errorCode(errno)) : int(value);
    }
    static Handle acquire(uint64_t id) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto it = self.sockets_.find(id);
        if (it == self.sockets_.end()) {
            fail(self.references_ ? 10038 : 10093);
            return {};
        }
        return it->second;
    }
    static uint64_t adopt(int fd) {
        if (fd < 0) {
            return fail(errorCode(errno));
        }
        auto entry = std::make_shared<Socket>(fd);
        int yes = 1;
        if (::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes)) ||
            ::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
            return fail(errorCode(errno));
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.references_) {
            return fail(10093);
        }
        auto id = self.nextSocket_;
        self.nextSocket_ += 4;
        self.sockets_.emplace(id, std::move(entry));
        return id;
    }
    static uint64_t create(int af, int type, int protocol) {
        if (!active()) {
            return UINT64_MAX;
        }
        if (af != 2 && af != 23) {
            return fail(10047);
        }
        if (type != SOCK_STREAM && type != SOCK_DGRAM) {
            return fail(10044);
        }
        return adopt(::socket(af == 2 ? AF_INET : AF_INET6, type, protocol));
    }
    static int closeSocket(uint64_t id) {
        auto& self = current();
        Handle socket;
        {
            std::scoped_lock lock(self.lock_);
            auto node = self.sockets_.extract(id);
            if (!node) {
                return fail(self.references_ ? 10038 : 10093);
            }
            socket = std::move(node.mapped());
        }
        detach(std::move(socket));
        return 0;
    }
    struct Endpoint {
        sockaddr_storage storage{};
        socklen_t size = sizeof(storage);
        sockaddr* addr() {
            return reinterpret_cast<sockaddr*>(&storage);
        }
        bool local(bool binding) {
            if (storage.ss_family == AF_INET) {
                auto& ip = reinterpret_cast<sockaddr_in*>(&storage)->sin_addr.s_addr;
                if (binding && !ip) {
                    ip = htonl(INADDR_LOOPBACK);
                }
                return (ntohl(ip) >> 24) == 127;
            }
            return localV6(binding);
        }
        bool localV6(bool binding) {
            auto& ip = reinterpret_cast<sockaddr_in6*>(&storage)->sin6_addr;
            if (binding && IN6_IS_ADDR_UNSPECIFIED(&ip)) {
                ip = in6addr_loopback;
            }
            return IN6_IS_ADDR_LOOPBACK(&ip) ||
                   (IN6_IS_ADDR_V4MAPPED(&ip) && ip.s6_addr[12] == 127);
        }
        bool parse(const uint8_t* src, int length, bool binding = false) {
            if (!src || length < 2 || src[1] != 0 || (src[0] != 2 && src[0] != 23)) {
                fail(10047);
                return false;
            }
            size = src[0] == 2 ? sizeof(sockaddr_in) : sizeof(sockaddr_in6);
            if (unsigned(length) < size) {
                fail(10047);
                return false;
            }
            std::memcpy(&storage, src, size);
            storage.ss_len = size;
            storage.ss_family = src[0] == 2 ? AF_INET : AF_INET6;
            if (!local(binding)) {
                fail(10051);
                return false;
            }
            return true;
        }
        void write(uint8_t* out, int* room) {
            if (out && room && size) {
                storage.ss_len = storage.ss_family == AF_INET ? 2 : 23;
                storage.ss_family = 0;
                std::memcpy(out, &storage, std::clamp(*room, 0, int(size)));
                *room = int(size);
            }
        }
    };
    template <bool binding> static int addressCall(uint64_t id, const uint8_t* src, int length) {
        auto socket = acquire(id);
        Endpoint endpoint;
        if (!socket || !endpoint.parse(src, length, binding)) {
            return -1;
        }
        if constexpr (binding) {
            return result(::bind(socket->fd, endpoint.addr(), endpoint.size));
        }
        auto rc = ::connect(socket->fd, endpoint.addr(), endpoint.size);
        return rc < 0 && errno == EINPROGRESS ? fail(10035) : result(rc);
    }
    template <bool peer> static int socketName(uint64_t id, uint8_t* out, int* length) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (!out || !length) {
            return fail(10014);
        }
        Endpoint endpoint;
        int rc =
            (peer ? ::getpeername : ::getsockname)(socket->fd, endpoint.addr(), &endpoint.size);
        if (!rc) {
            endpoint.write(out, length);
        }
        return result(rc);
    }
    static uint64_t acceptSocket(uint64_t id, uint8_t* out, int* length) {
        auto socket = acquire(id);
        if (!socket) {
            return UINT64_MAX;
        }
        Endpoint endpoint;
        int fd = ::accept(socket->fd, endpoint.addr(), &endpoint.size);
        if (fd >= 0) {
            endpoint.write(out, length);
        }
        return adopt(fd);
    }
    static int control(uint64_t id, uint32_t cmd, uint32_t* arg) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (!arg) {
            return fail(10014);
        }
        switch (cmd) {
        case 0x8004667e:
            return result(::ioctl(socket->fd, FIONBIO, arg));
        case 0x4004667f:
            return result(::ioctl(socket->fd, FIONREAD, arg));
        default:
            return fail(10022);
        }
    }
    static int messageFlags(int flags) {
        return (flags & (MSG_PEEK | MSG_OOB)) | ((flags & 8) ? MSG_WAITALL : 0);
    }
    static int sendTo(uint64_t id, const void* bytes, int n, int flags, const uint8_t* to,
                      int length) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (n < 0 || (n && !bytes)) {
            return fail(10014);
        }
        Endpoint address;
        if (to && !address.parse(to, length)) {
            return -1;
        }
        return result(::sendto(socket->fd, bytes, n, messageFlags(flags),
                               to ? address.addr() : nullptr, to ? address.size : 0));
    }
    static int receiveFrom(uint64_t id, void* bytes, int n, int flags, uint8_t* from, int* length) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (n < 0 || (n && !bytes)) {
            return fail(10014);
        }
        Endpoint address;
        iovec part{bytes, size_t(n)};
        msghdr message{};
        message.msg_iov = &part;
        message.msg_iovlen = 1;
        if (from && length) {
            message.msg_name = address.addr();
            message.msg_namelen = address.size;
        }
        int read = result(::recvmsg(socket->fd, &message, messageFlags(flags)));
        address.size = message.msg_namelen;
        if (read >= 0) {
            address.write(from, length);
        }
        return (message.msg_flags & MSG_TRUNC) ? fail(10040) : read;
    }
    static int optionName(int level, int name) {
        if (level == SOL_SOCKET) {
            if ((name >= 1 && name <= 0x100) || name == 0x1001 || name == 0x1002 ||
                (name >= 0x1005 && name <= 0x1008)) {
                return name;
            }
        } else if (level == IPPROTO_TCP && (name == 1 || name == 3)) {
            return name == 1 ? TCP_NODELAY : TCP_KEEPALIVE;
        } else if (level == IPPROTO_IP) {
            return name == 14 ? IP_DONTFRAG : name;
        } else if (level == IPPROTO_IPV6) {
            return name;
        }
        return -1;
    }
    static int setOption(uint64_t id, int level, int name, const void* data, int n) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (!data || n <= 0) {
            return fail(10014);
        }
        if (level == SOL_SOCKET && name == ~4) {
            return 0;
        }
        name = optionName(level, name);
        if (name < 0) {
            return fail(10022);
        }
        uint32_t word = 0;
        std::memcpy(&word, data, std::min(n, 4));
        auto set = [&](auto v) {
            return result(::setsockopt(socket->fd, level, name, &v, sizeof(v)));
        };
        if (level == SOL_SOCKET && name == SO_LINGER) {
            return n < 4 ? fail(10014) : set(linger{int(word & 65535), int(word >> 16)});
        }
        if (level == SOL_SOCKET && (name == SO_RCVTIMEO || name == SO_SNDTIMEO)) {
            return n < 4 ? fail(10014) : set(timeval{word / 1000, int(word % 1000) * 1000});
        }
        return set(word);
    }
    static int getOption(uint64_t id, int level, int name, void* data, int* n) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (!data || !n || *n < 4) {
            return fail(10014);
        }
        name = optionName(level, name);
        if (name < 0) {
            return fail(10022);
        }
        union {
            uint32_t word;
            linger delay;
            timeval timeout;
        } value{};
        socklen_t size = sizeof(value);
        if (::getsockopt(socket->fd, level, name, &value, &size)) {
            return fail(errorCode(errno));
        }
        if (level == SOL_SOCKET) {
            switch (name) {
            case SO_LINGER:
                value.word = uint16_t(value.delay.l_onoff) | (uint32_t(value.delay.l_linger) << 16);
                break;
            case SO_RCVTIMEO:
            case SO_SNDTIMEO:
                value.word = value.timeout.tv_sec * 1000 + value.timeout.tv_usec / 1000;
                break;
            case SO_ERROR:
                if (value.word) {
                    value.word = errorCode(value.word);
                }
                break;
            }
        }
        std::memcpy(data, &value.word, 4);
        *n = 4;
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
    struct Watch {
        Handle socket;
        Set* output;
        uint64_t id;
    };
    static int selectSockets(int, Set* reads, Set* writes, Set* errors, const int* timeout) {
        if (!active()) {
            return -1;
        }
        if (timeout && (timeout[0] < 0 || timeout[1] < 0 || timeout[1] >= 1000000)) {
            return fail(10022);
        }
        int ms = timeout ? int(std::min<int64_t>(INT_MAX, int64_t(timeout[0]) * 1000 +
                                                              (timeout[1] + 999) / 1000))
                         : -1;
        std::vector<Watch> watches;
        std::vector<pollfd> fds;
        for (auto [set, mask] : {std::pair{reads, POLLIN}, {writes, POLLOUT}, {errors, POLLPRI}}) {
            if (!set) {
                continue;
            }
            for (unsigned i = 0; i < std::min(set->count, 64u); ++i) {
                auto socket = acquire(set->ids[i]);
                if (!socket) {
                    return -1;
                }
                fds.push_back({socket->fd, short(mask), 0});
                watches.push_back({std::move(socket), set, set->ids[i]});
            }
        }
        if (::poll(fds.data(), fds.size(), ms) < 0) {
            return fail(errorCode(errno));
        }
        return retainReady(watches, fds);
    }
    static int retainReady(const std::vector<Watch>& watches, const std::vector<pollfd>& fds) {
        for (auto& watch : watches) {
            watch.output->count = 0;
        }
        int ready = 0;
        for (size_t i = 0; i < watches.size(); ++i) {
            auto& w = watches[i];
            auto p = fds[i];
            int mask = p.events | POLLERR | (p.events == POLLIN ? POLLHUP : 0);
            if ((p.revents & mask) && w.output->count < 64) {
                w.output->ids[w.output->count++] = w.id;
                ++ready;
            }
        }
        return ready;
    }
    static int contains(uint64_t id, const Set* set) {
        if (!set || set->count > 64) {
            return 0;
        }
        return std::find(set->ids, set->ids + set->count, id) != set->ids + set->count;
    }

  public:
    explicit Winsock(Host& host) {
        host.bind("socket", "www>i", create);
        host.bind("closesocket", "i>w", closeSocket);
        host.bind("bind", "iiw>w", addressCall<true>);
        host.bind("connect", "iiw>w", addressCall<false>);
        host.bind(
            "listen", "iw>w", +[](uint64_t id, int backlog) {
                auto socket = acquire(id);
                if (!socket) {
                    return -1;
                }
                Endpoint endpoint;
                if (::getsockname(socket->fd, endpoint.addr(), &endpoint.size) ||
                    !endpoint.local(false)) {
                    return fail(10022);
                }
                return result(::listen(socket->fd, std::clamp(backlog, 1, 128)));
            });
        host.bind("accept", "iii>i", acceptSocket);
        host.bind("getsockname", "iii>w", socketName<false>);
        host.bind("getpeername", "iii>w", socketName<true>);
        host.bind(
            "shutdown", "iw>w", +[](uint64_t id, int how) {
                auto socket = acquire(id);
                return socket ? result(::shutdown(socket->fd, how)) : -1;
            });
        host.bind("sendto", "iiwwiw>w", sendTo);
        host.bind("recvfrom", "iiwwii>w", receiveFrom);
        host.bind(
            "send", "iiww>w", +[](uint64_t id, const void* bytes, int n, int flags) {
                return sendTo(id, bytes, n, flags, nullptr, 0);
            });
        host.bind(
            "recv", "iiww>w", +[](uint64_t id, void* bytes, int n, int flags) {
                return receiveFrom(id, bytes, n, flags, nullptr, nullptr);
            });
        host.bind("ioctlsocket", "iwi>w", control);
        host.bind("setsockopt", "iwwiw>w", setOption);
        host.bind("getsockopt", "iwwii>w", getOption);
        host.bind("select", "wiiii>w", selectSockets);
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
