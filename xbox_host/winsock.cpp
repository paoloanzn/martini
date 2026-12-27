#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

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
        uint8_t reserved[6];
    };
    static_assert(sizeof(Data) == 408 && offsetof(Data, description) == 16 &&
                  offsetof(Data, status) == 273);
    static int startup(uint16_t version, void* data) {
        unsigned major = version & 255, minor = version >> 8;
        if (!major || major > 2 || (major == 2 && minor > 2)) {
            return 10092;
        }
        if (data) {
            const Data info{version,   0x0202, 32767, 65467, 0, "baremetal Winsock on BSD sockets",
                            "Running", {}};
            std::memcpy(data, &info, sizeof(info));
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
            if (fd >= 0) {
                ::close(fd);
            }
        }
        int fd;
    };
    using Handle = std::shared_ptr<Socket>;
    using Table = std::map<uint64_t, Handle>;
    Table sockets_;
    uint64_t nextSocket_ = 0x400;
    static int detach(Handle socket) {
        // Wake a concurrent receive but keep its descriptor pinned until it returns.
        if (socket.use_count() > 1) {
            ::shutdown(socket->fd, SHUT_RDWR);
            return 0;
        }
        return ::close(std::exchange(socket->fd, -1));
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
    // The table lock covers creation and adoption, never blocking I/O.
    uint64_t adopt(int fd) {
        if (fd < 0) {
            return fail(errorCode(errno));
        }
        auto entry = std::make_shared<Socket>(fd);
        int yes = 1;
        if (::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes)) ||
            ::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
            return fail(errorCode(errno));
        }
        auto id = nextSocket_;
        nextSocket_ += 4;
        sockets_.emplace(id, std::move(entry));
        return id;
    }
    static uint64_t create(int af, int type, int protocol) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.references_) {
            return fail(10093);
        }
        if (af != 2 && af != 23) {
            return fail(10047);
        }
        if (type != SOCK_STREAM && type != SOCK_DGRAM) {
            return fail(10044);
        }
        return self.adopt(::socket(af == 2 ? AF_INET : AF_INET6, type, protocol));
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
        return result(detach(std::move(socket)));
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
        bool decode(const uint8_t* src, int length) {
            if (!src || length < 2 || src[1] != 0 || (src[0] != 2 && src[0] != 23)) {
                fail(10047);
                return false;
            }
            const bool v4 = src[0] == 2;
            size = v4 ? sizeof(sockaddr_in) : sizeof(sockaddr_in6);
            if (unsigned(length) < size) {
                fail(10047);
                return false;
            }
            std::memcpy(&storage, src, v4 ? 8 : size);
            storage.ss_len = size;
            storage.ss_family = v4 ? AF_INET : AF_INET6;
            return true;
        }
        bool parse(const uint8_t* src, int length, bool binding = false) {
            if (!decode(src, length)) {
                return false;
            }
            if (!local(binding)) {
                fail(10051);
                return false;
            }
            return true;
        }
        void write(uint8_t* out, int* room) {
            if (out && room && size) {
                if (storage.ss_family == AF_INET) {
                    auto& ip = *reinterpret_cast<sockaddr_in*>(&storage);
                    std::memset(ip.sin_zero, 0, sizeof(ip.sin_zero));
                }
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
        if (fd < 0) {
            return fail(errorCode(errno));
        }
        // A concurrent close or cleanup may have retired this listener while blocked.
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.sockets_.contains(id)) {
            ::close(fd);
            return fail(self.references_ ? 10038 : 10093);
        }
        endpoint.write(out, length);
        return self.adopt(fd);
    }
    static constexpr uint32_t nonblocking = 0x8004667e, available = 0x4004667f;
    static int control(uint64_t id, uint32_t cmd, uint32_t* arg) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (!arg) {
            return fail(10014);
        }
        switch (cmd) {
        case nonblocking:
            return result(::ioctl(socket->fd, FIONBIO, arg));
        case available:
            return result(::ioctl(socket->fd, FIONREAD, arg));
        default:
            return fail(10022);
        }
    }
    static int wsaControl(uint64_t id, uint32_t cmd, const void* input, uint32_t inputSize,
                          void* output, uint32_t outputSize, uint32_t* returned, uint64_t,
                          uint64_t) {
        if (returned) {
            *returned = 0;
        }
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        uint32_t word = 0;
        if (cmd == nonblocking && input && inputSize >= sizeof(word)) {
            std::memcpy(&word, input, sizeof(word));
            return result(::ioctl(socket->fd, FIONBIO, &word));
        }
        if (cmd == available && output && outputSize >= sizeof(word)) {
            if (::ioctl(socket->fd, FIONREAD, &word) < 0) {
                return fail(errorCode(errno));
            }
            std::memcpy(output, &word, sizeof(word));
            if (returned) {
                *returned = sizeof(word);
            }
            return 0;
        }
        return fail(10045);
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
            return fail(n < 0 ? 10022 : 10014);
        }
        if (!to) {
            return result(::send(socket->fd, bytes, n, messageFlags(flags)));
        }
        Endpoint address;
        if (!address.parse(to, length)) {
            return -1;
        }
        return result(
            ::sendto(socket->fd, bytes, n, messageFlags(flags), address.addr(), address.size));
    }
    static int receiveFrom(uint64_t id, void* bytes, int n, int flags, uint8_t* from, int* length) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (n < 0 || (n && !bytes)) {
            return fail(n < 0 ? 10022 : 10014);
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
        if (read < 0) {
            return -1;
        }
        address.write(from, length);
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
        if (!data || n < 0) {
            return fail(10014);
        }
        if (level == SOL_SOCKET && name == ~4) {
            return 0;
        }
        name = optionName(level, name);
        if (name < 0) {
            return fail(10022);
        }
        const bool structured = level == SOL_SOCKET &&
                                (name == SO_LINGER || name == SO_RCVTIMEO || name == SO_SNDTIMEO);
        if (n < (structured ? 4 : 1)) {
            return fail(10014);
        }
        uint32_t word = 0;
        std::memcpy(&word, data, std::min(n, 4));
        auto set = [&](auto v) {
            return result(::setsockopt(socket->fd, level, name, &v, sizeof(v)));
        };
        if (level == SOL_SOCKET && name == SO_LINGER) {
            return set(linger{int(word & 65535), int(word >> 16)});
        }
        if (structured) {
            return set(timeval{word / 1000, int(word % 1000) * 1000});
        }
        return set(word);
    }
    // Convert the socket options with different layouts before truncating to
    // the caller's capacity. Other options retain the size reported by BSD.
    static void translateOption(int name, void* bytes, socklen_t& size) {
        uint32_t word = 0;
        if (name == SO_LINGER && size >= sizeof(linger)) {
            linger delay;
            std::memcpy(&delay, bytes, sizeof(delay));
            word = uint16_t(delay.l_onoff) | (uint32_t(delay.l_linger) << 16);
        } else if ((name == SO_RCVTIMEO || name == SO_SNDTIMEO) && size >= sizeof(timeval)) {
            timeval timeout;
            std::memcpy(&timeout, bytes, sizeof(timeout));
            word = timeout.tv_sec * 1000 + timeout.tv_usec / 1000;
        } else if (name == SO_ERROR) {
            std::memcpy(&word, bytes, sizeof(word));
            if (word) {
                word = errorCode(word);
            }
        } else {
            return;
        }
        size = sizeof(word);
        std::memcpy(bytes, &word, size);
    }
    static int getOption(uint64_t id, int level, int name, void* data, int* n) {
        auto socket = acquire(id);
        if (!socket) {
            return -1;
        }
        if (!data || !n) {
            return fail(10014);
        }
        name = optionName(level, name);
        if (name < 0) {
            return fail(10022);
        }
        uint8_t bytes[16]{};
        socklen_t size = sizeof(bytes);
        if (::getsockopt(socket->fd, level, name, bytes, &size)) {
            return fail(errorCode(errno));
        }
        if (level == SOL_SOCKET) {
            translateOption(name, bytes, size);
        }
        int copied = std::clamp(*n, 0, int(std::min<size_t>(size, sizeof(bytes))));
        std::memcpy(data, bytes, copied);
        *n = copied;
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
    // Darwin accepts leading zeroes in IPv4 octets; the reference parser
    // rejects them, including the dotted suffix of an IPv6 literal.
    static bool parseLiteral(int family, const char* text, void* out) {
        std::string_view input(text);
        if (input.contains('.')) {
            input.remove_prefix(input.rfind(':') + 1);
            while (input.size() > 1) {
                if (input[0] == '0' && input[1] != '.') {
                    return false;
                }
                const auto dot = input.find('.');
                if (dot == input.npos) {
                    break;
                }
                input.remove_prefix(dot + 1);
            }
        }
        return ::inet_pton(family, text, out) == 1;
    }
    static int parseAddress(int family, const char* text, void* out) {
        if (!text || !out) {
            return fail(10014);
        }
        if (family != 2 && family != 23) {
            return fail(10047);
        }
        in6_addr bytes{};
        if (!parseLiteral(family == 2 ? AF_INET : AF_INET6, text, &bytes)) {
            return 0;
        }
        std::memcpy(out, &bytes, family == 2 ? 4 : 16);
        return 1;
    }
    static bool putName(char* out, size_t capacity, const char* text) {
        if (!out) {
            return true;
        }
        size_t length = std::strlen(text) + 1;
        if (length > capacity) {
            return false;
        }
        std::memcpy(out, text, length);
        return true;
    }
    static char* showAddress(int family, const void* address, char* out, size_t capacity) {
        if (!address || !out) {
            fail(10014);
            return nullptr;
        }
        if (family != 2 && family != 23) {
            fail(10047);
            return nullptr;
        }
        in6_addr bytes{};
        std::memcpy(&bytes, address, family == 2 ? 4 : 16);
        char text[INET6_ADDRSTRLEN]{};
        ::inet_ntop(family == 2 ? AF_INET : AF_INET6, &bytes, text, sizeof(text));
        // Only IPv4-mapped addresses have a dotted suffix in the guest.
        if (family == 23 && !IN6_IS_ADDR_V4MAPPED(&bytes) && std::strchr(text, '.')) {
            const auto* ip = bytes.s6_addr;
            std::snprintf(text, sizeof(text), "::%x:%x", (unsigned(ip[12]) << 8) | ip[13],
                          (unsigned(ip[14]) << 8) | ip[15]);
        }
        if (!putName(out, capacity, text)) {
            fail(8);
            return nullptr;
        }
        return out;
    }
    static int nameInfo(const uint8_t* src, int length, char* host, uint32_t hostRoom,
                        char* service, uint32_t serviceRoom, int flags) {
        if (!active()) {
            return 10093;
        }
        Endpoint endpoint;
        if (!endpoint.decode(src, length)) {
            return 10047;
        }
        // Resolving a non-local name is never allowed. NI_NUMERICHOST has
        // priority over NI_NAMEREQD, and the service is always numeric.
        const bool numericHost = flags & 2;
        const bool local = endpoint.local(false);
        if (!local && !numericHost && (flags & 4)) {
            return returnError(11001);
        }
        char text[INET6_ADDRSTRLEN] = "localhost";
        auto* raw = reinterpret_cast<const uint8_t*>(&endpoint.storage);
        if (!local || numericHost) {
            bool v4 = endpoint.storage.ss_family == AF_INET;
            showAddress(v4 ? 2 : 23, raw + (v4 ? 4 : 8), text, sizeof(text));
        }
        const auto port = std::to_string((unsigned(raw[2]) << 8) | raw[3]);
        if (!putName(host, hostRoom, text) || !putName(service, serviceRoom, port.c_str())) {
            return returnError(8);
        }
        return 0;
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
    static_assert(offsetof(HostEntry, addresses) == 24 && offsetof(HostEntry, text) == 32);
    static HostEntry* lookup(const char* name) {
        if (!active()) {
            return nullptr;
        }
        thread_local HostEntry entry{};
        uint32_t ip = htonl(INADDR_LOOPBACK);
        if (!name || (strcasecmp(name, "localhost") && !parseLiteral(AF_INET, name, &ip))) {
            fail(11001);
            return nullptr;
        }
        std::string text(name);
        entry = {};
        entry.ip = ip;
        strlcpy(entry.text, text.c_str(), sizeof entry.text);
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
    static_assert(sizeof(Address) == 336 && offsetof(Address, canonical) == 24 &&
                  offsetof(Address, addr) == 32 && offsetof(Address, next) == 40 &&
                  offsetof(Address, storage) == 48 && offsetof(Address, text) == 80);
    using Records = std::vector<Address>;
    std::map<Address*, Records> records_;
    static bool numeric(const char* name) {
        uint8_t bytes[16];
        return parseLiteral(AF_INET, name, bytes) || parseLiteral(AF_INET6, name, bytes);
    }
    static void translateAddress(Address& out, const addrinfo& in, bool first) {
        out.flags = in.ai_flags & 7;
        out.family = in.ai_family == AF_INET ? 2 : 23;
        out.type = in.ai_socktype;
        out.protocol = in.ai_protocol;
        out.size = in.ai_addrlen;
        out.addr = out.storage;
        std::memcpy(out.addr, in.ai_addr, out.family == 2 ? 8 : out.size);
        out.addr[0] = out.family;
        out.addr[1] = 0;
        if (first && in.ai_canonname) {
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
            translateAddress(target, *item, index == 1);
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
    static int addresses(const char* name, const char* service, const void* hints, Address** out) {
        if (!active()) {
            return 10093;
        }
        if (!out) {
            return returnError(10022);
        }
        *out = nullptr;
        // Validate and resolve the same snapshot, even if a guest worker
        // changes the original buffer during the call.
        std::string node(name ? name : "");
        if (!node.empty() && strcasecmp(node.c_str(), "localhost") && !numeric(node.c_str())) {
            return returnError(11001);
        }
        addrinfo wanted{};
        if (hints) {
            int words[4];
            std::memcpy(words, hints, sizeof(words));
            const auto& [flags, family, type, protocol] = words;
            if (family != 0 && family != 2 && family != 23) {
                return returnError(10047);
            }
            wanted.ai_family = family == 23 ? AF_INET6 : family;
            wanted.ai_flags = (flags & 0x507) | ((flags & 8) ? AI_NUMERICSERV : 0);
            wanted.ai_socktype = type;
            wanted.ai_protocol = protocol;
        }
        addrinfo* list = nullptr;
        int error = ::getaddrinfo(name ? node.c_str() : nullptr, service, &wanted, &list);
        if (error) {
            return returnError(fromLookup(error));
        }
        std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> lifetime(list, ::freeaddrinfo);
        return collect(list, out);
    }
    // WSAPOLLFD is 16 bytes on Win64. The guest array can be unaligned;
    // only revents is ever written, including for a retired socket.
    struct PollEntry {
        uint64_t id;
        uint16_t events, returned;
        uint32_t padding;
        constexpr short interests() const {
            return ((events & 0x300) ? POLLIN : 0) | ((events & 0x30) ? POLLOUT : 0);
        }
        static constexpr uint16_t response(const pollfd& item) {
            uint16_t bits = 0;
            if (item.fd < 0 || (item.revents & POLLNVAL)) {
                bits |= 4;
            }
            if (item.revents & POLLIN) {
                bits |= 0x100;
            }
            if (item.revents & POLLOUT) {
                bits |= 0x10;
            }
            if (item.revents & POLLERR) {
                bits |= 1;
            }
            if (item.revents & POLLHUP) {
                bits |= 2;
            }
            return bits;
        }
    };
    static_assert(sizeof(PollEntry) == 16 && offsetof(PollEntry, returned) == 10);
    static int pollSockets(uint8_t* entries, uint32_t count, int timeout) {
        static_assert(PollEntry{1, 0x210, 0, 0}.interests() == (POLLIN | POLLOUT));
        static_assert(PollEntry::response({-1, 0, 0}) == 4);
        static_assert(PollEntry::response({1, 0, POLLIN | POLLHUP}) == 0x102);
        static_assert(PollEntry::response({1, 0, POLLOUT | POLLERR}) == 0x11);
        auto& self = current();
        std::unique_lock lock(self.lock_);
        if (!self.references_) {
            return fail(10093);
        }
        if (!entries && count) {
            return fail(10014);
        }
        std::vector<Handle> pins;
        std::vector<pollfd> fds;
        for (size_t i = 0; i < count; ++i) {
            PollEntry entry;
            std::memcpy(&entry, entries + i * sizeof(entry), sizeof(entry));
            int fd = -1;
            auto it = self.sockets_.find(entry.id);
            if (it != self.sockets_.end()) {
                fd = it->second->fd;
                pins.push_back(it->second);
            }
            fds.push_back({fd, entry.interests(), 0});
        }
        lock.unlock();
        if (::poll(fds.data(), count, timeout) < 0) {
            return fail(errorCode(errno));
        }
        int ready = 0;
        for (size_t i = 0; i < count; ++i) {
            auto bits = PollEntry::response(fds[i]);
            auto offset = i * sizeof(PollEntry) + offsetof(PollEntry, returned);
            std::memcpy(entries + offset, &bits, sizeof(bits));
            ready += bits != 0;
        }
        return ready;
    }
    struct Set {
        uint32_t count, padding;
        uint64_t ids[64];
        std::span<const uint64_t> entries() const {
            return {ids, std::min(count, 64u)};
        }
    };
    static_assert(sizeof(Set) == 520 && offsetof(Set, ids) == 8);
    struct Watch {
        Handle socket;
        uint64_t id;
    };
    struct Selection {
        std::array<Set*, 3> outputs;
        std::array<std::vector<Watch>, 3> watches{};

        // Take all three snapshots under one lock. No descriptor can be
        // recycled while select or its large-descriptor fallback is running.
        bool pin() {
            auto& self = current();
            std::scoped_lock lock(self.lock_);
            if (!self.references_) {
                fail(10093);
                return false;
            }
            for (size_t i = 0; i < outputs.size(); ++i) {
                if (!outputs[i]) {
                    continue;
                }
                for (auto id : outputs[i]->entries()) {
                    auto it = self.sockets_.find(id);
                    if (it == self.sockets_.end()) {
                        fail(10038);
                        return false;
                    }
                    watches[i].push_back({it->second, id});
                }
            }
            return true;
        }
        int keep(auto ready) const {
            int total = 0;
            for (size_t i = 0; i < outputs.size(); ++i) {
                auto* out = outputs[i];
                if (!out) {
                    continue;
                }
                out->count = 0;
                for (auto& watch : watches[i]) {
                    if (ready(i, watch.socket->fd)) {
                        out->ids[out->count++] = watch.id;
                    }
                }
                total += int(out->count);
            }
            return total;
        }
        int viaPoll(const int* timeout) const {
            int ms = -1;
            if (timeout) {
                if (timeout[0] < 0 || timeout[1] < 0) {
                    return fail(10022);
                }
                auto rounded = int64_t(timeout[0]) * 1000 + (int64_t(timeout[1]) + 999) / 1000;
                ms = int(std::min<int64_t>(INT_MAX, rounded));
            }
            constexpr short events[]{POLLIN, POLLOUT, POLLPRI};
            std::vector<pollfd> fds;
            std::map<int, size_t> indices;
            for (size_t i = 0; i < watches.size(); ++i) {
                for (auto& watch : watches[i]) {
                    int fd = watch.socket->fd;
                    auto [it, added] = indices.try_emplace(fd, fds.size());
                    if (added) {
                        fds.push_back({fd, 0, 0});
                    }
                    fds[it->second].events |= events[i];
                }
            }
            if (::poll(fds.data(), fds.size(), ms) < 0) {
                return fail(errorCode(errno));
            }
            constexpr short masks[]{POLLIN | POLLHUP | POLLERR, POLLOUT | POLLERR,
                                    POLLPRI | POLLERR};
            return keep([&](size_t i, int fd) { return fds[indices.at(fd)].revents & masks[i]; });
        }
        int wait(const int* timeout) const {
            std::array<fd_set, 3> sets{};
            int limit = 0;
            for (size_t i = 0; i < watches.size(); ++i) {
                for (auto& watch : watches[i]) {
                    int fd = watch.socket->fd;
                    if (fd >= FD_SETSIZE) {
                        return viaPoll(timeout);
                    }
                    FD_SET(fd, &sets[i]);
                    limit = std::max(limit, fd + 1);
                }
            }
            timeval tv{};
            if (timeout) {
                tv = {timeout[0], timeout[1]};
            }
            if (::select(limit, &sets[0], &sets[1], &sets[2], timeout ? &tv : nullptr) < 0) {
                return fail(errorCode(errno));
            }
            return keep([&](size_t i, int fd) { return FD_ISSET(fd, &sets[i]); });
        }
    };
    static int selectSockets(int, Set* reads, Set* writes, Set* errors, const int* timeout) {
        Selection selection{{reads, writes, errors}};
        return selection.pin() ? selection.wait(timeout) : -1;
    }
    static int contains(uint64_t id, const Set* set) {
        return set && std::ranges::contains(set->entries(), id);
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
        host.bind("WSAIoctl", "iwiwiwiii>w", wsaControl);
        host.bind("setsockopt", "iwwiw>w", setOption);
        host.bind("getsockopt", "iwwii>w", getOption);
        host.bind("select", "wiiii>w", selectSockets);
        host.bind("WSAPoll", "iww>w", pollSockets);
        host.bind("getaddrinfo", "iiii>w", addresses);
        host.bind(
            "freeaddrinfo", "i>v", +[](Address* results) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                self.records_.erase(results);
            });
        host.bind("getnameinfo", "iwiwiww>w", nameInfo);
        host.bind("gethostname", "iw>w", localName);
        host.bind("gethostbyname", "i>i", lookup);
        host.bind("WSAStartup", "hi>w", startup);
        host.bind("WSACleanup", ">w", cleanup);
        host.bind(
            "WSAGetLastError", ">w",
            +[]() { return uint32_t(guest_load(Binding::caller().gs + 0x68, 32)); });
        host.bind("WSASetLastError", "w>v", ThreadEnvironment::setError);
        host.bind("__WSAFDIsSet", "ii>w", contains);
        // The guest is little-endian regardless of the host's byte order.
        host.bind("htonl", "w>w", std::byteswap<uint32_t>);
        host.bind("htons", "h>h", std::byteswap<uint16_t>);
        host.bind("ntohl", "w>w", std::byteswap<uint32_t>);
        host.bind("ntohs", "h>h", std::byteswap<uint16_t>);
        host.bind("inet_pton", "wii>w", parseAddress);
        host.bind("inet_ntop", "wiii>i", showAddress);
        host.bind(
            "inet_addr", "i>w",
            +[](const char* text) { return text ? ::inet_addr(text) : UINT32_MAX; });
        host.bind(
            "inet_ntoa", "w>i", +[](uint32_t value) {
                thread_local char text[INET_ADDRSTRLEN];
                std::memset(text, 0, sizeof(text));
                return ::inet_ntop(AF_INET, &value, text, sizeof text);
            });
    }
};
std::shared_ptr<Winsock> bindWinsock(Host& host) {
    return std::make_shared<Winsock>(host);
}
} // namespace martini::xbox
