// WinHTTP's offline behavior and Win64 layouts follow BareMetalVI host_posix/winhttp.rs.
#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <string_view>
namespace martini::xbox {
namespace {
using Text = std::u16string_view;
uint32_t error(uint32_t code) {
    ThreadEnvironment::setError(code);
    return 0;
}
struct Component {
    char16_t* text;
    uint32_t length, number;
    bool put(Text part) {
        if (!text) {
            if (length) {
                text = part.empty() ? nullptr : const_cast<char16_t*>(part.data());
                length = uint32_t(part.size());
            }
            return true;
        }
        if (length <= part.size()) {
            length = uint32_t(part.size() + 1);
            return false;
        }
        if (!part.empty()) {
            std::memmove(text, part.data(), 2 * part.size());
        }
        text[part.size()] = 0;
        length = uint32_t(part.size());
        return true;
    }
};
struct Components {
    uint32_t size, padding;
    Component scheme, host, user, password, path, extra;
};
static_assert(sizeof(Components) == 104);
struct Url {
    Text scheme, host, user, password, path, extra;
    uint32_t type = 0, port = 0;
    bool server(Text address) {
        auto colon = address.rfind(u':');
        if (address.starts_with(u'[')) {
            auto end = address.find(u']');
            if (end == Text::npos) {
                return false;
            }
            host = address.substr(1, end - 1);
            if (end + 1 == address.size()) {
                return !host.empty();
            }
            if (colon != end + 1) {
                return false;
            }
        } else {
            host = address.substr(0, colon);
        }
        if (host.empty()) {
            return false;
        }
        if (colon == Text::npos) {
            return true;
        }
        return parsePort(address.substr(colon + 1));
    }
    bool parsePort(Text digits) {
        port = 0;
        for (auto c : digits) {
            if (c < u'0' || c > u'9') {
                return false;
            }
            port = port * 10 + c - u'0';
            if (port > 65535) {
                return false;
            }
        }
        return !digits.empty();
    }
    bool authority(Text text) {
        auto at = text.rfind(u'@');
        if (at == Text::npos) {
            return server(text);
        }
        auto credentials = text.substr(0, at);
        auto split = credentials.find(u':');
        user = credentials.substr(0, split);
        if (split != Text::npos) {
            password = credentials.substr(split + 1);
        }
        return server(text.substr(at + 1));
    }
    uint32_t parse(Text text) {
        auto slash = text.find(u"://");
        if (slash != 4 && slash != 5) {
            return 12006;
        }
        scheme = text.substr(0, slash);
        std::u16string lower(scheme);
        for (auto& c : lower) {
            if (c >= u'A' && c <= u'Z') {
                c += 32;
            }
        }
        if (lower != u"http" && lower != u"https") {
            return 12006;
        }
        type = slash - 3;
        port = type == 1 ? 80 : 443;
        text.remove_prefix(slash + 3);
        auto end = text.find_first_of(u"/?#");
        if (!authority(text.substr(0, end))) {
            return 12005;
        }
        if (end != Text::npos) {
            auto tail = text.substr(end);
            auto split = tail.find_first_of(u"?#");
            path = tail.substr(0, split);
            if (split != Text::npos) {
                extra = tail.substr(split);
            }
        }
        return 0;
    }
    bool fill(Components& c) const {
        return c.scheme.put(scheme) && c.host.put(host) && c.user.put(user) &&
               c.password.put(password) && c.path.put(path) && c.extra.put(extra);
    }
};
uint32_t crackUrl(const char16_t* address, uint32_t length, uint32_t, Components* out) {
    if (!address || !out || out->size != sizeof(*out)) {
        return error(87);
    }
    Url url;
    if (auto code = url.parse(length ? Text(address, length) : Text(address))) {
        return error(code);
    }
    if (!url.fill(*out)) {
        return error(122);
    }
    out->scheme.number = url.type;
    std::memcpy(&out->host.number, &url.port, 2);
    return 1;
}
} // namespace
class OfflineHttp {
    enum Kind { session, connection, request };
    struct Object {
        Kind kind;
        uint64_t callback = 0, context = 0;
        uint32_t flags = 0;
        std::map<uint32_t, std::vector<uint8_t>> options{};
        std::array<uint32_t, 4> timeouts{};
        std::u16string headers{};
    };
    std::mutex lock_;
    uint64_t next_ = 0x10000;
    std::map<uint64_t, Object> objects_;
    static OfflineHttp& current() {
        return *ThreadEnvironment::currentHost().http_;
    }
    Object* find(uint64_t handle, std::optional<Kind> expected = {}) {
        auto it = objects_.find(handle);
        if (it == objects_.end()) {
            error(6);
            return nullptr;
        }
        if (expected && it->second.kind != *expected) {
            error(12018);
            return nullptr;
        }
        return &it->second;
    }
    static uint64_t create(Kind kind, uint64_t parent = 0, const char16_t* server = nullptr) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        Object object{kind};
        if (kind != session) {
            auto* source = self.find(parent, kind == connection ? session : connection);
            if (!source) {
                return 0;
            }
            if (kind == connection && (!server || !*server)) {
                return error(87);
            }
            object.callback = source->callback;
            object.context = source->context;
            object.flags = source->flags;
        }
        auto id = self.next_;
        self.next_ += 16;
        self.objects_.emplace(id, std::move(object));
        return id;
    }
    static uint32_t send(uint64_t h, uint64_t, uint32_t, uint64_t, uint32_t, uint32_t,
                         uint64_t context) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto* obj = self.find(h, request);
        if (!obj) {
            return 0;
        }
        if (context) {
            obj->context = context;
        }
        return error(12029);
    }
    static uint32_t notSent(uint64_t h) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        return self.find(h, request) ? error(12019) : 0;
    }
    static uint32_t headers(uint64_t h, const char16_t* data, uint32_t n, uint32_t) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto* obj = self.find(h, request);
        if (!obj) {
            return 0;
        }
        if (!data) {
            return error(87);
        }
        obj->headers.append(!n || n == UINT32_MAX ? Text(data) : Text(data, n));
        obj->headers += u"\r\n";
        return 1;
    }
    static uint32_t timeouts(uint64_t h, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto* obj = self.find(h);
        if (!obj) {
            return 0;
        }
        obj->timeouts = {a, b, c, d};
        return 1;
    }
    static uint32_t setOption(uint64_t h, uint32_t opt, const uint8_t* data, uint32_t n) {
        if (!data && n) {
            return error(87);
        }
        if (!h) {
            return 1;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto* obj = self.find(h);
        if (!obj) {
            return 0;
        }
        if (opt == 45 && n >= 8) {
            std::memcpy(&obj->context, data, 8);
        }
        auto& value = obj->options[opt];
        value.resize(n);
        if (n) {
            std::memcpy(value.data(), data, n);
        }
        return 1;
    }
    static uint32_t getOption(uint64_t h, uint32_t opt, uint8_t* data, uint32_t* length) {
        if (!length) {
            return error(87);
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto* obj = self.find(h);
        if (!obj) {
            return 0;
        }
        std::span<const uint8_t> bytes;
        if (opt == 45) {
            bytes = {reinterpret_cast<const uint8_t*>(&obj->context), 8};
        } else if (auto it = obj->options.find(opt); it != obj->options.end()) {
            bytes = it->second;
        } else {
            return error(12009);
        }
        auto room = *length;
        *length = uint32_t(bytes.size());
        if (!data || room < bytes.size()) {
            return error(122);
        }
        if (!bytes.empty()) {
            std::memcpy(data, bytes.data(), bytes.size());
        }
        return 1;
    }
    static uint64_t callback(uint64_t h, uint64_t fn, uint32_t flags, uint64_t) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto* obj = self.find(h);
        if (!obj) {
            return UINT64_MAX;
        }
        auto previous = obj->callback;
        obj->callback = fn;
        obj->flags = flags;
        return previous;
    }
    static uint32_t close(uint64_t h) {
        auto& self = current();
        std::unique_lock lock(self.lock_);
        auto node = self.objects_.extract(h);
        if (!node) {
            return error(6);
        }
        lock.unlock();
        auto& obj = node.mapped();
        if (obj.callback && (obj.flags & 0x800)) {
            std::array<uint64_t, 5> args{h, obj.context, 0x800, reinterpret_cast<uint64_t>(&h), 8};
            ThreadEnvironment::currentHost().invokeAddress(obj.callback, args);
        }
        return 1;
    }

  public:
    explicit OfflineHttp(Host& host) {
        host.bind(
            "WinHttpOpen", "iwiiw>i",
            +[](uint64_t, uint32_t, uint64_t, uint64_t, uint32_t) { return create(session); });
        host.bind(
            "WinHttpConnect", "iihw>i", +[](uint64_t h, const char16_t* name, uint16_t, uint32_t) {
                return create(connection, h, name);
            });
        host.bind(
            "WinHttpOpenRequest", "iiiiiiw>i",
            +[](uint64_t h, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t) {
                return create(request, h);
            });
        host.bind("WinHttpSendRequest", "iiwiwwi>w", send);
        for (auto name : {"WinHttpReceiveResponse", "WinHttpQueryDataAvailable", "WinHttpReadData",
                          "WinHttpWriteData", "WinHttpQueryHeaders"}) {
            host.bind(name, "i>w", notSent);
        }
        host.bind("WinHttpAddRequestHeaders", "iiww>w", headers);
        host.bind("WinHttpSetTimeouts", "iwwww>w", timeouts);
        host.bind("WinHttpSetOption", "iwiw>w", setOption);
        host.bind("WinHttpQueryOption", "iwii>w", getOption);
        host.bind("WinHttpSetStatusCallback", "iiwi>i", callback);
        host.bind("WinHttpCloseHandle", "i>w", close);
        host.bind("WinHttpCrackUrl", "iwwi>w", crackUrl);
    }
};
std::shared_ptr<OfflineHttp> bindOfflineHttp(Host& host) {
    return std::make_shared<OfflineHttp>(host);
}
} // namespace martini::xbox
