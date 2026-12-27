#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
namespace martini::xbox {
class WindowMessages {
    struct Class {
        uint32_t size, style;
        uint64_t handler, extra, instance, icon, cursor, background, menu;
        const char* name;
        uint64_t small;
    };
    struct Window {
        uint64_t handler;
        std::thread::id thread;
        bool visible = false;
    };
    struct Message {
        uint64_t hwnd;
        uint32_t code, pad;
        uint64_t w, l;
        uint32_t time, x, y, reserved;
    };
    static_assert(sizeof(Class) == 80 && sizeof(Message) == 48);
    std::mutex lock_;
    std::map<uint16_t, uint64_t> handlers_;
    std::map<std::string, uint16_t> classes_;
    std::map<uint64_t, Window> windows_;
    std::map<std::thread::id, std::deque<Message>> messages_;
    static WindowMessages& current() {
        return *ThreadEnvironment::currentHost().windows_;
    }
    static uint16_t registerClass(const Class* desc) {
        if (!desc || desc->size != sizeof(Class) || !desc->name || !desc->handler) {
            ThreadEnvironment::setError(87);
            return 0;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        uint16_t atom = 0xc001 + self.handlers_.size();
        if (!atom || !self.classes_.emplace(desc->name, atom).second) {
            ThreadEnvironment::setError(1410);
            return 0;
        }
        self.handlers_.emplace(atom, desc->handler);
        return atom;
    }
    uint16_t atom(uint64_t value) {
        if (value <= UINT16_MAX) {
            return value;
        }
        auto it = classes_.find(reinterpret_cast<const char*>(value));
        return it == classes_.end() ? 0 : it->second;
    }
    static uint64_t create(uint32_t, uint64_t name, uint64_t, uint32_t style, int, int, int, int,
                           uint64_t, uint64_t, uint64_t, uint64_t) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto it = self.handlers_.find(self.atom(name));
        if (it == self.handlers_.end()) {
            ThreadEnvironment::setError(1407);
            return 0;
        }
        uint64_t id = (self.windows_.size() + 1) << 4;
        self.windows_.emplace(
            id, Window{it->second, std::this_thread::get_id(), bool(style & 0x10000000)});
        return id;
    }
    static uint32_t show(uint64_t window, uint32_t command) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto it = self.windows_.find(window);
        if (it == self.windows_.end()) {
            ThreadEnvironment::setError(1400);
            return 0;
        }
        return std::exchange(it->second.visible, command != 0);
    }
    static uint32_t post(uint64_t hwnd, uint32_t code, uint64_t w, uint64_t l) {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto thread = std::this_thread::get_id();
        if (hwnd) {
            auto it = self.windows_.find(hwnd);
            if (it == self.windows_.end()) {
                ThreadEnvironment::setError(1400);
                return 0;
            }
            thread = it->second.thread;
        }
        using namespace std::chrono;
        auto time = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
        self.messages_[thread].push_back({hwnd, code, 0, w, l, uint32_t(time), 0, 0, 0});
        return 1;
    }
    static uint32_t peek(Message* out, uint64_t hwnd, uint32_t low, uint32_t high, uint32_t flags) {
        if (!out) {
            return 0;
        }
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        auto& queue = self.messages_[std::this_thread::get_id()];
        auto it = std::find_if(queue.begin(), queue.end(), [&](const Message& m) {
            if (m.code == 18) {
                return true;
            }
            if (hwnd && m.hwnd != (hwnd == UINT64_MAX ? 0 : hwnd)) {
                return false;
            }
            return !(low | high) || (low <= m.code && m.code <= high);
        });
        if (it == queue.end()) {
            return 0;
        }
        *out = *it;
        if (flags & 1) {
            queue.erase(it);
        }
        return 1;
    }
    static uint64_t dispatch(const Message* msg) {
        if (!msg) {
            return 0;
        }
        auto& self = current();
        uint64_t handler;
        {
            std::scoped_lock guard(self.lock_);
            auto it = self.windows_.find(msg->hwnd);
            if (it == self.windows_.end()) {
                return 0;
            }
            handler = it->second.handler;
        }
        auto result = ThreadEnvironment::currentHost().invokeAddress(
            handler, std::array<uint64_t, 4>{msg->hwnd, msg->code, msg->w, msg->l});
        return result ? result->r[0] : 0;
    }
    static uint32_t translate(const Message* msg) {
        if (!msg || msg->code != 0x100 || msg->w < 32 || msg->w > 126) {
            return 0;
        }
        return post(msg->hwnd, 0x102, msg->w, msg->l);
    }

  public:
    explicit WindowMessages(Host& host) {
        host.bind("RegisterClassExA", "i>h", registerClass);
        host.bind("CreateWindowExA", "wiiwwwwwiiii>i", create);
        host.bind("ShowWindow", "iw>w", show);
        host.bind("PeekMessageA", "iiwww>w", peek);
        host.bind("PostMessageA", "iwii>w", post);
        host.bind("PostQuitMessage", "w>v", +[](int code) { post(0, 18, code, 0); });
        host.bind("DispatchMessageA", "i>i", dispatch);
        host.bind("TranslateMessage", "i>w", translate);
        host.bind(
            "DefWindowProcA", "iwii>i",
            +[](uint64_t, uint32_t code, uint64_t, uint64_t) -> uint64_t { return code == 0x81; });
    }
};
std::shared_ptr<WindowMessages> bindWindows(Host& host) {
    return std::make_shared<WindowMessages>(host);
}
} // namespace martini::xbox
