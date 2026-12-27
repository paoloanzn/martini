#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <set>

namespace martini::xbox {
namespace {
constexpr uint32_t invalid = 0x80070057, exhausted = 0x8007000e, fail = 0x80004005;
struct Shape {
    uint32_t counts[6];
    uint64_t arrays[6];
    uint32_t addresses[6];
};
static_assert(sizeof(Shape) == 96);
struct Block {
    std::unique_ptr<void, decltype(&std::free)> data;
    uint32_t address, size;
};
} // namespace
class AudioProcessor {
    Host& host_;
    std::mutex lock_;
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    std::map<uint64_t, Block> live_;
    std::map<uint32_t, uint64_t> bases_;
    std::map<uint32_t, uint32_t> free_{{65536, UINT32_MAX}};
    bool created_ = false;
    std::optional<Shape> shape_;
    static AudioProcessor& current() {
        return *ThreadEnvironment::currentHost().processor_;
    }
    static uint32_t create(uint32_t cached, uint32_t) {
        if (!cached) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        return std::exchange(self.created_, true) ? 0x8aca0001 : 0;
    }
    uint32_t reserve(uint32_t size, uint64_t alignment) {
        created_ = true;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            auto [begin, end] = *it;
            auto at = (begin + alignment - 1) & ~(alignment - 1);
            if (at + size > end) {
                continue;
            }
            free_.erase(it);
            if (begin < at) {
                free_[begin] = at;
            }
            if (at + size < end) {
                free_[at + size] = end;
            }
            return at;
        }
        return 0;
    }
    void reclaim(uint32_t first, uint32_t last) {
        auto next = free_.lower_bound(first);
        if (next != free_.begin() && std::prev(next)->second == first) {
            first = std::prev(next)->first;
            free_.erase(std::prev(next));
        }
        if (next != free_.end() && next->first == last) {
            last = next->second;
            free_.erase(next);
        }
        free_[first] = last;
    }
    bool allocate(uint64_t* out, uint32_t* apu, uint32_t size, uint32_t alignment) {
        auto at = reserve(size, alignment);
        if (!at) {
            return false;
        }
        auto data = std::calloc(size_t(size) + alignment - 1, 1);
        if (!data) {
            reclaim(at, at + size);
            return false;
        }
        auto address =
            (reinterpret_cast<uint64_t>(data) + alignment - 1) & ~uint64_t(alignment - 1);
        live_.emplace(address, Block{{data, std::free}, at, size});
        bases_.emplace(at, address);
        *out = address;
        if (apu) {
            *apu = at;
        }
        return true;
    }
    void drop(uint64_t ptr) {
        auto it = live_.find(ptr);
        if (it == live_.end()) {
            return;
        }
        auto start = it->second.address;
        reclaim(start, start + it->second.size);
        bases_.erase(start);
        live_.erase(it);
    }
    static uint32_t alloc(uint64_t* out, uint32_t* apu, uint32_t size, uint32_t alignment,
                          uint32_t) {
        if (!out || !size || alignment < 4 || !std::has_single_bit(alignment)) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        return self.allocate(out, apu, size, alignment) ? 0 : exhausted;
    }
    static uint32_t map(uint64_t ptr) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto it = self.live_.upper_bound(ptr);
        if (it == self.live_.begin()) {
            return 0;
        }
        --it;
        auto offset = ptr - it->first;
        return offset < it->second.size ? it->second.address + offset : 0;
    }
    uint64_t resolve(uint32_t address, size_t size) {
        auto it = bases_.upper_bound(address);
        if (it == bases_.begin()) {
            return 0;
        }
        --it;
        auto offset = address - it->first;
        auto bytes = live_.at(it->second).size;
        return offset <= bytes && size <= bytes - offset ? it->second + offset : 0;
    }
    static uint32_t createShape(void* bytes) {
        if (!bytes) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (self.shape_) {
            return fail;
        }
        Shape s{};
        std::memcpy(s.counts, bytes, sizeof s.counts);
        constexpr uint64_t widths[] = {32, 256, 256, 16, 64, 256};
        for (unsigned i = 0; i < 6; ++i) {
            auto size = s.counts[i] * widths[i];
            if (!size) {
                continue;
            }
            if (size > UINT32_MAX || !self.allocate(&s.arrays[i], &s.addresses[i], size, 256)) {
                for (auto ptr : s.arrays) {
                    self.drop(ptr);
                }
                return exhausted;
            }
        }
        self.shape_ = s;
        std::memcpy(bytes, &s, sizeof s);
        return 0;
    }
    static uint32_t releaseShape() {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        if (!self.shape_) {
            return fail;
        }
        for (auto ptr : self.shape_->arrays) {
            self.drop(ptr);
        }
        self.shape_.reset();
        return 0;
    }
    struct Message {
        uint32_t kind, dropped, usec;
        std::array<uint32_t, 4> data;
    };
    static_assert(sizeof(Message) == 28);
    struct Port {
        uint64_t* methods;
        std::chrono::steady_clock::time_point start;
        bool connected = false;
        uint32_t mask = 0, capacity = 0, dropped = 0;
        std::deque<Message> messages;
        void post(uint32_t type, std::array<uint32_t, 4> data = {}) {
            if (!(mask & type)) {
                return;
            }
            if (messages.size() >= capacity) {
                if (dropped < UINT32_MAX) {
                    ++dropped;
                }
                return;
            }
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (type == 16) {
                // One ACP frame is 128 samples at 48 kHz.
                using Frames = std::chrono::duration<uint64_t, std::ratio<1, 375>>;
                data[3] = std::chrono::duration_cast<Frames>(elapsed).count();
            }
            auto usec = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
            messages.push_back({type, std::exchange(dropped, 0), uint32_t(usec), data});
        }
    };
    std::array<uint64_t, 6> methods_{};
    std::set<uint32_t> reported_;
    std::map<Port*, std::unique_ptr<Port>> ports_;
    static uint32_t open(Port** out) {
        if (!out) {
            return invalid;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto port = std::make_unique<Port>();
        port->methods = self.methods_.data();
        port->start = self.start_;
        *out = port.get();
        self.ports_[*out] = std::move(port);
        return 0;
    }
    static uint32_t connect(Port* port, uint32_t commands, uint32_t messages) {
        if (!commands) {
            return invalid;
        }
        std::scoped_lock lock(current().lock_);
        port->connected = true;
        port->capacity = messages;
        return 0;
    }
    static uint32_t disconnect(Port* port) {
        std::scoped_lock lock(current().lock_);
        if (!port->connected) {
            return fail;
        }
        port->post(0x80);
        port->connected = false;
        return 0;
    }
    void notify(uint32_t notification) {
        auto address = resolve(notification, sizeof(uint32_t));
        if (!address) {
            return;
        }
        // A guest worker polls this word without taking the port lock. A packed
        // destination may straddle an alignment boundary, but never a heap block.
        if (address % alignof(uint32_t) == 0) {
            std::atomic_ref(*reinterpret_cast<uint32_t*>(address))
                .store(1, std::memory_order_release);
        } else {
            auto bytes = reinterpret_cast<volatile uint8_t*>(address);
            bytes[3] = 0;
            bytes[2] = 0;
            bytes[1] = 0;
            bytes[0] = 1;
        }
    }
    static uint32_t submit(Port* port, uint32_t command, uint64_t id, uint32_t, uint64_t data,
                           uint32_t notification) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto word = [&](size_t k) { return data ? uint32_t(guest_load(data + k * 4, 32)) : 0; };
        switch (command) {
        case 1:
            port->post(2, {word(1)});
            break;
        case 2:
            port->mask |= word(0);
            break;
        case 3:
            port->mask &= ~word(0);
            break;
        default:
            // SHAPE commands without a software transform are still acknowledged.
            if (self.host_.diagnostic() && self.reported_.insert(command).second) {
                std::fprintf(stderr, "acknowledging unimplemented audio command: %u\n", command);
            }
            break;
        }
        if (id) {
            port->post(16, {command, uint32_t(id), uint32_t(id >> 32)});
        }
        if (notification) {
            self.notify(notification);
        }
        return 0;
    }
    static uint8_t pop(Port* port, void* out) {
        std::scoped_lock lock(current().lock_);
        auto& queue = port->messages;
        if (queue.empty()) {
            return 0;
        }
        if (out) {
            std::memcpy(out, &queue.front(), sizeof(Message));
        }
        queue.pop_front();
        return 1;
    }
    void bindPorts() {
        host_.bind("AcpHalCreate", "i>w", open);
        methods_[0] = host_.method("iww>w", connect);
        methods_[1] = host_.method("i>w", disconnect);
        methods_[2] = host_.method("iwiwiw>w", submit);
        methods_[3] = host_.method("ii>b", pop);
        methods_[4] = host_.method(
            "i>w", +[](Port* p) {
                std::scoped_lock lock(current().lock_);
                return uint32_t(p->messages.size());
            });
        methods_[5] = host_.method(
            "i>v", +[](Port* p) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                self.ports_.erase(p);
            });
    }

  public:
    explicit AudioProcessor(Host& host) : host_(host) {
        host.bind("ApuCreateHeap", "ww>w", create);
        host.bind("ApuAlloc", "iiwww>w", alloc);
        host.bind("ApuMapVirtualAddress", "i>w", map);
        host.bind(
            "ApuFree", "i>v", +[](uint64_t ptr) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                self.drop(ptr);
            });
        host.bind(
            "ApuMapApuAddress", "w>i", +[](uint32_t address) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                return self.resolve(address, 1);
            });
        host.bind(
            "ApuIsVirtualAddressValid", "iw>b", +[](uint64_t ptr, uint32_t alignment) {
                auto apu = map(ptr);
                return uint8_t(apu && (!alignment || apu % alignment == 0));
            });
        host.bind("AcpHalAllocateShapeContexts", "i>w", createShape);
        host.bind("AcpHalReleaseShapeContexts", ">w", releaseShape);
        bindPorts();
    }
};
std::shared_ptr<AudioProcessor> bindProcessor(Host& host) {
    return std::make_shared<AudioProcessor>(host);
}
} // namespace martini::xbox
