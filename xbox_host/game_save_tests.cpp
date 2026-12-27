#include "xbox_host/game_runtime.hpp"
#include "xbox_host/game_saves.hpp"
#include "xbox_host/import_dispatch.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <semaphore>
#include <unistd.h>

namespace {
using namespace martini::xbox;
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
struct Workspace {
    fs::path dir;
    Workspace() {
        auto tmp = (fs::temp_directory_path() / "martini-slot.XXXXXXXX").string();
        if (!mkdtemp(tmp.data())) {
            throw std::runtime_error("test folder");
        }
        dir = tmp;
    }
    ~Workspace() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
};
void check(bool valid, const char* why) {
    if (!valid) {
        throw std::runtime_error(why);
    }
}
struct Record {
    const char* name;
    uint32_t size, padding;
    const uint8_t* data;
};
SaveChanges readBack(const GameSaves& store, const SlotInfo& slot) {
    size_t size = slot.size() + slot.blobs.size() * sizeof(Record);
    for (auto& blob : slot.blobs) {
        size += blob.first.size() + 1;
    }
    Bytes layout(size, 0xaa);
    uint32_t count = 0;
    auto shortBuffer = std::span(layout).first(layout.size() - 1);
    check(store.read(slot.name, nullptr, count, shortBuffer) == SaveStatus::bufferSmall,
          "short read");
    check(!count && layout.front() == 0xaa, "partial result");
    check(store.read(slot.name, nullptr, count, layout) == SaveStatus::ok &&
              count == slot.blobs.size(),
          "read all");
    SaveChanges result;
    auto* next = layout.data() + count * sizeof(Record);
    for (uint32_t i = 0; i < count; ++i) {
        Record record;
        std::memcpy(&record, layout.data() + i * sizeof(Record), sizeof(Record));
        auto& [name, length] = slot.blobs[i];
        check(record.name == reinterpret_cast<char*>(next) && name == record.name,
              "name relocation");
        next += name.size() + 1;
        check(record.data == next && record.size == length && !record.padding, "data relocation");
        result.emplace(name, Bytes(record.data, record.data + length));
        next += length;
    }
    check(next == layout.data() + layout.size(), "size mismatch");
    return result;
}
extern "C" const GuestEntry saveCalls[5];
uint64_t ptr(const void* p) {
    return reinterpret_cast<uint64_t>(p);
}
Image runtimeImage() {
    Image image;
    image.size = 0x3000;
    image.imports = {{"xgameruntime.dll", "QueryApiImpl", 0x2800},
                     {"xgameruntime.dll", "XAsyncGetResultSize", 0x2808}};
    return image;
}
struct SaveInterface {
    Image image = runtimeImage();
    Host host;
    uint64_t area = 0, provider = 0;
    uint64_t block[7] = {};
    uint32_t method(unsigned index, std::initializer_list<uint64_t> args) {
        std::vector<uint64_t> call{area};
        call.insert(call.end(), args);
        uint64_t target = guest_load(guest_load(area, 64) + 8 * index, 64);
        return host.invokeAddress(target, call).value().r[0];
    }
    SaveInterface(const fs::path& title, const char* config) : host(image, title) {
        host.attach(saveCalls);
        check(host.link(image) == 2, "runtime import dispatch");
        constexpr uint8_t id[] = {0x58, 0x3f, 0x4c, 0x70, 0x29, 0xe6, 0xc2, 0x4c,
                                  0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2};
        constexpr uint8_t iid[] = {0xaf, 0xf3, 0xff, 0x1b, 0x4a, 0xf1, 0xa3, 0x40,
                                   0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9};
        auto query = host.invoke(0x2500, std::array{ptr(id), ptr(iid), ptr(&area)}).value();
        check(query.r[0] == 0 && area, "save GUID lookup");
        auto init =
            host.invoke(0x2510, std::array<uint64_t, 5>{area, 0, ptr(config), 0, ptr(block)})
                .value();
        check(!init.r[0] && !method(5, {ptr(block), ptr(&provider)}) && provider,
              "initialize save provider");
    }
    uint64_t open(const char* name) {
        uint64_t slot = 0;
        check(!method(16, {provider, ptr(name), ptr(&slot)}) && slot, "container handle");
        return slot;
    }
    void verify(const SlotInfo& slot, const SaveChanges& expected) {
        auto handle = open(slot.name.c_str());
        uint64_t summary[2] = {};
        check(!method(13, {provider, ptr(slot.name.c_str()), ptr(summary), host.address(0x2530)}) &&
                  summary[0] == 1 && summary[1] == slot.size(),
              "slot callback");
        summary[0] = summary[1] = 0;
        check(!method(19, {handle, 0, ptr(summary), host.address(0x2540)}) &&
                  summary[0] == expected.size() && summary[1] == slot.size(),
              "blob callbacks");
        check(!method(21, {handle, 0, 0, ptr(block)}), "async read");
        uint64_t size = 0;
        auto countResult = host.invokeAddress(guest_load(host.address(0x2808), 64),
                                              std::array{ptr(block), ptr(&size)})
                               .value();
        check(!countResult.r[0] && size > slot.size(), "result size");
        Bytes data(size);
        uint32_t count = 0;
        check(method(22, {ptr(block), size - 1, ptr(data.data()), ptr(&count)}) ==
                  uint32_t(SaveStatus::bufferSmall),
              "retryable result");
        check(!method(22, {ptr(block), size, ptr(data.data()), ptr(&count)}) &&
                  count == expected.size(),
              "async result");
        checkResult(data, expected);
        std::ranges::fill(data, 0);
        count = 0;
        auto immediate = host.invoke(0x2520, std::array<uint64_t, 6>{area, handle, 0, ptr(&count),
                                                                     size, ptr(data.data())})
                             .value();
        check(!immediate.r[0] && count == expected.size(), "six argument synchronous read");
        checkResult(data, expected);
        method(17, {handle});
        check(method(20, {handle, 0, ptr(&count), size, ptr(data.data())}) == 0x80070057,
              "stale container");
    }
    static void checkResult(const Bytes& data, const SaveChanges& expected) {
        for (size_t i = 0; i < expected.size(); ++i) {
            Record record;
            std::memcpy(&record, data.data() + i * sizeof(Record), sizeof(Record));
            check(ptr(record.name) >= ptr(data.data()) &&
                      ptr(record.data) + record.size <= ptr(data.data()) + data.size(),
                  "guest pointers");
            check(expected.at(record.name) == Bytes(record.data, record.data + record.size),
                  "guest data");
        }
    }
};
void testProvider(SaveInterface& api, uint64_t q) {
    struct Context {
        uint32_t counts[5]{};
        uint32_t done = 0;
    } ctx;
    auto callback = api.host.method(
        "i>v", +[](uint64_t* block) { ++reinterpret_cast<Context*>(block[1])->done; });
    auto provider = api.host.method(
        "wi>w", +[](uint32_t op, uint64_t* args) {
            auto& state = *reinterpret_cast<Context*>(args[3]);
            ++state.counts[op];
            if (op == 2) {
                *reinterpret_cast<uint32_t*>(args[2]) = 0x14356;
            }
            return op == 1 ? 0x8000000au : 0u;
        });
    uint64_t block[] = {q, ptr(&ctx), callback, 0, 0, 0, 0};
    auto b = ptr(block);
    check(!api.method(7, {b, ptr(&ctx), 97, 0, provider}) && api.method(3, {b, 0}) == 0x8000000a,
          "async begin");
    check(!api.method(9, {b, 0}) && !ctx.counts[1] && api.method(16, {q, 0, 0}) &&
              ctx.counts[1] == 1,
          "scheduled provider");
    api.method(10, {b, 0, 4});
    uint32_t v = 0;
    uint64_t used = 0;
    check(ctx.done == 1 && !api.method(4, {b, ptr(&used)}) && used == 4, "provider completion");
    check(api.method(11, {b, 96, 4, ptr(&v), 0}) == 0x80070057 &&
              api.method(11, {b, 97, 3, ptr(&v), 0}) == 0x8007007a,
          "provider identity and result size");
    check(!api.method(11, {b, 97, 4, ptr(&v), ptr(&used)}) && v == 0x14356 && ctx.counts[4] == 1 &&
              ctx.counts[2] == 1,
          "provider result");
    check(!api.method(7, {b, ptr(&ctx), 98, 0, provider}), "reuse block");
    api.method(5, {b});
    check(api.method(3, {b, 1}) == 0x80004004 && ctx.counts[3] == 1 && ctx.counts[4] == 2 &&
              ctx.done == 2,
          "provider canceled");
}
void testCleanupOrder(SaveInterface& api, uint64_t q) {
    struct Events {
        uint64_t blockStatus = 0, callbacks = 0;
    } events;
    auto callback =
        api.host.method("i>v", +[](uint64_t* b) { ++reinterpret_cast<Events*>(b[1])->callbacks; });
    auto provider = api.host.method(
        "wi>w", +[](uint32_t op, uint64_t* args) {
            if (op == 4) {
                auto* b = reinterpret_cast<uint64_t*>(args[0]);
                reinterpret_cast<Events*>(args[3])->blockStatus = b[4];
                b[2] = 0;
            }
            return op == 0 ? 0x80004005u : 0u;
        });
    uint64_t block[] = {q, ptr(&events), callback, 0, 0, 0, 0};
    auto b = ptr(block);
    check(!api.method(7, {b, ptr(&events), 22, 0, provider}) && api.method(3, {b, 1}) == 0x80004005,
          "publish failed begin");
    check(events.blockStatus == 0x8000000a && events.callbacks == 1,
          "cleanup before status, completion from original block");
}
void testAbandonedResult(SaveInterface& api) {
    uint64_t cleanups = 0, block[7]{}, user = 0;
    auto b = ptr(block);
    auto provider = api.host.method(
        "wi>w", +[](uint32_t op, uint64_t* args) {
            if (op == 4) {
                ++*reinterpret_cast<uint64_t*>(args[3]);
            }
            return 0u;
        });
    check(!api.method(7, {b, ptr(&cleanups), 97, 0, provider}), "begin abandoned result");
    api.method(10, {b, 0, 1});
    auto tasks = api.area;
    constexpr uint64_t id[] = {0x476391f901acd177, 0xe032ce55bbcc8ea3};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(id), ptr(&api.area)}).value().r[0],
          "user lookup for block reuse");
    check(api.method(8, {b, ptr(&user)}) == 0x80070057 && api.method(7, {0, b}) == 0x80070057 &&
              !cleanups,
          "reject mismatched provider and block reuse");
    std::ranges::fill(block, 0);
    check(!api.method(7, {0, b}) && cleanups == 1, "zeroed provider reused for built-in call");
    auto users = api.area;
    api.area = tasks;
    check(api.method(11, {b, 97, 8, ptr(&user), 0}) == 0x80070057, "built-in identity mismatch");
    api.area = users;
    check(!api.method(8, {b, ptr(&user)}) && user, "take reused result");
    api.area = tasks;
}
void testMonitorOrder(SaveInterface& api, uint64_t q) {
    struct Listener {
        SaveInterface* api;
        uint64_t queue, token = 0, calls = 0;
    } listener{&api, q};
    auto notify = api.host.method("iiw>v", +[](Listener* l, uint64_t, uint32_t) { ++l->calls; });
    auto remove = api.host.method(
        "ib>v", +[](Listener* l, uint8_t) { l->api->method(24, {l->queue, l->token}); });
    check(!api.method(23, {q, ptr(&listener), notify, ptr(&listener.token)}) && listener.token &&
              !api.method(18, {q, 1, ptr(&listener), remove}) && !listener.calls,
          "immediate callback unregisters before queue notification");
}
void testPoolGrowth(SaveInterface& api) {
    struct Group {
        std::counting_semaphore<10> started{0}, finished{0}, release{0};
    } group;
    auto wait = api.host.method(
        "ib>v", +[](Group* data, uint8_t) {
            data->started.release();
            data->release.acquire();
            data->finished.release();
        });
    uint64_t q = 0;
    check(!api.method(12, {1, 1, ptr(&q)}), "pool ports");
    for (int i = 0; i < 9; ++i) {
        check(!api.method(18, {q, 0, ptr(&group), wait}), "queue blocking job");
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    unsigned ready = 0;
    while (ready < 9 && group.started.try_acquire_until(deadline)) {
        ++ready;
    }
    group.release.release(9);
    for (int i = 0; i < 9; ++i) {
        group.finished.acquire();
    }
    check(ready == 9, "a blocked pool starts a worker for dependent callbacks");
}
void testQueueTermination(SaveInterface& api) {
    struct Order {
        unsigned value = 0;
    };
    struct Item {
        Order* order;
        unsigned index;
    };
    Order order;
    Item first{&order, 1}, second{&order, 2}, shared{&order, 3};
    uint64_t q = 0, work = 0, alias = 0;
    check(!api.method(12, {0, 0, ptr(&q)}) && !api.method(14, {q, 0, ptr(&work)}) &&
              !api.method(13, {work, work, ptr(&alias)}),
          "manual shared ports");
    auto callback = api.host.method(
        "ib>v", +[](Item* item, uint8_t canceled) {
            item->order->value = item->order->value * 10 + (canceled ? item->index : 9);
        });
    check(!api.method(19, {q, 0, 60000, ptr(&first), callback}) &&
              !api.method(19, {q, 0, 30000, ptr(&second), callback}) &&
              !api.method(18, {alias, 0, ptr(&shared), callback}),
          "queue delayed and shared work");
    check(!api.method(22, {q, 0, 0, 0}) && order.value == 312 && !api.method(16, {alias, 0, 0}),
          "drain shared port then cancel delays in submission order");
    auto fn = api.host.method("i>w", +[](uint64_t*) { return 0u; });
    auto complete = api.host.method("i>v", +[](uint64_t* block) { ++block[1]; });
    uint64_t block[] = {q, 0, complete, 0, 0, 0, 0};
    check(!api.method(6, {ptr(block), fn}) && api.method(3, {ptr(block), 1}) == 0x80004004 &&
              block[1] == 1,
          "completion fallback after queue refusal");
    api.method(17, {alias});
    api.method(17, {q});
}
void testTaskQueues() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t id[] = {0x40301fcf073b7dcb, 0x283462ebc9e3be94};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(id), ptr(&api.area)}).value().r[0],
          "task lookup");
    uint64_t q = 0, work = 0, done = 0, composite = 0;
    check(!api.method(12, {0, 3, ptr(&q)}) && q, "task queue");
    testProvider(api, q);
    testCleanupOrder(api, q);
    testAbandonedResult(api);
    testMonitorOrder(api, q);
    testPoolGrowth(api);
    testQueueTermination(api);
    check(!api.method(14, {q, 0, ptr(&work)}) && !api.method(14, {q, 1, ptr(&done)}) &&
              !api.method(13, {done, work, ptr(&composite)}),
          "composite ports");
    struct Count {
        unsigned calls = 0, canceled = 0;
        std::counting_semaphore<8> signal{0};
    } count;
    auto fn = api.host.method(
        "ib>v", +[](Count* c, uint8_t canceled) {
            ++c->calls;
            c->canceled += canceled;
            c->signal.release();
        });
    check(!api.method(18, {q, 0, ptr(&count), fn}) && !count.calls &&
              api.method(16, {composite, 1, 0}) && count.calls == 1,
          "shared manual dispatch");
    check(!api.method(18, {composite, 0, ptr(&count), fn}) && count.calls == 2,
          "immediate dispatch");
    check(!api.method(19, {q, 0, 1, ptr(&count), fn}) && api.method(16, {q, 0, 2000}) &&
              count.calls == 3,
          "delayed dispatch");
    check(!api.method(19, {q, 0, 60000, ptr(&count), fn}) && !api.method(22, {q, 1, 0, 0}) &&
              count.calls == 4 && count.canceled == 1 &&
              api.method(18, {q, 0, ptr(&count), fn}) == 0x80004004,
          "cancel delayed job");
    Count async;
    uint64_t serial = 0;
    check(!api.method(12, {2, 1, ptr(&serial)}) && !api.method(18, {serial, 0, ptr(&async), fn}) &&
              async.signal.try_acquire_for(std::chrono::seconds(2)) && async.calls == 1,
          "threaded task");
    auto waiting =
        std::async(std::launch::async, [&] { return api.method(16, {composite, 1, UINT32_MAX}); });
    api.host.runtime().interruptQueues();
    check(!waiting.get(), "shutdown interrupts dispatch");
    api.host.runtime().stopQueues();
}
void testUser() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t id[] = {0x476391f901acd177, 0xe032ce55bbcc8ea3};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(id), ptr(&api.area)}).value().r[0],
          "user lookup");
    uint64_t block[7]{}, user = 0, copy = 0, uid = 0, n = 0;
    check(!api.method(7, {1, ptr(block)}) && api.method(7, {0, ptr(block)}) == 0x80070057,
          "unclaimed user result survives a rejected begin");
    check(!api.method(8, {ptr(block), ptr(&user)}) && user, "offline user");
    check(!api.method(3, {user, ptr(&copy)}) && copy == user, "duplicate user");
    check(!api.method(11, {user, ptr(&uid)}) && uid == 0x9000000000001 &&
              api.method(12, {uid + 1, ptr(&copy)}) == 0x89245104,
          "user id");
    char tag[7]{};
    check(api.method(15, {user, 0, 6, ptr(tag), ptr(&n)}) == 0x8007007a &&
              !api.method(15, {user, 1, 7, ptr(tag), ptr(&n)}) &&
              std::string_view(tag) == "Player" && n == 7,
          "user tag");
    check(!api.method(23, {user, 0, 0, 0, 0, 0, 0, 0, ptr(block)}) &&
              api.method(24, {ptr(block), ptr(&n)}) == 0x89245111 && n == 7,
          "offline token");
}
void testUserInterfaces() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x476391f901acd177, 0xe032ce55bbcc8ea3},
                       iid[] = {0x4d8218dceb9bf948, 0xc0c409a8e040ccbb},
                       tag[] = {0x4a947676cef4fac0, 0x745bebf9434c19a1};
    auto open = [&](auto& source, auto& target) {
        check(!api.host.invoke(0x2500, std::array{ptr(source), ptr(target), ptr(&api.area)})
                   .value()
                   .r[0],
              "user provider");
    };
    open(provider, iid);
    uint64_t user = 0, local = 0, copy = 0, block[7]{}, length = 17, token = 0;
    check(!api.method(7, {0, ptr(block)}) && !api.method(8, {ptr(block), ptr(&user)}) && user,
          "default user");
    check(!api.method(9, {user, ptr(&local)}) && local == 1 &&
              !api.method(10, {local, ptr(&copy)}) && !api.method(5, {user, copy}) &&
              api.method(5, {user, 0}) == 1,
          "local user");
    uint32_t detail = 1;
    uint8_t flag = 1;
    check(!api.method(13, {user, ptr(&flag)}) && !flag && !api.method(14, {user, ptr(&detail)}) &&
              !detail && !api.method(19, {user, ptr(&detail)}) && detail == 3,
          "signed-in adult");
    check(!api.method(20, {user, 0, 1, ptr(&flag), ptr(&detail)}) && flag == 1 && !detail &&
              !api.method(21, {user, 0, 1, ptr(block)}) && !api.method(22, {ptr(block)}),
          "local privilege");
    check(!api.method(23, {user, 0, 0, 0, 0, 0, 0, 0, ptr(block)}) &&
              api.method(25, {ptr(block), 8, ptr(&copy), 0, ptr(&length)}) == 0x89245111 &&
              copy == user && length == 17,
          "no offline token result");
    check(!api.method(33, {0, 0, 1, ptr(&token)}) && token && api.method(34, {token, 1}),
          "change event");
    auto components = [&](unsigned slot) {
        for (auto part : {0u, 1u, 2u, 3u}) {
            char name[7]{};
            check(!api.method(slot, {user, part, sizeof name, ptr(name), ptr(&length)}) &&
                      std::string_view(name) == (part == 2 ? "" : "Player") &&
                      length == std::strlen(name) + 1,
                  "gamertag component");
        }
    };
    components(15);
    open(provider, tag);
    components(3);
    constexpr uint64_t devices[] = {0x45ab10dc7d824997, 0xf10b7c763727b786},
                       deviceIid[] = {0x4fdfe7e10cc6a956, 0xc8eb49a65d9d4193};
    open(devices, deviceIid);
    copy = 0;
    check(api.method(3, {0, ptr(&copy)}) == 0x89245104 && !copy, "unassociated device");
    check(!api.method(4, {0, 0, 1, ptr(&copy)}) && copy && copy != token &&
              api.method(5, {copy, 0}),
          "device association event");
}
void testStoreResults(SaveInterface& api, uint64_t context) {
    uint64_t block[7]{}, license = 0;
    auto b = ptr(block);
    check(!api.method(20, {context, ptr("0000BEEF"), b}) && !api.method(21, {b, ptr(&license)}) &&
              api.method(22, {license}),
          "installed package result");
    api.method(23, {license});
    check(!api.method(20, {context, ptr("other"), b}) && !api.method(21, {b, ptr(&license)}) &&
              license && !api.method(22, {license}),
          "unknown package");
    auto absent = license;
    check(!api.method(71, {context, ptr("extra"), b}) && !api.method(72, {b, ptr(&license)}) &&
              absent == license && !api.method(22, {license}),
          "no offline durables");
    std::array<char, 105> data{};
    data.back() = 99;
    check(!api.method(28, {context, b}) && api.method(21, {b, ptr(&license)}) == 0x80070057 &&
              !api.method(29, {b, ptr(data.data())}),
          "game result shape");
    check(std::string_view(data.data()) == "installed/0010" && data[18] == 1 && data.back() == 99 &&
              std::all_of(data.begin() + 19, data.end() - 1, [](char c) { return !c; }),
          "game result layout");
}
void testOfflineCatalog() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x448c7c240dd112ac, 0x0cd35bfb60392bb9},
                       iid[] = {0x4a052414b09d803c, 0x449a9edcdf66c682};
    api.host.runtime().titleId(0xbeef);
    api.host.runtime().storeId("installed");
    check(
        !api.host.invoke(0x2500, std::array{ptr(provider), ptr(iid), ptr(&api.area)}).value().r[0],
        "catalog interface");
    uint64_t context = 0, query = 0, block[7]{};
    check(!api.method(3, {0, ptr(&context)}) && context, "store context");
    check(!api.method(5, {context, 1, 1, ptr(block)}) &&
              api.method(6, {ptr(block), ptr(&query)}) == 0x89245301 && !query,
          "catalog offline");
    check(!api.method(9, {context, 1, 1, ptr(block)}) &&
              !api.method(10, {ptr(block), ptr(&query)}) && query && !api.method(16, {query}),
          "empty product list");
    check(!api.method(17, {query, ptr(block)}) &&
              api.method(18, {ptr(block), ptr(&query)}) == 0x8000000e,
          "end of list");
    char id[9]{};
    check(!api.method(65, {ptr("installed"), 9, ptr(id)}) && std::string_view(id) == "0000BEEF" &&
              api.method(65, {ptr("other"), 9, ptr(id)}) == 0x80070057,
          "store package mapping");
    uint32_t sentinel = 99;
    check(!api.method(55, {context, ptr(block)}) &&
              api.method(56, {ptr(block), ptr(&sentinel)}) == 0x89245301 && sentinel == 99,
          "offline update check");
    testStoreResults(api, context);
    api.method(19, {query});
    api.method(4, {context});
}
void testInstalledPackage() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x4aa8e850af406016, 0x7eac9dcb3d2f8da8},
                       iid[] = {0x43f4ab700b9d556e, 0x40b04cac9999a0ba};
    auto root = tmp.dir / "game";
    fs::create_directories(root / "nested");
    std::ofstream(root / "first") << "12345";
    std::ofstream(root / "nested" / "second") << "sample";
    fs::create_directory_symlink(root, root / "link");
    api.host.mountDrive('G', root, false);
    api.host.runtime().titleId(0xabcd);
    check(
        !api.host.invoke(0x2500, std::array{ptr(provider), ptr(iid), ptr(&api.area)}).value().r[0],
        "package provider");
    char id[9]{};
    check(api.method(3, {8, ptr(id)}) == 0x8007007a && !api.method(3, {9, ptr(id)}) &&
              std::string_view(id) == "0000ABCD",
          "installation ID");
    uint64_t monitor = 0;
    check(!api.method(5, {ptr(id), 0, 0, 0, 0, ptr(&monitor)}) && monitor, "installation monitor");
    uint64_t progress[4]{};
    api.method(7, {monitor, ptr(progress)});
    auto installed = 11 + root.string().size();
    check(progress[0] == installed && progress[1] == installed && progress[2] == installed &&
              (progress[3] & 65535) == 257,
          "installed sizes and links");
    uint64_t block[7]{};
    uint64_t asyncMonitor = 0;
    check(!api.method(16, {ptr(id), 0, 0, 0, 0, ptr(block)}) &&
              !api.method(17, {ptr(block), ptr(&asyncMonitor)}) && asyncMonitor == monitor,
          "installed chunks");
    check(!api.method(37, {ptr("absent"), ptr(block)}) &&
              api.method(38, {ptr(block), ptr(&monitor)}) == 0x89245208,
          "missing extra content");
    check(!api.method(34, {ptr(id)}) && fs::is_regular_file(root / "first"),
          "package uninstall denied");
}
void testPackageProgress() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x4aa8e850af406016, 0x7eac9dcb3d2f8da8},
                       iid[] = {0x43f4ab700b9d556e, 0x40b04cac9999a0ba};
    check(!api.host.invoke(0x2500, std::array{ptr(provider), ptr(iid), ptr(&api.area)})
                  .value()
                  .r[0] &&
              api.method(4, {}),
          "packaged title");
    char id[33]{};
    check(!api.method(3, {sizeof id, ptr(id)}), "active installation");
    uint64_t monitor = 0;
    check(!api.method(5, {ptr(id), 0, 0, 0, 0, ptr(&monitor)}) && monitor != api.area,
          "opaque monitor");
    for (auto wait : {0u, 1u}) {
        uint64_t token = 0;
        check(!api.method(9, {monitor, 0, 1, ptr(&token)}) && token &&
                  api.method(10, {monitor, token, wait}),
              "unregister completed installation");
    }
    uint32_t ready = 9;
    check(!api.method(12, {ptr(id), 0, 0, ptr(&ready)}) && !ready &&
              api.method(12, {ptr("dlc"), 0, 0, ptr(&ready)}) == 0x89245208,
          "available chunks");
    uint8_t confirm = 1;
    check(api.method(18, {ptr(id), 0, 0, 0, ptr(&confirm)}) == 0x80070057 && !confirm,
          "no confirmation when size absent");
    uint64_t bytes = 12;
    check(!api.method(18, {ptr(id), 0, 0, ptr(&bytes), 0}) && !bytes, "nothing to download");
    check(!api.method(14, {ptr(id), 0, 0}) && !api.method(19, {ptr(id), 0, 0}),
          "offline chunk management");
    check(api.method(25, {0, 0, 0}) == 0x80070057 && !api.method(39, {1, 0, 0, 1}),
          "no content packages");
    api.method(6, {monitor});
}
void testDisplay() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t feature[] = {0x4fe3edb98836fe87, 0x405bcdd2f005ad8d},
                       hdr[] = {0x4e5cfdd903f0fe74, 0xc5ac479c33f930b6},
                       iid[] = {0x4bfb706e35f07670, 0xf3ebc59807097694};
    check(!api.host.invoke(0x2500, std::array{ptr(feature), ptr(feature), ptr(&api.area)})
               .value()
               .r[0],
          "feature support");
    for (uint32_t n = 0; n < 25; n++) {
        check(api.method(3, {n}) == (n <= 20 && n != 17), "feature ordinal");
    }
    check(!api.host.invoke(0x2500, std::array{ptr(hdr), ptr(iid), ptr(&api.area)}).value().r[0],
          "hdr provider");
    setenv("BAREMETAL_REPORT_HDR", "true", 1);
    std::array<uint32_t, 4> untouched = {1, 2, 3, 4};
    check(api.method(4, {1, ptr(&untouched) + 1}) == 2 &&
              untouched == std::array<uint32_t, 4>{1, 2, 3, 4},
          "SDR mode calibration");
    check(api.method(4, {1, 0}) == 2, "SDR without calibration");
    setenv("BAREMETAL_REPORT_HDR", "1", 1);
    std::array<uint8_t, 14> data{};
    check(api.method(4, {1, ptr(&data) + 1}) == 1 && api.method(4, {0, 0}) == 1, "HDR mode");
    constexpr float expected[] = {0.f, 1600.f, 1000.f};
    check(!data.front() && !data.back() && !std::memcmp(data.data() + 1, expected, 12),
          "unaligned HDR calibration");
    unsetenv("BAREMETAL_REPORT_HDR");
}
void testDialogs() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x40434ff8dfcd4649, 0xb098df07d63507ba},
                       iid[] = {0x45905542eaf669df, 0xcc37f861c08da399};
    check(
        !api.host.invoke(0x2500, std::array{ptr(provider), ptr(iid), ptr(&api.area)}).value().r[0],
        "game UI lookup");
    auto block = ptr(api.block);
    check(!api.method(7, {block, 0, 1}) && !api.method(8, {block}), "empty profile card");
    std::binary_semaphore done(0);
    api.block[1] = ptr(&done);
    api.block[2] = api.host.method(
        "i>v", +[](uint64_t* b) { reinterpret_cast<std::binary_semaphore*>(b[1])->release(); });
    auto entry = [&](const char* start, unsigned scope, unsigned max) {
        check(!api.method(17, {block, ptr("Type"), 0, ptr(start), scope, max}), "begin text entry");
        check(done.try_acquire_for(std::chrono::seconds(3)), "text completion");
    };
    entry("", 0, 16);
    uint32_t size = 0;
    check(api.method(18, {block, ptr(&size)}) == 0x80004004 &&
              api.method(19, {block, 0, 0, 0}) == 0x80004004,
          "unavailable dialog canceled");
    api.host.runtime().textPrompt(+[](std::string_view title, std::string_view,
                                      std::string_view initial,
                                      uint32_t) -> std::optional<std::string> {
        if (!title.starts_with("Type")) {
            return {};
        }
        return std::string(initial) + "typed";
    });
    auto answer = [&](const char* initial, unsigned scope, unsigned max,
                      std::string_view expected) {
        entry(initial, scope, max);
        uint32_t used = 0;
        check(!api.method(18, {block, ptr(&size)}) && size == expected.size() + 1,
              "UTF-8 result size");
        std::vector<char> text(size, '?');
        check(api.method(19, {block, size - 1, ptr(text.data()), ptr(&used)}) == 0x8007007a,
              "short dialog result");
        check(!api.method(19, {block, size, ptr(text.data()), ptr(&used)}) && used == size &&
                  !text.back() && expected == text.data(),
              "dialog bytes");
    };
    answer("abc", 0, 6, "abctyp");
    answer("étés", 0, 3, "été");
    answer("abc", 31, 2, "abctyped");
    std::string longText(2000, 'x');
    answer(longText.c_str(), 0, 0, longText.substr(0, 1024));
    answer(longText.c_str(), 0, 5000, longText.substr(0, 1024));
}
void testShell() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t shell[] = {0x4283328d1b339674, 0x39368df1713100a2},
                       capture[] = {0x44854bf1a4f1aee2, 0x27ac526dc2a708b0},
                       iid[] = {0x406cb4e322e672d7, 0x9e6f23250d8f50bd};
    check(!api.host.invoke(0x2500, std::array{ptr(shell), ptr(shell), ptr(&api.area)}).value().r[0],
          "shell lookup");
    check(api.method(3, {0, ptr("https://example.invalid/")}) == 0x80070032, "offline shell");
    uint64_t handle = 42;
    check(api.method(4, {0}) == 0x80070057 && api.method(4, {ptr(&handle)}) == 0x80070032 &&
              !handle,
          "display deferral");
    api.method(5, {handle});
    check(!api.host.invoke(0x2500, std::array{ptr(capture), ptr(iid), ptr(&api.area)}).value().r[0],
          "capture lookup");
    check(api.method(5, {0, ptr(&handle)}) == 0x80070032 && !handle, "no screenshots");
}
void testSpeech() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x41e962373e241977, 0xf183992d2c105985},
                       iid[] = {0x46928c4dd722b373, 0x7daa379badd6519e};
    check(
        !api.host.invoke(0x2500, std::array{ptr(provider), ptr(iid), ptr(&api.area)}).value().r[0],
        "speech query");
    uint64_t synth = 0, stream = 0, n = 0;
    check(!api.method(9, {ptr(&synth)}) && synth &&
              !api.method(13, {synth, ptr("sample"), ptr(&stream)}) && stream,
          "speech stream");
    check(!api.method(15, {stream, ptr(&n)}) && n == 44, "WAVE size");
    std::array<uint32_t, 12> data{};
    data[11] = 99;
    n = 0;
    check(api.method(16, {stream, 43, ptr(&data), ptr(&n)}) == 0x8007007a && n == 0,
          "speech capacity");
    check(!api.method(16, {stream, 44, ptr(&data), ptr(&n)}) && n == 44 && data[0] == 0x46464952 &&
              data[6] == 16000 && data[10] == 0 && data[11] == 99,
          "silent WAVE");
    check(!api.method(14, {stream}) && !api.method(10, {synth}), "speech close");
}
void testSpeechHandles() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t provider[] = {0x41e962373e241977, 0xf183992d2c105985},
                       iid[] = {0x46928c4dd722b373, 0x7daa379badd6519e};
    check(
        !api.host.invoke(0x2500, std::array{ptr(provider), ptr(iid), ptr(&api.area)}).value().r[0],
        "accessibility lookup");
    uint64_t voice = 0, stream = 0, alias = 0;
    check(!api.method(8, {0, 1}) && !api.method(9, {ptr(&voice)}) && voice != api.area,
          "no installed voices");
    check(!api.method(11, {voice}) && !api.method(12, {voice, ptr("voice")}), "voice selection");
    check(!api.method(21, {voice, ptr("<speak/>"), ptr(&stream)}) &&
              !api.method(13, {voice, 0, ptr(&alias)}) && stream == alias && stream != voice,
          "fixed SSML handle");
    check(api.method(9, {0}) == 0x80070057 && api.method(15, {stream, 0}) == 0x80070057 &&
              api.method(16, {stream, 44, 0, 0}) == 0x8007007a,
          "missing speech outputs");
}
void testNetwork() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t id[] = {0x41e82f1037e56907, 0x1a3385b1ed362fb7},
                       iid[] = {0x465839afbf2346b2, 0xb3837e3c7144eab5};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(iid), ptr(&api.area)}).value().r[0],
          "network lookup");
    std::array<uint32_t, 4> hint{};
    check(!api.method(15, {ptr(&hint)}) && hint == std::array<uint32_t, 4>{1, 0, 0, 1},
          "initialized offline");
    uint16_t port = 0;
    uint64_t block[7]{};
    check(!api.method(3, {ptr(&port)}) && port == 3074, "preferred port");
    port = 0;
    check(!api.method(4, {ptr(block)}) && !api.method(5, {ptr(block), ptr(&port)}) && port == 3074,
          "asynchronous preferred port");
    uint64_t size = 1024;
    check(!api.method(11, {0, ptr(block)}) &&
              api.method(12, {ptr(block), ptr(&size)}) == 0x800704cf && size == 1024 &&
              api.method(13, {ptr(block), 0, 0, 0, 0}) == 0x800704cf,
          "network information unreachable");
}
void testNetworkSubscriptions() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t id[] = {0x41e82f1037e56907, 0x1a3385b1ed362fb7};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(id), ptr(&api.area)}).value().r[0],
          "legacy networking lookup");
    uint64_t token = 0, previous = 0;
    for (auto slot : {6, 16}) {
        check(!api.method(slot, {0, 0, 0, ptr(&token)}) && token && token != previous,
              "unique registration token");
        check(api.method(slot + 1, {token, 0}) == 1, "unregister");
        previous = token;
    }
    uint64_t size = 39;
    auto block = ptr(api.block);
    check(!api.method(8, {ptr("https://example.invalid/"), block}) &&
              api.method(9, {block, ptr(&size)}) == 0x800704cf && size == 39,
          "offline URL");
    for (int i = 0; i < 2; ++i) {
        check(api.method(10, {block, 0, 0, 0, 0}) == 0x800704cf, "network failure persists");
    }
    check(api.method(14, {0, 0}) == 0x800704cf, "no certificate");
    check(!api.method(4, {block}) && !api.method(5, {block, ptr(&size)}) &&
              api.method(5, {block, ptr(&size)}) == 0x8000000e,
          "consume port data once");
}
void testIdentity() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    api.host.runtime().titleId(0x1030abcd);
    constexpr uint64_t title[] = {0x4d0f24bf973a344e, 0x292b8934c5565784},
                       version[] = {0x4a0664192549f142, 0x342f7cab1a93b597};
    auto resolve = [&](auto id, auto iid) {
        return api.host.invoke(0x2500, std::array{ptr(id), ptr(iid), ptr(&api.area)})
                   .value()
                   .r[0] == 0;
    };
    uint32_t identity = 0;
    check(resolve(title, version) && !api.method(3, {ptr(&identity)}) && identity == 0x1030abcd,
          "title identifier");
    constexpr uint64_t system[] = {0x4e40fc20e349bd1a, 0x9f406bcc78419cb9},
                       current[] = {0x4834e18b1861cf2e, 0xcfb4efe6a4b4f5a9};
    check(!resolve(title, current) && resolve(system, current), "system version check");
    uint64_t n = 0;
    char sandbox[8]{};
    check(api.method(4, {6, ptr(sandbox), ptr(&n)}) == 0x8007007a && !n, "short sandbox");
    check(!api.method(4, {7, ptr(sandbox), ptr(&n)}) && n == 7 &&
              std::string_view(sandbox) == "RETAIL",
          "sandbox name");
    constexpr uint64_t analytics[] = {0x4a9cb738b884675d, 0x9b6c0c1e9a9a5d81};
    char info[144]{};
    check(resolve(analytics, analytics) && api.method(3, {ptr(info)}) == uint32_t(ptr(info)) &&
              std::string_view(info + 80) == "Xbox Series S",
          "console family");
}
void testConsoleIdentity() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t system[] = {0x4e40fc20e349bd1a, 0x9f406bcc78419cb9},
                       legacy[] = {0x49f075136fd71f09, 0x52f8f65dafbfbc89},
                       analytics[] = {0x4a9cb738b884675d, 0x9b6c0c1e9a9a5d81};
    check(
        !api.host.invoke(0x2500, std::array{ptr(system), ptr(legacy), ptr(&api.area)}).value().r[0],
        "legacy identity");
    uint64_t used = 0;
    char text[64]{};
    check(!api.method(3, {39, ptr(text), ptr(&used)}) && used == 39 &&
              std::string_view(text) == "00000000000000000000000000000000000001",
          "console id");
    check(!api.method(5, {45, ptr(text), ptr(&used)}) && used == 45 &&
              std::string_view(text) == "VkljdG9yeSBvZmZsaW5lIGRldmljZSBpZGVudGl0eSE=",
          "device id");
    api.host.runtime().console(GameRuntime::Console::seriesX);
    check(!api.host.invoke(0x2500, std::array{ptr(analytics), ptr(analytics), ptr(&api.area)})
               .value()
               .r[0],
          "analytics lookup");
    alignas(8) char info[144]{};
    constexpr uint16_t os[] = {10, 0, 22000, 0, 10, 0, 22000, 0};
    check(api.method(3, {ptr(info)}) == uint32_t(ptr(info)) && !std::memcmp(info, os, sizeof os) &&
              std::string_view(info + 16) == "Xbox" &&
              std::string_view(info + 80) == "Xbox Series X",
          "console analytics");
}
void testLaunchRequest() {
    std::vector<std::string> opts{"run",      "game.exe", "--execute", "--console",
                                  "series-s", "--",       "-old"};
    auto current = fs::absolute("game.exe");
    auto next = GameRuntime::relaunch(opts, current, "other.exe",
                                      R"(--config="C:\Program Files\game" "" -name=O'Brien -y)");
    check(next == std::vector<std::string>{"run", "other.exe", "--execute", "--console", "series-s",
                                           "--", R"(--config=C:\Program Files\game)", "",
                                           "-name=O'Brien", "-y"},
          "relative relaunch and quoted arguments");
    check(GameRuntime::relaunch(opts, "game.exe", "other.exe", " ").size() == 5,
          "discard prior title options");
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t invites[] = {0x407740120651aae2, 0x2c0e0997908b84bf},
                       events[] = {0x409bbfe7bbfbdcc7, 0x4d0b9654f0edcaa5};
    check(!api.host.invoke(0x2500, std::array{ptr(invites), ptr(invites), ptr(&api.area)})
               .value()
               .r[0],
          "invite area");
    uint64_t token = 0;
    check(!api.method(3, {0, 0, 0, ptr(&token)}) && token && api.method(4, {token, 1}),
          "offline invite registration");
    check(
        !api.host.invoke(0x2500, std::array{ptr(events), ptr(events), ptr(&api.area)}).value().r[0],
        "event area");
    check(!api.method(3, {0, 0, 0, ptr("test"), 0, 0}), "offline event");
}
void testStorageMount() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    api.host.runtime().mountStorage(1024);
    constexpr uint64_t id[] = {0x4fce2d04f4faf4d4, 0x843e3a714a47e0b3},
                       iid[] = {0x41d95a7e41a4e10c, 0xd6072ae6bd37378c};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(iid), ptr(&api.area)}).value().r[0],
          "storage lookup");
    char path[4]{};
    uint64_t used = 0, space[4]{};
    check(!api.method(3, {ptr(&used)}) && used == 4, "drive path size");
    check(api.method(4, {3, ptr(path), ptr(&used)}) == 0x80004005, "drive short path");
    check(!api.method(4, {4, ptr(path), ptr(&used)}) && std::string_view(path) == "Z:\\",
          "drive path");
    std::ofstream(tmp.dir / "storage" / "data") << "abc";
    check(!api.method(5, {ptr(space)}) && space[0] == 1021 && space[1] == 1021 && space[2] == 3 &&
              space[3] == 1024,
          "persistent space");
    check(!api.method(6, {1022, ptr(api.block)}) && api.method(7, {ptr(api.block)}) == 0x80004004,
          "quota exceeded");
}
void testStorageLetters() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    constexpr uint64_t id[] = {0x4fce2d04f4faf4d4, 0x843e3a714a47e0b3},
                       iid[] = {0x45530794d29411df, 0x5df7d002fc95278b};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(iid), ptr(&api.area)}).value().r[0],
          "legacy storage lookup");
    uint64_t used = 0, space[4]{};
    char path[4]{};
    check(api.method(3, {ptr(&used)}) == 0x80070032 && !api.method(5, {ptr(&space)}) && !space[3],
          "unmounted storage");
    api.host.mountDrive('Z', tmp.dir, false);
    api.host.runtime().mountStorage(3);
    check(!api.method(4, {4, ptr(path), ptr(&used)}) && std::string_view(path) == "Y:\\" &&
              used == 4,
          "occupied drive fallback");
    check(api.method(4, {4, 0, 0}) == 0x8007007a, "null drive string");
    auto block = ptr(api.block);
    check(!api.method(6, {3, block}) && !api.method(7, {block}) && !api.method(7, {block}),
          "quota boundary persists");
    auto nested = tmp.dir / "storage" / "nested";
    fs::create_directory(nested);
    std::ofstream(nested / "bytes") << "1234";
    check(!api.method(5, {ptr(&space)}) && !space[0] && !space[1] && space[2] == 4 && space[3] == 3,
          "saturating storage quota");
}
void testSaveMethods() {
    Workspace tmp;
    SaveInterface api(tmp.dir, nullptr);
    uint64_t legacy = 0;
    constexpr uint64_t id[] = {0x4cc2e629704c3f58, 0xe26f991b513097b1};
    check(!api.host.invoke(0x2500, std::array{ptr(id), ptr(id), ptr(&legacy)}).value().r[0] &&
              legacy == api.area,
          "legacy save interface");
    check(api.method(1, {}) == 1 && api.method(2, {}) == 1, "save object lifetime");
    for (auto index : {0, 3, 7, 10, 15, 18, 27}) {
        check(api.method(index, {}) == 0x80004001, "unimplemented save slot");
    }
    uint64_t update = 0;
    check(api.method(16, {api.provider, ptr("bad name"), ptr(&update)}) ==
              uint32_t(SaveStatus::invalidName),
          "invalid container name");
    auto slot = api.open("Player");
    check(!api.method(23, {slot, 0, ptr(&update)}), "unnamed update");
    check(api.method(25, {update, ptr(""), 0, 0}) == 0x80070057 &&
              api.method(26, {update, ptr("")}) == 0x80070057 &&
              api.method(25, {update, ptr("key"), 0, 1}) == 0x80070057,
          "invalid save changes");
    check(api.method(25, {update, ptr("key"), ptr("x"), (16 << 20) + 1}) ==
              uint32_t(SaveStatus::updateTooBig),
          "oversize blob rejected before copy");
    check(!api.method(25, {update, ptr("key"), ptr("x"), 1}) &&
              !api.method(25, {update, ptr("key"), 0, 0}) &&
              !api.method(28, {update, ptr(api.block)}) && !api.method(29, {ptr(api.block)}),
          "zero-length replacement");
    api.method(24, {update});
    check(api.method(26, {update, ptr("key")}) == 0x80070057, "closed update");
    uint64_t left = 0;
    check(!api.method(8, {api.provider, ptr(api.block)}) &&
              !api.method(9, {ptr(api.block), ptr(&left)}) && left == 256ULL << 20,
          "empty blobs do not reduce quota");
}
void testSaveQueue() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    const auto saves = api.area;
    constexpr uint64_t tasks[] = {0x40301fcf073b7dcb, 0x283462ebc9e3be94};
    check(!api.host.invoke(0x2500, std::array{ptr(tasks), ptr(tasks), ptr(&api.area)}).value().r[0],
          "save task lookup");
    const auto queueArea = api.area;
    uint64_t queue = 0;
    check(!api.method(12, {0, 0, ptr(&queue)}) && queue, "manual save queue");
    api.area = saves;
    auto slot = api.open("Slot_1");
    uint64_t update = 0;
    check(!api.method(23, {slot, ptr("Chapter 1"), ptr(&update)}), "create update");
    check(!api.method(25, {update, ptr("world"), ptr("hello"), 5}) &&
              !api.method(25, {update, ptr("player.dat"), ptr("xy"), 2}) &&
              !api.method(25, {update, ptr("gone"), ptr("z"), 1}) &&
              !api.method(26, {update, ptr("gone")}),
          "queue save changes");
    api.method(17, {slot});
    api.method(6, {api.provider});
    auto callback = api.host.method("i>v", +[](uint64_t* block) { ++block[1]; });
    uint64_t block[] = {queue, 0, callback, 0, 0, 0, 0};
    check(!api.method(28, {update, ptr(block)}) && !block[1], "queued save submit");
    api.method(24, {update});
    api.area = queueArea;
    check(api.method(16, {queue, 1, 0}) && block[1] == 1, "save callback on completion port");
    api.method(17, {queue});
    api.area = saves;
    check(!api.method(29, {ptr(block)}), "submit result");
    GameSaves reopened(tmp.dir, "");
    auto saved = reopened.list().at(0);
    check(saved.name == "Slot_1" && saved.display == "Chapter 1" && saved.blobs.size() == 2 &&
              saved.size() == 7,
          "save persisted across providers");
}
void testSaveReadResults() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    GameSaves store(tmp.dir, "");
    check(store.update("Slot", {}, {{"a", Bytes{1}}, {"b", Bytes{2}}}) == SaveStatus::ok,
          "snapshot initial data");
    auto slot = api.open("Slot");
    const char* names[] = {"b", "a", "b"};
    auto block = ptr(api.block);
    uint32_t count = 99;
    check(!api.method(21, {slot, ptr(names), 0, block}) &&
              !api.method(22, {block, 0, 0, ptr(&count)}) && !count,
          "empty async result count");
    check(!api.method(21, {slot, ptr(names), 3, block}), "ordered read");
    check(api.method(9, {block, 0}) == 0x80070057, "wrong result identity");
    check(store.erase("Slot") == SaveStatus::ok, "erase after snapshot");
    Bytes layout(82, 0xaa);
    auto* out = layout.data() + 1;
    check(api.method(22, {block, 80, ptr(out), ptr(&count)}) == uint32_t(SaveStatus::bufferSmall) &&
              !count && *out == 0xaa,
          "short snapshot retry");
    check(!api.method(22, {block, 81, ptr(out), ptr(&count)}) && count == 3, "unaligned result");
    for (size_t i = 0; i < count; ++i) {
        Record record;
        std::memcpy(&record, out + i * sizeof(Record), sizeof(record));
        check(record.name == reinterpret_cast<char*>(out + 72 + 3 * i) &&
                  std::string_view(record.name) == names[i] && record.size == 1 &&
                  record.data == out + 74 + 3 * i && *record.data == (i == 1 ? 1 : 2),
              "request order, duplicate names and immutable data");
    }
    check(api.method(22, {block, 81, ptr(out), ptr(&count)}) == 0x8000000e, "snapshot consumed");
    check(!api.method(21, {slot, 0, 0, block}) &&
              api.method(22, {block, 0, 0, 0}) == uint32_t(SaveStatus::missing),
          "read error precedence");
}
void testSaveEnumeration() {
    Workspace tmp;
    SaveInterface api(tmp.dir, "");
    GameSaves store(tmp.dir, "");
    for (auto name : {"save", "SAVE/CON.x", "Save", "Player"}) {
        check(store.update(name, "label", {{"header", Bytes{1}}, {"data", Bytes{2, 3}}}) ==
                  SaveStatus::ok,
              "case-sensitive slot creation");
    }
    struct Seen {
        SaveInterface& api;
        std::vector<std::string> names;
        bool correct = true;
    } seen{api, {}};
    auto callback = api.host.method(
        "ii>w", +[](const uint64_t* info, Seen* result) {
            auto name = reinterpret_cast<const char*>(info[0]);
            auto display = reinterpret_cast<const char*>(info[1]);
            result->names.emplace_back(name);
            uint64_t slot = 0;
            auto opened = result->api.method(16, {result->api.provider, ptr(name), ptr(&slot)});
            result->correct &= !opened && slot && std::string_view(display) == "label" &&
                               uint32_t(info[2]) == 2 && info[3] == 3 && info[4] &&
                               !uint8_t(info[5]);
            result->api.method(17, {slot});
            return 1u;
        });
    check(!api.method(14, {api.provider, ptr(&seen), callback}) && seen.correct &&
              seen.names == std::vector<std::string>{"Player", "SAVE/CON.x", "Save", "save"},
          "four offline slots in order and reentrant callbacks");
    seen.names.clear();
    check(!api.method(13, {api.provider, ptr("absent"), ptr(&seen), callback}) &&
              seen.names.empty(),
          "absent container has no callback");
    check(!api.method(13, {api.provider, ptr("save"), ptr(&seen), callback}) &&
              seen.names == std::vector<std::string>{"save"},
          "container exact match");
    auto stop = api.host.method(
        "ii>w", +[](uint64_t, unsigned* calls) {
            ++*calls;
            return 0x100u;
        });
    unsigned calls = 0;
    check(!api.method(14, {api.provider, ptr(&calls), stop}) && calls == 1, "stop on low byte");
    auto slot = api.open("Player");
    check(!api.method(19, {slot, 0, ptr(&calls), stop}) && calls == 2, "stop blob enumeration");
    auto root = tmp.dir / "saves/0009000000000001/default";
    fs::create_directory(root / "Unrelated");
    uint64_t summary[2] = {};
    check(!api.method(19, {slot, ptr("he"), ptr(summary), api.host.address(0x2540)}) &&
              summary[0] == 1 && summary[1] == 1 && fs::is_directory(root / "Unrelated"),
          "prefix enumeration reads only the selected container");
}
void testSaveNames() {
    check(GameSaves::text("é\xe2\x82X") == "é\xef\xbf\xbdX" &&
              GameSaves::text("\xf0\x9f\x8e\xae") == "\xf0\x9f\x8e\xae",
          "lossy guest UTF-8");
    for (auto bad : {"a b", "", "a/", "a.", "a..b", "a.b/c", "a-b/c"}) {
        check(!GameSaves::valid(bad), "invalid container accepted");
    }
    check(GameSaves::valid(std::string(256, 'x')) && !GameSaves::valid(std::string(257, 'x')),
          "container name length");
    Workspace tmp;
    GameSaves store(tmp.dir, "");
    SaveChanges changes{{"A", Bytes{1}},
                        {"a", Bytes{2}},
                        {"CON", Bytes{3}},
                        {"nul.txt", Bytes{4}},
                        {"x/y:z*?\"<>|", Bytes{5}},
                        {std::string(300, 'n'), Bytes{6}},
                        {"end. ", Bytes{7}}};
    check(store.update("Profile/Slot_1", {}, changes) == SaveStatus::ok &&
              readBack(store, store.list().at(0)) == changes,
          "exact blob names");
    const char* nullName[] = {nullptr};
    uint32_t count = 1;
    check(store.read("Profile/Slot_1", nullName, count, {}) == SaveStatus::missing,
          "null blob name means empty name");
}
void testSaveReadFailure() {
    Workspace tmp;
    GameSaves store(tmp.dir, "");
    check(store.update("Slot", {}, {{"a", Bytes{1}}, {"b", Bytes{2}}}) == SaveStatus::ok,
          "seed read failure");
    auto root = tmp.dir / "saves/0009000000000001/default";
    auto last = fs::directory_iterator(root)->path() / "v1/1";
    fs::permissions(last, fs::perms::none);
    if (access(last.c_str(), R_OK) == 0) {
        return; // A privileged test runner can still read a mode-000 file.
    }
    uint32_t count = 7;
    Bytes layout(54, 0xaa);
    check(store.read("Slot", nullptr, count, layout) == SaveStatus::denied && count == 7 &&
              layout == Bytes(54, 0xaa),
          "failed reads cannot partially fill the guest buffer");
    Bytes snapshot;
    check(store.snapshot("Slot", nullptr, 0, snapshot) == SaveStatus::denied && snapshot.empty(),
          "failed async read has no result data");
}
void testSaveQuota() {
    Workspace tmp;
    GameSaves store(tmp.dir, "");
    check(store.update("Slot", "one", {{"a", Bytes{1}}}) == SaveStatus::ok, "quota seed");
    auto root = tmp.dir / "saves/0009000000000001/default";
    auto file = fs::directory_iterator(root)->path() / "v1/0";
    // Sparse file: exercise the full quota without allocating 256 MiB.
    fs::resize_file(file, 256ULL << 20);
    check(!store.remaining() &&
              store.update("Other", {}, {{"b", Bytes{2}}}) == SaveStatus::quotaExceeded,
          "new data exceeds quota");
    check(store.update("Slot", {}, {{"a", Bytes{3}}}) == SaveStatus::ok &&
              store.remaining() == (256ULL << 20) - 1,
          "replacement credits prior data");
    SaveChanges changes;
    changes["a"].emplace(16 << 20);
    changes["b"] = Bytes{1};
    check(store.update("Slot", "two", changes) == SaveStatus::updateTooBig,
          "aggregate update limit");
    auto slot = store.list().at(0);
    check(slot.display == "one" && readBack(store, slot).at("a") == Bytes{3},
          "refused update preserved old version");
}
void testLegacySaves() {
    Workspace tmp;
    auto root = tmp.dir / "saves/0009000000000001/scid";
    auto old = root / "Player%2FSlot";
    fs::create_directories(old);
    std::ofstream(old / "Save%20Game%20Data") << "d";
    std::ofstream(old / "Save%20Game%20Header") << "h";
    std::ofstream(old / "%C3%A9%25") << "x";
    std::ofstream(old / "Save%20Game%20Data.new") << "half";
    std::ofstream(old / ".display") << "Chapter 1";
    GameSaves store(tmp.dir, "scid");
    check(!fs::exists(old), "legacy layout converted on open");
    auto slot = store.list().at(0);
    check(slot.name == "Player/Slot" && slot.display == "Chapter 1" &&
              readBack(store, slot) == SaveChanges{{"Save Game Data", Bytes{'d'}},
                                                   {"Save Game Header", Bytes{'h'}},
                                                   {"é%", Bytes{'x'}}},
          "legacy name decoding");
    // A previous migration may have committed v1 without removing the source.
    fs::create_directory(old);
    std::ofstream(old / "stale") << "old";
    check(store.list().size() == 1 && !fs::exists(old) && store.remaining() == (256ULL << 20) - 3,
          "interrupted migration is not counted twice");
    GameSaves empty(tmp.dir, "");
    check(empty.list().empty() && GameSaves(tmp.dir, "other").list().empty() &&
              store.list().size() == 1,
          "configuration roots are isolated");
}
void testRecovery(const fs::path& title, GameSaves& store) {
    auto root = title / "saves/0009000000000001/default";
    auto dir = fs::directory_iterator(root)->path();
    for (auto stray : {"v01", "v001", "v+1", "v0", "v02"}) {
        fs::create_directory(dir / stray);
    }
    fs::create_directory(dir / "v2");
    fs::copy(dir / "v1", dir / "v3", fs::copy_options::recursive);
    fs::remove(dir / "v3/1");
    fs::create_directory(dir / "v4");
    std::ofstream(dir / "v4/manifest") << "truncated";
    std::ofstream(dir / "v5") << "not a directory";
    fs::create_directory(dir / "v6.new");
    check(store.list().size() == 1 && !fs::exists(dir / "v6.new") && fs::exists(dir / "v3"),
          "recover previous save and keep incomplete newer versions");
    check(store.update("test/slot-1", {}, {{"b", std::nullopt}, {"c", Bytes{5}}}) == SaveStatus::ok,
          "recover");
    check(fs::exists(dir / "v6/manifest"), "commit above highest version including files");
    auto slot = store.list().at(0);
    check(slot.display == "Slot 1" && slot.blobs.size() == 2, "display and blob retention");
    check(readBack(store, slot) == SaveChanges{{"a", Bytes{1, 2}}, {"c", Bytes{5}}},
          "save contents");
    check(!fs::exists(dir / "v3") && fs::exists(dir / "v5"), "clean only old versions");
    for (auto stray : {"v01", "v001", "v+1", "v0", "v02"}) {
        check(fs::is_directory(dir / stray), "leave noncanonical versions alone");
    }
    fs::copy(dir / "v6", dir / "v7", fs::copy_options::recursive);
    fs::remove(dir / "v7/0");
    fs::create_symlink(dir / "v6/0", dir / "v7/0");
    check(store.list().size() == 1 && fs::exists(dir / "v6"), "blob symlink ignored");
    fs::rename(dir / "v6", dir / "parked");
    check(store.list().empty() && store.update(slot.name, {}, {}) == SaveStatus::denied &&
              fs::exists(dir / "v7/manifest"),
          "unreadable versions refused and preserved");
}
void testInterruptedCommit() {
    Workspace tmp;
    GameSaves store(tmp.dir, "");
    check(store.update("Slot", "old", {{"a", Bytes{1}}, {"b", Bytes{}}}) == SaveStatus::ok,
          "initial version");
    auto root = tmp.dir / "saves/0009000000000001/default";
    auto dir = fs::directory_iterator(root)->path();
    fs::copy(dir / "v1", dir / "v2", fs::copy_options::recursive);
    std::ofstream(dir / "v2/0") << "x";
    fs::remove(dir / "v2/1");
    check(readBack(store, store.list().at(0)).at("a") == Bytes{1}, "missing empty file falls back");
    std::ofstream(dir / "v2/1").close();
    check(readBack(store, store.list().at(0)).at("a") == Bytes{'x'} && !fs::exists(dir / "v1"),
          "post-rename version wins");
    auto gone = dir;
    gone += ".gone";
    fs::rename(dir, gone);
    check(store.list().empty() && !fs::exists(gone), "interrupted deletion completed on scan");
}
void testSynthetic() {
    Workspace scratch;
    GameSaves store(scratch.dir, "");
    check(store.list().empty(), "initial storage");
    check(store.update("test/../slot", {}, {}) == SaveStatus::invalidName, "dot path");
    check(store.update("test/slot-1", "Slot 1", {{"b", Bytes{4}}, {"a", Bytes{1, 2}}}) ==
              SaveStatus::ok,
          "write");
    check(store.remaining() == (256ULL << 20) - 3, "quota");
    uint32_t count = 1;
    Bytes data(27);
    const char* names[] = {"b"};
    check(store.read("test/slot-1", names, count, data) == SaveStatus::ok && data.back() == 4,
          "selected blob");
    names[0] = "absent";
    check(store.read("test/slot-1", names, count, data) == SaveStatus::missing, "missing blob");
    SaveInterface runtime(scratch.dir, "");
    auto slot = store.list().at(0);
    runtime.verify(slot, readBack(store, slot));
    check(store.update("temporary", {}, {{"payload", Bytes{3}}}) == SaveStatus::ok,
          "temporary save");
    auto erase = [&](const char* name) {
        check(!runtime.method(11, {runtime.provider, ptr(name), ptr(runtime.block)}),
              "async deletion");
        return runtime.method(12, {ptr(runtime.block)});
    };
    check(erase("..") == uint32_t(SaveStatus::invalidName) && store.list().size() == 2,
          "delete validation");
    check(!erase("temporary") && !erase("temporary") && store.list().size() == 1,
          "idempotent deletion");
    testRecovery(scratch.dir, store);
}
void testCopies(const fs::path& title, std::string_view config) {
    Workspace isolated;
    fs::copy(title / "saves", isolated.dir / "saves",
             fs::copy_options::recursive | fs::copy_options::skip_symlinks);
    GameSaves source(isolated.dir, config);
    SaveInterface runtime(isolated.dir, std::string(config).c_str());
    auto slots = source.list();
    check(slots.size() == 2, "expected two post-story slots");
    Workspace scratch;
    GameSaves copy(scratch.dir, config);
    uint64_t size = 0;
    for (auto& slot : slots) {
        auto contents = readBack(source, slot);
        runtime.verify(slot, contents);
        check(contents.size() == 2 && slot.size() > 0, "incomplete template");
        check(copy.update(slot.name, slot.display, contents) == SaveStatus::ok,
              "round-trip commit");
        check(readBack(copy, slot) == contents, "post-story round trip");
        size += slot.size();
    }
    std::cout << "Verified slots=" << slots.size() << " blob_bytes=" << size << '\n';
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            testSaveNames();
            testSaveEnumeration();
            testSaveReadFailure();
            testSaveQuota();
            testLegacySaves();
            testInterruptedCommit();
            testSynthetic();
            testSaveMethods();
            testSaveQueue();
            testSaveReadResults();
            testIdentity();
            testConsoleIdentity();
            testLaunchRequest();
            testOfflineCatalog();
            testInstalledPackage();
            testPackageProgress();
            testDisplay();
            testShell();
            testDialogs();
            testSpeech();
            testSpeechHandles();
            testNetwork();
            testNetworkSubscriptions();
            testUser();
            testUserInterfaces();
            testTaskQueues();
            testStorageMount();
            testStorageLetters();
        } else if (argc == 3) {
            testCopies(argv[1], argv[2]);
        } else {
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    } catch (SaveStatus) {
        std::cerr << "Cannot open save root\n";
        return 1;
    }
}
