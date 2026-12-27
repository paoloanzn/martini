#include "xbox_host/game_runtime.hpp"

#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <crt_externs.h>
#include <cstdlib>
#include <cstring>
#include <format>
#include <sys/stat.h>

namespace martini::xbox {
namespace {
using Guid = std::array<uint8_t, 16>;
constexpr Guid providerId = {0x58, 0x3f, 0x4c, 0x70, 0x29, 0xe6, 0xc2, 0x4c,
                             0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2};
constexpr Guid saveId = {0xaf, 0xf3, 0xff, 0x1b, 0x4a, 0xf1, 0xa3, 0x40,
                         0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9};
constexpr Guid storageId = {0xd4, 0xf4, 0xfa, 0xf4, 0x04, 0x2d, 0xce, 0x4f,
                            0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84};
constexpr Guid storageLegacy = {0xdf, 0x11, 0x94, 0xd2, 0x94, 0x07, 0x53, 0x45,
                                0x8b, 0x27, 0x95, 0xfc, 0x02, 0xd0, 0xf7, 0x5d};
constexpr Guid storageCurrent = {0x0c, 0xe1, 0xa4, 0x41, 0x7e, 0x5a, 0xd9, 0x41,
                                 0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6};
constexpr uint32_t unsupported = 0x80070032, invalid = 0x80070057;
uint32_t putString(std::string_view text, size_t size, char* data, size_t* used) {
    if (!data || size <= text.size()) {
        return 0x8007007au;
    }
    std::memcpy(data, text.data(), text.size());
    data[text.size()] = 0;
    if (used) {
        *used = text.size() + 1;
    }
    return 0;
}
std::vector<uint8_t> word(uint64_t value) {
    std::vector<uint8_t> bytes(8);
    std::memcpy(bytes.data(), &value, 8);
    return bytes;
}
uint32_t relocate(uint8_t* out, size_t size) {
    uint64_t count = 0;
    if (size && out) {
        std::memcpy(&count, out, 8);
        count /= 24;
    }
    for (size_t i = 0; i < count; ++i) {
        auto entry = reinterpret_cast<uint64_t>(out + i * 24);
        auto base = reinterpret_cast<uint64_t>(out);
        guest_store(entry, 64, base + guest_load(entry, 64));
        guest_store(entry + 16, 64, base + guest_load(entry + 16, 64));
    }
    return count;
}
} // namespace
GameRuntime& GameRuntime::current() {
    return ThreadEnvironment::currentHost().runtime();
}
uint32_t GameRuntime::query(const void* provider, const void* iid, uint64_t* out) {
    if (!provider || !iid || !out) {
        return invalid;
    }
    std::pair<Guid, Guid> key;
    std::memcpy(key.first.data(), provider, 16);
    std::memcpy(key.second.data(), iid, 16);
    auto& owner = current();
    auto found = owner.interfaces_.find(key);
    if (found != owner.interfaces_.end()) {
        *out = reinterpret_cast<uint64_t>(found->second);
        return 0;
    }
    if (owner.host_.diagnostic()) {
        uint32_t area, version;
        std::memcpy(&area, provider, 4);
        std::memcpy(&version, iid, 4);
        std::fprintf(stderr, "runtime interface: %08x %08x\n", area, version);
    }
    return unsupported;
}
namespace {
void appendTitleArguments(std::vector<std::string>& options, std::string_view arguments) {
    bool quoted = false, started = false;
    std::string part;
    for (char ch : arguments) {
        if (ch == '"') {
            quoted = !quoted;
            started = true;
        } else if (!quoted && std::isspace(static_cast<unsigned char>(ch))) {
            if (started) {
                options.push_back(std::move(part));
                part.clear();
                started = false;
            }
        } else {
            part.push_back(ch);
            started = true;
        }
    }
    if (started) {
        options.push_back(std::move(part));
    }
}
void requestRelaunch(Host& host, const char* exe, const char* args) {
    auto argv = *_NSGetArgv();
    std::vector<std::string> ours(argv + 1, argv + *_NSGetArgc());
    auto current = host.modulePath(0);
    if (ours.size() > 1 && std::filesystem::path(ours[1]).filename() ==
                               current.substr(current.find_last_of("\\/") + 1)) {
        current = std::filesystem::absolute(ours[1]).string();
    }
    // The pinned implementation constructs the proposed command but never executes it.
    auto command =
        GameRuntime::relaunch(std::move(ours), current, exe ? exe : "", args ? args : "");
    if (host.diagnostic()) {
        std::fprintf(stderr, "XLaunchNewGame requested (%zu arguments)\n", command.size());
    }
}
} // namespace
std::vector<std::string> GameRuntime::relaunch(std::vector<std::string> options,
                                               const std::filesystem::path& current,
                                               std::string_view executable,
                                               std::string_view arguments) {
    options.erase(std::ranges::find(options, "--"), options.end());
    if (!executable.empty()) {
        for (auto& option : options) {
            std::error_code error;
            if (option == current || std::filesystem::absolute(option, error) == current) {
                option = executable;
                break;
            }
        }
    }
    if (arguments.find_first_not_of(" \t\n\v\f\r") != std::string_view::npos) {
        options.emplace_back("--");
        appendTitleArguments(options, arguments);
    }
    return options;
}
void GameRuntime::bindSystem() {
    constexpr Guid system = {0x1a, 0xbd, 0x49, 0xe3, 0x20, 0xfc, 0x40, 0x4e,
                             0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f};
    constexpr Guid legacy = {0x9,  0x1f, 0xd7, 0x6f, 0x13, 0x75, 0xf0, 0x49,
                             0x89, 0xbc, 0xbf, 0xaf, 0x5d, 0xf6, 0xf8, 0x52};
    constexpr Guid latest = {0x2e, 0xcf, 0x61, 0x18, 0x8b, 0xe1, 0x34, 0x48,
                             0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf};
    constexpr Guid title = {0x4e, 0x34, 0x3a, 0x97, 0xbf, 0x24, 0xf,  0x4d,
                            0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29};
    constexpr Guid titleIid = {0x42, 0xf1, 0x49, 0x25, 0x19, 0x64, 0x6,  0x4a,
                               0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34};
    constexpr Guid analytics = {0x5d, 0x67, 0x84, 0xb8, 0x38, 0xb7, 0x9c, 0x4a,
                                0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0xc,  0x6c, 0x9b};
    interfaces_ = {{{providerId, saveId}, &saveArea_},
                   {{providerId, providerId}, &saveArea_},
                   {{storageId, storageLegacy}, &storageArea_},
                   {{storageId, storageCurrent}, &storageArea_},
                   {{system, legacy}, &systemArea_},
                   {{system, latest}, &systemArea_},
                   {{title, titleIid}, &titleArea_},
                   {{analytics, analytics}, &infoArea_}};
    for (auto* table : {infoMethods_.data(), titleMethods_.data(), systemMethods_.data()}) {
        table[1] = table[2] = methods_[1];
    }
    titleMethods_[3] = host_.method(
        "ii>w", +[](Area* area, uint32_t* id) {
            if (!id) {
                return invalid;
            }
            *id = area->owner->titleId_;
            return 0u;
        });
    titleMethods_[4] = host_.method(
        "iiii>v", +[](Area* area, const char* exe, const char* args, uint64_t) {
            requestRelaunch(area->owner->host_, exe, args);
        });
    systemMethods_[3] = host_.method(
        "iiii>w", +[](Area*, size_t n, char* out, size_t* used) {
            return putString("00000000000000000000000000000000000001", n, out, used);
        });
    systemMethods_[4] = host_.method(
        "iiii>w", +[](Area*, size_t n, char* out, size_t* used) {
            return putString("RETAIL", n, out, used);
        });
    systemMethods_[5] = host_.method(
        "iiii>w", +[](Area*, size_t n, char* out, size_t* used) {
            return putString("VkljdG9yeSBvZmZsaW5lIGRldmljZSBpZGVudGl0eSE=", n, out, used);
        });
    struct Info {
        uint16_t os[4], hosting[4];
        char family[64], form[64];
    };
    static_assert(sizeof(Info) == 0x90);
    infoMethods_[3] = host_.method(
        "ii>i", +[](Area* area, Info* out) {
            if (out) {
                *out = {{10, 0, 22000, 0}, {10, 0, 22000, 0}, "Xbox", "Xbox Series S"};
                if (area->owner->console() == Console::seriesX) {
                    out->form[12] = 'X';
                }
            }
            return out;
        });
}
void GameRuntime::bindDisplay() {
    constexpr Guid hdr = {0x74, 0xfe, 0xf0, 0x03, 0xd9, 0xfd, 0x5c, 0x4e,
                          0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5};
    constexpr Guid iid = {0x70, 0x76, 0xf0, 0x35, 0x6e, 0x70, 0xfb, 0x4b,
                          0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3};
    constexpr Guid features = {0x87, 0xfe, 0x36, 0x88, 0xb9, 0xed, 0xe3, 0x4f,
                               0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40};
    interfaces_[{hdr, iid}] = &displayArea_;
    interfaces_[{features, features}] = &featureArea_;
    displayMethods_[1] = displayMethods_[2] = featureMethods_[1] = featureMethods_[2] = methods_[1];
    displayMethods_[4] = host_.method(
        "iwi>w", +[](Area*, uint32_t, void* info) {
            const char* hdr = std::getenv("BAREMETAL_REPORT_HDR");
            if (!hdr || std::string_view(hdr) != "1") {
                return 2u;
            }
            if (info) {
                constexpr float calibration[] = {0.0f, 1600.0f, 1000.0f};
                std::memcpy(info, calibration, sizeof(calibration));
            }
            return 1u;
        });
    featureMethods_[3] = host_.method(
        "iw>b", +[](Area*, uint32_t feature) { return uint8_t(feature <= 20 && feature != 17); });
    host_.requireMethods(displayMethods_, "XDisplay");
    host_.requireMethods(featureMethods_, "XGameRuntimeFeature");
}
void GameRuntime::bindShell() {
    constexpr Guid shell = {0x74, 0x96, 0x33, 0x1b, 0x8d, 0x32, 0x83, 0x42,
                            0xa2, 0x0,  0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39};
    constexpr Guid capture = {0xe2, 0xae, 0xf1, 0xa4, 0xf1, 0x4b, 0x85, 0x44,
                              0xb0, 0x8,  0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27};
    constexpr Guid iid = {0xd7, 0x72, 0xe6, 0x22, 0xe3, 0xb4, 0x6c, 0x40,
                          0xbd, 0x50, 0x8f, 0xd,  0x25, 0x23, 0x6f, 0x9e};
    interfaces_[{shell, shell}] = &shellArea_;
    interfaces_[{capture, iid}] = &captureArea_;
    auto& m = shellMethods_;
    m[1] = m[2] = captureMethods_[1] = captureMethods_[2] = methods_[1];
    m[3] = captureMethods_[5] =
        host_.method("iii>w", +[](Area*, uint64_t, uint64_t) { return 0x80070032u; });
    m[4] = host_.method(
        "ii>w", +[](Area*, uint64_t* out) {
            if (!out) {
                return invalid;
            }
            *out = 0;
            return 0x80070032u;
        });
    m[5] = host_.method("ii>v", +[](Area*, uint64_t) {});
    host_.requireMethods(m, "XShell");
    host_.requireMethods(captureMethods_, "XCapture");
}
void GameRuntime::bindInvites() {
    constexpr Guid invites = {0xe2, 0xaa, 0x51, 0x6,  0x12, 0x40, 0x77, 0x40,
                              0xbf, 0x84, 0x8b, 0x90, 0x97, 0x9,  0xe,  0x2c};
    constexpr Guid events = {0xc7, 0xdc, 0xfb, 0xbb, 0xe7, 0xbf, 0x9b, 0x40,
                             0xa5, 0xca, 0xed, 0xf0, 0x54, 0x96, 0xb,  0x4d};
    interfaces_[{invites, invites}] = &inviteArea_;
    interfaces_[{events, events}] = &eventArea_;
    auto& m = inviteMethods_;
    m[1] = m[2] = eventMethods_[1] = eventMethods_[2] = methods_[1];
    m[3] = packageMethods_[9];
    m[4] = host_.method("iib>b", +[](Area*, uint64_t, uint8_t) { return uint8_t(1); });
    // Offline guest events have no external consumer.
    eventMethods_[3] = host_.method(
        "iiiiiii>w",
        +[](Area*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) { return 0u; });
    host_.requireMethods(m, "XInvites");
    host_.requireMethods(eventMethods_, "XEvents");
}
GameRuntime::Result GameRuntime::TextRequest::ask() const {
    // As on the reference macOS host, no dialog provider means cancellation.
    auto typed = prompt ? prompt(title, description, initial, limit) : std::nullopt;
    if (!typed) {
        return {Operation::textEntry, SaveStatus(0x80004004), {}};
    }
    std::vector<uint8_t> bytes;
    uint32_t count = 0;
    for (unsigned char ch : *typed) {
        if ((ch & 0xc0) != 0x80 && count++ == limit) {
            break;
        }
        bytes.push_back(ch);
    }
    bytes.push_back(0);
    return {Operation::textEntry, SaveStatus::ok, std::move(bytes)};
}
static uint32_t textLimit(uint32_t scope, uint32_t maximum) {
    constexpr uint32_t password = 31, limit = 1024;
    return (!maximum || scope == password) ? limit : std::min(maximum, limit);
}
void GameRuntime::bindUI() {
    constexpr Guid provider = {0x49, 0x46, 0xcd, 0xdf, 0xf8, 0x4f, 0x43, 0x40,
                               0xba, 0x7,  0x35, 0xd6, 0x7,  0xdf, 0x98, 0xb0};
    constexpr Guid iid = {0xdf, 0x69, 0xf6, 0xea, 0x42, 0x55, 0x90, 0x45,
                          0x99, 0xa3, 0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc};
    interfaces_[{provider, iid}] = &uiArea_;
    auto& m = uiMethods_;
    m[1] = m[2] = methods_[1];
    m[7] = host_.method(
        "iiii>w", +[](Area* area, AsyncBlock* b, uint64_t, uint64_t) {
            return area->owner->complete(b, {Operation::profileCard, SaveStatus::ok, {}});
        });
    m[8] = host_.method(
        "ii>w", +[](Area* area, AsyncBlock* b) {
            return area->owner->finish(b, Operation::profileCard, 0, nullptr);
        });
    m[17] = host_.method(
        "iiiiiww>w", +[](Area* area, AsyncBlock* b, const char* title, const char* description,
                         const char* initial, uint32_t scope, uint32_t maximum) {
            auto count = textLimit(scope, maximum);
            return area->owner->textEntry(b, {title ? title : "", description ? description : "",
                                              initial ? initial : "", count, area->owner->prompt_});
        });
    m[18] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* b, uint32_t* size) {
            uint64_t bytes = 0;
            auto status = area->owner->asyncSize(b, &bytes);
            if (status) {
                return status;
            }
            if (!size) {
                return invalid;
            }
            *size = uint32_t(bytes);
            return 0u;
        });
    m[19] = host_.method(
        "iiwii>w", +[](Area* area, AsyncBlock* b, uint32_t size, uint8_t* out, uint32_t* used) {
            auto status = area->owner->finish(b, Operation::textEntry, size, out);
            if (!status && used) {
                *used = uint32_t(b->internal[2]);
            }
            return status;
        });
    host_.requireMethods(m, "XGameUI");
}
void GameRuntime::bindSpeech() {
    constexpr Guid provider = {0x77, 0x19, 0x24, 0x3e, 0x37, 0x62, 0xe9, 0x41,
                               0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1};
    constexpr Guid iid = {0x73, 0xb3, 0x22, 0xd7, 0x4d, 0x8c, 0x92, 0x46,
                          0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d};
    interfaces_[{provider, iid}] = &speechArea_;
    // The reference exposes no voices and a valid zero-sample 16 kHz PCM stream.
    static constexpr uint8_t silence[44] = {'R', 'I', 'F', 'F', 36,  0,   0,   0,   'W', 'A', 'V',
                                            'E', 'f', 'm', 't', ' ', 16,  0,   0,   0,   1,   0,
                                            1,   0,   128, 62,  0,   0,   0,   125, 0,   0,   2,
                                            0,   16,  0,   'd', 'a', 't', 'a', 0,   0,   0,   0};
    static uint8_t synthesizer{}, stream{};
    auto& m = speechMethods_;
    m[1] = m[2] = methods_[1];
    m[8] = host_.method("iii>w", +[](Area*, uint64_t, uint64_t) { return 0u; });
    m[9] = host_.method(
        "ii>w", +[](Area*, const uint8_t** out) {
            if (!out) {
                return invalid;
            }
            *out = &synthesizer;
            return 0u;
        });
    m[10] = m[11] = m[14] = host_.method("ii>w", +[](Area*, uint64_t) { return 0u; });
    m[12] = m[8];
    m[21] = m[13] = host_.method(
        "iiii>w", +[](Area*, uint64_t, const char*, const uint8_t** out) {
            if (!out) {
                return invalid;
            }
            *out = &stream;
            return 0u;
        });
    m[15] = host_.method(
        "iii>w", +[](Area*, uint64_t, size_t* out) {
            if (!out) {
                return invalid;
            }
            *out = sizeof(silence);
            return 0u;
        });
    m[16] = host_.method(
        "iiiii>w", +[](Area*, uint64_t, size_t size, uint8_t* out, size_t* used) {
            if (!out || size < sizeof(silence)) {
                return 0x8007007au;
            }
            std::memcpy(out, silence, sizeof(silence));
            if (used) {
                *used = sizeof(silence);
            }
            return 0u;
        });
    host_.requireMethods(m, "XSpeech");
}
constexpr uint32_t noPackage = 0x89245208u;
static uint8_t installationMonitor;
bool GameRuntime::ownsPackage(const char* id) const {
    return id && std::format("{:08X}", titleId_) == id;
}
void GameRuntime::bindPackage() {
    constexpr Guid provider = {0x16, 0x60, 0x40, 0xaf, 0x50, 0xe8, 0xa8, 0x4a,
                               0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e};
    constexpr Guid iid = {0x6e, 0x55, 0x9d, 0x0b, 0x70, 0xab, 0xf4, 0x43,
                          0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40};
    interfaces_[{provider, iid}] = &packageArea_;
    auto& m = packageMethods_;
    m[1] = m[2] = methods_[1];
    m[3] = host_.method(
        "iii>w", +[](Area* area, size_t size, char* out) {
            return putString(std::format("{:08X}", area->owner->titleId_), size, out, nullptr);
        });
    m[4] = host_.method("i>b", +[](Area*) { return uint8_t(1); });
    m[12] = host_.method(
        "iiwii>w", +[](Area* area, const char* id, uint32_t, uint64_t, uint32_t* availability) {
            if (!area->owner->ownsPackage(id)) {
                return noPackage;
            }
            if (!availability) {
                return invalid;
            }
            *availability = 0;
            return 0u;
        });
    m[14] = m[19] = host_.method(
        "iiwi>w", +[](Area* area, const char* id, uint32_t, uint64_t) {
            return area->owner->ownsPackage(id) ? 0u : noPackage;
        });
    m[18] = host_.method(
        "iiwiii>w",
        +[](Area* area, const char* id, uint32_t, uint64_t, uint64_t* bytes, uint8_t* confirm) {
            if (!area->owner->ownsPackage(id)) {
                return noPackage;
            }
            if (confirm) {
                *confirm = 0;
            }
            if (!bytes) {
                return invalid;
            }
            *bytes = 0;
            return 0u;
        });
    m[25] = host_.method("iiii>w", +[](Area*, uint64_t, size_t, char*) { return invalid; });
    m[34] = host_.method("ii>b", +[](Area*, const char*) { return uint8_t(0); });
    m[39] =
        host_.method("iwwii>w", +[](Area*, uint32_t, uint32_t, uint64_t, uint64_t) { return 0u; });
    bindInstallation();
    bindPackageEvents();
    host_.requireMethods(m, "XPackage");
}
void GameRuntime::bindPackageEvents() {
    auto& m = packageMethods_;
    struct Progress {
        uint64_t total, installed, launch;
        uint8_t launchable, completed;
    };
    m[5] = host_.method(
        "iiwiwii>w",
        +[](Area* area, const char* id, uint32_t, uint64_t, uint32_t, uint64_t, uint8_t** monitor) {
            if (!area->owner->ownsPackage(id)) {
                return noPackage;
            }
            if (!monitor) {
                return invalid;
            }
            *monitor = &installationMonitor;
            return 0u;
        });
    m[6] = m[26] = host_.method("ii>v", +[](Area*, uint64_t) {});
    m[7] = host_.method(
        "iii>v", +[](Area* area, uint64_t, Progress* progress) {
            if (!progress) {
                return;
            }
            auto& self = *area->owner;
            std::call_once(self.installation_,
                           [&] { self.packageSize_ = self.host_.installedBytes(); });
            auto n = self.packageSize_;
            *progress = {n, n, n, 1, 1};
        });
    m[9] = host_.method(
        "iiiii>w", +[](Area* area, uint64_t, uint64_t, uint64_t, uint64_t* token) {
            if (!token) {
                return invalid;
            }
            std::lock_guard guard(area->owner->lock_);
            *token = area->owner->next_++;
            return 0u;
        });
    m[10] = host_.method("iiib>b", +[](Area*, uint64_t, uint64_t, uint8_t) { return uint8_t(1); });
}
void GameRuntime::bindInstallation() {
    auto& m = packageMethods_;
    m[16] = host_.method(
        "iiwiwbi>w",
        +[](Area* area, const char* id, uint32_t, uint64_t, uint32_t, uint8_t, AsyncBlock* block) {
            Result result{Operation::install, SaveStatus(noPackage), {}};
            if (area->owner->ownsPackage(id)) {
                result.status = SaveStatus::ok;
                result.data = word(reinterpret_cast<uint64_t>(&installationMonitor));
            }
            return area->owner->complete(block, std::move(result));
        });
    m[17] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::install, 8, out);
        });
    m[37] = host_.method(
        "iii>w", +[](Area* area, const char*, AsyncBlock* block) {
            return area->owner->complete(block, {Operation::mount, SaveStatus(noPackage), {}});
        });
    m[38] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::mount, 8, out);
        });
}
namespace {
// These are opaque, process-local handles; no service or network state is attached.
uint8_t storeContext, emptyQuery, installedPackage, absentProduct;
struct GameLicense {
    char sku[18];
    uint8_t active, trialOwner, disc, trial;
    uint32_t remaining;
    uint8_t trialId[64];
    int64_t expiration;
};
static_assert(sizeof(GameLicense) == 104 && offsetof(GameLicense, expiration) == 96);
} // namespace
void GameRuntime::bindStoreLicenses() {
    auto& m = storeMethods_;
    m[20] = host_.method(
        "iiii>w", +[](Area* area, uint64_t, const char* id, AsyncBlock* block) {
            auto* handle = area->owner->ownsPackage(id) ? &installedPackage : &absentProduct;
            return area->owner->complete(block, {Operation::packageLicense, SaveStatus::ok,
                                                 word(reinterpret_cast<uint64_t>(handle))});
        });
    m[71] = host_.method(
        "iiii>w", +[](Area* area, uint64_t, const char*, AsyncBlock* block) {
            return area->owner->complete(block, {Operation::packageLicense, SaveStatus::ok,
                                                 word(reinterpret_cast<uint64_t>(&absentProduct))});
        });
    m[21] = m[72] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::packageLicense, 8, out);
        });
    m[22] = host_.method(
        "ii>b", +[](Area*, const uint8_t* handle) { return uint8_t(handle == &installedPackage); });
    m[28] = host_.method(
        "iii>w", +[](Area* area, uint64_t, AsyncBlock* block) {
            // Match the public guest layout, including zeroed alignment padding.
            std::vector<uint8_t> data(sizeof(GameLicense));
            auto sku = area->owner->storeId_ + "/0010";
            std::memcpy(data.data(), sku.data(),
                        std::min(sku.size(), sizeof(GameLicense::sku) - 1));
            data[offsetof(GameLicense, active)] = 1;
            return area->owner->complete(block,
                                         {Operation::gameLicense, SaveStatus::ok, std::move(data)});
        });
    m[29] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::gameLicense, sizeof(GameLicense), out);
        });
}
void GameRuntime::bindStore() {
    constexpr Guid provider = {0xac, 0x12, 0xd1, 0x0d, 0x24, 0x7c, 0x8c, 0x44,
                               0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c};
    constexpr Guid iid = {0x3c, 0x80, 0x9d, 0xb0, 0x14, 0x24, 0x05, 0x4a,
                          0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44};
    constexpr Guid durables = {0xa5, 0xfe, 0x42, 0x2d, 0x1d, 0xe7, 0x76, 0x4b,
                               0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d};
    interfaces_[{provider, iid}] = interfaces_[{provider, durables}] = &storeArea_;
    auto& m = storeMethods_;
    m[1] = m[2] = methods_[1];
    m[3] = host_.method(
        "iii>w", +[](Area*, uint64_t, uint8_t** context) {
            if (!context) {
                return invalid;
            }
            *context = &storeContext;
            return 0u;
        });
    m[4] = m[19] = m[23] = packageMethods_[6];
    m[5] = host_.method(
        "iiwwi>w", +[](Area* area, uint64_t, uint32_t, uint32_t, AsyncBlock* block) {
            return area->owner->storeUnavailable(block);
        });
    m[6] = m[10] = m[18] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::productQuery, 8, out);
        });
    // The offline catalogue contains no additional products or continuation pages.
    m[9] = host_.method(
        "iiwwi>w", +[](Area* area, uint64_t, uint32_t, uint32_t, AsyncBlock* block) {
            auto data = word(reinterpret_cast<uint64_t>(&emptyQuery));
            return area->owner->complete(
                block, {Operation::productQuery, SaveStatus::ok, std::move(data)});
        });
    m[15] = host_.method("iiii>w", +[](Area*, uint64_t, uint64_t, uint64_t) { return 0u; });
    m[16] = host_.method("ii>b", +[](Area*, uint64_t) { return uint8_t(0); });
    m[17] = host_.method(
        "iii>w", +[](Area* area, uint64_t, AsyncBlock* block) {
            return area->owner->complete(block,
                                         {Operation::productQuery, SaveStatus(0x8000000e), {}});
        });
    m[65] = host_.method(
        "iiii>w", +[](Area* area, const char* id, size_t n, char* out) {
            auto& self = *area->owner;
            if (!id || self.storeId_.empty() || self.storeId_ != id) {
                return invalid;
            }
            return putString(std::format("{:08X}", self.titleId_), n, out, nullptr);
        });
    m[66] = m[68] = host_.method(
        "iiiiii>w", +[](Area* area, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t* token) {
            if (!token) {
                return invalid;
            }
            std::lock_guard guard(area->owner->lock_);
            *token = area->owner->next_++;
            return 0u;
        });
    m[67] = m[69] = packageMethods_[10];
    bindStoreLicenses();
    bindOfflineStore();
    host_.requireMethods(m, "XStore");
}
uint32_t GameRuntime::storeUnavailable(AsyncBlock* block) {
    return complete(block, {Operation::offline, SaveStatus(0x89245301), {}});
}
void GameRuntime::bindOfflineStore() {
    auto& m = storeMethods_;
    m[33] = m[75] = host_.method(
        "iiii>w", +[](Area* area, uint64_t, uint64_t, AsyncBlock* block) {
            return area->owner->storeUnavailable(block);
        });
    m[35] = host_.method(
        "iiiwii>w", +[](Area* area, uint64_t, uint64_t, uint32_t, uint64_t, AsyncBlock* block) {
            return area->owner->storeUnavailable(block);
        });
    m[37] = m[40] = m[60] = m[62] = host_.method(
        "iiiii>w", +[](Area* area, uint64_t, uint64_t, uint64_t, AsyncBlock* block) {
            return area->owner->storeUnavailable(block);
        });
    m[49] = host_.method(
        "iiiiii>w", +[](Area* area, uint64_t, uint64_t, uint64_t, uint64_t, AsyncBlock* block) {
            return area->owner->storeUnavailable(block);
        });
    m[53] = host_.method(
        "iiiiibi>w", +[](Area* area, uint64_t, uint64_t, uint64_t, size_t, uint8_t,
                         AsyncBlock* block) { return area->owner->storeUnavailable(block); });
    m[55] = host_.method(
        "iii>w", +[](Area* area, uint64_t, AsyncBlock* block) {
            return area->owner->storeUnavailable(block);
        });
    m[34] = m[36] = m[38] = m[41] = m[56] = m[63] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint64_t) {
            return area->owner->asyncStatus(block, false);
        });
    m[39] = m[42] = m[57] = m[64] = host_.method(
        "iiii>w", +[](Area* area, AsyncBlock* block, size_t, uint64_t) {
            return area->owner->asyncStatus(block, false);
        });
    m[50] = m[54] = m[61] = m[76] = host_.method(
        "ii>w",
        +[](Area* area, AsyncBlock* block) { return area->owner->asyncStatus(block, false); });
}
void GameRuntime::bindNetwork() {
    constexpr Guid provider = {7,    0x69, 0xe5, 0x37, 0x10, 0x2f, 0xe8, 0x41,
                               0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a};
    constexpr Guid currentVersion = {0xb2, 0x46, 0x23, 0xbf, 0xaf, 0x39, 0x58, 0x46,
                                     0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3};
    for (auto iid : {provider, currentVersion}) {
        interfaces_[{provider, iid}] = &networkArea_;
    }
    constexpr uint32_t unreachable = 0x800704cf;
    auto& m = networkMethods_;
    m[1] = m[2] = methods_[1];
    m[3] = host_.method(
        "ii>w", +[](Area*, uint16_t* out) {
            if (!out) {
                return invalid;
            }
            *out = 3074;
            return 0u;
        });
    m[4] = host_.method(
        "ii>w", +[](Area* area, AsyncBlock* block) {
            return area->owner->complete(block, {Operation::port, SaveStatus::ok, {2, 12}});
        });
    m[5] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::port, 2, out);
        });
    // Neither the preferred port nor the connectivity hint changes offline.
    m[6] = m[16] = host_.method(
        "iiiii>w", +[](Area* a, uint64_t, uint64_t, uint64_t, uint64_t* out) {
            if (!out) {
                return invalid;
            }
            std::lock_guard guard(a->owner->lock_);
            *out = a->owner->next_++;
            return 0u;
        });
    m[7] = m[17] = host_.method("iib>b", +[](Area*, uint64_t, uint8_t) { return uint8_t(1); });
    m[8] = m[11] = host_.method(
        "iii>w", +[](Area* a, uint64_t, AsyncBlock* b) {
            return a->owner->complete(b, {Operation::networkInfo, SaveStatus(unreachable), {}});
        });
    m[9] = m[12] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint64_t* out) {
            return area->owner->asyncSize(block, out);
        });
    m[10] = m[13] = host_.method(
        "iiiiii>w", +[](Area* a, AsyncBlock* b, uint64_t, uint64_t, uint64_t, uint64_t) {
            return a->owner->finish(b, Operation::networkInfo, 0, nullptr);
        });
    m[14] = host_.method("iii>w", +[](Area*, uint64_t, uint64_t) { return unreachable; });
    m[15] = host_.method(
        "ii>w", +[](Area*, uint32_t* hint) {
            if (!hint) {
                return invalid;
            }
            hint[0] = 1;
            hint[1] = hint[2] = 0;
            hint[3] = 1;
            return 0u;
        });
}
void GameRuntime::bindUser() {
    constexpr Guid user = {0x77, 0xd1, 0xac, 1,    0xf9, 0x91, 0x63, 0x47,
                           0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0};
    constexpr Guid iid = {0x48, 0xf9, 0x9b, 0xeb, 0xdc, 0x18, 0x82, 0x4d,
                          0xbb, 0xcc, 0x40, 0xe0, 0xa8, 9,    0xc4, 0xc0};
    constexpr Guid tag = {0xc0, 0xfa, 0xf4, 0xce, 0x76, 0x76, 0x94, 0x4a,
                          0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74};
    constexpr Guid devices = {0x97, 0x49, 0x82, 0x7d, 0xdc, 0x10, 0xab, 0x45,
                              0x86, 0xb7, 0x27, 0x37, 0x76, 0x7c, 0xb,  0xf1};
    constexpr Guid deviceIid = {0x56, 0xa9, 0xc6, 0xc,  0xe1, 0xe7, 0xdf, 0x4f,
                                0x93, 0x41, 0x9d, 0x5d, 0xa6, 0x49, 0xeb, 0xc8};
    interfaces_[{user, user}] = interfaces_[{user, iid}] = &userArea_;
    interfaces_[{user, tag}] = &tagArea_;
    interfaces_[{devices, deviceIid}] = &userDevicesArea_;
    auto& m = userMethods_;
    for (auto* table : {m.data(), tagMethods_.data(), userDevices_.data()}) {
        table[1] = table[2] = methods_[1];
    }
    // One static local user per runtime. Its handle is stable across duplicates.
    m[3] = host_.method(
        "iii>w", +[](Area* area, uint64_t, uint64_t* out) { return localUser(area, true, out); });
    m[4] = host_.method("ii>v", +[](Area*, uint64_t) {});
    m[5] = host_.method("iii>w", +[](Area*, uint64_t a, uint64_t b) { return uint32_t(a != b); });
    m[7] = host_.method(
        "iwi>w", +[](Area* a, uint32_t, AsyncBlock* block) {
            return a->owner->complete(
                block, {Operation::user, SaveStatus::ok, word(reinterpret_cast<uint64_t>(a))});
        });
    m[8] = host_.method(
        "iii>w", +[](Area* a, AsyncBlock* block, uint8_t* out) {
            return a->owner->finish(block, Operation::user, 8, out);
        });
    constexpr uint64_t offlineId = 0x0009000000000001;
    m[9] = host_.method(
        "iii>w", +[](Area*, uint64_t, uint64_t* out) {
            if (!out) {
                return invalid;
            }
            *out = 1;
            return 0u;
        });
    m[10] = host_.method(
        "iii>w", +[](Area* a, uint64_t id, uint64_t* out) { return localUser(a, id == 1, out); });
    m[11] = host_.method(
        "iii>w", +[](Area*, uint64_t, uint64_t* out) {
            if (!out) {
                return invalid;
            }
            *out = offlineId;
            return 0u;
        });
    m[12] = host_.method(
        "iii>w",
        +[](Area* a, uint64_t id, uint64_t* out) { return localUser(a, id == offlineId, out); });
    m[13] = host_.method(
        "iii>w", +[](Area*, uint64_t, uint8_t* out) {
            if (!out) {
                return invalid;
            }
            *out = 0;
            return 0u;
        });
    m[14] = host_.method(
        "iii>w", +[](Area*, uint64_t, uint32_t* out) {
            if (!out) {
                return invalid;
            }
            *out = 0;
            return 0u;
        });
    m[15] = tagMethods_[3] = host_.method(
        "iiwiii>w", +[](Area*, uint64_t, uint32_t part, size_t n, char* out, size_t* used) {
            return putString(part == 2 ? "" : "Player", n, out, used);
        });
    m[19] = host_.method(
        "iii>w", +[](Area*, uint64_t, uint32_t* out) {
            if (!out) {
                return invalid;
            }
            *out = 3;
            return 0u;
        });
    m[33] = userDevices_[4] = networkMethods_[6];
    m[34] = userDevices_[5] = networkMethods_[7];
    userDevices_[3] = host_.method(
        "iii>w", +[](Area* a, uint64_t, uint64_t* out) { return localUser(a, false, out); });
    userServices();
}
uint32_t GameRuntime::localUser(Area* area, bool found, uint64_t* out) {
    if (!found) {
        return 0x89245104;
    }
    if (!out) {
        return invalid;
    }
    *out = reinterpret_cast<uint64_t>(area);
    return 0;
}
void GameRuntime::userServices() {
    auto& m = userMethods_;
    m[20] = host_.method(
        "iiwwii>w", +[](Area*, uint64_t, uint32_t, uint32_t, uint8_t* has, uint32_t* reason) {
            if (reason) {
                *reason = 0;
            }
            if (!has) {
                return invalid;
            }
            *has = 1;
            return 0u;
        });
    m[21] = host_.method(
        "iiwwi>w", +[](Area* area, uint64_t, uint32_t, uint32_t, AsyncBlock* block) {
            return area->owner->complete(block, {Operation::localPrivilege, SaveStatus::ok, {}});
        });
    m[22] = host_.method(
        "ii>w", +[](Area* area, AsyncBlock* b) {
            return area->owner->finish(b, Operation::localPrivilege, 0, nullptr);
        });
    m[23] = host_.method(
        "iiwiiiiiii>w", +[](Area* area, uint64_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t,
                            uint64_t, uint64_t, AsyncBlock* block) {
            return area->owner->complete(block, {Operation::token, SaveStatus(0x89245111), {}});
        });
    m[24] = networkMethods_[9];
    m[25] = host_.method(
        "iiiiii>w", +[](Area* a, AsyncBlock* b, size_t size, uint8_t* out, uint64_t, size_t*) {
            // Offline requests complete with an error; leave result and length untouched.
            return a->owner->finish(b, Operation::token, size, out);
        });
}
GameRuntime::GameRuntime(Host& host, const std::filesystem::path& title)
    : host_(host), title_(title) {
    host.bind(
        "XErrorReport", "wi>v", +[](uint32_t code, const char* message) {
            std::fprintf(stderr, "XErrorReport: %08x%s\n", code,
                         message ? " (message supplied)" : "");
        });
    host.bind("QueryApiImpl", "iii>w", query);
    host.bind("InitializeApiImpl", "ii>w", +[](uint64_t, uint64_t) { return 0u; });
    host.bind("InitializeApiImplEx", "iii>w", +[](uint64_t, uint64_t, uint64_t) { return 0u; });
    host.bind(
        "InitializeApiImplEx2", "iiii>w",
        +[](uint64_t, uint64_t, uint64_t, uint64_t) { return 0u; });
    host.bind("UninitializeApiImpl", ">v", +[] {});
    host.bind("XGameRuntimeInitialize", ">w", +[] { return 0u; });
    host.bind("XGameRuntimeUninitialize", ">v", +[] {});
    methods_[1] = methods_[2] = host.method("i>w", +[](Area*) { return 1u; });
    bindSystem();
    bindDisplay();
    bindPackage();
    bindShell();
    bindInvites();
    bindUI();
    bindStore();
    bindSpeech();
    bindNetwork();
    bindUser();
    bindStorage();
    asyncMethods();
    bindTasks();
    providerMethods();
    bindDeletion();
    enumerationMethods();
    readMethods();
    writeMethods();
    host_.requireMethods(methods_, "XGameSave");
    host_.requireMethods(storageMethods_, "XPersistentStorage");
    host_.requireMethods(systemMethods_, "XSystem");
    host_.requireMethods(infoMethods_, "XAnalytics");
    host_.requireMethods(titleMethods_, "XTitle");
    host_.requireMethods(userMethods_, "XUser");
    host_.requireMethods(tagMethods_, "XGamertag");
    host_.requireMethods(userDevices_, "XUserDevice");
    host_.requireMethods(networkMethods_, "XNetworking");
    host_.requireMethods(taskMethods_, "XTaskQueue");
}
uint32_t GameRuntime::complete(AsyncBlock* block, Result result) {
    if (!block) {
        return invalid;
    }
    Completion target{};
    {
        std::unique_lock lock(lock_);
        if (!prepare(block, lock)) {
            return invalid;
        }
        target = {block, block->queue, block->callback};
        block->internal[1] = uint32_t(result.status);
        block->internal[2] = result.data.size();
        if (!result.data.empty() && int32_t(result.status) >= 0) {
            results_.insert_or_assign(block, std::move(result));
        }
    }
    published_.notify_all();
    postCompletion(target);
    return 0;
}
uint32_t GameRuntime::finish(AsyncBlock* block, Operation op, size_t size, uint8_t* out,
                             uint32_t* count) {
    if (!block) {
        return invalid;
    }
    std::lock_guard lock(lock_);
    const auto status = uint32_t(block->internal[1]);
    // Errors and zero-sized results live on the block and can be queried again.
    if (int32_t(status) < 0 || !block->internal[2]) {
        return status;
    }
    auto found = results_.find(block);
    if (found == results_.end()) {
        return calls_.contains(block) ? invalid : 0x8000000eu;
    }
    auto& result = found->second;
    if (result.op != op) {
        return invalid;
    }
    if (result.data.size() > size || !out) {
        return op == Operation::read ? uint32_t(SaveStatus::bufferSmall) : 0x8007007au;
    }
    std::memcpy(out, result.data.data(), result.data.size());
    if (count) {
        *count = relocate(out, result.data.size());
    }
    results_.erase(found);
    return status;
}
uint32_t GameRuntime::asyncSize(AsyncBlock* block, uint64_t* size) {
    if (!block || !size) {
        return invalid;
    }
    std::lock_guard guard(lock_);
    auto result = uint32_t(block->internal[1]);
    if (int32_t(result) >= 0) {
        *size = block->internal[2];
    }
    return result;
}
void GameRuntime::asyncMethods() {
    host_.bind(
        "XAsyncGetStatus", "ib>w",
        +[](AsyncBlock* block, uint8_t wait) { return current().asyncStatus(block, wait); });
    host_.bind(
        "XAsyncGetResultSize", "ii>w",
        +[](AsyncBlock* block, uint64_t* size) { return current().asyncSize(block, size); });
}
void GameRuntime::enumerationMethods() {
    methods_[13] = host_.method(
        "iiiii>w",
        +[](Area* area, uint64_t provider, const char* name, uint64_t context, uint64_t callback) {
            if (!name) {
                return invalid;
            }
            return area->owner->reportSlots(provider, name, context, callback);
        });
    methods_[14] = host_.method(
        "iiii>w", +[](Area* area, uint64_t provider, uint64_t context, uint64_t callback) {
            return area->owner->reportSlots(provider, nullptr, context, callback);
        });
    methods_[19] = host_.method(
        "iiiii>w",
        +[](Area* area, uint64_t slot, const char* prefix, uint64_t context, uint64_t callback) {
            return area->owner->reportBlobs(slot, prefix ? prefix : "", context, callback);
        });
}
uint32_t GameRuntime::reportSlots(uint64_t provider, const char* name, uint64_t context,
                                  uint64_t callback) {
    struct Info {
        const char* name;
        const char* display;
        uint32_t count, padding;
        uint64_t size;
        int64_t modified;
        uint64_t sync;
    };
    static_assert(sizeof(Info) == 48);
    std::shared_ptr<GameSaves> store;
    {
        std::lock_guard lock(lock_);
        auto it = providers_.find(provider);
        if (!callback || it == providers_.end()) {
            return invalid;
        }
        if (name && !GameSaves::valid(name)) {
            return uint32_t(SaveStatus::invalidName);
        }
        store = it->second;
    }
    // Guest callbacks may synchronously request another slot. Do not retain locks across them.
    auto slots = store->list();
    if (host_.diagnostic()) {
        std::fprintf(stderr, "XGameSave: enumerate slots=%zu filtered=%d\n", slots.size(),
                     name != nullptr);
    }
    for (auto& slot : slots) {
        if (name && slot.name != name) {
            continue;
        }
        Info info{slot.name.c_str(),
                  slot.display.c_str(),
                  uint32_t(slot.blobs.size()),
                  0,
                  slot.size(),
                  slot.modified,
                  0};
        auto result =
            host_.invokeAddress(callback, std::array{reinterpret_cast<uint64_t>(&info), context});
        if (!result) {
            return unsupported;
        }
        if (!(result->r[0] & 255)) {
            break;
        }
    }
    return 0;
}
uint32_t GameRuntime::reportBlobs(uint64_t handle, const char* prefix, uint64_t context,
                                  uint64_t callback) {
    struct Info {
        const char* name;
        uint32_t size, padding;
    };
    Slot selected;
    {
        std::lock_guard lock(lock_);
        auto it = slots_.find(handle);
        if (!callback || it == slots_.end()) {
            return invalid;
        }
        selected = it->second;
    }
    auto slots = selected.store->list();
    auto it = std::ranges::find(slots, selected.name, &SlotInfo::name);
    if (it == slots.end()) {
        return 0;
    }
    for (auto& [name, size] : it->blobs) {
        if (!name.starts_with(prefix)) {
            continue;
        }
        Info info{name.c_str(), size, 0};
        auto result =
            host_.invokeAddress(callback, std::array{reinterpret_cast<uint64_t>(&info), context});
        if (!result) {
            return unsupported;
        }
        if (!(result->r[0] & 255)) {
            break;
        }
    }
    return 0;
}
void GameRuntime::bindDeletion() {
    methods_[11] = host_.method(
        "iiii>w", +[](Area* area, uint64_t provider, const char* name, AsyncBlock* block) {
            if (!block) {
                return invalid;
            }
            auto& self = *area->owner;
            Result result{Operation::erase, SaveStatus::invalidArgument, {}};
            {
                std::lock_guard guard(self.lock_);
                auto iter = self.providers_.find(provider);
                if (name && iter != self.providers_.end()) {
                    result.status = iter->second->erase(name);
                }
            }
            return self.complete(block, std::move(result));
        });
    methods_[12] = host_.method(
        "ii>w", +[](Area* area, AsyncBlock* block) {
            return area->owner->finish(block, Operation::erase, 0, nullptr);
        });
}
void GameRuntime::providerMethods() {
    // These slots return E_NOTIMPL in both pinned interfaces, not an import trap.
    for (auto index : {0, 3, 7, 10, 15, 18, 27}) {
        methods_[index] = host_.method("i>w", +[](Area*) { return 0x80004001u; });
    }
    methods_[4] = host_.method(
        "iiibi>w", +[](Area* area, uint64_t, const char* config, uint8_t, AsyncBlock* block) {
            auto& self = *area->owner;
            Result result{Operation::initialize, SaveStatus::denied, {}};
            if (!block) {
                return invalid;
            }
            if (!self.title_.empty()) {
                try {
                    auto store = std::make_shared<GameSaves>(self.title_, config ? config : "");
                    std::lock_guard lock(self.lock_);
                    auto handle = self.next_++;
                    self.providers_.emplace(handle, std::move(store));
                    result.status = SaveStatus::ok;
                    result.data = word(handle);
                } catch (SaveStatus error) {
                    result.status = error;
                } catch (const std::system_error&) {
                    result.status = SaveStatus::denied;
                }
            }
            return self.complete(block, std::move(result));
        });
    methods_[5] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* provider) {
            return area->owner->finish(block, Operation::initialize, 8, provider);
        });
    methods_[6] = host_.method(
        "ii>v", +[](Area* area, uint64_t handle) {
            std::lock_guard lock(area->owner->lock_);
            area->owner->providers_.erase(handle);
        });
    quotaMethods();
}
void GameRuntime::quotaMethods() {
    methods_[8] = host_.method(
        "iii>w", +[](Area* area, uint64_t handle, AsyncBlock* block) {
            auto& self = *area->owner;
            Result result{Operation::quota, SaveStatus::invalidArgument, {}};
            {
                std::lock_guard lock(self.lock_);
                if (auto it = self.providers_.find(handle); it != self.providers_.end()) {
                    result.status = SaveStatus::ok;
                    result.data = word(it->second->remaining());
                }
            }
            return self.complete(block, std::move(result));
        });
    methods_[9] = host_.method(
        "iii>w", +[](Area* area, AsyncBlock* block, uint8_t* out) {
            return area->owner->finish(block, Operation::quota, 8, out);
        });
    methods_[16] = host_.method(
        "iiii>w", +[](Area* area, uint64_t handle, const char* name, uint64_t* out) {
            auto& self = *area->owner;
            std::lock_guard lock(self.lock_);
            auto it = self.providers_.find(handle);
            if (!out || !name || it == self.providers_.end()) {
                return invalid;
            }
            if (!GameSaves::valid(name)) {
                return uint32_t(SaveStatus::invalidName);
            }
            *out = self.next_++;
            self.slots_.emplace(*out, Slot{it->second, name});
            return 0u;
        });
    methods_[17] = host_.method(
        "ii>v", +[](Area* area, uint64_t handle) {
            std::lock_guard lock(area->owner->lock_);
            area->owner->slots_.erase(handle);
        });
}
namespace {
// A read fails before the count is written. An empty successful result still publishes zero.
uint32_t reportRead(uint32_t status, uint32_t* count, uint32_t returned) {
    if (status) {
        return status;
    }
    if (!count) {
        return invalid;
    }
    std::memcpy(count, &returned, sizeof(returned));
    return 0;
}
} // namespace
void GameRuntime::readMethods() {
    methods_[20] = host_.method(
        "iiiiii>w", +[](Area* area, uint64_t handle, const char* const* names, uint32_t* count,
                        size_t size, uint8_t* out) {
            auto& self = *area->owner;
            std::lock_guard lock(self.lock_);
            auto it = self.slots_.find(handle);
            if (it == self.slots_.end()) {
                return invalid;
            }
            auto& slot = it->second;
            uint32_t returned = 0;
            if (count) {
                std::memcpy(&returned, count, sizeof(returned));
            }
            auto status = slot.store->read(slot.name, names, returned, {out, out ? size : 0});
            if (self.host_.diagnostic()) {
                std::fprintf(stderr, "XGameSave: read count=%u capacity=%zu status=%08x\n",
                             returned, size, uint32_t(status));
            }
            return reportRead(uint32_t(status), count, returned);
        });
    methods_[21] = host_.method(
        "iiiwi>w", +[](Area* area, uint64_t handle, const char* const* names, uint32_t count,
                       AsyncBlock* block) {
            auto& self = *area->owner;
            Result result{Operation::read, SaveStatus::invalidArgument, {}};
            {
                std::lock_guard lock(self.lock_);
                auto it = self.slots_.find(handle);
                if (it != self.slots_.end()) {
                    auto& slot = it->second;
                    result.status = slot.store->snapshot(slot.name, names, count, result.data);
                    if (self.host_.diagnostic()) {
                        std::fprintf(stderr, "XGameSave: snapshot bytes=%zu status=%08x\n",
                                     result.data.size(), uint32_t(result.status));
                    }
                }
            }
            return self.complete(block, std::move(result));
        });
    methods_[22] = host_.method(
        "iiiii>w", +[](Area* area, AsyncBlock* block, size_t size, uint8_t* out, uint32_t* count) {
            uint32_t returned = 0;
            auto status = area->owner->finish(block, Operation::read, size, out, &returned);
            return reportRead(status, count, returned);
        });
}
void GameRuntime::writeMethods() {
    methods_[23] = host_.method(
        "iiii>w", +[](Area* area, uint64_t handle, const char* display, uint64_t* out) {
            auto& self = *area->owner;
            std::lock_guard lock(self.lock_);
            auto slot = self.slots_.find(handle);
            if (!out || slot == self.slots_.end()) {
                return invalid;
            }
            Update update{slot->second, {}, {}};
            if (display) {
                update.display = display;
            }
            *out = self.next_++;
            self.updates_.emplace(*out, std::move(update));
            return 0u;
        });
    methods_[24] = host_.method(
        "ii>v", +[](Area* area, uint64_t handle) {
            std::lock_guard lock(area->owner->lock_);
            area->owner->updates_.erase(handle);
        });
    methods_[25] = host_.method(
        "iiiii>w",
        +[](Area* area, uint64_t handle, const char* name, const uint8_t* data, size_t size) {
            auto& self = *area->owner;
            std::lock_guard lock(self.lock_);
            auto it = self.updates_.find(handle);
            if (!name || !*name || (!data && size) || it == self.updates_.end()) {
                return invalid;
            }
            if (size > 16ULL << 20) {
                return uint32_t(SaveStatus::updateTooBig);
            }
            auto& bytes = it->second.changes[name].emplace();
            if (size) {
                bytes.assign(data, data + size);
            }
            return 0u;
        });
    submitMethods();
}
void GameRuntime::submitMethods() {
    methods_[26] = host_.method(
        "iii>w", +[](Area* area, uint64_t handle, const char* name) {
            auto& self = *area->owner;
            std::lock_guard lock(self.lock_);
            auto it = self.updates_.find(handle);
            if (!name || !*name || it == self.updates_.end()) {
                return invalid;
            }
            it->second.changes[name] = std::nullopt;
            return 0u;
        });
    methods_[28] = host_.method(
        "iii>w", +[](Area* area, uint64_t handle, AsyncBlock* block) {
            auto& self = *area->owner;
            Result result{Operation::submit, SaveStatus::invalidArgument, {}};
            if (!block) {
                return invalid;
            }
            {
                std::lock_guard lock(self.lock_);
                auto it = self.updates_.find(handle);
                if (it != self.updates_.end()) {
                    auto& update = it->second;
                    auto& slot = update.slot;
                    result.status = slot.store->update(slot.name, update.display, update.changes);
                }
            }
            return self.complete(block, std::move(result));
        });
    methods_[29] = host_.method(
        "ii>w", +[](Area* area, AsyncBlock* block) {
            return area->owner->finish(block, Operation::submit, 0, nullptr);
        });
}
} // namespace martini::xbox
namespace martini::xbox {
void GameRuntime::mountStorage(uint64_t quota) {
    if (title_.empty() || mounted_) {
        throw std::runtime_error("invalid title mount");
    }
    auto mount = [&](char letter, const char* name) {
        auto path = title_ / name;
        std::filesystem::create_directory(path);
        if (std::filesystem::is_symlink(path)) {
            throw std::runtime_error("indirect title drive");
        }
        if (letter) {
            host_.mountDrive(letter, path, true);
        } else {
            storageRoot_[0] = host_.mountStorageDrive(path);
        }
    };
    mount('T', "temporary");
    mount(0, "storage");
    storageLimit_ = quota;
    mounted_ = true;
}
GameRuntime::Space GameRuntime::space() const {
    namespace fs = std::filesystem;
    if (!mounted_) {
        return {};
    }
    std::error_code error;
    fs::recursive_directory_iterator item(title_ / "storage",
                                          fs::directory_options::skip_permission_denied, error);
    uint64_t used = 0;
    for (; item != fs::recursive_directory_iterator{}; item.increment(error)) {
        struct stat entry{};
        if (::lstat(item->path().c_str(), &entry) == 0 && !S_ISDIR(entry.st_mode)) {
            used += entry.st_size;
        }
    }
    // BareMetalVI reports the title's quota independently of host disk usage.
    uint64_t left = storageLimit_ - std::min(storageLimit_, used);
    return Space{left, left, used, storageLimit_};
}
void GameRuntime::bindStorage() {
    auto& m = storageMethods_;
    m[1] = m[2] = methods_[1];
    m[3] = host_.method(
        "ii>w", +[](Area* area, uint64_t* out) {
            if (!area->owner->storageRoot_[0]) {
                return unsupported;
            }
            if (!out) {
                return invalid;
            }
            *out = sizeof storageRoot_;
            return 0u;
        });
    m[4] = host_.method(
        "iiii>w", +[](Area* area, size_t length, char* out, size_t* used) {
            auto& root = area->owner->storageRoot_;
            if (!root[0]) {
                return unsupported;
            }
            if (length < sizeof root) {
                return 0x80004005u;
            }
            return putString(root, length, out, used);
        });
    bindQuota();
}
void GameRuntime::bindQuota() {
    auto& m = storageMethods_;
    m[5] = host_.method(
        "ii>w", +[](Area* area, Space* out) {
            if (!out) {
                return invalid;
            }
            *out = area->owner->space();
            return 0u;
        });
    m[6] = host_.method(
        "iii>w", +[](Area* area, uint64_t bytes, AsyncBlock* block) {
            auto status =
                bytes <= area->owner->space().free ? SaveStatus::ok : SaveStatus(0x80004004);
            return area->owner->complete(block, {Operation::prompt, status, {}});
        });
    m[7] = host_.method(
        "ii>w", +[](Area* area, AsyncBlock* block) {
            return area->owner->finish(block, Operation::prompt, 0, nullptr);
        });
    host_.requireMethods(m, "PersistentLocalStorage");
}
} // namespace martini::xbox
