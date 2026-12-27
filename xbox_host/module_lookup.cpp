#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
namespace martini::xbox {
namespace {
Host& current() {
    return ThreadEnvironment::currentHost();
}
template <class Char> uint64_t handle(const Char* name) {
    if (!name) {
        return current().address(0);
    }
    try {
        auto base = *name ? current().module(std::filesystem::path(name).string()) : 0;
        if (!base) {
            ThreadEnvironment::setError(126);
        }
        return base;
    } catch (...) {
        ThreadEnvironment::setError(1113);
        return 0;
    }
}
template <class Char> uint32_t extended(uint32_t flags, const Char* name, uint64_t* out) {
    if (!out || (flags & ~7u) || (flags & 3) == 3) {
        ThreadEnvironment::setError(87);
        return 0;
    }
    *out = flags & 4 ? current().containingModule(reinterpret_cast<uint64_t>(name)) : handle(name);
    if (!*out) {
        ThreadEnvironment::setError(126);
    }
    return *out != 0;
}
template <class Char> uint32_t path(uint64_t module, Char* buffer, uint32_t count) {
    auto file = current().modulePath(module);
    if (file.empty()) {
        ThreadEnvironment::setError(126);
        return 0;
    }
    if (!buffer || count == 0) {
        ThreadEnvironment::setError(122);
        return 0;
    }
    std::basic_string<Char> text;
    if constexpr (std::is_same_v<Char, char>) {
        text = file;
    } else {
        text = std::filesystem::path(file).u16string();
    }
    auto copied = std::min(text.size(), size_t(count - 1));
    std::copy_n(text.data(), copied, buffer);
    buffer[copied] = 0;
    if (copied < text.size()) {
        ThreadEnvironment::setError(122);
        return count;
    }
    ThreadEnvironment::setError(0);
    return copied;
}
template <class Char> uint64_t load(const Char* name, uint64_t file, uint32_t flags) {
    if (!name || file) {
        ThreadEnvironment::setError(87);
        return 0;
    }
    if (current().diagnostic()) {
        auto path = std::filesystem::path(name).string();
        auto key = path.substr(path.find_last_of("/\\") + 1);
        std::fprintf(stderr, "module request: %.128s flags=%x\n", key.c_str(), flags);
    }
    if (flags & 0x63) {
        ThreadEnvironment::setError(50);
        return 0;
    }
    auto module = handle(name);
    return current().retainModule(module, true) ? module : 0;
}
uint32_t release(uint64_t module) {
    if (!current().retainModule(module, false)) {
        ThreadEnvironment::setError(6);
        return 0;
    }
    return 1;
}
uint32_t disable(uint64_t module) {
    if (!current().disableThreadCalls(module)) {
        ThreadEnvironment::setError(87);
        return 0;
    }
    return 1;
}
uint64_t procedure(uint64_t base, uint64_t name) {
    auto target = name <= 65535 ? current().procedure(base, {}, name)
                                : current().procedure(base, reinterpret_cast<const char*>(name));
    if (!target) {
        if (current().diagnostic() && name > 65535) {
            std::fprintf(stderr, "missing export: %.128s\n", reinterpret_cast<const char*>(name));
        }
        ThreadEnvironment::setError(127);
    }
    return target;
}
} // namespace
void bindModules(Host& host) {
    host.bind("GetModuleHandleA", "i>i", handle<char>);
    host.bind("GetModuleHandleW", "i>i", handle<char16_t>);
    host.bind("GetModuleHandleExA", "wii>w", extended<char>);
    host.bind("GetModuleHandleExW", "wii>w", extended<char16_t>);
    host.bind("GetModuleFileNameA", "iiw>w", path<char>);
    host.bind("GetModuleFileNameW", "iiw>w", path<char16_t>);
    host.bind("LoadLibraryExW", "iiw>i", load<char16_t>);
    host.bind("LoadLibraryExA", "iiw>i", load<char>);
    host.bind("LoadLibraryA", "i>i", +[](const char* name) { return load(name, 0, 0); });
    host.bind("LoadLibraryW", "i>i", +[](const char16_t* name) { return load(name, 0, 0); });
    host.bind("FreeLibrary", "i>w", release);
    host.bind("DisableThreadLibraryCalls", "i>w", disable);
    host.bind("GetProcAddress", "ii>i", procedure);
}
} // namespace martini::xbox
