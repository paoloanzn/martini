#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <mutex>
#include <set>

namespace martini::xbox {
namespace {
template <class Char> using Text = std::basic_string<Char>;
template <class Char> Text<Char> convert(const std::string& value) {
    if constexpr (std::is_same_v<Char, char>) {
        return value;
    } else {
        return std::filesystem::path(value).u16string();
    }
}
template <class Char> struct Parameters {
    Text<Char> executable, command, empty;
    std::array<Char*, 2> args;
    Char** argv = args.data();
    Char* program;
    Char* cmd;
    std::vector<Text<Char>> strings;
    std::vector<Char*> entries;
    Char** env = nullptr;
    std::set<Text<Char>> cache;
    explicit Parameters(const std::string& name)
        : executable(convert<Char>(name)), command(convert<Char>("\"" + name + "\"")),
          args{executable.data(), nullptr}, program(executable.data()), cmd(command.data()) {}
    void initialize(const std::map<std::string, std::string>& values) {
        if (env) {
            return;
        }
        for (auto& [key, value] : values) {
            strings.push_back(convert<Char>(key + "=" + value));
        }
        for (auto& item : strings) {
            entries.push_back(item.data());
        }
        entries.push_back(nullptr);
        env = entries.data();
    }
};
bool sameName(std::string_view a, std::string_view b) {
    auto lower = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + 32 : int(c); };
    return std::ranges::equal(a, b, {}, lower, lower);
}
} // namespace
class ProcessArguments {
    int argc_ = 1, appType_ = 0, fileMode_ = 0, commitMode_ = 0;
    Parameters<char> narrow_;
    Parameters<char16_t> wide_;
    std::map<std::string, std::string> values_;
    std::recursive_mutex lock_;
    static ProcessArguments& current() {
        return *ThreadEnvironment::currentHost().arguments_;
    }
    template <class Char> static Parameters<Char>& parameters() {
        if constexpr (std::is_same_v<Char, char>) {
            return current().narrow_;
        } else {
            return current().wide_;
        }
    }
    auto find(const std::string& name) {
        auto exact = values_.find(name);
        if (exact != values_.end()) {
            return exact;
        }
        return std::ranges::find_if(values_,
                                    [&](const auto& pair) { return sameName(pair.first, name); });
    }
    template <class Char> static Char*** environment() {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto& params = parameters<Char>();
        params.initialize(self.values_);
        return &params.env;
    }
    template <class Char> static const Char* get(const Char* name) {
        if (!name || !*name) {
            return nullptr;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        try {
            auto found = self.find(std::filesystem::path(name).string());
            if (found == self.values_.end()) {
                return nullptr;
            }
            auto& cache = parameters<Char>().cache;
            return cache.emplace(convert<Char>(found->second)).first->c_str();
        } catch (...) {
            return nullptr;
        }
    }
    template <class Char> static uint32_t query(const Char* name, Char* out, uint32_t count) {
        const Char* value = get(name);
        if (!value) {
            ThreadEnvironment::setError(203);
            return 0;
        }
        auto n = std::char_traits<Char>::length(value);
        if (!out || n >= count) {
            return n + 1;
        }
        std::copy_n(value, n + 1, out);
        ThreadEnvironment::setError(0);
        return n;
    }
    template <class Char> static uint32_t set(const Char* name, const Char* value) {
        if (!name || !*name) {
            ThreadEnvironment::setError(87);
            return 0;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        try {
            auto key = std::filesystem::path(name).string();
            if (key.contains('=')) {
                ThreadEnvironment::setError(87);
                return 0;
            }
            auto it = self.find(key);
            if (!value) {
                if (it != self.values_.end()) {
                    self.values_.erase(it);
                }
            } else {
                self.values_[it == self.values_.end() ? key : it->first] =
                    std::filesystem::path(value).string();
            }
            return 1;
        } catch (...) {
            ThreadEnvironment::setError(1113);
            return 0;
        }
    }
    template <class Char> static void bindText(Host& host) {
        constexpr bool wide = std::is_same_v<Char, char16_t>;
        host.bind(
            wide ? "GetCommandLineW" : "GetCommandLineA", ">i",
            +[]() { return parameters<Char>().command.data(); });
        host.bind(
            wide ? "__p___wargv" : "__p___argv", ">i", +[]() { return &parameters<Char>().argv; });
        host.bind(
            wide ? "__p__wpgmptr" : "__p__pgmptr", ">i",
            +[]() { return &parameters<Char>().program; });
        host.bind(
            wide ? "__p__wcmdln" : "__p__acmdln", ">i", +[]() { return &parameters<Char>().cmd; });
        host.bind(
            wide ? "_configure_wide_argv" : "_configure_narrow_argv", "w>w", +[](uint32_t mode) {
                auto& args = parameters<Char>();
                if (mode > 2) {
                    return 22;
                }
                args.argv = args.args.data();
                return 0;
            });
        host.bind(
            wide ? "_get_wide_winmain_command_line" : "_get_narrow_winmain_command_line", ">i",
            +[]() { return parameters<Char>().empty.data(); });
        bindEnvironment<Char>(host);
    }
    template <class Char> static void bindEnvironment(Host& host) {
        constexpr bool wide = std::is_same_v<Char, char16_t>;
        host.bind(
            wide ? "_initialize_wide_environment" : "_initialize_narrow_environment", ">w", +[]() {
                try {
                    environment<Char>();
                    return 0;
                } catch (...) {
                    return 12;
                }
            });
        host.bind(wide ? "__p__wenviron" : "__p__environ", ">i", environment<Char>);
        host.bind(
            wide ? "_get_initial_wide_environment" : "_get_initial_narrow_environment", ">i",
            +[]() { return *environment<Char>(); });
        host.bind(wide ? "_wgetenv" : "getenv", "i>i", get<Char>);
        host.bind(wide ? "GetEnvironmentVariableW" : "GetEnvironmentVariableA", "iiw>w",
                  query<Char>);
        host.bind(
            wide ? "_wputenv_s" : "_putenv_s", "ii>w", +[](const Char* key, const Char* value) {
                if (!value || !set<Char>(key, *value ? value : nullptr)) {
                    return 22;
                }
                return 0;
            });
        host.bind(wide ? "SetEnvironmentVariableW" : "SetEnvironmentVariableA", "ii>w", set<Char>);
    }

  public:
    ProcessArguments(Host& host, const std::string& program) : narrow_(program), wide_(program) {
        // Never leak launcher credentials to the guest or mutate the Mac's process environment.
        for (auto name : {"LANG", "TZ", "LC_ALL", "LC_CTYPE"}) {
            if (auto* value = std::getenv(name)) {
                values_[name] = value;
            }
        }
        bindText<char>(host);
        bindText<char16_t>(host);
        host.bind("__p___argc", ">i", +[]() { return &current().argc_; });
        host.bind("_set_app_type", "w>v", +[](int type) { current().appType_ = type; });
        host.bind("_query_app_type", ">w", +[]() { return current().appType_; });
        host.bind("__p__fmode", ">i", +[]() { return &current().fileMode_; });
        host.bind("__p__commode", ">i", +[]() { return &current().commitMode_; });
        host.bind(
            "_set_fmode", "w>w", +[](int mode) {
                current().fileMode_ = mode;
                return 0;
            });
    }
};
std::shared_ptr<ProcessArguments> bindArguments(Host& host, const std::string& program) {
    return std::make_shared<ProcessArguments>(host, program);
}
} // namespace martini::xbox
