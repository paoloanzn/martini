#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <unicode/utf16.h>
#include <unicode/utf8.h>

namespace martini::xbox {
extern thread_local int guestErrno;
int invalidProcessParameter(int error);
namespace {
template <class Char> using Text = std::basic_string<Char>;
// Host environment bytes are not guaranteed to be UTF-8. Replace each invalid
// subsequence once at ingestion so the two guest character widths agree.
bool firstContinuation(uint8_t lead, uint8_t next) {
    if (lead >= 0xf0) {
        return U8_IS_VALID_LEAD4_AND_T1(lead, next);
    }
    if (lead >= 0xe0) {
        return U8_IS_VALID_LEAD3_AND_T1(lead, next);
    }
    return U8_IS_TRAIL(next);
}
bool consumeContinuation(std::string_view text, size_t& i, uint8_t lead) {
    if (!U8_IS_LEAD(lead) || i == text.size() || !firstContinuation(lead, text[i])) {
        return false;
    }
    auto end = i + U8_COUNT_TRAIL_BYTES(lead);
    while (i < end && i < text.size() && U8_IS_TRAIL(text[i])) {
        ++i;
    }
    return i == end;
}
std::string environmentText(std::string_view text) {
    std::string value;
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        auto lead = uint8_t(text[i++]);
        size_t at = i - 1;
        if (U8_IS_SINGLE(lead) || consumeContinuation(text, i, lead)) {
            continue;
        }
        value.append(text.substr(start, at - start)).append("\xef\xbf\xbd");
        start = i;
    }
    value.append(text.substr(start));
    return value;
}
std::string environmentText(std::u16string_view text) {
    std::u16string value(text);
    for (size_t i = 0; i < value.size(); ++i) {
        if (U16_IS_LEAD(value[i]) && i + 1 < value.size() && U16_IS_TRAIL(value[i + 1])) {
            ++i;
        } else if (U16_IS_SURROGATE(value[i])) {
            value[i] = 0xfffd;
        }
    }
    return std::filesystem::path(value).string();
}
template <class Char> Text<Char> convert(const std::string& value) {
    if constexpr (std::is_same_v<Char, char>) {
        return value;
    } else {
        return std::filesystem::path(value).u16string();
    }
}
// CRT quoting is distinct from Win32's always-quoted executable filename.
std::string quoteArgument(std::string_view value) {
    if (!value.empty() && value.find_first_of(" \t\"") == std::string_view::npos) {
        return std::string(value);
    }
    std::string result(1, '"');
    size_t slashes = 0;
    for (char ch : value) {
        if (ch == '\\') {
            ++slashes;
            continue;
        }
        result.append(ch == '"' ? 2 * slashes + 1 : slashes, '\\');
        result.push_back(ch);
        slashes = 0;
    }
    result.append(2 * slashes, '\\');
    result.push_back('"');
    return result;
}
template <class Char> struct Parameters {
    Text<Char> executable, argument, command, crtCommand, empty;
    std::array<Char*, 2> args;
    Char** argv = args.data();
    Char* program;
    Char* cmd;
    std::vector<Text<Char>> strings;
    std::vector<Char*> entries;
    Char** env = nullptr;
    std::set<Text<Char>> cache;
    explicit Parameters(const std::string& name)
        : executable(convert<Char>(name)), argument(executable),
          command(convert<Char>("\"" + name.substr(name.find_last_of("/\\") + 1) + "\"")),
          crtCommand(convert<Char>(quoteArgument(name))), args{argument.data(), nullptr},
          program(executable.data()), cmd(crtCommand.data()) {}
    void initialize(const std::map<std::string, std::string>& values) {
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
    std::mutex lock_;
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
        return &parameters<Char>().env;
    }
    template <class Char> static const Char* get(const Char* name) {
        if (!name || !*name) {
            return nullptr;
        }
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        try {
            auto found = self.find(environmentText(name));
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
        if (!name) {
            ThreadEnvironment::setError(87);
            return 0;
        }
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
            auto key = environmentText(name);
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
                self.values_[it == self.values_.end() ? key : it->first] = environmentText(value);
            }
            return 1;
        } catch (...) {
            ThreadEnvironment::setError(1113);
            return 0;
        }
    }
    static int readVariable(size_t* length, char* out, size_t capacity, const char* name) {
        if (!length || !name || ((out == nullptr) != (capacity == 0))) {
            return invalidProcessParameter(22);
        }
        auto value = get(name);
        *length = value ? std::strlen(value) + 1 : 0;
        if (!out) {
            return 0;
        }
        if (!value || *length > capacity) {
            *out = 0;
            return value ? invalidProcessParameter(34) : 0;
        }
        std::memcpy(out, value, *length);
        return 0;
    }
    static int copyVariable(char** out, size_t* length, const char* name) {
        if (!out || !name) {
            return invalidProcessParameter(22);
        }
        auto value = get(name);
        auto size = value ? std::strlen(value) + 1 : 0;
        *out = nullptr;
        if (value) {
            *out = static_cast<char*>(std::malloc(size));
            if (!*out) {
                return guestErrno = 12;
            }
            std::memcpy(*out, value, size);
        }
        if (length) {
            *length = size;
        }
        return 0;
    }
    template <class Char> static int put(const Char* key, const Char* value) {
        if (!value || !set<Char>(key, *value ? value : nullptr)) {
            return invalidProcessParameter(22);
        }
        return 0;
    }
    template <class Char> static int assignment(const Char* entry) {
        if (entry) {
            std::basic_string_view<Char> text(entry);
            auto split = text.find('=');
            if (split != text.npos) {
                Text<Char> name(text.substr(0, split));
                return put(name.c_str(), entry + split + 1) ? -1 : 0;
            }
        }
        invalidProcessParameter(22);
        return -1;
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
            wide ? "_get_wpgmptr" : "_get_pgmptr", "i>w", +[](Char** out) {
                if (!out) {
                    return invalidProcessParameter(22);
                }
                *out = parameters<Char>().executable.data();
                return 0;
            });
        host.bind(
            wide ? "__p__wcmdln" : "__p__acmdln", ">i", +[]() { return &parameters<Char>().cmd; });
        host.bind(
            wide ? "_configure_wide_argv" : "_configure_narrow_argv", "w>w",
            +[](uint32_t) { return 0; });
        host.bind(
            wide ? "_get_wide_winmain_command_line" : "_get_narrow_winmain_command_line", ">i",
            +[]() { return parameters<Char>().empty.data(); });
        bindEnvironment<Char>(host);
    }
    template <class Char> static void bindEnvironment(Host& host) {
        constexpr bool wide = std::is_same_v<Char, char16_t>;
        host.bind(
            wide ? "_initialize_wide_environment" : "_initialize_narrow_environment", ">w",
            +[]() { return 0; });
        host.bind(wide ? "__p__wenviron" : "__p__environ", ">i", environment<Char>);
        host.bind(
            wide ? "_get_initial_wide_environment" : "_get_initial_narrow_environment", ">i",
            +[]() { return parameters<Char>().entries.data(); });
        host.bind(wide ? "_wgetenv" : "getenv", "i>i", get<Char>);
        host.bind(wide ? "GetEnvironmentVariableW" : "GetEnvironmentVariableA", "iiw>w",
                  query<Char>);
        host.bind(wide ? "_wputenv_s" : "_putenv_s", "ii>w", put<Char>);
        host.bind(wide ? "_wputenv" : "_putenv", "i>w", assignment<Char>);
        host.bind(wide ? "SetEnvironmentVariableW" : "SetEnvironmentVariableA", "ii>w", set<Char>);
    }

  public:
    ProcessArguments(Host& host, const std::string& program) : narrow_(program), wide_(program) {
        // Never leak launcher credentials to the guest or mutate the Mac's process environment.
        for (auto name : {"LANG", "TZ", "LC_ALL", "LC_CTYPE"}) {
            if (auto* value = std::getenv(name)) {
                values_[name] = environmentText(value);
            }
        }
        // The initial environment arrays are snapshots, independent of subsequent guest writes.
        narrow_.initialize(values_);
        wide_.initialize(values_);
        bindText<char>(host);
        bindText<char16_t>(host);
        host.bind("getenv_s", "iiii>w", readVariable);
        host.bind("_dupenv_s", "iii>w", copyVariable);
        host.bind("__p___argc", ">i", +[]() { return &current().argc_; });
        host.bind("_set_app_type", "w>v", +[](int type) { current().appType_ = type; });
        host.bind("_query_app_type", ">w", +[]() { return current().appType_; });
        host.bind("__p__fmode", ">i", +[]() { return &current().fileMode_; });
        host.bind(
            "_get_fmode", "i>w", +[](int* out) {
                if (!out) {
                    return invalidProcessParameter(22);
                }
                *out = current().fileMode_;
                return 0;
            });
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
