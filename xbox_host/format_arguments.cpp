#include "xbox_host/import_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>

namespace martini::xbox {
namespace {
struct InvalidFormat {};
constexpr size_t limit = 16 << 20;
struct Arguments {
    const uint64_t* slots;
    uint64_t next() {
        if (!slots) {
            throw InvalidFormat{};
        }
        uint64_t value;
        std::memcpy(&value, slots++, 8);
        return value;
    }
};
struct Spec {
    std::string flags, length;
    int width = 0, precision = -1;
    char conversion = 0;
    template <typename C> static int number(const C*& p, Arguments& args) {
        if (*p == '*') {
            ++p;
            auto n = int32_t(args.next());
            if (n > int(limit) || n < -int(limit)) {
                throw InvalidFormat{};
            }
            return n;
        }
        int n = 0;
        while (*p >= '0' && *p <= '9') {
            n = n * 10 + (*p++ - '0');
            if (n > int(limit)) {
                throw InvalidFormat{};
            }
        }
        return n;
    }
    template <typename C> static bool consume(const C*& p, std::string_view word) {
        auto at = p;
        for (char c : word) {
            if (*at++ != C(c)) {
                return false;
            }
        }
        p = at;
        return true;
    }
    template <typename C> void parse(const C*& p, Arguments& args) {
        while (*p && uint32_t(*p) < 128 && std::strchr("-+ #0", int(*p))) {
            flags.push_back(char(*p++));
        }
        width = number(p, args);
        if (width < 0) {
            flags += '-';
            width = -width;
        }
        if (*p == '.') {
            ++p;
            precision = number(p, args);
        }
        conversionType(p);
    }
    template <typename C> void conversionType(const C*& p) {
        for (auto modifier : {"I64", "I32", "hh", "ll", "l", "h", "L", "w", "z", "t", "j", "I"}) {
            if (consume(p, modifier)) {
                length = modifier;
                break;
            }
        }
        if (!*p || uint32_t(*p) > 127) {
            throw InvalidFormat{};
        }
        conversion = char(*p++);
    }
    bool wide(bool plain) const {
        if (length == "h" || length == "hh") {
            return false;
        }
        if (length == "l" || length == "w") {
            return true;
        }
        return conversion == 'S' || conversion == 'C' ? !plain : plain;
    }
    unsigned bits() const {
        if (length == "hh") {
            return 8;
        }
        if (length == "h") {
            return 16;
        }
        return length.empty() || length == "l" || length == "I32" ? 32 : 64;
    }
};
template <typename T> std::string numeric(const std::string& spec, T value) {
    std::array<char, 128> local{};
    int n = std::snprintf(local.data(), local.size(), spec.c_str(), value);
    if (n < 0 || size_t(n) > limit) {
        throw InvalidFormat{};
    }
    if (size_t(n) < local.size()) {
        return {local.data(), size_t(n)};
    }
    std::string out(n, '\0');
    std::snprintf(out.data(), out.size() + 1, spec.c_str(), value);
    return out;
}
std::string number(const Spec& spec, uint64_t raw) {
    auto op = spec.conversion;
    std::string fmt = "%" + spec.flags;
    if (spec.width) {
        fmt += std::to_string(spec.width);
    }
    if (spec.precision >= 0) {
        fmt += "." + std::to_string(spec.precision);
    }
    // Only numeric conversions validated here can reach the host variadic ABI.
    if (std::strchr("gGeEfFaA", op)) {
        return numeric(fmt + op, std::bit_cast<double>(raw));
    }
    if (op == 'p') {
        return numeric("%016llX", static_cast<unsigned long long>(raw));
    }
    unsigned shift = 64 - spec.bits();
    if (op == 'd' || op == 'i') {
        return numeric(fmt + "lld", static_cast<long long>(raw << shift) >> shift);
    }
    if (std::strchr("uoxX", op)) {
        return numeric(fmt + "ll" + op, static_cast<unsigned long long>(raw << shift) >> shift);
    }
    throw InvalidFormat{};
}
template <typename C> using Text = std::basic_string<C>;
template <typename C, typename T> Text<C> stringValue(const T* in, size_t count) {
    if (!in) {
        return {'(', 'n', 'u', 'l', 'l', ')'};
    }
    Text<C> result;
    for (size_t i = 0; i < count && in[i]; ++i) {
        if (i == limit) {
            throw InvalidFormat{};
        }
        using Unsigned = std::make_unsigned_t<T>;
        auto value = Unsigned(in[i]);
        result += value > std::numeric_limits<std::make_unsigned_t<C>>::max() ? C('?') : C(value);
    }
    return result;
}
template <typename C> Text<C> field(const Spec& spec, uint64_t value, bool plain) {
    if (!std::strchr("sScC", spec.conversion)) {
        auto text = number(spec, value);
        return {text.begin(), text.end()};
    }
    auto wide = spec.wide(plain);
    Text<C> text;
    if (spec.conversion == 'c' || spec.conversion == 'C') {
        text += wide ? C(value) : C(uint8_t(value));
    } else if (wide) {
        text = stringValue<C>(reinterpret_cast<const char16_t*>(value), size_t(spec.precision));
    } else {
        text = stringValue<C>(reinterpret_cast<const char*>(value), size_t(spec.precision));
    }
    if (size_t(spec.width) > text.size()) {
        auto at = spec.flags.contains('-') ? text.size() : 0;
        text.insert(at, spec.width - text.size(), ' ');
    }
    return text;
}
template <typename C> Text<C> format(const C* p, uint64_t options, Arguments args) {
    if (!p) {
        throw InvalidFormat{};
    }
    Text<C> result;
    while (*p) {
        if (result.size() > limit) {
            throw InvalidFormat{};
        }
        if (*p != '%') {
            result += *p++;
            continue;
        }
        ++p;
        if (*p == '%') {
            ++p;
            result += '%';
            continue;
        }
        Spec spec;
        spec.parse(p, args);
        result += field<C>(spec, args.next(), sizeof(C) == 2 && !(options & 4));
    }
    return result;
}
template <typename C> int deliver(C* dest, size_t size, uint64_t options, const Text<C>& text) {
    int len = int(text.size());
    if (!dest) {
        return size ? -1 : len;
    }
    if (!size) {
        return options & 2 ? len : -1;
    }
    if (text.size() >= size && (options & 3) == 1) {
        std::copy_n(text.data(), size, dest);
        return text.size() == size ? len : -1;
    }
    auto count = std::min(text.size(), size - 1);
    std::copy_n(text.data(), count, dest);
    dest[count] = 0;
    return (options & 2) || count == text.size() ? len : -1;
}
template <typename C>
int normal(uint64_t options, C* dest, size_t size, const C* fmt, uint64_t, const uint64_t* slots) {
    try {
        return deliver(dest, size, options, format(fmt, options, {slots}));
    } catch (...) {
        return -1;
    }
}
template <typename C>
int bounded(uint64_t options, C* dest, size_t size, size_t maximum, const C* fmt, uint64_t,
            const uint64_t* slots) {
    if (!dest || !size) {
        return -1;
    }
    try {
        auto text = format(fmt, options, {slots});
        auto n = std::min(text.size(), maximum == SIZE_MAX ? size - 1 : maximum);
        if (n >= size) {
            *dest = 0;
            return -1;
        }
        std::copy_n(text.data(), n, dest);
        dest[n] = 0;
        return n == text.size() ? int(n) : -1;
    } catch (...) {
        *dest = 0;
        return -1;
    }
}
template <typename C>
int secure(uint64_t options, C* dest, size_t size, const C* fmt, uint64_t locale,
           const uint64_t* slots) {
    return bounded(options, dest, size, SIZE_MAX - 1, fmt, locale, slots);
}
template <typename C> bool space(C c) {
    return uint32_t(c) < 128 && std::isspace(static_cast<int>(c));
}
template <typename C> struct Scanner {
    const C* input;
    size_t length;
    const C* fmt;
    Arguments args;
    uint64_t options;
    int assigned = 0;
    size_t pos = 0;
    bool end() const {
        return pos >= length || !input[pos];
    }
    void skip() {
        while (!end() && space(input[pos])) {
            ++pos;
        }
    }
    using View = std::basic_string_view<C>;
    View scanSet() {
        const auto* start = fmt;
        if (*fmt == '^') {
            ++fmt;
        }
        if (*fmt == ']') {
            ++fmt;
        }
        while (*fmt && *fmt != ']') {
            ++fmt;
        }
        if (!*fmt) {
            throw InvalidFormat{};
        }
        return {start, size_t(fmt++ - start)};
    }
    static bool matches(View set, C value) {
        bool invert = set.starts_with(C('^'));
        set.remove_prefix(invert);
        while (!set.empty()) {
            auto lo = set.front(), hi = lo;
            set.remove_prefix(1);
            if (set.size() >= 2 && set.front() == '-') {
                hi = set[1];
                set.remove_prefix(2);
            }
            if (value >= lo && value <= hi) {
                return !invert;
            }
        }
        return invert;
    }
    static bool includes(char code, View set, C c) {
        if (code == '[') {
            return matches(set, c);
        }
        return code == 'c' || code == 'C' || !space(c);
    }
    template <typename D> static void store(D* dest, View value, bool nul) {
        std::copy(value.begin(), value.end(), dest);
        if (nul) {
            dest[value.size()] = 0;
        }
    }
    bool text(const Spec& spec, uint64_t dest) {
        char code = spec.conversion;
        auto set = code == '[' ? scanSet() : View{};
        bool nul = code != 'c' && code != 'C';
        auto width = spec.width ? size_t(spec.width) : (nul ? limit : 1);
        size_t start = pos;
        while (pos - start < width && !end() && includes(code, set, input[pos])) {
            ++pos;
        }
        if (start == pos) {
            return false;
        }
        if (!dest) {
            return true;
        }
        View value(input + start, pos - start);
        if ((options & 1) && uint32_t(args.next()) < value.size() + nul) {
            return false;
        }
        if (spec.wide(sizeof(C) == 2 && (options & 2))) {
            store(reinterpret_cast<char16_t*>(dest), value, nul);
        } else {
            store(reinterpret_cast<char*>(dest), value, nul);
        }
        return true;
    }
    static int base(char code) {
        switch (code) {
        case 'p':
        case 'x':
        case 'X':
            return 16;
        case 'o':
            return 8;
        case 'i':
            return 0;
        default:
            return 10;
        }
    }
    std::string digits(size_t width) {
        std::string value;
        for (size_t i = 0; i < width && i < length - pos; ++i) {
            auto c = uint32_t(input[pos + i]);
            if (!c || c >= 128 || space(c)) {
                break;
            }
            value.push_back(char(c));
        }
        return value;
    }
    static void storeFloat(uint64_t dest, double value, bool narrow) {
        if (narrow) {
            guest_store(dest, 32, std::bit_cast<uint32_t>(float(value)));
        } else {
            guest_store(dest, 64, std::bit_cast<uint64_t>(value));
        }
    }
    bool numeric(const Spec& spec, uint64_t dest) {
        auto data = digits(spec.width ? spec.width : limit);
        char* end = nullptr;
        if (std::strchr("eEfFgGaA", spec.conversion)) {
            auto value = std::strtod(data.c_str(), &end);
            if (end != data.c_str() && dest) {
                storeFloat(dest, value, spec.length.empty());
            }
        } else {
            if (!std::strchr("oxXuidp", spec.conversion)) {
                return false;
            }
            auto value = std::strtoull(data.c_str(), &end, base(spec.conversion));
            if (end != data.c_str() && dest) {
                guest_store(dest, spec.conversion == 'p' ? 64 : spec.bits(), value);
            }
        }
        pos += end - data.c_str();
        return end != data.c_str();
    }
    bool field() {
        bool suppress = Spec::consume(fmt, "*");
        Spec spec;
        Arguments empty{};
        spec.width = Spec::number(fmt, empty);
        spec.conversionType(fmt);
        uint64_t dest = suppress ? 0 : args.next();
        if (!suppress && !dest) {
            return false;
        }
        if (spec.conversion == 'n') {
            if (dest) {
                guest_store(dest, spec.bits(), pos);
            }
            return true;
        }
        if (!std::strchr("cC[", spec.conversion)) {
            skip();
        }
        bool ok = std::strchr("cCsS[", spec.conversion) ? text(spec, dest) : numeric(spec, dest);
        if (ok && !suppress) {
            ++assigned;
        }
        return ok;
    }
    bool match(C c) {
        if (space(c)) {
            skip();
            return true;
        }
        if (c == '%' && *fmt != '%') {
            return field();
        }
        if (c == '%') {
            ++fmt;
        }
        if (end() || input[pos] != c) {
            return false;
        }
        ++pos;
        return true;
    }
    int scan() {
        while (*fmt) {
            if (!match(*fmt++)) {
                return !assigned && end() ? -1 : assigned;
            }
        }
        return assigned;
    }
};
template <typename C>
int scanInput(uint64_t options, const C* src, size_t length, const C* fmt, uint64_t,
              const uint64_t* slots) {
    if (!src || !fmt) {
        return -1;
    }
    try {
        return Scanner<C>{src, length, fmt, {slots}, options}.scan();
    } catch (...) {
        return -1;
    }
}
} // namespace
void bindFormatting(Host& host) {
    host.bind("__stdio_common_vsscanf", "iiiiii>w", scanInput<char>);
    host.bind("__stdio_common_vswscanf", "iiiiii>w", scanInput<char16_t>);
    host.bind("__stdio_common_vsprintf", "iiiiii>w", normal<char>);
    host.bind("__stdio_common_vswprintf", "iiiiii>w", normal<char16_t>);
    host.bind("__stdio_common_vsprintf_s", "iiiiii>w", secure<char>);
    host.bind("__stdio_common_vswprintf_s", "iiiiii>w", secure<char16_t>);
    host.bind("__stdio_common_vsnprintf_s", "iiiiiii>w", bounded<char>);
    host.bind("__stdio_common_vsnwprintf_s", "iiiiiii>w", bounded<char16_t>);
}
} // namespace martini::xbox
