#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cwctype>

namespace martini::xbox {
namespace {
using Wide = char16_t;
using Text = std::u16string;
using View = std::u16string_view;
using Narrow = std::string;
int error(uint32_t code) {
    ThreadEnvironment::setError(code);
    return 0;
}
bool singleByte(unsigned page) {
    return page == 1252 || page == 28591;
}
struct BadCharacter {};
constexpr char32_t replacement = 0xfffd;
char32_t invalid(bool strict) {
    if (strict) {
        throw BadCharacter{};
    }
    return replacement;
}
std::pair<unsigned, unsigned> continuationRange(unsigned lead) {
    unsigned lo = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
    unsigned hi = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
    return {lo, hi};
}
// UTF-8 maximal subpart: leave an invalid continuation for the next iteration.
char32_t decode(std::string_view& bytes, bool strict) {
    unsigned lead = uint8_t(bytes.front());
    bytes.remove_prefix(1);
    if (lead < 128) {
        return lead;
    }
    if (lead < 0xc2 || lead > 0xf4) {
        return invalid(strict);
    }
    unsigned count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    unsigned scalar = lead & (0x3f >> count);
    auto [lo, hi] = continuationRange(lead);
    while (count--) {
        unsigned b = bytes.empty() ? 0 : uint8_t(bytes.front());
        if (b < lo || b > hi) {
            return invalid(strict);
        }
        bytes.remove_prefix(1);
        scalar = scalar * 64 + (b & 63);
        lo = 128;
        hi = 191;
    }
    return scalar;
}
char32_t decode(View& units, bool strict) {
    unsigned c = units.front();
    units.remove_prefix(1);
    if (c < 0xd800 || c > 0xdfff) {
        return c;
    }
    if (c >= 0xdc00 || units.empty() || (units.front() & 0xfc00) != 0xdc00) {
        return invalid(strict);
    }
    unsigned low = units.front() - 0xdc00;
    units.remove_prefix(1);
    return 0x10000 + ((c - 0xd800) << 10) + low;
}
Text widen(std::string_view bytes, unsigned page, bool strict) {
    if (singleByte(page)) {
        Text text;
        for (unsigned char c : bytes) {
            text.push_back(c);
        }
        return text;
    }
    Text text;
    while (!bytes.empty()) {
        auto c = decode(bytes, strict);
        if (c < 0x10000) {
            text.push_back(Wide(c));
            continue;
        }
        c -= 0x10000;
        text.push_back(Wide(0xd800 + (c >> 10)));
        text.push_back(Wide(0xdc00 + (c & 1023)));
    }
    return text;
}
void encode(Narrow& bytes, char32_t c) {
    if (c < 128) {
        bytes.push_back(char(c));
        return;
    }
    if (c >= 0x10000) {
        bytes.push_back(char(0xf0 | (c >> 18)));
        bytes.push_back(char(0x80 | ((c >> 12) & 63)));
    } else if (c >= 0x800) {
        bytes.push_back(char(0xe0 | (c >> 12)));
    }
    if (c >= 0x800) {
        bytes.push_back(char(0x80 | ((c >> 6) & 63)));
    } else {
        bytes.push_back(char(0xc0 | (c >> 6)));
    }
    bytes.push_back(char(0x80 | (c & 63)));
}
Narrow narrow(View units, unsigned page, bool strict, char fallback = '?',
              int* replaced = nullptr) {
    Narrow bytes;
    if (replaced) {
        *replaced = 0;
    }
    while (!units.empty()) {
        auto c = decode(units, strict);
        if (!singleByte(page)) {
            encode(bytes, c);
            continue;
        }
        if (c <= 255) {
            bytes.push_back(char(c));
            continue;
        }
        if (replaced) {
            *replaced = 1;
        }
        bytes.push_back(fallback);
    }
    return bytes;
}
template <typename To, typename From, typename Convert>
int convert(const From* src, int length, To* out, int capacity, Convert translate) {
    if (!src || capacity < 0 || (!out && capacity)) {
        return error(87);
    }
    try {
        size_t count = length < 0 ? std::char_traits<From>::length(src) + 1 : size_t(length);
        auto buffer = translate(std::basic_string_view<From>{src, count});
        if (buffer.size() > INT_MAX) {
            return error(122);
        }
        if (capacity) {
            if (size_t(capacity) < buffer.size()) {
                return error(122);
            }
            std::copy(buffer.begin(), buffer.end(), out);
        }
        return int(buffer.size());
    } catch (const BadCharacter&) {
        return error(1113);
    } catch (...) {
        return error(8);
    }
}
int toWide(unsigned page, unsigned flags, const char* src, int length, Wide* out, int capacity) {
    return convert(src, length, out, capacity,
                   [&](auto bytes) { return widen(bytes, page, flags & 8); });
}
int toNarrow(unsigned page, unsigned flags, const Wide* src, int length, char* out, int capacity,
             const char* fallback, int* used) {
    return convert(src, length, out, capacity, [&](auto units) {
        return narrow(units, page, flags & 128, fallback ? *fallback : '?', used);
    });
}
template <class Char> size_t bounded(const Char* text, size_t limit) {
    size_t i = 0;
    while (i < limit && text[i]) {
        ++i;
    }
    return i;
}
template <class Char, bool append>
int copy(Char* dest, size_t capacity, const Char* src, size_t limit) {
    if (!dest || !capacity) {
        return 22;
    }
    size_t start = append ? bounded(dest, capacity) : 0;
    if (start == capacity || (!src && limit)) {
        *dest = 0;
        return 22;
    }
    size_t avail = capacity - start, n = bounded(src, std::min(avail, limit));
    if (n == avail && limit != SIZE_MAX) {
        *dest = 0;
        return 34;
    }
    auto count = std::min(n, avail - 1);
    if (count) {
        std::copy_n(src, count, dest + start);
    }
    dest[start + count] = 0;
    return n == avail ? 80 : 0;
}
template <class Char> int copyAll(Char* dest, size_t capacity, const Char* src) {
    return copy<Char, false>(dest, capacity, src, SIZE_MAX - 1);
}
template <class Char> int appendAll(Char* dest, size_t capacity, const Char* src) {
    return copy<Char, true>(dest, capacity, src, SIZE_MAX - 1);
}
int compare(const Wide* a, const Wide* b, size_t count, bool fold) {
    for (size_t i = 0; i < count; i++) {
        int x = a[i], y = b[i];
        if (fold) {
            x = std::towlower(x);
            y = std::towlower(y);
        }
        if (x != y || !x) {
            return x - y;
        }
    }
    return 0;
}
Wide* wideCopy(Wide* out, const Wide* src, size_t n) {
    auto length = bounded(src, n);
    std::copy_n(src, length, out);
    std::fill_n(out + length, n - length, 0);
    return out;
}
Wide* duplicate(const Wide* src) {
    if (!src) {
        return nullptr;
    }
    auto n = View(src).size() + 1;
    auto* dest = static_cast<Wide*>(std::malloc(n * 2));
    if (dest) {
        std::copy_n(src, n, dest);
    }
    return dest;
}
Wide* split(Wide* text, const Wide* delim, Wide** state) {
    if (!state || !delim) {
        return nullptr;
    }
    auto* p = text ? text : *state;
    if (!p) {
        return nullptr;
    }
    View sep(delim);
    while (*p && sep.contains(*p)) {
        ++p;
    }
    auto* start = p;
    while (*p && !sep.contains(*p)) {
        ++p;
    }
    if (*p) {
        *p++ = 0;
    }
    *state = p;
    return *start ? start : nullptr;
}
uint64_t number(const Wide* text, const Wide** end, int base) {
    Narrow bytes;
    for (auto p = text; *p && *p < 128; ++p) {
        bytes.push_back(char(*p));
    }
    char* tail = nullptr;
    auto result = std::strtoull(bytes.c_str(), &tail, base);
    if (end) {
        *end = text + (tail - bytes.data());
    }
    return result;
}
void debugWide(const Wide* text) {
    if (text) {
        std::fputs(narrow(text, 65001, false).c_str(), stderr);
    }
}
void debugNarrow(const char* text) {
    if (text) {
        std::fputs(text, stderr);
    }
}
// The guest CRT starts in the invariant C locale. Do not mutate the host
// process locale, which would also change unrelated UI and telemetry output.
std::recursive_mutex localeLock;
const char* localeName(int category, const char* name) {
    if (category < 0 || category > 5) {
        return nullptr;
    }
    std::string_view value = name ? name : "";
    return value.empty() || value == "C" || value == "POSIX" ? "C" : nullptr;
}
struct Conventions {
    const char* text[10] = {".", "", "", "", "", "", "", "", "", ""};
    uint8_t digits[8] = {127, 127, 127, 127, 127, 127, 127, 127};
    const Wide* wide[8] = {u".", u"", u"", u"", u"", u"", u"", u""};
};
static_assert(sizeof(Conventions) == 152);
constexpr uint16_t classBits(unsigned i) {
    if (i >= 'A' && i <= 'Z') {
        return i <= 'F' ? 0x181 : 0x101;
    }
    if (i >= 'a' && i <= 'z') {
        return i <= 'f' ? 0x182 : 0x102;
    }
    if (i >= '0' && i <= '9') {
        return 0x84;
    }
    if (i == ' ') {
        return 0x48;
    }
    if (i >= 9 && i <= 13) {
        return 0x28;
    }
    return (i < 32 || i == 127) ? 32 : 16;
}
const uint16_t* characterClasses() {
    static constexpr auto table = []() {
        std::array<uint16_t, 257> items{};
        for (int i = 0; i < 128; ++i) {
            items[i + 1] = classBits(i);
        }
        return items;
    }();
    return table.data() + 1;
}
int threadLocale(int mode) {
    static thread_local int current = 2;
    if (mode < 0 || mode > 2) {
        return -1;
    }
    int previous = current;
    if (mode) {
        current = mode;
    }
    return previous;
}
int localeText(View value, Wide* out, int capacity) {
    int required = int(value.size() + 1);
    if (!capacity) {
        return required;
    }
    if (!out || capacity < 0) {
        return error(87);
    }
    if (capacity < required) {
        return error(122);
    }
    *std::copy(value.begin(), value.end(), out) = 0;
    return required;
}
int localeInfo(const Wide*, uint32_t kind, Wide* out, int size) {
    switch (kind & ~0x20000000u) {
    case 0x0e:
        return localeText(u".", out, size);
    case 0x0f:
        return localeText(u",", out, size);
    case 0x10:
        return localeText(u"3;0", out, size);
    case 0x5c:
    case 0x59:
        return localeText(u"en-US", out, size);
    case 2:
    case 4:
        return localeText(u"English (United States)", out, size);
    default:
        return error(1004);
    }
}
// HSTRING_HEADER is caller storage for a non-owning reference. Duplicating
// such a string creates a heap-backed copy before its source can disappear.
struct RuntimeString {
    uint32_t reference, length, refs, reserved;
    const Wide* data;
    static View view(const RuntimeString* str) {
        return str ? View(str->data, str->length) : View(u"");
    }
    static uint32_t create(const Wide* src, uint32_t n, RuntimeString** out) {
        if (!out) {
            return 0x80070057;
        }
        *out = nullptr;
        if (!n) {
            return 0;
        }
        if (!src) {
            return 0x80004003;
        }
        auto bytes = sizeof(RuntimeString) + (size_t(n) + 1) * sizeof(Wide);
        auto* p = static_cast<RuntimeString*>(std::malloc(bytes));
        if (!p) {
            return 0x8007000e;
        }
        auto* text = reinterpret_cast<Wide*>(p + 1);
        std::copy_n(src, n, text);
        text[n] = 0;
        *p = {0, n, 1, 0, text};
        *out = p;
        return 0;
    }
    static uint32_t borrow(const Wide* src, uint32_t n, RuntimeString* header,
                           RuntimeString** out) {
        if (!out || !header) {
            return 0x80070057;
        }
        *out = nullptr;
        if (!src && n) {
            return 0x80004003;
        }
        if (src && src[n]) {
            return 0x80000017;
        }
        if (n) {
            *header = {1, n, 0, 0, src};
            *out = header;
        }
        return 0;
    }
    static uint32_t duplicate(RuntimeString* str, RuntimeString** out) {
        if (!out) {
            return 0x80070057;
        }
        if (str && str->reference) {
            return create(str->data, str->length, out);
        }
        if (str) {
            std::atomic_ref(str->refs).fetch_add(1, std::memory_order_relaxed);
        }
        *out = str;
        return 0;
    }
    static uint32_t release(RuntimeString* str) {
        if (str && !str->reference && std::atomic_ref(str->refs).fetch_sub(1) == 1) {
            std::free(str);
        }
        return 0;
    }
};
static_assert(sizeof(RuntimeString) == 24);
void bindRuntimeStrings(Host& host) {
    using H = RuntimeString;
    host.bind("WindowsCreateString", "iwi>w", H::create);
    host.bind("WindowsCreateStringReference", "iwii>w", H::borrow);
    host.bind("WindowsDuplicateString", "ii>w", H::duplicate);
    host.bind("WindowsDeleteString", "i>w", H::release);
    host.bind("WindowsGetStringLen", "i>w", +[](H* s) { return uint32_t(H::view(s).size()); });
    host.bind("WindowsIsStringEmpty", "i>w", +[](H* s) { return uint32_t(H::view(s).empty()); });
    host.bind(
        "WindowsGetStringRawBuffer", "ii>i", +[](H* s, uint32_t* n) {
            auto v = H::view(s);
            if (n) {
                *n = v.size();
            }
            return v.data();
        });
    host.bind(
        "WindowsStringHasEmbeddedNull", "ii>w", +[](H* s, uint32_t* out) {
            if (!out) {
                return 0x80070057u;
            }
            *out = H::view(s).contains(Wide(0));
            return 0u;
        });
    host.bind(
        "WindowsCompareStringOrdinal", "iii>w", +[](H* a, H* b, int32_t* out) {
            if (!out) {
                return 0x80070057u;
            }
            auto r = H::view(a).compare(H::view(b));
            *out = (r > 0) - (r < 0);
            return 0u;
        });
}
View textUnits(const Wide* src, int length) {
    return length < 0 ? View(src) : View(src, size_t(length));
}
uint32_t compareText(const Wide*, uint32_t flags, const Wide* a, int aLen, const Wide* b, int bLen,
                     uint64_t, uint64_t, uint64_t) {
    if (!a || !b) {
        return error(87);
    }
    auto x = textUnits(a, aLen), y = textUnits(b, bLen);
    auto unit = [flags](Wide ch) { return flags & 0x11 ? Wide(std::towlower(ch)) : ch; };
    auto cmp = std::ranges::lexicographical_compare(x, y, {}, unit, unit);
    if (cmp) {
        return 1;
    }
    return std::ranges::lexicographical_compare(y, x, {}, unit, unit) ? 3 : 2;
}
uint16_t characterType(Wide c) {
    if (c < 128) {
        return c == '\t' ? 0x68 : classBits(c);
    }
    if (c >= 0xd800 && c <= 0xdfff) {
        return 32;
    }
    uint16_t bits = 0;
    if (std::iswupper(c)) {
        bits |= 1;
    }
    if (std::iswlower(c)) {
        bits |= 2;
    }
    if (std::iswspace(c)) {
        bits |= 8;
    }
    if (std::iswcntrl(c)) {
        bits |= 32;
    }
    if (std::iswalpha(c)) {
        bits |= 256;
    }
    return bits;
}
uint32_t stringType(uint32_t type, const Wide* src, int n, uint16_t* out) {
    if (type != 1 || !src || !out) {
        return error(87);
    }
    std::ranges::transform(textUnits(src, n), out, characterType);
    return 1;
}
uint32_t mapText(const Wide*, uint32_t flags, const Wide* src, int n, Wide* out, int size, uint64_t,
                 uint64_t, uint64_t) {
    if (!src || !n || size < 0) {
        return error(87);
    }
    Text text(textUnits(src, n));
    for (auto& c : text) {
        if (flags & 256) {
            c = Wide(std::towlower(c));
        } else if (flags & 512) {
            c = Wide(std::towupper(c));
        }
    }
    if (n < 0) {
        text.push_back(0);
    }
    if (!size) {
        return uint32_t(text.size());
    }
    if (!out) {
        return error(87);
    }
    if (size_t(size) < text.size()) {
        return error(122);
    }
    std::ranges::copy(text, out);
    return uint32_t(text.size());
}
void bindMapping(Host& host) {
    host.bind("CompareStringEx", "iwiwiwiii>w", compareText);
    host.bind("GetStringTypeW", "wiwi>w", stringType);
    host.bind(
        "GetStringTypeExW", "wwiwi>w",
        +[](uint32_t, uint32_t kind, const Wide* src, int len, uint16_t* out) {
            return stringType(kind, src, len, out);
        });
    host.bind("LCMapStringEx", "iwiwiwiii>w", mapText);
    host.bind(
        "GetCPInfo", "wi>w", +[](uint32_t page, uint8_t* info) {
            if (!info) {
                return error(87);
            }
            std::memset(info, 0, 18);
            info[0] = page == 65001 ? 4 : 1;
            info[4] = '?';
            return 1;
        });
    host.bind("GetUserDefaultUILanguage", ">h", +[] { return uint16_t(0x409); });
    host.bind(
        "lstrcmpW", "ii>w",
        +[](const Wide* x, const Wide* y) { return compare(x, y, SIZE_MAX, false); });
    host.bind(
        "lstrcmpiW", "ii>w",
        +[](const Wide* x, const Wide* y) { return compare(x, y, SIZE_MAX, true); });
    host.bind(
        "lstrlenW", "i>w",
        +[](const Wide* text) { return text ? uint32_t(View(text).size()) : 0u; });
}
void bindLocale(Host& host) {
    host.bind(
        "GetUserDefaultGeoName", "iw>w",
        +[](Wide* dest, int n) { return localeText(u"US", dest, n); });
    host.bind(
        "GetUserDefaultLocaleName", "iw>w",
        +[](Wide* dest, int n) { return localeText(u"en-US", dest, n); });
    host.bind(
        "LocaleNameToLCID", "iw>w", +[](const Wide* name, uint32_t) {
            if (!name || !compare(name, u"en-US", SIZE_MAX, true)) {
                return 0x409;
            }
            return error(87);
        });
    host.bind("GetLocaleInfoEx", "iwiw>w", localeInfo);
    host.bind("_lock_locales", ">v", +[] { localeLock.lock(); });
    host.bind("_unlock_locales", ">v", +[] { localeLock.unlock(); });
    host.bind("_configthreadlocale", "w>w", threadLocale);
    host.bind("setlocale", "wi>i", localeName);
    host.bind(
        "localeconv", ">i", +[] {
            static const Conventions conv;
            return &conv;
        });
    host.bind(
        "___lc_locale_name_func", ">i", +[] {
            static const Wide* names[] = {u"", u"", u"", u"", u"", u""};
            return names;
        });
    host.bind("___lc_codepage_func", ">w", +[] { return 0u; });
    host.bind("___lc_collate_cp_func", ">w", +[] { return 0u; });
    host.bind("___mb_cur_max_func", ">w", +[] { return 1; });
    host.bind("__pctype_func", ">i", characterClasses);
    host.bind("__pwctype_func", ">i", characterClasses);
    host.bind(
        "wcscoll", "ii>w",
        +[](const Wide* a, const Wide* b) { return compare(a, b, SIZE_MAX, false); });
    host.bind(
        "_wcsicoll", "ii>w",
        +[](const Wide* a, const Wide* b) { return compare(a, b, SIZE_MAX, true); });
}
Wide* automationString(const Wide* src, uint32_t n) {
    if (n > (UINT32_MAX - 6) / 2) {
        return nullptr;
    }
    auto* raw = static_cast<uint32_t*>(std::calloc(size_t(n) + 3, 2));
    if (!raw) {
        return nullptr;
    }
    *raw = n * 2;
    auto* text = reinterpret_cast<Wide*>(raw + 1);
    if (src) {
        std::copy_n(src, n, text);
    }
    return text;
}
void releaseAutomationString(Wide* data) {
    if (data) {
        std::free(reinterpret_cast<uint32_t*>(data) - 1);
    }
}
void classifications(Host& host) {
    host.bind("isalpha", "w>w", ::isalpha);
    host.bind("isdigit", "w>w", ::isdigit);
    host.bind("isalnum", "w>w", ::isalnum);
    host.bind("isspace", "w>w", ::isspace);
    host.bind("islower", "w>w", ::islower);
    host.bind("isupper", "w>w", ::isupper);
    host.bind("isxdigit", "w>w", ::isxdigit);
    host.bind("iswalnum", "h>w", ::iswalnum);
    host.bind("iswdigit", "h>w", ::iswdigit);
    host.bind("iswspace", "h>w", ::iswspace);
    host.bind("iswxdigit", "h>w", ::iswxdigit);
    host.bind("toupper", "w>w", ::toupper);
    host.bind("tolower", "w>w", ::tolower);
}
} // namespace
void bindText(Host& host) {
    bindRuntimeStrings(host);
    host.bind("SysAllocStringLen", "iw>i", automationString);
    host.bind("SysFreeString", "i>v", releaseAutomationString);
    bindLocale(host);
    bindMapping(host);
    classifications(host);
    host.bind("MultiByteToWideChar", "wwiwiw>w", toWide);
    host.bind("WideCharToMultiByte", "wwiwiwii>w", toNarrow);
    host.bind("OutputDebugStringA", "i>v", debugNarrow);
    host.bind("OutputDebugStringW", "i>v", debugWide);
    host.bind("strcpy_s", "iii>w", copyAll<char>);
    host.bind("strcat_s", "iii>w", appendAll<char>);
    host.bind("strncpy_s", "iiii>w", copy<char, false>);
    host.bind("strncat_s", "iiii>w", copy<char, true>);
    host.bind("__strncnt", "ii>i", bounded<char>);
    host.bind("wcscpy_s", "iii>w", copyAll<Wide>);
    host.bind("wcscat_s", "iii>w", appendAll<Wide>);
    host.bind("wcsncpy_s", "iiii>w", copy<Wide, false>);
    host.bind("wcsncat_s", "iiii>w", copy<Wide, true>);
    host.bind("wcslen", "i>i", +[](const Wide* s) { return View(s).size(); });
    host.bind("wcsnlen", "ii>i", bounded<Wide>);
    host.bind("wcsncpy", "iii>i", wideCopy);
    host.bind("_wcsdup", "i>i", duplicate);
    host.bind(
        "wcscmp", "ii>w",
        +[](const Wide* a, const Wide* b) { return compare(a, b, SIZE_MAX, false); });
    host.bind(
        "wcsncmp", "iii>w",
        +[](const Wide* a, const Wide* b, size_t n) { return compare(a, b, n, false); });
    host.bind(
        "_wcsnicmp", "iii>w",
        +[](const Wide* a, const Wide* b, size_t n) { return compare(a, b, n, true); });
    host.bind("wcstok_s", "iii>i", split);
    host.bind("wcstoull", "iiw>i", number);
    host.bind("_wtoi", "i>w", +[](const Wide* s) { return int32_t(number(s, nullptr, 10)); });
    host.bind("strspn", "ii>i", ::strspn);
}
} // namespace martini::xbox
