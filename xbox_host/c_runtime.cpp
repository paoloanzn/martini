#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <strings.h>
#include <sys/time.h>

namespace martini::xbox {
thread_local int guestErrno;
namespace {
struct Compare {
    Host& host = ThreadEnvironment::currentHost();
    uint64_t callback, context;
    bool secure;
    int32_t operator()(const void* a, const void* b) const {
        uint64_t slots[] = {context, reinterpret_cast<uint64_t>(a), reinterpret_cast<uint64_t>(b)};
        auto value = host.invokeAddress(callback, std::span(slots).subspan(!secure));
        if (!value) {
            host.requestExit(0xc0000005);
            return 0;
        }
        return int32_t(value->r[0]);
    }
};
void sortRecords(uint8_t* data, size_t n, size_t width, Compare cmp) {
    if (!data || !width || n < 2 || n > SIZE_MAX / width) {
        return;
    }
    std::vector<uint8_t> copy(data, data + n * width);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    auto item = [&](size_t k) { return copy.data() + k * width; };
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t i, size_t j) { return cmp(item(i), item(j)) < 0; });
    for (size_t k = 0; k < n; ++k) {
        std::memcpy(data + k * width, item(order[k]), width);
    }
}
const void* searchRecords(const void* key, const uint8_t* data, size_t n, size_t width,
                          Compare cmp) {
    if (!data || !key || !width || n > SIZE_MAX / width) {
        return nullptr;
    }
    size_t lo = 0;
    while (lo < n) {
        auto mid = lo + (n - lo) / 2;
        auto* p = data + mid * width;
        auto order = cmp(key, p);
        if (!order) {
            return p;
        }
        if (order < 0) {
            n = mid;
        } else {
            lo = mid + 1;
        }
    }
    return nullptr;
}
void bindComparison(Host& host) {
    host.bind(
        "qsort", "iiii>v", +[](uint8_t* p, size_t n, size_t w, uint64_t fn) {
            sortRecords(p, n, w, {.callback = fn, .context = 0, .secure = false});
        });
    host.bind(
        "qsort_s", "iiiii>v", +[](uint8_t* p, size_t n, size_t w, uint64_t fn, uint64_t ctx) {
            sortRecords(p, n, w, {.callback = fn, .context = ctx, .secure = true});
        });
    host.bind(
        "bsearch", "iiiii>i",
        +[](const void* key, const uint8_t* p, size_t n, size_t w, uint64_t fn) {
            return searchRecords(key, p, n, w, {.callback = fn, .context = 0, .secure = false});
        });
    host.bind(
        "bsearch_s", "iiiiii>i",
        +[](const void* key, const uint8_t* p, size_t n, size_t w, uint64_t fn, uint64_t ctx) {
            return searchRecords(key, p, n, w, {.callback = fn, .context = ctx, .secure = true});
        });
}
} // namespace

namespace {

thread_local unsigned randomSeed = 1;
thread_local char* token;
std::atomic<int> newMode;
uint32_t randomNumber() {
    randomSeed = 214013U * randomSeed + 2531011U;
    return (randomSeed >> 16) & 32767;
}
int32_t parseLong(const char* text, char** end, int base) {
    errno = 0;
    auto value = strtoll(text, end, base);
    if (errno == ERANGE || value < INT32_MIN || value > INT32_MAX) {
        guestErrno = 34;
        return value < 0 ? INT32_MIN : INT32_MAX;
    }
    return static_cast<int32_t>(value);
}
uint32_t parseUnsigned(const char* text, char** end, int base) {
    while (std::strchr(" \r\n\v\f\t", *text) && *text) {
        ++text;
    }
    bool negative = *text == '-';
    if (negative) {
        ++text;
    }
    errno = 0;
    auto value = strtoull(text, end, base);
    if (errno == ERANGE || value > UINT32_MAX) {
        guestErrno = 34;
        return UINT32_MAX;
    }
    return negative ? -uint32_t(value) : uint32_t(value);
}
char* printInt(int x, char* dst, int base) {
    if (!dst || base < 2 || base > 36) {
        guestErrno = 22;
        return nullptr;
    }
    auto* out = dst;
    uint32_t value = x;
    if (base == 10 && x < 0) {
        *out++ = '-';
        value = 0U - value;
    }
    char digits[32];
    unsigned n = 0;
    do {
        digits[n++] = "0123456789abcdefghijklmnopqrstuvwxyz"[value % base];
        value /= base;
    } while (value);
    while (n) {
        *out++ = digits[--n];
    }
    *out = 0;
    return dst;
}
template <typename T> int16_t classification(const T* number) {
    switch (std::fpclassify(*number)) {
    case FP_NAN:
        return 2;
    case FP_INFINITE:
        return 1;
    case FP_ZERO:
        return 0;
    case FP_SUBNORMAL:
        return -2;
    default:
        return -1;
    }
}
void bindMath(Host& host) {
    host.bind("ceil", "d>d", static_cast<double (*)(double)>(::ceil));
    host.bind("cosh", "d>d", static_cast<double (*)(double)>(::cosh));
    host.bind("expm1", "d>d", static_cast<double (*)(double)>(::expm1));
    host.bind("floor", "d>d", static_cast<double (*)(double)>(::floor));
    host.bind("log1p", "d>d", static_cast<double (*)(double)>(::log1p));
    host.bind("sinh", "d>d", static_cast<double (*)(double)>(::sinh));
    host.bind("sqrt", "d>d", static_cast<double (*)(double)>(::sqrt));
    host.bind("sqrtf", "f>f", ::sqrtf);
    host.bind("frexp", "di>d", static_cast<double (*)(double, int*)>(::frexp));
    host.bind("ldexp", "dw>d", static_cast<double (*)(double, int)>(::ldexp));
    host.bind("_isnan", "d>w", +[](double x) { return int(std::isnan(x)); });
    auto sign = +[](double x) { return int(std::signbit(x) ? 0x8000 : 0); };
    host.bind("_dsign", "d>w", sign);
    host.bind("_ldsign", "d>w", sign);
    host.bind("acos", "d>d", static_cast<double (*)(double)>(::acos));
    host.bind("asin", "d>d", static_cast<double (*)(double)>(::asin));
    host.bind("atan", "d>d", static_cast<double (*)(double)>(::atan));
    host.bind("cos", "d>d", static_cast<double (*)(double)>(::cos));
    host.bind("exp", "d>d", static_cast<double (*)(double)>(::exp));
    host.bind("exp2", "d>d", static_cast<double (*)(double)>(::exp2));
    host.bind("log", "d>d", static_cast<double (*)(double)>(::log));
    host.bind("log2", "d>d", static_cast<double (*)(double)>(::log2));
    host.bind("sin", "d>d", static_cast<double (*)(double)>(::sin));
    host.bind("tan", "d>d", static_cast<double (*)(double)>(::tan));
    host.bind("acosf", "f>f", static_cast<float (*)(float)>(::acosf));
    host.bind("asinf", "f>f", static_cast<float (*)(float)>(::asinf));
    host.bind("atanf", "f>f", static_cast<float (*)(float)>(::atanf));
    host.bind("cbrtf", "f>f", static_cast<float (*)(float)>(::cbrtf));
    host.bind("ceilf", "f>f", static_cast<float (*)(float)>(::ceilf));
    host.bind("cosf", "f>f", static_cast<float (*)(float)>(::cosf));
    host.bind("erff", "f>f", static_cast<float (*)(float)>(::erff));
    host.bind("exp2f", "f>f", static_cast<float (*)(float)>(::exp2f));
    host.bind("expf", "f>f", static_cast<float (*)(float)>(::expf));
    host.bind("log10f", "f>f", static_cast<float (*)(float)>(::log10f));
    host.bind("log2f", "f>f", static_cast<float (*)(float)>(::log2f));
    host.bind("logf", "f>f", static_cast<float (*)(float)>(::logf));
    host.bind("sinf", "f>f", static_cast<float (*)(float)>(::sinf));
    host.bind("sinhf", "f>f", static_cast<float (*)(float)>(::sinhf));
    host.bind("tanf", "f>f", static_cast<float (*)(float)>(::tanf));
    host.bind("atan2", "dd>d", static_cast<double (*)(double, double)>(::atan2));
    host.bind("fmod", "dd>d", static_cast<double (*)(double, double)>(::fmod));
    host.bind("pow", "dd>d", static_cast<double (*)(double, double)>(::pow));
    host.bind("atan2f", "ff>f", static_cast<float (*)(float, float)>(::atan2f));
    host.bind("fmodf", "ff>f", static_cast<float (*)(float, float)>(::fmodf));
    host.bind("nextafterf", "ff>f", static_cast<float (*)(float, float)>(::nextafterf));
    host.bind("powf", "ff>f", static_cast<float (*)(float, float)>(::powf));
    host.bind("remainderf", "ff>f", static_cast<float (*)(float, float)>(::remainderf));
    host.bind("modf", "di>d", static_cast<double (*)(double, double*)>(::modf));
    host.bind("modff", "fi>f", static_cast<float (*)(float, float*)>(::modff));
    host.bind("nexttowardf", "fd>f", ::nexttowardf);
    host.bind("_dtest", "i>h", classification<double>);
    host.bind("_fdtest", "i>h", classification<float>);
    host.bind("_fdsign", "f>h", +[](float x) -> uint16_t { return std::signbit(x) ? 0x8000 : 0; });
    host.bind(
        "lroundf", "f>w", +[](float x) -> int32_t {
            auto value = std::lround(x);
            return value < INT32_MIN || value > INT32_MAX ? INT32_MIN : static_cast<int32_t>(value);
        });
}
void bindStrings(Host& host) {
    host.bind("strlen", "i>i", ::strlen);
    host.bind("memcpy", "iii>i", ::memcpy);
    host.bind("memmove", "iii>i", ::memmove);
    host.bind("memset", "iwi>i", ::memset);
    host.bind("memcmp", "iii>w", ::memcmp);
    host.bind("memchr", "iwi>i", +[](void* p, int c, size_t n) { return std::memchr(p, c, n); });
    host.bind("strchr", "iw>i", +[](char* p, int c) { return std::strchr(p, c); });
    host.bind("strrchr", "iw>i", +[](char* p, int c) { return std::strrchr(p, c); });
    host.bind("strstr", "ii>i", +[](char* p, const char* s) { return std::strstr(p, s); });
    host.bind("strpbrk", "ii>i", +[](char* p, const char* s) { return std::strpbrk(p, s); });
    host.bind("strtok", "ii>i", +[](char* p, const char* s) { return strtok_r(p, s, &token); });
    host.bind("strtok_s", "iii>i", ::strtok_r);
    host.bind("strcmp", "ii>w", ::strcmp);
    host.bind("strncmp", "iii>w", ::strncmp);
    host.bind("strcspn", "ii>i", ::strcspn);
    host.bind("_stricmp", "ii>w", ::strcasecmp);
    host.bind("_strnicmp", "iii>w", ::strncasecmp);
    host.bind("strcat", "ii>i", ::strcat);
    host.bind("strncat", "iii>i", ::strncat);
    host.bind("strcpy", "ii>i", ::strcpy);
    host.bind("strncpy", "iii>i", ::strncpy);
}
void bindConversions(Host& host) {
    host.bind("_itoa", "wiw>i", printInt);
    host.bind("_strtoi64", "iiw>i", ::strtoll);
    host.bind("_strtoui64", "iiw>i", ::strtoull);
    host.bind("atof", "i>d", ::atof);
    host.bind("atoi", "i>w", +[](const char* s) { return parseLong(s, nullptr, 10); });
    host.bind("atoll", "i>i", ::atoll);
    host.bind("strtof", "ii>f", ::strtof);
    host.bind("strtod", "ii>d", ::strtod);
    host.bind("strtol", "iiw>w", parseLong);
    host.bind("strtoul", "iiw>w", parseUnsigned);
    host.bind("strtoll", "iiw>i", ::strtoll);
    host.bind("strtoull", "iiw>i", ::strtoull);
}
struct Calendar {
    int sec, min, hour, day, month, year, weekday, yearday, dst;
};
Calendar guestDate(const tm& t) {
    return {t.tm_sec,  t.tm_min,  t.tm_hour, t.tm_mday, t.tm_mon,
            t.tm_year, t.tm_wday, t.tm_yday, t.tm_isdst};
}
tm nativeDate(const Calendar& c) {
    return {c.sec, c.min, c.hour, c.day, c.month, c.year, c.weekday, c.yearday, c.dst, 0, nullptr};
}
template <bool local> int calendar(Calendar* out, const int64_t* value) {
    if (!value || !out) {
        return guestErrno = 22;
    }
    tm fields{};
    time_t seconds = *value;
    if (seconds < 0 || !(local ? localtime_r(&seconds, &fields) : gmtime_r(&seconds, &fields))) {
        std::memset(out, -1, sizeof(Calendar));
        return guestErrno = 22;
    }
    *out = guestDate(fields);
    return 0;
}
template <bool local> int64_t timestamp(Calendar* date) {
    if (!date) {
        guestErrno = 22;
        return -1;
    }
    auto fields = nativeDate(*date);
    auto seconds = local ? mktime(&fields) : timegm(&fields);
    if (seconds < 0) {
        guestErrno = 22;
        return -1;
    }
    *date = guestDate(fields);
    return seconds;
}
void bindClock(Host& host) {
    host.bind(
        "_time64", "i>i", +[](int64_t* out) {
            auto now = std::time(nullptr);
            if (out) {
                *out = now;
            }
            return now;
        });
    host.bind("_difftime64", "ii>d", +[](int64_t a, int64_t b) { return std::difftime(a, b); });
    host.bind("_gmtime64_s", "ii>w", calendar<false>);
    host.bind("_localtime64_s", "ii>w", calendar<true>);
    host.bind(
        "_gmtime64", "i>i", +[](const int64_t* value) -> Calendar* {
            thread_local Calendar t;
            return calendar<false>(&t, value) ? nullptr : &t;
        });
    host.bind("_mkgmtime64", "i>i", timestamp<false>);
    host.bind("_mktime64", "i>i", timestamp<true>);
}
} // namespace
void bindCRuntime(Host& host) {
    bindClock(host);
    host.bind(
        "rand_s", "i>w", +[](uint32_t* value) {
            if (!value) {
                return guestErrno = 22;
            }
            *value = arc4random();
            return 0;
        });
    bindMath(host);
    bindStrings(host);
    bindConversions(host);
    bindComparison(host);
    host.bind("malloc", "i>i", ::malloc);
    host.bind("calloc", "ii>i", ::calloc);
    host.bind("free", "i>v", ::free);
    host.bind("realloc", "ii>i", ::realloc);
    host.bind("_set_new_mode", "w>w", +[](int value) { return newMode.exchange(value); });
    host.bind("_errno", ">i", +[]() { return &guestErrno; });
    host.bind(
        "_get_errno", "i>w", +[](int* dst) {
            if (!dst) {
                return 22;
            }
            *dst = guestErrno;
            return 0;
        });
    host.bind(
        "_set_errno", "w>w", +[](int n) {
            guestErrno = n;
            return 0;
        });
    host.bind("rand", ">w", randomNumber);
    host.bind("srand", "w>v", +[](unsigned seed) { randomSeed = seed; });
}
} // namespace martini::xbox
