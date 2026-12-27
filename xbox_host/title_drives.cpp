#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <copyfile.h>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <xlocale.h>

namespace martini::xbox {
extern thread_local int guestErrno;
// Darwin and the UCRT only agree on a subset of filesystem errno values.
int crtFileError(int code) {
    switch (code) {
    case ENOENT:
    case EEXIST:
    case EINVAL:
    case ENOTDIR:
    case EISDIR:
    case EMFILE:
    case ENOSPC:
    case EROFS:
    case EPIPE:
    case ESPIPE:
        return code;
    case EAGAIN:
        return 11;
    case ENAMETOOLONG:
        return 38;
    case ENOSYS:
        return 40;
    case ENOTEMPTY:
        return 41;
    default:
        return EACCES;
    }
}
namespace {
using Path = std::filesystem::path;
constexpr auto invalid = UINT64_MAX;
constexpr uint64_t fileBase = 0x50000000;
constexpr int directory = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
uint32_t error(uint32_t code) {
    ThreadEnvironment::setError(code);
    return 0;
}
constexpr std::optional<uint32_t> windowsError(int code) {
    switch (code) {
    case ENOENT:
        return 2;
    case EMFILE:
    case ENFILE:
        return 4;
    case EACCES:
    case EPERM:
        return 5;
    case EBADF:
        return 6;
    case ENOMEM:
        return 8;
    case EXDEV:
        return 17;
    case EEXIST:
        return 80;
    case EINVAL:
        return 87;
    case ENOSPC:
        return 112;
    case ENOTEMPTY:
        return 145;
    default:
        return {};
    }
}
static_assert(windowsError(ENOENT) == 2 && windowsError(EMFILE) == 4 && windowsError(ENFILE) == 4 &&
              windowsError(EACCES) == 5 && windowsError(EPERM) == 5 && windowsError(EBADF) == 6 &&
              windowsError(ENOMEM) == 8 && windowsError(EXDEV) == 17 &&
              windowsError(EEXIST) == 80 && windowsError(EINVAL) == 87 &&
              windowsError(ENOSPC) == 112 && windowsError(ENOTEMPTY) == 145 && !windowsError(EIO));
uint32_t failure() {
    return error(windowsError(errno).value_or(5));
}
struct Descriptor {
    explicit Descriptor(int value) : fd(value) {}
    Descriptor(Descriptor&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    Descriptor& operator=(Descriptor&& other) noexcept {
        std::swap(fd, other.fd);
        return *this;
    }
    Descriptor(const Descriptor&) = delete;
    int fd;
    ~Descriptor() {
        if (fd >= 0) {
            close(fd);
        }
    }
};
struct Drive {
    Descriptor root;
    bool writable;
    Path location;
};
struct Parent {
    Descriptor folder;
    std::string leaf;
    bool writable, root;
};
struct File {
    Descriptor data;
    bool writable, append;
    std::mutex lock;
    int64_t position = 0;
    File(int fd, uint32_t access)
        : data(fd), writable(access & 0x50000006), append((access & 0x50000006) == 4) {}
};
std::string utf8(const char16_t* path) {
    if (!path) {
        return {};
    }
    try {
        return Path(path).string();
    } catch (const std::exception&) {
        return {};
    }
}
std::string utf8(const char* path) {
    return path ? path : "";
}
struct Parsed {
    char letter = 'G';
    std::vector<std::string> components;
};
void append(Parsed& parsed, const Path& path) {
    for (const auto& segment : path) {
        if (segment == "/" || segment == "." || segment.empty()) {
            continue;
        }
        if (segment != "..") {
            parsed.components.push_back(segment.string());
        } else if (!parsed.components.empty()) {
            parsed.components.pop_back();
        }
    }
}
std::string windowsPath(const Parsed& parsed) {
    std::string path{parsed.letter, ':', '\\'};
    for (const auto& name : parsed.components) {
        if (path.back() != '\\') {
            path += '\\';
        }
        path += name;
    }
    return path;
}
template <class C> std::basic_string<C> units(const std::string& value) {
    if constexpr (std::is_same_v<C, char>) {
        return value;
    } else {
        return Path(value).u16string();
    }
}
std::string caseMatch(int parent, const std::string& component) {
    struct stat status{};
    if (!fstatat(parent, component.c_str(), &status, AT_SYMLINK_NOFOLLOW) || errno != ENOENT) {
        return component;
    }
    Descriptor copy(openat(parent, ".", directory));
    if (auto* entries = fdopendir(copy.fd)) {
        copy.fd = -1;
        std::unique_ptr<DIR, decltype(&closedir)> owner(entries, closedir);
        while (auto* next = readdir(entries)) {
            if (!strcasecmp(next->d_name, component.c_str())) {
                return next->d_name;
            }
        }
    }
    return component;
}
uint64_t ticks(timespec value) {
    return 116444736000000000ULL + uint64_t(value.tv_sec) * 10000000 + value.tv_nsec / 100;
}
struct AttributeData {
    uint32_t attributes;
    std::array<uint32_t, 2> created, accessed, written;
    uint32_t high, low;
};
static_assert(sizeof(AttributeData) == 36);
std::array<uint32_t, 2> timeWords(timespec value) {
    auto t = ticks(value);
    return {uint32_t(t), uint32_t(t >> 32)};
}
AttributeData describe(const struct stat& st, bool readonly) {
    uint32_t attributes = S_ISDIR(st.st_mode) ? 16 : 0;
    if (readonly || !(st.st_mode & S_IWUSR)) {
        attributes |= 1;
    }
    uint64_t size = S_ISDIR(st.st_mode) ? 0 : st.st_size;
    return {attributes ? attributes : 128, timeWords(st.st_birthtimespec),
            timeWords(st.st_atimespec),    timeWords(st.st_mtimespec),
            uint32_t(size >> 32),          uint32_t(size)};
}
struct Overlapped {
    uint64_t status, bytes, offset, event;
};
} // namespace
class TitleDrives {
    friend class Host;
    std::map<char, Drive> mounts_;
    std::mutex lock_;
    uint64_t next_ = fileBase;
    std::map<uint64_t, std::shared_ptr<File>> files_;
    struct ReadTotals {
        uint64_t calls = 0, bytes = 0;
    };
    std::mutex traceLock_;
    std::map<std::string, ReadTotals> reads_;
    static bool traceEnabled() {
        auto value = std::getenv("MARTINI_TRACE_FILES");
        if (!value) {
            value = std::getenv("BAREMETAL_TRACE_FILES");
        }
        return value && std::string_view(value) == "1";
    }
    const bool trace_ = traceEnabled();
    // Keep host directory names out of diagnostics, even for an absolute module path.
    static std::string traceName(std::string_view path) {
        std::string name(path.substr(path.find_last_of("/\\") + 1));
        std::ranges::replace_if(name, [](unsigned char ch) { return ch < 32; }, '?');
        return name;
    }
    void traceRead(int fd, uint32_t count) {
        char path[PATH_MAX]{};
        if (fcntl(fd, F_GETPATH, path) < 0) {
            return;
        }
        std::scoped_lock guard(traceLock_);
        auto& totals = reads_[path];
        totals.bytes += count;
        if (std::has_single_bit(++totals.calls)) {
            std::fprintf(stderr, "ReadFile: reads=%llu bytes=%llu file=%s\n", totals.calls,
                         totals.bytes, traceName(path).c_str());
        }
    }
    int openGuest(std::string path, int mode, bool* existed) {
        if (!trace_) {
            return descriptor(std::move(path), mode, existed);
        }
        auto leaf = traceName(path);
        int fd = descriptor(std::move(path), mode, existed);
        int saved = errno;
        std::fprintf(stderr, "%s: open=%d flags=0x%x errno=%d file=%s\n",
                     existed ? "CreateFile" : "CRT", fd >= 0, unsigned(mode), fd < 0 ? saved : 0,
                     leaf.c_str());
        errno = saved;
        return fd;
    }
    static TitleDrives& current() {
        return *ThreadEnvironment::currentHost().drives_;
    }
    std::shared_ptr<File> lookup(uint64_t id) {
        std::scoped_lock guard(lock_);
        auto it = files_.find(id);
        if (it == files_.end()) {
            error(6);
            return {};
        }
        return it->second;
    }
    Parsed working_;
    std::optional<Parsed> mounted(const Path& path) const {
        const Drive* best = nullptr;
        Parsed result;
        for (auto& [letter, drive] : mounts_) {
            if (best && best->location.native().size() >= drive.location.native().size()) {
                continue;
            }
            auto match = std::mismatch(drive.location.begin(), drive.location.end(), path.begin(),
                                       path.end());
            if (match.first == drive.location.end()) {
                result.letter = letter;
                best = &drive;
            }
        }
        if (!best) {
            return {};
        }
        append(result, path.lexically_relative(best->location));
        return result;
    }
    std::optional<Parsed> parse(std::string path) {
        std::ranges::replace(path, '\\', '/');
        if (path.starts_with("//?/")) {
            path.erase(0, 4);
        }
        if (path.empty() || path.starts_with("//")) {
            return {};
        }
        Parsed parsed;
        if (path.size() >= 2 && path[1] == ':') {
            parsed.letter = char(std::toupper(uint8_t(path[0])));
            path.erase(0, 2);
        } else if (path.starts_with('/')) {
            // Host-format names are usable only inside a mounted drive. Never open
            // an absolute path directly, even when it came from a module name.
            if (auto match = mounted(Path(path).lexically_normal())) {
                return match;
            }
        } else {
            std::scoped_lock guard(lock_);
            parsed = working_;
        }
        if (path.contains(':') || !mounts_.contains(parsed.letter)) {
            return {};
        }
        append(parsed, path);
        return parsed;
    }
    template <class C> static uint32_t fullPath(const C* name, uint32_t size, C* out, C** part) {
        if (!name || !*name || (!out && size)) {
            return error(87);
        }
        auto& self = current();
        auto parsed = self.parse(utf8(name));
        if (!parsed) {
            return error(3);
        }
        // A more specific mount wins when roots are nested. The leaf need not exist.
        auto host = self.mounts_.at(parsed->letter).location;
        for (auto& component : parsed->components) {
            host /= component;
        }
        auto result = units<C>(windowsPath(self.mounted(host).value_or(*parsed)));
        if (size <= result.size()) {
            return result.size() + 1;
        }
        std::copy_n(result.c_str(), result.size() + 1, out);
        if (part) {
            auto pos = result.rfind('\\') + 1;
            auto* leaf = pos == result.size() ? nullptr : out + pos;
            std::memcpy(part, &leaf, sizeof(leaf));
        }
        return result.size();
    }
    // Walk directory descriptors so a link in any path component cannot lead
    // out of the selected root. Mounts are fixed before guest startup.
    std::optional<Parent> resolve(std::string path, bool writing, bool pattern = false) {
        auto parts = parse(std::move(path));
        if (!parts) {
            errno = ENOENT;
            error(3);
            return {};
        }
        auto& root = mounts_.at(parts->letter);
        if (writing && (!root.writable || parts->components.empty())) {
            errno = EACCES;
            error(5);
            return {};
        }
        Descriptor here(openat(root.root.fd, ".", directory));
        if (here.fd < 0) {
            failure();
            return {};
        }
        auto& names = parts->components;
        for (size_t i = 1; i < names.size(); ++i) {
            auto name = caseMatch(here.fd, names[i - 1]);
            here = Descriptor(openat(here.fd, name.c_str(), directory));
            if (here.fd < 0) {
                error(3);
                return {};
            }
        }
        auto leaf = names.empty() ? "." : names.back();
        if (!pattern) {
            leaf = caseMatch(here.fd, leaf);
        }
        return Parent{std::move(here), std::move(leaf), root.writable, names.size() <= 1};
    }
    static int flags(uint32_t access, unsigned mode) {
        bool reading = access & 0x90000001, writing = access & 0x50000006;
        int flags = writing ? (reading ? O_RDWR : O_WRONLY) : O_RDONLY;
        switch (mode) {
        case 1:
            return flags | O_CREAT | O_EXCL;
        case 2:
            // The host needs write permission to truncate, not the returned guest handle.
            return (writing ? flags : O_RDWR) | O_TRUNC | O_CREAT;
        case 3:
            return flags;
        case 4:
            return flags | O_CREAT;
        case 5:
            return (access & 0x50000000) ? flags | O_TRUNC : -1;
        default:
            return -1;
        }
    }
    static bool validate(int fd, int mode, bool writing) {
        struct stat st{};
        if (fstat(fd, &st)) {
            return false;
        }
        if (!writing) {
            return S_ISREG(st.st_mode) || S_ISDIR(st.st_mode);
        }
        if (!S_ISREG(st.st_mode) || st.st_nlink != 1) {
            return false;
        }
        return !(mode & O_TRUNC) || ftruncate(fd, 0) == 0;
    }
    int descriptor(std::string path, int mode, bool* existed) {
        bool writing = mode & (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC);
        // OPEN_ALWAYS with read-only access may reopen an installed file, but
        // must never create a file on the read-only package drive.
        auto where = resolve(std::move(path), writing && mode != (O_RDONLY | O_CREAT));
        if (!where) {
            return -1;
        }
        if (!where->writable) {
            mode &= ~O_CREAT;
            writing = false;
        }
        return openLeaf(*where, mode, writing, existed);
    }
    static int openLeaf(const Parent& where, int mode, bool writing, bool* existed) {
        int dir = where.folder.fd;
        auto name = where.leaf.c_str();
        struct stat st{};
        bool found = !fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW);
        if (existed) {
            *existed = found;
        }
        if (found && !(S_ISREG(st.st_mode) || S_ISDIR(st.st_mode))) {
            errno = EACCES;
            error(5);
            return -1;
        }
        if (found && writing && st.st_nlink != 1) {
            errno = EACCES;
            error(5);
            return -1;
        }
        auto fd = openat(dir, name, (mode & ~O_TRUNC) | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (fd >= 0 && !validate(fd, mode, writing)) {
            close(fd);
            errno = EACCES;
            error(5);
            return -1;
        }
        if (fd < 0) {
            failure();
        }
        return fd;
    }
    static uint64_t create(std::string path, uint32_t access, uint32_t how) {
        int mode = flags(access, how);
        if (mode < 0) {
            error(87);
            return invalid;
        }
        auto& self = current();
        bool found = false;
        int fd = self.openGuest(std::move(path), mode, &found);
        if (fd < 0) {
            return invalid;
        }
        ThreadEnvironment::setError(found && (how == 2 || how == 4) ? 183 : 0);
        std::scoped_lock guard(self.lock_);
        auto handle = self.next_++;
        self.files_.emplace(handle, std::make_shared<File>(fd, access));
        return handle;
    }
    static uint64_t wide(const char16_t* name, uint32_t access, uint32_t, uint64_t, uint32_t how,
                         uint32_t, uint64_t) {
        return create(utf8(name), access, how);
    }
    static uint64_t ascii(const char* name, uint32_t access, uint32_t, uint64_t, uint32_t how,
                          uint32_t, uint64_t) {
        return create(utf8(name), access, how);
    }
    static uint32_t size(uint64_t id, uint64_t* out) {
        auto item = current().lookup(id);
        if (!item || !out) {
            return 0;
        }
        struct stat st{};
        if (fstat(item->data.fd, &st)) {
            return failure();
        }
        *out = st.st_size;
        return 1;
    }
    static uint32_t times(uint64_t id, void* creation, void* access, void* write) {
        auto item = current().lookup(id);
        if (!item) {
            return 0;
        }
        struct stat st{};
        if (fstat(item->data.fd, &st)) {
            return failure();
        }
        auto set = [](void* target, timespec ts) {
            if (target) {
                auto words = timeWords(ts);
                std::memcpy(target, words.data(), 8);
            }
        };
        set(creation, st.st_birthtimespec);
        set(access, st.st_atimespec);
        set(write, st.st_mtimespec);
        return 1;
    }
    static uint32_t seek(uint64_t id, int64_t delta, uint64_t* out, uint32_t origin) {
        auto item = current().lookup(id);
        if (!item) {
            return 0;
        }
        if (origin > 2) {
            return error(87);
        }
        std::scoped_lock guard(item->lock);
        struct stat st{};
        if (origin == SEEK_END && fstat(item->data.fd, &st)) {
            return failure();
        }
        auto base = origin == SEEK_CUR ? item->position : st.st_size;
        int64_t pos;
        if (__builtin_add_overflow(base, delta, &pos) || pos < 0) {
            return error(87);
        }
        item->position = pos;
        if (out) {
            *out = pos;
        }
        return 1;
    }
    static uint32_t seekWords(uint64_t id, int32_t low, uint32_t* high, uint32_t origin) {
        int64_t delta = high ? int64_t((uint64_t(*high) << 32) | uint32_t(low)) : low;
        uint64_t position = 0;
        if (!seek(id, delta, &position, origin)) {
            return UINT32_MAX;
        }
        if (high) {
            *high = position >> 32;
        }
        ThreadEnvironment::setError(0);
        return position;
    }
    static uint32_t sizeWords(uint64_t id, uint32_t* high) {
        uint64_t length = 0;
        if (!size(id, &length)) {
            return UINT32_MAX;
        }
        if (high) {
            *high = length >> 32;
        }
        ThreadEnvironment::setError(0);
        return length;
    }
    struct ByHandle {
        uint32_t attributes;
        std::array<uint32_t, 2> created, accessed, written;
        uint32_t volume, high, low, links, indexHigh, indexLow;
    };
    static_assert(sizeof(ByHandle) == 52);
    static uint32_t information(uint64_t id, ByHandle* out) {
        if (!out) {
            return error(87);
        }
        auto item = current().lookup(id);
        if (!item) {
            return 0;
        }
        struct stat st{};
        if (fstat(item->data.fd, &st)) {
            return failure();
        }
        auto data = describe(st, false);
        *out = {data.attributes,
                data.created,
                data.accessed,
                data.written,
                1,
                data.high,
                data.low,
                uint32_t(st.st_nlink),
                uint32_t(st.st_ino >> 32),
                uint32_t(st.st_ino)};
        return 1;
    }
    static uint32_t space(uint64_t, uint64_t* availableBytes, uint64_t* total,
                          uint64_t* freeBytes) {
        constexpr uint64_t capacity = 1ULL << 40;
        if (availableBytes) {
            *availableBytes = capacity / 2;
        }
        if (total) {
            *total = capacity;
        }
        if (freeBytes) {
            *freeBytes = capacity / 2;
        }
        return 1;
    }
    static uint32_t clusters(uint64_t, uint32_t* sectors, uint32_t* bytes, uint32_t* left,
                             uint32_t* total) {
        if (sectors) {
            *sectors = 8;
        }
        if (bytes) {
            *bytes = 4096;
        }
        if (left) {
            *left = 16 << 20;
        }
        if (total) {
            *total = 32 << 20;
        }
        return 1;
    }
    static constexpr uint64_t endOfFile = 0xc0000011;
    static uint32_t overlappedResult(uint64_t, const Overlapped* request, uint32_t* count,
                                     uint32_t) {
        if (!request) {
            return error(87);
        }
        if (count) {
            *count = request->bytes;
        }
        return request->status == endOfFile ? error(38) : 1;
    }
    static ssize_t perform(int fd, void* data, uint32_t count, uint64_t offset, bool writing) {
        auto* bytes = static_cast<uint8_t*>(data);
        uint32_t done = 0;
        while (done < count) {
            if (offset > INT64_MAX - uint64_t(done)) {
                return -1;
            }
            // Darwin limits a single transfer to INT_MAX bytes.
            auto length = std::min(count - done, uint32_t(INT_MAX));
            auto n = writing ? pwrite(fd, bytes + done, length, offset + done)
                             : pread(fd, bytes + done, length, offset + done);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return n < 0 || writing ? -1 : ssize_t(done);
            }
            done += n;
        }
        return done;
    }
    static uint32_t complete(Overlapped& request, uint32_t n, bool eof) {
        auto event = request.event & ~1ULL;
        request.bytes = n;
        request.status = eof ? endOfFile : 0;
        if (event) {
            ThreadEnvironment::currentHost().signalFileEvent(event);
        }
        return eof ? error(38) : 1;
    }
    static ssize_t transferAt(File& file, void* data, uint32_t count, Overlapped* request,
                              bool writing) {
        // An OVERLAPPED selects its own position regardless of the open flags.
        // Append-only writes serialize the size lookup with the write.
        std::unique_lock lock(file.lock, std::defer_lock);
        bool append = writing && file.append;
        if (!request || append) {
            lock.lock();
        }
        uint64_t offset = request ? request->offset : file.position;
        if (append) {
            struct stat st{};
            if (fstat(file.data.fd, &st)) {
                return -1;
            }
            offset = st.st_size;
        }
        auto n = perform(file.data.fd, data, count, offset, writing);
        if (!request && n >= 0) {
            file.position = offset + n;
        }
        return n;
    }
    template <bool writing>
    static uint32_t transfer(uint64_t id, void* data, uint32_t count, uint32_t* done,
                             Overlapped* request) {
        if (writing && done) {
            *done = 0;
        }
        auto item = current().lookup(id);
        if (!item) {
            return 0;
        }
        if (writing && !item->writable) {
            return error(5);
        }
        if (!data && count) {
            return error(87);
        }
        if (!writing && current().trace_) {
            current().traceRead(item->data.fd, count);
        }
        auto n = transferAt(*item, data, count, request, writing);
        if (n < 0) {
            return error(5);
        }
        if (done) {
            *done = n;
        }
        return request ? complete(*request, n, !writing && count && !n) : 1;
    }
    static uint32_t truncateFile(uint64_t id) {
        auto item = current().lookup(id);
        if (!item) {
            return 0;
        }
        std::scoped_lock guard(item->lock);
        int fd = item->data.fd;
        if (!item->writable || item->append) {
            return error(5);
        }
        return ftruncate(fd, item->position) ? failure() : 1;
    }
    static uint32_t flush(uint64_t id) {
        auto item = current().lookup(id);
        if (!item) {
            return 0;
        }
        return fsync(item->data.fd) ? failure() : 1;
    }
    static uint32_t attributes(std::string path, AttributeData* data = nullptr) {
        auto where = current().resolve(std::move(path), false);
        if (!where) {
            return UINT32_MAX;
        }
        struct stat st{};
        if (fstatat(where->folder.fd, where->leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
            failure();
            return UINT32_MAX;
        }
        if (S_ISLNK(st.st_mode)) {
            error(5);
            return UINT32_MAX;
        }
        auto result = describe(st, !where->writable);
        if (data) {
            *data = result;
        }
        return result.attributes;
    }
    static uint32_t extended(const char16_t* name, uint32_t level, AttributeData* data) {
        if (level || !data) {
            return error(87);
        }
        return attributes(utf8(name), data) != UINT32_MAX;
    }
    template <int op, class C = char16_t> static int modify(const C* name) {
        auto where = current().resolve(utf8(name), true);
        if (!where) {
            return 0;
        }
        auto fd = where->folder.fd;
        auto leaf = where->leaf.c_str();
        if constexpr (op == 1) {
            if (mkdirat(fd, leaf, 0700) == 0) {
                return 1;
            }
            return errno == EEXIST ? error(183) : failure();
        }
        return unlinkat(fd, leaf, op == 2 ? AT_REMOVEDIR : 0) ? failure() : 1;
    }
    static int renameExclusive(const Parent& src, const Parent& dst, bool allowCaseChange) {
        auto from = src.leaf.c_str();
        auto to = dst.leaf.c_str();
        if (!renameatx_np(src.folder.fd, from, dst.folder.fd, to, RENAME_EXCL)) {
            return 0;
        }
        auto reason = errno;
        if (reason != ENOTSUP && !(allowCaseChange && reason == EEXIST)) {
            return -1;
        }
        // Some volumes lack RENAME_EXCL. A dangling destination symlink still
        // counts as a collision, and only Win32 allows case-only renames.
        struct stat target{}, source{};
        if (!fstatat(dst.folder.fd, to, &target, AT_SYMLINK_NOFOLLOW)) {
            if (!allowCaseChange || target.st_nlink != 1 ||
                fstatat(src.folder.fd, from, &source, AT_SYMLINK_NOFOLLOW) ||
                source.st_dev != target.st_dev || source.st_ino != target.st_ino) {
                errno = EEXIST;
                return -1;
            }
        } else if (errno != ENOENT) {
            return -1;
        }
        return renameat(src.folder.fd, from, dst.folder.fd, to);
    }
    template <class C, bool win32 = true>
    static int move(const C* existing, const C* dest, uint32_t options) {
        auto src = current().resolve(utf8(existing), true);
        auto dst = current().resolve(utf8(dest), true);
        if (!src || !dst) {
            return 0;
        }
        int result = (options & 1) ? renameat(src->folder.fd, src->leaf.c_str(), dst->folder.fd,
                                              dst->leaf.c_str())
                                   : renameExclusive(*src, *dst, win32);
        if (result && errno == EEXIST) {
            return error(183);
        }
        return result ? failure() : 1;
    }

    struct Match {
        AttributeData data;
        uint32_t reserved[2]{};
        char16_t name[260]{}, shortName[14]{};
    };
    static_assert(sizeof(Match) == 592);
    struct Mask {
        std::u32string tokens;
        bool exact;
        explicit Mask(const std::string& spec, bool sensitive)
            : tokens(Path(spec).u32string()), exact(sensitive) {
            bool noExtension = tokens.ends_with('.');
            tokens.erase(tokens.find_last_not_of(U". ") + 1);
            for (size_t i = 0; i < tokens.size(); ++i) {
                auto& c = tokens[i];
                if (c == '.' && (tokens[i + 1] == '*' || tokens[i + 1] == '?')) {
                    c = '"';
                } else if (c == '?') {
                    c = '>';
                } else {
                    c = fold(c);
                }
            }
            if (noExtension && tokens.ends_with('*')) {
                tokens.back() = '<';
            }
        }
        char32_t fold(char32_t c) const {
            if (exact) {
                return c;
            }
            if (c < 128) {
                return c >= 'A' && c <= 'Z' ? c + 32 : c;
            }
            static locale_t utf = newlocale(LC_CTYPE_MASK, "en_US.UTF-8", nullptr);
            return utf ? towlower_l(c, utf) : c;
        }
        // Evaluate suffixes from right to left so repeated stars cannot trigger
        // exponential backtracking. DOS_STAR ('<') stops just after the last dot.
        static void star(std::u32string_view name, bool dos, std::vector<uint8_t>& suffix) {
            auto dot = dos ? name.rfind('.') : name.npos;
            bool afterDot = dot != name.npos && suffix[dot + 1];
            for (size_t i = name.size(); i-- > 0;) {
                suffix[i] |= i == dot ? afterDot : suffix[i + 1];
            }
        }
        static bool single(char32_t token, char32_t c, bool last, bool here, bool next) {
            if (token == '>') {
                // DOS_QM skips a dot until the end of a trailing run of '?'.
                return c == '.' && !last ? here : next;
            }
            return (token == '"' ? c == '.' : token == c) && next;
        }
        bool matches(std::u32string name) const {
            if (tokens == U"*" || tokens == U"*\"*") {
                return true;
            }
            if (name == U"..") {
                name.resize(1);
            }
            for (auto& c : name) {
                c = fold(c);
            }
            std::vector<uint8_t> suffix(name.size() + 1);
            suffix.back() = 1;
            for (size_t i = tokens.size(); i-- > 0;) {
                auto token = tokens[i];
                if (token == '*' || token == '<') {
                    star(name, token == '<', suffix);
                    continue;
                }
                for (size_t j = 0; j < name.size(); ++j) {
                    suffix[j] =
                        single(token, name[j], i + 1 == tokens.size(), suffix[j], suffix[j + 1]);
                }
                suffix.back() &= token == '>' || token == '"';
            }
            return suffix.front();
        }
    };
    struct Entry {
        std::string name;
        AttributeData data;
    };
    struct Search {
        std::vector<Entry> entries;
        size_t next = 1;
        void candidate(int fd, const Parent& parent, const Mask& mask, const char* name,
                       bool dirs) {
            try {
                if (!mask.matches(Path(name).u32string())) {
                    return;
                }
            } catch (const std::exception&) {
                return;
            }
            struct stat st{};
            // Never disclose a parent outside the drive through the '..' record.
            auto leaf = parent.root && !strcmp(name, "..") ? "." : name;
            if (fstatat(fd, leaf, &st, AT_SYMLINK_NOFOLLOW)) {
                return;
            }
            if (!S_ISDIR(st.st_mode) && (dirs || !S_ISREG(st.st_mode))) {
                return;
            }
            entries.push_back({name, describe(st, !parent.writable)});
        }
        void collect(const Parent& parent, DIR* folder, bool dirs, bool exact) {
            Mask mask(parent.leaf, exact);
            auto fd = dirfd(folder);
            if (fd < 0) {
                return;
            }
            if (!dirs) {
                candidate(fd, parent, mask, ".", false);
                candidate(fd, parent, mask, "..", false);
            }
            while (auto* item = readdir(folder)) {
                auto* name = item->d_name;
                if (strcmp(name, ".") && strcmp(name, "..")) {
                    candidate(fd, parent, mask, name, dirs);
                }
            }
        }
    };
    std::map<uint64_t, Search> scans_;
    std::optional<Search> scan(std::string spec, bool dirs, bool exact) {
        auto path = resolve(std::move(spec), false, true);
        if (!path) {
            return {};
        }
        std::unique_ptr<DIR, decltype(&closedir)> folder(fdopendir(path->folder.fd), closedir);
        if (!folder) {
            failure();
            return {};
        }
        path->folder.fd = -1;
        Search lookup;
        try {
            lookup.collect(*path, folder.get(), dirs, exact);
        } catch (const std::exception&) {
            error(87);
            return {};
        }
        if (lookup.entries.empty()) {
            error(2);
            return {};
        }
        return lookup;
    }
    static void fillMatch(const Entry& entry, Match* out) {
        Match record{entry.data};
        auto name = units<char16_t>(entry.name);
        auto count = std::min(name.size(), std::size(record.name) - 1);
        std::copy_n(name.data(), count, record.name);
        std::memcpy(out, &record, sizeof(record));
    }
    static uint64_t findEx(const char16_t* name, uint32_t level, Match* out, uint32_t mode,
                           uint64_t filter, uint32_t flags) {
        if (!out || !name || level > 1 || mode > 1 || filter || (flags & ~7u)) {
            error(87);
            return invalid;
        }
        auto& self = current();
        auto lookup = self.scan(utf8(name), mode == 1, flags & 1);
        if (!lookup) {
            return invalid;
        }
        fillMatch(lookup->entries.front(), out);
        std::scoped_lock lock(self.lock_);
        auto id = self.next_++;
        self.scans_.emplace(id, std::move(*lookup));
        return id;
    }
    static uint32_t findNext(uint64_t id, Match* out) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto it = self.scans_.find(id);
        if (it == self.scans_.end()) {
            return error(6);
        }
        if (!out) {
            return error(87);
        }
        auto& search = it->second;
        if (search.next == search.entries.size()) {
            return error(18);
        }
        fillMatch(search.entries[search.next++], out);
        return 1;
    }
    static void bindSearch(Host& host) {
        host.bind(
            "FindFirstFileW", "ii>i",
            +[](const char16_t* name, Match* out) { return findEx(name, 0, out, 0, 0, 0); });
        host.bind("FindFirstFileExW", "iwiwiw>i", findEx);
        host.bind("FindNextFileW", "ii>w", findNext);
        host.bind(
            "FindClose", "i>w", +[](uint64_t id) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                return self.scans_.erase(id) ? 1u : error(6);
            });
    }

    std::map<uint64_t, Search> crtScans_;
    static uint64_t seconds(std::array<uint32_t, 2> time) {
        uint64_t ticks = time[0] | (uint64_t(time[1]) << 32);
        constexpr uint64_t epoch = 116444736000000000ULL;
        return ticks > epoch ? (ticks - epoch) / 10000000 : 0;
    }
    template <class C, bool large> static void fillCrt(const Entry& entry, uint8_t* out) {
        auto& m = entry.data;
        uint64_t size = (uint64_t(m.high) << 32) | m.low;
        if (!large && m.high) {
            size = UINT32_MAX;
        }
        // Both layouts use 64-bit time_t, but the name immediately follows
        // the size field, at byte 36 or 40 depending on its width.
        uint64_t header[] = {m.attributes & 17u, seconds(m.created), seconds(m.accessed),
                             seconds(m.written), size};
        constexpr size_t offset = large ? 40 : 36;
        std::memcpy(out, header, offset);
        auto name = units<C>(entry.name);
        name.resize(std::min<size_t>(259, name.size()));
        std::memcpy(out + offset, name.c_str(), (name.size() + 1) * sizeof(C));
    }
    template <class C, bool large> static int64_t firstCrt(const C* spec, uint8_t* out) {
        if (!spec || !out) {
            return crtError(EINVAL);
        }
        auto& self = current();
        auto search = self.scan(utf8(spec), false, false);
        if (!search) {
            return crtError(ENOENT);
        }
        fillCrt<C, large>(search->entries.front(), out);
        std::scoped_lock lock(self.lock_);
        auto id = self.next_++;
        self.crtScans_.emplace(id, std::move(*search));
        return id;
    }
    template <class C, bool large> static int nextCrt(uint64_t id, uint8_t* out) {
        auto& self = current();
        std::scoped_lock lock(self.lock_);
        auto it = self.crtScans_.find(id);
        if (!out || it == self.crtScans_.end()) {
            return crtError(EINVAL);
        }
        auto& search = it->second;
        if (search.next == search.entries.size()) {
            return crtError(ENOENT);
        }
        fillCrt<C, large>(search.entries[search.next++], out);
        return 0;
    }
    static void bindCrtSearch(Host& host) {
        host.bind("_findfirst64", "ii>i", firstCrt<char, true>);
        host.bind("_findfirst64i32", "ii>i", firstCrt<char, false>);
        host.bind("_wfindfirst64", "ii>i", firstCrt<char16_t, true>);
        host.bind("_wfindfirst64i32", "ii>i", firstCrt<char16_t, false>);
        host.bind("_findnext64", "ii>w", nextCrt<char, true>);
        host.bind("_findnext64i32", "ii>w", nextCrt<char, false>);
        host.bind("_wfindnext64", "ii>w", nextCrt<char16_t, true>);
        host.bind("_wfindnext64i32", "ii>w", nextCrt<char16_t, false>);
        host.bind(
            "_findclose", "i>w", +[](uint64_t id) {
                auto& self = current();
                std::scoped_lock lock(self.lock_);
                return self.crtScans_.erase(id) ? 0 : crtError(ENOENT);
            });
    }
    struct Stat64 {
        uint32_t drive;
        uint16_t ino, mode;
        uint16_t links, uid, gid, pad;
        uint32_t source, padding;
        int64_t size, accessed, modified, created;
    };
    static_assert(sizeof(Stat64) == 56);
    static int crtError(int code) {
        guestErrno = code;
        return -1;
    }
    static uint16_t modeBits(const struct stat& st, const std::string& path) {
        bool folder = S_ISDIR(st.st_mode);
        auto extension = Path(path).extension().string();
        for (auto& c : extension) {
            c = std::tolower(uint8_t(c));
        }
        bool executable = folder || extension == ".exe" || extension == ".cmd" ||
                          extension == ".bat" || extension == ".com";
        return (folder ? 0x4000 : 0x8000) | 0400 | (st.st_mode & 0200) | (executable ? 0100 : 0);
    }
    static void packStat(const struct stat& st, const std::string& path, uint8_t* result,
                         bool large) {
        uint32_t drive = path.size() > 1 && path[1] == ':' && std::isalpha(uint8_t(path[0]))
                             ? std::toupper(uint8_t(path[0])) - 'A'
                             : 2;
        auto bytes = S_ISDIR(st.st_mode) ? 0 : st.st_size;
        Stat64 data{drive,
                    0,
                    modeBits(st, path),
                    1,
                    0,
                    0,
                    0,
                    drive,
                    0,
                    bytes,
                    std::max<int64_t>(0, st.st_atime),
                    std::max<int64_t>(0, st.st_mtime),
                    std::max<int64_t>(0, st.st_birthtimespec.tv_sec)};
        if (large) {
            std::memcpy(result, &data, sizeof(data));
            return;
        }
        // _stat64i32 puts a signed size in the padding before the 64-bit size,
        // then the same three 64-bit timestamps eight bytes earlier.
        data.padding = std::min<int64_t>(bytes, INT32_MAX);
        std::memcpy(result, &data, 24);
        std::memcpy(result + 24,
                    reinterpret_cast<const uint8_t*>(&data) + offsetof(Stat64, accessed), 24);
    }
    template <class C, bool large> static int metadata(const C* name, uint8_t* result) {
        if (!result) {
            return crtError(EINVAL);
        }
        auto path = utf8(name);
        auto where = current().resolve(path, false);
        if (!where) {
            return crtError(ENOENT);
        }
        struct stat st{};
        if (fstatat(where->folder.fd, where->leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW)) {
            return crtError(crtFileError(errno));
        }
        if (!S_ISDIR(st.st_mode) && !S_ISREG(st.st_mode)) {
            return crtError(EACCES);
        }
        packStat(st, path, result, large);
        return 0;
    }
    template <class C, bool secure> static int accessPath(const C* name, int mode) {
        auto value = attributes(utf8(name));
        if (value == UINT32_MAX) {
            guestErrno = ENOENT;
        } else if ((mode & 2) && (value & 1)) {
            guestErrno = EACCES;
        } else {
            return 0;
        }
        return secure ? guestErrno : -1;
    }
    template <class C> static int permissions(const C* name, int mode) {
        auto where = current().resolve(utf8(name), true);
        if (!where) {
            return crtError(ENOENT);
        }
        Descriptor file(openLeaf(*where, O_RDONLY, false, nullptr));
        struct stat st{};
        if (file.fd < 0 || fstat(file.fd, &st)) {
            return crtError(crtFileError(errno));
        }
        if (!S_ISDIR(st.st_mode) && st.st_nlink != 1) {
            return crtError(EACCES);
        }
        // Never add group/other access or propagate set-id bits from the host.
        auto bits = st.st_mode & 0777;
        bits = mode & 0200 ? bits | S_IWUSR : bits & ~0222;
        return crtResult(!fchmod(file.fd, bits));
    }
    static int crtResult(int ok) {
        if (ok) {
            return 0;
        }
        return crtError(crtFileError(errno));
    }
    template <int op, class C> static int changePath(const C* name) {
        errno = 0;
        return crtResult(modify<op>(name));
    }
    template <class C> static int renamePath(const C* from, const C* to) {
        errno = 0;
        return crtResult(move<C, false>(from, to, 0));
    }
    template <class C> static int setDirectory(const C* name) {
        auto& self = current();
        auto parsed = self.parse(utf8(name));
        if (!parsed) {
            return crtError(ENOENT);
        }
        auto where = self.resolve(windowsPath(*parsed), false);
        if (!where) {
            return crtError(ENOENT);
        }
        Descriptor folder(openat(where->folder.fd, where->leaf.c_str(), directory));
        if (folder.fd < 0) {
            return crtError(crtFileError(errno));
        }
        // Guest chdir must not redirect the launcher's relative paths.
        std::scoped_lock guard(self.lock_);
        self.working_ = std::move(*parsed);
        return 0;
    }
    static std::string workingPath() {
        auto& self = current();
        std::scoped_lock guard(self.lock_);
        return windowsPath(self.working_);
    }
    template <class C>
    static C* pathBuffer(C* out, size_t capacity, const std::basic_string<C>& value) {
        if (!out) {
            auto size = std::max(capacity, value.size() + 1);
            out = static_cast<C*>(std::malloc(size * sizeof(C)));
            if (!out) {
                guestErrno = ENOMEM;
                return nullptr;
            }
        } else if (capacity <= value.size()) {
            if (capacity) {
                *out = 0;
            }
            guestErrno = ERANGE;
            return nullptr;
        }
        std::copy_n(value.c_str(), value.size() + 1, out);
        return out;
    }
    template <class C> static C* getDirectory(C* out, int size) {
        if (out && size <= 0) {
            guestErrno = EINVAL;
            return nullptr;
        }
        return pathBuffer(out, std::max(size, 0), units<C>(workingPath()));
    }
    static char* crtFullPath(char* out, const char* name, size_t size) {
        if (!name) {
            guestErrno = EINVAL;
            return nullptr;
        }
        std::string path(name);
        if (!path.starts_with('/') && !path.starts_with('\\') &&
            !(path.size() > 1 && path[1] == ':')) {
            std::ranges::replace(path, '\\', '/');
            path = workingPath() + '/' + path;
        }
        return pathBuffer(out, out ? size : 0, path);
    }
    template <class C> using Part = std::pair<C*, size_t>;
    template <class C> static auto pathParts(std::basic_string_view<C> path) {
        size_t drive = path.size() > 1 && path[1] == ':' ? 2 : 0;
        const C separators[]{'/', '\\', 0};
        auto name = std::max(drive, path.find_last_of(separators) + 1);
        auto extension = path.rfind('.');
        if (extension == path.npos || extension < name) {
            extension = path.size();
        }
        return std::array{path.substr(0, drive), path.substr(drive, name - drive),
                          path.substr(name, extension - name), path.substr(extension)};
    }
    template <class C>
    static int splitPath(const C* path, C* drive, size_t drives, C* dir, size_t dirs, C* file,
                         size_t files, C* ext, size_t exts) {
        std::array<Part<C>, 4> outputs{{{drive, drives}, {dir, dirs}, {file, files}, {ext, exts}}};
        auto fail = [&](int code) {
            for (auto [dst, size] : outputs) {
                if (dst && size) {
                    *dst = 0;
                }
            }
            return guestErrno = code;
        };
        auto invalidPair = [](Part<C> part) { return bool(part.first) != bool(part.second); };
        if (!path || std::ranges::any_of(outputs, invalidPair)) {
            return fail(EINVAL);
        }
        auto parts = pathParts<C>(path);
        for (size_t i = 0; i < outputs.size(); ++i) {
            auto [dst, size] = outputs[i];
            if (!dst) {
                continue;
            }
            if (parts[i].size() >= size) {
                return fail(ERANGE);
            }
            *std::ranges::copy(parts[i], dst).out = 0;
        }
        return 0;
    }
    template <class C> static void splitLegacy(const C* path, C* drive, C* dir, C* file, C* ext) {
        splitPath(path, drive, drive ? SIZE_MAX : 0, dir, dir ? SIZE_MAX : 0, file,
                  file ? SIZE_MAX : 0, ext, ext ? SIZE_MAX : 0);
    }
    template <class C>
    static int makePath(C* out, size_t size, const C* drive, const C* dir, const C* file,
                        const C* ext) {
        if (!out || !size) {
            return guestErrno = EINVAL;
        }
        std::basic_string<C> value;
        if (drive && *drive) {
            value += *drive;
            value += ':';
        }
        if (dir && *dir) {
            value += dir;
            if (value.back() != '/' && value.back() != '\\') {
                value += '\\';
            }
        }
        if (file) {
            value += file;
        }
        if (ext && *ext) {
            if (*ext != '.') {
                value += '.';
            }
            value += ext;
        }
        return pathBuffer(out, size, value) ? 0 : guestErrno;
    }
    template <class C>
    static void makeLegacy(C* out, const C* drive, const C* dir, const C* file, const C* ext) {
        makePath(out, SIZE_MAX, drive, dir, file, ext);
    }
    static void bindPaths(Host& host) {
        host.bind("_chdir", "i>w", setDirectory<char>);
        host.bind("_wchdir", "i>w", setDirectory<char16_t>);
        host.bind("_getcwd", "iw>i", getDirectory<char>);
        host.bind("_wgetcwd", "iw>i", getDirectory<char16_t>);
        host.bind("_fullpath", "iii>i", crtFullPath);
        host.bind("_splitpath", "iiiii>v", splitLegacy<char>);
        host.bind("_wsplitpath", "iiiii>v", splitLegacy<char16_t>);
        host.bind("_splitpath_s", "iiiiiiiii>w", splitPath<char>);
        host.bind("_wsplitpath_s", "iiiiiiiii>w", splitPath<char16_t>);
        host.bind("_makepath", "iiiii>v", makeLegacy<char>);
        host.bind("_wmakepath", "iiiii>v", makeLegacy<char16_t>);
        host.bind("_makepath_s", "iiiiii>w", makePath<char>);
        host.bind("_wmakepath_s", "iiiiii>w", makePath<char16_t>);
    }
    static uint32_t tempPath(uint32_t capacity, char16_t* path) {
        if (capacity < 4) {
            return 4;
        }
        if (!path) {
            return error(87);
        }
        std::memcpy(path, u"T:\\", 8);
        return 3;
    }
    static uint64_t create2(const char16_t* name, uint32_t access, uint32_t, uint32_t how,
                            uint64_t) {
        return create(utf8(name), access, how);
    }
    static uint32_t copyFile(const char16_t* from, const char16_t* to, const uint32_t* params) {
        auto& self = current();
        auto lastError = []() {
            return 0x80070000u | uint32_t(guest_load(Binding::caller().gs + 0x68, 32));
        };
        Descriptor source(self.descriptor(utf8(from), O_RDONLY, nullptr));
        if (source.fd < 0) {
            return lastError();
        }
        struct stat src{}, dst{};
        if (fstat(source.fd, &src) || !S_ISREG(src.st_mode)) {
            return 0x80070057;
        }
        bool exclusive = params && params[0] >= 8 && (params[1] & 1);
        Descriptor target(
            self.descriptor(utf8(to), O_WRONLY | O_CREAT | (exclusive ? O_EXCL : 0), nullptr));
        if (target.fd < 0) {
            return lastError();
        }
        if (fstat(target.fd, &dst) || (src.st_dev == dst.st_dev && src.st_ino == dst.st_ino)) {
            return 0x80070005;
        }
        if (ftruncate(target.fd, 0) || fcopyfile(source.fd, target.fd, nullptr, COPYFILE_DATA)) {
            failure();
            auto code = lastError();
            if (exclusive) {
                modify<0>(to);
            }
            return code;
        }
        return 0;
    }
    static void bindFileInfo(Host& host) {
        host.bind("GetFileSize", "ii>w", sizeWords);
        host.bind("SetFilePointer", "iwiw>w", seekWords);
        host.bind("GetOverlappedResult", "iiiw>w", overlappedResult);
        host.bind("GetFileInformationByHandle", "ii>w", information);
        host.bind("GetDiskFreeSpaceExW", "iiii>w", space);
        host.bind("GetDiskFreeSpaceW", "iiiii>w", clusters);
        host.bind("CopyFile2", "iii>w", copyFile);
        // BareMetalVI acknowledges guest metadata changes without mutating
        // host permissions or timestamps. Links and named pipes are unsupported.
        host.bind(
            "SetFileTime", "iiii>w", +[](uint64_t, uint64_t, uint64_t, uint64_t) { return 1u; });
        host.bind("SetFileAttributesW", "iw>w", +[](uint64_t, uint32_t) { return 1u; });
        host.bind(
            "CreateHardLinkW", "iii>w", +[](uint64_t, uint64_t, uint64_t) { return error(50); });
        host.bind(
            "CreateSymbolicLinkW", "iiw>b",
            +[](uint64_t, uint64_t, uint32_t) { return uint8_t(error(50)); });
        host.bind(
            "SetNamedPipeHandleState", "iiii>w",
            +[](uint64_t, uint64_t, uint64_t, uint64_t) { return error(6); });
        host.bind("WaitNamedPipeW", "iw>w", +[](uint64_t, uint32_t) { return error(2); });
    }
    static void bindFilesystem(Host& host) {
        host.bind("_stat64", "ii>w", metadata<char, true>);
        host.bind("_wstat64", "ii>w", metadata<char16_t, true>);
        host.bind("_stati64", "ii>w", metadata<char, true>);
        host.bind("_wstati64", "ii>w", metadata<char16_t, true>);
        host.bind("_stat64i32", "ii>w", metadata<char, false>);
        host.bind("_wstat64i32", "ii>w", metadata<char16_t, false>);
        host.bind("_access", "iw>w", accessPath<char, false>);
        host.bind("_waccess", "iw>w", accessPath<char16_t, false>);
        host.bind("_access_s", "iw>w", accessPath<char, true>);
        host.bind("_waccess_s", "iw>w", accessPath<char16_t, true>);
        host.bind("_chmod", "iw>w", permissions<char>);
        host.bind("_wchmod", "iw>w", permissions<char16_t>);
        host.bind("_mkdir", "i>w", changePath<1, char>);
        host.bind("_wmkdir", "i>w", changePath<1, char16_t>);
        host.bind("_rmdir", "i>w", changePath<2, char>);
        host.bind("_wrmdir", "i>w", changePath<2, char16_t>);
        host.bind("_wremove", "i>w", changePath<0, char16_t>);
        host.bind("remove", "i>w", changePath<0, char>);
        host.bind("_unlink", "i>w", changePath<0, char>);
        host.bind("_wunlink", "i>w", changePath<0, char16_t>);
        host.bind("rename", "ii>w", renamePath<char>);
        host.bind("_wrename", "ii>w", renamePath<char16_t>);
        host.bind("GetTempPathW", "wi>w", tempPath);
        host.bind("GetFullPathNameA", "iwii>w", fullPath<char>);
        host.bind("GetFullPathNameW", "iwii>w", fullPath<char16_t>);
        host.bind(
            "CreateDirectoryA", "ii>w",
            +[](const char* name, uint64_t) { return modify<1>(name); });
        host.bind("RemoveDirectoryA", "i>w", modify<2, char>);
        host.bind("DeleteFileA", "i>w", modify<0, char>);
        host.bind("CreateFile2", "iwwwi>i", create2);
    }

  public:
    static int statCrt(int fd, uint8_t* result, bool large) {
        struct stat st{};
        if (fstat(fd, &st)) {
            return crtError(crtFileError(errno));
        }
        packStat(st, {}, result, large);
        return 0;
    }
    static int openCrt(std::string path, int mode) {
        errno = 0;
        int fd = current().openGuest(std::move(path), mode, nullptr);
        if (fd < 0) {
            guestErrno = crtFileError(errno);
        }
        return fd;
    }
    void mount(char letter, const Path& path, bool writable) {
        Descriptor fd(open(path.c_str(), directory));
        if (fd.fd < 0) {
            throw std::runtime_error("cannot open title drive");
        }
        auto location = std::filesystem::absolute(path).lexically_normal();
        if (!location.has_filename() && location.has_relative_path()) {
            location = location.parent_path();
        }
        mounts_.insert_or_assign(char(std::toupper(uint8_t(letter))),
                                 Drive{std::move(fd), writable, std::move(location)});
    }
    bool release(uint64_t id) {
        std::scoped_lock guard(lock_);
        return files_.erase(id) != 0;
    }
    explicit TitleDrives(Host& host) {
        bindFilesystem(host);
        bindFileInfo(host);
        bindSearch(host);
        bindCrtSearch(host);
        bindPaths(host);
        host.bind("CreateFileW", "iwwiwwi>i", wide);
        host.bind("CreateFileA", "iwwiwwi>i", ascii);
        host.bind("ReadFile", "iiwii>w", transfer<false>);
        host.bind("WriteFile", "iiwii>w", transfer<true>);
        host.bind("SetFilePointerEx", "iiiw>w", seek);
        host.bind("GetFileTime", "iiii>w", times);
        host.bind("GetFileSizeEx", "ii>w", size);
        host.bind("FlushFileBuffers", "i>w", flush);
        host.bind("SetEndOfFile", "i>w", truncateFile);
        host.bind(
            "GetFileAttributesW", "i>w",
            +[](const char16_t* name) { return attributes(utf8(name)); });
        host.bind(
            "GetFileAttributesA", "i>w", +[](const char* name) { return attributes(utf8(name)); });
        host.bind("GetFileAttributesExW", "iwi>w", extended);
        host.bind(
            "CreateDirectoryW", "ii>w",
            +[](const char16_t* name, uint64_t) { return modify<1>(name); });
        host.bind("RemoveDirectoryW", "i>w", modify<2, char16_t>);
        host.bind("DeleteFileW", "i>w", modify<0, char16_t>);
        host.bind("MoveFileExW", "iiw>w", move<char16_t>);
    }
};
int statTitleDescriptor(int fd, uint8_t* result, bool large) {
    return TitleDrives::statCrt(fd, result, large);
}
int openTitleDescriptor(std::string path, int mode) {
    return TitleDrives::openCrt(std::move(path), mode);
}
int Host::openForStreaming(const char16_t* path) {
    return drives_->descriptor(utf8(path), O_RDONLY, nullptr);
}
static uint64_t packageSize(int parent, const char* name, unsigned depth) {
    if (depth > 128) {
        return 0;
    }
    int fd = openat(parent, name, directory | O_NOFOLLOW);
    if (fd < 0) {
        return 0;
    }
    std::unique_ptr<DIR, decltype(&closedir)> items(fdopendir(fd), closedir);
    if (!items) {
        close(fd);
        return 0;
    }
    uint64_t bytes = 0;
    while (auto* next = readdir(items.get())) {
        auto* file = next->d_name;
        if (!std::strcmp(file, ".") || !std::strcmp(file, "..")) {
            continue;
        }
        struct stat st{};
        if (fstatat(fd, file, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            continue;
        }
        // Count the entry itself, never the contents of a symbolic link's target.
        bytes += S_ISDIR(st.st_mode) ? packageSize(fd, file, depth + 1) : uint64_t(st.st_size);
    }
    return bytes;
}
uint64_t Host::installedBytes() const {
    auto found = drives_->mounts_.find('G');
    return found == drives_->mounts_.end() ? 0 : packageSize(found->second.root.fd, ".", 0);
}
char Host::mountStorageDrive(const std::filesystem::path& path) {
    struct stat storage{};
    if (lstat(path.c_str(), &storage) < 0 || !S_ISDIR(storage.st_mode)) {
        return 0;
    }
    for (auto& [letter, drive] : drives_->mounts_) {
        struct stat root{};
        if (drive.writable && !fstat(drive.root.fd, &root) && storage.st_dev == root.st_dev &&
            storage.st_ino == root.st_ino) {
            return letter;
        }
    }
    for (char letter = 'Z'; letter >= 'D'; --letter) {
        if (!drives_->mounts_.contains(letter)) {
            mountDrive(letter, path, true);
            return letter;
        }
    }
    return 0;
}
void Host::mountDrive(char letter, const std::filesystem::path& path, bool writable) {
    drives_->mount(letter, path, writable);
}
bool Host::closeFile(uint64_t id) {
    return id >= fileBase && drives_->release(id);
}
std::shared_ptr<TitleDrives> bindDrives(Host& host) {
    return std::make_shared<TitleDrives>(host);
}
} // namespace martini::xbox
