#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <cstdio>
#include <cwchar>
#include <fcntl.h>
#include <unistd.h>

namespace martini::xbox {
int openTitleDescriptor(std::string path, int mode);
int statTitleDescriptor(int fd, uint8_t* result, bool large);
extern thread_local int guestErrno;
class StandardStreams {
    // Guest FILE is opaque. Never pass a guest address to libc as a Darwin FILE*.
    struct Stream {
        uint64_t base = 0, next = 0;
        int remaining = 0;
        std::recursive_mutex lock;
        FILE* file = nullptr;
        bool binary = false;
    };
    std::array<Stream, 3> standard_{};
    static StandardStreams& current() {
        return *ThreadEnvironment::currentHost().streams_;
    }
    static Stream* stream(uint32_t index) {
        return index < 3 ? &current().standard_[index] : nullptr;
    }
    // Stream records are stable while a guest owns a lock. Recycling is
    // only allowed after fclose has released the file lock.
    std::mutex handles_;
    std::map<int, std::unique_ptr<Stream>> files_;
    std::map<Stream*, int> numbers_;
    std::vector<int> free_;
    int next_ = 3;
    static Stream* byNumber(int id) {
        if (id >= 0 && id < 3) {
            return stream(id);
        }
        auto& self = current();
        std::scoped_lock lock(self.handles_);
        auto it = self.files_.find(id);
        return it == self.files_.end() ? nullptr : it->second.get();
    }
    static int descriptor(Stream* p) {
        for (int i = 0; i < 3; i++) {
            if (p == stream(i)) {
                return i;
            }
        }
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        auto it = self.numbers_.find(p);
        return it == self.numbers_.end() ? -1 : it->second;
    }
    static int buffers(Stream* p, uint64_t** base, uint64_t** next, int** count) {
        if (descriptor(p) < 0) {
            return 22;
        }
        if (base) {
            *base = &p->base;
        }
        if (next) {
            *next = &p->next;
        }
        if (count) {
            *count = &p->remaining;
        }
        return 0;
    }
    static void lock(Stream* p) {
        if (descriptor(p) >= 0) {
            p->lock.lock();
        }
    }
    static void unlock(Stream* p) {
        if (descriptor(p) >= 0) {
            p->lock.unlock();
        }
    }
    template <typename T, typename Action> static T withFile(Stream* p, T fail, Action action) {
        if (descriptor(p) < 0) {
            return fail;
        }
        std::scoped_lock guard(p->lock);
        if (!p->file) {
            return fail;
        }
        return action(p->file);
    }
    static size_t read(void* data, size_t n, size_t count, Stream* p) {
        return withFile(p, size_t(0), [&](FILE* f) { return std::fread(data, n, count, f); });
    }
    static size_t write(const void* data, size_t n, size_t count, Stream* p) {
        return withFile(p, size_t(0), [&](FILE* f) { return std::fwrite(data, n, count, f); });
    }
    static int put(int c, Stream* p) {
        return withFile(p, EOF, [&](FILE* f) { return std::fputc(c, f); });
    }
    static int puts(const char* s, Stream* p) {
        return withFile(p, EOF, [&](FILE* f) { return std::fputs(s, f); });
    }
    static int flush(Stream* p) {
        if (!p) {
            return flushAll();
        }
        return withFile(p, EOF, std::fflush);
    }

    struct Mode {
        int flags = 0;
        bool binary = false;
        std::string spelling;
    };
    static std::optional<Mode> parse(std::string_view mode) {
        if (mode.empty() || std::string_view("rwa").find(mode[0]) == std::string_view::npos) {
            return {};
        }
        bool update = mode.contains('+');
        Mode result;
        result.binary = mode.contains('b');
        result.spelling = mode[0];
        result.flags = update ? O_RDWR : (mode[0] == 'r' ? O_RDONLY : O_WRONLY);
        if (mode[0] == 'w') {
            result.flags |= O_CREAT | O_TRUNC;
        }
        if (mode[0] == 'a') {
            result.flags |= O_CREAT | O_APPEND;
        }
        if (mode.contains('x')) {
            result.flags |= O_EXCL;
        }
        if (update) {
            result.spelling += '+';
        }
        return result;
    }
    Stream* registerFile(FILE* f, bool binary) {
        std::scoped_lock lock(handles_);
        int id = next_;
        if (!free_.empty()) {
            id = free_.back();
            free_.pop_back();
        } else {
            files_[next_++] = std::make_unique<Stream>();
        }
        auto* p = files_.at(id).get();
        numbers_[p] = id;
        p->remaining = 0;
        p->base = p->next = 0;
        p->file = f;
        p->binary = binary;
        return p;
    }
    static Stream* openFile(std::string path, const Mode& mode) {
        int fd = openTitleDescriptor(std::move(path), mode.flags);
        if (fd < 0) {
            return nullptr;
        }
        FILE* file = fdopen(fd, mode.spelling.c_str());
        if (!file) {
            guestErrno = errno;
            ::close(fd);
            return nullptr;
        }
        return current().registerFile(file, mode.binary);
    }
    template <class C> static std::string text(const C* path) {
        if (!path) {
            return {};
        }
        try {
            return std::filesystem::path(path).string();
        } catch (const std::exception&) {
            return {};
        }
    }
    template <class C> static Stream* openStream(const C* path, const C* mode) {
        auto parsed = parse(text(mode));
        if (!parsed) {
            guestErrno = EINVAL;
            return nullptr;
        }
        return openFile(text(path), *parsed);
    }
    template <class C> static Stream* share(const C* path, const C* mode, int) {
        return openStream(path, mode);
    }
    static int finish(Stream* p) {
        auto num = descriptor(p);
        if (num < 3) {
            guestErrno = EBADF;
            return EOF;
        }
        int code;
        {
            std::scoped_lock guard(p->lock);
            if (!p->file) {
                return EOF;
            }
            code = std::fclose(p->file);
            p->file = nullptr;
        }
        auto& self = current();
        std::scoped_lock lock(self.handles_);
        self.numbers_.erase(p);
        self.free_.push_back(num);
        return code;
    }
    static int seek(Stream* p, int64_t n, int origin) {
        return withFile(p, EOF, [&](FILE* f) { return fseeko(f, n, origin); });
    }
    static int64_t tell(Stream* p) {
        return withFile(p, int64_t(-1), ::ftello);
    }
    static int seek32(Stream* p, int32_t offset, int origin) {
        return seek(p, offset, origin);
    }
    static int getPosition(Stream* p, int64_t* out) {
        if (!out) {
            return -1;
        }
        *out = tell(p);
        return *out < 0 ? -1 : 0;
    }
    static int setPosition(Stream* p, const int64_t* position) {
        return position ? seek(p, *position, SEEK_SET) : -1;
    }
    static int setBuffer(Stream* p, char* buffer, int mode, size_t size) {
        if (mode != 0 && mode != 4 && mode != 0x40) {
            return -1;
        }
        return withFile(p, EOF, [&](FILE* f) {
            return std::setvbuf(f, buffer, mode == 4 ? _IONBF : _IOFBF, size);
        });
    }
    static void bindFiles(Host& host) {
        host.bind("fopen", "ii>i", openStream<char>);
        host.bind("_wfopen", "ii>i", openStream<char16_t>);
        host.bind("_fsopen", "iiw>i", share<char>);
        host.bind("_wfsopen", "iiw>i", share<char16_t>);
        host.bind("fclose", "i>w", finish);
        host.bind(
            "rewind", "i>v", +[](Stream* p) {
                withFile(p, 0, [](FILE* f) {
                    std::rewind(f);
                    return 1;
                });
            });
        host.bind("fgetpos", "ii>w", getPosition);
        host.bind("fsetpos", "ii>w", setPosition);
        host.bind("_fseeki64", "iiw>w", seek);
        host.bind("fseek", "iww>w", seek32);
        host.bind("_ftelli64", "i>i", tell);
        host.bind(
            "ftell", "i>w", +[](Stream* p) {
                auto n = tell(p);
                return n > INT32_MAX ? -1 : int32_t(n);
            });
        host.bind("setvbuf", "iiwi>w", setBuffer);
    }
    template <class C> static int openNumber(const C* path, uint32_t flags, uint32_t) {
        uint32_t access = flags & 3;
        if (access == 3) {
            guestErrno = EINVAL;
            return -1;
        }
        Mode mode{int(access), bool(flags & 0x8000),
                  access == 2 ? "r+" : (access == 1 ? "w" : "r")};
        if (flags & 8) {
            mode.flags |= O_APPEND;
        }
        if (flags & 0x100) {
            mode.flags |= O_CREAT;
        }
        if (flags & 0x200) {
            mode.flags |= O_TRUNC;
        }
        if (flags & 0x400) {
            mode.flags |= O_EXCL;
        }
        auto* p = openFile(text(path), mode);
        if (!p) {
            return -1;
        }
        std::setvbuf(p->file, nullptr, _IONBF, 0);
        return descriptor(p);
    }
    static int64_t seekNumber(int id, int64_t n, int origin) {
        auto* p = byNumber(id);
        return seek(p, n, origin) ? -1 : tell(p);
    }
    static int transfer(int id, void* data, unsigned n, bool writing) {
        auto* p = byNumber(id);
        if (!p || n > INT32_MAX || (!data && n)) {
            guestErrno = p ? EINVAL : EBADF;
            return -1;
        }
        return withFile(p, -1, [&](FILE* f) {
            size_t done = writing ? std::fwrite(data, 1, n, f) : std::fread(data, 1, n, f);
            if (!done && std::ferror(f)) {
                guestErrno = errno;
                return -1;
            }
            return int(done);
        });
    }
    template <bool large> static int statNumber(int id, uint8_t* result) {
        if (!result) {
            guestErrno = EINVAL;
            return -1;
        }
        if (id >= 0 && id < 3) {
            std::memset(result, 0, large ? 56 : 48);
            result[7] = 0x20; // _S_IFCHR
            return 0;
        }
        auto* p = byNumber(id);
        if (!p || descriptor(p) < 0) {
            guestErrno = EBADF;
            return -1;
        }
        return withFile(p, -1,
                        [&](FILE* f) { return statTitleDescriptor(fileno(f), result, large); });
    }
    static void bindNumbers(Host& host) {
        host.bind("_fstat64", "wi>w", statNumber<true>);
        host.bind("_fstat64i32", "wi>w", statNumber<false>);
        host.bind("_open", "iww>w", openNumber<char>);
        host.bind("_wopen", "iww>w", openNumber<char16_t>);
        host.bind("_close", "w>w", +[](int fd) { return finish(byNumber(fd)); });
        host.bind(
            "_read", "wiw>w",
            +[](int fd, void* data, unsigned n) { return transfer(fd, data, n, false); });
        host.bind(
            "_write", "wiw>w",
            +[](int fd, void* data, unsigned n) { return transfer(fd, data, n, true); });
        host.bind("_lseeki64", "wiw>i", seekNumber);
    }

  public:
    static int flushAll() {
        auto& self = current();
        std::vector<Stream*> pending{stream(1), stream(2)};
        {
            // Records live for the host lifetime. Never hold the registry lock
            // across a stream lock or a potentially blocking write.
            std::scoped_lock guard(self.handles_);
            for (auto& [file, id] : self.numbers_) {
                pending.push_back(file);
            }
        }
        int result = 0;
        for (auto* p : pending) {
            std::scoped_lock guard(p->lock);
            if (descriptor(p) >= 0 && p->file && std::fflush(p->file)) {
                result = EOF;
            }
        }
        return result;
    }
    ~StandardStreams() {
        for (auto& [id, p] : files_) {
            if (p->file) {
                std::fclose(p->file);
            }
        }
    }
    explicit StandardStreams(Host& host) {
        bindNumbers(host);
        bindFiles(host);
        standard_[0].file = stdin;
        standard_[1].file = stdout;
        standard_[2].file = stderr;
        host.bind("__acrt_iob_func", "w>i", stream);
        host.bind("_fileno", "i>w", descriptor);
        host.bind("_get_stream_buffer_pointers", "iiii>w", buffers);
        host.bind("_lock_file", "i>v", lock);
        host.bind("_unlock_file", "i>v", unlock);
        host.bind("fread", "iiii>i", read);
        host.bind("fwrite", "iiii>i", write);
        host.bind("fputc", "wi>w", put);
        host.bind("fputs", "ii>w", puts);
        host.bind("fflush", "i>w", flush);
        host.bind("_fflush_nolock", "i>w", flush);
        host.bind("_flushall", ">w", flushAll);
        host.bind("ferror", "i>w", +[](Stream* p) { return withFile(p, 1, std::ferror); });
        host.bind("fgetc", "i>w", +[](Stream* p) { return withFile(p, EOF, std::fgetc); });
        host.bind(
            "ungetc", "wi>w", +[](int c, Stream* p) {
                return withFile(p, EOF, [&](FILE* f) { return std::ungetc(c, f); });
            });
    }
};
void flushGuestStreams() {
    StandardStreams::flushAll();
}
std::shared_ptr<StandardStreams> bindStreams(Host& host) {
    return std::make_shared<StandardStreams>(host);
}
} // namespace martini::xbox
