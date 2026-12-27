#include "xbox_host/import_dispatch.hpp"
#include "xbox_host/thread_environment.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cwchar>
#include <fcntl.h>
#include <list>
#include <sys/stat.h>
#include <unistd.h>

namespace martini::xbox {
int crtFileError(int code);
int invalidProcessParameter(int error);
int openTitleDescriptor(std::string path, int mode);
int statTitleDescriptor(int fd, uint8_t* result, bool large);
extern thread_local int guestErrno;
class StandardStreams {
    // A guest FILE is a separate, opaque allocation. Descriptors and FILEs can
    // outlive one another but share the same cursor, errors and read-ahead.
    using Handle = std::array<uint64_t, 2>;
    struct Stream {
        std::recursive_mutex lock;
        FILE* file;
        bool binary, readable, writable, console;
        Stream(FILE* f, int access, bool raw, bool standard = false)
            : file(f), binary(raw), readable((access & O_ACCMODE) != O_WRONLY),
              writable((access & O_ACCMODE) != O_RDONLY), console(standard) {}
        ~Stream() {
            if (!console) {
                std::fclose(file);
            }
        }
    };
    using Shared = std::shared_ptr<Stream>;
    struct Entry {
        std::unique_ptr<Handle> token;
        Shared data;
    };
    static constexpr int limit = 8192;
    std::mutex handles_;
    std::map<Handle*, Entry> files_;
    std::vector<Shared> descriptors_;
    std::array<Handle, 3> standard_{};
    static StandardStreams& current() {
        return *ThreadEnvironment::currentHost().streams_;
    }
    static int fail(int code) {
        guestErrno = code;
        return -1;
    }
    static Handle* stream(uint32_t index) {
        return index < 3 ? &current().standard_[index] : nullptr;
    }
    static Shared byNumber(int id) {
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        if (size_t(id) >= self.descriptors_.size() || !self.descriptors_[id]) {
            guestErrno = EBADF;
            return {};
        }
        return self.descriptors_[id];
    }
    static Shared byFile(Handle* p) {
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        auto it = self.files_.find(p);
        if (it == self.files_.end()) {
            guestErrno = EINVAL;
            return {};
        }
        return it->second.data;
    }
    static int descriptor(Handle* p) {
        auto data = byFile(p);
        if (!data) {
            return -1;
        }
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        auto it = std::ranges::find(self.descriptors_, data);
        return it == self.descriptors_.end() ? -1 : int(it - self.descriptors_.begin());
    }
    struct Held {
        Handle* token;
        Shared data;
        std::unique_lock<std::recursive_mutex> guard;
    };
    static inline thread_local std::list<Held> locks_;
    static void lock(Handle* p) {
        if (auto data = byFile(p)) {
            locks_.push_back({p, data, std::unique_lock(data->lock)});
        }
    }
    static void unlock(Handle* p) {
        auto it = std::find_if(locks_.rbegin(), locks_.rend(),
                               [p](const Held& held) { return held.token == p; });
        if (it != locks_.rend()) {
            locks_.erase(std::prev(it.base()));
        }
    }
    static int buffers(Handle*, uint64_t* base, uint64_t* next, int* count) {
        if (base) {
            *base = 0;
        }
        if (next) {
            *next = 0;
        }
        if (count) {
            *count = 0;
        }
        return 0;
    }
    template <typename T, typename Action> static T withFile(Handle* p, T bad, Action action) {
        auto data = byFile(p);
        if (!data) {
            return bad;
        }
        std::scoped_lock guard(data->lock);
        return action(data->file);
    }
    static size_t read(void* data, size_t n, size_t count, Handle* p) {
        return withFile(p, size_t(0), [&](FILE* f) { return std::fread(data, n, count, f); });
    }
    static size_t write(const void* data, size_t n, size_t count, Handle* p) {
        return withFile(p, size_t(0), [&](FILE* f) { return std::fwrite(data, n, count, f); });
    }
    static int put(int c, Handle* p) {
        return withFile(p, EOF, [&](FILE* f) { return std::fputc(c, f); });
    }
    static int puts(const char* s, Handle* p) {
        return withFile(p, EOF, [&](FILE* f) { return std::fputs(s, f); });
    }
    static int flush(Handle* p) {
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
        auto first = mode.find_first_not_of(' ');
        if (first == mode.npos || !std::string_view("rwa").contains(mode[first])) {
            return {};
        }
        mode.remove_prefix(first);
        mode = mode.substr(0, mode.find(','));
        bool update = mode.contains('+');
        Mode result;
        auto form = mode.find_last_of("bt");
        result.binary = form != mode.npos && mode[form] == 'b';
        result.spelling = mode[0];
        result.flags = update ? O_RDWR : (mode[0] == 'r' ? O_RDONLY : O_WRONLY);
        if (mode[0] != 'r') {
            result.flags |= O_CREAT | (mode[0] == 'a' ? O_APPEND : O_TRUNC);
            if (mode.contains('x')) {
                result.flags |= O_EXCL;
            }
        }
        if (update) {
            result.spelling += '+';
        }
        return result;
    }
    Handle* makeHandle(Shared data) {
        auto token = std::make_unique<Handle>();
        auto* p = token.get();
        files_.emplace(p, Entry{std::move(token), std::move(data)});
        return p;
    }
    int allocate(const Shared& data) {
        auto begin = descriptors_.begin();
        auto free = std::find(begin + 3, descriptors_.end(), nullptr);
        if (free != descriptors_.end()) {
            *free = data;
            return int(free - begin);
        }
        if (descriptors_.size() == limit) {
            return fail(EMFILE);
        }
        descriptors_.push_back(data);
        return int(descriptors_.size() - 1);
    }
    static Shared openFile(std::string path, const Mode& mode) {
        int fd = openTitleDescriptor(std::move(path), mode.flags);
        if (fd < 0) {
            return {};
        }
        struct stat st{};
        if (fstat(fd, &st) || S_ISDIR(st.st_mode)) {
            guestErrno = EACCES;
            ::close(fd);
            return {};
        }
        FILE* file = fdopen(fd, mode.spelling.c_str());
        if (!file) {
            guestErrno = crtFileError(errno);
            ::close(fd);
            return {};
        }
        return std::make_shared<Stream>(file, mode.flags, mode.binary);
    }
    static Handle* registerFile(const Shared& data) {
        if (!data) {
            return nullptr;
        }
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        return self.allocate(data) < 0 ? nullptr : self.makeHandle(data);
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
    template <class C> static Handle* openStream(const C* path, const C* mode) {
        if (!path || !mode) {
            invalidProcessParameter(EINVAL);
            return nullptr;
        }
        auto parsed = parse(text(mode));
        if (!parsed) {
            guestErrno = EINVAL;
            return nullptr;
        }
        return registerFile(openFile(text(path), *parsed));
    }
    template <class C> static int secureFile(Handle** out, const C* path, const C* mode) {
        if (!out) {
            return invalidProcessParameter(EINVAL);
        }
        *out = openStream(path, mode);
        return *out ? 0 : guestErrno;
    }
    static Handle* temporary() {
        auto* f = std::tmpfile();
        if (!f) {
            guestErrno = crtFileError(errno);
            return nullptr;
        }
        return registerFile(std::make_shared<Stream>(f, O_RDWR, true));
    }
    template <class C> static Handle* share(const C* path, const C* mode, int) {
        return openStream(path, mode);
    }
    static Handle* fromNumber(int id, const char* mode) {
        if (!mode || !parse(mode)) {
            invalidProcessParameter(EINVAL);
            return nullptr;
        }
        auto data = byNumber(id);
        if (!data) {
            return nullptr;
        }
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        return self.makeHandle(std::move(data));
    }
    static int finish(Handle* p) {
        auto& self = current();
        // Retire the entry before unlocking; let fclose run outside the registry.
        Entry retired;
        std::scoped_lock guard(self.handles_);
        auto it = self.files_.find(p);
        if (it == self.files_.end()) {
            return fail(EINVAL);
        }
        retired = std::move(it->second);
        self.files_.erase(it);
        if (retired.token) {
            std::replace(self.descriptors_.begin() + 3, self.descriptors_.end(), retired.data,
                         Shared{});
        }
        return 0;
    }
    static int finishAll() {
        std::vector<Entry> retired;
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        for (auto it = self.files_.begin(); it != self.files_.end();) {
            if (!it->second.token) {
                ++it;
                continue;
            }
            retired.push_back(std::move(it->second));
            it = self.files_.erase(it);
        }
        for (auto& entry : retired) {
            std::replace(self.descriptors_.begin() + 3, self.descriptors_.end(), entry.data,
                         Shared{});
        }
        return int(retired.size());
    }
    static int closeNumber(int id) {
        auto& self = current();
        Shared retired;
        std::scoped_lock guard(self.handles_);
        if (id < 3 || size_t(id) >= self.descriptors_.size() || !self.descriptors_[id]) {
            return fail(EBADF);
        }
        retired = std::move(self.descriptors_[id]);
        return 0;
    }
    static int duplicate(int id) {
        auto data = byNumber(id);
        if (!data) {
            return -1;
        }
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        return self.allocate(data);
    }
    static int duplicateTo(int id, int target) {
        auto data = byNumber(id);
        if (!data || target < 3 || target >= limit) {
            return fail(EBADF);
        }
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        if (size_t(target) >= self.descriptors_.size()) {
            self.descriptors_.resize(target + 1);
        }
        self.descriptors_[target].swap(data);
        return 0;
    }
    static int narrowPosition(int64_t value) {
        return value > INT32_MAX ? -1 : int(value);
    }
    static int64_t reposition(const Shared& data, int64_t offset, int origin) {
        if (!data || data->console) {
            return -1;
        }
        std::scoped_lock guard(data->lock);
        if (origin < 0 || origin > SEEK_END || (origin == SEEK_SET && offset < 0)) {
            return fail(EINVAL);
        }
        if (fseeko(data->file, offset, origin)) {
            return fail(crtFileError(errno));
        }
        return ftello(data->file);
    }
    static int seek(Handle* p, int64_t n, int origin) {
        return reposition(byFile(p), n, origin) < 0 ? -1 : 0;
    }
    static int64_t position(const Shared& data) {
        if (!data || data->console) {
            return -1;
        }
        std::scoped_lock guard(data->lock);
        return ftello(data->file);
    }
    static int64_t tell(Handle* p) {
        return position(byFile(p));
    }
    static int seek32(Handle* p, int32_t offset, int origin) {
        return seek(p, offset, origin);
    }
    static int getPosition(Handle* p, int64_t* out) {
        if (!out) {
            invalidProcessParameter(EINVAL);
            return -1;
        }
        auto value = tell(p);
        if (value < 0) {
            return -1;
        }
        std::memcpy(out, &value, sizeof(value));
        return 0;
    }
    static int setPosition(Handle* p, const int64_t* value) {
        if (!value) {
            invalidProcessParameter(EINVAL);
            return -1;
        }
        int64_t offset;
        std::memcpy(&offset, value, sizeof(offset));
        return seek(p, offset, SEEK_SET);
    }
    static void bindFiles(Host& host) {
        host.bind("fopen", "ii>i", openStream<char>);
        host.bind("_wfopen", "ii>i", openStream<char16_t>);
        host.bind("fopen_s", "iii>w", secureFile<char>);
        host.bind("_wfopen_s", "iii>w", secureFile<char16_t>);
        host.bind("tmpfile", ">i", temporary);
        host.bind("_fsopen", "iiw>i", share<char>);
        host.bind("_wfsopen", "iiw>i", share<char16_t>);
        host.bind("fclose", "i>w", finish);
        host.bind("_fclose_nolock", "i>w", finish);
        host.bind("_fcloseall", ">w", finishAll);
        host.bind("_fdopen", "wi>i", fromNumber);
        host.bind(
            "rewind", "i>v", +[](Handle* p) {
                withFile(p, 0, [](FILE* f) {
                    std::rewind(f);
                    return 1;
                });
            });
        host.bind("fgetpos", "ii>w", getPosition);
        host.bind("fsetpos", "ii>w", setPosition);
        for (auto name : {"_fseeki64", "_fseeki64_nolock"}) {
            host.bind(name, "iiw>w", seek);
        }
        for (auto name : {"fseek", "_fseek_nolock"}) {
            host.bind(name, "iww>w", seek32);
        }
        for (auto name : {"_ftelli64", "_ftelli64_nolock"}) {
            host.bind(name, "i>i", tell);
        }
        for (auto name : {"ftell", "_ftell_nolock"}) {
            host.bind(name, "i>w", +[](Handle* p) { return narrowPosition(tell(p)); });
        }
        // The guest must not install a potentially short-lived buffer into Darwin libc.
        host.bind(
            "setvbuf", "iiwi>w", +[](Handle* p, char*, int, size_t) { return byFile(p) ? 0 : -1; });
        host.bind("setbuf", "ii>v", +[](Handle*, char*) {});
    }
    template <class C> static int openNumber(const C* path, uint32_t flags, uint32_t) {
        uint32_t access = flags & 3;
        if (!path) {
            invalidProcessParameter(EINVAL);
            return -1;
        }
        if (access == 3 || (!access && (flags & 0x300))) {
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
        if ((flags & 0x500) == 0x500) {
            mode.flags |= O_EXCL;
        }
        auto data = openFile(text(path), mode);
        if (!data) {
            return -1;
        }
        std::setvbuf(data->file, nullptr, _IONBF, 0);
        auto& self = current();
        std::scoped_lock guard(self.handles_);
        return self.allocate(data);
    }
    template <class C>
    static int secureNumber(int* out, const C* path, uint32_t flags, uint32_t,
                            uint32_t permissions) {
        if (!out) {
            return invalidProcessParameter(EINVAL);
        }
        *out = openNumber(path, flags, permissions);
        return *out < 0 ? guestErrno : 0;
    }
    static int64_t seekNumber(int id, int64_t n, int origin) {
        return reposition(byNumber(id), n, origin);
    }
    static int64_t length(const Shared& data) {
        if (!data || data->console) {
            return -1;
        }
        std::scoped_lock guard(data->lock);
        struct stat st{};
        if (data->writable && std::fflush(data->file)) {
            return fail(crtFileError(errno));
        }
        return fstat(fileno(data->file), &st) ? fail(crtFileError(errno)) : st.st_size;
    }
    static int atEnd(int id) {
        auto data = byNumber(id);
        if (!data) {
            return -1;
        }
        std::scoped_lock guard(data->lock);
        auto bytes = length(data);
        auto offset = position(data);
        return bytes < 0 || offset < 0 ? -1 : int(offset >= bytes);
    }
    static int resize(int id, int64_t size) {
        auto data = byNumber(id);
        if (!data) {
            return EBADF;
        }
        if (size < 0) {
            return invalidProcessParameter(EINVAL);
        }
        if (!data->writable || data->console) {
            return guestErrno = data->writable ? EBADF : EACCES;
        }
        std::scoped_lock guard(data->lock);
        if (std::fflush(data->file) || ftruncate(fileno(data->file), size)) {
            return guestErrno = crtFileError(errno);
        }
        return 0;
    }
    static int setMode(int id, int mode) {
        auto data = byNumber(id);
        if (!data) {
            return -1;
        }
        std::scoped_lock guard(data->lock);
        return std::exchange(data->binary, bool(mode & 0x8000)) ? 0x8000 : 0x4000;
    }
    static int commit(int id) {
        auto data = byNumber(id);
        if (!data) {
            return -1;
        }
        std::scoped_lock guard(data->lock);
        if (!data->console && (std::fflush(data->file) || fsync(fileno(data->file)))) {
            return fail(crtFileError(errno));
        }
        return 0;
    }
    static int transfer(int id, void* data, unsigned n, bool writing) {
        auto p = byNumber(id);
        if (!p || (writing ? !p->writable : !p->readable)) {
            return fail(EBADF);
        }
        if (!n) {
            return 0;
        }
        if (n > INT32_MAX || !data) {
            return fail(EINVAL);
        }
        std::scoped_lock guard(p->lock);
        auto* f = p->file;
        size_t done = writing ? std::fwrite(data, 1, n, f) : std::fread(data, 1, n, f);
        if (!done && std::ferror(f)) {
            return fail(crtFileError(errno));
        }
        return int(done);
    }
    template <bool large> static int statNumber(int id, uint8_t* result) {
        if (!result) {
            return fail(EINVAL);
        }
        auto p = byNumber(id);
        if (!p) {
            return -1;
        }
        if (p->console) {
            std::memset(result, 0, large ? 56 : 48);
            result[7] = 0x20;
            return 0;
        }
        std::scoped_lock guard(p->lock);
        return statTitleDescriptor(fileno(p->file), result, large);
    }
    static void bindNumbers(Host& host) {
        host.bind("_fstat64", "wi>w", statNumber<true>);
        host.bind("_fstat64i32", "wi>w", statNumber<false>);
        host.bind("_open", "iww>w", openNumber<char>);
        host.bind("_wopen", "iww>w", openNumber<char16_t>);
        host.bind("_sopen_s", "iiwww>w", secureNumber<char>);
        host.bind("_wsopen_s", "iiwww>w", secureNumber<char16_t>);
        host.bind(
            "_sopen", "iwww>w", +[](const char* path, uint32_t flags, uint32_t, uint32_t mode) {
                return openNumber(path, flags, mode);
            });
        host.bind(
            "_creat", "iw>w",
            +[](const char* path, uint32_t mode) { return openNumber(path, 0x302, mode); });
        host.bind("_close", "w>w", closeNumber);
        host.bind("_dup", "w>w", duplicate);
        host.bind("_dup2", "ww>w", duplicateTo);
        host.bind(
            "_read", "wiw>w",
            +[](int fd, void* data, unsigned n) { return transfer(fd, data, n, false); });
        host.bind(
            "_write", "wiw>w",
            +[](int fd, void* data, unsigned n) { return transfer(fd, data, n, true); });
        host.bind("_lseeki64", "wiw>i", seekNumber);
        host.bind(
            "_lseek", "www>w",
            +[](int id, int n, int origin) { return narrowPosition(seekNumber(id, n, origin)); });
        host.bind("_telli64", "w>i", +[](int id) { return position(byNumber(id)); });
        host.bind("_tell", "w>w", +[](int id) { return narrowPosition(position(byNumber(id))); });
        host.bind("_filelengthi64", "w>i", +[](int id) { return length(byNumber(id)); });
        host.bind(
            "_filelength", "w>w", +[](int id) { return narrowPosition(length(byNumber(id))); });
        host.bind("_eof", "w>w", atEnd);
        host.bind("_chsize_s", "wi>w", resize);
        host.bind("_setmode", "ww>w", setMode);
        host.bind(
            "_isatty", "w>w", +[](int id) {
                auto f = byNumber(id);
                return int(f && f->console);
            });
        host.bind("_commit", "w>w", commit);
    }

  public:
    static int flushAll() {
        auto& self = current();
        std::vector<Shared> pending;
        {
            std::scoped_lock guard(self.handles_);
            for (auto& [token, entry] : self.files_) {
                if (entry.data->writable) {
                    pending.push_back(entry.data);
                }
            }
        }
        int result = 0;
        for (auto& p : pending) {
            std::scoped_lock guard(p->lock);
            if (std::fflush(p->file)) {
                result = EOF;
            }
        }
        return result;
    }
    explicit StandardStreams(Host& host) {
        bindNumbers(host);
        bindFiles(host);
        FILE* files[]{stdin, stdout, stderr};
        for (size_t i = 0; i < 3; ++i) {
            auto data = std::make_shared<Stream>(files[i], i ? O_WRONLY : O_RDONLY, true, true);
            descriptors_.push_back(data);
            files_.emplace(&standard_[i], Entry{nullptr, std::move(data)});
        }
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
        host.bind("ferror", "i>w", +[](Handle* p) { return withFile(p, 1, std::ferror); });
        host.bind("fgetc", "i>w", +[](Handle* p) { return withFile(p, EOF, std::fgetc); });
        host.bind(
            "ungetc", "wi>w", +[](int c, Handle* p) {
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
