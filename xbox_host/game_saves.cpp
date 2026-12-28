// Versioned XGameSave storage, interoperable with BareMetalVI's xgamesave module.
#include "xbox_host/game_saves.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <fstream>
#include <mutex>
#include <numeric>
#include <set>
#include <sys/stat.h>
#include <unicode/utf8.h>
#include <unistd.h>

namespace martini::xbox {
namespace {
namespace fs = std::filesystem;
constexpr uint64_t quota = 256ULL << 20;
constexpr uint64_t maxUpdate = 16ULL << 20;
std::mutex accessLock;
bool plain(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}
std::string encoded(std::string_view value) {
    std::string result;
    for (auto c : value) {
        if (plain(c) || c == '-') {
            result += c;
        } else {
            result += std::format("%{:02X}", static_cast<uint8_t>(c));
        }
    }
    return result;
}
// Consume one scalar or the maximal invalid subpart, as in the runtime's lossy C strings.
bool nextUtf8(std::string_view& text) {
    auto lead = uint8_t(text.front());
    text.remove_prefix(1);
    if (lead < 128) {
        return true;
    }
    if (!U8_IS_LEAD(lead) || text.empty()) {
        return false;
    }
    const auto first = uint8_t(text.front());
    if ((lead >= 0xf0 && !U8_IS_VALID_LEAD4_AND_T1(lead, first)) ||
        (lead >= 0xe0 && lead < 0xf0 && !U8_IS_VALID_LEAD3_AND_T1(lead, first))) {
        return false;
    }
    for (int n = U8_COUNT_TRAIL_BYTES(lead); n; --n) {
        if (text.empty() || !U8_IS_TRAIL(text.front())) {
            return false;
        }
        text.remove_prefix(1);
    }
    return true;
}
bool validUtf8(std::string_view text) {
    while (!text.empty()) {
        if (!nextUtf8(text)) {
            return false;
        }
    }
    return true;
}
std::optional<std::string> decoded(std::string_view file) {
    if (file.contains('.')) {
        return {};
    }
    std::string result;
    while (!file.empty()) {
        const char c = file.front();
        file.remove_prefix(1);
        if (c != '%') {
            result += c;
            continue;
        }
        if (file.size() < 2) {
            return {};
        }
        uint8_t byte = 0;
        auto end = file.data() + 2;
        auto parsed = std::from_chars(file.data(), end, byte, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            return {};
        }
        result += char(byte);
        file.remove_prefix(2);
    }
    if (!validUtf8(result)) {
        return {};
    }
    return result;
}
std::string folder(std::string_view slot) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (uint8_t c : slot) {
        hash = (hash ^ c) * 0x100000001b3ULL;
    }
    return std::format("{}~{:016x}", encoded(slot).substr(0, 100), hash);
}
void directory(const fs::path& path) {
    if (!fs::exists(fs::symlink_status(path))) {
        fs::create_directory(path);
    }
    if (!fs::is_directory(fs::symlink_status(path))) {
        throw SaveStatus::denied;
    }
}
struct Version {
    fs::path dir;
    SlotInfo slot;
    uint64_t highest;
    fs::path file(size_t index) const {
        return dir / std::to_string(index);
    }
};
uint64_t number(std::string_view name) {
    if (name.size() < 2 || name.front() != 'v' || name[1] == '0') {
        return 0;
    }
    uint64_t value = 0;
    auto end = name.data() + name.size();
    auto result = std::from_chars(name.data() + 1, end, value);
    return result.ec == std::errc{} && result.ptr == end ? value : 0;
}
void readFile(const fs::path& path, std::span<uint8_t> data) {
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    if (!data.empty()) {
        input.read(reinterpret_cast<char*>(data.data()), data.size());
    }
}
std::vector<uint8_t> bytes(const fs::path& path, uint64_t limit) {
    if (!fs::is_regular_file(fs::symlink_status(path))) {
        throw SaveStatus::denied;
    }
    auto size = fs::file_size(path);
    if (size > limit) {
        throw SaveStatus::denied;
    }
    std::vector<uint8_t> data(size);
    readFile(path, data);
    return data;
}
std::string field(std::span<const uint8_t>& rest) {
    uint32_t length;
    if (rest.size() < sizeof(length)) {
        throw SaveStatus::denied;
    }
    std::memcpy(&length, rest.data(), sizeof(length));
    rest = rest.subspan(sizeof(length));
    if (length > rest.size()) {
        throw SaveStatus::denied;
    }
    std::string value(reinterpret_cast<const char*>(rest.data()), length);
    rest = rest.subspan(length);
    if (!validUtf8(value)) {
        throw SaveStatus::denied;
    }
    return value;
}
Version load(const fs::path& dir, uint64_t highest) {
    auto manifest = dir / "manifest";
    auto contents = bytes(manifest, maxUpdate);
    std::span<const uint8_t> fields = contents;
    struct stat status{};
    if (stat(manifest.c_str(), &status)) {
        throw SaveStatus::denied;
    }
    Version version{
        dir, {field(fields), field(fields), std::max<int64_t>(0, status.st_mtime), {}}, highest};
    uint64_t remaining = quota;
    while (!fields.empty()) {
        auto path = version.file(version.slot.blobs.size());
        if (!fs::is_regular_file(fs::symlink_status(path))) {
            throw SaveStatus::denied;
        }
        auto size = fs::file_size(path);
        if (size > remaining) {
            throw SaveStatus::denied;
        }
        remaining -= size;
        version.slot.blobs.emplace_back(field(fields), size);
    }
    return version;
}
struct Versions {
    uint64_t highest = 0;
    std::map<uint64_t, fs::path, std::greater<>> committed;
    explicit Versions(const fs::path& dir) {
        for (const auto& item : fs::directory_iterator(dir)) {
            const auto file = item.path().filename().string();
            if (file.ends_with(".new")) {
                fs::remove_all(item.path());
                continue;
            }
            const auto n = number(file);
            highest = std::max(highest, n);
            if (n && fs::is_directory(item.symlink_status())) {
                committed.emplace(n, item.path());
            }
        }
    }
};
std::optional<Version> current(const fs::path& dir) {
    auto status = fs::symlink_status(dir);
    if (!fs::exists(status)) {
        return {};
    }
    if (!fs::is_directory(status)) {
        throw SaveStatus::denied;
    }
    Versions versions(dir);
    if (versions.committed.empty()) {
        return {};
    }
    // Never discard a newer, incomplete save when falling back. Once a newer complete
    // version is visible, the older directories are leftovers from an interrupted commit.
    std::optional<Version> found;
    for (const auto& [n, path] : versions.committed) {
        if (found) {
            fs::remove_all(path);
            continue;
        }
        try {
            found = load(path, versions.highest);
        } catch (SaveStatus) { /* Incomplete manifest or missing blob. */
        }
    }
    if (!found) {
        throw SaveStatus::denied;
    }
    return found;
}
struct Record {
    uint64_t name;
    uint32_t size, padding;
    uint64_t address;
};
static_assert(sizeof(Record) == 24);
std::vector<size_t> selection(const SlotInfo& slot, const char* const* names, uint32_t count) {
    if (!names) {
        std::vector<size_t> indices(slot.blobs.size());
        std::iota(indices.begin(), indices.end(), 0);
        return indices;
    }
    std::vector<size_t> indices;
    for (uint32_t i = 0; i < count; ++i) {
        auto match = std::ranges::find(slot.blobs, GameSaves::text(names[i]),
                                       [](auto& blob) -> const auto& { return blob.first; });
        if (match == slot.blobs.end()) {
            throw SaveStatus::missing;
        }
        indices.push_back(match - slot.blobs.begin());
    }
    return indices;
}
size_t bytesNeeded(const Version& v, std::span<const size_t> indices) {
    size_t needed = indices.size() * sizeof(Record);
    for (auto index : indices) {
        auto& [name, size] = v.slot.blobs[index];
        needed += name.size() + 1 + size;
    }
    return needed;
}
// Build the whole reply before touching guest memory. Async replies retain relative offsets.
std::vector<uint8_t> layout(const Version& v, std::span<const size_t> indices, uint64_t base) {
    std::vector<uint8_t> out(bytesNeeded(v, indices));
    size_t cursor = indices.size() * sizeof(Record);
    size_t entry = 0;
    for (auto index : indices) {
        const auto& [name, size] = v.slot.blobs[index];
        auto address = base + cursor;
        Record record{address, size, 0, address + name.size() + 1};
        std::memcpy(out.data() + entry, &record, sizeof(record));
        entry += sizeof(record);
        std::memcpy(out.data() + cursor, name.c_str(), name.size() + 1);
        cursor += name.size() + 1;
        readFile(v.file(index), std::span(out).subspan(cursor, size));
        cursor += size;
    }
    if (std::getenv("MARTINI_TRACE_SAVES")) {
        std::fprintf(stderr, "XGameSave read slot=%s blobs=%zu bytes=%zu\n", v.slot.name.c_str(),
                     indices.size(), out.size());
    }
    return out;
}
SaveStatus guarded(auto operation) {
    try {
        std::lock_guard lock(accessLock);
        operation();
        return SaveStatus::ok;
    } catch (SaveStatus status) {
        return status;
    } catch (const std::system_error& e) {
        return e.code() == std::errc::no_space_on_device ? SaveStatus::storageFull
                                                         : SaveStatus::denied;
    }
}
struct Plan {
    struct Blob {
        const std::vector<uint8_t>* data;
        fs::path file;
    };
    std::map<std::string, Blob> blobs;
    uint64_t written = 0, replaced = 0;
    Plan(const std::optional<Version>& previous, const SaveChanges& changes) {
        if (previous) {
            keep(*previous, changes);
        }
        for (const auto& [key, value] : changes) {
            if (key.contains('\0')) {
                throw SaveStatus::invalidArgument;
            }
            if (value) {
                written += value->size();
                blobs.emplace(key, Blob{&*value, {}});
            }
        }
    }
    void keep(const Version& v, const SaveChanges& changes) {
        size_t index = 0;
        for (const auto& [name, size] : v.slot.blobs) {
            if (changes.contains(name)) {
                replaced += size;
            } else {
                blobs.emplace(name, Blob{nullptr, v.file(index)});
            }
            ++index;
        }
    }
};
void appendField(std::vector<uint8_t>& manifest, std::string_view text) {
    if (text.size() > maxUpdate || manifest.size() + 4 + text.size() > maxUpdate) {
        throw SaveStatus::updateTooBig;
    }
    uint32_t length = text.size();
    const auto offset = manifest.size();
    manifest.resize(offset + 4);
    std::memcpy(manifest.data() + offset, &length, 4);
    manifest.insert(manifest.end(), text.begin(), text.end());
}
void writeFile(const fs::path& path, std::span<const uint8_t> data) {
    const auto fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category());
    }
    int error = 0;
    while (!data.empty()) {
        auto n = write(fd, data.data(), data.size());
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            error = n < 0 ? errno : EIO;
            break;
        }
        data = data.subspan(n);
    }
    if (!error && fsync(fd)) {
        error = errno;
    }
    if (close(fd) && !error) {
        error = errno;
    }
    if (error) {
        throw std::system_error(error, std::generic_category());
    }
}
void writeVersion(const fs::path& staged, const Plan& plan, std::string_view name,
                  std::string_view display) {
    std::vector<uint8_t> manifest;
    appendField(manifest, name);
    appendField(manifest, display);
    size_t index = 0;
    for (auto& [key, blob] : plan.blobs) {
        appendField(manifest, key);
        auto dest = staged / std::to_string(index++);
        if (blob.data) {
            writeFile(dest, *blob.data);
        } else if (link(blob.file.c_str(), dest.c_str())) {
            writeFile(dest, bytes(blob.file, quota));
        }
    }
    writeFile(staged / "manifest", manifest);
}
void commit(const fs::path& dir, uint64_t number, const Plan& plan, std::string_view name,
            std::string_view display) {
    if (!number) {
        throw SaveStatus::denied;
    }
    auto dest = dir / std::format("v{}", number);
    auto staged = dir / std::format("v{}.new", number);
    if (!fs::create_directory(staged)) {
        throw SaveStatus::denied;
    }
    try {
        writeVersion(staged, plan, name, display);
        fs::rename(staged, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(staged, ignored);
        throw;
    }
}
fs::path migrate(const fs::path& old, const std::string& name) {
    auto dir = old.parent_path() / folder(name);
    directory(dir);
    auto version = current(dir);
    if (version && version->slot.name != name) {
        throw SaveStatus::denied;
    }
    if (!version) {
        SaveChanges blobs;
        std::string display;
        for (const auto& entry : fs::directory_iterator(old)) {
            const auto file = entry.path().filename().string();
            if (file == ".display") {
                auto data = bytes(entry.path(), maxUpdate);
                display.assign(data.begin(), data.end());
                if (!validUtf8(display)) {
                    display.clear();
                }
            } else if (auto key = decoded(file)) {
                blobs.emplace(*key, bytes(entry.path(), quota));
            }
        }
        commit(dir, 1, Plan({}, blobs), name, display);
    }
    fs::remove_all(old);
    return dir;
}
// One broken directory must not prevent recovery or enumeration of healthy neighbors.
void scanSlot(const fs::path& path, std::vector<SlotInfo>& slots) {
    try {
        if (auto v = current(path)) {
            slots.push_back(std::move(v->slot));
        }
    } catch (SaveStatus) {               /* No readable version. */
    } catch (const std::system_error&) { /* Inaccessible container. */
    }
}
std::set<fs::path> containers(const fs::path& root) {
    std::set<fs::path> paths;
    std::vector<fs::path> legacy;
    std::error_code error;
    fs::directory_iterator entry(root, error);
    for (; entry != fs::directory_iterator(); entry.increment(error)) {
        if (!fs::is_directory(entry->symlink_status(error))) {
            continue;
        }
        const auto file = entry->path().filename().string();
        if (file.ends_with(".gone")) {
            fs::remove_all(entry->path(), error);
        } else if (file.contains('~')) {
            paths.insert(entry->path());
        } else if (!file.contains('.')) {
            legacy.push_back(entry->path());
        }
    }
    // Migrate only after walking the directory so a newly committed slot isn't visited twice.
    for (const auto& old : legacy) {
        try {
            if (auto name = decoded(old.filename().string())) {
                paths.insert(migrate(old, *name));
            }
        } catch (SaveStatus) {               /* Leave the old layout for a later attempt. */
        } catch (const std::system_error&) { /* The original is kept until commit. */
        }
    }
    return paths;
}
std::vector<SlotInfo> catalog(const fs::path& root) {
    std::vector<SlotInfo> slots;
    for (const auto& path : containers(root)) {
        scanSlot(path, slots);
    }
    std::ranges::sort(slots, {}, &SlotInfo::name);
    return slots;
}
uint64_t available(const fs::path& root) {
    uint64_t remaining = quota;
    for (const auto& item : catalog(root)) {
        remaining -= std::min(item.size(), remaining);
    }
    return remaining;
}
// A replacement releases quota immediately, but the two versions coexist on disk until rename.
constexpr SaveStatus spaceFor(uint64_t written, uint64_t replaced, uint64_t left, uint64_t free) {
    if (written > maxUpdate) {
        return SaveStatus::updateTooBig;
    }
    if (written > left + replaced) {
        return SaveStatus::quotaExceeded;
    }
    return written > free ? SaveStatus::storageFull : SaveStatus::ok;
}
static_assert(spaceFor(2, 0, quota, 1) == SaveStatus::storageFull);
static_assert(spaceFor(2, 0, 1, 100) == SaveStatus::quotaExceeded);
static_assert(spaceFor(1, 1, 0, 100) == SaveStatus::ok);
static_assert(spaceFor(1, 0, quota, 1) == SaveStatus::ok);
static_assert(spaceFor(maxUpdate + 1, 0, quota, quota) == SaveStatus::updateTooBig);
} // namespace
uint64_t SlotInfo::size() const {
    uint64_t total = 0;
    for (auto& item : blobs) {
        total += item.second;
    }
    return total;
}
GameSaves::GameSaves(const fs::path& title, std::string_view config) {
    std::lock_guard lock(accessLock);
    root_ = title;
    if (!root_.parent_path().empty()) {
        fs::create_directories(root_.parent_path());
    }
    directory(root_);
    directory(root_ /= "saves");
    directory(root_ /= "0009000000000001");
    directory(root_ /= encoded(config.empty() ? "default" : config));
    catalog(root_);
}
bool GameSaves::valid(std::string_view name) {
    const auto at = name.rfind('/') + 1;
    const auto file = name.substr(at);
    auto inPath = [](char c) { return plain(c) || c == '/'; };
    auto inFile = [](char c) { return plain(c) || c == '.' || c == '-'; };
    return name.size() <= 256 && !file.empty() && !file.ends_with('.') && !file.contains("..") &&
           std::ranges::all_of(name.substr(0, at), inPath) && std::ranges::all_of(file, inFile);
}
std::string GameSaves::text(const char* value) {
    std::string_view rest(value ? value : "");
    const char* start = rest.data();
    std::string result;
    while (!rest.empty()) {
        auto first = rest.data();
        if (!nextUtf8(rest)) {
            result.append(start, first);
            result += "\xef\xbf\xbd";
            start = rest.data();
        }
    }
    result.append(start, rest.data());
    return result;
}
std::optional<SlotInfo> GameSaves::info(std::string_view name) const {
    std::optional<SlotInfo> slot;
    guarded([&] {
        auto v = current(root_ / folder(name));
        if (v && v->slot.name == name) {
            slot = std::move(v->slot);
        }
    });
    return slot;
}
std::vector<SlotInfo> GameSaves::list() const {
    std::lock_guard lock(accessLock);
    return catalog(root_);
}
uint64_t GameSaves::remaining() const {
    std::lock_guard lock(accessLock);
    std::error_code error;
    return std::min<uint64_t>(available(root_), fs::space(root_, error).available);
}
SaveStatus GameSaves::read(std::string_view name, const char* const* requested, uint32_t& count,
                           std::span<uint8_t> buffer) const {
    if (!valid(name)) {
        return SaveStatus::invalidName;
    }
    return guarded([&] {
        auto v = current(root_ / folder(name));
        if (!v || v->slot.name != name) {
            throw SaveStatus::missing;
        }
        auto indices = selection(v->slot, requested, count);
        auto reply = layout(*v, indices, reinterpret_cast<uint64_t>(buffer.data()));
        if (!buffer.data() || buffer.size() < reply.size()) {
            throw SaveStatus::bufferSmall;
        }
        std::ranges::copy(reply, buffer.begin());
        count = indices.size();
    });
}
SaveStatus GameSaves::snapshot(std::string_view name, const char* const* requested, uint32_t count,
                               std::vector<uint8_t>& data) const {
    return guarded([&] {
        auto v = current(root_ / folder(name));
        if (!v || v->slot.name != name) {
            throw SaveStatus::missing;
        }
        auto indices = selection(v->slot, requested, count);
        data = layout(*v, indices, 0);
    });
}
SaveStatus GameSaves::erase(std::string_view name) {
    if (!valid(name)) {
        return SaveStatus::invalidName;
    }
    return guarded([&] {
        auto dir = root_ / folder(name);
        auto old = current(dir);
        if (!old || old->slot.name != name) {
            return;
        }
        auto retired = dir;
        retired += ".gone";
        fs::remove_all(retired);
        fs::rename(dir, retired);
        std::error_code ignored;
        fs::remove_all(retired, ignored);
    });
}
SaveStatus GameSaves::update(std::string_view name, std::optional<std::string_view> display,
                             const SaveChanges& changes) {
    if (!valid(name)) {
        return SaveStatus::invalidName;
    }
    return guarded([&] {
        auto dir = root_ / folder(name);
        directory(dir);
        auto old = current(dir);
        if (old && old->slot.name != name) {
            throw SaveStatus::denied;
        }
        Plan plan(old, changes);
        std::error_code error;
        auto status = spaceFor(plan.written, plan.replaced, available(root_),
                               fs::space(root_, error).available);
        if (status != SaveStatus::ok) {
            throw status;
        }
        auto label =
            display.value_or(old ? std::string_view(old->slot.display) : std::string_view{});
        commit(dir, old ? old->highest + 1 : 1, plan, name, label);
        if (old) {
            std::error_code ignored;
            fs::remove_all(old->dir, ignored);
        }
    });
}
} // namespace martini::xbox
