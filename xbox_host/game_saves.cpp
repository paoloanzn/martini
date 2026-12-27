// Versioned XGameSave storage, interoperable with BareMetalVI's xgamesave module.
#include "xbox_host/game_saves.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <format>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sys/stat.h>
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
std::vector<uint8_t> bytes(const fs::path& path, uint64_t limit) {
    if (!fs::is_regular_file(fs::symlink_status(path))) {
        throw SaveStatus::denied;
    }
    auto size = fs::file_size(path);
    if (size > limit) {
        throw SaveStatus::denied;
    }
    std::vector<uint8_t> data(size);
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    if (size) {
        input.read(reinterpret_cast<char*>(data.data()), size);
    }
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
    if (value.contains('\0')) {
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
    Version version{dir, {field(fields), field(fields), status.st_mtime, {}}, highest};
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
std::optional<Version> current(const fs::path& dir) {
    if (!fs::exists(fs::symlink_status(dir))) {
        return {};
    }
    if (!fs::is_directory(fs::symlink_status(dir))) {
        throw SaveStatus::denied;
    }
    std::map<uint64_t, fs::path, std::greater<>> versions;
    for (const auto& item : fs::directory_iterator(dir)) {
        auto n = number(item.path().filename().string());
        if (n && fs::is_directory(item.symlink_status())) {
            versions.emplace(n, item.path());
        }
    }
    if (versions.empty()) {
        return {};
    }
    for (const auto& item : versions) {
        try {
            return load(item.second, versions.begin()->first);
        } catch (SaveStatus) { /* An interrupted commit cannot eclipse an older, complete one. */
        }
    }
    throw SaveStatus::denied;
}
std::vector<SlotInfo> catalog(const fs::path& root) {
    std::vector<SlotInfo> slots;
    for (auto& entry : fs::directory_iterator(root)) {
        if (!fs::is_directory(entry.symlink_status())) {
            continue;
        }
        try {
            auto v = current(entry.path());
            if (v && entry.path().filename() == folder(v->slot.name)) {
                slots.push_back(std::move(v->slot));
            }
        } catch (SaveStatus) { /* Corrupt containers do not hide healthy neighbors. */
        }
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
        if (!names[i]) {
            throw SaveStatus::invalidArgument;
        }
        auto match = std::ranges::find(slot.blobs, std::string_view(names[i]),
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
void copyBlobs(const Version& v, std::span<const size_t> indices, std::span<uint8_t> out,
               uint64_t base) {
    size_t cursor = indices.size() * sizeof(Record);
    if (out.size() < bytesNeeded(v, indices)) {
        throw SaveStatus::bufferSmall;
    }
    size_t entry = 0;
    for (auto index : indices) {
        const auto& [name, size] = v.slot.blobs[index];
        auto address = base + cursor;
        Record record{address, size, 0, address + name.size() + 1};
        std::memcpy(out.data() + entry, &record, sizeof(record));
        entry += sizeof(record);
        std::memcpy(out.data() + cursor, name.c_str(), name.size() + 1);
        cursor += name.size() + 1;
        auto data = bytes(v.file(index), size);
        if (data.size() != size) {
            throw SaveStatus::denied;
        }
        if (size) {
            std::memcpy(out.data() + cursor, data.data(), size);
            cursor += size;
        }
    }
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
        if (written > maxUpdate) {
            throw SaveStatus::updateTooBig;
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
void writeField(std::ofstream& file, std::string_view text) {
    if (text.size() > maxUpdate || text.contains('\0')) {
        throw SaveStatus::invalidArgument;
    }
    uint32_t length = text.size();
    file.write(reinterpret_cast<const char*>(&length), 4);
    if (length) {
        file.write(text.data(), length);
    }
}
void writeVersion(const fs::path& staged, const Plan& plan, std::string_view name,
                  std::string_view display) {
    std::ofstream manifest(staged / "manifest", std::ios::binary);
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    writeField(manifest, name);
    writeField(manifest, display);
    size_t index = 0;
    for (auto& [key, blob] : plan.blobs) {
        writeField(manifest, key);
        auto dest = staged / std::to_string(index++);
        if (blob.data) {
            std::ofstream file(dest, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            if (!blob.data->empty()) {
                file.write(reinterpret_cast<const char*>(blob.data->data()), blob.data->size());
            }
            file.close();
        } else {
            fs::create_hard_link(blob.file, dest);
        }
    }
    if (manifest.tellp() > static_cast<std::streamoff>(maxUpdate)) {
        throw SaveStatus::updateTooBig;
    }
    manifest.close();
}
void commit(const fs::path& dir, uint64_t number, const Plan& plan, std::string_view name,
            std::string_view display) {
    if (!number) {
        throw SaveStatus::denied;
    }
    auto dest = dir / std::format("v{}", number);
    std::string path = (dir / "stage.XXXXXXXX").string();
    if (!mkdtemp(path.data())) {
        throw SaveStatus::denied;
    }
    try {
        writeVersion(path, plan, name, display);
        fs::rename(path, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(path, ignored);
        throw;
    }
}
} // namespace
uint64_t SlotInfo::size() const {
    uint64_t total = 0;
    for (auto& item : blobs) {
        total += item.second;
    }
    return total;
}
GameSaves::GameSaves(const fs::path& title, std::string_view config) {
    root_ = title;
    directory(root_);
    directory(root_ /= "saves");
    directory(root_ /= "0009000000000001");
    directory(root_ /= encoded(config.empty() ? "default" : config));
}
bool GameSaves::valid(std::string_view name) {
    const auto at = name.rfind('/') + 1;
    const auto file = name.substr(at);
    auto inPath = [](char c) { return plain(c) || c == '/'; };
    auto inFile = [](char c) { return plain(c) || c == '.' || c == '-'; };
    return name.size() <= 256 && !file.empty() && !file.ends_with('.') && !file.contains("..") &&
           std::ranges::all_of(name.substr(0, at), inPath) && std::ranges::all_of(file, inFile);
}
std::vector<SlotInfo> GameSaves::list() const {
    std::lock_guard lock(accessLock);
    return catalog(root_);
}
uint64_t GameSaves::remaining() const {
    std::lock_guard lock(accessLock);
    return std::min<uint64_t>(available(root_), fs::space(root_).available);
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
        if (!buffer.data()) {
            throw SaveStatus::bufferSmall;
        }
        copyBlobs(*v, indices, buffer, reinterpret_cast<uint64_t>(buffer.data()));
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
        data.resize(bytesNeeded(*v, indices));
        copyBlobs(*v, indices, data, 0);
    });
}
SaveStatus GameSaves::erase(std::string_view name) {
    if (!valid(name)) {
        return SaveStatus::invalidName;
    }
    return guarded([&] {
        auto dir = root_ / folder(name);
        auto old = current(dir);
        if (!old) {
            return;
        }
        if (old->slot.name != name) {
            throw SaveStatus::denied;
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
        if (plan.written > available(root_) + plan.replaced) {
            throw SaveStatus::quotaExceeded;
        }
        if (plan.written > fs::space(root_).available) {
            throw SaveStatus::storageFull;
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
