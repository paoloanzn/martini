#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace martini::xbox {
// Values exposed at the Game Runtime interface, not POSIX error numbers.
enum class SaveStatus : uint32_t {
    ok = 0,
    invalidArgument = 0x80070057,
    invalidName = 0x80830001,
    denied = 0x80830002,
    storageFull = 0x80830003,
    updateTooBig = 0x80830005,
    quotaExceeded = 0x80830006,
    bufferSmall = 0x80830007,
    missing = 0x80830008
};
struct SlotInfo {
    std::string name, display;
    int64_t modified;
    std::vector<std::pair<std::string, uint32_t>> blobs;
    uint64_t size() const;
};
using SaveChanges = std::map<std::string, std::optional<std::vector<uint8_t>>>;
class GameSaves {
  public:
    explicit GameSaves(const std::filesystem::path& title, std::string_view config);
    static bool valid(std::string_view name);
    static std::string text(const char* value);
    std::optional<SlotInfo> info(std::string_view name) const;
    std::vector<SlotInfo> list() const;
    uint64_t remaining() const;
    // Null requested list means all blobs. An empty non-null list means none.
    SaveStatus read(std::string_view name, const char* const* requested, uint32_t& count,
                    std::span<uint8_t> buffer) const;
    SaveStatus snapshot(std::string_view name, const char* const* requested, uint32_t count,
                        std::vector<uint8_t>& data) const;
    SaveStatus erase(std::string_view name);
    SaveStatus update(std::string_view name, std::optional<std::string_view> display,
                      const SaveChanges& changes);

  private:
    std::filesystem::path root_;
};
} // namespace martini::xbox
