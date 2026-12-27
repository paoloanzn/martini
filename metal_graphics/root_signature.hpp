#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>
namespace martini::xbox {
using RootParameter = std::array<uint32_t, 8>;
using StaticSampler = std::array<uint32_t, 13>;
struct RootDesc {
    uint32_t count;
    const RootParameter* parameters;
    uint32_t samplerCount;
    const StaticSampler* samplers;
    uint32_t flags;
};
struct VersionedRoot {
    uint32_t version;
    RootDesc desc;
};
static_assert(sizeof(RootDesc) == 40 && sizeof(VersionedRoot) == 48);
std::vector<uint8_t> serializeRoot(const RootDesc& desc, uint32_t version);
class RootSignature {
  public:
    explicit RootSignature(std::span<const uint8_t> bytes);
    RootSignature(const RootSignature&) = delete;
    RootSignature& operator=(const RootSignature&) = delete;
    const RootDesc& description() const {
        return desc_;
    }

  private:
    RootDesc desc_{};
    std::vector<RootParameter> params_;
    std::vector<std::array<uint32_t, 5>> ranges_;
    std::vector<StaticSampler> samplers_;
    void parameter(std::span<const uint8_t> bytes, size_t offset, uint32_t version,
                   RootParameter& out);
};
} // namespace martini::xbox
