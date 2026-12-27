#include "root_signature.hpp"

#include "shader_translation/dxbc.hpp"

#include <cstring>
namespace martini::xbox {
namespace {
using shader::Bytes;
void require(bool valid) {
    if (!valid) {
        throw shader::Error("invalid root signature");
    }
}
void validate(uint32_t version, uint32_t count, uint32_t samplers) {
    require(version >= 1 && version <= 2 && count <= 4096 && samplers <= 2048);
}
template <size_t N> std::array<uint32_t, N> words(Bytes bytes, size_t at) {
    std::array<uint32_t, N> result;
    require(at <= bytes.size() && sizeof(result) <= bytes.size() - at);
    std::memcpy(result.data(), bytes.data() + at, sizeof(result));
    return result;
}
void append(std::vector<uint8_t>& out, const void* p, size_t count) {
    if (count) {
        require(p && count <= UINT32_MAX - out.size());
        auto bytes = static_cast<const uint8_t*>(p);
        out.insert(out.end(), bytes, bytes + count);
    }
}
void writeParameter(std::vector<uint8_t>& out, const RootParameter& p, unsigned version) {
    require(p[0] <= 4);
    if (p[0]) {
        append(out, p.data() + 2, p[0] == 1 || version == 2 ? 12 : 8);
        return;
    }
    auto count = p[2];
    auto ptr = uint64_t(p[4]) | (uint64_t(p[5]) << 32);
    require(count <= 65536);
    uint32_t table[] = {count, uint32_t(out.size() + 8)};
    append(out, table, 8);
    append(out, reinterpret_cast<const void*>(ptr), count * (version == 1 ? 20 : 24));
}
} // namespace
std::vector<uint8_t> serializeRoot(const RootDesc& desc, uint32_t version) {
    validate(version, desc.count, desc.samplerCount);
    require(!desc.count || desc.parameters);
    std::vector<uint8_t> out(24 + 12 * desc.count);
    for (size_t i = 0; i < desc.count; ++i) {
        RootParameter p;
        std::memcpy(&p, desc.parameters + i, sizeof(p));
        uint32_t entry[] = {p[0], p[6], uint32_t(out.size())};
        std::memcpy(out.data() + 24 + i * 12, entry, sizeof(entry));
        writeParameter(out, p, version);
    }
    uint32_t header[] = {version,           desc.count,           24,
                         desc.samplerCount, uint32_t(out.size()), desc.flags & 0xffffff};
    std::memcpy(out.data(), header, sizeof(header));
    append(out, desc.samplers, desc.samplerCount * sizeof(StaticSampler));
    return out;
}
void RootSignature::parameter(Bytes bytes, size_t offset, uint32_t version, RootParameter& out) {
    auto [kind, visibility, body] = words<3>(bytes, offset);
    require(kind <= 4);
    out[0] = kind;
    out[6] = visibility;
    if (kind) {
        auto [reg, space] = words<2>(bytes, body);
        out[2] = reg;
        out[3] = space;
        if (kind == 1 || version == 2) {
            auto value = words<3>(bytes, body)[2];
            if (kind == 1) {
                out[4] = value;
            }
        }
        return;
    }
    auto [count, start] = words<2>(bytes, body);
    size_t stride = version == 1 ? 20 : 24;
    require(ranges_.size() + count <= bytes.size() / stride);
    out[2] = count;
    out[4] = ranges_.size();
    for (size_t i = 0; i < count; ++i) {
        auto at = start + i * stride;
        auto range = words<5>(bytes, at);
        if (version == 2) {
            range[4] = words<6>(bytes, at)[5];
        }
        ranges_.push_back(range);
    }
}
RootSignature::RootSignature(Bytes bytes) {
    if (bytes.size() >= 4 && !std::memcmp(bytes.data(), "DXBC", 4)) {
        auto container = shader::Container::parse(bytes);
        auto* part = container.part("RTS0");
        require(part);
        bytes = part->data;
    }
    auto [version, count, params, samplerCount, samplers, flags] = words<6>(bytes, 0);
    validate(version, count, samplerCount);
    params_.resize(count);
    for (size_t i = 0; i < count; ++i) {
        parameter(bytes, params + 12 * i, version, params_[i]);
    }
    for (size_t i = 0; i < samplerCount; ++i) {
        samplers_.push_back(words<13>(bytes, samplers + 52 * i));
    }
    for (auto& p : params_) {
        if (!p[0]) {
            auto* ptr = ranges_.empty() ? nullptr : ranges_.data() + p[4];
            std::memcpy(p.data() + 4, &ptr, sizeof(uint64_t));
        }
    }
    desc_ = {count, params_.data(), samplerCount, samplers_.data(), flags};
}
} // namespace martini::xbox
