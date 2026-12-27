#include "pipeline_shaders.hpp"

#include "resource_footprints.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstring>
#include <format>
#include <fstream>
#include <llvm-c/blake3.h>
#include <unistd.h>
namespace martini::xbox {
FrameBudget::Duration FrameBudget::left(uint64_t frame, uint64_t now, Duration limit) {
    if (!started_ || frame_ != frame) {
        frame_ = frame;
        started_ = now;
        crashed_ = false;
    }
    auto elapsed = now - std::min(now, *started_);
    if (crashed_ || limit.count() <= 0 || elapsed >= uint64_t(limit.count())) {
        return Duration::zero();
    }
    return limit - Duration(elapsed);
}
void FrameBudget::spend(uint64_t frame, uint64_t now) {
    left(frame, now);
    crashed_ = true;
}
bool FirstBinds::add(std::string_view hash) {
    if (known_.size() == 16384 || !RetainedShaders::valid(hash)) {
        return false;
    }
    if (!known_.emplace(hash).second) {
        return false;
    }
    order_.append(hash).push_back('\n');
    return true;
}
void FirstBinds::parse(std::string_view text) {
    constexpr std::string_view spaces = " \t\r\v\f";
    while (!text.empty()) {
        auto end = text.find('\n');
        auto line = text.substr(0, end);
        auto start = line.find_first_not_of(spaces);
        if (start != line.npos) {
            add(line.substr(start, line.find_last_not_of(spaces) - start + 1));
        }
        text.remove_prefix(end == text.npos ? text.size() : end + 1);
    }
    written_ = size();
}
std::optional<std::string> FirstBinds::due(bool flush) {
    if (size() < written_ + (flush ? 1 : 64)) {
        return std::nullopt;
    }
    written_ = size();
    return order_;
}
namespace fs = std::filesystem;
std::string RetainedShaders::hash(shader::Bytes bytes) {
    llvm_blake3_hasher state;
    llvm_blake3_hasher_init(&state);
    llvm_blake3_hasher_update(&state, bytes.data(), bytes.size());
    uint64_t key = 0;
    llvm_blake3_hasher_finalize(&state, reinterpret_cast<uint8_t*>(&key), sizeof(key));
    return std::format("{:016x}", std::byteswap(key));
}
bool RetainedShaders::valid(std::string_view name) {
    return name.size() == 16 &&
           std::ranges::all_of(name, [](unsigned char ch) { return std::isxdigit(ch); });
}
std::vector<uint8_t> RetainedShaders::read(const Path& file) {
    std::error_code ec;
    auto size = fs::file_size(file, ec);
    if (ec || !size || size > 64ull * 1024 * 1024 || !valid(file.filename().string())) {
        return {};
    }
    std::ifstream input(file, std::ios::binary);
    std::vector<uint8_t> bytes(size);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), size) || input.peek() != EOF ||
        hash(bytes) != file.filename().string()) {
        return {};
    }
    return bytes;
}
void RetainedShaders::keep(shader::Bytes bytes) const {
    if (directory.empty() || bytes.empty()) {
        return;
    }
    auto location = directory / "containers";
    auto file = location / hash(bytes);
    std::error_code ec;
    fs::last_write_time(file, fs::file_time_type::clock::now(), ec);
    if (!ec) {
        return;
    }
    fs::create_directories(location, ec);
    if (ec) {
        return;
    }
    auto temporary = file;
    temporary += std::format(".{}.tmp", getpid());
    std::ofstream out(temporary, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    out.close();
    if (out) {
        fs::rename(temporary, file, ec);
    }
    if (!out || ec) {
        fs::remove(temporary, ec);
    }
}
std::vector<RetainedShaders::Path> RetainedShaders::kept() const {
    std::vector<Path> paths;
    if (!directory.empty()) {
        std::error_code ec;
        for (fs::directory_iterator it(directory / "containers", ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            auto& path = it->path();
            if (valid(path.filename().string())) {
                paths.push_back(path);
            }
        }
        std::ranges::sort(paths);
    }
    return paths;
}
void RetainedShaders::link(const Pair& pair) const {
    auto& [mesh, pixel] = pair;
    if (directory.empty() || !valid(mesh) || (pixel && !valid(*pixel))) {
        return;
    }
    auto folder = directory / "linked-pairs";
    auto file = folder / (mesh + "-" + pixel.value_or("none"));
    std::error_code ec;
    fs::create_directories(folder, ec);
    if (!ec && std::ofstream(file, std::ios::app)) {
        fs::last_write_time(file, fs::file_time_type::clock::now(), ec);
    }
}
std::vector<RetainedShaders::Pair> RetainedShaders::pairs() const {
    std::vector<Pair> links;
    if (directory.empty()) {
        return links;
    }
    std::error_code ec;
    for (fs::directory_iterator it(directory / "linked-pairs", ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        auto name = it->path().filename().string();
        if (name.find('-') != 16) {
            continue;
        }
        auto mesh = name.substr(0, 16), pixel = name.substr(17);
        if (valid(mesh) && (pixel == "none" || valid(pixel))) {
            links.emplace_back(mesh, pixel == "none" ? std::nullopt : std::optional(pixel));
        }
    }
    std::ranges::sort(links);
    return links;
}
std::vector<uint8_t> computeContainer(std::span<const Bytecode, 4> codes, shader::Bytes root) {
    constexpr uint32_t kinds[] = {0, 1, 6, 7, 0x30535452}; // RTS0
    uint32_t count = 4 + !root.empty();
    std::vector<uint8_t> payload(16 + 16 * count);
    for (uint32_t i = 0; i < count; ++i) {
        auto part = i == 4 ? Bytecode{root.data(), root.size()} : codes[i];
        if (!part.data || !part.size || part.size > (1u << 22)) {
            throw shader::Error("bad compute record");
        }
        payload.resize((payload.size() + 15) & ~size_t(15));
        uint32_t entry[] = {kinds[i], uint32_t(payload.size()), uint32_t(part.size), 0};
        std::memcpy(payload.data() + 16 + i * 16, entry, sizeof(entry));
        payload.insert(payload.end(), part.data, part.data + part.size);
    }
    uint32_t header[] = {0x58505346, 1, count, uint32_t(payload.size())}; // FSPX
    std::memcpy(payload.data(), header, sizeof(header));
    return shader::build(std::array{shader::Part{"ACCC", payload}});
}
PipelineShader::PipelineShader(shader::Bytes bytes) : container(bytes.begin(), bytes.end()) {
    auto parsed = shader::Container::parse(bytes);
    auto* part = parsed.part("DXIL");
    if (!part) {
        part = parsed.part("ACCC");
    }
    if (!part) {
        throw shader::Error("missing shader payload");
    }
    // Validate the container now. The title creates tens of thousands of
    // pipelines; only the stages bound for actual work need register analysis.
    stages = shader::nativeStages(parsed, part->data);
    if (stages.empty()) {
        throw shader::Error("missing native stages");
    }
}
std::shared_ptr<const PipelineShader> ShaderCache::lookup(size_t hash, shader::Bytes bytes) {
    auto [first, last] = cache_.equal_range(hash);
    while (first != last) {
        auto shader = first->second.lock();
        if (!shader) {
            first = cache_.erase(first);
            continue;
        }
        if (std::ranges::equal(shader->container, bytes)) {
            return shader;
        }
        ++first;
    }
    return {};
}
std::shared_ptr<const PipelineShader> ShaderCache::load(Bytecode code) {
    if (!code.data || !code.size || code.size > (256ULL << 20)) {
        throw shader::Error("invalid shader size");
    }
    shader::Bytes bytes{code.data, code.size};
    auto hash =
        std::hash<std::string_view>{}({reinterpret_cast<const char*>(code.data), code.size});
    {
        std::scoped_lock guard(lock_);
        if (auto found = lookup(hash, bytes)) {
            return found;
        }
    }
    auto shader = std::make_shared<PipelineShader>(bytes);
    std::scoped_lock guard(lock_);
    if (auto found = lookup(hash, bytes)) {
        return found;
    }
    cache_.emplace(hash, shader);
    return shader;
}
} // namespace martini::xbox

namespace martini::xbox {
namespace {
template <class T = uint32_t> T field(const uint8_t* bytes, size_t offset) {
    T value;
    std::memcpy(&value, bytes + offset, sizeof(T));
    return value;
}
uint32_t pcFormat(uint32_t f) {
    return f >= 118 && f <= 120 ? f - 98 : f;
}
} // namespace
void GraphicsSettings::inputLayout(const uint8_t* data, uint32_t count) {
    if (count > 4096 || (count && !data)) {
        throw shader::Error("invalid pipeline inputs");
    }
    std::array<uint32_t, 32> next{};
    inputs.clear();
    for (size_t i = 0; i < count; ++i) {
        auto* e = data + 32 * i;
        auto* name = field<const char*>(e, 0);
        if (!name) {
            continue;
        }
        auto slot = std::min(31u, field(e, 16));
        auto format = pcFormat(field(e, 12));
        auto size = copyElement(format).bytes;
        auto a = std::clamp(size, 1u, 4u);
        uint64_t offset = field(e, 20);
        if (offset == UINT32_MAX) {
            offset = (uint64_t(next[slot]) + a - 1) / a * a;
        }
        if (offset + size > UINT32_MAX) {
            throw shader::Error("pipeline input offset overflow");
        }
        next[slot] = offset + size;
        inputs.push_back(
            {name, field(e, 8), format, slot, uint32_t(offset), field(e, 24), field(e, 28)});
    }
}
void GraphicsSettings::read(unsigned kind, shader::Bytes data) {
    auto* p = data.data();
    switch (kind) {
    case 8:
        std::memcpy(blend.data(), p, sizeof(blend));
        break;
    case 9:
        sampleMask = field(p, 0);
        break;
    case 10:
        std::memcpy(raster.data(), p, sizeof(raster));
        break;
    case 11:
    case 21:
        std::memcpy(depth.data(), p, kind == 11 ? 52 : 56);
        break;
    case 12:
        inputLayout(field<const uint8_t*>(p, 4), field(p, 12));
        break;
    case 14:
        topology = field(p, 0);
        break;
    case 15:
        colorCount = std::min(field(p, 32), 8u);
        for (size_t i = 0; i < colorCount; ++i) {
            colors[i] = pcFormat(field(p, i * 4));
        }
        break;
    case 16:
        depthFormat = pcFormat(field(p, 0));
        break;
    case 17:
        samples = std::max(field(p, 0), 1u);
        quality = field(p, 4);
        break;
    }
}
static unsigned streamStage(unsigned kind) {
    // Compute uses the first slot. The console numbers amplification and
    // mesh 23 and 24, after the five standard graphics stages.
    if (kind == 6) {
        return 0;
    }
    return kind >= 23 ? kind - 18 : kind - 1;
}
PipelineStream::PipelineStream(shader::Bytes stream) {
    constexpr size_t sizes[] = {16, 24, 24, 24, 24, 24, 24, 40, 336, 8,  48, 56, 24,
                                8,  8,  40, 8,  16, 8,  24, 8,  64,  32, 24, 24};
    // pipeline.rs::read_stream keeps the complete prefix. An unknown console
    // extension has no known size, so there is no safe next record to parse.
    while (stream.size() >= 8) {
        auto kind = field(stream.data(), 0);
        if (kind >= std::size(sizes) || sizes[kind] > stream.size()) {
            break;
        }
        auto bytes = stream.first(sizes[kind]);
        stream = stream.subspan(bytes.size());
        if (!kind) {
            root = field<void*>(bytes.data(), 8);
        } else if (kind <= 6 || kind >= 23) {
            auto index = streamStage(kind);
            codes[index] = field<Bytecode>(bytes.data(), 8);
            compute |= kind == 6 && codes[index].size != 0;
        } else {
            settings.read(kind, bytes.subspan(4));
        }
    }
}
} // namespace martini::xbox
namespace martini::xbox {
namespace {
void decodeBlend(uint32_t* target, uint32_t reg, uint32_t mask) {
    target[9] = mask & 15;
    if (!(reg & (1u << 30))) {
        return;
    }
    auto alpha = reg & (1u << 29) ? reg >> 16 : reg;
    constexpr uint32_t ops[] = {1, 2, 4, 5, 3, 0, 0, 0};
    target[0] = 1;
    auto set = [](uint32_t* t, uint32_t r, const uint32_t* op) {
        t[0] = (r & 31) + 1;
        t[1] = ((r >> 8) & 31) + 1;
        t[2] = op[(r >> 5) & 7];
    };
    set(target + 2, reg, ops);
    set(target + 5, alpha, ops);
}
void decodeDepth(uint32_t* target, uint32_t depth, uint32_t stencil, uint32_t mask) {
    target[0] = (depth >> 1) & 1;
    target[1] = (depth >> 2) & 1;
    target[2] = ((depth >> 4) & 7) + 1;
    target[3] = depth & 1;
    target[4] = (mask >> 8) & 65535;
    for (int face = 0; face < 2; ++face) {
        bool back = face && (depth & 128);
        auto ops = stencil >> (back ? 12 : 0);
        auto* p = target + 5 + 4 * face;
        constexpr unsigned table[] = {1, 2, 1, 3, 3, 4, 5, 6, 7, 8, 1, 1, 1, 1, 1, 1};
        p[0] = table[ops & 15];
        p[1] = table[(ops >> 8) & 15];
        p[2] = table[(ops >> 4) & 15];
        p[3] = ((depth >> (back ? 20 : 8)) & 7) + 1;
    }
}
uint32_t registerAt(shader::Bytes image, size_t offset) {
    return image.size() >= offset + 4 ? field(image.data(), offset) : 0;
}
} // namespace
void GraphicsSettings::registers(shader::Bytes image) {
    raster[1] = 1;
    depth[2] = 4;
    auto version = registerAt(image, 4);
    if (version != 4 && version != 6) {
        throw shader::Error("unknown graphics register layout");
    }
    size_t at = version == 4 ? 0xd0 : 0x124;
    if (registerAt(image, at + 32) != UINT32_MAX) {
        throw shader::Error("incomplete graphics register layout");
    }
    auto reg = [&](size_t back) { return registerAt(image, at - back); };
    auto mode = reg(0x30);
    raster[1] = 1 + (mode & 3);
    raster[2] = !(mode & 4);
    if (mode & 2048) {
        auto bias = std::bit_cast<float>(reg(0x1c));
        if (bias >= -2147483648.f && bias < 2147483648.f) {
            raster[3] = int32_t(bias);
        }
        raster[4] = reg(0x24);
        raster[5] = std::bit_cast<uint32_t>(std::bit_cast<float>(reg(0x20)) / 16.f);
    }
    decodeDepth(depth.data(), reg(0x18), reg(0x14), reg(0x10));
    blend[1] = 1;
    for (size_t i = 0; i < 8; ++i) {
        decodeBlend(blend.data() + 2 + 10 * i, registerAt(image, at + 4 * i), reg(4) >> (4 * i));
    }
}
std::vector<uint8_t> graphicsContainer(bool pixel, shader::Bytes code, shader::Bytes meta,
                                       shader::Bytes image, shader::Bytes root) {
    std::vector<uint8_t> part;
    auto word = [&](uint32_t v) {
        auto p = reinterpret_cast<const uint8_t*>(&v);
        part.insert(part.end(), p, p + 4);
    };
    word(0x47505346);
    word(pixel);
    word(code.size());
    word(meta.size());
    part.insert(part.end(), code.begin(), code.end());
    part.insert(part.end(), meta.begin(), meta.end());
    bool old = registerAt(image, 4) == 4;
    auto mask = pixel ? registerAt(image, old ? 0x58 : 0xac) : 0;
    auto users = pixel ? (registerAt(image, old ? 0x3c : 0x50) >> 1) & 31 : 0;
    if (mask > 65535) {
        mask = 0;
    }
    if (mask || users || !root.empty()) {
        word(mask);
    }
    if (users || !root.empty()) {
        word(users);
    }
    if (!root.empty()) {
        part.insert(part.end(), root.begin(), root.end());
        word(root.size());
        word(0x30535452);
    }
    return shader::build(std::array{shader::Part{"ACCC", part}});
}
} // namespace martini::xbox
