#include "shader_pack.hpp"

#include <cstdio>
#include <format>
#include <fstream>
#include <stdexcept>

namespace {
using namespace martini::xbox;
namespace fs = std::filesystem;
using martini::shader::MetalProgram;

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}
constexpr ShaderDigest count{0xea, 0xe3, 0x49, 0x8e, 0x65, 0x53, 0xaf, 0xa8, 0xe8, 0x95, 0xba,
                             0x28, 0xf6, 0xff, 0x76, 0xc7, 0x6e, 0xd7, 0xdb, 0x26, 0xe3, 0x6a,
                             0x37, 0x94, 0x45, 0x5b, 0x22, 0xa1, 0x8a, 0x1a, 0x24, 0xa6};
constexpr ShaderPack::Threads threads{1024, 1, 1};
void testReplacement(const ShaderPack& pack) {
    require(pack.size() >= 3, "missing Leonida kernels");
    MetalProgram p;
    p.buffers = {{false, 0, 1}, {false, 96, 1}, {false, 1920, 0}, {false, 64, 1}};
    p.writableBuffers = 8;
    p.formatted = 4;
    p.source =
        "// preamble\nkernel void guest_compute(constant uint4* ranges [[buffer(30)]]){original;}";
    auto before = p.source;
    auto replacement = pack.replace(count, threads, p);
    require(replacement && replacement->buffers == p.buffers && replacement->writableBuffers == 8,
            "changed argument layout");
    require(replacement->source.starts_with(before.substr(0, before.find('{') + 1)) &&
                !replacement->source.contains("original;") &&
                replacement->source.contains("simd_sum") && p.source == before,
            "body substitution or cache isolation");
    auto other = count;
    other.back() ^= 1;
    require(!pack.replace(other, threads, p), "prefix match");
    require(!pack.replace(count, {32, 32, 1}, p), "wrong group shape");
    auto fallback = [&](auto change) {
        auto wrong = p;
        change(wrong);
        require(!pack.replace(count, threads, wrong), "incompatible layout accepted");
    };
    fallback([](auto& x) { x.writableBuffers = 1; });
    fallback([](auto& x) { x.formatted = 0; });
    fallback([](auto& x) { x.buffers[1].offset += 16; });
    fallback([](auto& x) { x.buffers[0].slot = 0; });
    fallback([](auto& x) { x.buffers[2].heap = true; });
    fallback([](auto& x) { x.groupsPerDispatch = 2; });
    fallback([](auto& x) { x.heapTextures.emplace_back(); });
    fallback([](auto& x) { x.memoryInputs.push_back(1); });
    fallback([](auto& x) { x.source = "MTLB"; });
    fallback([](auto& x) { x.source.insert(x.source.find("constant"), "uint3 dispatchCount,"); });
}
void testTexture(const fs::path& folder) {
    MetalProgram p;
    p.images = {{{false, 96, 1}, 1, false, true}};
    p.source = "kernel void guest_compute(texture2d<float> tex0 [[texture(0)]]){original;}";
    std::string digest;
    for (auto byte : computeInterfaceKey(p)) {
        std::format_to(std::back_inserter(digest), "{:02x}", byte);
    }
    auto manifest = std::format(
        R"({{"version":1,"kernels":[{{"shader":"{}","source":"atmosphere.metal","threads":[4,4,4],"interface":"{}"}}]}})",
        std::string(64, '0'), digest);
    auto pack = ShaderPack::parse(folder, manifest);
    auto body = pack.replace({}, {4, 4, 4}, p);
    require(body && body->images == p.images && !body->source.contains("original;"),
            "texture layout");
    p.images[0].origin.offset = 112;
    require(!pack.replace({}, {4, 4, 4}, p), "changed texture binding");
    p.images[0].origin.offset = 96;
    p.source.replace(p.source.find("texture(0)"), 10, "texture(1)");
    require(!pack.replace({}, {4, 4, 4}, p), "changed Metal signature");
}
void testManifest(const fs::path& folder) {
    std::ifstream input(folder / "pack.json");
    std::string text(std::istreambuf_iterator<char>{input}, {});
    auto rejects = [&](std::string_view from, std::string_view to) {
        auto invalid = text;
        invalid.replace(invalid.find(from), from.size(), to);
        try {
            ShaderPack::parse(folder, invalid);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("invalid manifest accepted");
    };
    rejects("{", "[");
    rejects("\"version\": 1", "\"version\": 2");
    rejects("eae3498e6553afa8", "eae3");
    rejects("065675b412c63ba9", "INVALID");
    rejects("1024", "0");
    rejects("1024", "1025");
    rejects("count.metal", "../count.metal");
    rejects("count.metal", "missing.metal");
    rejects("\"writable\": 8", "\"writable\": 16");
    rejects("\"formatted\": 4", "\"formatted\": -1");
    auto key = text.find("eae3498e6553afa8");
    rejects(text.substr(text.find("b8f3f7979d6bbc50"), 64), text.substr(key, 64));
}
} // namespace
int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected the sample pack folder");
        testReplacement(ShaderPack::load(argv[1]));
        require(ShaderPack::reconstruction(argv[1]).size() == 1, "missing temporal kernel");
        testTexture(argv[1]);
        testManifest(argv[1]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
