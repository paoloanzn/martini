#include "shader_pack.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <llvm/Support/JSON.h>
#include <llvm/Support/SHA256.h>

namespace martini::xbox {
namespace {
namespace fs = std::filesystem;
using namespace llvm::json;
using Failure = std::runtime_error;

std::string readSource(const fs::path& file) {
    if (!fs::is_regular_file(fs::symlink_status(file))) {
        throw Failure("expected a regular file: " + file.filename().string());
    }
    auto size = fs::file_size(file);
    if (!size || size > 256 * 1024) {
        throw Failure("expected 1–262144 bytes in " + file.filename().string());
    }
    std::ifstream input(file, std::ios::binary);
    std::string source(size, 0);
    if (!input.read(source.data(), size) || source.contains('\0') || !isUTF8(source)) {
        throw Failure("cannot read UTF-8 from " + file.filename().string());
    }
    return source;
}
std::string field(const Object& row, llvm::StringRef key) {
    auto value = row.getString(key);
    if (!value || value->empty() || value->contains('\0')) {
        throw Failure("missing or invalid " + key.str());
    }
    return value->str();
}
ShaderDigest fullDigest(std::string_view text) {
    ShaderDigest key{};
    if (text.size() != key.size() * 2 || text.find_first_not_of("0123456789abcdef") != text.npos) {
        throw Failure("shader requires 64 lowercase hex digits");
    }
    auto at = text.data();
    for (auto& byte : key) {
        std::from_chars(at, at + 2, byte, 16);
        at += 2;
    }
    return key;
}
std::string hex(const ShaderDigest& key) {
    std::string text;
    for (auto byte : key) {
        std::format_to(std::back_inserter(text), "{:02x}", byte);
    }
    return text;
}
uint32_t number(const Value& value) {
    auto n = value.getAsInteger();
    if (!n || *n < 0 || *n > UINT32_MAX) {
        throw Failure("expected an unsigned 32-bit integer");
    }
    return uint32_t(*n);
}
uint64_t mask(const Object& row, llvm::StringRef key, size_t count) {
    auto bits = row.getInteger(key);
    if (!bits || *bits < 0 || (uint64_t(*bits) >> count)) {
        throw Failure("invalid buffer mask " + key.str());
    }
    return *bits;
}
ShaderPack::Threads group(const Object& row) {
    auto* a = row.getArray("threads");
    if (!a || a->size() != 3) {
        throw Failure("threads needs three dimensions");
    }
    ShaderPack::Threads threads{};
    uint32_t lanes = 1;
    for (size_t i = 0; i < threads.size(); ++i) {
        auto n = number((*a)[i]);
        if (!n || n > 1024 / lanes) {
            throw Failure("expected 1–1024 threads");
        }
        threads[i] = n;
        lanes *= n;
    }
    return threads;
}
std::vector<shader::BufferBinding> bindings(const Object& row) {
    auto* a = row.getArray("buffers");
    if (!a || a->empty() || a->size() > 28) {
        throw Failure("expected 1–28 buffer views");
    }
    std::vector<shader::BufferBinding> result;
    for (auto& entry : *a) {
        auto* pair = entry.getAsArray();
        if (!pair || pair->size() != 2) {
            throw Failure("expected [table, byte offset]");
        }
        result.push_back({false, number((*pair)[1]), number((*pair)[0])});
    }
    return result;
}
bool directBuffers(const shader::MetalProgram& p) {
    if (p.groupsPerDispatch != 1 || p.buffers.empty() || p.buffers.size() > 28 || p.bufferTable ||
        p.needsRoots() || p.globalMemory || p.atomicLocks || p.checksLightness ||
        !p.images.empty() || !p.samplers.empty() || !p.querySources.empty()) {
        return false;
    }
    if (!p.bufferGuards.empty() || p.heapBuffers || p.heapSamplers || !p.heapTextures.empty() ||
        p.imageWords || p.typedUnchecked || p.fixedReads || !p.referenceSource.empty()) {
        return false;
    }
    return std::ranges::all_of(p.buffers, [](const shader::BufferBinding& b) {
        return b == shader::BufferBinding{false, b.offset, b.slot};
    });
}
// Restrict the replacement to an entry body. A trusted pack can use existing
// typed view helpers but cannot select a different argument list by accident.
size_t bodyStart(const shader::MetalProgram& program) {
    constexpr std::string_view entry = "kernel void guest_compute(";
    auto at = program.source.find(entry);
    if (at == std::string::npos || program.groupsPerDispatch != 1 || program.checksLightness ||
        !program.referenceSource.empty() || !program.querySources.empty() ||
        program.typedUnchecked || program.fixedReads) {
        return 0;
    }
    auto brace = program.source.find('{', at);
    if (brace == std::string::npos) {
        return 0;
    }
    auto signature = std::string_view(program.source).substr(at, brace - at);
    if (signature.contains("dispatchCount")) {
        return 0;
    }
    return brace + 1;
}
std::string kernelBody(const fs::path& directory, const std::string& name) {
    fs::path path(name);
    if (path.filename() != path || path.extension() != ".metal") {
        throw Failure("source must name a .metal file beside pack.json");
    }
    auto body = readSource(directory / path);
    if (body.contains('#') || body.contains("kernel void") ||
        body.find_first_not_of(" \n\r\t") == body.npos) {
        throw Failure("expected a Metal function body in " + name);
    }
    return body;
}
} // namespace

ShaderPack ShaderPack::parse(const fs::path& directory, std::string_view manifest) {
    auto value = llvm::json::parse(manifest);
    if (!value) {
        throw Failure(llvm::toString(value.takeError()));
    }
    auto* root = value->getAsObject();
    auto* list = root ? root->getArray("kernels") : nullptr;
    if (!list || root->size() != 2 || root->getInteger("version") != 1 || list->empty() ||
        list->size() > 256) {
        throw Failure("expected a version 1 pack with 1–256 kernels");
    }
    ShaderPack pack;
    for (auto& element : *list) {
        auto* row = element.getAsObject();
        if (!row || row->size() != (row->get("interface") ? 4u : 6u)) {
            throw Failure("invalid kernel fields");
        }
        auto digest = fullDigest(field(*row, "shader"));
        Kernel k;
        k.name = field(*row, "source");
        k.threads = group(*row);
        if (row->get("interface")) {
            k.interface = fullDigest(field(*row, "interface"));
        } else {
            k.buffers = bindings(*row);
            k.writable = mask(*row, "writable", k.buffers.size());
            k.formatted = mask(*row, "formatted", k.buffers.size());
        }
        k.body = kernelBody(directory, k.name);
        if (!pack.kernels.emplace(digest, std::move(k)).second) {
            throw Failure("duplicate shader " + hex(digest));
        }
    }
    return pack;
}
ShaderPack ShaderPack::load(const fs::path& directory) {
    return parse(directory, readSource(directory / "pack.json"));
}
// Intentional visual changes have a separate manifest and an explicit
// runtime selector. They do not participate in byte-equivalence checks.
ShaderPack ShaderPack::reconstruction(const fs::path& directory) {
    auto pack = parse(directory, readSource(directory / "temporal.json"));
    if (pack.size() != 1 || !pack.kernels.begin()->second.interface) {
        throw Failure("temporal.json requires one kernel with a complete interface digest");
    }
    return pack;
}
const ShaderPack& ShaderPack::selected() {
    // All pipeline preparation threads see one immutable snapshot per launch.
    static const ShaderPack pack = [] {
        auto* directory = std::getenv("MARTINI_SHADER_PACK");
        if (directory && *directory) {
            try {
                auto selected = load(directory);
                std::fprintf(stderr, "shader pack: loaded=%zu folder=%s\n", selected.size(),
                             directory);
                return selected;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "shader pack: rejected, using translation: %.240s\n",
                             e.what());
            }
        }
        return ShaderPack{};
    }();
    return pack;
}
// Record the actual snapshot used to build the pipeline so edited kernels
// cannot inherit a positive verification from an older capture.
std::string ShaderPack::sourceHash(const ShaderDigest& key) const {
    const auto& text = kernels.at(key).body;
    return hex(llvm::SHA256::hash({reinterpret_cast<const uint8_t*>(text.data()), text.size()}));
}
void ShaderPack::report(const ShaderDigest& key, Threads threads, const shader::MetalProgram& p) {
    static const bool enabled =
        std::string_view(std::getenv("MARTINI_SHADER_INTERFACES") ?: "") == "1";
    if (!enabled || !bodyStart(p)) {
        return;
    }
    if (!directBuffers(p)) {
        auto line =
            std::format(R"({{"shader":"{}","threads":[{},{},{}],"interface":"{}"}})", hex(key),
                        threads[0], threads[1], threads[2], hex(computeInterfaceKey(p)));
        std::fprintf(stderr, "shader interface: %s\n", line.c_str());
        return;
    }
    std::string buffers;
    for (auto& b : p.buffers) {
        std::format_to(std::back_inserter(buffers), "{}[{},{}]", buffers.empty() ? "" : ",", b.slot,
                       b.offset);
    }
    auto line = std::format(
        R"({{"shader":"{}","threads":[{},{},{}],"buffers":[{}],"writable":{},"formatted":{}}})",
        hex(key), threads[0], threads[1], threads[2], buffers, p.writableBuffers, p.formatted);
    std::fprintf(stderr, "shader interface: %s\n", line.c_str());
}
MetalShader ShaderPack::replace(const ShaderDigest& key, Threads threads,
                                const shader::MetalProgram& program) const {
    auto found = kernels.find(key);
    if (found == kernels.end()) {
        return {};
    }
    auto& k = found->second;
    auto at = bodyStart(program);
    auto matches = [&] {
        if (k.interface) {
            return *k.interface == computeInterfaceKey(program);
        }
        return directBuffers(program) && k.buffers == program.buffers &&
               k.writable == program.writableBuffers && k.formatted == program.formatted;
    };
    if (!at || k.threads != threads || !matches()) {
        std::fprintf(stderr, "shader pack: incompatible %s, using translation\n", k.name.c_str());
        return {};
    }
    auto result = std::make_shared<shader::MetalProgram>(program);
    result->source.resize(at);
    result->source += "\n" + k.body + "\n}\n";
    return result;
}
} // namespace martini::xbox
