#pragma once
#include "pipeline_shaders.hpp"

namespace martini::xbox {
// Packs replace only the body of a full-group compute entry.
// The translator retains ownership of resource discovery and the signature.
class ShaderPack {
  public:
    using Threads = std::array<uint32_t, 3>;
    static ShaderPack load(const std::filesystem::path& directory);
    static ShaderPack parse(const std::filesystem::path& directory, std::string_view manifest);
    static const ShaderPack& selected();
    static ShaderPack reconstruction(const std::filesystem::path& directory);
    std::string sourceHash(const ShaderDigest& key) const;
    static void report(const ShaderDigest& key, Threads threads,
                       const shader::MetalProgram& program);
    size_t size() const {
        return kernels.size();
    }
    MetalShader replace(const ShaderDigest& key, Threads threads,
                        const shader::MetalProgram& program) const;

  private:
    struct Kernel {
        Threads threads{};
        std::vector<shader::BufferBinding> buffers;
        uint64_t writable = 0, formatted = 0;
        std::optional<ShaderDigest> interface;
        std::string name, body;
    };
    std::map<ShaderDigest, Kernel> kernels;
};
} // namespace martini::xbox
