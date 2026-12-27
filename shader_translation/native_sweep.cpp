#include "shader_translation/dxbc.hpp"
#include "shader_translation/instruction_operands.hpp"
#include "shader_translation/metal_program.hpp"
#include "shader_translation/register_values.hpp"

#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>

namespace {
using namespace martini;
namespace fs = std::filesystem;
// A portable signature of the decoded semantics. Don't hash object padding,
// variant layout, or host pointers; the oracle is a different implementation.
struct Digest {
    uint64_t value = 0xcbf29ce484222325ULL;
    void add(uint64_t field) {
        value = (value ^ field) * 0x100000001b3ULL;
    }
    void add(shader::Operand op) {
        add(uint64_t(op.kind) | (uint64_t(op.words) << 8) | (uint64_t(op.value) << 16));
    }
    void add(shader::Cache cache) {
        add(cache.glc + 2 * cache.slc + 4 * cache.dlc);
    }
    template <size_t N> void add(const std::array<shader::Operand, N>& list) {
        for (auto op : list) {
            add(op);
        }
    }
    void append(auto... fields) {
        (add(fields), ...);
    }
    void operator()(const shader::ScalarAlu& f) {
        append(f.dst, f.src, f.immediate);
    }
    void operator()(const shader::ScalarLoad& f) {
        append(f.data, f.base, f.soffset, f.offset, f.cache);
    }
    void operator()(const shader::VectorAlu& f) {
        append(f.dst, f.carry, f.src, f.neg, f.absolute, f.negHigh, f.select, f.selectHigh,
               f.modifier, f.clamp, f.mode);
        if (f.mode == shader::VectorAlu::sdwa) {
            append(f.dstSelect, f.unused, f.srcSelect0, f.srcSelect1, f.signExtend);
        }
        if (f.mode == shader::VectorAlu::row) {
            append(f.control, f.rowMask, f.bankMask, f.bound, f.fi);
        }
        if (f.mode == shader::VectorAlu::lanes) {
            append(f.control, f.fi);
        }
    }
    void operator()(const shader::Interpolate& f) {
        append(f.dst, f.src, f.attr);
    }
    void operator()(const shader::DataShare& f) {
        append(f.dst, f.addr, f.data, f.offset0, f.offset1, f.gds);
    }
    void operator()(const shader::BufferAccess& f) {
        append(f.data, f.addr, f.resource, f.soffset, f.offset, f.offen, f.idxen, f.format, f.lds,
               f.tfe, f.cache);
    }
    void operator()(const shader::ImageAccess& f) {
        append(f.data, f.resource, f.sampler, f.addr, f.dmask, f.dim, f.unorm, f.r128, f.a16, f.d16,
               f.tfe, f.lwe, f.cache);
    }
    void operator()(const shader::FlatAccess& f) {
        append(f.dst, f.addr, f.data, f.saddr, f.offset, f.lds, f.cache);
    }
    void operator()(const shader::Export& f) {
        append(f.src, f.target, f.compressed, f.done, f.vm);
    }
};
void bindings(Digest& digest, const std::vector<shader::Binding>& values) {
    digest.add(values.size());
    for (auto& binding : values) {
        digest.append(binding.reg, binding.value);
    }
}
uint64_t valueSignature(const shader::RegisterValues& program) {
    Digest digest;
    bindings(digest, program.inputs);
    for (auto& body : program.bodies) {
        digest.append(body.merges.size(), body.operations.size());
        for (auto& phi : body.merges) {
            digest.append(phi.result.reg, phi.result.value);
            for (auto value : phi.arguments) {
                digest.add(value);
            }
        }
        for (auto& op : body.operations) {
            digest.add(op.machine.offset);
            bindings(digest, op.reads);
            bindings(digest, op.writes);
        }
    }
    return digest.value;
}
std::string graphSignature(shader::Bytes code, bool wave64, unsigned vgprs) {
    try {
        Digest digest;
        auto values = shader::buildValues(code, wave64, vgprs);
        const auto& flow = values.flow;
        for (const auto& block : flow.blocks) {
            digest.append(block.offset, block.exit, block.predecessors.size());
            for (auto p : block.predecessors) {
                digest.add(p);
            }
            for (auto edge : block.successors()) {
                digest.add(edge);
            }
        }
        return std::format(":{}:{}:{}", flow.blocks.size(), digest.value, valueSignature(values));
    } catch (const shader::Error&) {
        return ":invalid";
    }
}
std::string signature(shader::Bytes code, bool wave64, unsigned vgprs) {
    try {
        auto instructions = shader::decode(code);
        Digest digest;
        for (const auto& ins : instructions) {
            digest.append(ins.offset, unsigned(ins.encoding), ins.opcode, ins.length);
            for (unsigned char c : ins.name()) {
                digest.add(c);
            }
            std::visit(digest, shader::operands(ins, code, wave64));
        }
        return std::format(":{}:{}", instructions.size(), digest.value) +
               graphSignature(code, wave64, vgprs);
    } catch (const shader::Error&) {
        return ":invalid";
    }
}
std::string extract(shader::Bytes data) {
    try {
        auto container = shader::Container::parse(data);
        std::string result = "ok";
        auto* part = container.part("DXIL");
        if (!part) {
            part = container.part("ACCC");
        }
        if (!part) {
            return result;
        }
        for (const auto& program : shader::programs(part->data)) {
            uint64_t hash = 0xcbf29ce484222325ULL;
            for (auto value : program.code) {
                hash = (hash ^ value) * 0x100000001b3ULL;
            }
            result += std::format(",{}:{}:{}:{}:{}", unsigned(program.stage), program.waveSize,
                                  program.vectorRegisters, program.code.size(), hash);
            result += signature(program.code, program.waveSize == 64, program.vectorRegisters);
        }
        return result;
    } catch (const shader::Error&) {
        return "error";
    }
}
void validate(id<MTLDevice> device, shader::Program::Stage kind, const std::string& source) {
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    auto library = [device newLibraryWithSource:@(source.c_str()) options:options error:&error];
    if (!library) {
        std::string reason = error.localizedDescription.UTF8String ?: "Metal source error";
        if (auto pos = reason.find("error:"); pos != std::string::npos) {
            reason.erase(0, pos);
        }
        throw shader::Error("Metal rejected " + reason.substr(0, reason.find('\n')));
    }
    NSString* name = kind == shader::Program::vs   ? @"guest_vertex"
                     : kind == shader::Program::ps ? @"guest_fragment"
                     : kind == shader::Program::ms ? @"guest_mesh"
                                                   : @"guest_compute";
    auto function = [library newFunctionWithName:name];
    if (!function) {
        throw shader::Error("missing Metal entry point");
    }
    if (kind == shader::Program::cs &&
        ![device newComputePipelineStateWithFunction:function error:&error]) {
        throw shader::Error("Metal compute pipeline rejected");
    }
}
std::string emitStage(const shader::Program& program, id<MTLDevice> device) {
    auto values =
        shader::buildValues(program.code, program.waveSize == 64, program.vectorRegisters);
    auto metal =
        (program.stage == shader::Program::ms || program.stage == shader::Program::cs)
            ? shader::computeProgram(program, values)
            : shader::metalProgram(program.stage, values, program.roots, program.pixelAddress,
                                   program.attributes, program.pixelInputs, program.depthControl,
                                   shader::earlyDepthEnabled(), shader::quadMaskEnabled(),
                                   program.outputs, nullptr, program.code);
    if (metal.source.empty()) {
        throw shader::Error("empty Metal output");
    }
    if (device) {
        validate(device, program.stage, metal.source);
    }
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (auto byte : metal.source) {
        hash = (hash ^ uint8_t(byte)) * 0x100000001b3ULL;
    }
    return std::format("ok:{}:{}:{}:{}", hash, metal.buffers.size(), metal.images.size(),
                       metal.constants.size());
}
std::string stageResult(const shader::Program& program, id<MTLDevice> device) {
    try {
        return emitStage(program, device);
    } catch (const shader::Error& e) {
        std::string reason = e.what();
        for (char& ch : reason) {
            if (ch == ',' || ch == '\t' || ch == '\n' || ch == '\r') {
                ch = ' ';
            }
        }
        return "refused:" + reason;
    }
}
std::string emit(shader::Bytes data, id<MTLDevice> device) {
    try {
        auto container = shader::Container::parse(data);
        auto* part = container.part("DXIL");
        if (!part) {
            part = container.part("ACCC");
        }
        if (!part) {
            return "no native part";
        }
        std::string result;
        for (const auto& program : shader::nativeStages(container, part->data)) {
            if (!result.empty()) {
                result += ',';
            }
            result += std::format("{}:", unsigned(program.stage));
            result += stageResult(program, device);
        }
        return result.empty() ? "no programs" : result;
    } catch (const shader::Error&) {
        return "error";
    }
}
void measure(const fs::path& path, bool metal, id<MTLDevice> device) {
    const auto name = path.filename().string();
    const auto length = fs::file_size(path);
    if (length > 256ULL << 20 || name.find_first_of("\t\r\n") != std::string::npos) {
        throw std::runtime_error("invalid shader file");
    }
    std::ifstream input(path, std::ios::binary);
    std::vector<uint8_t> data(length);
    if (!input.read(reinterpret_cast<char*>(data.data()), length)) {
        throw std::runtime_error("unreadable shader");
    }
    auto start = std::chrono::steady_clock::now();
    auto result = metal ? emit(data, device) : extract(data);
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count();
    std::cout << name << '\t' << result << '\t' << nanos << '\n';
}
} // namespace
int main(int argc, char** argv) {
    try {
        bool metal = argc == 3 && std::string_view(argv[2]) == "--metal";
        bool compile = argc == 3 && std::string_view(argv[2]) == "--compile";
        if (argc != 2 && !metal && !compile) {
            throw std::runtime_error("usage: native-sweep CORPUS [--metal|--compile]");
        }
        std::vector<fs::path> paths;
        for (const auto& item : fs::directory_iterator(argv[1])) {
            if (!item.is_symlink() && item.is_regular_file() && item.path().extension() == ".bin" &&
                !item.path().filename().string().starts_with('.')) {
                paths.push_back(item.path());
            }
        }
        std::ranges::sort(paths);
        id<MTLDevice> device = compile ? MTLCreateSystemDefaultDevice() : nil;
        if (compile && !device) {
            throw std::runtime_error("no Metal device");
        }
        for (const auto& path : paths) {
            @autoreleasepool {
                measure(path, metal || compile, device);
            }
        }
        return paths.empty() || !std::cout;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
