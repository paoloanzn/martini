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
shader::MetalProgram translate(const shader::Program& program) {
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
    return metal;
}
std::string emitStage(const shader::Program& program, id<MTLDevice> device) {
    auto metal = translate(program);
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
const shader::Part* nativePart(const shader::Container& container) {
    auto* part = container.part("DXIL");
    return part ? part : container.part("ACCC");
}
std::string emit(shader::Bytes data, id<MTLDevice> device) {
    try {
        auto container = shader::Container::parse(data);
        auto* part = nativePart(container);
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
void measure(std::string_view name, shader::Bytes data, bool metal, id<MTLDevice> device) {
    auto start = std::chrono::steady_clock::now();
    auto result = metal ? emit(data, device) : extract(data);
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count();
    std::cout << name << '\t' << result << '\t' << nanos << '\n';
}
std::vector<uint8_t> readShader(const fs::path& path) {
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
    return data;
}
std::string singleSource(shader::Bytes data) {
    auto container = shader::Container::parse(data);
    auto* part = nativePart(container);
    if (!part) {
        throw shader::Error("no native part");
    }
    auto stages = shader::nativeStages(container, part->data);
    if (stages.size() != 1) {
        throw shader::Error("expected one shader stage");
    }
    return translate(stages.front()).source;
}
// Accept the same length-prefixed captures as the live diagnostics, without
// extracting individual shader files. Process only complete containers.
int batch(const auto& consume) {
    size_t index = 0;
    uint64_t size;
    while (std::cin.read(reinterpret_cast<char*>(&size), sizeof(size))) {
        if (!size || size > 256ULL << 20) {
            throw std::runtime_error("invalid shader size");
        }
        @autoreleasepool {
            std::vector<uint8_t> data(size);
            if (!std::cin.read(reinterpret_cast<char*>(data.data()), size)) {
                throw std::runtime_error("truncated shader");
            }
            consume(index++, data);
        }
    }
    if (!std::cin.eof() || std::cin.gcount()) {
        throw std::runtime_error("truncated shader length");
    }
    return !index || !std::cout;
}
int printSource(std::string_view input) {
    if (input == "-") {
        // Frame the source strings identically to the input containers so
        // a caller can stream the corpus without holding it in memory.
        return batch([](size_t, shader::Bytes data) {
            auto source = singleSource(data);
            uint64_t length = source.size();
            std::cout.write(reinterpret_cast<const char*>(&length), sizeof(length));
            std::cout << source;
        });
    }
    std::cout << singleSource(readShader(input));
    return !std::cout;
}
int sweep(const fs::path& directory, bool metal, id<MTLDevice> device) {
    std::vector<fs::path> paths;
    for (const auto& item : fs::directory_iterator(directory)) {
        if (!item.is_symlink() && item.is_regular_file() && item.path().extension() == ".bin" &&
            !item.path().filename().string().starts_with('.')) {
            paths.push_back(item.path());
        }
    }
    std::ranges::sort(paths);
    for (const auto& path : paths) {
        @autoreleasepool {
            measure(path.filename().string(), readShader(path), metal, device);
        }
    }
    return paths.empty() || !std::cout;
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[2]) == "--source") {
            @autoreleasepool {
                return printSource(argv[1]);
            }
        }
        bool metal = argc == 3 && std::string_view(argv[2]) == "--metal";
        bool compile = argc == 3 && std::string_view(argv[2]) == "--compile";
        if (argc != 2 && !metal && !compile) {
            throw std::runtime_error(
                "usage: native-sweep CORPUS|- [--metal|--compile] or native-sweep FILE|- --source");
        }
        id<MTLDevice> device = compile ? MTLCreateSystemDefaultDevice() : nil;
        if (compile && !device) {
            throw std::runtime_error("no Metal device");
        }
        if (std::string_view(argv[1]) == "-") {
            return batch([&](size_t index, shader::Bytes data) {
                measure(std::to_string(index), data, metal || compile, device);
            });
        }
        return sweep(argv[1], metal || compile, device);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
