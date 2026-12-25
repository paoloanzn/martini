#include "metal.h"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace llvm;
namespace {
using Bytes = std::string_view;

Bytes take(Bytes b, size_t start, size_t n) {
    if (start > b.size() || n > b.size() - start)
        throw std::runtime_error("truncated shader");
    return b.substr(start, n);
}
uint32_t word(Bytes b, size_t pos) { return support::endian::read32le(take(b, pos, 4).data()); }

// WinMac's VSH2 record wraps a DXBC container. Don't search for the first
// bitcode magic: debug and statistics chunks can also contain LLVM modules.
Bytes program(Bytes b) {
    if (!b.starts_with("VSH2") || word(b, 4) != 7)
        return {};
    auto c = take(b, 12, word(b, 8));
    if (!c.starts_with("DXBC") || word(c, 24) != c.size())
        throw std::runtime_error("bad DXBC");
    auto count = word(c, 28);
    take(c, 32, 4ull * count);
    for (size_t i = 0; i < count; ++i) {
        size_t off = word(c, 32 + 4 * i);
        if (take(c, off, 4) != "DXIL")
            continue;
        auto part = take(c, off + 8, word(c, off + 4));
        if (word(part, 0) >> 16 != 5 || take(part, 8, 4) != "DXIL")
            throw std::runtime_error("not compute DXIL");
        auto bc = take(part, 8ull + word(part, 16), word(part, 20));
        if (!bc.starts_with("BC\xc0\xde"))
            throw std::runtime_error("bad bitcode");
        return bc;
    }
    throw std::runtime_error("no DXIL");
}

std::unique_ptr<Module> decode(Bytes data, LLVMContext &ctx) {
    // Legacy DXIL uses an i8 alignment rejected by modern LLVM. Our pass
    // operates on register values only; never use this layout for memory offsets.
    ParserCallbacks callbacks;
    callbacks.DataLayout = [](StringRef, StringRef layout) -> std::optional<std::string> {
        auto s = layout.str();
        if (auto pos = s.find("-i8:32-"); pos != std::string::npos)
            s.replace(pos, 7, "-i8:8-");
        return s;
    };
    auto mod = parseBitcodeFile(MemoryBufferRef(StringRef(data), "cache"), ctx, callbacks);
    if (!mod)
        throw std::runtime_error(toString(mod.takeError()));
    return std::move(*mod);
}

bool literal(Value *v, unsigned n) {
    auto *c = dyn_cast_or_null<ConstantInt>(v);
    return c && c->equalsInt(n);
}
bool record(Value *v, std::initializer_list<unsigned> fields) {
    auto *c = dyn_cast<Constant>(v);
    if (!c || !c->getType()->isStructTy() || c->getType()->getStructNumElements() != fields.size())
        return false;
    unsigned i = 0;
    for (auto n : fields)
        if (!literal(c->getAggregateElement(i++), n))
            return false;
    return true;
}
CallInst *op(Value *v, StringRef name, unsigned code, unsigned arity) {
    auto *call = dyn_cast<CallInst>(v);
    if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != name ||
        call->arg_size() != arity || !literal(call->getArgOperand(0), code))
        return nullptr;
    return call;
}
// Only the translator's private u0, space 2 raw UAV, never user atomics,
// the lock table or operations whose previous value is observed.
bool bitmap(CallInst &mark) {
    if (!op(&mark, "dx.op.atomicBinOp.i32", 78, 7) || !mark.use_empty() ||
        !literal(mark.getArgOperand(2), 2) || !isa<UndefValue>(mark.getArgOperand(4)) ||
        !isa<UndefValue>(mark.getArgOperand(5)))
        return false;
    auto *h = op(mark.getArgOperand(1), "dx.op.annotateHandle", 216, 3);
    if (!h || !record(h->getArgOperand(2), {4107, 0}))
        return false;
    auto *bind = op(h->getArgOperand(1), "dx.op.createHandleFromBinding", 217, 4);
    return bind && record(bind->getArgOperand(1), {0, 0, 2, 1}) && literal(bind->getArgOperand(2), 0) &&
           literal(bind->getArgOperand(3), 0);
}

// A page number n is mapped to byte offset (n >> 5) << 2 and bit 1 << (n & 31).
Value *page(CallInst &mark) {
    auto bin = [](Value *v, unsigned opcode, unsigned operand, unsigned constant) -> Value * {
        auto *b = dyn_cast<BinaryOperator>(v);
        if (!b || b->getOpcode() != opcode || !b->getType()->isIntegerTy(32) ||
            !literal(b->getOperand(operand), constant))
            return nullptr;
        return b->getOperand(1 - operand);
    };
    auto *word = bin(mark.getArgOperand(3), Instruction::Shl, 1, 2);
    auto *bit = bin(mark.getArgOperand(6), Instruction::Shl, 0, 1);
    if (!word || !bit)
        return nullptr;
    auto *p = bin(word, Instruction::LShr, 1, 5);
    return p && p == bin(bit, Instruction::And, 1, 31) ? p : nullptr;
}

std::vector<CallInst *> sites(Module &m) {
    std::vector<CallInst *> marks;
    auto *f = m.getFunction("main");
    if (!f || m.getTargetTriple().getArch() != Triple::dxil)
        return marks;
    // Check the whole binding, not just one call's operands. A second
    // annotation or a read through a different handle invalidates the proof.
    CallInst *root = nullptr;
    for (auto &block : *f)
        for (auto &inst : block) {
            auto *bind = op(&inst, "dx.op.createHandleFromBinding", 217, 4);
            if (!bind || !record(bind->getArgOperand(1), {0, 0, 2, 1}))
                continue;
            if (root || !bind->hasOneUse())
                return {};
            root = bind;
        }
    if (!root)
        return {};
    auto *handle = op(*root->user_begin(), "dx.op.annotateHandle", 216, 3);
    if (!handle)
        return {};
    for (auto *user : handle->users()) {
        auto *mark = dyn_cast<CallInst>(user);
        if (!mark || !bitmap(*mark))
            return {};
        if (page(*mark))
            marks.push_back(mark);
    }
    return marks;
}

// Collapse only the first active lane's bucket. Remaining lanes retain their
// original updates, so the cost is bounded even when every address differs.
Value *rewrite(CallInst &mark, bool mergeWord) {
    IRBuilder<> b(&mark);
    auto *m = mark.getModule();
    auto wave = [&](StringRef name, Type *result, ArrayRef<Value *> args) {
        SmallVector<Type *> types;
        for (auto *arg : args)
            types.push_back(arg->getType());
        auto callee = m->getOrInsertFunction(name, FunctionType::get(result, types, false));
        auto *call = b.CreateCall(callee, args);
        call->setConvergent();
        return call;
    };
    auto *key = mergeWord ? mark.getArgOperand(3) : page(mark);
    auto *first = wave("dx.op.waveReadLaneFirst.i32", b.getInt32Ty(), {b.getInt32(118), key});
    auto *member = b.CreateICmpEQ(first, key);
    auto *leader = wave("dx.op.waveIsFirstLane", b.getInt1Ty(), {b.getInt32(110)});
    auto *mask = mark.getArgOperand(6);
    if (mergeWord) {
        auto *active = b.CreateSelect(member, mask, b.getInt32(0));
        auto *combined =
            wave("dx.op.waveActiveBit.i32", b.getInt32Ty(), {b.getInt32(120), active, b.getInt8(1)});
        mark.setArgOperand(6, b.CreateSelect(leader, combined, mask));
    }
    auto *keep = b.CreateOr(leader, b.CreateNot(member));
    auto *term = SplitBlockAndInsertIfThen(keep, &mark, false);
    mark.moveBefore(term->getIterator());
    return keep;
}

// Lower the actual rewritten register slice. Stop at the live-in page
// number. Unknown intrinsics or operations are never guessed.
std::string msl(Value *v, Value *input) {
    if (v == input)
        return "page";
    if (auto *c = dyn_cast<ConstantInt>(v))
        return std::to_string(c->getZExtValue()) + "u";
    auto *inst = cast<Instruction>(v);
    auto arg = [&](unsigned i) { return msl(inst->getOperand(i), input); };
    auto bin = [&](const char *symbol) { return "(" + arg(0) + symbol + arg(1) + ")"; };
    if (op(v, "dx.op.waveReadLaneFirst.i32", 118, 2))
        return "simd_broadcast_first(" + arg(1) + ")";
    if (op(v, "dx.op.waveIsFirstLane", 110, 1))
        return "simd_is_first()";
    if (op(v, "dx.op.waveActiveBit.i32", 120, 3) && literal(inst->getOperand(2), 1))
        return "simd_or(" + arg(1) + ")";
    switch (inst->getOpcode()) {
    case Instruction::And:
        return bin(" & ");
    case Instruction::Or:
        return bin(" | ");
    case Instruction::Xor:
        return bin(" ^ ");
    case Instruction::Shl:
        return bin(" << ");
    case Instruction::LShr:
        return bin(" >> ");
    case Instruction::ICmp:
        if (cast<ICmpInst>(inst)->getPredicate() == CmpInst::ICMP_EQ)
            return bin(" == ");
        break;
    case Instruction::Select:
        return "select(" + arg(2) + ", " + arg(1) + ", " + arg(0) + ")";
    default:
        break;
    }
    throw std::runtime_error("unsupported instruction in bitmap slice");
}
std::string compile(Module &mod, bool mergeWord, Kernel &kernel, bool emit = false) {
    auto marks = sites(mod);
    if (marks.empty())
        throw std::runtime_error("no eligible bitmap marks");
    auto *first = marks.front();
    auto *input = page(*first);
    auto *keep = rewrite(*first, mergeWord);
    kernel = {msl(keep, input), msl(first->getArgOperand(6), input)};
    for (size_t i = 1; i < marks.size(); ++i)
        rewrite(*marks[i], mergeWord);
    std::string text;
    raw_string_ostream out(text);
    if (verifyModule(mod, &out))
        throw std::runtime_error(text.substr(0, 320));
    if (emit)
        mod.print(out, nullptr);
    return text;
}

// Analysis variant, requiring an immutable packed t0/space2 snapshot. L1
// stays at the same offsets. L2's {view,start} becomes view | start, only
// when all view IDs fit 16 bits and all starts are 64 KiB aligned.
// WinMac's null entry is read separately, so it must also be unpacked.
size_t compactTable(Module &m) {
    auto *f = m.getFunction("main");
    if (!f || m.getTargetTriple().getArch() != Triple::dxil)
        return 0;
    CallInst *root = nullptr;
    for (auto &block : *f)
        for (auto &inst : block) {
            auto *bind = op(&inst, "dx.op.createHandleFromBinding", 217, 4);
            if (!bind || !record(bind->getArgOperand(1), {0, 0, 2, 0}))
                continue;
            if (root || !bind->hasOneUse() || !literal(bind->getArgOperand(2), 0) ||
                !literal(bind->getArgOperand(3), 0))
                return 0;
            root = bind;
        }
    if (!root)
        return 0;
    auto *map = op(*root->user_begin(), "dx.op.annotateHandle", 216, 3);
    if (!map || !record(map->getArgOperand(2), {11, 0}))
        return 0;
    struct Lookup {
        CallInst *load;
        bool pair;
        SmallVector<ExtractValueInst *> fields;
    };
    std::vector<Lookup> loads;
    size_t pairs = 0;
    for (auto *user : map->users()) {
        auto *load = op(user, "dx.op.rawBufferLoad.f32", 139, 6);
        if (!load || load->getArgOperand(1) != map || !isa<UndefValue>(load->getArgOperand(3)) ||
            !literal(load->getArgOperand(5), 4))
            return 0;
        auto *offset = load->getArgOperand(2), *mask = load->getArgOperand(4);
        Value *index = nullptr;
        using namespace PatternMatch;
        if (literal(mask, 1)) {
            // Single dword loads are L1 or the translator's constant null view.
            if (!literal(offset, 16384)) {
                Value *region = nullptr;
                if (!match(offset, m_Shl(m_Value(region), m_SpecificInt(2))))
                    return 0;
                if (computeKnownBits(region, m.getDataLayout()).getMaxValue().uge(4096)) {
                    // A region index can also be range-limited by the
                    // translator's 40-bit address guard, not a literal mask.
                    auto *sel = dyn_cast<SelectInst>(region);
                    if (!sel || !literal(sel->getFalseValue(), 0))
                        return 0;
                    auto *cmp = dyn_cast<ICmpInst>(sel->getCondition());
                    if (!cmp || cmp->getPredicate() != ICmpInst::ICMP_ULT ||
                        !literal(cmp->getOperand(1), 256))
                        return 0;
                    if (!match(sel->getTrueValue(),
                               m_Or(m_Shl(m_Specific(cmp->getOperand(0)), m_SpecificInt(4)),
                                    m_LShr(m_Value(), m_SpecificInt(28)))))
                        return 0;
                }
                continue;
            }
        } else if (literal(mask, 3) &&
                   match(offset, m_Add(m_Shl(m_Value(index), m_SpecificInt(3)), m_SpecificInt(16384)))) {
            ++pairs;
        } else
            return 0;
        Lookup lookup{load, index != nullptr, {}};
        for (auto *u : load->users()) {
            auto *field = dyn_cast<ExtractValueInst>(u);
            if (!field || !field->getType()->isFloatTy() || field->getNumIndices() != 1 ||
                field->getIndices()[0] > (index ? 1u : 0u))
                return 0;
            for (auto *v : field->users())
                if (!isa<BitCastInst>(v) || !v->getType()->isIntegerTy(32))
                    return 0;
            lookup.fields.push_back(field);
        }
        loads.push_back(std::move(lookup));
    }
    if (!pairs)
        return 0;
    for (auto &[load, pair, fields] : loads) {
        IRBuilder<> b(load);
        if (pair) {
            // Re-read the address after prior rewrites of dependent lookups.
            auto *offset = load->getArgOperand(2);
            auto *relative = b.CreateSub(offset, b.getInt32(16384));
            load->setArgOperand(2, b.CreateAdd(b.CreateLShr(relative, 1), b.getInt32(16384)));
            load->setArgOperand(4, b.getInt8(1));
        }
        b.SetInsertPoint(load->getNextNode());
        auto *bits = b.CreateBitCast(b.CreateExtractValue(load, 0), b.getInt32Ty());
        for (auto *field : fields) {
            auto *part = b.CreateAnd(bits, field->getIndices()[0] ? 0xffff0000u : 0xffffu);
            while (!field->use_empty()) {
                auto *cast = dyn_cast<BitCastInst>(*field->user_begin());
                cast->replaceAllUsesWith(part);
                cast->eraseFromParent();
            }
            field->eraseFromParent();
        }
    }
    if (verifyModule(m, &errs()))
        throw std::runtime_error("invalid compact page IR");
    return pairs;
}

void test() {
    auto fixture = MemoryBuffer::getFile("tests/bitmap.ll");
    if (!fixture)
        throw std::runtime_error("missing bitmap fixture");
    auto text = (*fixture)->getBuffer().str();
    LLVMContext ctx;
    auto parse = [&](const std::string &ir) {
        SMDiagnostic error;
        auto mod = parseAssemblyString(ir, error, ctx);
        if (!mod || verifyModule(*mod, &errs()))
            throw std::runtime_error("invalid fixture");
        return mod;
    };
    for (auto [from, to] : std::initializer_list<std::pair<Bytes, Bytes>>{
             {"i32 2,i8 1", "i32 1,i8 1"},
             {"i32 4107", "i32 4108"},
             {"%h,i32 2", "%h,i32 0"},
             {"ret void", "call void @observe(i32 %old)\n ret void"},
             {"ret void", "call void @escape(%Handle %h)\n ret void"},
             {"%p, 31", "%p, 15"},
             {"%p, 5", "%p, 6"}}) {
        auto mutated = text;
        mutated.replace(mutated.find(from), from.size(), to);
        if (!sites(*parse(mutated)).empty())
            throw std::runtime_error("unsafe bitmap match: " + std::string(to));
    }
    for (Bytes bytes : {Bytes("VSH2"), Bytes("VSH2\x07\0\0\0\xff\xff\xff\xff", 12)}) {
        try {
            program(bytes);
        } catch (const std::runtime_error &) {
            continue;
        }
        throw std::runtime_error("accepted truncated input");
    }
    auto table = MemoryBuffer::getFile("tests/pages.ll");
    if (!table)
        throw std::runtime_error("missing table fixture");
    auto pageIR = (*table)->getBuffer().str();
    auto packed = parse(pageIR);
    if (compactTable(*packed) != 1)
        throw std::runtime_error("bad packed transformation");
    if (compactTable(*packed) != 0)
        throw std::runtime_error("packed transformation is not idempotent");
    for (auto [from, to] :
         std::initializer_list<std::pair<Bytes, Bytes>>{{"i32 2,i8 0", "i32 2,i8 1"},
                                                        {"i8 3,i32 4", "i8 7,i32 4"},
                                                        {"i32 16384,i32 undef", "i32 16388,i32 undef"},
                                                        {"%pair,1", "%pair,2"}}) {
        auto changed = pageIR;
        changed.replace(changed.find(from), from.size(), to);
        if (compactTable(*parse(changed)))
            throw std::runtime_error("unsafe page match");
    }
    auto baseline = parse(text);
    auto marks = sites(*baseline);
    if (marks.size() != 1)
        throw std::runtime_error("missed valid mark");
    Variants variants;
    variants[0] = {"true", msl(marks[0]->getArgOperand(6), page(*marks[0]))};
    for (bool word : {false, true})
        compile(*parse(text), word, variants[1 + word]);
    benchmark(variants, 0);
}
std::string key(const fs::path &file) {
    return file.parent_path().filename().string() + file.filename().string();
}
void run(const fs::path &dir, Bytes prefix, unsigned samples) {
    std::vector<fs::path> paths;
    for (auto &entry : fs::recursive_directory_iterator(dir)) {
        if (entry.is_regular_file() && key(entry.path()).starts_with(prefix))
            paths.push_back(entry.path());
    }
    if (!prefix.empty() && paths.size() != 1)
        throw std::runtime_error("expected exactly one cache record; use SHADER=<unique prefix>");
    size_t shaders = 0, changed = 0, total = 0, failed = 0, tables = 0, pairs = 0;
    std::vector<std::pair<size_t, std::string>> ranked;
    for (auto &path : paths) {
        try {
            auto file = MemoryBuffer::getFile(path.string(), false, false);
            if (!file)
                throw std::runtime_error(file.getError().message());
            auto bc = program((*file)->getBuffer());
            if (bc.empty())
                continue;
            ++shaders;
            LLVMContext ctx;
            auto m = decode(bc, ctx);
            auto n = sites(*m).size();
            auto packed = compactTable(*m);
            if (packed) {
                ++tables;
                pairs += packed;
                if (!prefix.empty()) {
                    std::error_code error;
                    auto name = ".build/" + key(path).substr(0, 16) + "-packed.ll";
                    raw_fd_ostream output(name, error);
                    if (error)
                        throw std::runtime_error(error.message());
                    m->print(output, nullptr);
                    output.close();
                    if (output.has_error())
                        throw std::runtime_error("failed to write packed IR");
                    std::cout << name << ": " << packed
                              << " two-word loads narrowed; requires packed table\n";
                    if (!n)
                        return;
                }
            }
            if (!n)
                continue;
            ++changed;
            total += n;
            ranked.emplace_back(n, key(path).substr(0, 16));
            {
                auto *original = sites(*m).front();
                Variants variants;
                variants[0] = {"true", msl(original->getArgOperand(6), page(*original))};
                for (bool words : {false, true}) {
                    LLVMContext c;
                    auto variant = decode(bc, c);
                    auto ir = compile(*variant, words, variants[1 + words], !prefix.empty());
                    if (prefix.empty())
                        continue;
                    auto name = ".build/" + key(path).substr(0, 16) + (words ? "-word.ll" : "-page.ll");
                    std::ofstream output(name);
                    output.exceptions(std::ios::badbit | std::ios::failbit);
                    output << ir;
                    output.close();
                    std::cout << name << ": " << n << " bitmap sites; LLVM verified\n";
                }
                if (prefix.empty())
                    continue;
                benchmark(variants, samples);
                return;
            }
        } catch (const std::exception &e) {
            if (!prefix.empty())
                throw;
            if (++failed <= 4)
                std::cerr << path << ": " << e.what() << '\n';
        }
    }
    if (!prefix.empty())
        throw std::runtime_error("not an eligible compute shader");
    std::cout << tables << " shaders with " << pairs
              << " packable two-word loads (conditional on snapshot)\n";
    std::sort(ranked.rbegin(), ranked.rend());
    std::cout << shaders << " compute shaders, " << changed << " bitmap shaders verified in both modes, "
              << total << " sites, " << failed << " failures\n";
    for (size_t i = 0; i < std::min<size_t>(10, ranked.size()); ++i)
        std::cout << ranked[i].second << " " << ranked[i].first << '\n';
    if (failed || !shaders)
        throw std::runtime_error("scan incomplete");
}
} // namespace
int main(int argc, char **argv) try {
    if (argc == 3 && Bytes(argv[1]) == "scan")
        run(argv[2], "", 0);
    else if (argc == 3 && Bytes(argv[1]) == "pages") {
        int n = std::stoi(argv[2]);
        if (n < 3 || n > 501)
            throw std::runtime_error("expected 3..501 samples");
        pagesBenchmark(n);
    } else if (argc == 5 && Bytes(argv[1]) == "bench") {
        unsigned n = 0;
        Bytes arg = argv[4];
        auto [p, ec] = std::from_chars(arg.begin(), arg.end(), n);
        if (ec != std::errc{} || p != arg.end() || n < 3 || n > 501 || !*argv[3])
            throw std::runtime_error("expected shader prefix and 3..501 samples");
        run(argv[2], argv[3], n);
    } else if (argc == 2 && Bytes(argv[1]) == "test")
        test();
    else
        throw std::runtime_error("usage: martini scan DIR | bench DIR PREFIX SAMPLES | pages SAMPLES | test");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
