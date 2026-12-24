#include "native.h"

#include "compiler.h"
#include "layout.h"

#include <array>
#include <cstddef>
#include <llvm/ExecutionEngine/Orc/Core.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace martini {
namespace {

class Emitter {
public:
    Emitter(llvm::Module& module, const std::string& name) : ir_(module.getContext()) {
        auto* pointer = ir_.getPtrTy();
        auto* signature = llvm::FunctionType::get(ir_.getInt32Ty(), {pointer, pointer}, false);
        pass_ = llvm::Function::Create(signature, llvm::Function::ExternalLinkage, name, module);
        handler_ = llvm::FunctionType::get(ir_.getVoidTy(), {pointer, pointer}, false);
        ir_.SetInsertPoint(block("guard"));
    }

    void emit(const Layout& layout, const Encoders& encoders) {
        // Check the whole shape before the first side effect. A mismatch even on the last
        // command must leave the interpreter free to start again at the original cursor.
        llvm::Value* matches = ir_.getTrue();
        for (const auto& command : layout.sequence()) {
            matches = ir_.CreateAnd(matches, guard(command));
        }
        auto* encode = block("encode");
        auto* fallback = block("fallback");
        ir_.CreateCondBr(matches, encode, fallback);
        ir_.SetInsertPoint(fallback);
        ir_.CreateRet(ir_.getInt32(0));
        ir_.SetInsertPoint(encode);
        llvm::Value* result = ir_.getInt32(1);
        for (const auto& command : layout.sequence().first(layout.count - 1)) {
            const auto index = static_cast<std::size_t>(command.kind);
            result = emit_command(command, previous_[index], encoders[index], result);
            previous_[index] = &command;
        }
        ir_.CreateRet(result);
    }

private:
    llvm::BasicBlock* block(const char* label) {
        return llvm::BasicBlock::Create(ir_.getContext(), label, pass_);
    }

    llvm::Value* address(std::size_t offset) {
        return ir_.CreateConstGEP1_64(ir_.getInt64Ty(), pass_->getArg(1), offset);
    }

    llvm::Value* load(std::size_t offset) {
        return ir_.CreateLoad(ir_.getInt64Ty(), address(offset));
    }

    llvm::Value* guard(const Command& command) {
        auto* same = ir_.CreateICmpEQ(load(command.offset), ir_.getInt64(command.header()));
        if (command.kind == Kind::Args) {
            return ir_.CreateAnd(same,
                                 ir_.CreateICmpULT(load(command.offset + 1), ir_.getInt64(4)));
        }
        const auto stride = array_stride(command.kind);
        if (stride == 0) {
            return same;
        }
        const auto count = (command.length - 2U) / stride;
        return ir_.CreateAnd(same, ir_.CreateICmpEQ(load(command.offset + 1), ir_.getInt64(count)));
    }

    llvm::Value* equal_operands(const Command& current, const Command& previous) {
        llvm::Value* same = ir_.getTrue();
        for (std::size_t i = 1; i < current.length; ++i) {
            auto* equal = ir_.CreateICmpEQ(load(current.offset + i), load(previous.offset + i));
            same = ir_.CreateAnd(same, equal);
        }
        return same;
    }

    llvm::Value* emit_command(const Command& command,
                              const Command* previous,
                              Encode handler,
                              llvm::Value* result) {
        llvm::BasicBlock* next = nullptr;
        if (previous != nullptr && previous->length == command.length && comparable(command)) {
            next = block("next");
            auto* changed = block("changed");
            auto* same = equal_operands(command, *previous);
            result = ir_.CreateAdd(result, ir_.CreateZExt(same, ir_.getInt32Ty()));
            ir_.CreateCondBr(same, next, changed);
            ir_.SetInsertPoint(changed);
        }
        // Only trusted, immutable host function addresses become code constants.
        const auto target = llvm::orc::ExecutorAddr::fromPtr(handler).getValue();
        auto* callee = llvm::ConstantExpr::getIntToPtr(ir_.getInt64(target), ir_.getPtrTy());
        ir_.CreateCall(handler_, callee, {pass_->getArg(0), address(command.offset + 1)});
        if (next != nullptr) {
            ir_.CreateBr(next);
            ir_.SetInsertPoint(next);
        }
        return result;
    }

    llvm::IRBuilder<> ir_;
    llvm::Function* pass_;
    llvm::FunctionType* handler_;
    std::array<const Command*, kind_count> previous_{};
};

void report(llvm::Error error) {
    llvm::logAllUnhandledErrors(std::move(error), llvm::errs(), "Martini JIT: ");
}

} // namespace

struct NativeCompiler::State {
    std::unique_ptr<llvm::orc::LLJIT> jit;
    std::vector<llvm::orc::ResourceTrackerSP> modules;

    // Called exclusively on the compiler queue, after the submission lane detached the
    // old entry. Reuse its symbol only after ORC has released all code and metadata.
    bool prepare(std::size_t id) {
        if (modules.size() <= id) {
            modules.resize(id + 1);
        }
        if (modules[id]) {
            if (auto error = modules[id]->remove()) {
                report(std::move(error));
                return false;
            }
        }
        modules[id] = jit->getMainJITDylib().createResourceTracker();
        return true;
    }
};

NativeCompiler::NativeCompiler() : state_(std::make_unique<State>()) {
    static const bool unavailable =
        llvm::InitializeNativeTarget() || llvm::InitializeNativeTargetAsmPrinter();
    if (unavailable) {
        return;
    }
    auto jit = llvm::orc::LLJITBuilder().create();
    if (!jit) {
        report(jit.takeError());
        return;
    }
    state_->jit = std::move(*jit);
}

NativeCompiler::~NativeCompiler() = default;

NativePass NativeCompiler::compile(const Layout& layout, const Encoders& encoders, std::size_t id) {
    auto& jit = state_->jit;
    if (!jit || !state_->prepare(id)) {
        return nullptr;
    }
    const auto name = "martini_pass_" + std::to_string(id);
    auto context = std::make_unique<llvm::LLVMContext>();
    auto module = std::make_unique<llvm::Module>(name, *context);
    module->setDataLayout(jit->getDataLayout());
    module->setTargetTriple(jit->getTargetTriple());
    Emitter(*module, name).emit(layout, encoders);
    if (llvm::verifyModule(*module, &llvm::errs())) {
        return nullptr;
    }
    llvm::orc::ThreadSafeModule unit(std::move(module), std::move(context));
    if (auto error = jit->addIRModule(state_->modules[id], std::move(unit))) {
        report(std::move(error));
        return nullptr;
    }
    auto symbol = jit->lookup(name);
    if (!symbol) {
        report(symbol.takeError());
        return nullptr;
    }
    return symbol->toPtr<NativePass>();
}

} // namespace martini
