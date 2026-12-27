// clang-tidy visits FunctionDecl but not ObjCMethodDecl. Walk just those methods with libclang.
#include <algorithm>
#include <clang-c/Index.h>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {
constexpr int limit = 15;
struct Result {
    int maximum = 0;
    bool diagnose = true;
};

struct Branch {
    int& score;
    int depth;
    CXBinaryOperatorKind previous = CXBinaryOperator_Invalid;
};

bool nests(CXCursorKind kind) {
    switch (kind) {
    case CXCursor_IfStmt:
    case CXCursor_ForStmt:
    case CXCursor_CXXForRangeStmt:
    case CXCursor_ObjCForCollectionStmt:
    case CXCursor_DoStmt:
    case CXCursor_WhileStmt:
    case CXCursor_SwitchStmt:
    case CXCursor_CXXCatchStmt:
    case CXCursor_ObjCAtCatchStmt:
    case CXCursor_ConditionalOperator:
        return true;
    default:
        return false;
    }
}

std::vector<CXCursor> children(CXCursor cursor) {
    std::vector<CXCursor> result;
    clang_visitChildren(
        cursor,
        [](CXCursor child, CXCursor, CXClientData data) {
            static_cast<std::vector<CXCursor>*>(data)->push_back(child);
            return CXChildVisit_Continue;
        },
        &result);
    return result;
}

void enter(CXCursor cursor, Branch& branch, bool elseIf) {
    const auto kind = clang_getCursorKind(cursor);
    if (nests(kind)) {
        branch.score += elseIf ? 1 : 1 + branch.depth;
        ++branch.depth;
    } else if (kind == CXCursor_GotoStmt) {
        ++branch.score;
    } else if (kind == CXCursor_BlockExpr || kind == CXCursor_LambdaExpr) {
        ++branch.depth;
    } else if (kind == CXCursor_BinaryOperator) {
        const auto op = clang_getCursorBinaryOperatorKind(cursor);
        if (op == CXBinaryOperator_LAnd || op == CXBinaryOperator_LOr) {
            branch.score += (branch.previous != op);
            branch.previous = op;
        }
    }
}

void count(CXCursor cursor, Branch branch, bool elseIf = false) {
    enter(cursor, branch, elseIf);
    const auto kind = clang_getCursorKind(cursor);
    auto items = children(cursor);
    if (kind == CXCursor_IfStmt && items.size() >= 3 &&
        clang_isStatement(items[items.size() - 2].kind)) {
        auto alternative = items.back();
        items.pop_back();
        if (alternative.kind == CXCursor_IfStmt) {
            count(alternative, {branch.score, branch.depth - 1}, true);
        } else {
            ++branch.score;
            count(alternative, branch);
        }
    }
    for (auto item : items) {
        count(item, branch);
    }
}

CXChildVisitResult visit(CXCursor cursor, CXCursor, CXClientData payload) {
    auto location = clang_getCursorLocation(cursor);
    if (!clang_Location_isFromMainFile(location)) {
        return CXChildVisit_Continue;
    }
    if (cursor.kind != CXCursor_ObjCInstanceMethodDecl &&
        cursor.kind != CXCursor_ObjCClassMethodDecl) {
        return CXChildVisit_Recurse;
    }
    int score = 0;
    count(cursor, {score, 0});
    auto& result = *static_cast<Result*>(payload);
    result.maximum = std::max(score, result.maximum);
    if (score > limit && result.diagnose) {
        unsigned line = 0;
        CXFile file = nullptr;
        clang_getFileLocation(location, &file, &line, nullptr, nullptr);
        auto name = clang_getFileName(file);
        std::fprintf(stderr, "%s:%u: error: method complexity %d exceeds %d\n",
                     clang_getCString(name), line, score, limit);
        clang_disposeString(name);
    }
    return CXChildVisit_Continue;
}

int check(const char* path, int argc, const char* const* args, CXUnsavedFile* source = nullptr) {
    auto index = clang_createIndex(0, 1);
    auto unit = clang_parseTranslationUnit(index, path, args, argc, source, source ? 1 : 0,
                                           CXTranslationUnit_None);
    if (!unit) {
        clang_disposeIndex(index);
        return -1;
    }
    Result result{0, !source};
    clang_visitChildren(clang_getTranslationUnitCursor(unit), visit, &result);
    for (unsigned i = 0; i < clang_getNumDiagnostics(unit); ++i) {
        auto diagnostic = clang_getDiagnostic(unit, i);
        if (clang_getDiagnosticSeverity(diagnostic) >= CXDiagnostic_Error) {
            result.maximum = -1;
        }
        clang_disposeDiagnostic(diagnostic);
    }
    clang_disposeTranslationUnit(unit);
    clang_disposeIndex(index);
    return result.maximum;
}
} // namespace

int main(int argc, const char** argv) {
    if (argc < 2) {
        return 2;
    }
    if (std::string_view(argv[1]) == "--self-test") {
        constexpr char test[] =
            "__attribute__((objc_root_class)) @interface A @end\n@implementation "
            "A\n-(void)f:(int)x{ if(x)if(x)if(x)if(x)if(x)if(x)++x; }\n@end\n";
        CXUnsavedFile file{"method.mm", test, sizeof(test) - 1};
        return check(file.Filename, 0, nullptr, &file) == 21 ? 0 : 1;
    }
    const int maximum = check(argv[1], argc - 2, argv + 2);
    return maximum < 0 || maximum > limit;
}
