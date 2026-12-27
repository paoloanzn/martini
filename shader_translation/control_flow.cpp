#include "shader_translation/control_flow.hpp"

#include <algorithm>
#include <ranges>
namespace martini::shader {
namespace {
using Blocks = std::vector<Block>;
using List = std::vector<size_t>;
constexpr auto missing = SIZE_MAX;
std::vector<uint32_t> leaders(std::span<const Instruction> code) {
    std::vector<uint32_t> offsets{0};
    for (size_t i = 0; i < code.size(); ++i) {
        const auto& ins = code[i];
        if (ins.name().empty()) {
            throw Error("unknown opcode");
        }
        if (ins.flow == Instruction::jump || ins.flow == Instruction::branch) {
            offsets.push_back(ins.target);
        }
        if (ins.flow != Instruction::next && i + 1 < code.size()) {
            offsets.push_back(code[i + 1].offset);
        }
    }
    std::ranges::sort(offsets);
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    return offsets;
}
void terminate(Block& block, const Instruction& ins, const std::vector<uint32_t>& offsets,
               size_t index) {
    if (ins.flow == Instruction::stop) {
        block.exit = ins.name() == "s_setpc_b64" ? Block::indirect : Block::end;
        return;
    }
    if (ins.flow != Instruction::jump && index + 1 >= offsets.size()) {
        throw Error("falls off the code");
    }
    block.exit = Block::jump;
    if (ins.flow == Instruction::next) {
        block.targets[0] = index + 1;
        return;
    }
    auto found = std::ranges::lower_bound(offsets, ins.target);
    if (found == offsets.end() || *found != ins.target) {
        throw Error("jump into a block");
    }
    block.targets[0] = found - offsets.begin();
    if (ins.flow != Instruction::branch) {
        return;
    }
    if (ins.encoding == Encoding::sopp && block.targets[0] == index + 1) {
        --block.last;
        return;
    }
    block.exit = Block::branch;
    block.targets[1] = index + 1;
}
Blocks partition(std::span<const Instruction> code) {
    const auto offsets = leaders(code);
    Blocks blocks(offsets.size());
    size_t cursor = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto& block = blocks[i];
        block.offset = offsets[i];
        block.first = cursor;
        if (cursor == code.size() || code[cursor].offset != block.offset) {
            throw Error("jump into a block");
        }
        do {
            ++cursor;
        } while (cursor < code.size() &&
                 (i + 1 == blocks.size() || code[cursor].offset < offsets[i + 1]));
        block.last = cursor;
        terminate(block, code[cursor - 1], offsets, i);
    }
    return blocks;
}
void connect(Blocks& blocks) {
    for (auto& block : blocks) {
        block.predecessors.clear();
    }
    for (size_t i = 0; i < blocks.size(); ++i) {
        for (auto to : blocks[i].successors()) {
            blocks[to].predecessors.push_back(i);
        }
    }
    if (!blocks.front().predecessors.empty()) {
        throw Error("a branch to the program entry");
    }
}
using Mask = std::vector<uint8_t>;
struct Frame {
    size_t id, edge = 0;
};
List traversal(const Blocks& blocks, Mask unseen) {
    List order;
    order.reserve(blocks.size());
    std::vector<Frame> stack;
    for (size_t root = 0; root < blocks.size(); ++root) {
        if (!unseen[root]) {
            continue;
        }
        unseen[root] = 0;
        stack.push_back({root});
        while (!stack.empty()) {
            auto& current = stack.back();
            auto edges = blocks[current.id].successors();
            if (current.edge == edges.size()) {
                order.push_back(current.id);
                stack.pop_back();
                continue;
            }
            auto next = edges[current.edge++];
            if (unseen[next]) {
                unseen[next] = 0;
                stack.push_back({next});
            }
        }
    }
    std::ranges::reverse(order);
    return order;
}
size_t intersect(size_t left, size_t right, const List& idom, const List& rank) {
    while (left != right) {
        if (rank[left] > rank[right]) {
            left = idom[left];
        } else {
            right = idom[right];
        }
    }
    return left;
}
size_t commonDominator(const Block& block, const List& idom, const List& rank) {
    size_t parent = missing;
    for (auto p : block.predecessors) {
        if (idom[p] == missing) {
            continue;
        }
        parent = parent == missing ? p : intersect(parent, p, idom, rank);
    }
    return parent;
}
List dominators(const Blocks& blocks, const List& order, const List& rank) {
    List idom(blocks.size(), missing);
    idom[0] = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto id : order) {
            if (id == 0) {
                continue;
            }
            auto parent = commonDominator(blocks[id], idom, rank);
            if (parent != idom[id]) {
                changed = true;
                idom[id] = parent;
            }
        }
    }
    return idom;
}
bool reducible(const ControlFlow& graph, const List& rank) {
    for (auto from : graph.order) {
        for (auto target : graph.blocks[from].successors()) {
            if (rank[target] < rank[from] &&
                intersect(from, target, graph.dominator, rank) != target) {
                return false;
            }
        }
    }
    return true;
}
// The second pass traverses the transposed graph. Ignore singleton cycles:
// they cannot have two distinct headers.
std::vector<List> cycles(const Blocks& blocks, Mask unseen) {
    auto order = traversal(blocks, unseen);
    std::vector<List> groups;
    for (auto root : order) {
        if (!unseen[root]) {
            continue;
        }
        List group{root};
        unseen[root] = 0;
        for (size_t i = 0; i < group.size(); ++i) {
            for (auto p : blocks[group[i]].predecessors) {
                if (unseen[p]) {
                    group.push_back(p);
                    unseen[p] = 0;
                }
            }
        }
        if (group.size() > 1) {
            std::ranges::sort(group);
            groups.push_back(std::move(group));
        }
    }
    std::ranges::sort(groups, {}, [](const List& group) { return group.front(); });
    return groups;
}
struct Loop {
    Mask inside;
    List entries;
};
Loop describe(const Blocks& blocks, const List& group) {
    Loop loop{Mask(blocks.size()), {}};
    for (auto id : group) {
        loop.inside[id] = 1;
    }
    for (auto id : group) {
        if (std::ranges::any_of(blocks[id].predecessors, [&](auto p) { return !loop.inside[p]; })) {
            loop.entries.push_back(id);
        }
    }
    return loop;
}
Loop findLoop(const Blocks& blocks) {
    auto groups = cycles(blocks, Mask(blocks.size(), 1));
    std::ranges::reverse(groups);
    while (!groups.empty()) {
        auto loop = describe(blocks, groups.back());
        groups.pop_back();
        if (loop.entries.size() > 1) {
            return loop;
        }
        if (loop.entries.empty()) {
            continue;
        }
        loop.inside[loop.entries.front()] = 0;
        auto nested = cycles(blocks, std::move(loop.inside));
        for (auto& child : nested | std::views::reverse) {
            groups.push_back(std::move(child));
        }
    }
    throw Error("irreducible control flow");
}
void appendCopies(Blocks& blocks, const List& copies, const List& ordered) {
    for (auto id : ordered) {
        Block copy = blocks[id];
        for (auto& to : std::span(copy.targets).first(copy.edgeCount())) {
            if (copies[to] != missing) {
                to = copies[to];
            }
        }
        blocks.push_back(std::move(copy));
    }
}
void copyEntry(Blocks& blocks, const Loop& loop, size_t header, size_t entry) {
    List copies(blocks.size(), missing), ordered, pending{entry};
    while (!pending.empty()) {
        auto id = pending.back();
        pending.pop_back();
        if (copies[id] != missing) {
            continue;
        }
        copies[id] = blocks.size() + ordered.size();
        ordered.push_back(id);
        for (auto to : blocks[id].successors()) {
            if (loop.inside[to] && to != header) {
                pending.push_back(to);
            }
        }
    }
    appendCopies(blocks, copies, ordered);
    for (auto from : blocks[entry].predecessors) {
        if (!loop.inside[from]) {
            std::ranges::replace(blocks[from].targets, entry, copies[entry]);
        }
    }
}
} // namespace
ControlFlow controlFlow(std::span<const Instruction> code) {
    ControlFlow result{partition(code), {}, {}};
    auto& blocks = result.blocks;
    const auto limit = 4 * blocks.size() + 64;
    for (;;) {
        connect(blocks);
        result.order = traversal(blocks, Mask(blocks.size(), 1));
        if (result.order.front() != 0) {
            throw Error("unreachable block");
        }
        List rank(blocks.size());
        for (size_t i = 0; i < blocks.size(); ++i) {
            rank[result.order[i]] = i;
        }
        result.dominator = dominators(blocks, result.order, rank);
        if (reducible(result, rank)) {
            return result;
        }
        if (blocks.size() >= limit) {
            throw Error("irreducible control flow");
        }
        auto loop = findLoop(blocks);
        std::ranges::sort(loop.entries, {}, [&](size_t id) { return rank[id]; });
        copyEntry(blocks, loop, loop.entries[0], loop.entries[1]);
    }
}
} // namespace martini::shader
