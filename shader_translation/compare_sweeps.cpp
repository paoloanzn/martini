#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace {
struct Record {
    std::string status, detail;
    uint64_t ms;
};
using Sweep = std::map<std::string, Record>;
std::string normalize(const std::string& value) {
    static const std::regex offset("GFX10 code at 0x[0-9A-Fa-f]+: ");
    static const std::regex range("dwords [0-9]+ to [0-9]+");
    return std::regex_replace(std::regex_replace(value, offset, ""), range, "dwords");
}
Sweep readSweep(std::istream& input) {
    Sweep rows;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string name, time;
        Record record{};
        if (!std::getline(row, name, '\t') || !std::getline(row, record.status, '\t') ||
            !std::getline(row, record.detail, '\t') || !std::getline(row, time)) {
            throw std::runtime_error("expected four columns in sweep");
        }
        auto [p, ec] = std::from_chars(time.data(), time.data() + time.size(), record.ms);
        if (ec != std::errc{} || p != time.data() + time.size()) {
            throw std::runtime_error("invalid shader duration");
        }
        if (record.status == "refused") {
            record.detail = normalize(record.detail);
        }
        if (name.empty() || record.detail.empty() || !rows.emplace(name, record).second) {
            throw std::runtime_error("duplicate or empty shader record");
        }
    }
    if (!input.eof() || rows.empty()) {
        throw std::runtime_error("missing or empty sweep");
    }
    return rows;
}
struct Result {
    size_t matches = 0, changed = 0, missing = 0, extra = 0, invalid = 0, slower = 0;
    uint64_t before = 0, after = 0;
    bool passed() const {
        return !(changed || missing || extra || invalid) && before >= after;
    }
};
Result compare(const Sweep& original, const Sweep& candidate) {
    Result result;
    for (auto& [name, first] : original) {
        auto it = candidate.find(name);
        if (it == candidate.end()) {
            ++result.missing;
            continue;
        }
        auto& next = it->second;
        result.before += first.ms;
        result.after += next.ms;
        result.slower += next.ms > first.ms;
        if (first.status != next.status || first.detail != next.detail) {
            ++result.changed;
        } else if (first.status != "ok" && first.status != "refused") {
            ++result.invalid;
        } else {
            ++result.matches;
        }
    }
    result.extra = candidate.size() - (original.size() - result.missing);
    return result;
}
bool selfTest() {
    std::istringstream a("a\tok\tabcd\t2\nb\trefused\tGFX10 code at 0x4: x\t1\n");
    std::istringstream b("b\trefused\tGFX10 code at 0x24: x\t1\na\tok\tabcd\t1\n");
    auto reference = readSweep(a);
    auto candidate = readSweep(b);
    if (!compare(reference, candidate).passed()) {
        return false;
    }
    candidate.at("a").ms = 4;
    if (compare(reference, candidate).passed()) {
        return false;
    }
    candidate.at("a") = {"ok", "bad", 0};
    if (compare(reference, candidate).passed()) {
        return false;
    }
    candidate.erase("a");
    return !compare(reference, candidate).passed() && !compare(candidate, reference).passed();
}
int run(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
        return selfTest() ? 0 : 1;
    }
    if (argc != 3) {
        throw std::runtime_error("usage: compare-sweeps reference.tsv candidate.tsv");
    }
    std::ifstream original(argv[1]), candidate(argv[2]);
    auto result = compare(readSweep(original), readSweep(candidate));
    std::cout << "matches=" << result.matches << " changed=" << result.changed
              << " missing=" << result.missing << " extra=" << result.extra
              << " invalid=" << result.invalid << " slower=" << result.slower
              << " reference_ms=" << result.before << " candidate_ms=" << result.after << '\n';
    return result.passed() ? 0 : 1;
}
} // namespace
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
