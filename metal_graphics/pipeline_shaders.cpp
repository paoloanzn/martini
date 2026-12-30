#include "pipeline_shaders.hpp"

#include "resource_footprints.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <llvm-c/blake3.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <unistd.h>
#include <utility>
namespace martini::xbox {
ShaderStats& shaderStats() {
    static ShaderStats stats;
    return stats;
}
uint64_t ShaderStats::Counts::refusals() const {
    auto count = meshOverLimit + refusedPastCap;
    for (const auto& entry : refused) {
        count += entry.second;
    }
    return count;
}
ShaderStats::Counts ShaderStats::snapshot() const {
    std::scoped_lock guard(lock_);
    return counts_;
}
void ShaderStats::made(bool split) {
    std::scoped_lock guard(lock_);
    ++counts_.pipelines;
    counts_.meshSplit += split;
}
// Count only at the title's first use of a completed variant. Warm-up itself
// does not acquire a draw and must not appear as an ahead/late observation.
void ShaderStats::countSolid(const GraphicsSettings& settings, unsigned colors, bool integer,
                             bool ready) {
    bool writesDepth = settings.depth[0] && settings.depth[1];
    if (!(writesDepth && colors == 6) && !integer && settings.topology != 19) {
        return;
    }
    std::scoped_lock guard(lock_);
    ++(ready ? counts_.solidAhead : counts_.solidLate);
}
void ShaderStats::hit() {
    std::scoped_lock guard(lock_);
    ++counts_.cached;
}
void ShaderStats::translated(bool cached, bool form) {
    std::scoped_lock guard(lock_);
    if (cached) {
        ++counts_.shaderHits;
    } else {
        ++counts_.shaderMisses;
        counts_.formsLate += form;
    }
}
void ShaderStats::deferred() {
    std::scoped_lock guard(lock_);
    if (std::has_single_bit(++counts_.putOff)) {
        std::fprintf(stderr, "pipelines put off for compilation: %llu\n",
                     static_cast<unsigned long long>(counts_.putOff));
    }
}
void ShaderStats::refuse(std::string_view what, std::string_view reason) {
    // checkMesh records the backend footprint failure separately, once. The
    // compiler still propagates its diagnostic through the common error path.
    if (reason == "mesh pass exceeds Metal output storage") {
        return;
    }
    auto key = std::format("{}: {}", what, reason);
    std::scoped_lock guard(lock_);
    auto& entries = counts_.refused;
    auto it = std::ranges::find(entries, key,
                                [](const auto& entry) -> const auto& { return entry.first; });
    if (it != entries.end()) {
        ++it->second;
    } else if (entries.size() < 256) {
        std::fprintf(stderr, "shader refused: %s\n", key.c_str());
        entries.emplace_back(std::move(key), 1);
    } else if (++counts_.refusedPastCap == 1) {
        std::fprintf(stderr, "shader refused: %s (256 reasons listed, counting further refusals)\n",
                     key.c_str());
    }
}
void ShaderStats::meshLimit(std::string_view name, unsigned bytes) {
    std::scoped_lock guard(lock_);
    ++counts_.meshOverLimit;
    if (meshLimits_.emplace(name).second) {
        std::fprintf(stderr, "mesh output %.*s: %u bytes exceed Metal's 32768-byte limit\n",
                     int(name.size()), name.data(), bytes);
    }
}
FrameBudget::Duration FrameBudget::left(uint64_t frame, uint64_t now, Duration limit) {
    if (!started_ || frame_ != frame) {
        frame_ = frame;
        started_ = now;
        crashed_ = false;
    }
    auto elapsed = now - std::min(now, *started_);
    if (crashed_ || limit.count() <= 0 || elapsed >= uint64_t(limit.count())) {
        return Duration::zero();
    }
    return limit - Duration(elapsed);
}
void FrameBudget::spend(uint64_t frame, uint64_t now) {
    left(frame, now);
    crashed_ = true;
}
bool FirstBinds::add(std::string_view hash) {
    if (known_.size() == 16384 || !RetainedShaders::valid(hash)) {
        return false;
    }
    if (!known_.emplace(hash).second) {
        return false;
    }
    order_.append(hash).push_back('\n');
    return true;
}
void FirstBinds::parse(std::string_view text) {
    constexpr std::string_view spaces = " \t\r\v\f";
    while (!text.empty()) {
        auto end = text.find('\n');
        auto line = text.substr(0, end);
        auto start = line.find_first_not_of(spaces);
        if (start != line.npos) {
            add(line.substr(start, line.find_last_not_of(spaces) - start + 1));
        }
        text.remove_prefix(end == text.npos ? text.size() : end + 1);
    }
    written_ = size();
}
std::optional<std::string> FirstBinds::due(bool flush) {
    if (size() < written_ + (flush ? 1 : 64)) {
        return std::nullopt;
    }
    written_ = size();
    return order_;
}
namespace fs = std::filesystem;
namespace {
ShaderDigest shaderDigest(shader::Bytes bytes) {
    llvm_blake3_hasher state;
    llvm_blake3_hasher_init(&state);
    llvm_blake3_hasher_update(&state, bytes.data(), bytes.size());
    ShaderDigest digest;
    llvm_blake3_hasher_finalize(&state, digest.data(), digest.size());
    return digest;
}
std::string shortHash(const ShaderDigest& digest) {
    uint64_t key;
    std::memcpy(&key, digest.data(), sizeof(key));
    return std::format("{:016x}", std::byteswap(key));
}
} // namespace
std::string RetainedShaders::hash(shader::Bytes bytes) {
    return shortHash(shaderDigest(bytes));
}
bool RetainedShaders::valid(std::string_view name) {
    return name.size() == 16 &&
           std::ranges::all_of(name, [](unsigned char ch) { return std::isxdigit(ch); });
}
std::vector<uint8_t> RetainedShaders::read(const Path& file) {
    std::error_code ec;
    auto size = fs::file_size(file, ec);
    if (ec || !size || size > 64ull * 1024 * 1024 || !valid(file.filename().string())) {
        return {};
    }
    std::ifstream input(file, std::ios::binary);
    std::vector<uint8_t> bytes(size);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), size) || input.peek() != EOF ||
        hash(bytes) != file.filename().string()) {
        return {};
    }
    return bytes;
}
bool RetainedShaders::keep(shader::Bytes bytes) const {
    if (directory.empty() || bytes.empty()) {
        return false;
    }
    auto location = directory / "containers";
    auto file = location / hash(bytes);
    std::error_code ec;
    fs::last_write_time(file, fs::file_time_type::clock::now(), ec);
    if (!ec && fs::file_size(file, ec) == bytes.size() && std::ranges::equal(read(file), bytes)) {
        return true;
    }
    fs::create_directories(location, ec);
    if (ec) {
        return false;
    }
    auto temporary = file;
    static std::atomic_uint64_t serial;
    temporary +=
        std::format(".{}.{}.tmp", getpid(), serial.fetch_add(1, std::memory_order_relaxed));
    std::ofstream out(temporary, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    out.close();
    if (out) {
        fs::rename(temporary, file, ec);
    }
    if (!out || ec) {
        fs::remove(temporary, ec);
        return false;
    }
    return true;
}
std::vector<RetainedShaders::Path> RetainedShaders::kept() const {
    std::vector<Path> paths;
    if (!directory.empty()) {
        std::error_code ec;
        for (fs::directory_iterator it(directory / "containers", ec);
             !ec && it != fs::directory_iterator(); it.increment(ec)) {
            auto& path = it->path();
            if (valid(path.filename().string())) {
                paths.push_back(path);
            }
        }
        std::ranges::sort(paths);
    }
    return paths;
}
void RetainedShaders::link(const Pair& pair) const {
    auto& [mesh, pixel] = pair;
    if (directory.empty() || !valid(mesh) || (pixel && !valid(*pixel))) {
        return;
    }
    auto folder = directory / "linked-pairs";
    auto file = folder / (mesh + "-" + pixel.value_or("none"));
    std::error_code ec;
    fs::create_directories(folder, ec);
    if (!ec && std::ofstream(file, std::ios::app)) {
        fs::last_write_time(file, fs::file_time_type::clock::now(), ec);
    }
}
std::vector<RetainedShaders::Pair> RetainedShaders::pairs() const {
    std::vector<Pair> links;
    if (directory.empty()) {
        return links;
    }
    std::error_code ec;
    for (fs::directory_iterator it(directory / "linked-pairs", ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        auto name = it->path().filename().string();
        if (name.find('-') != 16) {
            continue;
        }
        auto mesh = name.substr(0, 16), pixel = name.substr(17);
        if (valid(mesh) && (pixel == "none" || valid(pixel))) {
            links.emplace_back(mesh, pixel == "none" ? std::nullopt : std::optional(pixel));
        }
    }
    std::ranges::sort(links);
    return links;
}
std::vector<uint8_t> computeContainer(std::span<const Bytecode, 4> codes, shader::Bytes root) {
    constexpr uint32_t kinds[] = {0, 1, 6, 7, 0x30535452}; // RTS0
    uint32_t count = 4 + !root.empty();
    std::vector<uint8_t> payload(16 + 16 * count);
    for (uint32_t i = 0; i < count; ++i) {
        auto part = i == 4 ? Bytecode{root.data(), root.size()} : codes[i];
        if (!part.data || !part.size || part.size > (1u << 22)) {
            throw shader::Error("bad compute record");
        }
        payload.resize((payload.size() + 15) & ~size_t(15));
        uint32_t entry[] = {kinds[i], uint32_t(payload.size()), uint32_t(part.size), 0};
        std::memcpy(payload.data() + 16 + i * 16, entry, sizeof(entry));
        payload.insert(payload.end(), part.data, part.data + part.size);
    }
    uint32_t header[] = {0x58505346, 1, count, uint32_t(payload.size())}; // FSPX
    std::memcpy(payload.data(), header, sizeof(header));
    return shader::build(std::array{shader::Part{"ACCC", payload}});
}
namespace {
std::array<std::atomic_size_t, 4> held;
std::array<std::atomic_size_t, 3> readBack;
constexpr auto relaxed = std::memory_order_relaxed;
bool readTitle(uintptr_t at, void* bytes, size_t count) {
    mach_vm_size_t size = 0;
    return at &&
           mach_vm_read_overwrite(mach_task_self(), at, count, reinterpret_cast<uintptr_t>(bytes),
                                  &size) == KERN_SUCCESS &&
           size == count;
}
bool spilled(const shader::Program& program) {
    auto users = (program.configuration >> 1) & 31;
    if (program.stage != shader::Program::cs || users < 2) {
        return false;
    }
    unsigned first = UINT32_MAX;
    for (auto& param : program.roots) {
        if (param.words && param.user >= users) {
            first = std::min(first, unsigned(param.user));
        }
    }
    return first == 16;
}
bool copyShape(const shader::Program& program) {
    unsigned descriptors = 0;
    for (auto& resource : program.resources) {
        if (resource.type != 1) {
            continue;
        }
        if (resource.slot > 1 || resource.kind != 3 * resource.slot ||
            (descriptors & (1u << resource.slot))) {
            return false;
        }
        descriptors |= 1u << resource.slot;
    }
    return descriptors == 3;
}
bool named(shader::Bytes data, size_t length, std::string_view hash) {
    while (data.size() >= length) {
        auto end = std::ranges::find(data, 0);
        auto size = size_t(end - data.begin());
        if (size >= length && shortHash(shaderDigest(data.first(length))) == hash) {
            return true;
        }
        data = data.subspan(std::min(size + 1, data.size()));
    }
    return false;
}
std::string_view option(const char* key, std::string_view fallback = {}) {
    auto value = std::getenv(key);
    return value ? value : fallback;
}
std::string_view trimOption(std::string_view text) {
    constexpr std::string_view spaces = " \t\n\v\r\f";
    auto first = text.find_first_not_of(spaces);
    if (first == text.npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(spaces) - first + 1);
}
std::optional<uint32_t> optionNumber(std::string_view text, int base = 10) {
    if (base == 10 && text.starts_with('+')) {
        text.remove_prefix(1);
    }
    if (text.empty()) {
        return {};
    }
    uint32_t n = 0;
    auto end = text.data() + text.size();
    auto [rest, ec] = std::from_chars(text.data(), end, n, base);
    if (ec != std::errc{} || rest != end) {
        return {};
    }
    return n;
}
std::vector<std::string> optionList(std::string_view value) {
    std::vector<std::string> names;
    while (!value.empty()) {
        auto comma = value.find(',');
        auto word = trimOption(value.substr(0, comma));
        if (!word.empty()) {
            auto& name = names.emplace_back(word);
            std::ranges::transform(name, name.begin(),
                                   [](unsigned char c) { return char(std::tolower(c)); });
        }
        if (comma == value.npos) {
            break;
        }
        value.remove_prefix(comma + 1);
    }
    return names;
}
// An absent list disables queries, while "1" selects every program. The count
// switch only assigns slots to explicit prefixes, never to an unbounded list.
std::optional<std::vector<std::string>> namedPrograms(std::string_view value) {
    value = trimOption(value);
    if (value == "1") {
        return std::vector<std::string>{};
    }
    auto names = optionList(value);
    if (value == "0" || names.empty()) {
        return {};
    }
    return names;
}
struct RayPrograms {
    std::optional<std::vector<std::string>> queries =
        option("MARTINI_METAL_RT") == "1" ? namedPrograms(option("MARTINI_RAY_QUERIES"))
                                          : std::nullopt;
    bool alternating = queries && option("MARTINI_AB_SCHEDULE").contains("RAY_QUERIES");
    std::vector<std::string> counted =
        namedPrograms(option("MARTINI_RAY_COUNT")).value_or(std::vector<std::string>{});
    static constexpr unsigned own = RayCount::programs / 2;
    RayPrograms() {
        auto limit = alternating ? own : RayCount::programs;
        if (counted.size() > limit) {
            counted.resize(limit);
        }
    }
    static bool matches(const ShaderDigest& digest, std::string_view prefix) {
        if (prefix.size() > digest.size() * 2) {
            return false;
        }
        constexpr std::string_view hex = "0123456789abcdef";
        for (size_t n = 0; n < prefix.size(); ++n) {
            auto byte = digest[n / 2];
            if (prefix[n] != hex[(n & 1) ? byte & 15 : byte >> 4]) {
                return false;
            }
        }
        return true;
    }
    bool selects(const ShaderDigest& digest) const {
        return queries &&
               (queries->empty() || std::ranges::any_of(*queries, [&](const auto& prefix) {
                    return matches(digest, prefix);
                }));
    }
    static uint32_t queryReach() {
        std::string text(trimOption(option("MARTINI_RAY_QUERY_REACH")));
        char* end = nullptr;
        auto value = std::strtof(text.c_str(), &end);
        return end == text.c_str() + text.size() && value > 0 ? std::bit_cast<uint32_t>(value) : 0;
    }
    const uint32_t reach = queryReach();
    const bool seated =
        optionNumber(trimOption(option("MARTINI_METAL_RT_TOP_REFIT"))).value_or(0) > 0;
    std::optional<unsigned> base(const ShaderDigest& digest, bool software) const {
        if (counted.empty()) {
            return {};
        }
        auto it = std::ranges::find_if(counted,
                                       [&](const auto& prefix) { return matches(digest, prefix); });
        if (it == counted.end()) {
            return {};
        }
        auto index = unsigned(it - counted.begin()) + (alternating && software ? own : 0);
        return index * RayCount::stride;
    }
};
const RayPrograms& rayPrograms() {
    static const RayPrograms names;
    return names;
}
struct SecondPick {
    uint32_t program = 0, mask = 0;
    bool named = false, positive = true;
    bool takes(uint32_t hash, size_t place) const {
        if (named) {
            return (hash == program) == positive;
        }
        return !mask || bool(place & mask) == positive;
    }
    static std::optional<SecondPick> parse(std::string_view entry) {
        bool alone = !entry.starts_with('-');
        if (!alone) {
            entry.remove_prefix(1);
        }
        bool byName = entry.size() == 8;
        auto value = optionNumber(entry, byName ? 16 : 10);
        if (!value) {
            return {};
        }
        if (byName) {
            return SecondPick{*value, 0, true, alone};
        }
        if (!alone || *value > 20) {
            return {};
        }
        if (!*value) {
            return SecondPick{};
        }
        return SecondPick{0, 1u << ((*value - 1) % 10), false, *value <= 10};
    }
};
uint32_t secondBits() {
    static const auto bits = optionNumber(trimOption(option("MARTINI_SHADER_OPT_B"))).value_or(0);
    return bits;
}
// Only the two switches that change shader dispatch are consumed here. A
// present publishes the phase and its switches as one snapshot; encoders
// never advance time or observe a pick from a different phase.
struct ShaderPhases {
    using Clock = std::chrono::steady_clock;
    static constexpr unsigned queries = 1, second = 2, both = queries | second;
    static constexpr uint64_t phaseStep = 4;
    std::mutex lock;
    std::optional<Clock::time_point> started, lastPoll;
    std::optional<fs::path> path;
    uint64_t interval = 0;
    std::vector<unsigned> sets;
    std::atomic_uint64_t published = both;
    explicit ShaderPhases(std::string_view spec) {
        spec = trimOption(spec);
        if (spec.starts_with('@')) {
            path.emplace(spec.substr(1));
        } else if (!spec.empty()) {
            parse(spec);
        }
    }
    static unsigned assignment(std::string_view key) {
        constexpr std::string_view prefix = "MARTINI_";
        if (key.starts_with(prefix)) {
            key.remove_prefix(prefix.size());
        }
        if (key == "RAY_QUERIES") {
            return rayPrograms().alternating ? queries : 0;
        }
        if (key == "SHADER_OPT_B") {
            return secondBits() ? second : 0;
        }
        return 0;
    }
    static std::string_view take(std::string_view& text, char delimiter) {
        auto at = text.find(delimiter);
        auto first = text.substr(0, at);
        text = at == text.npos ? std::string_view{} : text.substr(at + 1);
        return trimOption(first);
    }
    static std::optional<unsigned> parseSet(std::string_view text) {
        unsigned seen = 0, on = both;
        if (text.empty() || text.ends_with(',')) {
            return {};
        }
        while (!text.empty()) {
            auto item = take(text, ',');
            auto bit = assignment(take(item, '='));
            auto value = optionNumber(trimOption(item));
            if (!bit || (seen & bit) || !value || *value > 1) {
                return {};
            }
            seen |= bit;
            if (*value == 0) {
                on &= ~bit;
            }
        }
        return on | (seen << 2);
    }
    void parse(std::string_view spec) {
        auto text = take(spec, ';');
        spec = trimOption(spec);
        if (!spec.ends_with('s') || text.empty() || text.ends_with('/')) {
            return;
        }
        auto seconds = optionNumber(spec.substr(0, spec.size() - 1));
        if (!seconds || *seconds < 2) {
            return;
        }
        while (!text.empty()) {
            auto set = parseSet(take(text, '/'));
            if (!set) {
                sets.clear();
                return;
            }
            sets.push_back(*set);
        }
        if (sets.size() == 1) {
            sets.push_back(sets.front() ^ (sets.front() >> 2));
        }
        interval = *seconds;
    }
    void arm(Clock::time_point now) {
        if (!path || (lastPoll && now - *lastPoll < std::chrono::seconds(1))) {
            return;
        }
        lastPoll = now;
        std::error_code error;
        if (!fs::exists(*path, error) && !error) {
            return;
        }
        std::ifstream input(*path);
        path.reset();
        if (input) {
            parse(std::string(std::istreambuf_iterator<char>(input), {}));
        }
    }
    void present(Clock::time_point now) {
        std::scoped_lock guard(lock);
        arm(now);
        if (sets.empty() || (started && now - *started < std::chrono::seconds(interval))) {
            return;
        }
        uint64_t phase = started ? published.load(relaxed) / phaseStep + 1 : 0;
        started = now;
        published.store(phase * phaseStep + (sets[phase % sets.size()] & both), relaxed);
    }
};
ShaderPhases& shaderPhases() {
    static ShaderPhases phases(option("MARTINI_AB_SCHEDULE"));
    return phases;
}
struct SecondForms {
    std::mutex lock;
    std::vector<uint32_t> keys;
    std::vector<SecondPick> picks;
    std::atomic_uint64_t shortViews = 0;
    std::unordered_set<std::string> reportedShort;
    std::map<std::string, bool, std::less<>> ownWalks;
    SecondForms() {
        for (auto& text : optionList(option("MARTINI_SHADER_OPT_B_PICK"))) {
            auto value = SecondPick::parse(text);
            if (!value) {
                picks.clear();
                break;
            }
            picks.push_back(*value);
        }
    }
};
SecondForms& secondForms() {
    static SecondForms forms;
    return forms;
}
} // namespace
void registerSecondForm(std::string_view hash) {
    auto key = optionNumber(hash.substr(0, 8), 16);
    if (!key || hash.size() < 8) {
        return;
    }
    auto& forms = secondForms();
    std::scoped_lock guard(forms.lock);
    auto at = std::ranges::lower_bound(forms.keys, *key);
    if (at == forms.keys.end() || *at != *key) {
        forms.keys.insert(at, *key);
    }
}
// A second recording sees the same ray inputs only for image-only writes.
// A store to a buffer or any atomic would leave an extra guest-visible effect.
static bool imageWritesOnly(std::span<const shader::Program> stages) {
    if (stages.empty()) {
        return false;
    }
    for (const auto& stage : stages) {
        for (const auto& op : shader::decode(stage.code)) {
            auto name = op.name();
            if (name.contains("atomic") ||
                (name.contains("store") && !name.starts_with("image_"))) {
                return false;
            }
        }
    }
    return true;
}
void registerSecondForm(std::string_view hash, const shader::MetalProgram& first,
                        const shader::MetalProgram& second,
                        std::span<const shader::Program> stages) {
    if (first.querySources.empty() || !second.querySources.empty()) {
        return registerSecondForm(hash);
    }
    auto& forms = secondForms();
    const auto& rays = rayPrograms();
    bool both = rays.alternating && !rays.counted.empty() && imageWritesOnly(stages);
    std::scoped_lock guard(forms.lock);
    forms.ownWalks.insert_or_assign(std::string(hash), both);
}
static bool sameRays(std::string_view hash) {
    auto& forms = secondForms();
    std::scoped_lock guard(forms.lock);
    auto own = forms.ownWalks.find(hash);
    return own != forms.ownWalks.end() && own->second;
}
uint64_t secondShortCount() {
    return secondForms().shortViews.load(relaxed);
}
bool secondFits(std::string_view hash, const shader::MetalProgram& program,
                const std::function<std::optional<FixedView>(const shader::FixedRead&)>& lookup) {
    if (!program.fixedReads) {
        return true;
    }
    for (const auto& read : *program.fixedReads) {
        auto view = lookup(read);
        if (view && (view->nullView || view->bytes >= read.bytes)) {
            continue;
        }
        auto& forms = secondForms();
        forms.shortViews.fetch_add(1, relaxed);
        std::scoped_lock guard(forms.lock);
        if (forms.reportedShort.emplace(hash).second) {
            std::fprintf(stderr,
                         "compute %.8s selects first form: slot %u entry %u needs %u bytes, "
                         "found %s%llu\n",
                         hash.data(), read.slot, read.entry, read.bytes, view ? "" : "unknown ",
                         static_cast<unsigned long long>(view ? view->bytes : 0));
        }
        return false;
    }
    return true;
}
namespace {
// native/shaders.rs configures only this pixel program for the measured step.
bool realTimeExposure() {
    static const bool enabled = option("MARTINI_EXPOSURE_REALTIME") == "1";
    return enabled;
}
std::optional<uint32_t> frameSecondsAt(const PipelineShader& owner) {
    if (realTimeExposure() && owner.stage == ShaderStage::pixel &&
        owner.hash == "00fae01469d3945d") {
        return 0x3a4u;
    }
    return {};
}
std::atomic_uint32_t frameStep{std::bit_cast<uint32_t>(1.0f / 15.0f)};
void noteInterval() {
    using Clock = std::chrono::steady_clock;
    static std::mutex lock;
    static std::optional<Clock::time_point> last;
    std::scoped_lock guard(lock);
    auto now = Clock::now();
    if (last) {
        auto seconds = std::chrono::duration<float>(now - *last).count();
        frameStep.store(std::bit_cast<uint32_t>(std::clamp(seconds, 1.0f / 60.0f, 1.0f)), relaxed);
    }
    last = now;
}
} // namespace
uint32_t shaderFrameStep() {
    return frameStep.load(relaxed);
}
void shaderPresent(bool shown) {
    if (!shown) {
        return;
    }
    if (realTimeExposure()) {
        noteInterval();
    }
    static const bool scheduled = !trimOption(option("MARTINI_AB_SCHEDULE")).empty();
    if (scheduled) {
        shaderPhases().present(ShaderPhases::Clock::now());
    }
}
ComputeDispatch computeDispatch(std::string_view hash, const shader::MetalProgram& primary,
                                const shader::MetalProgram* second, bool structuresReady) {
    if (!second && primary.querySources.empty()) {
        return {};
    }
    auto state = shaderPhases().published.load(relaxed);
    return computeDispatch(hash, primary, second, structuresReady, state & ShaderPhases::queries,
                           state & ShaderPhases::second, state / ShaderPhases::phaseStep);
}
ComputeDispatch computeDispatch(std::string_view hash, const shader::MetalProgram& primary,
                                const shader::MetalProgram* second, bool structuresReady,
                                bool queriesEnabled, bool secondEnabled, size_t phase) {
    const bool traces = !primary.querySources.empty();
    if (traces && second && second->querySources.empty()) {
        // Missing structures always select the title's own walk, even if a
        // phase requests paired recording. Never run a partially bound query.
        if (!structuresReady) {
            return {false, true};
        }
        return {sameRays(hash), rayPrograms().alternating && !queriesEnabled};
    }
    if (traces && !structuresReady) {
        throw shader::Error("missing top-level acceleration structure and software walk");
    }
    return {false, second && (structuresReady || second->querySources.empty()) &&
                       secondFormSelected(hash, secondEnabled, phase)};
}
bool secondFormSelected(std::string_view hash, bool enabled, size_t phase) {
    if (!enabled || hash.size() < 8) {
        return false;
    }
    auto key = optionNumber(hash.substr(0, 8), 16);
    if (!key) {
        return false;
    }
    auto& forms = secondForms();
    std::scoped_lock guard(forms.lock);
    auto at = std::ranges::lower_bound(forms.keys, *key);
    if (at == forms.keys.end() || *at != *key) {
        return false;
    }
    return forms.picks.empty() ||
           forms.picks[phase % forms.picks.size()].takes(*key, at - forms.keys.begin());
}
std::optional<std::string> secondFormsByPlace() {
    if (!std::getenv("MARTINI_SHADER_OPT_B_PICK")) {
        return {};
    }
    auto& forms = secondForms();
    std::scoped_lock guard(forms.lock);
    std::string result;
    for (size_t i = 0; i < forms.keys.size(); ++i) {
        std::format_to(std::back_inserter(result), "{}{}:{:08x}", i ? " " : "", i, forms.keys[i]);
    }
    return result;
}
std::optional<unsigned> PipelineShader::rayCounterBase() const {
    if (stage != ShaderStage::compute) {
        return {};
    }
    return rayPrograms().base(digest, true);
}
RayCount RayCount::of(std::span<const uint32_t> data) {
    if (data.size() != words) {
        throw shader::Error("invalid ray counter size");
    }
    RayCount count;
    count.visits = data[0];
    count.triangles = data[1];
    count.boxes = data[2];
    count.nonempty = data[3];
    auto edge = [](unsigned k) { return double(std::bit_cast<float>((firstBucket + k) << 21)); };
    auto distance = [&](unsigned i) {
        return (edge(i - histogram) + edge(i - histogram + 1)) * 0.5;
    };
    for (unsigned i = histogram; i < words; ++i) {
        count.candidates += data[i];
        count.mean += distance(i) * data[i];
    }
    count.mean /= std::max<uint64_t>(1, count.candidates);
    constexpr unsigned percentile[] = {10, 50, 90};
    for (unsigned j = 0; j < count.at.size() && count.candidates; ++j) {
        auto left = (count.candidates * percentile[j] + 99) / 100;
        for (unsigned i = histogram; i < words; ++i) {
            if (left <= data[i]) {
                count.at[j] = distance(i);
                break;
            }
            left -= data[i];
        }
    }
    return count;
}
void noteRayCounts(std::span<const uint32_t> data, uint64_t frame) {
    const auto& programs = rayPrograms();
    for (size_t offset = 0; offset + RayCount::words <= data.size(); offset += RayCount::words) {
        if (!data[offset]) {
            continue;
        }
        auto site = (offset % RayCount::stride) / RayCount::words;
        auto place = offset / RayCount::stride;
        if (programs.alternating && place >= RayPrograms::own) {
            place -= RayPrograms::own;
        }
        if (place >= programs.counted.size()) {
            continue;
        }
        auto c = RayCount::of(data.subspan(offset, RayCount::words));
        std::fprintf(stderr,
                     "BVH nodes: frame=%llu shader=%s site=%zu%s visits=%u boxes=%u nonempty=%u "
                     "triangles=%u candidates=%llu approx_t_mean=%g p10=%g p50=%g p90=%g\n",
                     frame, programs.counted[place].c_str(), site,
                     site == RayCount::sites - 1 ? "+" : "", c.visits, c.boxes, c.nonempty,
                     c.triangles, c.candidates, c.mean, c.at[0], c.at[1], c.at[2]);
    }
}
namespace {
float strength(const char* name, float fallback) {
    auto text = option(name);
    if (text.empty()) {
        return fallback;
    }
    char* end;
    auto value = std::strtof(text.data(), &end);
    return end != text.data() && (!*end || *end == ',') && std::isfinite(value) && value >= 0
               ? value
               : fallback;
}
std::optional<AmbientRole> ambientCompute(const std::string& hash, shader::Bytes bytes,
                                          bool estimate, bool stream) {
    auto matches = [&](const char* key, std::string_view fallback, size_t length,
                       std::string_view entry) {
        auto selected = option(key, fallback);
        auto selector = selected.substr(0, selected.find(':'));
        return RetainedShaders::valid(selector) ? selector == hash : named(bytes, length, entry);
    };
    if (matches("MARTINI_AMBIENT_PASS", stream ? "34fb51b8a0312e82" : "546300fd7f197dfe", 31,
                "cdab26f31ee31927")) {
        return AmbientRole::resolve;
    }
    if (strength("MARTINI_AMBIENT_REFLECT", 0.5f) > 0 &&
        matches("MARTINI_AMBIENT_REFLECT_PASS", stream ? "6fad2980c2774c90" : "2843d1ad7bad2a96",
                16, "0aff3b1fdfc12fa4")) {
        return AmbientRole::reflection;
    }
    if (estimate && matches("MARTINI_AMBIENT_RADIANCE_PASS", stream ? "" : "bbdaa9795ee289a6", 27,
                            "56194c45852a34cd")) {
        return AmbientRole::radiance;
    }
    if (estimate && strength("MARTINI_AMBIENT_AIR", 1.5f) > 0 &&
        matches("MARTINI_AMBIENT_AIR_PASS", stream ? "" : "7642806bb14db28e", 41,
                "3b8812c437e20469")) {
        return AmbientRole::air;
    }
    return {};
}
// A root appended to a guessed graphics record must not invalidate an older
// configured sky selector. Test the full hash first, then the original FSPG.
std::string withoutRoot(shader::Bytes bytes) {
    try {
        auto container = shader::Container::parse(bytes);
        auto* record = container.part("ACCC");
        if (!record || record->data.size() < 32) {
            return {};
        }
        auto part = record->data;
        auto word = [&](size_t at) {
            uint32_t value;
            std::memcpy(&value, part.data() + at, 4);
            return value;
        };
        size_t end = 16ull + word(8) + word(12);
        if (word(0) != 0x47505346 || word(part.size() - 4) != 0x30535452 ||
            end + 16 + word(part.size() - 8) != part.size()) {
            return {};
        }
        auto size = end + (word(end + 4) ? 8 : word(end) ? 4 : 0);
        for (auto& piece : container.parts) {
            if (piece.tag == "ACCC") {
                piece.data = part.first(size);
            }
        }
        return RetainedShaders::hash(shader::build(container.parts));
    } catch (const shader::Error&) {
        return {};
    }
}
bool skyMatch(std::string_view selector, const std::string& hash, shader::Bytes bytes) {
    if (!RetainedShaders::valid(selector)) {
        return named(bytes, 28, "13f9a7a5e75bb862");
    }
    std::string lower(selector);
    std::ranges::transform(lower, lower.begin(), [](unsigned char ch) { return std::tolower(ch); });
    return lower == hash || lower == withoutRoot(bytes);
}
std::optional<AmbientRole> role(ShaderStage stage, const std::string& hash, shader::Bytes bytes) {
    bool building = option("MARTINI_BVH_BUILDER", "0") != "0";
    if (stage == ShaderStage::compute && !building && hash == "0b922bb75dab88ed" &&
        strength("MARTINI_ALPHA_LIGHT", 1) != 1) {
        return AmbientRole::alpha;
    }
    auto mode = option("MARTINI_AMBIENT", building ? "0" : "1");
    if (mode != "1" && mode != "estimate") {
        return {};
    }
    bool stream = option("MARTINI_CONSOLE_PIPELINES") == "0";
    if (stage == ShaderStage::compute) {
        return ambientCompute(hash, bytes, mode == "estimate", stream);
    }
    if (stage != ShaderStage::pixel || option("MARTINI_AMBIENT_SKY") == "off" ||
        !strength("MARTINI_AMBIENT_SKY", 0.36f)) {
        return {};
    }
    auto sky = option("MARTINI_AMBIENT_SKY_PASS", stream ? "a7cfe758751c20aa" : "816c71f1835ba589");
    if (skyMatch(sky, hash, bytes)) {
        return AmbientRole::sky;
    }
    return {};
}
bool selects(ShaderStage stage, const shader::Program& program) {
    using enum ShaderStage;
    using P = shader::Program;
    constexpr P::Stage hardware[] = {P::vs, P::ps, P::es, P::hs, P::gs, P::ls, P::ms, P::cs};
    return program.stage == hardware[unsigned(stage)];
}
void decodeStage(PipelineShader& result, shader::Bytes bytes) {
    auto parsed = shader::Container::parse(bytes);
    result.dxbc = parsed.digest;
    if (result.stage == ShaderStage::compute) {
        auto* psv = parsed.part("PSV0");
        result.hitShading = psv && named(psv->data, 20, "c0bdda9d3953ed26");
    }
    auto* part = parsed.part("DXIL");
    if (!part) {
        part = parsed.part("ACCC");
    }
    if (!part) {
        throw shader::Error("missing shader payload");
    }
    auto programs = shader::nativeStages(parsed, part->data);
    if (result.stage == ShaderStage::compute) {
        for (auto& program : programs) {
            if (spilled(program)) {
                result.builder = true;
                result.builderCopy |= copyShape(program);
            }
        }
    }
    if (programs.size() > 1) {
        std::erase_if(programs,
                      [&](const auto& program) { return !selects(result.stage, program); });
    }
    if (programs.empty()) {
        throw shader::Error("missing native stages");
    }
    result.stages = std::move(programs);
}
} // namespace
std::array<size_t, 4> heldByKind() {
    return {held[0].load(relaxed), held[1].load(relaxed), held[2].load(relaxed),
            held[3].load(relaxed)};
}
std::array<size_t, 3> readBacks() {
    return {readBack[0].load(relaxed), readBack[1].load(relaxed), readBack[2].load(relaxed)};
}
std::string_view PipelineShader::name() const {
    constexpr std::string_view names[] = {"vertex",   "pixel",         "domain", "hull",
                                          "geometry", "amplification", "mesh",   "compute"};
    return names[unsigned(stage)];
}
PipelineShader::PipelineShader(ShaderStage selected, shader::Bytes bytes, ShaderDigest key,
                               RetainedShaders files)
    : stage(selected), digest(key), hash(shortHash(key)), size(bytes.size()),
      ambient(role(stage, hash, bytes)), files_(std::move(files)),
      held_(std::make_shared<const std::vector<uint8_t>>(bytes.begin(), bytes.end())) {
    // Registration succeeds even for unknown bytecode. Its first use reports
    // the refusal, just like a translator error from the prewarm queue.
    try {
        decodeStage(*this, bytes);
    } catch (const shader::Error& e) {
        refusal = e.what();
    }
    unsigned i = stage == ShaderStage::compute ? 2 : 0;
    held[i].fetch_add(1, relaxed);
    held[i + 1].fetch_add(size, relaxed);
}
PipelineShader::~PipelineShader() {
    release();
}
void PipelineShader::release() const {
    if (held_) {
        unsigned i = stage == ShaderStage::compute ? 2 : 0;
        held[i].fetch_sub(1, relaxed);
        held[i + 1].fetch_sub(size, relaxed);
        held_.reset();
    }
}
const shader::Program& PipelineShader::program() const {
    if (!refusal.empty()) {
        throw shader::Error(refusal);
    }
    return stages.front();
}
PipelineShader::Source PipelineShader::containerAgain() const {
    fs::path file;
    {
        std::lock_guard lock(sourceLock_);
        if (held_) {
            return held_;
        }
        file = kept_;
    }
    if (!file.empty()) {
        auto bytes = RetainedShaders::read(file);
        if (!bytes.empty() && shaderDigest(bytes) == digest) {
            readBack[0].fetch_add(1, relaxed);
            return std::make_shared<const std::vector<uint8_t>>(std::move(bytes));
        }
    }
    auto bytes = std::make_shared<std::vector<uint8_t>>(size);
    if (!readTitle(at.load(relaxed), bytes->data(), size)) {
        readBack[2].fetch_add(1, relaxed);
        throw shader::Error("its container is no longer in title memory");
    }
    if (shaderDigest(*bytes) != digest) {
        readBack[2].fetch_add(1, relaxed);
        throw shader::Error("its container changed since the pipeline was made");
    }
    readBack[1].fetch_add(1, relaxed);
    return bytes;
}
PipelineShader::Source PipelineShader::forCapture() const {
    try {
        return containerAgain();
    } catch (const shader::Error&) {
        return {};
    }
}
void PipelineShader::retain(const RetainedShaders& files) const {
    if (files.directory.empty()) {
        return;
    }
    Source source;
    {
        std::lock_guard lock(sourceLock_);
        source = held_;
    }
    if (!source) {
        return;
    }
    if (files.keep(*source)) {
        std::lock_guard lock(sourceLock_);
        kept_ = files.directory / "containers" / hash;
        release();
    }
}
void PipelineShader::translated(bool refused) const {
    if (auto* dir = std::getenv("MARTINI_DUMP_REFUSED");
        dir && (refused || std::getenv("MARTINI_DUMP_ALL_SHADERS"))) {
        if (auto bytes = forCapture()) {
            std::ofstream out(fs::path(dir) / std::format("{}_{}.bin", name(), hash),
                              std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes->data()), bytes->size());
        }
    }
    if (stage != ShaderStage::vertex && stage != ShaderStage::pixel && stage != ShaderStage::mesh) {
        std::lock_guard lock(sourceLock_);
        release();
    }
}
namespace {
// This backend emits MSL. Keep translations separate from the reference's
// DXIL files. Persist fields, never C++ object layouts, pointers or padding.
class ProgramRecord {
    shader::Bytes input_;
    std::vector<uint8_t>* output_ = nullptr;
    void bytes(void* address, size_t count) {
        if (!count) {
            return;
        }
        if (output_) {
            auto* start = static_cast<uint8_t*>(address);
            output_->insert(output_->end(), start, start + count);
            return;
        }
        if (input_.size() < count) {
            throw shader::Error("truncated shader cache");
        }
        std::memcpy(address, input_.data(), count);
        input_ = input_.subspan(count);
    }
    void fields(auto&... values) {
        (field(values), ...);
    }
    template <std::unsigned_integral T> void field(T& value) {
        bytes(&value, sizeof(value));
    }
    void field(bool& value) {
        uint8_t flag = value;
        field(flag);
        value = flag != 0;
    }
    void field(shader::MetalProgram::RayPath& path) {
        uint8_t value = uint8_t(path);
        field(value);
        if (value > uint8_t(shader::MetalProgram::RayPath::software)) {
            throw shader::Error("invalid cached ray path");
        }
        path = shader::MetalProgram::RayPath(value);
    }
    void field(std::string& value) {
        uint32_t length = value.size();
        field(length);
        if (!output_ && length > input_.size()) {
            throw shader::Error("truncated shader text");
        }
        value.resize(length);
        bytes(value.data(), length);
    }
    template <typename T> void field(std::vector<T>& values) {
        uint32_t count = values.size();
        field(count);
        if (count > 65536 || (!output_ && count > input_.size())) {
            throw shader::Error("invalid shader cache length");
        }
        values.resize(count);
        for (auto& value : values) {
            field(value);
        }
    }
    template <typename T> void field(std::optional<T>& value) {
        bool present = value.has_value();
        field(present);
        if (present) {
            if (!output_) {
                value.emplace();
            }
            field(*value);
        }
    }
    void field(std::array<uint32_t, 4>& sampler) {
        bytes(sampler.data(), sizeof(sampler));
    }
    void field(shader::DescriptorStep& step) {
        unsigned code = step.code;
        fields(code, step.value, step.source);
        if (code > shader::DescriptorStep::read) {
            throw shader::Error("invalid cached descriptor");
        }
        step.code = shader::DescriptorStep::Code(code);
    }
    void field(shader::DescriptorPath& path) {
        fields(path.user, path.steps);
    }
    void field(shader::BufferBinding& b) {
        fields(b.vertex, b.offset, b.slot, b.direct, b.attribute, b.heap, b.index, b.samplerHeap);
    }
    void field(shader::ImageBinding& b) {
        fields(b.origin, b.dimension, b.writable, b.sampled, b.comparison, b.atomic, b.wideAtomic,
               b.metadataOnly, b.byteOr);
    }
    void field(shader::SamplerIndex& s) {
        fields(s.offset, s.index);
    }
    void field(shader::LoopBinding& loop) {
        fields(loop.buffer, loop.first, loop.end, loop.sampler, loop.image, loop.nextLimit);
    }
    void field(shader::RootParameter& root) {
        fields(root.type, root.offset, root.words, root.base, root.user, root.slot);
    }
    void field(shader::FixedRead& read) {
        fields(read.slot, read.entry, read.bytes);
    }
    void field(shader::BufferGuard& guard) {
        fields(guard.mask, guard.nonzero);
    }
    void field(shader::TextureReach& reach) {
        fields(reach.slot, reach.word, reach.mask, reach.count, reach.records, reach.stride,
               reach.offset);
    }
    void field(shader::TextureList& list) {
        fields(list.records, list.indices, list.stride, list.offset, list.firstField,
               list.secondField);
    }
    void field(MetalShader& result) {
        auto p = result ? std::make_shared<shader::MetalProgram>(*result)
                        : std::make_shared<shader::MetalProgram>();
        fields(p->buffers, p->images, p->samplers, p->samplerIndices, p->loopBindings, p->constants,
               p->source, p->groupsPerDispatch, p->comparisonSamplers, p->quadSampleMask,
               p->attributes, p->parameters, p->targets, p->formatted, p->writableBuffers,
               p->bufferTable, p->heapBuffers, p->heapBufferWrites, p->globalMemory,
               p->globalWrites, p->heapSamplers, p->imageWords, p->samplerWords, p->heapTextures,
               p->heapImageWords, p->textureReach, p->textureList, p->memoryInputs, p->querySources,
               p->atomicLocks, p->fixedReads, p->typedUnchecked, p->frameSeconds, p->bufferGuards,
               p->rayPath);
        if (p->querySources.size() > (p->atomicLocks ? 3u : 4u)) {
            throw shader::Error("invalid cached ray structure count");
        }
        if (!output_) {
            // No producer currently registers title top levels. A hardware
            // record from another host must miss and retranslate in software.
            if (!p->querySources.empty()) {
                throw shader::Error("cached ray query needs a registered top level");
            }
            result = std::move(p);
        }
    }

  public:
    explicit ProgramRecord(shader::Bytes input) : input_(input) {}
    explicit ProgramRecord(std::vector<uint8_t>& output) : output_(&output) {}
    void transfer(LinkedShaders& result, std::string& refusal) {
        bool pixel = bool(result.pixel);
        unsigned fit = result.fit;
        fields(refusal, fit, result.passes, pixel);
        if (pixel) {
            field(result.pixel);
        }
        if (!input_.empty() || fit > LinkedShaders::tooLarge ||
            (refusal.empty() && result.passes.empty())) {
            throw shader::Error("invalid shader cache record");
        }
        result.fit = LinkedShaders::Fit(fit);
    }
};
// Select complete capture IDs. A short or malformed prefix must never opt
// unrelated programs into an expensive second render.
enum class FragmentMode { configured, reduced, verify };
FragmentMode fragmentMode(const PipelineShader& stage) {
    if (stage.stage != ShaderStage::pixel) {
        return FragmentMode::configured;
    }
    static const auto verify = optionList(option("MARTINI_VERIFY_FRAGMENT"));
    // FreeRoam material rectangles with verified RGBA16F and R32Uint outputs.
    // Other shaders retain their normal layout, including future title builds.
    constexpr std::string_view materials =
        "1cd9bc634417a981,78a7a69c077ecfdc,01999631eaafe981,0d95a0ceb34fc6f1,"
        "a9a0b814cd938ec0,1b14318ca02eeada,e3bcc5316b65b7b0,21e71a8255a23fba,"
        "6118bc6caf96212f,05a8a301c0003780";
    static const auto reduced = optionList(option("MARTINI_REDUCE_PS_GUARDS", materials));
    if (std::ranges::contains(verify, stage.hash)) {
        return FragmentMode::verify;
    }
    return std::ranges::contains(reduced, stage.hash) ? FragmentMode::reduced
                                                      : FragmentMode::configured;
}
// This primitive uses a particular upscaler's exposure and lightness equations.
// A new title revision needs a fresh proof, even if its register layout matches.
enum class LightnessMode { off, verify, tiled };
LightnessMode lightnessMode(const PipelineShader& stage) {
    static const auto setting = option("MARTINI_TILE_LIGHTNESS");
    constexpr ShaderDigest upscaler{0x22, 0xf4, 0x97, 0x12, 0x93, 0xb8, 0xfd, 0xcc,
                                    0x8a, 0xa4, 0xa0, 0x9b, 0xc7, 0x6f, 0xc6, 0x1b,
                                    0x86, 0x02, 0x1b, 0x9c, 0x10, 0x47, 0x22, 0x45,
                                    0x1e, 0x26, 0xdb, 0xca, 0xc7, 0xce, 0x1d, 0x7d};
    if (stage.stage != ShaderStage::compute || stage.digest != upscaler) {
        return LightnessMode::off;
    }
    if (setting == "verify") {
        return LightnessMode::verify;
    }
    return setting == "1" ? LightnessMode::tiled : LightnessMode::off;
}
bool waveVotes(const PipelineShader& stage) {
    static const auto selected = optionList(option("MARTINI_WAVE_VOTES"));
    return stage.stage == ShaderStage::compute && std::ranges::contains(selected, stage.hash);
}
bool waveRegions(const PipelineShader& stage) {
    static const auto selected = optionList(option("MARTINI_WAVE_REGIONS"));
    return stage.stage == ShaderStage::compute && std::ranges::contains(selected, stage.hash);
}
fs::path cacheFile(const RetainedShaders& files, const PipelineShader& stage, std::string_view form,
                   const PipelineShader* pixel = nullptr) {
    auto mode = fragmentMode(pixel ? *pixel : stage);
    auto lightness = lightnessMode(stage);
    // Reference sources are deliberately transient. A normal cache record
    // contains only one program and cannot satisfy a comparison.
    if (files.directory.empty() || mode == FragmentMode::verify ||
        lightness == LightnessMode::verify) {
        return {};
    }
    auto settings = std::format(
        "martini-msl-13:{}:{}:{}:{}:{}:{}:{}", stage.name(), form, shader::nativeOptionKey(),
        shader::earlyDepthEnabled(), shader::quadMaskEnabled(),
        shader::MetalProgram::packedBufferFormats, shader::MetalProgram::heightOneTextures);
    std::format_to(std::back_inserter(settings), ":{}:{}:{}",
                   stage.rayCounterBase().value_or(UINT32_MAX), option("MARTINI_SHADER_OPT"),
                   option("MARTINI_SHADER_OPT_B"));
    if (stage.rayCounterBase()) {
        settings += ":bvh-node-counters-1";
    }
    if (mode == FragmentMode::reduced) {
        settings += ":reduced-ps";
    }
    if (lightness == LightnessMode::tiled) {
        settings += ":tile-lightness";
    }
    if (waveVotes(stage)) {
        settings += ":wave-votes";
    }
    if (waveRegions(stage)) {
        settings += ":wave-regions";
    }
    if (frameSecondsAt(pixel ? *pixel : stage)) {
        settings += ":frame-seconds";
    }
    const auto& rays = rayPrograms();
    if (stage.stage == ShaderStage::compute && rays.selects(stage.digest)) {
        std::format_to(std::back_inserter(settings), ":queries:{}:{}:{}", rays.reach, rays.seated,
                       rays.alternating);
    }
    settings += MARTINI_MSL_ID;
    settings.append(reinterpret_cast<const char*>(stage.digest.data()), stage.digest.size());
    if (pixel) {
        settings.append(reinterpret_cast<const char*>(pixel->digest.data()), pixel->digest.size());
    }
    auto key = shaderDigest({reinterpret_cast<const uint8_t*>(settings.data()), settings.size()});
    std::string name = "martini-msl-";
    for (auto byte : key) {
        std::format_to(std::back_inserter(name), "{:02x}", byte);
    }
    return files.directory / name;
}
bool readRecord(const fs::path& file, TranslationSlot& slot) {
    std::error_code ec;
    auto size = fs::file_size(file, ec);
    ShaderDigest expected;
    if (ec || size <= expected.size() || size > (64u << 20)) {
        return false;
    }
    std::ifstream input(file, std::ios::binary);
    std::vector<uint8_t> data(size - expected.size());
    if (!input.read(reinterpret_cast<char*>(expected.data()), expected.size()) ||
        !input.read(reinterpret_cast<char*>(data.data()), data.size()) ||
        shaderDigest(data) != expected) {
        return false;
    }
    try {
        ProgramRecord{shader::Bytes(data)}.transfer(slot.result, slot.refusal);
        return true;
    } catch (const shader::Error&) {
        slot.result = {};
        slot.refusal.clear();
        return false;
    }
}
bool writeRecord(const fs::path& file, TranslationSlot& slot) {
    std::vector<uint8_t> data;
    try {
        ProgramRecord(data).transfer(slot.result, slot.refusal);
    } catch (const shader::Error&) {
        return false;
    }
    auto digest = shaderDigest(data);
    static std::atomic_uint64_t serial;
    auto pending = file;
    pending += std::format(".{}.{}.tmp", getpid(), serial.fetch_add(1, relaxed));
    std::ofstream output(pending, std::ios::binary);
    output.write(reinterpret_cast<const char*>(digest.data()), digest.size());
    output.write(reinterpret_cast<const char*>(data.data()), data.size());
    output.close();
    std::error_code ec;
    if (output) {
        fs::rename(pending, file, ec);
        if (!ec) {
            return true;
        }
    }
    fs::remove(pending, ec);
    return false;
}
bool loadTranslation(TranslationSlot& slot, const fs::path& file, auto make, bool form = false) {
    // A repaired cache record is a miss even if the replacement reaches disk.
    bool hit = !file.empty() && readRecord(file, slot);
    shaderStats().translated(hit, form);
    if (hit) {
        return true;
    }
    try {
        slot.result = make();
    } catch (const shader::Error& e) {
        slot.refusal = e.what();
    }
    return !file.empty() && writeRecord(file, slot);
}
} // namespace
const LinkedShaders& TranslationSlot::get() const {
    if (!refusal.empty()) {
        throw shader::Error(refusal);
    }
    return result;
}
namespace {
// Serialize exactly the arguments in the retained-program record, without
// source. Neither code generation nor the A/B selector may change the layout.
std::vector<uint8_t> bindingRecord(const shader::MetalProgram& program) {
    auto descriptor = std::make_shared<shader::MetalProgram>(program);
    descriptor->source.clear();
    // These are pre-dispatch checks, not entries in the Metal argument layout.
    descriptor->fixedReads.reset();
    descriptor->typedUnchecked = false;
    LinkedShaders stages;
    stages.passes.push_back(std::move(descriptor));
    std::vector<uint8_t> data;
    std::string refusal;
    ProgramRecord(data).transfer(stages, refusal);
    return data;
}
shader::MetalProgram emitStage(const PipelineShader& owner, shader::RasterWidths* link = nullptr,
                               shader::ComputeOptions options = {}, bool threadCounts = false) {
    const auto& stage = owner.program();
    auto values = shader::buildValues(stage.code, stage.waveSize == 64, stage.vectorRegisters);
    if (stage.stage == shader::Program::cs || stage.stage == shader::Program::ms) {
        // threadForm can mask lanes at the dispatch edge. The cooperative
        // tile requires every producer lane to have read the exposure.
        if (!threadCounts) {
            auto lightness = lightnessMode(owner);
            options.tileLightness = lightness != LightnessMode::off;
            options.verifyLightness = lightness == LightnessMode::verify;
        }
        options.waveVotes = waveVotes(owner);
        options.waveRegions = waveRegions(owner);
        return shader::computeProgram(stage, values, link, options);
    }
    if (stage.stage != shader::Program::vs && stage.stage != shader::Program::ps) {
        throw shader::Error("unsupported raster stage");
    }
    auto raster = [&](shader::PixelFlow flow) {
        return shader::metalProgram(stage.stage, values, stage.roots, stage.pixelAddress,
                                    stage.attributes, stage.pixelInputs, stage.depthControl,
                                    shader::earlyDepthEnabled(), shader::quadMaskEnabled(),
                                    stage.outputs, link, stage.code, frameSecondsAt(owner), flow);
    };
    auto mode = fragmentMode(owner);
    if (mode == FragmentMode::configured) {
        return raster(shader::PixelFlow::configured);
    }
    if (mode == FragmentMode::reduced) {
        return raster(shader::PixelFlow::reduced);
    }
    auto original = raster(shader::PixelFlow::original);
    try {
        auto result = raster(shader::PixelFlow::reduced);
        if (result.source != original.source && bindingRecord(result) == bindingRecord(original)) {
            result.referenceSource = std::move(original.source);
            return result;
        }
        const char* status = result.source == original.source ? "unchanged" : "binding_mismatch";
        std::fprintf(stderr, "MRTVERIFY ps=%s status=%s\n", owner.hash.c_str(), status);
    } catch (const shader::Error& error) {
        std::fprintf(stderr, "MRTVERIFY ps=%s status=translation_error reason=%s\n",
                     owner.hash.c_str(), error.what());
    }
    return original;
}
} // namespace
std::optional<MaterialTextures> MaterialTextures::match(const ShaderDigest& digest) {
    // Match the complete shader, including its root signature. Buffer
    // positions and material fields are specific to these pixel programs.
    struct Profile {
        ShaderDigest key;
        MaterialTextures slots;
    };
    static constexpr Profile profiles[] = {
        {{0x94, 0xd2, 0x81, 0x15, 0x1c, 0xa5, 0x8b, 0x4f, 0xfc, 0xcf, 0x2c,
          0xec, 0x90, 0xb3, 0xbe, 0x4f, 0xa9, 0x5e, 0x6b, 0xa8, 0x98, 0xf4,
          0x81, 0x18, 0xf3, 0xda, 0x34, 0xbe, 0x8d, 0x4a, 0xb4, 0xe5},
         {0, 4}},
        {{0x81, 0x8a, 0x9a, 0x0e, 0xc6, 0xa5, 0x3a, 0xbb, 0xb3, 0xc7, 0xa0,
          0x25, 0x6b, 0x7c, 0xc3, 0xfa, 0xcd, 0x36, 0x61, 0x84, 0x5e, 0x18,
          0x62, 0x55, 0x77, 0x43, 0x59, 0x85, 0xa4, 0x93, 0x6f, 0xcb},
         {0, 4}},
    };
    for (const auto& profile : profiles) {
        if (profile.key == digest) {
            return profile.slots;
        }
    }
    return {};
}
ShaderDigest computeInterfaceKey(const shader::MetalProgram& program) {
    // The argument record describes host-side bindings. Include the MSL signature
    // as well, so changes to names, access qualifiers or Metal slots require review.
    auto data = bindingRecord(program);
    auto start = program.source.find("kernel void guest_compute(");
    auto end = program.source.find('{', start);
    if (end == std::string::npos) {
        throw shader::Error("missing compute entry");
    }
    data.insert(data.end(), program.source.data() + start, program.source.data() + end);
    return shaderDigest(data);
}
bool PipelineShader::reducedPixelFlow() const {
    auto mode = fragmentMode(*this);
    return mode == FragmentMode::reduced ||
           (mode == FragmentMode::configured && stage == ShaderStage::pixel &&
            option("MARTINI_REDUCE_PS_GUARDS") == "1");
}
bool PipelineShader::nativeReady() const {
    return nativeInMemory() || ahead_.load(std::memory_order_acquire);
}
bool PipelineShader::nativeInMemory() const {
    return native_.populated.load(std::memory_order_acquire);
}
bool PipelineShader::rectReady() const {
    return rect_.populated.load(std::memory_order_acquire);
}
bool PipelineShader::threadsReady() const {
    return threads_.populated.load(std::memory_order_acquire);
}
static size_t nodeTests(const PipelineShader& owner) {
    size_t count = 0;
    for (const auto& program : owner.stages) {
        try {
            for (const auto& instruction : shader::decode(program.code)) {
                count += instruction.name().starts_with("image_bvh");
            }
        } catch (const shader::Error&) {
            // Optional diagnostics must never turn a valid cached entry into a refusal.
        }
    }
    return count;
}
void PipelineShader::noteSoftware(const TranslationSlot& slot) const {
    if (stage != ShaderStage::compute || slot.result.passes.empty()) {
        return;
    }
    const auto& program = *slot.result.passes.front();
    const auto& rays = rayPrograms();
    auto branch = (shader::nativeOptionKey() >> 9) & 3;
    using RayPath = shader::MetalProgram::RayPath;
    if (program.rayPath == RayPath::software) {
        software_.store(true, relaxed);
    }
    if (!rays.queries && !branch) {
        return;
    }
    auto tests = nodeTests(*this);
    if (!tests) {
        return;
    }
    bool queries = !program.querySources.empty();
    if (!queries && program.rayPath != RayPath::software) {
        const char* mode = program.rayPathName();
        std::fprintf(stderr, "ray program %.8s: %zu node tests, %s\n", hash.c_str(), tests,
                     mode ? mode : "no emitted intersection");
        return;
    }
    static std::atomic_uint64_t counts[2];
    counts[queries].fetch_add(1, relaxed);
    auto reason = queries                 ? "host query"
                  : !rays.selects(digest) ? "not selected by switch"
                                          : "software walk";
    std::fprintf(stderr,
                 "ray program %.8s: %zu node tests, branch=%u, %s; hardware=%llu software=%llu\n",
                 hash.c_str(), tests, unsigned(branch), reason,
                 static_cast<unsigned long long>(counts[1].load(relaxed)),
                 static_cast<unsigned long long>(counts[0].load(relaxed)));
}
MetalShader PipelineShader::standalone(bool warming) const {
    if (nativeInMemory()) {
        return native_.get().passes.front();
    }
    std::lock_guard lock(native_.lock);
    if (nativeInMemory()) {
        return native_.get().passes.front();
    }
    auto file = cacheFile(files_, *this, "native");
    auto dump = option("MARTINI_DUMP_ALL_SHADERS");
    auto keep = [&] {
        return !warming ||
               keepsTranslation(wanted.load(relaxed), !file.empty(), !dump.empty() && dump != "0");
    };
    if (!keep() && ahead_.load(relaxed)) {
        return {};
    }
    bool disk = false;
    try {
        // The archive writer can release the held copy concurrently. Pin an
        // authenticated source until this translation finishes, even on a hit.
        auto source = containerAgain();
        retain(files_);
        std::error_code ec;
        if (!keep() && fs::is_regular_file(file, ec)) {
            ahead_.store(true, std::memory_order_release);
            return {};
        }
        disk = loadTranslation(native_, file, [&] {
            LinkedShaders result;
            result.passes.push_back(std::make_shared<shader::MetalProgram>(
                emitStage(*this, nullptr, {0, rayCounterBase(), builder})));
            return result;
        });
        noteSoftware(native_);
    } catch (const shader::Error& e) {
        native_.refusal = e.what();
    }
    if (disk && !keep()) {
        native_.result = {};
        native_.refusal.clear();
        ahead_.store(true, std::memory_order_release);
        return {};
    }
    if (!warming || wanted.load(relaxed) || !dump.empty()) {
        translated(!native_.refusal.empty());
    }
    native_.populated.store(true, std::memory_order_release);
    return native_.get().passes.front();
}
MetalShader PipelineShader::native() const {
    return standalone(false);
}
void PipelineShader::warm() const {
    try {
        standalone(true);
    } catch (const shader::Error&) {
        // A refusal is a completed translation too. Deliver it at first use.
    }
}
namespace {
// Apply the form to the MSL emitted from the same immutable container. Only
// the output declaration changes for integer RTVs: preserve exported bits.
void integerTargets(std::string& text, uint32_t mask) {
    for (unsigned i = 0; i < 8; ++i) {
        if (!(mask & (1u << i))) {
            continue;
        }
        auto at = text.find(std::format("float4 c{} [[color(", i));
        if (at == text.npos) {
            throw shader::Error("missing integer target output");
        }
        text.replace(at, 6, "uint4");
        auto prefix = std::format("out.c{}[", i);
        while ((at = text.find(prefix, at)) != text.npos) {
            auto begin = text.find('=', at);
            auto end = text.find(';', begin);
            if (end == text.npos) {
                throw shader::Error("missing integer export");
            }
            text.insert(end, ")");
            text.insert(begin + 1, "as_type<uint>(");
            at = end + 1;
        }
    }
}
void integerTargets(shader::MetalProgram& result, uint8_t mask) {
    integerTargets(result.source, result.targets & mask);
    if (!result.referenceSource.empty()) {
        integerTargets(result.referenceSource, result.targets & mask);
    }
}
std::string fourthCorner(std::string_view name) {
    return std::format("r.{0}=u.{0}+v.{0}-r.{0};\n", name);
}
void replaceText(std::string& text, const std::string& old, const std::string& replacement) {
    for (size_t pos = 0; (pos = text.find(old, pos)) != text.npos; pos += replacement.size()) {
        text.replace(pos, old.size(), replacement);
    }
}
struct VertexOutputs {
    std::string fields, exports, fourth;
    void halves(unsigned row, uint64_t mask, const std::string& source) {
        for (unsigned side = 0; side < 2; ++side) {
            auto index = row * 2 + side;
            if (!(mask & (1ull << index))) {
                continue;
            }
            auto name = std::format("halfParam{}", index);
            fields += std::format("float4 {} [[user(half{})]];\n", name, index);
            for (unsigned channel = 0; channel < 4; ++channel) {
                exports += std::format("out.{0}[{1}]=float(as_type<half2>({2}[{1}])[{3}]);\n", name,
                                       channel, source, side);
            }
            fourth += fourthCorner(name);
        }
    }
    void select(shader::MetalProgram& result, const ShaderForm& form) {
        auto [keep, half] = *form.reads;
        auto& text = result.source;
        for (unsigned i = 0; i < 32; ++i) {
            if (!(result.parameters & (1u << i))) {
                continue;
            }
            auto source = std::format("out.p{}", i);
            if (!(keep & (1u << i)) && !std::ranges::contains(form.copy, i + 1)) {
                // The raw export can be a local value when only an unpacked
                // half is interpolated. It then occupies no varying slot.
                auto local = std::format("rawParam{}", i);
                replaceText(text, std::format("float4 p{0} [[user(locn{0})]];\n", i), "");
                replaceText(text, fourthCorner(std::format("p{}", i)), "");
                replaceText(text, source + "[", local + "[");
                constexpr std::string_view start = "Raster out={};";
                auto body = text.find(start);
                if (body == text.npos) {
                    throw shader::Error("missing vertex entry");
                }
                text.insert(body + start.size(), "float4 " + local + "={};\n");
                source = local;
                result.parameters &= ~(1u << i);
            }
            halves(i, half, source);
        }
    }
};
void vertexForm(shader::MetalProgram& result, const ShaderForm& form) {
    auto& text = result.source;
    VertexOutputs output;
    if (form.reads) {
        output.select(result, form);
    }
    if (form.step || form.first) {
        if (text.contains("[[render_target_array_index]]")) {
            throw shader::Error("vertex shader already writes a layer");
        }
        output.fields += "uint layer [[render_target_array_index]];\n";
        output.exports += std::format("out.layer={}u+{}u*instanceId;\n", form.first, form.step);
    }
    for (unsigned i = 0; i < 32; ++i) {
        if (!((form.extra & ~result.parameters) & (1u << i))) {
            continue;
        }
        output.fields += std::format("float4 p{0} [[user(locn{0})]];\n", i);
        if (auto copy = form.copy[i];
            copy && copy <= 32 && (result.parameters & (1u << (copy - 1)))) {
            output.exports += std::format("out.p{}=out.p{};\n", i, copy - 1);
            output.fourth += fourthCorner(std::format("p{}", i));
        }
    }
    auto begin = text.find("struct Raster{");
    auto end = text.find("return out;", begin);
    auto corner = text.find("return r;}", end);
    if (end == text.npos || corner == text.npos) {
        throw shader::Error("missing vertex outputs");
    }
    result.parameters |= form.extra;
    text.insert(corner, output.fourth);
    text.insert(end, output.exports);
    text.insert(begin + std::string_view("struct Raster{").size(), output.fields);
}
void threadForm(shader::MetalProgram& result, const shader::Program& stage) {
    // Dispatches of thread counts run the same full groups as ordinary
    // dispatches, but start with the lanes outside the title's grid masked.
    auto& text = result.source;
    auto args = text.find("kernel void guest_compute(");
    auto exec = text.find("const uint waveSize=", args);
    if (exec == text.npos) {
        throw shader::Error("missing dispatch thread layout");
    }
    auto& t = stage.threads;
    auto mask = std::format(R"(
    uint3 extent=uint3({}u,{}u,{}u);
    uint firstLane=(tid&~{}u)+(local.x+extent.x*(local.y+extent.y*local.z)-tid);
    active=all(group*extent+local<dispatchCount);
    s[126]=s[127]=0u;
    for(uint k=0;k<{}u;++k){{
        uint vtx=firstLane+k;
        uint3 pos=uint3(vtx%extent.x,(vtx/extent.x)%extent.y,vtx/(extent.x*extent.y));
        if(pos.z<extent.z&&all(group*extent+pos<dispatchCount))s[126u+(k>>5u)]|=1u<<(k&31u);
    }}
    )",
                            t[0], t[1], t[2], stage.waveSize - 1, stage.waveSize);
    text.insert(exec, mask);
    text.insert(
        args + std::string_view("kernel void guest_compute(").size(),
        std::format("constant uint3& dispatchCount [[buffer({})]],", dispatchCountSlot(result)));
}
LinkedShaders makeForm(const PipelineShader& owner, const ShaderForm& form) {
    auto& program = owner.program();
    auto result = std::make_shared<shader::MetalProgram>(
        emitStage(owner, nullptr, {0, owner.rayCounterBase(), owner.builder}, form.threadCounts));
    if (form.integer) {
        integerTargets(*result, form.integer);
    }
    if (form.step || form.first || form.extra || form.reads) {
        vertexForm(*result, form);
    }
    if (form.threadCounts) {
        threadForm(*result, program);
    }
    if (form.rectangle && !result->source.contains("guest_rectangle(")) {
        throw shader::Error("missing rectangle entry point");
    }
    LinkedShaders stages;
    stages.passes.push_back(std::move(result));
    return stages;
}
} // namespace
MetalShader integerOutputs(const MetalShader& input, uint8_t mask) {
    auto translated = std::make_shared<shader::MetalProgram>(*input);
    integerTargets(*translated, mask);
    return translated;
}
unsigned dispatchCountSlot(const shader::MetalProgram& program) {
    if (program.bufferTable || program.buffers.empty()) {
        return 30;
    }
    if (program.buffers.size() <= 24) {
        return 24;
    }
    if (!program.heapBuffers) {
        return 29;
    }
    if (!program.needsRoots() && program.buffers.size() <= 28) {
        return 28;
    }
    throw shader::Error("no slot for dispatch thread counts");
}
std::string ShaderForm::settings() const {
    return std::format("rect={};threads={};integer={};layers={},{};extra={};copy={};reads={},{},{}",
                       rectangle, threadCounts, integer, step, first, extra, copy, bool(reads),
                       reads ? reads->first : 0, reads ? reads->second : 0);
}
MetalShader PipelineShader::variant(TranslationSlot& slot, const ShaderForm& form) const {
    if (!slot.populated.load(std::memory_order_acquire)) {
        std::scoped_lock lock(slot.lock);
        if (!slot.populated.load(relaxed)) {
            try {
                if (form.threadCounts) {
                    native();
                }
                // A form requires the original bytes. Validate a title-memory
                // fallback even if an earlier registration parsed the header.
                auto source = containerAgain();
                loadTranslation(
                    slot, cacheFile(files_, *this, form.settings()),
                    [&] { return makeForm(*this, form); }, true);
                noteSoftware(slot);
            } catch (const shader::Error& e) {
                slot.refusal = e.what();
            }
            slot.populated.store(true, std::memory_order_release);
        }
    }
    return slot.get().passes.front();
}
MetalShader PipelineShader::nativeRect() const {
    return variant(rect_, {.rectangle = true});
}
MetalShader PipelineShader::nativeThreads() const {
    return variant(threads_, {.threadCounts = true});
}
// Host bindings for programs that make their own range checks. The converter
// can omit its checks on typed stores: the texture unit bounds them. Direct
// MSL keeps the equivalent element limit when it binds the same view as bytes.
static bool requiresBounds(std::string_view hash, const shader::MetalProgram& program) {
    if (program.atomicLocks || hash.starts_with("24da8a76ee9d2bda") ||
        hash.starts_with("655606bde02cfb00")) {
        return true;
    }
    if (program.fixedReads) {
        return false;
    }
    return program.globalMemory || program.heapBufferWrites ||
           (program.writableBuffers & ~program.formatted) ||
           ((program.writableBuffers & program.formatted) && !program.typedUnchecked);
}
MetalShader PipelineShader::nativeSecond(const MetalShader& first, bool threadCounts) const {
    auto bits = secondBits();
    if (stage != ShaderStage::compute || !first) {
        return {};
    }
    // A cached or freshly compiled hardware PSO needs a software counterpart
    // for unregistered structures even outside alternating phases. The two
    // walks bind different arguments, unlike an ordinary optimizer variant.
    bool own = !first->querySources.empty();
    if (!own && !bits) {
        return {};
    }
    auto additional = own ? 0u : bits & 0x7fffffffu;
    TranslationSlot slot;
    auto form =
        own ? std::format("own:{}", threadCounts) : std::format("second:{}:{}", bits, threadCounts);
    loadTranslation(slot, cacheFile(files_, *this, form), [&] {
        auto translated = std::make_shared<shader::MetalProgram>(emitStage(
            *this, nullptr, {additional, rayCounterBase(), builder, !own && (bits & 0x80000000u)},
            threadCounts));
        if (threadCounts) {
            threadForm(*translated, program());
        }
        LinkedShaders result;
        result.passes.push_back(std::move(translated));
        return result;
    });
    auto other = slot.get().passes.front();
    if (own) {
        return other->querySources.empty() ? other : MetalShader{};
    }
    if (other->source == first->source &&
        requiresBounds(hash, *other) == requiresBounds(hash, *first)) {
        return {};
    }
    if (bindingRecord(*other) != bindingRecord(*first)) {
        throw shader::Error("alternate compute form binds other arguments");
    }
    return other;
}
MetalShader PipelineShader::translate(const ShaderForm& form) const {
    TranslationSlot slot;
    return variant(slot, form);
}
bool PipelineShader::cached(const ShaderForm& form) const {
    std::error_code ec;
    return fs::is_regular_file(cacheFile(files_, *this, form.settings()), ec) && bool(forCapture());
}
namespace {
std::string linkSettings() {
    return option("MARTINI_MESH_FIT") == "0" ? "linked" : "fitted";
}
std::optional<ShaderDigest> pixelKey(const PipelineShader* pixel) {
    return pixel ? std::optional{pixel->digest} : std::nullopt;
}
struct MeshField {
    unsigned bytes;
    std::string declaration;
};
// Output rows are vectors (2..4 channels); Metal gives a three-component
// vector the same alignment and storage as a four-component vector.
struct MeshLayout {
    size_t begin, end;
    unsigned base;
    std::vector<MeshField> fields;
    MeshLayout(const shader::MetalProgram& stage, const shader::MeshLimits& mesh) {
        auto& text = stage.source;
        auto at = text.find("struct Raster{");
        end = text.find("};using Geometry=", at);
        if (end == text.npos) {
            throw shader::Error("missing mesh signature");
        }
        auto clips = std::popcount(mesh.clip & 255u);
        base = 16 + ((4 * clips + 15) & ~15u);
        begin = text.find('\n', at) + 1;
        if (clips) {
            begin = text.find('\n', begin) + 1;
        }
        for (auto line = begin; line < end;) {
            auto next = text.find('\n', line);
            if (next == text.npos || next >= end) {
                throw shader::Error("incomplete mesh output");
            }
            auto row = text.substr(line, next + 1 - line);
            bool half = row.starts_with("half");
            auto width = row.at(half ? 4 : 5) == '2' ? 2u : 4u;
            fields.push_back({width * (half ? 2u : 4u), std::move(row)});
            line = next + 1;
        }
    }
    unsigned bytes(unsigned vertices) const {
        auto stride = base;
        for (auto& field : fields) {
            stride = ((stride + field.bytes - 1) & ~(field.bytes - 1)) + field.bytes;
        }
        return ((stride + 15) & ~15u) * ((vertices + 3) & ~3u);
    }
    void reorder(std::string& text) {
        std::ranges::stable_sort(fields, std::greater{}, &MeshField::bytes);
        std::string sorted;
        for (auto& field : fields) {
            sorted += field.declaration;
        }
        text.replace(begin, end - begin, sorted);
    }
};
// A triangle uses at most three of four disjoint blocks. Assign it to the
// first pass whose block is untouched and compact the vertex indices there.
MetalShader meshPass(const shader::MetalProgram& source, unsigned vertices, unsigned excluded,
                     unsigned pass) {
    auto result = std::make_shared<shader::MetalProgram>(source);
    auto& text = result->source;
    auto size = std::format("mesh<Raster,void,{},", vertices);
    auto at = text.find(size);
    if (at == text.npos) {
        throw shader::Error("missing mesh vertex count");
    }
    text.replace(at, size.size(), std::format("mesh<Raster,void,{},", vertices - excluded));
    auto code = std::format(R"(
        if(emitVertex && tid<vertexLimit && (tid<{0}u || tid>={1}u))
            geometry.set_vertex(tid-{2}u*uint(tid>={1}u),corner);
        if(tid<triangleLimit){{
            if(emitTriangle)atomic_fetch_max_explicit(&primitiveCount,tid+1u,memory_order_relaxed);
            uint usedBlocks=0u;
            for(uint k=0;k<3;++k){{
                uint cornerIndex=(indices>>(10u*k))&1023u;
                usedBlocks |= 1u << min(cornerIndex/{2}u,4u);
            }}
            bool keepTriangle=emitTriangle && !(indices&0x80000000u) && ctz(~usedBlocks)=={3}u;
            for(uint k=0;k<3;++k){{
                uint cornerIndex=(indices>>(10u*k))&1023u;
                geometry.set_index(tid*3u+k,keepTriangle ? cornerIndex-{2}u*uint(cornerIndex>={1}u) : 0u);
            }}
        }}
        )",
                            pass * excluded, (pass + 1) * excluded, excluded, pass);
    bool replaced = false;
    while ((at = text.find("if(emitVertex&&tid<vertexLimit)", at)) != text.npos) {
        auto end = text.find("threadgroup_barrier(", at);
        if (end == text.npos) {
            throw shader::Error("missing mesh output barrier");
        }
        text.replace(at, end - at, code);
        at += code.size();
        replaced = true;
    }
    if (!replaced) {
        throw shader::Error("missing mesh outputs");
    }
    return result;
}
void fitMesh(LinkedShaders& linked, const shader::MeshLimits& mesh, shader::MetalProgram& stage) {
    constexpr unsigned limit = 32768, passes = 4;
    MeshLayout layout(stage, mesh);
    if (layout.bytes(mesh.vertices) <= limit) {
        return;
    }
    layout.reorder(stage.source);
    if (layout.bytes(mesh.vertices) <= limit) {
        linked.fit = LinkedShaders::reordered;
        return;
    }
    for (unsigned excluded = 1; excluded <= mesh.vertices / passes; ++excluded) {
        if (layout.bytes(mesh.vertices - excluded) <= limit) {
            linked.fit = LinkedShaders::split;
            for (unsigned pass = 0; pass < passes; ++pass) {
                linked.passes.push_back(meshPass(stage, mesh.vertices, excluded, pass));
            }
            return;
        }
    }
    linked.fit = LinkedShaders::tooLarge;
}
LinkedShaders linkFitted(const PipelineShader& owner, const PipelineShader* pixel) {
    auto& mesh = owner.program();
    if (mesh.stage != shader::Program::ms) {
        throw shader::Error("missing mesh program");
    }
    shader::RasterWidths widths{};
    LinkedShaders linked;
    if (pixel) {
        if (pixel->program().stage != shader::Program::ps) {
            throw shader::Error("mesh consumer is not a pixel shader");
        }
        linked.pixel = std::make_shared<shader::MetalProgram>(emitStage(*pixel, &widths));
    }
    auto stage = std::make_shared<shader::MetalProgram>(emitStage(owner, &widths));
    if (linked.pixel && (linked.pixel->attributes & ~stage->parameters)) {
        throw shader::Error("unmatched mesh parameters");
    }
    if (linkSettings() == "fitted") {
        fitMesh(linked, mesh.mesh, *stage);
    }
    if (linked.passes.empty()) {
        linked.passes.push_back(std::move(stage));
    }
    return linked;
}
} // namespace
void PipelineShader::checkRectangle(const GraphicsSettings& settings, bool guessed) const {
    if (guessed || program().attributes.empty()) {
        return;
    }
    if (option("MARTINI_RECT_STAGE_IN") == "0") {
        throw shader::Error(
            "rectangle stage-in vertex expansion disabled (MARTINI_RECT_STAGE_IN=0)");
    }
    if (std::ranges::any_of(settings.inputs, [](const auto& attr) { return attr.instance != 0; })) {
        throw shader::Error("a rectangle list with per-instance vertex attributes");
    }
}
static unsigned emittedVertices(const MetalShader& pass, unsigned maximum) {
    if (!pass) {
        throw shader::Error("mesh output footprint is unknown");
    }
    // Split passes use fewer vertices than the unfitted source. Read the
    // actual emitted count, including on disk-cache hits.
    constexpr std::string_view prefix = "mesh<Raster,void,";
    auto location = pass->source.find(prefix);
    if (location == std::string::npos) {
        throw shader::Error("mesh output footprint is unknown");
    }
    unsigned vertices = 0;
    auto text = std::string_view(pass->source).substr(location + prefix.size());
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), vertices);
    if (error != std::errc{} || end == text.data() + text.size() || *end != ',' || !vertices ||
        vertices > maximum) {
        throw shader::Error("invalid mesh pass vertex count");
    }
    return vertices;
}
void PipelineShader::checkMesh(const LinkedShaders& linked) const {
    const auto& mesh = program().mesh;
    for (const auto& pass : linked.passes) {
        auto vertices = emittedVertices(pass, mesh.vertices);
        auto bytes = MeshLayout(*pass, mesh).bytes(vertices);
        if (bytes <= 32768) {
            continue;
        }
        if (option("MARTINI_MESH_OVER_LIMIT") != "1") {
            throw shader::Error(std::format(
                "mesh outputs {} bytes exceed Metal's 32,768-byte limit{} "
                "(MARTINI_MESH_OVER_LIMIT=1 bypasses this guard)",
                bytes,
                linkSettings() == "linked" ? " and MARTINI_MESH_FIT=0 leaves them as they are"
                                           : ""));
        }
        // The switch bypasses only the early guard. The backend still cannot
        // make a pipeline whose final output storage exceeds the Metal limit.
        shaderStats().meshLimit(hash, bytes);
        throw shader::Error("mesh pass exceeds Metal output storage");
    }
}
void Pipeline::checkGraphicsBindings() const {
    if (compute || guessed || option("MARTINI_GFX_PAGE_TABLE") != "0") {
        return;
    }
    if (std::ranges::any_of(shaders, [](const auto& part) {
            return part && part->program().stage == shader::Program::ms;
        })) {
        return;
    }
    for (const auto& part : shaders) {
        if (part && part->native()->globalMemory) {
            throw shader::Error("reads title memory through the page table in a graphics pipeline");
        }
    }
}
bool PipelineShader::linkedReady(const PipelineShader* pixel, bool memoryOnly) const {
    {
        std::scoped_lock guard(linksLock_);
        auto it = links_.find(pixelKey(pixel));
        if (it != links_.end() && it->second.populated.load(std::memory_order_acquire)) {
            return true;
        }
    }
    std::error_code ec;
    return !memoryOnly &&
           fs::is_regular_file(cacheFile(files_, *this, linkSettings(), pixel), ec) &&
           forCapture() && (!pixel || pixel->forCapture());
}
LinkedShaders PipelineShader::nativeLinked(const PipelineShader* pixel) const {
    auto& slot = [&]() -> TranslationSlot& {
        std::scoped_lock guard(linksLock_);
        return links_[pixelKey(pixel)];
    }();
    if (!slot.populated.load(std::memory_order_acquire)) {
        std::scoped_lock lock(slot.lock);
        if (!slot.populated.load(relaxed)) {
            try {
                auto source = containerAgain();
                auto fragment = pixel ? pixel->containerAgain() : nullptr;
                retain(files_);
                if (pixel) {
                    pixel->retain(files_);
                }
                files_.link({hash, pixel ? std::optional{pixel->hash} : std::nullopt});
                loadTranslation(slot, cacheFile(files_, *this, linkSettings(), pixel),
                                [&] { return linkFitted(*this, pixel); });
            } catch (const shader::Error& e) {
                slot.refusal = e.what();
            }
            slot.populated.store(true, std::memory_order_release);
        }
    }
    return slot.get();
}
std::pair<bool, std::optional<LinkedShaders>>
PipelineShader::linkCached(const PipelineShader* pixel, bool make) const {
    auto source = containerAgain();
    auto fragment = pixel ? pixel->containerAgain() : nullptr;
    auto file = cacheFile(files_, *this, linkSettings(), pixel);
    std::error_code ec;
    bool present = fs::is_regular_file(file, ec);
    if (!present && !make) {
        return {};
    }
    TranslationSlot slot;
    loadTranslation(slot, file, [&] { return linkFitted(*this, pixel); });
    if (!slot.refusal.empty()) {
        return {present, std::nullopt};
    }
    return {present, std::move(slot.result)};
}
std::optional<LinkedShaders> PipelineShader::linkChanged(
    const PipelineShader* pixel,
    const std::function<std::optional<std::vector<uint8_t>>(shader::Bytes)>& change) const {
    try {
        auto bytes = change(*containerAgain());
        if (!bytes) {
            return {};
        }
        PipelineShader changed(stage, *bytes, shaderDigest(*bytes), files_);
        return changed.linkCached(pixel, true).second;
    } catch (const shader::Error&) {
        return {};
    }
}
std::optional<Pipeline::ColdMeshStages> Pipeline::coldMeshStages() const {
    if (!hasGraphics) {
        return {};
    }
    ColdMeshStages work;
    bool other = false;
    for (auto& part : shaders) {
        if (part->stage == ShaderStage::mesh) {
            work.mesh = part;
        } else if (part->stage == ShaderStage::pixel) {
            work.pixel = part;
        } else {
            other = true;
        }
    }
    if (work.mesh) {
        if (other || work.mesh->linkedReady(work.pixel.get(), true)) {
            return {};
        }
        return work;
    }
    auto cold = [](const ShaderRef& part) {
        return (part->stage == ShaderStage::vertex || part->stage == ShaderStage::pixel) &&
               !part->nativeInMemory();
    };
    if (guessed) {
        std::ranges::copy_if(shaders, std::back_inserter(work.translate), cold);
    }
    return work.translate.empty() ? std::nullopt : std::optional(std::move(work));
}
ShaderRef ShaderCache::load(ShaderCode source, bool inTitle) {
    auto [stage, code] = source;
    if (!code.data || !code.size) {
        return {};
    }
    shader::Bytes bytes{code.data, code.size};
    auto key = std::pair{stage, shaderDigest(bytes)};
    std::scoped_lock guard(lock_);
    auto found = cache_.find(key);
    if (found == cache_.end()) {
        auto shader = std::make_shared<PipelineShader>(stage, bytes, key.second, files);
        found = cache_.emplace(key, std::move(shader)).first;
    }
    if (inTitle) {
        found->second->at.store(reinterpret_cast<uintptr_t>(code.data), relaxed);
    }
    return found->second;
}
} // namespace martini::xbox

namespace martini::xbox {
namespace {
template <class T = uint32_t> T field(const uint8_t* bytes, size_t offset) {
    T value;
    std::memcpy(&value, bytes + offset, sizeof(T));
    return value;
}
uint32_t pcFormat(uint32_t f) {
    return f >= 118 && f <= 120 ? f - 98 : f;
}
} // namespace
void GraphicsSettings::inputLayout(const uint8_t* data, uint32_t count) {
    if (count > 4096 || (count && !data)) {
        throw shader::Error("invalid pipeline inputs");
    }
    std::array<uint32_t, 32> next{};
    inputs.clear();
    for (size_t i = 0; i < count; ++i) {
        auto* e = data + 32 * i;
        auto* name = field<const char*>(e, 0);
        if (!name) {
            continue;
        }
        auto slot = std::min(31u, field(e, 16));
        auto format = pcFormat(field(e, 12));
        auto size = copyElement(format).bytes;
        auto a = std::clamp(size, 1u, 4u);
        uint64_t offset = field(e, 20);
        if (offset == UINT32_MAX) {
            offset = (uint64_t(next[slot]) + a - 1) / a * a;
        }
        if (offset + size > UINT32_MAX) {
            throw shader::Error("pipeline input offset overflow");
        }
        next[slot] = offset + size;
        inputs.push_back(
            {name, field(e, 8), format, slot, uint32_t(offset), field(e, 24), field(e, 28)});
    }
}
void GraphicsSettings::read(unsigned kind, shader::Bytes data) {
    auto* p = data.data();
    switch (kind) {
    case 8:
        std::memcpy(blend.data(), p, sizeof(blend));
        break;
    case 9:
        sampleMask = field(p, 0);
        break;
    case 10:
        std::memcpy(raster.data(), p, sizeof(raster));
        break;
    case 11:
    case 21:
        std::memcpy(depth.data(), p, kind == 11 ? 52 : 56);
        break;
    case 12:
        inputLayout(field<const uint8_t*>(p, 4), field(p, 12));
        break;
    case 14:
        topology = field(p, 0);
        break;
    case 15:
        colorCount = std::min(field(p, 32), 8u);
        for (size_t i = 0; i < colorCount; ++i) {
            colors[i] = pcFormat(field(p, i * 4));
        }
        break;
    case 16:
        depthFormat = pcFormat(field(p, 0));
        break;
    case 17:
        samples = std::max(field(p, 0), 1u);
        quality = field(p, 4);
        break;
    }
}
static ShaderStage streamStage(unsigned kind) {
    if (kind == 6) {
        return ShaderStage::compute;
    }
    return ShaderStage(kind >= 23 ? kind - 18 : kind - 1);
}
namespace {
constexpr size_t sizes[] = {16, 24, 24, 24, 24, 24, 24, 40, 336, 8,  48, 56, 24,
                            8,  8,  40, 8,  16, 8,  24, 8,  64,  32, 24, 24};
// Unknown extensions have no size; the prefix remains a complete description.
void subobjects(shader::Bytes stream, auto visit) {
    while (stream.size() >= 8) {
        auto kind = field(stream.data(), 0);
        if (kind >= std::size(sizes) || sizes[kind] > stream.size()) {
            break;
        }
        auto bytes = stream.first(sizes[kind]);
        visit(kind, bytes);
        stream = stream.subspan(bytes.size());
    }
}
std::string hexText(shader::Bytes bytes) {
    std::string text;
    text.reserve(bytes.size() * 2);
    for (auto byte : bytes) {
        std::format_to(std::back_inserter(text), "{:02x}", byte);
    }
    return text;
}
void traceStream(shader::Bytes stream) {
    static std::mutex lock;
    static std::vector<std::vector<unsigned>> seen;
    std::vector<unsigned> kinds;
    for (size_t at = 0; at + 8 <= stream.size();) {
        auto kind = field(stream.data(), at);
        kinds.push_back(kind);
        if (kind >= std::size(sizes)) {
            break;
        }
        at += sizes[kind];
    }
    std::scoped_lock guard(lock);
    if (seen.size() < 40 && !std::ranges::contains(seen, kinds)) {
        auto text = hexText(stream.first(std::min<size_t>(stream.size(), 0x300)));
        std::fprintf(stderr, "STREAM kinds=%s size=%#zx %s\n", std::format("{}", kinds).c_str(),
                     stream.size(), text.c_str());
        seen.push_back(std::move(kinds));
    }
}
std::vector<uint8_t> stateBytes(shader::Bytes stream, bool compiled) {
    std::vector<uint8_t> result;
    subobjects(stream, [&](unsigned kind, shader::Bytes bytes) {
        bool draw = kind == 10 || kind == 11 || kind == 21;
        if (kind != 8 && (kind < 14 || kind > 17) && (compiled || !draw)) {
            return;
        }
        auto data = result.size() + 4;
        result.insert(result.end(), bytes.begin(), bytes.end());
        // Tail bytes after the 8-bit masks contain uninitialized guest padding.
        if (kind == 8) {
            for (size_t i = 0; i < 8; ++i) {
                std::fill_n(result.data() + data + 45 + i * 40, 3, 0);
            }
        } else if (kind == 11 || kind == 21) {
            std::fill_n(result.data() + data + 18, 2, 0);
        }
    });
    return result;
}
} // namespace
PipelineStream::PipelineStream(shader::Bytes stream) {
    if (std::getenv("MARTINI_TRACE_STREAM")) {
        traceStream(stream);
    }
    subobjects(stream, [&](unsigned kind, shader::Bytes bytes) {
        if (!kind) {
            root = field<void*>(bytes.data(), 8);
        } else if (kind <= 6 || kind >= 23) {
            auto code = field<Bytecode>(bytes.data(), 8);
            if (code.data && code.size) {
                codes.push_back({streamStage(kind), code});
                compute |= kind == 6;
            }
        } else {
            settings.read(kind, bytes.subspan(4));
        }
    });
}
std::vector<uint8_t> PipelineStream::plainState(shader::Bytes stream) {
    return stateBytes(stream, false);
}
std::vector<uint8_t> PipelineStream::compiledState(shader::Bytes stream) {
    return stateBytes(stream, true);
}
namespace {
// Record only self-contained state. The stream may hold guest pointers; none
// of those pointers, nor any shader bytes, belong in solid-pipelines.txt.
std::optional<ShaderStage> recordedStage(const GraphicsSettings& settings) {
    if (settings.depth[0] && settings.depth[1] && settings.colorCount == 6) {
        return ShaderStage::mesh;
    }
    constexpr uint32_t integer[] = {3,  4,  7,  8,  12, 14, 17, 18, 25, 30, 32,
                                    36, 38, 42, 43, 50, 52, 57, 59, 62, 64};
    auto formats = std::span(settings.colors).first(settings.colorCount);
    if (settings.topology == 19 || std::ranges::any_of(formats, [&](auto format) {
            return std::ranges::contains(integer, format);
        })) {
        return ShaderStage::vertex;
    }
    return {};
}
std::string compiledLine(std::string_view line) {
    auto split = line.rfind(' ');
    if (split == line.npos || (line.size() - split - 1) % 2) {
        return {};
    }
    auto data = line.substr(split + 1);
    std::vector<uint8_t> bytes(data.size() / 2);
    for (auto& byte : bytes) {
        auto end = data.data() + 2;
        auto result = std::from_chars(data.data(), end, byte, 16);
        if (result.ptr != end || result.ec != std::errc{}) {
            return {};
        }
        data.remove_prefix(2);
    }
    return std::string(line.substr(0, split + 1)) + hexText(PipelineStream::compiledState(bytes));
}
void recordLine(const fs::path& file, const std::string& line) {
    static std::mutex lock;
    static std::map<fs::path, std::unordered_set<std::string>> files;
    std::lock_guard guard(lock);
    auto [it, fresh] = files.try_emplace(file);
    if (fresh) {
        std::ifstream input(file);
        for (std::string existing; std::getline(input, existing);) {
            it->second.insert(compiledLine(existing));
        }
    }
    if (it->second.insert(compiledLine(line)).second) {
        std::ofstream(file, std::ios::app) << line << '\n';
    }
}
} // namespace
void PipelineStream::note(shader::Bytes stream, const RetainedShaders& files) const {
    auto value = option("MARTINI_COMPUTE_AHEAD");
    if (value.empty() || files.directory.empty() || !settings.inputs.empty() ||
        settings.sampleMask != UINT32_MAX) {
        return;
    }
    uint64_t limit = 0;
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), limit);
    if (!limit || parsed.ptr != value.data() + value.size() || parsed.ec != std::errc{}) {
        return;
    }
    auto kind = recordedStage(settings);
    if (!kind) {
        return;
    }
    auto first = std::ranges::find(codes, *kind, &ShaderCode::stage);
    auto pixel = std::ranges::find(codes, ShaderStage::pixel, &ShaderCode::stage);
    if (first == codes.end() || codes.size() != 1 + size_t(pixel != codes.end())) {
        return;
    }
    auto hash = [](const ShaderCode& stage) {
        return RetainedShaders::hash({stage.code.data, stage.code.size});
    };
    recordLine(files.directory / "solid-pipelines.txt",
               std::format("{} {} {}", hash(*first), pixel == codes.end() ? "none" : hash(*pixel),
                           hexText(plainState(stream))));
}
std::vector<std::string> parseSkipHashes(std::string_view value) {
    constexpr std::string_view space = " \t\n\r\v\f";
    std::vector<std::string> hashes;
    while (!value.empty()) {
        auto comma = value.find(',');
        auto text = value.substr(0, comma);
        value.remove_prefix(comma == value.npos ? value.size() : comma + 1);
        auto first = text.find_first_not_of(space);
        if (first == text.npos) {
            continue;
        }
        text = text.substr(first, text.find_last_not_of(space) - first + 1);
        if (!RetainedShaders::valid(text)) {
            std::fputs("MARTINI_SKIP_PIPELINES expects 16-digit shader hashes\n", stderr);
            continue;
        }
        auto& hash = hashes.emplace_back(text);
        std::ranges::transform(hash, hash.begin(),
                               [](unsigned char ch) { return std::tolower(ch); });
    }
    return hashes;
}
ShaderRef Pipeline::computeShader() const {
    return shaders.size() == 1 ? shaders.front() : nullptr;
}
ShaderRef Pipeline::hitShading() const {
    auto part = computeShader();
    return part && part->hitShading ? part : nullptr;
}
bool Pipeline::walksInSoftware() const {
    return std::ranges::any_of(shaders, &PipelineShader::walksInSoftware);
}
bool Pipeline::isBuilder() const {
    return shaders.size() == 1 && shaders.front()->builder;
}
bool Pipeline::isBuilderCopy() const {
    return shaders.size() == 1 && shaders.front()->builderCopy;
}
std::optional<AmbientRole> Pipeline::ambientRole() const {
    for (auto& part : shaders) {
        if (part->ambient) {
            return part->ambient;
        }
    }
    return {};
}
bool Pipeline::bound(const void* object, uint64_t frame) const {
    static const bool trace =
        !option("MARTINI_TRACE_BIND").empty() && option("MARTINI_TRACE_BIND") != "0";
    if (trace) {
        static std::atomic_uint64_t counts[2];
        auto n = counts[hasGraphics].fetch_add(1, relaxed) + 1;
        if (std::has_single_bit(n)) {
            std::fprintf(stderr, "pipeline binds with_state=%u binds=%llu\n", hasGraphics, n);
        }
    }
    if (!firstBind.exchange(false, relaxed)) {
        return false;
    }
    if (trace) {
        for (auto& part : shaders) {
            std::fprintf(stderr, "first bind pipeline=%p frame=%llu stage=%s size=%zu hash=%s\n",
                         object, frame, part->name().data(), part->size, part->hash.c_str());
        }
    }
    return true;
}
static auto depthSuffixes() {
    std::vector<std::pair<std::string, bool>> suffixes;
    auto input = std::getenv("MARTINI_DEBUG_DEPTH_ALWAYS");
    std::string_view text = input ? input : "";
    while (!text.empty()) {
        auto split = text.find(',');
        auto h = text.substr(0, split);
        text.remove_prefix(split == text.npos ? text.size() : split + 1);
        bool write = h.ends_with("+w");
        if (write) {
            h.remove_suffix(2);
        }
        if (!h.empty()) {
            suffixes.emplace_back(h, write);
        }
    }
    return suffixes;
}
void Pipeline::applyDepthOverride() {
    static const auto list = depthSuffixes();
    if (list.empty() || compute) {
        return;
    }
    for (auto& stage : shaders) {
        auto it = std::ranges::find_if(
            list, [&](auto& entry) { return stage->hash.ends_with(entry.first); });
        if (it != list.end()) {
            auto& depth = settings.depth;
            depth[0] = 1;
            depth[1] = it->second;
            depth[2] = 8;
            return;
        }
    }
}
bool Pipeline::hasShader(std::span<const std::string> hashes) const {
    return std::ranges::any_of(
        shaders, [&](auto& part) { return std::ranges::contains(hashes, part->hash); });
}
bool Pipeline::skipped() const {
    static const auto hashes = parseSkipHashes(option("MARTINI_SKIP_PIPELINES"));
    return !hashes.empty() && hasShader(hashes);
}
std::vector<std::string_view> unreadStages(std::span<const Bytecode, 16> pieces) {
    constexpr std::string_view names[] = {"ES", "HS", "LS", "FS"};
    std::vector<std::string_view> result;
    for (unsigned i = 0; i < 4; ++i) {
        auto code = pieces[8 + 2 * i], meta = pieces[9 + 2 * i];
        if (code.data || code.size || meta.data || meta.size) {
            result.push_back(names[i]);
        }
    }
    return result;
}
} // namespace martini::xbox
namespace martini::xbox {
namespace {
void decodeBlend(uint32_t* target, uint32_t reg, uint32_t mask) {
    target[9] = mask & 15;
    if (!(reg & (1u << 30))) {
        return;
    }
    auto alpha = reg & (1u << 29) ? reg >> 16 : reg;
    constexpr uint32_t ops[] = {1, 2, 4, 5, 3, 0, 0, 0};
    target[0] = 1;
    auto set = [](uint32_t* t, uint32_t r, const uint32_t* op) {
        t[0] = (r & 31) + 1;
        t[1] = ((r >> 8) & 31) + 1;
        t[2] = op[(r >> 5) & 7];
    };
    set(target + 2, reg, ops);
    set(target + 5, alpha, ops);
}
void decodeDepth(uint32_t* target, uint32_t depth, uint32_t stencil, uint32_t mask) {
    target[0] = (depth >> 1) & 1;
    target[1] = (depth >> 2) & 1;
    target[2] = ((depth >> 4) & 7) + 1;
    target[3] = depth & 1;
    target[4] = (mask >> 8) & 65535;
    for (int face = 0; face < 2; ++face) {
        bool back = face && (depth & 128);
        auto ops = stencil >> (back ? 12 : 0);
        auto* p = target + 5 + 4 * face;
        constexpr unsigned table[] = {1, 2, 1, 3, 3, 4, 5, 6, 7, 8, 1, 1, 1, 1, 1, 1};
        p[0] = table[ops & 15];
        p[1] = table[(ops >> 8) & 15];
        p[2] = table[(ops >> 4) & 15];
        p[3] = ((depth >> (back ? 20 : 8)) & 7) + 1;
    }
}
uint32_t registerAt(shader::Bytes image, size_t offset) {
    return image.size() >= offset + 4 ? field(image.data(), offset) : 0;
}
} // namespace
void GraphicsSettings::registers(shader::Bytes image) {
    raster[1] = 1;
    depth[2] = 4;
    auto version = registerAt(image, 4);
    if (version != 4 && version != 6) {
        throw shader::Error("unknown graphics register layout");
    }
    size_t at = version == 4 ? 0xd0 : 0x124;
    if (registerAt(image, at + 32) != UINT32_MAX) {
        throw shader::Error("incomplete graphics register layout");
    }
    auto reg = [&](size_t back) { return registerAt(image, at - back); };
    auto mode = reg(0x30);
    raster[1] = 1 + (mode & 3);
    raster[2] = !(mode & 4);
    if (mode & 2048) {
        auto bias = std::bit_cast<float>(reg(0x1c));
        if (bias >= -2147483648.f && bias < 2147483648.f) {
            raster[3] = int32_t(bias);
        }
        raster[4] = reg(0x24);
        raster[5] = std::bit_cast<uint32_t>(std::bit_cast<float>(reg(0x20)) / 16.f);
    }
    decodeDepth(depth.data(), reg(0x18), reg(0x14), reg(0x10));
    blend[1] = 1;
    for (size_t i = 0; i < 8; ++i) {
        decodeBlend(blend.data() + 2 + 10 * i, registerAt(image, at + 4 * i), reg(4) >> (4 * i));
    }
}
std::vector<uint8_t> graphicsContainer(bool pixel, shader::Bytes code, shader::Bytes meta,
                                       shader::Bytes image, shader::Bytes root) {
    std::vector<uint8_t> part;
    auto word = [&](uint32_t v) {
        auto p = reinterpret_cast<const uint8_t*>(&v);
        part.insert(part.end(), p, p + 4);
    };
    word(0x47505346);
    word(pixel);
    word(code.size());
    word(meta.size());
    part.insert(part.end(), code.begin(), code.end());
    part.insert(part.end(), meta.begin(), meta.end());
    bool old = registerAt(image, 4) == 4;
    auto mask = pixel ? registerAt(image, old ? 0x58 : 0xac) : 0;
    auto users = pixel ? (registerAt(image, old ? 0x3c : 0x50) >> 1) & 31 : 0;
    if (mask > 65535) {
        mask = 0;
    }
    if (mask || users || !root.empty()) {
        word(mask);
    }
    if (users || !root.empty()) {
        word(users);
    }
    if (!root.empty()) {
        part.insert(part.end(), root.begin(), root.end());
        word(root.size());
        word(0x30535452);
    }
    return shader::build(std::array{shader::Part{"ACCC", part}});
}
namespace {
shader::Bytes piece(Bytecode part) {
    if (!part.data || !part.size || part.size > 1u << 22) {
        return {};
    }
    return {part.data, part.size};
}
void saveBytes(const char* directory, const std::string& name, shader::Bytes bytes) {
    std::ofstream out(fs::path(directory) / name, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
void tracePiece(unsigned slot, unsigned n, unsigned offset, uintptr_t address, size_t length) {
    if (address < 0x100000000 || address >= 0x7fffffffffff || !length || length > 0x4000) {
        return;
    }
    std::vector<uint8_t> bytes(length);
    if (!readTitle(address, bytes.data(), length)) {
        return;
    }
    if (auto* dir = std::getenv("MARTINI_DUMP_DESC_DIR"); dir && n < 12) {
        saveBytes(dir, std::format("{:x}_{}_{:03x}.bin", slot, n, offset), bytes);
    }
    bytes.resize(std::min<size_t>(length, n < 3 ? 0x1000 : 48));
    std::fprintf(stderr, "  BLOB +%#x ptr=%#lx len=%#zx %s\n", offset, address, length,
                 hexText(bytes).c_str());
}
void traceState(unsigned offset, uintptr_t address, bool low) {
    if ((low && address <= 0x10000) ||
        (!low && (address < 0x100000000 || address >= 0x7fffffffffff))) {
        return;
    }
    std::array<uint8_t, 0x100> bytes;
    if (readTitle(address, bytes.data(), bytes.size())) {
        std::fprintf(stderr, "  STATEPTR slot0+%#x %s %#lx %s\n", offset, low ? "low32" : "full",
                     address, hexText(bytes).c_str());
    }
}
} // namespace
void dumpDescription(unsigned slot, const void* desc) {
    if (!desc || !std::getenv("MARTINI_DUMP_DESC")) {
        return;
    }
    static std::mutex lock;
    static unsigned counts[2]{};
    std::scoped_lock guard(lock);
    auto n = counts[slot == 0x218]++;
    std::array<uint64_t, 192> words;
    if (n >= 50 || !readTitle(reinterpret_cast<uintptr_t>(desc), words.data(), sizeof(words))) {
        return;
    }
    std::fprintf(stderr, "DESC %#x #%u\n", slot, n);
    for (unsigned i = 0; i < words.size(); i += 4) {
        std::fprintf(stderr, "  +%#05x %016llx %016llx %016llx %016llx\n", i * 8, words[i],
                     words[i + 1], words[i + 2], words[i + 3]);
    }
    if (n < 6 && std::getenv("MARTINI_DUMP_STATE")) {
        for (auto offset : {0x110, 0x118, 0x128, 0x130}) {
            auto address = words[1 + offset / 8];
            traceState(offset, address, false);
            traceState(offset, uint32_t(address), true);
        }
    }
    for (unsigned i = 0; i + 1 < words.size(); ++i) {
        tracePiece(slot, n, 8 * i, words[i], words[i + 1]);
    }
}
GraphicsContainers::GraphicsContainers(std::span<const Bytecode, 16> pieces, shader::Bytes root) {
    auto image = piece(pieces[0]);
    // The guessed base still applies when the register block is absent or
    // newer than the two known layouts. This is not a shader refusal.
    try {
        settings.registers(image.size() <= 0x1000 ? image : shader::Bytes{});
    } catch (const shader::Error&) {
        settings.raster[1] = 1;
        settings.depth[2] = 4;
    }
    auto missing = [](Bytecode part) { return !part.data && !part.size; };
    auto valid = [&](unsigned i) {
        return !piece(pieces[i]).empty() && !piece(pieces[i + 1]).empty();
    };
    if (std::ranges::all_of(pieces.subspan<4, 4>(), missing)) {
        return;
    }
    unsigned vs = valid(4) ? 4 : 6;
    if (!valid(vs)) {
        throw shader::Error("missing or invalid vertex code or metadata");
    }
    vertex = graphicsContainer(false, piece(pieces[vs]), piece(pieces[vs + 1]), image, root);
    if (valid(2)) {
        pixel = graphicsContainer(true, piece(pieces[2]), piece(pieces[3]), image, root);
    } else if (!missing(pieces[2]) || !missing(pieces[3])) {
        throw shader::Error("missing or invalid pixel code or metadata");
    }
    if (auto* dir = std::getenv("MARTINI_DUMP_DESC_DIR");
        dir && !image.empty() && image.size() <= 0x1000) {
        auto names = RetainedShaders::hash(vertex).substr(0, 8);
        if (!pixel.empty()) {
            names += "_" + RetainedShaders::hash(pixel).substr(0, 8);
        }
        saveBytes(dir, std::format("regs_{}_{:x}.bin", names, uintptr_t(image.data())), image);
    }
}
} // namespace martini::xbox
