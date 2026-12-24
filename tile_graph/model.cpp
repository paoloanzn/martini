#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace martini::tile {
namespace {
constexpr unsigned warmup_samples = 4;
constexpr unsigned batch = 8;
constexpr unsigned timeout = 16;
constexpr unsigned recheck = 12;
constexpr unsigned retry = 32;

// SplitMix64 finalizer: spread aligned keys and randomize AB/BA reproducibly.
std::uint64_t mix(std::uint64_t value) noexcept {
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

// Reporting only. Use differences so even extreme timestamps cannot wrap the average.
void smooth(std::uint64_t& cost, std::uint64_t sample) noexcept {
    if (cost == 0) {
        cost = sample;
    } else if (sample >= cost) {
        cost += (sample - cost) / 4;
    } else {
        cost -= (cost - sample) / 4;
    }
}
} // namespace

void Model::Evidence::add(double gain, double margin) noexcept {
    ++count;
    if (gain > margin) {
        ++wins;
    }
    const double delta = gain - mean_gain;
    mean_gain += delta / count;
    squared_deviations += delta * (gain - mean_gain);
    total_margin += margin;
}

bool Model::Evidence::convincing() const noexcept {
    // Fixed batch, paired differences. Two standard errors are a noise guard, not a p-value.
    const double error = std::sqrt(squared_deviations / (batch * (batch - 1)));
    return wins >= batch - 1 && mean_gain > total_margin / batch + 2 * error;
}

void Model::Entry::reject() noexcept {
    costs.promoted = false;
    missed_check = false;
    trial = {};
    evidence = {};
    cooldown = retry;
}

void Model::Entry::review(bool won) noexcept {
    if (!won && missed_check) {
        reject();
        return;
    }
    missed_check = !won;
    cooldown = won ? recheck : 0;
}

void Model::Entry::compare() noexcept {
    smooth(costs.baseline_ns, trial.baseline_ns);
    smooth(costs.optimized_ns, trial.optimized_ns);
    if (costs.pairs < std::numeric_limits<std::uint32_t>::max()) {
        ++costs.pairs;
    }
    const double baseline = static_cast<double>(trial.baseline_ns);
    const double gain = baseline - static_cast<double>(trial.optimized_ns);
    const double margin = std::max(10'000.0, baseline * 0.02);
    trial = {};

    if (costs.promoted) {
        review(gain > margin);
        return;
    }

    evidence.add(gain, margin);
    if (evidence.count - evidence.wins > 1) {
        reject(); // Seven wins are no longer possible.
    } else if (evidence.count == batch) {
        costs.promoted = evidence.convincing();
        cooldown = costs.promoted ? recheck : retry;
        evidence = {};
    }
}

Model::Arm Model::Entry::choose(std::uint64_t now, bool explore) noexcept {
    if (!explore || warmup < warmup_samples) {
        if (trial.age == 1) {
            trial = {}; // Observation interrupted adjacency; discard the unpaired arm.
        }
        return Arm::Observe;
    }
    if (cooldown != 0) {
        --cooldown;
        return Arm::Idle;
    }
    if (trial.age > 1) {
        return Arm::Idle; // Both arms issued. Run the incumbent until both callbacks arrive.
    }
    if (trial.start == 0) {
        trial.start = now;
        trial.optimized_first = (mix(key + now) & 1U) != 0;
    }
    const bool optimized = trial.age == 0 ? trial.optimized_first : !trial.optimized_first;
    return optimized ? Arm::Optimized : Arm::Baseline;
}

bool Model::Entry::record(const Receipt& receipt, std::uint64_t elapsed_ns) noexcept {
    if (receipt.arm == Arm::Observe) {
        if (elapsed_ns != 0) {
            smooth(costs.baseline_ns, elapsed_ns);
            warmup = std::min(warmup + 1, warmup_samples);
        }
        return elapsed_ns != 0;
    }
    if (trial.start == 0 || receipt.ticket < trial.start) {
        return false;
    }
    if (elapsed_ns == 0) {
        reject(); // Never keep only the fast half of an incomplete comparison.
        return false;
    }
    auto& sample = receipt.arm == Arm::Baseline ? trial.baseline_ns : trial.optimized_ns;
    sample = elapsed_ns;
    if (trial.baseline_ns != 0 && trial.optimized_ns != 0) {
        compare();
    }
    return true;
}

std::size_t Model::slot_for(std::uint64_t key) const noexcept {
    const auto begin = (mix(key) % (entries_.size() / ways)) * ways;
    auto oldest = begin;
    for (auto i = begin; i < begin + ways; ++i) {
        if (entries_[i].last_use != 0 && entries_[i].key == key) {
            return i;
        }
        if (entries_[i].last_use < entries_[oldest].last_use) {
            oldest = i;
        }
    }
    return oldest;
}

Decision Model::select(std::uint64_t key, bool explore) noexcept {
    const auto slot = slot_for(key);
    auto& entry = entries_[slot];
    const auto now = ++clock_;
    if (entry.last_use == 0 || entry.key != key) {
        entry = {};
        entry.key = key;
        entry.admitted = now;
    }
    entry.last_use = now;
    auto& trial = entry.trial;
    if (trial.start != 0) {
        ++trial.age;
        if (trial.age >= timeout || now - trial.start >= history) {
            entry.reject();
        }
    }
    const auto arm = entry.choose(now, explore);
    if (arm == Arm::Idle) {
        return {0, entry.costs.promoted};
    }
    pending_[now % history] = {now, slot, arm};
    return {now, arm == Arm::Optimized};
}

bool Model::complete(std::uint64_t ticket, std::uint64_t elapsed_ns) noexcept {
    auto& receipt = pending_[ticket % history];
    if (ticket == 0 || receipt.ticket != ticket || clock_ - ticket >= history) {
        return false;
    }
    auto& entry = entries_[receipt.slot];
    const auto saved = receipt;
    receipt.ticket = 0;
    if (ticket < entry.admitted) {
        return false; // The slot has been recycled, possibly even for the same key.
    }
    if (entry.trial.start != 0 && clock_ - entry.trial.start >= history) {
        entry.reject();
    }
    return entry.record(saved, elapsed_ns);
}

Estimate Model::estimate(std::uint64_t key) const noexcept {
    const auto& entry = entries_[slot_for(key)];
    return entry.key == key ? entry.costs : Estimate{};
}

} // namespace martini::tile
