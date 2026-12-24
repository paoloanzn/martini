#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace martini::tile {

struct Decision {
    std::uint64_t ticket; // Zero means no measurement requested.
    bool optimized;
};

struct Estimate {
    std::uint64_t baseline_ns, optimized_ns; // Smoothed costs, zero until observed.
    std::uint32_t pairs; // Completed comparisons since admission, including rechecks.
    bool promoted;
};

// The caller serializes access and checks plan legality. A ticket belongs to this model only.
class Model {
public:
    Decision select(std::uint64_t key, bool explore) noexcept;
    bool complete(std::uint64_t ticket, std::uint64_t elapsed_ns) noexcept;
    Estimate estimate(std::uint64_t key) const noexcept;

private:
    enum class Arm : std::uint8_t { Idle, Observe, Baseline, Optimized };

    struct Receipt {
        std::uint64_t ticket;
        std::size_t slot;
        Arm arm;
    };

    struct Trial {
        std::uint64_t start;
        std::uint64_t baseline_ns;
        std::uint64_t optimized_ns;
        unsigned age;
        bool optimized_first;
    };

    struct Evidence {
        unsigned count;
        unsigned wins;
        double mean_gain;
        double squared_deviations;
        double total_margin;

        void add(double gain, double margin) noexcept;
        bool convincing() const noexcept;
    };

    struct Entry {
        std::uint64_t key;
        std::uint64_t admitted;
        std::uint64_t last_use;
        Estimate costs;
        Trial trial;
        Evidence evidence;
        unsigned warmup;
        unsigned cooldown;
        bool missed_check;

        Arm choose(std::uint64_t now, bool explore) noexcept;
        void reject() noexcept;
        void review(bool won) noexcept;
        void compare() noexcept;
        bool record(const Receipt& receipt, std::uint64_t elapsed_ns) noexcept;
    };

    static constexpr std::size_t ways = 4;
    static constexpr std::size_t history = 4096;
    std::size_t slot_for(std::uint64_t key) const noexcept;

    std::array<Entry, 512> entries_{};
    std::array<Receipt, history> pending_{};
    std::uint64_t clock_ = 0;
};

} // namespace martini::tile
