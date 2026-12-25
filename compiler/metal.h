#pragma once
#include <array>
#include <string>

// A single dirty-page site with the lane's page number and bitmap as inputs.
struct Kernel {
    std::string update;
    std::string mask;
};
using Variants = std::array<Kernel, 3>;
void benchmark(const Variants &variants, unsigned samples);
void pagesBenchmark(unsigned samples);
