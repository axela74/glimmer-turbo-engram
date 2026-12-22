#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>

namespace engram {
// One state per branch. A copy before a speculative step preserves the prefix.
// Input is a compressed DeepSeek ID, or -1 for a masked position.
struct L1History {
    using Rows = std::array<std::uint32_t, 24>;
    using Factors = std::array<std::uint64_t, 4>;
    static constexpr int pad = 2;  // 1214 token_map[2]
    std::array<int, 3> prev{pad, pad, pad};

    Rows step(int id, const Rows &primes, const Factors &mult) {
        if (id < -1 || id >= 99092) throw std::out_of_range("compressed L1 token");
        if (id == -1) {
            prev.fill(pad);
            id = pad;
        }
        Rows out{};
        std::uint64_t rolling = mult[0] * id;
        std::uint32_t start = 0;
        for (int n = 0; n < 3; ++n) {
            rolling ^= mult[n+1] * prev[n];
            for (int h = 8*n; h < 8*n + 8; ++h) {
                if (!primes[h]) throw std::invalid_argument("zero bucket size");
                out[h] = start + rolling % primes[h];
                start += primes[h];
            }
        }
        prev = {id, prev[0], prev[1]};
        return out;
    }
};
} // namespace engram
