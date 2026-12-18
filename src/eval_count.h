#pragma once
// Evaluation counts by piece count (the author, 11-09: which output buckets the
// search's evaluations fall in, against the training stream's; "importance
// should skew it towards slightly earlier in the game no different than time
// management uses more time in certain parts of the game"). Compiled in only
// with -DEVAL_COUNT=ON (a research build): every network evaluation is counted
// by its position's pieces (kings included) and the pieces at the search's root,
// a 33 x 33 table, written at exit to the file named by FUNCOMP_EVAL_COUNT (one
// line a process, appended: the root's count, then 33 counts). One search
// thread assumed. Normal builds have neither the table nor the hooks.
#ifdef EVAL_COUNT
#include "position.h"
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace eval_count {

struct Table {
    std::array<std::array<std::uint64_t, 33>, 33> n{};  // [root pieces][evaluated position's pieces]
    int root = 32;
    ~Table() {
        const char* path = std::getenv("FUNCOMP_EVAL_COUNT");
        if (!path) return;
        if (std::FILE* f = std::fopen(path, "a")) {
            for (int r = 0; r < 33; ++r) {
                std::uint64_t sum = 0;
                for (const std::uint64_t c : n[static_cast<std::size_t>(r)]) sum += c;
                if (!sum) continue;
                std::fprintf(f, "%d", r);
                for (const std::uint64_t c : n[static_cast<std::size_t>(r)]) std::fprintf(f, " %llu", static_cast<unsigned long long>(c));
                std::fprintf(f, "\n");
            }
            std::fclose(f);
        }
    }
};
extern Table table;  // defined in nnue.cpp

inline int pieces(const Position& pos) { return std::popcount(pos.occupied()); }
inline void root(const Position& pos) { table.root = pieces(pos); }
inline void evaluated(const Position& pos) {
    ++table.n[static_cast<std::size_t>(table.root)][static_cast<std::size_t>(pieces(pos))];
}

}  // namespace eval_count
#endif
