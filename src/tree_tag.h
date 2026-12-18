#pragma once
#include <cstdint>

// Tree-position tags (ROADMAP, "Tree-position datagen: the design"; the author, 11-28): for a sampled node, what the
// search knew when it read the evaluation, each pruning decision it faced, and how the node ended, so that training
// compositions can be selected later by tag. The search fills one TreeTag a node: Searcher's wrappers of negamax and
// qsearch own it (research builds only, CONT_LOG; tree_sample.h's TreeTagger samples and writes them).
struct TreeTag {
    static constexpr std::int16_t NONE = 32767;  // no distance recorded
    bool on = false;                             // sampled: filled, and written when the node ends
    char kind = 0;                               // 'm' main search, 'q' stand pat
    std::uint8_t node_type = 0;                  // 0 PV, 1 cut, 2 all
    std::uint8_t flags = 0;                      // TF_* below
    int depth = 0, ply = 0;
    int raw_eval = 0, correction = 0, eval = 0, alpha = 0, beta = 0;
    std::uint8_t tt_bound = 0;
    int tt_depth = -1;
    float prob = 1.0f;                           // the sampling probability
    std::uint64_t key = 0;
    unsigned char board[32] = {};
    // Per heuristic (prune::Heuristic, 16): tried and fired at this node (saturating at 255), and the signed distance
    // of the eval from the threshold, the nearest one (node-level rules: their one distance; per-move rules: the
    // nearest of the moves tried). Sign: positive where the rule's test passes (it prunes, or for razoring and null
    // move, its search is tried).
    std::uint8_t tried[16] = {}, fired[16] = {};
    std::int16_t nearest[16] = {NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE,
                                NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE};
    std::int16_t stand_pat = NONE;               // eval - beta at a stand pat
    bool stand_pat_cut = false;
    // Set by the wrapper.
    int alpha_in = 0, beta_in = 0;
    std::uint64_t nodes_start = 0;

    void count(int h, bool fired_too) {
        if (tried[h] < 255) ++tried[h];
        if (fired_too && fired[h] < 255) ++fired[h];
    }
    void fire(int h) { if (fired[h] < 255) ++fired[h]; }
    void distance(int h, int d) {
        const int c = d > 32000 ? 32000 : d < -32000 ? -32000 : d;
        const int cur = nearest[h];
        if (cur == NONE || (c < 0 ? -c : c) < (cur < 0 ? -cur : cur)) nearest[h] = static_cast<std::int16_t>(c);
    }
};
enum : std::uint8_t { TF_EVAL_TT = 1, TF_IMPROVING = 2, TF_UNDER_NULL = 4, TF_IIR = 8, TF_TT_PV = 16 };
