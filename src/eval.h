#pragma once
#include "nnue.h"
#include "position.h"
#include <array>
#include <vector>

// Static evaluation in centipawns from the side to move's point of view.
//
// Tapered PeSTO evaluation (Ronald Friederich's tuned piece values and
// piece-square tables, as published on the Chess Programming Wiki). Each
// piece has a middlegame and an endgame score; the two totals are blended
// by game phase, which runs from 24 (all minor and major pieces on the
// board) down to 0 (pawns and kings only).
//
// Full recomputation from the board. The search uses Evaluator below; this
// stays as the reference it is tested against.
int evaluate(const Position& pos);

// The evaluation in its parts (data generation records them): the PeSTO
// score, the initiative and mop-up terms, and the percent of their sum kept
// in drawish endings; total is evaluate(pos), their sum scaled by it.
struct EvalParts {
    int pesto, initiative, mop_up, drawish_pct, total;
};
EvalParts eval_parts(const Position& pos);

// Incrementally updated evaluation. The search calls push() after every
// make_move with the move's piece changes and pop() after unmake_move, so
// each node's evaluation costs a few table lookups instead of a pass over
// the board. An NNUE accumulator will slot into the same push/pop scheme.
class Evaluator {
public:
    static constexpr int STACK_SIZE = 256;  // > maximum search ply

    // Recomputes from scratch; call at the root of every search.
    void reset(const Position& pos);
    // `after`: the position the move led to (family R's change recorder reads it; nnue.h).
    void push(const MoveChanges& changes, const Position& after);
    // After a null move: the pieces stay where they are, so with a network the
    // new ply reads its parent's accumulators instead of a copy of them (the
    // same evaluations: eval.cpp).
    void push_null();
    void pop() { --top_; }

    // Same result as evaluate(pos) for the position the stack describes.
    int evaluate(const Position& pos) const;

private:
    friend int evaluate(const Position& pos);
    friend EvalParts eval_parts(const Position& pos);

    struct Accumulator {
        int mg[2];  // middlegame score per color (White, Black)
        int eg[2];  // endgame score per color
        int phase;  // 0..24+, see above
    };

    static Accumulator compute(const Position& pos);
    static int score(const Accumulator& acc, Color side_to_move);

    std::array<Accumulator, STACK_SIZE> stack_{};
    // The network's accumulators, one per ply as above: allocated when a
    // network is first used (nnue.h), empty otherwise.
    // Mutable: evaluating may rebuild a stale view (nnue.h).
    mutable std::vector<nnue::Accumulator> nnue_;
    // Their extra-input lists, for networks with extra families (nnue.h),
    // linked to the accumulators at each reset.
    std::vector<nnue::ExtraLists> nnue_extras_;
    // The accumulator each ply reads: its own (slot_[i] == i), or after a
    // null move its parent's (push_null()).
    std::array<std::uint16_t, STACK_SIZE> slot_{};
    // Stale views are rebuilt through this thread's refresh cache (nnue.h).
    // Updates are eager for every net but those whose relation changes are recorded (family R's threats and support): for those
    // the move's changes are kept and its columns applied when an evaluation needs them (catch_up()). There a skipped
    // update saves about three times a plain net's work: +7.3% nodes a second on t203-r (test 294, 12-04, an 8700K). On
    // plain nets lazy updates measured 1.5-5% slower or level four times (ROADMAP 5d, 10-06; branch lazy-acc 7e43ae8, 11-14): the
    // skipped work is mostly memory latency that the next evaluation pays anyway, without the overlap.
    mutable nnue::RefreshCache cache_;
    bool lazy_ = false;  // this search's updates wait (set at reset())
    std::vector<MoveChanges> changes_;              // a ply's move, until its update is applied
    std::vector<sqfeat::RelationDelta> deltas_;     // and its relation changes
    mutable std::array<bool, STACK_SIZE> applied_{};  // a slot's accumulator has its move's update
    void catch_up(std::size_t s) const;
    int top_ = 0;
    // A network was loaded at the last reset: stack_ is then left as it was.
    bool network_ = false;
};
