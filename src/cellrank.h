#pragma once
#include <string>

// relr-cells (research only, never merged): family R's cells ranked by value per change (the author, 11-19: "drops
// supports for individual piece types to other individual piece types and cycles through them all to see what the
// strongest combination is? Same for threats?"; "run it on tcx so those extra features can be judged").
//
//   cellrank in=<datadump output> out=<prefix> costs=<cellcount lines> nodes=<the bench's nodes>
//            [positions=30000] [every=1] [wdl=0.40] [scale=180] [check=300] [ablate=zero|mean] [threads=1]
//            [fire=0] [pool=0] [seed=220] [floor=0] [tailkeep=0] [margin=<1e-6>] [stage=scale] [force=1]
//
// The safeguards for rare but decisive cells (the author, 11-19; test 220 step 2), all off by default (step 1's runs
// reproduce exactly):
//   floor=C: only cells saving C or more columns a node are drop candidates; every cheaper cell stays.
//   fire=F: positions drawn so each candidate is on about F of them: a first pass over the pool (each `every`-th of
//      the filter, up to pool= positions, 0 all) counts each candidate's positions; each position is drawn with chance
//      max(positions / pool, the largest min(1, F / count) of the candidates on it) and weighted by 1 / that chance
//      (seeded by seed=), so every mean below estimates the pool's. Without it the first `positions`, weight 1.
//   tailkeep=T: tails beside the means (the share of the positions a cell is on that its drop moves by over 50 and
//      150 cp, and the mean |change| there, in both tables); a cell moving the evaluation over 150 cp on a share T or
//      more of its positions is kept, measured again at every step of the elimination.
// The scale check (test 220's decision), before the ranking: every cell dropped at once, the loss rise against 3
// times margin= (the net's margin over a net trained without the relations, 1e-6: baseline.py --sample on
// <out>-sample.txt, the drawn positions with their targets and weights), or 3 x 373, the larger; a fail stops the
// ranking unless force=1; stage=scale stops after it. Writes <out>-scale.txt.
//
// ablate: how a dropped cell leaves the values. zero takes its inputs' columns out (as relations() leaving it out);
// mean puts its mean share over the positions in their place, so its information leaves but its average stays,
// which the rest of the net was trained to expect (zero's first run: every cell dropped cost 51 times the loss the
// relations are worth against t172-l0, a net trained without them: zero ablation mostly measures breakage).
// The loaded network (family R in its extra lists: t203-tcx) on held-out quiet positions (not in check, no mate
// score, |score| under 3,000, the best move neither a capture nor a promotion, the quiescence score at most 50 over
// the static eval), each kept `every`-th. The loss is training's: (sigmoid(eval / NnueScale) - target)^2, the target
// wdl x result + (1 - wdl) x sigmoid(score / scale), both the side to move's. A cell's cost: its columns a node in the
// bench (evaluate()'s catch-ups and the refreshes, both views: the `cellcount` lines FUNCOMP_CELL_COUNT writes).
//   1. A check: masks taken out of the prepared values against relations() leaving the same cells out, from
//      scratch (nnue::evaluate()), on the first `check` positions; any difference stops it.
//   2. The scale check (above).
//   3. Each cell alone: the loss it adds when dropped from the whole net, the mean |change| of the evaluation, the tails.
//   4. The elimination: from the candidates, the one that adds least loss for the cost it saves dropped (of those not
//      kept by their tails), every remaining candidate measured again with it gone, until none is left to drop.
// Writes <prefix>-sample.txt, -scale.txt, -cells.tsv (each cell alone) and -path.tsv (the elimination's order; the
// cells kept under the floor and by their tails at its end).
void cell_rank(const std::string& args);
// relcost (test 268): family R's detection a family, apart from its columns (cellrank.cpp).
void relation_costs(const std::string& args);
