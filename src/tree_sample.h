#pragma once
#include "position.h"
#include "search.h"
#include "tree_tag.h"
#include <cstdint>
#include <fstream>
#include <ostream>
#include <string>
#include <vector>

// Tree sampling (ROADMAP, "3.1's data study", step 0): the positions where the search actually uses the static
// evaluation, to compare with the training data's (played-game positions). `treesample` replays the games of a
// PGN to sampled plies (FunComp's real games: a gauntlet's, a self-play match's), searches each position as in
// play (a node budget, a fresh hash), and writes one line for the game position and one for 1 in `rate` of the
// static evaluations the search reads: at main-search nodes (what pruning decides with; not the root, not a
// singular probe) and at quiescence stand-pats. Research builds only (-DCONT_LOG=ON, as the continuation log):
// the hook sits on the search's hottest path.
//
// Output, one line each: kind;depth;ply;eval;fen, kind g (the game position: depth and ply 0, eval its static
// evaluation), m (a main-search node: the depth left), q (a stand-pat: depth 0), a (an anchor, subtree mode: a
// main-search node whose subtree's reads follow); eval the network's raw
// evaluation in centipawns, side to move's view (before the correction history).
struct TreeSampleOptions {
    std::string in;                // PGN file
    std::string fens;              // or: root positions, one a line (a FEN, before any '|'), taken in order
    std::string out;               // the samples
    int positions = 500;           // game positions searched
    std::uint64_t nodes = 700000;  // per position (FunComp's budget in a 10+0.1 game on this PC)
    int rate = 5000;               // write 1 in `rate` of the evaluations read
    int min_ply = 16;              // skip the first plies of each game (the opening book)
    std::uint64_t seed = 1;
    // Subtree mode (test 193; anchor_depth > 0): instead of 1 in `rate` of all reads, 1 in `rate` of the main-search
    // nodes with anchor_depth to anchor_max plies left starts an anchor: its line (kind a) and then every static
    // evaluation read in its subtree (kinds m and q, the main search's and quiescence's), until the search leaves
    // the node. One anchor at a time: a node of the band inside an anchor's subtree is written as any other.
    int anchor_depth = 0;
    int anchor_max = 0;  // 0: no upper bound
    // Test 195 (a correction net's training data): binary, each line written instead as the trainer's 32-byte
    // record (bulletformat's ChessBoard, the side to move's view as `relabel` reads it; score 0, result a draw), every
    // kind alike; nodes_min > 0: each root's budget drawn log-uniform from nodes_min to nodes (by the seed).
    bool binary = false;
    std::uint64_t nodes_min = 0;
};

class TreeSampler {
public:
    TreeSampler(std::ostream& out, int rate, std::uint64_t seed, int anchor_depth = 0, int anchor_max = 0,
                bool binary = false)
        : out_(out), rate_(rate > 0 ? rate : 1), state_(seed ? seed : 0x9e3779b97f4a7c15ULL),
          anchor_depth_(anchor_depth), anchor_max_(anchor_max > 0 ? anchor_max : 1 << 20), binary_(binary) {}
    // Called by the search where it reads a static evaluation (search.cpp).
    void maybe(const Position& pos, char kind, int depth, int ply, int eval) {
        if (anchor_depth_ <= 0) {
            if (next() % static_cast<std::uint64_t>(rate_) == 0) write(pos, kind, depth, ply, eval);
            return;
        }
        if (anchor_ply_ >= 0) {  // inside an anchor's subtree (enter() ends it)
            write(pos, kind, depth, ply, eval);
            return;
        }
        if (kind == 'm' && depth >= anchor_depth_ && depth <= anchor_max_ &&
            next() % static_cast<std::uint64_t>(rate_) == 0) {
            write(pos, 'a', depth, ply, eval);
            anchor_ply_ = ply;
            ++anchors_;
        }
    }
    // Called where the search enters a node (negamax, qsearch); same_node: a re-entry of the node at this ply (a
    // singular probe, a verification). Leaving the anchor's subtree is entering a node at its ply or above.
    void enter(int ply, bool same_node) {
        if (anchor_ply_ >= 0 && (ply < anchor_ply_ || (ply == anchor_ply_ && !same_node))) anchor_ply_ = -1;
    }
    void end_search() { anchor_ply_ = -1; }
    std::uint64_t anchors() const { return anchors_; }
    void write(const Position& pos, char kind, int depth, int ply, int eval);
    std::uint64_t written() const { return written_; }

private:
    std::uint64_t next() {  // xorshift64*: cheap, and only a sampling coin
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return state_ * 0x2545f4914f6cdd1dULL;
    }
    std::ostream& out_;
    int rate_;
    std::uint64_t state_;
    std::uint64_t written_ = 0;
    int anchor_depth_, anchor_max_;
    int anchor_ply_ = -1;  // the current anchor's ply, -1: none
    std::uint64_t anchors_ = 0;
    bool binary_;
};

// Tree-position tags (tree_tag.h): TreeTagger decides which evaluation reads are sampled (a rate a stratum: the kind
// and the depth band; each record keeps its probability) and writes the sampled nodes, a block a root search.
struct TreeRoot {  // one root search's header
    std::uint32_t game = 0;
    std::uint16_t ply = 0;
    std::uint8_t source = 0;      // 0 self-play, 1 gauntlet
    std::uint8_t colour = 0;      // FunComp's: 0 White, 1 Black
    std::uint8_t result = 3;      // the game's, from FunComp's side: 0 loss, 1 draw, 2 win, 3 unknown
    std::uint8_t faithful = 0;    // the replay's best move equals the game's move
    std::uint64_t nodes = 0;      // the move's node count in the game (the replay's limit)
    std::uint64_t searched = 0;   // the replay's nodes
};

class TreeTagger {
public:
    // rates: the sampling probability by stratum (stratum()); seed: the coin's.
    TreeTagger(std::ostream& out, const std::vector<double>& rates, std::uint64_t seed)
        : out_(out), rates_(rates), state_(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    // q; m by the rules the depth faces (12-07, from test 280's tags): 1-3 razoring and reverse futility (ProbCut
    // from 3), 4-6 reverse futility and null move, 7-9 null move and LMP (reverse futility off), 10-13 and 14-20 null
    // move and futility (LMP off; split for the rates, the reads falling about 25% a ply), 21+ near the root.
    static constexpr int STRATA = 7;
    static int stratum(char kind, int depth) {
        if (kind == 'q') return 0;
        return depth <= 3 ? 1 : depth <= 6 ? 2 : depth <= 9 ? 3 : depth <= 13 ? 4 : depth <= 20 ? 5 : 6;
    }
    static const char* stratum_name(int s);
    // At an evaluation read: counts it and draws the coin; true: sample this node (prob: its probability).
    bool draw(char kind, int depth, float& prob) {
        const int s = stratum(kind, depth);
        ++reads_[s];
        const double p = rates_[static_cast<std::size_t>(s)];
        prob = static_cast<float>(p);
        if (p >= 1.0) return true;
        if (p <= 0.0) return false;
        return static_cast<double>(next() >> 11) * 0x1.0p-53 < p;
    }
    void begin_root() { records_.clear(); }
    void add(const TreeTag& tag, int score, std::uint64_t nodes);  // a finished sampled node
    void add_game_position(const Position& pos, int raw_eval);     // kind 'g', the root itself (a control)
    void end_root(const TreeRoot& root);                           // writes the block
    std::uint64_t reads(int s) const { return reads_[s]; }
    std::uint64_t sampled(int s) const { return sampled_[s]; }
    std::uint64_t written() const { return written_; }
    static constexpr int RECORD_BYTES = 136;

private:
    std::uint64_t next() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return state_ * 0x2545f4914f6cdd1dULL;
    }
    std::ostream& out_;
    std::vector<double> rates_;
    std::uint64_t state_;
    std::string records_;
    std::uint64_t reads_[STRATA] = {}, sampled_[STRATA] = {}, written_ = 0;
};

// `treereplay`: fastchess games (-pgnout notation=uci nodes=true) replayed game-faithfully: each game in order from a
// fresh hash (fastchess sends ucinewgame), each of the player's moves searched at its logged node count with the hash
// and histories carried over, the tags on; the other side's moves and book moves played from the PGN. Writes <out>.fctt
// (blocks: "FCTT", u16 version (2 since 12-07, the boards carrying the state: tree_board_record; 1 before), u32
// bytes after it, the TreeRoot's fields, u32 records, the records) and <out>.roots.tsv (a line a root search).
struct TreeReplayOptions {
    std::string in, out;
    std::string player = "FunComp";  // a substring of the White or Black tag; both sides in self-play
    int source = 0;                  // 0 self-play, 1 gauntlet
    // About 115 records a root at test 280's reads (12-07: q, m1-3, m4-6 20 each; m7-9, m10-13, m14-20 15; m21+ 10).
    std::vector<double> rates = {1.43e-5, 9.6e-6, 3.6e-5, 6.7e-5, 1.36e-4, 3.2e-4, 7.4e-4};
    std::uint64_t seed = 1;
    int games = 0;  // 0: all
};
void tree_replay(Searcher& searcher, const TreeReplayOptions& options, std::ostream& log);

// The trainer's 32-byte record of a position (bulletformat's ChessBoard: the board from the side to move's view,
// flipped when Black is to move), with the given score (side to move's) and result (0, 1, 2: a loss, a draw, a win).
void chessboard_record(const Position& pos, std::int16_t score, unsigned char result, unsigned char out[32]);

// A tree record's board (.fctt block version 2 on; the author, 12-07: the tree positions' relabel route):
// chessboard_record's 32 bytes (score 0, result a draw) with the state the trainer's record leaves out, in its three
// spare bytes: [29] the castling rights (Position's bits, the low four) and the side to move (0x80: Black), [30] the
// en-passant square + 1 (0: none; Position keeps one only where a capture is legal), [31] the halfmove clock (capped
// at 255). Version 1 blocks have zeros there, so their positions can't be rebuilt.
void tree_board_record(const Position& pos, unsigned char out[32]);
// The position back from such a board as a FEN (fullmove given); false if the bytes don't decode.
bool tree_board_fen(const unsigned char b[32], int fullmove, std::string& fen);

// `treegames`: tree records (.fctt, version 2) as one-position games in our data format (datagen.h), so that rescore,
// its marks, the relabel dispatcher and datatext run on them unchanged. A game a record: opening kind 3 (tree), the
// record's FEN, its root game's result (from the root's colour and result; None if unknown), end External, and one
// record holding the tree's facts (score: the node's subtree score, mostly a bound; depth, nodes, the raw eval and
// correction) with a legal move to replay (the first generated: the record's own best move isn't kept; rescore
// writes its search's best beside it). Game index: the record's ordinal over the inputs in the order given (as
// treetags.py concatenates them), so the tags stay joined to the labels. The filters, in order: pick (a file of
// ordinals, ascending, one a line: a composition chosen from the tags), kinds, dedup (by the record's key, the first
// kept), cap (per root, by a hash of the key). Skipped: version 1 blocks, a FEN whose key isn't the record's (a
// decoding check), positions without a legal move. The game positions keep no history but the halfmove clock, so a
// repetition inside the tree's path is unseen. Export with castleclean=0: datatext counts a one-position game's
// plies as 0, so that filter would drop every position with a queenside right. Never overwrites `out`.
struct TreeGamesOptions {
    std::vector<std::string> in;
    std::string out;
    std::string kinds = "mqg";  // 'm' main search, 'q' stand pat, 'g' the root's game position
    int cap = 0;                // records a root, 0: all
    bool dedup = true;
    std::string pick;
    int worker = 0;  // the games' worker field (to tell batches apart)
};
std::uint64_t tree_games(const TreeGamesOptions& opt, std::ostream& log);

void tree_sample(Searcher& searcher, const TreeSampleOptions& options, std::ostream& log);

// `evalfens`: the measurements for such samples (any build). Reads lines whose last ';' field is a position (a FEN,
// or "startpos moves <uci moves...>") and writes each line back with three fields added: the network's raw
// evaluation (root_eval less its correction), a full-window quiescence search (how far the position is from quiet)
// and a search to `nodes` from a fresh hash (the reference), all in centipawns for the side to move (nodes=0: the raw
// evaluation alone, qs and search written as 0). The first
// `skip` lines are left out and `count` lines measured (0: all): several processes can split one file.
struct EvalFensOptions {
    std::string in, out;
    std::uint64_t nodes = 400000;
    std::uint64_t skip = 0, count = 0;
};

void eval_fens(Searcher& searcher, const EvalFensOptions& options, std::ostream& log);

// The data study's step 4 (relevance: positions from different sources, labelled alike). `labelfens` labels each
// line's position (its last ';' field, or the text before a '|') with a search to `nodes` and writes the trainer's
// text, "<FEN> | <score, White's view> | 0.5" (no game behind the position: train these with result weight 0),
// leaving out what an export leaves out: a position in check, a decisive score, a noisy best move (a capture or a
// promotion). The hash is kept between positions and cleared every 1,000. `perturb` moves each position `plies`
// random legal moves away (the far control), writing the FENs reached (none where a game ends on the way).
struct LabelFensOptions {
    std::string in, out;
    std::uint64_t nodes = 6000;
    std::uint64_t skip = 0, count = 0;
};
void label_fens(Searcher& searcher, const LabelFensOptions& options, std::ostream& log);

struct PerturbOptions {
    std::string in, out;
    int plies = 6;
    std::uint64_t seed = 1;
};
void perturb_fens(const PerturbOptions& options, std::ostream& log);
