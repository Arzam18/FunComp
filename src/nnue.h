#pragma once
#include "pair_features.h"
#include "position.h"
#include "square_features.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

// The neural network evaluation (NNUE), when a network is loaded (UCI
// option EvalFile); without one the hand-written evaluation (eval.h) is
// used and nothing here runs.
//
// Architecture: (768 x KB -> H) x 2 -> OB. Inputs are the pieces on their
// squares, seen from each side: from a side's view, feature
// 384 x (the piece is the other side's) + 64 x piece type + square, the
// square mirrored vertically for Black. King buckets (KB of them) give each
// view its own block of 768 inputs, chosen by that side's king square (in
// its own view) through the network's bucket layout; with mirroring, a king
// on files e-h flips that view's squares left-right (square ^ 7), so the
// layout covers files a-d only. One first layer (weights shared by both
// views) turns each side's features into H hidden values, kept up to date
// incrementally as moves are made: the accumulators. A king move that
// changes its side's bucket or mirroring marks that side's view stale, to
// be rebuilt at the next evaluation. The output layer reads both views, the
// side to move's first, through a squared clipped ReLU (clamp to [0, QA],
// squared), with one set of output weights per output bucket (OB of them,
// by the number of pieces on the board).
//
// File format: an optional header (ours; without one, KB = OB = 1), then
// bullet's quantised output, little-endian int16: first-layer weights
// (768 x KB columns of H, scaled by QA), first-layer biases (H, by QA),
// output weights (OB rows of 2H, by QB: side to move's half first), output
// biases (OB, by QA x QB); zero padding to a multiple of 64 bytes.
//
//   header: "FCNN", u16 version (1 or 2), u16 H, u8 KB, u8 mirrored (0/1),
//           u8 OB, u8 activation (0 = SCReLU), u8 bucket layout[64] (by
//           king square in its side's view); version 2 adds u32 extra
//           feature sets (bit 0: the pawn predicates of pawn_features.h;
//           bits 1-3 and 8: the knight pairs, slider pairs, slider x
//           pawn and connected pairs of pair_features.h; bit 4 retired
//           (the threat family: refused); bits 5-7 and 9: square control
//           and the piece-dependent pawn predicates of
//           square_features.h, bit 10 their control counts,
//           bit 15 mobility;
//           bit 11: the pawn-control map of pawn_features.h, after the
//           predicates, cached with them; bit 17: passed-pawn quality,
//           its pawn-only part after the control map, cached likewise,
//           its piece-dependent part a square family; bit 16: output
//           buckets by endgame type; bit 20: pieces threatened by a
//           lesser piece, a square family);
//           version 3 adds u16 layer1, u16 layer2 (activation 1);
//           version 5 (with feature set bit 19, the material network,
//           bit 21, family L in a side block, or bit 24, family L in a
//           slice of the first layer) adds u16 side, the side block's
//           width, or with bit 24 the slice's (0 without either), u16
//           spare (0), then u16 material1, u16
//           material2 (layer1 and layer2 0 for a single output layer;
//           material1 and material2 0 without the material network);
//           version 6 (10-31; tools/nnue/pack.py, pad.py) has every field
//           of version 5, with or without side networks, then (with bit 25,
//           line control in a slice of the first layer) u16 its width, then
//           (with bit 28, family E in a slice) u16 that slice's width, then
//           zeros to 128 bytes, so the weights start on a 64-byte line: in a
//           mapped file (share()) and in the embedded network, read in place
//
// Family L in a side block (bit 21; tools/trainer/src/sideblock.rs): the
// pieces threatened by a lesser piece (square_features.h's family L, its
// inputs and numbering), each view's into `side` values of their own,
// screlu(biases + the active inputs' columns), then each output bucket's
// 2 x side weights (the side to move's view first), added to the output
// before the scale. In float, last: THREAT_INPUTS columns of side, side
// biases, output buckets rows of 2 x side (the engine quantizes them to
// int16 at load: nnue.cpp, TB_QV and TB_QW).
//
// Family L in a slice of the first layer (bit 24, layered networks; the
// trainer's --threat-slice, 11-01): the same inputs and numbering as the side
// block's, each a column of `side` values added to the first `side` neurons
// of its view before their activation, the left factors of the pairwise
// product (so a threat meets layer1 through the neuron's partner, which sees
// only the pieces). `side` a multiple of 32, at most hidden / 2. In float, in
// the side block's place: THREAT_INPUTS columns of side (the engine
// quantizes them to int16 by QA at load, as the trainer does the first
// layer). An input's column is 2 x side bytes instead of the whole layer's.
//
// Line control in a slice of the first layer (bit 25, layered networks,
// header version 6; the trainer's --line-slice, 11-01; the author: "code the
// faster version"): pair family L's 336 inputs (pair_features.h), each a
// column of `width` values added to the first-half neurons after family L's
// threat slice (from neuron `side` when bit 24 is set, else 0), the pairwise
// product's left factors. Kept in the accumulators: each holds the lines its
// values include (pairfeat::LineState), and evaluate() adds the columns of
// the lines that changed (a pawn or slider moved), a refresh a view's whole
// set. Not with bit 12 (line control as a pair family). In float, after the
// threat block's or slice's floats: 336 columns of width (quantized by QA at
// load).
//
// Family E, control of empty squares, in a slice of the first layer (bit 28,
// layered networks, header version 6; the trainer's --empty-slice, 11-07):
// square_features.h's 192 inputs, each a column of `width` values added to
// the first-half neurons after family L's slice (from neuron `side` when bit
// 24 is set, else 0) and before line control's, the pairwise product's left
// factors. Found at each evaluation, as family L's slice is: its columns are
// summed into the slice's values as layer1 reads them. In float, after line
// control's floats: 192 columns of width (quantized by QA at load).
// Kept in the accumulators as line control's slice is: each holds the sets
// its values include, and evaluate() adds the columns of the squares whose
// state changed, a refresh a view's whole set.
//
// Activation 2, the ramps (flat networks; ROADMAP, Expressive small layers,
// idea 3): each hidden value x clipped to [0, QA] goes to the output as
// three ramps, clamp(3x - k QA, 0, QA) for k 0-2, each with its own weight,
// in place of the squared clipped ReLU, so every neuron's activation is a
// piecewise-linear curve of its own bending at a third and two thirds. The
// output weights are OB rows of 2 x 3 x H (the side to move's ramps 0, 1, 2,
// H each, then the other side's), by QB_RAMPS (256: three ramps a value,
// linear, round coarser than one square at QB); their sum is divided by
// QB_RAMPS / QB before the biases (by QA x QB, as with the square).
//
// Activation 1, the pairwise multi-layer network: each side's hidden values
// clipped to [0, 1], its two halves multiplied pairwise (H / 2 a side), then
// H -> layer1 -> layer2 -> 1 with squared clipped ReLU between, every layer
// chosen by output bucket. With the quadratic pairs (feature set bit 23;
// ROADMAP, Expressive small layers, idea 1b) layer2 reads 2.5 x layer1
// values: layer1's outputs clipped to [0, 1], the same squared, and the
// products of the pairs (j, j + layer1 / 2) clipped, so its weights make
// every quadratic of each pair; layer2's rows are that long. With the linear
// term (bit 26) layer2 reads the clipped values and their squares without the
// products: 2 x layer1. After the first layer's int16 weights and biases
// come float32 weights: OB x layer1 rows of H, OB x layer1 biases, OB x layer2
// rows of layer1, OB x layer2 biases, OB rows of layer2, OB biases.
//
// With the pawn predicates, their 1,408 inputs follow the piece inputs (one
// block shared by every king bucket; per view, feature (predicate x 2 + the
// pawn is the other side's) x 64 + square, in the view's orientation and
// mirroring). They depend on pawns only, so each view's share of the first
// layer is cached by pawn key and added at evaluation, not kept in the
// accumulators.
//
// With pair or square-control families, their inputs follow (one
// block shared by every king bucket: the families in pair_features.h's,
// then square_features.h's order and numbering, in the view's orientation
// and mirroring). Each accumulator keeps its views' active extra inputs;
// evaluation catches up on the ones that changed since.
//
// The material network (bit 19; tools/trainer/src/material.rs): each
// side's piece counts as one-hot inputs (MATERIAL_INPUTS a view: the view's
// side's block, the other side's, an opposite-bishops flag), a small net g,
// MATERIAL_INPUTS -> material1 -> material2 -> 1 with squared clipped ReLU,
// and M = g(us, them) - g(them, us) plus its last bias once, added to the
// output before the scale. Its weights come last, in float32: MATERIAL_INPUTS
// columns of material1, material1 biases, material1 columns of material2,
// material2 biases, material2 weights, one bias. M depends on material
// alone, so it is cached by material per thread.
//
// Without a header, H follows from the file size. The output is in units of
// the trainer's sigmoid scale; params::nnue_scale (centipawns per unit, the
// trainer's eval scale) turns it into the engine's centipawns.
namespace nnue {

inline constexpr int QA = 255;
inline constexpr int QB = 64;
// 1536 since 2026-10-19 (the author: a flat 1536k7 net). The AVX2 output
// path's 32-bit lanes still fit: 1536 / 16 x 2 x 255^2 x 128 < 2^31. A
// research build may raise it (CMake's MAX_HIDDEN, 2026-11-08: the 2048k7
// net) as far as those lanes allow: 2048 / 16 x 2 x 255^2 x 128 < 2^31.
#ifdef FUNCOMP_MAX_HIDDEN
inline constexpr int MAX_HIDDEN = FUNCOMP_MAX_HIDDEN;
#else
inline constexpr int MAX_HIDDEN = 1536;
#endif
static_assert(MAX_HIDDEN % 256 == 0 && MAX_HIDDEN >= 1536, "MAX_HIDDEN: a multiple of 256, at least 1536");
static_assert(static_cast<long long>(MAX_HIDDEN) / 16 * 2 * 255 * 255 * 128 < (1LL << 31),
              "MAX_HIDDEN: the AVX2 output path's 32-bit lanes would overflow");
inline constexpr int INPUTS = 768;
inline constexpr int MAX_KING_BUCKETS = 32;
inline constexpr int MAX_OUTPUT_BUCKETS = 32;  // 8 material x 3 king states + 3 endgame types fits
inline constexpr int HEADER_BYTES = 76;     // version 1; versions 2, 3, 5 and 6 (and 7) add 4, 8, 16 and 52
inline constexpr int MAX_EXTRA_INPUTS = 2316;  // pairfeat::MAX_ACTIVE + sqfeat::MAX_ACTIVE + sqfeat::PIECE_STATE_MAX + sqfeat::RELATION_MAX
                                               // + sqfeat::ATTACK_STATE_MAX
inline constexpr std::uint32_t PAWN_SPANS_BIT = 2048;  // header feature set: the pawn-control map
// Header feature sets: the first layer's block chosen by the king's state
// (KING_STATES of them, nnue.cpp's king_state(): location, castling
// rights counting as one, x pawn shelter)
// in place of the king-square layout; output buckets split three ways by
// the side to move's shelter (material buckets x 3).
inline constexpr std::uint32_t KING_STATE_BIT = 8192;
inline constexpr std::uint32_t KING_STATE_OUTPUT_BIT = 16384;
inline constexpr int KING_STATES = 15;
// With fewer king buckets than KING_STATES, the states are merged: the
// header's layout bytes 0-14 give each state's block (every block used,
// the other layout bytes 0), e.g. the rare full-shelter states folded into
// their neighbours (the author, 2026-10-18: thin states starve).
// Header feature set: the first layer's block chosen by the bare king
// state (KING_LOCATIONS of them, nnue.cpp's king_location(): edge, c/f,
// d/e, advanced, castling rights left), without the shelter, so a pawn
// move never switches blocks (ROADMAP 5b; the pawn predicates can carry
// the shelter instead, the author).
inline constexpr std::uint32_t KING_LOCATION_BIT = 262144;
inline constexpr int KING_LOCATIONS = 5;
// Header feature set: three output buckets after the others, by endgame
// type, taking over where one applies (nnue.cpp's endgame_type(): no pawns,
// pawns only, opposite-coloured bishops only; ROADMAP, Try 5, G).
inline constexpr std::uint32_t ENDGAME_OUTPUT_BIT = 65536;
inline constexpr int ENDGAME_TYPES = 3;
// Header feature set: the queen-presence input bucket (ROADMAP, Now, after
// test 182; the trainer's --buckets seven-queens, queens.rs): KB blocks, the
// layout's KB / 2 by king square (every layout byte under KB / 2), then the
// same again while any queen is on the board, so positions with queens and
// without have their own piece weights. Both views change block together,
// when the last queen leaves or one appears: update() asks evaluate() to
// recheck after such a move, as with king states. Not with king states.
inline constexpr std::uint32_t QUEEN_BUCKET_BIT = 134217728;
// Header feature set: the king-pair input bucket (ROADMAP, Now, test 196; the
// trainer's --buckets seven-kings, kings.rs): KB blocks, the layout's KB / 4
// by the view's own king square (every layout byte under KB / 4), then the
// same again for each of the enemy king's regions from that view (after the
// view's mirroring; king_pair_region()): its back two ranks on the view's
// king's wing (files a-c), in the centre (d-e) or on the opposite wing (f-h),
// or off its back two ranks. A piece's weights depend on both kings at once.
// Each view changes block on its own, when either king moves across a
// boundary: update() asks evaluate() to recheck after any king move. Not with
// king states or the queen bucket.
inline constexpr std::uint32_t KING_PAIR_BIT = 2147483648u;
inline constexpr int KING_PAIR_REGIONS = 4;
// The second feature word (header version 7: version 6's 128 bytes with every slice width field at 92-97, 0 when
// unused, then u32 more feature sets at 98-101, then zeros; 11-12, every bit of the first word in use): bit 0, piece
// states (square_features.h): extra inputs after the square families and before family L's, kept in the
// accumulators' extra lists, so evaluate() catches them up lazily as it does the others.
inline constexpr std::uint32_t PIECE_STATES_BIT2 = 1;
// The second feature word's bits 1-3 and 5: family R, pieces' relations (test 203; square_features.h, sqfeat::RelThreats
// and the rest): threats (bit 1), support (bit 2), the target-centred encoding (bit 3), its extras (bit 5); bit 4 is
// not used (family T's number). Extra inputs after the piece states and before family L's, in the extra lists. Bit 8
// (relr-pawns): its pawn contacts, after the extras (sqfeat::RelPawns); bit 9 (relr-enprise): two or more en prise,
// after them (sqfeat::RelEnPrise); bit 10 (relr-tactics): the available tactics, after those (sqfeat::RelTactics);
// bit 11 (relr-geometry): the passers' geometry, after those (sqfeat::RelGeometry); bit 12 (relr-trapped): trapped
// pieces, after those (sqfeat::RelTrapped); bit 13 (relr-king): king attack geometry, after those (sqfeat::RelKing).
inline constexpr std::uint32_t RELATION_THREATS_BIT2 = 2, RELATION_SUPPORT_BIT2 = 4, RELATION_CENTRED_BIT2 = 8,
                               RELATION_EXTRAS_BIT2 = 32, RELATION_PAWNS_BIT2 = 256,
                               RELATION_ENPRISE_BIT2 = 512, RELATION_TACTICS_BIT2 = 1024, RELATION_GEOMETRY_BIT2 = 2048,
                               RELATION_TRAPPED_BIT2 = 4096, RELATION_KING_BIT2 = 8192;
// The second feature word's bits 6 and 7: family A, attack states (test 204; square_features.h, sqfeat::AttackIncoming
// and AttackOutgoing): each piece's incoming state (bit 6) and outgoing role (bit 7) as if its own piece type. Extra
// inputs after family R's and before family L's, in the extra lists.
inline constexpr std::uint32_t ATTACK_INCOMING_BIT2 = 64, ATTACK_OUTGOING_BIT2 = 128;
// Header feature set: family E, control of empty squares, in a slice of the
// first layer (header version 6, above).
inline constexpr std::uint32_t EMPTY_SLICE_BIT = 268435456;
// Header feature set: material counts as first-layer inputs (bit 29, the
// trainer's --material-inputs, 11-08): each side's counts of pawns to queens
// as thermometers (a pawn count of at least 1 to 8, knights, bishops and
// rooks at least 1 to 3, queens at least 1 to 2: the material network's caps,
// the last standing for more), the view's side first, then the
// opposite-bishops flag, MATERIAL_COUNT_INPUTS in all: a block of the whole
// first layer after every other input (after family L's 896 with bit 20),
// not a network of their own. The same knowledge as the material network's
// one-hot counts (a linear map of them), but a capture changes one input a
// view, not two. Kept in the accumulators: a capture or a
// promotion swaps the count inputs that changed in the move's own pass over
// the values (update()), and a refresh-cache entry holds the material its
// values include, as it holds its pieces.
inline constexpr std::uint32_t MATERIAL_INPUTS_BIT = 536870912;
inline constexpr int MATERIAL_COUNT_INPUTS = 39;
// Header feature set: the pawn predicates in a slice of the first layer (bit
// 30, layered networks, header version 6; the trainer's --pawn-slice, 11-08):
// pawn_features.h's 1,408 inputs, each a column of `width` values added to
// the first-half neurons after line control's slice (the pairwise product's
// left factors), in place of the predicates' full-width columns (not with
// bit 0, the control map or passed-pawn quality). Its width at bytes 96-97,
// its floats after family E's (quantized by QA at load). Cached by pawn
// structure as the full-width predicates are, a share of `width` values a
// view, added as layer1 reads them: their cost (cache, compute, read) shrinks
// with the width.
inline constexpr std::uint32_t PAWN_SLICE_BIT = 1073741824;
// Header feature set: the material network (header version 5, above).
inline constexpr std::uint32_t MATERIAL_BIT = 524288;
inline constexpr int MATERIAL_INPUTS = 49;
inline constexpr int MATERIAL_ACTIVE = 11;
inline constexpr int MAX_MATERIAL = 256;  // either width
// Header feature set: family L in a side block (header version 5, above).
inline constexpr std::uint32_t THREAT_BLOCK_BIT = 2097152;
inline constexpr int THREAT_INPUTS = 896;  // sqfeat::THREATENED_FEATURES
inline constexpr int MAX_THREAT_BLOCK = 64;
// Header feature set: family L in a slice of the first layer (header
// version 5, above).
inline constexpr std::uint32_t THREAT_SLICE_BIT = 16777216;
// Header feature set: line control in a slice of the first layer (header
// version 6, above).
inline constexpr std::uint32_t LINE_SLICE_BIT = 33554432;
// Header feature set: the quadratic pairs into layer2 (above; layered
// networks, layer1 even and at most 128).
inline constexpr std::uint32_t QUADRATIC_BIT = 8388608;
// Header feature set: the linear term into layer2, the quadratic pairs
// without the products (above; layered networks, layer1 at most 128; not
// with the quadratic pairs).
inline constexpr std::uint32_t LINEAR_BIT = 67108864;
inline constexpr int RAMPS = 3;  // activation 2's ramps a hidden value
inline constexpr int QB_RAMPS = 256;

// Storage that starts on a 64-byte line, for the weights and the caches the
// vector paths read 32 bytes at a time. A std::vector's block starts where
// the heap puts it (16 bytes into a line for some), and half the loads from
// such a block cross a line: 3.1's net ran 3.2% more nodes a second with its
// arrays aligned, nearly all of it from the sparse layer1's weights (10-31,
// ROADMAP). It also takes the heap's luck out of comparing two builds' speed.
// A block of 4 MB or more starts on a 2 MB page and asks for such pages (Linux's madvise; elsewhere 64-aligned as before), so the
// first layer's columns and the hash table cost far fewer page walks (test 294, 12-04, an 8700K: +2.0% nodes a second on
// a plain net, +3.2% on a family R net, +4.6% there with 256 MB of hash).
inline constexpr std::size_t HUGE_PAGE = std::size_t{1} << 21;
inline std::size_t block_align(std::size_t bytes) {
#if defined(__linux__)
    if (bytes >= 2 * HUGE_PAGE) return HUGE_PAGE;
#endif
    (void)bytes;
    return 64;
}
inline void* new_block(std::size_t bytes) {
    const std::size_t a = block_align(bytes), n = (bytes + a - 1) / a * a;
    void* p = ::operator new(n, std::align_val_t{a});
#if defined(__linux__)
    if (a == HUGE_PAGE) madvise(p, n, MADV_HUGEPAGE);
#endif
    return p;
}
inline void delete_block(void* p, std::size_t bytes) { ::operator delete(p, std::align_val_t{block_align(bytes)}); }
template <class T> struct LineAllocator {
    using value_type = T;
    // Stateless, so a vector's move assignment takes the buffer. Said outright for libc++ (Android's NDK, 12-16), which
    // otherwise also compiles the element-by-element fallback, and the hash table's clusters (atomics) can't be assigned.
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::true_type;
    LineAllocator() = default;
    template <class U> LineAllocator(const LineAllocator<U>&) {}
    T* allocate(std::size_t n) { return static_cast<T*>(new_block(n * sizeof(T))); }
    void deallocate(T* p, std::size_t n) { delete_block(p, n * sizeof(T)); }
    friend bool operator==(LineAllocator, LineAllocator) { return true; }
};
template <class T> using LineVector = std::vector<T, LineAllocator<T>>;


// Loads a network; an empty path (or "<empty>") unloads, "<embedded>"
// loads the one compiled into the binary. Returns false, leaving no network
// loaded, if the file is missing or not a network.
bool load(const std::string& path);
// The network compiled into the binary (CMake EMBED_NET; embedded_net.cpp):
// its bytes, or nullptr and 0 in a build without one.
const unsigned char* embedded_data();
std::size_t embedded_size();
inline bool embedded() { return embedded_size() > 0; }
// Shares the loaded network's first layer with the other processes that run
// the same network file (data generation's workers, the engines of a
// match). Each process otherwise holds its own copy (1.5 MB at 1024
// hidden), and a dozen copies don't fit the processor's shared cache beside
// everything else, so update() waits on memory for its columns (profiled on
// an 8700K, 2026-10-11: 41% of the loads that went to memory were its; 12
// processes ran 6 to 8% more nodes a second with one copy). The file is
// mapped read-only and the first layer read from the mapping, once it has
// been checked to hold the values loaded: the same values, so the same
// evaluations. Returns whether the first layer is shared now; false (and
// nothing changed) without a network, when the file no longer holds what
// was loaded or can't be mapped, or on a big-endian machine. Not while a
// search runs. In a file of header version 6 the mapped weights start on a
// line (before it, at the header's 76 to 92 bytes: datagen's flat 512 ran
// 1.85% slower so, 10-31). The embedded network of version 6 is read in
// place (shared by every process of the binary): true.
bool share();
bool shared();
// Whether the first layer's weights start on a 64-byte line: a copy's always
// (LineAllocator), a shared file's in header version 6 (datagen says so).
bool first_layer_aligned();
// Whether a shared first layer still holds the values that were loaded: a
// mapped file rewritten on disk would change them under a running engine.
// (Windows refuses writes to the file while it is shared; elsewhere nothing
// does, so data generation checks before it writes each game.) True when
// not shared.
bool shared_intact();
bool active();
int hidden();
int king_buckets();
int output_buckets();
bool pawn_features();
// Whether the network has the pawn-control map (pawn_features.h).
bool pawn_span_features();
// Whether the network chooses its first-layer block, or splits its output
// buckets, by the king's state.
bool king_state_buckets();
bool king_location_buckets();
bool king_state_output_buckets();
bool endgame_output_buckets();
bool passer_features();
// Whether the network has the material network, and its value M for `pos`
// in centipawns from the side to move's view (0 without one): the material
// half of the evaluation, for the disagreement signal (ROADMAP).
bool material_network();
int material_eval(const Position& pos);
// Family L's side block's width (0: none).
int threat_block();
// Family L's slice of the first layer: its width (0: none).
int threat_slice();
// Line control's slice of the first layer: its width (0: none).
int line_slice();
// Family E's slice of the first layer: its width (0: none).
int empty_slice();
// The pawn predicates' slice of the first layer: its width (0: none).
int pawn_slice();
// The output bucket the loaded network uses for `pos` (testing).
int output_bucket(const Position& pos);
// The king state of `side`'s king (0-14: location x 3 + shelter, as the
// king-state blocks use it) and the endgame type (0 no pawns, 1 pawns only,
// 2 opposite-coloured bishops only, -1 none), whatever network is loaded:
// the start reservoir's tags (reservoir.h).
int king_state_of(const Position& pos, Color side);
int endgame_type_of(const Position& pos);
// The pair families the network declares (pairfeat::Family bits; 0 none).
unsigned pair_families();
// Threat and square-control families (sqfeat::Family bits; 0 none).
unsigned square_families();
const std::string& loaded_path();

// Both sides' hidden values, [White][...] and [Black][...], each side's
// king square when they were computed, and whether a side's values are
// stale (its king changed bucket or mirroring) and must be rebuilt.
//
// With extra families (pair_features.h, square_features.h) an accumulator
// also needs the lists of the extra inputs included in each side's values
// (offsets into their block, ascending): kept apart, owned by whoever owns
// the accumulator and attached only for networks that declare extra
// families, so that networks without them pay nothing.
struct ExtraLists {
    std::array<std::array<std::uint32_t, MAX_EXTRA_INPUTS>, 2> v;
    std::array<std::uint16_t, 2> n{};
    // Family R without its extras (threats, support or both): the board's relations each side's values include
    // (sqfeat::relation_pairs(), ascending), instead of their inputs in `v`: a view catches up by one walk over the
    // two boards' lists and numbers only the relations that left or came (nnue.cpp, catch_up_extras()).
    std::array<sqfeat::RelationList, 2> rel;
    // The hybrid path (nnue.cpp direct_by_board()): this view's family R block empty at its last catch-up (the whole
    // count past sqfeat::RELATION_MAX), the board's direct relations taken out of a copy when evaluated.
    std::array<bool, 2> rel_void{};
};
struct Accumulator {
    alignas(64) std::array<std::array<std::int16_t, MAX_HIDDEN>, 2> v;
    std::array<std::int8_t, 2> king{};
    std::array<bool, 2> stale{};
    // With king-state buckets: the state each side's values were built for,
    // and whether a move of that side's king or pawns asks for a recheck.
    std::array<std::int8_t, 2> bucket{};
    std::array<bool, 2> recheck{};
    ExtraLists* extras = nullptr;  // needed when extra_families()
    // With the material network: the position's material (nnue.cpp
    // material_signature(): each side's counts, bishops by square colour,
    // kept up by the moves that make a piece appear or leave) and
    // g(white, black) - g(black, white) for it, when `material_known`
    // (carried by the moves that keep the material, found again after a
    // capture or promotion).
    std::uint64_t material_signature = 0;
    float material = 0.0f;
    bool material_known = false;
    // With line control in a slice (bit 25): the lines the values include.
    pairfeat::LineState lines;
    // With family E's slice (bit 28): the sets the values include (sqfeat::empty_control()).
    std::array<Bitboard, 3> empty{};
};

// Whether the loaded network declares any extra family.
bool extra_families();
// Family R's hybrid path (uci RelationHybrid, default on; the research tools turn it off for their lists): a net's
// direct relations kept by the board whatever other families it has. The same values on or off.
extern bool relation_hybrid;
// Whether the network has piece states (the second feature word's bit 0).
bool piece_states();
// Family R's bits in the second feature word (0 without it).
unsigned relations();
// Family A's bits in the second feature word (0 without it).
unsigned attack_states();

// The refresh cache (ROADMAP 5d): for each view and first-layer block (king
// bucket or king state, and mirroring), the piece part of the hidden values
// last built there and the pieces it includes. A stale view starts from its
// block's entry and applies only the pieces that differ, instead of every
// piece from the biases: the same sums, so the same values. One per search
// thread (the Evaluator's); reset() fits it to the loaded network.
struct RefreshCache {
    struct Entry {
        alignas(64) std::array<std::int16_t, MAX_HIDDEN> v;
        std::array<Bitboard, 12> pieces;
        // With material counts as inputs (bit 29): the material signature whose inputs `v` includes (~0: none).
        std::uint64_t material;
    };
    std::vector<Entry> entries;  // [view][block][mirrored]
    // With the material network, its values by material key (nnue.cpp
    // material_white()): filled as material combinations are met.
    struct MaterialEntry {
        std::uint64_t key;  // the material signature
        float white;
    };
    std::vector<MaterialEntry> material;
    std::uint32_t material_generation = 0;  // the network's load it was filled for
    // With pawn-only inputs: each slot's pawn key (and both views'
    // mirroring) and both views' pawn-only share of the first layer (nnue.cpp
    // pawn_shares()), kept as the material slots are.
    std::vector<std::uint64_t> pawn_keys;
    LineVector<std::int16_t> pawn_values;
    std::uint32_t pawn_generation = 0;
    void reset();
};

// From scratch, from the board.
void refresh(const Position& pos, Accumulator& acc);
// `to` = `from` with one move's piece changes applied.
void update(const Accumulator& from, Accumulator& to, const MoveChanges& changes, const Position& after);
// The same in two halves, for a net whose moves' relation changes are recorded (relations_recorded(): Evaluator's lazy
// updates): the changes found when the move is made, from the position after it, and the columns applied when an
// evaluation needs them.
bool relations_recorded();
void relation_delta(const MoveChanges& changes, const Position& after, sqfeat::RelationDelta& delta);
void update(const Accumulator& from, Accumulator& to, const MoveChanges& changes, const sqfeat::RelationDelta& delta);
// The network's evaluation in centipawns, from the side to move's view;
// rebuilds stale views first, from `pos` (the position `acc` describes),
// through `cache` when given.
int evaluate(Accumulator& acc, const Position& pos, RefreshCache* cache = nullptr);
// From scratch, for tests and data tools.
int evaluate(const Position& pos);
// Debugging: every active input of both views (side to move's first), sorted,
// under the loaded network's layout, pawn predicates included; to compare
// with the trainer's (tools/trainer --print-features).
void active_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm);
// Debugging: the material network's active inputs, both views (side to
// move's first), in the trainer's order (--print-features prints them).
void material_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm);
// Debugging: family L's inputs, both views (side to move's first), each
// sorted, as the side block reads them (the trainer's --print-features).
void threat_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm);
// A position's line-control inputs, each view's, for check-nets (bit 25's
// slice reads them as the pair family numbers them).
void line_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm);
// Debugging: family E's inputs, both views (side to move's first), each sorted, for check-nets.
void empty_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm);
// Research (test 198, "emptystudy"): whether the loaded network has family E's slice, and its evaluation with the
// family E inputs of the squares in `drop` switched off (per state in sqfeat::empty_control()'s board terms: white
// only, black only, both), from a fresh refresh; with no slice, the plain evaluation.
bool has_empty_slice();
int evaluate_without_empty(const Position& pos, const std::array<Bitboard, 3>& drop);
// The pawn slice's active inputs (0 to 1,407), each view sorted.
void pawn_slice_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm);
// Debugging: every later evaluation by a layered network writes its first
// dense layer's inputs (hidden bytes: the side to move's products, then the
// other side's) to `f`; nullptr stops it (nnueeval p8=, tools/nnue/permute.py).
void dump_layer1_inputs(std::FILE* f);
// The loaded network's evaluation path, for the load message: its later layers
// and which code runs each (2026-10-19: a layered net that fell back to a
// slower path silently would only show as lost games).
std::string evaluation_path();

// relr-cells (research only, never merged): family R's inputs by cell (sqfeat::relation_cell()) for uci.cpp's
// "cellrank". A network with family R in its extra lists (the target-centred encoding with the extras), no slices.
namespace research {
struct CellPosition {
    std::vector<std::int16_t> values;                   // both views' values with every input, White's then Black's
    std::array<std::vector<std::uint32_t>, 2> columns;  // each view's family R inputs, as first-layer columns
    std::array<std::vector<std::uint8_t>, 2> cells;     // and their cells
};
// From scratch with every input; false for a network the ranking doesn't take.
bool cell_prepare(const Position& pos, CellPosition& out);
// The network's evaluation (evaluate()'s) from both views' values as given.
int cell_evaluate(const Position& pos, const std::int16_t* values);
// `values` less the columns of every input of `cell` that `p` holds.
void cell_subtract(std::int16_t* values, const CellPosition& p, int cell);
// Each cell's columns applied since the start, both views: at evaluate()'s catch-ups (the inputs that left or
// came) and at refreshes (every input). Written at exit to stderr when FUNCOMP_CELL_COUNT is set.
const std::array<std::uint64_t, sqfeat::RELATION_CELLS>& cell_catchups();
const std::array<std::uint64_t, sqfeat::RELATION_CELLS>& cell_refreshes();
}  // namespace research

}  // namespace nnue
