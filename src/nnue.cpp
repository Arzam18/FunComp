#include "nnue.h"
#include "eval_count.h"
#ifdef FUNCOMP_RELPROFILE
#include <x86intrin.h>
#endif
#ifdef EVAL_COUNT
eval_count::Table eval_count::table;
#endif
#include "params.h"
#include "pair_features.h"
#include "pawn_features.h"
#include "square_features.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
// 64-bit ARM (Android's arm64-v8a, Linux aarch64): NEON paths beside the
// AVX2 ones, each computing what its AVX2 twin does in the same order, so
// both give the same evaluations (and bench node counts).
#include <arm_neon.h>
#define FUNCOMP_NEON 1
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nnue {

bool relation_hybrid = true;  // nnue.h; the hybrid path (direct_by_board())

namespace {

struct Network {
    int hidden = 0;
    int king_buckets = 1;
    int output_buckets = 1;
    bool mirrored = false;
    std::array<std::uint8_t, 64> layout{};  // king bucket by king square, in its side's view
    // The first layer as the accumulators read it: l0w's values, or after
    // share() the same values in the mapped network file (l0w is then
    // empty). `weights_at` is where the file's weights start; `l0_count` and
    // `l0_sum` describe a shared first layer, for shared_intact().
    const std::int16_t* l0 = nullptr;
    bool in_place = false;  // l0 in the embedded network's bytes (load(), header version 6)
    std::shared_ptr<void> mapping;
    std::size_t weights_at = 0, l0_count = 0;
    std::uint64_t l0_sum = 0;
    LineVector<std::int16_t> l0w;          // INPUTS x king_buckets columns of `hidden`
    LineVector<std::int16_t> l0b;          // hidden
    LineVector<std::int16_t> l1w;          // output_buckets rows of 2 x hidden
    LineVector<std::int16_t> l1b;          // output_buckets
    // Output weights small enough (|w| <= 512) for the products over a
    // chunk of 32 hidden values, both sides (64 products), to fit in 32 bits
    // (64 x 255^2 x 512 < 2^31): bullet clips weights to about
    // +-1.98 x QB = 127.
    bool small_output = false;
    // The AVX2 output path: hidden a multiple of 16 and |w| <= 128, so a
    // clamped hidden value (<= 255) times a weight fits in 16 bits and the
    // 32-bit lane sums can't overflow (per side, at most MAX_HIDDEN / 16 x 2
    // x 255 x 255 x 128 < 2^31 for MAX_HIDDEN 1536). Same results as the scalar code.
    bool simd_output = false;
    // The pawn predicates as extra inputs (pawn_features.h), after the
    // piece inputs.
    bool pawns = false;
    // The pawn-control map (pawn_features.h, feature set bit 11), after the
    // predicates, cached with them.
    bool pawn_spans = false;
    // Any pawn-only share to add (the predicates, the control map, passed-pawn quality's pawn-only part, or the pawn
    // slice), set at load.
    bool pawn_share = false;
    // The pawn slice with family L in the whole first layer (bit 30 with bit 20; test 187's combination, 11-09):
    // the slice's share folded into copies of the views first (family L's fused path adds a share to every value),
    // set at load.
    bool pawn_copies = false;
    // King-state buckets (feature set bit 13: the first layer's block by
    // king_state(), 15 of them, in place of the layout) and output buckets
    // split by the side to move's shelter (bit 14: material buckets x 3).
    bool king_state = false;
    // Each king state's block: the state itself, or with merged states
    // (fewer king buckets, nnue.h) the header's layout bytes.
    std::array<std::uint8_t, KING_STATES> state_block{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    // The bare king state (bit 18: king_location(), 5 blocks), likewise.
    bool king_location = false;
    // The queen-presence bucket (QUEEN_BUCKET_BIT): the layout's block, plus KB / 2 while a queen is on the board.
    bool queens = false;
    // The king-pair bucket (KING_PAIR_BIT): the layout's block, plus KB / 4 x the enemy king's region from the view.
    bool king_pair = false;
    bool king_state_output = false;
    // Output buckets by endgame type (bit 16: ENDGAME_TYPES after the
    // others) and passed-pawn quality (bit 17: its pawn-only part with the
    // cached pawn inputs, its piece-dependent part a square family).
    bool endgame_output = false;
    bool passers = false;
    // The extra families after the pawn predicates, kept in the
    // accumulators' lists: pairs (pair_features.h; feature set bits 1-3),
    // then square control (square_features.h; bits 5-7, 9, 10, 15, 17; bit 4, the
    // retired threat family, is refused).
    // `extra_base` is the first input of their block.
    unsigned pair_families = 0;
    unsigned square_families = 0;
    bool piece_states = false;  // the second feature word's bit 0 (square_features.h)
    unsigned relations = 0;     // family R, the second feature word's bits 1-3 and 5 (square_features.h)
    unsigned attack_states = 0; // family A, the second feature word's bits 6 and 7 (square_features.h)
    std::size_t extra_base = 0;
    // Family L, pieces threatened by a lesser piece (bit 20), the last block:
    // not in the lists (`square_families` leaves it out) but added at each
    // evaluation (evaluate()), its few inputs found once for both views.
    bool threats = false;
    std::size_t threat_base = 0;
    // Material counts as first-layer inputs (bit 29): after every other input; kept in the accumulators by
    // update() and the refresh cache (material_changes()).
    bool material_inputs = false;
    std::size_t material_base = 0;
    // The pairwise multi-layer architecture (header version 3, activation
    // 1): hidden layers of layer1 and layer2 (0: the single output layer
    // above), in floating point as the trainer saves them, one set per
    // output bucket: f1w (OB x layer1 rows of hidden), f2w (OB x layer2
    // rows of layer1), f3w (OB rows of layer2), biases alike.
    int layer1 = 0, layer2 = 0;
    LineVector<float> f1w, f1b, f2w, f2b, f3w, f3b;
    // With the quadratic pairs (bit 23) layer2 reads 2.5 x layer1 values,
    // with the linear term (bit 26) 2 x layer1, the products left out:
    // `l2in` is layer2's row length either way, f2w OB x layer2 rows of it.
    // `clipped`: layer2 reads the clipped values before their squares (either).
    bool quadratic = false, linear = false, clipped = false;
    int l2in = 0;
    // Activation 2 (flat networks): three ramps a hidden value in place of
    // the squared clipped ReLU; l1w is then OB rows of 2 x RAMPS x hidden.
    bool ramps = false;
    bool ramps_simd = false;  // the AVX2 ramps path: hidden a multiple of 16, |w| <= 1024
    // layer1 quantized at load (the author, 2026-10-18: the float layer cost
    // a layered net about 3x a node): each row's weights in int8 at its own
    // scale (127 / its largest |weight|), and the factor that turns a row's
    // int32 sum over the uint8 pairwise products back into the float sum.
    LineVector<std::int8_t> q1w;
    LineVector<float> q1scale;
    // The same int8 weights block by block for the sparse path (2026-10-19): for each 4 inputs, their
    // weights for every row together (row by row, 4 bytes each), a bucket's blocks one after another
    // in runs of 64, each run followed by a block of zero weights (2026-10-23: sparse_layer1's stop).
    // When layer1 is a multiple of 8 (and hidden of 32).
    LineVector<std::int8_t> q1s;
    // layer2's weights transposed, a bucket's layer1 rows of layer2: the SIMD
    // path adds one input's weights to eight of the bucket's outputs at once.
    LineVector<float> f2t;
    // layer2 in int8 too (the author, 2026-10-19): each row's weights at its
    // own scale, block-major as q1s, and the factor that turns a row's int32
    // sum over its inputs (layer1's outputs, in [0, 1], as uint8 in [0, 127])
    // back into the float sum. When layer1 is a multiple of 4, layer2 of 8.
    LineVector<std::int8_t> q2s;
    LineVector<float> q2scale;
    // The material network (feature set bit 19, header version 5): its
    // widths (0: none) and weights in float, as the trainer saves them: mw0
    // (MATERIAL_INPUTS columns of m1), mb0, mw1 (m1 columns of m2), mb1, mw2
    // (m2), mb2.
    int m1 = 0, m2 = 0;
    LineVector<float> mw0, mb0, mw1, mb1, mw2;
    float mb2 = 0.0f;
    // Family L in a side block (bit 21): its width (0: none) and weights,
    // saved in float and quantized at load to int16 (11-01): tbw
    // (THREAT_INPUTS columns of tb) and tbb by TB_QV, tbo (output buckets rows
    // of 2 x tb) by TB_QW; and each output bucket's share when neither view
    // has an input.
    int tb = 0;
    LineVector<std::int16_t> tbw, tbb, tbo;
    LineVector<float> tb_const;
    // Family L in a slice of the first layer (bit 24): its width (0: none)
    // and its THREAT_INPUTS columns of `ls` values, in int16 by QA (saved in
    // float, quantized at load as the trainer quantizes the first layer).
    int ls = 0;
    LineVector<std::int16_t> lsw;
    // Line control in a slice of the first layer (bit 25): its width (0:
    // none) and its 336 columns of `lc` values in int16 by QA, from neuron
    // `ls` (after family L's slice).
    int lc = 0;
    LineVector<std::int16_t> lcw;
    // Family E's slice (bit 28): its width (0: none), after family L's slice, and its columns in int16.
    int es = 0;
    LineVector<std::int16_t> esw;
    // The pawn predicates' slice (bit 30): its width (0: none), after line control's slice, and its columns in int16.
    int ps = 0;
    LineVector<std::int16_t> psw;
    bool family_l = false;  // threats, ls or es: family L's or E's inputs at each evaluation
    std::string path;
};

Network net;
// Bumped by every load: cached pawn contributions of an earlier network
// are stale.
std::uint32_t generation = 0;

int own_square(Color view, int square) { return view == Color::White ? square : square ^ 56; }

// A view's block of inputs and its mirroring, from its king's square.
struct ViewKey {
    int base;  // first input of the king bucket's block
    int flip;  // 7 when the view is mirrored left-right, else 0
    bool operator==(const ViewKey&) const = default;
};

// With king-state or king-location buckets the block is the state's
// (`state`), not the layout's.
ViewKey view_key(Color view, int king_square, int state = 0) {
    const int k = own_square(view, king_square);
    const int bucket = net.king_state || net.king_location
                           ? state
                           : net.layout[static_cast<std::size_t>(k)] +
                                 (net.queens      ? state * (net.king_buckets / 2)
                                  : net.king_pair ? state * (net.king_buckets / KING_PAIR_REGIONS)
                                                  : 0);
    return {bucket * INPUTS, net.mirrored && (k & 7) > 3 ? 7 : 0};
}

// The king's pawn shelter from `view`'s side: of the king's file and its
// neighbours, how many have no own pawn on the two ranks in front of the
// king, at most 2 (0 intact, 1 weakened, 2 broken).
int shelter(const Position& pos, int view) {
    const Color v = static_cast<Color>(view);
    Bitboard own = pos.pieces(view == 0 ? WP : BP);
    if (view == 1) own = __builtin_bswap64(own);
    const Bitboard kb = pos.pieces(view == 0 ? WK : BK);
    const int k = own_square(v, kb ? std::countr_zero(kb) : 0);
    const int f = k & 7, r = k >> 3;
    Bitboard front = 0;
    for (int q = r + 1; q <= std::min(r + 2, 7); ++q) front |= Bitboard{0xFF} << (8 * q);
    int missing = 0;
    for (int x = std::max(f - 1, 0); x <= std::min(f + 1, 7); ++x)
        if (!(own & front & (FILE_A_BB << x))) ++missing;
    return std::min(missing, 2);
}

// The king's state from `view`'s side (pawn_features.h's sibling idea; the
// author, 2026-10-05): location x 3 + shelter, location by the king's own
// square, symmetric left-right: files a-b|g-h on its first two ranks 0
// (castled short), c|f 1 (castled long), d|e 2 (centred), further up 3
// (advanced); 4 while the side keeps a castling right (either: they swap
// under mirroring), the king still at home (ROADMAP, Try 5, K2). 15 states.
int king_location(const Position& pos, int view) {
    const Bitboard kb = pos.pieces(view == 0 ? WK : BK);
    const int k = own_square(static_cast<Color>(view), kb ? std::countr_zero(kb) : 0);
    const int edge = std::min(k & 7, 7 - (k & 7));
    const int rights = view == 0 ? Position::WK_CASTLE | Position::WQ_CASTLE : Position::BK_CASTLE | Position::BQ_CASTLE;
    return (pos.castling_rights() & rights) ? 4 : (k >> 3) >= 2 ? 3 : edge <= 1 ? 0 : edge == 2 ? 1 : 2;
}

int king_state(const Position& pos, int view) { return king_location(pos, view) * 3 + shelter(pos, view); }

// The block a view's values are built in, for nets that choose it by the
// king's state or bare location (0 otherwise: the layout's by square).
int king_square(const Position& pos, int view);

int view_block(const Position& pos, int view) {
    if (net.queens) return (pos.pieces(WQ) | pos.pieces(BQ)) != 0;  // the same for both views
    if (net.king_pair) {  // the enemy king's region from this view (the trainer's kings.rs region())
        const Color v = static_cast<Color>(view);
        const int own = own_square(v, king_square(pos, view)), enemy = own_square(v, king_square(pos, 1 - view));
        const int e = enemy ^ ((own & 7) > 3 ? 7 : 0);
        return (e >> 3) < 6 ? 3 : (e & 7) <= 2 ? 0 : (e & 7) <= 4 ? 1 : 2;
    }
    return net.king_state ? net.state_block[static_cast<std::size_t>(king_state(pos, view))]
                          : net.king_location ? king_location(pos, view) : 0;
}

// The feature of `p` on `square` from `view`'s side.
std::size_t feature(Color view, ViewKey key, Piece p, int square) {
    const int colour = p < BP ? 0 : 1;
    const int sq = own_square(view, square) ^ key.flip;
    return static_cast<std::size_t>(key.base + 384 * (colour != static_cast<int>(view)) +
                                    64 * type_of(p) + sq);
}

#ifdef FUNCOMP_RELPROFILE
// Research (test 277; the author's hotlist): the first layer's table copied to 2 MB pages (FUNCOMP_HUGEPAGES=1) and/or
// the extra inputs' columns reordered by how often a search changed them, the most-changed first (FUNCOMP_HOTLIST=<a
// count a line, test 276's dump>); the same values, so the same sums. Set at load (research_layout()).
struct ResearchLayout {
    const std::int16_t* l0 = nullptr;     // the whole table, on the copy
    const std::int16_t* extra = nullptr;  // the extra inputs' columns in the hot order
    std::vector<std::uint32_t> slot;      // an extra input's place in it
};
ResearchLayout research_l0;
#endif
const std::int16_t* column(std::size_t f) {
#ifdef FUNCOMP_RELPROFILE
    if (research_l0.extra && f >= net.extra_base)
        return research_l0.extra + static_cast<std::size_t>(research_l0.slot[f - net.extra_base]) * static_cast<std::size_t>(net.hidden);
    if (research_l0.l0) return research_l0.l0 + f * static_cast<std::size_t>(net.hidden);
#endif
    return net.l0 + f * static_cast<std::size_t>(net.hidden);
}

// The whole file mapped read-only, or nothing if it can't be or is shorter
// than `need` bytes. The mapping lasts as long as the pointer; on Windows the
// file stays open with it, refusing writers meanwhile.
std::shared_ptr<void> map_file(const std::string& path, std::size_t need) {
#if defined(_WIN32)
    const HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return nullptr;
    LARGE_INTEGER size;
    const HANDLE map = GetFileSizeEx(file, &size) && static_cast<std::uint64_t>(size.QuadPart) >= need
                           ? CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr)
                           : nullptr;
    void* p = map ? MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!p) {
        if (map) CloseHandle(map);
        CloseHandle(file);
        return nullptr;
    }
    return std::shared_ptr<void>(p, [file, map](void* q) {
        UnmapViewOfFile(q);
        CloseHandle(map);
        CloseHandle(file);
    });
#elif defined(__unix__) || defined(__APPLE__)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st;
    const bool fits = ::fstat(fd, &st) == 0 && static_cast<std::uint64_t>(st.st_size) >= need;
    const std::size_t size = fits ? static_cast<std::size_t>(st.st_size) : 0;
    void* p = fits ? ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    ::close(fd);
    if (p == MAP_FAILED) return nullptr;
    return std::shared_ptr<void>(p, [size](void* q) { ::munmap(q, size); });
#else
    (void)path;
    (void)need;
    return nullptr;
#endif
}

// A sum over the first layer that any changed value changes, eight bytes at
// a time (a pass over 1.5 MB: about a tenth of a millisecond).
std::uint64_t first_layer_sum(const std::int16_t* p, std::size_t count) {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(p);
    const std::size_t n = count * sizeof(std::int16_t);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t x;
        std::memcpy(&x, bytes + i, 8);
        h = (h ^ x) * 0x100000001B3ULL;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ bytes[i]) * 0x100000001B3ULL;
    return h;
}

// A view's active extra inputs, as offsets into their block, ascending
// (the pair families' block first).
// Family R's direct relations on the board (sqfeat::relation_pairs()), found once a position: an evaluation asks
// for each view's inputs, which differ only in their numbering. Kept by the pieces' bitboards, which the relations
// are a function of, and the network's bits; a thread's own.
// `bits`: the families wanted (the hybrid path's lists with the recorder want them without the direct relations).
const sqfeat::RelationPairs* relation_pairs_of(const Position& pos, unsigned bits = net.relations) {
    struct Kept {
        std::array<Bitboard, 12> pieces{};
        unsigned bits = 0;  // 0: nothing kept (a net with family R has a bit set)
        unsigned off = 0;   // sqfeat::family_off when found
        unsigned gen = 0;   // sqfeat::cells_generation (the kept cells) when found
        sqfeat::RelationPairs pairs;
    };
    static thread_local Kept kept;
    bool same = kept.bits == bits && kept.off == sqfeat::family_off && kept.gen == sqfeat::cells_generation;
    for (int p = WP; p <= BK; ++p) same &= kept.pieces[static_cast<std::size_t>(p)] == pos.pieces(static_cast<Piece>(p));
    if (!same) {
        for (int p = WP; p <= BK; ++p) kept.pieces[static_cast<std::size_t>(p)] = pos.pieces(static_cast<Piece>(p));
        kept.bits = bits;
        kept.off = sqfeat::family_off;
        kept.gen = sqfeat::cells_generation;
        sqfeat::relation_pairs(pos, bits, kept.pairs);
    }
    return &kept.pairs;
}

// Family R's direct relations kept as the board's list (ExtraLists::rel) instead of as inputs in the lists: without
// the extras, the pawn contacts, two or more en prise, the available tactics or the passers' geometry (with them the block is all or nothing by its count in a view, which the lists keep
// exact). The families RelationFamilyDrop turns off count as absent (sqfeat::family_off): with all seven off, a net
// with them runs here, their inputs left out as dropped.
bool relations_by_board() {
    return net.relations && !(net.relations & sqfeat::RELATION_DROPPABLE & ~sqfeat::family_off);
}

// The hybrid path (the author, 11-30: family R's speed, step 1): the direct relations (threats, support) kept by the
// board's list (and the recorder) whatever other families the net has; only those go through the lists (relations()
// with skip_direct). Without it (RelationHybrid false: the research tools' lists, the reference it is checked
// against) a net with any other family has every input in the lists. The same values either way: a view whose whole
// count passes RELATION_MAX has an empty block (ExtraLists::rel_void; evaluate() takes the direct relations out).
bool direct_by_board() {
    return (net.relations & (sqfeat::RelThreats | sqfeat::RelSupport)) && (relation_hybrid || relations_by_board());
}

// The change recorder (params::relation_recorder): a move's relation changes found from the move and applied in its
// pass (update_views()), so the values of a view that isn't rebuilt always include their position's relations and
// evaluate() has nothing to catch up on for them; the lists in ExtraLists::rel are then unused.
}  // namespace
bool relations_recorded() { return direct_by_board() && params::relation_recorder; }
namespace {

// Where family R's block begins among the extra inputs (extra_inputs()' order: the pair families, the square
// families, the piece states).
std::size_t relation_base() {
    return static_cast<std::size_t>(pairfeat::block_size(net.pair_families)) +
           (net.square_families ? static_cast<std::size_t>(sqfeat::block_size(net.square_families)) : 0) +
           (net.piece_states ? static_cast<std::size_t>(sqfeat::PIECE_STATE_FEATURES) : 0);
}

// relr-cells (research only): each cell's columns at evaluate()'s catch-ups and at refreshes, both views, for family
// R in the extra lists (research::cell_catchups()); written at exit when FUNCOMP_CELL_COUNT is set.
struct CellCounts {
    std::array<std::uint64_t, sqfeat::RELATION_CELLS> catchups{}, refreshes{};
    ~CellCounts() {
        if (!std::getenv("FUNCOMP_CELL_COUNT")) return;
        for (int k = 0; k < sqfeat::RELATION_CELLS; ++k)
            std::fprintf(stderr, "cellcount %d %llu %llu\n", k, static_cast<unsigned long long>(catchups[static_cast<std::size_t>(k)]),
                         static_cast<unsigned long long>(refreshes[static_cast<std::size_t>(k)]));
    }
};
CellCounts cell_counts;

#ifdef FUNCOMP_RELPROFILE
// Research (test 276; the author's hotlist idea): evaluate()'s catch-up of the extra inputs in a real search, only in
// a -DFUNCOMP_RELPROFILE build: the cycles finding the lists (extra_inputs()) and applying the columns that changed,
// the columns a catch-up, and how concentrated the changes are over the inputs (the share the most-changed 1%, 5%, 10%
// of the touched inputs take, and their columns' bytes). Written to stderr at exit.
struct ColumnProfile {
    std::uint64_t calls = 0, find = 0, apply = 0, columns = 0;
    std::vector<std::uint32_t> touches;
    void touch(std::uint32_t i) {
        if (i >= touches.size()) touches.resize(i + 1024);
        ++touches[i];
        ++columns;
    }
    ~ColumnProfile() {
        if (!calls) return;
        if (const char* dump = std::getenv("FUNCOMP_COLDUMP")) {
            if (std::FILE* f = std::fopen(dump, "w")) {
                for (const std::uint32_t k : touches) std::fprintf(f, "%u\n", k);
                std::fclose(f);
            }
        }
        std::vector<std::uint32_t> t;
        for (const std::uint32_t k : touches)
            if (k) t.push_back(k);
        std::sort(t.rbegin(), t.rend());
        const double all = static_cast<double>(columns);
        std::fprintf(stderr, "colprofile catch-ups %llu: finding %.0f cycles each, applying %.0f (%.2f columns, %.0f cycles a column)\n",
                     static_cast<unsigned long long>(calls), static_cast<double>(find) / calls, static_cast<double>(apply) / calls,
                     all / calls, columns ? static_cast<double>(apply) / all : 0.0);
        std::fprintf(stderr, "colprofile inputs touched %zu of %zu\n", t.size(), touches.size());
        for (const double share : {0.01, 0.05, 0.10, 0.25}) {
            const std::size_t k = std::max<std::size_t>(1, static_cast<std::size_t>(share * static_cast<double>(t.size())));
            double sum = 0;
            for (std::size_t i = 0; i < k && i < t.size(); ++i) sum += t[i];
            std::fprintf(stderr, "colprofile the most-changed %.0f%% (%zu inputs, %.1f MB of columns): %.1f%% of the changes\n", 100 * share, k,
                         static_cast<double>(k) * net.hidden * 2 / 1e6, 100 * sum / all);
        }
    }
};
ColumnProfile column_profile;
#endif
// The extra input at offset `off` counted into `to` when it is one of family R's (rb, rs: its block).
inline void count_cell(std::array<std::uint64_t, sqfeat::RELATION_CELLS>& to, std::uint32_t off, std::size_t rb, std::size_t rs) {
    if (off < rb || off >= rb + rs) return;
    const int cell = sqfeat::relation_cell(static_cast<std::uint32_t>(off - rb), net.relations);
    if (cell >= 0) ++to[static_cast<std::size_t>(cell)];
}

// `lists`: for an accumulator's lists, which leave out what direct_by_board() keeps apart; `rel_void` then says
// whether family R's block is empty in this view (the hybrid path's all-or-nothing count).
int extra_inputs(const Position& pos, Color view, int flip, std::uint32_t* out, bool lists = false, bool* rel_void = nullptr) {
    if (rel_void) *rel_void = false;
    int n = net.pair_families ? pairfeat::inputs(pos, net.pair_families, view, flip, out) : 0;
    auto shift = static_cast<std::uint32_t>(pairfeat::block_size(net.pair_families));
    if (net.square_families) {
        const int m = sqfeat::inputs(pos, net.square_families, view, flip, out + n);
        for (int i = n; i < n + m; ++i) out[i] += shift;
        n += m;
        shift += static_cast<std::uint32_t>(sqfeat::block_size(net.square_families));
    }
    if (net.piece_states) {  // after the square families
        const int m = sqfeat::piece_states(pos, view, flip, out + n);
        for (int i = n; i < n + m; ++i) out[i] += shift;
        n += m;
        shift += static_cast<std::uint32_t>(sqfeat::PIECE_STATE_FEATURES);
    }
    if (net.relations) {  // family R, after the piece states
        constexpr unsigned direct = sqfeat::RelThreats | sqfeat::RelSupport;
        const int m = !lists || !direct_by_board()
                          ? sqfeat::relations(pos, net.relations, view, flip, out + n, relation_pairs_of(pos))
                      : relations_by_board()
                          ? 0
                          : sqfeat::relations(pos, net.relations, view, flip, out + n,
                                              relation_pairs_of(pos, relations_recorded() ? net.relations & ~direct : net.relations), true,
                                              rel_void);
        for (int i = n; i < n + m; ++i) out[i] += shift;
        n += m;
        shift += static_cast<std::uint32_t>(sqfeat::relation_size(net.relations));
    }
    if (net.attack_states) {  // family A, after family R
        const int m = sqfeat::attack_states(pos, net.attack_states, view, flip, out + n);
        for (int i = n; i < n + m; ++i) out[i] += shift;
        n += m;
    }
    return n;
}

void add_column(std::int16_t* a, std::size_t f, int sign) {
    const std::int16_t* w = column(f);
    for (int i = 0; i < net.hidden; ++i) a[i] = static_cast<std::int16_t>(a[i] + sign * w[i]);
}

// `a` less every column of `subs` plus every column of `adds`, in place, for the extra inputs (catch_up_extras(),
// refresh_view()): on AVX2 and NEON 128 values at a time held in registers, so each value is read and written once
// however many columns there are, then any values left one by one; so any width `h` (int16 sums wrap: the order of
// the additions doesn't change the result). Elsewhere a pass a column.
void apply_extra_columns(std::int16_t* a, const std::int16_t* const* subs, int n_sub, const std::int16_t* const* adds,
                         int n_add, int h) {
    int i = 0;
#if defined(__AVX2__)
    constexpr int REGS = 8, LANES = 16;
    const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    for (; i + REGS * LANES <= h; i += REGS * LANES) {
        __m256i x[REGS];
        for (int r = 0; r < REGS; ++r) x[r] = load(a + i + r * LANES);
        for (int k = 0; k < n_sub; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = _mm256_sub_epi16(x[r], load(subs[k] + i + r * LANES));
        for (int k = 0; k < n_add; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = _mm256_add_epi16(x[r], load(adds[k] + i + r * LANES));
        for (int r = 0; r < REGS; ++r) _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i + r * LANES), x[r]);
    }
#elif defined(FUNCOMP_NEON)
    constexpr int REGS = 16, LANES = 8;
    for (; i + REGS * LANES <= h; i += REGS * LANES) {
        int16x8_t x[REGS];
        for (int r = 0; r < REGS; ++r) x[r] = vld1q_s16(a + i + r * LANES);
        for (int k = 0; k < n_sub; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = vsubq_s16(x[r], vld1q_s16(subs[k] + i + r * LANES));
        for (int k = 0; k < n_add; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = vaddq_s16(x[r], vld1q_s16(adds[k] + i + r * LANES));
        for (int r = 0; r < REGS; ++r) vst1q_s16(a + i + r * LANES, x[r]);
    }
#else
    for (int k = 0; k < n_sub; ++k)
        for (int j = 0; j < h; ++j) a[j] = static_cast<std::int16_t>(a[j] - subs[k][j]);
    for (int k = 0; k < n_add; ++k)
        for (int j = 0; j < h; ++j) a[j] = static_cast<std::int16_t>(a[j] + adds[k][j]);
    i = h;
#endif
    for (; i < h; ++i) {
        int s = a[i];
        for (int k = 0; k < n_sub; ++k) s -= subs[k][i];
        for (int k = 0; k < n_add; ++k) s += adds[k][i];
        a[i] = static_cast<std::int16_t>(s);
    }
}
// `in` less every column of `subs` plus every column of `adds`, written to `out` (another buffer): a move's piece
// columns and the change recorder's relation columns in one pass, as apply_extra_columns() any width.
void apply_columns_to(const std::int16_t* in, std::int16_t* out, const std::int16_t* const* subs, int n_sub,
                      const std::int16_t* const* adds, int n_add, int h) {
    int i = 0;
#if defined(__AVX2__)
    constexpr int REGS = 8, LANES = 16;
    const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    for (; i + REGS * LANES <= h; i += REGS * LANES) {
        __m256i x[REGS];
        for (int r = 0; r < REGS; ++r) x[r] = load(in + i + r * LANES);
        for (int k = 0; k < n_sub; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = _mm256_sub_epi16(x[r], load(subs[k] + i + r * LANES));
        for (int k = 0; k < n_add; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = _mm256_add_epi16(x[r], load(adds[k] + i + r * LANES));
        for (int r = 0; r < REGS; ++r) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + r * LANES), x[r]);
    }
#elif defined(FUNCOMP_NEON)
    constexpr int REGS = 16, LANES = 8;
    for (; i + REGS * LANES <= h; i += REGS * LANES) {
        int16x8_t x[REGS];
        for (int r = 0; r < REGS; ++r) x[r] = vld1q_s16(in + i + r * LANES);
        for (int k = 0; k < n_sub; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = vsubq_s16(x[r], vld1q_s16(subs[k] + i + r * LANES));
        for (int k = 0; k < n_add; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = vaddq_s16(x[r], vld1q_s16(adds[k] + i + r * LANES));
        for (int r = 0; r < REGS; ++r) vst1q_s16(out + i + r * LANES, x[r]);
    }
#endif
    for (; i < h; ++i) {
        int s = in[i];
        for (int k = 0; k < n_sub; ++k) s -= subs[k][i];
        for (int k = 0; k < n_add; ++k) s += adds[k][i];
        out[i] = static_cast<std::int16_t>(s);
    }
}
// Extra columns are gathered up to this many a side before a pass (a move changes a few; a rebuilt view adds all).
constexpr int EXTRA_BATCH = 32;

// Line control's slice (bit 25): a view's `lc` values from neuron `ls`, less
// the columns of the line inputs `subs`, plus those of `adds`, 32 values at a
// time held in registers (`lc` is a multiple of 32), each read and written
// once however many lines changed.
// (Family E's slice, bit 28, the same way: apply_empty_columns.)
void apply_slice_columns(std::int16_t* v, const std::int16_t* w, std::size_t lc, const std::uint32_t* subs, int n_sub,
                         const std::uint32_t* adds, int n_add) {
    for (std::size_t i = 0; i < lc; i += 32) {
#if defined(__AVX2__)
        const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
        __m256i x0 = load(v + i), x1 = load(v + i + 16);
        for (int k = 0; k < n_sub; ++k) {
            const std::int16_t* c = w + subs[k] * lc + i;
            x0 = _mm256_sub_epi16(x0, load(c));
            x1 = _mm256_sub_epi16(x1, load(c + 16));
        }
        for (int k = 0; k < n_add; ++k) {
            const std::int16_t* c = w + adds[k] * lc + i;
            x0 = _mm256_add_epi16(x0, load(c));
            x1 = _mm256_add_epi16(x1, load(c + 16));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(v + i), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(v + i + 16), x1);
#elif defined(FUNCOMP_NEON)
        int16x8_t x[4];
        for (std::size_t r = 0; r < 4; ++r) x[r] = vld1q_s16(v + i + 8 * r);
        for (int k = 0; k < n_sub; ++k)
            for (std::size_t r = 0; r < 4; ++r) x[r] = vsubq_s16(x[r], vld1q_s16(w + subs[k] * lc + i + 8 * r));
        for (int k = 0; k < n_add; ++k)
            for (std::size_t r = 0; r < 4; ++r) x[r] = vaddq_s16(x[r], vld1q_s16(w + adds[k] * lc + i + 8 * r));
        for (std::size_t r = 0; r < 4; ++r) vst1q_s16(v + i + 8 * r, x[r]);
#else
        for (std::size_t j = i; j < i + 32; ++j) {
            int x = v[j];
            for (int k = 0; k < n_sub; ++k) x -= w[subs[k] * lc + j];
            for (int k = 0; k < n_add; ++k) x += w[adds[k] * lc + j];
            v[j] = static_cast<std::int16_t>(x);
        }
#endif
    }
}

void apply_line_columns(std::int16_t* a, const std::uint32_t* subs, int n_sub, const std::uint32_t* adds, int n_add) {
    apply_slice_columns(a + net.ls + net.es, net.lcw.data(), static_cast<std::size_t>(net.lc), subs, n_sub, adds, n_add);
}

// Family E's slice (bit 28): a view's `es` values from neuron `ls`, likewise.
void apply_empty_columns(std::int16_t* a, const std::uint32_t* subs, int n_sub, const std::uint32_t* adds, int n_add) {
    apply_slice_columns(a + net.ls, net.esw.data(), static_cast<std::size_t>(net.es), subs, n_sub, adds, n_add);
}

int king_square(const Position& pos, int view) {
    const Bitboard k = pos.pieces(view == 0 ? WK : BK);
    return k ? std::countr_zero(k) : 0;
}

#if defined(__AVX2__) || defined(FUNCOMP_NEON)
// from less every column of `subs` plus every column of `adds`, written to
// both `from` and `to`: 128 values at a time held in registers, so each value
// is read and written once however many columns there are (int16 sums wrap,
// so the order of the additions doesn't change the result).
void apply_columns(std::int16_t* from, std::int16_t* to, const std::int16_t* const* subs, int n_sub,
                   const std::int16_t* const* adds, int n_add, int h) {
    int i = 0;
#if defined(__AVX2__)
    constexpr int REGS = 8, LANES = 16;
    const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    const auto store = [](std::int16_t* p, __m256i x) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), x); };
    for (; i + REGS * LANES <= h; i += REGS * LANES) {
        __m256i x[REGS];
        for (int r = 0; r < REGS; ++r) x[r] = load(from + i + r * LANES);
        for (int k = 0; k < n_sub; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = _mm256_sub_epi16(x[r], load(subs[k] + i + r * LANES));
        for (int k = 0; k < n_add; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = _mm256_add_epi16(x[r], load(adds[k] + i + r * LANES));
        for (int r = 0; r < REGS; ++r) {
            store(from + i + r * LANES, x[r]);
            store(to + i + r * LANES, x[r]);
        }
    }
#else
    constexpr int REGS = 16, LANES = 8;  // half of NEON's 32 registers
    for (; i + REGS * LANES <= h; i += REGS * LANES) {
        int16x8_t x[REGS];
        for (int r = 0; r < REGS; ++r) x[r] = vld1q_s16(from + i + r * LANES);
        for (int k = 0; k < n_sub; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = vsubq_s16(x[r], vld1q_s16(subs[k] + i + r * LANES));
        for (int k = 0; k < n_add; ++k)
            for (int r = 0; r < REGS; ++r) x[r] = vaddq_s16(x[r], vld1q_s16(adds[k] + i + r * LANES));
        for (int r = 0; r < REGS; ++r) {
            vst1q_s16(from + i + r * LANES, x[r]);
            vst1q_s16(to + i + r * LANES, x[r]);
        }
    }
#endif
    for (; i < h; ++i) {
        int s = from[i];
        for (int k = 0; k < n_sub; ++k) s -= subs[k][i];
        for (int k = 0; k < n_add; ++k) s += adds[k][i];
        from[i] = to[i] = static_cast<std::int16_t>(s);
    }
}
#endif

int material_columns(std::uint64_t signature, int view, std::uint32_t* out);
void material_changes(std::uint64_t was, std::uint64_t is, int view, const std::int16_t** subs, int& n_sub,
                      const std::int16_t** adds, int& n_add);
constexpr std::uint64_t NO_MATERIAL = ~std::uint64_t{0};

void refresh_view(const Position& pos, Accumulator& acc, int view, RefreshCache* cache = nullptr) {
    const int h = net.hidden;
    const Color v = static_cast<Color>(view);
    const auto c = static_cast<std::size_t>(view);
    acc.king[c] = static_cast<std::int8_t>(king_square(pos, view));
    acc.stale[c] = false;
    acc.bucket[c] = static_cast<std::int8_t>(view_block(pos, view));
    acc.recheck[c] = false;
    const ViewKey key = view_key(v, acc.king[c], acc.bucket[c]);
    std::int16_t* a = acc.v[c].data();
    if (cache && !cache->entries.empty()) {
        // From the block's cached values: out with the pieces that left,
        // in with those that arrived since it was last built.
        const auto block = static_cast<std::size_t>(key.base / INPUTS);
        RefreshCache::Entry& e =
            cache->entries[(c * static_cast<std::size_t>(net.king_buckets) + block) * 2 + (key.flip ? 1 : 0)];
        std::int16_t* ev = e.v.data();
#if defined(__AVX2__) || defined(FUNCOMP_NEON)
        // Every such column first (a square holds one piece, so at most 64
        // each way), then one pass over the values (the speed walk, B).
        const std::int16_t* subs[64 + MATERIAL_COUNT_INPUTS];
        const std::int16_t* adds[64 + MATERIAL_COUNT_INPUTS];
        int n_sub = 0, n_add = 0;
        for (int p = WP; p <= BK; ++p) {
            const Bitboard now = pos.pieces(static_cast<Piece>(p)), was = e.pieces[static_cast<std::size_t>(p)];
            for (Bitboard b = was & ~now; b; b &= b - 1)
                subs[n_sub++] = column(feature(v, key, static_cast<Piece>(p), std::countr_zero(b)));
            for (Bitboard b = now & ~was; b; b &= b - 1)
                adds[n_add++] = column(feature(v, key, static_cast<Piece>(p), std::countr_zero(b)));
            e.pieces[static_cast<std::size_t>(p)] = now;
        }
        if (net.material_inputs && e.material != acc.material_signature) {  // the entry's counts to the position's
            material_changes(e.material, acc.material_signature, view, subs, n_sub, adds, n_add);
            e.material = acc.material_signature;
        }
        apply_columns(ev, a, subs, n_sub, adds, n_add, h);
#else
        for (int p = WP; p <= BK; ++p) {
            const Bitboard now = pos.pieces(static_cast<Piece>(p)), was = e.pieces[static_cast<std::size_t>(p)];
            for (Bitboard b = was & ~now; b; b &= b - 1) {
                const std::int16_t* w = column(feature(v, key, static_cast<Piece>(p), std::countr_zero(b)));
                for (int i = 0; i < h; ++i) ev[i] = static_cast<std::int16_t>(ev[i] - w[i]);
            }
            for (Bitboard b = now & ~was; b; b &= b - 1) {
                const std::int16_t* w = column(feature(v, key, static_cast<Piece>(p), std::countr_zero(b)));
                for (int i = 0; i < h; ++i) ev[i] = static_cast<std::int16_t>(ev[i] + w[i]);
            }
            e.pieces[static_cast<std::size_t>(p)] = now;
        }
        if (net.material_inputs && e.material != acc.material_signature) {
            const std::int16_t* subs[MATERIAL_COUNT_INPUTS];
            const std::int16_t* adds[MATERIAL_COUNT_INPUTS];
            int n_sub = 0, n_add = 0;
            material_changes(e.material, acc.material_signature, view, subs, n_sub, adds, n_add);
            for (int k = 0; k < n_sub; ++k)
                for (int i = 0; i < h; ++i) ev[i] = static_cast<std::int16_t>(ev[i] - subs[k][i]);
            for (int k = 0; k < n_add; ++k)
                for (int i = 0; i < h; ++i) ev[i] = static_cast<std::int16_t>(ev[i] + adds[k][i]);
            e.material = acc.material_signature;
        }
        std::copy(ev, ev + h, a);
#endif
    } else {
        std::copy(net.l0b.begin(), net.l0b.end(), a);
        for (int p = WP; p <= BK; ++p)
            for (Bitboard b = pos.pieces(static_cast<Piece>(p)); b; b &= b - 1) {
                const std::int16_t* w = column(feature(v, key, static_cast<Piece>(p), std::countr_zero(b)));
                for (int i = 0; i < h; ++i) a[i] = static_cast<std::int16_t>(a[i] + w[i]);
            }
        if (net.material_inputs) {  // the material counts (acc.material_signature, as the caller has set)
            std::uint32_t m[MATERIAL_COUNT_INPUTS];
            const int k = material_columns(acc.material_signature, view, m);
            for (int i = 0; i < k; ++i) add_column(a, m[i], 1);
        }
    }
    if (acc.extras) {
        ExtraLists& x = *acc.extras;
        x.n[c] = static_cast<std::uint16_t>(extra_inputs(pos, v, key.flip, x.v[c].data(), true, &x.rel_void[c]));
        if (net.relations && !direct_by_board()) {  // relr-cells: every input's column added here
            const std::size_t rb = relation_base(), rs = static_cast<std::size_t>(sqfeat::relation_size(net.relations));
            for (int k = 0; k < x.n[c]; ++k) count_cell(cell_counts.refreshes, x.v[c][static_cast<std::size_t>(k)], rb, rs);
        }
        const std::int16_t* adds[EXTRA_BATCH];
        for (int i = 0; i < x.n[c]; i += EXTRA_BATCH) {
            const int k = std::min<int>(EXTRA_BATCH, x.n[c] - i);
            for (int j = 0; j < k; ++j) adds[j] = column(net.extra_base + x.v[c][static_cast<std::size_t>(i + j)]);
            apply_extra_columns(a, nullptr, 0, adds, k, h);
        }
        if (direct_by_board()) {  // family R's direct relations: the board's list kept, every one's column added
            const sqfeat::RelationPairs& now = *relation_pairs_of(pos);
            if (!relations_recorded()) {  // the list the values include, for catch_up_extras()' walk
                sqfeat::RelationList& kept = x.rel[c];
                kept.n = now.n;
                std::copy_n(now.v.begin(), now.n, kept.v.begin());
            }
            const std::size_t base = net.extra_base + relation_base();
            int k = 0;
            for (int i = 0; i < now.n; ++i) {
                const std::uint32_t pair = now.v[static_cast<std::size_t>(i)];
                if (sqfeat::direct_dropped(pair, net.relations)) continue;  // RelationDrop's cells, as in the lists
                adds[k++] = column(base + sqfeat::relation_input(pair, net.relations, v, key.flip));
                if (k == EXTRA_BATCH) apply_extra_columns(a, nullptr, 0, adds, k, h), k = 0;
            }
            if (k) apply_extra_columns(a, nullptr, 0, adds, k, h);
        }
    }
    if (net.lc) {  // line control's slice: every line's column, from the lines the caller has recorded (acc.lines)
        std::uint32_t lines[pairfeat::MAX_LINE_INPUTS];
        const int k = pairfeat::line_inputs(acc.lines, v, key.flip, lines);
        apply_line_columns(a, nullptr, 0, lines, k);
    }
    if (net.es) {  // family E's slice: every input's column, from the sets the caller has recorded (acc.empty)
        std::uint32_t e[sqfeat::EMPTY_CONTROL_MAX];
        const int k = sqfeat::empty_control_inputs(acc.empty, v, key.flip, e);
        apply_empty_columns(a, nullptr, 0, e, k);
    }
}

std::vector<std::int16_t> little_endian_int16(const std::string& bytes, std::size_t from, std::size_t n) {
    std::vector<std::int16_t> v(n);
    for (std::size_t i = 0; i < n; ++i)
        v[i] = static_cast<std::int16_t>(static_cast<unsigned char>(bytes[from + 2 * i]) |
                                         static_cast<unsigned char>(bytes[from + 2 * i + 1]) << 8);
    return v;
}

// A view's active pawn-only inputs (the predicates, the pawn-control map,
// passed-pawn quality's pawn-only part), as input indices.
constexpr int MAX_PAWN_INPUTS = pawnfeat::MAX_ACTIVE + pawnfeat::SPAN_FEATURES + pawnfeat::PASSER_MAX;
int pawn_inputs(const Position& pos, int view, int flip, std::uint32_t* out) {
    int n = 0;
    const Color v = static_cast<Color>(view);
    std::size_t base = static_cast<std::size_t>(INPUTS * net.king_buckets);
    if (net.pawns) {
        std::uint16_t f[pawnfeat::MAX_ACTIVE];
        const int k = pawnfeat::features(pos.pieces(WP), pos.pieces(BP), f);
        for (int i = 0; i < k; ++i) {
            const int predicate = f[i] / 128, colour = (f[i] / 64) % 2, sq = f[i] % 64;
            out[n++] = static_cast<std::uint32_t>(base + static_cast<std::size_t>(
                                                             (predicate * 2 + (colour != view)) * 64 + (own_square(v, sq) ^ flip)));
        }
        base += pawnfeat::FEATURES;
    }
    if (net.pawn_spans) {
        const Bitboard all = pos.pieces(WP) | pos.pieces(BP);
        for (int c = 0; c < 2; ++c) {
            const Color side = static_cast<Color>(c);
            for (Bitboard b = pawnfeat::pawn_span(pos.pieces(c == 0 ? WP : BP), all, side); b; b &= b - 1)
                out[n++] = static_cast<std::uint32_t>(base + static_cast<std::size_t>((c != view) * 64 +
                                                                                       (own_square(v, std::countr_zero(b)) ^ flip)));
        }
        base += pawnfeat::SPAN_FEATURES;
    }
    if (net.passers) {
        std::uint16_t f[pawnfeat::PASSER_MAX];
        const int k = pawnfeat::passer_features(pos.pieces(WP), pos.pieces(BP), f);
        for (int i = 0; i < k; ++i) {
            const int label = f[i] / 128, colour = (f[i] / 64) % 2, sq = f[i] % 64;
            out[n++] = static_cast<std::uint32_t>(base + static_cast<std::size_t>(
                                                             (label * 2 + (colour != view)) * 64 + (own_square(v, sq) ^ flip)));
        }
    }
    return n;
}

// Both views' share of the first layer from the pawn-only inputs, by pawn key
// and both views' mirroring: White's view first, then Black's at
// pawn_stride(), `hidden` values each. From the search thread's cache
// (RefreshCache; until 10-31 a thread_local table of one view an entry, 3 KB
// whatever the width), one key for both views, filled on a miss in one pass
// over each view's values; without a cache, computed each time.
constexpr std::size_t PAWN_ENTRIES = 2048;  // pawn structures, as many as the one-view slots before 10-31 held (4096: 2.4% faster than 1024 in bench, more no better, 2026-10-18)
std::size_t pawn_stride() {  // whole lines a view; a pawn slice's width
    return net.ps ? static_cast<std::size_t>(net.ps) : (static_cast<std::size_t>(net.hidden) + 31) / 32 * 32;
}
// The pawn slice's active inputs (bit 30) for a view: the predicates as the full-width inputs number them,
// from 0 (rows of psw).
// The pawn predicates' features (pawnfeat::features(), colour 0 White) as a view's inputs from `base`: the same list
// for both views, mapped twice, so a share computes the predicates once (11-08).
int predicate_inputs(const std::uint16_t* f, int k, std::size_t base, int view, int flip, std::uint32_t* out) {
    const Color v = static_cast<Color>(view);
    for (int i = 0; i < k; ++i) {
        const int predicate = f[i] / 128, colour = (f[i] / 64) % 2, sq = f[i] % 64;
        out[i] = static_cast<std::uint32_t>(base + static_cast<std::size_t>(
                                                       (predicate * 2 + (colour != view)) * 64 + (own_square(v, sq) ^ flip)));
    }
    return k;
}
int pawn_slice_inputs(const Position& pos, int view, int flip, std::uint32_t* out) {
    std::uint16_t f[pawnfeat::MAX_ACTIVE];
    const int k = pawnfeat::features(pos.pieces(WP), pos.pieces(BP), f);
    const Color v = static_cast<Color>(view);
    for (int i = 0; i < k; ++i) {
        const int predicate = f[i] / 128, colour = (f[i] / 64) % 2, sq = f[i] % 64;
        out[i] = static_cast<std::uint32_t>((predicate * 2 + (colour != view)) * 64 + (own_square(v, sq) ^ flip));
    }
    return k;
}
const std::int16_t* pawn_shares(const Position& pos, const std::array<int, 2>& flips, RefreshCache* cache) {
    const std::size_t stride = pawn_stride();
    std::int16_t* out;
    if (cache && !cache->pawn_keys.empty()) {
        const std::uint64_t key = pos.pawn_key() ^ (0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(1 + (flips[0] ? 1 : 0) + (flips[1] ? 2 : 0)));
        const auto slot = static_cast<std::size_t>((key * 0xD6E8FEB86659FD93ULL) >> 53);  // PAWN_ENTRIES = 2048
        out = &cache->pawn_values[slot * 2 * stride];
        if (cache->pawn_keys[slot] == key) return out;
        cache->pawn_keys[slot] = key;
    } else {
        thread_local LineVector<std::int16_t> spare;  // nnue::evaluate(pos) (tests and data tools): no cache
        spare.resize(2 * stride);
        out = spare.data();
    }
    // The predicates found once for both views (only the pawn-only inputs besides them, the control map and
    // passed-pawn quality's pawn-only part, go through pawn_inputs() for each view).
    std::uint16_t f[pawnfeat::MAX_ACTIVE];
    const bool predicates_only = !net.pawn_spans && !net.passers;
    const int k = net.ps || (net.pawns && predicates_only) ? pawnfeat::features(pos.pieces(WP), pos.pieces(BP), f) : 0;
    if (net.ps) {  // the pawn slice: `ps` values a view, from its own columns
        const auto ps = static_cast<std::size_t>(net.ps);
        for (int view = 0; view < 2; ++view) {
            std::int16_t* v = out + static_cast<std::size_t>(view) * stride;
            std::fill(v, v + ps, std::int16_t{0});
            std::uint32_t inputs[pawnfeat::MAX_ACTIVE];
            const int n = predicate_inputs(f, k, 0, view, flips[static_cast<std::size_t>(view)], inputs);
            apply_slice_columns(v, net.psw.data(), ps, nullptr, 0, inputs, n);
        }
        return out;
    }
    const int h = net.hidden;
    for (int view = 0; view < 2; ++view) {
        std::int16_t* v = out + static_cast<std::size_t>(view) * stride;
        std::fill(v, v + h, std::int16_t{0});
        std::uint32_t inputs[MAX_PAWN_INPUTS];
        const int n = net.pawns && predicates_only
                          ? predicate_inputs(f, k, static_cast<std::size_t>(INPUTS * net.king_buckets), view,
                                             flips[static_cast<std::size_t>(view)], inputs)
                          : pawn_inputs(pos, view, flips[static_cast<std::size_t>(view)], inputs);
#if defined(__AVX2__) || defined(FUNCOMP_NEON)
        const std::int16_t* adds[MAX_PAWN_INPUTS];
        for (int i = 0; i < n; ++i) adds[i] = column(inputs[i]);
        apply_columns(v, v, nullptr, 0, adds, n, h);
#else
        for (int i = 0; i < n; ++i) {
            const std::int16_t* w = column(inputs[i]);
            for (int k = 0; k < h; ++k) v[k] = static_cast<std::int16_t>(v[k] + w[k]);
        }
#endif
    }
    return out;
}

// The endgame type for the output (feature set bit 16; ROADMAP, Try 5, G):
// 0 no pawns, 1 pawns only (besides the kings), 2 opposite-coloured
// bishops only (one each, with pawns); -1 none of these.
int endgame_type(const Position& pos) {
    const Bitboard pawns = pos.pieces(WP) | pos.pieces(BP);
    if (!pawns) return 0;
    const Bitboard pieces = pos.occupied() & ~pawns & ~(pos.pieces(WK) | pos.pieces(BK));
    if (!pieces) return 1;
    const Bitboard wb = pos.pieces(WB), bb = pos.pieces(BB);
    constexpr Bitboard LIGHT = 0x55AA55AA55AA55AAULL;
    if (pieces == (wb | bb) && std::popcount(wb) == 1 && std::popcount(bb) == 1 &&
        ((wb & LIGHT) != 0) != ((bb & LIGHT) != 0))
        return 2;
    return -1;
}

// The material network's inputs (tools/trainer/src/material.rs, which
// these follow exactly): each side's counts of pawns, knights, bishops,
// rooks and queens, each capped (the last count standing for more), and the
// opposite-bishops flag (one bishop each, on squares of different colours).
constexpr std::array<int, 5> MATERIAL_CAPS{8, 3, 3, 3, 2};
constexpr std::array<int, 5> MATERIAL_OFFSETS{0, 9, 13, 17, 21};
constexpr int MATERIAL_SIDE = 24;
struct MaterialCounts {
    std::array<std::array<int, 5>, 2> n;  // [White, Black][pawn..queen], capped
    bool opposite_bishops;
};

// A position's material as a number the accumulators keep up move by move:
// 4 bits a count, White's in bits 0-23 and Black's in 24-47, each side's
// pawns, knights, bishops on light squares, bishops on dark squares, rooks,
// queens. A piece of type `t` (pawn to queen) on `square` adds
// material_unit(); kings add nothing.
constexpr Bitboard LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;
std::uint64_t material_unit(Piece p, int square) {
    const int c = p < BP ? 0 : 1, t = p - c * 6;
    if (t > 4) return 0;
    const int field = t < 2 ? t : t == 2 ? 2 + static_cast<int>(((LIGHT_SQUARES >> square) & 1) == 0) : t + 1;
    return std::uint64_t{1} << (c * 24 + field * 4);
}

std::uint64_t material_signature(const Position& pos) {
    std::uint64_t s = 0;
    for (int p = WP; p <= BK; ++p)
        for (Bitboard b = pos.pieces(static_cast<Piece>(p)); b; b &= b - 1)
            s += material_unit(static_cast<Piece>(p), std::countr_zero(b));
    return s;
}

MaterialCounts material_counts(std::uint64_t s) {
    MaterialCounts m{};
    std::array<int, 2> light{}, bishops{};
    for (std::size_t c = 0; c < 2; ++c) {
        const auto field = [&](int f) { return static_cast<int>((s >> (c * 24 + static_cast<std::size_t>(f) * 4)) & 15); };
        light[c] = field(2);
        bishops[c] = field(2) + field(3);
        const std::array<int, 5> n{field(0), field(1), bishops[c], field(4), field(5)};
        for (std::size_t t = 0; t < 5; ++t) m.n[c][t] = std::min(n[t], MATERIAL_CAPS[t]);
    }
    m.opposite_bishops = bishops[0] == 1 && bishops[1] == 1 && light[0] != light[1];
    return m;
}

// One view's active inputs, `us` the view's side (0 White), in the trainer's order.
int material_features(const MaterialCounts& m, int us, int* out) {
    int k = 0;
    for (int block = 0; block < 2; ++block) {
        const auto side = static_cast<std::size_t>(block == 0 ? us : 1 - us);
        for (std::size_t t = 0; t < 5; ++t) out[k++] = block * MATERIAL_SIDE + MATERIAL_OFFSETS[t] + m.n[side][t];
    }
    if (m.opposite_bishops) out[k++] = 2 * MATERIAL_SIDE;
    return k;
}

// Material counts as first-layer inputs (bit 29): a view's active inputs as
// first-layer input indices, from a material signature (view 0 White).
// Each type's first thermometer input in a side's block (at least 1, at
// least 2, ... to its cap), the block's size, and the flag after both.
constexpr std::array<int, 5> COUNT_OFFSETS{0, 8, 11, 14, 17};
constexpr int COUNT_SIDE = 19;
constexpr int COUNT_ACTIVE = 2 * COUNT_SIDE + 1;
static_assert(COUNT_ACTIVE == MATERIAL_COUNT_INPUTS);
int material_columns(std::uint64_t signature, int view, std::uint32_t* out) {
    const MaterialCounts m = material_counts(signature);
    int k = 0;
    for (int block = 0; block < 2; ++block) {
        const auto side = static_cast<std::size_t>(block == 0 ? view : 1 - view);
        for (std::size_t t = 0; t < 5; ++t)
            for (int j = 0; j < m.n[side][t]; ++j)
                out[k++] = static_cast<std::uint32_t>(net.material_base +
                                                      static_cast<std::size_t>(block * COUNT_SIDE + COUNT_OFFSETS[t] + j));
    }
    if (m.opposite_bishops) out[k++] = static_cast<std::uint32_t>(net.material_base + 2 * COUNT_SIDE);
    return k;
}

// The count inputs to take out and put in for a view going from material
// `was` (NO_MATERIAL: none in the values yet) to `is`, appended to the
// columns of a pass: a count going from o to n (capped) takes out the
// thermometer inputs n + 1 to o, or puts in o + 1 to n, then the
// opposite-bishops flag. Read from the signatures' fields that differ (a
// capture changes one, a promotion two), not from both whole sets.
void material_changes(std::uint64_t was, std::uint64_t is, int view, const std::int16_t** subs, int& n_sub,
                      const std::int16_t** adds, int& n_add) {
    if (was == NO_MATERIAL) {
        std::uint32_t now[COUNT_ACTIVE];
        const int n = material_columns(is, view, now);
        for (int i = 0; i < n; ++i) adds[n_add++] = column(now[i]);
        return;
    }
    const std::uint64_t d = was ^ is;
    const auto field = [](std::uint64_t s, int c, int f) { return static_cast<int>((s >> (c * 24 + f * 4)) & 15); };
    constexpr std::array<int, 5> FIRST{0, 1, 2, 4, 5}, LAST{0, 1, 3, 4, 5};  // each type's fields (bishops: light, dark)
    for (int c = 0; c < 2; ++c) {
        if (!((d >> (c * 24)) & 0xFFFFFF)) continue;
        const std::size_t block = net.material_base + static_cast<std::size_t>(c == view ? 0 : COUNT_SIDE);
        for (std::size_t t = 0; t < 5; ++t) {
            int o = 0, n = 0;
            for (int f = FIRST[t]; f <= LAST[t]; ++f) o += field(was, c, f), n += field(is, c, f);
            o = std::min(o, MATERIAL_CAPS[t]);
            n = std::min(n, MATERIAL_CAPS[t]);
            for (int j = n; j < o; ++j) subs[n_sub++] = column(block + static_cast<std::size_t>(COUNT_OFFSETS[t] + j));
            for (int j = o; j < n; ++j) adds[n_add++] = column(block + static_cast<std::size_t>(COUNT_OFFSETS[t] + j));
        }
    }
    constexpr std::uint64_t BISHOPS = 0xFFull << 8 | 0xFFull << 32;  // both sides' bishop fields
    if (d & BISHOPS) {
        const auto opposite = [&](std::uint64_t s) {
            return field(s, 0, 2) + field(s, 0, 3) == 1 && field(s, 1, 2) + field(s, 1, 3) == 1 &&
                   field(s, 0, 2) != field(s, 1, 2);
        };
        const bool o = opposite(was), n = opposite(is);
        const std::size_t flag = net.material_base + static_cast<std::size_t>(2 * COUNT_SIDE);
        if (o && !n) subs[n_sub++] = column(flag);
        if (n && !o) adds[n_add++] = column(flag);
    }
}

// g for one view, without m2's bias (it is counted once, in M).
float material_g(const MaterialCounts& m, int us) {
    const auto m1 = static_cast<std::size_t>(net.m1), m2 = static_cast<std::size_t>(net.m2);
    const auto screlu = [](float x) {
        const float c = std::clamp(x, 0.0f, 1.0f);
        return c * c;
    };
    // Both layers as sums of columns, which vectorize (no sums across a
    // vector); a first-layer value of 0 adds nothing and is skipped.
    std::array<float, MAX_MATERIAL> h1, h2;
    std::copy(net.mb0.begin(), net.mb0.end(), h1.begin());
    int f[MATERIAL_ACTIVE];
    const int k = material_features(m, us, f);
    for (int i = 0; i < k; ++i) {
        const float* w = &net.mw0[static_cast<std::size_t>(f[i]) * m1];
        for (std::size_t j = 0; j < m1; ++j) h1[j] += w[j];
    }
    std::copy(net.mb1.begin(), net.mb1.end(), h2.begin());
    for (std::size_t i = 0; i < m1; ++i) {
        const float x = screlu(h1[i]);
        if (x == 0.0f) continue;
        const float* w = &net.mw1[i * m2];
        for (std::size_t j = 0; j < m2; ++j) h2[j] += x * w[j];
    }
    float out = 0.0f;
    for (std::size_t j = 0; j < m2; ++j) out += net.mw2[j] * screlu(h2[j]);
    return out;
}

// g(white, black) - g(black, white): M from White's view without m2's bias
// (from Black's, the same with the sign changed). It depends on material
// alone, so with a search thread's `cache` it is computed only for a
// combination that thread has not met with this network (the cache is kept
// from one search to the next). In bench a third of the nodes look it up
// (after a capture or promotion), and about 4% of the lookups miss.
constexpr std::size_t MATERIAL_ENTRIES = 4096;
// The side block's values (columns and biases) and output weights in int16, by these (2^12: +/-8 in int16).
constexpr int TB_SHIFT = 12, TB_QV = 1 << TB_SHIFT, TB_QW = 4096;
std::size_t material_slot(std::uint64_t signature) { return static_cast<std::size_t>((signature * 0x9E3779B97F4A7C15ULL) >> 52); }
float material_white(std::uint64_t signature, RefreshCache* cache) {
    const auto compute = [&] {
        const MaterialCounts m = material_counts(signature);
        return material_g(m, 0) - material_g(m, 1);
    };
    if (!cache || cache->material.empty()) return compute();
    RefreshCache::MaterialEntry& e = cache->material[material_slot(signature)];
    if (e.key != signature) e = {signature, compute()};
    return e.white;
}

// M for the side to move, in the network's output units.
float material_term(const Position& pos, float white) {
    return (pos.side_to_move() == Color::White ? white : -white) + net.mb2;
}

// Family L's side block's share for output bucket `b` from both views'
// values (by TB_QV, the side to move's view first): each clipped to
// [0, TB_QV] and squared back to that scale, then dotted with the bucket's
// weights, all in integers. Integer sums come out the same in any order, so
// every build (AVX2, NEON, plain) gets this value however the compiler
// vectorizes them (a float sum, kept in order, was one long chain of adds).
using BlockValues = std::array<std::array<std::int32_t, MAX_THREAT_BLOCK>, 2>;
float threat_block_output(const Network& n, const BlockValues& v, std::size_t b) {
    const auto s = static_cast<std::size_t>(n.tb);
    std::int32_t total = 0;  // bounded at load
    for (std::size_t half = 0; half < 2; ++half) {
        const std::int16_t* w = &n.tbo[(b * 2 + half) * s];
        for (std::size_t j = 0; j < s; ++j) {
            const std::int32_t x = std::clamp(v[half][j], 0, TB_QV);
            total += ((x * x + TB_QV / 2) >> TB_SHIFT) * w[j];
        }
    }
    return static_cast<float>(total) * (1.0f / (static_cast<float>(TB_QV) * static_cast<float>(TB_QW)));
}

// Family L's side block's share of the output for the side to move: each
// view's values screlu(biases + its inputs' columns), dotted with the
// bucket's weights (the side to move's view first); with no inputs in
// either view (most positions), the constant from load.
float threat_block_share(const Position& pos, const Accumulator& acc, Color stm, int bucket) {
    Bitboard victims[2][sqfeat::THREATENED_PAIRS];
    sqfeat::threatened(pos, victims);
    const auto b = static_cast<std::size_t>(bucket);
    Bitboard any = 0;
    for (const auto& side : victims)
        for (const Bitboard v : side) any |= v;
    if (!any) return net.tb_const[b];
    // Both views at once, each threatened piece's column added to each: the
    // side to move's view is half 0 (sqfeat::threatened_inputs()'s numbering).
    const auto s = static_cast<std::size_t>(net.tb);
    BlockValues v;
    std::copy(net.tbb.begin(), net.tbb.end(), v[0].begin());
    std::copy(net.tbb.begin(), net.tbb.end(), v[1].begin());
    const Color views[2] = {stm, opposite(stm)};
    const int flips[2] = {view_key(stm, acc.king[static_cast<std::size_t>(stm)]).flip,
                          view_key(views[1], acc.king[static_cast<std::size_t>(views[1])]).flip};
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < sqfeat::THREATENED_PAIRS; ++k)
            for (Bitboard bb = victims[c][k]; bb; bb &= bb - 1) {
                const int sq = std::countr_zero(bb);
                for (int half = 0; half < 2; ++half) {
                    const int view = static_cast<int>(views[half]);
                    const auto f = static_cast<std::size_t>(((c != view) * sqfeat::THREATENED_PAIRS + k) * 64 +
                                                            (own_square(views[half], sq) ^ flips[half]));
                    const std::int16_t* col = &net.tbw[f * s];
                    for (std::size_t j = 0; j < s; ++j) v[static_cast<std::size_t>(half)][j] += col[j];
                }
            }
    return threat_block_output(net, v, b);
}

}  // namespace


int king_state_of(const Position& pos, Color side) { return king_state(pos, static_cast<int>(side)); }
int endgame_type_of(const Position& pos) { return endgame_type(pos); }

// Output bucket by the pieces on the board (kings included), in
// ceil(32 / material buckets)-sized steps from 2. With output buckets by
// king state, each material bucket splits three ways by the side to move's
// shelter; with output buckets by endgame type, the last ENDGAME_TYPES take
// over where one applies.
int output_bucket(const Position& pos) {
    const int types = net.endgame_output ? ENDGAME_TYPES : 0;
    if (types) {
        const int type = endgame_type(pos);
        if (type >= 0) return net.output_buckets - types + type;
    }
    const int others = net.output_buckets - types;
    const int material_buckets = net.king_state_output ? others / 3 : others;
    const int step = (32 + material_buckets - 1) / material_buckets;
    const int material = std::min((std::popcount(pos.occupied()) - 2) / step, material_buckets - 1);
    return net.king_state_output ? material * 3 + shelter(pos, static_cast<int>(pos.side_to_move())) : material;
}

#ifdef FUNCOMP_RELPROFILE
// A block of `bytes` on 2 MB pages where the system allows (Linux: madvise), else 64-aligned; never freed (research).
static std::int16_t* research_block(std::size_t bytes, bool huge) {
    constexpr std::size_t MB2 = std::size_t{1} << 21;
    bytes = (bytes + MB2 - 1) / MB2 * MB2;
#if defined(__linux__)
    if (huge) {
        void* p = nullptr;
        if (posix_memalign(&p, MB2, bytes) == 0) {
            madvise(p, bytes, MADV_HUGEPAGE);
            return static_cast<std::int16_t*>(p);
        }
    }
#endif
    (void)huge;
    return static_cast<std::int16_t*>(::operator new(bytes, std::align_val_t{64}));
}

void research_layout() {
    research_l0 = {};
    const std::size_t h = static_cast<std::size_t>(net.hidden);
    if (h == 0 || net.l0w.empty()) return;
    const std::size_t total = net.l0w.size() / h, extras = total - net.extra_base;
    const bool huge = std::getenv("FUNCOMP_HUGEPAGES") && std::string(std::getenv("FUNCOMP_HUGEPAGES")) == "1";
    const char* hot = std::getenv("FUNCOMP_HOTLIST");
    if (huge) {
        std::int16_t* t = research_block(net.l0w.size() * 2, true);
        std::copy(net.l0w.begin(), net.l0w.end(), t);
        research_l0.l0 = t;
    }
    if (hot && extras) {
        std::vector<std::uint64_t> count(extras, 0);
        if (std::FILE* f = std::fopen(hot, "r")) {
            unsigned long long k = 0;
            for (std::size_t i = 0; i < extras && std::fscanf(f, "%llu", &k) == 1; ++i) count[i] = k;
            std::fclose(f);
        }
        std::vector<std::uint32_t> order(extras);
        for (std::size_t i = 0; i < extras; ++i) order[i] = static_cast<std::uint32_t>(i);
        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return count[a] > count[b]; });
        std::int16_t* t = research_block(extras * h * 2, huge);
        research_l0.slot.assign(extras, 0);
        const std::int16_t* from = research_l0.l0 ? research_l0.l0 : net.l0;
        for (std::size_t k = 0; k < extras; ++k) {
            research_l0.slot[order[k]] = static_cast<std::uint32_t>(k);
            std::copy_n(from + (net.extra_base + order[k]) * h, h, t + k * h);
        }
        research_l0.extra = t;
    }
    std::fprintf(stderr, "research layout: huge pages %s, hotlist %s (%zu extra inputs)\n", huge ? "on" : "off", hot ? hot : "off", extras);
}
#endif

bool load(const std::string& path) {
    net = Network{};
    if (path.empty() || path == "<empty>") return false;
    std::string bytes;
    if (path == "<embedded>") {  // the binary's own (embedded_net.cpp)
        if (!embedded()) return false;
        bytes.assign(reinterpret_cast<const char*>(embedded_data()), embedded_size());
    } else {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        bytes.assign(std::istreambuf_iterator<char>(in), {});
    }

    Network n;
    std::size_t start = 0;
    if (bytes.size() >= HEADER_BYTES && bytes.compare(0, 4, "FCNN") == 0) {
        const auto u8 = [&](std::size_t i) { return static_cast<unsigned char>(bytes[i]); };
        const int version = u8(4) | u8(5) << 8;
        n.hidden = u8(6) | u8(7) << 8;
        n.king_buckets = u8(8);
        n.mirrored = u8(9) != 0;
        n.output_buckets = u8(10);
        const int activation = u8(11);
        n.ramps = activation == 2;
        for (std::size_t s = 0; s < 64; ++s) n.layout[s] = u8(12 + s);
        std::uint32_t features = 0;
        const std::size_t more = version >= 6 ? 52 : version == 5 ? 16 : version == 3 ? 8 : version == 2 ? 4 : 0;
        if (version >= 2) {
            if (bytes.size() < HEADER_BYTES + more) return false;
            features = static_cast<std::uint32_t>(u8(76) | u8(77) << 8 | u8(78) << 16) |
                       static_cast<std::uint32_t>(u8(79)) << 24;
        }
        n.pawns = (features & 1) != 0;
        n.pawn_spans = (features & PAWN_SPANS_BIT) != 0;
        n.king_state = (features & KING_STATE_BIT) != 0;
        n.king_location = (features & KING_LOCATION_BIT) != 0;
        n.queens = (features & QUEEN_BUCKET_BIT) != 0;
        n.king_pair = (features & KING_PAIR_BIT) != 0;
        n.king_state_output = (features & KING_STATE_OUTPUT_BIT) != 0;
        n.endgame_output = (features & ENDGAME_OUTPUT_BIT) != 0;
        n.quadratic = (features & QUADRATIC_BIT) != 0;
        n.linear = (features & LINEAR_BIT) != 0;
        n.clipped = n.quadratic || n.linear;
        n.passers = (features & sqfeat::Passers) != 0;
        n.pair_families = features & pairfeat::ALL;
        n.square_families = features & sqfeat::ALL & ~sqfeat::Threatened;
        n.threats = (features & sqfeat::Threatened) != 0;
        n.material_inputs = (features & MATERIAL_INPUTS_BIT) != 0;
        // Version 7: the second feature word at 98-101 (nnue.h PIECE_STATES_BIT2).
        const std::uint32_t features2 = version == 7 ? static_cast<std::uint32_t>(u8(98) | u8(99) << 8 | u8(100) << 16) |
                                                           static_cast<std::uint32_t>(u8(101)) << 24
                                                     : 0;
        n.piece_states = (features2 & PIECE_STATES_BIT2) != 0;
        n.relations = features2 & sqfeat::RELATION_BITS;
        n.attack_states = features2 & sqfeat::ATTACK_BITS;
        if (version >= 3) {
            n.layer1 = u8(80) | u8(81) << 8;
            n.layer2 = u8(82) | u8(83) << 8;
        }
        // Version 5: the side block's width (family L's), a spare field (zero), the material network's; any of
        // them together (their floats in that order after the rest: material, the block). Version 6: the same
        // fields, with or without side networks, then zeros to 128 bytes.
        bool material_ok = (features & (MATERIAL_BIT | THREAT_BLOCK_BIT)) == 0;
        if (version >= 5) {
            n.tb = u8(84) | u8(85) << 8;
            const int spare = u8(86) | u8(87) << 8;
            n.m1 = u8(88) | u8(89) << 8;
            n.m2 = u8(90) | u8(91) << 8;
            const bool material = (features & MATERIAL_BIT) != 0, block = (features & THREAT_BLOCK_BIT) != 0;
            const bool slice = (features & THREAT_SLICE_BIT) != 0;
            if (slice) n.ls = std::exchange(n.tb, 0);  // the side field is the slice's width
            material_ok = (version >= 6 || material || block || slice) &&
                          (material ? n.m1 >= 1 && n.m1 <= MAX_MATERIAL && n.m2 >= 1 && n.m2 <= MAX_MATERIAL
                                    : n.m1 == 0 && n.m2 == 0) &&
                          (block ? n.tb >= 1 && n.tb <= MAX_THREAT_BLOCK && !(features & sqfeat::Threatened) : n.tb == 0) &&
                          (!slice || (!block && !(features & sqfeat::Threatened) && n.layer1 > 0 && n.ls >= 32 &&
                                      n.ls % 32 == 0 && n.ls <= n.hidden / 2)) &&
                          spare == 0;
        }
        const bool multi = activation == 1 && n.layer1 > 0 && n.layer1 <= 256 && n.layer2 > 0 &&
                           n.layer2 <= 256 && n.hidden % 2 == 0;
        // Merged king states: each state's block from the layout, every block used, the rest of the layout 0.
        bool merged_ok = true;
        if (n.king_state && n.king_buckets < KING_STATES && n.king_buckets >= 1) {
            std::array<bool, KING_STATES> used{};
            for (std::size_t s = 0; s < 64; ++s) {
                if (s < static_cast<std::size_t>(KING_STATES)) {
                    merged_ok = merged_ok && n.layout[s] < n.king_buckets;
                    if (merged_ok) used[n.layout[s]] = true, n.state_block[s] = n.layout[s];
                } else {
                    merged_ok = merged_ok && n.layout[s] == 0;
                }
            }
            for (int k = 0; k < n.king_buckets; ++k) merged_ok = merged_ok && used[static_cast<std::size_t>(k)];
        }
        // Line control's slice (bit 25): its width after version 5's fields, version 6 only.
        const bool line_slice = (features & LINE_SLICE_BIT) != 0;
        if (line_slice && version >= 6) n.lc = u8(92) | u8(93) << 8;
        // Family E's slice (bit 28): its width after line control's, version 6 only.
        const bool empty_slice = (features & EMPTY_SLICE_BIT) != 0;
        if (empty_slice && version >= 6) n.es = u8(94) | u8(95) << 8;
        const bool line_ok = !line_slice || (version >= 6 && n.layer1 > 0 && n.lc >= 32 && n.lc % 32 == 0 &&
                                             !(features & pairfeat::LineControl));
        const bool empty_ok = !empty_slice || (version >= 6 && n.layer1 > 0 && n.es >= 32 && n.es % 32 == 0);
        // The pawn predicates' slice (bit 30): its width after family E's, version 6 only; in place of their
        // full-width inputs and the other pawn-only ones.
        const bool pawn_slice = (features & PAWN_SLICE_BIT) != 0;
        if (pawn_slice && version >= 6) n.ps = u8(96) | u8(97) << 8;
        n.pawn_share = n.pawns || n.pawn_spans || n.passers || n.ps > 0;
        const bool pawn_ok = !pawn_slice || (version >= 6 && n.layer1 > 0 && n.ps >= 32 && n.ps % 32 == 0 &&
                                             !(features & (1u | PAWN_SPANS_BIT | sqfeat::Passers | THREAT_SLICE_BIT)));
        const bool slices_ok = n.ls + n.es + n.lc + n.ps <= n.hidden / 2;
        // Version 6: zeros after the last width used. Version 7: every width field there (0 when unused), the second
        // feature word (some bit set, every one known), then zeros.
        const auto zeros = [&](std::size_t from, std::size_t to) {
            return std::all_of(bytes.begin() + static_cast<std::ptrdiff_t>(from), bytes.begin() + static_cast<std::ptrdiff_t>(to),
                               [](char c) { return c == 0; });
        };
        const bool padding_ok =
            version == 6 ? zeros(pawn_slice ? 98 : empty_slice ? 96 : line_slice ? 94 : 92, 128)
            : version == 7 ? (line_slice || zeros(92, 94)) && (empty_slice || zeros(94, 96)) && (pawn_slice || zeros(96, 98)) &&
                                 features2 != 0 && (features2 & ~(PIECE_STATES_BIT2 | sqfeat::RELATION_BITS | sqfeat::ATTACK_BITS)) == 0 &&
                                 sqfeat::relation_bits_ok(features2 & sqfeat::RELATION_BITS) && zeros(102, 128)
                           : true;
        if (version < 1 || version > 7 || version == 4 || !material_ok || !padding_ok || !line_ok || !empty_ok || !pawn_ok || !slices_ok ||
            (features & ~(1u | PAWN_SPANS_BIT | KING_STATE_BIT | KING_LOCATION_BIT | KING_STATE_OUTPUT_BIT | ENDGAME_OUTPUT_BIT | QUEEN_BUCKET_BIT | KING_PAIR_BIT | MATERIAL_BIT | THREAT_BLOCK_BIT | QUADRATIC_BIT | LINEAR_BIT | THREAT_SLICE_BIT | LINE_SLICE_BIT | EMPTY_SLICE_BIT | MATERIAL_INPUTS_BIT | PAWN_SLICE_BIT | pairfeat::ALL | sqfeat::ALL)) ||
            (n.quadratic && !(multi && n.layer1 % 2 == 0 && n.layer1 <= 128)) ||
            (n.linear && !(multi && n.layer1 <= 128 && !n.quadratic)) ||
            (n.king_state && (n.king_buckets > KING_STATES || !merged_ok)) || (n.king_location && n.king_buckets != KING_LOCATIONS) ||
            (n.king_state && n.king_location) ||
            (n.queens && (n.king_state || n.king_location || n.king_buckets % 2 != 0 ||
                          std::any_of(n.layout.begin(), n.layout.end(), [&](std::uint8_t b) { return b >= n.king_buckets / 2; }))) ||
            (n.king_pair && (n.king_state || n.king_location || n.queens || n.king_buckets % KING_PAIR_REGIONS != 0 ||
                             std::any_of(n.layout.begin(), n.layout.end(),
                                         [&](std::uint8_t b) { return b >= n.king_buckets / KING_PAIR_REGIONS; }))) ||
            (n.king_state_output && n.output_buckets % 3 != 0) ||
            (n.endgame_output && n.output_buckets <= ENDGAME_TYPES) || activation > 2 || !(activation == 1 ? multi : n.layer1 == 0) ||
            n.hidden < 1 ||
            n.hidden > MAX_HIDDEN ||
            n.king_buckets < 1 || n.king_buckets > MAX_KING_BUCKETS || n.output_buckets < 1 ||
            n.output_buckets > MAX_OUTPUT_BUCKETS ||
            std::any_of(n.layout.begin(), n.layout.end(),
                        [&](std::uint8_t b) { return b >= n.king_buckets; }))
            return false;
        start = HEADER_BYTES + more;
    } else {
        // No header: one king bucket, one output bucket; 1542 bytes per
        // hidden value (768 + 1 + 2 int16) and 2 for the output bias.
        if (bytes.size() < 1544) return false;
        n.hidden = static_cast<int>((bytes.size() - 2) / 1542);
        if (n.hidden > MAX_HIDDEN) return false;
    }
    const std::size_t h = static_cast<std::size_t>(n.hidden);
    n.extra_base = static_cast<std::size_t>(INPUTS * n.king_buckets) +
                  (n.pawns ? static_cast<std::size_t>(pawnfeat::FEATURES) : 0);
    n.extra_base += n.pawn_spans ? static_cast<std::size_t>(pawnfeat::SPAN_FEATURES) : 0;
    n.extra_base += n.passers ? static_cast<std::size_t>(pawnfeat::PASSER_FEATURES) : 0;
    n.threat_base = n.extra_base + static_cast<std::size_t>(pairfeat::block_size(n.pair_families)) +
                    static_cast<std::size_t>(sqfeat::block_size(n.square_families)) +
                    (n.piece_states ? static_cast<std::size_t>(sqfeat::PIECE_STATE_FEATURES) : 0) +
                    static_cast<std::size_t>(sqfeat::relation_size(n.relations)) +
                    static_cast<std::size_t>(sqfeat::attack_size(n.attack_states));
    n.material_base = n.threat_base + (n.threats ? static_cast<std::size_t>(sqfeat::THREATENED_FEATURES) : 0);
    const std::size_t inputs = n.material_base + (n.material_inputs ? static_cast<std::size_t>(MATERIAL_COUNT_INPUTS) : 0);
    const std::size_t ob = static_cast<std::size_t>(n.output_buckets);
    const std::size_t l1 = static_cast<std::size_t>(n.layer1), l2 = static_cast<std::size_t>(n.layer2);
    const std::size_t l2in = n.quadratic ? l1 * 5 / 2 : n.linear ? 2 * l1 : l1;  // layer2's row length
    n.l2in = static_cast<int>(l2in);
    // int16: the first layer, and for the single-layer network its output
    // layer; float32: the multi-layer network's later layers.
    const std::size_t outs = 2 * h * ob * (n.ramps ? RAMPS : 1);  // a single output layer's weights
    const std::size_t count = inputs * h + h + (l1 ? 0 : outs + ob);
    const std::size_t floats = l1 ? ob * l1 * h + ob * l1 + ob * l2 * l2in + ob * l2 + ob * l2 + ob : 0;
    const std::size_t m1 = static_cast<std::size_t>(n.m1), m2 = static_cast<std::size_t>(n.m2);
    const std::size_t material_floats = m1 ? MATERIAL_INPUTS * m1 + m1 + m2 * m1 + m2 + m2 + 1 : 0;
    const std::size_t tb = static_cast<std::size_t>(n.tb);
    const std::size_t block_floats = tb ? THREAT_INPUTS * tb + tb + ob * 2 * tb : 0;
    const std::size_t ls = static_cast<std::size_t>(n.ls);
    const std::size_t slice_floats = THREAT_INPUTS * ls;  // in the block's place
    const std::size_t lc = static_cast<std::size_t>(n.lc);
    const std::size_t line_floats = pairfeat::LINE_FEATURES * lc;  // after the block's or slice's
    const std::size_t es = static_cast<std::size_t>(n.es);
    const std::size_t empty_floats = sqfeat::EMPTY_CONTROL_FEATURES * es;  // after line control's
    const std::size_t ps = static_cast<std::size_t>(n.ps);
    const std::size_t pawn_floats = pawnfeat::FEATURES * ps;  // after family E's
    const std::size_t used = 2 * count + 4 * (floats + material_floats + block_floats + slice_floats + line_floats +
                                              empty_floats + pawn_floats);
    // Zero padding to a multiple of 64 bytes after the weights.
    if (bytes.size() < start + used || bytes.size() - start - used >= 64) return false;
    const std::vector<std::int16_t> v = little_endian_int16(bytes, start, count);
    auto at = [&](std::size_t i) { return v.begin() + static_cast<std::ptrdiff_t>(i); };
    // The embedded network with its weights on a line (header version 6; embedded_net.cpp aligns its start): the
    // first layer read where the binary holds it, its read-only data, which every process running the binary
    // shares. Otherwise a copy of its own.
    const unsigned char* image = path == "<embedded>" ? embedded_data() + start : nullptr;
    n.in_place = image && std::endian::native == std::endian::little && reinterpret_cast<std::uintptr_t>(image) % 64 == 0;
    if (n.in_place) {
        n.l0 = reinterpret_cast<const std::int16_t*>(image);
    } else {
        n.l0w.assign(at(0), at(inputs * h));
        n.l0 = n.l0w.data();  // the vector's storage moves with it, below
    }
    n.weights_at = start;
    n.l0b.assign(at(inputs * h), at(inputs * h + h));
    if (l1) {
        std::size_t pos = start + 2 * count;
        auto take = [&](LineVector<float>& out, std::size_t k) {
            out.resize(k);
            std::memcpy(out.data(), bytes.data() + pos, 4 * k);
            pos += 4 * k;
        };
        take(n.f1w, ob * l1 * h);
        take(n.f1b, ob * l1);
        take(n.f2w, ob * l2 * l2in);
        take(n.f2b, ob * l2);
        take(n.f3w, ob * l2);
        take(n.f3b, ob);
        // layer1 in int8, a scale a row. A pairwise product p in [0, 1] is
        // carried as p8 = (a * b + 256) >> 9 for a, b the clipped values in
        // [0, 255]: the nearest integer to p * 65025 / 512, so a row's float
        // sum is its int32 sum times 512 / (65025 * scale).
        n.q1w.resize(ob * l1 * h);
        n.q1scale.resize(ob * l1);
        for (std::size_t r = 0; r < ob * l1; ++r) {
            const float* w = &n.f1w[r * h];
            float m = 0.0f;
            for (std::size_t i = 0; i < h; ++i) m = std::max(m, std::abs(w[i]));
            const float s = m > 0.0f ? 127.0f / m : 1.0f;
            for (std::size_t i = 0; i < h; ++i)
                n.q1w[r * h + i] = static_cast<std::int8_t>(std::clamp(std::lround(w[i] * s), -127L, 127L));
            n.q1scale[r] = 512.0f / (65025.0f * s);
        }
        if (l1 % 8 == 0 && h % 32 == 0) {
            const std::size_t blocks = h / 4, runs = (blocks + 63) / 64;
            // The AVX2 pack (multi_layer) leaves each 32 bytes' 4-byte blocks in the order 0 1 4 5 2 3 6 7, since
            // packus interleaves 128-bit lanes, and the sparse layer1 reads them as they are: its weights go in
            // that order, the block in place b holding logical block packed_block(b) (the swap is its own inverse).
            const auto packed_block = [](std::size_t blk) {
                const std::size_t q = blk % 8;
                return blk - q + (q == 2 || q == 3 ? q + 2 : q == 4 || q == 5 ? q - 2 : q);
            };
            n.q1s.assign(ob * runs * 65 * l1 * 4, 0);
            for (std::size_t k = 0; k < ob; ++k)
                for (std::size_t blk = 0; blk < blocks; ++blk)
                    for (std::size_t row = 0; row < l1; ++row)
                        for (std::size_t t = 0; t < 4; ++t)
                            n.q1s[(((k * runs + blk / 64) * 65 + blk % 64) * l1 + row) * 4 + t] =
                                n.q1w[(k * l1 + row) * h + packed_block(blk) * 4 + t];
        }
        n.f2t.resize(ob * l2 * l2in);
        for (std::size_t k = 0; k < ob; ++k)
            for (std::size_t j = 0; j < l2; ++j)
                for (std::size_t i = 0; i < l2in; ++i) n.f2t[(k * l2in + i) * l2 + j] = n.f2w[(k * l2 + j) * l2in + i];
        if (l2in % 4 == 0 && l2 % 8 == 0) {
            const std::size_t blocks = l2in / 4;
            n.q2s.resize(ob * blocks * l2 * 4);
            n.q2scale.resize(ob * l2);
            for (std::size_t k = 0; k < ob; ++k)
                for (std::size_t row = 0; row < l2; ++row) {
                    const float* w = &n.f2w[(k * l2 + row) * l2in];
                    float m = 0.0f;
                    for (std::size_t i = 0; i < l2in; ++i) m = std::max(m, std::abs(w[i]));
                    const float s = m > 0.0f ? 127.0f / m : 1.0f;
                    n.q2scale[k * l2 + row] = 1.0f / (127.0f * s);
                    for (std::size_t i = 0; i < l2in; ++i)
                        n.q2s[((k * blocks + i / 4) * l2 + row) * 4 + i % 4] =
                            static_cast<std::int8_t>(std::clamp(std::lround(w[i] * s), -127L, 127L));
                }
        }
    } else {
        n.l1w.assign(at(inputs * h + h), at(inputs * h + h + outs));
        n.l1b.assign(at(inputs * h + h + outs), at(count));  // after the output weights, the ramps' three a value too
    }
    if (m1) {  // after everything else
        std::size_t pos = start + 2 * count + 4 * floats;
        auto take = [&](LineVector<float>& out, std::size_t k) {
            out.resize(k);
            std::memcpy(out.data(), bytes.data() + pos, 4 * k);
            pos += 4 * k;
        };
        take(n.mw0, MATERIAL_INPUTS * m1);
        take(n.mb0, m1);
        take(n.mw1, m2 * m1);
        take(n.mb1, m2);
        take(n.mw2, m2);
        std::memcpy(&n.mb2, bytes.data() + pos, 4);
    }
    if (tb) {  // after everything else
        std::size_t pos = start + 2 * count + 4 * (floats + material_floats);
        auto take = [&](LineVector<float>& out, std::size_t k) {
            out.resize(k);
            std::memcpy(out.data(), bytes.data() + pos, 4 * k);
            pos += 4 * k;
        };
        LineVector<float> w, bias, out;
        take(w, THREAT_INPUTS * tb);
        take(bias, tb);
        take(out, ob * 2 * tb);
        // In int16 at their scales: a weight past +/-8 (trained blocks stay
        // under 2) refuses the net, as does an output bucket whose sum could
        // pass int32 (its weights' magnitudes at most 2^31 / TB_QV).
        const auto quantize = [](const LineVector<float>& from, int scale, LineVector<std::int16_t>& to) {
            to.resize(from.size());
            for (std::size_t i = 0; i < from.size(); ++i) {
                const long q = std::lround(static_cast<double>(from[i]) * scale);
                if (q < -32767 || q > 32767) return false;
                to[i] = static_cast<std::int16_t>(q);
            }
            return true;
        };
        if (!quantize(w, TB_QV, n.tbw) || !quantize(bias, TB_QV, n.tbb) || !quantize(out, TB_QW, n.tbo)) return false;
        for (std::size_t b = 0; b < ob; ++b) {
            std::int64_t worst = 0;
            for (std::size_t j = 0; j < 2 * tb; ++j) worst += std::abs(n.tbo[b * 2 * tb + j]);
            if (worst * TB_QV > std::numeric_limits<std::int32_t>::max()) return false;
        }
        BlockValues empty{};
        std::copy(n.tbb.begin(), n.tbb.end(), empty[0].begin());
        std::copy(n.tbb.begin(), n.tbb.end(), empty[1].begin());
        n.tb_const.resize(ob);
        for (std::size_t b = 0; b < ob; ++b) n.tb_const[b] = threat_block_output(n, empty, b);
    }
    if (ls) {  // after the material network, in the block's place
        const std::size_t pos = start + 2 * count + 4 * (floats + material_floats);
        LineVector<float> w(THREAT_INPUTS * ls);
        std::memcpy(w.data(), bytes.data() + pos, 4 * w.size());
        // In int16 by QA, rounded as the trainer rounds the first layer's; a weight past int16 refuses the net.
        n.lsw.resize(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {
            const long q = std::lround(static_cast<double>(w[i]) * QA);
            if (q < -32767 || q > 32767) return false;
            n.lsw[i] = static_cast<std::int16_t>(q);
        }
    }
    if (lc) {  // after family L's block or slice
        const std::size_t pos = start + 2 * count + 4 * (floats + material_floats + block_floats + slice_floats);
        LineVector<float> w(pairfeat::LINE_FEATURES * lc);
        std::memcpy(w.data(), bytes.data() + pos, 4 * w.size());
        n.lcw.resize(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {  // in int16 by QA, as the slice of family L
            const long q = std::lround(static_cast<double>(w[i]) * QA);
            if (q < -32767 || q > 32767) return false;
            n.lcw[i] = static_cast<std::int16_t>(q);
        }
    }
    if (es) {  // after line control's slice
        const std::size_t pos = start + 2 * count + 4 * (floats + material_floats + block_floats + slice_floats + line_floats);
        LineVector<float> w(sqfeat::EMPTY_CONTROL_FEATURES * es);
        std::memcpy(w.data(), bytes.data() + pos, 4 * w.size());
        n.esw.resize(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {  // in int16 by QA, as family L's slice
            const long q = std::lround(static_cast<double>(w[i]) * QA);
            if (q < -32767 || q > 32767) return false;
            n.esw[i] = static_cast<std::int16_t>(q);
        }
    }
    if (ps) {  // after family E's slice
        const std::size_t pos =
            start + 2 * count + 4 * (floats + material_floats + block_floats + slice_floats + line_floats + empty_floats);
        LineVector<float> w(pawnfeat::FEATURES * ps);
        std::memcpy(w.data(), bytes.data() + pos, 4 * w.size());
        n.psw.resize(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {  // in int16 by QA, as the other slices
            const long q = std::lround(static_cast<double>(w[i]) * QA);
            if (q < -32767 || q > 32767) return false;
            n.psw[i] = static_cast<std::int16_t>(q);
        }
    }
    n.small_output = std::all_of(n.l1w.begin(), n.l1w.end(),
                                 [](std::int16_t w) { return std::abs(w) <= 512; });
    n.ramps_simd = n.ramps && n.hidden % 16 == 0 &&
                   std::all_of(n.l1w.begin(), n.l1w.end(), [](std::int16_t w) { return std::abs(w) <= 1024; });
    n.simd_output = n.hidden % 16 == 0 &&
                    std::all_of(n.l1w.begin(), n.l1w.end(),
                                [](std::int16_t w) { return std::abs(w) <= 128; });
    n.family_l = n.threats || n.ls;
    n.pawn_copies = n.ps > 0 && n.threats;
    n.path = path;
    net = std::move(n);
    ++generation;
#ifdef FUNCOMP_RELPROFILE
    research_layout();
#endif
    return true;
}

bool share() {
    if (net.mapping || net.in_place) return true;  // in place: the binary's pages are shared already
    // The file's values are little-endian int16 at an even offset: on such a
    // machine the mapped bytes are the values themselves.
    if (net.hidden <= 0 || net.l0w.empty() || std::endian::native != std::endian::little || net.weights_at % 2 != 0)
        return false;
    const std::size_t bytes = net.l0w.size() * sizeof(std::int16_t);
    std::shared_ptr<void> map = map_file(net.path, net.weights_at + bytes);
    if (!map) return false;
    const auto* p = reinterpret_cast<const std::int16_t*>(static_cast<const char*>(map.get()) + net.weights_at);
    if (std::memcmp(p, net.l0w.data(), bytes) != 0) return false;  // not the file that was loaded any more
    net.l0_count = net.l0w.size();
    net.l0_sum = first_layer_sum(p, net.l0_count);
    net.mapping = std::move(map);
    net.l0 = p;
    LineVector<std::int16_t>().swap(net.l0w);
    return true;
}

bool shared() { return net.mapping != nullptr || net.in_place; }

bool first_layer_aligned() { return reinterpret_cast<std::uintptr_t>(net.l0) % 64 == 0; }

bool shared_intact() { return !net.mapping || first_layer_sum(net.l0, net.l0_count) == net.l0_sum; }

bool active() { return net.hidden > 0; }
int hidden() { return net.hidden; }
int king_buckets() { return net.king_buckets; }
int output_buckets() { return net.output_buckets; }
bool pawn_features() { return net.pawns; }
bool pawn_span_features() { return net.pawn_spans; }
bool king_state_buckets() { return net.king_state; }
bool king_location_buckets() { return net.king_location; }
bool king_state_output_buckets() { return net.king_state_output; }
bool endgame_output_buckets() { return net.endgame_output; }
bool passer_features() { return net.passers; }
bool material_network() { return net.m1 > 0; }
int threat_block() { return net.tb; }
int threat_slice() { return net.ls; }
int line_slice() { return net.lc; }
int empty_slice() { return net.es; }
int pawn_slice() { return net.ps; }
int material_eval(const Position& pos) {
    return net.m1 ? static_cast<int>(material_term(pos, material_white(material_signature(pos), nullptr)) *
                                     static_cast<float>(params::nnue_scale))
                  : 0;
}
unsigned pair_families() { return net.pair_families; }
unsigned square_families() { return net.square_families | (net.threats ? static_cast<unsigned>(sqfeat::Threatened) : 0u); }
bool extra_families() { return net.pair_families || net.square_families || net.piece_states || net.relations || net.attack_states; }
unsigned relations() { return net.relations; }
unsigned attack_states() { return net.attack_states; }
static_assert(sqfeat::AttackIncoming == ATTACK_INCOMING_BIT2 && sqfeat::AttackOutgoing == ATTACK_OUTGOING_BIT2 &&
              (sqfeat::ATTACK_BITS & (PIECE_STATES_BIT2 | sqfeat::RELATION_BITS)) == 0);
static_assert(sqfeat::RelThreats == RELATION_THREATS_BIT2 && sqfeat::RelSupport == RELATION_SUPPORT_BIT2 &&
              sqfeat::RelCentred == RELATION_CENTRED_BIT2 && sqfeat::RelExtras == RELATION_EXTRAS_BIT2 &&
              sqfeat::RelPawns == RELATION_PAWNS_BIT2 && sqfeat::RelEnPrise == RELATION_ENPRISE_BIT2 &&
              sqfeat::RelTactics == RELATION_TACTICS_BIT2 && sqfeat::RelGeometry == RELATION_GEOMETRY_BIT2 &&
              sqfeat::RelTrapped == RELATION_TRAPPED_BIT2 && sqfeat::RelKing == RELATION_KING_BIT2 &&
              (sqfeat::RELATION_BITS & PIECE_STATES_BIT2) == 0);
bool piece_states() { return net.piece_states; }
const std::string& loaded_path() { return net.path; }

void refresh(const Position& pos, Accumulator& acc) {
    if (net.lc) acc.lines = pairfeat::line_state(pos);  // first: refresh_view() reads it
    if (net.es) sqfeat::empty_control(pos, acc.empty);  // likewise
    if (net.m1 || net.material_inputs) acc.material_signature = material_signature(pos);  // likewise
    for (int view = 0; view < 2; ++view) refresh_view(pos, acc, view);
    acc.material_known = false;
}

void RefreshCache::reset() {
    // Every entry the biases with no pieces: the empty board's values.
    entries.resize(static_cast<std::size_t>(2 * net.king_buckets * 2));
    for (Entry& e : entries) {
        std::copy(net.l0b.begin(), net.l0b.end(), e.v.begin());
        e.pieces.fill(0);
        e.material = NO_MATERIAL;
    }
    // Kept while the network is the one it was filled for; ~0 is no
    // position's signature (its top 16 bits are 0).
    if (material_generation != generation || material.size() != (net.m1 ? MATERIAL_ENTRIES : 0)) {
        material.assign(net.m1 ? MATERIAL_ENTRIES : 0, MaterialEntry{~std::uint64_t{0}, 0.0f});
        material_generation = generation;
    }
    // The pawn shares likewise (a pawn key of ~0 is taken as none: a 2^-64 chance of a wrong hit).
    const std::size_t pawn_size = net.pawn_share ? PAWN_ENTRIES : 0;
    if (pawn_generation != generation || pawn_keys.size() != pawn_size) {
        pawn_keys.assign(pawn_size, ~std::uint64_t{0});
        pawn_values.assign(pawn_size * 2 * pawn_stride(), 0);
        pawn_generation = generation;
    }
}

// update()'s work, compiled apart for networks with material counts as inputs (bit 29), so that the others'
// updates are as before.
// RECORD: with family R's change recorder (relations_recorded()), compiled apart likewise: the move's relation
// changes found once for both views from the position after it, their columns in the pieces' pass.
template <bool MATERIAL, bool RECORD>
static void update_views(const Accumulator& from, Accumulator& to, const MoveChanges& changes, const sqfeat::RelationDelta& delta) {
    const int h = net.hidden;
    if (net.lc) to.lines = from.lines;  // the lines in the values: evaluate() catches up on them
    if (net.es) to.empty = from.empty;  // family E's sets in the values, likewise
    if (net.m1 || MATERIAL) {
        // A move that makes a piece appear or leave has two changes or more:
        // a single one (most moves) keeps the material, and M with it.
        to.material_signature = from.material_signature;
        to.material = from.material;
        to.material_known = from.material_known;
        for (int i = 0; changes.count > 1 && i < changes.count; ++i) {
            const PieceChange& d = changes.list[i];
            if (d.from < 0) to.material_signature += material_unit(d.piece, d.to);
            if (d.to < 0) to.material_signature -= material_unit(d.piece, d.from);
            if (d.from < 0 || d.to < 0) to.material_known = false;
        }
    }
    for (int view = 0; view < 2; ++view) {
        const auto c = static_cast<std::size_t>(view);
        const Color v = static_cast<Color>(view);
        const Piece king = view == 0 ? WK : BK;
        // This side's king may have moved; a new bucket or mirroring means
        // every feature of the view changes: rebuild it when next needed.
        int king_sq = from.king[c];
        for (int i = 0; i < changes.count; ++i)
            if (changes.list[i].piece == king && changes.list[i].to >= 0) king_sq = changes.list[i].to;
        to.king[c] = static_cast<std::int8_t>(king_sq);
        // With king-state buckets the view keeps its state's block until
        // evaluate() rechecks it, after a move of this side's king or pawns,
        // or of a rook of its (moved or taken: castling rights); with the
        // bare king state, of its king or a rook only (no shelter).
        to.bucket[c] = from.bucket[c];
        to.recheck[c] = from.recheck[c];
        // With the queen bucket, after a move that makes a queen leave or appear (a capture, a promotion).
        if (net.queens)
            for (int i = 0; i < changes.count; ++i)
                if ((changes.list[i].piece == WQ || changes.list[i].piece == BQ) && (changes.list[i].from < 0 || changes.list[i].to < 0))
                    to.recheck[c] = true;
        // With the king-pair bucket, after a move of either king (castling included).
        if (net.king_pair)
            for (int i = 0; i < changes.count; ++i)
                if (changes.list[i].piece == WK || changes.list[i].piece == BK) to.recheck[c] = true;
        if (net.king_state || net.king_location) {
            const Piece pawn = net.king_state ? (view == 0 ? WP : BP) : NO_PIECE, rook = view == 0 ? WR : BR;
            for (int i = 0; i < changes.count; ++i)
                if (changes.list[i].piece == king || changes.list[i].piece == pawn || changes.list[i].piece == rook) to.recheck[c] = true;
        }
        const ViewKey key = view_key(v, king_sq, to.bucket[c]);
        to.stale[c] = from.stale[c] || !(key == view_key(v, from.king[c], from.bucket[c]));
        // A move with more relation changes than the recorder's lists hold: the view is rebuilt.
        if (RECORD && delta.overflow) to.stale[c] = true;
        if (to.stale[c]) continue;
        // Extra inputs as in `from`; evaluate() catches up on them.
        if (from.extras && to.extras) {
            to.extras->n[c] = from.extras->n[c];
            std::copy_n(from.extras->v[c].begin(), from.extras->n[c], to.extras->v[c].begin());
            if (!RECORD) {
                const int rn = from.extras->rel[c].n;  // family R's board list (0 without it)
                to.extras->rel[c].n = rn;
                std::copy_n(from.extras->rel[c].v.begin(), rn, to.extras->rel[c].v.begin());
            }
        }

        // One pass over the hidden values, with the columns of the features
        // that leave and appear: a quiet move is one of each, a capture two
        // and one, castling two and two (a capturing promotion, two and one).
        // With material counts as inputs (bit 29), a capture or promotion's
        // count inputs too: a capture three and one.
        const std::int16_t* subs[3 + MATERIAL_COUNT_INPUTS + (RECORD ? sqfeat::RELATION_DELTA_MAX : 0)];
        const std::int16_t* adds[3 + MATERIAL_COUNT_INPUTS + (RECORD ? sqfeat::RELATION_DELTA_MAX : 0)];
        int n_sub = 0, n_add = 0;
        for (int i = 0; i < changes.count; ++i) {
            const PieceChange& d = changes.list[i];
            if (d.from >= 0) subs[n_sub++] = column(feature(v, key, d.piece, d.from));
            if (d.to >= 0) adds[n_add++] = column(feature(v, key, d.piece, d.to));
        }
        if (MATERIAL && to.material_signature != from.material_signature)
            material_changes(from.material_signature, to.material_signature, view, subs, n_sub, adds, n_add);
        const std::int16_t* in = from.v[c].data();
        std::int16_t* out = to.v[c].data();
        if (RECORD && (delta.n_out || delta.n_in)) {
            // The relations that left and came, numbered for this view, with the pieces' columns in one pass.
            const std::size_t base = net.extra_base + relation_base();
            for (int i = 0; i < delta.n_out; ++i)
                if (!sqfeat::direct_dropped(delta.out[static_cast<std::size_t>(i)], net.relations))
                    subs[n_sub++] = column(base + sqfeat::relation_input(delta.out[static_cast<std::size_t>(i)], net.relations, v, key.flip));
            for (int i = 0; i < delta.n_in; ++i)
                if (!sqfeat::direct_dropped(delta.in[static_cast<std::size_t>(i)], net.relations))
                    adds[n_add++] = column(base + sqfeat::relation_input(delta.in[static_cast<std::size_t>(i)], net.relations, v, key.flip));
            apply_columns_to(in, out, subs, n_sub, adds, n_add, h);
            continue;
        }
        auto apply = [&](auto&& f) {
            for (int i = 0; i < h; ++i) out[i] = static_cast<std::int16_t>(f(i));
        };
        if (n_sub == 1 && n_add == 1)
            apply([&](int i) { return in[i] - subs[0][i] + adds[0][i]; });
        else if (n_sub == 2 && n_add == 1)
            apply([&](int i) { return in[i] - subs[0][i] - subs[1][i] + adds[0][i]; });
        else if (n_sub == 2 && n_add == 2)
            apply([&](int i) { return in[i] - subs[0][i] - subs[1][i] + adds[0][i] + adds[1][i]; });
        else if (MATERIAL && n_sub == 3 && n_add == 1)  // a capture with material counts as inputs
            apply([&](int i) { return in[i] - subs[0][i] - subs[1][i] - subs[2][i] + adds[0][i]; });
        else {
            std::copy(in, in + h, out);
            for (int k = 0; k < n_sub; ++k)
                for (int i = 0; i < h; ++i) out[i] = static_cast<std::int16_t>(out[i] - subs[k][i]);
            for (int k = 0; k < n_add; ++k)
                for (int i = 0; i < h; ++i) out[i] = static_cast<std::int16_t>(out[i] + adds[k][i]);
        }
    }
}

void relation_delta(const MoveChanges& changes, const Position& after, sqfeat::RelationDelta& delta) {
    sqfeat::relation_changes(after, changes, net.relations, delta);
}

void update(const Accumulator& from, Accumulator& to, const MoveChanges& changes, const sqfeat::RelationDelta& delta) {
    if (net.material_inputs) update_views<true, true>(from, to, changes, delta);
    else update_views<false, true>(from, to, changes, delta);
}

void update(const Accumulator& from, Accumulator& to, const MoveChanges& changes, const Position& after) {
    sqfeat::RelationDelta delta;
    if (relations_recorded()) {
        relation_delta(changes, after, delta);
        update(from, to, changes, delta);
    } else if (net.material_inputs) {
        update_views<true, false>(from, to, changes, delta);
    } else {
        update_views<false, false>(from, to, changes, delta);
    }
}

#if defined(__AVX2__)
// The layered net's first-layer products with the pawn slice (bit 30), both
// sides, as multi_layer() writes them (p8 and, for the sparse layer1, live):
// the share is the slice's neurons' only, on the first factors, so each
// block of 32 values takes it or not (`q`, the block's part, or none).
[[gnu::noinline]] static void pawn_slice_products(const std::int16_t* us, const std::int16_t* them, const std::int16_t* pu,
                                                  const std::int16_t* pt, int half, bool sparse, std::uint8_t* p8,
                                                  std::uint8_t* live) {
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
    const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    const auto clip = [&](__m256i x) { return _mm256_min_epi16(_mm256_max_epi16(x, zero), qa); };
    const int pawn_from = net.ls + net.es + net.lc, pawn_to = pawn_from + net.ps;
    const auto prod_first = [&](const std::int16_t* v, const std::int16_t* q, int i) {
        return _mm256_mulhrs_epi16(_mm256_slli_epi16(clip(q ? _mm256_add_epi16(load(v + i), load(q)) : load(v + i)), 6),
                                   _mm256_min_epi16(load(v + half + i), qa));
    };
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* v = side ? them : us;
        const std::int16_t* p = side ? pt : pu;
        for (int i = 0; i < half; i += 32) {
            const std::int16_t* q = p && i >= pawn_from && i < pawn_to ? p + (i - pawn_from) : nullptr;
            const __m256i packed = _mm256_packus_epi16(prod_first(v, q, i), prod_first(v, q ? q + 16 : nullptr, i + 16));
            const auto at = static_cast<std::size_t>(side * half + i);
            if (sparse) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(&p8[at]), packed);
                const auto dead = static_cast<unsigned>(
                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero))));
                live[at / 32] = static_cast<std::uint8_t>(dead ^ 0xFF);
            } else {
                _mm256_store_si256(reinterpret_cast<__m256i*>(&p8[at]), _mm256_permute4x64_epi64(packed, 0xD8));
            }
        }
    }
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
// layer2's outputs j0 to j0 + 8 NV of output bucket b, squared clipped ReLU
// applied: NV independent accumulators of eight outputs, each input's
// transposed weights times its value (a row's dot product would wait on
// every addition before the next).
template <int NV>
static void layer2_block(const float* h1, float* h2, std::size_t b, int j0) {
    const std::size_t l1 = static_cast<std::size_t>(net.l2in), l2 = static_cast<std::size_t>(net.layer2);
    const std::size_t first = b * l2 + static_cast<std::size_t>(j0);
    __m256 acc[NV];
    for (int k = 0; k < NV; ++k) acc[k] = _mm256_loadu_ps(&net.f2b[first + 8 * static_cast<std::size_t>(k)]);
    const float* w = &net.f2t[b * l1 * l2 + static_cast<std::size_t>(j0)];
    for (std::size_t i = 0; i < l1; ++i, w += l2) {
        const __m256 x = _mm256_set1_ps(h1[i]);
        for (int k = 0; k < NV; ++k) acc[k] = _mm256_fmadd_ps(_mm256_loadu_ps(w + 8 * k), x, acc[k]);
    }
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    for (int k = 0; k < NV; ++k) {
        const __m256 c = _mm256_min_ps(_mm256_max_ps(acc[k], zero), one);
        _mm256_storeu_ps(h2 + j0 + 8 * k, _mm256_mul_ps(c, c));
    }
}
#elif defined(FUNCOMP_NEON)
// The same with 2 NV registers of four outputs: each output's sum gets the
// same fused multiply-adds in the same order, so the same values.
template <int NV>
static void layer2_block(const float* h1, float* h2, std::size_t b, int j0) {
    const std::size_t l1 = static_cast<std::size_t>(net.l2in), l2 = static_cast<std::size_t>(net.layer2);
    const std::size_t first = b * l2 + static_cast<std::size_t>(j0);
    float32x4_t acc[2 * NV];
    for (int k = 0; k < 2 * NV; ++k) acc[k] = vld1q_f32(&net.f2b[first + 4 * static_cast<std::size_t>(k)]);
    const float* w = &net.f2t[b * l1 * l2 + static_cast<std::size_t>(j0)];
    for (std::size_t i = 0; i < l1; ++i, w += l2) {
        const float32x4_t x = vdupq_n_f32(h1[i]);
        for (int k = 0; k < 2 * NV; ++k) acc[k] = vfmaq_f32(acc[k], vld1q_f32(w + 4 * k), x);
    }
    const float32x4_t zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
    for (int k = 0; k < 2 * NV; ++k) {
        const float32x4_t c = vminq_f32(vmaxq_f32(acc[k], zero), one);
        vst1q_f32(h2 + j0 + 4 * k, vmulq_f32(c, c));
    }
}
#endif

// The pairwise multi-layer network after the accumulators, in floating
// point as trained: each side's hidden values clipped to [0, 1] (/ QA), its two
// halves multiplied pairwise (hidden / 2 values a side, the side to move's
// first), then layer1 and layer2 with squared clipped ReLU and the output,
// each from the output bucket's weights. Centipawns, from the side to move.
std::FILE* input_dump = nullptr;  // dump_layer1_inputs()

#if defined(__AVX2__)
// acc plus, in each int32 lane, the sum of its 4 uint8 x int8 products. With
// AVX-512 VNNI one instruction (vpdpbusd: a VNNI build, e.g. -march=znver4,
// 2026-10-19); else maddubs (adjacent pairs into int16) and madd with ones
// (into int32). Every caller's uint8 inputs are at most 127, so a pair is at
// most 2 x 127 x 128 and maddubs never saturates: the same sums either way.
static inline __m256i dot4_add(__m256i acc, __m256i u8, __m256i i8) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, u8, i8);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u8, i8), _mm256_set1_epi16(1)));
#endif
}

// layer1 over the nonzero 4-input blocks only (the author, 2026-10-19: about
// 7 in 8 inputs are zero; with the neurons grouped by tools/nnue/permute.py,
// about 2 in 3 blocks are all zero). Each run of 64 blocks gets a bitboard
// of its nonzero ones, eight blocks a byte of `live8` (made as the inputs
// were packed: multi_layer), walked two blocks a step:
// once the bits run out the second is block 64 (countr_zero of nothing),
// the zero weights q1s keeps after every run, so an odd count costs a wasted
// block, not a branch. Per block its 4 inputs broadcast against every row's
// 4 weights, RV registers of 8 rows. The same int32 sums as the dense loop,
// so the same evaluations. (2026-10-23: this replaced a list of the nonzero
// blocks made with a table of each byte's set bits. Level with it at
// 1024x32x32, faster on smaller nets; a single loop over every run, the next
// taken without a branch, was 2-4% slower: matches/results.md.)
// Inlined always, as int8_rows: family L's code made evaluate() large enough that GCC called them, about 13
// more instructions an evaluation for every net (11-01).
template <int RV>
[[gnu::always_inline]] static inline void sparse_layer1(const std::int8_t* wb, const std::uint8_t* p8,
                                                        const std::uint8_t* live8, int h, std::int32_t* sums) {
    constexpr std::size_t BLOCK = RV * 32, RUN = 65 * BLOCK;  // a block's weights; a run's, the zero block included
    const auto four = [](const std::uint8_t* p) {
        std::int32_t x;
        std::memcpy(&x, p, 4);
        return _mm256_set1_epi32(x);
    };
    __m256i acc[RV];
    for (int r = 0; r < RV; ++r) acc[r] = _mm256_setzero_si256();
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    // With VNNI each block is one dependent dpbusd on its row's sum: the second block of a step gets sums of its own
    // (added at the end, int32: the same totals), so a step's two are independent, not a chain of two latencies.
    __m256i acc2[RV];
    for (int r = 0; r < RV; ++r) acc2[r] = _mm256_setzero_si256();
#endif
    const int groups = h / 32;
    for (int g0 = 0; g0 < groups; g0 += 8) {
        const std::uint8_t* in = p8 + 32 * g0;
        std::uint64_t live;  // the run's nonzero blocks, a byte per 8 (zero past a short last run's end)
        std::memcpy(&live, live8 + g0, 8);
        const std::int8_t* w = wb + static_cast<std::size_t>(g0 / 8) * RUN;
        while (live) {
            const int i = std::countr_zero(live);
            live &= live - 1;
            const int j = std::countr_zero(live);  // 64 when none are left
            live &= live - 1;
            // Block 64's inputs are the next run's first, or the 4 zero bytes after the last: any do against zero weights.
            const __m256i xi = four(in + 4 * i), xj = four(in + 4 * j);
            const std::int8_t* wi = w + static_cast<std::size_t>(i) * BLOCK;
            const std::int8_t* wj = w + static_cast<std::size_t>(j) * BLOCK;
            for (int r = 0; r < RV; ++r) {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wi + 32 * r));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wj + 32 * r));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                acc[r] = dot4_add(acc[r], xi, a);
                acc2[r] = dot4_add(acc2[r], xj, b);
#else
                acc[r] = dot4_add(dot4_add(acc[r], xi, a), xj, b);
#endif
            }
        }
    }
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    for (int r = 0; r < RV; ++r) acc[r] = _mm256_add_epi32(acc[r], acc2[r]);
#endif
    for (int r = 0; r < RV; ++r) _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums + 8 * r), acc[r]);
}
#endif

#if defined(__AVX2__)
// A dense int8 layer over uint8 inputs in [0, 127], block-major weights (each
// 4 inputs' weights for every row together): per block its 4 inputs broadcast
// against the rows, RV registers of 8 rows' int32 sums. No skip of all-zero
// blocks (11-01): its branch mispredicted more than the dot products it
// saved cost (3.1's net -0.86% cycles without it on the 7945HX, its
// quadratic copy +0.35% nps on the 8700K; fewer instructions on both).
template <int RV>
[[gnu::always_inline]] static inline void int8_rows(const std::int8_t* wb, const std::uint8_t* in, int blocks, std::int32_t* sums) {
    __m256i acc[RV];
    for (int r = 0; r < RV; ++r) acc[r] = _mm256_setzero_si256();
    for (int blk = 0; blk < blocks; ++blk) {
        std::int32_t four;
        std::memcpy(&four, in + 4 * blk, 4);
        const __m256i x = _mm256_set1_epi32(four);
        const std::int8_t* w = wb + static_cast<std::size_t>(blk) * (RV * 32);
        for (int r = 0; r < RV; ++r)
            acc[r] = dot4_add(acc[r], x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32 * r)));
    }
    for (int r = 0; r < RV; ++r) _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums + 8 * r), acc[r]);
}
#elif defined(FUNCOMP_NEON)
// acc plus, in each int32 lane, the sum of its 4 int8 x int8 products (the
// inputs are at most 127, so int8 holds them): SDOT where the CPU has it
// (armv8.2-a+dotprod), else widening multiplies and pairwise additions. The
// same int32 sums either way, and as dot4_add's.
static inline int32x4_t dot4_add(int32x4_t acc, int8x16_t x, int8x16_t w) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, x, w);
#else
    const int32x4_t lo = vpaddlq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(w)));
    const int32x4_t hi = vpaddlq_s16(vmull_high_s8(x, w));
    return vaddq_s32(acc, vpaddq_s32(lo, hi));
#endif
}

// int8_rows on NEON: the same block-major weights, 16 bytes (4 rows' 4
// weights) a register, so 2 RV registers of 4 rows' sums; no zero-block skip,
// as on AVX2.
template <int RV>
[[gnu::always_inline]] static inline void int8_rows(const std::int8_t* wb, const std::uint8_t* in, int blocks, std::int32_t* sums) {
    int32x4_t acc[2 * RV];
    for (int r = 0; r < 2 * RV; ++r) acc[r] = vdupq_n_s32(0);
    for (int blk = 0; blk < blocks; ++blk) {
        std::int32_t four;
        std::memcpy(&four, in + 4 * blk, 4);
        const int8x16_t x = vreinterpretq_s8_s32(vdupq_n_s32(four));
        const std::int8_t* w = wb + static_cast<std::size_t>(blk) * (RV * 32);
        for (int r = 0; r < 2 * RV; ++r) acc[r] = dot4_add(acc[r], x, vld1q_s8(w + 16 * r));
    }
    for (int r = 0; r < 2 * RV; ++r) vst1q_s32(sums + 4 * r, acc[r]);
}
#endif

// Family L's columns for one view, added to its values as layer1 reads them,
// with no copy (11-01; another agent's review measured the copy and a pass a
// column at about twice the cost). Bit 20: its threatened pieces' columns of
// the whole first layer (`width` the layer's, `n` of them). Bit 24: their
// sum over the slice, `width` values from the first neuron, summed first
// (`n` 1).
struct ThreatColumns {
    std::array<const std::int16_t*, 32> col;  // at most 30: every knight, bishop, rook and queen
    int n;
    int width;
};

// `pu`, `pt`: each side's pawn-only share, added as the values are read (the
// AVX2 and NEON paths only; null elsewhere, the caller adds them first).
// `threats`: family L's columns for each side (the side to move's first),
// added likewise (those paths only, else the caller adds them first; null:
// none).
// `L`: the net has family L's inputs (bit 20 or 24). Without, the code is as
// it was before them: family L's loops in the one function cost every
// evaluation instructions, a call (GCC no longer inlined it) or a test a side.
// Both inlined into evaluate(): called, the slice's net ran 1.1% slower.
template <bool L>
[[gnu::always_inline]] static inline int multi_layer(const std::int16_t* us, const std::int16_t* them, const std::int16_t* pu, const std::int16_t* pt,
                       const ThreatColumns* threats, int bucket, float material) {
    const int h = net.hidden, half = h / 2, l1 = net.layer1, l2 = net.layer2;
    const auto b = static_cast<std::size_t>(bucket);
    const auto screlu = [](float x) {
        const float c = std::clamp(x, 0.0f, 1.0f);
        return c * c;
    };
    // h1: layer2's inputs (layer1's outputs, or with the quadratic pairs those clipped, squared and the products; with
    // the linear term clipped and squared).
    std::array<float, 320> h1;
    std::array<float, 256> h2;
    const int l2in = net.l2in;
    const bool quad = net.clipped;
    if (params::nnue_layer_float) {  // the reference: layer1 in float, as trained
        std::array<float, MAX_HIDDEN> in;
        const auto crelu = [](std::int16_t x) { return std::clamp(static_cast<float>(x) / QA, 0.0f, 1.0f); };
        for (int i = 0; i < half; ++i) {
            in[static_cast<std::size_t>(i)] = crelu(us[i]) * crelu(us[half + i]);
            in[static_cast<std::size_t>(half + i)] = crelu(them[i]) * crelu(them[half + i]);
        }
        for (int j = 0; j < l1; ++j) {
            const std::size_t row = b * static_cast<std::size_t>(l1) + static_cast<std::size_t>(j);
            const float* w = &net.f1w[row * static_cast<std::size_t>(h)];
            float z = net.f1b[row];
            for (int i = 0; i < h; ++i) z += w[i] * in[static_cast<std::size_t>(i)];
            const float c = std::clamp(z, 0.0f, 1.0f);
            if (quad) h1[static_cast<std::size_t>(l1 + j)] = c * c;
            h1[static_cast<std::size_t>(j)] = quad ? c : c * c;
        }
    } else {
        // layer1 in int8: each side's two halves clipped to [0, 255] and
        // multiplied, kept as (a * b + 256) >> 9 (rounded) in [0, 127] (uint8), then
        // each row's int32 sum of uint8 x int8 (q1w), rescaled (q1scale).
        static_assert(MAX_HIDDEN % 256 == 0, "sparse_layer1's runs of 64 blocks end within MAX_HIDDEN");
        alignas(32) std::array<std::uint8_t, MAX_HIDDEN + 32> p8;  // and the 4 bytes past the last run
        std::array<std::int32_t, 256> sums;
        const std::int8_t* rows = &net.q1w[b * static_cast<std::size_t>(l1) * static_cast<std::size_t>(h)];
#if defined(__AVX2__)
        if (half % 32 == 0) {
            const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
            const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
            const auto clip = [&](__m256i x) { return _mm256_min_epi16(_mm256_max_epi16(x, zero), qa); };
            // A value with its pawn-only share (when there is one) added as it is read: no copy of the side's values.
            const auto value = [&](const std::int16_t* v, const std::int16_t* p, int i) {
                return p ? _mm256_add_epi16(load(v + i), load(p + i)) : load(v + i);
            };
            // (a * b + 256) >> 9 for a and b clipped to [0, 255], as one rounding high multiply: mulhrs(64a, b) is
            // (64ab + 2^14) >> 15, the same, and 64a fits. b is clipped from above only: a negative one makes the
            // result zero or negative, which the pack's unsigned saturation turns into 0, as clipping it would.
            const auto prod = [&](const std::int16_t* v, const std::int16_t* p, int i) {
                return _mm256_mulhrs_epi16(_mm256_slli_epi16(clip(value(v, p, i)), 6),
                                           _mm256_min_epi16(value(v, p, half + i), qa));
            };
            // With family L: the slice's sum added to the first factors below its width (bit 24), or every column
            // to both factors (bit 20). int16 sums wrap: the same values as the columns added first, in any order.
            const auto prod_slice = [&](const std::int16_t* v, const std::int16_t* p, const std::int16_t* sum, int i) {
                return _mm256_mulhrs_epi16(_mm256_slli_epi16(clip(_mm256_add_epi16(value(v, p, i), load(sum + i))), 6),
                                           _mm256_min_epi16(value(v, p, half + i), qa));
            };
            const auto value_all = [&](const std::int16_t* v, const std::int16_t* p, const ThreatColumns& t, int i) {
                __m256i x = value(v, p, i);
                for (int k = 0; k < t.n; ++k) x = _mm256_add_epi16(x, load(t.col[static_cast<std::size_t>(k)] + i));
                return x;
            };
            const auto prod_all = [&](const std::int16_t* v, const std::int16_t* p, const ThreatColumns& t, int i) {
                return _mm256_mulhrs_epi16(_mm256_slli_epi16(clip(value_all(v, p, t, i)), 6),
                                           _mm256_min_epi16(value_all(v, p, t, half + i), qa));
            };
            const std::int8_t* wb = net.q1s.empty() ? nullptr
                : &net.q1s[b * static_cast<std::size_t>((h / 4 + 63) / 64 * 65) * static_cast<std::size_t>(l1) * 4];
            const int rv = wb ? l1 / 8 : 0;
            const bool sparse = rv == 1 || rv == 2 || rv == 4 || rv == 8;  // else the dense loops below
            // The sparse layer1 takes the bytes in the order packus leaves them (q1s is stored in that order) and
            // each 32 bytes' nonzero 4-byte blocks as a byte of bits, from the register before it is stored. The
            // dense loops want the bytes in order: packus interleaves the two 128-bit lanes, a permute undoes it.
            alignas(8) std::array<std::uint8_t, MAX_HIDDEN / 32 + 8> live;
            if constexpr (!L) {
                // With the pawn slice (bit 30): out of line (pawn_slice_products()), so that the other nets' loop and
                // evaluate() compile as they did (evaluate() is at GCC's inlining limit).
                const bool sliced = net.ps != 0;  // read once: the stores below are bytes, which may alias `net`
                if (sliced) pawn_slice_products(us, them, pu, pt, half, sparse, p8.data(), live.data());
                for (int side = 0; !sliced && side < 2; ++side) {
                    const std::int16_t* v = side ? them : us;
                    const std::int16_t* p = side ? pt : pu;
                    for (int i = 0; i < half; i += 32) {
                        const __m256i packed = _mm256_packus_epi16(prod(v, p, i), prod(v, p, i + 16));
                        const auto at = static_cast<std::size_t>(side * half + i);
                        if (sparse) {
                            _mm256_store_si256(reinterpret_cast<__m256i*>(&p8[at]), packed);
                            const auto dead = static_cast<unsigned>(
                                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero))));
                            live[at / 32] = static_cast<std::uint8_t>(dead ^ 0xFF);
                        } else {
                            _mm256_store_si256(reinterpret_cast<__m256i*>(&p8[at]), _mm256_permute4x64_epi64(packed, 0xD8));
                        }
                    }
                }
            } else {
                const auto store = [&](int side, int i, __m256i packed) {
                    const auto at = static_cast<std::size_t>(side * half + i);
                    if (sparse) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&p8[at]), packed);
                        const auto dead = static_cast<unsigned>(
                            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero))));
                        live[at / 32] = static_cast<std::uint8_t>(dead ^ 0xFF);
                    } else {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&p8[at]), _mm256_permute4x64_epi64(packed, 0xD8));
                    }
                };
                // A side's columns (none in most evaluations) on the values below their width, then the rest plain.
                for (int side = 0; side < 2; ++side) {
                    const std::int16_t* v = side ? them : us;
                    const std::int16_t* p = side ? pt : pu;
                    const ThreatColumns& t = threats[side];
                    int i = 0;
                    if (t.n && t.width <= half) {
                        for (; i < t.width; i += 32)
                            store(side, i, _mm256_packus_epi16(prod_slice(v, p, t.col[0], i), prod_slice(v, p, t.col[0], i + 16)));
                    } else if (t.n) {
                        for (; i < half; i += 32)
                            store(side, i, _mm256_packus_epi16(prod_all(v, p, t, i), prod_all(v, p, t, i + 16)));
                    }
                    for (; i < half; i += 32) store(side, i, _mm256_packus_epi16(prod(v, p, i), prod(v, p, i + 16)));
                }
            }
            // Four rows at a time share each 32-byte load of the inputs (dot4_add: the int32 sums of 4
            // uint8 x int8 products).
            const auto hsum = [](__m256i x) {
                const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
                const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
                return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
            };
            if (input_dump) {  // in order (tools/nnue/permute.py reads them by neuron)
                alignas(32) std::array<std::uint8_t, MAX_HIDDEN> ordered;
                for (int i = 0; i < h; i += 32) {
                    const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(&p8[static_cast<std::size_t>(i)]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&ordered[static_cast<std::size_t>(i)]),
                                       sparse ? _mm256_permute4x64_epi64(x, 0xD8) : x);
                }
                std::fwrite(ordered.data(), 1, static_cast<std::size_t>(h), input_dump);
            }
            int j = sparse ? l1 : 0;  // the sparse path does every row
            if (sparse) {
                std::memset(&p8[static_cast<std::size_t>(256 * ((h + 255) / 256))], 0, 4);  // read as block 64's, unused
                std::memset(&live[static_cast<std::size_t>(h / 32)], 0, 8);  // a short last run's missing groups
                switch (rv) {
                    case 1: sparse_layer1<1>(wb, p8.data(), live.data(), h, sums.data()); break;
                    case 2: sparse_layer1<2>(wb, p8.data(), live.data(), h, sums.data()); break;
                    case 4: sparse_layer1<4>(wb, p8.data(), live.data(), h, sums.data()); break;
                    default: sparse_layer1<8>(wb, p8.data(), live.data(), h, sums.data()); break;
                }
            }
            for (; j + 4 <= l1; j += 4) {
                __m256i acc[4] = {zero, zero, zero, zero};
                for (int i = 0; i < h; i += 32) {
                    const __m256i in = _mm256_load_si256(reinterpret_cast<const __m256i*>(&p8[static_cast<std::size_t>(i)]));
                    for (int k = 0; k < 4; ++k) {
                        const __m256i w = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(rows + static_cast<std::size_t>(j + k) * static_cast<std::size_t>(h) + static_cast<std::size_t>(i)));
                        acc[k] = dot4_add(acc[k], in, w);
                    }
                }
                for (int k = 0; k < 4; ++k) sums[static_cast<std::size_t>(j + k)] = hsum(acc[k]);
            }
            for (; j < l1; ++j) {
                __m256i acc = zero;
                for (int i = 0; i < h; i += 32) {
                    const __m256i in = _mm256_load_si256(reinterpret_cast<const __m256i*>(&p8[static_cast<std::size_t>(i)]));
                    const __m256i w = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(rows + static_cast<std::size_t>(j) * static_cast<std::size_t>(h) + static_cast<std::size_t>(i)));
                    acc = dot4_add(acc, in, w);
                }
                sums[static_cast<std::size_t>(j)] = hsum(acc);
            }
        } else
#elif defined(FUNCOMP_NEON)
        if (half % 32 == 0) {
            const int16x8_t zero = vdupq_n_s16(0), qa = vdupq_n_s16(QA);
            const auto value = [](const std::int16_t* v, const std::int16_t* p, int i) {
                return p ? vaddq_s16(vld1q_s16(v + i), vld1q_s16(p + i)) : vld1q_s16(v + i);
            };
            const int pawn_from = net.ls + net.es + net.lc, pawn_to = pawn_from + net.ps;  // the pawn slice (bit 30)
            const bool sliced = net.ps != 0;
            // The bytes in order (no lanes to interleave here). (a * b + 256) >> 9 as on AVX2: the rounding
            // doubling high multiply of 64a and b is (128ab + 2^15) >> 16, the same; b clipped from above only, a
            // negative product narrowed (unsigned saturation) to 0.
            // With family L as on AVX2: the slice's sum on the first factors below its width, or every column on
            // both factors.
            const auto value_all = [&](const std::int16_t* v, const std::int16_t* p, const ThreatColumns& t, int i) {
                int16x8_t x = value(v, p, i);
                for (int k = 0; k < t.n; ++k) x = vaddq_s16(x, vld1q_s16(t.col[static_cast<std::size_t>(k)] + i));
                return x;
            };
            for (int side = 0; side < 2; ++side) {
                const std::int16_t* v = side ? them : us;
                const std::int16_t* p = side ? pt : pu;
                const auto store = [&](int i, int16x8_t first, int16x8_t second) {
                    const int16x8_t a = vshlq_n_s16(vminq_s16(vmaxq_s16(first, zero), qa), 6);
                    const int16x8_t c = vminq_s16(second, qa);
                    vst1_u8(&p8[static_cast<std::size_t>(side * half + i)], vqmovun_s16(vqrdmulhq_s16(a, c)));
                };
                int i = 0;
                if constexpr (L) {  // a side's columns on the values below their width, as on AVX2
                    const ThreatColumns& t = threats[side];
                    if (t.n && t.width <= half) {
                        for (; i < t.width; i += 8) store(i, vaddq_s16(value(v, p, i), vld1q_s16(t.col[0] + i)), value(v, p, half + i));
                    } else if (t.n) {
                        for (; i < half; i += 8) store(i, value_all(v, p, t, i), value_all(v, p, t, half + i));
                    }
                }
                if (sliced) {  // the slice's share on the first factors of its neurons only
                    for (; i < half; i += 8) {
                        const bool in = p && i >= pawn_from && i < pawn_to;
                        store(i, in ? vaddq_s16(vld1q_s16(v + i), vld1q_s16(p + (i - pawn_from))) : vld1q_s16(v + i),
                              vld1q_s16(v + half + i));
                    }
                }
                for (; i < half; i += 8) store(i, value(v, p, i), value(v, p, half + i));
            }
            if (input_dump) std::fwrite(p8.data(), 1, static_cast<std::size_t>(h), input_dump);
            // Each row's dot product over every input, 16 at a time (the inputs, at most 127, read as int8).
            for (int j = 0; j < l1; ++j) {
                const std::int8_t* w = rows + static_cast<std::size_t>(j) * static_cast<std::size_t>(h);
                int32x4_t acc = vdupq_n_s32(0);
                for (int i = 0; i < h; i += 16)
                    acc = dot4_add(acc, vreinterpretq_s8_u8(vld1q_u8(&p8[static_cast<std::size_t>(i)])), vld1q_s8(w + i));
                sums[static_cast<std::size_t>(j)] = vaddvq_s32(acc);
            }
        } else
#endif
        {
            const auto clip = [](std::int16_t x) { return std::clamp(static_cast<int>(x), 0, QA); };
            for (int i = 0; i < half; ++i) {
                p8[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((clip(us[i]) * clip(us[half + i]) + 256) >> 9);
                p8[static_cast<std::size_t>(half + i)] =
                    static_cast<std::uint8_t>((clip(them[i]) * clip(them[half + i]) + 256) >> 9);
            }
            if (input_dump) std::fwrite(p8.data(), 1, static_cast<std::size_t>(h), input_dump);
            for (int j = 0; j < l1; ++j) {
                const std::int8_t* w = rows + static_cast<std::size_t>(j) * static_cast<std::size_t>(h);
                std::int32_t s = 0;
                for (int i = 0; i < h; ++i) s += static_cast<std::int32_t>(p8[static_cast<std::size_t>(i)]) * w[i];
                sums[static_cast<std::size_t>(j)] = s;
            }
        }
        int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
        for (; j + 8 <= l1; j += 8) {
            const std::size_t row = b * static_cast<std::size_t>(l1) + static_cast<std::size_t>(j);
            const __m256 s = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&sums[static_cast<std::size_t>(j)])));
            __m256 z = _mm256_fmadd_ps(s, _mm256_loadu_ps(&net.q1scale[row]), _mm256_loadu_ps(&net.f1b[row]));
            const __m256 c = _mm256_min_ps(_mm256_max_ps(z, zero), one);
            if (quad) {
                _mm256_storeu_ps(&h1[static_cast<std::size_t>(j)], c);
                _mm256_storeu_ps(&h1[static_cast<std::size_t>(l1 + j)], _mm256_mul_ps(c, c));
            } else {
                _mm256_storeu_ps(&h1[static_cast<std::size_t>(j)], _mm256_mul_ps(c, c));
            }
        }
#elif defined(FUNCOMP_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
        for (; j + 4 <= l1; j += 4) {
            const std::size_t row = b * static_cast<std::size_t>(l1) + static_cast<std::size_t>(j);
            const float32x4_t s = vcvtq_f32_s32(vld1q_s32(&sums[static_cast<std::size_t>(j)]));
            float32x4_t z = vfmaq_f32(vld1q_f32(&net.f1b[row]), s, vld1q_f32(&net.q1scale[row]));
            const float32x4_t c = vminq_f32(vmaxq_f32(z, zero), one);
            if (quad) {
                vst1q_f32(&h1[static_cast<std::size_t>(j)], c);
                vst1q_f32(&h1[static_cast<std::size_t>(l1 + j)], vmulq_f32(c, c));
            } else {
                vst1q_f32(&h1[static_cast<std::size_t>(j)], vmulq_f32(c, c));
            }
        }
#endif
        for (; j < l1; ++j) {
            const std::size_t row = b * static_cast<std::size_t>(l1) + static_cast<std::size_t>(j);
            float z = static_cast<float>(sums[static_cast<std::size_t>(j)]) * net.q1scale[row] + net.f1b[row];
            const float c = std::clamp(z, 0.0f, 1.0f);
            if (quad) h1[static_cast<std::size_t>(l1 + j)] = c * c;
            h1[static_cast<std::size_t>(j)] = quad ? c : c * c;
        }
    }
    // The quadratic pairs' products, after the clipped values and their squares.
    if (net.quadratic)
        for (int i = 0; i < l1 / 2; ++i)
            h1[static_cast<std::size_t>(2 * l1 + i)] = h1[static_cast<std::size_t>(i)] * h1[static_cast<std::size_t>(l1 / 2 + i)];
#if defined(__AVX2__) && defined(__FMA__)
    if (l2 % 8 == 0 && !params::nnue_layer_float) {  // NnueLayerFloat: the reference, every layer plain
        const int rv = l2 / 8;
        if (!net.q2s.empty() && (rv == 1 || rv == 2 || rv == 4 || rv == 8)) {
            // layer2 in int8: layer1's outputs as uint8 (x 127, rounded), the rows by blocks, rescaled.
            alignas(32) std::array<std::uint8_t, 320> h8;
            std::array<std::int32_t, 256> s2;
            // Converted 8 at a time: with the quadratic pairs at a layer1 of 8, 24, 40 ... (l2in 4 past a multiple of
            // 8) the last 8 run past l2in, into values zeroed here (their bytes go unread).
            for (int i = l2in; i % 8; ++i) h1[static_cast<std::size_t>(i)] = 0.0f;
            for (int i = 0; i < l2in; i += 8) {
                const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(&h1[static_cast<std::size_t>(i)]), _mm256_set1_ps(127.0f)));
                const __m128i w16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(&h8[static_cast<std::size_t>(i)]), _mm_packus_epi16(w16, w16));
            }
            const std::int8_t* wb = &net.q2s[b * static_cast<std::size_t>(l2in / 4) * static_cast<std::size_t>(l2) * 4];
            switch (rv) {
                case 1: int8_rows<1>(wb, h8.data(), l2in / 4, s2.data()); break;
                case 2: int8_rows<2>(wb, h8.data(), l2in / 4, s2.data()); break;
                case 4: int8_rows<4>(wb, h8.data(), l2in / 4, s2.data()); break;
                default: int8_rows<8>(wb, h8.data(), l2in / 4, s2.data()); break;
            }
            const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
            for (int j = 0; j < l2; j += 8) {
                const std::size_t row = b * static_cast<std::size_t>(l2) + static_cast<std::size_t>(j);
                const __m256 s = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&s2[static_cast<std::size_t>(j)])));
                const __m256 z = _mm256_fmadd_ps(s, _mm256_loadu_ps(&net.q2scale[row]), _mm256_loadu_ps(&net.f2b[row]));
                const __m256 c = _mm256_min_ps(_mm256_max_ps(z, zero), one);
                _mm256_storeu_ps(&h2[static_cast<std::size_t>(j)], _mm256_mul_ps(c, c));
            }
        } else {
            int j = 0;
            for (; j + 64 <= l2; j += 64) layer2_block<8>(h1.data(), h2.data(), b, j);
            if (j + 32 <= l2) layer2_block<4>(h1.data(), h2.data(), b, j), j += 32;
            if (j + 16 <= l2) layer2_block<2>(h1.data(), h2.data(), b, j), j += 16;
            if (j < l2) layer2_block<1>(h1.data(), h2.data(), b, j);
        }
        const float* w = &net.f3w[b * static_cast<std::size_t>(l2)];
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < l2; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(&h2[static_cast<std::size_t>(i)]), acc);
        const __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
        const float out = net.f3b[b] + _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
        return static_cast<int>((out + material) * static_cast<float>(params::nnue_scale));
    }
#elif defined(FUNCOMP_NEON)
    if (l2 % 8 == 0 && !params::nnue_layer_float) {  // as the AVX2 path above, step for step
        const int rv = l2 / 8;
        if (!net.q2s.empty() && (rv == 1 || rv == 2 || rv == 4 || rv == 8)) {
            // layer1's outputs as uint8 (x 127, rounded to nearest, ties to even, as cvtps), in [0, 127].
            alignas(16) std::array<std::uint8_t, 320> h8;
            std::array<std::int32_t, 256> s2;
            for (int i = 0; i < l2in; i += 4) {
                const int32x4_t q = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(&h1[static_cast<std::size_t>(i)]), vdupq_n_f32(127.0f)));
                const uint16x4_t q16 = vqmovun_s32(q);
                const uint8x8_t q8 = vqmovn_u16(vcombine_u16(q16, q16));
                vst1_lane_u32(reinterpret_cast<std::uint32_t*>(&h8[static_cast<std::size_t>(i)]), vreinterpret_u32_u8(q8), 0);
            }
            const std::int8_t* wb = &net.q2s[b * static_cast<std::size_t>(l2in / 4) * static_cast<std::size_t>(l2) * 4];
            switch (rv) {
                case 1: int8_rows<1>(wb, h8.data(), l2in / 4, s2.data()); break;
                case 2: int8_rows<2>(wb, h8.data(), l2in / 4, s2.data()); break;
                case 4: int8_rows<4>(wb, h8.data(), l2in / 4, s2.data()); break;
                default: int8_rows<8>(wb, h8.data(), l2in / 4, s2.data()); break;
            }
            const float32x4_t zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
            for (int j = 0; j < l2; j += 4) {
                const std::size_t row = b * static_cast<std::size_t>(l2) + static_cast<std::size_t>(j);
                const float32x4_t s = vcvtq_f32_s32(vld1q_s32(&s2[static_cast<std::size_t>(j)]));
                const float32x4_t z = vfmaq_f32(vld1q_f32(&net.f2b[row]), s, vld1q_f32(&net.q2scale[row]));
                const float32x4_t c = vminq_f32(vmaxq_f32(z, zero), one);
                vst1q_f32(&h2[static_cast<std::size_t>(j)], vmulq_f32(c, c));
            }
        } else {
            int j = 0;
            for (; j + 64 <= l2; j += 64) layer2_block<8>(h1.data(), h2.data(), b, j);
            if (j + 32 <= l2) layer2_block<4>(h1.data(), h2.data(), b, j), j += 32;
            if (j + 16 <= l2) layer2_block<2>(h1.data(), h2.data(), b, j), j += 16;
            if (j < l2) layer2_block<1>(h1.data(), h2.data(), b, j);
        }
        // The output as AVX2 sums it: lanes 0-3 and 4-7 apart, then lane k with k + 4, k with k + 2, 0 with 1.
        const float* w = &net.f3w[b * static_cast<std::size_t>(l2)];
        float32x4_t lo = vdupq_n_f32(0.0f), hi = vdupq_n_f32(0.0f);
        for (int i = 0; i < l2; i += 8) {
            lo = vfmaq_f32(lo, vld1q_f32(w + i), vld1q_f32(&h2[static_cast<std::size_t>(i)]));
            hi = vfmaq_f32(hi, vld1q_f32(w + i + 4), vld1q_f32(&h2[static_cast<std::size_t>(i + 4)]));
        }
        const float32x4_t s = vaddq_f32(lo, hi);
        const float t0 = vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 2), t1 = vgetq_lane_f32(s, 1) + vgetq_lane_f32(s, 3);
        const float out = net.f3b[b] + (t0 + t1);
        return static_cast<int>((out + material) * static_cast<float>(params::nnue_scale));
    }
#endif
    for (int j = 0; j < l2; ++j) {
        const std::size_t row = b * static_cast<std::size_t>(l2) + static_cast<std::size_t>(j);
        const float* w = &net.f2w[row * static_cast<std::size_t>(l2in)];
        float z = net.f2b[row];
        for (int i = 0; i < l2in; ++i) z += w[i] * h1[static_cast<std::size_t>(i)];
        h2[static_cast<std::size_t>(j)] = screlu(z);
    }
    const float* w = &net.f3w[b * static_cast<std::size_t>(l2)];
    float out = net.f3b[b];
    for (int i = 0; i < l2; ++i) out += w[i] * h2[static_cast<std::size_t>(i)];
    return static_cast<int>((out + material) * static_cast<float>(params::nnue_scale));
}

// Line control's slice (bit 25), kept in the values: when a pawn or slider
// has changed a line since they were computed, each view not about to be
// rebuilt takes the changed lines' inputs out and in (refresh_view() adds a
// rebuilt view's whole set). Out of line, so that evaluate() of a net
// without it is as before (inlined, it cost every net's evaluation about 20
// instructions).
[[gnu::noinline]] static void catch_up_lines(Accumulator& acc, const Position& pos) {
    const pairfeat::LineState now = pairfeat::line_state(pos);
    if (now == acc.lines) return;
    pairfeat::LineChanges changes;  // both views' at once (a stale view's are left unused)
    pairfeat::line_changes(acc.lines, now, {view_key(Color::White, acc.king[0]).flip, view_key(Color::Black, acc.king[1]).flip},
                           changes);
    for (std::size_t c = 0; c < 2; ++c)
        if (!acc.stale[c]) apply_line_columns(acc.v[c].data(), changes.out[c], changes.n_out[c], changes.in[c], changes.n_in[c]);
    acc.lines = now;
}

// Family E's slice (bit 28), kept in the values as line control's is: the
// squares that changed state since they were computed (a few a move: the
// moved piece's attacks, the lines it opened or closed), out of their old
// state's input and into the new one's in each view not about to be rebuilt.
[[gnu::noinline]] static void catch_up_empty(Accumulator& acc, const Position& pos) {
    std::array<Bitboard, 3> now;
    sqfeat::empty_control(pos, now);
    if (now == acc.empty) return;
    for (int view = 0; view < 2; ++view) {
        const auto c = static_cast<std::size_t>(view);
        if (acc.stale[c]) continue;
        const Color v = static_cast<Color>(view);
        const int flip = view_key(v, acc.king[c]).flip;
        std::array<Bitboard, 3> gone, came;
        for (int k = 0; k < 3; ++k) {
            gone[k] = acc.empty[k] & ~now[k];
            came[k] = now[k] & ~acc.empty[k];
        }
        std::uint32_t subs[3 * 64], adds[3 * 64];
        const int n_sub = sqfeat::empty_control_inputs(gone, v, flip, subs);
        const int n_add = sqfeat::empty_control_inputs(came, v, flip, adds);
        apply_empty_columns(acc.v[c].data(), subs, n_sub, adds, n_add);
    }
    acc.empty = now;
}

// The extra inputs that changed since a view's values were computed: out
// with the old, in with the new (the lists are ascending), their columns
// gathered and applied in one pass over the values (apply_extra_columns();
// a pass a column before 11-15). Out of line, as catch_up_lines() is: only
// networks with extra families come here.
[[gnu::noinline]] static void catch_up_extras(const Position& pos, Accumulator& acc, int view) {
    const auto c = static_cast<std::size_t>(view);
    const Color v = static_cast<Color>(view);
    static_assert(MAX_EXTRA_INPUTS == pairfeat::MAX_ACTIVE + sqfeat::MAX_ACTIVE + sqfeat::PIECE_STATE_MAX + sqfeat::RELATION_MAX +
                                          sqfeat::ATTACK_STATE_MAX);
    std::uint32_t now[MAX_EXTRA_INPUTS];
    const int flip = view_key(v, acc.king[c]).flip;
#ifdef FUNCOMP_RELPROFILE
    const std::uint64_t t0 = __rdtsc();
#endif
    const int n = extra_inputs(pos, v, flip, now, true, &acc.extras->rel_void[c]);
#ifdef FUNCOMP_RELPROFILE
    const std::uint64_t t1 = __rdtsc();
    ++column_profile.calls;
#endif
    ExtraLists& x = *acc.extras;
    const std::uint32_t* was = x.v[c].data();
    const int m = x.n[c];
    std::int16_t* a = acc.v[c].data();
    const std::int16_t* subs[EXTRA_BATCH];
    const std::int16_t* adds[EXTRA_BATCH];
    int n_sub = 0, n_add = 0;
    int i = 0, j = 0;
    const bool counted = net.relations && !direct_by_board();  // relr-cells: the inputs that left or came
    const std::size_t rb = relation_base(), rs = static_cast<std::size_t>(sqfeat::relation_size(net.relations));
    while (i < m || j < n) {
        if (j == n || (i < m && was[i] < now[j])) {
            if (counted) count_cell(cell_counts.catchups, was[i], rb, rs);
#ifdef FUNCOMP_RELPROFILE
            column_profile.touch(was[i]);
#endif
            subs[n_sub++] = column(net.extra_base + was[i++]);
        } else if (i == m || now[j] < was[i]) {
            if (counted) count_cell(cell_counts.catchups, now[j], rb, rs);
#ifdef FUNCOMP_RELPROFILE
            column_profile.touch(now[j]);
#endif
            adds[n_add++] = column(net.extra_base + now[j++]);
        } else ++i, ++j;
        if (n_sub == EXTRA_BATCH || n_add == EXTRA_BATCH) {
            apply_extra_columns(a, subs, n_sub, adds, n_add, net.hidden);
            n_sub = n_add = 0;
        }
    }
    if (direct_by_board() && !relations_recorded()) {
        // Family R's direct relations: one walk over the board's list the values include and the position's (both
        // ascending); only the relations that left or came are numbered for this view.
        const sqfeat::RelationPairs& cur = *relation_pairs_of(pos);
        sqfeat::RelationList& kept = x.rel[c];
        const std::size_t base = net.extra_base + relation_base();
        const auto col = [&](std::uint32_t pair) { return column(base + sqfeat::relation_input(pair, net.relations, v, flip)); };
        const bool drops = sqfeat::cell_drop_any;  // RelationDrop's cells have no column, as in the lists
        int p = 0, q = 0;
        bool changed = false;
        while (p < kept.n || q < cur.n) {
            const std::uint32_t o = p < kept.n ? kept.v[static_cast<std::size_t>(p)] : ~std::uint32_t{0};
            const std::uint32_t w = q < cur.n ? cur.v[static_cast<std::size_t>(q)] : ~std::uint32_t{0};
            if (o == w) {
                ++p, ++q;
                continue;
            }
            changed = true;
            if (o < w) {
                if (!drops || !sqfeat::direct_dropped(o, net.relations)) subs[n_sub++] = col(o);
                ++p;
            } else {
                if (!drops || !sqfeat::direct_dropped(w, net.relations)) adds[n_add++] = col(w);
                ++q;
            }
            if (n_sub == EXTRA_BATCH || n_add == EXTRA_BATCH) {
                apply_extra_columns(a, subs, n_sub, adds, n_add, net.hidden);
                n_sub = n_add = 0;
            }
        }
        if (changed) {
            kept.n = cur.n;
            std::copy_n(cur.v.begin(), cur.n, kept.v.begin());
        }
    }
    if (n_sub || n_add) apply_extra_columns(a, subs, n_sub, adds, n_add, net.hidden);
#ifdef FUNCOMP_RELPROFILE
    const std::uint64_t t2 = __rdtsc();
    column_profile.find += t1 - t0;
    column_profile.apply += t2 - t1;
#endif
    std::copy_n(now, n, x.v[c].begin());
    x.n[c] = static_cast<std::uint16_t>(n);
}

// A flat network's output with the ramps (activation 2): each value x
// clipped to [0, QA], its ramps clamp(3x - k QA, 0, QA) times their weights,
// summed exactly in integers (the AVX2 path's int32 lanes can't overflow:
// ramps_simd's |w| <= 1024, and at most 2 x 3 x MAX_HIDDEN / 16 multiply-adds
// of two products a lane), then from QA x QB_RAMPS to QA x QB. `pu`, `pt`:
// each side's pawn-only share, added as the values are read (the AVX2 path
// only; null elsewhere, the caller adds them first).
static int ramps_output(const std::int16_t* us, const std::int16_t* them, const std::int16_t* pu, const std::int16_t* pt,
                        int bucket, float material) {
    const int h = net.hidden;
    const std::int16_t* w = net.l1w.data() + static_cast<std::size_t>(bucket) * 2 * RAMPS * static_cast<std::size_t>(h);
    std::int64_t sum = 0;
#if defined(__AVX2__)
    if (net.ramps_simd) {
        const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
        const auto load = [](const std::int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
        __m256i acc = zero;
        // As the flat output's (evaluate()): with the pawn-only shares compiled apart from the loop without them.
        const auto views = [&](auto pawns) {
            for (int side = 0; side < 2; ++side) {
                const std::int16_t* v = side ? them : us;
                const std::int16_t* p = side ? pt : pu;
                const std::int16_t* ws = w + side * RAMPS * h;
                for (int i = 0; i < h; i += 16) {
                    __m256i in = load(v + i);
                    if constexpr (decltype(pawns)::value)
                        if (p) in = _mm256_add_epi16(in, load(p + i));
                    const __m256i x = _mm256_min_epi16(_mm256_max_epi16(in, zero), qa);
                    const __m256i x3 = _mm256_add_epi16(_mm256_add_epi16(x, x), x);
                    for (int k = 0; k < RAMPS; ++k) {
                        const __m256i r = _mm256_min_epi16(_mm256_max_epi16(_mm256_sub_epi16(x3, _mm256_set1_epi16(static_cast<std::int16_t>(k * QA))), zero), qa);
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(r, load(ws + k * h + i)));
                    }
                }
            }
        };
        if (pu || pt) views(std::true_type{});
        else views(std::false_type{});
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
        for (const std::int32_t l : lanes) sum += l;
    } else
#endif
    {
        (void)pu, (void)pt;  // null here: the caller added them
        for (int side = 0; side < 2; ++side) {
            const std::int16_t* v = side ? them : us;
            const std::int16_t* ws = w + side * RAMPS * h;
            for (int i = 0; i < h; ++i) {
                const int x = std::clamp<int>(v[i], 0, QA);
                for (int k = 0; k < RAMPS; ++k) sum += std::int64_t{std::clamp(3 * x - k * QA, 0, QA)} * ws[k * h + i];
            }
        }
    }
    const std::int64_t out = sum / (QB_RAMPS / QB) + net.l1b[static_cast<std::size_t>(bucket)] +
                             (net.m1 || net.tb ? std::llround(static_cast<double>(material) * QA * QB) : 0);
    return static_cast<int>(out * params::nnue_scale / (QA * QB));
}

int evaluate(Accumulator& acc, const Position& pos, RefreshCache* cache) {
#ifdef EVAL_COUNT
    eval_count::evaluated(pos);
#endif
    if (net.lc) catch_up_lines(acc, pos);  // line control's slice (bit 25)
    if (net.es) catch_up_empty(acc, pos);  // family E's slice (bit 28)
    for (int view = 0; view < 2; ++view) {
        const auto c = static_cast<std::size_t>(view);
        // A king-state (or bare king-state) view whose block changed is rebuilt for its new one.
        if (!acc.stale[c] && (net.king_state || net.king_location || net.queens || net.king_pair) && acc.recheck[c]) {
            if (view_block(pos, view) != acc.bucket[c]) acc.stale[c] = true;
            else acc.recheck[c] = false;
        }
        if (acc.stale[c]) refresh_view(pos, acc, view, cache);
        else if (acc.extras && (net.pair_families || net.square_families || net.piece_states || net.relations || net.attack_states))
            catch_up_extras(pos, acc, view);
    }
    const int h = net.hidden;
    const Color stm = pos.side_to_move();
    const std::int16_t* us = acc.v[static_cast<std::size_t>(stm)].data();
    const std::int16_t* them = acc.v[static_cast<std::size_t>(opposite(stm))].data();
    if (acc.extras && (acc.extras->rel_void[0] || acc.extras->rel_void[1])) [[unlikely]] {
        // The hybrid path's empty block: the values without the board's direct relations, in copies (the values
        // themselves stay as their updates expect). Never in practice: the other families past 256 inputs a view.
        static thread_local std::array<std::array<std::int16_t, MAX_HIDDEN>, 2> bare;
        static thread_local sqfeat::RelationPairs all;
        sqfeat::relation_pairs(pos, net.relations, all);
        const std::size_t base = net.extra_base + relation_base();
        for (int view = 0; view < 2; ++view) {
            const auto c = static_cast<std::size_t>(view);
            if (!acc.extras->rel_void[c]) continue;
            const Color v = static_cast<Color>(view);
            const int flip = view_key(v, acc.king[c]).flip;
            std::copy_n(acc.v[c].begin(), h, bare[c].begin());
            for (int k = 0; k < all.n; ++k) {
                const std::uint32_t pair = all.v[static_cast<std::size_t>(k)];
                if (!sqfeat::direct_dropped(pair, net.relations))
                    add_column(bare[c].data(), base + sqfeat::relation_input(pair, net.relations, v, flip), -1);
            }
            (v == stm ? us : them) = bare[c].data();
        }
    }
    // The pawn-only share (predicates, control map), from the cache, added
    // to both views: by the AVX2 or NEON path as it reads them (no copies: the
    // layered net's since 2026-10-18, a flat net's output and ramps since
    // 10-31), else into copies first.
    alignas(64) std::array<std::int16_t, MAX_HIDDEN> us_pawns, them_pawns;
    const std::int16_t* pu = nullptr;
    const std::int16_t* pt = nullptr;
    if (net.pawn_share) {
        const std::array<int, 2> flips{view_key(Color::White, acc.king[0]).flip, view_key(Color::Black, acc.king[1]).flip};
        const std::int16_t* shares = pawn_shares(pos, flips, cache);
        const std::int16_t* share_us = shares + (stm == Color::White ? 0 : pawn_stride());
        const std::int16_t* share_them = shares + (stm == Color::White ? pawn_stride() : 0);
        const int from_i = net.ps ? net.ls + net.es + net.lc : 0;  // the pawn slice's neurons, or every value
        const int to_i = net.ps ? from_i + net.ps : h;
        const auto add_pawns = [&](const std::int16_t* from, const std::int16_t* p, std::int16_t* to) {
            for (int i = 0; i < h; ++i)
                to[i] = static_cast<std::int16_t>(from[i] + (i >= from_i && i < to_i ? p[i - from_i] : 0));
        };
#if defined(__AVX2__)
        const bool fused = !net.pawn_copies && (net.layer1 ? !params::nnue_layer_float && (h / 2) % 32 == 0
                                                           : net.ramps ? net.ramps_simd : net.simd_output);
#elif defined(FUNCOMP_NEON)
        const bool fused = !net.pawn_copies && (net.layer1 ? !params::nnue_layer_float && (h / 2) % 32 == 0
                                                           : !net.ramps && net.simd_output);  // NEON's ramps are the plain loop
#else
        const bool fused = false;
#endif
        if (fused) {
            pu = share_us;
            pt = share_them;
        } else {
            add_pawns(us, share_us, us_pawns.data());
            add_pawns(them, share_them, them_pawns.data());
            us = us_pawns.data();
            them = them_pawns.data();
        }
    }
    // Family L at each evaluation (bit 20 in the whole first layer, bit 24 in
    // its slice): its pieces found once for both views, each view's columns
    // (none in most positions) listed. The layered net's AVX2 and NEON paths
    // add them as layer1 reads the values; elsewhere they go into a copy of
    // the view's values, the pawn share folded in first if there is one.
    // (Kept in the accumulators instead, the inputs changed at 0.9
    // evaluations in 1 and cost more: 10-30, ROADMAP.)
    // Each view's columns (the side to move's first) and the slice's sums: a thread's, not the frame's (a frame
    // this much larger cost every evaluation instructions, with family L or not).
    static thread_local std::array<ThreatColumns, 2> threats;
    alignas(32) static thread_local std::array<std::array<std::int16_t, MAX_HIDDEN / 2>, 2> slice_sums;
    if (net.family_l) {
        Bitboard victims[2][sqfeat::THREATENED_PAIRS];
        sqfeat::threatened(pos, victims);
        Bitboard any = 0;
        for (const auto& side : victims)
            for (const Bitboard v : side) any |= v;
        for (std::size_t s = 0; s < 2; ++s) {
            if (!any) {  // most positions: no column in either view
                threats[s].n = 0;
                continue;
            }
            const Color view = s == 0 ? stm : opposite(stm);
            const int flip = view_key(view, acc.king[static_cast<std::size_t>(view)]).flip;
            std::uint32_t f[sqfeat::SQUARE_MAX];
            ThreatColumns& t = threats[s];
            t.n = sqfeat::threatened_inputs(victims, view, flip, f);
            assert(t.n <= static_cast<int>(t.col.size()));
            if (net.ls) {
                t.width = net.ls;
                if (t.n) {
                    const auto ls = static_cast<std::size_t>(net.ls);
                    std::int16_t* sum = slice_sums[s].data();
                    std::copy_n(&net.lsw[f[0] * ls], ls, sum);
                    for (int i = 1; i < t.n; ++i) {
                        const std::int16_t* c = &net.lsw[f[i] * ls];
                        for (std::size_t j = 0; j < ls; ++j) sum[j] = static_cast<std::int16_t>(sum[j] + c[j]);
                    }
                    t.col[0] = sum;
                    t.n = 1;
                }
            } else {
                t.width = h;
                for (int i = 0; i < t.n; ++i) t.col[static_cast<std::size_t>(i)] = column(net.threat_base + f[i]);
            }
        }
#if defined(__AVX2__) || defined(FUNCOMP_NEON)
        const bool fused = net.layer1 && !params::nnue_layer_float && (h / 2) % 32 == 0;  // multi_layer's fused paths
#else
        const bool fused = false;
#endif
        const auto add = [&](ThreatColumns& t, const std::int16_t*& v, const std::int16_t*& p, std::int16_t* copy) {
            if (!t.n) return;
            if (v != copy) {
                if (p) {
                    for (int i = 0; i < h; ++i) copy[i] = static_cast<std::int16_t>(v[i] + p[i]);
                } else {
                    std::memcpy(copy, v, sizeof(std::int16_t) * static_cast<std::size_t>(h));
                }
                v = copy;
                p = nullptr;
            }
            for (int k = 0; k < t.n; ++k) {
                const std::int16_t* c = t.col[static_cast<std::size_t>(k)];
                for (int i = 0; i < t.width; ++i) copy[i] = static_cast<std::int16_t>(copy[i] + c[i]);
            }
            t.n = 0;
        };
        if (!fused) {
            add(threats[0], us, pu, us_pawns.data());
            add(threats[1], them, pt, them_pawns.data());
        }
    }
    const int bucket = output_bucket(pos);
    // The material network's M (0 without one), in output units.
    float material = 0.0f;
    if (net.m1) {
        if (!acc.material_known) {
            assert(acc.material_signature == material_signature(pos));
            acc.material = material_white(acc.material_signature, cache);
            acc.material_known = true;
        }
        material = material_term(pos, acc.material);
    }
    if (net.tb) material += threat_block_share(pos, acc, stm, bucket);
    if (net.layer1)
        return net.family_l ? multi_layer<true>(us, them, pu, pt, threats.data(), bucket, material)
                            : multi_layer<false>(us, them, pu, pt, nullptr, bucket, material);
    if (net.ramps) return ramps_output(us, them, pu, pt, bucket, material);
    const std::int16_t* w = net.l1w.data() + static_cast<std::size_t>(bucket) * 2 * static_cast<std::size_t>(h);
    std::int64_t sum = 0;
#if defined(__AVX2__)
    if (net.simd_output) {
        const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(QA);
        const auto load = [](const std::int16_t* p) {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        };
        __m256i sum_us = zero, sum_them = zero;
        // With the pawn-only shares, each value with its view's added as it is read (the int16 sums of the
        // copies); compiled apart from the loop without them, which stays as it was.
        const auto views = [&](auto pawns) {
            const auto value = [&](const std::int16_t* v, const std::int16_t* p, int i) {
                if constexpr (decltype(pawns)::value) return p ? _mm256_add_epi16(load(v + i), load(p + i)) : load(v + i);
                else return load(v + i);
            };
            for (int i = 0; i < h; i += 16) {
                const __m256i x = _mm256_min_epi16(_mm256_max_epi16(value(us, pu, i), zero), qa);
                const __m256i y = _mm256_min_epi16(_mm256_max_epi16(value(them, pt, i), zero), qa);
                // x * w fits in 16 bits; madd then multiplies by x again and adds
                // neighbouring pairs into 32-bit lanes: x * x * w, exactly.
                sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(x, load(w + i)), x));
                sum_them = _mm256_add_epi32(sum_them,
                                            _mm256_madd_epi16(_mm256_mullo_epi16(y, load(w + h + i)), y));
            }
        };
        if (pu || pt) views(std::true_type{});
        else views(std::false_type{});
        alignas(32) std::int32_t lanes[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum_us);
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 8), sum_them);
        for (const std::int32_t l : lanes) sum += l;
    } else
#elif defined(FUNCOMP_NEON)
    if (net.simd_output) {
        const int16x8_t zero = vdupq_n_s16(0), qa = vdupq_n_s16(QA);
        // Eight int32 lanes a side, as AVX2's, so no lane sums more products than there: x * w fits in 16 bits
        // (simd_output), and the widening multiply-add by x again gives x * x * w, exactly.
        int32x4_t us_lo = vdupq_n_s32(0), us_hi = us_lo, them_lo = us_lo, them_hi = us_lo;
        // The pawn-only shares as on AVX2: added as the values are read, the loop without them apart.
        const auto views = [&](auto pawns) {
            const auto value = [&](const std::int16_t* v, const std::int16_t* p, int i) {
                if constexpr (decltype(pawns)::value) return p ? vaddq_s16(vld1q_s16(v + i), vld1q_s16(p + i)) : vld1q_s16(v + i);
                else return vld1q_s16(v + i);
            };
            for (int i = 0; i < h; i += 8) {
                const int16x8_t x = vminq_s16(vmaxq_s16(value(us, pu, i), zero), qa);
                const int16x8_t y = vminq_s16(vmaxq_s16(value(them, pt, i), zero), qa);
                const int16x8_t xw = vmulq_s16(x, vld1q_s16(w + i)), yw = vmulq_s16(y, vld1q_s16(w + h + i));
                us_lo = vmlal_s16(us_lo, vget_low_s16(xw), vget_low_s16(x));
                us_hi = vmlal_high_s16(us_hi, xw, x);
                them_lo = vmlal_s16(them_lo, vget_low_s16(yw), vget_low_s16(y));
                them_hi = vmlal_high_s16(them_hi, yw, y);
            }
        };
        if (pu || pt) views(std::true_type{});
        else views(std::false_type{});
        sum =vaddlvq_s32(us_lo) + vaddlvq_s32(us_hi) + vaddlvq_s32(them_lo) + vaddlvq_s32(them_hi);
    } else
#endif
    if (net.small_output) {
        // In 32 bits over chunks of 32 (see small_output), which vectorizes.
        for (int start = 0; start < h; start += 32) {
            const int end = std::min(start + 32, h);
            std::int32_t part = 0;
            for (int i = start; i < end; ++i) {
                const std::int32_t x = std::clamp<std::int32_t>(us[i], 0, QA);
                const std::int32_t y = std::clamp<std::int32_t>(them[i], 0, QA);
                part += x * x * w[i] + y * y * w[h + i];
            }
            sum += part;
        }
    } else {
        for (int i = 0; i < h; ++i) {
            const std::int64_t x = std::clamp<int>(us[i], 0, QA), y = std::clamp<int>(them[i], 0, QA);
            sum += x * x * w[i] + y * y * w[h + i];
        }
    }
    // Quantisation: QA x QA x QB on the products, QA x QB on the bias.
    const std::int64_t out = sum / QA + net.l1b[static_cast<std::size_t>(bucket)] +
                             (net.m1 || net.tb ? std::llround(static_cast<double>(material) * QA * QB) : 0);
    return static_cast<int>(out * params::nnue_scale / (QA * QB));
}

int evaluate(const Position& pos) {
    static thread_local Accumulator acc;
    static thread_local ExtraLists extras;
    acc.extras = &extras;
    refresh(pos, acc);
    return evaluate(acc, pos);
}

bool has_empty_slice() { return net.es != 0; }

// Research (test 198): a fresh refresh, then the dropped squares' family E inputs taken out of each view's values.
// acc.empty keeps the full sets, so evaluate()'s catch-up finds nothing changed and leaves them out.
int evaluate_without_empty(const Position& pos, const std::array<Bitboard, 3>& drop) {
    static thread_local Accumulator acc;
    static thread_local ExtraLists extras;
    acc.extras = &extras;
    refresh(pos, acc);
    if (net.es) {
        std::array<Bitboard, 3> gone;
        for (int k = 0; k < 3; ++k) gone[k] = acc.empty[k] & drop[k];
        for (int view = 0; view < 2; ++view) {
            const auto c = static_cast<std::size_t>(view);
            const Color v = static_cast<Color>(view);
            std::uint32_t subs[3 * 64];
            const int n = sqfeat::empty_control_inputs(gone, v, view_key(v, acc.king[c]).flip, subs);
            if (n) apply_empty_columns(acc.v[c].data(), subs, n, nullptr, 0);
        }
    }
    return evaluate(acc, pos);
}

void dump_layer1_inputs(std::FILE* f) { input_dump = f; }

std::string evaluation_path() {
#if defined(__AVX2__)
    constexpr bool vector = true;
    const std::string isa = "AVX2";
#elif defined(FUNCOMP_NEON)
    constexpr bool vector = true;
    const std::string isa = "NEON";
#else
    constexpr bool vector = false;
    const std::string isa;
#endif
#if (defined(__AVX2__) && defined(__FMA__)) || defined(FUNCOMP_NEON)
    constexpr bool fma = true;
#else
    constexpr bool fma = false;
#endif
    const std::string material =
        (net.m1 ? ", material " + std::to_string(net.m1) + "," + std::to_string(net.m2) + " (float, cached by material)" : "") +
        (net.tb ? ", family L in a side block of " + std::to_string(net.tb) + " (int16)" : "") +
        (net.ls ? ", family L in a slice of the first layer, " + std::to_string(net.ls) + " wide" : "") +
        (net.lc ? ", line control in a slice of the first layer, " + std::to_string(net.lc) + " wide" : "");
    if (!net.layer1)
        return std::string("output layer ") + (net.ramps ? "with three ramps, " : "") +
               (net.ramps ? (isa == "AVX2" && net.ramps_simd ? isa : "plain") : vector && net.simd_output ? isa : "plain") + material;
    const int l1 = net.layer1, l2 = net.layer2;
    const bool vector1 = vector && (net.hidden / 2) % 32 == 0;
#if defined(__AVX2__)
    const bool sparse = vector1 && !net.q1s.empty() && (l1 / 8 == 1 || l1 / 8 == 2 || l1 / 8 == 4 || l1 / 8 == 8);
#else
    const bool sparse = false;  // the NEON layer1 is dense
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const std::string madd = " (VNNI)";
#elif defined(FUNCOMP_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const std::string madd = " (dotprod)";
#else
    const std::string madd;
#endif
    return "layers " + std::to_string(l1) + "," + std::to_string(l2) + (net.quadratic ? " (quadratic pairs into layer2)" : net.linear ? " (the linear term into layer2)" : "") +
           ": layer1 int8 " +
           (sparse ? isa + " sparse (nonzero 4-blocks)" + madd : vector1 ? isa + " dense" + madd : "plain") + ", layer2 " +
           (fma && l2 % 8 == 0 && !net.q2s.empty() && (l2 / 8 == 1 || l2 / 8 == 2 || l2 / 8 == 4 || l2 / 8 == 8)
                ? "int8 " + isa + madd
                : fma && l2 % 8 == 0 ? "float " + isa + "/FMA" : "plain float") +
           (params::nnue_layer_float ? " (NnueLayerFloat=1: every layer plain float)" : "") + material;
}

void active_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm) {
    for (int view = 0; view < 2; ++view) {
        const Color v = static_cast<Color>(view);
        std::vector<int>& out = v == pos.side_to_move() ? stm : ntm;
        out.clear();
        const ViewKey key = view_key(v, king_square(pos, view), view_block(pos, view));
        for (int p = WP; p <= BK; ++p)
            for (Bitboard b = pos.pieces(static_cast<Piece>(p)); b; b &= b - 1)
                out.push_back(static_cast<int>(feature(v, key, static_cast<Piece>(p), std::countr_zero(b))));
        std::uint32_t pawn[MAX_PAWN_INPUTS];
        const int np = pawn_inputs(pos, view, key.flip, pawn);
        for (int i = 0; i < np; ++i) out.push_back(static_cast<int>(pawn[i]));
        std::uint32_t extras[MAX_EXTRA_INPUTS];
        const int n = extra_inputs(pos, v, key.flip, extras);
        for (int i = 0; i < n; ++i) out.push_back(static_cast<int>(net.extra_base + extras[i]));
        if (net.threats) {
            Bitboard victims[2][sqfeat::THREATENED_PAIRS];
            sqfeat::threatened(pos, victims);
            const int k = sqfeat::threatened_inputs(victims, v, key.flip, extras);
            for (int i = 0; i < k; ++i) out.push_back(static_cast<int>(net.threat_base + extras[i]));
        }
        if (net.material_inputs) {
            std::uint32_t m[MATERIAL_COUNT_INPUTS];
            const int k = material_columns(material_signature(pos), view, m);
            for (int i = 0; i < k; ++i) out.push_back(static_cast<int>(m[i]));
        }
        std::sort(out.begin(), out.end());
    }
}

void material_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm) {
    const MaterialCounts m = material_counts(material_signature(pos));
    const int us = pos.side_to_move() == Color::White ? 0 : 1;
    int f[MATERIAL_ACTIVE];
    stm.assign(f, f + material_features(m, us, f));
    ntm.assign(f, f + material_features(m, 1 - us, f));
}

void threat_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm) {
    Bitboard victims[2][sqfeat::THREATENED_PAIRS];
    sqfeat::threatened(pos, victims);
    for (int half = 0; half < 2; ++half) {
        const Color view = half == 0 ? pos.side_to_move() : opposite(pos.side_to_move());
        std::uint32_t f[sqfeat::SQUARE_MAX];
        const int n = sqfeat::threatened_inputs(victims, view, view_key(view, king_square(pos, static_cast<int>(view))).flip, f);
        std::vector<int>& out = half == 0 ? stm : ntm;
        out.assign(f, f + n);
        std::sort(out.begin(), out.end());
    }
}

void line_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm) {
    const pairfeat::LineState s = pairfeat::line_state(pos);
    for (int half = 0; half < 2; ++half) {
        const Color view = half == 0 ? pos.side_to_move() : opposite(pos.side_to_move());
        std::uint32_t f[pairfeat::MAX_LINE_INPUTS];
        const int n = pairfeat::line_inputs(s, view, view_key(view, king_square(pos, static_cast<int>(view))).flip, f);
        (half == 0 ? stm : ntm).assign(f, f + n);
    }
}

void pawn_slice_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm) {
    for (int view = 0; view < 2; ++view) {
        const Color v = static_cast<Color>(view);
        std::vector<int>& out = v == pos.side_to_move() ? stm : ntm;
        std::uint32_t f[pawnfeat::MAX_ACTIVE];
        const int k = pawn_slice_inputs(pos, view, view_key(v, king_square(pos, view)).flip, f);
        out.assign(f, f + k);
        std::sort(out.begin(), out.end());
    }
}

void empty_inputs(const Position& pos, std::vector<int>& stm, std::vector<int>& ntm) {
    std::array<Bitboard, 3> sets;
    sqfeat::empty_control(pos, sets);
    for (int half = 0; half < 2; ++half) {
        const Color view = half == 0 ? pos.side_to_move() : opposite(pos.side_to_move());
        std::uint32_t f[sqfeat::EMPTY_CONTROL_MAX];
        const int n = sqfeat::empty_control_inputs(sets, view, view_key(view, king_square(pos, static_cast<int>(view))).flip, f);
        std::vector<int>& out = half == 0 ? stm : ntm;
        out.assign(f, f + n);
        std::sort(out.begin(), out.end());
    }
}


namespace research {

bool cell_prepare(const Position& pos, CellPosition& out) {
    if (!net.relations || direct_by_board() || net.lc || net.es || net.m1 || net.material_inputs) return false;
    static thread_local Accumulator acc;
    static thread_local ExtraLists x;
    acc.extras = &x;
    refresh(pos, acc);
    const auto h = static_cast<std::size_t>(net.hidden);
    out.values.resize(2 * h);
    std::copy_n(acc.v[0].begin(), h, out.values.begin());
    std::copy_n(acc.v[1].begin(), h, out.values.begin() + static_cast<std::ptrdiff_t>(h));
    const std::size_t rb = relation_base(), rs = static_cast<std::size_t>(sqfeat::relation_size(net.relations));
    for (std::size_t c = 0; c < 2; ++c) {
        out.columns[c].clear();
        out.cells[c].clear();
        for (int k = 0; k < x.n[c]; ++k) {
            const std::uint32_t off = x.v[c][static_cast<std::size_t>(k)];
            if (off < rb || off >= rb + rs) continue;
            const int cell = sqfeat::relation_cell(static_cast<std::uint32_t>(off - rb), net.relations);
            if (cell < 0) continue;
            out.columns[c].push_back(static_cast<std::uint32_t>(net.extra_base + off));
            out.cells[c].push_back(static_cast<std::uint8_t>(cell));
        }
    }
    return true;
}

int cell_evaluate(const Position& pos, const std::int16_t* values) {
    static thread_local Accumulator acc;
    static thread_local RefreshCache cache;
    static thread_local std::uint32_t filled = ~std::uint32_t{0};
    if (filled != generation) cache.reset(), filled = generation;
    const auto h = static_cast<std::size_t>(net.hidden);
    std::copy_n(values, h, acc.v[0].begin());
    std::copy_n(values + h, h, acc.v[1].begin());
    for (int view = 0; view < 2; ++view) {
        const auto c = static_cast<std::size_t>(view);
        acc.king[c] = static_cast<std::int8_t>(king_square(pos, view));
        acc.bucket[c] = static_cast<std::int8_t>(view_block(pos, view));
        acc.stale[c] = false;
        acc.recheck[c] = false;
    }
    acc.extras = nullptr;  // the values are taken as they are: nothing caught up
    return evaluate(acc, pos, &cache);
}

void cell_subtract(std::int16_t* values, const CellPosition& p, int cell) {
    const int h = net.hidden;
    for (std::size_t c = 0; c < 2; ++c) {
        const std::int16_t* subs[EXTRA_BATCH];
        int n = 0;
        for (std::size_t k = 0; k < p.cells[c].size(); ++k) {
            if (p.cells[c][k] != cell) continue;
            subs[n++] = column(p.columns[c][k]);
            if (n == EXTRA_BATCH) apply_extra_columns(values + c * static_cast<std::size_t>(h), subs, n, nullptr, 0, h), n = 0;
        }
        if (n) apply_extra_columns(values + c * static_cast<std::size_t>(h), subs, n, nullptr, 0, h);
    }
}

const std::array<std::uint64_t, sqfeat::RELATION_CELLS>& cell_catchups() { return cell_counts.catchups; }
const std::array<std::uint64_t, sqfeat::RELATION_CELLS>& cell_refreshes() { return cell_counts.refreshes; }

}  // namespace research

}  // namespace nnue
