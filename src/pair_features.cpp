#include "pair_features.h"
#include "attacks.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>

namespace pairfeat {

namespace {

using Index = std::array<std::array<std::int16_t, 64>, 64>;

struct Tables {
    Index knight, ortho, diag, file;
    std::array<std::array<std::uint8_t, 2>, KNIGHT_PAIRS> knight_squares;
    Tables() {
        // Unordered pairs passing `test`, by lower square then higher.
        const auto number = [](Index& t, auto&& test) {
            for (auto& row : t) row.fill(-1);
            int n = 0;
            for (int a = 0; a < 64; ++a)
                for (int b = a + 1; b < 64; ++b)
                    if (test(a, b)) {
                        t[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = static_cast<std::int16_t>(n);
                        t[static_cast<std::size_t>(b)][static_cast<std::size_t>(a)] = static_cast<std::int16_t>(n);
                        ++n;
                    }
        };
        number(knight, [](int a, int b) { return (knight_attacks(a) & bit(b)) != 0; });
        number(ortho, [](int a, int b) { return file_of(a) == file_of(b) || rank_of(a) == rank_of(b); });
        number(diag, [](int a, int b) {
            return std::abs(file_of(a) - file_of(b)) == std::abs(rank_of(a) - rank_of(b));
        });
        for (int a = 0; a < 64; ++a)
            for (int b = a + 1; b < 64; ++b) {
                const int k = knight[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
                if (k >= 0)
                    knight_squares[static_cast<std::size_t>(k)] = {static_cast<std::uint8_t>(a),
                                                                   static_cast<std::uint8_t>(b)};
            }
        // Ordered (slider, pawn) pairs, by slider square then pawn square.
        for (auto& row : file) row.fill(-1);
        int n = 0;
        for (int s = 0; s < 64; ++s)
            for (int p = 0; p < 64; ++p)
                if (p != s && file_of(p) == file_of(s) && rank_of(p) >= 1 && rank_of(p) <= 6)
                    file[static_cast<std::size_t>(s)][static_cast<std::size_t>(p)] = static_cast<std::int16_t>(n++);
    }
};

const Tables& tables() {
    static const Tables t;
    return t;
}

int at(const Index& t, int a, int b) { return t[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)]; }

int own_square(Color view, int square) { return view == Color::White ? square : square ^ 56; }

// Line control's diagonals of length 3 or more: 0-10 a1-h8-wise (file -
// rank + 7 from 2 to 12), 11-21 a8-h1-wise (file + rank from 2 to 12).
Bitboard diagonal_mask(int d) {
    static const std::array<Bitboard, 22> masks = [] {
        std::array<Bitboard, 22> m{};
        for (int s = 0; s < 64; ++s) {
            const int a = file_of(s) - rank_of(s) + 7, b = file_of(s) + rank_of(s);
            if (a >= 2 && a <= 12) m[static_cast<std::size_t>(a - 2)] |= bit(s);
            if (b >= 2 && b <= 12) m[static_cast<std::size_t>(11 + b - 2)] |= bit(s);
        }
        return m;
    }();
    return masks[static_cast<std::size_t>(d)];
}

// Line control's tables, built once: each square's diagonals of length 3 or
// more (bits of the numbering), and each diagonal of a view (Black's board
// flipped, then mirrored left-right when flip is 7) as White's diagonal and
// back. A diagonal maps onto a diagonal: its squares mapped give the mask.
struct LineTables {
    std::array<std::uint32_t, 64> square_diagonals{};
    std::array<std::array<std::array<std::int8_t, 22>, 2>, 2> absolute{}, in_view{};  // [Black][mirrored][diagonal]
};
const LineTables line_tables = [] {
    LineTables t;
    for (int d = 0; d < 22; ++d)
        for (Bitboard m = diagonal_mask(d); m; m &= m - 1)
            t.square_diagonals[static_cast<std::size_t>(std::countr_zero(m))] |= 1u << d;
    for (int black = 0; black < 2; ++black)
        for (int mirrored = 0; mirrored < 2; ++mirrored)
            for (int v = 0; v < 22; ++v) {
                Bitboard mask = 0;
                for (Bitboard b = diagonal_mask(v); b; b &= b - 1)
                    mask |= bit(std::countr_zero(b) ^ (mirrored ? 7 : 0) ^ (black ? 56 : 0));
                for (int a = 0; a < 22; ++a)
                    if (diagonal_mask(a) == mask) {
                        t.absolute[static_cast<std::size_t>(black)][static_cast<std::size_t>(mirrored)][static_cast<std::size_t>(v)] =
                            static_cast<std::int8_t>(a);
                        t.in_view[static_cast<std::size_t>(black)][static_cast<std::size_t>(mirrored)][static_cast<std::size_t>(a)] =
                            static_cast<std::int8_t>(v);
                    }
            }
    return t;
}();

// Squares above `a` (for counting each unordered pair once).
Bitboard above(int a) { return ~((Bitboard{1} << a << 1) - 1); }

}  // namespace

int knight_pair_index(int a, int b) { return at(tables().knight, a, b); }
int ortho_pair_index(int a, int b) { return at(tables().ortho, a, b); }
int diag_pair_index(int a, int b) { return at(tables().diag, a, b); }
int file_pair_index(int slider, int pawn) { return at(tables().file, slider, pawn); }

void knight_pair_squares(int index, int& a, int& b) {
    const auto& s = tables().knight_squares[static_cast<std::size_t>(index)];
    a = s[0];
    b = s[1];
}

int knight_pairs(Bitboard white, Bitboard black, std::uint16_t* out) {
    int n = 0;
    for (int colour = 0; colour < 2; ++colour) {
        const Bitboard knights = colour == 0 ? white : black;
        for (Bitboard b = knights; b; b &= b - 1) {
            const int a = std::countr_zero(b);
            for (Bitboard m = knight_attacks(a) & knights & above(a); m; m &= m - 1)
                if (n < FAMILY_MAX)
                    out[n++] = static_cast<std::uint16_t>(colour * KNIGHT_PAIRS +
                                                          knight_pair_index(a, std::countr_zero(m)));
        }
    }
    return n;
}

int block_size(unsigned families) {
    return (families & KnightPairs ? KNIGHT_FEATURES : 0) + (families & SliderPairs ? SLIDER_FEATURES : 0) +
           (families & SliderPawn ? SLIDER_PAWN_FEATURES : 0) + (families & ConnectedPairs ? SLIDER_FEATURES : 0) +
           (families & LineControl ? LINE_FEATURES : 0);
}

int inputs(const Position& pos, unsigned families, Color view, int flip, std::uint32_t* out) {
    int n = 0, offset = 0;
    const int us = static_cast<int>(view);
    const auto sq = [&](int s) { return own_square(view, s) ^ flip; };
    // One family's inputs, or none past its bound.
    const auto family = [&](auto&& each) {
        const int first = n;
        bool full = false;
        each([&](int input) {
            if (n - first == FAMILY_MAX) full = true;
            else out[n++] = static_cast<std::uint32_t>(offset + input);
        });
        if (full) n = first;
    };

    if (families & KnightPairs) {
        family([&](auto&& add) {
            for (int c = 0; c < 2; ++c) {
                const Bitboard knights = pos.pieces(c == 0 ? WN : BN);
                for (Bitboard b = knights; b; b &= b - 1) {
                    const int a = std::countr_zero(b);
                    for (Bitboard m = knight_attacks(a) & knights & above(a); m; m &= m - 1)
                        add((c != us) * KNIGHT_PAIRS + knight_pair_index(sq(a), sq(std::countr_zero(m))));
                }
            }
        });
        offset += KNIGHT_FEATURES;
    }

    // Slider pairs (B), and connected ones (D) below: every pair of sliders
    // sharing a line both move along, `connected` only with nothing between.
    struct Slider {
        int board_sq, sq, other, queen;
        bool orth, diag;
    };
    std::array<Slider, 64> s;
    int count = 0;
    if (families & (SliderPairs | ConnectedPairs))
        for (const Piece p : {WB, WR, WQ, BB, BR, BQ}) {
            const int t = type_of(p);
            for (Bitboard b = pos.pieces(p); b; b &= b - 1) {
                const int at = std::countr_zero(b);
                s[static_cast<std::size_t>(count++)] = {at, sq(at), (p < BP ? 0 : 1) != us, t == 4, t != 2, t != 3};
            }
        }
    const auto slider_pairs = [&](bool connected) {
        family([&](auto&& add) {
            for (int i = 0; i < count; ++i)
                for (int j = i + 1; j < count; ++j) {
                    Slider lo = s[static_cast<std::size_t>(i)], hi = s[static_cast<std::size_t>(j)];
                    if (connected && (squares_between(lo.board_sq, hi.board_sq) & pos.occupied())) continue;
                    if (lo.sq > hi.sq) std::swap(lo, hi);
                    const int kind = (lo.other * 2 + hi.other) * 4 + lo.queen * 2 + hi.queen;
                    const int o = ortho_pair_index(lo.sq, hi.sq);
                    const int d = diag_pair_index(lo.sq, hi.sq);
                    if (o >= 0 && lo.orth && hi.orth) add(kind * ORTHO_PAIRS + o);
                    else if (d >= 0 && lo.diag && hi.diag) add(16 * ORTHO_PAIRS + kind * DIAG_PAIRS + d);
                }
        });
        offset += SLIDER_FEATURES;
    };
    if (families & SliderPairs) slider_pairs(false);

    if (families & SliderPawn) {
        const Bitboard pawns = pos.pieces(WP) | pos.pieces(BP);
        family([&](auto&& add) {
            for (const Piece p : {WR, WQ, BR, BQ})
                for (Bitboard b = pos.pieces(p); b; b &= b - 1) {
                    const int sl = std::countr_zero(b);
                    const int kind = ((p < BP ? 0 : 1) != us) * 2 + (type_of(p) == 4);
                    for (Bitboard q = pawns & (FILE_A_BB << file_of(sl)); q; q &= q - 1) {
                        const int ps = std::countr_zero(q);
                        const int pawn_other = (pos.piece_at(ps) == WP ? 0 : 1) != us;
                        add((kind * 2 + pawn_other) * FILE_PAIRS + file_pair_index(sq(sl), sq(ps)));
                    }
                }
        });
        offset += SLIDER_PAWN_FEATURES;
    }

    if (families & ConnectedPairs) slider_pairs(true);

    if (families & LineControl) {
        std::uint32_t lines[MAX_LINE_INPUTS];
        const int k = line_inputs(line_state(pos), view, flip, lines);
        family([&](auto&& add) {
            for (int i = 0; i < k; ++i) add(static_cast<int>(lines[i]));
        });
        offset += LINE_FEATURES;
    }

    std::sort(out, out + n);
    return n;
}

LineState line_state(const Position& pos) {
    // A side's pieces folded onto rank 1 give its files, onto file a (then
    // gathered into a byte) its ranks.
    const auto files = [](Bitboard b) {
        b |= b >> 32;
        b |= b >> 16;
        b |= b >> 8;
        return static_cast<std::uint8_t>(b);
    };
    const auto ranks = [](Bitboard b) {
        b = (b | b >> 4) & 0x0F0F0F0F0F0F0F0FULL;
        b = (b | b >> 2) & 0x0303030303030303ULL;
        b = (b | b >> 1) & 0x0101010101010101ULL;
        return static_cast<std::uint8_t>((b * 0x0102040810204080ULL) >> 56);
    };
    const auto& diagonals = line_tables.square_diagonals;
    LineState s;
    for (int c = 0; c < 2; ++c) {
        const Color side = static_cast<Color>(c);
        const Bitboard pawns = pos.pieces(side == Color::White ? WP : BP);
        const Bitboard queens = pos.pieces(side == Color::White ? WQ : BQ);
        const Bitboard majors = pos.pieces(side == Color::White ? WR : BR) | queens;
        s.pawns[static_cast<std::size_t>(c)] = files(pawns);
        s.majors[static_cast<std::size_t>(c)] = files(majors);
        s.rank_majors[static_cast<std::size_t>(c)] = ranks(majors);
        for (Bitboard b = pos.pieces(side == Color::White ? WB : BB) | queens; b; b &= b - 1)
            s.diags[static_cast<std::size_t>(c)] |= diagonals[static_cast<std::size_t>(std::countr_zero(b))];
        for (Bitboard b = pawns; b; b &= b - 1) s.diag_pawns |= diagonals[static_cast<std::size_t>(std::countr_zero(b))];
    }
    return s;
}

namespace {
// One line's input in a view, or -1 when it has none: a file (open, or with
// a major), a rank (with a major), a diagonal (with a bishop or queen).
// `x`, `y`, `d` the line in the view's numbering, `f`, `r`, `a` in White's.
int file_input(const LineState& s, std::size_t us, int x, int f) {
    const unsigned ps = ((s.pawns[us] >> f & 1u) << 1) | (s.pawns[1 - us] >> f & 1u);
    const unsigned ms = ((s.majors[us] >> f & 1u) << 1) | (s.majors[1 - us] >> f & 1u);
    return ms || ps == 0 ? static_cast<int>(x * 16 + ps * 4 + ms) : -1;
}
int rank_input(const LineState& s, std::size_t us, int y, int r) {
    const unsigned ms = ((s.rank_majors[us] >> r & 1u) << 1) | (s.rank_majors[1 - us] >> r & 1u);
    return ms ? static_cast<int>(128 + y * 4 + ms) : -1;
}
int diagonal_input(const LineState& s, std::size_t us, int d, int a) {
    const unsigned ds = ((s.diags[us] >> a & 1u) << 1) | (s.diags[1 - us] >> a & 1u);
    return ds ? static_cast<int>(160 + d * 8 + ds * 2 + !(s.diag_pawns >> a & 1u)) : -1;
}

// Each line's code in a state, in White's terms, the lines numbered 0-7 the
// files, 8-15 the ranks, 16-37 the diagonals (11-01; the author: "including
// the line slices per line code"): a file's pawns and majors (bits White's
// pawn, Black's, White's major, Black's), a rank's majors (White's, Black's),
// a diagonal's bishops or queens and pawns (White's, Black's, a pawn of
// either side).
unsigned file_code(const LineState& s, int f) {
    return (s.pawns[0] >> f & 1u) | (s.pawns[1] >> f & 1u) << 1 | (s.majors[0] >> f & 1u) << 2 | (s.majors[1] >> f & 1u) << 3;
}
unsigned rank_code(const LineState& s, int r) { return (s.rank_majors[0] >> r & 1u) | (s.rank_majors[1] >> r & 1u) << 1; }
unsigned diagonal_code(const LineState& s, int a) {
    return (s.diags[0] >> a & 1u) | (s.diags[1] >> a & 1u) << 1 | (s.diag_pawns >> a & 1u) << 2;
}

// A view's input for each line and code ([Black][mirrored][line][code]; -1
// none), from the functions above on a state holding that code alone.
using LineCodes = std::array<std::array<std::int16_t, 16>, 38>;
const std::array<std::array<LineCodes, 2>, 2> line_codes = [] {
    std::array<std::array<LineCodes, 2>, 2> t{};
    for (std::size_t black = 0; black < 2; ++black)
        for (std::size_t mirrored = 0; mirrored < 2; ++mirrored)
            for (int line = 0; line < 38; ++line)
                for (unsigned code = 0; code < 16; ++code) {
                    LineState s;
                    const auto bit = [&](unsigned b) { return static_cast<std::uint8_t>(code >> b & 1u); };
                    int input = -1;
                    if (line < 8) {
                        const int f = line;
                        for (std::size_t c = 0; c < 2; ++c) {
                            s.pawns[c] = static_cast<std::uint8_t>(bit(static_cast<unsigned>(c)) << f);
                            s.majors[c] = static_cast<std::uint8_t>(bit(2 + static_cast<unsigned>(c)) << f);
                        }
                        input = file_input(s, black, f ^ (mirrored ? 7 : 0), f);
                    } else if (line < 16 && code < 4) {
                        const int r = line - 8;
                        for (std::size_t c = 0; c < 2; ++c) s.rank_majors[c] = static_cast<std::uint8_t>(bit(static_cast<unsigned>(c)) << r);
                        input = rank_input(s, black, black ? 7 - r : r, r);
                    } else if (line >= 16 && code < 8) {
                        const int a = line - 16;
                        for (std::size_t c = 0; c < 2; ++c) s.diags[c] = std::uint32_t{bit(static_cast<unsigned>(c))} << a;
                        s.diag_pawns = std::uint32_t{bit(2)} << a;
                        input = diagonal_input(s, black, line_tables.in_view[black][mirrored][static_cast<std::size_t>(a)], a);
                    }
                    t[black][mirrored][static_cast<std::size_t>(line)][code] = static_cast<std::int16_t>(input);
                }
    return t;
}();
}  // namespace

// Each line in turn (11-01: the codes' table here, written for every line and
// counted when there was an input, measured 0.7% more instructions in all
// for 0.8 fewer branch misses a node: kept as it was).
int line_inputs(const LineState& s, Color view, int flip, std::uint32_t* out) {
    const auto us = static_cast<std::size_t>(view);
    const auto& absolute = line_tables.absolute[view == Color::Black][flip != 0];
    int n = 0;
    const auto add = [&](int input) {
        if (input >= 0) out[n++] = static_cast<std::uint32_t>(input);
    };
    for (int x = 0; x < 8; ++x) add(file_input(s, us, x, x ^ flip));  // the view's files: White's mirrored with its king
    for (int y = 0; y < 8; ++y) add(rank_input(s, us, y, view == Color::White ? y : 7 - y));  // ranks: Black's from its side
    for (int d = 0; d < 22; ++d) add(diagonal_input(s, us, d, absolute[static_cast<std::size_t>(d)]));
    return n;
}

void line_changes(const LineState& was, const LineState& now, const std::array<int, 2>& flip, LineChanges& changes) {
    const std::array<const LineCodes*, 2> input{&line_codes[0][flip[0] != 0], &line_codes[1][flip[1] != 0]};
    changes.n_out[0] = changes.n_out[1] = changes.n_in[0] = changes.n_in[1] = 0;
    const auto change = [&](int line, unsigned old_code, unsigned new_code) {  // written always, counted when there is one
        for (std::size_t v = 0; v < 2; ++v) {
            const auto& codes = (*input[v])[static_cast<std::size_t>(line)];
            const int o = codes[old_code], i = codes[new_code];
            changes.out[v][changes.n_out[v]] = static_cast<std::uint32_t>(o);
            changes.n_out[v] += o >= 0;
            changes.in[v][changes.n_in[v]] = static_cast<std::uint32_t>(i);
            changes.n_in[v] += i >= 0;
        }
    };
    // Only the lines whose state changed, each in White's numbering.
    unsigned files = 0, ranks = 0;
    for (std::size_t c = 0; c < 2; ++c) {
        files |= static_cast<unsigned>((was.pawns[c] ^ now.pawns[c]) | (was.majors[c] ^ now.majors[c]));
        ranks |= static_cast<unsigned>(was.rank_majors[c] ^ now.rank_majors[c]);
    }
    const std::uint32_t diags = (was.diags[0] ^ now.diags[0]) | (was.diags[1] ^ now.diags[1]) | (was.diag_pawns ^ now.diag_pawns);
    for (unsigned m = files; m; m &= m - 1) {
        const int f = std::countr_zero(m);
        change(f, file_code(was, f), file_code(now, f));
    }
    for (unsigned m = ranks; m; m &= m - 1) {
        const int r = std::countr_zero(m);
        change(8 + r, rank_code(was, r), rank_code(now, r));
    }
    for (std::uint32_t m = diags; m; m &= m - 1) {
        const int a = std::countr_zero(m);
        change(16 + a, diagonal_code(was, a), diagonal_code(now, a));
    }
}

}  // namespace pairfeat
