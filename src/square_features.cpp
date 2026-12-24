#include "square_features.h"
#include "attacks.h"
#include "pawn_features.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <type_traits>
#ifdef FUNCOMP_RELPROFILE
#include <x86intrin.h>
#endif

namespace sqfeat {

// Research (test 271): cycles by section in relation_pairs() and relations(), only in a build with
// -DFUNCOMP_RELPROFILE (relcost split=1 prints them); in every other build the marks are nothing.
#ifdef FUNCOMP_RELPROFILE
std::array<std::uint64_t, 24> rel_profile{};
#define REL_START std::uint64_t rel_t_ = __rdtsc()
#define REL_MARK(k) do { const std::uint64_t now_ = __rdtsc(); rel_profile[k] += now_ - rel_t_; rel_t_ = now_; } while (0)
#else
#define REL_START (void)0
#define REL_MARK(k) (void)0
#endif

namespace {

int own_square(Color view, int square) { return view == Color::White ? square : square ^ 56; }

Piece piece_of(Color c, int type) { return static_cast<Piece>(piece_index(c, static_cast<PieceType>(type))); }

// A side's attacks by piece type, with the board's blockers.
std::array<Bitboard, 6> attacks_by_type(const Position& pos, Color c) {
    std::array<Bitboard, 6> by{};
    const Bitboard occ = pos.occupied();
    by[0] = pawn_attack_set(c, pos.pieces(piece_of(c, 0)));
    for (int t = 1; t <= 5; ++t)
        for (Bitboard b = pos.pieces(piece_of(c, t)); b; b &= b - 1) {
            const int s = std::countr_zero(b);
            by[static_cast<std::size_t>(t)] |= t == 1   ? knight_attacks(s)
                                               : t == 2 ? bishop_attacks(s, occ)
                                               : t == 3 ? rook_attacks(s, occ)
                                               : t == 4 ? queen_attacks(s, occ)
                                                        : king_attacks(s);
        }
    return by;
}

// Inlined: family R's finder asks once a piece, its type known in the loop around.
[[gnu::always_inline]] inline Bitboard piece_attacks(int type, Color c, int s, Bitboard occ) {
    switch (type) {
        case 0: return pawn_attack_set(c, bit(s));
        case 1: return knight_attacks(s);
        case 2: return bishop_attacks(s, occ);
        case 3: return rook_attacks(s, occ);
        case 4: return queen_attacks(s, occ);
        default: return king_attacks(s);
    }
}

// Every square a side attacks, with the board's blockers.
Bitboard attacked_by(const Position& pos, Color c) {
    const Bitboard occ = pos.occupied();
    Bitboard a = pawn_attack_set(c, pos.pieces(piece_of(c, 0)));
    for (Bitboard b = pos.pieces(piece_of(c, 1)); b; b &= b - 1) a |= knight_attacks(std::countr_zero(b));
    for (Bitboard b = pos.pieces(piece_of(c, 2)) | pos.pieces(piece_of(c, 4)); b; b &= b - 1)
        a |= bishop_attacks(std::countr_zero(b), occ);
    for (Bitboard b = pos.pieces(piece_of(c, 3)) | pos.pieces(piece_of(c, 4)); b; b &= b - 1)
        a |= rook_attacks(std::countr_zero(b), occ);
    for (Bitboard b = pos.pieces(piece_of(c, 5)); b; b &= b - 1) a |= king_attacks(std::countr_zero(b));
    return a;
}

// Pieces of `c` other than pawns attacking `s`.
Bitboard piece_attackers(const Position& pos, Color c, int s) {
    const Bitboard occ = pos.occupied();
    const Bitboard diag = pos.pieces(piece_of(c, 2)) | pos.pieces(piece_of(c, 4));
    const Bitboard orth = pos.pieces(piece_of(c, 3)) | pos.pieces(piece_of(c, 4));
    return (knight_attacks(s) & pos.pieces(piece_of(c, 1))) | (bishop_attacks(s, occ) & diag) |
           (rook_attacks(s, occ) & orth) | (king_attacks(s) & pos.pieces(piece_of(c, 5)));
}

// `c`'s pieces pinned to their king by an enemy slider.
Bitboard pinned(const Position& pos, Color c) {
    const Bitboard king = pos.pieces(piece_of(c, 5));
    if (!king) return 0;
    const int k = std::countr_zero(king);
    const Color o = opposite(c);
    const Bitboard occ = pos.occupied();
    const Bitboard diag = pos.pieces(piece_of(o, 2)) | pos.pieces(piece_of(o, 4));
    const Bitboard orth = pos.pieces(piece_of(o, 3)) | pos.pieces(piece_of(o, 4));
    Bitboard result = 0;
    for (Bitboard b = (bishop_attacks(k, 0) & diag) | (rook_attacks(k, 0) & orth); b; b &= b - 1) {
        const Bitboard between = squares_between(k, std::countr_zero(b)) & occ;
        if (std::popcount(between) == 1 && (between & pos.occupancy(c))) result |= between;
    }
    return result;
}

}  // namespace

int block_size(unsigned families) {
    return (families & Attacked ? ATTACKED_FEATURES : 0) +
           (families & LeastAttacker ? LEAST_ATTACKER_FEATURES : 0) + (families & KingZone ? KING_ZONE_FEATURES : 0) +
           (families & PawnPieces ? PAWN_PIECE_FEATURES : 0) +
           (families & ControlCounts ? CONTROL_COUNT_FEATURES : 0) + (families & Mobility ? MOBILITY_FEATURES : 0) +
           (families & Passers ? PASSER_PIECE_FEATURES : 0) + (families & Threatened ? THREATENED_FEATURES : 0);
}

int inputs(const Position& pos, unsigned families, Color view, int flip, std::uint32_t* out) {
    int n = 0, offset = 0;
    const int us = static_cast<int>(view);
    const auto sq = [&](int s) { return own_square(view, s) ^ flip; };
    const auto family = [&](int bound, auto&& each) {
        const int first = n;
        bool full = false;
        each([&](int input) {
            if (n - first == bound) full = true;
            else out[n++] = static_cast<std::uint32_t>(offset + input);
        });
        if (full) n = first;
    };
    const Bitboard occ = pos.occupied();

    if (families & (Attacked | LeastAttacker | KingZone)) {
        std::array<std::array<Bitboard, 6>, 2> by;
        std::array<Bitboard, 2> all{};
        for (int c = 0; c < 2; ++c) {
            by[static_cast<std::size_t>(c)] = attacks_by_type(pos, static_cast<Color>(c));
            for (const Bitboard b : by[static_cast<std::size_t>(c)]) all[static_cast<std::size_t>(c)] |= b;
        }
        if (families & Attacked) {
            family(SQUARE_MAX, [&](auto&& add) {
                for (int c = 0; c < 2; ++c)
                    for (Bitboard b = all[static_cast<std::size_t>(c)]; b; b &= b - 1)
                        add((c != us) * 64 + sq(std::countr_zero(b)));
            });
            offset += ATTACKED_FEATURES;
        }
        if (families & LeastAttacker) {
            family(SQUARE_MAX, [&](auto&& add) {
                for (int c = 0; c < 2; ++c) {
                    Bitboard done = 0;
                    for (int t = 0; t < 6; ++t) {
                        const Bitboard b0 = by[static_cast<std::size_t>(c)][static_cast<std::size_t>(t)];
                        for (Bitboard b = b0 & ~done; b; b &= b - 1)
                            add(((c != us) * 64 + sq(std::countr_zero(b))) * 6 + t);
                        done |= b0;
                    }
                }
            });
            offset += LEAST_ATTACKER_FEATURES;
        }
        if (families & KingZone) {
            family(SQUARE_MAX, [&](auto&& add) {
                for (int c = 0; c < 2; ++c) {
                    const Color o = opposite(static_cast<Color>(c));
                    const Bitboard king = pos.pieces(piece_of(o, 5));
                    if (!king) continue;
                    const Bitboard ring = king_attacks(std::countr_zero(king)) | king;
                    const Bitboard zone = ring | pawn_push_set(o, ring);
                    for (Bitboard b = all[static_cast<std::size_t>(c)] & zone; b; b &= b - 1)
                        add((c != us) * 64 + sq(std::countr_zero(b)));
                }
            });
            offset += KING_ZONE_FEATURES;
        }
    }

    if (families & PawnPieces) {
        family(SQUARE_MAX, [&](auto&& add) {
            const Bitboard pawns = pos.pieces(WP) | pos.pieces(BP);
            for (int c = 0; c < 2; ++c) {
                const Color cc = static_cast<Color>(c), o = opposite(cc);
                const Bitboard own = pos.pieces(piece_of(cc, 0));
                const Bitboard pins = pinned(pos, cc);
                for (Bitboard b = own; b; b &= b - 1) {
                    const int s = std::countr_zero(b);
                    const Bitboard defenders = pawn_attack_set(o, bit(s)) & own;
                    const bool on[4] = {
                        piece_attackers(pos, cc, s) != 0,
                        defenders && !(defenders & ~pins),
                        piece_attackers(pos, o, s) != 0,
                        (pawn_push_set(cc, bit(s)) & occ & ~pawns) != 0,
                    };
                    for (int p = 0; p < 4; ++p)
                        if (on[p]) add((p * 2 + (c != us)) * 64 + sq(s));
                }
            }
        });
        offset += PAWN_PIECE_FEATURES;
    }

    if (families & ControlCounts) {
        family(CONTROL_COUNT_MAX, [&](auto&& add) {
            for (int c = 0; c < 2; ++c) {
                // A saturating count of attackers per square, bit-sliced:
                // level[k] holds the squares attacked at least k + 1 times.
                std::array<Bitboard, 3> level{};
                const auto count = [&](Bitboard b) {
                    level[2] |= level[1] & b;
                    level[1] |= level[0] & b;
                    level[0] |= b;
                };
                const Color cc = static_cast<Color>(c);
                const Bitboard pawns = pos.pieces(piece_of(cc, 0));
                // The two diagonals separately: two pawns may hit one square.
                count(c == 0 ? (pawns & ~FILE_A_BB) << 7 : (pawns & ~FILE_A_BB) >> 9);
                count(c == 0 ? (pawns & ~FILE_H_BB) << 9 : (pawns & ~FILE_H_BB) >> 7);
                for (int t = 1; t <= 5; ++t)
                    for (Bitboard b = pos.pieces(piece_of(cc, t)); b; b &= b - 1)
                        count(piece_attacks(t, cc, std::countr_zero(b), occ));
                for (int k = 0; k < 3; ++k)
                    for (Bitboard b = level[static_cast<std::size_t>(k)]; b; b &= b - 1)
                        add(((c != us) * 64 + sq(std::countr_zero(b))) * 3 + k);
            }
        });
        offset += CONTROL_COUNT_FEATURES;
    }

    if (families & Mobility) {
        family(MOBILITY_MAX, [&](auto&& add) {
            constexpr std::array<int, 4> first{0, 8, 21, 35}, cap{8, 13, 14, 24};
            for (int c = 0; c < 2; ++c) {
                const Color cc = static_cast<Color>(c), o = opposite(cc);
                const Bitboard safe = ~pos.occupancy(cc) & ~pawn_attack_set(o, pos.pieces(piece_of(o, 0)));
                for (int t = 1; t <= 4; ++t) {
                    // Saturating counts per step, bit-sliced: bit k - 1 of
                    // level[l] is on when at least l + 1 pieces have k.
                    std::array<std::uint32_t, 2> level{};
                    const auto tt = static_cast<std::size_t>(t - 1);
                    for (Bitboard b = pos.pieces(piece_of(cc, t)); b; b &= b - 1) {
                        const Bitboard moves = piece_attacks(t, cc, std::countr_zero(b), occ) & safe;
                        const std::uint32_t reach = (1u << std::min(std::popcount(moves), cap[tt])) - 1;
                        level[1] |= level[0] & reach;
                        level[0] |= reach;
                    }
                    for (int l = 0; l < 2; ++l)
                        for (std::uint32_t b = level[static_cast<std::size_t>(l)]; b; b &= b - 1)
                            add(((c != us) * 2 + l) * MOBILITY_STEPS + first[tt] + std::countr_zero(b));
                }
            }
        });
        offset += MOBILITY_FEATURES;
    }

    if (families & Passers) {
        family(SQUARE_MAX, [&](auto&& add) {
            const Bitboard wp = pos.pieces(WP), bp = pos.pieces(BP);
            const bool pawn_ending = !(occ & ~(wp | bp | pos.pieces(WK) | pos.pieces(BK)));
            for (int c = 0; c < 2; ++c) {
                const Color cc = static_cast<Color>(c), o = opposite(cc);
                const Bitboard passed = pawnfeat::passed_pawns(c == 0 ? wp : bp, c == 0 ? bp : wp, cc);
                if (!passed) continue;
                Bitboard enemy_attacks = 0;
                for (const Bitboard b : attacks_by_type(pos, o)) enemy_attacks |= b;
                const Bitboard own_majors = pos.pieces(piece_of(cc, 3)) | pos.pieces(piece_of(cc, 4));
                const Bitboard opp_majors = pos.pieces(piece_of(o, 3)) | pos.pieces(piece_of(o, 4));
                const Bitboard opp_king = pos.pieces(piece_of(o, 5));
                for (Bitboard b = passed; b; b &= b - 1) {
                    const int s = std::countr_zero(b), f = s & 7, own_rank = c == 0 ? s >> 3 : 7 - (s >> 3);
                    const Bitboard file = FILE_A_BB << f;
                    const Bitboard ahead = file & (c == 0 ? ~Bitboard{0} << (s + 1) : bit(s) - 1);
                    const Bitboard behind = file & ~ahead & ~bit(s);
                    const Bitboard stop = pawn_push_set(cc, bit(s));
                    const Piece blocker = stop & occ ? pos.piece_at(std::countr_zero(stop)) : NO_PIECE;
                    const Bitboard back = rook_attacks(s, occ) & behind & occ;  // the first piece behind
                    bool unstoppable = false;
                    if (pawn_ending && !(ahead & occ) && opp_king) {
                        const int promo = c == 0 ? 56 + f : f, k = std::countr_zero(opp_king);
                        const int steps = 7 - own_rank - (own_rank == 1 ? 1 : 0);
                        const int distance = std::max(std::abs((k & 7) - f), std::abs((k >> 3) - (promo >> 3)));
                        unstoppable = distance - (pos.side_to_move() == o ? 1 : 0) > steps;
                    }
                    const bool on[PASSER_PIECE_LABELS] = {
                        blocker == piece_of(o, 1),
                        blocker == piece_of(o, 2),
                        blocker != NO_PIECE && blocker != piece_of(o, 1) && blocker != piece_of(o, 2),
                        !(ahead & occ),
                        !(ahead & enemy_attacks),
                        (back & own_majors) != 0,
                        (back & opp_majors) != 0,
                        unstoppable,
                    };
                    for (int p = 0; p < PASSER_PIECE_LABELS; ++p)
                        if (on[p]) add((p * 2 + (c != us)) * 64 + sq(s));
                }
            }
        });
        offset += PASSER_PIECE_FEATURES;
    }
    if (families & Threatened) {
        Bitboard victims[2][THREATENED_PAIRS];
        threatened(pos, victims);
        family(SQUARE_MAX, [&](auto&& add) {
            std::uint32_t f[SQUARE_MAX];
            const int k = threatened_inputs(victims, view, flip, f);
            for (int i = 0; i < k; ++i) add(static_cast<int>(f[i]));
        });
        offset += THREATENED_FEATURES;
    }

    std::sort(out, out + n);
    return n;
}

void threatened(const Position& pos, Bitboard (&victims)[2][THREATENED_PAIRS]) {
    const Bitboard occ = pos.occupied();
    for (int c = 0; c < 2; ++c) {
        const Color cc = static_cast<Color>(c), o = opposite(cc);
        const Bitboard rooks = pos.pieces(piece_of(cc, 3)), queens = pos.pieces(piece_of(cc, 4));
        const Bitboard minors = pos.pieces(piece_of(cc, 1)) | pos.pieces(piece_of(cc, 2));
        const Bitboard by_pawns = (minors | rooks | queens) ? pawn_attack_set(o, pos.pieces(piece_of(o, 0))) : 0;
        // A side's minors and rooks are found only when it has something they can threaten.
        Bitboard by_minors = 0, by_rooks = 0;
        if (rooks | queens) {
            for (Bitboard b = pos.pieces(piece_of(o, 1)); b; b &= b - 1) by_minors |= knight_attacks(std::countr_zero(b));
            for (Bitboard b = pos.pieces(piece_of(o, 2)); b; b &= b - 1)
                by_minors |= bishop_attacks(std::countr_zero(b), occ);
        }
        if (queens)
            for (Bitboard b = pos.pieces(piece_of(o, 3)); b; b &= b - 1) by_rooks |= rook_attacks(std::countr_zero(b), occ);
        Bitboard* v = victims[c];
        v[0] = pos.pieces(piece_of(cc, 1)) & by_pawns;
        v[1] = pos.pieces(piece_of(cc, 2)) & by_pawns;
        v[2] = rooks & by_pawns;
        v[3] = rooks & by_minors & ~by_pawns;
        v[4] = queens & by_pawns;
        v[5] = queens & by_minors & ~by_pawns;
        v[6] = queens & by_rooks & ~(by_pawns | by_minors);
    }
}

int threatened_inputs(const Bitboard (&victims)[2][THREATENED_PAIRS], Color view, int flip, std::uint32_t* out) {
    int n = 0;
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < THREATENED_PAIRS; ++k)
            for (Bitboard b = victims[c][k]; b && n < SQUARE_MAX; b &= b - 1)
                out[n++] = static_cast<std::uint32_t>(((c != static_cast<int>(view)) * THREATENED_PAIRS + k) * 64 +
                                                      (own_square(view, std::countr_zero(b)) ^ flip));
    return n;
}

Bitboard pawn_reach(Color c, Bitboard pawns) {
    Bitboard ahead = c == Color::White ? pawns << 8 : pawns >> 8;
    if (c == Color::White) ahead |= ahead << 8, ahead |= ahead << 16, ahead |= ahead << 32;
    else ahead |= ahead >> 8, ahead |= ahead >> 16, ahead |= ahead >> 32;
    return ((ahead & ~FILE_A_BB) >> 1) | ((ahead & ~FILE_H_BB) << 1);
}

int piece_states(const Position& pos, Color view, int flip, std::uint32_t* out) {
    constexpr Bitboard LIGHT = 0x55AA55AA55AA55AAULL;
    int n = 0;
    const Bitboard all_pawns = pos.pieces(WP) | pos.pieces(BP);
    for (int c = 0; c < 2; ++c) {
        const Color cc = static_cast<Color>(c), them = opposite(cc);
        const Bitboard own = pos.pieces(piece_of(cc, 0)), enemy = pos.pieces(piece_of(them, 0));
        // Ranks 4-6 from the side's own: 4-6 for White, 5-3 for Black.
        const Bitboard ranks = cc == Color::White ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
        const Bitboard outposts = ranks & pawn_attack_set(cc, own) & ~pawn_reach(them, enemy);
        const int base = (cc == view ? 0 : 1) * PIECE_STATES;
        const auto put = [&](int state, int s) {
            out[n++] = static_cast<std::uint32_t>((base + state) * 64 + (own_square(view, s) ^ flip));
        };
        for (Bitboard b = pos.pieces(piece_of(cc, 1)) & outposts; b; b &= b - 1) put(0, std::countr_zero(b));
        for (Bitboard b = pos.pieces(piece_of(cc, 2)); b; b &= b - 1) {
            const int s = std::countr_zero(b);
            const Bitboard colour = (bit(s) & LIGHT) ? LIGHT : ~LIGHT;
            if (outposts & bit(s)) put(1, s);
            else if (std::popcount(own & colour) >= 3) put(2, s);
        }
        for (Bitboard b = pos.pieces(piece_of(cc, 3)); b; b &= b - 1) {
            const int s = std::countr_zero(b);
            const Bitboard file = FILE_A_BB << (s & 7);
            if (!(all_pawns & file)) put(3, s);
            else if (!(own & file)) put(4, s);
        }
    }
    std::sort(out, out + n);
    return n;
}

void empty_control(const Position& pos, std::array<Bitboard, 3>& sets) {
    const Bitboard white = attacked_by(pos, Color::White), black = attacked_by(pos, Color::Black);
    const Bitboard empty = ~pos.occupied();
    sets[0] = empty & white & ~black;
    sets[1] = empty & black & ~white;
    sets[2] = empty & white & black;
}

int empty_control_inputs(const std::array<Bitboard, 3>& sets, Color view, int flip, std::uint32_t* out) {
    const int own = view == Color::White ? 0 : 1;
    const Bitboard by_state[3] = {sets[own], sets[1 - own], sets[2]};
    int n = 0;
    for (int k = 0; k < 3; ++k)
        for (Bitboard b = by_state[k]; b; b &= b - 1)
            out[n++] = static_cast<std::uint32_t>(k * 64 + (own_square(view, std::countr_zero(b)) ^ flip));
    return n;
}


// Family R (square_features.h). The direction tables in the trainer's order (tools/trainer/src/squares.rs).
namespace {

using rel_detail::REL_DIAG, rel_detail::REL_KING, rel_detail::REL_KNIGHT, rel_detail::REL_ORTH;

constexpr int sign(int x) { return (x > 0) - (x < 0); }

template <int N>
constexpr int direction(const int (&d)[N][2], int df, int dr) {
    return rel_detail::find(d, df, dr);
}
// relation_line(): square_features.h's table.

// A slider's line for an x-ray: B 0-3, R 4-7, Q 8-15.
int xray_line(int type, int a, int b) {
    const int df = sign((b & 7) - (a & 7)), dr = sign((b >> 3) - (a >> 3));
    return type == 2 ? direction(REL_DIAG, df, dr) : type == 3 ? 4 + direction(REL_ORTH, df, dr) : 8 + direction(REL_KING, df, dr);
}

int target_index(int type, int s) { return type == 0 ? s - 8 : 48 + (type - 1) * 64 + s; }



Color colour_of(Piece p) { return p >= BP ? Color::Black : Color::White; }

}  // namespace

// relr-cells (research only): the cells (square_features.h).
std::array<bool, RELATION_CELLS> cell_drop{};
bool cell_drop_any = false;
std::array<std::uint8_t, 12> keep_targets{0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f, 0x1f};
std::array<std::uint8_t, 10> keep_attackers{0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f};
bool keep_all = true;
unsigned cells_generation = 0;
void cells_changed() {
    keep_targets.fill(0);
    keep_attackers.fill(0);
    keep_all = true;
    for (int k = 0; k < 2; ++k)
        for (int ta = 0; ta < 6; ++ta)
            for (int tb = 0; tb < 5; ++tb) {
                if (cell_drop_any && cell_drop[static_cast<std::size_t>(k * 30 + ta * 5 + tb)]) {
                    keep_all = false;
                    continue;
                }
                keep_targets[static_cast<std::size_t>(k * 6 + ta)] |= static_cast<std::uint8_t>(1u << tb);
                keep_attackers[static_cast<std::size_t>(k * 5 + tb)] |= static_cast<std::uint8_t>(1u << ta);
            }
    ++cells_generation;
}
unsigned family_off = 0;
bool extras_by_walk = false;

namespace {
int line_attacker(int line) { return line < 2 ? 0 : line < 10 ? 1 : line < 14 ? 2 : line < 18 ? 3 : line < 26 ? 4 : 5; }
int place_type(int target) { return target < 48 ? 0 : target < REL_TARGETS ? 1 + (target - 48) / 64 : 5; }
}  // namespace

namespace {
// The pawn contacts' cells (bit 8), `j` an offset from where their block begins.
int pawn_cell(std::uint32_t j, unsigned bits) {
    if (bits & RelPawns) {
        if (j < static_cast<std::uint32_t>(REL_PAWN_KING)) return 168 + static_cast<int>(j % 2);
        if (j < static_cast<std::uint32_t>(REL_PAWNS)) return 170;
        j -= static_cast<std::uint32_t>(REL_PAWNS);
    }
    // Two or more en prise (bit 9), after the pawn contacts: the flag 171, the three-way relation 172-183 by the
    // piece's lowest attacker (the index's x 6 digit) and one attacker on both (its last bit).
    if (bits & RelEnPrise) {
        if (j < static_cast<std::uint32_t>(REL_ENPRISE_FLAG)) return 171;
        if (j < static_cast<std::uint32_t>(REL_ENPRISE)) {
            j -= static_cast<std::uint32_t>(REL_ENPRISE_FLAG);
            return 172 + static_cast<int>(j / 10 % 6) * 2 + static_cast<int>(j % 2);
        }
        j -= static_cast<std::uint32_t>(REL_ENPRISE);
    }
    // The available tactics (bit 10), after them: by kind and mover (the index's x 64 x keys digit).
    if (bits & RelTactics) {
        if (j < static_cast<std::uint32_t>(REL_TACTICS)) {
            int kind = 0;
            while (j >= static_cast<std::uint32_t>(TAC_OFFSET[kind + 1])) ++kind;
            const std::uint32_t k = j - static_cast<std::uint32_t>(TAC_OFFSET[kind]);
            return TAC_CELL[kind] +
                   static_cast<int>(k / static_cast<std::uint32_t>(64 * TAC_KEYS[kind]) % static_cast<std::uint32_t>(TAC_MOVERS[kind]));
        }
        j -= static_cast<std::uint32_t>(REL_TACTICS);
    }
    // The passers' geometry (bit 11), after them: the race, the kings' distances, a rook behind, the 7th.
    if (bits & RelGeometry) {
        if (j < static_cast<std::uint32_t>(REL_GRACE)) return 208;
        if (j < static_cast<std::uint32_t>(REL_GRACE + REL_GKINGS)) return 209;
        if (j < static_cast<std::uint32_t>(REL_GRACE + REL_GKINGS + REL_GROOK)) return 210;
        if (j < static_cast<std::uint32_t>(REL_GEOMETRY)) return 211;
        j -= static_cast<std::uint32_t>(REL_GEOMETRY);
    }
    // Trapped pieces (bit 12), after them: en prise by the piece's type (the index's x 64 x 6 digit), then not en
    // prise by no move at all (the last bit) and the type (x 64 x 2).
    if (bits & RelTrapped) {
        if (j < static_cast<std::uint32_t>(REL_TRAPPED_ENPRISE)) return 212 + static_cast<int>(j / (64 * 6) % 4);
        if (j < static_cast<std::uint32_t>(REL_TRAPPED)) {
            const std::uint32_t k = j - static_cast<std::uint32_t>(REL_TRAPPED_ENPRISE);
            return 216 + static_cast<int>(k % 2) * 4 + static_cast<int>(k / (64 * 2) % 4);
        }
        j -= static_cast<std::uint32_t>(REL_TRAPPED);
    }
    // King attack geometry (bit 13), after them: the queen near the king, x-rays onto it (a pin when the piece between
    // is the king's: the x 60 digit's low bit 0), the king against pawns (defended: the x 12 digit).
    if (!(bits & RelKing) || j >= static_cast<std::uint32_t>(REL_KING_GEOMETRY)) return -1;
    if (j < static_cast<std::uint32_t>(REL_KQUEEN)) return 224;
    if (j < static_cast<std::uint32_t>(REL_KQUEEN + REL_KXRAY)) return 225 + static_cast<int>((j - REL_KQUEEN) / 60 % 2);
    return 227 + static_cast<int>((j - REL_KQUEEN - REL_KXRAY) / 12 % 2);
}
}  // namespace

int relation_cell(std::uint32_t i, unsigned bits) {
    if (!(bits & RelCentred)) return -1;
    std::uint32_t base = 0;
    const auto direct = [&](int first) {
        const std::uint32_t j = i - base;
        return first + line_attacker(static_cast<int>(j % REL_CLASSES)) * 5 + place_type(static_cast<int>(j / REL_CLASSES % REL_TARGETS));
    };
    if (bits & RelThreats) {
        if (i < base + REL_CENTRED) return direct(0);
        base += REL_CENTRED;
    }
    if (bits & RelSupport) {
        if (i < base + REL_CENTRED) return direct(30);
        base += REL_CENTRED;
    }
    if (!(bits & RelExtras)) return pawn_cell(i - base, bits);
    for (int k = 0; k < 2; ++k) {  // x-ray threats, then x-ray support
        if (i < base + REL_XRAY) {
            const std::uint32_t j = i - base;
            const int between = static_cast<int>(j % 2), line = static_cast<int>(j / 2 % 16), place = static_cast<int>(j / 32 % 368);
            const int slider = line < 4 ? 0 : line < 8 ? 1 : 2;
            return 60 + k * 36 + (slider * 6 + place_type(place)) * 2 + between;
        }
        base += REL_XRAY;
    }
    if (i < base + REL_PASSER_PRESSURE) {
        const std::uint32_t j = i - base;
        return 132 + line_attacker(static_cast<int>(j / 2 % REL_CLASSES)) * 2 + static_cast<int>(j % 2);
    }
    base += REL_PASSER_PRESSURE;
    if (i < base + REL_PASSER_BLOCK) {
        const std::uint32_t j = i - base;
        return 144 + static_cast<int>(j / 2 % 6) * 2 + static_cast<int>(j % 2);
    }
    base += REL_PASSER_BLOCK;
    if (i < base + REL_KING_AREA) {
        const std::uint32_t j = i - base;
        return 156 + line_attacker(static_cast<int>(j / 2 % REL_CLASSES)) * 2 + static_cast<int>(j % 2);
    }
    return pawn_cell(i - base - REL_KING_AREA, bits);
}

std::string relation_cell_name(int cell) {
    static const char* const T[6] = {"pawn", "knight", "bishop", "rook", "queen", "king"};
    const std::string t = "threat ", s = "support ";
    if (cell < 30) return t + T[cell / 5] + ">" + T[cell % 5];
    if (cell < 60) return s + T[(cell - 30) / 5] + ">" + T[(cell - 30) % 5];
    if (cell < 132) {
        const int r = (cell - 60) % 36;
        return std::string(cell < 96 ? "x-ray threat " : "x-ray support ") + T[2 + r / 12] + ">" + T[r / 2 % 6] +
               (r % 2 ? " via theirs" : " via own");
    }
    if (cell < 144) return std::string("passer stop ") + T[(cell - 132) / 2] + ((cell - 132) % 2 ? " stopping" : " escorting");
    if (cell < 156) return std::string("passer blockader ") + T[(cell - 144) / 2] + ((cell - 144) % 2 ? " enemy" : " own");
    if (cell < 168) return std::string("king area ") + T[(cell - 156) / 2] + ((cell - 156) % 2 ? " attacking" : " defending");
    if (cell < 171) return cell == 168 ? "king>pawn held by pieces" : cell == 169 ? "king>pawn undefended" : "loose pawn";
    if (cell == 171) return "two or more en prise";
    if (cell < 184) return std::string("en prise pair, lowest attacker ") + T[(cell - 172) / 2] + ((cell - 172) % 2 ? ", one on both" : ", apart");
    if (cell >= 208) {
        static const char* const G[4] = {"passer race", "passer kings' distances", "passer rook behind", "passer on the 7th"};
        static const char* const K[5] = {"queen near the king", "x-ray onto the king, a pin", "x-ray onto the king, a discovery",
                                         "king against an undefended pawn", "king against a defended pawn"};
        if (cell >= 224) return K[cell - 224];
        if (cell >= 220) return std::string("no move at all, ") + T[cell - 219];
        if (cell >= 216) return std::string("trapped, not en prise, ") + T[cell - 215];
        if (cell >= 212) return std::string("trapped ") + T[cell - 211];
        return G[cell - 208];
    }
    static const char* const KIND[TAC_KINDS] = {"checking fork", "quiet fork", "checking skewer", "skewer", "pin",
                                                "discovered check"};
    int kind = TAC_KINDS - 1;
    while (cell < TAC_CELL[kind]) --kind;
    const int mover = cell - TAC_CELL[kind] + (TAC_MOVERS[kind] == 3 ? 2 : 0);
    return std::string("available ") + KIND[kind] + " by " + T[mover];
}

int relation_size(unsigned bits) {
    const int direct = REL_CENTRED;
    return ((bits & RelThreats) ? direct : 0) + ((bits & RelSupport) ? direct : 0) + ((bits & RelExtras) ? REL_EXTRAS : 0) +
           ((bits & RelPawns) ? REL_PAWNS : 0) + ((bits & RelEnPrise) ? REL_ENPRISE : 0) +
           ((bits & RelTactics) ? REL_TACTICS : 0) + ((bits & RelGeometry) ? REL_GEOMETRY : 0) +
           ((bits & RelTrapped) ? REL_TRAPPED : 0) + ((bits & RelKing) ? REL_KING_GEOMETRY : 0);
}

bool relation_bits_ok(unsigned bits) {
    if ((bits & (RelThreats | RelSupport)) && !(bits & RelCentred)) return false;  // bits 1 and 2 need bit 3
    return (bits & ~RELATION_BITS) == 0 && (!(bits & RelCentred) || (bits & (RelThreats | RelSupport))) &&
           (!(bits & RelPawns) || (bits & RelCentred)) && (!(bits & RelEnPrise) || (bits & RelCentred)) &&
           (!(bits & RelTactics) || (bits & RelCentred)) && (!(bits & RelGeometry) || (bits & RelCentred)) &&
           (!(bits & RelTrapped) || (bits & RelCentred)) && (!(bits & RelKing) || (bits & RelCentred));
}

namespace {
// The available tactics (bit 10; square_features.h has the definitions). Each side's candidate landing squares come
// from set-wise prefilters that are supersets of the definitions (so the trainer's plain enumeration of every quiet
// move, tools/trainer/src/squares.rs, finds the same): a landing square attacked now by an enemy piece of a lower
// class than the mover's is attacked by it after the move too (a move only opens lines), so it is never safe; an
// enemy piece a pawn, knight or king defends stays defended; a fork's landing square is attacked twice from its
// possible targets, and a skewer's or pin's lies beyond a possible target on its line with the next enemy piece, both
// with the tactic side's sliders taken off the board (so the lines are at least as long as after any move). Only
// the candidates get the exact tests, the mover's own lines and the defences after the move.
constexpr int TCLASS[6] = {0, 1, 1, 2, 3, 4};
constexpr int PAIR_KEY[4][4] = {{0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9}};

struct TacticFinder {
    const Position& pos;
    const std::array<Bitboard, 6>* by;  // both sides' attacks by type, the board's blockers
    int ci;
    RelationPairs& out;
    int& total;

    Color c = static_cast<Color>(ci), o = opposite(static_cast<Color>(ci));
    int oi = ci ^ 1;
    Bitboard occ = pos.occupied(), own = pos.occupancy(c), enemy = pos.occupancy(o);
    Bitboard enemy_pawns = pos.pieces(piece_of(o, 0));
    int kc = std::countr_zero(pos.pieces(piece_of(c, 5))), ek = std::countr_zero(pos.pieces(piece_of(o, 5)));
    Bitboard pinned = 0;
    bool pinned_known = false;
    // Each mover type's possible targets and fronts (run()): the king, higher classes, the rest unless an enemy
    // leaper holds them.
    Bitboard tg[5] = {0, 0, 0, 0, 0};

    Bitboard pieces(Color s, int t) const { return pos.pieces(piece_of(s, t)); }
    int type_at(int s) const { return type_of(pos.piece_at(s)); }
    // Whether another enemy piece attacks square s with the blockers occ2 (the mover's square left, its landing taken).
    bool defended(int s, Bitboard occ2) const { return (pos.attackers_to(s, occ2) & enemy) != 0; }

    bool legal(int f, int to) {
        if (!pinned_known) {
            pinned_known = true;
            const Bitboard snipers = (bishop_attacks(kc, 0) & (pieces(o, 2) | pieces(o, 4))) |
                                     (rook_attacks(kc, 0) & (pieces(o, 3) | pieces(o, 4)));
            for (Bitboard b = snipers; b; b &= b - 1) {
                const Bitboard between = squares_between(kc, std::countr_zero(b)) & occ;
                if (between && !(between & (between - 1)) && (between & own)) pinned |= between;
            }
        }
        return !(pinned & bit(f)) || (line_through(kc, f) & bit(to));
    }

    // The type-t pieces of side c that reach the empty square `to` by a quiet move.
    Bitboard movers(int t, int to) const {
        if (t == 0) {
            const int step = c == Color::White ? -8 : 8;
            const int one = to + step;
            if (pieces(c, 0) & bit(one)) return bit(one);
            const int two = one + step;
            const Bitboard start = c == Color::White ? RANK_BB[1] : RANK_BB[6];
            if (!(occ & bit(one)) && two >= 0 && two < 64 && (pieces(c, 0) & start & bit(two))) return bit(two);
            return 0;
        }
        return piece_attacks(t, c, to, occ) & pieces(c, t);
    }

    void group(int kind, int mover, int to, std::uint32_t mask) {
        if (!mask || out.tactics_over) return;
        if (total == TAC_GROUPS_MAX) {
            out.tactics_over = true;
            return;
        }
        ++total;
        out.tactics[ci][static_cast<std::size_t>(out.tactics_n[ci]++)] =
            static_cast<std::uint32_t>(kind) << 29 | static_cast<std::uint32_t>(mover) << 26 | static_cast<std::uint32_t>(to) << 20 | mask;
    }

    // Forks, checking skewers, skewers and pins of a type-t mover landing on `to`, every mover that gets there.
    void at(int t, int to, bool forks, bool lines) {
        // The enemy pieces of a lower class than the mover's.
        Bitboard lower = 0;
        if (TCLASS[t] > 0) lower |= enemy_pawns;
        if (TCLASS[t] > 1) lower |= pieces(o, 1) | pieces(o, 2);
        if (TCLASS[t] > 2) lower |= pieces(o, 3);
        if (TCLASS[t] > 3) lower |= pieces(o, 4);
        std::uint32_t cf = 0, qf = 0, kcm = 0, sk = 0, pn = 0;
        for (Bitboard m = movers(t, to); m; m &= m - 1) {
            const int f = std::countr_zero(m);
            const Bitboard occ2 = occ ^ bit(f) ^ bit(to);
            // The mover's own lines first (cheap): a fork needs two enemy pieces but pawns in reach, a line tactic a
            // front among its possible targets (the king, or one that may be undefended or is of a higher class).
            const Bitboard att = piece_attacks(t, c, to, occ2);
            const Bitboard hit = att & enemy & ~enemy_pawns;
            const bool fork = forks && (hit & (hit - 1)), line = lines && (hit & tg[t]);
            if (!fork && !line) continue;
            if (!legal(f, to)) continue;
            const Bitboard around = pos.attackers_to(to, occ2);
            if (around & enemy) {
                if (around & enemy & lower) continue;
                if (!(around & own & ~bit(f))) continue;
            }
            if (fork) {
                int types[8], n = 0;
                bool king = false;
                for (Bitboard h = hit; h; h &= h - 1) {
                    const int s = std::countr_zero(h), ts = type_at(s);
                    if (ts == 5) king = true;
                    else if ((TCLASS[ts] > TCLASS[t] || !defended(s, occ2)) && n < 8) types[n++] = ts;
                }
                if (n + king >= 2) {
                    if (king)
                        for (int i = 0; i < n; ++i) cf |= 1u << (types[i] - 1);
                    else
                        for (int i = 0; i < n; ++i)
                            for (int j = i + 1; j < n; ++j) qf |= 1u << PAIR_KEY[types[i] - 1][types[j] - 1];
                }
            }
            if (line) {
                for (Bitboard h = hit & tg[t]; h; h &= h - 1) {
                    const int fr = std::countr_zero(h);
                    // The next piece behind the front on its line, if any.
                    int back = -1;
                    for (Bitboard b = piece_attacks(t, c, to, occ2 ^ bit(fr)) & line_through(to, fr) & occ2 & ~bit(fr); b; b &= b - 1) {
                        const int s = std::countr_zero(b);
                        if (squares_between(to, s) & bit(fr)) back = s;
                    }
                    if (back < 0 || !(enemy & bit(back))) continue;
                    const int tb = type_at(back), tf = type_at(fr);
                    if (tb == 0) continue;
                    if (tf == 5) {
                        if (TCLASS[tb] > TCLASS[t] || !defended(back, occ2)) kcm |= 1u << (tb - 1);
                        continue;
                    }
                    if (!(TCLASS[tf] > TCLASS[t] || !defended(fr, occ2))) continue;
                    const int key = (tf - 1) * 5 + (tb - 1);
                    if (tb == 5 || TCLASS[tb] > TCLASS[tf]) pn |= 1u << key;
                    else if (TCLASS[tb] > TCLASS[t] || !defended(back, occ2)) sk |= 1u << key;
                }
            }
        }
        group(0, t, to, cf);
        group(1, t, to, qf);
        if (t >= 2) {
            group(2, t - 2, to, kcm);
            group(3, t - 2, to, sk);
            group(4, t - 2, to, pn);
        }
    }

    // A type-t piece's quiet landing squares from f (pawn pushes not to the last rank).
    Bitboard quiet_from(int t, int f) const {
        if (t != 0) return piece_attacks(t, c, f, occ) & ~occ;
        const Bitboard one = pawn_push_set(c, bit(f)) & ~occ;
        const Bitboard start = c == Color::White ? RANK_BB[1] : RANK_BB[6];
        const Bitboard two = pawn_push_set(c, one & pawn_push_set(c, bit(f) & start)) & ~occ;
        return (one | two) & ~(RANK_BB[0] | RANK_BB[7]);
    }

    void discovered() {
        // The own pieces standing alone between the enemy king and an own slider on its line.
        int blockers[8], n = 0;
        Bitboard dests[8];
        const Bitboard snipers = (bishop_attacks(ek, 0) & (pieces(c, 2) | pieces(c, 4))) |
                                 (rook_attacks(ek, 0) & (pieces(c, 3) | pieces(c, 4)));
        for (Bitboard b = snipers; b && n < 8; b &= b - 1) {
            const Bitboard between = squares_between(ek, std::countr_zero(b));
            const Bitboard on = between & occ;
            if (!on || (on & (on - 1)) || !(on & own) || (on & pieces(c, 5))) continue;
            const int f = std::countr_zero(on);
            blockers[n] = f;
            dests[n] = quiet_from(type_at(f), f) & ~between;
            ++n;
        }
        if (!n) return;
        for (int t = 0; t <= 4; ++t) {
            Bitboard cand = 0;
            for (int i = 0; i < n; ++i)
                if (type_at(blockers[i]) == t) cand |= dests[i];
            for (; cand; cand &= cand - 1) {
                const int to = std::countr_zero(cand);
                std::uint32_t mask = 0;
                for (int i = 0; i < n; ++i) {
                    const int f = blockers[i];
                    if (type_at(f) != t || !(dests[i] & bit(to)) || !legal(f, to)) continue;
                    const Bitboard occ2 = occ ^ bit(f) ^ bit(to);
                    if ((king_attacks(ek) & bit(to)) && !(pos.attackers_to(to, occ2) & own & ~bit(f))) continue;
                    const Bitboard att = piece_attacks(t, c, to, occ2);
                    if (att & bit(ek)) {
                        mask |= 1u;
                        continue;
                    }
                    for (Bitboard h = att & enemy & ~enemy_pawns & ~bit(ek); h; h &= h - 1) {
                        const int s = std::countr_zero(h), ts = type_at(s);
                        if (TCLASS[ts] > TCLASS[t] || !defended(s, occ2)) mask |= 1u << ts;
                    }
                }
                group(5, t, to, mask);
            }
        }
    }

    void run() {
        const std::array<Bitboard, 6>& mine = by[ci];
        const std::array<Bitboard, 6>& theirs = by[oi];
        Bitboard attacked = 0;
        for (const Bitboard b : theirs) attacked |= b;
        if (attacked & bit(kc)) return;  // in check
        const Bitboard empty = ~occ;
        const Bitboard opn = enemy & ~enemy_pawns;  // the enemy's pieces but pawns, its king too
        const Bitboard ekb = bit(ek);
        const Bitboard held = theirs[0] | theirs[1] | theirs[5];  // defended by an enemy leaper: stays defended
        // Landing squares no enemy piece of a lower class than the mover's attacks now.
        const Bitboard low1 = theirs[0], low2 = low1 | theirs[1] | theirs[2], low3 = low2 | theirs[3];
        const Bitboard one = pawn_push_set(c, pieces(c, 0)) & empty;
        const Bitboard start = c == Color::White ? RANK_BB[1] : RANK_BB[6];
        const Bitboard dest[5] = {(one | (pawn_push_set(c, one & pawn_push_set(c, pieces(c, 0) & start)) & empty)) & ~(RANK_BB[0] | RANK_BB[7]),
                                  mine[1] & empty & ~low1, mine[2] & empty & ~low1, mine[3] & empty & ~low2,
                                  mine[4] & empty & ~low3};
        // Each mover's possible fork targets: the king, higher classes, and the rest unless an enemy leaper holds them.
        const Bitboard minors = pieces(o, 1) | pieces(o, 2), rooks = pieces(o, 3), queens = pieces(o, 4);
        const Bitboard loose = ~held;
        tg[0] = opn;
        tg[1] = tg[2] = ekb | rooks | queens | (minors & loose);
        tg[3] = ekb | queens | ((minors | rooks) & loose);
        tg[4] = ekb | ((minors | rooks | queens) & loose);
        // Squares attacked twice from a set: a fork's landing squares.
        const auto twice = [](Bitboard set, auto&& from) {
            Bitboard once = 0, two = 0;
            for (; set; set &= set - 1) {
                const Bitboard a = from(std::countr_zero(set));
                two |= once & a;
                once |= a;
            }
            return two;
        };
        Bitboard cand[5] = {0, 0, 0, 0, 0}, fork[5] = {0, 0, 0, 0, 0}, line[5] = {0, 0, 0, 0, 0};
        if (dest[0] && (tg[0] & (tg[0] - 1))) fork[0] = twice(tg[0], [&](int s) { return pawn_attacks(o, s); }) & dest[0];
        if (dest[1] && (tg[1] & (tg[1] - 1))) fork[1] = twice(tg[1], [&](int s) { return knight_attacks(s); }) & dest[1];
        if (dest[2] | dest[3] | dest[4]) {
            const Bitboard occs = occ & ~(pieces(c, 2) | pieces(c, 3) | pieces(c, 4));
            const bool diag = (dest[2] | dest[4]) != 0, orth = (dest[3] | dest[4]) != 0;
            Bitboard once[3] = {0, 0, 0}, two[3] = {0, 0, 0}, line_t[5] = {0, 0, 0, 0, 0};
            const auto far = [&](Bitboard from_s, int s, int q) {
                return from_s & line_through(s, q) & ~squares_between(s, q) & ~bit(q) & empty;
            };
            for (Bitboard b = opn; b; b &= b - 1) {
                const int s = std::countr_zero(b);
                const Bitboard sq = bit(s);
                const Bitboard bs = diag ? bishop_attacks(s, occs) : 0, rs = orth ? rook_attacks(s, occs) : 0;
                const Bitboard a[3] = {(tg[2] & sq) ? bs : 0, (tg[3] & sq) ? rs : 0, (tg[4] & sq) ? (bs | rs) : 0};
                for (int k = 0; k < 3; ++k) {
                    two[k] |= once[k] & a[k];
                    once[k] |= a[k];
                }
                // Lines: the squares beyond this piece from the next enemy piece behind it. A checking skewer's front
                // is the king and its back a possible target of the slider; a skewer's or pin's front is a possible
                // target and its back any enemy piece but a pawn.
                if (s == ek) {
                    for (int t = 2; t <= 4; ++t) {
                        const Bitboard partners = opn & tg[t] & ~ekb;
                        if (t != 3)
                            for (Bitboard p = bs & partners; p; p &= p - 1) line_t[t] |= far(bs, s, std::countr_zero(p));
                        if (t != 2)
                            for (Bitboard p = rs & partners; p; p &= p - 1) line_t[t] |= far(rs, s, std::countr_zero(p));
                    }
                } else if (sq & (tg[2] | tg[3] | tg[4])) {
                    Bitboard fd = 0, fo = 0;
                    for (Bitboard p = bs & opn; p; p &= p - 1) fd |= far(bs, s, std::countr_zero(p));
                    for (Bitboard p = rs & opn; p; p &= p - 1) fo |= far(rs, s, std::countr_zero(p));
                    if (tg[2] & sq) line_t[2] |= fd;
                    if (tg[3] & sq) line_t[3] |= fo;
                    if (tg[4] & sq) line_t[4] |= fd | fo;
                }
            }
            for (int k = 0; k < 3; ++k) fork[2 + k] = two[k] & dest[2 + k];
            for (int t = 2; t <= 4; ++t) line[t] = line_t[t] & dest[t];
        }
        for (int t = 0; t <= 4; ++t) {
            cand[t] = fork[t] | line[t];
            for (Bitboard b = cand[t]; b; b &= b - 1) {
                const int to = std::countr_zero(b);
                at(t, to, (fork[t] & bit(to)) != 0, (line[t] & bit(to)) != 0);
            }
        }
        discovered();
    }
};
}  // namespace

void relation_pairs(const Position& pos, unsigned bits, RelationPairs& out) {
    REL_START;
    bits &= ~family_off;
    int n = 0;
    const Bitboard occ = pos.occupied();
    const Bitboard targets = occ & ~(pos.pieces(WK) | pos.pieces(BK));
    // With one block only, the other's targets (the attacker's own pieces, or the enemy's) are left out here.
    const bool threats = (bits & RelThreats) != 0, support = (bits & RelSupport) != 0;
    // The extras (test 269): the squares next to each king and each side's passers' stop squares, whose attackers come
    // from each piece's attacks below; the x-rays from each slider's attacks with its first blockers taken off.
    const bool extras = (bits & RelExtras) != 0;
    Bitboard zone[2] = {0, 0};
    int xn = 0, pn = 0;
    bool over = false;
    out.stops[0] = out.stops[1] = 0;
    if (extras) {
        for (int c = 0; c < 2; ++c) {
            const Color cp = static_cast<Color>(c);
            const Bitboard king = pos.pieces(piece_of(cp, 5));
            if (king) zone[c] = king_attacks(std::countr_zero(king));
            const Bitboard own = pos.pieces(piece_of(cp, 0)), enemy = pos.pieces(piece_of(opposite(cp), 0));
            for (Bitboard b = own; b; b &= b - 1) {
                const int s = std::countr_zero(b), r = s >> 3;
                const Bitboard file = FILE_A_BB << (s & 7);
                const Bitboard files = file | ((file & ~FILE_H_BB) << 1) | ((file & ~FILE_A_BB) >> 1);
                const Bitboard ahead = cp == Color::White ? (r >= 7 ? 0 : ~Bitboard{0} << ((r + 1) * 8)) : (Bitboard{1} << (r * 8)) - 1;
                if ((enemy & files & ahead) || (own & file & ahead)) continue;
                out.stops[c] |= bit(cp == Color::White ? s + 8 : s - 8);
            }
        }
    }
    const auto pressed = [&](std::uint32_t kind, int c, int p, int a, Bitboard to) {
        for (; to; to &= to - 1) {
            if (pn == static_cast<int>(out.press.size())) {
                over = true;
                return;
            }
            out.press[static_cast<std::size_t>(pn++)] = kind << 25 | static_cast<std::uint32_t>(c) << 24 | static_cast<std::uint32_t>(p) << 16 |
                                                        static_cast<std::uint32_t>(a) << 10 | static_cast<std::uint32_t>(std::countr_zero(to)) << 4;
        }
    };
    // Each piece type's pieces with the type known when compiled (test 275): its attacks without the switch, the
    // x-rays for the sliders alone; the pressure's four lists looked at only when the attacks reach a stop or king square.
    const Bitboard hot = out.stops[0] | out.stops[1] | zone[0] | zone[1];
    const bool typed = !keep_all && (bits & RelCentred);
    const auto pieces = [&]<int TA>(std::integral_constant<int, TA>, Color ca) {
        const int p = static_cast<int>(piece_of(ca, TA));
        Bitboard wanted = targets & ((threats ? pos.occupancy(opposite(ca)) : 0) | (support ? pos.occupancy(ca) : 0));
        if (typed) {  // only the kept cells' target types (keep_targets)
            wanted = 0;
            const unsigned kt = threats ? keep_targets[TA] : 0u, ks = support ? keep_targets[6 + TA] : 0u;
            for (int tb = 0; tb < 5; ++tb) {
                if (kt >> tb & 1) wanted |= pos.pieces(piece_of(opposite(ca), tb));
                if (ks >> tb & 1) wanted |= pos.pieces(piece_of(ca, tb));
            }
            if (!wanted && !extras) return;
        }
        for (Bitboard b = pos.pieces(static_cast<Piece>(p)); b; b &= b - 1) {
            const int s = std::countr_zero(b);
            const Bitboard att = piece_attacks(TA, ca, s, occ);
            for (Bitboard h = att & wanted; h; h &= h - 1) {
                const int t = std::countr_zero(h);
                // Ascending as found: pieces in order, each one's squares and then its targets from the lowest.
                out.v[static_cast<std::size_t>(n++)] = static_cast<std::uint32_t>(p) << 16 | static_cast<std::uint32_t>(s) << 10 |
                                                       static_cast<std::uint32_t>(t) << 4 | static_cast<std::uint32_t>(pos.piece_at(t));
            }
            if (!extras) continue;
            if (att & hot) {
                pressed(0, 0, p, s, att & out.stops[0]);
                pressed(0, 1, p, s, att & out.stops[1]);
                // A king isn't counted against its own neighbour squares.
                if (!(TA == 5 && ca == Color::White)) pressed(1, 0, p, s, att & zone[0]);
                if (!(TA == 5 && ca == Color::Black)) pressed(1, 1, p, s, att & zone[1]);
            }
            if constexpr (TA >= 2 && TA <= 4) {
                // The second piece along each line: the attacks again with the first blockers off the board.
                const Bitboard first = att & occ, rest = occ ^ first;
                for (Bitboard h = piece_attacks(TA, ca, s, rest) & rest; h; h &= h - 1) {
                    const int t = std::countr_zero(h);
                    const int between = std::countr_zero(squares_between(s, t) & occ);
                    if (xn == static_cast<int>(out.xray.size())) {
                        over = true;
                        break;
                    }
                    out.xray[static_cast<std::size_t>(xn++)] =
                        static_cast<std::uint32_t>(colour_of(pos.piece_at(between)) == ca ? 0 : 1) << 20 | static_cast<std::uint32_t>(p) << 16 |
                        static_cast<std::uint32_t>(s) << 10 | static_cast<std::uint32_t>(t) << 4 | static_cast<std::uint32_t>(pos.piece_at(t));
                }
            }
        }
    };
    // The pieces in the order of their numbers (WP .. WK, BP .. BK), as before: the pairs' list stays ascending.
    // Nothing to walk for when neither the direct relations nor the extras are wanted (the hybrid path's lists).
    for (const Color ca : {Color::White, Color::Black}) {
        if (!threats && !support && !extras) break;
        pieces(std::integral_constant<int, 0>{}, ca);
        pieces(std::integral_constant<int, 1>{}, ca);
        pieces(std::integral_constant<int, 2>{}, ca);
        pieces(std::integral_constant<int, 3>{}, ca);
        pieces(std::integral_constant<int, 4>{}, ca);
        pieces(std::integral_constant<int, 5>{}, ca);
    }
    out.n = n;
    out.xray_n = xn;
    out.press_n = pn;
    out.extras_ready = extras && !over;
    REL_MARK(12);
    if (bits & RelPawns) {
        // The pawn contacts: each side's attacks (pawns, the king, all), then each pawn's state.
        const Bitboard pawns[2] = {pos.pieces(WP), pos.pieces(BP)};
        const Bitboard all[2] = {attacked_by(pos, Color::White), attacked_by(pos, Color::Black)};
        const Bitboard by_pawn[2] = {pawn_attack_set(Color::White, pawns[0]), pawn_attack_set(Color::Black, pawns[1])};
        const Bitboard by_king[2] = {pos.pieces(WK) ? king_attacks(std::countr_zero(pos.pieces(WK))) : 0,
                                     pos.pieces(BK) ? king_attacks(std::countr_zero(pos.pieces(BK))) : 0};
        out.king_held = out.king_free = out.loose = 0;
        for (int c = 0; c < 2; ++c) {
            const Bitboard contact = pawns[c] & by_king[c ^ 1] & ~by_pawn[c];
            out.king_held |= contact & all[c];
            out.king_free |= contact & ~all[c];
            out.loose |= pawns[c] & all[c ^ 1] & ~all[c];
        }
    }
    REL_MARK(13);
    const bool kings_on = pos.pieces(WK) && pos.pieces(BK);
    const auto dist = [](int a, int b) { return std::max(std::abs((a & 7) - (b & 7)), std::abs((a >> 3) - (b >> 3))); };
    out.geometry_ready = (bits & RelGeometry) && kings_on;
    if (out.geometry_ready) {
        // The passers' geometry (square_features.h), as relations() numbered it a view (test 270: found once here).
        for (int c = 0; c < 2; ++c) {
            const Color cp = static_cast<Color>(c), co = opposite(cp);
            const Bitboard own = pos.pieces(piece_of(cp, 0)), enemy = pos.pieces(piece_of(co, 0));
            const int ko = std::countr_zero(pos.pieces(piece_of(cp, 5))), ke = std::countr_zero(pos.pieces(piece_of(co, 5)));
            const int pieces = (pos.pieces(piece_of(co, 1)) | pos.pieces(piece_of(co, 2)) | pos.pieces(piece_of(co, 3)) |
                                pos.pieces(piece_of(co, 4))) != 0;
            std::uint32_t raced = 0;
            int k = 0;
            for (Bitboard b = own; b; b &= b - 1) {
                const int s = std::countr_zero(b), r = s >> 3, f = s & 7;
                const Bitboard file = FILE_A_BB << f;
                const Bitboard files = file | ((file & ~FILE_H_BB) << 1) | ((file & ~FILE_A_BB) >> 1);
                const Bitboard ahead = cp == Color::White ? (r >= 7 ? 0 : ~Bitboard{0} << ((r + 1) * 8)) : (Bitboard{1} << (r * 8)) - 1;
                if ((enemy & files & ahead) || (own & file & ahead)) continue;
                const int rank = cp == Color::White ? r : 7 - r;  // relative, 1-6
                const int promo = cp == Color::White ? 56 + f : f;
                const int moves = 7 - rank - (rank == 1 ? 1 : 0);
                const int margin = std::clamp(dist(ke, promo) - moves, -3, 3);
                raced |= 1u << ((margin + 3) * 2 + pieces);
                int behind_code = 0, seventh = 0;
                const Bitboard behind = file & ~ahead & ~bit(s) & occ;
                if (behind) {
                    const int q = cp == Color::White ? 63 - std::countl_zero(behind) : std::countr_zero(behind);
                    const Piece pq = pos.piece_at(q);
                    if (type_of(pq) == 3) behind_code = colour_of(pq) == cp ? 1 : 2;
                }
                if (rank == 6 && !(occ & bit(promo))) {
                    const Bitboard at = pos.attackers_to(promo, occ);
                    seventh = 1 + ((at & pos.occupancy(co)) && !(at & pos.occupancy(cp)));
                }
                out.passers[c][static_cast<std::size_t>(k++)] =
                    static_cast<std::uint32_t>(s) | static_cast<std::uint32_t>(dist(ko, promo)) << 6 | static_cast<std::uint32_t>(dist(ke, promo)) << 9 |
                    static_cast<std::uint32_t>(behind_code) << 12 | static_cast<std::uint32_t>(seventh) << 14 | static_cast<std::uint32_t>(promo) << 16;
            }
            out.race[c] = raced;
            out.passers_n[c] = k;
        }
    }
    REL_MARK(14);
    out.king_ready = (bits & RelKing) && kings_on;
    if (out.king_ready) {
        // King attack geometry (square_features.h), each king's keys as masks (test 270: found once here).
        const bool queens_on = (pos.pieces(WQ) | pos.pieces(BQ)) != 0;
        for (int c = 0; c < 2; ++c) {
            const Color ck = static_cast<Color>(c), co = opposite(ck);
            const int k = std::countr_zero(pos.pieces(piece_of(ck, 5)));
            const Bitboard mine = pos.occupancy(ck), theirs = pos.occupancy(co);
            const Bitboard my_king = pos.pieces(piece_of(ck, 5)), their_king = pos.pieces(piece_of(co, 5));
            const Bitboard zone = king_attacks(k);
            const Bitboard queens = pos.pieces(piece_of(co, 4));
            std::uint64_t seen = 0;
            if (queens) {
                int defended = 0;
                Bitboard zone_attackers = 0;
                for (Bitboard z = zone; z; z &= z - 1) {
                    const Bitboard at = pos.attackers_to(std::countr_zero(z), occ);
                    if (at & mine & ~my_king) ++defended;
                    zone_attackers |= at & theirs & ~their_king;
                }
                const int db = defended <= 2 ? 0 : defended <= 5 ? 1 : 2;
                for (Bitboard q = queens; q; q &= q - 1) {
                    const int s = std::countr_zero(q), d = dist(s, k);
                    if (d > 3) continue;
                    const int attacked = (pos.attackers_to(s, occ) & mine) != 0;
                    const int helpers = std::min(std::popcount(zone_attackers & ~bit(s)), 2);
                    seen |= std::uint64_t{1} << ((((d - 1) * 2 + attacked) * 3 + db) * 3 + helpers);
                }
            }
            out.king_queen[c] = seen;
            std::uint64_t xseen[2] = {0, 0};
            for (int ts = 2; ts <= 4; ++ts) {
                for (Bitboard b = pos.pieces(piece_of(co, ts)); b; b &= b - 1) {
                    const int s = std::countr_zero(b);
                    if (!line_through(s, k)) continue;
                    const bool diagonal = (s & 7) != (k & 7) && (s >> 3) != (k >> 3);
                    if ((ts == 2 && !diagonal) || (ts == 3 && diagonal)) continue;
                    const Bitboard mid = squares_between(s, k) & occ;
                    if (std::popcount(mid) != 1) continue;
                    const int m = std::countr_zero(mid);
                    const Piece pm = pos.piece_at(m);
                    const int tm = type_of(pm);
                    if (tm == 5) continue;
                    const Color cm = colour_of(pm);
                    const int def = (pos.attackers_to(m, occ) & pos.occupancy(cm) & ~bit(s)) != 0;
                    const int hit = (pos.attackers_to(s, occ) & mine) != 0;
                    xseen[cm == ck ? 0 : 1] |= std::uint64_t{1} << ((((ts - 2) * 5 + tm) * 2 + def) * 2 + hit);
                }
            }
            out.king_xray[c][0] = xseen[0];
            out.king_xray[c][1] = xseen[1];
            std::uint32_t pseen = 0;
            for (Bitboard p = zone & pos.pieces(piece_of(co, 0)); p; p &= p - 1) {
                const int s = std::countr_zero(p);
                const int def = (pos.attackers_to(s, occ) & theirs) != 0;
                const int rank = co == Color::White ? s >> 3 : 7 - (s >> 3);
                pseen |= 1u << (def * 12 + (rank - 1) * 2 + (queens_on ? 1 : 0));
            }
            out.king_pawns[c] = pseen;
        }
    }
    REL_MARK(15);
    if (!(bits & (RelEnPrise | RelTactics | RelTrapped))) return;
    // Each side's attacks by type, for two or more en prise and the available tactics.
    const std::array<Bitboard, 6> by[2] = {attacks_by_type(pos, Color::White), attacks_by_type(pos, Color::Black)};
    REL_MARK(16);
    if (bits & RelTactics) {
        // The available tactics (square_features.h): each side's in turn, the groups counted over both.
        out.tactics_n[0] = out.tactics_n[1] = 0;
        out.tactics_over = false;
        int total = 0;
        if (pos.pieces(WK) && pos.pieces(BK))
            for (int c = 0; c < 2 && !out.tactics_over; ++c) TacticFinder{pos, by, c, out, total}.run();
    }
    REL_MARK(17);
    if (bits & RelTrapped) {
        // Trapped pieces (square_features.h): each side's pieces en prise, and those not en prise off their starting
        // squares; for each a search for a safe move that stops at the first (a capture of its class or more first,
        // then the squares no enemy piece attacks now).
        constexpr int CLASS[6] = {0, 1, 1, 2, 3, 4};
        const Bitboard occ_all = pos.occupied();
        for (int c = 0; c < 2; ++c) {
            out.trapped_n[c] = out.idle_n[c] = 0;
            if (!pos.pieces(WK) || !pos.pieces(BK)) continue;
            const Color cc = static_cast<Color>(c), co = opposite(cc);
            const int o = c ^ 1, kc = std::countr_zero(pos.pieces(piece_of(cc, 5)));
            Bitboard all_o = 0, all_c = 0;
            for (const Bitboard b : by[o]) all_o |= b;
            for (const Bitboard b : by[c]) all_c |= b;
            if (all_o & bit(kc)) continue;  // in check
            const Bitboard own = pos.occupancy(cc), enemy = pos.occupancy(co), ek = pos.pieces(piece_of(co, 5));
            const Bitboard by_minor = by[o][1] | by[o][2];
            Bitboard pinned = 0;
            bool pinned_known = false;
            // The starting squares by type (knights, bishops, rooks, queens), the side's first rank.
            constexpr Bitboard HOME[5] = {0, 0x42, 0x24, 0x81, 0x08};
            const int home_shift = c == 0 ? 0 : 56;
            for (int t = 1; t <= 4; ++t)
                for (Bitboard b = pos.pieces(piece_of(cc, t)); b; b &= b - 1) {
                    const int s = std::countr_zero(b);
                    const Bitboard sq = bit(s);
                    const bool lower = (by[o][0] & sq) || (t >= 3 && (by_minor & sq)) || (t == 4 && (by[o][3] & sq));
                    const bool en_prise = lower || ((all_o & sq) && !(all_c & sq));
                    if (!en_prise && ((HOME[t] << home_shift) & sq)) continue;
                    if (!pinned_known) {
                        pinned_known = true;
                        const Bitboard snipers = (bishop_attacks(kc, 0) & (pos.pieces(piece_of(co, 2)) | pos.pieces(piece_of(co, 4)))) |
                                                 (rook_attacks(kc, 0) & (pos.pieces(piece_of(co, 3)) | pos.pieces(piece_of(co, 4))));
                        for (Bitboard p = snipers; p; p &= p - 1) {
                            const Bitboard between = squares_between(kc, std::countr_zero(p)) & occ_all;
                            if (between && !(between & (between - 1)) && (between & own)) pinned |= between;
                        }
                    }
                    Bitboard dests = piece_attacks(t, cc, s, occ_all) & ~own & ~ek;
                    if (pinned & sq) dests &= line_through(kc, s);
                    // Enemy pieces of its class or higher (a capture of one is safe), and of a lower class.
                    Bitboard high = 0, low = 0;
                    for (int u = 0; u <= 4; ++u) (CLASS[u] >= CLASS[t] ? high : low) |= pos.pieces(piece_of(co, u));
                    if (dests & high) continue;
                    bool safe = false;
                    for (const Bitboard part : {dests & ~all_o, dests & all_o})
                        for (Bitboard d = part; d && !safe; d &= d - 1) {
                            const int to = std::countr_zero(d);
                            const Bitboard occ2 = (occ_all ^ sq) | bit(to);
                            const Bitboard around = pos.attackers_to(to, occ2);
                            if (!(around & enemy)) safe = true;
                            else if (!(around & enemy & low) && (around & own & ~sq)) safe = true;
                        }
                    if (safe) continue;
                    if (!en_prise) {
                        if (out.idle_n[c] < 16)
                            out.idle[c][static_cast<std::size_t>(out.idle_n[c]++)] = {
                                static_cast<std::uint8_t>(s), static_cast<std::uint8_t>(t), static_cast<std::uint8_t>(dests == 0)};
                        continue;
                    }
                    if (out.trapped_n[c] == 16) continue;
                    int lowest = 0;
                    while (!(by[o][static_cast<std::size_t>(lowest)] & sq)) ++lowest;
                    out.trapped[c][static_cast<std::size_t>(out.trapped_n[c]++)] = {
                        static_cast<std::uint8_t>(s), static_cast<std::uint8_t>(t), static_cast<std::uint8_t>(lowest)};
                }
        }
    }
    REL_MARK(18);
    if (bits & RelEnPrise) {
        // Two or more en prise: each piece's state (square_features.h).
        Bitboard all[2] = {0, 0};
        for (int c = 0; c < 2; ++c)
            for (const Bitboard b : by[c]) all[c] |= b;
        for (int c = 0; c < 2; ++c) {
            const int o = c ^ 1;
            const Color co = static_cast<Color>(o);
            const Bitboard by_minor = by[o][1] | by[o][2];
            int k = 0;
            for (int t = 0; t <= 4; ++t)
                for (Bitboard b = pos.pieces(piece_of(static_cast<Color>(c), t)); b; b &= b - 1) {
                    const int s = std::countr_zero(b);
                    const Bitboard sq = bit(s);
                    const bool lower = (t >= 1 && (by[o][0] & sq)) || (t >= 3 && (by_minor & sq)) || (t == 4 && (by[o][3] & sq));
                    if (!lower && !((all[o] & sq) && !(all[c] & sq))) continue;
                    if (k == 16) continue;  // no legal position has more than 15 besides the king
                    int lowest = 0;
                    while (!(by[o][static_cast<std::size_t>(lowest)] & sq)) ++lowest;
                    out.en_prise[c][static_cast<std::size_t>(k++)] = {static_cast<std::uint8_t>(s), static_cast<std::uint8_t>(t),
                                                                      static_cast<std::uint8_t>(lowest),
                                                                      pos.attackers_to(s, occ) & pos.occupancy(co)};
                }
            out.en_prise_n[c] = k;
        }
    }
    REL_MARK(19);
}

void relation_changes(const Position& pos, const MoveChanges& changes, unsigned bits, RelationDelta& delta) {
    delta.n_out = delta.n_in = 0;
    delta.overflow = false;
    const bool threats = (bits & RelThreats) != 0, support = (bits & RelSupport) != 0;
    // The board before the move, from the one after it: the occupancy, each side's, the kings; `dirty` the squares
    // whose occupant changed. Every other square holds the same piece before and after.
    Bitboard occ[2], side[2][2], kings[2];
    occ[1] = pos.occupied();
    side[1][0] = pos.occupancy(Color::White);
    side[1][1] = pos.occupancy(Color::Black);
    kings[1] = pos.pieces(WK) | pos.pieces(BK);
    occ[0] = occ[1], side[0][0] = side[1][0], side[0][1] = side[1][1], kings[0] = kings[1];
    Bitboard dirty = 0;
    for (int i = 0; i < changes.count; ++i) {
        const PieceChange& c = changes.list[i];
        if (c.to < 0) continue;
        const Bitboard b = bit(c.to);
        occ[0] &= ~b, side[0][static_cast<int>(colour_of(c.piece))] &= ~b, kings[0] &= ~b;
        dirty |= b;
    }
    for (int i = 0; i < changes.count; ++i) {
        const PieceChange& c = changes.list[i];
        if (c.from < 0) continue;
        const Bitboard b = bit(c.from);
        occ[0] |= b, side[0][static_cast<int>(colour_of(c.piece))] |= b;
        if (type_of(c.piece) == 5) kings[0] |= b;
        dirty |= b;
    }
    // The piece on a square before the move (NO_PIECE: none).
    const auto before = [&](int s) {
        for (int i = 0; i < changes.count; ++i)
            if (changes.list[i].from == s) return changes.list[i].piece;
        return (dirty & bit(s)) ? NO_PIECE : pos.piece_at(s);
    };
    // Only the kept cells' pairs (keep_targets) with dropped direct cells and the target-centred encoding.
    const bool typed = !keep_all && (bits & RelCentred);
    const auto put = [&](int k, Piece p, int s, Piece q, int t) {
        if (typed && !(keep_targets[static_cast<std::size_t>(((p >= BP) == (q >= BP)) * 6 + type_of(p))] >> type_of(q) & 1)) return;
        int& n = k ? delta.n_in : delta.n_out;
        if (n == RELATION_DELTA_MAX) {
            delta.overflow = true;
            return;
        }
        (k ? delta.in : delta.out)[static_cast<std::size_t>(n++)] =
            static_cast<std::uint32_t>(p) << 16 | static_cast<std::uint32_t>(s) << 10 | static_cast<std::uint32_t>(t) << 4 |
            static_cast<std::uint32_t>(q);
    };
    // The targets a piece of colour `c` takes in state k (0 before, 1 after): occupied squares but the kings', the
    // other side's for threats, its own for support.
    const auto wanted = [&](int k, Color c) {
        const int us = static_cast<int>(c);
        return occ[k] & ~kings[k] & ((threats ? side[k][us ^ 1] : 0) | (support ? side[k][us] : 0));
    };
    // With `typed`: the squares (after the move) of the target types an attacker of type t and colour c keeps, and
    // the pieces of the attacker types a target of type t and colour c keeps; off the changed squares the same
    // before and after.
    const auto kept_targets = [&](int t, Color c) {
        Bitboard w = 0;
        const unsigned kt = threats ? keep_targets[static_cast<std::size_t>(t)] : 0u;
        const unsigned ks = support ? keep_targets[static_cast<std::size_t>(6 + t)] : 0u;
        for (int tb = 0; tb < 5; ++tb) {
            if (kt >> tb & 1) w |= pos.pieces(piece_of(opposite(c), tb));
            if (ks >> tb & 1) w |= pos.pieces(piece_of(c, tb));
        }
        return w;
    };
    const auto kept_attackers = [&](int t, Color c) {
        Bitboard w = 0;
        const unsigned kt = threats ? keep_attackers[static_cast<std::size_t>(t)] : 0u;
        const unsigned ks = support ? keep_attackers[static_cast<std::size_t>(5 + t)] : 0u;
        for (int ta = 0; ta < 6; ++ta) {
            if (kt >> ta & 1) w |= pos.pieces(piece_of(opposite(c), ta));
            if (ks >> ta & 1) w |= pos.pieces(piece_of(c, ta));
        }
        return w;
    };
    // The pieces off the changed squares (the same before and after) that attack square s in state k.
    const Bitboard knights = pos.pieces(WN) | pos.pieces(BN), diagonal = pos.pieces(WB) | pos.pieces(BB) | pos.pieces(WQ) | pos.pieces(BQ);
    const Bitboard straight = pos.pieces(WR) | pos.pieces(BR) | pos.pieces(WQ) | pos.pieces(BQ);
    Bitboard sliders = 0;  // bishops, rooks and queens off the changed squares whose lines a changed square opened or closed
    for (Bitboard d = dirty; d; d &= d - 1) {
        const int s = std::countr_zero(d);
        const Bitboard on_diagonal[2] = {bishop_attacks(s, occ[0]) & diagonal, bishop_attacks(s, occ[1]) & diagonal};
        const Bitboard on_line[2] = {rook_attacks(s, occ[0]) & straight, rook_attacks(s, occ[1]) & straight};
        if ((occ[0] ^ occ[1]) & bit(s)) sliders |= on_diagonal[0] | on_diagonal[1] | on_line[0] | on_line[1];
        for (int k = 0; k < 2; ++k) {
            const Piece x = k ? pos.piece_at(s) : before(s);
            if (x == NO_PIECE) continue;
            const Color cx = colour_of(x);
            const int tx = type_of(x);
            // As the attacker: every target it takes (a target on a changed square too: given here, once).
            const Bitboard takes = typed ? wanted(k, cx) & (kept_targets(tx, cx) | dirty) : wanted(k, cx);
            if (takes)
                for (Bitboard h = piece_attacks(tx, cx, s, occ[k]) & takes; h; h &= h - 1) {
                    const int t = std::countr_zero(h);
                    put(k, x, s, k ? pos.piece_at(t) : before(t), t);
                }
            if (tx == 5) continue;  // a king is no target
            // As the target: its attackers off the changed squares, those the bits (and the kept cells) take.
            const Bitboard attackers =
                ((pawn_attack_set(Color::Black, bit(s)) & pos.pieces(WP)) | (pawn_attack_set(Color::White, bit(s)) & pos.pieces(BP)) |
                 (knight_attacks(s) & knights) | (king_attacks(s) & kings[1]) | on_diagonal[k] | on_line[k]) &
                ~dirty & ((threats ? side[1][static_cast<int>(cx) ^ 1] : 0) | (support ? side[1][static_cast<int>(cx)] : 0)) &
                (typed ? kept_attackers(tx, cx) : ~Bitboard{0});
            for (Bitboard a = attackers; a; a &= a - 1) {
                const int f = std::countr_zero(a);
                put(k, pos.piece_at(f), f, x, s);
            }
        }
    }
    // The sliders whose lines changed: their targets off the changed squares, before against after.
    for (Bitboard b = sliders & ~dirty; b; b &= b - 1) {
        const int s = std::countr_zero(b);
        const Piece x = pos.piece_at(s);
        const Color cx = colour_of(x);
        // Off the changed squares: the same in both states.
        const Bitboard targets = wanted(1, cx) & ~dirty & (typed ? kept_targets(type_of(x), cx) : ~Bitboard{0});
        if (!targets) continue;
        const Bitboard was = piece_attacks(type_of(x), cx, s, occ[0]) & targets, is = piece_attacks(type_of(x), cx, s, occ[1]) & targets;
        for (Bitboard h = was & ~is; h; h &= h - 1) put(0, x, s, pos.piece_at(std::countr_zero(h)), std::countr_zero(h));
        for (Bitboard h = is & ~was; h; h &= h - 1) put(1, x, s, pos.piece_at(std::countr_zero(h)), std::countr_zero(h));
    }
}


namespace {

// Ascending, as std::sort (test 273: std::sort on a view's list in the numbering's order was 34.7% of family R's
// detection, test 271; test 272's network and branchless merge was slower): an LSD radix sort by 6-bit digits, every
// digit's counts in one pass, as many passes as the list's largest value needs, a pass skipped when every value has the
// same digit; short lists by insertion. `tmp` has room for n.
void sort_inputs(std::uint32_t* a, int n, std::uint32_t* tmp) {
    if (n < 24) {
        for (int i = 1; i < n; ++i) {
            const std::uint32_t x = a[i];
            int j = i - 1;
            while (j >= 0 && a[j] > x) {
                a[j + 1] = a[j];
                --j;
            }
            a[j + 1] = x;
        }
        return;
    }
    std::uint16_t cnt[4][64] = {};
    std::uint32_t any = 0;
    for (int i = 0; i < n; ++i) {
        const std::uint32_t x = a[i];
        any |= x;
        ++cnt[0][x & 63];
        ++cnt[1][(x >> 6) & 63];
        ++cnt[2][(x >> 12) & 63];
        ++cnt[3][(x >> 18) & 63];
    }
    if (any >> 24) {  // family R's blocks are far under 2^24; four passes cover that
        std::sort(a, a + n);
        return;
    }
    const int passes = (std::bit_width(any) + 5) / 6;
    std::uint32_t* src = a;
    std::uint32_t* dst = tmp;
    for (int p = 0; p < passes; ++p) {
        std::uint16_t* c = cnt[p];
        const int shift = 6 * p;
        if (c[(src[0] >> shift) & 63] == n) continue;  // one digit for all: the pass would change nothing
        std::uint16_t sum = 0;
        for (int d = 0; d < 64; ++d) {
            const std::uint16_t k = c[d];
            c[d] = sum;
            sum = static_cast<std::uint16_t>(sum + k);
        }
        for (int i = 0; i < n; ++i) {
            const std::uint32_t x = src[i];
            dst[c[(x >> shift) & 63]++] = x;
        }
        std::swap(src, dst);
    }
    if (src != a) std::copy_n(src, n, a);
}

}  // namespace

int relations(const Position& pos, unsigned bits, Color view, int flip, std::uint32_t* out, const RelationPairs* pairs,
              bool skip_direct, bool* rel_void) {
    REL_START;
    std::uint32_t buf[4096];  // the most a legal position can have is under 1,500, and 1,280 more available tactics
    int n = 0;
    const Bitboard occ = pos.occupied();
    const auto direct = static_cast<std::uint32_t>(REL_CENTRED);
    const std::uint32_t support_base = (bits & RelThreats) ? direct : 0;
    const std::uint32_t extras_base = support_base + ((bits & RelSupport) ? direct : 0);
    // The families found (family_off's taken out, and the direct relations with skip_direct); the block's layout
    // stays `bits`'.
    const unsigned det = bits & ~family_off & ~(skip_direct ? RelThreats | RelSupport : 0u);
    const auto vs = [&](int s) { return own_square(view, s) ^ flip; };
    const auto rel = [&](Color c) { return c == view ? 0 : 1; };
    const auto put = [&](std::uint32_t i) { buf[n++] = i; };

    RelationPairs own;
    if (!pairs && (det & (RelThreats | RelSupport | RelExtras))) {
        relation_pairs(pos, bits, own);
        pairs = &own;
    }
    REL_MARK(0);
    if (det & (RelThreats | RelSupport))
        for (int k = 0; k < pairs->n; ++k) put(relation_input(pairs->v[static_cast<std::size_t>(k)], bits, view, flip));

    REL_MARK(1);
    if ((det & RelExtras) && pairs->extras_ready && !extras_by_walk) {
        // The extras from the board's lists (relation_pairs()), numbered for this view: the same inputs as the walk
        // below (test 269's check).
        const std::uint32_t xs = extras_base + REL_XRAY, pp = xs + REL_XRAY, pb = pp + REL_PASSER_PRESSURE,
                            ka = pb + REL_PASSER_BLOCK;
        for (int k = 0; k < pairs->xray_n; ++k) {
            const std::uint32_t e = pairs->xray[static_cast<std::size_t>(k)];
            const Piece ps = static_cast<Piece>(e >> 16 & 15), q = static_cast<Piece>(e & 15);
            const int ts = type_of(ps), s = static_cast<int>(e >> 10 & 63), t = static_cast<int>(e >> 4 & 63);
            const Color cs = colour_of(ps), ct = colour_of(q);
            const int tt = type_of(q), tv = vs(t);
            const int target = tt == 5 ? REL_TARGETS + tv : target_index(tt, tv);
            put((ct != cs ? extras_base : xs) +
                static_cast<std::uint32_t>(((rel(ct) * 368 + target) * 16 + xray_line(ts, vs(s), tv)) * 2 + static_cast<int>(e >> 20 & 1)));
        }
        for (int k = 0; k < pairs->press_n; ++k) {
            const std::uint32_t e = pairs->press[static_cast<std::size_t>(k)];
            const Piece pa = static_cast<Piece>(e >> 16 & 15);
            const int c = static_cast<int>(e >> 24 & 1), a = static_cast<int>(e >> 10 & 63), t = static_cast<int>(e >> 4 & 63), tv = vs(t);
            const Color cc = static_cast<Color>(c);
            const std::uint32_t base = (e >> 25) ? ka : pp;
            put(base + static_cast<std::uint32_t>(((rel(cc) * 64 + tv) * REL_CLASSES + relation_line(type_of(pa), vs(a), tv)) * 2 +
                                                  (colour_of(pa) == cc ? 0 : 1)));
        }
        for (int c = 0; c < 2; ++c) {
            const Color cp = static_cast<Color>(c);
            for (Bitboard b = pairs->stops[c] & occ; b; b &= b - 1) {
                const int stop = std::countr_zero(b);
                const Piece q = pos.piece_at(stop);
                put(pb + static_cast<std::uint32_t>(((rel(cp) * 64 + vs(stop)) * 6 + type_of(q)) * 2 + (colour_of(q) == cp ? 0 : 1)));
            }
        }
    } else if (det & RelExtras) {
        const std::uint32_t xs = extras_base + REL_XRAY, pp = xs + REL_XRAY, pb = pp + REL_PASSER_PRESSURE,
                            ka = pb + REL_PASSER_BLOCK;
        // X-rays: along each of a slider's lines, the first piece and the one behind it.
        for (int p = WP; p <= BK; ++p) {
            const int ts = type_of(p);
            if (ts < 2 || ts > 4) continue;
            const Color cs = colour_of(static_cast<Piece>(p));
            for (Bitboard b = pos.pieces(static_cast<Piece>(p)); b; b &= b - 1) {
                const int s = std::countr_zero(b), f = s & 7, r = s >> 3;
                for (const auto& d : REL_KING) {
                    const bool diagonal = d[0] != 0 && d[1] != 0;
                    if ((ts == 2 && !diagonal) || (ts == 3 && diagonal)) continue;
                    int seen = 0, between = -1;
                    for (int x = f + d[0], y = r + d[1]; x >= 0 && x < 8 && y >= 0 && y < 8; x += d[0], y += d[1]) {
                        const int t = y * 8 + x;
                        if (!(occ & bit(t))) continue;
                        if (seen++ == 0) {
                            between = t;
                            continue;
                        }
                        const Piece q = pos.piece_at(t);
                        const Color ct = colour_of(q);
                        const int tt = type_of(q), tv = vs(t);
                        const int target = tt == 5 ? REL_TARGETS + tv : target_index(tt, tv);
                        const int own_between = colour_of(pos.piece_at(between)) == cs ? 0 : 1;
                        put((ct != cs ? extras_base : xs) +
                            static_cast<std::uint32_t>(((rel(ct) * 368 + target) * 16 + xray_line(ts, vs(s), tv)) * 2 + own_between));
                        break;
                    }
                }
            }
        }
        // Every piece of either side attacking square t, but those on `skip`: f(attacker's colour, type, square).
        const auto attackers = [&](int t, Bitboard skip, auto&& f) {
            for (int p = WP; p <= BK; ++p) {
                const Color ca = colour_of(static_cast<Piece>(p));
                const int ta = type_of(p);
                const Bitboard from = ta == 0 ? pawn_attack_set(opposite(ca), bit(t)) : piece_attacks(ta, ca, t, occ);
                for (Bitboard b = from & pos.pieces(static_cast<Piece>(p)) & ~skip; b; b &= b - 1) f(ca, ta, std::countr_zero(b));
            }
        };
        // Passed pawns' stop squares: who bears on each, and the piece standing on it.
        for (int c = 0; c < 2; ++c) {
            const Color cp = static_cast<Color>(c);
            const Bitboard own = pos.pieces(piece_of(cp, 0)), enemy = pos.pieces(piece_of(opposite(cp), 0));
            for (Bitboard b = own; b; b &= b - 1) {
                const int s = std::countr_zero(b), r = s >> 3;
                const Bitboard file = FILE_A_BB << (s & 7);
                const Bitboard files = file | ((file & ~FILE_H_BB) << 1) | ((file & ~FILE_A_BB) >> 1);
                const Bitboard ahead = cp == Color::White ? (r >= 7 ? 0 : ~Bitboard{0} << ((r + 1) * 8)) : (Bitboard{1} << (r * 8)) - 1;
                if ((enemy & files & ahead) || (own & file & ahead)) continue;
                const int stop = cp == Color::White ? s + 8 : s - 8, sv = vs(stop);
                const int side = rel(cp);
                attackers(stop, 0, [&](Color ca, int ta, int a) {
                    put(pp + static_cast<std::uint32_t>(((side * 64 + sv) * REL_CLASSES + relation_line(ta, vs(a), sv)) * 2 + (ca == cp ? 0 : 1)));
                });
                const Piece q = pos.piece_at(stop);
                if (q != NO_PIECE)
                    put(pb + static_cast<std::uint32_t>(((side * 64 + sv) * 6 + type_of(q)) * 2 + (colour_of(q) == cp ? 0 : 1)));
            }
        }
        // The king area: each piece but the king itself attacking a square next to a king.
        for (int c = 0; c < 2; ++c) {
            const Color ck = static_cast<Color>(c);
            const Bitboard king = pos.pieces(piece_of(ck, 5));
            if (!king) continue;
            const int k = std::countr_zero(king), side = rel(ck);
            for (Bitboard b = king_attacks(k); b; b &= b - 1) {
                const int q = std::countr_zero(b), qv = vs(q);
                attackers(q, king, [&](Color ca, int ta, int a) {
                    put(ka + static_cast<std::uint32_t>(((side * 64 + qv) * REL_CLASSES + relation_line(ta, vs(a), qv)) * 2 + (ca == ck ? 0 : 1)));
                });
            }
        }
    }
    REL_MARK(2);
    if (det & RelPawns) {
        // The pawn contacts, from the board's sets (relation_pairs(); the centred encoding they need has threats or
        // support, so `pairs` is set).
        const std::uint32_t pk = extras_base + static_cast<std::uint32_t>((bits & RelExtras) ? REL_EXTRAS : 0), lp = pk + REL_PAWN_KING;
        const auto at = [&](int s) {
            return static_cast<std::uint32_t>(rel(pos.piece_at(s) == WP ? Color::White : Color::Black) * 48 + vs(s) - 8);
        };
        for (Bitboard b = pairs->king_held; b; b &= b - 1) put(pk + at(std::countr_zero(b)) * 2);
        for (Bitboard b = pairs->king_free; b; b &= b - 1) put(pk + at(std::countr_zero(b)) * 2 + 1);
        for (Bitboard b = pairs->loose; b; b &= b - 1) put(lp + at(std::countr_zero(b)));
    }
    REL_MARK(3);
    if (det & RelEnPrise) {
        // Two or more en prise, from the board's list (relation_pairs()): the flag, then each piece with each other
        // one, by the other's type and whether one enemy piece attacks both, each input once.
        const std::uint32_t ef = extras_base + static_cast<std::uint32_t>(((bits & RelExtras) ? REL_EXTRAS : 0) +
                                                                          ((bits & RelPawns) ? REL_PAWNS : 0)),
                            ep = ef + REL_ENPRISE_FLAG;
        for (int c = 0; c < 2; ++c) {
            const int k = pairs->en_prise_n[c];
            if (k < 2) continue;
            const int side = rel(static_cast<Color>(c));
            put(ef + static_cast<std::uint32_t>(side * 2 + (k >= 3)));
            for (int i = 0; i < k; ++i) {
                const auto& a = pairs->en_prise[c][static_cast<std::size_t>(i)];
                const int head = (side * REL_TARGETS + target_index(a.type, vs(a.square))) * 6 + a.lowest;
                unsigned seen = 0;
                for (int j = 0; j < k; ++j) {
                    if (j == i) continue;
                    const auto& b = pairs->en_prise[c][static_cast<std::size_t>(j)];
                    const int key = b.type * 2 + ((a.attackers & b.attackers) != 0);
                    if (seen & (1u << key)) continue;
                    seen |= 1u << key;
                    put(ep + static_cast<std::uint32_t>(head * 10 + key));
                }
            }
        }
    }
    REL_MARK(4);
    if ((det & RelTactics) && !pairs->tactics_over) {
        // The available tactics, from the board's groups (relation_pairs()): each key of each (kind, mover, landing
        // square), numbered for this view.
        const std::uint32_t ta = extras_base + static_cast<std::uint32_t>(((bits & RelExtras) ? REL_EXTRAS : 0) +
                                                                          ((bits & RelPawns) ? REL_PAWNS : 0) +
                                                                          ((bits & RelEnPrise) ? REL_ENPRISE : 0));
        for (int c = 0; c < 2; ++c) {
            const int side = rel(static_cast<Color>(c));
            for (int g = 0; g < pairs->tactics_n[c]; ++g) {
                const std::uint32_t e = pairs->tactics[c][static_cast<std::size_t>(g)];
                const int kind = static_cast<int>(e >> 29), mover = static_cast<int>(e >> 26 & 7), to = static_cast<int>(e >> 20 & 63);
                const std::uint32_t head = ta + static_cast<std::uint32_t>(
                                                    TAC_OFFSET[kind] + ((side * TAC_MOVERS[kind] + mover) * 64 + vs(to)) * TAC_KEYS[kind]);
                for (std::uint32_t m = e & 0xFFFFF; m; m &= m - 1) put(head + static_cast<std::uint32_t>(std::countr_zero(m)));
            }
        }
    }
    REL_MARK(5);
    if ((det & RelGeometry) && pos.pieces(WK) && pos.pieces(BK)) {
        // The passers' geometry (square_features.h): each passed pawn's race, kings' distances, rook behind and 7th.
        const std::uint32_t gr = extras_base + static_cast<std::uint32_t>(((bits & RelExtras) ? REL_EXTRAS : 0) +
                                                                          ((bits & RelPawns) ? REL_PAWNS : 0) +
                                                                          ((bits & RelEnPrise) ? REL_ENPRISE : 0) +
                                                                          ((bits & RelTactics) ? REL_TACTICS : 0)),
                            gk = gr + REL_GRACE, gb = gk + REL_GKINGS, gs = gb + REL_GROOK;
        const auto dist = [](int a, int b) { return std::max(std::abs((a & 7) - (b & 7)), std::abs((a >> 3) - (b >> 3))); };
        const bool listed = pairs && pairs->geometry_ready && !extras_by_walk;
        for (int c = 0; listed && c < 2; ++c) {
            // From the board's list (relation_pairs()), numbered for this view.
            const Color cp = static_cast<Color>(c);
            const int side = rel(cp);
            for (std::uint32_t m = pairs->race[c]; m; m &= m - 1) put(gr + static_cast<std::uint32_t>(side * 14 + std::countr_zero(m)));
            for (int k = 0; k < pairs->passers_n[c]; ++k) {
                const std::uint32_t e = pairs->passers[c][static_cast<std::size_t>(k)];
                const int sv = vs(static_cast<int>(e & 63)) - 8;
                put(gk + static_cast<std::uint32_t>(((side * 48 + sv) * 8 + static_cast<int>(e >> 6 & 7)) * 8 + static_cast<int>(e >> 9 & 7)));
                const int behind = static_cast<int>(e >> 12 & 3), seventh = static_cast<int>(e >> 14 & 3);
                if (behind) put(gb + static_cast<std::uint32_t>((side * 48 + sv) * 2 + behind - 1));
                if (seventh) put(gs + static_cast<std::uint32_t>((side * 8 + (vs(static_cast<int>(e >> 16 & 63)) & 7)) * 2 + seventh - 1));
            }
        }
        for (int c = 0; !listed && c < 2; ++c) {
            const Color cp = static_cast<Color>(c), co = opposite(cp);
            const Bitboard own = pos.pieces(piece_of(cp, 0)), enemy = pos.pieces(piece_of(co, 0));
            const int ko = std::countr_zero(pos.pieces(piece_of(cp, 5))), ke = std::countr_zero(pos.pieces(piece_of(co, 5)));
            const int pieces = (pos.pieces(piece_of(co, 1)) | pos.pieces(piece_of(co, 2)) | pos.pieces(piece_of(co, 3)) |
                                pos.pieces(piece_of(co, 4))) != 0;
            const int side = rel(cp);
            unsigned raced = 0;
            for (Bitboard b = own; b; b &= b - 1) {
                const int s = std::countr_zero(b), r = s >> 3, f = s & 7;
                const Bitboard file = FILE_A_BB << f;
                const Bitboard files = file | ((file & ~FILE_H_BB) << 1) | ((file & ~FILE_A_BB) >> 1);
                const Bitboard ahead = cp == Color::White ? (r >= 7 ? 0 : ~Bitboard{0} << ((r + 1) * 8)) : (Bitboard{1} << (r * 8)) - 1;
                if ((enemy & files & ahead) || (own & file & ahead)) continue;
                const int rank = cp == Color::White ? r : 7 - r;  // relative, 1-6
                const int promo = cp == Color::White ? 56 + f : f;
                const int moves = 7 - rank - (rank == 1 ? 1 : 0);
                const int margin = std::clamp(dist(ke, promo) - moves, -3, 3);
                const int key = (margin + 3) * 2 + pieces;
                if (!(raced & (1u << key))) {
                    raced |= 1u << key;
                    put(gr + static_cast<std::uint32_t>(side * 14 + key));
                }
                const int sv = vs(s) - 8;
                put(gk + static_cast<std::uint32_t>(((side * 48 + sv) * 8 + dist(ko, promo)) * 8 + dist(ke, promo)));
                const Bitboard behind = file & ~ahead & ~bit(s) & occ;
                if (behind) {
                    const int q = cp == Color::White ? 63 - std::countl_zero(behind) : std::countr_zero(behind);
                    const Piece pq = pos.piece_at(q);
                    if (type_of(pq) == 3) put(gb + static_cast<std::uint32_t>((side * 48 + sv) * 2 + (colour_of(pq) == cp ? 0 : 1)));
                }
                if (rank == 6 && !(occ & bit(promo))) {
                    const Bitboard at = pos.attackers_to(promo, occ);
                    const int contested = (at & pos.occupancy(co)) && !(at & pos.occupancy(cp));
                    put(gs + static_cast<std::uint32_t>((side * 8 + (vs(promo) & 7)) * 2 + contested));
                }
            }
        }
    }
    REL_MARK(6);
    if (det & RelTrapped) {
        // Trapped pieces, from the board's list (relation_pairs()).
        const std::uint32_t tp = extras_base + static_cast<std::uint32_t>(((bits & RelExtras) ? REL_EXTRAS : 0) +
                                                                          ((bits & RelPawns) ? REL_PAWNS : 0) +
                                                                          ((bits & RelEnPrise) ? REL_ENPRISE : 0) +
                                                                          ((bits & RelTactics) ? REL_TACTICS : 0) +
                                                                          ((bits & RelGeometry) ? REL_GEOMETRY : 0));
        for (int c = 0; c < 2; ++c) {
            const int side = rel(static_cast<Color>(c));
            for (int k = 0; k < pairs->trapped_n[c]; ++k) {
                const auto& a = pairs->trapped[c][static_cast<std::size_t>(k)];
                put(tp + static_cast<std::uint32_t>(((side * 4 + a.type - 1) * 64 + vs(a.square)) * 6 + a.lowest));
            }
            for (int k = 0; k < pairs->idle_n[c]; ++k) {
                const auto& a = pairs->idle[c][static_cast<std::size_t>(k)];
                put(tp + static_cast<std::uint32_t>(REL_TRAPPED_ENPRISE + ((side * 4 + a.type - 1) * 64 + vs(a.square)) * 2 + a.lowest));
            }
        }
    }
    REL_MARK(7);
    if ((det & RelKing) && pos.pieces(WK) && pos.pieces(BK)) {
        // King attack geometry (square_features.h): for each king, the queen near it, x-rays onto it, and the king
        // against pawns; each input once (the masks).
        const std::uint32_t kq = extras_base + static_cast<std::uint32_t>(((bits & RelExtras) ? REL_EXTRAS : 0) +
                                                                          ((bits & RelPawns) ? REL_PAWNS : 0) +
                                                                          ((bits & RelEnPrise) ? REL_ENPRISE : 0) +
                                                                          ((bits & RelTactics) ? REL_TACTICS : 0) +
                                                                          ((bits & RelGeometry) ? REL_GEOMETRY : 0) +
                                                                          ((bits & RelTrapped) ? REL_TRAPPED : 0)),
                            kx = kq + REL_KQUEEN, kp = kx + REL_KXRAY;
        const auto dist = [](int a, int b) { return std::max(std::abs((a & 7) - (b & 7)), std::abs((a >> 3) - (b >> 3))); };
        const bool queens_on = (pos.pieces(WQ) | pos.pieces(BQ)) != 0;
        const bool listed = pairs && pairs->king_ready && !extras_by_walk;
        for (int c = 0; listed && c < 2; ++c) {
            // From the board's masks (relation_pairs()), numbered for this view.
            const int side = rel(static_cast<Color>(c));
            for (std::uint64_t m = pairs->king_queen[c]; m; m &= m - 1) put(kq + static_cast<std::uint32_t>(side * 54 + std::countr_zero(m)));
            for (int owner = 0; owner < 2; ++owner)
                for (std::uint64_t m = pairs->king_xray[c][owner]; m; m &= m - 1)
                    put(kx + static_cast<std::uint32_t>((side * 2 + owner) * 60 + std::countr_zero(m)));
            for (std::uint32_t m = pairs->king_pawns[c]; m; m &= m - 1) put(kp + static_cast<std::uint32_t>(side * 24 + std::countr_zero(m)));
        }
        for (int c = 0; !listed && c < 2; ++c) {
            const Color ck = static_cast<Color>(c), co = opposite(ck);
            const int k = std::countr_zero(pos.pieces(piece_of(ck, 5)));
            const int side = rel(ck);
            const Bitboard mine = pos.occupancy(ck), theirs = pos.occupancy(co);
            const Bitboard my_king = pos.pieces(piece_of(ck, 5)), their_king = pos.pieces(piece_of(co, 5));
            const Bitboard zone = king_attacks(k);
            const Bitboard queens = pos.pieces(piece_of(co, 4));
            if (queens) {
                int defended = 0;
                Bitboard zone_attackers = 0;
                for (Bitboard z = zone; z; z &= z - 1) {
                    const Bitboard at = pos.attackers_to(std::countr_zero(z), occ);
                    if (at & mine & ~my_king) ++defended;
                    zone_attackers |= at & theirs & ~their_king;
                }
                const int db = defended <= 2 ? 0 : defended <= 5 ? 1 : 2;
                std::uint64_t seen = 0;
                for (Bitboard q = queens; q; q &= q - 1) {
                    const int s = std::countr_zero(q), d = dist(s, k);
                    if (d > 3) continue;
                    const int attacked = (pos.attackers_to(s, occ) & mine) != 0;
                    const int helpers = std::min(std::popcount(zone_attackers & ~bit(s)), 2);
                    const int key = (((d - 1) * 2 + attacked) * 3 + db) * 3 + helpers;
                    if (!(seen >> key & 1)) {
                        seen |= std::uint64_t{1} << key;
                        put(kq + static_cast<std::uint32_t>(side * 54 + key));
                    }
                }
            }
            std::uint64_t xseen[2] = {0, 0};
            for (int ts = 2; ts <= 4; ++ts) {
                for (Bitboard b = pos.pieces(piece_of(co, ts)); b; b &= b - 1) {
                    const int s = std::countr_zero(b);
                    if (!line_through(s, k)) continue;
                    const bool diagonal = (s & 7) != (k & 7) && (s >> 3) != (k >> 3);
                    if ((ts == 2 && !diagonal) || (ts == 3 && diagonal)) continue;
                    const Bitboard mid = squares_between(s, k) & occ;
                    if (std::popcount(mid) != 1) continue;
                    const int m = std::countr_zero(mid);
                    const Piece pm = pos.piece_at(m);
                    const int tm = type_of(pm);
                    if (tm == 5) continue;
                    const Color cm = colour_of(pm);
                    const int owner = cm == ck ? 0 : 1;
                    // Defended by its own side, the slider not counted (for a discovery it always would be).
                    const int def = (pos.attackers_to(m, occ) & pos.occupancy(cm) & ~bit(s)) != 0;
                    const int hit = (pos.attackers_to(s, occ) & mine) != 0;
                    const int key = (((ts - 2) * 5 + tm) * 2 + def) * 2 + hit;
                    if (!(xseen[owner] >> key & 1)) {
                        xseen[owner] |= std::uint64_t{1} << key;
                        put(kx + static_cast<std::uint32_t>((side * 2 + owner) * 60 + key));
                    }
                }
            }
            unsigned pseen = 0;
            for (Bitboard p = zone & pos.pieces(piece_of(co, 0)); p; p &= p - 1) {
                const int s = std::countr_zero(p);
                const int def = (pos.attackers_to(s, occ) & theirs) != 0;
                const int rank = co == Color::White ? s >> 3 : 7 - (s >> 3);
                const int key = def * 12 + (rank - 1) * 2 + (queens_on ? 1 : 0);
                if (!(pseen >> key & 1)) {
                    pseen |= 1u << key;
                    put(kp + static_cast<std::uint32_t>(side * 24 + key));
                }
            }
        }
    }
    REL_MARK(8);
    if (cell_drop_any) {  // relr-cells: the dropped cells' inputs left out
        int k = 0;
        for (int q = 0; q < n; ++q) {
            const int cell = relation_cell(buf[q], bits);
            if (cell < 0 || !cell_drop[static_cast<std::size_t>(cell)]) buf[k++] = buf[q];
        }
        n = k;
    }
    REL_MARK(9);
    if (skip_direct) {
        // The board keeps the direct relations (nnue.cpp, the hybrid path): the block is all or nothing by the whole
        // count as ever. The direct relations are at most RELATION_PAIRS_MAX (each piece at most 8 targets), so they
        // are counted only when the rest could pass the limit with them.
        int total = n;
        if (n > RELATION_MAX - RELATION_PAIRS_MAX && (bits & (RelThreats | RelSupport))) {
            static thread_local RelationPairs all;
            relation_pairs(pos, bits, all);
            for (int k = 0; k < all.n; ++k)
                total += !direct_dropped(all.v[static_cast<std::size_t>(k)], bits);
        }
        if (rel_void) *rel_void = total > RELATION_MAX;
        if (total > RELATION_MAX) return 0;
    }
    if (n > RELATION_MAX) return 0;
    std::uint32_t tmp[RELATION_MAX];  // n is at most RELATION_MAX here
    sort_inputs(buf, n, tmp);
    std::copy_n(buf, n, out);
    REL_MARK(10);
    return n;
}

int attack_size(unsigned bits) {
    return ((bits & AttackIncoming) ? ATTACK_INCOMING : 0) + ((bits & AttackOutgoing) ? ATTACK_OUTGOING : 0);
}

int attack_states(const Position& pos, unsigned bits, Color view, int flip, std::uint32_t* out) {
    constexpr int CLASS[6] = {1, 2, 2, 3, 4, 5};
    int n = 0;
    const Bitboard occ = pos.occupied();
    const Bitboard kings = pos.pieces(WK) | pos.pieces(BK);
    const auto vs = [&](int s) { return own_square(view, s) ^ flip; };
    const auto rel = [&](Color c) { return c == view ? 0 : 1; };
    // The pieces of `c` attacking square s, with the lowest class among them (0 for none).
    const auto attackers = [&](Color c, int s, int& lowest) {
        Bitboard all = 0;
        lowest = 0;
        const Bitboard by[6] = {pawn_attack_set(opposite(c), bit(s)) & pos.pieces(piece_of(c, 0)),
                                knight_attacks(s) & pos.pieces(piece_of(c, 1)),
                                bishop_attacks(s, occ) & pos.pieces(piece_of(c, 2)),
                                rook_attacks(s, occ) & pos.pieces(piece_of(c, 3)),
                                queen_attacks(s, occ) & pos.pieces(piece_of(c, 4)),
                                king_attacks(s) & pos.pieces(piece_of(c, 5))};
        for (int t = 5; t >= 0; --t)
            if (by[t]) all |= by[t], lowest = CLASS[t];
        return all;
    };
    const auto count3 = [](Bitboard b) { return std::min(std::popcount(b), 2); };
    const Bitboard pins[2] = {pinned(pos, Color::White), pinned(pos, Color::Black)};
    const std::uint32_t outgoing = (bits & AttackIncoming) ? static_cast<std::uint32_t>(ATTACK_INCOMING) : 0;
    for (Bitboard b = occ; b; b &= b - 1) {
        const int s = std::countr_zero(b);
        const Piece p = pos.piece_at(s);
        const Color c = colour_of(p), o = opposite(c);
        const int type = type_of(p), sv = vs(s);
        if ((bits & AttackIncoming) && type != 5) {
            int low = 0, unused = 0;
            const Bitboard enemy = attackers(o, s, low);
            const int defenders = count3(attackers(c, s, unused));
            const int pin = (pins[static_cast<int>(c)] & bit(s)) ? 1 : 0;
            int state = -1;
            if (!enemy) {
                if (pin) state = 1 + defenders;
                else if (defenders == 0) state = 0;
            } else {
                state = 4 + (((low - 1) * 2 + (std::popcount(enemy) >= 2 ? 1 : 0)) * 3 + defenders) * 2 + pin;
            }
            if (state >= 0) out[n++] = static_cast<std::uint32_t>((rel(c) * REL_TARGETS + target_index(type, sv)) * ATTACK_STATES + state);
        }
        if (bits & AttackOutgoing) {
            const Bitboard hits = piece_attacks(type, c, s, occ) & ~kings;
            int targets = 0, duties = 0, unused = 0;
            for (Bitboard h = hits & pos.occupancy(o); h; h &= h - 1) {
                const int t = std::countr_zero(h);
                if (CLASS[type_of(pos.piece_at(t))] > CLASS[type] || !attackers(o, t, unused)) ++targets;
            }
            for (Bitboard h = hits & pos.occupancy(c); h; h &= h - 1) {
                const int t = std::countr_zero(h);
                if (attackers(o, t, unused) && std::popcount(attackers(c, t, unused)) == 1) ++duties;
            }
            const int role = std::min(targets, 2) * 3 + std::min(duties, 2);
            if (role > 0) {
                const int target = type == 5 ? REL_TARGETS + sv : target_index(type, sv);
                out[n++] = outgoing + static_cast<std::uint32_t>((rel(c) * 368 + target) * ATTACK_ROLES + role - 1);
            }
        }
    }
    std::sort(out, out + n);
    return n;
}

}  // namespace sqfeat
