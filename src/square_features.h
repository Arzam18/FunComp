#pragma once
#include "position.h"
#include <array>
#include <cstdint>
#include <string>

// Threats and square control (ROADMAP, NNUE, "Threats and square control,
// two input families"; the author, 2026-10-04): what the pieces attack,
// as network inputs. When a network declares a family (nnue.h), its
// inputs follow the pair families (pair_features.h), in the order below,
// and go the same way: each accumulator keeps its views' active inputs and
// evaluation adds and removes only the difference. Computed from the board
// at each evaluation: correct, not yet fast; the roadmap tests these at
// fixed nodes first (do they add knowledge?) and makes them incremental
// only if they do. The trainer has the same definitions (tools/trainer).
// Squares in the view's orientation and mirroring; "own" and "other" from
// the view's side; piece types P N B R Q K = 0-5.
//
//   Bit 4 is retired: family T, every piece attacking every occupied square,
//     was never in a net that shipped; a network declaring it is refused at
//     load. Threat knowledge by chess logic is family W, on its
//     own branch (family-w).
//   S1, attacked (bit 5): squares each side attacks: colour x 64 + square,
//     128 inputs.
//   S2, least valuable attacker (bit 6): for each square a side attacks,
//     its cheapest attacker's type: (colour x 64 + square) x 6 + type, 768.
//   S3, king zone (bit 7): squares a side attacks in the other king's zone
//     (the king's square, its neighbours, and the squares in front of
//     those from that king's side): colour x 64 + square, 128.
//   A2, piece-dependent pawn predicates (bit 9; ROADMAP, Try 5): for each
//     pawn, (predicate x 2 + its colour) x 64 + its square, 512 inputs:
//     supported by a piece (an own piece other than a pawn attacks it),
//     pinned support only (own pawns defend it, all of them pinned to
//     their king), attacked by a piece (an enemy piece other than a pawn
//     attacks it), blocked by a piece (a piece other than a pawn, either
//     side's, on its stop square).
//   C, control counts (bit 10; the author's "negative board", 2026-10-04):
//     how many times each side attacks each square, occupied or empty, as
//     a thermometer: ((colour x 64 + square) x 3 + level), level 0 for at
//     least one attacker, 1 for two, 2 for three or more: 384 inputs. A
//     generalization of S1 (its level 0); every attack counted with the
//     board's blockers (a battery's rear piece doesn't count through).
//   M, mobility (bit 15; the author, 2026-10-05): each knight, bishop, rook
//     and queen's safe moves (squares it attacks, with the board's
//     blockers, not occupied by its own side and not attacked by an enemy
//     pawn; pins ignored), as a thermometer per piece type and side: the
//     input (colour, level, type, k) is on when at least level + 1 of that
//     side's pieces of that type have k or more safe moves, k from 1 to
//     the type's cap (N 8, B 13, R 14, Q 24): (colour x 2 + level) x 59 +
//     type's first + k - 1, 236 inputs. No squares: the network decides
//     where "congested" ends for each piece type.
//   P, passed-pawn quality, the piece-dependent part (bit 17, with the
//     pawn-only part in pawn_features.h; ROADMAP, Try 5, P; the author,
//     2026-10-05): for each passed pawn, (label x 2 + its colour) x 64 + its
//     square: 0 blockaded by an enemy knight (on its stop square), 1 by an
//     enemy bishop, 2 by any other piece; 3 path clear (every square ahead
//     to promotion empty); 4 path safe (none of them attacked by the other
//     side, blockers counted); 5 an own rook or queen behind it on its file
//     (the first piece behind), 6 an enemy one; 7 unstoppable (a pawn
//     ending, path clear, the enemy king outside its square, the side to
//     move counted): 1,024 inputs. Only passed pawns, so usually a few.
//   L, threatened by a lesser piece (bit 20; the author, 2026-10-30: "let's
//     code it now so it's ready"): each knight, bishop, rook and queen
//     attacked by a cheaper enemy piece, by its type and its cheapest
//     attacker's tier: a knight or bishop by a pawn (pairs 0, 1); a rook by
//     a pawn, else by a minor (2, 3); a queen by a pawn, else a minor, else a
//     rook (4, 5, 6). (colour x 7 + pair) x 64 + its square: 896 inputs,
//     usually none to three. Position::threatened_by_lesser()'s pieces, with
//     the tier: the material at stake, and what the evaluation's first layer
//     can't see from piece-squares (a relation between two squares, for a
//     slider the squares between too).
//
//   E, control of empty squares (feature set bit 28, in a slice of the first
//     layer only: nnue.h EMPTY_SLICE_BIT; the author, 11-07: "Let's add
//     it", after the negative board, C above, was tested only on thin
//     data): each empty square attacked by one side only, or by both, from
//     the view's side: state x 64 + its square, state 0 the view's side
//     only, 1 the other side only, 2 both (contested). 192 inputs, at most
//     62 active (about 30 in a middlegame). The pieces' inputs already say
//     what stands where; these say who holds the squares between, which
//     the first layer can't see from piece-squares (an open file, a hole,
//     the squares around a king). Not a family of the lists above: the
//     network adds its slice's columns at each evaluation (nnue.cpp).
//
// A family past its bound in a view contributes none there (all or nothing,
// as for the pair families).
namespace sqfeat {

enum Family : unsigned {
    Attacked = 32, LeastAttacker = 64, KingZone = 128, PawnPieces = 512, ControlCounts = 1024, Mobility = 32768,
    Passers = 131072, Threatened = 1048576
};
inline constexpr unsigned RETIRED_THREATS = 16;  // bit 4: refused (above)
inline constexpr unsigned ALL =
    Attacked | LeastAttacker | KingZone | PawnPieces | ControlCounts | Mobility | Passers | Threatened;

inline constexpr int ATTACKED_FEATURES = 128;
inline constexpr int LEAST_ATTACKER_FEATURES = 768;
inline constexpr int KING_ZONE_FEATURES = 128;
inline constexpr int PAWN_PIECE_FEATURES = 512;
inline constexpr int CONTROL_COUNT_FEATURES = 384;
inline constexpr int CONTROL_COUNT_MAX = 384;  // can't pass it
inline constexpr int MOBILITY_STEPS = 8 + 13 + 14 + 24;  // N B R Q
inline constexpr int MOBILITY_FEATURES = 4 * MOBILITY_STEPS;
inline constexpr int MOBILITY_MAX = MOBILITY_FEATURES;  // can't pass it
inline constexpr int PASSER_PIECE_LABELS = 8;
inline constexpr int PASSER_PIECE_FEATURES = PASSER_PIECE_LABELS * 2 * 64;
inline constexpr int THREATENED_PAIRS = 7;
inline constexpr int THREATENED_FEATURES = 2 * THREATENED_PAIRS * 64;
inline constexpr int SQUARE_MAX = 128;  // S1-S3, A2, P and L can't pass it
inline constexpr int MAX_ACTIVE = 6 * SQUARE_MAX + CONTROL_COUNT_MAX + MOBILITY_MAX;

// Inputs in the block of the families in `families` (Family bits).
int block_size(unsigned families);

// The active inputs of `families` from `view` (its squares mirrored
// left-right when flip is 7), as offsets into their block, ascending.
int inputs(const Position& pos, unsigned families, Color view, int flip, std::uint32_t* out);

// Family L's pieces, found once for both views: [colour][pair], the pairs
// in the family's order. The network adds L at each evaluation from these
// (nnue.cpp), not through the accumulators' lists.
void threatened(const Position& pos, Bitboard (&victims)[2][THREATENED_PAIRS]);
// Family L's inputs from `view` (as inputs() numbers them within L's own
// block), from threatened()'s sets.
int threatened_inputs(const Bitboard (&victims)[2][THREATENED_PAIRS], Color view, int flip, std::uint32_t* out);

// Piece states (header version 7, the second feature word's bit 0: nnue.h PIECE_STATES_BIT2; the author, 11-11,
// ROADMAP Candidates, "Piece states"): each knight, bishop and rook in one positional state, as if its own piece type:
// a correction to the plain piece's weights (the piece inputs stay), nothing for a piece in its plain state. Step 1,
// pawn-only: a knight on an outpost (ranks 4-6 from its side, defended by an own pawn, beyond the reach of every
// enemy pawn as it advances), state 0; a bishop on an outpost, 1, else bad (3 or more own pawns on squares of its
// colour), 2; a rook on an open file (no pawns), 3, else half-open (no own pawn, an enemy one), 4. Inputs (own or
// the other's x 5 + state) x 64 + its square from `view` (mirrored left-right when flip is 7): 640, at most 30
// active (every piece but the kings), ascending.
inline constexpr int PIECE_STATES = 5;
inline constexpr int PIECE_STATE_FEATURES = 2 * PIECE_STATES * 64;
inline constexpr int PIECE_STATE_MAX = 32;
int piece_states(const Position& pos, Color view, int flip, std::uint32_t* out);
// The squares a side's pawns could attack as they advance (the files next to each pawn's, ahead of it).
Bitboard pawn_reach(Color c, Bitboard pawns);

// Family R, pieces' relations (test 203; the author, 11-14: "write it up and make me proud of how we do this"):
// header version 7's second feature word, bits 1 threats, 2 support, 3 the target-centred encoding, 5 the extras
// (nnue.h RELATION_*_BIT2; bit 4 skipped, family T's number). Extra inputs after the piece states and before
// family L, kept in the accumulators' extra lists. Squares are the view's (mirrored left-right when flip is 7),
// colours relative to the view (0 the view's side), piece types P N B R Q K = 0-5.
//   A direct relation: a piece (a king too) attacks, with the board's blockers, an occupied square other than a
//     king's; a threat when the two are on different sides, support when on the same. The first layer sums them,
//     so a piece's attackers and defenders add up to the exchange balance on it.
//   Bits 1 and 2 need bit 3.
//   Target-centred encoding (bit 3): (the target's relative colour x 304 + its type and square: pawns on their 48
//     squares, then N B R Q x 64) x 34 + the line the pressure arrives on: a pawn from the left or the right file
//     (0, 1), a knight's jump (2-9, the trainer's KNIGHT order), a bishop's diagonal (10-13), a rook's line
//     (14-17), a queen's eight (18-25), a king's step (26-33): 20,672 a block. Every relation has its own input
//     (two sliders on one line: only the nearer attacks).
//   Threats first, then support, then the extras (bit 5), the target-centred form's targets that aren't pieces:
//     x-rays, a bishop, rook or queen through exactly one piece to the next (a king too), threats then support,
//     ((the target's relative colour x 368 + type and square, kings at 304) x 16 + the slider's line: B 0-3, R
//     4-7, Q 8-15) x 2 + whether the piece between is the slider's own (0) or the other side's (1): 23,552 each;
//     passed pawns' stop squares (a pawn with no enemy pawn ahead on its file or the next, no own pawn ahead on
//     its file): each piece attacking the stop square, ((the passer's relative colour x 64 + the stop square) x 34
//     + line) x 2 + the attacker the passer's side (0) or not (1), 8,704; then the piece standing on it, ((colour x
//     64 + square) x 6 + its type) x 2 + the same side flag, 1,536; the king area: each piece but the king itself
//     attacking a square next to a king, ((the king's relative colour x 64 + the square) x 34 + line) x 2 + the
//     attacker the king's side (0) or not (1), 8,704.
//   Pawn contacts (bit 8, relr-pawns; the candidate scanner's two, ROADMAP "Input candidates", 11-21), after the
//     extras (or the direct blocks without them), with the target-centred encoding only. For each pawn (its side c),
//     from each side's attacks with the board's blockers: the enemy king attacking it while no own pawn defends it,
//     ((the pawn's relative colour x 48 + its square - 8) x 2 + no own piece defending it either), 192; then the
//     loose pawn, attacked by the enemy and defended by nothing of its own, relative colour x 48 + square - 8, 96.
//   Two or more en prise (bit 9, relr-enprise; test 222, ROADMAP "Input candidates", Draft C), after the pawn
//     contacts, with the target-centred encoding only. A piece other than the king is en prise when an enemy pawn
//     attacks a minor or more, an enemy minor a rook or queen, an enemy rook a queen, or the enemy attacks it and
//     nothing of its own defends it (the board's attacks, with its blockers). For a side with two or more: the flag,
//     relative colour x 2 + three or more, 4; then the three-way relation, each of its en prise pieces with each
//     other one, ((((relative colour x 304 + the piece's type and square) x 6 + its lowest attacker's type) x 5 +
//     the other's type) x 2 + one enemy piece attacking both), 36,480 (each input once).
//   Available tactics (bit 10, relr-tactics; tests 223 and 225, ROADMAP "Next" 1), after two or more en prise, with
//     the target-centred encoding only: tactics one quiet legal move away, for either side as if it were to move (none
//     for a side in check). Classes: pawn 0, knight and bishop 1, rook 2, queen 3, king 4. A quiet move: a pawn push,
//     single or double, not to the last rank, or a knight, bishop, rook or queen to an empty square; legal (its own
//     king not attacked after it). After the move (the mover on its landing square L, its square left empty): L is
//     safe when no enemy piece attacks it, or none of a lower class than the mover's does and an own piece defends
//     it; an enemy piece is undefended when no other enemy piece attacks its square. The kinds, each an input
//     ((relative colour x movers + the mover) x 64 + L) x keys + key, each input once:
//     - a checking fork (2,560): a safe move from which the mover attacks the enemy king and at least one more enemy
//       piece other than a pawn of a higher class than its own or undefended; the mover P N B R Q (5), the key each
//       other such target's type N B R Q (4);
//     - a quiet fork (6,400): the same with two or more such targets and not the king; the key each pair of their
//       types, unordered (NN NB NR NQ BB BR BQ RR RQ QQ, 10);
//     - a checking skewer (1,536): a safe bishop, rook or queen move (3) checking along a line with, behind the
//       king, an enemy piece other than a pawn of a higher class than the slider or undefended; its type N B R Q (4);
//     - a skewer and a pin (7,680 each): a safe slider move whose first piece along a line is an enemy knight to
//       queen, of a higher class than the slider or undefended, and the next piece behind it an enemy piece other
//       than a pawn: a pin when that one is the king or of a higher class than the front, else a skewer when it is
//       of a higher class than the slider or undefended; the key (front N B R Q) x 5 + back (N B R Q K) (20);
//     - a discovered check with a second threat (3,200): a piece (P N B R Q, 5) standing alone between the enemy
//       king and an own bishop, rook or queen on its line moves off that line, not to a square next to the enemy
//       king that no own piece defends, and from L checks too (key 0) or else attacks an enemy piece other than a
//       pawn or king of a higher class than its own or undefended (key its type, 1-4; 5 keys).
//     With more than 64 (side, kind, mover, landing) groups in a position the block is left out (all or nothing).
//   Passers with the kings' geometry (bit 11, relr-geometry; ROADMAP "Next" 2 and 3), after the available tactics,
//     with the target-centred encoding only. For each passed pawn (no enemy pawn ahead of it on its file or the next
//     ones, no own pawn ahead on its file), by its relative colour: the race, the enemy king's Chebyshev distance to
//     the promotion square less the pawn's moves to promote (7 less its relative rank, one less from its first rank),
//     clipped to -3..+3, x 2 + the enemy has a knight, bishop, rook or queen: relative colour x 14 + that, 28 (each
//     input once); the kings' distances, ((relative colour x 48 + the pawn's square - 8) x 8 + its own king's
//     distance to the promotion square) x 8 + the enemy king's, 6,144; a rook behind it, the first piece behind the
//     pawn on its file a rook, (relative colour x 48 + square - 8) x 2 + the rook the enemy's, 192; the 7th, a pawn
//     one push from promotion with the promotion square empty, (relative colour x 8 + the square's file) x 2 + no
//     own piece defends that square while an enemy piece attacks it, 32. Kings missing: none.
//   Trapped pieces (bit 12, relr-trapped; test 222's class C, ROADMAP "Next" 4), after the passers' geometry, with the
//     target-centred encoding only: for a side not in check, a knight, bishop, rook or queen en prise as bit 9 has it
//     whose every legal move (to an empty square, or capturing anything but the king) is unsafe: a capture of an enemy
//     piece of its class or higher is safe, else the square is safe when no enemy piece attacks it after the move, or
//     none of a lower class does and an own piece defends it (the tactics' rule). Each one ((relative colour x 4 + its
//     type - 1) x 64 + its square) x 6 + its lowest attacker's type, 3,072. Then the same for one not en prise, off
//     its starting square (a1, h1 rooks, b1, g1 knights, c1, f1 bishops, d1 queen, and Black's: the board has no
//     history; the author, 11-21: counted once it has moved), every legal move unsafe or none at all: ((relative
//     colour x 4 + its type - 1) x 64 + its square) x 2 + no legal move at all, 1,024. Kings missing: none.
//   King attack geometry (bit 13, relr-king; test 231's firm themes about kings, ROADMAP "Next" 5), after trapped
//     pieces, with the target-centred encoding only. For each king, by its relative colour: the queen near it, each
//     enemy queen within Chebyshev distance 3, ((((distance - 1) x 2 + the queen attacked by the king's side) x 3 +
//     the zone defended (the king's neighbour squares attacked by its side's pieces and pawns, the king not counted:
//     0-2, 3-5, 6+)) x 3 + the queen's helpers (enemy pieces but the queen and the king attacking a neighbour
//     square: 0, 1, 2+)), relative colour x 54 + that, 108; x-rays onto it, each enemy bishop, rook or queen on one
//     of its own lines to the king with exactly one piece between (not a king), (relative colour x 2 + the piece
//     between the slider's (1) or the king's (0)) x 60 + (((slider B R Q) x 5 + the between piece's type P N B R Q)
//     x 2 + that piece defended by its own side, the slider not counted) x 2 + the slider attacked by the king's side,
//     240; the king against
//     pawns, each enemy pawn the king attacks, relative colour x 24 + (defended by its own side) x 12 + (its rank
//     from its side - 1) x 2 + a queen on the board, 48. Direct attacks with the board's blockers, kings counting as
//     attackers and defenders but where said; each input once a view. Kings missing: none.
// At most RELATION_MAX active in a view, else none (all or nothing), ascending.
inline constexpr unsigned RelThreats = 2, RelSupport = 4, RelCentred = 8, RelExtras = 32, RelPawns = 256,
                          RelEnPrise = 512, RelTactics = 1024, RelGeometry = 2048, RelTrapped = 4096, RelKing = 8192;
inline constexpr unsigned RELATION_BITS = RelThreats | RelSupport | RelCentred | RelExtras | RelPawns | RelEnPrise |
                                          RelTactics | RelGeometry | RelTrapped | RelKing;
inline constexpr int REL_CLASSES = 34;
inline constexpr int REL_TARGETS = 304;
inline constexpr int REL_CENTRED = 2 * REL_TARGETS * REL_CLASSES;
inline constexpr int REL_XRAY = 2 * 368 * 16 * 2;
inline constexpr int REL_PASSER_PRESSURE = 2 * 64 * REL_CLASSES * 2;
inline constexpr int REL_PASSER_BLOCK = 2 * 64 * 6 * 2;
inline constexpr int REL_KING_AREA = 2 * 64 * REL_CLASSES * 2;
inline constexpr int REL_EXTRAS = 2 * REL_XRAY + REL_PASSER_PRESSURE + REL_PASSER_BLOCK + REL_KING_AREA;
inline constexpr int REL_PAWN_KING = 2 * 48 * 2;
inline constexpr int REL_LOOSE = 2 * 48;
inline constexpr int REL_PAWNS = REL_PAWN_KING + REL_LOOSE;
inline constexpr int REL_ENPRISE_FLAG = 2 * 2;
inline constexpr int REL_ENPRISE_PAIR = 2 * REL_TARGETS * 6 * 5 * 2;
inline constexpr int REL_ENPRISE = REL_ENPRISE_FLAG + REL_ENPRISE_PAIR;
// The available tactics' kinds: 0 checking fork, 1 quiet fork, 2 checking skewer, 3 skewer, 4 pin, 5 discovered
// check; each kind's movers and keys, where its inputs begin in the block, and its first cell.
inline constexpr int TAC_KINDS = 6;
inline constexpr int TAC_MOVERS[TAC_KINDS] = {5, 5, 3, 3, 3, 5};
inline constexpr int TAC_KEYS[TAC_KINDS] = {4, 10, 4, 20, 20, 5};
inline constexpr int TAC_OFFSET[TAC_KINDS + 1] = {0, 2560, 8960, 10496, 18176, 25856, 29056};
inline constexpr int TAC_CELL[TAC_KINDS] = {184, 189, 194, 197, 200, 203};
inline constexpr int REL_TACTICS = TAC_OFFSET[TAC_KINDS];
inline constexpr int TAC_GROUPS_MAX = 64;
inline constexpr int REL_GRACE = 2 * 14, REL_GKINGS = 2 * 48 * 64, REL_GROOK = 2 * 48 * 2, REL_GSEVENTH = 2 * 8 * 2;
inline constexpr int REL_GEOMETRY = REL_GRACE + REL_GKINGS + REL_GROOK + REL_GSEVENTH;
inline constexpr int REL_TRAPPED_ENPRISE = 2 * 4 * 64 * 6, REL_TRAPPED_IDLE = 2 * 4 * 64 * 2;
inline constexpr int REL_TRAPPED = REL_TRAPPED_ENPRISE + REL_TRAPPED_IDLE;
inline constexpr int REL_KQUEEN = 2 * 54, REL_KXRAY = 2 * 2 * 60, REL_KPAWNS = 2 * 24;
inline constexpr int REL_KING_GEOMETRY = REL_KQUEEN + REL_KXRAY + REL_KPAWNS;
static_assert(TAC_OFFSET[1] == 2 * 5 * 64 * 4 && TAC_OFFSET[2] - TAC_OFFSET[1] == 2 * 5 * 64 * 10 &&
              TAC_OFFSET[3] - TAC_OFFSET[2] == 2 * 3 * 64 * 4 && TAC_OFFSET[4] - TAC_OFFSET[3] == 2 * 3 * 64 * 20 &&
              TAC_OFFSET[5] - TAC_OFFSET[4] == 2 * 3 * 64 * 20 && TAC_OFFSET[6] - TAC_OFFSET[5] == 2 * 5 * 64 * 5);
inline constexpr int RELATION_MAX = 512;
// relr-cells (research only, never merged): the target-centred encoding's inputs by cell, one piece type relating to
// another, each judged on its own merits (the author, 11-19: "drops supports for individual piece types to other
// individual piece types and cycles through them all"). Threats 0-29 and support 30-59: attacker x target type
// (P N B R Q K x P N B R Q); x-ray threats 60-95 and x-ray support 96-131: slider (B R Q) x target type (kings too) x
// the piece between the slider's own (0) or the other side's (1); passed pawns' stop squares 132-143, the attacker's
// type x the passer's side (0) or not (1); the piece standing there 144-155, its type x the same flag; the king area
// 156-167, the attacker's type x the king's side (0, defending) or not (1, attacking); the pawn contacts (bit 8): the
// enemy king against a pawn no own pawn defends, 168 held by an own piece, 169 not; the loose pawn 170; two or
// more en prise (bit 9): the flag 171, the three-way relation by the piece's lowest attacker and whether one enemy
// piece attacks both, 172 + attacker type (P N B R Q K) x 2 + one on both: 172-183 (the author, 11-21: pawn forks
// may pay where queen forks don't); the available tactics (bit 10) by kind and mover: checking forks 184-188 and
// quiet forks 189-193 by P N B R Q, checking skewers 194-196, skewers 197-199 and pins 200-202 by B R Q, discovered
// checks 203-207 by P N B R Q; the passers' geometry (bit 11): the race 208, the kings' distances 209, a rook
// behind 210, the 7th 211; trapped pieces (bit 12) by type (N B R Q): en prise 212-215, not en prise with every move
// unsafe 216-219, with no move at all 220-223; king attack geometry (bit 13): the queen near the king 224, x-rays
// onto it through the king's piece (a pin) 225 or the slider's own (a discovery) 226, the king against an undefended
// pawn 227 or a defended one 228.
inline constexpr int RELATION_CELLS = 229;
// An input's cell (an index in the block relations() numbers for `bits`), -1 without bit 3 (no cells).
int relation_cell(std::uint32_t i, unsigned bits);
std::string relation_cell_name(int cell);
// Cells relations() leaves out of its lists while cell_drop_any (the cell ranking's checks, its games).
extern std::array<bool, RELATION_CELLS> cell_drop;
extern bool cell_drop_any;
// Families not found at all (the author, 11-30: the t, s, c test; uci RelationFamilyDrop): any of RelExtras, RelPawns,
// RelEnPrise, RelTactics, RelGeometry, RelTrapped, RelKing. Their inputs are left out as RelationDrop over all their
// cells would leave them (the same values), the block's layout unchanged, and without their detection; with all
// seven out, a net with them runs on the board-kept path (nnue.cpp relations_by_board()).
inline constexpr unsigned RELATION_DROPPABLE = RelExtras | RelPawns | RelEnPrise | RelTactics | RelGeometry |
                                               RelTrapped | RelKing;
extern unsigned family_off;
// Inputs in family R's block for its bits (RelThreats ...), 0 when none.
int relation_size(unsigned bits);
// Whether a set of family R's bits is one the engine knows (the centred encoding needs threats or support).
bool relation_bits_ok(unsigned bits);
// The board's direct relations, found once for both views (the views differ only in how they number them): each
// (the attacker's piece << 16 | its square << 10 | the target's square << 4 | its piece), only those the bits
// take (threats, support or both), ascending (so two positions' lists are compared in one walk, and a relation in
// both is the same input in any view). At most 32 pieces with 8 targets each.
inline constexpr int RELATION_PAIRS_MAX = 256;
struct RelationPairs {
    std::array<std::uint32_t, RELATION_PAIRS_MAX> v;
    int n = 0;
    // With the pawn contacts (RelPawns): the pawns, either side's, that the enemy king attacks with no own pawn
    // defending them, held by an own piece or not, and the loose pawns; found here once for both views.
    Bitboard king_held = 0, king_free = 0, loose = 0;
    // With two or more en prise (RelEnPrise): each side's pieces en prise (White's 0, Black's 1), each with its
    // square, type, lowest attacker's type and the enemy pieces attacking it.
    struct EnPrise {
        std::uint8_t square, type, lowest;
        Bitboard attackers;
    };
    std::array<EnPrise, 16> en_prise[2];
    int en_prise_n[2] = {0, 0};
    // With the available tactics (RelTactics): each side's (kind << 29 | mover << 26 | landing square << 20 | its keys
    // as a mask), one a (kind, mover, landing square); tactics_over when there were more than TAC_GROUPS_MAX.
    std::array<std::uint32_t, TAC_GROUPS_MAX> tactics[2];
    int tactics_n[2] = {0, 0};
    bool tactics_over = false;
    // With trapped pieces (RelTrapped): each side's, with its square, type and lowest attacker's type.
    struct Trapped {
        std::uint8_t square, type, lowest;
    };
    std::array<Trapped, 16> trapped[2];
    int trapped_n[2] = {0, 0};
    // The ones not en prise, off their starting squares: square, type, and 1 for no legal move at all (in `lowest`).
    std::array<Trapped, 16> idle[2];
    int idle_n[2] = {0, 0};
    // With the extras (RelExtras), found here once for both views (test 269, x's detection by sets): the x-rays, each
    // (the piece between the slider's own (0) or not (1) << 20 | the slider's piece << 16 | its square << 10 | the
    // target's square << 4 | its piece); the pressure, each (0 a passer's stop square, 1 a square next to a king << 25 |
    // the passer's or the king's colour << 24 | the attacker's piece << 16 | its square << 10 | the square << 4); each
    // side's passers' stop squares. extras_ready only when found with RelExtras and none overflowed: else relations()
    // walks the board as before.
    std::array<std::uint32_t, 256> xray;
    std::array<std::uint32_t, 1024> press;
    int xray_n = 0, press_n = 0;
    Bitboard stops[2] = {0, 0};
    bool extras_ready = false;
    // With the passers' geometry (RelGeometry; test 270), found here once for both views when both kings are on: each
    // side's race keys as a mask, and each passer as (its square | its king's distance to the promotion square << 6 |
    // the enemy king's << 9 | the piece behind it on the file, a rook (0 none, 1 its side's, 2 the other's) << 12 | on
    // the 7th with the promotion square empty (0 not, 1 uncontested, 2 contested) << 14 | the promotion square << 16).
    std::uint32_t race[2] = {0, 0};
    std::array<std::uint32_t, 8> passers[2];
    int passers_n[2] = {0, 0};
    bool geometry_ready = false;
    // With king attack geometry (RelKing; test 270), found here once for both views when both kings are on: each
    // king's keys as masks (square_features.h): the queen near it, x-rays onto it by the piece between's owner (the
    // king's 0, the slider's 1), the king against pawns.
    std::uint64_t king_queen[2] = {0, 0}, king_xray[2][2] = {{0, 0}, {0, 0}};
    std::uint32_t king_pawns[2] = {0, 0};
    bool king_ready = false;
};
// Research (tests 269-270's check only): relations() finds the extras, the passers' geometry and king attack
// geometry by its own walk over the board even with the pairs' lists.
extern bool extras_by_walk;
#ifdef FUNCOMP_RELPROFILE
// Research (test 271): cycles by section, relation_pairs() 12-19 and relations() 0-10 (square_features.cpp).
extern std::array<std::uint64_t, 24> rel_profile;
#endif
void relation_pairs(const Position& pos, unsigned bits, RelationPairs& out);
// The board's direct relations alone (RelationPairs' v and n): what an accumulator keeps a view for the board-kept
// path (nnue.h ExtraLists; test 275: RelationPairs' records for the other families made it 7.6 KB, kept twice a ply).
struct RelationList {
    std::array<std::uint32_t, RELATION_PAIRS_MAX> v;
    int n = 0;
};
// The direction tables in the trainer's order (tools/trainer/src/squares.rs), and the line a direct relation's
// pressure arrives on (classes 0-33: a pawn's side, a knight's offset, a slider's direction, a king's step) by the
// attacker's type and the offset to the target, as a table of 6 x 15 x 15: numbering a relation is lookups (family
// R's speed; the author, 11-19, on the numbering's 58 cycles a call: "Proceed").
namespace rel_detail {
inline constexpr int REL_DIAG[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
inline constexpr int REL_ORTH[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
inline constexpr int REL_KNIGHT[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
inline constexpr int REL_KING[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
template <int N>
constexpr int find(const int (&d)[N][2], int df, int dr) {
    for (int i = 0; i < N; ++i)
        if (d[i][0] == df && d[i][1] == dr) return i;
    return -1;
}
constexpr int line_of(int type, int df, int dr) {
    const int sf = (df > 0) - (df < 0), sr = (dr > 0) - (dr < 0);
    switch (type) {
        case 0: return df > 0 ? 1 : 0;
        case 1: return 2 + find(REL_KNIGHT, df, dr);
        case 2: return 10 + find(REL_DIAG, sf, sr);
        case 3: return 14 + find(REL_ORTH, sf, sr);
        case 4: return 18 + find(REL_KING, sf, sr);
        default: return 26 + find(REL_KING, df, dr);
    }
}
struct LineTable {
    std::array<std::int8_t, 6 * 15 * 15> c{};
};
constexpr LineTable make_lines() {
    LineTable t;
    for (int type = 0; type < 6; ++type)
        for (int df = -7; df <= 7; ++df)
            for (int dr = -7; dr <= 7; ++dr)
                t.c[static_cast<std::size_t>((type * 15 + df + 7) * 15 + dr + 7)] = static_cast<std::int8_t>(line_of(type, df, dr));
    return t;
}
inline constexpr LineTable LINES = make_lines();
}  // namespace rel_detail
// The line class from the attacker's square a to the target's b (view squares), by the table.
inline int relation_line(int type, int a, int b) {
    return rel_detail::LINES.c[static_cast<std::size_t>((type * 15 + (b & 7) - (a & 7) + 7) * 15 + (b >> 3) - (a >> 3) + 7)];
}
// One of those relations' input in a view, as relations() numbers it (the bits give the encoding and the blocks).
// Inline: the update and the refresh number every relation of a move or a view.
inline std::uint32_t relation_input(std::uint32_t pair, unsigned bits, Color view, int flip) {
    const int p = static_cast<int>(pair >> 16), q = static_cast<int>(pair & 15);
    const int ta = type_of(p), tb = type_of(q);
    const int o = view == Color::White ? 0 : 56;  // the view's own squares, then the mirroring
    const int a = (static_cast<int>(pair >> 10 & 63) ^ o) ^ flip, tv = (static_cast<int>(pair >> 4 & 63) ^ o) ^ flip;
    const bool black_target = q >= BP, black_attacker = p >= BP;
    const int rel_target = black_target != (view == Color::Black);  // the target's colour relative to the view
    const int target = tb == 0 ? tv - 8 : 48 + (tb - 1) * 64 + tv;
    const auto i = static_cast<std::uint32_t>((rel_target * REL_TARGETS + target) * REL_CLASSES + relation_line(ta, a, tv));
    // Threats first, then support.
    return (black_target != black_attacker || !(bits & RelThreats) ? 0 : static_cast<std::uint32_t>(REL_CENTRED)) + i;
}
// The change recorder (family R's speed, phase 2; the author, 11-16: "go ahead and code the change recorder"): the
// relations a move takes out of relation_pairs()' list and those it puts in, found from the position after the move
// and the move's piece changes alone, so that the values follow a move without finding the whole board's relations
// again. Only what the move touched is looked at: the squares whose occupant changed (two for most moves, three en
// passant, four castling), each one's old and new occupant as attacker and as target, and the bishops, rooks and
// queens elsewhere whose lines a square opened or closed, their attacks compared before and after (so castling, en
// passant, promotions and captures need no cases of their own). Each list in no order; a relation with both ends
// on changed squares is given once. `overflow`: a move with more than the lists hold (the caller rebuilds).
inline constexpr int RELATION_DELTA_MAX = 64;
struct RelationDelta {
    std::array<std::uint32_t, RELATION_DELTA_MAX> out, in;
    int n_out = 0, n_in = 0;
    bool overflow = false;
};
void relation_changes(const Position& after, const MoveChanges& changes, unsigned bits, RelationDelta& delta);
// `pairs`: relation_pairs(pos, bits) when the caller has them already (an evaluation asks for both views); the same
// inputs either way.
// `skip_direct` (the hybrid path, nnue.cpp): the direct relations (threats, support) left out, kept by the board's
// list instead; the block is still all or nothing by the whole count, and `rel_void` says when it is nothing (then 0).
int relations(const Position& pos, unsigned bits, Color view, int flip, std::uint32_t* out,
              const RelationPairs* pairs = nullptr, bool skip_direct = false, bool* rel_void = nullptr);
// A direct relation (relation_pairs()' list) left out by RelationDrop: its cell's flag, by its input in a view (the
// cell is the same in both views); only with bit 3 (cells).
// The direct cells (0-59) by type, from cell_drop (cells_changed(), which every writer of cell_drop and
// cell_drop_any calls after it): keep_targets[k * 6 + attacker type] the target types kept (a bit a type, P N B R Q),
// k 0 threats, 1 support; keep_attackers[k * 5 + target type] the attacker types kept (P N B R Q K); keep_all when
// no direct cell is dropped. The detection (relation_pairs(), relation_changes()) finds only the kept pairs with the
// target-centred encoding (its cells are a function of the two types), so the dropped ones cost nothing.
extern std::array<std::uint8_t, 12> keep_targets;
extern std::array<std::uint8_t, 10> keep_attackers;
extern bool keep_all;
extern unsigned cells_generation;  // counts cells_changed() (caches of the detection's lists key on it)
void cells_changed();
inline bool direct_dropped(std::uint32_t pair, unsigned bits) {
    if (keep_all || !(bits & RelCentred)) return false;
    const int p = static_cast<int>(pair >> 16), q = static_cast<int>(pair & 15);
    const int k = (p >= BP) == (q >= BP);
    return !(keep_targets[static_cast<std::size_t>(k * 6 + type_of(p))] >> type_of(q) & 1);
}

// Family A, attack states (test 204; the author, 11-14: "a semantic labelling method instead of tens of thousands of
// added inputs ... might mean tens of thousands of 'piece types'"): header version 7's second feature word, bits 6
// incoming states and 7 outgoing roles (nnue.h ATTACK_*_BIT2). Each piece's tactical situation as if its own piece
// type, a correction to the plain piece's weights; nothing for a piece in its plain state. Extra inputs after family
// R and before family L, in the accumulators' extra lists. Colours relative to the view, squares the view's
// (mirrored left-right when flip is 7), targets as family R's (pawns on their 48 squares, then N B R Q x 64, kings at
// 304). Attacks are direct, with the board's blockers; classes fixed here, never the search's SEE values: pawn 1,
// knight and bishop 2, rook 3, queen 4, king 5.
//   Incoming states (bit 6), every piece but the kings: the lowest class of enemy attacker, one attacker or two or
//     more, its own defenders (0, 1, 2 or more), pinned to its own king (an enemy slider's line to the king through
//     it alone). Plain: not attacked, defended, not pinned. Not attacked: pinned ? 1 + defenders : 0 (undefended),
//     0-3; attacked: 4 + (((lowest class - 1) x 2 + two or more) x 3 + defenders) x 2 + pinned, 4-63. Input
//     (relative colour x 304 + target) x 64 + state: 38,912.
//   Outgoing roles (bit 7), every piece, kings too: its real targets (enemy pieces but kings it attacks that are of
//     a higher class than its own or have no defender: 0, 1, 2 or more) x 3 + its duties (own pieces but kings it
//     defends that the enemy attacks and that have no other defender: 0, 1, 2 or more), less 1; plain (0, 0)
//     nothing: 8 roles. Input (relative colour x 368 + target) x 8 + role: 5,888, after the incoming states.
// At most ATTACK_STATE_MAX in a view (one input a piece a block), ascending.
inline constexpr unsigned AttackIncoming = 64, AttackOutgoing = 128;
inline constexpr unsigned ATTACK_BITS = AttackIncoming | AttackOutgoing;
inline constexpr int ATTACK_STATES = 64;
inline constexpr int ATTACK_ROLES = 8;
inline constexpr int ATTACK_INCOMING = 2 * REL_TARGETS * ATTACK_STATES;
inline constexpr int ATTACK_OUTGOING = 2 * 368 * ATTACK_ROLES;
inline constexpr int ATTACK_STATE_MAX = 64;
// Inputs in family A's block for its bits, 0 when none.
int attack_size(unsigned bits);
int attack_states(const Position& pos, unsigned bits, Color view, int flip, std::uint32_t* out);

// Family E: the empty squares attacked by White only, by Black only, by both, found once for both views.
inline constexpr int EMPTY_CONTROL_FEATURES = 192;
inline constexpr int EMPTY_CONTROL_MAX = 64;
void empty_control(const Position& pos, std::array<Bitboard, 3>& sets);
// Family E's inputs from `view` (its squares mirrored left-right when flip is 7), from empty_control()'s sets.
int empty_control_inputs(const std::array<Bitboard, 3>& sets, Color view, int flip, std::uint32_t* out);

}  // namespace sqfeat
