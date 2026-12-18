// Square control, the trainer's side of src/square_features.h: the same
// definitions and numbering, on bullet's boards (seen from the side to move:
// its pawns attack up the board). Each function returns (stm, ntm) offsets
// into its family's block, or nothing past the family's bound (the engine's
// all-or-nothing rule). The threat family T (bit 4) is retired; it never
// shipped. Threat knowledge by chess logic is family W, on its own
// branch (family-w), and family L here: pieces threatened by a lesser piece.

use bullet_lib::game::formats::bulletformat::ChessBoard;

pub const ATTACKED_FEATURES: usize = 128;
pub const LEAST_ATTACKER_FEATURES: usize = 768;
pub const KING_ZONE_FEATURES: usize = 128;
pub const SQUARE_MAX: usize = 128;

const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ORTH: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const KNIGHT: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

fn steps(sq: usize, dirs: &[(i32, i32)]) -> u64 {
    let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
    let mut b = 0u64;
    for &(df, dr) in dirs {
        let (nf, nr) = (f + df, r + dr);
        if (0..8).contains(&nf) && (0..8).contains(&nr) {
            b |= 1u64 << (nr * 8 + nf);
        }
    }
    b
}

/// A piece's attacks: colour 0 the side whose pawns attack up the board. From the step tables and `slide` (each ray
/// up to and including its first blocker, as `steps` and `rays` give; relr-trapped: the loader's speed with the
/// available tactics and trapped pieces, which ask this many times a position).
fn attacks(colour: usize, piece_type: usize, sq: usize, occ: u64) -> u64 {
    match piece_type {
        0 => pawn_attacks(colour, 1u64 << sq),
        1 => KNIGHT_STEPS[sq],
        2 => slide(sq, occ, BISHOP_RAYS),
        3 => slide(sq, occ, ROOK_RAYS),
        4 => slide(sq, occ, BISHOP_RAYS) | slide(sq, occ, ROOK_RAYS),
        _ => KING_STEPS[sq],
    }
}

/// The board as (square, colour (0 the side to move), type) and occupancy.
fn pieces(pos: &ChessBoard) -> (Vec<(usize, usize, usize)>, [Option<(usize, usize)>; 64], u64) {
    let mut list = Vec::new();
    let mut at = [None; 64];
    let mut occ = 0u64;
    for (piece, square) in pos.into_iter() {
        let (sq, c, pt) = (square as usize, usize::from(piece & 8 != 0), (piece & 7) as usize);
        list.push((sq, c, pt));
        at[sq] = Some((c, pt));
        occ |= 1u64 << sq;
    }
    (list, at, occ)
}

// A square in a view: the side to move's as on the board, the other's
// flipped vertically; then mirrored by the view's flip.
fn view_sq(view: usize, flip: usize, sq: usize) -> usize {
    if view == 0 { sq ^ flip } else { sq ^ 56 ^ flip }
}

fn bounded(out: Vec<(usize, usize)>, bound: usize) -> Vec<(usize, usize)> {
    if out.len() > bound { Vec::new() } else { out }
}

/// Each side's attacks by piece type (colour 0 the side to move).
fn attacks_by_type(pos: &ChessBoard) -> [[u64; 6]; 2] {
    let (list, _, occ) = pieces(pos);
    let mut by = [[0u64; 6]; 2];
    for &(s, c, pt) in &list {
        by[c][pt] |= attacks(c, pt, s, occ);
    }
    by
}

pub fn attacked(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let by = attacks_by_type(pos);
    let mut out = Vec::new();
    for c in 0..2 {
        let mut b = by[c].iter().fold(0, |x, y| x | y);
        while b != 0 {
            let s = b.trailing_zeros() as usize;
            b &= b - 1;
            out.push((c * 64 + view_sq(0, flips[0], s), (1 - c) * 64 + view_sq(1, flips[1], s)));
        }
    }
    bounded(out, SQUARE_MAX)
}

pub fn least_attacker(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let by = attacks_by_type(pos);
    let mut out = Vec::new();
    for c in 0..2 {
        let mut done = 0u64;
        for pt in 0..6 {
            let mut b = by[c][pt] & !done;
            while b != 0 {
                let s = b.trailing_zeros() as usize;
                b &= b - 1;
                out.push((
                    (c * 64 + view_sq(0, flips[0], s)) * 6 + pt,
                    ((1 - c) * 64 + view_sq(1, flips[1], s)) * 6 + pt,
                ));
            }
            done |= by[c][pt];
        }
    }
    bounded(out, SQUARE_MAX)
}

pub fn king_zone(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let by = attacks_by_type(pos);
    let (list, _, _) = pieces(pos);
    let mut out = Vec::new();
    for c in 0..2 {
        let o = 1 - c;
        let Some(&(k, _, _)) = list.iter().find(|&&(_, pc, pt)| pc == o && pt == 5) else { continue };
        let ring = steps(k, &KING) | (1u64 << k);
        // The squares in front of the ring from the king's side: the side
        // to move's pawns push up the board, the other's down.
        let zone = ring | if o == 0 { ring << 8 } else { ring >> 8 };
        let mut b = by[c].iter().fold(0, |x, y| x | y) & zone;
        while b != 0 {
            let s = b.trailing_zeros() as usize;
            b &= b - 1;
            out.push((c * 64 + view_sq(0, flips[0], s), (1 - c) * 64 + view_sq(1, flips[1], s)));
        }
    }
    bounded(out, SQUARE_MAX)
}

pub const THREATENED_PAIRS: usize = 7;
pub const THREATENED_FEATURES: usize = 2 * THREATENED_PAIRS * 64;

// Family L's finder on bitboards, as the engine's sqfeat::threatened() (2026-10-31: walking every piece's rays
// square by square, three vectors a position, held a threat-block training's loader to about 0.9M positions a
// second at two threads). Knight steps and the eight rays from each square, from the tables above.
const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

const fn step_table(dirs: &[(i32, i32)], reach: i32) -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let mut d = 0;
        while d < dirs.len() {
            let (mut f, mut r) = ((sq % 8) as i32 + dirs[d].0, (sq / 8) as i32 + dirs[d].1);
            let mut n = 0;
            while n < reach && f >= 0 && f < 8 && r >= 0 && r < 8 {
                t[sq] |= 1u64 << (r * 8 + f);
                f += dirs[d].0;
                r += dirs[d].1;
                n += 1;
            }
            d += 1;
        }
        sq += 1;
    }
    t
}

const KNIGHT_STEPS: [u64; 64] = step_table(&KNIGHT, 1);
// Rays up the square numbers first (the nearest blocker the lowest bit), then down (the highest).
const RAYS: [[u64; 64]; 8] = [
    step_table(&[(0, 1)], 8),
    step_table(&[(1, 0)], 8),
    step_table(&[(1, 1)], 8),
    step_table(&[(-1, 1)], 8),
    step_table(&[(0, -1)], 8),
    step_table(&[(-1, 0)], 8),
    step_table(&[(1, -1)], 8),
    step_table(&[(-1, -1)], 8),
];
const BISHOP_RAYS: [usize; 4] = [2, 3, 6, 7];
const ROOK_RAYS: [usize; 4] = [0, 1, 4, 5];

// A slider's attacks along `rays`: each ray up to and including its first blocker.
fn slide(sq: usize, occ: u64, rays: [usize; 4]) -> u64 {
    rays.iter().fold(0, |b, &d| {
        let ray = RAYS[d][sq];
        let blockers = ray & occ;
        if blockers == 0 {
            return b | ray;
        }
        let first = if d < 4 { blockers.trailing_zeros() } else { 63 - blockers.leading_zeros() };
        b | (ray ^ RAYS[d][first as usize])
    })
}

// The squares a side's pawns attack: colour 0's up the board.
fn pawn_attacks(colour: usize, pawns: u64) -> u64 {
    if colour == 0 {
        ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
    } else {
        ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7)
    }
}

fn squares_of(mut b: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (b != 0).then(|| {
            let s = b.trailing_zeros() as usize;
            b &= b - 1;
            s
        })
    })
}

/// Pieces threatened by a lesser piece (family L, src/square_features.h): each knight, bishop, rook and queen
/// attacked by a cheaper enemy piece, by its type and its cheapest attacker's tier: (colour x 7 + pair) x 64 + its
/// square, the pairs knight by pawn, bishop by pawn, rook by pawn, rook by minor, queen by pawn, by minor, by rook.
/// In ascending squares, the order the board lists its pieces.
pub fn threatened(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let mut by_type = [[0u64; 6]; 2];
    for (piece, square) in pos.into_iter() {
        by_type[usize::from(piece & 8 != 0)][(piece & 7) as usize] |= 1u64 << square;
    }
    let occ = pos.occ();
    let mut victims = [[0u64; THREATENED_PAIRS]; 2];
    for c in 0..2 {
        let (ours, theirs) = (&by_type[c], &by_type[1 - c]);
        let (rooks, queens) = (ours[3], ours[4]);
        let by_pawns = pawn_attacks(1 - c, theirs[0]);
        // The other side's minors and rooks only when they have something to find.
        let (mut by_minors, mut by_rooks) = (0, 0);
        if rooks | queens != 0 {
            by_minors = squares_of(theirs[1]).fold(0, |b, s| b | KNIGHT_STEPS[s])
                | squares_of(theirs[2]).fold(0, |b, s| b | slide(s, occ, BISHOP_RAYS));
        }
        if queens != 0 {
            by_rooks = squares_of(theirs[3]).fold(0, |b, s| b | slide(s, occ, ROOK_RAYS));
        }
        victims[c] = [
            ours[1] & by_pawns,
            ours[2] & by_pawns,
            rooks & by_pawns,
            rooks & by_minors & !by_pawns,
            queens & by_pawns,
            queens & by_minors & !by_pawns,
            queens & by_rooks & !(by_pawns | by_minors),
        ];
    }
    let all = victims.iter().flatten().fold(0, |x, y| x | y);
    let out = squares_of(all)
        .map(|s| {
            let (c, pair) = (0..2)
                .flat_map(|c| (0..THREATENED_PAIRS).map(move |k| (c, k)))
                .find(|&(c, k)| victims[c][k] >> s & 1 != 0)
                .expect("a victim in no pair");
            (
                (c * THREATENED_PAIRS + pair) * 64 + view_sq(0, flips[0], s),
                ((1 - c) * THREATENED_PAIRS + pair) * 64 + view_sq(1, flips[1], s),
            )
        })
        .collect();
    bounded(out, SQUARE_MAX)
}

pub const PIECE_STATES: usize = 5;
pub const PIECE_STATE_FEATURES: usize = 2 * PIECE_STATES * 64;
pub const PIECE_STATE_MAX: usize = 32;

// The squares a side's pawns could attack as they advance (colour 0's up the board): the files next to each pawn's,
// ahead of it.
fn pawn_reach(colour: usize, pawns: u64) -> u64 {
    let mut ahead = if colour == 0 { pawns << 8 } else { pawns >> 8 };
    if colour == 0 {
        ahead |= ahead << 8;
        ahead |= ahead << 16;
        ahead |= ahead << 32;
    } else {
        ahead |= ahead >> 8;
        ahead |= ahead >> 16;
        ahead |= ahead >> 32;
    }
    ((ahead & !FILE_A) >> 1) | ((ahead & !FILE_H) << 1)
}

/// Piece states, step 1 (src/square_features.h piece_states, the same definitions and numbering): each knight,
/// bishop and rook in one positional state, a correction to its plain piece's weights: a knight on an outpost (ranks
/// 4-6 from its side, defended by an own pawn, beyond every enemy pawn's reach), 0; a bishop on an outpost, 1, else
/// bad (3 or more own pawns on its squares' colour), 2; a rook on an open file, 3, else a half-open one (no own pawn,
/// an enemy one), 4. (own or the other's x 5 + state) x 64 + its square from the view.
pub fn piece_states(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
    let mut by_type = [[0u64; 6]; 2];
    for (piece, square) in pos.into_iter() {
        by_type[usize::from(piece & 8 != 0)][(piece & 7) as usize] |= 1u64 << square;
    }
    let all_pawns = by_type[0][0] | by_type[1][0];
    let mut out = Vec::new();
    for c in 0..2 {
        let (own, enemy) = (by_type[c][0], by_type[1 - c][0]);
        // Ranks 4-6 from the side's own: colour 0's ranks 4-6, colour 1's 5-3.
        let ranks: u64 = if c == 0 { 0x0000_FFFF_FF00_0000 } else { 0x0000_00FF_FFFF_0000 };
        let outposts = ranks & pawn_attacks(c, own) & !pawn_reach(1 - c, enemy);
        let mut put = |state: usize, s: usize| {
            out.push((
                (c * PIECE_STATES + state) * 64 + view_sq(0, flips[0], s),
                ((1 - c) * PIECE_STATES + state) * 64 + view_sq(1, flips[1], s),
            ));
        };
        for s in squares_of(by_type[c][1] & outposts) {
            put(0, s);
        }
        for s in squares_of(by_type[c][2]) {
            let colour = if (1u64 << s) & LIGHT != 0 { LIGHT } else { !LIGHT };
            if outposts >> s & 1 != 0 {
                put(1, s);
            } else if (own & colour).count_ones() >= 3 {
                put(2, s);
            }
        }
        for s in squares_of(by_type[c][3]) {
            let file = FILE_A << (s % 8);
            if all_pawns & file == 0 {
                put(3, s);
            } else if own & file == 0 {
                put(4, s);
            }
        }
    }
    out
}

pub const PAWN_PIECE_FEATURES: usize = 512;

/// The piece-dependent pawn predicates (group A2): (predicate x 2 + the
/// pawn's colour) x 64 + its square, as src/square_features.h defines them.
pub fn pawn_pieces(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let (list, at, occ) = pieces(pos);
    let mut pawns = [0u64; 2];
    let mut kings = [None; 2];
    for &(s, c, pt) in &list {
        if pt == 0 {
            pawns[c] |= 1u64 << s;
        } else if pt == 5 {
            kings[c] = Some(s);
        }
    }
    let piece_attackers = |c: usize, s: usize| {
        list.iter().any(|&(a, pc, pt)| pc == c && pt != 0 && attacks(c, pt, a, occ) & (1u64 << s) != 0)
    };
    // c's pieces pinned to their king by an enemy slider.
    let pinned = |c: usize| {
        let Some(k) = kings[c] else { return 0u64 };
        let mut out = 0u64;
        for &(a, pc, pt) in &list {
            let lines = match pt {
                2 => attacks(0, 2, k, 0),
                3 => attacks(0, 3, k, 0),
                4 => attacks(0, 4, k, 0),
                _ => 0,
            };
            if pc == c || lines & (1u64 << a) == 0 {
                continue;
            }
            let b = crate::pairs::between(k, a) & occ;
            if b.count_ones() == 1 && at[b.trailing_zeros() as usize].is_some_and(|(bc, _)| bc == c) {
                out |= b;
            }
        }
        out
    };
    let mut out = Vec::new();
    for c in 0..2 {
        let pins = pinned(c);
        let mut b = pawns[c];
        while b != 0 {
            let s = b.trailing_zeros() as usize;
            b &= b - 1;
            // Own pawns defending s: where a pawn of the other direction on s attacks.
            let defenders = attacks(1 - c, 0, s, 0) & pawns[c];
            let stop = if c == 0 { s + 8 } else { s.wrapping_sub(8) };
            let blocked = stop < 64 && occ & !(pawns[0] | pawns[1]) & (1u64 << stop) != 0;
            let on = [
                piece_attackers(c, s),
                defenders != 0 && defenders & !pins == 0,
                piece_attackers(1 - c, s),
                blocked,
            ];
            for (p, &yes) in on.iter().enumerate() {
                if yes {
                    out.push(((p * 2 + c) * 64 + view_sq(0, flips[0], s), (p * 2 + 1 - c) * 64 + view_sq(1, flips[1], s)));
                }
            }
        }
    }
    bounded(out, SQUARE_MAX)
}

pub const CONTROL_COUNT_FEATURES: usize = 384;
pub const CONTROL_COUNT_MAX: usize = 384;

/// Control counts (src/square_features.h, the author's "negative board"):
/// how many times each side attacks each square, as a thermometer: (colour
/// x 64 + square) x 3 + level, level k for at least k + 1 attackers.
pub fn control_counts(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let (list, _, occ) = pieces(pos);
    let mut out = Vec::new();
    for c in 0..2 {
        let mut level = [0u64; 3];
        for &(s, pc, pt) in &list {
            if pc != c {
                continue;
            }
            let b = attacks(c, pt, s, occ);
            level[2] |= level[1] & b;
            level[1] |= level[0] & b;
            level[0] |= b;
        }
        for (k, &l) in level.iter().enumerate() {
            let mut b = l;
            while b != 0 {
                let s = b.trailing_zeros() as usize;
                b &= b - 1;
                out.push(((c * 64 + view_sq(0, flips[0], s)) * 3 + k, ((1 - c) * 64 + view_sq(1, flips[1], s)) * 3 + k));
            }
        }
    }
    out
}

pub const MOBILITY_STEPS: usize = 8 + 13 + 14 + 24;
pub const MOBILITY_FEATURES: usize = 4 * MOBILITY_STEPS;
pub const MOBILITY_MAX: usize = MOBILITY_FEATURES;

/// Mobility (src/square_features.h, the author): each knight, bishop, rook
/// and queen's safe moves (attacked squares not holding its own pieces nor
/// attacked by an enemy pawn), capped by type, as a thermometer per side
/// and type: (colour x 2 + level) x 59 + type's first + k - 1 for "at least
/// level + 1 of those pieces have k or more". No squares, so no flips.
pub fn mobility(pos: &ChessBoard, _flips: [usize; 2]) -> Vec<(usize, usize)> {
    const FIRST: [usize; 4] = [0, 8, 21, 35];
    const CAP: [u32; 4] = [8, 13, 14, 24];
    let (list, _, occ) = pieces(pos);
    let (mut own, mut pawn_attacks) = ([0u64; 2], [0u64; 2]);
    for &(s, c, pt) in &list {
        own[c] |= 1u64 << s;
        if pt == 0 {
            pawn_attacks[c] |= attacks(c, 0, s, occ);
        }
    }
    let mut out = Vec::new();
    for c in 0..2 {
        let safe = !own[c] & !pawn_attacks[1 - c];
        for t in 1..=4 {
            let mut level = [0u32; 2];
            for &(s, pc, pt) in &list {
                if pc == c && pt == t {
                    let reach = (1u32 << (attacks(c, t, s, occ) & safe).count_ones().min(CAP[t - 1])) - 1;
                    level[1] |= level[0] & reach;
                    level[0] |= reach;
                }
            }
            for (l, &bits) in level.iter().enumerate() {
                let mut b = bits;
                while b != 0 {
                    let k = b.trailing_zeros() as usize;
                    b &= b - 1;
                    let at = FIRST[t - 1] + k;
                    out.push(((c * 2 + l) * MOBILITY_STEPS + at, ((1 - c) * 2 + l) * MOBILITY_STEPS + at));
                }
            }
        }
    }
    out
}

pub const PASSER_PIECE_LABELS: usize = 8;
pub const PASSER_PIECE_FEATURES: usize = PASSER_PIECE_LABELS * 2 * 64;

/// Passed-pawn quality, the piece-dependent part (src/square_features.h;
/// the author): for each passed pawn, (label x 2 + colour) x 64 + square:
/// blockaded by an enemy knight, by an enemy bishop, by any other piece;
/// path clear; path safe; an own rook or queen behind it, an enemy one;
/// unstoppable (a pawn ending, path clear, the enemy king outside its
/// square, the side to move counted).
pub fn passers(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let (list, at, occ) = pieces(pos);
    let by = attacks_by_type(pos);
    let mut pawns = [0u64; 2];
    let mut kings = [None; 2];
    let mut pawn_ending = true;
    for &(s, c, pt) in &list {
        match pt {
            0 => pawns[c] |= 1u64 << s,
            5 => kings[c] = Some(s),
            _ => pawn_ending = false,
        }
    }
    let mut out = Vec::new();
    for c in 0..2 {
        let o = 1 - c;
        let enemy_attacks = by[o].iter().fold(0, |x, y| x | y);
        let mut b = pawns[c];
        while b != 0 {
            let s = b.trailing_zeros() as usize;
            b &= b - 1;
            let (f, r) = (s % 8, s / 8);
            let file = 0x0101_0101_0101_0101u64 << f;
            // Ahead and behind on its file: colour 0 moves up, 1 down.
            let above = if r == 7 { 0 } else { !0u64 << (8 * (r + 1)) };
            let below = if r == 0 { 0 } else { (1u64 << (8 * r)) - 1 };
            let (ahead_ranks, behind_ranks) = if c == 0 { (above, below) } else { (below, above) };
            let side_files = (if f > 0 { file >> 1 } else { 0 }) | (if f < 7 { file << 1 } else { 0 });
            if pawns[o] & (file | side_files) & ahead_ranks != 0 {
                continue; // not passed
            }
            let ahead = file & ahead_ranks;
            let behind = file & behind_ranks;
            let stop = if c == 0 { s + 8 } else { s - 8 };
            let blocker = at[stop];
            let back = attacks(0, 3, s, occ) & behind & occ;
            let major_behind = |side: usize| {
                back != 0 && at[back.trailing_zeros() as usize].is_some_and(|(bc, bt)| bc == side && (bt == 3 || bt == 4))
            };
            let mut unstoppable = false;
            if let (true, true, Some(k)) = (pawn_ending, ahead & occ == 0, kings[o]) {
                let own_rank = if c == 0 { r } else { 7 - r };
                let steps = 7 - own_rank - usize::from(own_rank == 1);
                let promo_rank = if c == 0 { 7 } else { 0 };
                let distance = (k % 8).abs_diff(f).max((k / 8).abs_diff(promo_rank));
                // The side to move is colour 0: the enemy moves first when c is 1.
                unstoppable = distance as i64 - i64::from(c == 1) > steps as i64;
            }
            let on = [
                blocker.is_some_and(|(bc, bt)| bc == o && bt == 1),
                blocker.is_some_and(|(bc, bt)| bc == o && bt == 2),
                blocker.is_some_and(|(bc, bt)| !(bc == o && (bt == 1 || bt == 2))),
                ahead & occ == 0,
                ahead & enemy_attacks == 0,
                major_behind(c),
                major_behind(o),
                unstoppable,
            ];
            for (p, &yes) in on.iter().enumerate() {
                if yes {
                    out.push(((p * 2 + c) * 64 + view_sq(0, flips[0], s), (p * 2 + 1 - c) * 64 + view_sq(1, flips[1], s)));
                }
            }
        }
    }
    bounded(out, SQUARE_MAX)
}

pub const EMPTY_CONTROL_FEATURES: usize = 192;
pub const EMPTY_CONTROL_MAX: usize = 64;
const KING_STEPS: [u64; 64] = step_table(&KING, 1);

// Every square a side attacks (colour 0 the side to move), with the board's blockers.
fn attacked_by(by: &[u64; 6], colour: usize, occ: u64) -> u64 {
    pawn_attacks(colour, by[0])
        | squares_of(by[1]).fold(0, |b, s| b | KNIGHT_STEPS[s])
        | squares_of(by[2] | by[4]).fold(0, |b, s| b | slide(s, occ, BISHOP_RAYS))
        | squares_of(by[3] | by[4]).fold(0, |b, s| b | slide(s, occ, ROOK_RAYS))
        | squares_of(by[5]).fold(0, |b, s| b | KING_STEPS[s])
}

/// Family E, control of empty squares (src/square_features.h, in a slice of the first layer): each empty square
/// attacked by one side only, or by both, from the view's side: state x 64 + its square, state 0 the view's side
/// only, 1 the other side only, 2 both. Both views of each square together.
pub fn empty_control(pos: &ChessBoard, flips: [usize; 2]) -> Vec<(usize, usize)> {
    let mut by_type = [[0u64; 6]; 2];
    for (piece, square) in pos.into_iter() {
        by_type[usize::from(piece & 8 != 0)][(piece & 7) as usize] |= 1u64 << square;
    }
    let occ = pos.occ();
    let (a0, a1) = (attacked_by(&by_type[0], 0, occ), attacked_by(&by_type[1], 1, occ));
    let empty = !occ;
    // The side to move's only, the other side's only, both: from the other view the first two swap.
    let sets = [empty & a0 & !a1, empty & a1 & !a0, empty & a0 & a1];
    let mut out = Vec::with_capacity(EMPTY_CONTROL_MAX);
    for (k, &set) in sets.iter().enumerate() {
        let other = [1, 0, 2][k];
        for s in squares_of(set) {
            out.push((k * 64 + view_sq(0, flips[0], s), other * 64 + view_sq(1, flips[1], s)));
        }
    }
    out
}

/// Prints a position's family E inputs, both views, each sorted, as the engine's nnueinputs prints them.
pub fn print_empty(fen: &str, mirrored: bool) {
    let board = crate::kingstate::parse(&format!("{fen} | 0 | 0.5")).expect("bad FEN");
    let (mut stm, mut ntm): (Vec<usize>, Vec<usize>) =
        empty_control(&board, crate::sideblock::flips(&board, mirrored)).into_iter().unzip();
    stm.sort_unstable();
    ntm.sort_unstable();
    let join = |v: &[usize]| v.iter().map(|x| format!(" {x}")).collect::<String>();
    println!("empty stm{}\nempty ntm{}", join(&stm), join(&ntm));
}

// Family R, pieces' relations (test 203): src/square_features.h's definitions and numbering, on bullet's boards. The
// trainer's --relations takes letters: t threats, s support, c the target-centred encoding, x its extras, p its pawn
// contacts (relr-pawns, with c only), e two or more en prise (relr-enprise, with c only), a the available tactics
// (relr-tactics, with c only), g the passers' geometry (relr-geometry, with c only), m trapped pieces (relr-trapped,
// with c only), k king attack geometry (relr-king, with c only; the second feature word's bits 1, 2, 3, 5, 8, 9, 10,
// 11, 12 and 13).
pub const REL_THREATS: u32 = 2;
pub const REL_SUPPORT: u32 = 4;
pub const REL_CENTRED_BIT: u32 = 8;
pub const REL_EXTRAS_BIT: u32 = 32;
pub const REL_PAWNS_BIT: u32 = 256;
pub const REL_ENPRISE_BIT: u32 = 512;
pub const REL_TACTICS_BIT: u32 = 1024;
pub const REL_GEOMETRY_BIT: u32 = 2048;
pub const REL_TRAPPED_BIT: u32 = 4096;
pub const REL_KING_BIT: u32 = 8192;
pub const REL_CLASSES: usize = 34;
pub const REL_TARGETS: usize = 304;
pub const REL_CENTRED: usize = 2 * REL_TARGETS * REL_CLASSES;
pub const REL_XRAY: usize = 2 * 368 * 16 * 2;
pub const REL_PASSER_PRESSURE: usize = 2 * 64 * REL_CLASSES * 2;
pub const REL_PASSER_BLOCK: usize = 2 * 64 * 6 * 2;
pub const REL_KING_AREA: usize = 2 * 64 * REL_CLASSES * 2;
pub const REL_EXTRAS: usize = 2 * REL_XRAY + REL_PASSER_PRESSURE + REL_PASSER_BLOCK + REL_KING_AREA;
pub const REL_PAWN_KING: usize = 2 * 48 * 2;
pub const REL_LOOSE: usize = 2 * 48;
pub const REL_PAWNS: usize = REL_PAWN_KING + REL_LOOSE;
pub const REL_ENPRISE_FLAG: usize = 2 * 2;
pub const REL_ENPRISE_PAIR: usize = 2 * REL_TARGETS * 6 * 5 * 2;
pub const REL_ENPRISE: usize = REL_ENPRISE_FLAG + REL_ENPRISE_PAIR;
// The available tactics' kinds (checking fork, quiet fork, checking skewer, skewer, pin, discovered check): movers,
// keys, where each kind's inputs begin, its first cell (src/square_features.h).
pub const TAC_MOVERS: [usize; 6] = [5, 5, 3, 3, 3, 5];
pub const TAC_KEYS: [usize; 6] = [4, 10, 4, 20, 20, 5];
pub const TAC_OFFSET: [usize; 7] = [0, 2560, 8960, 10496, 18176, 25856, 29056];
pub const TAC_CELL: [usize; 6] = [184, 189, 194, 197, 200, 203];
pub const REL_TACTICS: usize = TAC_OFFSET[6];
pub const TAC_GROUPS_MAX: usize = 64;
pub const REL_GRACE: usize = 2 * 14;
pub const REL_GKINGS: usize = 2 * 48 * 64;
pub const REL_GROOK: usize = 2 * 48 * 2;
pub const REL_GSEVENTH: usize = 2 * 8 * 2;
pub const REL_GEOMETRY: usize = REL_GRACE + REL_GKINGS + REL_GROOK + REL_GSEVENTH;
pub const REL_TRAPPED_ENPRISE: usize = 2 * 4 * 64 * 6;
pub const REL_TRAPPED_IDLE: usize = 2 * 4 * 64 * 2;
pub const REL_TRAPPED: usize = REL_TRAPPED_ENPRISE + REL_TRAPPED_IDLE;
// King attack geometry (bit 13, relr-king; src/square_features.h): the queen near the king, x-rays onto it, the
// king against pawns.
pub const REL_KQUEEN: usize = 2 * 54;
pub const REL_KXRAY: usize = 2 * 2 * 60;
pub const REL_KPAWNS: usize = 2 * 24;
pub const REL_KING_GEOMETRY: usize = REL_KQUEEN + REL_KXRAY + REL_KPAWNS;
pub const RELATION_MAX: usize = 512;

/// The --relations letters as the second feature word's bits (None for a letter it doesn't know, or c alone).
/// t and s need c.
pub fn relation_bits(letters: &str) -> Option<u32> {
    let mut bits = 0;
    for ch in letters.chars() {
        bits |= match ch {
            't' => REL_THREATS,
            's' => REL_SUPPORT,
            'c' => REL_CENTRED_BIT,
            'x' => REL_EXTRAS_BIT,
            'p' => REL_PAWNS_BIT,
            'e' => REL_ENPRISE_BIT,
            'a' => REL_TACTICS_BIT,
            'g' => REL_GEOMETRY_BIT,
            'm' => REL_TRAPPED_BIT,
            'k' => REL_KING_BIT,
            _ => return None,
        };
    }
    if bits & REL_CENTRED_BIT != 0 && bits & (REL_THREATS | REL_SUPPORT) == 0 {
        return None;
    }
    if bits & (REL_THREATS | REL_SUPPORT) != 0 && bits & REL_CENTRED_BIT == 0 {
        return None;
    }
    if bits & (REL_PAWNS_BIT | REL_ENPRISE_BIT | REL_TACTICS_BIT | REL_GEOMETRY_BIT | REL_TRAPPED_BIT | REL_KING_BIT) != 0
        && bits & REL_CENTRED_BIT == 0
    {
        return None;
    }
    Some(bits)
}

pub fn relation_size(bits: u32) -> usize {
    let direct = REL_CENTRED;
    (if bits & REL_THREATS != 0 { direct } else { 0 })
        + (if bits & REL_SUPPORT != 0 { direct } else { 0 })
        + (if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 })
        + (if bits & REL_PAWNS_BIT != 0 { REL_PAWNS } else { 0 })
        + (if bits & REL_ENPRISE_BIT != 0 { REL_ENPRISE } else { 0 })
        + (if bits & REL_TACTICS_BIT != 0 { REL_TACTICS } else { 0 })
        + (if bits & REL_GEOMETRY_BIT != 0 { REL_GEOMETRY } else { 0 })
        + (if bits & REL_TRAPPED_BIT != 0 { REL_TRAPPED } else { 0 })
        + (if bits & REL_KING_BIT != 0 { REL_KING_GEOMETRY } else { 0 })
}

fn direction(dirs: &[(i32, i32)], df: i32, dr: i32) -> usize {
    dirs.iter().position(|&d| d == (df, dr)).expect("a direction of the piece")
}

// The line a direct relation's pressure arrives on, from the attacker's square a to the target's b (view squares).
fn relation_line(piece_type: usize, a: usize, b: usize) -> usize {
    let (df, dr) = ((b % 8) as i32 - (a % 8) as i32, (b / 8) as i32 - (a / 8) as i32);
    match piece_type {
        0 => usize::from(df > 0),
        1 => 2 + direction(&KNIGHT, df, dr),
        2 => 10 + direction(&DIAG, df.signum(), dr.signum()),
        3 => 14 + direction(&ORTH, df.signum(), dr.signum()),
        4 => 18 + direction(&KING, df.signum(), dr.signum()),
        _ => 26 + direction(&KING, df, dr),
    }
}

// A slider's line for an x-ray: B 0-3, R 4-7, Q 8-15.
fn xray_line(piece_type: usize, a: usize, b: usize) -> usize {
    let (df, dr) = (((b % 8) as i32 - (a % 8) as i32).signum(), ((b / 8) as i32 - (a / 8) as i32).signum());
    match piece_type {
        2 => direction(&DIAG, df, dr),
        3 => 4 + direction(&ORTH, df, dr),
        _ => 8 + direction(&KING, df, dr),
    }
}

fn target_index(piece_type: usize, s: usize) -> usize {
    if piece_type == 0 { s - 8 } else { 48 + (piece_type - 1) * 64 + s }
}


/// Family R's (stm, ntm) offsets into its block for `bits` (the second feature word's), all or nothing past
/// RELATION_MAX.
pub fn relations(pos: &ChessBoard, flips: [usize; 2], bits: u32) -> Vec<(usize, usize)> {
    let (list, at, occ) = pieces(pos);
    let direct = REL_CENTRED;
    let support_base = if bits & REL_THREATS != 0 { direct } else { 0 };
    let extras_base = support_base + if bits & REL_SUPPORT != 0 { direct } else { 0 };
    let vs = |v: usize, s: usize| view_sq(v, flips[v], s);
    let rel = |v: usize, c: usize| usize::from(c != v);
    let mut out = Vec::new();

    if bits & (REL_THREATS | REL_SUPPORT) != 0 {
        for &(s, ca, ta) in &list {
            for t in squares_of(attacks(ca, ta, s, occ) & occ) {
                let (cb, tb) = at[t].expect("an occupied square");
                if tb == 5 {
                    continue;
                }
                let threat = cb != ca;
                if bits & (if threat { REL_THREATS } else { REL_SUPPORT }) == 0 {
                    continue;
                }
                let base = if threat { 0 } else { support_base };
                let index = |v: usize| {
                    let (a, b) = (vs(v, s), vs(v, t));
                    base + (rel(v, cb) * REL_TARGETS + target_index(tb, b)) * REL_CLASSES + relation_line(ta, a, b)
                };
                out.push((index(0), index(1)));
            }
        }
    }

    if bits & REL_EXTRAS_BIT != 0 {
        let xs = extras_base + REL_XRAY;
        let pp = xs + REL_XRAY;
        let pb = pp + REL_PASSER_PRESSURE;
        let ka = pb + REL_PASSER_BLOCK;
        // X-rays: along each of a slider's lines, the first piece and the one behind it.
        for &(s, cs, ts) in &list {
            if !(2..=4).contains(&ts) {
                continue;
            }
            for &(df, dr) in &KING {
                let diagonal = df != 0 && dr != 0;
                if (ts == 2 && !diagonal) || (ts == 3 && diagonal) {
                    continue;
                }
                let mut between = None;
                let (mut x, mut y) = ((s % 8) as i32 + df, (s / 8) as i32 + dr);
                while (0..8).contains(&x) && (0..8).contains(&y) {
                    let t = (y * 8 + x) as usize;
                    x += df;
                    y += dr;
                    let Some((ct, tt)) = at[t] else { continue };
                    let Some(m) = between else {
                        between = Some(t);
                        continue;
                    };
                    let own_between = usize::from(at[m].expect("a piece").0 != cs);
                    let base = if ct != cs { extras_base } else { xs };
                    let index = |v: usize| {
                        let b = vs(v, t);
                        let target = if tt == 5 { REL_TARGETS + b } else { target_index(tt, b) };
                        base + ((rel(v, ct) * 368 + target) * 16 + xray_line(ts, vs(v, s), b)) * 2 + own_between
                    };
                    out.push((index(0), index(1)));
                    break;
                }
            }
        }
        // Every piece attacking square q but those on `skip`: (square, colour, type).
        let attackers = |q: usize, skip: u64| -> Vec<(usize, usize, usize)> {
            list.iter()
                .copied()
                .filter(|&(a, ca, ta)| skip & (1u64 << a) == 0 && attacks(ca, ta, a, occ) & (1u64 << q) != 0)
                .collect()
        };
        // Passed pawns' stop squares: who bears on each, and the piece standing on it.
        let mut pawns = [0u64; 2];
        for &(s, c, pt) in &list {
            if pt == 0 {
                pawns[c] |= 1u64 << s;
            }
        }
        for cp in 0..2 {
            for s in squares_of(pawns[cp]) {
                let r = s / 8;
                let file = FILE_A << (s % 8);
                let files = file | ((file & !FILE_H) << 1) | ((file & !FILE_A) >> 1);
                let ahead = if cp == 0 {
                    if r >= 7 { 0 } else { !0u64 << ((r + 1) * 8) }
                } else {
                    (1u64 << (r * 8)) - 1
                };
                if pawns[1 - cp] & files & ahead != 0 || pawns[cp] & file & ahead != 0 {
                    continue;
                }
                let stop = if cp == 0 { s + 8 } else { s - 8 };
                for (a, ca, ta) in attackers(stop, 0) {
                    let index = |v: usize| {
                        let sv = vs(v, stop);
                        pp + ((rel(v, cp) * 64 + sv) * REL_CLASSES + relation_line(ta, vs(v, a), sv)) * 2 + usize::from(ca != cp)
                    };
                    out.push((index(0), index(1)));
                }
                if let Some((cx, tx)) = at[stop] {
                    let index = |v: usize| pb + ((rel(v, cp) * 64 + vs(v, stop)) * 6 + tx) * 2 + usize::from(cx != cp);
                    out.push((index(0), index(1)));
                }
            }
        }
        // The king area: each piece but the king itself attacking a square next to a king.
        for &(k, ck, kt) in &list {
            if kt != 5 {
                continue;
            }
            for q in squares_of(steps(k, &KING)) {
                for (a, ca, ta) in attackers(q, 1u64 << k) {
                    let index = |v: usize| {
                        let qv = vs(v, q);
                        ka + ((rel(v, ck) * 64 + qv) * REL_CLASSES + relation_line(ta, vs(v, a), qv)) * 2 + usize::from(ca != ck)
                    };
                    out.push((index(0), index(1)));
                }
            }
        }
    }

    if bits & REL_PAWNS_BIT != 0 {
        // The pawn contacts (bit 8; src/square_features.h): each side's attacks (pawns, the king, all), then each
        // pawn's state: the enemy king attacking it with no own pawn defending it, by whether an own piece does;
        // the loose pawn, attacked and defended by nothing.
        let pk = extras_base + if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 };
        let lp = pk + REL_PAWN_KING;
        let mut by_type = [[0u64; 6]; 2];
        for &(s, c, pt) in &list {
            by_type[c][pt] |= 1u64 << s;
        }
        let all = [attacked_by(&by_type[0], 0, occ), attacked_by(&by_type[1], 1, occ)];
        let by_pawn = [pawn_attacks(0, by_type[0][0]), pawn_attacks(1, by_type[1][0])];
        let by_king = [squares_of(by_type[0][5]).fold(0, |b, s| b | KING_STEPS[s]), squares_of(by_type[1][5]).fold(0, |b, s| b | KING_STEPS[s])];
        for c in 0..2 {
            for s in squares_of(by_type[c][0] & by_king[1 - c] & !by_pawn[c]) {
                let undefended = usize::from(all[c] & (1u64 << s) == 0);
                let index = |v: usize| pk + (rel(v, c) * 48 + vs(v, s) - 8) * 2 + undefended;
                out.push((index(0), index(1)));
            }
            for s in squares_of(by_type[c][0] & all[1 - c] & !all[c]) {
                let index = |v: usize| lp + rel(v, c) * 48 + vs(v, s) - 8;
                out.push((index(0), index(1)));
            }
        }
    }

    if bits & REL_ENPRISE_BIT != 0 {
        // Two or more en prise (bit 9; src/square_features.h): each side's attacks by type, each piece's state (en
        // prise to a lower piece, or attacked and undefended), then for a side with two or more the flag and each
        // piece with each other one, by the other's type and whether one enemy piece attacks both, each input once.
        let ef = extras_base
            + if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 }
            + if bits & REL_PAWNS_BIT != 0 { REL_PAWNS } else { 0 };
        let ep = ef + REL_ENPRISE_FLAG;
        let mut by = [[0u64; 6]; 2];
        let reach: Vec<(usize, usize, u64)> = list.iter().map(|&(s, c, pt)| (s, c, attacks(c, pt, s, occ))).collect();
        for (k, &(_, c, pt)) in list.iter().enumerate() {
            by[c][pt] |= reach[k].2;
        }
        let all = [by[0].iter().fold(0, |a, b| a | b), by[1].iter().fold(0, |a, b| a | b)];
        for c in 0..2 {
            let o = 1 - c;
            let minor = by[o][1] | by[o][2];
            // (square, type, lowest attacker's type, the enemy pieces attacking it as a bitboard of their squares)
            let mut en: Vec<(usize, usize, usize, u64)> = Vec::new();
            for &(s, pc, pt) in &list {
                if pc != c || pt == 5 {
                    continue;
                }
                let sq = 1u64 << s;
                let lower = (pt >= 1 && by[o][0] & sq != 0) || (pt >= 3 && minor & sq != 0) || (pt == 4 && by[o][3] & sq != 0);
                if !lower && !(all[o] & sq != 0 && all[c] & sq == 0) {
                    continue;
                }
                let lowest = (0..6).find(|&t| by[o][t] & sq != 0).expect("an attacked piece");
                let attackers = reach.iter().filter(|&&(_, ca, r)| ca == o && r & sq != 0).fold(0u64, |a, &(sa, _, _)| a | 1u64 << sa);
                en.push((s, pt, lowest, attackers));
            }
            let k = en.len();
            if k < 2 {
                continue;
            }
            out.push((ef + rel(0, c) * 2 + usize::from(k >= 3), ef + rel(1, c) * 2 + usize::from(k >= 3)));
            for i in 0..k {
                let (s, pt, lowest, att) = en[i];
                let mut seen = 0u32;
                for (j, &(_, qt, _, qatt)) in en.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let key = qt * 2 + usize::from(att & qatt != 0);
                    if seen & (1 << key) != 0 {
                        continue;
                    }
                    seen |= 1 << key;
                    let index = |v: usize| ep + ((rel(v, c) * REL_TARGETS + target_index(pt, vs(v, s))) * 6 + lowest) * 10 + key;
                    out.push((index(0), index(1)));
                }
            }
        }
    }

    if bits & REL_TACTICS_BIT != 0 {
        // The available tactics (bit 10; src/square_features.h), each side's every quiet move tried on the board.
        let ta = extras_base
            + if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 }
            + if bits & REL_PAWNS_BIT != 0 { REL_PAWNS } else { 0 }
            + if bits & REL_ENPRISE_BIT != 0 { REL_ENPRISE } else { 0 };
        if let Some(groups) = available_tactics(&list, &at, occ) {
            for ((c, kind, mover, to), mask) in groups {
                for key in squares_of(u64::from(mask)) {
                    let index =
                        |v: usize| ta + TAC_OFFSET[kind] + ((rel(v, c) * TAC_MOVERS[kind] + mover) * 64 + vs(v, to)) * TAC_KEYS[kind] + key;
                    out.push((index(0), index(1)));
                }
            }
        }
    }

    if bits & REL_GEOMETRY_BIT != 0 {
        // The passers' geometry (bit 11; src/square_features.h): each passed pawn's race, kings' distances, rook
        // behind and 7th, colour 0's pawns moving up the board.
        let gr = extras_base
            + if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 }
            + if bits & REL_PAWNS_BIT != 0 { REL_PAWNS } else { 0 }
            + if bits & REL_ENPRISE_BIT != 0 { REL_ENPRISE } else { 0 }
            + if bits & REL_TACTICS_BIT != 0 { REL_TACTICS } else { 0 };
        let (gk, gb) = (gr + REL_GRACE, gr + REL_GRACE + REL_GKINGS);
        let gs = gb + REL_GROOK;
        let king = |c: usize| list.iter().find(|&&(_, pc, pt)| pc == c && pt == 5).map(|&(s, _, _)| s);
        if let (Some(k0), Some(k1)) = (king(0), king(1)) {
            let kings = [k0, k1];
            let dist = |a: usize, b: usize| ((a % 8) as i32 - (b % 8) as i32).abs().max((a / 8) as i32 - (b / 8) as i32).max((b / 8) as i32 - (a / 8) as i32);
            for c in 0..2 {
                let o = 1 - c;
                let pieces = list.iter().any(|&(_, pc, pt)| pc == o && (1..=4).contains(&pt));
                let mut raced = Vec::new();
                for &(s, pc, pt) in &list {
                    if pc != c || pt != 0 {
                        continue;
                    }
                    let (f, r) = (s % 8, s / 8);
                    let ahead = |sq: usize| if c == 0 { sq / 8 > r } else { sq / 8 < r };
                    let blocked = list.iter().any(|&(q, qc, qt)| {
                        qt == 0 && ahead(q) && ((qc == o && (q % 8).abs_diff(f) <= 1) || (qc == c && q % 8 == f))
                    });
                    if blocked {
                        continue;
                    }
                    let rank = if c == 0 { r } else { 7 - r };
                    let promo = if c == 0 { 56 + f } else { f };
                    let moves = 7 - rank as i32 - i32::from(rank == 1);
                    let margin = (dist(kings[o], promo) - moves).clamp(-3, 3);
                    let key = ((margin + 3) * 2) as usize + usize::from(pieces);
                    if !raced.contains(&key) {
                        raced.push(key);
                        out.push((gr + rel(0, c) * 14 + key, gr + rel(1, c) * 14 + key));
                    }
                    let (dk, de) = (dist(kings[c], promo) as usize, dist(kings[o], promo) as usize);
                    let kidx = |v: usize| gk + ((rel(v, c) * 48 + vs(v, s) - 8) * 8 + dk) * 8 + de;
                    out.push((kidx(0), kidx(1)));
                    // The first piece behind the pawn on its file.
                    let mut q = s as i32;
                    let step = if c == 0 { -8 } else { 8 };
                    loop {
                        q += step;
                        if !(0..64).contains(&q) {
                            break;
                        }
                        if let Some((qc, qt)) = at[q as usize] {
                            if qt == 3 {
                                let bidx = |v: usize| gb + (rel(v, c) * 48 + vs(v, s) - 8) * 2 + usize::from(qc != c);
                                out.push((bidx(0), bidx(1)));
                            }
                            break;
                        }
                    }
                    if rank == 6 && at[promo].is_none() {
                        let contested = attackers_on(&at, promo, o, occ) != 0 && attackers_on(&at, promo, c, occ) == 0;
                        let sidx = |v: usize| gs + (rel(v, c) * 8 + vs(v, promo) % 8) * 2 + usize::from(contested);
                        out.push((sidx(0), sidx(1)));
                    }
                }
            }
        }
    }

    if bits & REL_TRAPPED_BIT != 0 {
        // Trapped pieces (bit 12; src/square_features.h), every move of each piece tried on the board: those en
        // prise, and those not en prise off their starting squares (colour 0's first rank the board's first).
        let tp = extras_base
            + if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 }
            + if bits & REL_PAWNS_BIT != 0 { REL_PAWNS } else { 0 }
            + if bits & REL_ENPRISE_BIT != 0 { REL_ENPRISE } else { 0 }
            + if bits & REL_TACTICS_BIT != 0 { REL_TACTICS } else { 0 }
            + if bits & REL_GEOMETRY_BIT != 0 { REL_GEOMETRY } else { 0 };
        let king = |c: usize| list.iter().find(|&&(_, pc, pt)| pc == c && pt == 5).map(|&(s, _, _)| s);
        if let (Some(k0), Some(k1)) = (king(0), king(1)) {
            let kings = [k0, k1];
            let mut by = [[0u64; 6]; 2];
            for &(s, c, pt) in &list {
                by[c][pt] |= attacks(c, pt, s, occ);
            }
            let all = [by[0].iter().fold(0, |a, b| a | b), by[1].iter().fold(0, |a, b| a | b)];
            let pcs = pieces_bb(&list);
            for c in 0..2 {
                let o = 1 - c;
                if all[o] & (1u64 << kings[c]) != 0 {
                    continue; // in check
                }
                let own = list.iter().filter(|&&(_, pc, _)| pc == c).fold(0u64, |b, &(s, _, _)| b | 1u64 << s);
                let minor = by[o][1] | by[o][2];
                for &(s, pc, pt) in &list {
                    if pc != c || !(1..=4).contains(&pt) {
                        continue;
                    }
                    let sq = 1u64 << s;
                    let lower = by[o][0] & sq != 0 || (pt >= 3 && minor & sq != 0) || (pt == 4 && by[o][3] & sq != 0);
                    let en_prise = lower || (all[o] & sq != 0 && all[c] & sq == 0);
                    let home: &[usize] = match pt {
                        1 => &[1, 6],
                        2 => &[2, 5],
                        3 => &[0, 7],
                        _ => &[3],
                    };
                    if !en_prise && home.iter().any(|&f| s == if c == 0 { f } else { 56 + f }) {
                        continue;
                    }
                    let mut safe = false;
                    let mut any_legal = false;
                    for to in squares_of(attacks(c, pt, s, occ) & !own & !(1u64 << kings[o])) {
                        // The board after the move: the mover from s to `to`, anything captured there gone.
                        let captured = at[to];
                        let mut pcs2 = pcs;
                        pcs2[c][pt] ^= sq | 1u64 << to;
                        if let Some((qc, qt)) = captured {
                            pcs2[qc][qt] &= !(1u64 << to);
                        }
                        let occ2 = (occ & !sq) | 1u64 << to;
                        if attackers_bb(&pcs2, kings[c], o, occ2) != 0 {
                            continue; // illegal
                        }
                        any_legal = true;
                        if captured.is_some_and(|(_, qt)| TCLASS[qt] >= TCLASS[pt]) {
                            safe = true;
                            break;
                        }
                        let enemy_on = attackers_bb(&pcs2, to, o, occ2);
                        let lowest = squares_of(enemy_on).map(|q| TCLASS[at[q].unwrap().1]).min();
                        if lowest.is_none_or(|l| l >= TCLASS[pt] && attackers_bb(&pcs2, to, c, occ2) != 0) {
                            safe = true;
                            break;
                        }
                    }
                    if safe {
                        continue;
                    }
                    if !en_prise {
                        let index = |v: usize| {
                            tp + REL_TRAPPED_ENPRISE + ((rel(v, c) * 4 + pt - 1) * 64 + vs(v, s)) * 2 + usize::from(!any_legal)
                        };
                        out.push((index(0), index(1)));
                        continue;
                    }
                    let lowest = (0..6).find(|&u| by[o][u] & sq != 0).expect("an attacked piece");
                    let index = |v: usize| tp + ((rel(v, c) * 4 + pt - 1) * 64 + vs(v, s)) * 6 + lowest;
                    out.push((index(0), index(1)));
                }
            }
        }
    }
    if bits & REL_KING_BIT != 0 {
        // King attack geometry (bit 13; src/square_features.h): for each king, the queen near it, x-rays onto it and
        // the king against pawns, each input once a view (colour 0's pawns moving up the board).
        let kq = extras_base
            + if bits & REL_EXTRAS_BIT != 0 { REL_EXTRAS } else { 0 }
            + if bits & REL_PAWNS_BIT != 0 { REL_PAWNS } else { 0 }
            + if bits & REL_ENPRISE_BIT != 0 { REL_ENPRISE } else { 0 }
            + if bits & REL_TACTICS_BIT != 0 { REL_TACTICS } else { 0 }
            + if bits & REL_GEOMETRY_BIT != 0 { REL_GEOMETRY } else { 0 }
            + if bits & REL_TRAPPED_BIT != 0 { REL_TRAPPED } else { 0 };
        let (kx, kp) = (kq + REL_KQUEEN, kq + REL_KQUEEN + REL_KXRAY);
        let king = |c: usize| list.iter().find(|&&(_, pc, pt)| pc == c && pt == 5).map(|&(s, _, _)| s);
        if let (Some(k0), Some(k1)) = (king(0), king(1)) {
            let kings = [k0, k1];
            let pcs = pieces_bb(&list);
            let dist = |a: usize, b: usize| (a % 8).abs_diff(b % 8).max((a / 8).abs_diff(b / 8));
            let queens_on = (pcs[0][4] | pcs[1][4]) != 0;
            for c in 0..2 {
                let o = 1 - c;
                let k = kings[c];
                let zone = KING_STEPS[k];
                let mut keys: Vec<usize> = Vec::new();
                // The queen near it: within distance 3, by the zone's defence and the queen's helpers.
                if pcs[o][4] != 0 {
                    let mut defended = 0;
                    let mut helpers_bb = 0u64;
                    for z in squares_of(zone) {
                        if attackers_bb(&pcs, z, c, occ) & !(1u64 << k) != 0 {
                            defended += 1;
                        }
                        helpers_bb |= attackers_bb(&pcs, z, o, occ) & !(1u64 << kings[o]);
                    }
                    let db = if defended <= 2 { 0 } else if defended <= 5 { 1 } else { 2 };
                    for s in squares_of(pcs[o][4]) {
                        let d = dist(s, k);
                        if d > 3 {
                            continue;
                        }
                        let attacked = usize::from(attackers_bb(&pcs, s, c, occ) != 0);
                        let helpers = ((helpers_bb & !(1u64 << s)).count_ones() as usize).min(2);
                        let key = (((d - 1) * 2 + attacked) * 3 + db) * 3 + helpers;
                        let (i0, i1) = (kq + rel(0, c) * 54 + key, kq + rel(1, c) * 54 + key);
                        if !keys.contains(&i0) {
                            keys.push(i0);
                            out.push((i0, i1));
                        }
                    }
                }
                // X-rays onto it: a bishop, rook or queen on its own line to the king with one piece between.
                for ts in 2..=4 {
                    for s in squares_of(pcs[o][ts]) {
                        let (df, dr) = ((k % 8) as i32 - (s % 8) as i32, (k / 8) as i32 - (s / 8) as i32);
                        let diagonal = df != 0 && dr != 0;
                        if diagonal && df.abs() != dr.abs() {
                            continue;
                        }
                        if (ts == 2 && !diagonal) || (ts == 3 && diagonal) {
                            continue;
                        }
                        let (sf, sr) = (df.signum(), dr.signum());
                        let (mut f, mut r) = ((s % 8) as i32 + sf, (s / 8) as i32 + sr);
                        let mut between = Vec::new();
                        while (r * 8 + f) as usize != k {
                            let q = (r * 8 + f) as usize;
                            if occ & (1u64 << q) != 0 {
                                between.push(q);
                            }
                            f += sf;
                            r += sr;
                        }
                        if between.len() != 1 {
                            continue;
                        }
                        let m = between[0];
                        let (cm, tm) = at[m].expect("an occupied square");
                        if tm == 5 {
                            continue;
                        }
                        let owner = usize::from(cm != c);
                        let def = usize::from(attackers_bb(&pcs, m, cm, occ) & !(1u64 << s) != 0);
                        let hit = usize::from(attackers_bb(&pcs, s, c, occ) != 0);
                        let key = (((ts - 2) * 5 + tm) * 2 + def) * 2 + hit;
                        let (i0, i1) = (kx + (rel(0, c) * 2 + owner) * 60 + key, kx + (rel(1, c) * 2 + owner) * 60 + key);
                        if !keys.contains(&i0) {
                            keys.push(i0);
                            out.push((i0, i1));
                        }
                    }
                }
                // The king against pawns: each enemy pawn it attacks.
                for s in squares_of(zone & pcs[o][0]) {
                    let def = usize::from(attackers_bb(&pcs, s, o, occ) != 0);
                    let rank = if o == 0 { s / 8 } else { 7 - s / 8 };
                    let key = def * 12 + (rank - 1) * 2 + usize::from(queens_on);
                    let (i0, i1) = (kp + rel(0, c) * 24 + key, kp + rel(1, c) * 24 + key);
                    if !keys.contains(&i0) {
                        keys.push(i0);
                        out.push((i0, i1));
                    }
                }
            }
        }
    }
    bounded(out, RELATION_MAX)
}

const TCLASS: [usize; 6] = [0, 1, 1, 2, 3, 4];
const PAIR_KEY: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];

const QUEEN_DIRS: [(i32, i32); 8] = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)];

/// Each colour's pieces by type as bitboards.
fn pieces_bb(list: &[(usize, usize, usize)]) -> [[u64; 6]; 2] {
    let mut pcs = [[0u64; 6]; 2];
    for &(s, c, pt) in list {
        pcs[c][pt] |= 1u64 << s;
    }
    pcs
}

/// The pieces of `colour` attacking square `sq` (from `pcs`, with the blockers `occ`), as their squares: reverse
/// lookups from `sq` (a piece never attacks its own square).
fn attackers_bb(pcs: &[[u64; 6]; 2], sq: usize, colour: usize, occ: u64) -> u64 {
    let by = &pcs[colour];
    (pawn_attacks(1 - colour, 1u64 << sq) & by[0])
        | (KNIGHT_STEPS[sq] & by[1])
        | (KING_STEPS[sq] & by[5])
        | (slide(sq, occ, BISHOP_RAYS) & (by[2] | by[4]))
        | (slide(sq, occ, ROOK_RAYS) & (by[3] | by[4]))
}

/// The same on the board `at`.
fn attackers_on(at: &[Option<(usize, usize)>; 64], sq: usize, colour: usize, occ: u64) -> u64 {
    let mut pcs = [[0u64; 6]; 2];
    for (s, p) in at.iter().enumerate() {
        if let Some((c, pt)) = *p {
            pcs[c][pt] |= 1u64 << s;
        }
    }
    attackers_bb(&pcs, sq, colour, occ)
}

/// The first two occupied squares of `occ` from `sq` along (df, dr), and how many there are.
fn ray_two(occ: u64, sq: usize, df: i32, dr: i32) -> ([usize; 2], usize) {
    let mut found = [0usize; 2];
    let mut n = 0;
    let (mut f, mut r) = ((sq % 8) as i32 + df, (sq / 8) as i32 + dr);
    while (0..8).contains(&f) && (0..8).contains(&r) && n < 2 {
        let s = (r * 8 + f) as usize;
        if occ & (1u64 << s) != 0 {
            found[n] = s;
            n += 1;
        }
        f += df;
        r += dr;
    }
    (found, n)
}

/// The available tactics (src/square_features.h, bit 10), found by trying every quiet move of either side on the
/// board (the engine's prefilters are left out, so the two agree only if those are supersets): a map from (side,
/// kind, mover, landing square) to its keys as a mask; None with more than TAC_GROUPS_MAX of them.
fn available_tactics(
    list: &[(usize, usize, usize)],
    at: &[Option<(usize, usize)>; 64],
    occ: u64,
) -> Option<std::collections::BTreeMap<(usize, usize, usize, usize), u32>> {
    let mut groups = std::collections::BTreeMap::new();
    let king = |c: usize| list.iter().find(|&&(_, pc, pt)| pc == c && pt == 5).map(|&(s, _, _)| s);
    let (Some(k0), Some(k1)) = (king(0), king(1)) else { return Some(groups) };
    let kings = [k0, k1];
    let pcs = pieces_bb(list);
    for c in 0..2 {
        let o = 1 - c;
        if attackers_bb(&pcs, kings[c], o, occ) != 0 {
            continue; // in check
        }
        let ek = kings[o];
        let enemy_np = list.iter().filter(|&&(_, pc, pt)| pc == o && pt != 0).fold(0u64, |b, &(s, _, _)| b | 1u64 << s);
        // An own piece standing alone between the enemy king and an own slider on its line: the line's squares
        // between the king and the slider, by the piece's square.
        let mut dc_line = [None::<u64>; 64];
        for (dirs, kinds) in [(&DIAG, [2usize, 4]), (&ORTH, [3usize, 4])] {
            for &(df, dr) in dirs.iter() {
                let (found, n) = ray_two(occ, ek, df, dr);
                if n < 2 {
                    continue;
                }
                let (a, b) = (at[found[0]].unwrap(), at[found[1]].unwrap());
                if a.0 == c && a.1 != 5 && b.0 == c && kinds.contains(&b.1) {
                    let mut between = 0u64;
                    let (mut f, mut r) = ((ek % 8) as i32 + df, (ek / 8) as i32 + dr);
                    while (r * 8 + f) as usize != found[1] {
                        between |= 1u64 << (r * 8 + f);
                        f += df;
                        r += dr;
                    }
                    dc_line[found[0]] = Some(between);
                }
            }
        }
        for &(f, pc, pt) in list {
            if pc != c || pt == 5 {
                continue;
            }
            let mut dests = Vec::new();
            if pt == 0 {
                let (up, last, start) = if c == 0 { (8i32, 7usize, 1usize) } else { (-8, 0, 6) };
                let one = f as i32 + up;
                if (0..64).contains(&one) && occ & (1u64 << one) == 0 {
                    if one as usize / 8 != last {
                        dests.push(one as usize);
                    }
                    let two = one + up;
                    if f / 8 == start && occ & (1u64 << two) == 0 {
                        dests.push(two as usize);
                    }
                }
            } else {
                dests.extend(squares_of(attacks(c, pt, f, occ) & !occ));
            }
            for to in dests {
                let occ2 = occ ^ (1u64 << f) ^ (1u64 << to);
                let att = attacks(c, pt, to, occ2);
                let hits = att & enemy_np;
                let fork_maybe = hits.count_ones() >= 2;
                let line_maybe = (2..=4).contains(&pt) && hits != 0;
                let dc_maybe = dc_line[f].is_some_and(|between| between & (1u64 << to) == 0);
                if !(fork_maybe || line_maybe || dc_maybe) {
                    continue;
                }
                // The board after the move: the mover from f to `to` (occ2's squares but `to` are as on `at`).
                let mut pcs2 = pcs;
                pcs2[c][pt] ^= (1u64 << f) | (1u64 << to);
                if attackers_bb(&pcs2, kings[c], o, occ2) != 0 {
                    continue; // illegal
                }
                let defended = |s: usize| attackers_bb(&pcs2, s, o, occ2) != 0;
                let piece_at = |s: usize| if s == to { (c, pt) } else { at[s].unwrap() };
                let type_at = |s: usize| piece_at(s).1;
                let enemy_on = attackers_bb(&pcs2, to, o, occ2);
                let own_on = attackers_bb(&pcs2, to, c, occ2);
                let lowest = squares_of(enemy_on).map(|s| TCLASS[type_at(s)]).min();
                let safe = lowest.is_none_or(|l| l >= TCLASS[pt] && own_on != 0);
                let mut add = |kind: usize, mover: usize, mask: u32| {
                    if mask != 0 {
                        *groups.entry((c, kind, mover, to)).or_insert(0u32) |= mask;
                    }
                };
                if safe && fork_maybe {
                    let mut king_hit = false;
                    let mut types = Vec::new();
                    for s in squares_of(hits) {
                        let ts = type_at(s);
                        if ts == 5 {
                            king_hit = true;
                        } else if TCLASS[ts] > TCLASS[pt] || !defended(s) {
                            types.push(ts);
                        }
                    }
                    if types.len() + usize::from(king_hit) >= 2 {
                        let mut mask = 0u32;
                        if king_hit {
                            for &t in &types {
                                mask |= 1 << (t - 1);
                            }
                            add(0, pt, mask);
                        } else {
                            for i in 0..types.len() {
                                for j in i + 1..types.len() {
                                    let (a, b) = (types[i].min(types[j]), types[i].max(types[j]));
                                    mask |= 1 << PAIR_KEY[a - 1][b - 1];
                                }
                            }
                            add(1, pt, mask);
                        }
                    }
                }
                if safe && line_maybe {
                    let dirs: &[(i32, i32)] = match pt {
                        2 => &DIAG,
                        3 => &ORTH,
                        _ => &QUEEN_DIRS,
                    };
                    let (mut kc, mut sk, mut pn) = (0u32, 0u32, 0u32);
                    for &(df, dr) in dirs {
                        let (found, n) = ray_two(occ2, to, df, dr);
                        if n < 2 {
                            continue;
                        }
                        let (fr, bk) = (piece_at(found[0]), piece_at(found[1]));
                        if fr.0 != o || fr.1 == 0 || bk.0 != o || bk.1 == 0 {
                            continue;
                        }
                        let (tf, tb) = (fr.1, bk.1);
                        if tf == 5 {
                            if TCLASS[tb] > TCLASS[pt] || !defended(found[1]) {
                                kc |= 1 << (tb - 1);
                            }
                            continue;
                        }
                        if !(TCLASS[tf] > TCLASS[pt] || !defended(found[0])) {
                            continue;
                        }
                        let key = (tf - 1) * 5 + (tb - 1);
                        if tb == 5 || TCLASS[tb] > TCLASS[tf] {
                            pn |= 1 << key;
                        } else if TCLASS[tb] > TCLASS[pt] || !defended(found[1]) {
                            sk |= 1 << key;
                        }
                    }
                    add(2, pt - 2, kc);
                    add(3, pt - 2, sk);
                    add(4, pt - 2, pn);
                }
                if dc_maybe && !(KING_STEPS[ek] & (1u64 << to) != 0 && own_on == 0) {
                    let mut mask = 0u32;
                    if att & (1u64 << ek) != 0 {
                        mask = 1;
                    } else {
                        for s in squares_of(att & enemy_np & !(1u64 << ek)) {
                            let ts = type_at(s);
                            if TCLASS[ts] > TCLASS[pt] || !defended(s) {
                                mask |= 1 << ts;
                            }
                        }
                    }
                    add(5, pt, mask);
                }
            }
        }
    }
    if groups.len() > TAC_GROUPS_MAX { None } else { Some(groups) }
}

// relr-cells (test 220; research): family R's inputs by cell, one piece type relating to another, as
// src/square_features.h's relation_cell() numbers them (the engine's map and this one compared input by input:
// --print-cells against the engine's cellmap). The pawn contacts (bit 8): 168 the enemy king against a pawn no own
// pawn defends, held by an own piece; 169 not; 170 the loose pawn. Two or more en prise (bit 9): 171 the flag,
// 172-183 the three-way relation by the piece's lowest attacker (P N B R Q K) x 2 + one enemy piece on both.
// The available tactics (bit 10): 184-188 checking forks and 189-193 quiet forks by P N B R Q, 194-196 checking
// skewers, 197-199 skewers and 200-202 pins by B R Q, 203-207 discovered checks by P N B R Q. The passers' geometry
// (bit 11): 208 the race, 209 the kings' distances, 210 a rook behind, 211 the 7th. Trapped pieces (bit 12) by type
// (N B R Q): en prise 212-215, not en prise with every move unsafe 216-219, with no move at all 220-223. King attack
// geometry (bit 13): 224 the queen near the king, 225 x-rays onto it through the king's piece (a pin), 226 through
// the slider's own (a discovery), 227 the king against an undefended pawn, 228 a defended one.
pub const RELATION_CELLS: usize = 229;

/// The cell of family R's input `i` (an offset in its block for `bits`), None without c (no cells).
pub fn relation_cell(i: usize, bits: u32) -> Option<usize> {
    if bits & REL_CENTRED_BIT == 0 {
        return None;
    }
    let attacker = |line: usize| match line {
        0..=1 => 0,
        2..=9 => 1,
        10..=13 => 2,
        14..=17 => 3,
        18..=25 => 4,
        _ => 5,
    };
    let place = |t: usize| if t < 48 { 0 } else if t < REL_TARGETS { 1 + (t - 48) / 64 } else { 5 };
    let direct = |j: usize, first: usize| first + attacker(j % REL_CLASSES) * 5 + place(j / REL_CLASSES % REL_TARGETS);
    let mut base = 0;
    if bits & REL_THREATS != 0 {
        if i < base + REL_CENTRED {
            return Some(direct(i - base, 0));
        }
        base += REL_CENTRED;
    }
    if bits & REL_SUPPORT != 0 {
        if i < base + REL_CENTRED {
            return Some(direct(i - base, 30));
        }
        base += REL_CENTRED;
    }
    let pawn_cell = |mut j: usize| {
        if bits & REL_PAWNS_BIT != 0 {
            if j < REL_PAWN_KING {
                return Some(168 + j % 2);
            }
            if j < REL_PAWNS {
                return Some(170);
            }
            j -= REL_PAWNS;
        }
        if bits & REL_ENPRISE_BIT != 0 {
            if j < REL_ENPRISE_FLAG {
                return Some(171);
            }
            if j < REL_ENPRISE {
                let k = j - REL_ENPRISE_FLAG;
                return Some(172 + k / 10 % 6 * 2 + k % 2);
            }
            j -= REL_ENPRISE;
        }
        if bits & REL_TACTICS_BIT != 0 {
            if j < REL_TACTICS {
                let kind = (0..6).rfind(|&k| j >= TAC_OFFSET[k]).unwrap();
                let k = j - TAC_OFFSET[kind];
                return Some(TAC_CELL[kind] + k / (64 * TAC_KEYS[kind]) % TAC_MOVERS[kind]);
            }
            j -= REL_TACTICS;
        }
        if bits & REL_GEOMETRY_BIT != 0 {
            if j < REL_GEOMETRY {
                return Some(if j < REL_GRACE {
                    208
                } else if j < REL_GRACE + REL_GKINGS {
                    209
                } else if j < REL_GRACE + REL_GKINGS + REL_GROOK {
                    210
                } else {
                    211
                });
            }
            j -= REL_GEOMETRY;
        }
        if bits & REL_TRAPPED_BIT != 0 {
            if j < REL_TRAPPED_ENPRISE {
                return Some(212 + j / (64 * 6) % 4);
            }
            if j < REL_TRAPPED {
                let k = j - REL_TRAPPED_ENPRISE;
                return Some(216 + k % 2 * 4 + k / (64 * 2) % 4);
            }
            j -= REL_TRAPPED;
        }
        if bits & REL_KING_BIT == 0 || j >= REL_KING_GEOMETRY {
            return None;
        }
        if j < REL_KQUEEN {
            return Some(224);
        }
        if j < REL_KQUEEN + REL_KXRAY {
            return Some(225 + (j - REL_KQUEEN) / 60 % 2);
        }
        Some(227 + (j - REL_KQUEEN - REL_KXRAY) / 12 % 2)
    };
    if bits & REL_EXTRAS_BIT == 0 {
        return pawn_cell(i - base);
    }
    for k in 0..2 {
        // x-ray threats, then x-ray support
        if i < base + REL_XRAY {
            let j = i - base;
            let (between, line, target) = (j % 2, j / 2 % 16, j / 32 % 368);
            let slider = if line < 4 { 0 } else if line < 8 { 1 } else { 2 };
            return Some(60 + k * 36 + (slider * 6 + place(target)) * 2 + between);
        }
        base += REL_XRAY;
    }
    if i < base + REL_PASSER_PRESSURE {
        let j = i - base;
        return Some(132 + attacker(j / 2 % REL_CLASSES) * 2 + j % 2);
    }
    base += REL_PASSER_PRESSURE;
    if i < base + REL_PASSER_BLOCK {
        let j = i - base;
        return Some(144 + (j / 2 % 6) * 2 + j % 2);
    }
    base += REL_PASSER_BLOCK;
    if i < base + REL_KING_AREA {
        let j = i - base;
        return Some(156 + attacker(j / 2 % REL_CLASSES) * 2 + j % 2);
    }
    pawn_cell(i - base - REL_KING_AREA)
}

/// Cell dropout (test 220, training only; the author, 11-19: "Yes to the cell dropout training"): with probability
/// `fraction` a position draws a rate uniformly from [0, 1) and drops each of its family R cells at that rate, every
/// input of a dropped cell in both views; otherwise it keeps them all. The net so meets every subset of the cells,
/// from all to none, and a cell's absence is nothing new to it: masking one in the trained net then measures what
/// it adds, not how far the rest of the net leans on it (test 220's first run on t203-tcx: every cell masked cost
/// 51 times the relations' worth against a net trained without them). Each loader thread draws from its own
/// xorshift stream.
/// Family R's cells left out entirely (test 220's iterations, the author, 11-20: "shouldn't we do a few retrains and
/// re-rank iterations?"): every relation of an excluded cell, both views, as the engine's RelationDrop leaves it out
/// of relations()' lists.
pub fn cell_exclude(rel: &mut Vec<(usize, usize)>, bits: u32, exclude: &[bool; RELATION_CELLS]) {
    rel.retain(|&(stm, _)| relation_cell(stm, bits).map_or(true, |c| !exclude[c]));
}

pub fn cell_dropout(rel: &mut Vec<(usize, usize)>, bits: u32, fraction: f32) {
    use std::sync::atomic::{AtomicU64, Ordering};
    thread_local! {
        static STATE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    static THREADS: AtomicU64 = AtomicU64::new(0);
    let uniform = || {
        STATE.with(|s| {
            let mut x = s.get();
            if x == 0 {
                x = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(THREADS.fetch_add(1, Ordering::Relaxed) + 1) | 1;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.set(x);
            (x >> 11) as f64 / (1u64 << 53) as f64
        })
    };
    if uniform() >= f64::from(fraction) {
        return;
    }
    let rate = uniform();
    let mut state = [0u8; RELATION_CELLS];  // 0 undecided, 1 kept, 2 dropped
    rel.retain(|&(stm, ntm)| {
        let Some(c) = relation_cell(stm, bits) else { return true };
        debug_assert_eq!(relation_cell(ntm, bits), Some(c), "a relation's cell is the same in both views");
        if state[c] == 0 {
            state[c] = if uniform() < rate { 2 } else { 1 };
        }
        state[c] == 1
    });
}

// Family A, attack states (test 204): src/square_features.h's definitions and numbering, on bullet's boards. The
// trainer's --attack-states takes letters: i the incoming states, o the outgoing roles (the second feature word's
// bits 6 and 7).
pub const ATTACK_INCOMING_BIT: u32 = 64;
pub const ATTACK_OUTGOING_BIT: u32 = 128;
pub const ATTACK_STATES: usize = 64;
pub const ATTACK_ROLES: usize = 8;
pub const ATTACK_INCOMING: usize = 2 * REL_TARGETS * ATTACK_STATES;
pub const ATTACK_OUTGOING: usize = 2 * 368 * ATTACK_ROLES;
pub const ATTACK_STATE_MAX: usize = 64;
/// The training-only factoriser (the author, 11-14, test 204): each state's weights shared over the squares,
/// (relative colour x 5 + type) x 64 + state for the incoming states, then (relative colour x 6 + type) x 8 + role.
pub const ATTACK_FACTOR_INCOMING: usize = 2 * 5 * ATTACK_STATES;
pub const ATTACK_FACTOR_OUTGOING: usize = 2 * 6 * ATTACK_ROLES;

/// The --attack-states letters as the second feature word's bits (None for a letter it doesn't know).
pub fn attack_bits(letters: &str) -> Option<u32> {
    let mut bits = 0;
    for ch in letters.chars() {
        bits |= match ch {
            'i' => ATTACK_INCOMING_BIT,
            'o' => ATTACK_OUTGOING_BIT,
            _ => return None,
        };
    }
    Some(bits)
}

pub fn attack_size(bits: u32) -> usize {
    (if bits & ATTACK_INCOMING_BIT != 0 { ATTACK_INCOMING } else { 0 })
        + (if bits & ATTACK_OUTGOING_BIT != 0 { ATTACK_OUTGOING } else { 0 })
}

pub fn attack_factor_size(bits: u32) -> usize {
    (if bits & ATTACK_INCOMING_BIT != 0 { ATTACK_FACTOR_INCOMING } else { 0 })
        + (if bits & ATTACK_OUTGOING_BIT != 0 { ATTACK_FACTOR_OUTGOING } else { 0 })
}

/// The factoriser input shared by family A's input `j` (an offset into its block).
pub fn attack_factor(bits: u32, j: usize) -> usize {
    let type_of = |target: usize| if target < 48 { 0 } else if target < REL_TARGETS { 1 + (target - 48) / 64 } else { 5 };
    if bits & ATTACK_INCOMING_BIT != 0 && j < ATTACK_INCOMING {
        let (rel, target, state) = (j / (REL_TARGETS * ATTACK_STATES), j / ATTACK_STATES % REL_TARGETS, j % ATTACK_STATES);
        return (rel * 5 + type_of(target)) * ATTACK_STATES + state;
    }
    let j = j - if bits & ATTACK_INCOMING_BIT != 0 { ATTACK_INCOMING } else { 0 };
    let first = if bits & ATTACK_INCOMING_BIT != 0 { ATTACK_FACTOR_INCOMING } else { 0 };
    let (rel, target, role) = (j / (368 * ATTACK_ROLES), j / ATTACK_ROLES % 368, j % ATTACK_ROLES);
    first + (rel * 6 + type_of(target)) * ATTACK_ROLES + role
}

/// Family A's (stm, ntm) offsets into its block for `bits` (the second feature word's).
pub fn attack_states(pos: &ChessBoard, flips: [usize; 2], bits: u32) -> Vec<(usize, usize)> {
    const CLASS: [usize; 6] = [1, 2, 2, 3, 4, 5];
    let (list, at, occ) = pieces(pos);
    let vs = |v: usize, s: usize| view_sq(v, flips[v], s);
    let rel = |v: usize, c: usize| usize::from(c != v);
    // The pieces of colour c attacking square s: (how many, the lowest class among them, 0 for none).
    let attackers = |c: usize, s: usize| -> (usize, usize) {
        let mut count = 0;
        let mut lowest = 0;
        for &(a, ca, ta) in &list {
            if ca == c && attacks(ca, ta, a, occ) & (1u64 << s) != 0 {
                count += 1;
                if lowest == 0 || CLASS[ta] < lowest {
                    lowest = CLASS[ta];
                }
            }
        }
        (count, lowest)
    };
    // Each colour's pieces pinned to its king: an enemy slider's line to the king through it alone.
    let mut pinned = [0u64; 2];
    for &(k, ck, kt) in &list {
        if kt != 5 {
            continue;
        }
        for &(df, dr) in &KING {
            let diagonal = df != 0 && dr != 0;
            let (mut x, mut y) = ((k % 8) as i32 + df, (k / 8) as i32 + dr);
            let mut first = None;
            while (0..8).contains(&x) && (0..8).contains(&y) {
                let t = (y * 8 + x) as usize;
                x += df;
                y += dr;
                let Some((ct, tt)) = at[t] else { continue };
                match first {
                    None if ct == ck => first = Some(t),
                    None => break,
                    Some(m) => {
                        if ct != ck && (tt == 4 || (tt == 2 && diagonal) || (tt == 3 && !diagonal)) {
                            pinned[ck] |= 1u64 << m;
                        }
                        break;
                    }
                }
            }
        }
    }
    let outgoing = if bits & ATTACK_INCOMING_BIT != 0 { ATTACK_INCOMING } else { 0 };
    let mut out = Vec::new();
    for &(s, c, pt) in &list {
        if bits & ATTACK_INCOMING_BIT != 0 && pt != 5 {
            let (count, low) = attackers(1 - c, s);
            let defenders = attackers(c, s).0.min(2);
            let pin = usize::from(pinned[c] & (1u64 << s) != 0);
            let state = if count == 0 {
                if pin == 1 { Some(1 + defenders) } else if defenders == 0 { Some(0) } else { None }
            } else {
                Some(4 + (((low - 1) * 2 + usize::from(count >= 2)) * 3 + defenders) * 2 + pin)
            };
            if let Some(state) = state {
                let index = |v: usize| (rel(v, c) * REL_TARGETS + target_index(pt, vs(v, s))) * ATTACK_STATES + state;
                out.push((index(0), index(1)));
            }
        }
        if bits & ATTACK_OUTGOING_BIT != 0 {
            let (mut targets, mut duties) = (0, 0);
            for t in squares_of(attacks(c, pt, s, occ) & occ) {
                let (ct, tt) = at[t].expect("an occupied square");
                if tt == 5 {
                    continue;
                }
                if ct != c {
                    if CLASS[tt] > CLASS[pt] || attackers(ct, t).0 == 0 {
                        targets += 1;
                    }
                } else if attackers(1 - c, t).0 > 0 && attackers(c, t).0 == 1 {
                    duties += 1;
                }
            }
            let role = targets.min(2) * 3 + duties.min(2);
            if role > 0 {
                let index = |v: usize| {
                    let b = vs(v, s);
                    let target = if pt == 5 { REL_TARGETS + b } else { target_index(pt, b) };
                    outgoing + (rel(v, c) * 368 + target) * ATTACK_ROLES + role - 1
                };
                out.push((index(0), index(1)));
            }
        }
    }
    bounded(out, ATTACK_STATE_MAX)
}
