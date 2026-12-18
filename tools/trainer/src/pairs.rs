// Pair features (ROADMAP, Try 5, the shared framework), the trainer's side
// of src/pair_features.h: knight pairs (group E), two same-colour knights a
// knight's move apart, one feature per colour and unordered square pair,
// numbered as the engine numbers them (by lower square, then higher, from
// a1).

use bullet_lib::game::formats::bulletformat::ChessBoard;

pub const KNIGHT_PAIRS: usize = 168;
pub const KNIGHT_FEATURES: usize = 2 * KNIGHT_PAIRS;
// Active pairs a position at most, as the engine bounds them.
pub const MAX_ACTIVE: usize = 64;

fn knight_attacks(sq: usize) -> u64 {
    let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
    let mut b = 0u64;
    for (df, dr) in [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)] {
        let (nf, nr) = (f + df, r + dr);
        if (0..8).contains(&nf) && (0..8).contains(&nr) {
            b |= 1u64 << (nr * 8 + nf);
        }
    }
    b
}

/// pair_index()[a][b]: the index of the unordered pair {a, b}, or -1.
pub fn pair_index() -> &'static [[i16; 64]; 64] {
    static TABLE: std::sync::OnceLock<[[i16; 64]; 64]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[-1i16; 64]; 64];
        let mut n = 0;
        for a in 0..64 {
            let mut m = knight_attacks(a);
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                if b > a {
                    t[a][b] = n;
                    t[b][a] = n;
                    n += 1;
                }
            }
        }
        assert_eq!(n as usize, KNIGHT_PAIRS);
        t
    })
}

/// Calls f(colour, a, b) for every knight pair of a board seen from the
/// side to move (colour 0 the side to move, squares in its view).
pub fn knight_pairs(pos: &ChessBoard, mut f: impl FnMut(usize, usize, usize)) {
    let mut knights = [0u64; 2];
    for (piece, square) in pos.into_iter() {
        if piece & 7 == 1 {
            knights[usize::from(piece & 8 != 0)] |= 1u64 << square;
        }
    }
    for (c, &own) in knights.iter().enumerate() {
        let mut b = own;
        while b != 0 {
            let a = b.trailing_zeros() as usize;
            b &= b - 1;
            let mut m = knight_attacks(a) & own & b;  // partners above a
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                f(c, a, s);
            }
        }
    }
}

// Slider pairs (group B) and slider x pawn (group C), as src/pair_features.h
// defines them. A family with more than FAMILY_MAX pairs in a position
// contributes none (the engine's rule).
pub const ORTHO_PAIRS: usize = 448;
pub const DIAG_PAIRS: usize = 280;
pub const SLIDER_FEATURES: usize = 16 * (ORTHO_PAIRS + DIAG_PAIRS);
pub const FILE_PAIRS: usize = 336;
pub const SLIDER_PAWN_FEATURES: usize = 8 * FILE_PAIRS;
pub const FAMILY_MAX: usize = 64;

struct LineTables {
    ortho: [[i16; 64]; 64],
    diag: [[i16; 64]; 64],
    file: [[i16; 64]; 64],
}

fn line_tables() -> &'static LineTables {
    static TABLES: std::sync::OnceLock<LineTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let number = |test: &dyn Fn(usize, usize) -> bool| {
            let mut t = [[-1i16; 64]; 64];
            let mut n = 0;
            for a in 0..64 {
                for b in a + 1..64 {
                    if test(a, b) {
                        t[a][b] = n;
                        t[b][a] = n;
                        n += 1;
                    }
                }
            }
            t
        };
        let (f, r) = (|s: usize| (s % 8) as i32, |s: usize| (s / 8) as i32);
        let ortho = number(&|a, b| f(a) == f(b) || r(a) == r(b));
        let diag = number(&|a, b| (f(a) - f(b)).abs() == (r(a) - r(b)).abs());
        let mut file = [[-1i16; 64]; 64];
        let mut n = 0;
        for s in 0..64 {
            for p in 0..64 {
                if p != s && f(p) == f(s) && (1..=6).contains(&r(p)) {
                    file[s][p] = n;
                    n += 1;
                }
            }
        }
        assert_eq!(n as usize, FILE_PAIRS);
        LineTables { ortho, diag, file }
    })
}

/// The squares strictly between two squares on a line (empty if not on one).
pub fn between(a: usize, b: usize) -> u64 {
    let (fa, ra, fb, rb) = ((a % 8) as i32, (a / 8) as i32, (b % 8) as i32, (b / 8) as i32);
    let (df, dr) = (fb - fa, rb - ra);
    if !(df == 0 || dr == 0 || df.abs() == dr.abs()) || a == b {
        return 0;
    }
    let (sf, sr) = (df.signum(), dr.signum());
    let mut out = 0u64;
    let (mut f, mut r) = (fa + sf, ra + sr);
    while (f, r) != (fb, rb) {
        out |= 1u64 << (r * 8 + f);
        f += sf;
        r += sr;
    }
    out
}

/// Slider pairs of a board seen from the side to move: (stm, ntm) offsets
/// into the slider-pair block, with each view's squares mirrored by its flip;
/// with `connected`, only pairs with nothing between them (group D).
pub fn slider_pairs(pos: &ChessBoard, stm_flip: usize, ntm_flip: usize, connected: bool) -> Vec<(usize, usize)> {
    let mut occ = 0u64;
    for (_, square) in pos.into_iter() {
        occ |= 1u64 << square;
    }
    let t = line_tables();
    // (square, colour (0 the side to move), queen, moves orthogonally, diagonally)
    let mut s = Vec::new();
    for (piece, square) in pos.into_iter() {
        let pt = piece & 7;
        if (2..=4).contains(&pt) {
            s.push((square as usize, usize::from(piece & 8 != 0), usize::from(pt == 4), pt != 2, pt != 3));
        }
    }
    let feature = |a: (usize, usize, usize, bool, bool), b: (usize, usize, usize, bool, bool), view: usize, flip: usize| {
        let sq = |x: usize| if view == 0 { x ^ flip } else { x ^ 56 ^ flip };
        let (mut lo, mut hi) = ((sq(a.0), a.1 ^ view, a.2), (sq(b.0), b.1 ^ view, b.2));
        if lo.0 > hi.0 {
            std::mem::swap(&mut lo, &mut hi);
        }
        let kind = (lo.1 * 2 + hi.1) * 4 + lo.2 * 2 + hi.2;
        let (o, d) = (t.ortho[lo.0][hi.0], t.diag[lo.0][hi.0]);
        if o >= 0 && a.3 && b.3 {
            Some(kind * ORTHO_PAIRS + o as usize)
        } else if d >= 0 && a.4 && b.4 {
            Some(16 * ORTHO_PAIRS + kind * DIAG_PAIRS + d as usize)
        } else {
            None
        }
    };
    let mut out = Vec::new();
    for i in 0..s.len() {
        for j in i + 1..s.len() {
            if connected && between(s[i].0, s[j].0) & occ != 0 {
                continue;
            }
            if let (Some(x), Some(y)) = (feature(s[i], s[j], 0, stm_flip), feature(s[i], s[j], 1, ntm_flip)) {
                out.push((x, y));
            }
        }
    }
    if out.len() > FAMILY_MAX { Vec::new() } else { out }
}

/// Slider x pawn of a board seen from the side to move: (stm, ntm) offsets
/// into its block.
pub fn slider_pawn(pos: &ChessBoard, stm_flip: usize, ntm_flip: usize) -> Vec<(usize, usize)> {
    let t = line_tables();
    let (mut sliders, mut pawns) = (Vec::new(), Vec::new());
    for (piece, square) in pos.into_iter() {
        let (pt, c, sq) = (piece & 7, usize::from(piece & 8 != 0), square as usize);
        if pt == 0 {
            pawns.push((sq, c));
        } else if pt == 3 || pt == 4 {
            sliders.push((sq, c, usize::from(pt == 4)));
        }
    }
    let mut out = Vec::new();
    for &(s, c, queen) in &sliders {
        for &(p, pc) in &pawns {
            if p % 8 != s % 8 {
                continue;
            }
            let one = |view: usize, flip: usize| {
                let sq = |x: usize| if view == 0 { x ^ flip } else { x ^ 56 ^ flip };
                (((c ^ view) * 2 + queen) * 2 + (pc ^ view)) * FILE_PAIRS + t.file[sq(s)][sq(p)] as usize
            };
            out.push((one(0, stm_flip), one(1, ntm_flip)));
        }
    }
    if out.len() > FAMILY_MAX { Vec::new() } else { out }
}

/// Line control (src/pair_features.h, group L): files, ranks and the 22
/// diagonals of length 3 or more, presence encoded for each side.
pub const LINE_FEATURES: usize = 336;
// A view's line-control inputs at most: 8 files, 8 ranks, 22 diagonals.
pub const LINE_MAX: usize = 38;

// Line control's tables, built at compile time: each square's diagonals of length 3 or more (bits of the numbering),
// and each diagonal as seen from a view whose board is flipped (Black's, here the side not to move's) and mirrored or
// not: [flipped][mirrored][White's diagonal] -> the view's.
const fn diagonal_of(a: i32, b: i32) -> (i32, i32) {
    (if 2 <= a && a <= 12 { a - 2 } else { -1 }, if 2 <= b && b <= 12 { 11 + b - 2 } else { -1 })
}
const SQUARE_DIAGONALS: [u32; 64] = {
    let mut t = [0u32; 64];
    let mut s = 0;
    while s < 64 {
        let (f, r) = ((s % 8) as i32, (s / 8) as i32);
        let (a, b) = diagonal_of(f - r + 7, f + r);
        if a >= 0 {
            t[s] |= 1 << a;
        }
        if b >= 0 {
            t[s] |= 1 << b;
        }
        s += 1;
    }
    t
};
const VIEW_DIAGONALS: [[[u8; 22]; 2]; 2] = {
    // A diagonal maps onto a diagonal: a flip or a mirror swaps the two families, both together keep them, so each
    // square's diagonals land on its mapped square's of the right family.
    let mut t = [[[0u8; 22]; 2]; 2];
    let mut flipped = 0;
    while flipped < 2 {
        let mut mirrored = 0;
        while mirrored < 2 {
            let swap = (flipped ^ mirrored) == 1;
            let mut s = 0;
            while s < 64 {
                let v = s ^ (flipped * 56) ^ (mirrored * 7);
                let mut from = SQUARE_DIAGONALS[s];
                while from != 0 {
                    let a = from.trailing_zeros();
                    let mut to = SQUARE_DIAGONALS[v];
                    while to != 0 {
                        let d = to.trailing_zeros();
                        if (d >= 11) == ((a >= 11) != swap) {
                            t[flipped][mirrored][a as usize] = d as u8;
                        }
                        to &= to - 1;
                    }
                    from &= from - 1;
                }
                s += 1;
            }
            mirrored += 1;
        }
        flipped += 1;
    }
    t
};

/// A view's line-control inputs, ascending, from each side's files with pawns and with majors, ranks with majors and
/// diagonals with bishops or queens ([0] the view's side), the diagonals with a pawn, in White's (here the board's)
/// numbering; `file_of` and `rank_of` map the view's line to the board's, `diagonals` the board's diagonal to the view's.
fn view_lines(
    pawns: [u8; 2],
    majors: [u8; 2],
    rank_majors: [u8; 2],
    diags: [u32; 2],
    diag_pawns: u32,
    file_of: impl Fn(usize) -> usize,
    rank_of: impl Fn(usize) -> usize,
    diagonals: &[u8; 22],
    out: &mut [usize; LINE_MAX],
) -> usize {
    let two = |own: u32, theirs: u32, i: usize| ((own >> i & 1) << 1 | (theirs >> i & 1)) as usize;
    let mut n = 0;
    for x in 0..8 {
        let f = file_of(x);
        let ps = two(pawns[0].into(), pawns[1].into(), f);
        let ms = two(majors[0].into(), majors[1].into(), f);
        if ms != 0 || ps == 0 {
            out[n] = x * 16 + ps * 4 + ms;
            n += 1;
        }
    }
    for y in 0..8 {
        let ms = two(rank_majors[0].into(), rank_majors[1].into(), rank_of(y));
        if ms != 0 {
            out[n] = 128 + y * 4 + ms;
            n += 1;
        }
    }
    // The view's diagonals in its own order: each board diagonal placed at its view number first.
    let mut slot = [usize::MAX; 22];
    for a in 0..22 {
        let ds = two(diags[0], diags[1], a);
        if ds != 0 {
            let d = usize::from(diagonals[a]);
            slot[d] = 160 + d * 8 + ds * 2 + usize::from(diag_pawns >> a & 1 == 0);
        }
    }
    for v in slot {
        if v != usize::MAX {
            out[n] = v;
            n += 1;
        }
    }
    n
}

/// Line control's inputs, (stm, ntm) pairs, each view's ascending (the two views have the same number: a line counts
/// in both or neither), from folded bitboards and the tables above, with no allocation (11-01: the loader was the
/// bound, 0.54M positions a second with the GPU 40% busy).
pub fn line_control_each(pos: &ChessBoard, stm_flip: usize, ntm_flip: usize, mut f: impl FnMut(usize, usize)) {
    let (mut pawns, mut majors, mut diags) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    for (piece, square) in pos.into_iter() {
        let (pt, c, b) = (piece & 7, usize::from(piece & 8 != 0), 1u64 << square);
        match pt {
            0 => pawns[c] |= b,
            2 => diags[c] |= b,
            3 => majors[c] |= b,
            4 => {
                majors[c] |= b;
                diags[c] |= b;
            }
            _ => {}
        }
    }
    let files = |mut b: u64| {
        b |= b >> 32;
        b |= b >> 16;
        b |= b >> 8;
        b as u8
    };
    let ranks = |mut b: u64| {
        b = (b | b >> 4) & 0x0F0F_0F0F_0F0F_0F0F;
        b = (b | b >> 2) & 0x0303_0303_0303_0303;
        b = (b | b >> 1) & 0x0101_0101_0101_0101;
        (b.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
    };
    let on_diagonals = |mut b: u64| {
        let mut m = 0u32;
        while b != 0 {
            m |= SQUARE_DIAGONALS[b.trailing_zeros() as usize];
            b &= b - 1;
        }
        m
    };
    let (fp, fm, rm, dg) = (pawns.map(files), majors.map(files), majors.map(ranks), diags.map(on_diagonals));
    let dp = on_diagonals(pawns[0] | pawns[1]);
    let (mut stm, mut ntm) = ([0usize; LINE_MAX], [0usize; LINE_MAX]);
    let mirrored = |flip: usize| usize::from(flip != 0);
    let n = view_lines(fp, fm, rm, dg, dp, |x| x ^ stm_flip, |y| y, &VIEW_DIAGONALS[0][mirrored(stm_flip)], &mut stm);
    let swap = |x: [u8; 2]| [x[1], x[0]];
    let m = view_lines(
        swap(fp),
        swap(fm),
        swap(rm),
        [dg[1], dg[0]],
        dp,
        |x| x ^ ntm_flip,
        |y| 7 - y,
        &VIEW_DIAGONALS[1][mirrored(ntm_flip)],
        &mut ntm,
    );
    debug_assert_eq!(n, m);
    for i in 0..n {
        f(stm[i], ntm[i]);
    }
}

/// (stm, ntm) pairs of line-control inputs, as line_control_each() gives them.
pub fn line_control(pos: &ChessBoard, stm_flip: usize, ntm_flip: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(LINE_MAX);
    line_control_each(pos, stm_flip, ntm_flip, |s, n| v.push((s, n)));
    v
}

/// Prints a position's line-control inputs, both views, each sorted, as the engine's nnueinputs prints them for line
/// control's slice (--line-slice).
pub fn print_lines(fen: &str, mirrored: bool) {
    let board = crate::kingstate::parse(&format!("{fen} | 0 | 0.5")).expect("bad FEN");
    let [stm_flip, ntm_flip] = crate::sideblock::flips(&board, mirrored);
    let (mut stm, mut ntm): (Vec<usize>, Vec<usize>) = line_control(&board, stm_flip, ntm_flip).into_iter().unzip();
    stm.sort_unstable();
    ntm.sort_unstable();
    let join = |v: &[usize]| v.iter().map(|x| format!(" {x}")).collect::<String>();
    println!("lines stm{}\nlines ntm{}", join(&stm), join(&ntm));
}
