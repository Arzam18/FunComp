// The material network (ROADMAP, Expressive small layers, idea 2b; the author, 2026-10-26: "a second, small, flat
// network that's material only... the large net is freed up to learn other things"; --material L1,L2). Each side's
// piece counts as one-hot inputs, a small net g over them (INPUTS -> L1 -> L2 -> 1, SCReLU between), and
//   M = g(us, them) - g(them, us), the last layer's bias counted once,
// added to the main network's output before the sigmoid. With the sides swapped M changes sign but for that bias,
// so it is material's value alone (the side to move's edge stays the main net's); the engine computes it once for
// each material combination (src/nnue.cpp, material()).
//
// A view's inputs: its own side's block of SIDE, the other side's, then one flag. A side's block: pawns 0-8, knights
// 0-2 and 3 or more, bishops likewise, rooks likewise, queens 0-1 and 2 or more. The flag: opposite-coloured
// bishops (each side exactly one, on squares of different colours). Bishops by count, not by square colour: a
// colour's own value would be its placement's (which bishop is the fianchettoed one), and the main net sees that;
// the bishop pair is a count of 2.
//
// The sides go to the network as a set of bullet's side inputs (sides.rs): the side to move's view, then the
// other's.

use bullet_lib::{
    game::formats::bulletformat::ChessBoard,
    nn::{ModelBuilder, ModelNode, Shape},
};

// The last count of each piece type (pawn, knight, bishop, rook, queen): it stands for that many or more.
const CAPS: [usize; 5] = [8, 3, 3, 3, 2];
const OFFSETS: [usize; 5] = [0, 9, 13, 17, 21];
pub const SIDE: usize = 24;
pub const OPPOSITE_BISHOPS: usize = 2 * SIDE;
pub const INPUTS: usize = 2 * SIDE + 1;
pub const ACTIVE: usize = 11;

// Each side's counts (the side to move's first, as bullet's board holds them) and the opposite-bishops flag.
pub fn counts(pos: &ChessBoard) -> ([[usize; 5]; 2], bool) {
    let mut n = [[0usize; 5]; 2];
    let mut colour = [0usize; 2]; // the square colour of a side's last bishop
    for (piece, square) in pos.into_iter() {
        let (c, pt, sq) = (usize::from(piece & 8 != 0), usize::from(piece & 7), usize::from(square));
        if pt < 5 {
            n[c][pt] += 1;
        }
        if pt == 2 {
            colour[c] = (sq % 8 + sq / 8) % 2;
        }
    }
    (n, n[0][2] == 1 && n[1][2] == 1 && colour[0] != colour[1])
}

// One view's active inputs, `us` the side whose view it is (0 the side to move), in a fixed order.
pub fn features(n: &[[usize; 5]; 2], opposite_bishops: bool, us: usize, out: &mut [usize; ACTIVE]) -> usize {
    let mut k = 0;
    for (block, side) in [us, 1 - us].into_iter().enumerate() {
        for t in 0..5 {
            out[k] = block * SIDE + OFFSETS[t] + n[side][t].min(CAPS[t]);
            k += 1;
        }
    }
    if opposite_bishops {
        out[k] = OPPOSITE_BISHOPS;
        k += 1;
    }
    k
}

/// Material counts as first-layer inputs (feature set bit 29; src/nnue.h MATERIAL_COUNT_INPUTS): each side's
/// counts as thermometers (pawns at least 1 to 8, knights, bishops and rooks at least 1 to 3, queens at least 1 to
/// 2: the caps above), the view's side first, then the opposite-bishops flag. A linear map of the one-hot counts
/// (the same knowledge), but a capture changes one input a view, not two.
pub const COUNT_OFFSETS: [usize; 5] = [0, 8, 11, 14, 17];
pub const COUNT_SIDE: usize = 19;
pub const COUNT_INPUTS: usize = 2 * COUNT_SIDE + 1;

/// Both views' count inputs: f(stm, ntm) for each one, the same count seen from the side to move (its own
/// counts in the first block) and from the other side (in the second).
pub fn count_features(pos: &ChessBoard, mut f: impl FnMut(usize, usize)) {
    let (n, ob) = counts(pos);
    for (block, side) in [0usize, 1].into_iter().enumerate() {
        let other = 1 - block;
        for t in 0..5 {
            for j in 0..n[side][t].min(CAPS[t]) {
                // the stm view sees side `side` in block `block`; the ntm view sees it in the other block
                f(block * COUNT_SIDE + COUNT_OFFSETS[t] + j, other * COUNT_SIDE + COUNT_OFFSETS[t] + j);
            }
        }
    }
    if ob {
        f(2 * COUNT_SIDE, 2 * COUNT_SIDE);
    }
}

/// A position's side inputs, both views together (sides.rs).
pub fn side_features(pos: &ChessBoard, mut f: impl FnMut(usize, usize)) {
    let (n, ob) = counts(pos);
    let (mut stm, mut ntm) = ([0usize; ACTIVE], [0usize; ACTIVE]);
    let k = features(&n, ob, 0, &mut stm);
    features(&n, ob, 1, &mut ntm);
    for i in 0..k {
        f(stm[i], ntm[i]);
    }
}

// The material network's weights: three affines, "m0" (INPUTS -> l1), "m1" (l1 -> l2), "m2" (l2 -> 1).
pub const WEIGHTS: [&str; 6] = ["m0w", "m0b", "m1w", "m1b", "m2w", "m2b"];

/// M for the side to move, from side-input set `set`; `frozen`: no gradient reaches its weights (--material-from).
pub fn output(builder: &ModelBuilder, l1: usize, l2: usize, frozen: bool, set: usize) -> ModelNode<'_> {
    let (us, them) = crate::sides::names(set);
    let us = builder.new_sparse_input(us, Shape::new(INPUTS, 1), ACTIVE);
    let them = builder.new_sparse_input(them, Shape::new(INPUTS, 1), ACTIVE);
    let mut layers = [builder.new_affine("m0", INPUTS, l1), builder.new_affine("m1", l1, l2), builder.new_affine("m2", l2, 1)];
    if frozen {
        for a in &mut layers {
            a.weights = a.weights.detach();
            a.bias = a.bias.detach();
        }
    }
    let [m0, m1, m2] = layers;
    let g = |x| m1.forward(m0.forward(x).screlu()).screlu();
    m2.forward(g(us)) - m2.weights.matmul(g(them))
}

/// Prints a position's material inputs, both views, as the engine's nnueinputs prints them.
pub fn print(fen: &str) {
    let board = crate::kingstate::parse(&format!("{fen} | 0 | 0.5")).expect("bad FEN");
    let (n, ob) = counts(&board);
    for (name, us) in [("stm", 0), ("ntm", 1)] {
        let mut f = [0usize; ACTIVE];
        let k = features(&n, ob, us, &mut f);
        println!("material {name} {}", f[..k].iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    }
}
