// Family L in a side block of its own (the author, 2026-10-30: "Yeah go ahead and code it and see what we can get";
// --threat-block S): pieces threatened by a lesser piece, the same inputs and numbering as squares.rs threatened(),
// fed through a set of bullet's side inputs (sides.rs) into S values a view instead of the first layer,
// SCReLU, then output weights of their own by output bucket, added to the output: family W's design (its branch).
// The output weights start at zero, so a net starts as the one without the block. In the engine an input's column is
// S floats instead of the first layer's H int16 (src/nnue.cpp), and with no input in either view (most positions)
// the block's share is a constant per output bucket.

use bullet_lib::{
    game::formats::bulletformat::ChessBoard,
    nn::{InitSettings, ModelBuilder, ModelNode, Shape},
};

use crate::squares;

pub const INPUTS: usize = squares::THREATENED_FEATURES;
// Every piece but the kings and pawns, at most 30.
pub const MAX_ACTIVE: usize = 32;

/// A position's side inputs, both views together (sides.rs), in each view's orientation and, when `mirrored`, its
/// king's mirroring (as pawns.rs WithExtras has the extra families).
pub fn side_features(pos: &ChessBoard, mirrored: bool, mut f: impl FnMut(usize, usize)) {
    for (stm, ntm) in squares::threatened(pos, flips(pos, mirrored)) {
        f(stm, ntm);
    }
}

// Each view's mirroring: a king on files e-h flips its view left-right.
pub fn flips(pos: &ChessBoard, mirrored: bool) -> [usize; 2] {
    let flip = |ksq: u8| if mirrored && ksq % 8 > 3 { 7 } else { 0 };
    [flip(pos.our_ksq()), flip(pos.opp_ksq())]
}

// The block's weights: "lt" (INPUTS -> S, its columns and biases) and "lto" (2S -> each output bucket).
pub const WEIGHTS: [&str; 3] = ["ltw", "ltb", "lto"];

/// The block's share of the output for the side to move, from side-input set `set`, `nob` output buckets chosen by
/// `output_buckets`.
pub fn output<'a>(builder: &'a ModelBuilder, width: usize, nob: usize, output_buckets: ModelNode<'a>, set: usize) -> ModelNode<'a> {
    let (us, them) = crate::sides::names(set);
    let us = builder.new_sparse_input(us, Shape::new(INPUTS, 1), MAX_ACTIVE);
    let them = builder.new_sparse_input(them, Shape::new(INPUTS, 1), MAX_ACTIVE);
    let block = builder.new_affine("lt", INPUTS, width);
    // A view has none to three active inputs, not INPUTS: start the columns at that scale (bullet's default would
    // leave every value near 0, where SCReLU's slope is 0 too).
    block.init_with_effective_input_size(4);
    let weights = builder.new_weights("lto", Shape::new(nob, 2 * width), InitSettings::Zeroed);
    let s = block.forward(us).screlu().concat(block.forward(them).screlu());
    weights.matmul(s).select(output_buckets)
}

/// Prints a position's side-block inputs, both views, each sorted, as the engine's nnueinputs prints them.
pub fn print(fen: &str, mirrored: bool) {
    let board = crate::kingstate::parse(&format!("{fen} | 0 | 0.5")).expect("bad FEN");
    let (mut stm, mut ntm): (Vec<usize>, Vec<usize>) = squares::threatened(&board, flips(&board, mirrored)).into_iter().unzip();
    stm.sort_unstable();
    ntm.sort_unstable();
    let join = |v: &[usize]| v.iter().map(|x| format!(" {x}")).collect::<String>();
    println!("side stm{}\nside ntm{}", join(&stm), join(&ntm));
}
