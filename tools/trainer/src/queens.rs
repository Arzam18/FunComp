// The queen-presence input bucket (ROADMAP, Now, after test 182; src/nnue.h QUEEN_BUCKET_BIT): the first layer's
// block chosen by king square, as the base layout chooses it, and by whether any queen is on the board, so a
// position with queens and one without each have their own piece weights (test 182: within output buckets, 3.1's
// net erred 1.36x as much in the tree with both queens on as with none). The base's blocks first (no queen), then
// the same again (queens): block + base blocks x 1. Both views change state together, when the last queen leaves
// or one appears (a capture or a promotion), and the engine rebuilds both then.

use bullet_lib::game::{formats::bulletformat::ChessBoard, inputs::SparseInputType};

/// Any queen on the board (bullet's piece & 7: 0 pawn, 1 knight, 2 bishop, 3 rook, 4 queen, 5 king).
pub fn queens_on(pos: &ChessBoard) -> bool {
    pos.into_iter().any(|(piece, _)| piece & 7 == 4)
}

/// `base`'s inputs, the whole set offset by its size when a queen is on the board.
#[derive(Clone, Copy, Debug)]
pub struct QueenBuckets<B> {
    pub base: B,
}

impl<B: SparseInputType<RequiredDataType = ChessBoard>> SparseInputType for QueenBuckets<B> {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        2 * self.base.num_inputs()
    }

    fn max_active(&self) -> usize {
        self.base.max_active()
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let offset = if queens_on(pos) { self.base.num_inputs() } else { 0 };
        self.base.map_features(pos, |stm, ntm| f(stm + offset, ntm + offset));
    }

    fn shorthand(&self) -> String {
        format!("{}+queens", self.base.shorthand())
    }

    fn description(&self) -> String {
        format!("{}, in blocks by queen presence", self.base.description())
    }
}
