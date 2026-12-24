// The king-pair input bucket (ROADMAP, Now, test 196; the author, 11-11, on pieces relative to both kings: "Is that
// essentially increasing king buckets for one for each combination of king locations?"; src/nnue.h KING_PAIR_BIT):
// each view's first-layer block chosen by its own king's square, as the base layout chooses it, and by where the
// enemy king stands from that view, so a piece's weights depend on both kings at once. The two views already see
// each king separately (each view's block is its own king's); this joins them inside one view. Four regions of the
// enemy king, in the view's own squares after its mirroring (its own king on files a-d):
//   0  on its back two ranks, files a-c: the same wing as the view's king;
//   1  on its back two ranks, files d-e: the centre;
//   2  on its back two ranks, files f-h: the opposite wing (opposite-side castling);
//   3  off its back two ranks: an active king (most endgames).
// The base's blocks first (region 0), then the same again for each region: block + base blocks x region. Each view
// changes block on its own, when either king moves across a boundary, and the engine rebuilds it then.

use bullet_lib::game::{formats::bulletformat::ChessBoard, inputs::SparseInputType};

pub const REGIONS: usize = 4;

/// The enemy king's region from a view whose own king is on `own` and the enemy king on `enemy`, both in that
/// view's squares (a1 = 0, its own side at the bottom).
pub fn region(own: u8, enemy: u8) -> usize {
    let flip = if own % 8 > 3 { 7 } else { 0 };
    let e = enemy ^ flip;
    if e / 8 < 6 {
        3
    } else {
        match e % 8 {
            0..=2 => 0,
            3..=4 => 1,
            _ => 2,
        }
    }
}

/// `base`'s inputs, each view's whole set offset by its size times that view's enemy-king region.
#[derive(Clone, Copy, Debug)]
pub struct KingPairBuckets<B> {
    pub base: B,
}

impl<B: SparseInputType<RequiredDataType = ChessBoard>> SparseInputType for KingPairBuckets<B> {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        REGIONS * self.base.num_inputs()
    }

    fn max_active(&self) -> usize {
        self.base.max_active()
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        // our_ksq: the side to move's king in its own squares; opp_ksq: the other king in the other side's own
        // squares (bulletformat stores it flipped), so each is the other's ^ 56 in the opposite view.
        let (us, them) = (pos.our_ksq(), pos.opp_ksq());
        let n = self.base.num_inputs();
        let stm_offset = n * region(us, them ^ 56);
        let ntm_offset = n * region(them, us ^ 56);
        self.base.map_features(pos, |stm, ntm| f(stm + stm_offset, ntm + ntm_offset));
    }

    fn shorthand(&self) -> String {
        format!("{}+kings", self.base.shorthand())
    }

    fn description(&self) -> String {
        format!("{}, in blocks by the enemy king's region", self.base.description())
    }
}

#[cfg(test)]
mod tests {
    use super::region;

    #[test]
    fn regions() {
        // Own king g1 (6, mirrored), enemy king g8 (62): mirrored to b8, the same wing.
        assert_eq!(region(6, 62), 0);
        // Own king g1, enemy king c8 (58): mirrored to f8, the opposite wing.
        assert_eq!(region(6, 58), 2);
        // Own king b1 (1, not mirrored), enemy king e8 (60): the centre.
        assert_eq!(region(1, 60), 1);
        // Enemy king on e6 (44): off its back two ranks.
        assert_eq!(region(1, 44), 3);
        // Enemy king a7 (48), own king d1 (3): the same wing.
        assert_eq!(region(3, 48), 0);
    }
}
