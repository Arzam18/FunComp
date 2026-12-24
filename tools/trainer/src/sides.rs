// The side networks one net carries, any combination: the material network (material.rs), family L's threat block
// or slice (sideblock.rs) and line control's slice (pairs.rs line_control). Each is a set of bullet's side inputs
// (tools/trainer/vendor/README.md), in this order when present: material, threats, lines. Set 0's inputs are
// "side_stm" and "side_nstm", set 1's "side1_stm" and "side1_nstm", set 2's "side2_...", so a net with one of them
// names its inputs as it did before there were three.

use bullet_lib::game::{formats::bulletformat::ChessBoard, inputs::SparseInputType};

use crate::{material, pairs, pawns, sideblock, squares};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    Material,
    Threats,
    Lines,
    Empty,
    Pawns,
}

/// The piece inputs `base` with the side networks' inputs; `mirrored`: the threat block's views follow the king's
/// mirroring, as the piece inputs do.
#[derive(Clone, Copy)]
pub struct WithSides<B> {
    pub base: B,
    pub material: bool,
    pub threats: bool,
    pub lines: bool,
    pub empty: bool,
    pub pawns: bool,
    pub mirrored: bool,
}

/// The set carrying `side` in a net with the material network (`material`), family L (`threats`) and line control's
/// slice (`lines`) or not.
pub fn set_of(material: bool, threats: bool, _lines: bool, side: Side) -> usize {
    match side {
        Side::Material => 0,
        Side::Threats => usize::from(material),
        Side::Lines => usize::from(material) + usize::from(threats),
        Side::Empty => panic!("family E's set: empty_set()"),
        Side::Pawns => panic!("the pawn slice's set: pawn_set()"),
    }
}

/// The set carrying family E's slice (--empty-slice), the last of them.
pub fn empty_set(material: bool, threats: bool, lines: bool) -> usize {
    usize::from(material) + usize::from(threats) + usize::from(lines)
}

/// The set carrying the pawn predicates' slice (--pawn-slice), after family E's.
pub fn pawn_set(material: bool, threats: bool, lines: bool, empty: bool) -> usize {
    empty_set(material, threats, lines) + usize::from(empty)
}

/// A set's two sparse inputs: the side to move's view, then the other's.
pub fn names(set: usize) -> (String, String) {
    let prefix = if set == 0 { "side".to_string() } else { format!("side{set}") };
    (format!("{prefix}_stm"), format!("{prefix}_nstm"))
}

impl<B> WithSides<B> {
    fn side(&self, set: usize) -> Side {
        [
            (self.material, Side::Material),
            (self.threats, Side::Threats),
            (self.lines, Side::Lines),
            (self.empty, Side::Empty),
            (self.pawns, Side::Pawns),
        ]
        .into_iter()
            .filter_map(|(on, side)| on.then_some(side))
            .nth(set)
            .expect("no such side-input set")
    }
}

impl<B: SparseInputType<RequiredDataType = ChessBoard>> SparseInputType for WithSides<B> {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        self.base.num_inputs()
    }

    fn max_active(&self) -> usize {
        self.base.max_active()
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, f: F) {
        self.base.map_features(pos, f)
    }

    fn shorthand(&self) -> String {
        let mut s = self.base.shorthand();
        for (on, name) in
            [(self.material, "+material"), (self.threats, "+threatblock"), (self.lines, "+lines"), (self.empty, "+empty"), (self.pawns, "+pawnslice")]
        {
            if on {
                s += name;
            }
        }
        s
    }

    fn description(&self) -> String {
        let mut s = self.base.description();
        for (on, part) in [
            (self.material, format!("the material network's {} inputs", material::INPUTS)),
            (self.threats, format!("family L's {} inputs in a side block", sideblock::INPUTS)),
            (self.lines, format!("line control's {} inputs in a slice", pairs::LINE_FEATURES)),
            (self.empty, format!("family E's {} inputs in a slice", squares::EMPTY_CONTROL_FEATURES)),
            (self.pawns, format!("the pawn predicates' {} inputs in a slice", pawns::PAWN_FEATURES)),
        ] {
            if on {
                s += &format!(", and {part}");
            }
        }
        s
    }

    fn is_factorised(&self) -> bool {
        self.base.is_factorised()
    }

    fn merge_factoriser(&self, unmerged: Vec<f32>) -> Vec<f32> {
        self.base.merge_factoriser(unmerged)
    }

    fn side_sets(&self) -> usize {
        usize::from(self.material) + usize::from(self.threats) + usize::from(self.lines) + usize::from(self.empty) + usize::from(self.pawns)
    }

    fn side_set_inputs(&self, set: usize) -> usize {
        match self.side(set) {
            Side::Material => material::INPUTS,
            Side::Threats => sideblock::INPUTS,
            Side::Lines => pairs::LINE_FEATURES,
            Side::Empty => squares::EMPTY_CONTROL_FEATURES,
            Side::Pawns => pawns::PAWN_FEATURES,
        }
    }

    fn side_set_max_active(&self, set: usize) -> usize {
        match self.side(set) {
            Side::Material => material::ACTIVE,
            Side::Threats => sideblock::MAX_ACTIVE,
            Side::Lines => pairs::LINE_MAX,
            Side::Empty => squares::EMPTY_CONTROL_MAX,
            Side::Pawns => pawns::PAWN_MAX,
        }
    }

    fn map_side_set_features<F: FnMut(usize, usize)>(&self, set: usize, pos: &ChessBoard, mut f: F) {
        match self.side(set) {
            Side::Material => material::side_features(pos, f),
            Side::Threats => sideblock::side_features(pos, self.mirrored, f),
            Side::Lines => {
                let [stm, ntm] = sideblock::flips(pos, self.mirrored);
                pairs::line_control_each(pos, stm, ntm, f);
            }
            Side::Empty => {
                for (stm, ntm) in squares::empty_control(pos, sideblock::flips(pos, self.mirrored)) {
                    f(stm, ntm);
                }
            }
            Side::Pawns => pawns::slice_features(pos, sideblock::flips(pos, self.mirrored), f),
        }
    }
}
