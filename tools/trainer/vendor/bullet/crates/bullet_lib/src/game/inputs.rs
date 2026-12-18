mod adapter;
mod ataxx147;
mod chess768;
mod chess_buckets;
mod factorised;

pub use adapter::MarlinFormatAdapter;
pub use ataxx147::{Ataxx98, Ataxx147};
pub use chess_buckets::{ChessBuckets, ChessBucketsMirrored};
pub use chess768::Chess768;
pub use factorised::{Factorised, Factorises};

pub trait SparseInputType: Clone + Send + Sync + 'static {
    type RequiredDataType: Copy + Send + Sync;

    /// The total number of inputs
    fn num_inputs(&self) -> usize;

    /// The maximum number of active inputs
    fn max_active(&self) -> usize;

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, f: F);

    /// Shorthand for the input e.g. `768x4`
    fn shorthand(&self) -> String;

    /// Description of the input type
    fn description(&self) -> String;

    fn is_factorised(&self) -> bool {
        false
    }

    fn merge_factoriser(&self, unmerged: Vec<f32>) -> Vec<f32> {
        assert!(self.is_factorised());
        unmerged
    }

    // FunComp's change (2026-10-24, the side block of its trainer, tools/trainer/vendor/README.md): a second set of
    // inputs, given to the network as the sparse inputs "side_stm" and "side_nstm" when there are any.
    /// The number of side inputs (0: none)
    fn side_num_inputs(&self) -> usize {
        0
    }

    /// The maximum number of active side inputs
    fn side_max_active(&self) -> usize {
        0
    }

    fn map_side_features<F: FnMut(usize, usize)>(&self, _pos: &Self::RequiredDataType, _f: F) {}

    // FunComp's change (2026-10-30): up to three side-input sets, each a sparse input pair of its own (value.rs: set
    // 0 as "side_stm" and "side_nstm", sets 1 and 2 as "side1_..." and "side2_..."). The single-set methods above
    // are set 0's, so an input type with one set needs only those.
    fn side_sets(&self) -> usize {
        usize::from(self.side_num_inputs() > 0)
    }

    fn side_set_inputs(&self, set: usize) -> usize {
        assert_eq!(set, 0, "this input type has one side-input set");
        self.side_num_inputs()
    }

    fn side_set_max_active(&self, set: usize) -> usize {
        assert_eq!(set, 0, "this input type has one side-input set");
        self.side_max_active()
    }

    fn map_side_set_features<F: FnMut(usize, usize)>(&self, set: usize, pos: &Self::RequiredDataType, f: F) {
        assert_eq!(set, 0, "this input type has one side-input set");
        self.map_side_features(pos, f)
    }
}

pub const fn get_num_buckets<const N: usize>(arr: &[usize; N]) -> usize {
    let mut max = 0;
    let mut i = 0;

    while i < N {
        if arr[i] > max {
            max = arr[i];
        }

        i += 1;
    }
    max + 1
}
