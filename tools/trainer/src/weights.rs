// Position weights (test 189, the author, 2026-11-09: "Let's do the whole net reweighted screen"; "the king
// position issue probably only affects higher piece count buckets"). The training stream holds positions the
// search rarely evaluates (30-32 pieces, kings at home) and too few it lives on (18-25 pieces, kings castled), so
// each position's loss is weighted by the search's share of its cell over the stream's. A cell: the output bucket
// (8 by pieces on the board, kings included: bullet's MaterialCount<8>), then each king's placement in its own
// view, the side to move's first: 0 at home (d1 or e1), 1 elsewhere on its back rank (castled), 2 off it. The
// file: 72 weights, whitespace-separated, cell = bucket x 9 + stm x 3 + other (tools/research/position_weights.py
// writes it from test 189's tree sample and the stream's). Without --position-weights the trainer builds the same
// graph as before (no weight input).

use std::sync::OnceLock;

use bullet_lib::game::formats::bulletformat::ChessBoard;

pub const CELLS: usize = 72;
static TABLE: OnceLock<[f32; CELLS]> = OnceLock::new();

pub fn load(path: &str) {
    let text = std::fs::read_to_string(path).expect("--position-weights: can't read the file");
    let values: Vec<f32> = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .flat_map(str::split_whitespace)
        .map(|t| t.parse().expect("--position-weights: not a number"))
        .collect();
    assert_eq!(values.len(), CELLS, "--position-weights: {CELLS} weights wanted");
    assert!(values.iter().all(|&w| w >= 0.0 && w.is_finite()), "--position-weights: weights must be finite and >= 0");
    let mut table = [0f32; CELLS];
    table.copy_from_slice(&values);
    TABLE.set(table).expect("--position-weights: loaded twice");
    println!("position weights from {path}: {CELLS} cells, from {:.3} to {:.3}", values.iter().cloned().fold(f32::INFINITY, f32::min), values.iter().cloned().fold(0.0, f32::max));
}

fn placement(square: u8) -> usize {
    if square >= 8 {
        2
    } else if square == 3 || square == 4 {
        0
    } else {
        1
    }
}

pub fn cell(pos: &ChessBoard) -> usize {
    let bucket = ((pos.occ().count_ones() as usize).saturating_sub(2) / 4).min(7);
    bucket * 9 + placement(pos.our_ksq()) * 3 + placement(pos.opp_ksq())
}

fn weight(pos: &ChessBoard) -> f32 {
    TABLE.get().map_or(1.0, |t| t[cell(pos)])
}

pub fn getter() -> Option<fn(&ChessBoard) -> f32> {
    TABLE.get().map(|_| weight as fn(&ChessBoard) -> f32)
}
