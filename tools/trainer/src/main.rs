// FunComp's network trainer, on bullet (github.com/jw1912/bullet, MIT).
// Its graphs follow bullet's examples (examples/simple.rs, progression/):
// bullet's licence and copyright notice are in tools/trainer/LICENSE-bullet.
//
// Networks: (768 x KB -> HIDDEN) x 2 -> OB, the piece-square inputs seen
// from each side (KB king buckets of them, chosen by that side's king
// square), a squared clipped ReLU, OB output buckets by piece count.
// Targets blend the game result with the search score:
//   target = wdl * result + (1 - wdl) * sigmoid(score / scale)
// scores from the engine's data (`datatext`, converted to bullet's format
// with bullet-utils), from White's side in the text, side to move's in the
// binary format.
//
// Usage (every argument optional except --data):
//   funcomp-trainer --data <file> [--data <file> ...] --id <name>
//     [--hidden 128] [--scale 400] [--wdl 0.3] [--superbatches 40]
//     [--batches 6104] [--batch-size 16384] [--lr 0.001] [--lr-step 18] [--lr-gamma 0.1]
//     [--save-rate 10] [--threads 4] [--out checkpoints]
//     [--buckets flat|seven|seven-unmirrored|ten|eleven|seven-queens|seven-kings] [--output-buckets 1|8] (seven-queens:
//     seven's blocks twice, the second while any queen is on the board: queens.rs; seven-kings: seven's blocks four
//     times, by the enemy king's region in each view: kings.rs; both with --layers)
//     [--pawns 1] [--knight-pairs 1] [--slider-pairs 1] [--slider-pawn 1]
//     [--attacked 1] [--least-attacker 1] [--king-zone 1] (--threats is retired)
//     [--connected-pairs 1] [--pawn-pieces 1] [--pawn-spans 1] [--control-counts 1]
//     [--line-control 1] [--mobility 1] [--passers 1] (passed-pawn quality)
//     [--threatened 1] (pieces threatened by a lesser piece: squares.rs, family L)
//     [--piece-states 1] (piece states, step 1: outposts, bad bishops, rooks on open and half-open files; squares.rs)
//     [--relations tscx] (family R, pieces' relations: t threats, s support, c target-centred, x its extras, p its pawn
//     contacts (relr-pawns, with c), e two or more en prise (relr-enprise, with c); squares.rs)
//     [--cell-dropout 0.5] (family R's cell dropout, training only: the share of positions that drop its cells at a
//     random rate; squares.rs cell_dropout, test 220)
//     [--cell-exclude 122,116,...] (family R's cells left out entirely, ',' or '+' between them: a slimmed set, as the
//     engine's RelationDrop; squares.rs cell_exclude, test 220's iterations)
//     [--print-cells tscx] (family R's inputs' cells, one a line, then exits: the engine's cellmap compared)
//     [--attack-states io] (family A, attack states: i incoming states, o outgoing roles; squares.rs; layered nets
//     train it with its factoriser, folded at save)
//     [--material-inputs 1] (material counts as thermometers in the first layer: material.rs, bit 29)
//     [--output-endgame 1] (three output buckets by endgame type after the others)
//     [--buckets kingstate] (the block by king state) [--buckets kinglocation]
//     (by the bare king state: location and castling rights) [--output-kingstate 1]
//     (each material output bucket split three ways by shelter)
//     [--extras-path 1] (the extras input type with no families: a matched control)
//     [--queue 64] [--print-features "<FEN>"]
//     [--convert <text>,<data>] (bullet-utils' text conversion, castling rights kept)
//     [--coverage N] (with --data and the architecture's flags: how often each
//     input is active over N positions, 0 all; coverage.rs) [--starved 10000] [--coverage-dump <file>: each input's
//     count, one a line]
//     [--position-weights <file>: each position's loss weighted by its cell, 8 output buckets x 3 x 3 king
//     placements (weights.rs; test 189)]
//     [--layers L1,L2] (the pairwise multi-layer network)
//     [--eval-fens <file>] (after training, the net's centipawns for each FEN)
//     [--decay 0.01] (AdamW weight decay, times the learning rate)
//     [--decay-bias 0] [--decay-output 0] (no decay on the biases, on the
//     layers after the first: those chosen by output bucket; ROADMAP 5a)
//     [--init <checkpoint dir>] (a warm start from a trained base's checkpoint;
//     warm.rs) [--init-only 1] (write the warm-started net, quantised, and stop)
//     [--freeze-base 1] (with --init: the base held fixed, only the additions train:
//     feature rows, king-block corrections, new output buckets; warm.rs)
//     [--train-output 1] (with --freeze-base: the output layer trains too)
//     [--resume <checkpoint dir>] [--start-superbatch N] (a run continued from its checkpoint: the weights and
//     the optimiser's moments as saved; with N the checkpoint's superbatch + 1 the lr schedule goes on where it
//     was; the data stream starts again from its seed; ROADMAP, "Dead layer1 neurons")
//     [--stream 1] (the streaming shuffle, stream.rs: --data names unshuffled files or folders of them, each
//     optionally <path>@<weight>, read in random chunks through a shuffled buffer; no joined or shuffled copy)
//     [--shuffle-mb 2048] [--chunk 65536] [--seed 1] (its buffer, chunk size in positions and seed)
//     [--stream-check N] (N positions through the stream against a plain read, 0 one pass; no training)
//     [--material L1,L2] (the material network added to the output: material.rs; flat or seven king buckets,
//     8 output buckets) [--material-only 1] (it alone, no main network) [--material-from <checkpoint dir>] (its
//     weights from a --material-only run's checkpoint, held fixed while the main network trains)
//     [--threat-block S] (family L, pieces threatened by a lesser piece, in a side block of S values a view added to
//     the output: sideblock.rs; flat or seven king buckets, 8 output buckets)
//     [--line-slice S] (with --layers: line control into the S first-half neurons after family L's slice, its own
//     S x 336 weights before their activation; S a multiple of 32; not with --line-control; src/nnue.h, bit 25)
//     [--threat-slice S] (with --layers: family L into the first S neurons of each view's first layer instead,
//     the pairwise product's left factors: its own S x 896 weights added before their activation; S a multiple of 32,
//     at most hidden / 2; not with --threat-block; src/nnue.h, bit 24)
//     [--empty-slice S] (with --layers: family E, control of empty squares (squares.rs empty_control), into the S
//     first-half neurons after family L's slice and before line control's, its own S x 192 weights before their
//     activation; S a multiple of 32; src/nnue.h, bit 28)
//     (--material and --threat-block in any combination: sides.rs)
//     [--quadratic 1] (with --layers: layer2 reads each layer1 output clipped and squared, and the products of the
//     pairs (j, j + L1/2): 2.5 x L1 inputs, every quadratic of each pair; ROADMAP, Expressive small layers, idea 1b)
//     [--linear 1] (with --layers: layer2 reads each layer1 output clipped and squared, without the pairs' products:
//     2 x L1 inputs, a quadratic of its own for each neuron; not with --quadratic, whose inputs include these)
//     [--leak L] (with --layers: layer1's SCReLU keeps its forward and gains a gradient of L outside (0, 1), so a
//     neuron off on every position can come back; test 255: family R and A nets ended 10-17% dead; not with
//     --quadratic or --linear)
//     [--l1-bias B] (with --layers: layer1's biases start at B, not 0; the weights drawn as before) [--warmup N] (the
//     lr ramps linearly from 0 over the run's first N batches, then the schedule as given; test 255: about 40% of
//     layer1 is off within the first 500 batches at the full lr, plain nets and family R alike)
//     [--ramps 1] (flat nets with output buckets: each hidden value through three ramps, clamp(3x - k, 0, 1) for k
//     0-2, each with its own output weight, in place of the squared clipped ReLU: every neuron a piecewise-linear
//     curve of its own, bending at 1/3 and 2/3; ROADMAP, Expressive small layers, idea 3)
//     [--lr-schedule step|linear|cosine] (step: --lr x --lr-gamma every --lr-step, as always; linear or cosine:
//     from --lr at superbatch 1 down to --lr-final at --schedule-end, then held) [--lr-final 0]
//     [--wdl-end W] (the result's weight moved linearly from --wdl at superbatch 1 to W at --schedule-end, then
//     held; without it --wdl throughout) [--schedule-end N] (default --superbatches; give the whole run's last
//     superbatch to a run's first stage, so a resumed second stage continues the same curve)
//
// With the defaults (flat, one output bucket) the network is bullet's bare
// format, as the first networks were. Otherwise king buckets train with a
// factoriser (weights shared by all buckets, folded into each at save) and
// the output weights are saved one bucket after another; give the result
// FunComp's header with tools/nnue/pack.py (same layout names, defined
// there and here alike).
//
// Quantisation (for the engine's inference): first layer weights and
// biases x QA, output weights x QB, output bias x QA * QB.

mod coverage;
mod weights;
mod endgame;
mod kings;
mod kingstate;
mod material;
mod pairs;
mod pawns;
mod queens;
mod sideblock;
mod sides;
mod squares;
mod stream;
mod warm;

use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{Chess768, ChessBuckets, ChessBucketsMirrored, SparseInputType, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader},
};

const QA: i16 = 255;
const QB: i16 = 64;
// The ramps' output weights, finer (src/nnue.h activation 2): their sum is divided by QB_RAMPS / QB before the bias.
const QB_RAMPS: i16 = 256;

struct Args {
    data: Vec<String>,
    id: String,
    hidden: usize,
    scale: f32,
    wdl: f32,
    superbatches: usize,
    batches: usize,
    batch_size: usize,
    lr: f32,
    lr_step: usize,
    lr_gamma: f32,
    lr_schedule: String,
    lr_final: f32,
    wdl_end: Option<f32>,
    schedule_end: Option<usize>,
    save_rate: usize,
    threads: usize,
    out: String,
    buckets: String,
    output_buckets: usize,
    pawns: bool,
    knight_pairs: bool,
    slider_pairs: bool,
    slider_pawn: bool,
    attacked: bool,
    least_attacker: bool,
    king_zone: bool,
    connected_pairs: bool,
    pawn_pieces: bool,
    pawn_spans: bool,
    control_counts: bool,
    line_control: bool,
    mobility: bool,
    output_kingstate: bool,
    output_endgame: bool,
    passers: bool,
    // --threatened: pieces threatened by a lesser piece (squares.rs, family L).
    threatened: bool,
    // --piece-states: each knight, bishop and rook's positional state (squares.rs piece_states).
    piece_states: bool,
    // --relations: family R's bits (squares.rs relation_bits; 0 without it).
    relations: u32,
    // --cell-dropout: the share of positions that drop family R's cells (squares.rs cell_dropout; 0 none).
    cell_dropout: f32,
    // --cell-exclude: family R's cells left out entirely (squares.rs cell_exclude; none by default).
    cell_exclude: [bool; squares::RELATION_CELLS],
    // --attack-states: family A's bits (squares.rs attack_bits; 0 without it).
    attack_states: u32,
    // --material-inputs: material counts as first-layer thermometer inputs (material.rs count_features, bit 29).
    material_inputs: bool,
    // --pawn-factoriser: the predicates' shared weights (pawns.rs); layered nets only.
    pawn_factoriser: bool,
    extras_path: bool,
    print_features: Vec<String>,
    convert: Option<(String, String)>,
    coverage: Option<u64>,
    starved: u64,
    coverage_dump: Option<String>,
    position_weights: Option<String>,
    queue: usize,
    decay: f32,
    decay_bias: bool,
    decay_output: bool,
    layers: Option<(usize, usize)>,
    init: Option<String>,
    init_only: bool,
    freeze_base: bool,
    train_output: bool,
    resume: Option<String>,
    start_superbatch: usize,
    // After training: the trained net's raw output (before the sigmoid; times
    // the training scale, centipawns) for each FEN of this file, one a line:
    // the engine-against-trainer check (tools/nnue/check-nets.sh).
    eval_fens: Option<String>,
    // The streaming shuffle (stream.rs).
    stream: bool,
    shuffle_mb: usize,
    chunk: usize,
    seed: u64,
    stream_check: Option<u64>,
    // The material network (material.rs): its widths, whether it trains alone, and the checkpoint it is held at.
    material: Option<(usize, usize)>,
    material_only: bool,
    material_from: Option<String>,
    // Family L's side block (sideblock.rs): its width, 0 without one.
    threat_block: usize,
    // Family L in a slice of the first layer (--threat-slice): its width, 0 without one.
    threat_slice: usize,
    // Line control in a slice of the first layer after family L's (--line-slice): its width, 0 without one.
    line_slice: usize,
    // Family E's slice of the first layer (--empty-slice): its width, 0 without one.
    empty_slice: usize,
    // --pawn-slice S: the pawn predicates in a slice of S of the first half (bit 30; with --layers, not with --pawns).
    pawn_slice: usize,
    // The quadratic pairs into layer2 (--quadratic).
    quadratic: bool,
    // The linear term into layer2: the quadratic pairs without the products (--linear).
    linear: bool,
    // Three ramps a hidden value in place of SCReLU, flat nets (--ramps).
    ramps: bool,
    // Layer1's gradient leak outside (0, 1) (--leak; 0: SCReLU's own gradient).
    leak: f32,
    // Layer1's starting bias (--l1-bias; 0: bullet's zeroed bias) and the lr's warmup in batches (--warmup; 0: none).
    l1_bias: f32,
    warmup: usize,
}

impl Args {
    fn any_extras(&self) -> bool {
        self.extras_path
            || self.pawns
            || self.knight_pairs
            || self.slider_pairs
            || self.slider_pawn
            || self.attacked
            || self.least_attacker
            || self.king_zone
            || self.connected_pairs
            || self.pawn_pieces
            || self.pawn_spans
            || self.control_counts
            || self.line_control
            || self.mobility
            || self.passers
            || self.threatened
            || self.piece_states
            || self.relations != 0
            || self.attack_states != 0
            || self.material_inputs
    }
}

// The piece inputs `base` with the extra feature sets `args` asks for.
fn extras<B>(args: &Args, base: B, mirrored: bool, factorised: bool) -> pawns::WithExtras<B> {
    pawns::WithExtras {
        base,
        mirrored,
        pawns: args.pawns,
        knights: args.knight_pairs,
        sliders: args.slider_pairs,
        slider_pawns: args.slider_pawn,
        attacked: args.attacked,
        least_attacker: args.least_attacker,
        king_zone: args.king_zone,
        connected: args.connected_pairs,
        pawn_pieces: args.pawn_pieces,
        pawn_spans: args.pawn_spans,
        control_counts: args.control_counts,
        line_control: args.line_control,
        mobility: args.mobility,
        passers: args.passers,
        threatened: args.threatened,
        piece_states: args.piece_states,
        relations: args.relations,
        cell_dropout: args.cell_dropout,
        cell_exclude: args.cell_exclude,
        attack_states: args.attack_states,
        material_inputs: args.material_inputs,
        factorised,
        pawn_factorised: factorised && args.pawn_factoriser,  // a training layout only, like the king factoriser
        attack_factorised: factorised && args.attack_states != 0,  // family A's, likewise (test 204)
    }
}

fn parse_args() -> Args {
    let mut a = Args {
        data: Vec::new(),
        id: "funcomp".to_string(),
        hidden: 128,
        scale: 400.0,
        wdl: 0.3,
        superbatches: 40,
        batches: 6104,
        batch_size: 16_384,
        lr: 0.001,
        lr_step: 18,
        lr_gamma: 0.1,
        lr_schedule: "step".to_string(),
        lr_final: 0.0,
        wdl_end: None,
        schedule_end: None,
        save_rate: 10,
        threads: 4,
        out: "checkpoints".to_string(),
        buckets: "flat".to_string(),
        output_buckets: 1,
        pawns: false,
        knight_pairs: false,
        slider_pairs: false,
        slider_pawn: false,
        attacked: false,
        least_attacker: false,
        king_zone: false,
        connected_pairs: false,
        pawn_pieces: false,
        pawn_spans: false,
        control_counts: false,
        line_control: false,
        mobility: false,
        output_kingstate: false,
        output_endgame: false,
        passers: false,
        threatened: false,
        piece_states: false,
        relations: 0,
        cell_dropout: 0.0,
        cell_exclude: [false; squares::RELATION_CELLS],
        attack_states: 0,
        material_inputs: false,
        pawn_factoriser: false,
        extras_path: false,
        print_features: Vec::new(),
        convert: None,
        coverage: None,
        starved: 10_000,
        coverage_dump: None,
        position_weights: None,
        queue: 64,
        decay: 0.01,
        decay_bias: true,
        decay_output: true,
        layers: None,
        init: None,
        init_only: false,
        freeze_base: false,
        train_output: false,
        resume: None,
        start_superbatch: 1,
        eval_fens: None,
        stream: false,
        shuffle_mb: 2048,
        chunk: 65_536,
        seed: 1,
        stream_check: None,
        material: None,
        material_only: false,
        material_from: None,
        threat_block: 0,
        threat_slice: 0,
        line_slice: 0,
        empty_slice: 0,
        pawn_slice: 0,
        quadratic: false,
        linear: false,
        ramps: false,
        leak: 0.0,
        l1_bias: 0.0,
        warmup: 0,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i + 1 < argv.len() {
        let v = argv[i + 1].clone();
        let num = |s: &str| -> f64 { s.parse().unwrap_or_else(|_| panic!("bad number: {s}")) };
        match argv[i].as_str() {
            "--data" => a.data.push(v),
            "--id" => a.id = v,
            "--hidden" => a.hidden = num(&v) as usize,
            "--scale" => a.scale = num(&v) as f32,
            "--wdl" => a.wdl = num(&v) as f32,
            "--superbatches" => a.superbatches = num(&v) as usize,
            "--batches" => a.batches = num(&v) as usize,
            "--batch-size" => a.batch_size = num(&v) as usize,
            "--lr" => a.lr = num(&v) as f32,
            "--lr-step" => a.lr_step = num(&v) as usize,
            "--lr-gamma" => a.lr_gamma = num(&v) as f32,
            "--lr-schedule" => a.lr_schedule = v,
            "--lr-final" => a.lr_final = num(&v) as f32,
            "--wdl-end" => a.wdl_end = Some(num(&v) as f32),
            "--schedule-end" => a.schedule_end = Some(num(&v) as usize),
            "--save-rate" => a.save_rate = num(&v) as usize,
            "--threads" => a.threads = num(&v) as usize,
            "--out" => a.out = v,
            "--buckets" => a.buckets = v,
            "--output-buckets" => a.output_buckets = num(&v) as usize,
            "--pawns" => a.pawns = v != "0",
            "--knight-pairs" => a.knight_pairs = v != "0",
            "--slider-pairs" => a.slider_pairs = v != "0",
            "--slider-pawn" => a.slider_pawn = v != "0",
            "--threats" => panic!("--threats: the threat family is retired (the originality audit, R2)"),
            "--attacked" => a.attacked = v != "0",
            "--least-attacker" => a.least_attacker = v != "0",
            "--king-zone" => a.king_zone = v != "0",
            "--connected-pairs" => a.connected_pairs = v != "0",
            "--pawn-pieces" => a.pawn_pieces = v != "0",
            "--pawn-spans" => a.pawn_spans = v != "0",
            "--control-counts" => a.control_counts = v != "0",
            "--line-control" => a.line_control = v != "0",
            "--mobility" => a.mobility = v != "0",
            "--output-kingstate" => a.output_kingstate = v != "0",
            "--output-endgame" => a.output_endgame = v != "0",
            "--passers" => a.passers = v != "0",
            "--threatened" => a.threatened = v != "0",
            "--piece-states" => a.piece_states = v != "0",
            "--relations" => a.relations = squares::relation_bits(&v).expect("--relations: letters t, s, c, x, p, e, a, g, m, k (t or s with c, c with t or s, p, e, a, g, m and k with c)"),
            "--cell-dropout" => a.cell_dropout = v.parse().expect("--cell-dropout: a share of positions, 0 to 1"),
            "--cell-exclude" => {
                for c in v.split([',', '+']).filter(|c| !c.is_empty()) {
                    let k: usize = c.parse().expect("--cell-exclude: cell numbers");
                    assert!(k < squares::RELATION_CELLS, "--cell-exclude: cell {k} past the last");
                    a.cell_exclude[k] = true;
                }
            }
            "--print-cells" => {
                let bits = squares::relation_bits(&v).expect("--print-cells: --relations' letters");
                let mut out = String::new();
                for i in 0..squares::relation_size(bits) {
                    out += &format!("{}\n", squares::relation_cell(i, bits).map_or(-1, |c| c as i64));
                }
                print!("{out}");
                std::process::exit(0);
            }
            "--attack-states" => a.attack_states = squares::attack_bits(&v).expect("--attack-states: letters i, o"),
            "--material-inputs" => a.material_inputs = v != "0",
            "--pawn-factoriser" => a.pawn_factoriser = v != "0",
            "--extras-path" => a.extras_path = v != "0",
            // "@<file>": the FENs one a line (many positions past Windows' command-line limit).
            "--print-features" => match v.strip_prefix('@') {
                Some(path) => a.print_features.extend(
                    std::fs::read_to_string(path)
                        .expect("--print-features @<file>: unreadable")
                        .lines()
                        .map(|l| l.trim().to_string())
                        .filter(|l| !l.is_empty()),
                ),
                None => a.print_features.push(v),
            },
            "--convert" => {
                let (input, output) = v.split_once(',').expect("--convert <text>,<data>");
                a.convert = Some((input.to_string(), output.to_string()));
            }
            "--coverage" => a.coverage = Some(num(&v) as u64),
            "--starved" => a.starved = num(&v) as u64,
            "--coverage-dump" => a.coverage_dump = Some(v.clone()),
            "--position-weights" => a.position_weights = Some(v.clone()),
            "--queue" => a.queue = num(&v) as usize,
            "--decay" => a.decay = num(&v) as f32,
            "--decay-bias" => a.decay_bias = v != "0",
            "--decay-output" => a.decay_output = v != "0",
            "--init" => a.init = Some(v),
            "--init-only" => a.init_only = v != "0",
            "--freeze-base" => a.freeze_base = v != "0",
            "--train-output" => a.train_output = v != "0",
            "--resume" => a.resume = Some(v),
            "--start-superbatch" => a.start_superbatch = num(&v) as usize,
            "--eval-fens" => a.eval_fens = Some(v),
            "--stream" => a.stream = v != "0",
            "--shuffle-mb" => a.shuffle_mb = num(&v) as usize,
            "--chunk" => a.chunk = num(&v) as usize,
            "--seed" => a.seed = num(&v) as u64,
            "--stream-check" => a.stream_check = Some(num(&v) as u64),
            "--layers" => {
                let (x, y) = v.split_once(',').expect("--layers L1,L2");
                a.layers = Some((num(x) as usize, num(y) as usize));
            }
            "--material" => {
                let (x, y) = v.split_once(',').expect("--material L1,L2");
                a.material = Some((num(x) as usize, num(y) as usize));
            }
            "--material-only" => a.material_only = v != "0",
            "--material-from" => a.material_from = Some(v),
            "--threat-block" => a.threat_block = num(&v) as usize,
            "--threat-slice" => a.threat_slice = num(&v) as usize,
            "--line-slice" => a.line_slice = num(&v) as usize,
            "--empty-slice" => a.empty_slice = num(&v) as usize,
            "--pawn-slice" => a.pawn_slice = num(&v) as usize,
            "--quadratic" => a.quadratic = v != "0",
            "--linear" => a.linear = v != "0",
            "--ramps" => a.ramps = v != "0",
            "--leak" => a.leak = num(&v) as f32,
            "--l1-bias" => a.l1_bias = num(&v) as f32,
            "--warmup" => a.warmup = num(&v) as usize,
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    assert!(!a.data.is_empty() || !a.print_features.is_empty() || a.convert.is_some(), "--data <file> is required");
    assert!(
        a.cell_dropout == 0.0 || ((0.0..=1.0).contains(&a.cell_dropout) && a.relations & squares::REL_CENTRED_BIT != 0),
        "--cell-dropout: a share 0 to 1, with the target-centred --relations"
    );
    assert!(
        !a.cell_exclude.iter().any(|&x| x) || a.relations & squares::REL_CENTRED_BIT != 0,
        "--cell-exclude: with the target-centred --relations"
    );
    a
}

// King-bucket layouts, by king square in its own side's view (a1 = 0): the
// mirrored ones for files a-d, as tools/nnue/pack.py has them.
#[rustfmt::skip]
const SEVEN: [usize; 32] = [
    0, 0, 1, 2,
    3, 3, 4, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
];
// ELEVEN (11-07, capacity for 10.5B positions, ROADMAP Now): SEVEN's back two ranks as they are (where a king
// castles and shelters), its seventh bucket split by where an active king stands: rank 3 by wing (a-b, c-d), ranks
// 4-5 likewise (the endgame king's walk), ranks 6-8 one (rare).
#[rustfmt::skip]
const ELEVEN: [usize; 32] = [
    0, 0, 1, 2,
    3, 3, 4, 5,
    6, 6, 7, 7,
    8, 8, 9, 9,
    8, 8, 9, 9,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
];
// TEN is bullet's example layout (examples/progression/3_input_buckets.rs),
// never trained here.
#[rustfmt::skip]
const TEN: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8,
    9, 9, 9, 9, 9, 9, 9, 9,
];
#[rustfmt::skip]
const SEVEN_UNMIRRORED: [usize; 64] = [
    0, 0, 0, 1, 1, 2, 2, 2,
    3, 3, 3, 4, 4, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
];

// Seven king buckets twice over, by queen presence (queens.rs): 14 blocks.
fn seven_queens() -> queens::QueenBuckets<ChessBucketsMirrored> {
    queens::QueenBuckets { base: ChessBucketsMirrored::new(SEVEN) }
}

// Seven king buckets four times over, by the enemy king's region (kings.rs): 28 blocks.
fn seven_kings() -> kings::KingPairBuckets<ChessBucketsMirrored> {
    kings::KingPairBuckets { base: ChessBucketsMirrored::new(SEVEN) }
}

// The schedule, settings and data, the same for every architecture; then
// train. A macro: the trainer's type differs with the inputs and buckets.
macro_rules! run {
    ($trainer:expr, $args:expr) => {{
        run!($trainer, $args, $args.queue, None::<std::sync::Arc<warm::Frozen>>)
    }};
    ($trainer:expr, $args:expr, $queue:expr) => {{
        run!($trainer, $args, $queue, None::<std::sync::Arc<warm::Frozen>>)
    }};
    ($trainer:expr, $args:expr, $queue:expr, $frozen:expr) => {{
        let args: &Args = $args;
        let frozen: Option<std::sync::Arc<warm::Frozen>> = $frozen;
        assert!(frozen.is_some() || !args.freeze_base, "--freeze-base: not for this architecture");
        if let Some(checkpoint) = &args.init {
            let dir = format!("{}/{}-init", args.out, args.id);
            match &frozen {
                // The base is in the constants: the deltas start at zero.
                Some(f) => f.zero_deltas(&mut $trainer.optimiser, &dir),
                None => warm::load(&mut $trainer.optimiser, checkpoint, &warm_plan(args), &dir),
            }
            if args.init_only {
                $trainer.save_quantised(&format!("{dir}/quantised.bin")).expect("can't save the warm start");
                println!("warm start written to {dir}/quantised.bin");
                return;
            }
        }
        if let Some(checkpoint) = &args.resume {
            assert!(args.init.is_none() && frozen.is_none(), "--resume: not with --init or --freeze-base");
            $trainer.load_from_checkpoint(checkpoint);
        }
        assert!(
            (1..=args.superbatches).contains(&args.start_superbatch),
            "--start-superbatch: from 1 to --superbatches"
        );
        let schedule = TrainingSchedule {
            net_id: args.id.clone(),
            eval_scale: args.scale,
            steps: TrainingSteps {
                batch_size: args.batch_size,
                batches_per_superbatch: args.batches,
                start_superbatch: args.start_superbatch,
                end_superbatch: args.superbatches,
            },
            wdl_scheduler: Wdl::of(args),
            lr_scheduler: Warm { inner: Lr::of(args), warmup: args.warmup, batches: args.batches },
            save_rate: args.save_rate,
        };
        let settings = LocalSettings {
            threads: args.threads,
            test_set: None,
            output_directory: &args.out,
            batch_queue_size: $queue,
        };
        if args.stream {
            let data_loader = stream::StreamLoader::new(stream::sources(&args.data), args.chunk, args.shuffle_mb, args.seed);
            $trainer.run(&schedule, &settings, &data_loader);
        } else {
            // Files read front to back: shuffled ones (tools/nnue/mix-data.sh); folders and weights need --stream 1.
            for d in &args.data {
                assert!(std::path::Path::new(d).is_file(), "--data {d}: not a file (a folder or a weight needs --stream 1)");
            }
            let files: Vec<&str> = args.data.iter().map(String::as_str).collect();
            let data_loader = loader::DirectSequentialDataLoader::new(&files);
            $trainer.run(&schedule, &settings, &data_loader);
        }
        // A frozen-base run's checkpoints hold the deltas: the effective
        // weights, for a next stage's --init.
        if let Some(f) = &frozen {
            f.write_effective(&$trainer.optimiser, &format!("{}/{}-effective", args.out, args.id));
        }
        if let Some(path) = &args.eval_fens {
            let fens = std::fs::read_to_string(path).expect("can't read --eval-fens");
            for fen in fens.lines().map(str::trim).filter(|l| !l.is_empty()) {
                println!("eval {:.3} {fen}", $trainer.eval(fen) * args.scale as f32);
            }
        }
    }};
}

// The learning rate (--lr-schedule): bullet's StepLR exactly by default, else a decay from --lr to --lr-final
// ending at --schedule-end (bullet's LinearDecayLR or CosineDecayLR), whichever stage of a run this is.
#[derive(Clone, Debug)]
enum Lr {
    Step(lr::StepLR),
    Linear(lr::LinearDecayLR),
    Cosine(lr::CosineDecayLR),
}

impl Lr {
    fn of(args: &Args) -> Lr {
        let end = args.schedule_end.unwrap_or(args.superbatches);
        assert!(end >= args.superbatches, "--schedule-end: at least --superbatches");
        let (initial_lr, final_lr, final_superbatch) = (args.lr, args.lr_final, end);
        match args.lr_schedule.as_str() {
            "step" => Lr::Step(lr::StepLR { start: args.lr, gamma: args.lr_gamma, step: args.lr_step }),
            "linear" => Lr::Linear(lr::LinearDecayLR { initial_lr, final_lr, final_superbatch }),
            "cosine" => Lr::Cosine(lr::CosineDecayLR { initial_lr, final_lr, final_superbatch }),
            s => panic!("--lr-schedule {s}: step, linear or cosine"),
        }
    }
}

impl lr::LrScheduler for Lr {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        match self {
            Lr::Step(s) => s.lr(batch, superbatch),
            Lr::Linear(s) => s.lr(batch, superbatch),
            Lr::Cosine(s) => s.lr(batch, superbatch),
        }
    }

    fn colourful(&self) -> String {
        match self {
            Lr::Step(s) => s.colourful(),
            Lr::Linear(s) => s.colourful(),
            Lr::Cosine(s) => s.colourful(),
        }
    }
}

// --warmup: the lr times min(1, step / N) over the run's first N batches (step counted from the run's superbatch 1,
// so a resume past the warmup is unchanged); 0, the schedule itself.
#[derive(Clone, Debug)]
struct Warm {
    inner: Lr,
    warmup: usize,
    batches: usize,
}

impl lr::LrScheduler for Warm {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let lr = self.inner.lr(batch, superbatch);
        if self.warmup == 0 {
            return lr;
        }
        let step = (superbatch.saturating_sub(1) * self.batches + batch + 1) as f32;
        lr * (step / self.warmup as f32).min(1.0)
    }

    fn colourful(&self) -> String {
        if self.warmup == 0 {
            self.inner.colourful()
        } else {
            format!("{}, warmed up over {} batches", self.inner.colourful(), self.warmup)
        }
    }
}

// Layer1's affine as bullet's new_affine makes it (He-normal weights, then the bias, in that order, so the initial
// net is the same), its bias starting at --l1-bias (0: zeroed, bullet's own).
fn l1_affine<'a>(builder: &'a bullet_lib::nn::ModelBuilder, input: usize, output: usize, bias: f32) -> bullet_lib::nn::Affine<'a> {
    let init = InitSettings::Normal { mean: 0.0, stdev: (2.0 / input as f32).sqrt() };
    let weights = builder.new_weights("l1w", Shape::new(output, input), init);
    let start = if bias == 0.0 { InitSettings::Zeroed } else { InitSettings::Normal { mean: bias, stdev: 0.0 } };
    let bias = builder.new_weights("l1b", Shape::new(output, 1), start);
    bullet_lib::nn::Affine { weights, bias }
}

// The result's weight (--wdl, --wdl-end): constant without --wdl-end (bullet's ConstantWDL exactly), else linear
// from --wdl at superbatch 1 to --wdl-end at --schedule-end, then held.
#[derive(Clone, Debug)]
struct Wdl {
    start: f32,
    end: f32,
    last: usize,
}

impl Wdl {
    fn of(args: &Args) -> Wdl {
        let last = args.schedule_end.unwrap_or(args.superbatches);
        Wdl { start: args.wdl, end: args.wdl_end.unwrap_or(args.wdl), last }
    }
}

impl wdl::WdlScheduler for Wdl {
    fn blend(&self, _batch: usize, superbatch: usize, _max: usize) -> f32 {
        if self.end == self.start {
            return self.start;
        }
        let t = (superbatch.saturating_sub(1) as f32 / (self.last - 1).max(1) as f32).min(1.0);
        self.start + t * (self.end - self.start)
    }

    fn colourful(&self) -> String {
        if self.end == self.start {
            format!("constant {}", self.start)
        } else {
            format!("linear from {} to {} at superbatch {}, then held", self.start, self.end, self.last)
        }
    }
}

// The warm start's view of the architecture flags.
fn warm_plan(args: &Args) -> warm::Plan {
    warm::Plan {
        output_kingstate: args.output_kingstate,
        output_endgame: args.output_endgame,
        data: stream::first_file(&args.data[0]),
    }
}

// A frozen-base run's constants (--freeze-base, after --init): `target`, the
// network's weights as the trainer builds them (name, rows, values).
fn frozen_base(args: &Args, target: &[(&str, usize, usize)]) -> Option<std::sync::Arc<warm::Frozen>> {
    if !args.freeze_base {
        return None;
    }
    let checkpoint = args.init.as_ref().expect("--freeze-base needs --init <checkpoint>");
    let t: Vec<(String, usize, usize)> = target.iter().map(|(id, r, n)| (id.to_string(), *r, *n)).collect();
    Some(std::sync::Arc::new(warm::Frozen::new(checkpoint, &t, &warm_plan(args), args.train_output)))
}

// A weight as a frozen-base network uses it: C + M x W. C and M are weights
// of their own (`<id>_c`, `<id>_m`, loaded at the start), detached so no
// gradient reaches them and without decay (frozen_params), so they never
// move: bullet's GPU graphs take no constant tensors.
fn freeze_node<'a>(
    builder: &'a bullet_lib::nn::ModelBuilder,
    frozen: &Option<std::sync::Arc<warm::Frozen>>,
    id: &str,
    node: bullet_lib::nn::ModelNode<'a>,
    shape: Shape,
) -> bullet_lib::nn::ModelNode<'a> {
    match frozen {
        Some(_) => {
            let c = builder.new_weights(format!("{id}_c"), shape, InitSettings::Zeroed).detach();
            let m = builder.new_weights(format!("{id}_m"), shape, InitSettings::Zeroed).detach();
            c + m * node
        }
        None => node,
    }
}

// The frozen parts' optimiser settings: no decay, no clipping (their
// gradient is zero, so with no decay AdamW leaves them exactly as loaded).
macro_rules! frozen_params {
    ($trainer:expr, $frozen:expr) => {{
        if let Some(f) = &$frozen {
            for id in f.weights.keys() {
                for part in ["_c", "_m"] {
                    let p = AdamWParams { decay: 0.0, max_weight: 1e6, min_weight: -1e6, ..Default::default() };
                    $trainer.optimiser.set_params_for_weight(&format!("{id}{part}"), p);
                }
            }
        }
    }};
}

// A saved weight's effective values (a frozen-base run: C + M x W).
fn effective(frozen: &Option<std::sync::Arc<warm::Frozen>>, id: &str, w: &[f32]) -> Vec<f32> {
    match frozen {
        Some(f) => f.effective(id, w),
        None => w.to_vec(),
    }
}

// King and output buckets: `$inputs` with `$kb` buckets, `$ob` outputs.
macro_rules! train_bucketed {
    ($args:expr, $inputs:expr, $kb:expr, $ob:literal) => {{
        train_bucketed!($args, $inputs, $kb, MaterialCount::<$ob>, $ob)
    }};
    ($args:expr, $inputs:expr, $kb:expr, $outputs:expr, $nob:expr) => {{
        let args: &Args = $args;
        let hidden = args.hidden;
        let kb: usize = $kb;
        let nob: usize = $nob;
        let inputs = $inputs;
        let (material, frozen_material) = material_plan(args, inputs.side_sets());
        let threat_block = args.threat_block;
        assert!(args.threat_slice == 0, "--threat-slice: with --layers only (the pairwise product's left factors)");
        assert!(args.line_slice == 0, "--line-slice: with --layers only (the pairwise product's left factors)");
        assert!(args.empty_slice == 0, "--empty-slice: with --layers only (the pairwise product's left factors)");
        assert!(args.pawn_slice == 0, "--pawn-slice: with --layers only (the pairwise product's left factors)");
        assert!(!args.quadratic, "--quadratic: with --layers only");
        assert!(args.leak == 0.0, "--leak: with --layers only (layer1's activation)");
        assert!(args.l1_bias == 0.0, "--l1-bias: with --layers only");
        assert!(!args.linear, "--linear: with --layers only");
        // With the ramps each view's hidden values reach the output as RAMPS values each.
        let ramps = if args.ramps { RAMPS } else { 1 };
        let frozen = frozen_base(args, &[
            ("l0f", hidden, 768 * hidden),
            ("l0w", hidden, 768 * kb * hidden),
            ("l0b", hidden, hidden),
            ("l1w", nob, 2 * hidden * ramps * nob),
            ("l1b", nob, nob),
        ]);
        let (f0, f1, f2, f3) = (frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone());
        let mut trainer = ValueTrainerBuilder::default()
            .maybe_datapoint_weight_function(weights::getter())
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(inputs)
            .output_buckets($outputs)
            .save_format(&[
                // The factoriser folded into every bucket's weights.
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let factoriser = effective(&f0, "l0f", store.get("l0f").values.f32()).repeat(kb);
                        effective(&f0, "l0w", &weights).into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").transform(move |_, w| effective(&f1, "l0b", &w)).round().quantise::<i16>(QA),
                // One output bucket's 2 x hidden weights after another.
                SavedFormat::id("l1w").transform(move |_, w| effective(&f2, "l1w", &w)).round().quantise::<i16>(if ramps > 1 { QB_RAMPS } else { QB }).transpose(),
                SavedFormat::id("l1b").transform(move |_, w| effective(&f3, "l1b", &w)).round().quantise::<i16>(QA * QB),
            ].into_iter().chain(material_formats(material, threat_block, 0, 0, 0, 0)).collect::<Vec<_>>())
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
                let l0f = freeze_node(builder, &frozen, "l0f", l0f, Shape::new(hidden, 768));
                let mut l0 = builder.new_affine("l0", 768 * kb, hidden);
                l0.weights = freeze_node(builder, &frozen, "l0w", l0.weights, Shape::new(hidden, 768 * kb));
                l0.bias = freeze_node(builder, &frozen, "l0b", l0.bias, Shape::new(hidden, 1));
                l0.weights = l0.weights + l0f.repeat(kb);
                let mut l1 = builder.new_affine("l1", 2 * hidden * ramps, nob);
                l1.weights = freeze_node(builder, &frozen, "l1w", l1.weights, Shape::new(nob, 2 * hidden * ramps));
                l1.bias = freeze_node(builder, &frozen, "l1b", l1.bias, Shape::new(nob, 1));
                let (stm, ntm) = (l0.forward(stm_inputs), l0.forward(ntm_inputs));
                let (stm, ntm) = if ramps > 1 { (ramp_set(stm), ramp_set(ntm)) } else { (stm.screlu(), ntm.screlu()) };
                let out = l1.forward(stm.concat(ntm)).select(output_buckets);
                with_side(builder, out, output_buckets, nob, material, frozen_material, threat_block)
            });
        // The factoriser and the bucket weights add up: clip each tighter,
        // so the sum stays within the usual range.
        set_adamw!(trainer, args, "l0w": true, false; "l0f": true, false; "l0b": false, false;
            "l1w": false, true; "l1b": false, true);
        frozen_params!(trainer, frozen);
        material_setup!(trainer, args);
        run!(trainer, args, args.queue, frozen.clone());
    }};
}

// AdamW's settings for one weight (ROADMAP 5a, weight decay): bullet's
// defaults, the tighter clip where a factoriser and the weights it is
// folded into add up (`clipped`), the decay rate from --decay, none on the
// biases with --decay-bias 0 or on the layers chosen by output bucket
// (`output`) with --decay-output 0. Every weight is given its settings, so
// the defaults reproduce bullet's own.
fn adamw(args: &Args, name: &str, clipped: bool, output: bool) -> AdamWParams {
    let mut p = AdamWParams { decay: args.decay, ..Default::default() };
    if clipped {
        p.max_weight = 0.99;
        p.min_weight = -0.99;
    }
    if (name.ends_with('b') && !args.decay_bias) || (output && !args.decay_output) {
        p.decay = 0.0;
    }
    p
}

// Sets every weight's AdamW settings: (name, clipped, output) for each.
macro_rules! set_adamw {
    ($trainer:expr, $args:expr, $($name:literal: $clipped:expr, $output:expr);+ $(;)?) => {{
        $( $trainer.optimiser.set_params_for_weight($name, adamw($args, $name, $clipped, $output)); )+
    }};
}

// The material network's part in a main network (material.rs): its widths, if the input type carries side inputs
// (a set for each of --material and --threat-block given: sides.rs), and whether it is held fixed
// (--material-from).
fn material_plan(args: &Args, side_sets: usize) -> (Option<(usize, usize)>, bool) {
    let threats = args.threat_block > 0 || args.threat_slice > 0;
    let sides = usize::from(args.material.is_some()) + usize::from(threats) + usize::from(args.line_slice > 0)
        + usize::from(args.empty_slice > 0) + usize::from(args.pawn_slice > 0);
    assert_eq!(sides, side_sets, "--material / --threat-block / --threat-slice: the input type and the flags disagree");
    assert!(args.threat_block == 0 || args.threat_slice == 0, "--threat-slice: not with --threat-block (one set of family L)");
    assert!(args.line_slice == 0 || !args.line_control, "--line-slice: not with --line-control (line control once)");
    assert!(args.pawn_slice == 0 || !args.pawns, "--pawn-slice: not with --pawns (the predicates once)");
    assert!(
        args.material.is_none() || (args.init.is_none() && !args.freeze_base),
        "--material: not with --init or --freeze-base"
    );
    assert!(args.material_from.is_none() || args.material.is_some(), "--material-from needs --material L1,L2");
    (args.material, args.material_from.is_some())
}

// The ramps a hidden value goes through with --ramps (src/nnue.h: activation 2): clamp(3x - k, 0, 1) for k 0-2,
// each of a view's values' k-th ramp together, so the output's weights by bucket are the side to move's ramps 0, 1,
// 2 (hidden each), then the other side's.
const RAMPS: usize = 3;
fn ramp_set(x: bullet_lib::nn::ModelNode<'_>) -> bullet_lib::nn::ModelNode<'_> {
    let x3 = x * 3.0;
    x3.crelu().concat((x3 - 1.0).crelu()).concat((x3 - 2.0).crelu())
}

// The network's output with the material network's and family L's side block's shares added, those given.
fn with_side<'a>(
    builder: &'a bullet_lib::nn::ModelBuilder,
    out: bullet_lib::nn::ModelNode<'a>,
    output_buckets: bullet_lib::nn::ModelNode<'a>,
    nob: usize,
    material: Option<(usize, usize)>,
    frozen: bool,
    threat_block: usize,
) -> bullet_lib::nn::ModelNode<'a> {
    let out = match material {
        Some((l1, l2)) => out + material::output(builder, l1, l2, frozen, sides::set_of(true, false, false, sides::Side::Material)),
        None => out,
    };
    if threat_block == 0 {
        return out;
    }
    let set = sides::set_of(material.is_some(), true, false, sides::Side::Threats);
    out + sideblock::output(builder, threat_block, nob, output_buckets, set)
}

// The side networks' weights, saved after the rest in float (header version 5, src/nnue.h), in the order the
// engine reads them: the material network's, the threat block's, those given.
fn material_formats(material: Option<(usize, usize)>, threat_block: usize, threat_slice: usize, line_slice: usize, empty_slice: usize, pawn_slice: usize) -> Vec<SavedFormat> {
    let mut formats = Vec::new();
    if material.is_some() {
        // m0's columns (an input's L1 weights together), its biases, m1's columns (an input's L2 together), its
        // biases, m2's L2 weights and its bias.
        formats.extend(material::WEIGHTS.map(SavedFormat::id));
    }
    if threat_block > 0 {
        // Family L's side block: its columns (an input's S together), its S biases, and each output bucket's 2S
        // weights (the side to move's view first).
        formats.extend([SavedFormat::id("ltw"), SavedFormat::id("ltb"), SavedFormat::id("lto").transpose()]);
    }
    if threat_slice > 0 {
        // Family L's slice: its columns (an input's S together), in float (the engine quantizes them by QA at load).
        formats.push(SavedFormat::id("lsw"));
    }
    if line_slice > 0 {
        // Line control's slice: its columns (an input's S together), in float (the engine quantizes them by QA at load).
        formats.push(SavedFormat::id("lcw"));
    }
    if empty_slice > 0 {
        // Family E's slice: its columns (an input's S together), in float (the engine quantizes them by QA at load).
        formats.push(SavedFormat::id("esw"));
    }
    if pawn_slice > 0 {
        // The pawn predicates' slice: its columns (an input's S together), in float (the engine quantizes them by QA at load).
        formats.push(SavedFormat::id("psw"));
    }
    formats
}

// The material network's optimiser settings, and with --material-from its weights from that checkpoint, held
// fixed there (no gradient reaches them, material.rs; no decay or clipping, so AdamW leaves them as loaded).
macro_rules! material_setup {
    ($trainer:expr, $args:expr) => {{
        let args: &Args = $args;
        if args.threat_block > 0 {
            for name in sideblock::WEIGHTS {  // its output weights are chosen by output bucket
                $trainer.optimiser.set_params_for_weight(name, adamw(args, name, false, name == "lto"));
            }
        }
        if args.threat_slice > 0 {  // part of the first layer: clipped as its weights are (int16 in the engine)
            $trainer.optimiser.set_params_for_weight("lsw", adamw(args, "lsw", true, false));
        }
        if args.line_slice > 0 {  // likewise
            $trainer.optimiser.set_params_for_weight("lcw", adamw(args, "lcw", true, false));
        }
        if args.empty_slice > 0 {  // likewise
            $trainer.optimiser.set_params_for_weight("esw", adamw(args, "esw", true, false));
        }
        if args.pawn_slice > 0 {  // likewise
            $trainer.optimiser.set_params_for_weight("psw", adamw(args, "psw", true, false));
        }
        if args.material.is_some() {
            for name in material::WEIGHTS {
                let p = match &args.material_from {
                    Some(_) => AdamWParams { decay: 0.0, max_weight: 1e6, min_weight: -1e6, ..Default::default() },
                    None => adamw(args, name, false, false),
                };
                $trainer.optimiser.set_params_for_weight(name, p);
            }
            if let Some(from) = &args.material_from {
                std::fs::create_dir_all(&args.out).ok();
                warm::load_named(&mut $trainer.optimiser, from, &material::WEIGHTS, &args.out);
            }
        }
    }};
}

// The material network alone (--material-only 1, with --material L1,L2), to be held fixed under a main network
// afterwards (--material-from): the main net then learns only what material leaves unexplained, and the two
// outputs' disagreement means something (ROADMAP, Expressive small layers). Its output is M; the piece inputs are
// read but not used.
fn train_material(args: &Args) {
    assert!(args.threat_block == 0, "--material-only: not with --threat-block");
    let (material, _) = material_plan(args, material::INPUTS);
    let (l1, l2) = material.expect("--material-only needs --material L1,L2");
    assert!(args.material_from.is_none(), "--material-only: not with --material-from");
    let mut trainer = ValueTrainerBuilder::default()
            .maybe_datapoint_weight_function(weights::getter())
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(sides::WithSides { base: Chess768, material: true, threats: false, lines: false, empty: false, pawns: false, mirrored: false })
        .save_format(&material_formats(material, 0, 0, 0, 0, 0))
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, _stm_inputs, _ntm_inputs| material::output(builder, l1, l2, false, 0));
    material_setup!(trainer, args);
    run!(trainer, args);
}

// The pairwise multi-layer network (FunComp's header version 3): king
// buckets `$inputs` (`$kb` of them, with a factoriser), the first layer's
// two halves clipped to [0, 1] and multiplied pairwise, then
// HIDDEN -> $l1 -> $l2 -> 1 with SCReLU, every layer by output bucket ($ob).
// The later layers are saved in float, one output bucket after another.
macro_rules! train_multi {
    ($args:expr, $inputs:expr, $kb:expr, $ob:literal, $l1:expr, $l2:expr) => {{
        train_multi!($args, $inputs, $kb, MaterialCount::<$ob>, $ob, $l1, $l2)
    }};
    // Other output buckets ($outputs, $nob of them): the endgame types after the material buckets.
    ($args:expr, $inputs:expr, $kb:expr, $outputs:expr, $nob:expr, $l1:expr, $l2:expr) => {{
        let args: &Args = $args;
        let nob: usize = $nob;
        let hidden = args.hidden;
        let kb: usize = $kb;
        let (l1, l2): (usize, usize) = ($l1, $l2);
        assert!(!args.ramps, "--ramps: flat nets only (no --layers)");
        // With the quadratic pairs layer2 reads each output clipped (x), squared (x x x) and the pairs' products: 2.5 x l1.
        assert!(!args.quadratic || l1 % 2 == 0, "--quadratic: layer1 even");
        // With the linear term the same without the products: 2 x l1.
        assert!(!(args.quadratic && args.linear), "--linear: not with --quadratic (its inputs include the linear term)");
        let l2in = if args.quadratic { l1 * 5 / 2 } else if args.linear { 2 * l1 } else { l1 };
        let (quadratic, linear) = (args.quadratic, args.linear);
        let leak = args.leak;
        assert!(leak == 0.0 || !(quadratic || linear), "--leak: not with --quadratic or --linear");
        let l1_bias = args.l1_bias;
        let inputs = $inputs;
        let (material, frozen_material) = material_plan(args, inputs.side_sets());
        let threat_block = args.threat_block;
        let (threat_slice, line_slice, empty_slice, pawn_slice) = (args.threat_slice, args.line_slice, args.empty_slice, args.pawn_slice);
        assert!(
            threat_slice % 32 == 0 && line_slice % 32 == 0 && empty_slice % 32 == 0 && pawn_slice % 32 == 0
                && threat_slice + line_slice + empty_slice + pawn_slice <= hidden / 2,
            "--threat-slice, --line-slice, --empty-slice, --pawn-slice: multiples of 32, together at most hidden / 2"
        );
        // A frozen-base run (--init <a layered base> --freeze-base; the author, 2026-10-18): every weight
        // C + M x W, the base mapped by warm.rs map_layered (new output buckets trainable; the later layers
        // too with --train-output).
        let frozen = frozen_base(args, &[
            ("l0f", hidden, 768 * hidden),
            ("l0w", hidden, 768 * kb * hidden),
            ("l0b", hidden, hidden),
            ("l1w", nob * l1, nob * l1 * hidden),
            ("l1b", nob * l1, nob * l1),
            ("l2w", nob * l2, nob * l2 * l2in),
            ("l2b", nob * l2, nob * l2),
            ("l3w", nob, nob * l2),
            ("l3b", nob, nob),
        ]);
        let (f0, f1, f2, f3, f4) = (frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone());
        let (f5, f6, f7, f8) = (frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone());
        let mut trainer = ValueTrainerBuilder::default()
            .maybe_datapoint_weight_function(weights::getter())
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(inputs)
            .output_buckets($outputs)
            .save_format(&[
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let factoriser = effective(&f0, "l0f", store.get("l0f").values.f32()).repeat(kb);
                        effective(&f1, "l0w", &weights).into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").transform(move |_, w| effective(&f2, "l0b", &w)).round().quantise::<i16>(QA),
                SavedFormat::id("l1w").transform(move |_, w| effective(&f3, "l1w", &w)).transpose(),
                SavedFormat::id("l1b").transform(move |_, w| effective(&f4, "l1b", &w)),
                SavedFormat::id("l2w").transform(move |_, w| effective(&f5, "l2w", &w)).transpose(),
                SavedFormat::id("l2b").transform(move |_, w| effective(&f6, "l2b", &w)),
                SavedFormat::id("l3w").transform(move |_, w| effective(&f7, "l3w", &w)).transpose(),
                SavedFormat::id("l3b").transform(move |_, w| effective(&f8, "l3b", &w)),
            ].into_iter().chain(material_formats(material, threat_block, threat_slice, line_slice, empty_slice, pawn_slice)).collect::<Vec<_>>())
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                // With king buckets the factoriser starts where a flat net's first layer would (normal, sd
                // sqrt(2 / 768)): bullet scales an affine's start by all its inputs, 768 x kb, and the
                // pairwise product of two such small halves left the later layers nothing to learn from
                // (1024 x 7 buckets with layers 16,16 stayed at its first loss for 6,104 batches, where the
                // flat nets learned at every width; 2026-10-15). Flat stays as it was.
                let l0f_init = if kb > 1 {
                    InitSettings::Normal { mean: 0.0, stdev: (2.0f32 / 768.0).sqrt() }
                } else {
                    InitSettings::Zeroed
                };
                let l0f = builder.new_weights("l0f", Shape::new(hidden, 768), l0f_init);
                let l0f = freeze_node(builder, &frozen, "l0f", l0f, Shape::new(hidden, 768));
                let mut l0 = builder.new_affine("l0", 768 * kb, hidden);
                l0.weights = freeze_node(builder, &frozen, "l0w", l0.weights, Shape::new(hidden, 768 * kb));
                l0.bias = freeze_node(builder, &frozen, "l0b", l0.bias, Shape::new(hidden, 1));
                l0.weights = l0.weights + l0f.repeat(kb);
                let mut w1 = l1_affine(builder, hidden, nob * l1, l1_bias);
                w1.weights = freeze_node(builder, &frozen, "l1w", w1.weights, Shape::new(nob * l1, hidden));
                w1.bias = freeze_node(builder, &frozen, "l1b", w1.bias, Shape::new(nob * l1, 1));
                let mut w2 = builder.new_affine("l2", l2in, nob * l2);
                w2.weights = freeze_node(builder, &frozen, "l2w", w2.weights, Shape::new(nob * l2, l2in));
                w2.bias = freeze_node(builder, &frozen, "l2b", w2.bias, Shape::new(nob * l2, 1));
                let mut w3 = builder.new_affine("l3", l2, nob);
                w3.weights = freeze_node(builder, &frozen, "l3w", w3.weights, Shape::new(nob, l2));
                w3.bias = freeze_node(builder, &frozen, "l3b", w3.bias, Shape::new(nob, 1));
                // The two halves of each side's first layer, clipped, multiplied.
                let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
                // With --threat-slice, family L's inputs (the threat block's side-input set) into the first neurons of
                // the first half, before their activation: a threat meets the pieces through each neuron's partner.
                // With --line-slice, line control's inputs into the next neurons likewise. Their weights start at
                // zero, so the net starts as the one without.
                let slice_of = |width: usize, side: sides::Side, inputs: usize, max_active: usize, name: &str| {
                    (width > 0).then(|| {
                        let (m, t, l) = (material.is_some(), threat_block > 0 || threat_slice > 0, line_slice > 0);
                        let set = match side {
                            sides::Side::Empty => sides::empty_set(m, t, l),
                            sides::Side::Pawns => sides::pawn_set(m, t, l, empty_slice > 0),
                            _ => sides::set_of(m, t, l, side),
                        };
                        let (us, them) = sides::names(set);
                        let us = builder.new_sparse_input(&us, Shape::new(inputs, 1), max_active);
                        let them = builder.new_sparse_input(&them, Shape::new(inputs, 1), max_active);
                        let w = builder.new_weights(name, Shape::new(width, inputs), InitSettings::Zeroed);
                        (w, us, them)
                    })
                };
                let threats = slice_of(threat_slice, sides::Side::Threats, sideblock::INPUTS, sideblock::MAX_ACTIVE, "lsw");
                let lines = slice_of(line_slice, sides::Side::Lines, pairs::LINE_FEATURES, pairs::LINE_MAX, "lcw");
                // With --empty-slice, family E's inputs into the neurons between family L's and line control's.
                let empties =
                    slice_of(empty_slice, sides::Side::Empty, squares::EMPTY_CONTROL_FEATURES, squares::EMPTY_CONTROL_MAX, "esw");
                // With --pawn-slice, the pawn predicates into the neurons after line control's.
                let pawn_cols = slice_of(pawn_slice, sides::Side::Pawns, pawns::PAWN_FEATURES, pawns::PAWN_MAX, "psw");
                // The first half: each slice's neurons with its inputs' columns added, then the rest, each clipped.
                let first = |input, view: usize| {
                    let mut at = 0;
                    let mut parts = Vec::new();
                    for (width, slice) in [(threat_slice, threats), (empty_slice, empties), (line_slice, lines), (pawn_slice, pawn_cols)] {
                        if let Some((w, us, them)) = slice {
                            let side = if view == 0 { us } else { them };
                            parts.push((l0.slice(at, at + width).forward(input) + w.matmul(side)).crelu());
                            at += width;
                        }
                    }
                    parts.push(l0.slice(at, hidden / 2).forward(input).crelu());
                    let mut x = parts[0];
                    for p in &parts[1..] {
                        x = x.concat(*p);
                    }
                    x
                };
                let stm = first(stm_inputs, 0) * ft(stm_inputs, hidden / 2, hidden);
                let ntm = first(ntm_inputs, 1) * ft(ntm_inputs, hidden / 2, hidden);
                let z1 = w1.forward(stm.concat(ntm)).select(output_buckets);
                let h1 = if quadratic {
                    let c = z1.crelu();
                    let products = c.slice_rows(0, l1 / 2) * c.slice_rows(l1 / 2, l1);
                    c.concat(z1.screlu()).concat(products)
                } else if linear {
                    z1.crelu().concat(z1.screlu())
                } else if leak > 0.0 {
                    z1.leaky_screlu(leak)
                } else {
                    z1.screlu()
                };
                let h2 = w2.forward(h1).select(output_buckets).screlu();
                let out = w3.forward(h2).select(output_buckets);
                with_side(builder, out, output_buckets, nob, material, frozen_material, threat_block)
            });
        set_adamw!(trainer, args, "l0w": true, false; "l0f": true, false; "l0b": false, false;
            "l1w": false, true; "l1b": false, true; "l2w": false, true; "l2b": false, true;
            "l3w": false, true; "l3b": false, true);
        frozen_params!(trainer, frozen);
        material_setup!(trainer, args);
        run!(trainer, args, args.queue, frozen.clone());
    }};
}

// The pairwise multi-layer network with extra feature sets (the author,
// 2026-10-18: the bare king state with the pawn predicates carrying the
// shelter, on the leader's layers): the inputs as train_extras lays them out
// (a factoriser block of 768 first, shared by the piece inputs, folded into
// them at save), the later layers as train_multi's. The factoriser block
// starts as train_multi's factoriser does (normal, sd sqrt(2 / 768)), not at
// bullet's scale for all the affine's inputs, which left the pairwise layers
// nothing to learn from (2026-10-15).
macro_rules! train_multi_extras {
    ($args:expr, $base:expr, $mirrored:expr, $ob:literal, $l1:expr, $l2:expr) => {{
        train_multi_extras!($args, $base, $mirrored, MaterialCount::<$ob>, $ob, $l1, $l2)
    }};
    // Other output buckets ($outputs, $nob of them): the endgame types after the material buckets.
    ($args:expr, $base:expr, $mirrored:expr, $outputs:expr, $nob:expr, $l1:expr, $l2:expr) => {{
        let args: &Args = $args;
        let hidden = args.hidden;
        let base = $base;
        let base_inputs = base.num_inputs();
        // With --pawn-slice the predicates' side-input set beside the extras (test 187's combination, 11-09): the
        // only side set this path takes; without it, no side sets, the inputs as before.
        let pawn_slice = args.pawn_slice;
        assert!(pawn_slice % 32 == 0 && pawn_slice < hidden / 2, "--pawn-slice: a multiple of 32, under hidden / 2");
        let inputs = sides::WithSides {
            base: extras(args, base, $mirrored, true),
            material: false, threats: false, lines: false, empty: false,
            pawns: pawn_slice > 0,
            mirrored: $mirrored,
        };
        let total = inputs.num_inputs();
        // The predicates' factoriser (pawns.rs), the last block: folded into their per-square weights.
        let pf = if inputs.base.pawns && inputs.base.pawn_factorised { pawns::PAWN_FACTORISER } else { 0 };
        // Family A's factoriser (test 204), the last block, after the predicates': folded into its per-square weights.
        let af = inputs.base.attack_factor_size();
        let attack_bits = inputs.base.attack_states;
        let attack_at = inputs.base.attack_offset();
        let (l1, l2): (usize, usize) = ($l1, $l2);
        let nob: usize = $nob;
        assert!(!args.quadratic, "--quadratic: not with extra inputs yet");
        let leak = args.leak;
        let l1_bias = args.l1_bias;
        assert!(!args.linear, "--linear: not with extra inputs yet");
        // A frozen-base run from a layered base (warm.rs map_layered): the extras' columns trainable, the
        // base's first layer as it was; the later layers too with --train-output.
        let frozen = frozen_base(args, &[
            ("l0w", hidden, total * hidden),
            ("l0b", hidden, hidden),
            ("l1w", nob * l1, nob * l1 * hidden),
            ("l1b", nob * l1, nob * l1),
            ("l2w", nob * l2, nob * l2 * l1),
            ("l2b", nob * l2, nob * l2),
            ("l3w", nob, nob * l2),
            ("l3b", nob, nob),
        ]);
        let (f0, f2, f3, f4) = (frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone());
        let (f5, f6, f7, f8) = (frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone());
        let mut trainer = ValueTrainerBuilder::default()
            .maybe_datapoint_weight_function(weights::getter())
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(inputs)
            .output_buckets($outputs)
            .save_format(&[
                SavedFormat::id("l0w")
                    .transform(move |_store, weights| {
                        let weights = effective(&f0, "l0w", &weights);
                        let h = weights.len() / total;
                        let shared = total - af - pf;
                        let attack_shared = total - af;
                        (0..(total - 768 - pf - af) * h)
                            .map(|e| {
                                let (j, i) = (e / h, e % h);
                                let own = weights[(768 + j) * h + i];
                                if j < base_inputs {
                                    own + weights[(j % 768) * h + i]
                                } else if pf > 0 && j < base_inputs + pawns::PAWN_FEATURES {
                                    // (predicate x 2 + colour) x 64 + square: its predicate and colour's shared weight
                                    own + weights[(shared + (j - base_inputs) / 64) * h + i]
                                } else if af > 0 && j >= attack_at && j < attack_at + squares::attack_size(attack_bits) {
                                    // family A: its state's shared weight
                                    own + weights[(attack_shared + squares::attack_factor(attack_bits, j - attack_at)) * h + i]
                                } else {
                                    own
                                }
                            })
                            .collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").transform(move |_, w| effective(&f2, "l0b", &w)).round().quantise::<i16>(QA),
                SavedFormat::id("l1w").transform(move |_, w| effective(&f3, "l1w", &w)).transpose(),
                SavedFormat::id("l1b").transform(move |_, w| effective(&f4, "l1b", &w)),
                SavedFormat::id("l2w").transform(move |_, w| effective(&f5, "l2w", &w)).transpose(),
                SavedFormat::id("l2b").transform(move |_, w| effective(&f6, "l2b", &w)),
                SavedFormat::id("l3w").transform(move |_, w| effective(&f7, "l3w", &w)).transpose(),
                SavedFormat::id("l3b").transform(move |_, w| effective(&f8, "l3b", &w)),
            ].into_iter().chain(material_formats(None, 0, 0, 0, 0, pawn_slice)).collect::<Vec<_>>())
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let mut l0 = builder.new_affine("l0", total, hidden);
                l0.weights = freeze_node(builder, &frozen, "l0w", l0.weights, Shape::new(hidden, total));
                l0.bias = freeze_node(builder, &frozen, "l0b", l0.bias, Shape::new(hidden, 1));
                let mut w1 = l1_affine(builder, hidden, nob * l1, l1_bias);
                w1.weights = freeze_node(builder, &frozen, "l1w", w1.weights, Shape::new(nob * l1, hidden));
                w1.bias = freeze_node(builder, &frozen, "l1b", w1.bias, Shape::new(nob * l1, 1));
                let mut w2 = builder.new_affine("l2", l1, nob * l2);
                w2.weights = freeze_node(builder, &frozen, "l2w", w2.weights, Shape::new(nob * l2, l1));
                w2.bias = freeze_node(builder, &frozen, "l2b", w2.bias, Shape::new(nob * l2, 1));
                let mut w3 = builder.new_affine("l3", l2, nob);
                w3.weights = freeze_node(builder, &frozen, "l3w", w3.weights, Shape::new(nob, l2));
                w3.bias = freeze_node(builder, &frozen, "l3b", w3.bias, Shape::new(nob, 1));
                let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
                // With --pawn-slice the predicates into the first neurons of the first half, before their
                // activation, as train_multi's slices (weights from zero: the net starts as the one without).
                let pawn_cols = (pawn_slice > 0).then(|| {
                    let (us, them) = sides::names(0);
                    let us = builder.new_sparse_input(&us, Shape::new(pawns::PAWN_FEATURES, 1), pawns::PAWN_MAX);
                    let them = builder.new_sparse_input(&them, Shape::new(pawns::PAWN_FEATURES, 1), pawns::PAWN_MAX);
                    let w = builder.new_weights("psw", Shape::new(pawn_slice, pawns::PAWN_FEATURES), InitSettings::Zeroed);
                    (w, us, them)
                });
                let first = |input, view: usize| match pawn_cols {
                    Some((w, us, them)) => {
                        let side = if view == 0 { us } else { them };
                        (l0.slice(0, pawn_slice).forward(input) + w.matmul(side)).crelu().concat(ft(input, pawn_slice, hidden / 2))
                    }
                    None => ft(input, 0, hidden / 2),
                };
                let stm = first(stm_inputs, 0) * ft(stm_inputs, hidden / 2, hidden);
                let ntm = first(ntm_inputs, 1) * ft(ntm_inputs, hidden / 2, hidden);
                let z1 = w1.forward(stm.concat(ntm)).select(output_buckets);
                let h1 = if leak > 0.0 { z1.leaky_screlu(leak) } else { z1.screlu() };
                let h2 = w2.forward(h1).select(output_buckets).screlu();
                w3.forward(h2).select(output_buckets)
            });
        if args.init.is_none() {
            std::fs::create_dir_all(&args.out).ok();
            warm::renormal_prefix(&mut trainer.optimiser, "l0w", 768 * hidden, (2.0f32 / 768.0).sqrt(), &args.out);
        }
        // Factoriser and piece weights add up at save: clip each tighter.
        set_adamw!(trainer, args, "l0w": true, false; "l0b": false, false;
            "l1w": false, true; "l1b": false, true; "l2w": false, true; "l2b": false, true;
            "l3w": false, true; "l3b": false, true);
        frozen_params!(trainer, frozen);
        // Up to 304 active inputs a position: a long queue of batches fills the GPU.
        run!(trainer, args, args.queue.min(8), frozen.clone());
    }};
}

fn train_flat(args: &Args) {
    assert!(!args.ramps, "--ramps: with output buckets (--output-buckets 8)");
    let hidden = args.hidden;
    let mut trainer = ValueTrainerBuilder::default()
            .maybe_datapoint_weight_function(weights::getter())
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0 = builder.new_affine("l0", 768, hidden);
            let l1 = builder.new_affine("l1", 2 * hidden, 1);
            let stm = l0.forward(stm_inputs).screlu();
            let ntm = l0.forward(ntm_inputs).screlu();
            l1.forward(stm.concat(ntm))
        });
    set_adamw!(trainer, args, "l0w": false, false; "l0b": false, false; "l1w": false, true; "l1b": false, true);
    run!(trainer, args);
}

// Piece inputs `$base` (mirrored or not) with the extra feature sets after
// them (pawn predicates, knight pairs: pawns.rs, pairs.rs), `$ob` outputs.
// The factoriser is an input block of its own (768 inputs first, the rest
// shifted after them; pawns.rs), shared by the piece inputs only, and folded
// into them at save.
macro_rules! train_extras {
    ($args:expr, $base:expr, $mirrored:expr, $ob:literal) => {{
        train_extras!($args, $base, $mirrored, MaterialCount::<$ob>, $ob)
    }};
    ($args:expr, $base:expr, $mirrored:expr, $outputs:expr, $nob:expr) => {{
        let args: &Args = $args;
        let hidden = args.hidden;
        let base = $base;
        let base_inputs = base.num_inputs();
        let inputs = extras(args, base, $mirrored, true);
        let total = inputs.num_inputs();
        let nob: usize = $nob;
        assert!(!args.ramps, "--ramps: not with extra inputs yet");
        let frozen = frozen_base(args, &[
            ("l0w", hidden, total * hidden),
            ("l0b", hidden, hidden),
            ("l1w", nob, 2 * hidden * nob),
            ("l1b", nob, nob),
        ]);
        let (f0, f1, f2, f3) = (frozen.clone(), frozen.clone(), frozen.clone(), frozen.clone());
        let mut trainer = ValueTrainerBuilder::default()
            .maybe_datapoint_weight_function(weights::getter())
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(inputs)
            .output_buckets($outputs)
            .save_format(&[
                SavedFormat::id("l0w")
                    .transform(move |_store, weights| {
                        let weights = effective(&f0, "l0w", &weights);
                        let h = weights.len() / total;
                        (0..(total - 768) * h)
                            .map(|e| {
                                let (j, i) = (e / h, e % h);
                                let own = weights[(768 + j) * h + i];
                                if j < base_inputs { own + weights[(j % 768) * h + i] } else { own }
                            })
                            .collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").transform(move |_, w| effective(&f1, "l0b", &w)).round().quantise::<i16>(QA),
                SavedFormat::id("l1w").transform(move |_, w| effective(&f2, "l1w", &w)).round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").transform(move |_, w| effective(&f3, "l1b", &w)).round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let mut l0 = builder.new_affine("l0", total, hidden);
                l0.weights = freeze_node(builder, &frozen, "l0w", l0.weights, Shape::new(hidden, total));
                l0.bias = freeze_node(builder, &frozen, "l0b", l0.bias, Shape::new(hidden, 1));
                let mut l1 = builder.new_affine("l1", 2 * hidden, nob);
                l1.weights = freeze_node(builder, &frozen, "l1w", l1.weights, Shape::new(nob, 2 * hidden));
                l1.bias = freeze_node(builder, &frozen, "l1b", l1.bias, Shape::new(nob, 1));
                let stm = l0.forward(stm_inputs).screlu();
                let ntm = l0.forward(ntm_inputs).screlu();
                l1.forward(stm.concat(ntm)).select(output_buckets)
            });
        // Factoriser and piece weights add up at save: clip each tighter.
        set_adamw!(trainer, args, "l0w": true, false; "l0b": false, false; "l1w": false, true; "l1b": false, true);
        frozen_params!(trainer, frozen);
        // Up to 304 active inputs a position: a long queue of batches fills
        // the GPU.
        run!(trainer, args, args.queue.min(8), frozen.clone());
    }};
}

// Debugging: a position's active inputs, both views (side to move's first),
// sorted, to compare with the engine's (UCI command nnueinputs).
fn print_inputs<I: SparseInputType<RequiredDataType = ChessBoard>>(inputs: &I, fen: &str) {
    let board = kingstate::parse(&format!("{fen} | 0 | 0.5")).expect("bad FEN");
    let (mut stm, mut ntm) = (Vec::new(), Vec::new());
    inputs.map_features(&board, |s, n| {
        stm.push(s);
        ntm.push(n);
    });
    stm.sort_unstable();
    ntm.sort_unstable();
    let join = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
    println!("stm {}\nntm {}", join(&stm), join(&ntm));
}

fn print_all<I: SparseInputType<RequiredDataType = ChessBoard> + Copy>(args: &Args, base: I, mirrored: bool) {
    for fen in &args.print_features {
        if args.any_extras() {
            print_inputs(&extras(args, base, mirrored, false), fen);
        } else {
            print_inputs(&base, fen);
        }
        // The output bucket, as the engine's nnueinputs prints it.
        let board = kingstate::parse(&format!("{fen} | 0 | 0.5")).expect("bad FEN");
        let n = args.output_buckets;
        let bucket = match (args.output_kingstate, args.output_endgame) {
            (false, false) => kingstate::material_bucket(&board, n),
            (true, false) => kingstate::material_bucket(&board, n) * 3 + kingstate::stm_shelter(&board),
            (ks, true) => {
                let others = if ks { n * 3 } else { n };
                match endgame::endgame_type(&board) {
                    Some(t) => others + t,
                    None if ks => kingstate::material_bucket(&board, n) * 3 + kingstate::stm_shelter(&board),
                    None => kingstate::material_bucket(&board, n),
                }
            }
        };
        println!("bucket {bucket}");
        if args.material.is_some() {
            material::print(fen);
        }
        if args.line_slice > 0 {
            pairs::print_lines(fen, mirrored);
        }
        if args.empty_slice > 0 {
            squares::print_empty(fen, mirrored);
        }
        if args.pawn_slice > 0 {
            pawns::print_slice(fen, mirrored);
        }
        if args.threat_block > 0 || args.threat_slice > 0 {
            sideblock::print(fen, mirrored);
        }
    }
}

// The coverage report (coverage.rs) for the architecture the flags describe,
// the same input types training would use (the plain flat net unmirrored).
fn coverage_run<B: SparseInputType<RequiredDataType = ChessBoard>>(args: &Args, base: B, mirrored: bool, blocks: usize) {
    let o = coverage::Options {
        path: stream::first_file(&args.data[0]),
        limit: args.coverage.unwrap_or(0),
        blocks,
        output_buckets: args.output_buckets,
        output_kingstate: args.output_kingstate,
        output_endgame: args.output_endgame,
        steps: (args.superbatches * args.batches * args.batch_size) as u64,
        starved: args.starved,
        dump: args.coverage_dump.clone(),
    };
    if args.any_extras() {
        coverage::report(&extras(args, base, mirrored, false), &o);
    } else {
        coverage::report(&base, &o);
    }
}

fn main() {
    let args = parse_args();
    if let Some(path) = &args.position_weights {
        weights::load(path);
    }
    if let Some((input, output)) = &args.convert {
        kingstate::convert(input, output);
        return;
    }
    if let Some(n) = args.stream_check {
        stream::check(&args.data, args.chunk, args.shuffle_mb, args.seed, n);
        return;
    }
    let flat_mirrored = [0usize; 32];
    if args.coverage.is_some() {
        match args.buckets.as_str() {
            "flat" if !args.any_extras() && args.output_buckets == 1 && !args.output_kingstate && !args.output_endgame => {
                coverage_run(&args, Chess768, false, 1)
            }
            "flat" => coverage_run(&args, ChessBucketsMirrored::new(flat_mirrored), true, 1),
            "seven" => coverage_run(&args, ChessBucketsMirrored::new(SEVEN), true, get_num_buckets(&SEVEN)),
            "ten" => coverage_run(&args, ChessBucketsMirrored::new(TEN), true, get_num_buckets(&TEN)),
            "eleven" => coverage_run(&args, ChessBucketsMirrored::new(ELEVEN), true, get_num_buckets(&ELEVEN)),
            "seven-queens" => coverage_run(&args, seven_queens(), true, 2 * get_num_buckets(&SEVEN)),
            "seven-kings" => coverage_run(&args, seven_kings(), true, kings::REGIONS * get_num_buckets(&SEVEN)),
            "seven-unmirrored" => {
                coverage_run(&args, ChessBuckets::new(SEVEN_UNMIRRORED), false, get_num_buckets(&SEVEN_UNMIRRORED))
            }
            "kingstate" | "kinglocation" | "kingstate12" | "kingstate8" => {
                let k = kingstate::KingStateBuckets::named(&args.buckets);
                coverage_run(&args, k, true, k.blocks())
            }
            b => panic!("unsupported: --buckets {b}"),
        }
        return;
    }
    if !args.print_features.is_empty() {
        match args.buckets.as_str() {
            "flat" => print_all(&args, ChessBucketsMirrored::new(flat_mirrored), true),
            "seven" => print_all(&args, ChessBucketsMirrored::new(SEVEN), true),
            "ten" => print_all(&args, ChessBucketsMirrored::new(TEN), true),
            "eleven" => print_all(&args, ChessBucketsMirrored::new(ELEVEN), true),
            "seven-queens" => print_all(&args, seven_queens(), true),
            "seven-kings" => print_all(&args, seven_kings(), true),
            "seven-unmirrored" => print_all(&args, ChessBuckets::new(SEVEN_UNMIRRORED), false),
            "kingstate" | "kinglocation" | "kingstate12" | "kingstate8" => {
                print_all(&args, kingstate::KingStateBuckets::named(&args.buckets), true)
            }
            b => panic!("unsupported: --buckets {b}"),
        }
        return;
    }
    assert!(!args.pawn_factoriser || (args.layers.is_some() && args.pawns), "--pawn-factoriser: with --pawns and --layers only");
    assert!(args.attack_states == 0 || args.layers.is_some(), "--attack-states: with --layers only (its factoriser is folded in that path)");
    if args.material_only {
        train_material(&args);
        return;
    }
    // The pawn slice alone with --layers and full-width extras: train_multi_extras takes it (below).
    let pawn_slice_with_extras = args.pawn_slice > 0 && args.layers.is_some() && args.any_extras() && args.material.is_none()
        && args.threat_block == 0 && args.threat_slice == 0 && args.line_slice == 0 && args.empty_slice == 0;
    if (args.material.is_some() || args.threat_block > 0 || args.threat_slice > 0 || args.line_slice > 0 || args.empty_slice > 0
        || args.pawn_slice > 0) && !pawn_slice_with_extras
    {
        // The side networks beside the main network, any combination of them (sides.rs): the material network,
        // family L's side block (with --layers). The production shapes only, without
        // extras, so far.
        assert!(
            !args.any_extras() && !args.output_kingstate && !args.output_endgame,
            "--material / --threat-block: no extras or other output buckets yet"
        );
        let (m, t) = (args.material.is_some(), args.threat_block > 0 || args.threat_slice > 0);
        let (l, e, p) = (args.line_slice > 0, args.empty_slice > 0, args.pawn_slice > 0);
        let flat = sides::WithSides { base: ChessBucketsMirrored::new(flat_mirrored), material: m, threats: t, lines: l, empty: e, pawns: p, mirrored: true };
        let seven = sides::WithSides { base: ChessBucketsMirrored::new(SEVEN), material: m, threats: t, lines: l, empty: e, pawns: p, mirrored: true };
        let queens = sides::WithSides { base: seven_queens(), material: m, threats: t, lines: l, empty: e, pawns: p, mirrored: true };
        let eleven = sides::WithSides { base: ChessBucketsMirrored::new(ELEVEN), material: m, threats: t, lines: l, empty: e, pawns: p, mirrored: true };
        match (args.layers, args.buckets.as_str(), args.output_buckets) {
            (Some((l1, l2)), "seven", 8) => train_multi!(&args, seven, get_num_buckets(&SEVEN), 8, l1, l2),
            (Some((l1, l2)), "seven-queens", 8) => train_multi!(&args, queens, 2 * get_num_buckets(&SEVEN), 8, l1, l2),
            (Some((l1, l2)), "eleven", 8) => train_multi!(&args, eleven, get_num_buckets(&ELEVEN), 8, l1, l2),
            (Some((l1, l2)), "flat", 8) => train_multi!(&args, flat, 1, 8, l1, l2),
            (None, "flat", 8) => train_bucketed!(&args, flat, 1, 8),
            (None, "seven", 8) => train_bucketed!(&args, seven, get_num_buckets(&SEVEN), 8),
            (l, b, o) => panic!("--material / --threat-block: not with --layers {l:?} --buckets {b} --output-buckets {o}"),
        }
        return;
    }
    if let Some((l1, l2)) = args.layers {
        if args.output_endgame || args.output_kingstate {
            // The endgame types' output buckets under later layers (the author, 2026-10-18); since 11-08 (test 187's
            // combination) with eleven king buckets and the full-width extras too.
            assert!(args.output_endgame && !args.output_kingstate, "with --layers: --output-endgame, not --output-kingstate");
            let eg = || endgame::EndgameOutput::<8, false>::default();
            match (args.buckets.as_str(), args.output_buckets, args.any_extras()) {
                ("seven", 8, false) => train_multi!(&args, ChessBucketsMirrored::new(SEVEN), get_num_buckets(&SEVEN), eg(), 8 + 3, l1, l2),
                ("eleven", 8, false) => {
                    train_multi!(&args, ChessBucketsMirrored::new(ELEVEN), get_num_buckets(&ELEVEN), eg(), 8 + 3, l1, l2)
                }
                ("seven", 8, true) => train_multi_extras!(&args, ChessBucketsMirrored::new(SEVEN), true, eg(), 8 + 3, l1, l2),
                ("eleven", 8, true) => train_multi_extras!(&args, ChessBucketsMirrored::new(ELEVEN), true, eg(), 8 + 3, l1, l2),
                (b, o, x) => panic!("unsupported with --layers --output-endgame: --buckets {b} --output-buckets {o} (extras {x})"),
            }
            return;
        }
        if args.any_extras() {
            assert!(!args.output_kingstate && !args.output_endgame, "not with --layers and extra inputs");
            match (args.buckets.as_str(), args.output_buckets) {
                ("flat", 8) => train_multi_extras!(&args, ChessBucketsMirrored::new(flat_mirrored), true, 8, l1, l2),
                ("seven", 8) => train_multi_extras!(&args, ChessBucketsMirrored::new(SEVEN), true, 8, l1, l2),
                ("seven-queens", 8) => train_multi_extras!(&args, seven_queens(), true, 8, l1, l2),
                ("seven-kings", 8) => train_multi_extras!(&args, seven_kings(), true, 8, l1, l2),
                ("eleven", 8) => train_multi_extras!(&args, ChessBucketsMirrored::new(ELEVEN), true, 8, l1, l2),
                ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8) => {
                    train_multi_extras!(&args, kingstate::KingStateBuckets::named(&args.buckets), true, 8, l1, l2)
                }
                (b, o) => panic!("unsupported with --layers and extra inputs: --buckets {b} --output-buckets {o}"),
            }
            return;
        }
        match (args.buckets.as_str(), args.output_buckets) {
            ("flat", 1) => train_multi!(&args, ChessBucketsMirrored::new(flat_mirrored), 1, 1, l1, l2),
            ("flat", 8) => train_multi!(&args, ChessBucketsMirrored::new(flat_mirrored), 1, 8, l1, l2),
            ("seven", 1) => train_multi!(&args, ChessBucketsMirrored::new(SEVEN), get_num_buckets(&SEVEN), 1, l1, l2),
            ("seven", 8) => train_multi!(&args, ChessBucketsMirrored::new(SEVEN), get_num_buckets(&SEVEN), 8, l1, l2),
            ("ten", 8) => train_multi!(&args, ChessBucketsMirrored::new(TEN), get_num_buckets(&TEN), 8, l1, l2),
            ("eleven", 8) => train_multi!(&args, ChessBucketsMirrored::new(ELEVEN), get_num_buckets(&ELEVEN), 8, l1, l2),
            ("seven-queens", 8) => train_multi!(&args, seven_queens(), 2 * get_num_buckets(&SEVEN), 8, l1, l2),
            ("seven-kings", 8) => train_multi!(&args, seven_kings(), kings::REGIONS * get_num_buckets(&SEVEN), 8, l1, l2),
            // King labels and the unmirrored buckets under later layers (the author, 2026-10-17: the first layer's
            // block is chosen by king state or square; the later layers don't care which; engine and packer
            // already read the pair; tools/nnue/check-nets.sh holds each to the engine's evaluation).
            ("seven-unmirrored", 8) => train_multi!(
                &args,
                ChessBuckets::new(SEVEN_UNMIRRORED),
                get_num_buckets(&SEVEN_UNMIRRORED),
                8,
                l1,
                l2
            ),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8) => {
                let kst = kingstate::KingStateBuckets::named(&args.buckets);
                let blocks = kst.blocks();
                train_multi!(&args, kst, blocks, 8, l1, l2)
            }
            (b, o) => panic!("unsupported with --layers: --buckets {b} --output-buckets {o}"),
        }
        return;
    }
    let flat = ChessBucketsMirrored::new(flat_mirrored);
    let seven = ChessBucketsMirrored::new(SEVEN);
    let kst = kingstate::KingStateBuckets::named(&args.buckets);
    let (ks, eg) = (args.output_kingstate, args.output_endgame);
    if args.any_extras() && (ks || eg) {
        type Ks = kingstate::KingStateOutput<8>;
        type Eg = endgame::EndgameOutput<8, false>;
        type EgKs = endgame::EndgameOutput<8, true>;
        match (args.buckets.as_str(), args.output_buckets, ks, eg) {
            ("flat", 8, true, false) => train_extras!(&args, flat, true, Ks::default(), 24),
            ("seven", 8, true, false) => train_extras!(&args, seven, true, Ks::default(), 24),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, true, false) => train_extras!(&args, kst, true, Ks::default(), 24),
            ("flat", 8, false, true) => train_extras!(&args, flat, true, Eg::default(), 11),
            ("seven", 8, false, true) => train_extras!(&args, seven, true, Eg::default(), 11),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, false, true) => train_extras!(&args, kst, true, Eg::default(), 11),
            ("flat", 8, true, true) => train_extras!(&args, flat, true, EgKs::default(), 27),
            ("seven", 8, true, true) => train_extras!(&args, seven, true, EgKs::default(), 27),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, true, true) => train_extras!(&args, kst, true, EgKs::default(), 27),
            (b, o, k, e) => panic!("unsupported: --buckets {b} --output-buckets {o} --output-kingstate {k} --output-endgame {e}"),
        }
        return;
    }
    if args.any_extras() {
        match (args.buckets.as_str(), args.output_buckets) {
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8) => train_extras!(&args, kst, true, 8),
            ("flat", 1) => train_extras!(&args, ChessBucketsMirrored::new(flat_mirrored), true, 1),
            ("flat", 8) => train_extras!(&args, ChessBucketsMirrored::new(flat_mirrored), true, 8),
            ("seven", 1) => train_extras!(&args, ChessBucketsMirrored::new(SEVEN), true, 1),
            ("seven", 8) => train_extras!(&args, ChessBucketsMirrored::new(SEVEN), true, 8),
            ("ten", 1) => train_extras!(&args, ChessBucketsMirrored::new(TEN), true, 1),
            ("ten", 8) => train_extras!(&args, ChessBucketsMirrored::new(TEN), true, 8),
            ("seven-unmirrored", 1) => train_extras!(&args, ChessBuckets::new(SEVEN_UNMIRRORED), false, 1),
            ("seven-unmirrored", 8) => train_extras!(&args, ChessBuckets::new(SEVEN_UNMIRRORED), false, 8),
            (b, o) => panic!("unsupported: --buckets {b} --output-buckets {o}"),
        }
        return;
    }
    if args.buckets.starts_with("king") || ks || eg {
        type Ks = kingstate::KingStateOutput<8>;
        type Eg = endgame::EndgameOutput<8, false>;
        type EgKs = endgame::EndgameOutput<8, true>;
        let (ksn, sevenn) = (kst.blocks(), get_num_buckets(&SEVEN));
        match (args.buckets.as_str(), args.output_buckets, ks, eg) {
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, false, false) => train_bucketed!(&args, kst, ksn, 8),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, true, false) => train_bucketed!(&args, kst, ksn, Ks::default(), 24),
            ("flat", 8, true, false) => train_bucketed!(&args, flat, 1, Ks::default(), 24),
            ("seven", 8, true, false) => train_bucketed!(&args, seven, sevenn, Ks::default(), 24),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, false, true) => train_bucketed!(&args, kst, ksn, Eg::default(), 11),
            ("flat", 8, false, true) => train_bucketed!(&args, flat, 1, Eg::default(), 11),
            ("seven", 8, false, true) => train_bucketed!(&args, seven, sevenn, Eg::default(), 11),
            ("kingstate" | "kinglocation" | "kingstate12" | "kingstate8", 8, true, true) => train_bucketed!(&args, kst, ksn, EgKs::default(), 27),
            ("flat", 8, true, true) => train_bucketed!(&args, flat, 1, EgKs::default(), 27),
            ("seven", 8, true, true) => train_bucketed!(&args, seven, sevenn, EgKs::default(), 27),
            (b, o, k, e) => panic!("unsupported: --buckets {b} --output-buckets {o} --output-kingstate {k} --output-endgame {e}"),
        }
        return;
    }
    match (args.buckets.as_str(), args.output_buckets) {
        ("flat", 1) => train_flat(&args),
        ("flat", 8) => train_bucketed!(&args, ChessBucketsMirrored::new(flat_mirrored), 1, 8),
        ("seven", 1) => train_bucketed!(&args, ChessBucketsMirrored::new(SEVEN), get_num_buckets(&SEVEN), 1),
        ("seven", 8) => train_bucketed!(&args, ChessBucketsMirrored::new(SEVEN), get_num_buckets(&SEVEN), 8),
        ("ten", 1) => train_bucketed!(&args, ChessBucketsMirrored::new(TEN), get_num_buckets(&TEN), 1),
        ("ten", 8) => train_bucketed!(&args, ChessBucketsMirrored::new(TEN), get_num_buckets(&TEN), 8),
        ("seven-unmirrored", 1) => train_bucketed!(
            &args,
            ChessBuckets::new(SEVEN_UNMIRRORED),
            get_num_buckets(&SEVEN_UNMIRRORED),
            1
        ),
        ("seven-unmirrored", 8) => train_bucketed!(
            &args,
            ChessBuckets::new(SEVEN_UNMIRRORED),
            get_num_buckets(&SEVEN_UNMIRRORED),
            8
        ),
        (b, o) => panic!("unsupported: --buckets {b} --output-buckets {o}"),
    }
}
