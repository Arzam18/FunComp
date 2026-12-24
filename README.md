# FunComp

A UCI chess engine written in C++23 from the ground up: an NNUE evaluation
trained only on FunComp's own games and labels, and an alpha-beta search in
which every feature was proven in games before it was kept. Version 3.2 is
estimated at about **3700 on the CCRL Blitz scale** (3706 ± 6 in a
single-threaded gauntlet on my hardware, not an official CCRL rating), about
40 above 3.1 measured the same way (CCRL lists 3.1 at 3655).

## Features

- **Network:** 768 piece-square inputs in 22 blocks (11 by king square,
  each with and without queens on the board); 1,024 hidden values a side,
  clipped and multiplied pairwise; then 1,024 → 32 → 32 → 1, chosen from 11
  output buckets (8 by material, 3 by endgame type). Built into the binary.
- **Training:** 14.1 billion positions of FunComp's own self-play in seven
  rounds, scored by FunComp's own search and blended with the games'
  results. Openings from random plies, Chess324 and the Lichess open
  database (as starting positions only). No other engine's games,
  evaluations or networks were used.
- **Search:** principal variation search with aspiration windows,
  quiescence, null move, ProbCut, futility and late move pruning, late move
  reductions, singular extensions, history and correction tables, Lazy SMP.
  Every margin lives in `src/params.h`, tuned by SPSA.
- **Time and tablebases:** time management by how settled the search is;
  pondering; Syzygy probes in the search and DTZ at the root.

## Using FunComp

Load it in any UCI GUI or match runner. Each binary has the network inside:

| Binary | For |
| --- | --- |
| `funcomp-3.2-x86-64-v4-vnni.exe` | x86-64 with AVX-512 VNNI (AMD Zen 4 and later; Intel Ice Lake to Rocket Lake, Xeons since Cascade Lake): about 3% faster than v3 |
| `funcomp-3.2-x86-64-v3.exe` | x86-64 with AVX2 (Intel Haswell, AMD Zen and later): the faster one elsewhere |
| `funcomp-3.2-x86-64.exe` | any 64-bit x86 CPU |
| `funcomp-3.2-android-armv8-dotprod` | 64-bit ARM with dot product (most phones since about 2018) |
| `funcomp-3.2-android-armv8` | any 64-bit ARM (Android 7 or later) |

| Option | Default | |
| --- | --- | --- |
| `Hash` | 64 | MB, 1-4096 |
| `Threads` | 1 | 1-256 |
| `Ponder` | false | |
| `Move Overhead` | 30 | ms kept back per move |
| `SyzygyPath` | | directories, separated by `;` (Windows) or `:` |
| `SyzygyProbeLimit` | 7 | most pieces probed |
| `SyzygyProbeDepth` | 1 | least depth probed at the largest piece count |
| `EvalFile` | `<embedded>` | a `.nnue` path loads another network, `<empty>` the hand-written evaluation of 2.0 |
| `NnueScale` | 165 | the network's output scale: set it for another network |

## Build

With CMake and a C++23 compiler (on Windows, MSYS2 UCRT64):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARCH=x86-64-v3 -DRESEARCH=OFF
cmake --build build -j
ctest --test-dir build
```

`-DARCH=` also takes `x86-64`, `x86-64-v2` (the x86 default), `x86-64-v4`
(add `-DCMAKE_CXX_FLAGS=-mavx512vnni` for VNNI), `armv8-a` and
`armv8.2-a+dotprod`. `bench` (in the engine, or as its first argument)
prints the search's signature: 1340431 nodes with AVX2 or ARM, 1356457
on x86-64 and x86-64-v2 (whose later layers are plain C++).

`tools/` holds the testing scripts (SPRT, SPSA, gauntlets, the clone check;
each documents itself) and the trainer, `tools/trainer`.

## How FunComp was written

FunComp was written with AI tools, specifically Claude Code. Writing
software today is not what it was even a few years ago, and that
deserves saying plainly.

The hypotheses are mine. The roadmap is mine. The testing pipeline is
mine. I've worked to make every piece of code original work, guided by
me. But the people who came before me worked their ideas out by hand,
and I have not. I started in computer chess around 1995, and the first
move generator I ever wrote was in Perl, so I know the difference AI
has made. Writing every line by hand is a craft I haven't spent the
years to hone, and I don't claim the craftsmanship that so many in this
hobby have earned.

What I do have is ideas. Claude helps me turn them into code, test
them, and move through the engineering far faster than I could alone.
My hope is to genuinely contribute to the chess engine
community: alternate approaches to modern problems, proven by results.
I couldn't do that without these tools. And after all, this is FunComp.

## Credits

FunComp's code is its own; its ideas mostly come from decades of published
work by the chess-programming community.

- **Influences.** The Chess Programming Wiki, and Stockfish more than any
  other engine: singular and negative extensions, ProbCut, continuation and
  correction histories, the ttPv flag and upcoming-repetition detection are
  ideas I learned from it and other open-source engines. The
  implementations, their structure and their constants are FunComp's own;
  nothing is copied.
- **NNUE.** Invented by Yu Nasu for shogi and brought to chess by
  Stockfish, whose use of it influenced FunComp's (the pairwise product,
  and skipping zero blocks in the first small layer). FunComp's network,
  features, data and inference code are its own. The trainer is built on
  bullet by Jamie Whiting (MIT licence).
- **Openings.** The Lichess open database (CC0), and Chess324, Larry
  Kaufman's variant (2022), which FunComp's opening generator arrived at
  independently.
- **Hand-written evaluation.** PeSTO's piece-square tables and material
  values, by Ronald Friederich.
- **Tablebases.** Syzygy by Ronald de Man, read through Fathom (basil00,
  Jon Dart; MIT licence, in `third_party/fathom`).
- **Algorithms.** The wiki's gain-array SEE, magic bitboards, Tomasz
  Michniewski's piece values for move ordering, Sebastiano Vigna's
  xorshift64*.
- **Testing.** fastchess; Stefan Pohl's UHO books; OpenBench's SPSA
  schedule. Gauntlet opponents, generously published by their authors:
  Stash (Morgan Houppin), Booot (Alex Morozov), Reckless, Akimbo (Jamie
  Whiting), RubiChess (Andreas Matthies), Seer (Connor McMonigle), Igel
  (V. Medvedev, V. Shcherbyna), Clover (Luca Metehau), PlentyChess
  (Yoshie2000) and Stockfish (the Stockfish developers).

## License

GNU General Public License, version 3: see `LICENSE`.
