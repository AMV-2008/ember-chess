# Ember

Version 0.6.3 (network: net4g, trained on 106M self-play positions, 15% result / 85% score;
about +60 Elo over 0.6.2 in a 1,200-game test at 25k nodes per move).

A UCI chess engine written in Rust, with an NNUE (neural network) evaluation.

- Board: bitboards with magic move generation, copy-make.
- Search: iterative deepening, aspiration windows, PVS, transposition table, null-move
  pruning, reverse futility pruning, late move reductions/pruning, futility pruning,
  SEE pruning, internal iterative reductions, singular extensions, check extensions.
- Move ordering: TT move, MVV + capture history, killers, history and continuation history.
- Evaluation: 768 -> 256x2 -> 1 SCReLU network (embedded), with a pawn-structure
  correction history; trained on Ember's own self-play games.

## Build

    cargo build --release
    # faster on modern CPUs:
    RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release

## Commands (besides UCI)

    ember bench 13                 node-count fingerprint + speed
    ember perftsuite 4             move generator test
    ember datagen OUT GAMES THREADS NODES [openings.txt]   self-play training data
    ember train OUT.nnue EPOCHS LAMBDA DATA... [--val FILES]   train a network (CPU)
    ember datastats DATA... [--ref DATA...]                 check training data
    ember importnet raw.bin OUT.nnue                        convert a bullet (GPU) network

## GitHub Actions

- **Match test**: builds two versions and plays them against each other on several
  runners, then reports the Elo difference. Optional network URLs let it compare networks.
- **Generate data**: self-play training data on several runners (saved as artifacts).
- **Publish data**: copies a Generate data run's files into a public release, so any machine
  can download them.

## GPU training

`cloud/kaggle-gpu-train.py` trains Ember's network with bullet on an NVIDIA GPU (Kaggle or
Lightning AI) and converts the result with `ember importnet`. The GPU and CPU trainers give
equal-strength networks on the same data (4,800-game test: -1.2 Elo, 95% -8.8..+6.4).

Both only run when started by hand.
