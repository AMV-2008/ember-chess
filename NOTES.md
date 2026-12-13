# Ember — project notes

Goal: a ~2600 Elo engine with an aggressive, Patricia-like style. Owner doesn't code;
Claude writes and tests everything. Owner plays it locally on a Windows laptop.

## Status
- Phase 1 (rules + move generation): DONE. Perft suite passes to depth 5/6
  (626M positions), plus hash/FEN/noisy-movegen consistency checks.
- Phase 2 (first playable): v0.1.0 DONE. Iterative deepening alpha-beta, quiescence,
  TT, MVV-LVA/killers/history ordering, check extension, mate-distance pruning,
  repetition/50-move/insufficient-material draws, PeSTO-based tapered eval, UCI.
  ~8M nps on the cloud workspace. Self-play: legal, no time losses.
- v0.2.0 (pulled forward from Phase 4 to fix slowness): PVS, aspiration windows, NMP,
  RFP, LMR, LMP, futility, SEE pruning + SEE-ordered captures, qsearch TT probe.
  New time use: soft = avail/30 + 3/4 inc (<= avail/4), hard = min(3*soft, avail/3),
  no new iteration past soft/2. "Max Think Time" option (default 10 s) caps searches
  with no clock and no movetime (fixes En Croissant depth-limited games hanging).
  Startpos depth 20 in ~9 s (v0.1 stalled around depth 9-10).
  Match v0.2 vs v0.1, 24 games at 4s+0.04s: +23 =1 -0. No illegal moves or time losses.
- User plays in En Croissant (Windows). Its engine search settings: Time/Depth/Nodes/Infinite.
- Phase 3 (testing rig): DONE in workspace.
  - fastchess built at /home/claude/tools/fastchess/fastchess (GitHub source).
  - Books: /home/claude/books/8moves_v3.pgn (balanced), UHO_Lichess_4852_v1.epd.
    (raw.githubusercontent downloads fail; use sparse git clone of official-stockfish/books.)
  - Reference ladder: Stash versions built from git tags, CCRL Blitz ratings:
    13.0.1=1966, 14=2058, 15.3=2173, 17=2296, 19=2473, 20.0.1=2511 (HANGS, don't use),
    21=2713, 25=2933 (from computerchess.org.uk/404 rating_list_all).
  - Patricia 5.1 built from MIT source (/home/claude/engines/patricia), same version as
    the user's exe. Has Skill_Level option (1-21).
  - scripts/sprt.sh NEW OLD [elo0 elo1 tc] ; scripts/rating.py PGN NAME Opp=rating...
  - v0.2 gauntlet (113 games, 8+0.08 vs Stash 13-25): ~2767 CCRL-ish (95% 2687-2847);
    likely optimistic because of the very fast time control.
- v0.3.0: eval adds king safety (attack units on king zone, quadratic, needs >=2 attackers
    + queen), pawn shield/open files at king, mobility, passed/isolated/doubled pawns,
    rook open/semi-open files, bishop pair, tempo. evalcheck (mirror symmetry) passes.
    vs v0.2: +56 =40 -23 in 119 games, ~+99 Elo (95% +49..+153). Values hand-set; tune next.
- v0.4 work (not shipped yet):
  - Eval refactored into one flat parameter table (eval.rs: S pairs, offsets, NUM_PARAMS=563,
    Tracer trait). Defaults reproduce v0.3 exactly (bench 1391241 with new terms off).
  - New endgame terms: passed-pawn free path, own/enemy king distance to square in front,
    rook behind passer (10,20), endgame scale (opposite bishops 64/128; no pawns and
    <= minor up -> 16/128). Untuned except rook-behind.
  - User's En Croissant DB: Ajedrez Data - Correspondence (.duckdb, games table, movedata =
    2 bytes/move: from|0x80 capture|0x40 promo, to|promo<<6 with 0=Q 1=R 2=B 3=N; castling =
    king-to-own-rook). Export: scripts in /home/claude/scripts; data in /home/claude/data.
  - `ember extract`, `ember tune file epochs out [freeze] [lambda]`, `ember evals`, `ember datagen`.
  - Texel on correspondence data FAILED: unfrozen -> mg material collapses (knight down = -37);
    frozen tables + L2 1e-7 -> sane but -30 Elo vs v0.3 (69 games). Data is drawish and players
    resign early. Use self-play data instead (datagen: ~4 games/s/thread at 5000 nodes).
  - Sent user Ember-Datagen-Windows.zip (300k games, NUMBER_OF_PROCESSORS-1 threads,
    appends selfplay-data.txt; ~270MB expected, under the 400MB bridge limit).
- v0.4.0 SHIPPED: eval tuned on 3.56M self-play positions from the user's laptop (datagen,
    random 8-9 ply openings, 5000 nodes/move; 35% W / 37% B / 28% D; 92% unique).
    Unfrozen tune, L2 2e-9 toward defaults (tuned_sp1_reg2.rs; loss 0.0960 -> 0.0934, K=1.2;
    unregularized 0.0930 had wild rare-mobility values; 2e-8 was too strong).
    vs v0.3: +46 =26 -19 in 91 games at 8+0.08, ~+106 Elo (95% +47..+172).
  - datagen now takes an openings file (arg 6): /home/claude/data/openings.txt = 92,730 unique
    positions after 8-14 plies of 1900+ correspondence games; 1-2 random plies added.
    Live status line, SetThreadExecutionState keep-awake, bat uses all threads.
- Opponents built: Stockfish 17.1 (/home/claude/engines/stockfish-17.1; net via sparse git of
    official-stockfish/networks, newer nets are LFS-only and unreachable). Patricia Skill_Level
    table: 17=2500, 18=2650, 19=2800, 20=3000, 21=full.
- v0.4 results at 15+0.15 (Dec 10): SF2600 15.5/16, Patricia L18 10/16, SF2900 5/10,
    Patricia L19 4/10, Patricia L20 1.5/10, SF3190 1/10, Patricia full 1/10 (=2 -8).
    v0.3: Patricia L18 8.5/16, SF2600 12.5/16. v0.4 vs v0.3 head-to-head 11/16.
- Laptop datagen run 2 started Dec 10 12:05 IST: v0.4 eval, openings.txt, -> selfplay-data-2.txt.
- NNUE (Dec 10): src/nnue.rs (768->256 x2 -> 1, SCReLU, QA=255, QB=128, SCALE=400; file
    magic EMBRNN01; nets/default.nnue embedded if non-empty; UCI EvalFile option; accumulator
    lives in Board and is updated in add/remove_piece; evalcheck <net> verifies). src/train.rs:
    CPU trainer (`ember train out epochs lambda files..`), target blend with sigmoid(score/145).
    net0: 15 epochs on sp1 (3.56M result-only) + 125k scored local -> val loss 0.0846,
    lost to v0.4 8.5-32.5... (+8 =4 -29, ~-200 Elo). Needs far more (scored) data.
    NNUE nps ~55% of HCE with baseline x86-64; with -C target-cpu=x86-64-v3 (AVX2) it equals
    HCE (~2M nps here). User laptop: i3-1115G4 (2 cores / 4 threads, AVX2 + AVX-512).
    build_windows.sh now defaults to x86-64-v3. screlu_dot sums 64-term i32 blocks.
  - datagen now writes fen;score;result, 40 pos/game, prefix -> prefix-NNN.txt (3M lines).
    Laptop: ember-datagen-nnue.exe + Run-Datagen-NNUE.bat (user must start it).
- v0.5.0 SHIPPED (Dec 11): first NNUE. net1-l03 = 768->256x2->1 trained 20 epochs, lambda 0.3,
    on 20.6M scored laptop positions (nnue-data-001..009, v0.4 HCE at 5000 nodes, real openings;
    35/34/31 W/B/D; 98% unique; file 009 had power-cut NULs at the end, dropped). val loss
    0.01077; quantization error 2.6 cp mean. Embedded as nets/default.nnue.
    vs v0.4 at 8+0.08: +37 =17 -2 (56 games) ~ +255 Elo (95% +182..+354).
    Windows build is AVX2 (x86-64-v3) by default now.
- Dec 11 evening: search upgrade on top of v0.5 (same net). Each stage tested with
    scripts/sprt_nodes.sh (fixed nodes per move, fastchess, 8moves book):
    * fused accumulator updates in make() (one pass per perspective, skipped for illegal
      moves): identical node counts, ~8% faster.
    * A: continuation history (1 and 2 plies back) + capture history, stat bonus
      min(300d-250, 2500), LMR uses combined history /10000. 50k nodes: +32 +/- 25 (400 g).
    * B: improving (RFP margin, LMP count, LMR +1), IIR (depth>=4, no TT move), pawn-keyed
      correction history (grain 256, max 32cp, weight min(d^2+2d+1,128)). 50k nodes vs A:
      +70 +/- 24, SPRT [0,10] H1 at 368 games.
    * C: singular extensions (depth>=8, tt depth>=d-3, lower/exact bound, s_beta=tt-2d,
      verify at (d-1)/2; +1 ext, multicut return s_beta, -1 ext if tt>=beta). 200k nodes
      vs B: +37 +/- 22 (400 g).
    Cost: ~12% fewer nodes/s than v0.5 (history lookups etc.).
    Timed match vs v0.5 at 8+0.08: +78 =108 -14 (200 g) = +115 +/- 30 Elo. Shipped as v0.5.5.
    Datagen now keeps every quiet position per game after the first 4 (was max 40):
    2.4x positions for the same games (401 games: 37,485 vs 15,639). At 5000 nodes 0.5.5
    is +38 vs 0.5 but ~8% slower; 0.5.5 at 3000 nodes is -106 vs 0.5 at 5000 (keep 5000).
  - Capacity: 2 cores, ~2.5-6 games/min at 8+0.08 -> only big changes are testable.
    Background jobs must use the Bash tool's run_in_background (nohup jobs died). Plan: fastchess or cutechess-cli (from GitHub) + SPRT,
  Patricia built from its MIT source as a reference/sparring opponent.

## Aggression ideas (from Patricia's README, MIT-licensed project by Adam Kulju)
- Draw contempt (Patricia default ~30cp for avoidable draws)
- Sacrifice bonus applied to the side to move only (asymmetric eval)
- Bonus for being down material relative to the root position
- Bonus when eval exceeds what material alone suggests
- Material scaling
- Main source: NN retrained on data filtered for "aggressive" positions
Use ideas only, not code. Measure style with EAS-like stats (sacs, short wins).

## Commands
- `ember perftsuite 5` / `ember perftcheck 4` — move generator tests
- `ember bench 8` — fixed-depth node count fingerprint
- `scripts/match.py A B games base inc` — quick legality/strength match
- `scripts/build_windows.sh [cpu]` — cross-build dist/ember.exe (see script header)

## Environment gotchas (cloud workspace)
- rustup can't download targets (static.rust-lang.org blocked); Windows builds use
  Ubuntu's rustc-1.89 + build-std. See scripts/build_windows.sh.
- Wine is installed but crashes in this sandbox, so Windows builds can't be run here.
- Dec 12: v0.6 network. Data (all from Ember 0.5/0.5.5 with the v0.5 net, 5000 nodes):
    laptop 0.5 gen 6.90M, laptop 0.5.5 keep-all 18.0M, Kaggle (0.5 gen, 4 vCPU, 11.25 h) 7.78M,
    phone 0.35M = 33.04M. net2-a (25.25M, no Kaggle) vs net1 at 50k nodes: +77 +/- 26 (SPRT H1, 394 g).
    net2-b (all 33.04M, 20 epochs, lambda 0.3, ~27 min with contention): vs net2-a +39 +/- 18
    (SPRT H1, 710 g). Quantization 2.75 cp mean. Shipped as v0.6.0 (0.5.5 search + net2-b).

## Dec 12 — cloud data generation
- Cloud VM (2 vCPU spot instance): Ember built natively and run as a systemd service via cloud/setup.sh.
  ~1.14M positions/hour (~27M/day). Progress: ~/status.sh.
- Oracle free ARM tier was out of capacity; cloud/oracle-init.sh is a ready first-boot script for one.

## Dec 12 — review fixes (25k-node games vs 0.6, 1200 each)
- Draw check moved before the qsearch handoff (+ bare-material draw inside qsearch): +0.6 +/- 12.2. Kept (free).
- qsearch reuses the SEE result from move scoring: identical node counts (exact), speed gain too small to measure. Kept.
- qsearch check evasions (no stand-pat in check, all evasions, mate if none) + the above: -4.9 +/- 13.5, ~12% more
  nodes per depth. Neutral; saved as /home/claude/search-qfix.rs, not merged.
- Reviewer's TT "fix" was wrong: the loop already uses the full Hash (16 B entries); the change would double memory.
## Dec 12 — training-target sweep (same 33M data, 20 epochs, 25k-node games, 1200 each)
- lambda 0.5 vs 0.3 (net2-b): -56 +/- 23 (SPRT H0 at 466 games).
- lambda 0.15 vs 0.3: +20.0 +/- 13.7.  lambda 0.05 vs 0.15: -3.8 +/- 14.0 (plateau).
- v0.6.2 SHIPPED: net3-l015 (lambda 0.15) as default.nnue. Use lambda ~0.1-0.15 from now on.
- GitHub "Generate data" run #1 started 15:12 IST (5 runners x 5.5 h, 0.6.1/net2-b, 5000 nodes).

## v0.6.3 (Dec 12): network net4g
- Same engine code as 0.6.1/0.6.2; new embedded network net4g-l015 (768-256x2-1 SCReLU).
- Trained with bullet on a GPU (Lightning AI, NVIDIA L4) on 106,288,142 positions from the Generate data run
  48958428033 (release data-gh-1212; generator 0.6.1/net2-b, 5000 nodes), 15% result / 85% score, 20 epochs.
  Training took 2 min 16 s (7.7 min including data conversion).
- sha256 5135b5ec91c55e91281a51d3bb504d75790b4dc3cb75a40a4e4dd5d21c112e26. bench 12 = 966,692, bench 13 = 1,554,457.
- vs 0.6.2: 1,200 games, 25k nodes, 8moves_v3 book, paired openings: +437 =536 -227 (58.8%) = +61.4 Elo
  (95% +46.9..+76.2). This is a fixed-node self-play result, not a promise for every opponent or time control.
- GPU vs CPU trainer check (same 2M positions): 4,800 games, -1.2 Elo (95% -8.8..+6.4).
- Alternative kept for experiments: net4-l015 (CPU trainer, 161.6M positions incl. older data), +59.6 vs 0.6.2,
  +3.2 (95% -10.8..+17.2) vs net4g. Both on release nets-1212.

## v0.7.0 (Dec 13): network net5g
- Network: net5g, sha256 063381d2d89578e1a600f64285af03f6d7c2da392a9572fcedbb4a1db85cd68f
  (bullet on a cloud GPU, 768->256x2->1 SCReLU, 20 epochs, 15% result / 85% score).
- Data: releases data-gh-1212 (106M positions, 0.6.1 generator) + data-gh-1213 (~139M, 0.6.3 generator),
  ~245M positions; validation = a held-out file, not random positions.
- Result: vs 0.6.3, 1,200 games at 8+0.08 (GitHub Actions Match test): +281 =748 -171,
  +31.9 Elo (95% +19.9..+44.0). Self-play result, not a guarantee against other engines.
- Checks: bench 12 = 835,867; perftsuite 4 passes; evalcheck 0 asymmetric; embedded net = net5g.
