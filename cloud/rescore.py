#!/usr/bin/env python3
# Rescores Ember data with Stockfish: each "fen;score;result" line gets Stockfish's score
# (centipawns, White's view, same as Ember's) in place of Ember's. Keeps the game result.
# Usage: rescore.py <stockfish> <nodes> <hours> <out.txt.gz> <in1.txt.gz> [in2 ...]
# Skips "noisy" positions: side to move in check, or Stockfish's best move is a capture or
# promotion (a static network should not learn tactics). Mate scores are dropped too.
# Runs one Stockfish per CPU core and stops cleanly at the time limit (work done is kept).
import chess, chess.engine, gzip, multiprocessing as mp, os, sys, time

SF, NODES, HOURS, OUT, INPUTS = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5:]
DEADLINE = time.time() + HOURS * 3600
eng = None

def init():
    global eng
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 16})

def score(line):
    if time.time() > DEADLINE:
        return None
    try:
        fen, _, result = line.strip().split(";")
        board = chess.Board(fen)
        if board.is_check():
            return ""
        info = eng.analyse(board, chess.engine.Limit(nodes=NODES))
        pv = info.get("pv")
        if pv and (board.is_capture(pv[0]) or pv[0].promotion):
            return ""
        s = info["score"].white()
        if s.is_mate():
            return ""  # drop mate scores, as Ember's own data does
        return f"{fen};{max(-3000, min(3000, s.score()))};{result}\n"
    except Exception:
        return ""

def lines():
    for p in INPUTS:
        with gzip.open(p, "rt") as f:
            yield from f

if __name__ == "__main__":
    if not os.access(SF, os.X_OK):
        sys.exit(f"Stockfish not found at {SF}")
    n = done = 0
    with mp.Pool(os.cpu_count(), initializer=init) as pool, gzip.open(OUT, "wt") as out:
        for r in pool.imap(score, lines(), chunksize=64):
            if r is None:
                break
            if r:
                out.write(r); n += 1
            done += 1
            if done % 100000 == 0:
                print(f"{done:,} read, {n:,} written", flush=True)
        pool.terminate()
    print(f"done: {n:,} positions rescored (nodes {NODES})")
