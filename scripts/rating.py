#!/usr/bin/env python3
"""Estimates an engine's rating from a gauntlet PGN against opponents with known ratings.

usage: rating.py games.pgn ENGINE_NAME "Opponent=rating" ["Opponent=rating" ...]
Fits the single rating that best explains all results (maximum likelihood, logistic Elo),
with a rough 95% interval. Opponent ratings are e.g. CCRL Blitz numbers.
"""
import math
import re
import sys


def main():
    pgn, me = sys.argv[1], sys.argv[2]
    known = dict(arg.split("=") for arg in sys.argv[3:])
    known = {k: float(v) for k, v in known.items()}
    games = []  # (opponent, score for me)
    text = open(pgn, encoding="utf-8", errors="replace").read()
    for block in text.split("[Event ")[1:]:
        w = re.search(r'\[White "([^"]+)"\]', block).group(1)
        b = re.search(r'\[Black "([^"]+)"\]', block).group(1)
        r = re.search(r'\[Result "([^"]+)"\]', block).group(1)
        if r not in ("1-0", "0-1", "1/2-1/2") or me not in (w, b):
            continue
        s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[r]
        opp = b if w == me else w
        games.append((opp, s if w == me else 1 - s))

    per = {}
    for opp, s in games:
        n, t = per.get(opp, (0, 0.0))
        per[opp] = (n + 1, t + s)
    print(f"{'opponent':<14}{'rating':>8}{'games':>7}{'score':>8}  performance")
    for opp, (n, t) in sorted(per.items(), key=lambda kv: known.get(kv[0], 0)):
        pct = t / n
        clipped = min(max(pct, 0.5 / n), 1 - 0.5 / n)
        perf = known.get(opp, float("nan")) + 400 * math.log10(clipped / (1 - clipped))
        print(f"{opp:<14}{known.get(opp, float('nan')):>8.0f}{n:>7}{100 * pct:>7.1f}%  {perf:6.0f}")

    rated = [(known[o], s) for o, s in games if o in known]
    if not rated:
        return

    def expected(r, ro):
        return 1 / (1 + 10 ** ((ro - r) / 400))

    total = sum(s for _, s in rated)
    if total in (0, len(rated)):
        print(f"\n{me}: {total:.1f}/{len(rated)}: outside the anchors' range, add stronger/weaker anchors")
        return

    # Newton's method on the log-likelihood (treating draws as half points).
    r = sum(ro for ro, _ in rated) / len(rated)
    for _ in range(100):
        g = sum(s - expected(r, ro) for ro, s in rated) * math.log(10) / 400
        h = -sum(expected(r, ro) * (1 - expected(r, ro)) for ro, _ in rated) * (math.log(10) / 400) ** 2
        step = max(-200.0, min(200.0, g / h))
        r -= step
        if abs(step) < 1e-6:
            break
    info = sum(expected(r, ro) * (1 - expected(r, ro)) for ro, _ in rated) * (math.log(10) / 400) ** 2
    se = 1 / math.sqrt(info)
    total = sum(s for _, s in rated)
    print(f"\n{me}: {total:.1f}/{len(rated)} -> estimated rating {r:.0f} (95% range {r - 1.96 * se:.0f} to {r + 1.96 * se:.0f})")


if __name__ == "__main__":
    main()
