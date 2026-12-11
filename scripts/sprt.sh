#!/usr/bin/env bash
# SPRT test: is NEW stronger than OLD? Stops automatically once the answer is clear.
#   usage: scripts/sprt.sh NEW_BINARY OLD_BINARY [elo0] [elo1] [tc]
#   e.g.   scripts/sprt.sh target/release/ember ../versions/ember-0.2 0 10 8+0.08
# "H1 accepted" = the change gains at least ~elo0..elo1; "H0 accepted" = it doesn't.
# With only 2 cores here, use wide bounds (0 10) for big changes; small tweaks need
# more cores than this workspace has.
set -euo pipefail
NEW="$1"; OLD="$2"
ELO0="${3:-0}"; ELO1="${4:-10}"; TC="${5:-8+0.08}"
FC=/home/claude/tools/fastchess/fastchess
BOOK=/home/claude/books/8moves_v3.pgn
OUT=/home/claude/testing/sprt-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
cp "$NEW" "$OUT/new"; cp "$OLD" "$OUT/old"
echo "SPRT [$ELO0, $ELO1] at $TC, logs in $OUT"
"$FC" -engine cmd="$OUT/new" name=new -engine cmd="$OUT/old" name=old \
  -each tc="$TC" proto=uci option.Hash=16 \
  -openings file="$BOOK" format=pgn order=random \
  -rounds 20000 -games 2 -repeat -concurrency 2 \
  -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 \
  -ratinginterval 20 -recover -pgnout file="$OUT/games.pgn" 2>&1 | tee "$OUT/log.txt"
