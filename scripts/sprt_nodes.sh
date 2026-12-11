#!/usr/bin/env bash
# Node-limited SPRT (fast, timing-noise free) for search changes.
#   usage: scripts/sprt_nodes.sh NEW OLD [nodes] [elo0] [elo1] [rounds]
set -euo pipefail
NEW="$1"; OLD="$2"; NODES="${3:-50000}"; ELO0="${4:-0}"; ELO1="${5:-10}"; ROUNDS="${6:-1500}"
FC=/home/claude/tools/fastchess/fastchess
BOOK=/home/claude/books/8moves_v3.pgn
OUT=/home/claude/testing/sprtn-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"; cp "$NEW" "$OUT/new"; cp "$OLD" "$OUT/old"
echo "$OUT"
"$FC" -engine cmd="$OUT/new" name=new -engine cmd="$OUT/old" name=old \
  -each tc=inf nodes="$NODES" proto=uci option.Hash=16 \
  -openings file="$BOOK" format=pgn order=random \
  -rounds "$ROUNDS" -games 2 -repeat -concurrency 2 \
  -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 \
  -ratinginterval 50 -recover -pgnout file="$OUT/games.pgn" > "$OUT/log.txt" 2>&1
