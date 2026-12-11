#!/usr/bin/env python3
"""Plays a short match between two UCI engines and checks every move is legal.

usage: match.py ENGINE_A ENGINE_B [games] [base_seconds] [increment_seconds]
"""
import random
import sys

import chess
import chess.engine

OPENINGS = [
    "e2e4 e7e5", "e2e4 c7c5", "d2d4 d7d5", "d2d4 g8f6", "c2c4 e7e5", "g1f3 d7d5",
    "e2e4 e7e6", "e2e4 c7c6", "d2d4 f7f5", "e2e4 d7d5", "b1c3 d7d5", "c2c4 c7c5",
]


def play_game(cmd_white, cmd_black, opening, base, inc):
    board = chess.Board()
    for uci in opening.split():
        board.push_uci(uci)
    engines = {
        chess.WHITE: chess.engine.SimpleEngine.popen_uci(cmd_white),
        chess.BLACK: chess.engine.SimpleEngine.popen_uci(cmd_black),
    }
    clock = {chess.WHITE: base, chess.BLACK: base}
    try:
        while not board.is_game_over(claim_draw=True):
            side = board.turn
            limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                       white_inc=inc, black_inc=inc)
            import time
            t0 = time.monotonic()
            result = engines[side].play(board, limit)
            used = time.monotonic() - t0
            clock[side] -= used
            if clock[side] < 0:
                return ("0-1" if side == chess.WHITE else "1-0"), "time forfeit", board
            clock[side] += inc
            if result.move is None or not board.is_legal(result.move):
                return ("0-1" if side == chess.WHITE else "1-0"), f"illegal move {result.move}", board
            board.push(result.move)
        return board.result(claim_draw=True), board.outcome(claim_draw=True).termination.name, board
    finally:
        for e in engines.values():
            e.quit()


def main():
    a, b = sys.argv[1], sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    base = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    inc = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    offset = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    random.seed(1)
    score = {"w": 0, "d": 0, "l": 0}
    problems = []
    for g in range(games):
        opening = OPENINGS[(g // 2 + offset) % len(OPENINGS)]
        a_white = g % 2 == 0
        res, why, board = play_game(a if a_white else b, b if a_white else a, opening, base, inc)
        a_score = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[res]
        if not a_white:
            a_score = 1 - a_score
        score["w" if a_score == 1 else "l" if a_score == 0 else "d"] += 1
        if "illegal" in why or "time" in why:
            problems.append((g, why, board.fen()))
        print(f"game {g+1}: {'A' if a_white else 'B'} white, {res} ({why}, {board.fullmove_number} moves)", flush=True)
    print(f"\nA vs B: +{score['w']} ={score['d']} -{score['l']}")
    for p in problems:
        print("PROBLEM:", p)


if __name__ == "__main__":
    main()
