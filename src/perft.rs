//! Perft: counts every legal move sequence to a given depth. Comparing these counts
//! against known-correct numbers is the standard way to prove move generation is right.

use crate::board::Board;
use crate::types::*;
use std::time::Instant;

pub fn perft(b: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    b.gen_moves(&mut list, false);
    let mut nodes = 0;
    for &m in list.as_slice() {
        let mut nb = *b;
        if nb.make(m) {
            nodes += if depth == 1 { 1 } else { perft(&nb, depth - 1) };
        }
    }
    nodes
}

/// Slower perft that also checks the incrementally updated hash and the noisy-move
/// generator at every node.
pub fn perft_checked(b: &Board, depth: u32) -> u64 {
    assert_eq!(b.hash, b.compute_hash(), "hash mismatch at {}", b.to_fen());
    let mut all = MoveList::new();
    b.gen_moves(&mut all, false);
    let mut noisy = MoveList::new();
    b.gen_moves(&mut noisy, true);
    let expected: Vec<Move> = all.as_slice().iter().copied().filter(|m| m.is_noisy()).collect();
    let mut got: Vec<Move> = noisy.as_slice().to_vec();
    let mut exp_sorted = expected.clone();
    exp_sorted.sort_by_key(|m| m.0);
    got.sort_by_key(|m| m.0);
    assert_eq!(exp_sorted, got, "noisy movegen mismatch at {}", b.to_fen());
    if depth == 0 {
        return 1;
    }
    let mut nodes = 0;
    for &m in all.as_slice() {
        let mut nb = *b;
        if nb.make(m) {
            let fen_round_trip = Board::from_fen(&nb.to_fen()).unwrap();
            assert_eq!(fen_round_trip.hash, nb.hash, "FEN round trip hash mismatch at {}", nb.to_fen());
            nodes += perft_checked(&nb, depth - 1);
        }
    }
    nodes
}

pub fn divide(b: &Board, depth: u32) {
    let mut total = 0;
    for m in b.legal_moves() {
        let mut nb = *b;
        nb.make(m);
        let n = perft(&nb, depth - 1);
        println!("{}: {}", m.to_uci(), n);
        total += n;
    }
    println!("\nNodes searched: {total}");
}

/// Standard test positions with known-correct node counts (from the Chess Programming Wiki).
pub const SUITE: &[(&str, &[u64])] = &[
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        &[20, 400, 8902, 197281, 4865609, 119060324],
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2039, 97862, 4085603, 193690690],
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624, 11030083]),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[6, 264, 9467, 422333, 15833292],
    ),
    (
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        &[6, 264, 9467, 422333, 15833292],
    ),
    (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1486, 62379, 2103487, 89941194],
    ),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2079, 89890, 3894594, 164075551],
    ),
];

/// Runs the suite. Returns true if every count matches.
pub fn run_suite(max_depth: u32, checked: bool) -> bool {
    let mut all_ok = true;
    let mut total_nodes = 0u64;
    let start = Instant::now();
    for (fen, counts) in SUITE {
        let b = Board::from_fen(fen).unwrap();
        for (i, &expected) in counts.iter().enumerate() {
            let depth = i as u32 + 1;
            if depth > max_depth {
                break;
            }
            let got = if checked { perft_checked(&b, depth) } else { perft(&b, depth) };
            total_nodes += got;
            let ok = got == expected;
            all_ok &= ok;
            println!(
                "{} depth {depth}: {got} (expected {expected}) {}",
                fen,
                if ok { "OK" } else { "FAIL" }
            );
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "\n{} — {total_nodes} nodes in {secs:.2}s ({:.1} million nodes/s)",
        if all_ok { "ALL PASSED" } else { "SOME FAILED" },
        total_nodes as f64 / secs / 1e6
    );
    all_ok
}
