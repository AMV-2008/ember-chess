//! Training-data checks: corrupt records, duplicates and distributions, per file.
//!
//! usage: ember datastats <files...> [--ref <files...>]
//! Files after --ref (e.g. the data already trained on) are only used to measure how many new
//! positions were seen before. Positions are compared by Zobrist hash (pieces, side to move,
//! castling, en passant), ignoring move counters.

use crate::board::Board;
use std::collections::HashSet;
use std::io::{BufRead, BufReader};

#[derive(Default)]
struct Stats {
    lines: u64,
    bad: u64,
    wins: u64,
    draws: u64,
    losses: u64,
    white_to_move: u64,
    abs_score_sum: u64,
    big_scores: u64,
    piece_sum: u64,
    phase: [u64; 3], // <=10, 11-20, 21-32 pieces
    dup_in_set: u64,
    seen_in_ref: u64,
}

impl Stats {
    fn print(&self, name: &str) {
        let n = (self.lines - self.bad).max(1) as f64;
        let pct = |x: u64| 100.0 * x as f64 / n;
        println!(
            "{name}\n  positions {} (corrupt {})  W/D/L {:.1}/{:.1}/{:.1}%  white to move {:.1}%\n  \
             mean |score| {:.0} cp, |score|>=1000: {:.2}%  pieces avg {:.1} (<=10: {:.1}%, 11-20: {:.1}%, 21-32: {:.1}%)\n  \
             repeats within new data {:.2}%  already in --ref data {:.2}%",
            self.lines - self.bad,
            self.bad,
            pct(self.wins),
            pct(self.draws),
            pct(self.losses),
            pct(self.white_to_move),
            self.abs_score_sum as f64 / n,
            pct(self.big_scores),
            self.piece_sum as f64 / n,
            pct(self.phase[0]),
            pct(self.phase[1]),
            pct(self.phase[2]),
            pct(self.dup_in_set),
            pct(self.seen_in_ref),
        );
    }

    fn add(&mut self, o: &Stats) {
        self.lines += o.lines;
        self.bad += o.bad;
        self.wins += o.wins;
        self.draws += o.draws;
        self.losses += o.losses;
        self.white_to_move += o.white_to_move;
        self.abs_score_sum += o.abs_score_sum;
        self.big_scores += o.big_scores;
        self.piece_sum += o.piece_sum;
        for i in 0..3 {
            self.phase[i] += o.phase[i];
        }
        self.dup_in_set += o.dup_in_set;
        self.seen_in_ref += o.seen_in_ref;
    }
}

/// Parses "fen;score;result". Returns (board, score, result) or None if the record is corrupt.
fn parse(line: &str) -> Option<(Board, i32, f32)> {
    let mut f = line.split(';');
    let fen = f.next()?;
    let score: i32 = f.next()?.trim().parse().ok()?;
    let result: f32 = f.next()?.trim().parse().ok()?;
    if f.next().is_some() || !(result == 0.0 || result == 0.5 || result == 1.0) || score.abs() > 32000 {
        return None;
    }
    let b = Board::from_fen(fen).ok()?;
    // Exactly one king each.
    let kings = b.pieces[crate::types::KING];
    if (kings & b.colors[0]).count_ones() != 1 || (kings & b.colors[1]).count_ones() != 1 {
        return None;
    }
    Some((b, score, result))
}

pub fn run(args: &[String]) {
    let split = args.iter().position(|a| a == "--ref");
    let (files, refs) = match split {
        Some(i) => (&args[..i], &args[i + 1..]),
        None => (args, &args[..0]),
    };
    let mut ref_set: HashSet<u64> = HashSet::new();
    for path in refs {
        let f = BufReader::with_capacity(1 << 20, std::fs::File::open(path).expect("open ref file"));
        for line in f.lines().map_while(Result::ok) {
            if let Some((b, _, _)) = parse(&line) {
                ref_set.insert(b.hash);
            }
        }
    }
    if !refs.is_empty() {
        eprintln!("reference: {} distinct positions from {} file(s)", ref_set.len(), refs.len());
    }
    let mut seen: HashSet<u64> = HashSet::new();
    let mut total = Stats::default();
    for path in files {
        let mut s = Stats::default();
        let f = BufReader::with_capacity(1 << 20, std::fs::File::open(path).expect("open data file"));
        for line in f.lines().map_while(Result::ok) {
            s.lines += 1;
            let Some((b, score, result)) = parse(&line) else {
                s.bad += 1;
                continue;
            };
            match result {
                r if r == 1.0 => s.wins += 1,
                r if r == 0.5 => s.draws += 1,
                _ => s.losses += 1,
            }
            if b.side == 0 {
                s.white_to_move += 1;
            }
            s.abs_score_sum += score.unsigned_abs() as u64;
            if score.abs() >= 1000 {
                s.big_scores += 1;
            }
            let pieces = b.occupied().count_ones();
            s.piece_sum += pieces as u64;
            s.phase[if pieces <= 10 { 0 } else if pieces <= 20 { 1 } else { 2 }] += 1;
            if !seen.insert(b.hash) {
                s.dup_in_set += 1;
            }
            if ref_set.contains(&b.hash) {
                s.seen_in_ref += 1;
            }
        }
        s.print(path);
        total.add(&s);
    }
    if files.len() > 1 {
        total.print("ALL FILES");
    }
}
