//! Self-play training data: Ember plays fast games against itself from randomized
//! openings and records quiet positions labeled with the final result.
//!
//! usage: ember datagen <output.txt> <games> [threads] [nodes per move]
//! Output lines are "fen;result" with the result from White's side (1.0 / 0.5 / 0.0),
//! the same format `ember tune` reads.

use crate::attacks::Rng;
use crate::board::Board;
use crate::eval::insufficient_material;
use crate::search::{Limits, Searcher, MATE_BOUND};
use crate::types::*;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn is_repetition(hist: &[u64], halfmove: u16) -> bool {
    let n = hist.len();
    let cur = hist[n - 1];
    let limit = (halfmove as usize).min(n - 1);
    let mut count = 0;
    let mut i = 2;
    while i <= limit {
        if hist[n - 1 - i] == cur {
            count += 1;
            if count >= 2 {
                return true; // threefold
            }
        }
        i += 2;
    }
    false
}

/// Plays one game; returns the recorded positions (fen, side to move) and White's result.
fn play_game(s: &mut Searcher, rng: &mut Rng, nodes: u64, openings: &[String]) -> Option<(Vec<(String, i32)>, f32)> {
    // Start from a real opening position (if we have a list) plus 1-2 random moves for variety,
    // otherwise from 8-9 random moves. Then make sure it isn't already lopsided.
    let (mut b, random_plies) = if openings.is_empty() {
        (Board::startpos(), 8 + (rng.next() % 2) as usize)
    } else {
        let fen = &openings[(rng.next() % openings.len() as u64) as usize];
        (Board::from_fen(fen).ok()?, 1 + (rng.next() % 2) as usize)
    };
    let mut hist = vec![b.hash];
    for _ in 0..random_plies {
        let moves = b.legal_moves();
        if moves.is_empty() {
            return None;
        }
        b.make(moves[(rng.next() % moves.len() as u64) as usize]);
        hist.push(b.hash);
    }
    s.clear();
    let check = s.search(&b, &Limits { nodes: Some(20_000), ..Default::default() }, &hist);
    if check.score.abs() > 300 {
        return None;
    }

    let limits = Limits { nodes: Some(nodes), ..Default::default() };
    let mut positions: Vec<(String, i32)> = Vec::new();
    let (mut win_streak, mut loss_streak, mut draw_streak) = (0, 0, 0);
    let result: f32;
    loop {
        let moves = b.legal_moves();
        if moves.is_empty() {
            result = if b.in_check() { if b.side == WHITE { 0.0 } else { 1.0 } } else { 0.5 };
            break;
        }
        if b.halfmove >= 100 || insufficient_material(&b) || is_repetition(&hist, b.halfmove) || hist.len() > 500 {
            result = 0.5;
            break;
        }
        let r = s.search(&b, &limits, &hist);
        // Score from White's side, for adjudication.
        let white_score = if b.side == WHITE { r.score } else { -r.score };
        if white_score >= 1000 {
            win_streak += 1;
            loss_streak = 0;
        } else if white_score <= -1000 {
            loss_streak += 1;
            win_streak = 0;
        } else {
            win_streak = 0;
            loss_streak = 0;
        }
        if win_streak >= 6 {
            result = 1.0;
            break;
        }
        if loss_streak >= 6 {
            result = 0.0;
            break;
        }
        draw_streak = if hist.len() > 120 && white_score.abs() <= 5 { draw_streak + 1 } else { 0 };
        if draw_streak >= 12 {
            result = 0.5;
            break;
        }
        // Keep quiet positions: not in check, best move isn't a capture or promotion,
        // and the score isn't a forced mate.
        if !b.in_check() && !r.best.is_noisy() && r.score.abs() < MATE_BOUND {
            positions.push((b.to_fen(), white_score));
        }
        b.make(r.best);
        hist.push(b.hash);
    }
    Some((positions, result))
}

/// Asks Windows not to sleep while data generation runs (the screen may still turn off).
#[cfg(windows)]
fn keep_awake() {
    extern "system" {
        fn SetThreadExecutionState(flags: u32) -> u32;
    }
    const ES_CONTINUOUS: u32 = 0x8000_0000;
    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
    unsafe {
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    }
}
#[cfg(not(windows))]
fn keep_awake() {}

/// Where generated positions go. A path ending in ".txt" is one file that grows forever;
/// anything else is a name prefix for numbered files (prefix-001.txt, ...) of at most
/// FILE_LINES lines each, so every file stays small enough to copy off the laptop easily.
const FILE_LINES: u64 = 3_000_000;

struct Output {
    prefix: String,
    single: bool,
    index: u32,
    lines: u64,
    file: std::fs::File,
}

impl Output {
    fn numbered(prefix: &str, index: u32) -> String {
        format!("{prefix}-{index:03}.txt")
    }

    fn open(path: &str) -> Output {
        if path.ends_with(".txt") {
            let file = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("open output");
            return Output { prefix: path.to_string(), single: true, index: 0, lines: 0, file };
        }
        // Start a fresh numbered file after any that already exist.
        let mut index = 1;
        while std::path::Path::new(&Output::numbered(path, index)).exists() {
            index += 1;
        }
        let file = std::fs::File::create(Output::numbered(path, index)).expect("create output");
        Output { prefix: path.to_string(), single: false, index, lines: 0, file }
    }

    fn write(&mut self, text: &str, lines: u64) {
        if !self.single && self.lines >= FILE_LINES {
            self.index += 1;
            self.lines = 0;
            self.file = std::fs::File::create(Output::numbered(&self.prefix, self.index)).expect("create output");
        }
        self.file.write_all(text.as_bytes()).unwrap();
        self.lines += lines;
    }

    /// All files belonging to this output: (paths, total bytes).
    fn all_files(&self) -> (Vec<String>, u64) {
        let paths: Vec<String> = if self.single {
            vec![self.prefix.clone()]
        } else {
            (1..=self.index).map(|i| Output::numbered(&self.prefix, i)).filter(|p| std::path::Path::new(p).exists()).collect()
        };
        let bytes = paths.iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
        (paths, bytes)
    }
}

pub fn run(out_path: &str, games: u64, threads: usize, nodes: u64, openings_path: Option<&str>) {
    keep_awake();
    let openings: Vec<String> = match openings_path {
        Some(p) => std::fs::read_to_string(p)
            .map(|t| t.lines().filter(|l| !l.trim().is_empty()).map(|l| l.to_string()).collect())
            .unwrap_or_default(),
        None => Vec::new(),
    };
    if openings.is_empty() {
        eprintln!("Starting each game from random moves.");
    } else {
        eprintln!("Starting games from {} real opening positions.", openings.len());
    }
    let openings = &openings;
    let output = Output::open(out_path);
    // Positions already saved by earlier runs (same prefix), so the totals include them.
    let earlier_positions: u64 = {
        let mut n = 0u64;
        let mut i = 1;
        loop {
            if output.single {
                n = std::fs::read(out_path).map(|d| d.iter().filter(|&&c| c == b'\n').count() as u64).unwrap_or(0);
                break;
            }
            let p = Output::numbered(out_path, i);
            if i >= output.index || !std::path::Path::new(&p).exists() {
                break;
            }
            n += std::fs::read(&p).map(|d| d.iter().filter(|&&c| c == b'\n').count() as u64).unwrap_or(0);
            i += 1;
        }
        n
    };
    let out = Arc::new(Mutex::new(output));
    let done = Arc::new(AtomicU64::new(0));
    let written = Arc::new(AtomicU64::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let start = std::time::Instant::now();
    let seed_base = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    std::thread::scope(|scope| {
        // Live status line, refreshed every 2 seconds.
        {
            let (done, written, finished, out) = (done.clone(), written.clone(), finished.clone(), out.clone());
            scope.spawn(move || {
                let mut last_games = 0u64;
                let mut last_time = std::time::Instant::now();
                let mut recent_rate = 0.0f64;
                while !finished.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    if last_time.elapsed().as_secs_f64() < 2.0 {
                        continue;
                    }
                    let g = done.load(Ordering::Relaxed);
                    let dt = last_time.elapsed().as_secs_f64();
                    let rate = (g - last_games) as f64 / dt;
                    recent_rate = if recent_rate == 0.0 { rate } else { 0.8 * recent_rate + 0.2 * rate };
                    last_games = g;
                    last_time = std::time::Instant::now();
                    let (files, bytes) = out.lock().unwrap().all_files();
                    let secs = start.elapsed().as_secs();
                    eprint!(
                        "\rGames this run: {g:>8} | {recent_rate:5.1} games/s | Positions saved: {:>10} | Data: {:7.1} MB in {} file(s) | Running {:02}:{:02}:{:02}   ",
                        earlier_positions + written.load(Ordering::Relaxed),
                        bytes as f64 / 1_048_576.0,
                        files.len(),
                        secs / 3600,
                        (secs / 60) % 60,
                        secs % 60
                    );
                    let _ = std::io::stderr().flush();
                }
            });
        }
        let mut workers = Vec::new();
        for t in 0..threads {
            let out = out.clone();
            let done = done.clone();
            let written = written.clone();
            workers.push(
                std::thread::Builder::new()
                    .stack_size(64 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        let mut s = Searcher::new(16, Arc::new(AtomicBool::new(false)));
                        s.silent = true;
                        s.max_think_ms = 0;
                        let mut rng = Rng::new(seed_base ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t as u64 + 1)));
                        while done.load(Ordering::Relaxed) < games {
                            let Some((mut positions, result)) = play_game(&mut s, &mut rng, nodes, openings) else { continue };
                            // Skip the first few moves, then keep every remaining position,
                            // each with Ember's score (White's view) and the final result.
                            let usable = positions.len().saturating_sub(4);
                            if usable == 0 {
                                continue;
                            }
                            let take = usable;
                            let mut text = String::new();
                            for (fen, score) in &positions[4..4 + take] {
                                text.push_str(&format!("{fen};{score};{result:.1}\n"));
                            }
                            out.lock().unwrap().write(&text, take as u64);
                            written.fetch_add(take as u64, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    })
                    .unwrap(),
            );
        }
        for w in workers {
            w.join().unwrap();
        }
        finished.store(true, Ordering::Relaxed);
    });
    eprintln!();
    eprintln!("done: {} games, {} positions", done.load(Ordering::Relaxed), written.load(Ordering::Relaxed));
}
