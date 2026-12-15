//! UCI protocol: how chess apps (Arena, Cute Chess, En Croissant, ...) talk to the engine.

use crate::board::{Board, STARTPOS};
use crate::search::{format_score, Limits, Searcher};
use std::io::{self, BufRead};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

pub const NAME: &str = "Ember";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

const BENCH_FENS: &[&str] = &[
    STARTPOS,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "2r3k1/5pp1/p3p2p/1p1pP3/3P1P2/P1R3P1/1q3QKP/8 w - - 0 30",
    "8/8/4k3/3p4/3P4/4K3/8/8 w - - 0 1",
];

/// Fixed-depth search over a few positions. The node count is a fingerprint of the
/// engine's behavior: it changes only when the search or evaluation changes.
pub fn bench(depth: i32) {
    let stop = Arc::new(AtomicBool::new(false));
    let mut s = Searcher::new(16, stop);
    s.silent = true;
    s.max_think_ms = 0;
    s.contempt = 0;
    let limits = Limits { depth: Some(depth), ..Default::default() };
    let start = Instant::now();
    let mut total = 0;
    for fen in BENCH_FENS {
        let b = Board::from_fen(fen).unwrap();
        s.clear();
        let r = s.search(&b, &limits, &[b.hash]);
        total += r.nodes;
        println!("{:>10} nodes  {:<8} {:<10} {}", r.nodes, r.best.to_uci(), format_score(r.score), fen);
    }
    let ms = start.elapsed().as_millis().max(1) as u64;
    println!("{total} nodes {} nps", total * 1000 / ms);
}

struct Uci {
    board: Board,
    hist: Vec<u64>,
    stop: Arc<AtomicBool>,
    searcher: Option<Box<Searcher>>,
    worker: Option<JoinHandle<Box<Searcher>>>,
}

impl Uci {
    /// Stops any running search and takes the searcher back from its thread.
    fn finish(&mut self) {
        if let Some(h) = self.worker.take() {
            self.stop.store(true, Ordering::Relaxed);
            self.searcher = Some(h.join().expect("search thread panicked"));
        }
    }

    fn searcher(&mut self) -> &mut Searcher {
        self.finish();
        self.searcher.as_mut().unwrap()
    }

    fn position(&mut self, tokens: &[&str]) {
        let moves_at = tokens.iter().position(|&t| t == "moves");
        let board = match tokens.get(1) {
            Some(&"startpos") => Board::startpos(),
            Some(&"fen") => {
                let end = moves_at.unwrap_or(tokens.len());
                match Board::from_fen(&tokens[2..end].join(" ")) {
                    Ok(b) => b,
                    Err(e) => {
                        println!("info string bad position: {e}");
                        return;
                    }
                }
            }
            _ => return,
        };
        self.board = board;
        self.hist = vec![self.board.hash];
        if let Some(i) = moves_at {
            for s in &tokens[i + 1..] {
                match self.board.parse_uci_move(s) {
                    Some(m) => {
                        self.board.make(m);
                        self.hist.push(self.board.hash);
                    }
                    None => {
                        println!("info string illegal move {s}");
                        break;
                    }
                }
            }
        }
    }

    fn go(&mut self, tokens: &[&str]) {
        self.finish();
        let mut limits = Limits::default();
        let mut i = 1;
        let num = |i: usize| tokens.get(i + 1).and_then(|s| s.parse::<i64>().ok()).map(|v| v.max(0) as u64);
        while i < tokens.len() {
            match tokens[i] {
                "wtime" => limits.wtime = num(i),
                "btime" => limits.btime = num(i),
                "winc" => limits.winc = num(i),
                "binc" => limits.binc = num(i),
                "movestogo" => limits.movestogo = num(i),
                "movetime" => limits.movetime = num(i),
                "depth" => limits.depth = num(i).map(|d| d as i32),
                "nodes" => limits.nodes = num(i),
                "infinite" => limits.infinite = true,
                _ => {}
            }
            i += 1;
        }
        self.stop.store(false, Ordering::Relaxed);
        let mut s = self.searcher.take().unwrap();
        let board = self.board;
        let hist = self.hist.clone();
        let handle = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                let r = s.search(&board, &limits, &hist);
                println!("bestmove {}", r.best.to_uci());
                s
            })
            .expect("could not start search thread");
        self.worker = Some(handle);
    }

    fn setoption(&mut self, tokens: &[&str]) {
        // setoption name <Name with spaces> value <v>
        let name_at = tokens.iter().position(|&t| t == "name");
        let value_at = tokens.iter().position(|&t| t == "value");
        let (Some(n), Some(v)) = (name_at, value_at) else { return };
        let name = tokens[n + 1..v].join(" ").to_lowercase();
        let value = tokens[v + 1..].join(" ");
        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    let s = self.searcher();
                    s.tt = crate::tt::TT::new(mb.clamp(1, 4096));
                }
            }
            "move overhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.searcher().move_overhead = ms.min(5000);
                }
            }
            "contempt" => {
                if let Ok(cp) = value.parse::<i32>() {
                    self.searcher().contempt = cp.clamp(0, 100);
                }
            }
            "evalfile" => {
                self.finish();
                let v = value.trim();
                if v.is_empty() || v == "<built-in>" {
                    crate::nnue::set_net(None);
                    crate::nnue::init();
                    println!("info string using built-in evaluation");
                } else if v == "<none>" || v == "hce" {
                    crate::nnue::set_net(None);
                    println!("info string using hand-written evaluation");
                } else {
                    match crate::nnue::load_file(v) {
                        Ok(()) => println!("info string loaded network {v}"),
                        Err(e) => println!("info string {e}"),
                    }
                }
            }
            "max think time" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.searcher().max_think_ms = ms;
                }
            }
            _ => {}
        }
    }
}

pub fn run() {
    let stop = Arc::new(AtomicBool::new(false));
    let board = Board::startpos();
    let mut uci = Uci {
        board,
        hist: vec![board.hash],
        searcher: Some(Searcher::new(64, stop.clone())),
        stop,
        worker: None,
    };

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                println!("id name {NAME} {VERSION}");
                println!("id author Ember team");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Move Overhead type spin default 30 min 0 max 5000");
                println!("option name Max Think Time type spin default 10000 min 0 max 3600000");
                println!("option name Contempt type spin default 25 min 0 max 100");
                println!("option name EvalFile type string default <built-in>");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => uci.searcher().clear(),
            "position" => {
                uci.finish();
                uci.position(&tokens);
            }
            "go" => uci.go(&tokens),
            "stop" => uci.finish(),
            "setoption" => uci.setoption(&tokens),
            "d" => {
                uci.finish();
                println!("{}", uci.board.to_fen());
            }
            "bench" => {
                uci.finish();
                bench(tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(8));
            }
            "quit" => {
                uci.finish();
                break;
            }
            _ => {}
        }
    }
    uci.finish();
}