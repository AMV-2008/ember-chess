mod attacks;
mod board;
mod datagen;
mod datastats;
mod eval;
mod nnue;
mod perft;
mod train;
mod search;
mod tt;
mod tune;
mod tuned;
mod types;
mod uci;

use board::Board;

fn main() {
    attacks::init();
    nnue::init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("perft") => {
            // ember perft <depth> [fen...]
            let depth: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
            let fen = if args.len() > 3 { args[3..].join(" ") } else { board::STARTPOS.to_string() };
            let b = Board::from_fen(&fen).expect("bad FEN");
            perft::divide(&b, depth);
        }
        Some("perftsuite") => {
            let depth: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
            let ok = perft::run_suite(depth, false);
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some("perftcheck") => {
            let depth: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
            let ok = perft::run_suite(depth, true);
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some("evalcheck") => {
            // Plays random games and checks eval(position) == eval(mirrored position).
            // With a network file argument, also checks the incrementally updated network
            // state against a from-scratch rebuild at every position.
            if let Some(path) = args.get(2) {
                nnue::load_file(path).expect("load network");
            }
            let mut acc_bad = 0;
            let mut rng = attacks::Rng::new(42);
            let mut checked = 0;
            let mut bad = 0;
            for _game in 0..400 {
                let mut b = Board::startpos();
                for _ply in 0..120 {
                    let moves = b.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    if let Some(n) = nnue::net() {
                        if n.refresh(&b) != b.acc {
                            acc_bad += 1;
                        }
                    }
                    let e1 = eval::evaluate(&b);
                    let e2 = eval::evaluate(&b.mirrored());
                    checked += 1;
                    if e1 != e2 {
                        bad += 1;
                        if bad <= 5 {
                            println!("ASYMMETRIC {} vs {}: {}", e1, e2, b.to_fen());
                        }
                    }
                    let m = moves[(rng.next() % moves.len() as u64) as usize];
                    b.make(m);
                }
            }
            println!("{checked} positions checked, {bad} asymmetric, {acc_bad} network-state mismatches");
            std::process::exit(if bad == 0 && acc_bad == 0 { 0 } else { 1 });
        }
        Some("datagen") => {
            let games = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1000);
            let threads = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let nodes = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5000);
            datagen::run(&args[2], games, threads, nodes, args.get(6).map(|s| s.as_str()));
        }
        Some("openings") => tune::openings(&args[2], &args[3]),
        Some("datastats") => datastats::run(&args[2..]),
        Some("importnet") => train::import_raw(&args[2], &args[3]),
        Some("exportraw") => train::export_raw(&args[2], &args[3]),
        Some("train") => {
            // ember train <out.nnue> <epochs> <lambda> <data files...>
            let epochs = args[3].parse().expect("epochs");
            let lambda = args[4].parse().expect("lambda");
            train::train(&args[2], epochs, lambda, &args[5..]);
        }
        Some("extract") => tune::extract(&args[2], &args[3]),
        Some("tune") => {
            let epochs = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1000);
            let out = args.get(4).cloned().unwrap_or_else(|| "src/tuned.rs".to_string());
            let freeze = args.get(5).map(|s| s == "freeze").unwrap_or(false);
            let lambda = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            tune::tune(&args[2], epochs, &out, freeze, lambda);
        }
        Some("evals") => {
            // Prints White-relative static evals for "fen;..." lines (used to compare eval scales).
            use std::io::BufRead;
            let f = std::io::BufReader::new(std::fs::File::open(&args[2]).expect("open"));
            for line in f.lines().map_while(Result::ok) {
                let fen = line.split(';').next().unwrap_or("");
                if let Ok(b) = Board::from_fen(fen) {
                    let e = eval::evaluate(&b);
                    println!("{}", if b.side == types::WHITE { e } else { -e });
                }
            }
        }
        Some("bench") => {
            if let Some(path) = args.get(3) {
                nnue::load_file(path).expect("load network");
            }
            let depth: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
            uci::bench(depth);
        }
        _ => uci::run(),
    }
}
