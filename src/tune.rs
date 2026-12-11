//! Training data extraction and Texel tuning of the evaluation.
//!
//! `ember extract games.bin positions.txt` turns exported database games into quiet
//! positions labeled with the game result. `ember tune positions.txt` then adjusts every
//! evaluation value so that the evaluation predicts those results as well as possible,
//! and writes them to src/tuned.rs.

use crate::board::Board;
use crate::eval::*;
use crate::types::*;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

// ----------------------------------------------------------------------------------
// Extraction
// ----------------------------------------------------------------------------------

fn qsearch(b: &Board, mut alpha: i32, beta: i32, ply: u32) -> i32 {
    let stand = evaluate(b);
    if stand >= beta || ply > 40 {
        return stand;
    }
    if stand > alpha {
        alpha = stand;
    }
    let mut list = MoveList::new();
    b.gen_moves(&mut list, true);
    let mut best = stand;
    for &m in list.as_slice() {
        if (m.is_promo() && m.promo_piece() != QUEEN) || !b.see_ge(m, 0) {
            continue;
        }
        let mut nb = *b;
        if !nb.make(m) {
            continue;
        }
        let s = -qsearch(&nb, -beta, -alpha, ply + 1);
        if s > best {
            best = s;
            if s > alpha {
                alpha = s;
                if s >= beta {
                    break;
                }
            }
        }
    }
    best
}

/// Decodes one En Croissant move: from/to in the low 6 bits; castling is stored as the
/// king capturing its own rook; promotion piece in the top 2 bits of the second byte.
fn decode_move(b: &Board, b0: u8, b1: u8) -> Option<Move> {
    let from = (b0 & 63) as usize;
    let to = (b1 & 63) as usize;
    let legal = b.legal_moves();
    let p = b.mailbox[from];
    let q = b.mailbox[to];
    if p != NO_PIECE && q != NO_PIECE && piece_type(p) == KING && piece_type(q) == ROOK && piece_color(p) == piece_color(q) {
        let flag = if to % 8 > from % 8 { Move::KING_CASTLE } else { Move::QUEEN_CASTLE };
        return legal.into_iter().find(|m| m.flags() == flag);
    }
    let want = [QUEEN, ROOK, BISHOP, KNIGHT][(b1 >> 6) as usize];
    let mut found = None;
    for m in legal {
        if m.from() == from && m.to() == to {
            if !m.is_promo() || m.promo_piece() == want {
                return Some(m);
            }
            found = Some(m);
        }
    }
    found
}

/// Writes one opening position per game: the position after a random 8-14 plies of a real game.
pub fn openings(input: &str, output: &str) {
    let mut data = Vec::new();
    std::fs::File::open(input).expect("open games").read_to_end(&mut data).unwrap();
    let mut out = BufWriter::new(std::fs::File::create(output).expect("create output"));
    let mut rng = crate::attacks::Rng::new(11);
    let (mut pos, mut n) = (0usize, 0u64);
    while pos + 3 <= data.len() {
        let plies = u16::from_le_bytes([data[pos + 1], data[pos + 2]]) as usize;
        pos += 3;
        let moves = &data[pos..pos + 2 * plies];
        pos += 2 * plies;
        let target = 8 + (rng.next() % 7) as usize;
        if plies < target + 10 {
            continue;
        }
        let mut b = Board::startpos();
        let mut ok = true;
        for i in 0..target {
            match decode_move(&b, moves[2 * i], moves[2 * i + 1]) {
                Some(m) => {
                    b.make(m);
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !b.legal_moves().is_empty() {
            writeln!(out, "{}", b.to_fen()).unwrap();
            n += 1;
        }
    }
    eprintln!("{n} opening positions");
}

pub fn extract(input: &str, output: &str) {
    let mut data = Vec::new();
    std::fs::File::open(input).expect("open games").read_to_end(&mut data).unwrap();
    let mut out = BufWriter::new(std::fs::File::create(output).expect("create output"));
    let (mut pos, mut games, mut bad_games, mut written) = (0usize, 0u64, 0u64, 0u64);
    let mut rng = crate::attacks::Rng::new(7);
    while pos + 3 <= data.len() {
        let result = data[pos];
        let plies = u16::from_le_bytes([data[pos + 1], data[pos + 2]]) as usize;
        pos += 3;
        let moves = &data[pos..pos + 2 * plies];
        pos += 2 * plies;
        games += 1;

        // Decode the whole game first; skip games we can't fully follow.
        let mut b = Board::startpos();
        let mut boards = Vec::with_capacity(plies);
        let mut ok = true;
        for i in 0..plies {
            match decode_move(&b, moves[2 * i], moves[2 * i + 1]) {
                Some(m) => {
                    b.make(m);
                    boards.push(b);
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            bad_games += 1;
            continue;
        }

        let label = ["0.0", "0.5", "1.0"][result as usize];
        let candidates = plies.saturating_sub(16);
        if candidates == 0 {
            continue;
        }
        let per_game = 10.min(candidates);
        let mut taken = 0;
        let mut tries = 0;
        while taken < per_game && tries < per_game * 4 {
            tries += 1;
            let idx = 16 + (rng.next() as usize % candidates);
            let bd = &boards[idx - 1];
            if bd.in_check() {
                continue;
            }
            let e = evaluate(bd);
            if qsearch(bd, -32000, 32000, 0) != e {
                continue; // not quiet: a capture changes the evaluation
            }
            writeln!(out, "{};{}", bd.to_fen(), label).unwrap();
            taken += 1;
            written += 1;
        }
        if games % 50_000 == 0 {
            eprintln!("{games} games, {written} positions");
        }
    }
    eprintln!("done: {games} games ({bad_games} skipped), {written} positions");
}

// ----------------------------------------------------------------------------------
// Tuning
// ----------------------------------------------------------------------------------

struct Dense {
    coefs: Vec<i32>,
    touched: Vec<usize>,
}

impl Tracer for Dense {
    #[inline]
    fn add(&mut self, idx: usize, coef: i32) {
        if coef == 0 {
            return;
        }
        if self.coefs[idx] == 0 {
            self.touched.push(idx);
        }
        self.coefs[idx] += coef;
    }
}

struct Entry {
    start: u32,
    len: u16,
    phase: u8,
    scale: u8,
    result: f32,
}

struct Data {
    entries: Vec<Entry>,
    feats: Vec<(u16, i16)>,
}

fn load(path: &str, limit: usize) -> Data {
    let f = BufReader::new(std::fs::File::open(path).expect("open positions"));
    let init = default_params();
    let mut d = Data { entries: Vec::new(), feats: Vec::new() };
    let mut tr = Dense { coefs: vec![0; NUM_PARAMS], touched: Vec::new() };
    for line in f.lines() {
        let line = line.unwrap();
        // "fen;result" or "fen;score;result": the result is always the last field.
        let Some((fen, res)) = line.split_once(';').map(|(f, _)| (f, line.rsplit(';').next().unwrap_or(""))) else { continue };
        let Ok(b) = Board::from_fen(fen) else { continue };
        let result: f32 = res.trim().parse().unwrap_or(0.5);
        tr.touched.clear();
        let (_, phase, scale) = eval_core(&b, &init, &mut tr);
        let start = d.feats.len() as u32;
        for &i in &tr.touched {
            let c = tr.coefs[i];
            if c != 0 {
                d.feats.push((i as u16, c as i16));
            }
            tr.coefs[i] = 0;
        }
        d.entries.push(Entry { start, len: (d.feats.len() as u32 - start) as u16, phase: phase as u8, scale: scale as u8, result });
        if d.entries.len() >= limit {
            break;
        }
    }
    d
}

#[inline]
fn entry_eval(e: &Entry, feats: &[(u16, i16)], p: &[[f64; 2]]) -> f64 {
    let (mut mg, mut eg) = (0.0, 0.0);
    for &(i, c) in &feats[e.start as usize..e.start as usize + e.len as usize] {
        mg += p[i as usize][0] * c as f64;
        eg += p[i as usize][1] * c as f64;
    }
    let ph = e.phase as f64;
    (mg * ph + eg * (24.0 - ph) * e.scale as f64 / 128.0) / 24.0
}

#[inline]
fn sigmoid(k: f64, e: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-k * e / 400.0))
}

fn loss(d: &Data, p: &[[f64; 2]], k: f64) -> f64 {
    let chunks: Vec<&[Entry]> = d.entries.chunks(d.entries.len().div_ceil(2)).collect();
    let total: f64 = std::thread::scope(|s| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|c| s.spawn(move || c.iter().map(|e| (e.result as f64 - sigmoid(k, entry_eval(e, &d.feats, p))).powi(2)).sum::<f64>()))
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total / d.entries.len() as f64
}

fn gradient(d: &Data, p: &[[f64; 2]], k: f64) -> Vec<[f64; 2]> {
    let chunks: Vec<&[Entry]> = d.entries.chunks(d.entries.len().div_ceil(2)).collect();
    let parts: Vec<Vec<[f64; 2]>> = std::thread::scope(|s| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|c| {
                s.spawn(move || {
                    let mut g = vec![[0.0f64; 2]; NUM_PARAMS];
                    let kk = k * std::f64::consts::LN_10 / 400.0;
                    for e in c.iter() {
                        let s_ = sigmoid(k, entry_eval(e, &d.feats, p));
                        let base = (s_ - e.result as f64) * s_ * (1.0 - s_) * kk;
                        let ph = e.phase as f64 / 24.0;
                        let egw = (1.0 - ph) * e.scale as f64 / 128.0;
                        for &(i, c) in &d.feats[e.start as usize..e.start as usize + e.len as usize] {
                            g[i as usize][0] += base * c as f64 * ph;
                            g[i as usize][1] += base * c as f64 * egw;
                        }
                    }
                    g
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![[0.0f64; 2]; NUM_PARAMS];
    for part in parts {
        for (a, b) in g.iter_mut().zip(part) {
            a[0] += b[0];
            a[1] += b[1];
        }
    }
    g
}

pub fn tune(path: &str, epochs: usize, out_path: &str, freeze_tables: bool, lambda: f64) {
    let t0 = std::time::Instant::now();
    let d = load(path, usize::MAX);
    eprintln!("loaded {} positions, {} features in {:.1}s", d.entries.len(), d.feats.len(), t0.elapsed().as_secs_f64());

    let mut p: Vec<[f64; 2]> = default_params().iter().map(|s| [s.0 as f64, s.1 as f64]).collect();
    let p0 = p.clone();
    // Piece values and square tables can be frozen: the database rarely shows material
    // imbalances in the middlegame (players resign first), so it can't teach those well.
    let frozen = |i: usize| freeze_tables && i < MOB_N;
    eprintln!("freeze tables: {freeze_tables}, regularization: {lambda}");

    // Scaling constant K: how strongly an evaluation edge predicts the result.
    let (mut best_k, mut best_l) = (0.0, f64::MAX);
    let mut k = 0.2;
    while k <= 3.0 {
        let l = loss(&d, &p, k);
        if l < best_l {
            best_l = l;
            best_k = k;
        }
        k += 0.1;
    }
    let k = best_k;
    eprintln!("K = {k:.2}, starting loss {best_l:.6}");

    // Adam over all parameters, full batch.
    let n = d.entries.len() as f64;
    let (lr, b1, b2, eps) = (1.0, 0.9, 0.999, 1e-8);
    let mut m = vec![[0.0f64; 2]; NUM_PARAMS];
    let mut v = vec![[0.0f64; 2]; NUM_PARAMS];
    for epoch in 1..=epochs {
        let g = gradient(&d, &p, k);
        for i in 0..NUM_PARAMS {
            for j in 0..2 {
                if frozen(i) {
                    continue;
                }
                let gi = g[i][j] / n + lambda * (p[i][j] - p0[i][j]);
                m[i][j] = b1 * m[i][j] + (1.0 - b1) * gi;
                v[i][j] = b2 * v[i][j] + (1.0 - b2) * gi * gi;
                let mh = m[i][j] / (1.0 - b1.powi(epoch as i32));
                let vh = v[i][j] / (1.0 - b2.powi(epoch as i32));
                p[i][j] -= lr * mh / (vh.sqrt() + eps);
            }
        }
        if epoch % 100 == 0 || epoch == epochs {
            eprintln!("epoch {epoch}: loss {:.6} ({:.0}s)", loss(&d, &p, k), t0.elapsed().as_secs_f64());
            write_params(&p, out_path);
        }
    }
}

fn write_params(p: &[[f64; 2]], path: &str) {
    let mut s = String::from("//! Tuned evaluation values, written by `ember tune`. Empty = use the defaults in eval.rs.\n#[rustfmt::skip]\npub const TUNED: &[(i32, i32)] = &[\n");
    for (i, v) in p.iter().enumerate() {
        s.push_str(&format!("({}, {}),", v[0].round() as i32, v[1].round() as i32));
        if i % 8 == 7 {
            s.push('\n');
        }
    }
    s.push_str("\n];\n");
    std::fs::write(path, s).expect("write tuned params");
}
