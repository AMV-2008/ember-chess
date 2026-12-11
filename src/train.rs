//! CPU trainer for the neural network evaluation.
//!
//! usage: ember train <out.nnue> <epochs> <lambda> <data files...>
//! Data lines are "fen;score;result" (score = Ember's search score from White's side, in
//! centipawns) or "fen;result". The training target blends the game result and the score:
//! target = lambda * result + (1 - lambda) * sigmoid(score / EVAL_SCALE). Lines without a
//! score use the result alone.

use crate::attacks::Rng;
use crate::nnue::{feature, Network, HIDDEN, INPUTS, QA, QB, SCALE};
use crate::types::*;
use std::io::{BufRead, BufReader};

/// Centipawns per unit of the sigmoid that turns a score into an expected result
/// (fitted on our self-play data: 1.2 * ln(10) / 400 = 1 / 145).
const EVAL_SCALE: f32 = 145.0;
const BATCH: usize = 16384;
const CLIP: f32 = 1.98;

struct Sample {
    start: u32,
    count: u8,
    stm: u8,
    target: f32,
}

struct Dataset {
    samples: Vec<Sample>,
    pieces: Vec<u16>, // square | piece << 6
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn parse_into(line: &str, lambda: f32, d: &mut Dataset) -> bool {
    let mut fields = line.split(';');
    let Some(fen) = fields.next() else { return false };
    let rest: Vec<&str> = fields.collect();
    let (score, result): (Option<f32>, f32) = match rest.as_slice() {
        [r] => (None, r.trim().parse().unwrap_or(-1.0)),
        [s, r] => (s.trim().parse().ok(), r.trim().parse().unwrap_or(-1.0)),
        _ => return false,
    };
    if !(0.0..=1.0).contains(&result) {
        return false;
    }
    let mut parts = fen.split_whitespace();
    let (Some(board), Some(side)) = (parts.next(), parts.next()) else { return false };
    let start = d.pieces.len();
    let (mut rank, mut file) = (7i32, 0i32);
    for ch in board.chars() {
        match ch {
            '/' => {
                rank -= 1;
                file = 0;
            }
            '1'..='8' => file += ch as i32 - '0' as i32,
            _ => {
                let pt = match ch.to_ascii_lowercase() {
                    'p' => PAWN,
                    'n' => KNIGHT,
                    'b' => BISHOP,
                    'r' => ROOK,
                    'q' => QUEEN,
                    'k' => KING,
                    _ => {
                        d.pieces.truncate(start);
                        return false;
                    }
                };
                let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                if !(0..8).contains(&rank) || !(0..8).contains(&file) || d.pieces.len() - start >= 32 {
                    d.pieces.truncate(start);
                    return false;
                }
                let sq = (rank * 8 + file) as u16;
                d.pieces.push(sq | ((color * 6 + pt) as u16) << 6);
                file += 1;
            }
        }
    }
    let stm = if side == "b" { BLACK } else { WHITE };
    let white_target = match score {
        Some(s) => lambda * result + (1.0 - lambda) * sigmoid(s / EVAL_SCALE),
        None => result,
    };
    let target = if stm == WHITE { white_target } else { 1.0 - white_target };
    d.samples.push(Sample { start: start as u32, count: (d.pieces.len() - start) as u8, stm: stm as u8, target });
    true
}

struct Model {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl Model {
    fn zeros() -> Model {
        Model { w1: vec![0.0; INPUTS * HIDDEN], b1: vec![0.0; HIDDEN], w2: vec![0.0; 2 * HIDDEN], b2: 0.0 }
    }

    fn random(rng: &mut Rng) -> Model {
        let mut uni = |scale: f32| ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * scale;
        let mut m = Model::zeros();
        m.w1.iter_mut().for_each(|w| *w = uni(0.1));
        m.w2.iter_mut().for_each(|w| *w = uni(0.05));
        m
    }

    fn quantize(&self) -> Network {
        let q16 = |x: f32| x.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        Network {
            feature_weights: self.w1.iter().map(|&w| q16(w * QA as f32)).collect(),
            feature_bias: self.b1.iter().map(|&b| q16(b * QA as f32)).collect(),
            output_weights: self.w2.iter().map(|&w| q16(w * QB as f32)).collect(),
            output_bias: (self.b2 * (QA * QB) as f32).round() as i32,
        }
    }
}

/// Forward (and, with `grad`, backward) pass over some samples. Returns the summed loss.
fn run_samples(m: &Model, d: &Dataset, idxs: &[u32], mut grad: Option<&mut Model>) -> f64 {
    let mut loss = 0.0f64;
    let mut acc = [[0f32; HIDDEN]; 2];
    let mut dacc = [[0f32; HIDDEN]; 2];
    let mut feats = [[0usize; 32]; 2];
    let k_out = SCALE as f32 / EVAL_SCALE;
    for &i in idxs {
        let s = &d.samples[i as usize];
        let stm = s.stm as usize;
        let n = s.count as usize;
        for k in 0..n {
            let code = d.pieces[s.start as usize + k];
            let (sq, p) = ((code & 63) as usize, (code >> 6) as usize);
            feats[0][k] = feature(stm, p / 6, p % 6, sq);
            feats[1][k] = feature(1 - stm, p / 6, p % 6, sq);
        }
        let mut out = m.b2;
        for side in 0..2 {
            let a = &mut acc[side];
            a.copy_from_slice(&m.b1);
            for &f in &feats[side][..n] {
                let row = &m.w1[f * HIDDEN..(f + 1) * HIDDEN];
                for (x, &w) in a.iter_mut().zip(row) {
                    *x += w;
                }
            }
            let w2 = &m.w2[side * HIDDEN..(side + 1) * HIDDEN];
            for j in 0..HIDDEN {
                let h = a[j].clamp(0.0, 1.0);
                out += h * h * w2[j];
            }
        }
        let pred = sigmoid(out * k_out);
        let err = pred - s.target;
        loss += (err * err) as f64;

        if let Some(g) = grad.as_deref_mut() {
            let dout = 2.0 * err * pred * (1.0 - pred) * k_out;
            g.b2 += dout;
            for side in 0..2 {
                let w2 = &m.w2[side * HIDDEN..(side + 1) * HIDDEN];
                let gw2 = &mut g.w2[side * HIDDEN..(side + 1) * HIDDEN];
                for j in 0..HIDDEN {
                    let a = acc[side][j];
                    let h = a.clamp(0.0, 1.0);
                    gw2[j] += dout * h * h;
                    dacc[side][j] = if a > 0.0 && a < 1.0 { dout * w2[j] * 2.0 * a } else { 0.0 };
                }
                for j in 0..HIDDEN {
                    g.b1[j] += dacc[side][j];
                }
                for &f in &feats[side][..n] {
                    let row = &mut g.w1[f * HIDDEN..(f + 1) * HIDDEN];
                    for (x, &dv) in row.iter_mut().zip(&dacc[side]) {
                        *x += dv;
                    }
                }
            }
        }
    }
    loss
}

fn parallel_loss(m: &Model, d: &Dataset, idxs: &[u32], threads: usize) -> f64 {
    let chunk = idxs.len().div_ceil(threads).max(1);
    let total: f64 = std::thread::scope(|sc| {
        let hs: Vec<_> = idxs.chunks(chunk).map(|c| sc.spawn(move || run_samples(m, d, c, None))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total / idxs.len().max(1) as f64
}

struct Adam {
    m: Model,
    v: Model,
    t: i32,
}

fn adam_update(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, bc1: f32, bc2: f32, scale: f32, clip: f32) {
    const B1: f32 = 0.9;
    const B2: f32 = 0.999;
    for i in 0..p.len() {
        let gi = g[i] * scale;
        m[i] = B1 * m[i] + (1.0 - B1) * gi;
        v[i] = B2 * v[i] + (1.0 - B2) * gi * gi;
        p[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + 1e-8);
        p[i] = p[i].clamp(-clip, clip);
    }
}

pub fn train(out_path: &str, epochs: usize, lambda: f32, files: &[String]) {
    let t0 = std::time::Instant::now();
    let mut d = Dataset { samples: Vec::new(), pieces: Vec::new() };
    let mut bad = 0u64;
    for path in files {
        let f = BufReader::with_capacity(1 << 20, std::fs::File::open(path).expect("open data"));
        for line in f.lines().map_while(Result::ok) {
            if !parse_into(&line, lambda, &mut d) {
                bad += 1;
            }
        }
        eprintln!("read {path}: {} positions so far", d.samples.len());
    }
    eprintln!("{} positions ({bad} skipped) in {:.0}s", d.samples.len(), t0.elapsed().as_secs_f64());

    let mut rng = Rng::new(0xE3B0_C442_98FC_1C14);
    let mut order: Vec<u32> = (0..d.samples.len() as u32).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let n_val = (order.len() / 100).clamp(1000.min(order.len()), 200_000);
    let (val, train_idx) = order.split_at(n_val);
    let mut train_idx = train_idx.to_vec();
    let val = val.to_vec();

    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let mut m = Model::random(&mut rng);
    let mut adam = Adam { m: Model::zeros(), v: Model::zeros(), t: 0 };
    let mut grads: Vec<Model> = (0..threads).map(|_| Model::zeros()).collect();

    eprintln!("validation loss before training: {:.6}", parallel_loss(&m, &d, &val, threads));
    for epoch in 1..=epochs {
        // Learning rate: 0.001, then lower for the last part of training.
        let progress = (epoch - 1) as f32 / epochs as f32;
        let lr = if progress < 0.6 { 1e-3 } else if progress < 0.85 { 3e-4 } else { 1e-4 };
        for i in (1..train_idx.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            train_idx.swap(i, j);
        }
        let mut train_loss = 0.0f64;
        for batch in train_idx.chunks(BATCH) {
            let chunk = batch.len().div_ceil(threads).max(1);
            let mref = &m;
            let dref = &d;
            train_loss += std::thread::scope(|sc| {
                let hs: Vec<_> = batch
                    .chunks(chunk)
                    .zip(grads.iter_mut())
                    .map(|(c, g)| {
                        sc.spawn(move || {
                            g.w1.iter_mut().for_each(|x| *x = 0.0);
                            g.b1.iter_mut().for_each(|x| *x = 0.0);
                            g.w2.iter_mut().for_each(|x| *x = 0.0);
                            g.b2 = 0.0;
                            run_samples(mref, dref, c, Some(g))
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum::<f64>()
            });
            // Sum the threads' gradients into the first buffer.
            let (first, rest) = grads.split_at_mut(1);
            for g in rest.iter() {
                for (a, b) in first[0].w1.iter_mut().zip(&g.w1) {
                    *a += b;
                }
                for (a, b) in first[0].b1.iter_mut().zip(&g.b1) {
                    *a += b;
                }
                for (a, b) in first[0].w2.iter_mut().zip(&g.w2) {
                    *a += b;
                }
                first[0].b2 += g.b2;
            }
            let g = &first[0];
            adam.t += 1;
            let bc1 = 1.0 - 0.9f32.powi(adam.t);
            let bc2 = 1.0 - 0.999f32.powi(adam.t);
            let scale = 1.0 / batch.len() as f32;
            adam_update(&mut m.w1, &g.w1, &mut adam.m.w1, &mut adam.v.w1, lr, bc1, bc2, scale, CLIP);
            adam_update(&mut m.b1, &g.b1, &mut adam.m.b1, &mut adam.v.b1, lr, bc1, bc2, scale, CLIP);
            adam_update(&mut m.w2, &g.w2, &mut adam.m.w2, &mut adam.v.w2, lr, bc1, bc2, scale, CLIP);
            let mut b2 = [m.b2];
            adam_update(&mut b2, &[g.b2], std::slice::from_mut(&mut adam.m.b2), std::slice::from_mut(&mut adam.v.b2), lr, bc1, bc2, scale, 100.0);
            m.b2 = b2[0];
        }
        let val_loss = parallel_loss(&m, &d, &val, threads);
        eprintln!(
            "epoch {epoch}/{epochs}: train loss {:.6}, validation loss {val_loss:.6}, lr {lr}, {:.0}s",
            train_loss / train_idx.len() as f64,
            t0.elapsed().as_secs_f64()
        );
        std::fs::write(out_path, m.quantize().to_bytes()).expect("write network");
    }
    check_quantization(&m, &d, &val[..val.len().min(2000)]);
}

/// Compares the trainer's floating-point evaluation with the quantized network the engine
/// will use, on some held-out positions. They should agree to within a few centipawns.
fn check_quantization(m: &Model, d: &Dataset, idxs: &[u32]) {
    let q = m.quantize();
    let (mut max_diff, mut sum_diff) = (0f32, 0f32);
    for &i in idxs {
        let s = &d.samples[i as usize];
        let stm = s.stm as usize;
        let mut accf = [m.b1.clone(), m.b1.clone()];
        let mut accq = [q.feature_bias.iter().map(|&x| x as i32).collect::<Vec<i32>>(), q.feature_bias.iter().map(|&x| x as i32).collect::<Vec<i32>>()];
        for k in 0..s.count as usize {
            let code = d.pieces[s.start as usize + k];
            let (sq, p) = ((code & 63) as usize, (code >> 6) as usize);
            for side in 0..2 {
                let persp = if side == 0 { stm } else { 1 - stm };
                let f = feature(persp, p / 6, p % 6, sq);
                for j in 0..HIDDEN {
                    accf[side][j] += m.w1[f * HIDDEN + j];
                    accq[side][j] += q.feature_weights[f * HIDDEN + j] as i32;
                }
            }
        }
        let mut outf = m.b2;
        let mut sumq: i64 = 0;
        for side in 0..2 {
            for j in 0..HIDDEN {
                let h = accf[side][j].clamp(0.0, 1.0);
                outf += h * h * m.w2[side * HIDDEN + j];
                let v = accq[side][j].clamp(0, QA) as i64;
                sumq += v * v * q.output_weights[side * HIDDEN + j] as i64;
            }
        }
        let evalf = outf * SCALE as f32;
        let evalq = ((sumq / QA as i64 + q.output_bias as i64) * SCALE as i64 / (QA * QB) as i64) as f32;
        let diff = (evalf - evalq).abs();
        max_diff = max_diff.max(diff);
        sum_diff += diff;
    }
    eprintln!("quantization check: mean |float - int| = {:.2} cp, max {:.2} cp", sum_diff / idxs.len() as f32, max_diff);
}
