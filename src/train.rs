//! CPU trainer for the neural network evaluation.
//!
//! usage: ember train <out.nnue> <epochs> <lambda> <data files...> [--val <files...>]
//! With --val, those whole files are the validation set (e.g. a different generation batch), so
//! positions from one game can't end up on both sides. Without it, 1% of positions at random.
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

/// One training position, packed into 32 bytes: occupied squares plus a 4-bit piece code
/// (color * 6 + type) for each occupied square in ascending square order.
struct Sample {
    occ: u64,
    pcs: [u8; 16],
    stm: u8,
    target: f32,
}

impl Sample {
    /// Calls f(square, piece code) for every piece, in ascending square order.
    #[inline]
    fn for_each_piece(&self, mut f: impl FnMut(usize, usize)) {
        let mut occ = self.occ;
        let mut k = 0usize;
        while occ != 0 {
            let sq = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            let p = ((self.pcs[k >> 1] >> ((k & 1) * 4)) & 15) as usize;
            f(sq, p);
            k += 1;
        }
    }
}

struct Dataset {
    samples: Vec<Sample>,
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
    let mut code_at = [255u8; 64];
    let (mut rank, mut file, mut count) = (7i32, 0i32, 0usize);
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
                    _ => return false,
                };
                let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                if !(0..8).contains(&rank) || !(0..8).contains(&file) || count >= 32 {
                    return false;
                }
                code_at[(rank * 8 + file) as usize] = (color * 6 + pt) as u8;
                count += 1;
                file += 1;
            }
        }
    }
    let (mut occ, mut pcs, mut k) = (0u64, [0u8; 16], 0usize);
    for sq in 0..64 {
        if code_at[sq] != 255 {
            occ |= 1u64 << sq;
            pcs[k >> 1] |= code_at[sq] << ((k & 1) * 4);
            k += 1;
        }
    }
    let stm = if side == "b" { BLACK } else { WHITE };
    let white_target = match score {
        Some(s) => lambda * result + (1.0 - lambda) * sigmoid(s / EVAL_SCALE),
        None => result,
    };
    let target = if stm == WHITE { white_target } else { 1.0 - white_target };
    d.samples.push(Sample { occ, pcs, stm: stm as u8, target });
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
        let mut n = 0usize;
        s.for_each_piece(|sq, p| {
            feats[0][n] = feature(stm, p / 6, p % 6, sq);
            feats[1][n] = feature(1 - stm, p / 6, p % 6, sq);
            n += 1;
        });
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

pub fn train(out_path: &str, epochs: usize, lambda: f32, all_files: &[String]) {
    let t0 = std::time::Instant::now();
    let split = all_files.iter().position(|f| f == "--val");
    let (files, val_files) = match split {
        Some(i) => (&all_files[..i], &all_files[i + 1..]),
        None => (all_files, &all_files[..0]),
    };
    let mut d = Dataset { samples: Vec::new() };
    let mut bad = 0u64;
    let mut n_train = 0usize;
    for (i, path) in files.iter().chain(val_files.iter()).enumerate() {
        if i == files.len() {
            n_train = d.samples.len();
        }
        let f = BufReader::with_capacity(1 << 20, std::fs::File::open(path).expect("open data"));
        for line in f.lines().map_while(Result::ok) {
            if !parse_into(&line, lambda, &mut d) {
                bad += 1;
            }
        }
        eprintln!("read {path}: {} positions so far", d.samples.len());
    }
    if val_files.is_empty() {
        n_train = d.samples.len();
    }
    eprintln!("{} positions ({bad} skipped) in {:.0}s", d.samples.len(), t0.elapsed().as_secs_f64());

    let mut rng = Rng::new(0xE3B0_C442_98FC_1C14);
    let (mut train_idx, val): (Vec<u32>, Vec<u32>) = if val_files.is_empty() {
        let mut order: Vec<u32> = (0..d.samples.len() as u32).collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let n_val = (order.len() / 100).clamp(1000.min(order.len()), 200_000);
        let (val, train_idx) = order.split_at(n_val);
        (train_idx.to_vec(), val.to_vec())
    } else {
        // Held-out files: at most 200k of their positions, spread evenly.
        let n_val_all = d.samples.len() - n_train;
        let step = n_val_all.div_ceil(200_000).max(1);
        let val = (n_train..d.samples.len()).step_by(step).map(|i| i as u32).collect();
        eprintln!("validation: {} positions from {} held-out file(s)", n_val_all.div_ceil(step), val_files.len());
        ((0..n_train as u32).collect(), val)
    };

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
        let mut pieces: Vec<(usize, usize)> = Vec::with_capacity(32);
        s.for_each_piece(|sq, p| pieces.push((sq, p)));
        for &(sq, p) in &pieces {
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

/// Imports a network trained elsewhere (bullet's raw.bin: little-endian f32 feature weights
/// [768 x HIDDEN, one row of HIDDEN per input], feature bias [HIDDEN], output weights
/// [2 x HIDDEN, side-to-move half first], output bias [1]) and writes an Ember .nnue file.
pub fn import_raw(raw_path: &str, out_path: &str) {
    let data = std::fs::read(raw_path).expect("read raw network");
    let floats: Vec<f32> = data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let expected = INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN + 1;
    assert!(
        floats.len() == expected,
        "raw network has {} floats, expected {expected} for hidden size {HIDDEN}",
        floats.len()
    );
    let (w1, rest) = floats.split_at(INPUTS * HIDDEN);
    let (b1, rest) = rest.split_at(HIDDEN);
    let (w2, rest) = rest.split_at(2 * HIDDEN);
    let m = Model { w1: w1.to_vec(), b1: b1.to_vec(), w2: w2.to_vec(), b2: rest[0] };
    let max = |v: &[f32]| v.iter().fold(0f32, |a, &x| a.max(x.abs()));
    eprintln!(
        "imported: max |w1| {:.3}, |b1| {:.3}, |w2| {:.3}, b2 {:.4}",
        max(&m.w1), max(&m.b1), max(&m.w2), m.b2
    );
    std::fs::write(out_path, m.quantize().to_bytes()).expect("write network");
}

/// The reverse of import_raw for an Ember .nnue (dequantised floats), used to test the importer.
pub fn export_raw(nnue_path: &str, raw_path: &str) {
    let n = Network::from_bytes(&std::fs::read(nnue_path).expect("read network")).expect("parse network");
    let mut out = Vec::new();
    let mut put = |x: f32| out.extend_from_slice(&x.to_le_bytes());
    n.feature_weights.iter().for_each(|&w| put(w as f32 / QA as f32));
    n.feature_bias.iter().for_each(|&b| put(b as f32 / QA as f32));
    n.output_weights.iter().for_each(|&w| put(w as f32 / QB as f32));
    put(n.output_bias as f32 / (QA * QB) as f32);
    std::fs::write(raw_path, out).expect("write raw");
}
