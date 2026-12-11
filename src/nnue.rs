//! Neural network evaluation (NNUE-style).
//!
//! Architecture: 768 inputs (2 colors x 6 piece types x 64 squares) feed a hidden layer of
//! HIDDEN neurons, computed twice: once from the side to move's point of view and once from
//! the opponent's (board flipped). Both halves go through SCReLU (clamp to [0, 1], then
//! square) and into a single output neuron. Weights are stored as 16-bit integers.
//!
//! File format (little endian): magic "EMBRNN01", u32 hidden size, then
//! i16 feature weights [768 x HIDDEN] (feature-major), i16 feature biases [HIDDEN],
//! i16 output weights [2 x HIDDEN] (side to move first), i32 output bias.

use crate::board::Board;
use crate::types::*;
use std::sync::atomic::{AtomicPtr, Ordering};

pub const HIDDEN: usize = 256;
pub const INPUTS: usize = 768;
pub const QA: i32 = 255;
pub const QB: i32 = 128;
pub const SCALE: i32 = 400;
const MAGIC: &[u8; 8] = b"EMBRNN01";

/// Hidden-layer values for both points of view: [white's view, black's view].
pub type Accumulator = [[i16; HIDDEN]; 2];

pub struct Network {
    pub feature_weights: Vec<i16>,
    pub feature_bias: Vec<i16>,
    pub output_weights: Vec<i16>,
    pub output_bias: i32,
}

/// The network built into the program (empty file = none).
static EMBEDDED: &[u8] = include_bytes!("../nets/default.nnue");

static NET: AtomicPtr<Network> = AtomicPtr::new(std::ptr::null_mut());

/// Input index of a piece as seen from `persp`'s side: own pieces first, board flipped for Black.
#[inline(always)]
pub fn feature(persp: usize, color: usize, pt: usize, sq: usize) -> usize {
    let (side, square) = if persp == WHITE { (color, sq) } else { (1 - color, sq ^ 56) };
    side * 384 + pt * 64 + square
}

impl Network {
    pub fn from_bytes(data: &[u8]) -> Result<Network, String> {
        if data.len() < 12 || &data[..8] != MAGIC {
            return Err("not an Ember network file".into());
        }
        let hidden = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if hidden != HIDDEN {
            return Err(format!("network has {hidden} hidden neurons, this build expects {HIDDEN}"));
        }
        let expected = 12 + 2 * (INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN) + 4;
        if data.len() != expected {
            return Err(format!("network file is {} bytes, expected {expected}", data.len()));
        }
        let mut pos = 12;
        let mut read_i16 = |n: usize| -> Vec<i16> {
            let v = data[pos..pos + 2 * n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
            pos += 2 * n;
            v
        };
        let feature_weights = read_i16(INPUTS * HIDDEN);
        let feature_bias = read_i16(HIDDEN);
        let output_weights = read_i16(2 * HIDDEN);
        let output_bias = i32::from_le_bytes(data[expected - 4..].try_into().unwrap());
        Ok(Network { feature_weights, feature_bias, output_weights, output_bias })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
        for v in self.feature_weights.iter().chain(&self.feature_bias).chain(&self.output_weights) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.output_bias.to_le_bytes());
        out
    }

    /// Accumulator built from scratch for a board.
    pub fn refresh(&self, b: &Board) -> Accumulator {
        let mut acc = [[0i16; HIDDEN]; 2];
        acc[0].copy_from_slice(&self.feature_bias);
        acc[1].copy_from_slice(&self.feature_bias);
        let mut occ = b.occupied();
        while occ != 0 {
            let sq = pop_lsb(&mut occ);
            let p = b.mailbox[sq];
            self.update(&mut acc, piece_color(p), piece_type(p), sq, true);
        }
        acc
    }

    /// Adds (or removes) one piece's contribution to both halves of an accumulator.
    #[inline]
    pub fn update(&self, acc: &mut Accumulator, color: usize, pt: usize, sq: usize, add: bool) {
        for persp in [WHITE, BLACK] {
            let f = feature(persp, color, pt, sq) * HIDDEN;
            let w = &self.feature_weights[f..f + HIDDEN];
            if add {
                for (a, &x) in acc[persp].iter_mut().zip(w) {
                    *a = a.wrapping_add(x);
                }
            } else {
                for (a, &x) in acc[persp].iter_mut().zip(w) {
                    *a = a.wrapping_sub(x);
                }
            }
        }
    }

    /// Applies one move's feature changes in a single pass over each half of the
    /// accumulator: `subs` are pieces taken off squares, `adds` pieces put on squares,
    /// each as (color, piece type, square). Same result as separate `update` calls.
    #[inline]
    pub fn apply_delta(&self, acc: &mut Accumulator, subs: &[(usize, usize, usize)], adds: &[(usize, usize, usize)]) {
        let w = &self.feature_weights;
        for persp in [WHITE, BLACK] {
            let row = |&(c, pt, sq): &(usize, usize, usize)| -> &[i16; HIDDEN] {
                let f = feature(persp, c, pt, sq) * HIDDEN;
                w[f..f + HIDDEN].try_into().unwrap()
            };
            let a = &mut acc[persp];
            match (subs.len(), adds.len()) {
                (1, 1) => {
                    let (s0, a0) = (row(&subs[0]), row(&adds[0]));
                    for i in 0..HIDDEN {
                        a[i] = a[i].wrapping_add(a0[i]).wrapping_sub(s0[i]);
                    }
                }
                (2, 1) => {
                    let (s0, s1, a0) = (row(&subs[0]), row(&subs[1]), row(&adds[0]));
                    for i in 0..HIDDEN {
                        a[i] = a[i].wrapping_add(a0[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]);
                    }
                }
                (2, 2) => {
                    let (s0, s1, a0, a1) = (row(&subs[0]), row(&subs[1]), row(&adds[0]), row(&adds[1]));
                    for i in 0..HIDDEN {
                        a[i] = a[i].wrapping_add(a0[i]).wrapping_add(a1[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]);
                    }
                }
                _ => {
                    for x in adds {
                        let r = row(x);
                        for i in 0..HIDDEN {
                            a[i] = a[i].wrapping_add(r[i]);
                        }
                    }
                    for x in subs {
                        let r = row(x);
                        for i in 0..HIDDEN {
                            a[i] = a[i].wrapping_sub(r[i]);
                        }
                    }
                }
            }
        }
    }

    /// Evaluation in centipawns from the side to move's point of view, using the board's
    /// incrementally updated accumulator.
    pub fn evaluate(&self, b: &Board) -> i32 {
        self.evaluate_acc(&b.acc, b.side)
    }

    #[inline]
    pub fn evaluate_acc(&self, acc: &Accumulator, side: usize) -> i32 {
        let sum = screlu_dot(&acc[side], &self.output_weights[..HIDDEN])
            + screlu_dot(&acc[1 - side], &self.output_weights[HIDDEN..]);
        let out = sum / QA as i64 + self.output_bias as i64;
        (out * SCALE as i64 / (QA * QB) as i64) as i32
    }
}

/// The active network, if any.
#[inline(always)]
pub fn net() -> Option<&'static Network> {
    let p = NET.load(Ordering::Relaxed);
    if p.is_null() { None } else { Some(unsafe { &*p }) }
}

/// Installs a network for all future evaluations (the old one is simply leaked; nets are small).
pub fn set_net(n: Option<Network>) {
    let p = match n {
        Some(n) => Box::into_raw(Box::new(n)),
        None => std::ptr::null_mut(),
    };
    NET.store(p, Ordering::Relaxed);
}

/// Loads the built-in network at startup, if this build has one.
pub fn init() {
    if !EMBEDDED.is_empty() {
        match Network::from_bytes(EMBEDDED) {
            Ok(n) => set_net(Some(n)),
            Err(e) => eprintln!("built-in network ignored: {e}"),
        }
    }
}

pub fn load_file(path: &str) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| format!("can't read {path}: {e}"))?;
    set_net(Some(Network::from_bytes(&data)?));
    Ok(())
}

/// Sum of clamp(x, 0, QA)^2 * w. Each term fits in 32 bits (255^2 * 253 < 2^24), and 64
/// of them still fit, so blocks of 64 are summed in fast 32-bit math, then widened.
#[inline]
fn screlu_dot(x: &[i16; HIDDEN], w: &[i16]) -> i64 {
    let mut total: i64 = 0;
    for (xc, wc) in x.chunks_exact(64).zip(w.chunks_exact(64)) {
        let mut s: i32 = 0;
        for i in 0..64 {
            let v = (xc[i] as i32).clamp(0, QA);
            s += v * v * wc[i] as i32;
        }
        total += s as i64;
    }
    total
}
