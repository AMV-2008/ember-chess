//! Search: iterative deepening + aspiration windows + principal variation search,
//! with a transposition table, null-move pruning, reverse futility pruning,
//! ProbCut, late move reductions/pruning, futility pruning, and SEE capture pruning.

use crate::board::Board;
use crate::eval::{evaluate, insufficient_material};
use crate::tt::*;
use crate::types::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32000;
pub const MATE: i32 = 30000;
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32 * 2;

const HIST_MAX: i32 = 16384;
/// Offset into the per-ply stack so looking back up to 4 plies from the root is safe.
const SS_OFF: usize = 4;

/// What the search remembers about each ply on the current path.
#[derive(Clone, Copy)]
struct Frame {
    /// Piece that moved into this ply's child (NO_PIECE for a null move or nothing yet).
    piece: u8,
    to: u8,
}

const EMPTY_FRAME: Frame = Frame { piece: NO_PIECE, to: 0 };
/// "No static eval at this ply" (the side to move was in check).
const NO_EVAL: i32 = -INF - 1;

const CORR_SIZE: usize = 16384;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 32;

/// Index of the current pawn structure in the correction table.
#[inline(always)]
fn pawn_index(b: &Board) -> usize {
    let w = b.pieces[PAWN] & b.colors[WHITE];
    let k = b.pieces[PAWN] & b.colors[BLACK];
    ((w.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93)) >> 50) as usize
}

#[inline(always)]
fn cont_idx(prev_piece: u8, prev_to: u8, piece: u8, to: usize) -> usize {
    ((prev_piece as usize * 64 + prev_to as usize) * 12 + piece as usize) * 64 + to
}

#[inline(always)]
fn hist_bonus(depth: i32) -> i32 {
    (300 * depth - 250).clamp(0, 2500)
}

#[inline(always)]
fn gravity(h: &mut i16, bonus: i32) {
    let v = *h as i32;
    *h = (v + bonus - v * bonus.abs() / HIST_MAX) as i16;
}

#[derive(Default, Clone, Debug)]
pub struct Limits {
    pub depth: Option<i32>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u64>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

pub struct Searcher {
    pub tt: TT,
    pub stop: Arc<AtomicBool>,
    pub move_overhead: u64,
    pub contempt: i32,
    root_side: usize,
    /// Thinking-time cap (ms) when the GUI gives no clock and no move time, e.g. a bare
    /// depth limit. 0 = no cap. Infinite analysis is never capped.
    pub max_think_ms: u64,
    pub silent: bool,
    nodes: u64,
    start: Instant,
    soft_ms: u64,
    hard_ms: u64,
    node_limit: u64,
    stopped: bool,
    root_depth: i32,
    seldepth: usize,
    killers: [[Move; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    /// Continuation history: how good a quiet move was after earlier moves on the path.
    cont: Vec<i16>,
    /// Capture history: [moving piece][to][captured piece type].
    capt: Vec<i16>,
    ss: [Frame; MAX_PLY + SS_OFF + 1],
    /// Static eval at each ply on the current path (NO_EVAL when in check).
    evals: [i32; MAX_PLY + SS_OFF + 1],
    /// Move to leave out at each ply (singular-extension verification searches).
    excluded: [Move; MAX_PLY + 1],
    /// Correction history: how far the network's eval has tended to be off for a
    /// given pawn structure, learned from search results. [side][pawn index].
    corr: Vec<i32>,
    hist: Vec<u64>,
    pv: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    lmr: [[i32; 64]; 64],
}

pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub nodes: u64,
    pub depth: i32,
}

fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s - ply as i32
    } else if s <= -MATE_BOUND {
        s + ply as i32
    } else {
        s
    }
}

pub fn format_score(score: i32) -> String {
    if score >= MATE_BOUND {
        format!("mate {}", (MATE - score + 1) / 2)
    } else if score <= -MATE_BOUND {
        format!("mate -{}", (MATE + score) / 2)
    } else {
        format!("cp {score}")
    }
}

impl Searcher {
    pub fn new(hash_mb: usize, stop: Arc<AtomicBool>) -> Box<Searcher> {
        let mut lmr = [[0i32; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, r) in row.iter_mut().enumerate().skip(1) {
                *r = (0.77 + (d as f64).ln() * (m as f64).ln() / 2.36) as i32;
            }
        }
        Box::new(Searcher {
            tt: TT::new(hash_mb),
            stop,
            move_overhead: 30,
            contempt: 0,
            root_side: WHITE,
            max_think_ms: 10_000,
            silent: false,
            nodes: 0,
            start: Instant::now(),
            soft_ms: u64::MAX,
            hard_ms: u64::MAX,
            node_limit: u64::MAX,
            stopped: false,
            root_depth: 0,
            seldepth: 0,
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            cont: vec![0; 12 * 64 * 12 * 64],
            capt: vec![0; 12 * 64 * 6],
            ss: [EMPTY_FRAME; MAX_PLY + SS_OFF + 1],
            evals: [NO_EVAL; MAX_PLY + SS_OFF + 1],
            excluded: [Move::NULL; MAX_PLY + 1],
            corr: vec![0; 2 * CORR_SIZE],
            hist: Vec::new(),
            pv: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            lmr,
        })
    }

    /// Forget everything learned (new game).
    pub fn clear(&mut self) {
        self.tt.clear();
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
        self.cont.iter_mut().for_each(|h| *h = 0);
        self.capt.iter_mut().for_each(|h| *h = 0);
        self.corr.iter_mut().for_each(|h| *h = 0);
    }

    fn set_time(&mut self, b: &Board, limits: &Limits) {
        self.soft_ms = u64::MAX;
        self.hard_ms = u64::MAX;
        if limits.infinite {
            return;
        }
        if let Some(mt) = limits.movetime {
            let t = mt.saturating_sub(self.move_overhead).max(1);
            self.soft_ms = t;
            self.hard_ms = t;
            return;
        }
        let (time, inc) = if b.side == WHITE {
            (limits.wtime, limits.winc.unwrap_or(0))
        } else {
            (limits.btime, limits.binc.unwrap_or(0))
        };
        match time {
            Some(t) => {
                let avail = t.saturating_sub(self.move_overhead).max(1);
                let mtg = limits.movestogo.map(|m| (m + 1).min(30)).unwrap_or(30).max(2);
                let soft = (avail / mtg + inc *
