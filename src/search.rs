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
            contempt: 25,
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
                let soft = (avail / mtg + inc * 3 / 4).min(avail / 4).max(1);
                let hard = (soft * 3).min(avail / 3).max(soft);
                self.soft_ms = soft;
                self.hard_ms = hard;
            }
            None => {
                // No clock at all (depth/nodes limit or a bare "go"): don't think forever.
                if self.max_think_ms > 0 {
                    self.soft_ms = self.max_think_ms;
                    self.hard_ms = self.max_think_ms;
                }
            }
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    #[inline]
    fn check_stop(&mut self) {
        if self.root_depth <= 1 {
            return; // always finish depth 1 so we have a move
        }
        if self.nodes & 1023 == 0
            && (self.stop.load(Ordering::Relaxed) || self.elapsed_ms() >= self.hard_ms)
        {
            self.stopped = true;
        }
        if self.nodes >= self.node_limit {
            self.stopped = true;
        }
    }

   fn draw_score(&self, b: &Board) -> Option<i32> {
        if b.halfmove >= 100 || insufficient_material(b) {
            return Some(0);
        }
        // Any earlier occurrence of this position since the last capture, pawn move or pass.
        let n = self.hist.len();
        let limit = (b.halfmove as usize).min(n - 1);
        let mut i = 2;
        while i <= limit {
            if self.hist[n - 1 - i] == b.hash {
                return Some(if b.side == self.root_side { -self.contempt } else { self.contempt });
            }
            i += 2;
        }
        None
    }

    /// Runs a search. `game_hist` holds the hashes of every position in the game so far,
    /// ending with the current one (needed to spot repetitions).
    pub fn search(&mut self, b: &Board, limits: &Limits, game_hist: &[u64]) -> SearchResult {
        let mut root = *b;
        root.refresh_accumulator();
        let b = &root;
        self.root_side = b.side;
        self.start = Instant::now();
        self.nodes = 0;
        self.stopped = false;
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        self.set_time(b, limits);
        self.tt.new_search();
        self.hist = game_hist.to_vec();
        if self.hist.last() != Some(&b.hash) {
            self.hist.push(b.hash);
        }
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.ss = [EMPTY_FRAME; MAX_PLY + SS_OFF + 1];
        self.evals = [NO_EVAL; MAX_PLY + SS_OFF + 1];
        for side in self.history.iter_mut() {
            for from in side.iter_mut() {
                for h in from.iter_mut() {
                    *h /= 2;
                }
            }
        }

        let legal = b.legal_moves();
        let mut result = SearchResult { best: legal.first().copied().unwrap_or(Move::NULL), score: 0, nodes: 0, depth: 0 };
        if legal.is_empty() {
            return result;
        }

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 8).clamp(1, MAX_PLY as i32 - 8);
        let timed = self.soft_ms != u64::MAX;
        let mut prev_score = 0;
        let mut last_best = Move::NULL;
        let mut stability = 0u32;

        for depth in 1..=max_depth {
            self.root_depth = depth;
            self.seldepth = 0;

            // Aspiration window: search a narrow window around the last score first.
            let mut delta = 25;
            let (mut alpha, mut beta) = if depth >= 5 {
                ((prev_score - delta).max(-INF), (prev_score + delta).min(INF))
            } else {
                (-INF, INF)
            };
            let mut score;
            loop {
                score = self.negamax(b, depth, alpha, beta, 0, true);
                if self.stopped {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INF);
                } else if score >= beta {
                    beta = (score + delta).min(INF);
                } else {
                    break;
                }
                delta *= 2;
                if delta > 1000 {
                    alpha = -INF;
                    beta = INF;
                }
            }
            if self.stopped {
                break;
            }
            let score_drop = if depth > 1 { prev_score - score } else { 0 };
            prev_score = score;
            if self.pv_len[0] > 0 {
                result.best = self.pv[0][0];
            }
            result.score = score;
            result.depth = depth;

            if result.best == last_best {
                stability += 1;
            } else {
                last_best = result.best;
                stability = 0;
            }

            if !self.silent {
                let ms = self.elapsed_ms().max(1);
                let pv: Vec<String> = self.pv[0][..self.pv_len[0]].iter().map(|m| m.to_uci()).collect();
                println!(
                    "info depth {depth} seldepth {} score {} nodes {} nps {} hashfull {} time {ms} pv {}",
                    self.seldepth,
                    format_score(score),
                    self.nodes,
                    self.nodes * 1000 / ms,
                    self.tt.hashfull(),
                    pv.join(" ")
                );
            }
            if timed {
                if legal.len() == 1 {
                    break;
                }
                // Adjust how much of soft_ms we spend based on best-move stability and score drops.
                let mut factor: u64 = 50;
                if depth >= 5 {
                    if stability >= 4 {
                        factor = factor.saturating_sub(15);
                    } else if stability >= 2 {
                        factor = factor.saturating_sub(7);
                    }
                    if score_drop >= 40 {
                        factor += 30;
                    } else if score_drop >= 15 {
                        factor += 15;
                    }
                }
                if self.elapsed_ms() >= self.soft_ms * factor / 100 {
                    break;
                }
            }
        }
        result.nodes = self.nodes;
        result
    }

    fn negamax(&mut self, b: &Board, mut depth: i32, mut alpha: i32, mut beta: i32, ply: usize, null_ok: bool) -> i32 {
        self.pv_len[ply] = 0;
        let in_check = b.in_check();
        if in_check {
            depth += 1; // check extension
        }
        if ply > 0 {
    if let Some(score) = self.draw_score(b) {
        return score;
    }
}
        if depth <= 0 {
            return self.qsearch(b, alpha, beta, ply);
        }

        self.nodes += 1;
        self.check_stop();
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let root = ply == 0;
        let pv_node = beta - alpha > 1;
        if !root {
            if ply >= MAX_PLY - 1 {
                return evaluate(b);
            }
            // Mate distance pruning: no point looking for longer mates than one already found.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let excluded = self.excluded[ply];
        let singular_search = excluded != Move::NULL;
        let mut tt_move = Move::NULL;
        let (mut tt_score, mut tt_depth, mut tt_flag) = (0, -1, 0u8);
        if let Some(e) = self.tt.probe(b.hash) {
            tt_move = Move(e.mv);
            let s = score_from_tt(e.score as i32, ply);
            (tt_score, tt_depth, tt_flag) = (s, e.depth as i32, e.flag);
            if !pv_node
                && !singular_search
                && e.depth as i32 >= depth
                && (e.flag == BOUND_EXACT
                    || (e.flag == BOUND_LOWER && s >= beta)
                    || (e.flag == BOUND_UPPER && s <= alpha))
            {
                return s;
            }
        }

        // Internal iterative reduction: with no remembered best move here, a full-depth
        // search is likely wasted; search a little shallower instead.
        if depth >= 4 && tt_move == Move::NULL && !singular_search {
            depth -= 1;
        }

        let static_eval = if in_check { -INF } else { self.corrected_eval(b) };
        self.evals[ply + SS_OFF] = if in_check { NO_EVAL } else { static_eval };
        // "Improving": our position looks better than it did two plies ago.
        let prev2 = self.evals[ply + SS_OFF - 2];
        let improving = !in_check && prev2 != NO_EVAL && static_eval > prev2;

        if !pv_node && !in_check && !singular_search {
            // Reverse futility pruning: we're so far ahead that a shallow search won't change it.
            if depth <= 7 && static_eval - 80 * (depth - improving as i32) >= beta && beta.abs() < MATE_BOUND {
                return static_eval;
            }
            // Null-move pruning: if passing still keeps us above beta, a real move will too.
            let non_pawn = b.colors[b.side] & !(b.pieces[PAWN] | b.pieces[KING]);
            if null_ok && depth >= 3 && static_eval >= beta && non_pawn != 0 && beta.abs() < MATE_BOUND {
                let r = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
                let mut nb = *b;
                nb.make_null();
                self.ss[ply + SS_OFF] = EMPTY_FRAME;
                self.hist.push(nb.hash);
                let s = -self.negamax(&nb, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                self.hist.pop();
                if self.stopped {
                    return 0;
                }
                if s >= beta {
                    return if s >= MATE_BOUND { beta } else { s };
                }
            }
            // ProbCut: if a shallow search with captures already beats beta + margin,
            // a full search almost certainly beats beta too.
            if depth >= 5 && beta.abs() < MATE_BOUND {
                let prob_beta = beta + 200;
                if !(tt_depth >= depth - 3 && tt_flag == BOUND_UPPER && tt_score < prob_beta) {
                    let mut pc_list = MoveList::new();
                    b.gen_moves(&mut pc_list, true);
                    let mut pc_scores = [0i32; MAX_MOVES];
                    self.score_moves(b, &pc_list, &mut pc_scores, tt_move, ply);
                    for i in 0..pc_list.len {
                        let m = pick_move(&mut pc_list, &mut pc_scores, i);
                        if m == excluded || (m.is_promo() && m.promo_piece() != QUEEN) {
                            continue;
                        }
                        if !b.see_ge(m, prob_beta - static_eval) {
                            continue;
                        }
                        let moved = b.mailbox[m.from()];
                        let mut nb = *b;
                        if !nb.make(m) {
                            continue;
                        }
                        self.ss[ply + SS_OFF] = Frame { piece: moved, to: m.to() as u8 };
                        self.hist.push(nb.hash);
                        let s = -self.negamax(&nb, depth - 4, -prob_beta, -prob_beta + 1, ply + 1, false);
                        self.hist.pop();
                        if self.stopped {
                            return 0;
                        }
                        if s >= prob_beta {
                            self.tt.store(b.hash, m.0, score_to_tt(s, ply), depth - 3, BOUND_LOWER);
                            return s;
                        }
                    }
                }
            }
        }

        let mut list = MoveList::new();
        b.gen_moves(&mut list, false);
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(b, &list, &mut scores, tt_move, ply);

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NULL;
        let mut legal = 0usize;
        let mut quiets_tried: [Move; 64] = [Move::NULL; 64];
        let mut n_quiets = 0usize;
        let mut captures_tried: [Move; 32] = [Move::NULL; 32];
        let mut n_captures = 0usize;

        for i in 0..list.len {
            let m = pick_move(&mut list, &mut scores, i);
            if m == excluded {
                continue;
            }
            let quiet = !m.is_noisy();

            // Move-level pruning (never before we have searched one legal move).
            if !root && !in_check && legal > 0 && best > -MATE_BOUND {
                if quiet {
                    if !pv_node && depth <= 5 && n_quiets as i32 >= (3 + depth * depth) / (2 - improving as i32) {
                        continue; // late move pruning
                    }
                    if !pv_node && depth <= 6 && static_eval + 100 + 100 * depth <= alpha {
                        continue; // futility pruning
                    }
                } else if depth <= 6 && !b.see_ge(m, -100 * depth) {
                    continue; // capture that loses too much material
                }
            }

            // Singular extension: if the remembered best move is much better than every
            // alternative (checked by a reduced search without it), look at it one ply deeper.
            let mut extension = 0;
            if !root
                && !in_check
                && depth >= 8
                && m == tt_move
                && !singular_search
                && tt_depth >= depth - 3
                && tt_flag & BOUND_LOWER != 0
                && tt_score.abs() < MATE_BOUND
            {
                let s_beta = tt_score - 2 * depth;
                self.excluded[ply] = m;
                let s = self.negamax(b, (depth - 1) / 2, s_beta - 1, s_beta, ply, false);
                self.excluded[ply] = Move::NULL;
                if self.stopped {
                    return 0;
                }
                if s < s_beta {
                    extension = 1;
                } else if s_beta >= beta {
                    return s_beta; // several moves beat beta: cut off right here
                } else if tt_score >= beta {
                    extension = -1;
                }
            }

            let moved = b.mailbox[m.from()];
            let mut nb = *b;
            if !nb.make(m) {
                continue;
            }
            legal += 1;
            self.ss[ply + SS_OFF] = Frame { piece: moved, to: m.to() as u8 };
            self.hist.push(nb.hash);
            let gives_check = nb.in_check();
            let new_depth = depth - 1 + extension;

            let mut score;
            if legal == 1 {
                score = -self.negamax(&nb, new_depth, -beta, -alpha, ply + 1, true);
            } else {
                // Late move reductions: later quiet moves get a shallower first look.
                let mut r = 0;
                if depth >= 3 && quiet && !in_check && !gives_check {
                    r = self.lmr[(depth as usize).min(63)][legal.min(63)];
                    if pv_node {
                        r -= 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    if m == self.killers[ply][0] || m == self.killers[ply][1] {
                        r -= 1;
                    }
                    r -= self.quiet_score(b, m, ply) / 10000;
                    r = r.clamp(0, new_depth - 1);
                }
                score = -self.negamax(&nb, new_depth - r, -alpha - 1, -alpha, ply + 1, true);
                if score > alpha && r > 0 {
                    score = -self.negamax(&nb, new_depth, -alpha - 1, -alpha, ply + 1, true);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(&nb, new_depth, -beta, -alpha, ply + 1, true);
                }
            }
            self.hist.pop();
            if self.stopped {
                return 0;
            }

            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    self.pv[ply][0] = m;
                    let child_len = self.pv_len[ply + 1];
                    for j in 0..child_len {
                        self.pv[ply][j + 1] = self.pv[ply + 1][j];
                    }
                    self.pv_len[ply] = child_len + 1;

                    if score >= beta {
                        if quiet {
                            self.update_quiet_stats(b, m, &quiets_tried[..n_quiets], depth, ply);
                        }
                        self.update_capture_stats(b, m, &captures_tried[..n_captures], depth);
                        break;
                    }
                }
            }
            if quiet && n_quiets < 64 {
                quiets_tried[n_quiets] = m;
                n_quiets += 1;
            } else if m.is_capture() && n_captures < 32 {
                captures_tried[n_captures] = m;
                n_captures += 1;
            }
        }

        if legal == 0 {
            if singular_search {
                return alpha;
            }
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        if singular_search {
            return best;
        }

        let flag = if best >= beta {
            BOUND_LOWER
        } else if best > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        // Teach the correction table how far off the static eval was here.
        if !in_check
            && !best_move.is_noisy()
            && best.abs() < MATE_BOUND
            && !(flag == BOUND_LOWER && best <= static_eval)
            && !(flag == BOUND_UPPER && best >= static_eval)
        {
            let w = (depth * depth + 2 * depth + 1).min(128);
            let e = &mut self.corr[b.side * CORR_SIZE + pawn_index(b)];
            let target = (best - static_eval) * CORR_GRAIN;
            *e = ((*e * (256 - w) + target * w) / 256).clamp(-CORR_MAX, CORR_MAX);
        }
        self.tt.store(b.hash, best_move.0, score_to_tt(best, ply), depth, flag);
        best
    }

    /// Network eval adjusted by what the correction table has learned for this pawn structure.
    #[inline]
    fn corrected_eval(&self, b: &Board) -> i32 {
        let raw = evaluate(b);
        let c = self.corr[b.side * CORR_SIZE + pawn_index(b)] / CORR_GRAIN;
        (raw + c).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn qsearch(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        self.check_stop();
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(b);
        }
        if let Some(e) = self.tt.probe(b.hash) {
            let s = score_from_tt(e.score as i32, ply);
            if e.flag == BOUND_EXACT || (e.flag == BOUND_LOWER && s >= beta) || (e.flag == BOUND_UPPER && s <= alpha) {
                return s;
            }
        }
        if insufficient_material(b) {
            return 0;
        }
        let stand_pat = if b.in_check() { evaluate(b) } else { self.corrected_eval(b) };
        if stand_pat >= beta {
            return stand_pat;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }

        let mut list = MoveList::new();
        b.gen_moves(&mut list, true);
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(b, &list, &mut scores, Move::NULL, ply);

        let mut best = stand_pat;
        for i in 0..list.len {
            let m = pick_move(&mut list, &mut scores, i);
            if m.is_promo() && m.promo_piece() != QUEEN {
                continue; // underpromotions are never worth it here
            }
            if scores[i] < 0 {
                continue; // losing capture (SEE already done in move scoring)
            }
            let mut nb = *b;
            if !nb.make(m) {
                continue;
            }
            let score = -self.qsearch(&nb, -beta, -alpha, ply + 1);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        best
    }

    fn score_moves(&self, b: &Board, list: &MoveList, scores: &mut [i32; MAX_MOVES], tt_move: Move, ply: usize) {
        for i in 0..list.len {
            let m = list.moves[i];
            scores[i] = if m == tt_move {
                3_000_000
            } else if m.is_noisy() {
                if m.is_promo() && m.promo_piece() != QUEEN {
                    -1_000_000
                } else {
                    let victim = if m.flags() == Move::EP_CAPTURE {
                        PAWN as i32 + 1
                    } else if m.is_capture() {
                        piece_type(b.mailbox[m.to()]) as i32 + 1
                    } else {
                        0
                    };
                    let promo = if m.is_promo() { 50_000 } else { 0 };
                    let base = if b.see_ge(m, 0) { 2_000_000 } else { -200_000 };
                    let mvv = if victim > 0 { 8 * crate::board::SEE_VAL[victim as usize - 1] } else { 0 };
                    base + promo + mvv + self.capture_score(b, m) / 2
                }
            } else if m == self.killers[ply][0] {
                1_000_001
            } else if m == self.killers[ply][1] {
                1_000_000
            } else {
                self.quiet_score(b, m, ply)
            };
        }
    }

    /// Combined history score of a quiet move: plain history plus continuation history
    /// for 1, 2, and 4 plies back.
    #[inline]
    fn quiet_score(&self, b: &Board, m: Move, ply: usize) -> i32 {
        let piece = b.mailbox[m.from()];
        let mut v = self.history[b.side][m.from()][m.to()];
        for back in [1, 2, 4] {
            let f = self.ss[ply + SS_OFF - back];
            if f.piece != NO_PIECE {
                v += self.cont[cont_idx(f.piece, f.to, piece, m.to())] as i32;
            }
        }
        v
    }

    #[inline]
    fn capture_index(b: &Board, m: Move) -> usize {
        let victim = if m.flags() == Move::EP_CAPTURE { PAWN } else { piece_type(b.mailbox[m.to()]) };
        (b.mailbox[m.from()] as usize * 64 + m.to()) * 6 + victim
    }

    #[inline]
    fn capture_score(&self, b: &Board, m: Move) -> i32 {
        if m.is_capture() { self.capt[Self::capture_index(b, m)] as i32 } else { 0 }
    }

    fn update_quiet_stats(&mut self, b: &Board, best: Move, others: &[Move], depth: i32, ply: usize) {
        if self.killers[ply][0] != best {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = best;
        }
        let bonus = hist_bonus(depth);
        self.update_one_quiet(b, best, bonus, ply);
        for &m in others {
            self.update_one_quiet(b, m, -bonus, ply);
        }
    }

    fn update_one_quiet(&mut self, b: &Board, m: Move, bonus: i32, ply: usize) {
        let h = &mut self.history[b.side][m.from()][m.to()];
        *h += bonus - *h * bonus.abs() / HIST_MAX;
        let piece = b.mailbox[m.from()];
        for back in [1, 2, 4] {
            let f = self.ss[ply + SS_OFF - back];
            if f.piece != NO_PIECE {
                gravity(&mut self.cont[cont_idx(f.piece, f.to, piece, m.to())], bonus);
            }
        }
    }

    /// Rewards the capture that caused a cutoff (if it was one) and punishes the captures
    /// tried before it.
    fn update_capture_stats(&mut self, b: &Board, best: Move, others: &[Move], depth: i32) {
        let bonus = hist_bonus(depth);
        if best.is_capture() {
            gravity(&mut self.capt[Self::capture_index(b, best)], bonus);
        }
        for &m in others {
            gravity(&mut self.capt[Self::capture_index(b, m)], -bonus);
        }
    }
}

/// Selection sort step: moves the best-scored remaining move to index `i` and returns it.
#[inline]
fn pick_move(list: &mut MoveList, scores: &mut [i32; MAX_MOVES], i: usize) -> Move {
    let mut best = i;
    for j in (i + 1)..list.len {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    list.moves.swap(i, best);
    scores.swap(i, best);
    list.moves[i]
}