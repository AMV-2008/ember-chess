//! Evaluation: material + piece-square tables plus king safety, mobility, pawn
//! structure and piece terms, blended between middlegame and endgame by how much
//! material is left ("tapered" evaluation).
//!
//! Starting values follow the well-known PeSTO tables. They are a placeholder:
//! Phase 5 replaces them with our own tuned values and then a neural network.

use crate::attacks::*;
use crate::board::Board;
use crate::types::*;

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];

// Tables are written from White's point of view with rank 8 on the first line.
#[rustfmt::skip]
const MG_PST: [[i32; 64]; 6] = [
    [ // pawn
          0,   0,   0,   0,   0,   0,  0,   0,
         98, 134,  61,  95,  68, 126, 34, -11,
         -6,   7,  26,  31,  65,  56, 25, -20,
        -14,  13,   6,  21,  23,  12, 17, -23,
        -27,  -2,  -5,  12,  17,   6, 10, -25,
        -26,  -4,  -4, -10,   3,   3, 33, -12,
        -35,  -1, -20, -23, -15,  24, 38, -22,
          0,   0,   0,   0,   0,   0,  0,   0,
    ],
    [ // knight
        -167, -89, -34, -49,  61, -97, -15, -107,
         -73, -41,  72,  36,  23,  62,   7,  -17,
         -47,  60,  37,  65,  84, 129,  73,   44,
          -9,  17,  19,  53,  37,  69,  18,   22,
         -13,   4,  16,  13,  28,  19,  21,   -8,
         -23,  -9,  12,  10,  19,  17,  25,  -16,
         -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23,
    ],
    [ // bishop
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21,
    ],
    [ // rook
         32,  42,  32,  51, 63,  9,  31,  43,
         27,  32,  58,  62, 80, 67,  26,  44,
         -5,  19,  26,  36, 17, 45,  61,  16,
        -24, -11,   7,  26, 24, 35,  -8, -20,
        -36, -26, -12,  -1,  9, -7,   6, -23,
        -45, -25, -16, -17,  3,  0,  -5, -33,
        -44, -16, -20,  -9, -1, 11,  -6, -71,
        -19, -13,   1,  17, 16,  7, -37, -26,
    ],
    [ // queen
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50,
    ],
    [ // king
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14,
    ],
];

#[rustfmt::skip]
const EG_PST: [[i32; 64]; 6] = [
    [ // pawn
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0,
    ],
    [ // knight
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64,
    ],
    [ // bishop
        -14, -21, -11,  -8, -7,  -9, -17, -24,
         -8,  -4,   7, -12, -3, -13,  -4, -14,
          2,  -8,   0,  -1, -2,   6,   0,   4,
         -3,   9,  12,   9, 14,  10,   3,   2,
         -6,   3,  13,  19,  7,  10,  -3,  -9,
        -12,  -3,   8,  10, 13,   3,  -7, -15,
        -14, -18,  -7,  -1,  4,  -9, -15, -27,
        -23,  -9, -23,  -5, -9, -16,  -5, -17,
    ],
    [ // rook
        13, 10, 18, 15, 12,  12,   8,   5,
        11, 13, 13, 11, -3,   3,   8,   3,
         7,  7,  7,  5,  4,  -3,  -5,  -3,
         4,  3, 13,  1,  2,   1,  -1,   2,
         3,  5,  8,  4, -5,  -6,  -8, -11,
        -4,  0, -5, -1, -7, -12,  -8, -16,
        -6, -6,  0,  2, -9,  -9, -11,  -3,
        -9,  2,  3, -1, -5, -13,   4, -20,
    ],
    [ // queen
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41,
    ],
    [ // king
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43,
    ],
];

// ---------------------------------------------------------------------------
// All evaluation values live in one flat table of (middlegame, endgame) pairs, so the
// tuner can adjust every one of them the same way. The tables above are only the
// starting point; tuned values (src/tuned.rs) replace them when present.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct S(pub i32, pub i32);

pub const MATERIAL: usize = 0; // 6 (king unused)
pub const PST: usize = MATERIAL + 6; // 6 x 64
pub const MOB_N: usize = PST + 384; // 9
pub const MOB_B: usize = MOB_N + 9; // 14
pub const MOB_R: usize = MOB_B + 14; // 15
pub const MOB_Q: usize = MOB_R + 15; // 28
pub const PASSED: usize = MOB_Q + 28; // 8, by relative rank
pub const PASSED_FREE: usize = PASSED + 8; // 8, square in front is empty
pub const PASSED_MY_KING: usize = PASSED_FREE + 8; // 8, x distance of own king to the square in front
pub const PASSED_THEIR_KING: usize = PASSED_MY_KING + 8; // 8, x distance of enemy king
pub const ROOK_BEHIND_PASSER: usize = PASSED_THEIR_KING + 8;
pub const ISOLATED: usize = ROOK_BEHIND_PASSER + 1;
pub const DOUBLED: usize = ISOLATED + 1;
pub const ROOK_OPEN: usize = DOUBLED + 1;
pub const ROOK_SEMI: usize = ROOK_OPEN + 1;
pub const BISHOP_PAIR: usize = ROOK_SEMI + 1;
pub const SHIELD_NEAR: usize = BISHOP_PAIR + 1;
pub const SHIELD_FAR: usize = SHIELD_NEAR + 1;
pub const SHIELD_MISSING: usize = SHIELD_FAR + 1;
pub const OPEN_FILE_KING: usize = SHIELD_MISSING + 1;
pub const KING_DANGER: usize = OPEN_FILE_KING + 1; // 64, indexed by attack units
pub const TEMPO: usize = KING_DANGER + 64;
pub const NUM_PARAMS: usize = TEMPO + 1;

const ATTACK_WEIGHT: [i32; 6] = [0, 2, 2, 3, 5, 0]; // attack units per king-zone square hit
const MOB_INDEX: [usize; 6] = [0, MOB_N, MOB_B, MOB_R, MOB_Q, 0];
const MOB_LEN: [usize; 6] = [0, 9, 14, 15, 28, 0];

/// Starting values (v0.3's hand-set evaluation plus the new endgame terms at neutral values).
pub fn default_params() -> Vec<S> {
    let mut p = vec![S(0, 0); NUM_PARAMS];
    for pt in PAWN..KING {
        p[MATERIAL + pt] = S(MG_VALUE[pt], EG_VALUE[pt]);
    }
    for pt in PAWN..=KING {
        for sq in 0..64 {
            p[PST + pt * 64 + sq] = S(MG_PST[pt][sq], EG_PST[pt][sq]);
        }
    }
    let weight = [(0, 0), (4, 4), (5, 5), (3, 5), (1, 3), (0, 0)];
    let center = [0, 4, 7, 7, 14, 0];
    for pt in KNIGHT..=QUEEN {
        for n in 0..MOB_LEN[pt] {
            let d = n as i32 - center[pt];
            p[MOB_INDEX[pt] + n] = S(weight[pt].0 * d, weight[pt].1 * d);
        }
    }
    let passed = [(0, 0), (0, 5), (5, 10), (10, 20), (20, 40), (35, 70), (60, 110), (0, 0)];
    for r in 0..8 {
        p[PASSED + r] = S(passed[r].0, passed[r].1);
    }
    p[ROOK_BEHIND_PASSER] = S(10, 20);
    p[ISOLATED] = S(-10, -12);
    p[DOUBLED] = S(-10, -20);
    p[ROOK_OPEN] = S(25, 10);
    p[ROOK_SEMI] = S(12, 8);
    p[BISHOP_PAIR] = S(30, 50);
    p[SHIELD_NEAR] = S(15, 0);
    p[SHIELD_FAR] = S(8, 0);
    p[SHIELD_MISSING] = S(-20, 0);
    p[OPEN_FILE_KING] = S(-15, 0);
    for u in 0..64 {
        p[KING_DANGER + u] = S(((u * u) as i32 / 6).min(500), 0);
    }
    p[TEMPO] = S(12, 0);
    p
}

static PARAMS: std::sync::OnceLock<Vec<S>> = std::sync::OnceLock::new();

pub fn params() -> &'static [S] {
    PARAMS.get_or_init(|| {
        let t = crate::tuned::TUNED;
        if t.len() == NUM_PARAMS {
            t.iter().map(|&(a, b)| S(a, b)).collect()
        } else {
            default_params()
        }
    })
}

/// Receives every evaluation term as it is used: (parameter index, count from White's side).
pub trait Tracer {
    fn add(&mut self, idx: usize, coef: i32);
}
pub struct NoTrace;
impl Tracer for NoTrace {
    #[inline(always)]
    fn add(&mut self, _: usize, _: i32) {}
}

struct EvalTables {
    file_mask: [u64; 8],
    adjacent_files: [u64; 8],
    passed_mask: [[u64; 64]; 2],
}

static EVAL_TABLES: std::sync::OnceLock<EvalTables> = std::sync::OnceLock::new();

fn eval_tables() -> &'static EvalTables {
    EVAL_TABLES.get_or_init(|| {
        let mut file_mask = [0u64; 8];
        for (f, m) in file_mask.iter_mut().enumerate() {
            *m = FILE_A << f;
        }
        let mut adjacent_files = [0u64; 8];
        for f in 0..8 {
            if f > 0 {
                adjacent_files[f] |= file_mask[f - 1];
            }
            if f < 7 {
                adjacent_files[f] |= file_mask[f + 1];
            }
        }
        let mut passed_mask = [[0u64; 64]; 2];
        for sq in 0..64 {
            let (r, f) = (sq / 8, sq % 8);
            let files = file_mask[f] | adjacent_files[f];
            let mut ahead_w = 0u64;
            for rr in (r + 1)..8 {
                ahead_w |= RANK_1 << (8 * rr);
            }
            let mut ahead_b = 0u64;
            for rr in 0..r {
                ahead_b |= RANK_1 << (8 * rr);
            }
            passed_mask[WHITE][sq] = files & ahead_w;
            passed_mask[BLACK][sq] = files & ahead_b;
        }
        EvalTables { file_mask, adjacent_files, passed_mask }
    })
}

#[inline]
fn pawn_attacks_bb(color: usize, pawns: u64) -> u64 {
    if color == WHITE {
        ((pawns << 7) & !FILE_H) | ((pawns << 9) & !FILE_A)
    } else {
        ((pawns >> 9) & !FILE_H) | ((pawns >> 7) & !FILE_A)
    }
}

#[inline]
fn relative_rank(color: usize, sq: usize) -> usize {
    if color == WHITE { sq / 8 } else { 7 - sq / 8 }
}

#[inline]
fn distance(a: usize, b: usize) -> i32 {
    let dr = (a / 8) as i32 - (b / 8) as i32;
    let df = (a % 8) as i32 - (b % 8) as i32;
    dr.abs().max(df.abs())
}

#[inline(always)]
fn put<T: Tracer>(acc: &mut S, t: &mut T, p: &[S], idx: usize, coef: i32) {
    acc.0 += p[idx].0 * coef;
    acc.1 += p[idx].1 * coef;
    t.add(idx, coef);
}

/// Endgame scale out of 128: lowers the endgame score in positions that are hard to win.
fn endgame_scale(b: &Board, white_ahead: bool) -> i32 {
    let strong = if white_ahead { WHITE } else { BLACK };
    let weak = 1 - strong;
    // Opposite-colored bishops with nothing else but pawns: very drawish.
    if b.pieces[KNIGHT] | b.pieces[ROOK] | b.pieces[QUEEN] == 0
        && b.piece_bb(WHITE, BISHOP).count_ones() == 1
        && b.piece_bb(BLACK, BISHOP).count_ones() == 1
    {
        const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
        let wl = b.piece_bb(WHITE, BISHOP) & LIGHT != 0;
        let bl = b.piece_bb(BLACK, BISHOP) & LIGHT != 0;
        if wl != bl {
            return 64;
        }
    }
    // No pawns left for the stronger side and at most a minor piece's worth more material.
    let npm = |c: usize| {
        3 * (b.piece_bb(c, KNIGHT) | b.piece_bb(c, BISHOP)).count_ones() as i32
            + 5 * b.piece_bb(c, ROOK).count_ones() as i32
            + 9 * b.piece_bb(c, QUEEN).count_ones() as i32
    };
    if b.piece_bb(strong, PAWN) == 0 && npm(strong) - npm(weak) <= 3 {
        return 16;
    }
    128
}

/// The evaluation itself, from White's point of view, before blending. Returns the
/// (middlegame, endgame) sum, the game phase (0..24) and the endgame scale (0..128).
pub fn eval_core<T: Tracer>(b: &Board, p: &[S], t: &mut T) -> (S, i32, i32) {
    let et = eval_tables();
    let mut acc = S(0, 0);
    let mut phase = 0;

    let occ = b.occupied();
    let pawns = [b.piece_bb(WHITE, PAWN), b.piece_bb(BLACK, PAWN)];
    let pawn_att = [pawn_attacks_bb(WHITE, pawns[WHITE]), pawn_attacks_bb(BLACK, pawns[BLACK])];
    let king_sq = [b.king_sq(WHITE), b.king_sq(BLACK)];

    for us in [WHITE, BLACK] {
        let them = 1 - us;
        let sign = if us == WHITE { 1 } else { -1 };

        // Material and piece-square tables (tables are a8-first; White flips ranks).
        for pt in PAWN..=KING {
            let mut bb = b.piece_bb(us, pt);
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let idx = if us == WHITE { sq ^ 56 } else { sq };
                if pt != KING {
                    put(&mut acc, t, p, MATERIAL + pt, sign);
                }
                put(&mut acc, t, p, PST + pt * 64 + idx, sign);
                phase += PHASE_INC[pt];
            }
        }

        if b.piece_bb(us, BISHOP).count_ones() >= 2 {
            put(&mut acc, t, p, BISHOP_PAIR, sign);
        }

        // Pawn structure and passed pawns.
        let mut bb = pawns[us];
        while bb != 0 {
            let sq = pop_lsb(&mut bb);
            let f = sq % 8;
            if et.passed_mask[us][sq] & pawns[them] == 0 {
                let r = relative_rank(us, sq);
                put(&mut acc, t, p, PASSED + r, sign);
                let front = if us == WHITE { sq + 8 } else { sq - 8 };
                if occ & bit(front) == 0 {
                    put(&mut acc, t, p, PASSED_FREE + r, sign);
                }
                put(&mut acc, t, p, PASSED_MY_KING + r, sign * distance(king_sq[us], front));
                put(&mut acc, t, p, PASSED_THEIR_KING + r, sign * distance(king_sq[them], front));
                let behind = et.file_mask[f] & if us == WHITE { bit(sq) - 1 } else { !(bit(sq) - 1) & !bit(sq) };
                if b.piece_bb(us, ROOK) & behind != 0 {
                    put(&mut acc, t, p, ROOK_BEHIND_PASSER, sign);
                }
            }
            if et.adjacent_files[f] & pawns[us] == 0 {
                put(&mut acc, t, p, ISOLATED, sign);
            }
        }
        for f in 0..8 {
            let n = (et.file_mask[f] & pawns[us]).count_ones() as i32;
            if n > 1 {
                put(&mut acc, t, p, DOUBLED, sign * (n - 1));
            }
        }

        // Mobility, rooks on open files, and attacks on the enemy king's zone.
        let mob_area = !(pawns[us] | bit(king_sq[us])) & !pawn_att[them];
        let enemy_zone = king_attacks(king_sq[them]) | bit(king_sq[them]);
        let mut attackers = 0;
        let mut attack_units = 0;
        for pt in KNIGHT..=QUEEN {
            let mut bb = b.piece_bb(us, pt);
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let att = match pt {
                    KNIGHT => knight_attacks(sq),
                    BISHOP => bishop_attacks(sq, occ),
                    ROOK => rook_attacks(sq, occ),
                    _ => queen_attacks(sq, occ),
                };
                let mob = ((att & mob_area).count_ones() as usize).min(MOB_LEN[pt] - 1);
                put(&mut acc, t, p, MOB_INDEX[pt] + mob, sign);

                let zone_hits = (att & enemy_zone).count_ones() as i32;
                if zone_hits > 0 {
                    attackers += 1;
                    attack_units += ATTACK_WEIGHT[pt] * zone_hits;
                }

                if pt == ROOK {
                    let file = et.file_mask[sq % 8];
                    if file & pawns[us] == 0 {
                        let idx = if file & pawns[them] == 0 { ROOK_OPEN } else { ROOK_SEMI };
                        put(&mut acc, t, p, idx, sign);
                    }
                }
            }
        }
        // King danger grows faster than linearly: one attacker is rarely a threat, several are.
        if attackers >= 2 && b.piece_bb(us, QUEEN) != 0 {
            put(&mut acc, t, p, KING_DANGER + (attack_units as usize).min(63), sign);
        }

        // Pawn shield in front of our own king.
        let ksq = king_sq[us];
        if relative_rank(us, ksq) <= 1 {
            let kf = (ksq % 8) as i32;
            let up: i32 = if us == WHITE { 8 } else { -8 };
            for f in (kf - 1).max(0)..=(kf + 1).min(7) {
                let near = ksq as i32 - kf + f + up;
                let far = near + up;
                if (0..64).contains(&near) && pawns[us] & bit(near as usize) != 0 {
                    put(&mut acc, t, p, SHIELD_NEAR, sign);
                } else if (0..64).contains(&far) && pawns[us] & bit(far as usize) != 0 {
                    put(&mut acc, t, p, SHIELD_FAR, sign);
                } else {
                    put(&mut acc, t, p, SHIELD_MISSING, sign);
                    if et.file_mask[f as usize] & (pawns[us] | pawns[them]) == 0 {
                        put(&mut acc, t, p, OPEN_FILE_KING, sign);
                    }
                }
            }
        }
    }

    put(&mut acc, t, p, TEMPO, if b.side == WHITE { 1 } else { -1 });
    let scale = endgame_scale(b, acc.1 >= 0);
    (acc, phase.min(24), scale)
}

/// Blends middlegame and endgame scores and returns centipawns for the side to move.
#[inline]
pub fn taper(s: S, phase: i32, scale: i32, side: usize) -> i32 {
    let v = (s.0 * phase + s.1 * (24 - phase) * scale / 128) / 24;
    if side == WHITE { v } else { -v }
}

/// Static evaluation in centipawns from the side to move's point of view: the neural
/// network when one is loaded, otherwise the hand-written evaluation.
pub fn evaluate(b: &Board) -> i32 {
    let mut score = if let Some(net) = crate::nnue::net() {
        net.evaluate(b)
    } else {
        hce_evaluate(b)
    };
    let clock = b.halfmove as i32;
    if clock > 60 {
        let scale = (110 - clock).clamp(10, 50);
        score = (score * scale) / 50;
    }
    score
}

/// The hand-written evaluation (always available; used for tuning and as the fallback).
pub fn hce_evaluate(b: &Board) -> i32 {
    let (s, phase, scale) = eval_core(b, params(), &mut NoTrace);
    taper(s, phase, scale, b.side)
}

/// Positions where neither side can possibly mate.
pub fn insufficient_material(b: &Board) -> bool {
    if b.pieces[PAWN] | b.pieces[ROOK] | b.pieces[QUEEN] != 0 {
        return false;
    }
    // Only kings plus at most one minor piece on the whole board.
    (b.pieces[KNIGHT] | b.pieces[BISHOP]).count_ones() <= 1
}
