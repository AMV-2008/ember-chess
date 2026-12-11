//! Precomputed attack tables (knight, king, pawn, magic bitboards for sliders)
//! and Zobrist hashing keys. Built once at startup.

use crate::types::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, Default)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

pub struct Tables {
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
    rook_magics: [Magic; 64],
    bishop_magics: [Magic; 64],
    rook_table: Vec<u64>,
    bishop_table: Vec<u64>,
    pub piece_keys: [[u64; 64]; 12],
    pub castle_keys: [u64; 16],
    pub ep_keys: [u64; 8],
    pub side_key: u64,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline(always)]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(build_tables)
}

pub fn init() {
    let _ = tables();
}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 {
    tables().knight[sq]
}
#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 {
    tables().king[sq]
}
/// Squares a pawn of `color` standing on `sq` attacks.
#[inline(always)]
pub fn pawn_attacks(color: usize, sq: usize) -> u64 {
    tables().pawn[color][sq]
}
#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = tables();
    let m = &t.rook_magics[sq];
    t.rook_table[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = tables();
    let m = &t.bishop_magics[sq];
    t.bishop_table[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}
#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn on_board(r: i32, f: i32) -> bool {
    (0..8).contains(&r) && (0..8).contains(&f)
}

/// Slow ray walk, used only to fill the tables.
fn slide(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut att = 0;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while on_board(r, f) {
            let s = (r * 8 + f) as usize;
            att |= bit(s);
            if occ & bit(s) != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    att
}

/// Relevant-occupancy mask: the rays without their final edge square.
fn slider_mask(sq: usize, dirs: &[(i32, i32)]) -> u64 {
    let mut mask = 0;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while on_board(r + dr, f + df) {
            mask |= bit((r * 8 + f) as usize);
            r += dr;
            f += df;
        }
    }
    mask
}

fn find_magic(sq: usize, dirs: &[(i32, i32)], rng: &mut Rng, table: &mut Vec<u64>) -> Magic {
    let mask = slider_mask(sq, dirs);
    let bits = mask.count_ones();
    let n = 1usize << bits;
    let shift = 64 - bits;

    let mut occs = Vec::with_capacity(n);
    let mut atts = Vec::with_capacity(n);
    let mut sub = 0u64;
    loop {
        occs.push(sub);
        atts.push(slide(sq, sub, dirs));
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }

    let mut used = vec![0u64; n];
    let mut epoch = vec![0u32; n];
    let mut attempt = 0u32;
    loop {
        let magic = rng.next() & rng.next() & rng.next();
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        attempt += 1;
        let mut ok = true;
        for i in 0..n {
            let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] < attempt {
                epoch[idx] = attempt;
                used[idx] = atts[i];
            } else if used[idx] != atts[i] {
                ok = false;
                break;
            }
        }
        if ok {
            let offset = table.len();
            table.resize(offset + n, 0);
            for i in 0..n {
                let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
                table[offset + idx] = atts[i];
            }
            return Magic { mask, magic, shift, offset };
        }
    }
}

fn leaper(sq: usize, deltas: &[(i32, i32)]) -> u64 {
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut att = 0;
    for &(dr, df) in deltas {
        let (r, f) = (r0 + dr, f0 + df);
        if on_board(r, f) {
            att |= bit((r * 8 + f) as usize);
        }
    }
    att
}

fn build_tables() -> Tables {
    const KNIGHT_D: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
    const KING_D: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    for sq in 0..64 {
        knight[sq] = leaper(sq, &KNIGHT_D);
        king[sq] = leaper(sq, &KING_D);
        pawn[WHITE][sq] = leaper(sq, &[(1, -1), (1, 1)]);
        pawn[BLACK][sq] = leaper(sq, &[(-1, -1), (-1, 1)]);
    }

    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
    let mut rook_table = Vec::new();
    let mut bishop_table = Vec::new();
    let mut rook_magics = [Magic::default(); 64];
    let mut bishop_magics = [Magic::default(); 64];
    for sq in 0..64 {
        rook_magics[sq] = find_magic(sq, &ROOK_DIRS, &mut rng, &mut rook_table);
        bishop_magics[sq] = find_magic(sq, &BISHOP_DIRS, &mut rng, &mut bishop_table);
    }

    let mut zr = Rng::new(0x1234_5678_9ABC_DEF1);
    let mut piece_keys = [[0u64; 64]; 12];
    for p in piece_keys.iter_mut() {
        for k in p.iter_mut() {
            *k = zr.next();
        }
    }
    let mut castle_keys = [0u64; 16];
    for k in castle_keys.iter_mut() {
        *k = zr.next();
    }
    let mut ep_keys = [0u64; 8];
    for k in ep_keys.iter_mut() {
        *k = zr.next();
    }
    let side_key = zr.next();

    Tables {
        knight,
        king,
        pawn,
        rook_magics,
        bishop_magics,
        rook_table,
        bishop_table,
        piece_keys,
        castle_keys,
        ep_keys,
        side_key,
    }
}
