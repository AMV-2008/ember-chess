//! Basic types: colors, pieces, squares, moves, move lists.

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

/// Mailbox value for an empty square. Pieces are color * 6 + type (0..12).
pub const NO_PIECE: u8 = 12;
/// "No square" (used for the en passant square).
pub const NO_SQ: u8 = 64;

// Castling right bits.
pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;
pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;

#[inline(always)]
pub fn make_piece(color: usize, pt: usize) -> u8 {
    (color * 6 + pt) as u8
}
#[inline(always)]
pub fn piece_type(p: u8) -> usize {
    (p % 6) as usize
}
#[inline(always)]
pub fn piece_color(p: u8) -> usize {
    (p / 6) as usize
}
#[inline(always)]
pub fn bit(sq: usize) -> u64 {
    1u64 << sq
}
#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

pub fn sq_name(sq: usize) -> String {
    format!(
        "{}{}",
        (b'a' + (sq & 7) as u8) as char,
        (b'1' + (sq >> 3) as u8) as char
    )
}

pub fn parse_sq(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].wrapping_sub(b'a');
    let r = b[1].wrapping_sub(b'1');
    if f < 8 && r < 8 {
        Some((r * 8 + f) as usize)
    } else {
        None
    }
}

/// A move packed into 16 bits: from (6) | to (6) | flags (4).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EP_CAPTURE: u16 = 5;
    pub const PROMO: u16 = 8; // + 0..3 for N, B, R, Q; + 4 if it is also a capture

    #[inline(always)]
    pub fn new(from: usize, to: usize, flags: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flags << 12)
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline(always)]
    pub fn flags(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.flags() & 4 != 0
    }
    #[inline(always)]
    pub fn is_promo(self) -> bool {
        self.flags() & 8 != 0
    }
    #[inline(always)]
    pub fn promo_piece(self) -> usize {
        (self.flags() & 3) as usize + KNIGHT
    }
    #[inline(always)]
    pub fn is_castle(self) -> bool {
        let f = self.flags();
        f == Move::KING_CASTLE || f == Move::QUEEN_CASTLE
    }
    /// Captures and promotions: the moves quiescence search looks at.
    #[inline(always)]
    pub fn is_noisy(self) -> bool {
        self.flags() & 12 != 0
    }

    pub fn to_uci(self) -> String {
        if self == Move::NULL {
            return "0000".to_string();
        }
        let mut s = sq_name(self.from()) + &sq_name(self.to());
        if self.is_promo() {
            s.push(['n', 'b', 'r', 'q'][(self.flags() & 3) as usize]);
        }
        s
    }
}

pub const MAX_MOVES: usize = 256;

pub struct MoveList {
    pub moves: [Move; MAX_MOVES],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        MoveList {
            moves: [Move::NULL; MAX_MOVES],
            len: 0,
        }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}
