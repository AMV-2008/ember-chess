//! Board representation (bitboards + mailbox), FEN, move generation and make-move.

use crate::attacks::*;
use crate::types::*;

pub const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const fn castle_mask() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !WQ;
    m[4] = 15 & !(WK | WQ);
    m[7] = 15 & !WK;
    m[56] = 15 & !BQ;
    m[60] = 15 & !(BK | BQ);
    m[63] = 15 & !BK;
    m
}
const CASTLE_MASK: [u8; 64] = castle_mask();

pub const SEE_VAL: [i32; 6] = [100, 300, 300, 500, 900, 0];

#[derive(Clone, Copy)]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    /// Neural network hidden layer, kept up to date as pieces move (unused without a net).
    pub acc: crate::nnue::Accumulator,
}

impl Board {
    pub fn empty() -> Board {
        Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NO_PIECE; 64],
            side: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            acc: match crate::nnue::net() {
                Some(n) => {
                    let mut a = [[0i16; crate::nnue::HIDDEN]; 2];
                    a[0].copy_from_slice(&n.feature_bias);
                    a[1].copy_from_slice(&n.feature_bias);
                    a
                }
                None => [[0i16; crate::nnue::HIDDEN]; 2],
            },
        }
    }

    /// Rebuilds the network accumulator from scratch (after switching networks).
    pub fn refresh_accumulator(&mut self) {
        if let Some(n) = crate::nnue::net() {
            self.acc = n.refresh(self);
        }
    }

    pub fn startpos() -> Board {
        Board::from_fen(STARTPOS).unwrap()
    }

    #[inline(always)]
    pub fn occupied(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }

    #[inline(always)]
    pub fn piece_bb(&self, color: usize, pt: usize) -> u64 {
        self.pieces[pt] & self.colors[color]
    }

    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        (self.pieces[KING] & self.colors[color]).trailing_zeros() as usize
    }

    #[inline(always)]
    fn add_piece(&mut self, sq: usize, p: u8) {
        self.pieces[piece_type(p)] |= bit(sq);
        self.colors[piece_color(p)] |= bit(sq);
        self.mailbox[sq] = p;
        self.hash ^= tables().piece_keys[p as usize][sq];
        if let Some(n) = crate::nnue::net() {
            n.update(&mut self.acc, piece_color(p), piece_type(p), sq, true);
        }
    }

    /// Board-only versions of add_piece for make(), plus a matching removal: the network update is
    /// done once, fused, at the end of the move (and skipped for illegal moves).
    #[inline(always)]
    fn put(&mut self, sq: usize, p: u8) {
        self.pieces[piece_type(p)] |= bit(sq);
        self.colors[piece_color(p)] |= bit(sq);
        self.mailbox[sq] = p;
        self.hash ^= tables().piece_keys[p as usize][sq];
    }

    #[inline(always)]
    fn take(&mut self, sq: usize) -> u8 {
        let p = self.mailbox[sq];
        self.pieces[piece_type(p)] &= !bit(sq);
        self.colors[piece_color(p)] &= !bit(sq);
        self.mailbox[sq] = NO_PIECE;
        self.hash ^= tables().piece_keys[p as usize][sq];
        p
    }

    /// Is `sq` attacked by any piece of color `by`?
    #[inline]
    pub fn is_attacked(&self, sq: usize, by: usize) -> bool {
        let occ = self.occupied();
        let them = self.colors[by];
        pawn_attacks(1 - by, sq) & self.pieces[PAWN] & them != 0
            || knight_attacks(sq) & self.pieces[KNIGHT] & them != 0
            || king_attacks(sq) & self.pieces[KING] & them != 0
            || bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them != 0
            || rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & them != 0
    }

    /// All pieces (both colors) attacking `sq`, given an occupancy.
    #[inline]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        (pawn_attacks(BLACK, sq) & self.piece_bb(WHITE, PAWN))
            | (pawn_attacks(WHITE, sq) & self.piece_bb(BLACK, PAWN))
            | (knight_attacks(sq) & self.pieces[KNIGHT])
            | (king_attacks(sq) & self.pieces[KING])
            | (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.side), 1 - self.side)
    }

    pub fn compute_hash(&self) -> u64 {
        let t = tables();
        let mut h = 0;
        for sq in 0..64 {
            let p = self.mailbox[sq];
            if p != NO_PIECE {
                h ^= t.piece_keys[p as usize][sq];
            }
        }
        h ^= t.castle_keys[self.castling as usize];
        if self.ep != NO_SQ {
            h ^= t.ep_keys[(self.ep & 7) as usize];
        }
        if self.side == BLACK {
            h ^= t.side_key;
        }
        h
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN has too few fields: {fen}"));
        }
        let mut b = Board::empty();
        let (mut rank, mut file) = (7i32, 0i32);
        for ch in parts[0].chars() {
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
                        _ => return Err(format!("bad piece '{ch}' in FEN")),
                    };
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err("FEN board is malformed".into());
                    }
                    let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    b.add_piece((rank * 8 + file) as usize, make_piece(color, pt));
                    file += 1;
                }
            }
        }
        b.side = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            _ => return Err("bad side to move in FEN".into()),
        };
        for ch in parts[2].chars() {
            b.castling |= match ch {
                'K' => WK,
                'Q' => WQ,
                'k' => BK,
                'q' => BQ,
                '-' => 0,
                _ => return Err("bad castling field in FEN".into()),
            };
        }
        if parts[3] != "-" {
            let ep = parse_sq(parts[3]).ok_or("bad en passant square in FEN")?;
            // Keep it only if a pawn can actually capture there (keeps hashing consistent).
            if pawn_attacks(1 - b.side, ep) & b.piece_bb(b.side, PAWN) != 0 {
                b.ep = ep as u8;
            }
        }
        b.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        if b.piece_bb(WHITE, KING).count_ones() != 1 || b.piece_bb(BLACK, KING).count_ones() != 1 {
            return Err("FEN must have exactly one king per side".into());
        }
        b.hash = b.compute_hash();
        Ok(b)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let p = self.mailbox[rank * 8 + file];
                if p == NO_PIECE {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s.push_str(&empty.to_string());
                    empty = 0;
                }
                let c = ['p', 'n', 'b', 'r', 'q', 'k'][piece_type(p)];
                s.push(if piece_color(p) == WHITE { c.to_ascii_uppercase() } else { c });
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.side == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        }
        for (flag, c) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
            if self.castling & flag != 0 {
                s.push(c);
            }
        }
        s.push(' ');
        if self.ep == NO_SQ {
            s.push('-');
        } else {
            s.push_str(&sq_name(self.ep as usize));
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    /// Pseudo-legal move generation. With `noisy_only`, only captures and promotions.
    pub fn gen_moves(&self, list: &mut MoveList, noisy_only: bool) {
        let us = self.side;
        let them = 1 - us;
        let occ = self.occupied();
        let own = self.colors[us];
        let enemy = self.colors[them];
        let empty = !occ;
        let targets = if noisy_only { enemy } else { !own };

        // Pawns
        let pawns = self.pieces[PAWN] & own;
        let (single, double, promo_rank, up): (u64, u64, u64, i32) = if us == WHITE {
            let s = (pawns << 8) & empty;
            (s, ((s & RANK_3) << 8) & empty, RANK_8, 8)
        } else {
            let s = (pawns >> 8) & empty;
            (s, ((s & RANK_6) >> 8) & empty, RANK_1, -8)
        };

        let mut bb = single & promo_rank;
        while bb != 0 {
            let to = pop_lsb(&mut bb);
            push_promos(list, (to as i32 - up) as usize, to, false);
        }
        if !noisy_only {
            let mut bb = single & !promo_rank;
            while bb != 0 {
                let to = pop_lsb(&mut bb);
                list.push(Move::new((to as i32 - up) as usize, to, Move::QUIET));
            }
            let mut bb = double;
            while bb != 0 {
                let to = pop_lsb(&mut bb);
                list.push(Move::new((to as i32 - 2 * up) as usize, to, Move::DOUBLE_PUSH));
            }
        }
        let mut p = pawns;
        while p != 0 {
            let from = pop_lsb(&mut p);
            let att = pawn_attacks(us, from);
            let mut caps = att & enemy;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                if bit(to) & promo_rank != 0 {
                    push_promos(list, from, to, true);
                } else {
                    list.push(Move::new(from, to, Move::CAPTURE));
                }
            }
            if self.ep != NO_SQ && att & bit(self.ep as usize) != 0 {
                list.push(Move::new(from, self.ep as usize, Move::EP_CAPTURE));
            }
        }

        // Pieces
        for pt in KNIGHT..=KING {
            let mut bb = self.pieces[pt] & own;
            while bb != 0 {
                let from = pop_lsb(&mut bb);
                let att = match pt {
                    KNIGHT => knight_attacks(from),
                    BISHOP => bishop_attacks(from, occ),
                    ROOK => rook_attacks(from, occ),
                    QUEEN => queen_attacks(from, occ),
                    _ => king_attacks(from),
                };
                let mut a = att & targets;
                while a != 0 {
                    let to = pop_lsb(&mut a);
                    let flag = if bit(to) & enemy != 0 { Move::CAPTURE } else { Move::QUIET };
                    list.push(Move::new(from, to, flag));
                }
            }
        }

        // Castling (the king's destination square is checked by make()).
        if !noisy_only {
            let (k, kc, qc, base) = if us == WHITE { (WK, WK, WQ, 0) } else { (BK, BK, BQ, 56) };
            let _ = k;
            if self.castling & kc != 0
                && occ & (bit(base + 5) | bit(base + 6)) == 0
                && !self.is_attacked(base + 4, them)
                && !self.is_attacked(base + 5, them)
            {
                list.push(Move::new(base + 4, base + 6, Move::KING_CASTLE));
            }
            if self.castling & qc != 0
                && occ & (bit(base + 1) | bit(base + 2) | bit(base + 3)) == 0
                && !self.is_attacked(base + 4, them)
                && !self.is_attacked(base + 3, them)
            {
                list.push(Move::new(base + 4, base + 2, Move::QUEEN_CASTLE));
            }
        }
    }

    /// Plays a pseudo-legal move. Returns false if it leaves our own king in check
    /// (the board is then garbage and must be discarded; we always copy before making).
    pub fn make(&mut self, m: Move) -> bool {
        let t = tables();
        let us = self.side;
        let them = 1 - us;
        let from = m.from();
        let to = m.to();
        let flags = m.flags();
        let piece = self.mailbox[from];
        let pt = piece_type(piece);

        if self.ep != NO_SQ {
            self.hash ^= t.ep_keys[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        self.hash ^= t.castle_keys[self.castling as usize];
        self.halfmove += 1;

        // Network changes for this move: up to two pieces off, two on.
        let mut subs = [(0usize, 0usize, 0usize); 2];
        let mut adds = [(0usize, 0usize, 0usize); 2];
        let (mut ns, mut na) = (0usize, 0usize);

        if m.is_capture() {
            self.halfmove = 0;
            let cap_sq = if flags == Move::EP_CAPTURE {
                if us == WHITE { to - 8 } else { to + 8 }
            } else {
                to
            };
            let cp = self.take(cap_sq);
            subs[ns] = (piece_color(cp), piece_type(cp), cap_sq);
            ns += 1;
        }
        self.take(from);
        subs[ns] = (us, pt, from);
        ns += 1;
        let placed = if m.is_promo() { make_piece(us, m.promo_piece()) } else { piece };
        self.put(to, placed);
        adds[na] = (us, piece_type(placed), to);
        na += 1;

        if pt == PAWN {
            self.halfmove = 0;
            if flags == Move::DOUBLE_PUSH {
                let ep_sq = (from + to) / 2;
                if pawn_attacks(us, ep_sq) & self.piece_bb(them, PAWN) != 0 {
                    self.ep = ep_sq as u8;
                    self.hash ^= t.ep_keys[ep_sq & 7];
                }
            }
        } else if flags == Move::KING_CASTLE || flags == Move::QUEEN_CASTLE {
            let base = if us == WHITE { 0 } else { 56 };
            let (rf, rt) = if flags == Move::KING_CASTLE { (base + 7, base + 5) } else { (base, base + 3) };
            self.take(rf);
            self.put(rt, make_piece(us, ROOK));
            subs[ns] = (us, ROOK, rf);
            ns += 1;
            adds[na] = (us, ROOK, rt);
            na += 1;
        }

        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= t.castle_keys[self.castling as usize];
        if us == BLACK {
            self.fullmove += 1;
        }
        self.side = them;
        self.hash ^= t.side_key;

        let legal = !self.is_attacked(self.king_sq(us), them);
        if legal {
            if let Some(n) = crate::nnue::net() {
                n.apply_delta(&mut self.acc, &subs[..ns], &adds[..na]);
            }
        }
        legal
    }

    /// "Pass" move used by null-move pruning. Resets the halfmove clock so repetition
    /// checks never look back across a pass (positions before it weren't really reached).
    pub fn make_null(&mut self) {
        let t = tables();
        if self.ep != NO_SQ {
            self.hash ^= t.ep_keys[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        self.halfmove = 0;
        self.side = 1 - self.side;
        self.hash ^= t.side_key;
    }

    /// Static exchange evaluation: does move `m` win at least `threshold` centipawns
    /// once every capture-recapture on its destination square is played out?
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        if m.is_promo() || m.flags() == Move::EP_CAPTURE || m.is_castle() {
            return 0 >= threshold;
        }
        let from = m.from();
        let to = m.to();
        let victim = self.mailbox[to];
        let mut swap = if victim == NO_PIECE { 0 } else { SEE_VAL[piece_type(victim)] } - threshold;
        if swap < 0 {
            return false;
        }
        swap = SEE_VAL[piece_type(self.mailbox[from])] - swap;
        if swap <= 0 {
            return true;
        }
        let mut occ = self.occupied() ^ bit(from) ^ bit(to);
        let mut stm = self.side;
        let mut attackers = self.attackers_to(to, occ);
        let diag = self.pieces[BISHOP] | self.pieces[QUEEN];
        let orth = self.pieces[ROOK] | self.pieces[QUEEN];
        let mut res = 1i32;
        loop {
            stm = 1 - stm;
            attackers &= occ;
            let stm_att = attackers & self.colors[stm];
            if stm_att == 0 {
                break;
            }
            res ^= 1;
            let mut pt = PAWN;
            while pt < KING && stm_att & self.pieces[pt] == 0 {
                pt += 1;
            }
            if pt == KING {
                // The king may only recapture if nothing can take it back.
                return if attackers & !self.colors[stm] != 0 { res ^ 1 == 1 } else { res == 1 };
            }
            swap = SEE_VAL[pt] - swap;
            if swap < res {
                break;
            }
            let bb = stm_att & self.pieces[pt];
            occ ^= bb & bb.wrapping_neg();
            if pt == PAWN || pt == BISHOP || pt == QUEEN {
                attackers |= bishop_attacks(to, occ) & diag;
            }
            if pt == ROOK || pt == QUEEN {
                attackers |= rook_attacks(to, occ) & orth;
            }
        }
        res == 1
    }

    /// The same position with the board flipped top-to-bottom and colors swapped.
    /// A correct evaluation scores it exactly like the original (used for testing).
    pub fn mirrored(&self) -> Board {
        let mut m = Board::empty();
        for sq in 0..64 {
            let p = self.mailbox[sq];
            if p != NO_PIECE {
                m.add_piece(sq ^ 56, make_piece(1 - piece_color(p), piece_type(p)));
            }
        }
        m.side = 1 - self.side;
        m.castling = ((self.castling & 3) << 2) | ((self.castling >> 2) & 3);
        m.ep = if self.ep == NO_SQ { NO_SQ } else { self.ep ^ 56 };
        m.halfmove = self.halfmove;
        m.fullmove = self.fullmove;
        m.hash = m.compute_hash();
        m
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut list = MoveList::new();
        self.gen_moves(&mut list, false);
        list.as_slice()
            .iter()
            .copied()
            .filter(|&m| {
                let mut b = *self;
                b.make(m)
            })
            .collect()
    }

    /// Turns a UCI string like "e2e4" or "e7e8q" into one of our legal moves.
    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        self.legal_moves().into_iter().find(|m| m.to_uci() == s)
    }
}

#[inline(always)]
fn push_promos(list: &mut MoveList, from: usize, to: usize, capture: bool) {
    let cap = if capture { 4 } else { 0 };
    // Queen first: it's almost always the best one.
    for p in [3u16, 0, 2, 1] {
        list.push(Move::new(from, to, Move::PROMO | p | cap));
    }
}
