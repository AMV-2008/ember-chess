//! Transposition table: remembers results for positions already searched.

pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct Entry {
    pub key: u64,
    pub mv: u16,
    pub score: i16,
    pub depth: i8,
    pub flag: u8,
    pub age: u8,
}

pub struct TT {
    entries: Vec<Entry>,
    mask: usize,
    age: u8,
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let bytes = mb.max(1) * 1024 * 1024;
        let mut n = 1usize;
        while n * 2 * std::mem::size_of::<Entry>() <= bytes {
            n *= 2;
        }
        TT {
            entries: vec![Entry::default(); n],
            mask: n - 1,
            age: 0,
        }
    }

    pub fn clear(&mut self) {
        self.entries.iter_mut().for_each(|e| *e = Entry::default());
        self.age = 0;
    }

    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let e = self.entries[key as usize & self.mask];
        if e.flag != 0 && e.key == key {
            Some(e)
        } else {
            None
        }
    }

    #[inline]
    pub fn store(&mut self, key: u64, mv: u16, score: i32, depth: i32, flag: u8) {
        let age = self.age;
        let e = &mut self.entries[key as usize & self.mask];
        let same = e.key == key;
        // Replace unless the slot holds a deeper result for this same position from this search.
        if !same || e.age != age || depth + 2 >= e.depth as i32 || flag == BOUND_EXACT {
            let keep_move = same && mv == 0;
            *e = Entry {
                key,
                mv: if keep_move { e.mv } else { mv },
                score: score as i16,
                depth: depth.clamp(-1, 127) as i8,
                flag,
                age,
            };
        }
    }

    /// Permille of the table in use (sampled), for the UCI "hashfull" field.
    pub fn hashfull(&self) -> usize {
        let n = self.entries.len().min(1000);
        self.entries[..n]
            .iter()
            .filter(|e| e.flag != 0 && e.age == self.age)
            .count()
            * 1000
            / n
    }
}
