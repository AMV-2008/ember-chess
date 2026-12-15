//! Transposition table: 4-slot cache-line buckets with age and bound replacement.

pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Entry {
    pub key: u64,
    pub mv: u16,
    pub score: i16,
    pub depth: i8,
    pub flag: u8,
    pub age: u8,
    pub _pad: u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Bucket([Entry; 4]);

pub struct TT {
    buckets: Vec<Bucket>,
    mask: usize,
    age: u8,
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let bytes = mb.max(1) * 1024 * 1024;
        let mut n = 1usize;
        while n * 2 * std::mem::size_of::<Bucket>() <= bytes {
            n *= 2;
        }
        TT {
            buckets: vec![Bucket::default(); n],
            mask: n - 1,
            age: 0,
        }
    }

    pub fn clear(&mut self) {
        self.buckets.iter_mut().for_each(|b| *b = Bucket::default());
        self.age = 0;
    }

    pub fn new_search(&mut self) {
        self.age = (self.age + 1) & 63;
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let bucket = &self.buckets[key as usize & self.mask].0;
        for &e in bucket {
            if e.flag != 0 && e.key == key {
                return Some(e);
            }
        }
        None
    }

    #[inline]
    pub fn store(&mut self, key: u64, mv: u16, score: i32, depth: i32, flag: u8) {
        let age = self.age;
        let bucket = &mut self.buckets[key as usize & self.mask].0;

        // First check if this exact position is already in one of the 4 slots.
        for e in bucket.iter_mut() {
            if e.flag != 0 && e.key == key {
                if e.age != age || depth + 2 >= e.depth as i32 || flag == BOUND_EXACT {
                    let keep_move = mv == 0;
                    *e = Entry {
                        key,
                        mv: if keep_move { e.mv } else { mv },
                        score: score as i16,
                        depth: depth.clamp(-1, 127) as i8,
                        flag,
                        age,
                        _pad: 0,
                    };
                }
                return;
            }
        }

        // Otherwise, find an empty slot or replace the least valuable entry.
        let mut victim = 0;
        let mut lowest_value = i32::MAX;
        for (i, e) in bucket.iter().enumerate() {
            if e.flag == 0 {
                victim = i;
                break;
            }
            let age_diff = ((age.wrapping_sub(e.age)) & 63) as i32;
            let exact_bonus = if e.flag == BOUND_EXACT { 3 } else { 0 };
            let value = e.depth as i32 - 4 * age_diff + exact_bonus;
            if value < lowest_value {
                lowest_value = value;
                victim = i;
            }
        }

        bucket[victim] = Entry {
            key,
            mv,
            score: score as i16,
            depth: depth.clamp(-1, 127) as i8,
            flag,
            age,
            _pad: 0,
        };
    }

    /// Permille of the table in use (sampled), for the UCI "hashfull" field.
    pub fn hashfull(&self) -> usize {
        let sample_buckets = self.buckets.len().min(250);
        let total_slots = sample_buckets * 4;
        let used = self.buckets[..sample_buckets]
            .iter()
            .flat_map(|b| b.0.iter())
            .filter(|e| e.flag != 0 && e.age == self.age)
            .count();
        used * 1000 / total_slots
    }
}