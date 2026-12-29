//! A non-strategic count prior, calculated from the projected rows alone.
//! No Game, RNG, physical ID or label reaches this module.
use crate::engine::cards::{catalogue, PACK};
use rayon::prelude::*;

pub const BINS: usize = 6;
const LAST: usize = BINS - 1;
const MAX: usize = PACK + 2;

fn choose(n: usize, k: usize) -> f64 {
    static C: std::sync::OnceLock<Vec<[f64; MAX + 1]>> = std::sync::OnceLock::new();
    if k > n {
        return 0.0;
    }
    C.get_or_init(|| {
        let mut rows = vec![[0.; MAX + 1]; MAX + 1];
        for n in 0..=MAX {
            rows[n][0] = 1.;
            for k in 1..=n {
                rows[n][k] = rows[n - 1][k - 1] + rows[n - 1][k];
            }
        }
        rows
    })[n][k]
}

// Probability of each count in 0..4, 5+. Sum the small tail directly
// instead of subtracting near-identical floats for rare outcomes.
fn hyper(n: usize, m: usize, draws: usize) -> [f64; BINS] {
    let mut p = [0.; BINS];
    let denom = choose(n, draws);
    for k in draws.saturating_sub(n - m)..=draws.min(m) {
        p[k.min(LAST)] += choose(m, k) * choose(n - m, draws - k) / denom;
    }
    p
}

#[derive(Default, Clone, Copy)]
struct Counts {
    size: usize,
    eligible: usize,
}
impl Counts {
    fn add(&mut self, n: usize, eligible: bool) {
        self.size += n;
        if eligible {
            self.eligible += n;
        }
    }
}

// First fill public rank-constrained slots. Remaining slots are sampled
// without replacement from the *remaining* population, including that rank.
fn reserved(pool: Counts, hit: Counts, h: usize, r: usize) -> [f64; BINS] {
    if r == 0 {
        return hyper(pool.size, hit.size, h);
    }
    let mut p = [0.; BINS];
    for (i, weight) in hyper(pool.eligible, hit.eligible, r)
        .into_iter()
        .enumerate()
    {
        if weight == 0. {
            continue;
        }
        if i == LAST {
            p[LAST] += weight;
        } else {
            for (j, v) in hyper(pool.size - r, hit.size - i, h - r)
                .into_iter()
                .enumerate()
            {
                p[(i + j).min(LAST)] += weight * v;
            }
        }
    }
    p
}

pub fn grains() -> [usize; 4] {
    let faces = &catalogue().faces;
    let high = |j: usize| faces.iter().map(|x| x[j]).max().unwrap() as usize;
    [faces.len(), high(0), high(1), high(2)]
}

fn prior(raw: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    let faces = &catalogue().faces;
    let [k, kinds, suits, _] = grains();
    let groups = out.len() / (BINS * 4);
    let mut unknown = vec![0_i32; k];
    let mut pages = 0_u64;
    let mut hand = None;
    let mut known = 0;
    let mut deck = None;
    let (mut copies, mut rank, mut required) = (0, 0, 0);
    for row in raw.chunks_exact(64) {
        let v = |i: usize| i32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
        match v(0) {
            1 => {
                deck = match v(7) {
                    1 => Some(9),
                    2 => Some(10),
                    _ => None,
                }
            }
            2 if v(1) == 2 => hand = Some(v(11)),
            13 => known += 1,
            16 => {
                let page = (v(2) - 1) as usize;
                if page >= k.div_ceil(16) || pages & (1 << page) != 0 {
                    return Err("invalid face page");
                }
                pages |= 1 << page;
                for j in 0..16.min(k - page * 16) {
                    let word = v(8 + j / 2) >> (15 * (j % 2));
                    unknown[16 * page + j] -= (0..5).map(|z| (word >> (3 * z)) & 7).sum::<i32>();
                }
            }
            17 if v(2) == 2 => {
                if v(3) == 0 {
                    copies += 1;
                } else {
                    let f = faces
                        .iter()
                        .position(|x| x[..3] == [v(3), v(4), v(5)])
                        .ok_or("unknown printed face")?;
                    unknown[f] += 1;
                }
            }
            17 if v(2) == 3 => {
                rank = v(5);
                required = v(8) as usize;
            }
            _ => (),
        }
    }
    let col = deck.ok_or("missing deck type")?;
    if pages != (1 << k.div_ceil(16)) - 1 {
        return Err("incomplete public face ledger");
    }
    let h = (hand.ok_or("missing opposing hand")? as usize)
        .checked_sub(known)
        .ok_or("invalid known hand size")?;
    let mut base = vec![Counts::default(); groups];
    let mut hits = base.clone();
    let mut printed = Counts::default();
    let mut pool = Counts::default();
    for (f, x) in faces.iter().enumerate() {
        let initial = x[col];
        let left = initial + unknown[f];
        // An observed excess identifies a previously anonymous copy.
        copies += left.min(0);
        let count = left.max(0) as usize;
        let eligible = x[2] == rank;
        printed.add(initial as usize, eligible);
        pool.add(count, eligible);
        for j in [
            f,
            k + x[0] as usize - 1,
            k + kinds + x[1] as usize - 1,
            k + kinds + suits + x[2] as usize - 1,
        ] {
            hits[j].add(count, eligible);
            base[j].add(initial as usize, eligible);
        }
    }
    // The actor knows their own printed copy. At most one opposing face
    // remains anonymous. Mix over the printed deck, conditioning on feasibility.
    if !(0..=1).contains(&copies)
        || h > pool.size + copies as usize
        || required > h
        || pool.eligible + (copies as usize) < required
        || pool.size + copies as usize > MAX
    {
        return Err("inconsistent public inventory");
    }
    for ((hit, original), dst) in hits
        .into_iter()
        .zip(base)
        .zip(out.chunks_exact_mut(BINS * 4))
    {
        let mut p = [0.; BINS];
        if copies == 0 {
            p = reserved(pool, hit, h, required);
        } else {
            let both = original.eligible;
            let hit_only = original.size - both;
            let rank_only = printed.eligible - both;
            let neither = printed.size - printed.eligible - hit_only;
            for (w, present, eligible) in [
                (both, true, true),
                (hit_only, true, false),
                (rank_only, false, true),
                (neither, false, false),
            ] {
                if w == 0 {
                    continue;
                }
                let (mut total, mut local) = (pool, hit);
                total.add(1, eligible);
                local.add(present as usize, eligible);
                if total.eligible < required {
                    continue;
                }
                for (a, b) in p.iter_mut().zip(reserved(total, local, h, required)) {
                    *a += w as f64 * b;
                }
            }
        }
        let sum: f64 = p.iter().sum();
        if sum <= 0. {
            return Err("no feasible allocation");
        }
        for (chunk, v) in dst.chunks_exact_mut(4).zip(p) {
            chunk.copy_from_slice(&((v / sum) as f32).to_le_bytes());
        }
    }
    Ok(())
}

pub fn public_priors(raw: &[u8], rows: usize) -> Result<Vec<u8>, &'static str> {
    if !(1..=4096).contains(&rows) || raw.is_empty() || raw.len() % (64 * rows) != 0 {
        return Err("invalid public batch");
    }
    let stride = grains().iter().sum::<usize>() * BINS * 4;
    let mut dst = vec![0; stride * (raw.len() / (64 * rows))];
    dst.par_chunks_mut(stride)
        .zip(raw.par_chunks(64 * rows))
        .with_min_len(32)
        .try_for_each(|(out, e)| prior(e, out))?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_replacement_and_reservations() {
        assert_eq!(hyper(4, 2, 2), [1. / 6., 4. / 6., 1. / 6., 0., 0., 0.]);
        let all = Counts {
            size: 4,
            eligible: 2,
        };
        let hit = Counts {
            size: 2,
            eligible: 2,
        };
        assert_eq!(reserved(all, hit, 2, 1), [0., 2. / 3., 1. / 3., 0., 0., 0.]);
        assert_eq!(hyper(12, 12, 9), [0., 0., 0., 0., 0., 1.]);
    }
}
