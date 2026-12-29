//! Bounded counterfactual lines. Only the acting seat's public projection leaves Rust.
use crate::{
    engine::{Game, ResultCode},
    view::{pack, rows, Visible},
    Pool,
};
use rayon::prelude::*;
use std::collections::HashMap;

/// Undiscounted, terminal-only outcome from the root actor's seat.
pub const WIN: f32 = 1.;
pub const VALUE_BOUND: f32 = WIN;

struct Line {
    game: Game,
    seat: usize,
    turn: u32,
    hero: usize,
    prediction: usize,
    score: Option<f32>,
}

impl Line {
    fn evaluate(&mut self, value: f32) {
        let sign = if self.game.actor == self.seat { 1. } else { -1. };
        self.score = Some(sign * value.clamp(-VALUE_BOUND, VALUE_BOUND));
    }

    fn play(&mut self, action: usize) -> Result<(), &'static str> {
        let g = &mut self.game;
        g.step(action)?;
        while g.result.is_none() && g.legal.len() == 1 {
            g.step(0)?;
        }
        self.score = match g.result {
            Some(ResultCode::Win(s)) => Some(if s == self.seat { WIN } else { -WIN }),
            Some(ResultCode::Draw) => Some(0.),
            Some(ResultCode::Cutoff) => Some(f32::NAN),
            None => None,
        };
        Ok(())
    }
}

pub struct Batch {
    pub role: usize,
    pub n: usize,
    pub m: usize,
    pub len: usize,
    pub bytes: Vec<u8>,
}

pub struct Search {
    lines: Vec<Line>,
    counts: Vec<usize>,
    worlds: usize,
    pending: usize,
}

impl Search {
    /// Order: root, shared world, legal action. Never sample again within a sibling set.
    pub fn new(
        pool: &Pool,
        slots: &[usize],
        heroes: &[usize],
        seeds: &[u64],
    ) -> Result<Self, &'static str> {
        let n = slots.len();
        if n == 0 || n > 1024 || heroes.len() != n || seeds.len() % n != 0
            || !(1..=8).contains(&(seeds.len() / n)) || heroes.iter().any(|&s| s > 1)
            || slots.iter().any(|&i| i >= pool.0.len() || pool.0[i].result.is_some())
        {
            return Err("invalid search batch");
        }
        let worlds = seeds.len() / n;
        let counts = slots.iter().map(|&i| pool.0[i].legal.len()).collect();
        let groups: Result<Vec<_>, _> = seeds.par_iter().enumerate().map(|(j, &seed)| {
            let i = j / worlds;
            let g = pool.0[slots[i]].sample_world(seed)?;
            (0..g.legal.len()).map(|a| {
                let mut line = Line {
                    game: g.clone(), seat: g.actor, turn: g.turns, hero: heroes[i],
                    prediction: 0, score: None,
                };
                line.play(a)?;
                Ok(line)
            }).collect::<Result<Vec<_>, &'static str>>()
        }).collect();
        Ok(Self { lines: groups?.into_iter().flatten().collect(), counts, worlds, pending: 0 })
    }

    pub fn frontier(&mut self) -> Result<Vec<Batch>, &'static str> {
        if self.pending != 0 {
            return Err("predictions still pending");
        }
        // Equal visible inputs under the same network need just one inference.
        // The games themselves stay distinct even if their hidden futures differ.
        let visible: Vec<_> = self.lines.par_iter().enumerate()
            .filter(|(_, l)| l.score.is_none())
            .map(|(i, l)| (i, l.game.actor ^ l.hero, rows(&l.game)))
            .collect();
        let mut unique: [HashMap<Visible, usize>; 2] = Default::default();
        let mut order = Vec::new();
        for (i, role, obs) in visible {
            let key = unique[role].entry(obs).or_insert_with(|| {
                let id = order.len();
                order.push(0);
                id
            });
            self.lines[i].prediction = *key;
        }
        let mut batches = Vec::new();
        for (role, table) in unique.into_iter().enumerate() {
            let mut list: Vec<_> = table.into_iter().collect();
            // Deterministic ties regardless of hash order. Group by length to
            // contain padding, including rare positions with very large hands.
            list.sort_unstable_by_key(|((e, a), id)| (e.len() + a.len(), *id));
            let sorted: Vec<_> = list.into_iter().map(|(obs, id)| {
                order[id] = self.pending;
                self.pending += 1;
                obs
            }).collect();
            for batch in sorted.chunks(256) {
                let ne = batch.iter().map(|v| v.0.len()).max().unwrap();
                let na = batch.iter().map(|v| v.1.len()).max().unwrap();
                // Reserve one token for VALUE, so the joint sequence aligns to 8.
                let (n, m) = crate::view::bucket(ne, na, &crate::view::SEARCH_BUCKETS);
                batches.push(Batch { role, n, m, len: batch.len(), bytes: pack(batch, n, m) });
            }
        }
        for line in &mut self.lines {
            if line.score.is_none() {
                line.prediction = order[line.prediction];
            }
        }
        Ok(batches)
    }

    pub fn advance(&mut self, moves: &[usize], values: &[f32]) -> Result<(), &'static str> {
        self.advance_to(moves, values, 1)
    }

    pub fn advance_to(&mut self, moves: &[usize], values: &[f32], turns: u32) -> Result<(), &'static str> {
        if !(1..=2).contains(&turns) || self.pending == 0 || moves.len() != self.pending || values.len() != self.pending
            || values.iter().any(|v| !v.is_finite())
            || self.lines.iter().any(|l| l.score.is_none() && moves[l.prediction] >= l.game.legal.len())
        {
            return Err("invalid search predictions");
        }
        self.lines.par_iter_mut().filter(|l| l.score.is_none()).try_for_each(|l| {
            let i = l.prediction;
            if l.game.turns.saturating_sub(l.turn) >= turns {
                // V is always from the leaf actor's perspective.
                l.evaluate(values[i]);
                Ok(())
            } else {
                l.play(moves[i])
            }
        })?;
        self.pending = 0;
        Ok(())
    }

    /// Stop ALL remaining siblings at a predeclared decision horizon. A
    /// wall-clock timeout, in contrast, must never score a partial frontier.
    pub fn evaluate_frontier(&mut self, values: &[f32], turns: u32) -> Result<usize, &'static str> {
        if !(1..=2).contains(&turns) || self.pending == 0 || values.len() != self.pending
            || values.iter().any(|v| !v.is_finite())
        {
            return Err("invalid leaf predictions");
        }
        let mut depth_leaves = 0;
        for line in self.lines.iter_mut().filter(|l| l.score.is_none()) {
            if line.game.turns.saturating_sub(line.turn) < turns {
                depth_leaves += 1;
            }
            line.evaluate(values[line.prediction]);
        }
        self.pending = 0;
        Ok(depth_leaves)
    }

    /// Preserve pairing for out-of-sample checks. Unfinished and censored
    /// lines invalidate their entire root/world in the teacher.
    pub fn world_scores(&self) -> Vec<f32> {
        self.lines.iter().map(|l| l.score.unwrap_or(f32::NAN)).collect()
    }

    /// Censor a whole paired world on any cutoff. With no usable worlds
    /// Q is constant across actions, hence the target stays at the prior.
    pub fn scores(&self) -> Result<(Vec<f32>, usize), &'static str> {
        let mut result = Vec::new();
        let mut offset = 0;
        let mut censored = 0;
        for &n in &self.counts {
            let mut sums = vec![0.; n];
            let mut count = 0;
            for _ in 0..self.worlds {
                let lines = &self.lines[offset..offset + n];
                offset += n;
                if lines.iter().any(|l| l.score.is_none()) {
                    return Err("unfinished search");
                }
                if lines.iter().any(|l| l.score.unwrap().is_nan()) {
                    censored += 1;
                    continue;
                }
                for (sum, line) in sums.iter_mut().zip(lines) {
                    *sum += line.score.unwrap();
                }
                count += 1;
            }
            result.extend(sums.into_iter().map(|s| s / count.max(1) as f32));
        }
        Ok((result, censored))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_lines_match_serial_play_in_both_seats() {
        let seats = [0, 1, 0, 1];
        let pool = Pool::new((0..4).map(|i| (41 + i, seats[i as usize], 8)).collect()).unwrap();
        let before: Vec<_> = pool.0.iter().map(Game::snapshot).collect();
        let seeds = [31, 32, 53, 54, 75, 76, 97, 98];
        let mut search = Search::new(&pool, &[0, 1, 2, 3], &seats, &seeds).unwrap();
        let v = [0.27, -0.51];
        let mut leaves = [0; 2];
        let mut expected = Vec::new();
        for (i, root) in pool.0.iter().enumerate() {
            for action in 0..root.legal.len() {
                let mut q = 0.;
                for &seed in &seeds[2*i..2*i+2] {
                    let mut g = root.sample_world(seed).unwrap();
                    g.step(action).unwrap();
                    while g.result.is_none() && (g.turns == root.turns || g.legal.len() == 1) {
                        g.step(0).unwrap();
                    }
                    q += match g.result {
                        Some(ResultCode::Win(s)) => if s == root.actor { WIN } else { -WIN },
                        Some(ResultCode::Draw) => 0.,
                        Some(ResultCode::Cutoff) => panic!("unexpected cutoff"),
                        None => {
                            let role = g.actor ^ seats[i];
                            leaves[role] += 1;
                            if g.actor == root.actor { v[role] } else { -v[role] }
                        }
                    };
                }
                expected.push(q / 2.);
            }
        }
        assert!(leaves.iter().all(|&n| n > 0));
        assert!(search.scores().is_err());
        loop {
            let batches = search.frontier().unwrap();
            if batches.is_empty() {
                break;
            }
            let mut values = Vec::new();
            for b in batches {
                values.extend(vec![v[b.role]; b.len]);
            }
            assert!(search.advance(&[], &values).is_err());
            search.advance(&vec![0; values.len()], &values).unwrap();
        }
        assert_eq!(search.scores().unwrap(), (expected, 0));
        assert_eq!(pool.0.iter().map(Game::snapshot).collect::<Vec<_>>(), before);
    }

    #[test]
    fn deeper_search_preserves_root_world_action_order() {
        let pool = Pool::new(vec![(44, 0, 8), (43, 1, 8)]).unwrap();
        let seeds = [11, 12, 13, 14, 15, 16];
        let mut s = Search::new(&pool, &[0, 1], &[0, 1], &seeds).unwrap();
        assert!(s.world_scores().iter().any(|x| x.is_nan()));
        let mut expected = vec![];
        for (i, root) in pool.0.iter().enumerate() {
            for &seed in &seeds[i*3..i*3+3] {
                for a in 0..root.legal.len() {
                    let mut g = root.sample_world(seed).unwrap();
                    g.step(a).unwrap();
                    while g.result.is_none() && (g.turns < root.turns+2 || g.legal.len() == 1) {
                        g.step(0).unwrap();
                    }
                    expected.push(match g.result {
                        Some(ResultCode::Win(w)) => if root.actor == w { WIN } else { -WIN },
                        Some(ResultCode::Draw) => 0.,
                        Some(ResultCode::Cutoff) => panic!("unexpected cutoff"),
                        None => if g.actor == root.actor { 0.35 } else { -0.35 },
                    });
                }
            }
        }
        loop {
            let n: usize = s.frontier().unwrap().iter().map(|b| b.len).sum();
            if n == 0 { break; }
            assert!(s.advance_to(&vec![0;n], &vec![0.35;n], 0).is_err());
            s.advance_to(&vec![0;n], &vec![0.35;n], 2).unwrap();
        }
        assert_eq!(s.world_scores(), expected);
    }

    #[test]
    fn decision_cap_scores_the_whole_frontier_in_root_perspective() {
        let pool = Pool::new(vec![(44, 0, 8), (43, 1, 8)]).unwrap();
        let mut search = Search::new(&pool, &[0, 1], &[0, 1], &[91, 92, 93, 94]).unwrap();
        let n = search.frontier().unwrap().iter().map(|b| b.len).sum();
        let values: Vec<_> = (0..n).map(|i| (i+1) as f32 / n as f32).collect();
        let expected: Vec<_> = search.lines.iter().map(|l| {
            let sign = if l.seat == l.game.actor { 1. } else { -1. };
            l.score.unwrap_or(sign * values[l.prediction])
        }).collect();
        assert!(search.evaluate_frontier(&[], 2).is_err());
        assert!(search.evaluate_frontier(&vec![f32::NAN; n], 2).is_err());
        assert!(search.evaluate_frontier(&values, 2).unwrap() > 0);
        assert_eq!(search.world_scores(), expected);
        assert!(search.frontier().unwrap().is_empty());
        assert!(search.scores().is_ok());
    }

    #[test]
    fn hp_cannot_change_the_score_of_a_line() {
        let pool = Pool::new(vec![(42, 0, 640)]).unwrap();
        let mut search = Search::new(&pool, &[0], &[0], &[1, 2]).unwrap();
        for line in &mut search.lines {
            line.score = Some(0.25);
            line.game.p[line.seat].hp = -2;
            line.game.p[1 - line.seat].hp = 1;
        }
        assert_eq!(search.scores().unwrap(), (vec![0.25; search.counts[0]], 0));
    }

    #[test]
    fn cutoff_discards_only_matched_world() {
        let pool = Pool::new(vec![(42, 0, 8)]).unwrap();
        let mut s = Search::new(&pool, &[0], &[0], &[1, 2]).unwrap();
        let n = s.counts[0];
        for (i, line) in s.lines.iter_mut().enumerate() {
            line.score = Some(if i < n { 1. } else { -1. });
        }
        s.lines[0].score = Some(f32::NAN);
        assert_eq!(s.scores().unwrap(), (vec![-1.; n], 1));
        s.lines[n].score = Some(f32::NAN);
        assert_eq!(s.scores().unwrap(), (vec![0.; n], 2));
    }
}
