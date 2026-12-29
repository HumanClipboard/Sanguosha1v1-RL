use engine::Game;
use rayon::prelude::*;
pub use sgs_engine as engine;
pub struct Pool(pub Vec<Game>);
impl Pool {
    pub fn new(specs: Vec<(u64, usize, i32)>) -> Result<Self, &'static str> {
        Self::scenarios(
            specs
                .into_iter()
                .map(|(seed, s, h)| (seed, s, h, engine::General::SunJian))
                .collect(),
        )
    }
    pub fn scenarios(specs: Vec<(u64, usize, i32, engine::General)>) -> Result<Self, &'static str> {
        Self::duels(
            specs
                .into_iter()
                .map(|(seed, s, h, hero)| (seed, s, h, hero, engine::General::Blank))
                .collect(),
        )
    }
    pub fn duels(
        specs: Vec<(u64, usize, i32, engine::General, engine::General)>,
    ) -> Result<Self, &'static str> {
        if specs.is_empty()
            || specs
                .iter()
                .any(|&(_, s, h, _, _)| s > 1 || !(1..=1_000_000).contains(&h))
        {
            return Err("invalid scenario");
        }
        Ok(Self(
            specs
                .into_iter()
                .map(|(seed, s, h, hero, rival)| Game::duel(seed, s, h, hero, rival))
                .collect(),
        ))
    }
    pub fn step(&mut self, ids: &[usize]) -> Result<(), &'static str> {
        if ids.len() != self.0.len()
            || self
                .0
                .iter()
                .zip(ids)
                .any(|(g, &i)| g.result.is_none() && i >= g.legal.len())
        {
            return Err("invalid action batch");
        }
        let run = |(g, i): (&mut Game, &usize)| {
            if g.result.is_none() {
                g.step(*i).unwrap()
            }
        };
        if ids.len() < 32 {
            self.0.iter_mut().zip(ids).for_each(run)
        } else {
            self.0
                .par_iter_mut()
                .with_min_len(16)
                .zip(ids)
                .for_each(run)
        }
        Ok(())
    }

    /// Advance only the submitted tables, then resolve forced moves in place.
    /// With moves=None, just drain the initial forced sequences. Return one
    /// engine step count per requested slot, in the original request order.
    pub fn advance_ready(
        &mut self,
        slots: &[usize],
        moves: Option<&[usize]>,
    ) -> Result<Vec<usize>, &'static str> {
        let mut selected = vec![None; self.0.len()];
        if moves.is_some_and(|m| m.len() != slots.len()) {
            return Err("invalid move count");
        }
        for (j, &i) in slots.iter().enumerate() {
            let g = self.0.get(i).ok_or("invalid table index")?;
            if selected[i].replace(j).is_some()
                || g.result.is_some()
                || moves.is_some_and(|m| m[j] >= g.legal.len())
            {
                return Err("invalid table or action");
            }
        }
        let advance = |g: &mut Game, j: usize| {
            let mut steps = 0;
            if let Some(ids) = moves {
                g.step(ids[j]).unwrap();
                steps += 1;
            }
            while g.result.is_none() && g.legal.len() == 1 {
                g.step(0).unwrap();
                steps += 1;
            }
            steps
        };
        let mut counts = vec![0; slots.len()];
        if slots.len() < 32 {
            for (j, &i) in slots.iter().enumerate() {
                counts[j] = advance(&mut self.0[i], j);
            }
        } else {
            let done: Vec<_> = self
                .0
                .par_iter_mut()
                .with_min_len(16)
                .zip(selected.par_iter())
                .filter_map(|(g, &j)| j.map(|k| (k, advance(g, k))))
                .collect();
            for (j, n) in done {
                counts[j] = n;
            }
        }
        Ok(counts)
    }
}
pub mod search;
pub mod view;
pub mod belief;
pub mod privileged;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_rejects_invalid_batches_before_mutating() {
        let mut p = Pool::new(vec![(11, 0, 300), (12, 1, 4)]).unwrap();
        let original = view::encode(&p);
        for (ids, moves) in [
            (vec![0, 0], vec![0, 0]),
            (vec![1, 0], vec![0, usize::MAX]),
            (vec![0, 2], vec![0, 0]),
            (vec![0, 1], vec![0]),
        ] {
            assert!(p.advance_ready(&ids, Some(&moves)).is_err());
            assert_eq!(view::encode(&p), original);
        }
    }

    #[test]
    fn forced_runs_match_single_steps() {
        let specs = (0..40).map(|i| (i, i as usize % 2, 4)).collect::<Vec<_>>();
        let mut p = Pool::new(specs.clone()).unwrap();
        let mut reference = Pool::new(specs).unwrap();
        let mut extra = 0;
        for round in 0..50 {
            let ids: Vec<_> = (0..38).rev().filter(|&i| p.0[i].result.is_none()).collect();
            let moves = ids
                .iter()
                .map(|&i| (17 * i + 7 * round + 1) % p.0[i].legal.len())
                .collect::<Vec<_>>();
            let counts = p.advance_ready(&ids, Some(&moves)).unwrap();
            for ((i, action), n) in ids.into_iter().zip(moves).zip(counts) {
                let g = &mut reference.0[i];
                g.step(action).unwrap();
                let mut count = 1;
                while g.result.is_none() && g.legal.len() == 1 {
                    g.step(0).unwrap();
                    count += 1;
                }
                assert_eq!(n, count);
                extra += count - 1;
                assert_eq!(g.result, p.0[i].result);
            }
            assert_eq!(view::encode(&p), view::encode(&reference));
        }
        assert!(extra > 0);
    }
}
