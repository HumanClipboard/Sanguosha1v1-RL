//! Training-only determinizations. Live games and replay RNG are never advanced.
use super::{card, Game};
mod copy;

impl Game {
    /// Sample hidden locations given known faces, public sizes and skill marks.
    /// This does not infer a posterior from the opponent's action history.
    pub fn sample_world(&self, seed: u64) -> Result<Self, &'static str> {
        if self.result.is_some() || self.legal.is_empty() {
            return Err("cannot search a terminal state");
        }
        let mut world = self.clone();
        let other = 1 - self.actor;
        let hand = &self.p[other].hand;
        let mut fixed = vec![false; hand.len()];
        let mut known_ids = Vec::new();
        // Known cards are a multiset of faces. Equal physical copies may have
        // changed places since the reveal. Never use a stale ID as a deck hint.
        for &known in self.known_hand(other) {
            let face = card(known);
            let matches = |i: usize| {
                let c = card(hand[i]);
                !fixed[i] && (c.kind, c.suit, c.rank) == (face.kind, face.suit, face.rank)
            };
            let index = (0..hand.len())
                .find(|&i| !fixed[i] && hand[i] == known)
                .or_else(|| (0..hand.len()).find(|&i| matches(i)))
                .ok_or("known card absent from hand")?;
            fixed[index] = true;
            known_ids.push(hand[index]);
        }
        // Keep only the searching player's knowledge. A private peek is not
        // evidence of the other player's chosen split between the two ends.
        let mine = &self.p[self.actor].state;
        let ends = mine.known_bottom.len() + mine.known_top.len();
        if ends > world.deck.len() {
            return Err("invalid remembered deck");
        }
        world.deck.truncate(world.deck.len() - mine.known_top.len());
        world.deck.drain(..mine.known_bottom.len());
        let opponent = &mut world.p[other];
        opponent.state.known_top.clear();
        opponent.state.known_bottom.clear();
        opponent.state.tracked_draws.clear();
        world.deck.extend(
            hand.iter()
                .enumerate()
                .filter_map(|(i, &c)| (!fixed[i]).then_some(c)),
        );
        world.deck.append(&mut opponent.stash);
        // The observer knows faces in reveal order, never where a known
        // card sat amongst indistinguishable hidden hand cards.
        let known = known_ids.len();
        let free = hand.len() - known;
        let hidden = free + self.p[other].stash.len();
        let copied = opponent.state.copied;
        opponent.hand[..known].copy_from_slice(&known_ids);
        let public = world.public.known[other].len();
        world.public.known[other].copy_from_slice(&known_ids[..public]);
        world.p[self.actor].state.tracked_draws.copy_from_slice(&known_ids[public..]);
        let opponent = &mut world.p[other];
        // Face-up retrievals from the discard pile stay fixed. Only sample
        // the remaining exemptions, without using concealed marks.
        let exempt_count = opponent.state.exempt.len() - opponent.state.shown_exempt.len();
        opponent
            .state
            .exempt
            .clone_from(&opponent.state.shown_exempt);
        world.rng = seed;
        let reserved = if copied {
            world.sample_copy(other, known, hidden)?
        } else {
            None
        };
        world.deck.sort_unstable();
        world.shuffle();
        if let Some(copy) = reserved {
            let position = self.deck.len() - ends + world.random(hidden);
            world.deck.insert(position, copy);
        }
        // Xiongmu's public count constrains rank, not suit, face or hand slot.
        // Assign exemptions without consulting the true marked IDs.
        let mut required = Vec::new();
        if exempt_count > 0 {
            let mut eligible = world.p[other].hand[..known]
                .iter()
                .copied()
                .filter(|&i| {
                    card(i).rank == super::skills::EXEMPT_RANK
                        && !world.p[other].state.shown_exempt.contains(&i)
                })
                .collect::<Vec<_>>();
            for _ in 0..exempt_count {
                let index = world.deck.iter().rposition(|&i| card(i).rank == super::skills::EXEMPT_RANK);
                let c = if let Some(j) = index.filter(|_| required.len() < free) {
                    let c = world.deck.swap_remove(j);
                    required.push(c);
                    c
                } else {
                    eligible.pop().ok_or("inconsistent exempt count")?
                };
                world.p[other].state.exempt.push(c);
            }
        }
        let split = world.deck.len() - self.p[other].stash.len();
        world.p[other].stash = world.deck.split_off(split);
        for id in &mut world.p[other].hand[known..] {
            *id = required.pop().or_else(|| world.deck.pop()).unwrap();
        }
        let mine = &world.p[self.actor].state;
        world.deck.splice(..0, mine.known_bottom.iter().copied());
        world.deck.extend(mine.known_top.iter().rev());
        Ok(world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_and_reproducible() {
        let mut g = Game::new(28, 0, 10000);
        let b = 1 - g.actor;
        g.public.known[b].push(g.p[b].hand[0]);
        g.p[b].stash.push(g.deck.pop().unwrap());
        let original = g.snapshot();
        let sample = g.sample_world(345).unwrap();
        let mut different = g.clone();
        different.deck.reverse();
        // Public knowledge fixes the face, never its original hidden slot.
        different.p[b].hand.swap(0, 2);
        std::mem::swap(&mut different.p[b].hand[1], &mut different.deck[1]);
        std::mem::swap(&mut different.p[b].stash[0], &mut different.deck[0]);
        different.rng = 9;
        assert_eq!(
            sample.snapshot(),
            different.sample_world(345).unwrap().snapshot()
        );
        assert_ne!(sample.deck, g.sample_world(346).unwrap().deck);
        assert_eq!(original, g.snapshot());
        assert_eq!(sample.p[b].hand[0], g.p[b].hand[0]);
        let pool = |w: &Game| {
            let mut cards = w.deck.clone();
            cards.extend(w.p[b].usable());
            cards.sort_unstable();
            cards
        };
        assert_eq!(pool(&g), pool(&sample));
    }
}
