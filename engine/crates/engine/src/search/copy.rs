//! Rebuild the other seat's duplicate from the observer's inventory.
//! A public face does not say which physical card supplied it.
use crate::{
    cards::{self, Id},
    skills::Step,
    Effect, Frame, Game, PublicState,
};

// The enabled deck has only one or two physical cards for most faces.
// Keep their stable labels in one shared index, not per sampled world.
fn by_face() -> &'static [Vec<Id>] {
    static INDEX: std::sync::OnceLock<Vec<Vec<Id>>> = std::sync::OnceLock::new();
    INDEX.get_or_init(|| {
        let cat = cards::catalogue();
        let mut ids = vec![Vec::new(); cat.faces.len()];
        for id in 0..cards::PACK as Id {
            ids[cat.face(id)].push(id);
        }
        ids
    })
}

impl Game {
    /// Called after merging the unknown locations into deck. A returned card
    /// is reserved for the concealed hand/stash part of that pool.
    pub(super) fn sample_copy(
        &mut self,
        other: usize,
        known: usize,
        hidden: usize,
    ) -> Result<Option<Id>, &'static str> {
        let me = self.actor;
        let cat = cards::catalogue();
        let owner = &self.p[other];
        let held = &self.p[me];
        let s = &held.state;
        // Keep the owner's known hand first. In particular, a publicly
        // returned card that is still known there must remain usable there.
        let mut visible: Vec<_> = owner.hand[..known]
            .iter()
            .chain(&held.hand)
            .chain(&held.stash)
            .chain(&held.equip)
            .chain(&owner.equip)
            .chain(&held.judge)
            .chain(&owner.judge)
            .chain(&self.trash)
            .chain(&self.table)
            .chain(&self.harvest)
            .chain(&s.viewed)
            .chain(&s.top)
            .chain(&s.bottom)
            .chain(&s.known_top)
            .chain(&s.known_bottom)
            .copied()
            .collect();
        // My own copy has an independent mark and must not become a base
        // card even if it printed the same face as the other seat's copy.
        visible.retain(|&i| cards::copied_by(i) != Some(me));
        let printed = by_face();
        let mut available = [false; cards::PACK];
        let mut bases = [0usize; cards::PACK];
        let mut placed = [0usize; cards::PACK];
        for &id in visible.iter().chain(&self.deck) {
            if cards::copied_by(id).is_none() {
                available[id as usize] = true;
                bases[cat.face(id)] += 1;
            }
        }
        for &id in &visible {
            placed[cat.face(id)] += 1;
        }
        let excess = (0..printed.len()).find(|&f| placed[f] > bases[f]);
        let declared = owner.state.reclaimed.map(|id| cat.face(id));
        let in_hand = |id: &Id| owner.hand[..known].contains(id);
        let returned = declared.and_then(|f| {
            visible
                .iter()
                .copied()
                .find(|i| cat.face(*i) == f && in_hand(i))
        });
        let may_draw = self.phase.reshuffles > 0 && !self.deck.is_empty();
        let face = if let Some(face) = declared.or(excess) {
            face
        } else {
            // Use printed multiplicities, not the cards that happen to remain
            // in the unknown pile. The source could have changed zones.
            let n = cards::DEAL_SIZE;
            let source = if hidden == 0 && !may_draw && !visible.is_empty() {
                let sources: Vec<_> = (0..n as Id).filter(|&i| placed[cat.face(i)] != 0).collect();
                if sources.is_empty() {
                    return Err("no feasible visible copy");
                }
                sources[self.random(sources.len())]
            } else {
                self.random(n) as Id
            };
            cat.face(source)
        };
        let source = printed[face][0];
        if source as usize >= cards::DEAL_SIZE {
            return Err("copy not in this pack");
        }
        let copy = cards::duplicate(source, other);
        let mut location = returned;
        // Knowing the face does not identify a later discard. With no
        // stronger evidence, exchange the labels among matching prints.
        // An excess or an empty hidden pool forces a visible location.
        if location.is_none() && placed[face] != 0 {
            let slots = if excess.is_some() || (hidden == 0 && !may_draw) {
                placed[face]
            } else {
                bases[face] + 1
            };
            let choice = self.random(slots);
            location = visible
                .iter()
                .copied()
                .filter(|&i| cat.face(i) == face)
                .nth(choice);
        }
        // Assign physical IDs in visible order, independent of which real ID
        // was discarded, revealed or shuffled away. Carry all live references
        // along so sibling actions and pending effects still use the right card.
        let mut ids: [Id; cards::ID_COUNT] = std::array::from_fn(|i| i as Id);
        for &i in &visible {
            ids[i as usize] = if location == Some(i) {
                copy
            } else {
                printed[cat.face(i)]
                    .iter()
                    .copied()
                    .find(|&id| std::mem::take(&mut available[id as usize]))
                    .ok_or("inconsistent visible copy counts")?
            };
        }
        let size = self.deck.len();
        self.deck.retain(|&i| cards::copied_by(i) == Some(me));
        self.deck.extend(
            available
                .into_iter()
                .enumerate()
                .filter_map(|(id, free)| free.then_some(id as Id)),
        );
        let reserve = location.is_none() && !may_draw && hidden != 0;
        if location.is_none() && !reserve {
            self.deck.push(copy);
        }
        if self.deck.len() + usize::from(reserve) != size {
            return Err("inconsistent duplicate inventory");
        }
        self.rebind_visible(&ids);
        let state = &mut self.p[other].state;
        state.copy_face = Some(copy);
        state.reclaimed = declared.map(|_| copy);
        state.blocked = state.blocked.map(|_| copy);
        // Physical exposure is a legacy replay field, not an announcement.
        state.copy_revealed = declared.is_some();
        Ok(reserve.then_some(copy))
    }

    fn rebind_visible(&mut self, ids: &[Id; cards::ID_COUNT]) {
        let bind = |i: &mut Id| *i = ids[*i as usize];
        for p in &mut self.p {
            let s = &mut p.state;
            for zone in [
                &mut p.hand,
                &mut p.stash,
                &mut p.equip,
                &mut p.judge,
                &mut s.viewed,
                &mut s.top,
                &mut s.bottom,
                &mut s.known_top,
                &mut s.known_bottom,
                &mut s.tracked_draws,
                &mut s.exempt,
                &mut s.shown_exempt,
            ] {
                zone.iter_mut().for_each(bind);
            }
            if let Some((id, _)) = &mut s.boost {
                bind(id);
            }
        }
        for zone in [
            &mut self.trash,
            &mut self.table,
            &mut self.harvest,
            &mut self.selected,
        ] {
            zone.iter_mut().for_each(bind);
        }
        for a in &mut self.legal {
            a.id.iter_mut().for_each(bind);
        }
        for frame in &mut self.stack {
            use Effect::*;
            match frame {
                Frame::SkillStep(Step::Qingshi(id, _, _)) => id.iter_mut().for_each(bind),
                Frame::Resolve(effect) => match effect {
                    Finish(id)
                    | FinishBy(_, id)
                    | Null(id, ..)
                    | Answer(_, _, id, _)
                    | Burn(_, id) => bind(id),
                    Use(a) => a.id.iter_mut().for_each(bind),
                    Spear(_, x, y) => x.iter_mut().chain(y).for_each(bind),
                    Rescue(..) | Move(..) | Give | Reveal(_) | Choose(_) | Clear | Attack(_)
                    | Dodge(_) | Axe(_) | Ice(_) | Horse(_) | Hurt(_) | Save(..) | Cost(_) => (),
                },
                _ => (),
            }
        }
        self.public.rebind(ids);
    }
}

impl PublicState {
    fn rebind(&mut self, ids: &[Id; cards::ID_COUNT]) {
        for i in self
            .known
            .iter_mut()
            .flatten()
            .chain(self.opened.iter_mut().filter_map(|e| e.3.as_mut()))
        {
            *i = ids[*i as usize];
        }
        // Historical events describe printed faces, not references to a
        // live card. In particular a reveal may have long since been recycled.
        let cat = cards::catalogue();
        for e in self
            .history
            .iter_mut()
            .chain(self.actions.iter_mut().flatten().map(|x| &mut x.1))
            .chain(self.skills.iter_mut().flatten().map(|x| &mut x.1))
        {
            if let Some(i) = &mut e.3 {
                let f = cat.face(*i);
                *i = by_face()[f][0];
            }
        }
        if let Some(old) = &mut self.legacy {
            old.rebind(ids);
        }
    }
}
