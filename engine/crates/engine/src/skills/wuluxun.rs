use super::Step;
use crate::{card, Action, Frame, Game, Hit, Skill};

impl Game {
    pub(super) fn exchange(&mut self, a: usize, x: Action) {
        if let Some(i) = x.id {
            self.selected.push(i);
            self.stack.push(Frame::SkillStep(Step::Exchange(a)));
            return;
        }
        if self.selected.is_empty() {
            return;
        }
        let n = self.selected.len();
        self.forget_deck();
        // Exchanging only public equipment does not hide any hand card.
        if self.selected.iter().any(|i| self.p[a].hand.contains(i)) {
            self.forget_hand(a);
        }
        for i in std::mem::take(&mut self.selected) {
            self.remove(a, i);
            let pos = self.random(self.deck.len() + 1);
            self.deck.insert(pos, i);
        }
        // Search after insertion, including eights just put back. Sampling
        // without replacement must not shuffle the remaining draw pile.
        let mut eights = self
            .deck
            .iter()
            .chain(&self.trash)
            .copied()
            .filter(|&i| card(i).rank == super::EXEMPT_RANK)
            .collect::<Vec<_>>();
        for _ in 0..n.min(eights.len()) {
            let at = self.random(eights.len());
            let i = eights.swap_remove(at);
            if let Some(pos) = self.trash.iter().position(|&j| j == i) {
                // A public discard leaving the pile is visible in a duel.
                self.trash.remove(pos);
                self.public.known[a].push(i);
                self.p[a].state.shown_exempt.push(i);
            } else {
                self.deck.retain(|&j| j != i);
            }
            self.p[a].state.exempt.push(i);
            self.p[a].hand.push(i);
        }
        self.emit("xiongmu", a, a, None, n as i32);
    }

    /// A single trigger for one use or response, including a virtual card.
    /// A virtual card with no printed rank cannot match a rank in hand.
    pub(crate) fn on_card(&mut self, a: usize, rank: Option<u8>) {
        let p = &self.p[a];
        if p.has_skill(Skill::Zhangcai) && (rank == Some(8) || p.state.expanded) {
            let n = p
                .hand
                .iter()
                .filter(|&&i| Some(card(i).rank) == rank)
                .count()
                .max(1);
            self.stack.push(Frame::SkillStep(Step::Zhangcai(a, n)));
        }
    }

    pub(crate) fn receiving_damage(&mut self, h: &mut Hit) {
        let p = &mut self.p[h.to];
        if p.has_skill(Skill::Xiongmu) && !p.state.struck {
            p.state.struck = true;
            if p.hand.len() as i32 <= p.hp {
                h.n -= 1;
                self.emit("reduce", h.to, h.to, None, 1);
            }
        }
    }
}
