use super::{State, Step};
use crate::{card, cards, Action, Frame, Game, Id, Kind, Skill, Verb};

impl State {
    pub(crate) fn drew_top(&mut self, left: usize) {
        if !self.known_top.is_empty() {
            self.known_top.remove(0);
        }
        self.known_bottom.truncate(left);
    }

    pub fn name_used(&self, i: Id) -> bool {
        self.qingshi_names & (1 << name(card(i).kind)) != 0
    }
}

fn name(k: Kind) -> u8 {
    k.base() as u8
}

impl Game {
    pub(crate) fn forget_deck(&mut self) {
        for p in &mut self.p {
            p.state.known_top.clear();
            p.state.known_bottom.clear();
        }
    }

    pub(super) fn jincui(&mut self, a: usize) {
        let n = self.deck.iter().filter(|&&i| card(i).rank == 7).count() as i32;
        let hp = n.clamp(1, self.p[a].max);
        self.p[a].hp = hp;
        self.emit("jincui", a, a, None, hp);
        let viewed = self.take(hp as usize);
        if viewed.is_empty() {
            return;
        }
        self.p[a].state.viewed = viewed;
        self.stack.push(Frame::SkillStep(Step::Arrange));
    }

    pub(super) fn arrange_options(&mut self, a: usize) {
        for &i in &self.p[a].state.viewed {
            for v in [Verb::Top, Verb::Bottom] {
                self.legal.push(Action::new(v, Some(i), a))
            }
        }
    }

    pub(super) fn arrange(&mut self, a: usize, x: Action) {
        let i = x.id.unwrap();
        let s = &mut self.p[a].state;
        s.viewed.retain(|&j| j != i);
        if x.verb == Verb::Top {
            s.top.push(i);
        } else {
            s.bottom.push(i);
        }
        if !s.viewed.is_empty() {
            self.stack.push(Frame::SkillStep(Step::Arrange));
            return;
        }
        // Deck.pop() draws the next card. Pick nearest each end first.
        self.deck.extend(s.top.iter().rev());
        self.deck.splice(..0, s.bottom.iter().copied());
        s.known_top.splice(..0, s.top.drain(..));
        s.known_bottom.splice(..0, s.bottom.drain(..));
        // The opponent was not told which end was changed.
        let other = &mut self.p[1 - a].state;
        other.known_top.clear();
        other.known_bottom.clear();
    }

    pub(super) fn zhizhe(&mut self, a: usize, original: Id) {
        let copy = cards::duplicate(original, a);
        self.p[a].state.copied = true;
        self.p[a].state.copy_face = Some(copy);
        self.p[a].hand.push(copy);
        self.emit("zhizhe", a, a, None, 1);
    }

    pub(crate) fn finish_card(&mut self, a: usize, i: Id) {
        self.table.retain(|&j| j != i);
        if self.p[a].state.boost.is_some_and(|(source, _)| source == i) {
            self.p[a].state.boost = None;
        }
        // Only a use/response finishing in the discard pile returns a copy.
        // Losing it as payment, storing it or equipping it follows normal rules.
        if cards::copied_by(i) == Some(a) {
            self.p[a].state.blocked = Some(i);
            self.p[a].state.reclaimed = Some(i);
            self.p[a].hand.push(i);
            self.public.known[a].push(i);
            self.emit("reclaim", a, a, Some(i), 1);
        } else {
            self.trash.push(i)
        }
    }

    pub(super) fn on_use(&mut self, a: usize, i: Option<Id>, kind: Kind, target: usize) {
        let p = &self.p[a];
        if !p.has_skill(Skill::Qingshi)
            || a != self.turn
            || p.state.qingshi_off
            || !self.stack.iter().any(|f| matches!(f, Frame::PlayPhase))
        {
            return;
        }
        let key = name(kind);
        if p.state.qingshi_names & (1 << key) == 0
            && p.hand.iter().any(|&j| name(card(j).kind) == key)
        {
            self.stack
                .push(Frame::SkillStep(Step::Qingshi(i, key, target)));
        }
    }

    pub(super) fn qingshi_options(&mut self, a: usize, key: u8, target: usize) {
        self.offer(Verb::Pass, None, a);
        // In a duel the directly damaging cards have exactly one target.
        if [
            Kind::Sha,
            Kind::Juedou,
            Kind::Nanman,
            Kind::Wanjian,
            Kind::Huogong,
        ]
        .iter()
        .any(|&k| k as u8 == key)
        {
            self.offer(Verb::Amplify, None, target);
        }
        self.offer(Verb::Gift, None, 1 - a);
        self.offer(Verb::Refill, None, a);
    }

    pub(super) fn qingshi(&mut self, a: usize, i: Option<Id>, key: u8, target: usize, x: Action) {
        if x.verb == Verb::Pass {
            return;
        }
        self.p[a].state.qingshi_names |= 1 << key;
        let option = match x.verb {
            Verb::Amplify => 1,
            Verb::Gift => 2,
            Verb::Refill => 3,
            _ => unreachable!(),
        };
        self.emit("qingshi", a, x.target, None, option);
        match x.verb {
            Verb::Amplify => self.p[a].state.boost = i.map(|id| (id, target)),
            Verb::Gift => self.draw(1 - a, 1),
            Verb::Refill => {
                self.p[a].state.qingshi_off = true;
                self.draw(a, 3)
            }
            _ => unreachable!(),
        }
    }

    pub(crate) fn modify_damage(&self, h: &mut crate::Hit) {
        if !h.chain && h.from < 2 {
            if let Some((i, t)) = self.p[h.from].state.boost {
                if self.table.last() == Some(&i) && t == h.to {
                    h.n += 1;
                }
            }
        }
    }
}
