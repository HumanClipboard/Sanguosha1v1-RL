//! Skill triggers share the engine stack. A choice can interrupt an effect
//! without advancing play, and can be resumed from a serialized game.
pub mod request;
mod standard;
mod wuluxun;
mod wuzhugeliang;

use super::{card, Action, Frame, Game, Id, Player, ResultCode, Verb};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Skill {
    Yinghun,
    Poxi,
    Jieying,
    Jincui,
    Qingshi,
    Zhizhe,
    Xiongmu,
    Zhangcai,
    Ruxian,
    Zhiheng,
    Yingzi,
}
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    // Per-game and per-turn flags. All private cards stay in the engine.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub used_this_turn: Vec<Skill>,
    pub copied: bool,
    // Legacy physical exposure for replay digests only. Search must use the
    // observer's public evidence, never this flag or the opponent's copy_face.
    pub copy_revealed: bool,
    // Private creation memory and the explicit public return are different.
    // A generic discard/reveal does not announce that it was the copy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copy_face: Option<Id>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reclaimed: Option<Id>,
    pub blocked: Option<Id>,
    pub qingshi_names: u64,
    pub qingshi_off: bool,
    pub boost: Option<(Id, usize)>,
    pub expanded: bool,
    pub spent: bool,
    pub struck: bool,
    pub exempt: Vec<Id>,
    // Only exemptions whose origin in the discard pile was visible.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shown_exempt: Vec<Id>,
    // While arranging, these cards are physically outside the deck.
    pub viewed: Vec<Id>,
    pub top: Vec<Id>,
    pub bottom: Vec<Id>,
    // After arranging these are memories, not additional cards.
    pub known_top: Vec<Id>,
    pub known_bottom: Vec<Id>,
    // Faces in the other hand deduced from this player's private deck order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tracked_draws: Vec<Id>,
}
impl State {
    pub fn empty(&self) -> bool {
        self == &Self::default()
    }
    fn reset_turn(&mut self) {
        self.used_this_turn.clear();
        self.blocked = None;
        self.qingshi_names = 0;
        self.qingshi_off = false;
        self.boost = None;
        self.struck = false;
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Step {
    Jincui,
    Arrange,
    Qingshi(Option<Id>, u8, usize),
    Zhizhe,
    Xiongmu(usize),
    Exchange(usize),
    Zhangcai(usize, usize),
    SelectCards { skill: Skill, seat: usize, minimum: usize },
    ExtraDraw { skill: Skill, base: usize, bonus: usize, next: usize },
}
use Frame::SkillStep;
use Step::*;

impl Skill {
    pub fn preparation(self, owner: &Player) -> Option<Frame> {
        match self {
            Self::Yinghun if owner.hp < owner.max => Some(Frame::Yinghun),
            Self::Jincui => Some(SkillStep(Jincui)),
            _ => None,
        }
    }

    /// Public flags only, never a test for concealed cards or a private option.
    pub fn flags(self, g: &Game, seat: usize) -> [i32; 3] {
        let s = &g.p[seat].state;
        match self {
            Self::Poxi => [
                (seat == g.turn && g.phase.poxi_used) as i32,
                (seat == g.turn && g.phase.poxi_penalty) as i32,
                0,
            ],
            Self::Jieying => [
                (g.camp == Some(seat)) as i32,
                (g.camp == Some(1 - seat)) as i32,
                0,
            ],
            Self::Qingshi => [s.qingshi_off as i32, s.qingshi_names.count_ones() as i32, 0],
            Self::Zhizhe => [s.copied as i32, s.blocked.is_some() as i32, 0],
            Self::Xiongmu => [s.struck as i32, s.exempt.len() as i32, 0],
            Self::Ruxian => [s.spent as i32, s.expanded as i32, 0],
            _ => [s.used_this_turn.contains(&self) as i32, 0, 0],
        }
    }
}

pub const EXEMPT_RANK: u8 = 8;

impl Game {
    /// The rank and count of reserved hand slots that can be proved from
    /// public marks after accounting for all already known matching faces.
    /// Never inspect which concealed cards carry the marks.
    pub fn hand_reserve(&self, owner: usize) -> (u8, usize) {
        let seen = self.known_hand(owner).filter(|&&i| card(i).rank == EXEMPT_RANK).count();
        let count = self.p[owner].state.exempt.len().saturating_sub(seen);
        if count == 0 { (0, 0) } else { (EXEMPT_RANK, count) }
    }

    pub(super) fn game_start_skills(&mut self) {
        for seat in 0..2 {
            if self.p[seat].has_skill(Skill::Jincui) {
                self.draw(seat, 7usize.saturating_sub(self.p[seat].hand.len()));
            }
        }
    }

    pub(super) fn turn_start_skills(&mut self) {
        let a = self.turn;
        for p in &mut self.p {
            p.state.reset_turn();
        }
        self.p[a].state.expanded = false;
        for skill in &self.p[a].skills {
            if let Some(frame) = skill.preparation(&self.p[a]) {
                self.stack.push(frame);
            }
        }
        // In this duel a round starts at seat zero. Both players get the
        // round trigger, in seat order and before the preparation phase.
        if a == 0 {
            for seat in [1, 0] {
                self.p[seat].state.exempt.clear();
                self.p[seat].state.shown_exempt.clear();
                if self.p[seat].has_skill(Skill::Xiongmu) {
                    self.stack.push(SkillStep(Xiongmu(seat)));
                }
            }
        }
    }

    fn offer_skill(&mut self, skill: Skill, target: usize) {
        let mut action = Action::new(Verb::Invoke, None, target);
        action.skill = Some(skill);
        self.legal.push(action);
    }

    fn announce(&mut self, skill: Skill, from: usize, to: usize, n: i32) {
        self.public.record((crate::SKILL_TAG_BASE + skill.id(), from, to, None, n), false, false);
        if let Some(log) = self.journal.as_mut() {
            log.push(crate::Visual(skill.event_name(), from, to, None, n));
        }
    }

    pub(super) fn draw_phase(&mut self, a: usize, n: usize) {
        self.draw_phase_from(a, n, 0);
    }

    // Resolve modifiers in roster order, then draw exactly once. Ordinary
    // draw effects never enter this chain.
    fn draw_phase_from(&mut self, a: usize, n: usize, start: usize) {
        for (i, &skill) in self.p[a].skills.iter().enumerate().skip(start) {
            if let Some(bonus) = skill.optional_draw() {
                self.stack.push(SkillStep(ExtraDraw { skill, base: n, bonus, next: i + 1 }));
                return;
            }
        }
        self.draw(a, n);
    }

    pub(super) fn add_skill_actions(&mut self) {
        let a = self.turn;
        for i in 0..self.p[a].skills.len() {
            let skill = self.p[a].skills[i];
            if let Some(target) = skill.play_target(self, a) {
                self.offer_skill(skill, target);
            }
        }
        if self.can_inspect(a) {
            self.offer(Verb::Inspect, None, 1 - a)
        }
        if self.p[a].has_skill(Skill::Zhizhe)
            && !self.p[a].state.copied
            && !self.p[a].hand.is_empty()
        {
            self.offer(Verb::CopyCard, None, a)
        }
        if self.p[a].has_skill(Skill::Ruxian) && !self.p[a].state.spent {
            self.offer(Verb::Expand, None, a)
        }
    }

    pub(super) fn activate_skill(&mut self, x: Action) -> bool {
        let a = self.turn;
        match x.verb {
            Verb::Invoke => x.skill.unwrap().activate(self, a),
            Verb::Inspect => {
                self.phase.poxi_used = true;
                self.emit("poxi", a, 1 - a, None, 0);
                self.p[a].state.tracked_draws.clear();
                self.public.known[1 - a] = self.p[1 - a].hand.clone();
                self.p[1 - a].state.copy_revealed |= self.p[1 - a]
                    .hand
                    .iter()
                    .any(|&i| super::cards::copied_by(i) == Some(1 - a));
                self.stack.push(Frame::Poxi);
            }
            Verb::CopyCard => self.stack.push(SkillStep(Zhizhe)),
            Verb::Expand => {
                self.p[a].state.spent = true;
                self.p[a].state.expanded = true;
                self.emit("ruxian", a, a, None, 1);
            }
            _ => return false,
        }
        true
    }

    // All physical uses and responses arrive after their cards leave the hand,
    // before resolving the effect. Only a use has a target. Virtual cards do
    // not inherit the rank of a cost or of a judgment card.
    pub(crate) fn played(&mut self, seat: usize, id: Id, target: Option<usize>) {
        let c = card(id);
        if let Some(t) = target {
            self.on_use(seat, Some(id), c.kind, t);
        }
        self.on_card(seat, Some(c.rank));
    }

    pub(crate) fn played_virtual(
        &mut self,
        seat: usize,
        kind: super::Kind,
        source: Option<Id>,
        target: Option<usize>,
    ) {
        if let Some(t) = target {
            self.on_use(seat, source, kind, t);
        }
        self.on_card(seat, None);
    }

    // One decision per card, with a single commit after the last pick.
    fn hand_equip_options(&mut self, a: usize, minimum: usize) {
        self.actor = a;
        if self.selected.len() >= minimum {
            self.offer(Verb::Confirm, None, a);
        }
        for &i in self.p[a].hand.iter().chain(&self.p[a].equip) {
            if !self.selected.contains(&i) {
                self.legal.push(Action::new(Verb::Pick, Some(i), a));
            }
        }
    }

    pub(super) fn skill_options(&mut self, step: Step) {
        let a = self.turn;
        match step {
            Jincui => self.jincui(a),
            Arrange => self.arrange_options(a),
            Qingshi(_, name, target) => self.qingshi_options(a, name, target),
            Zhizhe => {
                for &i in &self.p[a].hand {
                    self.legal.push(Action::new(Verb::Pick, Some(i), a))
                }
            }
            Xiongmu(w) => {
                self.actor = w;
                self.offer(Verb::Pass, None, w);
                self.offer(Verb::Exchange, None, w);
            }
            Exchange(w) => self.hand_equip_options(w, 0),
            SelectCards { seat, minimum, .. } => self.hand_equip_options(seat, minimum),
            ExtraDraw { skill, .. } => {
                self.offer(Verb::Pass, None, a);
                self.offer_skill(skill, a);
            }
            Zhangcai(w, _) => {
                self.actor = w;
                self.offer(Verb::Pass, None, w);
                self.offer(Verb::Enrich, None, w);
            }
        }
    }

    pub(super) fn apply_skill(&mut self, step: Step, x: Action) {
        let a = self.actor;
        match step {
            Arrange => self.arrange(a, x),
            Qingshi(i, name, target) => self.qingshi(a, i, name, target, x),
            Zhizhe => self.zhizhe(a, x.id.unwrap()),
            Xiongmu(w) if x.verb == Verb::Exchange => {
                self.emit("xiongmu", w, w, None, 0);
                self.draw(
                    w,
                    (self.p[w].max as usize).saturating_sub(self.p[w].hand.len()),
                );
                self.stack.push(SkillStep(Exchange(w)));
            }
            Exchange(w) => self.exchange(w, x),
            SelectCards { skill, .. } => {
                if let Some(i) = x.id {
                    self.selected.push(i);
                    self.stack.push(SkillStep(step));
                } else {
                    skill.commit_selection(self, a);
                }
            }
            ExtraDraw { skill, base, bonus, next } => {
                let extra = if x.verb == Verb::Invoke {
                    self.announce(skill, a, a, bonus as i32);
                    bonus
                } else {
                    0
                };
                self.draw_phase_from(a, base + extra, next);
            }
            Zhangcai(w, n) if x.verb == Verb::Enrich => {
                self.emit("zhangcai", w, w, None, n as i32);
                self.draw(w, n)
            }
            _ => (),
        }
    }

    /// Only for the viewer's own hand and Wooden Ox. Never attach these
    /// flags to a public card merely because the viewer is the acting seat.
    pub fn private_marks(&self, seat: usize, i: Id) -> [i32; 4] {
        let s = &self.p[seat].state;
        [
            (super::cards::copied_by(i) == Some(seat)) as i32,
            (s.blocked == Some(i)) as i32,
            s.exempt.contains(&i) as i32,
            s.name_used(i) as i32,
        ]
    }

    pub fn counted_hand(&self, seat: usize) -> usize {
        let p = &self.p[seat];
        p.hand.len().saturating_sub(p.state.exempt.len())
    }

    pub fn hand_limit(&self, seat: usize) -> usize {
        let penalty = self.turn == seat && self.phase.poxi_penalty;
        (self.p[seat].hp + i32::from(self.camp == Some(seat)) - i32::from(penalty)).max(0) as usize
    }

    pub fn can_inspect(&self, seat: usize) -> bool {
        self.turn == seat
            && !self.phase.poxi_used
            && !self.phase.skip_play
            && self.p[seat].skills.contains(&Skill::Poxi)
            && !self.p[1 - seat].hand.is_empty()
    }

    pub(super) fn poxi_options(&mut self) {
        let a = self.turn;
        self.offer(Verb::Pass, None, a);
        // Don't enumerate the Cartesian product. Each pick points to one visible row.
        let suits = self
            .p
            .iter()
            .flat_map(|p| &p.hand)
            .fold(0u8, |s, &i| s | (1 << card(i).suit));
        if suits != 0b1111 {
            return;
        }
        for owner in [a, 1 - a] {
            for &i in &self.p[owner].hand {
                if !self.selected.iter().any(|&j| card(j).suit == card(i).suit) {
                    self.legal.push(Action::new(Verb::Pick, Some(i), owner));
                }
            }
        }
    }

    pub(super) fn poxi_pick(&mut self, x: Action) {
        let Some(i) = x.id else {
            self.selected.clear();
            return;
        };
        self.selected.push(i);
        if self.selected.len() < 4 {
            self.stack.push(Frame::Poxi);
            return;
        }
        let a = self.turn;
        let mut own = 0;
        for i in std::mem::take(&mut self.selected) {
            let owner = if self.p[a].hand.contains(&i) {
                own += 1;
                a
            } else {
                1 - a
            };
            self.emit("discard", owner, owner, Some(i), 1);
            self.drop_card(owner, i);
        }
        match own {
            0 => {
                let p = &mut self.p[a];
                p.max -= 1;
                p.hp = p.hp.min(p.max);
                if p.max == 0 {
                    self.result = Some(ResultCode::Win(1 - a));
                }
                self.emit("loseMax", a, a, None, 1);
            }
            1 => {
                self.phase.poxi_penalty = true;
                self.phase.skip_play = true;
                self.emit("endPlay", a, a, None, 1);
            }
            3 => self.heal(a),
            4 => self.draw(a, 4),
            _ => (),
        }
    }

    pub(super) fn raid(&mut self, from: usize, to: usize) {
        self.camp = None;
        self.p[from].state.exempt.clear();
        let hand = std::mem::take(&mut self.p[from].hand);
        self.emit("raid", from, to, None, hand.len() as i32);
        self.forget_hand(from);
        // The former owner remembers every card they just handed over.
        self.p[from].state.copy_revealed |= hand
            .iter()
            .any(|&i| super::cards::copied_by(i) == Some(from));
        self.public.known[to].extend(&hand);
        self.p[to].hand.extend(hand);
    }
}
