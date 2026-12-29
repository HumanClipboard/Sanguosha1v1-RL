use super::*;
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Hit {
    pub from: usize,
    pub to: usize,
    pub n: i32,
    pub nature: u8,
    pub black: bool,
    pub slash: bool,
    pub chain: bool,
    pub judged: bool,
}
impl Hit {
    fn new(from: usize, to: usize, n: i32, nature: u8) -> Self {
        Self {
            from,
            to,
            n,
            nature,
            black: false,
            slash: false,
            chain: false,
            judged: false,
        }
    }
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Effect {
    Finish(Id),
    FinishBy(usize, Id),
    Use(Action),
    Rescue(usize, usize, u8),
    Null(Id, usize, usize, u8, bool),
    Move(usize, usize, bool, u8),
    Give,
    Answer(usize, usize, Id, bool),
    Reveal(usize),
    Burn(usize, Id),
    Choose(usize),
    Clear,
    Attack(Hit),
    Dodge(Hit),
    Axe(Hit),
    Ice(Hit),
    Horse(Hit),
    Hurt(Hit),
    Save(usize, usize, u8),
    Spear(usize, Option<Id>, Option<Id>),
    Cost(Hit),
}
use Effect::*;
impl Game {
    fn push(&mut self, e: Effect) {
        self.stack.push(Resolve(e))
    }
    pub fn distance(&self, a: usize) -> u8 {
        1 + u8::from(self.p[1 - a].slot(3).is_some() && self.p[a].slot(2).is_none())
    }
    fn range(&self, a: usize) -> bool {
        self.distance(a) <= self.p[a].slot(0).map_or(1, |i| card(i).range)
    }
    fn can_hit(&self, a: usize) -> bool {
        self.range(a)
            && (self.phase.slashes < 1 + u32::from(self.camp == Some(a)) || self.p[a].has(Zhuge))
    }
    pub(super) fn play_options(&mut self) {
        let a = self.turn;
        let b = 1 - a;
        self.offer(Pass, None, a);
        let p = &self.p[a];
        let q = &self.p[b];
        let mut actions = vec![];
        for i in p.usable() {
            let c = card(i);
            let mut add = |verb, t, mode| {
                actions.push(Action {
                    verb,
                    id: Some(i),
                    target: t,
                    mode,
                    skill: None,
                })
            };
            if p.has(Muniu) && !self.phase.stored && p.stash.len() < 5 && p.hand.contains(&i) {
                add(Store, a, 0)
            }
            if p.state.blocked == Some(i) {
                if c.kind == Tiesuo && p.hand.contains(&i) {
                    add(Recast, a, 0);
                }
                continue;
            }
            let has = |who: &Player| who.judge.iter().any(|&j| card(j).kind == c.kind);
            match c.kind {
                Sha | FireSha | ThunderSha if self.can_hit(a) => add(Play, b, 0),
                Tao if p.hp < p.max => add(Play, a, 0),
                Jiu if !self.phase.wine => add(Play, a, 0),
                Wuzhong | Wugu | Taoyuan => add(Play, a, 0),
                Wanjian | Nanman | Juedou => add(Play, b, 0),
                Jiedao if q.slot(0).is_some() && self.range(b) => add(Play, b, 0),
                Shunshou | Guohe
                    if (c.kind == Guohe || self.distance(a) == 1)
                        && !(q.hand.is_empty() && q.equip.is_empty() && q.judge.is_empty()) =>
                {
                    add(Play, b, 0)
                }
                Shandian if !has(p) => add(Play, a, 0),
                Lebu | Bingliang if !has(q) && (c.kind == Lebu || self.distance(a) == 1) => {
                    add(Play, b, 0)
                }
                Huogong => {
                    if !q.hand.is_empty() {
                        add(Play, b, 0)
                    }
                    if p.hand.len() > usize::from(p.hand.contains(&i)) {
                        add(Play, a, 0)
                    }
                }
                Tiesuo => {
                    if p.hand.contains(&i) {
                        add(Recast, a, 0)
                    }
                    add(Play, a, 0);
                    add(Play, b, 0);
                    add(Play, a, 1)
                }
                _ if c.slot != 9 => add(Play, a, 0),
                _ => (),
            }
        }
        if p.has(Zhangba) && self.can_hit(a) && p.playable().count() >= 2 {
            actions.push(Action::new(Activate, None, b))
        }
        self.legal.extend(actions);
        self.add_skill_actions()
    }
    pub(super) fn trick(&mut self, i: Id, t: usize) {
        self.push(Null(i, t, self.turn, 0, false))
    }
    fn hold(&mut self, a: usize, i: Id) {
        self.remove(a, i);
        self.table.push(i);
        if a == self.turn {
            self.push(Finish(i))
        } else {
            self.push(FinishBy(a, i))
        }
    }
    fn response_card(&mut self, a: usize, i: Id, target: Option<usize>) {
        self.hold(a, i);
        self.played(a, i, target)
    }
    pub(super) fn play(&mut self, x: Action) {
        let a = self.turn;
        if x.verb == Activate {
            self.push(Spear(a, None, None));
            return;
        }
        let i = x.id.unwrap();
        if x.verb == Store {
            self.forget_hand(a);
            self.remove(a, i);
            self.p[a].stash.push(i);
            self.phase.stored = true;
            if self.p[1 - a].slot(4).is_none() {
                self.push(Give)
            }
            return;
        }
        if x.verb == Recast {
            self.drop_card(a, i);
            self.draw(a, 1);
            return;
        }
        self.remove(a, i);
        self.table.push(i);
        self.push(Use(x));
        self.played(a, i, Some(x.target));
    }
    fn use_card(&mut self, x: Action) {
        let a = self.turn;
        let b = 1 - a;
        let t = x.target;
        let i = x.id.unwrap();
        let c = card(i);
        if c.slot != 9 {
            self.table.retain(|&j| j != i);
            if let Some(old) = self.p[a].slot(c.slot) {
                self.drop_card(a, old)
            }
            self.p[a].equip.push(i);
            return;
        }
        if matches!(c.kind, Lebu | Shandian | Bingliang) {
            self.table.retain(|&j| j != i);
            self.p[t].judge.push(i);
            return;
        }
        self.push(Finish(i));
        match c.kind {
            Sha | FireSha | ThunderSha => {
                self.phase.slashes += 1;
                self.slash(a, c.kind, !c.red())
            }
            Tao => self.heal(a),
            Jiu => {
                self.phase.wine = true;
                self.phase.drank = true
            }
            Wugu | Taoyuan => {
                if c.kind == Wugu {
                    self.harvest = self.take(2);
                    self.push(Clear)
                }
                self.trick(i, b);
                self.trick(i, a)
            }
            Tiesuo if x.mode == 1 => {
                self.trick(i, b);
                self.trick(i, a)
            }
            _ => self.trick(i, t),
        }
    }
    fn slash(&mut self, a: usize, k: Kind, black: bool) {
        let mut h = Hit::new(
            a,
            1 - a,
            1,
            match k {
                FireSha => 1,
                ThunderSha => 2,
                _ => 0,
            },
        );
        h.slash = true;
        h.black = black;
        if a == self.turn && self.phase.drank {
            self.phase.drank = false;
            h.n += 1
        }
        self.push(Attack(h))
    }
    fn ignored(&self, h: Hit) -> bool {
        h.slash && self.p[h.from].has(Qinggang)
    }
    fn response(&mut self, a: usize, test: impl Fn(Id) -> bool) {
        self.actor = a;
        self.offer(Pass, None, a);
        self.legal.extend(
            self.p[a]
                .playable()
                .filter(|&i| test(i))
                .map(|i| Action::new(Respond, Some(i), a)),
        )
    }
    fn picks(&mut self, a: usize, t: usize, ids: Vec<Id>) {
        self.actor = a;
        for i in ids {
            self.offer(Pick, Some(i), t)
        }
    }
    fn yes(&mut self, a: usize) {
        self.actor = a;
        self.offer(Pass, None, a);
        self.offer(Activate, None, a)
    }
    // Only the equipped weapon itself is excluded. A different card with
    // the same face is valid payment, including a copy in hand.
    fn axe_payments(&self, who: usize) -> impl Iterator<Item = Id> + '_ {
        let p = &self.p[who];
        let weapon = p.slot(0);
        p.hand.iter().chain(&p.equip).copied()
            .filter(move |&i| Some(i) != weapon && !self.selected.contains(&i))
    }
    pub(super) fn effect_options(&mut self, e: Effect) {
        let a = self.turn;
        let b = 1 - a;
        match e {
            Null(_, _, who, ..) => self.response(who, |i| card(i).kind == Wuxie),
            Give => {
                self.offer(Pass, None, a);
                self.offer(Transfer, None, b)
            }
            Move(w, t, _, n) => {
                let mut ids = self.p[t].equip.clone();
                if n == 0 {
                    ids.extend(&self.p[t].judge)
                }
                self.picks(w, t, ids);
                if !self.p[t].hand.is_empty() {
                    self.offer(Hidden, None, t)
                }
            }
            Choose(t) => self.picks(t, t, self.harvest.clone()),
            Reveal(t) => self.picks(t, t, self.p[t].hand.clone()),
            Burn(_, i) => {
                self.offer(Pass, None, a);
                self.picks(
                    a,
                    a,
                    self.p[a]
                        .hand
                        .iter()
                        .copied()
                        .filter(|&j| card(j).suit == card(i).suit)
                        .collect(),
                )
            }
            Answer(w, _, i, judged) => {
                let need = card(i).kind != Wanjian;
                self.response(w, |j| {
                    if need {
                        card(j).slash()
                    } else {
                        card(j).kind == Shan
                    }
                });
                if need && self.p[w].has(Zhangba) && self.p[w].playable().count() >= 2 {
                    self.offer(Activate, None, 1 - w)
                }
                if !need && !judged && self.p[w].has(Bagua) {
                    self.offer(Activate, None, w)
                }
            }
            Spear(w, _, first) => self.picks(
                w,
                w,
                self.p[w].playable().filter(|&i| Some(i) != first).collect(),
            ),
            Attack(h) if h.nature == 0 && self.p[h.from].has(Zhuque) => self.yes(h.from),
            Dodge(h) => {
                self.response(h.to, |i| card(i).kind == Shan);
                if !h.judged && !self.ignored(h) && self.p[h.to].has(Bagua) {
                    self.offer(Activate, None, h.to)
                }
            }
            Axe(h) => {
                let p = &self.p[h.from];
                if p.has(Guanshi) && self.axe_payments(h.from).nth(1).is_some() {
                    self.yes(h.from)
                } else if p.has(Qinglong) {
                    self.response(h.from, |i| card(i).slash())
                }
            }
            Cost(h) => {
                let ids = self.axe_payments(h.from).collect();
                self.picks(h.from, h.from, ids)
            }
            Ice(h)
                if self.p[h.from].has(Hanbing)
                    && !(self.p[h.to].hand.is_empty() && self.p[h.to].equip.is_empty()) =>
            {
                self.yes(h.from)
            }
            Horse(h) if self.p[h.from].has(Qilin) => {
                self.offer(Pass, None, h.from);
                self.picks(
                    h.from,
                    h.to,
                    self.p[h.to]
                        .equip
                        .iter()
                        .copied()
                        .filter(|&i| matches!(card(i).slot, 2 | 3))
                        .collect(),
                )
            }
            Save(t, w, _) => self.response(w, |i| {
                card(i).kind == Tao || (w == t && card(i).kind == Jiu)
            }),
            _ => (),
        }
        if self.legal.len() == 1 && self.legal[0].verb == Pass {
            self.legal.clear()
        }
        if self.legal.is_empty() {
            self.resolve(e, Action::new(Pass, None, a))
        }
    }
    fn judge_card(&mut self, who: usize) -> Option<Id> {
        let i = self.take(1).pop()?;
        self.trash.push(i);
        self.emit("judge", who, who, Some(i), 0);
        Some(i)
    }
    fn effect(&mut self, i: Id, t: usize, cancel: bool) {
        let a = self.turn;
        let b = 1 - a;
        let k = card(i).kind;
        if matches!(k, Lebu | Bingliang | Shandian) {
            self.table.retain(|&j| j != i);
            if !cancel {
                let Some(j) = self.judge_card(t) else {
                    self.table.push(i);
                    return;
                };
                let c = card(j);
                match k {
                    Lebu => self.phase.skip_play = c.suit != 2,
                    Bingliang => self.phase.skip_draw = c.suit != 1,
                    Shandian if c.suit == 0 && (2..=9).contains(&c.rank) => {
                        self.trash.push(i);
                        self.push(Hurt(Hit::new(2, t, 3, 2)));
                        return;
                    }
                    _ => (),
                }
            }
            if k == Shandian && !self.p[b].judge.iter().any(|&j| card(j).kind == Shandian) {
                self.p[b].judge.push(i)
            } else {
                self.trash.push(i)
            }
            return;
        }
        if cancel {
            return;
        }
        match k {
            Wuzhong => self.draw(a, 2),
            Wugu => self.push(Choose(t)),
            Taoyuan => self.heal(t),
            Nanman | Wanjian if self.p[t].has(Tengjia) => (),
            Nanman | Wanjian | Juedou | Jiedao => self.push(Answer(t, a, i, false)),
            Guohe | Shunshou => self.push(Move(a, t, k == Shunshou, 0)),
            Huogong if !self.p[t].hand.is_empty() => self.push(Reveal(t)),
            Tiesuo => self.p[t].chained ^= true,
            _ => (),
        }
    }
    fn answer(&mut self, w: usize, i: Id, k: Kind, black: bool) {
        match card(i).kind {
            Jiedao => self.slash(w, k, black),
            Juedou => self.push(Answer(1 - w, w, i, false)),
            _ => (),
        }
    }
    pub(super) fn resolve(&mut self, e: Effect, x: Action) {
        let a = self.turn;
        let b = 1 - a;
        match e {
            Finish(i) => self.finish_card(a, i),
            FinishBy(w, i) => self.finish_card(w, i),
            Use(action) => self.use_card(action),
            Rescue(t, w, n) => {
                self.heal(t);
                if self.p[t].hp <= 0 {
                    self.push(Save(t, w, n))
                }
            }
            Null(i, t, w, n, c) => {
                if let Some(j) = x.id {
                    self.push(Null(i, t, 1 - w, 0, !c));
                    self.response_card(w, j, Some(t))
                } else if n == 0 {
                    self.push(Null(i, t, 1 - w, 1, c))
                } else {
                    self.effect(i, t, c)
                }
            }
            Give => {
                if x.verb == Transfer {
                    let i = self.p[a].slot(4).unwrap();
                    self.p[a].equip.retain(|&j| j != i);
                    self.p[b].equip.push(i);
                    self.p[a].state.copy_revealed |= self.p[a]
                        .stash
                        .iter()
                        .any(|&c| cards::copied_by(c) == Some(a));
                    self.p[b].stash = std::mem::take(&mut self.p[a].stash)
                }
            }
            Move(w, t, steal, n) => {
                if x.verb != Pass {
                    let i = x.id.unwrap_or_else(|| {
                        let j = self.random(self.p[t].hand.len());
                        self.p[t].hand[j]
                    });
                    self.emit(
                        if steal { "take" } else { "discard" },
                        t,
                        if steal { w } else { t },
                        if steal && self.p[t].hand.contains(&i) {
                            None
                        } else {
                            Some(i)
                        },
                        1,
                    );
                    if steal {
                        // Both seats see the stolen face. remove() updates the
                        // victim's known cards without forgetting unrelated ones.
                        if let Some(owner) = cards::copied_by(i) {
                            self.p[owner].state.copy_revealed = true;
                        }
                        self.public.known[w].push(i);
                    }
                    self.remove(t, i);
                    if steal {
                        self.p[w].hand.push(i)
                    } else {
                        self.trash.push(i)
                    }
                    if n > 1 {
                        self.push(Move(w, t, false, n - 1))
                    }
                }
            }
            Choose(t) => {
                if let Some(i) = x.id {
                    self.public.known[t].push(i);
                    self.harvest.retain(|&j| j != i);
                    self.emit("take", t, t, Some(i), 1);
                    self.p[t].hand.push(i)
                }
            }
            Clear => self.trash.append(&mut self.harvest),
            Reveal(t) => {
                if let Some(i) = x.id {
                    self.reveal_hand_card(t, i);
                    self.emit("reveal", t, t, Some(i), 1);
                    self.push(Burn(t, i))
                }
            }
            Burn(t, _) => {
                if let Some(i) = x.id {
                    self.emit("discard", a, a, Some(i), 1);
                    self.drop_card(a, i);
                    self.push(Hurt(Hit::new(a, t, 1, 1)))
                }
            }
            Answer(w, o, i, _) => {
                if let Some(j) = x.id {
                    if card(i).kind == Jiedao {
                        self.hold(w, j);
                        self.answer(w, i, card(j).kind, !card(j).red());
                        self.played(w, j, Some(1 - w));
                    } else {
                        self.answer(w, i, card(j).kind, !card(j).red());
                        self.response_card(w, j, None);
                    }
                } else if x.verb == Activate {
                    if card(i).kind == Wanjian {
                        if self.judge_card(w).is_some_and(|j| card(j).red()) {
                            self.emit("virtualRespond", w, w, None, Shan as i32 + 1);
                            self.played_virtual(w, Shan, None, None);
                        } else {
                            self.push(Answer(w, o, i, true))
                        }
                    } else {
                        self.push(Spear(w, Some(i), None))
                    }
                } else if card(i).kind == Jiedao {
                    if let Some(j) = self.p[w].slot(0) {
                        self.public.known[o].push(j);
                        self.emit("take", w, o, Some(j), 1);
                        self.remove(w, j);
                        self.p[o].hand.push(j)
                    }
                } else {
                    self.push(Hurt(Hit::new(o, w, 1, 0)))
                }
            }
            Spear(w, reason, first) => {
                let i = x.id.unwrap();
                if let Some(j) = first {
                    let used = reason.is_none_or(|j| card(j).kind == Jiedao);
                    let mode = if used { 1 } else { 2 };
                    self.emit("material", w, 1 - w, Some(j), mode);
                    self.emit("material", w, 1 - w, Some(i), mode);
                    let event = if used { "virtualPlay" } else { "virtualRespond" };
                    self.emit(event, w, 1 - w, None, Sha as i32 + 1);
                    self.hold(w, j);
                    self.hold(w, i);
                    let black = !card(i).red() && !card(j).red();
                    if let Some(r) = reason {
                        self.answer(w, r, Sha, black)
                    } else {
                        self.phase.slashes += 1;
                        self.slash(w, Sha, black);
                    }
                    self.played_virtual(w, Sha, Some(i), used.then_some(1 - w));
                } else {
                    self.push(Spear(w, reason, Some(i)))
                }
            }
            Attack(mut h) => {
                if x.verb == Activate {
                    h.nature = 1
                }
                if self.ignored(h)
                    || !((self.p[h.to].has(Tengjia) && h.nature == 0)
                        || (self.p[h.to].has(Renwang) && h.black))
                {
                    self.push(Dodge(h))
                }
            }
            Dodge(mut h) => {
                if let Some(i) = x.id {
                    self.push(Axe(h));
                    self.response_card(h.to, i, Some(h.to))
                } else if x.verb == Activate {
                    if self.judge_card(h.to).is_some_and(|j| card(j).red()) {
                        self.push(Axe(h));
                        self.emit("virtualRespond", h.to, h.to, None, Shan as i32 + 1);
                        self.played_virtual(h.to, Shan, None, Some(h.to))
                    } else {
                        h.judged = true;
                        self.push(Dodge(h))
                    }
                } else {
                    self.push(Ice(h))
                }
            }
            Axe(h) => {
                if x.verb == Activate {
                    self.push(Cost(h))
                } else if let Some(i) = x.id {
                    self.hold(h.from, i);
                    self.slash(h.from, card(i).kind, !card(i).red());
                    self.played(h.from, i, Some(h.to))
                }
            }
            Cost(h) => {
                // Empty prompts auto-resolve as Pass. Never apply a hit or
                // commit a partial payment if a pending cost becomes invalid.
                let Some(i) = x.id else {
                    self.selected.clear();
                    return;
                };
                self.selected.push(i);
                if self.selected.len() == 2 {
                    self.commit(h.from);
                    self.push(Ice(h))
                } else {
                    self.push(Cost(h))
                }
            }
            Ice(h) => {
                if x.verb == Activate {
                    self.push(Move(h.from, h.to, false, 2))
                } else {
                    self.push(Horse(h))
                }
            }
            Horse(h) => {
                if let Some(i) = x.id {
                    self.emit("discard", h.to, h.to, Some(i), 1);
                    self.drop_card(h.to, i)
                }
                self.push(Hurt(h))
            }
            Hurt(mut h) => {
                let t = h.to;
                self.modify_damage(&mut h);
                if h.slash && self.p[h.from].has(Guding) && self.p[t].hand.is_empty() {
                    h.n += 1
                }
                if !self.ignored(h) {
                    if self.p[t].has(Tengjia) && h.nature == 1 {
                        h.n += 1
                    }
                    if self.p[t].has(Baiyin) {
                        h.n = 1
                    }
                }
                self.receiving_damage(&mut h);
                if h.n <= 0 {
                    return;
                }
                self.p[t].hp -= h.n;
                self.emit(
                    match h.nature {
                        1 => "fire",
                        2 => "thunder",
                        _ => "damage",
                    },
                    h.from,
                    t,
                    None,
                    h.n,
                );
                if h.nature != 0 && self.p[t].chained {
                    self.p[t].chained = false;
                    if !h.chain && self.p[1 - t].chained {
                        self.push(Hurt(Hit {
                            to: 1 - t,
                            chain: true,
                            slash: false,
                            ..h
                        }))
                    }
                }
                if self.p[t].hp <= 0 {
                    self.push(Save(t, a, 0))
                }
            }
            Save(t, w, n) => {
                if let Some(i) = x.id {
                    self.push(Rescue(t, w, n));
                    self.response_card(w, i, Some(t))
                } else if n == 0 {
                    self.push(Save(t, 1 - w, 1))
                } else {
                    self.forget_hand(t);
                    let p = &mut self.p[t];
                    p.state.exempt.clear();
                    for zone in [&mut p.hand, &mut p.equip, &mut p.judge, &mut p.stash] {
                        self.trash.append(zone)
                    }
                    self.result = Some(ResultCode::Win(1 - t))
                }
            }
        }
    }
}
