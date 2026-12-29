pub mod cards;
mod effects;
pub mod heroes;
mod search;
pub mod skills;
pub use effects::{Effect, Hit};
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PhaseState {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub poxi_used: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub poxi_penalty: bool,
    pub slashes: u32,
    pub drank: bool,
    pub wine: bool,
    pub stored: bool,
    pub skip_draw: bool,
    pub skip_play: bool,
    pub reshuffles: u8,
}

use cards::{
    card, Id,
    Kind::{self, *},
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResultCode {
    Win(usize),
    Draw,
    Cutoff,
}
pub use skills::Skill;
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum General {
    #[default]
    Blank = 1,
    SunJian = 2,
    ShenGanNing = 3,
    WuZhugeLiang = 4,
    WuLuXun = 5,
    SunQuan = 6,
    Yingzi4 = 7,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Player {
    #[serde(default, skip_serializing_if = "General::is_blank")]
    pub general: General,
    pub hp: i32,
    pub max: i32,
    pub skills: Vec<Skill>,
    pub hand: Vec<Id>,
    pub equip: Vec<Id>,
    pub judge: Vec<Id>,
    pub stash: Vec<Id>,
    pub chained: bool,
    #[serde(default, skip_serializing_if = "skills::State::empty")]
    pub state: skills::State,
}
impl General {
    fn is_blank(&self) -> bool {
        *self == Self::Blank
    }
}
impl Player {
    pub fn has(&self, k: Kind) -> bool {
        self.equip.iter().any(|&i| card(i).kind == k)
    }
    pub fn slot(&self, s: u8) -> Option<Id> {
        self.equip.iter().copied().find(|&i| card(i).slot == s)
    }
    pub fn usable(&self) -> impl Iterator<Item = Id> + '_ {
        self.hand.iter().chain(&self.stash).copied()
    }
    pub fn has_skill(&self, skill: Skill) -> bool {
        self.skills.contains(&skill)
    }
    fn playable(&self) -> impl Iterator<Item = Id> + '_ {
        self.usable().filter(|&i| self.state.blocked != Some(i))
    }
    fn heal(&mut self) {
        self.hp = (self.hp + 1).min(self.max)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Verb {
    Pass,
    DrawMany,
    DiscardMany,
    Pick,
    Play,
    Respond,
    Activate,
    Hidden,
    Recast,
    Store,
    Transfer,
    Inspect,
    GiveCamp,
    Top,
    Bottom,
    Amplify,
    Gift,
    Refill,
    CopyCard,
    Exchange,
    Confirm,
    Enrich,
    Expand,
    Invoke,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Action {
    pub verb: Verb,
    pub id: Option<Id>,
    pub target: usize,
    pub mode: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill: Option<Skill>,
}
impl Action {
    fn new(verb: Verb, id: Option<Id>, target: usize) -> Self {
        Self {
            verb,
            id,
            target,
            mode: 0,
            skill: None,
        }
    }
}
use Verb::*;
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Frame {
    Start,
    Yinghun,
    Judge,
    Draw,
    PlayPhase,
    Discard,
    End,
    Resolve(Effect),
    Select(usize, bool),
    Poxi,
    Jieying,
    SkillStep(skills::Step),
}
use Frame::*;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Game {
    // Only a web step opts in. Events never enter snapshots or policy observations.
    #[serde(skip)]
    journal: Option<Vec<Visual>>,
    // Derived from public actions. Excluded from the v1 terminal digest.
    #[serde(default, skip_serializing_if = "PublicState::empty")]
    pub public: PublicState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camp: Option<usize>,
    pub p: [Player; 2],
    pub turn: usize,
    pub turns: u32,
    pub actor: usize,
    pub deck: Vec<Id>,
    pub trash: Vec<Id>,
    pub stack: Vec<Frame>,
    pub legal: Vec<Action>,
    pub selected: Vec<Id>,
    pub result: Option<ResultCode>,
    pub phase: PhaseState,
    pub table: Vec<Id>,
    pub harvest: Vec<Id>,
    rng: u64,
    low: i32,
    last_progress: u32,
}
#[derive(Clone, Debug)]
pub struct Visual(
    pub &'static str,
    pub usize,
    pub usize,
    pub Option<Id>,
    pub i32,
);
// Existing event tags stay stable in serialized replays. New skill
// announcements carry a dynamic identity, split off before projection.
pub const SKILL_EVENT: i32 = 37;
pub const SKILL_TAG_BASE: i32 = 1 << 16;
pub type PublicEvent = (i32, usize, usize, Option<Id>, i32);
pub const RECENT_EVENTS: usize = 8;
pub const PUBLIC_EVENT_WINDOW: usize = 64;
pub const ACTION_MEMORY: usize = 3;
pub const SKILL_MEMORY: usize = 2;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PublicState {
    pub known: [Vec<Id>; 2],
    pub history: std::collections::VecDeque<PublicEvent>,
    // Derived only from record(), before any legacy event conversion. Replay
    // the action path to recover the full window without changing any digest.
    #[serde(skip)]
    pub recent: std::collections::VecDeque<PublicEvent>,
    // All three fields advance only on the same redacted public stream.
    #[serde(default)]
    pub clock: u32,
    #[serde(default)]
    pub actions: [std::collections::VecDeque<(u32, PublicEvent)>; 2],
    #[serde(default)]
    pub responses: [u32; 2],
    #[serde(default, skip_serializing_if = "no_skill_events")]
    pub skills: [std::collections::VecDeque<(u32, PublicEvent)>; 2],
    // Only cards already declared in the public stream can be linked to the
    // resolution area. Forget them as soon as they leave it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub opened: Vec<PublicEvent>,
    // Lazily fork the old event window on the first virtual card. This keeps
    // historical table policies on their original view without two rule engines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    legacy: Option<Box<PublicState>>,
}
fn no_skill_events(queues: &[std::collections::VecDeque<(u32, PublicEvent)>; 2]) -> bool {
    queues.iter().all(|q| q.is_empty())
}
impl PublicState {
    fn empty(&self) -> bool {
        self.clock == 0 && self.history.is_empty() && self.known.iter().all(Vec::is_empty)
    }
    pub fn legacy_events(&self) -> &Self {
        self.legacy.as_deref().unwrap_or(self)
    }
    fn record(&mut self, item: PublicEvent, action: bool, response: bool) {
        if self.recent.len() == PUBLIC_EVENT_WINDOW {
            self.recent.pop_front();
        }
        self.recent.push_back(item);
        if matches!(item.0, 34..=36) && self.legacy.is_none() {
            self.legacy = Some(Box::new(PublicState {
                history: self.history.clone(),
                actions: self.actions.clone(),
                clock: self.clock,
                responses: self.responses,
                ..Default::default()
            }));
        }
        if let Some(old) = &mut self.legacy {
            match item.0 {
                34 => old.append((5, item.1, item.2, item.3, 0), true, true),
                35 | 36 => (),
                _ => old.append(item, action, response),
            }
        }
        self.append(item, action, response);
        if matches!(item.0, 20..=33 | SKILL_TAG_BASE..) && item.1 < 2 {
            let recent = &mut self.skills[item.1];
            if recent.len() == SKILL_MEMORY {
                recent.pop_front();
            }
            recent.push_back((self.clock, item));
        }
        if matches!(item.0, 4 | 5 | 34) && item.3.is_some() {
            self.opened.retain(|x| x.3 != item.3);
            self.opened.push(item);
        }
    }
    fn append(&mut self, item: PublicEvent, action: bool, response: bool) {
        self.clock += 1;
        if self.history.len() == RECENT_EVENTS {
            self.history.pop_front();
        }
        self.history.push_back(item);
        if action && item.1 < 2 {
            let old = &mut self.actions[item.1];
            if old.len() == ACTION_MEMORY {
                old.pop_front();
            }
            old.push_back((self.clock, item));
            self.responses[item.1] += response as u32;
        }
    }
    pub fn earlier_skills(&self) -> impl Iterator<Item = (u32, &PublicEvent)> {
        self.skills.iter().flat_map(|queue| queue.iter().rev()).filter_map(|(at, item)| {
            let age = self.clock - at;
            (age >= RECENT_EVENTS as u32).then_some((age, item))
        })
    }
    pub fn earlier_actions(&self) -> impl Iterator<Item = (u32, &PublicEvent)> {
        self.actions.iter().flat_map(|queue| queue.iter().rev()).filter_map(|(at, item)| {
            let age = self.clock - at;
            (age >= RECENT_EVENTS as u32).then_some((age, item))
        })
    }
}
impl Game {
    pub fn snapshot_v3(&self) -> String {
        // Historical action records hash the pre-v4 serialized public state.
        let mut g = self.clone();
        if let Some(old) = g.public.legacy.take() {
            g.public.history = old.history;
            g.public.actions = old.actions;
            g.public.clock = old.clock;
            g.public.responses = old.responses;
        }
        g.public.skills = Default::default();
        g.public.opened.clear();
        for p in &mut g.p {
            p.state.copy_face = None;
            p.state.reclaimed = None;
        }
        g.snapshot()
    }
    pub fn snapshot_v1(&self) -> String {
        let mut g = self.clone();
        g.public = Default::default();
        for p in &mut g.p {
            p.general = General::Blank;
            p.state.copy_face = None;
            p.state.reclaimed = None;
        }
        g.snapshot()
    }
    fn emit(&mut self, kind: &'static str, from: usize, to: usize, id: Option<Id>, amount: i32) {
        // Keep the same bounded, redacted event stream in batch and web games.
        if let Some(owner) = id.and_then(cards::copied_by) {
            self.p[owner].state.copy_revealed = true;
        }
        let event = match kind {
            "turn" => 1,
            "draw" => 2,
            "discard" => 3,
            "play" => 4,
            "respond" => 5,
            "activate" => 6,
            "transfer" => 7,
            "recast" => 8,
            "drawMany" => 9,
            "discardMany" => 10,
            "take" => 11,
            "store" => 12,
            "judge" => 13,
            "reveal" => 14,
            "damage" => 15,
            "fire" => 16,
            "thunder" => 17,
            "heal" => 18,
            "pass" => 19,
            "poxi" => 20,
            "camp" => 21,
            "giveCamp" => 22,
            "raid" => 23,
            "loseMax" => 24,
            "endPlay" => 25,
            "jincui" => 26,
            "qingshi" => 27,
            "zhizhe" => 28,
            "reclaim" => 29,
            "xiongmu" => 30,
            "reduce" => 31,
            "zhangcai" => 32,
            "ruxian" => 33,
            "material" => 34,
            "virtualPlay" => 35,
            "virtualRespond" => 36,
            _ => unreachable!(),
        };
        // Retain public actions across long chains of draw/damage/skill events.
        // Never infer an optional pass from a request or a hidden legal list.
        let action = matches!(kind, "play" | "respond" | "activate" | "transfer" | "recast"
            | "store" | "reveal" | "pass" | "drawMany" | "discardMany" | "virtualPlay" | "virtualRespond");
        self.public.record((event, from, to, id, amount), action, matches!(kind, "respond" | "virtualRespond"));
        if let Some(log) = self.journal.as_mut() {
            log.push(Visual(kind, from, to, id, amount))
        }
    }
    pub fn render_step(&mut self, index: usize) -> Result<Vec<Visual>, &'static str> {
        self.journal = Some(Vec::new());
        let result = self.step(index);
        let log = self.journal.take().unwrap();
        result.map(|_| log)
    }
    fn heal(&mut self, a: usize) {
        if self.p[a].hp < self.p[a].max {
            self.p[a].heal();
            self.emit("heal", a, a, None, 1)
        }
    }
    pub fn new(seed: u64, sj: usize, hp: i32) -> Self {
        Self::with_hero(seed, sj, hp, General::SunJian)
    }
    pub fn with_hero(seed: u64, sj: usize, hp: i32, hero: General) -> Self {
        Self::duel(seed, sj, hp, hero, General::Blank)
    }
    pub fn duel(seed: u64, sj: usize, hp: i32, hero: General, rival: General) -> Self {
        assert!(sj < 2 && hp > 0);
        let player = |general: General| {
            let profile = general.profile();
            Player {
                general,
                hp: profile.hp,
                max: profile.max,
                skills: profile.skills.clone(),
                ..Default::default()
            }
        };
        // Only an unspecified opponent uses the configurable HP curriculum.
        // Named blank opponents have already been normalized by the binding.
        let opponent = if rival == General::Blank {
            Player { hp, max: hp, ..Default::default() }
        } else {
            player(rival)
        };
        let mut p = [player(hero), opponent];
        p.swap(0, sj);
        let low = p[0].hp.saturating_add(p[1].hp);
        let mut g = Self {
            journal: None,
            camp: None,
            public: Default::default(),
            p,
            turn: 0,
            turns: 0,
            actor: 0,
            deck: (0..cards::DEAL_SIZE as Id).collect(),
            trash: vec![],
            stack: vec![Start],
            legal: vec![],
            selected: vec![],
            result: None,
            phase: Default::default(),
            table: vec![],
            harvest: vec![],
            rng: seed,
            low,
            last_progress: 0,
        };
        g.shuffle();
        g.draw(0, 4);
        g.draw(1, 4);
        g.game_start_skills();
        g.advance();
        g
    }
    pub fn snapshot(&self) -> String {
        serde_json::to_string(self).unwrap()
    }
    pub fn restore(data: &str) -> serde_json::Result<Self> {
        let mut game: Game = serde_json::from_str(data)?;
        game.public.recent.clone_from(&game.public.history);
        for p in &mut game.p {
            if p.general == General::Blank && p.skills.contains(&Skill::Yinghun) {
                p.general = General::SunJian
            }
        }
        Ok(game)
    }
    // SplitMix64, rejection sampling for bounded integers.
    fn random(&mut self, n: usize) -> usize {
        let n = n as u64;
        loop {
            self.rng = self.rng.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = self.rng;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^= x >> 31;
            if x >= n.wrapping_neg() % n {
                return (x % n) as usize;
            }
        }
    }
    fn shuffle(&mut self) {
        for i in (1..self.deck.len()).rev() {
            let j = self.random(i + 1);
            self.deck.swap(i, j)
        }
    }
    fn take(&mut self, n: usize) -> Vec<Id> {
        if self.deck.len() + self.trash.len() < n {
            self.result = Some(ResultCode::Draw);
            return vec![];
        }
        (0..n)
            .map(|_| {
                if self.deck.is_empty() {
                    std::mem::swap(&mut self.deck, &mut self.trash);
                    self.forget_deck();
                    self.shuffle();
                    self.phase.reshuffles += 1;
                    if self.phase.reshuffles >= 24 {
                        self.result = Some(ResultCode::Cutoff)
                    }
                }
                let i = self.deck.pop().unwrap();
                for p in &mut self.p {
                    p.state.drew_top(self.deck.len());
                }
                i
            })
            .collect()
    }
    fn draw(&mut self, a: usize, n: usize) {
        // A player who arranged a known draw remembers the face in the
        // other hand. No private card is put in the public event stream.
        let seen = &self.p[1 - a].state;
        let top = seen.known_top.len();
        let bottom = self.deck.len().saturating_sub(seen.known_bottom.len());
        let before = self.deck.len();
        let cards = self.take(n);
        if top > 0 || bottom < n {
            self.p[1 - a].state.tracked_draws.extend(
                cards
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &i)| (j < top || (j >= bottom && j < before)).then_some(i)),
            );
        }
        if !cards.is_empty() {
            self.emit("draw", a, a, None, cards.len() as i32)
        }
        self.p[a].hand.extend(cards)
    }
    /// Faces the other seat can still place in this hand. Keep deductions
    /// separate so a search cannot read the opponent's private peek history.
    pub fn known_hand(&self, owner: usize) -> impl Iterator<Item = &Id> {
        self.public.known[owner]
            .iter()
            .chain(&self.p[1 - owner].state.tracked_draws)
    }
    fn forget_hand(&mut self, owner: usize) {
        self.public.known[owner].clear();
        self.p[owner].state.shown_exempt.clear();
        self.p[1 - owner].state.tracked_draws.clear();
    }
    fn reveal_hand_card(&mut self, owner: usize, i: Id) {
        self.p[1 - owner].state.tracked_draws.retain(|&c| c != i);
        if !self.public.known[owner].contains(&i) {
            self.public.known[owner].push(i);
        }
    }
    fn remove(&mut self, a: usize, i: Id) {
        if self.p[a].hand.contains(&i) {
            // First consume the actual departing ID, or one indistinguishable
            // face if the owner had another, unseen copy. Never consume two.
            let known = &mut self.public.known[a];
            let tracked = &mut self.p[1 - a].state.tracked_draws;
            if !known.is_empty() || !tracked.is_empty() {
                let face = card(i);
                let matches = |&j: &Id| {
                    let c = card(j);
                    (c.kind, c.suit, c.rank) == (face.kind, face.suit, face.rank)
                };
                if let Some(j) = known.iter().position(|&x| x == i) {
                    known.remove(j);
                } else if let Some(j) = tracked.iter().position(|&x| x == i) {
                    tracked.remove(j);
                } else if let Some(j) = known.iter().position(matches) {
                    known.remove(j);
                } else if let Some(j) = tracked.iter().position(matches) {
                    tracked.remove(j);
                }
            }
        }
        let p = &mut self.p[a];
        p.state.exempt.retain(|&c| c != i);
        p.state
            .shown_exempt
            .retain(|c| self.public.known[a].contains(c));
        if p.equip.contains(&i) {
            p.equip.retain(|&c| c != i);
            match card(i).kind {
                Baiyin => self.heal(a),
                Muniu => {
                    p.state.copy_revealed |=
                        p.stash.iter().any(|&c| cards::copied_by(c) == Some(a));
                    self.trash.append(&mut p.stash);
                }
                _ => (),
            }
        } else {
            for zone in [&mut p.hand, &mut p.judge, &mut p.stash] {
                if let Some(j) = zone.iter().position(|&c| c == i) {
                    zone.remove(j);
                    return;
                }
            }
            panic!("missing card {i}")
        }
    }
    fn drop_card(&mut self, a: usize, i: Id) {
        self.remove(a, i);
        self.trash.push(i)
    }
    fn offer(&mut self, v: Verb, id: Option<Id>, t: usize) {
        self.legal.push(Action::new(v, id, t))
    }
    pub fn step(&mut self, index: usize) -> Result<(), &'static str> {
        let action = *self.legal.get(index).ok_or("illegal action")?;
        self.legal.clear();
        let f = self.stack.pop().unwrap();
        {
            let a = self.actor;
            let kind = match action.verb {
                Play => "play",
                Respond => "respond",
                Pass if matches!(f, PlayPhase | Yinghun) => "pass",
                // Optional answers reveal the existence of a hidden response. Never log a pass.
                Activate => "activate",
                Store => "store",
                Transfer => "transfer",
                Recast => "recast",
                DrawMany => "drawMany",
                DiscardMany => "discardMany",
                _ => "",
            };
            if !kind.is_empty() {
                let id = if action.verb == Store {
                    None
                } else {
                    action.id
                };
                let amount = if matches!(f, Yinghun) {
                    self.p[a].max - self.p[a].hp
                } else {
                    action.mode as i32
                };
                self.emit(kind, a, action.target, id, amount);
            }
        }
        self.apply(f, action);
        self.advance();
        self.public.opened.retain(|event| event.3.is_some_and(|i| self.table.contains(&i)));
        Ok(())
    }
    fn advance(&mut self) {
        while self.result.is_none() && self.legal.is_empty() {
            let f = self.stack.pop().unwrap();
            self.prepare(f);
            if !self.legal.is_empty() {
                self.stack.push(f)
            }
        }
    }
    fn prepare(&mut self, f: Frame) {
        let a = self.turn;
        let b = 1 - a;
        self.actor = a;
        match f {
            SkillStep(step) => self.skill_options(step),
            Start => {
                self.phase = Default::default();
                self.turns += 1;
                self.emit("turn", a, a, None, self.turns as i32);
                self.stack.push(End);
                if self.p[a].skills.contains(&Skill::Jieying) {
                    if self.camp.is_none() {
                        self.camp = Some(a);
                        self.emit("camp", a, a, None, 1);
                    }
                    self.stack.push(Jieying);
                }
                self.stack.extend([Discard, PlayPhase, Draw, Judge]);
                self.turn_start_skills();
            }
            Yinghun => {
                self.offer(Pass, None, a);
                self.offer(DrawMany, None, b);
                self.offer(DiscardMany, None, b)
            }
            Judge => {
                if let Some(i) = self.p[a].judge.pop() {
                    self.table.push(i);
                    self.stack.push(Judge);
                    self.trick(i, a)
                }
            }
            Draw => {
                if !self.phase.skip_draw {
                    self.draw_phase(a, 2 + usize::from(self.camp == Some(a)))
                }
            }
            PlayPhase => {
                if !self.phase.skip_play {
                    self.play_options()
                }
            }
            Resolve(e) => self.effect_options(e),
            Poxi => self.poxi_options(),
            Jieying => {
                if self.camp == Some(a) {
                    self.offer(Pass, None, a);
                    self.offer(GiveCamp, None, b);
                }
            }
            Discard => {
                let n = self.counted_hand(a).saturating_sub(self.hand_limit(a));
                if n > 0 {
                    self.stack.push(Select(n, false))
                }
            }
            Select(n, other) => {
                let who = if other { b } else { a };
                self.actor = who;
                let p = &self.p[who];
                let mut ids = p.hand.clone();
                if other {
                    ids.extend(&p.equip)
                } else {
                    ids.retain(|i| !p.state.exempt.contains(i))
                }
                ids.retain(|i| !self.selected.contains(i));
                if ids.len() <= n {
                    self.selected.extend(ids);
                    self.commit(who)
                } else {
                    for i in ids {
                        self.offer(Pick, Some(i), who)
                    }
                }
            }
            End => {
                if self.camp == Some(a) && self.p[b].skills.contains(&Skill::Jieying) {
                    self.raid(a, b);
                }
                let total = self.p[a].hp.saturating_add(self.p[b].hp);
                if total < self.low {
                    self.low = total;
                    self.last_progress = self.turns
                }
                if self.turns - self.last_progress >= 6000 {
                    self.result = Some(ResultCode::Cutoff)
                }
                self.turn = b;
                self.stack.push(Start)
            }
        }
    }
    fn commit(&mut self, a: usize) {
        for i in std::mem::take(&mut self.selected) {
            self.emit("discard", a, a, Some(i), 1);
            self.drop_card(a, i)
        }
    }
    fn apply(&mut self, f: Frame, x: Action) {
        let a = self.actor;
        let b = 1 - a;
        match f {
            SkillStep(step) => self.apply_skill(step, x),
            Poxi => self.poxi_pick(x),
            Jieying if x.verb == GiveCamp => {
                self.camp = Some(b);
                self.emit("giveCamp", a, b, None, 1);
            }
            PlayPhase if x.verb != Pass => {
                self.stack.push(PlayPhase);
                if !self.activate_skill(x) {
                    self.play(x)
                }
            }
            Resolve(e) => self.resolve(e, x),
            Yinghun if x.verb != Pass => {
                let n = (self.p[a].max - self.p[a].hp) as usize;
                let (draw, discard) = if x.verb == DrawMany { (n, 1) } else { (1, n) };
                self.draw(b, draw);
                self.stack.push(Select(discard, true))
            }
            Select(n, other) => {
                self.selected.push(x.id.unwrap());
                if n == 1 {
                    self.commit(a)
                } else {
                    self.stack.push(Select(n - 1, other))
                }
            }
            _ => (),
        }
    }
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod duel_tests;
