//! Public decision protocol. Phase denotes an interaction, never a hero or
//! a particular skill. The source is a reference to the acting seat's skill.
use super::{Skill, Step};
use crate::{Action, Frame, Game, Verb};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Choice {
    // Keep historical phase and continuation rows intact for warm starts.
    Invoke = 32,
    Effect,
    PickOne,
    PickMany,
    Arrange,
}

impl Choice {
    pub const ALL: [Self; 5] = [
        Self::Invoke,
        Self::Effect,
        Self::PickOne,
        Self::PickMany,
        Self::Arrange,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub skill: Skill,
    pub choice: Choice,
    pub amount: usize,
    pub card_name: Option<u8>,
    pub target: Option<usize>,
    pub opposing_hand: bool,
}

impl Skill {
    pub fn id(self) -> i32 {
        self as i32 + 1
    }

    fn request(self, choice: Choice, amount: usize) -> Request {
        Request {
            skill: self,
            choice,
            amount,
            card_name: None,
            target: None,
            opposing_hand: false,
        }
    }
}

impl Game {
    pub fn skill_request(&self) -> Option<Request> {
        if self.result.is_some() {
            return None;
        }
        use Frame::SkillStep;
        Some(match *self.stack.last()? {
            SkillStep(Step::SelectCards { skill, .. }) => {
                skill.request(Choice::PickMany, self.selected.len())
            }
            SkillStep(Step::ExtraDraw { skill, bonus, .. }) => skill.request(Choice::Invoke, bonus),
            Frame::Yinghun => Skill::Yinghun.request(Choice::Effect, 0),
            Frame::Poxi => Request {
                opposing_hand: true,
                ..Skill::Poxi.request(Choice::PickMany, 4 - self.selected.len())
            },
            Frame::Jieying => Skill::Jieying.request(Choice::Invoke, 0),
            SkillStep(Step::Arrange) => {
                Skill::Jincui.request(Choice::Arrange, self.p[self.actor].state.viewed.len())
            }
            SkillStep(Step::Qingshi(_, name, target)) => Request {
                card_name: Some(name),
                target: Some(target),
                ..Skill::Qingshi.request(Choice::Effect, 0)
            },
            SkillStep(Step::Zhizhe) => Skill::Zhizhe.request(Choice::PickOne, 0),
            SkillStep(Step::Xiongmu(_)) => Skill::Xiongmu.request(Choice::Invoke, 0),
            SkillStep(Step::Exchange(_)) => {
                Skill::Xiongmu.request(Choice::PickMany, self.selected.len())
            }
            SkillStep(Step::Zhangcai(_, n)) => Skill::Zhangcai.request(Choice::Invoke, n),
            _ => return None,
        })
    }
}

// Frozen compatibility tables for replays and pre-generic policies only.
// New skills must never be added here.
pub const OLD_PHASES: &[(Skill, Choice, i32)] = &[
    (Skill::Yinghun, Choice::Effect, 1),
    (Skill::Poxi, Choice::PickMany, 19),
    (Skill::Jieying, Choice::Invoke, 20),
    (Skill::Jincui, Choice::Arrange, 21),
    (Skill::Qingshi, Choice::Effect, 22),
    (Skill::Zhizhe, Choice::PickOne, 23),
    (Skill::Xiongmu, Choice::Invoke, 24),
    (Skill::Xiongmu, Choice::PickMany, 25),
    (Skill::Zhangcai, Choice::Invoke, 26),
];
pub const OLD_INVOKES: &[(Verb, Skill)] = &[
    (Verb::Inspect, Skill::Poxi),
    (Verb::GiveCamp, Skill::Jieying),
    (Verb::CopyCard, Skill::Zhizhe),
    (Verb::Exchange, Skill::Xiongmu),
    (Verb::Enrich, Skill::Zhangcai),
    (Verb::Expand, Skill::Ruxian),
];
pub const OLD_EVENTS: &[(i32, Skill)] = &[
    (20, Skill::Poxi),
    (22, Skill::Jieying),
    (26, Skill::Jincui),
    (27, Skill::Qingshi),
    (28, Skill::Zhizhe),
    (30, Skill::Xiongmu),
    (32, Skill::Zhangcai),
    (33, Skill::Ruxian),
];

impl Request {
    pub fn legacy_phase(self) -> i32 {
        OLD_PHASES
            .iter()
            .find(|&&(s, c, _)| (s, c) == (self.skill, self.choice))
            .map_or(self.choice as i32, |&(_, _, code)| code)
    }
}

impl Action {
    pub fn invocation(self) -> Option<Skill> {
        self.skill.or_else(|| {
            OLD_INVOKES
                .iter()
                .find(|&&(v, _)| v == self.verb)
                .map(|&(_, s)| s)
        })
    }
}
