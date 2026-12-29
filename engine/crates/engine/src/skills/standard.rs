//! Standard duel skills. The rules choose a shared interaction, never a view ID.
use super::{Skill, Step};
use crate::{Frame, Game};

impl Skill {
    pub(super) fn play_target(self, g: &Game, seat: usize) -> Option<usize> {
        let p = &g.p[seat];
        match self {
            Self::Zhiheng
                if !p.state.used_this_turn.contains(&self)
                    && !(p.hand.is_empty() && p.equip.is_empty()) =>
            {
                Some(seat)
            }
            _ => None,
        }
    }

    pub(super) fn activate(self, g: &mut Game, seat: usize) {
        match self {
            Self::Zhiheng => g.stack.push(Frame::SkillStep(Step::SelectCards {
                skill: self,
                seat,
                minimum: 1,
            })),
            _ => unreachable!("no play action for {self:?}"),
        }
    }

    pub(super) fn commit_selection(self, g: &mut Game, seat: usize) {
        match self {
            Self::Zhiheng => {
                let n = g.selected.len();
                debug_assert!(n > 0);
                g.p[seat].state.used_this_turn.push(self);
                g.announce(self, seat, seat, n as i32);
                g.commit(seat);
                g.draw(seat, n);
            }
            _ => unreachable!("no selection for {self:?}"),
        }
    }

    pub(super) fn optional_draw(self) -> Option<usize> {
        match self {
            Self::Yingzi => Some(1),
            _ => None,
        }
    }
}
