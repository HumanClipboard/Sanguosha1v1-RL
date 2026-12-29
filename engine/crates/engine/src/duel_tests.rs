use super::*;
fn id(k: Kind) -> Id {
    (0..cards::PACK as Id).find(|&i| card(i).kind == k).unwrap()
}
use General::{Blank, WuLuXun, WuZhugeLiang};
use skills::request::Choice;

fn find(kind: Kind, rank: u8) -> Id {
    (0..cards::PACK as Id)
        .find(|&i| card(i).kind == kind && card(i).rank == rank)
        .unwrap()
}

fn fixture(hero: General, rival: General) -> Game {
    let mut g = Game::duel(21, 0, 4, hero, rival);
    g.deck = (0..cards::PACK as Id).collect();
    g.legal.clear();
    g.stack = vec![PlayPhase];
    g.public = Default::default();
    for (p, h) in g.p.iter_mut().zip([hero, rival]) {
        p.hand.clear();
        p.state = Default::default();
        if h != Blank {
            p.hp = h.profile().hp;
        }
    }
    g
}

fn give(g: &mut Game, a: usize, i: Id) {
    g.deck.retain(|&j| j != i);
    g.p[a].hand.push(i);
}

fn choose(g: &mut Game, verb: Verb, id: Option<Id>) {
    let j = g
        .legal
        .iter()
        .position(|x| x.verb == verb && x.id == id)
        .unwrap_or_else(|| panic!("{verb:?} {id:?} not in {:?}", g.legal));
    g.step(j).unwrap();
}

#[test]
fn start_order_and_private_arrangement() {
    let mut g = Game::duel(512, 0, 10000, WuZhugeLiang, WuLuXun);
    assert_eq!((g.p[0].hp, g.p[0].max, g.p[0].hand.len()), (4, 7, 7));
    assert_eq!((g.p[1].hp, g.p[1].max, g.p[1].hand.len()), (3, 3, 4));
    assert_eq!(g.actor, 1);
    assert_eq!(g.skill_request().unwrap().choice, Choice::Invoke);
    choose(&mut g, Pass, None);
    assert_eq!(g.skill_request().map(|r| (r.choice, r.amount)), Some((Choice::Arrange, 7)));
    let seen = g.p[0].state.viewed.clone();
    assert_eq!(g.p[0].hp, 7);
    let mut top = Vec::new();
    let mut bottom = Vec::new();
    for j in [5, 3, 6, 1, 2, 4, 0] {
        let verb = if j <= 1 {
            bottom.push(seen[j]);
            Bottom
        } else {
            top.push(seen[j]);
            Top
        };
        let mut copy = Game::restore(&g.snapshot()).unwrap();
        let pos = g
            .legal
            .iter()
            .position(|x| x.id == Some(seen[j]) && x.verb == verb)
            .unwrap();
        let events = copy.render_step(pos).unwrap();
        assert!(events.iter().all(|e| e.3.is_none()));
        choose(&mut g, verb, Some(seen[j]));
        assert_eq!(copy.snapshot(), g.snapshot());
    }
    assert_eq!(&g.p[0].hand[7..], &top[..2]);
    assert_eq!(g.p[0].state.known_top, top[2..]);
    assert_eq!(g.p[0].state.known_bottom, bottom);
    let mut sample = g.sample_world(104).unwrap();
    assert_eq!(sample.deck[..2], bottom);
    assert_eq!(sample.take(3), top[2..]);
    g.draw(1, 2);
    assert!(g.public.known[1].is_empty());
    assert_eq!(g.known_hand(1).copied().collect::<Vec<_>>(), top[2..4]);
    assert_eq!(g.p[0].state.known_top, top[4..]);
    assert_eq!(g.take(1), top[4..]);
}

#[test]
fn jincui_counts_only_draw_pile_and_precedes_judgment() {
    for n in [0, 3, 10] {
        let mut g = fixture(WuZhugeLiang, Blank);
        let mut rest = n;
        g.deck.retain(|&i| {
            if card(i).rank != 7 {
                return true;
            }
            if rest == 0 {
                return false;
            }
            rest -= 1;
            true
        });
        g.trash.push(find(Sha, 7));
        g.stack.push(Frame::SkillStep(skills::Step::Jincui));
        g.advance();
        let count = n.clamp(1, 7);
        assert_eq!(g.p[0].hp, count);
        assert_eq!(g.legal.len(), count as usize * 2);
    }
}

#[test]
fn qingshi_same_name_boost_and_one_per_turn() {
    let mut g = fixture(WuZhugeLiang, Blank);
    let attack = find(Sha, 7);
    let fire = id(FireSha);
    for i in [attack, fire, find(Sha, 8)] {
        give(&mut g, 0, i);
    }
    g.p[0].equip.push(id(Zhuge));
    g.advance();
    choose(&mut g, Play, Some(attack));
    assert_eq!(g.skill_request().map(|r| (r.skill, r.card_name)), Some((Skill::Qingshi, Some(0))));
    choose(&mut g, Amplify, None);
    assert_eq!(g.p[1].hp, 2);
    assert!(g.p[0].state.boost.is_none());
    choose(&mut g, Play, Some(fire));
    assert_eq!(g.p[1].hp, 1);
    assert!(g.skill_request().is_none());
}

#[test]
fn zhizhe_copy_returns_and_refill_disables_qingshi() {
    let mut g = fixture(WuZhugeLiang, Blank);
    let heal = id(Tao);
    give(&mut g, 0, heal);
    g.advance();
    choose(&mut g, CopyCard, None);
    choose(&mut g, Pick, Some(heal));
    let i = cards::duplicate(heal, 0);
    assert!(g.p[0].hand.contains(&i));
    assert!(g.public.history.iter().all(|v| v.3.is_none()));
    assert!(g.legal.iter().all(|x| x.verb != CopyCard));
    choose(&mut g, Play, Some(i));
    choose(&mut g, Refill, None);
    assert_eq!((g.p[0].hp, g.p[0].hand.len()), (5, 5));
    assert!(g.p[0].state.qingshi_off);
    assert_eq!(g.public.known[0], vec![i]);
    assert!(g.legal.iter().all(|x| x.id != Some(i)));
    assert!(g.legal.iter().any(|x| x.id == Some(heal)));
    g.turn = 1;
    g.turn_start_skills();
    assert!(!g.p[0].state.qingshi_off);
    assert!(g.p[0].playable().any(|j| j == i));
    g.drop_card(0, i);
    assert!(g.trash.contains(&i) && !g.p[0].hand.contains(&i));
}

#[test]
fn zhizhe_dodge_prohibits_second_response_until_turn_change() {
    let mut g = fixture(General::SunJian, WuZhugeLiang);
    let copy = cards::duplicate(id(Shan), 1);
    g.p[1].state.copied = true;
    g.p[1].hand.push(copy);
    let h = Hit {
        from: 0,
        to: 1,
        n: 1,
        nature: 0,
        slash: true,
        black: false,
        chain: false,
        judged: false,
    };
    g.stack
        .extend([Resolve(Effect::Dodge(h)), Resolve(Effect::Dodge(h))]);
    g.advance();
    choose(&mut g, Respond, Some(copy));
    assert_eq!(g.p[1].hp, 3);
    assert_eq!(g.p[1].hand, vec![copy]);
    assert_eq!(g.p[1].state.blocked, Some(copy));
}

#[test]
fn xiongmu_acquires_eights_from_both_piles_exempts_and_expires() {
    let mut g = fixture(WuLuXun, Blank);
    let hand = find(Sha, 7);
    let armor = id(Baiyin);
    g.p[0].hp = 2;
    g.p[0].equip.push(armor);
    g.p[0].hand = vec![hand, find(Sha, 2)];
    g.deck = vec![find(Sha, 8), find(Sha, 3)];
    g.trash = vec![find(Shan, 8)];
    g.stack.push(Frame::SkillStep(skills::Step::Xiongmu(0)));
    g.advance();
    choose(&mut g, Exchange, None);
    assert_eq!(g.p[0].hand.len(), 3);
    choose(&mut g, Pick, Some(hand));
    choose(&mut g, Pick, Some(armor));
    choose(&mut g, Confirm, None);
    assert!(g.deck.contains(&armor) && g.deck.contains(&hand));
    assert_eq!(g.p[0].hp, 3);
    assert_eq!(g.p[0].state.exempt.len(), 2);
    assert_eq!(g.counted_hand(0), 2);
    assert!(g.trash.is_empty());
    // Public retrieval from trash is known. A blind deck retrieval is not.
    assert_eq!(g.public.known[0], vec![find(Shan, 8)]);
    let mut other = g.clone();
    other.actor = 1;
    for seed in 0..8 {
        let sample = other.sample_world(seed).unwrap();
        assert!(sample.p[0].state.exempt.contains(&find(Shan, 8)));
        assert_eq!(sample.p[0].state.exempt.len(), 2);
    }
    g.turn = 1;
    g.turn_start_skills();
    assert_eq!(g.counted_hand(0), 2);
    g.turn = 0;
    g.turn_start_skills();
    assert_eq!(g.counted_hand(0), 4);
}

#[test]
fn xiongmu_checks_first_damage_only_even_when_condition_failed() {
    let mut g = fixture(WuLuXun, Blank);
    let h = Hit {
        from: 1,
        to: 0,
        n: 1,
        nature: 1,
        slash: false,
        black: false,
        chain: false,
        judged: false,
    };
    g.p[0].chained = true;
    let hurt = |g: &mut Game| g.resolve(Effect::Hurt(h), Action::new(Pass, None, 0));
    hurt(&mut g);
    assert_eq!(g.p[0].hp, 3);
    assert!(g.p[0].chained);
    hurt(&mut g);
    assert_eq!(g.p[0].hp, 2);
    g.turn_start_skills();
    g.p[0].hand = vec![0, 1, 2];
    hurt(&mut g);
    assert_eq!(g.p[0].hp, 1);
    g.p[0].hand.clear();
    hurt(&mut g);
    assert_eq!(g.p[0].hp, 0);
}

#[test]
fn zhangcai_counts_after_removal_and_ruxian_lasts_through_opponent_turn() {
    let mut g = fixture(WuLuXun, Blank);
    let attack = find(Sha, 8);
    for i in [attack, find(Shan, 8), 2, find(Sha, 2)] {
        give(&mut g, 0, i);
    }
    g.advance();
    choose(&mut g, Play, Some(attack));
    assert_eq!(g.skill_request().map(|r| (r.skill, r.amount)), Some((Skill::Zhangcai, 2)));
    assert_eq!(g.p[1].hp, 4);
    choose(&mut g, Enrich, None);
    assert_eq!(g.p[0].hand.len(), 5);
    assert_eq!(g.p[1].hp, 3);
    choose(&mut g, Expand, None);
    assert!(g.legal.iter().all(|a| a.verb != Expand));
    g.turn = 1;
    g.turn_start_skills();
    assert!(g.p[0].state.expanded);
    g.legal.clear();
    g.on_card(0, Some(2));
    g.advance();
    assert_eq!(g.skill_request().map(|r| (r.skill, r.amount)), Some((Skill::Zhangcai, 1)));
    assert_eq!(g.actor, 0);
    g.turn = 0;
    g.turn_start_skills();
    assert!(g.p[0].state.spent && !g.p[0].state.expanded);
}

#[test]
fn qingshi_gift_and_pass_leave_only_the_declared_name_spent() {
    let mut g = fixture(WuZhugeLiang, Blank);
    let mut copies = (0..cards::PACK as Id)
        .filter(|&i| card(i).kind == Tao)
        .take(3);
    let (t1, t2, t3) = (
        copies.next().unwrap(),
        copies.next().unwrap(),
        copies.next().unwrap(),
    );
    for i in [t1, t2, t3] {
        give(&mut g, 0, i);
    }
    g.advance();
    choose(&mut g, Play, Some(t1));
    choose(&mut g, Pass, None);
    assert!(!g.p[0].state.name_used(t2));
    choose(&mut g, Play, Some(t2));
    choose(&mut g, Gift, None);
    assert_eq!(g.p[1].hand.len(), 1);
    assert!(g.p[0].state.name_used(t3));
    assert!(!g.p[0].state.name_used(id(Sha)));
}

#[test]
fn copied_equipment_is_not_an_instant_refund_and_other_users_cannot_reclaim() {
    let mut g = fixture(WuZhugeLiang, Blank);
    let armor = cards::duplicate(id(Bagua), 0);
    g.p[0].hand.push(armor);
    g.p[0].state.copied = true;
    g.advance();
    choose(&mut g, Play, Some(armor));
    assert!(g.p[0].equip.contains(&armor));
    assert!(g.p[0].hand.is_empty());
    g.drop_card(0, armor);
    assert!(g.trash.contains(&armor));
    let mut h = fixture(WuZhugeLiang, Blank);
    let stolen = cards::duplicate(id(Shan), 0);
    h.p[1].hand.push(stolen);
    h.p[0].state.copied = true;
    h.stack.push(Resolve(Effect::Dodge(Hit {
        from: 0,
        to: 1,
        n: 1,
        nature: 0,
        slash: true,
        black: false,
        chain: false,
        judged: false,
    })));
    h.advance();
    choose(&mut h, Respond, Some(stolen));
    assert!(h.trash.contains(&stolen));
    assert!(h.p.iter().all(|p| p.hand.is_empty()));
}

#[test]
fn xiongmu_exemption_does_not_protect_against_cost_or_steal() {
    let mut g = fixture(WuLuXun, Blank);
    let mark = find(Sha, 8);
    for i in [mark, find(Sha, 7), find(Sha, 2), find(Sha, 3), find(Sha, 4)] {
        give(&mut g, 0, i);
    }
    g.p[0].state.exempt = vec![mark];
    g.stack.push(Discard);
    g.advance();
    assert_eq!(g.legal.len(), 4);
    assert!(!g.legal.iter().any(|a| a.id == Some(mark)));
    g.step(0).unwrap();
    assert_eq!(g.p[0].hand.len(), 4);
    g.remove(0, mark);
    assert_eq!(g.counted_hand(0), 3);
    assert!(g.p[0].state.exempt.is_empty());
}

#[test]
fn ruxian_bagua_generated_dodge_draws_once_without_inheriting_rank() {
    let mut g = fixture(General::SunJian, WuLuXun);
    g.p[1].state.expanded = true;
    g.p[1].equip.push(id(Bagua));
    let judge = (0..cards::PACK as Id)
        .find(|&i| card(i).red() && card(i).rank == 8)
        .unwrap();
    g.deck.push(judge);
    g.p[1].hand = vec![1, 2];
    let hit = Hit {
        from: 0,
        to: 1,
        n: 1,
        nature: 0,
        slash: true,
        black: false,
        chain: false,
        judged: false,
    };
    g.stack.push(Resolve(Effect::Dodge(hit)));
    g.advance();
    choose(&mut g, Activate, None);
    assert_eq!(g.public.responses, [0,1]);
    let virtual_dodge = g.public.history.back().unwrap();
    assert_eq!(*virtual_dodge, (36, 1, 1, None, Shan as i32 + 1));
    assert_eq!(g.skill_request().map(|r| (r.skill, r.amount)), Some((Skill::Zhangcai, 1)));
    choose(&mut g, Enrich, None);
    assert_eq!(g.p[1].hand.len(), 3);
    assert_eq!(g.p[1].hp, 3);
}

#[test]
fn spear_materials_are_one_virtual_card_and_only_answer_counts_as_response() {
    for (reason, event, responses) in [(None, 35, 0), (Some(id(Nanman)), 36, 1)] {
        let mut g = fixture(General::SunJian, Blank);
        g.p[0].equip.push(id(Zhangba));
        let first = id(Shan);
        let second = id(Tao);
        give(&mut g, 0, first);
        give(&mut g, 0, second);
        g.stack.push(Resolve(Effect::Spear(0, reason, None)));
        g.advance();
        choose(&mut g, Pick, Some(first));
        let j = g.legal.iter().position(|x| x.id == Some(second)).unwrap();
        let mut plain = g.clone();
        let acts = g.render_step(j).unwrap();
        plain.step(j).unwrap();
        assert_eq!(g.snapshot(), plain.snapshot());
        assert_eq!(g.public.responses[0], responses);
        assert_eq!(g.public.legacy_events().responses[0], 2);
        assert_eq!(acts.iter().filter(|x| x.0 == "material").count(), 2);
        assert_eq!(g.public.history.iter().filter(|e| e.0 == event && e.3.is_none()
            && e.4 == Sha as i32 + 1).count(), 1);
    }
}

#[test]
fn secret_copy_face_cannot_steer_world_sampling() {
    let mut a = fixture(General::SunJian, WuZhugeLiang);
    for i in [id(Shan), id(Tao)] {
        give(&mut a, 1, i);
    }
    a.advance();
    let mut b = a.clone();
    a.p[1].state.copied = true;
    b.p[1].state.copied = true;
    a.p[1].state.copy_face = Some(cards::duplicate(id(Shan), 1));
    b.p[1].state.copy_face = Some(cards::duplicate(id(Tao), 1));
    a.p[1].hand.push(cards::duplicate(id(Shan), 1));
    b.p[1].hand.push(cards::duplicate(id(Tao), 1));
    assert_ne!(a.snapshot(), b.snapshot());
    for seed in 0..32 {
        let world = a.sample_world(seed).unwrap();
        assert_eq!(
            world.p[1]
                .usable()
                .filter(|&i| cards::copied_by(i) == Some(1))
                .count(),
            1
        );
        assert!(world.deck.iter().all(|&i| cards::copied_by(i).is_none()));
        assert_eq!(world.snapshot(), b.sample_world(seed).unwrap().snapshot());
    }
}

#[test]
fn private_draw_memory_belongs_to_the_arranger_only() {
    let mut g = Game::duel(1, 0, 3, WuZhugeLiang, WuLuXun);
    choose(&mut g, Pass, None);
    let peek = g.p[0].state.viewed.clone();
    assert_eq!(peek.len(), 7);
    for &i in &peek {
        choose(&mut g, Top, Some(i));
    }
    choose(&mut g, Pass, None);
    while g.actor == 0 {
        g.step(0).unwrap();
    }
    assert_eq!(g.p[0].state.tracked_draws, peek[2..4]);
    assert_eq!(g.p[0].state.known_top, peek[4..]);
    assert!(g.public.known[1].is_empty());
    let mut no_peek = g.clone();
    no_peek.p[0].state.tracked_draws.clear();
    no_peek.p[0].state.known_top.clear();
    // Lu cannot use the actual secret split in a simulated opponent's policy.
    assert_eq!(
        g.sample_world(37).unwrap().snapshot(),
        no_peek.sample_world(37).unwrap().snapshot()
    );
    // Let Lu discard three other cards, then decline the next exchange.
    choose(&mut g, Pass, None);
    for _ in 0..3 {
        g.step(0).unwrap();
    }
    choose(&mut g, Pass, None);
    assert_eq!(g.actor, 0);
    assert_eq!(g.p[0].state.tracked_draws, peek[2..4]);
    for seed in 1..=16 {
        let sample = g.sample_world(seed).unwrap();
        assert!(peek[2..4].iter().all(|i| sample.p[1].hand.contains(i)));
    }
    g.reveal_hand_card(1, peek[2]);
    assert_eq!(g.public.known[1], vec![peek[2]]);
    assert_eq!(g.p[0].state.tracked_draws, vec![peek[3]]);
    g.drop_card(1, peek[3]);
    assert_eq!(g.known_hand(1).copied().collect::<Vec<_>>(), vec![peek[2]]);
    g.drop_card(1, peek[2]);
    assert_eq!(g.known_hand(1).count(), 0);
}

#[test]
fn judgment_bottom_draw_and_reshuffle_consume_only_known_faces() {
    let mut g = fixture(WuZhugeLiang, WuLuXun);
    let (top, bottom, unknown) = (id(Shan), id(Tao), id(Jiu));
    g.deck = vec![bottom, unknown, top];
    g.trash = vec![id(Sha), id(Huogong)];
    g.p[0].state.known_top = vec![top];
    g.p[0].state.known_bottom = vec![bottom];
    // A judgment takes the top card without putting it in a hand.
    assert_eq!(g.take(1), vec![top]);
    assert!(g.p[0].state.known_top.is_empty());
    g.draw(1, 3);
    assert!(g.p[0].state.known_bottom.is_empty());
    assert_eq!(g.p[0].state.tracked_draws, vec![bottom]);
    assert_eq!(g.p[1].hand[..2], [unknown, bottom]);
    assert!(g.trash.is_empty());
}

#[test]
fn exchange_invalidates_deck_order_only_when_cards_are_inserted() {
    let mut g = fixture(WuLuXun, WuZhugeLiang);
    let payment = id(Jiu);
    give(&mut g, 0, payment);
    // The refill draws two from the top even when Lu exchanges zero.
    g.p[1].state.known_top = g.deck.iter().rev().take(3).copied().collect();
    g.p[1].state.known_bottom = vec![g.deck[0]];
    let mut skip = g.clone();
    for (game, pay) in [(&mut g, true), (&mut skip, false)] {
        game.stack.push(Frame::SkillStep(skills::Step::Xiongmu(0)));
        game.advance();
        choose(game, Exchange, None);
        if pay {
            choose(game, Pick, Some(payment));
        }
        choose(game, Confirm, None);
        assert_eq!(game.p[1].state.tracked_draws.len(), if pay { 0 } else { 2 });
        assert_eq!(game.p[1].state.known_top.is_empty(), pay);
        assert_eq!(game.p[1].state.known_bottom.is_empty(), pay);
    }
}

#[test]
fn copied_guanshi_can_pay_for_equipped_guanshi() {
    check_guanshi_payment(false);
}

#[test]
fn original_guanshi_can_pay_for_equipped_copy() {
    check_guanshi_payment(true);
}

fn check_guanshi_payment(equip_copy: bool) {
    let mut g = fixture(WuZhugeLiang, WuLuXun);
    let (axe, sha, other, shan) = (id(Guanshi), id(Sha), id(Jiu), id(Shan));
    g.deck.retain(|&j| j != axe);
    let copy = cards::duplicate(axe, 0);
    let (equipped, payment) = if equip_copy { (copy, axe) } else { (axe, copy) };
    g.p[0].equip.push(equipped);
    g.p[0].state.copied = true;
    give(&mut g, 0, sha);
    g.p[0].hand.push(payment);
    give(&mut g, 0, other);
    give(&mut g, 1, shan);
    // Keep > 3 cards after dodging so Xiongmu does not reduce the hit to 0.
    for k in [Tao, Wuzhong, Shunshou, Guohe] {
        give(&mut g, 1, id(k));
    }
    g.advance();

    let mut rendered = g.clone();
    let mut pick = |game: &mut Game, verb: Verb, card_id: Option<Id>| {
        let j = game
            .legal
            .iter()
            .position(|x| x.verb == verb && x.id == card_id)
            .unwrap_or_else(|| panic!("{verb:?} {card_id:?} not in {:?}", game.legal));
        game.step(j).unwrap();
        let rj = rendered
            .legal
            .iter()
            .position(|x| x.verb == verb && x.id == card_id)
            .unwrap();
        rendered.render_step(rj).unwrap();
    };

    pick(&mut g, Play, Some(sha));
    pick(&mut g, Respond, Some(shan));
    pick(&mut g, Activate, None);
    let opts: Vec<_> = g.legal.iter().map(|x| (x.verb, x.id)).collect();
    assert_eq!(opts.len(), 2);
    assert!(opts.contains(&(Pick, Some(payment))));
    assert!(opts.contains(&(Pick, Some(other))));

    let order = if equip_copy { [other, payment] } else { [payment, other] };
    pick(&mut g, Pick, Some(order[0]));
    assert_eq!(g.legal.len(), 1);
    pick(&mut g, Pick, Some(order[1]));
    assert_eq!(g.p[1].hp, 2);
    assert_eq!(g.p[0].equip, vec![equipped]);
    assert!(g.trash.contains(&payment) && g.trash.contains(&other));
    assert_eq!(g.snapshot(), rendered.snapshot());
}

#[test]
fn axe_cost_cannot_be_started_or_committed_with_one_payment() {
    let mut g = fixture(WuZhugeLiang, Blank);
    let axe = id(Guanshi);
    g.deck.retain(|&j| j != axe);
    g.p[0].equip.push(axe);
    give(&mut g, 0, id(Sha));
    give(&mut g, 0, id(Jiu));
    give(&mut g, 1, id(Shan));
    g.advance();
    choose(&mut g, Play, Some(id(Sha)));
    choose(&mut g, Respond, Some(id(Shan)));
    assert!(!g.legal.iter().any(|x| x.verb == Activate));
    let before = g.p[1].hp;
    let hit = Hit { from: 0, to: 1, n: 1, nature: 0, slash: true,
                    black: false, chain: false, judged: false };
    g.legal.clear();
    g.selected.push(id(Jiu));
    g.stack.push(Frame::Resolve(Effect::Cost(hit)));
    g.advance();
    assert!(g.selected.is_empty());
    assert_eq!(g.p[0].hand, vec![id(Jiu)]);
    assert_eq!(g.p[1].hp, before);
}

fn hidden_copy_pair() -> (Game, Id, Id) {
    let mut g = fixture(General::SunJian, WuZhugeLiang);
    let base = id(Tao);
    let copy = cards::duplicate(base, 1);
    give(&mut g, 1, base);
    give(&mut g, 1, id(Shan));
    g.advance();
    g.p[1].state.copied = true;
    g.p[1].state.copy_face = Some(copy);
    g.p[1].hand.push(copy);
    (g, base, copy)
}

#[test]
fn anonymous_discard_and_recycle_are_indistinguishable() {
    let (g, base, copy) = hidden_copy_pair();
    let mut x = g.clone();
    let mut y = g;
    for (w, id) in [(&mut x, base), (&mut y, copy)] {
        w.emit("discard", 1, 1, Some(id), 1);
        w.drop_card(1, id);
    }
    for recycled in [false, true] {
        if recycled {
            for w in [&mut x, &mut y] {
                w.deck.append(&mut w.trash);
                w.phase.reshuffles += 1;
            }
        }
        let mut choices = std::collections::HashSet::new();
        for seed in 0..64 {
            let a = x.sample_world(seed).unwrap();
            let b = y.sample_world(seed).unwrap();
            assert_eq!(a.snapshot(), b.snapshot(), "recycled={recycled}, seed={seed}");
            let sampled = a.p[1].state.copy_face.unwrap();
            choices.insert(cards::catalogue().face(sampled));
            let ids = a.deck.iter().chain(&a.trash).chain(&a.p[1].hand);
            assert_eq!(ids.clone().filter(|&&i| i == sampled).count(), 1);
            assert_eq!(ids.clone().count(), ids.collect::<std::collections::HashSet<_>>().len());
        }
        assert!(choices.len() > 16);
    }
}

#[test]
fn public_face_without_a_known_location_can_be_in_either_zone() {
    let (mut x, base, copy) = hidden_copy_pair();
    x.p[1].state.reclaimed = Some(copy);
    x.public.known[1].push(copy);
    let mut y = x.clone();
    for (g, id) in [(&mut x, base), (&mut y, copy)] {
        g.emit("discard", 1, 1, Some(id), 1);
        g.drop_card(1, id);
        assert_eq!(g.known_hand(1).count(), 0);
    }
    let mut places = [false; 2];
    for seed in 0..64 {
        let a = x.sample_world(seed).unwrap();
        let b = y.sample_world(seed).unwrap();
        assert_eq!(a.snapshot(), b.snapshot());
        let c = a.p[1].state.reclaimed.unwrap();
        assert_eq!(cards::catalogue().face(c), cards::catalogue().face(base));
        assert_ne!(a.trash.contains(&c), a.p[1].hand.contains(&c));
        places[usize::from(a.trash.contains(&c))] = true;
    }
    assert_eq!(places, [true, true]);
}

#[test]
fn anonymous_reveal_cannot_identify_the_physical_copy() {
    let (mut x, base, copy) = hidden_copy_pair();
    let mut y = x.clone();
    for (g, id) in [(&mut x, base), (&mut y, copy)] {
        g.emit("reveal", 1, 0, Some(id), 1);
        g.reveal_hand_card(1, id);
    }
    for seed in 0..24 {
        let a = x.sample_world(seed).unwrap();
        let b = y.sample_world(seed).unwrap();
        assert_eq!(a.snapshot(), b.snapshot());
        assert_eq!(a.known_hand(1).count(), 1);
        assert!(a.known_hand(1).all(|id| a.p[1].hand.contains(id)));
    }
}

#[test]
fn anonymous_copy_prior_includes_faces_outside_hidden_pool() {
    let (mut g, _, _) = hidden_copy_pair();
    let mut wanted = std::collections::HashSet::new();
    for (i, kind) in [Baiyin, Lebu, Juedou, Wuzhong].into_iter().enumerate() {
        let c = id(kind);
        g.deck.retain(|&j| j != c);
        match i {
            0 => g.p[0].equip.push(c),
            1 => g.p[0].judge.push(c),
            2 => g.trash.push(c),
            _ => g.p[0].hand.push(c),
        }
        wanted.insert(cards::catalogue().face(c));
    }
    for seed in 0..4096 {
        let w = g.sample_world(seed).unwrap();
        let c = w.p[1].state.copy_face.unwrap();
        wanted.remove(&cards::catalogue().face(c));
        assert!((c as usize % cards::PACK) < cards::DEAL_SIZE);
        if wanted.is_empty() { break; }
    }
    assert!(wanted.is_empty(), "missing printed faces {wanted:?}");
}

#[test]
fn excess_and_public_returns_constrain_copy_identity() {
    let (mut g, base, copy) = hidden_copy_pair();
    // Use a face with exactly one physical base card.
    let single = id(Baiyin);
    g.deck.retain(|&c| c != single);
    g.deck.push(base);
    g.p[1].hand.retain(|&c| c != base && c != copy);
    let extra = cards::duplicate(single, 1);
    g.p[1].state.copy_face = Some(extra);
    g.trash.extend([single, extra]);
    for seed in 0..32 {
        let w = g.sample_world(seed).unwrap();
        assert_eq!(w.p[1].state.copy_face, Some(extra));
        assert!(w.trash.contains(&single) && w.trash.contains(&extra));
    }
    g.trash.clear();
    g.deck.push(single);
    g.p[1].hand.push(extra);
    g.p[1].state.blocked = Some(extra);
    g.p[1].state.reclaimed = Some(extra);
    g.public.known[1].push(extra);
    for seed in 0..16 {
        let w = g.sample_world(seed).unwrap();
        assert!(w.p[1].hand.contains(&extra));
        assert_eq!(w.p[1].state.reclaimed, w.p[1].state.blocked);
        assert!(w.known_hand(1).any(|&x| x == extra));
    }
}

#[test]
fn anonymous_pending_use_keeps_stack_and_public_references_consistent() {
    let (mut x, base, copy) = hidden_copy_pair();
    let mut y = x.clone();
    for (g, id) in [(&mut x, base), (&mut y, copy)] {
        g.remove(1, id);
        g.table.push(id);
        g.public.opened.push((4, 1, 1, Some(id), 0));
        g.emit("play", 1, 1, Some(id), 0);
        g.p[1].state.boost = Some((id, 1));
        g.stack.insert(0, Resolve(Effect::FinishBy(1, id)));
    }
    for seed in 0..32 {
        let a = x.sample_world(seed).unwrap();
        let b = y.sample_world(seed).unwrap();
        assert_eq!(a.snapshot(), b.snapshot());
        let seen = a.table[0];
        assert_eq!(a.public.opened[0].3, Some(seen));
        assert_eq!(a.p[1].state.boost, Some((seen, 1)));
        assert!(matches!(a.stack[0], Resolve(Effect::FinishBy(1, id)) if id == seen));
    }
}

#[test]
fn balance_requires_cards_commits_once_and_resets_next_turn() {
    let mut g = fixture(General::SunQuan, Blank);
    g.advance();
    assert!(!g.legal.iter().any(|x| x.verb == Invoke));
    g.legal.clear();
    let (hand, gear, judge, stash) = (id(Shan), id(Baiyin), id(Lebu), id(Sha));
    give(&mut g, 0, hand);
    g.deck.retain(|&i| ![gear, judge, stash].contains(&i));
    g.p[0].hp = 3;
    g.p[0].equip.push(gear);
    g.p[0].judge.push(judge);
    g.p[0].stash.push(stash);
    g.public.known[0].push(hand);
    g.advance();
    choose(&mut g, Invoke, None);
    assert_eq!(g.legal.iter().map(|x| x.id).collect::<Vec<_>>(), [Some(hand), Some(gear)]);
    choose(&mut g, Pick, Some(hand));
    assert!(g.public.history.is_empty());
    assert_eq!(g.skill_request().unwrap().choice, Choice::PickMany);
    assert!(!g.legal.iter().any(|x| x.id == Some(hand)));
    let mut copy = Game::restore(&g.snapshot()).unwrap();
    for game in [&mut g, &mut copy] {
        choose(game, Pick, Some(gear));
        assert_eq!(game.legal.len(), 1);
        choose(game, Confirm, None);
        assert_eq!(game.trash, [hand, gear]);
        assert!(game.known_hand(0).next().is_none());
        assert_eq!((game.p[0].hp, game.p[0].hand.len()), (4, 2));
        assert_eq!(game.p[0].judge, [judge]);
        assert_eq!(game.p[0].stash, [stash]);
        assert_eq!(Skill::Zhiheng.flags(game, 0), [1, 0, 0]);
        assert!(!game.legal.iter().any(|x| x.verb == Invoke));
        game.turn_start_skills();
        game.legal.clear();
        game.advance();
        assert!(game.legal.iter().any(|x| x.skill == Some(Skill::Zhiheng)));
    }
    assert_eq!(g.snapshot(), copy.snapshot());
}

#[test]
fn yingzi_is_optional_before_draw_and_respects_skipped_phases_and_camp() {
    for seat in [0, 1] {
        let mut g = Game::duel(42, seat, 4, General::Yingzi4, General::SunQuan);
        if seat == 1 {
            choose(&mut g, Pass, None);
            while g.actor == 0 {
                let first = g.legal[0];
                choose(&mut g, first.verb, first.id);
            }
        }
        assert_eq!(g.p[seat].hand.len(), 4);
        let r = g.skill_request().unwrap();
        assert_eq!((r.skill, r.choice, r.amount), (Skill::Yingzi, Choice::Invoke, 1));
        let mut skip = g.clone();
        choose(&mut skip, Pass, None);
        assert_eq!(skip.p[seat].hand.len(), 6);
        choose(&mut g, Invoke, None);
        assert_eq!(g.p[seat].hand.len(), 7);
        assert_eq!(g.hand_limit(seat), 4);
        assert!(g.skill_request().is_none());
        g.draw(seat, 2);
        assert!(g.skill_request().is_none());
    }
    let mut g = fixture(General::Yingzi4, Blank);
    g.phase.skip_draw = true;
    g.stack.push(Draw);
    g.advance();
    assert!(g.p[0].hand.is_empty() && g.skill_request().is_none());
    g.phase.skip_draw = false;
    g.camp = Some(0);
    g.legal.clear();
    g.stack.push(Draw);
    g.advance();
    choose(&mut g, Invoke, None);
    assert_eq!(g.p[0].hand.len(), 4);
}
