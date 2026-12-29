use super::*;
#[test]
fn opening() {
    let mut g = Game::new(42, 0, 10000);
    assert_eq!(g.p[0].hand.len(), 4);
    assert_eq!(g.legal.len(), 3);
    let s = g.snapshot();
    assert!(g.step(3).is_err());
    assert_eq!(s, g.snapshot());
    g.step(2).unwrap();
    assert_eq!(g.p[1].hand.len(), 0);
    assert_eq!(g.trash.len(), 5);
    assert_eq!(g.p[0].hand.len(), 6);
}
#[test]
fn simultaneous() {
    let mut g = Game::new(10, 0, 100);
    g.draw(1, 4);
    g.step(2).unwrap();
    assert_eq!(g.actor, 1);
    for _ in 0..5 {
        g.step(0).unwrap();
        assert_eq!(g.p[1].hand.len(), 9)
    }
    g.step(0).unwrap();
    assert_eq!(g.p[1].hand.len(), 3)
}
#[test]
fn replay() {
    let mut g = Game::new(17, 1, 10);
    for _ in 0..200 {
        if g.result.is_some() {
            break;
        }
        let mut copy = Game::restore(&g.snapshot()).unwrap();
        g.step(0).unwrap();
        copy.step(0).unwrap();
        assert_eq!(g.snapshot(), copy.snapshot())
    }
}
#[test]
fn deck_exhaustion() {
    let mut g = Game::new(9, 0, 10000);
    g.draw(0, cards::DEAL_SIZE - 8 + 1);
    assert_eq!(g.result, Some(ResultCode::Draw));
    assert_eq!(g.deck.len(), cards::DEAL_SIZE - 8)
}
fn conserved(g: &Game) {
    let mut ids = [0u8; cards::DEAL_SIZE];
    for i in g
        .deck
        .iter()
        .chain(&g.trash)
        .chain(&g.table)
        .chain(&g.harvest)
        .chain(g.p.iter().flat_map(|p| {
            p.hand
                .iter()
                .chain(&p.stash)
                .chain(&p.equip)
                .chain(&p.judge)
        }))
    {
        ids[*i as usize] += 1
    }
    assert_eq!(ids, [1; cards::DEAL_SIZE]);
    for (p, known) in g.p.iter().zip(&g.public.known) {
        for (j, i) in known.iter().enumerate() {
            assert!(p.hand.contains(i) && !known[..j].contains(i));
        }
    }
}
#[test]
fn random_games() {
    for seed in 0..100 {
        let mut g = Game::new(
            seed,
            seed as usize % 2,
            if seed % 3 == 0 { 10000 } else { 10 },
        );
        let mut x = seed;
        for _ in 0..5000 {
            conserved(&g);
            if g.result.is_some() {
                break;
            }
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            g.step((x >> 32) as usize % g.legal.len()).unwrap()
        }
        assert!(g.result.is_some(), "{seed}");
    }
}
fn id(k: Kind) -> Id {
    (0..161).find(|&i| card(i).kind == k).unwrap()
}
fn scenario(f: Frame) -> Game {
    let mut g = Game::new(1, 0, 10);
    for p in &mut g.p {
        p.hand.clear()
    }
    g.legal.clear();
    g.stack = vec![PlayPhase, f];
    g
}
#[test]
fn reveal_after_discarding_an_identical_known_copy() {
    // IDs 1 and 2 both show the same face. Reveal the survivor after discarding either.
    for discard in 0..2 {
        let mut g = scenario(Resolve(Effect::Reveal(1)));
        g.deck = (3..cards::DEAL_SIZE as Id).collect();
        g.p[0].hand.push(0); // matching suit, so Burn needs a decision
        g.p[1].hand = vec![1, 2];
        g.public.known[1] = g.p[1].hand.clone();
        g.stack.push(Select(1, true));
        g.advance();
        let mut rendered = g.clone();
        for choice in [discard, 0] {
            g.step(choice).unwrap();
            rendered.render_step(choice).unwrap();
            assert_eq!(g.snapshot(), rendered.snapshot());
        }
        assert_eq!(g.actor, 0);
        let sampled = g.sample_world(17).unwrap();
        conserved(&sampled);
        assert_eq!(g.public.known[1], g.p[1].hand);
        assert_eq!(sampled.p[1].hand, g.p[1].hand);
    }
}

#[test]
fn hidden_copy_leaving_does_not_prove_the_known_copy_remains() {
    let mut g = scenario(PlayPhase);
    g.p[1].hand = vec![1, 2];
    g.public.known[1].push(1);
    g.drop_card(1, 2);
    assert!(g.public.known[1].is_empty());
}

#[test]
fn rescue_and_chain() {
    let mut g = scenario(Resolve(Effect::Hurt(Hit {
        from: 0,
        to: 1,
        n: 1,
        nature: 1,
        black: false,
        slash: false,
        chain: false,
        judged: false,
    })));
    g.p[1].hp = 2;
    g.p[1].equip.push(id(Tengjia));
    g.p[1].hand.push(id(Jiu));
    g.p[1].chained = true;
    g.p[0].chained = true;
    g.advance();
    assert_eq!(g.actor, 1);
    assert_eq!(g.p[1].hp, 0);
    assert_eq!(g.p[0].hp, 4);
    g.step(1).unwrap();
    assert_eq!(g.p[0].hp, 2);
    assert_eq!(g.p[1].hp, 1);
    assert!(!g.p.iter().any(|p| p.chained))
}
#[test]
fn counter_chain() {
    let i = id(Wuzhong);
    let mut g = scenario(Resolve(Effect::Null(i, 0, 0, 0, false)));
    for (p, j) in
        g.p.iter_mut()
            .zip((0..161).filter(|&j| card(j).kind == Wuxie))
    {
        p.hand.push(j)
    }
    g.advance();
    g.step(1).unwrap();
    g.step(1).unwrap();
    assert_eq!(g.p[0].hand.len(), 2)
}
#[test]
fn treasure() {
    let mut g = scenario(Resolve(Effect::Give));
    g.p[0].equip.push(160);
    g.p[0].stash.push(id(Tao));
    g.advance();
    g.step(1).unwrap();
    assert_eq!(g.p[1].stash, [id(Tao)]);
    g.drop_card(1, 160);
    assert!(g.p[1].stash.is_empty());
    assert!(g.trash.contains(&id(Tao)))
}
#[test]
fn delayed_lifo() {
    let mut g = scenario(Judge);
    g.p[0].judge = vec![id(Lebu), id(Bingliang)];
    g.deck = vec![(0..161).find(|&i| card(i).suit == 2).unwrap(), id(Shan)];
    g.advance();
    assert_eq!(g.trash[1], id(Bingliang));
    assert_eq!(g.trash[3], id(Lebu))
}
#[test]
fn silver_lion() {
    let mut g = scenario(Select(2, true));
    g.p[1].hp = 5;
    g.p[1].equip.push(id(Baiyin));
    g.p[1].hand = vec![id(Sha), id(Shan)];
    g.advance();
    g.step(2).unwrap();
    assert_eq!(g.p[1].hp, 5);
    g.step(0).unwrap();
    assert_eq!(g.p[1].hp, 6)
}

#[test]
fn armor_and_sword() {
    for sword in [false, true] {
        let mut g = scenario(Resolve(Effect::Attack(Hit {
            from: 0,
            to: 1,
            n: 1,
            nature: 1,
            black: false,
            slash: true,
            chain: false,
            judged: false,
        })));
        g.p[1].equip.push(id(Tengjia));
        if sword {
            g.p[0].equip.push(id(Qinggang))
        }
        g.advance();
        assert_eq!(g.p[1].hp, if sword { 9 } else { 8 })
    }
}
#[test]
fn last_hand_muniu_response() {
    let mut g = scenario(Resolve(Effect::Dodge(Hit {
        from: 0,
        to: 1,
        n: 1,
        nature: 0,
        black: false,
        slash: true,
        chain: false,
        judged: false,
    })));
    g.p[1].equip.push(160);
    g.p[1].stash.push(id(Shan));
    g.advance();
    assert_eq!(g.legal[1].id, Some(id(Shan)));
    g.step(1).unwrap();
    assert_eq!(g.p[1].hp, 10);
    assert!(g.p[1].stash.is_empty())
}
#[test]
fn exhaustion_preserves_top() {
    let mut g = Game::new(4, 0, 10);
    g.deck = vec![5];
    g.trash = vec![7, 9, 8];
    let cards = g.take(3);
    assert_eq!(cards[0], 5);
    assert_eq!(g.deck.len(), 1);
    assert!(g.trash.is_empty())
}
#[test]
fn delayed_negated_lightning() {
    let mut g = scenario(Judge);
    g.p[0].judge.push(id(Shandian));
    g.p[0].hand.push(id(Wuxie));
    g.advance();
    g.step(1).unwrap();
    assert_eq!(g.p[1].judge, vec![id(Shandian)]);
    assert_eq!(g.p[0].hp, 4)
}
#[test]
fn long_cutoff_is_not_draw() {
    let mut g = Game::new(88, 0, 10000);
    let mut decisions = 0;
    while g.result.is_none() && decisions < 100000 {
        let pick = if matches!(g.stack.last(), Some(Yinghun)) {
            2
        } else {
            0
        };
        g.step(pick).unwrap();
        decisions += 1
    }
    assert!(decisions > 10000);
    assert_eq!(g.result, Some(ResultCode::Cutoff))
}

#[test]
fn regenerate_after_hidden_permutation() {
    for seed in 0..128 {
        let mut g = Game::new(seed, 0, 10000);
        g.step(0).unwrap();
        let a = g.actor;
        let mut copy = g.clone();
        copy.deck.reverse();
        std::mem::swap(&mut copy.p[1 - a].hand[0], &mut copy.deck[0]);
        copy.legal.clear();
        copy.prepare(*g.stack.last().unwrap());
        assert_eq!(copy.legal, g.legal);
        assert_eq!(copy.public.history, g.public.history);
    }
}

fn choose(g: &mut Game, verb: Verb) {
    let i = g.legal.iter().position(|x| x.verb == verb).unwrap();
    g.step(i).unwrap()
}

#[test]
fn camp_follows_mark_and_raids_only_hand() {
    let mut g = Game::with_hero(42, 0, 10000, General::ShenGanNing);
    assert_eq!((g.p[0].hp, g.p[0].max, g.p[0].hand.len()), (3, 6, 7));
    assert_eq!(g.camp, Some(0));
    assert_eq!(g.hand_limit(0), 4);
    choose(&mut g, Pass);
    for _ in 0..3 {
        choose(&mut g, Pick)
    }
    choose(&mut g, GiveCamp);
    assert_eq!(g.camp, Some(1));
    assert_eq!(g.hand_limit(1), 10001);
    assert_eq!(g.p[1].hand.len(), 7);
    let hand = g.p[1].hand.clone();
    choose(&mut g, Pass);
    assert_eq!(g.camp, Some(0));
    assert_eq!(g.p[0].hand.len(), 4 + 7 + 3);
    assert_eq!(g.public.known[0], hand);
    assert!(g.p[1].hand.is_empty());
    assert!(!g.can_inspect(0));
    conserved(&g);
    for seat in 0..2 {
        g.turn = seat;
        g.camp = Some(seat);
        g.p[seat].hand = vec![id(Sha)];
        for count in 0..3 {
            g.phase.slashes = count;
            g.legal.clear();
            g.play_options();
            assert_eq!(g.legal.iter().any(|x| x.verb == Play), count < 2);
        }
    }
}

#[test]
fn poxi_all_costs_and_cancel() {
    for own in 0..=4 {
        let mut g = Game::with_hero(1, 0, 10, General::ShenGanNing);
        // A fixed suit on each side, plus an extra target and four spare cards.
        g.deck = (0..cards::DEAL_SIZE as Id).collect();
        for p in &mut g.p {
            p.hand.clear();
        }
        for suit in 0..4 {
            let j = g.deck.iter().position(|&i| card(i).suit == suit).unwrap();
            g.p[usize::from(suit >= own)].hand.push(g.deck.remove(j));
        }
        g.draw(1, 1);
        g.draw(0, 4);
        choose(&mut g, Inspect);
        assert_eq!(g.public.known[1], g.p[1].hand);
        let mut canceled = g.clone();
        choose(&mut canceled, Pick);
        choose(&mut canceled, Pass);
        assert!(canceled.phase.poxi_used && canceled.selected.is_empty());
        assert!(canceled.trash.is_empty() && !canceled.can_inspect(0));
        for suit in 0..4 {
            let j = g
                .legal
                .iter()
                .position(|x| {
                    x.target == usize::from(suit >= own)
                        && x.id.is_some_and(|i| card(i).suit == suit)
                })
                .unwrap();
            assert!(g.trash.is_empty());
            let mut copy = Game::restore(&g.snapshot()).unwrap();
            copy.step(j).unwrap();
            g.render_step(j).unwrap();
            assert_eq!(g.snapshot(), copy.snapshot());
            if suit < 3 {
                assert!(!g
                    .legal
                    .iter()
                    .any(|x| x.id.is_some_and(|i| card(i).suit == suit)));
            }
        }
        conserved(&g);
        assert_eq!(g.trash.len(), 4);
        assert_eq!(g.p[1].hand.len(), 1);
        assert_eq!(g.p[0].max, if own == 0 { 5 } else { 6 });
        assert_eq!(g.p[0].hp, if own == 3 { 4 } else { 3 });
        assert_eq!(g.p[0].hand.len(), if own == 4 { 8 } else { 4 });
        assert_eq!(g.phase.poxi_penalty, own == 1);
        if own == 1 {
            assert_eq!(g.hand_limit(0), 3);
            assert!(matches!(g.stack.last(), Some(Select(1, false))));
        }
    }
}
#[test]
fn public_memory_is_bounded_and_survives_long_private_sequences() {
    let mut g = Game::new(753, 0, 8);
    g.public = Default::default();
    g.emit("respond", 1, 1, None, 0);
    for _ in 0..4 {
        g.emit("play", 0, 1, None, 0);
    }
    assert_eq!(g.public.earlier_actions().count(), 0);
    for _ in 0..10 {
        g.emit("draw", 0, 0, None, 1);
    }
    assert_eq!(g.public.history.len(), 8);
    assert_eq!(g.public.responses, [0, 1]);
    let old: Vec<_> = g.public.earlier_actions().map(|(age, v)| (age, v.1)).collect();
    assert_eq!(old, [(10, 0), (11, 0), (12, 0), (14, 1)]);
    let copy = Game::restore(&g.snapshot()).unwrap();
    assert_eq!(copy.public.actions, g.public.actions);
    assert_eq!(copy.public.responses, g.public.responses);
    assert_eq!(copy.public.clock, g.public.clock);
}
