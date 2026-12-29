//! Training only. No raw IDs, random state, future shuffles or legal options.
use crate::{
    engine::{
        cards::{card, Id, PACK},
        Game,
    },
    Pool,
};

type Row = [i32; 16];

fn face(zone: i32, seat: i32, id: Id, depth: i32) -> Row {
    let c = card(id);
    [
        zone,
        seat,
        c.kind as i32 + 1,
        c.suit as i32 + 1,
        c.rank as i32,
        c.category as i32 + 1,
        c.slot as i32,
        c.red() as i32,
        depth,
        0,
        0,
        c.range as i32,
        depth,
        0,
        0,
        0,
    ]
}

fn rows(g: &Game, k: usize) -> Vec<Row> {
    let other = 1 - g.actor;
    let p = &g.p[other];
    let mut out = Vec::with_capacity(p.hand.len() + p.stash.len() + k + 2);
    for &id in &p.hand {
        if !g.known_hand(other).any(|&known| known == id) {
            out.push(face(19, 2, id, 0));
        }
    }
    for &id in &p.stash {
        out.push(face(20, 2, id, 0));
    }
    for (j, &id) in g.deck.iter().rev().take(k).enumerate() {
        out.push(face(21, 0, id, j as i32 + 1));
    }
    let state = &p.state;
    if let Some(id) = state.copy_face.filter(|_| state.reclaimed.is_none()) {
        out.push(face(22, 2, id, 0));
    }
    let mut memory = [0; 16];
    memory[0..2].copy_from_slice(&[23, 2]);
    memory[8..10].copy_from_slice(&[
        state.known_top.len() as i32,
        state.known_bottom.len() as i32,
    ]);
    out.push(memory);
    out
}

/// Returns (maximum rows, little-endian i32 [batch, maximum rows, 16]).
pub fn packed(pool: &Pool, ids: &[usize], k: usize) -> Result<(usize, Vec<u8>), &'static str> {
    if ids.is_empty() || ids.len() > 256 || k > PACK + 2 {
        return Err("invalid privileged batch");
    }
    let batch = ids
        .iter()
        .map(|&id| {
            pool.0
                .get(id)
                .map(|g| rows(g, k))
                .ok_or("invalid table index")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let n = batch.iter().map(Vec::len).max().unwrap();
    let mut data = Vec::with_capacity(n * ids.len() * 64);
    for rows in batch {
        let end = data.len() + n * 64;
        for word in rows.into_iter().flatten() {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data.resize(end, 0);
    }
    Ok((n, data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{
            cards::{catalogue, duplicate},
            General, ResultCode, PUBLIC_EVENT_WINDOW,
        },
        view,
    };

    #[test]
    fn indistinguishable_prints_never_enter_either_transport_as_ids() {
        let cat = catalogue();
        for seed in 0..500 {
            let g = Game::with_hero(seed, 0, 4, General::ShenGanNing);
            for &old in &g.p[g.actor].hand {
                if !g.legal.iter().any(|a| a.id == Some(old)) {
                    continue;
                }
                let Some(idx) = g.deck.iter().position(|&id| cat.face(id) == cat.face(old)) else {
                    continue;
                };
                let mut copy = g.clone();
                let new = std::mem::replace(&mut copy.deck[idx], old);
                let hand = &mut copy.p[g.actor].hand;
                let pos = hand.iter().position(|&id| id == old).unwrap();
                hand[pos] = new;
                for action in &mut copy.legal {
                    if action.id == Some(old) {
                        action.id = Some(new);
                    }
                }
                assert_ne!(g.snapshot(), copy.snapshot());
                let pool = Pool(vec![g, copy]);
                assert_eq!(
                    view::packed_visible(&pool, &[0]),
                    view::packed_visible(&pool, &[1])
                );
                assert_eq!(
                    view::recent_public_events(&pool, &[0]),
                    view::recent_public_events(&pool, &[1])
                );
                assert_eq!(packed(&pool, &[0], PACK), packed(&pool, &[1], PACK));
                return;
            }
        }
        panic!("no duplicate legal source in the seed set");
    }

    #[test]
    fn hidden_information_changes_only_the_training_projection() {
        for seat in 0..2 {
            let mut g = Game::duel(113, seat, 4, General::ShenGanNing, General::SunJian);
            let b = 1 - g.actor;
            let seen = g.p[b].hand[0];
            g.public.known[b].push(seen);
            g.p[b].stash.push(g.deck.remove(0));
            g.p[b].state.copied = true;
            g.p[b].state.copy_face = Some(duplicate(g.p[b].hand[1], b));
            let mut altered = g.clone();
            std::mem::swap(&mut altered.p[b].hand[1], &mut altered.deck[0]);
            std::mem::swap(&mut altered.p[b].stash[0], &mut altered.deck[1]);
            altered.deck.reverse();
            altered.p[b].state.copy_face = Some(duplicate(altered.p[b].hand[2], b));
            altered.p[b].state.known_top = vec![*altered.deck.last().unwrap()];
            let r = rows(&g, 8);
            assert_eq!(
                r.iter().filter(|x| x[0] == 19).count(),
                g.p[b].hand.len() - 1
            );
            assert_eq!(r.iter().filter(|x| x[0] == 20).count(), 1);
            assert_eq!(r.iter().filter(|x| x[0] == 22).count(), 1);
            for (depth, (row, &id)) in r
                .iter()
                .filter(|x| x[0] == 21)
                .zip(g.deck.iter().rev())
                .enumerate()
            {
                assert_eq!(row[8], depth as i32 + 1);
                assert_eq!(&row[2..5], &catalogue().faces[catalogue().face(id)][..3]);
            }
            assert_eq!(r.iter().filter(|x| x[0] == 21).count(), 8);
            let pool = Pool(vec![g, altered]);
            assert_eq!(
                view::packed_visible(&pool, &[0]),
                view::packed_visible(&pool, &[1])
            );
            assert_eq!(
                view::recent_public_events(&pool, &[0]),
                view::recent_public_events(&pool, &[1])
            );
            assert_ne!(packed(&pool, &[0], 8), packed(&pool, &[1], 8));
            assert!(packed(&pool, &[2], 8).is_err());
        }
    }

    #[test]
    fn public_window_is_bounded_redacted_and_not_serialized() {
        let mut pool = Pool::new(vec![(22, 0, 10000)]).unwrap();
        let g = &mut pool.0[0];
        for i in 0..1000 {
            if g.public.clock > 100 || g.result.is_some() {
                break;
            }
            g.step((i * 61 + 1) % g.legal.len()).unwrap();
        }
        assert_eq!(g.public.recent.len(), PUBLIC_EVENT_WINDOW);
        assert!(g
            .public
            .recent
            .iter()
            .all(|x| !matches!(x.0, 2 | 12) || x.3.is_none()));
        let short: Vec<_> = view::rows(g)
            .0
            .into_iter()
            .filter(|x| x[0] == 14)
            .take(8)
            .flatten()
            .flat_map(i32::to_le_bytes)
            .collect();
        let bytes = view::recent_public_events(&pool, &[0]).unwrap();
        assert_eq!(bytes.len(), 64 * PUBLIC_EVENT_WINDOW);
        assert_eq!(short, &bytes[..8 * 64]);
        let g = &mut pool.0[0];
        let snapshots = (g.snapshot_v1(), g.snapshot_v3(), g.snapshot());
        g.public.recent.clear();
        assert_eq!(snapshots, (g.snapshot_v1(), g.snapshot_v3(), g.snapshot()));
        g.result = Some(ResultCode::Cutoff);
        g.legal.clear();
        let (n, _, _) = view::packed_bootstrap(&pool, &[0]).unwrap();
        assert!(n >= view::rows(&pool.0[0]).0.len() + view::face_page_count());
    }
}
