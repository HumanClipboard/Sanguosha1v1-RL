//! Only visible entities cross this boundary. Physical IDs are local references.
use super::{
    engine::{
        cards::{card, catalogue, Id, DEAL_SIZE, PACK},
        Effect::*,
        skills::request::{Request, OLD_EVENTS}, Frame, Game, Verb, SKILL_EVENT, SKILL_TAG_BASE,
    },
    Pool,
};
type Row = [i32; 16];
fn pending(g: &Game, request: Option<Request>, legacy: bool) -> (i32, i32, i32, Option<Id>) {
    if g.result.is_some() {
        return (0, 0, 0, None);
    }
    if let Some(r) = request {
        if legacy {
            return (r.legacy_phase(), r.card_name.map_or(r.amount as i32, |k| k as i32 + 1), 0, None);
        }
        return (r.choice as i32, r.amount as i32, 0, None);
    }
    match g.stack.last() {
        Some(Frame::PlayPhase) => (2, 0, 0, None),
        Some(Frame::Select(n, s)) => (3, *n as i32, *s as i32, None),
        Some(Frame::Resolve(e)) => match *e {
            Null(i, t, _, _, c) => (4, (t == g.actor) as i32, c as i32, Some(i)),
            Move(_, _, s, n) => (5, n as i32, s as i32, None),
            Give => (6, 0, 0, None),
            Answer(_, _, i, j) => (7, j as i32, 0, Some(i)),
            Reveal(_) => (8, 0, 0, None),
            Burn(t, i) => (9, (t == g.actor) as i32, 0, Some(i)),
            Choose(_) => (10, 0, 0, None),
            Attack(h) | Dodge(h) | Axe(h) | Ice(h) | Horse(h) | Cost(h) => {
                let k = match e {
                    Attack(_) => 11,
                    Dodge(_) => 12,
                    Axe(_) => 13,
                    Ice(_) => 14,
                    Horse(_) => 15,
                    _ => 16,
                };
                (k, h.n, h.nature as i32 + 4 * h.black as i32, None)
            }
            Save(t, _, _) => (17, (t == g.actor) as i32, 0, None),
            Spear(_, r, i) => (18, r.map_or(0, |j| card(j).kind as i32 + 1), 0, i),
            _ => unreachable!(),
        },
        _ => (0, 0, 0, None),
    }
}
/// Legacy views 1–3 only. Public discard counts, independent of order and any hidden zones. Each
/// sparse page carries eight consecutive values, well below one row per card.
fn discard_rows(trash: &[Id], rows: &mut Vec<Row>) {
    if trash.is_empty() {
        return;
    }
    let mut kinds = [0; 64];
    let mut ranks = [0; 13];
    let mut suits = [0; 4];
    for &i in trash {
        let c = card(i);
        kinds[c.kind as usize] += 1;
        ranks[c.rank as usize - 1] += 1;
        suits[c.suit as usize] += 1;
    }
    for (axis, counts) in [(1, &kinds[..]), (2, &ranks[..]), (3, &suits[..])] {
        for (page, values) in counts.chunks(8).enumerate() {
            if values.iter().any(|&n| n != 0) {
                let mut row = [0; 16];
                row[..4].copy_from_slice(&[16, 0, axis, page as i32 + 1]);
                row[8..8 + values.len()].copy_from_slice(values);
                rows.push(row);
            }
        }
    }
}
// Nine transport pages for 144 public face bins. Each half-word holds
// five visible 3-bit counts. No inspection of the deck or an opponent's
// concealed zones is allowed, even for a "total remaining" counter.
fn face_pages(g: &Game, rows: &mut Vec<Row>) {
    let catalog = catalogue();
    let start = rows.len();
    for page in 0..catalog.faces.len().div_ceil(16) {
        let mut row = [0; 16];
        row[0] = 16;
        row[2] = page as i32 + 1;
        rows.push(row);
    }
    let mut add = |id: Id, zone: usize| {
        let f = catalog.face(id);
        let shift = 15 * (f % 2) + 3 * zone;
        let word = &mut rows[start + f / 16][8 + (f % 16) / 2];
        debug_assert!((*word >> shift) & 7 < 7);
        *word += 1 << shift;
    };
    let a = g.actor;
    let me = &g.p[a];
    let s = &me.state;
    for &i in &g.trash { add(i, 0); }
    for i in me.usable() { add(i, 1); }
    for &i in g.known_hand(1 - a) { add(i, 2); }
    for p in &g.p {
        for &i in p.equip.iter().chain(&p.judge) { add(i, 3); }
    }
    for &i in g.table.iter().chain(&g.harvest) { add(i, 3); }
    for &i in s.viewed.iter().chain(&s.top).chain(&s.bottom)
        .chain(&s.known_top).chain(&s.known_bottom) {
        add(i, 4);
    }
}

// Additional typed marks. Public names have no suit/rank. A copy's exact
// face is remembered by its creator, or by both seats after a public return.
fn marks(g: &Game, rows: &mut Vec<Row>) {
    for (side, seat) in [g.actor, 1 - g.actor].into_iter().enumerate() {
        let state = &g.p[seat].state;
        let who = side as i32 + 1;
        let mut used = state.qingshi_names;
        while used != 0 {
            let name = used.trailing_zeros() as i32 + 1;
            used &= used - 1;
            rows.push([17, who, 1, name, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        }
        if state.copied {
            let known = if side == 0 { state.copy_face.or(state.reclaimed) } else { state.reclaimed };
            let mut row = [17, who, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            if let Some(i) = known {
                let c = card(i);
                row[3..6].copy_from_slice(&[c.kind as i32 + 1, c.suit as i32 + 1, c.rank as i32]);
            }
            rows.push(row);
        }
    }
    let (rank, count) = g.hand_reserve(1 - g.actor);
    if count > 0 {
        rows.push([17, 2, 3, 0, 0, rank as i32, 0, 0, count as i32, 0, 0, 0, 0, 0, 0, 0]);
    }
}

// Whitelist already declared public continuations only. In particular, never
// serialize upcoming draws, unseen options, trigger checks or the raw stack.
fn continuations(g: &Game, rows: &mut Vec<Row>) {
    let seat = |s: usize| if s > 1 { 0 } else { 1 + (s != g.actor) as i32 };
    let mut depth = 0;
    for frame in g.stack.iter().rev().skip(1) {
        let Frame::Resolve(e) = frame else { continue };
        let mut row = [0; 16];
        row[0] = 18;
        match *e {
            Use(x) => {
                row[1..4].copy_from_slice(&[seat(g.turn), 2, seat(x.target)]);
                row[7] = x.mode as i32;
                if let Some(i) = x.id {
                    let c = card(i);
                    row[4..7].copy_from_slice(&[c.kind as i32 + 1, c.suit as i32 + 1, c.rank as i32]);
                }
            }
            Null(i, t, w, _, cancel) | Answer(w, t, i, cancel) => {
                let c = card(i);
                let request = if matches!(e, Null(..)) { 4 } else { 7 };
                row[1..8].copy_from_slice(&[seat(w), request, seat(t), c.kind as i32 + 1,
                    c.suit as i32 + 1, c.rank as i32, cancel as i32]);
                if let Null(_, _, _, passes, _) = *e { row[14] = passes as i32; }
            }
            Attack(h) | Dodge(h) | Axe(h) | Ice(h) | Horse(h) | Cost(h) | Hurt(h) => {
                let code = match e {
                    Attack(_) => 11, Dodge(_) => 12, Axe(_) => 13, Ice(_) => 14,
                    Horse(_) => 15, Cost(_) => 16, _ => 27,
                };
                row[1..4].copy_from_slice(&[seat(h.from), code, seat(h.to)]);
                row[7] = h.nature as i32;
                row[9..14].copy_from_slice(&[h.n, h.black as i32, h.slash as i32,
                    h.judged as i32, h.chain as i32]);
            }
            Save(t, w, passes) | Rescue(t, w, passes) => {
                row[1..4].copy_from_slice(&[seat(w), if matches!(e, Save(..)) { 17 } else { 28 }, seat(t)]);
                row[14] = passes as i32;
            }
            _ => continue,
        }
        depth += 1;
        row[8] = depth;
        rows.push(row);
    }
}

fn project_event(actor: usize, age: i32, v: &super::engine::PublicEvent, legacy: bool) -> Row {
    let relative = |s: usize| if s > 1 { 0 } else { 1 + (s != actor) as i32 };
    let skill = if v.0 >= SKILL_TAG_BASE {
        v.0 - SKILL_TAG_BASE
    } else if !legacy && matches!(v.0, 20..=33) {
        OLD_EVENTS.iter().find(|&&(tag, _)| tag == v.0).map_or(0, |&(_, s)| s.id())
    } else {
        0
    };
    let event = if skill > 0 { SKILL_EVENT } else { v.0 };
    let virtual_card = matches!(event, 35 | 36);
    // Action modes, named choices and material declarations are
    // categories. Actual amounts such as damage or draw count remain numeric.
    let choice = !legacy && matches!(v.0, 4..=8 | 12 | 27 | 34);
    let (name, suit, rank) = v.3.map_or((if virtual_card { v.4 } else { 0 }, 0, 0), |i| {
        let c = card(i);
        (c.kind as i32 + 1, c.suit as i32 + 1, c.rank as i32)
    });
    [
        14,
        relative(v.1),
        event,
        relative(v.2),
        name,
        suit,
        rank,
        if choice { v.4 } else { 0 },
        age,
        if virtual_card || choice { 0 } else { v.4 },
        skill,
        0,
        0,
        0,
        0,
        0,
    ]
}

/// Same redaction and relative seats as the v4 view. Newest first, then
/// zero padding. Do not infer passes from legal lists or hidden prompts.
pub fn recent_public_events(pool: &Pool, ids: &[usize]) -> Result<Vec<u8>, &'static str> {
    use super::engine::PUBLIC_EVENT_WINDOW;
    if ids.is_empty() || ids.len() > 256 {
        return Err("invalid event batch");
    }
    let mut data = Vec::with_capacity(ids.len() * PUBLIC_EVENT_WINDOW * 64);
    for &id in ids {
        let g = pool.0.get(id).ok_or("invalid table index")?;
        let end = data.len() + PUBLIC_EVENT_WINDOW * 64;
        for (age, event) in g.public.recent.iter().rev().enumerate() {
            for word in project_event(g.actor, age as i32, event, false) {
                data.extend_from_slice(&word.to_le_bytes());
            }
        }
        data.resize(end, 0);
    }
    Ok(data)
}

/// Actor-relative public state for the table and simulator. Keep the card
/// column layout stable for the web client. Row 0 is never a card reference.
pub fn rows(g: &Game) -> (Vec<Row>, Vec<[i32; 4]>) {
    rows_for(g, false)
}
fn rows_for(g: &Game, legacy: bool) -> Visible {
    let memory = if legacy { g.public.legacy_events() } else { &g.public };
    let relative = |s: usize| if s > 1 { 0 } else { 1 + (s != g.actor) as i32 };
    let mut entities = Vec::new();
    let a = g.actor;
    let request = g.skill_request();
    let (kind, n, flag, special) = pending(g, request, legacy);
    let phase = &g.phase;
    entities.push([
        1,
        0,
        kind,
        flag,
        (a == 0) as i32, // Public round leader, even during an out-of-turn response.
        0,
        0,
        0,
        n,
        g.turns as i32,
        (g.turn == a) as i32,
        phase.slashes as i32,
        phase.wine as i32,
        phase.drank as i32,
        phase.stored as i32,
        g.deck.len() as i32,
    ]);
    if !legacy {
        // Split enum-valued detail and same-seat flags from numeric counts.
        let global = &mut entities[0];
        match kind {
            18 => { global[5] = n; global[8] = 0; }
            4 | 7 | 9 | 17 => { global[6] = n + 1; global[8] = 0; }
            _ => (),
        }
        if let Some(name) = request.and_then(|r| r.card_name) {
            global[5] = name as i32 + 1;
        }
        global[7] = 1 + (DEAL_SIZE != PACK) as i32;
    }
    let mut refs = [0i32; super::engine::cards::ID_COUNT];
    for (side, t) in [a, 1 - a].into_iter().enumerate() {
        let p = &g.p[t];
        let s = 1 + side as i32;
        entities.push([
            2,
            s,
            1 + p.skills.len() as i32,
            0,
            0,
            0,
            0,
            0,
            p.hp,
            p.max,
            0,
            p.hand.len() as i32,
            p.stash.len() as i32,
            p.chained as i32,
            0,
            0,
        ]);
        for (zone, cards) in [
            (4, &p.hand),
            (5, &p.equip),
            (6, &p.judge),
            (7, &p.stash),
            (8, &g.table),
            (9, &g.harvest),
        ] {
            if side == 1 && !matches!(zone, 5 | 6) {
                continue;
            }
            for (j, &i) in cards.iter().enumerate() {
                let c = card(i);
                refs[i as usize] = entities.len() as i32;
                let marks = if side == 0 && matches!(zone, 4 | 7) {
                    g.private_marks(a, i)
                } else {
                    [0; 4]
                };
                entities.push([
                    zone,
                    if zone >= 8 { 0 } else { s },
                    c.kind as i32 + 1,
                    c.suit as i32 + 1,
                    c.rank as i32,
                    c.category as i32 + 1,
                    c.slot as i32,
                    c.red() as i32,
                    (zone == 6) as i32 * j as i32,
                    g.selected.contains(&i) as i32,
                    (Some(i) == special) as i32,
                    c.range as i32,
                    marks[0],
                    marks[1],
                    marks[2],
                    marks[3],
                ]);
                if !legacy && zone == 8 {
                    let row = entities.last_mut().unwrap();
                    row[8] = j as i32 + 1;
                    if let Some(event) = g.public.opened.iter().find(|x| x.3 == Some(i)) {
                        row[1] = relative(event.1);
                        row[12..15].copy_from_slice(&[relative(event.2), event.0, event.4]);
                    }
                    for p in &g.p {
                        if let Some((source, target)) = p.state.boost {
                            if source == i { row[15] = relative(target); }
                        }
                    }
                }
            }
        }
    }
    // Only the actor sees their peek and the card order that they remember.
    // Stage 1: waiting, 2/3: placed, 4/5: known deck ends (nearest first).
    let state = &g.p[a].state;
    for (stage, zone) in [
        (1, &state.viewed),
        (2, &state.top),
        (3, &state.bottom),
        (4, &state.known_top),
        (5, &state.known_bottom),
    ] {
        for (j, &i) in zone.iter().enumerate() {
            let c = card(i);
            if stage == 1 {
                refs[i as usize] = entities.len() as i32;
            }
            entities.push([
                11,
                1,
                c.kind as i32 + 1,
                c.suit as i32 + 1,
                c.rank as i32,
                c.category as i32 + 1,
                c.slot as i32,
                c.red() as i32,
                j as i32 + 1,
                stage,
                0,
                c.range as i32,
                // Absolute draw position for known, still-dealt-from-deck
                // cards. During arrangement the final split is undecided.
                match stage {
                    4 => j as i32 + 1,
                    5 => (g.deck.len() - j) as i32,
                    _ => 0,
                },
                0,
                0,
                0,
            ]);
        }
    }
    if let Some(i) = special {
        let c = card(i);
        let mut row = [0; 16];
        row[0] = 10;
        row[2..5].copy_from_slice(&[c.kind as i32 + 1, c.suit as i32 + 1, c.rank as i32]);
        if !legacy {
            row[5..8].copy_from_slice(&[c.category as i32 + 1, c.slot as i32, c.red() as i32]);
            row[11] = c.range as i32;
        }
        entities.push(row);
    }
    {
        for t in [a, 1 - a] {
            let p = &g.p[t];
            let distance = g.distance(t) as i32;
            let range = p.slot(0).map_or(1, |i| card(i).range);
            entities.push([
                12,
                relative(t),
                p.general as i32,
                0,
                0,
                0,
                0,
                0,
                distance,
                range as i32,
                p.max,
                p.hp,
                (g.camp == Some(t)) as i32,
                (g.turn == t && phase.poxi_used) as i32,
                (g.turn == t && phase.poxi_penalty) as i32,
                g.hand_limit(t) as i32,
            ]);
        }
    }
    let selectable = request.is_some_and(|r| r.opposing_hand);
    for &i in g.known_hand(1 - a) {
        let c = card(i);
        if selectable {
            refs[i as usize] = entities.len() as i32;
        }
        entities.push([
            13,
            2,
            c.kind as i32 + 1,
            c.suit as i32 + 1,
            c.rank as i32,
            c.category as i32 + 1,
            c.slot as i32,
            c.red() as i32,
            0,
            (selectable && g.selected.contains(&i)) as i32,
            0,
            if legacy { 0 } else { c.range as i32 },
            0,
            0,
            g.p[1 - a].state.shown_exempt.contains(&i) as i32,
            0,
        ]);
    }
    let event_row = |age, v: &super::engine::PublicEvent| project_event(a, age, v, legacy);
    for (age, v) in memory.history.iter().rev().enumerate() {
        entities.push(event_row(age as i32, v));
    }
    let mut context = [
        15,
        relative(g.turn),
        kind,
        0,
        0,
        0,
        0,
        0,
        phase.skip_draw as i32,
        phase.skip_play as i32,
        phase.reshuffles as i32,
        g.trash.len() as i32,
        state.known_top.len() as i32,
        state.known_bottom.len() as i32,
        state.top.len() as i32,
        state.bottom.len() as i32,
    ];
    if let Some(Frame::Resolve(e)) = g.stack.last() {
        match *e {
            Attack(h) | Dodge(h) | Axe(h) | Ice(h) | Horse(h) | Cost(h) => {
                context[3] = relative(h.from);
                context[4] = relative(h.to);
                context[5] = h.judged as i32;
                context[6] = h.slash as i32;
            }
            Null(_, t, _, passes, _) | Save(t, _, passes) => {
                context[4] = relative(t);
                context[7] = passes as i32;
            }
            Burn(t, _) => context[4] = relative(t),
            Answer(_, other, _, _) => context[3] = relative(other),
            Move(w, t, ..) => {
                context[3] = relative(w);
                context[4] = relative(t);
            }
            _ => (),
        }
    }
    if let Some(t) = request.and_then(|r| r.target) {
        context[4] = relative(t);
    }
    entities.push(context);
    let skill_start = entities.len();
    for t in [a, 1 - a] {
        for &skill in &g.p[t].skills {
            let mut row = [0; 16];
            row[0] = 3;
            row[1] = relative(t);
            row[2] = skill.id();
            if !legacy && t == a && request.is_some_and(|r| r.skill == skill) {
                row[3] = kind;
            }
            row[8..11].copy_from_slice(&skill.flags(g, t));
            entities.push(row);
        }
    }
    if g.result.is_none() {
        if legacy {
            discard_rows(&g.trash, &mut entities);
        } else {
            marks(g, &mut entities);
            continuations(g, &mut entities);
            for (age, v) in memory.earlier_skills() {
                entities.push(event_row(age as i32, v));
            }
        }
        // Tail only, never an action source. Old views can remove this
        // suffix without renumbering any reference or losing recent events.
        for (age, v) in memory.earlier_actions() {
            entities.push(event_row(age as i32, v));
        }
        // Always the last occupied rows, never addressable by an action.
        if !legacy {
            face_pages(g, &mut entities);
        }
    }
    debug_assert!(entities
        .iter()
        .all(|r| r[..8].iter().enumerate().all(|(j, x)|
            (0..64).contains(x) || (j == 2 && matches!(r[0], 2 | 3 | 12) && *x > 0))));
    let actions = g
        .legal
        .iter()
        .map(|x| {
            if !legacy {
                if let Some(skill) = x.invocation() {
                    let index = g.p[a].skills.iter().position(|&s| s == skill)
                        .expect("activation must reference an owned skill");
                    return [Verb::Invoke as i32 + 1, relative(x.target), 0, (skill_start + index) as i32];
                }
            }
            [
                x.verb as i32 + 1,
                1 + (x.target != a) as i32,
                x.mode as i32,
                x.id.map_or(0, |i| {
                    let r = refs[i as usize];
                    assert!(r > 0);
                    r
                }),
            ]
        })
        .collect();
    (entities, actions)
}
pub fn encode(pool: &Pool) -> Vec<u8> {
    encode_games(pool.0.iter())
}

pub fn face_page_count() -> usize {
    catalogue().faces.len().div_ceil(16)
}

// Capacities count *semantic* rows. Transport-only pages do not consume
// transformer or CUDA graph slots. Legacy inference keeps its exact shapes.
pub const INFERENCE_BUCKETS: [(usize, usize); 7] =
    [(47,16), (55,16), (63,16), (63,32), (79,32), (95,48), (111,80)];
pub const SEARCH_BUCKETS: [(usize, usize); 6] =
    [(31,8), (47,16), (63,40), (79,40), (95,48), (111,80)];

pub(crate) fn bucket(ne: usize, na: usize, shapes: &[(usize, usize)]) -> (usize, usize) {
    let extra = face_page_count();
    shapes.iter().find(|&&(n,m)| ne <= n + extra && na <= m)
        .map_or((ne,na), |&(n,m)| (n+extra,m))
}

/// Padded transport buffer. Lengths describe valid rows and are not features.
pub fn packed_visible(pool: &Pool, ids: &[usize]) -> Result<(usize, usize, Vec<u8>), &'static str> {
    packed_view(pool, ids, false)
}

/// A native timeout has no next offer. Supply the still-public inventory
/// for V(s') without changing the terminal observations of other consumers.
pub fn packed_bootstrap(pool: &Pool, ids: &[usize]) -> Result<(usize, usize, Vec<u8>), &'static str> {
    if ids.is_empty() || ids.len() > 256 {
        return Err("invalid bootstrap batch");
    }
    let mut batch = Vec::with_capacity(ids.len());
    for &id in ids {
        let g = pool.0.get(id).ok_or("invalid table index")?;
        let (mut e, a) = rows(g);
        if matches!(g.result, Some(super::engine::ResultCode::Cutoff)) {
            marks(g, &mut e);
            face_pages(g, &mut e);
        } else if g.result.is_some() {
            return Err("cannot bootstrap a true terminal");
        }
        batch.push((e, a));
    }
    let n = batch.iter().map(|x| x.0.len()).max().unwrap();
    let m = batch.iter().map(|x| x.1.len()).max().unwrap().max(1);
    Ok((n, m, pack(&batch, n, m)))
}

pub fn packed_view(pool: &Pool, ids: &[usize], legacy: bool) -> Result<(usize, usize, Vec<u8>), &'static str> {
    use rayon::prelude::*;
    if ids.is_empty() || ids.len() > 256 || ids.iter().any(|&i| i >= pool.0.len()) {
        return Err("invalid inference batch");
    }
    let encode = |&i: &usize| rows_for(&pool.0[i], legacy);
    let batch: Vec<_> = if ids.len() >= 24 {
        ids.par_iter().with_min_len(6).map(encode).collect()
    } else {
        ids.iter().map(encode).collect()
    };
    let ne = batch.iter().map(|x| x.0.len()).max().unwrap();
    let na = batch.iter().map(|x| x.1.len()).max().unwrap();
    // Leave one token for VALUE. Do not pay for 80 legal choices just
    // because a single player's visible card memory exceeds 64 rows.
    let (n, m) = if legacy {
        [(47, 16), (63, 16), (63, 32), (79, 32), (95, 80)].into_iter()
            .find(|&(n, m)| ne <= n && na <= m).unwrap_or((ne, na))
    } else {
        bucket(ne, na, &INFERENCE_BUCKETS)
    };
    Ok((n, m, pack(&batch, n, m)))
}

pub(crate) type Visible = (Vec<Row>, Vec<[i32; 4]>);

pub(crate) fn pack(batch: &[Visible], n: usize, m: usize) -> Vec<u8> {
    let stride = (16 * n + 4 * m + 2) * 4;
    let mut buf = vec![0; stride * batch.len()];
    for (dst, (e, a)) in buf.chunks_exact_mut(stride).zip(batch) {
        let (entities, rest) = dst.split_at_mut(16 * n * 4);
        let (actions, lengths) = rest.split_at_mut(4 * m * 4);
        let lens = [e.len() as i32, a.len() as i32];
        for (out, src) in [
            (entities, e.as_flattened()),
            (actions, a.as_flattened()),
            (lengths, &lens[..]),
        ] {
            for (word, value) in out.chunks_exact_mut(4).zip(src) {
                word.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    buf
}
pub fn encode_selected(pool: &Pool, ids: &[usize]) -> Result<Vec<u8>, &'static str> {
    if ids.iter().any(|&i| i >= pool.0.len()) {
        return Err("invalid table index");
    }
    Ok(encode_games(ids.iter().map(|&i| &pool.0[i])))
}
fn encode_games<'a>(games: impl Iterator<Item = &'a Game>) -> Vec<u8> {
    let mut out = Vec::new();
    for g in games {
        append_visible(g, &mut out);
    }
    out
}

fn append_visible(g: &Game, out: &mut Vec<u8>) {
    let (e, a) = rows(g);
    for i in [e.len() as i32, a.len() as i32]
        .into_iter()
        .chain(e.into_iter().flatten())
        .chain(a.into_iter().flatten())
    {
        out.extend_from_slice(&i.to_le_bytes())
    }
}
#[test]
fn public_leader_follows_the_actor_not_the_turn_or_the_hero() {
    use super::engine::General::*;
    for seat in 0..=1 {
        let mut g = Game::duel(42, seat, 3, WuZhugeLiang, WuLuXun);
        // The second seat may be asked to act before seat zero's first turn.
        assert_eq!(g.actor, 1 - seat);
        for turn in [0, 1] {
            g.turn = turn;
            for turns in [1, 9, 12, 39, 40] {
                g.turns = turns;
                let (e, _) = rows(&g);
                assert_eq!(e[0][4], (g.actor == 0) as i32);
                assert_eq!(e[0][10], (g.actor == turn) as i32);
            }
        }
    }
}

#[test]
fn selected_observations_keep_requested_order() {
    let pool = Pool::new(vec![(13, 0, 4), (15, 1, 300), (17, 0, 10000)]).unwrap();
    let selected = Pool::new(vec![(17, 0, 10000), (13, 0, 4)]).unwrap();
    assert_eq!(encode_selected(&pool, &[2, 0]).unwrap(), encode(&selected));
    assert_eq!(encode_selected(&pool, &[0, 1, 2]).unwrap(), encode(&pool));
    assert!(encode_selected(&pool, &[]).unwrap().is_empty());
    assert!(encode_selected(&pool, &[3]).is_err());
}
#[test]
fn packed_inference_ignores_private_cards_for_both_roles() {
    for seat in [0, 1] {
        let original = Game::new(119, seat, 10000);
        let mut changed = original.clone();
        let other = 1 - changed.actor;
        assert!(changed.public.known[other].is_empty());
        for (private, unknown) in changed.p[other].hand.iter_mut().zip(&mut changed.deck) {
            std::mem::swap(private, unknown);
        }
        changed.deck.reverse();
        assert_ne!(original.p[other].hand, changed.p[other].hand);
        let pool = Pool(vec![original, changed]);
        // Check padding, legal actions, row references and lengths.
        let (_, _, packed) = packed_visible(&pool, &[0, 1]).unwrap();
        let (a, b) = packed.split_at(packed.len() / 2);
        assert_eq!(a, b);
        assert_eq!(encode_selected(&pool, &[0]), encode_selected(&pool, &[1]));
    }
}

#[test]
fn sampled_world_keeps_legal_and_visible_rows() {
    use super::engine::General;
    for hero in [General::SunJian, General::ShenGanNing] {
        for seed in 1..25u64 {
            let mut g = Game::with_hero(seed, seed as usize % 2, 100, hero);
            for tick in 0..256 {
                if g.result.is_some() {
                    break;
                }
                let mut copy = g.sample_world(seed + tick).unwrap();
                assert_eq!(rows(&g), rows(&copy));
                let action = (seed * 313 + tick * 107) as usize % g.legal.len();
                copy.step(action).unwrap();
                g.step(action).unwrap();
            }
        }
    }
}

#[test]
fn privacy_and_resume() {
    use super::engine::cards::card;
    let mut tested = 0;
    let mut known = 0;
    let mut rng = 212u64;
    for seed in 0..128 {
        let mut g = Game::new(seed, (seed % 2) as usize, 10000);
        for _ in 0..512 {
            if g.result.is_some() {
                break;
            }
            let mut copy = g.clone();
            let other = 1 - g.actor;
            copy.deck.reverse();
            for zone in [&mut copy.p[other].hand, &mut copy.p[other].stash] {
                if let Some(i) = zone.iter_mut().find(|i| !g.public.known[other].contains(i)) {
                    if let Some(j) = copy.deck.first_mut() {
                        std::mem::swap(j, i);
                        tested += 1;
                    }
                }
            }
            let (e, a) = rows(&g);
            assert_eq!(rows(&copy), (e.clone(), a.clone()));
            if tested % 31 == 0 {
                let restored = Game::restore(&g.snapshot()).unwrap();
                assert_eq!(rows(&restored), (e.clone(), a.clone()));
            }
            let mut hand = g.p[other].hand.clone();
            for &id in &g.public.known[other] {
                known += 1;
                let c = card(id);
                let ix = hand
                    .iter()
                    .position(|&j| {
                        let x = card(j);
                        (x.kind, x.rank, x.suit) == (c.kind, c.rank, c.suit)
                    })
                    .unwrap();
                hand.remove(ix);
            }
            assert!(a.iter().all(|r| (r[3] as usize) < e.len()));
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            g.step((rng >> 32) as usize % a.len()).unwrap();
        }
    }
    assert!(tested > 1000 && known > 10);
}

#[test]
fn visible_hand_permutation() {
    let mut g = Game::new(42, 0, 10000);
    g.step(2).unwrap();
    let (e, a) = rows(&g);
    g.p[g.actor].hand.reverse();
    let (other, b) = rows(&g);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(&x[..3], &y[..3]);
        assert_eq!(e[x[3] as usize], other[y[3] as usize]);
    }
}

#[test]
fn inspect_requires_visibility_and_keeps_both_references() {
    use super::engine::{General, Verb};
    let mut game = Game::with_hero(42, 0, 10000, General::ShenGanNing);
    let mut changed = game.clone();
    changed.p[1].hand.swap(0, 1);
    changed.p[1].hand[0] = changed.deck[0];
    assert_eq!(rows(&game), rows(&changed));
    assert!(!rows(&game).0.iter().any(|r| r[0] == 13));
    let i = game
        .legal
        .iter()
        .position(|x| x.verb == Verb::Inspect)
        .unwrap();
    game.step(i).unwrap();
    let (e, a) = rows(&game);
    assert_eq!(e.iter().filter(|r| r[0] == 13).count(), 4);
    assert_eq!(e[0][2], super::engine::skills::request::Choice::PickMany as i32);
    assert_eq!(rows_for(&game, true).0[0][2], 19);
    assert!(a.len() > 1);
    for row in &a[1..] {
        let referenced = e[row[3] as usize];
        assert_eq!(referenced[1], row[1]);
        assert_eq!(referenced[0], if row[1] == 1 { 4 } else { 13 });
    }
    let choice = a.iter().position(|r| r[1] == 2).unwrap();
    game.step(choice).unwrap();
    assert_eq!(rows(&game).0[a[choice][3] as usize][9], 1);
    assert!(game.public.history.iter().all(|v| v.3.is_none()));
}

#[test]
fn separate_card_owner_from_effect_recipient() {
    use super::engine::{cards::Kind, General, Verb};
    // Collect real decisions without steering the policy towards either target.
    let mut seen = [[false; 2]; 2];
    let mut both_targets = false;
    let mut rng = 7_u64;
    for seed in 0..1024 {
        let hero = [General::SunJian, General::ShenGanNing][seed % 2];
        let mut g = Game::with_hero(seed as u64, seed / 2 % 2, 4, hero);
        for _ in 0..512 {
            if g.result.is_some() {
                break;
            }
            match g.stack.last() {
                Some(Frame::PlayPhase) if !both_targets => {
                    let (_, actions) = rows(&g);
                    for (i, m) in g.legal.iter().enumerate() {
                        if m.verb != Verb::Play
                            || !m.id.is_some_and(|id| card(id).kind == Kind::Huogong)
                        {
                            continue;
                        }
                        if let Some(j) = g
                            .legal
                            .iter()
                            .position(|n| n.verb == m.verb && n.id == m.id && n.target != m.target)
                        {
                            assert_ne!(actions[i][1], actions[j][1]);
                            assert_eq!(actions[i][3], actions[j][3]);
                            assert_ne!(actions[i][3], 0);
                            both_targets = true;
                        }
                    }
                }
                Some(Frame::Resolve(effect @ (Burn(t, _) | Save(t, _, _)))) => {
                    let (e, actions) = rows(&g);
                    let save = matches!(effect, Save(..));
                    let other = usize::from(*t != g.actor);
                    let context = e.iter().find(|r| r[0] == 15).unwrap();
                    assert_eq!(context[2], if save { 17 } else { 9 });
                    assert_eq!(context[4], 1 + other as i32);
                    for (m, a) in g.legal.iter().zip(actions) {
                        if let Some(id) = m.id {
                            if save && card(id).kind != Kind::Tao {
                                continue;
                            }
                            assert_eq!(a[1], 1);
                            assert_eq!(e[a[3] as usize][1], 1);
                            seen[save as usize][other] = true;
                        }
                    }
                }
                _ => {}
            }
            if both_targets && seen == [[true; 2]; 2] {
                return;
            }
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            g.step((rng >> 32) as usize % g.legal.len()).unwrap();
        }
    }
    panic!("missing target cases: fire={both_targets}, burn/save={seen:?}");
}

#[test]
fn duel_worlds_preserve_rows_and_all_real_and_duplicate_cards() {
    use super::engine::{
        cards::{DEAL_SIZE, ID_COUNT, PACK},
        General::*,
    };
    let mut requests = std::collections::HashSet::new();
    for hero in [WuZhugeLiang, WuLuXun, SunQuan, Yingzi4] {
        for rival in [Blank, SunJian, ShenGanNing, WuZhugeLiang, WuLuXun, SunQuan, Yingzi4] {
            for seed in 1..=24u64 {
                let mut g = Game::duel(seed, seed as usize % 2, 6, hero, rival);
                let mut x = seed;
                for tick in 0..6000 {
                    let mut ids = [false; ID_COUNT];
                    let mut total = 0;
                    for &i in g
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
                                .chain(&p.state.viewed)
                                .chain(&p.state.top)
                                .chain(&p.state.bottom)
                        }))
                    {
                        assert!(!ids[i as usize], "duplicate {i}, {seed} / {tick}");
                        assert!((i as usize) % PACK < DEAL_SIZE);
                        ids[i as usize] = true;
                        total += 1;
                    }
                    assert!(ids[..DEAL_SIZE].iter().all(|&x| x));
                    assert_eq!(total, DEAL_SIZE + g.p.iter().filter(|p| p.state.copied).count());
                    for (owner, p) in g.p.iter().enumerate() {
                        assert!(g.known_hand(owner).all(|i| p.hand.contains(i)));
                        assert!(g.p[1 - owner]
                            .state
                            .tracked_draws
                            .iter()
                            .all(|i| !g.public.known[owner].contains(i)));
                        assert!(p
                            .state
                            .exempt
                            .iter()
                            .all(|i| p.hand.contains(i) && card(*i).rank == 8));
                        assert!(p.state.shown_exempt.iter().all(
                            |i| p.state.exempt.contains(i) && g.public.known[owner].contains(i)
                        ));
                        assert!(g.deck.starts_with(&p.state.known_bottom));
                        assert!(g
                            .deck
                            .iter()
                            .rev()
                            .take(p.state.known_top.len())
                            .eq(&p.state.known_top));
                    }
                    if g.result.is_some() {
                        break;
                    }
                    let visible = rows(&g);
                    if let Some(r) = g.skill_request() {
                        requests.insert((r.skill.id(), r.choice as i32));
                        let active: Vec<_> = visible.0.iter().filter(|row| row[0] == 3 && row[3] > 0).collect();
                        assert_eq!(active.len(), 1);
                        assert_eq!(active[0][1..4], [1, r.skill.id(), visible.0[0][2]]);
                    }
                    for a in &visible.1 {
                        let source = a[3] as usize;
                        if a[0] == Verb::Invoke as i32 + 1 {
                            assert_eq!(visible.0[source][..2], [3, 1]);
                        } else {
                            assert!(source == 0 || matches!(visible.0[source][0], 4..=9 | 11 | 13));
                        }
                    }
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let j = (x >> 32) as usize % g.legal.len();
                    if tick % 3 == 0 {
                        let mut sample = g.sample_world(x).unwrap();
                        assert_eq!(rows(&sample), visible);
                        sample.step(j).unwrap();
                        if sample.result.is_none() {
                            rows(&sample);
                        }
                    }
                    if tick % 19 == 0 {
                        let mut rendered = Game::restore(&g.snapshot()).unwrap();
                        rendered.render_step(j).unwrap();
                        g.step(j).unwrap();
                        assert_eq!(rendered.snapshot(), g.snapshot());
                    } else {
                        g.step(j).unwrap();
                    }
                }
                assert!(
                    g.result.is_some(),
                    "unfinished {hero:?} vs {rival:?} seed {seed}"
                );
            }
        }
    }
    use super::engine::{Skill, skills::request::{Choice, OLD_PHASES}};
    for &(skill, choice, old) in OLD_PHASES {
        if old >= 21 {
            assert!(requests.contains(&(skill.id(), choice as i32)));
        }
    }
    assert!(requests.contains(&(Skill::Zhiheng.id(), Choice::PickMany as i32)));
    assert!(requests.contains(&(Skill::Yingzi.id(), Choice::Invoke as i32)));
}

#[test]
fn negative_hp_and_limits_are_visible_from_both_seats() {
    use super::engine::General::*;
    for seat in 0..=1 {
        let mut g = Game::duel(42, seat, 10000, WuZhugeLiang, WuLuXun);
        g.p[seat].hp = -2;
        let actor = g.actor;
        let (e, _) = rows(&g);
        for t in 0..=1 {
            let side = if actor == t { 1 } else { 2 };
            let row = |k| e.iter().find(|r| r[0] == k && r[1] == side).unwrap();
            let (hp, max) = if seat == t { (-2, 7) } else { (3, 3) };
            assert_eq!((row(2)[8], row(2)[9]), (hp, max));
            assert_eq!((row(12)[11], row(12)[10]), (hp, max));
        }
    }
}

#[test]
fn hidden_copy_changes_neither_face_ledger_nor_public_prior() {
    use super::engine::cards::duplicate;
    let mut first = Game::new(77, 1, 10);
    let other = 1 - first.actor;
    let mut second = first.clone();
    for (game, index) in [(&mut first, 0), (&mut second, 1)] {
        let copy = duplicate(game.p[other].hand[index], other);
        game.p[other].hand.push(copy);
        game.p[other].state.copied = true;
        game.p[other].state.copy_face = Some(copy);
    }
    let (e, actions) = rows(&first);
    assert_eq!(rows(&second), (e.clone(), actions));
    let copy = e.iter().find(|r| r[0] == 17 && r[2] == 2).unwrap();
    assert_eq!(copy[3..6], [0; 3]);
    let bytes = |game: &Game| rows(game).0.into_iter().flatten().flat_map(i32::to_le_bytes).collect::<Vec<_>>();
    let p = crate::belief::public_priors(&bytes(&first), e.len()).unwrap();
    assert_eq!(p, crate::belief::public_priors(&bytes(&second), e.len()).unwrap());
    first.p[other].state.reclaimed = first.p[other].state.copy_face;
    let e = rows(&first).0;
    let shown = e.iter().find(|r| r[0] == 17 && r[2] == 2).unwrap();
    assert!(shown[3..6].iter().all(|&x| x > 0));
}

#[test]
fn interrupted_resolution_and_boost_use_declared_faces_only() {
    use super::engine::{Action, Verb, skills::Step};
    let mut g = Game::new(272, 0, 10000);
    let a = g.actor;
    let i = g.p[a].hand.remove(0);
    let c = card(i);
    g.turn = a;
    g.table.push(i);
    g.public.opened.push((4, a, 1-a, Some(i), 1));
    g.public.history.push_back((27, a, 1-a, None, 3));
    g.public.history.push_back((2, a, a, None, 3));
    g.p[a].state.boost = Some((i, 1-a));
    g.p[a].state.qingshi_names |= 1 << c.kind.base() as u8;
    g.stack = vec![
        Frame::Resolve(Use(Action { verb: Verb::Play, id: Some(i), target: 1-a, mode: 1, skill: None })),
        Frame::SkillStep(Step::Qingshi(Some(i), c.kind.base() as u8, 1-a)),
    ];
    let e = rows(&g).0;
    assert_eq!(e[0][5], c.kind.base() as i32 + 1);
    assert_eq!(e[0][8], 0);
    let source = e.iter().find(|r| r[0] == 8).unwrap();
    assert_eq!(source[12..16], [2, 4, 1, 2]);
    let newest = e.iter().find(|r| r[0] == 14 && r[8] == 0).unwrap();
    let choice = e.iter().find(|r| r[0] == 14 && r[8] == 1).unwrap();
    assert_eq!((newest[7], newest[9]), (0, 3));
    assert_eq!((choice[7], choice[9]), (3, 0));
    let stack = e.iter().find(|r| r[0] == 18).unwrap();
    assert_eq!(stack[1..4], [1,2,2]);
    assert_eq!(stack[4..7], source[2..5]);
    assert_eq!((stack[7], stack[9]), (1, 0));
    assert!(e.iter().any(|r| r[0] == 17 && r[2] == 1 && r[3] == e[0][5]));
    let legacy = rows_for(&g, true).0;
    assert_eq!(legacy[0][8], c.kind.base() as i32 + 1);
    assert!(legacy.iter().all(|r| r[0] < 17));
}

#[test]
fn discard_memory_counts_faces_independently_of_order_or_history() {
    use super::engine::cards::{duplicate, PACK};
    let mut g = Game::new(9, 0, 8);
    g.public.history.clear();
    let mut discard: Vec<_> = (0..PACK as Id).collect();
    discard.push(duplicate(0, 0));
    g.trash = discard;
    let (e, a) = rows_for(&g, true);
    let counts: Vec<_> = e.iter().filter(|r| r[0] == 16).collect();
    assert_eq!(counts.len(), 9);
    assert!(a.iter().all(|row| e[row[3] as usize][0] != 16));
    let total = g.trash.len() as i32;
    for axis in 1..=3 {
        assert_eq!(
            counts
                .iter()
                .filter(|r| r[2] == axis)
                .map(|r| r[8..].iter().sum::<i32>())
                .sum::<i32>(),
            total
        );
    }
    for rank in 1..=13 {
        let expected = g
            .trash
            .iter()
            .filter(|&&i| card(i).rank as usize == rank)
            .count();
        let page = counts
            .iter()
            .find(|r| r[2] == 2 && r[3] == 1 + ((rank - 1) / 8) as i32)
            .unwrap();
        assert_eq!(page[8 + (rank - 1) % 8], expected as i32);
    }
    g.trash.reverse();
    assert_eq!(rows_for(&g, true), (e, a));
    g.trash.clear();
    assert!(!rows_for(&g, true).0.iter().any(|r| r[0] == 16));
}
