use pyo3::{exceptions::PyValueError, prelude::*};
use sgs_runtime::{
    engine::{General, ResultCode},
    Pool,
};

#[derive(FromPyObject)]
enum Scenario {
    Original(u64, usize, i32),
    Named(u64, usize, i32, String),
    Duel(u64, usize, i32, String, String),
}
impl Scenario {
    fn parse(self) -> PyResult<(u64, usize, i32, General, General)> {
        let named =
            |key: &str| General::named(key).ok_or_else(|| PyValueError::new_err("unknown hero"));
        Ok(match self {
            Self::Original(seed, seat, hp) => (seed, seat, hp, General::SunJian, General::Blank),
            Self::Named(seed, seat, hp, name) => (seed, seat, hp, named(&name)?, General::Blank),
            Self::Duel(seed, seat, hp, hero, rival) => {
                let rival = named(&rival)?;
                let hp = if rival == General::Blank { rival.profile().hp } else { hp };
                (seed, seat, hp, named(&hero)?, rival)
            }
        })
    }
}
#[pyclass]
struct Arena(Pool);

#[pyclass]
struct Search(sgs_runtime::search::Search);

#[pymethods]
impl Search {
    fn frontier<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Vec<(usize, usize, usize, usize, Bound<'py, pyo3::types::PyBytes>)>> {
        let batches = py
            .allow_threads(|| self.0.frontier())
            .map_err(PyValueError::new_err)?;
        Ok(batches
            .into_iter()
            .map(|b| {
                (
                    b.role,
                    b.len,
                    b.n,
                    b.m,
                    pyo3::types::PyBytes::new(py, &b.bytes),
                )
            })
            .collect())
    }
    #[pyo3(signature = (moves, values, turns=1))]
    fn advance(&mut self, py: Python<'_>, moves: Vec<usize>, values: Vec<f32>, turns: u32) -> PyResult<()> {
        py.allow_threads(|| self.0.advance_to(&moves, &values, turns))
            .map_err(PyValueError::new_err)
    }
    fn evaluate_frontier(&mut self, values: Vec<f32>, turns: u32) -> PyResult<usize> {
        self.0.evaluate_frontier(&values, turns).map_err(PyValueError::new_err)
    }
    fn world_scores(&self) -> Vec<f32> {
        self.0.world_scores()
    }
    fn scores(&self) -> PyResult<(Vec<f32>, usize)> {
        self.0.scores().map_err(PyValueError::new_err)
    }
}

#[pymethods]
impl Arena {
    #[new]
    fn new(specs: Vec<Scenario>) -> PyResult<Self> {
        let specs = specs
            .into_iter()
            .map(Scenario::parse)
            .collect::<PyResult<_>>()?;
        Pool::duels(specs).map(Self).map_err(PyValueError::new_err)
    }
    fn search(
        &self,
        py: Python<'_>,
        slots: Vec<usize>,
        heroes: Vec<usize>,
        seeds: Vec<u64>,
    ) -> PyResult<Search> {
        py.allow_threads(|| sgs_runtime::search::Search::new(&self.0, &slots, &heroes, &seeds))
            .map(Search)
            .map_err(PyValueError::new_err)
    }
    fn observe<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        let data = py.allow_threads(|| sgs_runtime::view::encode(&self.0));
        pyo3::types::PyBytes::new(py, &data)
    }
    fn observe_selected<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let data = py
            .allow_threads(|| sgs_runtime::view::encode_selected(&self.0, &ids))
            .map_err(PyValueError::new_err)?;
        Ok(pyo3::types::PyBytes::new(py, &data))
    }
    fn packed_visible<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<usize>,
    ) -> PyResult<(usize, usize, Bound<'py, pyo3::types::PyBytes>)> {
        let (n, m, data) = py
            .allow_threads(|| sgs_runtime::view::packed_visible(&self.0, &ids))
            .map_err(PyValueError::new_err)?;
        Ok((n, m, pyo3::types::PyBytes::new(py, &data)))
    }
    fn recent_public_events<'py>(
        &self, py: Python<'py>, ids: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let data = py.allow_threads(|| sgs_runtime::view::recent_public_events(&self.0, &ids))
            .map_err(PyValueError::new_err)?;
        Ok(pyo3::types::PyBytes::new(py, &data))
    }
    fn packed_bootstrap<'py>(
        &self, py: Python<'py>, ids: Vec<usize>,
    ) -> PyResult<(usize, usize, Bound<'py, pyo3::types::PyBytes>)> {
        let (n, m, data) = py.allow_threads(|| sgs_runtime::view::packed_bootstrap(&self.0, &ids))
            .map_err(PyValueError::new_err)?;
        Ok((n, m, pyo3::types::PyBytes::new(py, &data)))
    }
    #[pyo3(signature = (ids, k=8))]
    fn packed_privileged<'py>(
        &self, py: Python<'py>, ids: Vec<usize>, k: usize,
    ) -> PyResult<(usize, Bound<'py, pyo3::types::PyBytes>)> {
        let (n, data) = py.allow_threads(|| sgs_runtime::privileged::packed(&self.0, &ids, k))
            .map_err(PyValueError::new_err)?;
        Ok((n, pyo3::types::PyBytes::new(py, &data)))
    }
    fn packed_legacy<'py>(
        &self, py: Python<'py>, ids: Vec<usize>,
    ) -> PyResult<(usize, usize, Bound<'py, pyo3::types::PyBytes>)> {
        let (n, m, data) = py.allow_threads(|| sgs_runtime::view::packed_view(&self.0, &ids, true))
            .map_err(PyValueError::new_err)?;
        Ok((n, m, pyo3::types::PyBytes::new(py, &data)))
    }
    // Training target only. This buffer never joins an observation, search
    // branch, inference bundle, replay or table response.
    fn belief_labels<'py>(
        &self, py: Python<'py>, ids: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let catalog = sgs_runtime::engine::cards::catalogue();
        let mut out = vec![0u8; ids.len() * catalog.faces.len()];
        for (row, i) in out.chunks_exact_mut(catalog.faces.len()).zip(ids) {
            let g = self.0 .0.get(i).ok_or_else(|| PyValueError::new_err("invalid table index"))?;
            let other = 1 - g.actor;
            for &id in &g.p[other].hand { row[catalog.face(id)] += 1; }
            for &id in g.known_hand(other) {
                let n = &mut row[catalog.face(id)];
                *n = n.checked_sub(1).ok_or_else(|| PyValueError::new_err("known hand exceeds hand"))?;
            }
        }
        Ok(pyo3::types::PyBytes::new(py, &out))
    }
    fn hand_limits(&self) -> PyResult<[usize; 2]> {
        if self.0 .0.len() != 1 {
            return Err(PyValueError::new_err("single table only"));
        }
        Ok([0, 1].map(|i| self.0 .0[0].hand_limit(i)))
    }
    fn home_hand(&self, seat: usize) -> PyResult<Vec<[i32; 16]>> {
        if self.0 .0.len() != 1 || seat > 1 {
            return Err(PyValueError::new_err("invalid table seat"));
        }
        let g = &self.0 .0[0];
        let p = &g.p[seat];
        Ok([(4, &p.hand), (7, &p.stash)]
            .into_iter()
            .flat_map(|(zone, cards)| {
                cards.iter().map(move |&id| {
                    let c = sgs_runtime::engine::cards::card(id);
                    let marks = g.private_marks(seat, id);
                    [
                        zone,
                        1,
                        c.kind as i32 + 1,
                        c.suit as i32 + 1,
                        c.rank as i32,
                        c.category as i32 + 1,
                        c.slot as i32,
                        c.red() as i32,
                        0,
                        0,
                        0,
                        c.range as i32,
                        marks[0],
                        marks[1],
                        marks[2],
                        marks[3],
                    ]
                })
            })
            .collect())
    }
    fn render_step(
        &mut self,
        index: usize,
    ) -> PyResult<Vec<(&'static str, usize, usize, Option<[i32; 5]>, i32)>> {
        if self.0 .0.len() != 1 {
            return Err(PyValueError::new_err("single table only"));
        }
        let events = self.0 .0[0]
            .render_step(index)
            .map_err(PyValueError::new_err)?;
        Ok(events
            .into_iter()
            .map(|v| {
                (
                    v.0,
                    v.1,
                    v.2,
                    v.3.map(|id| {
                        let c = sgs_runtime::engine::cards::card(id);
                        [0, 0, c.kind as i32 + 1, c.suit as i32 + 1, c.rank as i32]
                    }),
                    v.4,
                )
            })
            .collect())
    }
    fn step(&mut self, py: Python<'_>, ids: Vec<usize>) -> PyResult<()> {
        py.allow_threads(|| self.0.step(&ids))
            .map_err(PyValueError::new_err)
    }
    #[pyo3(signature = (slots, moves=None))]
    fn advance_ready(
        &mut self,
        py: Python<'_>,
        slots: Vec<usize>,
        moves: Option<Vec<usize>>,
    ) -> PyResult<Vec<(usize, i32, usize)>> {
        Ok(self
            .advance_with_turns(py, slots, moves)?
            .into_iter()
            .map(|(actor, end, steps, _)| (actor, end, steps))
            .collect())
    }
    /// Only return counters for submitted lanes. Collectors use this for
    /// trajectory labels and the duel cap without scanning the whole arena.
    #[pyo3(signature = (slots, moves=None))]
    fn advance_with_turns(
        &mut self,
        py: Python<'_>,
        slots: Vec<usize>,
        moves: Option<Vec<usize>>,
    ) -> PyResult<Vec<(usize, i32, usize, u32)>> {
        let counts = py
            .allow_threads(|| self.0.advance_ready(&slots, moves.as_deref()))
            .map_err(PyValueError::new_err)?;
        Ok(slots
            .into_iter()
            .zip(counts)
            .map(|(i, n)| {
                let g = &self.0 .0[i];
                let result = match g.result {
                    None => -1,
                    Some(ResultCode::Win(w)) => w as i32,
                    Some(ResultCode::Draw) => 2,
                    Some(ResultCode::Cutoff) => 3,
                };
                (g.actor, result, n, g.turns)
            })
            .collect())
    }
    /// Trajectory bookkeeping only. Never appended to entity/action inputs.
    #[pyo3(signature = (slots, moves=None))]
    fn advance_with_public(
        &mut self,
        py: Python<'_>,
        slots: Vec<usize>,
        moves: Option<Vec<usize>>,
    ) -> PyResult<Vec<(usize, i32, usize, u32, [u32; 2])>> {
        let states = self.advance_with_turns(py, slots.clone(), moves)?;
        Ok(slots.into_iter().zip(states).map(|(i, (a, end, n, turns))| {
            (a, end, n, turns, self.0.0[i].public.responses)
        }).collect())
    }
    fn reset(&mut self, index: usize, spec: Scenario) -> PyResult<()> {
        let slot = self
            .0
             .0
            .get_mut(index)
            .ok_or_else(|| PyValueError::new_err("invalid index"))?;
        *slot = Pool::duels(vec![spec.parse()?])
            .map_err(PyValueError::new_err)?
            .0
            .pop()
            .unwrap();
        Ok(())
    }
    fn status(&self) -> Vec<(usize, usize, u32, i32, i32, i32)> {
        self.0
             .0
            .iter()
            .map(|g| {
                (
                    g.actor,
                    g.legal.len(),
                    g.turns,
                    g.p[0].hp,
                    g.p[1].hp,
                    match g.result {
                        None => -1,
                        Some(ResultCode::Win(w)) => w as i32,
                        Some(ResultCode::Draw) => 2,
                        Some(ResultCode::Cutoff) => 3,
                    },
                )
            })
            .collect()
    }
    fn snapshot_v1(&self, index: usize) -> PyResult<String> {
        self.0
             .0
            .get(index)
            .map(|g| g.snapshot_v1())
            .ok_or_else(|| PyValueError::new_err("invalid index"))
    }
    fn snapshot_v3(&self, index: usize) -> PyResult<String> {
        self.0 .0.get(index).map(|g| g.snapshot_v3())
            .ok_or_else(|| PyValueError::new_err("invalid index"))
    }
    fn snapshot(&self, index: usize) -> PyResult<String> {
        self.0
             .0
            .get(index)
            .map(|g| g.snapshot())
            .ok_or_else(|| PyValueError::new_err("invalid index"))
    }
}
#[pyfunction]
fn public_priors<'py>(py: Python<'py>, rows: usize, raw: &[u8]) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let data = py.allow_threads(|| sgs_runtime::belief::public_priors(raw, rows))
        .map_err(PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &data))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DEAL_SIZE", sgs_runtime::engine::cards::DEAL_SIZE)?;
    m.add("VIEW_VERSION", 4)?;
    m.add("INFERENCE_BUCKETS", sgs_runtime::view::INFERENCE_BUCKETS.to_vec())?;
    m.add("SEARCH_BUCKETS", sgs_runtime::view::SEARCH_BUCKETS.to_vec())?;
    m.add("FACES", sgs_runtime::engine::cards::catalogue().faces.clone())?;
    m.add("RANK_FACES", sgs_runtime::engine::cards::rank_faces().to_vec())?;
    m.add("PUBLIC_EVENT_WINDOW", sgs_runtime::engine::PUBLIC_EVENT_WINDOW)?;
    let (generals, skills) = sgs_runtime::engine::heroes::identities();
    m.add("GENERAL_NAMES", generals)?;
    m.add("SKILL_NAMES", skills)?;
    use sgs_runtime::engine::skills::request::{Choice, OLD_PHASES, OLD_INVOKES, OLD_EVENTS};
    m.add("SKILL_CHOICES", Choice::ALL.map(|c| (c as i32, format!("{c:?}")))
        .into_iter().collect::<std::collections::BTreeMap<_, _>>())?;
    m.add("OLD_SKILL_PHASES", OLD_PHASES.iter().map(|&(s,c,p)| (s.id(), c as i32, p)).collect::<Vec<_>>())?;
    m.add("OLD_SKILL_INVOKES", OLD_INVOKES.iter().map(|&(v,s)| (s.id(), v as i32 + 1)).collect::<Vec<_>>())?;
    m.add("OLD_SKILL_EVENTS", OLD_EVENTS.iter().map(|&(e,s)| (s.id(), e)).collect::<Vec<_>>())?;
    m.add("SKILL_MEMORY", sgs_runtime::engine::SKILL_MEMORY)?;
    m.add("RECENT_EVENTS", sgs_runtime::engine::RECENT_EVENTS)?;
    m.add("ACTION_MEMORY", sgs_runtime::engine::ACTION_MEMORY)?;
    m.add("WIN", sgs_runtime::search::WIN)?;
    m.add("VALUE_BOUND", sgs_runtime::search::VALUE_BOUND)?;
    m.add("HEROES_JSON", sgs_runtime::engine::heroes::CATALOG)?;
    m.add_function(wrap_pyfunction!(public_priors, m)?)?;
    m.add_class::<Arena>()
}
