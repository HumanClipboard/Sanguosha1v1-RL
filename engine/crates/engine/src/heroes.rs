//! The roster is shared with the Python configuration and the web client.
//! General discriminants remain stable even if the catalog is reordered.
use super::{General, Skill};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::LazyLock};

pub const CATALOG: &str = include_str!("heroes.json");

#[derive(Deserialize)]
pub struct Hero {
    pub general: General,
    pub hp: i32,
    pub max: i32,
    pub skills: Vec<Skill>,
}

static ROSTER: LazyLock<BTreeMap<String, Hero>> =
    LazyLock::new(|| serde_json::from_str(CATALOG).expect("invalid hero catalog"));

/// Numeric view IDs paired with stable identity keys for embedding migration.
pub fn identities() -> (BTreeMap<i32, String>, BTreeMap<i32, String>) {
    let mut generals = BTreeMap::from([(General::Blank as i32, "Blank".to_owned())]);
    let mut skills = BTreeMap::new();
    for hero in ROSTER.values() {
        generals.insert(hero.general as i32, format!("{:?}", hero.general));
        for &skill in &hero.skills {
            skills.insert(skill.id(), format!("{skill:?}"));
        }
    }
    (generals, skills)
}

impl Skill {
    pub(crate) fn event_name(self) -> &'static str {
        static EVENTS: LazyLock<BTreeMap<i32, String>> = LazyLock::new(|| {
            identities().1.into_iter().map(|(id, key)| (id, key.to_ascii_lowercase())).collect()
        });
        &EVENTS[&self.id()]
    }
}

impl General {
    pub fn named(key: &str) -> Option<Self> {
        ROSTER.get(key).map(|hero| hero.general)
    }
    pub fn profile(self) -> &'static Hero {
        ROSTER
            .values()
            .find(|h| h.general == self)
            .expect("expected a playable hero")
    }
}

#[test]
fn valid_catalog() {
    let mut ids = std::collections::HashSet::new();
    for (key, h) in ROSTER.iter() {
        assert_eq!(Some(h.general), General::named(key));
        if h.general == General::Blank {
            assert_eq!(key, "blank4");
            assert_eq!((h.hp, h.max), (4, 4));
            assert!(h.skills.is_empty());
        } else {
            assert!(h.general as i32 >= 2);
        }
        assert!(ids.insert(h.general as i32));
        assert!((1..=h.max).contains(&h.hp));
    }
}
