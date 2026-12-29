// Reserve a disjoint range per seat for its single identical copy. Neither
// the physical card nor the copy range is sent to the network or browser.
pub type Id = u16;
pub const PACK: usize = DECK.len();
// Muniu is the optional last card. Keep PACK as the stable copy-ID stride.
pub const DEAL_SIZE: usize = PACK - cfg!(feature = "no-muniu") as usize;
pub const ID_COUNT: usize = PACK * 3;
pub fn duplicate(i: Id, owner: usize) -> Id {
    ((owner + 1) * PACK + i as usize % PACK) as Id
}
pub fn copied_by(i: Id) -> Option<usize> {
    (i as usize / PACK).checked_sub(1)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Sha,
    Shan,
    Tao,
    Bagua,
    Jueying,
    Dilu,
    Zhuahuang,
    Chitu,
    Dawan,
    Zixin,
    Zhuge,
    Cixiong,
    Qinggang,
    Qinglong,
    Zhangba,
    Guanshi,
    Fangtian,
    Qilin,
    Wugu,
    Taoyuan,
    Nanman,
    Wanjian,
    Juedou,
    Wuzhong,
    Shunshou,
    Guohe,
    Jiedao,
    Wuxie,
    Lebu,
    Shandian,
    Hanbing,
    Renwang,
    FireSha,
    ThunderSha,
    Jiu,
    Hualiu,
    Baiyin,
    Tengjia,
    Guding,
    Zhuque,
    Huogong,
    Tiesuo,
    Bingliang,
    Muniu,
}
use Kind::*;
#[derive(Debug, Clone, Copy)]
pub struct Card {
    pub kind: Kind,
    pub suit: u8,
    pub rank: u8,
    pub slot: u8,
    pub range: u8,
    pub category: u8,
}
impl Kind {
    pub fn base(self) -> Self {
        match self {
            FireSha | ThunderSha => Sha,
            k => k,
        }
    }
    pub fn nature(self) -> u8 {
        match self {
            FireSha => 1,
            ThunderSha => 2,
            _ => 0,
        }
    }
}

// This is a public catalogue, independent of shuffle, seat, and copy owner.
// The two builds always have the same indices. Only the initial counts differ.
#[derive(Default)]
pub struct Catalogue {
    // kind, suit, rank, category, slot, red, range, base name, nature, full, reduced
    pub faces: Vec<[i32; 11]>,
    index: Vec<usize>,
}
impl Catalogue {
    pub fn face(&self, id: Id) -> usize {
        self.index[id as usize % PACK]
    }
}
pub fn catalogue() -> &'static Catalogue {
    static FACES: std::sync::OnceLock<Catalogue> = std::sync::OnceLock::new();
    FACES.get_or_init(|| {
        let mut table = Catalogue::default();
        for c in DECK {
            let row = [
                c.kind as i32 + 1, c.suit as i32 + 1, c.rank as i32, c.category as i32 + 1,
                c.slot as i32, c.red() as i32, c.range as i32,
                c.kind.base() as i32 + 1, c.kind.nature() as i32, 0, 0,
            ];
            let face = table.faces.iter().position(|r| r[..3] == row[..3])
                .unwrap_or_else(|| { table.faces.push(row); table.faces.len() - 1 });
            table.faces[face][9] += 1;
            table.faces[face][10] += (c.kind != Muniu) as i32;
            table.index.push(face);
        }
        table
    })
}

/// Catalogue indices, repeated by printed multiplicity. Never deal-order IDs.
/// Both builds have the same slots. Column 10 of FACES marks absent copies.
pub fn rank_faces() -> [Vec<usize>; 13] {
    let mut ranks = std::array::from_fn(|_| Vec::new());
    for (face, row) in catalogue().faces.iter().enumerate() {
        ranks[row[2] as usize - 1].extend(std::iter::repeat_n(face, row[9] as usize));
    }
    ranks
}
impl Card {
    pub fn red(self) -> bool {
        matches!(self.suit, 2 | 3)
    }
    pub fn slash(self) -> bool {
        matches!(self.kind, Sha | FireSha | ThunderSha)
    }
}
pub fn card(i: Id) -> Card {
    DECK[i as usize % PACK]
}
#[rustfmt::skip]
pub const DECK:[Card;161]=[
Card{kind:Sha,suit:0,rank:7,slot:9,range:1,category:0},
Card{kind:Sha,suit:0,rank:8,slot:9,range:1,category:0},
Card{kind:Sha,suit:0,rank:8,slot:9,range:1,category:0},
Card{kind:Sha,suit:0,rank:9,slot:9,range:1,category:0},
Card{kind:Sha,suit:0,rank:9,slot:9,range:1,category:0},
Card{kind:Sha,suit:0,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:0,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:2,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:3,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:4,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:5,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:6,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:7,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:8,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:8,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:9,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:9,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:11,slot:9,range:1,category:0},
Card{kind:Sha,suit:1,rank:11,slot:9,range:1,category:0},
Card{kind:Sha,suit:2,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:2,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:2,rank:11,slot:9,range:1,category:0},
Card{kind:Sha,suit:3,rank:6,slot:9,range:1,category:0},
Card{kind:Sha,suit:3,rank:7,slot:9,range:1,category:0},
Card{kind:Sha,suit:3,rank:8,slot:9,range:1,category:0},
Card{kind:Sha,suit:3,rank:9,slot:9,range:1,category:0},
Card{kind:Sha,suit:3,rank:10,slot:9,range:1,category:0},
Card{kind:Sha,suit:3,rank:13,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:2,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:2,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:13,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:2,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:2,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:3,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:4,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:5,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:6,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:7,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:8,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:9,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:10,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:11,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:11,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:3,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:4,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:6,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:7,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:8,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:9,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:12,slot:9,range:1,category:0},
Card{kind:Tao,suit:3,rank:12,slot:9,range:1,category:0},
Card{kind:Bagua,suit:0,rank:2,slot:1,range:1,category:3},
Card{kind:Bagua,suit:1,rank:2,slot:1,range:1,category:3},
Card{kind:Jueying,suit:0,rank:5,slot:3,range:1,category:3},
Card{kind:Dilu,suit:1,rank:5,slot:3,range:1,category:3},
Card{kind:Zhuahuang,suit:2,rank:13,slot:3,range:1,category:3},
Card{kind:Chitu,suit:2,rank:5,slot:2,range:1,category:3},
Card{kind:Dawan,suit:0,rank:13,slot:2,range:1,category:3},
Card{kind:Zixin,suit:3,rank:13,slot:2,range:1,category:3},
Card{kind:Zhuge,suit:1,rank:1,slot:0,range:1,category:3},
Card{kind:Zhuge,suit:3,rank:1,slot:0,range:1,category:3},
Card{kind:Cixiong,suit:0,rank:2,slot:0,range:2,category:3},
Card{kind:Qinggang,suit:0,rank:6,slot:0,range:2,category:3},
Card{kind:Qinglong,suit:0,rank:5,slot:0,range:3,category:3},
Card{kind:Zhangba,suit:0,rank:12,slot:0,range:3,category:3},
Card{kind:Guanshi,suit:3,rank:5,slot:0,range:3,category:3},
Card{kind:Fangtian,suit:3,rank:12,slot:0,range:4,category:3},
Card{kind:Qilin,suit:2,rank:5,slot:0,range:5,category:3},
Card{kind:Wugu,suit:2,rank:3,slot:9,range:1,category:1},
Card{kind:Wugu,suit:2,rank:4,slot:9,range:1,category:1},
Card{kind:Taoyuan,suit:2,rank:1,slot:9,range:1,category:1},
Card{kind:Nanman,suit:0,rank:7,slot:9,range:1,category:1},
Card{kind:Nanman,suit:0,rank:13,slot:9,range:1,category:1},
Card{kind:Nanman,suit:1,rank:7,slot:9,range:1,category:1},
Card{kind:Wanjian,suit:2,rank:1,slot:9,range:1,category:1},
Card{kind:Juedou,suit:0,rank:1,slot:9,range:1,category:1},
Card{kind:Juedou,suit:1,rank:1,slot:9,range:1,category:1},
Card{kind:Juedou,suit:3,rank:1,slot:9,range:1,category:1},
Card{kind:Wuzhong,suit:2,rank:7,slot:9,range:1,category:1},
Card{kind:Wuzhong,suit:2,rank:8,slot:9,range:1,category:1},
Card{kind:Wuzhong,suit:2,rank:9,slot:9,range:1,category:1},
Card{kind:Wuzhong,suit:2,rank:11,slot:9,range:1,category:1},
Card{kind:Shunshou,suit:0,rank:3,slot:9,range:1,category:1},
Card{kind:Shunshou,suit:0,rank:4,slot:9,range:1,category:1},
Card{kind:Shunshou,suit:0,rank:11,slot:9,range:1,category:1},
Card{kind:Shunshou,suit:3,rank:3,slot:9,range:1,category:1},
Card{kind:Shunshou,suit:3,rank:4,slot:9,range:1,category:1},
Card{kind:Guohe,suit:0,rank:3,slot:9,range:1,category:1},
Card{kind:Guohe,suit:0,rank:4,slot:9,range:1,category:1},
Card{kind:Guohe,suit:0,rank:12,slot:9,range:1,category:1},
Card{kind:Guohe,suit:1,rank:3,slot:9,range:1,category:1},
Card{kind:Guohe,suit:1,rank:4,slot:9,range:1,category:1},
Card{kind:Guohe,suit:2,rank:12,slot:9,range:1,category:1},
Card{kind:Jiedao,suit:1,rank:12,slot:9,range:1,category:1},
Card{kind:Jiedao,suit:1,rank:13,slot:9,range:1,category:1},
Card{kind:Wuxie,suit:0,rank:11,slot:9,range:1,category:1},
Card{kind:Wuxie,suit:1,rank:12,slot:9,range:1,category:1},
Card{kind:Wuxie,suit:1,rank:13,slot:9,range:1,category:1},
Card{kind:Lebu,suit:0,rank:6,slot:9,range:1,category:2},
Card{kind:Lebu,suit:1,rank:6,slot:9,range:1,category:2},
Card{kind:Lebu,suit:2,rank:6,slot:9,range:1,category:2},
Card{kind:Shandian,suit:0,rank:1,slot:9,range:1,category:2},
Card{kind:Hanbing,suit:0,rank:2,slot:0,range:2,category:3},
Card{kind:Renwang,suit:1,rank:2,slot:1,range:1,category:3},
Card{kind:Shandian,suit:2,rank:12,slot:9,range:1,category:2},
Card{kind:Wuxie,suit:3,rank:12,slot:9,range:1,category:1},
Card{kind:FireSha,suit:2,rank:4,slot:9,range:1,category:0},
Card{kind:FireSha,suit:2,rank:7,slot:9,range:1,category:0},
Card{kind:FireSha,suit:2,rank:10,slot:9,range:1,category:0},
Card{kind:FireSha,suit:3,rank:4,slot:9,range:1,category:0},
Card{kind:FireSha,suit:3,rank:5,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:0,rank:4,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:0,rank:5,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:0,rank:6,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:0,rank:7,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:0,rank:8,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:1,rank:5,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:1,rank:6,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:1,rank:7,slot:9,range:1,category:0},
Card{kind:ThunderSha,suit:1,rank:8,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:8,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:9,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:11,slot:9,range:1,category:0},
Card{kind:Shan,suit:2,rank:12,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:6,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:7,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:8,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:10,slot:9,range:1,category:0},
Card{kind:Shan,suit:3,rank:11,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:5,slot:9,range:1,category:0},
Card{kind:Tao,suit:2,rank:6,slot:9,range:1,category:0},
Card{kind:Tao,suit:3,rank:2,slot:9,range:1,category:0},
Card{kind:Tao,suit:3,rank:3,slot:9,range:1,category:0},
Card{kind:Jiu,suit:3,rank:9,slot:9,range:1,category:0},
Card{kind:Jiu,suit:0,rank:3,slot:9,range:1,category:0},
Card{kind:Jiu,suit:0,rank:9,slot:9,range:1,category:0},
Card{kind:Jiu,suit:1,rank:3,slot:9,range:1,category:0},
Card{kind:Jiu,suit:1,rank:9,slot:9,range:1,category:0},
Card{kind:Hualiu,suit:3,rank:13,slot:3,range:1,category:3},
Card{kind:Baiyin,suit:1,rank:1,slot:1,range:1,category:3},
Card{kind:Tengjia,suit:0,rank:2,slot:1,range:1,category:3},
Card{kind:Tengjia,suit:1,rank:2,slot:1,range:1,category:3},
Card{kind:Guding,suit:0,rank:1,slot:0,range:2,category:3},
Card{kind:Zhuque,suit:3,rank:1,slot:0,range:4,category:3},
Card{kind:Huogong,suit:2,rank:2,slot:9,range:1,category:1},
Card{kind:Huogong,suit:2,rank:3,slot:9,range:1,category:1},
Card{kind:Huogong,suit:3,rank:12,slot:9,range:1,category:1},
Card{kind:Tiesuo,suit:0,rank:11,slot:9,range:1,category:1},
Card{kind:Tiesuo,suit:0,rank:12,slot:9,range:1,category:1},
Card{kind:Tiesuo,suit:1,rank:10,slot:9,range:1,category:1},
Card{kind:Tiesuo,suit:1,rank:11,slot:9,range:1,category:1},
Card{kind:Tiesuo,suit:1,rank:12,slot:9,range:1,category:1},
Card{kind:Tiesuo,suit:1,rank:13,slot:9,range:1,category:1},
Card{kind:Wuxie,suit:2,rank:1,slot:9,range:1,category:1},
Card{kind:Wuxie,suit:2,rank:13,slot:9,range:1,category:1},
Card{kind:Wuxie,suit:0,rank:13,slot:9,range:1,category:1},
Card{kind:Bingliang,suit:0,rank:10,slot:9,range:1,category:2},
Card{kind:Bingliang,suit:1,rank:4,slot:9,range:1,category:2},
Card{kind:Muniu,suit:3,rank:5,slot:4,range:1,category:3},
];
#[test]
fn composition() {
    assert_eq!(
        DECK[..DEAL_SIZE].iter().filter(|c| c.kind == Muniu).count(),
        usize::from(!cfg!(feature = "no-muniu"))
    );
    for i in 0..4 {
        assert_eq!(DECK[..160].iter().filter(|c| c.suit == i).count(), 40)
    }
    assert_eq!(card(160).kind, Muniu);
    assert_eq!(card(160).slot, 4);
    assert_eq!(DECK.iter().filter(|c| c.red()).count(), 81)
}
