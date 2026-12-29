import React from "react";
import { skillInfo } from "./HeroSkills";
import { Policy } from "./api";
import { heroName, HeroId, rivalName } from "./heroes";
export const names =
  "无 杀 闪 桃 八卦阵 绝影 的卢 爪黄飞电 赤兔 大宛 紫骍 诸葛连弩 雌雄双股剑 青釭剑 青龙偃月刀 丈八蛇矛 贯石斧 方天画戟 麒麟弓 五谷丰登 桃园结义 南蛮入侵 万箭齐发 决斗 无中生有 顺手牵羊 过河拆桥 借刀杀人 无懈可击 乐不思蜀 闪电 寒冰剑 仁王盾 火杀 雷杀 酒 骅骝 白银狮子 藤甲 古锭刀 朱雀羽扇 火攻 铁索连环 兵粮寸断 木牛流马".split(
    " ",
  );
export function equipmentLayout(gear: number[][]) {
  const present = (slot: number) => gear.some((c) => c[6] === slot);
  if (!present(4)) return "";
  return present(2) && present(3) ? " hasTreasure crowded" : " hasTreasure";
}

export const verbs: Record<string, string> = {
  Pass: "过",
  DrawMany: "摸 X 弃一",
  DiscardMany: "摸一弃 X",
  Pick: "选择",
  Play: "使用",
  Respond: "响应",
  Activate: "发动",
  Hidden: "随机手牌",
  Recast: "重铸",
  Store: "扣置",
  Transfer: "移交",
  Invoke: "发动技能",
  Top: "置于牌顶",
  Bottom: "置于牌底",
  Amplify: "此牌伤害 +1",
  Gift: "对手摸一张",
  Refill: "摸三张，本回合停用情势",
  Confirm: "确认选择",
};
export const phases =
  "等待 准备 出牌 弃置 无懈可击 选择区域 移交木牛 响应 展示手牌 火攻 五谷丰登 朱雀羽扇 出闪 追击 寒冰剑 麒麟弓 贯石斧 求桃 丈八蛇矛".split(
    " ",
  );
export type Move = {
  ref: number;
  verb: string;
  skill?: string | null;
  target: number;
  card: number[] | null;
  mode: number;
  probability: number | null;
  preferred?: boolean;
};
export type Game = {
  hero: HeroId;
  rival: HeroId | null;
  viewed: { ref: number; card: number[] }[];
  policy: Policy;
  inspected: { ref: number; card: number[] }[];
  home: number[][];
  away?: number[][];
  arranged?: {
    seat: number;
    verb: "Top" | "Bottom";
    card: number[] | null;
  } | null;
  watch: boolean;
  versions?: (number | null)[];
  events: EventRow[];
  refs: number[];
  active: number;
  deck_count: number;
  trash: number;
  estimate: {
    value: number;
    score?: number;
  } | null;
  players: {
    hp: number;
    max: number;
    hand: number;
    chain: boolean;
    equip: number;
    judge: number;
    camp: boolean;
    limit: number;
    skills: Record<string, number[]>;
  }[];
  sj: number;
  actor: number;
  turn: number;
  result: number;
  public: number[][];
  context: number[][];
  remaining: number;
  cards: number[][];
  choices: Move[];
  ai: boolean;
  decision: number;
  skill?: string | null;
  choice?: "Invoke" | "Effect" | "PickOne" | "PickMany" | "Arrange" | null;
  index: number;
  total: number | null;
};
export type EventRow = [string, number, number, number[] | null, number];
export function label(c: number[]) {
  return (
    " ♠♣♥♦"[c[3]] +
    (c[4] === 10 ? "10" : " A23456789TJQK"[c[4]]) +
    " " +
    names[c[2]]
  );
}
export function who(g: Game, i: number) {
  if (i === 2) return "天候";
  const name = i === g.sj ? heroName(g.hero) : rivalName(g.rival);
  return g.hero === g.rival ? name + (i === 0 ? "（先）" : "（后）") : name;
}
export function describe(g: Game, m: Move) {
  if (g.skill === "Poxi")
    return m.card ? "弃" + who(g, m.target) + " " + label(m.card) : "不弃牌";
  if (g.skill === "Jieying")
    return m.verb === "Pass" ? "保留营" : "移营给" + who(g, m.target);
  if (g.skill === "Zhizhe" && m.card) return "复制 " + label(m.card);
  if (g.skill === "Xiongmu" && g.choice === "PickMany")
    return m.card
      ? "置入牌堆 " + label(m.card)
      : "确认置换 " + g.remaining + " 张";
  if (g.skill === "Zhiheng")
    return m.card ? "弃置 " + label(m.card) : "确认制衡 " + g.remaining + " 张";
  if (m.verb === "Invoke" && m.skill)
    return "发动" + (skillInfo[m.skill]?.name ?? m.skill);
  if (m.verb === "Gift") return who(g, m.target) + "摸一张";
  if (m.verb === "Pass") return g.decision === 2 ? "结束出牌" : "跳过";
  return [
    verbs[m.verb],
    m.card ? label(m.card) : "",
    m.mode ? "双方" : m.target !== g.actor ? "→ " + who(g, m.target) : "",
  ]
    .join(" ")
    .trim();
}
export function describeEvent(g: Game, [kind, a, b, card, n]: EventRow) {
  const action: Record<string, string> = {
    pass: "跳过",
    zhiheng: "制衡，弃置并摸取 " + n + " 张牌",
    yingzi: "英姿，多摸一张牌",
    jincui: "尽瘁，体力调至 " + n + "，查看并整理牌堆顶",
    qingshi:
      "情势，" +
      [
        "",
        "对" + who(g, b) + "的伤害加一",
        "令对手摸一张",
        "摸三张，本回合停用情势",
      ][n],
    zhizhe: "智哲，复制一张手牌",
    reclaim: "智哲，收回复制牌",
    xiongmu: n ? "雄幕，置入 " + n + " 张牌并检索点数 8" : "发动雄幕",
    reduce: "雄幕，首次伤害减一",
    zhangcai: "彰才，摸 " + n + " 张牌",
    ruxian: "儒贤，彰才扩展至所有点数",
    poxi: "发动魄袭，查看对方手牌",
    camp: "发动劫营，获得营标记",
    giveCamp: "将营移给" + who(g, b),
    raid: "劫营，收取对方 " + n + " 张手牌",
    loseMax: "魄袭，体力上限减一",
    endPlay: "魄袭，结束出牌，本回合手牌上限减一",
    drawMany: "英魂 · 摸 " + n + " 弃一",
    discardMany: "英魂 · 摸一弃 " + n,
    play: "使用",
    respond: "打出",
    material: "丈八蛇矛，使用材料",
    virtualPlay: "使用虚拟" + names[n],
    virtualRespond: "打出虚拟" + names[n],
    discard: "弃置",
    turn: "回合开始",
    activate: "发动技能",
    draw: "摸 " + n + " 张牌",
    take: "获得",
    store: "扣置辎重",
    recast: "重铸",
    transfer: "移交木牛",
    judge: "判定",
    reveal: "展示",
    heal: "回复 " + n + " 点体力",
    fire: "受到 " + n + " 点火焰伤害",
    thunder: "受到 " + n + " 点雷电伤害",
    damage: "受到 " + n + " 点伤害",
  };
  const target = ["fire", "thunder", "damage", "take", "raid"].includes(kind)
    ? b
    : a;
  return (
    who(g, target) +
    "　" +
    action[kind] +
    (card ? " " + label(card) : "") +
    (kind === "play" ? (n ? " → 双方" : a !== b ? " → " + who(g, b) : "") : "")
  );
}
const suits = ["", "spade", "club", "heart", "diamond"];

export function Face({ card }: { card?: number[] | null }) {
  if (!card) return <span className="face back" />;
  const rank = label(card).split(" ")[0].slice(1);
  const color = card[3] >= 3 ? "red" : "black";
  return (
    <span className="face" role="img" aria-label={label(card)}>
      <img src={`/table/card-${card[2]}.webp`} draggable={false} alt="" />
      <span className="pip">
        <img src={`/table/other_${color}_${rank}.webp`} alt="" />
        <img src={`/table/other_${suits[card[3]]}.webp`} alt="" />
      </span>
      {card[0] !== 11 &&
        (!!card[9] ? (
          <small>已选</small>
        ) : card[13] ? (
          <small>禁用</small>
        ) : card[12] ? (
          <small>智哲</small>
        ) : card[14] ? (
          <small>雄幕</small>
        ) : card[0] === 7 ? (
          <small>木牛</small>
        ) : null)}
    </span>
  );
}
