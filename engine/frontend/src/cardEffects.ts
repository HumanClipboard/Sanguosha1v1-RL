import type { EventRow, Game } from "./cards";

// Public play events carry only kind, suit and rank. Slot order follows the engine.
export const equipmentKinds = [
  [11, 12, 13, 14, 15, 16, 17, 18, 31, 39, 40],
  [4, 32, 37, 38],
  [8, 9, 10],
  [5, 6, 7, 36],
  [44],
];

// Only cards announced when played have an entry here.
const voiceFiles: Record<number, string> = {
  1: "sha",
  2: "shan",
  19: "wugu",
  20: "taoyuan",
  21: "nanman",
  22: "wanjian_voice",
  23: "juedou",
  24: "wuzhong",
  25: "shunshou",
  26: "guohe",
  27: "jiedao",
  28: "wuxie",
  29: "lebu",
  30: "shandian",
  33: "sha_fire",
  34: "sha_thunder",
  35: "jiu",
  41: "huogong",
  42: "tiesuo",
  43: "bingliang",
};

// SGS-Equipment-Sounds/index.csv uses different IDs from the engine.
// Only the 触发 group is valid here. The home seat is always Sun Jian.
export const gear: Record<
  number,
  { clip: string; sound: string; away?: string }
> = {
  4: { clip: "baguazhen01", sound: "3d_16_spell3" },
  11: { clip: "zhugeliannu01", sound: "3d_23_spell3" },
  12: { clip: "cixiongjian01", sound: "3d_24_spell3", away: "3d_24_spell4" },
  13: { clip: "qinggangjian01", sound: "3d_25_spell3", away: "3d_25_spell4" },
  14: { clip: "qinglongdao01", sound: "3d_26_spell3", away: "3d_26_spell4" },
  15: { clip: "zhangbamao01", sound: "3d_27_spell3" },
  16: { clip: "guanshifu01", sound: "3d_28_spell3" },
  17: { clip: "fangtianji01", sound: "3d_29_spell3" },
  18: { clip: "qilingong01", sound: "3d_30_spell4" },
  31: { clip: "hanbingjian01", sound: "3d_201_spell3" },
  32: { clip: "renwangdun01", sound: "3d_200_spell3" },
  37: { clip: "baiyinshizi01", sound: "3d_89_spell3" },
  38: { clip: "tengjia01", sound: "3d_88_spell3" },
  39: { clip: "gudingdao01", sound: "3d_86_spell3" },
  40: { clip: "zhugeyushan01", sound: "3d_87_spell3", away: "3d_87_spell4" },
};

export function activationSound(
  { id, seat, burn, removed }: EquipmentCue,
  home: number,
) {
  if (id === 38 && burn) return "gear/3d_88_spell4";
  if (id === 37 && removed) return "gear/3d_89_spell4";
  const { sound, away } = gear[id];
  return "gear/" + (seat !== home && away ? away : sound);
}

const slash = (k?: number) => k === 1 || k === 33 || k === 34;

// In a duel, elemental propagation returns to the original attacker.
// Borrowed Sword (27) also starts a real Slash, unlike Duel or Barbarians.
export function isSlashHit(a: number, b: number, source?: number) {
  return a < 2 && a !== b && (slash(source) || source === 27);
}

// The short slot sound belongs to the end of the card flight. It is not
// the weapon or armor skill, even when replacing an equipped card.
export function landingSound([kind, , , card]: EventRow) {
  if (kind !== "play" || !card) return;
  const slot = equipmentKinds.findIndex((group) => group.includes(card[2]));
  if (slot >= 0) return "equip" + (slot + 1);
}

export function eventClips(
  [kind, , , card, n]: EventRow,
  source?: number,
  ranked = false,
  chained = false,
): ["card" | "battle", string][] {
  if (kind === "heal") return [["battle", "recover"]];
  if (kind === "store") return [["battle", "gear/3d_700_spell3"]];
  if (["fire", "damage", "thunder"].includes(kind)) {
    // seat_Hurt uses the normal / elemental hit for direct damage. The
    // health bar has an independent sound, also for AOE and propagation.
    const hp: ["battle", string] = ["battle", "hit/diaoxue"];
    if (chained || source === 21 || source === 22) return [hp];
    const level = n >= 4 ? 3 : n >= 2 ? 2 : 1;
    const effect =
      kind === "damage"
        ? "level" + level + (ranked ? "_0" : "_1")
        : kind === "fire"
          ? "6_spell2"
          : "7_spell2";
    return [["battle", "hit/3d_1_" + effect], hp];
  }
  if (kind === "discard" || kind === "judge") return [["battle", kind]];
  if (!card || (kind !== "play" && kind !== "respond")) return [];

  const id = card[2];
  return voiceFiles[id] ? [["card", "audio/" + voiceFiles[id]]] : [];
}

export type EquipmentCue = {
  id: number;
  seat: number;
  burn?: boolean;
  removed?: boolean;
};
export type Resolution = {
  lastSlash: number;
  slashes: number;
  card?: number;
  wine?: boolean;
  boosted?: boolean;
  vine?: { seat: number; canceled: boolean };
  fan?: { seat: number; armor: number };
  chainTarget?: number;
};

// Seeking a replay clears the local history. A pending response still has
// a public cause. Spear's context card is a material, not the attack.
export function pendingSource(before: Game, previous?: number) {
  if (before.decision === 18) return before.remaining || 1;
  if (before.decision === 4 || before.decision === 7)
    return before.context[0]?.[2] ?? previous;
  if (
    before.decision === 0 &&
    before.actor === before.active &&
    !before.public.some((c) => c[0] === 8)
  )
    return undefined;
  if (previous != null) return previous;
  if (before.decision >= 11 && before.decision <= 16) return 1;
  return before.public.find((c) => c[0] === 8)?.[2];
}

function equipped(game: Game, owner: number, slot: number) {
  return game.public.find(
    (c) =>
      c[0] === 5 && c[1] === (owner === game.actor ? 1 : 2) && c[6] === slot,
  )?.[2];
}

// The Bow and Ice Sword have a second sound at the target, separate from
// activation. Only use public discards, never the hidden hand or AI choices.
export function equipmentImpact(
  before: Game,
  after: Game,
  event: EventRow,
  source?: number,
) {
  const [kind, a, b, card] = event;
  if (
    ["damage", "fire", "thunder"].includes(kind) &&
    isSlashHit(a, b, source) &&
    equipped(before, a, 0) === 18 &&
    after.events.some(
      ([k, seat, , c]) =>
        k === "discard" &&
        seat === b &&
        c &&
        (equipmentKinds[2].includes(c[2]) || equipmentKinds[3].includes(c[2])),
    )
  )
    return "gear/3d_30_spell3";
  if (
    kind !== "discard" ||
    !card ||
    before.actor === a ||
    equipped(before, 1 - a, 0) !== 31
  )
    return;
  // Move with a positive remaining count is the Ice Sword's forced discard.
  // For a hidden prompt, the attack must still be on the table.
  const ice =
    (before.decision === 5 && before.remaining > 0) ||
    (before.decision === 0 &&
      isSlashHit(1 - a, a, source) &&
      before.public.some((c) => c[0] === 8));
  if (!ice) return;
  const onSeat = (g: Game) =>
    g.public.some(
      (c) =>
        c[0] === 5 &&
        c[1] === (a === g.actor ? 1 : 2) &&
        c[2] === card[2] &&
        c[3] === card[3] &&
        c[4] === card[4],
    );
  return onSeat(before) && !onSeat(after)
    ? "gear/3d_201_spell4"
    : "gear/3d_201_spell5";
}

// The engine can stop at a response prompt with no visible event. Retain
// just the public target and cancellation parity through those prompts.
export function equipmentTriggers(
  before: Game,
  after: Game,
  event: EventRow,
  state: Resolution,
): EquipmentCue[] {
  const [kind, a, b, card, n] = event;
  const id = card?.[2];
  const weapon = equipped(before, a, 0);
  const armor = equipped(before, b, 1);
  const cues: EquipmentCue[] = [];
  if (kind === "turn") {
    state.wine = state.boosted = false;
    state.vine = state.fan = undefined;
  }
  if (kind === "play" && id === 35) state.wine = true;
  if (kind === "play" && (id === 21 || id === 22) && armor === 38) {
    state.vine = { seat: b, canceled: false };
  }
  if (kind === "respond" && id === 28 && state.vine)
    state.vine.canceled = !state.vine.canceled;
  if (kind === "activate") {
    // A hidden AI prompt still reveals the activation, equipped card and
    // resulting judgment. Never infer an ability from a hand card.
    if (
      equipped(before, a, 1) === 4 &&
      after.events.some((e) => e[0] === "judge" && e[1] === a)
    )
      cues.push({ id: 4, seat: a });
    else if (weapon && [15, 16, 31, 40].includes(weapon)) {
      cues.push({ id: weapon, seat: a });
      if (weapon === 40 && state.fan?.armor === 38) state.fan = undefined;
    }
  }
  if (
    kind === "discard" &&
    equipped(before, 1 - a, 0) === 18 &&
    (before.decision === 15 ||
      (id &&
        [...equipmentKinds[2], ...equipmentKinds[3]].includes(id) &&
        after.events.some(
          (e) =>
            e[1] === 1 - a &&
            e[2] === a &&
            ["damage", "fire", "thunder"].includes(e[0]),
        )))
  )
    cues.push({ id: 18, seat: 1 - a });
  if (kind === "heal" && armor === 37 && equipped(after, b, 1) !== 37)
    cues.push({ id: 37, seat: b, removed: true });

  const follow =
    kind === "respond" &&
    weapon === 14 &&
    slash(id) &&
    (before.decision === 13 || (before.decision === 0 && slash(state.card)));
  const attack =
    slash(id) &&
    (kind === "play" ||
      follow ||
      (kind === "respond" &&
        (a !== b || state.card === 27) &&
        state.card !== 21 &&
        state.card !== 23));
  if (attack && card) {
    const target = 1 - a;
    const defense = equipped(before, target, 1);
    const black = card[3] <= 2;
    state.boosted = state.wine && a === before.active;
    if (state.boosted) state.wine = false;
    if (follow) cues.push({ id: 14, seat: a });
    if (
      kind === "play" &&
      weapon === 11 &&
      state.slashes >= (before.players?.[a]?.camp ? 3 : 2)
    )
      cues.push({ id: 11, seat: a });
    if (weapon === 13 && defense) cues.push({ id: 13, seat: a });
    else if (
      weapon === 40 &&
      id === 1 &&
      (defense === 38 || (defense === 32 && black))
    )
      state.fan = { seat: target, armor: defense };
    else if ((defense === 32 && black) || (defense === 38 && id === 1))
      cues.push({ id: defense, seat: target });
  }
  if (["damage", "fire", "thunder"].includes(kind)) {
    const hit = isSlashHit(a, b, state.card);
    const extra = hit && weapon === 39 && !before.players[b].hand;
    if (extra) cues.push({ id: 39, seat: a });
    if (!(hit && weapon === 13)) {
      if (kind === "fire" && armor === 38 && n > 1)
        cues.push({ id: 38, seat: b, burn: true });
      if (
        armor === 37 &&
        n === 1 &&
        (a === 2 || extra || (hit && state.boosted))
      )
        cues.push({ id: 37, seat: b });
    }
  }
  return cues;
}

export function resolvedArmor(
  after: Game,
  state: Resolution,
): EquipmentCue | undefined {
  if (
    state.vine &&
    !after.public.some((c) => c[0] === 8 && (c[2] === 21 || c[2] === 22))
  ) {
    const { seat, canceled } = state.vine;
    state.vine = undefined;
    if (!canceled) return { id: 38, seat };
  }
  if (state.fan && !after.public.some((c) => c[0] === 8 && c[2] === 1)) {
    const { seat, armor } = state.fan;
    state.fan = undefined;
    return { id: armor, seat };
  }
}
