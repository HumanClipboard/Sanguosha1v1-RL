import type { EventRow, Game } from "./cards";

export const minSpeed = 0.25;
export const speedOptions = [0.5, 1, 2, 4];
export const validSpeed = (speed: number) =>
  Number.isFinite(speed) && speed >= minSpeed;

export function replayPosition(value: string, total: number): number | null {
  const text = value.trim();
  if (!/^\d+$/.test(text)) return null;
  const n = Number(text);
  return Number.isSafeInteger(n) && n <= total ? n : null;
}

export const defaultPace = {
  gap: 80,
  hit: 80,
  harvest: 1000,
  ranked: false,
};
export type Pace = typeof defaultPace;

export const fastSpeed = 32;

// At high rates individual animations are shorter than a display frame.
// Budget half a second of animation per decision at 1×, and refresh the
// board roughly every 40 ms. The server can return a partial batch.
export function fastForward(speed: number, pace: Pace) {
  if (speed < fastSpeed) return;
  const stepMs = (500 + pace.gap) / speed;
  return { stepMs, count: Math.min(512, Math.max(1, Math.round(40 / stepMs))) };
}

export const skillEvents: Record<string, string> = {
  zhiheng: "制衡", yingzi: "英姿",
  drawMany: "英魂", discardMany: "英魂", poxi: "魄袭", giveCamp: "劫营",
  jincui: "尽瘁", qingshi: "情势", zhizhe: "智哲", reclaim: "智哲",
  xiongmu: "雄幕", reduce: "雄幕", zhangcai: "彰才", ruxian: "儒贤",
};
export const isSkill = (kind: string) => Object.hasOwn(skillEvents, kind);

// Keep the most recent events in each visual layer. Never queue a whole
// batch behind an animation or synthesize cards from a player's hand.
export function fastScene(events: EventRow[]) {
  const cards: EventRow[] = [];
  let skill: EventRow | undefined,
    beam: EventRow | undefined,
    impact: EventRow | undefined,
    counter: EventRow | undefined,
    flight: EventRow | undefined,
    play: EventRow | undefined;
  for (const event of events) {
    const [kind, a, b, card, n] = event;
    if (
      card &&
      ["play", "respond", "material", "discard", "judge", "reveal", "recast"].includes(kind)
    )
      cards.push(event);
    if (kind === "play") play = event;
    if (isSkill(kind)) skill = event;
    if ((kind === "play" && (a !== b || n)) || (isSkill(kind) && a !== b))
      beam = event;
    if (["heal", "damage", "fire", "thunder"].includes(kind)) impact = event;
    if (kind === "respond" && (card?.[2] === 2 || card?.[2] === 28))
      counter = event;
    if ((kind === "draw" && n > 0) || kind === "take") flight = event;
    if (kind === "xiongmu" && n > 0) flight = ["draw", a, a, null, n];
  }
  return { cards: cards.slice(-4), skill, beam, impact, counter, flight, play };
}

export const delays = [
  { key: "gap", label: "出牌间隔", max: 1200 },
  { key: "hit", label: "命中前停顿", max: 600 },
  { key: "harvest", label: "五谷选牌停留", max: 2400 },
] as const;

export function readPace(value: string | null): Pace {
  try {
    const saved = JSON.parse(value ?? "null");
    if (
      typeof saved?.ranked === "boolean" &&
      delays.every(
        ({ key, max }) =>
          Number.isFinite(saved[key]) && saved[key] >= 0 && saved[key] <= max,
      )
    )
      return {
        gap: saved.gap,
        hit: saved.hit,
        harvest: saved.harvest,
        ranked: saved.ranked,
      };
  } catch {
    /* Ignore corrupt preferences. */
  }
  return defaultPace;
}

// Extra time after the visible animations have finished. Silent intermediate
// picks and passes have no new scene to hold. Keep a distinct viewing time
// for public Harvest choices, including a hidden opponent's decision.
export function stepDelay(game: Game, pace: Pace, speed: number) {
  if (
    (game.decision === 10 || game.decision === 0) &&
    game.public.some((c) => c[0] === 9)
  )
    return pace.harvest / speed;
  if (game.choice === "Arrange") {
    const fresh = !game.viewed.some(({ card }) => card[9] === 2 || card[9] === 3);
    return Math.max(pace.gap, fresh ? 380 : 220) / speed;
  }
  if (game.skill === "Poxi") return Math.max(pace.gap, pace.harvest / 2) / speed;
  return game.index && !game.events.length ? 0 : pace.gap / speed;
}
