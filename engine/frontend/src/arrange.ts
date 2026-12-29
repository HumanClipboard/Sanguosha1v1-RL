import type { Game } from "./cards";

export type ArrangeCard = { ref: number; card: number[]; id: string };
export type ArrangeView = {
  actor: number;
  waiting: ArrangeCard[];
  top: ArrangeCard[];
  bottom: ArrangeCard[];
  moving?: { id: string; verb: "Top" | "Bottom" };
  closing?: boolean;
};
export type ArrangeStep = {
  verb: "Top" | "Bottom";
  card: number[];
  waitIndex: number;
  completed: boolean;
};

const cardKey = (card: number[]) => `${card[2]}-${card[3]}-${card[4]}`;

export function arrangeFromGame(game: Game): ArrangeView {
  const waiting: ArrangeCard[] = [];
  const top: ArrangeCard[] = [];
  const bottom: ArrangeCard[] = [];
  for (const item of game.viewed) {
    const stage = item.card[9];
    if (stage === 1)
      waiting.push({ ...item, id: `w-${waiting.length}` });
    else if (stage === 2)
      top.push({ ...item, id: `t-${top.length}` });
    else if (stage === 3)
      bottom.push({ ...item, id: `b-${bottom.length}` });
  }
  return { actor: game.actor, waiting, top, bottom };
}

function findWaitIndex(
  beforeWaiting: { card: number[] }[],
  afterWaiting: { card: number[] }[],
  placedCard: number[],
): number {
  const target = cardKey(placedCard);
  const remaining = new Map<string, number>();
  for (const item of afterWaiting) {
    const key = cardKey(item.card);
    remaining.set(key, (remaining.get(key) ?? 0) + 1);
  }
  const exact = beforeWaiting.findIndex((item) => {
    const key = cardKey(item.card);
    const left = remaining.get(key) ?? 0;
    if (left > 0) {
      remaining.set(key, left - 1);
      return false;
    }
    return key === target;
  });
  if (exact >= 0) return exact;
  const fallback = beforeWaiting.findIndex((item) => cardKey(item.card) === target);
  return fallback >= 0 ? fallback : 0;
}

export function arrangeTransition(
  before: Game,
  after: Game,
  chosenVerb?: "Top" | "Bottom",
): ArrangeStep | null {
  if (before.choice !== "Arrange") return null;
  const beforeWaiting = before.viewed.filter(({ card }) => card[9] === 1);
  const beforeTop = before.viewed.filter(({ card }) => card[9] === 2);
  const beforeBottom = before.viewed.filter(({ card }) => card[9] === 3);
  if (!beforeWaiting.length) return null;

  if (after.choice === "Arrange") {
    const afterWaiting = after.viewed.filter(({ card }) => card[9] === 1);
    const afterTop = after.viewed.filter(({ card }) => card[9] === 2);
    const afterBottom = after.viewed.filter(({ card }) => card[9] === 3);
    if (afterTop.length === beforeTop.length + 1) {
      const card = afterTop[afterTop.length - 1].card;
      return {
        verb: "Top",
        card,
        waitIndex: findWaitIndex(beforeWaiting, afterWaiting, card),
        completed: false,
      };
    }
    if (afterBottom.length === beforeBottom.length + 1) {
      const card = afterBottom[afterBottom.length - 1].card;
      return {
        verb: "Bottom",
        card,
        waitIndex: findWaitIndex(beforeWaiting, afterWaiting, card),
        completed: false,
      };
    }
    return null;
  }

  if (beforeWaiting.length !== 1) return null;
  const beforeStage5 = before.viewed.filter(({ card }) => card[9] === 5);
  const afterStage5 = after.viewed.filter(({ card }) => card[9] === 5);
  const verb: "Top" | "Bottom" =
    after.arranged?.verb ??
    chosenVerb ??
    (after.actor === before.actor &&
    afterStage5.length > beforeBottom.length + beforeStage5.length
      ? "Bottom"
      : "Top");
  return {
    verb,
    card: beforeWaiting[0].card,
    waitIndex: 0,
    completed: true,
  };
}
