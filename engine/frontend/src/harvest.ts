import type { EventRow, Game } from "./cards";

export type HarvestCard = { face: number[]; owner?: number };
const sameFace = (a: number[], b: number[]) =>
  a[2] === b[2] && a[3] === b[3] && a[4] === b[4];

// Only the public harvest zone survives an arbitrary replay seek. During
// continuous play retain claimed cards in their original positions.
export function harvestCards(
  game: Game,
  slots: HarvestCard[] = [],
): HarvestCard[] {
  const cards = game.public.filter((c) => c[0] === 9);
  const left = slots.filter((slot) => slot.owner == null);
  if (
    cards.length &&
    cards.length === left.length &&
    cards.every((face, i) => sameFace(face, left[i].face))
  )
    return slots;
  return cards.map((face) => ({ face }));
}

export function harvestPick(
  slots: HarvestCard[],
  events: EventRow[],
  preferred?: number,
) {
  const take = events.find(
    ([kind, a, b, card]) => kind === "take" && a === b && card,
  );
  if (!take) return;
  const matches = ({ face, owner }: HarvestCard) =>
    owner == null && sameFace(face, take[3]!);
  const index =
    preferred != null && slots[preferred] && matches(slots[preferred])
      ? preferred
      : slots.findIndex(matches);
  if (index < 0) return;
  return {
    index,
    slots: slots.map((slot, i) =>
      i === index ? { ...slot, owner: take[2] } : slot,
    ),
  };
}

export function harvestActions(game: Game, slots: HarvestCard[]) {
  // Equal faces are distinct choices. Match each public row at most once.
  const picks =
    game.decision === 10 && !game.ai
      ? game.choices
          .map((m, index) => ({ m, index }))
          .filter(({ m }) => m.verb === "Pick" && m.card?.[0] === 9)
          .sort((a, b) => a.m.ref - b.m.ref)
      : [];
  return slots.map(({ face, owner }) => {
    if (owner != null) return;
    const i = picks.findIndex(({ m }) => sameFace(face, m.card!));
    if (i >= 0) return picks.splice(i, 1)[0].index;
  });
}
