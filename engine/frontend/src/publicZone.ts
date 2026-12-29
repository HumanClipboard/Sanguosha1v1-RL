import { equipmentKinds } from "./cardEffects.ts";

const sameFace = (a: number[], b: number[]) =>
  a[2] === b[2] && a[3] === b[3] && a[4] === b[4];

export const sideForSeat = (seat: number, actor: number) =>
  seat === actor ? 1 : 2;

export const ownerOfPublic = (card: number[], actor: number) =>
  card[1] === 1 ? actor : 1 - actor;

export const equipSlotOf = (kind: number) =>
  equipmentKinds.findIndex((group) => group.includes(kind));

export function toActorSide(
  card: number[],
  fromActor: number,
  toActor: number,
): number[] {
  if ((card[0] !== 5 && card[0] !== 6) || fromActor === toActor) return card;
  const copy = card.slice();
  copy[1] = sideForSeat(ownerOfPublic(card, fromActor), toActor);
  return copy;
}

export function removeDiscardedPublic(
  currentPublic: number[][],
  beforeActor: number,
  afterPublic: number[][],
  afterActor: number,
  seat: number,
  face: number[],
): { removed?: number[]; nextPublic: number[][] } {
  const beforeSide = sideForSeat(seat, beforeActor);
  const afterSide = sideForSeat(seat, afterActor);
  const matches = (c: number[], side: number) =>
    (c[0] === 5 || c[0] === 6) && c[1] === side && sameFace(c, face);
  const currentCount = currentPublic.filter((c) =>
    matches(c, beforeSide),
  ).length;
  const afterCount = afterPublic.filter((c) => matches(c, afterSide)).length;
  if (currentCount <= afterCount) return { nextPublic: currentPublic };
  const idx = currentPublic.findIndex((c) => matches(c, beforeSide));
  if (idx < 0) return { nextPublic: currentPublic };
  const removed = currentPublic[idx];
  return {
    removed,
    nextPublic: currentPublic.filter((c) => c !== removed),
  };
}

export function removeReplacedEquip(
  currentPublic: number[][],
  beforeActor: number,
  afterPublic: number[][],
  afterActor: number,
  seat: number,
  playedCard: number[],
): { replaced?: number[]; nextPublic: number[][] } {
  const slot = equipSlotOf(playedCard[2]);
  if (slot < 0) return { nextPublic: currentPublic };
  const stillOnTable = afterPublic.some(
    (c) => c[0] === 8 && sameFace(c, playedCard),
  );
  const installed = afterPublic.some(
    (c) =>
      c[0] === 5 &&
      c[1] === sideForSeat(seat, afterActor) &&
      c[6] === slot &&
      sameFace(c, playedCard),
  );
  if (stillOnTable || !installed) return { nextPublic: currentPublic };
  const beforeSide = sideForSeat(seat, beforeActor);
  const old = currentPublic.find(
    (c) => c[0] === 5 && c[1] === beforeSide && c[6] === slot,
  );
  if (!old) return { nextPublic: currentPublic };
  return {
    replaced: old,
    nextPublic: currentPublic.filter((c) => c !== old),
  };
}

export function findPendingReplacedEquips(
  currentPublic: number[][],
  beforeActor: number,
  afterPublic: number[][],
  afterActor: number,
  beforePublic: number[][],
): { owner: number; replaced: number[] }[] {
  const result: { owner: number; replaced: number[] }[] = [];
  for (const old of currentPublic) {
    if (old[0] !== 5) continue;
    const owner = ownerOfPublic(old, beforeActor);
    const incoming = afterPublic.find(
      (c) =>
        c[0] === 5 &&
        c[1] === sideForSeat(owner, afterActor) &&
        c[6] === old[6],
    );
    if (!incoming) continue;
    const isReplacement =
      !sameFace(old, incoming) ||
      (beforePublic.some((c) => c[0] === 8 && sameFace(c, incoming)) &&
        !afterPublic.some((c) => c[0] === 8 && sameFace(c, incoming)));
    if (isReplacement) result.push({ owner, replaced: old });
  }
  return result;
}

export function transferPublicEquip(
  currentPublic: number[][],
  beforeActor: number,
  fromSeat: number,
  toSeat: number,
  slot: number,
): { moved?: number[]; nextPublic: number[][] } {
  const fromSide = sideForSeat(fromSeat, beforeActor);
  const toSide = sideForSeat(toSeat, beforeActor);
  const card = currentPublic.find(
    (c) => c[0] === 5 && c[1] === fromSide && c[6] === slot,
  );
  if (!card) return { nextPublic: currentPublic };
  const copy = card.slice();
  copy[1] = toSide;
  return {
    moved: card,
    nextPublic: currentPublic.map((c) => (c === card ? copy : c)),
  };
}

export function installPublicCard(
  currentPublic: number[][],
  beforeActor: number,
  installedCard: number[],
  afterActor: number,
): number[][] {
  const mapped = toActorSide(installedCard, afterActor, beforeActor);
  if (mapped[0] === 5) {
    return [
      ...currentPublic.filter(
        (c) => !(c[0] === 5 && c[1] === mapped[1] && c[6] === mapped[6]),
      ),
      mapped,
    ];
  }
  if (mapped[0] === 6) {
    const exists = currentPublic.some(
      (c) => c[0] === 6 && c[1] === mapped[1] && sameFace(c, mapped),
    );
    return exists ? currentPublic : [...currentPublic, mapped];
  }
  return currentPublic;
}
