import type { Policy } from "./api";
import { heroIds, namedHeroes, profile, type HeroId } from "./heroes.ts";
import type { Model } from "./tableCatalog.ts";

// An empty slot is undefined. Only an explicit null means a blank opponent.
export type Lineup = { hero: HeroId; rival: HeroId | null };
export type TableOptions = Lineup & {
  watch: boolean;
  run: string;
  opponent: string;
  policy: Policy;
  seat: 0 | 1;
  hp: number;
  seed: number;
  randomSeed: boolean;
};
export type Draft = Omit<TableOptions, keyof Lineup | "run" | "opponent"> &
  Partial<Pick<TableOptions, keyof Lineup | "run" | "opponent">>;

const lineupKey = "sgs.table.lineup";

export function readLineup(): (Lineup & { hp: number }) | undefined {
  try {
    const { hero, rival, hp } = JSON.parse(
      localStorage.getItem(lineupKey) ?? "{}",
    );
    if (
      heroIds.includes(hero) &&
      (rival === null || heroIds.includes(rival)) &&
      Number.isInteger(hp) &&
      hp >= 1 &&
      hp <= 10000
    )
      return { hero, rival, hp };
  } catch {}
}

export function rememberLineup({ hero, rival, hp }: TableOptions) {
  try {
    localStorage.setItem(lineupKey, JSON.stringify({ hero, rival, hp }));
  } catch {}
}

export function newDraft(): Draft {
  return {
    hp: 10000,
    ...readLineup(),
    watch: true,
    seat: 0,
    seed: 42,
    randomSeed: false,
    policy: "argmax",
  };
}

export function randomLineup(): Lineup {
  const pick = (ids: HeroId[]) => ids[Math.floor(Math.random() * ids.length)];
  const hero = pick(namedHeroes);
  const others = namedHeroes.filter((id) => id !== hero);
  return { hero, rival: others.length ? pick(others) : hero };
}

export function changeLineup(draft: Draft, pair: Partial<Lineup>): Draft {
  const next = { ...draft, ...pair };
  if (next.hero !== draft.hero) next.run = undefined;
  if (next.rival !== draft.rival) next.opponent = undefined;
  return next;
}

export function swapLineup(draft: Draft): Draft {
  const { hero, rival, run, opponent } = draft;
  if (!hero || !rival) return draft;
  return { ...draft, hero: rival, rival: hero, run: opponent, opponent: run };
}

export function fromModel(model: Model) {
  return {
    hero: model.hero,
    rival: model.rival ?? null,
    watch: true,
    run: model.id,
    opponent: model.id,
  };
}

export function swapSeats(match: TableOptions, draft: Draft) {
  const seat: TableOptions["seat"] = match.seat === 0 ? 1 : 0;
  return { match: { ...match, seat }, draft: { ...draft, seat } };
}

export function matchRequest(options: TableOptions) {
  const { randomSeed, ...request } = options;
  if (randomSeed) request.seed = crypto.getRandomValues(new Uint32Array(1))[0];
  if (!request.watch) request.run = "";
  if (request.rival) request.hp = profile(request.rival).hp;
  return request;
}
