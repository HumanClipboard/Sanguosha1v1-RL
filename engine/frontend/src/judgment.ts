import type { EventRow, Game } from "./cards";

type TableView = Pick<Game, "actor" | "active" | "public">;

// onJudgeTake uses a different set of seat effects for the two themes.
const delayed: Record<number, [string, string]> = {
  29: ["lebusishu02", "EFF_LBSS"],
  30: ["shandian02", "EFF_shandian_01"],
  43: ["bingliangcunduan02", "EFF_Plot_BLCD"],
};

export function delayedClip(kind: number, classic: boolean) {
  const pair = delayed[kind];
  if (pair)
    return classic ? "skill/jinnang/" + pair[0] : "neweffect/" + pair[1];
}

// Revealed suit codes in the web API are one-based. Success means the
// judged effect applies (including a harmful delayed trick).
export function succeeds(kind: number, card: number[]) {
  const [, , , suit, rank] = card;
  switch (kind) {
    case 4:
      return suit === 3 || suit === 4;
    case 29:
      return suit !== 3;
    case 43:
      return suit !== 2;
    case 30:
      return suit === 1 && rank >= 2 && rank <= 9;
  }
}

function pending(g: TableView, seat: number) {
  // Judge pops the last card first. During a nullification prompt the
  // popped trick is already on the table (zone 8), even for a hidden AI.
  return g.public.filter(
    (c) =>
      delayed[c[2]] &&
      ((c[0] === 6 && c[1] === (seat === g.actor ? 1 : 2)) ||
        (c[0] === 8 && seat === g.active)),
  );
}

export function judgments(
  before: TableView,
  after: TableView & { events: EventRow[] },
) {
  const results = new Map<EventRow, { kind: number; success: boolean }>();
  const delayed: EventRow[][] = [[], []];
  function record(event: EventRow, kind: number) {
    const success = event[3] && succeeds(kind, event[3]);
    if (success != null) results.set(event, { kind, success });
  }
  after.events.forEach((event, i) => {
    if (event[0] !== "judge") return;
    const prev = after.events[i - 1];
    if (prev?.[0] === "activate" && prev[1] === event[1]) record(event, 4);
    else delayed[event[1]].push(event);
  });
  delayed.forEach((events, seat) => {
    if (!events.length) return;
    const remaining = pending(after, seat);
    const resolved = pending(before, seat).filter(
      (c) => !remaining.some((v) => v[2] === c[2]),
    );
    // A negated first trick leaves the table without a reveal. Any further
    // nullification choice suspends the step, so match from the end.
    events.forEach((event, i) => {
      const trick = resolved[events.length - 1 - i];
      if (trick) record(event, trick[2]);
    });
  });
  return results;
}
