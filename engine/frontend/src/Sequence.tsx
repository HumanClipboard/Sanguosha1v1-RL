import React, { useLayoutEffect, useRef } from "react";
import { flushSync } from "react-dom";
import {
  EventRow,
  Face,
  Game,
  describeEvent,
  label,
  names,
  who,
} from "./cards";
import { judgments } from "./judgment";
import { fastScene, isSkill, skillEvents } from "./playback";
import {
  arrangeFromGame,
  arrangeTransition,
  type ArrangeView,
} from "./arrange";
import {
  activationSound,
  equipmentImpact,
  landingSound,
  pendingSource,
  equipmentTriggers,
  resolvedArmor,
  type EquipmentCue,
  type Resolution,
} from "./cardEffects";
import {
  findPendingReplacedEquips,
  installPublicCard,
  removeDiscardedPublic,
  removeReplacedEquip,
  sideForSeat,
  transferPublicEquip,
} from "./publicZone";
import { effects } from "./skeleton";
import { FxCanvasHandle, FxCommand } from "./FxCanvas";
import {
  center,
  collectPath,
  dealPoint,
  flipJudgment,
  gained,
  HandCard,
  handOf,
  Point,
  rearrange,
  reducedMotion,
  timing,
  sineOut,
} from "./cardMotion";

export type PublicCard = {
  face: number[];
  caption: string;
  id: string;
  turning?: boolean;
  success?: boolean;
};
export type Cue = {
  id: string;
  event: EventRow;
  from: Point;
  to: Point;
  ms: number;
};

// Use the normal flight paths and effects, but let each layer finish on
// its own clock while the next batch is already running.
export function presentFast(
  arena: HTMLElement,
  game: Game,
  fx: FxCanvasHandle | null,
  sceneReady: React.RefObject<number>,
) {
  const { cards, skill, flight, beam, impact, counter, play } = fastScene(
    game.events,
  );
  const desk = dealPoint(arena);
  const seats = [0, 1].map((seat) =>
    center(arena, arena.querySelector(`[data-seat="${seat}"]`)),
  );
  const at = (seat: number) => seats[seat] ?? desk;
  const cues: Cue[] = [];
  const show = (event: EventRow, from: Point, to: Point, ms: number) =>
    cues.push({ event, from, to, ms, id: `fast-${game.index}-${cues.length}` });
  const spacing = (arena.querySelector(".face")?.clientWidth || 80) * 0.94;
  cards.forEach((event, i) => {
    const x = desk.x + (i - (cards.length - 1) / 2) * spacing;
    show(event, at(event[1]), { x, y: desk.y }, 150 + i * 12);
  });
  if (flight) {
    const [kind, a, b, card, n] = flight;
    show(
      [kind, a, b, card, Math.min(n, 3)],
      a === b ? desk : at(a),
      at(b),
      180,
    );
  }
  if (skill) show(skill, at(skill[1]), at(skill[2]), 280);
  if (beam) {
    const [, a, b] = beam;
    fx?.emit({ kind: "beam", from: at(a), to: a === b ? desk : at(b) });
  }
  if (counter)
    fx?.emit({
      kind: counter[3]?.[2] === 2 ? "shield" : "wuxie",
      to: at(counter[1]),
    });
  if (impact) {
    const [kind, , b, , n] = impact;
    const to = at(b);
    fx?.emit({
      kind:
        kind === "heal" || kind === "fire" || kind === "thunder"
          ? kind
          : "slash",
      to,
    });
    fx?.emit({
      kind: "popup",
      to,
      text: (kind === "heal" ? "+" : "−") + n,
      color: kind === "heal" ? "#a6ffcd" : "#ff896a",
    });
  }
  // Full-screen clips share one stage. Avoid piling up expensive scenes.
  const now = performance.now();
  if (game.result >= 0) effects(arena, game, () => 1).finish(game);
  else if (play && now >= sceneReady.current) {
    if (effects(arena, game, () => 6).event(play, undefined))
      sceneReady.current = now + 180;
  }
  return cues;
}

export function SkillNotice({
  cue,
  game,
  done,
}: {
  cue: Cue;
  game: Game;
  done: (id: string) => void;
}) {
  const [kind, a, b, , n] = cue.event;
  useLayoutEffect(() => {
    const timer = window.setTimeout(() => done(cue.id), cue.ms);
    return () => window.clearTimeout(timer);
  }, [cue]);
  return (
    <div
      className="skillNotice"
      role="status"
      style={{ animationDuration: cue.ms + "ms" }}
    >
      {who(game, a)}
      {!game.watch && a === game.sj && "（您）"}
      {a !== b && "对" + who(game, b)}发动了技能 <b>“{skillEvents[kind]}”</b>
      <span>
        {
          {
            poxi: "查看手牌",
            zhiheng: "弃 " + n + " 摸 " + n,
            yingzi: "多摸一张",
            giveCamp: "移交营标记",
            drawMany: "摸 " + n + " 弃一",
            discardMany: "摸一弃 " + n,
            jincui: "体力调至 " + n,
            qingshi: ["", "伤害加一", "对手摸一张", "摸三张"][n],
            zhizhe: "复制手牌",
            reclaim: "收回复制牌",
            reduce: "伤害减一",
            xiongmu: n ? "置换 " + n + " 张" : "轮开始",
            zhangcai: "摸 " + n + " 张",
            ruxian: "彰才扩展至所有点数",
          }[kind]
        }
      </span>
    </div>
  );
}

export function Flight({
  cue,
  done,
}: {
  cue: Cue;
  done: (id: string) => void;
}) {
  const layer = useRef<HTMLDivElement>(null);
  const {
    event: [kind, a, b, card, n],
    from,
    to,
    ms,
  } = cue;
  const count = kind === "draw" || kind === "discard" ? Math.max(1, n) : 1;
  useLayoutEffect(() => {
    if (!layer.current) return;
    const speed = (timing.fadeAt + timing.fade) / ms;
    const cards = Array.from(layer.current.children);
    const width = cards[0]?.getBoundingClientRect().width ?? 0;
    const height = layer.current.parentElement!.clientHeight;
    const animations = cards.flatMap((node, i) => {
      const offset = ((i - (count - 1) / 2) * width) / 93;
      const start = { x: from.x + offset * 18, y: from.y },
        end = { x: to.x + offset * 23, y: to.y };
      const path = collectPath(start, end, width, height, a !== b);
      return [
        node.animate(path, { duration: timing.get / speed, fill: "both" }),
        node.animate([{ opacity: 1 }, { opacity: 0 }], {
          delay: timing.fadeAt / speed,
          duration: timing.fade / speed,
          fill: "forwards",
          easing: sineOut,
        }),
      ];
    });
    if (animations.length)
      animations[animations.length - 1].onfinish = () => done(cue.id);
    else done(cue.id);
    return () => animations.forEach((anim) => anim.cancel());
  }, [cue]);
  return (
    <div ref={layer}>
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="flying">
          <Face card={card} />
        </div>
      ))}
    </div>
  );
}

function pause(ms: number, signal: AbortSignal) {
  if (ms <= 0 || signal.aborted) return;
  return new Promise<void>((resolve) => {
    const finish = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    };
    const timer = window.setTimeout(finish, ms);
    signal.addEventListener("abort", finish, { once: true });
  });
}

// A timer can expire before the last animation frame on a busy tab.
async function landed(el: HTMLElement, signal: AbortSignal) {
  const slides = el.getAnimations().filter((anim) => anim.id === "card-slide");
  if (slides.length)
    await Promise.allSettled(slides.map((anim) => anim.finished));
  return el.isConnected && !signal.aborted;
}

type Presentation = {
  fx: FxCanvasHandle | null;
  getSpeed: () => number;
  getHitDelay: () => number;
  playSound: (e: EventRow, source?: number, chained?: boolean) => void;
  show: (v: Cue) => void;
  sound: (channel: "battle", file: string) => void;
  resolution: Resolution;
  write: (s: string[]) => void;
  reveal: (cards: PublicCard[]) => void;
  markJudgment: (id: string, success?: boolean) => void;
  paintHand: (cards: HandCard[]) => void;
  paintPublic: (cards: Game["public"]) => void;
  paintPlayers: (players: Game["players"]) => void;
  paintArrange: (view: ArrangeView | null) => void;
  pointAt: (seats: number[]) => void;
  removePlayed: (id: string) => void;
  signal: AbortSignal;
  pickedAt?: Point;
  chosenVerb?: "Top" | "Bottom";
};

// One visual beat per resolution. Batch discards share a flight, but every
// public face and every log entry is retained in engine order.
export async function present(
  arena: HTMLElement,
  before: Game,
  after: Game,
  {
    fx,
    getSpeed,
    getHitDelay,
    playSound,
    sound,
    resolution,
    show,
    write,
    reveal,
    markJudgment,
    paintHand,
    paintPublic,
    paintPlayers,
    paintArrange,
    pointAt,
    removePlayed,
    signal,
    pickedAt,
    chosenVerb,
  }: Presentation,
) {
  const arrangeStep = arrangeTransition(before, after, chosenVerb);
  if (arrangeStep && !reducedMotion.matches) {
    const speed = getSpeed();
    const waitButtons = Array.from(
      arena.querySelectorAll<HTMLElement>(".arrangePanel [data-arrange-wait]"),
    );
    const wanted = label(arrangeStep.card);
    const waitEl =
      waitButtons.find(
        (el) =>
          el.getAttribute("aria-pressed") === "true" &&
          el.getAttribute("aria-label") === wanted,
      ) ??
      waitButtons.find(
        (el) => Number(el.dataset.arrangeWait) === arrangeStep.waitIndex,
      ) ??
      waitButtons.find((el) => el.getAttribute("aria-label") === wanted);
    const start = waitEl ? center(arena, waitEl) : dealPoint(arena);
    const currentView = arrangeFromGame(before);
    const removed =
      currentView.waiting[arrangeStep.waitIndex] ?? currentView.waiting[0];
    if (removed) {
      const verbKey = arrangeStep.verb === "Top" ? "top" : "bottom";
      const nextList =
        verbKey === "top" ? currentView.top : currentView.bottom;
      const targetIdx = nextList.length;
      const movedCard = {
        ...removed,
        id: `${verbKey === "top" ? "t" : "b"}-move-${targetIdx}`,
      };
      const nextView: ArrangeView = {
        actor: currentView.actor,
        waiting: currentView.waiting.filter((item) => item !== removed),
        top:
          verbKey === "top" ? [...currentView.top, movedCard] : currentView.top,
        bottom:
          verbKey === "bottom"
            ? [...currentView.bottom, movedCard]
            : currentView.bottom,
        moving: { id: movedCard.id, verb: arrangeStep.verb },
      };
      flushSync(() => paintArrange(nextView));
      const slotEl = arena.querySelector<HTMLElement>(
        `.arrangePanel [data-arrange-slot="${verbKey}-${targetIdx}"]`,
      );
      if (slotEl) {
        const end = center(arena, slotEl);
        slotEl.animate(
          [
            {
              translate: `${start.x - end.x}px ${start.y - end.y}px`,
              scale: "1.08",
            },
            { translate: "0 0", scale: "1" },
          ],
          { duration: 340 / speed, easing: sineOut, fill: "backwards" },
        );
      }
      sound("battle", "draw");
      await pause(380 / speed, signal);
      if (signal.aborted) return;
      if (arrangeStep.completed) {
        flushSync(() =>
          paintArrange({ ...nextView, moving: undefined, closing: true }),
        );
        await pause(320 / getSpeed(), signal);
        if (signal.aborted) return;
        const deckEl = arena.querySelector(".deck");
        const deckPoint = deckEl ? center(arena, deckEl) : dealPoint(arena);
        const panelEl = arena.querySelector<HTMLElement>(".arrangePanel");
        const slotEls = Array.from(
          arena.querySelectorAll<HTMLElement>(".arrangePanel .arrangeSlot"),
        );
        const anims = slotEls.map((el) => {
          const from = center(arena, el);
          return el.animate(
            [
              { translate: "0 0", scale: "1", opacity: 1 },
              {
                translate: `${deckPoint.x - from.x}px ${deckPoint.y - from.y}px`,
                scale: "0.28",
                opacity: 0,
              },
            ],
            { duration: 260 / getSpeed(), easing: sineOut, fill: "forwards" },
          );
        });
        if (panelEl) {
          anims.push(
            panelEl.animate([{ opacity: 1 }, { opacity: 0 }], {
              duration: 260 / getSpeed(),
              easing: sineOut,
              fill: "forwards",
            }),
          );
        }
        const cancelAnims = () => anims.forEach((a) => a.cancel());
        signal.addEventListener("abort", cancelAnims, { once: true });
        await pause(270 / getSpeed(), signal);
        signal.removeEventListener("abort", cancelAnims);
        if (signal.aborted) return;
        flushSync(() => paintArrange(null));
        cancelAnims();
      }
    }
  }
  const seat = (i: number) => arena.querySelector('[data-seat="' + i + '"]');
  const verdicts = judgments(before, after);
  const visuals = effects(arena, before, getSpeed);
  function equipment(cue: EquipmentCue) {
    sound("battle", activationSound(cue, before.sj));
    if (!reducedMotion.matches) visuals.equip(cue, resolution.slashes);
  }
  const changed = after.players.flatMap((p, i) =>
    p.chain !== before.players[i].chain ? [i] : [],
  );
  // A passed nullification prompt can resolve a chain without emitting a card.
  const links = new Set(changed);
  const sounded = new Set<boolean>();
  function link(i: number, element?: string) {
    if (!links.delete(i)) return;
    const on = after.players[i].chain;
    if (!sounded.has(on)) sound("battle", on ? "link" : "link_clear");
    sounded.add(on);
    visuals.chain(i, on, element);
  }
  let players = before.players;
  const update = (seat: number, patch: Partial<Game["players"][number]>) => {
    players = players.map((p, i) => (i === seat ? { ...p, ...patch } : p));
    paintPlayers(players);
  };
  let hand = handOf(before),
    nextIndex = hand.length;
  let publicCards = before.public;
  const replacedIds = new Set<string>();
  const publicOrigin = (owner: number, item: number[]) => {
    if (owner === before.sj) {
      if (item[0] === 5)
        return arena.querySelector<HTMLElement>(
          `.equipment .owned[data-slot="${item[6]}"]`,
        );
      return (
        Array.from(arena.querySelectorAll<HTMLElement>(".home .badges img")).find(
          (el) => el.title === label(item),
        ) ?? null
      );
    }
    if (item[0] === 5)
      return arena.querySelector<HTMLElement>(
        `.away .worn > span[data-slot="${item[6]}"]`,
      );
    return (
      Array.from(arena.querySelectorAll<HTMLElement>(".away .badges img")).find(
        (el) => el.title === label(item),
      ) ?? null
    );
  };
  const flushPendingReplacements = (
    filter?: (item: { owner: number; replaced: number[] }) => boolean,
    tag?: string,
  ) => {
    const pending = findPendingReplacedEquips(
      publicCards,
      before.actor,
      after.public,
      after.actor,
      before.public,
    ).filter((item) => !filter || filter(item));
    if (!pending.length) return;
    const arrivals = new Map<string, Point>();
    const replacedFaces: PublicCard[] = [];
    for (const { owner, replaced } of pending) {
      const origin = publicOrigin(owner, replaced);
      const id = `${after.index}-${tag ?? "pending"}-replace-${replaced[6]}-${owner}`;
      replacedIds.add(id);
      replacedFaces.push({
        face: replaced,
        caption: who(before, owner) + "替换",
        id,
      });
      arrivals.set(
        id,
        origin ? center(arena, origin) : center(arena, seat(owner)),
      );
      publicCards = publicCards.filter((c) => c !== replaced);
      if (replaced[2] === 44 && owner === before.sj)
        hand = hand.filter((c) => c.card[0] !== 7);
    }
    rearrange(
      arena,
      () => {
        reveal(replacedFaces);
        paintPublic(publicCards);
        paintHand(hand);
      },
      getSpeed(),
      arrivals,
    );
  };
  let turn = before.turn;
  let sourceKind = pendingSource(before, resolution.card);
  let landing: string | undefined;
  for (let i = 0; i < after.events.length; ) {
    const speed = getSpeed();
    const event = after.events[i],
      [kind, a, b, card, n] = event;
    const batch = [event];
    i++;
    while (
      (kind === "discard" || kind === "material") &&
      after.events[i]?.[0] === kind &&
      after.events[i][1] === a
    )
      batch.push(after.events[i++]);
    if (kind === "turn") {
      turn = n;
      sourceKind = undefined;
    }
    // Two material cards from Spear are one virtual Slash. Show the real
    // faces in the log and pile but never pronounce or equip the materials.
    const virtual = kind === "virtualPlay" || kind === "virtualRespond";
    const cue: EventRow = virtual
      ? [kind === "virtualPlay" ? "play" : "respond", a, b, [0, 0, n, 0, 0], 0]
      : event;
    if (kind === "play" || kind === "virtualPlay")
      sourceKind = cue[3]?.[2];
    resolution.card = sourceKind;
    if (resolution.lastSlash !== turn) resolution.slashes = 0;
    if (cue[0] === "play" && [1, 33, 34].includes(sourceKind ?? 0)) {
      resolution.lastSlash = turn;
      resolution.slashes++;
    }
    // Keep responses beside the card being resolved, clear the previous play.
    const clear = ["turn", "play", "recast"].includes(kind);
    const verdict = verdicts.get(event);
    const result = verdict
      ? names[verdict.kind] + (verdict.success ? "判定成功" : "判定失败")
      : "";
    const logBatch = () =>
      write(
        batch
          .map(
            (e) =>
              "第 " +
              turn +
              " 回合  ·  " +
              describeEvent(after, e) +
              (result ? " · " + result : ""),
          )
          .reverse(),
      );
    const turning = kind === "judge" && !!card && !reducedMotion.matches;
    if (!turning) logBatch();
    const caption: Record<string, string> = {
      play: "使用",
      respond: "打出",
      material: "丈八材料",
      discard: "弃置",
      judge: "判定",
      reveal: "展示",
      recast: "重铸",
    };
    const faces: PublicCard[] = batch.flatMap((e, j) =>
      e[3] && caption[kind]
        ? [
            {
              face: e[3],
              caption: who(before, a) + caption[kind],
              turning,
              success: turning ? undefined : verdict?.success,
              id: after.index + "-" + i + "-" + j,
            },
          ]
        : [],
    );
    const many = isSkill(kind);
    const delta = ["heal", "fire", "thunder", "damage"].includes(kind);

    const receive = kind === "draw" || kind === "take" || kind === "raid";
    const otherReceive = receive && b !== before.sj;
    const duration = many
      ? 680
      : delta
        ? 510
        : otherReceive
          ? timing.fadeAt + timing.fade
          : receive || kind === "store"
            ? timing.hand
            : faces.length
              ? timing.stack
              : kind === "pass"
                ? 100
                : kind === "turn"
                  ? 0
                  : 250;
    const ms = duration / speed;
    if (signal.aborted) return;
    const elemental = kind === "fire" || kind === "thunder";
    const chained = elemental && resolution.chainTarget === b;
    if (elemental)
      resolution.chainTarget =
        !chained && players[b].chain && players[1 - b].chain
          ? 1 - b
          : undefined;
    if (clear) resolution.chainTarget = undefined;
    // A damage modifier (e.g. Guding) resolves before the hit. Waiting for
    // the damage event first avoids firing on a Dodge or a canceled attack.
    if (kind === "heal" && !reducedMotion.matches)
      flushPendingReplacements(
        ({ owner, replaced }) => owner === b && replaced[2] === 37,
        "heal-" + i,
      );
    const activations = equipmentTriggers(before, after, cue, resolution);
    if (delta) activations.forEach(equipment);
    if (delta && kind !== "heal" && !reducedMotion.matches) {
      if (sourceKind !== 21 && sourceKind !== 22)
        await pause(getHitDelay() / speed, signal);
    }
    if (signal.aborted) return;
    playSound(cue, sourceKind, chained);
    if (!delta) activations.forEach(equipment);
    landing ??= landingSound(cue);
    const impact = equipmentImpact(before, after, cue, sourceKind);
    if (impact) sound("battle", impact);
    if (kind === "fire" || kind === "thunder") {
      link(b, kind);
      if (players[b].chain !== after.players[b].chain)
        update(b, { chain: after.players[b].chain });
    }

    if (many) {
      show({
        id: after.index + "-" + i,
        event,
        from: center(arena, seat(a)),
        to: center(arena, seat(b)),
        ms: 2100 / speed,
      });
    }
    if (reducedMotion.matches) {
      if (clear) reveal([]);
      if (faces.length) reveal(faces);
      continue;
    }
    if (kind === "xiongmu" && n > 0) {
      const from = center(arena, seat(a));
      const deckEl = arena.querySelector(".deck");
      const deckTarget = deckEl ? center(arena, deckEl) : dealPoint(arena);
      const side = a === before.actor ? 1 : 2;
      const beforeEquip = publicCards.filter((c) => c[0] === 5 && c[1] === side);
      const afterSide = a === after.actor ? 1 : 2;
      const afterEquip = after.public.filter((c) => c[0] === 5 && c[1] === afterSide);
      const lostEquip = beforeEquip.filter(
        (c) => !afterEquip.some((e) => e[6] === c[6] && label(e) === label(c)),
      );
      if (lostEquip.length) {
        publicCards = publicCards.filter((c) => !lostEquip.includes(c));
      }
      if (a === before.sj) {
        const lostEquipCount = lostEquip.length;
        const needHand = Math.max(0, n - lostEquipCount);
        const removedItems: HandCard[] = [];
        for (const item of hand) {
          if (removedItems.length >= needHand) break;
          if (item.card[9] === 1) removedItems.push(item);
        }
        if (removedItems.length < needHand) {
          const domSelected = new Set(
            Array.from(
              arena.querySelectorAll<HTMLButtonElement>(
                '.mycards button[aria-pressed="true"]',
              ),
            ).map((el) => Number(el.dataset.index)),
          );
          for (const item of hand) {
            if (removedItems.length >= needHand) break;
            if (!removedItems.includes(item) && domSelected.has(item.index))
              removedItems.push(item);
          }
        }
        if (removedItems.length < needHand) {
          const diff = gained(
            hand.filter((c) => c.card[0] === 4).map((c) => c.card),
            handOf(after).filter((c) => c.card[0] === 4),
          );
          for (const cardFace of diff) {
            if (removedItems.length >= needHand) break;
            const item = hand.find(
              (c) =>
                c.card[0] === 4 &&
                !removedItems.includes(c) &&
                label(c.card) === label(cardFace),
            );
            if (item) removedItems.push(item);
          }
        }
        sound("battle", "discard");
        const flightMs = 420 / speed;
        lostEquip.forEach((eq, idx) => {
          const el = arena.querySelector<HTMLElement>(
            `.equipment .owned[data-slot="${eq[6]}"]`,
          );
          show({
            id: `xiongmu-eq-${after.index}-${i}-${idx}`,
            event: ["discard", a, a, eq, 1],
            from: el ? center(arena, el) : from,
            to: deckTarget,
            ms: flightMs,
          });
        });
        removedItems.forEach((item, idx) => {
          const el = arena.querySelector<HTMLElement>(
            `.handCard[data-index="${item.index}"]`,
          );
          show({
            id: `xiongmu-out-${after.index}-${i}-${idx}`,
            event: ["discard", a, a, item.card, 1],
            from: el ? center(arena, el) : from,
            to: deckTarget,
            ms: flightMs,
          });
        });
        hand = hand.filter((c) => !removedItems.includes(c));
        update(a, { hand: Math.max(0, players[a].hand - removedItems.length) });
        rearrange(
          arena,
          () => {
            if (lostEquip.length) paintPublic(publicCards);
            paintHand(hand);
          },
          speed,
        );
        await pause(300 / speed, signal);
        if (signal.aborted) return;

        const drawn = gained(after.home, hand);
        if (drawn.length) {
          sound("battle", drawn.length > 1 ? "drawx" : "draw");
          const cardWidth = arena.querySelector(".face")?.clientWidth ?? 0;
          const origin = dealPoint(arena);
          const arrivals = new Map<string, Point>();
          drawn.forEach((newCard, idx) => {
            const index = nextIndex++;
            arrivals.set("hand-" + index, {
              x:
                origin.x +
                ((idx - (drawn.length - 1) / 2) * cardWidth * 18) / 93,
              y: origin.y,
            });
            hand = [...hand, { card: newCard, index }];
          });
          update(a, { hand: after.players[a].hand });
          rearrange(
            arena,
            () => {
              paintHand(hand);
            },
            speed,
            arrivals,
          );
          await pause(timing.hand / speed, signal);
        } else {
          update(a, { hand: after.players[a].hand });
        }
      } else {
        const dropHand = Math.max(0, n - lostEquip.length);
        sound("battle", "discard");
        if (lostEquip.length) {
          rearrange(arena, () => paintPublic(publicCards), speed);
        }
        show({
          id: `xiongmu-out-${after.index}-${i}`,
          event: ["discard", a, a, null, n],
          from,
          to: dealPoint(arena),
          ms: 420 / speed,
        });
        update(a, { hand: Math.max(0, players[a].hand - dropHand) });
        await pause(340 / speed, signal);
        if (signal.aborted) return;

        const gainedCount = Math.max(0, after.players[a].hand - players[a].hand);
        if (gainedCount > 0) {
          sound("battle", gainedCount > 1 ? "drawx" : "draw");
          show({
            id: `xiongmu-in-${after.index}-${i}`,
            event: ["draw", a, a, null, gainedCount],
            from: dealPoint(arena),
            to: from,
            ms: (timing.fadeAt + timing.fade) / speed,
          });
          update(a, { hand: after.players[a].hand });
          await pause(timing.get / speed, signal);
        } else {
          update(a, { hand: after.players[a].hand });
        }
      }
      continue;
    }
    const skeleton = visuals.event(cue, sourceKind);
    const from = center(arena, seat(a)),
      to = center(arena, seat(b));
    if (delta) update(b, { hp: players[b].hp + (kind === "heal" ? n : -n) });
    if (many || kind === "play")
      pointAt(
        !many && n
          ? [0, 1]
          : a !== b || [41, 42].includes(card?.[2] ?? 0)
            ? [b]
            : [],
      );
    if (kind === "turn") pointAt([]);
    let source =
      kind === "take" && pickedAt
        ? pickedAt
        : kind === "draw" || (kind === "take" && a === b)
          ? dealPoint(arena)
          : from;
    // A taken card must leave the old zone on the very frame its flight
    // starts. For a hidden hand transfer only the owner's hand diff is known.
    let publicChanged = false;
    let discardedPublicCount = 0;
    let taken: number[] | undefined;
    if (kind === "take" && a !== b) {
      if (card) {
        taken = publicCards.find(
          (c) =>
            (c[0] === 5 || c[0] === 6) &&
            c[1] === sideForSeat(a, before.actor) &&
            label(c) === label(card),
        );
        if (taken) {
          if (!pickedAt) {
            const origin = publicOrigin(a, taken);
            if (origin) source = center(arena, origin);
          }
          publicCards = publicCards.filter((c) => c !== taken);
          publicChanged = true;
        }
        if (card[2] === 44 && a === before.sj)
          hand = hand.filter((c) => c.card[0] !== 7);
      } else if (a === before.sj) {
        const [lost] = gained(
          hand.map((c) => c.card),
          handOf(after),
        );
        if (lost) {
          const item = hand.find((c) => c.card === lost);
          const el = arena.querySelector(
            '.handCard[data-index="' + item?.index + '"]',
          );
          if (el) source = center(arena, el);
          hand = hand.filter((c) => c !== item);
        }
      }
    }
    const arrivals = new Map<string, Point>();
    // Each identical face can supply at most one flight. Prefer the actual
    // selected copy; the backend may also discard several cards in one beat.
    for (const face of faces) {
      if (kind === "judge") continue;
      if (kind === "discard") {
        const res = removeDiscardedPublic(
          publicCards,
          before.actor,
          after.public,
          after.actor,
          a,
          face.face,
        );
        if (res.removed) {
          const origin = publicOrigin(a, res.removed);
          publicCards = res.nextPublic;
          publicChanged = true;
          discardedPublicCount++;
          if (
            res.removed[0] === 5 &&
            res.removed[2] === 44 &&
            a === before.sj
          )
            hand = hand.filter((c) => c.card[0] !== 7);
          arrivals.set(
            face.id,
            pickedAt ? pickedAt : origin ? center(arena, origin) : from,
          );
          continue;
        }
      }
      let point = from;
      if (a === before.sj) {
        const matches = Array.from(
          arena.querySelectorAll<HTMLButtonElement>(".mycards button"),
        ).filter(
          (el) =>
            el.title === label(face.face) &&
            hand.some((c) => c.index === Number(el.dataset.index)),
        );
        const el =
          matches.find((el) => el.getAttribute("aria-pressed") === "true") ??
          matches[0];
        if (el) {
          point = center(arena, el);
          if (kind !== "reveal")
            hand = hand.filter((c) => c.index !== Number(el.dataset.index));
        } else {
          const gear = Array.from(
            arena.querySelectorAll<HTMLButtonElement>(".equipment .owned"),
          ).find((el) => el.title === label(face.face));
          if (gear) point = center(arena, gear);
        }
      }
      arrivals.set(face.id, kind === "discard" && pickedAt ? pickedAt : point);
    }
    if (kind === "play" && card) {
      const rep = removeReplacedEquip(
        publicCards,
        before.actor,
        after.public,
        after.actor,
        a,
        card,
      );
      if (rep.replaced) {
        const origin = publicOrigin(a, rep.replaced);
        publicCards = rep.nextPublic;
        publicChanged = true;
        if (rep.replaced[2] === 44 && a === before.sj)
          hand = hand.filter((c) => c.card[0] !== 7);
        const replacedFace: PublicCard = {
          face: rep.replaced,
          caption: who(before, a) + "替换",
          id: after.index + "-" + i + "-replace",
        };
        replacedIds.add(replacedFace.id);
        faces.push(replacedFace);
        arrivals.set(replacedFace.id, origin ? center(arena, origin) : from);
      }
    }
    if (kind === "transfer") {
      const moved = transferPublicEquip(publicCards, before.actor, a, b, 4);
      if (moved.moved) {
        publicCards = moved.nextPublic;
        publicChanged = true;
        if (a === before.sj) hand = hand.filter((c) => c.card[0] !== 7);
      }
    }
    if (kind === "discard" || kind === "take") pickedAt = undefined;
    if (kind === "raid") update(a, { hand: 0, camp: false });
    if (kind === "camp" || kind === "giveCamp") {
      update(a, { camp: false });
      update(b, { camp: true });
    }
    if (kind === "jincui") update(a, { hp: n });
    if (kind === "loseMax")
      update(a, { max: after.players[a].max, hp: after.players[a].hp });
    if (receive) update(b, { hand: players[b].hand + n });
    if (kind === "take" && a !== b && !card)
      update(a, { hand: Math.max(0, players[a].hand - n) });
    if (kind === "store" && a === before.sj) {
      // Only the owner's new stash is visible. The store event has no face.
      const stored = gained(
        after.home.filter((c) => c[0] === 7),
        hand.filter((c) => c.card[0] === 7),
      )[0];
      const index = hand.findIndex(
        (c) => stored && c.card[0] === 4 && label(c.card) === label(stored),
      );
      if (index >= 0) {
        hand = hand.slice();
        hand[index] = { ...hand[index], card: stored };
      }
    }
    if (receive && b === before.sj) {
      const draws = gained(after.home, hand).slice(0, n);
      draws.forEach((card, i) => {
        const index = nextIndex++;
        arrivals.set("hand-" + index, {
          x:
            source.x +
            ((i - (draws.length - 1) / 2) *
              (arena.querySelector(".face")?.clientWidth ?? 0) *
              18) /
              93,
          y: source.y,
        });
        hand = [...hand, { card, index }];
      });
    }
    if (["play", "respond", "material", "discard", "recast", "store"].includes(kind)) {
      const handDelta = Math.max(0, batch.length - discardedPublicCount);
      const remaining =
        a === before.sj
          ? hand.filter((c) => c.card[0] === 4).length
          : Math.max(after.players[a].hand, players[a].hand - handDelta);
      update(a, { hand: Math.min(players[a].hand, remaining) });
    }
    if (clear || faces.length || receive || many || kind === "store" || publicChanged) {
      rearrange(
        arena,
        () => {
          if (clear) reveal([]);
          if (faces.length) reveal(faces);
          if (publicChanged) paintPublic(publicCards);
          paintHand(hand);
          if (otherReceive)
            show({ id: after.index + "-" + i, event, from: source, to, ms });
        },
        speed,
        arrivals,
      );
    }
    if (turning) {
      const id = faces[0].id;
      const el = arena.querySelector<HTMLElement>(
        '.played[data-motion="' + id + '"]',
      );
      if (el) await flipJudgment(el, speed, signal);
      if (signal.aborted) return;
      flushSync(() => {
        markJudgment(id, verdict?.success);
        logBatch();
      });
      if (verdict) {
        if (el) visuals.judge(el, verdict.success);
        // ShowJudgeTakeAnimation follows a successful public judgment.
        // A miss, cancellation or Lightning changing seats cannot trigger it.
        await pause(350 / getSpeed(), signal);
        if (signal.aborted) return;
        if (verdict.success) visuals.applyDelayed(verdict.kind, a);
        await pause(900 / getSpeed(), signal);
      }
      continue;
    }
    if (ms) {
      const emit = (kind: FxCommand["kind"], text?: string, color?: string) =>
        fx?.emit({ kind, from, to, text, color, durationMs: ms * speed });
      if (delta) {
        if (!skeleton || kind === "fire" || kind === "thunder")
          emit(kind === "damage" ? "slash" : (kind as FxCommand["kind"]));
        if (!skeleton || kind === "heal" || n <= 1 || n >= 1000)
          emit(
            "popup",
            (kind === "heal" ? "+" : "−") + n,
            kind === "heal" ? "#a6ffcd" : "#ff896a",
          );
        if (kind !== "heal") {
          const dx =
            (timing.shake[n > 1 ? 1 : 0] *
              (seat(b)?.getBoundingClientRect().width ?? 152)) /
            152;
          seat(b)?.animate(
            [
              { translate: "0 0" },
              { translate: -dx + "px 0" },
              { translate: "0 0" },
            ],
            { duration: 160 / speed, easing: "ease-in-out" },
          );
        }
      } else if ((many || kind === "play") && (a !== b || (!many && n))) {
        fx?.emit({
          kind: "beam",
          durationMs: timing.line * 2,
          from,
          to: a === b ? center(arena, seat(1 - a)) : to,
        });
      } else if (!skeleton && kind === "respond" && card?.[2] === 2)
        emit("shield");
      else if (!skeleton && kind === "respond" && card?.[2] === 28)
        emit("wuxie");

      // The fade is independent of the next action. Keep the original
      // 700ms flight without blocking input through the extra 500ms tail.
      await pause(otherReceive ? timing.get / speed : ms, signal);
    }
  }
  if (signal.aborted) return;
  const defense = resolvedArmor(after, resolution);
  if (defense) equipment(defense);
  for (const i of links) link(i);
  if (after.result === 0 || after.result === 1) {
    const loser = 1 - after.result;
    playSound(["fallen", loser, loser, null, 0]);
  }
  if (after.result >= 0 && after.result < 3)
    sound(
      "battle",
      after.result === 2 ? "tie" : after.result === after.sj ? "win" : "lose",
    );
  if (reducedMotion.matches) {
    if (landing) sound("battle", landing);
    return;
  }
  flushPendingReplacements(undefined, "post");
  // showACardMotion shrinks an installed card into its slot. A delayed trick
  // can stay on the table across multiple nullification decisions.
  const played = Array.from(
    arena.querySelectorAll<HTMLElement>(".played[data-motion]"),
  );
  for (const c of after.public) {
    if (c[0] !== 5 && c[0] !== 6) continue;
    const owner = c[1] === 1 ? after.actor : 1 - after.actor;
    const own = owner === before.sj;
    if (
      publicCards.some(
        (prev) =>
          prev[0] === c[0] &&
          prev[1] === sideForSeat(owner, before.actor) &&
          label(prev) === label(c),
      )
    )
      continue;
    const el = played.find(
      (el) =>
        !replacedIds.has(el.dataset.motion!) &&
        el.querySelector(".face")?.getAttribute("aria-label") === label(c),
    );
    if (!el || signal.aborted) continue;
    if (!(await landed(el, signal))) return;
    const equip = c[0] === 5;
    const target = equip
      ? arena.querySelector(own ? ".equipment" : ".worn")
      : seat(owner);
    if (!target) continue;
    const start = center(arena, el);
    let end = center(arena, target);
    const box = target.getBoundingClientRect();
    if (equip) {
      // Measure the destination using the *incoming* layout. An incoming
      // mount may already share a row even if the old DOM did not.
      const gear = after.public.filter((v) => v[0] === 5 && v[1] === c[1]);
      const has = (slot: number) => gear.some((v) => v[6] === slot);
      const slot = c[6],
        split = has(4) && has(2) && has(3);
      const row = [0, 1, has(4) ? 2 : 3, 2, 3][slot];
      const button = target.querySelector('[data-slot="' + slot + '"]');
      if (
        own &&
        button &&
        getComputedStyle(target).gridTemplateRows.split(" ").length !== 4
      ) {
        end = center(arena, button);
      } else {
        if (split && (slot === 2 || slot === 3))
          end.x += ((slot === 3 ? -1 : 1) * box.width) / 4;
        end.y += box.height * ((row + 0.5) / 4 - 0.5);
      }
    } else {
      end.x -= box.width * 0.58;
      end.y -= box.height * 0.4;
    }
    const ms = (equip ? timing.equip[own ? 1 : 0] : timing.judge) / getSpeed();
    const anim = el.animate(
      [
        { translate: "0 0", scale: "1" },
        { translate: `${end.x - start.x}px ${end.y - start.y}px`, scale: ".1" },
      ],
      { duration: ms, fill: "forwards" },
    );
    const cancel = () => anim.cancel();
    signal.addEventListener("abort", cancel, { once: true });
    await anim.finished.catch(() => {});
    signal.removeEventListener("abort", cancel);
    if (signal.aborted) return;
    // Detach at the destination before releasing the animation's fill.
    publicCards = installPublicCard(publicCards, before.actor, c, after.actor);
    flushSync(() => {
      removePlayed(el.dataset.motion!);
      paintPublic(publicCards);
    });
    anim.cancel();
  }
  if (!signal.aborted) {
    if (landing) sound("battle", landing);
    visuals.finish(after);
  }
}
