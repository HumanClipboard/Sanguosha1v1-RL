import { flushSync } from "react-dom";
import { Game, label } from "./cards";

export type Point = { x: number; y: number };
export type HandCard = { card: number[]; index: number };

export const reducedMotion = window.matchMedia(
  "(prefers-reduced-motion: reduce)",
);

// game.pretty.js: layoutHandCard / layoutStackCardUis / StartCardMotionTween.
// PC Config.sgs / sys_game_pause / pauses.newcommon. The classic branch of
// i5i uses stringvalue1. Entry 21 has no value and defaults to 250 in i5i.
export const timing = {
  hand: 300, // 23
  stack: 250, // 21
  get: 700, // 20
  fadeAt: 800,
  fade: 400, // 29
  line: 500, // 24
  shake: [32, 50], // 27, regular / multiple damage
  equip: [200, 267], // 42, other / self
  judge: 334, // 43
  remove: 100,
};
export const sineOut = "cubic-bezier(.61,1,.88,1)";

export function center(arena: HTMLElement, el: Element | null): Point {
  const r = arena.getBoundingClientRect(),
    p = el?.getBoundingClientRect() ?? r;
  return { x: p.left - r.left + p.width / 2, y: p.top - r.top + p.height / 2 };
}

export function dealPoint(arena: HTMLElement) {
  return {
    x: (arena.querySelector(".desk")?.clientWidth ?? arena.clientWidth) / 2,
    y: arena.clientHeight / 2,
  };
}

export function handOf(game: Game) {
  return game.home.map((card, index) => ({ card, index }));
}

// Compare visible copies as a multiset. No physical IDs or opponent hands.
export function gained(home: number[][], remaining: HandCard[]) {
  const copies = remaining.map(({ card }) => label(card));
  return home.filter((card) => {
    const index = copies.indexOf(label(card));
    if (index < 0) return true;
    copies.splice(index, 1);
    return false;
  });
}

function slide(el: HTMLElement, start: Point, end: Point, duration: number) {
  const dx = start.x - end.x,
    dy = start.y - end.y;
  if (Math.abs(dx) + Math.abs(dy) < 0.5) return;
  const anim = el.animate(
    [{ translate: `${dx}px ${dy}px` }, { translate: "0 0" }],
    { id: "card-slide", duration, easing: sineOut, fill: "backwards" },
  );
  if (el.classList.contains("handCard") && Math.abs(dy) > el.offsetHeight / 2) {
    el.classList.add("entering");
    anim.onfinish = anim.oncancel = () => {
      if (!el.getAnimations().some((a) => a.id === "card-slide"))
        el.classList.remove("entering");
    };
  }
}

// Measure both sides of the same React commit. Existing cards start from
// their current on-screen position, even if a previous slide is unfinished.
export function rearrange(
  arena: HTMLElement,
  change: () => void,
  speed: number,
  arrivals = new Map<string, Point>(),
) {
  if (reducedMotion.matches) {
    change();
    return;
  }
  const nodes = () =>
    Array.from(arena.querySelectorAll<HTMLElement>("[data-motion]"));
  const old = nodes().map((el) => ({
    el,
    start: center(arena, el),
    left: el.offsetLeft,
    top: el.offsetTop,
    dragging: el.classList.contains("dragging"),
  }));
  const origins = new Map(old.map((item) => [item.el.dataset.motion!, item]));
  flushSync(change);
  // A short stack tween can end before the hand has finished closing up.
  // Preserve any ongoing deal or slide whose destination hasn't changed.
  const current = nodes().filter((el) => {
    const prior = origins.get(el.dataset.motion!);
    return (
      !prior ||
      prior.el !== el ||
      prior.left !== el.offsetLeft ||
      prior.top !== el.offsetTop ||
      !!el.style.translate ||
      el.classList.contains("played") ||
      !!prior.dragging
    );
  });
  for (const el of current)
    for (const anim of el.getAnimations())
      if (anim.id === "card-slide") anim.cancel();
  const targets = current.map((el) => center(arena, el));
  current.forEach((el, i) => {
    const key = el.dataset.motion!;
    const start = origins.get(key)?.start ?? arrivals.get(key);
    if (!start) return;
    const isHand = el.classList.contains("handCard");
    slide(el, start, targets[i], (isHand ? timing.hand : timing.stack) / speed);
  });
  // A removed row fades in place while the next row is entering.
  for (const { el, start } of old) {
    if (!el.isConnected && el.classList.contains("played")) {
      const copy = el.cloneNode(true) as HTMLElement;
      copy.removeAttribute("data-motion");
      copy.classList.add("leaving");
      copy.style.left = start.x + "px";
      copy.style.top = start.y + "px";
      copy.setAttribute("aria-hidden", "true");
      arena.querySelector(".flights")?.append(copy);
      const fade = copy.animate([{ opacity: 1 }, { opacity: 0 }], {
        duration: timing.remove / speed,
        fill: "forwards",
      });
      fade.onfinish = fade.oncancel = () => copy.remove();
    }
  }
}

// The stack reserves the final position immediately. Only the two-sided
// card rotates, leaving its caption and neighboring cards upright.
export async function flipJudgment(
  el: HTMLElement,
  speed: number,
  signal: AbortSignal,
) {
  const card = el.querySelector<HTMLElement>(".judgeFlip");
  if (!card || signal.aborted) return;
  const frame = (angle: number, scale: number, offset: number) => ({
    transform: `perspective(620px) rotateY(${angle}deg) scale(${scale})`,
    offset,
  });
  const flip = card.animate(
    [frame(0, 1, 0), frame(0, 1, 0.2), frame(90, 1.08, 0.57), frame(180, 1, 1)],
    { duration: 560 / speed, fill: "both", easing: "ease-in-out" },
  );
  const cancel = () => flip.cancel();
  signal.addEventListener("abort", cancel, { once: true });
  try {
    await flip.finished;
  } catch (error) {
    if (!signal.aborted) throw error;
  } finally {
    signal.removeEventListener("abort", cancel);
  }
}

// The normal hand is a horizontally scrollable viewport. Only let it
// overflow during a deal, so cards are visible from the middle of the desk.
export function deal(arena: HTMLElement, speed: number) {
  if (reducedMotion.matches) return;
  const origin = dealPoint(arena);
  const row = arena.querySelector<HTMLElement>(".mycards");
  if (!row) return;
  const cards = Array.from(row.querySelectorAll<HTMLElement>(".handCard"));
  const positions = cards.map((el) => center(arena, el));
  cards.forEach((el, i) => {
    const x =
      origin.x + ((i - (cards.length - 1) / 2) * el.offsetWidth * 18) / 93;
    slide(el, { x, y: origin.y }, positions[i], timing.hand / speed);
  });
}

// ZP.InitBezierPoint: from a pile, approach from one card-width below the
// destination. Between seats, bend along the normal towards mid-table.
export function collectPath(
  from: Point,
  to: Point,
  width: number,
  height: number,
  betweenSeats: boolean,
) {
  let cx = to.x,
    cy = to.y + width;
  if (betweenSeats) {
    const dx = to.x - from.x,
      dy = to.y - from.y;
    const len = Math.hypot(dx, dy) || 1;
    const side = (dx >= 0 ? 1 : -1) * (to.y + from.y > height ? -1 : 1);
    const bend = side * Math.max(0.5, ((200 / 93) * width) / len);
    cx = (from.x + to.x) / 2 - dy * bend;
    cy = (from.y + to.y) / 2 + dx * bend;
  }
  return Array.from({ length: 41 }, (_, i) => {
    const t = Math.sin(((i / 40) * Math.PI) / 2),
      u = 1 - t;
    const x = u * u * from.x + 2 * u * t * cx + t * t * to.x;
    const y = u * u * from.y + 2 * u * t * cy + t * t * to.y;
    return { translate: `${x}px ${y}px` };
  });
}
