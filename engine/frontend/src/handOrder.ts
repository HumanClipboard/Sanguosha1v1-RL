import { useRef, useState, type PointerEvent, type RefObject } from "react";
import { label } from "./cards";
import { equipmentKinds } from "./cardEffects";
import { HandCard, rearrange } from "./cardMotion";

// SortHandCardsCompare and SortCardFlowerPri, translated to engine card kinds.
// Equipment shares a priority by slot, even when the idle hand lacks slot data.
const groups = [
  [1],
  [33],
  [34],
  [2],
  [35],
  [3],
  [24],
  [25],
  [26],
  [23],
  [21],
  [22],
  [19],
  [20],
  [28],
  [29],
  [43],
  [30],
  [27],
  [41],
  [42],
  ...equipmentKinds,
];
const priority = groups.flatMap((group, i) =>
  group.map((k) => [k, i] as const),
);
const kind = new Map(priority);
const suit = [0, 3, 1, 4, 2];
function compare({ card: a }: HandCard, { card: b }: HandCard) {
  return (
    (kind.get(a[2]) ?? 99) - (kind.get(b[2]) ?? 99) ||
    suit[a[3]] - suit[b[3]] ||
    b[4] - a[4]
  );
}

export function useHandOrder(
  board: RefObject<HTMLElement | null>,
  hand: HandCard[],
  speed: number,
) {
  const [order, setOrder] = useState<string[]>([]);
  const [sorted, setSorted] = useState<string>("");
  const seen = new Map<string, number>();
  const cards = hand
    .map((item) => {
      const face = label(item.card),
        copy = seen.get(face) ?? 0;
      seen.set(face, copy + 1);
      const id = face + "-" + copy;
      const place = order.indexOf(id);
      return {
        ...item,
        id,
        place: place < 0 ? order.length + item.index : place,
      };
    })
    .sort((a, b) =>
      a.card[0] === b.card[0] ? a.place - b.place : b.card[0] - a.card[0],
    );
  const normal = cards.filter((c) => c.card[0] === 4);
  const signature = normal
    .map((c) => c.id)
    .sort()
    .join("|");
  const canSort = normal.length > 5 && sorted !== signature;
  const clear = () => {
    setOrder([]);
    setSorted("");
  };
  const sort = () =>
    rearrange(
      board.current!,
      () => {
        setOrder(normal.sort(compare).map((c) => c.id));
        setSorted(signature);
      },
      speed,
    );
  const drag = useRef<{ el: HTMLElement; x: number; pointer: number } | null>(
    null,
  );
  const dragged = useRef(false);
  function onPointerDown(e: PointerEvent<HTMLDivElement>) {
    dragged.current = false;
    if (e.button !== 0 || e.currentTarget.dataset.locked === "true") return;
    const el = (e.target as Element).closest<HTMLElement>(".handCard");
    if (!el || !normal.some((c) => c.index === Number(el.dataset.index)))
      return;
    drag.current = { el, x: e.clientX, pointer: e.pointerId };
    el.setPointerCapture(e.pointerId);
  }
  function onPointerMove(e: PointerEvent<HTMLDivElement>) {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointer) return;
    const dx = e.clientX - d.x;
    if (!dragged.current && Math.abs(dx) < 5) return;
    dragged.current = true;
    d.el.classList.add("dragging");
    d.el.style.translate = dx + "px 0";
  }
  function finish(e: PointerEvent<HTMLDivElement>) {
    const d = drag.current;
    if (!d || d.pointer !== e.pointerId) return;
    drag.current = null;
    if (!dragged.current) return;
    const row = e.currentTarget;
    const x = d.el.getBoundingClientRect().x;
    const target = Array.from(
      row.querySelectorAll<HTMLElement>(".handCard"),
    ).filter(
      (el) =>
        el !== d.el &&
        normal.some((c) => c.index === Number(el.dataset.index)) &&
        el.getBoundingClientRect().x < x,
    ).length;
    rearrange(
      board.current!,
      () => {
        d.el.classList.remove("dragging");
        d.el.style.removeProperty("translate");
        if (e.type !== "pointerup" || row.dataset.locked === "true") return;
        const i = normal.findIndex(
          (c) => c.index === Number(d.el.dataset.index),
        );
        if (i === -1 || i === target) return;
        normal.splice(target, 0, ...normal.splice(i, 1));
        setOrder(normal.map((c) => c.id));
        setSorted("");
      },
      speed,
    );
  }
  return {
    cards,
    sort,
    canSort,
    clear,
    dragged,
    handlers: {
      onPointerDown,
      onPointerMove,
      onPointerCancel: finish,
      onPointerUp: finish,
      onLostPointerCapture: finish,
    },
  };
}
