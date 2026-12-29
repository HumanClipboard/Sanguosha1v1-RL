import React from "react";
import { describe, Face, Game, label, names, who } from "./cards";
import type { ArrangeView } from "./arrange";

export function skillHint(g: Game, selected: number) {
  switch (g.skill) {
    case "Jincui":
      return "尽瘁 · 选牌后放到牌顶或牌底。牌顶先选先摸，牌底先选最深。";
    case "Qingshi":
      return (
        "情势 · 手中还有同名的" +
        names[g.remaining] +
        "，请选择效果。摸三张后本回合停用情势。"
      );
    case "Zhizhe":
      return "智哲 · 请选择一张手牌复制，每局限一次。";
    case "Xiongmu":
      return g.choice === "Invoke"
        ? "是否发动「雄幕」？摸至体力上限，再用手牌或装备换取点数 8 的牌。"
        : `雄幕 · 选择任意张手牌或装备置换，已选 ${g.remaining + selected} 张。`;
    case "Zhiheng":
      return `制衡 · 选择至少一张手牌或装备，弃几张摸几张。已选 ${g.remaining + selected} 张。`;
    case "Yingzi":
      return "是否发动「英姿」，多摸一张牌？";
    case "Jieying":
      return "劫营 · 是否将营移给对手？";
    case "Zhangcai":
      return `是否发动「彰才」，摸 ${g.remaining} 张牌？`;
  }
}

// Only the private deck cards need extra faces. Hand and equipment skills
// use the same references and controls as an ordinary play.
export function ArrangeCards({
  game,
  view,
  focus,
  select,
  place,
  disabled,
}: {
  game: Game;
  view: ArrangeView;
  focus: number;
  select: (ref: number) => void;
  place?: (verb: "Top" | "Bottom") => void;
  disabled: boolean;
}) {
  const movingVerb = view.moving?.verb;
  const placedCount = view.top.length + view.bottom.length;
  const total = Math.max(1, view.waiting.length + placedCount);
  const progress = Math.min(100, (placedCount / total) * 100);
  const mirror = game.hero === game.rival;
  const canPlace = (verb: "Top" | "Bottom") =>
    !disabled &&
    !!place &&
    game.choices.some((m) => m.verb === verb && m.ref === focus);
  const caption = view.closing
    ? "排牌完成 · 归入牌堆"
    : movingVerb === "Top"
      ? `▲ ${who(game, view.actor)}将牌置于牌堆顶`
      : movingVerb === "Bottom"
        ? `▼ ${who(game, view.actor)}将牌置于牌堆底`
        : !disabled && place
          ? view.waiting.length > 0
            ? focus
              ? "点击「牌堆顶」或「牌堆底」空槽放置"
              : "选择下方待排牌，再点「牌堆顶」或「牌堆底」"
            : "已全部排列完毕"
          : `${who(game, view.actor)}正在排列牌堆…`;
  const renderRow = (verb: "Top" | "Bottom", watermark: string) => {
    const isTop = verb === "Top";
    const items = isTop ? view.top : view.bottom;
    const droppable = canPlace(verb);
    const key = isTop ? "top" : "bottom";
    const emptyCount = Math.max(0, total - items.length);
    return (
      <div
        className={[
          "arrangeRow",
          key,
          movingVerb === verb ? "active" : "",
          droppable ? "canDrop" : "",
        ]
          .filter(Boolean)
          .join(" ")}
        role={droppable ? "button" : undefined}
        tabIndex={droppable ? 0 : undefined}
        aria-label={droppable ? `将选中牌置于${watermark}` : watermark}
        onClick={() => droppable && place?.(verb)}
        onKeyDown={(e) => {
          if (droppable && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            place?.(verb);
          }
        }}
      >
        {items.map((item, i) => (
          <div
            key={item.id}
            data-arrange-slot={`${key}-${i}`}
            className={
              "arrangeSlot" + (view.moving?.id === item.id ? " incoming" : "")
            }
            title={`${watermark} ${i + 1} · ${label(item.card)}`}
          >
            <Face card={item.card} />
          </div>
        ))}
        {Array.from({ length: emptyCount }, (_, i) => (
          <div
            key={`empty-${i}`}
            className={
              "arrangeEmptySlot" + (droppable && i === 0 ? " nextSlot" : "")
            }
            aria-hidden="true"
          >
            <span>{watermark}</span>
          </div>
        ))}
      </div>
    );
  };
  return (
    <section
      className={"arrangePanel" + (view.closing ? " closing" : "")}
      style={{ "--slots": total } as React.CSSProperties}
      aria-label="尽瘁排牌"
    >
      <div className="arrangeRibbon">
        尽瘁{mirror ? ` · ${who(game, view.actor)}` : ""}
      </div>
      <div className="arrangeBoard">
        {renderRow("Top", "牌堆顶")}
        {renderRow("Bottom", "牌堆底")}
      </div>
      <div
        className={
          "arrangeCaption" +
          (movingVerb ? ` ${movingVerb.toLowerCase()}` : "") +
          (view.closing ? " done" : "")
        }
        role="status"
      >
        {caption}
      </div>
      {view.waiting.length > 0 && (
        <div className="arrangeWaiting" aria-label="待排卡牌">
          {view.waiting.map((item, i) => (
            <button
              key={item.id}
              data-arrange-wait={i}
              disabled={disabled}
              aria-pressed={focus === item.ref}
              aria-label={label(item.card)}
              title={label(item.card)}
              onClick={() => select(item.ref)}
            >
              <Face card={item.card} />
            </button>
          ))}
        </div>
      )}
      <div className="arrangeProgress" aria-hidden="true">
        <i style={{ width: `${progress}%` }} />
      </div>
    </section>
  );
}

export function SkillChoice({
  game,
  focus,
  play,
  disabled,
}: {
  game: Game;
  focus: number;
  play: (i: number) => void;
  disabled: boolean;
}) {
  const actions = game.choices.map((m, i) => ({ m, i }));
  if (game.choice === "Arrange") {
    return (
      <>
        {["Top", "Bottom"].map((verb) => {
          const option = actions.find(
            ({ m }) => m.verb === verb && m.ref === focus,
          );
          return (
            <button
              key={verb}
              disabled={disabled || !option}
              onClick={() => option && play(option.i)}
            >
              {verb === "Top" ? "牌顶" : "牌底"}
            </button>
          );
        })}
      </>
    );
  }
  const labels: Record<string, string> = {
    Amplify: "伤害 +1",
    Gift: "对手摸一",
    Refill: "摸三张",
    Invoke: "确定",
    Pass: "取消",
  };
  // Keep each engine index even when placing cancellation last.
  const ordered = actions
    .filter(({ m }) => m.verb !== "Pass")
    .concat(actions.filter(({ m }) => m.verb === "Pass"));
  return (
    <>
      {ordered.map(({ m, i }) => (
        <button
          key={i}
          title={describe(game, m)}
          className={m.verb === "Pass" && game.choice !== "Effect" ? "cancel" : ""}
          disabled={disabled}
          onClick={() => play(i)}
        >
          {labels[m.verb] ?? describe(game, m)}
        </button>
      ))}
    </>
  );
}
