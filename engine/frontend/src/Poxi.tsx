import React from "react";
import { Face, Game, label, who } from "./cards";

const effects = [
  "体力上限减 1",
  "结束出牌，本回合手牌上限减 1",
  "无额外效果",
  "回复 1 点体力",
  "摸 4 张牌",
];

export function poxiSelection(game: Game, picks: number[]) {
  const selected = game.inspected.filter(
    ({ card, ref }) => card[9] || picks.includes(ref),
  );
  const own = selected.filter(({ card }) => card[0] === 4).length;
  const sufficient = game.choices.some((m) => m.verb === "Pick");
  const hint = !sufficient
    ? "花色不足，无法弃牌"
    : selected.length === 4
      ? "己方 " + own + " 张 · " + effects[own]
      : "从双方手牌中选出四种花色各一张";
  return {
    hint: `魄袭 · ${selected.length} / 4　${hint}`,
    canPick(ref: number, card: number[]) {
      return (
        picks.includes(ref) ||
        (game.choices.some((m) => m.verb === "Pick" && m.ref === ref) &&
          !selected.some((c) => c.card[3] === card[3]))
      );
    },
  };
}

export function Poxi({
  game,
  picks,
  disabled,
  pick,
}: {
  game: Game;
  picks: number[];
  disabled: boolean;
  pick: (ref: number) => void;
}) {
  const { canPick } = poxiSelection(game, picks);
  return (
    <section className="skillTray" aria-label="魄袭选牌">
      <div className="skillTrayHead">魄袭 · {who(game, 1 - game.actor)}手牌</div>
      <div className="skillCards">
        {game.inspected
          .filter(({ card }) => card[0] === 13)
          .map(({ card, ref }) => (
            <button
              key={ref}
              title={label(card)}
              aria-label={who(game, 1 - game.actor) + label(card)}
              aria-pressed={!!card[9] || picks.includes(ref)}
              disabled={disabled || !canPick(ref, card)}
              onClick={() => pick(ref)}
            >
              <Face card={card} />
            </button>
          ))}
      </div>
    </section>
  );
}
