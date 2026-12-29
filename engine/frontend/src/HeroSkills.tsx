import React from "react";
import type { Game } from "./cards";
import { profile } from "./heroes";

export const skillInfo: Record<
  string,
  { name: string; hint: string; play?: boolean }
> = {
  Jincui: {
    name: "尽瘁",
    hint: "开局摸至七张。准备阶段按牌堆中点数 7 的数量调整体力，最低一点。查看等同于体力的牌堆顶牌，分置于牌顶和牌底。",
  },
  Qingshi: {
    name: "情势",
    hint: "出牌阶段使用牌后，若手中仍有同名牌，可对一个目标加伤、令对手摸一张，或自己摸三张并停用至本回合结束。每回合每个牌名限一次。",
  },
  Zhizhe: {
    name: "智哲",
    play: true,
    hint: "限定技。复制一张手牌，复制牌因自己使用或打出而进入弃牌堆时收回，本回合内不能再使用或打出。",
  },
  Xiongmu: {
    name: "雄幕",
    hint: "轮开始可摸至体力上限，再用手牌或装备置换点数 8 的牌。本轮这些牌不计入手牌上限。每回合首次受伤时，手牌数不超过体力则伤害减一。",
  },
  Zhangcai: {
    name: "彰才",
    hint: "使用或打出点数 8 的牌时，可按手牌中剩余同点数牌的数量摸牌，至少一张。",
  },
  Ruxian: {
    name: "儒贤",
    play: true,
    hint: "限定技。出牌阶段发动，直到你的下一回合开始前，彰才对所有点数生效。",
  },
  Zhiheng: {
    name: "制衡",
    play: true,
    hint: "出牌阶段限一次。弃置至少一张手牌或装备区的牌，然后摸等量的牌。",
  },
  Yingzi: {
    name: "英姿",
    hint: "摸牌阶段，你可以多摸一张牌。",
  },
  Yinghun: {
    name: "英魂",
    hint: "准备阶段，若已受伤，可令对方摸 X 弃一或摸一弃 X，X 为已损失体力",
  },
  Poxi: {
    name: "魄袭",
    play: true,
    hint: "出牌阶段限一次，查看对方手牌，可从双方手中弃置四张不同花色的牌。己方弃 0 张减 1 上限，1 张结束出牌且手牌上限减 1，3 张回血，4 张摸四张。",
  },
  Jieying: {
    name: "劫营",
    hint: "回合开始场上无营则获得营。持营者多摸一张，多出一次杀，手牌上限加一。结束阶段可移给对手，对手回合结束时获得其全部手牌。",
  },
};

export function HeroSkills({
  game,
  canMove,
  play,
}: {
  game: Game;
  canMove: boolean;
  play: (index: number) => void;
}) {
  return (
    <div className="heroSkills">
      {profile(game.hero).skills.map((key) => {
        const skill = skillInfo[key];
        if (!skill) return <b key={key}>{key}</b>;
        const state = game.players[game.sj].skills[key] ?? [];
        const active = game.sj === game.actor && game.skill === key;
        const used =
          ["Ruxian", "Zhizhe", "Qingshi", "Zhiheng"].includes(key) && !!state[0];
        const mark = key === "Ruxian" && state[1] ? "生效" : used ? "已用" : "";
        const action = game.choices.findIndex((c) => c.verb === "Invoke" && c.skill === key);
        return skill.play ? (
          <button
            key={key}
            className={active || mark === "生效" ? "lit" : ""}
            disabled={!canMove || action < 0}
            onClick={() => play(action)}
            title={skill.hint}
          >
            {skill.name}
            {mark && <small>{mark}</small>}
          </button>
        ) : (
          <b key={key} className={active ? "lit" : ""} title={skill.hint}>
            {skill.name}
            {mark && <small>{mark}</small>}
          </b>
        );
      })}
    </div>
  );
}
