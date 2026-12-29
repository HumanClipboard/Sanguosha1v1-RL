import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { equipmentLayout, Face, Game, who, label, names } from "./cards";
import { factionName, heroName, profile, portraitStyle } from "./heroes";
import { skillInfo } from "./HeroSkills";
import { harvestActions, type HarvestCard } from "./harvest";

export function HarvestPanel({
  g,
  slots,
  canMove,
  pick,
}: {
  g: Game;
  slots: HarvestCard[];
  canMove: boolean;
  pick: (action: number, slot: number) => void;
}) {
  const actions = harvestActions(g, slots);
  const prompt = slots.every((slot) => slot.owner != null)
    ? "选牌结束"
    : g.decision === 4
      ? "等待无懈可击响应"
      : g.decision === 10 && slots.some((slot) => slot.owner === g.actor)
        ? who(g, g.actor) + "已选牌"
        : g.decision === 0
          ? "等待对方操作"
          : canMove
            ? "请选择一张牌"
            : who(g, g.actor) + "选牌中";
  return (
    <section className="harvest" aria-label="五谷丰登">
      <h3>五谷丰登</h3>
      <div className="harvestCards">
        {slots.map(({ face, owner }, i) => {
          const action = actions[i];
          const claimed = owner == null ? "" : who(g, owner) + "已取";
          return (
            <button
              key={i}
              data-harvest={i}
              disabled={!canMove || action == null}
              aria-label={claimed ? label(face) + " · " + claimed : label(face)}
              title={label(face)}
              onClick={() => action != null && pick(action, i)}
            >
              <Face card={face} />
              {claimed && <span>{claimed}</span>}
            </button>
          );
        })}
      </div>
      <div role="status">{prompt}</div>
    </section>
  );
}

const judgeIcons: Record<number, string> = {
  29: "DecideLeBuSiShu",
  30: "DecideShanDian",
  43: "DecideBingLiangCunDuan",
};

function Clock({ active }: { active: boolean }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setSeconds((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, [active]);
  return (
    <time>
      {[Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
        .map((v) => String(v).padStart(2, "0"))
        .join(":")}
    </time>
  );
}

export function TopBar({
  active,
  match,
  mode,
  mixer,
  settings,
  navigation,
}: {
  active: boolean;
  match: number;
  mode: string;
  mixer: React.ReactNode;
  settings: (skin: boolean) => void;
  navigation: React.ReactNode;
}) {
  const menu = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    function close(e: Event) {
      if (menu.current && !menu.current.contains(e.target as Node))
        menu.current.open = false;
    }
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, []);
  return (
    <div className="tableBar">
      <img className="olLogo" src="/table/topBarBG_logo.webp" alt="三国杀" />
      <span>{mode} [1V1]</span>
      <Clock key={match} active={active} />
      {mixer}
      <button
        className="configure"
        title="开局设置"
        aria-label="开局设置"
        onClick={() => settings(false)}
      />
      <button
        className="costume"
        title="画面与音乐"
        onClick={() => settings(true)}
      />
      <details
        ref={menu}
        onKeyDown={(e) => {
          if (e.key === "Escape") e.currentTarget.open = false;
        }}
      >
        <summary>菜单 ▾</summary>
        <div
          onClick={() => {
            menu.current!.open = false;
          }}
        >
          {navigation}
        </div>
      </details>
      <a href="#battle" title="前往实战测试">
        返回
      </a>
    </div>
  );
}

export function Deck({ g }: { g: Game }) {
  const round = Math.ceil(g.turn / 2);
  return (
    <div
      className="deck"
      title={`第 ${g.turn} 回合 · 弃牌 ${g.trash}`}
      aria-label={`第 ${round} 轮，剩余牌 ${g.deck_count}`}
    >
      <span className="stackBack" />
      <b>
        {String(round)
          .split("")
          .map((digit, i) => (
            <img key={i} alt={digit} src={`/table/round_${digit}.webp`} />
          ))}
      </b>
      <span>{g.deck_count}</span>
    </div>
  );
}

const emblems = ["wuqi", "fangju", "jianyima", "jiayima", "baowu"];
export function Equipment({
  card: c,
  small = false,
  half = false,
}: {
  card: number[];
  small?: boolean;
  half?: boolean;
}) {
  const rank = label(c).split(" ")[0].slice(1);
  const suit = ["", "spade", "club", "heart", "diamond"][c[3]];
  const slot = c[6];
  const prefix =
    slot === 0
      ? "一二三四五"[c[11] - 1]
      : slot === 2
        ? "−1"
        : slot === 3
          ? "+1"
          : "";
  return (
    <span className="equipFace" role="img" aria-label={label(c)}>
      {small ? (
        <img
          className="equipStrip"
          src={
            half
              ? "/table/equip_" + emblems[slot] + ".webp"
              : "/table/equip-" + c[2] + ".webp"
          }
          alt=""
        />
      ) : (
        <>
          <span
            className="equipEmblem"
            style={{ backgroundImage: "url(/table/card-" + c[2] + ".webp)" }}
          />
          {prefix && <span className="equipRange">{prefix}</span>}
          <span className="equipName">{names[c[2]]}</span>
        </>
      )}
      <img
        className="equipRank"
        alt=""
        src={
          "/table/other_" + (c[3] >= 3 ? "red" : "black") + "_" + rank + ".webp"
        }
      />
      <img
        className="equipSuit"
        alt=""
        src={"/table/other_" + suit + ".webp"}
      />
    </span>
  );
}

export function Hero({
  g,
  seat,
  aim,
  chosen,
  targeted,
  pick,
  portrait,
}: {
  g: Game;
  seat: number;
  aim: boolean;
  chosen: boolean;
  targeted: boolean;
  pick: () => void;
  portrait: string;
}) {
  const p = g.players[seat],
    home = seat === g.sj,
    hero = home ? g.hero : g.rival,
    faction = (hero && profile(hero).faction) || "qun",
    divine = faction === "shen";
  const zone = g.public.filter((c) => c[1] === (seat === g.actor ? 1 : 2));
  const gear = zone.filter((c) => c[0] === 5);
  const layout = equipmentLayout(gear);
  const hp = Math.max(0, p.hp);
  const health =
    hp * 3 <= p.max ? "red" : hp * 3 <= 2 * p.max ? "yellow" : "green";
  const numeric = p.max > 5;
  const hpText = `体力 ${p.hp} / ${p.max}`;
  const order = seat === 0 ? "先手" : "后手";
  return (
    <div
      className={[
        "general",
        home ? "home" : "away",
        divine ? "divine" : "",
        aim ? "aim" : "",
        chosen ? "marked" : "",
        !home && g.active === seat && g.result < 0 ? "inTurn" : "",
        targeted ? "targeted" : "",
      ].join(" ")}
    >
      <button
        data-hero={hero ?? "blank"}
        data-seat={seat}
        aria-label={"选择目标" + who(g, seat)}
        title={`${who(g, seat)} · ${order} · ${hpText} · 手牌 ${p.hand}`}
        disabled={!aim}
        onClick={pick}
        className="painting"
      >
        <span className="portraitFrame">
          <img
            className="portrait"
            style={portraitStyle(hero)}
            src={portrait}
            alt=""
          />
        </span>
        <strong>
          {divine ? (
            <i className="divineEmblem" role="img" aria-label="神" />
          ) : faction !== "wu" && faction !== "qun" ? (
            <i className="factionEmblem" data-faction={faction}>
              {factionName(faction)}
            </i>
          ) : (
            <img
              alt={factionName(faction)}
              src={"/table/" + faction + ".webp"}
            />
          )}
          <span className="generalName">
            {[...(hero ? heroName(hero) : "白板")].map((glyph, i) => (
              <span key={i}>{glyph}</span>
            ))}
          </span>
        </strong>
        <img
          className="seatId"
          alt={order}
          src={`/table/Player_${home ? "Self" : ""}Index_${seat + 1}.webp`}
        />
        <img
          className="identity"
          alt={home ? order : "对手"}
          src={
            home
              ? `/table/figure_new1v1_${seat === 0 ? 4 : 1}.webp`
              : "/table/figure_m_0.webp"
          }
        />
        <span className="stock" title="手牌数">
          {p.hand}
          {home && <small>/{p.limit}</small>}
        </span>
        <span
          className={
            "health " +
            health +
            (numeric ? " numeric" : "") +
            (p.max > 99 ? " wide" : "")
          }
          title={hpText}
          aria-label={hpText}
        >
          {Array.from({ length: numeric ? 1 : p.max }, (_, i) => (
            <img
              key={i}
              alt=""
              src={`/table/blood_${numeric || i < hp ? health : "empty"}_${home ? "b" : "s"}.webp`}
            />
          ))}
          {numeric && (
            <b>
              {hp}
              <br />/<br />
              {p.max}
            </b>
          )}
        </span>
        {p.chain && (
          <img
            className="chain"
            alt="连环"
            src="/table/tie_suo_lian_huan_state.webp"
          />
        )}
      </button>
      <div className="badges">
        {!!p.skills.Ruxian?.[1] && <span className="skillTag">儒贤</span>}
        {p.camp && (
          <span
            className="campMark"
            title="营 · 摸牌阶段多摸一张，出杀次数和手牌上限各加一"
          >
            营
          </span>
        )}
        {zone
          .filter((c) => c[0] === 6)
          .map((c, i) => (
            <img
              key={i}
              title={label(c)}
              alt={label(c)}
              src={"/table/" + judgeIcons[c[2]] + ".webp"}
            />
          ))}
      </div>
      {!home && hero && (
        <div className="awaySkills">
          {profile(hero).skills.map((key) => (
            <span
              key={key}
              title={skillInfo[key]?.hint}
              className={
                ["Ruxian", "Zhizhe", "Qingshi", "Zhiheng"].includes(key) &&
                p.skills[key]?.[0]
                  ? "spent"
                  : ""
              }
            >
              {skillInfo[key]?.name ?? key}
            </span>
          ))}
        </div>
      )}
      {!home && (
        <div className={"worn" + layout}>
          {gear.map((c) => (
            <span key={c[6]} data-slot={c[6]} title={label(c)}>
              <Equipment
                key={label(c)}
                small
                half={layout.includes("crowded") && [2, 3].includes(c[6])}
                card={c}
              />
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

// Finishing a card flight doesn't change the log. Keep its rows and scroll
// position intact between batches.
export function OpponentHand({ g }: { g: Game }) {
  const [collapsed, setCollapsed] = useState(false);
  const opponentSeat = 1 - g.sj;
  const cards = g.away ?? (g.actor !== g.sj ? g.cards : []);
  const acting = g.result < 0 && g.actor === opponentSeat;
  return (
    <section
      className={[
        "observed",
        acting ? "acting" : "",
        collapsed ? "collapsed" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      aria-label={`${who(g, opponentSeat)}手牌`}
    >
      <header className="observedHead">
        <span className="observedTitle">
          <b>{who(g, opponentSeat)}手牌</b>
          <small>{cards.length}</small>
        </span>
        <button
          type="button"
          className="observedToggle"
          aria-expanded={!collapsed}
          onClick={() => setCollapsed((v) => !v)}
        >
          {collapsed ? "展开" : "收起"}
        </button>
      </header>
      {!collapsed && (
        <div
          className="observedCards"
          style={{ "--gaps": Math.max(1, cards.length - 1) } as React.CSSProperties}
        >
          {cards.map((c, i) => (
            <span
              className="observedCard"
              key={`${i}-${c[2]}-${c[3]}-${c[4]}`}
              title={label(c)}
            >
              <Face card={c} />
            </span>
          ))}
          {!cards.length && <span className="observedEmpty">暂无手牌</span>}
        </div>
      )}
    </section>
  );
}

export const BattleLog = React.memo(function BattleLog({
  g,
  logs,
  prompt,
}: {
  g: Game;
  logs: string[];
  prompt: string;
}) {
  const [scope, setScope] = useState(0);
  const filters = ["全", who(g, g.sj), who(g, 1 - g.sj)];
  const filter = filters[scope];
  const entries = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const visible = logs
    .filter((line) => filter === "全" || line.includes("  ·  " + filter + "　"))
    .reverse();
  useLayoutEffect(() => {
    follow.current = true;
  }, [filter, !logs.length]);
  useLayoutEffect(() => {
    const el = entries.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [logs, filter]);
  return (
    <>
      <div className="filters">
        {filters.map((f, i) => (
          <button
            key={f}
            aria-pressed={f === filter}
            onClick={() => setScope(i)}
          >
            {g.hero === g.rival && i
              ? (i === 1 ? g.sj : 1 - g.sj) === 0
                ? "先手"
                : "后手"
              : f}
          </button>
        ))}
      </div>
      <div
        className="battleEntries"
        ref={entries}
        onScroll={({ currentTarget: el }) => {
          follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 4;
        }}
      >
        {!logs.length && !g.index && (
          <div className="entry">
            <small>对局开始</small>
            <b>{who(g, 0)}</b>先手
            <br />
            {[0, 1]
              .filter((i) => filter === "全" || filter === who(g, i))
              .map((i) => (
                <div key={i}>
                  <b>{who(g, i)}</b>从摸牌堆获得{g.players[i].hand}张牌
                </div>
              ))}
            {prompt}
          </div>
        )}
        {!logs.length && !!g.index && (
          <div className="entry">回放定位 · 第 {g.index} 步</div>
        )}
        {!!logs.length && !visible.length && (
          <div className="entry">暂无匹配事件</div>
        )}
        {visible.map((line, i) => {
          const [turn, text] = line.split("  ·  ");
          const [actor, action] = text.split("　");
          return (
            <div key={i + "-" + line} className="entry">
              {(!i || !visible[i - 1].startsWith(turn + "  ·")) && (
                <small>{turn}</small>
              )}
              <b>{actor}</b>
              {action.split(/([♠♣♥♦](?:10|[A2-9JQK]))/).map((part, j) =>
                j % 2 ? (
                  <u className={/[♥♦]/.test(part) ? "red" : ""} key={j}>
                    {part}
                  </u>
                ) : (
                  part
                ),
              )}
            </div>
          );
        })}
      </div>
    </>
  );
});
