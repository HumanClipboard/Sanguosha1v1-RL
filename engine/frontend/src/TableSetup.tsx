import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowLeftRight,
  Check,
  Dices,
  Eye,
  Heart,
  Plus,
  RefreshCw,
  Shield,
  Swords,
  UserRound,
} from "lucide-react";
import {
  factionName,
  heroIds,
  heroName,
  heroTitle,
  portraitStyle,
  profile,
  rivalName,
  type HeroId,
} from "./heroes";
import { skillInfo } from "./HeroSkills";
import { PolicySelect } from "./MatchControls";
import { ModelSelect, useTableModels } from "./TableModels";
import {
  initialLineup,
  pairOptionLabel,
  resolveModels,
  strategyReady,
} from "./tableCatalog";
import {
  changeLineup,
  fromModel,
  newDraft,
  randomLineup,
  readLineup,
  swapLineup,
  type Draft,
  type TableOptions,
} from "./tableOptions";
import "./tableSetup.css";

export function TableSetup({
  active,
  current,
  busy,
  start,
  cancel,
}: {
  active: boolean;
  current?: Draft;
  busy: boolean;
  start: (options: TableOptions, draft: Draft) => void;
  cancel: () => void;
}) {
  const [draft, set] = useState<Draft>(() => current ?? newDraft());
  const [home, focusHome] = useState(true);
  const touched = useRef(false);
  const { models, loading, syncing, error, refresh } = useTableModels(active);
  useEffect(() => {
    if (current || touched.current || !models.length) return;
    set((prev) => {
      const resolved = resolveModels(models, prev);
      if (prev.hero && prev.rival !== undefined && (resolved.run || resolved.opponent))
        return prev;
      const next = initialLineup(models, readLineup());
      if (!next) return prev;
      return { ...prev, ...next, run: undefined, opponent: undefined };
    });
  }, [models, current]);
  const { hero, rival, seat, hp, watch, randomSeed, seed, policy } = draft;
  const pair = hero && rival !== undefined ? { hero, rival } : null;
  const { run: homeModel, opponent } = resolveModels(models, draft);
  const run = watch ? homeModel : "";
  const withModel = !!(run || opponent);
  const missing = (!!hero && !strategyReady(models, run, loading)) ||
    (rival !== undefined && !strategyReady(models, opponent, loading));
  const ready = pair && !busy && !missing;
  const update = (fields: Partial<Draft>) => set({ ...draft, ...fields });
  const choose = (id: HeroId) => {
    touched.current = true;
    set(changeLineup(draft, home ? { hero: id } : { rival: id }));
    if (home && rival === undefined) focusHome(false);
    else if (!home && !hero) focusHome(true);
  };

  function side(first: boolean) {
    const id = first ? hero : rival;
    const label = first ? "出战方" : "对手方";
    const name = id === undefined ? "待选武将" : rivalName(id);
    return (
      <div className="lineupSide" data-active={first === home}>
        <button
          type="button"
          className="chooseSide"
          aria-pressed={first === home}
          aria-label={label + "选将 · " + name}
          onClick={() => focusHome(first)}
        >
          <span className="sidePortrait">
            {id === undefined ? (
              <Plus />
            ) : (
              <img
                alt=""
                style={portraitStyle(id)}
                src={id ? profile(id).skins[0].portrait : "/art/shibing1.jpg"}
              />
            )}
          </span>
          <span>
            <small>
              {label} · {first === (seat === 0) ? "先手" : "后手"}
            </small>
            <strong>{name}</strong>
          </span>
        </button>
        <ModelSelect
          models={models}
          role={id}
          hero={hero}
          home={first}
          manual={first && !watch}
          loading={loading}
          automatic={(first ? draft.run : draft.opponent) === undefined}
          value={first ? run : opponent}
          change={(value) => {
            touched.current = true;
            update(first ? { run: value } : { opponent: value });
          }}
        />
      </div>
    );
  }

  return (
    <main className="tableSetup">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (ready && pair && opponent !== undefined && run !== undefined)
            start({ ...draft, ...pair, run, opponent }, draft);
        }}
      >
        <fieldset disabled={busy}>
          <div className="setupHeading">
            <h1>
              对局设置 <small>1V1</small>
            </h1>
            <div className="seg" aria-label="对局模式" role="group">
              <button
                type="button"
                aria-pressed={!watch}
                className={!watch ? "picked" : ""}
                onClick={() => update({ watch: false })}
              >
                <UserRound /> 手动对局
              </button>
              <button
                type="button"
                aria-pressed={watch}
                className={watch ? "picked" : ""}
                onClick={() => update({ watch: true })}
              >
                <Eye /> 观战
              </button>
            </div>
            <div className="modelPresets">
              <select
                aria-label="套用模型组合"
                value=""
                disabled={!models.length}
                onChange={(e) => {
                  const model = models.find((m) => m.id === e.target.value);
                  if (model) {
                    touched.current = true;
                    update(fromModel(model));
                  }
                }}
              >
                <option value="" disabled>
                  {syncing ? "正在同步模型…" : loading
                    ? "读取模型中…"
                    : models.length
                      ? "套用模型组合"
                      : error
                        ? "模型离线"
                        : "暂无已保存模型"}
                </option>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {pairOptionLabel(m)}
                  </option>
                ))}
              </select>
              <button
                type="button"
                aria-label="刷新模型"
                title={syncing ? "正在同步模型…" : "刷新模型"}
                disabled={loading || syncing}
                onClick={refresh}
              >
                <RefreshCw />
              </button>
            </div>
          </div>
          {(error || (missing && !loading)) && (
            <small className="setupNote" role="status">
              {error || "当前有一方缺少可用模型。"} {missing && "可重新选择模型或改用随机出牌。"}
            </small>
          )}
          <div className="lineup">
            {side(true)}
            <button
              type="button"
              className="swapSides"
              aria-label="交换双方"
              title="交换双方武将和策略"
              disabled={!hero || !rival}
              onClick={() => {
                touched.current = true;
                set(swapLineup(draft));
              }}
            >
              <ArrowLeftRight />
            </button>
            {side(false)}
          </div>
          <div className="rosterHeading">
            <h2 aria-live="polite">{home ? "选择出战武将" : "选择对手武将"}</h2>
            <button
              type="button"
              aria-pressed={rival === null}
              className={rival === null ? "picked" : ""}
              onClick={() => {
                touched.current = true;
                set(
                  changeLineup(draft, {
                    rival: rival === null ? undefined : null,
                  }),
                );
                focusHome(rival !== null);
              }}
            >
              <Shield /> 白板对手
            </button>
            <button
              type="button"
              onClick={() => {
                touched.current = true;
                set(changeLineup(draft, randomLineup()));
              }}
            >
              <Dices /> 随机配将
            </button>
          </div>
          <div className="setupRoster">
            {heroIds.map((id) => {
              const info = profile(id);
              const mark =
                hero === id
                  ? rival === id
                    ? "双方"
                    : "出战"
                  : rival === id
                    ? "对手"
                    : "";
              return (
                <button
                  type="button"
                  key={id}
                  aria-label={heroTitle(id)}
                  aria-pressed={(home ? hero : rival) === id}
                  className="rosterCard"
                  onClick={() => choose(id)}
                >
                  <img
                    alt=""
                    style={portraitStyle(id)}
                    src={info.skins[0].portrait}
                  />
                  <span className="factionSeal" data-faction={info.faction}>
                    {factionName(info.faction)}
                  </span>
                  {mark && (
                    <span className="roleMark">
                      <Check />
                      {mark}
                    </span>
                  )}
                  <span className="rosterTitle">
                    <strong>{info.name}</strong>
                    <span title="初始体力 / 体力上限">
                      <Heart />
                      {info.hp}/{info.max}
                    </span>
                  </span>
                  <span className="rosterSkills">
                    {info.skills.map((key) => (
                      <span key={key} title={skillInfo[key]?.hint}>
                        {skillInfo[key]?.name ?? key}
                      </span>
                    ))}
                  </span>
                </button>
              );
            })}
          </div>
          <div className="setupFooter">
            <label>
              先手
              <select
                aria-label="先手"
                value={seat}
                onChange={(e) =>
                  update({ seat: e.target.value === "0" ? 0 : 1 })
                }
              >
                <option value={0}>
                  出战方{hero && " · " + heroName(hero)}
                </option>
                <option value={1}>
                  对手方{rival !== undefined && " · " + rivalName(rival)}
                </option>
              </select>
            </label>
            {rival === null && (
              <label>
                白板体力
                <input
                  type="number"
                  required
                  min={1}
                  max={10000}
                  value={hp || ""}
                  onChange={(e) => update({ hp: +e.target.value })}
                />
              </label>
            )}
            {withModel && (
              <PolicySelect
                value={policy}
                change={(policy) => update({ policy })}
              />
            )}
            <div className="setupSeed">
              <label htmlFor="match-seed">对局种子</label>
              <label>
                <input
                  type="checkbox"
                  checked={randomSeed}
                  onChange={(e) => update({ randomSeed: e.target.checked })}
                />
                随机
              </label>
              <input
                type="number"
                id="match-seed"
                required
                min={0}
                max={Number.MAX_SAFE_INTEGER}
                readOnly={randomSeed}
                value={Number.isNaN(seed) ? "" : seed}
                onChange={(e) => update({ seed: e.target.valueAsNumber })}
              />
            </div>
            <div className="setupActions">
              {current && (
                <button type="button" onClick={cancel}>
                  <ArrowLeft /> 返回本局
                </button>
              )}
              <button type="submit" className="primary" disabled={!ready}>
                <Swords />
                {busy ? "正在开局…" : "开启新局"}
              </button>
            </div>
          </div>
        </fieldset>
      </form>
    </main>
  );
}
