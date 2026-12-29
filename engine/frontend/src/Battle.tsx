import React, { useState, useEffect, useRef } from "react";
import {
  ChartNoAxesCombined,
  Play,
  Square,
  Swords,
  Shuffle,
  Dices,
} from "lucide-react";
import { api, fmt, pct, Policy, policyName } from "./api";
import { ModelSelect, useTableModels } from "./TableModels";
import { readLineup, type Lineup } from "./tableOptions";
import {
  formatModelId,
  initialLineup,
  modelName,
  resolveModels,
  strategyReady,
} from "./tableCatalog";
import { HeroId, heroName, heroTitle, portraitStyle, profile } from "./heroes";
import { HeroSelect, RivalSelect, PolicySelect } from "./MatchControls";
import "./battle.css";

type Config = {
  hero: HeroId;
  rival: HeroId | null;
  policy: Policy;
  run: string;
  opponent: string;
  games: number;
  seat: "paired" | "random" | 0 | 1;
  hp: number;
  seed: number;
  device: "auto" | "cpu";
};
type BattleDraft = Omit<Config, keyof Lineup | "run" | "opponent"> &
  Partial<Pick<Config, keyof Lineup | "run" | "opponent">>;
type Group = {
  wins: number;
  losses: number;
  draws: number;
  cutoffs: number;
  finished: number;
  win_rate: number | null;
  avg_turns: number | null;
};
const stages = {
  idle: "等待开始",
  running: "正在对战",
  stopping: "正在停止",
  stopped: "已停止",
  failed: "测试失败",
  done: "测试完成",
};
type Status = {
  device?: "cpu" | "cuda";
  stage: keyof typeof stages;
  config?: Config;
  versions?: (number | null)[];
  groups?: Group[];
  seconds?: number;
  steps?: number;
  error?: string;
};
const activeJob = (state: Status) =>
  ["running", "stopping"].includes(state.stage);
export function Battle({
  active,
  warn,
}: {
  active: boolean;
  warn: (s: string) => void;
}) {
  const { models, refresh, loading, syncing, error } = useTableModels(active);
  const [draft, set] = useState<BattleDraft>({
    policy: "argmax",
    hp: 10000,
    seed: 42,
    games: 100,
    seat: "random",
    device: "auto",
  });
  const [state, update] = useState<Status>({ stage: "idle" }),
    [busy, wait] = useState(false);
  const revision = useRef(0);
  const touched = useRef(false);
  const running = activeJob(state);
  const cfg = running && state.config ? state.config : draft;
  const { run, opponent } = resolveModels(models, cfg);
  const selected = { ...cfg, run, opponent };
  useEffect(() => {
    if (!active || touched.current) return;
    const saved = initialLineup(models, readLineup());
    if (saved)
      set((prev) => {
        if (!models.length && (prev.hero || prev.rival !== undefined)) return prev;
        if (prev.hero && prev.rival !== undefined) {
          const resolved = resolveModels(models, prev);
          if (resolved.run || resolved.opponent) return prev;
        }
        return { ...prev, ...saved, run: undefined, opponent: undefined };
      });
  }, [active, models]);
  useEffect(() => {
    if (!active) return;
    let stopped = false,
      timer = 0;
    async function read() {
      const id = revision.current;
      try {
        const next = await api<Status>("battle");
        if (stopped || id !== revision.current) return;
        update(next);
      } catch (e) {
        if (!stopped) warn(String(e));
      } finally {
        if (!stopped) timer = window.setTimeout(read, running ? 650 : 3500);
      }
    }
    read();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [active, running]);
  async function submit(stop: boolean) {
    wait(true);
    warn("");
    revision.current++;
    try {
      const request =
        !stop && cfg.seat === "random"
          ? { ...selected, seed: crypto.getRandomValues(new Uint32Array(1))[0] }
          : selected;
      update(
        await api<Status>(
          stop ? "battle/stop" : "battle/start",
          // Older local servers only accept an explicit "cpu". Let each
          // server resolve its own default when automatic mode is selected.
          stop ? {} : { ...request, device: request.device === "cpu" ? "cpu" : undefined },
        ),
      );
    } catch (e) {
      warn(String(e));
    } finally {
      revision.current++;
      wait(false);
    }
  }
  if (!active) return null;
  const match = state.config ?? selected;
  const groups = state.groups,
    total = groups?.[0];
  const progress = total?.finished ?? 0;
  const strategyText = (name: string | undefined, i: number) => {
    const role = i === 1 ? match.rival : match.hero;
    if (role === undefined) return "待选武将";
    if (name === undefined) return loading ? "读取模型中…" : "暂无可用模型";
    if (name === "") return "随机出牌";
    if (running && state.versions?.[i] == null) return "正在加载模型…";
    return formatModelId(models, name, role, i === 0, state.versions?.[i]);
  };
  const summary = (name: string | undefined, i: number) => {
    const src = models.find((m) => m.id === name);
    return (
      <span title={src ? modelName(src) : undefined}>
        {strategyText(name, i)}
      </span>
    );
  };
  const missing = (cfg.hero && !strategyReady(models, selected.run, loading)) ||
    (cfg.rival !== undefined && !strategyReady(models, selected.opponent, loading));
  const ready = cfg.hero && cfg.rival !== undefined && !missing && !busy;
  const choice = (away: boolean) => {
    const key = away ? "opponent" : "run";
    return (
      <label>
        {away ? "对手方策略" : "出战方策略"}
        {running ? (
          <select disabled>
            <option>{strategyText(cfg[key], away ? 1 : 0)}</option>
          </select>
        ) : (
          <ModelSelect
            hero={cfg.hero}
            role={away ? cfg.rival : cfg.hero}
            models={models}
            home={!away}
            manual={false}
            loading={loading}
            automatic={cfg[key] === undefined}
            value={selected[key]}
            change={(value) => {
              touched.current = true;
              set({ ...cfg, [key]: value });
            }}
          />
        )}
      </label>
    );
  };
  return (
    <main className="studio league battle">
      <div className="heading">
        <div>
          <small>本机推理　/　独立选择双方策略</small>
          <h1>实战测试</h1>
        </div>
        <a href="#table">
          <Swords size={17} />
          返回牌桌
        </a>
      </div>
      <div className="battleLayout">
        <form
          className="panel"
          onSubmit={(e) => {
            e.preventDefault();
            if (!running && ready) submit(false);
          }}
        >
          <h3>
            <Swords />
            对局设置
          </h3>
          <fieldset disabled={running || busy}>
            <HeroSelect
              value={cfg.hero}
              change={(hero) => {
                touched.current = true;
                set({ ...cfg, hero, run: undefined });
              }}
            />
            <RivalSelect
              value={cfg.rival}
              change={(rival) => {
                touched.current = true;
                set({ ...cfg, rival, opponent: undefined });
              }}
            />
            <div className="between">
              <small>
                {loading
                  ? "读取模型中…"
                  : error || "可用模型组合 " + models.length + " 组"}
              </small>
              <button type="button" onClick={refresh} disabled={loading || syncing}>
                {syncing ? "同步中…" : "刷新模型"}
              </button>
            </div>
            {choice(false)}
            {choice(true)}
            {(selected.run || selected.opponent) && (
              <PolicySelect
                value={cfg.policy}
                change={(policy) => set({ ...cfg, policy })}
              />
            )}
            {missing && !loading && !running && <small>缺少可用模型，请重选或改用随机出牌。</small>}
            {cfg.rival === null && (
              <label>
                白板体力
                <input
                  type="number"
                  required
                  min={1}
                  max={10000}
                  value={cfg.hp || ""}
                  onChange={(e) => set({ ...cfg, hp: +e.target.value })}
                />
              </label>
            )}
            <label>
              测试局数
              <input
                type="number"
                required
                min={1}
                max={10000}
                value={cfg.games || ""}
                onChange={(e) => set({ ...cfg, games: +e.target.value })}
              />
            </label>
            <label>
              发牌与座次
              <select
                value={cfg.seat}
                onChange={(e) =>
                  set({
                    ...cfg,
                    seat:
                      e.target.value === "paired" || e.target.value === "random"
                        ? e.target.value
                        : e.target.value === "0"
                          ? 0
                          : 1,
                  })
                }
              >
                <option value="paired">同牌换座</option>
                <option value="random">每局随机 · 交替先后手</option>
                <option value={0}>固定先手</option>
                <option value={1}>固定后手</option>
              </select>
            </label>
            <label>
              本机推理设备
              <select
                value={cfg.device}
                onChange={(e) =>
                  set({ ...cfg, device: e.target.value === "cpu" ? "cpu" : "auto" })
                }
              >
                <option value="auto">自动 · 优先 NVIDIA GPU</option>
                <option value="cpu">仅 CPU</option>
              </select>
            </label>
            {cfg.seat !== "random" && (
              <label className="battleSeed">
                起始种子
                <div>
                  <input
                    type="number"
                    required
                    min={0}
                    max={Number.MAX_SAFE_INTEGER}
                    value={cfg.seed}
                    onChange={(e) => set({ ...cfg, seed: +e.target.value })}
                  />
                  <button
                    type="button"
                    title="随机生成起始种子"
                    onClick={() =>
                      set({
                        ...cfg,
                        seed: crypto.getRandomValues(new Uint32Array(1))[0],
                      })
                    }
                  >
                    <Dices />
                  </button>
                </div>
              </label>
            )}
          </fieldset>
          <p>
            <Shuffle size={14} />
            {cfg.seat === "random"
              ? `每次开始重新随机抽取 ${cfg.games} 个不重复的种子，先后手交替。`
              : cfg.seat === "paired"
                ? `共用 ${Math.ceil(cfg.games / 2)} 个连续种子，每副牌换座打两局，奇数局时最后一副只打先手。`
                : "每局种子递增 1，武将座次保持不变。"}
          </p>
          {running ? (
            <button
              type="button"
              className="full"
              disabled={busy || state.stage === "stopping"}
              onClick={() => submit(true)}
            >
              <Square />
              停止测试
            </button>
          ) : (
            <button type="submit" className="primary full" disabled={!ready}>
              <Play />
              开始测试
            </button>
          )}
        </form>
        <div className="battleSummary">
          <section className="panel">
            <div className="battlePair">
              <div>
                {match.hero && (
                  <img
                    alt=""
                    style={portraitStyle(match.hero)}
                    src={profile(match.hero).skins[0].portrait}
                  />
                )}
                <div>
                  <strong>
                    {match.hero ? heroTitle(match.hero) : "待选出战武将"}
                  </strong>
                  <small>{summary(match.run, 0)}</small>
                </div>
              </div>
              <b>对</b>
              <div>
                {match.rival !== undefined && (
                  <img
                    alt=""
                    style={portraitStyle(match.rival)}
                    src={
                      match.rival
                        ? profile(match.rival).skins[0].portrait
                        : "/art/shibing1.jpg"
                    }
                  />
                )}
                <div>
                  <strong>
                    {match.rival === undefined
                      ? "待选对手"
                      : match.rival
                        ? heroTitle(match.rival)
                        : "白板 " + fmt(match.hp)}
                  </strong>
                  <small>{summary(match.opponent, 1)}</small>
                </div>
              </div>
            </div>
            <div className="battleMeta">
              <span>
                {match.run === undefined || match.opponent === undefined
                  ? "等待选择策略"
                  : match.run || match.opponent
                  ? policyName(match.policy)
                  : "双方随机"}
              </span>
              <span>
                {match.seat === "paired"
                  ? "同牌换座"
                  : match.seat === "random"
                    ? "每局随机 · 交替先后手"
                    : match.seat === 0
                      ? "固定先手"
                      : "固定后手"}
              </span>
              <span>
                {match.seat === "random" ? "批次种子" : "起始种子"} {match.seed}
              </span>
              <span>
                {state.device === "cuda" ? "本机 GPU · CUDA"
                  : state.device === "cpu" || match.device === "cpu" ? "本机 CPU"
                  : "本机自动选择"}
              </span>
            </div>
            <div className="between">
              <b role="status">{stages[state.stage]}</b>
              <span>
                {fmt(progress)} / {fmt(match.games)} 局
              </span>
            </div>
            <progress value={progress} max={match.games || 1} />
            <div className="between">
              <small>已用 {fmt(state.seconds ?? 0, 1)} 秒</small>
              <small>
                {fmt(state.steps ?? 0)} 步 ·{" "}
                {fmt(state.seconds ? (state.steps ?? 0) / state.seconds : 0)}{" "}
                步/秒
              </small>
            </div>
            {state.error && <p role="alert">{state.error}</p>}
          </section>
          <section className="panel">
            <h3>
              <ChartNoAxesCombined />
              {match.hero ? heroName(match.hero) : "出战方"}战绩
            </h3>
            <div className="battleKpi">
              <div>
                <small>
                  {match.hero ? heroName(match.hero) : "出战方"}胜率
                </small>
                <strong className="mono">{pct(total?.win_rate ?? undefined)}</strong>
              </div>
              <div>
                <small>先手胜率</small>
                <strong className="mono">{pct(groups?.[1].win_rate ?? undefined)}</strong>
              </div>
              <div>
                <small>后手胜率</small>
                <strong className="mono">{pct(groups?.[2].win_rate ?? undefined)}</strong>
              </div>
              <div>
                <small>平均回合</small>
                <strong className="mono">{fmt(total?.avg_turns ?? undefined, 2)}</strong>
              </div>
            </div>
            {total && total.wins + total.draws + total.losses > 0 && (() => {
              const sum = total.wins + total.draws + total.losses;
              return (
                <div className="battleDist" aria-label="胜平负分布">
                  <div className="battleDistBar">
                    <i className="win" style={{ flex: total.wins }} />
                    <i className="draw" style={{ flex: total.draws }} />
                    <i className="loss" style={{ flex: total.losses }} />
                  </div>
                  <div className="battleDistLegend mono">
                    <span className="mint">胜 {fmt(total.wins)} ({pct(total.wins / sum)})</span>
                    <span>平 {fmt(total.draws)} ({pct(total.draws / sum)})</span>
                    <span className="coral">负 {fmt(total.losses)} ({pct(total.losses / sum)})</span>
                  </div>
                </div>
              );
            })()}
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "座次",
                      "已结束",
                      "胜",
                      "负",
                      "平",
                      "截断",
                      "平均回合",
                    ].map((s) => (
                      <th key={s}>{s}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {["全部", "先手", "后手"].map((label, i) => {
                    const r = groups?.[i];
                    return (
                      <tr key={label}>
                        <td>{label}</td>
                        <td>{fmt(r?.finished)}</td>
                        <td>{fmt(r?.wins)}</td>
                        <td>{fmt(r?.losses)}</td>
                        <td>{fmt(r?.draws)}</td>
                        <td>{fmt(r?.cutoffs)}</td>
                        <td>{fmt(r?.avg_turns ?? undefined, 2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p>
              胜负均按{match.hero ? heroName(match.hero) : "出战方"}
              视角。按已结算的胜、负、平计算胜率和平均单人回合数。保护截断单列，停止时未完成的对局不计入。
            </p>
            {state.config && !running && (
              <button
                className="restoreBattle"
                type="button"
                onClick={() => {
                  touched.current = true;
                  set(state.config!);
                }}
              >
                复用本次设置
              </button>
            )}
          </section>
        </div>
      </div>
    </main>
  );
}
