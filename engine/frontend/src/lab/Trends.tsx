import React, { useEffect, useState } from "react";
import { Flame, HeartPulse, ChartSpline, Swords, ScanSearch } from "lucide-react";
import { heroName, rivalName } from "../heroes";
import {
  Config,
  Gate,
  Live,
  Pair,
  Row,
  Score,
  fmt,
  pct,
  ratio,
  sum,
  sumRole,
  rescueStatus,
  rollingSlice,
  pooledMetric,
  beliefGrains,
  beliefWindow,
  date,
  recent,
  frozenTrend,
  summarizeWindow,
  forecastWindow,
  supervisionWindow,
} from "./types";

const num = (n: number) => fmt(n, Math.abs(n) < 0.1 ? 5 : Math.abs(n) < 10 ? 3 : 1);
const signedNum = (n?: number | null, digits = 3) =>
  n == null ? "—" : (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toFixed(digits);
const decisionKeys = new Set<keyof Row["decisions"]>(["fire", "pay", "rescue", "rescue_one", "rescue_many", "save_self"]);

type MetricDef = {
  id: string;
  label: string;
  dual?: boolean;
  percent?: boolean;
  signed?: boolean;
  rolling?: boolean;
};

function WindowControl({
  value,
  onChange,
  max,
  presets,
  allowAll,
  label,
}: {
  value: number;
  onChange: (n: number) => void;
  max: number;
  presets: number[];
  allowAll?: boolean;
  label: string;
}) {
  const cap = Math.max(1, max);
  const [draft, setDraft] = useState(value > 0 ? String(value) : "");
  useEffect(() => {
    setDraft(value > 0 ? String(value) : "");
  }, [value]);

  const commit = (raw: string) => {
    const parsed = parseInt(raw, 10);
    if (Number.isFinite(parsed) && parsed >= 1) {
      const clamped = Math.min(cap, parsed);
      onChange(clamped);
      setDraft(String(clamped));
    } else if (value > 0) {
      setDraft(String(value));
    } else {
      setDraft("");
    }
  };

  return (
    <div className="rl-win-ctrl" role="group" aria-label={label}>
      <div className="rl-seg">
        {presets.map((p) => {
          const text = p === 0 ? "全部" : p === 1 ? "单轮" : String(p);
          if (p === 0 && !allowAll) return null;
          return (
            <button
              key={p}
              type="button"
              aria-pressed={value === p}
              onClick={() => onChange(p)}
            >
              {text}
            </button>
          );
        })}
      </div>
      <label className="rl-win-input" title={`手动输入统计轮数（1–${cap}）`}>
        <input
          type="number"
          inputMode="numeric"
          min={1}
          max={cap}
          aria-label={label + "轮数"}
          placeholder="N"
          value={draft}
          onChange={(e) => {
            const next = e.target.value;
            setDraft(next);
            const parsed = parseInt(next, 10);
            if (Number.isFinite(parsed) && parsed >= 1 && parsed <= cap) {
              onChange(parsed);
            }
          }}
          onBlur={() => commit(draft)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              commit(draft);
              e.currentTarget.blur();
            }
          }}
        />
        <span>轮</span>
      </label>
    </div>
  );
}

const frozenId = "frozen";
const groupId = (g: Gate) => g.hp + "-" + g.anchor;

function scoreDetail(s: Score) {
  const draws = s.draws > 0 ? ` / ${fmt(s.draws)} 平` : "";
  return `${fmt(s.wins)} 胜 / ${fmt(s.losses)} 负${draws}（共 ${fmt(s.games)} 局） · 均 ${fmt(s.mean_turns, 1)} 回合 · 截断 ${fmt(s.cutoffs)}`;
}

function DeltaLabel({
  delta,
  reliable,
  boundary,
  first,
}: {
  delta: number | null;
  reliable: boolean;
  boundary: string | null;
  first: boolean;
}) {
  if (!reliable) return <strong className="loss">截断超限</strong>;
  if (delta == null) {
    return <strong className="flat">{first || boundary ? "同组首次" : "不可比"}</strong>;
  }
  if (delta === 0) return <strong className="flat">持平</strong>;
  return (
    <strong className={delta > 0 ? "gain" : "loss"}>
      {delta > 0 ? "+" : "−"}
      {Math.abs(delta).toFixed(1)} pp
    </strong>
  );
}

function buildMetrics(cfg: Config | undefined, rows: Row[], windowSize: number): MetricDef[] {
  const hero = cfg?.hero_pool?.length || (cfg && cfg.hero === cfg.rival) ? "角色一" : heroName(cfg?.hero);
  const isDuel = cfg?.rival != null;
  const isSunJian = cfg?.hero === "sunjian";
  const hasLevels = !isDuel && (cfg?.levels.length ?? 1) > 1;
  const hasRivalDecisions = rows.some((r) => r.rival_decisions != null);
  const hasSearch = rows.some(r => r.mode !== "ppo" && r.roles.some(m => m?.q_spread != null));
  const winTag = windowSize <= 1 ? "单轮" : `近${windowSize}轮`;

  const list: MetricDef[] = [
    {
      id: "rolling",
      label: `${winTag}${hero}混合胜率`,
      percent: true,
      rolling: true,
    },
  ];
  if (rows.some(r => r.self_play)) {
    list.push(
      {id: "current_wr", label: "当前双方自博弈胜率", dual: true, percent: true},
      {id: "first_wr", label: `当前自博弈 · ${hero}先手胜率`, percent: true},
      {id: "second_wr", label: `当前自博弈 · ${hero}后手胜率`, percent: true},
      {id: "history_wr", label: "对历史版本胜率（双方）", dual: true, percent: true},
      {id: "games_hour", label: "已结算局数 / 小时"},
      {id: "effective_rate", label: "有效学习决策 / 秒"},
      {id: "inference_batch", label: "采集平均推理批量"},
    );
  }
  if (hasLevels) {
    list.push({
      id: "rolling_main",
      label: `${winTag}主档胜率`,
      percent: true,
      rolling: true,
    });
  }
  list.push(
    {
      id: "learner_wr",
      label: "学习方胜率对比（双方）",
      dual: true,
      percent: true,
    },
    {
      id: "single",
      label: windowSize <= 1 ? `单轮${hero}胜率` : `${hero}胜率（含跨档）`,
      percent: true,
    },
    {
      id: "turns",
      label: "平均回合",
    },
    {
      id: "rate",
      label: "采集学习决策 / 秒（含截断）",
    },
    {
      id: "entropy",
      label: "完整动作熵（双方）",
      dual: true,
    },
    {
      id: "kl",
      label: cfg?.algorithm === "search" ? "搜索目标 KL（双方）" : "PPO 近似 KL（双方）",
      dual: true,
    },
    {
      id: "value_loss",
      label: "价值损失（双方）",
      dual: true,
    },
    {
      id: "mean_value",
      label: "平均估值（双方）",
      dual: true,
      signed: true,
    },
  );
  if (rows.some(r => r.roles.some(m => m.group_entropy != null))) {
    list.push({ id: "weighted_entropy", label: "PPO 加权熵（乘系数前）", dual: true },
              { id: "group_entropy", label: "组间熵", dual: true },
              { id: "inner_entropy", label: "组内条件熵（加权前）", dual: true },
              { id: "entropy_coefficient", label: "熵系数（逐轮实际值）" });
  }
  if (rows.some(r => r.roles.some(m => m.adv_std != null))) {
    list.push({ id: "adv_std", label: "标准化前优势标准差", dual: true });
  }
  for (const [id, label] of [["policy_clip_fraction", "策略裁剪率"], ["clip_fraction", "价值裁剪率"],
    ["value_saturation", "估值饱和率（|V| ≥ 0.99）"]] as const) {
    if (rows.some(r => r.roles.some(m => m[id] != null))) list.push({ id, label, dual: true, percent: true });
  }
  if (rows.some(r => r.inference_graphs)) {
    list.push({ id: "inference_graphs", label: "采集图命中率（按批次）", percent: true },
              { id: "inference_graph_rows", label: "采集图命中率（按局面）", percent: true });
  }
  if (rows.some(r => r.roles.some(m => m.training_graphs))) {
    list.push({ id: "training_graphs", label: "训练图命中率（按批次）", dual: true, percent: true },
              { id: "training_graph_rows", label: "训练图命中率（按样本）", dual: true, percent: true });
  }
  if (rows.some(r => r.roles.some(m => m.belief))) {
    for (const [key, name] of beliefGrains) {
      list.push({ id: "belief_" + key, label: "猜牌 · " + name + " ΔNLL", dual: true, signed: true });
    }
  }
  if (rows.some((r) => r.roles.some((m) => m.terminal_mse != null))) {
    const fields = [
      ["terminal_ev", "终局解释方差 EV"], ["terminal_mse", "终局 MSE"], ["ece", "校准误差 ECE"],
      ["score_mse", "期望得分 MSE"], ["aux_turn_ce", "辅助交叉熵 · 剩余回合"],
      ["aux_hand_ce", "辅助交叉熵 · 己方手牌变化"],
      ["aux_response_ce", "辅助交叉熵 · 对手响应"],
      ["aux_hp_ce", "辅助交叉熵 · 双方体力变化"],
      ["aux_rival_hand_ce", "辅助交叉熵 · 对手手牌变化"],
      ["aux_outcome_ce", "辅助交叉熵 · 短期胜负"],
      ["holdout_gain", "筛选前模拟增益"],
    ] as const;
    for (const [id, label] of fields) {
      if (!rows.some(r => r.roles.some(m => m[id] != null))) continue;
      list.push({
        id,
        label,
        dual: true,
        signed: id === "terminal_ev" || id === "holdout_gain",
        percent: id === "ece",
      });
    }
    ["前期", "中期", "后期"].forEach((stage, k) =>
      list.push({ id: "stage" + k, label: stage + "终局 MSE", dual: true }),
    );
  }
  list.push(
    {
      id: "rescue",
      label: hasRivalDecisions ? "出桃救敌率（实际 / 可救，双方）" : `${hero}出桃救敌率（实际 / 可救）`,
      dual: hasRivalDecisions,
      percent: true,
    },
    {
      id: "save_self",
      label: hasRivalDecisions ? "出桃自救率（双方）" : `${hero}出桃自救率`,
      dual: hasRivalDecisions,
      percent: true,
    },
  );
  if (rows.some(r => r.decisions?.rescue_one || r.rival_decisions?.rescue_one)) {
    list.push(
      { id: "rescue_one", label: "出桃救敌率 · 仅一张桃可用", dual: hasRivalDecisions, percent: true },
      { id: "rescue_many", label: "出桃救敌率 · 多张桃可用", dual: hasRivalDecisions, percent: true },
    );
  }
  if (rows.some((r) => r.mode === "hybrid" && r.roles.some((m) => m.replay_used != null))) {
    for (const [id, label] of [
      ["teacher_samples", "新采纳标签数"], ["replay_used", "旧标签复用次数"],
      ["distill_kl", "蒸馏目标 KL（含回放）"], ["distill_step_weight", "首次更新的蒸馏权重"],
    ] as const) {
      list.push({ id, label, dual: true });
    }
  }
  if (hasSearch) {
    list.push(
      { id: "q_spread", label: "平均 Q 极差（双方）", dual: true },
      { id: "search_tv", label: "搜索概率总变差（双方）", dual: true, percent: true },
      { id: "changed", label: "搜索首选改变率（双方）", dual: true, percent: true },
    );
  }
  if (isSunJian) {
    list.push(
      { id: "fire", label: `${hero}低血自火（≤7 血）`, percent: true },
      { id: "pay", label: `${hero}自火后支付`, percent: true },
    );
  }
  return list;
}

export function Trends({
  rows,
  evaluations,
  cfg,
  course,
}: {
  rows: Row[];
  evaluations?: Gate[];
  cfg?: Config;
  course?: Live["course"];
}) {
  const [selectedId, select] = useState<string>("rolling");
  const [trendWindow, setTrendWindow] = useState<number>(20);
  const [cursor, hover] = useState<number>();
  const [group, filter] = useState("");
  const [direction, setDirection] = useState<"both" | "forward" | "reverse">("both");
  const labelRoles = cfg?.hero_pool?.length || (cfg && cfg.hero === cfg.rival);
  const hero = labelRoles ? "角色一" : heroName(cfg?.hero);
  const rival = labelRoles ? "角色二" : rivalName(cfg?.rival);
  const isDuel = cfg?.rival != null;
  const maxWin = Math.max(120, rows.length);
  const metrics = buildMetrics(cfg, rows, trendWindow);
  const frozen = selectedId === frozenId;
  const activeMetric = frozen
    ? undefined
    : metrics.find((m) => m.id === selectedId) ?? metrics[0];
  const activeLabel = frozen ? "冻结评估胜率" : activeMetric!.label;
  const coefficient = activeMetric?.id === "entropy_coefficient";
  const guessing = activeMetric?.id.startsWith("belief_");
  const gates = frozen ? evaluations ?? rows.flatMap(r => r.evaluation ? [r.evaluation] : []) : [];
  const groups = new Map<string, Gate>();
  const groupCounts = new Map<string, number>();
  for (const g of gates) {
    const id = groupId(g);
    if (!groups.has(id)) groups.set(id, g);
    groupCounts.set(id, (groupCounts.get(id) ?? 0) + 1);
  }
  const scope = groups.has(group) ? group : "";
  const points = frozenTrend(scope ? gates.filter(g => groupId(g) === scope) : gates);
  const hasReverse = frozen && points.some(p => p.gate.reverse != null);
  const activeDir = hasReverse ? direction : "forward";
  const showForward = frozen ? activeDir !== "reverse" : true;
  const showReverse = frozen ? hasReverse && activeDir !== "forward" : !!activeMetric?.dual;
  const hasSecondary = !frozen && !!activeMetric?.dual;
  const bands: { hp: number; anchor: number; size: number }[] = [];
  for (const p of points) {
    if (!bands.length || p.boundary) bands.push({ hp: p.gate.hp, anchor: p.gate.anchor, size: 0 });
    bands[bands.length - 1].size++;
  }
  const values = frozen
    ? points.map(p => p.gate.win_rate)
    : rows.map((_, i) => pooledMetric(rows, i, trendWindow, activeMetric!.id, 0, cfg?.entropy_inner));
  const secondaryValues = frozen
    ? points.map(p => p.gate.reverse?.win_rate ?? null)
    : activeMetric?.dual
      ? rows.map((_, i) => pooledMetric(rows, i, trendWindow, activeMetric.id, 1, cfg?.entropy_inner))
      : [];
  const count = values.length;
  const version = (i: number) => frozen ? points[i].gate.candidate : rows[i].version;
  const valid = [
    ...(showForward ? values : []),
    ...(showReverse ? secondaryValues : []),
  ].filter((x): x is number => x != null);
  const percent = frozen || !!activeMetric?.percent;
  const signed = !frozen && !!activeMetric?.signed;
  const extent = signed ? guessing ? Math.max(.0001, ...valid.map(v => Math.abs(v) * 1.1))
    : Math.max(activeMetric?.id === "holdout_gain" ? .01 : 1, ...valid.map(Math.abs)) : 0;
  const lo = signed ? -extent : 0;
  const hi = signed ? extent : percent ? 1 : Math.max(0.0001, ...valid) * 1.1;
  const format = (v?: number | null) =>
    v == null ? "—" : percent ? pct(v) : guessing ? signedNum(v, 5) : coefficient ? fmt(v, 6) : num(v);
  const x = (i: number) => frozen ? 700 * (i + 0.5) / count
    : count === 1 ? 350 : Math.round((700 * i) / (count - 1));
  const y = (v: number) => 190 - (180 * (v - lo)) / (hi - lo);
  const pos = Math.min(cursor ?? count - 1, count - 1);
  const inspect = (e: React.PointerEvent<HTMLDivElement>) => {
    const b = e.currentTarget.getBoundingClientRect();
    const fraction = (e.clientX - b.left) / b.width;
    const i = frozen ? Math.floor(fraction * count) : Math.round(fraction * (count - 1));
    hover(Math.min(count - 1, Math.max(0, i)));
  };
  const point = points[pos];
  const rolling = !frozen && !!activeMetric?.rolling;
  const window = rolling ? recent(rows, pos, trendWindow) : null;
  const winSlice = !frozen && count > 0 ? rollingSlice(rows, pos, window?.rounds ?? trendWindow) : [];
  const isDecisionMetric = !frozen && decisionKeys.has(activeMetric!.id as keyof Row["decisions"]);
  const dKey = isDecisionMetric ? (activeMetric!.id as keyof Row["decisions"]) : null;
  const pair0 = dKey ? sumRole(winSlice, 0, dKey) : null;
  const pair1 = dKey && hasSecondary ? sumRole(winSlice, 1, dKey) : null;
  const rangeText = !frozen && count > 0
    ? trendWindow <= 1 || coefficient
      ? `第 ${rows[pos].version} 轮 · 单轮`
      : `第 ${winSlice[0].version}–${winSlice[winSlice.length - 1].version} 轮 · 近 ${winSlice.length} 轮统计`
    : "";
  const d = values.map((v, i) => {
    if (v == null) return "";
    const connect = frozen ? points[i].change != null
      : i > 0 && values[i - 1] != null && (!rolling || (rows[i - 1].hp === rows[i].hp &&
          rows[i - 1].mode === rows[i].mode && rows[i - 1].version + 1 === rows[i].version));
    return (connect ? "L" : "M") + x(i) + "," + y(v);
  }).join(" ");
  const dSecondary = secondaryValues.map((v, i) => {
    if (v == null) return "";
    const connect = frozen ? points[i].reverseChange != null
      : i > 0 && secondaryValues[i - 1] != null;
    return (connect ? "L" : "M") + x(i) + "," + y(v);
  }).join(" ");
  const baseline = course?.plan?.baseline;
  const showBaselines = frozen && course?.mode === "ppo" && !!baseline && points.length > 0 &&
    points.every(p => p.gate.anchor === course.anchor && p.gate.hp === course.hp);
  const switched = course?.plan?.switched;
  const switchIdx = frozen && switched != null
    ? points.findIndex((p, i) => i > 0 && !p.boundary &&
        points[i - 1].gate.candidate <= switched && p.gate.candidate > switched)
    : -1;
  const ticks = Array.from(
    new Set(
      [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(t * (count - 1))),
    ),
  );
  return (
    <div className="rl-stack rl-charts">
    <section className="rl-box rl-trend">
      <div className="rl-box-title">
        <h2>
          <ChartSpline size={20} />
          训练走势
        </h2>
        <div className="rl-trend-controls">
          {!frozen && !coefficient && (
            <WindowControl
              value={trendWindow}
              onChange={setTrendWindow}
              max={maxWin}
              presets={[1, 20, 50]}
              label="走势统计窗口"
            />
          )}
          <select
            aria-label="趋势指标"
            value={frozen ? frozenId : activeMetric!.id}
            onChange={(e) => { hover(undefined); select(e.target.value); }}
          >
            <option value={frozenId}>冻结评估胜率</option>
            {metrics.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
        </div>
      </div>
      {count > 0 ? (
        <>
          {frozen ? (
            <>
              <div className="rl-frozen-meta">
                <div className="rl-frozen-info">
                  {!isDuel && <span>{point.gate.hp} 血</span>}
                  <span>候选 #{point.gate.candidate}</span>
                  <span>锚点 #{point.gate.anchor}</span>
                  <span>第 {point.gate.completed_at} 轮完成</span>
                  {point.gate.record && <em className="rl-tag gold">正向纪录</em>}
                  {point.gate.reverse_record && <em className="rl-tag gold">反向纪录</em>}
                  {point.gate.promoted && <em className="rl-tag gold">升档</em>}
                  {point.gate.demoted && <em className="rl-tag loss">降档</em>}
                  {point.gate.reverse != null ? (
                    <em className="rl-tag">双向换座</em>
                  ) : isDuel && switched != null && point.gate.candidate > switched ? (
                    <em className="rl-tag">单向 · 蒸馏期</em>
                  ) : null}
                  {(!point.reliable || point.reverseReliable === false) && (
                    <em className="rl-tag loss">截断超限</em>
                  )}
                </div>
                <div className="rl-frozen-controls">
                  {hasReverse && (
                    <div className="rl-seg" role="group" aria-label="冻结评估方向">
                      {([
                        ["both", "双线"],
                        ["forward", "仅正向"],
                        ["reverse", "仅反向"],
                      ] as const).map(([v, label]) => (
                        <button
                          key={v}
                          type="button"
                          aria-pressed={activeDir === v}
                          onClick={() => setDirection(v)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  )}
                  <select
                    aria-label="冻结评估档位"
                    value={scope}
                    onChange={e => { hover(undefined); filter(e.target.value); }}
                  >
                    <option value="">
                      {isDuel ? "全部锚点" : "全部档位"} · {gates.length === 4096 ? "近 " : ""}{gates.length} 次
                    </option>
                    {Array.from(groups, ([id, g]) => (
                      <option key={id} value={id}>
                        {isDuel
                          ? `锚点 #${g.anchor} · ${groupCounts.get(id) ?? 0} 次`
                          : `${g.hp} 血 · ${rival} #${g.anchor} · ${groupCounts.get(id) ?? 0} 次`}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="rl-frozen-cards">
                <div className="rl-frozen-card forward">
                  <div className="rl-frozen-card-head">
                    正向 · {hero} #{point.gate.candidate} 对 冻结{rival} #{point.gate.anchor}
                  </div>
                  <div className="rl-frozen-card-val">
                    <b>{pct(point.gate.win_rate)}</b>
                    <DeltaLabel
                      delta={point.change}
                      reliable={point.reliable}
                      boundary={point.boundary}
                      first={pos === 0}
                    />
                  </div>
                  <small>{scoreDetail(point.gate)}</small>
                </div>
                {(isDuel || hasReverse) && (
                  <div className="rl-frozen-card reverse">
                    <div className="rl-frozen-card-head">
                      反向 · {rival} #{point.gate.candidate} 对 冻结{hero} #{point.gate.anchor}
                    </div>
                    {point.gate.reverse ? (
                      <>
                        <div className="rl-frozen-card-val">
                          <b>{pct(point.gate.reverse.win_rate)}</b>
                          <DeltaLabel
                            delta={point.reverseChange}
                            reliable={point.reverseReliable ?? false}
                            boundary={point.boundary}
                            first={pos === 0}
                          />
                        </div>
                        <small>{scoreDetail(point.gate.reverse)}</small>
                      </>
                    ) : (
                      <small className="rl-frozen-empty">本次仅评估正向，未记录反向结果</small>
                    )}
                  </div>
                )}
              </div>
              <div className="rl-frozen-legend">
                {showForward && (
                  <span>
                    <i className="solid forward" />
                    正向 · {hero}
                    {showBaselines && baseline?.[0] != null && `（基线 ${pct(baseline[0])}）`}
                  </span>
                )}
                {showReverse && (
                  <span>
                    <i className="dashed reverse" />
                    反向 · {rival}
                    {showBaselines && baseline?.[1] != null && `（基线 ${pct(baseline[1])}）`}
                  </span>
                )}
                {showBaselines && (
                  <span>
                    <i className="dotted" />
                    停滞判定基线（提高 2 个百分点刷新，当前停滞 {course?.plan?.stalled ?? 0} / {cfg?.plateau_evals ?? "—"} 次）
                  </span>
                )}
                {switchIdx > 0 && (
                  <span>
                    <i className="switch" />
                    切入稀疏蒸馏（#{switched} 后）
                  </span>
                )}
              </div>
              <div className="rl-gate-bands" aria-hidden="true">
                {bands.map((band, i) => (
                  <span key={i} style={{ flex: band.size }}>
                    <em>{isDuel ? `锚点 #${band.anchor}` : `${band.hp} 血`}</em>
                  </span>
                ))}
              </div>
            </>
          ) : hasSecondary ? (
            <div className="rl-dual-value">
              <div className="rl-dual-chips">
                <span className="rl-dual-chip c0">
                  <i className="rl-swatch forward" />
                  <em>{hero}</em>
                  <b>{format(values[pos])}</b>
                  {pair0 && <small>{fmt(pair0[0])} / {fmt(pair0[1])}</small>}
                </span>
                <span className="rl-dual-chip c1">
                  <i className="rl-swatch reverse" />
                  <em>{rival}</em>
                  <b>{format(secondaryValues[pos])}</b>
                  {pair1 && <small>{fmt(pair1[0])} / {fmt(pair1[1])}</small>}
                </span>
              </div>
              <span className="rl-dual-meta">
                {rangeText}{!isDuel && ` · 主档 ${rows[pos].hp} 血`} ·{" "}
                {date(rows[pos].time).slice(6)}
              </span>
            </div>
          ) : (
            <div className="rl-chart-value">
              <b>{format(values[pos])}</b>
              <span>
                {rangeText}{!isDuel && `　·　主档 ${rows[pos].hp} 血`}　·　
                {date(rows[pos].time).slice(6)}
                {window && <>　·　{window.rounds} 轮 {fmt(activeMetric!.id === "rolling_main" ? window.mainGames : window.games)} 局</>}
                {pair0 && <>　·　{fmt(pair0[0])} / {fmt(pair0[1])}</>}
              </span>
            </div>
          )}
          <div
            className="rl-plot"
            role="slider"
            aria-label={activeLabel + (frozen ? "，方向键逐次查看" : "，方向键逐轮查看")}
            aria-valuemin={version(0)}
            aria-valuemax={version(count - 1)}
            aria-valuenow={version(pos)}
            aria-valuetext={frozen
              ? `候选 ${version(pos)}，${isDuel ? "锚点 " + point.gate.anchor : point.gate.hp + " 血"}，正向 ${format(values[pos])}` +
                (point.gate.reverse ? `，反向 ${pct(point.gate.reverse.win_rate)}` : "")
              : hasSecondary
                ? `第 ${version(pos)} 轮，${hero} ${format(values[pos])}，${rival} ${format(secondaryValues[pos])}`
                : format(values[pos])}
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault();
                hover(
                  Math.min(
                    count - 1,
                    Math.max(0, pos + (e.key === "ArrowLeft" ? -1 : 1)),
                  ),
                );
              }
            }}
            onPointerLeave={e => { if (e.pointerType !== "touch") hover(undefined); }}
            onPointerDown={inspect}
            onPointerMove={inspect}
          >
            <svg
              viewBox="0 0 700 200"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <defs>
                <linearGradient id="rlFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#56d4b8" stopOpacity=".28" />
                  <stop offset="100%" stopColor="#56d4b8" stopOpacity=".01" />
                </linearGradient>
              </defs>
              {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                <line
                  key={t}
                  x1={0}
                  x2={700}
                  y1={y(lo + (hi - lo) * t)}
                  y2={y(lo + (hi - lo) * t)}
                  stroke={t === 0.5 ? "#475f58" : "#364742"}
                  strokeDasharray={t === 0.5 ? "4 4" : "3 5"}
                />
              ))}
              {showBaselines && showForward && baseline?.[0] != null && (
                <line
                  x1={0}
                  x2={700}
                  y1={y(baseline[0])}
                  y2={y(baseline[0])}
                  stroke="#77dcc1"
                  strokeOpacity={0.45}
                  strokeWidth={1.3}
                  strokeDasharray="2 4"
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {showBaselines && showReverse && baseline?.[1] != null && (
                <line
                  x1={0}
                  x2={700}
                  y1={y(baseline[1])}
                  y2={y(baseline[1])}
                  stroke="#f0b86b"
                  strokeOpacity={0.45}
                  strokeWidth={1.3}
                  strokeDasharray="2 4"
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {switchIdx > 0 && (
                <line
                  x1={x(switchIdx - 0.5)}
                  x2={x(switchIdx - 0.5)}
                  y1={10}
                  y2={190}
                  stroke="#8fb4f8"
                  strokeDasharray="4 3"
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {frozen ? points.map((p, i) => p.boundary && (
                <line key={i} x1={x(i - 0.5)} x2={x(i - 0.5)} y1={10} y2={190}
                  stroke={p.boundary === "down" ? "#eb8972" : p.boundary === "up" ? "#dab676" : "#aecdc0"}
                  strokeDasharray="4 4" />
              )) : !isDuel && rows.map(
                (r, i) =>
                  (r.evaluation?.promoted || r.evaluation?.demoted) && (
                    <line
                      key={i}
                      x1={x(i)}
                      x2={x(i)}
                      y1={10}
                      y2={190}
                      stroke={r.evaluation.demoted ? "#eb8972" : "#dab676"}
                      strokeDasharray="4 4"
                    />
                  ),
              )}
              {!frozen && !hasSecondary && count > 1 && valid.length === count && !signed && !d.includes(" M") && (
                <path d={d + " L700,190 L0,190 Z"} fill="url(#rlFill)" />
              )}
              {showForward && (
                <path
                  d={d}
                  fill="none"
                  stroke="#77dcc1"
                  strokeWidth={2.3}
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {showReverse && dSecondary && (
                <path
                  d={dSecondary}
                  fill="none"
                  stroke="#f0b86b"
                  strokeWidth={2.2}
                  strokeDasharray="6 3"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              )}
              <line
                x1={x(pos)}
                x2={x(pos)}
                y1={10}
                y2={190}
                stroke="#aecdc0"
                opacity=".55"
              />
            </svg>
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <span
                className="rl-y"
                key={t}
                style={{ top: y(lo + (hi - lo) * t) / 2 + "%" }}
              >
                {percent ? Math.round(t * 100) + "%" : num(lo + (hi - lo) * t)}
              </span>
            ))}
            {ticks.map((i) => (
              <span className="rl-x" key={i} style={{ left: x(i) / 7 + "%" }}>
                {version(i)}
              </span>
            ))}
            {showForward && values.map(
              (v, i) =>
                v != null &&
                (frozen || i === pos ||
                  count < 20 ||
                  (values[i - 1] == null && values[i + 1] == null)) && (
                  <i
                    key={"f" + i}
                    className={"rl-dot" + (i === pos ? " active" : "") +
                      (frozen && points[i].gate.record ? " record" : "") +
                      (frozen && !points[i].reliable ? " unreliable" : "")}
                    style={{ left: x(i) / 7 + "%", top: y(v) / 2 + "%" }}
                  />
                ),
            )}
            {showReverse && secondaryValues.map(
              (v, i) =>
                v != null &&
                (frozen || i === pos ||
                  count < 20 ||
                  (secondaryValues[i - 1] == null && secondaryValues[i + 1] == null)) && (
                  <i
                    key={"r" + i}
                    className={"rl-dot reverse" + (i === pos ? " active" : "") +
                      (frozen && points[i].gate.reverse_record ? " record" : "") +
                      (frozen && points[i].reverseReliable === false ? " unreliable" : "")}
                    style={{ left: x(i) / 7 + "%", top: y(v) / 2 + "%" }}
                  />
                ),
            )}
            {!valid.length && (
              <div className="rl-nodata">这段时间没有可统计的机会</div>
            )}
          </div>
          <small>{frozen
            ? isDuel
              ? "按候选冻结轮次逐次排列，跨页汇总。薄荷绿实线圆点为正向，琥珀金虚线菱形为反向；同锚点有效评估才连线，金圈为正向纪录，红圈为截断超限。"
              : "按候选冻结轮次逐次排列，跨页汇总。金色虚线升档，红色虚线降档，金圈为纪录，红圈为截断超限。同档同对手的有效评估才连线。"
            : coefficient ? "按每轮更新时的实际系数绘制，双方共用。计划训练时长的最后 40% 线性调整。"
            : guessing ? "ΔNLL = 公开先验 NLL − 模型 NLL，正值表示模型更准。按可推断项数加权，纵轴以零为中心。"
            : hasSecondary
              ? activeMetric!.id === "learner_wr"
                ? "按各自参与学习的对局统计。当前双方自博弈时，两方都计入各自的学习方战绩。"
                : `横轴为更新轮次 · ${trendWindow <= 1 ? "单轮" : `近 ${trendWindow} 轮窗口汇总（EV/ECE/比例按充分统计量与机会数池化）`} · 薄荷绿实线为${hero}，琥珀金虚线为${rival}。`
              : rolling
                ? isDuel
                  ? `本页最多 ${trendWindow} 轮，按总胜场 / 总局数计算（包含两种学习方向与历史对手）。`
                  : `本页同档最多 ${trendWindow} 轮，按总胜场 / 总局数计算。主档仅计该血量，混合含相邻档。`
                : isDuel
                  ? `横轴为更新轮次 · ${trendWindow <= 1 ? "单轮" : `近 ${trendWindow} 轮窗口汇总`} · 缺失值留空`
                  : `横轴为更新轮次 · ${trendWindow <= 1 ? "单轮" : `近 ${trendWindow} 轮窗口汇总`} · 金线升档，红线降档 · 缺失值留空`}</small>
        </>
      ) : (
        <p className="rl-empty">{frozen ? "等待首次冻结评估完成" : "首轮更新后显示趋势"}</p>
      )}
    </section>
    {cfg && <Diagnostics rows={rows.slice(-trendWindow)} cfg={cfg} hero={hero} rival={rival} />}
    </div>
  );
}

function Diagnostics({ rows, cfg, hero, rival }: { rows: Row[]; cfg: Config; hero: string; rival: string }) {
  const end = rows.length - 1;
  const groups = rows.some(r => r.roles.some(m => m.group_entropy != null));
  const belief = rows.some(r => r.roles.some(m => m.belief));
  if (!groups && !belief) return null;
  const pooled = (id: string, role: 0 | 1) => pooledMetric(rows, end, rows.length, id, role, cfg.entropy_inner);
  const roles = [0, 1] as const;
  const names = [hero, rival];
  return (
    <section className="rl-box rl-diagnostics">
      <div className="rl-box-title">
        <h2><ScanSearch size={19} />v4 训练诊断</h2>
        <small>走势窗口 · #{rows[0].version}–#{rows[end].version} · 共 {rows.length} 轮</small>
      </div>
      {groups && <>
        <div className="rl-diagnostic-title">
          <strong>PPO 探索与优势</strong>
          <small>第 {rows[end].version} 轮熵系数　{fmt(pooled("entropy_coefficient", 0), 6)}</small>
        </div>
        <div className="rl-diagnostic-grid">
          {roles.map(role => (
            <div key={role} className={role ? "c1" : "c0"}>
              <strong><i className={"rl-swatch " + (role ? "reverse" : "forward")} />{names[role]}</strong>
              <dl>
                {[
                  ["group_entropy", "组间熵"], ["inner_entropy", "组内条件熵"],
                  ["weighted_entropy", "加权熵"], ["adv_std", "标准化前优势 σ"],
                ].map(([id, label]) => (
                  <div key={id}><dt>{label}</dt><dd>{fmt(pooled(id, role), 4)}</dd></div>
                ))}
              </dl>
            </div>
          ))}
        </div>
        <small>加权熵 = 组间熵 + {pct(cfg.entropy_inner)} × 组内条件熵。每轮再乘当轮系数，用于 PPO 熵正则。</small>
      </>}
      {belief && <>
        <div className="rl-diagnostic-title">
          <strong>对手手牌推断</strong>
          <small>更新前首批样本 · ΔNLL 越大越好</small>
        </div>
        <div className="rl-diagnostic-grid">
          {roles.map(role => (
            <div key={role} className={role ? "c1" : "c0"}>
              <strong>
                <i className={"rl-swatch " + (role ? "reverse" : "forward")} />{names[role]}
                <small>{fmt(rows.reduce((a, r) => a + (r.roles[role]?.belief_samples ?? 0), 0))} 个决策</small>
              </strong>
              <table aria-label={names[role] + "手牌推断"}>
                <thead><tr><th>粒度</th><th>先验 NLL</th><th>模型 NLL</th><th>ΔNLL</th></tr></thead>
                <tbody>
                  {beliefGrains.map(([key, label]) => {
                    const result = beliefWindow(rows, role, key);
                    return <tr key={key} title={result ? `可推断项 ${fmt(result.n)} · 持有概率 Brier ${fmt(result.brier, 5)}` : "无可推断项"}>
                      <td>{label}</td><td>{fmt(result?.prior, 5)}</td><td>{fmt(result?.model, 5)}</td>
                      <td className={result && result.gain < 0 ? "negative" : ""}>{signedNum(result?.gain, 5)}</td>
                    </tr>;
                  })}
                </tbody>
              </table>
            </div>
          ))}
        </div>
        <small>ΔNLL 为先验减模型，按可推断项数加权。正值表示优于公开先验。持有概率校准误差见逐轮详情。</small>
      </>}
    </section>
  );
}

export function SideOverview({ rows, cfg }: { rows: Row[]; cfg: Config }) {
  const [window, change] = useState(20);
  const labelRoles = cfg.hero_pool?.length || cfg.hero === cfg.rival;
  const hero = labelRoles ? "角色一" : heroName(cfg.hero);
  const rival = labelRoles ? "角色二" : rivalName(cfg.rival);
  const isSunJian = cfg.hero === "sunjian";
  const maxWin = Math.max(120, rows.length);
  const selected = window ? rows.slice(-window) : rows;
  const summary = summarizeWindow(selected);
  const pfsp = selected.some(r => r.self_play);
  const pooled = (id: string, role: 0 | 1 = 0) =>
    pooledMetric(selected, selected.length - 1, selected.length, id, role, cfg.entropy_inner);
  const [l0, l1] = summary.byLearner;
  const [r0, r1] = summary.roles;
  const forecasts = [forecastWindow(selected, 0), forecastWindow(selected, 1)];
  const replay = selected.some(r => r.mode === "hybrid" || r.roles.some(m => m.aux_turn_ce != null)) &&
    (cfg.replay_rounds > 0 || selected.some(r => r.mode === "hybrid"))
    ? [supervisionWindow(selected, 0), supervisionWindow(selected, 1)] : [];
  const hybrid = replay.some(m => m?.hybrid);
  const hasRivalDecisions = selected.some((r) => r.rival_decisions != null);
  const rescueRoles: { role: 0 | 1; name: string; rescue: Pair; saveSelf: Pair }[] = [
    { role: 0, name: hero, rescue: sumRole(selected, 0, "rescue"), saveSelf: sumRole(selected, 0, "save_self") },
  ];
  if (hasRivalDecisions) {
    rescueRoles.push({
      role: 1,
      name: rival,
      rescue: sumRole(selected, 1, "rescue"),
      saveSelf: sumRole(selected, 1, "save_self"),
    });
  }
  const showClip = r0.policy_clip_fraction != null || r1.policy_clip_fraction != null;
  const edgeClass =
    summary.edge == null
      ? "flat"
      : summary.edge > 1.5
        ? "gain"
        : summary.edge < -1.5
          ? "loss"
          : "flat";
  const metricRows: { label: string; v0: string; v1: string }[] = [
    { label: "完整动作熵", v0: fmt(r0.entropy, 3), v1: fmt(r1.entropy, 3) },
    { label: "价值损失", v0: fmt(r0.value_loss, 4), v1: fmt(r1.value_loss, 4) },
    { label: cfg.algorithm === "search" ? "搜索目标 KL" : "PPO 近似 KL", v0: fmt(r0.kl, 5), v1: fmt(r1.kl, 5) },
    { label: "平均估值", v0: signedNum(r0.mean_value, 3), v1: signedNum(r1.mean_value, 3) },
  ];
  if (selected.some(r => r.roles.some(m => m.group_entropy != null))) {
    metricRows.splice(1, 0, {label: "PPO 加权熵", v0: fmt(pooled("weighted_entropy"), 4), v1: fmt(pooled("weighted_entropy", 1), 4)});
  }
  if (pfsp) {
    metricRows.unshift(
      { label: "当前自博弈胜率", v0: pct(pooled("current_wr")), v1: pct(pooled("current_wr", 1)) },
      { label: "对历史胜率", v0: pct(pooled("history_wr")), v1: pct(pooled("history_wr", 1)) },
      { label: "更新次数合计", v0: fmt(selected.reduce((a, r) => a + (r.roles[0]?.policy_steps ?? 0), 0)),
        v1: fmt(selected.reduce((a, r) => a + (r.roles[1]?.policy_steps ?? 0), 0)) },
    );
  }
  if (forecasts.some(Boolean)) {
    metricRows.push(
      { label: "终局 EV", v0: fmt(forecasts[0]?.ev, 3), v1: fmt(forecasts[1]?.ev, 3) },
      { label: "终局 MSE", v0: fmt(forecasts[0]?.mse, 4), v1: fmt(forecasts[1]?.mse, 4) },
      { label: "校准误差 ECE", v0: pct(forecasts[0]?.ece), v1: pct(forecasts[1]?.ece) },
    );
  }
  for (const [key, label] of [
    ["aux_turn_ce", "剩余回合"], ["aux_hand_ce", "己方手牌变化"],
    ["aux_response_ce", "对手响应"],
    ["aux_hp_ce", "双方体力变化"],
    ["aux_rival_hand_ce", "对手手牌变化"],
    ["aux_outcome_ce", "短期胜负"],
  ] as const) {
    if (r0[key] != null || r1[key] != null) {
      metricRows.push({ label: `${label} CE`, v0: fmt(r0[key], 3), v1: fmt(r1[key], 3) });
    }
  }
  if (showClip) {
    metricRows.push({
      label: "策略裁剪",
      v0: pct(r0.policy_clip_fraction),
      v1: pct(r1.policy_clip_fraction),
    });
  }
  for (const [id, label] of [["clip_fraction", "价值裁剪"], ["value_saturation", "估值饱和率"]] as const) {
    if (selected.some(r => r.roles.some(m => m[id] != null))) {
      metricRows.push({ label, v0: pct(pooled(id)), v1: pct(pooled(id, 1)) });
    }
  }
  if (summary.hasSearch) {
    metricRows.push(
      { label: "搜索首选改变", v0: pct(r0.changed), v1: pct(r1.changed) },
      { label: "平均 Q 极差", v0: fmt(r0.q_spread, 4), v1: fmt(r1.q_spread, 4) },
    );
  }
  return (
    <section className="rl-box rl-side">
      <div className="rl-box-title rl-side-head">
        <h2>
          <Swords size={18} />
          双边态势
        </h2>
        <WindowControl
          value={window}
          onChange={change}
          max={maxWin}
          presets={[1, 20, 50, 0]}
          allowAll
          label="态势统计窗口"
        />
      </div>
      <div className="rl-side-learners">
        <div className="rl-learner-row c0">
          <div className="rl-learner-head">
            <span>
              <i className="rl-swatch forward" />
              <strong>{hero} 学习</strong>
              <small>{pfsp ? "当前及历史对局" : `对旧快照${rival}`}</small>
            </span>
            <b>{pct(l0.heroRate)}</b>
          </div>
          <div className="rl-meter">
            <i style={{ width: l0.heroRate != null ? pct(l0.heroRate) : "0%" }} />
          </div>
          <small className="rl-learner-meta">
            {fmt(l0.wins)} 胜 / {fmt(l0.losses)} 负{l0.draws > 0 ? ` / ${fmt(l0.draws)} 平` : ""}（共 {fmt(l0.games)} 局）
          </small>
        </div>
        <div className="rl-learner-row c1">
          <div className="rl-learner-head">
            <span>
              <i className="rl-swatch reverse" />
              <strong>{rival} 学习</strong>
              <small>{pfsp ? "当前及历史对局" : `对旧快照${hero}`}</small>
            </span>
            <b>{pct(l1.rivalRate)}</b>
          </div>
          <div className="rl-meter">
            <i style={{ width: l1.rivalRate != null ? pct(l1.rivalRate) : "0%" }} />
          </div>
          <small className="rl-learner-meta">
            {fmt(l1.losses)} 胜 / {fmt(l1.wins)} 负{l1.draws > 0 ? ` / ${fmt(l1.draws)} 平` : ""}（共 {fmt(l1.games)} 局）
          </small>
        </div>
        <div className={"rl-edge-bar " + edgeClass}>
          <span>新旧快照压制差{pfsp && " · 仅历史局"}</span>
          <b>
            {summary.edge == null
              ? "—"
              : `${summary.edge > 0 ? "+" : summary.edge < 0 ? "−" : ""}${Math.abs(summary.edge).toFixed(1)} pp`}
          </b>
        </div>
      </div>
      <div className="rl-role-table" role="table" aria-label="双方网络指标均值">
        <div className="rl-role-head" role="row">
          <span role="columnheader">窗口统计</span>
          <span role="columnheader" className="c0">
            <i className="rl-swatch forward" />
            {hero}
          </span>
          <span role="columnheader" className="c1">
            <i className="rl-swatch reverse" />
            {rival}
          </span>
        </div>
        {metricRows.map((row) => (
          <div className="rl-role-row" role="row" key={row.label}>
            <span role="cell">{row.label}</span>
            <b role="cell" className="c0">{row.v0}</b>
            <b role="cell" className="c1">{row.v1}</b>
          </div>
        ))}
      </div>
      <div className="rl-rescue-box" aria-label="出桃救敌异常行为监测">
        <div className="rl-rescue-title">
          <strong>
            <HeartPulse size={15} />
            出桃救敌 · 行为监测
          </strong>
          <small>实际 / 可救机会</small>
        </div>
        <div className={"rl-rescue-grid" + (rescueRoles.length === 1 ? " single" : "")}>
          {rescueRoles.map(({ role, name, rescue, saveSelf }) => {
            const st = rescueStatus(rescue);
            return (
              <div key={role} className={`rl-rescue-card c${role} ${st.level}`}>
                <div className="rl-rescue-head">
                  <span>
                    <i className={"rl-swatch " + (role ? "reverse" : "forward")} />
                    {name}
                  </span>
                  <em className={`rl-rescue-badge ${st.level}`}>{st.label}</em>
                </div>
                <div className="rl-rescue-val">
                  <b>{pct(st.rate)}</b>
                  <small>{fmt(rescue[0])} / {fmt(rescue[1])}</small>
                </div>
                {(["rescue_one", "rescue_many"] as const).map(key => {
                  if (!selected.some(r => (role ? r.rival_decisions : r.decisions)?.[key])) return null;
                  const p = sumRole(selected, role, key);
                  return <small className="rl-rescue-sub" key={key}>
                    {key === "rescue_one" ? "单桃" : "多桃"} {ratio(p)}（{fmt(p[0])}/{fmt(p[1])}）
                  </small>;
                })}
                <small className="rl-rescue-sub">自救 {ratio(saveSelf)}（{fmt(saveSelf[0])}/{fmt(saveSelf[1])}）</small>
              </div>
            );
          })}
        </div>
      </div>
      {replay.some(Boolean) && (
        <details className="rl-forecast">
          <summary>{hybrid ? "监督回放 · 新标签与复用次数" : "辅助预测回放 · 最多 " + Math.min(cfg.replay_rounds, 4) + " 轮"}</summary>
          <div className="rl-forecast-pair">
            {replay.map((m, i) => m && <div key={i} className={i ? "gold" : ""}>
              <b>{i ? rival : hero} · {fmt(m.rounds)} 轮</b>
              {m.hybrid > 0 && <>
                <span>采纳 / 完整　{fmt(m.fresh)} / {fmt(m.complete)}</span>
                <span>复用 / 复核　{fmt(m.used)} / {fmt(m.drawn)}</span>
                <span>平均相隔 {fmt(m.age, 1)} 轮</span>
                <span>蒸馏覆盖 {pct(m.coverage)}</span>
              </>}
              <span>辅助回放 {fmt(m.aux)} 次</span>
              <span>GPU {fmt(m.gpu, 1)} 毫秒 / 轮</span>
            </div>)}
          </div>
          <small>{hybrid && "覆盖率按蒸馏阶段中有新标签或通过复核的旧标签的轮数计算。"}GPU 用时仅计额外监督的前向和反向计算。</small>
        </details>
      )}
      {forecasts.some(Boolean) && (
        <details className="rl-forecast">
          <summary>终局预测与校准 · 按有效决策汇总</summary>
          <div className="rl-forecast-pair">
            {forecasts.map((f, i) => f && <div key={i} className={i ? "gold" : ""}>
              <b>{i ? rival : hero} · {fmt(f.n)} 次</b>
              <span>EV {fmt(f.ev, 3)} · MSE {fmt(f.mse, 3)}</span>
              <span>校准误差 {pct(f.ece)}</span>
              <svg viewBox="0 0 126 124" role="img" aria-label={(i ? rival : hero) + "预测与实际得分校准图"}>
                <path d="M16 6V106H116 M16 56H116 M66 6V106" fill="none" stroke="currentColor" opacity=".2" />
                <path d="M16 106L116 6" stroke="currentColor" strokeDasharray="3 3" opacity=".65" />
                <g fill="currentColor" fontSize="8"><text x="7" y="109">0</text><text x="6" y="10">1</text><text x="112" y="117">1</text></g>
                {f.bins.map(({n,p,y}, k) => n > 0 && <circle key={k} cx={16+p*100} cy={106-y*100}
                  r={2+4*Math.sqrt(n/f.n)} fill="currentColor" opacity=".92">
                  <title>{`预测 ${pct(p)} · 实际 ${pct(y)} · ${n} 次`}</title>
                </circle>)}
              </svg>
            </div>)}
          </div>
          <small>横轴为预测得分，纵轴为实际得分，胜 1、平 0.5、负 0。点大小表示样本数，虚线下方表示高估。仅统计升级后具有终局预测记录的轮次。</small>
        </details>
      )}
      {isSunJian && (
        <div className="rl-sunjian-box single">
          {(() => {
            const firePair = sum(selected, "fire");
            const payPair = sum(selected, "pay");
            return (
              <div className="rl-incident compact fire">
                <div>
                  <strong>
                    <Flame size={14} />
                    火攻自己 · ≤ 7 血
                  </strong>
                  <b>{ratio(firePair)}</b>
                </div>
                <small>
                  {fmt(firePair[0])} / {fmt(firePair[1])}　·　支付 {fmt(payPair[0])} / {fmt(payPair[1])}
                </small>
              </div>
            );
          })()}
        </div>
      )}
      <small className="rl-side-foot">
        统计最近 {summary.rounds} 轮{selected.length > 0 ? `（#${selected[0].version}–#${selected[selected.length - 1].version}）` : ""}。救敌率 ≥ 5% 偏高、≥ 10% 异常偏高（样本 ≥ 20）。{pfsp && "当前自博弈双方各记一次学习战绩，总局数只计一次。"}压制差为出战方当前策略对历史对手的胜率，减去出战方历史策略对当前对手的胜率。
      </small>
    </section>
  );
}
