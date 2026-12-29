import React, { useId, useState } from "react";
import { Flag, Loader2 } from "lucide-react";
import { heroName, rivalName } from "../heroes";
import { cutoffRate, finite } from "./ppoMetrics";
import { fmt, pct, type Config, type Gate, type Live } from "./types";

function scoreTooltip(s?: Gate["forward"]) {
  if (!s) return undefined;
  return `${fmt(s.wins)}胜 / ${fmt(s.losses)}负（${fmt(s.games)}局 · 截断 ${fmt(s.cutoffs)}）`;
}

export function EvalPanel({
  live,
  cfg,
  evaluations,
}: {
  live: Live;
  cfg: Config;
  evaluations: Gate[];
}) {
  const [mode, setMode] = useState<"wr" | "split" | "elo">("wr");
  const [hoverIdx, setHoverIdx] = useState<number>();
  const gradId = useId().replaceAll(":", "");

  const c = live.course;
  const last = c?.last ?? evaluations.at(-1) ?? null;
  const advancing = !!c?.evaluating;
  const scheduled = live.status !== "completed" && live.status !== "failed";
  const currentRound = live.phase === "saving" || live.phase === "ready" ? live.version : live.version + 1;
  const due = c?.due ?? cfg.eval_every;
  const roundsLeft = Math.max(0, due - live.version);
  const asymmetric = cfg.hero !== cfg.rival || !!cfg.hero_pool?.length;
  const namedDuel = !cfg.hero_pool?.length && cfg.hero !== cfg.rival;
  const roleLabels: [string, string] = namedDuel
    ? [heroName(cfg.hero), rivalName(cfg.rival)]
    : ["执先角", "执反角"];
  const hasSplit =
    asymmetric &&
    evaluations.some((g) => finite(g.forward?.win_rate) || finite(g.reverse?.win_rate));
  const hasElo = evaluations.some((g) => finite(g.elo));
  const chartMode: "wr" | "split" | "elo" =
    mode === "elo" && hasElo ? "elo" : mode === "split" && hasSplit ? "split" : "wr";

  // Find delta vs previous eval on the same anchor & hp
  let prevSameAnchor: Gate | null = null;
  if (last && evaluations.length >= 2) {
    const idx = evaluations.findIndex((g) => g.candidate === last.candidate);
    const prev = idx > 0 ? evaluations[idx - 1] : evaluations.at(-2);
    if (prev && prev.anchor === last.anchor && prev.hp === last.hp && finite(prev.win_rate) && finite(last.win_rate)) {
      prevSameAnchor = prev;
    }
  }
  const wrDelta = prevSameAnchor ? (last!.win_rate! - prevSameAnchor.win_rate!) * 100 : null;
  const lastCutoff = last ? cutoffRate(last.games, last.cutoffs) : null;
  const cutoffBad = lastCutoff != null && lastCutoff > 0.05;
  const totalEvalGames = cfg.eval_pairs * 2;
  const streakTotal = cfg.anchor_streak ?? 0;
  const streakNow = c?.anchor_streak ?? 0;
  const showAnchorRule = live.train_schema === "sgs-ppo-pfsp-2" && streakTotal > 0;

  // Build inline mini chart if >= 2 evaluations
  const seriesValues = evaluations.map((g) => (chartMode === "elo" ? g.elo : g.win_rate));
  const fwdValues = evaluations.map((g) => g.forward?.win_rate);
  const revValues = evaluations.map((g) => g.reverse?.win_rate);
  const validValues =
    chartMode === "split"
      ? [...fwdValues, ...revValues].filter(finite)
      : seriesValues.filter(finite);
  const canChart = evaluations.length >= 2 && validValues.length >= 2;
  let bottom = 0;
  let top = 1;
  if (canChart) {
    if (chartMode === "wr" || chartMode === "split") {
      const min = Math.min(...validValues);
      const max = Math.max(...validValues);
      const pad = Math.max((max - min) * 0.22, 0.08);
      bottom = Math.max(0, Math.floor((min - pad) * 20) / 20);
      top = Math.min(1, Math.ceil((max + pad) * 20) / 20);
      if (top - bottom < 0.15) {
        bottom = Math.max(0, bottom - 0.08);
        top = Math.min(1, top + 0.08);
      }
    } else {
      const min = Math.min(...validValues, 1000);
      const max = Math.max(...validValues, 1000);
      const span = Math.max(max - min, 20);
      bottom = min - span * 0.18;
      top = max + span * 0.18;
    }
  }
  const xAt = (i: number) => (evaluations.length <= 1 ? 50 : (100 * i) / (evaluations.length - 1));
  const yAt = (v: number) => (100 * (top - v)) / Math.max(1e-9, top - bottom);
  const refValue = chartMode === "elo" ? 1000 : 0.5;
  const refInRange = canChart && refValue >= bottom && refValue <= top;

  const buildPaths = (vals: (number | null | undefined)[], breakOnAnchor: boolean) => {
    const segs: number[][] = [];
    if (!canChart) return segs;
    vals.forEach((v, i) => {
      if (!finite(v)) return;
      const prev = evaluations[i - 1];
      const anchorBreak =
        breakOnAnchor && prev && (prev.anchor !== evaluations[i].anchor || prev.hp !== evaluations[i].hp);
      if (!finite(vals[i - 1]) || anchorBreak) segs.push([]);
      segs.at(-1)!.push(i);
    });
    return segs;
  };
  const paths = chartMode === "split" ? [] : buildPaths(seriesValues, chartMode === "wr");
  const fwdPaths = chartMode === "split" ? buildPaths(fwdValues, true) : [];
  const revPaths = chartMode === "split" ? buildPaths(revValues, true) : [];
  const activeIdx =
    hoverIdx != null && hoverIdx >= 0 && hoverIdx < evaluations.length
      ? hoverIdx
      : evaluations.length - 1;
  const activeGate = evaluations[activeIdx];
  const activeVal = seriesValues[activeIdx];
  const accentVar = chartMode === "elo" ? "var(--gold)" : "var(--mint)";

  const aim = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!canChart) return;
    const box = e.currentTarget.getBoundingClientRect();
    const t = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
    setHoverIdx(Math.round((evaluations.length - 1) * t));
  };

  return (
    <section className="rl-box ppo-eval-panel">
      <div className="ppo-panel-head">
        <h2>
          <Flag size={16} />
          <span>冻结评测</span>
        </h2>
        <span className="ppo-pill mono">基准锚点 #{c?.anchor ?? 0}</span>
      </div>

      {last ? (
        <div className="ppo-eval-hero">
          <div className="ppo-eval-primary">
            <strong className="mono">{pct(last.win_rate)}</strong>
            {wrDelta != null && (
              <span className={`ppo-delta mono ${wrDelta > 0.05 ? "up" : wrDelta < -0.05 ? "down" : ""}`}>
                {wrDelta >= 0 ? "+" : ""}
                {wrDelta.toFixed(1)}%
              </span>
            )}
            {finite(last.elo) && (
              <span className="ppo-elo-chip mono">Elo {fmt(last.elo, 1)}</span>
            )}
          </div>
          <div className="ppo-eval-meta">
            <span className="mono">
              #{last.candidate} 对 #{last.anchor}
            </span>
            <span className="dot">·</span>
            <span className="mono">
              {fmt(last.wins)}胜 / {fmt(last.losses)}负 / {fmt(last.draws)}平
            </span>
            <span className="dot">·</span>
            <span className={`mono ${cutoffBad ? "bad" : ""}`}>
              截断 {lastCutoff != null ? pct(lastCutoff) : fmt(last.cutoffs)}
            </span>
            {finite(last.mean_turns) && (
              <>
                <span className="dot">·</span>
                <span className="mono">{fmt(last.mean_turns, 1)} 回合</span>
              </>
            )}
          </div>
          {asymmetric && (last.forward || last.reverse) && (
            <div className="ppo-eval-split">
              {last.forward && (
                <span title={scoreTooltip(last.forward)}>
                  <em className="ppo-eval-name">
                    <i className="ppo-eval-dot" style={{ background: "var(--mint)" }} />
                    {roleLabels[0]}
                  </em>
                  <b className="mono">{pct(last.forward.win_rate)}</b>
                </span>
              )}
              {last.reverse && (
                <span title={scoreTooltip(last.reverse)}>
                  <em className="ppo-eval-name">
                    <i className="ppo-eval-dot" style={{ background: "var(--gold)" }} />
                    {roleLabels[1]}
                  </em>
                  <b className="mono">{pct(last.reverse.win_rate)}</b>
                </span>
              )}
            </div>
          )}
          {showAnchorRule && (
            <div className="ppo-anchor-bar">
              {last.next_anchor != null ? (
                <span className="ppo-pill gold mono">已切换锚点 → #{last.next_anchor}</span>
              ) : (
                <>
                  <div className="ppo-anchor-ticks" aria-hidden="true">
                    {Array.from({ length: streakTotal }, (_, i) => (
                      <i key={i} className={i < streakNow ? "on" : ""} />
                    ))}
                  </div>
                  <small>
                    换锚 ≥{pct(cfg.anchor_threshold)} · 连续{" "}
                    <b className="mono">
                      {streakNow}/{streakTotal}
                    </b>
                  </small>
                </>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="ppo-eval-empty">
          {advancing ? (
            <>
              <div className="ppo-eval-pending-title">
                <Loader2 size={16} className="rl-spin" />
                <strong>首次评测进行中</strong>
              </div>
              <progress
                aria-label="冻结评测进度"
                max={totalEvalGames}
                value={c?.done ?? 0}
              />
              <small className="mono">
                {fmt(c?.done ?? 0)} / {fmt(totalEvalGames)} 局 · 第 {currentRound} 轮
              </small>
            </>
          ) : (
            <>
              <strong>{scheduled ? `第 ${due} 轮首次评测` : "暂无评测记录"}</strong>
              <small>
                {scheduled
                  ? `距首次评测还有 ${fmt(roundsLeft)} 轮 · ${cfg.eval_pairs} 组换座 (${fmt(totalEvalGames)} 局)`
                  : `每次 ${cfg.eval_pairs} 组换座 · 共 ${fmt(totalEvalGames)} 局`}
              </small>
            </>
          )}
        </div>
      )}

      {canChart && (
        <div className="ppo-eval-chart-box">
          <div className="ppo-eval-chart-head">
            <div className="ppo-mini-readout mono">
              {chartMode === "split" && activeGate ? (
                <>
                  <span className="ppo-eval-pair">
                    <i className="ppo-eval-dot" style={{ background: "var(--mint)" }} />
                    {roleLabels[0]} <b style={{ color: "var(--mint)" }}>{pct(activeGate.forward?.win_rate)}</b>
                  </span>
                  <span className="ppo-eval-pair">
                    <i className="ppo-eval-dot" style={{ background: "var(--gold)" }} />
                    {roleLabels[1]} <b style={{ color: "var(--gold)" }}>{pct(activeGate.reverse?.win_rate)}</b>
                  </span>
                  <span>
                    #{activeGate.candidate} 对 #{activeGate.anchor}
                  </span>
                </>
              ) : (
                <>
                  <b style={{ color: accentVar }}>
                    {finite(activeVal)
                      ? chartMode === "elo"
                        ? fmt(activeVal, 1)
                        : pct(activeVal)
                      : "—"}
                  </b>
                  {activeGate && (
                    <span>
                      #{activeGate.candidate} 对 #{activeGate.anchor}
                    </span>
                  )}
                  {chartMode === "wr" && hasSplit && activeGate && (
                    <span className="ppo-eval-split-sub">
                      {roleLabels[0]} {pct(activeGate.forward?.win_rate)} · {roleLabels[1]}{" "}
                      {pct(activeGate.reverse?.win_rate)}
                    </span>
                  )}
                </>
              )}
            </div>
            <div className="ppo-choices compact" role="group" aria-label="评测曲线指标">
              <button
                type="button"
                aria-pressed={chartMode === "wr"}
                onClick={() => {
                  setMode("wr");
                  setHoverIdx(undefined);
                }}
              >
                {hasSplit ? "总胜率" : "胜率"}
              </button>
              {hasSplit && (
                <button
                  type="button"
                  aria-pressed={chartMode === "split"}
                  onClick={() => {
                    setMode("split");
                    setHoverIdx(undefined);
                  }}
                >
                  {namedDuel ? "分将" : "分角"}
                </button>
              )}
              {hasElo && (
                <button
                  type="button"
                  aria-pressed={chartMode === "elo"}
                  onClick={() => {
                    setMode("elo");
                    setHoverIdx(undefined);
                  }}
                >
                  Elo
                </button>
              )}
            </div>
          </div>
          <div
            className="ppo-eval-plot"
            onPointerMove={aim}
            onPointerDown={aim}
            onPointerLeave={(e) => {
              if (e.pointerType !== "touch") setHoverIdx(undefined);
            }}
          >
            <span className="ppo-eval-ylabel top mono">
              {chartMode === "elo" ? fmt(top, 0) : pct(top)}
            </span>
            <span className="ppo-eval-ylabel bot mono">
              {chartMode === "elo" ? fmt(bottom, 0) : pct(bottom)}
            </span>
            {refInRange && (
              <div className="ppo-eval-ref" style={{ top: yAt(refValue) + "%" }}>
                <span className="mono">{chartMode === "elo" ? "1000" : "50%"}</span>
              </div>
            )}
            <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <defs>
                <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor={accentVar} stopOpacity="0.24" />
                  <stop offset="1" stopColor={accentVar} stopOpacity="0.01" />
                </linearGradient>
              </defs>
              {(chartMode === "wr" || chartMode === "split") &&
                evaluations.map((g, i) =>
                  i > 0 && g.anchor !== evaluations[i - 1].anchor ? (
                    <line
                      key={`sw-${g.candidate}`}
                      x1={xAt(i)}
                      x2={xAt(i)}
                      y1="0"
                      y2="100"
                      stroke="var(--gold)"
                      strokeOpacity="0.45"
                      strokeDasharray="3 3"
                      vectorEffect="non-scaling-stroke"
                    />
                  ) : null,
                )}
              {revPaths.map((list) => {
                if (!list.length) return null;
                const d = list
                  .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(revValues[i]!))
                  .join(" ");
                return (
                  <path
                    key={`rev-${list[0]}`}
                    d={d}
                    fill="none"
                    stroke="var(--gold)"
                    strokeWidth="2"
                    vectorEffect="non-scaling-stroke"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                );
              })}
              {fwdPaths.map((list) => {
                if (!list.length) return null;
                const d = list
                  .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(fwdValues[i]!))
                  .join(" ");
                return (
                  <path
                    key={`fwd-${list[0]}`}
                    d={d}
                    fill="none"
                    stroke="var(--mint)"
                    strokeWidth="2"
                    vectorEffect="non-scaling-stroke"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                );
              })}
              {paths.map((list) => {
                if (!list.length) return null;
                const d = list
                  .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(seriesValues[i]!))
                  .join(" ");
                return (
                  <g key={list[0]}>
                    {list.length > 1 && (
                      <path
                        d={`${d} L${xAt(list.at(-1)!)},100 L${xAt(list[0])},100 Z`}
                        fill={`url(#${gradId})`}
                      />
                    )}
                    <path
                      d={d}
                      fill="none"
                      stroke={accentVar}
                      strokeWidth="2"
                      vectorEffect="non-scaling-stroke"
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  </g>
                );
              })}
            </svg>
            {chartMode === "split" ? (
              <>
                {fwdValues.map((v, i) =>
                  finite(v) ? (
                    <i
                      key={`f-${evaluations[i].candidate}`}
                      className={i === activeIdx ? "active" : ""}
                      style={{
                        left: xAt(i) + "%",
                        top: yAt(v) + "%",
                        background: i === activeIdx ? "var(--surface-1)" : "var(--mint)",
                        borderColor: "var(--mint)",
                      }}
                    />
                  ) : null,
                )}
                {revValues.map((v, i) =>
                  finite(v) ? (
                    <i
                      key={`r-${evaluations[i].candidate}`}
                      className={i === activeIdx ? "active" : ""}
                      style={{
                        left: xAt(i) + "%",
                        top: yAt(v) + "%",
                        background: i === activeIdx ? "var(--surface-1)" : "var(--gold)",
                        borderColor: "var(--gold)",
                      }}
                    />
                  ) : null,
                )}
              </>
            ) : (
              seriesValues.map((v, i) =>
                finite(v) ? (
                  <i
                    key={evaluations[i].candidate}
                    className={i === activeIdx ? "active" : ""}
                    style={{
                      left: xAt(i) + "%",
                      top: yAt(v) + "%",
                      background: i === activeIdx ? "var(--surface-1)" : accentVar,
                      borderColor: accentVar,
                    }}
                  />
                ) : null,
              )
            )}
          </div>
          <div className="ppo-eval-xaxis mono">
            <span>#{evaluations[0].candidate}</span>
            <span>共 {evaluations.length} 次评测</span>
            <span>#{evaluations.at(-1)!.candidate}</span>
          </div>
        </div>
      )}

      <div className="ppo-eval-foot">
        {advancing ? (
          <span className="ppo-live-eval">
            <Loader2 size={13} className="rl-spin" />
            正在评测 {fmt(c?.done ?? 0)} / {fmt(totalEvalGames)} 局
          </span>
        ) : (
          <span>
            {last && scheduled
              ? `下次第 #${due} 轮（还剩 ${fmt(roundsLeft)} 轮）`
              : `${cfg.eval_pairs} 组换座 · 共 ${fmt(totalEvalGames)} 局`}
          </span>
        )}
        <span className="mono">{evaluations.length ? `${evaluations.length} 条记录` : `每 ${cfg.eval_every} 轮`}</span>
      </div>
    </section>
  );
}
