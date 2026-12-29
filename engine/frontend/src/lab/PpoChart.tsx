import React, { useId, useMemo, useState } from "react";
import { ChartSpline, Loader2 } from "lucide-react";
import {
  availableSeries,
  computeRollingSeries,
  finite,
  seriesCategories,
  type SeriesCategory,
  type SeriesColor,
} from "./ppoMetrics";
import { fmt, pct, type Gate, type Row } from "./types";

const colorToken: Record<SeriesColor, string> = {
  mint: "var(--mint)",
  gold: "var(--gold)",
  sky: "var(--sky)",
  violet: "var(--violet)",
  coral: "var(--coral)",
};

const MA_PRESETS = [1, 5, 10, 20, 50] as const;
const SPAN_PRESETS = [
  { value: 50, label: "近 50 轮" },
  { value: 120, label: "近 120 轮" },
  { value: 300, label: "近 300 轮" },
  { value: 0, label: "全部" },
] as const;

export function PpoChart({
  rows,
  isAsymmetric = false,
  roleNames = null,
  evaluations = [],
  hasMore = false,
  loadingMore = false,
  onLoadSpan,
}: {
  rows: Row[];
  isAsymmetric?: boolean;
  roleNames?: readonly [string, string] | null;
  evaluations?: Gate[];
  hasMore?: boolean;
  loadingMore?: boolean;
  onLoadSpan?: (targetRounds: number) => void;
}) {
  const [category, setCategory] = useState<SeriesCategory>("game");
  const [metricId, setMetricId] = useState("pfsp_wr");
  const [maWindow, setMaWindow] = useState(10);
  const [span, setSpan] = useState(120);
  const [showRaw, setShowRaw] = useState(true);
  const [autoScalePct, setAutoScalePct] = useState(true);
  const [point, inspect] = useState<number>();
  const gradId = useId().replaceAll(":", "");

  const choices = useMemo(
    () => availableSeries(rows, { isAsymmetric, roleNames }),
    [rows, isAsymmetric, roleNames],
  );
  const visibleCategories = useMemo(
    () => seriesCategories.filter((cat) => choices.some((c) => c.category === cat.id)),
    [choices],
  );
  const activeCat = visibleCategories.some((c) => c.id === category)
    ? category
    : visibleCategories[0]?.id ?? "game";
  const catMetrics = choices.filter((c) => c.category === activeCat);
  const metric =
    catMetrics.find((c) => c.id === metricId) ??
    choices.find((c) => c.id === metricId) ??
    catMetrics[0] ??
    choices[0];

  // CRITICAL: Compute rolling MA on the FULL loaded rows BEFORE slicing to the display span,
  // so the left edge of the chart uses real historical rounds instead of cold-starting.
  const computed = useMemo(() => {
    if (!metric) return null;
    return computeRollingSeries(rows, metric, maWindow);
  }, [rows, metric, maWindow]);

  if (!metric || !computed || !rows.length) return null;

  const hasSecondary = !!(metric.readSecondary && metric.readWindowSecondary);
  const startIdx = span > 0 ? Math.max(0, rows.length - span) : 0;
  const viewRows = rows.slice(startIdx);
  const rawValues = computed.raw.slice(startIdx);
  const smoothValues = computed.smooth.slice(startIdx);
  const rawValues2 = hasSecondary ? computed.secondaryRaw.slice(startIdx) : [];
  const smoothValues2 = hasSecondary ? computed.secondarySmooth.slice(startIdx) : [];
  const slices = computed.slices.slice(startIdx);

  const percent = metric.unit === "%";
  const stroke = colorToken[metric.color];
  const stroke2 = colorToken[metric.secondaryColor ?? "gold"];
  const format = (v?: number | null) =>
    !finite(v) ? "—" : percent ? pct(v) : fmt(v, metric.digits ?? 4);

  const plotValues = (
    maWindow > 1 && showRaw
      ? [...smoothValues, ...rawValues, ...smoothValues2, ...rawValues2]
      : [...smoothValues, ...smoothValues2]
  ).filter(finite);
  const smoothFinite = smoothValues.filter(finite);
  const smoothFinite2 = smoothValues2.filter(finite);

  if (!plotValues.length) {
    return (
      <section className="rl-box ppo-chart">
        <div className="ppo-panel-head">
          <h2>
            <ChartSpline size={16} />
            <span>训练走势</span>
          </h2>
        </div>
        <div className="ppo-chart-empty">当前窗口暂无该指标数据</div>
      </section>
    );
  }

  const dataMin = Math.min(...plotValues);
  const dataMax = Math.max(...plotValues);
  const rawSpan = Math.max(
    dataMax - dataMin,
    Math.abs(dataMax) * 0.06,
    10 ** -(metric.digits ?? 4) * 3,
  );
  let bottom: number;
  let top: number;
  if (percent && !autoScalePct) {
    bottom = 0;
    top = 1;
  } else if (percent) {
    const pad = Math.max(rawSpan * 0.22, 0.03);
    bottom = Math.max(0, Math.floor((dataMin - pad) * 20) / 20);
    top = Math.min(1, Math.ceil((dataMax + pad) * 20) / 20);
    if (top - bottom < 0.08) {
      bottom = Math.max(0, bottom - 0.04);
      top = Math.min(1, top + 0.04);
    }
  } else {
    bottom = dataMin >= 0 && dataMin < rawSpan * 0.8 ? 0 : dataMin - rawSpan * 0.16;
    top = Math.max(dataMax + rawSpan * 0.16, bottom + rawSpan);
  }

  const xAt = (i: number) => (viewRows.length === 1 ? 50 : (100 * i) / (viewRows.length - 1));
  const yAt = (v: number) => (100 * (top - v)) / Math.max(1e-12, top - bottom);

  const selected = point == null ? -1 : viewRows.findIndex((r) => r.version === point);
  const lastValid = (() => {
    for (let i = smoothValues.length - 1; i >= 0; i--) {
      if (finite(smoothValues[i]) || (hasSecondary && finite(smoothValues2[i]))) return i;
    }
    return viewRows.length - 1;
  })();
  const index = selected >= 0 ? selected : lastValid;
  const activeRow = viewRows[index];
  const activeSmooth = smoothValues[index];
  const activeRaw = rawValues[index];
  const activeSmooth2 = hasSecondary ? smoothValues2[index] : null;
  const activeRaw2 = hasSecondary ? rawValues2[index] : null;
  const activeSlice = slices[index] ?? [activeRow];
  const sliceDetail = metric.detail?.(activeSlice);
  const sliceDetail2 = hasSecondary ? metric.secondaryDetail?.(activeSlice) : null;

  // Delta across the displayed span (first valid MA to last valid MA)
  const firstValidSmooth = smoothValues.find(finite);
  const lastValidSmooth = smoothFinite.at(-1);
  const spanDelta =
    smoothFinite.length >= 2 && finite(firstValidSmooth) && finite(lastValidSmooth)
      ? lastValidSmooth - firstValidSmooth
      : null;
  const firstValidSmooth2 = smoothValues2.find(finite);
  const lastValidSmooth2 = smoothFinite2.at(-1);
  const spanDelta2 =
    hasSecondary &&
    smoothFinite2.length >= 2 &&
    finite(firstValidSmooth2) &&
    finite(lastValidSmooth2)
      ? lastValidSmooth2 - firstValidSmooth2
      : null;
  const fmtDelta = (d: number) =>
    `${d >= 0 ? "+" : ""}${percent ? (d * 100).toFixed(1) + "%" : fmt(d, metric.digits ?? 4)}`;

  const buildPaths = (vals: (number | null)[]) => {
    const segs: number[][] = [];
    vals.forEach((v, i) => {
      if (!finite(v)) return;
      if (
        !finite(vals[i - 1]) ||
        viewRows[i - 1].hp !== viewRows[i].hp ||
        viewRows[i].version !== viewRows[i - 1].version + 1
      ) {
        segs.push([]);
      }
      segs.at(-1)!.push(i);
    });
    return segs;
  };

  const smoothPaths = buildPaths(smoothValues);
  const rawPaths = maWindow > 1 && showRaw ? buildPaths(rawValues) : [];
  const smoothPaths2 = hasSecondary ? buildPaths(smoothValues2) : [];
  const rawPaths2 = hasSecondary && maWindow > 1 && showRaw ? buildPaths(rawValues2) : [];

  const refVal = metric.referenceLine;
  const refInRange = finite(refVal) && refVal >= bottom && refVal <= top;

  const anchorSwitchSet = new Set(
    evaluations.filter((g) => g.next_anchor != null).map((g) => g.candidate),
  );
  const ticks = Array.from(
    { length: Math.min(5, viewRows.length) },
    (_, i) => Math.round((i * (viewRows.length - 1)) / Math.max(1, Math.min(4, viewRows.length - 1))),
  );

  const aim = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const t = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
    inspect(viewRows[Math.round((viewRows.length - 1) * t)].version);
  };

  const ariaValueText = hasSecondary
    ? `第 ${activeRow.version} 轮，${metric.primaryLabel ?? ""} ${finite(activeSmooth) ? format(activeSmooth) : "无样本"}，${metric.secondaryLabel ?? ""} ${finite(activeSmooth2) ? format(activeSmooth2) : "无样本"}`
    : `第 ${activeRow.version} 轮，${finite(activeSmooth) ? format(activeSmooth) : "无样本"}`;

  return (
    <section className="rl-box ppo-chart">
      <div className="ppo-panel-head">
        <h2>
          <ChartSpline size={16} />
          <span>训练走势</span>
          {viewRows.length > 1 && (
            <em className="mono">
              #{viewRows[0].version}–#{viewRows.at(-1)!.version}
            </em>
          )}
        </h2>
        <div className="ppo-chart-tabs" role="tablist" aria-label="指标分类">
          {visibleCategories.map((cat) => (
            <button
              key={cat.id}
              type="button"
              role="tab"
              aria-selected={activeCat === cat.id}
              onClick={() => {
                setCategory(cat.id);
                const first = choices.find((c) => c.category === cat.id);
                if (first) setMetricId(first.id);
                inspect(undefined);
              }}
            >
              {cat.label}
            </button>
          ))}
        </div>
      </div>

      <div className="ppo-metric-row">
        <div className="ppo-metric-chips" role="group" aria-label="指标选择">
          {catMetrics.map((c) => (
            <button
              key={c.id}
              type="button"
              aria-pressed={metric.id === c.id}
              onClick={() => {
                setMetricId(c.id);
                inspect(undefined);
              }}
            >
              <i style={{ background: colorToken[c.color] }} />
              {c.shortLabel}
            </button>
          ))}
        </div>
      </div>

      <div className="ppo-chart-toolbar">
        <div className="ppo-toolbar-group">
          <span className="ppo-toolbar-label">平滑窗口</span>
          <div className="ppo-choices compact" role="group" aria-label="滑动平均窗口">
            {MA_PRESETS.map((w) => (
              <button
                key={w}
                type="button"
                aria-pressed={maWindow === w}
                onClick={() => setMaWindow(w)}
              >
                {w === 1 ? "原始" : `近${w}轮`}
              </button>
            ))}
          </div>
          <label className="ppo-ma-custom" title="自定义滑动平均轮数（1–200）">
            <input
              type="number"
              min={1}
              max={200}
              value={maWindow}
              aria-label="自定义平均轮数"
              onChange={(e) => {
                const n = Math.max(1, Math.min(200, Math.floor(Number(e.target.value) || 1)));
                setMaWindow(n);
              }}
            />
            <span>轮</span>
          </label>
        </div>

        <div className="ppo-toolbar-group">
          <span className="ppo-toolbar-label">显示范围</span>
          <div className="ppo-choices compact" role="group" aria-label="曲线显示范围">
            {SPAN_PRESETS.map((p) => (
              <button
                key={p.value}
                type="button"
                aria-pressed={span === p.value}
                onClick={() => {
                  setSpan(p.value);
                  inspect(undefined);
                  if (hasMore && onLoadSpan && (p.value === 0 || rows.length < p.value)) {
                    onLoadSpan(p.value === 0 ? 1200 : p.value);
                  }
                }}
              >
                {p.label}
              </button>
            ))}
          </div>
          {loadingMore && <Loader2 size={13} className="rl-spin ppo-loading-icon" />}
        </div>

        <div className="ppo-toolbar-toggles">
          {maWindow > 1 && (
            <button
              type="button"
              className={`ppo-toggle ${showRaw ? "on" : ""}`}
              aria-pressed={showRaw}
              onClick={() => setShowRaw((v) => !v)}
            >
              叠原始
            </button>
          )}
          {percent && (
            <button
              type="button"
              className={`ppo-toggle ${autoScalePct ? "on" : ""}`}
              aria-pressed={autoScalePct}
              onClick={() => setAutoScalePct((v) => !v)}
            >
              {autoScalePct ? "自动缩放" : "0–100%"}
            </button>
          )}
        </div>
      </div>

      {hasSecondary ? (
        <div className="ppo-readout ppo-readout-dual" aria-live="off">
          <div className="ppo-dual-items">
            <div className="ppo-dual-item">
              <span className="ppo-legend-label">
                <i className="ppo-legend-dot" style={{ background: stroke }} />
                {metric.primaryLabel}
              </span>
              <b className="mono" style={{ color: stroke }}>
                {finite(activeSmooth) ? format(activeSmooth) : "无样本"}
              </b>
              {spanDelta != null && (
                <span
                  className={`ppo-delta mono ${spanDelta > 0 ? "up" : spanDelta < 0 ? "down" : ""}`}
                  title="当前显示区间首尾变化"
                >
                  {fmtDelta(spanDelta)}
                </span>
              )}
              {sliceDetail && <span className="mono ppo-subchip">{sliceDetail}</span>}
              {maWindow > 1 && finite(activeRaw) && (
                <span className="mono ppo-raw-chip">单轮 {format(activeRaw)}</span>
              )}
            </div>
            <div className="ppo-dual-item">
              <span className="ppo-legend-label">
                <i className="ppo-legend-dot" style={{ background: stroke2 }} />
                {metric.secondaryLabel}
              </span>
              <b className="mono" style={{ color: stroke2 }}>
                {finite(activeSmooth2) ? format(activeSmooth2) : "无样本"}
              </b>
              {spanDelta2 != null && (
                <span
                  className={`ppo-delta mono ${spanDelta2 > 0 ? "up" : spanDelta2 < 0 ? "down" : ""}`}
                  title="当前显示区间首尾变化"
                >
                  {fmtDelta(spanDelta2)}
                </span>
              )}
              {sliceDetail2 && <span className="mono ppo-subchip">{sliceDetail2}</span>}
              {maWindow > 1 && finite(activeRaw2) && (
                <span className="mono ppo-raw-chip">单轮 {format(activeRaw2)}</span>
              )}
            </div>
          </div>
          <div className="ppo-readout-meta">
            <span className="mono">
              {activeSlice.length > 1
                ? `近 ${activeSlice.length} 轮加权均值 (#${activeSlice[0].version}–#${activeRow.version})`
                : `第 #${activeRow.version} 轮`}
            </span>
          </div>
        </div>
      ) : (
        <div className="ppo-readout" aria-live="off">
          <div className="ppo-readout-main">
            <b className="mono" style={{ color: stroke }}>
              {finite(activeSmooth) ? format(activeSmooth) : "无样本"}
            </b>
            {finite(activeSmooth) && !percent && metric.unit && (
              <small className="mono">{metric.unit}</small>
            )}
            {spanDelta != null && (
              <span
                className={`ppo-delta mono ${spanDelta > 0 ? "up" : spanDelta < 0 ? "down" : ""}`}
                title="当前显示区间首尾变化"
              >
                {fmtDelta(spanDelta)}
              </span>
            )}
          </div>
          <div className="ppo-readout-meta">
            <span className="mono">
              {activeSlice.length > 1
                ? `近 ${activeSlice.length} 轮加权均值 (#${activeSlice[0].version}–#${activeRow.version})`
                : `第 #${activeRow.version} 轮`}
            </span>
            {sliceDetail && <span className="mono ppo-subchip">{sliceDetail}</span>}
            {maWindow > 1 && finite(activeRaw) && (
              <span className="mono ppo-raw-chip">
                单轮 #{activeRow.version}: {format(activeRaw)}
              </span>
            )}
          </div>
        </div>
      )}

      <div
        className="ppo-plot"
        role="slider"
        tabIndex={0}
        aria-label={`${metric.label}，用方向键查看单轮数据`}
        aria-valuemin={viewRows[0].version}
        aria-valuemax={viewRows.at(-1)!.version}
        aria-valuenow={activeRow.version}
        aria-valuetext={ariaValueText}
        onPointerMove={aim}
        onPointerDown={aim}
        onPointerLeave={(e) => {
          if (e.pointerType !== "touch") inspect(undefined);
        }}
        onBlur={() => inspect(undefined)}
        onKeyDown={(e) => {
          const next = (
            {
              ArrowLeft: index - 1,
              ArrowRight: index + 1,
              Home: 0,
              End: viewRows.length - 1,
            } as Record<string, number>
          )[e.key];
          if (next == null) return;
          e.preventDefault();
          inspect(viewRows[Math.min(viewRows.length - 1, Math.max(0, next))].version);
        }}
      >
        {[0, 25, 50, 75, 100].map((p) => (
          <div className="ppo-gridline" key={p} style={{ top: p + "%" }}>
            <span className="mono">{format(top - ((top - bottom) * p) / 100)}</span>
          </div>
        ))}
        {refInRange && (
          <div className="ppo-refline" style={{ top: yAt(refVal!) + "%" }}>
            {metric.referenceLabel && <span className="mono">{metric.referenceLabel}</span>}
          </div>
        )}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor={stroke} stopOpacity="0.22" />
              <stop offset="1" stopColor={stroke} stopOpacity="0.01" />
            </linearGradient>
          </defs>
          {viewRows.map((r, i) =>
            anchorSwitchSet.has(r.version) ? (
              <line
                key={`anc-${r.version}`}
                x1={xAt(i)}
                x2={xAt(i)}
                y1="0"
                y2="100"
                stroke="var(--gold)"
                strokeOpacity="0.4"
                strokeDasharray="3 3"
                vectorEffect="non-scaling-stroke"
              />
            ) : null,
          )}
          {rawPaths.map((list) => {
            if (list.length < 2) return null;
            const d = list
              .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(rawValues[i]!))
              .join(" ");
            return (
              <path
                key={`raw-${list[0]}`}
                d={d}
                fill="none"
                stroke={stroke}
                strokeOpacity="0.24"
                vectorEffect="non-scaling-stroke"
                strokeWidth="1.25"
                strokeLinejoin="round"
              />
            );
          })}
          {rawPaths2.map((list) => {
            if (list.length < 2) return null;
            const d = list
              .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(rawValues2[i]!))
              .join(" ");
            return (
              <path
                key={`raw2-${list[0]}`}
                d={d}
                fill="none"
                stroke={stroke2}
                strokeOpacity="0.24"
                vectorEffect="non-scaling-stroke"
                strokeWidth="1.25"
                strokeLinejoin="round"
              />
            );
          })}
          {smoothPaths2.map((list) => {
            if (!list.length) return null;
            const d = list
              .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(smoothValues2[i]!))
              .join(" ");
            return (
              <path
                key={`ma2-${list[0]}`}
                d={d}
                fill="none"
                stroke={stroke2}
                vectorEffect="non-scaling-stroke"
                strokeWidth="2.2"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            );
          })}
          {smoothPaths.map((list) => {
            if (!list.length) return null;
            const d = list
              .map((i, j) => (j ? "L" : "M") + xAt(i) + "," + yAt(smoothValues[i]!))
              .join(" ");
            return (
              <g key={`ma-${list[0]}`}>
                {!hasSecondary && list.length > 1 && (
                  <path
                    d={`${d} L${xAt(list.at(-1)!)},100 L${xAt(list[0])},100 Z`}
                    fill={`url(#${gradId})`}
                  />
                )}
                <path
                  d={d}
                  fill="none"
                  stroke={stroke}
                  vectorEffect="non-scaling-stroke"
                  strokeWidth="2.4"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              </g>
            );
          })}
        </svg>
        {ticks.map((i) => (
          <span key={i} className="ppo-tick mono" style={{ left: xAt(i) + "%" }}>
            #{viewRows[i].version}
          </span>
        ))}
        <div className="ppo-cross" style={{ left: xAt(index) + "%", borderColor: stroke }} />
        {maWindow > 1 && showRaw && finite(activeRaw) && (
          <i
            className="raw-dot"
            style={{
              left: xAt(index) + "%",
              top: yAt(activeRaw) + "%",
              background: stroke,
            }}
          />
        )}
        {hasSecondary && maWindow > 1 && showRaw && finite(activeRaw2) && (
          <i
            className="raw-dot"
            style={{
              left: xAt(index) + "%",
              top: yAt(activeRaw2) + "%",
              background: stroke2,
            }}
          />
        )}
        {smoothValues.map(
          (v, i) =>
            finite(v) &&
            (viewRows.length <= 28 ||
              i === index ||
              (!finite(smoothValues[i - 1]) && !finite(smoothValues[i + 1]))) && (
              <i
                key={viewRows[i].version}
                className={i === index ? "selected" : ""}
                style={{
                  left: xAt(i) + "%",
                  top: yAt(v) + "%",
                  background: i === index ? "var(--surface-1)" : stroke,
                  borderColor: stroke,
                }}
              />
            ),
        )}
        {hasSecondary &&
          smoothValues2.map(
            (v, i) =>
              finite(v) &&
              (viewRows.length <= 28 ||
                i === index ||
                (!finite(smoothValues2[i - 1]) && !finite(smoothValues2[i + 1]))) && (
                <i
                  key={`s2-${viewRows[i].version}`}
                  className={i === index ? "selected" : ""}
                  style={{
                    left: xAt(i) + "%",
                    top: yAt(v) + "%",
                    background: i === index ? "var(--surface-1)" : stroke2,
                    borderColor: stroke2,
                  }}
                />
              ),
          )}
      </div>

      <small className="ppo-note">
        {metric.description}
        {maWindow > 1 && "（实线为按真实分母加权的滑动均值，淡线为单轮原始值）"}
      </small>
    </section>
  );
}
