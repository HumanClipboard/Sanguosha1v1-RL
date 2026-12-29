import React, { useEffect, useRef, useState } from "react";
import { SlidersHorizontal } from "lucide-react";
import {
  defaultPace,
  delays,
  fastSpeed,
  minSpeed,
  replayPosition,
  validSpeed,
  speedOptions,
  type Pace,
} from "./playback";

export function ReplayScrubber({
  index,
  total,
  busy,
  pause,
  jump,
}: {
  index: number;
  total: number;
  busy: boolean;
  pause: () => void;
  jump: (position: number) => void;
}) {
  const [draft, edit] = useState<string | null>(null);
  const [drag, seek] = useState<number | null>(null);
  const position = replayPosition(draft ?? String(drag ?? index), total);
  function clear() {
    edit(null);
    seek(null);
  }
  useEffect(clear, [index]);
  function commit(n: number | null) {
    if (busy || n === null) return;
    pause();
    clear();
    if (n !== index) jump(n);
  }
  return (
    <form
      className="scrub"
      onSubmit={(e) => {
        e.preventDefault();
        commit(position);
      }}
    >
      <input
        aria-label="跳转步数"
        title={`输入 0 到 ${total} 之间的整数，回车跳转`}
        type="text"
        inputMode="numeric"
        disabled={busy}
        aria-invalid={position === null}
        value={draft ?? drag ?? index}
        onFocus={(e) => {
          pause();
          e.currentTarget.select();
        }}
        onChange={(e) => edit(e.currentTarget.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") clear();
        }}
      />
      <span>/ {total}</span>
      <button disabled={busy || position === null || position === index}>
        跳转
      </button>
      <input
        aria-label="回放位置"
        disabled={busy}
        type="range"
        min={0}
        max={total}
        value={drag ?? index}
        onChange={(e) => {
          pause();
          edit(null);
          seek(+e.target.value);
        }}
        onPointerUp={(e) => commit(+e.currentTarget.value)}
        onPointerCancel={() => seek(null)}
        onKeyUp={(e) => {
          if (drag !== null) commit(+e.currentTarget.value);
        }}
      />
    </form>
  );
}

export function PlaybackSpeed({
  speed,
  change,
}: {
  speed: number;
  change: (v: number) => void;
}) {
  const [draft, edit] = useState<string | null>(null);
  const select = (n: number) => {
    edit(null);
    change(n);
  };
  return (
    <div className="playSpeeds">
      {speedOptions.map((v) => (
        <button
          className={speed === v ? "picked" : ""}
          aria-pressed={speed === v}
          key={v}
          onClick={() => select(v)}
        >
          {v}×
        </button>
      ))}
      <label className="speedControl">
        <input
          type="number"
          aria-label="自定义倍速"
          title={`最低 ${minSpeed} 倍，${fastSpeed} 倍起自动演播按批快进`}
          min={minSpeed}
          step="any"
          inputMode="decimal"
          value={draft ?? speed}
          onFocus={(e) => e.currentTarget.select()}
          onChange={(e) => {
            edit(e.target.value);
            const n = e.currentTarget.valueAsNumber;
            if (validSpeed(n)) change(n);
          }}
          onBlur={() => edit(null)}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
          }}
        />
        <span>×</span>
      </label>
    </div>
  );
}

export function FastProgress({ index, running }: { index: number; running: boolean }) {
  const sample = useRef({ index, time: performance.now() });
  const [rate, setRate] = useState<number>();
  useEffect(() => {
    sample.current = { index, time: performance.now() };
    setRate(undefined);
  }, [running]);
  useEffect(() => {
    if (!running) return;
    const time = performance.now();
    const elapsed = time - sample.current.time;
    if (elapsed < 500) return;
    setRate(Math.round(((index - sample.current.index) * 1000) / elapsed));
    sample.current = { index, time };
  }, [index, running]);
  return (
    <small className="fastProgress">
      快进 · 第 {index} 步
      {running && rate != null && <span>{rate} 步/秒</span>}
    </small>
  );
}

export function PaceSettings({
  pace,
  change,
  speed,
}: {
  pace: Pace;
  change: (value: Pace) => void;
  speed: number;
}) {
  return (
    <section className="panel pace">
      <h3>
        <SlidersHorizontal />
        播放节奏
      </h3>
      <div className="seg">
        <button onClick={() => change({ ...pace, gap: 0, hit: 0 })}>
          连续出牌
        </button>
        <button onClick={() => change(defaultPace)}>恢复默认</button>
      </div>
      {delays.map(({ key, label, max }) => (
        <label key={key}>
          {label}
          <output>{pace[key]} 毫秒</output>
          <input
            type="range"
            aria-label={label}
            min={0}
            max={max}
            step={20}
            value={pace[key]}
            onChange={(e) =>
              change({ ...pace, [key]: e.currentTarget.valueAsNumber })
            }
          />
        </label>
      ))}
      <p>
        {speed >= fastSpeed
          ? `${speed}× 快进时按批刷新，飞牌和特效重叠播放。实际步速取决于本机推理和渲染速度。降至 ${fastSpeed}× 以下可逐张观看。`
          : `以上为 1× 时长。自动出牌间隔约 ${Math.round(pace.gap / speed)} 毫秒，动画用时另计。${fastSpeed}× 起自动快进。`}
      </p>
      <label>
        普通杀命中音效
        <select
          aria-label="普通杀命中音效"
          value={pace.ranked ? "ranked" : "standard"}
          onChange={(e) =>
            change({ ...pace, ranked: e.target.value === "ranked" })
          }
        >
          <option value="standard">默认</option>
          <option value="ranked">官阶</option>
        </select>
      </label>
    </section>
  );
}
