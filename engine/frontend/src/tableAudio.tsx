import React, { useEffect, useRef, useState } from "react";
import { EventRow } from "./cards";
import { eventClips } from "./cardEffects";
import { createAudioPool, type AudioChannel } from "./audioPool";

const channels = {
  card: "出牌",
  voice: "武将语音",
  battle: "战斗音效",
  music: "背景音乐",
};
type Channel = AudioChannel;
const keys = Object.keys(channels) as Channel[];
const defaults = { card: 40, voice: 55, battle: 35, music: 18, muted: true };
const storage = "sgs.table.volume";
function saved() {
  try {
    const saved = JSON.parse(localStorage.getItem(storage) || "null");
    if (
      saved &&
      typeof saved.muted === "boolean" &&
      keys.every(
        (k) => Number.isFinite(saved[k]) && saved[k] >= 0 && saved[k] <= 100,
      )
    )
      return saved as typeof defaults;
  } catch {
    /* Storage may be disabled. */
  }
  return defaults;
}
export function useTableAudio(
  active: boolean,
  music: string,
  speed: React.RefObject<number>,
) {
  const [levels, set] = useState(saved);
  const latest = useRef(levels);
  const nextYinghun = useRef(1);
  const nextSunQuan = useRef({ zhiheng: 1, jiuyuan: 1 });
  const nextGan = useRef([1, 1]);
  const pool = useRef<ReturnType<typeof createAudioPool> | null>(null);
  const audioPool = () =>
    (pool.current ??= createAudioPool((src) => new Audio(src)));
  const bgm = useRef<HTMLAudioElement | null>(null);
  function change(next: typeof levels) {
    latest.current = next;
    set(next);
    try {
      localStorage.setItem(storage, JSON.stringify(next));
    } catch {}
    audioPool().updateLevels(next);
    if (bgm.current && !next.muted && bgm.current.paused)
      bgm.current.play().catch(() => {});
  }
  function stopEffects() {
    audioPool().stopEffects();
  }
  function sound(channel: Exclude<Channel, "music">, file: string) {
    audioPool().playEffect(channel, file, latest.current, speed.current);
  }
  function play(
    e: EventRow,
    source?: number,
    ranked = false,
    chained = false,
    voice = "",
  ) {
    const kind = e[0];
    if (voice === "sunquan" && (kind === "zhiheng" || kind === "jiuyuan")) {
      sound("voice", kind + nextSunQuan.current[kind]);
      nextSunQuan.current[kind] = 3 - nextSunQuan.current[kind];
      return;
    }
    if (["poxi", "giveCamp", "fallen"].includes(kind)) {
      if (kind === "fallen" && voice === "sunquan")
        return sound("voice", "die/sunquan");
      if (!voice.startsWith("gan/")) return;
      const pack = voice;
      if (e[0] === "fallen") sound("voice", pack + "dead01");
      else {
        const i = e[0] === "poxi" ? 0 : 1;
        sound("voice", pack + "skill" + (i + 1) + "_" + nextGan.current[i]);
        nextGan.current[i] = 3 - nextGan.current[i];
      }
      return;
    }
    if (e[0] === "drawMany" || e[0] === "discardMany") {
      if (!latest.current.muted && latest.current.voice) {
        sound("voice", "yinghun" + nextYinghun.current);
        nextYinghun.current = 3 - nextYinghun.current;
      }
      return;
    }
    for (const [channel, file] of eventClips(e, source, ranked, chained))
      sound(channel, file);
  }
  useEffect(() => {
    if (!active || !music) return;
    const audio = new Audio("/art/bgm/" + music + ".mp3");
    audio.loop = true;
    bgm.current = audio;
    audioPool().registerMusic(audio, latest.current);
    if (!latest.current.muted) audio.play().catch(() => {});
    return () => {
      audioPool().unregisterMusic(audio);
      bgm.current = null;
    };
  }, [active, music]);
  useEffect(() => () => audioPool().stopAll(), [active]);
  return { levels, change, play, sound, stopEffects };
}

export function Mixer({
  audio: { levels, change },
  children,
}: {
  audio: ReturnType<typeof useTableAudio>;
  children: React.ReactNode;
}) {
  const root = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const close = (e: Event) => {
      if (root.current && !root.current.contains(e.target as Node))
        root.current.open = false;
    };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, []);
  return (
    <details
      className="mixer"
      ref={root}
      onKeyDown={(e) => {
        if (e.key === "Escape") e.currentTarget.open = false;
      }}
    >
      <summary
        title="音量设置"
        aria-label="音量设置"
        className={levels.muted ? "audioOff" : "audioOn"}
      />
      <div className="mixPanel">
        <header>
          音量设置
          <button
            aria-pressed={levels.muted}
            onClick={() => change({ ...levels, muted: !levels.muted })}
          >
            {levels.muted ? "开启声音" : "全部静音"}
          </button>
        </header>
        {keys.map((k) => (
          <label key={k}>
            {channels[k]}
            <input
              type="range"
              aria-label={channels[k] + "音量"}
              min={0}
              max={100}
              value={levels[k]}
              onChange={(e) =>
                change({ ...levels, muted: false, [k]: Number(e.target.value) })
              }
            />
            <output>{levels[k]}%</output>
          </label>
        ))}
        {children}
      </div>
    </details>
  );
}
