export type EffectChannel = "card" | "voice" | "battle";
export type AudioChannel = EffectChannel | "music";
export type AudioLevels = Record<AudioChannel, number> & { muted: boolean };
export type AudioLike = {
  currentTime: number;
  playbackRate: number;
  volume: number;
  muted: boolean;
  onended: ((...args: any[]) => any) | null;
  onerror: ((...args: any[]) => any) | null;
  play: () => Promise<void> | void;
  pause: () => void;
};

export const channelLimits: Record<EffectChannel, number> = {
  card: 6,
  voice: 3,
  battle: 8,
};

// Measured quiet lead-ins in the supplied MP3s. Leave a small margin
// before each transient so rapid hits don't restart inside the silence.
export const leadIn: Record<string, number> = {
  equip1: 0.08,
  equip2: 0.1,
  "gear/3d_86_spell3": 0.08,
  "hit/diaoxue": 0.23,
};

export function createAudioPool(factory: (src: string) => AudioLike) {
  const playing = new Map<AudioLike, AudioChannel>();
  const clips = new Map<string, AudioLike[]>();

  function apply(audio: AudioLike, channel: AudioChannel, levels: AudioLevels) {
    audio.volume = levels[channel] / 100;
    audio.muted = levels.muted;
  }

  function stopAudio(audio: AudioLike) {
    audio.onended = audio.onerror = null;
    audio.pause();
    playing.delete(audio);
  }

  function playEffect(
    channel: EffectChannel,
    file: string,
    levels: AudioLevels,
    speed: number,
  ) {
    if (levels.muted || !levels[channel]) return;
    const same = [...playing].filter(([, c]) => c === channel);
    while (same.length >= channelLimits[channel]) {
      const [old] = same.shift()!;
      stopAudio(old);
    }
    let pool = clips.get(file);
    if (!pool) {
      pool = [];
      clips.set(file, pool);
    }
    let audio = pool.find((el) => !playing.has(el));
    if (!audio) {
      audio = factory("/art/" + file + ".mp3");
      pool.push(audio);
    }
    audio.currentTime = leadIn[file] ?? 0;
    audio.playbackRate =
      channel === "battle" ? 1 : Math.min(2, Math.max(1, Math.sqrt(speed)));
    const release = () => {
      if (audio.onended === release) {
        audio.onended = audio.onerror = null;
        playing.delete(audio);
      }
    };
    playing.set(audio, channel);
    apply(audio, channel, levels);
    audio.onended = audio.onerror = release;
    Promise.resolve(audio.play()).catch(release);
  }

  function registerMusic(audio: AudioLike, levels: AudioLevels) {
    playing.set(audio, "music");
    apply(audio, "music", levels);
  }

  function unregisterMusic(audio: AudioLike) {
    audio.pause();
    playing.delete(audio);
  }

  function updateLevels(levels: AudioLevels) {
    playing.forEach((channel, audio) => apply(audio, channel, levels));
  }

  function stopEffects() {
    for (const [audio, channel] of [...playing]) {
      if (channel === "music") continue;
      stopAudio(audio);
    }
  }

  function stopAll() {
    for (const [audio] of [...playing]) stopAudio(audio);
  }

  return {
    playEffect,
    registerMusic,
    unregisterMusic,
    updateLevels,
    stopEffects,
    stopAll,
  };
}
