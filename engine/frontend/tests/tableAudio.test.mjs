import assert from "node:assert/strict";
import test from "node:test";
import { channelLimits, createAudioPool, leadIn } from "../src/audioPool.ts";

function makeFactory() {
  const created = [];
  const factory = (src) => {
    const audio = {
      src,
      currentTime: 0,
      playbackRate: 1,
      volume: 1,
      muted: false,
      paused: true,
      onended: null,
      onerror: null,
      playCount: 0,
      pauseCount: 0,
      play() {
        this.paused = false;
        this.playCount++;
      },
      pause() {
        this.paused = true;
        this.pauseCount++;
      },
    };
    created.push(audio);
    return audio;
  };
  return { created, factory };
}

const unmuted = { card: 40, voice: 55, battle: 35, music: 18, muted: false };

test("sequential different card announcements overlap without cutting each other off", () => {
  const { created, factory } = makeFactory();
  const pool = createAudioPool(factory);
  const files = ["audio/guohe", "audio/wuxie", "audio/sha", "audio/shan"];
  for (const file of files) pool.playEffect("card", file, unmuted, 1);

  assert.equal(created.length, 4);
  for (const [i, audio] of created.entries()) {
    assert.equal(audio.src, `/art/${files[i]}.mp3`);
    assert.equal(audio.paused, false);
    assert.equal(audio.pauseCount, 0);
    assert.equal(audio.volume, 0.4);
    assert.equal(audio.muted, false);
  }
});

test("repeated identical announcements use separate instances until finished, then reuse", () => {
  const { created, factory } = makeFactory();
  const pool = createAudioPool(factory);

  pool.playEffect("card", "audio/wuxie", unmuted, 1);
  created[0].currentTime = 0.25;
  pool.playEffect("card", "audio/wuxie", unmuted, 1);

  assert.equal(created.length, 2);
  assert.equal(created[0].paused, false);
  assert.equal(created[0].pauseCount, 0);
  assert.equal(created[0].currentTime, 0.25);
  assert.equal(created[1].paused, false);
  assert.equal(created[1].currentTime, 0);

  // Finish the first instance; the next play should reuse it instead of allocating.
  created[0].onended();
  pool.playEffect("card", "audio/wuxie", unmuted, 1);

  assert.equal(created.length, 2);
  assert.equal(created[0].playCount, 2);
  assert.equal(created[0].paused, false);
  assert.equal(created[1].paused, false);
});

test("per-channel limits evict only the oldest clip on that channel and bound pool size", () => {
  const { created, factory } = makeFactory();
  const pool = createAudioPool(factory);
  const bgm = makeFactory().factory("/art/bgm/music_default.mp3");
  pool.registerMusic(bgm, unmuted);
  bgm.play();

  pool.playEffect("voice", "zhiheng1", unmuted, 1);
  pool.playEffect("battle", "equip1", unmuted, 1);
  assert.equal(created[1].currentTime, leadIn.equip1);

  const cardClips = [];
  for (let i = 0; i < channelLimits.card + 2; i++) {
    pool.playEffect("card", "audio/sha", unmuted, 1);
    if (i < channelLimits.card) cardClips.push(created[2 + i]);
  }

  // Pool size for audio/sha stays bounded at channelLimits.card (evicted oldest reused).
  assert.equal(cardClips.length, channelLimits.card);
  assert.equal(
    created.filter((a) => a.src === "/art/audio/sha.mp3").length,
    channelLimits.card,
  );
  // Oldest two slots were evicted and reused, so pauseCount === 1 for indices 0 and 1.
  assert.equal(cardClips[0].pauseCount, 1);
  assert.equal(cardClips[1].pauseCount, 1);
  for (let i = 2; i < cardClips.length; i++) {
    assert.equal(cardClips[i].pauseCount, 0);
  }
  // Other channels and BGM are untouched.
  assert.equal(created[0].paused, false);
  assert.equal(created[1].paused, false);
  assert.equal(bgm.paused, false);

  // Also check voice and battle limits.
  for (let i = 0; i < channelLimits.voice; i++) {
    pool.playEffect("voice", "zhiheng2", unmuted, 1);
  }
  assert.equal(created[0].pauseCount, 1);
  assert.equal(created[1].paused, false);

  for (let i = 0; i < channelLimits.battle; i++) {
    pool.playEffect("battle", "discard", unmuted, 1);
  }
  assert.equal(created[1].pauseCount, 1);
  assert.equal(bgm.paused, false);
});

test("updateLevels and stopEffects apply to all active clips while preserving BGM", () => {
  const { created, factory } = makeFactory();
  const pool = createAudioPool(factory);
  const bgm = makeFactory().factory("/art/bgm/music_default.mp3");
  pool.registerMusic(bgm, unmuted);
  bgm.play();

  pool.playEffect("card", "audio/sha", unmuted, 1);
  pool.playEffect("card", "audio/shan", unmuted, 1);
  pool.playEffect("voice", "yinghun1", unmuted, 1);
  pool.playEffect("battle", "hit/diaoxue", unmuted, 4);

  assert.equal(created[0].playbackRate, 1);
  assert.equal(created[2].playbackRate, 1);
  assert.equal(created[3].playbackRate, 1);

  pool.playEffect("card", "audio/wuxie", unmuted, 4);
  assert.equal(created[4].playbackRate, 2);

  const quiet = { card: 10, voice: 20, battle: 30, music: 5, muted: false };
  pool.updateLevels(quiet);
  assert.equal(created[0].volume, 0.1);
  assert.equal(created[1].volume, 0.1);
  assert.equal(created[2].volume, 0.2);
  assert.equal(created[3].volume, 0.3);
  assert.equal(bgm.volume, 0.05);

  pool.stopEffects();
  for (const audio of created) assert.equal(audio.paused, true);
  assert.equal(bgm.paused, false);

  pool.stopAll();
  assert.equal(bgm.paused, true);
});
