import assert from "node:assert/strict";
import test from "node:test";
import { harvestActions, harvestCards, harvestPick } from "../src/harvest.ts";
import { arrangeFromGame, arrangeTransition } from "../src/arrange.ts";
import {
  defaultPace,
  fastForward,
  fastScene,
  skillEvents,
  fastSpeed,
  validSpeed,
  minSpeed,
  readPace,
  replayPosition,
  speedOptions,
  stepDelay,
} from "../src/playback.ts";

test("a replay jump accepts only whole steps including the start and end", () => {
  assert.equal(replayPosition("0", 0), 0);
  assert.equal(replayPosition(" 001086 ", 200000), 1086);
  assert.equal(replayPosition("200000", 200000), 200000);
  for (const bad of ["", " ", "1e2", "1.5", "1-2", "-1", "+3", "200001"])
    assert.equal(replayPosition(bad, 200000), null);
});

const cards = [
  [9, 0, 29, 2, 6],
  [9, 0, 33, 4, 5],
];
const game = {
  decision: 10,
  index: 2,
  ai: false,
  events: [["play", 0, 0, [0, 0, 19, 3, 3], 0]],
  public: [[8, 0, 19, 3, 3], ...cards],
  choices: cards.map((card, i) => ({ verb: "Pick", card, ref: i + 9 })),
};
const take = (seat, card) => [
  ["take", seat, seat, [0, 0, ...card.slice(2)], 1],
];

test("Harvest is public during counters and hidden prompts, actionable only for a player's legal picks", () => {
  const slots = harvestCards(game);
  assert.deepEqual(
    slots.map((s) => s.face),
    cards,
  );
  assert.deepEqual(harvestActions(game, slots), [0, 1]);
  for (const [ai, decision] of [
    [true, 0],
    [true, 10],
    [false, 4],
  ]) {
    const pending = { ...game, decision, ai };
    assert.deepEqual(harvestCards(pending, slots), slots);
    assert.deepEqual(harvestActions(pending, slots), [undefined, undefined]);
  }
  const result = harvestPick(slots, take(1, cards[1]));
  assert.equal(result.index, 1);
  assert.equal(result.slots[1].owner, 1);
  const next = { ...game, public: [cards[0]], choices: [game.choices[0]] };
  assert.deepEqual(harvestCards(next, result.slots), result.slots);
  assert.deepEqual(harvestActions(next, result.slots), [0, undefined]);
  assert.equal(harvestCards(next).length, 1);
  assert.deepEqual(harvestCards({ public: [] }, result.slots), []);
});

test("duplicate faces retain their positions and a theft never claims a Harvest card", () => {
  const same = {
    ...game,
    public: [cards[0], cards[0]],
    choices: [
      { ...game.choices[0], ref: 12 },
      { ...game.choices[0], ref: 11 },
    ],
  };
  const slots = harvestCards(same);
  assert.deepEqual(harvestActions(same, slots), [1, 0]);
  assert.equal(harvestPick(slots, [["take", 0, 1, cards[0], 1]]), undefined);
  const pick = harvestPick(slots, take(0, cards[0]), 1);
  assert.equal(pick.slots[1].owner, 0);
  assert.equal(harvestPick(pick.slots, take(1, cards[0])).index, 0);
});

test("four speed presets, no upper bound on finite rates or timer floor", () => {
  assert.equal(minSpeed, 0.25);
  assert.deepEqual(speedOptions, [0.5, 1, 2, 4]);
  for (const rate of [0.25, 50, 100.5, 1000000]) assert.ok(validSpeed(rate));
  for (const rate of [0, -1, 0.24, NaN, Infinity])
    assert.equal(validSpeed(rate), false);
  const regular = { ...game, decision: 2, public: [] };
  assert.equal(stepDelay(regular, defaultPace, 250), defaultPace.gap / 250);
  assert.equal(stepDelay({ ...regular, events: [] }, defaultPace, 1), 0);
  assert.equal(stepDelay(regular, { ...defaultPace, gap: 0 }, 1), 0);
  for (const decision of [0, 10])
    assert.equal(
      stepDelay({ ...game, decision }, defaultPace, 2),
      defaultPace.harvest / 2,
    );
});

test("fast playback scales action throughput while bounding each request", () => {
  for (const speed of [...speedOptions, fastSpeed - 1])
    assert.equal(fastForward(speed, defaultPace), undefined);
  const normal = fastForward(100, defaultPace);
  const high = fastForward(1000, defaultPace);
  assert.ok(normal.count > 1);
  assert.ok(high.count >= 9 * normal.count);
  assert.ok(Math.abs(high.stepMs * 10 - normal.stepMs) < 1e-8);
  for (const batch of [normal, high])
    assert.ok(Math.abs(batch.count * batch.stepMs - 40) < batch.stepMs);
  assert.ok(fastForward(100, { ...defaultPace, gap: 0 }).stepMs < normal.stepMs);
  assert.equal(fastForward(fastSpeed, { ...defaultPace, gap: 1200 }).count, 1);
  assert.equal(fastForward(Number.MAX_VALUE, defaultPace).count, 512);
});

test("fast visuals can overlap without queuing a long game's entire history", () => {
  const play = ["play", 0, 1, [0, 0, 1, 3, 4], 0];
  const skill = ["drawMany", 0, 1, null, 5];
  const counter = ["respond", 1, 0, [0, 0, 2, 3, 5], 0];
  const flight = ["draw", 0, 0, null, 5];
  const impact = ["fire", 0, 1, null, 2];
  const events = [...Array(500).fill(play), skill, flight, play, impact, counter];
  const frame = fastScene(events);
  assert.deepEqual(frame.cards, [play, play, play, counter]);
  assert.equal(frame.skill, skill);
  assert.equal(frame.beam, play);
  assert.equal(frame.impact, impact);
  assert.equal(frame.counter, counter);
  assert.equal(frame.flight, flight);
  assert.deepEqual(fastScene([flight]).cards, []);
  assert.equal(fastScene([]).impact, undefined);
});

test("invalid saved delays never stall the next match", () => {
  const desired = {
    ...defaultPace,
    hit: 0,
    gap: 600,
    ranked: true,
  };
  assert.deepEqual(readPace(JSON.stringify(desired)), desired);
  for (const bad of [
    null,
    "{",
    "{}",
    JSON.stringify({ ...desired, gap: -1 }),
    JSON.stringify({ ...desired, harvest: 999999 }),
  ])
    assert.deepEqual(readPace(bad), defaultPace);
});

test("双武将演播保留已公开的技能事件", () => {
  for (const [key, title] of Object.entries({
    jincui: "尽瘁", qingshi: "情势", zhizhe: "智哲", reclaim: "智哲",
    xiongmu: "雄幕", reduce: "雄幕", zhangcai: "彰才", ruxian: "儒贤",
  })) {
    const event = [key, 1, 1, null, 1];
    assert.equal(skillEvents[key], title);
    assert.equal(fastScene([event]).skill, event);
    assert.deepEqual(fastScene([event]).cards, []);
  }
  const xm = fastScene([["xiongmu", 1, 1, null, 2]]);
  assert.deepEqual(xm.flight, ["draw", 1, 1, null, 2]);
  assert.equal(fastScene([["xiongmu", 1, 1, null, 0]]).flight, undefined);
});

test("尽瘁控牌停顿与控顶控底步骤识别", () => {
  const c1 = [11, 1, 1, 1, 7, 1, 0, 0, 1, 1];
  const c2 = [11, 1, 2, 3, 2, 1, 0, 1, 2, 1];
  const c3 = [11, 1, 3, 4, 8, 1, 0, 1, 3, 1];
  const start = {
    actor: 0,
    choice: "Arrange",
    skill: "Jincui",
    events: [],
    public: [],
    viewed: [
      { ref: 10, card: c1 },
      { ref: 11, card: c2 },
      { ref: 12, card: c3 },
    ],
  };
  assert.equal(stepDelay(start, defaultPace, 1), 380);
  const view0 = arrangeFromGame(start);
  assert.equal(view0.waiting.length, 3);
  assert.equal(view0.top.length, 0);
  assert.equal(view0.bottom.length, 0);

  const midTop = {
    actor: 0,
    choice: "Arrange",
    skill: "Jincui",
    events: [],
    public: [],
    viewed: [
      { ref: 10, card: c1 },
      { ref: 12, card: c3 },
      { ref: 0, card: [...c2.slice(0, 9), 2] },
    ],
  };
  assert.equal(stepDelay(midTop, defaultPace, 2), 110);
  assert.deepEqual(arrangeTransition(start, midTop), {
    verb: "Top",
    card: [...c2.slice(0, 9), 2],
    waitIndex: 1,
    completed: false,
  });

  const midBottom = {
    actor: 0,
    choice: "Arrange",
    skill: "Jincui",
    events: [],
    public: [],
    viewed: [
      { ref: 12, card: c3 },
      { ref: 0, card: [...c2.slice(0, 9), 2] },
      { ref: 0, card: [...c1.slice(0, 9), 3] },
    ],
  };
  assert.deepEqual(arrangeTransition(midTop, midBottom), {
    verb: "Bottom",
    card: [...c1.slice(0, 9), 3],
    waitIndex: 0,
    completed: false,
  });

  // 最后一张完成：优先使用服务端 arranged
  const doneByServer = {
    actor: 0,
    decision: 2,
    arranged: { seat: 0, verb: "Bottom", card: c3 },
    viewed: [],
  };
  assert.deepEqual(arrangeTransition(midBottom, doneByServer), {
    verb: "Bottom",
    card: c3,
    waitIndex: 0,
    completed: true,
  });

  // 无服务端 arranged 时回退到 chosenVerb 或 known_bottom 推断
  const doneByFallback = {
    actor: 0,
    decision: 2,
    viewed: [
      { ref: 0, card: [...c2.slice(0, 9), 4] },
      { ref: 0, card: [...c1.slice(0, 9), 5] },
      { ref: 0, card: [...c3.slice(0, 9), 5] },
    ],
  };
  assert.deepEqual(arrangeTransition(midBottom, doneByFallback), {
    verb: "Bottom",
    card: c3,
    waitIndex: 0,
    completed: true,
  });
  assert.deepEqual(arrangeTransition(midBottom, { actor: 0, decision: 2, viewed: [] }, "Top"), {
    verb: "Top",
    card: c3,
    waitIndex: 0,
    completed: true,
  });
});
