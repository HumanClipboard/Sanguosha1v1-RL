import test from "node:test";
import assert from "node:assert/strict";
import { heroIds, profile } from "../src/heroes.ts";
import { resolveModels } from "../src/tableCatalog.ts";
import {
  changeLineup,
  fromModel,
  matchRequest,
  newDraft,
  randomLineup,
  readLineup,
  rememberLineup,
  swapLineup,
  swapSeats,
} from "../src/tableOptions.ts";

const pair = {
  hero: "wuzhugeliang",
  rival: "wuluxun",
  id: "duel@17",
  version: 17,
};

test("换先后手再战保留双方阵容和设置，连续换两次恢复原座位", () => {
  const draft = { ...newDraft(), ...fromModel(pair), run: undefined };
  const match = { ...draft, run: "duel@19" };
  const swapped = swapSeats(match, draft);
  assert.deepEqual(matchRequest(swapped.match), { ...matchRequest(match), seat: 1 });
  assert.deepEqual(swapped.draft, { ...draft, seat: 1 });
  assert.deepEqual(swapSeats(swapped.match, swapped.draft), { match, draft });
});

test("目录加载前不写死阵容，浏览器只记住已开局的阵容和白板体力", () => {
  let value;
  const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: () => value,
      setItem: (_, v) => {
        value = v;
      },
    },
  });
  try {
    assert.equal(newDraft().hero, undefined);
    assert.equal(newDraft().rival, undefined);
    rememberLineup({ ...newDraft(), ...fromModel(pair) });
    assert.deepEqual(readLineup(), {
      hero: pair.hero,
      rival: pair.rival,
      hp: 10000,
    });
    assert.equal(newDraft().watch, true);
    assert.equal(newDraft().run, undefined);
    assert.equal(newDraft().opponent, undefined);
    assert.deepEqual(resolveModels([pair], newDraft()), {
      run: pair.id, opponent: pair.id, watch: true,
    });
    rememberLineup({ ...newDraft(), rival: null, hp: 8 });
    assert.equal(newDraft().rival, null);
    assert.equal(newDraft().hp, 8);
    for (const bad of [
      "broken",
      '{"hero":"removed","rival":null,"hp":1}',
      '{"hero":"sunjian","hp":8}',
      '{"hero":"sunjian","rival":null,"hp":0}',
    ]) {
      value = bad;
      assert.equal(readLineup(), undefined);
    }
  } finally {
    if (previous) Object.defineProperty(globalThis, "localStorage", previous);
    else delete globalThis.localStorage;
  }
});

test("选将允许同将，随机配将从当前目录抽取，白板只能作为对手", () => {
  for (const hero of heroIds) {
    const lineup = { ...newDraft(), hero, rival: hero };
    assert.equal(matchRequest(lineup).hp, profile(hero).hp);
    const blank = { ...lineup, rival: null, hp: 8 };
    assert.equal(matchRequest(blank).hp, 8);
    assert.deepEqual(swapLineup(blank), blank);
  }
  const { hero, rival } = randomLineup();
  assert.ok(heroIds.includes(hero) && heroIds.includes(rival));
  if (heroIds.length > 1) assert.notEqual(hero, rival);
});

test("阵容、模型与座次独立，手动时只提交对手策略", () => {
  const draft = {
    ...newDraft(),
    ...fromModel(pair),
    seat: 1,
    opponent: "other@23",
  };
  const swap = swapLineup(draft);
  assert.deepEqual(matchRequest(swap), {
    hero: pair.rival,
    rival: pair.hero,
    seat: 1,
    hp: 4,
    seed: 42,
    run: "other@23",
    opponent: pair.id,
    policy: "argmax",
    watch: true,
  });
  assert.deepEqual(swapLineup(swap), draft);
  assert.equal(matchRequest({ ...swap, watch: false }).run, "");
  assert.equal(matchRequest({ ...swap, watch: false }).opponent, pair.id);
  assert.deepEqual(changeLineup(draft, { rival: "sunjian" }), {
    ...draft,
    rival: "sunjian",
    opponent: undefined,
  });
  assert.deepEqual(changeLineup(draft, { hero: pair.rival }), {
    ...draft,
    hero: pair.rival,
    run: undefined,
  });
  assert.equal(fromModel({ ...pair, rival: undefined }).rival, null);
});

test("刷新模型可跟随同一实验的轮次，不能静默换成其他实验", () => {
  const next = { ...pair, id: "duel@38", version: 38 };
  const settings = fromModel(pair);
  assert.equal(resolveModels([next], settings).opponent, next.id);
  const other = { ...pair, id: "other@41", version: 41 };
  assert.equal(resolveModels([other], settings).run, pair.id);
});
