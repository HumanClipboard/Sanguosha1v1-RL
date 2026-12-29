import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import {
  activationSound,
  equipmentImpact,
  eventClips,
  landingSound,
  equipmentKinds,
  equipmentTriggers,
  gear,
  pendingSource,
  resolvedArmor,
} from "../src/cardEffects.ts";

const asset = (path) =>
  readFileSync(new URL("../public/" + path, import.meta.url));
const play = (id, from = 0, to = 1, suit = 1) => [
  "play",
  from,
  to,
  [0, 0, id, suit, 7],
  0,
];
function game(weapon, armor, actor = 0) {
  return {
    actor,
    active: 0,
    decision: 0,
    players: [{ hand: 3 }, { hand: 0 }],
    public: [
      [5, actor + 1, weapon, 0, 0, 0, 0],
      [5, 2 - actor, armor, 0, 0, 0, 1],
    ],
    events: [],
  };
}
const cues = (g, event, state = {}, after = g) =>
  equipmentTriggers(g, after, event, state);

test("group cards only announce their names, without the arrow barrage", () => {
  assert.deepEqual(eventClips(play(21)), [["card", "audio/nanman"]]);
  assert.deepEqual(eventClips(play(22)), [["card", "audio/wanjian_voice"]]);
  assert.ok(asset("art/audio/nanman.mp3").length);
  const voice = asset("art/audio/wanjian_voice.mp3");
  const full = asset("art/audio/wanjian.mp3");
  assert.ok(
    full.includes(voice) && voice.length > 0 && voice.length < full.length,
  );
});

test("card draws are silent without suppressing discard, judgment or trick announcements", () => {
  for (const seat of [0, 1])
    for (const count of [1, 2, 4, 6]) {
      assert.deepEqual(eventClips(["draw", seat, seat, null, count]), []);
      assert.deepEqual(eventClips(["take", seat, seat, null, count]), []);
    }
  for (const kind of ["discard", "judge"])
    assert.deepEqual(eventClips([kind, 0, 0, null, 1]), [["battle", kind]]);
  assert.deepEqual(eventClips(play(24)), [["card", "audio/wuzhong"]]);
});

test("installation only has a short landing sound, never a skill cue", () => {
  const ids = [...equipmentKinds[0], ...equipmentKinds[1]];
  assert.equal(new Set(ids.map((id) => gear[id].clip)).size, 15);
  assert.equal(new Set(ids.map((id) => gear[id].sound)).size, 15);
  assert.equal(activationSound({ id: 4, seat: 1 }, 0), "gear/3d_16_spell3");
  assert.equal(activationSound({ id: 11, seat: 0 }, 0), "gear/3d_23_spell3");
  for (const id of ids) {
    for (const ext of [".sk", ".png"])
      assert.ok(asset("table/fx/skill/equip/" + gear[id].clip + ext).length);
    for (const seat of [0, 1]) {
      const event = play(id, seat, seat);
      assert.deepEqual(eventClips(event), []);
      for (const kind of ["play", "discard", "respond", "take", "judge"])
        assert.deepEqual(cues(game(11, 4), [kind, ...event.slice(1)]), []);
    }
  }
  for (const [slot, kinds] of equipmentKinds.entries()) {
    const clip = "equip" + (slot + 1);
    assert.ok(asset("art/" + clip + ".mp3").length);
    for (const id of kinds) {
      assert.deepEqual(eventClips(play(id)), []);
      assert.equal(landingSound(play(id)), clip);
      for (const kind of ["discard", "respond", "judge", "take"])
        assert.equal(landingSound([kind, ...play(id).slice(1)]), undefined);
    }
  }
});

test("the bundled gear bank contains only trigger MP3s for the current deck", () => {
  const files = new Set();
  for (const seat of [0, 1])
    for (const id of [...equipmentKinds[0], ...equipmentKinds[1]]) {
      const path = activationSound({ id, seat }, 1);
      assert.match(path, /^gear\/3d_\d+_spell[34]$/);
      files.add(path.slice(5) + ".mp3");
    }
  for (const name of [
    "30_spell3",
    "88_spell4",
    "89_spell4",
    "201_spell4",
    "201_spell5",
    "700_spell3",
  ])
    files.add("3d_" + name + ".mp3");
  assert.equal(files.size, 25);
  assert.deepEqual(
    new Set(readdirSync(new URL("../public/art/gear/", import.meta.url))),
    files,
  );
  for (const file of files) assert.ok(asset("art/gear/" + file).length > 1000);
});

test("seat-specific weapons follow the home portrait even after changing first player", () => {
  for (const [id, code] of [
    [12, 24],
    [13, 25],
    [14, 26],
    [40, 87],
  ])
    for (const home of [0, 1]) {
      assert.equal(
        activationSound({ id, seat: home }, home),
        `gear/3d_${code}_spell3`,
      );
      assert.equal(
        activationSound({ id, seat: 1 - home }, home),
        `gear/3d_${code}_spell4`,
      );
    }
});

test("Vine immunity and burning, Lion reduction and removal each have separate sounds", () => {
  const vine = game(0, 38);
  const lion = game(0, 37);
  const blocked = cues(vine, play(1))[0];
  const burn = cues(vine, ["fire", 0, 1, null, 2], { card: 33 })[0];
  const reduced = cues(lion, ["thunder", 2, 1, null, 1])[0];
  const removed = cues(lion, ["heal", 1, 1, null, 1], {}, game(0, 4))[0];
  assert.equal(activationSound(blocked, 0), "gear/3d_88_spell3");
  assert.equal(activationSound(burn, 0), "gear/3d_88_spell4");
  assert.equal(activationSound(reduced, 0), "gear/3d_89_spell3");
  assert.equal(activationSound(removed, 0), "gear/3d_89_spell4");
  assert.deepEqual(cues(lion, ["heal", 1, 1, null, 1]), []);
  assert.deepEqual(eventClips(["store", 0, 0, null, 0]), [
    ["battle", "gear/3d_700_spell3"],
  ]);
});

test("Bow impacts require an actual mount discard, and Ice Sword tracks the discarded zone", () => {
  const bow = { ...game(18, 0), decision: 15 };
  const discard = ["discard", 1, 1, [0, 0, 8, 3, 5], 1];
  const hit = ["damage", 0, 1, null, 1];
  const after = { ...game(18, 0), events: [discard, hit] };
  assert.equal(
    activationSound(cues(bow, discard, {}, after)[0], 0),
    "gear/3d_30_spell4",
  );
  assert.equal(equipmentImpact(bow, after, hit, 1), "gear/3d_30_spell3");
  assert.equal(equipmentImpact(bow, bow, hit, 1), undefined);
  const ice = { ...game(31, 0), decision: 5, remaining: 2 };
  assert.equal(
    activationSound(cues(ice, ["activate", 0, 0])[0], 0),
    "gear/3d_201_spell3",
  );
  assert.equal(equipmentImpact(ice, after, discard, 1), "gear/3d_201_spell5");
  ice.public.push([5, 2, 8, 3, 5, 0, 2]);
  assert.equal(equipmentImpact(ice, after, discard, 1), "gear/3d_201_spell4");
  assert.equal(
    equipmentImpact({ ...ice, remaining: 0 }, after, discard, 26),
    undefined,
  );
  ice.public.push([8, 0, 1, 1, 7]);
  assert.equal(
    equipmentImpact({ ...ice, decision: 0 }, after, discard, 1),
    "gear/3d_201_spell4",
  );
});

const hp = ["battle", "hit/diaoxue"];
test("ordinary Slash impacts follow final damage tiers and selected sound set", () => {
  for (const [amount, level] of [
    [1, 1],
    [2, 2],
    [3, 2],
    [4, 3],
    [9, 3],
  ]) {
    for (const ranked of [false, true]) {
      const file = `hit/3d_1_level${level}_${ranked ? 0 : 1}`;
      assert.ok(asset("art/" + file + ".mp3").length);
      for (const source of [1, 27]) {
        assert.deepEqual(
          eventClips(["damage", 1, 0, null, amount], source, ranked),
          [["battle", file], hp],
        );
      }
    }
  }
});

test("direct hits use the resolved element, chain and area damage keep only the HP cue", () => {
  assert.ok(asset("art/hit/diaoxue.mp3").length);
  for (const [kind, source, spell] of [
    ["fire", 33, 6],
    ["fire", 1, 6],
    ["thunder", 34, 7],
  ]) {
    const file = `hit/3d_1_${spell}_spell2`;
    assert.ok(asset("art/" + file + ".mp3").length);
    assert.deepEqual(eventClips([kind, 0, 1, null, 2], source), [
      ["battle", file],
      hp,
    ]);
    assert.deepEqual(eventClips([kind, 0, 0, null, 2], source, false, true), [
      hp,
    ]);
  }
  assert.deepEqual(eventClips(["fire", 0, 1, null, 1], 41), [
    ["battle", "hit/3d_1_6_spell2"],
    hp,
  ]);
  assert.deepEqual(eventClips(["thunder", 2, 1, null, 3], 30), [
    ["battle", "hit/3d_1_7_spell2"],
    hp,
  ]);
  for (const source of [21, 22])
    assert.deepEqual(eventClips(["damage", 1, 0, null, 1], source), [hp]);
  assert.deepEqual(eventClips(["damage", 1, 0, null, 1], 23), [
    ["battle", "hit/3d_1_level1_1"],
    hp,
  ]);
});

test("pending Slash survives silent decisions and seeks without mistaking Spear materials for attacks", () => {
  assert.equal(pendingSource({ decision: 0, actor: 1, active: 0 }, 33), 33);
  assert.equal(
    pendingSource({ decision: 0, actor: 0, active: 0, public: [] }, 23),
    undefined,
  );
  assert.equal(pendingSource({ decision: 12 }), 1);
  assert.equal(pendingSource({ decision: 7, context: [[10, 0, 23]] }, 1), 23);
  assert.equal(pendingSource({ decision: 18, remaining: 23 }, 1), 23);
  assert.equal(pendingSource({ decision: 18, remaining: 0 }, 21), 1);
});

test("Guding activates only on a landed Slash against an empty hand", () => {
  for (const actor of [0, 1]) {
    const g = game(39, 0, actor);
    const hit = ["damage", 0, 1, null, 2];
    assert.deepEqual(cues(g, play(1), { card: 1 }), []);
    assert.deepEqual(cues(g, hit, { card: 23 }), []);
    const active = cues(g, hit, { card: 1 });
    assert.deepEqual(active, [{ id: 39, seat: 0 }]);
    assert.equal(activationSound(active[0], 0), "gear/3d_86_spell3");
    assert.deepEqual(cues(g, ["fire", 0, 0, null, 2], { card: 33 }), []);
    g.players[1].hand = 1;
    assert.deepEqual(cues(g, hit, { card: 1 }), []);
  }
});

test("visible activation and judgment distinguish weapon from armor even with a hidden prompt", () => {
  const g = game(15, 4, 1);
  const activation = ["activate", 1, 1, null, 0];
  g.public.push([5, 1, 16, 0, 0, 0, 0]);
  assert.deepEqual(
    cues(g, activation, {}, { events: [activation, ["judge", 1, 1]] }),
    [{ id: 4, seat: 1 }],
  );
  assert.deepEqual(cues(g, activation), [{ id: 16, seat: 1 }]);
  assert.deepEqual(cues(g, ["activate", 0, 1]), [{ id: 15, seat: 0 }]);
  assert.deepEqual(cues(g, ["judge", 1, 1]), []);
  assert.deepEqual(cues(g, ["respond", 1, 1, [0, 0, 2]]), []);
});

test("armor, bypass and consecutive attacks apply to the right seat", () => {
  for (const actor of [0, 1]) {
    assert.deepEqual(cues(game(13, 32, actor), play(1)), [{ id: 13, seat: 0 }]);
    assert.deepEqual(cues(game(11, 32, actor), play(1), { slashes: 2 }), [
      { id: 11, seat: 0 },
      { id: 32, seat: 1 },
    ]);
    assert.deepEqual(
      cues(game(11, 32, actor), play(1, 0, 1, 4), { slashes: 1 }),
      [],
    );
    assert.deepEqual(
      cues(game(39, 37, actor), ["damage", 0, 1, null, 1], { card: 1 }),
      [
        { id: 39, seat: 0 },
        { id: 37, seat: 1 },
      ],
    );
  }
});

test("Vine waits for the complete nullification chain, including a silent final pass", () => {
  for (const id of [21, 22])
    for (const count of [0, 1, 2]) {
      const g = game(0, 38);
      const state = {};
      const pending = { public: [[8, 0, id]] };
      assert.deepEqual(cues(g, play(id), state), []);
      for (let i = 0; i < count; i++) {
        assert.equal(resolvedArmor(pending, state), undefined);
        cues(g, ["respond", i, i, [0, 0, 28]], state);
      }
      assert.deepEqual(
        resolvedArmor(g, state),
        count === 1 ? undefined : { id: 38, seat: 1 },
      );
      assert.equal(resolvedArmor(g, state), undefined);
    }
});

test("a fan conversion replaces normal Vine immunity with its burn animation", () => {
  const g = game(40, 38);
  for (const convert of [true, false]) {
    const state = { card: 1 };
    assert.deepEqual(cues(g, play(1), state), []);
    assert.equal(resolvedArmor({ public: [[8, 0, 1]] }, state), undefined);
    if (convert) {
      assert.deepEqual(cues(g, ["activate", 0, 0], state), [
        { id: 40, seat: 0 },
      ]);
      assert.deepEqual(cues(g, ["fire", 0, 1, null, 2], state), [
        { id: 38, seat: 1, burn: true },
      ]);
    }
    assert.deepEqual(
      resolvedArmor(g, state),
      convert ? undefined : { id: 38, seat: 1 },
    );
  }
});
