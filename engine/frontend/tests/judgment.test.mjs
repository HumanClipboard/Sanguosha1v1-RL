import assert from "node:assert/strict";
import test from "node:test";
import { existsSync } from "node:fs";
import { delayedClip, judgments, succeeds } from "../src/judgment.ts";

const card = (suit, rank) => [0, 0, 1, suit, rank];
const reveal = (suit, rank = 5) => ["judge", 1, 1, card(suit, rank), 0];
const before = {
  actor: 0,
  active: 1,
  public: [
    [6, 2, 29],
    [6, 2, 43],
    [8, 0, 30],
  ],
};
const after = { actor: 1, active: 1, public: [] };
const read = (a, b, events) => {
  const outcomes = judgments(a, { ...b, events });
  return events.filter((e) => e[0] === "judge").map((e) => outcomes.get(e));
};

test("public suit codes and lightning rank boundaries", () => {
  for (const [kind, pass] of [
    [4, [3, 4]],
    [29, [1, 2, 4]],
    [43, [1, 3, 4]],
  ]) {
    for (let suit = 1; suit <= 4; suit++)
      assert.equal(succeeds(kind, card(suit, 5)), pass.includes(suit));
  }
  for (let rank = 1; rank <= 13; rank++) {
    assert.equal(succeeds(30, card(1, rank)), rank >= 2 && rank <= 9);
    assert.equal(succeeds(30, card(2, rank)), false);
  }
});

test("resolved trick precedes the reversed judge stack, then another prompt", () => {
  const events = [reveal(2), reveal(2)];
  assert.deepEqual(read(before, { ...after, public: [[8, 0, 29]] }, events), [
    { kind: 30, success: false },
    { kind: 43, success: false },
  ]);
});

test("canceled first trick has no judgment, even if the decision maker changes", () => {
  assert.deepEqual(read(before, after, [reveal(3), reveal(3)]), [
    { kind: 43, success: true },
    { kind: 29, success: false },
  ]);
  assert.deepEqual(read(before, after, []), []);
});

test("armor activation uses the red reveal independently of a delayed trick", () => {
  assert.deepEqual(
    read(before, after, [["activate", 1, 1, null, 0], reveal(4)]),
    [{ kind: 4, success: true }],
  );
});

test("a delayed card entering the judge area or changing seats does not reveal a judgment", () => {
  for (const id of [29, 30, 43]) {
    const placed = { ...after, public: [[6, 1, id]] };
    assert.deepEqual(read(after, placed, [["play", 0, 1, [0, 0, id], 0]]), []);
    for (const classic of [true, false]) {
      const path = delayedClip(id, classic);
      for (const ext of [".sk", ".png"])
        assert.ok(
          existsSync(
            new URL("../public/table/fx/" + path + ext, import.meta.url),
          ),
        );
    }
  }
  const waiting = { ...before, public: [[8, 0, 30]] };
  const moved = { ...after, public: [[6, 2, 30]] };
  assert.deepEqual(read(waiting, moved, []), []);
  assert.deepEqual(read(waiting, moved, [reveal(1, 10)]), [
    { kind: 30, success: false },
  ]);
  assert.deepEqual(read(waiting, after, [reveal(1, 7)]), [
    { kind: 30, success: true },
  ]);
  assert.equal(delayedClip(4, false), undefined);
});

test("two successive tricks use their own outcomes even if the revealed face is another trick", () => {
  const queued = {
    ...before,
    public: [
      [6, 2, 29],
      [6, 2, 43],
    ],
  };
  const second = ["judge", 1, 1, [0, 0, 29, 3, 6], 0];
  assert.deepEqual(
    read(queued, after, [["turn", 1, 1, null, 2], reveal(4, 7), second]),
    [
      { kind: 43, success: true },
      { kind: 29, success: false },
    ],
  );
});
