import assert from "node:assert/strict";
import test from "node:test";
import {
  findPendingReplacedEquips,
  installPublicCard,
  removeDiscardedPublic,
  removeReplacedEquip,
  transferPublicEquip,
} from "../src/publicZone.ts";

// Card format: [zone, side, kind, suit, rank, ?, slot, ...]
// zone: 5=equip, 6=judge, 8=table; side: 1=actor, 2=other
const eq = (side, kind, suit, rank, slot) => [5, side, kind, suit, rank, 0, slot];
const judge = (side, kind, suit, rank) => [6, side, kind, suit, rank, 0, 0];
const tbl = (kind, suit, rank) => [8, 0, kind, suit, rank, 0, 0];

test("removeDiscardedPublic removes discarded equip and judge cards across actor switches", () => {
  const ownArmor = eq(1, 32, 2, 2, 1); // Renwangdun
  const foeWeapon = eq(2, 11, 1, 1, 0); // Zhuge
  const foeJudge = judge(2, 29, 3, 6); // Lebu
  const before = [ownArmor, foeWeapon, foeJudge];

  // Actor switches from 0 to 1, so seat 0 becomes side 2 and seat 1 becomes side 1.
  const after = [eq(1, 11, 1, 1, 0), judge(1, 29, 3, 6)];
  const r1 = removeDiscardedPublic(before, 0, after, 1, 0, [0, 0, 32, 2, 2]);
  assert.equal(r1.removed, ownArmor);
  assert.deepEqual(r1.nextPublic, [foeWeapon, foeJudge]);

  // Discard opponent weapon and judge card with the same beforeActor=0.
  const after2 = [];
  const r2 = removeDiscardedPublic(r1.nextPublic, 0, after2, 1, 1, [0, 0, 11, 1, 1]);
  assert.equal(r2.removed, foeWeapon);
  assert.deepEqual(r2.nextPublic, [foeJudge]);

  const r3 = removeDiscardedPublic(r2.nextPublic, 0, after2, 1, 1, [0, 0, 29, 3, 6]);
  assert.equal(r3.removed, foeJudge);
  assert.deepEqual(r3.nextPublic, []);
});

test("removeDiscardedPublic preserves equipped copy when identical hand card is discarded", () => {
  const equipped = eq(1, 4, 1, 2, 1); // Bagua
  const before = [equipped];
  const after = [eq(1, 4, 1, 2, 1)];

  const res = removeDiscardedPublic(before, 0, after, 0, 0, [0, 0, 4, 1, 2]);
  assert.equal(res.removed, undefined);
  assert.equal(res.nextPublic, before);
});

test("removeDiscardedPublic handles batch discard of equip plus identical-face hand copy", () => {
  const equipped = eq(1, 4, 1, 2, 1);
  const other = eq(1, 11, 1, 1, 0);
  const before = [equipped, other];
  const after = [eq(1, 11, 1, 1, 0)];

  const first = removeDiscardedPublic(before, 0, after, 0, 0, [0, 0, 4, 1, 2]);
  assert.equal(first.removed, equipped);
  assert.deepEqual(first.nextPublic, [other]);

  // Second identical-face card in the same batch must fall through to hand.
  const second = removeDiscardedPublic(first.nextPublic, 0, after, 0, 0, [0, 0, 4, 1, 2]);
  assert.equal(second.removed, undefined);
  assert.deepEqual(second.nextPublic, [other]);
});

test("removeReplacedEquip removes old slot card immediately on install and defers while on table", () => {
  const oldArmor = eq(1, 37, 2, 1, 1); // Baiyin
  const newArmorCard = [0, 0, 32, 2, 2]; // Renwangdun
  const before = [oldArmor];

  // Installed immediately in this step.
  const afterInstalled = [eq(1, 32, 2, 2, 1)];
  const rep = removeReplacedEquip(before, 0, afterInstalled, 0, 0, newArmorCard);
  assert.equal(rep.replaced, oldArmor);
  assert.deepEqual(rep.nextPublic, []);

  // Same-face copy replacement (Zhizhe): installed and no longer on table.
  const sameFaceAfter = [eq(1, 37, 2, 1, 1)];
  const sameRep = removeReplacedEquip(before, 0, sameFaceAfter, 0, 0, [0, 0, 37, 2, 1]);
  assert.equal(sameRep.replaced, oldArmor);
  assert.deepEqual(sameRep.nextPublic, []);

  // Paused on table (e.g. Qingshi / Zhangcai): must NOT remove old equipment yet.
  const pausedAfter = [eq(1, 37, 2, 1, 1), tbl(32, 2, 2)];
  const deferred = removeReplacedEquip(before, 0, pausedAfter, 0, 0, newArmorCard);
  assert.equal(deferred.replaced, undefined);
  assert.equal(deferred.nextPublic, before);
});

test("findPendingReplacedEquips catches delayed replacements and ignores pure removals", () => {
  const oldArmor = eq(1, 37, 2, 1, 1); // Baiyin
  const oldWeapon = eq(1, 11, 1, 1, 0); // Zhuge (discarded/removed)
  const before = [oldArmor, oldWeapon, tbl(32, 2, 2)];
  const after = [eq(1, 32, 2, 2, 1)];

  const pending = findPendingReplacedEquips(before, 0, after, 0, before);
  assert.deepEqual(pending, [{ owner: 0, replaced: oldArmor }]);

  // Same-face copy leaving table zone 8 into slot 1.
  const beforeCopy = [oldArmor, tbl(37, 2, 1)];
  const afterCopy = [eq(2, 37, 2, 1, 1)]; // actor switched 0 -> 1
  const pendingCopy = findPendingReplacedEquips(beforeCopy, 0, afterCopy, 1, beforeCopy);
  assert.deepEqual(pendingCopy, [{ owner: 0, replaced: oldArmor }]);
});

test("transferPublicEquip moves Muniu to the opposite side", () => {
  const muniu = eq(1, 44, 4, 5, 4);
  const res = transferPublicEquip([muniu], 0, 0, 1, 4);
  assert.equal(res.moved, muniu);
  assert.deepEqual(res.nextPublic, [eq(2, 44, 4, 5, 4)]);
  assert.equal(muniu[1], 1);
});

test("installPublicCard maps actor side and replaces or deduplicates slots", () => {
  const current = [eq(1, 11, 1, 1, 0), judge(2, 29, 3, 6)];
  // afterActor = 1, incoming card is side 2 (seat 0 = beforeActor's side 1) weapon 13.
  const replaced = installPublicCard(current, 0, eq(2, 13, 1, 6, 0), 1);
  assert.deepEqual(replaced, [judge(2, 29, 3, 6), eq(1, 13, 1, 6, 0)]);

  // Adding duplicate judge card (seat 1 = afterActor's side 1) is a no-op.
  const dedup = installPublicCard(replaced, 0, judge(1, 29, 3, 6), 1);
  assert.equal(dedup, replaced);

  // Adding a new judge card appends with mapped side.
  const added = installPublicCard(replaced, 0, judge(1, 43, 1, 10), 1);
  assert.deepEqual(added, [
    judge(2, 29, 3, 6),
    eq(1, 13, 1, 6, 0),
    judge(2, 43, 1, 10),
  ]);
});
