import { existsSync } from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import { heroTitle, heroIds, namedHeroes, profile } from "../src/heroes.ts";

test("固定 4 血白板可选且不改变全武将联合训练范围", () => {
  assert.ok(heroIds.includes("blank4"));
  assert.ok(!namedHeroes.includes("blank4"));
  const { hp, max, skills, general } = profile("blank4");
  assert.deepEqual([hp, max, skills, general], [4, 4, [], "Blank"]);
});

test("武将选择和形象来自同一份目录", () => {
  assert.equal(heroTitle("shenganning"), "神甘宁 3/6");
  for (const id of heroIds) {
    const hero = profile(id);
    assert.ok(hero.skins[0].portrait);
    assert.ok(hero.name && hero.max >= hero.hp && hero.hp > 0);
  }
});

test("新服武将的体力、技能和原画", () => {
  assert.equal(heroTitle("wuzhugeliang"), "武诸葛亮 4/7");
  assert.equal(heroTitle("wuluxun"), "武陆逊 3/3");
  assert.deepEqual(profile("wuzhugeliang").skills, [
    "Jincui",
    "Qingshi",
    "Zhizhe",
  ]);
  assert.deepEqual(profile("wuluxun").skills, [
    "Xiongmu",
    "Zhangcai",
    "Ruxian",
  ]);
  for (const hero of heroIds)
    for (const skin of profile(hero).skins)
      assert.ok(
        existsSync(new URL("../public" + skin.portrait, import.meta.url)),
        skin.portrait,
      );
});

test("标准制衡与英姿使用固定四血，英姿沿用白板形象", () => {
  assert.equal(heroTitle("sunquan"), "标孙权 4/4");
  assert.equal(heroTitle("yingzi4"), "4血英姿 4/4");
  assert.deepEqual(profile("sunquan").skills, ["Zhiheng"]);
  const skin = profile("sunquan").skins[0];
  assert.equal(skin.portrait, "/art/sunquan.jpg");
  assert.equal(skin.voice, "sunquan");
  for (const file of ["zhiheng1", "zhiheng2", "jiuyuan1", "jiuyuan2", "die/sunquan"])
    assert.ok(existsSync(new URL("../public/art/" + file + ".mp3", import.meta.url)), file);
  assert.deepEqual(profile("yingzi4").skills, ["Yingzi"]);
  assert.equal(profile("yingzi4").skins[0].portrait, profile("blank4").skins[0].portrait);
});
