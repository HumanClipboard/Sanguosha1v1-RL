import test from "node:test";
import assert from "node:assert/strict";
import {
  blankGroups,
  experimentName,
  experimentTag,
  formatModelId,
  initialLineup,
  latestLineup,
  modelContext,
  modelLabel,
  modelName,
  modelOptionLabel,
  modelRound,
  pairLabel,
  pairOptionLabel,
  resolveModels,
  strategyReady,
  supports,
} from "../src/tableCatalog.ts";

const run = "sunjian_1226_123456";
const hero = "sunjian";
const latest = { hero, id: run + "@106", name: run, version: 106 };
const best = {
  hero,
  id: run + "~8-0@50",
  version: 50,
  anchor: 0,
  name: run + " · 8 血最佳 100.0% · 白板 #0",
};
const gan = { hero: "shenganning", id: "gan@500", name: "gan", version: 500 };
const models = [gan, latest, best];

test("只标注本地实际保存的策略，切换轮次仍跟随同一实验", () => {
  const local = { ...latest, local: true };
  assert.match(modelOptionLabel(local, hero, true), /第 106 轮 · 本地/);
  assert.match(pairOptionLabel(local), /第 106 轮 · 本地/);
  assert.doesNotMatch(pairOptionLabel(best), /本地/);
  assert.equal(resolveModels([local], { hero, run: run + "@90" }).run, local.id);
});

test("实战结果显示实际加载轮次，刷新列表后保持原结果和冻结对手", () => {
  const mirror = { ...latest, rival: hero };
  assert.equal(formatModelId([mirror], run + "@52", hero, false, 87), "孙坚（对手） · 第 87 轮");
  assert.equal(formatModelId([], run + "@52", hero, true, 0), "孙坚 · 12/26 12:34:56 · 第 0 轮");
  assert.equal(formatModelId(models, best.id, null, false, 50), "白板 · 第 0 轮");
});

test("联合模型可供训练池中的任意武将使用", () => {
  const shared = {...latest, rival: "wuluxun", heroes: ["sunjian", "wuluxun", "shenganning"]};
  assert.equal(supports(shared, "shenganning"), true);
  assert.equal(supports(shared, "wuzhugeliang"), false);
  assert.equal(supports(shared, null), false);
  assert.match(modelContext(shared, "shenganning"), /3 名武将联合训练/);
  const result = resolveModels([shared], {hero: "shenganning", rival: "wuluxun"});
  assert.equal(result.run, shared.id);
  assert.equal(result.opponent, shared.id);
});

test("牌桌和训练页使用同一名称，最佳组合保留评估信息", () => {
  assert.equal(experimentName(run), "孙坚 · 12/26 12:34:56");
  assert.equal(modelName(latest), "孙坚 · 12/26 12:34:56");
  assert.equal(
    modelName(best),
    "孙坚 · 12/26 12:34:56 · 8 血最佳 100.0% · 白板 #0",
  );
  assert.equal(experimentName("my_run"), "my_run");
});

test("白板按对练武将分组，双方默认各选最近发布的兼容模型", () => {
  assert.deepEqual(blankGroups(models, hero), [
    { hero, models: [latest, best] },
    { hero: gan.hero, models: [gan] },
  ]);
  for (const m of [latest, gan]) {
    assert.deepEqual(resolveModels(models, { hero: m.hero, rival: null }), {
      run: m.id,
      opponent: gan.id,
      watch: true,
    });
  }
  assert.deepEqual(resolveModels([gan, best], { hero, rival: null }), {
    run: undefined,
    opponent: gan.id,
    watch: true,
  });
});

test("刷新跟随发布轮次，保留手动、随机、最佳和跨组白板选择", () => {
  assert.deepEqual(
    resolveModels(models, { hero, rival: null, run: run + "@52", opponent: gan.id }),
    { run: latest.id, opponent: gan.id, watch: true },
  );
  assert.deepEqual(
    resolveModels(models, { hero, rival: null, run: "", watch: true, opponent: best.id }),
    { run: "", opponent: best.id, watch: true },
  );
  assert.deepEqual(
    resolveModels(models, { hero, rival: null, watch: false, opponent: "" }),
    { run: latest.id, opponent: "", watch: false },
  );
  assert.deepEqual(resolveModels([], { hero }), {
    run: undefined,
    opponent: undefined,
    watch: true,
  });
});

test("武将单挑可以交换两个已发布角色，白板不会占用武将位置", () => {
  const hero = "wuzhugeliang",
    rival = "wuluxun";
  const pair = { id: "duel@37", hero, rival, name: "duel", version: 37 };
  const list = [latest, gan, pair];
  assert.equal(supports(pair, null), false);
  assert.equal(supports(gan, rival), false);
  assert.deepEqual(resolveModels(list, { hero, rival }), {
    run: pair.id,
    opponent: pair.id,
    watch: true,
  });
  assert.deepEqual(resolveModels(list, { hero: rival, rival: hero }), {
    run: pair.id,
    opponent: pair.id,
    watch: true,
  });
  assert.equal(resolveModels(list, { hero, rival: null }).opponent, latest.id);
  assert.equal(modelRound({ ...pair, anchor: 17 }, rival, true), 17);
  assert.equal(modelRound({ ...pair, anchor: 17 }, hero, false), 37);
  assert.equal(
    experimentName("wuzhugeliang_vs_wuluxun_1226_123456"),
    "武诸葛亮 对 武陆逊 · 12/26 12:34:56",
  );
});

test("按发布时间逐方匹配，跨实验不比较轮数，旧组合和最佳记录不抢占最新版本", () => {
  const duel = { hero: "wuzhugeliang", rival: "wuluxun", id: "duel@22", version: 22 };
  const newest = { ...duel, hero: "sunjian", id: "new@2", version: 2 };
  const list = [newest, { ...duel, anchor: 1, id: "best@99" }, duel];
  assert.deepEqual(latestLineup(list), { hero: "sunjian", rival: "wuluxun" });
  assert.deepEqual(resolveModels(list, { hero: duel.hero, rival: duel.rival }), {
    run: duel.id, opponent: newest.id, watch: true,
  });
  assert.equal(resolveModels(list, { hero: duel.rival }).run, newest.id);
  assert.equal(resolveModels(list, { rival: null }).opponent, undefined);
  assert.equal(resolveModels(list, { hero: duel.rival, run: "" }).run, "");
  assert.equal(resolveModels(list, { hero: duel.rival, run: duel.id }).run, duel.id);
  assert.equal(pairLabel(duel), "武诸葛亮 · 第 22 轮 / 武陆逊 · 第 22 轮");
  assert.equal(modelLabel({ ...duel, anchor: 0 }, duel.rival, true), "武陆逊 · 第 0 轮");
  const mirror = { ...duel, rival: duel.hero, anchor: 5 };
  assert.equal(modelLabel(mirror, duel.hero, false), "武诸葛亮（对手） · 第 5 轮");
  assert.equal(modelLabel(mirror, duel.hero, true), "武诸葛亮（出战） · 第 22 轮");
});

test("模型读取中或缺失时不静默使用随机策略，明确选随机则无需等待", () => {
  assert.equal(strategyReady(models, undefined, false), false);
  assert.equal(strategyReady(models, "missing@8", false), false);
  assert.equal(strategyReady(models, latest.id, true), false);
  assert.equal(strategyReady(models, latest.id, false), true);
  assert.equal(strategyReady([], "", true), true);
  assert.equal(latestLineup([]), undefined);
});

test("通用实验名解析与中文模型选项展示不暴露原始后端名", () => {
  assert.equal(
    experimentName("wuzhugeliang_vs_wuluxun_v3_1226_r1"),
    "武诸葛亮 对 武陆逊 · 12/26 v3 R1",
  );
  assert.equal(experimentTag("wuzhugeliang_vs_wuluxun_v3_1226_r1"), "12/26 v3 R1");
  assert.equal(experimentName("wuluxun_1226_r2"), "武陆逊 · 12/26 R2");
  // 非武将前缀的自定义目录名仍通过结构化字段补全中文武将对阵
  assert.equal(modelName(gan), "神甘宁 对 白板 · gan");
  const duelModel = {
    id: "wuzhugeliang_vs_wuluxun_v3_1226_r1@96",
    name: "wuzhugeliang_vs_wuluxun_v3_1226_r1",
    version: 96,
    hero: "wuzhugeliang",
    rival: "wuluxun",
  };
  assert.equal(modelContext(duelModel, "wuzhugeliang"), "对 武陆逊 · 12/26 v3 R1");
  assert.equal(
    modelOptionLabel(duelModel, "wuzhugeliang", true),
    "武诸葛亮 · 第 96 轮（对 武陆逊 · 12/26 v3 R1）",
  );
  assert.equal(
    pairOptionLabel(duelModel),
    "武诸葛亮 对 武陆逊 · 第 96 轮（12/26 v3 R1）",
  );
  assert.equal(
    formatModelId([duelModel], duelModel.id, "wuluxun", false),
    "武陆逊 · 第 96 轮",
  );
  assert.equal(
    formatModelId([], "wuzhugeliang_vs_wuluxun_v3_1226_r1@12", "wuzhugeliang", true),
    "武诸葛亮 对 武陆逊 · 12/26 v3 R1 · 第 12 轮",
  );
  const mirror = {
    id: "wuzhugeliang_vs_wuzhugeliang_1226_r1@10",
    name: "wuzhugeliang_vs_wuzhugeliang_1226_r1",
    version: 10,
    anchor: 6,
    hero: "wuzhugeliang",
    rival: "wuzhugeliang",
  };
  assert.equal(modelContext(mirror, "wuzhugeliang"), "镜像对练 · 12/26 R1");
  assert.equal(
    pairOptionLabel(mirror),
    "武诸葛亮 #10 对 武诸葛亮 #6（12/26 R1）",
  );
  assert.equal(
    modelContext(best, "sunjian"),
    "8 血最佳 100.0% · 白板 #0 · 12/26 12:34:56",
  );
});

test("默认阵容优先落到最新可用模型，避免旧缓存停在无模型阵容", () => {
  const duelModel = {
    id: "wuzhugeliang_vs_wuluxun_v3_1226_r1@96",
    name: "wuzhugeliang_vs_wuluxun_v3_1226_r1",
    version: 96,
    hero: "wuzhugeliang",
    rival: "wuluxun",
  };
  // 无缓存时直接选最新模型
  assert.deepEqual(initialLineup([duelModel]), {
    hero: "wuzhugeliang",
    rival: "wuluxun",
  });
  // 旧缓存阵容无任何可用模型时自动切换到最新模型阵容
  assert.deepEqual(
    initialLineup([duelModel], { hero: "sunjian", rival: null, hp: 10000 }),
    { hero: "wuzhugeliang", rival: "wuluxun" },
  );
  // 旧缓存阵容仍有可用模型时予以保留
  assert.deepEqual(
    initialLineup([duelModel, latest], { hero: "sunjian", rival: null, hp: 8 }),
    { hero: "sunjian", rival: null, hp: 8 },
  );
  // 离线无模型时保留旧缓存
  assert.deepEqual(
    initialLineup([], { hero: "sunjian", rival: null, hp: 8 }),
    { hero: "sunjian", rival: null, hp: 8 },
  );
});

test("反向最佳保持武将顺序并给第二个网络显示候选轮次", () => {
  const rev = { ...best, rival: "shenganning", anchor: 50, version: 100,
    candidate_role: 1, id: run + "~r3-50@100", name: run + " · 神甘宁反向最佳 70.0%" };
  assert.equal(modelRound(rev, hero, true), 50);
  assert.equal(modelRound(rev, hero, false), 50);
  assert.equal(modelRound(rev, rev.rival, true), 100);
  assert.equal(modelRound(rev, rev.rival, false), 100);
  assert.match(pairOptionLabel(rev), /孙坚 #50 对 神甘宁 #100/);
  const mirror = { ...rev, rival: hero };
  assert.equal(modelRound(mirror, hero, true), 50);
  assert.equal(modelRound(mirror, hero, false), 100);
  const next = { ...rev, version: 150, id: run + "~r3-50@150" };
  const fwd = { ...rev, candidate_role: 0, id: run + "~3-50@100" };
  assert.equal(resolveModels([fwd, next], { hero, run: rev.id }).run, next.id);
});
