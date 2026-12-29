import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import {
  beliefWindow, firstDuelEvaluation, frozenTrend, graphWindow, modelVersion, pooledMetric, weightedEntropy,
} from "../src/lab/types.ts";

test("联合训练分方向绘制胜率，保留换座总计", () => {
  const score = win_rate => ({win_rate, games: 8, cutoffs: 0});
  const games = [{...score(.5), forward: score(.75), reverse: score(.25)},
    {...score(.625), forward: score(.75), reverse: score(.5)}];
  const trend = frozenTrend(games);
  assert.equal(trend[0].gate.win_rate, .75);
  assert.equal(trend[1].change, 0);
  assert.equal(trend[1].reverseChange, 25);
  assert.equal(games[0].win_rate, .5);
});

test("分组熵先按配置加权，退火系数读当轮，旧记录不补值", () => {
  const rows = [
    { roles: [{ samples: 100, entropy: 2 }] },
    { roles: [{ samples: 3, group_entropy: 1, inner_entropy: 2, entropy_coefficient: .01 }] },
    { roles: [{ samples: 1, group_entropy: 0, inner_entropy: 0, entropy_coefficient: .004 }] },
  ];
  assert.equal(weightedEntropy(rows[0].roles[0], .05), null);
  assert.equal(weightedEntropy(rows[1].roles[0], 0), 1);
  assert.equal(weightedEntropy(rows[1].roles[0], 1), 3);
  assert.ok(Math.abs(pooledMetric(rows, 2, 3, "weighted_entropy", 0, .05) - .825) < 1e-8);
  assert.equal(pooledMetric(rows, 2, 3, "entropy_coefficient", 0), .004);
  assert.equal(pooledMetric(rows, 2, 3, "weighted_entropy", 1, .05), null);
});

test("跨轮优势保留轮间差异，局长分组不重复加权", () => {
  const row = (n, mean) => ({ roles: [{ samples: n, adv_std: 0, ppo_buckets: {
    win: {n, adv_mean: mean, adv_std: 0}, loss: {n: 0}, draw: {n: 0},
    short: {n, adv_mean: 10, adv_std: 2},
  }}] });
  const rows = [row(1, 1), row(3, -1)];
  assert.equal(pooledMetric(rows, 1, 2, "adv_std", 0), Math.sqrt(.75));
  assert.equal(pooledMetric(rows, 1, 1, "adv_std", 0), 0);
});

test("猜牌按不确定计数加权，图命中按局面和批次分别计算", () => {
  const rows = [1, 3].map((n, i) => {
    const graphs = {calls: 2, hits: 1, rows: n, row_hit_rate: i};
    return { inference_graphs: graphs, roles: [{
      training_graphs: graphs, belief_samples: 512,
      belief: {face: {n, prior_nll: 1, nll: i, delta_nll: 1 - i, brier: i}, suit: {n: 0}},
    }] };
  });
  assert.deepEqual(beliefWindow(rows, 0, "face"), {n: 4, gain: .25, prior: 1, model: .75, brier: .75});
  assert.equal(beliefWindow(rows, 0, "suit"), null);
  assert.equal(beliefWindow(rows, 1, "rank"), null);
  assert.deepEqual(graphWindow(rows), {batches: .5, samples: .75});
  assert.equal(pooledMetric(rows, 1, 2, "training_graph_rows", 0), .75);
  assert.equal(pooledMetric(rows, 1, 2, "inference_graph_rows", 1), null);
  assert.equal(firstDuelEvaluation(50, 50), 100);
  assert.equal(firstDuelEvaluation(600, 600), 1100);
});

test("监控按实验协议展示参数，纯 PPO 不混入搜索项，旧版保留原始熵", async t => {
  const server = await createServer({
    configFile: false, server: {middlewareMode: true, hmr: false, watch: null},
    optimizeDeps: {noDiscovery: true},
  });
  t.after(() => server.close());
  const { Specs } = await server.ssrLoadModule("/src/lab/Setup.tsx");
  const { Trends, SideOverview } = await server.ssrLoadModule("/src/lab/Trends.tsx");
  const cfg = {hero: "wuzhugeliang", rival: "wuluxun", algorithm: "ppo", levels: [3],
    history: .4, entropy_inner: .05, entropy_final_ratio: .25, belief_weight: .02, aux_weight: .02, replay_rounds: 16};
  const old = {schema: "combat-search-3", train_schema: "terminal-ppo-6"};
  const current = {schema: "combat-search-4", train_schema: "terminal-ppo-7", view: 4};
  const html = (component, props) => renderToStaticMarkup(createElement(component, {cfg, ...props}));
  assert.equal(modelVersion(old), "v3");
  assert.equal(modelVersion(current), "v4");
  const rl = {...current, train_schema: "sgs-ppo-pfsp-1"};
  assert.equal(modelVersion(rl), "RL V1.2");
  const r2 = {...rl, train_schema: "sgs-ppo-pfsp-2"};
  assert.equal(modelVersion(r2), "RL V1.2 R2");
  const fixed = {...cfg, hero: "blank4", rival: "blank4", levels: [4], anchor_threshold: .85, anchor_streak: 2};
  assert.match(html(Specs, {live: r2, cfg: fixed}), /更换锚点所需胜率/);
  assert.doesNotMatch(html(Specs, {live: rl, cfg: fixed}), /更换锚点所需胜率/);
  const updated = html(Specs, {live: rl, cfg: {...cfg, layers: 6, heads: 6, critic_layers: 4, lr: .00015}});
  assert.match(updated, /Actor 层数/);
  assert.match(updated, /Critic 学习率/);
  assert.doesNotMatch(updated, /组内熵权重|价值裁剪|监督回放窗口/);
  assert.doesNotMatch(html(Specs, {live: old}), /组内熵权重|手牌推断损失|结束时熵系数/);
  assert.match(html(Specs, {live: current}), /联合牌面/);
  assert.match(html(Specs, {live: current}), /手牌推断损失/);
  assert.doesNotMatch(html(Specs, {cfg: {...cfg, algorithm: "search"}, live: current}), /手牌推断损失|熵系数/);
  const metric = {samples: 5, terminal_mse: .8, entropy: 1.2, aux_hand_ce: .5};
  const row = {version: 1, mode: "ppo", hp: 3, wins: 1, games: 2, time: 100, by_hp: {}, roles: [metric, metric]};
  const legacy = html(Trends, {rows: [row]});
  assert.doesNotMatch(legacy, /v4 训练诊断|模拟增益|加权熵|训练图命中/);
  const m = {...metric, group_entropy: 1, inner_entropy: .2, entropy_coefficient: .01,
    belief_samples: 5, belief: {face: {n: 10, delta_nll: .003}}, training_graphs: {calls: 1, hits: 0}};
  const rows = [{...row, roles: [m, {samples: 0}], decisions: {rescue_one: [0, 2], rescue_many: [1, 2]}}];
  const chart = html(Trends, {rows});
  assert.match(chart, /v4 训练诊断/);
  assert.match(chart, /\+0\.00300/);
  assert.match(chart, /训练图命中率（按样本）/);
  assert.doesNotMatch(chart, /模拟增益|蒸馏目标 KL|NaN/);
  const side = html(SideOverview, {rows});
  assert.match(side, /加权熵/);
  assert.match(side, /单桃/);
  assert.match(side, /多桃/);
  assert.doesNotMatch(side, /蒸馏覆盖|新标签与复用/);
});
