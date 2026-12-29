import assert from "node:assert/strict";
import test from "node:test";
import { createServer as httpServer } from "node:http";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import {
  availableSeries,
  beliefGain,
  beliefStats,
  computeRollingSeries,
  cutoffRate,
  historyRoleMatches,
  matches,
  roundRoleRates,
  mergeRows,
  selfPlayRoleMatches,
  series,
  shared,
  terminalRatio,
  totals,
} from "../src/lab/ppoMetrics.ts";

const score = (wins, losses, draws = 0, cutoffs = 0) => ({
  wins,
  losses,
  draws,
  cutoffs,
  games: wins + losses + draws,
});
test("round rates use learner role for history and reverse both seat and result for the rival", () => {
  const row = {
    by_history: [score(18, 24), score(7, 24)],
    self_play_seats: [score(51, 103), score(17, 122)],
  };
  const a = roundRoleRates(row, 0);
  const b = roundRoleRates(row, 1);
  assert.deepEqual([a.history.rate, a.first.rate, a.second.rate], [18 / 42, 51 / 154, 17 / 139]);
  assert.deepEqual([b.history.rate, b.first.rate, b.second.rate], [24 / 31, 122 / 139, 103 / 154]);
  const sparse = roundRoleRates({ self_play_seats: [score(1, 2, 1, 9)] }, 1);
  assert.equal(sparse.history.rate, null);
  assert.equal(sparse.first.rate, null);
  assert.equal(sparse.second.rate, 2 / 4);
});

const round = {
  ...score(18, 20, 2),
  time: 1700000000,
  version: 1,
  hp: 4,
  next_hp: 4,
  by_hp: {},
  mode: "ppo",
  by_history: [score(7, 3, 1, 2), score(6, 2, 1, 3)],
  self_play_seats: [score(4, 6), score(1, 9)],
  samples: 80,
  terminal_samples: 20,
  mean_turns: 14,
  seconds: 40.01,
  sample_rate: 2,
  engine_s: 1,
  rollout_s: 10,
  optimize_s: 30,
  prefetch: true,
  encoding_s: 12,
  encoding_wait_s: 2,
  eval_s: 0.00001,
  evaluation: null,
  roles: [
    {
      samples: 20,
      kl: 0,
      entropy: 0.5,
      value_loss: 2,
      policy_steps: 4,
      grad_norm: 0.4,
      critic_grad_norm: 1.2,
      belief: { rank: { n: 25, prior_nll: 0.8, nll: 0.3, delta_nll: 0.5 } },
    },
    {
      samples: 60,
      kl: 0.04,
      entropy: 0.9,
      value_loss: 4,
      policy_steps: 4,
      grad_norm: 0.4,
      critic_grad_norm: 1.2,
      belief: { rank: { n: 75, prior_nll: 0.7, nll: 0.6, delta_nll: 0.1 } },
    },
  ],
};

test("胜率翻转第二个角色，平局进分母，截断单列", () => {
  assert.deepEqual(matches([round], "by_history"), {
    wins: 9,
    losses: 9,
    games: 20,
    draws: 2,
    cutoffs: 5,
    rate: 0.45,
  });
  assert.equal(matches([round], "self_play_seats").rate, 0.65);
  assert.equal(matches([], "by_history").rate, null);
  const noWins = { ...round, by_history: [score(0, 4), score(3, 0)] };
  assert.equal(matches([noWins], "by_history").rate, 0);
  assert.equal(matches([round, noWins], "by_history").rate, 9 / 27);
});

test("同一模型的两个角色按样本数合并，各优化步骤仅计一次", () => {
  assert.equal(shared([round], "value_loss"), 3.5);
  assert.equal(shared([round], "kl"), 0.03);
  assert.equal(shared([round], "entropy"), 0.8);
  assert.equal(beliefGain([round], "rank"), 0.2);
  assert.equal(beliefGain([round], "suit"), null);
  const rs = beliefStats([round], "rank");
  assert.equal(rs.n, 100);
  assert.ok(Math.abs(rs.prior - 0.725) < 1e-12);
  assert.ok(Math.abs(rs.model - 0.525) < 1e-12);
  assert.equal(totals([round, round]).steps, 8);
  assert.equal(shared([{ roles: [{ samples: 0 }, { samples: 5, entropy: 0 }] }], "entropy"), 0);
  assert.equal(shared([{ roles: [{ samples: 0 }, { samples: 5, entropy: NaN }] }], "entropy"), null);
});

test("mergeRows、截断率、终局样本比与加权滑动平均边界", () => {
  const merged = mergeRows(
    [{ ...round, version: 3, samples: 10 }, { ...round, version: 1, samples: 10 }],
    [{ ...round, version: 2, samples: 20 }, { ...round, version: 3, samples: 99 }],
  );
  assert.deepEqual(
    merged.map((r) => [r.version, r.samples]),
    [
      [1, 10],
      [2, 20],
      [3, 99],
    ],
  );
  assert.equal(cutoffRate(95, 5), 0.05);
  assert.equal(cutoffRate(0, 0), null);
  assert.equal(terminalRatio([round, { ...round, samples: 120, terminal_samples: 60 }]), 0.4);

  const pfsp = series.find((s) => s.id === "pfsp_wr");
  const r1 = { ...round, version: 1, hp: 4, by_history: [score(1, 0), score(0, 0)] };
  const r2 = { ...round, version: 2, hp: 4, by_history: [score(0, 9), score(0, 0)] };
  // HP change resets the MA window so it never blends across curriculum tiers
  const r3 = { ...round, version: 3, hp: 3, by_history: [score(1, 1), score(0, 0)] };
  // Version gap resets the MA window
  const r5 = { ...round, version: 5, hp: 3, by_history: [score(4, 0), score(0, 0)] };
  const rolling = computeRollingSeries([r1, r2, r3, r5], pfsp, 5);
  assert.equal(rolling.raw[0], 1);
  assert.equal(rolling.smooth[0], 1);
  // Weighted by games: (1 + 0) / (1 + 9) = 0.1, NOT unweighted (1 + 0) / 2 = 0.5
  assert.equal(rolling.smooth[1], 0.1);
  assert.equal(rolling.smooth[2], 0.5);
  assert.equal(rolling.smooth[3], 1);
});

test("耗时不重复计算引擎与编码，当前没有评测时隐藏噪声", () => {
  const stats = totals([round]);
  assert.deepEqual(
    stats.phases.map((p) => [p.label, p.time]),
    [
      ["自博弈采集", 10],
      ["PPO 更新", 30],
    ],
  );
  assert.equal(stats.waiting, 2);
  assert.equal(stats.engine, 1);
  const withEval = totals([round, { ...round, evaluation: {}, seconds: 50, eval_s: 10, samples: 100 }]);
  assert.ok(Math.abs(withEval.throughput - 180 / 90.01) < 1e-12);
  assert.equal(withEval.phases.find((p) => p.label === "冻结评测").time, 5);
  const available = availableSeries([{ ...round, by_history: undefined, roles: [] }]).map((s) => s.id);
  assert.ok(available.includes("mirror_first_wr"));
  assert.ok(!available.includes("pfsp_wr"));
  assert.ok(!available.includes("kl"));
  assert.ok(!available.includes("role0_wr"));
  const asym = availableSeries(
    [{ ...round, by_learner: [score(3, 1), score(1, 3)] }],
    { isAsymmetric: true },
  ).map((s) => s.id);
  assert.ok(asym.includes("role0_wr"));
  assert.ok(asym.includes("role1_wr"));
});

test("白板监控仅显示共享策略数据，兼容首轮、多评测曲线与分页", async (t) => {
  const server = await createServer({
    configFile: false,
    server: { middlewareMode: true, hmr: { server: httpServer() }, watch: null },
    optimizeDeps: { noDiscovery: true },
  });
  t.after(() => server.close());
  const { PpoMonitor } = await server.ssrLoadModule("/src/lab/PpoMonitor.tsx");
  const cfg = {
    hero: "blank4",
    rival: "blank4",
    levels: [4],
    algorithm: "ppo",
    deck: "no-muniu",
    width: 192,
    layers: 6,
    critic_layers: 4,
    heads: 6,
    tables: 512,
    pool_size: 24,
    eval_every: 50,
    eval_pairs: 256,
    hours: 24,
    anchor_streak: 2,
    anchor_threshold: 0.65,
    lr: 0.00015,
  };
  const live = {
    schema: "combat-search-4",
    train_schema: "sgs-ppo-pfsp-2",
    version: 1,
    checkpoint: 1,
    elapsed: 20,
    total_samples: 80,
    status: "running",
    phase: "optimize",
    updates: [4, 8],
    course: { anchor: 0, due: 50 },
  };
  const draw = (rows, changes = {}, older = false, extra = {}) =>
    renderToStaticMarkup(
      createElement(PpoMonitor, {
        report: {
          config: cfg,
          name: "mirror",
          active: "mirror",
          gpu: { name: "NVIDIA GeForce RTX 4090", used: 3328, total: 24564, temp: 55, usage: 80 },
          live,
          rows,
          ...changes,
        },
        older,
        latest: () => {},
        ...extra,
      }),
    );
  const html = draw([round]);
  assert.match(html, /第 50 轮首次评测/);
  assert.match(html, /RTX 4090/);
  assert.match(html, /共享策略逐轮记录/);
  assert.match(html, /45.0%/);
  assert.match(html, /65.0%/);
  assert.match(html, /PPO 优化指标/);
  assert.match(html, /猜牌与辅助预测/);
  assert.match(html, /自博弈与历史池/);
  assert.match(html, /冻结评测/);
  assert.match(html, /平滑窗口/);
  assert.match(html, /显示范围/);
  assert.match(html, /系统与耗时分析/);
  assert.equal(html.match(/4血白板/g)?.length, 2);
  assert.doesNotMatch(
    html,
    /对历史策略胜率|v4 训练诊断|异常偏高|出桃|角色一|角色二|手牌校准|分层动作|图权重|NaN|Infinity|undefined|value="0.00"/,
  );
  const table = (config, row = round) =>
    draw([row], { config }).split('aria-label="共享策略逐轮记录"')[1].split("</table>")[0];
  const duel = { ...cfg, hero: "sunquan", rival: "yingzi4" };
  assert.match(table(duel), /标孙权胜率.*4血英姿胜率.*63.6%.*40.0%.*10.0%.*22.2%.*90.0%.*60.0%/s);
  const noHistory = table({ ...cfg, hero: "sunjian" }, { ...round, by_history: [] });
  assert.match(noHistory, /孙坚胜率.*4血白板胜率/s);
  assert.doesNotMatch(noHistory, /历史池/);
  for (const config of [cfg, { ...duel, hero_pool: ["sunquan", "yingzi4"] }]) {
    assert.doesNotMatch(table(config), /ppo-role-head/);
    assert.match(table(config), /历史池胜率.*自博弈先手胜率/s);
  }
  assert.match(draw([]), /首轮完成后/);
  assert.doesNotMatch(draw([]), /class="ppo-chart"|class="ppo-matrix"|class="rl-box ppo-rounds"|NaN|undefined/);
  const gate1 = { ...score(40, 20), hp: 4, candidate: 50, anchor: 0, win_rate: 4 / 6, elo: 1010 };
  const gate2 = { ...score(50, 10), hp: 4, candidate: 100, anchor: 0, win_rate: 5 / 6, elo: 1028 };
  const evaluated = draw(
    [{ ...round, version: 50, evaluation: gate1 }, { ...round, version: 100, evaluation: gate2, seconds: 50, eval_s: 10 }],
    {
      evaluations: [gate1, gate2],
      live: { ...live, version: 100, checkpoint: 100, course: { anchor: 0, due: 150, last: gate2 } },
    },
    true,
    { hasMore: true, onLoadMore: () => {} },
  );
  assert.match(evaluated, /冻结评测记录/);
  assert.match(evaluated, /83.3%/);
  assert.match(evaluated, /Elo 1,028/);
  assert.match(evaluated, /返回最新/);
  assert.match(evaluated, /加载更早 120 轮/);
  assert.match(evaluated, /下次第 #150 轮/);
  assert.doesNotMatch(evaluated, /NaN|Infinity|undefined/);

  // Per-role helpers and dual-line rolling series
  const rA = { ...round, version: 1, by_history: [score(7, 3), score(6, 2)], self_play_seats: [score(4, 6), score(1, 9)] };
  const rB = { ...round, version: 2, by_history: [score(1, 9), score(2, 8)], self_play_seats: [score(8, 2), score(3, 7)] };
  assert.equal(historyRoleMatches([rA], 0).rate, 7 / 10);
  assert.equal(historyRoleMatches([rA], 1).rate, 2 / 8);
  assert.equal(selfPlayRoleMatches([rA], 0, "all").rate, 5 / 20);
  assert.equal(selfPlayRoleMatches([rA], 1, "all").rate, 15 / 20);
  assert.equal(selfPlayRoleMatches([rA], 0, "first").rate, 4 / 10);
  assert.equal(selfPlayRoleMatches([rA], 0, "second").rate, 1 / 10);
  assert.equal(selfPlayRoleMatches([rA], 1, "first").rate, 9 / 10);
  assert.equal(selfPlayRoleMatches([rA], 1, "second").rate, 6 / 10);
  const dualSeries = availableSeries([rA, rB], { isAsymmetric: true, roleNames: ["标孙权", "4血英姿"] });
  const dualIds = dualSeries.map((s) => s.id);
  for (const id of ["pfsp_wr", "self_play_duel", "mirror_first_wr", "self_play_second_wr"]) {
    assert.ok(dualIds.includes(id), `expected ${id} in dual series`);
  }
  assert.ok(!dualIds.includes("role0_wr"));
  assert.ok(!dualIds.includes("role1_wr"));
  const pfspDual = dualSeries.find((s) => s.id === "pfsp_wr");
  const dualRoll = computeRollingSeries([rA, rB], pfspDual, 2);
  assert.deepEqual(dualRoll.raw, [7 / 10, 1 / 10]);
  assert.deepEqual(dualRoll.secondaryRaw, [2 / 8, 8 / 10]);
  assert.equal(dualRoll.smooth[1], (7 + 1) / 20);
  assert.equal(dualRoll.secondarySmooth[1], (2 + 8) / 18);

  // Named asymmetric 1v1 (sunquan vs yingzi4 and sunjian vs blank4)
  const gate1Split = { ...gate1, forward: { ...score(30, 10), win_rate: 0.75 }, reverse: { ...score(25, 15), win_rate: 0.625 } };
  const gate2Split = { ...gate2, forward: { ...score(34, 6), win_rate: 0.85 }, reverse: { ...score(30, 10), win_rate: 0.75 } };
  const duelEvalHtml = draw(
    [{ ...rA, version: 50, evaluation: gate1Split }, { ...rB, version: 100, evaluation: gate2Split }],
    {
      config: duel,
      evaluations: [gate1Split, gate2Split],
      live: { ...live, version: 100, checkpoint: 100, course: { anchor: 0, due: 150, last: gate2Split } },
    },
  );
  assert.match(duelEvalHtml, /武将自博弈/);
  assert.match(duelEvalHtml, /标孙权 自博弈胜率/);
  assert.match(duelEvalHtml, /标孙权 历史池胜率/);
  assert.match(duelEvalHtml, /4血英姿 历史池胜率/);
  assert.match(duelEvalHtml, /标孙权 \/ 4血英姿/);
  assert.match(duelEvalHtml, /分将/);
  assert.match(duelEvalHtml, /换锚 ≥65\.0%/);
  assert.doesNotMatch(duelEvalHtml, /执先角|执反角|出战角色|对手角色|正 \/ 反角|侧胜率/);

  const sunjianVsBlank = draw(
    [rA, rB],
    {
      config: { ...cfg, hero: "sunjian", rival: "blank4" },
      evaluations: [gate1Split, gate2Split],
      live: { ...live, version: 100, checkpoint: 100, course: { anchor: 0, due: 150, last: gate2Split } },
    },
  );
  assert.match(sunjianVsBlank, /孙坚 自博弈胜率/);
  assert.match(sunjianVsBlank, /孙坚 历史池胜率/);
  assert.match(sunjianVsBlank, /4血白板 历史池胜率/);
  assert.match(sunjianVsBlank, /孙坚 \/ 4血白板/);
  assert.doesNotMatch(sunjianVsBlank, /执先角|执反角|正 \/ 反角/);

  // Multi-hero pool keeps generic labels
  const poolHtml = draw(
    [rA, rB],
    {
      config: { ...duel, hero_pool: ["sunquan", "yingzi4"] },
      evaluations: [gate1Split, gate2Split],
      live: { ...live, version: 100, checkpoint: 100, course: { anchor: 0, due: 150, last: gate2Split } },
    },
  );
  assert.match(poolHtml, /执先角/);
  assert.match(poolHtml, /执反角/);
  assert.match(poolHtml, /分角/);
  assert.match(poolHtml, /正 \/ 反角/);
  assert.doesNotMatch(poolHtml, /武将自博弈|自博弈胜率/);

  // Symmetric mirror keeps single-line layout without role splits
  assert.doesNotMatch(evaluated, /武将自博弈|分将|分角|执先角|执反角|正 \/ 反角|自博弈胜率/);
});
