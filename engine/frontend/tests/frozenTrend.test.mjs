import assert from "node:assert/strict";
import test from "node:test";
import { settingsForNewRun, frozenTrend, recent, sumRole, rescueStatus, pooledMetric, summarizeWindow, forecastWindow, supervisionWindow, performanceWindow } from "../src/lab/types.ts";

test("载入历史配置只复用旧字段，v4 训练不会误用旧协议默认值", () => {
  const defaults = { belief_weight: .02, entropy_inner: .05, entropy_final_ratio: .25 };
  const config = { deck: "standard", hero: "sunjian", belief_weight: 0, entropy_inner: 1, entropy_final_ratio: 1 };
  assert.deepEqual(settingsForNewRun({ defaults, config, live: {schema: "combat-search-3"} }),
                   { ...config, ...defaults });
  assert.deepEqual(settingsForNewRun({ defaults, config, live: {schema: "combat-search-4"} }), config);
  assert.equal(config.belief_weight, 0);
});

test("单桃与多桃按不同的救敌机会汇总，图命中按总调用数汇总", () => {
  const rows = [
    { decisions: {rescue: [1, 2]}, roles: [] },
    { decisions: {rescue_one: [1, 1], rescue_many: [2, 2]}, rival_decisions: {rescue_many: [1, 4]},
      inference_graphs: {hits: 1, calls: 1}, roles: [{training_graphs: {hits: 9, calls: 9}}] },
    { decisions: {rescue_one: [0, 9], rescue_many: [1, 4]},
      inference_graphs: {hits: 0, calls: 9}, roles: [{training_graphs: {hits: 0, calls: 1}}] },
  ];
  assert.equal(pooledMetric(rows, 2, 3, "rescue_one", 0), .1);
  assert.equal(pooledMetric(rows, 2, 3, "rescue_many", 0), .5);
  assert.equal(pooledMetric(rows, 2, 3, "rescue_many", 1), .25);
  assert.equal(pooledMetric(rows, 2, 3, "rescue_one", 1), null);
  assert.equal(pooledMetric(rows, 0, 1, "rescue_one", 0), null);
  assert.equal(pooledMetric(rows, 2, 3, "inference_graphs", 0), .1);
  assert.equal(pooledMetric(rows, 2, 3, "inference_graphs", 1), null);
  assert.equal(pooledMetric(rows, 2, 3, "training_graphs", 0), .9);
});

test("v4 计数增益按可推断项加权，策略分组熵按有效决策加权", () => {
  const row = (samples, group_entropy, n, delta_nll) => ({
    mode: "ppo", hp: 3, roles: [{samples, group_entropy, belief: {face: {n, delta_nll}}}, {}],
  });
  const rows = [row(3, .8, 1, -.2), row(1, 0, 3, .2)];
  assert.ok(Math.abs(pooledMetric(rows, 1, 2, "belief_face", 0) - .1) < 1e-7);
  assert.ok(Math.abs(pooledMetric(rows, 1, 2, "group_entropy", 0) - .6) < 1e-7);
  assert.equal(pooledMetric(rows, 1, 2, "belief_face", 1), null);
  assert.equal(pooledMetric(rows, 1, 2, "belief_suit", 0), null);
});

test("开销拆分不重复计算引擎和搜索，跨训练阶段分开统计", () => {
  const r = {version: 2, mode: "ppo", hp: 3, by_hp: {}, wins: 4, games: 6,
    seconds: 10, rollout_s: 6, engine_s: 1, search_s: 2, optimize_s: 3, eval_s: .5,
    peak_mib: 3200, reserved_mib: 8900, samples: 100, effective_samples: 70,
    inference_calls: 20, inference_positions: 150, weight_loads: 8};
  const rows = [{...r, version: 1, mode: "search"}, r,
    {...r, version: 3, seconds: 15, optimize_s: 8, effective_samples: 90, peak_mib: 4000}];
  const w = performanceWindow(rows, 20);
  assert.equal(w.rounds, 2);
  assert.equal(w.slowest.label, "网络更新");
  assert.equal(w.phases.reduce((s, p) => s + p.seconds, 0), 25);
  assert.equal(w.phases[0].seconds, 6);
  assert.equal(w.retained, .8);
  assert.equal(w.positionsPerSecond, 25);
  assert.deepEqual([w.allocated, w.reserved], [4000, 8900]);
  assert.equal(performanceWindow(rows, 1).first, 3);
  assert.equal(performanceWindow([{...r, reserved_mib: undefined}], 1).reserved, null);
  assert.equal(performanceWindow([], 20), null);
});

test("双边采集只按实际局数折算吞吐，压制差排除当前对局", () => {
  const score = (wins, losses) => ({wins, losses, draws: 0, games: wins + losses, cutoffs: 0});
  const row = {
    ...score(6, 4), seconds: 2, samples: 150, effective_samples: 140,
    inference_positions: 250, inference_calls: 10, roles: [{}, {}],
    self_play: score(4, 2), self_play_seats: [score(3, 0), score(1, 2)],
    by_history: [score(2, 0), score(0, 2)], by_learner: [score(6, 2), score(4, 4)],
  };
  const rows = [row, {...row, seconds: 3, inference_calls: 15}];
  const value = (id, role = 0) => pooledMetric(rows, 1, 2, id, role);
  assert.equal(value("current_wr"), 4/6);
  assert.equal(value("current_wr", 1), 2/6);
  assert.equal(value("history_wr", 1), 1);
  assert.equal(value("learner_wr", 1), .5);
  assert.equal(value("first_wr"), 1);
  assert.equal(value("second_wr"), 1/3);
  assert.equal(value("games_hour"), 14400);
  assert.equal(value("inference_batch"), 20);
  assert.equal(value("effective_rate"), 56);
  assert.equal(summarizeWindow(rows).edge, 100);
  assert.equal(summarizeWindow([{...row, by_history: [score(0,0), score(0,0)]}]).edge, null);
});

function gate(hp, anchor, win_rate, cutoffs = 0) {
  return { hp, anchor, win_rate, games: 100 - cutoffs, cutoffs };
}

test("冻结评估显示同组升降和零胜率，变档或换白板后重新比较", () => {
  const points = frozenTrend([
    gate(160, 353, .5), gate(160, 353, .625),
    gate(250, 514, .25), gate(250, 514, 0), gate(250, 514, 0),
    gate(160, 700, .5), gate(160, 820, .75),
  ]);
  assert.deepEqual(points.map(p => p.boundary), [null, null, "up", null, null, "down", "anchor"]);
  assert.deepEqual(points.map(p => p.change), [null, 12.5, null, -25, 0, null, null]);
});

test("冻结评估截断超过 5% 或无胜率时断开折线", () => {
  const points = frozenTrend([
    gate(400, 752, .25), gate(400, 752, .5, 5), gate(400, 752, .75, 6),
    gate(400, 752, .5), gate(400, 752, null, 100),
  ]);
  assert.deepEqual(points.map(p => p.reliable), [true, true, false, true, false]);
  assert.deepEqual(points.map(p => p.change), [null, 25, null, null, null]);
  assert.deepEqual(frozenTrend([]), []);
});

test("混合胜率与主档胜率分别按局数汇总，只取连续的同档轮次", () => {
  const rows = [
    { version: 1, hp: 4, wins: 20, games: 20, by_hp: {} },
    { version: 2, hp: 8, wins: 3, games: 5, by_hp: { 8: { wins: 2, games: 3 } } },
    { version: 3, hp: 8, wins: 1, games: 3, by_hp: { 8: { wins: 1, games: 1 } } },
  ];
  assert.deepEqual(recent(rows), {
    wins: 4, games: 8, rounds: 2, rate: 0.5, mainRate: 0.75, mainGames: 4,
  });
  assert.equal(recent([]).rate, null);
});

function duelGate(hp, anchor, win_rate, rev_rate, cutoffs = 0, rev_cutoffs = 0) {
  return {
    hp,
    anchor,
    win_rate,
    games: 100 - cutoffs,
    cutoffs,
    reverse: rev_rate === undefined
      ? undefined
      : { win_rate: rev_rate, games: 100 - rev_cutoffs, cutoffs: rev_cutoffs },
  };
}

test("双向评估分别计算正反向变化，换锚点后重新归零比较", () => {
  const points = frozenTrend([
    duelGate(3, 46, .2, .6),
    duelGate(3, 46, .35, .55),
    duelGate(3, 96, .4, .7),
    duelGate(3, 96, .45, .7),
  ]);
  assert.deepEqual(points.map(p => p.boundary), [null, null, "anchor", null]);
  assert.deepEqual(points.map(p => p.change === null ? null : +p.change.toFixed(1)), [null, 15, null, 5]);
  assert.deepEqual(points.map(p => p.reverseChange === null ? null : +p.reverseChange.toFixed(1)), [null, -5, null, 0]);
  assert.deepEqual(points.map(p => p.reverseReliable), [true, true, true, true]);
});

test("反向截断超限或无胜率仅断开反向，不影响正向连线", () => {
  const points = frozenTrend([
    duelGate(3, 46, .2, .6),
    duelGate(3, 46, .3, .65, 0, 6),
    duelGate(3, 46, .4, .7, 0, 5),
    duelGate(3, 46, .5, null, 0, 100),
    duelGate(3, 46, .55, undefined),
  ]);
  assert.deepEqual(points.map(p => p.reliable), [true, true, true, true, true]);
  assert.deepEqual(points.map(p => p.change === null ? null : +p.change.toFixed(1)), [null, 10, 10, 10, 5]);
  assert.deepEqual(points.map(p => p.reverseReliable), [true, false, true, false, null]);
  assert.deepEqual(points.map(p => p.reverseChange), [null, null, null, null, null]);
});

test("summarizeWindow 计算学习方胜率、压制差及按样本加权的网络指标均值", () => {
  const empty = summarizeWindow([]);
  assert.equal(empty.rounds, 0);
  assert.equal(empty.edge, null);
  assert.equal(empty.hasSearch, false);
  assert.equal(empty.byLearner[0].heroRate, null);
  assert.equal(empty.roles[0].entropy, null);

  const summary = summarizeWindow([
    {
      by_learner: [
        { wins: 6, losses: 4, draws: 0, games: 10 },
        { wins: 3, losses: 6, draws: 1, games: 10 },
      ],
      roles: [
        { samples: 100, entropy: 0.8, kl: 0.01, value_loss: 0.4, mean_value: 0.2, policy_clip_fraction: 0.05 },
        { samples: 300, entropy: 1.0, kl: 0.02, value_loss: 0.2, mean_value: -0.1, policy_clip_fraction: 0.04 },
      ],
    },
    {
      by_learner: [
        { wins: 14, losses: 6, draws: 0, games: 20 },
        { wins: 7, losses: 12, draws: 1, games: 20 },
      ],
      roles: [
        { samples: 300, entropy: 1.2, kl: 0.03, value_loss: 0.2, mean_value: 0.6, q_spread: 0.5, changed: 0.2 },
        { samples: 100, entropy: 1.4, kl: 0.06, value_loss: 0.4, mean_value: -0.5, q_spread: 0.1, changed: 0.1 },
      ],
    },
  ]);

  assert.equal(summary.rounds, 2);
  assert.equal(summary.hasSearch, true);
  assert.equal(+summary.byLearner[0].heroRate.toFixed(4), +(20 / 30).toFixed(4));
  assert.equal(+summary.byLearner[0].rivalRate.toFixed(4), +(10 / 30).toFixed(4));
  assert.equal(+summary.byLearner[1].heroRate.toFixed(4), +(10 / 30).toFixed(4));
  assert.equal(+summary.byLearner[1].rivalRate.toFixed(4), +(18 / 30).toFixed(4));
  assert.equal(+summary.edge.toFixed(2), +((20 / 30 - 10 / 30) * 100).toFixed(2));
  assert.equal(+summary.roles[0].entropy.toFixed(4), 1.1);
  assert.equal(+summary.roles[1].entropy.toFixed(4), 1.1);
  assert.equal(+summary.roles[0].kl.toFixed(4), 0.025);
  assert.equal(+summary.roles[1].kl.toFixed(4), 0.03);
  assert.equal(+summary.roles[0].value_loss.toFixed(4), 0.25);
  assert.equal(+summary.roles[1].value_loss.toFixed(4), 0.25);
  assert.equal(+summary.roles[0].mean_value.toFixed(4), 0.5);
  assert.equal(+summary.roles[1].mean_value.toFixed(4), -0.2);
  assert.equal(+summary.roles[0].policy_clip_fraction.toFixed(4), 0.05);
  assert.equal(+summary.roles[0].q_spread.toFixed(4), 0.5);
  assert.equal(+summary.roles[1].changed.toFixed(4), 0.1);
});

test("跨轮合并预测分箱与方差，缺失诊断的历史轮次跳过", () => {
  const rows = [{roles:[{}]}, ...[-1, 1].map(z => ({roles: [{
    samples: 1, terminal_mse: 1, outcome_mean: z, outcome_square: 1,
    score_bias: -z/2, calibration: [[1, .5, (z+1)/2]],
  }]}))];
  const f = forecastWindow(rows, 0);
  assert.equal(f.ev, 0);
  assert.equal(f.ece, 0);
  assert.equal(f.mse, 1);
  assert.equal(f.n, 2);
  assert.equal(forecastWindow(rows, 1), null);
  assert.equal(forecastWindow(rows.slice(0,2), 0).ev, null);
});

test("新采纳数与旧标签复用分开汇总，既往版本不拉低覆盖率", () => {
  const rows = [
    {mode:"hybrid",roles:[{teacher_samples:20}]},
    {mode:"ppo",roles:[{replay_used:0, aux_replayed:64}]},
    {mode:"hybrid",roles:[{replay_used:0, teacher_samples:2, search_complete:10}]},
    {mode:"hybrid",roles:[{replay_used:1, replay_drawn:2, replay_age:4}]},
    {mode:"hybrid",roles:[{replay_used:3, replay_drawn:3, replay_age:2}]},
    {mode:"hybrid",roles:[{replay_used:0, replay_drawn:3}]},
  ];
  assert.deepEqual(supervisionWindow(rows, 0), {rounds:5, hybrid:4, fresh:2, complete:10,
    drawn:8, used:4, coverage:.75, age:2.5, aux:64, gpu:0});
  assert.equal(supervisionWindow(rows, 1), null);
});

test("recent 支持自定义窗口，sumRole 按双方分别汇总救敌与自救机会", () => {
  const rows = [
    { version: 1, hp: 3, wins: 1, games: 2, by_hp: { 3: { wins: 1, games: 2 } },
      decisions: { rescue: [1, 4], save_self: [2, 2] },
      rival_decisions: { rescue: [0, 5], save_self: [1, 1] } },
    { version: 2, hp: 3, wins: 2, games: 2, by_hp: { 3: { wins: 2, games: 2 } },
      decisions: { rescue: [0, 0], save_self: [0, 1] } },
    { version: 3, hp: 3, wins: 0, games: 4, by_hp: { 3: { wins: 0, games: 4 } },
      decisions: { rescue: [2, 6], save_self: [1, 1] },
      rival_decisions: { rescue: [3, 5], save_self: [2, 3] } },
  ];
  assert.equal(recent(rows, 2, 2).rate, 2 / 6);
  assert.equal(recent(rows, 2, 2).rounds, 2);
  assert.deepEqual(sumRole(rows, 0, "rescue"), [3, 10]);
  assert.deepEqual(sumRole(rows, 1, "rescue"), [3, 10]);
  assert.deepEqual(sumRole(rows, 1, "save_self"), [3, 4]);
});

test("pooledMetric 按窗口充分统计量/样本数/机会数汇总", () => {
  const rows = [
    {
      version: 1, hp: 3, mode: "ppo", wins: 1, games: 4, mean_turns: 6, samples: 100, seconds: 5,
      by_learner: [{ wins: 1, losses: 1, games: 2 }, { wins: 0, losses: 2, games: 2 }],
      roles: [{ samples: 100, entropy: 1.0, aux_hand_ce: 0.8 }],
      decisions: { rescue: [1, 10], save_self: [0, 0] },
    },
    {
      version: 2, hp: 3, mode: "hybrid", wins: 3, games: 6, mean_turns: 8, samples: 300, seconds: 15,
      by_learner: [{ wins: 2, losses: 1, games: 3 }, { wins: 1, losses: 2, games: 3 }],
      roles: [{
        samples: 100, entropy: 0.6, terminal_mse: 1, outcome_mean: -1, outcome_square: 1,
        score_bias: 0.5, calibration: [[100, .5, 0]], stage_mse: [0.8, 0.4, 0.2], stage_counts: [10, 20, 10],
        aux_hand_ce: 0.6, teacher_samples: 1, replay_used: 2, distill_kl: 0.3,
      }],
      decisions: { rescue: [0, 0], save_self: [1, 2] },
      rival_decisions: { rescue: [1, 10], save_self: [0, 0] },
    },
    {
      version: 3, hp: 3, mode: "hybrid", wins: 2, games: 4, mean_turns: 10, samples: 200, seconds: 10,
      by_learner: [{ wins: 1, losses: 1, games: 2 }, { wins: 1, losses: 1, games: 2 }],
      roles: [{
        samples: 100, entropy: 0.2, terminal_mse: 1, outcome_mean: 1, outcome_square: 1,
        score_bias: -0.5, calibration: [[100, .5, 1]], stage_mse: [0.2, 0.1, 0.0], stage_counts: [30, 20, 10],
        aux_hand_ce: 0.4, teacher_samples: 0, replay_used: 1, distill_kl: 0.1,
      }],
      decisions: { rescue: [1, 10], save_self: [1, 2] },
      rival_decisions: { rescue: [4, 10], save_self: [0, 0] },
    },
  ];
  assert.equal(pooledMetric(rows, 2, 1, "entropy", 0), 0.2);
  assert.equal(+pooledMetric(rows, 2, 20, "entropy", 0).toFixed(4), 0.6);
  assert.equal(+pooledMetric(rows, 2, 20, "turns", 0).toFixed(4), +(112 / 14).toFixed(4));
  assert.equal(pooledMetric(rows, 2, 20, "terminal_ev", 0), 0);
  assert.equal(pooledMetric(rows, 2, 20, "ece", 0), 0);
  assert.equal(pooledMetric(rows, 2, 20, "score_mse", 0), 0.25);
  assert.equal(+pooledMetric(rows, 2, 20, "stage0", 0).toFixed(4), 0.35);
  assert.equal(pooledMetric(rows, 0, 20, "terminal_ev", 0), null);
  assert.equal(pooledMetric(rows, 0, 20, "distill_kl", 0), null);
  assert.equal(+pooledMetric(rows, 2, 20, "distill_kl", 0).toFixed(4), 0.25);
  assert.equal(pooledMetric(rows, 2, 20, "rescue", 0), 0.1);
  assert.equal(pooledMetric(rows, 2, 20, "rescue", 1), 0.25);
  assert.equal(pooledMetric(rows, 1, 1, "rescue", 0), null);
  assert.equal(pooledMetric(rows, 0, 1, "rescue", 1), null);
  assert.equal(pooledMetric(rows, 2, 20, "aux_hand_ce", 0), 0.6);
});

test("rescueStatus 正确划分样本量与异常阈值", () => {
  assert.equal(rescueStatus([0, 0]).level, "empty");
  assert.equal(rescueStatus([2, 10]).level, "low_n");
  assert.equal(rescueStatus([1, 100]).level, "ok");
  assert.equal(rescueStatus([5, 100]).level, "warn");
  assert.equal(rescueStatus([10, 100]).level, "alert");
});

test("summarizeWindow 加权汇总辅助交叉熵", () => {
  const s = summarizeWindow([
    { by_learner: [], roles: [{ samples: 100, aux_turn_ce: 2.0, aux_hand_ce: 0.8 }, { samples: 200, aux_turn_ce: 1.5, aux_hand_ce: 0.5 }] },
    { by_learner: [], roles: [{ samples: 300, aux_turn_ce: 1.2, aux_hand_ce: 0.4 }, { samples: 200, aux_turn_ce: 1.7, aux_hand_ce: 0.3 }] },
  ]);
  assert.equal(+s.roles[0].aux_turn_ce.toFixed(4), 1.4);
  assert.equal(+s.roles[0].aux_hand_ce.toFixed(4), 0.5);
  assert.equal(+s.roles[1].aux_turn_ce.toFixed(4), 1.6);
  assert.equal(+s.roles[1].aux_hand_ce.toFixed(4), 0.4);
});

test("新版辅助预测不把迁移前的空值计成零", () => {
  for (const key of ["aux_response_ce", "aux_hp_ce", "aux_rival_hand_ce", "aux_outcome_ce"]) {
    const rows = [{roles: [{samples: 400}]}, {roles: [{samples: 30, [key]: 1}]},
                  {roles: [{samples: 10, [key]: 3}]}];
    assert.equal(pooledMetric(rows, 0, 20, key, 0), null);
    assert.equal(pooledMetric(rows, 2, 20, key, 0), 1.5);
    assert.equal(summarizeWindow(rows).roles[0][key], 1.5);
  }
});
