import type { Metric, Row, Score } from "./types.ts";

export const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

export const divide = (n: number, d: number) => (d > 0 && finite(n) && finite(d) ? n / d : null);

export function mergeRows(existing: Row[], incoming: Row[]): Row[] {
  const byVersion = new Map<number, Row>();
  for (const row of existing) byVersion.set(row.version, row);
  for (const row of incoming) byVersion.set(row.version, row);
  return [...byVersion.values()].sort((a, b) => a.version - b.version);
}

export function compactNumber(value?: number | null): string {
  if (!finite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e6) return (value / 1e6).toFixed(abs >= 1e7 ? 1 : 2) + "M";
  if (abs >= 1e4) return (value / 1e3).toFixed(abs >= 1e5 ? 0 : 1) + "K";
  return Math.round(value).toLocaleString("zh-CN");
}

export function cutoffRate(games: number, cutoffs: number): number | null {
  return divide(cutoffs, games + cutoffs);
}

export function terminalRatio(rows: Row[]): number | null {
  let term = 0;
  let total = 0;
  for (const row of rows) {
    if (!(row.samples > 0)) continue;
    let t: number | null = null;
    if (finite(row.terminal_samples)) {
      t = row.terminal_samples;
    } else if (row.roles?.some((r) => finite(r.terminal_samples))) {
      t = row.roles.reduce((sum, r) => sum + (finite(r.terminal_samples) ? r.terminal_samples : 0), 0);
    }
    if (t == null || !finite(t)) continue;
    term += t;
    total += row.samples;
  }
  return divide(term, total);
}

// Every score in the engine is recorded from the first role's perspective.
// In bucket 1 the learner (or first seat) is the second role.
export function matches(rows: Row[], field: "by_history" | "self_play_seats") {
  let wins = 0,
    losses = 0,
    draws = 0,
    games = 0,
    cutoffs = 0;
  for (const row of rows) {
    for (const [i, s] of (row[field] ?? []).entries()) {
      if (!s) continue;
      wins += i ? s.losses : s.wins;
      losses += i ? s.wins : s.losses;
      draws += s.draws;
      games += s.games;
      cutoffs += s.cutoffs;
    }
  }
  return { wins, losses, draws, games, cutoffs, rate: divide(wins, games) };
}

export function roundRoleRates(row: Row, role: 0 | 1) {
  const fromRole = (score?: Score) => {
    const wins = (role ? score?.losses : score?.wins) ?? 0;
    const games = score?.games ?? 0;
    return { wins, games, rate: divide(wins, games) };
  };
  // History buckets index the learner. Self-play buckets index role 0's seat.
  return {
    history: fromRole(row.by_history?.[role]),
    first: fromRole(row.self_play_seats?.[role]),
    second: fromRole(row.self_play_seats?.[1 - role]),
  };
}

export function roleMatches(rows: Row[], roleIndex: 0 | 1) {
  let wins = 0,
    losses = 0,
    draws = 0,
    games = 0,
    cutoffs = 0;
  for (const row of rows) {
    const s = row.by_learner?.[roleIndex];
    if (!s) continue;
    wins += roleIndex ? s.losses : s.wins;
    losses += roleIndex ? s.wins : s.losses;
    draws += s.draws;
    games += s.games;
    cutoffs += s.cutoffs;
  }
  return { wins, losses, draws, games, cutoffs, rate: divide(wins, games) };
}

export function historyRoleMatches(rows: Row[], roleIndex: 0 | 1) {
  let wins = 0,
    losses = 0,
    draws = 0,
    games = 0,
    cutoffs = 0;
  for (const row of rows) {
    const s = row.by_history?.[roleIndex];
    if (!s) continue;
    wins += roleIndex ? s.losses : s.wins;
    losses += roleIndex ? s.wins : s.losses;
    draws += s.draws;
    games += s.games;
    cutoffs += s.cutoffs;
  }
  return { wins, losses, draws, games, cutoffs, rate: divide(wins, games) };
}

export function selfPlayRoleMatches(
  rows: Row[],
  roleIndex: 0 | 1,
  seat: "all" | "first" | "second" = "all",
) {
  let wins = 0,
    losses = 0,
    draws = 0,
    games = 0,
    cutoffs = 0;
  for (const row of rows) {
    const buckets =
      seat === "first"
        ? [row.self_play_seats?.[roleIndex]]
        : seat === "second"
          ? [row.self_play_seats?.[1 - roleIndex]]
          : [row.self_play_seats?.[0], row.self_play_seats?.[1]];
    for (const s of buckets) {
      if (!s) continue;
      wins += roleIndex ? s.losses : s.wins;
      losses += roleIndex ? s.wins : s.losses;
      draws += s.draws;
      games += s.games;
      cutoffs += s.cutoffs;
    }
  }
  return { wins, losses, draws, games, cutoffs, rate: divide(wins, games) };
}

// Both roles use one actor. Combine sample means by their actual denominators.
export function shared(rows: Row[], key: keyof Metric) {
  let numerator = 0,
    n = 0;
  for (const row of rows) {
    for (const role of row.roles ?? []) {
      const value = role[key];
      if (!finite(value) || !(role.samples > 0)) continue;
      numerator += value * role.samples;
      n += role.samples;
    }
  }
  return divide(numerator, n);
}

export function beliefStats(rows: Row[], key: "kind" | "suit" | "rank") {
  let n = 0,
    prior = 0,
    model = 0,
    delta = 0;
  for (const row of rows) {
    for (const role of row.roles ?? []) {
      const item = role.belief?.[key];
      if (!item || !(item.n > 0) || !finite(item.delta_nll)) continue;
      n += item.n;
      delta += item.n * item.delta_nll;
      prior += item.n * (finite(item.prior_nll) ? item.prior_nll : NaN);
      model += item.n * (finite(item.nll) ? item.nll : NaN);
    }
  }
  if (!n) return null;
  return {
    n,
    prior: Number.isFinite(prior) ? prior / n : null,
    model: Number.isFinite(model) ? model / n : null,
    delta: delta / n,
  };
}

export function beliefGain(rows: Row[], key: "kind" | "suit" | "rank") {
  return beliefStats(rows, key)?.delta ?? null;
}

// Repeated step counts and gradient norms are properties of a single update.
export function optimizerMetric(
  row: Row,
  key: "policy_steps" | "grad_norm" | "critic_grad_norm" | "lr" | "critic_lr" | "entropy_coefficient",
) {
  return row.roles?.find((r) => r.samples > 0 && finite(r[key]))?.[key];
}

export function optimizerAvg(
  rows: Row[],
  key:
    | "grad_norm"
    | "critic_grad_norm"
    | "lr"
    | "critic_lr"
    | "entropy_coefficient"
    | "adv_std"
    | "mean_value"
    | "mean_return",
) {
  if (key === "mean_value" || key === "mean_return" || key === "adv_std") {
    return shared(rows, key);
  }
  let numerator = 0,
    weight = 0;
  for (const row of rows) {
    const value = optimizerMetric(row, key);
    if (!finite(value)) continue;
    const w = row.samples > 0 ? row.samples : 1;
    numerator += value * w;
    weight += w;
  }
  return divide(numerator, weight);
}

function latestOpt(rows: Row[], key: "lr" | "critic_lr" | "entropy_coefficient") {
  for (let i = rows.length - 1; i >= 0; i--) {
    const v = optimizerMetric(rows[i], key);
    if (finite(v)) return v;
  }
  return null;
}

export function meanTurns(rows: Row[]) {
  let num = 0,
    den = 0;
  for (const r of rows) {
    if (!r.games || !finite(r.mean_turns)) continue;
    num += r.mean_turns * r.games;
    den += r.games;
  }
  return divide(num, den);
}

export function inferenceBatchAvg(rows: Row[]) {
  let positions = 0,
    calls = 0;
  for (const r of rows) {
    if (finite(r.inference_calls) && r.inference_calls > 0 && finite(r.inference_positions)) {
      positions += r.inference_positions;
      calls += r.inference_calls;
    }
  }
  return divide(positions, calls);
}

export function totals(rows: Row[]) {
  const sum = (get: (row: Row) => number) => rows.reduce((s, r) => s + get(r), 0);
  const games = sum((r) => r.games);
  const cutoffs = sum((r) => r.cutoffs);
  const decisions = sum((r) => r.samples);
  const seconds = sum((r) => r.seconds);
  const rollout = sum((r) => r.rollout_s);
  const update = sum((r) => r.optimize_s);
  const evaluate = sum((r) => (r.evaluation ? r.eval_s : 0));
  const elapsed = (label: string, time: number, shade: string) => ({
    label,
    time: rows.length ? time / rows.length : 0,
    share: divide(time, seconds),
    shade,
  });
  const phases = [
    elapsed("自博弈采集", rollout, "mint"),
    elapsed("PPO 更新", update, "gold"),
    elapsed("冻结评测", evaluate, "blue"),
    elapsed("其他", seconds - rollout - update - evaluate, "muted"),
  ].filter(
    (item) => finite(item.time) && item.time >= 0.005 && item.share != null && item.share >= 0.0005,
  );
  const steps = rows.map((r) => optimizerMetric(r, "policy_steps"));
  const waiting = rows.filter((r) => finite(r.encoding_wait_s));
  const encoding = rows.filter((r) => finite(r.encoding_s));
  const micro = rows.filter((r) => finite(r.mean_micro_batch));
  const loads = rows.filter((r) => finite(r.weight_loads));
  const peakVrams = rows.map((r) => r.peak_mib).filter((v) => finite(v) && v > 0);
  const reservedVrams = rows.map((r) => r.reserved_mib).filter((v): v is number => finite(v) && v > 0);
  const calls = rows.reduce((n, r) => n + (finite(r.inference_calls) ? r.inference_calls : 0), 0);
  let elo: number | null = null;
  for (let i = rows.length - 1; i >= 0; i--) {
    if (finite(rows[i].elo)) {
      elo = rows[i].elo!;
      break;
    }
  }
  return {
    decisions,
    games,
    phases,
    cutoffs,
    cutoffRate: cutoffRate(games, cutoffs),
    terminalRatio: terminalRatio(rows),
    steps: rows.length && steps.every(finite) ? steps.reduce((a, b) => a + b, 0) : null,
    engine: divide(
      sum((r) => r.engine_s),
      rows.length,
    ),
    waiting: divide(
      waiting.reduce((n, r) => n + r.encoding_wait_s!, 0),
      waiting.length,
    ),
    encodingS: divide(
      encoding.reduce((n, r) => n + r.encoding_s!, 0),
      encoding.length,
    ),
    meanMicroBatch: divide(
      micro.reduce((n, r) => n + r.mean_micro_batch!, 0),
      micro.length,
    ),
    inferenceBatch: inferenceBatchAvg(rows),
    inferenceCalls: calls || null,
    weightLoads: loads.length ? loads.reduce((n, r) => n + r.weight_loads!, 0) : null,
    peakVramMib: peakVrams.length ? Math.max(...peakVrams) : null,
    reservedVramMib: reservedVrams.length ? Math.max(...reservedVrams) : null,
    duration: divide(seconds, rows.length),
    throughput: divide(decisions, seconds),
    history: matches(rows, "by_history"),
    mirror: matches(rows, "self_play_seats"),
    byRole: [roleMatches(rows, 0), roleMatches(rows, 1)] as const,
    historyByRole: [historyRoleMatches(rows, 0), historyRoleMatches(rows, 1)] as const,
    selfPlayByRole: [
      selfPlayRoleMatches(rows, 0, "all"),
      selfPlayRoleMatches(rows, 1, "all"),
    ] as const,
    selfPlayFirstByRole: [
      selfPlayRoleMatches(rows, 0, "first"),
      selfPlayRoleMatches(rows, 1, "first"),
    ] as const,
    selfPlaySecondByRole: [
      selfPlayRoleMatches(rows, 0, "second"),
      selfPlayRoleMatches(rows, 1, "second"),
    ] as const,
    turns: meanTurns(rows),
    entropy: shared(rows, "entropy"),
    entropyCoef: latestOpt(rows, "entropy_coefficient"),
    kl: shared(rows, "kl"),
    clipFrac: shared(rows, "policy_clip_fraction"),
    policyLoss: shared(rows, "policy_loss"),
    valueLoss: shared(rows, "value_loss"),
    publicLoss: shared(rows, "public_loss"),
    beliefLoss: shared(rows, "belief_loss"),
    dynamicLoss: shared(rows, "dynamic_loss"),
    meanValue: optimizerAvg(rows, "mean_value"),
    meanReturn: optimizerAvg(rows, "mean_return"),
    advStd: optimizerAvg(rows, "adv_std"),
    actorGradNorm: optimizerAvg(rows, "grad_norm"),
    criticGradNorm: optimizerAvg(rows, "critic_grad_norm"),
    actorLr: latestOpt(rows, "lr"),
    criticLr: latestOpt(rows, "critic_lr"),
    auxHpCe: shared(rows, "aux_hp_ce"),
    auxResponseCe: shared(rows, "aux_response_ce"),
    auxTurnCe: shared(rows, "aux_turn_ce"),
    belief: {
      kind: beliefStats(rows, "kind"),
      suit: beliefStats(rows, "suit"),
      rank: beliefStats(rows, "rank"),
    },
    elo,
  };
}

export type SeriesCategory = "game" | "ppo" | "aux" | "system";
export type SeriesColor = "mint" | "gold" | "sky" | "violet" | "coral";

export const seriesCategories: { id: SeriesCategory; label: string }[] = [
  { id: "game", label: "对局实力" },
  { id: "ppo", label: "PPO 优化" },
  { id: "aux", label: "推断与辅助" },
  { id: "system", label: "系统吞吐" },
];

export type SeriesDef = {
  id: string;
  category: SeriesCategory;
  label: string;
  shortLabel: string;
  read: (row: Row) => number | null | undefined;
  readWindow: (rows: Row[]) => number | null;
  readSecondary?: (row: Row) => number | null | undefined;
  readWindowSecondary?: (rows: Row[]) => number | null;
  unit?: "%" | "秒" | "决策/秒" | "GiB" | "回合";
  digits?: number;
  color: SeriesColor;
  secondaryColor?: SeriesColor;
  primaryLabel?: string;
  secondaryLabel?: string;
  referenceLine?: number;
  referenceLabel?: string;
  description: string;
  asymmetricOnly?: boolean;
  detail?: (rows: Row[]) => string | null;
  secondaryDetail?: (rows: Row[]) => string | null;
};

const winDetail = (field: "by_history" | "self_play_seats") => (slice: Row[]) => {
  const s = matches(slice, field);
  return s.games ? `${s.wins.toLocaleString("zh-CN")} 胜 / ${s.games.toLocaleString("zh-CN")} 局` : null;
};

const roleDetail = (idx: 0 | 1) => (slice: Row[]) => {
  const s = roleMatches(slice, idx);
  return s.games ? `${s.wins.toLocaleString("zh-CN")} 胜 / ${s.games.toLocaleString("zh-CN")} 局` : null;
};

const scoreText = (s: { wins: number; games: number }) =>
  s.games ? `${s.wins.toLocaleString("zh-CN")} 胜 / ${s.games.toLocaleString("zh-CN")} 局` : null;

const historyRoleDetail = (idx: 0 | 1) => (slice: Row[]) => scoreText(historyRoleMatches(slice, idx));

const selfPlayRoleDetail =
  (idx: 0 | 1, seat: "all" | "first" | "second") => (slice: Row[]) =>
    scoreText(selfPlayRoleMatches(slice, idx, seat));

export const series: SeriesDef[] = [
  // Game strength
  {
    id: "pfsp_wr",
    category: "game",
    label: "历史池胜率",
    shortLabel: "历史池胜率",
    read: (r) => matches([r], "by_history").rate,
    readWindow: (rs) => matches(rs, "by_history").rate,
    unit: "%",
    color: "mint",
    referenceLine: 0.5,
    referenceLabel: "50%",
    description: "当前策略对历史版本池（PFSP 抽样）的有效对局胜率；对手随版本变化，固定基准请看右侧冻结评测。",
    detail: winDetail("by_history"),
  },
  {
    id: "mirror_first_wr",
    category: "game",
    label: "自博弈先手胜率",
    shortLabel: "先手胜率",
    read: (r) => matches([r], "self_play_seats").rate,
    readWindow: (rs) => matches(rs, "self_play_seats").rate,
    unit: "%",
    color: "sky",
    referenceLine: 0.5,
    referenceLabel: "50%",
    description: "同一策略控制双方的镜像自博弈先手胜率，反映当前版本先后手平衡。",
    detail: winDetail("self_play_seats"),
  },
  {
    id: "mean_turns",
    category: "game",
    label: "平均回合数",
    shortLabel: "平均回合",
    read: (r) => r.mean_turns,
    readWindow: (rs) => meanTurns(rs),
    unit: "回合",
    digits: 1,
    color: "gold",
    description: "完整有效对局的平均单人回合数（窗口内按局数加权）。",
  },
  {
    id: "cutoff_rate",
    category: "game",
    label: "截断率",
    shortLabel: "截断率",
    read: (r) => cutoffRate(r.games, r.cutoffs),
    readWindow: (rs) => {
      let g = 0,
        c = 0;
      for (const r of rs) {
        g += r.games;
        c += r.cutoffs;
      }
      return cutoffRate(g, c);
    },
    unit: "%",
    color: "coral",
    referenceLine: 0.05,
    referenceLabel: "5% 警戒",
    description: "保护截断局占总结束局的比例（> 5% 时冻结评测视为不可靠）。",
    detail: (rs) => {
      let g = 0,
        c = 0;
      for (const r of rs) {
        g += r.games;
        c += r.cutoffs;
      }
      return g + c > 0 ? `${c} / ${g + c} 局` : null;
    },
  },
  {
    id: "terminal_ratio",
    category: "game",
    label: "终局样本占比",
    shortLabel: "终局样本比",
    read: (r) => terminalRatio([r]),
    readWindow: (rs) => terminalRatio(rs),
    unit: "%",
    color: "violet",
    description: "有真实胜负终局标签的决策样本占比，其余样本由 Critic 引导估值。",
  },
  {
    id: "role0_wr",
    category: "game",
    label: "出战角色胜率",
    shortLabel: "出战角色",
    read: (r) => roleMatches([r], 0).rate,
    readWindow: (rs) => roleMatches(rs, 0).rate,
    unit: "%",
    color: "mint",
    referenceLine: 0.5,
    referenceLabel: "50%",
    asymmetricOnly: true,
    description: "学习策略执出战角色时的有效对局胜率。",
    detail: roleDetail(0),
  },
  {
    id: "role1_wr",
    category: "game",
    label: "对手角色胜率",
    shortLabel: "对手角色",
    read: (r) => roleMatches([r], 1).rate,
    readWindow: (rs) => roleMatches(rs, 1).rate,
    unit: "%",
    color: "gold",
    referenceLine: 0.5,
    referenceLabel: "50%",
    asymmetricOnly: true,
    description: "学习策略执对手角色时的有效对局胜率。",
    detail: roleDetail(1),
  },
  // PPO & Optimizer
  {
    id: "entropy",
    category: "ppo",
    label: "归一化策略熵",
    shortLabel: "策略熵",
    read: (r) => shared([r], "entropy"),
    readWindow: (rs) => shared(rs, "entropy"),
    digits: 3,
    color: "mint",
    description: "按合法动作数归一化的策略熵（0 = 完全确定，1 = 均匀随机）。",
  },
  {
    id: "kl",
    category: "ppo",
    label: "近似 KL 散度",
    shortLabel: "KL 散度",
    read: (r) => shared([r], "kl"),
    readWindow: (rs) => shared(rs, "kl"),
    digits: 5,
    color: "gold",
    description: "新旧策略 PPO 近似 KL 散度，用于监控单轮策略更新步长。",
  },
  {
    id: "clip_frac",
    category: "ppo",
    label: "策略裁剪率",
    shortLabel: "裁剪率",
    read: (r) => shared([r], "policy_clip_fraction"),
    readWindow: (rs) => shared(rs, "policy_clip_fraction"),
    unit: "%",
    color: "coral",
    description: "触发 PPO 概率比裁剪的样本比例（持续高于 25% 说明步长偏大）。",
  },
  {
    id: "policy_loss",
    category: "ppo",
    label: "策略损失",
    shortLabel: "策略损失",
    read: (r) => shared([r], "policy_loss"),
    readWindow: (rs) => shared(rs, "policy_loss"),
    digits: 4,
    color: "sky",
    referenceLine: 0,
    referenceLabel: "0",
    description: "PPO Actor 策略目标损失（按学习决策数加权）。",
  },
  {
    id: "value_loss",
    category: "ppo",
    label: "价值损失",
    shortLabel: "价值损失",
    read: (r) => shared([r], "value_loss"),
    readWindow: (rs) => shared(rs, "value_loss"),
    digits: 4,
    color: "gold",
    description: "独立 Critic 的分布式价值损失（按学习决策数加权）。",
  },
  {
    id: "public_loss",
    category: "ppo",
    label: "公开价值损失",
    shortLabel: "公开价值",
    read: (r) => shared([r], "public_loss"),
    readWindow: (rs) => shared(rs, "public_loss"),
    digits: 4,
    color: "violet",
    description: "Actor 公开价值头蒸馏 Critic 教师分布的损失。",
  },
  {
    id: "mean_value",
    category: "ppo",
    label: "平均估值",
    shortLabel: "平均估值",
    read: (r) => shared([r], "mean_value"),
    readWindow: (rs) => shared(rs, "mean_value"),
    digits: 4,
    color: "mint",
    referenceLine: 0,
    referenceLabel: "0",
    description: "Critic 对学习样本的平均预期胜负估值（范围 [−1, +1]）。",
  },
  {
    id: "mean_return",
    category: "ppo",
    label: "平均回报",
    shortLabel: "平均回报",
    read: (r) => shared([r], "mean_return"),
    readWindow: (rs) => shared(rs, "mean_return"),
    digits: 4,
    color: "sky",
    referenceLine: 0,
    referenceLabel: "0",
    description: "GAE 目标回报均值（范围 [−1, +1]）。",
  },
  {
    id: "adv_std",
    category: "ppo",
    label: "优势标准差",
    shortLabel: "优势标准差",
    read: (r) => shared([r], "adv_std"),
    readWindow: (rs) => shared(rs, "adv_std"),
    digits: 4,
    color: "violet",
    description: "归一化前优势函数标准差，反映 Critic 残差幅度。",
  },
  {
    id: "grad_norm",
    category: "ppo",
    label: "Actor 梯度范数",
    shortLabel: "Actor 梯度",
    read: (r) => optimizerMetric(r, "grad_norm"),
    readWindow: (rs) => optimizerAvg(rs, "grad_norm"),
    digits: 3,
    color: "mint",
    description: "裁剪前 Actor + Aux 联合梯度范数均值。",
  },
  {
    id: "critic_grad_norm",
    category: "ppo",
    label: "Critic 梯度范数",
    shortLabel: "Critic 梯度",
    read: (r) => optimizerMetric(r, "critic_grad_norm"),
    readWindow: (rs) => optimizerAvg(rs, "critic_grad_norm"),
    digits: 3,
    color: "gold",
    description: "裁剪前独立 Critic 梯度范数均值。",
  },
  {
    id: "entropy_coef",
    category: "ppo",
    label: "熵系数",
    shortLabel: "熵系数",
    read: (r) => optimizerMetric(r, "entropy_coefficient"),
    readWindow: (rs) => optimizerAvg(rs, "entropy_coefficient"),
    digits: 5,
    color: "sky",
    description: "余弦退火后的当前熵正则系数。",
  },
  // Belief & Aux
  {
    id: "belief_kind",
    category: "aux",
    label: "牌种猜牌增益",
    shortLabel: "牌种 ΔNLL",
    read: (r) => beliefGain([r], "kind"),
    readWindow: (rs) => beliefGain(rs, "kind"),
    digits: 5,
    color: "mint",
    referenceLine: 0,
    referenceLabel: "先验 0",
    description: "牌种手牌推断相对公开先验的 NLL 增益（正值表示优于先验）。",
  },
  {
    id: "belief_suit",
    category: "aux",
    label: "花色猜牌增益",
    shortLabel: "花色 ΔNLL",
    read: (r) => beliefGain([r], "suit"),
    readWindow: (rs) => beliefGain(rs, "suit"),
    digits: 5,
    color: "sky",
    referenceLine: 0,
    referenceLabel: "先验 0",
    description: "花色手牌推断相对公开先验的 NLL 增益（正值表示优于先验）。",
  },
  {
    id: "belief_rank",
    category: "aux",
    label: "点数猜牌增益",
    shortLabel: "点数 ΔNLL",
    read: (r) => beliefGain([r], "rank"),
    readWindow: (rs) => beliefGain(rs, "rank"),
    digits: 5,
    color: "violet",
    referenceLine: 0,
    referenceLabel: "先验 0",
    description: "点数手牌推断相对公开先验的 NLL 增益（正值表示优于先验）。",
  },
  {
    id: "belief_loss",
    category: "aux",
    label: "手牌推断损失",
    shortLabel: "猜牌损失",
    read: (r) => shared([r], "belief_loss"),
    readWindow: (rs) => shared(rs, "belief_loss"),
    digits: 4,
    color: "mint",
    description: "手牌推断辅助头总损失。",
  },
  {
    id: "dynamic_loss",
    category: "aux",
    label: "动态预测损失",
    shortLabel: "动态损失",
    read: (r) => shared([r], "dynamic_loss"),
    readWindow: (rs) => shared(rs, "dynamic_loss"),
    digits: 4,
    color: "gold",
    description: "动态预测辅助头综合损失。",
  },
  {
    id: "aux_hp_ce",
    category: "aux",
    label: "体力预测损失",
    shortLabel: "体力预测",
    read: (r) => shared([r], "aux_hp_ce"),
    readWindow: (rs) => shared(rs, "aux_hp_ce"),
    digits: 4,
    color: "sky",
    description: "体力变化辅助预测交叉熵。",
  },
  {
    id: "aux_response_ce",
    category: "aux",
    label: "响应预测损失",
    shortLabel: "响应预测",
    read: (r) => shared([r], "aux_response_ce"),
    readWindow: (rs) => shared(rs, "aux_response_ce"),
    digits: 4,
    color: "violet",
    description: "对手公开响应辅助预测交叉熵。",
  },
  {
    id: "aux_turn_ce",
    category: "aux",
    label: "回合预测损失",
    shortLabel: "回合预测",
    read: (r) => shared([r], "aux_turn_ce"),
    readWindow: (rs) => shared(rs, "aux_turn_ce"),
    digits: 4,
    color: "gold",
    description: "剩余回合辅助预测交叉熵。",
  },
  // System & Throughput
  {
    id: "throughput",
    category: "system",
    label: "训练吞吐",
    shortLabel: "决策 / 秒",
    read: (r) => divide(r.samples, r.seconds),
    readWindow: (rs) => {
      let s = 0,
        t = 0;
      for (const r of rs) {
        if (r.seconds > 0) {
          s += r.samples;
          t += r.seconds;
        }
      }
      return divide(s, t);
    },
    unit: "决策/秒",
    digits: 0,
    color: "mint",
    description: "每轮有效训练吞吐（学习决策数 / 轮总耗时）。",
  },
  {
    id: "seconds",
    category: "system",
    label: "单轮用时",
    shortLabel: "单轮用时",
    read: (r) => r.seconds,
    readWindow: (rs) => divide(rs.reduce((s, r) => s + r.seconds, 0), rs.length),
    unit: "秒",
    digits: 2,
    color: "gold",
    description: "每轮总耗时（采集 + PPO 更新 + 评测）。",
  },
  {
    id: "peak_vram",
    category: "system",
    label: "峰值显存",
    shortLabel: "峰值显存",
    read: (r) => (finite(r.peak_mib) && r.peak_mib > 0 ? r.peak_mib / 1024 : null),
    readWindow: (rs) => {
      const vals = rs.map((r) => r.peak_mib).filter((v) => finite(v) && v > 0);
      return vals.length ? Math.max(...vals) / 1024 : null;
    },
    unit: "GiB",
    digits: 2,
    color: "sky",
    description: "CUDA 峰值已分配显存（窗口内取最大值）。",
  },
  {
    id: "inference_batch",
    category: "system",
    label: "推理平均批量",
    shortLabel: "推理批量",
    read: (r) => inferenceBatchAvg([r]),
    readWindow: (rs) => inferenceBatchAvg(rs),
    digits: 1,
    color: "violet",
    description: "自博弈推理平均 batch 大小（positions / calls）。",
  },
];

export function availableSeries(
  rows: Row[],
  opts?: { isAsymmetric?: boolean; roleNames?: readonly [string, string] | null },
) {
  const isAsymmetric = opts?.isAsymmetric ?? false;
  const roleNames = opts?.roleNames ?? null;
  const list: SeriesDef[] = roleNames
    ? (() => {
        const [heroLabel, rivalLabel] = roleNames;
        const gameDual: SeriesDef[] = [
          {
            id: "pfsp_wr",
            category: "game",
            label: "历史池胜率",
            shortLabel: "历史池胜率",
            read: (r) => historyRoleMatches([r], 0).rate,
            readWindow: (rs) => historyRoleMatches(rs, 0).rate,
            readSecondary: (r) => historyRoleMatches([r], 1).rate,
            readWindowSecondary: (rs) => historyRoleMatches(rs, 1).rate,
            unit: "%",
            color: "mint",
            secondaryColor: "gold",
            primaryLabel: heroLabel,
            secondaryLabel: rivalLabel,
            referenceLine: 0.5,
            referenceLabel: "50%",
            description: `${heroLabel} 与 ${rivalLabel} 分别对历史版本池（PFSP 抽样）的有效对局胜率；固定基准请看右侧冻结评测。`,
            detail: historyRoleDetail(0),
            secondaryDetail: historyRoleDetail(1),
          },
          {
            id: "self_play_duel",
            category: "game",
            label: "武将自博弈",
            shortLabel: "武将自博弈",
            read: (r) => selfPlayRoleMatches([r], 0, "all").rate,
            readWindow: (rs) => selfPlayRoleMatches(rs, 0, "all").rate,
            readSecondary: (r) => selfPlayRoleMatches([r], 1, "all").rate,
            readWindowSecondary: (rs) => selfPlayRoleMatches(rs, 1, "all").rate,
            unit: "%",
            color: "mint",
            secondaryColor: "gold",
            primaryLabel: heroLabel,
            secondaryLabel: rivalLabel,
            referenceLine: 0.5,
            referenceLabel: "50%",
            description: `同一策略控制双方时，${heroLabel} 与 ${rivalLabel} 的综合对局胜率（含先手与后手），反映当前版本武将平衡。`,
            detail: selfPlayRoleDetail(0, "all"),
            secondaryDetail: selfPlayRoleDetail(1, "all"),
          },
          {
            id: "mirror_first_wr",
            category: "game",
            label: "自博弈先手",
            shortLabel: "先手胜率",
            read: (r) => selfPlayRoleMatches([r], 0, "first").rate,
            readWindow: (rs) => selfPlayRoleMatches(rs, 0, "first").rate,
            readSecondary: (r) => selfPlayRoleMatches([r], 1, "first").rate,
            readWindowSecondary: (rs) => selfPlayRoleMatches(rs, 1, "first").rate,
            unit: "%",
            color: "mint",
            secondaryColor: "gold",
            primaryLabel: `${heroLabel}先手`,
            secondaryLabel: `${rivalLabel}先手`,
            referenceLine: 0.5,
            referenceLabel: "50%",
            description: `同一策略自博弈中，${heroLabel} 与 ${rivalLabel} 各自执先手时的有效对局胜率。`,
            detail: selfPlayRoleDetail(0, "first"),
            secondaryDetail: selfPlayRoleDetail(1, "first"),
          },
          {
            id: "self_play_second_wr",
            category: "game",
            label: "自博弈后手",
            shortLabel: "后手胜率",
            read: (r) => selfPlayRoleMatches([r], 0, "second").rate,
            readWindow: (rs) => selfPlayRoleMatches(rs, 0, "second").rate,
            readSecondary: (r) => selfPlayRoleMatches([r], 1, "second").rate,
            readWindowSecondary: (rs) => selfPlayRoleMatches(rs, 1, "second").rate,
            unit: "%",
            color: "mint",
            secondaryColor: "gold",
            primaryLabel: `${heroLabel}后手`,
            secondaryLabel: `${rivalLabel}后手`,
            referenceLine: 0.5,
            referenceLabel: "50%",
            description: `同一策略自博弈中，${heroLabel} 与 ${rivalLabel} 各自执后手时的有效对局胜率。`,
            detail: selfPlayRoleDetail(0, "second"),
            secondaryDetail: selfPlayRoleDetail(1, "second"),
          },
        ];
        const kept = series.filter(
          (s) =>
            s.category !== "game" ||
            s.id === "mean_turns" ||
            s.id === "cutoff_rate" ||
            s.id === "terminal_ratio",
        );
        return [...gameDual, ...kept];
      })()
    : series;
  return list.filter(
    (s) =>
      (!s.asymmetricOnly || isAsymmetric) &&
      rows.some(
        (r) =>
          finite(s.read(r)) || (s.readSecondary ? finite(s.readSecondary(r)) : false),
      ),
  );
}

export function computeRollingSeries(rows: Row[], metric: SeriesDef, maWindow: number) {
  const w = Math.max(1, Math.floor(maWindow));
  const hasSecondary = !!(metric.readSecondary && metric.readWindowSecondary);
  const raw: (number | null)[] = new Array(rows.length);
  const smooth: (number | null)[] = new Array(rows.length);
  const secondaryRaw: (number | null)[] = new Array(rows.length).fill(null);
  const secondarySmooth: (number | null)[] = new Array(rows.length).fill(null);
  const slices: Row[][] = new Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const r = metric.read(rows[i]);
    raw[i] = finite(r) ? r : null;
    if (hasSecondary) {
      const r2 = metric.readSecondary!(rows[i]);
      secondaryRaw[i] = finite(r2) ? r2 : null;
    }
    if (w <= 1) {
      slices[i] = [rows[i]];
      smooth[i] = raw[i];
      if (hasSecondary) secondarySmooth[i] = secondaryRaw[i];
      continue;
    }
    let start = i;
    while (
      start > 0 &&
      i - start + 1 < w &&
      rows[start - 1].hp === rows[i].hp &&
      rows[start - 1].version === rows[start].version - 1
    ) {
      start--;
    }
    const slice = rows.slice(start, i + 1);
    slices[i] = slice;
    const v = metric.readWindow(slice);
    smooth[i] = finite(v) ? v : null;
    if (hasSecondary) {
      const v2 = metric.readWindowSecondary!(slice);
      secondarySmooth[i] = finite(v2) ? v2 : null;
    }
  }
  return { raw, smooth, secondaryRaw, secondarySmooth, slices };
}
