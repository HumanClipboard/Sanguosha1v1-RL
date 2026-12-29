import type { HeroId } from "../heroes";

export type Config = {
  deck: "standard" | "no-muniu";
  deck_encoder?: "classic" | "multi";
  hero: HeroId;
  hero_pool?: HeroId[];
  rival: HeroId | null;
  levels: number[];
  hours: number;
  seed: number;
  promote: number;
  demote: number;
  demote_after: number;
  eval_pairs: number;
  eval_every: number;
  anchor_threshold?: number;
  anchor_streak?: number;
  tables: number;
  budget: number;
  batch: number;
  epochs: number;
  algorithm: "staged" | "ppo" | "search";
  ppo_clip: number;
  group_alpha?: number;
  group_ramp?: number;
  entropy_coef: number;
  entropy_inner: number;
  entropy_final_ratio: number;
  belief_weight: number;
  plateau_evals: number;
  search_fraction: number;
  aux_weight: number;
  teacher_worlds: number;
  teacher_ms: number;
  replay_rounds: number;
  distill_weight: number;
  lr: number;
  critic_lr?: number | null;
  critic_layers?: number;
  compact?: boolean;
  typed_mixers?: boolean;
  public_weight?: number;
  gamma?: number;
  worlds: number;
  beta: number;
  clip: number;
  lam: number;
  grad_norm: number;
  freeze_every: number;
  history: number;
  pool_size: number;
  width: number;
  layers: number;
  heads: number;
};
export const algorithms = { staged: "PPO → 稀疏蒸馏", ppo: "纯 PPO", search: "全量搜索" };
export const modes = { ppo: "纯 PPO", hybrid: "PPO + 稀疏蒸馏", search: "全量搜索" };
export type Score = {
  games: number;
  wins: number;
  losses: number;
  draws: number;
  cutoffs: number;
  mean_turns: number | null;
  win_rate: number | null;
};
export type Gate = Score & {
  forward?: Score;
  by_matchup?: (Score & {hero: HeroId; rival: HeroId})[];
  elo?: number;
  anchor_elo?: number;
  anchor_streak?: number;
  anchor_deferred?: boolean;
  pairs?: number;
  next_anchor?: number;
  reverse?: Score;
  hp: number;
  anchor: number;
  candidate: number;
  promoted: boolean;
  demoted?: boolean;
  record?: boolean;
  reverse_record?: boolean;
  completed_at: number;
};

export function scoreReliable(s?: Score | null): boolean {
  return s != null && s.win_rate != null && s.cutoffs <= (s.games + s.cutoffs) * 0.05;
}

export function frozenTrend(evaluations: Gate[]) {
  // V1.2 has an overall score and two directional scores. Old records already
  // expose their forward score at the top level.
  const gates = evaluations.map(g => g.forward ? {...g, ...g.forward} : g);
  return gates.map((gate, i) => {
    const prev = gates[i - 1];
    const boundary = prev && (prev.hp !== gate.hp || prev.anchor !== gate.anchor);
    const comparable = !!prev && !boundary && scoreReliable(prev) && scoreReliable(gate);
    const reverseComparable = !!prev && !boundary && scoreReliable(prev.reverse) && scoreReliable(gate.reverse);
    return {
      gate,
      boundary: boundary ? (gate.hp < prev.hp ? "down" : gate.hp > prev.hp ? "up" : "anchor") : null,
      reliable: scoreReliable(gate),
      change: comparable ? (gate.win_rate! - prev.win_rate!) * 100 : null,
      reverseReliable: gate.reverse ? scoreReliable(gate.reverse) : null,
      reverseChange: reverseComparable ? (gate.reverse!.win_rate! - prev.reverse!.win_rate!) * 100 : null,
    };
  });
}
type GraphUsage = {
  calls: number; hits: number; captures: number; eager: number; rows: number;
  hit_rate: number | null; row_hit_rate: number | null;
};
export const beliefGrains = [
  ["face", "牌面"], ["kind", "牌种"], ["suit", "花色"], ["rank", "点数"],
] as const;
type Grain = (typeof beliefGrains)[number][0];
export type Metric = {
  training_graphs?: GraphUsage | null;
  samples: number;
  kl?: number;
  entropy?: number;
  group_entropy?: number | null;
  inner_entropy?: number | null;
  entropy_coefficient?: number | null;
  adv_std?: number;
  belief_samples?: number;
  belief?: Partial<Record<Grain, {
    n: number; prior_nll?: number; nll?: number; delta_nll?: number; ece?: number; brier?: number;
  }>>;
  ppo_buckets?: Record<"win" | "draw" | "loss" | "short" | "medium" | "long", {
    n: number; games?: number; adv_mean?: number; adv_std?: number; near_zero?: number; normalized_abs?: number;
    target_mse?: number; terminal_mse?: number;
  }>;
  policy_loss?: number;
  public_loss?: number;
  dynamic_loss?: number;
  belief_loss?: number;
  critic_lr?: number;
  critic_grad_norm?: number;
  teacher_samples?: number;
  teacher_kl?: number | null;
  teacher_pool?: number;
  replay_drawn?: number;
  replay_used?: number;
  replay_age?: number | null;
  aux_replayed?: number;
  aux_pool?: number;
  distill_kl?: number | null;
  distill_step_weight?: number;
  supervision_gpu_ms?: number;
  supervision_pack_ms?: number;
  policy_clip_fraction?: number | null;
  value_loss?: number;
  grad_norm?: number;
  mean_value?: number;
  value_saturation?: number;
  terminal_ev?: number | null;
  terminal_mse?: number;
  stage_mse?: (number | null)[];
  stage_counts?: number[];
  calibration?: [number, number | null, number | null][];
  score_mse?: number;
  score_bias?: number;
  outcome_mean?: number;
  outcome_square?: number;
  ece?: number;
  aux_turn_ce?: number | null;
  aux_hand_ce?: number | null;
  aux_ramp?: number | null;
  aux_response_ce?: number | null;
  aux_hp_ce?: number | null;
  aux_rival_hand_ce?: number | null;
  aux_outcome_ce?: number | null;
  search_probes?: number;
  search_complete?: number;
  holdout_gain?: number | null;
  accepted_gain?: number | null;
  terminal_samples?: number;
  collected_samples?: number;
  mean_return?: number;
  q_spread?: number;
  search_tv?: number;
  changed?: number;
  clip_fraction?: number;
  lr?: number;
  policy_steps?: number;
  batch_size?: number;
};
export type Pair = [number, number];
export type Row = Score & {
  group_alpha?: number;
  mode?: keyof typeof modes;
  next_mode?: keyof typeof modes;
  episodes?: number | null;
  lam?: number;
  search_samples?: number;
  search_probes?: number;
  search_limited?: boolean;
  search_line_limited?: boolean;
  search_timed_out?: boolean;
  search_depth?: number | null;
  search_depth_leaves?: number;
  search_available?: number[];
  search_selected?: number[];
  search_oversized?: number;
  time: number;
  version: number;
  hp: number;
  next_hp: number;
  seconds: number;
  samples: number;
  effective_samples?: number;
  terminal_samples?: number;
  sample_rate: number;
  peak_mib: number;
  reserved_mib?: number;
  rollout_s: number;
  search_s?: number;
  search_lines?: number;
  search_nodes?: number;
  censored_worlds?: number;
  opponents?: number[];
  pool_size?: number;
  engine_s: number;
  optimize_s: number;
  micro_batch?: number;
  prefetch?: boolean;
  mean_micro_batch?: number;
  encoding_s?: number;
  encoding_wait_s?: number;
  pfsp?: { version: number; games: number; recent_score: number; probability: number }[];
  eval_s: number;
  steps: number;
  inference_batch: number;
  inference_calls?: number;
  inference_graphs?: GraphUsage | null;
  inference_positions?: number;
  weight_loads?: number;
  by_learner: Score[];
  self_play?: Score;
  self_play_seats?: Score[];
  by_history?: Score[];
  history_versions?: (number | null)[];
  history_scores?: (number | null)[];
  by_hp: Record<string, Score>;
  roles: Metric[];
  evaluation: Gate | null;
  elo?: number;
  rival_decisions?: Row["decisions"];
  decisions: Record<"fire" | "pay" | "rescue" | "save_self", Pair> & {
    rescue_one?: Pair; rescue_many?: Pair;
  };
};

export type Live = {
  updates?: [number, number] | null;
  elo?: number;
  bf16?: boolean;
  group_alpha?: number;
  group_start?: number;
  schema?: string;
  train_schema?: string;
  view?: number;
  pid?: number;
  status: string;
  phase: string;
  version: number;
  checkpoint: number;
  device?: string;
  time: number;
  elapsed: number;
  samples?: number;
  total_samples?: number;
  episode_target?: number | null;
  error?: string;
  games?: Score | null;
  course?: {
    hp: number;
    stage: number;
    mode?: keyof typeof modes;
    plan?: { anchor_pending?: boolean; invalid?: number; reason?: "cutoffs" | "plateau" | null; stalled: number; switched: number | null; baseline: number[] | null };
    reverse?: boolean;
    anchor: number;
    anchor_streak?: number;
    due: number;
    low?: number;
    best?: Record<string, Gate>;
    reverse_best?: Record<string, Score & { candidate: number; anchor: number }>;
    evaluating: boolean;
    done: number;
    last: Gate | null;
  };
};
export type Report = {
  local?: boolean;
  busy: boolean;
  name: string | null;
  names: string[];
  active: string | null;
  time: number;
  gpu: {
    name: string;
    usage: number;
    used: number;
    total: number;
    temp: number;
  } | null;
  defaults: Config;
  config?: Config;
  live?: Live;
  can_resume?: boolean;
  rows: Row[];
  evaluations?: Gate[];
};
export function modelVersion(live: Live) {
  if (live.train_schema === "sgs-ppo-pfsp-2") return "RL V1.2 R2";
  if (live.train_schema === "sgs-ppo-pfsp-1") return "RL V1.2";
  if (live.schema === "combat-search-4") return "v4";
  if (live.schema === "combat-search-3") return "v3";
  return live.schema ?? "未知版本";
}

export const deckLabel = (deck: Config["deck"]) =>
  deck === "no-muniu" ? "160 张 · 143 种牌面" : "161 张 · 144 种牌面";

export const deckEncoderLabel = (encoder: Config["deck_encoder"]) =>
  encoder === "multi" ? "多层牌组查询" : "经典牌面记忆";

export function firstDuelEvaluation(anchor: number, interval: number) {
  return anchor + Math.min(interval, 500);
}

// v3 displays its historical flat-entropy settings, but its snapshots
// predate hand prediction and the two v4 exploration controls.
export function settingsForNewRun(report: Report): Config {
  const { config, defaults, live } = report;
  if (!config) return defaults;
  if (live?.schema !== "combat-search-3") return config;
  const { belief_weight, entropy_inner, entropy_final_ratio } = defaults;
  return { ...config, belief_weight, entropy_inner, entropy_final_ratio };
}

export type Command =
  | { op: "start"; name?: string; config: Config }
  | { op: "status"; name?: string; before?: number }
  | { op: "pause" | "resume"; name: string };
export const statusNames: Record<string, string> = {
  running: "训练中",
  starting: "启动中",
  pausing: "等待本轮结束",
  paused: "已暂停",
  completed: "已完成",
  failed: "已中断",
};
export const phases: Record<string, string> = {
  setup: "加载模型",
  collect: "自博弈采集",
  optimize: "网络更新",
  evaluate: "冻结评估",
  saving: "保存检查点",
  ready: "提交指标",
  idle: "空闲",
};
export const fmt = (x?: number | null, digits = 0) =>
  x == null || !Number.isFinite(x)
    ? "—"
    : x.toLocaleString("zh-CN", { maximumFractionDigits: digits });
export const pct = (x?: number | null) =>
  x == null || !Number.isFinite(x) ? "—" : (x * 100).toFixed(1) + "%";
export const ratio = ([n, d]: Pair) => (d ? pct(n / d) : "—");
// A page can start midway through a level. Always expose the real window.
export function recent(rows: Row[], end = rows.length - 1, limit = 50) {
  let wins = 0, games = 0, rounds = 0, mainWins = 0, mainGames = 0;
  for (let i = end; i >= 0 && rounds < limit; i--) {
    const row = rows[i];
    if ((row.mode ?? "search") !== (rows[end].mode ?? "search") || row.hp !== rows[end].hp || row.version !== rows[end].version - rounds) break;
    const main = row.by_hp[row.hp];
    mainWins += main?.wins ?? 0;
    mainGames += main?.games ?? 0;
    wins += row.wins;
    games += row.games;
    rounds++;
  }
  return { wins, games, rounds, rate: games ? wins / games : null,
    mainRate: mainGames ? mainWins / mainGames : null, mainGames };
}

export function rollingSlice(rows: Row[], end: number, size: number): Row[] {
  const w = Math.max(1, Math.floor(size));
  return rows.slice(Math.max(0, end - w + 1), end + 1);
}

// Use one contiguous run of the same algorithm and HP. Engine and search
// time are included in rollout_s. Weight rates by totals, never by rounds.
export function performanceWindow(rows: Row[], limit: number) {
  const { rounds } = recent(rows, rows.length - 1, limit);
  if (!rounds) return null;
  const window = rows.slice(-rounds);
  const sum = (get: (r: Row) => number) => window.reduce((n, r) => n + get(r), 0);
  const total = sum(r => r.seconds);
  const rollout = sum(r => r.rollout_s);
  const engine = sum(r => r.engine_s);
  const search = sum(r => r.search_s ?? 0);
  const update = sum(r => r.optimize_s);
  const evaluation = sum(r => r.eval_s);
  if (!(total > 0) || ![total, rollout, engine, search, update, evaluation].every(Number.isFinite)) return null;
  const phases = [
    { label: "推理与调度", seconds: Math.max(0, rollout - engine - search), color: "var(--mint)" },
    { label: "规则与投影", seconds: engine, color: "#80b6ec" },
    { label: "搜索", seconds: search, color: "#ce9be5" },
    { label: "网络更新", seconds: update, color: "var(--gold)" },
    { label: "冻结评估", seconds: evaluation, color: "#e58e78" },
    { label: "其他", seconds: Math.max(0, total - rollout - update - evaluation), color: "#91a3a7" },
  ].filter(p => p.seconds > 0);
  const calls = sum(r => r.inference_calls ?? NaN);
  const positions = sum(r => r.inference_positions ?? NaN);
  const loads = sum(r => r.weight_loads ?? NaN);
  const samples = sum(r => r.samples);
  const effective = sum(r => r.effective_samples ?? NaN);
  const reserved = Math.max(...window.map(r => r.reserved_mib ?? NaN));
  return {
    phases, total, rounds, first: window[0].version, last: window.at(-1)!.version,
    slowest: phases.reduce((a, b) => a.seconds >= b.seconds ? a : b),
    allocated: Math.max(...window.map(r => r.peak_mib)),
    reserved: Number.isFinite(reserved) ? reserved : null,
    positionsPerSecond: rollout > 0 && Number.isFinite(positions) ? positions / rollout : null,
    loadsPerRound: Number.isFinite(loads) ? loads / rounds : null,
    callsPerRound: Number.isFinite(calls) ? calls / rounds : null,
    retained: samples > 0 && Number.isFinite(effective) ? effective / samples : null,
  };
}

export function sumRole(
  rows: Row[],
  role: 0 | 1,
  key: keyof Row["decisions"],
): Pair {
  let n = 0, d = 0;
  for (const r of rows) {
    const pair = role === 0 ? r.decisions?.[key] : r.rival_decisions?.[key];
    if (!pair) continue;
    n += pair[0];
    d += pair[1];
  }
  return [n, d];
}

export type RescueLevel = "empty" | "low_n" | "ok" | "warn" | "alert";

export function rescueStatus([n, d]: Pair): {
  rate: number | null;
  level: RescueLevel;
  label: string;
} {
  if (d <= 0) return { rate: null, level: "empty", label: "无机会" };
  const r = n / d;
  if (d < 20) return { rate: r, level: "low_n", label: "样本少" };
  if (r >= 0.1) return { rate: r, level: "alert", label: "异常偏高" };
  if (r >= 0.05) return { rate: r, level: "warn", label: "偏高" };
  return { rate: r, level: "ok", label: "正常" };
}

// A belief sample is one decision, but each grain contains a different
// number of uncertain counts. Only those counts enter its NLL and Brier.
export function beliefWindow(rows: Row[], role: number, grain: Grain) {
  let n = 0, gain = 0, prior = 0, model = 0, brier = 0;
  for (const row of rows) {
    const score = row.roles[role]?.belief?.[grain];
    if (!score?.n || score.delta_nll == null) continue;
    n += score.n;
    gain += score.n * score.delta_nll;
    prior += score.n * (score.prior_nll ?? NaN);
    model += score.n * (score.nll ?? NaN);
    brier += score.n * (score.brier ?? NaN);
  }
  const mean = (sum: number) => Number.isFinite(sum) ? sum / n : null;
  return n ? { n, gain: gain / n, prior: mean(prior), model: mean(model), brier: mean(brier) } : null;
}

export function graphWindow(rows: Row[], role?: number) {
  let hits = 0, calls = 0, cached = 0, total = 0;
  for (const row of rows) {
    const g = role == null ? row.inference_graphs : row.roles[role]?.training_graphs;
    if (!g) continue;
    hits += g.hits;
    calls += g.calls;
    if (g.rows && g.row_hit_rate != null) {
      cached += g.row_hit_rate * g.rows;
      total += g.rows;
    }
  }
  return { batches: calls ? hits / calls : null, samples: total ? cached / total : null };
}

// Win/loss/draw partition each learner's decisions once. The length
// buckets describe the same decisions and must not be counted again.
function advantageStd(rows: Row[], role: number) {
  let n = 0, first = 0, second = 0;
  for (const row of rows) {
    const m = row.roles[role];
    if (!m?.samples || m.adv_std == null) continue;
    const buckets = m.ppo_buckets;
    if (!buckets) return rows.length === 1 ? m.adv_std : null;
    for (const b of [buckets.win, buckets.loss, buckets.draw]) {
      if (!b?.n) continue;
      if (b.adv_mean == null || b.adv_std == null) return null;
      n += b.n;
      first += b.n * b.adv_mean;
      second += b.n * (b.adv_std ** 2 + b.adv_mean ** 2);
    }
  }
  return n ? Math.sqrt(Math.max(0, second / n - (first / n) ** 2)) : null;
}

export function weightedEntropy(m?: Metric, innerWeight?: number) {
  if (innerWeight == null || m?.group_entropy == null || m.inner_entropy == null) return null;
  return m.group_entropy + innerWeight * m.inner_entropy;
}

export function pooledMetric(
  rows: Row[],
  end: number,
  size: number,
  id: string,
  role: 0 | 1,
  innerWeight?: number,
): number | null {
  const cur = rows[end];
  if (!cur) return null;
  const w = Math.max(1, Math.floor(size));
  const slice = rollingSlice(rows, end, w);

  if (id === "rolling") return role === 0 ? recent(rows, end, w).rate : null;
  if (id === "rolling_main") return role === 0 ? recent(rows, end, w).mainRate : null;

  if (id === "entropy_coefficient") {
    // Both learners use the same elapsed time at the start of the update.
    return role === 0 ? cur.roles.find(m => m.entropy_coefficient != null)?.entropy_coefficient ?? null : null;
  }
  if (id === "adv_std") return advantageStd(slice, role);
  if (id === "inference_graphs" || id === "training_graphs" ||
      id === "inference_graph_rows" || id === "training_graph_rows") {
    const shared = id.startsWith("inference");
    if (shared && role === 1) return null;
    const usage = graphWindow(slice, shared ? undefined : role);
    return id.endsWith("_rows") ? usage.samples : usage.batches;
  }

  if (id === "single") {
    let wins = 0, games = 0;
    for (const r of slice) {
      wins += r.wins ?? 0;
      games += r.games ?? 0;
    }
    return games ? wins / games : null;
  }

  if (id === "learner_wr" || id === "history_wr" || id === "current_wr" ||
      id === "first_wr" || id === "second_wr") {
    let wins = 0, losses = 0, games = 0;
    for (const r of slice) {
      const s = id === "learner_wr" ? r.by_learner?.[role]
        : id === "history_wr" ? r.by_history?.[role]
        : id === "current_wr" ? r.self_play
        : r.self_play_seats?.[id === "first_wr" ? 0 : 1];
      if (!s) continue;
      wins += s.wins ?? 0;
      losses += s.losses ?? 0;
      games += s.games ?? 0;
    }
    return games ? (role === 0 ? wins : losses) / games : null;
  }

  if (id === "turns") {
    let turns = 0, games = 0;
    for (const r of slice) {
      if (!r.games || r.mean_turns == null) continue;
      turns += r.mean_turns * r.games;
      games += r.games;
    }
    return games ? turns / games : null;
  }

  if (id === "inference_batch") {
    let positions = 0, calls = 0;
    for (const r of slice) {
      if (!r.inference_calls || r.inference_positions == null) continue;
      calls += r.inference_calls;
      positions += r.inference_positions;
    }
    return calls ? positions / calls : null;
  }

  if (id === "rate" || id === "effective_rate" || id === "games_hour") {
    let samples = 0, seconds = 0;
    for (const r of slice) {
      if (!r.seconds || r.seconds <= 0) continue;
      const n = id === "games_hour" ? r.games * 3600 :
        id === "effective_rate" ? r.effective_samples : r.samples;
      if (n == null) continue;
      samples += n;
      seconds += r.seconds;
    }
    return seconds > 0 ? samples / seconds : null;
  }

  if (id === "terminal_ev" || id === "terminal_mse" || id === "ece" || id === "score_mse") {
    if (cur.roles?.[role]?.terminal_mse == null) return null;
    const f = forecastWindow(slice, role);
    if (!f) return null;
    if (id === "terminal_ev") return f.ev;
    if (id === "terminal_mse") return f.mse;
    if (id === "ece") return f.ece;
    return f.mse / 4;
  }

  if (id === "stage0" || id === "stage1" || id === "stage2") {
    const k = Number(id.slice(5));
    if (cur.roles?.[role]?.stage_mse == null) return null;
    let num = 0, den = 0;
    for (const r of slice) {
      const m = r.roles?.[role];
      const v = m?.stage_mse?.[k];
      if (v == null || !Number.isFinite(v)) continue;
      const wt = m.stage_counts?.[k] ?? m.samples ?? 0;
      if (wt > 0) {
        num += v * wt;
        den += wt;
      }
    }
    return den > 0 ? num / den : null;
  }

  if (id === "belief_face" || id === "belief_kind" || id === "belief_suit" || id === "belief_rank") {
    return beliefWindow(slice, role, id.slice(7) as Grain)?.gain ?? null;
  }

  if (
    id === "entropy" ||
    id === "group_entropy" ||
    id === "inner_entropy" ||
    id === "weighted_entropy" ||
    id === "clip_fraction" ||
    id === "value_saturation" ||
    id === "kl" ||
    id === "value_loss" ||
    id === "mean_value" ||
    id === "aux_turn_ce" ||
    id === "aux_hand_ce" ||
    id === "aux_response_ce" ||
    id === "aux_hp_ce" ||
    id === "aux_rival_hand_ce" ||
    id === "aux_outcome_ce" ||
    id === "policy_clip_fraction"
  ) {
    if (id !== "weighted_entropy" && id.startsWith("aux_") && cur.roles?.[role]?.[id] == null) return null;
    let num = 0, den = 0, sumV = 0, cnt = 0;
    for (const r of slice) {
      const m = r.roles?.[role];
      if (!m) continue;
      const v = id === "weighted_entropy" ? weightedEntropy(m, innerWeight) : m[id];
      if (v == null || !Number.isFinite(v)) continue;
      const wt = m.samples > 0 ? m.samples : 0;
      if (wt > 0) {
        num += v * wt;
        den += wt;
      }
      sumV += v;
      cnt++;
    }
    if (!cnt) return null;
    return den > 0 ? num / den : sumV / cnt;
  }

  if (id === "q_spread" || id === "search_tv" || id === "changed") {
    if (cur.mode === "ppo") return null;
    let num = 0, den = 0, sumV = 0, cnt = 0;
    for (const r of slice) {
      if (r.mode === "ppo") continue;
      const m = r.roles?.[role];
      const v = m?.[id];
      if (v == null || !Number.isFinite(v)) continue;
      const wt = m.teacher_samples ?? m.samples ?? 0;
      if (wt > 0) {
        num += v * wt;
        den += wt;
      }
      sumV += v;
      cnt++;
    }
    if (!cnt) return null;
    return den > 0 ? num / den : sumV / cnt;
  }

  if (id === "holdout_gain") {
    if (cur.mode === "ppo") return null;
    let num = 0, den = 0;
    for (const r of slice) {
      if (r.mode === "ppo") continue;
      const m = r.roles?.[role];
      const v = m?.holdout_gain;
      if (v == null || !Number.isFinite(v)) continue;
      const wt = m.search_complete ?? 1;
      if (wt > 0) {
        num += v * wt;
        den += wt;
      }
    }
    return den > 0 ? num / den : null;
  }

  if (id === "teacher_samples" || id === "replay_used" || id === "distill_step_weight") {
    if (cur.mode !== "hybrid") return null;
    let sumV = 0, cnt = 0;
    for (const r of slice) {
      if (r.mode !== "hybrid") continue;
      const v = r.roles?.[role]?.[id];
      if (v == null || !Number.isFinite(v)) continue;
      sumV += v;
      cnt++;
    }
    return cnt > 0 ? sumV / cnt : null;
  }

  if (id === "distill_kl") {
    if (cur.mode !== "hybrid") return null;
    let num = 0, den = 0, sumV = 0, cnt = 0;
    for (const r of slice) {
      if (r.mode !== "hybrid") continue;
      const m = r.roles?.[role];
      const v = m?.distill_kl;
      if (v == null || !Number.isFinite(v)) continue;
      const wt = (m.teacher_samples ?? 0) + (m.replay_used ?? 0);
      if (wt > 0) {
        num += v * wt;
        den += wt;
      }
      sumV += v;
      cnt++;
    }
    if (!cnt) return null;
    return den > 0 ? num / den : sumV / cnt;
  }

  if (id === "rescue" || id === "rescue_one" || id === "rescue_many" ||
      id === "save_self" || id === "fire" || id === "pay") {
    if (role === 1 && !slice.some((r) => r.rival_decisions != null)) return null;
    const [n, d] = sumRole(slice, role, id);
    return d ? n / d : null;
  }

  return null;
}
export const clock = (seconds: number) =>
  [
    Math.floor(seconds / 3600),
    Math.floor(seconds / 60) % 60,
    Math.floor(seconds % 60),
  ]
    .map((t) => String(t).padStart(2, "0"))
    .join(":");
export const date = (ts: number) =>
  new Date(ts * 1000 + 8 * 3600000)
    .toISOString()
    .slice(5, 19)
    .replace("T", " ");
export type LearnerSummary = {
  wins: number;
  losses: number;
  draws: number;
  games: number;
  heroRate: number | null;
  rivalRate: number | null;
};

export type RoleAvg = {
  entropy: number | null;
  kl: number | null;
  value_loss: number | null;
  mean_value: number | null;
  policy_clip_fraction: number | null;
  aux_turn_ce: number | null;
  aux_hand_ce: number | null;
  aux_response_ce: number | null;
  aux_hp_ce: number | null;
  aux_rival_hand_ce: number | null;
  aux_outcome_ce: number | null;
  q_spread: number | null;
  search_tv: number | null;
  changed: number | null;
};

const roleAvgKeys: (keyof RoleAvg)[] = [
  "entropy",
  "kl",
  "value_loss",
  "mean_value",
  "policy_clip_fraction",
  "aux_turn_ce",
  "aux_hand_ce",
  "aux_response_ce",
  "aux_hp_ce",
  "aux_rival_hand_ce",
  "aux_outcome_ce",
  "q_spread",
  "search_tv",
  "changed",
];

function emptyLearner(): LearnerSummary {
  return { wins: 0, losses: 0, draws: 0, games: 0, heroRate: null, rivalRate: null };
}

function emptyRoleAvg(): RoleAvg {
  return {
    entropy: null,
    kl: null,
    value_loss: null,
    mean_value: null,
    policy_clip_fraction: null,
    aux_turn_ce: null,
    aux_hand_ce: null,
    aux_response_ce: null,
    aux_hp_ce: null,
    aux_rival_hand_ce: null,
    aux_outcome_ce: null,
    q_spread: null,
    search_tv: null,
    changed: null,
  };
}

export function summarizeWindow(rows: Row[]): {
  rounds: number;
  byLearner: [LearnerSummary, LearnerSummary];
  edge: number | null;
  roles: [RoleAvg, RoleAvg];
  hasSearch: boolean;
} {
  const byLearner: [LearnerSummary, LearnerSummary] = [emptyLearner(), emptyLearner()];
  const roles: [RoleAvg, RoleAvg] = [emptyRoleAvg(), emptyRoleAvg()];
  if (!rows.length) {
    return { rounds: 0, byLearner, edge: null, roles, hasSearch: false };
  }
  for (const row of rows) {
    for (let i = 0; i < 2; i++) {
      const s = row.by_learner?.[i];
      if (!s) continue;
      byLearner[i].wins += s.wins;
      byLearner[i].losses += s.losses;
      byLearner[i].draws += s.draws;
      byLearner[i].games += s.games;
    }
  }
  for (const l of byLearner) {
    l.heroRate = l.games ? l.wins / l.games : null;
    l.rivalRate = l.games ? l.losses / l.games : null;
  }
  // A current-vs-current game belongs to both learners. It contributes
  // neither wins nor denominators to the comparison against old policies.
  const historical = [0, 1].map(i => {
    let wins = 0, games = 0;
    for (const row of rows) {
      const score = (row.by_history ?? row.by_learner)?.[i];
      wins += score?.wins ?? 0;
      games += score?.games ?? 0;
    }
    return games ? wins / games : null;
  });
  const edge = historical[0] != null && historical[1] != null
    ? (historical[0] - historical[1]) * 100 : null;

  let hasSearch = false;
  for (let i = 0; i < 2; i++) {
    for (const k of roleAvgKeys) {
      let totalSamples = 0;
      const items: { v: number; s: number }[] = [];
      for (const row of rows) {
        const m = row.roles?.[i];
        const v = m?.[k];
        if (v == null || !Number.isFinite(v)) continue;
        const teacherMetric = k === "changed" || k === "search_tv" || k === "q_spread";
        const s = teacherMetric ? (m.teacher_samples ?? m.samples) : m.samples;
        items.push({ v, s });
        totalSamples += s;
      }
      if (!items.length) continue;
      if (k === "q_spread") hasSearch = true;
      if (totalSamples > 0) {
        let sum = 0;
        for (const it of items) sum += it.v * it.s;
        roles[i][k] = sum / totalSamples;
      } else {
        let sum = 0;
        for (const it of items) sum += it.v;
        roles[i][k] = sum / items.length;
      }
    }
  }
  return { rounds: rows.length, byLearner, edge, roles, hasSearch };
}

export const sum = (rows: Row[], key: keyof Row["decisions"]): Pair =>
  sumRole(rows, 0, key);

export async function request(
  command: Command,
  signal?: AbortSignal,
): Promise<Report> {
  const res = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-SGS-Studio": "1" },
    body: JSON.stringify(command),
    signal,
  });
  const json = await res.json();
  if (!res.ok) {
    const msg = json.detail;
    throw Error(
      Array.isArray(msg)
        ? msg.map((e) => e.loc.slice(1).join(".") + " " + e.msg).join(" / ")
        : msg || "服务暂不可用",
    );
  }
  return json;
}

// Count distinct new labels separately from the number of times older labels
// contributed a gradient. Older protocols do not carry replay counters.
export function supervisionWindow(rows: Row[], role: number) {
  let rounds = 0, hybrid = 0, fresh = 0, drawn = 0, used = 0, aux = 0;
  let covered = 0, age = 0, gpu = 0, complete = 0;
  for (const r of rows) {
    const m = r.roles[role];
    if (m?.replay_used == null) continue;
    rounds++;
    aux += m.aux_replayed ?? 0;
    gpu += m.supervision_gpu_ms ?? 0;
    if (r.mode !== "hybrid") continue;
    hybrid++;
    complete += m.search_complete ?? 0;
    fresh += m.teacher_samples ?? 0;
    drawn += m.replay_drawn ?? 0;
    used += m.replay_used;
    age += (m.replay_age ?? 0) * m.replay_used;
    if ((m.teacher_samples ?? 0) + m.replay_used > 0) covered++;
  }
  return rounds ? {rounds, hybrid, fresh, complete, drawn, used, aux, gpu: gpu/rounds,
    age: used ? age/used : null, coverage: hybrid ? covered/hybrid : null} : null;
}

// Pool sufficient statistics. Averaging per-round EV or ECE is not equivalent.
export function forecastWindow(rows: Row[], role: number) {
  const bins = Array.from({ length: 10 }, () => ({ n: 0, p: 0, y: 0 }));
  let n = 0, mse = 0, bias = 0, first = 0, second = 0;
  for (const r of rows) {
    const m = r.roles[role];
    if (!m?.calibration || m.terminal_mse == null || m.score_bias == null ||
        m.outcome_mean == null || m.outcome_square == null || !m.samples) continue;
    n += m.samples;
    mse += m.terminal_mse * m.samples;
    bias += m.score_bias * 2 * m.samples;
    first += m.outcome_mean * m.samples;
    second += m.outcome_square * m.samples;
    m.calibration.forEach(([count, pred, outcome], i) => {
      if (!count || pred == null || outcome == null) return;
      bins[i].n += count;
      bins[i].p += count * pred;
      bins[i].y += count * outcome;
    });
  }
  if (!n) return null;
  const variance = second/n - (first/n)**2;
  const ev = variance > 1e-12 ? 1 - Math.max(0, mse/n - (bias/n)**2) / variance : null;
  let ece = 0;
  for (const b of bins) {
    if (!b.n) continue;
    ece += Math.abs(b.p - b.y);
    b.p /= b.n;
    b.y /= b.n;
  }
  return { n, mse: mse/n, ev, ece: ece/n, bins };
}
