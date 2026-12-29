import React, { Fragment, useState } from "react";
import {
  Activity,
  Brain,
  ChevronRight,
  Cpu,
  Flag,
  Layers,
  List,
  Loader2,
  Settings2,
  Timer,
} from "lucide-react";
import { heroName, portraitStyle, profile, rivalName } from "../heroes";
import { EvalPanel } from "./EvalPanel";
import { PpoChart } from "./PpoChart";
import {
  beliefGain,
  compactNumber,
  cutoffRate,
  finite,
  matches,
  optimizerMetric,
  roundRoleRates,
  shared,
  totals,
} from "./ppoMetrics";
import { Specs } from "./Setup";
import {
  clock,
  date,
  deckLabel,
  fmt,
  pct,
  phases,
  type Config,
  type Gate,
  type Live,
  type Report,
  type Row,
} from "./types";
import "./ppo.css";

export type MonitorProps = {
  report: Report;
  older: boolean;
  back?: (first: number) => void;
  newer?: () => void;
  latest: () => void;
  hasMore?: boolean;
  loadingMore?: boolean;
  onLoadMore?: (targetRounds?: number) => void;
};

function Banner({ cfg, live, gpu }: { cfg: Config; live: Live; gpu: Report["gpu"] }) {
  const isBlank = cfg.hero === "blank4" && cfg.rival === "blank4" && !cfg.hero_pool?.length;
  const course = live.course;
  const current = live.phase === "saving" || live.phase === "ready" ? live.version : live.version + 1;
  const active = live.status === "running" || live.status === "pausing";
  const targetSec = Math.max(1, cfg.hours * 3600);
  const pctTime = Math.min(100, (live.elapsed / targetSec) * 100);
  const counter =
    live.phase === "collect"
      ? `${compactNumber(live.samples ?? 0)} / ${compactNumber(cfg.budget)} 决策`
      : live.phase === "optimize" && live.updates
        ? `${live.updates[0]} / ${live.updates[1]} 步`
        : live.phase === "evaluate" && course
          ? `${course.done} / ${2 * cfg.eval_pairs} 局`
          : "";
  const match = cfg.hero_pool?.length ? (
    `${cfg.hero_pool.length} 名武将联合训练`
  ) : (
    <>
      {heroName(cfg.hero)} <i>对</i>{" "}
      {cfg.rival ? rivalName(cfg.rival) : `${course?.hp ?? cfg.levels[0]}血白板`}
    </>
  );
  return (
    <section className="rl-banner ppo-hero">
      <div className="rl-match">
        {!cfg.hero_pool?.length && (
          <img alt="" style={portraitStyle(cfg.hero)} src={profile(cfg.hero).skins[0].portrait} />
        )}
        <div className="rl-duel">{match}</div>
        <div className="ppo-badges">
          <span>{isBlank ? "共享策略 · 无技能" : "共享策略"}</span>
          <span className="mono">{cfg.deck === "no-muniu" ? "160 牌" : "161 牌"}</span>
          <span className="mono">{cfg.tables} 桌</span>
          {live.bf16 != null && <span className="mint">{live.bf16 ? "BF16" : "FP32"}</span>}
        </div>
      </div>
      <div className="ppo-stage">
        <div className="ppo-stage-head">
          <strong className="mono">
            {active
              ? `#${current} · ${phases[live.phase] ?? live.phase}`
              : `已保存 #${live.checkpoint}`}
          </strong>
          {counter && active && <span className="ppo-stage-counter mono">{counter}</span>}
        </div>
        <progress aria-label="计划训练时长" max={targetSec} value={Math.min(live.elapsed, targetSec)} />
        <small className="mono">
          {clock(live.elapsed)} / {cfg.hours}h · {pctTime.toFixed(1)}%
        </small>
      </div>
      <div className="ppo-device">
        <strong>
          <Cpu size={15} />
          <span>{gpu?.name.replace("NVIDIA GeForce ", "") ?? live.device?.toUpperCase() ?? "训练设备"}</span>
        </strong>
        <small className="mono">
          {gpu
            ? `${gpu.usage}% · ${(gpu.used / 1024).toFixed(1)}/${fmt(gpu.total / 1024)} GiB · ${gpu.temp}°C`
            : `Actor ${cfg.layers}L / Critic ${cfg.critic_layers ?? "—"}L · d=${cfg.width}`}
        </small>
      </div>
    </section>
  );
}

function MetricRow({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone?: "mint" | "gold" | "coral" | "sky";
}) {
  return (
    <div className="ppo-mrow">
      <dt>{label}</dt>
      <dd className={`mono ${tone ?? ""}`}>{value}</dd>
    </div>
  );
}

function TelemetryMatrix({
  rows,
  stats,
  cfg,
  roleNames,
}: {
  rows: Row[];
  stats: ReturnType<typeof totals>;
  cfg: Config;
  roleNames: readonly [string, string] | null;
}) {
  const last = rows.at(-1)!;
  const pool = last.pfsp;
  const klTone =
    stats.kl == null ? undefined : stats.kl > 0.03 ? "coral" : stats.kl > 0.018 ? "gold" : undefined;
  const clipTone =
    stats.clipFrac == null
      ? undefined
      : stats.clipFrac > 0.25
        ? "coral"
        : stats.clipFrac > 0.18
          ? "gold"
          : undefined;
  const entTone =
    stats.entropy == null ? undefined : stats.entropy < 0.12 ? "gold" : undefined;
  const deltaTone = (v?: number | null) =>
    v == null ? undefined : v > 0 ? "mint" : v < 0 ? "coral" : undefined;
  const lrPair =
    finite(stats.actorLr) || finite(stats.criticLr)
      ? `${finite(stats.actorLr) ? stats.actorLr.toExponential(1) : "—"} / ${finite(stats.criticLr) ? stats.criticLr.toExponential(1) : "—"}`
      : "—";

  return (
    <section className="ppo-matrix" aria-label="核心训练指标明细">
      {/* Card 1: PPO & Optimizer */}
      <div className="rl-box ppo-mcard">
        <div className="ppo-mcard-head">
          <h3>
            <Activity size={15} />
            PPO 优化指标
          </h3>
          <span>Actor / Critic</span>
        </div>
        <dl className="ppo-mlist">
          <MetricRow label="策略损失" value={fmt(stats.policyLoss, 4)} />
          <MetricRow label="价值损失 (Critic)" value={fmt(stats.valueLoss, 4)} />
          <MetricRow label="公开价值损失" value={fmt(stats.publicLoss, 4)} />
          <MetricRow label="归一化策略熵" value={fmt(stats.entropy, 3)} tone={entTone} />
          <MetricRow
            label="熵系数"
            value={finite(stats.entropyCoef) ? stats.entropyCoef.toExponential(2) : "—"}
          />
          <MetricRow label="近似 KL 散度" value={fmt(stats.kl, 5)} tone={klTone} />
          <MetricRow label="策略裁剪率" value={pct(stats.clipFrac)} tone={clipTone} />
          <MetricRow label="平均估值" value={fmt(stats.meanValue, 4)} />
          <MetricRow label="平均回报" value={fmt(stats.meanReturn, 4)} />
          <MetricRow label="优势标准差" value={fmt(stats.advStd, 4)} />
          <MetricRow label="Actor 梯度范数" value={fmt(stats.actorGradNorm, 3)} />
          <MetricRow label="Critic 梯度范数" value={fmt(stats.criticGradNorm, 3)} />
          <MetricRow label="学习率 (Actor / Critic)" value={lrPair} />
          <MetricRow label="梯度更新步数" value={fmt(stats.steps, 0)} />
        </dl>
      </div>

      {/* Card 2: Belief & Auxiliary */}
      <div className="rl-box ppo-mcard">
        <div className="ppo-mcard-head">
          <h3>
            <Brain size={15} />
            猜牌与辅助预测
          </h3>
          <span>手牌推断 / 动态头</span>
        </div>
        <dl className="ppo-mlist compact">
          <MetricRow label="手牌推断损失" value={fmt(stats.beliefLoss, 4)} />
          <MetricRow label="动态预测损失" value={fmt(stats.dynamicLoss, 4)} />
          <MetricRow label="体力预测损失" value={fmt(stats.auxHpCe, 4)} />
          <MetricRow label="响应预测损失" value={fmt(stats.auxResponseCe, 4)} />
          <MetricRow label="回合预测损失" value={fmt(stats.auxTurnCe, 4)} />
        </dl>
        <div className="ppo-subtable-wrap">
          <div className="ppo-subtable-title">手牌推断 · 相对公开先验 ΔNLL</div>
          <table className="ppo-subtable">
            <thead>
              <tr>
                <th>维度</th>
                <th>先验 NLL</th>
                <th>模型 NLL</th>
                <th>增益 ΔNLL</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["牌种", stats.belief.kind],
                  ["花色", stats.belief.suit],
                  ["点数", stats.belief.rank],
                ] as const
              ).map(([label, item]) => (
                <tr key={label}>
                  <td>{label}</td>
                  <td className="mono">{item ? fmt(item.prior, 4) : "—"}</td>
                  <td className="mono">{item ? fmt(item.model, 4) : "—"}</td>
                  <td className={`mono ${deltaTone(item?.delta) ?? ""}`}>
                    {item ? `${item.delta >= 0 ? "+" : ""}${fmt(item.delta, 5)}` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <small className="ppo-subnote">ΔNLL 按可推断牌数加权，正值表示优于公开先验。</small>
        </div>
      </div>

      {/* Card 3: Self-Play & PFSP */}
      <div className="rl-box ppo-mcard">
        <div className="ppo-mcard-head">
          <h3>
            <Layers size={15} />
            自博弈与历史池
          </h3>
          <span>对局构成</span>
        </div>
        <dl className="ppo-mlist compact">
          <MetricRow label="自博弈有效局" value={fmt(stats.mirror.games)} />
          <MetricRow label="自博弈先手胜率" value={pct(stats.mirror.rate)} tone="sky" />
          <MetricRow
            label="自博弈平 / 截断"
            value={`${fmt(stats.mirror.draws)} / ${fmt(stats.mirror.cutoffs)}`}
          />
          <MetricRow label="历史池有效局" value={fmt(stats.history.games)} />
          <MetricRow
            label="历史池胜率"
            value={pct(stats.history.rate)}
            tone={stats.history.rate != null ? "mint" : undefined}
          />
          <MetricRow
            label="历史池平 / 截断"
            value={`${fmt(stats.history.draws)} / ${fmt(stats.history.cutoffs)}`}
          />
          <MetricRow label="终局样本占比" value={pct(stats.terminalRatio)} />
          <MetricRow label="平均单人回合" value={fmt(stats.turns, 1)} />
          <MetricRow
            label="历史池容量"
            value={
              pool?.length || last.pool_size
                ? `${pool?.length ?? last.pool_size} / ${cfg.pool_size}`
                : "—"
            }
          />
          {roleNames && (
            <>
              <MetricRow
                label={`${roleNames[0]} 自博弈胜率`}
                value={
                  stats.selfPlayByRole[0].games
                    ? `${pct(stats.selfPlayByRole[0].rate)} (先${pct(stats.selfPlayFirstByRole[0].rate)} / 后${pct(stats.selfPlaySecondByRole[0].rate)})`
                    : "—"
                }
                tone="mint"
              />
              {stats.history.games > 0 && (
                <>
                  <MetricRow
                    label={`${roleNames[0]} 历史池胜率`}
                    value={pct(stats.historyByRole[0].rate)}
                    tone="mint"
                  />
                  <MetricRow
                    label={`${roleNames[1]} 历史池胜率`}
                    value={pct(stats.historyByRole[1].rate)}
                    tone="gold"
                  />
                </>
              )}
            </>
          )}
        </dl>
        {!!pool?.length && (
          <details className="ppo-pool">
            <summary>
              <ChevronRight size={14} />
              <span>历史策略池明细（#{last.version} · {pool.length} 个快照）</span>
            </summary>
            <div className="ppo-table-wrap compact">
              <table>
                <thead>
                  <tr>
                    <th>版本</th>
                    <th>对局</th>
                    <th>近期得分</th>
                    <th>抽样概率</th>
                  </tr>
                </thead>
                <tbody>
                  {[...pool]
                    .sort((a, b) => b.probability - a.probability)
                    .map((item) => (
                      <tr key={item.version}>
                        <td className="mono">#{item.version}</td>
                        <td className="mono">{fmt(item.games)}</td>
                        <td className="mono">
                          {item.games ? (
                            <span className="ppo-inline-bar">
                              <span>{pct(item.recent_score)}</span>
                              <i style={{ width: `${Math.min(100, item.recent_score * 100)}%` }} />
                            </span>
                          ) : (
                            "待对局"
                          )}
                        </td>
                        <td className="mono">
                          <span className="ppo-inline-bar gold">
                            <span>{pct(item.probability)}</span>
                            <i style={{ width: `${Math.min(100, item.probability * 100)}%` }} />
                          </span>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </details>
        )}
      </div>
    </section>
  );
}

function TimingDrawer({ rows, stats }: { rows: Row[]; stats: ReturnType<typeof totals> }) {
  if (!stats.phases.length) return null;
  const rolloutPct = stats.phases.find((p) => p.shade === "mint")?.share;
  const updatePct = stats.phases.find((p) => p.shade === "gold")?.share;
  return (
    <details className="rl-box rl-fold ppo-drawer">
      <summary>
        <Timer size={16} />
        <span className="ppo-drawer-title">系统与耗时分析</span>
        <span className="ppo-drawer-summary mono">
          {fmt(stats.duration, 1)} 秒/轮 · 采集 {pct(rolloutPct)} / 更新 {pct(updatePct)} ·{" "}
          {fmt(stats.throughput, 0)} 决策/秒
          {stats.peakVramMib != null && ` · 显存 ${(stats.peakVramMib / 1024).toFixed(1)} GiB`}
        </span>
        <ChevronRight size={16} className="ppo-chev" />
      </summary>
      <div className="ppo-drawer-body">
        <div className="ppo-bar" aria-hidden="true">
          {stats.phases.map((p) => (
            <i key={p.label} data-color={p.shade} style={{ flex: p.share! }} />
          ))}
        </div>
        <div className="ppo-phase-row">
          {stats.phases.map((p) => (
            <div className="ppo-phase-chip" key={p.label}>
              <i data-color={p.shade} />
              <span>{p.label}</span>
              <b className="mono">{p.time.toFixed(2)} 秒</b>
              <small className="mono">{pct(p.share)}</small>
            </div>
          ))}
        </div>
        <dl className="ppo-numbers">
          <div>
            <dt>引擎步进耗时</dt>
            <dd className="mono">{fmt(stats.engine, 2)} 秒/轮</dd>
          </div>
          <div>
            <dt>编码耗时</dt>
            <dd className="mono">{finite(stats.encodingS) ? `${fmt(stats.encodingS, 2)} 秒/轮` : "—"}</dd>
          </div>
          <div>
            <dt>编码等待</dt>
            <dd className="mono">{finite(stats.waiting) ? `${fmt(stats.waiting, 2)} 秒/轮` : "—"}</dd>
          </div>
          <div>
            <dt>平均反传微批量</dt>
            <dd className="mono">{fmt(stats.meanMicroBatch, 1)}</dd>
          </div>
          <div>
            <dt>推理平均批量</dt>
            <dd className="mono">{fmt(stats.inferenceBatch, 1)}</dd>
          </div>
          <div>
            <dt>峰值分配显存</dt>
            <dd className="mono">
              {stats.peakVramMib != null ? `${(stats.peakVramMib / 1024).toFixed(2)} GiB` : "—"}
            </dd>
          </div>
          <div>
            <dt>预留显存上限</dt>
            <dd className="mono">
              {stats.reservedVramMib != null ? `${(stats.reservedVramMib / 1024).toFixed(2)} GiB` : "—"}
            </dd>
          </div>
          <div>
            <dt>历史权重加载</dt>
            <dd className="mono">{fmt(stats.weightLoads, 0)} 次</dd>
          </div>
        </dl>
        <small className="ppo-note">
          近 {rows.length} 轮均值。采集时间包含引擎步进，更新耗时包含编码等待；轮后检查点存盘另计。
        </small>
      </div>
    </details>
  );
}

function Parameters({ cfg, live }: { cfg: Config; live: Live }) {
  return (
    <details className="rl-box rl-fold ppo-drawer">
      <summary>
        <Settings2 size={16} />
        <span className="ppo-drawer-title">训练参数配置</span>
        <span className="ppo-drawer-summary mono">
          Actor {cfg.layers}L × {cfg.width}d ({cfg.heads}H) · Critic {cfg.critic_layers ?? "—"}L ·{" "}
          {deckLabel(cfg.deck)}
        </span>
        <ChevronRight size={16} className="ppo-chev" />
      </summary>
      <div className="ppo-drawer-body">
        <Specs cfg={cfg} live={live} />
        {cfg.hero_pool?.length ? (
          <p className="ppo-note">联合训练武将：{cfg.hero_pool.map(heroName).join("、")}</p>
        ) : !cfg.rival && cfg.levels.length > 1 ? (
          <p className="ppo-note">白板体力档位：{cfg.levels.join(" → ")}</p>
        ) : null}
      </div>
    </details>
  );
}

function Evaluations({
  gates,
  isAsymmetric,
  roleNames,
}: {
  gates: Gate[];
  isAsymmetric: boolean;
  roleNames: readonly [string, string] | null;
}) {
  if (!gates.length) return null;
  const last = gates.at(-1)!;
  return (
    <details className="rl-box rl-fold ppo-drawer">
      <summary>
        <Flag size={16} />
        <span className="ppo-drawer-title">冻结评测记录</span>
        <span className="ppo-drawer-summary mono">
          共 {gates.length} 次 · 最近 #{last.candidate} 对 #{last.anchor} · {pct(last.win_rate)}
          {finite(last.elo) && ` · Elo ${fmt(last.elo, 1)}`}
        </span>
        <ChevronRight size={16} className="ppo-chev" />
      </summary>
      <div className="ppo-drawer-body">
        <div className="ppo-table-wrap">
          <table>
            <thead>
              <tr>
                <th>候选轮次</th>
                <th>基准锚点</th>
                <th>胜 / 负 / 平</th>
                <th>截断率</th>
                {isAsymmetric && (
                  <th>{roleNames ? `${roleNames[0]} / ${roleNames[1]}` : "正 / 反角"}</th>
                )}
                <th>胜率</th>
                <th>Elo</th>
                <th>备注</th>
              </tr>
            </thead>
            <tbody>
              {[...gates].reverse().map((g) => {
                const cRate = cutoffRate(g.games, g.cutoffs);
                return (
                  <Fragment key={g.candidate}>
                    <tr>
                      <td className="mono">#{g.candidate}</td>
                      <td className="mono">#{g.anchor}</td>
                      <td className="mono">
                        {g.wins} / {g.losses} / {g.draws}
                      </td>
                      <td className={`mono ${cRate != null && cRate > 0.05 ? "coral" : ""}`}>
                        {cRate != null ? pct(cRate) : fmt(g.cutoffs)}
                      </td>
                      {isAsymmetric && (
                        <td className="mono">
                          {pct(g.forward?.win_rate)} / {pct(g.reverse?.win_rate)}
                        </td>
                      )}
                      <td className="mono mint">{pct(g.win_rate)}</td>
                      <td className="mono gold">{fmt(g.elo, 1)}</td>
                      <td>
                        {g.next_anchor != null ? (
                          <span className="ppo-pill gold mono">→ #{g.next_anchor}</span>
                        ) : g.promoted ? (
                          <span className="ppo-pill mint">晋级</span>
                        ) : g.demoted ? (
                          <span className="ppo-pill coral">降档</span>
                        ) : (
                          "—"
                        )}
                      </td>
                    </tr>
                    {!!g.by_matchup?.length && (
                      <tr>
                        <td colSpan={isAsymmetric ? 8 : 7}>
                          <details className="ppo-pool">
                            <summary>
                              <ChevronRight size={13} />
                              <span>按武将配对查看（{g.by_matchup.length} 组）</span>
                            </summary>
                            <div className="ppo-matchup-grid">
                              {g.by_matchup.map((s) => (
                                <div key={s.hero + "-" + s.rival} className="ppo-matchup-chip">
                                  <span>
                                    {heroName(s.hero)} vs {heroName(s.rival)}
                                  </span>
                                  <b className="mono">{pct(s.win_rate)}</b>
                                  <small className="mono">
                                    {s.games}局 · 截断{s.cutoffs}
                                  </small>
                                </div>
                              ))}
                            </div>
                          </details>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
        <small className="ppo-note">
          按相同种子换座评测。胜率排除截断，Elo 将平局计为半分；锚点切换后胜率基准不同，跨锚点比较请参考 Elo。
        </small>
      </div>
    </details>
  );
}

const rateColumns = [
  { key: "history", label: "历史池" },
  { key: "first", label: "自博弈先手" },
  { key: "second", label: "自博弈后手" },
] as const;

function roundGroups(row: Row, names: string[], columns: readonly (typeof rateColumns)[number][]) {
  return names.map((name, index) => {
    const rates = roundRoleRates(row, index === 0 ? 0 : 1);
    return { name, metrics: columns.map(column => ({ ...column, score: rates[column.key] })) };
  });
}

function RoundDetails({ row, groups }: { row: Row; groups: ReturnType<typeof roundGroups> }) {
  return (
    <div className="ppo-expanded">
      <div className="ppo-exp-col">
        <h4>对局与对手</h4>
        <dl className="ppo-mlist compact">
          <MetricRow label="学习决策数" value={fmt(row.samples)} />
          <MetricRow label="有效局 / 截断" value={`${fmt(row.games)} / ${fmt(row.cutoffs)}`} />
          <MetricRow label="平均单人回合" value={fmt(row.mean_turns, 1)} />
          {groups.length ? groups.map(({ name, metrics }) => (
            <Fragment key={name}>
              {metrics.map(({ label, score }) => (
                <MetricRow
                  key={label}
                  label={name + " · " + label}
                  value={score.games ? pct(score.rate) + " (" + score.wins + " 胜 / " + score.games + " 局)" : "—"}
                />
              ))}
            </Fragment>
          )) : (
            <>
              <MetricRow label="自博弈先手胜率" value={pct(matches([row], "self_play_seats").rate)} tone="sky" />
              <MetricRow label="历史池胜率" value={pct(matches([row], "by_history").rate)} tone="mint" />
            </>
          )}
          <MetricRow
            label="历史对手版本"
            value={row.opponents?.length ? row.opponents.map((n) => "#" + n).join("、") : "仅自博弈"}
          />
          {row.evaluation && (
            <MetricRow
              label={`冻结评测 对 #${row.evaluation.anchor}`}
              value={`${pct(row.evaluation.win_rate)} (${row.evaluation.games}局)`}
              tone="gold"
            />
          )}
        </dl>
      </div>
      <div className="ppo-exp-col">
        <h4>PPO 与推断</h4>
        <dl className="ppo-mlist compact">
          <MetricRow label="策略损失" value={fmt(shared([row], "policy_loss"), 4)} />
          <MetricRow label="价值损失" value={fmt(shared([row], "value_loss"), 4)} />
          <MetricRow label="公开价值损失" value={fmt(shared([row], "public_loss"), 4)} />
          <MetricRow label="手牌推断损失" value={fmt(shared([row], "belief_loss"), 4)} />
          <MetricRow label="动态预测损失" value={fmt(shared([row], "dynamic_loss"), 4)} />
          <MetricRow label="牌种 / 花色 / 点数 ΔNLL" value={`${fmt(beliefGain([row], "kind"), 4)} / ${fmt(beliefGain([row], "suit"), 4)} / ${fmt(beliefGain([row], "rank"), 4)}`} />
          <MetricRow label="Actor / Critic 梯度" value={`${fmt(optimizerMetric(row, "grad_norm"), 3)} / ${fmt(optimizerMetric(row, "critic_grad_norm"), 3)}`} />
          <MetricRow label="梯度更新步数" value={fmt(optimizerMetric(row, "policy_steps"), 0)} />
        </dl>
      </div>
      <div className="ppo-exp-col">
        <h4>系统与耗时</h4>
        <dl className="ppo-mlist compact">
          <MetricRow label="自博弈采集" value={`${fmt(row.rollout_s, 2)} 秒`} />
          <MetricRow label="引擎步进" value={`${fmt(row.engine_s, 2)} 秒`} />
          <MetricRow label="PPO 更新" value={`${fmt(row.optimize_s, 2)} 秒`} />
          <MetricRow label="冻结评测" value={row.evaluation ? `${fmt(row.eval_s, 2)} 秒` : "—"} />
          <MetricRow label="编码等待" value={finite(row.encoding_wait_s) ? `${fmt(row.encoding_wait_s, 2)} 秒` : "—"} />
          <MetricRow label="平均微批量" value={fmt(row.mean_micro_batch, 1)} />
          <MetricRow label="峰值显存" value={row.peak_mib > 0 ? `${(row.peak_mib / 1024).toFixed(2)} GiB` : "—"} />
        </dl>
      </div>
    </div>
  );
}

function RoundTable({
  report,
  back,
  newer,
  hasMore,
  loadingMore,
  onLoadMore,
  roleNames,
}: MonitorProps & { roleNames: readonly [string, string] | null }) {
  const rows = report.rows;
  const [expanded, expand] = useState<number>();
  const hasHistory = rows.some((r) => matches([r], "by_history").games > 0);
  const names = roleNames ? [...roleNames] : [];
  const columns = rateColumns.filter(column => hasHistory || column.key !== "history");
  const span = names.length ? 2 : 1;
  const colCount = 10 + (names.length ? names.length * columns.length : hasHistory ? 2 : 1);
  return (
    <section className="rl-box ppo-rounds">
      <div className="ppo-panel-head">
        <h2>
          <List size={16} />
          <span>逐轮记录</span>
          <em className="mono">
            #{rows[0].version}–#{rows.at(-1)!.version} ({rows.length} 轮)
          </em>
        </h2>
        <div className="ppo-rounds-actions">
          <small>点击行展开明细 · 北京时间</small>
          {!onLoadMore && (back || newer) && (
            <div className="ppo-choices compact">
              {back && (
                <button type="button" onClick={() => back(rows[0].version)}>
                  更早
                </button>
              )}
              {newer && (
                <button type="button" onClick={newer}>
                  较新
                </button>
              )}
            </div>
          )}
        </div>
      </div>
      <div className="ppo-table-wrap">
        <table aria-label="共享策略逐轮记录">
          <thead>
            <tr>
              <th rowSpan={span}>轮次</th>
              <th rowSpan={span}>完成时间</th>
              <th rowSpan={span}>有效局 (截断%)</th>
              {names.length ? names.map(name => (
                <th key={name} className="ppo-role-head" scope="colgroup" colSpan={columns.length}>
                  {name}胜率
                </th>
              )) : (
                <>
                  {hasHistory && <th>历史池胜率</th>}
                  <th>自博弈先手胜率</th>
                </>
              )}
              <th rowSpan={span}>策略熵</th>
              <th rowSpan={span}>KL 散度</th>
              <th rowSpan={span}>裁剪率</th>
              <th rowSpan={span}>价值损失</th>
              <th rowSpan={span}>牌种 ΔNLL</th>
              <th rowSpan={span}>决策/秒</th>
              <th rowSpan={span}>用时</th>
            </tr>
            {!!names.length && (
              <tr>
                {names.map(name => (
                  <Fragment key={name}>
                    {columns.map(({ label }, i) => (
                      <th key={label} scope="col" className={i === 0 ? "ppo-role-start" : undefined}>{label}</th>
                    ))}
                  </Fragment>
                ))}
              </tr>
            )}
          </thead>
          <tbody>
            {[...rows].reverse().map((row) => {
              const open = row.version === expanded;
              const groups = roundGroups(row, names, columns);
              const cRate = cutoffRate(row.games, row.cutoffs);
              const kindGain = beliefGain([row], "kind");
              return (
                <Fragment key={row.version}>
                  <tr
                    onClick={() => expand(open ? undefined : row.version)}
                    aria-selected={open}
                  >
                    <td className="mono">
                      <button
                        type="button"
                        aria-expanded={open}
                        aria-label={`第 ${row.version} 轮详情`}
                      >
                        <ChevronRight size={13} />
                        <span>#{row.version}</span>
                        {row.evaluation && <em className="ppo-eval-tag">评测</em>}
                      </button>
                    </td>
                    <td className="mono muted-cell">{date(row.time)}</td>
                    <td className="mono">
                      {fmt(row.games)}
                      {cRate != null && cRate > 0 && (
                        <small className={cRate > 0.05 ? "coral" : ""}> ({pct(cRate)})</small>
                      )}
                    </td>
                    {groups.length ? groups.map(({ name, metrics }) => (
                      <Fragment key={name}>
                        {metrics.map(({ key, label, score }, i) => (
                          <td
                            key={label}
                            className={"mono" + (i === 0 ? " ppo-role-start" : "") + (key === "history" ? " mint" : "")}
                            title={name + " · " + label + " · " + score.wins + " 胜 / " + score.games + " 局"}
                          >
                            {pct(score.rate)}
                          </td>
                        ))}
                      </Fragment>
                    )) : (
                      <>
                        {hasHistory && <td className="mono mint">{pct(matches([row], "by_history").rate)}</td>}
                        <td className="mono">{pct(matches([row], "self_play_seats").rate)}</td>
                      </>
                    )}
                    <td className="mono">{fmt(shared([row], "entropy"), 3)}</td>
                    <td className="mono">{fmt(shared([row], "kl"), 5)}</td>
                    <td className="mono">{pct(shared([row], "policy_clip_fraction"))}</td>
                    <td className="mono">{fmt(shared([row], "value_loss"), 4)}</td>
                    <td
                      className={`mono ${kindGain == null ? "" : kindGain > 0 ? "mint" : "coral"}`}
                    >
                      {kindGain == null ? "—" : `${kindGain >= 0 ? "+" : ""}${fmt(kindGain, 4)}`}
                    </td>
                    <td className="mono">{fmt(row.sample_rate, 0)}</td>
                    <td className="mono">{fmt(row.seconds, 1)} 秒</td>
                  </tr>
                  {open && (
                    <tr className="ppo-detail-row">
                      <td colSpan={colCount}>
                        <RoundDetails row={row} groups={groups} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      {hasMore && onLoadMore && (
        <div className="ppo-rounds-foot">
          <button
            type="button"
            className="ppo-load-more"
            disabled={loadingMore}
            onClick={() => onLoadMore()}
          >
            {loadingMore && <Loader2 size={14} className="rl-spin" />}
            {loadingMore ? "正在加载…" : "加载更早 120 轮"}
          </button>
        </div>
      )}
    </section>
  );
}

const WINDOW_CHOICES = [
  { value: 1, label: "单轮" },
  { value: 10, label: "近 10 轮" },
  { value: 20, label: "近 20 轮" },
  { value: 50, label: "近 50 轮" },
  { value: 120, label: "近 120 轮" },
  { value: 0, label: "全部" },
] as const;

export function PpoMonitor(props: MonitorProps) {
  const { report, older, latest, hasMore = false, loadingMore = false, onLoadMore } = props;
  const { config: cfg, live, rows } = report;
  const [limit, choose] = useState(20);
  if (!live || !cfg) return null;

  const isAsymmetric = cfg.hero !== cfg.rival || !!cfg.hero_pool?.length;
  const roleNames: readonly [string, string] | null =
    !cfg.hero_pool?.length && cfg.hero !== cfg.rival
      ? [heroName(cfg.hero), rivalName(cfg.rival)]
      : null;
  const evaluations = report.evaluations ?? [];
  const lastEval = live.course?.last ?? evaluations.at(-1) ?? null;

  const window = limit === 0 ? rows : rows.slice(-limit);
  const count = window.length;
  const stats = totals(window);
  const end = window.at(-1);
  const gpu = report.active === report.name ? report.gpu : null;

  const ppoHealthTone =
    (stats.kl != null && stats.kl > 0.03) || (stats.clipFrac != null && stats.clipFrac > 0.25)
      ? "coral"
      : (stats.kl != null && stats.kl > 0.018) ||
          (stats.clipFrac != null && stats.clipFrac > 0.18) ||
          (stats.entropy != null && stats.entropy < 0.12)
        ? "gold"
        : "";
  const cutoffBad = stats.cutoffRate != null && stats.cutoffRate > 0.05;

  return (
    <div className="rl-stack ppo-monitor">
      <Banner live={live} cfg={cfg} gpu={gpu} />

      {older && (
        <div className="rl-back">
          <span>
            正在回看第 {rows[0]?.version}–{end?.version} 轮，顶部进度和冻结评测保持最新。
          </span>
          <button type="button" onClick={latest}>
            返回最新
          </button>
        </div>
      )}

      {!end ? (
        <div className="rl-box rl-empty">
          {older
            ? "本页没有记录"
            : live.status === "running" || live.status === "starting"
              ? "首轮完成后显示训练走势、冻结评测和核心指标。"
              : "本次实验还没有完整轮次。"}
        </div>
      ) : (
        <>
          <div className="ppo-scope-bar">
            <div className="ppo-scope-left">
              <span className="ppo-scope-label">统计窗口</span>
              <div role="group" aria-label="统计范围" className="ppo-choices compact">
                {WINDOW_CHOICES.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    aria-pressed={limit === opt.value}
                    onClick={() => choose(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <span className="ppo-scope-span mono">
                {count === 1
                  ? `#${end.version}`
                  : `#${window[0].version}–#${end.version} (${count} 轮)`}
              </span>
            </div>
            <div className="ppo-scope-right">
              <span className="mono">
                已加载 #{rows[0].version}–#{rows.at(-1)!.version} ({rows.length} 轮)
              </span>
              {hasMore && onLoadMore && (
                <button
                  type="button"
                  className="ppo-load-btn"
                  disabled={loadingMore}
                  onClick={() => onLoadMore()}
                >
                  {loadingMore && <Loader2 size={13} className="rl-spin" />}
                  {loadingMore ? "加载中…" : "加载更早 120 轮"}
                </button>
              )}
            </div>
          </div>

          <section className="rl-box ppo-kpis" aria-label="关键指标总览">
            <div className="ppo-kpi">
              <span className="ppo-kpi-label">{older ? "窗口末轮" : "训练进度"}</span>
              <b className="mono">#{older ? end.version : live.checkpoint}</b>
              <small className="mono">
                {older
                  ? `窗口 ${compactNumber(stats.decisions)} 决策`
                  : `累计 ${compactNumber(live.total_samples)} 决策`}{" "}
                · {fmt(stats.games)} 局
              </small>
            </div>
            <div className="ppo-kpi">
              <span className="ppo-kpi-label">冻结评测</span>
              <b className="mono mint">
                {lastEval ? pct(lastEval.win_rate) : live.course?.evaluating ? "评测中" : "待评测"}
              </b>
              <small className="mono">
                {lastEval
                  ? `#${lastEval.candidate} 对 #${lastEval.anchor}${finite(lastEval.elo) ? ` · Elo ${fmt(lastEval.elo, 1)}` : ""}`
                  : `第 ${live.course?.due ?? cfg.eval_every} 轮首次评测`}
              </small>
            </div>
            {stats.history.games > 0 ? (
              <div className="ppo-kpi">
                <span className="ppo-kpi-label">历史池胜率</span>
                <b className="mono mint">{pct(stats.history.rate)}</b>
                <small className="mono">
                  {fmt(stats.history.wins)} 胜 / {fmt(stats.history.games)} 局 · 池{" "}
                  {end.pfsp?.length ?? end.pool_size ?? "—"} 版
                </small>
              </div>
            ) : (
              <div className="ppo-kpi">
                <span className="ppo-kpi-label">自博弈先手胜率</span>
                <b className="mono sky">{pct(stats.mirror.rate)}</b>
                <small className="mono">
                  {fmt(stats.mirror.wins)} 胜 / {fmt(stats.mirror.games)} 局
                </small>
              </div>
            )}
            <div className={`ppo-kpi ${ppoHealthTone}`}>
              <span className="ppo-kpi-label">策略健康度</span>
              <b className="mono">
                <em>熵 </em>
                {fmt(stats.entropy, 3)}
              </b>
              <small className="mono">
                KL {fmt(stats.kl, 4)} · 裁剪 {pct(stats.clipFrac)}
              </small>
            </div>
            <div className={`ppo-kpi ${cutoffBad ? "coral" : ""}`}>
              <span className="ppo-kpi-label">对局质量</span>
              <b className="mono">
                {fmt(stats.turns, 1)}
                <em> 回合</em>
              </b>
              <small className="mono">
                先手 {pct(stats.mirror.rate)} · 截断 {pct(stats.cutoffRate)}
              </small>
            </div>
          </section>

          <div className="ppo-layout">
            <PpoChart
              rows={rows}
              isAsymmetric={isAsymmetric}
              roleNames={roleNames}
              evaluations={evaluations}
              hasMore={hasMore}
              loadingMore={loadingMore}
              onLoadSpan={onLoadMore}
            />
            <EvalPanel live={live} cfg={cfg} evaluations={evaluations} />
          </div>

          <TelemetryMatrix
            rows={window}
            stats={stats}
            cfg={cfg}
            roleNames={roleNames}
          />

          <TimingDrawer rows={window} stats={stats} />
        </>
      )}

      {!!evaluations.length && (
        <Evaluations
          gates={evaluations}
          isAsymmetric={isAsymmetric}
          roleNames={roleNames}
        />
      )}
      <Parameters cfg={cfg} live={live} />
      {end && <RoundTable {...props} roleNames={roleNames} />}
    </div>
  );
}
