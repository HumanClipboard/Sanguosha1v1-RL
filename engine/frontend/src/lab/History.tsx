import React, { Fragment, useState } from "react";
import { ChevronRight, ChevronLeft, Rows3 } from "lucide-react";
import { heroName } from "../heroes";
import { fmt, date, pct, Row, Pair, modes, beliefGrains, weightedEntropy } from "./types";

function pair(p: Pair) {
  return fmt(p[0]) + " / " + fmt(p[1]);
}

const modeShort = { ppo: "PPO", hybrid: "蒸馏", search: "搜索" };

function PairCell({
  a,
  b,
  format,
  title,
}: {
  a?: number | null;
  b?: number | null;
  format: (x?: number | null) => string;
  title?: string;
}) {
  return (
    <span className="rl-pair" title={title}>
      <em className="c0">{format(a)}</em>
      <i className="sep">/</i>
      <em className="c1">{format(b)}</em>
    </span>
  );
}

function Detail({
  r,
  innerWeight,
  hero,
  rival,
  isDuel,
  isSunJian,
}: {
  r: Row;
  innerWeight?: number;
  hero: string;
  rival: string;
  isDuel?: boolean;
  isSunJian?: boolean;
}) {
  const ev = r.evaluation;
  const evLine = (s: { win_rate: number | null; wins: number; losses: number; draws: number; games: number; mean_turns: number | null; cutoffs: number }) =>
    `${pct(s.win_rate)} · ${s.wins} 胜 ${s.losses} 负${s.draws ? ` ${s.draws} 平` : ""} / ${s.games} 局 · 均 ${fmt(s.mean_turns, 1)} 回合 · 截断 ${s.cutoffs}`;
  const evCutoff = ev && (
    ev.cutoffs * 20 > ev.games + ev.cutoffs ||
    (ev.reverse != null && ev.reverse.cutoffs * 20 > ev.reverse.games + ev.reverse.cutoffs)
  );
  const s0 = r.by_learner[0];
  const s1 = r.by_learner[1];
  return (
    <div className="rl-detail">
      {r.roles.map((m, i) => (
        <section key={i} className={i ? "role1" : "role0"}>
          <strong>
            <i className={"rl-swatch " + (i ? "reverse" : "forward")} />
            {i ? rival : hero} · 学习方
          </strong>
          <span>
            有效样本 {fmt(m.samples)}　更新 {m.policy_steps ?? 0} 次{m.batch_size != null && ` · 每批 ≤ ${fmt(m.batch_size)}`}
          </span>
          <span>
            {r.mode && r.mode !== "search" ? "PPO 损失" : "搜索目标 KL"} {fmt(m.policy_loss, 5)}　价值损失 {fmt(m.value_loss, 5)}
          </span>
          {m.policy_clip_fraction != null && <span>近似 KL {fmt(m.kl, 5)}　策略裁剪 {pct(m.policy_clip_fraction)}</span>}
          {r.group_alpha != null && <span>本轮采样和更新的分层系数 α　{fmt(r.group_alpha, 3)}</span>}
          {r.mode === "hybrid" && <span>新标签 KL {fmt(m.teacher_kl, 5)}</span>}
          {r.mode === "hybrid" && m.replay_used != null && <>
            <span>标签池 {fmt(m.teacher_pool)}　复用 / 复核 {fmt(m.replay_used)} / {fmt(m.replay_drawn)}</span>
            <span>含回放 KL {fmt(m.distill_kl, 5)}　首次更新权重 {fmt(m.distill_step_weight, 4)}</span>
          </>}
          {m.aux_replayed != null && (m.aux_turn_ce != null || r.mode === "hybrid") && <>
            <span>辅助样本池 {fmt(m.aux_pool)}　回放 {fmt(m.aux_replayed)} 次</span>
            <span>监督组批 {fmt(m.supervision_pack_ms, 1)} ms　GPU {fmt(m.supervision_gpu_ms, 1)} ms</span>
          </>}
          {m.public_loss != null ? <>
            <span>归一化动作熵 {fmt(m.entropy, 4)}　熵系数 {fmt(m.entropy_coefficient, 6)}</span>
            <span>公开价值蒸馏 {fmt(m.public_loss, 4)}　信念损失 {fmt(m.belief_loss, 4)}</span>
            <span>体力变化 {fmt(m.aux_hp_ce, 3)}　响应 {fmt(m.aux_response_ce, 3)}　剩余回合 {fmt(m.aux_turn_ce, 3)}</span>
            <span>Critic 梯度范数 {fmt(m.critic_grad_norm, 4)}　学习率 {m.critic_lr}</span>
          </> : <span>
            完整动作熵 {fmt(m.entropy, 4)}　价值裁剪 {pct(m.clip_fraction)}
          </span>}
          {m.group_entropy != null && (
            <>
              <span>组间熵 {fmt(m.group_entropy, 4)}　组内条件熵 {fmt(m.inner_entropy, 4)}</span>
              <span>加权熵 {fmt(weightedEntropy(m, innerWeight), 4)}　熵系数 {fmt(m.entropy_coefficient, 6)}</span>
            </>
          )}
          {m.training_graphs && <span title={`首次捕获 ${m.training_graphs.captures} 批 · 常规执行 ${m.training_graphs.eager} 批`}>
            训练图命中　批次 {pct(m.training_graphs.hit_rate)} · 样本 {pct(m.training_graphs.row_hit_rate)}
          </span>}
          {m.belief && <>
            <span title="ΔNLL 为公开先验减去模型的平均负对数似然，正值表示改善。">
              未知手牌 · {m.public_loss == null && "更新前 "}{fmt(m.belief_samples)} 个决策
            </span>
            {beliefGrains.map(([key, label]) => {
              const score = m.belief![key];
              return score && <span key={key} title={`可推断计数 ${score.n} · 先验 NLL ${fmt(score.prior_nll, 5)} · 模型 NLL ${fmt(score.nll, 5)} · Brier ${fmt(score.brier, 5)}`}>
                {label} ΔNLL {fmt(score.delta_nll, 5)}{score.ece != null && `　持有概率 ECE ${pct(score.ece)}`}
              </span>;
            })}
          </>}
          {m.ppo_buckets && <details className="rl-buckets">
            <summary>优势分组 · 标准化前 σ {fmt(m.adv_std, 4)}</summary>
            <small>胜负平和局长分别统计。近零指优势绝对值小于 0.01。</small>
            {(["win", "loss", "draw", "short", "medium", "long"] as const).map((key, j) => {
              const bucket = m.ppo_buckets![key];
              return bucket?.n > 0 && <div key={key}>
                <b>{["胜", "负", "平", "短局 ≤32 步", "中局 33–128 步", "长局 >128 步"][j]} · {fmt(bucket.games)} 局 · {fmt(bucket.n)} 步</b>
                <span>优势均值 {fmt(bucket.adv_mean, 4)}　σ {fmt(bucket.adv_std, 4)}</span>
                <span>近零 {pct(bucket.near_zero)}　标准化后 |A| 均值 {fmt(bucket.normalized_abs, 4)}</span>
                <span>GAE 目标 MSE {fmt(bucket.target_mse, 4)}　终局 MSE {fmt(bucket.terminal_mse, 4)}</span>
              </div>;
            })}
          </details>}
          <span>
            梯度范数 {fmt(m.grad_norm, 4)}　学习率 {m.lr ?? "—"}
          </span>
          <span>
            平均估值 {fmt(m.mean_value, 4)}　平均回报 {fmt(m.mean_return, 4)}
          </span>
          {m.terminal_samples != null && m.samples > 0 && (
            <span title="能沿同一学习方的决策追溯到本轮真实胜负平的有效样本占比。">
              本轮有终局结果　{pct(m.terminal_samples / m.samples)}
            </span>
          )}
          {r.episodes != null && m.collected_samples != null && (
            <span>截断局排除 {fmt(m.collected_samples - m.samples)} 个决策</span>
          )}
          {m.terminal_mse != null && <>
            <span>终局 EV {fmt(m.terminal_ev, 3)}　MSE {fmt(m.terminal_mse, 4)}</span>
            <span title="按实际对局回合分成三段，缺少样本时留空">前 / 中 / 后期 MSE　{m.stage_mse?.map(x => fmt(x, 3)).join(" / ")}</span>
            <span>校准误差 {pct(m.ece)}　得分偏差 {pct(m.score_bias)}</span>
            {m.aux_turn_ce != null && <span>辅助交叉熵　剩余回合 {fmt(m.aux_turn_ce, 3)} · 己方手牌变化 {fmt(m.aux_hand_ce, 3)}</span>}
            {m.aux_outcome_ce != null && <>
              <span>对手响应 {fmt(m.aux_response_ce, 3)} · 双方体力变化 {fmt(m.aux_hp_ce, 3)}</span>
              <span>对手手牌变化 {fmt(m.aux_rival_hand_ce, 3)} · 短期胜负 {fmt(m.aux_outcome_ce, 3)}</span>
              {m.aux_ramp != null && m.aux_ramp < 1 && <span>新增辅助任务引入进度　{pct(m.aux_ramp)}</span>}
            </>}
          </>}
          {m.search_probes != null && <>
            <span>抽取 {m.search_probes}　完整 {m.search_complete}　采纳 {m.teacher_samples}</span>
            <span title="模拟增益以终局价值为单位。采纳后均值受筛选影响，不能视为实战胜率提升。">
              留出增益　筛选前 {fmt(m.holdout_gain, 3)} · 采纳后 {fmt(m.accepted_gain, 3)}
            </span>
          </>}
          {m.value_saturation != null && <span>估值绝对值 ≥ 0.99　{pct(m.value_saturation)}</span>}
          {(() => {
            const decisions = i ? r.rival_decisions : r.decisions;
            return decisions && <>
              <span>出桃救敌 {pair(decisions.rescue)}　自救 {pair(decisions.save_self)}</span>
              {decisions.rescue_one && decisions.rescue_many && (
                <span>单桃救敌 {pair(decisions.rescue_one)}　多桃救敌 {pair(decisions.rescue_many)}</span>
              )}
            </>;
          })()}
          {m.q_spread != null && (
            <>
              <span>
                平均 Q 极差 {fmt(m.q_spread, 6)}　首选改变 {pct(m.changed)}
              </span>
              <span>搜索前后概率总变差 {fmt(m.search_tv, 6)}</span>
            </>
          )}
        </section>
      ))}
      <section>
        <strong>采集与计算 · {modes[r.mode ?? "search"]}</strong>
        {r.inference_graphs && <span title={`首次捕获 ${r.inference_graphs.captures} 批 · 常规执行 ${r.inference_graphs.eager} 批`}>
          双方采集图命中　批次 {pct(r.inference_graphs.hit_rate)} · 局面 {pct(r.inference_graphs.row_hit_rate)}
        </span>}
        {r.episodes != null && <span>{r.pool_size != null ? "双视角" : "完整对局"} PPO · λ {r.lam} · 结算 {r.games} 局 · 截断 {r.cutoffs} 局</span>}
        {r.mode === "hybrid" && r.search_probes != null
          ? <span>重搜索 {r.search_probes} 次 · 采纳 {r.search_samples} 个标签{r.search_line_limited && " · 分支受限"}{r.search_timed_out && " · 超时"}{r.search_timed_out == null && r.search_limited && " · 触及预算"}</span>
          : r.mode !== "ppo" && r.search_samples != null && <span>搜索 {fmt(r.search_samples)} / {fmt(r.samples)} 次 · {pct(r.search_samples / r.samples)}</span>}
        {r.search_depth != null && <>
          <span>上限 {r.search_depth} 步　到达步数上限的分支 {fmt(r.search_depth_leaves)}</span>
          <span title="按 2 项、3～7 项、8 项以上的合法选项数分组。每组为进入搜索数 / 可抽取数。">
            选项分组　{r.search_selected?.map((n, i) => fmt(n) + "/" + fmt(r.search_available?.[i])).join(" · ")}
          </span>
          {!!r.search_oversized && <span>单局面超分支预算 {r.search_oversized} 个</span>}
        </>}
        {r.next_mode === "hybrid" && r.mode === "ppo" && <span>下一轮开启稀疏蒸馏</span>}
        {r.mode !== "ppo" && r.search_s != null && (
          <>
            <span>
              其中搜索 {fmt(r.search_s, 2)} 秒　分支 {fmt(r.search_lines)}
            </span>
            <span>
              搜索推理 {fmt(r.search_nodes)} 次　排除世界{" "}
              {fmt(r.censored_worlds)}
            </span>
          </>
        )}
        <span>
          采集 {fmt(r.rollout_s, 2)} 秒　优化 {fmt(r.optimize_s, 2)} 秒
        </span>
        {r.micro_batch != null && <>
          <span>反传批量上限 {fmt(r.micro_batch)}　实际平均 {fmt(r.mean_micro_batch, 1)}</span>
          <span title="CPU 编码与 GPU 更新可能重叠，不能把两段时长相加。">
            {r.prefetch ? "预取" : "同步"}编码 {fmt(r.encoding_s, 2)} 秒　等待 {fmt(r.encoding_wait_s, 2)} 秒
          </span>
        </>}
        <span>
          评估 {fmt(r.eval_s, 2)} 秒　峰值显存 {fmt(r.peak_mib)} MiB
        </span>
        <span>
          引擎 {fmt(r.steps)} 步　平均推理批量 {fmt(r.inference_batch, 1)}
        </span>
        {r.inference_calls != null && <>
          <span>采集前向 {fmt(r.inference_calls)} 批　图权重载入 {fmt(r.weight_loads)} 次</span>
          <span>有效决策 {fmt(r.effective_samples)} / {fmt(r.samples)}　峰值保留显存 {fmt(r.reserved_mib)} MiB</span>
        </>}
        {isSunJian && (
          <span>
            自火后支付 {pair(r.decisions.pay)}
          </span>
        )}
      </section>
      <section>
        {r.self_play && <>
          <strong>当前双方自博弈 · {r.self_play.games} 局</strong>
          <span>{hero} {pct(r.self_play.win_rate)}　截断 {r.self_play.cutoffs} 局</span>
          {r.self_play_seats?.map((s, i) => (
            <span key={i}>{hero}{i ? "后手" : "先手"} {pct(s.win_rate)}（{s.wins} / {s.games}）</span>
          ))}
        </>}
        <strong>{r.by_history ? `PFSP 历史池 · ${r.pool_size ?? r.opponents?.length ?? 0} 版` : "冻结陪练版本"}</strong>
        {r.pool_size != null ? <>
          <span>本轮出战　{r.opponents?.map(n => "#" + n).join(" · ") || "无"}</span>
          {r.by_history?.map((s, i) => (
            <span key={i}>{i ? rival : hero} 对历史策略　{pct(s.games ? (i ? s.losses : s.wins) / s.games : null)}（{s.games} 局，截断 {s.cutoffs}）</span>
          ))}
          <details><summary>全部留存版本</summary>
            {r.pfsp?.length ? r.pfsp.map(item => (
              <span key={item.version}>#{item.version}　{fmt(item.games)} 局　近期得分率 {pct(item.games ? item.recent_score : null)}　抽样 {pct(item.probability)}</span>
            )) : <span>{r.history_versions?.map(n => "#" + n).join(" · ")}</span>}
          </details>
        </> : r.by_history ? <>
          {r.by_history.map((s, i) => (
            <span key={i}>{i ? rival : hero} 对 {r.history_versions?.[i] != null ? "#" + r.history_versions[i] : "—"}　{pct(s.games ? (i ? s.losses : s.wins) / s.games : null)}（{s.games} 局，截断 {s.cutoffs}）</span>
          ))}
          <details><summary>全部留存版本</summary><span>{r.opponents?.map((n) => "#" + n).join(" · ")}</span></details>
        </> : <span>{r.opponents?.map((n) => "#" + n).join(" · ")}</span>}
        {!isDuel && (
          <>
            <strong>按对手初始体力拆分</strong>
            {Object.entries(r.by_hp).map(([hp, s]) => (
              <span key={hp}>
                {hp} 血　{fmt(s.wins)} 胜 / {fmt(s.games)} 局　{pct(s.win_rate)}
              </span>
            ))}
          </>
        )}
        <strong>按学习方战绩{r.self_play && " · 含共同对局"}</strong>
        {s0 && (
          <span>
            {hero}学习：{hero} {pct(s0.win_rate)}（{fmt(s0.wins)} 胜 {fmt(s0.losses)} 负 / {fmt(s0.games)} 局）
          </span>
        )}
        {s1 && (
          <span>
            {rival}学习：{rival} {pct(s1.games ? s1.losses / s1.games : null)}（{fmt(s1.losses)} 胜 {fmt(s1.wins)} 负 / {fmt(s1.games)} 局，{hero} {pct(s1.win_rate)}）
          </span>
        )}
        {ev && (
          <>
            <strong>冻结评估 · #{ev.candidate} 对锚点 #{ev.anchor}</strong>
            {ev.next_anchor != null && <span>下一组评估使用锚点 #{ev.next_anchor}</span>}
            {ev.forward && <span>总计　{evLine(ev)} · Elo {fmt(ev.elo, 1)}</span>}
            <span>正向 {hero}　{evLine(ev.forward ?? ev)}</span>
            {ev.reverse && <span>反向 {rival}　{evLine(ev.reverse)}</span>}
            {!!ev.by_matchup?.length && <details>
              <summary>按候选武将查看 {ev.by_matchup.length} 组对局</summary>
              {ev.by_matchup.map(m => <div key={m.hero + "/" + m.rival}>
                {heroName(m.hero)} 对 {heroName(m.rival)}　{pct(m.win_rate)} · {m.wins} 胜 {m.losses} 负 {m.draws} 平 · 截断 {m.cutoffs}
              </div>)}
            </details>}
            {(() => {
              const parts: string[] = [];
              if (!isDuel || ev.promoted || ev.demoted) {
                parts.push(
                  ev.promoted
                    ? "升至 " + r.next_hp + " 血"
                    : ev.demoted
                      ? "降至 " + r.next_hp + " 血"
                      : "保持当前档",
                );
              }
              if (ev.record) parts.push(isDuel ? "已保存正向最佳" : "已保存最佳模型");
              if (ev.reverse_record) parts.push("已保存反向最佳");
              if (evCutoff) parts.push("截断超限");
              return parts.length > 0 ? <span>{parts.join(" · ")}</span> : null;
            })()}
          </>
        )}
      </section>
    </div>
  );
}
export function History({
  rows,
  innerWeight,
  hero,
  rival,
  isDuel,
  isSunJian,
  back,
  newer,
}: {
  rows: Row[];
  innerWeight?: number;
  hero: string;
  rival: string;
  isDuel?: boolean;
  isSunJian?: boolean;
  back?: (v: number) => void;
  newer?: () => void;
}) {
  const [expanded, expand] = useState<number>();
  const grouped = innerWeight != null && rows.some(r => r.roles.some(m => m.group_entropy != null));
  const titles = [
    "轮次",
    "完成时间 (UTC+8)",
    isDuel ? "阶段" : "主档",
    `${hero} 胜 / 负 / 平`,
    "截断",
    `${hero}胜率`,
    ...(isDuel ? ["学习方胜率"] : []),
    "平均回合",
    ...(isSunJian ? ["≤7 自火", "救敌"] : []),
    grouped ? "加权熵" : "动作熵",
    "KL",
    "价值损失",
    "用时",
  ];
  return (
    <section className="rl-box rl-history">
      <div className="rl-box-title">
        <h2>
          <Rows3 size={18} />
          逐轮记录
        </h2>
        <div className="rl-history-legend">
          <span>
            <i className="rl-swatch forward" />
            {hero}
          </span>
          <span>
            <i className="rl-swatch reverse" />
            {rival}
          </span>
          <small>点击行展开完整参数</small>
        </div>
      </div>
      <div className="rl-scroll">
        <table>
          <thead>
            <tr>
              {titles.map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows
              .slice()
              .reverse()
              .map((r) => {
                const mode = r.mode ?? "search";
                const s0 = r.by_learner[0];
                const s1 = r.by_learner[1];
                return (
                  <Fragment key={r.version}>
                    <tr
                      className={expanded === r.version ? "selected" : ""}
                      onClick={() =>
                        expand(expanded === r.version ? undefined : r.version)
                      }
                    >
                      <td>
                        <button
                          className="rl-link"
                          aria-expanded={expanded === r.version}
                        >
                          <ChevronRight size={14} />
                          {r.version}
                          {r.evaluation && (
                            <em className="rl-eval-badge" title="本轮完成冻结评估">
                              评
                            </em>
                          )}
                        </button>
                      </td>
                      <td>{date(r.time)}</td>
                      <td>
                        {isDuel ? (
                          <span className={"rl-mode-pill " + mode}>
                            {modeShort[mode]}
                          </span>
                        ) : (
                          <>
                            {r.hp}
                            {r.next_hp !== r.hp ? " → " + r.next_hp : ""}
                          </>
                        )}
                      </td>
                      <td>
                        {r.wins} / {r.losses} / {r.draws}
                      </td>
                      <td>{r.cutoffs}</td>
                      <td className="green">{pct(r.win_rate)}</td>
                      {isDuel && (
                        <td>
                          <PairCell
                            a={s0?.win_rate}
                            b={s1?.games ? s1.losses / s1.games : null}
                            format={pct}
                            title={`${hero}学习时${hero}胜率 / ${rival}学习时${rival}胜率`}
                          />
                        </td>
                      )}
                      <td>{fmt(r.mean_turns, 1)}</td>
                      {isSunJian && <td>{pair(r.decisions.fire)}</td>}
                      {isSunJian && <td>{pair(r.decisions.rescue)}</td>}
                      <td>
                        <PairCell
                          a={grouped ? weightedEntropy(r.roles[0], innerWeight) : r.roles[0]?.entropy}
                          b={grouped ? weightedEntropy(r.roles[1], innerWeight) : r.roles[1]?.entropy}
                          format={(v) => fmt(v, 3)}
                          title={grouped ? `组间熵 + ${pct(innerWeight)} × 组内条件熵，尚未乘熵系数` : `${hero} / ${rival} 完整动作熵`}
                        />
                      </td>
                      <td>
                        <PairCell
                          a={r.roles[0]?.kl}
                          b={r.roles[1]?.kl}
                          format={(v) => fmt(v, 5)}
                          title={`${hero} / ${rival} ${r.mode && r.mode !== "search" ? "PPO 近似 KL" : "搜索目标 KL"}`}
                        />
                      </td>
                      <td>
                        <PairCell
                          a={r.roles[0]?.value_loss}
                          b={r.roles[1]?.value_loss}
                          format={(v) => fmt(v, 4)}
                          title={`${hero} / ${rival} 价值损失`}
                        />
                      </td>
                      <td>{fmt(r.seconds, 1)} s</td>
                    </tr>
                    {expanded === r.version && (
                      <tr>
                        <td colSpan={titles.length}>
                          <Detail
                            r={r}
                            innerWeight={innerWeight}
                            hero={hero}
                            rival={rival}
                            isDuel={isDuel}
                            isSunJian={isSunJian}
                          />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
          </tbody>
        </table>
      </div>
      {!rows.length && <p>正在等待第一轮结果</p>}
      <footer>
        <small>
          胜率与平均回合基于已结算训练局，截断单列。双色数值依次为 {hero}（绿） / {rival}（金）。
        </small>
        <button disabled={!newer} onClick={newer}>
          <ChevronLeft size={14} />
          较新
        </button>
        <button disabled={!back} onClick={() => back?.(rows[0].version)}>
          较早
          <ChevronRight size={14} />
        </button>
      </footer>
    </section>
  );
}
