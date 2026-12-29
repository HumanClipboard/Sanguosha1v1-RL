import React, { useState } from "react";
import {
  ArrowRight,
  ChevronRight,
  Dices,
  Download,
  Settings2,
  RotateCcw,
  Play,
} from "lucide-react";
import { heroIds, namedHeroes, heroTitle, profile, portraitStyle } from "../heroes";
import { RivalSelect } from "../MatchControls";
import { skillInfo } from "../HeroSkills";
import { Config, Live, Report, Command, fmt, pct, algorithms, settingsForNewRun, deckLabel, deckEncoderLabel, firstDuelEvaluation } from "./types";

type Field = Exclude<keyof Config, "hero" | "hero_pool" | "rival" | "levels" | "algorithm" | "deck" | "deck_encoder" | "compact" | "typed_mixers">;
const networkTitle = "联合牌面与 Transformer 主干";
const sections: [string, [Field, string, number, number, number?][]][] = [
  [
    "训练计划",
    [
      ["hours", "计划时长（小时）", 0.01, 168, 0.01],
      ["seed", "随机种子", 0, 2147483647],
    ],
  ],
  [
    "晋级评估",
    [
      ["promote", "晋级胜率（0–1）", 0.01, 1, 0.01],
      ["demote", "低于此胜率降档（0 关闭）", 0, 0.99, 0.01],
      ["demote_after", "连续低胜率评估次数", 1, 20],
      ["eval_every", "评估间隔（轮）", 1, 5000],
      ["eval_pairs", "换座牌对数", 1, 256],
      ["anchor_threshold", "更换锚点所需胜率", 0.5, 1, 0.01],
      ["anchor_streak", "连续达标次数（0 固定锚点）", 0, 100],
      ["freeze_every", "对手快照间隔（轮）", 1, 1000],
      ["history", "历史对手比例", 0, 0.9, 0.01],
      ["pool_size", "PFSP 历史版本上限", 8, 40],
    ],
  ],
  [
    "自博弈与批量",
    [
      ["tables", "并行牌桌上限", 4, 1024, 4],
      ["budget", "每轮目标决策数", 16, 65536],
      ["batch", "逻辑批量上限", 4, 4096],
      ["epochs", "更新遍数", 1, 6],
    ],
  ],
  [
    "策略与优化",
    [
      ["ppo_clip", "PPO 概率比裁剪", 0.01, 0.5, 0.01],
      ["group_alpha", "分层动作系数（0 关闭，1 完全修正）", 0, 1, 0.01],
      ["group_ramp", "分层过渡轮数（0 立即生效）", 0, 10000],
      ["entropy_coef", "初始熵系数", 0, 0.1, 0.001],
      ["entropy_inner", "组内熵权重（1 为原始熵）", 0, 1, 0.05],
      ["entropy_final_ratio", "结束时熵系数占比", 0, 1, 0.05],
      ["belief_weight", "手牌推断损失权重", 0, 0.1, 0.005],
      ["plateau_evals", "停滞评估次数", 1, 50],
      ["aux_weight", "辅助预测损失权重", 0, 0.1, 0.005],
      ["replay_rounds", "监督回放窗口（轮，0 关闭）", 0, 32],
      ["teacher_worlds", "蒸馏世界数（偶数）", 4, 8, 2],
      ["teacher_ms", "每轮蒸馏搜索预算（毫秒）", 50, 5000],
      ["search_fraction", "重搜索抽样比例（0–1）", 0.001, 1, 0.001],
      ["distill_weight", "单次蒸馏权重上限", 0.01, 2, 0.01],
      ["worlds", "每次搜索的世界数", 1, 8],
      ["beta", "搜索系数 β", 0.01, 50, 0.01],
      ["lr", "联合学习率", 0.000001, 0.003, 0.000001],
      ["critic_lr", "Critic 学习率（留空自动）", 0.000001, 0.01, 0.000001],
      ["public_weight", "公开价值蒸馏权重", 0, 1, 0.01],
      ["gamma", "折扣率 γ", 0.001, 1, 0.001],
      ["clip", "价值裁剪", 0.01, 0.5, 0.01],
      ["lam", "GAE λ", 0.001, 1, 0.001],
      ["grad_norm", "梯度范数上限", 0.01, 5, 0.01],
    ],
  ],
  [
    networkTitle,
    [
      ["width", "隐藏维度", 64, 256, 64],
      ["layers", "共享主干层数", 2, 8],
      ["heads", "注意力头数", 4, 8, 2],
      ["critic_layers", "Critic 层数", 3, 4],
    ],
  ],
];
function applicable(cfg: Config, key: Field, rl = false) {
  if (key === "anchor_streak" || key === "anchor_threshold") return rl && cfg[key] != null;
  if (["critic_layers", "critic_lr", "public_weight", "gamma"].includes(key)) return rl;
  if (rl && ["group_alpha", "group_ramp", "entropy_inner", "clip", "replay_rounds"].includes(key)) return false;
  if (key === "group_ramp") return (cfg.group_alpha ?? 0) > 0;
  if (key === "pool_size") return cfg.algorithm !== "search" && cfg.history > 0;
  if (key === "replay_rounds") return cfg.algorithm === "staged" || (cfg.algorithm === "ppo" && cfg.aux_weight > 0);
  if (["search_fraction", "teacher_worlds", "teacher_ms", "plateau_evals", "distill_weight"].includes(key)) return cfg.algorithm === "staged";
  if (key === "worlds") return cfg.algorithm === "search";
  if (key === "beta") return cfg.algorithm !== "ppo";
  if (["ppo_clip", "entropy_coef", "entropy_inner", "entropy_final_ratio", "belief_weight", "aux_weight"].includes(key)) return cfg.algorithm !== "search";
  return true;
}
function fieldLabel(key: Field, label: string, rl: boolean) {
  if (rl && key === "layers") return "Actor 层数";
  if (rl && key === "lr") return "Actor 学习率";
  return label;
}
export function Specs({ cfg, live }: { cfg: Config; live: Live }) {
  const rl = !!live.train_schema?.startsWith("sgs-ppo-pfsp-");
  const v4 = live.schema === "combat-search-4";
  const pfsp = v4 || ["terminal-ppo-5", "terminal-ppo-6"].includes(live.train_schema ?? "");
  return (
    <div className="rl-specs">
      {sections.map(([title, fields]) => (
        <section key={title}>
          <h4>{title === networkTitle && rl ? "网络结构" : title === networkTitle && !v4 ? "语义 Token 与 Transformer 主干"
            : title === "晋级评估" && cfg.rival ? "单挑评估与陪练" : title}</h4>
          {title === networkTitle && rl && cfg.compact && (
            <div><span>紧凑结构</span><b>{cfg.typed_mixers ? "独立" : "共享"} Mixer · 4× FFN</b></div>
          )}
          {fields
            .filter(([key]) => applicable(cfg, key, rl) && (pfsp || key !== "pool_size"))
            .filter(([key]) => !rl || Number.isFinite(cfg[key]) || (key === "critic_lr" && Number.isFinite(cfg.lr)))
            .filter(([key]) => live.train_schema !== "sgs-ppo-pfsp-1" || !key.startsWith("anchor_"))
            .filter(([key]) => v4 || !["entropy_inner", "entropy_final_ratio", "belief_weight", "group_alpha", "group_ramp"].includes(key))
            .filter(
              ([key]) =>
                !cfg.rival ||
                !["promote", "demote", "demote_after"].includes(key),
            )
            .map(([key, label]) => (
              <div key={key}>
                <span>{!v4 && key === "entropy_coef" ? "熵系数" : fieldLabel(key, label, rl)}</span>
                <b>{cfg[key] ?? (key === "critic_lr" && Number.isFinite(cfg.lr) ? Number((cfg.lr * 1.3).toPrecision(8)) : "未记录")}</b>
              </div>
            ))}
        </section>
      ))}
    </div>
  );
}

export function Setup({
  report,
  send,
  busy,
}: {
  report: Report;
  send: (c: Command) => void;
  busy: boolean;
}) {
  const [cfg, set] = useState(report.defaults);
  const rl = report.defaults.critic_layers != null;
  const [name, rename] = useState("");
  const [path, edit] = useState(cfg.levels.join(", "));
  const levels = cfg.rival
    ? [profile(cfg.rival).hp]
    : path
        .trim()
        .split(/[，,\s]+/)
        .map(Number);
  const thresholds = levels.length === 1 || cfg.demote < cfg.promote;
  const multi = cfg.deck_encoder === "multi";
  const encoderValid = rl ? cfg.width % cfg.heads === 0 : !multi || (cfg.deck === "no-muniu" && cfg.layers === 6);
  const valid =
    levels.length <= 64 &&
    levels.every(
      (n, i) =>
        Number.isInteger(n) &&
        n >= 1 &&
        n <= 10000 &&
        (!i || n > levels[i - 1]),
    );
  function apply(c: Config) {
    set(rl ? { ...report.defaults, ...c, compact: !!c.compact, typed_mixers: !!c.typed_mixers, algorithm: "ppo", group_alpha: 0, group_ramp: 0, deck_encoder: "classic" } : c);
    edit(c.levels.join(", "));
    rename("");
  }
  return (
    <form
      className="rl-layout setup"
      onSubmit={(e) => {
        e.preventDefault();
        if (
          !valid ||
          !thresholds ||
          !encoderValid ||
          busy ||
          (report.busy && !report.local) ||
          cfg.budget < cfg.tables * 4
        )
          return;
        const config = { ...cfg, levels };
        if (!multi) delete config.deck_encoder;
        if (!config.group_alpha) {
          delete config.group_alpha;
          delete config.group_ramp;
        }
        if (report.local) {
          const link = document.createElement("a");
          const url = URL.createObjectURL(new Blob([JSON.stringify(config, null, 2)], {type: "application/json"}));
          link.href = url;
          link.download = (name || "training") + ".json";
          link.click();
          window.setTimeout(() => URL.revokeObjectURL(url), 1000);
          return;
        }
        send({
          op: "start",
          name: name || undefined,
          config,
        });
      }}
    >
      <div className="rl-stack">
        <section className="rl-box">
          <div className="rl-box-title">
            <h2>自博弈对局</h2>
            <button
              className="rl-link"
              type="button"
              onClick={() => apply(report.defaults)}
            >
              <RotateCcw size={14} />
              恢复默认
            </button>
          </div>
          <div className="rl-roster">
            {heroIds.map((id) => (
              <button
                type="button"
                key={id}
                aria-pressed={cfg.hero === id}
                onClick={() => set({ ...cfg, hero: id, hero_pool: cfg.hero_pool?.length && namedHeroes.includes(id) ? namedHeroes : [] })}
              >
                <img
                  style={portraitStyle(id)}
                  src={profile(id).skins[0].portrait}
                  alt=""
                />
                <strong>{heroTitle(id)}</strong>
                <span>
                  {profile(id)
                    .skills.map((key) => skillInfo[key]?.name ?? key)
                    .join(" · ") || "无武将技能"}
                </span>
              </button>
            ))}
          </div>
          <RivalSelect
            value={cfg.rival}
            change={(rival) => set({ ...cfg, rival, hero_pool: cfg.hero_pool?.length && rival && namedHeroes.includes(rival) ? namedHeroes : [] })}
          />
          {rl && cfg.rival && namedHeroes.includes(cfg.hero) && namedHeroes.includes(cfg.rival) && (
            <label>训练范围
              <select value={cfg.hero_pool?.length ? "pool" : "fixed"}
                onChange={e => set({...cfg, hero_pool: e.target.value === "pool" ? namedHeroes : []})}>
                <option value="fixed">当前两名武将</option>
                <option value="pool">全武将联合训练（含镜像，不含白板）</option>
              </select>
            </label>
          )}
          <label>
            实验名称
            <input
              pattern="[a-zA-Z0-9_\-]{1,56}"
              maxLength={56}
              placeholder={report.local ? "留空使用 training.json" : "留空按武将与时间生成"}
              value={name}
              onChange={(e) => rename(e.target.value)}
            />
          </label>
          <div className="rl-fields">{sections[0][1].map(field)}</div>
        </section>
        <section className="rl-box">
          <div className="rl-box-title">
            <h2>{cfg.rival ? "武将单挑评估" : "白板体力课程"}</h2>
            {!cfg.rival && (
              <button
                type="button"
                className="rl-link"
                onClick={() =>
                  edit(
                    valid && levels.length === 1
                      ? report.defaults.levels.join(", ")
                      : "10000",
                  )
                }
              >
                {valid && levels.length === 1 ? "恢复自动升血" : "固定万血"}
                <ChevronRight size={15} />
              </button>
            )}
          </div>
          {cfg.rival ? (
            <p>
              对手为{heroTitle(cfg.rival)}。双方按武将初始体力换座，不升降档。
            </p>
          ) : (
            <>
              <label>
                体力档位
                <input
                  value={path}
                  onChange={(e) => edit(e.target.value)}
                  required
                />
              </label>
              <p>
                {valid
                  ? "逗号分隔。单档固定，多档按完整冻结评估升降。截断率超过 5% 时不升降。"
                  : "请填写 1 到 10000 之间严格递增的整数，最多 64 档。"}
              </p>
            </>
          )}
          <div className="rl-fields">
            {sections[1][1].slice(cfg.rival ? 3 : 0).filter(([key]) => applicable(cfg, key, rl)).map(field)}
          </div>
          {!thresholds && <p role="alert">降档胜率必须低于晋级胜率。</p>}
          {rl && !!cfg.anchor_streak && <p>自动换锚要求每次评估至少 32 组换座，两种角色的截断率均不超过 5%。
            {cfg.eval_pairs < 32 && "当前评估组数不足，锚点将保持固定。"}</p>}
        </section>
        <section className="rl-box">
          <div className="rl-box-title">
            <h2>模型与优化器</h2>
            <Settings2 size={18} />
          </div>
          <label>
            初始牌堆
            <select value={cfg.deck} onChange={e => set({...cfg, deck: e.target.value as Config["deck"]})}>
              <option value="no-muniu">160 张 · 不含木牛流马</option>
              <option value="standard">161 张 · 完整牌堆</option>
            </select>
          </label>
          {rl ? (
            <>
              <label>模型预设
                <select value={!cfg.compact && cfg.width === 192 && cfg.layers === 6 && cfg.heads === 6 && cfg.critic_layers === 4
                  ? "v1-base" : cfg.width === 128 && cfg.layers === 4 && cfg.heads === 4 && cfg.critic_layers === 3
                  ? (cfg.compact ? (cfg.typed_mixers ? "typed" : "compact") : "v1-fast") : "custom"}
                  onChange={e => set({...cfg, compact: ["typed", "compact"].includes(e.target.value), typed_mixers: e.target.value === "typed", ...(e.target.value === "v1-base"
                    ? {width: 192, layers: 6, heads: 6, critic_layers: 4}
                    : {width: 128, layers: 4, heads: 4, critic_layers: 3})})}>
                  <option value="typed">typed · 128 维 · 4 头 · 独立 Mixer</option>
                  <option value="compact">compact · 128 维 · 4 头 · 共享 Mixer</option>
                  <option value="v1-base">v1-base · 192 维 · 6 头</option>
                  <option value="v1-fast">v1-fast · 128 维 · 4 头</option>
                  <option value="custom" disabled>自定义</option>
                </select>
              </label>
              {!encoderValid && <p role="alert">隐藏维度必须能整除注意力头数。</p>}
            </>
          ) : <>
          <label>
            牌组编码
            <select value={cfg.deck_encoder ?? "classic"}
              onChange={e => set({ ...cfg, deck_encoder: e.target.value === "multi" ? "multi" : "classic" })}>
              <option value="classic">{deckEncoderLabel("classic")}</option>
              <option value="multi">{deckEncoderLabel("multi")} · 160 张 · 6 层</option>
            </select>
          </label>
          {!encoderValid && (
            <p role="alert">多层牌组查询需要 160 张牌堆和 6 层主干。请调整初始牌堆与共享主干层数，或改用经典牌面记忆。</p>
          )}
          <label>
            训练算法
            <select value={cfg.algorithm} onChange={e => set({...cfg, algorithm: e.target.value as Config["algorithm"]})}>
              {Object.entries(algorithms).map(([key, title]) => <option value={key} key={key}>{title}</option>)}
            </select>
          </label>
          </>}
          {sections.slice(2).map(([title, fields]) => (
            <details key={title} className="rl-fold">
              <summary>
                {title}
                <ChevronRight size={16} />
              </summary>
              <div className="rl-fields">{fields.filter(([key]) => applicable(cfg, key, rl)).map(field)}</div>
            </details>
          ))}
        </section>
      </div>
      <aside className="rl-stack">
        <section className="rl-box rl-summary">
          <h2>启动预览</h2>
          <div className="rl-vs">
            <b>{heroTitle(cfg.hero)}</b>
            <span>对</span>
            <b>
              {cfg.rival
                ? heroTitle(cfg.rival)
                : "白板 " + (valid ? levels[0] : "—")}
            </b>
          </div>
          <dl>
            <dt>训练设备</dt>
            <dd>
              {report.gpu?.name.replace("NVIDIA GeForce ", "") || "待检测"}
            </dd>
            <dt>计算精度</dt>
            <dd>{rl ? "支持 BF16 时自动启用" : "CUDA · BF16"}</dd>
            <dt>{cfg.rival ? "对手初始体力" : "目标体力"}</dt>
            <dd>{valid ? fmt(levels.at(-1)) : "—"}</dd>
            <dt>{cfg.rival ? "冻结评估" : "晋级条件"}</dt>
            <dd>
              {rl ? `换座 ${cfg.eval_pairs} 组 · ${cfg.eval_pairs * 2} 局` : levels.length > 1
                ? pct(cfg.promote) + " · " + cfg.eval_pairs * 2 + " 局"
                : cfg.rival
                  ? (cfg.algorithm === "search" ? "换座 " : "双向各 ") + cfg.eval_pairs * 2 + " 局"
                  : "固定血量"}
            </dd>
            <dt>初始牌堆</dt><dd>{deckLabel(cfg.deck)}</dd>
            <dt>牌组编码</dt><dd>{rl ? "13 点数 · 4 花色" : deckEncoderLabel(cfg.deck_encoder)}</dd>
            {(cfg.group_alpha ?? 0) > 0 && <>
              <dt>分层动作</dt><dd>α {cfg.group_alpha} · {cfg.group_ramp ? `${cfg.group_ramp} 轮过渡` : "立即生效"}</dd>
            </>}
            <dt>训练算法</dt><dd>{algorithms[cfg.algorithm]}</dd>
            {cfg.algorithm !== "search" && <>
              <dt>采集目标</dt><dd>{fmt(cfg.budget)} 决策 · 至多 {fmt(cfg.tables)} 桌</dd>
              <dt>历史对局</dt><dd>{cfg.history > 0 ? `PFSP ${pct(cfg.history)} · 至多 ${cfg.pool_size} 版` : "关闭"}</dd>
            </>}
            <dt>网络</dt>
            <dd>
              {cfg.layers} 层 · {cfg.width} 维 · {cfg.heads} 头{cfg.compact && (cfg.typed_mixers ? " · 独立 Mixer · 4× FFN" : " · 共享 Mixer · 4× FFN")}
            </dd>
            {levels.length > 1 && cfg.demote > 0 && (
              <>
                <dt>降档条件</dt>
                <dd>
                  连续 {cfg.demote_after} 次低于 {pct(cfg.demote)}
                </dd>
              </>
            )}
            <dt>计划时长</dt>
            <dd>{cfg.hours} 小时</dd>
          </dl>
          {rl ? (
            <ul className="rl-summary-points">
              <li>
                {cfg.hero_pool?.length
                  ? `${cfg.hero_pool.length} 名武将联合训练（含镜像）`
                  : "双方共用一个 Actor，仅使用行动方可见信息与最近 64 条公开事件"}
              </li>
              <li>终局奖励：胜 +1 / 负 −1 / 平 0；超时与边界由独立 Critic 估值</li>
              <li>按合法动作数归一化策略熵，系数按计划时长余弦退火</li>
              <li>历史对局仅更新当前策略侧；每 {cfg.eval_every} 轮换座评测并记录 Elo</li>
            </ul>
          ) : <p>
            双方使用 v4 牌面记忆，各自从零训练。只计终局胜 +1、负 −1、平 0，截断单列。{cfg.algorithm === "staged"
              ? `先用纯 PPO。建立基线后，连续 ${cfg.plateau_evals} 次有效冻结评估均无至少 2 个百分点提升，再按学习方和选项数分组抽取约 ${pct(cfg.search_fraction)} 的决策，最多搜索 48 个局面、640 条分支。推演最多跨两次回合边界，按上一批耗时选 16 或 24 步上限。用 ${cfg.teacher_worlds / 2} 个世界生成候选，另用 ${cfg.teacher_worlds / 2} 个世界验证，预算 ${cfg.teacher_ms} 毫秒。`
              : cfg.algorithm === "search" ? `每个学习决策搜索 ${cfg.worlds} 个世界。` : "全程由原策略采样，不搜索。"}
            {cfg.rival && cfg.algorithm === "staged" && "单挑连续两次评估有方向截断超限，也会开启辅助蒸馏。"}
            {cfg.rival && cfg.algorithm === "ppo" && `第 ${cfg.eval_every} 轮建立锚点，第 ${firstDuelEvaluation(cfg.eval_every, cfg.eval_every)} 轮开始双向比较。双方胜率均达 80%、任一方达 95% 或锚点已满 500 轮时，用本次候选更新双方锚点。两向评估都有效才更新。`}
            {cfg.algorithm !== "search" && "当前双方对局各学自己的决策。按平均局长估算开局数，整批结算后更新，截断局整局排除。"}
            {"保留最近 8 条公开事件及双方各自最近 3 条行动、2 条技能事件，重复事件只计一次。"}
            {cfg.algorithm !== "search" && cfg.belief_weight > 0 && "训练时用对手未知手牌监督牌面、牌种、花色和点数推断。"}
            {cfg.algorithm !== "search" && cfg.entropy_coef > 0 && `按行为、目标、模式和牌种分组。计划时长最后 40% 将熵系数从 ${fmt(cfg.entropy_coef, 4)} 线性调至 ${fmt(cfg.entropy_coef*cfg.entropy_final_ratio, 4)}。`}
            {cfg.algorithm !== "search" && cfg.aux_weight > 0 && "训练时辅助预测剩余回合、双方手牌变化、对手公开响应、双方体力变化和短期胜负。"}
            {applicable(cfg, "pool_size") && "历史对局仅当前一侧学习，每方每轮优先抽取一个较难战胜的历史版本，同牌换座。"}
            {applicable(cfg, "replay_rounds") && cfg.replay_rounds > 0 && `监督样本最多保留 ${cfg.algorithm === "ppo" ? Math.min(4, cfg.replay_rounds) : cfg.replay_rounds} 轮，PPO 仅使用本轮决策。`}
            每次冻结评估前后保存断点，同档同对手最佳模型另存。
          </p>}
          {cfg.budget < 4 * cfg.tables && (
            <p role="alert">目标决策数至少为并行牌桌上限的四倍。</p>
          )}
          <button
            type="submit"
            className="primary"
            disabled={
              busy ||
              (report.busy && !report.local) ||
              !valid ||
              !thresholds ||
              !encoderValid ||
              cfg.budget < 4 * cfg.tables
            }
          >
            {report.local ? <Download size={16} /> : <Play size={16} />}
            {report.local ? "导出训练配置 JSON" : report.busy ? "训练机正在运行" : "启动服务器训练"}
          </button>
          {report.local && <p>把配置文件放在项目根目录，运行 <code>
            {String.raw`.\engine\sgs.ps1 train ${name || "training"} --config ${name || "training"}.json --limit 1`}
          </code></p>}
          {report.active && (
            <a href="#monitor">
              查看进行中的实验
              <ArrowRight size={15} />
            </a>
          )}
          {report.config && (
            <button
              type="button"
              className="rl-link"
              onClick={() => apply(settingsForNewRun(report))}
            >
              {report.live?.schema === "combat-search-3"
                ? "载入 v3 参数，猜牌与熵调度使用 v4 默认值"
                : "载入所选实验参数"}
            </button>
          )}
        </section>
      </aside>
    </form>
  );

  function field([key, label, min, max, step]: [
    Field,
    string,
    number,
    number,
    number?,
  ]) {
    return (
      <label key={key}>
        {fieldLabel(key, label, rl)}
        <div className="rl-input">
          <input
            required={key !== "critic_lr"}
            type="number"
            min={min}
            max={key === "batch" && !rl ? 1024 : max}
            step={step ?? 1}
            value={Number.isNaN(cfg[key]) ? "" : cfg[key] ?? (key === "critic_lr" ? "" : 0)}
            onChange={(e) => set({ ...cfg, [key]: key === "critic_lr" && !e.target.value ? null : e.target.valueAsNumber })}
          />
          {key === "seed" && (
            <button
              type="button"
              title="随机种子"
              onClick={() =>
                set({
                  ...cfg,
                  seed: crypto.getRandomValues(new Uint32Array(1))[0] >>> 1,
                })
              }
            >
              <Dices size={16} />
            </button>
          )}
        </div>
      </label>
    );
  }
}
