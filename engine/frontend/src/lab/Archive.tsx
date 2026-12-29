import React from "react";
import { ChevronRight, History as HistoryIcon } from "lucide-react";
import { heroName, rivalName } from "../heroes";
import { History } from "./History";
import { Match } from "./Match";
import { Specs } from "./Setup";
import { Trends, SideOverview } from "./Trends";
import { modelVersion } from "./types";
import type { MonitorProps } from "./PpoMonitor";

// Only requested for experiments predating the shared Actor protocol.
export default function Archive({ report, older, latest, back, newer }: MonitorProps) {
  const { config: cfg, live, rows, evaluations } = report;
  if (!cfg || !live) return null;
  const v4 = live.schema === "combat-search-4";
  return (
    <div className="rl-stack">
      <div className="rl-box">
        <Match cfg={cfg} hp={live.course?.hp ?? cfg.levels[0]} stage={live.course?.stage ?? 0} />
        <small>
          {modelVersion(live)} · 已保存 #{live.checkpoint}
        </small>
      </div>
      {older && (
        <div className="rl-back">
          第 {rows[0]?.version}–{rows.at(-1)?.version} 轮<button onClick={latest}>返回最新</button>
        </div>
      )}
      <details className="rl-box rl-fold rl-params">
        <summary>
          <HistoryIcon size={17} />
          历史实验参数<span>{live.train_schema}</span>
          <ChevronRight size={16} />
        </summary>
        <Specs cfg={cfg} live={live} />
      </details>
      {!!rows.length && (
        <>
          <details className="rl-box rl-fold rl-params">
            <summary>
              <HistoryIcon size={17} />
              旧版统计<span>使用该实验原有的训练指标</span>
              <ChevronRight size={16} />
            </summary>
            <div className="rl-layout">
              <Trends rows={rows} evaluations={evaluations} cfg={cfg} course={live.course} />
              <SideOverview rows={rows} cfg={cfg} />
            </div>
          </details>
          <History
            rows={rows}
            innerWeight={v4 ? cfg.entropy_inner : undefined}
            hero={heroName(cfg.hero)}
            rival={rivalName(cfg.rival)}
            isDuel={cfg.rival != null}
            isSunJian={cfg.hero === "sunjian"}
            back={back}
            newer={newer}
          />
        </>
      )}
    </div>
  );
}
