import React from "react";
import { heroTitle, profile, portraitStyle } from "../heroes";
import { type Config, fmt, pct } from "./types";

export function Match({
  cfg,
  hp,
  stage,
  low,
}: {
  cfg: Config;
  hp: number;
  stage: number;
  low?: number;
}) {
  if (cfg.hero_pool?.length) return (
    <div className="rl-match">
      <div>
        <div className="rl-duel">{cfg.hero_pool.length} 名武将联合训练</div>
        <small>{cfg.hero_pool.map(heroTitle).join("、")}</small>
        <small>双方从同一武将池抽取，包含镜像对局</small>
      </div>
    </div>
  );
  return (
    <div className="rl-match">
      <img
        alt=""
        style={portraitStyle(cfg.hero)}
        src={profile(cfg.hero).skins[0].portrait}
      />
      <div>
        <div className="rl-duel">
          {heroTitle(cfg.hero)} <i>对</i>{" "}
          {cfg.rival ? heroTitle(cfg.rival) : "白板 " + fmt(hp)}
        </div>
        {cfg.rival ? (
          <small>{cfg.hero === "blank4" && cfg.rival === "blank4" ? "双方无武将技能 · 固定 4 血 · 配对换座" : "武将单挑 · 配对换座"}</small>
        ) : (
          <>
            <small>
              第 {stage + 1} / {cfg.levels.length} 档　·　目标{" "}
              {fmt(cfg.levels.at(-1))} 血
            </small>
            <div className="rl-track" aria-label="体力课程进度">
              {cfg.levels.map((n, i) => (
                <i
                  key={n}
                  title={n + " 血"}
                  className={i < stage ? "done" : i === stage ? "here" : ""}
                />
              ))}
            </div>
            <small>
              {stage + 1 === cfg.levels.length
                ? "已在目标档"
                : "下档 " +
                  fmt(cfg.levels[stage + 1]) +
                  " 血　·　晋级胜率 ≥ " +
                  pct(cfg.promote)}
            </small>
            {low != null && stage > 0 && cfg.demote > 0 && (
              <small>
                低于 {pct(cfg.demote)}　{low} / {cfg.demote_after} 次后降档
              </small>
            )}
          </>
        )}
      </div>
    </div>
  );
}
