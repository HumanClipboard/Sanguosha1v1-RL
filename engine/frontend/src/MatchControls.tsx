import React from "react";
import { Policy, policyName } from "./api";
import { HeroId, heroTitle, heroIds } from "./heroes";

export function HeroSelect({
  value,
  change,
  disabled,
}: {
  value: HeroId | undefined;
  change: (hero: HeroId) => void;
  disabled?: boolean;
}) {
  return (
    <label className="heroSelect">
      出战武将
      <select
        value={value ?? ""}
        disabled={disabled}
        onChange={(e) => change(e.target.value as HeroId)}
      >
        <option value="" disabled>
          请选择武将
        </option>
        {heroIds.map((id) => (
          <option key={id} value={id}>
            {heroTitle(id)}
          </option>
        ))}
      </select>
    </label>
  );
}

export function PolicySelect({
  value,
  change,
}: {
  value: Policy;
  change: (policy: Policy) => void;
}) {
  return (
    <label>
      模型出牌
      <select value={value} onChange={(e) => change(e.target.value as Policy)}>
        <option value="argmax">{policyName("argmax")}</option>
        <option value="sample">{policyName("sample")}</option>
      </select>
    </label>
  );
}

export function RivalSelect({
  value,
  change,
}: {
  value: HeroId | null | undefined;
  change: (id: HeroId | null) => void;
}) {
  return (
    <label className="heroSelect">
      对手
      <select
        value={value === undefined ? "unset" : (value ?? "")}
        onChange={(e) => change((e.target.value || null) as HeroId | null)}
      >
        {value === undefined && (
          <option value="unset" disabled>
            请选择对手
          </option>
        )}
        <option value="">白板</option>
        {heroIds.map((id) => (
          <option key={id} value={id}>
            {heroTitle(id)}
          </option>
        ))}
      </select>
    </label>
  );
}
