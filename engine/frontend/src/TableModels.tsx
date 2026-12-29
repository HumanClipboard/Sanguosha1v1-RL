import React, { useEffect, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { api } from "./api";
import { heroIds, type HeroId, heroName } from "./heroes";
import {
  blankGroups,
  modelContext,
  modelHero,
  modelOptionLabel,
  modelRound,
  supports,
  type Model,
} from "./tableCatalog";

export function ModelSelect({
  models,
  hero,
  role,
  home,
  manual,
  loading,
  automatic,
  value,
  change,
}: {
  models: Model[];
  hero?: HeroId;
  role: HeroId | null | undefined;
  home: boolean;
  manual: boolean;
  loading: boolean;
  automatic: boolean;
  value?: string;
  change: (value: string | undefined) => void;
}) {
  const label = home ? "出战方策略" : "对手方策略";
  const items =
    role === undefined ? [] : models.filter((m) => supports(m, role));
  const selected = items.find((m) => m.id === value);
  const fullName = (m: Model) => modelOptionLabel(m, role ?? null, home);
  const option = (m: Model) => (
    <option key={m.id} value={m.id}>
      {fullName(m)}
    </option>
  );
  const latest = items.find((m) => m.anchor == null);
  if (role === undefined || manual)
    return <select aria-label={label} disabled>
      <option>{role === undefined ? "待选武将" : "手动操作"}</option>
    </select>;

  return (
    <span className="modelPicker">
    {selected && (
      <span className="modelValue" aria-hidden="true">
        <span>
          <b>{modelHero(selected, role, home)}</b>
          <span>第 {modelRound(selected, role, home)} 轮</span>
          <em>{selected.local ? "本地权重" : selected.anchor != null ? "最佳" : automatic ? "开局取最新" : "该实验最新"}</em>
          <small>{modelContext(selected, role)}</small>
        </span>
        <ChevronDown size={15} />
      </span>
    )}
    <select
      aria-label={label}
      title={selected ? fullName(selected) : label}
      value={automatic ? "latest" : (value ?? "latest")}
      onChange={(e) => change(e.target.value === "latest" ? undefined : e.target.value)}
    >
      <option value="latest">
        {latest
          ? `最新 · ${modelOptionLabel(latest, role ?? null, home)}`
          : loading
            ? "读取模型中…"
            : "暂无可用模型"}
      </option>
      {value && !selected && (
        <option value={value} disabled>
          {loading ? "读取模型中…" : "模型不可用，请重选"}
        </option>
      )}
      {role === null
        ? blankGroups(items, hero).map((group) => (
            <optgroup key={group.hero} label={`对练${heroName(group.hero)}`}>
              {group.models.map(option)}
            </optgroup>
          ))
        : items.length > 0 && (
            <optgroup label="指定模型">{items.map(option)}</optgroup>
          )}
      <option value="">随机出牌</option>
    </select>
    </span>
  );
}

type Catalog = { models: Model[]; stale?: boolean; warning?: string };

export function useTableModels(active: boolean) {
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [error, setError] = useState("");
  const [revision, refresh] = useState(0);
  const lastRefresh = useRef(0);
  useEffect(() => {
    if (!active) return;
    let current = true;
    const manual = lastRefresh.current !== revision;
    lastRefresh.current = revision;
    setError("");
    function show(data: Catalog) {
      if (!current) return;
      setModels(data.models.filter((m) =>
        heroIds.includes(m.hero) && (!m.rival || heroIds.includes(m.rival))));
      setError(data.warning ?? "");
      setLoading(false);
    }
    async function load() {
      if (!manual) {
        const data = await api<Catalog>("models");
        show(data);
        if (!current || !data.stale || data.warning) return;
      }
      // Leave the existing local policy playable while SSH is in flight.
      setSyncing(true);
      show(await api<Catalog>("models?refresh=true"));
    }
    load()
      .catch(() => {
        if (current) setError("模型列表读取失败，可刷新重试。");
      })
      .finally(() => {
        if (current) {
          setLoading(false);
          setSyncing(false);
        }
      });
    return () => {
      current = false;
    };
  }, [active, revision]);
  return { models, loading, syncing, error, refresh: () => refresh((n) => n + 1) };
}
