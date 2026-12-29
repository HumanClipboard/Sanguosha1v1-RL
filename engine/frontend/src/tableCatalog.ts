import { heroIds, heroName, rivalName, type HeroId } from "./heroes.ts";

export type Model = {
  id: string;
  hero: HeroId;
  heroes?: HeroId[];
  rival?: HeroId | null;
  name: string;
  version: number;
  local?: boolean;
  anchor?: number;
  candidate_role?: 0 | 1;
};

const sortedHeroIds = [...heroIds].sort((a, b) => b.length - a.length);

function splitHeroPrefix(name: string): { heroes: HeroId[]; rest: string } | null {
  for (const a of sortedHeroIds) {
    if (!name.startsWith(a)) continue;
    const afterA = name.slice(a.length);
    if (!afterA) return { heroes: [a], rest: "" };
    if (afterA.startsWith("_vs_")) {
      const restB = afterA.slice(4);
      for (const b of sortedHeroIds) {
        if (!restB.startsWith(b)) continue;
        const afterB = restB.slice(b.length);
        if (!afterB) return { heroes: [a, b], rest: "" };
        if (afterB.startsWith("_")) return { heroes: [a, b], rest: afterB.slice(1) };
      }
    }
    if (afterA.startsWith("_")) return { heroes: [a], rest: afterA.slice(1) };
  }
  return null;
}

function isDateToken(token: string) {
  if (!/^\d{4}$/.test(token)) return false;
  const month = Number(token.slice(0, 2));
  const day = Number(token.slice(2, 4));
  return month >= 1 && month <= 12 && day >= 1 && day <= 31;
}

function isTimeToken(token: string) {
  if (!/^\d{6}$/.test(token)) return false;
  const hour = Number(token.slice(0, 2));
  const min = Number(token.slice(2, 4));
  const sec = Number(token.slice(4, 6));
  return hour <= 23 && min <= 59 && sec <= 59;
}

function formatRunTag(rest: string) {
  if (!rest) return "";
  const exact = /^(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/.exec(rest);
  if (exact) return `${exact[1]}/${exact[2]} ${exact[3]}:${exact[4]}:${exact[5]}`;
  const dateParts: string[] = [];
  const otherParts: string[] = [];
  for (const token of rest.split(/[_-]+/).filter(Boolean)) {
    if (isDateToken(token))
      dateParts.push(`${token.slice(0, 2)}/${token.slice(2, 4)}`);
    else if (isTimeToken(token))
      dateParts.push(`${token.slice(0, 2)}:${token.slice(2, 4)}:${token.slice(4, 6)}`);
    else if (/^r\d+$/i.test(token))
      otherParts.push(`R${token.slice(1)}`);
    else otherParts.push(token);
  }
  return [...dateParts, ...otherParts].join(" ");
}

export function experimentTag(name: string) {
  const parsed = splitHeroPrefix(name);
  return parsed ? formatRunTag(parsed.rest) : name;
}

export function experimentName(name: string) {
  const parsed = splitHeroPrefix(name);
  if (!parsed) return name;
  const title = parsed.heroes.map((id) => heroName(id)).join(" 对 ");
  const tag = formatRunTag(parsed.rest);
  return tag ? `${title} · ${tag}` : title;
}

export function modelName(model: Model) {
  const run = model.id.split(/[~@]/)[0];
  const extra = model.name.slice(run.length);
  const base = experimentName(run);
  if (base !== run) return base + extra;
  return `${heroName(model.hero)} 对 ${rivalName(model.rival ?? null)} · ${run}${extra}`;
}

export function modelContext(model: Model, role: HeroId | null) {
  const run = model.id.split(/[~@]/)[0];
  const tag = experimentTag(run);
  if (model.heroes?.length)
    return [`${model.heroes.length} 名武将联合训练`, tag].filter(Boolean).join(" · ");
  const extra = model.name.slice(run.length).replace(/^\s*·\s*/, "");
  if (extra) return [extra, tag].filter(Boolean).join(" · ");
  const rival = model.rival ?? null;
  const matchup =
    model.hero === rival
      ? "镜像对练"
      : role === model.hero
        ? `对 ${rivalName(rival)}`
        : `对 ${heroName(model.hero)}`;
  return [matchup, tag].filter(Boolean).join(" · ");
}

export function modelOptionLabel(model: Model, role: HeroId | null, home: boolean) {
  const context = modelContext(model, role);
  const label = modelLabel(model, role, home) + (model.local ? " · 本地" : "");
  return context ? `${label}（${context}）` : label;
}

export function pairOptionLabel(model: Model) {
  const run = model.id.split(/[~@]/)[0];
  const tag = experimentTag(run);
  const extra = model.name.slice(run.length).replace(/^\s*·\s*/, "");
  const home = heroName(model.hero);
  const away = rivalName(model.rival ?? null);
  const suffix = tag ? `（${tag}）` : "";
  if (model.anchor == null)
    return `${home} 对 ${away} · 第 ${model.version} 轮${model.local ? " · 本地" : ""}${suffix}`;
  const first = modelRound(model, model.hero, true);
  const second = modelRound(model, model.rival ?? null, false);
  return `${home} #${first} 对 ${away} #${second}${extra ? " · " + extra : ""}${suffix}`;
}

export function formatModelId(
  models: Model[],
  id: string,
  role: HeroId | null,
  home: boolean,
  loadedVersion?: number | null,
) {
  const [prefix, round] = id.split("@");
  // Results stay on the weights actually loaded, even after a catalog refresh.
  if (loadedVersion != null && !prefix.includes("~")) {
    const source = models.find((m) => m.id.split("@")[0] === prefix);
    const label = source ? modelHero(source, role, home) : experimentName(prefix);
    return `${label} · 第 ${loadedVersion} 轮`;
  }
  const found = models.find((m) => m.id === id);
  if (found) return modelLabel(found, role, home);
  const run = prefix.split("~")[0];
  const base = experimentName(run);
  return round && /^\d+$/.test(round) ? `${base} · 第 ${round} 轮` : base;
}

export function blankGroups(models: Model[], hero?: HeroId) {
  const ids = hero ? [hero, ...heroIds.filter((id) => id !== hero)] : heroIds;
  return ids
    .map((id) => ({
      hero: id,
      models: models.filter((m) => m.hero === id && !m.rival),
    }))
    .filter((group) => group.models.length);
}

// undefined follows the latest publication. An empty string explicitly means random.
type Preferences = {
  hero?: HeroId;
  rival?: HeroId | null;
  watch?: boolean;
  run?: string;
  opponent?: string;
};

// Match the server's role selection. A hero can play either side regardless
// of its original seat. In mirrors, use the matching network from the pair.
export function supports(model: Model, id?: HeroId | null) {
  return id ? model.hero === id || model.rival === id || !!model.heroes?.includes(id) : !model.rival;
}

export function modelRound(m: Model, id: HeroId | null, home: boolean) {
  const second = (m.rival ?? null) === id && (!home || m.hero !== id);
  return Number(second) === (m.candidate_role ?? 0) ? m.version : (m.anchor ?? m.version);
}

export function modelHero(m: Model, id: HeroId | null, home: boolean) {
  return rivalName(id) + (m.hero === m.rival ? (home ? "（出战）" : "（对手）") : "");
}

export function modelLabel(m: Model, id: HeroId | null, home: boolean) {
  return `${modelHero(m, id, home)} · 第 ${modelRound(m, id, home)} 轮`;
}

export function pairLabel(m: Model) {
  return `${modelLabel(m, m.hero, true)} / ${modelLabel(m, m.rival ?? null, false)}`;
}

// The server orders experiments by publication time. Round numbers are
// comparable only within one experiment. A frozen evaluation is opt-in.
export function latestLineup(models: Model[]) {
  const m = models.find((m) => m.anchor == null);
  return m && { hero: m.hero, rival: m.rival ?? null };
}

export function initialLineup(
  models: Model[],
  saved?: { hero: HeroId; rival: HeroId | null; hp: number },
) {
  const latest = latestLineup(models);
  if (!saved) return latest;
  if (!models.length || !latest) return saved;
  const resolved = resolveModels(models, saved);
  if (!resolved.run && !resolved.opponent) return latest;
  return saved;
}

export function resolveModels(models: Model[], prefs: Preferences) {
  function resolve(role: HeroId | null | undefined, choice?: string) {
    if (role === undefined) return undefined;
    if (choice === "") return "";
    const items = models.filter((m) => supports(m, role));
    if (choice == null) return items.find((m) => m.anchor == null)?.id;
    const key = choice.split("@")[0];
    // A missing explicit selection stays visible until the user changes it.
    return items.find((m) => m.id.split("@")[0] === key)?.id ?? choice;
  }
  return {
    run: resolve(prefs.hero, prefs.run),
    opponent: resolve(prefs.rival, prefs.opponent),
    watch: prefs.watch ?? true,
  };
}

export function strategyReady(models: Model[], key: string | undefined, loading: boolean) {
  return key === "" || (!loading && !!key && models.some((m) => m.id === key));
}
