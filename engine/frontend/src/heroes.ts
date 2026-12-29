import catalog from "../../crates/engine/src/heroes.json" with { type: "json" };
export type HeroId = keyof typeof catalog;
export const legacyHero: HeroId = "sunjian";
export const heroIds = Object.keys(catalog) as HeroId[];
export const namedHeroes = heroIds.filter(id => catalog[id].general !== "Blank");
const factions: Record<string, string> = {
  wei: "魏",
  shu: "蜀",
  wu: "吴",
  qun: "群",
  shen: "神",
  jin: "晋",
};
export const factionName = (key: string) => factions[key] ?? key;
export const profile = (id: HeroId = legacyHero) => catalog[id];
export const heroName = (id?: HeroId) => profile(id).name;
export function heroTitle(id?: HeroId) {
  const { name, hp, max } = profile(id);
  return name + " " + hp + "/" + max;
}

export function appearance(
  hero: HeroId,
  preferences: Partial<Record<HeroId, number>>,
) {
  const skins = profile(hero).skins;
  return skins[preferences[hero] ?? 0] ?? skins[0];
}

export const rivalName = (id?: HeroId | null) => (id ? heroName(id) : "白板");

export function portraitStyle(id?: HeroId | null) {
  if (!id) return undefined;
  const skin = profile(id).skins[0];
  return "position" in skin
    ? { objectPosition: String(skin.position) }
    : undefined;
}
