import { heroIds, profile } from "./heroes.ts";

export type Policy = "argmax" | "sample";
export const policyName = (policy: Policy) =>
  policy === "sample" ? "按概率抽样" : "贪心选择 · Argmax";

async function checkRoster() {
  const response = await fetch("/api/roster", { cache: "no-store" });
  if (response.status === 404)
    throw Error("当前端口仍在运行旧版引擎。请双击“一键启动网页.bat”，在新打开的页面对战。");
  if (!response.ok) throw Error("无法读取本机引擎的武将表，请检查网页服务。");
  const roster: Record<string, ReturnType<typeof profile>> = await response.json();
  const matches = heroIds.every((id) => {
    const local = profile(id), remote = roster[id];
    return remote?.general === local.general && remote.hp === local.hp &&
      remote.max === local.max && JSON.stringify(remote.skills) === JSON.stringify(local.skills);
  });
  if (!matches || Object.keys(roster).length !== heroIds.length)
    throw Error("网页与引擎的武将表不一致。请用“一键启动网页.bat”重新打开，若仍不一致请运行 engine\\sgs.ps1 build。");
}

export async function api<T>(url: string, data?: object): Promise<T> {
  if (url === "new" || url === "battle/start") await checkRoster();
  const res = await fetch(
    "/api/" + url,
    data === undefined
      ? { headers: { "X-SGS-Studio": "1" } }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))).detail;
    throw Error(
      Array.isArray(err)
        ? err.map((e) => e.loc.slice(1).join(".") + " " + e.msg).join(" / ")
        : err || "服务返回 " + res.status,
    );
  }
  return res.json();
}
export const fmt = (n?: number, d = 0) =>
  n == null ? "—" : n.toLocaleString("zh-CN", { maximumFractionDigits: d });
export const pct = (v?: number) =>
  v == null ? "—" : (v * 100).toFixed(1) + "%";
