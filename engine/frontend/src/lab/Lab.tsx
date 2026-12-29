import React, { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Pause, Play, RefreshCw, Settings2 } from "lucide-react";
import { experimentName } from "../tableCatalog";
import { mergeRows } from "./ppoMetrics";
import { Setup } from "./Setup";
import { date, modelVersion, request, statusNames, type Command, type Report, type Row } from "./types";
import "./lab.css";
import { PpoMonitor } from "./PpoMonitor";

const Archive = lazy(() => import("./Archive"));

export function Lab({ page }: { page: "train" | "monitor" }) {
  const [report, show] = useState<Report>();
  const [mergedRows, setMergedRows] = useState<Row[]>([]);
  const [error, warn] = useState("");
  const [pending, setPending] = useState<Command["op"]>();
  const [loadingMore, setLoadingMore] = useState(false);
  const [paging, setPaging] = useState<number[]>([]);
  const current = useRef<AbortController | undefined>(undefined);
  const writing = useRef(false);
  const selected = useRef<string | undefined>(undefined);
  const history = useRef<number[]>([]);
  const rowsRef = useRef<Row[]>([]);
  const moreRef = useRef(false);
  const monitor = page === "monitor";
  const live = report?.live,
    cfg = report?.config,
    name = report?.name ?? undefined;
  const working = !!pending && pending !== "status";
  const v4 = live?.schema === "combat-search-4";
  const rl = !!live?.train_schema?.startsWith("sgs-ppo-pfsp-");

  async function load(
    cmd: Command = {
      op: "status",
      name: selected.current,
      before: history.current.at(-1),
    },
    stack = history.current,
  ) {
    if (writing.current) return;
    current.current?.abort();
    const ctrl = new AbortController();
    current.current = ctrl;
    writing.current = cmd.op !== "status";
    setPending(cmd.op);
    try {
      const res = await request(cmd, ctrl.signal);
      if (ctrl.signal.aborted) return;
      const pages = cmd.op === "status" ? stack : [];
      const changedExp = res.name !== selected.current || cmd.op === "start";
      history.current = pages;
      selected.current = res.name ?? undefined;
      setPaging(pages);
      if (changedExp) {
        rowsRef.current = res.rows;
        setMergedRows(res.rows);
      } else if (pages.length === 0) {
        const next = mergeRows(rowsRef.current, res.rows);
        rowsRef.current = next;
        setMergedRows(next);
      } else {
        rowsRef.current = res.rows;
        setMergedRows(res.rows);
      }
      show(res);
      warn("");
      if (cmd.op === "start") location.hash = "monitor";
    } catch (e) {
      if (!ctrl.signal.aborted) warn(e instanceof Error ? e.message : "训练机暂不可用");
    } finally {
      if (current.current === ctrl) {
        current.current = undefined;
        writing.current = false;
        setPending(undefined);
      }
    }
  }

  async function loadOlder(targetRounds?: number) {
    if (moreRef.current || writing.current || !selected.current) return;
    const expName = selected.current;
    const oldest = rowsRef.current[0]?.version;
    if (!oldest || oldest <= 1) return;
    moreRef.current = true;
    setLoadingMore(true);
    try {
      const maxPages = targetRounds ? Math.min(10, Math.ceil(targetRounds / 120)) : 1;
      for (let p = 0; p < maxPages; p++) {
        if (selected.current !== expName) break;
        const before = rowsRef.current[0]?.version;
        if (!before || before <= 1) break;
        if (targetRounds && rowsRef.current.length >= targetRounds) break;
        const res = await request({ op: "status", name: expName, before });
        if (selected.current !== expName) break;
        if (!res.rows.length) break;
        const next = mergeRows(rowsRef.current, res.rows);
        if (next.length === rowsRef.current.length) break;
        rowsRef.current = next;
        setMergedRows(next);
        show((prev) => (prev ? { ...res, rows: next } : res));
        if (res.rows[0].version <= 1) break;
      }
    } catch (e) {
      warn(e instanceof Error ? e.message : "加载历史轮次失败");
    } finally {
      moreRef.current = false;
      setLoadingMore(false);
    }
  }

  useEffect(() => {
    load();
    const refresh = () => {
      if (!current.current && !moreRef.current && !document.hidden) load();
    };
    const timer = window.setInterval(refresh, 8000);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
      current.current?.abort();
    };
  }, []);

  const older = paging.length > 0;
  const displayRows = rl ? mergedRows : report?.rows ?? [];
  const hasMore = rl && (displayRows[0]?.version ?? 0) > 1;
  const effectiveReport = report && rl ? { ...report, rows: displayRows } : report;

  const monitorProps = effectiveReport && {
    report: effectiveReport,
    older,
    hasMore,
    loadingMore,
    onLoadMore: loadOlder,
    latest: () => load({ op: "status", name }, []),
    back:
      !working && effectiveReport.rows[0]?.version > 1
        ? (version: number) =>
            load({ op: "status", name, before: version }, [...paging, version])
        : undefined,
    newer:
      !working && older
        ? () => load({ op: "status", name, before: paging.at(-2) }, paging.slice(0, -1))
        : undefined,
  };

  return (
    <main className="rl">
      <div className="rl-top">
        <div className="rl-top-title">
          <h1>{monitor ? "训练监控" : "训练配置"}</h1>
          {live && (
            <div className={"rl-status " + live.status}>
              <i />
              <span className="mono">{modelVersion(live)}</span>
              <span>· {statusNames[live.status] ?? live.status}</span>
            </div>
          )}
          <small className="rl-sync mono">
            {report ? date(report.time).slice(6) + " 同步" : "正在连接…"}
          </small>
        </div>
        <div className="rl-actions">
          {!!report?.names.length && (
            <select
              aria-label="选择实验"
              disabled={working}
              value={name}
              onChange={(e) => {
                rowsRef.current = [];
                setMergedRows([]);
                load({ op: "status", name: e.target.value }, []);
              }}
            >
              {report.active && report.names.includes(report.active) && (
                <option value={report.active}>{experimentName(report.active)} · 运行中</option>
              )}
              {report.names.some((n) => n !== report.active) && (
                <optgroup label="历史实验">
                  {report.names
                    .filter((n) => n !== report.active)
                    .map((n) => (
                      <option key={n} value={n}>
                        {experimentName(n)}
                      </option>
                    ))}
                </optgroup>
              )}
            </select>
          )}
          <button onClick={() => load()} disabled={!!pending} title="刷新" aria-label="刷新">
            <RefreshCw className={pending === "status" ? "rl-spin" : ""} size={15} />
          </button>
          {monitor && v4 && name && report?.active === name && !report.local && (
            <button
              disabled={working || live?.status === "pausing"}
              onClick={() => load({ op: "pause", name })}
            >
              <Pause size={14} />
              暂停
            </button>
          )}
          {monitor && v4 && name && !report?.busy && report?.can_resume && (
            <button disabled={working} onClick={() => load({ op: "resume", name })}>
              <Play size={14} />
              原参数续训
            </button>
          )}
          <a className="rl-cta-link" href={monitor ? "#train" : "#monitor"}>
            <Settings2 size={14} />
            {monitor ? (report?.local ? "导出配置" : "新建训练") : "返回监控"}
          </a>
        </div>
      </div>
      {report?.local && (
        <div className="rl-back">本地只读模式 · 实验数据读取自本机，请在终端启动 / 暂停 / 续训。</div>
      )}
      {error && (
        <div className="rl-message" role="alert">
          {error} {report && "当前保留上次同步的数据。"}
        </div>
      )}
      {report?.busy && !report.active && (
        <div className="rl-message">
          显卡锁已占用，当前网关没有识别到对应实验。请核对本机演武台和训练机版本。
        </div>
      )}
      {monitor && report?.active && report.active !== name && (
        <div className="rl-back">
          <span>正在运行：{experimentName(report.active)}</span>
          <button
            disabled={!!pending}
            onClick={() => {
              rowsRef.current = [];
              setMergedRows([]);
              load({ op: "status", name: report.active! }, []);
            }}
          >
            切到运行中实验
          </button>
        </div>
      )}
      {monitor && live?.schema === "combat-search-3" && (
        <div className="rl-back">v3 历史记录仅供查看。暂停或续训请使用原版本。</div>
      )}
      {live?.error && (
        <div className="rl-message" role="alert">
          {live.error}
        </div>
      )}
      {!report && !error && <div className="rl-box rl-empty">正在读取实验和设备状态…</div>}
      {report &&
        (!monitor ? (
          <Setup report={report} busy={working || !!error} send={load} />
        ) : !cfg || !live ? (
          <div className="rl-box rl-empty">
            还没有训练记录，<a href="#train">配置第一场自博弈</a>
          </div>
        ) : rl ? (
          <PpoMonitor key={name} {...monitorProps!} />
        ) : (
          <Suspense fallback={<div className="rl-box rl-empty">读取历史记录…</div>}>
            <Archive key={name} {...monitorProps!} />
          </Suspense>
        ))}
    </main>
  );
}
