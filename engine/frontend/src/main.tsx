import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Swords, ChartNoAxesCombined, SlidersHorizontal, Activity, X } from "lucide-react";
import { api } from "./api";
import { Table } from "./Table";
import { Battle } from "./Battle";

import "./style.css";
import "./studio.css";
import "./duel.css";
import { Lab } from "./lab/Lab";

const pages = [
  ["table", "对局牌桌", Swords],
  ["battle", "实战测试", ChartNoAxesCombined],
  ["train", "训练配置", SlidersHorizontal],
  ["monitor", "训练监控", Activity],
] as const;
const currentPage = () => {
  const key = location.hash.slice(1);
  if (key === "remote") return "monitor";
  return pages.find(([id]) => id === key)?.[0] ?? "monitor";
};


function App() {
  const [page, select] = useState(currentPage);
  const [error, warn] = useState("");
  const [connected, setConnected] = useState<boolean>();
  useEffect(() => {
    const check = () =>
      api<{ mode: string }>("health")
        .then(({ mode }) => setConnected(mode === "engine"))
        .catch(() => setConnected(false));
    check();
    const timer = window.setInterval(check, 10000);
    function update() {
      select(currentPage());
      warn("");
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", update);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("hashchange", update);
    };
  }, []);
  const navigation = (menu = false) => (
    <header className={menu ? "tableNav" : "studioNav"}>
      <a className="brand" href="#monitor">
        <span>武</span>
        <strong>
          演武台
          <small>强化学习</small>
        </strong>
      </a>
      <nav aria-label="演武台主导航">
        {pages.map(([id, title, Icon]) => (
          <a
            key={id}
            href={"#" + id}
            className={page === id ? "current" : ""}
            aria-current={page === id ? "page" : undefined}
          >
            <Icon size={17} />
            {title}
          </a>
        ))}
      </nav>
      <span className="status" role="status">
        <i className={connected === false ? "bad" : connected ? "live" : ""} />
        {connected == null ? "正在连接" : connected ? "本机引擎" : "服务断开"}
      </span>
    </header>
  );
  return (
    <>
      {page !== "table" && navigation()}
      {error && (
        <button role="alert" className="studio-error" onClick={() => warn("")}>
          {error}
          <X size={16} />
        </button>
      )}
      <div hidden={page !== "table"}>
        <Table navigation={navigation} active={page === "table"} warn={warn} />
      </div>
      <div className="page-host" hidden={page === "table"}>
        <Battle active={page === "battle"} warn={warn} />
        {(page === "monitor" || page === "train") && <Lab page={page} />}
      </div>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
