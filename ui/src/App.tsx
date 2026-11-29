import { useCallback, useEffect, useState } from "react";
import { AnimatePresence } from "motion/react";
import { Plus } from "lucide-react";
import { api, type Agent, type Run, type Stats, type Summary } from "./api";
import { ms, usd } from "./format";
import { Toast, type ToastMsg } from "./components/bits";
import { Compare } from "./components/Compare";
import { RunView } from "./components/RunView";
import { AgentSheet, NewRunSheet } from "./components/Sheets";
import { Sidebar } from "./components/Sidebar";

type Route = { view: "run"; id: string } | { view: "compare"; a: string; b: string } | { view: "home" };

function parse(hash: string): Route {
  const [, view, x, y] = hash.replace(/^#/, "").split("/");
  if (view === "run" && x) return { view: "run", id: x };
  if (view === "compare" && x && y) return { view: "compare", a: x, b: y };
  return { view: "home" };
}

export default function App() {
  const [route, setRoute] = useState<Route>(() => parse(location.hash));
  const [runs, setRuns] = useState<Summary[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [agent, setAgent] = useState<Agent>();
  const [sheet, setSheet] = useState<"new" | "agent" | null>(null);
  const [toast, setToast] = useState<ToastMsg | null>(null);
  const [err, setErr] = useState("");

  const refresh = useCallback(() => {
    Promise.all([api.runs(), api.stats(), api.agents()])
      .then(([r, s, a]) => { setRuns(r); setStats(s); setAgent(a[0]); setErr(""); })
      .catch(() => setErr("Can't reach the Agent Flight API. Start it with: make dev"));
  }, []);

  useEffect(refresh, [refresh]);
  useEffect(() => {
    const on = () => setRoute(parse(location.hash));
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  useEffect(() => {
    if (route.view === "home" && runs.length) {
      const first = runs.find((r) => r.status === "flagged") ?? runs[0];
      location.replace(`#/run/${first.id}`);
    }
  }, [route, runs]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (sheet || (e.target as HTMLElement).closest("input, textarea, select")) return;
      if (e.key === "n") { e.preventDefault(); setSheet("new"); }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [sheet]);

  const open = (id: string) => (location.hash = `#/run/${id}`);
  const compare = (a: string, b: string) => (location.hash = `#/compare/${a}/${b}`);
  const promote = async (r: Run) => {
    if (!agent || r.override?.type !== "config") return;
    await api.setConfig(agent.name, r.override.config ?? {});
    refresh();
    setToast({ tone: "good", text: <>Saved as the agent's config. Replay the flagged runs against it from the agent panel.</> });
  };

  const current = route.view === "run" ? route.id : route.view === "compare" ? route.b : undefined;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><span className="brand-mark" aria-hidden /> Agent Flight</div>
        {agent && (
          <button className="agent-chip" onClick={() => setSheet("agent")} title="Agent prompt and model">
            <span className="live-dot" /> {agent.title} <span className="mono faint">{agent.config.model}</span>
          </button>
        )}
        {stats && (
          <div className="stats">
            <div className="stat"><b>{stats.runs_24h}</b><span>runs, 24h</span></div>
            <div className={`stat ${stats.flagged ? "bad" : ""}`}><b>{stats.flagged}</b><span>flagged</span></div>
            <div className="stat"><b>{ms(stats.p50_ms)}</b><span>p50</span></div>
            <div className="stat"><b>{ms(stats.p95_ms)}</b><span>p95</span></div>
            <div className="stat"><b>{usd(stats.cost_usd)}</b><span>model spend</span></div>
          </div>
        )}
        <button className="btn primary" style={{ marginLeft: stats ? 0 : "auto" }} onClick={() => setSheet("new")} disabled={!agent}>
          <Plus /> New run <kbd>N</kbd>
        </button>
      </header>

      <div className="main">
        <Sidebar runs={runs} current={current} onOpen={open} />
        {err ? (
          <div className="empty-state"><div><h2>No connection</h2><p className="mono">{err}</p></div></div>
        ) : route.view === "run" ? (
          <RunView key={route.id} id={route.id} agent={agent} onOpen={open} onCompare={compare} onChanged={refresh} toast={setToast} />
        ) : route.view === "compare" ? (
          <Compare key={`${route.a}-${route.b}`} a={route.a} b={route.b} onOpen={open} onBack={() => history.back()} onPromote={promote} />
        ) : (
          <div className="empty-state faint">No runs yet. Seed some with: make seed</div>
        )}
      </div>

      <AnimatePresence>
        {sheet === "new" && agent && (
          <NewRunSheet agent={agent} onClose={() => setSheet(null)} onDone={(r) => { setSheet(null); refresh(); open(r.id); }} />
        )}
        {sheet === "agent" && agent && (
          <AgentSheet agent={agent} runs={runs} onClose={() => setSheet(null)} onSaved={refresh}
            onOpen={(a, b) => { setSheet(null); compare(a, b); }} />
        )}
      </AnimatePresence>
      <Toast msg={toast} onDone={() => setToast(null)} />
    </div>
  );
}
