import { useMemo, useState } from "react";
import { CornerDownRight } from "lucide-react";
import type { Summary } from "../api";
import { ago, incidentLabel, inputTitle, ms } from "../format";

type Filter = "all" | "flagged" | "errors" | "forks";

export function Sidebar({ runs, current, onOpen }: { runs: Summary[]; current?: string; onOpen: (id: string) => void }) {
  const [filter, setFilter] = useState<Filter>("all");

  const { roots, kids } = useMemo(() => {
    const ids = new Set(runs.map((r) => r.id));
    const kids = new Map<string, Summary[]>();
    const roots: Summary[] = [];
    for (const r of runs) {
      if (r.parent_id && ids.has(r.parent_id)) kids.set(r.parent_id, [...(kids.get(r.parent_id) ?? []), r]);
      else roots.push(r);
    }
    return { roots, kids };
  }, [runs]);

  const manyAgents = new Set(runs.map((r) => r.agent)).size > 1;
  const counts = {
    all: roots.length,
    flagged: roots.filter((r) => r.status === "flagged").length,
    errors: roots.filter((r) => r.status === "error" || r.status === "diverged").length,
    forks: runs.filter((r) => r.mode !== "recorded").length,
  };

  const shown =
    filter === "forks" ? runs.filter((r) => r.mode !== "recorded")
      : filter === "flagged" ? roots.filter((r) => r.status === "flagged")
        : filter === "errors" ? roots.filter((r) => r.status === "error" || r.status === "diverged")
          : roots;

  const Row = ({ r, child }: { r: Summary; child?: boolean }) => (
    <button className={`runrow ${child ? "child" : ""} ${r.id === current ? "on" : ""}`} onClick={() => onOpen(r.id)}>
      {child ? <CornerDownRight size={13} className="branch-glyph" /> : <span className={`status-dot ${r.status}`} />}
      <span style={{ minWidth: 0 }}>
        <span className="msg">{child ? (r.label ?? `${r.mode === "fork" ? `fork at step ${r.fork_at}` : "replay"}`) : inputTitle(r.input)}</span>
        <span className="meta">
          {child && <span className={`status-dot ${r.status}`} style={{ marginTop: 0 }} />}
          {manyAgents && !child && <span className="mono">{r.agent}</span>}
          <span>{ago(r.started_at)}</span>
          <span>{r.steps} steps</span>
          <span>{ms(r.duration_ms)}</span>
          {r.incidents.slice(0, 2).map((c) => <span key={c} className="tag bad">{incidentLabel(c)}</span>)}
        </span>
      </span>
    </button>
  );

  return (
    <nav className="sidebar" aria-label="Runs">
      <div className="filters" role="tablist">
        {(["all", "flagged", "errors", "forks"] as Filter[]).map((f) => (
          <button key={f} role="tab" aria-selected={filter === f} className={`filter ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>
            {f[0].toUpperCase() + f.slice(1)} <span className="n">{counts[f]}</span>
          </button>
        ))}
      </div>
      <div className="runlist">
        {shown.map((r) => (
          <div key={r.id}>
            <Row r={r} child={filter === "forks"} />
            {filter !== "forks" && (kids.get(r.id) ?? []).map((k) => <Row key={k.id} r={k} child />)}
          </div>
        ))}
        {!shown.length && <div className="faint" style={{ padding: 16, fontSize: 13 }}>Nothing here.</div>}
      </div>
      <div className="footer-keys" aria-label="Keyboard shortcuts">
        <span><kbd>space</kbd> play</span><span><kbd>J</kbd><kbd>K</kbd> step</span><span><kbd>F</kbd> fork</span>
        <span><kbd>R</kbd> replay</span><span><kbd>N</kbd> new</span>
      </div>
    </nav>
  );
}
