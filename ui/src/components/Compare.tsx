import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { ArrowLeft, Download, FileCheck2, GitBranch } from "lucide-react";
import { api, type Diff, type Run, type Step } from "../api";
import { incidentLabel, inputTitle, ms, outcomeLabel, outcomeValue, shortId, stepSummary, usd } from "../format";
import { useWidth } from "./bits";
import { segClass } from "./Tape";


function Card({ step, run, op, side }: { step: Step | null; run: Run; op: string; side: "a" | "b" }) {
  if (!step) return <div className="lane-card empty">no step {side === "a" ? "here in the original" : "here in this run"}</div>;
  const bad = run.incidents.some((i) => i.step === step.index);
  const color = { llm: "var(--llm)", tool: "var(--tool)", effect: "var(--effect)", err: "var(--bad)" }[segClass(step)];
  return (
    <div className={`lane-card ${bad ? "bad" : op === "changed" ? "changed" : ""}`}>
      <div className="k">
        <span className="mono">#{step.index}</span>
        <span style={{ color }}>{step.kind === "llm" ? step.name : step.side_effect ? "side effect" : "tool"}</span>
        {step.source !== "live" && <span>{step.source === "tape" ? "from tape" : step.source}</span>}
        <span style={{ marginLeft: "auto" }}>{ms(step.latency_ms)}</span>
      </div>
      <div className="w">{stepSummary(step)}</div>
      {bad && <div className="k" style={{ color: "#ff8ea0", marginTop: 4, marginBottom: 0 }}>
        {run.incidents.filter((i) => i.step === step.index).map((i) => i.title).join(" · ")}
      </div>}
    </div>
  );
}

export function Compare({ a, b, onOpen, onBack, onPromote }: {
  a: string; b: string; onOpen: (id: string) => void; onBack: () => void; onPromote: (r: Run) => void;
}) {
  const [data, setData] = useState<{ diff: Diff; A: Run; B: Run } | null>(null);
  const [err, setErr] = useState("");
  const [ref, width] = useWidth<HTMLDivElement>();

  useEffect(() => {
    setData(null);
    Promise.all([api.diff(a, b), api.run(a), api.run(b)])
      .then(([diff, A, B]) => setData({ diff, A, B }))
      .catch((e) => setErr(String(e.message)));
  }, [a, b]);

  if (err) return <div className="empty-state">{err}</div>;
  if (!data) return <div className="empty-state faint">Lining up the tapes…</div>;
  const { diff, A, B } = data;
  const fd = diff.first_divergence ?? diff.rows.length;
  const GAP = matchMedia("(max-width: 720px)").matches ? 20 : 56; // the spine column, as in styles.css
  const lane = (width - GAP) / 4; // centre of each side column
  const L = lane, C = width / 2, R = width - lane;
  const isFork = B.mode === "fork";
  const changes = Object.entries(diff.outcome_changes);

  return (
    <div className="view">
      <div className="runhead">
        <div>
          <div className="crumbs">
            <button className="btn ghost" style={{ height: 24, padding: "0 6px" }} onClick={onBack}><ArrowLeft /> Back</button>
            <span>Compare</span>
          </div>
          <h1>
            {diff.identical
              ? "The two runs are identical, step for step."
              : diff.incidents_fixed.length && !diff.incidents_new.length
                ? `The ${B.mode === "fork" ? "fork" : "replay"} fixes ${diff.incidents_fixed.map(incidentLabel).join(" and ")}.`
                : diff.incidents_new.length
                  ? `The new run introduces ${diff.incidents_new.map(incidentLabel).join(" and ")}.`
                  : `The runs part ways at step ${diff.rows[fd]?.a ?? diff.rows[fd]?.b}.`}
          </h1>
          <div className="crumbs">
            <span className="mono">{inputTitle(A.input)}</span>
          </div>
        </div>
        <div className="actions">
          {isFork && B.override?.type === "config" && (
            <button className="btn" onClick={() => onPromote(B)} title="Make this the agent's prompt and model">
              <FileCheck2 /> Use this config for the agent
            </button>
          )}
          <a className="btn" href={api.exportUrl(B.id, "evalgate")} download>
            <Download /> Export evalgate case
          </a>
        </div>
      </div>

      <div className="compare">
        <div className="verdict">
          <div>
            <h4>Incidents</h4>
            <div className="tags">
              {diff.incidents_fixed.map((c) => <span key={c} className="tag good strike">{incidentLabel(c)}</span>)}
              {diff.incidents_new.map((c) => <span key={c} className="tag bad">new: {incidentLabel(c)}</span>)}
              {diff.a.incidents.filter((c) => diff.b.incidents.includes(c)).map((c) => <span key={c} className="tag bad">{incidentLabel(c)}</span>)}
              {!diff.a.incidents.length && !diff.b.incidents.length && <span className="muted">none in either run</span>}
            </div>
          </div>
          <div>
            <h4>What changed</h4>
            {changes.length ? changes.slice(0, 3).map(([k, [x, y]]) => (
              <div key={k} className="big" style={{ fontSize: 15 }}>
                <span className="muted" style={{ fontWeight: 400, fontSize: 13 }}>{outcomeLabel[k] ?? k}</span>
                <span className="from">{outcomeValue(k, x)}</span> {outcomeValue(k, y)}
              </div>
            )) : <span className="muted">same outcome</span>}
          </div>
          <div>
            <h4>Diverges at</h4>
            <div className="big">{diff.identical ? "—" : `step ${diff.rows[fd]?.b ?? diff.rows[fd]?.a}`}
              <span className="muted" style={{ fontSize: 13, fontWeight: 400 }}>{fd} shared step{fd === 1 ? "" : "s"}</span>
            </div>
          </div>
          <div>
            <h4>Cost and time</h4>
            <div className="big">
              {usd(B.cost_usd)}
              <span className="muted" style={{ fontSize: 13, fontWeight: 400 }}>
                {diff.delta.cost_usd >= 0 ? "+" : "−"}{usd(Math.abs(diff.delta.cost_usd))} · {ms(B.duration_ms)} · {B.steps.length} steps
              </span>
            </div>
          </div>
        </div>

        <div className="lanes-head">
          <div><button className="btn ghost" style={{ height: 24 }} onClick={() => onOpen(A.id)}>Original · {shortId(A.id)}</button></div>
          <div />
          <div>
            <button className="btn ghost" style={{ height: 24, color: "var(--orange)" }} onClick={() => onOpen(B.id)}>
              <GitBranch /> {B.mode === "fork" ? `Fork at step ${B.fork_at}` : B.mode === "replay" ? "Replay" : "Run"} · {shortId(B.id)}
              {B.label && <span className="faint"> · {B.label}</span>}
            </button>
          </div>
        </div>

        <div ref={ref} style={{ position: "relative" }}>
          {width > 0 && diff.rows.map((row, n) => {
            const sa = row.a !== null ? A.steps[row.a] : null;
            const sb = row.b !== null ? B.steps[row.b] : null;
            if (n < fd) {
              return (
                <div key={n} className="lane-row" style={{ position: "relative" }}>
                  <svg style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} aria-hidden>
                    <line x1={C} x2={C} y1={0} y2="100%" stroke="var(--line-strong)" strokeWidth={2} />
                  </svg>
                  <div style={{ gridColumn: "1 / -1", display: "flex", justifyContent: "center", position: "relative" }}>
                    <div style={{ width: "min(560px, 70%)" }}><Card step={sa} run={A} op="same" side="a" /></div>
                  </div>
                </div>
              );
            }
            const splitting = n === fd;
            return (
              <div key={n}>
                {splitting && (
                  <div style={{ position: "relative", height: 64 }}>
                    <svg width={width} height={64} style={{ position: "absolute", inset: 0, overflow: "visible" }} aria-hidden>
                      <line x1={C} x2={C} y1={0} y2={14} stroke="var(--line-strong)" strokeWidth={2} />
                      <motion.path d={`M ${C} 14 C ${C} 40, ${L} 30, ${L} 64`} fill="none" stroke="var(--line-strong)" strokeWidth={2}
                        initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.7, ease: [0.3, 0, 0.2, 1] }} />
                      <motion.path d={`M ${C} 14 C ${C} 40, ${R} 30, ${R} 64`} fill="none" stroke="var(--orange)" strokeWidth={2}
                        initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 0.7, ease: [0.3, 0, 0.2, 1] }} />
                      <circle cx={C} cy={14} r={5} fill="var(--bg)" stroke="var(--orange)" strokeWidth={2} />
                    </svg>
                    <div className="split-label" style={{ position: "absolute", left: C + 14, top: 4 }}>diverges here</div>
                  </div>
                )}
                <motion.div className="lane-row" style={{ position: "relative" }}
                  initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.45 + (n - fd) * 0.05 }}>
                  <svg style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} aria-hidden>
                    <line x1={L} x2={L} y1={0} y2="100%" stroke="var(--line-strong)" strokeWidth={2} />
                    <line x1={R} x2={R} y1={0} y2="100%" stroke="var(--orange)" strokeOpacity={0.55} strokeWidth={2} />
                  </svg>
                  <div style={{ position: "relative" }}><Card step={sa} run={A} op={row.op} side="a" /></div>
                  <div />
                  <div style={{ position: "relative" }}><Card step={sb} run={B} op={row.op} side="b" /></div>
                </motion.div>
              </div>
            );
          })}
        </div>

        <div className="outputs">
          <div className={`bubble agent ${diff.a.incidents.length ? "bad" : ""}`}>{A.output ?? A.error}</div>
          <div />
          <div className={`bubble agent ${diff.b.incidents.length ? "bad" : ""}`}>{B.output ?? B.error}</div>
        </div>
      </div>
    </div>
  );
}
