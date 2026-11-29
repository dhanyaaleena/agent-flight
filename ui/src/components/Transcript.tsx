import { useEffect, useRef } from "react";
import { Bot, TriangleAlert, Wrench } from "lucide-react";
import type { Run } from "../api";
import { inputTitle, inputWho, ms, sourceLabel, stepSummary } from "../format";
import { Marked } from "./bits";

function resultLine(r: unknown): string {
  if (r == null) return "";
  const s = JSON.stringify(r);
  return s.length > 140 ? s.slice(0, 138) + "…" : s;
}

export function Transcript({ run, t, selected, onSelect }: { run: Run; t: number; selected: number; onSelect: (i: number) => void }) {
  const selRef = useRef<HTMLButtonElement>(null);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) return void (first.current = false); // don't scroll the page on load
    selRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [selected]);
  const byStep = new Map<number, typeof run.incidents>();
  run.incidents.forEach((i) => byStep.set(i.step, [...(byStep.get(i.step) ?? []), i]));
  const done = t >= run.duration_ms - 0.5;

  return (
    <div>
      <h2 className="pane-title">Transcript</h2>
      <div className="transcript">
        <div className="bubble user">
          <div className="who">{inputWho(run.input) ?? "input"}</div>
          {inputTitle(run.input)}
        </div>
        {run.steps.map((s) => {
          const ahead = s.started_ms > t + 0.5;
          const inc = byStep.get(s.index);
          const showSource = run.mode !== "recorded" || s.source !== "live";
          return (
            <button
              key={s.index}
              ref={s.index === selected ? selRef : undefined}
              className={`tline ${s.index === selected ? "sel" : ""} ${ahead ? "ahead" : ""}`}
              onClick={() => onSelect(s.index)}
            >
              <span className="ix">#{s.index}</span>
              <span style={{ minWidth: 0 }}>
                <span className="what">
                  <span className="k">
                    {s.kind === "llm" ? (
                      <><Bot size={11} style={{ verticalAlign: -1 }} /> {s.name} decides</>
                    ) : (
                      <><Wrench size={11} style={{ verticalAlign: -1 }} /> {s.side_effect ? "side-effect tool" : "tool"}</>
                    )}
                  </span>
                  {stepSummary(s)}
                </span>
                {s.kind === "tool" && (s.error ? (
                  <div className="res err">{s.error}</div>
                ) : (
                  <div className="res"><Marked text={resultLine(s.response)} /></div>
                ))}
                {inc?.map((i) => (
                  <div className="inc" key={i.code}><TriangleAlert /> {i.title}</div>
                ))}
              </span>
              <span className="side">
                {showSource && <span className={`tag ${s.source === "override" ? "orange" : ""}`}>{sourceLabel[s.source]}</span>}
                {ms(s.latency_ms)}
              </span>
            </button>
          );
        })}
        {(run.output || run.error) && (
          <div
            className={`bubble agent ${run.status === "flagged" || run.status === "error" ? "bad" : ""}`}
            style={{ opacity: done ? 1 : 0.28, transition: "opacity .2s" }}
          >
            {run.output ?? run.error}
          </div>
        )}
        {run.status === "diverged" && (
          <div className="bubble agent" style={{ background: "var(--raised)", borderColor: "var(--line-strong)" }}>
            Replay stopped: {run.divergence?.reason}
          </div>
        )}
      </div>
    </div>
  );
}
