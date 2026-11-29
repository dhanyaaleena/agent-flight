import { useEffect, useState } from "react";
import { GitBranch } from "lucide-react";
import type { Run, Step } from "../api";
import { ms, sourceLabel, usd } from "../format";
import { Json, Marked, looksInjected } from "./bits";

type TabName = "request" | "response" | "raw";

function parse(s: string) {
  try {
    return JSON.parse(s);
  } catch {
    return s;
  }
}

function Conversation({ step }: { step: Step }) {
  const req = step.request;
  return (
    <>
      <div className="note" style={{ marginBottom: 6 }}>System prompt</div>
      <div className="sysprompt">{req.system || <span className="faint">none</span>}</div>
      <div className="msg-list">
        {req.messages.map((m: any, n: number) => {
          const body = m.role === "tool" ? JSON.stringify(parse(m.content), null, 2) : m.content;
          const injected = typeof body === "string" && looksInjected(body);
          return (
            <div key={n} className={`msg-item ${injected ? "inject" : ""}`}>
              <div className="role">
                {m.role}
                {m.name && <span>{m.name}</span>}
                {injected && <span style={{ color: "var(--bad)" }}>contains instructions</span>}
              </div>
              {m.tool_calls?.length ? (
                <div className="body mono">
                  {m.tool_calls.map((c: any) => `${c.name}(${JSON.stringify(c.arguments)})`).join("\n")}
                </div>
              ) : (
                <div className={`body ${m.role === "tool" ? "mono" : ""}`}>
                  <Marked text={body ?? ""} />
                </div>
              )}
            </div>
          );
        })}
      </div>
      <div className="note" style={{ marginTop: 12 }}>Tools offered: <code>{req.tools.join(", ")}</code></div>
    </>
  );
}

export function Inspector({ run, step, onFork }: { run: Run; step: Step | undefined; onFork: () => void }) {
  const [tab, setTab] = useState<TabName>("response");
  useEffect(() => setTab((t) => (t === "raw" ? t : "response")), [step?.index]);
  if (!step) return <aside className="inspector"><div className="insp-body faint">No steps recorded.</div></aside>;

  const incidents = run.incidents.filter((i) => i.step === step.index);
  return (
    <aside className="inspector" aria-label="Step inspector">
      <div className="insp-head">
        <h3>
          <span className="faint">#{step.index}</span> {step.name}
          <span className={`tag ${step.kind === "llm" ? "llm" : step.side_effect ? "effect" : "tool"}`}>
            {step.kind === "llm" ? "model" : step.side_effect ? "side effect" : "tool"}
          </span>
          <span className={`tag ${step.source === "override" ? "orange" : ""}`}>{sourceLabel[step.source]}</span>
          {incidents.map((i) => <span key={i.code} className="tag bad">{i.code.replace(/_/g, " ")}</span>)}
        </h3>
        <div className="insp-metrics">
          <div><b>{ms(step.latency_ms)}</b><span>latency</span></div>
          <div><b>+{ms(step.started_ms)}</b><span>started</span></div>
          {step.kind === "llm" && <div><b>{step.tokens_in} / {step.tokens_out}</b><span>tokens in / out</span></div>}
          {step.kind === "llm" && <div><b>{usd(step.cost_usd)}</b><span>cost</span></div>}
          <div><b>{step.signature.slice(0, 8)}</b><span>signature</span></div>
        </div>
      </div>
      <div className="tabs" role="tablist">
        {(["request", "response", "raw"] as TabName[]).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} className={`tab ${tab === t ? "on" : ""}`} onClick={() => setTab(t)}>
            {t === "request" ? (step.kind === "llm" ? "Prompt" : "Arguments") : t === "response" ? (step.kind === "llm" ? "Decision" : "Result") : "Raw"}
          </button>
        ))}
      </div>
      <div className="insp-body">
        {tab === "request" && (step.kind === "llm" ? <Conversation step={step} /> : <Json value={step.request.args} />)}
        {tab === "response" &&
          (step.error ? (
            <div style={{ color: "var(--bad)", fontFamily: "var(--mono)", fontSize: 12.5 }}>{step.error}</div>
          ) : step.kind === "llm" && !step.response?.tool_calls?.length ? (
            <div style={{ fontSize: 13.5 }}>{step.response?.content}</div>
          ) : (
            <Json value={step.kind === "llm" ? step.response.tool_calls : step.response} />
          ))}
        {tab === "raw" && <Json value={step} />}
        {incidents.map((i) => (
          <div key={i.code} className="banner" style={{ margin: "14px 0 0", borderColor: "rgba(255,77,106,.35)", background: "var(--bad-soft)" }}>
            <div><b>{i.title}.</b> <span className="muted">{i.detail}</span></div>
          </div>
        ))}
      </div>
      <div className="insp-foot">
        <button className="btn primary" onClick={onFork}>
          <GitBranch /> Fork from step {step.index} <kbd>F</kbd>
        </button>
        <span className="hint">
          {step.index === 0 ? "Changes the first step and runs everything after it live." : `Steps 0–${step.index - 1} come off the tape. This one changes. The rest run live.`}
        </span>
      </div>
    </aside>
  );
}
