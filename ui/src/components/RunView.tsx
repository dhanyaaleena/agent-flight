import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence } from "motion/react";
import { CircleCheck, Download, GitBranch, GitCompare, LoaderCircle, RotateCcw, Server, TriangleAlert } from "lucide-react";
import { api, isQueued, waitForJob, type Agent, type Job, type Run } from "../api";
import { ago, incidentLabel, inputTitle, inputWho, ms, shortId, usd } from "../format";
import { Menu, type ToastMsg } from "./bits";
import { Inspector } from "./Inspector";
import { ForkSheet } from "./Sheets";
import { Tape } from "./Tape";
import { Transcript } from "./Transcript";

const SPEEDS = [0.25, 0.5, 1, 2];

interface Props {
  id: string;
  agents: Agent[];
  onOpen: (id: string) => void;
  onCompare: (a: string, b: string) => void;
  onChanged: () => void;
  toast: (m: ToastMsg) => void;
}

interface Pending {
  what: string;
  job: Job;
}

export function RunView({ id, agents, onOpen, onCompare, onChanged, toast }: Props) {
  const [pending, setPending] = useState<Pending | null>(null);
  const waiting = useRef({ cancelled: false });
  const [run, setRun] = useState<Run | null>(null);
  const [t, setT] = useState(0);
  const [sel, setSel] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.5);
  const [forking, setForking] = useState(false);
  const raf = useRef(0);

  useEffect(() => {
    let live = true;
    setPlaying(false);
    api.run(id).then((r) => {
      if (!live) return;
      setRun(r);
      setT(r.duration_ms);
      setSel(r.incidents[0]?.step ?? (r.mode === "fork" && r.fork_at !== null ? r.fork_at : 0));
    });
    return () => {
      live = false;
    };
  }, [id]);

  // Playback: the playhead moves at `speed` × real time; the selection follows it.
  useEffect(() => {
    if (!playing || !run) return;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) * speed;
      last = now;
      setT((prev) => {
        const next = Math.min(run.duration_ms, prev + dt);
        if (next >= run.duration_ms) setPlaying(false);
        return next;
      });
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf.current);
  }, [playing, run, speed]);

  useEffect(() => {
    if (!run || !playing) return;
    const cur = [...run.steps].reverse().find((s) => s.started_ms <= t);
    if (cur && cur.index !== sel) setSel(cur.index);
  }, [t, run, playing, sel]);

  const select = useCallback((i: number) => {
    if (!run || !run.steps[i]) return;
    setPlaying(false);
    setSel(i);
    const s = run.steps[i];
    setT((prev) => (prev < s.started_ms + s.latency_ms ? s.started_ms + s.latency_ms : prev));
  }, [run]);

  const play = useCallback(() => {
    if (!run) return;
    if (playing) return setPlaying(false);
    if (t >= run.duration_ms - 1) {
      setT(0);
      setSel(0);
    }
    setPlaying(true);
  }, [run, playing, t]);

  useEffect(() => () => void (waiting.current.cancelled = true), []);

  /** Wait for a worker to finish a queued job; returns the new run, or null. */
  const follow = useCallback(async (what: string, job: Job): Promise<Run | null> => {
    waiting.current = { cancelled: false };
    setPending({ what, job });
    const done = await waitForJob(job.id, (j) => setPending({ what, job: j }), waiting.current);
    setPending(null);
    if (waiting.current.cancelled) return null;
    onChanged();
    if (done.status === "failed" || !done.result_run_id) {
      toast({ tone: "bad", text: <>The worker couldn't run this: {done.error?.split("\n")[0]}</> });
      return null;
    }
    return api.run(done.result_run_id);
  }, [onChanged, toast]);

  const replay = useCallback(async (against: "recorded" | "current") => {
    if (!run) return;
    const res = await api.replay(run.id, against);
    onChanged();
    const result = isQueued(res) ? await follow(against === "current" ? "Replay against the current prompt" : "Exact replay", res.job) : res.run;
    if (!result) return;
    if (against === "current") return onCompare(run.id, result.id);
    toast(!result.divergence
      ? { tone: "good", text: <>Replayed all {run.steps.length} steps from the tape. Every call matched: this run is reproducible.</> }
      : { tone: "bad", text: <>Diverged at step {result.divergence.step}: {result.divergence.reason}</> });
  }, [run, onChanged, onCompare, toast, follow]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (forking || (e.target as HTMLElement).closest("input, textarea, select")) return;
      if (e.key === " ") { e.preventDefault(); play(); }
      else if (e.key === "j" || e.key === "ArrowDown") { e.preventDefault(); select(sel + 1); }
      else if (e.key === "k" || e.key === "ArrowUp") { e.preventDefault(); select(sel - 1); }
      else if (e.key === "f") { e.preventDefault(); setForking(true); }
      else if (e.key === "r") { e.preventDefault(); replay("recorded"); }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [play, select, sel, forking, replay]);

  if (!run) return <div className="empty-state faint">Loading run {shortId(id)}…</div>;
  const step = run.steps[sel];
  const agent = agents.find((a) => a.name === run.agent);
  const statusTag = { ok: "good", flagged: "bad", error: "effect", diverged: "llm", running: "" }[run.status];

  return (
    <div className="view">
      <div className="runhead">
        <div style={{ minWidth: 0 }}>
          <div className="crumbs">
            <span className={`tag ${statusTag}`}>{run.status}</span>
            <span className="mono">{shortId(run.id)}</span>
            {agent?.external && (
              <span className={`tag ${agent.workers.length ? "good" : ""}`} title={agent.workers.join(", ") || "no worker running"}>
                <Server size={11} /> {run.agent} · {agent.workers.length ? `${agent.workers.length} worker${agent.workers.length > 1 ? "s" : ""}` : "no worker"}
              </span>
            )}
            {inputWho(run.input) && <span>{inputWho(run.input)}</span>}
            <span>{ago(run.started_at)}</span>
            <span className="mono">{run.config.model}</span>
            <span>{ms(run.duration_ms)} · {run.steps.length} steps · {usd(run.cost_usd)}</span>
            {run.label && <span className="tag">{run.label}</span>}
          </div>
          <h1>{inputTitle(run.input)}</h1>
        </div>
        <div className="actions">
          <Menu label="Replay" icon={<RotateCcw />}>
            {(close) => (
              <>
                <button onClick={() => { close(); replay("recorded"); }}>
                  Replay exactly <span>Re-run the agent's code against this tape. Proves the run reproduces. <kbd>R</kbd></span>
                </button>
                <button onClick={() => { close(); replay("current"); }}>
                  Replay against the current prompt <span>Uses the agent's saved prompt and model; goes live where they change the run.</span>
                </button>
              </>
            )}
          </Menu>
          <Menu label="Export" icon={<Download />}>
            {(close) => (
              <>
                <a href={api.exportUrl(run.id, "tape")} download onClick={close}>
                  Tape (JSON) <span>The full recording. <code>agentflight replay</code> runs it in CI.</span>
                </a>
                <a href={api.exportUrl(run.id, "evalgate")} download onClick={close}>
                  evalgate case <span>{run.mode === "fork" && !run.incidents.length ? "The original input, with this fork's outcome as expected." : "This run's input as a regression case."}</span>
                </a>
              </>
            )}
          </Menu>
          <button className="btn primary" onClick={() => setForking(true)} disabled={!step}>
            <GitBranch /> Fork <kbd>F</kbd>
          </button>
        </div>
      </div>

      {pending && (
        <div className="banner">
          <LoaderCircle className="spin" style={{ color: "var(--orange)" }} />
          <span className="grow">
            <b>{pending.what}</b>{" "}
            {pending.job.status === "running"
              ? <>is running on worker <span className="mono">{pending.job.worker}</span>…</>
              : pending.job.workers?.length
                ? <>is queued for {run.agent}'s worker…</>
                : <>is waiting for a worker. {run.agent} runs in its own app, so start a worker next to its code:{" "}
                    <code className="mono" style={{ color: "var(--text)" }}>agentflight worker &lt;your app module&gt;</code></>}
          </span>
          <button className="btn ghost" onClick={() => { waiting.current.cancelled = true; setPending(null); }}>Stop waiting</button>
        </div>
      )}
      {run.parent && (
        <div className="banner fork">
          <GitBranch />
          <span className="grow">
            {run.mode === "fork" ? `Forked from ${shortId(run.parent.id)} at step ${run.fork_at}` : `Replay of ${shortId(run.parent.id)}`}
            {run.override?.type === "config" && " with a new agent config"}
            {run.override?.type === "response" && ` with an edited result for step ${run.fork_at}`}
            {run.parent.incidents.length > 0 && <> · the original had {run.parent.incidents.map(incidentLabel).join(", ")}</>}
          </span>
          <button className="btn" onClick={() => onCompare(run.parent!.id, run.id)}><GitCompare /> Compare</button>
          <button className="btn ghost" onClick={() => onOpen(run.parent!.id)}>Open original</button>
        </div>
      )}
      {run.parent && !run.incidents.length && run.parent.incidents.length > 0 && run.status === "ok" && (
        <div className="banner good"><CircleCheck /><span className="grow">No incidents on this run.</span></div>
      )}
      {!!run.children?.length && (
        <div className="banner">
          <GitBranch style={{ color: "var(--orange)" }} />
          <span className="grow">{run.children.length} {run.children.length === 1 ? "fork or replay" : "forks and replays"} of this run</span>
          {run.children.slice(-3).map((c) => (
            <button key={c.id} className="btn" onClick={() => onCompare(run.id, c.id)}>
              <span className={`status-dot ${c.status}`} style={{ marginTop: 0 }} /> {c.label ?? `${c.mode} ${shortId(c.id)}`}
            </button>
          ))}
        </div>
      )}

      {run.incidents.length > 0 && (
        <div className="incidents">
          {run.incidents.map((i) => (
            <button key={i.code} className="incident" onClick={() => select(i.step)}>
              <TriangleAlert />
              <span><b>{i.title}</b> <span className="detail">· {i.detail}</span></span>
              <span className="mono faint">step {i.step}</span>
            </button>
          ))}
        </div>
      )}

      <Tape run={run} t={t} playing={playing} speed={speed} selected={sel} onSelect={select}
        onSeek={(v) => { setPlaying(false); setT(v); const cur = [...run.steps].reverse().find((s) => s.started_ms <= v); if (cur) setSel(cur.index); }}
        onPlay={play} onSpeed={() => setSpeed((s) => SPEEDS[(SPEEDS.indexOf(s) + 1) % SPEEDS.length])} />

      <div className="panes">
        <Transcript run={run} t={t} selected={sel} onSelect={select} />
        <Inspector run={run} step={step} onFork={() => setForking(true)} />
      </div>

      <AnimatePresence>
        {forking && step && (
          <ForkSheet run={run} step={step} agent={agent} onClose={() => setForking(false)}
            onDone={(f) => { setForking(false); onChanged(); onCompare(run.id, f.id); }}
            onQueued={async (job) => {
              setForking(false);
              const f = await follow(`Fork at step ${step.index}`, job);
              if (f) onCompare(run.id, f.id);
            }} />
        )}
      </AnimatePresence>
    </div>
  );
}
