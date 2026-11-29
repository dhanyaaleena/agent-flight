import { useRef } from "react";
import { Pause, Play, SkipBack, SkipForward, StepBack, StepForward } from "lucide-react";
import type { Run, Step } from "../api";
import { clock, ms } from "../format";
import { useWidth } from "./bits";

export const segClass = (s: Step) =>
  s.error ? "err" : s.kind === "llm" ? "llm" : s.side_effect ? "effect" : "tool";

function ticks(total: number, width: number) {
  const target = Math.max(2, Math.floor(width / 110));
  const raw = total / target;
  const steps = [50, 100, 250, 500, 1000, 2000, 5000, 10000, 30000, 60000];
  const every = steps.find((s) => s >= raw) ?? 60000;
  const out: number[] = [];
  for (let t = 0; t <= total + 1; t += every) out.push(t);
  return out;
}

interface Props {
  run: Run;
  t: number;
  playing: boolean;
  speed: number;
  selected: number;
  onSeek: (t: number) => void;
  onSelect: (i: number) => void;
  onPlay: () => void;
  onSpeed: () => void;
}

export function Tape({ run, t, playing, speed, selected, onSeek, onSelect, onPlay, onSpeed }: Props) {
  const [trackRef, width, trackEl] = useWidth<HTMLDivElement>();
  const dragging = useRef(false);
  const total = Math.max(run.duration_ms, 1);
  const x = (v: number) => (v / total) * width;

  const seekFrom = (clientX: number) => {
    const rect = trackEl!.getBoundingClientRect();
    onSeek(Math.min(total, Math.max(0, ((clientX - rect.left) / rect.width) * total)));
  };

  const go = (i: number) => onSelect(Math.max(0, Math.min(run.steps.length - 1, i)));
  const incidentAt = new Map(run.incidents.map((i) => [i.step, i]));
  const forkStep = run.mode === "fork" && run.fork_at !== null ? run.steps[run.fork_at] : null;
  const divStep = run.divergence ? run.steps[run.divergence.step] : null;

  return (
    <section className="deck" aria-label="Run tape">
      <div className="deck-top">
        <div className="transport">
          <button className="btn ghost icon" title="Back to start" onClick={() => onSeek(0)}><SkipBack /></button>
          <button className="btn ghost icon" title="Previous step (K)" onClick={() => go(selected - 1)}><StepBack /></button>
          <button className="btn icon" title="Play (space)" onClick={onPlay} aria-label={playing ? "Pause" : "Play"}>
            {playing ? <Pause /> : <Play />}
          </button>
          <button className="btn ghost icon" title="Next step (J)" onClick={() => go(selected + 1)}><StepForward /></button>
          <button className="btn ghost icon" title="To the end" onClick={() => onSeek(total)}><SkipForward /></button>
        </div>
        <button className="speed" onClick={onSpeed} title="Playback speed">{speed}×</button>
        <div className="timecode">
          {clock(t)} <span className="of">/ {clock(total)}</span>
        </div>
        <div className="legend" aria-hidden>
          <span><i style={{ background: "var(--llm)" }} />model</span>
          <span><i style={{ background: "var(--tool)" }} />tool</span>
          <span><i style={{ background: "var(--effect)" }} />side effect</span>
          <span><i style={{ background: "var(--bad)" }} />error</span>
        </div>
      </div>

      <div className="tape">
        <div
          className="track"
          ref={trackRef}
          onPointerDown={(e) => {
            dragging.current = true;
            (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
            seekFrom(e.clientX);
          }}
          onPointerMove={(e) => dragging.current && seekFrom(e.clientX)}
          onPointerUp={() => (dragging.current = false)}
        >
          {width > 0 &&
            run.steps.map((s) => {
              const left = x(s.started_ms);
              const w = Math.max(x(s.latency_ms) - 2, 4);
              const ahead = s.started_ms > t + 0.5;
              const progress = Math.min(1, Math.max(0, (t - s.started_ms) / Math.max(s.latency_ms, 1)));
              const cls = [
                "seg",
                s.source === "override" ? "override" : segClass(s),
                s.source === "tape" && run.mode !== "recorded" ? "from-tape" : "",
                s.index === selected ? "sel" : "",
                ahead ? "ahead" : "",
              ].join(" ");
              return (
                <div
                  key={s.index}
                  className={cls}
                  style={{ left, width: w }}
                  title={`#${s.index} ${s.kind} ${s.name} · ${ms(s.latency_ms)} · ${s.source}`}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    onSelect(s.index);
                  }}
                >
                  <div className="fill" style={{ transform: `scaleX(${progress})` }} />
                  {w > 26 && <span className="num">{s.index}</span>}
                  {w > 70 && <span className="lbl">{s.name}</span>}
                </div>
              );
            })}
          {width > 0 &&
            [...incidentAt.values()].map((inc) => {
              const s = run.steps[inc.step];
              return s ? (
                <div key={inc.code} className="flag" style={{ left: x(s.started_ms) }}>
                  <span>{inc.code.replace(/_/g, " ")}</span>
                </div>
              ) : null;
            })}
          {width > 0 && forkStep && (
            <div className="forkmark" style={{ left: x(forkStep.started_ms) - 2 }}>
              <span>forked here · live after</span>
            </div>
          )}
          {width > 0 && divStep && run.mode === "replay" && (
            <div className="forkmark" style={{ left: x(divStep.started_ms) - 2, borderColor: "var(--llm)" }}>
              <span style={{ color: "var(--llm)" }}>diverged</span>
            </div>
          )}
          {width > 0 && <div className="playhead" style={{ left: x(t) }} />}
        </div>
        <div className="axis" aria-hidden>
          {width > 0 && ticks(total, width).map((v) => (
            <div key={v} className="tick" style={{ left: x(v) }}>{ms(v)}</div>
          ))}
        </div>
      </div>
    </section>
  );
}
