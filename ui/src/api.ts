export type Kind = "llm" | "tool";
export type Source = "live" | "tape" | "override" | "sandbox" | "stub";
export type Status = "ok" | "flagged" | "error" | "diverged" | "running";

export interface Step {
  index: number;
  kind: Kind;
  name: string;
  request: any;
  response: any;
  error: string | null;
  started_ms: number;
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  side_effect: boolean;
  source: Source;
  signature: string;
}

export interface Incident {
  code: string;
  step: number;
  severity: "high" | "critical";
  title: string;
  detail: string;
}

export type RunInput = any; // whatever the agent was called with

export interface Summary {
  id: string;
  agent: string;
  input: RunInput;
  status: Status;
  mode: "recorded" | "replay" | "fork";
  parent_id: string | null;
  fork_at: number | null;
  started_at: number;
  duration_ms: number;
  steps: number;
  cost_usd: number;
  tokens: number;
  incidents: string[];
  label: string | null;
}

export interface Override {
  type: "response" | "config";
  value?: any;
  config?: { system_prompt?: string; model?: string };
}

export interface Run extends Omit<Summary, "steps" | "incidents"> {
  config: { model: string; system_prompt: string };
  output: string | null;
  error: string | null;
  steps: Step[];
  incidents: Incident[];
  outcome: Record<string, number | boolean>;
  override: Override | null;
  divergence: { step: number; reason: string; fields?: string[] } | null;
  parent?: Summary | null;
  children?: Summary[];
}

export interface DiffSide {
  id: string;
  status: Status;
  steps: number;
  cost_usd: number;
  tokens: number;
  duration_ms: number;
  incidents: string[];
  outcome: Record<string, number | boolean>;
  output: string | null;
}

export interface Diff {
  a: DiffSide;
  b: DiffSide;
  rows: { op: "same" | "changed" | "only_a" | "only_b"; a: number | null; b: number | null }[];
  first_divergence: number | null;
  identical: boolean;
  outcome_changes: Record<string, [any, any]>;
  incidents_fixed: string[];
  incidents_new: string[];
  delta: { cost_usd: number; tokens: number; duration_ms: number; steps: number };
}

export interface Agent {
  name: string;
  title: string;
  description: string;
  external: boolean; // connected with the SDK; replays and forks go to its workers
  workers: string[]; // workers seen in the last 15s
  models: string[];
  tools: { name: string; description: string; side_effect: boolean }[];
  config: { model: string; system_prompt: string };
  default_config: { model: string; system_prompt: string };
  examples: RunInput[];
}

export interface Stats {
  runs: number;
  runs_24h: number;
  flagged: number;
  errors: number;
  p50_ms: number;
  p95_ms: number;
  cost_usd: number;
  incidents: string[];
}

export interface Job {
  id: string;
  kind: "replay" | "fork";
  agent: string;
  run_id: string;
  status: "queued" | "running" | "done" | "failed";
  worker: string | null;
  result_run_id: string | null;
  error: string | null;
  workers: string[];
  matched?: boolean | null;
}

export type Queued = { job: Job; workers: string[] };
export type ReplayResult = { run: Run; matched: boolean; steps_matched: number } | Queued;
export type ForkResult = { run: Run } | Queued;
export const isQueued = (r: object): r is Queued => "job" in r;

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

const post = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

export const api = {
  runs: () => call<Summary[]>("/runs"),
  run: (id: string) => call<Run>(`/runs/${id}`),
  stats: () => call<Stats>("/stats"),
  agents: () => call<Agent[]>("/agents"),
  diff: (a: string, b: string) => call<Diff>(`/diff?a=${a}&b=${b}`),
  replay: (id: string, against: "recorded" | "current") => call<ReplayResult>(`/runs/${id}/replay`, post({ against })),
  fork: (id: string, at: number, override: Override, label?: string) =>
    call<ForkResult>(`/runs/${id}/fork`, post({ at, override, label })),
  job: (id: string) => call<Job>(`/jobs/${id}`),
  startRun: (agent: string, input: RunInput) => call<Run>(`/agents/${agent}/runs`, post({ input })),
  setConfig: (agent: string, config: Partial<Agent["config"]>) =>
    call<Agent["config"]>(`/agents/${agent}/config`, { method: "PUT", body: JSON.stringify(config) }),
  exportUrl: (id: string, format: "tape" | "evalgate") => `/api/runs/${id}/export?format=${format}`,
};

/** Poll a worker job until it finishes. `onUpdate` sees each state (queued, running...). */
export async function waitForJob(id: string, onUpdate: (j: Job) => void, signal?: { cancelled: boolean }): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onUpdate(j);
    if (j.status === "done" || j.status === "failed" || signal?.cancelled) return j;
    await new Promise((r) => setTimeout(r, 700));
  }
}
