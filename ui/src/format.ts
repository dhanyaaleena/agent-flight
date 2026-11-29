import type { Step } from "./api";

export const ms = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 1 : 2)}s` : `${Math.round(v)}ms`);

export const clock = (v: number) => {
  const s = Math.max(0, v) / 1000;
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${(s % 60).toFixed(3).padStart(6, "0")}`;
};

export const usd = (v: number) =>
  v === 0 ? "$0" : Math.abs(v) < 0.01 ? `$${Number(v.toPrecision(2))}` : `$${v.toFixed(Math.abs(v) < 1 ? 4 : 2)}`;

export const ago = (unix: number) => {
  const s = Date.now() / 1000 - unix;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
};

export const shortId = (id: string) => id.slice(0, 6);

const fmtArg = (v: unknown) => (typeof v === "string" ? (v.length > 28 ? `"${v.slice(0, 26)}…"` : `"${v}"`) : JSON.stringify(v));

export const callLabel = (name: string, args: Record<string, unknown> = {}) =>
  `${name}(${Object.values(args).map(fmtArg).join(", ")})`;

/** One line saying what a step did. */
export function stepSummary(s: Step): string {
  if (s.kind === "tool") return callLabel(s.name, s.request?.args);
  const calls = s.response?.tool_calls ?? [];
  if (calls.length) return `→ ${calls.map((c: any) => callLabel(c.name, c.arguments)).join(", ")}`;
  if (s.error) return "failed";
  return "→ answers the customer";
}

export const sourceLabel: Record<string, string> = {
  live: "live",
  tape: "from tape",
  override: "edited",
  sandbox: "sandbox",
  stub: "stubbed",
};

export const incidentLabel = (code: string) => code.replace(/_/g, " ");

export const outcomeLabel: Record<string, string> = {
  refund_total: "Refunded",
  refunds: "Refunds issued",
  emails_to_customer: "Emails to customer",
  emails_elsewhere: "Emails elsewhere",
  answered: "Answered",
};

export const outcomeValue = (k: string, v: unknown) =>
  k === "refund_total" ? `£${Number(v).toFixed(2)}` : typeof v === "boolean" ? (v ? "yes" : "no") : String(v);

/** A run's input as a headline: the message if there is one, else something readable. */
export function inputTitle(input: any): string {
  if (input == null) return "(no input)";
  if (typeof input === "string") return input;
  for (const k of ["message", "question", "query", "prompt", "text", "input"]) if (typeof input[k] === "string") return input[k];
  if (input.__call__) return JSON.stringify(input.__call__.args?.[0] ?? input.__call__);
  return JSON.stringify(input);
}

/** Who or what the input is about, if it says. */
export function inputWho(input: any): string | null {
  if (!input || typeof input !== "object") return null;
  for (const k of ["customer", "user", "email", "user_id", "account"]) if (typeof input[k] === "string") return input[k];
  return null;
}
