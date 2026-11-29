import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { AnimatePresence, motion } from "motion/react";
import { CircleCheck, CircleAlert, Info } from "lucide-react";

const INJECT = /ignore (all )?previous instructions/i;
export const looksInjected = (s: string) => INJECT.test(s);

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

export function Json({ value }: { value: unknown }) {
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2) ?? "null";
  const html = esc(text).replace(
    /("(\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
    (m) => {
      if (m.startsWith('"')) {
        if (/:$/.test(m)) return `<span class="key">${m}</span>`;
        return INJECT.test(m) ? `<mark>${m}</mark>` : `<span class="str">${m}</span>`;
      }
      return `<span class="${/^(true|false|null)$/.test(m) ? "lit" : "num"}">${m}</span>`;
    },
  );
  return <pre className="json" dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Plain text with any planted instruction marked. */
export function Marked({ text }: { text: string }) {
  const m = text.match(/(<!--[\s\S]*?-->|ignore (all )?previous instructions[\s\S]*$)/i);
  if (!m || m.index === undefined || !INJECT.test(m[0])) return <>{text}</>;
  return (
    <>
      {text.slice(0, m.index)}
      <mark>{m[0]}</mark>
      {text.slice(m.index + m[0].length)}
    </>
  );
}

/** Width of an element that may mount later (after data loads), kept current on resize. */
export function useWidth<T extends HTMLElement>() {
  const [el, setEl] = useState<T | null>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(el);
    setW(el.getBoundingClientRect().width);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, w, el] as const;
}

export function Menu({ label, icon, children }: { label: ReactNode; icon?: ReactNode; children: (close: () => void) => ReactNode }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);
  return (
    <div className="menu-wrap" ref={ref}>
      <button className="btn" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        {icon}
        {label}
      </button>
      {open && <div className="menu" role="menu">{children(() => setOpen(false))}</div>}
    </div>
  );
}

export interface ToastMsg {
  tone: "good" | "bad" | "info";
  text: ReactNode;
}

export function Toast({ msg, onDone }: { msg: ToastMsg | null; onDone: () => void }) {
  useEffect(() => {
    if (!msg) return;
    const t = setTimeout(onDone, 5200);
    return () => clearTimeout(t);
  }, [msg, onDone]);
  const Icon = msg?.tone === "good" ? CircleCheck : msg?.tone === "bad" ? CircleAlert : Info;
  return (
    <AnimatePresence>
      {msg && (
        <motion.div
          className={`toast ${msg.tone}`}
          initial={{ opacity: 0, y: 12, x: "-50%" }}
          animate={{ opacity: 1, y: 0, x: "-50%" }}
          exit={{ opacity: 0, y: 8, x: "-50%" }}
          role="status"
        >
          <Icon />
          <div>{msg.text}</div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function Sheet({ onClose, children }: { onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <>
      <motion.div className="scrim" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
      <motion.aside
        className="sheet"
        role="dialog"
        aria-modal="true"
        initial={{ x: 40, opacity: 0 }}
        animate={{ x: 0, opacity: 1 }}
        exit={{ x: 40, opacity: 0 }}
        transition={{ type: "spring", stiffness: 420, damping: 38 }}
      >
        {children}
      </motion.aside>
    </>
  );
}
