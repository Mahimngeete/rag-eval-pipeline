import { useCallback, useMemo, useRef, useState } from "react";
import { ToastContext } from "./toastContext";

const TONE = {
  success: "border-success/40 bg-success/10",
  error: "border-danger/40 bg-danger/10",
  info: "border-border bg-surface",
};
const LABEL = { success: "Done", error: "Error", info: "Note" };
const DURATION = { success: 4000, info: 5000, error: 8000 };

/** Transient notifications for completed actions. Errors stay longer and can be dismissed.
 *  Announced to screen readers through a polite live region (assertive for errors). */
export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const nextId = useRef(1);

  const dismiss = useCallback((id) => setToasts((t) => t.filter((x) => x.id !== id)), []);
  const push = useCallback(
    (kind, message) => {
      const id = nextId.current++;
      const text = typeof message === "string" ? message : message?.message ?? String(message);
      const code = typeof message === "object" ? message?.code : undefined;
      setToasts((t) => [...t.slice(-3), { id, kind, text, code }]);
      setTimeout(() => dismiss(id), DURATION[kind]);
    },
    [dismiss],
  );
  const api = useMemo(
    () => ({ success: (m) => push("success", m), error: (m) => push("error", m), info: (m) => push("info", m) }),
    [push],
  );

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2">
        {toasts.map((t) => (
          <div
            key={t.id}
            role={t.kind === "error" ? "alert" : "status"}
            aria-live={t.kind === "error" ? "assertive" : "polite"}
            className={`pointer-events-auto rounded-md border px-3 py-2 text-sm shadow-lg ${TONE[t.kind]}`}
          >
            <div className="flex items-start justify-between gap-2">
              <p>
                <span className="font-medium">{LABEL[t.kind]}: </span>
                {t.text}
              </p>
              <button className="text-muted hover:text-fg" aria-label="Dismiss notification" onClick={() => dismiss(t.id)}>
                ×
              </button>
            </div>
            {t.code && <p className="mt-0.5 font-mono text-[11px] text-muted">{t.code}</p>}
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}
