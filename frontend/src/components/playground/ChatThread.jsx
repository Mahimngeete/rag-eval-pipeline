import { Badge } from "../ui/primitives";
import { formatNumber } from "../../lib/format";

export const ANSWER_STATUS = {
  grounded: { label: "Grounded · cited", tone: "ok" },
  insufficient_context: { label: "Insufficient context", tone: "warn" },
  ungrounded: { label: "Withheld · no valid citation", tone: "error" },
};

/** Answer text with [n] markers rendered as buttons that open source n. */
export function AnswerText({ text, onCite, citedNumbers }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="whitespace-pre-wrap text-sm leading-relaxed">
      {parts.map((part, i) => {
        const m = part.match(/^\[(\d+)\]$/);
        if (!m) return <span key={i}>{part}</span>;
        const n = Number(m[1]);
        const valid = citedNumbers.has(n);
        return (
          <button
            key={i}
            type="button"
            onClick={() => valid && onCite(n)}
            aria-label={`Source ${n}`}
            className={`mx-0.5 rounded px-1 align-baseline font-mono text-xs font-semibold ${
              valid ? "bg-accent/15 text-accent hover:bg-accent/25" : "bg-danger/15 text-danger"
            }`}
          >
            [{n}]
          </button>
        );
      })}
    </p>
  );
}

function usageText(u) {
  if (!u || (u.input_tokens == null && u.output_tokens == null)) return "tokens not reported";
  return `${formatNumber(u.input_tokens)} in · ${formatNumber(u.output_tokens)} out tokens`;
}

export function MetricsStrip({ trace }) {
  const t = trace.timings_ms ?? {};
  const items = [
    ["Retrieval", t.retrieval],
    ["Generation", t.generation],
    ["Total", t.total],
  ].filter(([, v]) => v != null);
  return (
    <p className="mt-2 flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-muted">
      {items.map(([k, v]) => (
        <span key={k}>
          {k} {formatNumber(v, 0)} ms
        </span>
      ))}
      <span>{usageText(trace.usage)}</span>
      {trace.generation?.model && (
        <span>
          {trace.generation.provider}/{trace.generation.model}
        </span>
      )}
    </p>
  );
}

function AssistantBubble({ msg, selected, onSelect, onCite }) {
  const trace = msg.trace;
  const meta = ANSWER_STATUS[msg.status] ?? { label: msg.status, tone: "neutral" };
  const cited = new Set((trace.citations?.valid ?? []).map((c) => c.n));
  const invalid = trace.citations?.invalid ?? [];
  return (
    <div
      className={`rounded-lg border p-3 ${selected ? "border-accent bg-accent/5" : "border-border bg-surface"}`}
      onClick={onSelect}
      role="article"
      aria-label="Assistant answer"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <Badge tone={meta.tone}>{meta.label}</Badge>
        <button type="button" onClick={onSelect} className="text-xs text-muted hover:text-fg">
          {selected ? "Inspecting" : "Inspect pipeline"}
        </button>
      </div>
      <AnswerText text={msg.content} citedNumbers={cited} onCite={(n) => onCite(msg.id, n)} />
      {trace.citations?.valid?.length > 0 && (
        <ol className="mt-3 space-y-1 border-t border-border pt-2 text-xs" aria-label="Citations">
          {trace.citations.valid.map((c) => (
            <li key={c.n}>
              <button type="button" onClick={() => onCite(msg.id, c.n)} className="text-left hover:text-accent">
                <span className="font-mono font-semibold">[{c.n}]</span> {c.filename}
                {c.page_label ? `, ${c.page_label}` : " (no page numbers)"}
              </button>
            </li>
          ))}
        </ol>
      )}
      {invalid.length > 0 && (
        <p className="mt-2 text-xs text-danger">
          Removed citation{invalid.length > 1 ? "s" : ""} {invalid.map((n) => `[${n}]`).join(" ")}: no such retrieved source.
        </p>
      )}
      {trace.context?.suspicious_sources?.length > 0 && (
        <p className="mt-2 text-xs text-warning">
          Source {trace.context.suspicious_sources.map((n) => `[${n}]`).join(" ")} contains instruction-like text; it was treated as data.
        </p>
      )}
      <MetricsStrip trace={trace} />
    </div>
  );
}

export default function ChatThread({ messages, selectedId, onSelect, onCite }) {
  return (
    <ol className="space-y-4" aria-label="Conversation">
      {messages.map((m) =>
        m.role === "user" ? (
          <li key={m.id} className="ml-8 rounded-lg bg-surface-2 px-3 py-2 text-sm">
            <p className="whitespace-pre-wrap">{m.content}</p>
            {m.rewritten_query && m.rewritten_query !== m.content && (
              <p className="mt-1 text-xs text-muted">
                Searched as: <span className="italic">“{m.rewritten_query}”</span>
              </p>
            )}
          </li>
        ) : (
          <li key={m.id}>
            <AssistantBubble msg={m} selected={m.id === selectedId} onSelect={() => onSelect(m.id)} onCite={onCite} />
          </li>
        ),
      )}
    </ol>
  );
}
