import { Badge, ErrorState, Spinner } from "../ui/primitives";
import { useRunResult } from "../../hooks/useEvaluation";
import { formatPages } from "../../lib/format";
import { ANSWER_METRICS, OUTCOME, QUESTION_TYPES, VERDICT_STATUS, fmt, metricLabel } from "../../lib/metrics";

const STATUS_TONE = { grounded: "ok", insufficient_context: "warn", ungrounded: "error" };

function Verdict({ name, v }) {
  const st = VERDICT_STATUS[v.status] ?? { label: v.status, tone: "neutral" };
  const d = v.details ?? {};
  return (
    <div className="rounded-md border border-border p-2.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm font-medium">{ANSWER_METRICS[name]?.label ?? name}</p>
        <span className="flex items-center gap-2">
          <Badge tone={st.tone}>{st.label}</Badge>
          <span className="font-mono text-sm">{fmt(v.value)}</span>
        </span>
      </div>
      {v.explanation && <p className="mt-1 text-xs text-muted">{v.explanation}</p>}
      {v.error && (
        <p className="mt-1 text-xs text-danger">
          {v.error.code}: {v.error.message}
        </p>
      )}
      {d.claims && (
        <ul className="mt-1 space-y-0.5 text-xs">
          {d.claims.map((c, i) => (
            <li key={i}>
              <Badge tone={c.supported ? "ok" : "error"}>{c.supported ? "supported" : "unsupported"}</Badge> {c.claim}
              {c.reason && <span className="text-muted"> — {c.reason}</span>}
            </li>
          ))}
        </ul>
      )}
      {d.statements && (
        <ul className="mt-1 space-y-0.5 text-xs">
          {d.statements.map((s, i) => (
            <li key={i}>
              <Badge tone={s.attributed ? "ok" : "warn"}>{s.attributed ? "in context" : "missing"}</Badge> {s.statement}
            </li>
          ))}
        </ul>
      )}
      {(d.tp || d.fp || d.fn) && (
        <div className="mt-1 grid gap-1 text-xs sm:grid-cols-3">
          {[
            ["Matches reference", d.tp, "ok"],
            ["Not in / contradicts reference", d.fp, "error"],
            ["Missing from answer", d.fn, "warn"],
          ].map(([t, items, tone]) => (
            <div key={t}>
              <Badge tone={tone}>
                {t} ({items?.length ?? 0})
              </Badge>
              <ul className="mt-0.5 list-disc pl-4">
                {(items ?? []).map((x, i) => (
                  <li key={i}>{x}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      )}
      {d.items && (
        <ul className="mt-1 space-y-0.5 text-xs">
          {d.items.map((it) => (
            <li key={it.id}>
              <Badge tone={it.supported ? "ok" : "error"}>item {it.id}</Badge> {it.reason}
            </li>
          ))}
          {d.invalid_citations > 0 && <li className="text-danger">{d.invalid_citations} citation(s) to non-existent sources</li>}
        </ul>
      )}
      {d.useful && <p className="mt-1 font-mono text-xs">useful by rank: {d.useful.map((u) => (u ? "✓" : "✗")).join(" ")}</p>}
      {v.raw && (
        <details className="mt-1 text-xs">
          <summary className="cursor-pointer text-muted">Raw judge output</summary>
          <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded bg-surface-2 p-2 font-mono">{v.raw}</pre>
        </details>
      )}
    </div>
  );
}

/** Everything recorded for one question in one run: evidence, answer, judge reasoning. */
export default function QuestionDetail({ runId, resultId, onClose }) {
  const { data: r, error, isLoading } = useRunResult(runId, resultId);
  if (isLoading) return <Spinner />;
  if (error) return <ErrorState error={error} />;
  const q = r.question;
  const rm = r.retrieval_metrics;
  const outcome = r.refusal && OUTCOME[r.refusal.outcome];
  return (
    <section aria-label="Question detail" className="space-y-4 text-sm">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-xs text-muted">
            {QUESTION_TYPES[q.question_type]} · {q.difficulty ?? "difficulty not set"}
            {q.external_id && ` · ${q.external_id}`}
          </p>
          <h3 className="text-base font-semibold">{q.question}</h3>
          {r.rewritten_query && r.rewritten_query !== q.question && (
            <p className="text-xs text-muted">Searched as: “{r.rewritten_query}”</p>
          )}
        </div>
        {onClose && (
          <button className="text-xs text-muted hover:text-fg" onClick={onClose}>
            Close ✕
          </button>
        )}
      </div>

      {r.execution_status !== "ok" && <ErrorState error={{ message: r.error, code: "question_failed" }} />}

      {r.failure_tags.length > 0 && (
        <p className="flex flex-wrap gap-1">
          {r.failure_tags.map((t) => (
            <Badge key={t} tone="error">
              {t.replaceAll("_", " ")}
            </Badge>
          ))}
        </p>
      )}

      {r.answer_status && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div className="rounded-md border border-border p-3">
            <p className="mb-1 flex items-center gap-2 text-xs font-medium text-muted">
              Generated answer <Badge tone={STATUS_TONE[r.answer_status] ?? "neutral"}>{r.answer_status.replaceAll("_", " ")}</Badge>
              {outcome && <Badge tone={outcome.tone}>{outcome.label}</Badge>}
            </p>
            <p className="whitespace-pre-wrap">{r.generated_answer}</p>
            {r.citations?.invalid?.length > 0 && (
              <p className="mt-1 text-xs text-danger">Removed invalid citation(s): {r.citations.invalid.map((n) => `[${n}]`).join(" ")}</p>
            )}
          </div>
          <div className="rounded-md border border-border p-3">
            <p className="mb-1 text-xs font-medium text-muted">Expected answer (human reference)</p>
            <p className="whitespace-pre-wrap">{r.reference_answer ?? <span className="text-muted">— none —</span>}</p>
          </div>
        </div>
      )}

      <div>
        <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">
          Retrieval ·{" "}
          {rm.ground_truth ? `${rm.ground_truth}-level ground truth · ${rm.relevant_in_corpus} relevant chunk(s) in corpus` : `not scored: ${rm.reason}`}
        </p>
        {rm.warnings?.map((w) => (
          <p key={w} className="text-xs text-warning">
            {w}
          </p>
        ))}
        {rm.values && Object.keys(rm.values).length > 0 && (
          <p className="mb-2 flex flex-wrap gap-x-3 font-mono text-xs">
            {Object.entries(rm.values).map(([k, v]) => (
              <span key={k}>
                <span className="text-muted">{metricLabel(`retrieval.${k}`)}</span> {fmt(v)}
              </span>
            ))}
          </p>
        )}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-[11px] uppercase text-muted">
              <tr>
                <th className="px-2 py-1">Rank</th>
                <th className="px-2 py-1">Chunk</th>
                <th className="px-2 py-1">Grade</th>
                <th className="px-2 py-1">Dense</th>
                <th className="px-2 py-1">BM25</th>
                <th className="px-2 py-1">Rerank</th>
                <th className="px-2 py-1">In context</th>
              </tr>
            </thead>
            <tbody>
              {r.retrieved_chunks.map((c) => (
                <tr key={c.chunk_id} className="border-t border-border align-top">
                  <td className="px-2 py-1 font-mono">#{c.rank}</td>
                  <td className="max-w-md px-2 py-1">
                    <p className="font-medium">
                      {c.filename} · {formatPages(c.pages)}
                    </p>
                    <p className="line-clamp-3 text-muted">{c.text}</p>
                  </td>
                  <td className="px-2 py-1">
                    {c.grade > 0 ? <Badge tone="ok">relevant · {c.grade}</Badge> : <span className="text-muted">0</span>}
                  </td>
                  <td className="px-2 py-1 font-mono">{fmt(c.dense_similarity)}</td>
                  <td className="px-2 py-1 font-mono">{fmt(c.bm25_score, 2)}</td>
                  <td className="px-2 py-1 font-mono">{fmt(c.rerank_score, 2)}</td>
                  <td className="px-2 py-1 font-mono">{c.source_n ? `[${c.source_n}]` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {Object.keys(r.answer_metrics).length > 0 && (
        <div>
          <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">
            Judge verdicts {r.judge_output?.judge && `· ${r.judge_output.judge} · ${r.judge_output.prompt_version}`}
          </p>
          <div className="grid grid-cols-1 gap-2 lg:grid-cols-2">
            {Object.entries(r.answer_metrics).map(([m, v]) => (
              <Verdict key={m} name={m} v={v} />
            ))}
          </div>
        </div>
      )}

      <p className="font-mono text-xs text-muted">
        latency{" "}
        {Object.entries(r.latency)
          .map(([k, v]) => `${k} ${Math.round(v)} ms`)
          .join(" · ")}
        {r.token_usage.input_tokens != null && ` · tokens in ${r.token_usage.input_tokens} / out ${r.token_usage.output_tokens}`}
        {r.est_cost_usd != null && ` · est. $${r.est_cost_usd.toFixed(5)}`}
      </p>
    </section>
  );
}
