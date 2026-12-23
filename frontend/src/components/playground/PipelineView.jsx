import { Badge } from "../ui/primitives";
import { formatNumber } from "../../lib/format";
import { METHOD_LABEL } from "./config";

const ms = (v) => (v == null ? "—" : `${formatNumber(v, v < 10 ? 2 : 0)} ms`);
const tokens = (u) =>
  !u || (u.input_tokens == null && u.output_tokens == null)
    ? "not reported by provider"
    : `${formatNumber(u.input_tokens)} in / ${formatNumber(u.output_tokens)} out`;

function Stage({ n, title, state = "done", time, children }) {
  const tone = { done: "bg-accent text-white", skipped: "bg-surface-2 text-muted", warn: "bg-warning text-white", error: "bg-danger text-white" }[state];
  return (
    <li className="relative pb-5 pl-9 last:pb-0">
      <span className="absolute left-[11px] top-6 bottom-0 w-px bg-border" aria-hidden />
      <span className={`absolute left-0 top-0 flex h-6 w-6 items-center justify-center rounded-full text-[11px] font-semibold ${tone}`}>{n}</span>
      <div className="flex items-baseline justify-between gap-2">
        <h4 className={`text-sm font-medium ${state === "skipped" ? "text-muted" : ""}`}>{title}</h4>
        {time != null && <span className="font-mono text-xs text-muted">{ms(time)}</span>}
      </div>
      <div className="mt-1 space-y-1 text-xs text-muted">{children}</div>
    </li>
  );
}

const Kv = ({ k, children }) => (
  <p>
    <span className="text-muted">{k}: </span>
    <span className="text-fg">{children}</span>
  </p>
);

/** Single measure, one hue; each bar carries its value label (no legend needed). */
function LatencyBreakdown({ trace }) {
  const r = trace.retrieval?.timings_ms ?? {};
  const t = trace.timings_ms ?? {};
  const rows = [
    ["Query rewriting", t.rewrite],
    ["Query embedding", r.query_embedding],
    ["Dense search", r.dense_search],
    ["BM25 (index + search)", r.bm25_index != null || r.bm25_search != null ? (r.bm25_index ?? 0) + (r.bm25_search ?? 0) : null],
    ["Fusion", r.fusion],
    ["Reranker load", r.reranker_load],
    ["Reranking", r.rerank],
    ["Context", t.context],
    ["Generation", t.generation],
  ].filter(([, v]) => v != null);
  const max = Math.max(1, ...rows.map(([, v]) => v));
  return (
    <figure aria-label="Latency by stage">
      <figcaption className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">
        Latency by stage {t.total != null && <span className="font-normal normal-case">· total {ms(t.total)}</span>}
      </figcaption>
      <table className="w-full text-xs">
        <tbody>
          {rows.map(([label, v]) => (
            <tr key={label}>
              <td className="w-36 py-0.5 pr-2 text-muted">{label}</td>
              <td className="py-0.5">
                <div className="flex items-center gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="h-2 rounded-r" style={{ width: `${Math.max(1, (v / max) * 100)}%`, background: "var(--color-series-1)" }} />
                  </div>
                  <span className="w-24 shrink-0 whitespace-nowrap text-right font-mono text-fg">{ms(v)}</span>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

export default function PipelineView({ trace }) {
  const rw = trace.rewrite ?? {};
  const ret = trace.retrieval;
  const st = ret?.stages ?? {};
  const cfg = ret?.config ?? {};
  const ctx = trace.context;
  const gen = trace.generation;
  const cit = trace.citations;
  const rerank = st.rerank ?? {};
  const rerankOn = rerank.enabled !== false && rerank.model;

  return (
    <div className="space-y-6">
      <ol aria-label="Pipeline stages">
        <Stage n={1} title="User question">
          <p className="text-sm text-fg">“{trace.original_question}”</p>
        </Stage>

        <Stage n={2} title="Query rewriting" state={rw.applied ? (rw.fallback_to_original ? "warn" : "done") : "skipped"} time={rw.applied ? rw.latency_ms : null}>
          {!rw.applied && <p>Not applied ({rw.reason}).</p>}
          {rw.applied && (
            <>
              <Kv k="Original">“{trace.original_question}”</Kv>
              <Kv k="Search query">“{trace.retrieval_query}”</Kv>
              <p>{rw.changed ? "Rewritten using the conversation history." : "Already standalone - unchanged."}</p>
              {rw.fallback_to_original && <p className="text-warning">Rewrite failed ({rw.error}); the original question was used.</p>}
              <Kv k="Tokens">{tokens(rw.usage)}</Kv>
            </>
          )}
        </Stage>

        <Stage n={3} title={`Retrieval · ${METHOD_LABEL[cfg.method] ?? cfg.method}`} time={ret ? (ret.timings_ms.total - (ret.timings_ms.rerank ?? 0) - (ret.timings_ms.reranker_load ?? 0)) : null}>
          <Kv k="Index">
            {ret.index.embedding_provider}/{ret.index.embedding_model} · {ret.index.distance_metric} · {ret.index.documents_searched.length} document(s)
          </Kv>
          {st.dense && (
            <Kv k="Dense">
              {st.dense.returned} returned, {st.dense.kept} kept
              {st.dense.below_threshold ? `, ${st.dense.below_threshold} below similarity ${cfg.similarity_threshold}` : ""}
            </Kv>
          )}
          {st.bm25 && (
            <>
              <Kv k="BM25">
                {st.bm25.returned} matched of {st.bm25.corpus_chunks} chunks{st.bm25.index_cached ? " (cached index)" : ""}
              </Kv>
              <p className="flex flex-wrap gap-1">
                {st.bm25.query_terms.map((t) => (
                  <span key={t.term} className={`rounded px-1.5 py-0.5 font-mono ${t.in_corpus ? "bg-surface-2 text-fg" : "bg-surface-2 text-muted line-through"}`} title={`idf ${t.idf}`}>
                    {t.term} <span className="text-muted">{t.idf}</span>
                  </span>
                ))}
              </p>
            </>
          )}
          {st.fusion && (
            <Kv k="RRF fusion">
              k={st.fusion.k}, weights dense {st.fusion.weights.dense} / BM25 {st.fusion.weights.bm25} · both {st.fusion.both}, dense-only {st.fusion.dense_only}, BM25-only {st.fusion.bm25_only}
            </Kv>
          )}
          {ret.notes.map((n) => (
            <p key={n} className="text-warning">
              {n}
            </p>
          ))}
        </Stage>

        <Stage n={4} title="Cross-encoder reranking" state={rerankOn ? "done" : "skipped"} time={rerankOn ? ret.timings_ms.rerank : null}>
          {rerankOn ? (
            <>
              <Kv k="Model">{rerank.model}</Kv>
              <Kv k="Scored">
                {rerank.scored} candidates → top {cfg.top_k}; {rerank.moved} changed position
              </Kv>
              {ret.timings_ms.reranker_load > 50 && <Kv k="Model load">{ms(ret.timings_ms.reranker_load)} (first use)</Kv>}
            </>
          ) : (
            <p>Disabled - results are in retrieval order.</p>
          )}
        </Stage>

        <Stage n={5} title="Context construction" state={ctx ? (ctx.sources.length ? "done" : "warn") : "skipped"} time={trace.timings_ms?.context}>
          {!ctx && <p>Retrieval only - no context built.</p>}
          {ctx && (
            <>
              <Kv k="Sources">
                {ctx.sources.length} numbered [1]–[{ctx.sources.length}] · {formatNumber(ctx.chars)} / {formatNumber(ctx.max_chars)} chars
              </Kv>
              {ctx.dropped_for_budget.length > 0 && <p className="text-warning">{ctx.dropped_for_budget.length} chunk(s) skipped: over the context budget.</p>}
              <p>Document text is wrapped in delimited, untrusted source blocks in the user message; the system prompt is never modified.</p>
              {ctx.suspicious_sources.length > 0 && (
                <p className="text-warning">Instruction-like text detected in source {ctx.suspicious_sources.map((n) => `[${n}]`).join(" ")} - treated as data.</p>
              )}
            </>
          )}
        </Stage>

        <Stage
          n={6}
          title="LLM generation + citation validation"
          state={!gen ? "skipped" : gen.skipped ? "warn" : trace.status === "grounded" ? "done" : trace.status === "ungrounded" ? "error" : "warn"}
          time={gen && !gen.skipped ? trace.timings_ms.generation : null}
        >
          {!gen && <p>Retrieval only - no answer generated.</p>}
          {gen?.skipped && <p>{gen.skip_reason}</p>}
          {gen && !gen.skipped && (
            <>
              <Kv k="Model">
                {gen.provider}/{gen.model} · temperature {gen.temperature} · max {gen.max_tokens} tokens · {gen.prompt_version}
              </Kv>
              <Kv k="Tokens">{tokens(gen.usage)}</Kv>
              <Kv k="Finish">{gen.finish_reason ?? "—"}{gen.truncated ? " (hit the token limit)" : ""}</Kv>
              {!gen.format_ok && <p className="text-warning">{gen.format_error}; citations were still validated.</p>}
            </>
          )}
          {cit && gen && (
            <>
              <Kv k="Valid citations">{cit.valid.length ? cit.valid.map((c) => `[${c.n}]`).join(" ") : "none"}</Kv>
              {cit.invalid.length > 0 && <p className="text-danger">Rejected (no such source): {cit.invalid.map((n) => `[${n}]`).join(" ")}</p>}
              {cit.uncited_sources.length > 0 && <Kv k="Retrieved but not cited">{cit.uncited_sources.map((n) => `[${n}]`).join(" ")}</Kv>}
              <p>
                Result: <Badge tone={trace.status === "grounded" ? "ok" : trace.status === "ungrounded" ? "error" : "warn"}>{trace.status?.replace("_", " ")}</Badge>
              </p>
            </>
          )}
        </Stage>
      </ol>
      <LatencyBreakdown trace={trace} />
      {gen?.raw_output && (
        <details className="text-xs">
          <summary className="cursor-pointer text-muted">Raw model output</summary>
          <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap rounded bg-surface-2 p-2 font-mono">{gen.raw_output}</pre>
        </details>
      )}
    </div>
  );
}
