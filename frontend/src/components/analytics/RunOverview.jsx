import { useState } from "react";
import { SegmentedControl } from "../ui/controls";
import ProvenanceBadge from "../ui/ProvenanceBadge";
import { Badge, Card, EmptyState, ErrorState, Spinner, StatTile } from "../ui/primitives";
import { api } from "../../api/client";
import { useEvaluationOptions, useRunResults } from "../../hooks/useEvaluation";
import { formatDate, formatNumber } from "../../lib/format";
import {
  ANSWER_METRICS,
  OUTCOME,
  QUESTION_TYPES,
  REFUSAL_METRICS,
  RETRIEVAL_METRICS,
  RUN_STATUS,
  VERDICT_STATUS,
  configSummary,
  fmt,
  fmtCI,
  fmtPct,
} from "../../lib/metrics";
import { CountBars, MetricBars } from "./charts";
import QuestionDetail from "./QuestionDetail";

function StatsTable({ rows }) {
  return (
    <table className="mt-2 w-full text-left text-xs">
      <thead className="text-[11px] uppercase text-muted">
        <tr>
          <th className="py-1 font-medium">Metric</th>
          <th className="py-1 font-medium">Mean</th>
          <th className="py-1 font-medium">95% CI</th>
          <th className="py-1 font-medium">n</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label} className="border-t border-border" title={r.help}>
            <td className="py-1">{r.label}</td>
            <td className="py-1 font-mono">{fmt(r.mean)}</td>
            <td className="py-1 font-mono text-muted">{fmtCI(r.ci95)}</td>
            <td className="py-1 font-mono">{r.n}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Breakdown({ agg, k, by }) {
  const groups = agg[by] ?? {};
  const cols = [
    ["retrieval", `hit@${k}`, `Hit@${k}`],
    ["retrieval", `ndcg@${k}`, `NDCG@${k}`],
    ["answer", "faithfulness", "Faithfulness"],
    ["answer", "answer_correctness", "Correctness"],
  ].filter(([g, m]) => Object.values(groups).some((x) => x[g][m]));
  return (
    <table className="w-full text-left text-xs">
      <thead className="text-[11px] uppercase text-muted">
        <tr>
          <th className="py-1 pr-3 font-medium">{by === "by_difficulty" ? "Difficulty" : "Question type"}</th>
          <th className="py-1 pr-3 font-medium">Questions</th>
          {cols.map(([, , l]) => (
            <th key={l} className="whitespace-nowrap py-1 pr-3 font-medium">
              {l}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {Object.entries(groups).map(([g, x]) => (
          <tr key={g} className="border-t border-border">
            <td className="py-1 pr-3 capitalize">{QUESTION_TYPES[g] ?? g}</td>
            <td className="py-1 pr-3 font-mono">{x.n}</td>
            {cols.map(([grp, m, l]) => {
              const s = x[grp][m];
              return (
                <td key={l} className="whitespace-nowrap py-1 pr-3 font-mono">
                  {s ? (
                    <>
                      {fmt(s.mean)} <span className="text-muted">n={s.n}</span>
                    </>
                  ) : (
                    "—"
                  )}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function RunOverview({ run }) {
  const exp = run.experiment;
  const cfg = exp.configuration;
  const [k, setK] = useState(() => Math.max(...cfg.k_values));
  const [tag, setTag] = useState(null);
  const [open, setOpen] = useState(null);
  const { data: results, error, isLoading } = useRunResults(run.id);
  const { data: opts } = useEvaluationOptions();
  const agg = run.aggregate;
  const status = RUN_STATUS[run.status] ?? { label: run.status, tone: "neutral" };
  if (!agg) return <EmptyState title="This run has no results yet" />;

  const retrievalRows = RETRIEVAL_METRICS.filter((m) => agg.retrieval[`${m.key}@${k}`]).map((m) => ({
    label: m.label,
    help: m.help,
    ...agg.retrieval[`${m.key}@${k}`],
  }));
  const answerRows = Object.entries(agg.answer).map(([m, s]) => ({ label: ANSWER_METRICS[m]?.label ?? m, help: ANSWER_METRICS[m]?.help, ...s }));
  const tagRows = Object.entries(agg.failure_tags).map(([t, count]) => ({
    tag: t,
    label: t.replaceAll("_", " "),
    help: opts?.failure_tags?.[t] ?? "",
    count,
  }));
  const ref = agg.refusal;
  const shown = (results ?? []).filter((r) => !tag || r.failure_tags.includes(tag));

  return (
    <div className="space-y-4">
      <Card
        title={exp.name}
        actions={
          <div className="flex gap-1 text-xs">
            <a className="rounded-md px-2.5 py-1 font-medium text-muted hover:bg-surface-2 hover:text-fg" href={api.runCsvUrl(run.id)}>
              Question-level CSV
            </a>
            <a className="rounded-md px-2.5 py-1 font-medium text-muted hover:bg-surface-2 hover:text-fg" href={api.runReportUrl(run.id)} target="_blank" rel="noreferrer">
              PNG report (Matplotlib)
            </a>
          </div>
        }
      >
        <p className="text-sm">{configSummary(cfg)}</p>
        <p className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted">
          <Badge tone={status.tone}>{status.label}</Badge>
          <ProvenanceBadge provenance={run.provenance} />
          <span>
            {agg.n_ok} scored · {agg.n_failed} failed{agg.n_not_run ? ` · ${agg.n_not_run} not run` : ""} of {run.n_total}
          </span>
          <span>· dataset v{exp.dataset_version}</span>
          <span>· {formatDate(run.finished_at)}</span>
          {cfg.judge && (
            <span>
              · judge {cfg.judge.provider}/{cfg.judge.model}
              {cfg.judge.same_as_generator && <span className="text-warning"> (self-judged)</span>}
            </span>
          )}
        </p>
        {run.error && <p className="mt-1 text-xs text-danger">{run.error}</p>}
        <div className="mt-3 grid grid-cols-2 gap-2 md:grid-cols-5">
          <StatTile mono label="Latency p50" value={agg.latency_ms.total_p50 != null ? `${formatNumber(agg.latency_ms.total_p50)} ms` : "—"} hint={`p95 ${formatNumber(agg.latency_ms.total_p95)} ms`} />
          <StatTile mono label="Retrieval p50" value={agg.latency_ms.retrieval_p50 != null ? `${formatNumber(agg.latency_ms.retrieval_p50, 1)} ms` : "—"} />
          <StatTile mono label="Generation p50" value={agg.latency_ms.generation_p50 != null ? `${formatNumber(agg.latency_ms.generation_p50)} ms` : "—"} />
          <StatTile mono label="Tokens in / out" value={agg.tokens.input != null ? `${formatNumber(agg.tokens.input)} / ${formatNumber(agg.tokens.output)}` : "—"} hint={agg.tokens.input == null && cfg.generation ? "not reported by provider" : null} />
          <StatTile mono label="Est. cost" value={agg.est_cost_usd != null ? `$${agg.est_cost_usd.toFixed(4)}` : "n/a"} hint={agg.est_cost_usd == null ? "no prices in configs/pricing.yaml" : null} />
        </div>
      </Card>

      {cfg.k_values.length > 1 && (
        <SegmentedControl label="Cut-off k" value={k} onChange={setK} options={cfg.k_values.map((x) => ({ value: x, label: `@${x}` }))} />
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title={`Retrieval quality @${k}`}>
          {retrievalRows.length ? (
            <>
              <MetricBars rows={retrievalRows} ariaLabel="Retrieval metrics" />
              <StatsTable rows={retrievalRows} />
            </>
          ) : (
            <p className="text-sm text-muted">No question had usable relevance labels.</p>
          )}
          {Object.keys(agg.retrieval_excluded).length > 0 && (
            <p className="mt-2 text-xs text-muted">
              Not scored (excluded, not zero):{" "}
              {Object.entries(agg.retrieval_excluded)
                .map(([r, n]) => `${n} × ${r.replaceAll("_", " ")}`)
                .join(" · ")}
            </p>
          )}
        </Card>
        <Card title="Answer quality (LLM judge)">
          {!cfg.generation && <p className="text-sm text-muted">Retrieval-only experiment: no answers were generated.</p>}
          {cfg.generation && !cfg.judge && <p className="text-sm text-muted">No judge model was configured.</p>}
          {answerRows.length > 0 && (
            <>
              <MetricBars rows={answerRows} ariaLabel="Answer metrics" />
              <StatsTable rows={answerRows} />
            </>
          )}
          {cfg.judge && (
            <table className="mt-3 w-full text-left text-xs" aria-label="Judge coverage">
              <thead className="text-[11px] uppercase text-muted">
                <tr>
                  <th className="py-1 font-medium">Metric</th>
                  {Object.keys(VERDICT_STATUS).filter((s) => s !== "not_evaluated").map((s) => (
                    <th key={s} className="py-1 font-medium">
                      {VERDICT_STATUS[s].label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(agg.answer_status).map(([m, counts]) => (
                  <tr key={m} className="border-t border-border">
                    <td className="py-1">{ANSWER_METRICS[m]?.label ?? m}</td>
                    {Object.keys(VERDICT_STATUS).filter((s) => s !== "not_evaluated").map((s) => (
                      <td key={s} className={`py-1 font-mono ${counts[s] && s.startsWith("judge") ? "text-danger" : ""}`}>
                        {counts[s] ?? 0}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </div>

      {cfg.generation && (
        <Card title="Refusal behaviour">
          <p className="mb-2 text-xs text-muted">
            {ref.n_should_answer} question(s) should be answered, {ref.n_should_refuse} should be refused (out of scope or
            insufficient evidence). Rates are undefined (—) when their group is empty.
          </p>
          <div className="grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-7">
            {REFUSAL_METRICS.map((m) => (
              <StatTile mono key={m.key} label={m.label} value={fmtPct(ref[m.key])} hint={m.higher ? "higher is better" : "lower is better"} />
            ))}
          </div>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4">
        <Card title="By difficulty">
          <div className="overflow-x-auto">
            <Breakdown agg={agg} k={k} by="by_difficulty" />
          </div>
        </Card>
        <Card title="By question type">
          <div className="overflow-x-auto">
            <Breakdown agg={agg} k={k} by="by_question_type" />
          </div>
        </Card>
      </div>

      <Card title="Failure analysis" actions={tag && <button className="text-xs text-accent" onClick={() => setTag(null)}>Clear filter</button>}>
        {tagRows.length ? (
          <CountBars rows={tagRows} onSelect={(t) => setTag(t === tag ? null : t)} selected={tag} ariaLabel="Failures by type" />
        ) : (
          <p className="text-sm text-muted">No failures were detected in this run.</p>
        )}
      </Card>

      <Card title={tag ? `Questions · ${tag.replaceAll("_", " ")} (${shown.length})` : `All questions (${shown.length})`}>
        {isLoading && <Spinner />}
        {error && <ErrorState error={error} />}
        <div className="-mx-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-[11px] uppercase text-muted">
              <tr>
                <th className="px-3 py-1.5 font-medium">Question</th>
                <th className="px-3 py-1.5 font-medium">Outcome</th>
                <th className="px-3 py-1.5 font-medium">Hit@{k}</th>
                <th className="px-3 py-1.5 font-medium">NDCG@{k}</th>
                {cfg.judge && <th className="px-3 py-1.5 font-medium">Faithful.</th>}
                {cfg.judge && <th className="px-3 py-1.5 font-medium">Correct.</th>}
                <th className="px-3 py-1.5 font-medium">Failures</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => {
                const rv = r.retrieval_metrics.values ?? {};
                const am = r.answer_metrics;
                const out = r.refusal && OUTCOME[r.refusal.outcome];
                return (
                  <tr
                    key={r.id}
                    className={`cursor-pointer border-t border-border align-top hover:bg-surface-2 ${open === r.id ? "bg-accent/10" : ""}`}
                    onClick={() => setOpen(open === r.id ? null : r.id)}
                  >
                    <td className="max-w-md px-3 py-1.5">
                      <p className="font-medium text-fg">{r.question.question}</p>
                      <p className="text-muted">
                        {QUESTION_TYPES[r.question.question_type]} · {r.question.difficulty ?? "—"}
                      </p>
                    </td>
                    <td className="px-3 py-1.5">
                      {r.execution_status !== "ok" ? <Badge tone="error">failed</Badge> : out ? <Badge tone={out.tone}>{out.label}</Badge> : "—"}
                    </td>
                    <td className="px-3 py-1.5 font-mono">{fmt(rv[`hit@${k}`], 0)}</td>
                    <td className="px-3 py-1.5 font-mono">{fmt(rv[`ndcg@${k}`])}</td>
                    {cfg.judge && <td className="px-3 py-1.5 font-mono">{am.faithfulness?.status === "ok" ? fmt(am.faithfulness.value) : "—"}</td>}
                    {cfg.judge && <td className="px-3 py-1.5 font-mono">{am.answer_correctness?.status === "ok" ? fmt(am.answer_correctness.value) : "—"}</td>}
                    <td className="px-3 py-1.5">
                      <span className="flex flex-wrap gap-1">
                        {r.failure_tags.map((t) => (
                          <Badge key={t} tone="error">
                            {t.replaceAll("_", " ")}
                          </Badge>
                        ))}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
      {open && (
        <Card>
          <QuestionDetail runId={run.id} resultId={open} onClose={() => setOpen(null)} />
        </Card>
      )}
    </div>
  );
}
