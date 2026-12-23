import { useState } from "react";
import { Select, SegmentedControl } from "../ui/controls";
import { Badge, Card, ErrorState, Spinner } from "../ui/primitives";
import { api } from "../../api/client";
import { useComparison } from "../../hooks/useEvaluation";
import { FACTOR_LABEL } from "../../lib/factors";
import { RETRIEVAL_METRICS, SERIES, configSummary, fmt, fmtCI, metricHelp, metricLabel, runLabels, signed } from "../../lib/metrics";
import { GroupedBars } from "./charts";
import QuestionDetail from "./QuestionDetail";

const ISSUE_TONE = { error: "error", warning: "warn", info: "neutral" };

function Issues({ issues }) {
  if (!issues.length) return null;
  return (
    <div className="space-y-1" role="status">
      {issues.map((i) => (
        <p key={i.code} className="flex items-start gap-2 text-sm">
          <Badge tone={ISSUE_TONE[i.level]}>{i.level}</Badge>
          <span>{i.message}</span>
        </p>
      ))}
    </div>
  );
}

function ConfigDiff({ diff, runs, labels }) {
  const keys = Object.entries(diff.keys);
  if (!keys.length) return <p className="text-sm text-muted">The configurations are identical.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-[11px] uppercase text-muted">
          <tr>
            <th className="py-1 pr-3 font-medium">Factor</th>
            <th className="py-1 pr-3 font-medium">Setting</th>
            {runs.map((r, i) => (
              <th key={r.run_id} className="py-1 pr-3 font-medium normal-case">
                <span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: SERIES[i] }} />
                {labels[r.run_id]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {keys
            .filter(([k]) => !k.endsWith("_config_id") && k !== "index.index_id")
            .map(([k, vals]) => {
              const factor = Object.entries(diff.factors).find(([, ks]) => ks.includes(k))?.[0];
              return (
                <tr key={k} className="border-t border-border align-top">
                  <td className="py-1 pr-3">{FACTOR_LABEL[factor] ?? factor}</td>
                  <td className="py-1 pr-3 font-mono text-muted">{k}</td>
                  {vals.map((v, i) => (
                    <td key={i} className="max-w-[14rem] break-words py-1 pr-3 font-mono">
                      {typeof v === "object" ? JSON.stringify(v) : String(v)}
                    </td>
                  ))}
                </tr>
              );
            })}
        </tbody>
      </table>
    </div>
  );
}

function MetricTable({ keys, metrics, runs, labels, baseline }) {
  const others = runs.filter((r) => r.run_id !== baseline);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <thead className="text-[11px] uppercase text-muted">
          <tr>
            <th className="py-1 pr-3 font-medium">Metric</th>
            <th className="py-1 pr-3 font-medium">n (paired)</th>
            {runs.map((r, i) => (
              <th key={r.run_id} className="py-1 pr-3 font-medium normal-case">
                <span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: SERIES[i] }} />
                {labels[r.run_id]}
                {r.run_id === baseline && " (baseline)"}
              </th>
            ))}
            {others.map((r) => (
              <th key={r.run_id} className="py-1 pr-3 font-medium normal-case">
                Δ {labels[r.run_id]} vs baseline · 95% CI · W/T/L
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {keys.map((k) => {
            const m = metrics[k];
            return (
              <tr key={k} className="border-t border-border" title={metricHelp(k)}>
                <td className="py-1 pr-3">{metricLabel(k)}</td>
                <td className="py-1 pr-3 font-mono">{m.n}</td>
                {runs.map((r) => (
                  <td key={r.run_id} className="py-1 pr-3 font-mono">
                    {fmt(m.means[r.run_id])}
                  </td>
                ))}
                {others.map((r) => {
                  const d = m.vs_baseline[r.run_id];
                  return (
                    <td key={r.run_id} className="py-1 pr-3 font-mono">
                      <span className={d.clear ? (d.mean_diff > 0 ? "text-success" : "text-danger") : "text-muted"}>
                        {signed(d.mean_diff)}
                      </span>{" "}
                      <span className="text-muted">
                        {fmtCI(d.ci95)} · {d.wins}/{d.ties}/{d.losses}
                      </span>
                      {!d.clear && <span className="ml-1 text-[10px] text-muted">(no clear difference)</span>}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-2 text-[11px] text-muted">
        Means are over the questions scorable in every run (n). Δ = run − baseline per question; CI = paired bootstrap;
        W/T/L = questions where the run is better / equal / worse. Green/red only when the CI excludes 0.
      </p>
    </div>
  );
}

export default function Comparison({ runIds, baseline, onBaseline }) {
  const { data: cmp, error, isLoading } = useComparison(runIds, baseline);
  const [k, setK] = useState(null);
  const [qMetric, setQMetric] = useState(null);
  const [open, setOpen] = useState(null);
  if (isLoading) return <Spinner label="Comparing runs" />;
  if (error) {
    return (
      <div className="space-y-2">
        <ErrorState error={error} />
        {error.details?.issues && <Issues issues={error.details.issues} />}
      </div>
    );
  }
  const runs = cmp.runs;
  const labels = runLabels(runs);
  const ids = runs.map((r) => r.run_id);
  const allKeys = Object.keys(cmp.metrics);
  const ks = [...new Set(allKeys.filter((x) => x.includes("@")).map((x) => Number(x.split("@")[1])))].sort((a, b) => a - b);
  const kk = k ?? ks[ks.length - 1];
  const order = (x) => RETRIEVAL_METRICS.findIndex((m) => x === `retrieval.${m.key}@${kk}`);
  const retrievalKeys = allKeys.filter((x) => x.startsWith("retrieval.") && x.endsWith(`@${kk}`)).sort((a, b) => order(a) - order(b));
  const answerKeys = allKeys.filter((x) => x.startsWith("answer.") || x.startsWith("refusal."));
  const toRows = (keys) =>
    keys.map((key) => ({
      label: metricLabel(key).replace(`@${kk}`, ""),
      help: metricHelp(key),
      ...cmp.metrics[key].means,
      stats: Object.fromEntries(ids.map((id) => [id, { n: cmp.metrics[key].n, ci95: null }])),
    }));
  const qKey = qMetric ?? retrievalKeys.find((x) => x.includes("ndcg")) ?? answerKeys[0] ?? retrievalKeys[0];
  const factors = cmp.config_diff.causal_factors;

  return (
    <div className="space-y-4">
      <Card
        title={`Comparing ${runs.length} runs`}
        actions={
          <a className="rounded-md px-2.5 py-1 text-xs font-medium text-muted hover:bg-surface-2 hover:text-fg" href={api.compareReportUrl(ids)} target="_blank" rel="noreferrer">
            PNG report (Matplotlib)
          </a>
        }
      >
        {/* The confounded warning is rendered below with readable factor names instead of the raw keys. */}
        <Issues issues={cmp.issues.filter((i) => i.code !== "confounded")} />
        <p className="mt-2 flex items-start gap-2 text-sm">
          {factors.length > 1 && <Badge tone="warn">warning</Badge>}
          {factors.length === 1 ? (
            <>
              Controlled comparison of <strong>{FACTOR_LABEL[factors[0]] ?? factors[0]}</strong>: every other setting is identical.
            </>
          ) : factors.length === 0 ? (
            "Same configuration: differences are run-to-run variation."
          ) : (
            <>
              <span>
                Differs in <strong>{factors.map((f) => FACTOR_LABEL[f] ?? f).join(", ")}</strong> — differences cannot be attributed
                to one factor.
              </span>
            </>
          )}
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-3 text-xs">
          <label className="flex items-center gap-2">
            Baseline
            <Select aria-label="Baseline run" value={cmp.baseline_run_id} onChange={onBaseline} options={runs.map((r) => ({ value: r.run_id, label: labels[r.run_id] }))} />
          </label>
          {ks.length > 1 && <SegmentedControl label="Cut-off k" value={kk} onChange={setK} options={ks.map((x) => ({ value: x, label: `@${x}` }))} />}
        </div>
        <ul className="mt-3 space-y-0.5 text-xs">
          {runs.map((r, i) => (
            <li key={r.run_id}>
              <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm align-middle" style={{ background: SERIES[i] }} />
              <strong>{labels[r.run_id]}</strong> <span className="text-muted">— {configSummary(r.configuration)} · {r.n_ok} scored, {r.n_failed} failed</span>
            </li>
          ))}
        </ul>
      </Card>

      <Card title="What differs">
        <ConfigDiff diff={cmp.config_diff} runs={runs} labels={labels} />
      </Card>

      {cmp.comparable ? (
        <>
          {retrievalKeys.length > 0 && (
            <Card title={`Retrieval @${kk} (paired)`}>
              <GroupedBars rows={toRows(retrievalKeys)} runs={ids} labels={labels} ariaLabel="Retrieval comparison" />
              <MetricTable keys={retrievalKeys} metrics={cmp.metrics} runs={runs} labels={labels} baseline={cmp.baseline_run_id} />
            </Card>
          )}
          {answerKeys.length > 0 && (
            <Card title="Generation & refusal (paired)">
              <GroupedBars rows={toRows(answerKeys)} runs={ids} labels={labels} ariaLabel="Generation comparison" />
              <MetricTable keys={answerKeys} metrics={cmp.metrics} runs={runs} labels={labels} baseline={cmp.baseline_run_id} />
            </Card>
          )}
          <Card
            title="Question by question"
            actions={
              <Select
                aria-label="Question metric"
                value={qKey ?? ""}
                onChange={setQMetric}
                options={[...retrievalKeys, ...answerKeys].map((x) => ({ value: x, label: metricLabel(x) }))}
              />
            }
          >
            <p className="mb-2 text-xs text-muted">
              Where the runs disagree is where the configurations really differ. Rows with different values are highlighted;
              click a cell for that run's full evidence and judge reasoning.
            </p>
            <div className="-mx-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-[11px] uppercase text-muted">
                  <tr>
                    <th className="px-3 py-1.5 font-medium">Question</th>
                    {runs.map((r, i) => (
                      <th key={r.run_id} className="px-3 py-1.5 font-medium normal-case">
                        <span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: SERIES[i] }} />
                        {labels[r.run_id]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cmp.questions.map((q) => {
                    const vals = ids.map((id) => q.runs[id]?.values?.[qKey]);
                    const differs = new Set(vals.map((v) => (v == null ? "x" : v.toFixed(4)))).size > 1;
                    return (
                      <tr key={q.question_id} className={`border-t border-border align-top ${differs ? "bg-warning/5" : ""}`}>
                        <td className="max-w-sm px-3 py-1.5">
                          <p className="font-medium">{q.question}</p>
                          <p className="text-muted">
                            {q.question_type?.replaceAll("_", " ")} · {q.difficulty ?? "—"}
                          </p>
                        </td>
                        {ids.map((id) => {
                          const cell = q.runs[id];
                          return (
                            <td key={id} className="px-3 py-1.5">
                              {cell?.status === "ok" ? (
                                <button className="text-left hover:text-accent" onClick={() => setOpen({ runId: id, resultId: cell.result_id })}>
                                  <span className="font-mono">{fmt(cell.values[qKey])}</span>
                                  {cell.failure_tags.length > 0 && (
                                    <span className="block text-[10px] text-danger">{cell.failure_tags.join(", ").replaceAll("_", " ")}</span>
                                  )}
                                </button>
                              ) : (
                                <Badge tone={cell?.status === "failed" ? "error" : "neutral"}>{cell?.status ?? "—"}</Badge>
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
          {open && (
            <Card>
              <QuestionDetail runId={open.runId} resultId={open.resultId} onClose={() => setOpen(null)} />
            </Card>
          )}
        </>
      ) : (
        <Card title="Per-run summaries (not paired)">
          <p className="text-sm text-muted">
            These runs did not use the same questions or corpus, so no averages are compared. Open each run separately.
          </p>
        </Card>
      )}
    </div>
  );
}
