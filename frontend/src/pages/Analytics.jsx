import { useSearchParams } from "react-router-dom";
import { Link } from "react-router-dom";
import Comparison from "../components/analytics/Comparison";
import RunOverview from "../components/analytics/RunOverview";
import { Button } from "../components/ui/controls";
import { Badge, Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { RUN_FINISHED, useRun, useRuns } from "../hooks/useEvaluation";
import { FACTOR_LABEL, controlledComparisons } from "../lib/factors";
import { formatDate } from "../lib/format";
import { SERIES, configSummary } from "../lib/metrics";

const MAX_RUNS = 8; // size of the validated categorical palette

function RunPicker({ runs, selected, onChange }) {
  const finished = runs.filter((r) => RUN_FINISHED.has(r.status));
  const anchor = finished.find((r) => r.id === selected[0]);
  const groups = anchor ? controlledComparisons(anchor, finished) : {};
  const toggle = (id) =>
    onChange(selected.includes(id) ? selected.filter((x) => x !== id) : selected.length >= MAX_RUNS ? selected : [...selected, id]);
  return (
    <Card title="Runs" className="h-fit">
      {!finished.length && <p className="text-sm text-muted">No finished runs yet.</p>}
      <ul className="max-h-[28rem] space-y-1 overflow-y-auto" aria-label="Finished runs">
        {finished.map((r) => {
          const i = selected.indexOf(r.id);
          return (
            <li key={r.id}>
              <label className={`flex cursor-pointer gap-2 rounded-md px-2 py-1.5 text-xs ${i >= 0 ? "bg-accent/10" : "hover:bg-surface-2"}`}>
                <input type="checkbox" checked={i >= 0} onChange={() => toggle(r.id)} aria-label={`Select run ${r.experiment.name}`} />
                <span className="min-w-0">
                  <span className="flex items-center gap-1.5 font-medium">
                    {i >= 0 && selected.length > 1 && <span className="inline-block h-2 w-2 shrink-0 rounded-sm" style={{ background: SERIES[i] }} />}
                    <span className="truncate">{r.experiment.name}</span>
                  </span>
                  <span className="block truncate text-muted">{configSummary(r.experiment.configuration)}</span>
                  <span className="block text-muted">
                    {formatDate(r.finished_at)} · dataset v{r.experiment.dataset_version}
                    {r.status !== "completed" && <span className="text-warning"> · with errors</span>}
                    {r.provenance && !r.provenance.real && <span className="text-warning"> · demo providers</span>}
                  </span>
                </span>
              </label>
            </li>
          );
        })}
      </ul>
      {anchor && Object.keys(groups).length > 0 && (
        <div className="mt-3 border-t border-border pt-3">
          <p className="mb-1 text-xs font-medium">Controlled comparisons for “{anchor.experiment.name}”</p>
          <p className="mb-2 text-[11px] text-muted">Same questions; exactly one factor changed.</p>
          <div className="flex flex-wrap gap-1">
            {Object.entries(groups).map(([factor, rs]) => (
              <Button
                key={factor}
                size="sm"
                onClick={() => onChange([anchor.id, ...rs.map((r) => r.id)].slice(0, MAX_RUNS))}
                title={rs.map((r) => r.experiment.name).join(", ")}
              >
                {factor === "reproducibility" ? "Repeat runs" : FACTOR_LABEL[factor] ?? factor} ({rs.length})
              </Button>
            ))}
          </div>
        </div>
      )}
    </Card>
  );
}

function SingleRun({ id }) {
  const { data: run, error, isLoading } = useRun(id);
  if (isLoading) return <Spinner />;
  if (error) return <ErrorState error={error} />;
  return <RunOverview key={run.id} run={run} />;
}

export default function Analytics() {
  const { data: runs, error, isLoading } = useRuns();
  const [params, setParams] = useSearchParams();
  const selected = (params.get("runs") ?? "").split(",").filter(Boolean);
  const baseline = params.get("baseline") ?? "";
  const update = (next, base = baseline) => {
    const p = {};
    if (next.length) p.runs = next.join(",");
    if (base && next.includes(base)) p.baseline = base;
    setParams(p);
  };

  return (
    <>
      <PageHeader
        title="Analytics"
        description="Which configuration performs better, why, and where it fails: overall metrics with uncertainty, paired comparisons on identical questions, failure analysis and question-level evidence."
      />
      {isLoading && <Spinner />}
      {error && <ErrorState error={error} />}
      {runs && !runs.length && (
        <EmptyState title="No evaluation runs yet">
          Create and run an experiment under <Link className="text-accent" to="/experiments">Experiments</Link>.
        </EmptyState>
      )}
      {runs?.length > 0 && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[19rem_1fr]">
          <RunPicker runs={runs} selected={selected} onChange={(s) => update(s)} />
          <div className="min-w-0">
            {selected.length === 0 && (
              <EmptyState title="Select a run to analyse, or several to compare">
                Pick one run for its full breakdown, or up to {MAX_RUNS} runs on the same dataset snapshot for a paired comparison.
              </EmptyState>
            )}
            {selected.length === 1 && <SingleRun id={selected[0]} />}
            {selected.length > 1 && (
              <>
                <p className="mb-3 flex items-center gap-2 text-xs text-muted">
                  <Badge tone="accent">{selected.length} runs</Badge> The first selected run is the baseline unless you choose another.
                </p>
                <Comparison runIds={selected} baseline={baseline} onBaseline={(b) => update(selected, b)} />
              </>
            )}
          </div>
        </div>
      )}
    </>
  );
}
