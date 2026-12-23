import ProvenanceBadge from "../components/ui/ProvenanceBadge";
import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import ExperimentForm from "../components/experiments/ExperimentForm";
import { Button, ConfirmDialog, Select } from "../components/ui/controls";
import { Badge, Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { RUN_ACTIVE, RUN_FINISHED, useDatasets, useDeleteExperiment, useExperiments, useStartRun } from "../hooks/useEvaluation";
import { formatDate } from "../lib/format";
import { RUN_STATUS, configSummary, fmt } from "../lib/metrics";
import { useToast } from "../hooks/useToast";

function RunBadge({ status }) {
  const m = RUN_STATUS[status] ?? { label: status, tone: "neutral" };
  return <Badge tone={m.tone}>{m.label}</Badge>;
}

/** The headline numbers of a run, chosen by experiment type (never invented when absent). */
function headline(exp, run) {
  const agg = run?.aggregate;
  if (!agg) return null;
  const k = Math.max(...exp.configuration.k_values);
  const r = agg.retrieval ?? {};
  const out = [];
  if (r[`hit@${k}`]) out.push(["Hit", r[`hit@${k}`].mean, `@${k}`]);
  if (r[`ndcg@${k}`]) out.push(["NDCG", r[`ndcg@${k}`].mean, `@${k}`]);
  if (agg.answer?.faithfulness) out.push(["Faith.", agg.answer.faithfulness.mean, ""]);
  if (agg.answer?.answer_correctness) out.push(["Correct.", agg.answer.answer_correctness.mean, ""]);
  return out;
}

function ExperimentRow({ exp, selected, onToggle, onDelete }) {
  const [open, setOpen] = useState(false);
  const start = useStartRun();
  const toast = useToast();
  const last = exp.runs[0];
  const active = last && RUN_ACTIVE.has(last.status);
  const nums = headline(exp, last);
  const done = last ? last.n_ok + last.n_failed : 0;
  return (
    <>
      <tr className="border-t border-border align-top">
        <td className="px-3 py-2">
          {last && RUN_FINISHED.has(last.status) && (
            <input type="checkbox" aria-label={`Select ${exp.name} for comparison`} checked={selected} onChange={() => onToggle(last.id)} />
          )}
        </td>
        <td className="px-3 py-2">
          <button className="text-left font-medium hover:text-accent" onClick={() => setOpen(!open)} aria-expanded={open}>
            {exp.name}
          </button>
          <p className="text-xs text-muted">{configSummary(exp.configuration)}</p>
          {exp.configuration.judge && (
            <p className="text-xs text-muted">
              judge {exp.configuration.judge.provider}/{exp.configuration.judge.model}
              {exp.configuration.judge.same_as_generator && <span className="text-warning"> · self-judged</span>}
            </p>
          )}
        </td>
        <td className="px-3 py-2 text-xs">
          <Badge tone={exp.mode === "retrieval" ? "neutral" : "accent"}>{exp.mode === "retrieval" ? "retrieval" : "end-to-end"}</Badge>
        </td>
        <td className="px-3 py-2 text-xs">
          {exp.dataset_name ?? "—"} <span className="text-muted">v{exp.dataset_version} · {exp.question_count} q</span>
        </td>
        <td className="px-3 py-2 text-xs">
          <span className="flex flex-wrap gap-1">
            {last ? <RunBadge status={last.status} /> : <RunBadge status="created" />}
            {last && <ProvenanceBadge provenance={last.provenance} compact />}
          </span>
          {active && (
            <p className="mt-1 text-muted">
              {done}/{last.n_total} questions
            </p>
          )}
          {last?.error && <p className="mt-1 max-w-[16rem] text-danger">{last.error}</p>}
        </td>
        <td className="whitespace-nowrap px-3 py-2 font-mono text-xs">
          {nums?.map(([label, v, k]) => (
            <p key={label}>
              <span className="text-muted">
                {label}
                {k}
              </span>{" "}
              {fmt(v)}
            </p>
          ))}
        </td>
        <td className="whitespace-nowrap px-3 py-2 text-xs text-muted">{formatDate(exp.created_at)}</td>
        <td className="whitespace-nowrap px-3 py-2 text-right">
          <Button size="sm" variant="primary" disabled={active || start.isPending} onClick={() => start.mutate(exp.id, { onSuccess: () => toast.success(`Run started: ${exp.name}`) })}>
            {exp.runs.length ? "Re-run" : "Run"}
          </Button>
          {last && RUN_FINISHED.has(last.status) && (
            <Link to={`/analytics?runs=${last.id}`} className="ml-1 rounded-md px-2.5 py-1 text-xs font-medium text-accent hover:bg-surface-2">
              Analyze
            </Link>
          )}
          <Button size="sm" variant="ghost" disabled={active} onClick={() => onDelete(exp)}>
            Delete
          </Button>
          {start.error && <p className="mt-1 max-w-[18rem] whitespace-normal text-left text-xs text-danger">{start.error.message}</p>}
        </td>
      </tr>
      {open && (
        <tr className="bg-surface-2/40">
          <td />
          <td colSpan={7} className="px-3 pb-3 text-xs">
            <p className="mb-1 font-medium">Runs ({exp.runs.length}) — earlier runs are kept for reproducibility checks</p>
            <ul className="mb-2 space-y-0.5">
              {exp.runs.map((r) => (
                <li key={r.id} className="flex items-center gap-2">
                  <RunBadge status={r.status} />
                  <span className="text-muted">{formatDate(r.created_at)}</span>
                  <span>
                    {r.n_ok} ok · {r.n_failed} failed of {r.n_total}
                  </span>
                  {RUN_FINISHED.has(r.status) && (
                    <Link className="text-accent" to={`/analytics?runs=${r.id}`}>
                      open
                    </Link>
                  )}
                </li>
              ))}
              {!exp.runs.length && <li className="text-muted">Not run yet.</li>}
            </ul>
            <p className="font-mono text-muted">
              config {exp.config_hash} · dataset {exp.dataset_hash.slice(0, 12)}
            </p>
            <details>
              <summary className="cursor-pointer text-muted">Full configuration snapshot</summary>
              <pre className="mt-1 max-h-72 overflow-auto rounded bg-surface p-2 font-mono text-[11px]">
                {JSON.stringify(exp.configuration, null, 2)}
              </pre>
            </details>
          </td>
        </tr>
      )}
    </>
  );
}

export default function Experiments() {
  const { data: experiments, error, isLoading } = useExperiments();
  const { data: datasets = [] } = useDatasets();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const [selected, setSelected] = useState([]);
  const [datasetFilter, setDatasetFilter] = useState(params.get("dataset") ?? "");
  const [modeFilter, setModeFilter] = useState("");
  const [showForm, setShowForm] = useState(Boolean(params.get("dataset")));
  const [pendingDelete, setPendingDelete] = useState(null);
  const del = useDeleteExperiment();
  const toast = useToast();
  const toggle = (runId) =>
    setSelected((s) => (s.includes(runId) ? s.filter((x) => x !== runId) : s.length >= 8 ? s : [...s, runId]));
  const list = (experiments ?? []).filter(
    (e) => (!datasetFilter || e.dataset_id === datasetFilter) && (!modeFilter || e.mode === modeFilter),
  );
  const withData = datasets.filter((d) => d.stats.questions > 0);

  return (
    <>
      <PageHeader
        title="Experiments"
        description="Each experiment freezes its full configuration, corpus and dataset snapshot under a hash. Changing anything creates a new experiment; re-running adds a run and never overwrites earlier results."
        actions={
          <Button variant="primary" onClick={() => setShowForm(!showForm)} disabled={!withData.length}>
            {showForm ? "Close" : "New experiment"}
          </Button>
        }
      />
      {!withData.length && (
        <EmptyState title="No dataset with questions yet">
          Create one under <Link className="text-accent" to="/evaluation">Evaluation</Link> first.
        </EmptyState>
      )}
      {showForm && withData.length > 0 && (
        <Card title="New experiment" className="mb-4">
          <ExperimentForm datasets={withData} initialDataset={params.get("dataset")} />
        </Card>
      )}

      <Card
        title="Experiment history"
        actions={
          <div className="flex items-center gap-2">
            <Select
              aria-label="Filter by dataset"
              value={datasetFilter}
              onChange={setDatasetFilter}
              options={[{ value: "", label: "All datasets" }, ...datasets.map((d) => ({ value: d.id, label: d.name }))]}
            />
            <Select
              aria-label="Filter by type"
              value={modeFilter}
              onChange={setModeFilter}
              options={[
                { value: "", label: "All types" },
                { value: "retrieval", label: "Retrieval only" },
                { value: "end_to_end", label: "End-to-end" },
              ]}
            />
            <Button
              variant="primary"
              size="sm"
              className="whitespace-nowrap"
              disabled={selected.length < 2}
              onClick={() => navigate(`/analytics?runs=${selected.join(",")}`)}
            >
              Compare selected ({selected.length})
            </Button>
          </div>
        }
      >
        {isLoading && <Spinner />}
        {error && <ErrorState error={error} />}
        {experiments && !list.length && <p className="text-sm text-muted">No experiments match.</p>}
        {list.length > 0 && (
          <div className="-mx-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-[11px] uppercase tracking-wide text-muted">
                <tr>
                  <th className="px-3 py-2" />
                  <th className="px-3 py-2 font-medium">Experiment / configuration</th>
                  <th className="px-3 py-2 font-medium">Type</th>
                  <th className="px-3 py-2 font-medium">Dataset</th>
                  <th className="px-3 py-2 font-medium">Last run</th>
                  <th className="px-3 py-2 font-medium">Headline</th>
                  <th className="px-3 py-2 font-medium">Created</th>
                  <th className="px-3 py-2" />
                </tr>
              </thead>
              <tbody>
                {list.map((e) => (
                  <ExperimentRow
                    key={e.id}
                    exp={e}
                    selected={selected.includes(e.runs[0]?.id)}
                    onToggle={toggle}
                    onDelete={setPendingDelete}
                  />
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="mt-3 text-xs text-muted">
          Comparisons are only made between runs on the same frozen question set and corpus; select up to 8 finished
          runs.
        </p>
      </Card>

      <ConfirmDialog
        open={Boolean(pendingDelete)}
        title={`Delete experiment “${pendingDelete?.name}”?`}
        confirmLabel="Delete"
        busy={del.isPending}
        onCancel={() => setPendingDelete(null)}
        onConfirm={() =>
          del.mutate(pendingDelete.id, {
            onSuccess: () => {
              toast.success(`Deleted ${pendingDelete.name}`);
              setPendingDelete(null);
            },
          })
        }
      >
        All of its runs and per-question results are deleted.
        {del.error && <ErrorState error={del.error} />}
      </ConfirmDialog>
    </>
  );
}
