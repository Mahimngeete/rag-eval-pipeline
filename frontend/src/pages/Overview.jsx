import { Link } from "react-router-dom";
import { GroupedBars } from "../components/analytics/charts";
import ProvenanceBadge from "../components/ui/ProvenanceBadge";
import { Badge, Card, EmptyState, ErrorState, PageHeader, Spinner, StatTile } from "../components/ui/primitives";
import { useHealth } from "../hooks/useBackend";
import { useOverview, useProviders } from "../hooks/useSettings";
import { formatDate, formatNumber } from "../lib/format";
import { RUN_STATUS, SERIES, fmt, fmtCI } from "../lib/metrics";

// Colour follows the retrieval variant (fixed order), never its position in the chart.
const VARIANTS = ["dense", "dense + rerank", "bm25", "bm25 + rerank", "hybrid", "hybrid + rerank"];
const RETRIEVAL_METRICS = [
  ["hit", "Hit rate"],
  ["mrr", "MRR"],
  ["ndcg", "NDCG"],
  ["recall", "Recall"],
];

function RunStatus({ status }) {
  const meta = RUN_STATUS[status] ?? { label: status, tone: "neutral" };
  return <Badge tone={meta.tone}>{meta.label}</Badge>;
}

function Totals({ data, providers }) {
  const d = data.documents;
  const ev = data.evaluation;
  const embedding = (providers?.models ?? []).filter((m) => m.kind === "embedding");
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
      <StatTile
        to="/documents"
        label="Documents"
        value={formatNumber(d.total)}
        hint={
          <>
            {d.processed} processed · {d.with_warnings} with warnings · {d.failed} failed
            {d.in_progress > 0 && ` · ${d.in_progress} in progress`}
          </>
        }
      />
      <StatTile
        to="/chunks"
        label="Indexed chunks"
        value={formatNumber(data.indexing.indexed_chunks)}
        hint={`${data.indexing.indexes} index(es) · ${data.indexing.indexed_documents} indexed document(s)`}
      />
      <StatTile
        to="/settings"
        label="Embedding models"
        value={providers ? `${embedding.filter((m) => m.available).length} / ${embedding.length}` : "—"}
        hint="available / configured"
      />
      <StatTile
        to="/evaluation"
        label="Evaluation datasets"
        value={formatNumber(ev.datasets)}
        hint={`${ev.questions} question(s)`}
      />
      <StatTile
        to="/experiments"
        label="Experiments · runs"
        value={`${ev.experiments} · ${ev.runs}`}
        hint={`${ev.finished_runs} finished · ${ev.finished_real_runs} with real providers`}
      />
    </div>
  );
}

function RetrievalOverview({ ov }) {
  if (!ov) {
    return (
      <EmptyState title="No finished retrieval experiments yet">
        Create a retrieval matrix on the <Link className="text-accent" to="/experiments">Experiments</Link> page to compare
        dense, BM25 and hybrid retrieval with and without reranking on the same questions.
      </EmptyState>
    );
  }
  const ids = ov.variants.map((v) => v.label);
  const colors = Object.fromEntries(ids.map((id) => [id, SERIES[Math.max(0, VARIANTS.indexOf(id))]]));
  const labels = Object.fromEntries(ids.map((id) => [id, id]));
  const rows = RETRIEVAL_METRICS.map(([key, label]) => ({
    label: `${label}@${ov.k}`,
    stats: Object.fromEntries(ov.variants.map((v) => [v.label, v.metrics[key] ?? {}])),
    ...Object.fromEntries(ov.variants.map((v) => [v.label, v.metrics[key]?.mean ?? null])),
  }));
  const demo = ov.variants.some((v) => !v.provenance.real);
  const runIds = ov.variants.map((v) => v.run_id).join(",");
  return (
    <>
      <p className="mb-2 text-xs text-muted">
        Latest run per configuration on <strong className="text-fg">{ov.dataset.name ?? "deleted dataset"}</strong> v
        {ov.dataset_version} · {ov.index.chunking} chunks · {ov.index.embedding} · top-{ov.top_k}. Every other setting is
        identical.
        {ov.other_groups > 0 && ` ${ov.other_groups} other group(s) of runs are not shown (different dataset or settings).`}
      </p>
      {demo && (
        <p className="mb-2 flex items-center gap-2 text-xs text-warning">
          <Badge tone="warn">demo</Badge> Some of these runs used non-production providers; they are not model results.
        </p>
      )}
      {ids.length > 1 ? (
        <GroupedBars
          rows={rows}
          runs={ids}
          labels={labels}
          colors={colors}
          ariaLabel="Retrieval metrics per retrieval method"
          valueNote="Same dataset version and index; means with bootstrap CI. Open Analytics for paired differences."
        />
      ) : (
        <p className="text-sm text-muted">Only one configuration so far — add more to compare.</p>
      )}
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <caption className="sr-only">Retrieval metrics per configuration</caption>
          <thead className="text-[11px] uppercase text-muted">
            <tr>
              <th className="py-1 pr-3 font-medium">Configuration</th>
              {RETRIEVAL_METRICS.map(([key, label]) => (
                <th key={key} className="whitespace-nowrap py-1 pr-3 font-medium">
                  {label}@{ov.k}
                </th>
              ))}
              <th className="py-1 pr-3 font-medium">n</th>
              <th className="py-1 font-medium">Source</th>
            </tr>
          </thead>
          <tbody>
            {ov.variants.map((v) => (
              <tr key={v.label} className="border-t border-border">
                <td className="py-1 pr-3">
                  <span className="mr-1.5 inline-block h-2 w-2 rounded-sm" style={{ background: colors[v.label] }} />
                  {v.label}
                </td>
                {RETRIEVAL_METRICS.map(([key]) => (
                  <td key={key} className="whitespace-nowrap py-1 pr-3 font-mono" title={`95% CI ${fmtCI(v.metrics[key]?.ci95)}`}>
                    {fmt(v.metrics[key]?.mean)}
                  </td>
                ))}
                <td className="py-1 pr-3 font-mono">{v.metrics.hit?.n ?? "—"}</td>
                <td className="py-1">
                  <ProvenanceBadge provenance={v.provenance} compact />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ids.length > 1 && (
        <Link className="mt-3 inline-block text-xs text-accent" to={`/analytics?runs=${runIds}`}>
          Compare these runs question by question →
        </Link>
      )}
    </>
  );
}

const COMPONENT_LABEL = { database: "Database (SQLite)", vector_store: "Vector store (ChromaDB)" };

function HealthPanel({ health, providers }) {
  return (
    <div className="space-y-4 text-sm">
      {health.isLoading && <Spinner />}
      {health.error && <ErrorState error={health.error} />}
      {health.data && (
        <ul className="space-y-1.5">
          <li className="flex items-center justify-between">
            <span>Backend API</span>
            <Badge tone={health.data.status === "ok" ? "ok" : "warn"}>{health.data.status}</Badge>
          </li>
          {Object.entries(health.data.components).map(([name, c]) => (
            <li key={name} className="flex items-center justify-between">
              <span>{COMPONENT_LABEL[name] ?? name}</span>
              <Badge tone={c.status === "ok" ? "ok" : "error"}>{c.status}</Badge>
            </li>
          ))}
        </ul>
      )}
      {providers.error && <ErrorState error={providers.error} />}
      {providers.data && (
        <div>
          <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-muted">Providers</h3>
          <ul className="space-y-1.5">
            {providers.data.providers.map((p) => {
              const models = providers.data.models.filter((m) => m.provider === p.provider);
              const available = models.filter((m) => m.available).length;
              const verified = models.filter((m) => m.verified).length;
              return (
                <li key={p.provider} className="flex flex-wrap items-center justify-between gap-1">
                  <span>{p.label}</span>
                  <span className="flex flex-wrap gap-1">
                    {p.type === "api" && (
                      <Badge tone={p.key_configured ? "ok" : "warn"}>{p.key_configured ? "key set" : "no key"}</Badge>
                    )}
                    <Badge tone={available ? "ok" : "neutral"}>
                      {available}/{models.length} available
                    </Badge>
                    {verified > 0 && <Badge tone="accent">{verified} verified</Badge>}
                  </span>
                </li>
              );
            })}
          </ul>
          <p className="mt-2 text-[11px] text-muted">
            “Verified” means a real request of that model completed. Details and connection checks:{" "}
            <Link className="text-accent" to="/settings">
              Settings
            </Link>
            .
          </p>
        </div>
      )}
    </div>
  );
}

function headlineCells(h) {
  if (!h) return "—";
  const parts = [];
  if (h.hit) parts.push(`Hit@${h.k} ${fmt(h.hit.mean)}`);
  if (h.ndcg) parts.push(`NDCG@${h.k} ${fmt(h.ndcg.mean)}`);
  if (h.faithfulness) parts.push(`Faith. ${fmt(h.faithfulness.mean)}`);
  if (h.answer_correctness) parts.push(`Correct. ${fmt(h.answer_correctness.mean)}`);
  return parts.join(" · ") || "—";
}

function LatestResults({ runs }) {
  if (!runs.length) {
    return (
      <EmptyState title="No finished evaluation runs">
        Results appear here after an experiment run completes.
      </EmptyState>
    );
  }
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs">
        <caption className="sr-only">Latest finished evaluation runs</caption>
        <thead className="text-[11px] uppercase text-muted">
          <tr>
            <th className="py-1 pr-3 font-medium">Experiment</th>
            <th className="py-1 pr-3 font-medium">Dataset</th>
            <th className="py-1 pr-3 font-medium">Headline</th>
            <th className="py-1 pr-3 font-medium">Questions</th>
            <th className="py-1 font-medium">Source</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.run_id} className="border-t border-border align-top">
              <td className="py-1.5 pr-3">
                <Link className="font-medium hover:text-accent" to={`/analytics?runs=${r.run_id}`}>
                  {r.experiment_name}
                </Link>
                <div className="text-muted">
                  {r.mode === "retrieval" ? "retrieval" : "end-to-end"} · {formatDate(r.finished_at)}
                </div>
              </td>
              <td className="py-1.5 pr-3">
                {r.dataset.name ?? "—"} <span className="text-muted">v{r.dataset_version}</span>
              </td>
              <td className="py-1.5 pr-3 font-mono">{headlineCells(r.headline)}</td>
              <td className="py-1.5 pr-3 font-mono">
                {r.n_ok}/{r.n_total}
                {r.n_failed > 0 && <span className="text-danger"> ({r.n_failed} failed)</span>}
              </td>
              <td className="py-1.5">
                <ProvenanceBadge provenance={r.provenance} compact />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RecentRuns({ runs }) {
  if (!runs.length) return <p className="text-sm text-muted">No runs yet.</p>;
  return (
    <ul className="divide-y divide-border text-sm">
      {runs.map((r) => (
        <li key={r.run_id} className="flex items-center justify-between gap-2 py-1.5">
          <div className="min-w-0">
            <Link to={`/analytics?runs=${r.run_id}`} className="block truncate hover:text-accent" title={r.experiment_name}>
              {r.experiment_name}
            </Link>
            <p className="text-[11px] text-muted">{formatDate(r.created_at)}</p>
          </div>
          <span className="flex shrink-0 gap-1">
            <ProvenanceBadge provenance={r.provenance} compact />
            <RunStatus status={r.status} />
          </span>
        </li>
      ))}
    </ul>
  );
}

const PROBLEM_KIND = { document: "Document", run: "Run", indexing: "Indexing", provider: "Provider" };

function Problems({ items }) {
  if (!items.length) return <p className="text-sm text-muted">No recent failures or warnings.</p>;
  return (
    <ul className="divide-y divide-border text-sm">
      {items.map((p, i) => (
        <li key={`${p.kind}-${i}`} className="py-1.5">
          <div className="flex items-center gap-2">
            <Badge tone={p.level === "error" ? "error" : "warn"}>{PROBLEM_KIND[p.kind] ?? p.kind}</Badge>
            <Link to={p.link} className="min-w-0 truncate font-medium hover:text-accent" title={p.title}>
              {p.title}
            </Link>
          </div>
          <p className="mt-0.5 text-xs text-muted">
            {p.detail} · {formatDate(p.at)}
          </p>
        </li>
      ))}
    </ul>
  );
}

export default function Overview() {
  const overview = useOverview();
  const health = useHealth();
  const providers = useProviders();
  const data = overview.data;
  const nothingYet = data && data.documents.total === 0;
  return (
    <>
      <PageHeader
        title="Overview"
        description="Totals, recent activity and the latest evaluation results, computed from the data stored by this server. Runs that used fake or demonstration providers are marked “demo” and are not model results."
      />
      {overview.isLoading && <Spinner />}
      {overview.error && <ErrorState error={overview.error} />}
      {data && (
        <div className="space-y-4">
          <Totals data={data} providers={providers.data} />
          {nothingYet && (
            <EmptyState title="Start by uploading documents">
              <Link className="text-accent" to="/documents">
                Upload PDF, DOCX, TXT or Markdown files
              </Link>
              , index them, then build an evaluation dataset and run experiments.
            </EmptyState>
          )}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <Card title="Retrieval strategies" className="xl:col-span-2">
              <RetrievalOverview ov={data.retrieval_overview} />
            </Card>
            <Card title="Application health">
              <HealthPanel health={health} providers={providers} />
            </Card>
          </div>
          <Card title="Latest evaluation results">
            <LatestResults runs={data.latest_results} />
          </Card>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card title="Recent experiment activity">
              <RecentRuns runs={data.recent_runs} />
            </Card>
            <Card title="Recent failures and warnings">
              <Problems items={data.problems} />
            </Card>
          </div>
        </div>
      )}
    </>
  );
}
