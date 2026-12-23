import ProviderStatus, { ModelStatus } from "../components/settings/ProviderStatus";
import SettingsCard from "../components/settings/SettingsCard";
import { Badge, Card, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { useHealth } from "../hooks/useBackend";
import { useProviders, useSettings } from "../hooks/useSettings";
import {
  CHUNKING_GROUPS,
  DEFAULT_STRATEGY_FIELD,
  EVALUATION_FIELDS,
  GENERATION_FIELDS,
  RETRIEVAL_FIELDS,
  modelOptions,
} from "../lib/settingsFields";

const COMPONENT_LABEL = { database: "Database (SQLite)", vector_store: "Vector store (ChromaDB)" };
const ENV_KEYS = {
  embedding: ["RAGBENCH_EMBEDDING_DEVICE", "RAGBENCH_LOCAL_EMBEDDING_BATCH_SIZE", "RAGBENCH_GEMINI_EMBEDDING_BATCH_SIZE", "RAGBENCH_INDEX_BATCH_SIZE", "RAGBENCH_EMBEDDING_CACHE_ENABLED", "RAGBENCH_ENABLED_EMBEDDING_PROVIDERS"],
  llm: ["RAGBENCH_ENABLED_LLM_PROVIDERS", "RAGBENCH_REQUEST_TIMEOUT_S", "RAGBENCH_MAX_RETRIES"],
  retrieval: ["RAGBENCH_RERANKER_DEVICE", "RAGBENCH_RERANKER_BATCH_SIZE", "RAGBENCH_ENABLED_RERANKERS"],
};

function show(value) {
  if (Array.isArray(value)) return value.join(", ") || "—";
  if (typeof value === "boolean") return value ? "on" : "off";
  return String(value ?? "—");
}

/** Environment-controlled values: read-only here, the variable name says where to change them. */
function EnvTable({ rows, caption }) {
  return (
    <div>
      <p className="mb-1 text-[11px] text-muted">{caption}</p>
      <dl className="divide-y divide-border border-y border-border text-xs">
        {rows.map((r) => (
          <div key={r.env} className="flex items-start justify-between gap-3 py-1.5">
            <dt className="min-w-0">
              {r.description}
              <code className="block break-all font-mono text-[11px] text-muted">{r.env}</code>
            </dt>
            <dd className="shrink-0 text-right font-mono">{show(r.value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function envRows(settings, keys) {
  return settings.infrastructure.filter((r) => keys.includes(r.env));
}

function ModelList({ models }) {
  return (
    <ul className="mb-4 space-y-1">
      {models.map((m) => (
        <li key={`${m.provider}/${m.model}`} className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span>
            {m.label ?? m.model} <span className="font-mono text-muted">{m.provider}</span>
          </span>
          <ModelStatus model={m} />
        </li>
      ))}
    </ul>
  );
}

function HealthCard({ settings }) {
  const { data, error, isLoading } = useHealth();
  return (
    <Card title="Application health">
      {isLoading && <Spinner />}
      {error && <ErrorState error={error} />}
      {data && (
        <dl className="space-y-2 text-sm">
          <div className="flex items-center justify-between">
            <dt>Backend</dt>
            <dd className="flex items-center gap-2">
              <span className="font-mono text-xs text-muted">
                v{data.version} · {data.environment}
              </span>
              <Badge tone={data.status === "ok" ? "ok" : "warn"}>{data.status}</Badge>
            </dd>
          </div>
          {Object.entries(data.components).map(([name, c]) => (
            <div key={name} className="flex items-center justify-between">
              <dt>{COMPONENT_LABEL[name] ?? name}</dt>
              <dd className="flex items-center gap-2">
                {c.latency_ms != null && <span className="font-mono text-xs text-muted">{c.latency_ms} ms</span>}
                {c.detail && <span className="text-xs text-danger">{c.detail}</span>}
                <Badge tone={c.status === "ok" ? "ok" : "error"}>{c.status}</Badge>
              </dd>
            </div>
          ))}
        </dl>
      )}
      <h3 className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-muted">Dependencies</h3>
      <ul className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs">
        {Object.entries(settings.dependencies).map(([name, version]) => (
          <li key={name} className="flex justify-between gap-2">
            <span>{name}</span>
            {version ? <span className="font-mono text-muted">{version}</span> : <Badge tone="warn">missing</Badge>}
          </li>
        ))}
      </ul>
    </Card>
  );
}

function KeysCard({ settings, providers }) {
  return (
    <Card title="API keys and provider status" className="lg:col-span-2">
      <ul className="mb-3 flex flex-wrap gap-4 text-sm">
        {settings.secrets.map((s) => (
          <li key={s.env} className="flex items-center gap-2">
            <code className="font-mono text-xs">{s.env}</code>
            <Badge tone={s.configured ? "ok" : "warn"}>{s.configured ? "configured" : "not set"}</Badge>
            <span className="text-xs text-muted">{s.used_by.join(", ")}</span>
          </li>
        ))}
      </ul>
      <p className="mb-3 text-xs text-muted">
        Keys are read from the backend <code className="font-mono">.env</code> at startup and are never returned by the API.
        Add or change a key there and restart the backend.
      </p>
      {providers.isLoading && <Spinner />}
      {providers.error && <ErrorState error={providers.error} />}
      {providers.data && <ProviderStatus data={providers.data} />}
    </Card>
  );
}

function PricingCard({ settings }) {
  return (
    <Card title="Pricing">
      <p className="mb-2 text-xs text-muted">
        USD per million tokens from <code className="font-mono">configs/pricing.yaml</code>. Prices are never guessed: a
        model without an entry shows n/a and its run cost is reported as unknown.
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-[11px] uppercase text-muted">
            <tr>
              <th className="py-1 pr-3 font-medium">Model</th>
              <th className="py-1 pr-3 font-medium">Input</th>
              <th className="py-1 font-medium">Output</th>
            </tr>
          </thead>
          <tbody>
            {settings.pricing.map((p) => (
              <tr key={`${p.provider}/${p.model}`} className="border-t border-border">
                <td className="py-1 pr-3">
                  {p.label ?? p.model} <span className="font-mono text-muted">{p.provider}</span>
                </td>
                {p.status === "local" ? (
                  <td colSpan={2} className="py-1 text-muted">
                    local model (no API cost)
                  </td>
                ) : (
                  <>
                    <td className="py-1 pr-3 font-mono">{p.input_per_million ?? "n/a"}</td>
                    <td className="py-1 font-mono">{p.output_per_million ?? "n/a"}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export default function Settings() {
  const settingsQ = useSettings();
  const providers = useProviders();
  const settings = settingsQ.data;
  const models = providers.data?.models ?? [];
  const catalog = settings?.catalog;

  const modelField = (key, kind, label, hint) => ({
    section: "models",
    key,
    label,
    hint,
    type: "select",
    options: modelOptions(catalog, kind, providers.data),
  });

  // The judge evaluating its own generator inflates scores (self-evaluation bias).
  const confirmJudge = (changes) => {
    const values = settings.sections.models.values;
    const llm = changes.models?.llm ?? values.llm;
    const judge = changes.models?.judge ?? values.judge;
    if (llm && llm === judge && (changes.models?.llm || changes.models?.judge)) {
      return `The default judge (${judge}) is the same model as the default generator. A model judging its own answers tends to rate them higher (self-evaluation bias). Experiments still ask for explicit confirmation before using the same model.`;
    }
    return null;
  };

  return (
    <>
      <PageHeader
        title="Settings"
        description="Pipeline defaults (editable, stored over configs/*.yaml), provider keys and status, pricing and application health. Changes apply to new requests and new experiments; existing experiments keep the settings they were created with."
      />
      {settingsQ.isLoading && <Spinner />}
      {settingsQ.error && <ErrorState error={settingsQ.error} />}
      {settings && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <KeysCard settings={settings} providers={providers} />
          <SettingsCard
            title="LLM configuration"
            settings={settings}
            fields={[modelField("llm", "llm", "Default generation model"), ...GENERATION_FIELDS]}
            confirm={confirmJudge}
          >
            <ModelList models={models.filter((m) => m.kind === "llm")} />
          </SettingsCard>
          <SettingsCard
            title="Evaluation judge"
            settings={settings}
            fields={[
              modelField("judge", "llm", "Default judge model", "Separate from the generator; used for faithfulness, correctness, etc."),
              ...EVALUATION_FIELDS,
            ]}
            confirm={confirmJudge}
            actions={
              settings.sections.models.values.judge === settings.sections.models.values.llm && (
                <Badge tone="warn">judge = generator</Badge>
              )
            }
            description="Judge scores are only as reliable as the judge model. “Verified” below means the model has completed a real request on this server; until then the judge is configured, not live-verified."
          >
            <ModelList models={models.filter((m) => m.kind === "llm")} />
          </SettingsCard>
          <SettingsCard
            title="Embedding configuration"
            settings={settings}
            fields={[
              modelField("embedding", "embedding", "Default embedding model", "Preselected when indexing; also used by semantic chunking"),
            ]}
          >
            <ModelList models={models.filter((m) => m.kind === "embedding")} />
            <EnvTable rows={envRows(settings, ENV_KEYS.embedding)} caption="Set in the backend environment (restart required):" />
            <div className="mb-3" />
          </SettingsCard>
          <SettingsCard
            title="Retrieval configuration"
            settings={settings}
            fields={[modelField("reranker", "reranker", "Reranker model"), ...RETRIEVAL_FIELDS]}
            description="Defaults only, not a claim that one method is better: compare them on your own dataset with an experiment."
          >
            <EnvTable rows={envRows(settings, ENV_KEYS.retrieval)} caption="Set in the backend environment (restart required):" />
            <div className="mb-3" />
          </SettingsCard>
          <SettingsCard
            title="Chunking configuration"
            settings={settings}
            groups={[["Default", [DEFAULT_STRATEGY_FIELD]], ...CHUNKING_GROUPS]}
            description="Changing chunking defaults does not change existing indexes; a different chunking creates a new index."
          />
          <Card title="Requests and rate limits">
            <EnvTable rows={envRows(settings, ENV_KEYS.llm)} caption="Set in the backend environment (restart required):" />
            <h3 className="mb-1 mt-3 text-xs font-semibold uppercase tracking-wide text-muted">Client-side rate limits</h3>
            <ul className="text-xs">
              {Object.entries(settings.rate_limits).map(([p, rpm]) => (
                <li key={p}>
                  {p}: <span className="font-mono">{rpm}</span> requests/minute{" "}
                  <span className="text-muted">(configs/presets.yaml)</span>
                </li>
              ))}
            </ul>
            <h3 className="mb-1 mt-3 text-xs font-semibold uppercase tracking-wide text-muted">Prompt versions</h3>
            <p className="font-mono text-xs">
              answer {settings.prompt_versions.answer} · rewrite {settings.prompt_versions.rewrite}
            </p>
          </Card>
          <PricingCard settings={settings} />
          <HealthCard settings={settings} />
        </div>
      )}
    </>
  );
}
