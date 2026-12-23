import { useState } from "react";
import { useCheckProvider, useVerifyModel } from "../../hooks/useSettings";
import { useToast } from "../../hooks/useToast";
import { formatDate } from "../../lib/format";
import { Button, ConfirmDialog } from "../ui/controls";
import { Badge } from "../ui/primitives";

const CONNECTION = {
  reachable: ["ok", "reachable"],
  auth_error: ["error", "key rejected"],
  rate_limited: ["warn", "rate limited"],
  timeout: ["warn", "timed out"],
  unreachable: ["error", "unreachable"],
  error: ["error", "error"],
};

export function ConnectionBadge({ connection }) {
  if (!connection) return <Badge tone="neutral">not checked</Badge>;
  const [tone, label] = CONNECTION[connection.status] ?? ["error", connection.status];
  return <Badge tone={tone}>{label}</Badge>;
}

/** Per-model status: configured (in models.yaml) → available (provider loaded) → verified. */
export function ModelStatus({ model }) {
  return (
    <span className="flex flex-wrap items-center gap-1">
      <Badge tone={model.available ? "ok" : "warn"}>{model.available ? "available" : "unavailable"}</Badge>
      {model.verified ? (
        <span title={`Last success ${formatDate(model.verified.last_success_at)} · ${model.verified.success_count} request(s)`}>
          <Badge tone="accent">verified</Badge>
        </span>
      ) : (
        <Badge tone="neutral">not verified</Badge>
      )}
      {model.last_error?.after_last_success && (
        <span title={`${model.last_error.code}: ${model.last_error.message}`}>
          <Badge tone="error">last call failed</Badge>
        </span>
      )}
    </span>
  );
}

function verifyMessage(r) {
  if (!r.ok) return `${r.model}: ${r.code ?? "failed"} - ${r.message ?? "request failed"}`;
  if (!r.verified) return `${r.model}: ${r.message}`;
  const d = r.details ?? {};
  const extra =
    r.kind === "llm"
      ? `reply “${d.reply}”, ${d.input_tokens ?? "n/a"} in / ${d.output_tokens ?? "n/a"} out tokens`
      : `${d.dimension}-d vector`;
  return `${r.model} verified (${Math.round(r.latency_ms)} ms; ${extra})`;
}

function ProviderRow({ provider, models }) {
  const check = useCheckProvider();
  const verify = useVerifyModel();
  const [confirming, setConfirming] = useState(null);
  const toast = useToast();

  async function runVerify() {
    const m = confirming;
    setConfirming(null);
    try {
      const r = await verify.mutateAsync({ provider: provider.provider, kind: m.kind, model: m.model });
      if (r.verified) toast.success(verifyMessage(r));
      else toast.error(verifyMessage(r));
    } catch (err) {
      toast.error(err);
    }
  }
  const conn = provider.connection;
  const listed = conn?.models_listed ?? {};

  async function runCheck() {
    try {
      const r = await check.mutateAsync(provider.provider);
      if (r.ok) toast.success(`${provider.label} is reachable (${Math.round(r.latency_ms)} ms)`);
      else toast.error(`${provider.label}: ${r.message ?? r.status}`);
    } catch (err) {
      toast.error(err);
    }
  }

  return (
    <li className="py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="font-medium">{provider.label}</p>
          <p className="text-xs text-muted">
            {provider.type === "api" ? "API" : "Local"} · {provider.kinds.join(", ")}
            {Object.entries(provider.enabled)
              .filter(([, on]) => !on)
              .map(([kind]) => ` · ${kind} disabled`)}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {provider.type === "api" ? (
            <>
              <span className="text-muted">Key</span>
              <Badge tone={provider.key_configured ? "ok" : "warn"}>
                {provider.key_configured ? "configured" : `${provider.key_env} not set`}
              </Badge>
              <span className="text-muted">Connection</span>
              <ConnectionBadge connection={conn} />
              <Button
                size="sm"
                onClick={runCheck}
                disabled={!provider.key_configured || check.isPending}
                title={provider.key_configured ? "Lists the provider's models; no tokens are used" : `Set ${provider.key_env} first`}
              >
                {check.isPending ? "Checking…" : "Check connection"}
              </Button>
            </>
          ) : (
            <span className="text-muted">No key needed; models download on first use</span>
          )}
        </div>
      </div>
      {conn && (
        <p className="mt-1 text-xs text-muted">
          Last check {formatDate(conn.checked_at)}
          {conn.latency_ms != null && ` · ${Math.round(conn.latency_ms)} ms`}
          {conn.message && <span className="text-danger"> · {conn.message}</span>}
        </p>
      )}
      <ul className="mt-2 space-y-1">
        {models.map((m) => (
          <li key={`${m.kind}:${m.model}`} className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono">
              {m.model} <span className="text-muted">({m.kind})</span>
              {m.model in listed && (
                <span className={listed[m.model] ? "text-success" : "text-warning"}>
                  {listed[m.model] ? " · offered to this key" : " · not offered to this key"}
                </span>
              )}
            </span>
            <span className="flex items-center gap-2">
              <ModelStatus model={m} />
              {provider.type === "api" && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => setConfirming(m)}
                  disabled={!m.available || verify.isPending}
                  title={m.available ? "Send one minimal real request to this model" : m.reason}
                >
                  {verify.isPending && verify.variables?.model === m.model ? "Verifying…" : "Verify"}
                </Button>
              )}
            </span>
          </li>
        ))}
        {models.some((m) => !m.available && m.reason) && (
          <li className="text-[11px] text-muted">{models.find((m) => !m.available && m.reason).reason}</li>
        )}
      </ul>
      <ConfirmDialog
        open={confirming != null}
        title={`Verify ${confirming?.model ?? ""}?`}
        confirmLabel="Send real request"
        onConfirm={runVerify}
        onCancel={() => setConfirming(null)}
      >
        {confirming?.kind === "llm"
          ? "Sends one real request asking for a one-word reply, limited to 256 output tokens (room for the short hidden reasoning of reasoning models)."
          : "Sends one real embedding request for a short query (the cache is bypassed)."}{" "}
        It uses a small amount of your {provider.label} quota. A success marks the model verified; a failure is
        shown with its error. The model is never replaced by another one.
      </ConfirmDialog>
    </li>
  );
}

export default function ProviderStatus({ data }) {
  return (
    <>
      <dl className="mb-3 grid gap-2 text-xs text-muted sm:grid-cols-3">
        <div>
          <dt className="font-medium text-fg">Key configured</dt>
          <dd>The backend environment has the key. Nothing is called; keys are never sent to the browser.</dd>
        </div>
        <div>
          <dt className="font-medium text-fg">Reachable</dt>
          <dd>“Check connection” listed the provider’s models with that key (free; no tokens).</dd>
        </div>
        <div>
          <dt className="font-medium text-fg">Verified</dt>
          <dd>
            A real request of that model completed, from normal use or “Verify” (one minimal request). Fake/test
            providers never count.
          </dd>
        </div>
      </dl>
      <ul className="divide-y divide-border text-sm">
        {data.providers.map((p) => (
          <ProviderRow key={p.provider} provider={p} models={data.models.filter((m) => m.provider === p.provider)} />
        ))}
      </ul>
    </>
  );
}
