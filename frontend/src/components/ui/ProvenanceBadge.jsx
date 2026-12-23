import { Badge } from "./primitives";

/** Real providers vs fakes/demonstration doubles. A run is "real" only when every model it
 *  used came from a real provider implementation; otherwise its scores are not model results. */
export default function ProvenanceBadge({ provenance, compact = false }) {
  if (!provenance) return null;
  const fake = (provenance.components ?? []).filter((c) => !c.real).map((c) => `${c.role}: ${c.ref}`);
  const title = provenance.real
    ? `Real providers${provenance.inferred ? " (inferred from provider names; recorded before provenance tracking)" : ""}`
    : `Not real model performance. Non-production providers: ${fake.join(", ")}`;
  return (
    <span title={title} aria-label={title}>
      <Badge tone={provenance.real ? "ok" : "warn"}>
        {provenance.real ? (compact ? "real" : "real providers") : compact ? "demo" : "demo / fake providers"}
        {provenance.inferred ? "*" : ""}
      </Badge>
    </span>
  );
}
