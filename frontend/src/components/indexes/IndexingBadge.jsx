import { USABLE } from "../../hooks/useDocuments";
import { Badge } from "../ui/primitives";

/**
 * Whether a document is searchable. Only "indexed" entries count: processing and chunk
 * previews alone never make a document searchable in the Playground or experiments.
 */
export default function IndexingBadge({ doc }) {
  if (!USABLE.has(doc.status) || !doc.indexing) return <span className="text-xs text-muted">—</span>;
  const { indexed, in_progress: inProgress, failed } = doc.indexing;
  if (inProgress > 0) return <Badge tone="accent">indexing…</Badge>;
  if (indexed > 0)
    return (
      <span title={`Indexed in ${indexed} vector index${indexed === 1 ? "" : "es"}`}>
        <Badge tone="ok">searchable{indexed > 1 ? ` · ${indexed} indexes` : ""}</Badge>
      </span>
    );
  if (failed > 0)
    return (
      <span title="Indexing failed - open the document to see the error and retry">
        <Badge tone="error">index failed</Badge>
      </span>
    );
  return (
    <span title="Processed but not indexed: index it on the document page to search it">
      <Badge tone="warn">not indexed</Badge>
    </span>
  );
}
