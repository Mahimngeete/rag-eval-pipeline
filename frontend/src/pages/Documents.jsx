import { useState } from "react";
import { Link } from "react-router-dom";
import UploadZone from "../components/documents/UploadZone";
import IndexComparison from "../components/indexes/IndexComparison";
import IndexingBadge from "../components/indexes/IndexingBadge";
import { Button, ConfirmDialog, StatusBadge } from "../components/ui/controls";
import { Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { IN_PROGRESS, USABLE, useDeleteDocument, useDocuments, useReprocess } from "../hooks/useDocuments";
import { formatBytes, formatDate } from "../lib/format";
import { useToast } from "../hooks/useToast";

function DocumentRow({ doc, onDelete }) {
  const reprocess = useReprocess();
  const warningCount = doc.warnings.filter((w) => w.severity === "warning").length;
  const busy = IN_PROGRESS.has(doc.status);
  return (
    <tr className="border-t border-border">
      <td className="max-w-xs px-4 py-3">
        <Link to={`/documents/${doc.id}`} className="block truncate font-medium hover:text-accent" title={doc.original_filename}>
          {doc.filename}
        </Link>
        {doc.status === "failed" && doc.error && <p className="mt-0.5 text-xs text-danger">{doc.error}</p>}
        {warningCount > 0 && (
          <p className="mt-0.5 text-xs text-warning">{doc.warnings.find((w) => w.severity === "warning").message}</p>
        )}
      </td>
      <td className="px-4 py-3 font-mono text-xs uppercase text-muted">{doc.file_type}</td>
      <td className="px-4 py-3 text-sm">{doc.page_count ?? (doc.paginated === false ? "n/a" : "—")}</td>
      <td className="px-4 py-3 text-sm text-muted">{formatBytes(doc.size_bytes)}</td>
      <td className="px-4 py-3">
        <StatusBadge status={doc.status} />
      </td>
      <td className="px-4 py-3">
        <span className="flex items-center gap-2">
          <IndexingBadge doc={doc} />
          {USABLE.has(doc.status) && !(doc.indexing?.indexed > 0) && !(doc.indexing?.in_progress > 0) && (
            <Link to={`/documents/${doc.id}#indexing`} className="text-xs font-medium text-accent hover:underline">
              Index
            </Link>
          )}
        </span>
      </td>
      <td className="px-4 py-3 text-xs text-muted">{formatDate(doc.uploaded_at)}</td>
      <td className="px-4 py-3">
        <div className="flex justify-end gap-1">
          {USABLE.has(doc.status) && (
            <Link to={`/chunks?doc=${doc.id}`} className="rounded-md px-2.5 py-1 text-xs font-medium text-muted hover:bg-surface-2 hover:text-fg">
              Chunks
            </Link>
          )}
          <Button size="sm" variant="ghost" disabled={busy || reprocess.isPending} onClick={() => reprocess.mutate(doc.id)}>
            Reprocess
          </Button>
          <Button size="sm" variant="ghost" disabled={busy} onClick={() => onDelete(doc)}>
            Delete
          </Button>
        </div>
      </td>
    </tr>
  );
}

export default function Documents() {
  const { data, error, isLoading } = useDocuments();
  const del = useDeleteDocument();
  const toast = useToast();
  const [pendingDelete, setPendingDelete] = useState(null);

  return (
    <>
      <PageHeader
        title="Documents"
        description="Upload PDF, DOCX, TXT and Markdown files. Text is extracted page by page, cleaned, and kept with its source page numbers for citations."
      />
      <div className="space-y-6">
        <UploadZone />
        <Card title={`Library${data ? ` · ${data.length}` : ""}`}>
          {isLoading && <Spinner />}
          {error && <ErrorState error={error} />}
          {data && data.length === 0 && <EmptyState title="No documents yet">Upload a file above to get started.</EmptyState>}
          {data && data.length > 0 && (
            <div className="-m-4 overflow-x-auto">
              <table className="w-full text-left">
                <thead className="text-xs uppercase tracking-wide text-muted">
                  <tr>
                    {["Name", "Type", "Pages", "Size", "Status", "Search index", "Uploaded", ""].map((h) => (
                      <th key={h} className="px-4 py-2 font-medium">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.map((d) => (
                    <DocumentRow key={d.id} doc={d} onDelete={setPendingDelete} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {del.isError && (
            <div className="mt-3">
              <ErrorState error={del.error} />
            </div>
          )}
        </Card>
        <IndexComparison />
      </div>
      <ConfirmDialog
        open={Boolean(pendingDelete)}
        title="Delete document?"
        confirmLabel="Delete"
        busy={del.isPending}
        onCancel={() => setPendingDelete(null)}
        onConfirm={() =>
          del.mutate(pendingDelete.id, {
            onSuccess: () => toast.success(`Deleted ${pendingDelete.filename}`),
            onSettled: () => setPendingDelete(null),
          })
        }
      >
        <strong className="text-fg">{pendingDelete?.filename}</strong> and its extracted pages, chunks and vectors
        will be permanently removed.
      </ConfirmDialog>
    </>
  );
}
