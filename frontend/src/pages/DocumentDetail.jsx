import { useCallback, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client";
import WarningsPanel from "../components/documents/WarningsPanel";
import IndexPanel from "../components/indexes/IndexPanel";
import { Button, ConfirmDialog, SegmentedControl, StatusBadge } from "../components/ui/controls";
import { Badge, Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { IN_PROGRESS, USABLE, useDeleteDocument, useDocument, usePages, useReprocess } from "../hooks/useDocuments";
import { formatBytes, formatDate, formatNumber } from "../lib/format";
import { useToast } from "../hooks/useToast";

function MetaList({ doc }) {
  const ex = doc.metadata.extraction ?? {};
  const rows = [
    ["Type", doc.file_type.toUpperCase()],
    ["Size", formatBytes(doc.size_bytes)],
    ["Pages", doc.paginated ? doc.page_count : "Not paginated (single section)"],
    ["Pages with text", ex.pages_total != null ? `${ex.pages_with_text} / ${ex.pages_total}` : "—"],
    ["Characters (raw → clean)", ex.chars_raw != null ? `${formatNumber(ex.chars_raw)} → ${formatNumber(ex.chars_clean)}` : "—"],
    ["Header/footer lines removed", ex.removed_header_footer_lines ?? "—"],
    ["Encoding", doc.metadata.encoding],
    ["Title", doc.metadata.title],
    ["Author", doc.metadata.author],
    ["Cleaning version", doc.metadata.cleaning_version],
    ["Uploaded", formatDate(doc.uploaded_at)],
    ["Processed", formatDate(doc.processed_at)],
  ].filter(([, v]) => v != null && v !== "");
  return (
    <dl className="space-y-2 text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="flex justify-between gap-4">
          <dt className="text-muted">{k}</dt>
          <dd className="text-right">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function PageViewer({ docId, selected, onSelect }) {
  const [view, setView] = useState("clean");
  const { data, error, isLoading } = usePages(docId, { includeRaw: view === "raw" });
  if (isLoading) return <Spinner label="Loading pages" />;
  if (error) return <ErrorState error={error} />;
  if (!data?.pages.length) return <EmptyState title="No pages extracted" />;
  const page = data.pages.find((p) => p.page_number === selected) ?? data.pages[0];

  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-[180px_1fr]">
      <ul className="max-h-[560px] space-y-1 overflow-y-auto pr-1" aria-label="Pages">
        {data.pages.map((p) => (
          <li key={p.page_number}>
            <button
              type="button"
              onClick={() => onSelect(p.page_number)}
              className={`flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-left text-sm ${
                p.page_number === page.page_number ? "bg-accent/12 text-accent" : "hover:bg-surface-2"
              }`}
            >
              <span>{data.paginated ? `Page ${p.page_number}` : "Document"}</span>
              <span className="flex gap-1">
                {p.image_only && <Badge tone="warn">scan</Badge>}
                {p.extraction_error && <Badge tone="error">error</Badge>}
                {p.is_empty && !p.image_only && !p.extraction_error && <Badge>empty</Badge>}
              </span>
            </button>
          </li>
        ))}
      </ul>
      <div className="min-w-0">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-muted">
            {formatNumber(page.char_count)} clean chars · {page.image_count} image(s)
          </p>
          <SegmentedControl
            label="Text version"
            value={view}
            onChange={setView}
            options={[
              { value: "clean", label: "Cleaned" },
              { value: "raw", label: "Raw extracted" },
            ]}
          />
        </div>
        {page.image_only && (
          <p className="mb-3 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-sm">
            This page contains images but no extractable text — it is likely scanned. Without OCR its content cannot be retrieved or cited.
          </p>
        )}
        {page.extraction_error && (
          <p className="mb-3 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 font-mono text-xs">{page.extraction_error}</p>
        )}
        {page.removed_lines.length > 0 && (
          <div className="mb-3 rounded-md bg-surface-2 px-3 py-2 text-xs">
            <p className="mb-1 font-medium text-muted">Removed as repeated header/footer:</p>
            {page.removed_lines.map((l, i) => (
              <p key={i} className="font-mono line-through decoration-muted">
                {l}
              </p>
            ))}
          </div>
        )}
        <pre className="max-h-[480px] overflow-auto whitespace-pre-wrap rounded-md border border-border bg-canvas p-3 font-mono text-xs leading-relaxed">
          {(view === "raw" ? page.raw_text : page.clean_text) || <span className="text-muted">(no text)</span>}
        </pre>
      </div>
    </div>
  );
}

export default function DocumentDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const { data: doc, error, isLoading } = useDocument(id);
  const reprocess = useReprocess();
  const del = useDeleteDocument();
  const toast = useToast();
  const [confirm, setConfirm] = useState(false);
  const [page, setPage] = useState(null);
  const { hash } = useLocation();
  // Links such as "Index it" (Documents, Playground) land on the indexing section.
  const indexingRef = useCallback(
    (node) => {
      if (node && hash === "#indexing") node.scrollIntoView({ block: "start" });
    },
    [hash],
  );

  if (isLoading) return <Spinner />;
  if (error) return <ErrorState error={error} />;
  const busy = IN_PROGRESS.has(doc.status);

  return (
    <>
      <p className="mb-2 text-sm">
        <Link to="/documents" className="text-muted hover:text-fg">
          ← Documents
        </Link>
      </p>
      <PageHeader
        title={doc.filename}
        description={doc.original_filename !== doc.filename ? `Uploaded as “${doc.original_filename}”` : undefined}
        actions={
          <div className="flex items-center gap-2">
            <StatusBadge status={doc.status} />
            <a href={api.documentFileUrl(doc.id)} target="_blank" rel="noreferrer" className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-surface-2">
              Open original
            </a>
            {USABLE.has(doc.status) && (
              <Link to={`/chunks?doc=${doc.id}`} className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-surface-2">
                Explore chunks
              </Link>
            )}
            <Button onClick={() => reprocess.mutate(doc.id)} disabled={busy || reprocess.isPending}>
              Reprocess
            </Button>
            <Button variant="danger" onClick={() => setConfirm(true)} disabled={busy}>
              Delete
            </Button>
          </div>
        }
      />
      <div className="space-y-4">
        {busy && <Spinner label="Extracting and cleaning text…" />}
        {reprocess.isError && <ErrorState error={reprocess.error} />}
        <WarningsPanel document={doc} onPageClick={setPage} />
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_320px]">
          <Card title="Extracted text">
            {busy ? <Spinner /> : <PageViewer docId={doc.id} selected={page} onSelect={setPage} />}
          </Card>
          <Card title="Metadata">
            <MetaList doc={doc} />
          </Card>
        </div>
        {USABLE.has(doc.status) && (
          <div id="indexing" ref={indexingRef} className="scroll-mt-4">
            <Card title="Vector indexing">
              <IndexPanel docId={doc.id} />
            </Card>
          </div>
        )}
      </div>
      <ConfirmDialog
        open={confirm}
        title="Delete document?"
        confirmLabel="Delete"
        busy={del.isPending}
        onCancel={() => setConfirm(false)}
        onConfirm={() =>
          del.mutate(doc.id, {
            onSuccess: () => {
              toast.success(`Deleted ${doc.original_filename ?? doc.filename}`);
              navigate("/documents");
            },
          })
        }
      >
        This permanently removes the file, its extracted pages, chunks and its vectors in every index.
        {del.error && <ErrorState error={del.error} />}
      </ConfirmDialog>
    </>
  );
}
