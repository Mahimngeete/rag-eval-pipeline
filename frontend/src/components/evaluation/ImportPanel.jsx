import { useState } from "react";
import { Button } from "../ui/controls";
import { Badge, ErrorState } from "../ui/primitives";
import { useImportQuestions } from "../../hooks/useEvaluation";

function RowList({ title, tone, rows }) {
  if (!rows.length) return null;
  return (
    <details className="text-xs" open={tone === "error"}>
      <summary className="cursor-pointer">
        <Badge tone={tone}>{rows.length}</Badge> <span className="ml-1">{title}</span>
      </summary>
      <ul className="mt-1 max-h-40 space-y-1 overflow-y-auto pl-2">
        {rows.map((r) => (
          <li key={`${title}-${r.row}`}>
            <span className="font-mono text-muted">row {r.row}</span>
            {r.question && <span className="ml-1">“{r.question}”</span>}: {r.errors.join("; ")}
          </li>
        ))}
      </ul>
    </details>
  );
}

/**
 * CSV / JSON / JSONL import with a mandatory preview: the file is validated first (dry run),
 * every invalid row and duplicate is listed, and only then can the valid rows be imported.
 */
export default function ImportPanel({ datasetId }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [done, setDone] = useState(null);
  const imp = useImportQuestions();

  const check = (f) => {
    setFile(f);
    setPreview(null);
    setDone(null);
    if (f) imp.mutate({ datasetId, file: f, dryRun: true }, { onSuccess: setPreview });
  };
  const commit = () =>
    imp.mutate({ datasetId, file, dryRun: false }, { onSuccess: (r) => { setDone(r); setPreview(null); } });
  const report = done ?? preview;
  const valid = preview ? preview.rows - preview.invalid.length - preview.duplicates.length : 0;

  return (
    <div className="space-y-3 text-sm">
      <p className="text-xs text-muted">
        CSV columns: <code>question</code> (required), <code>id</code>, <code>expected_answer</code>,{" "}
        <code>document</code> (id or filename), <code>pages</code> (e.g. <code>1;3-4</code>), <code>grade</code>,{" "}
        <code>difficulty</code>, <code>type</code>, <code>category</code>, <code>relevant_chunks</code>. JSON: a list of
        question objects, or <code>{"{"}"questions": [...]{"}"}</code> as exported here.
      </p>
      <input
        type="file"
        accept=".csv,.json,.jsonl"
        aria-label="Dataset file"
        onChange={(e) => check(e.target.files?.[0] ?? null)}
        className="block text-xs file:mr-3 file:rounded-md file:border file:border-border file:bg-surface-2 file:px-3 file:py-1.5 file:text-xs"
      />
      {imp.isPending && <p className="text-xs text-muted">Validating…</p>}
      {imp.error && <ErrorState error={imp.error} />}
      {report && (
        <div className="space-y-2 rounded-md border border-border p-3" aria-label="Import report">
          <p className="text-xs">
            {done ? (
              <>
                <strong>Imported {done.imported}</strong> of {done.rows} rows ({done.format.toUpperCase()}).
              </>
            ) : (
              <>
                Preview: <strong>{valid}</strong> of {preview.rows} rows can be imported ({preview.format.toUpperCase()}).
              </>
            )}
          </p>
          <RowList title="invalid rows (not imported)" tone="error" rows={report.invalid} />
          <RowList title="duplicates (skipped)" tone="warn" rows={report.duplicates} />
          <RowList title="imported with missing ground truth" tone="neutral" rows={report.warnings} />
          {preview && (
            <Button variant="primary" size="sm" disabled={!valid || imp.isPending} onClick={commit}>
              Import {valid} question{valid === 1 ? "" : "s"}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
