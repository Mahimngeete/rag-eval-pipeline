import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useUpload, useUploadLimits } from "../../hooks/useDocuments";
import { Button } from "../ui/controls";
import { Badge, ErrorState } from "../ui/primitives";

const OUTCOME = {
  created: { tone: "ok", label: "Uploaded" },
  duplicate: { tone: "warn", label: "Duplicate" },
  rejected: { tone: "error", label: "Rejected" },
};

export default function UploadZone() {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [progress, setProgress] = useState(null);
  const limits = useUploadLimits();
  const upload = useUpload();

  const accept = limits.data?.allowed_extensions?.join(",") ?? ".pdf,.docx,.txt,.md";

  function send(fileList) {
    const files = Array.from(fileList ?? []);
    if (!files.length) return;
    setProgress(0);
    upload.mutate(
      { files, onProgress: setProgress },
      { onSettled: () => setProgress(null) },
    );
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          send(e.dataTransfer.files);
        }}
        className={`rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors ${
          dragging ? "border-accent bg-accent/5" : "border-border"
        }`}
      >
        <p className="text-sm font-medium">Drop files here, or</p>
        <div className="mt-3">
          <Button variant="primary" onClick={() => inputRef.current?.click()} disabled={upload.isPending}>
            Choose files
          </Button>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={accept}
            className="hidden"
            data-testid="file-input"
            onChange={(e) => {
              send(e.target.files);
              e.target.value = "";
            }}
          />
        </div>
        <p className="mt-3 text-xs text-muted">
          {limits.data
            ? `${limits.data.allowed_extensions.join(", ")} · up to ${limits.data.max_upload_mb} MB each · ${limits.data.max_files_per_upload} files per upload`
            : "PDF, DOCX, TXT, Markdown"}
        </p>
        <p className="mt-1 text-xs text-muted">
          File contents are validated on the server; scanned (image-only) PDFs are flagged because OCR is not supported.
        </p>
      </div>

      {progress != null && (
        <div aria-label="Upload progress" className="h-1.5 overflow-hidden rounded bg-surface-2">
          <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.round(progress * 100)}%` }} />
        </div>
      )}
      {upload.isError && <ErrorState error={upload.error} />}
      {upload.data && (
        <ul className="divide-y divide-border rounded-lg border border-border bg-surface" aria-label="Upload results">
          {upload.data.results.map((r, i) => (
            <li key={`${r.filename}-${i}`} className="flex items-start justify-between gap-4 px-4 py-2.5 text-sm">
              <div className="min-w-0">
                <p className="truncate font-medium">{r.filename}</p>
                {r.error && <p className="text-xs text-muted">{r.error.message}</p>}
              </div>
              <div className="flex shrink-0 items-center gap-3">
                {r.document && (
                  <Link className="text-xs text-accent hover:underline" to={`/documents/${r.document.id}`}>
                    {r.status === "duplicate" ? "View existing" : "Open"}
                  </Link>
                )}
                <Badge tone={OUTCOME[r.status].tone}>{OUTCOME[r.status].label}</Badge>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
