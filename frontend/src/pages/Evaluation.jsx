import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import ImportPanel from "../components/evaluation/ImportPanel";
import QuestionForm from "../components/evaluation/QuestionForm";
import { Button, ConfirmDialog, Field, Select, TextInput } from "../components/ui/controls";
import { Badge, Card, EmptyState, ErrorState, PageHeader, Spinner, StatTile } from "../components/ui/primitives";
import { useDocuments } from "../hooks/useDocuments";
import { useCreateDataset, useDataset, useDatasets, useDeleteDataset, useDeleteQuestion } from "../hooks/useEvaluation";
import { api } from "../api/client";
import { formatDate } from "../lib/format";
import { QUESTION_TYPES } from "../lib/metrics";
import { useToast } from "../hooks/useToast";

const ISSUE_LABEL = {
  missing_expected_answer: "no expected answer",
  missing_relevance_labels: "no relevance labels",
  missing_difficulty: "no difficulty",
  conflicting_needs_two_sources: "conflict needs ≥2 sources",
};

function NewDataset({ onCreated }) {
  const [name, setName] = useState("");
  const create = useCreateDataset();
  return (
    <form
      className="flex gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        create.mutate({ name }, { onSuccess: (d) => { setName(""); onCreated(d.id); } });
      }}
    >
      <TextInput aria-label="New dataset name" placeholder="New dataset name" value={name} onChange={setName} required />
      <Button type="submit" variant="primary" disabled={!name.trim() || create.isPending}>
        Create
      </Button>
    </form>
  );
}

function QuestionRow({ q, docs, onEdit, onDelete }) {
  return (
    <tr className="border-t border-border align-top">
      <td className="px-3 py-2">
        <p className="font-medium">{q.question}</p>
        {q.expected_answer && <p className="mt-0.5 text-xs text-muted">→ {q.expected_answer}</p>}
        {q.issues.length > 0 && (
          <p className="mt-1 flex flex-wrap gap-1">
            {q.issues.map((i) => (
              <Badge key={i} tone="warn">
                {ISSUE_LABEL[i] ?? i}
              </Badge>
            ))}
          </p>
        )}
      </td>
      <td className="whitespace-nowrap px-3 py-2 text-xs">{QUESTION_TYPES[q.question_type]}</td>
      <td className="px-3 py-2 text-xs capitalize">{q.difficulty ?? "—"}</td>
      <td className="px-3 py-2 text-xs">
        {q.relevant.map((r) => (
          <p key={r.document_id}>
            {docs[r.document_id] ?? r.document_id.slice(0, 8)} {r.pages.length ? `p. ${r.pages.join(", ")}` : "(all)"}{" "}
            <span className="text-muted">g{r.grade}</span>
          </p>
        ))}
        {Object.keys(q.relevant_chunks).length > 0 && (
          <p className="text-muted">{Object.keys(q.relevant_chunks).length} chunk label(s)</p>
        )}
        {!q.relevant.length && !Object.keys(q.relevant_chunks).length && <span className="text-muted">—</span>}
      </td>
      <td className="whitespace-nowrap px-3 py-2 text-right">
        <Button size="sm" variant="ghost" onClick={() => onEdit(q)}>
          Edit
        </Button>
        <Button size="sm" variant="ghost" onClick={() => onDelete(q)}>
          Delete
        </Button>
      </td>
    </tr>
  );
}

function DatasetDetail({ id, onDeleted }) {
  const { data: ds, error, isLoading } = useDataset(id);
  const { data: documents = [] } = useDocuments();
  const [editing, setEditing] = useState(null); // null | "new" | question
  const [panel, setPanel] = useState("questions");
  const [typeFilter, setTypeFilter] = useState("");
  const [confirm, setConfirm] = useState(null);
  const delQ = useDeleteQuestion();
  const delDs = useDeleteDataset();
  const toast = useToast();

  if (isLoading) return <Spinner />;
  if (error) return <ErrorState error={error} />;
  const docs = Object.fromEntries(documents.map((d) => [d.id, d.filename]));
  const s = ds.stats;
  const questions = ds.questions.filter((q) => !typeFilter || q.question_type === typeFilter);
  const usable = documents.filter((d) => ["processed", "processed_with_warnings"].includes(d.status));

  return (
    <div className="space-y-4">
      <Card
        title={ds.name}
        actions={
          <div className="flex gap-1">
            <a className="rounded-md px-2.5 py-1 text-xs font-medium text-muted hover:bg-surface-2 hover:text-fg" href={api.datasetExportUrl(ds.id)}>
              Export JSON
            </a>
            <Link to={`/experiments?dataset=${ds.id}`} className="rounded-md px-2.5 py-1 text-xs font-medium text-accent hover:bg-surface-2">
              New experiment →
            </Link>
            <Button size="sm" variant="ghost" onClick={() => setConfirm({ kind: "dataset" })}>
              Delete
            </Button>
          </div>
        }
      >
        <div className="grid grid-cols-2 gap-2 lg:grid-cols-5">
          <StatTile label="Questions" value={s.questions} hint={`version ${ds.version} · ${ds.content_hash?.slice(0, 8) ?? "—"}`} />
          <StatTile label="With expected answer" value={s.with_expected_answer} />
          <StatTile label="With relevance labels" value={s.with_relevance_labels} />
          <StatTile
            label="Should refuse"
            value={(s.by_type.out_of_scope ?? 0) + (s.by_type.insufficient_evidence ?? 0)}
            hint="out of scope + insufficient"
          />
          <StatTile label="Used by experiments" value={ds.experiment_count} hint="snapshots are frozen" />
        </div>
        {Object.keys(s.issues).length > 0 && (
          <p className="mt-3 text-xs text-warning">
            Incomplete ground truth:{" "}
            {Object.entries(s.issues)
              .map(([k, n]) => `${n} × ${ISSUE_LABEL[k] ?? k}`)
              .join(" · ")}
            . The affected metrics are reported as not scorable for those questions — never as 0.
          </p>
        )}
      </Card>

      <div className="flex items-center justify-between">
        <div role="tablist" className="inline-flex rounded-md border border-border bg-surface-2 p-0.5">
          {["questions", "import"].map((p) => (
            <button
              key={p}
              role="tab"
              aria-selected={panel === p}
              onClick={() => setPanel(p)}
              className={`rounded px-3 py-1 text-xs font-medium capitalize ${panel === p ? "bg-surface text-fg shadow-sm" : "text-muted"}`}
            >
              {p === "import" ? "Import CSV / JSON" : `Questions (${ds.questions.length})`}
            </button>
          ))}
        </div>
        {panel === "questions" && (
          <div className="flex items-center gap-2">
            <Select
              aria-label="Filter by type"
              value={typeFilter}
              onChange={setTypeFilter}
              options={[{ value: "", label: "All types" }, ...Object.entries(QUESTION_TYPES).map(([value, label]) => ({ value, label }))]}
            />
            <Button variant="primary" size="sm" className="whitespace-nowrap" onClick={() => setEditing("new")}>
              Add question
            </Button>
          </div>
        )}
      </div>

      {panel === "import" && (
        <Card>
          <ImportPanel datasetId={ds.id} />
        </Card>
      )}

      {panel === "questions" && editing && (
        <Card title={editing === "new" ? "Add question" : "Edit question"}>
          <QuestionForm
            key={editing === "new" ? "new" : editing.id}
            datasetId={ds.id}
            question={editing === "new" ? null : editing}
            documents={usable}
            onDone={() => setEditing(null)}
          />
        </Card>
      )}

      {panel === "questions" &&
        (ds.questions.length === 0 ? (
          <EmptyState title="No questions yet">
            Add questions by hand or import a CSV/JSON file. Expected answers and relevance labels must come from a
            person who checked the documents.
          </EmptyState>
        ) : (
          <Card className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-[11px] uppercase tracking-wide text-muted">
                <tr>
                  <th className="px-3 py-2 font-medium">Question / expected answer</th>
                  <th className="px-3 py-2 font-medium">Type</th>
                  <th className="px-3 py-2 font-medium">Difficulty</th>
                  <th className="px-3 py-2 font-medium">Relevant evidence</th>
                  <th className="px-3 py-2" />
                </tr>
              </thead>
              <tbody>
                {questions.map((q) => (
                  <QuestionRow key={q.id} q={q} docs={docs} onEdit={setEditing} onDelete={(x) => setConfirm({ kind: "question", q: x })} />
                ))}
              </tbody>
            </table>
          </Card>
        ))}

      <ConfirmDialog
        open={Boolean(confirm)}
        title={confirm?.kind === "dataset" ? `Delete dataset “${ds.name}”?` : "Delete this question?"}
        confirmLabel="Delete"
        busy={delQ.isPending || delDs.isPending}
        onCancel={() => setConfirm(null)}
        onConfirm={() => {
          if (confirm.kind === "dataset") {
            delDs.mutate(ds.id, { onSuccess: () => { setConfirm(null); toast.success(`Deleted dataset ${ds.name}`); onDeleted(); } });
          } else {
            delQ.mutate({ datasetId: ds.id, questionId: confirm.q.id }, { onSuccess: () => { setConfirm(null); toast.success("Question deleted"); } });
          }
        }}
      >
        {confirm?.kind === "dataset"
          ? "Datasets used by experiments cannot be deleted (their results keep a frozen copy)."
          : "Existing experiments keep their frozen copy of this question; new experiments will not include it."}
        {(delDs.error || delQ.error) && <ErrorState error={delDs.error ?? delQ.error} />}
      </ConfirmDialog>
    </div>
  );
}

export default function Evaluation() {
  const { data, error, isLoading } = useDatasets();
  const [params, setParams] = useSearchParams();
  const selected = params.get("dataset") ?? data?.[0]?.id ?? null;
  const select = (id) => setParams(id ? { dataset: id } : {});

  return (
    <>
      <PageHeader
        title="Evaluation datasets"
        description="Questions with human-written ground truth: expected answers, relevant pages (graded), difficulty, and questions the system should refuse. Experiments freeze a versioned snapshot of a dataset."
      />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[18rem_1fr]">
        <Card title="Datasets">
          <NewDataset onCreated={select} />
          {isLoading && <Spinner />}
          {error && <ErrorState error={error} />}
          <ul className="mt-3 space-y-1" aria-label="Datasets">
            {data?.map((d) => (
              <li key={d.id}>
                <button
                  onClick={() => select(d.id)}
                  aria-current={d.id === selected}
                  className={`w-full rounded-md px-2.5 py-2 text-left text-sm ${d.id === selected ? "bg-accent/10 text-accent" : "hover:bg-surface-2"}`}
                >
                  <span className="block font-medium">{d.name}</span>
                  <span className="text-xs text-muted">
                    {d.stats.questions} questions · v{d.version} · {formatDate(d.updated_at ?? d.created_at)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          {data?.length === 0 && <p className="mt-3 text-xs text-muted">No datasets yet.</p>}
        </Card>
        <div>
          {selected ? (
            <DatasetDetail key={selected} id={selected} onDeleted={() => select(null)} />
          ) : (
            !isLoading && <EmptyState title="Create a dataset to start">Then add or import questions.</EmptyState>
          )}
        </div>
      </div>
    </>
  );
}
