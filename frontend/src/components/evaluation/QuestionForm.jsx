import { useState } from "react";
import { Button, Field, Select, TextInput } from "../ui/controls";
import { ErrorState } from "../ui/primitives";
import { useSaveQuestion } from "../../hooks/useEvaluation";
import { QUESTION_TYPES } from "../../lib/metrics";
import { formatPageList, toBody } from "../../lib/questionForm";

const blankRef = () => ({ document_id: "", pages: "", grade: 1 });

function initialState(q) {
  return {
    question: q?.question ?? "",
    external_id: q?.external_id ?? "",
    expected_answer: q?.expected_answer ?? "",
    question_type: q?.question_type ?? "answerable",
    difficulty: q?.difficulty ?? "",
    category: q?.category ?? "",
    relevant: q?.relevant?.length
      ? q.relevant.map((r) => ({ document_id: r.document_id, pages: formatPageList(r.pages), grade: r.grade ?? 1 }))
      : [],
    chunks: Object.entries(q?.relevant_chunks ?? {})
      .map(([id, g]) => `${id}:${g}`)
      .join("\n"),
  };
}

export default function QuestionForm({ datasetId, question, documents, onDone }) {
  const [s, setS] = useState(() => initialState(question));
  const [localError, setLocalError] = useState(null);
  const save = useSaveQuestion();
  const set = (patch) => setS((prev) => ({ ...prev, ...patch }));
  const setRef = (i, patch) => set({ relevant: s.relevant.map((r, j) => (j === i ? { ...r, ...patch } : r)) });
  const outOfScope = s.question_type === "out_of_scope";
  const expectsRefusal = outOfScope || s.question_type === "insufficient_evidence";
  const docOptions = [{ value: "", label: "Choose a document…" }, ...documents.map((d) => ({ value: d.id, label: d.filename }))];

  const submit = (e) => {
    e.preventDefault();
    const { body, error } = toBody(s);
    setLocalError(error ?? null);
    if (error) return;
    save.mutate({ datasetId, questionId: question?.id, body }, { onSuccess: () => onDone?.() });
  };

  const serverErrors = save.error?.details?.errors;
  return (
    <form onSubmit={submit} className="space-y-3" aria-label={question ? "Edit question" : "Add question"}>
      <Field label="Question" htmlFor="q-text">
        <textarea
          id="q-text"
          required
          rows={2}
          className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm focus:border-accent focus:outline-none"
          value={s.question}
          onChange={(e) => set({ question: e.target.value })}
        />
      </Field>
      <div className="grid gap-3 sm:grid-cols-3">
        <Field label="Type">
          <Select
            aria-label="Question type"
            value={s.question_type}
            onChange={(v) => set({ question_type: v })}
            options={Object.entries(QUESTION_TYPES).map(([value, label]) => ({ value, label }))}
          />
        </Field>
        <Field label="Difficulty">
          <Select
            aria-label="Difficulty"
            value={s.difficulty}
            onChange={(v) => set({ difficulty: v })}
            options={[
              { value: "", label: "Not set" },
              { value: "easy", label: "Easy" },
              { value: "medium", label: "Medium" },
              { value: "hard", label: "Hard" },
            ]}
          />
        </Field>
        <Field label="ID (optional)">
          <TextInput aria-label="External ID" value={s.external_id} onChange={(v) => set({ external_id: v })} />
        </Field>
      </div>
      <Field
        label="Expected answer (human-written ground truth)"
        hint={
          expectsRefusal
            ? "Optional: the expected behaviour is a refusal."
            : "Needed for answer correctness and context precision/recall. Never paste an LLM answer here unverified."
        }
        htmlFor="q-answer"
      >
        <textarea
          id="q-answer"
          rows={2}
          className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 text-sm focus:border-accent focus:outline-none"
          value={s.expected_answer}
          onChange={(e) => set({ expected_answer: e.target.value })}
        />
      </Field>

      {!outOfScope && (
        <fieldset className="space-y-2">
          <legend className="text-xs font-medium text-muted">
            Relevant evidence (pages; grade 1 = partially, 3 = fully relevant)
          </legend>
          {s.relevant.map((r, i) => (
            <div key={i} className="grid grid-cols-[1fr_7rem_5rem_auto] items-end gap-2">
              <Select aria-label={`Relevant document ${i + 1}`} value={r.document_id} onChange={(v) => setRef(i, { document_id: v })} options={docOptions} />
              <TextInput aria-label={`Pages ${i + 1}`} placeholder="all pages" value={r.pages} onChange={(v) => setRef(i, { pages: v })} />
              <Select
                aria-label={`Grade ${i + 1}`}
                value={String(r.grade)}
                onChange={(v) => setRef(i, { grade: Number(v) })}
                options={[1, 2, 3].map((g) => ({ value: String(g), label: `grade ${g}` }))}
              />
              <Button size="sm" variant="ghost" onClick={() => set({ relevant: s.relevant.filter((_, j) => j !== i) })}>
                Remove
              </Button>
            </div>
          ))}
          <Button size="sm" onClick={() => set({ relevant: [...s.relevant, blankRef()] })}>
            Add relevant document
          </Button>
          <details className="text-xs">
            <summary className="cursor-pointer text-muted">Chunk-level labels (advanced)</summary>
            <p className="my-1 text-muted">
              One <code>chunk_id:grade</code> per line (from the Chunk Explorer). Chunk ids belong to one chunking
              configuration and are only used for indexes built with it.
            </p>
            <textarea
              aria-label="Relevant chunk ids"
              rows={2}
              className="w-full rounded-md border border-border bg-surface px-2.5 py-1.5 font-mono text-xs"
              value={s.chunks}
              onChange={(e) => set({ chunks: e.target.value })}
            />
          </details>
        </fieldset>
      )}

      {localError && <p className="text-sm text-danger">{localError}</p>}
      {save.error && (
        <div>
          <ErrorState error={save.error} />
          {serverErrors && (
            <ul className="mt-1 list-disc pl-5 text-xs text-danger">
              {serverErrors.map((m) => (
                <li key={m}>{m}</li>
              ))}
            </ul>
          )}
        </div>
      )}
      <div className="flex justify-end gap-2">
        {onDone && (
          <Button variant="ghost" onClick={onDone}>
            Cancel
          </Button>
        )}
        <Button type="submit" variant="primary" disabled={save.isPending}>
          {save.isPending ? "Saving…" : question ? "Save question" : "Add question"}
        </Button>
      </div>
    </form>
  );
}
