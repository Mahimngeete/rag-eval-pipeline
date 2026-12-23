import { Field, NumberInput, Select, TextInput } from "../ui/controls";

/** Escape separators for editing: newline -> \n, tab -> \t, so they are visible. */
const show = (s) => JSON.stringify(s);
function parseSeparators(text) {
  try {
    const v = JSON.parse(text);
    return Array.isArray(v) && v.length && v.every((x) => typeof x === "string") ? v : null;
  } catch {
    return null;
  }
}

function RecursiveFields({ value, onChange, schema }) {
  const props = schema?.properties ?? {};
  const set = (k) => (v) => onChange({ ...value, [k]: v });
  const sepText = value._separatorsText ?? show(value.separators ?? []);
  const sepValid = parseSeparators(sepText) !== null;
  return (
    <div className="grid grid-cols-2 gap-3">
      <Field label="Chunk size (chars)" hint={`${props.chunk_size?.minimum ?? ""}–${props.chunk_size?.maximum ?? ""}`}>
        <NumberInput value={value.chunk_size} onChange={set("chunk_size")} min={props.chunk_size?.minimum} max={props.chunk_size?.maximum} />
      </Field>
      <Field label="Overlap (chars)" hint="must be smaller than chunk size">
        <NumberInput value={value.chunk_overlap} onChange={set("chunk_overlap")} min={0} max={props.chunk_overlap?.maximum} />
      </Field>
      <div className="col-span-2">
        <Field label="Separators (JSON list, tried in order)" hint={sepValid ? undefined : "Enter a JSON list of strings"}>
          <TextInput
            value={sepText}
            onChange={(t) => {
              const parsed = parseSeparators(t);
              onChange({ ...value, _separatorsText: t, ...(parsed ? { separators: parsed } : {}) });
            }}
            aria-invalid={!sepValid}
            className={`w-full rounded-md border bg-surface px-2.5 py-1.5 font-mono text-xs ${sepValid ? "border-border" : "border-danger"}`}
          />
        </Field>
      </div>
    </div>
  );
}

function SemanticFields({ value, onChange, embeddingOptions }) {
  const set = (k) => (v) => onChange({ ...value, [k]: v });
  const embKey = `${value.embedding?.provider}/${value.embedding?.model}`;
  return (
    <div className="grid grid-cols-2 gap-3">
      <div className="col-span-2">
        <Field label="Embedding model">
          <Select
            value={embKey}
            onChange={(k) => {
              const [provider, ...rest] = k.split("/");
              onChange({ ...value, embedding: { provider, model: rest.join("/") } });
            }}
            options={embeddingOptions}
          />
        </Field>
      </div>
      <Field label="Breakpoint threshold">
        <Select
          value={value.breakpoint_threshold_type}
          onChange={set("breakpoint_threshold_type")}
          options={[
            { value: "percentile", label: "Percentile" },
            { value: "standard_deviation", label: "Std. deviation" },
            { value: "interquartile", label: "Interquartile" },
          ]}
        />
      </Field>
      <Field label={value.breakpoint_threshold_type === "percentile" ? "Percentile (0–100)" : "Multiplier"}>
        <NumberInput value={value.breakpoint_threshold_amount} onChange={set("breakpoint_threshold_amount")} min={0} step={0.5} />
      </Field>
      <Field label="Sentence buffer" hint="neighbours per embedding">
        <NumberInput value={value.buffer_size} onChange={set("buffer_size")} min={0} max={5} />
      </Field>
      <Field label="Min / max chunk chars">
        <div className="flex gap-2">
          <NumberInput value={value.min_chunk_chars} onChange={set("min_chunk_chars")} min={0} aria-label="Minimum chunk characters" />
          <NumberInput value={value.max_chunk_chars} onChange={set("max_chunk_chars")} min={200} aria-label="Maximum chunk characters" />
        </div>
      </Field>
    </div>
  );
}

/** Strips UI-only keys before sending params to the API. */
export function toApiParams(value) {
  const { _separatorsText, ...rest } = value;
  return rest;
}

export default function StrategyConfig({ strategy, value, onChange, embeddingOptions }) {
  if (!strategy.available) {
    return (
      <p className="rounded-md border border-dashed border-border px-3 py-3 text-xs text-muted">{strategy.unavailable_reason}</p>
    );
  }
  return strategy.name === "semantic" ? (
    <SemanticFields value={value} onChange={onChange} embeddingOptions={embeddingOptions} />
  ) : (
    <RecursiveFields value={value} onChange={onChange} schema={strategy.schema} />
  );
}
