import { useState } from "react";
import { useResetSettings, useUpdateSettings } from "../../hooks/useSettings";
import { useToast } from "../../hooks/useToast";
import { changesBySection, fieldId, fromInput, getPath, same, toInput } from "../../lib/settingsFields";
import { Button, ConfirmDialog, Field, NumberInput, Select, TextInput } from "../ui/controls";
import { Badge, Card } from "../ui/primitives";

function current(settings, f) {
  return getPath(settings.sections[f.section].values, f.key);
}

function fileDefault(settings, f) {
  return getPath(settings.sections[f.section].file_defaults, f.key);
}

function Input({ field, value, onChange, id }) {
  const describedBy = `${id}-hint`;
  if (field.type === "select") {
    return <Select id={id} value={value} onChange={onChange} options={field.options} aria-describedby={describedBy} />;
  }
  if (field.type === "bool") {
    return (
      <input
        id={id}
        type="checkbox"
        className="h-4 w-4 accent-[var(--color-accent)]"
        checked={Boolean(value)}
        onChange={(e) => onChange(e.target.checked)}
        aria-describedby={describedBy}
      />
    );
  }
  if (field.type === "number") {
    return (
      <NumberInput
        id={id}
        value={value}
        onChange={onChange}
        min={field.min}
        max={field.max}
        step={field.step ?? 1}
        placeholder={field.nullable ? "off" : undefined}
        aria-describedby={describedBy}
      />
    );
  }
  return <TextInput id={id} value={value} onChange={onChange} aria-describedby={describedBy} spellCheck={false} />;
}

/**
 * Edits fields of one or more settings sections. Only the user's edits are kept in state
 * (displayed value = edit ?? server value), so server updates show without syncing effects.
 * ``confirm(changes)`` may return a message that must be confirmed before saving.
 */
export default function SettingsCard({ title, settings, fields, groups, children, confirm, description, actions }) {
  const [inputs, setInputs] = useState({}); // fieldId -> raw input
  const [pending, setPending] = useState(null); // { kind: "save" | "reset", message }
  const update = useUpdateSettings();
  const reset = useResetSettings();
  const toast = useToast();
  const allFields = fields ?? groups.flatMap(([, fs]) => fs);

  const parsed = {};
  const errors = {};
  for (const f of allFields) {
    const id = fieldId(f);
    if (!(id in inputs)) continue;
    const r = fromInput(f, inputs[id]);
    if (r.error) errors[id] = r.error;
    else if (!same(r.value, current(settings, f))) parsed[id] = r.value;
  }
  const dirty = Object.keys(parsed).length > 0;
  const invalid = Object.keys(errors).length > 0;
  const overridden = allFields.filter((f) => !same(current(settings, f), fileDefault(settings, f)));
  const busy = update.isPending || reset.isPending;

  async function apply(changes, successMessage) {
    try {
      for (const [section, values] of Object.entries(changes)) {
        await update.mutateAsync({ section, values });
      }
      setInputs({});
      toast.success(successMessage);
    } catch (err) {
      toast.error(err);
    }
  }

  function save() {
    const changes = changesBySection(allFields, parsed);
    const message = confirm?.(changes);
    if (message) setPending({ kind: "save", message, changes });
    else apply(changes, `${title} saved`);
  }

  function resetToFile() {
    const defaults = {};
    for (const f of overridden) defaults[fieldId(f)] = fileDefault(settings, f);
    apply(changesBySection(allFields, defaults), `${title} reset to the configuration file defaults`);
  }

  const renderField = (f) => {
    const id = fieldId(f);
    const domId = `setting-${id.replace(/[:.]/g, "-")}`;
    const value = id in inputs ? inputs[id] : toInput(f, current(settings, f));
    const isOverridden = !same(current(settings, f), fileDefault(settings, f));
    const hint = errors[id] ? (
      <span className="text-danger">{errors[id]}</span>
    ) : (
      <>
        {f.hint}
        {isOverridden && (
          <span className="block">
            Changed from file default <code className="font-mono">{JSON.stringify(fileDefault(settings, f))}</code>
          </span>
        )}
      </>
    );
    return (
      <div key={id} className={f.wide ? "sm:col-span-2" : ""}>
        <Field label={f.label} htmlFor={domId}>
          <Input field={f} id={domId} value={value} onChange={(v) => setInputs((s) => ({ ...s, [id]: v }))} />
        </Field>
        <span id={`${domId}-hint`} className="mt-1 block text-[11px] text-muted">
          {hint}
        </span>
      </div>
    );
  };

  return (
    <Card
      title={title}
      actions={
        <span className="flex items-center gap-2">
          {actions}
          {overridden.length > 0 && <Badge tone="accent">{overridden.length} changed from file</Badge>}
        </span>
      }
    >
      {description && <p className="mb-3 text-xs text-muted">{description}</p>}
      {children}
      {fields && <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">{fields.map(renderField)}</div>}
      {groups?.map(([label, fs]) => (
        <fieldset key={label} className="mt-4 first:mt-0">
          <legend className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">{label}</legend>
          <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">{fs.map(renderField)}</div>
        </fieldset>
      ))}
      <div className="mt-4 flex flex-wrap items-center justify-end gap-2 border-t border-border pt-3">
        {dirty && <span className="mr-auto text-xs text-muted">Unsaved changes</span>}
        <Button variant="ghost" size="sm" disabled={busy || !overridden.length} onClick={() => setPending({ kind: "reset" })}>
          Reset to file defaults
        </Button>
        <Button variant="ghost" size="sm" disabled={busy || !Object.keys(inputs).length} onClick={() => setInputs({})}>
          Discard
        </Button>
        <Button variant="primary" size="sm" disabled={busy || !dirty || invalid} onClick={save}>
          {update.isPending ? "Saving…" : "Save"}
        </Button>
      </div>
      <ConfirmDialog
        open={pending?.kind === "reset"}
        title={`Reset ${title.toLowerCase()}?`}
        confirmLabel="Reset"
        busy={busy}
        onCancel={() => setPending(null)}
        onConfirm={() => {
          setPending(null);
          resetToFile();
        }}
      >
        {overridden.length} value(s) go back to the defaults in <code className="font-mono">configs/*.yaml</code>. Existing
        experiments keep the settings they were created with.
      </ConfirmDialog>
      <ConfirmDialog
        open={pending?.kind === "save"}
        title="Confirm this change"
        confirmLabel="Save anyway"
        busy={busy}
        onCancel={() => setPending(null)}
        onConfirm={() => {
          const changes = pending.changes;
          setPending(null);
          apply(changes, `${title} saved`);
        }}
      >
        {pending?.message}
      </ConfirmDialog>
    </Card>
  );
}
