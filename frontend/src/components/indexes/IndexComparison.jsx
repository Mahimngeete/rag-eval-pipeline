import { useState } from "react";
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Button, ConfirmDialog } from "../ui/controls";
import { Card, EmptyState, ErrorState, Spinner } from "../ui/primitives";
import { useDeleteIndex, useIndexes } from "../../hooks/useIndexes";
import { formatNumber } from "../../lib/format";
import { useToast } from "../../hooks/useToast";

const shortModel = (i) => `${i.embedding_model.split("/").pop()} · ${i.chunking_strategy}`;

function SpeedTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs shadow-sm">
      <p className="font-medium text-fg">{d.embedding_provider} / {d.embedding_model}</p>
      <p className="text-muted">
        {d.chunking_strategy} chunking · {d.embedding_dimension}d
      </p>
      <p className="mt-1 text-fg">
        {formatNumber(d.embed_ms_per_chunk, 2)} ms per chunk · {formatNumber(d.chunks_indexed)} chunks
      </p>
    </div>
  );
}

/**
 * Single measure (embedding latency per chunk), one bar per index. One series ->
 * one hue, no legend; every bar carries its value label.
 */
function SpeedChart({ data }) {
  const rows = data.filter((i) => i.embed_ms_per_chunk != null).map((i) => ({ ...i, name: shortModel(i) }));
  if (rows.length < 2) return null;
  return (
    <figure aria-label="Embedding time per chunk by index" className="mb-4">
      <figcaption className="mb-1 text-xs text-muted">Embedding time per chunk actually computed by the model (ms, lower is faster; model loading and cache hits excluded)</figcaption>
      <ResponsiveContainer width="100%" height={Math.max(90, rows.length * 34)}>
        <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 56, bottom: 0, left: 0 }} barCategoryGap={6}>
          <CartesianGrid horizontal={false} stroke="var(--color-border)" strokeOpacity={0.6} />
          <XAxis type="number" tick={{ fontSize: 10, fill: "var(--color-muted)" }} tickLine={false} axisLine={false} />
          <YAxis
            type="category"
            dataKey="name"
            width={190}
            tick={{ fontSize: 11, fill: "var(--color-fg)" }}
            tickLine={false}
            axisLine={{ stroke: "var(--color-border)" }}
          />
          <Tooltip content={<SpeedTooltip />} cursor={{ fill: "var(--color-surface-2)" }} />
          <Bar dataKey="embed_ms_per_chunk" fill="var(--color-series-1)" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            <LabelList
              dataKey="embed_ms_per_chunk"
              position="right"
              formatter={(v) => `${formatNumber(v, 2)} ms`}
              style={{ fontSize: 11, fill: "var(--color-muted)" }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </figure>
  );
}

export default function IndexComparison() {
  const { data, error, isLoading } = useIndexes();
  const del = useDeleteIndex();
  const toast = useToast();
  const [pending, setPending] = useState(null);

  return (
    <Card title={`Vector indexes${data ? ` · ${data.length}` : ""}`}>
      {isLoading && <Spinner />}
      {error && <ErrorState error={error} />}
      {data?.length === 0 && (
        <EmptyState title="No vector indexes yet">
          Open a document and index it with an embedding model. Each chunking × embedding × distance configuration gets
          its own reusable collection.
        </EmptyState>
      )}
      {data?.length > 0 && (
        <>
          <SpeedChart data={data} />
          <div className="-mx-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs uppercase tracking-wide text-muted">
                <tr>
                  {["Embedding model", "Dim", "Chunking", "Distance", "Docs", "Chunks", "Vectors", "ms / chunk", "Cache hits", ""].map(
                    (h) => (
                      <th key={h} className="px-4 py-2 font-medium">
                        {h}
                      </th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {data.map((i) => {
                  const lookups = i.cache_hits + i.cache_misses;
                  const consistent = i.vectors_in_store === i.chunks_indexed;
                  return (
                    <tr key={i.index_id} className="border-t border-border">
                      <td className="px-4 py-2.5">
                        <p className="font-medium">{i.embedding_model}</p>
                        <p className="font-mono text-xs text-muted">{i.embedding_provider} · {i.index_id}</p>
                      </td>
                      <td className="px-4 py-2.5 font-mono">{i.embedding_dimension}</td>
                      <td className="px-4 py-2.5">
                        <p>{i.chunking_strategy}</p>
                        {i.chunking_params.chunk_size && (
                          <p className="font-mono text-xs text-muted">
                            {i.chunking_params.chunk_size}/{i.chunking_params.chunk_overlap}
                          </p>
                        )}
                      </td>
                      <td className="px-4 py-2.5">{i.distance_metric}</td>
                      <td className="px-4 py-2.5">
                        {i.documents_indexed}
                        {i.documents_in_progress > 0 && <span className="ml-1 text-xs text-accent">+{i.documents_in_progress} running</span>}
                        {i.documents_failed > 0 && <span className="ml-1 text-xs text-danger">{i.documents_failed} failed</span>}
                      </td>
                      <td className="px-4 py-2.5 font-mono">{formatNumber(i.chunks_indexed)}</td>
                      <td className={`px-4 py-2.5 font-mono ${consistent ? "" : "text-danger"}`} title={consistent ? undefined : "Vector count differs from indexed chunks"}>
                        {formatNumber(i.vectors_in_store)}
                      </td>
                      <td className="px-4 py-2.5 font-mono">{formatNumber(i.embed_ms_per_chunk, 2)}</td>
                      <td className="px-4 py-2.5 font-mono text-xs">{lookups ? `${i.cache_hits} / ${lookups}` : "—"}</td>
                      <td className="px-4 py-2.5 text-right">
                        <Button size="sm" variant="ghost" disabled={i.documents_in_progress > 0} onClick={() => setPending(i)}>
                          Drop
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {del.isError && <div className="mt-3"><ErrorState error={del.error} /></div>}
        </>
      )}
      <ConfirmDialog
        open={Boolean(pending)}
        title="Drop vector index?"
        confirmLabel="Drop index"
        busy={del.isPending}
        onCancel={() => setPending(null)}
        onConfirm={() =>
          del.mutate(pending.index_id, {
            onSuccess: () => toast.success("Vector index dropped"),
            onSettled: () => setPending(null),
          })
        }
      >
        The Chroma collection for <strong className="text-fg">{pending?.embedding_model}</strong> ({pending?.chunking_strategy}{" "}
        chunking) and its {formatNumber(pending?.vectors_in_store)} vectors are deleted. Documents and chunks are kept, and
        cached embeddings make re-indexing fast.
      </ConfirmDialog>
    </Card>
  );
}
