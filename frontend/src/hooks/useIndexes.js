import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";

export const INDEX_ACTIVE = new Set(["queued", "indexing"]);

export function useEmbeddingProviders() {
  return useQuery({ queryKey: ["embeddings", "providers"], queryFn: api.embeddingProviders, staleTime: 60_000 });
}

/** Catalog models whose provider is actually usable on this backend, as Select options. */
export function useAvailableEmbeddingOptions() {
  const q = useEmbeddingProviders();
  const options = (q.data?.providers ?? [])
    .filter((p) => p.available)
    .flatMap((p) =>
      p.models.map((m) => ({
        value: `${p.provider}/${m.model}`,
        label: `${m.label ?? m.model}${m.dimension ? ` · ${m.dimension}d` : ""}`,
      })),
    );
  return { ...q, options };
}

export function splitModelKey(key) {
  const [provider, ...rest] = key.split("/");
  return { provider, model: rest.join("/") };
}

export function useDocumentIndexes(docId) {
  const qc = useQueryClient();
  return useQuery({
    queryKey: ["indexes", "document", docId],
    queryFn: async () => {
      const prev = qc.getQueryData(["indexes", "document", docId]);
      const entries = await api.documentIndexes(docId);
      // An entry just finished: refresh the index list (Playground, experiments) and documents.
      const wasActive = prev?.some((e) => INDEX_ACTIVE.has(e.status));
      if (wasActive && !entries.some((e) => INDEX_ACTIVE.has(e.status))) {
        qc.invalidateQueries({ queryKey: ["indexes", "all"] });
        qc.invalidateQueries({ queryKey: ["documents"] });
      }
      return entries;
    },
    enabled: Boolean(docId),
    refetchInterval: (q) => (q.state.data?.some((e) => INDEX_ACTIVE.has(e.status)) ? 1500 : false),
  });
}

export function useIndexes() {
  return useQuery({
    queryKey: ["indexes", "all"],
    queryFn: api.indexes,
    refetchOnWindowFocus: true, // e.g. a document indexed in another tab
    refetchInterval: (q) => (q.state.data?.some((i) => i.documents_in_progress > 0) ? 2000 : false),
  });
}

export function useIndexDocument(docId) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body) => api.indexDocument(docId, body),
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ["indexes"] });
      qc.invalidateQueries({ queryKey: ["documents"] }); // per-document "searchable" status
    },
  });
}

export function useDeleteIndex() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteIndex,
    onSettled: () => qc.invalidateQueries({ queryKey: ["indexes"] }),
  });
}
