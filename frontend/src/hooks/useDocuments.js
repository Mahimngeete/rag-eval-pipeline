import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";

export const IN_PROGRESS = new Set(["uploaded", "processing"]);
export const USABLE = new Set(["processed", "processed_with_warnings"]);

/** Poll while anything is still being processed; stop once everything settles. */
const pollWhileProcessing = (isBusy) => (query) => (isBusy(query.state.data) ? 1500 : false);

export function useDocuments() {
  return useQuery({
    queryKey: ["documents"],
    queryFn: api.documents,
    refetchInterval: pollWhileProcessing((docs) =>
      docs?.some((d) => IN_PROGRESS.has(d.status) || d.indexing?.in_progress > 0),
    ),
  });
}

export function useDocument(id) {
  return useQuery({
    queryKey: ["documents", id],
    queryFn: () => api.document(id),
    enabled: Boolean(id),
    refetchInterval: pollWhileProcessing((d) => d && IN_PROGRESS.has(d.status)),
  });
}

export function usePages(id, { includeRaw = false, enabled = true } = {}) {
  return useQuery({
    queryKey: ["documents", id, "pages", includeRaw],
    queryFn: () => api.pages(id, includeRaw),
    enabled: Boolean(id) && enabled,
  });
}

export function useUploadLimits() {
  return useQuery({ queryKey: ["config", "upload"], queryFn: api.uploadLimits, staleTime: Infinity });
}

function useInvalidateDocuments() {
  const qc = useQueryClient();
  return () => {
    qc.invalidateQueries({ queryKey: ["documents"] });
    qc.invalidateQueries({ queryKey: ["indexes"] }); // reprocessing purges a document's vectors
  };
}

export function useUpload() {
  const invalidate = useInvalidateDocuments();
  return useMutation({
    mutationFn: ({ files, onProgress }) => api.uploadDocuments(files, onProgress),
    onSettled: invalidate,
  });
}

export function useReprocess() {
  const invalidate = useInvalidateDocuments();
  return useMutation({ mutationFn: api.reprocessDocument, onSettled: invalidate });
}

export function useDeleteDocument() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteDocument,
    onSuccess: (_r, id) => qc.removeQueries({ queryKey: ["documents", id] }),
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ["documents"], exact: true });
      qc.invalidateQueries({ queryKey: ["indexes"] });
    },
  });
}
