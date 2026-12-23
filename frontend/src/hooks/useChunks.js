import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

export function useStrategies() {
  return useQuery({ queryKey: ["chunks", "strategies"], queryFn: api.chunkStrategies, staleTime: 60_000 });
}

/**
 * Preview is computed server-side on demand. `applied` is the params snapshot the
 * user ran (null = not run yet), so editing the form doesn't refetch on every keystroke.
 */
export function useChunkPreview(docId, strategy, applied) {
  return useQuery({
    queryKey: ["chunks", "preview", docId, strategy, applied],
    queryFn: () => api.previewChunks(docId, strategy, applied),
    enabled: Boolean(docId && applied),
    retry: false,
    staleTime: Infinity,
  });
}
