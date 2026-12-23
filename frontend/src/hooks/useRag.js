import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";

export function useRagOptions() {
  return useQuery({ queryKey: ["rag", "options"], queryFn: api.ragOptions, staleTime: 60_000 });
}

/** ``documentsIndexed`` (from the polled index list) is part of the key: when a document is
 *  added to or removed from the index, its document list is fetched again. */
export function useIndexDetail(indexId, documentsIndexed) {
  return useQuery({
    queryKey: ["indexes", "detail", indexId, documentsIndexed],
    queryFn: () => api.index(indexId),
    enabled: Boolean(indexId),
    // While refetching after a count change, keep showing this index's list (never another index's).
    placeholderData: (prev, prevQuery) => (prevQuery?.queryKey[2] === indexId ? prev : undefined),
    refetchOnWindowFocus: true,
  });
}

export function useChatSessions() {
  return useQuery({ queryKey: ["chat", "sessions"], queryFn: api.chatSessions });
}

export function useChatSession(id) {
  return useQuery({ queryKey: ["chat", "session", id], queryFn: () => api.chatSession(id), enabled: Boolean(id) });
}

/** Sends a question in a session, creating the session on first use. */
export function useSendMessage() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async ({ sessionId, body }) => {
      const id = sessionId ?? (await api.createChat({ index_id: body.index_id })).id;
      const turn = await api.sendChatMessage(id, body);
      return { sessionId: id, turn };
    },
    onSuccess: ({ sessionId }) => {
      qc.invalidateQueries({ queryKey: ["chat", "session", sessionId] });
      qc.invalidateQueries({ queryKey: ["chat", "sessions"] });
    },
  });
}

export function useSearch() {
  return useMutation({ mutationFn: api.search });
}

export function useDeleteChat() {
  const qc = useQueryClient();
  return useMutation({ mutationFn: api.deleteChat, onSettled: () => qc.invalidateQueries({ queryKey: ["chat"] }) });
}

/** Catalog entries of available providers -> Select options ("provider/model"). */
export function availableModelOptions(statuses = []) {
  return statuses
    .filter((p) => p.available)
    .flatMap((p) => p.models.map((m) => ({ value: `${p.provider}/${m.model}`, label: m.label ?? m.model })));
}

export function splitRef(ref) {
  if (!ref) return { provider: null, model: null };
  const i = ref.indexOf("/");
  return { provider: ref.slice(0, i), model: ref.slice(i + 1) };
}
