import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";

export function useOverview() {
  return useQuery({ queryKey: ["overview"], queryFn: api.overview, refetchInterval: 30_000 });
}

export function useProviders() {
  return useQuery({ queryKey: ["providers"], queryFn: api.providers });
}

export function useCheckProvider() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (provider) => api.checkProvider(provider),
    onSettled: () => qc.invalidateQueries({ queryKey: ["providers"] }),
  });
}

export function useVerifyModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ provider, kind, model }) => api.verifyModel(provider, kind, model),
    onSettled: () => qc.invalidateQueries({ queryKey: ["providers"] }),
  });
}

export function useSettings() {
  return useQuery({ queryKey: ["settings"], queryFn: api.settings });
}

// Defaults feed the Playground, Chunk Explorer, indexing and experiment forms: refresh them.
const DEPENDENT = [["settings"], ["rag", "options"], ["chunks", "strategies"], ["evaluation", "options"], ["config", "models"]];

function useSettingsMutation(fn) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: (data) => {
      qc.setQueryData(["settings"], data);
      for (const key of DEPENDENT.slice(1)) qc.invalidateQueries({ queryKey: key });
    },
  });
}

export const useUpdateSettings = () => useSettingsMutation(({ section, values }) => api.updateSettings(section, values));
export const useResetSettings = () => useSettingsMutation((section) => api.resetSettings(section));
