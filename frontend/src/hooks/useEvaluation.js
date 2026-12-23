import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";

export const RUN_ACTIVE = new Set(["queued", "running"]);
export const RUN_FINISHED = new Set(["completed", "completed_with_errors"]);

export function useEvaluationOptions() {
  return useQuery({ queryKey: ["evaluation", "options"], queryFn: api.evaluationOptions, staleTime: 60_000 });
}

export function useDatasets() {
  return useQuery({ queryKey: ["datasets"], queryFn: api.datasets });
}

export function useDataset(id) {
  return useQuery({ queryKey: ["datasets", id], queryFn: () => api.dataset(id), enabled: Boolean(id) });
}

/** Mutations that change a dataset refresh both the list and the detail. */
function useDatasetMutation(fn) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["datasets"] }),
  });
}

export const useCreateDataset = () => useDatasetMutation(api.createDataset);
export const useDeleteDataset = () => useDatasetMutation(api.deleteDataset);
export const useSaveQuestion = () =>
  useDatasetMutation(({ datasetId, questionId, body }) =>
    questionId ? api.updateQuestion(datasetId, questionId, body) : api.addQuestion(datasetId, body),
  );
export const useDeleteQuestion = () =>
  useDatasetMutation(({ datasetId, questionId }) => api.deleteQuestion(datasetId, questionId));
export const useImportQuestions = () =>
  useDatasetMutation(({ datasetId, file, dryRun }) => api.importQuestions(datasetId, file, dryRun));

export function useExperiments() {
  return useQuery({
    queryKey: ["experiments"],
    queryFn: api.experiments,
    // Poll while any run is in progress so status and progress stay live.
    refetchInterval: (q) =>
      q.state.data?.some((e) => e.runs.some((r) => RUN_ACTIVE.has(r.status))) ? 2000 : false,
  });
}

function useExperimentMutation(fn) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["experiments"] });
      qc.invalidateQueries({ queryKey: ["runs"] });
      qc.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
}

export const useCreateExperiment = () => useExperimentMutation(api.createExperiment);
export const useCreateRetrievalMatrix = () => useExperimentMutation(api.createRetrievalMatrix);
export const useStartRun = () => useExperimentMutation(api.startRun);
export const useDeleteExperiment = () => useExperimentMutation(api.deleteExperiment);

export function useRuns() {
  return useQuery({
    queryKey: ["runs"],
    queryFn: api.runs,
    refetchInterval: (q) => (q.state.data?.some((r) => RUN_ACTIVE.has(r.status)) ? 2000 : false),
  });
}

export function useRun(id) {
  return useQuery({
    queryKey: ["runs", id],
    queryFn: () => api.run(id),
    enabled: Boolean(id),
    refetchInterval: (q) => (RUN_ACTIVE.has(q.state.data?.status) ? 2000 : false),
  });
}

export function useRunResults(id, enabled = true) {
  return useQuery({ queryKey: ["runs", id, "results"], queryFn: () => api.runResults(id), enabled: Boolean(id) && enabled });
}

export function useRunResult(runId, resultId) {
  return useQuery({
    queryKey: ["runs", runId, "results", resultId],
    queryFn: () => api.runResult(runId, resultId),
    enabled: Boolean(runId && resultId),
  });
}

export function useComparison(runIds, baseline) {
  return useQuery({
    queryKey: ["compare", runIds, baseline],
    queryFn: () => api.compare({ run_ids: runIds, baseline_run_id: baseline || null }),
    enabled: runIds.length >= 2,
    retry: false,
  });
}
