import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

export function useHealth() {
  return useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 30_000,
    retry: false,
  });
}

export function useModelCatalog() {
  return useQuery({ queryKey: ["config", "models"], queryFn: api.modelCatalog, staleTime: 300_000 });
}
