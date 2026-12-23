import { useContext } from "react";
import { ToastContext } from "../context/toastContext";

/** toast.success(msg) / toast.error(msg | ApiError). Falls back to a no-op outside the provider. */
export function useToast() {
  return useContext(ToastContext) ?? NOOP;
}

const NOOP = { success: () => {}, error: () => {}, info: () => {} };
