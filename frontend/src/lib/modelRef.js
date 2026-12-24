/** Splits "provider/model" at the first slash (model names may contain slashes themselves). */
export function splitRef(ref) {
  if (!ref) return { provider: null, model: null };
  const i = ref.indexOf("/");
  return { provider: ref.slice(0, i), model: ref.slice(i + 1) };
}
