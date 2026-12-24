// Fixed order -> fixed color slot. Color follows the strategy, never its rank.
export const STRATEGY_ORDER = ["fixed", "large", "semantic"];

export const STRATEGY_COLOR = {
  fixed: "var(--color-series-1)",
  large: "var(--color-series-2)",
  semantic: "var(--color-series-3)",
};

/** Strips UI-only keys before sending params to the API. */
export function toApiParams(value) {
  const { _separatorsText, ...rest } = value;
  return rest;
}

/** Shared histogram bins so the three columns are directly comparable. */
export function buildBins(previews, binCount = 12) {
  const sizes = previews.flatMap((p) => p?.chunks.map((c) => c.char_count) ?? []);
  if (!sizes.length) return null;
  const lo = 0;
  const hi = Math.max(...sizes);
  const width = Math.max(1, Math.ceil((hi - lo + 1) / binCount));
  return { lo, width, count: binCount };
}

export function histogram(chunks, bins) {
  const out = Array.from({ length: bins.count }, (_, i) => ({
    start: bins.lo + i * bins.width,
    end: bins.lo + (i + 1) * bins.width - 1,
    count: 0,
  }));
  for (const c of chunks) {
    const i = Math.min(bins.count - 1, Math.floor((c.char_count - bins.lo) / bins.width));
    out[i].count += 1;
  }
  return out;
}
