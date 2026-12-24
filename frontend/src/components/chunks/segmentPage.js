/** Splits one page's text into context / chunk / overlap segments for highlighting. */
export function segmentPage(page, chunk, prev, next) {
  const ps = page.char_start;
  const pe = page.char_end;
  const cuts = new Set([ps, pe]);
  for (const x of [chunk.char_start, chunk.char_end, prev?.char_end, next?.char_start]) {
    if (x != null && x > ps && x < pe) cuts.add(x);
  }
  const points = [...cuts].sort((a, b) => a - b);
  const segs = [];
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    const inChunk = a >= chunk.char_start && b <= chunk.char_end;
    const overlap = inChunk && ((prev && a < prev.char_end) || (next && b > next.char_start));
    segs.push({ text: page.clean_text.slice(a - ps, b - ps), kind: inChunk ? (overlap ? "overlap" : "chunk") : "context" });
  }
  return segs;
}
