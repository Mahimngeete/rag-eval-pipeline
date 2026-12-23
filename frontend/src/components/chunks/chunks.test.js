import { describe, expect, it } from "vitest";
import { segmentPage } from "./SourcePreview";
import { buildBins, histogram } from "./strategyMeta";

// Joined text: page 1 = [0, 10), separator at 10, page 2 = [11, 21)
const page1 = { page_number: 1, char_start: 0, char_end: 10, clean_text: "0123456789" };
const page2 = { page_number: 2, char_start: 11, char_end: 21, clean_text: "abcdefghij" };

const join = (segs) => segs.map((s) => `${s.kind}:${s.text}`);

describe("segmentPage (chunk highlighting)", () => {
  it("highlights exactly the chunk range inside a page", () => {
    const chunk = { char_start: 3, char_end: 7 };
    expect(join(segmentPage(page1, chunk))).toEqual(["context:012", "chunk:3456", "context:789"]);
  });

  it("splits a multi-page chunk correctly across both pages", () => {
    const chunk = { char_start: 6, char_end: 15 };
    expect(join(segmentPage(page1, chunk))).toEqual(["context:012345", "chunk:6789"]);
    expect(join(segmentPage(page2, chunk))).toEqual(["chunk:abcd", "context:efghij"]);
  });

  it("marks overlap with previous and next chunks", () => {
    const prev = { char_start: 0, char_end: 4 };
    const chunk = { char_start: 2, char_end: 9 };
    const next = { char_start: 7, char_end: 10 };
    expect(join(segmentPage(page1, chunk, prev, next))).toEqual([
      "context:01",
      "overlap:23",
      "chunk:456",
      "overlap:78",
      "context:9",
    ]);
  });
});

describe("shared histogram bins", () => {
  it("bins every chunk exactly once using a common domain", () => {
    const a = { chunks: [{ char_count: 10 }, { char_count: 100 }] };
    const b = { chunks: [{ char_count: 50 }, { char_count: 240 }, { char_count: 239 }] };
    const bins = buildBins([a, b], 4);
    expect(bins).toEqual({ lo: 0, width: 61, count: 4 });
    const hb = histogram(b.chunks, bins);
    expect(hb.reduce((n, x) => n + x.count, 0)).toBe(3);
    expect(hb[3].count).toBe(2); // 239, 240 in the last bin
  });

  it("returns null when there is nothing to bin", () => {
    expect(buildBins([undefined, { chunks: [] }])).toBeNull();
  });
});
