/** Pure helpers for the dataset question editor (kept out of the component file). */

/** "1, 3-4" -> [1, 3, 4]; returns null when the text is not a page list. */
export function parsePages(text) {
  const pages = new Set();
  for (const part of text.split(/[;,\s]+/).filter(Boolean)) {
    const m = part.match(/^(\d+)(?:-(\d+))?$/);
    if (!m) return null;
    const a = Number(m[1]);
    const b = m[2] ? Number(m[2]) : a;
    if (b < a) return null;
    for (let p = a; p <= b; p += 1) pages.add(p);
  }
  return [...pages].sort((x, y) => x - y);
}

export function formatPageList(pages) {
  return (pages ?? []).join(", ");
}

/** Build the API body; returns {body} or {error} (client-side checks the server repeats). */
export function toBody(s) {
  const relevant = [];
  for (const r of s.relevant) {
    if (!r.document_id) continue;
    const pages = parsePages(r.pages);
    if (pages === null) return { error: `Invalid page list "${r.pages}" (use e.g. 1, 3-4)` };
    relevant.push({ document_id: r.document_id, pages, grade: Number(r.grade) || 1 });
  }
  const relevant_chunks = {};
  for (const line of s.chunks.split(/\n+/).map((l) => l.trim()).filter(Boolean)) {
    const [id, grade = "1"] = line.split(":");
    relevant_chunks[id.trim()] = Number(grade);
  }
  return {
    body: {
      question: s.question,
      external_id: s.external_id || null,
      expected_answer: s.expected_answer || null,
      question_type: s.question_type,
      difficulty: s.difficulty || null,
      category: s.category || null,
      relevant: s.question_type === "out_of_scope" ? [] : relevant,
      relevant_chunks: s.question_type === "out_of_scope" ? {} : relevant_chunks,
    },
  };
}
