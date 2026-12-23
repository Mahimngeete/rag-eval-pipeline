# Module 10: frontend

## Learn it

### 10.A React in plain words

**Simple.** A React page is made of **components**: functions that return what should be on screen.
When data changes, React runs the function again and updates only what differs.

**Analogy.** A spreadsheet. Change one cell and everything calculated from it updates.

- **Props:** values a parent gives a component.
- **State:** values a component remembers (`useState`).
- **Hook:** a function starting with `use` that adds abilities such as state.

### 10.B Two kinds of state

| Kind | Examples | Our tool |
|---|---|---|
| Server state | documents, indexes, runs | TanStack Query |
| Local UI state | typed question, open tab | `useState` |
| URL state | runs selected in Analytics | `useSearchParams` |
| App-wide | theme, toast messages | React Context |

**There is no Redux.** Most of our "global state" is really server data, so a cache is a better fit.

### 10.C Polling that stops by itself (`hooks/useDocuments.js`)

```js
const pollWhileProcessing = (isBusy) => (query) => (isBusy(query.state.data) ? 1500 : false);
```

While any document is processing, ask again every 1.5 seconds. When all are finished, stop.

### 10.D The bug every React developer should understand

The old Playground copied the first usable index into state *once*, when the page opened. If
indexing finished later, the copy was out of date. Now it is **derived** (calculated) on every render:

```js
const cfg = useMemo(() => {
  const usable = indexes.filter((i) => i.documents_indexed > 0);
  const keep = usable.some((i) => i.index_id === chosen.indexId);
  return { ...chosen, indexId: keep ? chosen.indexId : (usable[0]?.index_id ?? ""), ... };
}, [chosen, indexes]);
```

**Rule:** don't copy into state what you can calculate from other data.

### 10.E Pages

| Page | What the user does | Main API calls |
|---|---|---|
| Overview | Sees totals, retrieval chart, recent runs, provider health | `/overview`, `/providers`, `/health` |
| Documents | Uploads files, sees status and "Search index" | `/documents`, `/documents/upload` |
| Document detail | Reads page text (clean or raw), indexes the document | `/documents/{id}/pages`, `/index` |
| Playground | Asks questions, inspects every stage | `/chat/sessions/.../messages`, `/retrieval/search` |
| Chunk Explorer | Compares three strategies; preview only | `/chunks/{id}/preview` |
| Evaluation | Creates or imports questions | `/datasets/...` |
| Experiments | Creates, runs and selects experiments | `/experiments`, `/runs` |
| Analytics | One run in detail, or up to 8 compared | `/runs/{id}`, `/compare` |
| Settings | Edits defaults, checks providers | `/settings`, `/providers` |

---

## Question bank

### 10.1 Describe your frontend.
- **Say:** "It's a React single-page app in JavaScript, built with Vite and styled with Tailwind. It has nine pages, from documents to analytics. TanStack Query handles server data and Recharts draws the charts."
- **Detail:** `main.jsx` sets up the providers, and `App.jsx` defines the routes inside a shared layout.
- **Example:** The user can follow a document from upload to a compared experiment without leaving the app.
- **Follow-up:** *"Why not TypeScript?"* The project uses JavaScript, and I'd consider TypeScript an improvement, because the API shapes are complex.

### 10.2 Why React and not Streamlit?
- **Say:** "Streamlit is faster for a demo. This app needs linked charts, source highlighting, live job status and a clean separate API, which are easier to control in React."
- **Detail:** DEVELOPMENT.md records that React replaced an earlier Streamlit mention by a user decision.
- **Example:** Clicking `[2]` in an answer opens exactly that source.
- **Follow-up:** *"When would you pick Streamlit?"* An internal prototype by a Python-only team, needed this week.

### 10.3 What is a component? Give one of yours.
- **Say:** "A reusable function that returns UI. `AnswerText` takes an answer and turns every `[n]` into a button that opens source n."
- **Detail:** It splits the text with a regular expression, then renders text or buttons. An unknown number is shown in red and can't open anything.
- **Example:** `<AnswerText text={msg.content} citedNumbers={cited} onCite={...} />`
- **Follow-up:** *"Is that safe from XSS?"* Yes, React escapes text by default, and this component doesn't insert raw HTML.

### 10.4 Which hooks do you use, and what for?
- **Say:** "`useState` for local values, `useMemo` for calculated ones, and custom hooks such as `useDocuments` that wrap TanStack Query."
- **Detail:** Custom hooks keep the query key, polling and refresh rules in one place, so pages don't repeat them.
- **Example:** `useIndexDocument` refreshes both the index and document lists after an index request.
- **Follow-up:** *"What are the rules of hooks?"* Call them at the top level of a component or hook, never in a loop or condition. ESLint checks this here.

### 10.5 How do you manage state?
- **Say:** "Server data is in TanStack Query's cache. Small UI values are in `useState`. The Analytics selection is in the URL. There's no Redux because there is little shared client-only state."
- **Detail:** Each query has a key, such as `["documents"]`. After a change, I *invalidate* the key and the data is fetched again.
- **Example:** After an upload, both `["documents"]` and `["indexes"]` are refreshed.
- **Follow-up:** *"Why keep selected runs in the URL?"* A comparison can be bookmarked, refreshed or opened with the Back button.

### 10.6 How does the frontend talk to FastAPI?
- **Say:** "Through one Axios instance in `api/client.js`. Components never write URLs themselves. In development, Vite forwards `/api` to port 8000."
- **Detail:** Default timeout is 30 seconds, 180 for LLM calls, and 300 for uploads, which also report progress.
- **Example:** `api.sendChatMessage(id, body)` posts to `/chat/sessions/{id}/messages`.
- **Follow-up:** *"What changes in production?"* The Vite proxy is for development only. A web server must forward `/api`, or `VITE_API_BASE_URL` must be set together with the allowed CORS origin.

### 10.7 How do you handle API errors?
- **Say:** "An Axios interceptor turns every failure into one `ApiError` with status, code, message and request id. Pages show it with a shared `ErrorState` component."
- **Detail:** `normalizeError()` covers server errors, timeouts and an unreachable backend.
- **Example:** With the backend off, the user sees "Cannot reach the RAGBench backend. Is it running?"
- **Follow-up:** *"Do you retry?"* Reads are retried once, but not for 4xx errors, since the same bad request would fail again.

### 10.8 How do you show loading and progress?
- **Say:** "Spinners for the first load, a progress bar for uploads, disabled buttons while a request is pending, and polling for background jobs."
- **Detail:** TanStack Query gives `isLoading` for queries and `isPending` for mutations.
- **Example:** An experiment row shows "23/55 questions" while it runs.
- **Follow-up:** *"Why polling and not WebSockets?"* Simpler, and updates every 1.5 to 2 seconds are enough. For many users, server-sent events would reduce requests.

### 10.9 How are the charts made?
- **Say:** "With Recharts. The bar charts show means from 0 to 1. On single runs I add whiskers for the 95% interval. PNG reports are made on the server with Matplotlib."
- **Detail:** `MetricBars` turns the interval into an `ErrorBar`. `GroupedBars` compares runs, each with a fixed colour.
- **Example:** The tooltip shows mean, interval and n.
- **Follow-up:** *"Why show n?"* A 90% score from 10 questions means much less than from 1,000.

### 10.10 Why two charting systems?
- **Say:** "Recharts is interactive in the browser. Matplotlib produces a fixed image for reports, without needing a browser."
- **Detail:** `run_figure()` and `comparison_figure()` in `experiments/reports.py`.
- **Example:** `GET /api/runs/{id}/report.png`.
- **Follow-up:** *"What is the downside?"* Two styles to keep consistent.

### 10.11 How did you make the app load faster?
- **Say:** "Each page is loaded only when visited, using `React.lazy`. The log records one 986 kB bundle becoming a 367 kB first load, with Recharts loaded only for chart pages."
- **Detail:** This is called code splitting. I took those numbers from DEVELOPMENT.md and did not re-measure them.
- **Example:** Opening Documents doesn't download the chart library.
- **Follow-up:** *"What do users see while a page loads?"* A fallback from React's Suspense for a moment.

### 10.12 Explain the "no indexed documents" bug.
- **Say:** "Two causes. Indexing was a separate step the UI didn't explain, and the Playground chose its index once at first render, so an index finishing later wasn't selected."
- **Detail:** The fix: an `indexing` summary in the API, a "Search index" column, links to unindexed documents, and a derived selection.
- **Example:** Open the Playground during indexing. It now selects the index when it's ready.
- **Follow-up:** *"How was it verified?"* The regression tests fail on the old version, with 2 failures, and pass on the current one.

### 10.13 How is the frontend tested?
- **Say:** "61 tests with Vitest and Testing Library. They render components in a simulated browser and check what the user would see."
- **Detail:** The API is mocked. The environment is jsdom, not a real browser.
- **Example:** One test finishes an index while the page is open and checks that it becomes selected.
- **Follow-up:** *"What do they miss?"* Real layout and a real backend. Automated end-to-end tests, for example with Playwright, aren't in the repository.
