import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import IndexingBadge from "../components/indexes/IndexingBadge";
import ChatThread from "../components/playground/ChatThread";
import ConfigPanel from "../components/playground/ConfigPanel";
import { ChunksTable, SourcesPanel } from "../components/playground/EvidencePanels";
import PipelineView from "../components/playground/PipelineView";
import { generationBody, initialConfig, retrievalBody } from "../components/playground/config";
import { Button, SegmentedControl, Select } from "../components/ui/controls";
import { Card, EmptyState, ErrorState, PageHeader, Spinner } from "../components/ui/primitives";
import { USABLE, useDocuments } from "../hooks/useDocuments";
import { useIndexes } from "../hooks/useIndexes";
import { availableModelOptions, useChatSession, useChatSessions, useDeleteChat, useRagOptions, useSearch, useSendMessage } from "../hooks/useRag";

const FLOW = ["Question", "Query rewriting", "Dense / BM25 / Hybrid", "Reranking", "Context", "LLM + citations"];

function FlowStrip() {
  return (
    <ol className="mb-4 flex flex-wrap items-center gap-1.5 text-xs text-muted" aria-label="Pipeline overview">
      {FLOW.map((s, i) => (
        <li key={s} className="flex items-center gap-1.5">
          <span className="rounded-full border border-border bg-surface px-2.5 py-1">{s}</span>
          {i < FLOW.length - 1 && <span aria-hidden>→</span>}
        </li>
      ))}
    </ol>
  );
}

function Inspector({ trace, focus, tab, setTab, retrievalOnly }) {
  if (!trace) {
    return (
      <EmptyState title="Nothing to inspect yet">
        Ask a question (or run retrieval only) to see every stage of the pipeline, the retrieved chunks with their scores, and the exact sources given to the model.
      </EmptyState>
    );
  }
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <SegmentedControl
          label="Inspector view"
          value={tab}
          onChange={setTab}
          options={[
            { value: "pipeline", label: "Pipeline" },
            { value: "chunks", label: `Retrieved chunks (${trace.retrieval.candidates.length})` },
            { value: "sources", label: `Sources (${trace.context?.sources.length ?? 0})` },
          ]}
        />
        {retrievalOnly && <span className="text-xs text-muted">Retrieval only · not saved</span>}
      </div>
      {tab === "pipeline" && <PipelineView trace={trace} />}
      {tab === "chunks" && <ChunksTable trace={trace} />}
      {tab === "sources" && <SourcesPanel trace={trace} focus={focus} />}
    </div>
  );
}

/** Why nothing is searchable yet, and which processed documents still need indexing. */
function NotIndexedHelp({ indexes }) {
  const documents = useDocuments();
  const indexing = indexes.some((i) => i.documents_in_progress > 0);
  const pending = (documents.data ?? []).filter((d) => USABLE.has(d.status) && !(d.indexing?.indexed > 0));
  return (
    <EmptyState title={indexing ? "Indexing in progress…" : "No indexed documents yet"}>
      <p>
        Uploading and processing extract the text; chunk previews are not stored. A document becomes searchable here
        only after it is indexed (embedded and stored in a vector index) on its page under “Vector indexing”.
        {indexing && " This page updates by itself when indexing finishes."}
      </p>
      {pending.length > 0 && (
        <ul className="mt-3 space-y-1 text-left" aria-label="Documents to index">
          {pending.map((d) => (
            <li key={d.id} className="flex items-center justify-between gap-3">
              <span className="truncate">{d.filename}</span>
              <span className="flex shrink-0 items-center gap-2">
                <IndexingBadge doc={d} />
                <Link className="text-accent" to={`/documents/${d.id}#indexing`}>
                  {d.indexing?.in_progress > 0 ? "View" : "Index it"}
                </Link>
              </span>
            </li>
          ))}
        </ul>
      )}
    </EmptyState>
  );
}

export default function Playground() {
  const options = useRagOptions();
  const indexes = useIndexes();
  if (options.error || indexes.error) return <ErrorState error={options.error || indexes.error} />;
  if (!options.data || !indexes.data) return <Spinner />;
  return <PlaygroundView options={options.data} indexes={indexes.data} />;
}

function PlaygroundView({ options, indexes }) {
  const sessions = useChatSessions();
  const send = useSendMessage();
  const search = useSearch();
  const delChat = useDeleteChat();

  const llmOptions = useMemo(() => availableModelOptions(options.llm), [options]);
  const rerankerOptions = useMemo(() => availableModelOptions(options.rerankers), [options]);
  const [chosen, setCfg] = useState(() => initialConfig(options, { llmOptions, rerankerOptions }));
  // Derived on every render (not frozen at mount): the user's choice while it is still usable,
  // otherwise the first index with indexed documents - so an index that finishes while this
  // page is open is picked up without a reload. Only fully indexed documents are searchable.
  const cfg = useMemo(() => {
    const usable = indexes.filter((i) => i.documents_indexed > 0);
    const keep = usable.some((i) => i.index_id === chosen.indexId);
    return {
      ...chosen,
      indexId: keep ? chosen.indexId : (usable[0]?.index_id ?? ""),
      documentIds: keep ? chosen.documentIds : null,
    };
  }, [chosen, indexes]);
  const [sessionId, setSessionId] = useState(null);
  const [question, setQuestion] = useState("");
  const [selectedId, setSelectedId] = useState(null);
  const [tab, setTab] = useState("pipeline");
  const [focus, setFocus] = useState(null);
  const [retrievalTrace, setRetrievalTrace] = useState(null);
  const chat = useChatSession(sessionId);

  // Any change pins the index currently in effect, so filters stay tied to the index they were made for.
  const set = (patch) => setCfg((c) => ({ ...c, indexId: cfg.indexId, documentIds: cfg.documentIds, ...patch }));
  const messages = chat.data?.messages ?? [];
  const assistants = messages.filter((m) => m.role === "assistant");
  const selected = assistants.find((m) => m.id === selectedId) ?? assistants.at(-1);
  const trace = retrievalTrace ?? selected?.trace;
  const noIndex = !cfg.indexId;
  const busy = send.isPending || search.isPending;
  const canAsk = !noIndex && Boolean(cfg.llmRef) && question.trim() && !busy;

  const ask = () => {
    const body = { index_id: cfg.indexId, question: question.trim(), retrieval: retrievalBody(cfg), generation: generationBody(cfg) };
    send.mutate(
      { sessionId, body },
      {
        onSuccess: ({ sessionId: id, turn }) => {
          setSessionId(id);
          setSelectedId(turn.assistant.id);
          setRetrievalTrace(null);
          setQuestion("");
          setTab("pipeline");
        },
      },
    );
  };
  const retrieveOnly = () =>
    search.mutate(
      { index_id: cfg.indexId, query: question.trim(), retrieval: retrievalBody(cfg) },
      {
        onSuccess: (r) => {
          setRetrievalTrace({
            original_question: r.query,
            retrieval_query: r.query,
            rewrite: { applied: false, reason: "retrieval only" },
            retrieval: r,
            context: null,
            generation: null,
            timings_ms: { retrieval: r.timings_ms.total, total: r.timings_ms.total },
          });
          setTab("chunks");
        },
      },
    );
  const onCite = (messageId, n) => {
    setRetrievalTrace(null);
    setSelectedId(messageId);
    setFocus(n);
    setTab("sources");
  };

  return (
    <>
      <PageHeader
        title="RAG Playground"
        description="Ask questions over your indexed documents and inspect every stage: query rewriting, retrieval scores, reranking, the exact context sent to the model, and citation validation."
      />
      <FlowStrip />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[290px_minmax(0,1fr)_minmax(0,1.15fr)]">
        <Card title="Configuration">
          <ConfigPanel
            cfg={cfg}
            set={set}
            indexes={indexes}
            llmOptions={llmOptions}
            rerankerOptions={rerankerOptions}
            llmStatus={options.llm}
            rerankerStatus={options.rerankers}
          />
        </Card>

        <Card
          title="Conversation"
          actions={
            <div className="flex items-center gap-2">
              <Select
                aria-label="Conversation"
                value={sessionId ?? ""}
                onChange={(v) => {
                  setSessionId(v || null);
                  delChat.reset();
                  setSelectedId(null);
                  setRetrievalTrace(null);
                }}
                options={[{ value: "", label: "New conversation" }, ...(sessions.data ?? []).map((s) => ({ value: s.id, label: s.title ?? "Untitled" }))]}
              />
              {sessionId && (
                <Button size="sm" variant="ghost" onClick={() => delChat.mutate(sessionId, { onSuccess: () => setSessionId(null) })}>
                  Delete
                </Button>
              )}
            </div>
          }
        >
          <div className="space-y-4">
            {noIndex && <NotIndexedHelp indexes={indexes} />}
            {chat.isLoading && <Spinner label="Loading conversation" />}
            {chat.isError && <ErrorState error={chat.error} />}
            {delChat.isError && <ErrorState error={delChat.error} />}
            {messages.length === 0 && !noIndex && !send.isPending && !chat.isLoading && !chat.isError && (
              <p className="text-sm text-muted">Start a conversation. Follow-up questions are rewritten into standalone search queries using the history.</p>
            )}
            <ChatThread messages={messages} selectedId={selected?.id} onSelect={(id) => { setSelectedId(id); setRetrievalTrace(null); }} onCite={onCite} />
            {send.isPending && <Spinner label="Running the pipeline: rewriting, retrieving, generating…" />}
            {send.isError && <ErrorState error={send.error} />}
            {search.isError && <ErrorState error={search.error} />}
            <form
              className="space-y-2 border-t border-border pt-3"
              onSubmit={(e) => {
                e.preventDefault();
                if (canAsk) ask();
              }}
            >
              <textarea
                aria-label="Question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    if (canAsk) ask();
                  }
                }}
                rows={3}
                maxLength={4000}
                placeholder={messages.length ? "Ask a follow-up…" : "Ask a question about the selected documents…"}
                className="w-full resize-y rounded-md border border-border bg-surface px-3 py-2 text-sm focus:border-accent focus:outline-none"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs text-muted">{!cfg.llmRef ? "No LLM available - you can still run retrieval only." : "Enter to send · Shift+Enter for a new line"}</p>
                <div className="flex gap-2">
                  <Button onClick={retrieveOnly} disabled={noIndex || !question.trim() || busy}>
                    Retrieve only
                  </Button>
                  <Button type="submit" variant="primary" disabled={!canAsk}>
                    Ask
                  </Button>
                </div>
              </div>
            </form>
          </div>
        </Card>

        <Card title="Pipeline inspector">
          <Inspector trace={trace} focus={focus} tab={tab} setTab={setTab} retrievalOnly={Boolean(retrievalTrace)} />
        </Card>
      </div>
    </>
  );
}
