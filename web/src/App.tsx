import { useCallback, useEffect, useRef, useState } from "react";
import { ChatPane } from "./components/ChatPane";
import { EvalSuiteView } from "./components/EvalSuiteView";
import { Header, type ActiveTab } from "./components/Header";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { PdfViewerPane } from "./components/PdfViewerPane";
import { findChunkForCitation } from "./lib/citations";
import { streamQuery } from "./lib/sse";
import type {
  ChatTurn,
  ChunkHit,
  DocumentInfo,
  HealthResponse,
  PdfFocusTarget,
} from "./types/api";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("workspace");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [selectedDocFilter, setSelectedDocFilter] = useState<string | null>(
    null,
  );
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [pdfFocus, setPdfFocus] = useState<PdfFocusTarget | null>(null);
  const [inspectedTurnId, setInspectedTurnId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  // Boot: fetch /health and /api/v1/documents; auto-load aws-apigw-private p.1
  useEffect(() => {
    fetch("/health")
      .then((res) => (res.ok ? (res.json() as Promise<HealthResponse>) : null))
      .then((data) => {
        if (data) setHealth(data);
      })
      .catch(() => {
        setHealth(null);
      });

    fetch("/api/v1/documents")
      .then((res) => (res.ok ? (res.json() as Promise<DocumentInfo[]>) : []))
      .then((docs) => {
        setDocuments(docs);
        if (docs.length > 0) {
          const preferred =
            docs.find((d) => d.doc_id === "aws-apigw-private") ?? docs[0];
          setPdfFocus(
            (prev) =>
              prev ?? {
                docId: preferred.doc_id,
                pageNumber: 1,
                bboxes: [],
              },
          );
        }
      })
      .catch(() => {
        setDocuments([]);
      });
  }, []);

  const updateTurn = useCallback(
    (turnId: string, updater: (prev: ChatTurn) => ChatTurn) => {
      setTurns((prev) => prev.map((t) => (t.id === turnId ? updater(t) : t)));
    },
    [],
  );

  const handleSubmitQuery = useCallback(
    async (queryText: string, docIdOverride?: string | null) => {
      const effectiveDocFilter =
        docIdOverride !== undefined ? docIdOverride : selectedDocFilter;
      const turnId = crypto.randomUUID();
      const controller = new AbortController();
      abortRef.current = controller;

      const initialTurn: ChatTurn = {
        id: turnId,
        query: queryText,
        docFilter: effectiveDocFilter,
        createdAt: new Date().toISOString(),
        streaming: true,
        answerMarkdown: "",
        meta: null,
        refusal: null,
        done: null,
        error: null,
      };

      setTurns((prev) => [...prev, initialTurn]);
      setIsStreaming(true);

      try {
        await streamQuery(
          { query: queryText, doc_id: effectiveDocFilter },
          {
            onMeta: (meta) => {
              updateTurn(turnId, (t) => ({ ...t, meta }));
              // Auto-jump right-hand PDF viewer to top retrieved hit
              const topHit = meta.chunks[0];
              if (topHit) {
                setPdfFocus({
                  docId: topHit.doc_id,
                  pageNumber: topHit.page_number,
                  bboxes: topHit.bboxes,
                  quoteText: topHit.text,
                  sectionHeader: topHit.section_header,
                  chunkId: topHit.chunk_id,
                });
              }
            },
            onToken: ({ delta }) => {
              updateTurn(turnId, (t) => ({
                ...t,
                answerMarkdown: t.answerMarkdown + delta,
              }));
            },
            onRefusal: (refusal) => {
              updateTurn(turnId, (t) => ({ ...t, refusal }));
            },
            onDone: (done) => {
              updateTurn(turnId, (t) => ({ ...t, done, streaming: false }));
            },
          },
          controller.signal,
        );
      } catch (err: unknown) {
        const isAbort =
          err instanceof DOMException && err.name === "AbortError";
        updateTurn(turnId, (t) => ({
          ...t,
          streaming: false,
          error: isAbort
            ? null
            : err instanceof Error
              ? err.message
              : "Unexpected streaming error.",
        }));
      } finally {
        updateTurn(turnId, (t) => ({ ...t, streaming: false }));
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [selectedDocFilter, updateTurn],
  );

  const handleStopStream = () => {
    abortRef.current?.abort();
  };

  const handleCitationClick = (
    docId: string,
    pageNumber: number,
    turn: ChatTurn,
  ) => {
    const matched = findChunkForCitation(
      turn.meta?.chunks ?? [],
      docId,
      pageNumber,
    );
    setPdfFocus({
      docId,
      pageNumber,
      bboxes: matched?.bboxes ?? [],
      quoteText: matched?.text,
      sectionHeader: matched?.section_header,
      chunkId: matched?.chunk_id,
    });
  };

  const handleSelectInspectorChunk = (chunk: ChunkHit) => {
    setPdfFocus({
      docId: chunk.doc_id,
      pageNumber: chunk.page_number,
      bboxes: chunk.bboxes,
      quoteText: chunk.text,
      sectionHeader: chunk.section_header,
      chunkId: chunk.chunk_id,
    });
    setInspectedTurnId(null);
  };

  const inspectedTurn = turns.find((t) => t.id === inspectedTurnId) ?? null;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-50">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
      />

      {activeTab === "workspace" ? (
        <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-2">
          <div className="min-h-0 overflow-hidden">
            <ChatPane
              documents={documents}
              selectedDocFilter={selectedDocFilter}
              onDocFilterChange={setSelectedDocFilter}
              turns={turns}
              isStreaming={isStreaming}
              onSubmitQuery={(q, docId) => void handleSubmitQuery(q, docId)}
              onStopStream={handleStopStream}
              onClearChat={() => {
                setTurns([]);
                setInspectedTurnId(null);
              }}
              onCitationClick={handleCitationClick}
              onInspectTurn={(t) => setInspectedTurnId(t.id)}
            />
          </div>
          <div className="min-h-0 overflow-hidden">
            <PdfViewerPane
              documents={documents}
              focus={pdfFocus}
              onFocusChange={setPdfFocus}
            />
          </div>
        </main>
      ) : (
        <div className="min-h-0 flex-1 overflow-hidden">
          <EvalSuiteView />
        </div>
      )}

      <InspectorDrawer
        turn={inspectedTurn}
        onClose={() => setInspectedTurnId(null)}
        onSelectChunk={handleSelectInspectorChunk}
      />
    </div>
  );
}

export default App;
