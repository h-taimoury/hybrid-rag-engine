import { useEffect, useRef, useState, type FormEvent } from "react";
import { Send, Sparkles, Square, Trash2 } from "lucide-react";
import { DEMO_PILLS, type DemoPill } from "../lib/demoPills";
import type { ChatTurn, DocumentInfo } from "../types/api";
import { MessageBubble } from "./MessageBubble";

interface ChatPaneProps {
  documents: DocumentInfo[];
  selectedDocFilter: string | null;
  onDocFilterChange: (docId: string | null) => void;
  turns: ChatTurn[];
  isStreaming: boolean;
  onSubmitQuery: (query: string, docIdOverride?: string | null) => void;
  onStopStream: () => void;
  onClearChat: () => void;
  onCitationClick: (docId: string, pageNumber: number, turn: ChatTurn) => void;
  onInspectTurn: (turn: ChatTurn) => void;
}

const PILL_TONES: Record<DemoPill["tone"], string> = {
  indigo:
    "border-indigo-200 bg-indigo-50/70 text-indigo-900 hover:bg-indigo-100",
  emerald:
    "border-emerald-200 bg-emerald-50/70 text-emerald-900 hover:bg-emerald-100",
  amber: "border-amber-200 bg-amber-50/70 text-amber-900 hover:bg-amber-100",
  rose: "border-rose-200 bg-rose-50/70 text-rose-900 hover:bg-rose-100",
};

export function ChatPane({
  documents,
  selectedDocFilter,
  onDocFilterChange,
  turns,
  isStreaming,
  onSubmitQuery,
  onStopStream,
  onClearChat,
  onCitationClick,
  onInspectTurn,
}: ChatPaneProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    onSubmitQuery(trimmed);
    setInput("");
  };

  return (
    <section className="flex h-full flex-col border-r border-slate-200 bg-slate-50/60">
      {/* Scope Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-2.5">
        <div className="flex items-center gap-2">
          <label
            htmlFor="doc-scope-select"
            className="text-xs font-medium text-slate-600"
          >
            Search Scope
          </label>
          <select
            id="doc-scope-select"
            value={selectedDocFilter ?? ""}
            onChange={(e) => onDocFilterChange(e.target.value || null)}
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800 focus:border-indigo-500 focus:outline-none"
          >
            <option value="">All Docs ({documents.length} PDFs)</option>
            {documents.map((doc) => (
              <option key={doc.doc_id} value={doc.doc_id}>
                {doc.doc_id} ({doc.page_count} pp · {doc.chunk_count} chunks)
              </option>
            ))}
          </select>
        </div>

        {turns.length > 0 && (
          <button
            type="button"
            onClick={onClearChat}
            disabled={isStreaming}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-slate-500 hover:bg-slate-100 hover:text-slate-800 disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        )}
      </div>

      {/* 4 Locked One-Click Demo Pills */}
      <div className="border-b border-slate-200 bg-white/80 px-4 py-2.5">
        <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
          <Sparkles className="h-3 w-3 text-indigo-500" />
          One-Click Demo Scenarios (60-Second Proof)
        </div>
        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          {DEMO_PILLS.map((pill) => (
            <button
              key={pill.id}
              type="button"
              disabled={isStreaming}
              onClick={() => onSubmitQuery(pill.query, pill.docId)}
              className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition disabled:cursor-not-allowed disabled:opacity-50 ${PILL_TONES[pill.tone]}`}
            >
              <span className="truncate font-medium">{pill.label}</span>
              <span className="shrink-0 rounded bg-white/75 px-1.5 py-0.5 font-mono text-[10px]">
                {pill.tag}
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* Conversation Feed */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
        {turns.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center">
            <h2 className="text-sm font-semibold text-slate-800">
              Ask grounded questions across 136 indexed technical pages
            </h2>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
              Click any of the four preset scenarios above—or type your own
              question below—to inspect hybrid dense + BM25 RRF scores,
              clickable page citations, PDF bounding-box highlights, and
              guardrail refusals live.
            </p>
          </div>
        ) : (
          turns.map((turn) => (
            <MessageBubble
              key={turn.id}
              turn={turn}
              onCitationClick={onCitationClick}
              onInspect={onInspectTurn}
            />
          ))
        )}
        <div ref={endRef} />
      </div>

      {/* Query Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-200 bg-white p-3"
      >
        <div className="flex items-end gap-2">
          <textarea
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (input.trim() && !isStreaming) {
                  onSubmitQuery(input.trim());
                  setInput("");
                }
              }
            }}
            placeholder="Ask about AWS API Gateway private APIs, Bosch BME680 specs, or Alphabet 10-Q..."
            className="flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={onStopStream}
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 text-xs font-semibold text-white transition hover:bg-rose-700"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-slate-900 px-4 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
              Ask
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
