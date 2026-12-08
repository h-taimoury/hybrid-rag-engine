import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  DollarSign,
  Eye,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";
import type { ChatTurn } from "../types/api";
import { CitationMarkdown } from "./CitationMarkdown";

interface MessageBubbleProps {
  turn: ChatTurn;
  onCitationClick: (docId: string, pageNumber: number, turn: ChatTurn) => void;
  onInspect: (turn: ChatTurn) => void;
}

const REFUSAL_META: Record<string, { title: string; classes: string }> = {
  prompt_injection: {
    title: "Blocked by Input Guardrails (Prompt Injection)",
    classes: "border-rose-200 bg-rose-50 text-rose-900",
  },
  insufficient_evidence: {
    title: "Strict Refusal — Insufficient Grounded Evidence",
    classes: "border-amber-200 bg-amber-50 text-amber-900",
  },
  budget_exceeded: {
    title: "Daily Spend Circuit Breaker Active",
    classes: "border-orange-200 bg-orange-50 text-orange-900",
  },
};

export function MessageBubble({
  turn,
  onCitationClick,
  onInspect,
}: MessageBubbleProps) {
  const refusalStyle = turn.refusal
    ? (REFUSAL_META[turn.refusal.reason] ?? {
        title: "Request Refused",
        classes: "border-amber-200 bg-amber-50 text-amber-900",
      })
    : null;

  return (
    <article className="space-y-2.5">
      <div className="flex justify-end">
        <div className="max-w-[88%] rounded-2xl rounded-br-sm bg-slate-900 px-3.5 py-2.5 text-sm text-white shadow-xs">
          <p className="whitespace-pre-wrap">{turn.query}</p>
          {turn.docFilter && (
            <div className="mt-1.5 inline-flex items-center rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              scope: {turn.docFilter}
            </div>
          )}
        </div>
      </div>

      <div className="rounded-2xl rounded-tl-sm border border-slate-200 bg-white p-4 shadow-xs">
        {/* Status / Telemetry Badges */}
        <div className="mb-2.5 flex flex-wrap items-center gap-1.5 text-[11px]">
          {turn.meta?.cache_hit && (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
              <Zap className="h-3 w-3" />
              Cache Hit
            </span>
          )}
          {turn.meta?.pii_redacted && (
            <span className="inline-flex items-center gap-1 rounded-full border border-rose-200 bg-rose-50 px-2 py-0.5 font-medium text-rose-700">
              <ShieldAlert className="h-3 w-3" />
              PII Redacted
            </span>
          )}
          {turn.done?.citations_verified === true && (
            <span className="inline-flex items-center gap-1 rounded-full border border-indigo-200 bg-indigo-50 px-2 py-0.5 font-medium text-indigo-700">
              <ShieldCheck className="h-3 w-3" />
              Citations Verified
            </span>
          )}
          {turn.done?.citations_verified === false && (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
              <AlertTriangle className="h-3 w-3" />
              {turn.done.unverified_citations.length} Unverified Citation
            </span>
          )}
          {turn.done && (
            <>
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 font-mono text-slate-600">
                <Clock className="h-3 w-3" />
                {Math.round(turn.done.latencies_ms.total)} ms
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 font-mono text-slate-600">
                <DollarSign className="h-3 w-3" />
                {turn.done.estimated_cost_usd.toFixed(5)}
              </span>
              {turn.done.reasoning_effort && (
                <span className="rounded-full bg-slate-100 px-2 py-0.5 font-mono text-slate-600">
                  effort:{turn.done.reasoning_effort}
                </span>
              )}
            </>
          )}
          {turn.streaming && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-2 py-0.5 font-medium text-indigo-700">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-indigo-600" />
              Streaming...
            </span>
          )}
        </div>

        {/* Body: Error / Refusal / Streamed Grounded Markdown */}
        {turn.error ? (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            <p className="font-semibold">Request Error</p>
            <p className="mt-0.5">{turn.error}</p>
          </div>
        ) : turn.refusal && refusalStyle ? (
          <div
            className={`rounded-lg border p-3 text-xs ${refusalStyle.classes}`}
          >
            <div className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{refusalStyle.title}</span>
            </div>
            <p className="mt-1 leading-relaxed">{turn.refusal.message}</p>
            {turn.meta?.pii_redacted && (
              <p className="mt-2 rounded bg-white/70 px-2 py-1 font-mono text-[11px]">
                Redacted input: {turn.meta.redacted_query}
              </p>
            )}
          </div>
        ) : turn.answerMarkdown ? (
          <CitationMarkdown
            markdown={turn.answerMarkdown}
            unverifiedCitations={turn.done?.unverified_citations ?? []}
            onCitationClick={(docId, page) =>
              onCitationClick(docId, page, turn)
            }
          />
        ) : turn.streaming ? (
          <div className="space-y-2 py-1">
            <div className="h-3 w-3/4 animate-pulse rounded bg-slate-200" />
            <div className="h-3 w-1/2 animate-pulse rounded bg-slate-100" />
          </div>
        ) : null}

        {/* Footer Actions */}
        {(turn.meta || turn.done) && (
          <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 text-xs">
            <div className="flex items-center gap-2 text-[11px] text-slate-500">
              {turn.meta && (
                <span>
                  {turn.meta.chunks.length} retrieved chunk
                  {turn.meta.chunks.length === 1 ? "" : "s"}
                </span>
              )}
              {turn.done?.model_id && (
                <>
                  <span>·</span>
                  <span className="font-mono">{turn.done.model_id}</span>
                </>
              )}
              {turn.done && !turn.refusal && (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
              )}
            </div>

            <button
              type="button"
              onClick={() => onInspect(turn)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:border-slate-300 hover:bg-slate-100"
            >
              <Eye className="h-3.5 w-3.5" />
              Inspect Retrieval
            </button>
          </div>
        )}
      </div>
    </article>
  );
}
