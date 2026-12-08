import { ArrowUpRight, Clock, Cpu, ShieldAlert, X, Zap } from "lucide-react";
import type { ChatTurn, ChunkHit } from "../types/api";

interface InspectorDrawerProps {
  turn: ChatTurn | null;
  onClose: () => void;
  onSelectChunk: (chunk: ChunkHit) => void;
}

export function InspectorDrawer({
  turn,
  onClose,
  onSelectChunk,
}: InspectorDrawerProps) {
  if (!turn) return null;

  const latencies = turn.done?.latencies_ms;
  const maxStageMs = Math.max(
    1,
    latencies?.guardrail ?? 0,
    latencies?.cache ?? 0,
    latencies?.retrieval ?? 0,
    latencies?.ttft ?? 0,
  );

  const stageRows = latencies
    ? [
        { label: "Guardrails", ms: latencies.guardrail, color: "bg-rose-500" },
        { label: "2-Tier Cache", ms: latencies.cache, color: "bg-emerald-500" },
        {
          label: "Hybrid Retrieval",
          ms: latencies.retrieval,
          color: "bg-indigo-500",
        },
        {
          label: "LLM TTFT",
          ms: latencies.ttft ?? 0,
          color: "bg-amber-500",
          skipped: latencies.ttft === null,
        },
      ]
    : [];

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-slate-900/35 backdrop-blur-[1px]">
      <aside
        aria-label="Retrieval Inspector Drawer"
        className="flex h-full w-full max-w-xl flex-col bg-white shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Retrieval &amp; Telemetry Inspector
            </h2>
            {turn.meta?.correlation_id && (
              <p className="font-mono text-[11px] text-slate-500">
                correlation_id: {turn.meta.correlation_id}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
            aria-label="Close inspector"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          {/* Request & Guardrail Summary */}
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {turn.meta?.cache_hit ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 font-medium text-emerald-800">
                  <Zap className="h-3 w-3" />
                  Cache Hit
                </span>
              ) : (
                <span className="rounded-full bg-slate-200 px-2 py-0.5 font-medium text-slate-700">
                  Cache Miss
                </span>
              )}
              {turn.meta?.pii_redacted && (
                <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2 py-0.5 font-medium text-rose-800">
                  <ShieldAlert className="h-3 w-3" />
                  PII Redacted Pre-LLM
                </span>
              )}
              {turn.refusal && (
                <span className="rounded-full bg-amber-100 px-2 py-0.5 font-mono font-medium text-amber-900">
                  refusal: {turn.refusal.reason}
                </span>
              )}
            </div>
            <p className="mt-2 font-mono text-[11px] text-slate-700">
              <span className="font-semibold text-slate-500">
                Processed query:{" "}
              </span>
              {turn.meta?.redacted_query ?? turn.query}
            </p>
          </div>

          {/* Latency Breakdown & Token Cost */}
          {turn.done && (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-slate-200 p-3.5">
                <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-800">
                  <span className="flex items-center gap-1.5">
                    <Clock className="h-3.5 w-3.5 text-indigo-500" />
                    Stage Latencies
                  </span>
                  <span className="font-mono text-slate-600">
                    {turn.done.latencies_ms.total.toFixed(1)} ms
                  </span>
                </div>
                <div className="space-y-2">
                  {stageRows.map((row) => (
                    <div key={row.label} className="space-y-0.5">
                      <div className="flex justify-between text-[11px] text-slate-600">
                        <span>{row.label}</span>
                        <span className="font-mono">
                          {row.skipped ? "n/a" : `${row.ms.toFixed(1)} ms`}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                        <div
                          className={`h-full rounded-full ${row.color}`}
                          style={{
                            width: row.skipped
                              ? "0%"
                              : `${Math.max(4, Math.min(100, (row.ms / maxStageMs) * 100))}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 p-3.5 text-xs">
                <div className="mb-2 flex items-center gap-1.5 font-semibold text-slate-800">
                  <Cpu className="h-3.5 w-3.5 text-indigo-500" />
                  Model &amp; Token Spend
                </div>
                <dl className="space-y-1.5 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Model</dt>
                    <dd className="text-slate-900">
                      {turn.done.model_id ?? "short-circuit ($0)"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Reasoning</dt>
                    <dd className="text-slate-900">
                      {turn.done.reasoning_effort ?? "n/a"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Input Tokens</dt>
                    <dd className="text-slate-900">
                      {turn.done.usage.input_tokens.toLocaleString()}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-500">Output Tokens</dt>
                    <dd className="text-slate-900">
                      {turn.done.usage.output_tokens.toLocaleString()}
                    </dd>
                  </div>
                  <div className="flex justify-between border-t border-slate-100 pt-1.5 font-semibold">
                    <dt className="text-slate-700">Estimated Cost</dt>
                    <dd className="text-emerald-700">
                      ${turn.done.estimated_cost_usd.toFixed(6)}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>
          )}

          {/* Top-K Retrieved Chunks */}
          <div>
            <div className="mb-2 flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                Top-{turn.meta?.chunks.length ?? 0} Hybrid RRF Chunks
              </h3>
              <span className="text-[11px] text-slate-500">
                Click any chunk to jump PDF + highlight bboxes
              </span>
            </div>

            {!turn.meta || turn.meta.chunks.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500">
                No chunks retrieved (request short-circuited before retrieval).
              </div>
            ) : (
              <div className="space-y-2.5">
                {turn.meta.chunks.map((chunk, idx) => (
                  <button
                    key={chunk.chunk_id}
                    type="button"
                    onClick={() => onSelectChunk(chunk)}
                    className="w-full rounded-xl border border-slate-200 bg-white p-3 text-left transition hover:border-indigo-300 hover:bg-indigo-50/30"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                          #{idx + 1}
                        </span>
                        <span className="font-mono text-xs font-semibold text-indigo-700">
                          {chunk.doc_id}:p.{chunk.page_number}
                        </span>
                        {chunk.section_header && (
                          <span className="truncate text-[11px] text-slate-500">
                            · {chunk.section_header}
                          </span>
                        )}
                      </div>
                      <ArrowUpRight className="h-3.5 w-3.5 text-slate-400" />
                    </div>

                    <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[11px]">
                      <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-indigo-700">
                        dense: {chunk.dense_score.toFixed(4)}
                      </span>
                      <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-emerald-700">
                        bm25: {chunk.bm25_score.toFixed(2)}
                      </span>
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-700">
                        rrf: {chunk.rrf_score.toFixed(5)}
                      </span>
                      <span className="rounded bg-amber-50 px-1.5 py-0.5 text-amber-800">
                        bboxes: {chunk.bboxes.length}
                      </span>
                    </div>

                    <p className="mt-2 line-clamp-3 text-xs leading-relaxed text-slate-600">
                      {chunk.text}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
