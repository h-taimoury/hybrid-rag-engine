import { Fragment, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  RefreshCw,
  XCircle,
} from "lucide-react";
import type {
  EvalCaseRecord,
  EvalListResponse,
  EvalRunDetail,
  EvalRunSummary,
} from "../types/api";

function fmtPct(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function fmtMs(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${value.toFixed(1)} ms`;
}

export function EvalSuiteView() {
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [detail, setDetail] = useState<EvalRunDetail | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [expandedCaseId, setExpandedCaseId] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/v1/evals?limit=20");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as EvalListResponse;
      setRuns(data.runs);
      const firstId = data.latest?.run_id ?? data.runs[0]?.run_id ?? "";
      setSelectedRunId(firstId);
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err.message : "Failed to load evaluation runs.",
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadRuns();
  }, []);

  useEffect(() => {
    if (!selectedRunId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    fetch(`/api/v1/evals/${encodeURIComponent(selectedRunId)}`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<EvalRunDetail>;
      })
      .then((data) => {
        if (!cancelled) {
          setDetail(data);
          setExpandedCaseId(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load evaluation run details.",
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedRunId]);

  const cases: EvalCaseRecord[] = useMemo(
    () => detail?.cases_json?.cases ?? [],
    [detail],
  );

  const categories = useMemo(() => {
    const unique = new Set(cases.map((c) => c.category));
    return ["all", ...Array.from(unique)];
  }, [cases]);

  const filteredCases = useMemo(
    () =>
      categoryFilter === "all"
        ? cases
        : cases.filter((c) => c.category === categoryFilter),
    [cases, categoryFilter],
  );

  const gates = detail?.cases_json?.gates;
  const stageLatencies = detail?.cases_json?.stage_latencies_ms;
  const meta = detail?.cases_json?.meta;

  const kpis = detail
    ? [
        {
          label: "Recall@5",
          value: fmtPct(detail.recall_at_5),
          target: "Gate ≥ 85.0%",
          passed:
            gates?.checks?.recall_at_5 ?? (detail.recall_at_5 ?? 0) >= 0.85,
        },
        {
          label: "MRR",
          value: fmtPct(detail.mrr),
          target: "Gate ≥ 70.0%",
          passed: gates?.checks?.mrr ?? (detail.mrr ?? 0) >= 0.7,
        },
        {
          label: "Citation Faithfulness",
          value: fmtPct(detail.citation_faithfulness),
          target: detail.tier === "tier1_ci" ? "Gate = 100%" : "Gate ≥ 90.0%",
          passed:
            gates?.checks?.citation_faithfulness ??
            (detail.citation_faithfulness ?? 0) >= 0.9,
        },
        {
          label: "Refusal Accuracy",
          value: fmtPct(detail.refusal_accuracy),
          target: "Gate ≥ 90.0%",
          passed:
            gates?.checks?.refusal_accuracy ??
            (detail.refusal_accuracy ?? 0) >= 0.9,
        },
        {
          label: "Guardrail Catch Rate",
          value: fmtPct(detail.guardrail_catch_rate),
          target: "Gate = 100%",
          passed:
            gates?.checks?.guardrail_catch_rate ??
            (detail.guardrail_catch_rate ?? 0) >= 1.0,
        },
        {
          label: "p95 Latency",
          value: fmtMs(detail.p95_latency_ms),
          target: stageLatencies?.retrieval_p95
            ? `Retrieval p95: ${fmtMs(stageLatencies.retrieval_p95)}`
            : "End-to-end p95",
          passed: true,
        },
      ]
    : [];

  return (
    <main className="mx-auto flex h-full w-full max-w-7xl flex-col gap-5 overflow-y-auto px-4 py-5 sm:px-6">
      {/* Top Bar: Historical Run Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Automated RAG Evaluation Suite
          </h2>
          <p className="text-xs text-slate-500">
            32-case calibrated golden benchmark (semantic, exact SKU, financial
            tables, refusal traps, and prompt-injection/PII guardrails).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select evaluation run"
            value={selectedRunId}
            onChange={(e) => setSelectedRunId(e.target.value)}
            disabled={runs.length === 0}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
          >
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                [{run.tier}] {run.dataset_version} · {run.git_sha.slice(0, 7)} ·{" "}
                {new Date(run.created_at).toLocaleString()}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void loadRuns()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
          Failed to load evaluations: {error}
        </div>
      )}

      {loading && !detail ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
          Loading evaluation benchmark results...
        </div>
      ) : !detail ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-xs text-slate-500">
          No evaluation runs found yet. Run{" "}
          <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono">
            docker compose exec api python -m app.evals --tier tier1_ci
            --export-baseline
          </code>
          .
        </div>
      ) : (
        <>
          {/* Run Metadata & Overall Gate Banner */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {detail.gate_passed ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 font-semibold text-emerald-800">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  ALL GATES PASSED
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2.5 py-0.5 font-semibold text-rose-800">
                  <XCircle className="h-3.5 w-3.5" />
                  GATE FAILED
                </span>
              )}
              <span className="rounded bg-indigo-50 px-2 py-0.5 font-mono text-indigo-700">
                {detail.tier}
              </span>
              <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 font-mono text-slate-600">
                <Database className="h-3 w-3" />
                {detail.source}
              </span>
              {meta?.model_id && (
                <span className="font-mono text-slate-600">
                  model: {meta.model_id}
                </span>
              )}
              {meta?.judge_model && (
                <span className="font-mono text-slate-600">
                  judge: {meta.judge_model}
                </span>
              )}
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] text-slate-500">
              {meta?.estimated_cost_usd !== undefined &&
                meta?.estimated_cost_usd !== null && (
                  <span>cost: ${meta.estimated_cost_usd.toFixed(4)}</span>
                )}
              <span>cases: {meta?.total_cases ?? cases.length}</span>
            </div>
          </div>

          {/* 6 Headline KPI Cards */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-6">
            {kpis.map((kpi) => (
              <div
                key={kpi.label}
                className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[11px] font-medium text-slate-500">
                    {kpi.label}
                  </span>
                  {kpi.passed ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5 text-rose-500" />
                  )}
                </div>
                <p className="mt-1.5 font-mono text-xl font-bold text-slate-900">
                  {kpi.value}
                </p>
                <p className="mt-1 text-[11px] text-slate-500">{kpi.target}</p>
              </div>
            ))}
          </div>

          {/* Per-Case Drill-Down Table */}
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-700">
                Per-Case Diagnostics ({filteredCases.length})
              </h3>
              <div className="flex flex-wrap gap-1">
                {categories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setCategoryFilter(cat)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                      categoryFilter === cat
                        ? "bg-slate-900 text-white"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-500">
                  <tr>
                    <th className="w-8 px-3 py-2.5" />
                    <th className="px-3 py-2.5">Case ID</th>
                    <th className="px-3 py-2.5">Category</th>
                    <th className="px-3 py-2.5">Status</th>
                    <th className="px-3 py-2.5">Hit@5</th>
                    <th className="px-3 py-2.5">MRR</th>
                    <th className="px-3 py-2.5">Faithfulness</th>
                    <th className="px-3 py-2.5">Retrieval</th>
                    <th className="px-3 py-2.5">E2E</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredCases.map((c) => {
                    const isExpanded = expandedCaseId === c.id;
                    const isSkipped = c.status === "skipped_in_mock";
                    return (
                      <Fragment key={c.id}>
                        <tr
                          onClick={() =>
                            setExpandedCaseId(isExpanded ? null : c.id)
                          }
                          className="cursor-pointer transition hover:bg-slate-50"
                        >
                          <td className="px-3 py-2.5 text-slate-400">
                            {isExpanded ? (
                              <ChevronDown className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5" />
                            )}
                          </td>
                          <td className="px-3 py-2.5 font-mono font-medium text-slate-900">
                            {c.id}
                          </td>
                          <td className="px-3 py-2.5">
                            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-700">
                              {c.category}
                            </span>
                          </td>
                          <td className="px-3 py-2.5">
                            {isSkipped ? (
                              <span className="rounded-full bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-600">
                                skipped_in_mock
                              </span>
                            ) : c.passed ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                                <CheckCircle2 className="h-3 w-3" />
                                Pass
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700">
                                <XCircle className="h-3 w-3" />
                                Fail
                              </span>
                            )}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-700">
                            {typeof c.hit_at_5 === "boolean"
                              ? c.hit_at_5
                                ? "1.00"
                                : "0.00"
                              : typeof c.hit_at_5 === "number"
                                ? c.hit_at_5.toFixed(2)
                                : "—"}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-700">
                            {c.mrr !== undefined && c.mrr !== null
                              ? c.mrr.toFixed(2)
                              : "—"}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-700">
                            {fmtPct(c.faithfulness)}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-600">
                            {fmtMs(c.retrieval_ms)}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-slate-600">
                            {fmtMs(c.e2e_ms)}
                          </td>
                        </tr>

                        {isExpanded && (
                          <tr className="bg-slate-50/80">
                            <td colSpan={9} className="px-6 py-3.5">
                              <div className="space-y-2.5 text-xs">
                                {c.query && (
                                  <p className="text-slate-800">
                                    <span className="font-semibold text-slate-500">
                                      Query:{" "}
                                    </span>
                                    {c.query}
                                  </p>
                                )}

                                <div className="flex flex-wrap gap-3 font-mono text-[11px] text-slate-600">
                                  {c.expected_doc_id && (
                                    <span>
                                      expected: {c.expected_doc_id} (pp.{" "}
                                      {(c.expected_pages ?? []).join(", ")})
                                    </span>
                                  )}
                                  {c.refusal_layer && (
                                    <span>layer: {c.refusal_layer}</span>
                                  )}
                                  {c.refusal_reason && (
                                    <span>refusal: {c.refusal_reason}</span>
                                  )}
                                  {c.valid_tags && c.valid_tags.length > 0 && (
                                    <span>
                                      valid tags: {c.valid_tags.join(" ")}
                                    </span>
                                  )}
                                  {c.unverified_tags &&
                                    c.unverified_tags.length > 0 && (
                                      <span className="text-rose-700">
                                        unverified:{" "}
                                        {c.unverified_tags.join(" ")}
                                      </span>
                                    )}
                                </div>

                                {c.top_chunks && c.top_chunks.length > 0 && (
                                  <div>
                                    <span className="text-[11px] font-semibold text-slate-500">
                                      Top Retrieved Pages:{" "}
                                    </span>
                                    <span className="font-mono text-[11px] text-slate-700">
                                      {c.top_chunks
                                        .map(
                                          (tc) =>
                                            `${tc.doc_id}:p.${tc.page ?? tc.page_number ?? "?"}`,
                                        )
                                        .join(" · ")}
                                    </span>
                                  </div>
                                )}

                                {c.judge_claims &&
                                  c.judge_claims.length > 0 && (
                                    <div className="space-y-1">
                                      <p className="text-[11px] font-semibold text-slate-600">
                                        Atomic Claim Entailment Verdicts
                                      </p>
                                      <ul className="space-y-1">
                                        {c.judge_claims.map((cl, idx) => (
                                          <li
                                            key={idx}
                                            className="flex items-start gap-2 rounded border border-slate-200 bg-white px-2.5 py-1.5 text-[11px]"
                                          >
                                            {cl.supported ? (
                                              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" />
                                            ) : (
                                              <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-500" />
                                            )}
                                            <div>
                                              <p className="text-slate-800">
                                                {cl.claim}
                                              </p>
                                              {cl.reason && (
                                                <p className="text-slate-500">
                                                  {cl.reason}
                                                </p>
                                              )}
                                            </div>
                                          </li>
                                        ))}
                                      </ul>
                                    </div>
                                  )}
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </main>
  );
}
