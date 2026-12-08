import {
  Activity,
  BarChart3,
  BookOpen,
  ExternalLink,
  FileSearch,
} from "lucide-react";
import type { HealthResponse } from "../types/api";

export type ActiveTab = "workspace" | "evals";

interface HeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthResponse | null;
}

export function Header({ activeTab, onTabChange, health }: HeaderProps) {
  const isHealthy = health?.status === "ok" && health.postgres && health.qdrant;

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-2.5 shadow-xs">
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
          <FileSearch className="h-4 w-4" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold tracking-tight text-slate-900">
              Hybrid RAG Engine
            </h1>
            {health?.version && (
              <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600">
                v{health.version}
              </span>
            )}
          </div>
          <p className="text-[11px] text-slate-500">
            Dense + BM25 RRF · Guardrails · Semantic Cache · Claim Eval
          </p>
        </div>
      </div>

      <nav
        aria-label="Primary views"
        className="flex items-center rounded-lg bg-slate-100 p-1"
      >
        <button
          type="button"
          onClick={() => onTabChange("workspace")}
          className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
            activeTab === "workspace"
              ? "bg-white text-slate-900 shadow-xs"
              : "text-slate-600 hover:text-slate-900"
          }`}
        >
          <BookOpen className="h-3.5 w-3.5" />
          Document Workspace
        </button>
        <button
          type="button"
          onClick={() => onTabChange("evals")}
          className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
            activeTab === "evals"
              ? "bg-white text-slate-900 shadow-xs"
              : "text-slate-600 hover:text-slate-900"
          }`}
        >
          <BarChart3 className="h-3.5 w-3.5" />
          Eval Suite
        </button>
      </nav>

      <div className="flex items-center gap-2.5 text-xs">
        <div
          className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] ${
            health === null
              ? "border-slate-200 bg-slate-50 text-slate-500"
              : isHealthy
                ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                : "border-amber-200 bg-amber-50 text-amber-700"
          }`}
          title={
            health
              ? `Postgres: ${health.postgres ? "up" : "down"} | Qdrant: ${health.qdrant ? "up" : "down"} | Provider: ${health.llm_provider ?? "n/a"}`
              : "Checking /health..."
          }
        >
          <Activity className="h-3 w-3" />
          <span>
            {health === null
              ? "Connecting..."
              : `${health.model_id ?? health.llm_provider ?? "ready"}`}
          </span>
        </div>

        <a
          href="/docs"
          target="_blank"
          rel="noreferrer"
          className="hidden items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50 hover:text-slate-900 sm:inline-flex"
        >
          OpenAPI
          <ExternalLink className="h-3 w-3" />
        </a>
        <a
          href="/metrics"
          target="_blank"
          rel="noreferrer"
          className="hidden items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50 hover:text-slate-900 md:inline-flex"
        >
          Metrics
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>
    </header>
  );
}
