import { useEffect, useMemo, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import {
  ChevronLeft,
  ChevronRight,
  FileText,
  Highlighter,
  Quote,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { normalizeBBoxRects } from "../lib/bboxes";
import type { DocumentInfo, PdfFocusTarget } from "../types/api";

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

interface PdfViewerPaneProps {
  documents: DocumentInfo[];
  focus: PdfFocusTarget | null;
  onFocusChange: (next: PdfFocusTarget) => void;
}

export function PdfViewerPane({
  documents,
  focus,
  onFocusChange,
}: PdfViewerPaneProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pdfDocRef = useRef<pdfjsLib.PDFDocumentProxy | null>(null);

  const [loadedDocId, setLoadedDocId] = useState<string | null>(null);
  const [numPages, setNumPages] = useState<number>(1);
  const [scale, setScale] = useState<number>(1.0);
  const [containerWidth, setContainerWidth] = useState<number>(640);
  const [showHighlights, setShowHighlights] = useState<boolean>(true);
  const [loadingPdf, setLoadingPdf] = useState<boolean>(false);
  const [renderingPage, setRenderingPage] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const activeDocId = focus?.docId ?? documents[0]?.doc_id ?? null;
  const activePage = Math.max(1, Math.min(focus?.pageNumber ?? 1, numPages));

  const normalizedBoxes = useMemo(
    () => normalizeBBoxRects(focus?.bboxes ?? []),
    [focus?.bboxes],
  );

  // Track pane width for crisp responsive Fit-Width rendering
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width;
      if (width && width > 120) {
        setContainerWidth(width - 32);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Load PDF document when activeDocId changes
  useEffect(() => {
    if (!activeDocId) return;
    let cancelled = false;
    setLoadingPdf(true);
    setError(null);

    const loadingTask = pdfjsLib.getDocument({
      url: `/api/v1/documents/${activeDocId}/pdf`,
      withCredentials: false,
    });

    loadingTask.promise
      .then((doc) => {
        if (cancelled) {
          void doc.destroy();
          return;
        }
        if (pdfDocRef.current && pdfDocRef.current !== doc) {
          void pdfDocRef.current.destroy();
        }
        pdfDocRef.current = doc;
        setNumPages(doc.numPages);
        setLoadedDocId(activeDocId);
        setLoadingPdf(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(
          err instanceof Error ? err.message : "Failed to load PDF document.",
        );
        setLoadingPdf(false);
      });

    return () => {
      cancelled = true;
      void loadingTask.destroy();
    };
  }, [activeDocId]);

  // Render active page onto HiDPI canvas with strict cancellation
  useEffect(() => {
    const pdfDoc = pdfDocRef.current;
    const canvas = canvasRef.current;
    if (!pdfDoc || !canvas || loadedDocId !== activeDocId) return;

    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;
    setRenderingPage(true);

    pdfDoc
      .getPage(activePage)
      .then((page) => {
        if (cancelled) return;
        const baseViewport = page.getViewport({ scale: 1 });
        const fitScale = Math.max(0.5, containerWidth / baseViewport.width);
        const effectiveScale = fitScale * scale;
        const viewport = page.getViewport({ scale: effectiveScale });
        const dpr = window.devicePixelRatio || 1;

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        renderTask = page.render({
          canvasContext: ctx,
          viewport,
          transform: dpr !== 1 ? [dpr, 0, 0, dpr, 0, 0] : undefined,
        });

        return renderTask.promise;
      })
      .then(() => {
        if (!cancelled) setRenderingPage(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (
          err &&
          typeof err === "object" &&
          "name" in err &&
          err.name === "RenderingCancelledException"
        ) {
          return;
        }
        setError(
          err instanceof Error ? err.message : "Failed to render PDF page.",
        );
        setRenderingPage(false);
      });

    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [activeDocId, activePage, containerWidth, loadedDocId, scale]);

  const jumpToPage = (pageNum: number) => {
    if (!activeDocId) return;
    const bounded = Math.max(1, Math.min(pageNum, numPages));
    onFocusChange({
      docId: activeDocId,
      pageNumber: bounded,
      bboxes: bounded === focus?.pageNumber ? (focus?.bboxes ?? []) : [],
      quoteText: bounded === focus?.pageNumber ? focus?.quoteText : undefined,
      sectionHeader:
        bounded === focus?.pageNumber ? focus?.sectionHeader : undefined,
    });
  };

  return (
    <section className="flex h-full flex-col bg-slate-100/80">
      {/* PDF Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-2.5">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-slate-500" />
          <select
            aria-label="Active PDF document"
            value={activeDocId ?? ""}
            onChange={(e) => {
              if (!e.target.value) return;
              onFocusChange({
                docId: e.target.value,
                pageNumber: 1,
                bboxes: [],
              });
            }}
            className="max-w-[230px] truncate rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800 focus:border-indigo-500 focus:outline-none"
          >
            {documents.map((doc) => (
              <option key={doc.doc_id} value={doc.doc_id}>
                {doc.title} ({doc.doc_id})
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          {/* Page Controls */}
          <div className="flex items-center rounded-md border border-slate-200 bg-slate-50">
            <button
              type="button"
              onClick={() => jumpToPage(activePage - 1)}
              disabled={activePage <= 1}
              className="p-1 text-slate-600 hover:text-slate-900 disabled:opacity-35"
              aria-label="Previous page"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span className="px-2 font-mono text-xs text-slate-700">
              {activePage} / {numPages}
            </span>
            <button
              type="button"
              onClick={() => jumpToPage(activePage + 1)}
              disabled={activePage >= numPages}
              className="p-1 text-slate-600 hover:text-slate-900 disabled:opacity-35"
              aria-label="Next page"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>

          {/* Zoom Controls */}
          <div className="flex items-center rounded-md border border-slate-200 bg-slate-50">
            <button
              type="button"
              onClick={() =>
                setScale((s) => Math.max(0.6, Number((s - 0.15).toFixed(2))))
              }
              className="p-1 text-slate-600 hover:text-slate-900"
              aria-label="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setScale(1.0)}
              className="px-1.5 font-mono text-[11px] text-slate-600 hover:text-slate-900"
              title="Reset to fit width"
            >
              {Math.round(scale * 100)}%
            </button>
            <button
              type="button"
              onClick={() =>
                setScale((s) => Math.min(2.0, Number((s + 0.15).toFixed(2))))
              }
              className="p-1 text-slate-600 hover:text-slate-900"
              aria-label="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Highlight Toggle */}
          <button
            type="button"
            onClick={() => setShowHighlights((prev) => !prev)}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition ${
              showHighlights && normalizedBoxes.length > 0
                ? "border-amber-300 bg-amber-50 text-amber-800"
                : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
            }`}
            title="Toggle bounding-box highlight overlays"
          >
            <Highlighter className="h-3.5 w-3.5" />
            {normalizedBoxes.length > 0 ? normalizedBoxes.length : "Boxes"}
          </button>
        </div>
      </div>

      {/* Quoted Passage Fallback Card */}
      {focus?.quoteText && (
        <div className="border-b border-amber-200 bg-amber-50/90 px-4 py-2.5 text-xs text-amber-950">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 font-semibold">
              <Quote className="h-3.5 w-3.5 text-amber-700" />
              <span>
                Cited Passage — {focus.docId}:p.{focus.pageNumber}
              </span>
              {focus.sectionHeader && (
                <span className="font-normal text-amber-800">
                  ({focus.sectionHeader})
                </span>
              )}
            </div>
            <span className="font-mono text-[10px] text-amber-700">
              {normalizedBoxes.length > 0
                ? `${normalizedBoxes.length} bbox rects highlighted`
                : "Quote fallback (no bbox rects)"}
            </span>
          </div>
          <p className="mt-1 line-clamp-3 leading-relaxed text-amber-900">
            {focus.quoteText}
          </p>
        </div>
      )}

      {/* PDF Canvas + Normalized BBox Overlay */}
      <div
        ref={containerRef}
        className="relative flex flex-1 justify-center overflow-auto p-4"
      >
        {error ? (
          <div className="my-auto max-w-md rounded-xl border border-rose-200 bg-white p-5 text-center text-xs text-rose-700 shadow-xs">
            <p className="font-semibold">PDF Viewer Error</p>
            <p className="mt-1">{error}</p>
          </div>
        ) : !activeDocId ? (
          <div className="my-auto text-xs text-slate-500">
            Loading indexed documents...
          </div>
        ) : (
          <div className="relative h-fit w-fit rounded bg-white shadow-md ring-1 ring-slate-200">
            {(loadingPdf || renderingPage) && (
              <div className="absolute right-2 top-2 z-20 rounded bg-slate-900/80 px-2 py-0.5 font-mono text-[10px] text-white">
                {loadingPdf ? "Loading PDF..." : "Rendering..."}
              </div>
            )}
            <canvas ref={canvasRef} className="block rounded" />
            {showHighlights && normalizedBoxes.length > 0 && (
              <div
                aria-label="Citation bounding box highlights"
                className="pointer-events-none absolute inset-0 z-10 overflow-hidden rounded"
              >
                {normalizedBoxes.map((box, idx) => (
                  <div
                    key={idx}
                    style={{
                      left: `${box.leftPct}%`,
                      top: `${box.topPct}%`,
                      width: `${box.widthPct}%`,
                      height: `${box.heightPct}%`,
                    }}
                    className="absolute rounded-[2px] bg-amber-300/40 ring-1 ring-amber-500/60"
                  />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
