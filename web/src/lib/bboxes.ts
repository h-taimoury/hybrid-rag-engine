import type { BBoxRect } from "../types/api";

export interface NormalizedBoxStyle {
  leftPct: number;
  topPct: number;
  widthPct: number;
  heightPct: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * Converts PyMuPDF top-left PDF point rectangles into zoom-invariant
 * percentage coordinates clamped within [0, 100].
 */
export function normalizeBBoxRects(rects: BBoxRect[]): NormalizedBoxStyle[] {
  const results: NormalizedBoxStyle[] = [];

  for (const rect of rects) {
    if (
      !Number.isFinite(rect.page_w) ||
      !Number.isFinite(rect.page_h) ||
      rect.page_w <= 0 ||
      rect.page_h <= 0
    ) {
      continue;
    }

    const x0 = clamp((rect.x0 / rect.page_w) * 100, 0, 100);
    const y0 = clamp((rect.y0 / rect.page_h) * 100, 0, 100);
    const x1 = clamp((rect.x1 / rect.page_w) * 100, 0, 100);
    const y1 = clamp((rect.y1 / rect.page_h) * 100, 0, 100);

    const widthPct = x1 - x0;
    const heightPct = y1 - y0;

    if (widthPct <= 0.05 || heightPct <= 0.05) {
      continue;
    }

    results.push({
      leftPct: Number(x0.toFixed(3)),
      topPct: Number(y0.toFixed(3)),
      widthPct: Number(widthPct.toFixed(3)),
      heightPct: Number(heightPct.toFixed(3)),
    });
  }

  return results;
}
