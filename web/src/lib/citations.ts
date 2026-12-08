import type { ChunkHit } from "../types/api";

export const CITATION_REGEX = /\[([a-z0-9-]+):p\.(\d+)\]/g;

export type CitationSegment =
  | { type: "text"; value: string }
  | { type: "citation"; raw: string; docId: string; pageNumber: number };

/**
 * Splits text into plain-text runs and complete [doc_id:p.X] citation tokens.
 * Partial tags during SSE streaming remain plain text until the closing ']'.
 */
export function parseCitationSegments(text: string): CitationSegment[] {
  const segments: CitationSegment[] = [];
  const regex = new RegExp(CITATION_REGEX.source, "g");
  let lastIndex = 0;

  for (const match of text.matchAll(regex)) {
    const index = match.index ?? 0;
    if (index > lastIndex) {
      segments.push({ type: "text", value: text.slice(lastIndex, index) });
    }
    const pageNumber = Number.parseInt(match[2], 10);
    segments.push({
      type: "citation",
      raw: match[0],
      docId: match[1],
      pageNumber,
    });
    lastIndex = index + match[0].length;
  }

  if (lastIndex < text.length) {
    segments.push({ type: "text", value: text.slice(lastIndex) });
  }

  return segments;
}

/**
 * Finds the highest-ranked retrieved chunk matching a clicked [doc_id:p.X] chip.
 */
export function findChunkForCitation(
  chunks: ChunkHit[],
  docId: string,
  pageNumber: number,
): ChunkHit | undefined {
  return chunks.find((c) => c.doc_id === docId && c.page_number === pageNumber);
}
