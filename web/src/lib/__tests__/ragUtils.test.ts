import { describe, expect, it } from "vitest";
import { normalizeBBoxRects } from "../bboxes";
import { findChunkForCitation, parseCitationSegments } from "../citations";
import { extractSSEFrames } from "../sse";
import type { ChunkHit } from "../../types/api";

describe("extractSSEFrames", () => {
  it("parses multiple SSE events and preserves incomplete trailing chunks", () => {
    const chunk1 =
      'event: meta\ndata: {"correlation_id":"abc","cache_hit":false}\n\n' +
      'event: token\ndata: {"delta":"Hello [bosch-bme680';
    const first = extractSSEFrames(chunk1);

    expect(first.frames).toHaveLength(1);
    expect(first.frames[0].event).toBe("meta");
    expect(first.remainder).toContain("event: token");

    const second = extractSSEFrames(`${first.remainder}:p.7]"}\n\n`);
    expect(second.frames).toHaveLength(1);
    expect(second.frames[0].event).toBe("token");
    expect(JSON.parse(second.frames[0].data)).toEqual({
      delta: "Hello [bosch-bme680:p.7]",
    });
    expect(second.remainder).toBe("");
  });
});

describe("parseCitationSegments", () => {
  it("extracts complete [doc_id:p.X] citations and leaves partial tags untouched", () => {
    const segments = parseCitationSegments(
      "Supply is 1.71 V–3.6 V [bosch-bme680:p.7] and PrivateLink [aws-apigw-private:p.14] partial [alphabet-10q:p.",
    );

    expect(segments).toEqual([
      { type: "text", value: "Supply is 1.71 V–3.6 V " },
      {
        type: "citation",
        raw: "[bosch-bme680:p.7]",
        docId: "bosch-bme680",
        pageNumber: 7,
      },
      { type: "text", value: " and PrivateLink " },
      {
        type: "citation",
        raw: "[aws-apigw-private:p.14]",
        docId: "aws-apigw-private",
        pageNumber: 14,
      },
      { type: "text", value: " partial [alphabet-10q:p." },
    ]);
  });

  it("matches clicked citation to its corresponding retrieved ChunkHit", () => {
    const chunks: ChunkHit[] = [
      {
        chunk_id: "c1",
        doc_id: "bosch-bme680",
        page_number: 7,
        section_header: "Electrical Characteristics",
        dense_score: 0.82,
        bm25_score: 24.5,
        rrf_score: 0.032,
        text: "VDD 1.71 V to 3.6 V",
        bboxes: [],
      },
    ];
    expect(findChunkForCitation(chunks, "bosch-bme680", 7)?.chunk_id).toBe(
      "c1",
    );
    expect(findChunkForCitation(chunks, "bosch-bme680", 99)).toBeUndefined();
  });
});

describe("normalizeBBoxRects", () => {
  it("converts PDF point rects into clamped percentages and drops invalid rects", () => {
    const rects = normalizeBBoxRects([
      { x0: 60, y0: 100, x1: 300, y1: 120, page_w: 600, page_h: 800 },
      { x0: -10, y0: 0, x1: 650, y1: 820, page_w: 600, page_h: 800 },
      { x0: 10, y0: 10, x1: 20, y1: 20, page_w: 0, page_h: 800 },
    ]);

    expect(rects).toEqual([
      { leftPct: 10, topPct: 12.5, widthPct: 40, heightPct: 2.5 },
      { leftPct: 0, topPct: 0, widthPct: 100, heightPct: 100 },
    ]);
  });
});
