import type {
  SSEDoneEvent,
  SSEMetaEvent,
  SSERefusalEvent,
  SSETokenEvent,
} from "../types/api";

export interface ParsedSSEFrame {
  event: string;
  data: string;
}

/**
 * Incrementally parses SSE event frames from an arbitrary chunk stream.
 * Returns completed frames plus any trailing partial buffer.
 */
export function extractSSEFrames(buffer: string): {
  frames: ParsedSSEFrame[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const frames: ParsedSSEFrame[] = [];

  for (const block of blocks) {
    const trimmed = block.trim();
    if (!trimmed) continue;

    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of trimmed.split("\n")) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length > 0) {
      frames.push({ event: eventName, data: dataLines.join("\n") });
    }
  }

  return { frames, remainder };
}

export interface QueryStreamHandlers {
  onMeta: (payload: SSEMetaEvent) => void;
  onToken: (payload: SSETokenEvent) => void;
  onRefusal: (payload: SSERefusalEvent) => void;
  onDone: (payload: SSEDoneEvent) => void;
}

export async function streamQuery(
  params: { query: string; doc_id: string | null },
  handlers: QueryStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/v1/query", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(params),
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed with HTTP ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // keep status fallback
    }
    throw new Error(detail);
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchFrame = (frame: ParsedSSEFrame) => {
    const parsed = JSON.parse(frame.data) as unknown;
    switch (frame.event) {
      case "meta":
        handlers.onMeta(parsed as SSEMetaEvent);
        break;
      case "token":
        handlers.onToken(parsed as SSETokenEvent);
        break;
      case "refusal":
        handlers.onRefusal(parsed as SSERefusalEvent);
        break;
      case "done":
        handlers.onDone(parsed as SSEDoneEvent);
        break;
      default:
        break;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
      const { frames, remainder } = extractSSEFrames(buffer);
      buffer = remainder;
      for (const frame of frames) {
        dispatchFrame(frame);
      }
    }
    if (done) {
      if (buffer.trim()) {
        const { frames } = extractSSEFrames(`${buffer}\n\n`);
        for (const frame of frames) {
          dispatchFrame(frame);
        }
      }
      break;
    }
  }
}
