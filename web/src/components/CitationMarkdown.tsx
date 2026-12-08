import {
  Children,
  cloneElement,
  isValidElement,
  type ReactElement,
  type ReactNode,
} from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { parseCitationSegments } from "../lib/citations";

interface CitationMarkdownProps {
  markdown: string;
  unverifiedCitations?: string[];
  onCitationClick: (docId: string, pageNumber: number) => void;
}

export function CitationMarkdown({
  markdown,
  unverifiedCitations = [],
  onCitationClick,
}: CitationMarkdownProps) {
  const unverifiedSet = new Set(unverifiedCitations);

  const transformNode = (node: ReactNode, keyPrefix: string): ReactNode => {
    if (typeof node === "string") {
      const segments = parseCitationSegments(node);
      if (segments.length === 1 && segments[0].type === "text") {
        return node;
      }
      return segments.map((seg, idx) => {
        if (seg.type === "text") {
          return <span key={`${keyPrefix}-t-${idx}`}>{seg.value}</span>;
        }
        const isUnverified = unverifiedSet.has(seg.raw);
        return (
          <button
            key={`${keyPrefix}-c-${idx}`}
            type="button"
            onClick={() => onCitationClick(seg.docId, seg.pageNumber)}
            title={
              isUnverified
                ? `Unverified citation ${seg.raw} (not found in retrieved top-5 chunks)`
                : `Jump to ${seg.docId} page ${seg.pageNumber}`
            }
            className={`mx-0.5 inline-flex items-center gap-1 rounded px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium transition ${
              isUnverified
                ? "border border-amber-300 bg-amber-50 text-amber-800 hover:bg-amber-100"
                : "border border-indigo-200 bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
            }`}
          >
            <span>
              {seg.docId}:p.{seg.pageNumber}
            </span>
            {isUnverified && (
              <span className="text-[10px] font-semibold">!</span>
            )}
          </button>
        );
      });
    }

    if (Array.isArray(node)) {
      return node.map((child, idx) =>
        transformNode(child, `${keyPrefix}-${idx}`),
      );
    }

    if (isValidElement<{ children?: ReactNode }>(node)) {
      const el = node as ReactElement<{ children?: ReactNode }>;
      if (el.props.children === undefined) {
        return el;
      }
      return cloneElement(el, {
        ...el.props,
        children: Children.map(el.props.children, (child, idx) =>
          transformNode(child, `${keyPrefix}-e-${idx}`),
        ),
      });
    }

    return node;
  };

  const components: Components = {
    p: ({ children }) => <p>{transformNode(children, "p")}</p>,
    li: ({ children }) => <li>{transformNode(children, "li")}</li>,
    td: ({ children }) => <td>{transformNode(children, "td")}</td>,
    th: ({ children }) => <th>{transformNode(children, "th")}</th>,
    blockquote: ({ children }) => (
      <blockquote className="border-l-2 border-slate-300 pl-3 text-slate-600">
        {transformNode(children, "bq")}
      </blockquote>
    ),
  };

  return (
    <div className="markdown-body">
      <Markdown remarkPlugins={[remarkGfm]} components={components}>
        {markdown}
      </Markdown>
    </div>
  );
}
