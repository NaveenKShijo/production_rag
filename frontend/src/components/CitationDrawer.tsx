import { FileText, X } from "lucide-react";

import type { Citation } from "../types";

interface CitationDrawerProps {
  citation: Citation | null;
  onClose: () => void;
}

export function CitationDrawer({ citation, onClose }: CitationDrawerProps) {
  if (!citation) return null;
  const score = Math.round(citation.score * 100);

  return (
    <div className="drawer-backdrop fixed inset-0 z-50 flex justify-end" onMouseDown={onClose}>
      <aside
        className="citation-drawer flex h-full w-full max-w-[440px] flex-col bg-white shadow-2xl"
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-title"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="flex items-start justify-between border-b border-slate-200 px-6 py-5">
          <div>
            <p className="text-[11px] font-bold uppercase tracking-[0.12em] text-indigo-600">
              Source citation · doc {citation.doc_id}
            </p>
            <h2 id="citation-title" className="mt-2 text-lg font-bold tracking-tight text-slate-900">
              Retrieved passage
            </h2>
          </div>
          <button className="icon-button h-9 w-9" type="button" onClick={onClose} aria-label="Close citation">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto px-6 py-6">
          <div className="flex items-start gap-3 rounded-2xl bg-slate-50 p-4">
            <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-white text-indigo-600 shadow-sm ring-1 ring-slate-200">
              <FileText className="h-5 w-5" />
            </span>
            <div className="min-w-0">
              <p className="break-words text-sm font-semibold text-slate-900">{citation.filename}</p>
              <p className="mt-1 text-xs text-slate-500">
                {[citation.section_title, citation.page_number != null ? `Page ${citation.page_number}` : null]
                  .filter(Boolean)
                  .join(" · ") || "Source location not provided"}
              </p>
            </div>
          </div>

          <section>
            <div className="mb-2 flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">
                Reranker score
              </h3>
              <span className="font-mono text-sm font-semibold text-slate-800">
                {citation.score.toFixed(3)}
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-100">
              <div className="h-full rounded-full bg-indigo-500" style={{ width: `${score}%` }} />
            </div>
          </section>

          <section>
            <h3 className="mb-2 text-xs font-bold uppercase tracking-[0.1em] text-slate-500">
              Retrieved passage
            </h3>
            <blockquote className="rounded-2xl border border-slate-200 bg-white p-4 text-sm leading-7 text-slate-700 shadow-sm">
              {citation.snippet}
            </blockquote>
          </section>
        </div>

        <div className="border-t border-slate-200 px-6 py-4">
          <p className="text-xs leading-5 text-slate-500">
            This passage was retrieved from your uploaded documents to support the answer.
          </p>
        </div>
      </aside>
    </div>
  );
}
