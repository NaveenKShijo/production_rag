import { useRef, useState } from "react";
import {
  FileText,
  Files,
  FolderOpen,
  LoaderCircle,
  Plus,
  Sparkles,
  Trash2,
  UploadCloud,
} from "lucide-react";

import type { RagDocument } from "../types";
import { StatusBadge } from "./StatusBadge";

interface DocumentSidebarProps {
  documents: RagDocument[];
  selectedDocumentIds: Set<string>;
  uploading: boolean;
  onUpload: (files: File[]) => void;
  onDelete: (document: RagDocument) => void;
  onToggleDocument: (documentId: string) => void;
}

export function DocumentSidebar({
  documents,
  selectedDocumentIds,
  uploading,
  onUpload,
  onDelete,
  onToggleDocument,
}: DocumentSidebarProps) {
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const selectedCount = selectedDocumentIds.size;

  function handleFiles(files: FileList | null) {
    if (files?.length) onUpload(Array.from(files));
    if (fileInput.current) fileInput.current.value = "";
  }

  return (
    <aside className="sidebar-shell flex w-full shrink-0 flex-col border-b border-slate-200 bg-white lg:h-screen lg:w-[350px] lg:border-b-0 lg:border-r">
      <div className="flex items-center gap-3 px-6 pb-6 pt-7">
        <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-indigo-600 text-white shadow-lg shadow-indigo-200">
          <Sparkles className="h-5 w-5" />
        </div>
        <div>
          <p className="text-[17px] font-bold tracking-tight text-slate-900">Groundwork</p>
          <p className="text-xs font-medium text-slate-500">Your documents, understood</p>
        </div>
      </div>

      <div className="px-5">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-bold text-slate-900">Your library</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              {documents.length} {documents.length === 1 ? "document" : "documents"}
            </p>
          </div>
          <button
            className="icon-button h-8 w-8"
            type="button"
            aria-label="Choose documents to upload"
            onClick={() => fileInput.current?.click()}
          >
            <Plus className="h-4 w-4" />
          </button>
        </div>

        <button
          type="button"
          className={`upload-zone group flex w-full flex-col items-center justify-center rounded-2xl border border-dashed px-4 py-5 text-center transition ${dragging ? "upload-zone-active" : ""}`}
          onClick={() => fileInput.current?.click()}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            handleFiles(event.dataTransfer.files);
          }}
          disabled={uploading}
        >
          <span className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-white text-indigo-600 shadow-sm ring-1 ring-slate-200 transition group-hover:-translate-y-0.5">
            {uploading ? (
              <LoaderCircle className="h-5 w-5 animate-spin" />
            ) : (
              <UploadCloud className="h-5 w-5" />
            )}
          </span>
          <span className="text-sm font-semibold text-slate-800">
            {uploading ? "Uploading your file…" : "Drop a document here"}
          </span>
          <span className="mt-1 text-xs text-slate-500">or browse · PDF, DOCX, TXT</span>
        </button>
        <input
          ref={fileInput}
          type="file"
          accept=".pdf,.docx,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain"
          multiple
          className="sr-only"
          onChange={(event) => handleFiles(event.target.files)}
        />
      </div>

      <div className="mt-6 flex min-h-0 flex-1 flex-col px-5 pb-5">
        <div className="mb-2 flex items-center justify-between px-1">
          <p className="text-[11px] font-bold uppercase tracking-[0.12em] text-slate-400">
            Available sources
          </p>
          {selectedCount > 0 && (
            <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-semibold text-indigo-700">
              {selectedCount} selected
            </span>
          )}
        </div>

        <div className="document-list min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
          {documents.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-slate-200 px-4 py-8 text-center">
              <FolderOpen className="mx-auto h-6 w-6 text-slate-300" />
              <p className="mt-3 text-sm font-medium text-slate-700">Your library is empty</p>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                Add a document and ask questions grounded in its content.
              </p>
            </div>
          ) : (
            documents.map((document) => {
              const checked = selectedDocumentIds.has(document.id);
              return (
                <div
                  key={document.id}
                  className={`document-row group flex items-start gap-3 rounded-xl px-3 py-3 transition ${checked ? "document-row-selected" : ""}`}
                >
                  <label className="flex min-w-0 flex-1 cursor-pointer items-start gap-3">
                    <input
                      type="checkbox"
                      className="mt-1 h-4 w-4 shrink-0 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                      checked={checked}
                      onChange={() => onToggleDocument(document.id)}
                      aria-label={`Limit questions to ${document.filename}`}
                    />
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-white text-slate-500 ring-1 ring-slate-200">
                      <FileText className="h-4 w-4" />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[13px] font-semibold text-slate-800" title={document.filename}>
                        {document.filename}
                      </span>
                      <span className="mt-1.5 block">
                        <StatusBadge status={document.status} />
                      </span>
                      {document.error_message && (
                        <span className="mt-1.5 block line-clamp-2 text-[11px] text-rose-600">
                          {document.error_message}
                        </span>
                      )}
                    </span>
                  </label>
                  {document.scope !== "shared" && <button
                    type="button"
                    className="icon-button h-8 w-8 shrink-0 opacity-0 group-hover:opacity-100 focus:opacity-100"
                    aria-label={`Delete ${document.filename}`}
                    title="Delete document"
                    onClick={() => onDelete(document)}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>}
                </div>
              );
            })
          )}
        </div>

        <div className="mt-3 flex items-start gap-2 rounded-xl bg-slate-50 px-3 py-2.5 text-[11px] leading-4 text-slate-500">
          <Files className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-500" />
          <p>
            {selectedCount > 0
              ? "Questions will search only the selected sources."
              : "No selection searches across all indexed documents."}
          </p>
        </div>
      </div>
    </aside>
  );
}
