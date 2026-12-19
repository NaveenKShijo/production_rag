import { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUp,
  BookOpenText,
  FileSearch,
  LoaderCircle,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
} from "lucide-react";

import type { Citation, ConversationMessage } from "../types";

interface ChatViewProps {
  messages: ConversationMessage[];
  input: string;
  busy: boolean;
  selectedCount: number;
  error: string | null;
  onInputChange: (value: string) => void;
  onSubmit: () => void;
  onOpenCitation: (citation: Citation) => void;
}

export function ChatView({
  messages,
  input,
  busy,
  selectedCount,
  error,
  onInputChange,
  onSubmit,
  onOpenCitation,
}: ChatViewProps) {
  const endOfMessages = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endOfMessages.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  return (
    <main className="flex min-h-[62vh] min-w-0 flex-1 flex-col lg:h-screen lg:min-h-0">
      <header className="flex items-center justify-between border-b border-slate-200/80 bg-white/75 px-5 py-4 backdrop-blur md:px-9 md:py-5">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-lg font-bold tracking-tight text-slate-900">Ask your documents</h1>
            <span className="hidden rounded-full bg-emerald-50 px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider text-emerald-700 sm:inline-flex">
              <ShieldCheck className="mr-1 h-3 w-3" /> Grounded
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Answers are based on your sources and include citations.
          </p>
        </div>
        <div className="hidden items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 sm:flex">
          <BookOpenText className="h-3.5 w-3.5 text-indigo-600" />
          {selectedCount > 0 ? `${selectedCount} sources selected` : "All sources"}
        </div>
      </header>

      <section className="chat-scroll flex-1 overflow-y-auto px-4 py-7 md:px-9 md:py-9" aria-label="Conversation">
        <div className="mx-auto flex w-full max-w-[820px] flex-col gap-7">
          {messages.length === 0 ? (
            <div className="welcome-card relative mt-5 overflow-hidden rounded-[28px] border border-slate-200 bg-white p-7 shadow-sm md:mt-12 md:p-10">
              <div className="welcome-orb pointer-events-none absolute -right-12 -top-16 h-56 w-56 rounded-full" />
              <div className="relative">
                <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-600 text-white shadow-lg shadow-indigo-200">
                  <Sparkles className="h-6 w-6" />
                </span>
                <p className="mt-6 text-xs font-bold uppercase tracking-[0.14em] text-indigo-600">
                  Your research assistant
                </p>
                <h2 className="mt-2 max-w-xl text-3xl font-bold leading-tight tracking-tight text-slate-900 md:text-[38px]">
                  Find the answers hidden in your documents.
                </h2>
                <p className="mt-4 max-w-lg text-sm leading-6 text-slate-500">
                  Upload a report, handbook, or notes. Ask a question in plain language and follow
                  every answer back to its source.
                </p>
                <div className="mt-7 grid gap-2 text-xs text-slate-600 sm:grid-cols-3">
                  <div className="rounded-xl bg-slate-50 px-3 py-3">
                    <FileSearch className="mb-2 h-4 w-4 text-indigo-600" />
                    Search across sources
                  </div>
                  <div className="rounded-xl bg-slate-50 px-3 py-3">
                    <BookOpenText className="mb-2 h-4 w-4 text-indigo-600" />
                    See supporting passages
                  </div>
                  <div className="rounded-xl bg-slate-50 px-3 py-3">
                    <ShieldCheck className="mb-2 h-4 w-4 text-indigo-600" />
                    Refuse unsupported answers
                  </div>
                </div>
              </div>
            </div>
          ) : (
            messages.map((message) => (
              <article
                key={message.id}
                className={`flex gap-3 md:gap-4 ${message.role === "user" ? "justify-end" : "justify-start"}`}
              >
                {message.role === "assistant" && (
                  <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
                    <Sparkles className="h-4 w-4" />
                  </span>
                )}
                <div
                  className={`min-w-0 max-w-[min(92%,720px)] rounded-2xl px-4 py-3.5 md:px-5 md:py-4 ${
                    message.role === "user"
                      ? "rounded-br-md bg-slate-900 text-white"
                      : "assistant-message rounded-bl-md border border-slate-200 bg-white text-slate-800 shadow-sm"
                  }`}
                >
                  {message.abstained && (
                    <div className="abstention-banner mb-3 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-3 text-amber-900">
                      <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                      <div>
                        <p className="text-xs font-bold">Not enough evidence</p>
                        <p className="mt-0.5 text-xs leading-5 text-amber-800">
                          The available documents could not support an answer, so the assistant
                          abstained.
                        </p>
                      </div>
                    </div>
                  )}
                  {message.role === "assistant" ? (
                    <div className="markdown-body text-sm leading-7">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          a: ({ href, children }) => {
                            const citationMatch = href?.match(/^#citation-(\d+)$/);
                            if (citationMatch) {
                              const citation = message.citations?.find(
                                (item) => item.doc_id === Number(citationMatch[1]),
                              );
                              return citation ? (
                                <button
                                  type="button"
                                  className="citation-pill"
                                  onClick={() => onOpenCitation(citation)}
                                  aria-label={`Open citation for ${citation.filename}`}
                                >
                                  {children}
                                </button>
                              ) : (
                                <span className="citation-pill citation-pill-missing">{children}</span>
                              );
                            }
                            return (
                              <a href={href} target="_blank" rel="noreferrer">
                                {children}
                              </a>
                            );
                          },
                        }}
                      >
                        {message.content.replace(/\[doc\s+(\d+)\]/gi, "[doc $1](#citation-$1)")}
                      </ReactMarkdown>
                    </div>
                  ) : (
                    <p className="whitespace-pre-wrap text-sm leading-6">{message.content}</p>
                  )}
                  {message.role === "assistant" && (message.citations?.length ?? 0) > 0 && (
                    <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-100 pt-3">
                      {message.citations?.map((citation) => (
                        <button
                          key={`${message.id}-${citation.doc_id}`}
                          type="button"
                          className="source-chip"
                          onClick={() => onOpenCitation(citation)}
                        >
                          <FileSearch className="h-3 w-3" />
                          {citation.filename}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                {message.role === "user" && (
                  <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-slate-200 text-xs font-bold text-slate-600">
                    You
                  </span>
                )}
              </article>
            ))
          )}
          {busy && (
            <div className="flex items-center gap-3 pl-1 text-sm text-slate-500" role="status">
              <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
                <LoaderCircle className="h-4 w-4 animate-spin" />
              </span>
              Searching your sources and checking the evidence…
            </div>
          )}
          <div ref={endOfMessages} />
        </div>
      </section>

      <footer className="border-t border-slate-200/80 bg-white/80 px-4 pb-5 pt-4 md:px-9 md:pb-7">
        <div className="mx-auto max-w-[820px]">
          {error && (
            <div className="mb-3 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs leading-5 text-rose-700" role="alert">
              <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              {error}
            </div>
          )}
          <form
            className="query-composer flex items-end gap-3 rounded-2xl border border-slate-300 bg-white p-2 pl-4 shadow-sm focus-within:border-indigo-400 focus-within:ring-4 focus-within:ring-indigo-100"
            onSubmit={(event) => {
              event.preventDefault();
              onSubmit();
            }}
          >
            <textarea
              value={input}
              onChange={(event) => onInputChange(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  onSubmit();
                }
              }}
              placeholder="Ask a question about your documents…"
              rows={1}
              maxLength={10_000}
              className="max-h-36 min-h-11 flex-1 resize-y bg-transparent py-3 text-sm leading-5 text-slate-800 outline-none placeholder:text-slate-400"
              aria-label="Ask a question about your documents"
              disabled={busy}
            />
            <button
              type="submit"
              className="send-button mb-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400"
              disabled={busy || !input.trim()}
              aria-label="Send question"
            >
              {busy ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-5 w-5" />}
            </button>
          </form>
          <p className="mt-2.5 text-center text-[10px] text-slate-400">
            Answers are limited to retrieved evidence. Click a citation to inspect its source.
          </p>
        </div>
      </footer>
    </main>
  );
}
