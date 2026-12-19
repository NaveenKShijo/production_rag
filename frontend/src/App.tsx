import { useCallback, useEffect, useMemo, useState } from "react";

import { deleteDocument, listDocuments, submitQuery, uploadDocument } from "./api";
import { ChatView } from "./components/ChatView";
import { CitationDrawer } from "./components/CitationDrawer";
import { DocumentSidebar } from "./components/DocumentSidebar";
import type { Citation, ConversationMessage, RagDocument } from "./types";

function createId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
}

export default function App() {
  const [documents, setDocuments] = useState<RagDocument[]>([]);
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<Set<string>>(() => new Set());
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [citation, setCitation] = useState<Citation | null>(null);

  const refreshDocuments = useCallback(async () => {
    try {
      const loaded = await listDocuments();
      setDocuments(loaded);
      setDocumentsError(null);
    } catch (error) {
      setDocumentsError(error instanceof Error ? error.message : "Documents could not be loaded.");
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
    const interval = window.setInterval(() => void refreshDocuments(), 2500);
    return () => window.clearInterval(interval);
  }, [refreshDocuments]);

  async function handleUpload(files: File[]) {
    setUploading(true);
    setQueryError(null);
    const failures: string[] = [];
    for (const file of files) {
      try {
        await uploadDocument(file);
      } catch (error) {
        const detail = error instanceof Error ? error.message : "Upload failed.";
        failures.push(`${file.name}: ${detail}`);
      }
    }
    await refreshDocuments();
    setUploading(false);
    if (failures.length) setQueryError(failures.join("\n"));
  }

  async function handleDelete(document: RagDocument) {
    if (!window.confirm(`Delete “${document.filename}” and its indexed content?`)) return;
    setQueryError(null);
    try {
      await deleteDocument(document.id);
      setDocuments((current) => current.filter((item) => item.id !== document.id));
      setSelectedDocumentIds((current) => {
        const next = new Set(current);
        next.delete(document.id);
        return next;
      });
      setMessages((current) =>
        current.map((message) => ({
          ...message,
          citations: message.citations?.filter((item) => item.filename !== document.filename),
        })),
      );
      if (citation?.filename === document.filename) setCitation(null);
    } catch (error) {
      setQueryError(error instanceof Error ? error.message : "The document could not be deleted.");
    }
  }

  function toggleDocument(documentId: string) {
    setSelectedDocumentIds((current) => {
      const next = new Set(current);
      if (next.has(documentId)) next.delete(documentId);
      else next.add(documentId);
      return next;
    });
  }

  async function handleSubmit() {
    const question = input.trim();
    if (!question || busy) return;

    const previousMessages = messages;
    const history = previousMessages.slice(-40).map(({ role, content }) => ({ role, content }));
    const userMessage: ConversationMessage = {
      id: createId(),
      role: "user",
      content: question,
    };
    setMessages([...previousMessages, userMessage]);
    setInput("");
    setBusy(true);
    setQueryError(null);

    try {
      const result = await submitQuery(question, history, [...selectedDocumentIds]);
      setMessages((current) => [
        ...current,
        {
          id: createId(),
          role: "assistant",
          content: result.answer,
          abstained: result.abstained,
          citations: result.citations,
        },
      ]);
    } catch (error) {
      setMessages(previousMessages);
      setInput(question);
      setQueryError(error instanceof Error ? error.message : "The query could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  const activeCitation = useMemo(
    () =>
      citation &&
      messages.some((message) =>
        message.citations?.some(
          (item) => item.doc_id === citation.doc_id && item.filename === citation.filename,
        ),
      )
        ? citation
        : null,
    [citation, messages],
  );

  return (
    <div className="app-shell flex min-h-screen flex-col lg:flex-row">
      <DocumentSidebar
        documents={documents}
        selectedDocumentIds={selectedDocumentIds}
        uploading={uploading}
        onUpload={(files) => void handleUpload(files)}
        onDelete={(document) => void handleDelete(document)}
        onToggleDocument={toggleDocument}
      />
      <ChatView
        messages={messages}
        input={input}
        busy={busy}
        selectedCount={selectedDocumentIds.size}
        error={queryError ?? documentsError}
        onInputChange={(value) => {
          setInput(value);
          if (queryError) setQueryError(null);
        }}
        onSubmit={() => void handleSubmit()}
        onOpenCitation={setCitation}
      />
      <CitationDrawer citation={activeCitation} onClose={() => setCitation(null)} />
    </div>
  );
}
