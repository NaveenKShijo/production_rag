import type { ChatHistoryMessage, QueryResponse, RagDocument } from "./types";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

function sessionToken(): string {
  const key = "rag_session_token";
  let token = sessionStorage.getItem(key);
  if (!token) {
    const bytes = crypto.getRandomValues(new Uint8Array(32));
    token = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
    sessionStorage.setItem(key, token);
  }
  return token;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    const headers = new Headers(init?.headers);
    headers.set("X-Session-Token", sessionToken());
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers });
  } catch {
    throw new Error("Could not reach the RAG API. Check that the backend is running.");
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body: unknown = await response.json();
      if (typeof body === "object" && body !== null && "detail" in body) {
        const value = body.detail;
        detail = typeof value === "string" ? value : JSON.stringify(value);
      }
    } catch {
      // Keep the status-based message for non-JSON errors.
    }
    throw new Error(detail);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function listDocuments(): Promise<RagDocument[]> {
  return request<RagDocument[]>("/api/v1/documents");
}

export function uploadDocument(file: File): Promise<RagDocument> {
  const form = new FormData();
  form.append("file", file);
  return request<RagDocument>("/api/v1/documents/upload", {
    method: "POST",
    body: form,
  });
}

export function deleteDocument(documentId: string): Promise<void> {
  return request<void>(`/api/v1/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
}

export function submitQuery(
  query: string,
  chatHistory: ChatHistoryMessage[],
  documentIds: string[],
): Promise<QueryResponse> {
  return request<QueryResponse>("/api/v1/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      ...(chatHistory.length > 0 ? { chat_history: chatHistory } : {}),
      ...(documentIds.length > 0 ? { document_ids: documentIds } : {}),
    }),
  });
}
