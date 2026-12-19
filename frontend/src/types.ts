export type DocumentStatus = "pending" | "processing" | "indexed" | "failed";

export interface RagDocument {
  id: string;
  filename: string;
  scope: string;
  status: DocumentStatus;
  error_message: string | null;
  created_at: string;
}

export interface Citation {
  doc_id: number;
  filename: string;
  page_number: number | null;
  section_title: string | null;
  snippet: string;
  score: number;
}

export interface QueryResponse {
  answer: string;
  abstained: boolean;
  citations: Citation[];
}

export interface ConversationMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  abstained?: boolean;
  citations?: Citation[];
}

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
}
