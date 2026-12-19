import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";

interface MockDocument {
  id: string;
  filename: string;
  status: "pending" | "processing" | "indexed" | "failed";
  error_message: string | null;
  created_at: string;
}

function response(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as Response;
}

describe("grounded Q&A workspace", () => {
  let documents: MockDocument[];
  let fetchMock: ReturnType<typeof vi.fn>;
  let submittedQueries: Array<Record<string, unknown>>;

  beforeEach(() => {
    documents = [];
    submittedQueries = [];
    fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/v1/documents") && (!init?.method || init.method === "GET")) {
        return response(documents);
      }
      if (url.endsWith("/api/v1/documents/upload") && init?.method === "POST") {
        const form = init.body as FormData;
        const file = form.get("file") as File;
        const document: MockDocument = {
          id: "document-1",
          filename: file.name,
          status: "indexed",
          error_message: null,
          created_at: new Date().toISOString(),
        };
        documents.push(document);
        return response(document, 202);
      }
      if (url.endsWith("/api/v1/query") && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        submittedQueries.push(body);
        if (String(body.query).toLowerCase().includes("mars")) {
          return response({
            answer: "The uploaded documents do not contain enough information to answer this question.",
            abstained: true,
            citations: [],
          });
        }
        return response({
          answer: "Revenue increased by **12%** year over year [doc 1].",
          abstained: false,
          citations: [
            {
              doc_id: 1,
              filename: "annual-report.pdf",
              page_number: 4,
              section_title: "Financial Results",
              snippet: "Revenue increased by 12% year over year, driven by enterprise accounts.",
              score: 0.913,
            },
          ],
        });
      }
      if (url.includes("/api/v1/documents/") && init?.method === "DELETE") {
        return response(undefined, 204);
      }
      throw new Error(`Unexpected mock request: ${init?.method ?? "GET"} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
  });

  it("uploads a document, opens its citation, and shows a clear abstention", async () => {
    const user = userEvent.setup();
    const { container } = render(<App />);
    expect(await screen.findByText("Your library is empty")).toBeInTheDocument();

    const fileInput = container.querySelector<HTMLInputElement>('input[type="file"]');
    expect(fileInput).not.toBeNull();
    const file = new File(["mock report content"], "annual-report.pdf", {
      type: "application/pdf",
    });
    await user.upload(fileInput!, file);
    expect(await screen.findByText("annual-report.pdf")).toBeInTheDocument();
    expect(await screen.findByText("indexed")).toBeInTheDocument();

    const question = screen.getByRole("textbox", {
      name: "Ask a question about your documents",
    });
    await user.type(question, "How much did revenue increase?");
    await user.click(screen.getByRole("button", { name: "Send question" }));

    expect(await screen.findByText(/Revenue increased by/)).toBeInTheDocument();
    expect(screen.getByText("12%", { selector: "strong" })).toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: "Open citation for annual-report.pdf" }));
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText(/Financial Results/)).toBeInTheDocument();
    expect(screen.getByText(/Page 4/)).toBeInTheDocument();
    expect(
      screen.getByText(/Revenue increased by 12% year over year, driven by enterprise accounts/),
    ).toBeInTheDocument();
    expect(screen.getByText("0.913")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close citation" }));

    await user.type(question, "What is the capital of Mars?");
    await user.click(screen.getByRole("button", { name: "Send question" }));
    expect(await screen.findByText("Not enough evidence")).toBeInTheDocument();
    expect(
      await screen.findByText(
        "The uploaded documents do not contain enough information to answer this question.",
      ),
    ).toBeInTheDocument();

    await waitFor(() => expect(submittedQueries).toHaveLength(2));
    expect(submittedQueries[1].chat_history).toEqual([
      { role: "user", content: "How much did revenue increase?" },
      { role: "assistant", content: "Revenue increased by **12%** year over year [doc 1]." },
    ]);
  });
});
