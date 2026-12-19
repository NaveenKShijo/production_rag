import { Check, CircleAlert, LoaderCircle, Clock3 } from "lucide-react";

import type { DocumentStatus } from "../types";

const statusStyles: Record<DocumentStatus, string> = {
  pending: "border-amber-200 bg-amber-50 text-amber-700",
  processing: "border-blue-200 bg-blue-50 text-blue-700",
  indexed: "border-emerald-200 bg-emerald-50 text-emerald-700",
  failed: "border-rose-200 bg-rose-50 text-rose-700",
};

export function StatusBadge({ status }: { status: DocumentStatus }) {
  const Icon =
    status === "indexed"
      ? Check
      : status === "processing"
        ? LoaderCircle
        : status === "failed"
          ? CircleAlert
          : Clock3;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold capitalize tracking-wide ${statusStyles[status]}`}
    >
      <Icon className={`h-3 w-3 ${status === "processing" ? "animate-spin" : ""}`} />
      {status}
    </span>
  );
}
