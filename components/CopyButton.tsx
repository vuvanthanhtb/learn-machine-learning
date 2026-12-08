/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useEffect, useState } from "react";
import { useLang } from "./lang";

/** Sao chép văn bản (code ví dụ) vào clipboard. Copy a code sample to the clipboard. */
async function copyText(text: string) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  // Dự phòng cho trang không chạy trên HTTPS / localhost.
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("copy failed");
}

export default function CopyButton({ text }: { text: string }) {
  const lang = useLang();
  const [state, setState] = useState<"idle" | "done" | "error">("idle");

  useEffect(() => {
    if (state === "idle") return;
    const id = setTimeout(() => setState("idle"), 1800);
    return () => clearTimeout(id);
  }, [state]);

  const label =
    state === "done"
      ? lang === "en" ? "Copied!" : "Đã copy!"
      : state === "error"
        ? lang === "en" ? "Copy failed" : "Lỗi copy"
        : "Copy";

  return (
    <button
      type="button"
      onClick={() => copyText(text).then(() => setState("done"), () => setState("error"))}
      aria-label={lang === "en" ? "Copy code" : "Sao chép code"}
      title={lang === "en" ? "Copy code" : "Sao chép code"}
      className={`flex items-center gap-1.5 rounded-md border px-2 py-1 font-sans text-xs font-medium transition ${
        state === "done"
          ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-300"
          : state === "error"
            ? "border-rose-500/60 bg-rose-500/15 text-rose-300"
            : "border-slate-700 bg-slate-800/90 text-slate-300 hover:border-slate-500 hover:text-white"
      }`}
    >
      {state === "done" ? (
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <path d="M20 6 9 17l-5-5" />
        </svg>
      ) : (
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <rect x="9" y="9" width="13" height="13" rx="2" />
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
        </svg>
      )}
      <span aria-live="polite">{label}</span>
    </button>
  );
}
