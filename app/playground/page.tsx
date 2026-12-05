/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import Link from "next/link";
import type { Metadata } from "next";
import { demoList } from "@/lib/demos";
import { levelStyle } from "@/lib/theme";
import T from "@/components/T";

export const metadata: Metadata = { title: "Playground" };

export default function PlaygroundPage() {
  return (
    <main className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
      <h1 className="text-4xl font-extrabold text-slate-900 dark:text-white">Playground</h1>
      <p className="mt-3 max-w-2xl text-slate-600 dark:text-slate-400">
        <T
          vi={`${demoList.length} demo tương tác chạy hoàn toàn trên trình duyệt — không cần cài đặt Python. Mỗi demo gắn với một bài học trong lộ trình.`}
          en={`${demoList.length} interactive demos running entirely in your browser — no Python needed. Each demo belongs to a lesson in the roadmap.`}
        />
      </p>
      <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {demoList.map((d) => {
          const st = levelStyle[d.lesson.level.color];
          return (
            <Link
              key={d.name}
              href={`/playground/${d.name}`}
              className="group flex gap-4 rounded-2xl border border-slate-200 bg-white p-5 transition hover:-translate-y-0.5 hover:border-indigo-400 hover:shadow-lg dark:border-slate-800 dark:bg-slate-900"
            >
              <span className={`grid h-12 w-12 shrink-0 place-items-center rounded-xl bg-gradient-to-br text-xl text-white ${st.grad}`}>{d.icon}</span>
              <span>
                <span className="block font-semibold text-slate-900 group-hover:text-indigo-600 dark:text-white">
                  <T vi={d.vi} en={d.en} />
                </span>
                <span className="block text-sm text-slate-500">
                  <T vi={d.descVi} en={d.descEn} />
                </span>
                <span className={`mt-2 inline-block font-mono text-[11px] font-bold ${st.text}`}>{d.lesson.module.code}</span>
              </span>
            </Link>
          );
        })}
      </div>
    </main>
  );
}
