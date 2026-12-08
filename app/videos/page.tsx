/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import Link from "next/link";
import type { Metadata } from "next";
import { explainerList } from "@/lib/explainers";
import { levelStyle } from "@/lib/theme";
import T from "@/components/T";
import Thumb from "@/components/explainers/Thumb";

export const metadata: Metadata = { title: "Video" };

export default function VideosPage() {
  return (
    <main className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
      <h1 className="text-4xl font-extrabold text-slate-900 dark:text-white">
        <T vi="Video giải thích" en="Explainer videos" />
      </h1>
      <p className="mt-3 max-w-2xl text-slate-600 dark:text-slate-400">
        <T
          vi={`${explainerList.length} video hoạt hình ngắn, mỗi video đi qua một thuật toán theo từng bước có phụ đề. Bấm để phát, tua theo bước hoặc đổi tốc độ.`}
          en={`${explainerList.length} short animated videos, each walking through one algorithm step by step with captions. Click to play, jump between steps or change the speed.`}
        />
      </p>
      <div className="mt-10 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
        {explainerList.map((e) => {
          const st = levelStyle[e.lesson.level.color];
          return (
            <Link
              key={e.name}
              href={`/videos/${e.name}`}
              className="group overflow-hidden rounded-2xl border border-slate-200 bg-white transition hover:-translate-y-0.5 hover:border-indigo-400 hover:shadow-lg dark:border-slate-800 dark:bg-slate-900"
            >
              <Thumb name={e.name} seconds={e.seconds} />
              <div className="p-4">
                <div className="flex items-center gap-2">
                  <span className={`font-mono text-[11px] font-bold ${st.text}`}>{e.lesson.module.code}</span>
                  <span className="text-xs text-slate-500">
                    <T vi={`${e.steps} bước`} en={`${e.steps} steps`} />
                  </span>
                </div>
                <h2 className="mt-1 font-semibold text-slate-900 group-hover:text-indigo-600 dark:text-white">
                  <T vi={e.vi} en={e.en} />
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  <T vi={e.descVi} en={e.descEn} />
                </p>
              </div>
            </Link>
          );
        })}
      </div>
    </main>
  );
}
