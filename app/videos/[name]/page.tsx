/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import Link from "next/link";
import { notFound } from "next/navigation";
import type { Metadata } from "next";
import { explainerList } from "@/lib/explainers";
import Explainer from "@/components/Explainer";
import T from "@/components/T";

type Params = { name: string };

export function generateStaticParams(): Params[] {
  return explainerList.map((e) => ({ name: e.name }));
}

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { name } = await params;
  const e = explainerList.find((x) => x.name === name);
  return { title: e ? `${e.vi} / ${e.en}` : "Video" };
}

export default async function VideoPage({ params }: { params: Promise<Params> }) {
  const { name } = await params;
  const e = explainerList.find((x) => x.name === name);
  if (!e) notFound();
  const others = explainerList.filter((x) => x.name !== name);
  return (
    <main className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
      <Link href="/videos" className="text-sm text-slate-500 hover:text-indigo-600">
        ← Video
      </Link>
      <h1 className="mt-3 text-3xl font-extrabold text-slate-900 dark:text-white">
        <T vi={e.vi} en={e.en} />
      </h1>
      <p className="mt-2 text-slate-600 dark:text-slate-400">
        <T vi={e.descVi} en={e.descEn} />
      </p>
      <Explainer name={e.name} />
      <p className="-mt-4 mb-8 text-xs text-slate-500">
        <T
          vi="Phím tắt: Space phát / dừng · ← → chuyển bước · F toàn màn hình. Bấm vào thanh tiến trình để tua."
          en="Shortcuts: Space play / pause · ← → change step · F fullscreen. Click the progress bar to seek."
        />
      </p>
      <Link
        href={e.lesson.href}
        className="inline-flex items-center gap-2 rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold hover:bg-white dark:border-slate-700 dark:hover:bg-slate-900"
      >
        📖 <T vi="Học lý thuyết:" en="Read the lesson:" /> <T vi={e.lesson.title} en={e.lesson.titleEn} />
      </Link>

      <h2 className="mt-12 text-lg font-bold text-slate-900 dark:text-white">
        <T vi="Video khác" en="More videos" />
      </h2>
      <div className="mt-4 grid gap-3 sm:grid-cols-2">
        {others.map((o) => (
          <Link
            key={o.name}
            href={`/videos/${o.name}`}
            className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-3 hover:border-indigo-400 dark:border-slate-800 dark:bg-slate-900"
          >
            <span className="grid h-10 w-10 shrink-0 place-items-center rounded-lg bg-slate-900 text-lg text-indigo-300">{o.icon}</span>
            <span className="text-sm font-semibold text-slate-900 dark:text-white">
              <T vi={o.vi} en={o.en} />
            </span>
          </Link>
        ))}
      </div>
    </main>
  );
}
