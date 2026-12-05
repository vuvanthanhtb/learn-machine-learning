/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import Link from "next/link";
import { notFound } from "next/navigation";
import type { Metadata } from "next";
import { demoList } from "@/lib/demos";
import Demo from "@/components/Demo";
import T from "@/components/T";

type Params = { demo: string };

export function generateStaticParams(): Params[] {
  return demoList.map((d) => ({ demo: d.name }));
}

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const { demo } = await params;
  const d = demoList.find((x) => x.name === demo);
  return { title: d ? `${d.vi} / ${d.en}` : "Demo" };
}

export default async function DemoPage({ params }: { params: Promise<Params> }) {
  const { demo } = await params;
  const d = demoList.find((x) => x.name === demo);
  if (!d) notFound();
  return (
    <main className="mx-auto max-w-5xl px-4 py-10 sm:px-6">
      <Link href="/playground" className="text-sm text-slate-500 hover:text-indigo-600">
        ← Playground
      </Link>
      <h1 className="mt-3 text-3xl font-extrabold text-slate-900 dark:text-white">
        <T vi={d.vi} en={d.en} />
      </h1>
      <p className="mt-2 text-slate-600 dark:text-slate-400">
        <T vi={d.descVi} en={d.descEn} />
      </p>
      <Demo name={d.name} />
      <Link
        href={d.lesson.href}
        className="inline-flex items-center gap-2 rounded-xl border border-slate-300 px-4 py-2 text-sm font-semibold hover:bg-white dark:border-slate-700 dark:hover:bg-slate-900"
      >
        📖 <T vi="Học lý thuyết:" en="Read the lesson:" /> <T vi={d.lesson.title} en={d.lesson.titleEn} />
      </Link>
    </main>
  );
}
