/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import fs from "node:fs";
import path from "node:path";
import Link from "next/link";
import type { Metadata } from "next";
import { flatLessons } from "@/lib/course";
import T from "@/components/T";

export const metadata: Metadata = { title: "Tài liệu gốc / Sources" };

/** Liệt kê tài liệu trong thư mục documents/ (thư mục cha của dự án) lúc build. */
function listDocuments(): string[] {
  const root = path.join(process.cwd(), "..");
  const out: string[] = [];
  const walk = (dir: string, rel: string) => {
    let entries: fs.Dirent[] = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      if (e.name.startsWith(".") || e.name === path.basename(process.cwd()) || e.name === "node_modules") continue;
      const r = rel ? `${rel}/${e.name}` : e.name;
      if (e.isDirectory()) walk(path.join(dir, e.name), r);
      else if (/\.(pdf|ipynb|sql|md|json|py)$/i.test(e.name)) out.push(r);
    }
  };
  walk(root, "");
  return out.sort();
}

export default function ResourcesPage() {
  const files = listDocuments();
  const used = new Map<string, typeof flatLessons>();
  for (const l of flatLessons) for (const s of l.sources) used.set(s, [...(used.get(s) ?? []), l]);
  const all = files.length ? files : [...used.keys()].sort();
  const mapped = all.filter((f) => used.has(f));
  const unmapped = all.filter((f) => !used.has(f));
  return (
    <main className="mx-auto max-w-5xl px-4 py-12 sm:px-6">
      <h1 className="text-4xl font-extrabold text-slate-900 dark:text-white">
        <T vi="Tài liệu gốc" en="Source materials" />
      </h1>
      <p className="mt-3 max-w-3xl text-slate-600 dark:text-slate-400">
        <T
          vi={`Khóa học được biên soạn từ ${all.length} tài liệu trong thư mục documents/ (AIO2025 Module 1 → 3 và thư mục docs/). Bảng dưới đây cho biết mỗi tài liệu được dùng trong bài học nào.`}
          en={`The course is compiled from ${all.length} files in the documents/ folder (AIO2025 Modules 1 → 3 and the docs/ folder). The table shows which lessons use each file.`}
        />
      </p>
      <div className="mt-8 overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left dark:bg-slate-950">
            <tr>
              <th className="px-4 py-3">
                <T vi="Tài liệu" en="File" />
              </th>
              <th className="px-4 py-3">
                <T vi="Bài học" en="Lessons" />
              </th>
            </tr>
          </thead>
          <tbody>
            {mapped.map((f) => (
              <tr key={f} className="border-t border-slate-100 align-top dark:border-slate-800">
                <td className="px-4 py-2.5 font-mono text-xs break-all text-slate-600 dark:text-slate-400">{f}</td>
                <td className="px-4 py-2.5">
                  <div className="flex flex-col gap-1">
                    {used.get(f)!.map((l) => (
                      <Link key={l.href} href={l.href} className="text-indigo-600 hover:underline dark:text-indigo-400">
                        <span className="font-mono text-[10px] text-slate-400">{l.module.code}</span> <T vi={l.title} en={l.titleEn} />
                      </Link>
                    ))}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {unmapped.length > 0 && (
        <>
          <h2 className="mt-12 text-xl font-bold">
            <T vi="Tài liệu bổ trợ (bản trùng, office hours, đề thi…)" en="Supplementary files (duplicates, office hours, exams…)" />
          </h2>
          <ul className="mt-4 grid gap-1.5">
            {unmapped.map((f) => (
              <li key={f} className="font-mono text-xs break-all text-slate-500">
                📄 {f}
              </li>
            ))}
          </ul>
        </>
      )}
    </main>
  );
}
