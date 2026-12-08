/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import Link from "next/link";
import { flatLessons, levels, totalMinutes } from "@/lib/course";
import { demoList } from "@/lib/demos";
import { levelStyle } from "@/lib/theme";
import T from "@/components/T";
import { ContinueButton, ProgressBar } from "@/components/ProgressWidgets";

const features = [
  {
    icon: "📚",
    vi: ["Lộ trình bài bản", "Đi từ Python, toán nền tảng đến Machine Learning và Deep Learning, mỗi bài có lý thuyết, code và bài tập."],
    en: ["A structured path", "From Python and core math to Machine Learning and Deep Learning, each lesson with theory, code and exercises."],
  },
  {
    icon: "🧪",
    vi: ["Demo tương tác", "Kéo, thả, huấn luyện mô hình ngay trên trình duyệt để hiểu trực giác của thuật toán."],
    en: ["Interactive demos", "Drag, tweak and train models right in the browser to build intuition."],
  },
  {
    icon: "✅",
    vi: ["Quiz & theo dõi tiến độ", "Câu hỏi trắc nghiệm cuối mỗi bài, tiến độ lưu lại trên máy của bạn."],
    en: ["Quizzes & progress", "A quiz at the end of each lesson; progress is saved on your device."],
  },
  {
    icon: "🌐",
    vi: ["Song ngữ Việt – Anh", "Giao diện tiếng Việt mặc định, chuyển sang tiếng Anh chỉ với một cú bấm."],
    en: ["Vietnamese – English", "Vietnamese by default, switch to English with one click."],
  },
];

export default function Home() {
  const hrefs = flatLessons.map((l) => l.href);
  return (
    <main>
      {/* Hero */}
      <section className="relative overflow-hidden border-b border-slate-200 dark:border-slate-800">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,rgba(99,102,241,0.18),transparent_60%)]" />
        <div className="relative mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:py-28">
          <p className="mb-4 inline-flex items-center gap-2 rounded-full border border-indigo-200 bg-white/70 px-3 py-1 text-xs font-semibold text-indigo-700 dark:border-indigo-900 dark:bg-indigo-950/50 dark:text-indigo-300">
            learn-machine-learning
          </p>
          <h1 className="max-w-4xl text-4xl font-extrabold tracking-tight text-slate-900 sm:text-6xl dark:text-white">
            <T
              vi={
                <>
                  Machine Learning <span className="bg-gradient-to-r from-indigo-500 to-fuchsia-500 bg-clip-text text-transparent">từ con số 0</span> đến nâng cao
                </>
              }
              en={
                <>
                  Machine Learning <span className="bg-gradient-to-r from-indigo-500 to-fuchsia-500 bg-clip-text text-transparent">from zero</span> to advanced
                </>
              }
            />
          </h1>
          <p className="mt-6 max-w-2xl text-lg text-slate-600 dark:text-slate-400">
            <T
              vi="Lộ trình 4 cấp độ: Python & cấu trúc dữ liệu → Toán cho ML (NumPy, xác suất, thống kê, kiểm định) → Dự án AI (Naive Bayes, Vector DB, RAG) → Machine Learning, NLP, chuỗi thời gian, Deep Learning & Computer Vision."
              en="A 4-level path: Python & data structures → Math for ML (NumPy, probability, statistics, hypothesis tests) → AI projects (Naive Bayes, vector DBs, RAG) → Machine Learning, NLP, time series, Deep Learning & Computer Vision."
            />
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-4">
            <ContinueButton lessons={flatLessons.map((l) => ({ href: l.href }))} />
            <Link href="/learn" className="rounded-xl border border-slate-300 px-6 py-3 font-semibold transition hover:bg-white dark:border-slate-700 dark:hover:bg-slate-900">
              <T vi="Xem lộ trình" en="View roadmap" />
            </Link>
          </div>
          <dl className="mt-12 grid max-w-3xl grid-cols-2 gap-6 sm:grid-cols-4">
            {[
              [levels.length, "Cấp độ", "Levels"],
              [flatLessons.length, "Bài học", "Lessons"],
              [demoList.length, "Demo tương tác", "Interactive demos"],
              [`~${Math.round(totalMinutes / 60)}h`, "Thời lượng", "Duration"],
            ].map(([v, vi, en]) => (
              <div key={String(vi)}>
                <dt className="text-sm text-slate-500">
                  <T vi={vi} en={en} />
                </dt>
                <dd className="text-3xl font-bold text-slate-900 dark:text-white">{v}</dd>
              </div>
            ))}
          </dl>
          <div className="mt-8 max-w-md">
            <ProgressBar hrefs={hrefs} />
          </div>
        </div>
      </section>

      {/* Levels */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
        <h2 className="text-3xl font-bold text-slate-900 dark:text-white">
          <T vi="Lộ trình học" en="Learning path" />
        </h2>
        <div className="mt-8 grid gap-6 md:grid-cols-2">
          {levels.map((lv, i) => {
            const st = levelStyle[lv.color];
            return (
              <div key={lv.id} className={`relative overflow-hidden rounded-2xl border bg-white p-6 dark:bg-slate-900 ${st.ring}`}>
                <div className={`absolute inset-x-0 top-0 h-1 bg-gradient-to-r ${st.grad}`} />
                <div className="flex items-center gap-3">
                  <span className={`rounded-full px-3 py-1 text-xs font-bold ${st.badge}`}>
                    <T vi={`Cấp độ ${i + 1}`} en={`Level ${i + 1}`} />
                  </span>
                  {lv.extension && (
                    <span className="rounded-full border border-dashed border-slate-300 px-2 py-0.5 text-[11px] text-slate-500 dark:border-slate-700">
                      <T vi="Mở rộng" en="Extension" />
                    </span>
                  )}
                </div>
                <h3 className="mt-3 text-2xl font-bold text-slate-900 dark:text-white">
                  <T vi={lv.name} en={lv.nameEn} />
                </h3>
                <p className="text-slate-500">
                  <T vi={lv.tagline} en={lv.taglineEn} />
                </p>
                <ul className="mt-5 space-y-3">
                  {lv.modules.map((m) => (
                    <li key={m.slug}>
                      <Link href={`/learn/${m.slug}/${m.lessons[0].slug}`} className="group flex gap-3 rounded-xl p-2 transition hover:bg-slate-50 dark:hover:bg-slate-800/60">
                        <span className={`mt-0.5 font-mono text-xs font-bold ${st.text}`}>{m.code}</span>
                        <span>
                          <span className="font-semibold text-slate-900 group-hover:text-indigo-600 dark:text-slate-100">
                            <T vi={m.title} en={m.titleEn} />
                          </span>
                          <span className="block text-sm text-slate-500">
                            {m.lessons.length} <T vi="bài" en="lessons" /> · <T vi={m.summary} en={m.summaryEn} />
                          </span>
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      </section>

      {/* Features */}
      <section className="mx-auto max-w-7xl px-4 sm:px-6">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {features.map((f) => (
            <div key={f.icon} className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-2xl">{f.icon}</div>
              <h3 className="mt-2 font-semibold text-slate-900 dark:text-white">
                <T vi={f.vi[0]} en={f.en[0]} />
              </h3>
              <p className="mt-1 text-sm text-slate-500">
                <T vi={f.vi[1]} en={f.en[1]} />
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Demo teaser */}
      <section className="mx-auto max-w-7xl px-4 pt-16 sm:px-6">
        <div className="flex items-end justify-between">
          <h2 className="text-3xl font-bold text-slate-900 dark:text-white">Playground</h2>
          <Link href="/playground" className="text-sm font-semibold text-indigo-600 hover:underline dark:text-indigo-400">
            <T vi="Xem tất cả →" en="See all →" />
          </Link>
        </div>
        <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {demoList.slice(0, 12).map((d) => (
            <Link
              key={d.name}
              href={`/playground/${d.name}`}
              className="rounded-xl border border-slate-200 bg-white p-4 transition hover:-translate-y-0.5 hover:border-indigo-400 hover:shadow dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="text-2xl text-indigo-500">{d.icon}</div>
              <div className="mt-1 text-sm font-semibold">
                <T vi={d.vi} en={d.en} />
              </div>
            </Link>
          ))}
        </div>
      </section>
    </main>
  );
}
