/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import type { Metadata } from "next";
import { Be_Vietnam_Pro, JetBrains_Mono } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import Header from "@/components/Header";
import T from "@/components/T";

export const metadata: Metadata = {
  title: {
    default: "Learn Machine Learning — từ cơ bản đến nâng cao",
    template: "%s · Learn Machine Learning",
  },
  description:
    "Learn Machine Learning: khóa học Machine Learning song ngữ Việt – Anh. Python, cấu trúc dữ liệu, NumPy, xác suất – thống kê, Naive Bayes, Vector Database, RAG, Deep Learning. A bilingual Machine Learning course.",
};

// Be Vietnam Pro: thiết kế cho tiếng Việt, dấu cân đối. JetBrains Mono: cho code.
const sans = Be_Vietnam_Pro({
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600", "700", "800"],
  display: "swap",
  variable: "--font-be-vietnam",
});
const mono = JetBrains_Mono({
  subsets: ["latin", "vietnamese"],
  display: "swap",
  variable: "--font-jetbrains",
});

const bootScript = `try{var t=localStorage.getItem('theme');if(t==='dark'||(!t&&matchMedia('(prefers-color-scheme: dark)').matches))document.documentElement.classList.add('dark');var l=localStorage.getItem('lang');if(l==='en'){document.documentElement.dataset.lang='en';document.documentElement.lang='en'}}catch(e){}`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi" data-lang="vi" data-scroll-behavior="smooth" className={`${sans.variable} ${mono.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: bootScript }} />
      </head>
      <body className="min-h-screen">
        <Header />
        {children}
        <footer className="mt-24 border-t border-slate-200 py-10 text-center text-sm text-slate-500 dark:border-slate-800">
          <T
            vi="Learn Machine Learning · Xây dựng với Next.js"
            en="Learn Machine Learning · Built with Next.js"
          />
          <p className="mt-2 text-xs">© 2026 Vũ Văn Thanh · MIT License</p>
        </footer>
      </body>
    </html>
  );
}
