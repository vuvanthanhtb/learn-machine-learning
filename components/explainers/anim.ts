/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Kiểu dữ liệu và hàm tiện ích cho các video giải thích (explainer).
// Module này không có "use client" để trang server cũng đọc được danh sách cảnh (thời lượng, ảnh thu nhỏ).
import type { ReactNode } from "react";

export type Lang = "vi" | "en";
export type Bi = { vi: string; en: string };

/** Một cảnh (một bước) của video. `draw(t)` vẽ khung hình SVG 640×360 với t ∈ [0, 1] là tiến độ của cảnh. */
export type Scene = {
  dur: number; // giây
  title: Bi;
  caption: Bi;
  draw: (t: number, lang: Lang) => ReactNode;
};

export const W = 640;
export const H = 360;

/** Màu cố định cho khung video (nền tối, không phụ thuộc theme). */
export const C = {
  text: "#e2e8f0",
  muted: "#94a3b8",
  faint: "#475569",
  grid: "#1e293b",
  accent: "#a5b4fc",
  good: "#34d399",
  bad: "#fb7185",
  warn: "#fbbf24",
  series: ["#818cf8", "#fb7185", "#34d399", "#fbbf24", "#38bdf8"],
};

export const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** easeInOutCubic */
export const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
/** Tiến độ cục bộ của t trong đoạn [a, b]. */
export const seg = (t: number, a: number, b: number) => clamp((t - a) / (b - a));
/** Xuất hiện lần lượt: phần tử i trong n phần tử, `spread` là phần thời gian dành cho độ trễ. */
export const stagger = (t: number, i: number, n: number, spread = 0.6) => {
  const start = n <= 1 ? 0 : (i / (n - 1)) * spread;
  return seg(t, start, start + (1 - spread));
};
export const tr = (lang: Lang, b: Bi) => b[lang];
export const fmt = (v: number, d = 2) => Number(v.toFixed(d)).toString();

/** Bộ sinh số ngẫu nhiên có seed (mulberry32) để mọi lần phát cho cùng một hình. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(r: () => number) {
  const u = Math.max(r(), 1e-12);
  const v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const totalDuration = (scenes: Scene[]) => scenes.reduce((s, x) => s + x.dur, 0);

export function fmtTime(sec: number) {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
