/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import type { ReactNode } from "react";

export function DemoFrame({ title, hint, children }: { title: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="not-prose my-8 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center gap-2 border-b border-slate-200 bg-gradient-to-r from-indigo-50 to-fuchsia-50 px-5 py-3 dark:border-slate-800 dark:from-indigo-950/40 dark:to-fuchsia-950/30">
        <span className="rounded-md bg-indigo-600 px-2 py-0.5 text-[11px] font-bold tracking-wider text-white uppercase">
          Demo
        </span>
        <h4 className="!m-0 font-semibold text-slate-900 dark:text-white">{title}</h4>
      </div>
      <div className="p-5 text-sm">
        {hint && <div className="mb-4 text-slate-500 dark:text-slate-400">{hint}</div>}
        {children}
      </div>
    </div>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format,
}: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="flex justify-between text-xs font-medium text-slate-600 dark:text-slate-400">
        <span>{label}</span>
        <span className="font-mono text-slate-900 dark:text-slate-100">{format ? format(value) : value}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="accent-indigo-600"
      />
    </label>
  );
}

export function Btn({
  children,
  onClick,
  variant = "primary",
  disabled,
}: {
  children: ReactNode;
  onClick: () => void;
  variant?: "primary" | "ghost";
  disabled?: boolean;
}) {
  const cls =
    variant === "primary"
      ? "bg-indigo-600 text-white hover:bg-indigo-500"
      : "border border-slate-300 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800";
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={`rounded-lg px-3.5 py-1.5 text-sm font-semibold transition disabled:opacity-40 ${cls}`}
    >
      {children}
    </button>
  );
}

export function Stat({ label, value, tone = "default" }: { label: ReactNode; value: ReactNode; tone?: "default" | "good" | "bad" }) {
  const t =
    tone === "good"
      ? "text-emerald-600 dark:text-emerald-400"
      : tone === "bad"
        ? "text-rose-600 dark:text-rose-400"
        : "text-slate-900 dark:text-white";
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-950">
      <div className="text-[11px] font-medium tracking-wide text-slate-500 uppercase">{label}</div>
      <div className={`font-mono text-base font-semibold ${t}`}>{value}</div>
    </div>
  );
}

export const inputCls =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-950";

export const PALETTE = ["#6366f1", "#f43f5e", "#10b981", "#f59e0b", "#0ea5e9", "#a855f7"];

/** Khung tọa độ SVG đơn giản: ánh xạ miền dữ liệu → pixel. */
export function useScale(
  domainX: [number, number],
  domainY: [number, number],
  width: number,
  height: number,
  pad = 32,
) {
  const sx = (x: number) => pad + ((x - domainX[0]) / (domainX[1] - domainX[0])) * (width - 2 * pad);
  const sy = (y: number) => height - pad - ((y - domainY[0]) / (domainY[1] - domainY[0])) * (height - 2 * pad);
  const ix = (px: number) => domainX[0] + ((px - pad) / (width - 2 * pad)) * (domainX[1] - domainX[0]);
  const iy = (py: number) => domainY[0] + ((height - pad - py) / (height - 2 * pad)) * (domainY[1] - domainY[0]);
  return { sx, sy, ix, iy, pad };
}

export function Axes({
  width,
  height,
  domainX,
  domainY,
  ticksX = 5,
  ticksY = 5,
  pad = 32,
}: {
  width: number;
  height: number;
  domainX: [number, number];
  domainY: [number, number];
  ticksX?: number;
  ticksY?: number;
  pad?: number;
}) {
  const { sx, sy } = useScale(domainX, domainY, width, height, pad);
  const xs = Array.from({ length: ticksX + 1 }, (_, i) => domainX[0] + (i * (domainX[1] - domainX[0])) / ticksX);
  const ys = Array.from({ length: ticksY + 1 }, (_, i) => domainY[0] + (i * (domainY[1] - domainY[0])) / ticksY);
  const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Number(v.toFixed(2)).toString());
  return (
    <g className="text-slate-300 dark:text-slate-700" fontSize={10}>
      {xs.map((x) => (
        <g key={`x${x}`}>
          <line x1={sx(x)} x2={sx(x)} y1={pad} y2={height - pad} stroke="currentColor" strokeDasharray="2 3" />
          <text x={sx(x)} y={height - pad + 14} textAnchor="middle" className="fill-slate-500">
            {fmt(x)}
          </text>
        </g>
      ))}
      {ys.map((y) => (
        <g key={`y${y}`}>
          <line x1={pad} x2={width - pad} y1={sy(y)} y2={sy(y)} stroke="currentColor" strokeDasharray="2 3" />
          <text x={pad - 6} y={sy(y) + 3} textAnchor="end" className="fill-slate-500">
            {fmt(y)}
          </text>
        </g>
      ))}
      {domainY[0] < 0 && domainY[1] > 0 && (
        <line x1={pad} x2={width - pad} y1={sy(0)} y2={sy(0)} className="stroke-slate-400 dark:stroke-slate-500" />
      )}
      {domainX[0] < 0 && domainX[1] > 0 && (
        <line x1={sx(0)} x2={sx(0)} y1={pad} y2={height - pad} className="stroke-slate-400 dark:stroke-slate-500" />
      )}
    </g>
  );
}

/** Bộ sinh số ngẫu nhiên có seed (mulberry32) để demo cho kết quả lặp lại được. */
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
