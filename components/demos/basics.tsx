/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useMemo, useState } from "react";
import T from "../T";
import { Axes, Btn, DemoFrame, PALETTE, Slider, Stat, inputCls, rng, useScale } from "./ui";

/* ------------------------------------------------------------------ */
/* Activation functions                                                */
/* ------------------------------------------------------------------ */

const ACTS: Record<string, { f: (x: number, a: number) => number; d: (x: number, a: number) => number; tex: string }> = {
  sigmoid: {
    f: (x) => 1 / (1 + Math.exp(-x)),
    d: (x) => {
      const s = 1 / (1 + Math.exp(-x));
      return s * (1 - s);
    },
    tex: "σ(x) = 1 / (1 + e^(−x))",
  },
  tanh: { f: (x) => Math.tanh(x), d: (x) => 1 - Math.tanh(x) ** 2, tex: "tanh(x) = (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ)" },
  relu: { f: (x) => Math.max(0, x), d: (x) => (x > 0 ? 1 : 0), tex: "relu(x) = max(0, x)" },
  "leaky relu": { f: (x, a) => (x > 0 ? x : a * x), d: (x, a) => (x > 0 ? 1 : a), tex: "x if x>0, αx otherwise" },
  elu: { f: (x, a) => (x > 0 ? x : a * (Math.exp(x) - 1)), d: (x, a) => (x > 0 ? 1 : a * Math.exp(x)), tex: "x if x>0, α(eˣ−1) otherwise" },
};

export function ActivationDemo() {
  const [name, setName] = useState("sigmoid");
  const [x, setX] = useState(1.5);
  const [alpha, setAlpha] = useState(1);
  const [showD, setShowD] = useState(true);
  const W = 560,
    H = 300;
  const dx: [number, number] = [-5, 5];
  const dy: [number, number] = [-1.5, 3];
  const { sx, sy } = useScale(dx, dy, W, H);
  const act = ACTS[name];
  const path = (fn: (v: number) => number) =>
    Array.from({ length: 201 }, (_, i) => {
      const v = dx[0] + (i / 200) * (dx[1] - dx[0]);
      const y = Math.min(Math.max(fn(v), dy[0] - 1), dy[1] + 1);
      return `${i ? "L" : "M"}${sx(v).toFixed(1)},${sy(y).toFixed(1)}`;
    }).join("");
  const fx = act.f(x, alpha);
  return (
    <DemoFrame
      title={<T vi="Hàm kích hoạt & đạo hàm" en="Activation functions & derivatives" />}
      hint={
        <T
          vi="Chọn hàm, kéo x để xem f(x) và f′(x). Để ý vùng đạo hàm gần 0 của sigmoid/tanh (vanishing gradient)."
          en="Pick a function and drag x to see f(x) and f′(x). Notice where the sigmoid/tanh derivative is near 0 (vanishing gradient)."
        />
      }
    >
      <div className="mb-4 flex flex-wrap gap-2">
        {Object.keys(ACTS).map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => setName(k)}
            className={`rounded-full px-3 py-1 font-mono text-xs font-semibold transition ${
              name === k ? "bg-indigo-600 text-white" : "bg-slate-100 hover:bg-slate-200 dark:bg-slate-800"
            }`}
          >
            {k}
          </button>
        ))}
        <label className="ml-auto flex items-center gap-2 text-xs">
          <input type="checkbox" checked={showD} onChange={(e) => setShowD(e.target.checked)} className="accent-indigo-600" />
          <T vi="Hiện đạo hàm" en="Show derivative" />
        </label>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        <Axes width={W} height={H} domainX={dx} domainY={dy} ticksX={10} ticksY={9} />
        <path d={path((v) => act.f(v, alpha))} fill="none" stroke={PALETTE[0]} strokeWidth={2.5} />
        {showD && <path d={path((v) => act.d(v, alpha))} fill="none" stroke={PALETTE[1]} strokeWidth={2} strokeDasharray="6 4" />}
        <circle cx={sx(x)} cy={sy(Math.min(fx, dy[1]))} r={6} fill={PALETTE[0]} stroke="white" strokeWidth={2} />
      </svg>
      <div className="mt-2 flex gap-4 text-xs">
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-5 bg-indigo-500" /> f(x)
        </span>
        {showD && (
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-5 border-t-2 border-dashed border-rose-500" /> f′(x)
          </span>
        )}
        <span className="ml-auto font-mono text-slate-500">{act.tex}</span>
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Slider label="x" value={x} min={-5} max={5} step={0.1} onChange={setX} format={(v) => v.toFixed(1)} />
        {(name === "elu" || name === "leaky relu") && (
          <Slider label="α" value={alpha} min={0.01} max={2} step={0.01} onChange={setAlpha} format={(v) => v.toFixed(2)} />
        )}
      </div>
      <div className="mt-4 grid grid-cols-2 gap-3">
        <Stat label={`${name}: f(${x.toFixed(1)})`} value={fx.toFixed(6)} />
        <Stat label={`f′(${x.toFixed(1)})`} value={act.d(x, alpha).toFixed(6)} />
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* F1-score + loss functions                                           */
/* ------------------------------------------------------------------ */

export function MetricsDemo() {
  const [tp, setTp] = useState(2);
  const [fp, setFp] = useState(3);
  const [fn, setFn] = useState(4);
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;

  const [n, setN] = useState(5);
  const [seed, setSeed] = useState(7);
  const samples = useMemo(() => {
    const r = rng(seed);
    return Array.from({ length: n }, () => ({ pred: r() * 10, target: r() * 10 }));
  }, [n, seed]);
  const mae = samples.reduce((s, x) => s + Math.abs(x.target - x.pred), 0) / n;
  const mse = samples.reduce((s, x) => s + (x.target - x.pred) ** 2, 0) / n;

  return (
    <DemoFrame
      title={<T vi="Precision, Recall, F1 & hàm mất mát" en="Precision, Recall, F1 & loss functions" />}
      hint={
        <T
          vi="Đây chính là hai bài tự luận của bài tập Module 1 – Week 1. Thử tp=2, fp=3, fn=4 để đối chiếu với đáp án mẫu."
          en="These are two exercises from Module 1 – Week 1. Try tp=2, fp=3, fn=4 to compare with the reference answer."
        />
      }
    >
      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <h5 className="mb-3 font-semibold">F1-score</h5>
          <div className="grid gap-3">
            <Slider label="TP" value={tp} min={0} max={50} onChange={setTp} />
            <Slider label="FP" value={fp} min={0} max={50} onChange={setFp} />
            <Slider label="FN" value={fn} min={0} max={50} onChange={setFn} />
          </div>
          <div className="mt-4 grid grid-cols-3 gap-2">
            <Stat label="Precision" value={precision.toFixed(4)} />
            <Stat label="Recall" value={recall.toFixed(4)} />
            <Stat label="F1" value={f1.toFixed(4)} tone={f1 > 0.7 ? "good" : f1 < 0.4 ? "bad" : "default"} />
          </div>
        </div>
        <div>
          <h5 className="mb-3 flex items-center gap-2 font-semibold">
            MAE / MSE / RMSE
            <span className="ml-auto">
              <Btn variant="ghost" onClick={() => setSeed((s) => s + 1)}>
                <T vi="Sinh lại" en="Resample" />
              </Btn>
            </span>
          </h5>
          <Slider label="num_samples" value={n} min={1} max={10} onChange={setN} />
          <div className="mt-3 max-h-40 overflow-auto rounded-lg border border-slate-200 dark:border-slate-800">
            <table className="w-full font-mono text-xs">
              <thead className="bg-slate-50 dark:bg-slate-950">
                <tr>
                  <th className="px-2 py-1 text-left">sample</th>
                  <th className="px-2 py-1 text-right">predict</th>
                  <th className="px-2 py-1 text-right">target</th>
                  <th className="px-2 py-1 text-right">|y−ŷ|</th>
                </tr>
              </thead>
              <tbody>
                {samples.map((s, i) => (
                  <tr key={i} className="border-t border-slate-100 dark:border-slate-800">
                    <td className="px-2 py-1">sample-{i}</td>
                    <td className="px-2 py-1 text-right">{s.pred.toFixed(3)}</td>
                    <td className="px-2 py-1 text-right">{s.target.toFixed(3)}</td>
                    <td className="px-2 py-1 text-right">{Math.abs(s.target - s.pred).toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2">
            <Stat label="MAE" value={mae.toFixed(3)} />
            <Stat label="MSE" value={mse.toFixed(3)} />
            <Stat label="RMSE" value={Math.sqrt(mse).toFixed(3)} />
          </div>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Sliding window max                                                  */
/* ------------------------------------------------------------------ */

export function SlidingWindowDemo() {
  const [raw, setRaw] = useState("3, 4, 5, 1, -44, 5, 10, 12, 33, 1");
  const [k, setK] = useState(3);
  const [pos, setPos] = useState(0);
  const nums = raw
    .split(/[,\s]+/)
    .map(Number)
    .filter((v) => !Number.isNaN(v));
  const kk = Math.min(Math.max(1, k), Math.max(1, nums.length));
  const steps = Math.max(0, nums.length - kk + 1);
  const p = Math.min(pos, Math.max(0, steps - 1));
  const result = Array.from({ length: steps }, (_, i) => Math.max(...nums.slice(i, i + kk)));
  return (
    <DemoFrame
      title={<T vi="Giá trị lớn nhất trong cửa sổ trượt" en="Maximum in a sliding window" />}
      hint={<T vi="Nhập list số, chọn kích thước cửa sổ k rồi trượt cửa sổ." en="Enter a list of numbers, choose window size k, then slide the window." />}
    >
      <input className={inputCls} value={raw} onChange={(e) => setRaw(e.target.value)} />
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <Slider label="k" value={kk} min={1} max={Math.max(1, nums.length)} onChange={setK} />
        <Slider label={<T vi="Vị trí cửa sổ" en="Window position" />} value={p} min={0} max={Math.max(0, steps - 1)} onChange={setPos} />
      </div>
      <div className="mt-5 flex flex-wrap gap-1.5">
        {nums.map((v, i) => {
          const inWin = i >= p && i < p + kk;
          const isMax = inWin && v === result[p] && nums.slice(p, i).every((u) => u !== v);
          return (
            <div
              key={i}
              className={`grid h-11 w-11 place-items-center rounded-lg border font-mono text-sm font-semibold transition ${
                isMax
                  ? "border-emerald-500 bg-emerald-500 text-white"
                  : inWin
                    ? "border-indigo-400 bg-indigo-100 dark:bg-indigo-900/50"
                    : "border-slate-200 text-slate-400 dark:border-slate-800"
              }`}
            >
              {v}
            </div>
          );
        })}
      </div>
      <p className="mt-4 font-mono text-xs">
        result = [
        {result.map((r, i) => (
          <span key={i} className={i === p ? "font-bold text-emerald-600" : ""}>
            {r}
            {i < result.length - 1 ? ", " : ""}
          </span>
        ))}
        ]
      </p>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Word / character frequency                                          */
/* ------------------------------------------------------------------ */

export function WordFreqDemo() {
  const [text, setText] = useState(
    "He who conquers himself is the mightiest warrior. Try not to become a man of success but rather become a man of value.",
  );
  const [mode, setMode] = useState<"word" | "char">("word");
  const counts = useMemo(() => {
    const d: Record<string, number> = {};
    if (mode === "word") {
      const clean = text.toLowerCase().replace(/[.,!?;:"'()]/g, " ");
      for (const w of clean.split(/\s+/).filter(Boolean)) d[w] = (d[w] ?? 0) + 1;
    } else {
      for (const c of text) if (c.trim()) d[c] = (d[c] ?? 0) + 1;
    }
    return Object.entries(d).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  }, [text, mode]);
  const max = counts[0]?.[1] ?? 1;
  return (
    <DemoFrame
      title={<T vi="Đếm tần suất bằng dictionary" en="Counting frequencies with a dictionary" />}
      hint={<T vi="Mỗi key là một từ/ký tự, value là số lần xuất hiện." en="Each key is a word/character; the value is its count." />}
    >
      <textarea className={`${inputCls} h-24`} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="mt-3 flex gap-2">
        <Btn variant={mode === "word" ? "primary" : "ghost"} onClick={() => setMode("word")}>
          <T vi="Theo từ" en="Words" />
        </Btn>
        <Btn variant={mode === "char" ? "primary" : "ghost"} onClick={() => setMode("char")}>
          <T vi="Theo ký tự" en="Characters" />
        </Btn>
        <span className="ml-auto self-center text-xs text-slate-500">
          {counts.length} keys
        </span>
      </div>
      <div className="mt-4 grid max-h-72 gap-1 overflow-auto pr-1">
        {counts.slice(0, 40).map(([k, v]) => (
          <div key={k} className="flex items-center gap-2 font-mono text-xs">
            <span className="w-28 truncate text-right">&apos;{k}&apos;</span>
            <div className="h-4 rounded bg-indigo-500/80" style={{ width: `${(v / max) * 70}%` }} />
            <span>{v}</span>
          </div>
        ))}
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Levenshtein distance                                                */
/* ------------------------------------------------------------------ */

export function LevenshteinDemo() {
  const [a, setA] = useState("yu");
  const [b, setB] = useState("you");
  const s = a.slice(0, 14),
    t = b.slice(0, 14);
  const D = useMemo(() => {
    const m = Array.from({ length: s.length + 1 }, (_, i) => Array.from({ length: t.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
    for (let i = 1; i <= s.length; i++)
      for (let j = 1; j <= t.length; j++)
        m[i][j] = Math.min(m[i - 1][j] + 1, m[i][j - 1] + 1, m[i - 1][j - 1] + (s[i - 1] === t[j - 1] ? 0 : 1));
    return m;
  }, [s, t]);
  // truy vết đường đi tối ưu / backtrack the optimal path
  const onPath = new Set<string>();
  let i = s.length,
    j = t.length;
  onPath.add(`${i},${j}`);
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (s[i - 1] === t[j - 1] ? 0 : 1)) {
      i--;
      j--;
    } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) i--;
    else j--;
    onPath.add(`${i},${j}`);
  }
  return (
    <DemoFrame
      title={<T vi="Bảng quy hoạch động Levenshtein" en="Levenshtein dynamic-programming table" />}
      hint={
        <T
          vi="Ô D[i][j] = số phép chèn/xóa/thay thế tối thiểu để biến i ký tự đầu của source thành j ký tự đầu của target. Đường tô màu là chuỗi phép biến đổi tối ưu."
          en="Cell D[i][j] = minimum insertions/deletions/substitutions turning the first i chars of source into the first j chars of target. The highlighted path is an optimal edit sequence."
        />
      }
    >
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-xs font-medium">
          source
          <input className={inputCls} value={a} onChange={(e) => setA(e.target.value)} />
        </label>
        <label className="text-xs font-medium">
          target
          <input className={inputCls} value={b} onChange={(e) => setB(e.target.value)} />
        </label>
      </div>
      <div className="mt-4 overflow-x-auto">
        <table className="border-collapse font-mono text-xs">
          <tbody>
            <tr>
              <td className="h-8 w-8" />
              <td className="h-8 w-8 text-center text-slate-400">#</td>
              {[...t].map((c, k) => (
                <td key={k} className="h-8 w-8 text-center font-bold text-sky-600">
                  {c}
                </td>
              ))}
            </tr>
            {D.map((row, r) => (
              <tr key={r}>
                <td className="h-8 w-8 text-center font-bold text-rose-600">{r === 0 ? "#" : s[r - 1]}</td>
                {row.map((v, c) => (
                  <td
                    key={c}
                    className={`h-8 w-8 border border-slate-200 text-center dark:border-slate-800 ${
                      onPath.has(`${r},${c}`) ? "bg-amber-200 font-bold dark:bg-amber-700/60" : ""
                    } ${r === s.length && c === t.length ? "ring-2 ring-indigo-500" : ""}`}
                  >
                    {v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-4 grid grid-cols-2 gap-3 sm:w-1/2">
        <Stat label={<T vi="Khoảng cách" en="Distance" />} value={D[s.length][t.length]} />
        <Stat
          label={<T vi="Độ tương đồng" en="Similarity" />}
          value={(1 - D[s.length][t.length] / Math.max(1, s.length, t.length)).toFixed(3)}
        />
      </div>
    </DemoFrame>
  );
}
