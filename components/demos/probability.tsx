/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useMemo, useRef, useState } from "react";
import T from "../T";
import { Axes, Btn, DemoFrame, PALETTE, Slider, Stat, gaussian, inputCls, rng, useScale } from "./ui";

/* ------------------------------------------------------------------ */
/* Naive Bayes – Play Tennis                                           */
/* ------------------------------------------------------------------ */

const FEATURES = ["Outlook", "Temperature", "Humidity", "Wind"] as const;
const TENNIS: [string, string, string, string, "Yes" | "No"][] = [
  ["Sunny", "Hot", "High", "Weak", "No"],
  ["Sunny", "Hot", "High", "Strong", "No"],
  ["Overcast", "Hot", "High", "Weak", "Yes"],
  ["Rain", "Mild", "High", "Weak", "Yes"],
  ["Rain", "Cool", "Normal", "Weak", "Yes"],
  ["Rain", "Cool", "Normal", "Strong", "No"],
  ["Overcast", "Cool", "Normal", "Strong", "Yes"],
  ["Overcast", "Mild", "High", "Weak", "No"],
  ["Sunny", "Cool", "Normal", "Weak", "Yes"],
  ["Rain", "Mild", "Normal", "Weak", "Yes"],
];
const VALUES = FEATURES.map((_, f) => [...new Set(TENNIS.map((r) => r[f]))].sort());

export function NaiveBayesDemo() {
  const [x, setX] = useState(["Sunny", "Cool", "High", "Strong"]);
  const [alpha, setAlpha] = useState(0);
  const classes = ["Yes", "No"] as const;
  const res = classes.map((c) => {
    const rows = TENNIS.filter((r) => r[4] === c);
    const prior = rows.length / TENNIS.length;
    const likes = FEATURES.map((_, f) => {
      const cnt = rows.filter((r) => r[f] === x[f]).length;
      return { cnt, total: rows.length, p: (cnt + alpha) / (rows.length + alpha * VALUES[f].length) };
    });
    const score = likes.reduce((s, l) => s * l.p, prior);
    return { c, prior, rows: rows.length, likes, score };
  });
  const sum = res[0].score + res[1].score;
  const winner = res[0].score >= res[1].score ? "Yes" : "No";
  return (
    <DemoFrame
      title={<T vi="Bộ phân loại Naive Bayes – Play Tennis" en="Naive Bayes classifier – Play Tennis" />}
      hint={
        <T
          vi="Chọn điều kiện thời tiết của ngày cần dự đoán. Mặc định là D11 trong bài tập: (Sunny, Cool, High, Strong)."
          en="Pick the weather of the day to predict. Default is D11 from the exercise: (Sunny, Cool, High, Strong)."
        />
      }
    >
      <div className="overflow-x-auto">
        <table className="w-full font-mono text-xs">
          <thead>
            <tr className="bg-slate-100 dark:bg-slate-800">
              <th className="px-2 py-1 text-left">Day</th>
              {FEATURES.map((f) => (
                <th key={f} className="px-2 py-1 text-left">
                  {f}
                </th>
              ))}
              <th className="px-2 py-1 text-left">PlayTennis</th>
            </tr>
          </thead>
          <tbody>
            {TENNIS.map((r, i) => (
              <tr key={i} className="border-t border-slate-100 dark:border-slate-800">
                <td className="px-2 py-0.5 text-slate-400">D{i + 1}</td>
                {r.slice(0, 4).map((v, f) => (
                  <td key={f} className={`px-2 py-0.5 ${v === x[f] ? "bg-amber-100 font-bold dark:bg-amber-900/40" : ""}`}>
                    {v}
                  </td>
                ))}
                <td className={`px-2 py-0.5 font-bold ${r[4] === "Yes" ? "text-emerald-600" : "text-rose-600"}`}>{r[4]}</td>
              </tr>
            ))}
            <tr className="border-t-2 border-indigo-400">
              <td className="px-2 py-1 font-bold text-indigo-600">X</td>
              {FEATURES.map((_, f) => (
                <td key={f} className="px-1 py-1">
                  <select
                    value={x[f]}
                    onChange={(e) => setX((old) => old.map((v, i) => (i === f ? e.target.value : v)))}
                    className="rounded border border-slate-300 bg-white px-1 py-0.5 dark:border-slate-700 dark:bg-slate-950"
                  >
                    {VALUES[f].map((v) => (
                      <option key={v}>{v}</option>
                    ))}
                  </select>
                </td>
              ))}
              <td className={`px-2 py-1 font-bold ${winner === "Yes" ? "text-emerald-600" : "text-rose-600"}`}>{winner}?</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div className="mt-4 max-w-xs">
        <Slider label={<T vi="Laplace smoothing α" en="Laplace smoothing α" />} value={alpha} min={0} max={2} step={1} onChange={setAlpha} />
      </div>
      <div className="mt-4 grid gap-3 md:grid-cols-2">
        {res.map((r) => (
          <div
            key={r.c}
            className={`rounded-xl border p-3 font-mono text-xs ${
              r.c === winner ? "border-emerald-400 bg-emerald-50 dark:bg-emerald-950/30" : "border-slate-200 dark:border-slate-800"
            }`}
          >
            <div className="mb-1 font-bold">P(Play={r.c} | X) ∝</div>
            <div>
              P({r.c}) = {r.rows}/{TENNIS.length} = {r.prior.toFixed(3)}
            </div>
            {r.likes.map((l, f) => (
              <div key={f}>
                × P({x[f]}|{r.c}) = ({l.cnt}
                {alpha ? `+${alpha}` : ""})/({l.total}
                {alpha ? `+${alpha * VALUES[f].length}` : ""}) = {l.p.toFixed(3)}
              </div>
            ))}
            <div className="mt-1 border-t border-slate-300 pt-1 font-bold dark:border-slate-700">
              = {r.score.toFixed(5)} → {((r.score / (sum || 1)) * 100).toFixed(1)}%
            </div>
          </div>
        ))}
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Descriptive statistics                                              */
/* ------------------------------------------------------------------ */

export function StatisticsDemo() {
  const [raw, setRaw] = useState("2, 0, 2, 2, 7, 4, -2, 5, -1, -1");
  const [sample, setSample] = useState(false);
  const xs = raw
    .split(/[,\s]+/)
    .map(Number)
    .filter((v) => !Number.isNaN(v) && raw.trim() !== "");
  const n = xs.length;
  const mean = n ? xs.reduce((a, b) => a + b, 0) / n : 0;
  const sorted = [...xs].sort((a, b) => a - b);
  const median = !n ? 0 : n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const ss = xs.reduce((a, b) => a + (b - mean) ** 2, 0);
  const variance = n > (sample ? 1 : 0) ? ss / (n - (sample ? 1 : 0)) : 0;
  const counts: Record<number, number> = {};
  xs.forEach((v) => (counts[v] = (counts[v] ?? 0) + 1));
  const mode = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0];
  const lo = sorted[0] ?? 0,
    hi = sorted[n - 1] ?? 1;
  const bins = 8;
  const width = (hi - lo || 1) / bins;
  const hist = Array.from({ length: bins }, (_, i) => xs.filter((v) => Math.min(bins - 1, Math.floor((v - lo) / width)) === i).length);
  const hmax = Math.max(1, ...hist);
  const std = Math.sqrt(variance);
  const pos = (v: number) => `${((v - lo) / (hi - lo || 1)) * 100}%`;
  return (
    <DemoFrame
      title={<T vi="Thống kê mô tả" en="Descriptive statistics" />}
      hint={<T vi="Nhập dãy số, thử thêm một giá trị ngoại lai (ví dụ 100) và so sánh mean với median." en="Enter numbers, add an outlier (e.g. 100) and compare mean with median." />}
    >
      <input className={inputCls} value={raw} onChange={(e) => setRaw(e.target.value)} />
      <label className="mt-3 flex items-center gap-2 text-xs">
        <input type="checkbox" checked={sample} onChange={(e) => setSample(e.target.checked)} className="accent-indigo-600" />
        <T vi="Phương sai mẫu (chia cho n − 1)" en="Sample variance (divide by n − 1)" />
      </label>
      <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        <Stat label="n" value={n} />
        <Stat label="mean" value={mean.toFixed(3)} />
        <Stat label="median" value={median.toFixed(3)} />
        <Stat label="mode" value={mode ?? "-"} />
        <Stat label={sample ? "var (s²)" : "var (σ²)"} value={variance.toFixed(3)} />
        <Stat label="std" value={std.toFixed(3)} />
      </div>
      <div className="relative mt-6 flex h-32 items-end gap-1 border-b border-slate-300 dark:border-slate-700">
        {hist.map((h, i) => (
          <div key={i} className="flex-1 rounded-t bg-indigo-400/80" style={{ height: `${(h / hmax) * 100}%` }} title={`${h}`} />
        ))}
        {n > 0 && (
          <>
            <div className="absolute top-0 bottom-0 w-0.5 bg-rose-500" style={{ left: pos(mean) }} />
            <div className="absolute top-0 bottom-0 w-0.5 bg-emerald-500" style={{ left: pos(median) }} />
          </>
        )}
      </div>
      <div className="mt-2 flex gap-4 text-xs">
        <span className="text-rose-500">━ mean</span>
        <span className="text-emerald-500">━ median</span>
        <span className="ml-auto font-mono text-slate-500">
          [{lo}, {hi}]
        </span>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Correlation                                                         */
/* ------------------------------------------------------------------ */

export function CorrelationDemo() {
  const [rho, setRho] = useState(0.7);
  const [n, setN] = useState(80);
  const [seed, setSeed] = useState(1);
  const [outlier, setOutlier] = useState(false);
  const pts = useMemo(() => {
    const r = rng(seed);
    const out = Array.from({ length: n }, () => {
      const a = gaussian(r),
        b = gaussian(r);
      return [a, rho * a + Math.sqrt(1 - rho * rho) * b] as [number, number];
    });
    if (outlier) out.push([3.2, -3.2]);
    return out;
  }, [rho, n, seed, outlier]);
  const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  const cov = pts.reduce((s, p) => s + (p[0] - mx) * (p[1] - my), 0) / (pts.length - 1);
  const sx_ = Math.sqrt(pts.reduce((s, p) => s + (p[0] - mx) ** 2, 0) / (pts.length - 1));
  const sy_ = Math.sqrt(pts.reduce((s, p) => s + (p[1] - my) ** 2, 0) / (pts.length - 1));
  const r = cov / (sx_ * sy_);
  const W = 420,
    H = 320;
  const dom: [number, number] = [-3.5, 3.5];
  const { sx, sy } = useScale(dom, dom, W, H);
  const slope = cov / (sx_ * sx_);
  return (
    <DemoFrame
      title={<T vi="Hệ số tương quan Pearson" en="Pearson correlation coefficient" />}
      hint={<T vi="Điều chỉnh mức tương quan thật ρ rồi xem r ước lượng từ mẫu. Bật điểm ngoại lai để thấy r nhạy cảm thế nào." en="Adjust the true correlation ρ and see the sample estimate r. Toggle an outlier to see how sensitive r is." />}
    >
      <div className="grid gap-6 md:grid-cols-[1.3fr_1fr]">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
          <Axes width={W} height={H} domainX={dom} domainY={dom} ticksX={7} ticksY={7} />
          <line x1={sx(-3.5)} y1={sy(my + slope * (-3.5 - mx))} x2={sx(3.5)} y2={sy(my + slope * (3.5 - mx))} stroke={PALETTE[1]} strokeWidth={2} />
          {pts.map((p, i) => (
            <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={outlier && i === pts.length - 1 ? 6 : 3.5} fill={outlier && i === pts.length - 1 ? PALETTE[3] : PALETTE[0]} fillOpacity={0.7} />
          ))}
        </svg>
        <div className="space-y-3">
          <Slider label="ρ" value={rho} min={-0.99} max={0.99} step={0.01} onChange={setRho} format={(v) => v.toFixed(2)} />
          <Slider label="n" value={n} min={5} max={300} onChange={setN} />
          <div className="flex flex-wrap gap-2">
            <Btn variant="ghost" onClick={() => setSeed((s) => s + 1)}>
              <T vi="Lấy mẫu lại" en="Resample" />
            </Btn>
            <Btn variant={outlier ? "primary" : "ghost"} onClick={() => setOutlier((o) => !o)}>
              <T vi="Điểm ngoại lai" en="Outlier" />
            </Btn>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="cov(X, Y)" value={cov.toFixed(3)} />
            <Stat label="r" value={r.toFixed(3)} tone={Math.abs(r) > 0.7 ? "good" : "default"} />
          </div>
          <p className="text-xs text-slate-500">
            r = cov(X,Y) / (σ<sub>X</sub> σ<sub>Y</sub>) ∈ [−1, 1]
          </p>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Spam filter – Multinomial Naive Bayes                               */
/* ------------------------------------------------------------------ */

const SMS: [string, "spam" | "ham"][] = [
  ["WINNER! You have won a free prize, call now to claim", "spam"],
  ["Free entry to win cash, text WIN to 80086 now", "spam"],
  ["Congratulations you won a free ticket, claim your prize now", "spam"],
  ["URGENT! Your account has a cash bonus, call now", "spam"],
  ["Get a free mobile phone now, limited offer, text YES", "spam"],
  ["You are selected to receive cash prize, reply now", "spam"],
  ["Claim your free vacation now, call this number", "spam"],
  ["Cheap loans available, win money fast, click now", "spam"],
  ["Hey, are we still meeting for lunch today?", "ham"],
  ["I will call you later, I am in a meeting", "ham"],
  ["Can you send me the homework from class?", "ham"],
  ["See you at home tonight, love you", "ham"],
  ["Ok lar, I am going to sleep now, talk tomorrow", "ham"],
  ["Did you finish the project report for the team?", "ham"],
  ["Let us watch a movie this weekend", "ham"],
  ["Mom said dinner is ready, come home soon", "ham"],
  ["Thanks for the help today, see you tomorrow at school", "ham"],
  ["What time is the meeting tomorrow?", "ham"],
];
const tokenize = (s: string) => s.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);

export function SpamNBDemo() {
  const [msg, setMsg] = useState("Call now to claim your free prize");
  const model = useMemo(() => {
    const vocab = new Set<string>();
    const counts = { spam: {} as Record<string, number>, ham: {} as Record<string, number> };
    const totals = { spam: 0, ham: 0 };
    const docs = { spam: 0, ham: 0 };
    for (const [t, y] of SMS) {
      docs[y]++;
      for (const w of tokenize(t)) {
        vocab.add(w);
        counts[y][w] = (counts[y][w] ?? 0) + 1;
        totals[y]++;
      }
    }
    return { vocab, counts, totals, docs };
  }, []);
  const words = tokenize(msg);
  const V = model.vocab.size;
  const score = (y: "spam" | "ham") =>
    Math.log(model.docs[y] / SMS.length) +
    words.reduce((s, w) => s + (model.vocab.has(w) ? Math.log(((model.counts[y][w] ?? 0) + 1) / (model.totals[y] + V)) : 0), 0);
  const ls = score("spam"),
    lh = score("ham");
  const pSpam = 1 / (1 + Math.exp(lh - ls));
  return (
    <DemoFrame
      title={<T vi="Lọc tin nhắn spam (Multinomial NB)" en="SMS spam filter (Multinomial NB)" />}
      hint={
        <T
          vi={`Mô hình huấn luyện trên ${SMS.length} tin nhắn mẫu, Laplace smoothing α = 1, tính bằng log-xác suất. Gõ tin nhắn tiếng Anh để thử.`}
          en={`Trained on ${SMS.length} sample messages with Laplace smoothing α = 1, using log-probabilities. Type an English message to try it.`}
        />
      }
    >
      <input className={inputCls} value={msg} onChange={(e) => setMsg(e.target.value)} />
      <div className="mt-3 flex flex-wrap gap-1.5">
        {words.map((w, i) => {
          if (!model.vocab.has(w))
            return (
              <span key={i} className="rounded bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-400 line-through dark:bg-slate-800">
                {w}
              </span>
            );
          const lr =
            Math.log(((model.counts.spam[w] ?? 0) + 1) / (model.totals.spam + V)) -
            Math.log(((model.counts.ham[w] ?? 0) + 1) / (model.totals.ham + V));
          const c = lr > 0 ? `rgba(244,63,94,${Math.min(0.85, lr / 2.5)})` : `rgba(16,185,129,${Math.min(0.85, -lr / 2.5)})`;
          return (
            <span key={i} className="rounded px-2 py-0.5 font-mono text-xs" style={{ background: c }} title={`log-ratio ${lr.toFixed(2)}`}>
              {w}
            </span>
          );
        })}
      </div>
      <div className="mt-4 h-3 overflow-hidden rounded-full bg-emerald-200 dark:bg-emerald-900">
        <div className="h-full bg-rose-500 transition-all" style={{ width: `${pSpam * 100}%` }} />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="log P(spam|x)" value={ls.toFixed(2)} />
        <Stat label="log P(ham|x)" value={lh.toFixed(2)} />
        <Stat label={<T vi="Kết luận" en="Verdict" />} value={pSpam > 0.5 ? `SPAM ${(pSpam * 100).toFixed(0)}%` : `HAM ${((1 - pSpam) * 100).toFixed(0)}%`} tone={pSpam > 0.5 ? "bad" : "good"} />
      </div>
      <p className="mt-2 text-xs text-slate-500">
        <T vi="Đỏ: từ nghiêng về spam · Xanh: nghiêng về ham · Gạch ngang: không có trong từ điển (bỏ qua)." en="Red: spam-leaning word · Green: ham-leaning · Struck out: not in vocabulary (ignored)." />
      </p>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* k-NN / vector search                                                */
/* ------------------------------------------------------------------ */

const KNN_POINTS = (() => {
  const r = rng(42);
  const centers = [
    [-1.6, 1.2],
    [1.6, 1.4],
    [0.2, -1.6],
  ];
  return centers.flatMap((c, k) => Array.from({ length: 18 }, () => ({ x: c[0] + gaussian(r) * 0.75, y: c[1] + gaussian(r) * 0.75, k })));
})();

export function KnnDemo() {
  const [q, setQ] = useState<[number, number]>([0.1, 0.3]);
  const [k, setK] = useState(5);
  const [metric, setMetric] = useState<"l2" | "cos">("l2");
  const ref = useRef<SVGSVGElement>(null);
  const W = 420,
    H = 340;
  const dom: [number, number] = [-3.5, 3.5];
  const { sx, sy, ix, iy } = useScale(dom, dom, W, H);
  const dist = (p: { x: number; y: number }) =>
    metric === "l2"
      ? Math.hypot(p.x - q[0], p.y - q[1])
      : 1 - (p.x * q[0] + p.y * q[1]) / ((Math.hypot(p.x, p.y) || 1) * (Math.hypot(...q) || 1));
  const ranked = KNN_POINTS.map((p, i) => ({ ...p, i, d: dist(p) })).sort((a, b) => a.d - b.d);
  const nn = ranked.slice(0, k);
  const votes = [0, 1, 2].map((c) => nn.filter((p) => p.k === c).length);
  const pred = votes.indexOf(Math.max(...votes));
  const names = ["A", "B", "C"];
  return (
    <DemoFrame
      title={<T vi="Tìm kiếm k láng giềng gần nhất (k-NN)" en="k-nearest-neighbour search (k-NN)" />}
      hint={
        <T
          vi="Bấm vào mặt phẳng để đặt vector truy vấn. Đây chính là thứ vector database (FAISS IndexFlatL2 / IndexFlatIP) làm, chỉ là trên hàng triệu vector nhiều chiều."
          en="Click the plane to place the query vector. This is exactly what a vector database (FAISS IndexFlatL2 / IndexFlatIP) does, just over millions of high-dimensional vectors."
        />
      }
    >
      <div className="grid gap-6 md:grid-cols-[1.3fr_1fr]">
        <svg
          ref={ref}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full cursor-crosshair"
          onClick={(e) => {
            const r = ref.current!.getBoundingClientRect();
            setQ([ix(((e.clientX - r.left) / r.width) * W), iy(((e.clientY - r.top) / r.height) * H)]);
          }}
        >
          <Axes width={W} height={H} domainX={dom} domainY={dom} ticksX={7} ticksY={7} />
          {nn.map((p) => (
            <line key={p.i} x1={sx(q[0])} y1={sy(q[1])} x2={sx(p.x)} y2={sy(p.y)} stroke={PALETTE[p.k]} strokeOpacity={0.5} />
          ))}
          {KNN_POINTS.map((p, i) => (
            <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={nn.some((n) => n.i === i) ? 6 : 4} fill={PALETTE[p.k]} fillOpacity={nn.some((n) => n.i === i) ? 1 : 0.45} />
          ))}
          <rect x={sx(q[0]) - 7} y={sy(q[1]) - 7} width={14} height={14} fill={PALETTE[pred]} stroke="black" strokeWidth={2} transform={`rotate(45 ${sx(q[0])} ${sy(q[1])})`} />
        </svg>
        <div className="space-y-3">
          <Slider label="k" value={k} min={1} max={15} onChange={setK} />
          <div className="flex gap-2">
            <Btn variant={metric === "l2" ? "primary" : "ghost"} onClick={() => setMetric("l2")}>
              L2
            </Btn>
            <Btn variant={metric === "cos" ? "primary" : "ghost"} onClick={() => setMetric("cos")}>
              Cosine
            </Btn>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {votes.map((v, c) => (
              <Stat key={c} label={<span style={{ color: PALETTE[c] }}>class {names[c]}</span>} value={v} />
            ))}
          </div>
          <Stat label={<T vi="Dự đoán" en="Prediction" />} value={`class ${names[pred]}`} />
          <div className="max-h-32 overflow-auto font-mono text-[11px] text-slate-500">
            {nn.map((p, r) => (
              <div key={p.i}>
                #{r + 1} id={p.i} class={names[p.k]} d={p.d.toFixed(3)}
              </div>
            ))}
          </div>
        </div>
      </div>
    </DemoFrame>
  );
}
