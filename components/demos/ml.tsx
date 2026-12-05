/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import T from "../T";
import { Axes, Btn, DemoFrame, PALETTE, Slider, Stat, gaussian, rng, useScale } from "./ui";

/** Hook chạy vòng lặp animation khi `running` = true. */
function useLoop(running: boolean, step: () => void, fps = 30) {
  const cb = useRef(step);
  cb.current = step;
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => cb.current(), 1000 / fps);
    return () => clearInterval(id);
  }, [running, fps]);
}

/* ------------------------------------------------------------------ */
/* Linear regression + gradient descent                                */
/* ------------------------------------------------------------------ */

const ADS = (() => {
  // Dữ liệu mô phỏng kiểu Advertising: TV (chuẩn hóa) → Sales
  const r = rng(3);
  return Array.from({ length: 40 }, () => {
    const x = r() * 2 - 1;
    return [x, 1.6 * x + 0.4 + gaussian(r) * 0.35] as [number, number];
  });
})();

export function GradientDescentDemo() {
  const [w, setW] = useState(-1.5);
  const [b, setB] = useState(-1.2);
  const [lr, setLr] = useState(0.1);
  const [running, setRunning] = useState(false);
  const [hist, setHist] = useState<number[]>([]);
  const n = ADS.length;
  const loss = (w_: number, b_: number) => ADS.reduce((s, [x, y]) => s + (w_ * x + b_ - y) ** 2, 0) / n;
  const step = () => {
    let dw = 0,
      db = 0;
    for (const [x, y] of ADS) {
      const e = w * x + b - y;
      dw += (2 * e * x) / n;
      db += (2 * e) / n;
    }
    const nw = w - lr * dw,
      nb = b - lr * db;
    if (!Number.isFinite(nw) || Math.abs(nw) > 1e6) {
      setRunning(false);
      return;
    }
    setW(nw);
    setB(nb);
    setHist((h) => [...h, loss(nw, nb)].slice(-200));
  };
  useLoop(running, step, 20);
  const W = 380,
    H = 280;
  const dx: [number, number] = [-1.1, 1.1],
    dy: [number, number] = [-2.5, 3];
  const s1 = useScale(dx, dy, W, H);
  // contour of loss surface
  const cw: [number, number] = [-2, 4],
    cb: [number, number] = [-2, 2.5];
  const s2 = useScale(cw, cb, W, H);
  const grid = useMemo(() => {
    const cells: { x: number; y: number; v: number }[] = [];
    for (let i = 0; i < 30; i++)
      for (let j = 0; j < 24; j++) {
        const ww = cw[0] + ((i + 0.5) / 30) * (cw[1] - cw[0]);
        const bb = cb[0] + ((j + 0.5) / 24) * (cb[1] - cb[0]);
        cells.push({ x: i, y: j, v: Math.log(1 + loss(ww, bb)) });
      }
    return cells;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const vmax = Math.max(...grid.map((g) => g.v));
  const reset = () => {
    setW(-1.5);
    setB(-1.2);
    setHist([]);
    setRunning(false);
  };
  const cur = loss(w, b);
  return (
    <DemoFrame
      title={<T vi="Gradient Descent cho hồi quy tuyến tính" en="Gradient descent for linear regression" />}
      hint={
        <T
          vi="ŷ = w·x + b, hàm mất mát MSE. Thử learning rate lớn (≥ 1.0) để thấy mô hình phân kỳ."
          en="ŷ = w·x + b with MSE loss. Try a large learning rate (≥ 1.0) to watch it diverge."
        />
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            <Axes width={W} height={H} domainX={dx} domainY={dy} />
            {ADS.map(([x, y], i) => (
              <circle key={i} cx={s1.sx(x)} cy={s1.sy(y)} r={3.5} fill={PALETTE[0]} fillOpacity={0.7} />
            ))}
            <clipPath id="gd-clip">
              <rect x={s1.pad} y={s1.pad} width={W - 2 * s1.pad} height={H - 2 * s1.pad} />
            </clipPath>
            <line clipPath="url(#gd-clip)" x1={s1.sx(dx[0])} y1={s1.sy(w * dx[0] + b)} x2={s1.sx(dx[1])} y2={s1.sy(w * dx[1] + b)} stroke={PALETTE[1]} strokeWidth={2.5} />
          </svg>
          <p className="text-center text-xs text-slate-500">
            <T vi="Dữ liệu & đường hồi quy" en="Data & regression line" />
          </p>
        </div>
        <div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            {grid.map((g, i) => (
              <rect
                key={i}
                x={s2.pad + (g.x * (W - 2 * s2.pad)) / 30}
                y={H - s2.pad - ((g.y + 1) * (H - 2 * s2.pad)) / 24}
                width={(W - 2 * s2.pad) / 30 + 0.5}
                height={(H - 2 * s2.pad) / 24 + 0.5}
                fill={`hsl(${240 - (g.v / vmax) * 200} 80% ${55 + (g.v / vmax) * 10}%)`}
                fillOpacity={0.55}
              />
            ))}
            <Axes width={W} height={H} domainX={cw} domainY={cb} ticksX={6} ticksY={5} />
            <circle cx={s2.sx(1.6)} cy={s2.sy(0.4)} r={4} fill="white" stroke="black" />
            <circle cx={s2.sx(Math.max(cw[0], Math.min(cw[1], w)))} cy={s2.sy(Math.max(cb[0], Math.min(cb[1], b)))} r={6} fill={PALETTE[1]} stroke="white" strokeWidth={2} />
          </svg>
          <p className="text-center text-xs text-slate-500">
            <T vi="Mặt mất mát L(w, b) — trục ngang w, trục dọc b" en="Loss surface L(w, b) — w horizontal, b vertical" />
          </p>
        </div>
      </div>
      <div className="mt-4 grid gap-4 md:grid-cols-[1fr_1fr]">
        <div className="space-y-3">
          <Slider label="learning rate η" value={lr} min={0.01} max={1.2} step={0.01} onChange={setLr} format={(v) => v.toFixed(2)} />
          <div className="flex gap-2">
            <Btn onClick={() => setRunning((r) => !r)}>{running ? "⏸ Pause" : "▶ Train"}</Btn>
            <Btn variant="ghost" onClick={step}>
              +1 step
            </Btn>
            <Btn variant="ghost" onClick={reset}>
              Reset
            </Btn>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <Stat label="w" value={w.toFixed(3)} />
            <Stat label="b" value={b.toFixed(3)} />
            <Stat label="MSE" value={Number.isFinite(cur) ? cur.toFixed(4) : "∞"} />
          </div>
        </div>
        <div>
          <svg viewBox="0 0 300 120" className="w-full rounded-lg bg-slate-50 dark:bg-slate-950">
            {hist.length > 1 && (
              <polyline
                fill="none"
                stroke={PALETTE[2]}
                strokeWidth={2}
                points={hist
                  .map((v, i) => {
                    const m = Math.max(...hist);
                    return `${10 + (i / (hist.length - 1)) * 280},${110 - (Math.min(v, m) / (m || 1)) * 100}`;
                  })
                  .join(" ")}
              />
            )}
            <text x={8} y={14} fontSize={10} className="fill-slate-500">
              loss / iteration ({hist.length})
            </text>
          </svg>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Logistic regression (2D)                                            */
/* ------------------------------------------------------------------ */

const LOGI = (() => {
  const r = rng(11);
  return Array.from({ length: 60 }, (_, i) => {
    const y = i % 2;
    return { x1: (y ? 0.9 : -0.9) + gaussian(r) * 0.8, x2: (y ? 0.6 : -0.6) + gaussian(r) * 0.8, y };
  });
})();
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export function LogisticDemo() {
  const [wt, setWt] = useState({ w1: -0.5, w2: 1.2, b: 0.8 });
  const [running, setRunning] = useState(false);
  const [thr, setThr] = useState(0.5);
  const step = () =>
    setWt((p) => {
      let g1 = 0,
        g2 = 0,
        gb = 0;
      for (const d of LOGI) {
        const e = sigmoid(p.w1 * d.x1 + p.w2 * d.x2 + p.b) - d.y;
        g1 += e * d.x1;
        g2 += e * d.x2;
        gb += e;
      }
      const lr = 0.3 / LOGI.length;
      return { w1: p.w1 - lr * g1 * 10, w2: p.w2 - lr * g2 * 10, b: p.b - lr * gb * 10 };
    });
  useLoop(running, step, 20);
  const probs = LOGI.map((d) => sigmoid(wt.w1 * d.x1 + wt.w2 * d.x2 + wt.b));
  const bce = -LOGI.reduce((s, d, i) => s + (d.y ? Math.log(probs[i] + 1e-9) : Math.log(1 - probs[i] + 1e-9)), 0) / LOGI.length;
  let tp = 0,
    fp = 0,
    fn = 0,
    tn = 0;
  LOGI.forEach((d, i) => {
    const p = probs[i] >= thr ? 1 : 0;
    if (p && d.y) tp++;
    else if (p && !d.y) fp++;
    else if (!p && d.y) fn++;
    else tn++;
  });
  const prec = tp + fp ? tp / (tp + fp) : 0,
    rec = tp + fn ? tp / (tp + fn) : 0;
  const W = 360,
    H = 320;
  const dom: [number, number] = [-3, 3];
  const { sx, sy, pad } = useScale(dom, dom, W, H);
  const N = 30;
  const cells = [];
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const x1 = dom[0] + ((i + 0.5) / N) * 6,
        x2 = dom[0] + ((j + 0.5) / N) * 6;
      cells.push({ i, j, p: sigmoid(wt.w1 * x1 + wt.w2 * x2 + wt.b) });
    }
  const cw = (W - 2 * pad) / N,
    ch = (H - 2 * pad) / N;
  // logit(thr) = w·x + b → đường biên
  const z = Math.log(thr / (1 - thr));
  const bx = (x1: number) => (z - wt.b - wt.w1 * x1) / (wt.w2 || 1e-6);
  return (
    <DemoFrame
      title={<T vi="Logistic Regression & ngưỡng quyết định" en="Logistic regression & decision threshold" />}
      hint={<T vi="Huấn luyện bằng gradient descent trên Binary Cross-Entropy, sau đó kéo ngưỡng để xem đánh đổi Precision ↔ Recall." en="Train with gradient descent on binary cross-entropy, then move the threshold to see the precision ↔ recall trade-off." />}
    >
      <div className="grid gap-6 md:grid-cols-[1.1fr_1fr]">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
          {cells.map((c, k) => (
            <rect key={k} x={pad + c.i * cw} y={H - pad - (c.j + 1) * ch} width={cw + 0.5} height={ch + 0.5} fill={c.p > 0.5 ? PALETTE[1] : PALETTE[0]} fillOpacity={Math.abs(c.p - 0.5) * 0.5} />
          ))}
          <Axes width={W} height={H} domainX={dom} domainY={dom} ticksX={6} ticksY={6} />
          <line x1={sx(-3)} y1={sy(bx(-3))} x2={sx(3)} y2={sy(bx(3))} stroke="currentColor" strokeWidth={2} strokeDasharray="6 4" />
          {LOGI.map((d, i) => (
            <circle key={i} cx={sx(d.x1)} cy={sy(d.x2)} r={4.5} fill={d.y ? PALETTE[1] : PALETTE[0]} stroke="white" strokeWidth={1.2} />
          ))}
        </svg>
        <div className="space-y-3">
          <div className="flex gap-2">
            <Btn onClick={() => setRunning((r) => !r)}>{running ? "⏸ Pause" : "▶ Train"}</Btn>
            <Btn variant="ghost" onClick={() => setWt({ w1: -0.5, w2: 1.2, b: 0.8 })}>
              Reset
            </Btn>
          </div>
          <Slider label="threshold" value={thr} min={0.05} max={0.95} step={0.01} onChange={setThr} format={(v) => v.toFixed(2)} />
          <div className="grid grid-cols-3 gap-2">
            <Stat label="w₁" value={wt.w1.toFixed(2)} />
            <Stat label="w₂" value={wt.w2.toFixed(2)} />
            <Stat label="b" value={wt.b.toFixed(2)} />
          </div>
          <div className="grid grid-cols-2 gap-1 text-center font-mono text-xs">
            <div className="rounded bg-emerald-100 p-2 dark:bg-emerald-900/40">TP {tp}</div>
            <div className="rounded bg-rose-100 p-2 dark:bg-rose-900/40">FP {fp}</div>
            <div className="rounded bg-rose-100 p-2 dark:bg-rose-900/40">FN {fn}</div>
            <div className="rounded bg-emerald-100 p-2 dark:bg-emerald-900/40">TN {tn}</div>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <Stat label="BCE" value={bce.toFixed(3)} />
            <Stat label="Precision" value={prec.toFixed(2)} />
            <Stat label="Recall" value={rec.toFixed(2)} />
          </div>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* K-Means                                                             */
/* ------------------------------------------------------------------ */

export function KMeansDemo() {
  const [seed, setSeed] = useState(5);
  const [K, setK] = useState(3);
  const pts = useMemo(() => {
    const r = rng(seed);
    const cs = Array.from({ length: 4 }, () => [r() * 4 - 2, r() * 4 - 2]);
    return cs.flatMap((c) => Array.from({ length: 30 }, () => [c[0] + gaussian(r) * 0.45, c[1] + gaussian(r) * 0.45] as [number, number]));
  }, [seed]);
  const init = () => {
    const r = rng(seed * 7 + K);
    return Array.from({ length: K }, () => pts[Math.floor(r() * pts.length)]);
  };
  const [cents, setCents] = useState<[number, number][]>(init);
  const [iter, setIter] = useState(0);
  useEffect(() => {
    setCents(init());
    setIter(0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed, K]);
  const assign = pts.map((p) => {
    let best = 0,
      bd = Infinity;
    cents.forEach((c, k) => {
      const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2;
      if (d < bd) {
        bd = d;
        best = k;
      }
    });
    return best;
  });
  const inertia = pts.reduce((s, p, i) => s + (p[0] - cents[assign[i]][0]) ** 2 + (p[1] - cents[assign[i]][1]) ** 2, 0);
  const step = () => {
    setCents(
      cents.map((c, k) => {
        const mine = pts.filter((_, i) => assign[i] === k);
        if (!mine.length) return c;
        return [mine.reduce((s, p) => s + p[0], 0) / mine.length, mine.reduce((s, p) => s + p[1], 0) / mine.length];
      }),
    );
    setIter((i) => i + 1);
  };
  const W = 400,
    H = 320;
  const dom: [number, number] = [-3.5, 3.5];
  const { sx, sy } = useScale(dom, dom, W, H);
  return (
    <DemoFrame
      title={<T vi="Phân cụm K-Means từng bước" en="K-Means clustering step by step" />}
      hint={<T vi="Mỗi bước: (1) gán điểm vào tâm gần nhất, (2) dời tâm về trung bình cụm. Lặp tới khi hội tụ." en="Each step: (1) assign points to the nearest centroid, (2) move each centroid to its cluster mean. Repeat until convergence." />}
    >
      <div className="grid gap-6 md:grid-cols-[1.3fr_1fr]">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
          <Axes width={W} height={H} domainX={dom} domainY={dom} ticksX={7} ticksY={7} />
          {pts.map((p, i) => (
            <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={3.5} fill={PALETTE[assign[i]]} fillOpacity={0.7} />
          ))}
          {cents.map((c, k) => (
            <g key={k}>
              <circle cx={sx(c[0])} cy={sy(c[1])} r={10} fill={PALETTE[k]} stroke="black" strokeWidth={2} />
              <text x={sx(c[0])} y={sy(c[1]) + 4} textAnchor="middle" fontSize={11} fill="white" fontWeight={700}>
                {k + 1}
              </text>
            </g>
          ))}
        </svg>
        <div className="space-y-3">
          <Slider label="K" value={K} min={1} max={6} onChange={setK} />
          <div className="flex flex-wrap gap-2">
            <Btn onClick={step}>
              <T vi="Bước tiếp" en="Next step" />
            </Btn>
            <Btn variant="ghost" onClick={() => setSeed((s) => s + 1)}>
              <T vi="Dữ liệu mới" en="New data" />
            </Btn>
            <Btn
              variant="ghost"
              onClick={() => {
                setCents(init());
                setIter(0);
              }}
            >
              Reset
            </Btn>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="iteration" value={iter} />
            <Stat label="inertia (WCSS)" value={inertia.toFixed(2)} />
          </div>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Tiny neural network (2-H-1) trained in the browser                  */
/* ------------------------------------------------------------------ */

type Net = { W1: number[][]; b1: number[]; W2: number[]; b2: number };

function makeData(kind: "xor" | "circle") {
  const r = rng(kind === "xor" ? 21 : 22);
  return Array.from({ length: 160 }, () => {
    const x = r() * 2 - 1,
      y = r() * 2 - 1;
    const label = kind === "xor" ? (x * y > 0 ? 1 : 0) : x * x + y * y < 0.4 ? 1 : 0;
    return { x, y, label };
  });
}

function initNet(h: number, seed = 1): Net {
  const r = rng(seed);
  return {
    W1: Array.from({ length: h }, () => [gaussian(r), gaussian(r)]),
    b1: Array.from({ length: h }, () => 0),
    W2: Array.from({ length: h }, () => gaussian(r) * 0.5),
    b2: 0,
  };
}

function forward(n: Net, x: number, y: number) {
  const h = n.W1.map((w, i) => Math.tanh(w[0] * x + w[1] * y + n.b1[i]));
  const o = sigmoid(h.reduce((s, v, i) => s + v * n.W2[i], n.b2));
  return { h, o };
}

export function NeuralNetDemo() {
  const [kind, setKind] = useState<"xor" | "circle">("xor");
  const [hidden, setHidden] = useState(4);
  const [lr, setLr] = useState(0.5);
  const data = useMemo(() => makeData(kind), [kind]);
  const [net, setNet] = useState<Net>(() => initNet(4));
  const [epoch, setEpoch] = useState(0);
  const [running, setRunning] = useState(false);
  useEffect(() => {
    setNet(initNet(hidden, hidden));
    setEpoch(0);
  }, [hidden, kind]);
  const train = () => {
    setNet((n) => {
      const g: Net = { W1: n.W1.map(() => [0, 0]), b1: n.b1.map(() => 0), W2: n.W2.map(() => 0), b2: 0 };
      for (const d of data) {
        const { h, o } = forward(n, d.x, d.y);
        const dz2 = o - d.label; // dL/dz cho BCE + sigmoid
        g.b2 += dz2;
        h.forEach((hv, i) => {
          g.W2[i] += dz2 * hv;
          const dz1 = dz2 * n.W2[i] * (1 - hv * hv);
          g.W1[i][0] += dz1 * d.x;
          g.W1[i][1] += dz1 * d.y;
          g.b1[i] += dz1;
        });
      }
      const m = data.length;
      return {
        W1: n.W1.map((w, i) => [w[0] - (lr * g.W1[i][0]) / m, w[1] - (lr * g.W1[i][1]) / m]),
        b1: n.b1.map((b, i) => b - (lr * g.b1[i]) / m),
        W2: n.W2.map((w, i) => w - (lr * g.W2[i]) / m),
        b2: n.b2 - (lr * g.b2) / m,
      };
    });
    setEpoch((e) => e + 1);
  };
  useLoop(running, () => {
    for (let k = 0; k < 1; k++) train();
  }, 40);
  const acc = data.filter((d) => (forward(net, d.x, d.y).o > 0.5 ? 1 : 0) === d.label).length / data.length;
  const loss = -data.reduce((s, d) => {
    const o = forward(net, d.x, d.y).o;
    return s + (d.label ? Math.log(o + 1e-9) : Math.log(1 - o + 1e-9));
  }, 0) / data.length;
  const S = 300,
    N = 36;
  const cells = [];
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const x = -1 + ((i + 0.5) / N) * 2,
        y = -1 + ((j + 0.5) / N) * 2;
      cells.push({ i, j, o: forward(net, x, y).o });
    }
  return (
    <DemoFrame
      title={<T vi="Huấn luyện mạng nơ-ron 2 → H → 1 ngay trên trình duyệt" en="Training a 2 → H → 1 neural network in your browser" />}
      hint={<T vi="Lớp ẩn dùng tanh, đầu ra sigmoid, loss BCE, cập nhật bằng backpropagation. Một mô hình tuyến tính không thể giải XOR — mạng có lớp ẩn thì làm được." en="Hidden layer uses tanh, output sigmoid, BCE loss, updated by backpropagation. A linear model cannot solve XOR — a network with a hidden layer can." />}
    >
      <div className="grid gap-6 md:grid-cols-[300px_1fr]">
        <svg viewBox={`0 0 ${S} ${S}`} className="w-full rounded-lg">
          {cells.map((c, k) => (
            <rect key={k} x={(c.i * S) / N} y={S - ((c.j + 1) * S) / N} width={S / N + 0.5} height={S / N + 0.5} fill={c.o > 0.5 ? PALETTE[1] : PALETTE[0]} fillOpacity={0.15 + Math.abs(c.o - 0.5) * 0.7} />
          ))}
          {data.map((d, k) => (
            <circle key={k} cx={((d.x + 1) / 2) * S} cy={S - ((d.y + 1) / 2) * S} r={3.5} fill={d.label ? PALETTE[1] : PALETTE[0]} stroke="white" strokeWidth={1} />
          ))}
        </svg>
        <div className="space-y-3">
          <div className="flex flex-wrap gap-2">
            <Btn variant={kind === "xor" ? "primary" : "ghost"} onClick={() => setKind("xor")}>
              XOR
            </Btn>
            <Btn variant={kind === "circle" ? "primary" : "ghost"} onClick={() => setKind("circle")}>
              Circle
            </Btn>
          </div>
          <Slider label={<T vi="Số nơ-ron ẩn H" en="Hidden units H" />} value={hidden} min={1} max={10} onChange={setHidden} />
          <Slider label="learning rate" value={lr} min={0.05} max={3} step={0.05} onChange={setLr} format={(v) => v.toFixed(2)} />
          <div className="flex gap-2">
            <Btn onClick={() => setRunning((r) => !r)}>{running ? "⏸ Pause" : "▶ Train"}</Btn>
            <Btn
              variant="ghost"
              onClick={() => {
                setNet(initNet(hidden, Math.floor(Math.random() * 1000)));
                setEpoch(0);
              }}
            >
              Reset
            </Btn>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <Stat label="epoch" value={epoch} />
            <Stat label="loss" value={loss.toFixed(3)} />
            <Stat label="accuracy" value={`${(acc * 100).toFixed(0)}%`} tone={acc > 0.9 ? "good" : "default"} />
          </div>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* 2D convolution                                                      */
/* ------------------------------------------------------------------ */

const KERNELS: Record<string, number[][]> = {
  identity: [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ],
  "box blur": [
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
  ],
  sharpen: [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
  ],
  "sobel x": [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
  ],
  "sobel y": [
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
  ],
  edge: [
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1],
  ],
};

const IMG = (() => {
  const n = 12;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      const inSquare = i >= 2 && i <= 6 && j >= 2 && j <= 6;
      const inCircle = (i - 8) ** 2 + (j - 8) ** 2 <= 6;
      return inSquare ? 220 : inCircle ? 150 : 30;
    }),
  );
})();

export function ConvolutionDemo() {
  const [kname, setKname] = useState("sobel x");
  const [pos, setPos] = useState({ i: 3, j: 3 });
  const K = KERNELS[kname];
  const n = IMG.length,
    m = n - 2;
  const out = Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) => {
      let s = 0;
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += IMG[i + a][j + b] * K[a][b];
      return s;
    }),
  );
  const flat = out.flat();
  const omin = Math.min(...flat),
    omax = Math.max(...flat);
  const C = 22;
  const cell = (v: number) => `rgb(${v},${v},${v})`;
  const outCol = (v: number) => {
    const t = (v - omin) / (omax - omin || 1);
    return cell(Math.round(t * 255));
  };
  return (
    <DemoFrame
      title={<T vi="Phép tích chập 2D (convolution)" en="2D convolution" />}
      hint={<T vi="Rê chuột lên ảnh kết quả để xem cửa sổ 3×3 tương ứng trên ảnh đầu vào và phép nhân – cộng." en="Hover over the output to see the matching 3×3 window on the input and the multiply–add." />}
    >
      <div className="mb-4 flex flex-wrap gap-2">
        {Object.keys(KERNELS).map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => setKname(k)}
            className={`rounded-full px-3 py-1 font-mono text-xs font-semibold ${kname === k ? "bg-indigo-600 text-white" : "bg-slate-100 dark:bg-slate-800"}`}
          >
            {k}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-start gap-6">
        <svg width={n * C} height={n * C} className="max-w-full">
          {IMG.map((row, i) => row.map((v, j) => <rect key={`${i}-${j}`} x={j * C} y={i * C} width={C} height={C} fill={cell(v)} stroke="#64748b" strokeWidth={0.3} />))}
          <rect x={pos.j * C} y={pos.i * C} width={3 * C} height={3 * C} fill="none" stroke="#f59e0b" strokeWidth={3} />
        </svg>
        <div className="font-mono text-xs">
          <div className="mb-1 text-slate-500">kernel</div>
          <table>
            <tbody>
              {K.map((r, a) => (
                <tr key={a}>
                  {r.map((v, b) => (
                    <td key={b} className="h-9 w-11 border border-slate-300 text-center dark:border-slate-700">
                      {Number(v.toFixed(2))}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-3 text-slate-500">
            out[{pos.i},{pos.j}] = Σ in ⊙ K = <b className="text-slate-900 dark:text-white">{out[pos.i][pos.j].toFixed(1)}</b>
          </div>
        </div>
        <svg width={m * C} height={m * C} className="max-w-full" onMouseLeave={() => undefined}>
          {out.map((row, i) =>
            row.map((v, j) => (
              <rect
                key={`${i}-${j}`}
                x={j * C}
                y={i * C}
                width={C}
                height={C}
                fill={outCol(v)}
                stroke={pos.i === i && pos.j === j ? "#f59e0b" : "#64748b"}
                strokeWidth={pos.i === i && pos.j === j ? 3 : 0.3}
                onMouseEnter={() => setPos({ i, j })}
                onClick={() => setPos({ i, j })}
              />
            )),
          )}
        </svg>
      </div>
      <p className="mt-3 text-xs text-slate-500">
        <T vi={`Ảnh vào ${n}×${n}, kernel 3×3, stride 1, không padding → ảnh ra ${m}×${m}.`} en={`Input ${n}×${n}, 3×3 kernel, stride 1, no padding → output ${m}×${m}.`} />
      </p>
    </DemoFrame>
  );
}
