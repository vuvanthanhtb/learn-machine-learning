/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import T from "../T";
import { Axes, Btn, DemoFrame, PALETTE, Slider, Stat, gaussian, inputCls, rng, useScale } from "./ui";

/* ------------------------------------------------------------------ */
/* Tiện ích toán học                                                   */
/* ------------------------------------------------------------------ */

function erf(x: number) {
  // Abramowitz & Stegun 7.1.26
  const s = Math.sign(x);
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const phi = (z: number) => Math.exp((-z * z) / 2) / Math.sqrt(2 * Math.PI);
const Phi = (z: number) => 0.5 * (1 + erf(z / Math.SQRT2));
function PhiInv(p: number) {
  let lo = -10,
    hi = 10;
  for (let i = 0; i < 80; i++) {
    const m = (lo + hi) / 2;
    if (Phi(m) < p) lo = m;
    else hi = m;
  }
  return (lo + hi) / 2;
}

/** Giải hệ Ax = b bằng khử Gauss (A vuông). */
function solve(A: number[][], b: number[]) {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / (r[i] || 1e-12));
}

/** Hồi quy tuyến tính (có ridge λ) trên ma trận đặc trưng X (đã gồm cột 1). */
function ridgeFit(X: number[][], y: number[], lambda = 0) {
  const d = X[0].length;
  const A = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[i] * r[j], 0) + (i === j && i > 0 ? lambda : 0)));
  const b = Array.from({ length: d }, (_, i) => X.reduce((s, r, k) => s + r[i] * y[k], 0));
  return solve(A, b);
}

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
/* Kiểm định giả thuyết: Z-test                                        */
/* ------------------------------------------------------------------ */

type Tail = "two" | "left" | "right";

const PRESETS: { vi: string; en: string; mu0: number; xbar: number; sigma: number; n: number; alpha: number; tail: Tail }[] = [
  { vi: "Gói sản phẩm 453g", en: "453 g packages", mu0: 453, xbar: 448, sigma: 36, n: 81, alpha: 0.05, tail: "left" },
  { vi: "Bảo hiểm 8500$", en: "Insurance $8500", mu0: 8500, xbar: 8900, sigma: 2600, n: 25, alpha: 0.05, tail: "two" },
  { vi: "Máy đóng gói 100g", en: "Machine 100 g", mu0: 100, xbar: 100.4, sigma: 2, n: 100, alpha: 0.05, tail: "right" },
  { vi: "Bóng đèn 1600 giờ", en: "Bulbs 1600 h", mu0: 1600, xbar: 1580, sigma: 90, n: 100, alpha: 0.05, tail: "two" },
];

export function ZTestDemo() {
  const [p, setP] = useState(PRESETS[0]);
  const set = (k: keyof typeof p, v: number | Tail) => setP((o) => ({ ...o, [k]: v }));
  const z = (p.xbar - p.mu0) / (p.sigma / Math.sqrt(p.n));
  const crit = p.tail === "two" ? PhiInv(1 - p.alpha / 2) : PhiInv(1 - p.alpha);
  const pval = p.tail === "two" ? 2 * (1 - Phi(Math.abs(z))) : p.tail === "left" ? Phi(z) : 1 - Phi(z);
  const reject = p.tail === "two" ? Math.abs(z) > crit : p.tail === "left" ? z < -crit : z > crit;
  const W = 640,
    H = 240;
  const dx: [number, number] = [-4.5, 4.5],
    dy: [number, number] = [0, 0.45];
  const { sx, sy, pad } = useScale(dx, dy, W, H, 28);
  const curve = (a: number, b: number) => {
    const pts: string[] = [];
    const N = 80;
    for (let i = 0; i <= N; i++) {
      const x = a + ((b - a) * i) / N;
      pts.push(`${sx(x)},${sy(phi(x))}`);
    }
    return pts;
  };
  const area = (a: number, b: number) => `M${sx(a)},${sy(0)} L${curve(a, b).join(" L")} L${sx(b)},${sy(0)} Z`;
  const zc = Math.max(dx[0], Math.min(dx[1], z));
  const tails: [number, number][] =
    p.tail === "two" ? [[dx[0], -crit], [crit, dx[1]]] : p.tail === "left" ? [[dx[0], -crit]] : [[crit, dx[1]]];
  return (
    <DemoFrame
      title={<T vi="Kiểm định Z cho giá trị trung bình" en="Z-test for a mean" />}
      hint={
        <T
          vi="Z = (x̄ − μ₀) / (σ/√n). Nếu Z rơi vào miền bác bỏ (vùng tô đỏ) thì bác bỏ H₀. Các bài mẫu lấy từ phần bài tập trong slide."
          en="Z = (x̄ − μ₀) / (σ/√n). If Z falls in the rejection region (red) we reject H₀. Presets come from the slide exercises."
        />
      }
    >
      <div className="mb-4 flex flex-wrap gap-2">
        {PRESETS.map((x) => (
          <Btn key={x.en} variant={x === p ? "primary" : "ghost"} onClick={() => setP(x)}>
            <T vi={x.vi} en={x.en} />
          </Btn>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        <Axes width={W} height={H} domainX={dx} domainY={dy} ticksX={9} ticksY={3} pad={28} />
        {tails.map(([a, b]) => (
          <path key={a} d={area(a, b)} fill={PALETTE[1]} fillOpacity={0.3} />
        ))}
        <polyline points={curve(dx[0], dx[1]).join(" ")} fill="none" stroke={PALETTE[0]} strokeWidth={2.5} />
        <line x1={sx(zc)} x2={sx(zc)} y1={pad} y2={H - pad} stroke={reject ? PALETTE[1] : PALETTE[2]} strokeWidth={2.5} />
        <text x={sx(zc)} y={pad - 6} textAnchor="middle" fontSize={12} className="fill-slate-700 font-mono dark:fill-slate-200">
          Z = {z.toFixed(2)}
        </text>
      </svg>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            {(
              [
                ["mu0", "μ₀ (H₀)"],
                ["xbar", "x̄"],
                ["sigma", "σ"],
                ["n", "n"],
              ] as const
            ).map(([k, lab]) => (
              <label key={k} className="text-xs font-medium text-slate-600 dark:text-slate-400">
                {lab}
                <input type="number" className={inputCls} value={p[k]} onChange={(e) => set(k, Number(e.target.value) || 0)} />
              </label>
            ))}
          </div>
          <Slider label="α" value={p.alpha} min={0.001} max={0.2} step={0.001} onChange={(v) => set("alpha", v)} format={(v) => v.toFixed(3)} />
          <div className="flex flex-wrap gap-2">
            {(
              [
                ["two", "H₁: μ ≠ μ₀", "H₁: μ ≠ μ₀"],
                ["left", "H₁: μ < μ₀", "H₁: μ < μ₀"],
                ["right", "H₁: μ > μ₀", "H₁: μ > μ₀"],
              ] as const
            ).map(([k, a]) => (
              <Btn key={k} variant={p.tail === k ? "primary" : "ghost"} onClick={() => set("tail", k)}>
                {a}
              </Btn>
            ))}
          </div>
        </div>
        <div className="grid grid-cols-2 content-start gap-3">
          <Stat label={<T vi="Thống kê Z" en="Z statistic" />} value={z.toFixed(3)} />
          <Stat label={<T vi="Giá trị tới hạn" en="Critical value" />} value={(p.tail === "left" ? "−" : p.tail === "two" ? "±" : "") + crit.toFixed(3)} />
          <Stat label="p-value" value={pval < 1e-4 ? pval.toExponential(2) : pval.toFixed(4)} />
          <Stat
            label={<T vi="Kết luận" en="Decision" />}
            tone={reject ? "bad" : "good"}
            value={reject ? <T vi="Bác bỏ H₀" en="Reject H₀" /> : <T vi="Chưa đủ cơ sở bác bỏ H₀" en="Fail to reject H₀" />}
          />
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* PCA 2D                                                              */
/* ------------------------------------------------------------------ */

export function PcaDemo() {
  const [angle, setAngle] = useState(30);
  const [spread, setSpread] = useState(0.25);
  const [project, setProject] = useState(false);
  const pts = useMemo(() => {
    const r = rng(11);
    const a = (angle * Math.PI) / 180;
    return Array.from({ length: 80 }, () => {
      const u = gaussian(r) * 1.4,
        v = gaussian(r) * 1.4 * spread;
      return [u * Math.cos(a) - v * Math.sin(a) + 0.3, u * Math.sin(a) + v * Math.cos(a) - 0.2] as [number, number];
    });
  }, [angle, spread]);
  const n = pts.length;
  const mx = pts.reduce((s, p) => s + p[0], 0) / n,
    my = pts.reduce((s, p) => s + p[1], 0) / n;
  let sxx = 0,
    syy = 0,
    sxy = 0;
  for (const [x, y] of pts) {
    sxx += (x - mx) ** 2;
    syy += (y - my) ** 2;
    sxy += (x - mx) * (y - my);
  }
  sxx /= n - 1;
  syy /= n - 1;
  sxy /= n - 1;
  // trị riêng của ma trận đối xứng 2x2
  const tr = sxx + syy,
    det = sxx * syy - sxy * sxy;
  const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const l1 = tr / 2 + disc,
    l2 = tr / 2 - disc;
  let v1: [number, number] = Math.abs(sxy) > 1e-9 ? [l1 - syy, sxy] : sxx >= syy ? [1, 0] : [0, 1];
  const nv = Math.hypot(...v1);
  v1 = [v1[0] / nv, v1[1] / nv];
  const v2: [number, number] = [-v1[1], v1[0]];
  const W = 420,
    H = 420;
  const d: [number, number] = [-4.5, 4.5];
  const { sx, sy } = useScale(d, d, W, H, 28);
  const proj = (p: [number, number]): [number, number] => {
    const t = (p[0] - mx) * v1[0] + (p[1] - my) * v1[1];
    return [mx + t * v1[0], my + t * v1[1]];
  };
  const arrow = (v: [number, number], l: number, c: string, label: string) => {
    const k = 2 * Math.sqrt(l);
    return (
      <g>
        <line x1={sx(mx)} y1={sy(my)} x2={sx(mx + v[0] * k)} y2={sy(my + v[1] * k)} stroke={c} strokeWidth={3} markerEnd="url(#pca-arrow)" />
        <text x={sx(mx + v[0] * k * 1.12)} y={sy(my + v[1] * k * 1.12)} fontSize={12} fontWeight={700} fill={c} textAnchor="middle">
          {label}
        </text>
      </g>
    );
  };
  return (
    <DemoFrame
      title={<T vi="PCA: tìm hướng có phương sai lớn nhất" en="PCA: finding the direction of maximum variance" />}
      hint={
        <T
          vi="Mũi tên là các vector riêng của ma trận hiệp phương sai, dài theo √λ. Bật “Chiếu lên PC1” để giảm từ 2 chiều xuống 1 chiều."
          en="Arrows are eigenvectors of the covariance matrix, scaled by √λ. Toggle “Project onto PC1” to go from 2D to 1D."
        />
      }
    >
      <div className="grid gap-4 md:grid-cols-[1fr_16rem]">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-md">
          <defs>
            <marker id="pca-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M0,0 L10,5 L0,10 z" fill="currentColor" />
            </marker>
          </defs>
          <Axes width={W} height={H} domainX={d} domainY={d} ticksX={6} ticksY={6} pad={28} />
          <line x1={sx(mx - v1[0] * 6)} y1={sy(my - v1[1] * 6)} x2={sx(mx + v1[0] * 6)} y2={sy(my + v1[1] * 6)} stroke={PALETTE[1]} strokeDasharray="4 4" strokeOpacity={0.6} />
          {pts.map((p, i) => {
            const q = proj(p);
            return (
              <g key={i}>
                {project && <line x1={sx(p[0])} y1={sy(p[1])} x2={sx(q[0])} y2={sy(q[1])} stroke="#94a3b8" strokeWidth={0.8} />}
                <circle cx={sx(project ? q[0] : p[0])} cy={sy(project ? q[1] : p[1])} r={3.5} fill={PALETTE[0]} fillOpacity={0.75} />
              </g>
            );
          })}
          <g className="text-rose-500">{arrow(v1, l1, PALETTE[1], "PC1")}</g>
          <g className="text-emerald-500">{arrow(v2, l2, PALETTE[2], "PC2")}</g>
        </svg>
        <div className="space-y-3">
          <Slider label={<T vi="Góc của dữ liệu" en="Data angle" />} value={angle} min={-90} max={90} onChange={setAngle} format={(v) => `${v}°`} />
          <Slider label={<T vi="Độ dày (phương sai trục phụ)" en="Thickness (minor variance)" />} value={spread} min={0.05} max={1} step={0.05} onChange={setSpread} format={(v) => v.toFixed(2)} />
          <Btn variant={project ? "primary" : "ghost"} onClick={() => setProject((x) => !x)}>
            <T vi="Chiếu lên PC1" en="Project onto PC1" />
          </Btn>
          <div className="rounded-xl bg-slate-50 p-3 font-mono text-xs dark:bg-slate-950">
            <div className="mb-1 text-slate-500">Cov =</div>
            [[{sxx.toFixed(2)}, {sxy.toFixed(2)}],
            <br />
            &nbsp;[{sxy.toFixed(2)}, {syy.toFixed(2)}]]
          </div>
          <Stat label="λ₁ / λ₂" value={`${l1.toFixed(2)} / ${l2.toFixed(2)}`} />
          <Stat label={<T vi="Phương sai giữ lại (PC1)" en="Explained variance (PC1)" />} value={`${((100 * l1) / (l1 + l2)).toFixed(1)}%`} tone="good" />
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Bias – Variance: hồi quy đa thức                                    */
/* ------------------------------------------------------------------ */

const BV = (() => {
  const r = rng(8);
  const f = (x: number) => Math.sin(2.6 * x) + 0.3 * x;
  const mk = (k: number) =>
    Array.from({ length: k }, () => {
      const x = r() * 2 - 1;
      return [x, f(x) + gaussian(r) * 0.25] as [number, number];
    });
  return { f, train: mk(20), test: mk(40) };
})();

export function BiasVarianceDemo() {
  const [deg, setDeg] = useState(3);
  const [logLam, setLogLam] = useState(-8);
  const lam = logLam <= -8 ? 0 : 10 ** logLam;
  const feats = (x: number) => Array.from({ length: deg + 1 }, (_, i) => x ** i);
  const w = useMemo(() => ridgeFit(BV.train.map(([x]) => feats(x)), BV.train.map(([, y]) => y), lam), [deg, lam]); // eslint-disable-line react-hooks/exhaustive-deps
  const pred = (x: number) => feats(x).reduce((s, v, i) => s + v * w[i], 0);
  const mse = (d: [number, number][]) => d.reduce((s, [x, y]) => s + (pred(x) - y) ** 2, 0) / d.length;
  const trainE = mse(BV.train),
    testE = mse(BV.test);
  const curve = useMemo(() => {
    const out: { d: number; tr: number; te: number }[] = [];
    for (let k = 1; k <= 15; k++) {
      const fe = (x: number) => Array.from({ length: k + 1 }, (_, i) => x ** i);
      const ww = ridgeFit(BV.train.map(([x]) => fe(x)), BV.train.map(([, y]) => y), lam);
      const pr = (x: number) => fe(x).reduce((s, v, i) => s + v * ww[i], 0);
      const m = (d: [number, number][]) => d.reduce((s, [x, y]) => s + (pr(x) - y) ** 2, 0) / d.length;
      out.push({ d: k, tr: m(BV.train), te: m(BV.test) });
    }
    return out;
  }, [lam]);
  const W = 400,
    H = 280;
  const dx: [number, number] = [-1.05, 1.05],
    dy: [number, number] = [-2, 2];
  const s = useScale(dx, dy, W, H, 28);
  const line = Array.from({ length: 121 }, (_, i) => {
    const x = dx[0] + ((dx[1] - dx[0]) * i) / 120;
    return `${s.sx(x)},${s.sy(Math.max(-3, Math.min(3, pred(x))))}`;
  }).join(" ");
  const truth = Array.from({ length: 121 }, (_, i) => {
    const x = dx[0] + ((dx[1] - dx[0]) * i) / 120;
    return `${s.sx(x)},${s.sy(BV.f(x))}`;
  }).join(" ");
  const ymax = 0.6;
  const s2 = useScale([1, 15], [0, ymax], W, H, 28);
  const poly = (k: "tr" | "te") => curve.map((c) => `${s2.sx(c.d)},${s2.sy(Math.min(ymax, c[k]))}`).join(" ");
  const status = trainE > 0.1 ? "under" : testE > 0.15 && testE > 2 * trainE ? "over" : "ok";
  return (
    <DemoFrame
      title={<T vi="Underfitting – Overfitting với hồi quy đa thức" en="Underfitting vs overfitting with polynomial regression" />}
      hint={
        <T
          vi="20 điểm train (xanh), 40 điểm test (cam). Tăng bậc đa thức để thấy bias giảm nhưng variance tăng; tăng λ (Ridge/L2) để kéo mô hình bậc cao về lại."
          en="20 training points (blue), 40 test points (orange). Raise the degree: bias falls but variance grows; increase λ (Ridge/L2) to tame a high-degree model."
        />
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            <Axes width={W} height={H} domainX={dx} domainY={dy} pad={28} />
            <clipPath id="bv-clip">
              <rect x={28} y={28} width={W - 56} height={H - 56} />
            </clipPath>
            <polyline points={truth} fill="none" stroke="#94a3b8" strokeDasharray="5 4" strokeWidth={1.5} />
            {BV.test.map(([x, y], i) => (
              <circle key={`t${i}`} cx={s.sx(x)} cy={s.sy(y)} r={3} fill={PALETTE[3]} fillOpacity={0.6} />
            ))}
            {BV.train.map(([x, y], i) => (
              <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={4} fill={PALETTE[0]} />
            ))}
            <polyline clipPath="url(#bv-clip)" points={line} fill="none" stroke={PALETTE[1]} strokeWidth={2.5} />
          </svg>
        </div>
        <div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            <Axes width={W} height={H} domainX={[1, 15]} domainY={[0, ymax]} ticksX={7} ticksY={4} pad={28} />
            <polyline points={poly("tr")} fill="none" stroke={PALETTE[0]} strokeWidth={2} />
            <polyline points={poly("te")} fill="none" stroke={PALETTE[3]} strokeWidth={2} />
            <line x1={s2.sx(deg)} x2={s2.sx(deg)} y1={28} y2={H - 28} stroke={PALETTE[1]} strokeDasharray="3 3" />
          </svg>
          <p className="text-center text-xs text-slate-500">
            <T vi="MSE theo bậc đa thức — xanh: train, cam: test" en="MSE vs degree — blue: train, orange: test" />
          </p>
        </div>
      </div>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="space-y-3">
          <Slider label={<T vi="Bậc đa thức" en="Polynomial degree" />} value={deg} min={1} max={15} onChange={setDeg} />
          <Slider label="Ridge λ" value={logLam} min={-8} max={1} step={0.5} onChange={setLogLam} format={() => (lam === 0 ? "0" : lam.toExponential(0))} />
        </div>
        <div className="grid grid-cols-3 content-start gap-3">
          <Stat label="Train MSE" value={trainE.toFixed(3)} />
          <Stat label="Test MSE" value={testE.toFixed(3)} tone={status === "ok" ? "good" : "bad"} />
          <Stat
            label={<T vi="Chẩn đoán" en="Diagnosis" />}
            tone={status === "ok" ? "good" : "bad"}
            value={status === "under" ? "Underfit" : status === "over" ? "Overfit" : <T vi="Vừa đủ" en="Good fit" />}
          />
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* So sánh optimizer: SGD, Momentum, RMSProp, Adam                     */
/* ------------------------------------------------------------------ */

// Mặt loss dạng "khe hẹp" (ravine): f(x, y) = 0.5·(x²/a + b·y²), xoay 30°
const ROT = Math.PI / 6;
function lossXY(x: number, y: number) {
  const u = x * Math.cos(ROT) + y * Math.sin(ROT);
  const v = -x * Math.sin(ROT) + y * Math.cos(ROT);
  return 0.5 * (u * u * 0.15 + v * v * 4) + 0.15 * Math.sin(1.5 * u);
}
function gradXY(x: number, y: number): [number, number] {
  const u = x * Math.cos(ROT) + y * Math.sin(ROT);
  const v = -x * Math.sin(ROT) + y * Math.cos(ROT);
  const du = u * 0.15 + 0.225 * Math.cos(1.5 * u);
  const dv = v * 4;
  return [du * Math.cos(ROT) - dv * Math.sin(ROT), du * Math.sin(ROT) + dv * Math.cos(ROT)];
}

type OptState = { x: number; y: number; m: [number, number]; v: [number, number]; t: number; path: [number, number][] };
const OPTS = ["SGD", "Momentum", "RMSProp", "Adam"] as const;
const START: [number, number] = [-3.6, 1.6];
const init = (): OptState => ({ x: START[0], y: START[1], m: [0, 0], v: [0, 0], t: 0, path: [START] });

export function OptimizerDemo() {
  const [lr, setLr] = useState(0.3);
  const [beta, setBeta] = useState(0.9);
  const [running, setRunning] = useState(false);
  const [st, setSt] = useState<OptState[]>(() => OPTS.map(init));
  const [on, setOn] = useState<boolean[]>([true, true, true, true]);
  const step = () => {
    setSt((all) =>
      all.map((s, k) => {
        if (s.t >= 300) return s;
        const g = gradXY(s.x, s.y);
        const m: [number, number] = [...s.m];
        const v: [number, number] = [...s.v];
        const t = s.t + 1;
        const d: [number, number] = [0, 0];
        for (const i of [0, 1]) {
          if (OPTS[k] === "SGD") d[i] = lr * g[i];
          else if (OPTS[k] === "Momentum") {
            m[i] = beta * m[i] + lr * g[i];
            d[i] = m[i];
          } else if (OPTS[k] === "RMSProp") {
            v[i] = 0.9 * v[i] + 0.1 * g[i] * g[i];
            d[i] = (lr * 0.5 * g[i]) / (Math.sqrt(v[i]) + 1e-8);
          } else {
            m[i] = beta * m[i] + (1 - beta) * g[i];
            v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
            const mh = m[i] / (1 - beta ** t),
              vh = v[i] / (1 - 0.999 ** t);
            d[i] = (lr * 0.5 * mh) / (Math.sqrt(vh) + 1e-8);
          }
        }
        let x = s.x - d[0],
          y = s.y - d[1];
        if (!Number.isFinite(x) || !Number.isFinite(y)) return s;
        x = Math.max(-6, Math.min(6, x));
        y = Math.max(-6, Math.min(6, y));
        return { x, y, m, v, t, path: [...s.path, [x, y] as [number, number]] };
      }),
    );
  };
  useLoop(running, step, 30);
  const reset = () => {
    setSt(OPTS.map(init));
    setRunning(false);
  };
  const W = 600,
    H = 340;
  const dx: [number, number] = [-4.5, 4.5],
    dy: [number, number] = [-2.6, 2.6];
  const { sx, sy, pad } = useScale(dx, dy, W, H, 24);
  const grid = useMemo(() => {
    const out: { i: number; j: number; v: number }[] = [];
    for (let i = 0; i < 45; i++)
      for (let j = 0; j < 26; j++) {
        const x = dx[0] + ((i + 0.5) / 45) * (dx[1] - dx[0]);
        const y = dy[0] + ((j + 0.5) / 26) * (dy[1] - dy[0]);
        out.push({ i, j, v: Math.log(1.2 + lossXY(x, y)) });
      }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const vmin = Math.min(...grid.map((g) => g.v)),
    vmax = Math.max(...grid.map((g) => g.v));
  const cw = (W - 2 * pad) / 45,
    ch = (H - 2 * pad) / 26;
  return (
    <DemoFrame
      title={<T vi="So sánh optimizer trên mặt loss có khe hẹp" en="Optimizers on a ravine-shaped loss surface" />}
      hint={
        <T
          vi="SGD dao động qua lại hai vách khe; Momentum tích lũy vận tốc; RMSProp/Adam chuẩn hóa bước theo từng chiều. Tăng learning rate để thấy SGD mất ổn định."
          en="SGD zig-zags across the ravine; Momentum builds velocity; RMSProp/Adam normalise the step per dimension. Raise the learning rate to make SGD unstable."
        />
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {grid.map((g, k) => {
          const t = (g.v - vmin) / (vmax - vmin);
          return <rect key={k} x={pad + g.i * cw} y={H - pad - (g.j + 1) * ch} width={cw + 0.5} height={ch + 0.5} fill={`hsl(${230 - t * 190} 75% ${60 - t * 8}%)`} fillOpacity={0.45} />;
        })}
        <Axes width={W} height={H} domainX={dx} domainY={dy} ticksX={9} ticksY={4} pad={24} />
        {st.map((s, k) =>
          on[k] ? (
            <g key={k}>
              <polyline points={s.path.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")} fill="none" stroke={PALETTE[k]} strokeWidth={2} />
              <circle cx={sx(s.x)} cy={sy(s.y)} r={5} fill={PALETTE[k]} stroke="white" strokeWidth={1.5} />
            </g>
          ) : null,
        )}
        <circle cx={sx(START[0])} cy={sy(START[1])} r={4} fill="black" />
      </svg>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="space-y-3">
          <Slider label="learning rate η" value={lr} min={0.01} max={0.5} step={0.01} onChange={setLr} format={(v) => v.toFixed(2)} />
          <Slider label="β (momentum / Adam β₁)" value={beta} min={0} max={0.99} step={0.01} onChange={setBeta} format={(v) => v.toFixed(2)} />
          <div className="flex gap-2">
            <Btn onClick={() => setRunning((r) => !r)}>{running ? "⏸ Pause" : "▶ Run"}</Btn>
            <Btn variant="ghost" onClick={step}>
              +1 step
            </Btn>
            <Btn variant="ghost" onClick={reset}>
              Reset
            </Btn>
          </div>
        </div>
        <div className="grid grid-cols-2 content-start gap-2">
          {st.map((s, k) => (
            <button
              key={k}
              type="button"
              onClick={() => setOn((o) => o.map((b, i) => (i === k ? !b : b)))}
              className={`rounded-xl border px-3 py-2 text-left transition ${on[k] ? "border-slate-300 dark:border-slate-700" : "border-dashed border-slate-200 opacity-40 dark:border-slate-800"}`}
            >
              <div className="flex items-center gap-2 text-xs font-bold" style={{ color: PALETTE[k] }}>
                <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: PALETTE[k] }} />
                {OPTS[k]}
              </div>
              <div className="font-mono text-xs text-slate-600 dark:text-slate-300">
                loss = {lossXY(s.x, s.y).toFixed(3)} · t = {s.t}
              </div>
            </button>
          ))}
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Dự báo chuỗi thời gian (CO2)                                        */
/* ------------------------------------------------------------------ */

// Nồng độ CO2 trung bình tháng 1994–2001, tính từ co2.csv trong tài liệu
const CO2 = [
  358.3, 358.9, 359.9, 361.2, 361.6, 360.9, 359.5, 357.4, 355.9, 356.0, 357.6, 359.1, 360.0, 360.9, 361.6, 363.4, 363.7, 363.2, 361.8, 359.4,
  358.0, 357.9, 359.5, 360.7, 362.0, 363.2, 364.1, 364.7, 365.3, 364.9, 363.5, 361.3, 359.4, 359.6, 360.7, 362.4, 363.1, 363.9, 364.6, 366.3,
  366.7, 365.5, 364.4, 362.5, 360.1, 360.8, 362.4, 364.2, 365.3, 366.2, 367.4, 368.5, 369.1, 368.8, 367.6, 365.7, 363.9, 364.3, 365.6, 366.9,
  368.1, 368.9, 369.6, 371.0, 370.8, 370.2, 369.0, 366.7, 364.7, 365.1, 366.6, 367.9, 369.0, 369.4, 370.4, 371.5, 371.6, 371.6, 369.9, 367.9,
  366.5, 366.7, 368.1, 369.4, 370.2, 371.3, 372.1, 372.8, 373.8, 373.1, 371.3, 369.4, 367.9, 368.1, 369.4, 371.0,
];

export function TimeSeriesDemo() {
  const [win, setWin] = useState(5);
  const [mode, setMode] = useState<"one" | "recursive">("one");
  const split = Math.floor(CO2.length * 0.8);
  const { pred, mae, w } = useMemo(() => {
    // Tạo mẫu: [y_{t-win}, ..., y_{t-1}] -> y_t (giống create_ts_data trong script)
    const X: number[][] = [],
      Y: number[] = [];
    for (let t = win; t < split; t++) {
      X.push([1, ...CO2.slice(t - win, t).map((v) => v - 360)]);
      Y.push(CO2[t] - 360);
    }
    const w = ridgeFit(X, Y, 1e-6);
    const f = (hist: number[]) => w[0] + hist.reduce((s, v, i) => s + v * w[i + 1], 0);
    const pred: number[] = [];
    let buf = CO2.slice(split - win, split).map((v) => v - 360);
    for (let t = split; t < CO2.length; t++) {
      const hist = mode === "one" ? CO2.slice(t - win, t).map((v) => v - 360) : buf;
      const p = f(hist);
      pred.push(p + 360);
      buf = [...buf.slice(1), p];
    }
    const mae = pred.reduce((s, p, i) => s + Math.abs(p - CO2[split + i]), 0) / pred.length;
    return { pred, mae, w };
  }, [win, mode, split]);
  const W = 640,
    H = 260;
  const dx: [number, number] = [0, CO2.length - 1],
    dy: [number, number] = [354, 376];
  const { sx, sy, pad } = useScale(dx, dy, W, H, 32);
  const pl = (arr: number[], off = 0) => arr.map((v, i) => `${sx(i + off)},${sy(v)}`).join(" ");
  return (
    <DemoFrame
      title={<T vi="Dự báo nồng độ CO₂ bằng cửa sổ trượt + Linear Regression" en="Forecasting CO₂ with a sliding window + linear regression" />}
      hint={
        <T
          vi="Mỗi mẫu gồm `window` tháng trước làm đặc trưng, tháng kế tiếp làm nhãn. 80% đầu để train, 20% cuối để test (không xáo trộn!). Chế độ đệ quy dùng chính dự báo làm đầu vào cho bước sau."
          en="Each sample uses the previous `window` months as features and the next month as the label. First 80% train, last 20% test (no shuffling!). Recursive mode feeds its own predictions back as inputs."
        />
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        <Axes width={W} height={H} domainX={dx} domainY={dy} ticksX={8} ticksY={4} pad={32} />
        <rect x={sx(split)} y={pad} width={sx(CO2.length - 1) - sx(split)} height={H - 2 * pad} fill={PALETTE[4]} fillOpacity={0.08} />
        <polyline points={pl(CO2.slice(0, split + 1))} fill="none" stroke={PALETTE[0]} strokeWidth={2} />
        <polyline points={pl(CO2.slice(split), split)} fill="none" stroke="#94a3b8" strokeWidth={2} />
        <polyline points={pl(pred, split)} fill="none" stroke={PALETTE[1]} strokeWidth={2.5} strokeDasharray={mode === "recursive" ? "6 3" : undefined} />
        <text x={sx(split) + 6} y={pad + 14} fontSize={11} className="fill-slate-500">
          test
        </text>
      </svg>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="space-y-3">
          <Slider label="window size" value={win} min={1} max={24} onChange={setWin} />
          <div className="flex gap-2">
            <Btn variant={mode === "one" ? "primary" : "ghost"} onClick={() => setMode("one")}>
              <T vi="Dự báo 1 bước" en="One-step ahead" />
            </Btn>
            <Btn variant={mode === "recursive" ? "primary" : "ghost"} onClick={() => setMode("recursive")}>
              <T vi="Đệ quy nhiều bước" en="Recursive multi-step" />
            </Btn>
          </div>
        </div>
        <div className="grid grid-cols-2 content-start gap-3">
          <Stat label="MAE (test)" value={`${mae.toFixed(3)} ppm`} tone={mae < 1 ? "good" : "bad"} />
          <Stat label={<T vi="Số trọng số" en="Weights" />} value={w.length} />
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Bag of Words & TF-IDF                                               */
/* ------------------------------------------------------------------ */

const STOP = new Set("a an the is are am was were be this that it i you he she we they will to of and or in on at for with not no do does did have has had should can my your".split(" "));
const DEFAULT_DOCS = ["This is a good job. I will not ignore it", "This is not a good job. I will ignore it", "This is a good job. I will take it"];

export function TfidfDemo() {
  const [docs, setDocs] = useState(DEFAULT_DOCS);
  const [bigram, setBigram] = useState(false);
  const [mode, setMode] = useState<"bow" | "tfidf">("bow");
  const tok = (s: string) =>
    s
      .toLowerCase()
      .replace(/[.,!;?()%@"']/g, " ")
      .split(/\s+/)
      .filter((w) => w && (!STOP.has(w) || w === "not"));
  const toks = docs.map((d) => {
    const t = tok(d);
    return bigram ? [...t, ...t.slice(1).map((w, i) => `${t[i]} ${w}`)] : t;
  });
  const vocab = Array.from(new Set(toks.flat()));
  const N = docs.length;
  const df = vocab.map((w) => toks.filter((t) => t.includes(w)).length);
  // sklearn: idf = ln((1+N)/(1+df)) + 1, sau đó chuẩn hóa L2 từng dòng
  const idf = df.map((d) => Math.log((1 + N) / (1 + d)) + 1);
  const rows = toks.map((t) => {
    const c = vocab.map((w) => t.filter((x) => x === w).length);
    if (mode === "bow") return c;
    const v = c.map((x, j) => x * idf[j]);
    const nrm = Math.hypot(...v) || 1;
    return v.map((x) => x / nrm);
  });
  const max = Math.max(...rows.flat(), 1e-9);
  return (
    <DemoFrame
      title={<T vi="Bag of Words & TF-IDF" en="Bag of words & TF-IDF" />}
      hint={
        <T
          vi="Lowercase → bỏ dấu câu → tách từ → bỏ stopword (giữ “not”) → đếm. D1 và D2 nghĩa trái ngược nhưng có cùng vector BoW vì BoW bỏ qua thứ tự từ — bật bigram (ngram_range=(1, 2)) để phân biệt. TF-IDF giảm trọng số các từ xuất hiện ở mọi văn bản (như “good”, “job”)."
          en="Lowercase → strip punctuation → tokenize → drop stopwords (keep “not”) → count. D1 and D2 mean opposite things yet share one BoW vector because BoW ignores word order — turn on bigrams (ngram_range=(1, 2)) to tell them apart. TF-IDF down-weights words found in every document (like “good”, “job”)."
        />
      }
    >
      <div className="space-y-2">
        {docs.map((d, i) => (
          <div key={i} className="flex items-center gap-2">
            <span className="w-8 font-mono text-xs text-slate-400">D{i + 1}</span>
            <input className={inputCls} value={d} onChange={(e) => setDocs((o) => o.map((x, k) => (k === i ? e.target.value : x)))} />
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <Btn variant={mode === "bow" ? "primary" : "ghost"} onClick={() => setMode("bow")}>
          CountVectorizer
        </Btn>
        <Btn variant={mode === "tfidf" ? "primary" : "ghost"} onClick={() => setMode("tfidf")}>
          TfidfVectorizer
        </Btn>
        <Btn variant={bigram ? "primary" : "ghost"} onClick={() => setBigram((x) => !x)}>
          ngram_range = {bigram ? "(1, 2)" : "(1, 1)"}
        </Btn>
        <Btn variant="ghost" onClick={() => setDocs(DEFAULT_DOCS)}>
          Reset
        </Btn>
      </div>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-center font-mono text-xs">
          <thead>
            <tr>
              <th />
              {vocab.map((w) => (
                <th key={w} className="px-2 py-1 font-semibold text-slate-600 dark:text-slate-300">
                  {w}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="pr-2 text-slate-400">D{i + 1}</td>
                {r.map((v, j) => (
                  <td key={j} className="border border-slate-200 px-2 py-1 dark:border-slate-800" style={{ background: `rgba(99,102,241,${(0.75 * v) / max})` }}>
                    {mode === "bow" ? v : v.toFixed(2)}
                  </td>
                ))}
              </tr>
            ))}
            {mode === "tfidf" && (
              <tr>
                <td className="pr-2 text-slate-400">idf</td>
                {idf.map((v, j) => (
                  <td key={j} className="px-2 py-1 text-slate-500">
                    {v.toFixed(2)}
                  </td>
                ))}
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </DemoFrame>
  );
}
