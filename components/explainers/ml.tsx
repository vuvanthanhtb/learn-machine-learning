/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Video giải thích: K-Means, Gradient Descent (hồi quy tuyến tính), k-NN.
import { C, clamp, ease, fmt, gaussian, lerp, rng, seg, stagger, type Lang, type Scene } from "./anim";
import { bi, Panel, Txt } from "./parts";

type P = [number, number];
const dist2 = (a: P, b: P) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

/* ============================== K-MEANS ============================== */

const KM_BLOBS: P[] = [
  [130, 205],
  [330, 105],
  [330, 235],
];
const kmPts: P[] = (() => {
  const r = rng(11);
  const out: P[] = [];
  KM_BLOBS.forEach(([cx, cy]) => {
    for (let i = 0; i < 18; i++) out.push([clamp(cx + gaussian(r) * 30, 45, 430), clamp(cy + gaussian(r) * 26, 55, 285)]);
  });
  // xáo trộn để thứ tự xuất hiện không theo cụm
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
})();
const KM_INIT: P[] = [
  [90, 280],
  [150, 260],
  [220, 60],
];
const kmAssign = (c: P[]) =>
  kmPts.map((p) => {
    let best = 0;
    for (let k = 1; k < c.length; k++) if (dist2(p, c[k]) < dist2(p, c[best])) best = k;
    return best;
  });
const kmIters: { c: P[]; a: number[]; j: number }[] = (() => {
  const out: { c: P[]; a: number[]; j: number }[] = [];
  let c = KM_INIT;
  for (let it = 0; it < 12; it++) {
    const a = kmAssign(c);
    const j = kmPts.reduce((s, p, i) => s + dist2(p, c[a[i]]), 0);
    out.push({ c, a, j });
    const nc = c.map((old, k) => {
      const mem = kmPts.filter((_, i) => a[i] === k);
      if (!mem.length) return old;
      return [mem.reduce((s, p) => s + p[0], 0) / mem.length, mem.reduce((s, p) => s + p[1], 0) / mem.length] as P;
    });
    if (nc.every((p, k) => dist2(p, c[k]) < 0.01)) break;
    c = nc;
  }
  return out;
})();
const KM_LAST = kmIters.length - 1;

function Centroid({ p, k, s = 1 }: { p: P; k: number; s?: number }) {
  const r = 9 * s;
  return (
    <g transform={`translate(${p[0]} ${p[1]})`}>
      <circle r={r + 4} fill={C.series[k]} opacity={0.18 * s} />
      <path d={`M${-r} ${-r}L${r} ${r}M${r} ${-r}L${-r} ${r}`} stroke="#0f172a" strokeWidth={6 * s} strokeLinecap="round" />
      <path d={`M${-r} ${-r}L${r} ${r}M${r} ${-r}L${-r} ${r}`} stroke={C.series[k]} strokeWidth={3.5 * s} strokeLinecap="round" />
    </g>
  );
}

function KmPoints({ a, show = 1, colored = 1 }: { a?: number[]; show?: number; colored?: number }) {
  return (
    <g>
      {kmPts.map((p, i) => {
        const s = show >= 1 ? 1 : ease(stagger(show, i, kmPts.length));
        const col = a && colored > 0 ? C.series[a[i]] : C.muted;
        return <circle key={i} cx={p[0]} cy={p[1]} r={4.5 * s} fill={col} opacity={a ? 0.35 + 0.6 * colored : 0.85} />;
      })}
    </g>
  );
}

function KmSide({ lines, t = 1 }: { lines: { text: string; color?: string; mono?: boolean; size?: number }[]; t?: number }) {
  return (
    <g opacity={ease(seg(t, 0, 0.25))}>
      <Panel x={452} y={52} w={170} h={22 + lines.length * 22} />
      {lines.map((l, i) => (
        <Txt key={i} x={466} y={78 + i * 22} size={l.size ?? 13} color={l.color ?? C.text} mono={l.mono}>
          {l.text}
        </Txt>
      ))}
    </g>
  );
}

function JChart({ upto, t = 1 }: { upto: number; t?: number }) {
  const maxJ = kmIters[0].j;
  const n = kmIters.length;
  const bw = Math.min(26, 130 / n);
  return (
    <g opacity={ease(seg(t, 0, 0.2))}>
      <Panel x={452} y={150} w={170} h={125} />
      <Txt x={466} y={172} size={12} color={C.muted}>
        J
      </Txt>
      {kmIters.map((it, i) => {
        if (i > upto) return null;
        const h = (it.j / maxJ) * 75;
        return (
          <g key={i}>
            <rect x={470 + i * (bw + 4)} y={258 - h} width={bw} height={h} rx={3} fill={C.accent} opacity={i === upto ? 1 : 0.55} />
            <Txt x={470 + i * (bw + 4) + bw / 2} y={270} size={9} color={C.muted} anchor="middle">
              {i}
            </Txt>
          </g>
        );
      })}
    </g>
  );
}

const lerpP = (a: P, b: P, t: number): P => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];

export const kmeansScenes: Scene[] = [
  {
    dur: 4,
    title: bi("Dữ liệu chưa có nhãn", "Unlabelled data"),
    caption: bi(
      "K-Means nhận vào các điểm dữ liệu không có nhãn và tự tìm ra các nhóm (cụm) điểm nằm gần nhau.",
      "K-Means takes unlabelled points and discovers groups (clusters) of points that lie close together.",
    ),
    draw: (t, lang) => (
      <>
        <KmPoints show={t} />
        <KmSide t={t} lines={[{ text: `n = ${kmPts.length} ${lang === "vi" ? "điểm" : "points"}` }, { text: lang === "vi" ? "chưa có nhãn" : "no labels", color: C.muted }]} />
      </>
    ),
  },
  {
    dur: 4,
    title: bi("Khởi tạo K = 3 tâm cụm", "Initialise K = 3 centroids"),
    caption: bi(
      "Chọn ngẫu nhiên K tâm cụm ban đầu (dấu ✕). Vị trí khởi tạo có thể ảnh hưởng tới kết quả cuối cùng.",
      "Pick K initial centroids at random (the ✕ marks). The starting positions can affect the final result.",
    ),
    draw: (t) => (
      <>
        <KmPoints />
        {KM_INIT.map((p, k) => (
          <Centroid key={k} p={p} k={k} s={ease(stagger(t, k, 3, 0.5))} />
        ))}
        <KmSide t={t} lines={[{ text: "K = 3", size: 18 }, { text: "μ₁, μ₂, μ₃", color: C.muted, mono: true }]} />
      </>
    ),
  },
  {
    dur: 5.5,
    title: bi("Bước gán (Assignment)", "Assignment step"),
    caption: bi(
      "Mỗi điểm được gán cho tâm cụm gần nhất theo khoảng cách Euclid và nhận màu của cụm đó.",
      "Each point is assigned to its nearest centroid by Euclidean distance and takes that cluster's colour.",
    ),
    draw: (t, lang) => {
      const it = kmIters[0];
      return (
        <>
          {kmPts.map((p, i) => {
            const s = stagger(t, i, kmPts.length, 0.75);
            const c = it.c[it.a[i]];
            const e = lerpP(p, c, ease(s));
            return (
              <g key={i}>
                {s > 0 && s < 1 && <line x1={p[0]} y1={p[1]} x2={e[0]} y2={e[1]} stroke={C.series[it.a[i]]} strokeWidth={1.2} opacity={0.6} />}
                <circle cx={p[0]} cy={p[1]} r={4.5} fill={s >= 1 ? C.series[it.a[i]] : C.muted} opacity={s >= 1 ? 0.95 : 0.6} />
              </g>
            );
          })}
          {it.c.map((p, k) => (
            <Centroid key={k} p={p} k={k} />
          ))}
          <KmSide
            t={t}
            lines={[
              { text: "c(i) = argmin ‖xᵢ − μₖ‖²", mono: true, size: 11.5 },
              { text: lang === "vi" ? "k ∈ {1, 2, 3}" : "k ∈ {1, 2, 3}", color: C.muted, mono: true, size: 11.5 },
            ]}
          />
        </>
      );
    },
  },
  {
    dur: 4.5,
    title: bi("Bước cập nhật (Update)", "Update step"),
    caption: bi(
      "Mỗi tâm cụm dời về trung bình cộng (trọng tâm) của các điểm đang thuộc cụm đó.",
      "Each centroid moves to the mean (centre of mass) of the points currently in its cluster.",
    ),
    draw: (t) => {
      const a = kmIters[0];
      const b = kmIters[Math.min(1, KM_LAST)];
      const m = ease(seg(t, 0.15, 0.85));
      return (
        <>
          <KmPoints a={a.a} />
          {a.c.map((p, k) => (
            <g key={k}>
              <line x1={p[0]} y1={p[1]} x2={lerp(p[0], b.c[k][0], m)} y2={lerp(p[1], b.c[k][1], m)} stroke={C.series[k]} strokeDasharray="4 4" strokeWidth={1.5} />
              <circle cx={p[0]} cy={p[1]} r={3} fill={C.series[k]} opacity={0.6} />
              <Centroid p={lerpP(p, b.c[k], m)} k={k} />
            </g>
          ))}
          <KmSide t={t} lines={[{ text: "μₖ = mean(xᵢ ∈ Cₖ)", mono: true, size: 12 }, { text: "= (1/|Cₖ|) Σ xᵢ", mono: true, size: 12, color: C.muted }]} />
        </>
      );
    },
  },
  {
    dur: 7,
    title: bi("Lặp lại", "Repeat"),
    caption: bi(
      `Lặp lại gán → cập nhật. Tâm cụm dịch chuyển dần cho tới khi không còn thay đổi: thuật toán hội tụ sau ${KM_LAST} vòng.`,
      `Repeat assign → update. The centroids drift until they stop moving: the algorithm converges after ${KM_LAST} iterations.`,
    ),
    draw: (t, lang) => {
      const moves = Math.max(1, KM_LAST - 1);
      const u = clamp(t * moves, 0, moves - 1e-6);
      const k = Math.floor(u);
      const f = u - k;
      const from = kmIters[Math.min(1 + k, KM_LAST)];
      const to = kmIters[Math.min(2 + k, KM_LAST)];
      const m = ease(seg(f, 0.35, 0.9));
      const cur = from.c.map((p, i) => lerpP(p, to.c[i], m));
      return (
        <>
          <KmPoints a={from.a} />
          {[0, 1, 2].map((ci) => {
            const path = kmIters.slice(0, 2 + k).map((it) => it.c[ci]);
            path.push(cur[ci]);
            return <polyline key={ci} points={path.map((p) => p.join(",")).join(" ")} fill="none" stroke={C.series[ci]} strokeDasharray="3 4" strokeWidth={1.4} opacity={0.8} />;
          })}
          {cur.map((p, ci) => (
            <Centroid key={ci} p={p} k={ci} />
          ))}
          <KmSide t={1} lines={[{ text: `${lang === "vi" ? "Vòng lặp" : "Iteration"} ${1 + k + (m > 0.5 ? 1 : 0)}`, size: 15 }, { text: `J = ${Math.round(lerp(from.j, to.j, m))}`, mono: true, color: C.accent }]} />
          <JChart upto={1 + k + (m > 0.5 ? 1 : 0)} />
        </>
      );
    },
  },
  {
    dur: 5,
    title: bi("Hội tụ", "Converged"),
    caption: bi(
      "Kết quả: 3 cụm rõ ràng. Hàm mục tiêu J — tổng bình phương khoảng cách tới tâm cụm — giảm sau mỗi vòng lặp.",
      "Result: 3 clear clusters. The objective J — the sum of squared distances to the centroids — drops every iteration.",
    ),
    draw: (t, lang) => {
      const it = kmIters[KM_LAST];
      const pulse = 1 + 0.15 * Math.sin(t * Math.PI * 4) * (1 - t);
      return (
        <>
          {it.c.map((p, k) => (
            <circle key={k} cx={p[0]} cy={p[1]} r={62 * ease(seg(t, 0, 0.4))} fill={C.series[k]} opacity={0.08} />
          ))}
          <KmPoints a={it.a} />
          {it.c.map((p, k) => (
            <Centroid key={k} p={p} k={k} s={pulse} />
          ))}
          <KmSide t={1} lines={[{ text: lang === "vi" ? "✓ Hội tụ" : "✓ Converged", color: C.good, size: 15 }, { text: `J = ${Math.round(it.j)}`, mono: true, color: C.accent }]} />
          <JChart upto={KM_LAST} />
        </>
      );
    },
  },
];

/* ========================= GRADIENT DESCENT ========================= */

const GD_TRUE = { w: 1.2, b: 8 };
const gdData: P[] = (() => {
  // x đặt quanh 0 để w và b hội tụ với tốc độ tương đương
  const r = rng(9);
  return Array.from({ length: 18 }, (_, i) => {
    const x = -4.6 + (i / 17) * 9.2 + (r() - 0.5) * 0.4;
    return [x, GD_TRUE.w * x + GD_TRUE.b + gaussian(r) * 1.2] as P;
  });
})();
const gdLoss = (w: number, b: number) => gdData.reduce((s, [x, y]) => s + (w * x + b - y) ** 2, 0) / gdData.length;
const gdGrad = (w: number, b: number) => {
  let gw = 0;
  let gb = 0;
  for (const [x, y] of gdData) {
    const e = w * x + b - y;
    gw += (2 * e * x) / gdData.length;
    gb += (2 * e) / gdData.length;
  }
  return [gw, gb] as const;
};
const GD_LR = 0.05;
const gdHist = (() => {
  const out: { w: number; b: number; l: number }[] = [];
  let w = 0;
  let b = 0;
  for (let i = 0; i <= 60; i++) {
    out.push({ w, b, l: gdLoss(w, b) });
    const [gw, gb] = gdGrad(w, b);
    w -= GD_LR * gw;
    b -= GD_LR * gb;
  }
  return out;
})();
const GD_N = gdHist.length - 1;
const gdFinal = gdHist[GD_N];
const [GW0, GB0] = gdGrad(0, 0);

// vùng vẽ: x 50..400, y 55..285 ; miền x [−5, 5], y [0, 20]
const X0 = -5;
const X1 = 5;
const gx = (x: number) => 50 + ((x - X0) / (X1 - X0)) * 350;
const gy = (y: number) => 285 - (y / 20) * 230;

function GdPlot({ w, b, show = 1, resid = 0, lineT = 1 }: { w: number; b: number; show?: number; resid?: number; lineT?: number }) {
  const x2 = lerp(X0, X1, lineT);
  return (
    <g>
      <line x1={gx(X0)} y1={gy(0)} x2={gx(X1)} y2={gy(0)} stroke={C.faint} />
      <line x1={gx(0)} y1={gy(0)} x2={gx(0)} y2={gy(20)} stroke={C.faint} strokeDasharray="2 4" />
      <Txt x={gx(X1)} y={gy(0) + 14} size={10} color={C.muted} anchor="end">
        x
      </Txt>
      <Txt x={gx(0) - 6} y={gy(20) + 4} size={10} color={C.muted} anchor="end">
        y
      </Txt>
      {resid > 0 &&
        gdData.map(([x, y], i) => {
          const s = ease(stagger(resid, i, gdData.length));
          const yh = w * x + b;
          return <line key={i} x1={gx(x)} y1={gy(yh)} x2={gx(x)} y2={gy(lerp(yh, y, s))} stroke={C.bad} strokeWidth={1.5} opacity={0.75} />;
        })}
      {lineT > 0 && (
        <line x1={gx(X0)} y1={gy(clamp(w * X0 + b, -2, 22))} x2={gx(x2)} y2={gy(clamp(w * x2 + b, -2, 22))} stroke={C.accent} strokeWidth={3} strokeLinecap="round" />
      )}
      {gdData.map(([x, y], i) => {
        const s = show >= 1 ? 1 : ease(stagger(show, i, gdData.length));
        return <circle key={i} cx={gx(x)} cy={gy(y)} r={5 * s} fill={C.good} stroke="#0f172a" strokeWidth={1.5} />;
      })}
    </g>
  );
}

function GdSide({ lines, t = 1 }: { lines: { text: string; color?: string; size?: number }[]; t?: number }) {
  return (
    <g opacity={ease(seg(t, 0, 0.25))}>
      <Panel x={420} y={52} w={202} h={20 + lines.length * 21} />
      {lines.map((l, i) => (
        <Txt key={i} x={434} y={76 + i * 21} size={l.size ?? 12.5} color={l.color ?? C.text} mono>
          {l.text}
        </Txt>
      ))}
    </g>
  );
}

/** Đồ thị loss theo số bước, vẽ tới bước `upto` (có thể lẻ). */
function LossCurve({ upto, t = 1, y0 = 160 }: { upto: number; t?: number; y0?: number }) {
  const maxL = gdHist[0].l;
  const px = (i: number) => 440 + (i / GD_N) * 165;
  const py = (l: number) => y0 + 100 - (Math.sqrt(l / maxL)) * 85;
  const k = Math.floor(upto);
  const pts = gdHist.slice(0, k + 1).map((h, i) => `${px(i)},${py(h.l)}`);
  const cur = lerp(gdHist[k].l, gdHist[Math.min(k + 1, GD_N)].l, upto - k);
  pts.push(`${px(upto)},${py(cur)}`);
  return (
    <g opacity={ease(seg(t, 0, 0.2))}>
      <Panel x={420} y={y0} w={202} h={118} />
      <Txt x={434} y={y0 + 18} size={11} color={C.muted}>
        Loss (MSE)
      </Txt>
      <line x1={440} y1={y0 + 100} x2={608} y2={y0 + 100} stroke={C.faint} />
      <polyline points={pts.join(" ")} fill="none" stroke={C.warn} strokeWidth={2} />
      <circle cx={px(upto)} cy={py(cur)} r={4} fill={C.warn} />
    </g>
  );
}

export const gradientDescentScenes: Scene[] = [
  {
    dur: 4,
    title: bi("Dữ liệu", "The data"),
    caption: bi(
      "Ta có các cặp (x, y) và muốn tìm đường thẳng ŷ = w·x + b khớp với dữ liệu nhất.",
      "We have (x, y) pairs and want the straight line ŷ = w·x + b that fits them best.",
    ),
    draw: (t) => (
      <>
        <GdPlot w={0} b={0} show={t} lineT={0} />
        <GdSide t={t} lines={[{ text: "ŷ = w·x + b", size: 16 }, { text: "w = ?, b = ?", color: C.muted }]} />
      </>
    ),
  },
  {
    dur: 5.5,
    title: bi("Khởi tạo & đo sai số", "Initialise & measure the error"),
    caption: bi(
      "Bắt đầu với w = 0 và b = 0. Sai số của mỗi điểm là đoạn đỏ tới đường thẳng; MSE là trung bình bình phương các sai số.",
      "Start at w = 0 and b = 0. Each point's error is the red segment to the line; MSE is the mean of the squared errors.",
    ),
    draw: (t) => (
      <>
        <GdPlot w={0} b={0} lineT={ease(seg(t, 0, 0.3))} resid={seg(t, 0.3, 1)} />
        <GdSide
          t={t}
          lines={[
            { text: "w = 0\u2003b = 0" },
            { text: "L = (1/n) Σ (ŷᵢ − yᵢ)²", size: 11.5, color: C.muted },
            { text: `L = ${fmt(gdLoss(0, 0) * ease(seg(t, 0.4, 1)), 1)}`, color: C.bad, size: 15 },
          ]}
        />
      </>
    ),
  },
  {
    dur: 6,
    title: bi("Tính gradient", "Compute the gradient"),
    caption: bi(
      "Gradient là độ dốc của loss theo từng tham số. Nó chỉ hướng loss tăng nhanh nhất — ta sẽ đi theo hướng ngược lại.",
      "The gradient is the slope of the loss with respect to each parameter. It points uphill — so we step the opposite way.",
    ),
    draw: (t, lang) => {
      // đường cong L(w) với b = 0, w ∈ [−0.5, 3.5]
      const wx = (w: number) => 440 + ((w + 0.5) / 4) * 165;
      const lmax = Math.max(gdLoss(-0.5, 0), gdLoss(3.5, 0));
      const ly = (l: number) => 268 - (l / lmax) * 92;
      const curve = Array.from({ length: 41 }, (_, i) => {
        const w = -0.5 + (i / 40) * 4;
        return `${wx(w)},${ly(gdLoss(w, 0))}`;
      }).join(" ");
      const slope = GW0; // dL/dw tại w=0
      // tiếp tuyến dài ~40px trên màn hình
      const pxPerW = 165 / 4;
      const pxPerL = 92 / lmax;
      const half = 40 / Math.hypot(pxPerW, slope * pxPerL);
      const d = ease(seg(t, 0.35, 0.7)) * half;
      const tx1 = -d;
      const tx2 = d;
      const a = ease(seg(t, 0.65, 1));
      return (
        <>
          <GdPlot w={0} b={0} resid={1} />
          <GdSide
            t={t}
            lines={[
              { text: `∂L/∂w = ${fmt(GW0, 1)}`, color: C.warn },
              { text: `∂L/∂b = ${fmt(GB0, 1)}`, color: C.warn },
            ]}
          />
          <g opacity={ease(seg(t, 0.1, 0.35))}>
            <Panel x={420} y={128} w={202} h={150} />
            <Txt x={434} y={146} size={11} color={C.muted}>
              {lang === "vi" ? "L(w) khi b = 0" : "L(w) with b = 0"}
            </Txt>
            <polyline points={curve} fill="none" stroke={C.accent} strokeWidth={2} />
            <line x1={wx(tx1)} y1={ly(gdLoss(0, 0) + slope * tx1)} x2={wx(tx2)} y2={ly(gdLoss(0, 0) + slope * tx2)} stroke={C.warn} strokeWidth={2} />
            <circle cx={wx(0)} cy={ly(gdLoss(0, 0))} r={5} fill={C.bad} />
            {a > 0 && (
              <g opacity={a}>
                <line x1={wx(0)} y1={ly(gdLoss(0, 0)) + 14} x2={wx(0) + 44 * a} y2={ly(gdLoss(0, 0)) + 14} stroke={C.good} strokeWidth={2.5} />
                <path d={`M${wx(0) + 44 * a} ${ly(gdLoss(0, 0)) + 9}l7 5l-7 5z`} fill={C.good} />
                <Txt x={wx(0) + 4} y={ly(gdLoss(0, 0)) + 30} size={10.5} color={C.good}>
                  −∂L/∂w
                </Txt>
              </g>
            )}
          </g>
        </>
      );
    },
  },
  {
    dur: 9,
    title: bi("Cập nhật & lặp lại", "Update & repeat"),
    caption: bi(
      `w ← w − η·∂L/∂w\u2003b ← b − η·∂L/∂b\u2003(η = ${GD_LR}). Mỗi bước đường thẳng xoay dần về phía dữ liệu, loss giảm dần.`,
      `w ← w − η·∂L/∂w\u2003b ← b − η·∂L/∂b\u2003(η = ${GD_LR}). Each step turns the line towards the data and the loss goes down.`,
    ),
    draw: (t, lang) => {
      const u = Math.pow(t, 1.3) * GD_N; // chậm ở đầu để thấy rõ các bước đầu
      const k = Math.floor(u);
      const f = u - k;
      const h0 = gdHist[k];
      const h1 = gdHist[Math.min(k + 1, GD_N)];
      const w = lerp(h0.w, h1.w, f);
      const b = lerp(h0.b, h1.b, f);
      return (
        <>
          <GdPlot w={w} b={b} resid={1} />
          <GdSide
            t={1}
            lines={[
              { text: `${lang === "vi" ? "bước" : "step"} ${k}`, color: C.muted },
              { text: `w = ${fmt(w)}\u2003b = ${fmt(b)}` },
              { text: `L = ${fmt(gdLoss(w, b), 2)}`, color: C.warn },
            ]}
          />
          <LossCurve upto={u} y0={135} />
        </>
      );
    },
  },
  {
    dur: 5,
    title: bi("Hội tụ", "Converged"),
    caption: bi(
      `Sau ${GD_N} bước: w ≈ ${fmt(gdFinal.w)}\u2003b ≈ ${fmt(gdFinal.b)} (nét đứt: quan hệ thật y = ${GD_TRUE.w}x + ${GD_TRUE.b}). η quá lớn thì loss phân kỳ, η quá nhỏ thì hội tụ rất chậm.`,
      `After ${GD_N} steps: w ≈ ${fmt(gdFinal.w)}\u2003b ≈ ${fmt(gdFinal.b)} (dashed: the true y = ${GD_TRUE.w}x + ${GD_TRUE.b}). Too large an η diverges; too small an η converges very slowly.`,
    ),
    draw: (t, lang) => (
      <>
        <GdPlot w={gdFinal.w} b={gdFinal.b} resid={1} />
        <GdSide
          t={1}
          lines={[
            { text: lang === "vi" ? "✓ Hội tụ" : "✓ Converged", color: C.good, size: 15 },
            { text: `ŷ = ${fmt(gdFinal.w)}·x + ${fmt(gdFinal.b)}` },
            { text: `L: ${fmt(gdHist[0].l, 1)} → ${fmt(gdFinal.l, 2)}`, color: C.warn },
          ]}
        />
        <LossCurve upto={GD_N} y0={135} />
        <line x1={gx(X0)} y1={gy(GD_TRUE.w * X0 + GD_TRUE.b)} x2={gx(X1)} y2={gy(GD_TRUE.w * X1 + GD_TRUE.b)} stroke={C.good} strokeDasharray="6 5" opacity={0.6 * ease(seg(t, 0.3, 0.7))} />
      </>
    ),
  },
];

/* ================================ k-NN ================================ */

const knnPts: { p: P; c: 0 | 1 }[] = (() => {
  const r = rng(23);
  const out: { p: P; c: 0 | 1 }[] = [];
  for (let i = 0; i < 16; i++) out.push({ p: [clamp(150 + gaussian(r) * 50, 45, 420), clamp(165 + gaussian(r) * 45, 55, 280)], c: 0 });
  for (let i = 0; i < 16; i++) out.push({ p: [clamp(310 + gaussian(r) * 50, 45, 420), clamp(190 + gaussian(r) * 45, 55, 280)], c: 1 });
  return out;
})();
const KNN_Q: P = [238, 172];
const knnSorted = knnPts.map((d, i) => ({ ...d, i, d: Math.sqrt(dist2(d.p, KNN_Q)) })).sort((a, b) => a.d - b.d);
const KNN_K = 5;
const knnVote = (k: number) => {
  const v = [0, 0];
  knnSorted.slice(0, k).forEach((x) => v[x.c]++);
  return v;
};
const KNN_V = knnVote(KNN_K);
const KNN_PRED = KNN_V[0] >= KNN_V[1] ? 0 : 1;
const CLS = [
  { color: C.series[4], vi: "●", en: "●" },
  { color: C.series[1], vi: "▲", en: "▲" },
];

function Mark({ p, c, r = 6, opacity = 1 }: { p: P; c: 0 | 1; r?: number; opacity?: number }) {
  if (c === 0) return <circle cx={p[0]} cy={p[1]} r={r} fill={CLS[0].color} opacity={opacity} stroke="#0f172a" strokeWidth={1.2} />;
  const h = r * 1.25;
  return (
    <path
      d={`M${p[0]} ${p[1] - h}L${p[0] + h} ${p[1] + h * 0.8}L${p[0] - h} ${p[1] + h * 0.8}Z`}
      fill={CLS[1].color}
      opacity={opacity}
      stroke="#0f172a"
      strokeWidth={1.2}
    />
  );
}

function Query({ t = 1, pred }: { t?: number; pred?: 0 | 1 }) {
  const pulse = 10 + 6 * Math.sin(t * Math.PI * 6);
  return (
    <g>
      <circle cx={KNN_Q[0]} cy={KNN_Q[1]} r={pulse + 4} fill="none" stroke={C.warn} opacity={0.5} />
      {pred === undefined ? (
        <>
          <circle cx={KNN_Q[0]} cy={KNN_Q[1]} r={9} fill={C.warn} stroke="#0f172a" strokeWidth={2} />
          <Txt x={KNN_Q[0]} y={KNN_Q[1] + 4} size={11} color="#0f172a" anchor="middle" weight={800}>
            ?
          </Txt>
        </>
      ) : (
        <g>
          <circle cx={KNN_Q[0]} cy={KNN_Q[1]} r={13} fill="none" stroke={C.warn} strokeWidth={2.5} />
          <Mark p={KNN_Q} c={pred} r={8} />
        </g>
      )}
    </g>
  );
}

function KnnList({ n, hi = 0, t = 1 }: { n: number; hi?: number; t?: number }) {
  return (
    <g opacity={ease(seg(t, 0, 0.2))}>
      <Panel x={452} y={52} w={170} h={30 + 8 * 22} />
      <Txt x={466} y={74} size={11} color={C.muted}>
        # · d(x, ?)
      </Txt>
      {knnSorted.slice(0, 8).map((x, i) => {
        const a = seg(n, i, i + 1);
        if (a <= 0) return null;
        const isHi = i < hi;
        return (
          <g key={x.i} opacity={a}>
            {isHi && <rect x={458} y={84 + i * 22} width={158} height={20} rx={5} fill={C.warn} opacity={0.15} />}
            <Txt x={466} y={98 + i * 22} size={12} color={C.muted} mono>
              {i + 1}
            </Txt>
            <Mark p={[492, 94 + i * 22]} c={x.c} r={5} />
            <Txt x={512} y={98 + i * 22} size={12} color={isHi ? C.text : C.muted} mono>
              {fmt(x.d / 20, 2)}
            </Txt>
          </g>
        );
      })}
    </g>
  );
}

const voteCaption = (lang: Lang) =>
  lang === "vi"
    ? `Đa số trong ${KNN_K} láng giềng quyết định nhãn: ${KNN_V[0]} phiếu ● và ${KNN_V[1]} phiếu ▲ → điểm mới thuộc lớp ${CLS[KNN_PRED].vi}.`
    : `The majority of the ${KNN_K} neighbours decides: ${KNN_V[0]} votes for ● and ${KNN_V[1]} for ▲ → the new point is ${CLS[KNN_PRED].en}.`;

export const knnScenes: Scene[] = [
  {
    dur: 4,
    title: bi("Dữ liệu có nhãn", "Labelled data"),
    caption: bi(
      "Hai lớp: ● xanh và ▲ hồng. k-NN không học tham số nào — nó chỉ ghi nhớ toàn bộ tập huấn luyện.",
      "Two classes: blue ● and pink ▲. k-NN learns no parameters — it simply memorises the training set.",
    ),
    draw: (t) => (
      <>
        {knnPts.map((d, i) => (
          <Mark key={i} p={d.p} c={d.c} r={6 * ease(stagger(t, i, knnPts.length))} />
        ))}
      </>
    ),
  },
  {
    dur: 3,
    title: bi("Điểm mới cần phân loại", "A new point to classify"),
    caption: bi("Một điểm mới (?) xuất hiện. Nó thuộc lớp nào?", "A new point (?) shows up. Which class does it belong to?"),
    draw: (t) => (
      <>
        {knnPts.map((d, i) => (
          <Mark key={i} p={d.p} c={d.c} />
        ))}
        <g transform={`translate(${KNN_Q[0]} ${KNN_Q[1]}) scale(${ease(seg(t, 0, 0.3))}) translate(${-KNN_Q[0]} ${-KNN_Q[1]})`}>
          <Query t={t} />
        </g>
      </>
    ),
  },
  {
    dur: 5.5,
    title: bi("Tính khoảng cách", "Compute distances"),
    caption: bi(
      "Tính khoảng cách Euclid từ điểm mới tới mọi điểm trong tập huấn luyện, rồi sắp xếp tăng dần.",
      "Compute the Euclidean distance from the new point to every training point, then sort them ascending.",
    ),
    draw: (t) => (
      <>
        {knnPts.map((d, i) => {
          const s = ease(stagger(t, i, knnPts.length, 0.5));
          const e = lerpP(KNN_Q, d.p, s);
          return <line key={`l${i}`} x1={KNN_Q[0]} y1={KNN_Q[1]} x2={e[0]} y2={e[1]} stroke={C.muted} strokeWidth={0.8} opacity={0.45} />;
        })}
        {knnPts.map((d, i) => (
          <Mark key={i} p={d.p} c={d.c} />
        ))}
        <Query t={t} />
        <KnnList n={seg(t, 0.4, 1) * 8} />
      </>
    ),
  },
  {
    dur: 4.5,
    title: bi(`Chọn k = ${KNN_K} láng giềng gần nhất`, `Take the k = ${KNN_K} nearest neighbours`),
    caption: bi(
      `Giữ lại ${KNN_K} điểm có khoảng cách nhỏ nhất. Vòng tròn bao vừa đúng ${KNN_K} láng giềng đó.`,
      `Keep the ${KNN_K} points with the smallest distances. The circle encloses exactly those ${KNN_K} neighbours.`,
    ),
    draw: (t) => {
      const R = (knnSorted[KNN_K - 1].d + 4) * ease(seg(t, 0, 0.6));
      const near = new Set(knnSorted.slice(0, KNN_K).map((x) => x.i));
      const dim = 1 - 0.7 * ease(seg(t, 0.4, 0.8));
      return (
        <>
          <circle cx={KNN_Q[0]} cy={KNN_Q[1]} r={R} fill={C.warn} fillOpacity={0.06} stroke={C.warn} strokeDasharray="5 4" />
          {knnSorted.slice(0, KNN_K).map((x) => (
            <line key={`n${x.i}`} x1={KNN_Q[0]} y1={KNN_Q[1]} x2={x.p[0]} y2={x.p[1]} stroke={C.warn} strokeWidth={1.4} opacity={ease(seg(t, 0.4, 0.8))} />
          ))}
          {knnPts.map((d, i) => (
            <Mark key={i} p={d.p} c={d.c} opacity={near.has(i) ? 1 : dim} r={near.has(i) ? 6 + ease(seg(t, 0.5, 0.9)) * 2 : 6} />
          ))}
          <Query t={t} />
          <KnnList n={8} hi={Math.round(ease(seg(t, 0.3, 0.8)) * KNN_K)} />
        </>
      );
    },
  },
  {
    dur: 5,
    title: bi("Bỏ phiếu", "Majority vote"),
    caption: { vi: voteCaption("vi"), en: voteCaption("en") },
    draw: (t, lang) => {
      const near = new Set(knnSorted.slice(0, KNN_K).map((x) => x.i));
      const g = ease(seg(t, 0.1, 0.6));
      return (
        <>
          <circle cx={KNN_Q[0]} cy={KNN_Q[1]} r={knnSorted[KNN_K - 1].d + 4} fill={C.warn} fillOpacity={0.06} stroke={C.warn} strokeDasharray="5 4" />
          {knnPts.map((d, i) => (
            <Mark key={i} p={d.p} c={d.c} opacity={near.has(i) ? 1 : 0.3} r={near.has(i) ? 8 : 6} />
          ))}
          <Query t={t} pred={t > 0.65 ? KNN_PRED : undefined} />
          <Panel x={452} y={52} w={170} h={140} />
          <Txt x={466} y={76} size={12} color={C.muted}>
            {lang === "vi" ? "Phiếu bầu" : "Votes"} (k = {KNN_K})
          </Txt>
          {[0, 1].map((c) => (
            <g key={c}>
              <Mark p={[474, 104 + c * 36]} c={c as 0 | 1} r={7} />
              <rect x={490} y={94 + c * 36} width={(KNN_V[c] / KNN_K) * 110 * g} height={20} rx={4} fill={CLS[c].color} opacity={0.85} />
              <Txt x={496 + (KNN_V[c] / KNN_K) * 110 * g} y={109 + c * 36} size={13} weight={700}>
                {Math.round(KNN_V[c] * g)}
              </Txt>
            </g>
          ))}
          {t > 0.65 && (
            <Txt x={466} y={180} size={13} color={C.good} weight={700}>
              → {lang === "vi" ? "lớp" : "class"} {CLS[KNN_PRED][lang]}
            </Txt>
          )}
        </>
      );
    },
  },
  {
    dur: 6,
    title: bi("Chọn k thế nào?", "How to choose k?"),
    caption: bi(
      "k nhỏ thì nhạy với nhiễu (overfit), k lớn thì ranh giới quá mượt (underfit). Thường chọn k lẻ bằng cross-validation.",
      "Small k is sensitive to noise (overfitting); large k over-smooths the boundary (underfitting). Pick an odd k with cross-validation.",
    ),
    draw: (t, lang) => {
      const k = 1 + 2 * Math.min(7, Math.floor(t * 8)); // 1, 3, …, 15
      const v = knnVote(k);
      const pred = (v[0] >= v[1] ? 0 : 1) as 0 | 1;
      const near = new Set(knnSorted.slice(0, k).map((x) => x.i));
      return (
        <>
          <circle cx={KNN_Q[0]} cy={KNN_Q[1]} r={knnSorted[k - 1].d + 4} fill={C.warn} fillOpacity={0.06} stroke={C.warn} strokeDasharray="5 4" />
          {knnPts.map((d, i) => (
            <Mark key={i} p={d.p} c={d.c} opacity={near.has(i) ? 1 : 0.3} />
          ))}
          <Query t={t} pred={pred} />
          <Panel x={452} y={52} w={170} h={92} />
          <Txt x={466} y={80} size={18} weight={700}>
            k = {k}
          </Txt>
          <Txt x={466} y={104} size={12} color={C.muted} mono>
            ● {v[0]}  ▲ {v[1]}
          </Txt>
          <Txt x={466} y={128} size={13} color={C.good}>
            → {lang === "vi" ? "lớp" : "class"} {CLS[pred][lang]}
          </Txt>
        </>
      );
    },
  },
];
