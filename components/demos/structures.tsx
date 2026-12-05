/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useEffect, useRef, useState } from "react";
import T from "../T";
import { Axes, Btn, DemoFrame, PALETTE, Slider, Stat, useScale } from "./ui";

/* ------------------------------------------------------------------ */
/* IoU + NMS                                                           */
/* ------------------------------------------------------------------ */

type Box = { x1: number; y1: number; x2: number; y2: number; score: number };

function iou(a: Box, b: Box) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const area = (r: Box) => (r.x2 - r.x1) * (r.y2 - r.y1);
  return inter / (area(a) + area(b) - inter);
}

const DETECTIONS: Box[] = [
  { x1: 40, y1: 50, x2: 190, y2: 230, score: 0.95 },
  { x1: 55, y1: 40, x2: 200, y2: 215, score: 0.88 },
  { x1: 30, y1: 70, x2: 175, y2: 245, score: 0.72 },
  { x1: 250, y1: 60, x2: 380, y2: 210, score: 0.91 },
  { x1: 265, y1: 80, x2: 395, y2: 225, score: 0.66 },
  { x1: 420, y1: 110, x2: 520, y2: 240, score: 0.58 },
  { x1: 430, y1: 100, x2: 525, y2: 230, score: 0.31 },
];

function nms(boxes: Box[], thr: number, minScore: number) {
  const order = boxes.map((b, i) => ({ b, i })).filter((o) => o.b.score >= minScore).sort((a, b) => b.b.score - a.b.score);
  const keep: number[] = [];
  while (order.length) {
    const cur = order.shift()!;
    keep.push(cur.i);
    for (let k = order.length - 1; k >= 0; k--) if (iou(cur.b, order[k].b) > thr) order.splice(k, 1);
  }
  return keep;
}

export function IouNmsDemo() {
  const [shift, setShift] = useState(40);
  const [thr, setThr] = useState(0.5);
  const [minScore, setMinScore] = useState(0.3);
  const A: Box = { x1: 60, y1: 40, x2: 200, y2: 160, score: 1 };
  const B: Box = { x1: 60 + shift, y1: 70, x2: 200 + shift, y2: 190, score: 1 };
  const ix1 = Math.max(A.x1, B.x1),
    iy1 = Math.max(A.y1, B.y1),
    ix2 = Math.min(A.x2, B.x2),
    iy2 = Math.min(A.y2, B.y2);
  const keep = nms(DETECTIONS, thr, minScore);
  return (
    <DemoFrame
      title={<T vi="IoU & Non-Maximum Suppression" en="IoU & Non-Maximum Suppression" />}
      hint={
        <T
          vi="Trái: kéo thanh trượt để dịch hộp B và xem IoU thay đổi. Phải: NMS giữ hộp điểm cao nhất rồi loại các hộp có IoU > ngưỡng."
          en="Left: slide box B and watch IoU change. Right: NMS keeps the highest-scoring box and removes boxes whose IoU exceeds the threshold."
        />
      }
    >
      <div className="grid gap-6 lg:grid-cols-[1fr_1.4fr]">
        <div>
          <svg viewBox="0 0 360 230" className="w-full rounded-lg bg-slate-50 dark:bg-slate-950">
            <rect x={A.x1} y={A.y1} width={A.x2 - A.x1} height={A.y2 - A.y1} fill={PALETTE[0]} fillOpacity={0.15} stroke={PALETTE[0]} strokeWidth={2} />
            <rect x={B.x1} y={B.y1} width={B.x2 - B.x1} height={B.y2 - B.y1} fill={PALETTE[1]} fillOpacity={0.15} stroke={PALETTE[1]} strokeWidth={2} />
            {ix2 > ix1 && iy2 > iy1 && <rect x={ix1} y={iy1} width={ix2 - ix1} height={iy2 - iy1} fill="#f59e0b" fillOpacity={0.55} />}
            <text x={A.x1 + 4} y={A.y1 + 14} fontSize={12} fill={PALETTE[0]} fontWeight={700}>
              A
            </text>
            <text x={B.x2 - 14} y={B.y2 - 6} fontSize={12} fill={PALETTE[1]} fontWeight={700}>
              B
            </text>
          </svg>
          <div className="mt-3">
            <Slider label={<T vi="Dịch hộp B" en="Shift box B" />} value={shift} min={-40} max={160} onChange={setShift} />
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Stat label="Intersection" value={Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)} />
            <Stat label="IoU" value={iou(A, B).toFixed(3)} tone={iou(A, B) > 0.5 ? "good" : "default"} />
          </div>
        </div>
        <div>
          <svg viewBox="0 0 560 280" className="w-full rounded-lg bg-slate-50 dark:bg-slate-950">
            {DETECTIONS.map((b, i) => {
              const kept = keep.includes(i);
              const below = b.score < minScore;
              return (
                <g key={i} opacity={below ? 0.15 : kept ? 1 : 0.35}>
                  <rect
                    x={b.x1}
                    y={b.y1}
                    width={b.x2 - b.x1}
                    height={b.y2 - b.y1}
                    fill="none"
                    stroke={kept ? "#10b981" : "#f43f5e"}
                    strokeWidth={kept ? 3 : 1.5}
                    strokeDasharray={kept ? undefined : "5 4"}
                  />
                  <rect x={b.x1} y={b.y1 - 16} width={40} height={16} fill={kept ? "#10b981" : "#f43f5e"} />
                  <text x={b.x1 + 4} y={b.y1 - 4} fontSize={11} fill="white" fontFamily="monospace">
                    {b.score.toFixed(2)}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <Slider label={<T vi="Ngưỡng IoU" en="IoU threshold" />} value={thr} min={0.1} max={0.9} step={0.05} onChange={setThr} format={(v) => v.toFixed(2)} />
            <Slider label={<T vi="Ngưỡng score" en="Score threshold" />} value={minScore} min={0} max={0.95} step={0.05} onChange={setMinScore} format={(v) => v.toFixed(2)} />
          </div>
          <p className="mt-2 text-xs text-slate-500">
            <T vi={`Giữ lại ${keep.length}/${DETECTIONS.length} hộp.`} en={`Kept ${keep.length}/${DETECTIONS.length} boxes.`} />
          </p>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Stack & Queue                                                       */
/* ------------------------------------------------------------------ */

export function StackQueueDemo() {
  const [stack, setStack] = useState<number[]>([1, 2]);
  const [queue, setQueue] = useState<number[]>([1, 2]);
  const [next, setNext] = useState(3);
  const [log, setLog] = useState<string[]>([]);
  const CAP = 5;
  const add = (msg: string) => setLog((l) => [msg, ...l].slice(0, 6));
  return (
    <DemoFrame
      title={<T vi="Stack (LIFO) vs Queue (FIFO)" en="Stack (LIFO) vs Queue (FIFO)" />}
      hint={<T vi={`Sức chứa tối đa = ${CAP}. Bấm push/enqueue để thêm, pop/dequeue để lấy ra.`} en={`Capacity = ${CAP}. Push/enqueue to add, pop/dequeue to remove.`} />}
    >
      <div className="grid gap-6 sm:grid-cols-2">
        <div>
          <h5 className="mb-2 font-semibold">Stack</h5>
          <div className="flex h-56 flex-col-reverse items-center gap-1 rounded-lg border-2 border-t-0 border-slate-300 p-2 dark:border-slate-700">
            {stack.map((v, i) => (
              <div
                key={i}
                className={`w-24 rounded-md py-1.5 text-center font-mono font-bold text-white ${i === stack.length - 1 ? "bg-indigo-600" : "bg-indigo-400"}`}
              >
                {v}
              </div>
            ))}
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            <Btn
              disabled={stack.length >= CAP}
              onClick={() => {
                setStack((s) => [...s, next]);
                add(`stack.push(${next})`);
                setNext((n) => n + 1);
              }}
            >
              push({next})
            </Btn>
            <Btn
              variant="ghost"
              disabled={!stack.length}
              onClick={() => {
                add(`stack.pop() → ${stack[stack.length - 1]}`);
                setStack((s) => s.slice(0, -1));
              }}
            >
              pop()
            </Btn>
            <span className="self-center font-mono text-xs text-slate-500">top() = {stack.at(-1) ?? "None"}</span>
          </div>
        </div>
        <div>
          <h5 className="mb-2 font-semibold">Queue</h5>
          <div className="flex h-14 items-center gap-1 rounded-lg border-2 border-x-0 border-slate-300 px-2 dark:border-slate-700">
            <span className="mr-1 text-[10px] text-slate-400">front</span>
            {queue.map((v, i) => (
              <div key={i} className={`w-10 rounded-md py-1.5 text-center font-mono font-bold text-white ${i === 0 ? "bg-emerald-600" : "bg-emerald-400"}`}>
                {v}
              </div>
            ))}
            <span className="ml-auto text-[10px] text-slate-400">rear</span>
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            <Btn
              disabled={queue.length >= CAP}
              onClick={() => {
                setQueue((q) => [...q, next]);
                add(`queue.enqueue(${next})`);
                setNext((n) => n + 1);
              }}
            >
              enqueue({next})
            </Btn>
            <Btn
              variant="ghost"
              disabled={!queue.length}
              onClick={() => {
                add(`queue.dequeue() → ${queue[0]}`);
                setQueue((q) => q.slice(1));
              }}
            >
              dequeue()
            </Btn>
            <span className="self-center font-mono text-xs text-slate-500">front() = {queue[0] ?? "None"}</span>
          </div>
          <div className="mt-4 rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-200">
            {log.length ? log.map((l, i) => <div key={i} className={i ? "opacity-50" : ""}>{l}</div>) : <span className="opacity-50"># log</span>}
          </div>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Cosine similarity                                                   */
/* ------------------------------------------------------------------ */

export function CosineDemo() {
  const [a, setA] = useState<[number, number]>([3, 1]);
  const [b, setB] = useState<[number, number]>([1, 2.5]);
  const [drag, setDrag] = useState<"a" | "b" | null>(null);
  const W = 360,
    H = 360;
  const dom: [number, number] = [-4, 4];
  const { sx, sy, ix, iy } = useScale(dom, dom, W, H, 24);
  const svgRef = useRef<SVGSVGElement>(null);
  const dot = a[0] * b[0] + a[1] * b[1];
  const na = Math.hypot(...a),
    nb = Math.hypot(...b);
  const cos = na && nb ? dot / (na * nb) : 0;
  const angle = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
  const onMove = (e: React.PointerEvent) => {
    if (!drag || !svgRef.current) return;
    const r = svgRef.current.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const py = ((e.clientY - r.top) / r.height) * H;
    const v: [number, number] = [Math.round(ix(px) * 10) / 10, Math.round(iy(py) * 10) / 10];
    const c: [number, number] = [Math.max(-4, Math.min(4, v[0])), Math.max(-4, Math.min(4, v[1]))];
    if (drag === "a") setA(c);
    else setB(c);
  };
  return (
    <DemoFrame
      title={<T vi="Cosine similarity giữa hai vector" en="Cosine similarity between two vectors" />}
      hint={<T vi="Kéo đầu mút của vector a (xanh) và b (đỏ)." en="Drag the tips of vector a (blue) and b (red)." />}
    >
      <div className="grid items-center gap-6 md:grid-cols-[360px_1fr]">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full touch-none select-none"
          onPointerMove={onMove}
          onPointerUp={() => setDrag(null)}
          onPointerLeave={() => setDrag(null)}
        >
          <Axes width={W} height={H} domainX={dom} domainY={dom} ticksX={8} ticksY={8} pad={24} />
          <defs>
            {[0, 1].map((i) => (
              <marker key={i} id={`arrow${i}`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" fill={PALETTE[i]} />
              </marker>
            ))}
          </defs>
          {[a, b].map((v, i) => (
            <g key={i}>
              <line x1={sx(0)} y1={sy(0)} x2={sx(v[0])} y2={sy(v[1])} stroke={PALETTE[i]} strokeWidth={3} markerEnd={`url(#arrow${i})`} />
              <circle
                cx={sx(v[0])}
                cy={sy(v[1])}
                r={12}
                fill={PALETTE[i]}
                fillOpacity={0.2}
                className="cursor-grab"
                onPointerDown={(e) => {
                  (e.target as Element).setPointerCapture?.(e.pointerId);
                  setDrag(i ? "b" : "a");
                }}
              />
            </g>
          ))}
        </svg>
        <div className="space-y-3">
          <div className="font-mono text-sm">
            <div style={{ color: PALETTE[0] }}>a = [{a[0]}, {a[1]}]</div>
            <div style={{ color: PALETTE[1] }}>b = [{b[0]}, {b[1]}]</div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="a · b" value={dot.toFixed(2)} />
            <Stat label="‖a‖ · ‖b‖" value={(na * nb).toFixed(2)} />
            <Stat label="cos(a, b)" value={cos.toFixed(3)} tone={cos > 0.7 ? "good" : cos < 0 ? "bad" : "default"} />
            <Stat label={<T vi="Góc" en="Angle" />} value={`${angle.toFixed(1)}°`} />
          </div>
          <p className="text-xs text-slate-500">
            <T
              vi="cos = 1: cùng hướng · cos = 0: vuông góc · cos = −1: ngược hướng. Độ dài vector không ảnh hưởng đến cosine."
              en="cos = 1: same direction · cos = 0: orthogonal · cos = −1: opposite. Vector length does not affect cosine."
            />
          </p>
        </div>
      </div>
    </DemoFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Grayscale conversion on canvas                                      */
/* ------------------------------------------------------------------ */

function drawSample(ctx: CanvasRenderingContext2D, w: number, h: number) {
  const g = ctx.createLinearGradient(0, 0, w, h);
  g.addColorStop(0, "#38bdf8");
  g.addColorStop(1, "#fde68a");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#16a34a";
  ctx.fillRect(0, h * 0.72, w, h * 0.28);
  ctx.fillStyle = "#ef4444";
  ctx.beginPath();
  ctx.arc(w * 0.28, h * 0.5, h * 0.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#2563eb";
  ctx.fillRect(w * 0.55, h * 0.3, w * 0.2, h * 0.42);
  ctx.fillStyle = "#facc15";
  ctx.beginPath();
  ctx.moveTo(w * 0.85, h * 0.2);
  ctx.lineTo(w * 0.95, h * 0.6);
  ctx.lineTo(w * 0.75, h * 0.6);
  ctx.fill();
}

const GRAY = {
  lightness: (r: number, g: number, b: number) => (Math.max(r, g, b) + Math.min(r, g, b)) / 2,
  average: (r: number, g: number, b: number) => (r + g + b) / 3,
  luminosity: (r: number, g: number, b: number) => 0.21 * r + 0.72 * g + 0.07 * b,
};

export function GrayscaleDemo() {
  const srcRef = useRef<HTMLCanvasElement>(null);
  const outRefs = useRef<(HTMLCanvasElement | null)[]>([]);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [thr, setThr] = useState(0);
  const W = 240,
    H = 160;

  useEffect(() => {
    const src = srcRef.current;
    if (!src) return;
    const ctx = src.getContext("2d")!;
    if (img) {
      const s = Math.max(W / img.width, H / img.height);
      ctx.drawImage(img, (W - img.width * s) / 2, (H - img.height * s) / 2, img.width * s, img.height * s);
    } else drawSample(ctx, W, H);
    const data = ctx.getImageData(0, 0, W, H);
    Object.values(GRAY).forEach((fn, k) => {
      const out = outRefs.current[k];
      if (!out) return;
      const o = new ImageData(W, H);
      for (let p = 0; p < data.data.length; p += 4) {
        let v = fn(data.data[p], data.data[p + 1], data.data[p + 2]);
        if (thr > 0) v = v > thr ? 255 : 0;
        o.data[p] = o.data[p + 1] = o.data[p + 2] = v;
        o.data[p + 3] = 255;
      }
      out.getContext("2d")!.putImageData(o, 0, 0);
    });
  }, [img, thr]);

  return (
    <DemoFrame
      title={<T vi="Chuyển ảnh màu sang ảnh xám" en="Converting a colour image to grayscale" />}
      hint={
        <T
          vi="Ảnh là ma trận H×W×3. Mỗi phương pháp gộp 3 kênh (R,G,B) thành 1 giá trị. Bạn có thể tải ảnh của mình lên (xử lý hoàn toàn trong trình duyệt)."
          en="An image is an H×W×3 matrix. Each method collapses the (R,G,B) channels into one value. You can upload your own image (processed entirely in the browser)."
        />
      }
    >
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <label className="cursor-pointer rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-semibold hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800">
          <T vi="Tải ảnh lên" en="Upload image" />
          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              const im = new Image();
              im.onload = () => setImg(im);
              im.src = URL.createObjectURL(f);
            }}
          />
        </label>
        {img && (
          <Btn variant="ghost" onClick={() => setImg(null)}>
            <T vi="Ảnh mẫu" en="Sample image" />
          </Btn>
        )}
        <div className="min-w-48 flex-1">
          <Slider
            label={<T vi="Ngưỡng nhị phân (0 = tắt)" en="Binary threshold (0 = off)" />}
            value={thr}
            min={0}
            max={255}
            onChange={setThr}
          />
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <figure>
          <canvas ref={srcRef} width={W} height={H} className="w-full rounded-lg" />
          <figcaption className="mt-1 text-center text-xs">RGB</figcaption>
        </figure>
        {Object.keys(GRAY).map((k, i) => (
          <figure key={k}>
            <canvas
              ref={(el) => {
                outRefs.current[i] = el;
              }}
              width={W}
              height={H}
              className="w-full rounded-lg"
            />
            <figcaption className="mt-1 text-center font-mono text-xs">{k}</figcaption>
          </figure>
        ))}
      </div>
      <div className="mt-3 grid gap-1 font-mono text-[11px] text-slate-500 sm:grid-cols-3">
        <span>lightness = (max + min) / 2</span>
        <span>average = (R + G + B) / 3</span>
        <span>luminosity = 0.21R + 0.72G + 0.07B</span>
      </div>
    </DemoFrame>
  );
}
