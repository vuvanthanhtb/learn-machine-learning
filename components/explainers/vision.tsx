/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Video giải thích: tích chập 2D, IoU & Non-Maximum Suppression.
import { C, clamp, ease, fmt, lerp, seg, stagger, type Scene } from "./anim";
import { bi, Panel, Txt } from "./parts";

/* ============================ TÍCH CHẬP 2D ============================ */

const IMG: number[][] = [
  [0, 0, 1, 8, 9, 9],
  [0, 0, 1, 9, 9, 9],
  [0, 1, 1, 9, 9, 8],
  [0, 0, 1, 8, 9, 9],
  [0, 0, 0, 9, 9, 9],
  [0, 1, 0, 9, 8, 9],
];
const KER = [
  [-1, 0, 1],
  [-1, 0, 1],
  [-1, 0, 1],
];
const ON = IMG.length - 2; // 4
const OUT: number[][] = Array.from({ length: ON }, (_, i) =>
  Array.from({ length: ON }, (_, j) => {
    let s = 0;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += IMG[i + a][j + b] * KER[a][b];
    return s;
  }),
);
const OUT_MAX = Math.max(...OUT.flat().map(Math.abs));

const IX = 34;
const IY = 62;
const IC = 34; // ô ảnh vào
const KX = 268;
const KY = 92;
const KC = 30; // ô kernel
const OX = 430;
const OY = 72;
const OC = 44; // ô đầu ra

const gray = (v: number) => {
  const g = Math.round(20 + (v / 9) * 215);
  return `rgb(${g},${g},${Math.min(255, g + 10)})`;
};
const heat = (v: number) => {
  const a = Math.abs(v) / OUT_MAX;
  return v >= 0 ? `rgba(251,191,36,${0.12 + 0.88 * a})` : `rgba(56,189,248,${0.12 + 0.88 * a})`;
};

function InputGrid({ show = 1, win }: { show?: number; win?: [number, number] }) {
  return (
    <g>
      {IMG.map((row, i) =>
        row.map((v, j) => {
          const s = show >= 1 ? 1 : ease(stagger(show, i * 6 + j, 36));
          const inWin = win && i >= win[0] && i < win[0] + 3 && j >= win[1] && j < win[1] + 3;
          return (
            <g key={`${i}-${j}`} opacity={s}>
              <rect x={IX + j * IC} y={IY + i * IC} width={IC - 2} height={IC - 2} rx={4} fill={gray(v)} />
              <Txt x={IX + j * IC + IC / 2 - 1} y={IY + i * IC + IC / 2 + 4} size={12} anchor="middle" color={v > 4 ? "#0f172a" : C.text} weight={inWin ? 800 : 500}>
                {v}
              </Txt>
              {inWin && (
                <Txt x={IX + j * IC + IC - 5} y={IY + i * IC + 10} size={8} anchor="end" color={v > 4 ? "#7c2d12" : C.warn} mono>
                  ×{KER[i - win[0]][j - win[1]]}
                </Txt>
              )}
            </g>
          );
        }),
      )}
      {win && (
        <rect
          x={IX + win[1] * IC - 3}
          y={IY + win[0] * IC - 3}
          width={IC * 3 + 4}
          height={IC * 3 + 4}
          rx={6}
          fill="none"
          stroke={C.warn}
          strokeWidth={3}
        />
      )}
      <Txt x={IX} y={IY - 10} size={11} color={C.muted}>
        6×6
      </Txt>
    </g>
  );
}

function Kernel({ s = 1 }: { s?: number }) {
  return (
    <g opacity={s} transform={`translate(${KX} ${KY})`}>
      <Txt x={0} y={-10} size={11} color={C.muted}>
        kernel 3×3
      </Txt>
      {KER.map((row, i) =>
        row.map((v, j) => (
          <g key={`${i}-${j}`}>
            <rect x={j * KC} y={i * KC} width={KC - 2} height={KC - 2} rx={4} fill={v > 0 ? "#78350f" : v < 0 ? "#0c4a6e" : "#1e293b"} stroke={C.warn} strokeOpacity={0.5} />
            <Txt x={j * KC + KC / 2 - 1} y={i * KC + KC / 2 + 4} size={12} anchor="middle" weight={700}>
              {v}
            </Txt>
          </g>
        )),
      )}
    </g>
  );
}

function OutputGrid({ filled, show = 1, glow = 0 }: { filled: number; show?: number; glow?: number }) {
  return (
    <g opacity={show}>
      <Txt x={OX} y={OY - 10} size={11} color={C.muted}>
        {ON}×{ON}
      </Txt>
      {OUT.map((row, i) =>
        row.map((v, j) => {
          const k = i * ON + j;
          const on = k < filled;
          const strong = Math.abs(v) / OUT_MAX > 0.6;
          return (
            <g key={`${i}-${j}`}>
              <rect
                x={OX + j * OC}
                y={OY + i * OC}
                width={OC - 3}
                height={OC - 3}
                rx={5}
                fill={on ? heat(v) : "#0f172a"}
                stroke={strong && glow > 0 ? C.warn : "#334155"}
                strokeWidth={strong && glow > 0 ? 1 + 2 * glow : 1}
              />
              {on && (
                <Txt x={OX + j * OC + OC / 2 - 1} y={OY + i * OC + OC / 2 + 4} size={13} anchor="middle" weight={700} color={Math.abs(v) / OUT_MAX > 0.5 ? "#0f172a" : C.text}>
                  {v}
                </Txt>
              )}
            </g>
          );
        }),
      )}
    </g>
  );
}

/** Biểu thức tính tổng cho cửa sổ (i, j). */
function Calc({ i, j, t = 1 }: { i: number; j: number; t?: number }) {
  const terms: string[] = [];
  for (let a = 0; a < 3; a++) {
    const row: string[] = [];
    for (let b = 0; b < 3; b++) if (KER[a][b] !== 0) row.push(`${KER[a][b] > 0 ? "+" : "−"}${IMG[i + a][j + b]}`);
    terms.push(row.join(" "));
  }
  return (
    <g opacity={ease(seg(t, 0, 0.3))}>
      <Panel x={KX - 6} y={KY + 100} w={150} h={88} />
      {terms.map((r, a) => (
        <Txt key={a} x={KX + 6} y={KY + 120 + a * 17} size={11.5} color={C.muted} mono>
          {r}
        </Txt>
      ))}
      <Txt x={KX + 6} y={KY + 176} size={14} color={C.warn} mono weight={700}>
        Σ = {OUT[i][j]}
      </Txt>
    </g>
  );
}

function Arrow({ t, i, j }: { t: number; i: number; j: number }) {
  const x1 = KX + 130;
  const y1 = KY + 150;
  const x2 = OX + j * OC + OC / 2;
  const y2 = OY + i * OC + OC / 2;
  const m = ease(t);
  return <line x1={x1} y1={y1} x2={lerp(x1, x2, m)} y2={lerp(y1, y2, m)} stroke={C.warn} strokeWidth={1.5} strokeDasharray="4 3" opacity={0.7 * m} />;
}

export const convolutionScenes: Scene[] = [
  {
    dur: 4.5,
    title: bi("Ảnh là một ma trận số", "An image is a matrix of numbers"),
    caption: bi(
      "Ảnh xám 6×6 này có một cạnh dọc: bên trái tối (giá trị nhỏ), bên phải sáng (giá trị lớn).",
      "This 6×6 grayscale image has a vertical edge: dark on the left (small values), bright on the right (large values).",
    ),
    draw: (t) => <InputGrid show={t} />,
  },
  {
    dur: 4,
    title: bi("Kernel (bộ lọc)", "The kernel (filter)"),
    caption: bi(
      "Kernel 3×3 phát hiện cạnh dọc: cột trái −1, cột giữa 0, cột phải +1. Nó đo độ chênh sáng từ trái sang phải.",
      "A 3×3 vertical-edge kernel: left column −1, middle 0, right +1. It measures how much brighter the right side is than the left.",
    ),
    draw: (t) => (
      <>
        <InputGrid />
        <Kernel s={ease(seg(t, 0, 0.5))} />
        <OutputGrid filled={0} show={ease(seg(t, 0.5, 1))} />
      </>
    ),
  },
  {
    dur: 6,
    title: bi("Một phép tích chập", "One convolution step"),
    caption: bi(
      "Đặt kernel lên một vùng 3×3, nhân từng cặp phần tử tương ứng rồi cộng lại → được một số trên ảnh đầu ra.",
      "Place the kernel on a 3×3 patch, multiply matching entries and add them up → one number in the output.",
    ),
    draw: (t) => (
      <>
        <InputGrid win={[0, 1]} />
        <Kernel />
        <Calc i={0} j={1} t={seg(t, 0.15, 1)} />
        <Arrow t={seg(t, 0.55, 0.85)} i={0} j={1} />
        <OutputGrid filled={t > 0.85 ? 2 : 0} />
      </>
    ),
  },
  {
    dur: 10,
    title: bi("Trượt kernel trên toàn ảnh", "Slide the kernel over the image"),
    caption: bi(
      "Trượt kernel từ trái sang phải, từ trên xuống dưới (stride = 1). Ảnh 6×6 với kernel 3×3 cho đầu ra (6 − 3 + 1) × (6 − 3 + 1) = 4×4.",
      "Slide the kernel left to right, top to bottom (stride = 1). A 6×6 image with a 3×3 kernel gives a (6 − 3 + 1) × (6 − 3 + 1) = 4×4 output.",
    ),
    draw: (t) => {
      const n = ON * ON;
      const p = Math.min(n - 1, Math.floor(t * n));
      const i = Math.floor(p / ON);
      const j = p % ON;
      const f = t * n - p;
      return (
        <>
          <InputGrid win={[i, j]} />
          <Kernel />
          <Calc i={i} j={j} />
          <Arrow t={clamp(f * 2)} i={i} j={j} />
          <OutputGrid filled={f > 0.5 || t >= 1 ? p + 1 : p} />
        </>
      );
    },
  },
  {
    dur: 5,
    title: bi("Bản đồ đặc trưng", "The feature map"),
    caption: bi(
      "Giá trị lớn xuất hiện đúng ở vị trí cạnh dọc. CNN học các kernel như vậy từ dữ liệu thay vì thiết kế bằng tay.",
      "Large values appear exactly where the vertical edge is. A CNN learns kernels like this from data instead of hand-designing them.",
    ),
    draw: (t, lang) => (
      <>
        <InputGrid />
        <rect x={IX + 2.5 * IC - 2} y={IY - 4} width={IC + 4} height={IC * 6 + 4} rx={6} fill="none" stroke={C.warn} strokeDasharray="5 4" opacity={ease(seg(t, 0.1, 0.5))} />
        <Kernel s={0.5} />
        <OutputGrid filled={ON * ON} glow={ease(seg(t, 0.2, 0.6))} />
        <Txt x={OX} y={OY + ON * OC + 22} size={12} color={C.warn} opacity={ease(seg(t, 0.4, 0.8))}>
          {lang === "vi" ? "↑ cạnh dọc được phát hiện" : "↑ vertical edge detected"}
        </Txt>
      </>
    ),
  },
];

/* ============================= IoU & NMS ============================= */

type Box = { id: string; x: number; y: number; w: number; h: number; s: number; obj: number; right?: boolean };
const BOXES: Box[] = [
  { id: "A", x: 70, y: 100, w: 120, h: 132, s: 0.92, obj: 0 },
  { id: "B", x: 82, y: 112, w: 124, h: 126, s: 0.81, obj: 0, right: true },
  { id: "C", x: 58, y: 82, w: 112, h: 122, s: 0.67, obj: 0 },
  { id: "D", x: 238, y: 96, w: 118, h: 128, s: 0.88, obj: 1 },
  { id: "E", x: 250, y: 108, w: 112, h: 132, s: 0.74, obj: 1, right: true },
  { id: "F", x: 176, y: 140, w: 88, h: 82, s: 0.32, obj: 2 },
];
const SCORE_TH = 0.5;
const IOU_TH = 0.5;
const area = (b: Box) => b.w * b.h;
const inter = (a: Box, b: Box) => {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  return x2 > x1 && y2 > y1 ? { x: x1, y: y1, w: x2 - x1, h: y2 - y1 } : null;
};
const iou = (a: Box, b: Box) => {
  const r = inter(a, b);
  if (!r) return 0;
  const i = r.w * r.h;
  return i / (area(a) + area(b) - i);
};

const sorted = BOXES.filter((b) => b.s >= SCORE_TH).sort((a, b) => b.s - a.s);
/** Mỗi vòng NMS: hộp được giữ và các hộp bị loại cùng IoU. */
const rounds: { keep: Box; drop: { b: Box; iou: number }[]; others: { b: Box; iou: number }[] }[] = (() => {
  const out: { keep: Box; drop: { b: Box; iou: number }[]; others: { b: Box; iou: number }[] }[] = [];
  let rest = [...sorted];
  while (rest.length) {
    const [keep, ...tail] = rest;
    const scored = tail.map((b) => ({ b, iou: iou(keep, b) }));
    out.push({ keep, drop: scored.filter((x) => x.iou > IOU_TH), others: scored.filter((x) => x.iou <= IOU_TH) });
    rest = scored.filter((x) => x.iou <= IOU_TH).map((x) => x.b);
  }
  return out;
})();

type BoxState = "idle" | "keep" | "drop" | "focus" | "gone";
const BOX_COL: Record<BoxState, string> = { idle: C.accent, keep: C.good, drop: C.bad, focus: C.warn, gone: C.faint };

function Scene0() {
  return (
    <g>
      <rect x={30} y={52} width={370} height={236} rx={10} fill="#0b1220" stroke="#1e293b" />
      <text x={135} y={205} fontSize={86} textAnchor="middle">
        🐱
      </text>
      <text x={305} y={200} fontSize={86} textAnchor="middle">
        🐶
      </text>
    </g>
  );
}

function BoxG({ b, state, opacity = 1, label }: { b: Box; state: BoxState; opacity?: number; label?: string }) {
  const col = BOX_COL[state];
  const lw = label ? 74 : 44;
  const lx = b.right ? b.x + b.w - lw : b.x;
  return (
    <g opacity={state === "gone" ? 0.18 * opacity : opacity}>
      <rect x={b.x} y={b.y} width={b.w} height={b.h} fill="none" stroke={col} strokeWidth={state === "keep" ? 3.5 : 2} strokeDasharray={state === "drop" ? "6 4" : undefined} rx={3} />
      <rect x={lx} y={b.y - 15} width={lw} height={15} fill={col} rx={2} />
      <Txt x={lx + 4} y={b.y - 4} size={10.5} color="#0f172a" weight={700} mono>
        {label ?? `${b.id} ${b.s.toFixed(2)}`}
      </Txt>
    </g>
  );
}

/** Bảng danh sách hộp bên phải. `order` = vị trí hàng của mỗi hộp (có thể lẻ để tạo chuyển động). */
function BoxList({ rowOf, state, t = 1, strike = new Set<string>() }: { rowOf: (b: Box) => number; state: (b: Box) => BoxState; t?: number; strike?: Set<string> }) {
  return (
    <g opacity={ease(seg(t, 0, 0.2))}>
      <Panel x={420} y={52} w={202} h={36 + BOXES.length * 26} />
      <Txt x={434} y={74} size={11} color={C.muted}>
        box · score
      </Txt>
      {BOXES.map((b) => {
        const y = 88 + rowOf(b) * 26;
        const st = state(b);
        return (
          <g key={b.id} opacity={st === "gone" ? 0.35 : 1}>
            <rect x={430} y={y} width={182} height={22} rx={5} fill={BOX_COL[st]} opacity={0.15} />
            <Txt x={440} y={y + 15} size={12} weight={700} color={BOX_COL[st]} mono>
              {b.id}
            </Txt>
            <rect x={462} y={y + 7} width={b.s * 90} height={8} rx={4} fill={BOX_COL[st]} opacity={0.8} />
            <Txt x={604} y={y + 15} size={11.5} anchor="end" mono color={C.text}>
              {b.s.toFixed(2)}
            </Txt>
            {strike.has(b.id) && <line x1={434} y1={y + 11} x2={608} y2={y + 11} stroke={C.bad} strokeWidth={1.5} />}
          </g>
        );
      })}
    </g>
  );
}

const origRow = (b: Box) => BOXES.indexOf(b);
const sortedAll = [...sorted, ...BOXES.filter((b) => b.s < SCORE_TH)];
const sortRow = (b: Box) => sortedAll.indexOf(b);
const lowScore = new Set(BOXES.filter((b) => b.s < SCORE_TH).map((b) => b.id));

/** Trạng thái các hộp sau khi đã xong `done` vòng NMS. */
function stateAfter(done: number) {
  const st = new Map<string, BoxState>();
  BOXES.forEach((b) => st.set(b.id, b.s < SCORE_TH ? "gone" : "idle"));
  rounds.slice(0, done).forEach((r) => {
    st.set(r.keep.id, "keep");
    r.drop.forEach((d) => st.set(d.b.id, "gone"));
  });
  return st;
}

function nmsRoundScene(ri: number): Scene {
  const r = rounds[ri];
  const dropTxt = r.drop.map((d) => `${d.b.id} (IoU ${fmt(d.iou)})`).join(", ");
  return {
    dur: 6,
    title: bi(`Vòng ${ri + 1}: giữ ${r.keep.id}, loại hộp trùng`, `Round ${ri + 1}: keep ${r.keep.id}, drop duplicates`),
    caption: bi(
      `Lấy hộp điểm cao nhất còn lại là ${r.keep.id} (${r.keep.s}) và giữ nó. Hộp có IoU > ${IOU_TH} với ${r.keep.id} bị loại${dropTxt ? `: ${dropTxt}` : ""}.`,
      `Take the highest-scoring remaining box, ${r.keep.id} (${r.keep.s}), and keep it. Boxes with IoU > ${IOU_TH} against ${r.keep.id} are dropped${dropTxt ? `: ${dropTxt}` : ""}.`,
    ),
    draw: (t) => {
      const before = stateAfter(ri);
      const after = stateAfter(ri + 1);
      const phase = t < 0.25 ? 0 : t < 0.7 ? 1 : 2; // 0: chọn hộp, 1: tính IoU, 2: loại
      const st = (b: Box): BoxState => {
        if (b.id === r.keep.id) return phase === 0 ? "focus" : "keep";
        const d = r.drop.find((x) => x.b.id === b.id);
        if (d) return phase === 2 ? (t > 0.85 ? "gone" : "drop") : before.get(b.id)!;
        return before.get(b.id)!;
      };
      const all = [...r.drop, ...r.others];
      return (
        <>
          <Scene0 />
          {BOXES.map((b) => (
            <BoxG key={b.id} b={b} state={st(b)} />
          ))}
          {phase >= 1 &&
            all.map(({ b, iou: v }, k) => {
              const a = ease(stagger(seg(t, 0.25, 0.65), k, Math.max(1, all.length), 0.5));
              const cx = b.x + b.w / 2;
              const cy = b.y + b.h + 14;
              const over = v > IOU_TH;
              return (
                <g key={b.id} opacity={a * (phase === 2 && t > 0.85 && over ? 0.4 : 1)}>
                  <rect x={cx - 34} y={cy - 11} width={68} height={16} rx={8} fill={over ? C.bad : "#334155"} />
                  <Txt x={cx} y={cy + 1} size={10.5} anchor="middle" mono weight={700} color={over ? "#0f172a" : C.text}>
                    IoU {fmt(v)}
                  </Txt>
                </g>
              );
            })}
          <BoxList rowOf={sortRow} state={(b) => (t > 0.85 ? after.get(b.id)! : st(b))} strike={new Set([...lowScore, ...(t > 0.85 ? r.drop.map((d) => d.b.id) : [])])} />
        </>
      );
    },
  };
}

const IOU_A = BOXES[0];
const IOU_B = BOXES[1];
const IOU_I = inter(IOU_A, IOU_B)!;
const IOU_V = iou(IOU_A, IOU_B);

export const nmsScenes: Scene[] = [
  {
    dur: 4.5,
    title: bi("Đầu ra của bộ phát hiện", "Raw detector output"),
    caption: bi(
      "Mô hình phát hiện đối tượng trả về rất nhiều hộp chồng lấn lên nhau, mỗi hộp kèm một điểm tin cậy (score).",
      "An object detector returns many overlapping boxes, each with a confidence score.",
    ),
    draw: (t) => (
      <>
        <Scene0 />
        {BOXES.map((b, i) => (
          <BoxG key={b.id} b={b} state="idle" opacity={ease(stagger(t, i, BOXES.length, 0.6))} />
        ))}
        <BoxList rowOf={origRow} state={() => "idle"} t={seg(t, 0.4, 1)} />
      </>
    ),
  },
  {
    dur: 6.5,
    title: bi("IoU — đo độ chồng lấp", "IoU — measuring overlap"),
    caption: bi(
      "IoU = diện tích phần giao ÷ diện tích phần hợp. IoU = 1 khi hai hộp trùng khít, IoU = 0 khi không giao nhau.",
      "IoU = area of intersection ÷ area of union. IoU = 1 when two boxes match exactly, 0 when they don't overlap.",
    ),
    draw: (t, lang) => {
      const a = ease(seg(t, 0.2, 0.5));
      const u = ease(seg(t, 0.45, 0.75));
      return (
        <>
          <Scene0 />
          {BOXES.map((b) => (
            <BoxG key={b.id} b={b} state={b === IOU_A || b === IOU_B ? "focus" : "gone"} />
          ))}
          <rect x={IOU_A.x} y={IOU_A.y} width={IOU_A.w} height={IOU_A.h} fill={C.accent} opacity={0.18 * u} />
          <rect x={IOU_B.x} y={IOU_B.y} width={IOU_B.w} height={IOU_B.h} fill={C.accent} opacity={0.18 * u} />
          <rect x={IOU_I.x} y={IOU_I.y} width={IOU_I.w} height={IOU_I.h} fill={C.warn} opacity={0.45 * a} />
          <Panel x={420} y={52} w={202} h={150} />
          <Txt x={434} y={76} size={12} color={C.muted}>
            IoU(A, B)
          </Txt>
          <g opacity={a}>
            <rect x={434} y={88} width={14} height={14} fill={C.warn} opacity={0.7} rx={2} />
            <Txt x={456} y={100} size={12}>
              {lang === "vi" ? "giao" : "intersection"} = {Math.round(IOU_I.w * IOU_I.h)}
            </Txt>
          </g>
          <g opacity={u}>
            <rect x={434} y={112} width={14} height={14} fill={C.accent} opacity={0.5} rx={2} />
            <Txt x={456} y={124} size={12}>
              {lang === "vi" ? "hợp" : "union"} = {Math.round(area(IOU_A) + area(IOU_B) - IOU_I.w * IOU_I.h)}
            </Txt>
          </g>
          <Txt x={434} y={160} size={20} weight={700} color={C.warn} mono opacity={ease(seg(t, 0.7, 0.9))}>
            IoU = {fmt(IOU_V * ease(seg(t, 0.7, 1)))}
          </Txt>
          <Txt x={434} y={186} size={11} color={C.muted} opacity={ease(seg(t, 0.8, 1))}>
            {lang === "vi" ? `> ${IOU_TH} → cùng một đối tượng` : `> ${IOU_TH} → same object`}
          </Txt>
        </>
      );
    },
  },
  {
    dur: 5,
    title: bi("Lọc theo ngưỡng & sắp xếp", "Threshold & sort"),
    caption: bi(
      `Bỏ các hộp có score < ${SCORE_TH} (hộp F), rồi sắp xếp các hộp còn lại theo score giảm dần.`,
      `Discard boxes with score < ${SCORE_TH} (box F), then sort the remaining boxes by score, highest first.`,
    ),
    draw: (t) => {
      const m = ease(seg(t, 0.35, 0.9));
      const gone = t > 0.25;
      return (
        <>
          <Scene0 />
          {BOXES.map((b) => (
            <BoxG key={b.id} b={b} state={gone && b.s < SCORE_TH ? "gone" : "idle"} />
          ))}
          <BoxList
            rowOf={(b) => lerp(origRow(b), sortRow(b), m)}
            state={(b) => (gone && b.s < SCORE_TH ? "gone" : "idle")}
            strike={gone ? lowScore : new Set()}
          />
        </>
      );
    },
  },
  ...rounds.map((_, i) => nmsRoundScene(i)),
  {
    dur: 5,
    title: bi("Kết quả", "Result"),
    caption: bi(
      `Còn lại đúng ${rounds.length} hộp, mỗi đối tượng một hộp. NMS là bước hậu xử lý tiêu chuẩn của YOLO, Faster R-CNN, SSD…`,
      `Exactly ${rounds.length} boxes remain, one per object. NMS is the standard post-processing step in YOLO, Faster R-CNN, SSD…`,
    ),
    draw: (t, lang) => {
      const fin = stateAfter(rounds.length);
      const names = lang === "vi" ? ["mèo", "chó"] : ["cat", "dog"];
      return (
        <>
          <Scene0 />
          {rounds.map((r) => (
            <BoxG key={r.keep.id} b={r.keep} state="keep" label={`${names[r.keep.obj] ?? r.keep.id} ${r.keep.s.toFixed(2)}`} opacity={0.6 + 0.4 * ease(seg(t, 0, 0.3))} />
          ))}
          <BoxList rowOf={sortRow} state={(b) => fin.get(b.id)!} strike={new Set(BOXES.filter((b) => fin.get(b.id) === "gone").map((b) => b.id))} />
        </>
      );
    },
  },
];
