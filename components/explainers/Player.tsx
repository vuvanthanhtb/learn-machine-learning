/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { useLang } from "../lang";
import { clamp, fmtTime, H, W, type Scene } from "./anim";

const SPEEDS = [0.5, 1, 1.5, 2];

/** Trình phát video giải thích: các cảnh SVG tự chạy theo thời gian, có phụ đề và điều khiển như video. */
export default function ExplainerPlayer({ scenes, title }: { scenes: Scene[]; title?: string }) {
  const lang = useLang();
  const starts = useMemo(() => {
    const out: number[] = [];
    let s = 0;
    for (const sc of scenes) {
      out.push(s);
      s += sc.dur;
    }
    return out;
  }, [scenes]);
  const total = starts[starts.length - 1] + scenes[scenes.length - 1].dur;

  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const timeRef = useRef(0);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = ((now - last) / 1000) * speed;
      last = now;
      const nt = Math.min(total, timeRef.current + dt);
      timeRef.current = nt;
      setTime(nt);
      if (nt >= total) {
        setPlaying(false);
        return;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, total]);

  const seek = (t: number) => {
    const nt = clamp(t, 0, total);
    timeRef.current = nt;
    setTime(nt);
  };

  let idx = 0;
  for (let i = 0; i < starts.length; i++) if (time >= starts[i]) idx = i;
  const scene = scenes[idx];
  const local = clamp((time - starts[idx]) / scene.dur);
  const ended = time >= total;
  // Ảnh bìa: khi chưa phát, hiện khung hoàn chỉnh của bước đầu thay vì khung trống.
  const frameT = !playing && time === 0 ? 1 : local;

  const toggle = () => {
    if (ended) seek(0);
    setPlaying((p) => !p || ended);
  };
  const next = () => seek(idx < scenes.length - 1 ? starts[idx + 1] : total);
  const prev = () => seek(time - starts[idx] > 0.6 || idx === 0 ? starts[idx] : starts[idx - 1]);
  const fullscreen = () => {
    const el = boxRef.current;
    if (!el) return;
    if (document.fullscreenElement) void document.exitFullscreen();
    else void el.requestFullscreen?.();
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === " " || e.key === "k") toggle();
    else if (e.key === "ArrowRight") next();
    else if (e.key === "ArrowLeft") prev();
    else if (e.key === "f") fullscreen();
    else return;
    e.preventDefault();
  };

  const L = (vi: string, en: string) => (lang === "en" ? en : vi);

  return (
    <div
      ref={boxRef}
      tabIndex={0}
      onKeyDown={onKey}
      aria-label={title}
      className="explainer not-prose my-8 overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 text-slate-200 shadow-xl outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
    >
      <div className="explainer-stage relative aspect-video cursor-pointer select-none" onClick={toggle}>
        <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full" role="img" aria-label={scene.title[lang]}>
          <defs>
            <radialGradient id="exp-bg" cx="50%" cy="0%" r="90%">
              <stop offset="0%" stopColor="#1e1b4b" />
              <stop offset="100%" stopColor="#020617" />
            </radialGradient>
          </defs>
          <rect width={W} height={H} fill="url(#exp-bg)" />
          {scene.draw(frameT, lang)}
        </svg>

        {/* Nhãn bước */}
        <div className="pointer-events-none absolute top-2.5 left-3 flex items-center gap-2 text-[11px] sm:top-3 sm:left-4 sm:text-sm">
          <span className="rounded-md bg-indigo-600 px-2 py-0.5 font-bold text-white">
            {L("Bước", "Step")} {idx + 1}/{scenes.length}
          </span>
          <span key={idx} className="explainer-in font-semibold text-white drop-shadow">
            {scene.title[lang]}
          </span>
        </div>

        {/* Phụ đề */}
        <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-slate-950/95 via-slate-950/80 to-transparent px-4 pt-6 pb-2.5 sm:px-8 sm:pb-4">
          <p key={`${idx}-${lang}`} className="explainer-in mx-auto max-w-3xl text-center text-[11px] leading-snug text-slate-100 sm:text-base">
            {scene.caption[lang]}
          </p>
        </div>

        {/* Nút phát lớn */}
        {!playing && (
          <div className="absolute inset-0 grid place-items-center bg-slate-950/30">
            <span className="grid h-14 w-14 place-items-center rounded-full bg-white/90 text-2xl text-slate-900 shadow-lg transition hover:scale-105 sm:h-20 sm:w-20 sm:text-4xl">
              {ended ? "↻" : "▶"}
            </span>
          </div>
        )}
      </div>

      {/* Thanh điều khiển */}
      <div className="flex items-center gap-2 border-t border-slate-800 bg-slate-900 px-3 py-2 text-xs sm:gap-3 sm:text-sm">
        <CtrlBtn label={L("Bước trước", "Previous step")} onClick={prev}>
          ⏮
        </CtrlBtn>
        <CtrlBtn label={playing ? L("Tạm dừng", "Pause") : L("Phát", "Play")} onClick={toggle}>
          {playing ? "❚❚" : ended ? "↻" : "▶"}
        </CtrlBtn>
        <CtrlBtn label={L("Bước sau", "Next step")} onClick={next}>
          ⏭
        </CtrlBtn>

        <div className="flex h-6 flex-1 items-center gap-0.5">
          {scenes.map((s, i) => {
            const fill = i < idx ? 1 : i > idx ? 0 : local;
            return (
              <button
                key={i}
                type="button"
                title={s.title[lang]}
                aria-label={`${L("Bước", "Step")} ${i + 1}: ${s.title[lang]}`}
                onClick={(e) => {
                  const r = e.currentTarget.getBoundingClientRect();
                  seek(starts[i] + clamp((e.clientX - r.left) / r.width) * s.dur);
                }}
                style={{ flexGrow: s.dur }}
                className="group relative h-full basis-0"
              >
                <span className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 overflow-hidden rounded-full bg-slate-700 transition-all group-hover:h-2.5">
                  <span className="block h-full bg-indigo-400" style={{ width: `${fill * 100}%` }} />
                </span>
              </button>
            );
          })}
        </div>

        <span className="hidden font-mono text-slate-400 tabular-nums sm:inline">
          {fmtTime(time)} / {fmtTime(total)}
        </span>
        <button
          type="button"
          onClick={() => setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length])}
          className="w-11 rounded-md border border-slate-700 py-0.5 font-mono text-xs text-slate-300 hover:bg-slate-800"
          title={L("Tốc độ phát", "Playback speed")}
        >
          {speed}×
        </button>
        <CtrlBtn label={L("Toàn màn hình", "Fullscreen")} onClick={fullscreen}>
          ⛶
        </CtrlBtn>
      </div>
    </div>
  );
}

function CtrlBtn({ children, label, onClick }: { children: React.ReactNode; label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={label}
      aria-label={label}
      className="grid h-8 w-8 shrink-0 place-items-center rounded-md text-slate-200 hover:bg-slate-800"
    >
      {children}
    </button>
  );
}
