/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Ảnh thu nhỏ của video: khung hình cuối, render tĩnh phía server cho cả hai ngôn ngữ.
import T from "../T";
import { explainerScenes } from ".";
import { fmtTime, H, W, type Lang } from "./anim";

export default function Thumb({ name, seconds }: { name: string; seconds: number }) {
  const scenes = explainerScenes[name];
  const last = scenes[scenes.length - 1];
  const frame = (lang: Lang) => (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-full w-full" aria-hidden>
      <rect width={W} height={H} fill="#0b1024" />
      {last.draw(1, lang)}
    </svg>
  );
  return (
    <div className="relative aspect-video overflow-hidden bg-slate-950">
      <div className="absolute inset-0 [&>div]:h-full">
        <T block vi={frame("vi")} en={frame("en")} />
      </div>
      <div className="absolute inset-0 grid place-items-center bg-slate-950/25 transition group-hover:bg-slate-950/10">
        <span className="grid h-12 w-12 place-items-center rounded-full bg-white/90 text-lg text-slate-900 shadow-lg transition group-hover:scale-110">
          ▶
        </span>
      </div>
      <span className="absolute right-2 bottom-2 rounded bg-slate-950/85 px-1.5 py-0.5 font-mono text-[11px] text-white">
        {fmtTime(seconds)}
      </span>
    </div>
  );
}
