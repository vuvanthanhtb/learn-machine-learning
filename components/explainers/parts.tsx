/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Thành phần SVG dùng chung cho các video giải thích.
import type { ReactNode } from "react";
import { C, type Bi } from "./anim";

export function Txt({ x, y, children, size = 13, color = C.text, anchor = "start", weight = 400, opacity = 1, mono = false }: {
  x: number;
  y: number;
  children: ReactNode;
  size?: number;
  color?: string;
  anchor?: "start" | "middle" | "end";
  weight?: number;
  opacity?: number;
  mono?: boolean;
}) {
  return (
    <text x={x} y={y} fontSize={size} fill={color} textAnchor={anchor} fontWeight={weight} opacity={opacity} style={mono ? { fontFamily: "var(--font-mono)" } : undefined}>
      {children}
    </text>
  );
}

export function Panel({ x, y, w, h, opacity = 1 }: { x: number; y: number; w: number; h: number; opacity?: number }) {
  return <rect x={x} y={y} width={w} height={h} rx={10} fill="#0f172a" stroke="#334155" opacity={opacity * 0.9} />;
}

export const bi = (vi: string, en: string): Bi => ({ vi, en });
