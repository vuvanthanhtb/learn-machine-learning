/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import ExplainerPlayer from "./explainers/Player";
import { explainerScenes } from "./explainers";

/** Video giải thích tự chạy, nhúng được trong bài học bằng khối ```explainer <tên>. */
export default function Explainer({ name }: { name: string }) {
  const scenes = explainerScenes[name];
  if (!scenes) return <p className="text-rose-500">Video &quot;{name}&quot; không tồn tại / not found.</p>;
  return <ExplainerPlayer scenes={scenes} title={name} />;
}
