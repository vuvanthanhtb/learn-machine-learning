/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Danh sách cảnh của từng video giải thích, theo tên.
import type { Scene } from "./anim";
import { gradientDescentScenes, kmeansScenes, knnScenes } from "./ml";
import { convolutionScenes, nmsScenes } from "./vision";

export const explainerScenes: Record<string, Scene[]> = {
  kmeans: kmeansScenes,
  "gradient-descent": gradientDescentScenes,
  knn: knnScenes,
  convolution: convolutionScenes,
  nms: nmsScenes,
};
