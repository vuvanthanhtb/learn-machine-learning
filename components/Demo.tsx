/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
"use client";

import type { ComponentType } from "react";
import { ActivationDemo, LevenshteinDemo, MetricsDemo, SlidingWindowDemo, WordFreqDemo } from "./demos/basics";
import { CosineDemo, GrayscaleDemo, IouNmsDemo, StackQueueDemo } from "./demos/structures";
import { CorrelationDemo, KnnDemo, NaiveBayesDemo, SpamNBDemo, StatisticsDemo } from "./demos/probability";
import { BiasVarianceDemo, OptimizerDemo, PcaDemo, TfidfDemo, TimeSeriesDemo, ZTestDemo } from "./demos/advanced";
import { ConvolutionDemo, GradientDescentDemo, KMeansDemo, LogisticDemo, NeuralNetDemo } from "./demos/ml";

const REGISTRY: Record<string, ComponentType> = {
  activation: ActivationDemo,
  metrics: MetricsDemo,
  "sliding-window": SlidingWindowDemo,
  "word-freq": WordFreqDemo,
  levenshtein: LevenshteinDemo,
  "iou-nms": IouNmsDemo,
  "stack-queue": StackQueueDemo,
  cosine: CosineDemo,
  grayscale: GrayscaleDemo,
  "naive-bayes": NaiveBayesDemo,
  statistics: StatisticsDemo,
  correlation: CorrelationDemo,
  "spam-nb": SpamNBDemo,
  knn: KnnDemo,
  "gradient-descent": GradientDescentDemo,
  logistic: LogisticDemo,
  kmeans: KMeansDemo,
  "neural-net": NeuralNetDemo,
  convolution: ConvolutionDemo,
  "z-test": ZTestDemo,
  pca: PcaDemo,
  "bias-variance": BiasVarianceDemo,
  optimizers: OptimizerDemo,
  "time-series": TimeSeriesDemo,
  tfidf: TfidfDemo,
};

export default function Demo({ name }: { name: string }) {
  const C = REGISTRY[name];
  if (!C) return <p className="text-rose-500">Demo &quot;{name}&quot; không tồn tại / not found.</p>;
  return <C />;
}
