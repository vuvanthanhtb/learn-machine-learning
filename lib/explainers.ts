/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import { flatLessons, type FlatLesson } from "./course";
import { explainerScenes } from "@/components/explainers";
import { totalDuration } from "@/components/explainers/anim";

type Info = { name: string; icon: string; vi: string; en: string; descVi: string; descEn: string; lesson: [string, string] };

const info: Info[] = [
  {
    name: "kmeans",
    icon: "⁂",
    vi: "K-Means phân cụm như thế nào?",
    en: "How K-Means clusters data",
    descVi: "Khởi tạo tâm, gán điểm, cập nhật tâm và lặp tới khi hội tụ.",
    descEn: "Initialise centroids, assign points, update centroids, repeat until convergence.",
    lesson: ["machine-learning", "kmeans"],
  },
  {
    name: "gradient-descent",
    icon: "↘",
    vi: "Gradient Descent từng bước",
    en: "Gradient descent, step by step",
    descVi: "Từ sai số, gradient đến từng bước cập nhật w, b của hồi quy tuyến tính.",
    descEn: "From errors and gradients to each w, b update in linear regression.",
    lesson: ["machine-learning", "hoi-quy-tuyen-tinh"],
  },
  {
    name: "knn",
    icon: "⌖",
    vi: "k-NN phân loại một điểm mới",
    en: "How k-NN classifies a new point",
    descVi: "Tính khoảng cách, chọn k láng giềng, bỏ phiếu và ảnh hưởng của k.",
    descEn: "Distances, the k nearest neighbours, majority vote and the effect of k.",
    lesson: ["machine-learning", "svm-knn"],
  },
  {
    name: "convolution",
    icon: "⊞",
    vi: "Phép tích chập trong CNN",
    en: "Convolution in a CNN",
    descVi: "Kernel trượt trên ảnh, nhân – cộng và tạo bản đồ đặc trưng phát hiện cạnh.",
    descEn: "A kernel slides over an image, multiplies, adds and builds an edge feature map.",
    lesson: ["deep-learning", "cnn"],
  },
  {
    name: "nms",
    icon: "▣",
    vi: "IoU & Non-Maximum Suppression",
    en: "IoU & non-maximum suppression",
    descVi: "Đo độ chồng lấp và loại hộp trùng để mỗi đối tượng chỉ còn một hộp.",
    descEn: "Measure overlap and drop duplicate boxes so each object keeps one box.",
    lesson: ["cau-truc-du-lieu", "iou-nms-histogram"],
  },
];

export type ExplainerMeta = Omit<Info, "lesson"> & { lesson: FlatLesson; steps: number; seconds: number };

export const explainerList: ExplainerMeta[] = info.map((e) => {
  const lesson = flatLessons.find((l) => l.module.slug === e.lesson[0] && l.slug === e.lesson[1]);
  if (!lesson) throw new Error(`Explainer ${e.name}: lesson ${e.lesson.join("/")} not found`);
  const scenes = explainerScenes[e.name];
  return { ...e, lesson, steps: scenes.length, seconds: Math.round(totalDuration(scenes)) };
});
