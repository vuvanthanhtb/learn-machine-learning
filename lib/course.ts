/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Cấu trúc khóa học: Cấp độ → Module → Bài học.
// Mỗi bài học tương ứng một file markdown: content/<moduleSlug>/<lessonSlug>.md

import { lessonEn, levelEn, moduleEn } from "./course-en";

export type Lesson = {
  slug: string;
  title: string;
  titleEn?: string;
  minutes: number;
  demos?: string[];
};

export type Module = {
  slug: string;
  code: string;
  title: string;
  titleEn?: string;
  summary: string;
  summaryEn?: string;
  lessons: Lesson[];
};

export type Level = {
  id: string;
  name: string;
  nameEn?: string;
  tagline: string;
  taglineEn?: string;
  color: "emerald" | "sky" | "violet" | "rose";
  extension?: boolean;
  modules: Module[];
};

const rawLevels: Level[] = [
  {
    id: "co-ban",
    name: "Cơ bản",
    tagline: "Nền tảng lập trình Python cho AI",
    color: "emerald",
    modules: [
      {
        slug: "python-co-ban",
        code: "M01",
        title: "Khởi động & Python cơ bản",
        summary:
          "Tư duy giải quyết vấn đề, biến – rẽ nhánh – vòng lặp – hàm, và các bài tập đầu tiên về activation function, loss function, F1-score.",
        lessons: [
          {
            slug: "lo-trinh-va-tu-duy",
            title: "Lộ trình học AI & tư duy giải quyết vấn đề",
            minutes: 25,
          },
          {
            slug: "bien-kieu-du-lieu-re-nhanh",
            title: "Biến, kiểu dữ liệu & rẽ nhánh (Rule-based Chatbot)",
            minutes: 35,
          },
          {
            slug: "vong-lap-va-chuoi",
            title: "Vòng lặp & tiền xử lý văn bản",
            minutes: 35,
          },
          {
            slug: "ham-activation-loss",
            title: "Hàm: Activation function, Loss function & F1-score",
            minutes: 45,
            demos: ["activation", "metrics"],
          },
          {
            slug: "loi-thuong-gap-va-clean-code",
            title: "Lỗi thường gặp, PEP8 & Clean Code (SOLID)",
            minutes: 40,
          },
        ],
      },
      {
        slug: "cau-truc-du-lieu",
        code: "M02",
        title: "Cấu trúc dữ liệu cho AI",
        summary:
          "List, Dictionary, thuật toán cửa sổ trượt, Levenshtein (gợi ý từ), IoU – NMS trong Object Detection, Stack – Queue – Tree.",
        lessons: [
          {
            slug: "list-va-cua-so-truot",
            title: "List & bài toán cửa sổ trượt",
            minutes: 35,
            demos: ["sliding-window"],
          },
          {
            slug: "dictionary-dem-tan-suat",
            title: "Dictionary & đếm tần suất từ",
            minutes: 30,
            demos: ["word-freq"],
          },
          {
            slug: "levenshtein-goi-y-tu",
            title: "Khoảng cách Levenshtein & hệ thống gợi ý từ",
            minutes: 40,
            demos: ["levenshtein"],
          },
          {
            slug: "iou-nms-histogram",
            title: "IoU, Non-Maximum Suppression & Histogram",
            minutes: 45,
            demos: ["iou-nms"],
          },
          {
            slug: "stack-queue-tree",
            title: "Stack, Queue & Tree",
            minutes: 35,
            demos: ["stack-queue"],
          },
        ],
      },
      {
        slug: "oop",
        code: "M03",
        title: "Lập trình hướng đối tượng",
        summary:
          "Class & Object, đóng gói – kế thừa – đa hình – trừu tượng, và cách PyTorch dùng OOP để định nghĩa layer/model.",
        lessons: [
          {
            slug: "class-va-object",
            title: "Class, Object & bốn tính chất của OOP",
            minutes: 40,
          },
          {
            slug: "oop-pytorch",
            title: "OOP trong PyTorch: tự viết nn.Module",
            minutes: 40,
          },
        ],
      },
      {
        slug: "cong-cu",
        code: "M04",
        title: "Công cụ của kỹ sư AI",
        summary: "Git & GitHub, Unix/Linux, SQL và NoSQL (MongoDB) – bộ công cụ làm việc hằng ngày với dữ liệu và mã nguồn.",
        lessons: [
          {
            slug: "git-linux",
            title: "Git, GitHub & Unix/Linux cho Data Science",
            minutes: 35,
          },
          {
            slug: "sql",
            title: "SQL: truy vấn dữ liệu quan hệ",
            minutes: 40,
          },
          {
            slug: "nosql-mongodb",
            title: "NoSQL & MongoDB",
            minutes: 35,
          },
        ],
      },
    ],
  },
  {
    id: "trung-cap",
    name: "Trung cấp",
    tagline: "Toán cho Machine Learning",
    color: "sky",
    modules: [
      {
        slug: "numpy-dai-so-tuyen-tinh",
        code: "M05",
        title: "NumPy & Đại số tuyến tính",
        summary:
          "Mảng nhiều chiều, vector – ma trận, tích vô hướng, Cosine similarity, xử lý ảnh với ma trận (grayscale, background subtraction).",
        lessons: [
          {
            slug: "numpy-co-ban",
            title: "NumPy cơ bản: mảng, indexing & broadcasting",
            minutes: 40,
          },
          {
            slug: "vector-ma-tran",
            title: "Vector, ma trận & phép nhân ma trận",
            minutes: 40,
          },
          {
            slug: "cosine-similarity",
            title: "Đo độ tương đồng bằng Cosine similarity",
            minutes: 35,
            demos: ["cosine"],
          },
          {
            slug: "xu-ly-anh-numpy",
            title: "Xử lý ảnh với NumPy: Grayscale & Background Subtraction",
            minutes: 40,
            demos: ["grayscale"],
          },
        ],
      },
      {
        slug: "xac-suat-naive-bayes",
        code: "M06",
        title: "Xác suất & Naive Bayes",
        summary:
          "Xác suất có điều kiện, định lý Bayes, Naive Bayes (Categorical, Gaussian, Multinomial, Bernoulli), các phân phối thông dụng và định lý giới hạn trung tâm.",
        lessons: [
          {
            slug: "xac-suat-co-ban",
            title: "Xác suất cơ bản & định lý Bayes",
            minutes: 40,
          },
          {
            slug: "naive-bayes-play-tennis",
            title: "Naive Bayes từ đầu: bài toán Play Tennis",
            minutes: 45,
            demos: ["naive-bayes"],
          },
          {
            slug: "cac-bien-the-naive-bayes",
            title: "Gaussian, Multinomial, Bernoulli Naive Bayes",
            minutes: 40,
          },
          {
            slug: "phan-phoi-xac-suat",
            title: "Biến ngẫu nhiên, phân phối xác suất & định lý giới hạn trung tâm",
            minutes: 45,
          },
        ],
      },
      {
        slug: "thong-ke",
        code: "M07",
        title: "Thống kê & Phân tích dữ liệu",
        summary:
          "Thống kê mô tả, hiệp phương sai và hệ số tương quan, Pandas – EDA – trực quan hóa, và kiểm định giả thuyết (Z-test, T-test).",
        lessons: [
          {
            slug: "thong-ke-mo-ta",
            title: "Thống kê mô tả: mean, median, variance, std",
            minutes: 35,
            demos: ["statistics"],
          },
          {
            slug: "tuong-quan",
            title: "Covariance & Correlation Coefficient",
            minutes: 35,
            demos: ["correlation"],
          },
          {
            slug: "pandas-eda",
            title: "Pandas, EDA & trực quan hóa dữ liệu",
            minutes: 45,
          },
          {
            slug: "kiem-dinh-gia-thuyet",
            title: "Kiểm định giả thuyết: Z-test & T-test",
            minutes: 45,
            demos: ["z-test"],
          },
        ],
      },
    ],
  },
  {
    id: "nang-cao",
    name: "Nâng cao",
    tagline: "Dự án AI ứng dụng",
    color: "violet",
    modules: [
      {
        slug: "du-an-ai",
        code: "M08",
        title: "Dự án: Từ mô hình đến sản phẩm",
        summary:
          "Triển khai với Streamlit, phân loại văn bản bằng Naive Bayes, Vector Database (FAISS, pgvector) và Chatbot RAG.",
        lessons: [
          {
            slug: "streamlit-deploy",
            title: "Triển khai ứng dụng AI với Streamlit",
            minutes: 35,
          },
          {
            slug: "phan-loai-van-ban",
            title: "Phân loại tin nhắn Spam với Naive Bayes",
            minutes: 45,
            demos: ["spam-nb"],
          },
          {
            slug: "vector-database",
            title: "Embedding, Vector Database & tìm kiếm k-NN",
            minutes: 45,
            demos: ["knn"],
          },
          {
            slug: "rag-chatbot",
            title: "Chatbot RAG cho tài liệu cá nhân",
            minutes: 45,
          },
        ],
      },
    ],
  },
  {
    id: "chuyen-sau",
    name: "Chuyên sâu",
    tagline: "Machine Learning & Deep Learning",
    color: "rose",
    modules: [
      {
        slug: "machine-learning",
        code: "M09",
        title: "Machine Learning cổ điển",
        summary:
          "Quy trình ML, tiền xử lý dữ liệu, hồi quy tuyến tính, Logistic Regression, SVM & KNN, cây quyết định & Random Forest, đánh giá – chọn mô hình, K-Means.",
        lessons: [
          {
            slug: "tong-quan-ml",
            title: "Tổng quan Machine Learning & quy trình 7 bước",
            minutes: 40,
          },
          {
            slug: "tien-xu-ly-du-lieu",
            title: "Tiền xử lý dữ liệu & Pipeline trong scikit-learn",
            minutes: 50,
          },
          {
            slug: "hoi-quy-tuyen-tinh",
            title: "Hồi quy tuyến tính & Gradient Descent",
            minutes: 50,
            demos: ["gradient-descent"],
          },
          {
            slug: "logistic-regression",
            title: "Logistic Regression & đánh giá mô hình phân loại",
            minutes: 45,
            demos: ["logistic"],
          },
          {
            slug: "svm-knn",
            title: "Support Vector Machine & K-Nearest Neighbours",
            minutes: 40,
          },
          {
            slug: "cay-quyet-dinh-ensemble",
            title: "Cây quyết định, Random Forest & Boosting",
            minutes: 45,
          },
          {
            slug: "danh-gia-chon-mo-hinh",
            title: "Đánh giá & lựa chọn mô hình: Bias–Variance, GridSearchCV, Regularization",
            minutes: 50,
            demos: ["bias-variance"],
          },
          {
            slug: "kmeans",
            title: "Học không giám sát: K-Means",
            minutes: 35,
            demos: ["kmeans"],
          },
        ],
      },
      {
        slug: "ml-ung-dung",
        code: "M10",
        title: "Giảm chiều & ML ứng dụng",
        summary:
          "Feature selection & PCA, xử lý ngôn ngữ tự nhiên với Bag of Words – TF-IDF, dự báo chuỗi thời gian và hệ thống gợi ý.",
        lessons: [
          {
            slug: "giam-chieu-pca",
            title: "Giảm chiều dữ liệu: Feature Selection & PCA",
            minutes: 45,
            demos: ["pca"],
          },
          {
            slug: "xu-ly-van-ban-tfidf",
            title: "NLP cổ điển: Bag of Words, N-grams, TF-IDF",
            minutes: 45,
            demos: ["tfidf"],
          },
          {
            slug: "du-bao-chuoi-thoi-gian",
            title: "Dự báo chuỗi thời gian: Recursive & Direct",
            minutes: 40,
            demos: ["time-series"],
          },
          {
            slug: "he-thong-goi-y",
            title: "Hệ thống gợi ý (Recommendation Systems)",
            minutes: 40,
          },
        ],
      },
      {
        slug: "deep-learning",
        code: "M11",
        title: "Deep Learning & Computer Vision",
        summary:
          "Mạng nơ-ron & lan truyền ngược, optimizer, quy trình huấn luyện PyTorch, CNN và các kiến trúc kinh điển, Object Detection, Transformer & MLOps.",
        lessons: [
          {
            slug: "mlp-backprop",
            title: "Mạng nơ-ron (MLP) & lan truyền ngược",
            minutes: 50,
            demos: ["neural-net"],
          },
          {
            slug: "toi-uu-hoa-huan-luyen",
            title: "Hàm loss, Gradient Descent & các optimizer",
            minutes: 45,
            demos: ["optimizers"],
          },
          {
            slug: "pytorch-huan-luyen",
            title: "Huấn luyện mô hình với PyTorch: Dataset, DataLoader, Training loop",
            minutes: 50,
          },
          {
            slug: "cnn",
            title: "Mạng tích chập (CNN) cho thị giác máy tính",
            minutes: 45,
            demos: ["convolution"],
          },
          {
            slug: "cnn-nang-cao",
            title: "Huấn luyện CNN hiệu quả: BatchNorm, khởi tạo trọng số, Transfer Learning, Augmentation",
            minutes: 45,
          },
          {
            slug: "object-detection",
            title: "Object Detection: từ Sliding Window đến Faster R-CNN",
            minutes: 45,
          },
          {
            slug: "transformer-llm",
            title: "Attention, Transformer & LLM",
            minutes: 45,
          },
          {
            slug: "mlops",
            title: "Đưa mô hình vào thực tế: MLOps",
            minutes: 35,
          },
        ],
      },
    ],
  },
];

// Gắn bản dịch tiếng Anh vào dữ liệu khóa học (attach English translations)
export const levels: Level[] = rawLevels.map((lv) => ({
  ...lv,
  nameEn: levelEn[lv.id]?.name ?? lv.name,
  taglineEn: levelEn[lv.id]?.tagline ?? lv.tagline,
  modules: lv.modules.map((m) => ({
    ...m,
    titleEn: moduleEn[m.slug]?.title ?? m.title,
    summaryEn: moduleEn[m.slug]?.summary ?? m.summary,
    lessons: m.lessons.map((l) => ({ ...l, titleEn: lessonEn[l.slug] ?? l.title })),
  })),
}));

export type FlatLesson = Lesson & {
  module: Module;
  level: Level;
  index: number;
  href: string;
};

export const flatLessons: FlatLesson[] = (() => {
  const out: FlatLesson[] = [];
  for (const level of levels)
    for (const module of level.modules)
      for (const lesson of module.lessons)
        out.push({ ...lesson, module, level, index: out.length, href: `/learn/${module.slug}/${lesson.slug}` });
  return out;
})();

export const allModules = levels.flatMap((l) => l.modules.map((m) => ({ ...m, level: l })));

export function findLesson(moduleSlug: string, lessonSlug: string) {
  return flatLessons.find((l) => l.module.slug === moduleSlug && l.slug === lessonSlug);
}

export const totalMinutes = flatLessons.reduce((s, l) => s + l.minutes, 0);
