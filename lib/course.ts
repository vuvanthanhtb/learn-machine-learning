/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Cấu trúc khóa học: Cấp độ → Module → Bài học.
// Mỗi bài học tương ứng một file markdown: content/<moduleSlug>/<lessonSlug>.md
// `sources` là tên các tài liệu gốc (PDF/notebook) trong thư mục documents/ mà bài học được biên soạn từ đó.

import { lessonEn, levelEn, moduleEn } from "./course-en";

export type Lesson = {
  slug: string;
  title: string;
  titleEn?: string;
  minutes: number;
  sources: string[];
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

// Tài liệu trong thư mục docs/ (khóa Data Science – Machine Learning – Deep Learning)
const D = "docs/Tài Liệu 1";
const ML = `${D}/Class-11-1/Data Science_Machine Learning course.pdf`;
const DL = `${D}/Class-DL-3/Deep Learning_Computer Vision.pdf`;
const MATH = `${D}/Class-Math-1/Essential Math for Data Science_Machine Learning_Deep Learning.pdf`;
const MATH_EX = `${D}/Class-Math-1/EssentialMath_exercises.pdf`;
const MATH_SOL = `${D}/Class-Math-1/EssentialMath_solution.pdf`;
const CHEAT = "docs/Tài liệu/CHEATSHEETS/super-cheatsheet-machine-learning.pdf";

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
            sources: [
              "20250602-M01W01 - [v2] Skills for AIO2025_[Slide_v2] Skills for AIO2025.pdf",
              "20250705-Logic Thinking and Problem Solving for DS_AI_logical_thinking_and_problem_solving_in_AI_v2.pdf",
              "20250726-Career Pathways in Data Science & AI_ Insights and Industry Case Stydies_Career-Pathways-in-Data-Science-and-AI-Insights-and-Industry-Case-Studies-v03.pdf",
            ],
          },
          {
            slug: "bien-kieu-du-lieu-re-nhanh",
            title: "Biến, kiểu dữ liệu & rẽ nhánh (Rule-based Chatbot)",
            minutes: 35,
            sources: [
              "20250604-M01W01 - [v4] Basic Python (Branching~Rule-based Chatbot)_Week 1 - Basic Python _ v4.pdf",
              "20250604-M01W01 - [v4] Basic Python (Branching~Rule-based Chatbot)_M01W01_Reading_Wed_v2.pdf",
              "20250623-variables-and-address.pdf",
            ],
          },
          {
            slug: "vong-lap-va-chuoi",
            title: "Vòng lặp & tiền xử lý văn bản",
            minutes: 35,
            sources: [
              "20250606-M01W01 - [v2] Loops in Python_M01W01Fri - Loops in Python_v4.pdf",
              "20250602-Self-Study_M01W01_M01W01 - Self-study_2.pdf",
            ],
          },
          {
            slug: "ham-activation-loss",
            title: "Hàm: Activation function, Loss function & F1-score",
            minutes: 45,
            demos: ["activation", "metrics"],
            sources: [
              "20250602-[GIAO BÀI TẬP] -MODULE 1 - Week 1_[Description]-Exercise-Activation-Functions.pdf",
              "20250608-M01W01 - TA-Exercise (activation functions)_[Slide]-Exercise-Activation-Functions.pdf",
            ],
          },
          {
            slug: "loi-thuong-gap-va-clean-code",
            title: "Lỗi thường gặp, PEP8 & Clean Code (SOLID)",
            minutes: 40,
            sources: [
              "20250602-Self-Study_M01W01_M01W01 - Self-study_1.pdf",
              "20250609-Study Guide _ Reading_M01W02_Reading_PEP8.pdf",
              "20250607-M01W01 - Coding Methodology_coding_methodology_in_python.pdf",
              "20250607-03_supplementary/part1_clean_code_basics.ipynb",
              "20250607-03_supplementary/part2_pythonic_code.ipynb",
              "20250607-03_supplementary/part3_general_principles.ipynb",
              "20250607-03_supplementary/part4_SOLID.ipynb",
            ],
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
            sources: [
              "20250610-List_[Slide]-List_V3.pdf",
              "20250611-Delving into List_M01W02_DataStructure_List_v4.pdf",
              "20250623-StudyGuide-Reading_ListApplications.pdf",
            ],
          },
          {
            slug: "dictionary-dem-tan-suat",
            title: "Dictionary & đếm tần suất từ",
            minutes: 30,
            demos: ["word-freq"],
            sources: [
              "20250630-Reading_StudyGuide_Dictionary_Applications.pdf",
              "20250609-[GIAO BÀI TẬP MODULE 1] WEEK 2_[Description]-Exercise-Word-Suggestion_v3.pdf",
            ],
          },
          {
            slug: "levenshtein-goi-y-tu",
            title: "Khoảng cách Levenshtein & hệ thống gợi ý từ",
            minutes: 40,
            demos: ["levenshtein"],
            sources: [
              "20250615-[v2] TA-Exercise (Word Suggestion)_[Slide]-Exercise-Word-Suggestion_v2.pdf",
              "20250707-StudyGuide_Reading_Spell_Checking.pdf",
            ],
          },
          {
            slug: "iou-nms-histogram",
            title: "IoU, Non-Maximum Suppression & Histogram",
            minutes: 45,
            demos: ["iou-nms"],
            sources: [
              "20250613-M01W02 - [v2] Advanced Data Structure (IoU, NMS, and Histogram)_AIO2025_AdvancedDataStructure_v2.pdf",
            ],
          },
          {
            slug: "stack-queue-tree",
            title: "Stack, Queue & Tree",
            minutes: 35,
            demos: ["stack-queue"],
            sources: [
              "20250620- OOP+Data Structure (Queue, Stack and Tree)_AIO2025_OOP+Tree+Data Structure_v2.pdf",
            ],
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
            sources: [
              "20250617-Classes and Objects_Classes and Objects_V2.pdf",
              "20250616-Reading.pdf",
              "20250707-StudyGuide_Reading_Common_Errors_OOP_Python.pdf",
            ],
          },
          {
            slug: "oop-pytorch",
            title: "OOP trong PyTorch: tự viết nn.Module",
            minutes: 40,
            sources: [
              "20250618-[v4] OOP (Custom PyTorch Class)_[Slide]-OOP_v5.pdf",
              "20250616-[GIAO BÀI TẬP MODULE 1] WEEK 3_[Description]_OOP_Exercise_v3.pdf",
              "20250622-Exercise (OOP).pdf",
            ],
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
            sources: [
              "20250614-Git&Github for Version Control_git_github_for_version_control_v03.pdf",
              "20250626-Unix_Linux_UnixLinux_for_Data_Science_v04.pdf",
            ],
          },
          {
            slug: "sql",
            title: "SQL: truy vấn dữ liệu quan hệ",
            minutes: 40,
            sources: [
              "20250605-M01W01 - [v2] Database - SQL (1)_AIO2025_SQL1_v2.pdf",
              "20250612-Database - SQL (2)_AIO2025_SQL2_v2.pdf",
              "20250619-Database - SQL (3)_AIO2025_SQL3_v3.pdf",
              "20250612-create.sql",
            ],
          },
          {
            slug: "nosql-mongodb",
            title: "NoSQL & MongoDB",
            minutes: 35,
            sources: [
              "20250703-Database - NoSQL (1)_[Slide]-NoSQL1_v2.pdf",
              "20250703-Database - NoSQL (1)_InstallationGuide_mongodb.pdf",
              "20250710-Database - NoSQL (2)_[Slide_v2]-NoSQL2.pdf",
              "20250717-Database - NoSQL (3)_AIO2025-NoSQL3.pdf",
            ],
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
            sources: [
              "20250701-Numpy cơ bản_Numpy_Array_v4.pdf",
              "20250630-Reading_StudyGuide_M01W01-Reading_Numpy.pdf",
              "20250630-Reading_StudyGuide_M02W01_Reading_Numpy_List.pdf",
            ],
          },
          {
            slug: "vector-ma-tran",
            title: "Vector, ma trận & phép nhân ma trận",
            minutes: 40,
            sources: [
              "20250702-Lập trình Numpy; 2D_3D Data_M02W01W_Numpy_Matrix_v6.pdf",
              "20250706-Exercise_[Description-V3]-Exercise-Numpy-Basic-Linear-Algebra.pdf",
            ],
          },
          {
            slug: "cosine-similarity",
            title: "Đo độ tương đồng bằng Cosine similarity",
            minutes: 35,
            demos: ["cosine"],
            sources: [
              "20250704-Đo mức độ tương đồng của dữ liệu dùng Cosine similarity_[Slide]-LinearAlgrebra_Applications_v6.pdf",
            ],
          },
          {
            slug: "xu-ly-anh-numpy",
            title: "Xử lý ảnh với NumPy: Grayscale & Background Subtraction",
            minutes: 40,
            demos: ["grayscale"],
            sources: [
              "20250707-background-subtraction.pdf",
              "20250630-[GIAO BÀI TẬP MODULE 2] WEEK 1_[Description-V2]-Exercise-Numpy.pdf",
            ],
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
            sources: [
              "20250708-Xác suất cơ bản_[Slide]-Basic-Probability.pdf",
              "20250709-Xác suất cơ bản và ứng dụng vào AI_M02W02-Wednesday_v3.pdf",
              "20250707-StudyGuide_Reading_M02W02 - Reading.pdf",
            ],
          },
          {
            slug: "naive-bayes-play-tennis",
            title: "Naive Bayes từ đầu: bài toán Play Tennis",
            minutes: 45,
            demos: ["naive-bayes"],
            sources: [
              "20250711-Phân loại dữ liệu dùng Naïve Bayes classifier_M02W02_Friday_v4.pdf",
              "20250707-[GIAO BÀI TẬP MODULE 2] WEEK 2_[Description]-Exercise-Probability.pdf",
              "20250713-Exercise_[Slide-V2]-Exercise-Probability.pdf",
            ],
          },
          {
            slug: "cac-bien-the-naive-bayes",
            title: "Gaussian, Multinomial, Bernoulli Naive Bayes",
            minutes: 40,
            sources: ["20250721-Reading&StudyGuide_M02W04_Reading_Bernoulli_Naive_Bayes_v3.pdf"],
          },
          {
            slug: "phan-phoi-xac-suat",
            title: "Biến ngẫu nhiên, phân phối xác suất & định lý giới hạn trung tâm",
            minutes: 45,
            sources: [MATH, MATH_EX, MATH_SOL],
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
            sources: [
              "20250715-Thống kê cơ bản_Slide-Basic-Statistic_v2.pdf",
              "20250716-Thống kê cơ bản và ứng dụng vào AI_AIO2025_Statistic_v2.pdf",
              "20250714-[GIAO BÀI TẬP MODULE 2] WEEK 3_[Description]-Statistic-Updated.pdf",
            ],
          },
          {
            slug: "tuong-quan",
            title: "Covariance & Correlation Coefficient",
            minutes: 35,
            demos: ["correlation"],
            sources: [
              "20250718-Ứng dụng Correlation Coefficient vào các bài toán thực tế_AIO2025_Correlation_v3.pdf",
              "20250720-TA-Exercise_[Slide]-Statistic_v2.pdf",
            ],
          },
          {
            slug: "pandas-eda",
            title: "Pandas, EDA & trực quan hóa dữ liệu",
            minutes: 45,
            sources: [
              "20250728-[GIAO BÀI TẬP MODULE 3] WEEK 1_[Description]-Exercise-Data-Visualization-and-Analysis.pdf",
              "20250719-Effective Data Presentation_ Slide Design & Storytelling for DS_AI_effective_data_presentations.pdf",
            ],
          },
          {
            slug: "kiem-dinh-gia-thuyet",
            title: "Kiểm định giả thuyết: Z-test & T-test",
            minutes: 45,
            demos: ["z-test"],
            sources: [MATH, ML, MATH_EX, MATH_SOL],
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
            sources: [
              "20250625Project 1.1_ Basic Web and Streamlit for Simple Deployment_[Description-v2]-Project-Streamlit-Tutorial.pdf",
              "20250625-Project 1.1_ Basic Web and Streamlit for Simple Deployment_[Slide-v2]-Project-Streamlit-Tutorial.pdf",
            ],
          },
          {
            slug: "phan-loai-van-ban",
            title: "Phân loại tin nhắn Spam với Naive Bayes",
            minutes: 45,
            demos: ["spam-nb"],
            sources: [
              "20250725-Project 2.2_ Đánh giá cảm xúc khách hàng từ các comment phản hồi_[Description]-Project-2.2-Text-Classification-Naive-Bayes-Vector-Database.pdf",
              "20250725-Project 2.2_ Đánh giá cảm xúc khách hàng từ các comment phản hồi_[Slide]-Project-2.2-Text-Classification-Naive-Bayes-Vector-Database.pdf",
            ],
          },
          {
            slug: "vector-database",
            title: "Embedding, Vector Database & tìm kiếm k-NN",
            minutes: 45,
            demos: ["knn"],
            sources: [
              "20250723-Project 2.1_ Vector database và ứng dụng trong AI_Project2.1_Description_v2.pdf",
              "20250723-[Slide_v2]-Project-2.1-Vector-Database.pdf",
            ],
          },
          {
            slug: "rag-chatbot",
            title: "Chatbot RAG cho tài liệu cá nhân",
            minutes: 45,
            sources: [
              "20250627-Project 1.2_ Tạo và triển khai một chatbot cho một chủ đề cá nhân_[Description-Updated]-Project-RAG-Chatbot.pdf",
              "20250627-Project 1.2_ Tạo và triển khai một chatbot cho một chủ đề cá nhân_[Slide]-Project-RAG-Chatbot.pdf",
            ],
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
            sources: [ML, CHEAT],
          },
          {
            slug: "tien-xu-ly-du-lieu",
            title: "Tiền xử lý dữ liệu & Pipeline trong scikit-learn",
            minutes: 50,
            sources: [ML, `${D}/Class-11-1/Scripts/regressor.py`, `${D}/Class-11-1/Scripts/classifier.py`],
          },
          {
            slug: "hoi-quy-tuyen-tinh",
            title: "Hồi quy tuyến tính & Gradient Descent",
            minutes: 50,
            demos: ["gradient-descent"],
            sources: [
              "20250704-Đo mức độ tương đồng của dữ liệu dùng Cosine similarity_[Slide]-LinearAlgrebra_Applications_v6.pdf",
              "20250630-[GIAO BÀI TẬP MODULE 2] WEEK 1_[Description-V2]-Exercise-Numpy.pdf",
            ],
          },
          {
            slug: "logistic-regression",
            title: "Logistic Regression & đánh giá mô hình phân loại",
            minutes: 45,
            demos: ["logistic"],
            sources: [
              "20250602-[GIAO BÀI TẬP] -MODULE 1 - Week 1_[Description]-Exercise-Activation-Functions.pdf",
              ML,
            ],
          },
          {
            slug: "svm-knn",
            title: "Support Vector Machine & K-Nearest Neighbours",
            minutes: 40,
            sources: [ML, CHEAT],
          },
          {
            slug: "cay-quyet-dinh-ensemble",
            title: "Cây quyết định, Random Forest & Boosting",
            minutes: 45,
            sources: [ML, CHEAT],
          },
          {
            slug: "danh-gia-chon-mo-hinh",
            title: "Đánh giá & lựa chọn mô hình: Bias–Variance, GridSearchCV, Regularization",
            minutes: 50,
            demos: ["bias-variance"],
            sources: [ML, `${D}/Class-11-1/Scripts/classifier.py`, CHEAT],
          },
          {
            slug: "kmeans",
            title: "Học không giám sát: K-Means",
            minutes: 35,
            demos: ["kmeans"],
            sources: [ML, CHEAT],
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
            sources: [ML, MATH],
          },
          {
            slug: "xu-ly-van-ban-tfidf",
            title: "NLP cổ điển: Bag of Words, N-grams, TF-IDF",
            minutes: 45,
            demos: ["tfidf"],
            sources: [ML, `${D}/Class-11-1/Scripts/job_cls.py`, `${D}/Class-11-1/Exercises/Ex4/word2vec.py`],
          },
          {
            slug: "du-bao-chuoi-thoi-gian",
            title: "Dự báo chuỗi thời gian: Recursive & Direct",
            minutes: 40,
            demos: ["time-series"],
            sources: [ML, `${D}/Class-11-1/Scripts/recursive_ts.py`, `${D}/Class-11-1/Scripts/direct_ts.py`],
          },
          {
            slug: "he-thong-goi-y",
            title: "Hệ thống gợi ý (Recommendation Systems)",
            minutes: 40,
            sources: [ML],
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
            sources: [
              "20250618-[v4] OOP (Custom PyTorch Class)_[Slide]-OOP_v5.pdf",
              "20250602-[GIAO BÀI TẬP] -MODULE 1 - Week 1_[Description]-Exercise-Activation-Functions.pdf",
              DL,
            ],
          },
          {
            slug: "toi-uu-hoa-huan-luyen",
            title: "Hàm loss, Gradient Descent & các optimizer",
            minutes: 45,
            demos: ["optimizers"],
            sources: [DL],
          },
          {
            slug: "pytorch-huan-luyen",
            title: "Huấn luyện mô hình với PyTorch: Dataset, DataLoader, Training loop",
            minutes: 50,
            sources: [
              DL,
              `${D}/Class-DL-3/scripts/dataset.py`,
              `${D}/Class-DL-3/scripts/train_cnn.py`,
              `${D}/Class-DL-3/Exercises/deeplearning_ex3.py`,
            ],
          },
          {
            slug: "cnn",
            title: "Mạng tích chập (CNN) cho thị giác máy tính",
            minutes: 45,
            demos: ["convolution"],
            sources: ["20250623-Online Office Hours_Office Hours-CV-AIO2025.pdf", DL, `${D}/Class-DL-3/scripts/models.py`],
          },
          {
            slug: "cnn-nang-cao",
            title: "Huấn luyện CNN hiệu quả: BatchNorm, khởi tạo trọng số, Transfer Learning, Augmentation",
            minutes: 45,
            sources: [DL],
          },
          {
            slug: "object-detection",
            title: "Object Detection: từ Sliding Window đến Faster R-CNN",
            minutes: 45,
            sources: [DL, `${D}/scripts/train_fasterrcnn.py`, `${D}/scripts/create_dataset_for_yolo_utralytics.py`],
          },
          {
            slug: "transformer-llm",
            title: "Attention, Transformer & LLM",
            minutes: 45,
            sources: [
              "20250627-Project 1.2_ Tạo và triển khai một chatbot cho một chủ đề cá nhân_[Description-Updated]-Project-RAG-Chatbot.pdf",
            ],
          },
          {
            slug: "mlops",
            title: "Đưa mô hình vào thực tế: MLOps",
            minutes: 35,
            sources: [],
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
