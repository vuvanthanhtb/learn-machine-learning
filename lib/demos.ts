/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
import { flatLessons } from "./course";

export const demoInfo: Record<string, { vi: string; en: string; descVi: string; descEn: string; icon: string }> = {
  activation: { icon: "∿", vi: "Hàm kích hoạt", en: "Activation functions", descVi: "Sigmoid, tanh, ReLU, Leaky ReLU, ELU và đạo hàm.", descEn: "Sigmoid, tanh, ReLU, Leaky ReLU, ELU and their derivatives." },
  metrics: { icon: "◎", vi: "F1-score & Loss", en: "F1-score & loss", descVi: "Precision, Recall, F1 và MAE/MSE/RMSE.", descEn: "Precision, recall, F1 and MAE/MSE/RMSE." },
  "sliding-window": { icon: "▭", vi: "Cửa sổ trượt", en: "Sliding window", descVi: "Tìm max trong từng cửa sổ kích thước k.", descEn: "Find the max in every window of size k." },
  "word-freq": { icon: "#", vi: "Đếm tần suất", en: "Frequency count", descVi: "Dictionary đếm từ và ký tự.", descEn: "Dictionary word and character counts." },
  levenshtein: { icon: "⇄", vi: "Levenshtein", en: "Levenshtein", descVi: "Bảng quy hoạch động khoảng cách chỉnh sửa.", descEn: "Edit-distance dynamic-programming table." },
  "iou-nms": { icon: "▣", vi: "IoU & NMS", en: "IoU & NMS", descVi: "Độ chồng lấp hộp và loại bỏ hộp trùng.", descEn: "Box overlap and duplicate suppression." },
  "stack-queue": { icon: "≣", vi: "Stack & Queue", en: "Stack & Queue", descVi: "LIFO và FIFO trực quan.", descEn: "LIFO vs FIFO, visualised." },
  cosine: { icon: "∠", vi: "Cosine similarity", en: "Cosine similarity", descVi: "Kéo hai vector, xem góc và cosine.", descEn: "Drag two vectors, see the angle and cosine." },
  grayscale: { icon: "◐", vi: "Ảnh xám", en: "Grayscale", descVi: "Lightness, Average, Luminosity trên ảnh thật.", descEn: "Lightness, average, luminosity on real images." },
  "naive-bayes": { icon: "☀", vi: "Naive Bayes – Tennis", en: "Naive Bayes – Tennis", descVi: "Tính xác suất hậu nghiệm từng bước.", descEn: "Step-by-step posterior computation." },
  statistics: { icon: "μ", vi: "Thống kê mô tả", en: "Descriptive stats", descVi: "Mean, median, mode, variance, histogram.", descEn: "Mean, median, mode, variance, histogram." },
  correlation: { icon: "ρ", vi: "Tương quan", en: "Correlation", descVi: "Covariance, Pearson r và điểm ngoại lai.", descEn: "Covariance, Pearson r and outliers." },
  "spam-nb": { icon: "✉", vi: "Lọc spam", en: "Spam filter", descVi: "Multinomial Naive Bayes trên tin nhắn.", descEn: "Multinomial Naive Bayes on SMS." },
  knn: { icon: "⌖", vi: "k-NN / Vector search", en: "k-NN / vector search", descVi: "Tìm láng giềng gần nhất với L2 / cosine.", descEn: "Nearest neighbours with L2 / cosine." },
  "gradient-descent": { icon: "↘", vi: "Gradient Descent", en: "Gradient descent", descVi: "Huấn luyện hồi quy tuyến tính, xem mặt loss.", descEn: "Train linear regression over the loss surface." },
  logistic: { icon: "σ", vi: "Logistic Regression", en: "Logistic regression", descVi: "Biên quyết định, ma trận nhầm lẫn, ngưỡng.", descEn: "Decision boundary, confusion matrix, threshold." },
  kmeans: { icon: "⁂", vi: "K-Means", en: "K-Means", descVi: "Phân cụm từng bước.", descEn: "Clustering step by step." },
  "neural-net": { icon: "⊛", vi: "Mạng nơ-ron", en: "Neural network", descVi: "Backprop giải XOR ngay trên trình duyệt.", descEn: "Backprop solving XOR in the browser." },
  convolution: { icon: "⊞", vi: "Tích chập 2D", en: "2D convolution", descVi: "Kernel Sobel, blur, sharpen.", descEn: "Sobel, blur and sharpen kernels." },
  "z-test": { icon: "Z", vi: "Kiểm định Z", en: "Z-test", descVi: "Miền bác bỏ, giá trị tới hạn và p-value.", descEn: "Rejection region, critical value and p-value." },
  pca: { icon: "⤢", vi: "PCA", en: "PCA", descVi: "Vector riêng, phương sai giữ lại, chiếu xuống 1D.", descEn: "Eigenvectors, explained variance, projecting to 1D." },
  "bias-variance": { icon: "⌇", vi: "Bias – Variance", en: "Bias – variance", descVi: "Hồi quy đa thức, underfit/overfit và Ridge.", descEn: "Polynomial regression, under/overfitting and ridge." },
  optimizers: { icon: "⇝", vi: "Optimizer", en: "Optimizers", descVi: "SGD, Momentum, RMSProp, Adam trên mặt loss.", descEn: "SGD, Momentum, RMSProp, Adam on a loss surface." },
  "time-series": { icon: "〽", vi: "Chuỗi thời gian", en: "Time series", descVi: "Dự báo CO₂ một bước và đệ quy nhiều bước.", descEn: "One-step and recursive CO₂ forecasting." },
  tfidf: { icon: "¶", vi: "BoW & TF-IDF", en: "BoW & TF-IDF", descVi: "Biến văn bản thành vector đặc trưng.", descEn: "Turn text into feature vectors." },
};

export const demoList = flatLessons.flatMap((l) => (l.demos ?? []).map((d) => ({ name: d, lesson: l, ...demoInfo[d] })));
