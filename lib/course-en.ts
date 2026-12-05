/*
 * learn-machine-learning
 * Copyright (c) 2026 Vũ Văn Thanh
 * Licensed under the MIT License. See LICENSE file in the project root.
 */
// Bản dịch tiếng Anh cho tiêu đề cấp độ / module / bài học (English titles).
export const levelEn: Record<string, { name: string; tagline: string }> = {
  "co-ban": { name: "Fundamentals", tagline: "Python programming foundations for AI" },
  "trung-cap": { name: "Intermediate", tagline: "Mathematics for Machine Learning" },
  "nang-cao": { name: "Advanced", tagline: "Applied AI projects" },
  "chuyen-sau": { name: "Expert", tagline: "Machine Learning & Deep Learning" },
};

export const moduleEn: Record<string, { title: string; summary: string }> = {
  "python-co-ban": {
    title: "Getting started & Python basics",
    summary:
      "Problem-solving mindset, variables – branching – loops – functions, and first exercises on activation functions, loss functions and F1-score.",
  },
  "cau-truc-du-lieu": {
    title: "Data structures for AI",
    summary:
      "Lists, dictionaries, sliding windows, Levenshtein distance (word suggestion), IoU – NMS in object detection, Stack – Queue – Tree.",
  },
  oop: {
    title: "Object-oriented programming",
    summary: "Classes & objects, encapsulation – inheritance – polymorphism – abstraction, and how PyTorch uses OOP for layers and models.",
  },
  "cong-cu": {
    title: "The AI engineer's toolbox",
    summary: "Git & GitHub, Unix/Linux, SQL and NoSQL (MongoDB) – everyday tools for working with code and data.",
  },
  "numpy-dai-so-tuyen-tinh": {
    title: "NumPy & Linear algebra",
    summary:
      "N-dimensional arrays, vectors and matrices, dot products, cosine similarity, image processing with matrices (grayscale, background subtraction).",
  },
  "xac-suat-naive-bayes": {
    title: "Probability & Naive Bayes",
    summary:
      "Conditional probability, Bayes' theorem, Naive Bayes (Categorical, Gaussian, Multinomial, Bernoulli), common distributions and the central limit theorem.",
  },
  "thong-ke": {
    title: "Statistics & Data analysis",
    summary:
      "Descriptive statistics, covariance and correlation, Pandas – EDA – visualization, and hypothesis testing (Z-test, T-test).",
  },
  "du-an-ai": {
    title: "Projects: from model to product",
    summary: "Deploying with Streamlit, text classification with Naive Bayes, vector databases (FAISS, pgvector) and a RAG chatbot.",
  },
  "machine-learning": {
    title: "Classical Machine Learning",
    summary:
      "The ML workflow, data preprocessing, linear regression, logistic regression, SVM & KNN, decision trees & random forests, model evaluation and selection, K-Means.",
  },
  "ml-ung-dung": {
    title: "Dimensionality reduction & applied ML",
    summary: "Feature selection & PCA, classical NLP with bag of words – TF-IDF, time-series forecasting and recommendation systems.",
  },
  "deep-learning": {
    title: "Deep Learning & Computer Vision",
    summary:
      "Neural networks & backpropagation, optimizers, the PyTorch training workflow, CNNs and classic architectures, object detection, Transformers & MLOps.",
  },
};

export const lessonEn: Record<string, string> = {
  "lo-trinh-va-tu-duy": "The AI learning path & problem-solving mindset",
  "bien-kieu-du-lieu-re-nhanh": "Variables, data types & branching (rule-based chatbot)",
  "vong-lap-va-chuoi": "Loops & text preprocessing",
  "ham-activation-loss": "Functions: activation functions, loss functions & F1-score",
  "loi-thuong-gap-va-clean-code": "Common errors, PEP8 & clean code (SOLID)",
  "list-va-cua-so-truot": "Lists & the sliding-window problem",
  "dictionary-dem-tan-suat": "Dictionaries & word frequency",
  "levenshtein-goi-y-tu": "Levenshtein distance & word suggestion",
  "iou-nms-histogram": "IoU, Non-Maximum Suppression & histograms",
  "stack-queue-tree": "Stack, Queue & Tree",
  "class-va-object": "Classes, objects & the four pillars of OOP",
  "oop-pytorch": "OOP in PyTorch: writing your own nn.Module",
  "git-linux": "Git, GitHub & Unix/Linux for data science",
  sql: "SQL: querying relational data",
  "nosql-mongodb": "NoSQL & MongoDB",
  "numpy-co-ban": "NumPy basics: arrays, indexing & broadcasting",
  "vector-ma-tran": "Vectors, matrices & matrix multiplication",
  "cosine-similarity": "Measuring similarity with cosine similarity",
  "xu-ly-anh-numpy": "Image processing with NumPy: grayscale & background subtraction",
  "xac-suat-co-ban": "Probability basics & Bayes' theorem",
  "naive-bayes-play-tennis": "Naive Bayes from scratch: the Play Tennis problem",
  "cac-bien-the-naive-bayes": "Gaussian, Multinomial & Bernoulli Naive Bayes",
  "thong-ke-mo-ta": "Descriptive statistics: mean, median, variance, std",
  "tuong-quan": "Covariance & correlation coefficient",
  "pandas-eda": "Pandas, EDA & data visualization",
  "streamlit-deploy": "Deploying AI apps with Streamlit",
  "phan-loai-van-ban": "Spam classification with Naive Bayes",
  "vector-database": "Embeddings, vector databases & k-NN search",
  "rag-chatbot": "A RAG chatbot for your own documents",
  "hoi-quy-tuyen-tinh": "Linear regression & gradient descent",
  "logistic-regression": "Logistic regression & evaluating classifiers",
  "cay-quyet-dinh-ensemble": "Decision trees, random forests & boosting",
  kmeans: "Unsupervised learning: K-Means",
  "mlp-backprop": "Neural networks (MLP) & backpropagation",
  cnn: "Convolutional neural networks for computer vision",
  "transformer-llm": "Attention, Transformers & LLMs",
  mlops: "Taking models to production: MLOps",
  "phan-phoi-xac-suat": "Random variables, probability distributions & the central limit theorem",
  "kiem-dinh-gia-thuyet": "Hypothesis testing: Z-test & T-test",
  "tong-quan-ml": "Machine Learning overview & the 7-step workflow",
  "tien-xu-ly-du-lieu": "Data preprocessing & pipelines in scikit-learn",
  "svm-knn": "Support vector machines & k-nearest neighbours",
  "danh-gia-chon-mo-hinh": "Model evaluation & selection: bias–variance, GridSearchCV, regularization",
  "giam-chieu-pca": "Dimensionality reduction: feature selection & PCA",
  "xu-ly-van-ban-tfidf": "Classical NLP: bag of words, n-grams, TF-IDF",
  "du-bao-chuoi-thoi-gian": "Time-series forecasting: recursive & direct",
  "he-thong-goi-y": "Recommendation systems",
  "toi-uu-hoa-huan-luyen": "Loss functions, gradient descent & optimizers",
  "pytorch-huan-luyen": "Training with PyTorch: Dataset, DataLoader, training loop",
  "cnn-nang-cao": "Training CNNs well: BatchNorm, weight init, transfer learning, augmentation",
  "object-detection": "Object detection: from sliding windows to Faster R-CNN",
};
