# Learn Machine Learning

Khóa học **Machine Learning từ cơ bản đến nâng cao**, song ngữ Việt – Anh (mặc định tiếng Việt), xây dựng bằng **Next.js**.

*A bilingual (Vietnamese-first / English) Machine Learning course built with Next.js.*

## Nội dung / Contents

| Cấp độ / Level | Module |
|---|---|
| 1. Cơ bản / Fundamentals | M01 Python cơ bản · M02 Cấu trúc dữ liệu · M03 OOP · M04 Git, Linux, SQL, NoSQL |
| 2. Trung cấp / Intermediate | M05 NumPy & Đại số tuyến tính · M06 Xác suất, phân phối & Naive Bayes · M07 Thống kê, EDA & kiểm định giả thuyết |
| 3. Nâng cao / Advanced | M08 Streamlit, phân loại văn bản, Vector DB, RAG chatbot |
| 4. Chuyên sâu / Expert | M09 ML cổ điển · M10 Giảm chiều & ML ứng dụng · M11 Deep Learning & Computer Vision |

### Chi tiết module Chuyên sâu / Expert modules

| Module | Bài học / Lessons |
|---|---|
| **M09** Machine Learning cổ điển | Tổng quan ML & quy trình 7 bước · Tiền xử lý dữ liệu & Pipeline · Hồi quy tuyến tính · Logistic Regression · SVM & KNN · Cây quyết định, Random Forest & Boosting · Đánh giá & chọn mô hình (Bias–Variance, GridSearchCV, Regularization) · K-Means |
| **M10** Giảm chiều & ML ứng dụng | Feature Selection & PCA · Bag of Words, N-grams, TF-IDF · Dự báo chuỗi thời gian (Recursive & Direct) · Hệ thống gợi ý |
| **M11** Deep Learning & Computer Vision | MLP & lan truyền ngược · Hàm loss & optimizer · Huấn luyện với PyTorch · CNN · BatchNorm, khởi tạo, Transfer Learning, Augmentation · Object Detection (R-CNN → Faster R-CNN, YOLO) · Attention, Transformer & LLM · MLOps |

Bổ sung ở cấp Trung cấp: **Biến ngẫu nhiên, phân phối & định lý giới hạn trung tâm** (M06) và **Kiểm định giả thuyết Z-test / T-test** (M07).

- **51 bài học** trong **11 module** với mục tiêu, lý thuyết, công thức (KaTeX), code Python, bài tập và quiz.
- **25 demo tương tác** chạy hoàn toàn trên trình duyệt:
  - Cơ bản: activation, F1 & loss, cửa sổ trượt, đếm tần suất, Levenshtein, IoU/NMS, stack & queue.
  - Toán & dữ liệu: cosine, ảnh xám, Naive Bayes, thống kê mô tả, tương quan, **Z-test**.
  - ML: lọc spam, k-NN, gradient descent, logistic regression, K-Means, **PCA**, **bias–variance**, **TF-IDF**, **chuỗi thời gian**.
  - Deep Learning: mạng nơ-ron, tích chập 2D, **optimizer** (SGD, Momentum, RMSProp, Adam).
- **5 video giải thích** (trang `/videos`): animation tự chạy theo từng bước có phụ đề song ngữ, thanh tiến trình chia theo bước, đổi tốc độ, toàn màn hình — K-Means, Gradient Descent, k-NN, tích chập 2D, IoU & NMS. Video cũng được nhúng vào bài học tương ứng.
- Theo dõi tiến độ (localStorage), chế độ sáng/tối, chuyển ngôn ngữ VI/EN.

## Chạy dự án / Getting started

```bash
cd learn-machine-learning
npm install --no-bin-links   # ổ exFAT không hỗ trợ symlink / exFAT drives have no symlinks
npm run dev                  # http://localhost:3000
npm run build && npm start   # bản production
```

> Các script trong `package.json` gọi trực tiếp `node node_modules/next/dist/bin/next` nên vẫn chạy được khi cài với `--no-bin-links`. Trên ổ đĩa thường (ext4/NTFS/APFS) có thể dùng `npm install` bình thường.

## Cấu trúc / Structure

```text
app/                      # App Router: trang chủ, /learn, /playground, /videos
components/
  Markdown.tsx            # render markdown + KaTeX + highlight + ```demo / ```quiz
  Quiz.tsx, T.tsx         # quiz trắc nghiệm, văn bản song ngữ <T vi en />
  demos/                  # 25 demo tương tác (SVG/canvas, không thư viện ngoài)
  explainers/             # video giải thích: Player.tsx + các cảnh (ml.tsx, vision.tsx)
content/<module>/<lesson>.md      # nội dung tiếng Việt
content/<module>/<lesson>.en.md   # (tùy chọn) bản tiếng Anh
lib/course.ts             # cấu trúc khóa học
lib/course-en.ts          # tiêu đề tiếng Anh
```

## Viết thêm bài / Authoring

Mỗi bài là một file markdown có frontmatter `objectives`. Ba khối đặc biệt:

````markdown
```demo
gradient-descent
```

```explainer
gradient-descent
```

```quiz
[{"q": "Câu hỏi?", "options": ["A", "B"], "answer": 1, "explain": "Giải thích"}]
```
````

**Thêm video giải thích:** mỗi video là một mảng `Scene` (`dur`, `title`, `caption`, `draw(t, lang)` vẽ khung SVG 640×360 với `t ∈ [0, 1]`) trong `components/explainers/`. Đăng ký tên trong `components/explainers/index.ts` và thông tin hiển thị trong `lib/explainers.ts`.

**Song ngữ:** giao diện, tiêu đề, demo đã có tiếng Anh. Nội dung bài học hiện viết bằng tiếng Việt (giữ thuật ngữ tiếng Anh); thêm file `<lesson>.en.md` cạnh file gốc để có bản tiếng Anh — trang sẽ tự hiển thị bản đó khi người học chọn **EN**.

## License

© 2026 Vũ Văn Thanh. Phát hành theo giấy phép [MIT](./LICENSE) / Released under the [MIT License](./LICENSE).
