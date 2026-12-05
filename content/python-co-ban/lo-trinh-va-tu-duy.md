---
objectives:
  - "Hiểu bức tranh tổng thể của AI, Machine Learning và Deep Learning"
  - "Nắm lộ trình 4 cấp độ của khóa học và cách học hiệu quả"
  - "Áp dụng quy trình giải quyết vấn đề 7 bước, MECE và Logic Tree cho dự án AI"
  - "Biết các vị trí nghề nghiệp phổ biến trong ngành Data Science & AI"
---

## AI, Machine Learning và Deep Learning

- **Trí tuệ nhân tạo (AI)** — lĩnh vực rộng nhất: làm cho máy tính thực hiện được những việc cần “trí thông minh” (nhận diện, suy luận, ra quyết định…). Một chatbot dựa trên luật (rule-based) `if/else` cũng là AI.
- **Machine Learning (ML)** — một nhánh của AI: thay vì lập trình từng luật, ta cho máy **học quy luật từ dữ liệu**.
- **Deep Learning (DL)** — một nhánh của ML dùng **mạng nơ-ron nhiều lớp**, rất mạnh với ảnh, âm thanh, văn bản.

$$
\text{Lập trình truyền thống: } \text{Dữ liệu} + \text{Luật} \rightarrow \text{Kết quả}
\qquad
\text{ML: } \text{Dữ liệu} + \text{Kết quả} \rightarrow \text{Luật (mô hình)}
$$

Ba kiểu học chính:

| Kiểu học | Dữ liệu | Ví dụ |
|---|---|---|
| Học có giám sát (supervised) | Có nhãn $(x, y)$ | Dự đoán giá nhà, lọc spam |
| Học không giám sát (unsupervised) | Không nhãn | Phân cụm khách hàng |
| Học tăng cường (reinforcement) | Phần thưởng từ môi trường | Chơi game, robot |

## Lộ trình của khóa học

Khóa học đi theo đúng thứ tự của chương trình AIO2025 và mở rộng thêm phần chuyên sâu:

1. **Cơ bản – Lập trình:** Python, cấu trúc dữ liệu, OOP, Git/Linux/SQL/NoSQL. Đây là “tay nghề” để hiện thực mọi ý tưởng.
2. **Trung cấp – Toán cho ML:** NumPy & đại số tuyến tính, xác suất & Naive Bayes, thống kê & phân tích dữ liệu.
3. **Nâng cao – Dự án:** Streamlit, phân loại văn bản, Vector Database, RAG chatbot.
4. **Chuyên sâu – ML & DL:** hồi quy, phân loại, cây quyết định, K-Means, mạng nơ-ron, CNN, Transformer, MLOps.

> **Cách học hiệu quả:** đọc lý thuyết → chơi với demo → tự gõ lại code (đừng copy) → làm quiz → làm bài tập. Mỗi tuần nên có ít nhất một sản phẩm nhỏ đưa lên GitHub.

Kỹ năng mềm cũng quan trọng không kém: **tự học**, **đặt câu hỏi đúng**, **ghi chú**, **làm việc nhóm** và **trình bày kết quả** (xem bài Pandas & trực quan hóa).

## Tư duy logic & giải quyết vấn đề

Phần lớn thành công của dự án AI đến từ việc **xác định đúng vấn đề**, không phải từ thuật toán. Ví dụ tình huống trong bài giảng: một chuỗi siêu thị đầu tư 2 tỷ đồng trong 6 tháng cho hệ thống gợi ý sản phẩm nhưng doanh thu chỉ tăng 3% thay vì 25% kỳ vọng. Nguyên nhân:

- **Garbage in, garbage out** — dữ liệu khách hàng thiếu nhân khẩu học → gợi ý tã em bé cho người độc thân.
- **Sai định nghĩa vấn đề** — tập trung vào thuật toán, bỏ qua hành vi mua sắm thực tế của khách.
- **Thiếu cách tiếp cận hệ thống** — không phân tích được nguyên nhân khi tỷ lệ click thấp.

### Quy trình 7 bước

1. **Xác định vấn đề** — phát biểu rõ ràng, đo lường được (SMART).
2. **Phân rã vấn đề** — dùng Logic Tree.
3. **Ưu tiên** — ma trận Impact–Feasibility (tác động × khả thi).
4. **Lập kế hoạch phân tích** — cần dữ liệu gì, giả thuyết nào.
5. **Phân tích** — thu thập dữ liệu, kiểm chứng giả thuyết.
6. **Tổng hợp** — rút ra kết luận.
7. **Truyền đạt** — kể câu chuyện bằng dữ liệu cho người ra quyết định.

### MECE và Logic Tree

**MECE** (Mutually Exclusive, Collectively Exhaustive): chia vấn đề thành các nhánh **không trùng lặp** và **không bỏ sót**. Ví dụ “Doanh thu giảm” = “Số khách giảm” + “Giá trị đơn hàng giảm”; “Số khách” = “Khách mới” + “Khách quay lại”.

```text
Doanh thu giảm
├── Số lượng khách giảm
│   ├── Khách mới giảm   (marketing? cạnh tranh?)
│   └── Khách cũ rời bỏ  (chất lượng? giá?)
└── Giá trị trung bình đơn giảm
    ├── Số sản phẩm / đơn giảm
    └── Giá sản phẩm giảm (khuyến mãi?)
```

## Nghề nghiệp trong Data Science & AI

| Vị trí | Công việc chính | Kỹ năng cốt lõi |
|---|---|---|
| Data Analyst | Phân tích, báo cáo, dashboard | SQL, Excel, Pandas, trực quan hóa |
| Data Scientist | Mô hình hóa, thử nghiệm | Thống kê, ML, Python |
| ML / AI Engineer | Huấn luyện & triển khai mô hình | Python, DL framework, MLOps |
| Data Engineer | Đường ống dữ liệu | SQL, NoSQL, Spark, cloud |
| AI Researcher | Phát triển phương pháp mới | Toán, đọc/viết paper |

Lộ trình của khóa học phủ nền tảng chung cho tất cả các vị trí trên.

## Ứng dụng thực tế

- **Thương mại điện tử:** gợi ý sản phẩm, dự đoán khách hàng rời bỏ (churn), phát hiện đơn hàng gian lận.
- **Tài chính – ngân hàng:** chấm điểm tín dụng, phát hiện giao dịch bất thường, eKYC bằng nhận diện khuôn mặt.
- **Y tế:** hỗ trợ đọc ảnh X-quang, CT; dự đoán nguy cơ bệnh từ hồ sơ bệnh án.
- **Giao thông:** đếm xe, nhận diện biển số, xe tự lái.
- **Tư duy giải quyết vấn đề** (phân rã MECE, cây vấn đề) dùng ở mọi dự án: trước khi chọn mô hình, phải xác định đúng bài toán nghiệp vụ và metric đo thành công.

```quiz
[
  {"q": "Quan hệ nào đúng?", "options": ["ML ⊂ DL ⊂ AI", "DL ⊂ ML ⊂ AI", "AI ⊂ ML ⊂ DL", "ML và DL không liên quan"], "answer": 1},
  {"q": "Phân cụm khách hàng khi KHÔNG có nhãn thuộc kiểu học nào?", "options": ["Có giám sát", "Không giám sát", "Tăng cường", "Bán giám sát"], "answer": 1},
  {"q": "MECE nghĩa là các nhánh phân rã phải…", "options": ["Càng nhiều càng tốt", "Không trùng lặp và không bỏ sót", "Có cùng kích thước", "Đều đo lường được bằng tiền"], "answer": 1},
  {"q": "Theo bài giảng, nguyên nhân chính khiến dự án AI thất bại thường là…", "options": ["Thuật toán quá đơn giản", "Thiếu GPU", "Xác định sai vấn đề & dữ liệu kém", "Dùng Python thay vì C++"], "answer": 2}
]
```
