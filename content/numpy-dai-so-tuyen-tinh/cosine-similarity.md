---
objectives:
  - "Hiểu cosine similarity và ý nghĩa hình học"
  - "Tính cosine similarity cho vector và cho cả ma trận bằng NumPy"
  - "Biểu diễn văn bản thành vector (Bag-of-Words, TF-IDF) để đo độ tương đồng"
  - "So sánh cosine với khoảng cách Euclid, dot product"
---

## Ý tưởng

Hai vector **cùng hướng** thì “giống nhau”, bất kể độ dài. Cosine của góc giữa chúng là thước đo tự nhiên:

$$
\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}
= \frac{\sum_i u_i v_i}{\sqrt{\sum_i u_i^2}\,\sqrt{\sum_i v_i^2}} \in [-1, 1]
$$

- $1$: cùng hướng (rất giống) · $0$: vuông góc (không liên quan) · $-1$: ngược hướng.
- Với dữ liệu không âm (tần suất từ), cosine nằm trong $[0, 1]$.

```demo
cosine
```

```python
import numpy as np

def compute_cosine(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)

x = np.array([1, 2, 3, 4])
y = np.array([1, 0, 3, 0])
print(round(compute_cosine(x, y), 3))    # 0.577
```

## Cosine cho cả ma trận

Khi có $m$ truy vấn và $n$ tài liệu, ta tính toàn bộ ma trận độ tương đồng $m \times n$ chỉ bằng một phép nhân ma trận: chuẩn hóa từng hàng về độ dài 1 rồi nhân với chuyển vị.

```python
def cosine_matrix(A, B):
    A_norm = A / np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = B / np.linalg.norm(B, axis=1, keepdims=True)
    return A_norm @ B_norm.T

queries = np.array([[1, 0, 1], [0, 1, 1]])
docs = np.array([[1, 1, 1], [1, 0, 0], [0, 0, 1]])
print(cosine_matrix(queries, docs).round(3))
```

> Sau khi **chuẩn hóa L2**, cosine similarity = dot product. Đây là lý do FAISS dùng `IndexFlatIP` (inner product) trên embedding đã chuẩn hóa để tìm kiếm theo cosine.

## Ứng dụng: tìm văn bản tương tự

1. **Bag-of-Words:** mỗi văn bản là vector đếm số lần xuất hiện của từng từ trong từ điển.
2. **TF-IDF:** giảm trọng số các từ xuất hiện ở mọi văn bản (“the”, “là”):

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}
$$

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = [
    "machine learning is fun",
    "deep learning is a branch of machine learning",
    "i love cooking pasta",
]
vec = TfidfVectorizer()
X = vec.fit_transform(docs)
query = vec.transform(["learning machine"])
print(cosine_similarity(query, X).round(3))   # tài liệu 0, 1 điểm cao; tài liệu 2 = 0
```

Ứng dụng khác: hệ gợi ý (người dùng có vector sở thích giống nhau), tìm ảnh tương tự từ vector đặc trưng, so khớp khuôn mặt, **truy xuất ngữ cảnh trong RAG**.

## Cosine vs Euclid vs Dot product

| Độ đo | Công thức | Nhạy với độ dài? | Dùng khi |
|---|---|---|---|
| Euclid (L2) | $\lVert u - v\rVert$ | Có | Vị trí tuyệt đối quan trọng (tọa độ, pixel) |
| Cosine | $\frac{u\cdot v}{\lVert u\rVert\lVert v\rVert}$ | Không | Văn bản, embedding |
| Dot product | $u \cdot v$ | Có | Embedding đã chuẩn hóa, mô hình gợi ý |

Văn bản dài gấp đôi (lặp lại nội dung) có vector dài gấp đôi → Euclid khác xa, nhưng cosine **không đổi**.

## Ứng dụng thực tế

- **Tìm kiếm ngữ nghĩa:** so khớp câu hỏi với tài liệu qua embedding, là bước truy xuất trong chatbot RAG (M08).
- **Gợi ý nội dung:** tìm bài báo, bộ phim, sản phẩm có vector đặc trưng gần nhất với thứ người dùng vừa xem.
- **Nhận diện khuôn mặt:** so sánh embedding khuôn mặt với dữ liệu đã đăng ký để chấm công, mở khóa.
- **Phát hiện trùng lặp:** tìm câu hỏi, văn bản gần giống nhau trên diễn đàn hoặc kiểm tra đạo văn.

```quiz
[
  {"q": "compute_cosine([1,2,3,4], [1,0,3,0]) làm tròn 3 chữ số?", "options": ["1.577", "0.577", "0.333", "0.816"], "answer": 1},
  {"q": "Cosine similarity của hai vector vuông góc?", "options": ["1", "0", "-1", "Không xác định"], "answer": 1},
  {"q": "Nhân vector u với 5. cos(u, 5u) bằng?", "options": ["5", "1", "0.2", "0"], "answer": 1},
  {"q": "Với embedding đã chuẩn hóa L2, cosine similarity bằng?", "options": ["Khoảng cách Euclid", "Dot product", "Khoảng cách Manhattan", "0"], "answer": 1},
  {"q": "IDF giảm trọng số của từ nào?", "options": ["Từ hiếm", "Từ xuất hiện ở hầu hết văn bản", "Từ dài", "Danh từ riêng"], "answer": 1}
]
```
