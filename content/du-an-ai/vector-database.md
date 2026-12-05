---
objectives:
  - "Hiểu embedding và vì sao cần Vector Database trong kỷ nguyên AI"
  - "Phân biệt các độ đo L2, cosine, inner product và các loại index (Flat, IVF, HNSW)"
  - "Xây dựng hệ thống chấm công bằng khuôn mặt với FAISS"
  - "Xây dựng hệ thống gợi ý cocktail với PostgreSQL + pgvector, và phân loại spam bằng k-NN"
---

## Từ CSDL truyền thống đến Vector Database

CSDL quan hệ (SQL) và NoSQL tìm kiếm theo **khớp chính xác**: `WHERE name = 'Mojito'`. Nhưng câu hỏi “tìm ảnh **giống** ảnh này”, “tìm văn bản **cùng ý nghĩa**” cần tìm kiếm theo **độ tương đồng ngữ nghĩa**.

**Embedding** là vector số biểu diễn ý nghĩa của dữ liệu (văn bản, ảnh, âm thanh), được tạo bởi mô hình học sâu. Dữ liệu giống nhau → vector gần nhau.

**Vector Database** lưu trữ hàng triệu vector và trả lời nhanh truy vấn: *“k vector gần nhất với vector q là gì?”* (k-Nearest Neighbors). Ví dụ: FAISS, Milvus, Qdrant, Weaviate, Chroma, pgvector.

```text
Dữ liệu thô --(embedding model)--> vector --(index)--> Vector DB
Truy vấn   --(embedding model)--> vector q --search top-k--> kết quả giống nhất
```

## Độ đo khoảng cách

| Độ đo | Công thức | Ghi chú |
|---|---|---|
| L2 (Euclid) | $\lVert a - b\rVert_2$ | Nhỏ = giống. FAISS `IndexFlatL2` |
| Inner product | $a \cdot b$ | Lớn = giống. FAISS `IndexFlatIP` |
| Cosine | $\frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}$ | = inner product khi vector đã chuẩn hóa L2 |

## Các loại index

- **Flat (brute-force):** so với mọi vector — chính xác 100%, $O(N)$ mỗi truy vấn. Tốt khi N nhỏ (≤ ~1 triệu).
- **IVF (Inverted File):** phân cụm vector bằng k-means, chỉ tìm trong vài cụm gần nhất → nhanh hơn, xấp xỉ (ANN).
- **HNSW:** đồ thị nhiều tầng, rất nhanh và chính xác cao, tốn bộ nhớ hơn.
- **PQ (Product Quantization):** nén vector để tiết kiệm bộ nhớ.

```demo
knn
```

## Dự án 1: Chấm công bằng khuôn mặt (FAISS)

1. Với mỗi nhân viên, trích **embedding khuôn mặt** bằng `InceptionResnetV1` (huấn luyện trước trên **VGGFace2**) → vector 512 chiều.
2. Chuẩn hóa L2 và thêm vào FAISS index, lưu kèm metadata (tên, mã nhân viên).
3. Khi check-in: chụp ảnh → embedding → tìm top-1 → nếu độ tương đồng > ngưỡng thì ghi nhận.

```python
import faiss
import numpy as np
from facenet_pytorch import InceptionResnetV1

model = InceptionResnetV1(pretrained="vggface2").eval()

def embed(face_tensor):                       # face_tensor: (1, 3, 160, 160)
    v = model(face_tensor).detach().numpy().astype("float32")
    faiss.normalize_L2(v)
    return v

index = faiss.IndexFlatIP(512)                # cosine qua inner product
index.add(np.vstack([embed(f) for f in employee_faces]))

scores, ids = index.search(embed(query_face), k=1)
if scores[0][0] > 0.7:
    print("Xin chào", employee_names[ids[0][0]])
```

So sánh: nếu dùng **raw pixel** làm vector (với L2), hệ thống rất nhạy với ánh sáng, góc chụp; dùng **feature map / embedding** từ mô hình học sâu bền vững hơn nhiều.

## Dự án 2: Gợi ý cocktail (PostgreSQL + pgvector)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE cocktails (
    id SERIAL PRIMARY KEY,
    name TEXT,
    ingredients TEXT,
    embedding vector(768)
);
-- index ANN cho cosine
CREATE INDEX ON cocktails USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- <=> là khoảng cách cosine, nên 1 - khoảng cách = độ tương đồng
SELECT name, 1 - (embedding <=> %s::vector) AS similarity
FROM cocktails
ORDER BY embedding <=> %s::vector
LIMIT 5;
```

```python
import ast, psycopg2
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("intfloat/multilingual-e5-base")

def get_ingredients_list(s):
    return ast.literal_eval(s)     # chuỗi "['rum', 'mint']" -> list an toàn (không dùng eval)

def store_cocktails(conn, rows):
    try:
        with conn.cursor() as cur:
            for name, ingredients in rows:
                vec = encoder.encode("passage: " + ", ".join(ingredients)).tolist()
                cur.execute("INSERT INTO cocktails (name, ingredients, embedding) VALUES (%s, %s, %s)",
                            (name, ", ".join(ingredients), vec))
        conn.commit()
    except Exception:
        conn.rollback()            # hủy giao dịch dở dang để CSDL không ở trạng thái lỗi
        raise
```

Ưu điểm pgvector: dữ liệu quan hệ và vector nằm cùng một CSDL, truy vấn kết hợp `WHERE` thông thường với tìm kiếm vector.

## Dự án 3: Phân loại spam bằng k-NN trên embedding

Thay vì Naive Bayes, ta nhúng tin nhắn bằng `intfloat/multilingual-e5-base` (thêm tiền tố `"passage: "` cho dữ liệu và `"query: "` cho truy vấn — định dạng mô hình E5 được huấn luyện), rồi **bầu chọn đa số** trong k láng giềng gần nhất:

```python
import faiss, numpy as np
from collections import Counter

index = faiss.IndexFlatIP(train_emb.shape[1])
faiss.normalize_L2(train_emb); index.add(train_emb)

def classify_with_knn(query_text, k=3):
    q = get_embeddings(["query: " + query_text])
    faiss.normalize_L2(q)
    scores, ids = index.search(q, k)
    votes = Counter(train_labels[i] for i in ids[0])
    return votes.most_common(1)[0][0]
```

Tăng k giúp giảm ảnh hưởng của mẫu nhiễu, nhưng k quá lớn làm lấn át lớp thiểu số (spam). Nhược điểm: phải lưu toàn bộ dữ liệu huấn luyện, tốn bộ nhớ và chi phí embedding.

## Ứng dụng thực tế

- **Tìm kiếm ngữ nghĩa:** tìm tài liệu theo ý nghĩa thay vì khớp từ khóa chính xác.
- **Nhận diện khuôn mặt:** chấm công, kiểm soát ra vào bằng cách tìm embedding gần nhất.
- **Gợi ý sản phẩm:** tìm sản phẩm tương tự theo ảnh hoặc mô tả (“tìm kiếm bằng hình ảnh” trên sàn thương mại điện tử).
- **Bộ nhớ cho LLM:** lưu và truy xuất tri thức cho chatbot RAG.

```quiz
[
  {"q": "Mục đích chính của indexing trong Vector Database?", "options": ["Nén dữ liệu văn bản", "Tăng tốc tìm kiếm vector gần nhất", "Mã hóa bảo mật", "Sắp xếp theo thời gian"], "answer": 1},
  {"q": "Phát biểu đúng về IndexFlatL2 trong FAISS?", "options": ["Tìm kiếm xấp xỉ bằng phân cụm", "Tìm kiếm chính xác bằng cách so với mọi vector theo L2", "Chỉ hỗ trợ cosine", "Cần huấn luyện trước"], "answer": 1},
  {"q": "IndexFlatIP với embedding đã chuẩn hóa L2 tương đương tìm kiếm theo?", "options": ["Khoảng cách Manhattan", "Cosine similarity", "Khoảng cách Hamming", "Jaccard"], "answer": 1},
  {"q": "Trong pgvector, 1 - (embedding <=> q) là?", "options": ["Khoảng cách L2", "Độ tương đồng cosine", "Inner product âm", "Số chiều vector"], "answer": 1},
  {"q": "Vì sao dùng ast.literal_eval thay vì eval?", "options": ["Nhanh hơn", "An toàn: chỉ phân tích literal, không chạy code tùy ý", "Hỗ trợ JSON", "Không có lý do"], "answer": 1}
]
```
