---
objectives:
  - "Phân biệt học có giám sát và không giám sát"
  - "Hiểu và cài đặt thuật toán K-Means từ đầu bằng NumPy"
  - "Chọn số cụm K bằng Elbow method và Silhouette score"
  - "Biết các ứng dụng và giới hạn của K-Means, cùng PCA để trực quan hóa"
---

## Học không giám sát

Không có nhãn $y$ — mục tiêu là **khám phá cấu trúc** trong dữ liệu: nhóm khách hàng có hành vi giống nhau, nén ảnh, phát hiện bất thường, giảm chiều để trực quan hóa.

## Thuật toán K-Means

Mục tiêu: chia $n$ điểm thành $K$ cụm sao cho tổng bình phương khoảng cách từ mỗi điểm tới **tâm cụm (centroid)** của nó nhỏ nhất:

$$
J = \sum_{k=1}^{K}\sum_{\mathbf{x} \in C_k} \lVert \mathbf{x} - \boldsymbol\mu_k \rVert^2 \quad (\text{inertia / WCSS})
$$

Thuật toán Lloyd lặp hai bước:

1. **Gán (assignment):** mỗi điểm vào cụm có tâm gần nhất.
2. **Cập nhật (update):** mỗi tâm = trung bình các điểm trong cụm.

Lặp đến khi các tâm không đổi. Mỗi bước đều làm $J$ không tăng → chắc chắn hội tụ (nhưng có thể về **cực tiểu địa phương**).

```explainer
kmeans
```

```demo
kmeans
```

## Cài đặt bằng NumPy

```python
import numpy as np

def kmeans(X, K, n_iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), K, replace=False)]
    for _ in range(n_iters):
        # khoảng cách mọi điểm tới mọi tâm: (n, K) — broadcasting
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)
        new_centroids = np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
                                  for k in range(K)])
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids
    inertia = ((X - centroids[labels]) ** 2).sum()
    return labels, centroids, inertia
```

**K-Means++** khởi tạo các tâm xa nhau (mặc định trong scikit-learn) giúp tránh nghiệm kém; chạy nhiều lần (`n_init`) và chọn kết quả có inertia nhỏ nhất.

## Chọn K

- **Elbow method:** vẽ inertia theo K; chọn K tại “khuỷu tay” nơi đường cong bắt đầu giảm chậm.
- **Silhouette score** $\in [-1, 1]$: so sánh khoảng cách trung bình tới điểm cùng cụm ($a$) và tới cụm gần nhất khác ($b$): $s = \frac{b - a}{\max(a, b)}$. Càng cao càng tốt.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=500, centers=4, random_state=42)
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(k, round(km.inertia_, 1), round(silhouette_score(X, km.labels_), 3))
```

## Ứng dụng

- **Phân khúc khách hàng** theo tần suất mua, giá trị đơn hàng (RFM) — nhớ chuẩn hóa dữ liệu trước!
- **Nén ảnh / lượng tử hóa màu:** gom hàng triệu màu pixel về K màu đại diện.
- **Vector Database:** chỉ mục IVF trong FAISS chính là K-Means trên các vector (M08).
- **Tiền xử lý:** tạo đặc trưng “thuộc cụm nào” cho mô hình có giám sát.

```python
# Lượng tử hóa màu ảnh về 8 màu
img = plt.imread("photo.jpg") / 255.0
pixels = img.reshape(-1, 3)
km = KMeans(n_clusters=8, n_init=4, random_state=0).fit(pixels)
compressed = km.cluster_centers_[km.labels_].reshape(img.shape)
```

## Giới hạn

K-Means giả định cụm **lồi, hình cầu, kích thước tương đương** và cần biết trước K. Với cụm hình dạng phức tạp (hình trăng khuyết, vòng tròn lồng nhau) hoặc có nhiều nhiễu, dùng **DBSCAN** (theo mật độ) hoặc **Gaussian Mixture Model**.

## PCA — giảm chiều để quan sát cụm

PCA chiếu dữ liệu lên các hướng có phương sai lớn nhất (các **vector riêng** của ma trận hiệp phương sai — M05, M07), giúp vẽ dữ liệu nhiều chiều lên mặt phẳng 2D:

```python
from sklearn.decomposition import PCA
X2 = PCA(n_components=2).fit_transform(X_high_dim)
```

Chi tiết 6 bước của PCA và demo tương tác có ở bài **Giảm chiều dữ liệu: Feature Selection & PCA** (M10).

## Ứng dụng thực tế

- **Marketing:** chia khách hàng thành nhóm (VIP, thường xuyên, sắp rời bỏ) để có chiến dịch phù hợp từng nhóm.
- **Logistics:** chọn vị trí đặt kho hoặc điểm giao hàng gần các cụm khách hàng.
- **Phân tích văn bản:** gom bài báo, phản hồi khách hàng theo chủ đề mà không cần gán nhãn trước.
- **Bản đồ và đô thị:** gom các điểm GPS thành khu vực có mật độ hoạt động cao.

```quiz
[
  {"q": "K-Means thuộc loại học nào?", "options": ["Có giám sát", "Không giám sát", "Tăng cường", "Bán giám sát"], "answer": 1},
  {"q": "Bước cập nhật của K-Means đặt mỗi tâm cụm bằng?", "options": ["Điểm xa nhất", "Trung bình các điểm trong cụm", "Median toàn bộ dữ liệu", "Điểm ngẫu nhiên"], "answer": 1},
  {"q": "Inertia (WCSS) khi tăng K từ 1 lên n (số điểm) sẽ?", "options": ["Tăng dần", "Giảm dần về 0", "Không đổi", "Dao động ngẫu nhiên"], "answer": 1},
  {"q": "K-Means++ cải thiện điều gì?", "options": ["Tốc độ mỗi vòng lặp", "Cách khởi tạo tâm để tránh nghiệm kém", "Tự động chọn K", "Hỗ trợ dữ liệu hạng mục"], "answer": 1},
  {"q": "Với cụm hình trăng khuyết, thuật toán nào phù hợp hơn K-Means?", "options": ["DBSCAN", "Linear Regression", "Naive Bayes", "PCA"], "answer": 0}
]
```
