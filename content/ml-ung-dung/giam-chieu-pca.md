---
objectives:
  - "Hiểu “lời nguyền số chiều” và lý do cần giảm chiều dữ liệu"
  - "Phân biệt Feature Selection (giữ đặc trưng gốc) và Feature Extraction (biến đổi sang không gian mới)"
  - "Áp dụng các kỹ thuật chọn đặc trưng: tương quan, Variance Threshold, Lasso, Random Forest, SelectKBest"
  - "Thực hiện PCA qua 6 bước: chuẩn hóa → ma trận hiệp phương sai → trị riêng/vector riêng → sắp xếp → chọn k → chiếu"
---

## Lời nguyền số chiều (Curse of Dimensionality)

Khi số đặc trưng tăng lên:

- Thể tích không gian tăng **theo cấp số mũ**, nên cùng một lượng dữ liệu trở nên cực kỳ thưa thớt.
- Mọi điểm đều “xa” nhau gần như nhau, nên các thuật toán dựa trên khoảng cách (KNN, K-Means) mất tác dụng.
- Mô hình dễ **overfit**, huấn luyện chậm hơn và tốn bộ nhớ hơn.

Ví dụ: bài phân loại tin tuyển dụng (bài NLP tiếp theo) có tới **850 nghìn đặc trưng** TF-IDF khi chưa lọc.

| **Feature Selection** | **Feature Extraction** |
|---|---|
| Giữ lại những đặc trưng **gốc** quan trọng nhất | **Biến đổi** đặc trưng sang không gian mới, ít chiều hơn |
| Dễ diễn giải (vẫn là `Glucose`, `BMI`…) | Đặc trưng mới là tổ hợp tuyến tính, khó diễn giải |
| Correlation, Variance Threshold, Lasso, Random Forest, χ² | PCA, LDA, autoencoder, t-SNE/UMAP (để trực quan hóa) |

## Feature Selection

**1. Hệ số tương quan:** giữ feature tương quan mạnh với target; với các cặp feature đa cộng tuyến ($|r| > 0.7$) thì bỏ bớt một.

**2. Variance Threshold:** bỏ các feature gần như hằng số vì chúng không mang thông tin.

```python
from sklearn.feature_selection import VarianceThreshold
X_new = VarianceThreshold(threshold=0.01).fit_transform(X)
```

**3. Lasso (L1):** những feature có hệ số bị L1 đẩy về 0 là những feature có thể bỏ.

```python
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import Lasso
selector = SelectFromModel(Lasso(alpha=0.05)).fit(X_scaled, y)
print(X.columns[selector.get_support()])
```

**4. Random Forest:** `feature_importances_` đo mức giảm Gini/entropy trung bình mà mỗi feature mang lại.

```python
rf = RandomForestClassifier(n_estimators=200).fit(X, y)
pd.Series(rf.feature_importances_, index=X.columns).sort_values().plot.barh()
```

**5. Kiểm định thống kê:** `SelectKBest(chi2, k=300)` hoặc `SelectPercentile(chi2, percentile=5)` giữ các feature có điểm χ² cao nhất với nhãn. Bài phân loại tin tuyển dụng dùng cách này để rút từ ~8000 xuống ~800 feature, và accuracy còn **tăng** (0.74 → 0.76).

## Feature Extraction với PCA

**Principal Component Analysis** tìm các hướng (thành phần chính) mà dữ liệu **biến thiên nhiều nhất**, rồi chiếu dữ liệu lên $k$ hướng đầu tiên. Phương sai lớn đồng nghĩa với nhiều thông tin.

```demo
pca
```

### Covariance vs Correlation

PCA dựa trên **ma trận hiệp phương sai** $C = \frac{1}{n-1}X_c^\top X_c$, trong đó $X_c$ là dữ liệu đã trừ trung bình. Covariance phụ thuộc đơn vị đo, còn correlation thì không. Nếu chuẩn hóa dữ liệu (StandardScaler) trước, ma trận hiệp phương sai **trở thành** ma trận tương quan. Đó là lý do bước 1 luôn là chuẩn hóa.

### Sáu bước PCA

Ví dụ trong slide dùng dữ liệu $N \times 4$ (4 đặc trưng):

1. **Chuẩn hóa** từng đặc trưng về mean 0, std 1.
2. **Tính ma trận hiệp phương sai** $C$ kích thước $4 \times 4$.
3. **Tính trị riêng $\lambda$ và vector riêng $\mathbf{v}$:** $C\mathbf{v} = \lambda\mathbf{v}$. Kết quả: $\lambda = 0.393,\ 1.065,\ 2.515,\ 0.025$.
4. **Sắp xếp giảm dần:** $\lambda = 2.515,\ 1.065,\ 0.393,\ 0.025$, kèm các vector riêng tương ứng.
5. **Chọn $k$ trị riêng lớn nhất** rồi ghép vector riêng thành ma trận $W$ kích thước $4 \times k$. Với $k = 2$:
   $$W = \begin{bmatrix} 0.161 & -0.917 \\ -0.524 & 0.206 \\ -0.585 & -0.320 \\ -0.596 & -0.115 \end{bmatrix}$$
6. **Chiếu dữ liệu:** $\underbrace{X}_{N \times 4} \cdot \underbrace{W}_{4 \times 2} = \underbrace{Z}_{N \times 2}$.

**Giữ được bao nhiêu thông tin?** Vì dữ liệu đã chuẩn hóa, tổng các trị riêng bằng số đặc trưng: $2.515 + 1.065 + 0.393 + 0.025 \approx 4$. Hai thành phần đầu giữ lại

$$\frac{2.515 + 1.065}{4} \approx 89.5\% \text{ phương sai}$$

Như vậy chỉ mất khoảng 10% thông tin mà số chiều giảm một nửa.

```python
import numpy as np

def pca(X, k):
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)          # 1. chuẩn hóa
    C = np.cov(Xs, rowvar=False)                      # 2. ma trận hiệp phương sai
    eigvals, eigvecs = np.linalg.eigh(C)              # 3. trị riêng / vector riêng (C đối xứng)
    order = np.argsort(eigvals)[::-1]                 # 4. sắp xếp giảm dần
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    W = eigvecs[:, :k]                                # 5. chọn k thành phần
    return Xs @ W, eigvals / eigvals.sum()            # 6. chiếu + tỉ lệ phương sai

from sklearn.datasets import load_iris
Z, ratio = pca(load_iris().data, k=2)
print(ratio.round(3))     # [0.73  0.229 0.037 0.005] → 2 thành phần giữ ~95.8%
```

Với scikit-learn:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pipe = make_pipeline(StandardScaler(), PCA(n_components=0.95))   # giữ 95% phương sai
Z = pipe.fit_transform(X)
print(pipe[-1].n_components_, pipe[-1].explained_variance_ratio_)
```

### PCA để trực quan hóa

Chiếu dữ liệu nhiều chiều xuống 2D để vẽ: các lớp tách rời nhau trên mặt phẳng PC1–PC2 cho thấy bài toán tương đối dễ. Bài K-Means cũng dùng PCA để vẽ các cụm.

> **Lưu ý:** PCA là phép biến đổi **tuyến tính** và **không nhìn vào nhãn**. Hướng có phương sai lớn nhất chưa chắc là hướng phân biệt các lớp tốt nhất. Khi cần phân biệt lớp, dùng LDA; khi cần trực quan hóa cấu trúc phi tuyến, dùng t-SNE hoặc UMAP.

## Ứng dụng thực tế

- **Trực quan hóa:** chiếu dữ liệu hàng trăm chiều (gen, embedding) xuống 2D để quan sát cụm.
- **Nén dữ liệu và tăng tốc:** giảm số đặc trưng giúp huấn luyện nhanh hơn, tốn ít bộ nhớ hơn.
- **Nhận diện khuôn mặt:** phương pháp Eigenfaces dùng PCA biểu diễn khuôn mặt bằng vài chục thành phần chính.
- **Tài chính:** tìm vài “nhân tố” chính giải thích phần lớn biến động của hàng trăm mã cổ phiếu.
- **Chọn đặc trưng:** loại đặc trưng nhiễu, dư thừa giúp mô hình bớt overfit và dễ giải thích hơn.

```quiz
[
  {"q": "Feature Selection khác Feature Extraction ở điểm nào?", "options": ["Selection giữ nguyên đặc trưng gốc; Extraction tạo đặc trưng mới", "Selection luôn dùng PCA", "Extraction luôn bỏ bớt dòng dữ liệu", "Không khác nhau"], "answer": 0},
  {"q": "Vì sao phải chuẩn hóa dữ liệu trước khi chạy PCA?", "options": ["Để PCA chạy nhanh hơn", "Để đặc trưng có đơn vị lớn không chi phối phương sai", "Vì PCA chỉ nhận số nguyên", "Không cần chuẩn hóa"], "answer": 1},
  {"q": "Các thành phần chính của PCA là gì của ma trận hiệp phương sai?", "options": ["Các dòng", "Các vector riêng", "Ma trận nghịch đảo", "Đường chéo"], "answer": 1},
  {"q": "λ = 2.515, 1.065, 0.393, 0.025. Giữ 2 thành phần thì phương sai được giữ lại xấp xỉ?", "options": ["63%", "75%", "89.5%", "99%"], "answer": 2},
  {"q": "Dữ liệu N×4 nhân với ma trận W kích thước 4×2 cho ra?", "options": ["N×4", "N×2", "2×4", "4×4"], "answer": 1},
  {"q": "Kỹ thuật chọn đặc trưng nào dựa vào việc hệ số bị đẩy về 0?", "options": ["Variance Threshold", "Lasso (L1)", "Random Forest importance", "PCA"], "answer": 1}
]
```
