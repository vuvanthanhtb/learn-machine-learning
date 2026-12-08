---
objectives:
  - "Hiểu ý tưởng lề cực đại (maximum margin) và support vector của SVM"
  - "Phân biệt hard margin và soft margin (tham số C), kernel trick (linear, poly, RBF, γ)"
  - "Cài đặt K-Nearest Neighbours từ đầu và hiểu ảnh hưởng của K, thước đo khoảng cách, chuẩn hóa"
  - "Dùng SVC, KNeighborsClassifier trong scikit-learn trên bộ dữ liệu Diabetes"
---

## Bức tranh các thuật toán học có giám sát

| Regression (hồi quy) | Classification (phân loại) |
|---|---|
| Linear Regression | Logistic Regression |
| Polynomial Regression | **Support Vector Machine*** |
| | **K-Nearest Neighbours*** |
| | Naive Bayes |
| | Decision Tree* |
| | Random Forest* |

\* Các thuật toán đánh dấu sao dùng được cho **cả hồi quy**: `SVR`, `KNeighborsRegressor`, `DecisionTreeRegressor`, `RandomForestRegressor`.

## Support Vector Machine

Với dữ liệu phân tách tuyến tính được, có vô số đường thẳng (siêu phẳng) chia đúng hai lớp. SVM chọn đường có **lề (margin) lớn nhất**, tức đường cách xa điểm gần nhất của mỗi lớp nhất. Đường như vậy tổng quát hóa tốt hơn.

$$
\text{Siêu phẳng: } \mathbf{w}^\top \mathbf{x} + b = 0 \qquad \text{độ rộng lề} = \frac{2}{\lVert \mathbf{w} \rVert}
$$

- **Support vectors:** các điểm nằm đúng trên biên của lề. Chỉ những điểm này quyết định siêu phẳng; xóa các điểm còn lại thì kết quả không đổi.
- **Hard margin:** đòi hỏi mọi điểm phải đúng phía, nên rất nhạy với nhiễu.
- **Soft margin:** cho phép một số điểm vi phạm lề với mức phạt **C**:

$$
\min_{\mathbf{w}, b}\; \frac{1}{2}\lVert\mathbf{w}\rVert^2 + C \sum_i \max\big(0,\; 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)
$$

Số hạng thứ hai là **hinge loss**. **C lớn** phạt vi phạm nặng, cho lề hẹp và dễ overfit. **C nhỏ** cho lề rộng, mô hình đơn giản hơn.

### Kernel trick

Khi dữ liệu không phân tách tuyến tính được (ví dụ một lớp nằm trong vòng tròn của lớp kia), ta ánh xạ dữ liệu sang không gian nhiều chiều hơn, nơi chúng *trở nên* tuyến tính. Kernel tính tích vô hướng trong không gian đó **mà không cần tạo tường minh các đặc trưng mới**:

| Kernel | $K(\mathbf{x}, \mathbf{z})$ |
|---|---|
| Linear | $\mathbf{x}^\top \mathbf{z}$ |
| Polynomial | $(\gamma\,\mathbf{x}^\top \mathbf{z} + r)^d$ |
| RBF (Gaussian) | $\exp(-\gamma \lVert \mathbf{x} - \mathbf{z}\rVert^2)$ |

Với RBF, **γ lớn** khiến mỗi điểm chỉ ảnh hưởng một vùng nhỏ, biên quyết định uốn lượn và dễ overfit. **γ nhỏ** cho biên mượt.

## K-Nearest Neighbours

KNN là thuật toán **lười** (lazy learning): không học tham số gì cả, chỉ **ghi nhớ** dữ liệu train. Khi dự đoán một điểm mới:

1. Tính khoảng cách từ điểm mới tới mọi điểm train (Euclidean, Manhattan, cosine — xem M05, M08).
2. Lấy **K điểm gần nhất**.
3. Phân loại thì **bỏ phiếu đa số**; hồi quy thì lấy **trung bình** nhãn của K điểm.

```explainer
knn
```

```python
import numpy as np
from collections import Counter

def knn_predict(X_train, y_train, x, k=5):
    dist = np.linalg.norm(X_train - x, axis=1)      # khoảng cách Euclid
    idx = np.argsort(dist)[:k]                       # K láng giềng gần nhất
    return Counter(y_train[idx]).most_common(1)[0][0]
```

| Siêu tham số | Ảnh hưởng |
|---|---|
| K nhỏ (K = 1) | Biên lởm chởm, nhạy nhiễu, **variance cao** |
| K lớn | Biên mượt, có thể **underfit**; nên chọn K lẻ để tránh hòa phiếu |
| `weights="distance"` | Láng giềng gần có trọng số lớn hơn |
| Thước đo khoảng cách | `metric="euclidean"`, `"manhattan"`, `"cosine"` |

> **Bắt buộc chuẩn hóa.** Nếu `Insulin` nằm trong khoảng 0–846 còn `DiabetesPedigreeFunction` nằm trong 0.08–2.42, khoảng cách sẽ gần như chỉ do `Insulin` quyết định.

KNN dự đoán chậm, $O(n \cdot d)$ cho mỗi truy vấn. Vì vậy với hàng triệu điểm người ta dùng **chỉ mục ANN** như FAISS (đã gặp ở bài Vector Database).

## Thực hành trên bộ Diabetes

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

data = pd.read_csv("diabetes.csv")
x, y = data.drop("Outcome", axis=1), data["Outcome"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

for name, model in {
    "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale"),
    "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
}.items():
    clf = make_pipeline(StandardScaler(), model)
    clf.fit(x_train, y_train)
    print(name); print(classification_report(y_test, clf.predict(x_test)))
```

## So sánh nhanh

| | SVM | KNN |
|---|---|---|
| Huấn luyện | Giải bài toán tối ưu, chậm khi $n$ rất lớn | Không cần huấn luyện |
| Dự đoán | Nhanh, chỉ dùng support vector | Chậm, phải so với toàn bộ dữ liệu |
| Phù hợp | Ít dữ liệu, **nhiều đặc trưng** (văn bản, gene) | Ít chiều, nhiều dữ liệu, biên phức tạp |
| Bias / variance | Linear SVM: bias cao; Kernel SVM: variance cao | Variance cao khi K nhỏ |
| Xác suất | Cần `probability=True` (tốn thêm thời gian) | `predict_proba` = tỉ lệ phiếu |

## Ứng dụng thực tế

- **SVM:** phân loại văn bản và email, nhận dạng chữ viết tay, phân loại dữ liệu sinh học (gen, protein) có nhiều đặc trưng nhưng ít mẫu.
- **KNN:** gợi ý sản phẩm theo khách hàng tương tự, điền giá trị thiếu (`KNNImputer`).
- **Y tế:** dự đoán bệnh tiểu đường từ chỉ số xét nghiệm, như bài thực hành với bộ Diabetes.
- **Phát hiện bất thường:** One-Class SVM học biên của dữ liệu bình thường để phát hiện điểm lạ.

```quiz
[
  {"q": "SVM chọn siêu phẳng như thế nào?", "options": ["Đi qua trung bình dữ liệu", "Có lề lớn nhất tới các điểm gần nhất", "Có ít support vector nhất", "Ngẫu nhiên"], "answer": 1},
  {"q": "Tăng tham số C trong soft-margin SVM sẽ?", "options": ["Lề rộng hơn, ít overfit hơn", "Phạt vi phạm nặng hơn, lề hẹp hơn, dễ overfit", "Không ảnh hưởng", "Chuyển sang kernel RBF"], "answer": 1},
  {"q": "Kernel trick cho phép?", "options": ["Giảm số chiều", "Tính tích vô hướng trong không gian nhiều chiều mà không tạo tường minh đặc trưng", "Bỏ qua chuẩn hóa", "Huấn luyện không cần nhãn"], "answer": 1},
  {"q": "KNN với K = 1 thường gặp vấn đề gì?", "options": ["Underfitting", "Variance cao, nhạy nhiễu", "Không dự đoán được", "Cần GPU"], "answer": 1},
  {"q": "Vì sao phải chuẩn hóa dữ liệu trước khi dùng KNN?", "options": ["Để chạy nhanh hơn", "Để đặc trưng có thang đo lớn không lấn át khoảng cách", "Vì KNN chỉ nhận số nguyên", "Không cần chuẩn hóa"], "answer": 1}
]
```
