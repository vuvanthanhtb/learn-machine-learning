---
objectives:
  - "Phát biểu bài toán học có giám sát và mô hình hồi quy tuyến tính"
  - "Hiểu hàm mất mát MSE, gradient và thuật toán Gradient Descent"
  - "Cài đặt hồi quy tuyến tính bằng NumPy (vector hóa) và bằng scikit-learn"
  - "Nhận biết overfitting/underfitting, regularization và tầm quan trọng của chuẩn hóa dữ liệu"
---

## Quy trình học có giám sát

Cho tập dữ liệu $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$. Ta chọn một **mô hình** $f_\theta$ có tham số $\theta$, một **hàm mất mát** $L(\theta)$ đo độ sai, và một **thuật toán tối ưu** để tìm $\theta$ làm $L$ nhỏ nhất.

$$
\text{Mô hình} + \text{Loss} + \text{Tối ưu} = \text{Machine Learning}
$$

Bài này nối lại các kiến thức trước: dữ liệu Advertising và hệ phương trình tuyến tính (M05), MSE (M01), đạo hàm (hàm kích hoạt), chuẩn hóa (M07).

## Mô hình hồi quy tuyến tính

$$
\hat y = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b = \mathbf{w}^\top \mathbf{x} + b
$$

Ví dụ: $\widehat{\text{Sales}} = w_1 \cdot TV + w_2 \cdot Radio + w_3 \cdot Newspaper + b$.

Hàm mất mát MSE trên $n$ mẫu:

$$
L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n (\hat y_i - y_i)^2
$$

## Gradient Descent

Gradient $\nabla L$ chỉ hướng **tăng nhanh nhất** của hàm mất mát. Đi **ngược** gradient một bước nhỏ sẽ làm $L$ giảm:

$$
\theta \leftarrow \theta - \eta\, \nabla_\theta L
$$

với $\eta$ là **learning rate**. Với hồi quy tuyến tính một biến $\hat y = wx + b$:

$$
\frac{\partial L}{\partial w} = \frac{2}{n}\sum_i (\hat y_i - y_i)\,x_i \qquad
\frac{\partial L}{\partial b} = \frac{2}{n}\sum_i (\hat y_i - y_i)
$$

```explainer
gradient-descent
```

```demo
gradient-descent
```

- $\eta$ quá nhỏ → hội tụ rất chậm. $\eta$ quá lớn → dao động, **phân kỳ** (thử $\eta \ge 1$ trong demo).
- **Batch GD** dùng toàn bộ dữ liệu mỗi bước; **Stochastic GD (SGD)** dùng 1 mẫu; **Mini-batch GD** dùng một nhóm nhỏ (32, 64…) — lựa chọn mặc định trong Deep Learning.

## Cài đặt vector hóa bằng NumPy

Gộp bias vào trọng số bằng cách thêm cột 1 vào $X$: $\hat{\mathbf{y}} = X\boldsymbol\theta$, $\nabla L = \frac{2}{n} X^\top (X\boldsymbol\theta - \mathbf{y})$.

```python
import numpy as np

data = np.genfromtxt("advertising.csv", delimiter=",", skip_header=1)
X, y = data[:, :3], data[:, 3]

# chuẩn hóa z-score để các đặc trưng cùng thang đo
X = (X - X.mean(axis=0)) / X.std(axis=0)
X = np.c_[np.ones(len(X)), X]                    # thêm cột bias
theta = np.zeros(X.shape[1])

lr, epochs, losses = 0.1, 200, []
for _ in range(epochs):
    y_hat = X @ theta
    grad = 2 / len(y) * X.T @ (y_hat - y)
    theta -= lr * grad
    losses.append(np.mean((y_hat - y) ** 2))

print(theta.round(3), losses[-1])
```

> Không chuẩn hóa, đặc trưng TV (0–300) lấn át Radio (0–50): mặt loss bị “kéo dài” và gradient descent zig-zag rất chậm.

### Nghiệm đóng (Normal Equation)

Hồi quy tuyến tính có nghiệm chính xác: $\boldsymbol\theta^* = (X^\top X)^{-1} X^\top \mathbf{y}$ — dùng `np.linalg.lstsq`. Gradient descent vẫn quan trọng vì nó mở rộng được cho mọi mô hình (mạng nơ-ron không có nghiệm đóng).

## scikit-learn

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

X_tr, X_te, y_tr, y_te = train_test_split(data[:, :3], y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_tr, y_tr)
pred = model.predict(X_te)
print(model.coef_, model.intercept_)
print("RMSE:", mean_squared_error(y_te, pred) ** 0.5, "R2:", r2_score(y_te, pred))
```

$R^2 = 1 - \dfrac{\sum (y - \hat y)^2}{\sum (y - \bar y)^2}$: tỉ lệ phương sai của $y$ mà mô hình giải thích được.

## Overfitting, underfitting và regularization

- **Underfitting:** mô hình quá đơn giản, sai nhiều cả train và test (bias cao).
- **Overfitting:** mô hình “học thuộc” nhiễu, train rất tốt nhưng test kém (variance cao) — ví dụ hồi quy đa thức bậc 15 trên 20 điểm.

Regularization phạt trọng số lớn:

$$
\text{Ridge (L2): } L + \lambda \sum_j w_j^2 \qquad \text{Lasso (L1): } L + \lambda \sum_j |w_j|
$$

Lasso có xu hướng đưa nhiều trọng số về đúng 0 → tự động chọn đặc trưng.

## Ứng dụng thực tế

- **Bất động sản:** ước tính giá nhà theo diện tích, số phòng, vị trí.
- **Marketing:** dự đoán doanh số theo ngân sách quảng cáo từng kênh, hệ số cho biết kênh nào hiệu quả nhất.
- **Kinh tế và kinh doanh:** dự báo nhu cầu, tác động của giá lên lượng bán.
- **Diễn giải được:** mỗi hệ số cho biết đặc trưng ảnh hưởng thế nào tới kết quả, rất quan trọng khi cần giải thích cho người ra quyết định.

```quiz
[
  {"q": "Quy tắc cập nhật của Gradient Descent?", "options": ["θ ← θ + η∇L", "θ ← θ − η∇L", "θ ← η∇L", "θ ← θ / ∇L"], "answer": 1},
  {"q": "Learning rate quá lớn có thể dẫn đến?", "options": ["Hội tụ chậm hơn", "Phân kỳ, loss tăng", "Underfitting", "Không ảnh hưởng"], "answer": 1},
  {"q": "Với ŷ = wx + b và MSE, ∂L/∂b bằng?", "options": ["(2/n)Σ(ŷ−y)x", "(2/n)Σ(ŷ−y)", "Σ(ŷ−y)²", "2w"], "answer": 1},
  {"q": "Mô hình train rất tốt nhưng test kém là dấu hiệu của?", "options": ["Underfitting", "Overfitting", "Dữ liệu chuẩn hóa", "Learning rate nhỏ"], "answer": 1},
  {"q": "Regularization nào có xu hướng đưa trọng số về đúng 0?", "options": ["Ridge (L2)", "Lasso (L1)", "Dropout", "Batch norm"], "answer": 1}
]
```
