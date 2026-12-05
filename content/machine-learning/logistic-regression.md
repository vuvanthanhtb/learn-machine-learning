---
objectives:
  - "Mở rộng hồi quy tuyến tính thành phân loại nhị phân bằng hàm sigmoid"
  - "Hiểu Binary Cross-Entropy và đạo hàm gọn đẹp của nó"
  - "Mở rộng sang nhiều lớp với Softmax Regression"
  - "Đánh giá mô hình phân loại: confusion matrix, precision, recall, F1, ROC-AUC, cross-validation"
---

## Từ hồi quy đến phân loại

Muốn dự đoán **xác suất** $P(y = 1 \mid \mathbf{x}) \in (0, 1)$, ta đưa đầu ra tuyến tính qua **sigmoid** (đã gặp ở M01):

$$
z = \mathbf{w}^\top\mathbf{x} + b, \qquad \hat p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Dự đoán lớp 1 khi $\hat p \ge 0.5 \iff z \ge 0$. Tập $\{\mathbf{x} : \mathbf{w}^\top\mathbf{x} + b = 0\}$ là **biên quyết định (decision boundary)** — một đường thẳng (siêu phẳng).

## Binary Cross-Entropy

MSE + sigmoid cho mặt loss không lồi. Ta dùng **Binary Cross-Entropy** (từ Maximum Likelihood):

$$
L = -\frac{1}{n}\sum_{i=1}^n \Big[y_i \log \hat p_i + (1 - y_i)\log(1 - \hat p_i)\Big]
$$

Đạo hàm cực kỳ gọn — cùng dạng với hồi quy tuyến tính:

$$
\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{n}\sum_i (\hat p_i - y_i)\,\mathbf{x}_i, \qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (\hat p_i - y_i)
$$

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logistic(X, y, lr=0.1, epochs=1000):
    X = np.c_[np.ones(len(X)), X]
    theta = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = sigmoid(X @ theta)
        theta -= lr * X.T @ (p - y) / len(y)
    return theta

def predict_proba(X, theta):
    return sigmoid(np.c_[np.ones(len(X)), X] @ theta)
```

```demo
logistic
```

## Softmax Regression (nhiều lớp)

Với $K$ lớp, mỗi lớp có vector trọng số riêng; softmax biến $K$ điểm số thành phân phối xác suất:

$$
P(y = k \mid \mathbf{x}) = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad
L = -\frac{1}{n}\sum_i \log P(y = y_i \mid \mathbf{x}_i)
$$

Đây chính là lớp cuối của hầu hết mạng nơ-ron phân loại (`nn.Linear` + `nn.CrossEntropyLoss`).

## Đánh giá mô hình phân loại

**Confusion matrix** và các chỉ số (đã học ở M01):

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad
\text{Precision} = \frac{TP}{TP + FP}, \quad
\text{Recall} = \frac{TP}{TP + FN}
$$

**Đánh đổi precision – recall:** giảm ngưỡng quyết định → bắt được nhiều positive hơn (recall ↑) nhưng nhiều báo động giả hơn (precision ↓). Chọn ngưỡng theo chi phí thực tế:

- Sàng lọc ung thư: ưu tiên **recall** (không bỏ sót).
- Lọc spam: ưu tiên **precision** (không chặn nhầm email quan trọng).

**ROC curve** vẽ TPR (recall) theo FPR $= \frac{FP}{FP + TN}$ khi thay đổi ngưỡng; **AUC** là diện tích dưới đường — xác suất mô hình xếp một mẫu positive ngẫu nhiên cao hơn một mẫu negative ngẫu nhiên.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
clf.fit(X_tr, y_tr)
print(confusion_matrix(y_te, clf.predict(X_te)))
print(classification_report(y_te, clf.predict(X_te)))
print("AUC:", roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
print("5-fold CV:", cross_val_score(clf, X, y, cv=5).mean())
```

**K-fold cross-validation:** chia dữ liệu thành K phần, lần lượt dùng mỗi phần làm validation — ước lượng ổn định hơn một lần chia train/test.

> **Data leakage:** chuẩn hóa (fit scaler) trên toàn bộ dữ liệu trước khi chia sẽ làm rò rỉ thông tin của tập test. Dùng `Pipeline` để mọi bước tiền xử lý chỉ học từ tập train.

## Ứng dụng thực tế

- **Ngân hàng:** chấm điểm tín dụng, ước tính xác suất khách hàng vỡ nợ; hệ số dễ giải thích cho cơ quan quản lý.
- **Quảng cáo trực tuyến:** dự đoán xác suất người dùng click quảng cáo (CTR).
- **Y tế:** ước tính nguy cơ mắc bệnh tim, tiểu đường từ chỉ số sức khỏe.
- **Chăm sóc khách hàng:** dự đoán khách hàng rời bỏ dịch vụ để chủ động giữ chân.

```quiz
[
  {"q": "Đầu ra của logistic regression trước khi áp ngưỡng là?", "options": ["Nhãn 0/1", "Xác suất trong (0, 1)", "Số thực bất kỳ", "Vector one-hot"], "answer": 1},
  {"q": "Biên quyết định của logistic regression (ngưỡng 0.5) là tập điểm thỏa?", "options": ["wᵀx + b = 0.5", "wᵀx + b = 0", "σ(z) = 0", "z = 1"], "answer": 1},
  {"q": "Gradient của BCE theo w là?", "options": ["(1/n)Σ(p̂−y)x", "(1/n)Σ(p̂−y)²", "Σ log p̂", "σ'(z)"], "answer": 0},
  {"q": "Giảm ngưỡng quyết định từ 0.5 xuống 0.2 thường làm?", "options": ["Recall tăng, precision giảm", "Recall giảm, precision tăng", "Cả hai tăng", "Không đổi"], "answer": 0},
  {"q": "Fit StandardScaler trên toàn bộ dữ liệu trước khi chia train/test gây ra?", "options": ["Underfitting", "Data leakage", "Vanishing gradient", "Không vấn đề gì"], "answer": 1}
]
```
