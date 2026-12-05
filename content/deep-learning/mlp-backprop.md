---
objectives:
  - "Hiểu perceptron, giới hạn tuyến tính (bài toán XOR) và mạng nhiều lớp (MLP)"
  - "Thực hiện lan truyền xuôi (forward) và lan truyền ngược (backpropagation) bằng quy tắc chuỗi"
  - "Cài đặt MLP từ đầu bằng NumPy và bằng PyTorch"
  - "Nắm các kỹ thuật huấn luyện: khởi tạo, optimizer (SGD, Adam), dropout, early stopping"
---

## Từ perceptron đến MLP

Một **nơ-ron** tính $a = f(\mathbf{w}^\top \mathbf{x} + b)$ — đúng là logistic regression khi $f$ là sigmoid. Một nơ-ron chỉ tạo được **biên quyết định tuyến tính**, nên không giải được XOR:

| $x_1$ | $x_2$ | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

**Multi-Layer Perceptron (MLP)** xếp chồng các lớp nơ-ron với **hàm kích hoạt phi tuyến** (ReLU, tanh — M01). Định lý xấp xỉ phổ quát: MLP một lớp ẩn đủ rộng xấp xỉ được mọi hàm liên tục.

$$
\mathbf{h} = f(W_1 \mathbf{x} + \mathbf{b}_1), \qquad \hat{y} = \sigma(W_2 \mathbf{h} + b_2)
$$

```demo
neural-net
```

## Lan truyền ngược (Backpropagation)

Để dùng gradient descent, cần $\partial L / \partial W$ cho **mọi** trọng số. Backprop áp dụng **quy tắc chuỗi** từ đầu ra ngược về đầu vào, tái sử dụng các kết quả trung gian:

$$
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial \hat y}\cdot\frac{\partial \hat y}{\partial \mathbf{h}}\cdot\frac{\partial \mathbf{h}}{\partial W_1}
$$

Với BCE + sigmoid ở đầu ra, tanh ở lớp ẩn ($z_2 = W_2\mathbf{h} + b_2$, $z_1 = W_1\mathbf{x} + b_1$):

$$
\delta_2 = \hat y - y, \qquad \frac{\partial L}{\partial W_2} = \delta_2\, \mathbf{h}^\top
$$

$$
\boldsymbol\delta_1 = (W_2^\top \delta_2) \odot (1 - \mathbf{h}^2), \qquad \frac{\partial L}{\partial W_1} = \boldsymbol\delta_1\, \mathbf{x}^\top
$$

$(1 - \mathbf{h}^2)$ là đạo hàm của tanh. Nếu đạo hàm hàm kích hoạt quá nhỏ (sigmoid ở vùng bão hòa), tích qua nhiều lớp tiến về 0 → **vanishing gradient** — lý do ReLU thống trị lớp ẩn.

## MLP từ đầu bằng NumPy

```python
import numpy as np

rng = np.random.default_rng(0)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

H = 4
W1 = rng.normal(0, 1, (2, H)); b1 = np.zeros(H)
W2 = rng.normal(0, 1, (H, 1)); b2 = np.zeros(1)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
lr = 0.5

for epoch in range(5000):
    # forward
    h = np.tanh(X @ W1 + b1)
    p = sigmoid(h @ W2 + b2)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    # backward
    d2 = (p - y) / len(X)
    dW2 = h.T @ d2;  db2 = d2.sum(0)
    d1 = (d2 @ W2.T) * (1 - h ** 2)
    dW1 = X.T @ d1;  db1 = d1.sum(0)
    # update
    W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2

print(loss, p.round(3).ravel())     # ~[0, 1, 1, 0]
```

## Cùng bài toán với PyTorch

PyTorch tự động tính gradient (**autograd**) — ta chỉ viết forward (OOP với `nn.Module` — M03):

```python
import torch, torch.nn as nn

X_t = torch.tensor(X, dtype=torch.float32); y_t = torch.tensor(y, dtype=torch.float32)
model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
loss_fn = nn.BCEWithLogitsLoss()          # sigmoid + BCE, ổn định số học
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(1000):
    loss = loss_fn(model(X_t), y_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(torch.sigmoid(model(X_t)).detach().round(decimals=3).ravel())
```

## Kỹ thuật huấn luyện

| Vấn đề | Giải pháp |
|---|---|
| Khởi tạo kém (gradient tắt/bùng nổ) | Xavier/Glorot (tanh), He/Kaiming (ReLU) |
| Hội tụ chậm | Optimizer Momentum, **Adam**; learning-rate schedule |
| Overfitting | **Dropout**, weight decay (L2), data augmentation, **early stopping** |
| Phân phối kích hoạt thay đổi | Batch Normalization / Layer Normalization |
| Dữ liệu lớn | Mini-batch với `DataLoader`, huấn luyện trên GPU |

```python
model = nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(128, 10),                        # logits cho 10 chữ số (MNIST)
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
```

Luôn vẽ **learning curve** (loss train & validation theo epoch): hai đường tách xa nhau là dấu hiệu overfitting.

## Ứng dụng thực tế

- **Dữ liệu dạng bảng:** dự đoán churn, chấm điểm rủi ro khi dữ liệu lớn và quan hệ phi tuyến phức tạp.
- **Thành phần của mọi mạng hiện đại:** khối feed-forward trong Transformer, đầu phân loại của CNN đều là MLP.
- **Backpropagation** là thuật toán huấn luyện chung cho mọi mạng nơ-ron, từ nhận dạng giọng nói đến LLM.
- **Hệ thống gợi ý:** các mô hình như Wide & Deep dùng MLP kết hợp embedding người dùng và sản phẩm.

```quiz
[
  {"q": "Vì sao một perceptron đơn không giải được XOR?", "options": ["Thiếu dữ liệu", "XOR không phân tách tuyến tính được", "Learning rate quá nhỏ", "Sigmoid không khả vi"], "answer": 1},
  {"q": "Backpropagation dựa trên quy tắc toán học nào?", "options": ["Định lý Bayes", "Quy tắc chuỗi (chain rule)", "Bất đẳng thức tam giác", "Định lý Pythagoras"], "answer": 1},
  {"q": "Đạo hàm của tanh(z) là?", "options": ["tanh(z)", "1 − tanh²(z)", "σ(z)(1−σ(z))", "1"], "answer": 1},
  {"q": "Trong PyTorch, lệnh nào tính gradient?", "options": ["optimizer.step()", "loss.backward()", "model.eval()", "optimizer.zero_grad()"], "answer": 1},
  {"q": "Loss validation tăng trong khi loss train vẫn giảm là dấu hiệu?", "options": ["Underfitting", "Overfitting", "Learning rate quá nhỏ", "Dữ liệu chuẩn hóa sai"], "answer": 1}
]
```
