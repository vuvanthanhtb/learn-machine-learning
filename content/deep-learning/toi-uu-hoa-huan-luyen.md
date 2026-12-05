---
objectives:
  - "Chọn hàm loss phù hợp: MAE, MSE, Huber cho hồi quy; Cross-Entropy cho phân loại"
  - "Phân biệt Batch, Stochastic và Mini-batch Gradient Descent"
  - "Hiểu các khó khăn: local minima, saddle point, ravine, và cách Momentum, AdaGrad, RMSProp, Adam giải quyết"
  - "Nhận biết và xử lý vanishing / exploding gradients, gradient clipping"
---

## Từ linear classifier tới neuron

Bài tập `deeplearning_ex1.py` dùng bộ QuickDraw để xây một **linear classifier** cực kỳ đơn giản:

1. Tính **ảnh trung bình** của mỗi lớp, ví dụ trung bình mọi bức vẽ xe đạp.
2. Với ảnh mới, tính **tích vô hướng** với từng ảnh trung bình, rồi chọn lớp có điểm cao nhất.

Ảnh trung bình chính là **trọng số** $W$ của mô hình: $\text{score} = W\mathbf{x} + \mathbf{b}$. Một **neuron** = linear classifier + **activation function**. Xếp nhiều neuron thành lớp, rồi chồng nhiều lớp, ta được mạng nơ-ron (bài MLP).

Nhưng $W$ tốt không đến từ việc lấy trung bình. Nó đến từ việc **tối ưu hàm loss**.

## Hàm loss

| Bài toán | Loss | Công thức | Ghi chú |
|---|---|---|---|
| Regression | MAE (L1) | $\frac{1}{n}\sum\lvert y - \hat y\rvert$ | Bền với ngoại lai, gradient không mượt tại 0 |
| Regression | MSE (L2) | $\frac{1}{n}\sum(y - \hat y)^2$ | Phạt nặng sai số lớn |
| Regression | Huber | $\begin{cases}\frac12 e^2 & \lvert e\rvert \le \delta \\ \delta(\lvert e\rvert - \frac12\delta) & \text{khác}\end{cases}$ | Kết hợp: gần 0 như MSE, xa thì như MAE |
| Classification | Cross-Entropy | $-\sum_k y_k \log \hat p_k$ | Đi kèm softmax; `nn.CrossEntropyLoss` nhận **logits** |

Bài tập `deeplearning_ex2.py` yêu cầu tự viết forward pass của mạng 784 → 128 → 256 → 128 → 10, kết thúc bằng **softmax** (tổng xác suất đầu ra phải bằng 1):

```python
import torch
def softmax(x):
    e = torch.exp(x - x.max(dim=1, keepdim=True).values)   # trừ max để tránh tràn số
    return e / e.sum(dim=1, keepdim=True)

h = torch.relu(input_data @ W1 + B1)
h = torch.relu(h @ W2 + B2)
h = torch.relu(h @ W3 + B3)
result = softmax(h @ W4 + B4)          # shape [1, 10], result.sum() == 1
```

## Gradient Descent và ba phiên bản

Gradient $\nabla_\theta L$ chỉ hướng loss **tăng** nhanh nhất, nên ta đi ngược lại:

$$
\theta \leftarrow \theta - \eta\, \nabla_\theta L
$$

| Batch GD | Stochastic GD | Mini-batch GD |
|---|---|---|
| **Tất cả** datapoint được đưa vào cùng lúc để tính gradient | **Từng** datapoint một | **N** datapoint mỗi lần (batch size 32, 64…) |
| Gradient chính xác, nhưng chậm và tốn bộ nhớ | Rất nhiễu, cập nhật nhiều lần | Cân bằng, tận dụng được GPU, nên được dùng phổ biến nhất |

Trong PyTorch, mini-batch chính là `DataLoader(batch_size=...)`. Một **epoch** là một lượt duyệt hết dữ liệu, gồm `len(dataset) / batch_size` **iteration**.

## Những khó khăn của Gradient Descent

- **Learning rate:** quá nhỏ thì hội tụ rất chậm; quá lớn thì dao động hoặc phân kỳ (thử trong demo Gradient Descent ở M09).
- **Local minima:** kẹt ở một đáy cục bộ.
- **Saddle points:** gradient bằng 0 nhưng không phải cực tiểu. Trong không gian nhiều chiều, đây là vấn đề phổ biến hơn local minima.
- **Ravines (khe hẹp):** bề mặt dốc theo một chiều nhưng thoải theo chiều kia, nên GD dao động qua lại hai vách khe mà tiến rất chậm dọc đáy khe.

## Các optimizer cải tiến

**Momentum** tích lũy “vận tốc” như một hòn bi lăn xuống dốc. Các dao động ngược chiều triệt tiêu nhau, còn chuyển động cùng chiều được tăng tốc:

$$
v_t = \beta v_{t-1} + \eta\, g_t, \qquad \theta \leftarrow \theta - v_t \qquad (\beta \approx 0.9)
$$

**AdaGrad** cho mỗi tham số một learning rate riêng, chia cho tổng bình phương gradient đã gặp. Tham số hiếm được cập nhật có bước lớn hơn. Nhược điểm: $G_t$ tăng mãi nên learning rate co về 0.

$$
G_t = G_{t-1} + g_t^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{G_t} + \epsilon}\, g_t
$$

**RMSProp** sửa AdaGrad bằng cách dùng **trung bình trượt** thay cho tổng:

$$
E[g^2]_t = \gamma E[g^2]_{t-1} + (1 - \gamma) g_t^2, \qquad \theta \leftarrow \theta - \frac{\eta}{\sqrt{E[g^2]_t} + \epsilon}\, g_t
$$

**Adam** = Momentum + RMSProp, kèm hiệu chỉnh độ lệch (bias correction) ở các bước đầu:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \quad
\theta \leftarrow \theta - \eta \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

với $\hat m_t = m_t / (1 - \beta_1^t)$, $\hat v_t = v_t / (1 - \beta_2^t)$, mặc định $\beta_1 = 0.9$, $\beta_2 = 0.999$.

```demo
optimizers
```

```python
import torch.optim as optim
optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)       # dùng trong train_cnn.py
optim.RMSprop(model.parameters(), lr=1e-3)
optim.Adam(model.parameters(), lr=1e-3)                      # lựa chọn mặc định tốt
```

## Vanishing và exploding gradients

Backpropagation nhân các đạo hàm qua từng lớp (bài MLP). Qua nhiều lớp:

- **Vanishing:** tích các số nhỏ hơn 1 tiến về 0, nên các lớp đầu gần như không học. Sigmoid là thủ phạm chính, vì $\sigma'(z) \le 0.25$.
- **Exploding:** tích các số lớn hơn 1 bùng nổ.

**Dấu hiệu của exploding gradients:**

- Tham số tăng theo hàm mũ.
- Loss hoặc tham số biến thành `NaN`.
- Loss vẫn lớn dù đã train lâu.

**Nguyên nhân:**

- Khởi tạo trọng số không phù hợp.
- Learning rate quá lớn.
- Hàm loss cho giá trị quá lớn.

**Cách khắc phục:**

| Giải pháp | Chống |
|---|---|
| ReLU và các biến thể (Leaky ReLU, ELU, SWISH) thay cho sigmoid ở lớp ẩn | Vanishing |
| Batch Normalization | Cả hai |
| Khởi tạo trọng số đúng (Xavier, He — bài CNN nâng cao) | Cả hai |
| Regularization | Exploding |
| **Gradient clipping** theo giá trị hoặc theo chuẩn | Exploding |
| Residual connection (ResNet) | Vanishing |

```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # clipping theo chuẩn
# torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=0.5)  # theo giá trị
optimizer.step()
```

## Parameters vs hyperparameters

- **Parameters:** do mô hình **học** được, ví dụ trọng số $W$ và bias $b$.
- **Hyperparameters:** do **bạn chọn** trước khi huấn luyện, ví dụ learning rate, batch size, số epoch, số lớp, số neuron, optimizer, hệ số dropout.

## Ứng dụng thực tế

- **Huấn luyện mô hình lớn:** Adam / AdamW là lựa chọn mặc định cho Transformer và LLM.
- **Thị giác máy tính:** SGD + Momentum vẫn được ưa chuộng khi huấn luyện CNN vì thường tổng quát hóa tốt.
- **Chọn loss theo bài toán:** Huber loss khi dữ liệu có ngoại lai (dự báo giá, cảm biến), Cross-Entropy cho phân loại.
- **Gradient clipping:** gần như bắt buộc khi huấn luyện RNN và Transformer để tránh loss bùng nổ thành NaN.

```quiz
[
  {"q": "nn.CrossEntropyLoss trong PyTorch nhận đầu vào là gì?", "options": ["Xác suất sau softmax", "Logits (chưa qua softmax)", "Nhãn one-hot", "Log xác suất"], "answer": 1},
  {"q": "Mini-batch GD với 50 000 ảnh và batch_size = 100 có bao nhiêu iteration mỗi epoch?", "options": ["100", "500", "5 000", "50 000"], "answer": 1},
  {"q": "Momentum giúp ích nhiều nhất trong tình huống nào?", "options": ["Dữ liệu ít", "Mặt loss có khe hẹp khiến GD dao động", "Mô hình quá nhỏ", "Loss bằng NaN"], "answer": 1},
  {"q": "Adam kết hợp ý tưởng của những optimizer nào?", "options": ["SGD và AdaGrad", "Momentum và RMSProp", "Newton và SGD", "AdaGrad và Dropout"], "answer": 1},
  {"q": "Loss trở thành NaN trong quá trình train thường là dấu hiệu của?", "options": ["Vanishing gradients", "Exploding gradients", "Underfitting", "Batch size quá lớn"], "answer": 1},
  {"q": "Learning rate là parameter hay hyperparameter?", "options": ["Parameter — mô hình tự học", "Hyperparameter — do người huấn luyện chọn", "Cả hai", "Không phải cả hai"], "answer": 1}
]
```
