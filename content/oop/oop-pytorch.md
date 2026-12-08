---
objectives:
  - "Làm quen với tensor và các phép toán cơ bản trong PyTorch"
  - "Hiểu vì sao PyTorch dùng OOP: nn.Module, __init__, forward, __call__"
  - "Tự viết các lớp kích hoạt (Sigmoid, Softmax) kế thừa nn.Module"
  - "Xây dựng mô hình nhiều lớp bằng cách lồng các module"
---

## PyTorch và tensor

**PyTorch** là framework Deep Learning phổ biến nhất trong nghiên cứu. Cấu trúc dữ liệu trung tâm là **tensor** — mảng nhiều chiều giống NumPy nhưng chạy được trên GPU và hỗ trợ **tự động tính đạo hàm (autograd)**.

```python
import torch

x = torch.tensor([1.0, 5.0, -4.0])
print(x.shape, x.dtype)          # torch.Size([3]) torch.float32
print(torch.sigmoid(x))          # tensor([0.7311, 0.9933, 0.0180])

a = torch.rand(2, 3)
b = torch.ones(3, 4)
print((a @ b).shape)             # torch.Size([2, 4])  — nhân ma trận
```

## Mọi thứ trong PyTorch là object

```python
import torch.nn as nn

layer = nn.Linear(in_features=3, out_features=2)   # tạo object
print(layer.weight.shape, layer.bias.shape)         # (2, 3), (2,)
y = layer(torch.rand(4, 3))                         # gọi object như hàm
print(y.shape)                                      # torch.Size([4, 2])
```

`layer(x)` hoạt động được vì `nn.Module` cài đặt magic method `__call__`, bên trong gọi `self.forward(x)` (kèm các hook). Đây chính là OOP:

- **Đóng gói:** trọng số `weight`, `bias` nằm trong object.
- **Kế thừa:** mọi layer, mọi model đều kế thừa `nn.Module`.
- **Đa hình:** mọi module đều có `forward()` nhưng mỗi loại tính khác nhau.

## Tự viết lớp Sigmoid

Bài tập Module 1 – Week 3: cài đặt Sigmoid theo công thức $\sigma(x) = \dfrac{1}{1 + e^{-x}}$.

```python
import torch
import torch.nn as nn

class MySigmoid(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 1 / (1 + torch.exp(-x))

data = torch.tensor([1.0, 5.0, -4.0])
sigmoid = MySigmoid()
print(sigmoid(data))     # tensor([0.7311, 0.9933, 0.0180])
```

## Softmax và Softmax ổn định số học

Softmax biến vector điểm số (logits) thành phân phối xác suất:

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

Khi $x_i$ lớn, $e^{x_i}$ tràn số (overflow). Mẹo: trừ đi giá trị lớn nhất — kết quả không đổi nhưng ổn định:

$$
\text{softmax}(x)_i = \frac{e^{x_i - c}}{\sum_j e^{x_j - c}} \quad \text{với } c = \max_j x_j
$$

```python
class Softmax(nn.Module):
    def forward(self, x):
        exp_x = torch.exp(x)
        return exp_x / exp_x.sum()

class SoftmaxStable(nn.Module):
    def forward(self, x):
        c = torch.max(x)
        exp_x = torch.exp(x - c)
        return exp_x / exp_x.sum()

data = torch.tensor([1.0, 2.0, 3.0])
print(Softmax()(data))        # tensor([0.0900, 0.2447, 0.6652])
print(SoftmaxStable()(data))  # tensor([0.0900, 0.2447, 0.6652])
print(Softmax()(torch.tensor([1000.0, 1001.0])))        # nan (tràn số)
print(SoftmaxStable()(torch.tensor([1000.0, 1001.0])))  # tensor([0.2689, 0.7311])
```

## Xây dựng một mô hình hoàn chỉnh

Model cũng là một `nn.Module` chứa các module con — **thành phần (composition)**:

```python
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

model = MLP(in_dim=4, hidden=16, n_classes=3)
print(model)
print(sum(p.numel() for p in model.parameters()))   # 4*16+16 + 16*3+3 = 131
logits = model(torch.rand(8, 4))
print(logits.shape)   # torch.Size([8, 3])
```

Vì `fc1`, `fc2` được gán làm thuộc tính, PyTorch tự động đăng ký tham số của chúng → `model.parameters()` trả về toàn bộ trọng số để optimizer cập nhật. Ta sẽ huấn luyện mô hình như thế này ở bài **Mạng nơ-ron & lan truyền ngược**.

## Vòng lặp huấn luyện (xem trước)

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(100):
    logits = model(X)              # forward
    loss = loss_fn(logits, y)
    optimizer.zero_grad()
    loss.backward()                # autograd tính gradient
    optimizer.step()               # cập nhật trọng số
```

## Ứng dụng thực tế

- **Xây mô hình tùy biến:** mọi mạng trong PyTorch, từ CNN nhận diện ảnh tới Transformer, đều kế thừa `nn.Module`.
- **Lớp và hàm loss tự định nghĩa:** khi nghiên cứu cần activation hoặc loss mới (ví dụ Focal Loss cho dữ liệu mất cân bằng).
- **Dataset tùy biến:** kế thừa `Dataset` để đọc ảnh, nhãn từ cấu trúc thư mục riêng của dự án.
- **Tái sử dụng khối mạng:** đóng gói một block (Conv–BN–ReLU) thành class rồi ghép thành mạng sâu như ResNet.

```quiz
[
  {"q": "torch.sigmoid(torch.tensor([5.0, 3.0])) xấp xỉ bằng?", "options": ["[0.0900, 0.9526]", "[0.9933, 0.6652]", "[0.9933, 0.9526]", "[0.1900, 0.2447]"], "answer": 2},
  {"q": "Phương thức nào bắt buộc cài đặt khi kế thừa nn.Module?", "options": ["__call__", "forward", "backward", "train"], "answer": 1},
  {"q": "Vì sao SoftmaxStable trừ đi max(x)?", "options": ["Để kết quả lớn hơn", "Tránh tràn số khi tính exp", "Để tổng bằng 0", "Để tăng tốc GPU"], "answer": 1},
  {"q": "Softmax([1, 2, 3]) phần tử cuối xấp xỉ?", "options": ["0.0900", "0.2447", "0.6652", "0.3333"], "answer": 2},
  {"q": "nn.Linear(3, 2) có bao nhiêu tham số?", "options": ["5", "6", "8", "9"], "answer": 2, "explain": "Weight 2×3 = 6 cộng bias 2 = 8."}
]
```
