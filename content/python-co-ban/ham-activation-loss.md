---
objectives:
  - "Viết hàm Python có tham số mặc định, `*args`, giá trị trả về và kiểm tra đầu vào"
  - "Cài đặt Precision, Recall, F1-score — bộ chỉ số đánh giá mô hình phân loại"
  - "Hiểu và cài đặt các hàm kích hoạt Sigmoid, ReLU, ELU cùng ưu/nhược điểm"
  - "Cài đặt các hàm mất mát MAE, MSE, RMSE cho bài toán hồi quy"
---

## Hàm (function) trong Python

Hàm là **khối mã được đặt tên**, chỉ chạy khi được gọi. Hàm giúp tái sử dụng code, chia bài toán lớn thành các phần nhỏ và dễ kiểm thử.

```python
def greet(name):
    return "Hello " + name

print(greet("An"))  # Hello An
```

Hai kiểu tham số hay gặp:

```python
def say_hello(name="bạn"):      # tham số mặc định (default argument)
    print("Chào", name)

def sum_all(*args):             # nhận số lượng tham số tùy ý -> tuple
    return sum(args)

say_hello()            # Chào bạn
print(sum_all(1, 2, 3))  # 6
```

Một số hàm dựng sẵn (built-in) dùng liên tục: `type(x)`, `len(s)`, `int()`, `float()`, `str()`, `range(start, stop)`, cùng các module `math`, `random`.

> **Thói quen tốt:** luôn kiểm tra đầu vào (input validation) trước khi tính toán. Trong ML, dữ liệu sai kiểu hoặc phép chia cho 0 là nguồn lỗi rất phổ biến.

## Đánh giá mô hình phân loại: Precision, Recall, F1

Với bài toán phân loại nhị phân, ta đếm 4 loại kết quả:

| | Dự đoán Positive | Dự đoán Negative |
|---|---|---|
| **Thực tế Positive** | TP (True Positive) | FN (False Negative) |
| **Thực tế Negative** | FP (False Positive) | TN (True Negative) |

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

- **Precision** — trong những mẫu mô hình *nói là* positive, bao nhiêu phần trăm đúng?
- **Recall** — trong những mẫu *thực sự* positive, mô hình bắt được bao nhiêu?
- **F1** — trung bình điều hòa (harmonic mean) của hai chỉ số trên, phạt nặng khi một trong hai thấp.

Bài tập Module 1 – Week 1 yêu cầu viết hàm `evaluate_f1_components(tp, fp, fn)` có kiểm tra kiểu dữ liệu và giá trị âm:

```python
def evaluate_f1_components(tp, fp, fn):
    # 1) kiểm tra kiểu dữ liệu
    for name, value in (("tp", tp), ("fp", fp), ("fn", fn)):
        if not isinstance(value, int):
            print(f"{name} must be int")
            return
    # 2) kiểm tra giá trị không âm
    if tp < 0 or fp < 0 or fn < 0:
        print("tp and fp and fn must be greater than or equal zero")
        return
    # 3) tránh chia cho 0
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    print(f"precision is {precision}")
    print(f"recall is {recall}")
    print(f"f1-score is {f1}")
    return precision, recall, f1

evaluate_f1_components(tp=2, fp=3, fn=4)
# precision is 0.4
# recall is 0.3333333333333333
# f1-score is 0.3636363636363636
```

## Hàm kích hoạt (activation function)

Trong mạng nơ-ron, mỗi nơ-ron tính tổng có trọng số $z = w \cdot x + b$ rồi đưa qua một **hàm kích hoạt phi tuyến**. Nếu không có tính phi tuyến, chồng bao nhiêu lớp tuyến tính thì vẫn chỉ là một phép biến đổi tuyến tính.

### Sigmoid

$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\,(1 - \sigma(x))
$$

- **Ưu điểm:** đầu ra trong khoảng $(0, 1)$ → diễn giải như xác suất; dùng cho phân loại nhị phân.
- **Nhược điểm:** *vanishing gradient* — khi $|x|$ lớn, đạo hàm tiến về 0 làm mạng học rất chậm; tâm không đối xứng tại 0.

### ReLU (Rectified Linear Unit)

$$
\text{relu}(x) = \begin{cases} 0 & x \le 0 \\ x & x > 0 \end{cases}
$$

- **Ưu điểm:** tính toán cực nhanh, giảm vanishing gradient → lựa chọn mặc định cho lớp ẩn.
- **Nhược điểm:** *dying ReLU* — nơ-ron có thể luôn trả về 0 và “chết” vĩnh viễn.

### ELU (Exponential Linear Unit)

$$
\text{ELU}(x) = \begin{cases} \alpha (e^{x} - 1) & x \le 0 \\ x & x > 0 \end{cases}
$$

- Có đầu ra âm nên phân phối kích hoạt cân bằng hơn, giảm vanishing gradient ở miền âm.
- Tốn chi phí tính `exp` hơn ReLU; cần chọn $\alpha$ bằng thực nghiệm.

```demo
activation
```

Cài đặt theo yêu cầu bài tập (dùng `math.e`, $\alpha = 0.01$, kiểm tra input bằng hàm `is_number`):

```python
import math

def is_number(n):
    try:
        float(n)
    except ValueError:
        return False
    return True

def interactive_activation_function():
    x = input("Input x = ")
    if not is_number(x):
        print("x must be a number")
        return
    x = float(x)
    name = input("Input activation Function (sigmoid|relu|elu): ")
    alpha = 0.01
    if name == "sigmoid":
        result = 1 / (1 + math.e ** (-x))
    elif name == "relu":
        result = x if x > 0 else 0
    elif name == "elu":
        result = x if x > 0 else alpha * (math.e ** x - 1)
    else:
        print(f"{name} is not supported")
        return
    print(f"{name}: f({x}) = {result}")
```

## Hàm mất mát (loss function) cho hồi quy

Hàm mất mát đo **mô hình sai bao nhiêu**. Với $n$ mẫu, mỗi mẫu có giá trị thật $y_i$ và giá trị dự đoán $\hat y_i$:

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat y_i| \qquad
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat y_i)^2 \qquad
\text{RMSE} = \sqrt{\text{MSE}}
$$

- **MAE** ít nhạy với ngoại lai (outlier); **MSE** phạt nặng sai số lớn và khả vi mượt → dùng nhiều khi huấn luyện; **RMSE** cùng đơn vị với $y$ nên dễ diễn giải.

```python
import random, math

def calc_loss(num_samples, loss_name):
    if not str(num_samples).isnumeric():
        print("number of samples must be an integer number")
        return
    num_samples = int(num_samples)
    total = 0
    for i in range(num_samples):
        predict = random.uniform(0, 10)
        target = random.uniform(0, 10)
        if loss_name == "MAE":
            loss = abs(target - predict)
        else:  # MSE / RMSE
            loss = (target - predict) ** 2
        total += loss
        print(f"loss name: {loss_name}, sample: {i}, pred: {predict}, target: {target}, loss: {loss}")
    final = total / num_samples
    if loss_name == "RMSE":
        final = math.sqrt(final)
    print(f"final {loss_name}: {final}")
```

```demo
metrics
```

## Ứng dụng thực tế

- **Đánh giá mô hình y tế:** sàng lọc ung thư ưu tiên **Recall** (không bỏ sót bệnh nhân), còn lọc spam ưu tiên **Precision** (không đưa nhầm email quan trọng vào thư rác).
- **Activation trong mạng nơ-ron:** ReLU ở lớp ẩn của gần như mọi mạng thị giác máy tính, sigmoid ở đầu ra bài toán nhị phân (click / không click quảng cáo).
- **Loss cho bài toán hồi quy:** MAE dự báo doanh thu (bền với ngoại lai), MSE dự đoán giá nhà (phạt nặng sai số lớn).
- **Đóng gói thành hàm** giúp tái sử dụng cùng một metric cho nhiều thí nghiệm và so sánh mô hình công bằng.

## Bài tập thực hành

1. Viết hàm tính xấp xỉ $\sin(x)$, $\cos(x)$, $\sinh(x)$, $\cosh(x)$ bằng chuỗi Taylor với $n$ số hạng, so sánh với `math.sin`.
2. Viết hàm `md_nre(y, y_hat, n, p)` tính Mean Difference of n-th Root Error: $\left(\sqrt[n]{y} - \sqrt[n]{\hat y}\right)^p$.
3. Mở rộng `interactive_activation_function` để hỗ trợ `tanh` và `leaky_relu`.

```quiz
[
  {"q": "Với tp=2, fp=3, fn=4, Precision bằng?", "options": ["0.3333", "0.4", "0.3636", "0.5"], "answer": 1, "explain": "Precision = 2 / (2 + 3) = 0.4"},
  {"q": "Hàm kích hoạt nào có đầu ra nằm trong khoảng (0, 1)?", "options": ["ReLU", "ELU", "Sigmoid", "Leaky ReLU"], "answer": 2},
  {"q": "Hiện tượng 'dying ReLU' là gì?", "options": ["Đạo hàm bùng nổ", "Nơ-ron luôn trả về 0 với mọi đầu vào", "Đầu ra luôn âm", "Tốc độ tính toán quá chậm"], "answer": 1},
  {"q": "Hàm mất mát nào phạt nặng nhất các sai số lớn?", "options": ["MAE", "MSE", "Accuracy", "F1"], "answer": 1, "explain": "MSE bình phương sai số nên sai số lớn bị khuếch đại."},
  {"q": "sigmoid(0) bằng?", "options": ["0", "0.5", "1", "e"], "answer": 1}
]
```
