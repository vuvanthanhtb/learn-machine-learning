---
objectives:
  - "Hiểu giả định “ngây thơ” (naive) — các đặc trưng độc lập khi biết lớp"
  - "Huấn luyện Naive Bayes: tính xác suất tiên nghiệm và xác suất có điều kiện bằng đếm"
  - "Dự đoán bằng MAP và cài đặt toàn bộ bằng NumPy trên bộ Play Tennis"
  - "Hiểu vấn đề xác suất bằng 0 và cách khắc phục bằng Laplace smoothing"
---

## Từ Bayes đến Naive Bayes

Mẫu $X$ có các đặc trưng $x_1, \dots, x_n$, cần phân vào một trong các lớp $c \in \{c_1, \dots, c_m\}$. Theo Bayes:

$$
P(c \mid X) = \frac{P(X \mid c)\,P(c)}{P(X)} \propto P(X \mid c)\,P(c)
$$

($P(X)$ như nhau với mọi lớp nên có thể bỏ khi so sánh.) Ước lượng $P(x_1, \dots, x_n \mid c)$ trực tiếp cần lượng dữ liệu khổng lồ. Giả định **naive**: các đặc trưng **độc lập có điều kiện** khi biết lớp:

$$
P(c \mid X) \propto P(c) \prod_{i=1}^{n} P(x_i \mid c)
$$

Dự đoán theo **MAP (Maximum A Posteriori)**:

$$
\hat c = \arg\max_{c} \; P(c) \prod_{i} P(x_i \mid c)
$$

## Bộ dữ liệu Play Tennis

| Day | Outlook | Temperature | Humidity | Wind | PlayTennis |
|---|---|---|---|---|---|
| D1 | Sunny | Hot | High | Weak | No |
| D2 | Sunny | Hot | High | Strong | No |
| D3 | Overcast | Hot | High | Weak | Yes |
| D4 | Rain | Mild | High | Weak | Yes |
| D5 | Rain | Cool | Normal | Weak | Yes |
| D6 | Rain | Cool | Normal | Strong | No |
| D7 | Overcast | Cool | Normal | Strong | Yes |
| D8 | Overcast | Mild | High | Weak | No |
| D9 | Sunny | Cool | Normal | Weak | Yes |
| D10 | Rain | Mild | Normal | Weak | Yes |

Cần dự đoán **D11 = (Sunny, Cool, High, Strong)**.

### Tính tay

**Prior:** $P(\text{Yes}) = 6/10 = 0.6$, $P(\text{No}) = 4/10 = 0.4$.

**Likelihood** (đếm trong từng lớp):

| | Yes (6 ngày) | No (4 ngày) |
|---|---|---|
| Sunny | 1/6 | 2/4 |
| Cool | 3/6 | 1/4 |
| High | 2/6 | 3/4 |
| Strong | 1/6 | 2/4 |

$$
P(\text{Yes} \mid X) \propto 0.6 \cdot \tfrac16 \cdot \tfrac36 \cdot \tfrac26 \cdot \tfrac16 \approx 0.0028
$$

$$
P(\text{No} \mid X) \propto 0.4 \cdot \tfrac24 \cdot \tfrac14 \cdot \tfrac34 \cdot \tfrac24 \approx 0.0188
$$

$0.0188 > 0.0028$ → dự đoán **PlayTennis = No**. Chuẩn hóa: $P(\text{No} \mid X) = 0.0188 / (0.0188 + 0.0028) \approx 87\%$.

```demo
naive-bayes
```

## Cài đặt bằng NumPy

```python
import numpy as np

def create_training_data():
    data = [
        ["Sunny", "Hot", "High", "Weak", "No"],
        ["Sunny", "Hot", "High", "Strong", "No"],
        ["Overcast", "Hot", "High", "Weak", "Yes"],
        ["Rain", "Mild", "High", "Weak", "Yes"],
        ["Rain", "Cool", "Normal", "Weak", "Yes"],
        ["Rain", "Cool", "Normal", "Strong", "No"],
        ["Overcast", "Cool", "Normal", "Strong", "Yes"],
        ["Overcast", "Mild", "High", "Weak", "No"],
        ["Sunny", "Cool", "Normal", "Weak", "Yes"],
        ["Rain", "Mild", "Normal", "Weak", "Yes"],
    ]
    return np.array(data)

def compute_prior_probabilities(train_data):
    class_names = ["No", "Yes"]
    labels = train_data[:, -1]
    return np.array([np.mean(labels == c) for c in class_names])

def compute_conditional_probabilities(train_data):
    class_names = ["No", "Yes"]
    n_features = train_data.shape[1] - 1
    conditional_probs, feature_values = [], []
    for f in range(n_features):
        unique_values = np.unique(train_data[:, f])
        feature_values.append(unique_values)
        probs = np.zeros((len(class_names), len(unique_values)))
        for ci, c in enumerate(class_names):
            rows = train_data[train_data[:, -1] == c]
            for vi, v in enumerate(unique_values):
                probs[ci, vi] = np.mean(rows[:, f] == v)
        conditional_probs.append(probs)
    return conditional_probs, feature_values

def get_feature_index(value, feature_values):
    return np.where(feature_values == value)[0][0]

def train_naive_bayes(train_data):
    prior = compute_prior_probabilities(train_data)
    cond, values = compute_conditional_probabilities(train_data)
    return prior, cond, values

def predict_tennis(X, prior, cond, values):
    class_names = ["No", "Yes"]
    scores = prior.copy()
    for f, x in enumerate(X):
        idx = get_feature_index(x, values[f])
        scores *= cond[f][:, idx]
    return class_names[np.argmax(scores)], scores

data = create_training_data()
prior, cond, values = train_naive_bayes(data)
print(prior)                                   # [0.4 0.6]
print(values[0])                               # ['Overcast' 'Rain' 'Sunny']
print(predict_tennis(["Sunny", "Cool", "High", "Strong"], prior, cond, values))
# ('No', array([0.01875, 0.00277778]))
```

## Vấn đề xác suất bằng 0 và Laplace smoothing

Nếu một giá trị chưa từng xuất hiện cùng lớp $c$ trong dữ liệu huấn luyện (ví dụ $P(\text{Overcast} \mid \text{No})$ trong bộ dữ liệu 14 ngày gốc), tích xác suất bằng 0 và **xóa sạch** mọi bằng chứng khác. **Laplace smoothing** cộng thêm $\alpha$ (thường là 1) vào mỗi bộ đếm:

$$
P(x_i = v \mid c) = \frac{\text{count}(x_i = v, c) + \alpha}{\text{count}(c) + \alpha \cdot K_i}
$$

với $K_i$ là số giá trị khác nhau của đặc trưng $i$. Thử bật $\alpha = 1$ trong demo ở trên.

## Log-xác suất

Nhân nhiều xác suất nhỏ dễ gây **underflow** (về 0 trên máy tính). Ta cộng log thay vì nhân:

$$
\hat c = \arg\max_c \left[\log P(c) + \sum_i \log P(x_i \mid c)\right]
$$

## Ưu, nhược điểm

- ✅ Huấn luyện cực nhanh (chỉ đếm), ít dữ liệu vẫn chạy tốt, dễ giải thích, mạnh với văn bản.
- ❌ Giả định độc lập hiếm khi đúng; xác suất dự đoán thường bị “quá tự tin”.

## Ứng dụng thực tế

- **Lọc thư rác:** một trong những ứng dụng thương mại thành công đầu tiên của Naive Bayes.
- **Phân tích cảm xúc:** phân loại bình luận, đánh giá sản phẩm là tích cực hay tiêu cực.
- **Chẩn đoán sơ bộ:** dự đoán bệnh từ tập triệu chứng, coi các triệu chứng độc lập có điều kiện.
- **Baseline nhanh:** huấn luyện trong vài giây, thường là mô hình đầu tiên để so sánh trước khi thử mô hình phức tạp.

```quiz
[
  {"q": "P(PlayTennis = Yes) và P(PlayTennis = No) lần lượt là?", "options": ["6/10, 4/10", "4/10, 6/10", "6/10, 6/10", "4/10, 4/10"], "answer": 0},
  {"q": "Với X = (Sunny, Cool, High, Strong), P(Yes|X) tỉ lệ với?", "options": ["0.0014", "0.0028", "0.0188", "0.0098"], "answer": 1},
  {"q": "Với X = (Sunny, Cool, High, Strong), P(No|X) tỉ lệ với?", "options": ["0.0014", "0.0028", "0.0188", "0.0098"], "answer": 2},
  {"q": "Giả định 'naive' của Naive Bayes là?", "options": ["Các lớp có xác suất bằng nhau", "Các đặc trưng độc lập khi biết lớp", "Dữ liệu tuân theo phân phối chuẩn", "Không có giá trị thiếu"], "answer": 1},
  {"q": "Vì sao dùng tổng log-xác suất thay vì tích?", "options": ["Để chính xác hơn về mặt lý thuyết", "Tránh underflow khi nhân nhiều số nhỏ", "Để kết quả luôn dương", "Để huấn luyện nhanh hơn"], "answer": 1}
]
```
