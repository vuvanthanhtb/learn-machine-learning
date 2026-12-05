---
objectives:
  - "Phân biệt Categorical, Gaussian, Multinomial và Bernoulli Naive Bayes"
  - "Áp dụng Gaussian NB cho dữ liệu liên tục (bộ dữ liệu Iris)"
  - "Áp dụng Multinomial và Bernoulli NB cho văn bản, kèm Laplace smoothing"
  - "Sử dụng scikit-learn để huấn luyện và so sánh các biến thể"
---

## Bốn biến thể, một ý tưởng

Tất cả đều dùng $\hat c = \arg\max_c P(c)\prod_i P(x_i \mid c)$, chỉ khác **cách mô hình hóa $P(x_i \mid c)$**:

| Biến thể | Kiểu đặc trưng | $P(x_i \mid c)$ | Ví dụ |
|---|---|---|---|
| Categorical | Hạng mục (Sunny/Rain…) | Tần suất đếm | Play Tennis, Traffic |
| Gaussian | Số thực liên tục | Phân phối chuẩn $\mathcal{N}(\mu_{ic}, \sigma_{ic}^2)$ | Iris, cảm biến |
| Multinomial | Số đếm (tần suất từ) | Tỉ lệ từ trong lớp | Phân loại văn bản |
| Bernoulli | Nhị phân có/không | $p_{ic}^{x_i}(1-p_{ic})^{1-x_i}$ | Văn bản ngắn, có/không có từ |

## Gaussian Naive Bayes

Với đặc trưng liên tục (chiều dài cánh hoa…), ta giả sử trong mỗi lớp nó phân phối chuẩn và ước lượng **trung bình, phương sai** từ dữ liệu:

$$
P(x_i \mid c) = \frac{1}{\sqrt{2\pi\sigma_{ic}^2}} \exp\!\left(-\frac{(x_i - \mu_{ic})^2}{2\sigma_{ic}^2}\right)
$$

```python
import numpy as np

class GaussianNB:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.prior = np.array([np.mean(y == c) for c in self.classes])
        self.mu = np.array([X[y == c].mean(axis=0) for c in self.classes])
        self.var = np.array([X[y == c].var(axis=0) + 1e-9 for c in self.classes])
        return self

    def predict(self, X):
        # log N(x | mu, var) cho mọi lớp, mọi mẫu — dùng broadcasting
        log_lik = -0.5 * (np.log(2 * np.pi * self.var)[None]
                          + (X[:, None, :] - self.mu[None]) ** 2 / self.var[None]).sum(axis=2)
        return self.classes[np.argmax(np.log(self.prior) + log_lik, axis=1)]

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print((GaussianNB().fit(Xtr, ytr).predict(Xte) == yte).mean())   # ~0.95
```

> Gaussian NB cho kết quả kém khi đặc trưng **lệch mạnh, đa đỉnh** hoặc tương quan chặt — giả định chuẩn và độc lập đều bị vi phạm.

## Multinomial Naive Bayes cho văn bản

Mỗi văn bản là vector đếm $x_w$ = số lần từ $w$ xuất hiện. Xác suất từ $w$ trong lớp $c$, với Laplace smoothing:

$$
P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\sum_{w'} \text{count}(w', c) + \alpha |V|}
$$

$$
\log P(c \mid d) \propto \log P(c) + \sum_{w \in d} x_w \log P(w \mid c)
$$

Từ lặp lại nhiều lần đóng góp nhiều lần — phù hợp văn bản dài.

## Bernoulli Naive Bayes

Mỗi đặc trưng là **có (1) / không (0)** chứa từ $w$. Khác Multinomial, Bernoulli **phạt cả việc vắng mặt** của từ:

$$
P(d \mid c) = \prod_{w \in V} p_{wc}^{x_w} (1 - p_{wc})^{1 - x_w}, \qquad
p_{wc} = \frac{\text{số văn bản lớp } c \text{ chứa } w + \alpha}{\text{số văn bản lớp } c + 2\alpha}
$$

Ví dụ: tính $P(\text{Spam} \mid d)$ cho tài liệu chứa “buy” và “now”, từ điển gồm {buy, now, meeting}: ta nhân $p_{\text{buy}}$, $p_{\text{now}}$ **và** $(1 - p_{\text{meeting}})$.

Bernoulli tốt với văn bản **ngắn** (tin nhắn, tiêu đề); Multinomial thường tốt hơn với văn bản **dài**, tần số từ cao.

## So sánh bằng scikit-learn

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB

texts = ["buy now cheap", "cheap pills buy", "meeting at noon", "lunch meeting tomorrow"]
labels = [1, 1, 0, 0]       # 1 = spam
vec = CountVectorizer()
X = vec.fit_transform(texts)

for model in (MultinomialNB(alpha=1.0), BernoulliNB(alpha=1.0)):
    model.fit(X, labels)
    print(type(model).__name__, model.predict_proba(vec.transform(["buy now"]))[0])
```

## Ứng dụng thực tế

- **Gaussian NB:** phân loại dựa trên đặc trưng liên tục như số đo sinh học, dữ liệu cảm biến.
- **Multinomial NB:** phân loại chủ đề bài báo (thể thao, kinh tế, công nghệ), gắn nhãn ticket hỗ trợ khách hàng theo số lần xuất hiện của từ.
- **Bernoulli NB:** văn bản ngắn như SMS, tiêu đề, nơi chỉ cần biết một từ *có* hay *không* xuất hiện.
- **Học trực tuyến:** `partial_fit` cập nhật mô hình liên tục khi có dữ liệu mới mà không cần huấn luyện lại từ đầu.

```quiz
[
  {"q": "Gaussian Naive Bayes phù hợp nhất với dữ liệu?", "options": ["Văn bản dạng đếm từ", "Đặc trưng liên tục", "Đặc trưng nhị phân", "Ảnh nhị phân"], "answer": 1},
  {"q": "Laplace smoothing trong Multinomial NB làm gì?", "options": ["Chuẩn hóa độ dài văn bản", "Cộng α vào mọi bộ đếm để tránh xác suất 0", "Loại bỏ stop words", "Giảm số chiều"], "answer": 1},
  {"q": "Điểm khác biệt của Bernoulli NB?", "options": ["Dùng phân phối chuẩn", "Tính cả xác suất vắng mặt của từ", "Không cần prior", "Chỉ dùng cho 2 lớp"], "answer": 1},
  {"q": "Với văn bản dài, tần số từ cao, mô hình nào thường hiệu quả hơn?", "options": ["Bernoulli NB", "Multinomial NB", "Gaussian NB", "Như nhau"], "answer": 1}
]
```
