---
objectives:
  - "Nắm các khái niệm phép thử, không gian mẫu, biến cố, xác suất"
  - "Tính xác suất hợp, giao, có điều kiện; hiểu tính độc lập"
  - "Áp dụng công thức xác suất toàn phần và định lý Bayes"
  - "Làm quen biến ngẫu nhiên và các phân phối Bernoulli, Binomial, Gaussian"
---

## Khái niệm cơ bản

- **Phép thử (experiment):** hành động có kết quả ngẫu nhiên — tung đồng xu, gieo xúc xắc.
- **Không gian mẫu $\Omega$:** tập mọi kết quả có thể. Gieo xúc xắc: $\Omega = \{1,2,3,4,5,6\}$.
- **Biến cố (event) $A$:** tập con của $\Omega$. “Ra số chẵn”: $A = \{2, 4, 6\}$.

Với các kết quả đồng khả năng:

$$
P(A) = \frac{|A|}{|\Omega|} \in [0, 1], \qquad P(\Omega) = 1, \qquad P(\bar A) = 1 - P(A)
$$

## Hợp, giao và xác suất có điều kiện

$$
P(A \cup B) = P(A) + P(B) - P(A \cap B)
$$

**Xác suất có điều kiện** — xác suất $A$ xảy ra *khi biết* $B$ đã xảy ra:

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} \quad\Rightarrow\quad P(A \cap B) = P(A \mid B)\,P(B)
$$

**Độc lập:** $A$ và $B$ độc lập khi $P(A \cap B) = P(A)\,P(B)$, tương đương $P(A \mid B) = P(A)$.

Ví dụ: gieo 2 xúc xắc. $P(\text{tổng} = 8 \mid \text{xúc xắc 1} = 3) = P(\text{xúc xắc 2} = 5) = 1/6$.

## Xác suất toàn phần và định lý Bayes

Nếu $B_1, \dots, B_k$ là một phân hoạch của $\Omega$:

$$
P(A) = \sum_{i} P(A \mid B_i)\,P(B_i)
$$

**Định lý Bayes** — đảo chiều xác suất có điều kiện:

$$
\underbrace{P(H \mid E)}_{\text{posterior}} = \frac{\overbrace{P(E \mid H)}^{\text{likelihood}}\;\overbrace{P(H)}^{\text{prior}}}{\underbrace{P(E)}_{\text{evidence}}}
$$

### Ví dụ: xét nghiệm bệnh

Bệnh hiếm gặp 1% dân số. Xét nghiệm đúng 99% với người bệnh (sensitivity) và cho dương tính giả 5% với người khỏe. Một người có kết quả **dương tính** — xác suất thực sự bị bệnh?

$$
P(B \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} = \frac{0.0099}{0.0594} \approx 16.7\%
$$

Chỉ ~17%! Vì bệnh quá hiếm (prior nhỏ), phần lớn ca dương tính là dương tính giả. Bỏ qua prior là sai lầm suy luận phổ biến (base rate fallacy).

```python
p_d = 0.01; sens = 0.99; fpr = 0.05
p_pos = sens * p_d + fpr * (1 - p_d)
print(sens * p_d / p_pos)     # 0.1666...
```

## Biến ngẫu nhiên và phân phối

**Biến ngẫu nhiên** $X$ gán một số cho mỗi kết quả. Kỳ vọng và phương sai:

$$
E[X] = \sum_x x\,P(X = x), \qquad \text{Var}(X) = E[(X - E[X])^2]
$$

| Phân phối | Mô tả | Xác suất / mật độ | $E[X]$ |
|---|---|---|---|
| Bernoulli$(p)$ | 1 phép thử thành công/thất bại | $p^x (1-p)^{1-x}$ | $p$ |
| Binomial$(n, p)$ | số lần thành công trong $n$ phép thử | $\binom{n}{k} p^k (1-p)^{n-k}$ | $np$ |
| Gaussian$(\mu, \sigma^2)$ | phân phối chuẩn liên tục | $\frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mu$ |

```python
import numpy as np
from math import comb

# Xác suất có đúng 3 mặt ngửa khi tung 5 đồng xu
print(comb(5, 3) * 0.5**3 * 0.5**2)      # 0.3125

# Mô phỏng Monte Carlo
rng = np.random.default_rng(0)
flips = rng.integers(0, 2, size=(100_000, 5))
print((flips.sum(axis=1) == 3).mean())   # ≈ 0.3125

def gaussian_pdf(x, mu, sigma):
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)
```

## Xác suất trong AI

- **Phân loại:** mô hình trả về $P(y \mid x)$ (softmax, sigmoid).
- **Naive Bayes:** áp dụng trực tiếp định lý Bayes — bài tiếp theo.
- **Mô hình ngôn ngữ:** dự đoán $P(\text{từ tiếp theo} \mid \text{các từ trước})$.
- **Hàm mất mát:** cross-entropy xuất phát từ maximum likelihood.

## Ứng dụng thực tế

- **Chẩn đoán y khoa:** định lý Bayes cho biết xác suất thật sự mắc bệnh khi xét nghiệm dương tính, phụ thuộc mạnh vào tỉ lệ mắc bệnh trong cộng đồng.
- **Bảo hiểm:** ước tính xác suất xảy ra sự cố để định giá phí bảo hiểm.
- **Lọc spam:** tính $P(\text{spam} \mid \text{từ})$ từ tần suất các từ trong email.
- **Dự báo thời tiết:** “70% khả năng mưa” là một xác suất được ước lượng từ dữ liệu và mô hình.

```quiz
[
  {"q": "Gieo 1 xúc xắc. P(số chẵn hoặc số > 4)?", "options": ["1/2", "2/3", "5/6", "1/3"], "answer": 1, "explain": "{2,4,6} ∪ {5,6} = {2,4,5,6} → 4/6"},
  {"q": "A, B độc lập khi?", "options": ["P(A∩B) = 0", "P(A∩B) = P(A)P(B)", "P(A) = P(B)", "P(A∪B) = 1"], "answer": 1},
  {"q": "Trong định lý Bayes, P(H) gọi là?", "options": ["Posterior", "Likelihood", "Prior", "Evidence"], "answer": 2},
  {"q": "Tung 5 đồng xu cân đối, xác suất đúng 3 mặt ngửa?", "options": ["0.5", "0.3125", "0.15625", "0.6"], "answer": 1},
  {"q": "Kỳ vọng của Binomial(n=10, p=0.3)?", "options": ["0.3", "3", "7", "2.1"], "answer": 1}
]
```
