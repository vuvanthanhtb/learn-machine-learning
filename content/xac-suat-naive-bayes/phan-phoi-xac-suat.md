---
objectives:
  - "Áp dụng quy tắc nhân, công thức cộng xác suất và xác suất có điều kiện vào các bài toán đếm"
  - "Phân biệt biến ngẫu nhiên rời rạc/liên tục, hàm PMF, PDF và CDF"
  - "Tính kỳ vọng, phương sai, độ lệch chuẩn từ bảng phân phối xác suất"
  - "Nhận diện các phân phối Uniform, Bernoulli, Binomial, Poisson, Exponential, Normal và quy tắc 3σ"
  - "Hiểu định lý giới hạn trung tâm (CLT) — nền tảng cho kiểm định giả thuyết"
---

## Khởi động: giải tích tổ hợp

**Quy tắc nhân:** nếu một việc gồm nhiều bước độc lập, số cách thực hiện bằng tích số lựa chọn của từng bước.

> **Ví dụ (slide Essential Math):** chọn xe mới với 2 dòng xe (sedan, hatchback), 5 màu và 3 mẫu → $2 \times 5 \times 3 = 30$ cách. Nếu **không được chọn hatchback màu đen**, loại bỏ $1 \times 1 \times 3 = 3$ tổ hợp → còn $27$ cách.

**Công thức cộng:** $P(A \cup B) = P(A) + P(B) - P(A \cap B)$.

> Lớp 40 học sinh: 20 em chơi LoL, 15 em chơi CSGO, 30 em chơi ít nhất một game. Số em chơi cả hai: $|A \cap B| = 20 + 15 - 30 = 5$.

**Xác suất có điều kiện:** $P(A \mid B) = \dfrac{P(A \cap B)}{P(B)}$.

> Tung xúc xắc, biết ra mặt chẵn. Xác suất mặt đó chia hết cho 3: $P(\{6\}) / P(\{2,4,6\}) = \frac{1/6}{1/2} = \frac{1}{3}$.
>
> Nhóm 12 người: 5 nam, 7 nữ, 8 người độc thân, 3 nam đã kết hôn → có $5 - 3 = 2$ nam độc thân. Chọn ngẫu nhiên một người độc thân, xác suất đó là nam: $2/8 = 0.25$.

Ba khái niệm hay bị nhầm:

| Quan hệ | Định nghĩa | Ví dụ |
|---|---|---|
| **Độc lập** | $P(A \cap B) = P(A)P(B)$ | Tung đồng xu ngửa & xúc xắc ra 6 |
| **Xung khắc** | $A \cap B = \varnothing$ | Phe Người thắng & phe Sói thắng (Ma Sói) |
| **Đối lập** | Xung khắc **và** $P(A) + P(\bar A) = 1$ | Messi vô địch / không vô địch World Cup |

Hai sự kiện xung khắc (có xác suất dương) **không bao giờ** độc lập: biết A xảy ra thì chắc chắn B không xảy ra.

## Biến ngẫu nhiên và luật phân phối

**Biến ngẫu nhiên** $X$ gán một con số cho mỗi kết cục của phép thử.

- **Rời rạc** (số bàn thắng, số email spam) → mô tả bằng **hàm khối lượng xác suất** (PMF) $p(x) = P(X = x)$.
- **Liên tục** (chiều cao, nhiệt độ) → mô tả bằng **hàm mật độ xác suất** (PDF) $f(x)$; xác suất là *diện tích*: $P(a \le X \le b) = \int_a^b f(x)\,dx$, và $P(X = a) = 0$.
- **Hàm phân phối tích lũy** (CDF) dùng cho cả hai: $F(x) = P(X \le x)$.

**Ví dụ — bảng phân phối:** $X$ là số bàn thắng đội tuyển Việt Nam ghi vào lưới Lào.

| $X$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| $P(X)$ | 0.15 | 0.40 | 0.30 | 0.15 |

## Kỳ vọng, phương sai, độ lệch chuẩn

$$
E[X] = \sum_x x\,p(x) \;\;\Big(\text{liên tục: } \int x f(x)\,dx\Big), \qquad
\operatorname{Var}(X) = E[X^2] - (E[X])^2, \qquad \sigma = \sqrt{\operatorname{Var}(X)}
$$

Với bảng trên:

- $E[X] = 0(0.15) + 1(0.4) + 2(0.3) + 3(0.15) = 1.45$ bàn.
- $E[X^2] = 0 + 0.4 + 1.2 + 1.35 = 2.95$.
- $\operatorname{Var}(X) = 2.95 - 1.45^2 = 0.8475$, nên $\sigma \approx 0.921$.

```python
import numpy as np
x = np.array([0, 1, 2, 3]); p = np.array([0.15, 0.4, 0.3, 0.15])
E = (x * p).sum()
Var = (x**2 * p).sum() - E**2
print(E, Var, np.sqrt(Var))   # 1.45 0.8475 0.9206
```

Ngoài ra còn **mode** (giá trị có xác suất lớn nhất, ở đây là 1), **median** và **tứ phân vị** (xem bài Thống kê mô tả).

## Các phân phối thông dụng

| Phân phối | Mô hình hóa | PMF / PDF | $E[X]$ | $\operatorname{Var}(X)$ |
|---|---|---|---|---|
| Uniform $U(a,b)$ | Mọi giá trị đồng khả năng | $\frac{1}{b-a}$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ |
| Bernoulli $B(p)$ | Một lần thử thành công/thất bại | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ |
| Binomial $B(n,p)$ | **Số lần thành công** trong $n$ lần thử | $\binom{n}{x}p^x(1-p)^{n-x}$ | $np$ | $np(1-p)$ |
| Poisson $P(\lambda)$ | **Số lần xảy ra** trong một đơn vị thời gian | $\frac{e^{-\lambda}\lambda^x}{x!}$ | $\lambda$ | $\lambda$ |
| Exponential $E(\lambda)$ | **Thời gian chờ** giữa hai sự kiện Poisson | $\lambda e^{-\lambda x}$ | $1/\lambda$ | $1/\lambda^2$ |
| Normal $N(\mu, \sigma^2)$ | Tổng của nhiều yếu tố ngẫu nhiên nhỏ | $\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mu$ | $\sigma^2$ |

Một số mối liên hệ quan trọng:

- **Bernoulli vs Binomial:** Binomial là tổng của $n$ biến Bernoulli độc lập.
- **Binomial → Poisson:** khi $n$ lớn và $p$ nhỏ (ví dụ $n > 20, p < 0.05$), $B(n,p) \approx P(np)$ — số vụ tai nạn giao thông là ví dụ kinh điển.
- **Poisson vs Exponential:** Poisson đếm *số sự kiện*, Exponential đo *thời gian giữa hai sự kiện*.
- **Binomial → Normal:** khi $np \ge 5$ và $n(1-p) \ge 5$, $B(n,p) \approx N\big(np,\; np(1-p)\big)$.

**Quy tắc 3σ:** với $X \sim N(\mu, \sigma^2)$, khoảng 68% giá trị nằm trong $\mu \pm \sigma$, 95% trong $\mu \pm 2\sigma$ và **99.7%** trong $\mu \pm 3\sigma$. Vì vậy điểm nằm ngoài $\mu \pm 3\sigma$ thường bị xem là **ngoại lai** (outlier).

```python
from scipy import stats
print(stats.binom.pmf(3, n=10, p=0.5))      # P(3 lần ngửa trong 10 lần tung) ≈ 0.117
print(stats.poisson.pmf(2, mu=4))           # P(2 sự kiện | trung bình 4) ≈ 0.147
print(stats.norm.cdf(1.96) - stats.norm.cdf(-1.96))   # ≈ 0.95
```

## Định lý giới hạn trung tâm (CLT)

> Nếu lấy mẫu kích thước $n$ đủ lớn (thường $n \ge 30$) thì **trung bình mẫu** $\bar X$ xấp xỉ trung bình tổng thể, và **phân phối của $\bar X$ tiệm cận phân phối chuẩn**, *bất kể* tổng thể có phân phối gì:
>
> $$\bar X \sim N\!\left(\mu,\; \frac{\sigma^2}{n}\right)$$

Đại lượng $\sigma / \sqrt{n}$ gọi là **sai số chuẩn** (standard error): muốn ước lượng chính xác gấp đôi, cần lấy mẫu lớn gấp bốn.

```python
import numpy as np
rng = np.random.default_rng(0)
population = rng.exponential(scale=2.0, size=1_000_000)   # lệch phải, không chuẩn
means = [rng.choice(population, 30).mean() for _ in range(5000)]
print(np.mean(means), np.std(means))   # ≈ 2.0 và ≈ 2/√30 ≈ 0.365 — histogram có dạng chuông
```

CLT là lý do kiểm định Z/T (bài tiếp theo) dùng được cho nhiều loại dữ liệu thực tế.

## Biến ngẫu nhiên nhiều chiều

Với hai biến $X, Y$ ta có **phân phối đồng thời** (joint PDF/CDF), và nếu $X, Y$ độc lập thì $f(x, y) = f_X(x) f_Y(y)$. Mức độ liên hệ tuyến tính được đo bằng:

$$
\operatorname{Cov}(X,Y) = E[XY] - E[X]E[Y], \qquad \rho_{XY} = \frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y} \in [-1, 1]
$$

> **Độc lập ⇒ không tương quan**, nhưng **không tương quan ⇏ độc lập**. Ví dụ $X \sim U(-1, 1)$ và $Y = X^2$: $\operatorname{Cov}(X,Y) = 0$ dù $Y$ hoàn toàn phụ thuộc vào $X$.

## Ứng dụng thực tế

- **Binomial:** tỉ lệ sản phẩm lỗi trong một lô hàng, số khách click trên số lần hiển thị quảng cáo.
- **Poisson:** số cuộc gọi đến tổng đài mỗi giờ, số giao dịch mỗi phút, dùng để bố trí nhân sự và tài nguyên server.
- **Normal:** chiều cao, sai số đo lường; nhiều mô hình giả định nhiễu phân phối chuẩn.
- **Định lý giới hạn trung tâm:** cơ sở để xây khoảng tin cậy và kiểm định A/B (bài Kiểm định giả thuyết, M07).
- **Mô hình sinh:** VAE, mô hình khuếch tán lấy mẫu từ phân phối chuẩn để sinh ảnh mới.

## Bài tập

1. Xác suất một sản phẩm lỗi là 2%. Lô 200 sản phẩm: tính xác suất có đúng 3 sản phẩm lỗi bằng Binomial, rồi xấp xỉ bằng Poisson và so sánh.
2. Chiều cao nam giới $\sim N(170, 6^2)$ cm. Tỉ lệ người cao trên 182 cm là bao nhiêu?
3. Mô phỏng CLT với phân phối Uniform(0, 1) và $n = 2, 5, 30$; vẽ histogram của trung bình mẫu.

```quiz
[
  {"q": "Lớp 40 học sinh: 20 chơi LoL, 15 chơi CSGO, 30 chơi ít nhất một game. Bao nhiêu em chơi cả hai?", "options": ["5", "10", "15", "35"], "answer": 0, "explain": "|A∩B| = 20 + 15 − 30 = 5"},
  {"q": "Với bảng X = 0,1,2,3 và P = 0.15, 0.4, 0.3, 0.15, kỳ vọng E[X] bằng?", "options": ["1.5", "1.45", "1.2", "2.95"], "answer": 1},
  {"q": "Phân phối nào mô hình hóa thời gian chờ giữa hai sự kiện xảy ra ngẫu nhiên?", "options": ["Poisson", "Binomial", "Exponential", "Bernoulli"], "answer": 2},
  {"q": "Theo quy tắc 3σ, tỉ lệ giá trị nằm trong μ ± 3σ của phân phối chuẩn xấp xỉ?", "options": ["68%", "95%", "99.7%", "100%"], "answer": 2},
  {"q": "Định lý giới hạn trung tâm nói rằng phân phối của trung bình mẫu khi n lớn sẽ?", "options": ["Giống phân phối tổng thể", "Tiệm cận phân phối chuẩn", "Là phân phối đều", "Là phân phối Poisson"], "answer": 1},
  {"q": "Hai biến có hiệp phương sai bằng 0 thì?", "options": ["Chắc chắn độc lập", "Không có quan hệ tuyến tính, nhưng có thể vẫn phụ thuộc", "Bằng nhau", "Xung khắc"], "answer": 1}
]
```
