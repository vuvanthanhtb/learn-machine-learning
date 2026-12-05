---
objectives:
  - "Phát biểu cặp giả thuyết H₀ / H₁ cho kiểm định hai phía, lệch trái, lệch phải"
  - "Hiểu sai lầm loại I (α), loại II (β), lực kiểm định và vì sao nói “chưa đủ cơ sở bác bỏ H₀”"
  - "Thực hiện kiểm định Z (đã biết σ) và kiểm định T (chưa biết σ) theo 5 bước"
  - "Diễn giải p-value và dùng scipy.stats để kiểm định"
---

## Giả thuyết thống kê

- **Giả thuyết (hypothesis):** một mệnh đề cần kiểm tra đúng/sai.
- **Giả thuyết thống kê:** giả thuyết về một biến ngẫu nhiên. Loại *tham số* nói về kỳ vọng, phương sai, tỉ lệ…; loại *phi tham số* nói về dạng phân phối.
- **Kiểm định giả thuyết:** dùng dữ liệu mẫu để quyết định có bác bỏ giả thuyết hay không.

Ta luôn đặt một cặp giả thuyết:

| Loại kiểm định | $H_0$ (giả thuyết gốc) | $H_1$ (đối thuyết) |
|---|---|---|
| Hai phía | $\theta = \theta_0$ | $\theta \ne \theta_0$ |
| Lệch phải | $\theta = \theta_0$ (hoặc $\le$) | $\theta > \theta_0$ |
| Lệch trái | $\theta = \theta_0$ (hoặc $\ge$) | $\theta < \theta_0$ |

> **Ví dụ 1:** Nghiên cứu cho rằng chiều cao trung bình của người Anh là 175 cm; đo 50 người được trung bình 172 cm. Đặt $H_0: \mu = 175$, $H_1: \mu \ne 175$ (hai phía).
>
> **Ví dụ 2:** Công ty công bố lương trung bình 10 triệu/tháng; hỏi 20 nhân viên được trung bình 9.5 triệu. Nghi ngờ công ty trả thấp hơn công bố → $H_0: \mu = 10$, $H_1: \mu < 10$ (lệch trái).

## Quyết định và sai lầm

Kết luận chỉ có hai dạng: **bác bỏ $H_0$** hoặc **chưa đủ cơ sở để bác bỏ $H_0$** — không bao giờ nói “chấp nhận $H_0$”.

> Vì sao? Giống phiên tòa: $H_0$ là “bị cáo vô tội”. Thiếu bằng chứng không chứng minh được bị cáo vô tội, chỉ là chưa đủ để kết tội. Hay loài tôm hùm cây Úc từng bị cho là đã tuyệt chủng ($H_0$) cho tới khi người ta tìm thấy chúng trên đảo Ball's Pyramid năm 2001: “chưa thấy” không có nghĩa là “không có”.

| | $H_0$ đúng | $H_0$ sai |
|---|---|---|
| **Bác bỏ $H_0$** | Sai lầm loại I — xác suất $\alpha$ | Đúng — xác suất $1 - \beta$ (**lực kiểm định**) |
| **Không bác bỏ $H_0$** | Đúng — xác suất $1 - \alpha$ | Sai lầm loại II — xác suất $\beta$ |

$\alpha$ gọi là **mức ý nghĩa**, thường chọn 0.05 hoặc 0.01. Cơ sở lập luận là **nguyên lý xác suất nhỏ**: một biến cố có xác suất rất nhỏ thì coi như không xảy ra trong một lần thử. Nếu dữ liệu quan sát được rất khó xảy ra khi $H_0$ đúng, ta bác bỏ $H_0$ — đây chính là **phương pháp phản chứng** trong toán học.

## Năm bước kiểm định Z

Áp dụng khi kiểm định trung bình $\mu$ với phương sai tổng thể $\sigma^2$ **đã biết**, và $X$ có phân phối chuẩn **hoặc** $n > 30$ (nhờ CLT).

1. **Đặt giả thuyết** $H_0$ và $H_1$.
2. **Chọn tiêu chuẩn kiểm định.** Nếu $H_0$ đúng thì
   $$Z = \frac{\bar X - \mu_0}{\sigma / \sqrt{n}} \sim N(0, 1)$$
3. **Xác định miền bác bỏ** $W_\alpha$ sao cho $P(Z \in W_\alpha \mid H_0) = \alpha$:
   - Hai phía: $|Z| > z_{\alpha/2}$; với $\alpha = 0.05$ thì $z_{0.025} = 1.96$.
   - Một phía: $Z > z_\alpha$ hoặc $Z < -z_\alpha$; với $\alpha = 0.05$ thì $z_{0.05} = 1.645$.
4. **Tính giá trị quan sát** $z_{qs}$ từ mẫu.
5. **So sánh và kết luận:** $z_{qs} \in W_\alpha$ thì bác bỏ $H_0$, ngược lại thì chưa đủ cơ sở bác bỏ.

```demo
z-test
```

### Lời giải các bài tập Z-test trong slide

| Bài toán | $H_1$ | $z_{qs}$ | Miền bác bỏ | Kết luận |
|---|---|---|---|---|
| Gói hàng: $\mu_0 = 453$g, $\sigma = 36$, $n = 81$, $\bar x = 448$, $\alpha = 5\%$ | $\mu < 453$ | $\frac{448 - 453}{36/9} = -1.25$ | $Z < -1.645$ | Chưa đủ cơ sở kết luận đóng gói thiếu |
| Bảo hiểm: $\mu_0 = 8500$, $\sigma = 2600$, $n = 25$, $\bar x = 8900$ | $\mu \ne 8500$ | $0.77$ | $\lvert Z\rvert > 1.96$ | Chưa đủ cơ sở bác bỏ thông báo |
| Thùng: $\mu_0 = 55$L, $\sigma = 6$, $n = 36$, $\bar x = 49$, $\alpha = 0.1\%$ | $\mu < 55$ | $-6.0$ | $Z < -3.09$ | **Bác bỏ** — ông chủ nói sai |
| Máy: $\mu_0 = 100$g, $\sigma = 2$, $n = 100$, $\bar x = 100.4$ | $\mu > 100$ | $2.0$ | $Z > 1.645$ | **Bác bỏ** — trọng lượng có tăng |
| Bóng đèn: $\mu_0 = 1600$h, $\sigma = 90$, $n = 100$, $\bar x = 1580$ | $\mu \ne 1600$ | $-2.22$ | $\lvert Z\rvert > 1.96$ | **Bác bỏ** — công bố không đúng |

## p-value

Thay vì so với giá trị tới hạn, ta có thể tính **p-value** — xác suất (khi $H_0$ đúng) quan sát được kết quả *cực đoan ít nhất bằng* kết quả hiện có:

- Hai phía: $p = 2\,(1 - \Phi(|z_{qs}|))$.
- Lệch phải: $p = 1 - \Phi(z_{qs})$; lệch trái: $p = \Phi(z_{qs})$.

**Quy tắc:** $p < \alpha$ thì bác bỏ $H_0$. Ở bài bóng đèn, $p = 2(1 - \Phi(2.22)) \approx 0.026 < 0.05$, nên bác bỏ $H_0$.

> p-value **không phải** xác suất $H_0$ đúng. Nó chỉ cho biết dữ liệu “bất thường” đến mức nào nếu $H_0$ đúng.

## Kiểm định T: khi không biết σ

Thực tế ta hiếm khi biết $\sigma$ của tổng thể, nên thay bằng **độ lệch chuẩn mẫu hiệu chỉnh** $S$ (chia cho $n - 1$, xem bài Thống kê mô tả):

$$
T = \frac{\bar X - \mu_0}{S / \sqrt{n}} \sim t(n-1), \qquad S^2 = \frac{1}{n-1}\sum_{i=1}^{n}(X_i - \bar X)^2
$$

Giá trị tới hạn tra bảng **Student** với $n - 1$ bậc tự do: $z_\alpha \to t_\alpha^{(n-1)}$. Phân phối $t$ có đuôi dày hơn chuẩn, và tiến về $N(0, 1)$ khi $n$ lớn.

| Bài toán | $H_1$ | $t_{qs}$ | Tới hạn ($\alpha = 5\%$) | Kết luận |
|---|---|---|---|---|
| Sữa bò: $\mu_0 = 14$, $n = 25$, $\bar x = 12.5$, $s = 2.5$ | $\mu < 14$ | $-3.0$ | $-t^{(24)}_{0.05} = -1.711$ | **Bác bỏ** — sản lượng giảm |
| Lúa: $\mu_0 = 39$, $n = 41$, $\bar x = 39.5$, $s = 1.2$ | $\mu > 39$ | $2.67$ | $t^{(40)}_{0.05} = 1.684$ | **Bác bỏ** — năng suất tăng |
| Bộ tộc: $\mu_0 = 160$, $n = 16$, $\bar x = 164.25$, $s = 6.25$ | $\mu > 160$ | $2.72$ | $t^{(15)}_{0.05} = 1.753$ | **Bác bỏ** — cao hơn 160 cm |

| | Z-test | T-test |
|---|---|---|
| Phương sai tổng thể | Đã biết $\sigma^2$ | Chưa biết, dùng $S^2$ |
| Phân phối của thống kê | $N(0, 1)$ | Student $t(n-1)$ |
| Khi nào dùng | $n$ lớn hoặc biết $\sigma$ | $n$ nhỏ, dữ liệu xấp xỉ chuẩn |

## Kiểm định với Python

```python
import numpy as np
from scipy import stats

# Z-test (bài bóng đèn)
z = (1580 - 1600) / (90 / np.sqrt(100))
p = 2 * (1 - stats.norm.cdf(abs(z)))
print(f"z = {z:.3f}, p = {p:.4f}")              # z = -2.222, p = 0.0263

# T-test (bài sữa bò) từ số liệu tóm tắt
t = (12.5 - 14) / (2.5 / np.sqrt(25))
p = stats.t.cdf(t, df=24)                        # lệch trái
print(f"t = {t:.2f}, p = {p:.4f}")              # t = -3.00, p ≈ 0.0031

# T-test trực tiếp từ dữ liệu thô
sample = np.array([0.95]*9 + [0.97]*31 + [0.99]*40 + [1.01]*15 + [1.03]*3 + [1.05]*2)
print(stats.ttest_1samp(sample, popmean=1.0))   # bài máy đóng gói 1 kg
```

## Ứng dụng trong ML

- **A/B testing:** phiên bản mô hình mới có thực sự làm tăng tỉ lệ click không, hay chỉ do ngẫu nhiên?
- **So sánh mô hình:** paired t-test trên điểm của các fold cross-validation.
- **Chọn đặc trưng:** kiểm định $\chi^2$ (`SelectKBest(chi2)`) hoặc ANOVA F-test (`f_classif`) loại các đặc trưng không liên quan tới nhãn.

## Ứng dụng thực tế

- **Thương mại điện tử:** kiểm tra nút “Mua ngay” màu mới có thực sự làm tăng tỉ lệ chuyển đổi.
- **Y học:** thử nghiệm lâm sàng xác định thuốc mới có hiệu quả hơn giả dược với mức ý nghĩa cho trước.
- **Sản xuất:** kiểm tra trọng lượng trung bình của sản phẩm có đúng như công bố.
- **Giáo dục:** so sánh điểm trung bình của hai phương pháp dạy học.

```quiz
[
  {"q": "Nghi ngờ công ty trả lương thấp hơn 10 triệu đã công bố. Cặp giả thuyết đúng là?", "options": ["H₀: μ = 10, H₁: μ ≠ 10", "H₀: μ = 10, H₁: μ < 10", "H₀: μ < 10, H₁: μ = 10", "H₀: μ = 9.5, H₁: μ < 9.5"], "answer": 1},
  {"q": "Sai lầm loại I là?", "options": ["Không bác bỏ H₀ khi H₀ sai", "Bác bỏ H₀ khi H₀ đúng", "Chọn sai α", "Chọn mẫu quá nhỏ"], "answer": 1},
  {"q": "Kiểm định hai phía với α = 0.05, giá trị tới hạn z bằng?", "options": ["1.645", "1.96", "2.58", "3.09"], "answer": 1},
  {"q": "μ₀ = 453, σ = 36, n = 81, x̄ = 448. Giá trị Z quan sát?", "options": ["-0.14", "-1.25", "-5", "1.25"], "answer": 1, "explain": "Z = (448 − 453) / (36/√81) = −5/4 = −1.25"},
  {"q": "Khi nào dùng T-test thay vì Z-test?", "options": ["Khi biết σ của tổng thể", "Khi không biết σ và dùng độ lệch chuẩn mẫu S", "Khi n > 1000", "Khi dữ liệu là hạng mục"], "answer": 1},
  {"q": "p-value = 0.03 với α = 0.05 thì?", "options": ["Bác bỏ H₀", "Chấp nhận H₀", "Chưa đủ cơ sở bác bỏ H₀", "Phải tăng α"], "answer": 0}
]
```
