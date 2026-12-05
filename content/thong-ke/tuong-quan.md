---
objectives:
  - "Tính hiệp phương sai (covariance) và hệ số tương quan Pearson"
  - "Diễn giải chiều và độ mạnh của tương quan; phân biệt tương quan và nhân quả"
  - "Dùng ma trận tương quan để chọn đặc trưng trên dữ liệu thực tế"
  - "Ứng dụng tương quan để so khớp mẫu (template matching) trong ảnh"
---

## Hiệp phương sai (covariance)

Hiệp phương sai đo hai biến **biến thiên cùng chiều** hay **ngược chiều**:

$$
\text{cov}(X, Y) = \frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar x)(y_i - \bar y)
$$

- $> 0$: $X$ tăng thì $Y$ có xu hướng tăng.
- $< 0$: $X$ tăng thì $Y$ có xu hướng giảm.
- Độ lớn **phụ thuộc đơn vị** (đổi cm sang m thì cov đổi) → khó so sánh.

## Hệ số tương quan Pearson

Chuẩn hóa covariance bằng độ lệch chuẩn để được thước đo không đơn vị:

$$
\rho_{XY} = \frac{\text{cov}(X, Y)}{\sigma_X\,\sigma_Y}
= \frac{n\sum x_i y_i - \sum x_i \sum y_i}{\sqrt{n\sum x_i^2 - (\sum x_i)^2}\;\sqrt{n\sum y_i^2 - (\sum y_i)^2}} \in [-1, 1]
$$

| $\lvert\rho\rvert$ | Mức độ |
|---|---|
| 0.0 – 0.3 | Yếu |
| 0.3 – 0.7 | Trung bình |
| 0.7 – 1.0 | Mạnh |

```python
import numpy as np

def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    num = n * np.sum(x * y) - np.sum(x) * np.sum(y)
    den = np.sqrt(n * np.sum(x**2) - np.sum(x)**2) * np.sqrt(n * np.sum(y**2) - np.sum(y)**2)
    return num / den

X = [-2, -5, -11, 6, 4, 15, 9]
Y = [4, 25, 121, 36, 16, 225, 81]
print(round(correlation(X, Y), 2))       # 0.42
print(np.corrcoef(X, Y)[0, 1])           # kiểm tra bằng NumPy
```

> Pearson chỉ đo quan hệ **tuyến tính**. Ở ví dụ trên $Y = X^2$ — phụ thuộc hoàn toàn nhưng $\rho$ chỉ 0.42. Luôn vẽ scatter plot trước khi kết luận!

```demo
correlation
```

## Tương quan ≠ nhân quả

Doanh số kem và số vụ đuối nước tương quan dương mạnh — nhưng ăn kem không gây đuối nước. Cả hai cùng do **biến gây nhiễu** (confounder): mùa hè nóng. Muốn kết luận nhân quả cần thí nghiệm có kiểm soát (A/B test) hoặc phương pháp suy luận nhân quả.

## Ma trận tương quan trên dữ liệu bảng

Bài tập Module 2 – Week 3 dùng bộ **Advertising**:

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("advertising.csv")
print(data.corr().round(2))
#            TV  Radio  Newspaper  Sales
# TV       1.00   0.05       0.06   0.90
# Radio    0.05   1.00       0.35   0.35
# ...
sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.show()
```

Đọc kết quả:

- **TV ↔ Sales = 0.90:** đặc trưng dự báo mạnh nhất cho doanh số.
- Tương quan của một biến với chính nó luôn bằng 1 (đường chéo).
- Hai đặc trưng **tương quan rất cao với nhau** (đa cộng tuyến) mang thông tin trùng lặp — có thể bỏ bớt một.

## Ứng dụng trong ảnh: so khớp mẫu

Coi hai vùng ảnh là hai vector pixel, tương quan cao nghĩa là hai vùng giống nhau (bất kể độ sáng tổng thể, vì đã trừ trung bình và chia độ lệch chuẩn). Kỹ thuật **template matching** trượt mẫu nhỏ trên ảnh lớn và tính tương quan tại mọi vị trí:

```python
import cv2
img = cv2.imread("scene.jpg", 0)
template = cv2.imread("face.jpg", 0)
res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)   # tương quan chuẩn hóa
_, max_val, _, max_loc = cv2.minMaxLoc(res)
print(max_val, max_loc)
```

Ngoài ra tương quan còn dùng để so sánh độ giống nhau giữa các văn bản (trên vector TF-IDF) và phân tích quan hệ giữa các đặc trưng trước khi huấn luyện mô hình.

## Ứng dụng thực tế

- **Chọn đặc trưng:** bỏ bớt một trong hai đặc trưng tương quan quá cao để tránh đa cộng tuyến.
- **Tài chính:** đa dạng hóa danh mục bằng cách chọn các tài sản tương quan thấp hoặc âm với nhau.
- **Marketing:** đo mức độ liên hệ giữa chi phí quảng cáo từng kênh (TV, radio, báo) và doanh số.
- **Thị giác máy tính:** so khớp mẫu (template matching) tìm logo, linh kiện trong ảnh bằng tương quan chuẩn hóa.
- **Cảnh giác:** tương quan không phải nhân quả; muốn kết luận nhân quả cần thí nghiệm có đối chứng như A/B test.

```quiz
[
  {"q": "Hệ số tương quan Pearson nằm trong khoảng?", "options": ["[0, 1]", "[-1, 1]", "[0, ∞)", "(-∞, ∞)"], "answer": 1},
  {"q": "Hàm NumPy tính ma trận hệ số tương quan?", "options": ["np.correlation(x, y)", "np.coefficient(x, y)", "np.corrcoef(x, y)", "np.corr(x, y)"], "answer": 2},
  {"q": "Tương quan của TV với chính nó bằng?", "options": ["-1.0", "0", "1.0", "Không xác định"], "answer": 2},
  {"q": "Y = X² với X đối xứng quanh 0. Pearson có thể gần 0 vì?", "options": ["Không có quan hệ", "Pearson chỉ đo quan hệ tuyến tính", "Thiếu dữ liệu", "Lỗi tính toán"], "answer": 1},
  {"q": "Vì sao covariance khó so sánh giữa các cặp biến?", "options": ["Luôn âm", "Phụ thuộc vào đơn vị đo", "Chỉ dùng cho 2 điểm", "Không đối xứng"], "answer": 1}
]
```
