---
objectives:
  - "Tính và diễn giải mean, median, mode, range, variance, standard deviation"
  - "Hiểu vì sao phương sai mẫu chia cho n − 1 (bậc tự do)"
  - "Dùng percentile, IQR, boxplot để phát hiện ngoại lai"
  - "Ứng dụng thống kê mô tả trong AI: chuẩn hóa dữ liệu, kiểm tra phân phối"
---

## Đo xu hướng trung tâm

Với dữ liệu $x_1, \dots, x_n$:

$$
\text{mean: } \bar x = \frac{1}{n}\sum_{i=1}^n x_i
$$

- **Median (trung vị):** giá trị ở giữa sau khi sắp xếp; nếu $n$ chẵn lấy trung bình hai giá trị giữa.
- **Mode (yếu vị):** giá trị xuất hiện nhiều nhất.

```python
import numpy as np

def compute_mean(x):
    return np.sum(x) / len(x)

def compute_median(x):
    x = np.sort(x)
    n = len(x)
    return x[n // 2] if n % 2 == 1 else (x[n // 2 - 1] + x[n // 2]) / 2

X = [2, 0, 2, 2, 7, 4, -2, 5, -1, -1]
print(compute_mean(X))                  # 1.8
print(compute_median([1, 5, 4, 4, 9, 13]))   # 4.5
```

> **Mean nhạy với ngoại lai, median thì không.** Lương trung bình của một công ty có CEO lương rất cao sẽ bị kéo lên — median phản ánh “người điển hình” tốt hơn.

## Đo độ phân tán

$$
\text{Var}(X) = \sigma^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \mu)^2, \qquad \sigma = \sqrt{\text{Var}(X)}
$$

```python
def compute_var(x):
    mean = np.mean(x)
    return np.sum((np.array(x) - mean) ** 2) / len(x)

def compute_std(x):
    return np.sqrt(compute_var(x))

print(round(compute_std([171, 176, 155, 167, 169, 182]), 2))   # 8.33
```

Độ lệch chuẩn cùng đơn vị với dữ liệu: “chiều cao trung bình 170 cm, lệch chuẩn 8 cm”.

## Phương sai mẫu: chia cho n − 1

Thường ta chỉ có **mẫu** (sample) nhỏ trích từ **tổng thể** (population) lớn — ví dụ 5 con chuột trong 200.000 con. Nếu ước lượng phương sai bằng cách chia cho $n$ quanh **trung bình mẫu** $\bar x$, ta luôn **đánh giá thấp** phương sai thật, vì $\bar x$ chính là giá trị làm tổng bình phương độ lệch nhỏ nhất:

$$
\bar x = \arg\min_z \sum_i (x_i - z)^2 \;\Rightarrow\; \sum_i (x_i - \bar x)^2 \le \sum_i (x_i - \mu)^2
$$

Hiệu chỉnh Bessel — **phương sai mẫu không chệch**:

$$
s^2 = \frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar x)^2
$$

$n - 1$ là **số bậc tự do**: khi đã biết $\bar x$, chỉ còn $n - 1$ giá trị được tự do thay đổi (giá trị cuối bị xác định).

```python
x = np.array([3, 13, 19, 24, 29])
print(np.var(x), np.var(x, ddof=1))    # chia n  vs  chia n-1
```

## Percentile, IQR và ngoại lai

- **Percentile $p$:** giá trị mà $p\%$ dữ liệu nhỏ hơn. $Q_1$ = P25, $Q_2$ = median, $Q_3$ = P75.
- **IQR** $= Q_3 - Q_1$. Quy tắc Tukey: điểm ngoài $[Q_1 - 1.5\,\text{IQR},\; Q_3 + 1.5\,\text{IQR}]$ là **ngoại lai**.
- **Boxplot** biểu diễn trực quan 5 số: min, $Q_1$, median, $Q_3$, max.

```python
data = np.array([12, 15, 14, 10, 13, 18, 95, 11, 16, 14])
q1, q3 = np.percentile(data, [25, 75])
iqr = q3 - q1
outliers = data[(data < q1 - 1.5 * iqr) | (data > q3 + 1.5 * iqr)]
print(outliers)    # [95]
```

```demo
statistics
```

## Ứng dụng trong AI

- **Chuẩn hóa (standardization / z-score):** $z = \dfrac{x - \mu}{\sigma}$ — đưa các đặc trưng về cùng thang đo, giúp gradient descent hội tụ nhanh.
- **Min-max scaling:** $x' = \dfrac{x - \min}{\max - \min} \in [0, 1]$.
- **Batch Normalization** trong mạng nơ-ron dùng chính mean và variance của từng batch.
- **Kiểm tra dữ liệu (EDA):** phát hiện ngoại lai, lỗi nhập liệu, phân phối lệch trước khi huấn luyện.

```python
from sklearn.preprocessing import StandardScaler
X = np.array([[170, 65], [180, 80], [160, 50]])
print(StandardScaler().fit_transform(X).round(2))
```

## Ứng dụng thực tế

- **Báo cáo kinh doanh:** doanh thu trung bình, trung vị đơn hàng; trung vị phản ánh tốt hơn khi có vài đơn hàng cực lớn.
- **Kiểm soát chất lượng:** độ lệch chuẩn của kích thước sản phẩm cho biết dây chuyền có ổn định không.
- **Phát hiện gian lận:** giao dịch nằm ngoài khoảng IQR hoặc có |z-score| lớn được đánh dấu để kiểm tra.
- **Lương và bất động sản:** dùng trung vị thay cho trung bình vì phân phối lệch phải mạnh.

```quiz
[
  {"q": "Mean của [2, 0, 2, 2, 7, 4, -2, 5, -1, -1]?", "options": ["1.8", "2.8", "2.0", "3.8"], "answer": 0},
  {"q": "Median của [1, 5, 4, 4, 9, 13]?", "options": ["4.0", "4.5", "4.6", "5.0"], "answer": 1},
  {"q": "Độ đo nào ít bị ảnh hưởng bởi ngoại lai nhất?", "options": ["Mean", "Variance", "Median", "Range"], "answer": 2},
  {"q": "Vì sao phương sai mẫu chia cho n − 1?", "options": ["Cho dễ tính", "Hiệu chỉnh việc đánh giá thấp phương sai khi dùng trung bình mẫu", "Để kết quả nhỏ hơn", "Vì mẫu luôn có ngoại lai"], "answer": 1},
  {"q": "np.var(x, ddof=1) tính?", "options": ["Phương sai tổng thể", "Phương sai mẫu (chia n−1)", "Độ lệch chuẩn", "IQR"], "answer": 1}
]
```
