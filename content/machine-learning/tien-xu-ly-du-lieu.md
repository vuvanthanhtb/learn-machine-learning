---
objectives:
  - "Khám phá dữ liệu bằng thống kê nhanh và báo cáo tự động (ydata-profiling)"
  - "Xử lý dữ liệu thiếu, ngoại lai và hiện tượng đa cộng tuyến"
  - "Chuẩn hóa đặc trưng số (MinMaxScaler, StandardScaler) và mã hóa đặc trưng hạng mục (Ordinal, One-hot, Hash, Embedding)"
  - "Cân bằng dữ liệu bằng over-sampling, under-sampling, SMOTE"
  - "Gộp toàn bộ tiền xử lý vào Pipeline + ColumnTransformer để tránh data leakage"
---

## Bước 2: hiểu dữ liệu qua thống kê

```python
import pandas as pd
data = pd.read_csv("diabetes.csv")
data.head()            # dữ liệu trông thế nào
data.info()            # kiểu dữ liệu & số giá trị khác null của từng cột
data.describe()        # count, mean, std, min, quartiles, max
data["Outcome"].value_counts()   # phân bố các lớp: 500 âm tính / 268 dương tính
```

Với bộ Diabetes, mọi feature và target đều là **numerical**: 2 feature kiểu float (`BMI`, `DiabetesPedigreeFunction`), còn lại kiểu int. Nhìn `describe()` sẽ thấy điều bất thường: `Glucose`, `BloodPressure`, `BMI` có **min = 0**. Không ai có huyết áp bằng 0, nên đây là giá trị thiếu được ghi thành 0.

Muốn có báo cáo đầy đủ (phân phối, tương quan, cảnh báo dữ liệu thiếu) chỉ bằng 2 dòng, dùng `ydata-profiling`:

```python
from ydata_profiling import ProfileReport
ProfileReport(data, title="Diabetes Report", explorative=True).to_file("report.html")
```

## Bước 3: bốn việc tiền xử lý

| 3.1 | 3.2 | 3.3 | 3.4 |
|---|---|---|---|
| Xử lý dữ liệu thiếu hoặc sai | Loại bỏ ngoại lai (outlier) | Biến đổi dữ liệu | Loại bỏ đa cộng tuyến |

### 3.1 Dữ liệu thiếu hoặc sai

- Thiếu ít → **xóa dòng**: `data.dropna()`.
- Thiếu nhiều → **điền** (impute) bằng mean/median (số) hoặc giá trị phổ biến nhất (hạng mục).
- Giá trị sai được mã hóa đặc biệt (0, −1, `"?"`) → báo cho imputer biết qua `missing_values`.

```python
from sklearn.impute import SimpleImputer
import numpy as np
imputer = SimpleImputer(missing_values=0, strategy="median")
data[["Glucose", "BloodPressure", "BMI"]] = imputer.fit_transform(data[["Glucose", "BloodPressure", "BMI"]])
```

### 3.2 Ngoại lai

Dùng quy tắc **IQR** (box plot) hoặc **3σ** (bài Phân phối xác suất):

```python
q1, q3 = data["Insulin"].quantile([0.25, 0.75])
iqr = q3 - q1
mask = data["Insulin"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
data = data[mask]
```

> Đừng xóa ngoại lai một cách máy móc. Một giao dịch bất thường có thể chính là gian lận mà bạn đang muốn phát hiện.

### 3.3 Biến đổi đặc trưng số

| Scaler | Công thức | Khi nào dùng |
|---|---|---|
| `MinMaxScaler` | $x' = \dfrac{x - x_{min}}{x_{max} - x_{min}} \in [0, 1]$ | Dữ liệu bị chặn (pixel ảnh) |
| `StandardScaler` | $x' = \dfrac{x - \mu}{\sigma}$ | Mặc định cho mô hình dựa trên khoảng cách/gradient: KNN, SVM, Logistic, mạng nơ-ron |

Cây quyết định và Random Forest **không cần** chuẩn hóa vì chúng chỉ so sánh ngưỡng trên từng đặc trưng.

### 3.3 Mã hóa đặc trưng hạng mục

**Ordinal** → `OrdinalEncoder` với thứ tự do *bạn* chỉ định. Ví dụ trình độ học vấn của phụ huynh trong bộ StudentScore:

```python
education_values = ["some high school", "high school", "some college",
                    "associate's degree", "bachelor's degree", "master's degree"]
OrdinalEncoder(categories=[education_values])   # 0 < 1 < … < 5
```

**Nominal** có ba lựa chọn:

| | One-hot encoding | Hash encoding | Word embedding |
|---|---|---|---|
| Ví dụ | Red → 1,0,0,0; Green → 0,1,0,0 | USA → 1,0,0; Korea → 0,1,0; Russia → 1,0,0 | Dog → [0.27, −0.31, −0.53]; Tiger ≈ Lion |
| Ưu điểm | Đơn giản | Đơn giản, ít thưa | Tiết kiệm bộ nhớ, **học được quan hệ** giữa các giá trị |
| Nhược điểm | Dữ liệu thưa, nhiều chiều | **Va chạm** (USA và Russia trùng mã), không ánh xạ ngược được | Cần mô hình word2vec, có thể cần nhiều chiều |

> **Đừng** dùng `OrdinalEncoder` cho đặc trưng nominal: mô hình sẽ hiểu nhầm rằng “Korea > USA”.

### 3.4 Tương quan và đa cộng tuyến

- **Correlation** đo mức độ hai biến quan hệ *tuyến tính*, nằm trong $[-1, 1]$ (bài Covariance & Correlation). Tương quan không suy ra nhân quả.
- **(Multi)collinearity:** hai hay nhiều **feature** tương quan mạnh với nhau, thường $|r| > 0.7$. Hiện tượng này làm hệ số của mô hình tuyến tính kém ổn định và khó diễn giải. Cách xử lý: bỏ bớt một feature, gộp các feature, hoặc dùng PCA hay Ridge.

```python
corr = data.corr(numeric_only=True)
high = [(a, b, corr.loc[a, b]) for a in corr for b in corr if a < b and abs(corr.loc[a, b]) > 0.7]
```

### 3.5 Cân bằng dữ liệu

Bộ dữ liệu đột quỵ chỉ có vài phần trăm ca dương tính. Một mô hình luôn đoán “không đột quỵ” vẫn đạt accuracy rất cao nhưng vô dụng.

- **Over-sampling:** nhân bản (hoặc sinh mới bằng **SMOTE**) các mẫu thuộc lớp thiểu số.
- **Under-sampling:** bớt mẫu của lớp đa số.
- Hoặc đặt `class_weight="balanced"` trong mô hình.

```python
from imblearn.over_sampling import RandomOverSampler, SMOTEN
ros = RandomOverSampler(random_state=0)
x_train, y_train = ros.fit_resample(x_train, y_train)   # CHỈ resample tập train!
```

## Bước 4: trực quan hóa

| Biểu đồ | Trả lời câu hỏi |
|---|---|
| Histogram / Density plot | Phân phối của từng đặc trưng (lệch? nhiều đỉnh?) |
| Box plot | Trung vị, IQR, ngoại lai; so sánh giữa các lớp |
| Correlation matrix plot | Đặc trưng nào liên quan tới target, đặc trưng nào đa cộng tuyến |
| Scatter matrix | Quan hệ từng cặp đặc trưng |

```python
import seaborn as sns, matplotlib.pyplot as plt
sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm"); plt.show()
sns.histplot(data, x="Glucose", hue="Outcome", kde=True); plt.show()
```

## Ghép tất cả: Pipeline + ColumnTransformer

Script `regressor.py` dự đoán `writing score` của bộ **StudentScore**. Bộ này có đủ ba kiểu đặc trưng, và mỗi kiểu cần một đường ống xử lý riêng:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression

data = pd.read_csv("StudentScore.xls", delimiter=",")
target = "writing score"
x, y = data.drop(target, axis=1), data[target]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(missing_values=-1, strategy="median")),
    ("scaler", StandardScaler()),
])
education_values = ["some high school", "high school", "some college",
                    "associate's degree", "bachelor's degree", "master's degree"]
ord_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[education_values, ["male", "female"],
                                           x_train["lunch"].unique(),
                                           x_train["test preparation course"].unique()])),
])
nom_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(sparse_output=False)),
])
preprocessor = ColumnTransformer(transformers=[
    ("num_feature", num_transformer, ["reading score", "math score"]),
    ("ord_feature", ord_transformer, ["parental level of education", "gender", "lunch", "test preparation course"]),
    ("nom_feature", nom_transformer, ["race/ethnicity"]),
])
reg = Pipeline(steps=[("preprocessor", preprocessor), ("model", LinearRegression())])
reg.fit(x_train, y_train)
print(reg.score(x_test, y_test))   # R² trên tập test
```

Dùng `Pipeline` có ba lợi ích:

1. **Không rò rỉ dữ liệu (data leakage):** `fit` chỉ học thống kê (mean, median, danh mục…) từ tập train. Tập test chỉ được `transform`.
2. **Triển khai gọn:** chỉ cần lưu một đối tượng `reg` (`joblib.dump`) là có cả tiền xử lý lẫn mô hình.
3. **Tìm siêu tham số cho cả pipeline:** `GridSearchCV` với khóa dạng `"model__alpha"` hoặc `"preprocessor__num_feature__imputer__strategy"`.

> **`fit_transform` vs `transform`:** gọi `fit_transform` trên tập train, `transform` trên tập test. Nếu gọi `fit_transform` trên tập test, mỗi tập sẽ được chuẩn hóa theo một thước đo khác nhau.

## Ứng dụng thực tế

- **Dữ liệu khách hàng:** điền giá trị thiếu (tuổi, thu nhập), mã hóa biến phân loại (tỉnh thành, giới tính) trước khi chấm điểm tín dụng.
- **Dữ liệu cảm biến:** chuẩn hóa thang đo khác nhau (nhiệt độ, áp suất, độ ẩm) để mô hình không bị đặc trưng có giá trị lớn chi phối.
- **Tránh rò rỉ dữ liệu:** `Pipeline` đảm bảo scaler chỉ học từ tập train, nên kết quả đánh giá phản ánh đúng hiệu năng thật.
- **Triển khai:** lưu cả pipeline (tiền xử lý + mô hình) thành một file, nhờ đó dữ liệu production được xử lý giống hệt lúc huấn luyện.

```quiz
[
  {"q": "describe() cho thấy BloodPressure có min = 0. Điều này thường nghĩa là?", "options": ["Bệnh nhân đã tử vong", "Giá trị thiếu được ghi thành 0", "Dữ liệu đã chuẩn hóa", "Đặc trưng hạng mục"], "answer": 1},
  {"q": "Mô hình nào KHÔNG cần chuẩn hóa đặc trưng?", "options": ["KNN", "SVM", "Random Forest", "Logistic Regression"], "answer": 2},
  {"q": "Nhược điểm của Hash encoding là?", "options": ["Rất thưa", "Va chạm — hai giá trị khác nhau có thể trùng mã", "Cần word2vec", "Không dùng được cho chuỗi"], "answer": 1},
  {"q": "Hai feature có hệ số tương quan 0.92 với nhau là dấu hiệu của?", "options": ["Overfitting", "Đa cộng tuyến", "Mất cân bằng lớp", "Data leakage"], "answer": 1},
  {"q": "Nên áp dụng over-sampling (SMOTE) lên tập nào?", "options": ["Toàn bộ dữ liệu trước khi chia", "Chỉ tập train", "Chỉ tập test", "Cả train và test"], "answer": 1},
  {"q": "Lợi ích chính của Pipeline + ColumnTransformer là?", "options": ["Tăng tốc GPU", "Tránh data leakage và đóng gói tiền xử lý cùng mô hình", "Tự chọn mô hình tốt nhất", "Giảm số feature"], "answer": 1}
]
```
