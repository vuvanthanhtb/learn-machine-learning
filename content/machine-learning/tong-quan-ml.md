---
objectives:
  - "Phân biệt AI, Machine Learning, Deep Learning và Data Science"
  - "Gọi đúng tên các thành phần: dataset, sample, feature, label, feature matrix X, label vector y"
  - "Phân loại kiểu đặc trưng: numerical (integer, float) và categorical (nominal, ordinal, boolean)"
  - "Phân biệt học có giám sát, không giám sát, tăng cường; bài toán phân loại và hồi quy"
  - "Nắm quy trình 7 bước của một dự án Machine Learning"
---

## AI, ML, DL và Data Science

| Khái niệm | Ý tưởng cốt lõi |
|---|---|
| **Artificial Intelligence** | Máy đưa ra hành động “thông minh” |
| **Machine Learning** | Máy **học từ dữ liệu** thay vì được lập trình bằng luật cứng |
| **Deep Learning** | Học từ **rất nhiều** dữ liệu bằng mạng nơ-ron nhiều lớp |
| **Data Science** | **Tạo ra giá trị** từ dữ liệu: thống kê, trực quan hóa, mô hình hóa |

Ở M01 bạn đã viết một chatbot rẽ nhánh `if/else`. Đó là AI dựa trên luật (rule-based). Machine Learning thay các luật viết tay bằng một **mô hình** tự học quy luật từ ví dụ:

$$
\underbrace{\mathbf{x}}_{\text{feature vector (input)}} \;\longrightarrow\; \boxed{\text{Model}} \;\longrightarrow\; \underbrace{\hat y}_{\text{prediction (output)}}
$$

## Dataset, feature và label

Lấy ví dụ bộ **Diabetes** (`diabetes.csv` trong thư mục datasets). Bộ này có 768 bệnh nhân, mỗi người có 8 chỉ số y tế và cột `Outcome` cho biết người đó có bị tiểu đường hay không.

| Thuật ngữ | Trong bộ Diabetes |
|---|---|
| **Sample** (mẫu) | Một dòng, tức một bệnh nhân |
| **Feature** (thuộc tính) | `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age` |
| **Label / target** (nhãn) | `Outcome` (0/1) |
| **Feature vector** $\mathbf{x}$ | 8 giá trị đặc trưng của một bệnh nhân |
| **Feature matrix** $X$ | Ma trận $768 \times 8$ |
| **Label vector** $\mathbf{y}$ | Vector 768 nhãn |

```python
import pandas as pd
data = pd.read_csv("diabetes.csv")
target = "Outcome"
x = data.drop(target, axis=1)   # feature matrix X: (768, 8)
y = data[target]                # label vector y:   (768,)
```

### Các kiểu đặc trưng

| Numerical (số) | Categorical (phân loại) |
|---|---|
| **Integer:** 1, 2, 3; −2, −1, 0 | **Nominal** (định danh, không có thứ tự): đỏ/xanh/lam; Mỹ/Việt Nam/Thái Lan |
| **Float:** 0.1, 0.2, 0.3 | **Ordinal** (thứ bậc, có thứ tự): vui/bình thường/buồn; XS < S < M < L < XL |
| | **Boolean:** True/False, Yes/No |

Kiểu đặc trưng quyết định cách **tiền xử lý**: số thì chuẩn hóa, ordinal thì mã hóa theo thứ tự, nominal thì one-hot (xem bài tiếp theo).

## Ba phương thức học

| Supervised learning | Unsupervised learning | Reinforcement learning |
|---|---|---|
| Dữ liệu **có nhãn** | Dữ liệu **không nhãn** | Tác tử học qua **phần thưởng** từ môi trường |
| **Classification:** phát hiện gian lận, lọc spam, chẩn đoán, phân loại ảnh | **Clustering:** phân nhóm khách hàng, trực quan hóa dữ liệu | Lý thuyết trò chơi, AI chơi game |
| **Regression:** đánh giá rủi ro, dự đoán điểm số | **Association:** hệ thống gợi ý | Xe tự lái, robot |

Trong học có giám sát:

- **Classification** dự đoán một *nhãn rời rạc*. **Binary** khi có 2 lớp (spam/không spam, tiểu đường/không). **Multiclass** khi có nhiều lớp (chó/mèo/ngựa; táo/cam/chanh).
- **Regression** dự đoán một *giá trị liên tục*: giá nhà, giá cổ phiếu, nhiệt độ.

## Huấn luyện mô hình và hàm mất mát

Huấn luyện là một vòng lặp: mô hình dự đoán, so với nhãn thật, đo **loss** rồi **cập nhật** tham số để loss giảm.

> **Ví dụ — dự đoán giá nhà (tỉ VND):**
>
> | Diện tích | Số tầng | Thành phố | Trong ngõ | Dự đoán | Nhãn | $\lvert e\rvert$ | $e^2$ |
> |---|---|---|---|---|---|---|---|
> | 40 | 6 | HCM | No | 3.45 | 3.75 | 0.30 | 0.0900 |
> | 60 | 4 | Hà Nội | No | 3.90 | 4.12 | 0.22 | 0.0484 |
> | 120 | 3 | Hải Dương | Yes | 2.12 | 2.20 | 0.08 | 0.0064 |
> | 50 | 4 | Huế | No | 2.90 | 2.30 | 0.60 | 0.3600 |
>
> **L1 loss** (Least Absolute Deviations): $\sum |\hat y - y| = 1.20$, trung bình (MAE) = 0.30.
> **L2 loss** (Least Squares): $\sum (\hat y - y)^2 = 0.5048$, trung bình (MSE) ≈ 0.126.
> Căn nhà ở Huế chiếm 50% tổng L1 (0.60 / 1.20) nhưng tới 71% tổng L2 (0.36 / 0.5048). L2 phạt nặng các sai số lớn.

## Chia dữ liệu: train / validation / test

- **Training set:** để mô hình học tham số.
- **Validation set:** để chọn siêu tham số và so sánh mô hình.
- **Test set:** để đánh giá lần cuối. Tập này **không được đụng tới** trong quá trình phát triển.

```python
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# với bài phân loại mất cân bằng, thêm stratify=y để giữ tỉ lệ các lớp
```

## Quy trình 7 bước của một dự án ML

| Bước | Việc làm | Công cụ |
|---|---|---|
| 1. Data collection | Thu thập dữ liệu | SQL, API, crawl, CSV |
| 2. Statistics | Hiểu dữ liệu qua thống kê | `df.info()`, `df.describe()`, `ydata_profiling` |
| 3. Data preprocessing | Tiền xử lý: thiếu, ngoại lai, mã hóa, chuẩn hóa | `sklearn.preprocessing`, `Pipeline` |
| 4. Data visualization | Trực quan hóa: histogram, box plot, ma trận tương quan | matplotlib, seaborn |
| 5. Model building | Xây dựng và huấn luyện mô hình | scikit-learn, PyTorch |
| 6. Model evaluation | Đánh giá mô hình | `classification_report`, MAE, R² |
| 7. Model deployment | Triển khai mô hình | Streamlit, FastAPI, Docker |

Bước 2–4 thường chiếm phần lớn thời gian của dự án.

## Các bộ dữ liệu thực hành trong tài liệu

| Dataset | Bài toán | Gợi ý |
|---|---|---|
| `diabetes.csv` | Phân loại nhị phân `Outcome` | Bắt đầu với Logistic Regression, Random Forest |
| `diabetes_data.csv` | Phân loại 4 lớp: cả hai bệnh / chỉ tiểu đường / chỉ béo phì / khỏe mạnh | Ghép `Obesity` và `DiabeticClass` thành một nhãn |
| `stroke_classification.csv` | Dự đoán đột quỵ `stroke` | Dữ liệu **mất cân bằng**, nên chú ý recall |
| `csgo.csv` | Phân loại `result` (Win/Loss/Draw) hoặc hồi quy `points` | Bỏ hai cột `team_a_rounds` và `team_b_rounds` (rò rỉ nhãn) |
| `StudentScore.xls` | Hồi quy `writing score` | Có cả đặc trưng numerical, ordinal và nominal |
| `final_project.ods` | Phân loại `career_level` từ tin tuyển dụng | Văn bản, dùng TF-IDF (xem M10) |
| `co2.csv`, `web-traffic.csv`… | Dự báo chuỗi thời gian | Dùng cửa sổ trượt (xem M10) |

## Ứng dụng thực tế

- **Học có giám sát:** dự đoán giá nhà (hồi quy), phát hiện email spam, chẩn đoán bệnh từ ảnh (phân loại).
- **Học không giám sát:** phân khúc khách hàng, phát hiện giao dịch bất thường khi không có nhãn.
- **Học tăng cường:** robot học đi, AI chơi cờ vây, tối ưu điều khiển hệ thống làm mát trung tâm dữ liệu.
- **Quy trình 7 bước** áp dụng cho mọi dự án, từ xác định bài toán, thu thập dữ liệu tới triển khai và giám sát.

```quiz
[
  {"q": "Trong bộ Diabetes, cột Outcome đóng vai trò gì?", "options": ["Feature", "Label / target", "Sample", "Feature vector"], "answer": 1},
  {"q": "Kích cỡ áo XS, S, M, L, XL thuộc kiểu đặc trưng nào?", "options": ["Nominal", "Ordinal", "Float", "Boolean"], "answer": 1},
  {"q": "Phân nhóm khách hàng khi không có nhãn là bài toán?", "options": ["Classification", "Regression", "Clustering", "Reinforcement learning"], "answer": 2},
  {"q": "Dự đoán nhiệt độ ngày mai là bài toán?", "options": ["Binary classification", "Multiclass classification", "Regression", "Clustering"], "answer": 2},
  {"q": "Với sai số 0.30, 0.22, 0.08, 0.60, giá trị MAE là?", "options": ["0.30", "1.20", "0.126", "0.60"], "answer": 0},
  {"q": "Tập nào chỉ được dùng một lần để đánh giá cuối cùng?", "options": ["Training set", "Validation set", "Test set", "Cả ba"], "answer": 2}
]
```
