---
objectives:
  - "Nhận diện dữ liệu chuỗi thời gian và các thành phần xu hướng, mùa vụ, nhiễu"
  - "Biến chuỗi thời gian thành bài toán hồi quy có giám sát bằng cửa sổ trượt (create_ts_data)"
  - "Chia train/test đúng cách theo thời gian, không xáo trộn"
  - "Phân biệt và cài đặt dự báo nhiều bước kiểu Recursive và Direct"
---

## Dữ liệu chuỗi thời gian

Chuỗi thời gian là một dãy quan sát được **sắp xếp theo thời gian**. Giá trị hôm nay phụ thuộc vào các giá trị trước đó. Các bộ dữ liệu trong tài liệu:

| Dataset | Tần suất | Biến cần dự báo |
|---|---|---|
| `co2.csv` | Theo tuần, 1958–2001 | Nồng độ CO₂ (ppm) ở Mauna Loa |
| `web-traffic.csv` | Theo ngày | Số người truy cập website |
| `bike-sharing-dataset.csv` | Theo giờ | Số lượt thuê xe, kèm thời tiết và ngày lễ |
| `electricity.csv` | Mỗi 30 phút | Nhu cầu điện, kèm nhiệt độ |

Ba thành phần thường gặp: **xu hướng** (CO₂ tăng dần qua các năm), **mùa vụ** (CO₂ dao động theo mùa vì cây cối quang hợp mạnh vào mùa hè) và **nhiễu**.

```python
import pandas as pd
data = pd.read_csv("co2.csv")
data["time"] = pd.to_datetime(data["time"])
data["co2"] = data["co2"].interpolate()      # điền các tuần bị thiếu bằng nội suy tuyến tính
```

Dữ liệu chuỗi thời gian có giá trị thiếu **không nên xóa dòng**, vì như vậy sẽ làm gãy tính liên tục của chuỗi. Thay vào đó, dùng `interpolate()` hoặc `ffill()`.

## Biến chuỗi thời gian thành bài toán có giám sát

Ý tưởng: dùng `window_size` giá trị liên tiếp làm **feature** và giá trị ngay sau đó làm **target**. Đây chính là thuật toán **cửa sổ trượt** ở M02, áp dụng cho ML.

```python
def create_ts_data(data, window_size=5):
    i = 1
    while i < window_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i)
        i += 1
    data["target"] = data["co2"].shift(-i)
    data = data.dropna(axis=0)
    return data

data = create_ts_data(data)
#        time    co2  co2_1  co2_2  co2_3  co2_4  target
# 1958-03-29  316.1  317.3  317.6  317.5  316.4   316.9
```

## Chia train/test theo thời gian

> **Không dùng `train_test_split` với `shuffle=True`.** Nếu xáo trộn, mô hình sẽ được “nhìn thấy tương lai” lúc huấn luyện, và kết quả đánh giá sẽ đẹp một cách giả tạo.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

x = data.drop(["time", "target"], axis=1)
y = data["target"]
train_ratio = 0.8
num_samples = len(x)
x_train, y_train = x[:int(num_samples * train_ratio)], y[:int(num_samples * train_ratio)]
x_test,  y_test  = x[int(num_samples * train_ratio):], y[int(num_samples * train_ratio):]

reg = LinearRegression().fit(x_train, y_train)
y_predict = reg.predict(x_test)
print("MAE:", mean_absolute_error(y_test, y_predict))   # ≈ 0.361
print("MSE:", mean_squared_error(y_test, y_predict))    # ≈ 0.220
print("R2:",  r2_score(y_test, y_predict))              # ≈ 0.991
```

Linear Regression đơn giản đã đạt $R^2 \approx 0.99$. Bạn có thể thử `RandomForestRegressor`, nhưng lưu ý rằng mô hình cây **không ngoại suy được**: nó không bao giờ dự đoán vượt quá giá trị lớn nhất từng thấy lúc train, trong khi CO₂ tăng liên tục qua các năm.

Nếu cần cross-validation, dùng `TimeSeriesSplit`. Mỗi fold luôn train trên quá khứ và kiểm tra trên tương lai.

## Dự báo nhiều bước

Mô hình trên chỉ dự đoán **1 bước** (tuần kế tiếp). Muốn dự báo 10 tuần tới thì có hai chiến lược.

### Recursive multi-step

Dùng **một** mô hình 1 bước, rồi đưa dự đoán vừa có vào lại làm input cho bước tiếp theo:

```python
current_data = [380.5, 390, 390.2, 390.4, 393]
for i in range(10):
    prediction = reg.predict([current_data])[0]
    print("CO2 in week {} is {}".format(i + 1, prediction))
    current_data = current_data[1:] + [prediction]      # trượt cửa sổ
```

Cách này đơn giản và chỉ cần một mô hình. Nhược điểm là **sai số tích lũy**: lỗi ở bước 1 bị đưa vào bước 2, rồi tiếp tục lan sang các bước sau.

### Direct multi-step

Huấn luyện **một mô hình riêng cho mỗi bước dự báo** $h = 1, 2, \dots, H$, và mỗi mô hình luôn dùng dữ liệu thật làm input:

```python
def create_ts_data(data, window_size=5, target_size=3):
    i = 1
    while i < window_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i)
        i += 1
    i = 0
    while i < target_size:
        data["target_{}".format(i + 1)] = data["co2"].shift(-i - window_size)
        i += 1
    return data.dropna(axis=0)

targets = ["target_1", "target_2", "target_3"]
regs = [LinearRegression() for _ in targets]
for reg, t in zip(regs, targets):
    reg.fit(x_train, y_train[t])
```

| | Recursive | Direct |
|---|---|---|
| Số mô hình | 1 | $H$ (một mô hình cho mỗi bước) |
| Sai số tích lũy | Có | Không |
| Quan hệ giữa các bước | Giữ được | Mỗi mô hình độc lập, có thể không nhất quán |
| Chi phí | Thấp | Cao khi $H$ lớn |

Trong demo dưới đây, so sánh **dự báo 1 bước** (luôn có dữ liệu thật) với **đệ quy nhiều bước** (dự báo toàn bộ giai đoạn test chỉ từ cửa sổ cuối của tập train). Thử `window = 12` để mô hình “nhìn thấy” đủ một chu kỳ mùa vụ.

```demo
time-series
```

## Ứng dụng thực tế

- **Bán lẻ:** dự báo nhu cầu để nhập hàng, tránh tồn kho hoặc hết hàng.
- **Năng lượng:** dự báo phụ tải điện theo giờ để điều độ nhà máy; dự báo sản lượng điện mặt trời, điện gió.
- **Tài chính:** dự báo dòng tiền, khối lượng giao dịch.
- **Môi trường:** dự báo nồng độ CO₂, chất lượng không khí, mực nước sông.
- **Vận hành hệ thống:** dự báo lưu lượng truy cập để tự động mở rộng số máy chủ.

## Bài tập

1. Với `web-traffic.csv`, dự báo số người truy cập 7 ngày tới bằng cả hai chiến lược và so sánh MAE theo từng bước $h$.
2. Với `bike-sharing-dataset.csv`, ngoài các giá trị trễ (lag) hãy thêm feature `hour`, `weekday`, `weather`, `temp`. Đây là **hồi quy với biến ngoại sinh**.
3. Vẽ đồ thị train / test / prediction bằng matplotlib như phần “Visualization” trong `recursive_ts.py`.

```quiz
[
  {"q": "Vì sao không được xáo trộn dữ liệu khi chia train/test cho chuỗi thời gian?", "options": ["Làm chậm huấn luyện", "Mô hình sẽ thấy dữ liệu tương lai khi train (rò rỉ thông tin)", "sklearn không cho phép", "Làm mất giá trị thiếu"], "answer": 1},
  {"q": "Với window_size = 5, mỗi mẫu huấn luyện có bao nhiêu feature giá trị CO₂?", "options": ["1", "4", "5", "6"], "answer": 2},
  {"q": "Nhược điểm chính của Recursive multi-step forecasting?", "options": ["Cần nhiều mô hình", "Sai số tích lũy qua các bước", "Không dùng được Linear Regression", "Không dự báo được quá 1 bước"], "answer": 1},
  {"q": "Direct multi-step với H = 3 bước cần bao nhiêu mô hình?", "options": ["1", "2", "3", "5"], "answer": 2},
  {"q": "Vì sao Random Forest có thể dự báo kém với chuỗi CO₂ tăng dần?", "options": ["Không ngoại suy vượt giá trị lớn nhất từng thấy khi train", "Quá chậm", "Không nhận số thực", "Luôn overfit"], "answer": 0}
]
```
