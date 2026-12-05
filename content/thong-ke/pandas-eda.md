---
objectives:
  - "Dùng Pandas để đọc, xem, lọc, sắp xếp, nhóm và tổng hợp dữ liệu"
  - "Xử lý giá trị thiếu, dữ liệu chuỗi thời gian (resample, rolling)"
  - "Thực hiện EDA trên bộ IMDB Movie và dữ liệu giá cổ phiếu"
  - "Chọn biểu đồ phù hợp và kể chuyện bằng dữ liệu (data storytelling)"
---

## Pandas: Series và DataFrame

- **Series:** mảng 1 chiều có nhãn (index).
- **DataFrame:** bảng 2 chiều, mỗi cột là một Series — giống bảng Excel/SQL trong Python.

```python
import pandas as pd

df = pd.read_csv("IMDB-Movie-Data.csv", index_col="Title")
df.head()          # 5 dòng đầu
df.info()          # kiểu dữ liệu, số giá trị non-null
df.describe()      # thống kê mô tả các cột số
df.shape, df.columns
```

## Chọn và lọc dữ liệu

```python
df["Genre"]                               # 1 cột -> Series
df[["Genre", "Rating"]]                   # nhiều cột -> DataFrame
df.iloc[10:15]                            # theo vị trí
df.loc["Prometheus":"Sing"]               # theo nhãn index
df[(df["Year"] >= 2010) & (df["Rating"] > 8.0)]
df[df["Director"].isin(["Christopher Nolan", "Ridley Scott"])]
df.sort_values(["Year", "Rating"], ascending=[True, False])
```

## Nhóm và tổng hợp

```python
df.groupby("Director")[["Rating"]].mean().sort_values("Rating", ascending=False).head()
df.groupby("Year")["Revenue (Millions)"].agg(["count", "mean", "sum"])
df["Genre"].value_counts().head(10)
```

`groupby` hoạt động theo mô hình **split → apply → combine**: chia dữ liệu theo nhóm, áp hàm tổng hợp lên từng nhóm, gộp kết quả.

## Dữ liệu thiếu

```python
df.isnull().sum()                          # số NaN mỗi cột
df.dropna()                                # bỏ hàng có NaN
df["Revenue (Millions)"].fillna(df["Revenue (Millions)"].mean(), inplace=True)
df["Metascore"] = df["Metascore"].fillna(df["Metascore"].median())
```

Chọn chiến lược phù hợp: xóa (khi ít), điền mean/median/mode, điền theo nhóm, hoặc dự đoán giá trị thiếu.

## apply và tạo cột mới

```python
def rating_group(r):
    if r >= 7.5: return "Good"
    if r >= 6.0: return "Average"
    return "Bad"

df["Rating_category"] = df["Rating"].apply(rating_group)
df["Revenue_per_minute"] = df["Revenue (Millions)"] / df["Runtime (Minutes)"]
```

## Chuỗi thời gian (time series)

```python
stock = pd.read_csv("stock.csv", parse_dates=["Date"], index_col="Date")
stock[stock["Close"] > 25]
stock["Close"].resample("M").mean()           # trung bình theo tháng
stock["MA20"] = stock["Close"].rolling(20).mean()   # đường trung bình động 20 phiên
stock["Return"] = stock["Close"].pct_change()
```

## Trực quan hóa

```python
import matplotlib.pyplot as plt
import seaborn as sns

df["Rating"].plot(kind="hist", bins=20, title="Phân phối điểm IMDB")
sns.boxplot(data=df, x="Rating_category", y="Revenue (Millions)")
sns.scatterplot(data=df, x="Votes", y="Revenue (Millions)", hue="Rating_category")
stock[["Close", "MA20"]].plot(figsize=(10, 4))
plt.show()
```

| Mục đích | Biểu đồ |
|---|---|
| So sánh giữa các nhóm | Bar chart (cột) |
| Xu hướng theo thời gian | Line chart |
| Phân phối của một biến | Histogram, boxplot |
| Quan hệ hai biến | Scatter plot |
| Tương quan nhiều biến | Heatmap |
| Tỉ lệ phần trăm (ít nhóm) | Stacked bar (hạn chế pie chart) |

## Kể chuyện bằng dữ liệu

Phân tích tốt mà trình bày kém thì không ai hành động. Nguyên tắc từ bài **Effective Data Presentation**:

1. **Bắt đầu từ thông điệp:** một slide — một ý chính. Tiêu đề slide là *kết luận*, không phải chủ đề (“Doanh thu phim hành động gấp đôi phim chính kịch” thay vì “Doanh thu theo thể loại”).
2. **Hiểu khán giả:** lãnh đạo cần quyết định & con số tác động; kỹ thuật cần phương pháp.
3. **Giảm nhiễu (declutter):** bỏ viền, lưới thừa, hiệu ứng 3D; dùng màu để **nhấn mạnh** một điểm, còn lại màu xám.
4. **Cấu trúc câu chuyện:** Bối cảnh → Vấn đề → Phân tích → Insight → Đề xuất hành động.
5. **Nhất quán:** cùng font, thang màu, đơn vị; ghi nguồn dữ liệu.

## Ứng dụng thực tế

- **Phân tích dữ liệu bán hàng:** gộp theo tháng, vùng, sản phẩm để tìm xu hướng và mùa vụ.
- **Làm sạch dữ liệu trước khi huấn luyện:** xử lý giá trị thiếu, trùng lặp, sai kiểu dữ liệu.
- **Phân tích hành vi người dùng:** tính tỉ lệ chuyển đổi, thời gian dùng ứng dụng theo nhóm người dùng.
- **Khám phá dữ liệu mới:** EDA giúp phát hiện sớm ngoại lai, mất cân bằng nhãn, rò rỉ dữ liệu trước khi tốn công xây mô hình.

```quiz
[
  {"q": "Phương thức nào trả về thống kê mô tả các cột số?", "options": ["head()", "info()", "describe()", "summary()"], "answer": 2},
  {"q": "Phương thức dùng để nhóm dữ liệu theo một cột?", "options": ["groupby()", "pivot()", "merge()", "split()"], "answer": 0},
  {"q": "Phương thức kiểm tra giá trị NaN?", "options": ["isnan()", "isnull()", "nan()", "checkna()"], "answer": 1},
  {"q": "Phương thức tính trung bình động?", "options": ["resample()", "rolling()", "shift()", "expanding_mean()"], "answer": 1},
  {"q": "Biểu đồ phù hợp nhất để thể hiện xu hướng theo thời gian?", "options": ["Pie chart", "Line chart", "Histogram", "Heatmap"], "answer": 1}
]
```
