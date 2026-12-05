---
objectives:
  - "Hiểu vì sao NumPy nhanh hơn list Python (vectorization, bộ nhớ liên tục)"
  - "Tạo mảng, nắm shape, dtype, ndim, reshape, axis"
  - "Indexing, slicing, boolean indexing và fancy indexing"
  - "Áp dụng broadcasting và các hàm tổng hợp theo trục"
---

## Vì sao cần NumPy?

List Python lưu **tham chiếu** tới các đối tượng rải rác trong bộ nhớ, mỗi phép toán phải chạy vòng lặp Python chậm. **NumPy ndarray** lưu dữ liệu **cùng kiểu, liên tục** trong bộ nhớ và thực thi phép toán bằng C đã tối ưu (vectorization) — nhanh hơn hàng chục đến hàng trăm lần.

```python
import numpy as np
import time

n = 1_000_000
a = list(range(n))
t = time.time(); b = [x * 2 for x in a]; print("list :", time.time() - t)
arr = np.arange(n)
t = time.time(); c = arr * 2;            print("numpy:", time.time() - t)
```

Mọi thư viện ML/DL (Pandas, scikit-learn, OpenCV, PyTorch) đều xây dựng trên ý tưởng mảng của NumPy.

## Tạo mảng

```python
np.array([1, 2, 3])                  # từ list
np.zeros((2, 3)); np.ones((2, 3))    # toàn 0 / 1
np.full((2, 2), 7)                   # toàn 7
np.eye(3)                            # ma trận đơn vị
np.arange(0, 10, 2)                  # [0 2 4 6 8]
np.linspace(0, 1, 5)                 # [0. 0.25 0.5 0.75 1.]
np.random.seed(0); np.random.rand(2, 2)      # đều [0, 1)
np.random.randint(0, 10, size=(3,))
```

Thuộc tính quan trọng:

```python
x = np.arange(12).reshape(3, 4)
print(x.ndim, x.shape, x.size, x.dtype)   # 2 (3, 4) 12 int64
print(x.reshape(4, -1).shape)             # (4, 3) — -1: tự suy ra
print(x.T.shape)                          # (4, 3) — chuyển vị
print(x.flatten())                        # mảng 1 chiều
```

Dữ liệu 1D (vector), 2D (bảng dữ liệu, ảnh xám), 3D (ảnh màu `H×W×3`), 4D (batch ảnh `N×H×W×C`).

## Indexing và slicing

```python
x = np.arange(1, 13).reshape(3, 4)
# [[ 1  2  3  4]
#  [ 5  6  7  8]
#  [ 9 10 11 12]]
print(x[1, 2])        # 7
print(x[0])           # hàng 0: [1 2 3 4]
print(x[:, 1])        # cột 1: [ 2  6 10]
print(x[:2, 1:3])     # [[2 3] [6 7]]
print(x[::-1])        # đảo thứ tự hàng
```

> Slicing trả về **view** (chung bộ nhớ) — sửa view sẽ sửa mảng gốc. Dùng `.copy()` khi cần bản sao độc lập.

### Boolean indexing — lọc theo điều kiện

```python
arr = np.arange(10)
print(arr[arr % 2 == 1])               # phần tử lẻ: [1 3 5 7 9]
arr2 = np.where(arr % 2 == 1, -1, arr) # thay phần tử lẻ bằng -1
print(arr2)                            # [ 0 -1  2 -1  4 -1  6 -1  8 -1]
print(x[(x > 3) & (x < 9)])            # kết hợp điều kiện: & | ~
```

### Fancy indexing

```python
print(x[[0, 2]])            # hàng 0 và 2
print(x[[0, 1], [1, 3]])    # các phần tử (0,1) và (1,3): [2 8]
```

## Phép toán và broadcasting

Phép toán số học thực hiện **từng phần tử (element-wise)**:

```python
a = np.array([1, 2, 3]); b = np.array([10, 20, 30])
print(a + b, a * b, a ** 2, np.sqrt(a), np.exp(a))
```

**Broadcasting** cho phép tính toán giữa các mảng khác shape bằng cách “kéo giãn” chiều có kích thước 1:

```python
M = np.ones((3, 4))
v = np.array([1, 2, 3, 4])      # shape (4,)  -> kéo thành (3, 4)
print(M + v)
col = np.array([[10], [20], [30]])  # shape (3, 1) -> (3, 4)
print(M * col)
```

Quy tắc: so sánh shape từ phải sang trái; hai chiều tương thích khi **bằng nhau hoặc một trong hai bằng 1**.

## Hàm tổng hợp theo trục (axis)

```python
x = np.array([[1, 2, 3],
              [4, 5, 6]])
print(x.sum())             # 21
print(x.sum(axis=0))       # theo cột: [5 7 9]
print(x.sum(axis=1))       # theo hàng: [ 6 15]
print(x.mean(axis=0), x.max(axis=1), x.argmax(axis=1))
```

Ghép và tách mảng:

```python
a = np.array([[1, 2], [3, 4]]); b = np.array([[5, 6]])
print(np.concatenate((a, b), axis=0))      # thêm hàng
print(np.concatenate((a, a), axis=1))      # thêm cột
print(np.vstack([a, b]), np.hstack([a, a]))
```

## Ví dụ: phân tích dữ liệu Advertising

Bài tập Module 2 – Week 1 dùng file `advertising.csv` (cột TV, Radio, Newspaper, Sales):

```python
data = np.genfromtxt("advertising.csv", delimiter=",", skip_header=1)
tv, radio, newspaper, sales = data[:, 0], data[:, 1], data[:, 2], data[:, 3]

print(sales.max(), sales.argmax())          # giá trị & vị trí lớn nhất
print(tv.mean())                            # trung bình TV
print((sales >= 20).sum())                  # số bản ghi Sales >= 20
print(radio[sales >= 15].mean())            # trung bình Radio khi Sales >= 15
print(sales[newspaper > newspaper.mean()].sum())
```

## Ứng dụng thực tế

- **Nền tảng của hệ sinh thái:** pandas, scikit-learn, OpenCV, matplotlib đều dùng mảng NumPy làm định dạng dữ liệu chung.
- **Xử lý ảnh:** mỗi ảnh là một mảng `(cao, rộng, 3)`; cắt, lật, chuẩn hóa ảnh chỉ bằng indexing và broadcasting.
- **Tính toán khoa học:** mô phỏng vật lý, tài chính định lượng chạy nhanh hơn vòng lặp Python hàng chục đến hàng trăm lần nhờ vector hóa.
- **Phân tích marketing:** như ví dụ Advertising, tính tổng, trung bình, tương quan giữa chi phí quảng cáo và doanh số.

```quiz
[
  {"q": "np.arange(12).reshape(3, -1).shape là?", "options": ["(3, 3)", "(3, 4)", "(4, 3)", "(12, 3)"], "answer": 1},
  {"q": "Với x shape (2, 3), x.sum(axis=0) có shape?", "options": ["(2,)", "(3,)", "(2, 3)", "()"], "answer": 1},
  {"q": "arr = np.arange(10); arr[arr % 2 == 1] là?", "options": ["[0 2 4 6 8]", "[1 3 5 7 9]", "[True False ...]", "Lỗi"], "answer": 1},
  {"q": "Hai shape nào broadcast được với nhau?", "options": ["(3, 4) và (3,)", "(3, 4) và (4,)", "(2, 3) và (3, 2)", "(5,) và (4,)"], "answer": 1},
  {"q": "Slicing trong NumPy trả về?", "options": ["Bản sao độc lập", "View dùng chung bộ nhớ", "List Python", "Tuple"], "answer": 1}
]
```
