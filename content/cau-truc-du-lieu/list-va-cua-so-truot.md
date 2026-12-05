---
objectives:
  - "Tạo, truy cập, cắt (slicing) và sửa đổi list"
  - "Dùng các phương thức append, extend, insert, pop, remove, sort, index, count"
  - "Phân biệt list, tuple, set và biết khi nào dùng cái nào"
  - "Giải bài toán cửa sổ trượt (sliding window) và Top-K"
---

## List là gì?

List là **dãy có thứ tự, khả biến (mutable)**, chứa phần tử có thể khác kiểu. Đây là cấu trúc dữ liệu dùng nhiều nhất trong Python.

```python
data = [6, 5, 7, 1, 9, 2]
print(data[0], data[-1])     # 6 2
print(data[1:4])             # [5, 7, 1]
print(data[::2])             # [6, 7, 9]
print(len(data), min(data), max(data), sum(data))
```

### Các phương thức quan trọng

```python
data.append(4)          # thêm cuối              -> [6, 5, 7, 1, 9, 2, 4]
data.insert(0, 8)       # chèn tại vị trí 0       -> [8, 6, 5, 7, 1, 9, 2, 4]
data.extend([3, 3])     # nối list khác
data.remove(3)          # xóa phần tử ĐẦU TIÊN có giá trị 3
last = data.pop()       # lấy & xóa phần tử cuối
data.sort()             # sắp xếp tại chỗ (tăng dần)
data.sort(reverse=True)
print(data.index(7), data.count(5))
new = sorted(data)      # trả về list MỚI, không đổi data
```

| Thao tác | Độ phức tạp |
|---|---|
| Truy cập `a[i]`, `append`, `pop()` | $O(1)$ |
| `insert(0, x)`, `pop(0)`, `remove`, `in` | $O(n)$ |
| `sort` | $O(n \log n)$ |

## List, tuple, set, dict

| | list | tuple | set | dict |
|---|---|---|---|---|
| Cú pháp | `[1, 2]` | `(1, 2)` | `{1, 2}` | `{"a": 1}` |
| Có thứ tự | ✔ | ✔ | ✘ | ✔ (theo thứ tự chèn) |
| Khả biến | ✔ | ✘ | ✔ | ✔ |
| Trùng lặp | ✔ | ✔ | ✘ | key duy nhất |
| Dùng khi | dãy cần sửa | bản ghi cố định, key của dict | loại trùng, kiểm tra thành viên $O(1)$ | tra cứu theo key |

```python
nums = [1, 2, 2, 3, 3, 3]
unique = list(set(nums))       # loại bỏ phần tử trùng -> [1, 2, 3]
```

## List 2 chiều

List lồng nhau biểu diễn ma trận / ảnh xám / bảng dữ liệu:

```python
matrix = [[1, 2, 3],
          [4, 5, 6]]
print(matrix[1][2])                              # 6
transpose = [[row[i] for row in matrix] for i in range(3)]
```

> Bẫy: `[[0] * 3] * 2` tạo 2 tham chiếu tới **cùng** một list con. Dùng `[[0] * 3 for _ in range(2)]`.

## Bài toán cửa sổ trượt (sliding window)

Cho list số nguyên `num_list` và số `k`. Cửa sổ kích thước `k` trượt từ trái sang phải, mỗi lần một bước. Tìm **giá trị lớn nhất** trong từng cửa sổ.

```python
def max_kernel(num_list, k):
    result = []
    for i in range(len(num_list) - k + 1):
        window = num_list[i:i + k]
        result.append(max(window))
    return result

print(max_kernel([3, 4, 5, 1, -44, 5, 10, 12, 33, 1], k=3))
# [5, 5, 5, 5, 10, 12, 33, 33]
```

Độ phức tạp $O(n \cdot k)$. Có thể tối ưu xuống $O(n)$ bằng `collections.deque` lưu chỉ số các phần tử “ứng viên” giảm dần (monotonic queue).

Đây chính là ý tưởng của **max pooling** trong mạng CNN (cửa sổ 2 chiều).

```demo
sliding-window
```

## Top-K

Tìm `k` phần tử lớn nhất — dùng trong gợi ý sản phẩm, tìm kiếm, chọn dự đoán có độ tin cậy cao nhất.

```python
import heapq

scores = [0.12, 0.85, 0.33, 0.97, 0.56]
print(sorted(scores, reverse=True)[:3])   # O(n log n)
print(heapq.nlargest(3, scores))          # O(n log k)

# Top-K theo chỉ số (giống argsort)
idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
print(idx)    # [3, 1, 4]
```

## Ứng dụng thực tế

- **Giám sát hệ thống:** giá trị lớn nhất / trung bình trong 5 phút gần nhất của CPU, lưu lượng mạng.
- **Tài chính:** đường trung bình động (moving average) 20 ngày, 50 ngày trên biểu đồ giá cổ phiếu.
- **Xử lý tín hiệu và cảm biến:** làm mượt dữ liệu nhiễu từ gia tốc kế, máy đo nhịp tim.
- **Chuỗi thời gian:** tạo đặc trưng “lag” cho mô hình dự báo (bài Dự báo chuỗi thời gian, M10).
- **Top-K:** hiển thị K sản phẩm bán chạy nhất, K kết quả tìm kiếm liên quan nhất.

```quiz
[
  {"q": "data = [6, 5, 7, 1]; data[1:3] là?", "options": ["[6, 5]", "[5, 7]", "[5, 7, 1]", "[7, 1]"], "answer": 1},
  {"q": "max_kernel([3, 4, 5, 1, -44], k=3) trả về?", "options": ["[5, 5, 5]", "[5, 5]", "[3, 4, 5]", "[5]"], "answer": 0},
  {"q": "Cấu trúc nào tự động loại bỏ phần tử trùng?", "options": ["list", "tuple", "set", "str"], "answer": 2},
  {"q": "Khác biệt giữa a.sort() và sorted(a)?", "options": ["Không khác", "sort() sắp xếp tại chỗ, sorted() trả về list mới", "sorted() chỉ dùng cho số", "sort() trả về list mới"], "answer": 1},
  {"q": "Độ phức tạp của a.pop(0) với list n phần tử?", "options": ["O(1)", "O(log n)", "O(n)", "O(n²)"], "answer": 2}
]
```
