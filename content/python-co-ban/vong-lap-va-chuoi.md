---
objectives:
  - "Sử dụng vòng lặp for, while cùng range, break, continue"
  - "Duyệt string, list, tuple, dictionary; dùng enumerate và zip"
  - "Thao tác chuỗi cơ bản (slicing, split, join, lower, replace)"
  - "Viết pipeline tiền xử lý văn bản đơn giản cho NLP"
---

## Vòng lặp for

Vòng lặp `for` duyệt qua từng phần tử của một **iterable** (đối tượng có thể lặp): `range`, `str`, `list`, `tuple`, `dict`…

```python
for i in range(5):        # 0, 1, 2, 3, 4
    print(i)

for ch in "AI VIETNAM":   # từng ký tự
    print(ch)

fruits = ["apple", "banana", "cherry"]
for fruit in fruits:
    print(fruit)

scores = {"Bông": 90, "Lan": 85}
for name, score in scores.items():
    print(name, score)
```

`range(start, stop, step)` sinh dãy từ `start` đến `stop - 1` với bước `step`: `range(10, 0, -2)` → 10, 8, 6, 4, 2.

### enumerate và zip

```python
for idx, fruit in enumerate(fruits):          # lấy cả chỉ số
    print(idx, fruit)

names = ["An", "Bình"]; ages = [20, 22]
for n, a in zip(names, ages):                 # duyệt song song
    print(f"{n} - {a}")
```

## Vòng lặp while

`while` lặp **khi điều kiện còn đúng** — phù hợp khi chưa biết trước số lần lặp.

```python
x = 0
while x < 5:
    print(x)
    x += 1      # quên dòng này -> vòng lặp vô hạn!
```

### break và continue

```python
for i in range(10):
    if i == 7:
        break        # thoát hẳn vòng lặp
    if i % 2 == 0:
        continue     # bỏ qua phần còn lại, sang lần lặp kế
    print(i)         # 1 3 5
```

### Vòng lặp lồng nhau

```python
for i in range(1, 4):
    for j in range(1, 4):
        print(f"{i} x {j} = {i * j}")
```

## Xử lý chuỗi (string)

Chuỗi là **immutable**, hỗ trợ indexing và slicing `s[start:stop:step]`:

```python
s = "Machine Learning"
print(s[0], s[-1])        # M g
print(s[0:7])             # Machine
print(s[::-1])            # gninraeL enihcaM  (đảo ngược)
print(s.lower(), s.upper())
print(s.split())          # ['Machine', 'Learning']
print("-".join(["a", "b", "c"]))   # a-b-c
print(s.replace("Machine", "Deep"))
print(s.startswith("Mach"), "Learn" in s)
```

## Tiền xử lý văn bản (text preprocessing)

Trước khi đưa văn bản vào mô hình NLP, ta thường chuẩn hóa:

1. Chuyển về chữ thường (lowercase)
2. Loại bỏ dấu câu và ký tự đặc biệt
3. Tách từ (tokenization)
4. Loại stop words (“the”, “is”, “và”, “của”…)

```python
import string

STOP_WORDS = {"the", "is", "a", "an", "of", "to", "and"}

def preprocess(text):
    text = text.lower()
    # xóa dấu câu
    for p in string.punctuation:
        text = text.replace(p, " ")
    tokens = text.split()
    return [t for t in tokens if t not in STOP_WORDS]

print(preprocess("The cat is on the mat, and it is happy!"))
# ['cat', 'on', 'mat', 'it', 'happy']
```

> Đây chính là bước đầu tiên của dự án **phân loại tin nhắn Spam** ở cấp độ Nâng cao.

### List comprehension

Cách viết vòng lặp ngắn gọn, “pythonic”:

```python
squares = [x ** 2 for x in range(10)]
evens = [x for x in range(20) if x % 2 == 0]
lengths = {w: len(w) for w in ["ai", "python", "ml"]}   # dict comprehension
```

## Ứng dụng thực tế

- **Làm sạch văn bản trước khi huấn luyện:** chuyển chữ thường, bỏ dấu câu, tách từ cho bình luận, đánh giá sản phẩm.
- **Phân tích log:** duyệt hàng triệu dòng log server để đếm lỗi, tìm IP truy cập bất thường.
- **Chuẩn hóa dữ liệu nhập tay:** số điện thoại, địa chỉ, tên người viết không thống nhất.
- **Vòng lặp huấn luyện:** mọi mô hình học sâu đều là `for epoch in range(...)` lồng `for batch in loader`.

## Bài tập

1. Đếm số nguyên âm trong một chuỗi.
2. Kiểm tra chuỗi palindrome (đọc xuôi ngược như nhau), bỏ qua khoảng trắng và hoa thường.
3. In tam giác số:
   ```text
   1
   1 2
   1 2 3
   ```
4. Viết hàm tính giai thừa bằng `while` và bằng `for`.

```quiz
[
  {"q": "list(range(2, 10, 3)) bằng?", "options": ["[2, 5, 8]", "[2, 5, 8, 11]", "[3, 6, 9]", "[2, 3, 4]"], "answer": 0},
  {"q": "'python'[::-1] trả về?", "options": ["'python'", "'nohtyp'", "'p'", "Lỗi"], "answer": 1},
  {"q": "Lệnh nào bỏ qua lần lặp hiện tại và sang lần lặp kế tiếp?", "options": ["break", "pass", "continue", "return"], "answer": 2},
  {"q": "[x*2 for x in range(4) if x % 2 == 1] bằng?", "options": ["[2, 6]", "[0, 4]", "[1, 3]", "[0, 2, 4, 6]"], "answer": 0},
  {"q": "'a,b,c'.split(',') trả về?", "options": ["'abc'", "['a', 'b', 'c']", "('a','b','c')", "['a,b,c']"], "answer": 1}
]
```
