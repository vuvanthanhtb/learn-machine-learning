---
objectives:
  - "Khai báo biến, hiểu kiểu dữ liệu cơ bản int, float, str, bool"
  - "Hiểu biến trong Python là “nhãn” trỏ tới đối tượng (địa chỉ, mutable/immutable)"
  - "Sử dụng toán tử và câu lệnh rẽ nhánh if / elif / else"
  - "Xây dựng một chatbot dựa trên luật (rule-based chatbot)"
---

## Biến và kiểu dữ liệu

Python là ngôn ngữ **động** (dynamically typed): không cần khai báo kiểu trước, kiểu được xác định khi gán giá trị.

```python
x = 10            # int   – số nguyên
pi = 3.14         # float – số thực
name = "An"       # str   – chuỗi
flag = True       # bool  – True / False
print(type(x), type(pi), type(name), type(flag))
```

Chuyển đổi kiểu (type casting): `int("5")`, `float("3.2")`, `str(10)`, `bool(0)` → `False`.

Ngoài ra còn các cấu trúc dữ liệu phức hợp: `list`, `tuple`, `set`, `dict` — học kỹ ở Module M02.

## Biến và địa chỉ bộ nhớ

Trong Python, **biến không chứa giá trị mà là một cái tên trỏ tới đối tượng** trong bộ nhớ. Hàm `id()` trả về định danh (địa chỉ) của đối tượng.

```python
a = [1, 2, 3]
b = a            # b trỏ tới CÙNG đối tượng với a
b.append(4)
print(a)         # [1, 2, 3, 4]  <- a cũng thay đổi!
print(id(a) == id(b))  # True

c = a.copy()     # tạo đối tượng mới
c.append(5)
print(a)         # [1, 2, 3, 4]
```

- **Immutable** (bất biến): `int`, `float`, `str`, `tuple`, `bool` — “thay đổi” thực chất là tạo đối tượng mới.
- **Mutable** (khả biến): `list`, `dict`, `set` — thay đổi tại chỗ, mọi tên trỏ tới đều thấy.

> Lỗi kinh điển: dùng list làm giá trị mặc định của tham số `def f(x=[])`. List này được tạo **một lần** và dùng chung cho mọi lần gọi. Hãy dùng `x=None` rồi tạo list bên trong.

## Toán tử

| Nhóm | Toán tử |
|---|---|
| Số học | `+ - * / // % **` |
| So sánh | `== != > < >= <=` |
| Logic | `and or not` |
| Gán | `= += -= *= /=` |
| Thành viên | `in`, `not in` |

`7 / 2 = 3.5`, `7 // 2 = 3` (chia lấy nguyên), `7 % 2 = 1` (chia lấy dư), `2 ** 10 = 1024`.

## Rẽ nhánh if / elif / else

```python
x = int(input("Nhập x: "))
if x > 0:
    print("Số dương")
elif x == 0:
    print("Số không")
else:
    print("Số âm")
```

Python dùng **thụt lề (indentation)** 4 dấu cách để xác định khối lệnh. Biểu thức điều kiện ngắn gọn: `label = "pass" if score >= 5 else "fail"`.

Ví dụ: xếp loại học lực

```python
def grade(score):
    if not 0 <= score <= 10:
        return "Điểm không hợp lệ"
    if score >= 8.5:
        return "Giỏi"
    elif score >= 7:
        return "Khá"
    elif score >= 5:
        return "Trung bình"
    return "Yếu"
```

## Dự án nhỏ: Rule-based Chatbot

Chatbot dựa trên luật dùng **if/elif** để khớp từ khóa trong câu người dùng và trả lời theo kịch bản. Đây là dạng AI đơn giản nhất — không học từ dữ liệu.

```python
def chatbot():
    print("Bot: Xin chào! Gõ 'bye' để thoát.")
    while True:
        text = input("Bạn: ").lower().strip()
        if text in ("bye", "tạm biệt"):
            print("Bot: Hẹn gặp lại!")
            break
        elif "xin chào" in text or "hello" in text:
            print("Bot: Chào bạn, mình có thể giúp gì?")
        elif "học phí" in text:
            print("Bot: Bạn vui lòng xem mục Học phí trên website nhé.")
        elif "python" in text:
            print("Bot: Python là ngôn ngữ phổ biến nhất cho AI!")
        else:
            print("Bot: Xin lỗi, mình chưa hiểu câu hỏi.")

chatbot()
```

**Hạn chế:** không hiểu câu nói khác cách diễn đạt, phải viết luật thủ công cho mọi trường hợp. Ở Module dự án, ta sẽ nâng cấp lên **RAG chatbot** dùng mô hình ngôn ngữ lớn.

## Ứng dụng thực tế

- **Chatbot chăm sóc khách hàng dạng luật:** nhận diện từ khóa (“giá”, “bảo hành”, “đổi trả”) rồi trả lời theo kịch bản. Nhiều tổng đài vẫn dùng lớp luật này trước khi chuyển sang mô hình ML.
- **Hệ thống cảnh báo:** `if nhiệt_độ > ngưỡng: gửi_cảnh_báo()` trong giám sát máy chủ, cảm biến IoT.
- **Lọc dữ liệu đầu vào:** kiểm tra kiểu và miền giá trị (tuổi âm, email thiếu `@`) trước khi đưa vào mô hình.
- **Hậu xử lý dự đoán:** chuyển xác suất thành quyết định, ví dụ `"spam" if p > 0.5 else "ham"`.

## Bài tập

1. Viết chương trình nhập 3 cạnh, kiểm tra có tạo thành tam giác không và đó là tam giác gì (đều, cân, vuông, thường).
2. Viết hàm kiểm tra năm nhuận.
3. Mở rộng chatbot: thêm luật trả lời giờ hiện tại (dùng `datetime`).

```quiz
[
  {"q": "Kết quả của 7 // 2 trong Python?", "options": ["3.5", "3", "4", "1"], "answer": 1},
  {"q": "Kiểu nào sau đây là mutable?", "options": ["tuple", "str", "list", "int"], "answer": 2},
  {"q": "a = [1,2]; b = a; b.append(3). Giá trị của a?", "options": ["[1, 2]", "[1, 2, 3]", "[3]", "Lỗi"], "answer": 1, "explain": "a và b cùng trỏ tới một list."},
  {"q": "bool(0) trả về?", "options": ["True", "False", "0", "None"], "answer": 1},
  {"q": "Hạn chế lớn nhất của rule-based chatbot là gì?", "options": ["Chạy chậm", "Cần GPU", "Phải viết luật thủ công, không hiểu cách diễn đạt mới", "Không chạy được trên web"], "answer": 2}
]
```
