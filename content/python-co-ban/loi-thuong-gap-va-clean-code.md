---
objectives:
  - "Đọc hiểu traceback và xử lý các lỗi thường gặp (ZeroDivisionError, NameError, SyntaxError, TypeError, IndexError…)"
  - "Dùng try / except / finally để xử lý ngoại lệ"
  - "Viết code theo chuẩn PEP8 và phong cách “pythonic”"
  - "Hiểu các nguyên tắc DRY, KISS, YAGNI và SOLID"
---

## Các lỗi thường gặp

| Lỗi | Nguyên nhân | Ví dụ |
|---|---|---|
| `SyntaxError` | Sai cú pháp: thiếu `:`, ngoặc, nháy | `if x > 0 print(x)` |
| `IndentationError` | Thụt lề không nhất quán | trộn tab và space |
| `NameError` | Dùng tên chưa định nghĩa, sai chính tả, ngoài phạm vi | `Print(a)` |
| `TypeError` | Phép toán sai kiểu | `"1" + 1` |
| `ValueError` | Đúng kiểu nhưng giá trị không hợp lệ | `int("abc")` |
| `ZeroDivisionError` | Chia cho 0 | `10 / 0` |
| `IndexError` | Chỉ số vượt phạm vi | `[1, 2][5]` |
| `KeyError` | Key không tồn tại trong dict | `{"a": 1}["b"]` |
| `AttributeError` | Đối tượng không có thuộc tính | `(5).append(1)` |

**Đọc traceback từ dưới lên:** dòng cuối cho biết loại lỗi và thông điệp; các dòng phía trên chỉ ra file và số dòng gây lỗi.

## Xử lý ngoại lệ với try / except

```python
def safe_divide(a, b):
    try:
        result = a / b
    except ZeroDivisionError:
        print("Cannot divide by zero")
        return None
    except TypeError as e:
        print("Sai kiểu dữ liệu:", e)
        return None
    else:
        return result          # chạy khi KHÔNG có lỗi
    finally:
        print("Done")          # luôn chạy

safe_divide(10, 0)
```

Chủ động ném lỗi khi đầu vào sai: `raise ValueError("x must be positive")`.

> Đừng viết `except:` trống — nó nuốt mọi lỗi (kể cả `KeyboardInterrupt`) và khiến debug rất khó.

## PEP8 — chuẩn viết code Python

- Thụt lề **4 dấu cách**; dòng tối đa ~79–99 ký tự.
- Tên biến/hàm: `snake_case`; tên lớp: `PascalCase`; hằng số: `UPPER_CASE`.
- Hai dòng trống giữa các hàm/lớp cấp cao nhất; `import` ở đầu file, mỗi dòng một module.
- Khoảng trắng quanh toán tử: `x = a + b`, không phải `x=a+b`.

Công cụ tự động: **black** / **ruff format** (định dạng), **ruff** / **flake8** / **pylint** (kiểm tra).

## Code “pythonic”

```python
# Không pythonic
i = 0
result = []
while i < len(items):
    if items[i] > 0:
        result.append(items[i] * 2)
    i += 1

# Pythonic
result = [x * 2 for x in items if x > 0]
```

Một số thành ngữ hay dùng: `enumerate`, `zip`, unpacking `a, b = b, a`, `with open(...) as f`, `any()/all()`, f-string `f"{name=}"`, `dict.get(key, default)`.

## Clean code: đặt tên, hàm nhỏ, một việc

```python
# Khó hiểu
def calc(l):
    t = 0
    for x in l:
        t += x[1] * x[2]
    return t * 1.1

# Rõ ràng
VAT_RATE = 0.1

def total_with_vat(order_lines):
    subtotal = sum(line.price * line.quantity for line in order_lines)
    return subtotal * (1 + VAT_RATE)
```

Nguyên tắc chung:

- **DRY** (Don't Repeat Yourself) — không lặp lại logic; tách thành hàm.
- **KISS** (Keep It Simple, Stupid) — giải pháp đơn giản nhất chạy được.
- **YAGNI** (You Aren't Gonna Need It) — đừng viết tính năng “phòng khi cần”.

## SOLID

| Nguyên tắc | Ý nghĩa |
|---|---|
| **S**ingle Responsibility | Mỗi lớp/hàm chỉ có một lý do để thay đổi |
| **O**pen/Closed | Mở để mở rộng, đóng để sửa đổi |
| **L**iskov Substitution | Lớp con thay thế được lớp cha mà không làm hỏng chương trình |
| **I**nterface Segregation | Nhiều interface nhỏ tốt hơn một interface “khổng lồ” |
| **D**ependency Inversion | Phụ thuộc vào trừu tượng, không phụ thuộc vào cài đặt cụ thể |

Ví dụ Open/Closed với các hàm kích hoạt — thêm hàm mới không cần sửa code cũ:

```python
from abc import ABC, abstractmethod
import math

class Activation(ABC):
    @abstractmethod
    def __call__(self, x: float) -> float: ...

class Sigmoid(Activation):
    def __call__(self, x):
        return 1 / (1 + math.exp(-x))

class ReLU(Activation):
    def __call__(self, x):
        return max(0.0, x)

def apply(act: Activation, xs):
    return [act(x) for x in xs]

print(apply(ReLU(), [-1, 2]))   # [0.0, 2]
```

## Ứng dụng thực tế

- **Pipeline dữ liệu chạy hằng đêm:** `try / except` giúp một file hỏng không làm sập cả quy trình; lỗi được ghi log để xử lý sau.
- **Làm việc nhóm:** code theo PEP8 và đặt tên rõ ràng giúp review nhanh hơn, ít lỗi hơn khi nhiều người cùng sửa một dự án.
- **Đưa mô hình vào production:** code notebook thường phải viết lại thành module sạch, có hàm nhỏ và kiểm thử được.
- **SOLID trong thư viện ML:** scikit-learn có giao diện chung `fit / predict / transform`, nhờ vậy có thể thay mô hình mà không sửa phần còn lại.

```quiz
[
  {"q": "int('abc') gây ra lỗi gì?", "options": ["TypeError", "ValueError", "NameError", "SyntaxError"], "answer": 1},
  {"q": "Khối nào trong try luôn được thực thi dù có lỗi hay không?", "options": ["except", "else", "finally", "raise"], "answer": 2},
  {"q": "Theo PEP8, tên lớp nên viết theo kiểu?", "options": ["snake_case", "PascalCase", "UPPER_CASE", "kebab-case"], "answer": 1},
  {"q": "Nguyên tắc 'mỗi lớp chỉ có một lý do để thay đổi' là?", "options": ["Open/Closed", "Single Responsibility", "Liskov", "DRY"], "answer": 1},
  {"q": "{'a': 1}['b'] gây ra lỗi?", "options": ["IndexError", "KeyError", "AttributeError", "ValueError"], "answer": 1}
]
```
