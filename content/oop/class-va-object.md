---
objectives:
  - "Phân biệt lập trình thủ tục và lập trình hướng đối tượng"
  - "Định nghĩa class, tạo object, dùng __init__, self, thuộc tính và phương thức"
  - "Hiểu 4 tính chất: đóng gói, kế thừa, đa hình, trừu tượng"
  - "Mô hình hóa bài toán bằng sơ đồ lớp (UML class diagram)"
---

## Từ thủ tục đến hướng đối tượng

- **Lập trình thủ tục (procedural):** viết các hàm thao tác trên dữ liệu; dữ liệu và hàm tách rời.
- **Lập trình hướng đối tượng (OOP):** gom **dữ liệu (thuộc tính)** và **hành vi (phương thức)** vào cùng một **đối tượng**.

> **Class** là bản thiết kế (template); **object** là một thể hiện (instance) cụ thể của class.

Ví dụ trong bài giảng: *“Một con mèo có tên, màu lông và tuổi. Hoạt động hằng ngày của mèo gồm ngủ, đi dạo và ăn.”*

```text
┌──────────────────┐
│       Cat        │  <- tên lớp
├──────────────────┤
│ + name: str      │  <- thuộc tính (attributes)
│ + color: str     │
│ + age: float     │
├──────────────────┤
│ + sleep()        │  <- phương thức (methods)
│ + walk()         │
│ + eat()          │
└──────────────────┘
```

## Class và object trong Python

```python
class Cat:
    def __init__(self, name="Calico", age=0.8):   # hàm khởi tạo (constructor)
        self.name = name                          # thuộc tính của đối tượng
        self.age = age

    def describe(self):                           # phương thức
        print(f"{self.name} is {self.age} years old")

    def birthday(self):
        self.age += 1

kitty = Cat()                 # tạo object với giá trị mặc định
tom = Cat("Tom", 2)
tom.birthday()
kitty.describe()              # Calico is 0.8 years old
tom.describe()                # Tom is 3 years old
```

- `self` luôn là tham số **đầu tiên** của phương thức, tham chiếu tới chính object đang gọi.
- Gọi phương thức khác bên trong lớp: `self.method(...)`.
- **Thuộc tính lớp (class attribute)** dùng chung cho mọi object; **thuộc tính đối tượng** riêng cho từng object.

## 1. Đóng gói (Encapsulation)

Ẩn chi tiết bên trong, chỉ cho truy cập qua phương thức. Python dùng quy ước:

- `name` — public
- `_name` — protected (quy ước “dùng nội bộ”)
- `__name` — private (bị *name mangling* thành `_ClassName__name`)

```python
class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.__balance = balance

    @property
    def balance(self):           # getter chỉ đọc
        return self.__balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.__balance += amount

acc = BankAccount("An", 100)
acc.deposit(50)
print(acc.balance)        # 150
# acc.__balance -> AttributeError
```

## 2. Kế thừa (Inheritance)

Lớp con thừa hưởng thuộc tính và phương thức của lớp cha, có thể mở rộng hoặc ghi đè (override).

```python
class Person:
    def __init__(self, name, yob):
        self._name = name
        self._yob = yob

    def get_yob(self):
        return self._yob

    def describe(self):
        print(f"Name: {self._name} - YoB: {self._yob}", end="")

class Student(Person):
    def __init__(self, name, yob, grade):
        super().__init__(name, yob)        # gọi constructor lớp cha
        self._grade = grade

    def describe(self):
        print("Student - ", end="")
        super().describe()
        print(f" - Grade: {self._grade}")

class Doctor(Person):
    def __init__(self, name, yob, specialist):
        super().__init__(name, yob)
        self._specialist = specialist

    def describe(self):
        print("Doctor - ", end="")
        super().describe()
        print(f" - Specialist: {self._specialist}")
```

## 3. Đa hình (Polymorphism)

Cùng một lời gọi `describe()`, mỗi đối tượng thực hiện theo cách riêng. Bài tập **Ward** trong Module 1 – Week 3:

```python
class Ward:
    def __init__(self, name):
        self.__name = name
        self.__people = []

    def add_person(self, person):
        self.__people.append(person)

    def describe(self):
        print(f"Ward Name: {self.__name}")
        for p in self.__people:
            p.describe()                      # đa hình!

    def count_doctor(self):
        return sum(isinstance(p, Doctor) for p in self.__people)

    def sort_age(self):                       # tuổi tăng dần = năm sinh giảm dần
        self.__people.sort(key=lambda p: p.get_yob(), reverse=True)

ward = Ward("Ward1")
ward.add_person(Student("studentA", 2010, "7"))
ward.add_person(Doctor("doctorA", 1945, "Endocrinologists"))
ward.add_person(Doctor("doctorB", 1975, "Cardiologists"))
print(ward.count_doctor())   # 2
```

## 4. Trừu tượng (Abstraction)

Lớp trừu tượng định nghĩa “hợp đồng” mà lớp con bắt buộc cài đặt.

```python
from abc import ABC, abstractmethod

class Shape(ABC):
    @abstractmethod
    def area(self): ...

class Square(Shape):
    def __init__(self, side):
        self.side = side
    def area(self):
        return self.side ** 2

# Shape()  -> TypeError: Can't instantiate abstract class
print(Square(3).area())   # 9
```

## Magic methods

Các phương thức đặc biệt `__xxx__` giúp object hoạt động như kiểu dựng sẵn: `__str__`, `__repr__`, `__len__`, `__eq__`, `__lt__`, `__add__`, `__call__`, `__getitem__`…

```python
class Vector:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)
    def __repr__(self):
        return f"Vector({self.x}, {self.y})"

print(Vector(1, 2) + Vector(3, 4))   # Vector(4, 6)
```

## Ứng dụng thực tế

- **Thư viện ML:** mỗi mô hình scikit-learn là một class với `fit`, `predict`; nhờ **đa hình**, `Pipeline` và `GridSearchCV` dùng được với mọi mô hình.
- **Game và mô phỏng:** mỗi nhân vật, xe, cảm biến là một object có trạng thái và hành vi riêng.
- **Hệ thống quản lý:** nhân viên, đơn hàng, tài khoản ngân hàng được mô hình hóa thành class, dùng kế thừa cho các loại tài khoản khác nhau.
- **Kết nối dữ liệu:** một lớp trừu tượng `DataSource` với các lớp con đọc từ CSV, SQL, API giúp đổi nguồn dữ liệu mà không sửa logic.

```quiz
[
  {"q": "Tham số đầu tiên của mọi instance method trong Python là?", "options": ["this", "self", "cls", "obj"], "answer": 1},
  {"q": "Thuộc tính __balance trong class BankAccount là?", "options": ["public", "protected", "private (name mangling)", "static"], "answer": 2},
  {"q": "super().__init__(...) dùng để?", "options": ["Tạo object mới", "Gọi constructor của lớp cha", "Xóa object", "Khai báo lớp trừu tượng"], "answer": 1},
  {"q": "Nhiều lớp con cùng cài đặt describe() theo cách khác nhau thể hiện tính chất?", "options": ["Đóng gói", "Kế thừa", "Đa hình", "Trừu tượng"], "answer": 2},
  {"q": "Magic method nào được gọi khi dùng toán tử + ?", "options": ["__plus__", "__add__", "__sum__", "__concat__"], "answer": 1}
]
```
