---
objectives:
  - "Tạo, truy cập, cập nhật, duyệt dictionary"
  - "Đếm tần suất ký tự và từ bằng dict, Counter, defaultdict"
  - "Đọc file văn bản và xây dựng bảng tần suất từ"
  - "Biết các ứng dụng của dictionary trong AI (từ vựng, one-hot, cache)"
---

## Dictionary

Dictionary lưu các cặp **key → value**, tra cứu trung bình $O(1)$ nhờ bảng băm (hash table). Key phải là kiểu **bất biến** (str, int, tuple…).

```python
student = {"name": "An", "age": 20}
print(student["name"])              # An
print(student.get("email", "N/A"))  # N/A (không lỗi KeyError)
student["age"] = 21                 # cập nhật
student["email"] = "an@example.com"      # thêm mới
del student["email"]                # xóa
print("name" in student)            # True — kiểm tra key

for key, value in student.items():
    print(key, value)
print(list(student.keys()), list(student.values()))
```

## Đếm tần suất ký tự

Bài tập Module 1 – Week 2: cho một chuỗi, trả về dict đếm số lần xuất hiện của mỗi ký tự.

```python
def count_chars(text):
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return counts

print(count_chars("Happiness"))
# {'H': 1, 'a': 1, 'p': 2, 'i': 1, 'n': 1, 'e': 1, 's': 2}
```

## Đếm tần suất từ trong file

```python
def count_words(file_path):
    counter = {}
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.lower()
            for p in ".,!?;:":
                line = line.replace(p, "")
            for word in line.split():
                counter[word] = counter.get(word, 0) + 1
    return counter

# result = count_words("P1_data.txt")
# result["man"]  -> 6
```

```demo
word-freq
```

## Counter và defaultdict

Thư viện chuẩn `collections` có sẵn công cụ tiện hơn:

```python
from collections import Counter, defaultdict

words = "the cat and the hat and the bat".split()
c = Counter(words)
print(c.most_common(2))     # [('the', 3), ('and', 2)]

groups = defaultdict(list)  # giá trị mặc định là list rỗng
for w in words:
    groups[len(w)].append(w)
print(dict(groups))         # {3: ['the', 'cat', 'and', ...]}
```

## Ứng dụng của dictionary trong AI

- **Từ điển từ vựng (vocabulary):** ánh xạ `word → index` để biến văn bản thành vector số.
- **Đếm tần suất cho Naive Bayes:** $P(\text{word} \mid \text{spam})$ được ước lượng từ bảng đếm.
- **Ánh xạ nhãn:** `{"ham": 0, "spam": 1}` và ngược lại.
- **Cache / memoization:** lưu kết quả hàm đã tính.
- **JSON / cấu hình:** dữ liệu trao đổi giữa các hệ thống có cấu trúc giống dict.

```python
corpus = ["i love ai", "ai loves data"]
vocab = {}
for sentence in corpus:
    for w in sentence.split():
        if w not in vocab:
            vocab[w] = len(vocab)
print(vocab)   # {'i': 0, 'love': 1, 'ai': 2, 'loves': 3, 'data': 4}

def bag_of_words(sentence):
    vec = [0] * len(vocab)
    for w in sentence.split():
        if w in vocab:
            vec[vocab[w]] += 1
    return vec

print(bag_of_words("ai love ai"))   # [0, 1, 2, 0, 0]
```

## Ứng dụng thực tế

- **Phân tích mạng xã hội:** đếm hashtag, từ khóa xuất hiện nhiều nhất để phát hiện xu hướng.
- **Phân tích giỏ hàng:** đếm cặp sản phẩm thường được mua cùng nhau để gợi ý “mua kèm”.
- **SEO và quảng cáo:** thống kê từ khóa người dùng tìm kiếm nhiều nhất.
- **Phát hiện bất thường đơn giản:** đếm số lần đăng nhập thất bại theo từng tài khoản hoặc IP.

```quiz
[
  {"q": "d = {'a': 1}. d.get('b', 0) trả về?", "options": ["None", "0", "KeyError", "1"], "answer": 1},
  {"q": "Kiểu nào KHÔNG dùng được làm key của dict?", "options": ["str", "int", "tuple", "list"], "answer": 3, "explain": "list là mutable nên không hash được."},
  {"q": "Counter('banana').most_common(1) là?", "options": ["[('b', 1)]", "[('a', 3)]", "[('n', 2)]", "[('a', 2)]"], "answer": 1},
  {"q": "Độ phức tạp trung bình khi tra cứu key trong dict?", "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"], "answer": 0}
]
```
