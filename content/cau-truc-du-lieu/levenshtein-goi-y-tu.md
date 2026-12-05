---
objectives:
  - "Hiểu khái niệm khoảng cách chỉnh sửa (edit distance) Levenshtein"
  - "Cài đặt Levenshtein bằng quy hoạch động (dynamic programming) với list 2 chiều"
  - "Xây dựng hệ thống gợi ý từ / sửa lỗi chính tả (spell checking)"
---

## Bài toán

Người dùng gõ sai `"yu"`. Ta muốn gợi ý từ đúng gần nhất trong từ điển: `"you"`. Cần một độ đo “hai chuỗi khác nhau bao nhiêu”.

**Khoảng cách Levenshtein** giữa chuỗi `source` và `target` là **số phép biến đổi tối thiểu** để biến `source` thành `target`, với 3 phép:

- **Chèn (insert)** một ký tự — chi phí 1
- **Xóa (delete)** một ký tự — chi phí 1
- **Thay thế (substitute)** một ký tự — chi phí 1 (0 nếu hai ký tự giống nhau)

Ví dụ: `"kitten" → "sitting"` có khoảng cách 3 (k→s, e→i, chèn g).

## Quy hoạch động

Gọi $D[i][j]$ là khoảng cách giữa $i$ ký tự đầu của source và $j$ ký tự đầu của target:

$$
D[i][0] = i, \qquad D[0][j] = j
$$

$$
D[i][j] = \min
\begin{cases}
D[i-1][j] + 1 & \text{(xóa)}\\
D[i][j-1] + 1 & \text{(chèn)}\\
D[i-1][j-1] + [s_i \ne t_j] & \text{(thay thế / giữ nguyên)}
\end{cases}
$$

Kết quả là ô góc dưới phải $D[m][n]$.

```python
def levenshtein_distance(source, target):
    m, n = len(source), len(target)
    D = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        D[i][0] = i
    for j in range(n + 1):
        D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_cost = 0 if source[i - 1] == target[j - 1] else 1
            D[i][j] = min(D[i - 1][j] + 1,          # delete
                          D[i][j - 1] + 1,          # insert
                          D[i - 1][j - 1] + sub_cost)  # substitute
    return D[m][n]

print(levenshtein_distance("yu", "you"))          # 1
print(levenshtein_distance("kitten", "sitting"))  # 3
```

Độ phức tạp thời gian và bộ nhớ $O(m \cdot n)$. Có thể giảm bộ nhớ về $O(n)$ vì mỗi hàng chỉ phụ thuộc hàng trước.

```demo
levenshtein
```

## Hệ thống gợi ý từ

1. Chuẩn bị **từ điển** (vocabulary) — ví dụ đọc từ file `vocab.txt`.
2. Với từ người dùng nhập, tính Levenshtein tới mọi từ trong từ điển.
3. Sắp xếp tăng dần theo khoảng cách và trả về top-k.

```python
def suggest(word, vocab, k=3):
    scored = [(levenshtein_distance(word, v), v) for v in vocab]
    scored.sort()
    return [v for _, v in scored[:k]]

vocab = ["you", "your", "yes", "yoga", "young", "hello", "help"]
print(suggest("yu", vocab))     # ['you', 'yes', 'yoga'] (tùy thứ tự)
```

Triển khai bằng **Streamlit** (xem bài Streamlit): ô nhập từ → hiển thị từ đúng và bảng khoảng cách.

## Sửa lỗi chính tả xác suất (Norvig)

Cách tiếp cận của Peter Norvig kết hợp khoảng cách chỉnh sửa và **xác suất**:

$$
\hat{c} = \arg\max_{c \in \text{candidates}} P(c) \cdot P(w \mid c)
$$

- Sinh mọi từ cách `w` 1 hoặc 2 phép biến đổi (`edits1`, `edits2`), giữ lại từ có trong từ điển.
- $P(c)$ — tần suất xuất hiện của từ $c$ trong một kho văn bản lớn (dùng dictionary đếm tần suất!).
- Ưu tiên ứng viên khoảng cách 1 trước khoảng cách 2.

```python
import string

def edits1(word):
    letters = string.ascii_lowercase
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
    inserts = [L + c + R for L, R in splits for c in letters]
    return set(deletes + transposes + replaces + inserts)
```

## Ứng dụng thực tế

- **Sửa lỗi chính tả và gợi ý tìm kiếm:** “Did you mean…?” trên công cụ tìm kiếm, bàn phím điện thoại.
- **Tìm kiếm mờ (fuzzy matching):** khớp tên khách hàng, địa chỉ viết sai lệch khi gộp dữ liệu từ nhiều nguồn.
- **Hậu xử lý OCR và nhận dạng giọng nói:** đối chiếu từ nhận dạng sai với từ điển. Metric **WER / CER** của ASR, OCR chính là khoảng cách chỉnh sửa chia cho độ dài.
- **Tin sinh học:** so sánh trình tự DNA, protein bằng các thuật toán căn chỉnh cùng ý tưởng quy hoạch động.

```quiz
[
  {"q": "Khoảng cách Levenshtein giữa 'yu' và 'you'?", "options": ["0", "1", "2", "3"], "answer": 1},
  {"q": "D[i][0] được khởi tạo bằng?", "options": ["0", "i", "j", "1"], "answer": 1, "explain": "Cần i phép xóa để biến i ký tự thành chuỗi rỗng."},
  {"q": "Levenshtein('kitten', 'sitting') bằng?", "options": ["2", "3", "4", "7"], "answer": 1},
  {"q": "Độ phức tạp thời gian của thuật toán quy hoạch động với chuỗi dài m, n?", "options": ["O(m + n)", "O(m·n)", "O(2^n)", "O(log n)"], "answer": 1}
]
```
