---
objectives:
  - "Biểu diễn dữ liệu bằng vector và ma trận"
  - "Tính độ dài vector, tích vô hướng, phép nhân ma trận – vector, ma trận – ma trận"
  - "Hiểu ma trận đơn vị, ma trận nghịch đảo, giá trị riêng – vector riêng"
  - "Liên hệ hệ phương trình tuyến tính với mô hình hồi quy"
---

## Dữ liệu là vector và ma trận

Một mẫu dữ liệu với $n$ đặc trưng là **vector** $\mathbf{v} \in \mathbb{R}^n$. Một tập $m$ mẫu là **ma trận** $A \in \mathbb{R}^{m \times n}$ (m hàng, n cột).

Ví dụ dữ liệu quảng cáo: mỗi hàng là (TV, Radio, Newspaper), nhãn là Sales. Mô hình tuyến tính:

$$
\text{Sales} = a_1 \cdot TV + a_2 \cdot Radio + a_3 \cdot Newspaper + b
$$

Với nhiều mẫu, ta có **hệ phương trình tuyến tính** $A\mathbf{x} = \mathbf{b}$:

$$
\begin{bmatrix} T_1 & R_1 & N_1 \\ T_2 & R_2 & N_2 \\ T_3 & R_3 & N_3 \end{bmatrix}
\begin{bmatrix} a_1 \\ a_2 \\ a_3 \end{bmatrix}
=
\begin{bmatrix} S_1 \\ S_2 \\ S_3 \end{bmatrix}
$$

Đại số tuyến tính là ngôn ngữ của Machine Learning.

## Phép toán trên vector

$$
\mathbf{u} \pm \mathbf{v} = [u_1 \pm v_1, \dots, u_n \pm v_n], \qquad
\mathbf{u} \odot \mathbf{v} = [u_1 v_1, \dots, u_n v_n] \;(\text{Hadamard})
$$

**Độ dài (chuẩn L2):**

$$
\|\mathbf{v}\| = \sqrt{\sum_{i=1}^n v_i^2}
$$

**Tích vô hướng (dot product):**

$$
\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^n u_i v_i = \|\mathbf{u}\|\,\|\mathbf{v}\| \cos\theta
$$

```python
import numpy as np

def compute_vector_length(v):
    return np.sqrt(np.sum(v ** 2))        # hoặc np.linalg.norm(v)

def compute_dot_product(u, v):
    return np.sum(u * v)                  # hoặc u @ v, np.dot(u, v)

v = np.array([-2, 4, 9, 21])
print(round(compute_vector_length(v), 2))  # 23.28
print(compute_dot_product(np.array([0, 1, -1, 2]), np.array([2, 5, 1, 0])))  # 4
```

## Nhân ma trận

**Ma trận × vector:** $A \in \mathbb{R}^{m\times n}$, $\mathbf{v} \in \mathbb{R}^n$ → $A\mathbf{v} \in \mathbb{R}^m$, phần tử $i$ là tích vô hướng hàng $i$ của $A$ với $\mathbf{v}$.

**Ma trận × ma trận:** $A \in \mathbb{R}^{m\times n}$, $B \in \mathbb{R}^{n\times p}$ → $C = AB \in \mathbb{R}^{m\times p}$:

$$
c_{ij} = \sum_{k=1}^n a_{ik} b_{kj}
$$

Điều kiện: **số cột của A = số hàng của B**. Phép nhân ma trận **không giao hoán**: $AB \ne BA$.

```python
m1 = np.array([[0, 1, 2],
               [2, -3, 1]])
m2 = np.array([[1, -3],
               [6, 1],
               [0, -1]])
print(m1 @ m2)          # np.matmul / np.dot
# [[  6  -1]
#  [-16 -10]]

M = np.array([[-1, 1, 1], [0, -4, 9]])
v = np.array([0, 2, 1])
print(M @ v)            # [3 1]
```

> `*` là nhân **từng phần tử**, `@` là nhân **ma trận**. Nhầm lẫn hai phép này là lỗi rất phổ biến.

Mỗi lớp `nn.Linear` trong mạng nơ-ron chính là một phép nhân ma trận $XW^\top + b$.

## Ma trận đơn vị và nghịch đảo

Ma trận đơn vị $I$: $AI = IA = A$. Ma trận nghịch đảo $A^{-1}$ của ma trận vuông $A$ thỏa $AA^{-1} = I$, tồn tại khi $\det(A) \ne 0$. Với ma trận $2\times 2$:

$$
A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}, \quad
\det(A) = ad - bc, \quad
A^{-1} = \frac{1}{\det A}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}
$$

```python
A = np.array([[-2, 6], [8, -4]])
print(np.linalg.det(A))           # -40.0
print(np.linalg.inv(A))           # [[0.1 0.15] [0.2 0.05]]

# Giải hệ Ax = b
b = np.array([4, 0])
print(np.linalg.solve(A, b))
```

## Giá trị riêng và vector riêng

Vector $\mathbf{v} \ne 0$ là **vector riêng (eigenvector)** của $A$ với **giá trị riêng (eigenvalue)** $\lambda$ nếu:

$$
A\mathbf{v} = \lambda \mathbf{v} \quad\Longleftrightarrow\quad \det(A - \lambda I) = 0
$$

Nghĩa là $A$ chỉ **co giãn** $\mathbf{v}$ chứ không đổi hướng. Đây là nền tảng của **PCA** (giảm chiều dữ liệu), PageRank, phân tích ổn định hệ thống.

```python
A = np.array([[0.9, 0.2], [0.1, 0.8]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print(eigenvalues)                 # [1.  0.7]
v = eigenvectors[:, 0]
print(A @ v, eigenvalues[0] * v)   # bằng nhau
```

## Ứng dụng thực tế

- **Mạng nơ-ron:** mỗi lớp `Linear` là một phép nhân ma trận $XW + b$; GPU được thiết kế để tăng tốc chính phép toán này.
- **Đồ họa máy tính và robot:** xoay, dịch, co giãn vật thể bằng ma trận biến đổi.
- **Hệ thống gợi ý:** ma trận người dùng × sản phẩm được phân rã thành tích hai ma trận nhỏ (matrix factorization).
- **Giá trị riêng:** nền tảng của PCA (giảm chiều) và thuật toán PageRank xếp hạng trang web.

```quiz
[
  {"q": "Độ dài của vector [-2, 4, 9, 21] (làm tròn 2 chữ số)?", "options": ["43.28", "33.28", "13.28", "23.28"], "answer": 3},
  {"q": "A shape (2, 3) nhân B shape (3, 2). Kết quả có shape?", "options": ["(2, 2)", "(3, 3)", "(2, 3)", "Không nhân được"], "answer": 0},
  {"q": "[[0,1,2],[2,-3,1]] @ [[1,-3],[6,1],[0,-1]] bằng?", "options": ["[[9 -1] [-16 -10]]", "[[8 -1] [-16 -10]]", "[[6 -1] [-16 -10]]", "[[7 -1] [-16 -10]]"], "answer": 2},
  {"q": "Ma trận vuông A có nghịch đảo khi?", "options": ["det(A) = 0", "det(A) ≠ 0", "A đối xứng", "A có toàn số dương"], "answer": 1},
  {"q": "Av = λv nghĩa là?", "options": ["A xoay v 90 độ", "A chỉ co giãn v theo hệ số λ", "v vuông góc với A", "A = λ"], "answer": 1}
]
```
