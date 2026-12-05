---
objectives:
  - "Cài đặt Stack (LIFO) và Queue (FIFO) bằng class với các method chuẩn"
  - "Biết ứng dụng của Stack/Queue trong lập trình và AI"
  - "Hiểu cấu trúc cây (Tree), cây nhị phân và các cách duyệt cây"
---

## Stack — Last In, First Out

Stack giống chồng đĩa: phần tử **vào sau ra trước**. Các thao tác: `push`, `pop`, `top` (peek), `is_empty`, `is_full`.

```python
class MyStack:
    def __init__(self, capacity):
        self.__capacity = capacity
        self.__stack = []

    def is_empty(self):
        return len(self.__stack) == 0

    def is_full(self):
        return len(self.__stack) == self.__capacity

    def push(self, value):
        if self.is_full():
            raise OverflowError("Stack is full")
        self.__stack.append(value)

    def pop(self):
        if self.is_empty():
            raise IndexError("Stack is empty")
        return self.__stack.pop()

    def top(self):
        return None if self.is_empty() else self.__stack[-1]

s = MyStack(capacity=5)
s.push(1); s.push(2)
print(s.is_full(), s.top(), s.pop(), s.top())   # False 2 2 1
```

**Ứng dụng:** call stack của hàm đệ quy, Undo/Redo, kiểm tra ngoặc hợp lệ, duyệt DFS, tính biểu thức hậu tố.

```python
def valid_parentheses(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack

print(valid_parentheses("([]{})"), valid_parentheses("(]"))   # True False
```

## Queue — First In, First Out

Queue giống hàng đợi: **vào trước ra trước**. Thao tác: `enqueue`, `dequeue`, `front`, `is_empty`, `is_full`.

```python
class MyQueue:
    def __init__(self, capacity):
        self.__capacity = capacity
        self.__queue = []

    def is_empty(self):
        return len(self.__queue) == 0

    def is_full(self):
        return len(self.__queue) == self.__capacity

    def enqueue(self, value):
        if self.is_full():
            raise OverflowError("Queue is full")
        self.__queue.append(value)

    def dequeue(self):
        if self.is_empty():
            raise IndexError("Queue is empty")
        return self.__queue.pop(0)     # O(n) — dùng deque để O(1)

    def front(self):
        return None if self.is_empty() else self.__queue[0]
```

Trong thực tế, dùng `collections.deque` để `popleft()` với $O(1)$.

**Ứng dụng:** hàng đợi tác vụ (task queue), duyệt BFS, buffer dữ liệu khi huấn luyện mô hình (data loader prefetch), xử lý request của server.

```demo
stack-queue
```

## Tree — cây

Cây là cấu trúc **phân cấp** gồm các nút (node); mỗi nút có một nút cha (trừ gốc – root) và có thể có nhiều nút con. Nút không có con là **lá (leaf)**.

```python
class Node:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

#        8
#       / \
#      3   10
#     / \    \
#    1   6    14
root = Node(8)
root.left, root.right = Node(3), Node(10)
root.left.left, root.left.right = Node(1), Node(6)
root.right.right = Node(14)
```

### Các cách duyệt cây

```python
def preorder(n):   # gốc - trái - phải
    return [n.value] + preorder(n.left) + preorder(n.right) if n else []

def inorder(n):    # trái - gốc - phải (cây BST -> dãy tăng dần)
    return inorder(n.left) + [n.value] + inorder(n.right) if n else []

def postorder(n):  # trái - phải - gốc
    return postorder(n.left) + postorder(n.right) + [n.value] if n else []

from collections import deque
def bfs(root):     # theo tầng, dùng QUEUE
    out, q = [], deque([root])
    while q:
        n = q.popleft()
        out.append(n.value)
        q.extend(c for c in (n.left, n.right) if c)
    return out

print(inorder(root))   # [1, 3, 6, 8, 10, 14]
print(bfs(root))       # [8, 3, 10, 1, 6, 14]
```

**Cây trong AI:** cây quyết định (Decision Tree), Random Forest, cây cú pháp trong NLP, cây tìm kiếm trong game (Minimax, MCTS), KD-tree để tìm láng giềng gần nhất.

## Ứng dụng thực tế

- **Stack:** chức năng Undo / Redo trong trình soạn thảo, nút Back của trình duyệt, kiểm tra cặp ngoặc trong trình biên dịch.
- **Queue:** hàng đợi xử lý yêu cầu của API dự đoán, hàng đợi tác vụ huấn luyện trên cụm GPU, BFS tìm đường ngắn nhất.
- **Tree:** cây thư mục, cây cú pháp; **Decision Tree** và Random Forest trong ML; **Trie** cho gợi ý tự động hoàn thành từ.
- **Cấu trúc cây trong Vector Database:** KD-tree, Ball tree tăng tốc tìm láng giềng gần nhất.

```quiz
[
  {"q": "Push 1, 2, 3 vào stack rồi pop một lần. Phần tử nhận được?", "options": ["1", "2", "3", "None"], "answer": 2},
  {"q": "Enqueue 1, 2, 3 vào queue rồi dequeue một lần. Phần tử nhận được?", "options": ["1", "2", "3", "None"], "answer": 0},
  {"q": "Duyệt BFS trên cây sử dụng cấu trúc nào?", "options": ["Stack", "Queue", "Set", "Heap"], "answer": 1},
  {"q": "Duyệt inorder một cây nhị phân tìm kiếm (BST) cho ra?", "options": ["Dãy giảm dần", "Dãy tăng dần", "Thứ tự theo tầng", "Ngẫu nhiên"], "answer": 1},
  {"q": "valid_parentheses('(]') trả về?", "options": ["True", "False", "Lỗi", "None"], "answer": 1}
]
```
