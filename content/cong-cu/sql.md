---
objectives:
  - "Hiểu mô hình cơ sở dữ liệu quan hệ: bảng, khóa chính, khóa ngoại"
  - "Viết truy vấn SELECT với WHERE, ORDER BY, LIMIT, các toán tử lọc"
  - "Tổng hợp dữ liệu với GROUP BY, HAVING và các hàm tổng hợp"
  - "Kết nối nhiều bảng bằng JOIN, viết subquery và CTE"
---

## Cơ sở dữ liệu quan hệ

Dữ liệu được tổ chức thành các **bảng (table)** gồm hàng (record) và cột (field). Các bảng liên kết với nhau qua khóa:

- **Primary key (khóa chính):** định danh duy nhất mỗi hàng.
- **Foreign key (khóa ngoại):** cột tham chiếu tới khóa chính của bảng khác.

Ví dụ CSDL bán hàng trong bài học (file `create.sql`):

```text
customers(customer_id PK, first_name, last_name, birth_date, phone, address, city, state, points)
products(product_id PK, name, quantity_in_stock, unit_price)
orders(order_id PK, customer_id FK, order_date, status FK, comments, shipped_date, shipper_id FK)
order_items(order_id FK, product_id FK, quantity, unit_price)   -- PK (order_id, product_id)
shippers(shipper_id PK, name)
order_statuses(order_status_id PK, name)
```

SQL chia thành: **DDL** (`CREATE`, `ALTER`, `DROP`), **DML** (`INSERT`, `UPDATE`, `DELETE`), **DQL** (`SELECT`).

## SELECT cơ bản

```sql
SELECT first_name, last_name, points, points * 1.1 AS bonus_points
FROM customers
WHERE state = 'VA' AND points > 1000
ORDER BY points DESC
LIMIT 5;
```

Các toán tử lọc thường dùng:

```sql
WHERE birth_date > '1990-01-01'
WHERE state IN ('VA', 'GA', 'FL')
WHERE points BETWEEN 1000 AND 3000
WHERE last_name LIKE 'b%'        -- bắt đầu bằng b
WHERE phone IS NULL
```

Thứ tự **thực thi** logic của một câu SELECT: `FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT`.

## Hàm tổng hợp & GROUP BY

```sql
SELECT
    customer_id,
    COUNT(*)            AS num_orders,
    MIN(order_date)     AS first_order
FROM orders
GROUP BY customer_id
HAVING COUNT(*) >= 2          -- lọc SAU khi gom nhóm
ORDER BY num_orders DESC;
```

`WHERE` lọc **hàng** trước khi gom nhóm; `HAVING` lọc **nhóm** sau khi gom. Hàm tổng hợp: `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`.

## JOIN — kết nối bảng

```sql
-- Tổng tiền mỗi đơn hàng kèm tên khách
SELECT o.order_id,
       c.first_name,
       SUM(oi.quantity * oi.unit_price) AS total
FROM orders o
JOIN customers c    ON o.customer_id = c.customer_id
JOIN order_items oi ON o.order_id = oi.order_id
GROUP BY o.order_id, c.first_name
ORDER BY total DESC;
```

| Loại JOIN | Kết quả |
|---|---|
| `INNER JOIN` | Chỉ các hàng khớp ở cả hai bảng |
| `LEFT JOIN` | Mọi hàng bảng trái + hàng khớp bên phải (NULL nếu không có) |
| `RIGHT JOIN` | Ngược lại của LEFT |
| `CROSS JOIN` | Tích Descartes mọi cặp |

```sql
-- Khách hàng chưa từng đặt hàng
SELECT c.customer_id, c.first_name
FROM customers c
LEFT JOIN orders o ON c.customer_id = o.customer_id
WHERE o.order_id IS NULL;
```

## Subquery, CTE và Window function

```sql
-- Sản phẩm có giá cao hơn giá trung bình
SELECT name, unit_price
FROM products
WHERE unit_price > (SELECT AVG(unit_price) FROM products);

-- CTE (WITH) giúp truy vấn dễ đọc
WITH order_totals AS (
    SELECT order_id, SUM(quantity * unit_price) AS total
    FROM order_items GROUP BY order_id
)
SELECT * FROM order_totals WHERE total > 50;

-- Window function: xếp hạng khách theo điểm trong từng bang
SELECT first_name, state, points,
       RANK() OVER (PARTITION BY state ORDER BY points DESC) AS rank_in_state
FROM customers;
```

## Thay đổi dữ liệu

```sql
INSERT INTO products (name, quantity_in_stock, unit_price) VALUES ('Tea', 50, 2.5);
UPDATE customers SET points = points + 50 WHERE birth_date < '1990-01-01';
DELETE FROM orders WHERE status = 3 AND order_date < '2018-01-01';
```

> Luôn chạy `SELECT` với cùng `WHERE` trước khi `UPDATE`/`DELETE` để kiểm tra phạm vi ảnh hưởng.

## SQL trong Python

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect("store.db")
df = pd.read_sql("SELECT * FROM customers WHERE points > 1000", conn)
print(df.head())
```

## Ứng dụng thực tế

- **Lấy dữ liệu huấn luyện:** dữ liệu khách hàng, giao dịch, đơn hàng của doanh nghiệp hầu hết nằm trong CSDL quan hệ.
- **Tạo đặc trưng (feature engineering):** `GROUP BY` và window function tính tổng chi tiêu 30 ngày, số đơn hàng gần nhất của mỗi khách.
- **Báo cáo và dashboard:** doanh thu theo vùng, theo tháng cho bộ phận kinh doanh.
- **Lưu kết quả dự đoán:** ghi điểm rủi ro, nhóm khách hàng vào bảng để các hệ thống khác sử dụng.

```quiz
[
  {"q": "Mệnh đề nào lọc các NHÓM sau GROUP BY?", "options": ["WHERE", "HAVING", "ORDER BY", "LIMIT"], "answer": 1},
  {"q": "LEFT JOIN trả về?", "options": ["Chỉ hàng khớp ở cả hai bảng", "Mọi hàng bảng trái và hàng khớp bên phải", "Mọi hàng bảng phải", "Tích Descartes"], "answer": 1},
  {"q": "Điều kiện tìm last_name bắt đầu bằng 'b'?", "options": ["LIKE '%b'", "LIKE 'b%'", "= 'b*'", "IN ('b')"], "answer": 1},
  {"q": "Trong orders, cột customer_id là?", "options": ["Khóa chính", "Khóa ngoại", "Chỉ mục duy nhất", "Cột tính toán"], "answer": 1},
  {"q": "Thứ tự thực thi logic nào đúng?", "options": ["SELECT → FROM → WHERE", "FROM → WHERE → GROUP BY → SELECT", "WHERE → FROM → SELECT", "GROUP BY → FROM → WHERE"], "answer": 1}
]
```
