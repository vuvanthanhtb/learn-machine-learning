---
objectives:
  - "Phân biệt SQL và NoSQL, các loại CSDL NoSQL và định lý CAP"
  - "Thao tác CRUD với MongoDB (insert, find, update, delete)"
  - "Viết Aggregation Pipeline với $match, $project, $group, $sort, $lookup"
  - "Kết nối MongoDB từ Python bằng PyMongo"
---

## Vì sao cần NoSQL?

CSDL quan hệ yêu cầu **lược đồ (schema) cố định** và mở rộng chủ yếu theo chiều dọc (máy mạnh hơn). Dữ liệu hiện đại — log, JSON từ API, mạng xã hội, dữ liệu cảm biến — thường **bán cấu trúc**, thay đổi liên tục và rất lớn. NoSQL ra đời để:

- Linh hoạt schema (schema-less).
- Mở rộng theo chiều ngang (sharding nhiều máy).
- Tối ưu cho từng kiểu truy cập.

| Loại NoSQL | Mô hình | Ví dụ |
|---|---|---|
| Document | Tài liệu JSON/BSON | MongoDB, CouchDB |
| Key-Value | Cặp khóa – giá trị | Redis, DynamoDB |
| Column-family | Cột rộng | Cassandra, HBase |
| Graph | Nút & cạnh | Neo4j |
| Vector | Vector embedding | FAISS, Milvus, pgvector (xem bài Vector DB) |

**Định lý CAP:** một hệ phân tán chỉ đảm bảo được tối đa 2 trong 3: **C**onsistency (nhất quán), **A**vailability (sẵn sàng), **P**artition tolerance (chịu phân vùng mạng).

## MongoDB: database → collection → document

```json
{
  "_id": ObjectId("..."),
  "name": "Facebook",
  "founded_year": 2004,
  "category_code": "social",
  "offices": [{"city": "Menlo Park", "country_code": "USA"}]
}
```

Document có thể lồng mảng và object — không cần JOIN cho dữ liệu đi cùng nhau.

## CRUD

```javascript
// Create
db.students.insertOne({ name: "An", age: 20, skills: ["python", "sql"] })
db.students.insertMany([{ name: "Bình", age: 22 }, { name: "Chi", age: 19 }])

// Read
db.students.find({ age: { $gte: 20 } }, { name: 1, _id: 0 })   // filter, projection
db.students.find({ skills: "python" }).sort({ age: -1 }).limit(5)
db.students.countDocuments({ age: { $lt: 21 } })

// Update
db.students.updateOne({ name: "An" }, { $set: { age: 21 }, $push: { skills: "ml" } })
db.students.updateMany({}, { $inc: { age: 1 } })

// Delete
db.students.deleteOne({ name: "Chi" })
```

Toán tử truy vấn: `$eq $ne $gt $gte $lt $lte $in $nin $and $or $not $exists $regex $elemMatch`.

## Aggregation Pipeline

Pipeline là chuỗi các **stage**, đầu ra stage trước là đầu vào stage sau — giống `|` trong Linux.

```javascript
// Số công ty thành lập mỗi năm trong giai đoạn 2005–2010, nhiều nhất trước
db.companies.aggregate([
  { $match: { founded_year: { $gte: 2005, $lte: 2010 } } },   // ~ WHERE
  { $group: { _id: "$founded_year", total: { $sum: 1 } } },    // ~ GROUP BY
  { $sort: { total: -1 } },                                    // ~ ORDER BY
  { $limit: 3 }
])

// Chọn / đổi tên trường
db.zips.aggregate([
  { $match: { city: "NEW YORK" } },
  { $project: { _id: 0, zip: "$_id", population: "$pop" } }
])
```

| SQL | MongoDB |
|---|---|
| `WHERE` | `$match` |
| `SELECT cols` | `$project` |
| `GROUP BY` + `COUNT/SUM/AVG` | `$group` + `$sum/$avg` |
| `ORDER BY` / `LIMIT` | `$sort` / `$limit` |
| `JOIN` | `$lookup` |
| (mảng → nhiều hàng) | `$unwind` |

```javascript
db.orders.aggregate([
  { $lookup: { from: "customers", localField: "customer_id",
               foreignField: "_id", as: "customer" } },
  { $unwind: "$customer" }
])
```

## Index

Không có index, MongoDB phải quét toàn bộ collection (COLLSCAN). Tạo index trên trường hay lọc:

```javascript
db.students.createIndex({ age: 1 })
db.students.find({ age: 20 }).explain("executionStats")
```

## PyMongo

```python
from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017")
db = client["learn_ml"]
db.students.insert_one({"name": "An", "age": 20})
for doc in db.students.find({"age": {"$gte": 18}}).limit(3):
    print(doc["name"])
```

## Ứng dụng thực tế

- **Dữ liệu bán cấu trúc:** log ứng dụng, sự kiện click, hồ sơ người dùng có trường thay đổi liên tục.
- **Mạng xã hội và nội dung:** bài viết, bình luận lồng nhau lưu tự nhiên dưới dạng document.
- **Lưu metadata của mô hình và thí nghiệm:** tham số, metric, đường dẫn checkpoint của từng lần chạy.
- **Ứng dụng AI:** lưu lịch sử hội thoại chatbot; MongoDB Atlas còn hỗ trợ vector search cho RAG.

```quiz
[
  {"q": "MongoDB thuộc loại NoSQL nào?", "options": ["Key-Value", "Document", "Graph", "Column-family"], "answer": 1},
  {"q": "Stage tương đương WHERE trong SQL?", "options": ["$project", "$group", "$match", "$sort"], "answer": 2},
  {"q": "Định lý CAP nói rằng hệ phân tán đảm bảo tối đa bao nhiêu trong 3 tính chất C, A, P?", "options": ["1", "2", "3", "Tùy cấu hình"], "answer": 1},
  {"q": "Toán tử cập nhật thêm phần tử vào mảng?", "options": ["$set", "$inc", "$push", "$add"], "answer": 2},
  {"q": "Stage nào thực hiện 'JOIN' giữa hai collection?", "options": ["$unwind", "$lookup", "$merge", "$join"], "answer": 1}
]
```
