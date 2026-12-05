---
objectives:
  - "Hiểu vai trò của hệ thống gợi ý và các loại: popularity-based, content-based, collaborative filtering, hybrid"
  - "Xây dựng utility matrix (user × item) từ dữ liệu đánh giá phim"
  - "Cài đặt gợi ý theo độ phổ biến có hiệu chỉnh (weighted rating)"
  - "Cài đặt content-based với TF-IDF + cosine similarity và item-based collaborative filtering"
---

## Hệ thống gợi ý là gì?

Hệ thống gợi ý (recommendation system) dự đoán những **item** (phim, sản phẩm, bài hát, bài viết) mà một **user** có khả năng thích, dựa trên hành vi trong quá khứ. Netflix, YouTube, Shopee, Spotify đều sống nhờ gợi ý: phần lớn nội dung người dùng xem đến từ các đề xuất. Trong bức tranh ML ở bài Tổng quan, gợi ý thuộc nhánh **association** của học không giám sát. Tuy vậy, nhiều hệ thống hiện đại cũng dùng học có giám sát (dự đoán rating).

## Bộ dữ liệu MovieLens

Thư mục `movie_data` chứa bộ MovieLens 1M (6 040 user, 3 883 phim, 1 000 209 lượt đánh giá):

| File | Cột chính |
|---|---|
| `movies.csv` | `movie_id`, `title`, `genres` (ví dụ `Animation\|Children's\|Comedy`) |
| `ratings.csv` | `user_id`, `movie_id`, `rating` (1–5), `timestamp` |
| `users.csv` | `user_id`, `gender`, `age_desc`, `occ_desc`, `zipcode` |

```python
import pandas as pd
movies  = pd.read_csv("movies.csv",  sep="\t", index_col=0, encoding="latin-1")   # có ký tự é, ü…
ratings = pd.read_csv("ratings.csv", sep="\t", index_col=0)
users   = pd.read_csv("users.csv",   sep="\t", index_col=0)
```

## Các loại hệ thống gợi ý

| Loại | Ý tưởng | Ưu điểm | Nhược điểm |
|---|---|---|---|
| **Popularity-based** | Gợi ý cái mà *mọi người* thích | Đơn giản, không cần dữ liệu cá nhân | Ai cũng nhận gợi ý giống nhau |
| **Content-based** | Gợi ý item **giống** item user đã thích (theo thể loại, mô tả…) | Hoạt động được với item mới | Ít bất ngờ, chỉ quanh quẩn thể loại cũ |
| **Collaborative filtering** | “Người giống bạn cũng thích…”, dựa trên hành vi của cộng đồng | Khám phá được sở thích mới, không cần nội dung item | **Cold start** với user/item mới; ma trận rất thưa |
| **Hybrid** | Kết hợp các cách trên | Bù trừ nhược điểm cho nhau | Phức tạp hơn |

## 1. Popularity-based

Sắp xếp theo rating trung bình là chưa đủ: một phim chỉ có 1 lượt đánh giá 5 sao sẽ đứng đầu bảng. Giải pháp là **weighted rating** (công thức IMDB), kéo phim ít lượt đánh giá về gần trung bình chung:

$$
WR = \frac{v}{v + m} R + \frac{m}{v + m} C
$$

Trong đó $R$ là rating trung bình của phim, $v$ là số lượt đánh giá của phim, $m$ là số lượt tối thiểu (ví dụ phân vị 90) và $C$ là rating trung bình của toàn bộ phim.

```python
stats = ratings.groupby("movie_id")["rating"].agg(["mean", "count"])
C, m = stats["mean"].mean(), stats["count"].quantile(0.9)
q = stats[stats["count"] >= m].copy()
q["score"] = q["count"] / (q["count"] + m) * q["mean"] + m / (q["count"] + m) * C
print(q.join(movies.set_index("movie_id")).sort_values("score", ascending=False)[["title", "score"]].head(10))
```

## 2. Content-based

Biểu diễn mỗi phim bằng vector TF-IDF của `genres` (bài NLP), rồi tìm các phim có **cosine similarity** cao nhất (M05):

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies["genres_text"] = movies["genres"].str.replace("|", " ", regex=False)
tfidf = TfidfVectorizer(token_pattern=r"[^\s]+")
M = tfidf.fit_transform(movies["genres_text"])
sim = cosine_similarity(M)                         # ma trận item × item

def similar_movies(title, k=10):
    i = movies.index[movies["title"] == title][0]
    best = sim[i].argsort()[::-1][1:k + 1]
    return movies["title"].iloc[best].tolist()

similar_movies("Toy Story (1995)")
```

## 3. Collaborative filtering và utility matrix

**Utility matrix** có mỗi dòng là một user, mỗi cột là một item và mỗi ô là rating. Phần lớn các ô bị **trống**, vì không ai xem hết 3 900 phim; độ thưa thường trên 95%.

| | Toy Story | Jumanji | Titanic | Matrix |
|---|---|---|---|---|
| User 1 | 5 | ? | 4 | ? |
| User 2 | 4 | 2 | ? | 5 |
| User 3 | ? | 1 | 5 | 4 |

Nhiệm vụ của collaborative filtering là **điền các dấu “?”**.

- **User-based:** tìm những user có vector rating giống bạn nhất, rồi gợi ý phim họ chấm cao mà bạn chưa xem.
- **Item-based:** hai phim được *cùng một nhóm người* chấm điểm giống nhau thì được coi là tương tự. Ví dụ Amazon dùng “Khách hàng mua sản phẩm này cũng mua…”. Item-based ổn định hơn user-based vì số item thay đổi chậm hơn số user.

```python
utility = ratings.pivot_table(index="user_id", columns="movie_id", values="rating")
print(f"Độ thưa: {utility.isna().mean().mean():.1%}")

# item-based: trừ trung bình của từng user rồi tính cosine giữa các cột
centered = utility.sub(utility.mean(axis=1), axis=0).fillna(0)
item_sim = cosine_similarity(centered.T)
item_sim = pd.DataFrame(item_sim, index=utility.columns, columns=utility.columns)

def recommend_like(movie_id, k=10):
    return item_sim[movie_id].drop(movie_id).nlargest(k).index
```

**Matrix factorization** (SVD, ALS) phân rã utility matrix $R \approx U V^\top$, trong đó mỗi user và mỗi item được biểu diễn bằng một vector ẩn $k$ chiều. Ý tưởng này giống PCA, và chính là **embedding** dùng trong các hệ thống gợi ý deep learning hiện đại. Đó cũng là lý do bộ dữ liệu có sẵn cột `user_emb_id` và `movie_emb_id`.

## Đánh giá hệ thống gợi ý

- **Dự đoán rating:** RMSE và MAE trên các rating được giữ lại làm tập test.
- **Xếp hạng:** Precision@K và Recall@K (trong K phim gợi ý có bao nhiêu phim user thật sự thích), MAP, NDCG.
- **Kinh doanh:** A/B testing trên tỉ lệ click và thời gian xem (bài Kiểm định giả thuyết).

## Ứng dụng thực tế

- **Thương mại điện tử:** “khách hàng mua sản phẩm này cũng mua…”, gợi ý trên trang chủ theo lịch sử xem.
- **Giải trí:** gợi ý phim, nhạc, video tiếp theo trên các nền tảng streaming.
- **Mạng xã hội:** gợi ý bạn bè, sắp xếp bảng tin theo mức độ quan tâm.
- **Tin tức và học tập:** gợi ý bài viết, khóa học phù hợp với sở thích và trình độ.
- **Khởi đầu lạnh (cold start):** người dùng mới dùng gợi ý theo độ phổ biến, sản phẩm mới dùng gợi ý theo nội dung.

```quiz
[
  {"q": "Hệ thống gợi ý cho mọi user cùng một danh sách top phim là loại nào?", "options": ["Content-based", "Popularity-based", "User-based CF", "Hybrid"], "answer": 1},
  {"q": "Vì sao dùng weighted rating thay vì rating trung bình?", "options": ["Để tính nhanh hơn", "Tránh phim có rất ít lượt đánh giá đứng đầu bảng", "Để rating lớn hơn 5", "Bắt buộc với MovieLens"], "answer": 1},
  {"q": "Utility matrix có dòng và cột là gì?", "options": ["Feature × sample", "User × item", "Item × genre", "User × feature"], "answer": 1},
  {"q": "Cold start là vấn đề của phương pháp nào nhiều nhất?", "options": ["Popularity-based", "Content-based", "Collaborative filtering", "Không phương pháp nào"], "answer": 2},
  {"q": "Content-based filtering trong bài dùng độ đo nào giữa các phim?", "options": ["Khoảng cách Levenshtein", "Cosine similarity trên vector TF-IDF thể loại", "Hệ số Gini", "IoU"], "answer": 1}
]
```
