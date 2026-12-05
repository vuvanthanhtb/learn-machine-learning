---
objectives:
  - "Thực hiện 5 bước tiền xử lý văn bản: lowercase, bỏ dấu câu, tách từ, bỏ stopword, stemming/lemmatization"
  - "Biểu diễn văn bản bằng Bag of Words (CountVectorizer) và hiểu giới hạn mất thứ tự từ"
  - "Dùng N-grams và TF-IDF để có đặc trưng tốt hơn"
  - "Xây dựng bộ phân loại tin tuyển dụng kết hợp TF-IDF, One-hot, chọn đặc trưng χ² và Random Forest"
---

## Máy tính không đọc được chữ

Mô hình ML chỉ hiểu số, nên văn bản phải được biến thành vector. Ở M08 bạn đã đếm từ cho Naive Bayes; bài này hệ thống hóa cách làm đó và nâng cấp nó.

## Tiền xử lý văn bản

| Bước | Việc làm | Ví dụ |
|---|---|---|
| 1. Lower text | Đưa về chữ thường | “Go” và “go” phải là một |
| 2. Remove punctuations | Bỏ dấu câu | `. , ! ; ? ( ) % @` |
| 3. Tokenization | Tách văn bản thành từ/câu | “I love AI” → [I, love, AI] |
| 4. Remove stopwords | Bỏ từ quá phổ biến, ít ý nghĩa | you, is, the, a, an |
| 5.1 Stemming | Cắt đuôi theo luật (nhanh, thô) | learning → learn, machine → machin |
| 5.2 Lemmatization | Đưa về dạng từ điển (chậm, chính xác) | sending, sent → send; better → good |

```python
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

stop = set(stopwords.words("english"))
stem, lemma = PorterStemmer(), WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = [t for t in text.split() if t not in stop]
    return [lemma.lemmatize(t) for t in tokens]
```

> Cẩn thận với stopword: danh sách mặc định có “not”. Trong phân tích cảm xúc, bỏ “not” sẽ biến “not good” thành “good”.

## Bag of Words

Có hai bước: (1) **xây dựng vocabulary** gồm mọi từ xuất hiện, (2) **gán điểm**, tức đếm số lần mỗi từ xuất hiện trong từng văn bản.

| Document | good | job | not | ignore | take |
|---|---|---|---|---|---|
| This is a good job. I will not ignore it | 1 | 1 | 1 | 1 | 0 |
| This is not a good job. I will ignore it | 1 | 1 | 1 | 1 | 0 |
| This is a good job. I will take it | 1 | 1 | 0 | 0 | 1 |

Hai câu đầu có nghĩa **trái ngược** nhau nhưng lại có **cùng một vector**, vì BoW bỏ qua thứ tự từ.

## N-grams

Thay vì chỉ đếm từng từ đơn (unigram), ta đếm thêm cụm 2 từ (bigram) hoặc 3 từ (trigram). Khi đó “not ignore” và “not good” trở thành hai đặc trưng khác nhau, nên hai câu trên được phân biệt. Cái giá phải trả là số chiều tăng rất nhanh.

```python
from sklearn.feature_extraction.text import CountVectorizer
docs = ["This is a good job. I will not ignore it",
        "This is not a good job. I will ignore it",
        "This is a good job. I will take it"]
vec = CountVectorizer(ngram_range=(1, 2))
X = vec.fit_transform(docs)          # ma trận thưa (sparse)
print(vec.get_feature_names_out())
```

## TF-IDF

Không phải từ nào cũng quan trọng như nhau. Một từ xuất hiện ở *mọi* văn bản (như “job”) không giúp phân biệt chúng.

| **Term Frequency (TF)** | **Inverse Document Frequency (IDF)** |
|---|---|
| Tần số xuất hiện của từ $t$ trong văn bản $d$ | Mức độ phổ biến hay hiếm của $t$ trong toàn bộ $N$ văn bản |
| $\text{tf}(t, d) = \text{count}(t, d)$ | $\text{idf}(t) = \ln\dfrac{1 + N}{1 + \text{df}(t)} + 1$ (công thức của scikit-learn) |

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \times \text{idf}(t)
$$

Sau đó mỗi vector được chuẩn hóa L2. Từ hiếm và đặc trưng cho văn bản sẽ được điểm cao, từ phổ biến bị giảm trọng số.

```demo
tfidf
```

## Dự án: phân loại cấp bậc công việc

Bộ `final_project.ods` gồm các tin tuyển dụng (`title`, `location`, `description`, `function`, `industry`), với nhãn là `career_level` (manager, specialist, director…). Mỗi cột cần một cách xử lý riêng, nên ta dùng `ColumnTransformer`:

```python
import re
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def filter_location(location):                # "Berlin, BE" → "BE" (mã bang)
    result = re.findall(r",\s[A-Z]{2}$", location)
    return result[0][2:] if result else location

data = pd.read_excel("final_project.ods", engine="odf", dtype=str).dropna(axis=0)
data["location"] = data["location"].apply(filter_location)
target = "career_level"
x, y = data.drop(target, axis=1), data[target]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100, stratify=y)

preprocessor = ColumnTransformer(transformers=[
    ("title_ft", TfidfVectorizer(stop_words="english", ngram_range=(1, 1)), "title"),
    ("location_ft", OneHotEncoder(handle_unknown="ignore"), ["location"]),
    ("des_ft", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=0.01, max_df=0.95), "description"),
    ("function_ft", OneHotEncoder(handle_unknown="ignore"), ["function"]),
    ("industry_ft", TfidfVectorizer(stop_words="english", ngram_range=(1, 1)), "industry"),
])
cls = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("feature_selector", SelectPercentile(chi2, percentile=5)),
    ("model", RandomForestClassifier()),
])
params = {"model__criterion": ["gini", "entropy", "log_loss"],
          "feature_selector__percentile": [1, 5, 10]}
grid_search = GridSearchCV(cls, param_grid=params, cv=4, scoring="recall_weighted", verbose=2)
grid_search.fit(x_train, y_train)
print(classification_report(y_test, grid_search.predict(x_test)))
```

Kết quả ghi lại trong script cho thấy giảm chiều giúp mô hình **tốt hơn** chứ không chỉ nhanh hơn:

| Cấu hình | Số feature | Accuracy | Weighted F1 |
|---|---|---|---|
| Không dùng `min_df` / `max_df` | ~850 000 | 0.70 | 0.65 |
| Có `min_df=0.01`, `max_df=0.95` | ~8 000 | 0.74 | 0.69 |
| Thêm chọn đặc trưng χ² | ~800 | 0.76 | 0.72 |

Macro F1 vẫn chỉ khoảng 0.31, vì dữ liệu **mất cân bằng nặng** (rất ít tin cấp director). Script thử thêm `SMOTEN` từ `imblearn` để over-sample các lớp hiếm (bài Tiền xử lý dữ liệu).

- `min_df=0.01`: bỏ các từ xuất hiện ở dưới 1% văn bản (lỗi chính tả, tên riêng).
- `max_df=0.95`: bỏ các từ xuất hiện ở trên 95% văn bản (gần như stopword).
- `handle_unknown="ignore"`: không báo lỗi khi tập test có giá trị mới chưa thấy lúc train.

## Từ TF-IDF đến word embedding

Vector TF-IDF **thưa** và không biết rằng “king” gần nghĩa với “queen”. **Word2vec** học một vector dày (100–300 chiều) cho mỗi từ sao cho các từ hay xuất hiện trong cùng ngữ cảnh nằm gần nhau. Nhờ đó có phép toán nổi tiếng `king − man + woman ≈ queen`. Đây là bước đệm dẫn tới embedding của Transformer (bài Transformer & LLM) và Vector Database (M08).

```python
from gensim.models import Word2Vec
sentences = [preprocess(doc) for doc in corpus]
w2v = Word2Vec(sentences, vector_size=100, window=5, min_count=2)
w2v.wv.most_similar("python")
```

## Ứng dụng thực tế

- **Công cụ tìm kiếm:** TF-IDF và biến thể BM25 xếp hạng tài liệu theo truy vấn trong Elasticsearch, Lucene.
- **Tuyển dụng:** phân loại cấp bậc công việc, ghép CV với mô tả công việc.
- **Trích xuất từ khóa:** tìm từ đặc trưng nhất của mỗi tài liệu để gắn thẻ, tóm tắt.
- **Baseline mạnh cho phân loại văn bản:** TF-IDF + Logistic Regression thường đủ tốt, nhanh và rẻ hơn nhiều so với mô hình ngôn ngữ lớn.

```quiz
[
  {"q": "Stemming khác Lemmatization ở điểm nào?", "options": ["Stemming cắt đuôi theo luật, Lemmatization đưa về dạng từ điển", "Stemming chính xác hơn", "Lemmatization nhanh hơn", "Không khác nhau"], "answer": 0},
  {"q": "Hai câu “good job, not ignore” và “not good job, ignore” có cùng vector BoW vì?", "options": ["Đã bỏ stopword", "BoW bỏ qua thứ tự từ", "TF-IDF chuẩn hóa", "Có lỗi tokenization"], "answer": 1},
  {"q": "Từ xuất hiện trong mọi văn bản có IDF như thế nào?", "options": ["Lớn nhất", "Nhỏ nhất", "Bằng 0 tuyệt đối", "Không xác định"], "answer": 1},
  {"q": "ngram_range=(1, 2) nghĩa là?", "options": ["Chỉ dùng bigram", "Dùng cả unigram và bigram", "Lấy 1 đến 2 văn bản", "Tối đa 2 từ mỗi văn bản"], "answer": 1},
  {"q": "Trong dự án phân loại tin tuyển dụng, giảm feature từ ~850k xuống ~800 thì accuracy?", "options": ["Giảm mạnh", "Tăng từ 0.70 lên 0.76", "Không đổi", "Về 0"], "answer": 1},
  {"q": "max_df = 0.95 trong TfidfVectorizer dùng để?", "options": ["Bỏ các từ xuất hiện ở trên 95% văn bản", "Giữ 95% feature", "Bỏ 5% văn bản dài nhất", "Chuẩn hóa về 0.95"], "answer": 0}
]
```
