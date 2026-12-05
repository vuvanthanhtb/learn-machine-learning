---
objectives:
  - "Xây dựng pipeline phân loại văn bản hoàn chỉnh: tiền xử lý → vector hóa → huấn luyện → đánh giá → dự đoán"
  - "Tiền xử lý tiếng Anh với NLTK: lowercase, bỏ dấu câu, tokenize, stop words, stemming"
  - "Biểu diễn văn bản bằng Bag-of-Words và huấn luyện Naive Bayes"
  - "Đánh giá mô hình đúng cách với train/val/test và các chỉ số phân loại"
---

## Bài toán

Bộ dữ liệu SMS gồm 2 cột: **Category** (`ham` – tin bình thường, `spam` – tin rác/quảng cáo/lừa đảo) và **Message** (nội dung). Mục tiêu: dựa vào nội dung, dự đoán tin nhắn là spam hay ham.

| Category | Message |
|---|---|
| ham | Go until jurong point, crazy.. Available only in bugis n great world… |
| ham | Ok lar... Joking wif u oni... |
| spam | Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005… |

```python
import pandas as pd
df = pd.read_csv("2cls_spam_text_cls.csv")
messages = df["Message"].values.tolist()
labels = df["Category"].values.tolist()
print(df["Category"].value_counts())     # dữ liệu mất cân bằng: ham nhiều hơn spam
```

## Bước 1: Tiền xử lý

```python
import string
import nltk
nltk.download("stopwords"); nltk.download("punkt")

stop_words = set(nltk.corpus.stopwords.words("english"))
stemmer = nltk.PorterStemmer()

def preprocess_text(text):
    text = text.lower()                                               # 1. chữ thường
    text = text.translate(str.maketrans("", "", string.punctuation))  # 2. bỏ dấu câu
    tokens = nltk.word_tokenize(text)                                 # 3. tách từ
    tokens = [t for t in tokens if t not in stop_words]               # 4. bỏ stop words
    return [stemmer.stem(t) for t in tokens]                          # 5. stemming

print(preprocess_text("Free entry! Winning prizes NOW"))
# ['free', 'entri', 'win', 'prize']
messages = [preprocess_text(m) for m in messages]
```

**Stemming** cắt từ về gốc (“winning” → “win”) để gộp các biến thể, giảm kích thước từ điển.

## Bước 2: Từ điển và Bag-of-Words

```python
import numpy as np

def create_dictionary(messages):
    dictionary = []
    for tokens in messages:
        for t in tokens:
            if t not in dictionary:
                dictionary.append(t)
    return dictionary

def create_features(tokens, dictionary):
    features = np.zeros(len(dictionary))
    for t in tokens:
        if t in dictionary:
            features[dictionary.index(t)] += 1
    return features

dictionary = create_dictionary(messages)
X = np.array([create_features(m, dictionary) for m in messages])
```

> Tối ưu: dùng `dict` ánh xạ từ → chỉ số thay vì `list.index` ($O(1)$ thay vì $O(V)$), hoặc `CountVectorizer` của scikit-learn.

## Bước 3: Mã hóa nhãn và chia dữ liệu

```python
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

le = LabelEncoder()
y = le.fit_transform(labels)             # ham -> 0, spam -> 1
print(le.classes_)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.125, shuffle=True, random_state=0)
```

- **Train**: huấn luyện · **Validation**: chọn siêu tham số · **Test**: đánh giá cuối cùng, chỉ dùng một lần.
- Với dữ liệu mất cân bằng nên dùng `stratify=y` để giữ tỉ lệ spam/ham trong mỗi tập.

## Bước 4: Huấn luyện và đánh giá

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

model = GaussianNB()               # như trong tài liệu; thử thêm MultinomialNB()
model.fit(X_train, y_train)

y_val_pred = model.predict(X_val)
print("Val accuracy:", accuracy_score(y_val, y_val_pred))
print(classification_report(y_test, model.predict(X_test), target_names=le.classes_))
```

Với spam, **accuracy** dễ gây hiểu lầm (đoán toàn bộ là ham đã đạt ~87%). Hãy xem **precision** (tránh chặn nhầm tin quan trọng) và **recall** (bắt được bao nhiêu spam) của lớp spam.

## Bước 5: Pipeline dự đoán

```python
def predict(text, model, dictionary):
    tokens = preprocess_text(text)
    features = create_features(tokens, dictionary)
    prediction = model.predict(features.reshape(1, -1))[0]
    return le.inverse_transform([prediction])[0]

print(predict("I am actually thinking a way of doing something useful", model, dictionary))  # ham
```

Thử ngay một mô hình Multinomial NB thu nhỏ trên trình duyệt:

```demo
spam-nb
```

## Hướng cải tiến

- Dùng **TF-IDF** thay cho đếm thô; thêm n-gram (“free entry”).
- Thử **MultinomialNB / ComplementNB** — phù hợp dữ liệu đếm hơn GaussianNB.
- Dùng **embedding** từ mô hình ngôn ngữ + k-NN trên vector database (bài tiếp theo).
- Áp dụng cho tiếng Việt: tách từ bằng `underthesea` / `pyvi`, đánh giá cảm xúc bình luận khách hàng.

## Ứng dụng thực tế

- **Lọc tin nhắn rác:** nhà mạng và ứng dụng nhắn tin chặn SMS quảng cáo, lừa đảo.
- **Phân loại email và ticket hỗ trợ:** tự động chuyển yêu cầu tới đúng bộ phận (kỹ thuật, thanh toán, khiếu nại).
- **Kiểm duyệt nội dung:** phát hiện bình luận độc hại, xúc phạm trên mạng xã hội.
- **Phân tích phản hồi khách hàng:** gom hàng nghìn đánh giá thành chủ đề và cảm xúc để cải thiện sản phẩm.

```quiz
[
  {"q": "Stemming biến 'winning' thành?", "options": ["winn", "win", "winning", "won"], "answer": 1},
  {"q": "Vì sao chỉ dùng tập test một lần ở cuối?", "options": ["Để tiết kiệm thời gian", "Để có ước lượng khách quan về hiệu năng trên dữ liệu mới", "Vì test nhỏ nhất", "Do thư viện yêu cầu"], "answer": 1},
  {"q": "Với dữ liệu spam mất cân bằng, chỉ số nào dễ gây hiểu lầm nhất?", "options": ["Recall lớp spam", "Precision lớp spam", "Accuracy", "F1 lớp spam"], "answer": 2},
  {"q": "stratify=y trong train_test_split giúp?", "options": ["Xáo trộn dữ liệu", "Giữ tỉ lệ các lớp giống nhau giữa các tập", "Tăng kích thước train", "Loại bỏ ngoại lai"], "answer": 1},
  {"q": "LabelEncoder biến ['ham', 'spam'] thành?", "options": ["[1, 0]", "[0, 1]", "['0', '1']", "[[1,0],[0,1]]"], "answer": 1}
]
```
