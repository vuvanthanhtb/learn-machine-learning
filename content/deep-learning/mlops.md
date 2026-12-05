---
objectives:
  - "Nắm vòng đời của một dự án Machine Learning từ bài toán đến vận hành"
  - "Quản lý thí nghiệm, dữ liệu và mô hình có thể tái lập"
  - "Đóng gói mô hình thành API (FastAPI), container (Docker) và triển khai"
  - "Giám sát mô hình trong production: data drift, hiệu năng, vòng lặp cải tiến"
---

## Mô hình chỉ là một phần nhỏ

Trong hệ thống ML thực tế, code huấn luyện mô hình chỉ chiếm một phần nhỏ; phần lớn là thu thập dữ liệu, kiểm tra dữ liệu, trích xuất đặc trưng, phục vụ (serving), giám sát, hạ tầng. **MLOps** áp dụng các nguyên tắc DevOps (tự động hóa, kiểm thử, CI/CD) cho Machine Learning.

## Vòng đời dự án ML

```text
1. Xác định bài toán & chỉ số kinh doanh  (tư duy giải quyết vấn đề — M01)
2. Thu thập & gán nhãn dữ liệu            (SQL/NoSQL — M04)
3. EDA & tiền xử lý                      (Pandas, thống kê — M07)
4. Huấn luyện & đánh giá                 (M09, M10)
5. Triển khai                            (Streamlit, API, Docker)
6. Giám sát & thu thập phản hồi  ──────► quay lại bước 2
```

Hãy bắt đầu bằng một **baseline đơn giản** (luật if/else, Naive Bayes, logistic regression) rồi mới phức tạp hóa — baseline cho biết mô hình phức tạp có đáng công hay không.

## Tái lập được (reproducibility)

- **Code:** Git (M04), mỗi thí nghiệm gắn với một commit.
- **Môi trường:** `requirements.txt` cố định phiên bản, môi trường ảo (`venv`, `conda`, `uv`), Docker.
- **Dữ liệu:** phiên bản hóa dữ liệu (DVC, lakeFS) — không commit dữ liệu lớn vào Git.
- **Ngẫu nhiên:** cố định seed (`random`, `numpy`, `torch`).
- **Thí nghiệm:** ghi lại siêu tham số, chỉ số, artifact bằng **MLflow** hoặc **Weights & Biases**.

```python
import mlflow

with mlflow.start_run():
    mlflow.log_params({"model": "logreg", "C": 1.0})
    model.fit(X_train, y_train)
    mlflow.log_metric("f1", f1_score(y_val, model.predict(X_val)))
    mlflow.sklearn.log_model(model, "model")
```

## Đóng gói mô hình thành API

Streamlit phù hợp để demo; hệ thống khác gọi mô hình qua **REST API**:

```python
# serve.py
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("spam_model.pkl")          # load MỘT lần khi khởi động

class Message(BaseModel):
    text: str

@app.post("/predict")
def predict(msg: Message):
    proba = float(model.predict_proba([msg.text])[0, 1])
    return {"label": "spam" if proba > 0.5 else "ham", "spam_probability": proba}

# chạy: uvicorn serve:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "WINNER! Claim your free prize now"}'
```

## Docker

Container đóng gói code + thư viện + runtime — “chạy trên máy tôi” thì cũng chạy trên server.

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
docker build -t spam-api .
docker run -p 8000:8000 spam-api
```

Triển khai lên cloud (Cloud Run, AWS ECS, Kubernetes…), Hugging Face Spaces, hoặc server riêng. **CI/CD** (GitHub Actions) tự động chạy test, build image và deploy mỗi khi merge.

## Giám sát trong production

Mô hình **xuống cấp theo thời gian** dù code không đổi, vì thế giới thay đổi:

- **Data drift:** phân phối đầu vào thay đổi (spammer đổi cách viết, sản phẩm mới, mùa vụ). Phát hiện bằng so sánh thống kê (mean, histogram, KS-test, PSI) giữa dữ liệu train và dữ liệu thực tế — kiến thức thống kê ở M07!
- **Concept drift:** quan hệ giữa $x$ và $y$ thay đổi.
- **Chỉ số hệ thống:** độ trễ (latency), thông lượng, lỗi, chi phí GPU.
- **Chỉ số mô hình:** khi có nhãn thật (trễ), đo lại precision/recall; thu thập phản hồi người dùng.

Khi phát hiện suy giảm: thu thập dữ liệu mới → gán nhãn → huấn luyện lại → đánh giá so với mô hình hiện tại (A/B test, shadow deployment) → triển khai.

## AI có trách nhiệm

- **Công bằng:** kiểm tra hiệu năng trên từng nhóm người dùng.
- **Quyền riêng tư:** ẩn danh dữ liệu cá nhân, tuân thủ quy định.
- **Giải thích được:** feature importance, SHAP cho quyết định quan trọng.
- **An toàn:** với LLM — kiểm soát đầu vào/đầu ra, chống prompt injection, giới hạn quyền của agent.

## Lời kết

Bạn đã đi hết lộ trình: từ biến và vòng lặp Python, cấu trúc dữ liệu, toán cho ML, các dự án Naive Bayes – Vector DB – RAG, đến mạng nơ-ron, Transformer và MLOps. Bước tiếp theo tốt nhất là **tự làm một dự án hoàn chỉnh** — chọn một bài toán bạn quan tâm, đi đủ 6 bước của vòng đời và đưa lên GitHub. Chúc bạn học tốt!

## Ứng dụng thực tế

- **Triển khai mô hình thành dịch vụ:** API dự đoán (FastAPI + Docker) được ứng dụng web, mobile gọi tới.
- **Giám sát drift:** phát hiện khi dữ liệu thực tế thay đổi (mùa vụ, hành vi người dùng mới) khiến mô hình giảm chính xác, rồi kích hoạt huấn luyện lại.
- **Tái lập và kiểm toán:** ngân hàng, y tế cần biết mô hình nào, dữ liệu nào đã tạo ra một quyết định.
- **Tự động hóa:** pipeline CI/CD huấn luyện, kiểm thử và triển khai mô hình mới mà không cần thao tác tay.

```quiz
[
  {"q": "Vì sao nên xây dựng baseline đơn giản trước?", "options": ["Vì mô hình đơn giản luôn tốt hơn", "Để có mốc so sánh xem mô hình phức tạp có đáng công không", "Vì thư viện yêu cầu", "Để tiết kiệm dung lượng"], "answer": 1},
  {"q": "Công cụ nào dùng để theo dõi thí nghiệm ML?", "options": ["MLflow", "Nginx", "Redis", "Postman"], "answer": 0},
  {"q": "Data drift là?", "options": ["Lỗi khi đọc file", "Phân phối dữ liệu đầu vào thay đổi so với lúc huấn luyện", "Mô hình quá lớn", "Dữ liệu bị trùng lặp"], "answer": 1},
  {"q": "Lợi ích chính của Docker?", "options": ["Tăng độ chính xác mô hình", "Đóng gói môi trường để chạy nhất quán ở mọi nơi", "Thay thế Git", "Tự động gán nhãn dữ liệu"], "answer": 1}
]
```
