---
objectives:
  - "Hiểu kiến trúc web cơ bản: client, server, HTTP, frontend/backend"
  - "Xây dựng giao diện ứng dụng AI bằng Streamlit chỉ với Python"
  - "Quản lý trạng thái với st.session_state và tối ưu với cache"
  - "Triển khai ứng dụng lên Streamlit Community Cloud"
---

## Web hoạt động thế nào?

```text
Trình duyệt (client)  --HTTP request-->  Web server (backend: Python, mô hình AI)
                      <--HTTP response--  (HTML / JSON)
```

- **Frontend:** giao diện người dùng (HTML, CSS, JavaScript).
- **Backend:** xử lý logic, gọi mô hình, truy cập CSDL.

Kỹ sư AI thường không muốn viết HTML/JS. **Streamlit** cho phép tạo web app tương tác **hoàn toàn bằng Python** — lý tưởng để demo mô hình.

## Ứng dụng Streamlit đầu tiên

```bash
pip install streamlit
streamlit run app.py
```

```python
# app.py
import streamlit as st

st.title("Ứng dụng AI đầu tiên")
st.write("Xin chào **Machine Learning**!")

name = st.text_input("Tên của bạn")
age = st.slider("Tuổi", 0, 100, 25)
if st.button("Gửi"):
    st.success(f"Chào {name}, {age} tuổi!")
```

**Mô hình thực thi:** mỗi khi người dùng tương tác, Streamlit **chạy lại toàn bộ script từ trên xuống**. Đây là điều quan trọng nhất cần nhớ.

## Các widget thường dùng

| Nhóm | Widget |
|---|---|
| Văn bản | `st.title`, `st.header`, `st.markdown`, `st.write`, `st.code` |
| Nhập liệu | `st.text_input`, `st.number_input`, `st.slider`, `st.selectbox`, `st.checkbox`, `st.file_uploader` |
| Hiển thị | `st.image`, `st.audio`, `st.dataframe`, `st.line_chart`, `st.pyplot`, `st.plotly_chart` |
| Bố cục | `st.sidebar`, `st.columns`, `st.tabs`, `st.expander`, `st.divider` |
| Trạng thái | `st.success`, `st.warning`, `st.error`, `st.spinner`, `st.progress` |

```python
col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Chọn ảnh", type=["jpg", "png"])
with col2:
    if uploaded:
        st.image(uploaded, caption="Ảnh đã tải lên")

with st.sidebar:
    model_name = st.selectbox("Mô hình", ["Naive Bayes", "k-NN"])
```

## session_state và cache

Vì script chạy lại liên tục, biến thường bị reset. Dùng `st.session_state` để lưu trạng thái giữa các lần chạy:

```python
if "messages" not in st.session_state:
    st.session_state.messages = []

prompt = st.chat_input("Nhập tin nhắn")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
```

Tải mô hình rất tốn thời gian → chỉ tải **một lần** bằng cache:

```python
@st.cache_resource          # cho tài nguyên: mô hình, kết nối CSDL
def load_model():
    import joblib
    return joblib.load("model.pkl")

@st.cache_data              # cho dữ liệu: DataFrame, kết quả tính toán
def load_data(path):
    import pandas as pd
    return pd.read_csv(path)

model = load_model()
```

## Ví dụ: app gợi ý từ (Levenshtein)

```python
import streamlit as st

@st.cache_data
def load_vocab(path="vocab.txt"):
    with open(path) as f:
        return sorted(set(line.strip().lower() for line in f if line.strip()))

def levenshtein_distance(s, t):
    D = [[i + j if i * j == 0 else 0 for j in range(len(t) + 1)] for i in range(len(s) + 1)]
    for i in range(1, len(s) + 1):
        for j in range(1, len(t) + 1):
            D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (s[i-1] != t[j-1]))
    return D[-1][-1]

st.title("Word Correction using Levenshtein Distance")
word = st.text_input("Word:")
if st.button("Compute") and word:
    vocab = load_vocab()
    dist = sorted(((levenshtein_distance(word, v), v) for v in vocab))
    st.write("Correct word:", dist[0][1])
    st.dataframe({"word": [v for _, v in dist[:10]], "distance": [d for d, _ in dist[:10]]})
```

## Triển khai (deploy)

1. Đưa code lên GitHub, kèm `requirements.txt` (ví dụ `streamlit`, `numpy`, `scikit-learn`).
2. Vào **share.streamlit.io**, đăng nhập GitHub, chọn repo, nhánh và file `app.py`.
3. Nhận URL công khai để chia sẻ. Mỗi lần `git push`, app tự cập nhật.

Lưu ý: không commit API key — dùng **Secrets** của Streamlit (`st.secrets["OPENAI_API_KEY"]`). Mô hình lớn (LLM) cần GPU → dùng Colab + ngrok, Hugging Face Spaces hoặc server riêng.

## Ứng dụng thực tế

- **Demo mô hình cho khách hàng và quản lý:** biến notebook thành ứng dụng web có giao diện chỉ trong vài chục dòng code.
- **Công cụ nội bộ:** dashboard theo dõi doanh số, công cụ gán nhãn dữ liệu cho đội ngũ.
- **Portfolio cá nhân:** triển khai miễn phí lên Streamlit Community Cloud hoặc Hugging Face Spaces để nhà tuyển dụng dùng thử.
- **Thử nghiệm nhanh (prototype):** kiểm chứng ý tưởng sản phẩm AI trước khi đầu tư xây ứng dụng hoàn chỉnh.

```quiz
[
  {"q": "Khi người dùng bấm một nút, Streamlit sẽ?", "options": ["Chỉ chạy hàm gắn với nút", "Chạy lại toàn bộ script từ đầu", "Tải lại trình duyệt", "Không làm gì"], "answer": 1},
  {"q": "Vì sao dùng @st.cache_resource khi load mô hình?", "options": ["Để mô hình chính xác hơn", "Để chỉ load một lần, tránh load lại mỗi lần script chạy", "Để lưu mô hình lên cloud", "Để chạy trên GPU"], "answer": 1},
  {"q": "Lưu lịch sử chat giữa các lần chạy lại dùng?", "options": ["Biến toàn cục", "st.session_state", "st.cache_data", "File tạm"], "answer": 1},
  {"q": "File liệt kê thư viện cần cài khi deploy?", "options": ["setup.cfg", "requirements.txt", "package.json", "Dockerfile bắt buộc"], "answer": 1}
]
```
