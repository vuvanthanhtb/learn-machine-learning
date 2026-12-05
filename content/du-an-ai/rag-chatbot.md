---
objectives:
  - "Hiểu hạn chế của LLM (ảo giác, kiến thức lỗi thời) và vì sao cần RAG"
  - "Nắm pipeline RAG: load → chunk → embed → lưu vector DB → retrieve → generate"
  - "Cài đặt chatbot hỏi đáp tài liệu PDF với LangChain, Chroma, Vicuna-7B"
  - "Xây dựng giao diện chat bằng Streamlit và các hướng cải tiến"
---

## Vì sao cần RAG?

Mô hình ngôn ngữ lớn (LLM) như GPT, Llama, Vicuna trả lời trôi chảy nhưng:

- **Ảo giác (hallucination):** bịa thông tin nghe rất thuyết phục.
- **Kiến thức đóng băng** tại thời điểm huấn luyện, không biết tài liệu nội bộ của bạn.
- Huấn luyện lại (fine-tune) tốn kém và khó cập nhật.

**RAG (Retrieval-Augmented Generation):** khi có câu hỏi, **truy xuất** các đoạn tài liệu liên quan rồi đưa vào prompt để LLM **sinh** câu trả lời dựa trên ngữ cảnh đó.

```text
             ┌─────────── Indexing (một lần) ───────────┐
PDF ──load──► documents ──chunk──► chunks ──embed──► Vector DB (Chroma)
                                                         │
Câu hỏi ──embed──► vector q ──similarity search top-k────┘
                                   │
                    prompt = context + câu hỏi ──► LLM ──► câu trả lời
```

## Bước 1: Load và chunk tài liệu

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

loader = PyPDFLoader("YOLOv10_Tutorials.pdf")
documents = loader.load()

embeddings = HuggingFaceEmbeddings(model_name="bkai-foundation-models/vietnamese-bi-encoder")

semantic_splitter = SemanticChunker(
    embeddings=embeddings,
    buffer_size=1,                          # gộp 1 câu lân cận khi tính embedding mỗi câu
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95,         # cắt tại 5% khoảng cách ngữ nghĩa lớn nhất giữa các câu
    min_chunk_size=500,
    add_start_index=True,
)
docs = semantic_splitter.split_documents(documents)
print("Number of semantic chunks:", len(docs))
```

**Semantic chunking** cắt văn bản tại nơi ý nghĩa thay đổi đột ngột thay vì cắt cứng theo số ký tự — mỗi chunk mạch lạc hơn, truy xuất chính xác hơn.

## Bước 2: Vector DB và retriever

```python
from langchain_chroma import Chroma

vector_db = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

result = retriever.invoke("What is YOLO?")
print("Number of relevant documents:", len(result))
```

## Bước 3: Khởi tạo LLM (Vicuna-7B, lượng tử hóa 4-bit)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from langchain_huggingface.llms import HuggingFacePipeline

MODEL_NAME = "lmsys/vicuna-7b-v1.5"
nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,   # nhanh & tiết kiệm bộ nhớ hơn float32
)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=nf4_config, low_cpu_mem_usage=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model_pipeline = pipeline(
    "text-generation", model=model, tokenizer=tokenizer,
    max_new_tokens=512,                       # độ dài tối đa của câu trả lời sinh ra
    pad_token_id=tokenizer.eos_token_id, device_map="auto",
)
llm = HuggingFacePipeline(pipeline=model_pipeline)
```

Lượng tử hóa 4-bit giảm bộ nhớ mô hình 7B từ ~28 GB (float32) xuống ~4 GB — chạy được trên GPU T4 miễn phí của Colab.

## Bước 4: RAG chain

```python
from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

prompt = hub.pull("rlm/rag-prompt")   # "Use the following pieces of retrieved context... Question: {question} Context: {context} Answer:"

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

output = rag_chain.invoke("YOLOv10 là gì?")
answer = output.split("Answer:")[1].strip()   # pipeline trả cả prompt; lấy phần sau "Answer:"
print(answer)
```

`RunnablePassthrough()` truyền nguyên câu hỏi của người dùng vào khóa `question` trong khi `retriever | format_docs` tạo `context`.

## Bước 5: Giao diện Streamlit

```python
import streamlit as st, tempfile

@st.cache_resource
def load_llm():
    ...   # code bước 3

st.title("PDF RAG Assistant")
uploaded = st.file_uploader("Upload PDF", type="pdf")
if uploaded and st.button("Xử lý PDF"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getvalue())          # PyPDFLoader cần đường dẫn file trên đĩa
    st.session_state.rag_chain = build_chain(tmp.name)
    st.success("Đã sẵn sàng!")

if "rag_chain" in st.session_state:
    question = st.text_input("Đặt câu hỏi:")
    if question:
        with st.spinner("Đang trả lời..."):
            out = st.session_state.rag_chain.invoke(question)
            st.write(out.split("Answer:")[1].strip())
```

## Đánh giá và cải tiến

- **Chất lượng truy xuất:** chunk size, số lượng k, mô hình embedding đa ngôn ngữ, **hybrid search** (BM25 + vector), **re-ranking** bằng cross-encoder.
- **Chất lượng sinh:** prompt yêu cầu “chỉ trả lời dựa trên ngữ cảnh, không biết thì nói không biết”, trích dẫn nguồn (số trang).
- **Hệ thống:** lưu lịch sử hội thoại, streaming câu trả lời, dùng LLM qua API khi không có GPU.
- **Đánh giá:** tạo bộ câu hỏi–đáp án mẫu; đo faithfulness, answer relevancy (RAGAS).

## Ứng dụng thực tế

- **Trợ lý tài liệu nội bộ:** nhân viên hỏi đáp về quy trình, chính sách công ty dựa trên tài liệu nội bộ.
- **Chăm sóc khách hàng:** chatbot trả lời dựa trên FAQ, hướng dẫn sử dụng sản phẩm và có trích dẫn nguồn.
- **Pháp lý và y tế:** tra cứu văn bản luật, hướng dẫn điều trị; trích dẫn nguồn giúp người dùng tự kiểm chứng.
- **Học tập:** hỏi đáp trên giáo trình, bài giảng, như chính bộ tài liệu của khóa học này.

```quiz
[
  {"q": "RAG giải quyết chủ yếu vấn đề nào của LLM?", "options": ["Tốc độ sinh chậm", "Thiếu kiến thức về tài liệu riêng và ảo giác", "Kích thước mô hình lớn", "Không hỗ trợ tiếng Việt"], "answer": 1},
  {"q": "breakpoint_threshold_amount=95 trong SemanticChunker nghĩa là?", "options": ["Mỗi chunk 95 ký tự", "Cắt tại các điểm có khoảng cách ngữ nghĩa thuộc top 5% lớn nhất", "Giữ 95% số câu", "Độ chính xác 95%"], "answer": 1},
  {"q": "Vì sao dùng bfloat16 thay vì float32?", "options": ["Chính xác hơn", "Tiết kiệm bộ nhớ và tăng tốc tính toán", "Bắt buộc với Vicuna", "Để chạy trên CPU"], "answer": 1},
  {"q": "Vai trò của RunnablePassthrough() trong chain?", "options": ["Gọi LLM", "Truyền nguyên câu hỏi đầu vào sang bước tiếp theo", "Chia nhỏ tài liệu", "Định dạng output"], "answer": 1},
  {"q": "max_new_tokens=512 nghĩa là?", "options": ["Prompt tối đa 512 token", "Câu trả lời sinh ra tối đa 512 token", "Từ điển 512 token", "Batch size 512"], "answer": 1}
]
```
