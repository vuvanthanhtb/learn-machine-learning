---
objectives:
  - "Hiểu tokenization và word embedding"
  - "Nắm cơ chế Self-Attention, Multi-Head Attention và kiến trúc Transformer"
  - "Phân biệt encoder (BERT), decoder (GPT) và encoder–decoder (T5)"
  - "Hiểu cách LLM được huấn luyện, prompting, fine-tuning (LoRA) và vai trò của RAG"
---

## Biểu diễn văn bản cho mạng nơ-ron

1. **Tokenization:** cắt văn bản thành **token** (từ hoặc mảnh từ — BPE, WordPiece). “unbelievable” → `un`, `believ`, `able`.
2. **Embedding:** mỗi token id ánh xạ sang một vector học được $\mathbf{e} \in \mathbb{R}^d$ (bảng tra `nn.Embedding`). Token có nghĩa gần nhau có vector gần nhau — đo bằng cosine (M05).

Bag-of-Words (M08) mất thứ tự từ và ngữ cảnh: “bank” trong “river bank” và “bank account” giống hệt nhau. Ta cần biểu diễn **phụ thuộc ngữ cảnh**.

## Self-Attention

Mỗi token “nhìn” mọi token khác và quyết định nên chú ý bao nhiêu. Từ embedding $X$ ta tạo ba ma trận bằng phép chiếu tuyến tính:

$$
Q = XW_Q \quad K = XW_K \quad V = XW_V
$$

- **Query** — tôi đang tìm gì? **Key** — tôi chứa gì? **Value** — thông tin tôi đóng góp.

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

$QK^\top$ là ma trận **tích vô hướng** giữa mọi cặp token (độ tương đồng!), softmax biến thành trọng số (M03), rồi lấy trung bình có trọng số của $V$. Chia $\sqrt{d_k}$ để softmax không bão hòa.

```python
import torch, torch.nn.functional as F

def self_attention(X, W_q, W_k, W_v, causal=False):
    Q, K, V = X @ W_q, X @ W_k, X @ W_v
    scores = Q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5
    if causal:   # decoder: token chỉ được nhìn các token trước nó
        T = X.shape[-2]
        scores = scores.masked_fill(torch.triu(torch.ones(T, T), 1).bool(), float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ V, weights

X = torch.randn(5, 16)                        # 5 token, d = 16
W = [torch.randn(16, 16) for _ in range(3)]
out, w = self_attention(X, *W, causal=True)
print(out.shape, w[2])                        # hàng 2 chỉ có 3 trọng số khác 0
```

**Multi-Head Attention:** chạy $h$ attention song song với các phép chiếu khác nhau (mỗi “head” học một kiểu quan hệ: ngữ pháp, đồng tham chiếu…), ghép lại rồi chiếu tiếp.

## Kiến trúc Transformer

Một **block** Transformer:

```text
x ──► LayerNorm ──► Multi-Head Attention ──► (+x) ──► LayerNorm ──► MLP (FFN) ──► (+) ──► ra
          └───────────── residual ─────────────┘          └────── residual ──────┘
```

- **Positional encoding** thêm thông tin vị trí (attention tự thân không biết thứ tự).
- Kết nối tắt (giống ResNet) và LayerNorm giúp xếp chồng hàng chục đến hàng trăm block.
- Xử lý **song song** toàn bộ chuỗi — nhanh hơn nhiều so với RNN tuần tự.

| Loại | Ví dụ | Huấn luyện | Dùng cho |
|---|---|---|---|
| Encoder-only | BERT, PhoBERT, E5 | Đoán từ bị che (masked LM) | Phân loại, embedding, tìm kiếm |
| Decoder-only | GPT, Llama, Vicuna, Claude | Đoán token tiếp theo | Sinh văn bản, chatbot |
| Encoder–decoder | T5, BART | Biến đổi chuỗi → chuỗi | Dịch máy, tóm tắt |

## Mô hình ngôn ngữ lớn (LLM)

LLM decoder-only học $P(x_t \mid x_1, \dots, x_{t-1})$ trên hàng nghìn tỉ token. Sinh văn bản = lặp: dự đoán phân phối token kế tiếp → chọn token (greedy, temperature, top-p) → nối vào → lặp lại.

Quy trình xây dựng một trợ lý:

1. **Pre-training:** dự đoán token tiếp theo trên dữ liệu khổng lồ.
2. **Supervised fine-tuning (SFT):** học từ các cặp (chỉ dẫn, câu trả lời mẫu) — Vicuna là Llama được fine-tune trên hội thoại.
3. **Căn chỉnh theo phản hồi con người** (RLHF, DPO…) để hữu ích, trung thực, an toàn.

## Sử dụng LLM trong thực tế

- **Prompting:** chỉ dẫn rõ ràng, cho ví dụ (few-shot), yêu cầu suy luận từng bước, định dạng đầu ra.
- **RAG:** đưa kiến thức bên ngoài vào ngữ cảnh (M08) — rẻ, cập nhật được, giảm ảo giác.
- **Fine-tuning hiệu quả tham số (PEFT / LoRA):** đóng băng mô hình gốc, chỉ học các ma trận hạng thấp $\Delta W = BA$ với $r \ll d$ — kết hợp lượng tử hóa 4-bit (**QLoRA**) để fine-tune mô hình 7B trên một GPU.
- **Agent & tool use:** LLM gọi công cụ (tìm kiếm, tính toán, CSDL) để hoàn thành nhiệm vụ nhiều bước.

```python
from transformers import pipeline
generator = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")
print(generator("Giải thích self-attention trong 2 câu:", max_new_tokens=80)[0]["generated_text"])
```

## Ứng dụng thực tế

- **Trợ lý ảo và chatbot:** trả lời câu hỏi, soạn thảo văn bản, tóm tắt tài liệu dài.
- **Lập trình:** gợi ý và sinh code, giải thích lỗi, viết test.
- **Dịch máy:** Transformer ban đầu được thiết kế cho bài toán dịch và hiện là nền tảng của các hệ thống dịch hiện đại.
- **Ngoài văn bản:** Vision Transformer cho ảnh, mô hình nhận dạng giọng nói, dự đoán cấu trúc protein.
- **Doanh nghiệp:** kết hợp RAG để hỏi đáp trên dữ liệu riêng, trích xuất thông tin từ hợp đồng, hóa đơn.

```quiz
[
  {"q": "Trong attention, vì sao chia QKᵀ cho √d_k?", "options": ["Để tăng tốc", "Tránh giá trị quá lớn làm softmax bão hòa", "Để tổng bằng 1", "Để giảm số tham số"], "answer": 1},
  {"q": "Mặt nạ causal trong decoder đảm bảo?", "options": ["Token chỉ nhìn các token phía trước", "Token chỉ nhìn chính nó", "Bỏ qua padding", "Tăng độ dài chuỗi"], "answer": 0},
  {"q": "BERT thuộc loại kiến trúc nào?", "options": ["Decoder-only", "Encoder-only", "Encoder–decoder", "CNN"], "answer": 1},
  {"q": "Mục tiêu pre-training của GPT là?", "options": ["Phân loại câu", "Dự đoán token tiếp theo", "Dịch máy", "Đoán từ bị che ở giữa"], "answer": 1},
  {"q": "LoRA fine-tune mô hình bằng cách?", "options": ["Huấn luyện lại toàn bộ trọng số", "Học thêm các ma trận hạng thấp, đóng băng mô hình gốc", "Xóa bớt các lớp", "Chỉ thay đổi tokenizer"], "answer": 1}
]
```
