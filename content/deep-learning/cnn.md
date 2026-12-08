---
objectives:
  - "Hiểu vì sao MLP không phù hợp với ảnh và ý tưởng của phép tích chập"
  - "Tính kích thước đầu ra với kernel, stride, padding; hiểu pooling"
  - "Xây dựng và huấn luyện CNN bằng PyTorch"
  - "Biết các kiến trúc nổi tiếng, transfer learning và các bài toán thị giác máy tính"
---

## Vì sao cần CNN?

Ảnh màu $224 \times 224 \times 3$ có ~150.000 giá trị. MLP với lớp ẩn 1000 nơ-ron cần **150 triệu** trọng số chỉ cho lớp đầu, lại **bỏ qua cấu trúc không gian** (pixel cạnh nhau liên quan nhau).

**Mạng tích chập (CNN)** dựa trên hai ý tưởng:

- **Kết nối cục bộ:** mỗi nơ-ron chỉ nhìn một vùng nhỏ (ví dụ $3\times 3$).
- **Chia sẻ trọng số:** cùng một bộ lọc (kernel) trượt khắp ảnh — phát hiện một đặc trưng (cạnh, góc) ở mọi vị trí.

## Phép tích chập

Kernel $K$ kích thước $k \times k$ trượt trên ảnh $I$; tại mỗi vị trí nhân từng phần tử rồi cộng (giống cửa sổ trượt ở M02, nhưng 2D):

$$
(I * K)[i, j] = \sum_{a=0}^{k-1}\sum_{b=0}^{k-1} I[i + a,\, j + b]\; K[a, b]
$$

```explainer
convolution
```

```demo
convolution
```

Kích thước đầu ra với ảnh $n \times n$, kernel $k$, padding $p$, stride $s$:

$$
n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

Ví dụ: $n = 32, k = 3, p = 1, s = 1 \Rightarrow 32$ (“same padding”); $n = 32, k = 3, p = 0, s = 2 \Rightarrow 15$.

Với ảnh nhiều kênh, mỗi kernel có kích thước $k \times k \times C_{\text{in}}$; một lớp có $C_{\text{out}}$ kernel tạo ra $C_{\text{out}}$ **feature map**. Số tham số: $(k \cdot k \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$.

```python
import numpy as np

def conv2d(img, kernel):
    k = kernel.shape[0]
    h, w = img.shape[0] - k + 1, img.shape[1] - k + 1
    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            out[i, j] = np.sum(img[i:i + k, j:j + k] * kernel)
    return out

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])   # phát hiện cạnh dọc
```

Điểm mấu chốt: trong CNN, **giá trị kernel không do con người chọn mà được học** bằng backpropagation.

## Pooling

**Max pooling** $2\times 2$, stride 2: lấy giá trị lớn nhất mỗi ô $2\times 2$ → giảm một nửa kích thước, tăng tính bất biến với dịch chuyển nhỏ. (Chính là bài toán max trong cửa sổ trượt!)

## CNN trong PyTorch

```python
import torch, torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 16x16 -> 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 8 * 8, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = SimpleCNN()
print(model(torch.randn(4, 3, 32, 32)).shape)   # torch.Size([4, 10]) — CIFAR-10
```

Các lớp đầu học đặc trưng đơn giản (cạnh, màu), các lớp sâu học đặc trưng phức tạp (mắt, bánh xe, khuôn mặt).

## Kiến trúc nổi tiếng & transfer learning

| Năm | Kiến trúc | Ý tưởng chính |
|---|---|---|
| 1998 | LeNet-5 | CNN đầu tiên nhận dạng chữ số |
| 2012 | AlexNet | ReLU, dropout, GPU — khởi đầu kỷ nguyên DL |
| 2014 | VGG | Chồng nhiều kernel $3\times3$ |
| 2015 | ResNet | **Kết nối tắt (residual)** $y = F(x) + x$ cho phép mạng rất sâu |
| 2019 | EfficientNet | Co giãn cân bằng độ sâu/rộng/độ phân giải |
| 2020 | Vision Transformer | Áp dụng Transformer cho các mảnh ảnh |

**Transfer learning:** dùng mô hình đã huấn luyện trên ImageNet, thay lớp cuối và fine-tune trên dữ liệu nhỏ của bạn — cách làm mặc định trong thực tế (embedding khuôn mặt InceptionResnetV1 ở M08 cũng là ý tưởng này).

```python
import torchvision
model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
for p in model.parameters():
    p.requires_grad = False                     # đóng băng backbone
model.fc = nn.Linear(model.fc.in_features, 5)   # 5 lớp mới, chỉ huấn luyện lớp này
```

## Các bài toán thị giác máy tính

- **Phân loại ảnh (classification):** ảnh → nhãn.
- **Phát hiện đối tượng (detection):** ảnh → các hộp + nhãn (YOLO; dùng IoU & NMS — M02).
- **Phân đoạn (segmentation):** nhãn cho từng pixel (U-Net) — bản nâng cấp của background subtraction (M05).
- **Nhận diện khuôn mặt, OCR, ước lượng tư thế, sinh ảnh…**

## Ứng dụng thực tế

- **Y tế:** phát hiện bất thường trên ảnh X-quang, phân loại tổn thương da, phân đoạn khối u.
- **Nông nghiệp:** nhận diện sâu bệnh trên lá cây qua ảnh chụp bằng điện thoại.
- **Sản xuất:** kiểm tra lỗi bề mặt sản phẩm tự động trên dây chuyền.
- **Đời sống:** mở khóa bằng khuôn mặt, tìm kiếm bằng hình ảnh, phân loại ảnh trong thư viện điện thoại.

```quiz
[
  {"q": "Ảnh 32×32, kernel 3×3, padding 0, stride 1. Kích thước đầu ra?", "options": ["32×32", "30×30", "31×31", "16×16"], "answer": 1},
  {"q": "Lớp Conv2d(3, 32, kernel_size=3) có bao nhiêu tham số?", "options": ["288", "864", "896", "1024"], "answer": 2, "explain": "(3·3·3 + 1) · 32 = 896"},
  {"q": "Max pooling 2×2 stride 2 trên feature map 16×16 cho ra?", "options": ["8×8", "14×14", "16×16", "4×4"], "answer": 0},
  {"q": "Ý tưởng chính của ResNet?", "options": ["Kernel lớn 11×11", "Kết nối tắt (residual connection)", "Không dùng ReLU", "Chỉ dùng pooling"], "answer": 1},
  {"q": "Trong CNN, giá trị của các kernel được xác định bởi?", "options": ["Con người thiết kế thủ công", "Học qua backpropagation", "Ngẫu nhiên và cố định", "Sobel mặc định"], "answer": 1}
]
```
