---
objectives:
  - "Hiểu Batch Normalization (internal covariate shift, chế độ train vs inference) và Dropout"
  - "Thiết kế CNN theo mẫu Conv → BN → ReLU → Pool và tính receptive field"
  - "Chọn hàm kích hoạt và cách khởi tạo trọng số phù hợp (Xavier, He)"
  - "Áp dụng Transfer Learning (feature extractor vs fine-tune) và Data Augmentation"
---

## Vì sao mạng fully connected không hợp với ảnh?

Mạng `SimpleNeuralNetwork` trong `models.py` duỗi ảnh 3×32×32 thành một vector 3072 chiều rồi đưa qua các lớp `Linear`. Cách này gặp hai vấn đề:

- **Variations:** cùng một con mèo nhưng khác **vị trí**, **hướng** hay **kích thước** trong ảnh sẽ cho ra những vector hoàn toàn khác nhau.
- **Scalable:** với ảnh 224×224×3, riêng lớp đầu có 1000 neuron đã cần khoảng **150 triệu** tham số, tốn rất nhiều **bộ nhớ** và **tính toán**.

Lớp tích chập (bài CNN) giải quyết cả hai nhờ **local connectivity** (mỗi neuron chỉ nhìn một vùng nhỏ) và **parameter sharing** (cùng một kernel trượt khắp ảnh).

## Batch Normalization

**Internal covariate shift:** phân phối đầu vào của mỗi lớp liên tục thay đổi khi các lớp trước nó cập nhật trọng số, khiến việc huấn luyện chậm và kém ổn định. **BatchNorm** chuẩn hóa đầu ra của mỗi kênh theo thống kê của mini-batch:

$$
\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat x + \beta
$$

$\gamma, \beta$ là tham số **học được**, nên mạng vẫn có thể “bỏ chuẩn hóa” nếu điều đó có lợi.

| Train phase | Inference phase |
|---|---|
| Dùng $\mu_B, \sigma_B$ của **batch hiện tại** | Dùng **running mean/var** (trung bình trượt) đã tích lũy lúc train |
| Cập nhật running statistics | Kết quả không phụ thuộc vào batch, kể cả khi batch chỉ có 1 ảnh |

Đây là lý do **bắt buộc** gọi `model.eval()` trước khi dự đoán. Lợi ích của BatchNorm: dùng được learning rate lớn hơn, ít nhạy với cách khởi tạo, giảm vanishing/exploding gradients và có thêm một chút hiệu ứng regularization.

## Dropout

Trong lúc train, mỗi neuron bị “tắt” với xác suất $p$. Nhờ vậy mạng không thể phụ thuộc vào một vài neuron cụ thể, giống như huấn luyện một ensemble gồm nhiều mạng con. Khi `eval()`, dropout bị tắt hoàn toàn. `SimpleCNN` dùng `nn.Dropout(p=0.5)` trước mỗi lớp `Linear`.

## Mẫu thiết kế CNN phổ biến

1. Một vài block **Conv → (BatchNorm) → ReLU**.
2. **Max-pooling.**
3. Lặp lại bước 1 và 2 cho tới khi feature map đủ nhỏ.
4. **Flatten** (làm phẳng) feature map.
5. Một hoặc vài lớp **fully connected**.

`SimpleCNN` trong `models.py` theo đúng mẫu này với 5 block:

```python
def make_block(self, in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding="same"),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding="same"),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(),
        nn.MaxPool2d(kernel_size=2),
    )
# kênh: 3 → 8 → 16 → 32 → 64 → 128
# kích thước: 224 → 112 → 56 → 28 → 14 → 7   ⇒ flatten: 128 × 7 × 7 = 6272
```

> Mẹo: in `x.shape` sau phần tích chập (như dòng `print(x.shape)` trong `forward`) để biết `in_features` của lớp `Linear` đầu tiên. Đổi `--image-size` thì con số 6272 cũng phải đổi theo.

### Receptive field

**Receptive field** là vùng ảnh gốc ảnh hưởng tới một neuron. Lớp càng sâu thì neuron “nhìn” càng rộng. Có thể tăng receptive field bằng cách: thêm lớp Conv (mạng sâu hơn), thêm pooling hoặc stride > 1 (sub-sampling), dùng **dilated (atrous) convolution**, hoặc depth-wise convolution.

**Nhiều kernel nhỏ tốt hơn một kernel lớn:**

| | 2 lớp Conv 3×3 | 1 lớp Conv 5×5 |
|---|---|---|
| Receptive field của lớp cuối | 5×5 | 5×5 |
| Số tham số (mỗi cặp kênh) | 2 × 3 × 3 = **18** | 5 × 5 = **25** |
| Số lớp phi tuyến | **2** | 1 |

Đó là ý tưởng của **VGGNet**: cùng receptive field nhưng ít tham số hơn và có nhiều lớp phi tuyến hơn.

### Thiết kế kiến trúc thế nào?

**Rule 1: Don't be a hero.** Hãy dùng kiến trúc đã chứng minh hiệu quả trên ImageNet: LeNet (1998) → AlexNet (2012) → VGG (2014) → ResNet (2015)… (xem bảng ở bài CNN).

**Rule 2:** chỉ khi Rule 1 không phù hợp mới tự thiết kế. Khi đó cần tự trả lời các câu hỏi:

- Bao nhiêu lớp? Mỗi lớp Conv có bao nhiêu kênh, kernel size bao nhiêu?
- Dùng activation nào?
- Pooling kích thước bao nhiêu?
- Flatten ở đâu?
- Bao nhiêu lớp fully connected?
- Có dùng BatchNorm, Dropout không?

**Universal Approximation Theorem** nói rằng một mạng chỉ cần một lớp ẩn đủ rộng là có thể xấp xỉ mọi hàm liên tục. Nhưng mạng **sâu** học hiệu quả hơn nhiều so với mạng chỉ rộng. Vấn đề là mạng rất sâu khó huấn luyện vì vanishing gradient. **ResNet** giải quyết bằng kết nối tắt $y = F(x) + x$: gradient đi thẳng qua phép cộng mà không bị nhân nhỏ dần.

## Hàm kích hoạt và vanishing gradient

| Activation | Đạo hàm | Ghi chú |
|---|---|---|
| Sigmoid | $\le 0.25$ | Gây vanishing gradient, không nên dùng ở lớp ẩn |
| ReLU | 0 hoặc 1 | Nhanh, không bão hòa ở miền dương; dễ gặp “dying ReLU” |
| Leaky ReLU | $\alpha$ hoặc 1 | Giữ một gradient nhỏ ở miền âm (`SimpleCNN` dùng hàm này) |
| ELU, SELU, GELU | Mượt | Các biến thể khác của ReLU |
| SWISH | $x \cdot \sigma(x)$ | Mượt, không đơn điệu; hay dùng trong EfficientNet |

## Khởi tạo trọng số

Khởi tạo tốt giúp mô hình **tái lập được** (reproducible), **hội tụ nhanh hơn** và **tránh vanishing/exploding gradients**.

| Cách khởi tạo | Đặc điểm |
|---|---|
| Zero / Constant | Mọi neuron học giống hệt nhau (**fail to break symmetry**), nên luôn cho kết quả tồi |
| Random (Normal / Uniform) | Phá được tính đối xứng, nhưng phương sai không phù hợp có thể gây vanishing/exploding |
| **Xavier / Glorot** | $\operatorname{Var}(W) = \frac{2}{n_{in} + n_{out}}$, dùng với **sigmoid / tanh** |
| **He / Kaiming** | $\operatorname{Var}(W) = \frac{2}{n_{in}}$, dùng với **ReLU** và các biến thể |

Mỗi cách đều có hai phiên bản: normal và uniform.

```python
def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
model.apply(init_weights)
```

## Transfer Learning

Thay vì huấn luyện từ đầu, ta dùng lại một mô hình đã học trên ImageNet (hơn 1 triệu ảnh).

- **Dùng CNN làm feature extractor cố định:** đóng băng toàn bộ backbone, chỉ thay và huấn luyện lớp cuối.
- **Fine-tune CNN:** huấn luyện tiếp một phần hoặc toàn bộ mạng với learning rate nhỏ.

| | Dữ liệu mới **giống** ImageNet | Dữ liệu mới **khác** ImageNet |
|---|---|---|
| **Ít dữ liệu** | Feature extractor + classifier tuyến tính | Lấy feature từ các lớp sớm hơn + classifier |
| **Nhiều dữ liệu** | Fine-tune vài lớp cuối | Fine-tune nhiều lớp hoặc toàn bộ mạng |

```python
import torchvision
model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)      # 10 lớp động vật
for name, p in model.named_parameters():
    p.requires_grad = name.startswith(("layer4", "fc"))   # fine-tune block cuối + fc
```

## Data Augmentation

Tạo thêm biến thể của ảnh **chỉ cho tập train** để mô hình bền vững hơn với các thay đổi trong thực tế:

- **Position manipulation** (geometric transformations): xoay, dịch, co giãn, shear, lật, cắt.
- **Color manipulation** (color distortion): độ sáng, độ tương phản, độ bão hòa, sắc độ.

```python
from torchvision.transforms import Compose, RandomAffine, ColorJitter, Resize, ToTensor
train_transform = Compose([
    RandomAffine(degrees=(-5, 5), translate=(0.05, 0.05), scale=(0.85, 1.15), shear=5),
    Resize((224, 224)),
    ColorJitter(brightness=0.5, contrast=0.5, saturation=0.25, hue=0.05),
    ToTensor(),
])
test_transform = Compose([Resize((224, 224)), ToTensor()])   # tập test KHÔNG augment
```

> Augmentation phải giữ nguyên ý nghĩa của nhãn. Lật ngang ảnh mèo vẫn là mèo, nhưng lật chữ số “6” có thể thành “9”. Lưu ý thêm: trong `ColorJitter`, `hue` phải nằm trong khoảng $[0, 0.5]$.

## Ứng dụng thực tế

- **Ít dữ liệu:** transfer learning cho phép xây bộ phân loại tốt với vài trăm ảnh mỗi lớp, ví dụ phân loại bệnh cây trồng, linh kiện lỗi.
- **Ảnh y tế:** fine-tune mô hình huấn luyện trên ImageNet cho X-quang, CT khi dữ liệu có nhãn đắt đỏ.
- **Thiết bị di động:** kiến trúc nhẹ như MobileNet, EfficientNet chạy trực tiếp trên điện thoại, camera.
- **Data augmentation** giúp mô hình bền vững với thay đổi ánh sáng, góc chụp trong thực tế.

```quiz
[
  {"q": "Khi inference, BatchNorm dùng thống kê nào?", "options": ["Mean/var của batch hiện tại", "Running mean/var tích lũy lúc train", "Luôn mean 0, var 1", "Không chuẩn hóa"], "answer": 1},
  {"q": "SimpleCNN với ảnh 224×224 qua 5 lần MaxPool 2×2 và 128 kênh cuối, số feature sau flatten là?", "options": ["128", "6272", "25088", "3136"], "answer": 1, "explain": "224 / 2⁵ = 7 → 128 × 7 × 7 = 6272"},
  {"q": "Hai lớp Conv 3×3 so với một lớp Conv 5×5 có cùng?", "options": ["Số tham số", "Receptive field", "Số lớp phi tuyến", "Tốc độ"], "answer": 1},
  {"q": "Khởi tạo He/Kaiming phù hợp với activation nào?", "options": ["Sigmoid", "Tanh", "ReLU và các biến thể", "Softmax"], "answer": 2},
  {"q": "Khởi tạo mọi trọng số bằng 0 gây ra vấn đề gì?", "options": ["Exploding gradients", "Các neuron học giống hệt nhau (không phá được đối xứng)", "Overfitting", "Không có vấn đề"], "answer": 1},
  {"q": "Có ít dữ liệu và dữ liệu giống ImageNet, nên chọn chiến lược nào?", "options": ["Huấn luyện từ đầu", "Dùng CNN làm feature extractor cố định", "Fine-tune toàn bộ mạng với LR lớn", "Bỏ pretrained weights"], "answer": 1}
]
```
