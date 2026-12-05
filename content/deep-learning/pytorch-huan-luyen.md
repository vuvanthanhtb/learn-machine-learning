---
objectives:
  - "Thao tác thành thạo tensor: tạo, tính tổng theo trục, reshape, unsqueeze, nội suy, ghép"
  - "Tự viết Dataset (CIFAR-10, Animals) và dùng DataLoader, transforms"
  - "Viết vòng lặp huấn luyện – đánh giá đầy đủ theo 7 bước"
  - "Ghi log bằng TensorBoard, lưu và tiếp tục huấn luyện từ checkpoint, nhận tham số bằng argparse"
---

## Tensor: NumPy chạy được trên GPU

Tensor trong PyTorch tương đương mảng trong NumPy, nhưng có thêm hai khả năng: chạy trên **GPU** và tự động **tính gradient**. Lời giải bài tập `deeplearning_ex3.py`:

```python
import torch
import torch.nn.functional as F

a = torch.zeros(20, 30, 40)                 # tensor 3D toàn số 0
b = torch.arange(10, 101, 2)                 # số chẵn từ 10 đến 100

x = torch.rand(4, 6)
x.sum(), x.sum(dim=0), x.sum(dim=1)          # tổng; theo cột (6,); theo hàng (4,)

u = torch.tensor([0.1, 0.3, 2.3, 0.45]); v = torch.tensor([0.13, 0.23, 2.33, 0.45])
F.cosine_similarity(u, v, dim=0)             # ≈ 0.9995

x = torch.arange(12).reshape(6, 2)
x.flatten().reshape(3, 4)                    # 6x2 → 12 → 3x4

x = torch.rand(3, 1080, 1920).unsqueeze(0)   # 1x3x1080x1920
y = torch.rand(3, 720, 1280).unsqueeze(0)    # 1x3x720x1280
y = F.interpolate(y, size=(1080, 1920), mode="bilinear")
z = torch.cat([x, y], dim=0)                 # 2x3x1080x1920
```

Ảnh trong PyTorch có dạng **C × H × W** (kênh trước). Một batch ảnh có dạng **N × C × H × W**. Ảnh xám có 1 kênh, ảnh màu có 3 kênh RGB với giá trị từ 0 đến 255. `ToTensor()` chuyển ảnh PIL kiểu H × W × C (0–255) thành tensor C × H × W (0–1).

## Bảy bước huấn luyện một mạng nơ-ron

| Bước | Việc làm |
|---|---|
| 1. Setup a dataset | Xây dựng dataset từ tập ảnh |
| 2. Define a model | Định nghĩa mô hình (`nn.Module` — M03) |
| 3. Define a loss function | Chọn hoặc tự xây dựng hàm loss |
| 4. Define an optimizer | Chọn optimizer |
| 5. Train | Huấn luyện với training data |
| 6. Validate | Đánh giá với validation data trong quá trình huấn luyện |
| 7. Test | Đánh giá mô hình cuối cùng với test data |

## Bước 1: Dataset và DataLoader

Có ba cách lấy dữ liệu:

- **Built-in datasets:** `torchvision.datasets.CIFAR10`, `MNIST`…
- **`ImageFolder`:** khi ảnh được xếp sẵn mỗi lớp một thư mục.
- **Tự viết lớp con của `Dataset`:** bắt buộc cài đặt `__len__` và `__getitem__`.

Với CIFAR-10 (60 000 ảnh 32×32, 10 lớp), mỗi file batch là một dict được `pickle`. Mỗi ảnh là một vector 3072 số, xếp theo thứ tự R, G, B:

```python
import os, pickle
import numpy as np
from torch.utils.data import Dataset, DataLoader

class CIFARDataset(Dataset):
    def __init__(self, root="data", train=True):
        data_path = os.path.join(root, "cifar-10-batches-py")
        files = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
        self.images, self.labels = [], []
        for f in files:
            with open(os.path.join(data_path, f), "rb") as fo:
                d = pickle.load(fo, encoding="bytes")
                self.images.extend(d[b"data"])
                self.labels.extend(d[b"labels"])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].reshape((3, 32, 32)).astype(np.float32)
        return image / 255., self.labels[idx]

train_loader = DataLoader(CIFARDataset(train=True), batch_size=64, shuffle=True,
                          num_workers=4, drop_last=True)
for images, labels in train_loader:
    print(images.shape, labels.shape)   # torch.Size([64, 3, 32, 32]) torch.Size([64])
    break
```

Với ảnh nằm trong các thư mục (bộ **Animals** gồm 10 lớp: butterfly, cat, chicken, cow, dog…), ta lưu **đường dẫn** trong `__init__` và chỉ đọc ảnh trong `__getitem__`. Cách này tránh nạp toàn bộ ảnh vào RAM:

```python
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

class AnimalDataset(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.categories = ["butterfly", "cat", "chicken", "cow", "dog",
                           "elephant", "horse", "sheep", "spider", "squirrel"]
        split = os.path.join(root, "animals", "train" if train else "test")
        self.image_paths, self.labels = [], []
        for i, c in enumerate(self.categories):
            for item in os.listdir(os.path.join(split, c)):
                self.image_paths.append(os.path.join(split, c, item))
                self.labels.append(i)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[index]

transform = Compose([Resize((224, 224)), ToTensor()])
```

## Bước 2–7: vòng lặp huấn luyện hoàn chỉnh

Rút gọn từ `train_cnn.py`:

```python
import torch, torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score
from tqdm.autonotebook import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN(num_classes=10).to(device)                       # bước 2
criterion = nn.CrossEntropyLoss()                                    # bước 3
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)   # bước 4
writer = SummaryWriter("tensorboard")
best_acc, start_epoch = 0, 0

for epoch in range(start_epoch, num_epochs):
    model.train()                                                    # bước 5: train
    progress_bar = tqdm(train_loader, colour="green")
    for it, (images, labels) in enumerate(progress_bar):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)                     # forward
        loss = criterion(outputs, labels)
        optimizer.zero_grad()                       # xóa gradient cũ
        loss.backward()                             # backward
        optimizer.step()                            # cập nhật tham số
        progress_bar.set_description(f"Epoch {epoch+1}/{num_epochs}. Loss {loss:.3f}")
        writer.add_scalar("Train/Loss", loss, epoch * len(train_loader) + it)

    model.eval()                                                     # bước 6: validate
    all_preds, all_labels = [], []
    with torch.no_grad():                           # không lưu đồ thị tính toán → tiết kiệm bộ nhớ
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist()); all_labels.extend(labels.tolist())
    acc = accuracy_score(all_labels, all_preds)
    writer.add_scalar("Val/Accuracy", acc, epoch)

    checkpoint = {"epoch": epoch + 1, "best_acc": best_acc,
                  "model": model.state_dict(), "optimizer": optimizer.state_dict()}
    torch.save(checkpoint, "trained_models/last_cnn.pt")
    if acc > best_acc:
        best_acc = acc
        torch.save(checkpoint, "trained_models/best_cnn.pt")
```

Vài điểm cần nhớ:

- `model.train()` và `model.eval()` bật/tắt **Dropout** và đổi chế độ **BatchNorm** (bài tiếp theo). Quên gọi `eval()` khi đánh giá là lỗi rất phổ biến.
- `optimizer.zero_grad()`: PyTorch **cộng dồn** gradient qua các lần gọi `backward()`, nên phải xóa gradient sau mỗi bước.
- Lưu **hai** checkpoint: `last` để tiếp tục khi bị ngắt, `best` để triển khai.
- Checkpoint gồm cả `optimizer.state_dict()`, vì trạng thái momentum hay Adam cũng cần được khôi phục.

### Tiếp tục huấn luyện và tham số dòng lệnh

```python
from argparse import ArgumentParser
parser = ArgumentParser(description="CNN training")
parser.add_argument("--epochs", "-e", type=int, default=100)
parser.add_argument("--batch-size", "-b", type=int, default=8)
parser.add_argument("--image-size", "-i", type=int, default=224)
parser.add_argument("--checkpoint", "-c", type=str, default=None)
args = parser.parse_args()

if args.checkpoint:
    ckpt = torch.load(args.checkpoint)
    model.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["optimizer"])
    start_epoch, best_acc = ckpt["epoch"], ckpt["best_acc"]
```

```bash
python train_cnn.py -e 50 -b 32 -c trained_models/last_cnn.pt
tensorboard --logdir tensorboard          # mở http://localhost:6006 xem loss/accuracy
```

### Confusion matrix trên TensorBoard

`train_cnn.py` có hàm `plot_confusion_matrix(writer, cm, class_names, epoch)`. Hàm này vẽ ma trận nhầm lẫn bằng matplotlib rồi gọi `writer.add_figure(...)`, giúp theo dõi qua từng epoch những lớp nào hay bị nhầm với nhau (ví dụ cat và dog trong CIFAR-10).

## Kiểm thử: dự đoán một ảnh

```python
import cv2
model.load_state_dict(torch.load("trained_models/best_cnn.pt")["model"]); model.eval()
image = cv2.cvtColor(cv2.imread("test.jpg"), cv2.COLOR_BGR2RGB)   # OpenCV đọc ra BGR!
image = cv2.resize(image, (224, 224)).transpose(2, 0, 1) / 255.0   # HWC → CHW
image = torch.from_numpy(image).float().unsqueeze(0).to(device)    # thêm chiều batch
with torch.no_grad():
    probs = torch.softmax(model(image), dim=1)[0]
print(categories[probs.argmax()], probs.max().item())
```

## Ứng dụng thực tế

- **Nghiên cứu và sản phẩm:** phần lớn mô hình được công bố trên Hugging Face là mô hình PyTorch.
- **Dữ liệu riêng của doanh nghiệp:** viết `Dataset` cho ảnh sản phẩm, hồ sơ y tế, văn bản nội bộ rồi dùng cùng một vòng lặp huấn luyện.
- **Huấn luyện trên GPU và nhiều GPU:** cùng code chạy trên laptop, server hoặc cụm cloud chỉ bằng cách đổi `device`.
- **Theo dõi và lưu checkpoint:** TensorBoard và checkpoint tốt nhất giúp tiếp tục huấn luyện, so sánh thí nghiệm và triển khai.

## Bài tập

1. Hoàn thành `AnimalDataset` mà **không** dùng `ImageFolder` (bài `deeplearning_ex4.py`).
2. Viết Dataset cho bộ video bóng đá: `__len__` trả về tổng số frame, `__getitem__` trả về frame và các bounding box cầu thủ (`category_id` tương ứng) từ file annotation `.json` kiểu COCO.
3. Huấn luyện `SimpleNeuralNetwork` (MLP) và `SimpleCNN` trên CIFAR-10, rồi so sánh accuracy trên TensorBoard.

```quiz
[
  {"q": "Một batch 64 ảnh RGB 32×32 trong PyTorch có shape?", "options": ["64×32×32×3", "64×3×32×32", "3×64×32×32", "32×32×3×64"], "answer": 1},
  {"q": "Hai phương thức bắt buộc khi kế thừa torch.utils.data.Dataset?", "options": ["fit và predict", "__len__ và __getitem__", "forward và backward", "train và eval"], "answer": 1},
  {"q": "Vì sao phải gọi optimizer.zero_grad() mỗi iteration?", "options": ["Để đặt lại learning rate", "Vì PyTorch cộng dồn gradient qua các lần backward", "Để giải phóng GPU", "Để lưu checkpoint"], "answer": 1},
  {"q": "Tác dụng của torch.no_grad() khi đánh giá?", "options": ["Tăng accuracy", "Không xây đồ thị tính gradient, tiết kiệm bộ nhớ và thời gian", "Bật dropout", "Xáo trộn dữ liệu"], "answer": 1},
  {"q": "Vì sao checkpoint nên lưu cả optimizer.state_dict()?", "options": ["Để file nhỏ hơn", "Để khôi phục trạng thái momentum/Adam khi train tiếp", "Bắt buộc với torch.save", "Để TensorBoard đọc được"], "answer": 1},
  {"q": "torch.rand(3, 720, 1280).unsqueeze(0) có shape?", "options": ["3×720×1280×1", "1×3×720×1280", "3×1×720×1280", "720×1280×3"], "answer": 1}
]
```
