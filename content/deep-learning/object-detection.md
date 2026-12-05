---
objectives:
  - "Phân biệt Image Classification, Object Detection (một và nhiều đối tượng) và Segmentation"
  - "Hiểu tiến trình Sliding Window → Selective Search → R-CNN → Fast R-CNN → Faster R-CNN"
  - "Nắm bounding box regression, anchor, Region Proposal Network, RoI Pooling"
  - "Đánh giá detector bằng IoU, NMS và mAP; fine-tune Faster R-CNN trên Pascal VOC với torchvision"
---

## Từ phân loại tới phát hiện đối tượng

| Bài toán | Đầu ra |
|---|---|
| Image classification | Một nhãn cho cả ảnh: “mèo” |
| Classification + localization | Một nhãn và **một** bounding box |
| **Object detection** | **Nhiều** bounding box, mỗi box có nhãn và độ tin cậy |
| Segmentation | Nhãn cho **từng pixel** (DeepLab, U-Net) |

Với **một** đối tượng, bài toán khá đơn giản: dùng một CNN với hai “đầu” ra. Đầu phân loại dùng cross-entropy, đầu hồi quy 4 số $(x, y, w, h)$ dùng L2 hoặc Smooth L1. Khi có **nhiều** đối tượng thì không thể làm vậy, vì ta không biết trước ảnh có bao nhiêu đối tượng.

## Các cách tiếp cận ban đầu

**Sliding Window:** trượt cửa sổ ở mọi vị trí, mọi kích thước và mọi tỉ lệ, rồi phân loại từng cửa sổ bằng CNN. Cách này chính xác về ý tưởng nhưng có **hàng chục nghìn** cửa sổ mỗi ảnh, nên chậm không thể chấp nhận.

**Selective Search:** gộp dần các vùng có màu sắc và kết cấu giống nhau để tạo khoảng **2000 region proposal** có khả năng chứa đối tượng, ít hơn rất nhiều so với sliding window.

## Họ R-CNN

| Mô hình | Ý tưởng chính | Tốc độ |
|---|---|---|
| **R-CNN** (2014) | Selective Search → resize từng vùng → chạy CNN **2000 lần** → SVM phân loại + hồi quy box | ~47 giây/ảnh |
| **Fast R-CNN** (2015) | Chạy CNN **một lần** cho cả ảnh → cắt feature của từng vùng bằng **RoI Pooling** | ~2 giây/ảnh, phần lớn thời gian là Selective Search |
| **Faster R-CNN** (2015) | Thay Selective Search bằng **Region Proposal Network** (RPN) học được | ~0.2 giây/ảnh |

### RoI Pooling

Các vùng đề xuất có kích thước khác nhau, nhưng lớp fully connected cần đầu vào cố định. **RoI Pooling** chia mỗi vùng trên feature map thành lưới cố định (ví dụ 7×7) rồi lấy max trong từng ô.

### Bounding box regression

Thay vì dự đoán tọa độ tuyệt đối, mô hình dự đoán **độ lệch** của box thật $g$ so với một box đề xuất (anchor) $p$:

$$
t_x = \frac{g_x - p_x}{p_w}, \quad t_y = \frac{g_y - p_y}{p_h}, \quad t_w = \log\frac{g_w}{p_w}, \quad t_h = \log\frac{g_h}{p_h}
$$

Mô hình học $\hat t$, rồi suy ra box dự đoán $\hat g$. Chuẩn hóa theo kích thước anchor giúp mô hình học được trên cả vật thể lớn lẫn nhỏ.

### Anchors và Region Proposal Network

Tại **mỗi vị trí** trên feature map, ta đặt sẵn $k$ **anchor box** với nhiều kích thước và tỉ lệ khung hình, ví dụ 3 kích thước × 3 tỉ lệ = 9 anchor. RPN là một mạng tích chập nhỏ, dự đoán cho mỗi anchor:

- **Objectness score:** có đối tượng hay không (2 lớp).
- **4 độ lệch** để tinh chỉnh anchor thành proposal.

**Faster R-CNN có 4 loss:** RPN classification, RPN box regression, final classification (nhiều lớp) và final box regression.

## IoU, NMS và mAP

Đây là những công cụ bạn đã tự cài đặt ở **M02 (IoU, NMS & Histogram)**:

- **IoU** $= \frac{\text{diện tích giao}}{\text{diện tích hợp}}$. Một dự đoán được tính là đúng (TP) nếu IoU với box thật ≥ ngưỡng, thường là 0.5.
- **NMS:** mô hình thường sinh nhiều box chồng lên cùng một đối tượng. Giữ box có điểm cao nhất, loại các box có IoU với nó vượt ngưỡng, rồi lặp lại.
- **Average Precision (AP):** sắp xếp các dự đoán của một lớp theo độ tin cậy, vẽ đường **precision–recall**, rồi lấy diện tích dưới đường.
- **mAP** là trung bình AP trên mọi lớp. Pascal VOC dùng mAP@0.5. COCO dùng mAP@[.5:.95], tức trung bình trên 10 ngưỡng IoU, nên khắt khe hơn.

## Thực hành: fine-tune Faster R-CNN trên Pascal VOC

**Dataset:** kế thừa `VOCDetection` và chuyển annotation XML thành dict `{"boxes", "labels"}` theo định dạng torchvision yêu cầu. Pascal VOC có 20 lớp, cộng thêm lớp `background`.

```python
import torch
from torchvision.datasets import VOCDetection

class VOCDataset(VOCDetection):
    def __init__(self, root, year, image_set, download, transform):
        super().__init__(root, year, image_set, download, transform)
        self.categories = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
                           'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike',
                           'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

    def __getitem__(self, item):
        image, data = super().__getitem__(item)
        boxes, labels = [], []
        for obj in data["annotation"]["object"]:
            b = obj["bndbox"]
            boxes.append([int(b["xmin"]), int(b["ymin"]), int(b["xmax"]), int(b["ymax"])])
            labels.append(self.categories.index(obj["name"]))
        return image, {"boxes": torch.FloatTensor(boxes), "labels": torch.LongTensor(labels)}
```

**Model:** mỗi ảnh có số box khác nhau, nên cần `collate_fn` trả về **list** thay vì xếp chồng thành tensor:

```python
from torch.utils.data import DataLoader
from torchvision.models.detection import (fasterrcnn_mobilenet_v3_large_320_fpn,
                                          FasterRCNN_MobileNet_V3_Large_320_FPN_Weights)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def collate_fn(batch):
    images, labels = zip(*batch)
    return list(images), list(labels)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4, collate_fn=collate_fn)

model = fasterrcnn_mobilenet_v3_large_320_fpn(
    weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT, trainable_backbone_layers=0)
in_channels = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_channels, num_classes=21)   # thay đầu ra
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)

for epoch in range(num_epochs):
    model.train()
    for images, targets in train_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)        # train mode: trả về dict 4 loss
        loss = sum(loss_dict.values())
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox")
    with torch.no_grad():
        for images, targets in val_loader:
            preds = model([img.to(device) for img in images])   # eval mode: boxes, labels, scores
            metric.update(preds, [{k: v.to(device) for k, v in t.items()} for t in targets])
    print(metric.compute()["map"])
```

Lưu ý trong `train_fasterrcnn.py`:

- Augmentation chỉ dùng **`ColorJitter`** là an toàn. Các biến đổi hình học như `RandomAffine` làm dịch chuyển vật thể mà **không cập nhật tọa độ box**, nên cần thư viện hỗ trợ box như Albumentations hoặc `torchvision.transforms.v2`.
- Checkpoint được chọn theo **mAP tốt nhất** thay vì accuracy.

## Detector một giai đoạn: YOLO

Faster R-CNN là detector **hai giai đoạn** (đề xuất vùng, rồi phân loại). **YOLO** và **SSD** là detector **một giai đoạn**: dự đoán box và lớp trực tiếp trên lưới chỉ trong một lần chạy, nên đủ nhanh cho video realtime. Thư viện Ultralytics yêu cầu mỗi ảnh có một file `.txt`, mỗi dòng là `class x_center y_center width height` với tọa độ **chuẩn hóa về [0, 1]**. Script `create_dataset_for_yolo_utralytics.py` chuyển annotation JSON của video bóng đá (cầu thủ, quả bóng) sang định dạng này:

```python
x_c, y_c = (x + w / 2) / img_w, (y + h / 2) / img_h
line = f"{cls} {x_c:.6f} {y_c:.6f} {w / img_w:.6f} {h / img_h:.6f}"
```

```bash
yolo detect train data=football.yaml model=yolov8n.pt epochs=100 imgsz=1280
```

## Mở rộng

- **Segmentation:** `train_deeplab.py` dùng **DeepLabV3** để gán nhãn cho từng pixel trên Pascal VOC.
- **GANs:** mô hình sinh ảnh, gồm generator và discriminator đối kháng nhau.

## Ứng dụng thực tế

- **Xe tự lái và hỗ trợ lái:** phát hiện xe, người đi bộ, biển báo, đèn giao thông theo thời gian thực.
- **Giao thông thông minh:** đếm xe, phát hiện vi phạm, nhận diện biển số.
- **Bán lẻ:** đếm khách, theo dõi hàng trên kệ, cửa hàng không thu ngân.
- **Thể thao:** theo dõi cầu thủ và quả bóng để phân tích chiến thuật, như dữ liệu bóng đá trong bài.
- **An ninh và công nghiệp:** phát hiện người vào khu vực cấm, kiểm tra công nhân có đội mũ bảo hộ.

```quiz
[
  {"q": "Điểm cải tiến chính của Fast R-CNN so với R-CNN?", "options": ["Dùng RPN", "Chạy CNN một lần cho cả ảnh và dùng RoI Pooling", "Bỏ Selective Search", "Dùng anchor"], "answer": 1},
  {"q": "Faster R-CNN thay Selective Search bằng?", "options": ["Sliding window", "Region Proposal Network", "K-Means", "NMS"], "answer": 1},
  {"q": "Một anchor có p_w = 100, box thật g_w = 200. Giá trị t_w là?", "options": ["2", "log 2 ≈ 0.693", "0.5", "100"], "answer": 1},
  {"q": "Vì sao DataLoader cho detection cần collate_fn trả về list?", "options": ["Để tăng tốc", "Mỗi ảnh có số bounding box khác nhau nên không xếp chồng thành tensor được", "Vì ảnh là PIL", "Bắt buộc với SGD"], "answer": 1},
  {"q": "NMS dùng để?", "options": ["Tăng số box", "Loại các box trùng lặp chồng lên cùng một đối tượng", "Tính loss", "Chuẩn hóa ảnh"], "answer": 1},
  {"q": "Định dạng nhãn YOLO (Ultralytics) cho mỗi box là?", "options": ["xmin ymin xmax ymax (pixel)", "class x_center y_center w h (chuẩn hóa 0–1)", "class xmin ymin w h (pixel)", "Polygon"], "answer": 1}
]
```
