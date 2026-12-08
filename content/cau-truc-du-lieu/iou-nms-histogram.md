---
objectives:
  - "Biểu diễn bounding box và tính IoU (Intersection over Union)"
  - "Cài đặt Non-Maximum Suppression (NMS) để loại bỏ hộp trùng lặp"
  - "Tính histogram của ảnh/dữ liệu và hiểu ứng dụng"
---

## Bounding box trong Object Detection

Mô hình phát hiện đối tượng (YOLO, Faster R-CNN…) trả về nhiều **hộp bao (bounding box)**, mỗi hộp có tọa độ và **độ tin cậy (confidence score)**. Hai cách biểu diễn phổ biến:

- `(x1, y1, x2, y2)` — góc trên-trái và góc dưới-phải.
- `(cx, cy, w, h)` — tâm, chiều rộng, chiều cao.

```python
def xywh_to_xyxy(cx, cy, w, h):
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
```

## IoU — Intersection over Union

IoU đo mức độ chồng lấp giữa hai hộp:

$$
\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} \in [0, 1]
$$

```python
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

print(compute_iou([0, 0, 2, 2], [1, 1, 3, 3]))   # 1/7 ≈ 0.143
```

Ứng dụng của IoU:

- **Đánh giá** dự đoán: hộp được coi là đúng (TP) nếu IoU với ground truth ≥ 0.5 → dùng để tính mAP.
- **Loss** trong huấn luyện (IoU loss, GIoU…).
- **NMS** — bên dưới.

## Non-Maximum Suppression (NMS)

Một đối tượng thường bị phát hiện bởi nhiều hộp gần nhau. NMS giữ lại hộp tốt nhất:

1. Loại các hộp có score < ngưỡng score.
2. Sắp xếp hộp theo score giảm dần.
3. Lấy hộp score cao nhất đưa vào kết quả.
4. Loại mọi hộp còn lại có IoU với hộp vừa chọn > ngưỡng IoU (ví dụ 0.5).
5. Lặp lại bước 3–4 cho tới khi hết hộp.

```python
def nms(boxes, scores, iou_threshold=0.5):
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order
                 if compute_iou(boxes[best], boxes[i]) <= iou_threshold]
    return keep
```

```explainer
nms
```

```demo
iou-nms
```

Ngưỡng IoU **thấp** → loại mạnh tay (có thể xóa nhầm vật thể đứng sát nhau); **cao** → còn sót hộp trùng. Biến thể: Soft-NMS giảm score thay vì xóa hẳn.

## Histogram

Histogram đếm **số lần xuất hiện của mỗi giá trị** (hoặc mỗi khoảng giá trị — bin). Với ảnh xám 8-bit, histogram là list 256 phần tử.

```python
def histogram(image, bins=256):
    hist = [0] * bins
    for row in image:
        for pixel in row:
            hist[pixel] += 1
    return hist

image = [[0, 0, 255],
         [128, 128, 0]]
h = histogram(image)
print(h[0], h[128], h[255])    # 3 2 1
```

Ứng dụng: cân bằng histogram (tăng tương phản ảnh), so sánh ảnh, đặc trưng màu cho bài toán truy vấn ảnh, kiểm tra phân phối dữ liệu (xem bài Thống kê).

## Ứng dụng thực tế

- **Camera giao thông:** phát hiện xe, người đi bộ; NMS loại các khung trùng để đếm chính xác số phương tiện.
- **Đánh giá detector:** IoU ≥ 0.5 quyết định một dự đoán là đúng hay sai, nền tảng của metric mAP (bài Object Detection, M11).
- **Theo dõi đối tượng (tracking):** ghép khung ở khung hình sau với khung hình trước dựa vào IoU.
- **Histogram trong xử lý ảnh:** cân bằng sáng ảnh y tế, ảnh chụp thiếu sáng; so sánh màu để tìm ảnh tương tự.

```quiz
[
  {"q": "IoU của hai hộp trùng khít nhau bằng?", "options": ["0", "0.5", "1", "2"], "answer": 2},
  {"q": "compute_iou([0,0,2,2], [1,1,3,3]) bằng?", "options": ["1/4", "1/7", "1/3", "1/2"], "answer": 1, "explain": "Giao = 1, hợp = 4 + 4 − 1 = 7."},
  {"q": "Trong NMS, hộp nào được chọn đầu tiên?", "options": ["Hộp lớn nhất", "Hộp có score cao nhất", "Hộp ở góc trái", "Ngẫu nhiên"], "answer": 1},
  {"q": "Tăng ngưỡng IoU của NMS từ 0.3 lên 0.8 sẽ…", "options": ["Giữ lại nhiều hộp hơn", "Giữ lại ít hộp hơn", "Không đổi", "Xóa toàn bộ hộp"], "answer": 0},
  {"q": "Histogram của ảnh xám 8-bit có bao nhiêu bin mặc định?", "options": ["8", "128", "255", "256"], "answer": 3}
]
```
