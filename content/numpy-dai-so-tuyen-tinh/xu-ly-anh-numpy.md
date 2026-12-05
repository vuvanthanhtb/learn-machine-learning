---
objectives:
  - "Hiểu ảnh số là ma trận/tensor số nguyên 0–255"
  - "Chuyển ảnh màu sang ảnh xám bằng 3 phương pháp Lightness, Average, Luminosity"
  - "Cài đặt Background Subtraction: tính độ chênh lệch, tạo mask nhị phân, thay nền"
---

## Ảnh là ma trận

- **Ảnh xám (grayscale):** ma trận $H \times W$, mỗi phần tử là độ sáng $0$ (đen) → $255$ (trắng), kiểu `uint8`.
- **Ảnh màu:** tensor $H \times W \times 3$ với 3 kênh **R, G, B** (OpenCV đọc theo thứ tự **B, G, R**!).

```python
import cv2
import numpy as np

img = cv2.imread("dog.jpeg")                 # BGR, shape (H, W, 3)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print(img.shape, img.dtype, img.min(), img.max())
crop = img[50:150, 100:300]                   # cắt ảnh = slicing
flipped = img[:, ::-1]                        # lật ngang
brighter = np.clip(img.astype(np.int16) + 50, 0, 255).astype(np.uint8)
```

> Cộng trực tiếp trên `uint8` sẽ bị tràn số (250 + 10 = 4). Hãy đổi sang kiểu lớn hơn rồi `np.clip`.

## Chuyển sang ảnh xám

Ba công thức gộp 3 kênh thành 1 giá trị:

$$
\text{Lightness} = \frac{\max(R,G,B) + \min(R,G,B)}{2}, \qquad
\text{Average} = \frac{R + G + B}{3}
$$

$$
\text{Luminosity} = 0.21R + 0.72G + 0.07B
$$

Luminosity mô phỏng mắt người — nhạy nhất với màu xanh lá, kém nhất với xanh dương.

```python
img = img.astype(np.float32)
R, G, B = img[..., 0], img[..., 1], img[..., 2]

gray_lightness = (np.max(img, axis=2) + np.min(img, axis=2)) / 2
gray_average = np.mean(img, axis=2)
gray_luminosity = 0.21 * R + 0.72 * G + 0.07 * B
print(gray_lightness[0, 0], gray_average[0, 0], gray_luminosity[0, 0])
```

```demo
grayscale
```

## Background Subtraction

Bài toán: có ảnh **nền gốc** (background), ảnh **đối tượng đứng trên nền đó** (object) và ảnh **nền mới**. Ta muốn ghép đối tượng sang nền mới — kỹ thuật dùng trong camera an ninh, phân tích video, nghệ thuật số.

Quy trình 3 bước:

1. **Tính độ chênh lệch** giữa ảnh object và ảnh nền gốc: $D = |O - B|$, chuyển về ảnh xám.
2. **Tạo mask nhị phân:** pixel có $D >$ ngưỡng là **foreground (1)**, ngược lại là **background (0)**.
3. **Thay nền:** tại pixel mask = 1 lấy từ ảnh object, mask = 0 lấy từ nền mới.

```python
bg1 = cv2.resize(cv2.imread("GreenBackground.png"), (678, 381))
ob = cv2.resize(cv2.imread("Object.png"), (678, 381))
bg2 = cv2.resize(cv2.imread("NewBackground.jpg"), (678, 381))

def compute_difference(bg_img, input_img):
    diff = cv2.absdiff(bg_img, input_img)              # |O - B| từng pixel
    return cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

def compute_binary_mask(difference_single_channel, threshold=15):
    _, mask = cv2.threshold(difference_single_channel, threshold, 255,
                            cv2.THRESH_BINARY)
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)      # 3 kênh để dùng với np.where

def replace_background(bg1_image, bg2_image, ob_image):
    diff = compute_difference(bg1_image, ob_image)
    mask = compute_binary_mask(diff)
    return np.where(mask == 255, ob_image, bg2_image)

output = replace_background(bg1, bg2, ob)
```

Toàn bộ thuật toán chỉ gồm **phép trừ ma trận, so sánh ngưỡng và `np.where`** — không cần học máy. Hạn chế: nhạy với thay đổi ánh sáng, bóng đổ, nền chuyển động. Các phương pháp nâng cao: Gaussian Mixture Model (MOG2), mô hình phân đoạn (segmentation) bằng Deep Learning.

## Ứng dụng thực tế

- **Camera an ninh:** background subtraction phát hiện chuyển động, chỉ ghi hình khi có người hoặc vật di chuyển.
- **Phông xanh (chroma key):** thay nền trong video, họp trực tuyến.
- **Tiền xử lý cho OCR và nhận dạng:** chuyển ảnh xám, tăng tương phản trước khi đọc chữ trên hóa đơn, CCCD.
- **Kiểm tra chất lượng sản phẩm:** so sánh ảnh sản phẩm với ảnh mẫu để phát hiện lỗi trên dây chuyền.

```quiz
[
  {"q": "Ảnh màu RGB kích thước 100×200 có shape NumPy là?", "options": ["(200, 100, 3)", "(100, 200, 3)", "(3, 100, 200)", "(100, 200)"], "answer": 1},
  {"q": "Pixel (R,G,B) = (100, 200, 50). Giá trị Average?", "options": ["116.67", "125", "150", "175"], "answer": 0},
  {"q": "Pixel (R,G,B) = (100, 200, 50). Giá trị Lightness?", "options": ["116.67", "125", "150", "200"], "answer": 1, "explain": "(max 200 + min 50) / 2 = 125"},
  {"q": "Kênh màu nào có hệ số lớn nhất trong Luminosity?", "options": ["R", "G", "B", "Bằng nhau"], "answer": 1},
  {"q": "Trong background subtraction, mask = 1 tại pixel nào?", "options": ["Pixel giống nền gốc", "Pixel khác biệt nhiều so với nền gốc (đối tượng)", "Pixel màu xanh lá", "Pixel ở biên ảnh"], "answer": 1}
]
```
