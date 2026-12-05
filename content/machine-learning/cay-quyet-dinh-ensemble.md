---
objectives:
  - "Hiểu cách cây quyết định chia dữ liệu bằng Entropy/Information Gain và Gini"
  - "Xây dựng cây trên bộ Play Tennis và kiểm soát overfitting (max_depth, pruning)"
  - "Hiểu Bagging & Random Forest, Boosting & Gradient Boosting (XGBoost, LightGBM)"
  - "Biết khi nào chọn mô hình cây cho dữ liệu dạng bảng"
---

## Cây quyết định (Decision Tree)

Cây quyết định hỏi một chuỗi câu hỏi if/else trên đặc trưng (cấu trúc **cây** ở M02!):

```text
            Outlook?
        /      |       \
     Sunny  Overcast   Rain
       |       |         |
  Humidity?   Yes      Wind?
   /    \             /    \
 High  Normal      Strong  Weak
  No    Yes          No     Yes
```

Mỗi nút trong chọn **đặc trưng và ngưỡng chia** làm dữ liệu ở các nút con “thuần khiết” nhất (mỗi nút con chủ yếu một lớp).

## Đo độ hỗn tạp

**Entropy** (lý thuyết thông tin) của nút có tỉ lệ lớp $p_k$:

$$
H = -\sum_k p_k \log_2 p_k
$$

**Gini impurity:**

$$
G = 1 - \sum_k p_k^2
$$

Cả hai bằng 0 khi nút thuần khiết, lớn nhất khi các lớp chia đều. **Information Gain** của một phép chia:

$$
IG = H(\text{cha}) - \sum_{\text{con } j} \frac{n_j}{n} H(\text{con } j)
$$

Thuật toán (ID3/CART) tham lam: tại mỗi nút, chọn phép chia có IG lớn nhất (hoặc Gini giảm nhiều nhất), lặp đệ quy.

### Ví dụ với Play Tennis (10 ngày, 6 Yes / 4 No)

$$
H(\text{gốc}) = -0.6\log_2 0.6 - 0.4\log_2 0.4 \approx 0.971
$$

```python
import numpy as np
from collections import Counter

def entropy(labels):
    counts = np.array(list(Counter(labels).values()))
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))

def information_gain(feature, labels):
    total = entropy(labels)
    for v in set(feature):
        mask = [f == v for f in feature]
        sub = [l for l, m in zip(labels, mask) if m]
        total -= len(sub) / len(labels) * entropy(sub)
    return total

outlook = ["Sunny","Sunny","Overcast","Rain","Rain","Rain","Overcast","Overcast","Sunny","Rain"]
play    = ["No","No","Yes","Yes","Yes","No","Yes","No","Yes","Yes"]
print(round(entropy(play), 3), round(information_gain(outlook, play), 3))
```

## Overfitting và cách kiểm soát

Cây sâu không giới hạn sẽ tạo một lá cho mỗi mẫu → học thuộc dữ liệu. Các tham số kiểm soát: `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha` (cost-complexity pruning).

```python
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
tree = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0).fit(X, y)
print(export_text(tree, feature_names=load_iris().feature_names))
```

**Ưu điểm:** dễ giải thích, không cần chuẩn hóa, xử lý cả biến hạng mục và số, nắm bắt quan hệ phi tuyến. **Nhược điểm:** không ổn định (dữ liệu đổi chút, cây đổi nhiều), dễ overfit.

## Ensemble: nhiều cây tốt hơn một cây

### Bagging và Random Forest

**Bagging** (Bootstrap Aggregating): huấn luyện nhiều cây trên các mẫu **bootstrap** (lấy mẫu có hoàn lại), rồi bỏ phiếu (phân loại) hoặc lấy trung bình (hồi quy) → giảm **variance**.

**Random Forest** thêm ngẫu nhiên: mỗi lần chia chỉ xét một tập con ngẫu nhiên các đặc trưng ($\sqrt{d}$) → các cây ít tương quan hơn, kết hợp hiệu quả hơn.

### Boosting

Huấn luyện các mô hình yếu **tuần tự**, mỗi mô hình sau tập trung sửa lỗi của các mô hình trước → giảm **bias**.

- **AdaBoost:** tăng trọng số các mẫu bị phân loại sai.
- **Gradient Boosting:** mỗi cây mới học **phần dư (residual)** — chính là gradient âm của hàm mất mát:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta\, h_m(\mathbf{x}), \qquad h_m \approx -\frac{\partial L}{\partial F_{m-1}}
$$

Các thư viện **XGBoost, LightGBM, CatBoost** là lựa chọn hàng đầu cho **dữ liệu dạng bảng** (thường thắng cả Deep Learning trên Kaggle).

```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
for model in (DecisionTreeClassifier(random_state=0),
              RandomForestClassifier(n_estimators=300, random_state=0),
              GradientBoostingClassifier(random_state=0)):
    print(type(model).__name__, cross_val_score(model, X, y, cv=5).mean().round(3))

rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(X, y)
print(rf.feature_importances_.argsort()[::-1][:5])     # 5 đặc trưng quan trọng nhất
```

## Ứng dụng thực tế

- **Tài chính:** chấm điểm tín dụng, phát hiện gian lận thẻ; XGBoost và LightGBM là lựa chọn hàng đầu cho dữ liệu dạng bảng.
- **Bán lẻ:** dự báo nhu cầu và doanh số theo cửa hàng, theo sản phẩm.
- **Y tế:** cây quyết định cho ra luật dễ hiểu, hỗ trợ bác sĩ phân loại mức độ ưu tiên bệnh nhân.
- **Xếp hạng tìm kiếm và đề xuất:** gradient boosting được dùng nhiều trong các hệ thống xếp hạng (learning to rank).

```quiz
[
  {"q": "Entropy của nút có 50% Yes, 50% No (log cơ số 2)?", "options": ["0", "0.5", "1", "2"], "answer": 2},
  {"q": "Gini của nút thuần khiết (100% một lớp)?", "options": ["0", "0.5", "1", "Không xác định"], "answer": 0},
  {"q": "Random Forest giảm chủ yếu thành phần lỗi nào?", "options": ["Bias", "Variance", "Noise", "Không giảm gì"], "answer": 1},
  {"q": "Trong Gradient Boosting, mỗi cây mới học?", "options": ["Dữ liệu gốc độc lập", "Phần dư/gradient âm của các mô hình trước", "Các đặc trưng ngẫu nhiên", "Nhãn đảo ngược"], "answer": 1},
  {"q": "Tham số nào giúp hạn chế overfitting của cây quyết định?", "options": ["max_depth", "random_state", "n_jobs", "verbose"], "answer": 0}
]
```
