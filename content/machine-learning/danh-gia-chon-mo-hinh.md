---
objectives:
  - "Tính Accuracy, Precision, Recall, F1 từ một ví dụ chó/mèo cụ thể; hiểu ROC – AUC"
  - "Đánh giá mô hình hồi quy bằng MAE, MSE, R²"
  - "Giải thích bias, variance, underfitting, overfitting và sự đánh đổi giữa chúng"
  - "Chọn mô hình theo dữ liệu và theo yêu cầu nghiệp vụ; tinh chỉnh siêu tham số bằng GridSearchCV / RandomizedSearchCV"
  - "Áp dụng regularization L1 (Lasso), L2 (Ridge) để chống overfitting"
---

## Classification metrics: ví dụ chó và mèo

Mô hình dự đoán 7 ảnh, với **lớp + là dog** (lớp ta quan tâm) và lớp − là cat:

| Ảnh | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| **Dự đoán** | dog | cat | dog | dog | cat | cat | dog |
| **Nhãn thật** | dog | dog | cat | dog | cat | dog | dog |
| Kết quả | TP | FN | FP | TP | TN | FN | TP |

→ TP = 3, FP = 1, FN = 2, TN = 1, tổng 7.

| Metric | Công thức | Ý nghĩa | Giá trị |
|---|---|---|---|
| Accuracy | $\frac{TP + TN}{All}$ | Độ chính xác tổng quát | $4/7 \approx 0.571$ |
| Precision | $\frac{TP}{TP + FP}$ | Trong các ảnh *đoán là* dog, bao nhiêu đúng | $3/4 = 0.75$ |
| Recall | $\frac{TP}{TP + FN}$ | Trong các ảnh *thật sự là* dog, bắt được bao nhiêu | $3/5 = 0.6$ |
| F1 | $\frac{2 \cdot Pre \cdot Re}{Pre + Re}$ | Trung bình điều hòa của Precision và Recall | $\frac{2(0.75)(0.6)}{1.35} \approx 0.667$ |

```python
from sklearn.metrics import classification_report, confusion_matrix
y_true = ["dog", "dog", "cat", "dog", "cat", "dog", "dog"]
y_pred = ["dog", "cat", "dog", "dog", "cat", "cat", "dog"]
print(confusion_matrix(y_true, y_pred, labels=["dog", "cat"]))   # [[3 2] [1 1]]
print(classification_report(y_true, y_pred))
```

Với bài toán nhiều lớp, `classification_report` còn in thêm **macro avg** (trung bình đều các lớp) và **weighted avg** (trung bình có trọng số theo số mẫu mỗi lớp).

### ROC và AUC

Đổi ngưỡng quyết định từ 1 về 0, rồi vẽ **True Positive Rate** $= \frac{TP}{TP + FN}$ (chính là recall) theo **False Positive Rate** $= \frac{FP}{FP + TN}$. **AUC** là diện tích dưới đường ROC: 0.5 tương đương đoán ngẫu nhiên, 1.0 là hoàn hảo. Chỉ số này không phụ thuộc vào ngưỡng được chọn.

## Regression metrics

$$
\text{MAE} = \frac{1}{n}\sum|y_i - \hat y_i|, \quad
\text{MSE} = \frac{1}{n}\sum(y_i - \hat y_i)^2, \quad
R^2 = 1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2}
$$

$R^2 = 1$ là khớp hoàn hảo; $R^2 = 0$ nghĩa là không hơn việc luôn đoán bằng $\bar y$. Ví dụ, script dự báo CO₂ đạt MAE ≈ 0.36, MSE ≈ 0.22 và $R^2 \approx 0.991$ (xem bài Dự báo chuỗi thời gian).

## Error = Bias² + Variance + Noise

| | **Bias** | **Variance** |
|---|---|---|
| Định nghĩa | Sai lệch giữa dự đoán và nhãn thật | Mức độ dự đoán thay đổi khi dữ liệu huấn luyện thay đổi |
| Cho biết | Khả năng dự đoán chính xác | Khả năng **tổng quát hóa** |
| Khi cao | Mô hình **quá đơn giản**, **underfitting**: sai nhiều cả train lẫn test | Mô hình **quá phức tạp**, **overfitting**: train tốt, test tệ |

Không thể giảm cả hai về 0 cùng lúc. Đó là **bias–variance tradeoff**. Kéo thanh “Bậc đa thức” trong demo để thấy rõ: bậc 1–2 underfit, bậc 3–7 vừa đủ, từ bậc 8 trở lên overfit; sau đó tăng λ để Ridge kéo mô hình bậc cao trở lại.

```demo
bias-variance
```

## Regularization

Thêm vào hàm mất mát một số hạng phạt độ lớn của trọng số:

$$
\text{Ridge (L2): } \; L = \text{MSE} + \lambda \sum_j w_j^2 \qquad
\text{Lasso (L1): } \; L = \text{MSE} + \lambda \sum_j |w_j|
$$

- **L2** co mọi trọng số về gần 0 một cách đều đặn, giúp ổn định khi có đa cộng tuyến.
- **L1** đẩy nhiều trọng số về **đúng 0**, nên đồng thời **chọn đặc trưng** (bài Giảm chiều).
- **ElasticNet** kết hợp cả hai.
- Trong mạng nơ-ron, các kỹ thuật tương đương là weight decay, dropout và early stopping.

```python
from sklearn.linear_model import Ridge, Lasso
Ridge(alpha=1.0); Lasso(alpha=0.1)     # trong sklearn, λ được gọi là alpha
# Với LogisticRegression / SVC: C = 1/λ  → C nhỏ = regularization mạnh
```

## Chọn mô hình dựa trên dữ liệu

| Low bias + high variance | High bias + low variance | Nhiều dữ liệu và nhiều đặc trưng |
|---|---|---|
| Decision Tree, Random Forest, KNN, Kernel SVM | Linear/Logistic Regression, Linear SVM | Giảm chiều (PCA) |
| Phù hợp khi **nhiều dữ liệu, ít đặc trưng** | Phù hợp khi **ít dữ liệu, nhiều đặc trưng** | Dùng mạng nơ-ron |

## Chọn mô hình dựa trên nghiệp vụ

- **Metric nào quan trọng?** Accuracy, precision, recall hay F1? Ví dụ chẩn đoán bệnh ưu tiên recall.
- **Ưu tiên điều gì?**
  - **Tốc độ:** ứng dụng xe tự lái phải chạy realtime.
  - **Bộ nhớ:** mô hình trên thiết bị nhúng phải nhỏ.
  - **Độ chính xác:** trong y tế đây là yếu tố quan trọng nhất.
- **Có cần giải thích kết quả không?** Ngân hàng phải giải thích lý do từ chối khoản vay. Khi đó Linear/Logistic và Decision Tree dễ diễn giải hơn nhiều so với mạng nơ-ron hay Kernel SVM.

## Mẹo chọn và tinh chỉnh mô hình

1. **Bắt đầu với mô hình đơn giản nhất.** Nếu nó đủ tốt thì không cần thử mô hình khác.
2. **Thử nhiều mô hình rồi chọn ra vài ứng viên tốt nhất.** `LazyPredict` huấn luyện hàng chục mô hình chỉ với một dòng lệnh:

   ```python
   from lazypredict.Supervised import LazyClassifier
   clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
   models, predictions = clf.fit(x_train, x_test, y_train, y_test)
   print(models.head(10))      # bảng xếp hạng theo Accuracy, F1, thời gian chạy
   ```

3. **Tinh chỉnh siêu tham số** cho từng ứng viên:
   - **GridSearchCV:** thử *mọi* tổ hợp, phù hợp khi số tổ hợp nhỏ.
   - **RandomizedSearchCV:** lấy mẫu ngẫu nhiên `n_iter` tổ hợp, phù hợp khi không gian tìm kiếm lớn.

   ```python
   from sklearn.ensemble import RandomForestClassifier
   from sklearn.model_selection import GridSearchCV
   params = {
       "n_estimators": [100, 200, 300],
       "criterion": ["gini", "entropy", "log_loss"],
   }
   grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=100),
                              param_grid=params, cv=4, scoring="recall", verbose=2)
   grid_search.fit(x_train, y_train)
   print(grid_search.best_params_, grid_search.best_score_)
   print(classification_report(y_test, grid_search.predict(x_test)))
   ```

   `cv=4` nghĩa là **4-fold cross-validation**: mỗi tổ hợp được huấn luyện 4 lần trên 4 cách chia khác nhau. Ở ví dụ trên, 9 tổ hợp × 4 fold = 36 lần huấn luyện.
4. **So sánh các mô hình tốt nhất** (mỗi mô hình với bộ siêu tham số tốt nhất của nó) trên **cùng** tập validation, rồi chọn mô hình cuối cùng. Tập test chỉ dùng một lần ở bước cuối.

## Ứng dụng thực tế

- **Chọn metric theo chi phí sai lầm:** ngân hàng ưu tiên Precision khi chặn giao dịch (tránh làm phiền khách), bệnh viện ưu tiên Recall khi sàng lọc bệnh.
- **Dữ liệu mất cân bằng:** gian lận chỉ chiếm phần rất nhỏ giao dịch, nên accuracy gần như vô nghĩa; cần F1, PR-AUC hoặc ROC-AUC.
- **Tinh chỉnh trước khi triển khai:** GridSearchCV / RandomizedSearchCV kết hợp cross-validation chọn mô hình ổn định nhất.
- **Regularization:** Lasso tự động chọn ra số ít đặc trưng quan trọng, mô hình gọn hơn và dễ giải thích hơn.

```quiz
[
  {"q": "TP = 3, FP = 1, FN = 2, TN = 1. Recall bằng?", "options": ["0.75", "0.6", "0.571", "0.667"], "answer": 1, "explain": "Recall = 3 / (3 + 2) = 0.6"},
  {"q": "Cùng ví dụ trên, F1-score xấp xỉ?", "options": ["0.571", "0.6", "0.667", "0.75"], "answer": 2},
  {"q": "Train error thấp nhưng test error cao là dấu hiệu?", "options": ["High bias", "High variance (overfitting)", "Underfitting", "Data leakage chắc chắn"], "answer": 1},
  {"q": "Regularization nào có thể đưa trọng số về đúng 0 và chọn đặc trưng?", "options": ["Ridge (L2)", "Lasso (L1)", "Dropout", "Batch Norm"], "answer": 1},
  {"q": "Có 5 × 4 × 3 = 60 tổ hợp siêu tham số và cv = 5. GridSearchCV huấn luyện bao nhiêu lần?", "options": ["60", "65", "300", "12"], "answer": 2},
  {"q": "Không gian siêu tham số rất lớn, nên dùng?", "options": ["GridSearchCV", "RandomizedSearchCV", "Thử tay từng giá trị", "Chỉ dùng mặc định"], "answer": 1}
]
```
