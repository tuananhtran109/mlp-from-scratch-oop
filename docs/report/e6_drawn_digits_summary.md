# Kết quả thực nghiệm E6: Nhận diện bộ ảnh chữ số vẽ tay

- **Mô hình đánh giá:** `models/mnist_mlp`
- **Tổng số ảnh:** 100 (a: 50, b: 50)
- **Ngưỡng tin cậy (Rule R11):** 0.60

## 1. So sánh có và không dịch về tâm khối lượng (Rule R10)

| Chế độ tiền xử lý | Tổng mẫu | Số đúng | Accuracy | Tỷ lệ tự tin (>= ngưỡng) | Accuracy khi tự tin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Có dịch tâm khối lượng (`center_by_mass=True`) | 100 | 87 | 87.00% | 94.00% (94/100) | 90.43% |
| Không dịch tâm khối lượng (`center_by_mass=False`) | 100 | 69 | 69.00% | 92.00% (92/100) | 73.91% |

- **Chênh lệch độ chính xác (Có − Không dịch tâm):** `+18.00%`

## 2. Kết quả theo từng tác giả

| Tác giả | Số ảnh | Đúng (Có dịch tâm) | Accuracy (Có) | Đúng (Không dịch tâm) | Accuracy (Không) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a` | 50 | 42 | 84.00% | 36 | 72.00% |
| `b` | 50 | 45 | 90.00% | 33 | 66.00% |

## 3. Recall theo từng chữ số (0–9)

| Chữ số | Recall (Có dịch tâm) | Recall (Không dịch tâm) |
| ---: | ---: | ---: |
| 0 | 100.00% | 100.00% |
| 1 | 60.00% | 50.00% |
| 2 | 100.00% | 100.00% |
| 3 | 100.00% | 100.00% |
| 4 | 90.00% | 90.00% |
| 5 | 90.00% | 80.00% |
| 6 | 90.00% | 70.00% |
| 7 | 90.00% | 0.00% |
| 8 | 90.00% | 90.00% |
| 9 | 60.00% | 10.00% |

## 4. Các cặp chữ số hay nhầm

### 4.1. Khi có dịch tâm khối lượng

| Nhãn thật | Dự đoán nhầm | Số lần |
| ---: | ---: | ---: |
| 1 | 4 | 3 |
| 9 | 8 | 3 |
| 1 | 7 | 1 |
| 4 | 6 | 1 |
| 5 | 3 | 1 |
| 6 | 5 | 1 |
| 7 | 8 | 1 |
| 8 | 6 | 1 |
| 9 | 3 | 1 |

### 4.2. Khi không dịch tâm khối lượng

| Nhãn thật | Dự đoán nhầm | Số lần |
| ---: | ---: | ---: |
| 7 | 3 | 5 |
| 9 | 3 | 5 |
| 9 | 8 | 4 |
| 1 | 4 | 3 |
| 7 | 2 | 3 |
| 5 | 3 | 2 |
| 6 | 5 | 2 |
| 7 | 8 | 2 |
| 1 | 7 | 1 |
| 1 | 8 | 1 |

## 5. Ma trận nhầm lẫn (Có dịch tâm khối lượng)

```text
 T\P  0  1  2  3  4  5  6  7  8  9
  0  10  0  0  0  0  0  0  0  0  0
  1   0  6  0  0  3  0  0  1  0  0
  2   0  0 10  0  0  0  0  0  0  0
  3   0  0  0 10  0  0  0  0  0  0
  4   0  0  0  0  9  0  1  0  0  0
  5   0  0  0  1  0  9  0  0  0  0
  6   0  0  0  0  0  1  9  0  0  0
  7   0  0  0  0  0  0  0  9  1  0
  8   0  0  0  0  0  0  1  0  9  0
  9   0  0  0  1  0  0  0  0  3  6
```
