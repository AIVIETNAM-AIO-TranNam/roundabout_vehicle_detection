# Roundabout Vehicle Detection (YOLO11)
Project-based Learning (Cybersoft)

Dự án ứng dụng Deep Learning (YOLO11) để phát hiện và phân loại các phương tiện giao thông từ góc nhìn trên cao (aerial/drone images) tại khu vực vòng xuyến (roundabout).

---

## Pipeline

1. **Thu thập & Tổ chức dữ liệu:**
* Tải dataset từ Kaggle và cấu trúc lại theo định dạng tiêu chuẩn của YOLO.
2. **Khám phá dữ liệu (EDA):**
* Phân tích sự phân bố của các lớp phương tiện (car, cycle, bus, truck, van) và so sánh đặc trưng giữa ảnh hàng không và ảnh chụp ngang.
3. **Chia tách & Cân bằng dữ liệu (Split & Augmentation):**
* Sử dụng thuật toán **Iterative Stratification** để chia tập dữ liệu đảm bảo tỷ lệ các lớp đồng đều.
* Xây dựng pipeline Augmentation với Albumentations (Rotate, Brightness, CoarseDropout để giả lập đổ bóng/che khuất).
4. **Tinh chỉnh siêu tham số (Hyperparameter Tuning):**
* Ứng dụng **Optuna** để tối ưu hóa các tham số huấn luyện mô hình.
5. **Huấn luyện & Đánh giá (Model Training & Evaluation):**
* Huấn luyện mô hình **YOLO11s** trong 2 trường hợp: *Có sử dụng Augmentation* và *Không sử dụng Augmentation*.
* Đánh giá hiệu năng dựa trên các chỉ số mAP@50, mAP@50-95, Precision, Recall và Confusion Matrix.
6. **Chẩn đoán lỗi & Trực quan hóa:**
* Phân tích biểu đồ Confidence Score và vẽ chồng khung hình (Bounding Boxes) giữa thực tế (Ground Truth) và dự đoán (Prediction) để tìm ra điểm hạn chế và hướng cải thiện.

---

## Kết Quả Đánh Giá Hiệu Năng (Test Set)

Qua quá trình thực nghiệm, mô hình **Không dùng Augmentation** (`no_aug`) đạt hiệu quả vượt trội hơn so với mô hình có Augmentation mạnh (`aug`) do đặc thù ảnh chụp trên cao ít biến động góc nhìn:

| Model | mAP@50 | mAP@50-95 | Mean Precision | Mean Recall |
| --- | --- | --- | --- | --- |
| **Augmentation** | 0.730 | 0.554 | 0.757 | 0.673 |
| **No Augmentation** | **0.944** | **0.784** | **0.941** | **0.901** |

---

## Ngôn ngữ & Thư Viện Sử Dụng

* **Python**, **PyTorch**, **Ultralytics YOLO11**
* **OpenCV (`cv2`)**: Xử lý ảnh và trực quan hóa bounding box.
* **Optuna**: Tối ưu hóa siêu tham số tự động.
* **Albumentations**: Xử lý tăng cường dữ liệu hình ảnh.
* **Pandas / Seaborn / Matplotlib**: Thống kê, phân tích dữ liệu và vẽ biểu đồ.

---

## Cấu Trúc Dự Án

```text
📦 Roundabout_Vehicle_Detection
 ┣ 📂 code
 ┣ 📂 data
 ┣ 📂 dataset
 ┣ 📂 model
 ┣ 📂 modules
 ┣ 📂 output
 ┣ 📂 runs/detect
 ┣ 📜 13-03-2026-03-03-58-de-bai-capstone.pdf
 ┣ 📜 Technical_Report.pdf
 ┣ 📜 roundabout.yaml
 ┣ 📜 yolo11s.pt
 ┗ 📜 README.md

```

---

## Hướng Dẫn Cài Đặt & Chạy Dự Án

1. **Cài đặt thư viện phụ thuộc:**
```bash
pip install -q ultralytics optuna import_ipynb albumentations scikit-multilearn

```

2. **Chuẩn bị môi trường:** * Dự án được thiết kế chạy trên **Google Colab** kết hợp với **Google Drive**.


3. **Thực thi mã nguồn:** Chạy lần lượt các phần code trong notebook/script theo các giai đoạn:
* **Phần 1:** Tải dữ liệu, khám phá (EDA), tách tập và chuẩn bị cấu hình YOLO.
* **Phần 2:** Chạy Optuna tuning, huấn luyện mô hình (có/không augmentation) và phân tích lỗi.
* **Phần 3:** Đánh giá trên tập Test (`test_dataset`), xuất file `predictions.json` và so sánh trực quan kết quả cuối cùng.
