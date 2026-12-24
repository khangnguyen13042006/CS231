# Phân loại ảnh vệ tinh EuroSAT: k-NN · Random Forest · YOLO26n-cls

Đồ án môn Thị giác máy tính. Nhóm 3 người, mỗi người một hướng, phân loại ảnh vệ tinh
Sentinel-2 (bộ **EuroSAT RGB**, 27.000 ảnh 64×64, 10 lớp sử dụng đất). Cả 3 hướng dùng chung
một file cấu hình, cùng cách chia dữ liệu và cùng cách tính metric để so sánh công bằng.

| Thành viên | Hướng | Notebook |
|---|---|---|
| Trần Nam Khánh | Đặc trưng HSV + HOG → StandardScaler → **k-NN** | [notebooks/1_knn_hsv_hog.ipynb](notebooks/1_knn_hsv_hog.ipynb) |
| Nguyễn Đỗ Hoàng Khang | Đặc trưng HSV + HOG → **Random Forest** | [notebooks/2_random_forest_hsv_hog.ipynb](notebooks/2_random_forest_hsv_hog.ipynb) |
| Nguyễn Duy Thành | CNN **YOLO26n-cls** fine-tune | [notebooks/3_yolo26n_cls.ipynb](notebooks/3_yolo26n_cls.ipynb) |

## Kết quả

Tập test 4.050 ảnh (15%, chia phân tầng, seed `24521625`, `split_hash = e4c565a84a3c`, giống nhau cho cả 3 mô hình).

| Mô hình | Accuracy | Macro-F1 | Top-2 Acc | Thời gian train | Suy luận / ảnh | Kích thước |
|---|---|---|---|---|---|---|
| k-NN (HSV + HOG) | 56.86% | 53.36% | 71.19% | 1399 s (CPU) | 57.70 ms | 28.3 MB |
| Random Forest (HSV + HOG) | 85.33% | 84.42% | 93.88% | 236 s (CPU) | 7.65 ms | 147.4 MB |
| **YOLO26n-cls** | **98.72%** | **98.67%** | **99.93%** | 1800 s (GPU T4, 30 epoch) | 29.79 ms | 3.2 MB |

Chi tiết từng lớp và ma trận nhầm lẫn: [results/](results/) (k-NN và RF); kết quả YOLO nằm trong output của notebook 3.

Thử thêm trên 79 ảnh Sentinel-2 ngoài EuroSAT ([test_images/anh_ngoai_s2](test_images/anh_ngoai_s2), tọa độ trong `toa_do.csv`):

| Accuracy trên 79 ảnh ngoài | k-NN | RF | YOLO |
|---|---|---|---|
| Không chuẩn hóa màu | 17.7% | 49.4% | **72.2%** |
| Chuẩn hóa màu theo nguồn Sentinel-2 cloudless | 49.4% | 55.7% | 68.4% |

## Cấu trúc thư mục

```
├── notebooks/        # 3 notebook train + đánh giá (chạy trên Kaggle), đã lưu sẵn output
├── shared/           # file dùng chung của nhóm
│   ├── eurosat_config.yaml   # cấu hình duy nhất: đường dẫn, seed, tỉ lệ chia, tham số HSV/HOG, tham số từng mô hình
│   ├── eurosat_common.py     # đọc dữ liệu, chia train/val/test tất định, tính metric, ghi kết quả
│   └── pipeline_template.py  # khung chạy chung cho mỗi pipeline
├── results/          # metrics.json, run_info.json, predictions.csv, confusion_matrix.png của k-NN và RF
├── demo/             # web demo Flask: tải ảnh lên, dự đoán bằng 1 hoặc cả 3 mô hình
└── test_images/      # ảnh Sentinel-2 ngoài tập EuroSAT để thử mô hình
```

## Huấn luyện lại (Kaggle)

1. Tạo Kaggle Notebook, **Add Input** 2 dataset:
   - EuroSAT RGB: [apollo2506/eurosat-dataset](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset)
   - Một dataset chứa 3 file trong thư mục `shared/` của repo này.
2. Dán nội dung notebook cần chạy, sửa các dòng đầu cho đúng đường dẫn trên Kaggle:
   `SHARED_DIR` (thư mục chứa `shared/`), `DATA_ROOT_OVERRIDE` (thư mục ảnh EuroSAT).
3. Đặt `SMOKE_TEST = True` để chạy thử vài giây, rồi `False` để chạy toàn bộ.
   k-NN và RF chạy CPU; YOLO cần bật GPU và Internet (để cài `ultralytics` và tải trọng số `yolo26n-cls.pt`).
4. Kết quả được ghi vào `/kaggle/working/outputs/<pipeline>/`: `model.pkl` hoặc `best.pt`, `metrics.json`,
   `predictions.csv`, `confusion_matrix.png`.

## Chạy web demo

Cả 3 mô hình đã train có sẵn trong `demo/models/`, không cần train lại.

```bash
cd demo
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Mở http://127.0.0.1:5000, chọn ảnh, chọn mô hình (hoặc "So sánh cả 3 mô hình"). Ảnh được cắt vuông, thu về 64×64
giống ảnh EuroSAT trước khi đưa vào mô hình. Chi tiết kỹ thuật: [demo/README.md](demo/README.md).
