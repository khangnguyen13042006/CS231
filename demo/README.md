# Web demo phân loại ảnh EuroSAT (k-NN · Random Forest · YOLO26n-cls)

Trang web chạy trên máy cá nhân: chọn ảnh từ máy, chọn 1 trong 3 mô hình để dự đoán
(% từng lớp + lớp được chọn), và so sánh dự đoán của cả 3 mô hình trên cùng một ảnh.

## Cấu trúc

```
demo/
├── app.py                 # server Flask + tiền xử lý + trích đặc trưng HSV/HOG
├── templates/index.html   # giao diện
├── requirements.txt
└── models/                # 3 mô hình đã train trên Kaggle (có sẵn trong repo)
    ├── knn_hsv_hog.pkl    # 28 MB
    ├── rf_hsv_hog.pkl.gz  # 147 MB khi giải nén; nén gzip vì GitHub giới hạn 100 MB/file, app.py tự đọc
    └── yolo_best.pt       # 3 MB
```

Thiếu file nào thì mô hình đó hiện "Chưa có" trên web, 2 mô hình còn lại vẫn chạy bình thường.
Muốn dùng mô hình mới train lại: tải `model.pkl` / `best.pt` từ tab **Output** của notebook Kaggle
và thay vào `models/` (hoặc trỏ bằng biến môi trường `KNN_MODEL`, `RF_MODEL`, `YOLO_MODEL`).

## Bước 1: Cài thư viện

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` ghim `scikit-learn==1.6.1`: file `.pkl` nên được mở bằng đúng phiên bản sklearn
đã kiểm chứng, bản khác có thể báo lỗi hoặc cảnh báo khi nạp.

## Bước 2: Chạy

```bash
python app.py
```

Mở trình duyệt tại http://127.0.0.1:5000

## Ghi chú kỹ thuật

- Ảnh tải lên được xử lý giống cell dự đoán ảnh ngoài trong notebook RF: cắt vuông ở giữa (có thể tắt),
  thu nhỏ về 64×64 bằng `INTER_AREA`, nén JPEG như ảnh EuroSAT. Cả 3 mô hình nhận cùng ảnh 64×64 này.
- k-NN và RF dùng đúng đặc trưng như lúc train: HSV histogram 48 chiều + HOG 324 chiều = 372 chiều.
  Nếu có `eurosat_config.yaml` cạnh `app.py`, thông số được đọc từ đó; nếu không thì dùng giá trị mặc định
  (64×64, 16 bins/kênh, HOG 9 hướng, 16×16 px/cell, 2×2 cell/block, L2-Hys).
- YOLO chạy trên CPU với `imgsz=224` (giống lúc train).
- Ảnh đã đúng 64×64 (ảnh EuroSAT gốc) được giữ nguyên pixel. Đã kiểm chứng trên 60 ảnh test/mô hình:
  xác suất RF và k-NN trên web khớp 100% với `predictions.csv` của Kaggle (sai lệch 0.0000).
- Ô **Chuẩn hóa màu** đưa màu ảnh về giống EuroSAT (mean/std BGR của đủ 27.000 ảnh EuroSAT =
  (103.98, 96.97, 87.82) / (29.47, 34.91, 51.68)). Có 3 kiểu:
  - **Không**: mặc định, dùng cho ảnh EuroSAT.
  - **Sentinel-2 cloudless**: một phép biến đổi cố định cho mọi ảnh từ s2maps.eu (mean/std của nguồn này
    tính trên 79 ảnh `anh_ngoai_s2`, không dùng nhãn). Nguồn này tối hơn và ít ám xanh hơn EuroSAT
    (kênh B trung bình 50 so với 104) vì đã hiệu chỉnh khí quyển.
  - **Theo từng ảnh**: giống hàm `chuan_hoa_mau` trong notebook RF. Mọi ảnh bị ép về cùng một màu trung
    bình nên mất thông tin màu; chỉ thử với ảnh Google Maps / ảnh chụp màn hình.

  | Accuracy trên 79 ảnh anh_ngoai_s2 | k-NN | RF | YOLO |
  |---|---|---|---|
  | Không chuẩn hóa | 17.7% | 49.4% | **72.2%** |
  | Sentinel-2 cloudless | **49.4%** | **55.7%** | 68.4% |
  | Theo từng ảnh | 21.5% | 30.4% | 43.0% |

  Mean/std của nguồn s2cloudless được tính trên chính 79 ảnh này nên con số hàng thứ 2 hơi lạc quan.
- **k-NN hay đoán Residential**: không phải lỗi web, mô hình tự có. Trên tập test Kaggle nó đoán 1364/4050
  ảnh là Residential (thực tế chỉ có 450). Sau StandardScaler, 324 chiều HOG chiếm ~90% khoảng cách Euclid,
  và ảnh Residential (nhiều cạnh mọi hướng) trở thành "hub" gần mọi ảnh. Với ảnh ngoài, màu lệch nguồn làm
  nặng thêm (61/79 ảnh S2 bị đoán Residential khi không chuẩn hóa). Thử nghiệm trên cùng dữ liệu train
  của model: nhân khối HOG với 0.15 trước khi đo khoảng cách nâng test accuracy từ 56.9% lên 72.5%
  (cần chạy lại notebook k-NN nếu nhóm muốn dùng).
- Phần so sánh hiển thị: lớp mỗi mô hình chọn, mức đồng thuận (3/3, 2/3, hoặc không) và bảng % từng lớp.
- Đổi đường dẫn mô hình bằng biến môi trường `KNN_MODEL`, `RF_MODEL`, `YOLO_MODEL`; đổi cổng bằng `PORT`.
