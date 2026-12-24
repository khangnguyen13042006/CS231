"""File Python mẫu dùng chung cho 2 thành viên làm k-NN và Random Forest trên Kaggle.

Hướng dẫn sử dụng (chỉ cần sửa đúng phần cấu hình đầu file + điền 3 hàm TODO ở giữa):
1. Trong Notebook Kaggle, Add Input 2 dataset:
   - Bộ ảnh EuroSAT RGB chung của nhóm
   - Dataset dùng chung của nhóm (chứa `eurosat_config.yaml`, `eurosat_common.py`, `pipeline_template.py`)
2. Mở file này (hoặc copy nội dung vào cell Kaggle), điền `SHARED_DIR` trỏ vào dataset dùng chung.
3. Chọn `PIPELINE_NAME`:
   - Thành viên 1 giữ nguyên: `PIPELINE_NAME = "knn_hsv_hog"`
   - Thành viên 2 đổi thành:   `PIPELINE_NAME = "rf_hsv_hog"`
4. Tự code 3 hàm: `extract_features`, `train_model`, `predict_model` theo đúng mô tả Input/Output.
5. Bật `SMOKE_TEST = True` chạy thử 5 giây để kiểm tra code không bị lỗi định dạng,
   sau đó đổi lại `SMOKE_TEST = False` để chạy thật trên toàn bộ 27.000 ảnh!
"""

from __future__ import annotations

from pathlib import Path
import pickle
import platform
import sys
import time
from typing import Any

import numpy as np


# ==============================================================================
# CẤU HÌNH ĐẦU FILE (SỬA CÁC DÒNG NÀY TRƯỚC KHI CHẠY)
# ==============================================================================
SHARED_DIR           = "/kaggle/input/datasets/dnt111/eurosat-cvproj"               # TODO: Đường dẫn Kaggle chứa eurosat_config.yaml & eurosat_common.py (vd: "/kaggle/input/eurosat-shared")
PIPELINE_NAME        = "knn_hsv_hog"    # Thành viên 1: "knn_hsv_hog" | Thành viên 2: "rf_hsv_hog"
DATA_ROOT_OVERRIDE   = ""               # Tùy chọn: để "" nếu đã điền data.root trong eurosat_config.yaml
OUTPUT_ROOT_OVERRIDE = ""               # Tùy chọn: để "" -> mặc định ghi vào /kaggle/working/outputs
SMOKE_TEST           = False            # True = chỉ chạy thử 20 ảnh/lớp trong vài giây; False = chạy thật 100% dữ liệu
# ==============================================================================


def _resolve_shared_dir() -> Path:
    if str(SHARED_DIR).strip():
        return Path(str(SHARED_DIR).strip())
    if "__file__" in globals():
        return Path(__file__).resolve().parent
    return Path.cwd()


_SHARED_PATH = _resolve_shared_dir()
if str(_SHARED_PATH) not in sys.path:
    sys.path.insert(0, str(_SHARED_PATH))

from eurosat_common import load_config, prepare_dataset, save_pipeline_outputs  # noqa: E402


# ==============================================================================
# PHẦN TỰ CODE CỦA THÀNH VIÊN (ĐIỀN ĐÚNG 3 HÀM DƯỚI ĐÂY)
# ==============================================================================

def extract_features(image_paths: list[Path], cfg: dict[str, Any]) -> np.ndarray:
    """Trích xuất vector đặc trưng HSV + HOG cho danh sách đường dẫn ảnh.

    Input:
        image_paths (list[Path]):
            Danh sách N đường dẫn tuyệt đối tới các file ảnh (64x64 RGB).
            Ví dụ: [Path("/kaggle/input/.../Forest/Forest_1.jpg"), ...]
        cfg (dict[str, Any]):
            Toàn bộ cấu hình đọc từ `eurosat_config.yaml`.
            Lấy tham số đặc trưng thống nhất qua `feat_cfg = cfg["features"]`:
              - feat_cfg["hsv"]["bins"]        -> [16, 16, 16]
              - feat_cfg["hsv"]["ranges"]      -> [[0, 180], [0, 256], [0, 256]]
              - feat_cfg["hsv"]["normalize"]   -> True
              - feat_cfg["hog"]["orientations"]     -> 9
              - feat_cfg["hog"]["pixels_per_cell"]  -> [16, 16]
              - feat_cfg["hog"]["cells_per_block"]  -> [2, 2]
              - feat_cfg["hog"]["block_norm"]       -> "L2-Hys"
            Kích thước chuẩn ảnh: `img_size = cfg["data"]["image_size"]` (64).

    Output:
        features (np.ndarray):
            Mảng NumPy 2 chiều kiểu `np.float32` (hoặc `float64`), shape `(N, D)`.
            Với 48 chiều HSV (16+16+16) + 324 chiều HOG = 372 chiều -> shape `(N, 372)`.
            LƯU Ý: Không được chứa NaN/Inf và KHÔNG fit StandardScaler ở hàm này
            (StandardScaler phải fit trên tập train ở hàm `train_model` để tránh rò rỉ dữ liệu).

    Gợi ý triển khai:
        - Đọc ảnh bằng `cv2.imread(str(p))`, `cv2.resize(img, (img_size, img_size))`
        - Chuyển HSV: `cv2.cvtColor(img, cv2.COLOR_BGR2HSV)` -> tính `cv2.calcHist` cho 3 kênh, ghép & chuẩn hóa
        - Chuyển xám: `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` -> tính `skimage.feature.hog(...)`
        - Ghép vector HSV + HOG bằng `np.concatenate`, cuối cùng trả về `np.vstack(rows).astype(np.float32)`
    """
    # TODO: Viết code trích xuất đặc trưng HSV + HOG tại đây
    raise NotImplementedError(
        "Bạn chưa implement hàm `extract_features(image_paths, cfg)` trong pipeline_template.py."
    )


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict[str, Any],
    seed: int,
) -> Any:
    """Chuẩn hóa đặc trưng (StandardScaler) và huấn luyện mô hình phân loại.

    Input:
        X_train (np.ndarray): Đặc trưng tập huấn luyện, shape `(N_train, D)`.
        y_train (np.ndarray): Mảng nhãn số nguyên `0..9`, shape `(N_train,)` khớp `cfg["data"]["classes"]`.
        X_val (np.ndarray):   Đặc trưng tập validation, shape `(N_val, D)` (có thể dùng kiểm tra nhanh val score).
        y_val (np.ndarray):   Nhãn số nguyên `0..9` tập validation, shape `(N_val,)`.
        params (dict[str, Any]):
            Tham số mô hình đọc trực tiếp từ `cfg["pipelines"][PIPELINE_NAME]["params"]`:
              - Với `knn_hsv_hog`: {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"}
              - Với `rf_hsv_hog`:  {"n_estimators": 200, "max_depth": None, "n_jobs": -1}
        seed (int): Hạt giống ngẫu nhiên chung (`42`), truyền vào `random_state=seed` với Random Forest.

    Output:
        model (Any):
            Đối tượng mô hình đã huấn luyện xong (khuyên dùng `sklearn.pipeline.make_pipeline`
            gồm `StandardScaler()` + `KNeighborsClassifier(**params)` hoặc `RandomForestClassifier(**params, random_state=seed)`
            để khi gọi `predict_model` trên tập test, dữ liệu tự động đi qua đúng `StandardScaler` đã fit trên train).
    """
    # TODO: Viết code chuẩn hóa StandardScaler và huấn luyện k-NN hoặc Random Forest tại đây
    raise NotImplementedError(
        "Bạn chưa implement hàm `train_model(X_train, y_train, X_val, y_val, params, seed)`."
    )


def predict_model(
    model: Any,
    X_test: np.ndarray,
    classes: list[str],
) -> tuple[list[str], np.ndarray | None]:
    """Dự đoán nhãn lớp và ma trận xác suất trên toàn bộ tập test.

    Input:
        model (Any):         Đối tượng mô hình (hoặc sklearn Pipeline) trả về từ `train_model`.
        X_test (np.ndarray): Đặc trưng tập test (chưa chuẩn hóa nếu `StandardScaler` đã nằm trong `model`), shape `(N_test, D)`.
        classes (list[str]): Danh sách 10 tên lớp theo đúng thứ tự chuẩn A-Z.

    Output:
        tuple gồm 2 thành phần `(y_pred, proba)`:
        1. y_pred (list[str]):
            Danh sách độ dài `N_test` chứa TÊN lớp dự đoán (dạng chuỗi, vd `["Forest", "River", ...]`).
            QUAN TRỌNG: Không trả về số `0..9` (chuyển bằng `[classes[int(i)] for i in pred_ids]`).
        2. proba (np.ndarray | None):
            Mảng xác suất shape `(N_test, 10)` ứng với đúng thứ tự 10 lớp trong `classes`
            (ví dụ `proba = model.predict_proba(X_test)`). Nếu mô hình không hỗ trợ xác suất có thể trả `None`.
    """
    # TODO: Viết code dự đoán nhãn và xác suất trên X_test tại đây
    raise NotImplementedError(
        "Bạn chưa implement hàm `predict_model(model, X_test, classes)`."
    )


# ==============================================================================
# KHUNG CHẠY TỰ ĐỘNG (KHÔNG CẦN SỬA PHẦN DƯỚI NÀY)
# ==============================================================================

def run_pipeline() -> dict[str, Any]:
    """Chạy toàn bộ pipeline: nạp config -> chia tập -> train -> test -> chấm metric & lưu file."""
    cfg_path = _SHARED_PATH / "eurosat_config.yaml"
    cfg = load_config(
        cfg_path,
        data_root_override=DATA_ROOT_OVERRIDE,
        output_root_override=OUTPUT_ROOT_OVERRIDE,
    )

    if PIPELINE_NAME not in cfg.get("pipelines", {}):
        raise ValueError(
            f"PIPELINE_NAME={PIPELINE_NAME!r} không hợp lệ. Chọn một trong: {list(cfg['pipelines'].keys())}"
        )

    print(f"=== ĐANG CHẠY PIPELINE: {PIPELINE_NAME} (SMOKE_TEST={SMOKE_TEST}) ===")
    ds = prepare_dataset(cfg, smoke_test=SMOKE_TEST)
    class_root: Path = ds["class_root"]
    classes: list[str] = ds["classes"]
    train_df = ds["train_df"]
    val_df = ds["val_df"]
    test_df = ds["test_df"]
    split_hash: str = ds["split_hash"]

    print(f"Thư mục 10 lớp : {class_root}")
    print(f"Số lượng ảnh   : train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"Mã split_hash  : {split_hash}")

    train_paths = [class_root / fp for fp in train_df["filepath"]]
    val_paths = [class_root / fp for fp in val_df["filepath"]]
    test_paths = [class_root / fp for fp in test_df["filepath"]]
    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_val = val_df["label_id"].to_numpy(dtype=np.int64)

    # 1. Trích đặc trưng train/val và huấn luyện mô hình (đo tổng thời gian chuẩn bị + train)
    t_train_start = time.perf_counter()
    X_train = extract_features(train_paths, cfg)
    X_val = extract_features(val_paths, cfg) if len(val_paths) > 0 else np.empty((0, X_train.shape[1]))
    params = cfg["pipelines"][PIPELINE_NAME].get("params", {})
    seed = int(cfg["project"]["seed"])
    model = train_model(X_train, y_train, X_val, y_val, params, seed)
    train_time_s = time.perf_counter() - t_train_start

    # Lưu model ra thư mục output để đo dung lượng file thật
    out_dir = Path(cfg["output"]["root"]) / cfg["pipelines"][PIPELINE_NAME]["output_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model_size_mb = 0.0
    try:
        model_path = out_dir / "model.pkl"
        with model_path.open("wb") as f:
            pickle.dump(model, f)
        model_size_mb = model_path.stat().st_size / 1e6
    except Exception:
        model_size_mb = 0.0

    # 2. Suy luận tập test end-to-end (gồm cả bước trích đặc trưng ảnh test)
    t_inf_start = time.perf_counter()
    X_test = extract_features(test_paths, cfg)
    y_pred, proba = predict_model(model, X_test, classes)
    inference_ms = ((time.perf_counter() - t_inf_start) / len(test_paths)) * 1000.0

    # 3. Kiểm tra hợp đồng output, chấm metric thống nhất, lưu 4 file chuẩn + nén .zip
    metrics = save_pipeline_outputs(
        cfg=cfg,
        pipeline_key=PIPELINE_NAME,
        test_df=test_df,
        y_pred=y_pred,
        proba=proba,
        split_hash=split_hash,
        run_info={
            "device": f"CPU ({platform.processor() or platform.machine()})",
            "train_time_s": round(train_time_s, 3),
            "inference_ms_per_image": round(inference_ms, 4),
            "model_size_mb": round(model_size_mb, 3),
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "smoke_test": bool(SMOKE_TEST),
        },
    )

    print("\n=== KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST ===")
    print(f"  Accuracy        : {metrics['accuracy']:.4%}")
    print(f"  Macro-F1        : {metrics['macro_f1']:.4%}")
    print(f"  Macro-Precision : {metrics['macro_precision']:.4%}")
    print(f"  Macro-Recall    : {metrics['macro_recall']:.4%}")
    print(f"  Weighted-F1     : {metrics['weighted_f1']:.4%}")
    if metrics.get("top2_accuracy") is not None:
        print(f"  Top-2 Accuracy  : {metrics['top2_accuracy']:.4%}")
    print(f"  Train time      : {train_time_s:.2f} s")
    print(f"  Inference speed : {inference_ms:.3f} ms/ảnh")
    print(f"  Model size      : {model_size_mb:.2f} MB")
    print(f"  File nén tải về : {metrics['zip_path']}")
    return metrics


if __name__ == "__main__":
    run_pipeline()
