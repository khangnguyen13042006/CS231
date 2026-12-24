"""Web demo phân loại ảnh vệ tinh EuroSAT với 3 mô hình của nhóm.

    k-NN  (HSV + HOG + StandardScaler)  -> models/knn_hsv_hog.pkl
    Random Forest (HSV + HOG)           -> models/rf_hsv_hog.pkl.gz (nén gzip vì GitHub giới hạn 100 MB/file)
    YOLO26n-cls                         -> models/yolo_best.pt

Chạy:  python app.py   rồi mở http://127.0.0.1:5000
"""

from __future__ import annotations

import base64
import gzip
import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from skimage.feature import hog

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CONFIG_PATH = BASE_DIR / "eurosat_config.yaml"  # tùy chọn: chép file config chung của nhóm vào đây

# ==============================================================================
# CẤU HÌNH MẶC ĐỊNH (khớp với các notebook: 64x64, HSV 16x3 = 48, HOG 324 chiều)
# Nếu có eurosat_config.yaml cạnh app.py thì các giá trị trong đó được ưu tiên.
# ==============================================================================
DEFAULT_CFG: dict[str, Any] = {
    "classes": [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
    ],
    "image_size": 64,
    "hsv": {"bins": [16, 16, 16], "ranges": [[0, 180], [0, 256], [0, 256]], "normalize": True},
    "hog": {"orientations": 9, "pixels_per_cell": [16, 16], "cells_per_block": [2, 2], "block_norm": "L2-Hys"},
    "yolo_imgsz": 224,
}

CLASS_VI = {
    "AnnualCrop": "Cây trồng hằng năm",
    "Forest": "Rừng",
    "HerbaceousVegetation": "Thảm thực vật thân thảo",
    "Highway": "Đường cao tốc",
    "Industrial": "Khu công nghiệp",
    "Pasture": "Đồng cỏ",
    "PermanentCrop": "Cây lâu năm",
    "Residential": "Khu dân cư",
    "River": "Sông",
    "SeaLake": "Biển / Hồ",
}

# Kết quả trên tập test 4.050 ảnh (split_hash e4c565a84a3c), lấy từ output 3 notebook Kaggle
TEST_METRICS = {
    "knn": {"accuracy": 56.86, "macro_f1": 53.36, "top2": 71.19, "train_s": 1398.94,
            "infer_ms": 57.70, "size_mb": 28.28, "device": "CPU"},
    "rf": {"accuracy": 85.33, "macro_f1": 84.42, "top2": 93.88, "train_s": 236.23,
           "infer_ms": 7.65, "size_mb": 147.35, "device": "CPU"},
    "yolo": {"accuracy": 98.72, "macro_f1": 98.67, "top2": 99.93, "train_s": 1799.93,
             "infer_ms": 29.79, "size_mb": 3.21, "device": "GPU T4 (30 epochs)"},
}

MODEL_SPECS = {
    "knn": {"name": "k-NN", "desc": "HSV + HOG + StandardScaler",
            "path": Path(os.environ.get("KNN_MODEL", MODELS_DIR / "knn_hsv_hog.pkl")), "kind": "sklearn"},
    "rf": {"name": "Random Forest", "desc": "HSV + HOG",
           "path": Path(os.environ.get("RF_MODEL", MODELS_DIR / "rf_hsv_hog.pkl.gz")), "kind": "sklearn"},
    "yolo": {"name": "YOLO26n-cls", "desc": "CNN học sâu (fine-tune)",
             "path": Path(os.environ.get("YOLO_MODEL", MODELS_DIR / "yolo_best.pt")), "kind": "yolo"},
}


def load_cfg() -> dict[str, Any]:
    cfg = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in DEFAULT_CFG.items()}
    if not CONFIG_PATH.is_file():
        return cfg
    try:
        import yaml

        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        data = raw.get("data", {})
        feats = raw.get("features", {})
        if data.get("classes"):
            cfg["classes"] = list(data["classes"])
        if data.get("image_size"):
            cfg["image_size"] = int(data["image_size"])
        if feats.get("hsv"):
            cfg["hsv"].update(feats["hsv"])
        if feats.get("hog"):
            cfg["hog"].update(feats["hog"])
        yolo_params = raw.get("pipelines", {}).get("yolo_cls", {}).get("params", {})
        if yolo_params.get("imgsz"):
            cfg["yolo_imgsz"] = int(yolo_params["imgsz"])
        print(f"Đã đọc cấu hình từ {CONFIG_PATH.name}")
    except Exception as exc:  # noqa: BLE001
        print(f"[CẢNH BÁO] Không đọc được {CONFIG_PATH.name} ({exc}); dùng cấu hình mặc định.")
    return cfg


CFG = load_cfg()
CLASSES: list[str] = CFG["classes"]
IMG_SIZE: int = CFG["image_size"]


# ==============================================================================
# TIỀN XỬ LÝ + TRÍCH ĐẶC TRƯNG (giống hệt notebook k-NN / RF)
# ==============================================================================
# Trung bình / độ lệch chuẩn từng kênh (B, G, R) trên toàn bộ 27.000 ảnh EuroSAT RGB,
# dùng cho chuan_hoa_mau() giống cell chẩn đoán trong notebook RF.
EUROSAT_MEAN_BGR = np.array([103.98, 96.97, 87.82])
EUROSAT_STD_BGR = np.array([29.47, 34.91, 51.68])
# Màu chung của nguồn ảnh Sentinel-2 cloudless (EOX, s2maps.eu): tính trên 79 ảnh 64x64 của anh_ngoai_s2
# (không dùng nhãn). Ảnh nguồn này tối & ít ám xanh hơn EuroSAT (đã hiệu chỉnh khí quyển).
S2CLOUDLESS_MEAN_BGR = np.array([50.5, 72.6, 56.6])
S2CLOUDLESS_STD_BGR = np.array([35.2, 37.4, 48.5])


def chuan_hoa_mau(img_bgr: np.ndarray, mode: str) -> np.ndarray:
    """Đưa màu ảnh về giống EuroSAT.
    mode="s2"   : cùng 1 phép biến đổi cho mọi ảnh s2cloudless -> giữ khác biệt màu giữa các ảnh.
    mode="image": theo mean/std của chính ảnh (như notebook RF) -> mọi ảnh cùng màu trung bình,
                  mất thông tin màu; chỉ thử với ảnh Google Maps / chụp màn hình."""
    x = img_bgr.reshape(-1, 3).astype(np.float64)
    mean, std = (S2CLOUDLESS_MEAN_BGR, S2CLOUDLESS_STD_BGR) if mode == "s2" else (x.mean(0), x.std(0) + 1e-6)
    x = (x - mean) / std * EUROSAT_STD_BGR + EUROSAT_MEAN_BGR
    return np.clip(x, 0, 255).reshape(img_bgr.shape).astype(np.uint8)


def to_eurosat_like(img_bgr: np.ndarray, center_crop: bool, color_norm: str = "none") -> np.ndarray:
    """Cắt vuông ở giữa -> thu nhỏ về 64x64 (INTER_AREA) -> nén JPEG giống ảnh EuroSAT
    -> (tùy chọn) chuẩn hóa màu. Ảnh đã đúng 64x64 (ảnh EuroSAT gốc) thì giữ nguyên pixel."""
    if img_bgr.shape[:2] == (IMG_SIZE, IMG_SIZE):
        return chuan_hoa_mau(img_bgr, color_norm) if color_norm != "none" else img_bgr
    if center_crop:
        h, w = img_bgr.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        img_bgr = img_bgr[y0:y0 + side, x0:x0 + side]
    small = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    small = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else small
    return chuan_hoa_mau(small, color_norm) if color_norm != "none" else small


def extract_features(img_bgr: np.ndarray) -> np.ndarray:
    """48 số HSV + 324 số HOG = 372 chiều (1 x 372)."""
    hsv_cfg, hog_cfg = CFG["hsv"], CFG["hog"]
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = np.concatenate([
        cv2.calcHist([hsv], [c], None, [int(hsv_cfg["bins"][c])],
                     [int(v) for v in hsv_cfg["ranges"][c]]).flatten()
        for c in range(3)
    ])
    if hsv_cfg.get("normalize", True):
        hist = hist / (hist.sum() + 1e-7)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_vec = hog(
        gray,
        orientations=int(hog_cfg["orientations"]),
        pixels_per_cell=tuple(int(v) for v in hog_cfg["pixels_per_cell"]),
        cells_per_block=tuple(int(v) for v in hog_cfg["cells_per_block"]),
        block_norm=str(hog_cfg.get("block_norm", "L2-Hys")),
        feature_vector=True,
    )
    return np.concatenate([hist, hog_vec]).astype(np.float32)[None, :]


# ==============================================================================
# NẠP MÔ HÌNH
# ==============================================================================
class ModelStore:
    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.lock = threading.Lock()

    def load_all(self) -> None:
        for key in MODEL_SPECS:
            self.get(key)

    def get(self, key: str) -> Any | None:
        with self.lock:
            if key in self.models:
                return self.models[key]
            spec = MODEL_SPECS[key]
            path: Path = spec["path"]
            if not path.is_file():
                self.errors[key] = f"Chưa có file {path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path}"
                return None
            try:
                t0 = time.perf_counter()
                if spec["kind"] == "sklearn":
                    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
                        model = pickle.load(f)
                else:
                    from ultralytics import YOLO

                    model = YOLO(str(path))
                self.models[key] = model
                self.errors.pop(key, None)
                print(f"Đã nạp {spec['name']:<14} ({path.name}) trong {time.perf_counter() - t0:.1f}s")
                return model
            except Exception as exc:  # noqa: BLE001
                self.errors[key] = f"Lỗi nạp mô hình: {type(exc).__name__}: {exc}"
                print(f"[LỖI] {spec['name']}: {self.errors[key]}")
                return None


STORE = ModelStore()


def predict_one(key: str, img64: np.ndarray) -> dict[str, Any]:
    """Trả về xác suất 10 lớp theo đúng thứ tự CLASSES cho 1 mô hình."""
    model = STORE.get(key)
    if model is None:
        raise RuntimeError(STORE.errors.get(key, "Mô hình chưa sẵn sàng"))

    t0 = time.perf_counter()
    probs = np.zeros(len(CLASSES), dtype=np.float64)
    if MODEL_SPECS[key]["kind"] == "sklearn":
        raw = model.predict_proba(extract_features(img64))[0]
        # model.classes_ là label_id 0..9 (hoặc tên lớp) -> ánh xạ về đúng thứ tự CLASSES
        for col, lab in enumerate(getattr(model, "classes_", range(len(raw)))):
            idx = CLASSES.index(lab) if isinstance(lab, str) else int(lab)
            probs[idx] = raw[col]
    else:
        res = model.predict(source=img64, imgsz=CFG["yolo_imgsz"], device="cpu", verbose=False)[0]
        raw = res.probs.data.detach().cpu().numpy()
        for idx, name in res.names.items():
            if str(name) in CLASSES:
                probs[CLASSES.index(str(name))] = float(raw[idx])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top = int(np.argmax(probs))
    return {
        "key": key,
        "name": MODEL_SPECS[key]["name"],
        "probs": {c: round(float(p), 6) for c, p in zip(CLASSES, probs)},
        "pred": CLASSES[top],
        "pred_vi": CLASS_VI.get(CLASSES[top], CLASSES[top]),
        "confidence": round(float(probs[top]), 6),
        "time_ms": round(elapsed_ms, 2),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Tóm tắt so sánh: mức đồng thuận, bỏ phiếu đa số."""
    preds = [r["pred"] for r in results]
    votes = {c: preds.count(c) for c in set(preds)}
    best_vote = max(votes.values())
    winners = [c for c, v in votes.items() if v == best_vote]
    if best_vote == len(results) and len(results) > 1:
        agreement = "all"
    elif best_vote > 1:
        agreement = "majority"
    else:
        agreement = "none"
    return {
        "agreement": agreement,
        "votes": votes,
        "majority": winners[0] if len(winners) == 1 else None,
    }


# ==============================================================================
# FLASK
# ==============================================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB


def read_upload() -> np.ndarray:
    file = request.files.get("image")
    if file is None or file.filename == "":
        raise ValueError("Bạn chưa chọn ảnh.")
    data = np.frombuffer(file.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Không đọc được ảnh (hỗ trợ .jpg, .png, .webp, .bmp, .tif).")
    return img


def img_to_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/info")
def api_info():
    models = []
    for key, spec in MODEL_SPECS.items():
        models.append({
            "key": key,
            "name": spec["name"],
            "desc": spec["desc"],
            "ready": key in STORE.models,
            "error": STORE.errors.get(key),
            "metrics": TEST_METRICS[key],
        })
    return jsonify({"classes": CLASSES, "classes_vi": CLASS_VI, "image_size": IMG_SIZE, "models": models})


@app.post("/api/predict")
def api_predict():
    """Form-data: image=<file>, model=knn|rf|yolo|all, crop=1|0"""
    try:
        img = read_upload()
        center_crop = request.form.get("crop", "1") == "1"
        color_norm = request.form.get("norm", "none")
        if color_norm not in ("none", "s2", "image"):
            return jsonify({"error": f"Kiểu chuẩn hóa màu không hợp lệ: {color_norm}"}), 400
        img64 = to_eurosat_like(img, center_crop, color_norm)

        which = request.form.get("model", "rf")
        keys = list(MODEL_SPECS) if which == "all" else [which]
        if any(k not in MODEL_SPECS for k in keys):
            return jsonify({"error": f"Mô hình không hợp lệ: {which}"}), 400

        results, skipped = [], {}
        for k in keys:
            try:
                results.append(predict_one(k, img64))
            except Exception as exc:  # noqa: BLE001
                skipped[k] = str(exc)
        if not results:
            return jsonify({"error": "Không có mô hình nào chạy được.", "skipped": skipped}), 500

        return jsonify({
            "input": {"width": int(img.shape[1]), "height": int(img.shape[0]),
                      "preview64": img_to_data_url(img64), "center_crop": center_crop,
                      "color_norm": color_norm},
            "results": results,
            "skipped": skipped,
            "summary": summarize(results) if which == "all" else None,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Thứ tự lớp: {CLASSES}")
    STORE.load_all()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"\n>>> Mở trình duyệt tại http://{host}:{port}\n")
    app.run(host=host, port=port, debug=False)
