"""Module nền dùng chung cho cả 3 pipeline EuroSAT trên Kaggle (k-NN, Random Forest, YOLO).

Đặt file này cùng `eurosat_config.yaml` và `pipeline_template.py` vào chung 1 Kaggle Dataset
để cả 3 thành viên cùng `Add Input` và `import` trực tiếp.

Chức năng chính:
1. `load_config`: Đọc 1 file `eurosat_config.yaml` duy nhất, hỗ trợ ghi đè đường dẫn khi cần.
2. `prepare_dataset`: Tự tìm thư mục 10 lớp, chia train/val/test hoàn toàn tất định (deterministic)
   theo `seed` và tạo mã `split_hash` để kiểm chứng 3 thành viên chạy đúng cùng 1 tập ảnh.
3. `validate_predictions`: Kiểm tra chặt định dạng đầu ra (`y_pred` phải là tên lớp, `proba` đúng shape).
4. `compute_metrics`: Tính đồng bộ các chỉ số Accuracy, Macro-F1, Macro-Precision, Macro-Recall,
   Weighted-F1, Top-2 Accuracy, per-class và ma trận nhầm lẫn bằng NumPy thuần.
5. `save_pipeline_outputs`: Lưu đủ 4 file chuẩn + nén `.zip` vào `/kaggle/working/outputs/<subdir>`.
6. `compare_pipelines`: Trọng tài tính lại toàn bộ metric từ `predictions.csv`, kiểm tra `fair_check`
   qua `split_hash` và tập `(filepath, y_true)`, xuất bảng + biểu đồ so sánh 3 pipeline.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
from typing import Any, Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_config(
    yaml_path: str | Path,
    data_root_override: str = "",
    output_root_override: str = "",
) -> dict[str, Any]:
    """Đọc file `eurosat_config.yaml` và áp dụng các tham số ghi đè (nếu có)."""
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện PyYAML để đọc eurosat_config.yaml. Cài bằng: pip install pyyaml"
        ) from exc

    cfg_path = Path(yaml_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình YAML: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"File cấu hình không hợp lệ: {cfg_path}")

    cfg = deepcopy(cfg)
    if str(data_root_override).strip():
        cfg.setdefault("data", {})["root"] = str(data_root_override).strip()

    if str(output_root_override).strip():
        cfg.setdefault("output", {})["root"] = str(output_root_override).strip()
    else:
        out_root = str(cfg.get("output", {}).get("root", "outputs"))
        # Nếu chạy thử ngoài Kaggle (không có /kaggle/working), tự chuyển sang ./outputs cục bộ
        if out_root.startswith("/kaggle/working") and not Path("/kaggle/working").exists():
            cfg.setdefault("output", {})["root"] = "outputs"

    return cfg


def find_class_root(root: str | Path, classes: Sequence[str], max_depth: int = 3) -> Path:
    """Tìm thư mục chứa đủ 10 thư mục lớp ảnh trong phạm vi sâu tối đa `max_depth`."""
    if root is None or str(root).strip() == "":
        raise ValueError(
            "Đường dẫn dataset đang trống! Hãy điền `data.root` trong eurosat_config.yaml "
            "hoặc điền `DATA_ROOT_OVERRIDE` ở đầu file code."
        )

    root_path = Path(str(root).strip()).expanduser()
    if not root_path.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Đường dẫn dataset không phải thư mục: {root_path}")

    class_list = list(classes)
    queue: deque[tuple[Path, int]] = deque([(root_path, 0)])
    visited: set[Path] = set()

    while queue:
        current, depth = queue.popleft()
        resolved = current.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)

        if all((current / cls_name).is_dir() for cls_name in class_list):
            return resolved

        if depth < max_depth:
            try:
                subdirs = sorted(
                    (p for p in current.iterdir() if p.is_dir()),
                    key=lambda p: p.name,
                )
            except PermissionError:
                continue
            for sub in subdirs:
                queue.append((sub, depth + 1))

    raise FileNotFoundError(
        f"Không tìm thấy thư mục chứa đủ {len(class_list)} lớp ({', '.join(class_list[:3])}, ...) "
        f"trong '{root_path}' (đã tìm sâu tối đa {max_depth} cấp)."
    )


def list_images(
    class_root: str | Path,
    classes: Sequence[str],
    exts: Iterable[str],
    max_per_class: int | None = None,
) -> dict[str, list[str]]:
    """Liệt kê ảnh hợp lệ theo từng lớp (dùng '/', sắp xếp theo tên để đảm bảo tất định)."""
    root_path = Path(class_root)
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}
    result: dict[str, list[str]] = {}

    for cls_name in classes:
        cls_dir = root_path / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục lớp '{cls_name}' trong '{root_path}'")
        files = sorted(
            f"{cls_name}/{p.name}"
            for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ext_set
        )
        if not files:
            raise ValueError(f"Thư mục lớp '{cls_dir}' không có ảnh hợp lệ nào.")
        if max_per_class is not None:
            files = files[: int(max_per_class)]
        result[cls_name] = files
    return result


def make_split(
    class_root: str | Path,
    classes: Sequence[str],
    ratios: dict[str, float],
    seed: int,
    exts: Iterable[str],
    max_per_class: int | None = None,
) -> pd.DataFrame:
    """Chia phân tầng train/val/test cố định theo `seed` và tên file đã sắp xếp."""
    ratio_train = float(ratios["train"])
    ratio_val = float(ratios["val"])
    ratio_test = float(ratios["test"])
    if ratio_train < 0 or ratio_val < 0 or ratio_test < 0:
        raise ValueError(f"Tỷ lệ chia không được âm: {ratios}")
    if abs((ratio_train + ratio_val + ratio_test) - 1.0) > 1e-6:
        raise ValueError(f"Tổng tỷ lệ train + val + test phải bằng 1.0, nhận được: {ratios}")

    images_by_class = list_images(class_root, classes, exts, max_per_class=max_per_class)
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, Any]] = []

    for label_id, cls_name in enumerate(classes):
        files = images_by_class[cls_name]
        n = len(files)
        perm = rng.permutation(n)
        n_test = int(np.floor(n * ratio_test + 0.5))
        n_val = int(np.floor(n * ratio_val + 0.5))
        if n_test + n_val > n:
            raise ValueError(f"Số mẫu test+val vượt quá tổng số ảnh ở lớp {cls_name} (n={n}).")

        test_indices = set(perm[:n_test].tolist())
        val_indices = set(perm[n_test : n_test + n_val].tolist())

        for idx_file, rel_path in enumerate(files):
            if idx_file in test_indices:
                split_name = "test"
            elif idx_file in val_indices:
                split_name = "val"
            else:
                split_name = "train"
            rows.append(
                {
                    "filepath": rel_path,
                    "label": cls_name,
                    "label_id": label_id,
                    "split": split_name,
                }
            )

    df = pd.DataFrame(rows, columns=["filepath", "label", "label_id", "split"])
    df = df.sort_values(["label_id", "filepath"], kind="mergesort").reset_index(drop=True)
    return df


def compute_split_hash(split_df: pd.DataFrame) -> str:
    """Tính mã băm SHA-256 rút gọn (12 ký tự) đại diện cho toàn bộ cách chia tập."""
    canonical = split_df.sort_values(["label_id", "filepath"], kind="mergesort")
    payload = "\n".join(
        f"{r.filepath},{r.label},{r.split}" for r in canonical.itertuples(index=False)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def prepare_dataset(
    cfg: dict[str, Any],
    smoke_test: bool = False,
    smoke_per_class: int = 20,
) -> dict[str, Any]:
    """Chuẩn bị dữ liệu thống nhất từ `cfg`, trả về train/val/test DataFrame và `split_hash`."""
    data_cfg = cfg["data"]
    classes = list(data_cfg["classes"])
    class_root = find_class_root(data_cfg["root"], classes)
    max_per_cls = int(smoke_per_class) if smoke_test else None

    split_df = make_split(
        class_root=class_root,
        classes=classes,
        ratios=cfg["split"]["ratios"],
        seed=int(cfg["project"]["seed"]),
        exts=data_cfg["image_extensions"],
        max_per_class=max_per_cls,
    )
    split_hash = compute_split_hash(split_df)

    output_root = Path(cfg["output"]["root"])
    output_root.mkdir(parents=True, exist_ok=True)
    split_file = output_root / ("splits_smoke.csv" if smoke_test else "splits.csv")
    split_df.to_csv(split_file, index=False, encoding="utf-8")

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    return {
        "class_root": class_root,
        "classes": classes,
        "split_df": split_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "split_hash": split_hash,
        "split_file": split_file,
        "smoke_test": bool(smoke_test),
    }


def validate_predictions(
    y_pred: Sequence[Any],
    proba: np.ndarray | Sequence[Sequence[float]] | None,
    test_df: pd.DataFrame,
    classes: Sequence[str],
) -> tuple[list[str], np.ndarray | None]:
    """Kiểm tra chặt hợp đồng đầu ra trước khi chấm điểm để báo lỗi rõ ràng nếu sai định dạng."""
    if y_pred is None:
        raise ValueError("`y_pred` đang là None! Hàm predict_model phải trả về list tên lớp dự đoán.")

    y_pred_raw = list(y_pred)
    n_expected = len(test_df)
    if len(y_pred_raw) != n_expected:
        raise ValueError(
            f"Số lượng dự đoán `y_pred` ({len(y_pred_raw)}) không khớp số ảnh tập test ({n_expected})."
        )

    class_list = list(classes)
    valid_set = set(class_list)
    y_pred_clean: list[str] = []

    for idx, val in enumerate(y_pred_raw):
        if isinstance(val, (int, np.integer)) or (isinstance(val, str) and val.strip().isdigit()):
            raise ValueError(
                f"Phần tử y_pred[{idx}]={val!r} đang là số nguyên! "
                f"`predict_model` phải trả về TÊN lớp dạng chuỗi (ví dụ: 'Forest', 'River'), "
                f"gợi ý đổi bằng: [classes[i] for i in pred_indices]."
            )
        val_str = str(val)
        if val_str not in valid_set:
            raise ValueError(
                f"Nhãn dự đoán y_pred[{idx}]={val_str!r} không nằm trong danh sách 10 lớp chuẩn: {class_list}"
            )
        y_pred_clean.append(val_str)

    proba_arr: np.ndarray | None = None
    if proba is not None:
        proba_arr = np.asarray(proba, dtype=np.float64)
        expected_shape = (n_expected, len(class_list))
        if proba_arr.ndim != 2 or proba_arr.shape != expected_shape:
            raise ValueError(
                f"Mảng xác suất `proba` phải có shape {expected_shape} (số ảnh test × 10 lớp theo thứ tự classes), "
                f"nhưng nhận được shape {proba_arr.shape}."
            )
        if not np.all(np.isfinite(proba_arr)):
            raise ValueError("Mảng `proba` chứa giá trị NaN hoặc Inf. Hãy kiểm tra lại bước dự đoán.")

    return y_pred_clean, proba_arr


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
    proba: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Tính toàn bộ bộ metric thống nhất bằng NumPy thuần (không phụ thuộc sklearn)."""
    class_list = list(classes)
    n_classes = len(class_list)
    if n_classes == 0:
        raise ValueError("Danh sách classes không được rỗng.")

    y_true_list = [str(v) for v in y_true]
    y_pred_list = [str(v) for v in y_pred]
    if len(y_true_list) == 0:
        raise ValueError("Danh sách nhãn đánh giá không được rỗng.")
    if len(y_true_list) != len(y_pred_list):
        raise ValueError(
            f"Số lượng y_true ({len(y_true_list)}) và y_pred ({len(y_pred_list)}) không khớp."
        )

    class_to_idx = {c: i for i, c in enumerate(class_list)}
    bad_true = {v for v in y_true_list if v not in class_to_idx}
    if bad_true:
        raise ValueError(f"y_true chứa nhãn ngoài danh sách classes: {sorted(bad_true)}")
    bad_pred = {v for v in y_pred_list if v not in class_to_idx}
    if bad_pred:
        raise ValueError(f"y_pred chứa nhãn ngoài danh sách classes: {sorted(bad_pred)}")

    true_idx = np.array([class_to_idx[v] for v in y_true_list], dtype=np.int64)
    pred_idx = np.array([class_to_idx[v] for v in y_pred_list], dtype=np.int64)

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (true_idx, pred_idx), 1)

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total)

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for idx_c, cls_name in enumerate(class_list):
        tp = int(cm[idx_c, idx_c])
        fp = int(cm[:, idx_c].sum() - tp)
        fn = int(cm[idx_c, :].sum() - tp)
        support = int(cm[idx_c, :].sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )

        per_class[cls_name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    support_arr = np.array(supports, dtype=np.float64)
    weighted_f1 = (
        float(np.sum(np.array(f1s) * support_arr) / support_arr.sum())
        if support_arr.sum() > 0
        else 0.0
    )

    top2_accuracy: float | None = None
    if proba is not None:
        proba_arr = np.asarray(proba, dtype=np.float64)
        if proba_arr.shape != (len(y_true_list), n_classes):
            raise ValueError(
                f"Kích thước proba phải là ({len(y_true_list)}, {n_classes}), nhận được {proba_arr.shape}."
            )
        k = min(2, n_classes)
        top_k = np.argsort(-proba_arr, axis=1, kind="mergesort")[:, :k]
        hits = np.any(top_k == true_idx[:, None], axis=1)
        top2_accuracy = float(np.mean(hits))

    return {
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "top2_accuracy": round(top2_accuracy, 6) if top2_accuracy is not None else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    classes: Sequence[str],
    title: str,
    out_path: str | Path,
) -> None:
    """Vẽ và lưu ma trận nhầm lẫn chuẩn hóa theo hàng kèm số lượng thực tế."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_arr.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_arr, dtype=np.float64),
        where=row_sums > 0,
    )

    n_cls = len(classes)
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ theo lớp thật")

    ax.set(
        xticks=np.arange(n_cls),
        yticks=np.arange(n_cls),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="Nhãn thực tế",
        xlabel="Nhãn mô hình dự đoán",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    for r in range(n_cls):
        for c in range(n_cls):
            val_pct = cm_norm[r, c] * 100.0
            cnt = cm_arr[r, c]
            color = "white" if cm_norm[r, c] > 0.5 else "#111827"
            ax.text(
                c,
                r,
                f"{cnt}\n({val_pct:.0f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=7.5,
            )

    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=180)
    plt.close(fig)


def save_pipeline_outputs(
    cfg: dict[str, Any],
    pipeline_key: str,
    test_df: pd.DataFrame,
    y_pred: Sequence[Any],
    proba: np.ndarray | Sequence[Sequence[float]] | None = None,
    split_hash: str = "",
    run_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Kiểm tra hợp đồng đầu ra, chấm metric, lưu 4 file chuẩn và nén `.zip`."""
    if pipeline_key not in cfg.get("pipelines", {}):
        raise KeyError(f"Pipeline '{pipeline_key}' không tồn tại trong eurosat_config.yaml.")

    classes = list(cfg["data"]["classes"])
    y_pred_clean, proba_arr = validate_predictions(y_pred, proba, test_df, classes)

    out_cfg = cfg["output"]
    output_root = Path(out_cfg["root"])
    subdir = cfg["pipelines"][pipeline_key]["output_subdir"]
    out_dir = output_root / subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    filepaths = [str(p).replace("\\", "/") for p in test_df["filepath"].tolist()]
    y_true = [str(y) for y in test_df["label"].tolist()]

    pred_df = pd.DataFrame(
        {
            "filepath": filepaths,
            "y_true": y_true,
            "y_pred": y_pred_clean,
        }
    )
    if proba_arr is not None:
        for idx_c, cls_name in enumerate(classes):
            pred_df[f"prob_{cls_name}"] = np.round(proba_arr[:, idx_c], 6)

    pred_df.to_csv(out_dir / out_cfg["predictions_file"], index=False, encoding="utf-8")

    metrics = compute_metrics(y_true, y_pred_clean, classes, proba=proba_arr)
    info_payload: dict[str, Any] = {
        "pipeline": pipeline_key,
        "params": cfg["pipelines"][pipeline_key].get("params", {}),
        "seed": cfg.get("project", {}).get("seed"),
        "split_hash": split_hash,
        "n_test": len(test_df),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if run_info:
        info_payload.update(run_info)

    for eff_key in cfg.get("evaluation", {}).get("efficiency", []):
        if eff_key in info_payload:
            metrics[eff_key] = info_payload[eff_key]
    if "device" in info_payload:
        metrics["device"] = info_payload["device"]
    if split_hash:
        metrics["split_hash"] = split_hash

    with (out_dir / out_cfg["metrics_file"]).open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with (out_dir / out_cfg["run_info_file"]).open("w", encoding="utf-8") as f:
        json.dump(info_payload, f, ensure_ascii=False, indent=2)

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        classes,
        title=f"Ma trận nhầm lẫn - {pipeline_key} (Macro-F1: {metrics['macro_f1']:.4f})",
        out_path=out_dir / out_cfg["confusion_matrix_file"],
    )

    zip_path = shutil.make_archive(str(output_root / f"{subdir}_results"), "zip", str(out_dir))
    metrics["zip_path"] = zip_path
    return metrics


def _format_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if pd.isna(val):
                cells.append("-")
            elif isinstance(val, float):
                cells.append(f"{val:.4f}" if abs(val) < 10 else f"{val:.2f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _plot_comparison_bars(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(df))
    width = 0.35

    acc_vals = df["accuracy"].astype(float).to_numpy() * 100.0
    f1_vals = df["macro_f1"].astype(float).to_numpy() * 100.0

    bars1 = ax.bar(x - width / 2, acc_vals, width, label="Accuracy (%)", color="#2563eb")
    bars2 = ax.bar(x + width / 2, f1_vals, width, label="Macro-F1 (%)", color="#0d9488")

    ax.set_xticks(x)
    ax.set_xticklabels(df["pipeline"].tolist())
    ax.set_ylim(0, 108)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title("So sánh 3 pipeline trên tập test EuroSAT")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compare_pipelines(
    cfg: dict[str, Any],
    result_dirs: dict[str, str | Path] | None = None,
) -> pd.DataFrame:
    """Trọng tài: tính lại metric từ `predictions.csv`, kiểm tra `fair_check` và xuất bảng so sánh."""
    classes = list(cfg["data"]["classes"])
    out_cfg = cfg["output"]
    output_root = Path(out_cfg["root"])
    eval_cfg = cfg.get("evaluation", {})
    eval_split = str(eval_cfg.get("eval_split", "test"))
    primary_metric = str(eval_cfg.get("primary_metric", "macro_f1"))

    expected_map: dict[str, str] | None = None
    expected_hash: str = ""
    split_file = output_root / "splits.csv"
    if split_file.is_file():
        sp_df = pd.read_csv(split_file)
        sp_df["filepath"] = sp_df["filepath"].astype(str).str.replace("\\", "/", regex=False)
        sp_df["label"] = sp_df["label"].astype(str)
        expected_hash = compute_split_hash(sp_df)
        eval_df = sp_df[sp_df["split"] == eval_split]
        expected_map = dict(zip(eval_df["filepath"], eval_df["label"]))

    loaded_records: list[dict[str, Any]] = []
    prob_cols = [f"prob_{c}" for c in classes]

    for pipeline_key, p_cfg in cfg.get("pipelines", {}).items():
        if result_dirs and pipeline_key in result_dirs:
            p_dir = Path(result_dirs[pipeline_key])
        else:
            p_dir = output_root / p_cfg["output_subdir"]

        pred_path = p_dir / out_cfg["predictions_file"]
        if not pred_path.is_file():
            print(f"[BỎ QUA] Pipeline '{pipeline_key}': chưa có kết quả tại '{pred_path}'.")
            continue

        pred_df = pd.read_csv(pred_path)
        for col in ("filepath", "y_true", "y_pred"):
            if col not in pred_df.columns:
                raise ValueError(f"File '{pred_path}' thiếu cột '{col}'.")

        pred_df["filepath"] = pred_df["filepath"].astype(str).str.replace("\\", "/", regex=False)
        pred_df["y_true"] = pred_df["y_true"].astype(str)
        pred_df["y_pred"] = pred_df["y_pred"].astype(str)

        proba: np.ndarray | None = None
        if all(col in pred_df.columns for col in prob_cols):
            proba = pred_df[prob_cols].to_numpy(dtype=np.float64)

        recomputed = compute_metrics(
            pred_df["y_true"].tolist(),
            pred_df["y_pred"].tolist(),
            classes,
            proba=proba,
        )

        run_info: dict[str, Any] = {}
        run_info_path = p_dir / out_cfg["run_info_file"]
        if run_info_path.is_file():
            with run_info_path.open("r", encoding="utf-8") as f:
                run_info = json.load(f)

        loaded_records.append(
            {
                "pipeline": pipeline_key,
                "pred_df": pred_df,
                "pred_map": dict(zip(pred_df["filepath"], pred_df["y_true"])),
                "has_dup": bool(pred_df["filepath"].duplicated().any()),
                "split_hash": str(run_info.get("split_hash", "")),
                "smoke_test": bool(run_info.get("smoke_test", False)),
                "recomputed": recomputed,
                "run_info": run_info,
            }
        )

    if not loaded_records:
        print("Chưa có pipeline nào có kết quả để so sánh.")
        return pd.DataFrame()

    # Nếu chưa có splits.csv cục bộ, lấy tập đầu tiên (không phải smoke_test nếu có) làm mốc đối chiếu chéo
    if expected_map is None:
        ref = next((r for r in loaded_records if not r["smoke_test"]), loaded_records[0])
        expected_map = ref["pred_map"]
        expected_hash = ref["split_hash"]

    rows: list[dict[str, Any]] = []
    for rec in loaded_records:
        pkey = rec["pipeline"]
        reasons: list[str] = []
        if rec["has_dup"]:
            reasons.append("trùng lặp filepath")
        if rec["pred_map"] != expected_map:
            reasons.append(f"lệch tập test ({len(rec['pred_df'])} vs {len(expected_map)} ảnh)")
        if expected_hash and rec["split_hash"] and rec["split_hash"] != expected_hash:
            reasons.append(f"lệch split_hash ({rec['split_hash']} vs {expected_hash})")
        if rec["smoke_test"]:
            reasons.append("đang chạy chế độ SMOKE_TEST=True")

        fair_check = len(reasons) == 0
        if not fair_check:
            print(f"[CẢNH BÁO CÔNG BẰNG] Pipeline '{pkey}': {', '.join(reasons)}.")

        rm = rec["recomputed"]
        ri = rec["run_info"]
        rows.append(
            {
                "pipeline": pkey,
                "n_eval": len(rec["pred_df"]),
                "split_hash": rec["split_hash"] or "-",
                "fair_check": fair_check,
                "accuracy": rm["accuracy"],
                "macro_precision": rm["macro_precision"],
                "macro_recall": rm["macro_recall"],
                "macro_f1": rm["macro_f1"],
                "weighted_f1": rm["weighted_f1"],
                "top2_accuracy": rm["top2_accuracy"],
                "train_time_s": ri.get("train_time_s"),
                "inference_ms_per_image": ri.get("inference_ms_per_image"),
                "model_size_mb": ri.get("model_size_mb"),
                "device": ri.get("device", ""),
            }
        )

    comp_df = pd.DataFrame(rows)
    if primary_metric in comp_df.columns:
        comp_df = comp_df.sort_values(primary_metric, ascending=False, kind="mergesort").reset_index(drop=True)

    comp_dir = output_root / out_cfg.get("comparison_dir", "comparison")
    comp_dir.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(comp_dir / "comparison_table.csv", index=False, encoding="utf-8")
    (comp_dir / "comparison_table.md").write_text(_format_markdown_table(comp_df), encoding="utf-8")
    _plot_comparison_bars(comp_df, comp_dir / "comparison_bar.png")

    print("\n=== BẢNG SO SÁNH 3 PIPELINE (TÍNH LẠI TỪ predictions.csv) ===")
    print(comp_df.to_string(index=False))
    print(f"\nĐã lưu bảng và biểu đồ so sánh tại: {comp_dir}")
    return comp_df


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Công cụ chia tập và so sánh 3 pipeline EuroSAT.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for cmd_name, help_msg in [
        ("split", "Sinh splits.csv và mã split_hash từ eurosat_config.yaml."),
        ("compare", "So sánh công bằng kết quả từ predictions.csv của các pipeline."),
    ]:
        sub = subparsers.add_parser(cmd_name, help=help_msg)
        sub.add_argument("--config", required=True, help="Đường dẫn tới eurosat_config.yaml")
        sub.add_argument("--data-root", default="", help="Ghi đè data.root (tùy chọn)")
        sub.add_argument("--output-root", default="", help="Ghi đè output.root (tùy chọn)")

    args = parser.parse_args(argv)
    cfg = load_config(args.config, data_root_override=args.data_root, output_root_override=args.output_root)

    if args.command == "split":
        ds = prepare_dataset(cfg)
        summary = pd.crosstab(ds["split_df"]["label"], ds["split_df"]["split"])
        summary = summary.reindex(columns=["train", "val", "test"], fill_value=0)
        summary["total"] = summary.sum(axis=1)
        print(f"Đã tạo splits.csv tại: {ds['split_file']}")
        print(f"Mã đối chiếu split_hash: {ds['split_hash']}")
        print(summary.to_string())
    elif args.command == "compare":
        compare_pipelines(cfg)


if __name__ == "__main__":
    main()
