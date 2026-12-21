"""Utilitas bersama: konstanta, pencarian folder dataset, preprocessing, cache gambar, metrik.

Hanya membutuhkan numpy + Pillow (tanpa TensorFlow), sehingga make_manifest.py dan
analyze.py bisa dijalankan di mana saja.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["kaca", "kertas", "logam", "plastik"]
N_CLASSES = len(CLASSES)
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 224
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


# --------------------------------------------------------------------------- I/O
def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"Tidak bisa serialisasi {type(o)}")


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_np_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------- dataset root
def find_dataset_root(data_dir) -> Path:
    """Cari folder yang langsung berisi keempat folder kelas (kaca, kertas, logam, plastik)."""
    data_dir = Path(data_dir)
    want = set(CLASSES)
    for root, dirs, _ in os.walk(data_dir):
        if want.issubset(dirs):
            return Path(root)
        if len(Path(root).relative_to(data_dir).parts) >= 3:
            dirs[:] = []  # batasi kedalaman pencarian
    raise FileNotFoundError(
        f"Folder kelas {CLASSES} tidak ditemukan di bawah '{data_dir}'. "
        "Periksa --data_dir (mis. /kaggle/input/dataset-sampah-penelitian)."
    )


# ------------------------------------------------------------------ preprocessing
def letterbox_square(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Resize aspect-preserving: pad ke persegi dengan warna median tepi gambar, lalu resize.

    Gambar 512x512 hanya di-resize. Gambar non-persegi (mis. 512x683) di-pad, bukan di-stretch
    dan bukan di-crop (objek kecil dan sering berada di tepi frame).
    """
    img = img.convert("RGB")
    w, h = img.size
    if w != h:
        s = max(w, h)
        arr = np.asarray(img)
        # padding ada di sisi kiri/kanan (potret) atau atas/bawah (lanskap): pakai tepi yang bersebelahan
        edge = np.concatenate([arr[:, 0], arr[:, -1]]) if h > w else np.concatenate([arr[0], arr[-1]])
        fill = tuple(int(v) for v in np.median(edge, axis=0))
        canvas = Image.new("RGB", (s, s), fill)
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        img = canvas
    return img.resize((size, size), _BICUBIC)


def build_image_cache(root, rel_paths, cache_dir, verbose=True) -> np.ndarray:
    """Muat semua gambar sekali sebagai array uint8 (N,224,224,3) dan simpan ke disk (.npy)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(("v2\n" + "\n".join(rel_paths)).encode()).hexdigest()[:10]  # v2 = versi letterbox
    cache = cache_dir / f"images_{IMG_SIZE}_{key}.npy"
    if cache.exists():
        if verbose:
            print(f"[cache] memuat {cache}")
        return np.load(cache)
    X = np.empty((len(rel_paths), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for i, rp in enumerate(rel_paths):
        with Image.open(Path(root) / rp) as im:
            X[i] = np.asarray(letterbox_square(im))
        if verbose and (i + 1) % 500 == 0:
            print(f"[cache] {i + 1}/{len(rel_paths)} gambar diproses")
    np.save(cache, X)
    if verbose:
        print(f"[cache] disimpan: {cache} ({X.nbytes / 1e6:.0f} MB)")
    return X


# ----------------------------------------------------------------------- metrics
def confusion(y_true, y_pred, n=N_CLASSES, weights=None) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.bincount(y_true * n + y_pred, weights=weights, minlength=n * n)
    return cm.reshape(n, n).astype(float)


def metrics_from_cm(cm: np.ndarray) -> dict:
    """Metrik dari confusion matrix (baris = label benar, kolom = prediksi).

    Macro-average hanya memasukkan kelas yang punya support > 0 pada data evaluasi.
    """
    tp = np.diag(cm)
    sup = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(tp), where=denom > 0)
    present = sup > 0
    total = cm.sum()
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1[present].mean()),
        "macro_precision": float(prec[present].mean()),
        "macro_recall": float(rec[present].mean()),
        "balanced_accuracy": float(rec[present].mean()),
        "weighted_f1": float((f1 * sup).sum() / total) if total else 0.0,
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1.tolist(),
    }
