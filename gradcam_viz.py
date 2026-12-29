"""Tahap 3 (Jalur Kuat): Visualisasi Grad-CAM lintas protokol & strategi augmentasi.

Melatih 4 model cepat pada 1 fold (default: seed=0, fold=0) untuk perbandingan visual yang adil:
  1. Per-Image A0         (memiliki foto lain dari objek fisik yang sama di train)
  2. Per-Object A0        (bebas kebocoran objek, tanpa augmentasi)
  3. Per-Object A1        (augmentasi geometris fill_mode="nearest")
  4. Per-Object A1_const  (augmentasi geometris fill_mode="constant", fill_value=0.0)

Memilih 4 citra uji representatif (1 per kelas: Glass, Paper, Metal, Plastic) yang berada di
IRISAN test set `image_s0_f0` dan `group_s0_f0` sehingga keempat model belum pernah melihat
citra uji tersebut saat training.

Keluaran di <work_dir>/gradcam/:
  - gradcam_comparison_hq.png  (350 DPI, siap publikasi berbahasa Inggris)
  - gradcam_summary.json       (indeks, path, objek, prediksi & probabilitas eksak)
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight

from common import (CLASSES, CLASS_TO_ID, IMG_SIZE, N_CLASSES,
                    build_image_cache, load_json, save_json)
from train import (BACKBONES, STRATEGIES, augmentation_layers, compile_model,
                   make_ds, unfreeze_last_fraction)

EN_NAMES = {"kaca": "Glass", "kertas": "Paper", "logam": "Metal", "plastik": "Plastic"}
EN_LIST = [EN_NAMES[c] for c in CLASSES]


def build_model_parts(strategy_cfg: dict, weights, dropout: float, backbone: str):
    """Bangun model sekaligus kembalikan komponen (preproc, base, gap, dense) untuk Grad-CAM."""
    from tensorflow import keras

    L = keras.layers
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    for layer in augmentation_layers(strategy_cfg, L):
        x = layer(x)

    preproc = None
    if backbone == "efficientnetb0":
        base = keras.applications.EfficientNetB0(
            include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    elif backbone == "mobilenetv2":
        preproc = L.Rescaling(1.0 / 127.5, offset=-1.0)
        x = preproc(x)
        base = keras.applications.MobileNetV2(
            include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    elif backbone == "resnet50v2":
        preproc = L.Rescaling(1.0 / 127.5, offset=-1.0)
        x = preproc(x)
        base = keras.applications.ResNet50V2(
            include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    else:
        raise ValueError(f"Backbone tidak dikenal: {backbone}")

    base.trainable = False
    x = base(x, training=False)
    gap = L.GlobalAveragePooling2D()
    x = gap(x)
    x = L.Dropout(dropout)(x)
    dense = L.Dense(N_CLASSES, activation="softmax")
    outputs = dense(x)
    return keras.Model(inputs, outputs), preproc, base, gap, dense


def compute_gradcam(img_uint8: np.ndarray, preproc, base, gap, dense, target_class: int | None = None):
    """Hitung Grad-CAM resolusi 224x224 langsung dari feature map terakhir `base`."""
    import tensorflow as tf

    x = tf.cast(img_uint8[None, ...], tf.float32)
    if preproc is not None:
        x = preproc(x)

    with tf.GradientTape() as tape:
        conv_out = base(x, training=False)
        tape.watch(conv_out)
        pooled = gap(conv_out)
        probs = dense(pooled)
        pred_cls = int(tf.argmax(probs[0]).numpy())
        cls_idx = pred_cls if target_class is None else int(target_class)
        score = probs[:, cls_idx]

    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights[None, None, :], axis=-1)
    cam = tf.nn.relu(cam).numpy().astype(np.float32)
    if cam.max() > 1e-8:
        cam = cam / cam.max()

    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
    cam_224 = np.asarray(cam_img, dtype=np.float32) / 255.0
    return cam_224, probs[0].numpy().astype(float), pred_cls


def overlay_cam(img_uint8: np.ndarray, cam_224: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    import matplotlib.cm as cm

    heat = (cm.jet(cam_224)[..., :3] * 255.0).astype(np.float32)
    blended = (1.0 - alpha) * img_uint8.astype(np.float32) + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)


def train_one(X, y, split, strategy, seed, fold, args):
    from tensorflow import keras

    tr, va = np.asarray(split["train"]), np.asarray(split["val"])
    keras.utils.set_random_seed(seed * 100 + fold)
    cw = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y[tr])
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    train_ds = make_ds(X, y, tr, args.batch, True, seed)
    val_ds = make_ds(X, y, va, args.batch, False, seed)

    weights = None if str(args.weights).lower() == "none" else args.weights
    model, preproc, base, gap, dense = build_model_parts(
        STRATEGIES[strategy], weights, args.dropout, args.backbone)
    cb = keras.callbacks

    compile_model(model, args.lr_warm)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_warm, class_weight=class_weight,
              callbacks=[cb.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
              verbose=args.verbose)

    unfreeze_last_fraction(base, args.ft_fraction)
    compile_model(model, args.lr_ft)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft, class_weight=class_weight,
              callbacks=[cb.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                         cb.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)],
              verbose=args.verbose)

    return model, preproc, base, gap, dense


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", default="./work")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--backbone", default="efficientnetb0", choices=list(BACKBONES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs_warm", type=int, default=5)
    ap.add_argument("--epochs_ft", type=int, default=20)
    ap.add_argument("--ft_fraction", type=float, default=0.25)
    ap.add_argument("--lr_warm", type=float, default=1e-3)
    ap.add_argument("--lr_ft", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights", default="imagenet")
    ap.add_argument("--verbose", type=int, default=0)
    args = ap.parse_args()

    work = Path(args.work_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (work / "gradcam")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_json(work / "config.json")
    splits = load_json(work / "splits.json")
    manifest = pd.read_csv(work / "manifest.csv")
    y = manifest["cls"].map(CLASS_TO_ID).values.astype(np.int64)
    X = build_image_cache(cfg["data_root"], manifest["path"].tolist(), work / "cache")

    sp_img = splits[f"image_s{args.seed}_f{args.fold}"]
    sp_grp = splits[f"group_s{args.seed}_f{args.fold}"]
    shared_te = sorted(set(sp_img["test"]) & set(sp_grp["test"]))
    print(f"[gradcam] Shared strictly held-out test images (image ∩ group): {len(shared_te)}")

    configs = [
        ("Per-Image A0", "image", "A0", sp_img),
        ("Per-Object A0", "group", "A0", sp_grp),
        ("Per-Object A1\n(Nearest)", "group", "A1", sp_grp),
        ("Per-Object A1\n(Constant)", "group", "A1_constant", sp_grp),
    ]

    # Latih tiap model satu per satu agar hemat VRAM GPU, lalu simpan prediksi & CAM pada shared_te
    from tensorflow import keras

    all_probs = {}
    all_cams = {}
    for label, proto, strat, sp in configs:
        print(f"[gradcam] Training {label.replace(chr(10), ' ')} ({args.backbone})...")
        model, preproc, base, gap, dense = train_one(X, y, sp, strat, args.seed, args.fold, args)

        probs_map, cams_map = {}, {}
        for idx in shared_te:
            cam, probs, pred_cls = compute_gradcam(X[idx], preproc, base, gap, dense, target_class=None)
            probs_map[idx] = (probs, pred_cls)
            cams_map[idx] = cam
        all_probs[label] = probs_map
        all_cams[label] = cams_map

        keras.backend.clear_session()
        del model, preproc, base, gap, dense
        gc.collect()

    # Pilih 1 citra paling informatif per kelas secara deterministik:
    # Cari citra di mana Per-Image A0 benar (keyakinan tinggi), sedangkan Per-Object A0 atau A1
    # paling kontras (mis. Metal salah klasifikasi atau Plastic terpengaruh A1).
    selected = []
    lbl_img = configs[0][0]
    lbl_g0 = configs[1][0]
    lbl_g1 = configs[2][0]

    for cls_id, cls_name in enumerate(CLASSES):
        cands = [idx for idx in shared_te if y[idx] == cls_id]
        if not cands:
            cands = [idx for idx in sp_grp["test"] if y[idx] == cls_id]

        def score_cand(idx):
            p_img, pred_img = all_probs[lbl_img][idx]
            p_g0, pred_g0 = all_probs[lbl_g0][idx]
            p_g1, pred_g1 = all_probs[lbl_g1][idx]
            if cls_name == "logam":
                # Prioritaskan Metal: Per-Image benar, Per-Object salah (menunjukkan leakage & optical ambiguity)
                return (int(pred_img == cls_id), int(pred_g0 != cls_id), float(p_img[cls_id] - p_g0[cls_id]))
            elif cls_name == "plastik":
                # Prioritaskan Plastic: Per-Object A0 benar, Per-Object A1 turun drastis / salah
                return (int(pred_g0 == cls_id), int(pred_g1 != cls_id), float(p_g0[cls_id] - p_g1[cls_id]))
            elif cls_name == "kaca":
                # Prioritaskan Glass: kontras Per-Image vs Per-Object
                return (int(pred_img == cls_id), int(pred_g1 != cls_id), float(p_img[cls_id] - p_g1[cls_id]))
            else:
                # Paper: contoh sukses lintas protokol
                return (int(pred_img == cls_id and pred_g0 == cls_id), float(p_g0[cls_id]), float(p_img[cls_id]))

        best_idx = max(cands, key=score_cand)
        selected.append((cls_id, cls_name, best_idx))

    # Plot grid 4x5 (350 DPI, bahasa Inggris penuh)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    n_rows, n_cols = len(selected), len(configs) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.5, 9.2), dpi=350)

    col_titles = ["Original (Test)"] + [c[0] for c in configs]
    summary = []

    for r_i, (cls_id, cls_name, idx) in enumerate(selected):
        row_info = {
            "idx": int(idx),
            "true_class": EN_NAMES[cls_name],
            "path": str(manifest.loc[idx, "path"]),
            "obj": str(manifest.loc[idx, "obj"]),
            "models": {},
        }
        # Col 0: Original
        ax0 = axes[r_i, 0]
        ax0.imshow(X[idx])
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_ylabel(f"True: {EN_NAMES[cls_name]}", fontsize=10, fontweight="bold", labelpad=6)
        if r_i == 0:
            ax0.set_title(col_titles[0], fontsize=10, fontweight="bold", pad=8)

        # Cols 1..4: Grad-CAM overlays
        for c_i, (label, proto, strat, _) in enumerate(configs, start=1):
            ax = axes[r_i, c_i]
            probs, pred_cls = all_probs[label][idx]
            cam = all_cams[label][idx]
            ax.imshow(overlay_cam(X[idx], cam, alpha=0.42))
            ax.set_xticks([])
            ax.set_yticks([])
            ok = (pred_cls == cls_id)
            color = "#1B7A3E" if ok else "#C0392B"
            mark = "✓" if ok else "✗"
            ax.set_xlabel(f"{mark} {EN_LIST[pred_cls]} ({probs[pred_cls]:.2f})",
                          fontsize=9, fontweight="bold", color=color, labelpad=3)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10, fontweight="bold", pad=8)
            row_info["models"][label.replace("\n", " ")] = {
                "pred_class": EN_LIST[pred_cls],
                "pred_prob": round(float(probs[pred_cls]), 4),
                "true_prob": round(float(probs[cls_id]), 4),
                "correct": bool(ok),
            }
        summary.append(row_info)

    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    out_png = out_dir / "gradcam_comparison_hq.png"
    fig.savefig(out_png, dpi=350, bbox_inches="tight")
    plt.close(fig)

    save_json({"backbone": args.backbone, "seed": args.seed, "fold": args.fold, "samples": summary},
              out_dir / "gradcam_summary.json")
    print(f"[selesai] Grad-CAM figure: {out_png}")
    for s in summary:
        print(" ", s["true_class"], f"(idx={s['idx']}, obj={s['obj']}):",
              {k: f"{v['pred_class']}({v['pred_prob']:.2f})" for k, v in s["models"].items()})


if __name__ == "__main__":
    main()
