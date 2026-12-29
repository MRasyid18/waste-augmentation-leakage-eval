"""Langkah 2: training EfficientNetB0 untuk setiap kombinasi protokol x strategi augmentation x seed x fold.

Protokol transfer learning (sesuai outline):
  fase 1 (warm-up): backbone beku, latih classifier, maks --epochs_warm epoch
  fase 2 (fine-tuning): buka 25% layer terakhir (BatchNormalization tetap beku), maks --epochs_ft epoch
  class weight 'balanced', EarlyStopping + ReduceLROnPlateau.
Augmentation hanya aktif saat training (layer preprocessing Keras = identitas saat inferensi).
Hasil tiap run disimpan ke <work_dir>/results/runs/*.json dan prediksi test ke results/preds/*.npz
(--pilot -> results_pilot/, --dry_run -> results_dry/, agar tidak tercampur dengan hasil penuh).
Run yang sudah selesai dilewati otomatis (aman untuk sesi Kaggle yang terputus).

Contoh:
  python train.py --work_dir /kaggle/working/waste_aug --pilot            # uji cepat 1 seed, 1 fold
  python train.py --work_dir /kaggle/working/waste_aug                    # 96 run penuh (2x4x4x3)
  python train.py --work_dir ./work --dry_run                             # uji alur tanpa TensorFlow/GPU
"""
from __future__ import annotations

import argparse
import gc
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from common import (CLASS_TO_ID, IMG_SIZE, N_CLASSES, build_image_cache, confusion,
                    load_json, metrics_from_cm, save_json)

# ------------------------------------------------------------- strategi augmentation
# rot = batas rotasi dalam derajat (+/-); zoom/trans = fraksi; bright/contrast = fraksi.
GEO = dict(flip="horizontal", rot=15, zoom=0.15, trans=0.10)
PHOTO = dict(bright=0.20, contrast=0.20)
STRATEGIES = {
    # --- empat strategi utama (outline)
    "A0": {},
    "A1": dict(GEO),
    "A2": dict(PHOTO),
    "A3": {**GEO, **PHOTO},
    # --- ablasi geometrik, satu operasi
    "G_flip": dict(flip="horizontal"),
    "G_rot15": dict(rot=15),
    "G_rot90": dict(rot=90),
    "G_rot360": dict(rot=180),          # +/-180 derajat = rotasi penuh 360 derajat
    "G_zoom": dict(zoom=0.15),
    "G_trans": dict(trans=0.10),
    # --- ablasi fotometrik, satu operasi
    "P_bright": dict(bright=0.20),
    "P_contrast": dict(contrast=0.20),
    # --- mitigasi padding mode pada A1 (Tahap 1 Jalur Kuat)
    "A1_constant": dict(GEO, fill_mode="constant", fill_value=0.0),
    "A1_reflect": dict(GEO, fill_mode="reflect"),
    # --- varian khusus foto dari atas (rotasi penuh + flip horizontal & vertikal)
    "A1_topdown": dict(flip="horizontal_and_vertical", rot=180, zoom=0.15, trans=0.10),
    "A3_topdown": dict(flip="horizontal_and_vertical", rot=180, zoom=0.15, trans=0.10, **PHOTO),
}


def augmentation_layers(cfg: dict, layers) -> list:
    """Bangun daftar layer augmentation dari konfigurasi. `layers` = keras.layers."""
    out = []
    fill_mode = cfg.get("fill_mode", "nearest")
    fill_kw = {"fill_mode": fill_mode}
    if fill_mode == "constant":
        fill_kw["fill_value"] = float(cfg.get("fill_value", 0.0))
    if "flip" in cfg:
        out.append(layers.RandomFlip(cfg["flip"]))
    if "rot" in cfg:  # factor = fraksi dari 2*pi  ->  rot/360
        out.append(layers.RandomRotation(cfg["rot"] / 360.0, **fill_kw))
    if "zoom" in cfg:
        out.append(layers.RandomZoom(cfg["zoom"], cfg["zoom"], **fill_kw))
    if "trans" in cfg:
        out.append(layers.RandomTranslation(cfg["trans"], cfg["trans"], **fill_kw))
    if "bright" in cfg:  # input gambar berskala 0-255
        out.append(layers.RandomBrightness(cfg["bright"], value_range=(0, 255)))
    if "contrast" in cfg:
        out.append(layers.RandomContrast(cfg["contrast"]))
    return out


BACKBONES = ("efficientnetb0", "mobilenetv2", "resnet50v2")


# ------------------------------------------------------------------------- model (TF)
def build_model(strategy_cfg: dict, weights, dropout: float, backbone: str = "efficientnetb0"):
    from tensorflow import keras

    L = keras.layers
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    for layer in augmentation_layers(strategy_cfg, L):
        x = layer(x)

    if backbone == "efficientnetb0":
        # EfficientNetB0 Keras memuat preprocessing internal dan mengharapkan input 0-255
        base = keras.applications.EfficientNetB0(
            include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    elif backbone == "mobilenetv2":
        # MobileNetV2 mengharapkan [-1, 1] dalam kanal RGB (stateless in-graph -> bebas normalization leakage)
        x = L.Rescaling(1.0 / 127.5, offset=-1.0)(x)
        base = keras.applications.MobileNetV2(
            include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    elif backbone == "resnet50v2":
        # ResNet50V2 mengharapkan [-1, 1] dalam kanal RGB (stateless in-graph -> bebas normalization leakage)
        x = L.Rescaling(1.0 / 127.5, offset=-1.0)(x)
        base = keras.applications.ResNet50V2(
            include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    else:
        raise ValueError(f"Backbone tidak dikenal: {backbone}. Pilihan: {BACKBONES}")

    base.trainable = False
    x = base(x, training=False)  # BatchNorm selalu mode inferensi (beku)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(dropout)(x)
    outputs = L.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def compile_model(model, lr: float):
    from tensorflow import keras

    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def unfreeze_last_fraction(base, frac: float):
    """Buka `frac` layer terakhir backbone; semua BatchNormalization tetap beku."""
    from tensorflow import keras

    base.trainable = True
    cut = int(len(base.layers) * (1 - frac))
    n_train = 0
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= cut and not isinstance(layer, keras.layers.BatchNormalization)
        n_train += int(layer.trainable)
    return n_train


def make_ds(X, y, idx, batch, shuffle, seed):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((X[idx], y[idx]))
    if shuffle:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch).map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def run_real(X, y, split, strategy, seed, fold, args):
    from tensorflow import keras

    tr, va, te = (np.asarray(split[k]) for k in ("train", "val", "test"))
    keras.utils.set_random_seed(seed * 100 + fold)  # sama untuk semua strategi -> inisialisasi head identik
    cw = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y[tr])
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    train_ds = make_ds(X, y, tr, args.batch, True, seed)
    val_ds = make_ds(X, y, va, args.batch, False, seed)
    test_ds = make_ds(X, y, te, args.batch, False, seed)

    weights = None if str(args.weights).lower() == "none" else args.weights
    model, base = build_model(STRATEGIES[strategy], weights, args.dropout, backbone=args.backbone)
    cb = keras.callbacks
    t0 = time.perf_counter()

    compile_model(model, args.lr_warm)  # fase 1: warm-up classifier
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_warm, class_weight=class_weight,
                   callbacks=[cb.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
                   verbose=args.verbose)

    n_unfrozen = unfreeze_last_fraction(base, args.ft_fraction)  # fase 2: fine-tuning
    compile_model(model, args.lr_ft)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft, class_weight=class_weight,
                   callbacks=[cb.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                              cb.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)],
                   verbose=args.verbose)
    train_time = time.perf_counter() - t0

    proba = model.predict(test_ds, verbose=0)
    keras.backend.clear_session()
    del model, base, train_ds, val_ds, test_ds
    gc.collect()

    history = {k: list(map(float, h1.history.get(k, []))) + list(map(float, h2.history.get(k, [])))
               for k in ("loss", "val_loss", "accuracy", "val_accuracy")}
    return dict(proba=proba, history=history, epochs_warm=len(h1.history["loss"]),
                epochs_ft=len(h2.history["loss"]), train_time_sec=train_time, n_unfrozen=n_unfrozen)


def run_fake(y, split, protocol, strategy, seed, fold):
    """Pengganti training untuk smoke test alur (--dry_run). BUKAN hasil model."""
    te = np.asarray(split["test"])
    rng = np.random.default_rng(zlib.crc32(f"{protocol}{strategy}{seed}{fold}".encode()))
    p_ok = (0.93 if protocol == "image" else 0.80) + {"A0": 0.0, "A1": 0.01, "A2": 0.0, "A3": 0.015}.get(
        strategy, 0.005) * (2.0 if protocol == "group" else 0.5)
    yt = y[te]
    yp = np.where(rng.random(len(te)) < p_ok, yt, rng.integers(0, N_CLASSES, len(te)))
    proba = np.full((len(te), N_CLASSES), 0.05)
    proba[np.arange(len(te)), yp] = 0.85
    e1, e2 = int(rng.integers(3, 6)), int(rng.integers(8, 20))
    hist = {k: np.round(np.linspace(a, b, e1 + e2) + rng.normal(0, 0.01, e1 + e2), 4).tolist()
            for k, (a, b) in dict(loss=(1.2, 0.3), val_loss=(1.1, 0.4), accuracy=(0.5, 0.95),
                                  val_accuracy=(0.55, 0.9)).items()}
    return dict(proba=proba, history=hist, epochs_warm=e1, epochs_ft=e2,
                train_time_sec=float(rng.uniform(60, 200)), n_unfrozen=0)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", default="./work", help="Folder keluaran make_manifest.py")
    ap.add_argument("--backbone", default="efficientnetb0", choices=list(BACKBONES),
                    help="Arsitektur CNN (default: efficientnetb0)")
    ap.add_argument("--protocols", nargs="+", default=["image", "group"], choices=["image", "group"])
    ap.add_argument("--strategies", nargs="+", default=["A0", "A1", "A2", "A3"], choices=list(STRATEGIES))
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Default: semua seed di config.json")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="Default: semua fold")
    ap.add_argument("--epochs_warm", type=int, default=5)
    ap.add_argument("--epochs_ft", type=int, default=20)
    ap.add_argument("--ft_fraction", type=float, default=0.25, help="Porsi layer terakhir yang di-fine-tune")
    ap.add_argument("--lr_warm", type=float, default=1e-3)
    ap.add_argument("--lr_ft", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights", default="imagenet", help="'imagenet', 'none', atau path file bobot (jika internet mati)")
    ap.add_argument("--verbose", type=int, default=2, help="Keras verbose (0/1/2)")
    ap.add_argument("--pilot", action="store_true", help="1 seed, 1 fold, epoch dipersingkat (2+2)")
    ap.add_argument("--dry_run", action="store_true", help="Tanpa TensorFlow: hasil palsu untuk uji alur")
    ap.add_argument("--max_runs", type=int, default=None, help="Berhenti setelah N run baru (batas waktu sesi)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    cfg = load_json(work / "config.json")
    splits = load_json(work / "splits.json")
    manifest = pd.read_csv(work / "manifest.csv")
    y = manifest["cls"].map(CLASS_TO_ID).values.astype(np.int64)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    folds = args.folds if args.folds is not None else list(range(cfg["k"]))
    if args.pilot:
        seeds, folds, args.epochs_warm, args.epochs_ft = seeds[:1], [0], 2, 2

    # pilot dan dry-run ditulis ke folder terpisah agar tidak tercampur dengan hasil run penuh
    results_name = "results_dry" if args.dry_run else ("results_pilot" if args.pilot else "results")
    out_runs, out_preds = work / results_name / "runs", work / results_name / "preds"
    out_runs.mkdir(parents=True, exist_ok=True)
    out_preds.mkdir(parents=True, exist_ok=True)

    X = None
    if not args.dry_run:
        X = build_image_cache(cfg["data_root"], manifest["path"].tolist(), work / "cache")

    # urutan: seed -> fold -> protokol -> strategi, agar unit berpasangan selesai lebih dulu
    combos = [(p, s, sd, f) for sd in seeds for f in folds for p in args.protocols for s in args.strategies]
    done_new, t_start = 0, time.perf_counter()
    for i, (protocol, strategy, seed, fold) in enumerate(combos, 1):
        run_id = f"{protocol}_{strategy}_s{seed}_f{fold}"
        if (out_runs / f"{run_id}.json").exists() and not args.overwrite:
            continue
        if args.max_runs is not None and done_new >= args.max_runs:
            print(f"[stop] mencapai --max_runs={args.max_runs}; jalankan lagi untuk melanjutkan.")
            break
        split = splits[f"{protocol}_s{seed}_f{fold}"]
        res = (run_fake(y, split, protocol, strategy, seed, fold) if args.dry_run
               else run_real(X, y, split, strategy, seed, fold, args))

        te = np.asarray(split["test"])
        y_pred = res["proba"].argmax(1)
        cm = confusion(y[te], y_pred)
        m = metrics_from_cm(cm)
        n_ep = res["epochs_warm"] + res["epochs_ft"]
        record = dict(run_id=run_id, backbone=args.backbone, protocol=protocol, strategy=strategy, seed=seed, fold=fold,
                      n_train=len(split["train"]), n_val=len(split["val"]), n_test=len(te),
                      augmentation=STRATEGIES[strategy], confusion=cm.astype(int).tolist(),
                      epochs_warm=res["epochs_warm"], epochs_ft=res["epochs_ft"],
                      train_time_sec=res["train_time_sec"], sec_per_epoch=res["train_time_sec"] / max(n_ep, 1),
                      n_unfrozen_layers=res["n_unfrozen"], history=res["history"],
                      dry_run=bool(args.dry_run), **m)
        save_json(record, out_runs / f"{run_id}.json")
        np.savez_compressed(out_preds / f"{run_id}.npz", idx=te, y_true=y[te], y_pred=y_pred,
                            proba=res["proba"].astype(np.float32))
        done_new += 1
        print(f"[{i}/{len(combos)}] {run_id}: acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
              f"epoch={n_ep} waktu={res['train_time_sec']:.0f}s | total {time.perf_counter() - t_start:.0f}s")

    print(f"[selesai] {done_new} run baru. Hasil di {out_runs}")


if __name__ == "__main__":
    main()
