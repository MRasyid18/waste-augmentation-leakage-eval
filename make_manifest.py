"""Langkah 1: audit dataset, grup objek, manifest fold, dan uji kebocoran.

DATASET TIDAK DIUBAH. Tidak ada file yang dihapus/dipindah/di-relabel. Yang dibuat hanya
tabel (manifest.csv) dan indeks split (splits.json) di --out_dir.

Dua protokol split dengan jumlah fold dan stratifikasi (subkategori) yang sama:
  image : StratifiedKFold            -> pengelompokan per gambar (protokol umum)
  group : StratifiedGroupKFold       -> pengelompokan per objek fisik (folder objek).
          Folder objek yang berbagi file identik (hash MD5 sama) digabung otomatis
          menjadi satu grup, sehingga file identik tidak pernah melintasi train/val/test.

Contoh:
  python make_manifest.py --data_dir /kaggle/input/dataset-sampah-penelitian --out_dir /kaggle/working/waste_aug
"""
from __future__ import annotations

import argparse
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

from common import CLASSES, IMG_EXT, IMG_SIZE, find_dataset_root, save_json


# ------------------------------------------------------------------------ scanning
def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_dataset(root: Path) -> pd.DataFrame:
    rows, bad = [], []
    for cls in CLASSES:
        for p in sorted((root / cls).rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXT:
                continue
            rel = p.relative_to(root).as_posix()
            parts = rel.split("/")  # kelas/subkategori/objek/file
            sub = parts[1] if len(parts) > 2 else "_"
            obj = parts[2] if len(parts) > 3 else "_"
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    im.verify()
            except Exception as e:  # file rusak
                bad.append((rel, str(e)))
                continue
            rows.append(dict(path=rel, cls=cls, sub=sub, obj=obj, md5=file_md5(p), width=w, height=h))
    if bad:
        print(f"[PERINGATAN] {len(bad)} file tidak terbaca dan dilewati, contoh: {bad[:3]}")
    df = pd.DataFrame(rows)
    df.insert(0, "idx", np.arange(len(df)))
    df["obj_id"] = df["cls"] + "/" + df["sub"] + "/" + df["obj"]
    return df


def add_groups_and_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Grup = folder objek; folder yang berbagi file identik digabung (union-find)."""
    parent = {o: o for o in df["obj_id"].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, g in df.groupby("md5"):
        objs = g["obj_id"].unique()
        for o in objs[1:]:
            ra, rb = find(objs[0]), find(o)
            if ra != rb:
                parent[rb] = ra
    df["group"] = df["obj_id"].map(find)
    df["dup_copies"] = df.groupby("md5")["md5"].transform("size")
    df["label_conflict"] = df.groupby("md5")["cls"].transform("nunique") > 1
    df["strat"] = df["cls"] + "/" + df["sub"]  # stratifikasi per subkategori
    return df


# ---------------------------------------------------------------------------- audit
def run_audit(df: pd.DataFrame, out: Path) -> dict:
    sub_tab = (
        df.groupby(["cls", "sub"])
        .agg(images=("path", "size"), objects=("obj_id", "nunique"))
        .reset_index()
    )
    dup = (
        df[df["dup_copies"] > 1]
        .groupby("md5")
        .agg(n_files=("path", "size"), n_classes=("cls", "nunique"), files=("path", lambda s: ";".join(s)))
        .reset_index()
    )
    dup["label_conflict"] = dup["n_classes"] > 1
    dup.to_csv(out / "duplicates.csv", index=False)

    resolution = (df["width"].astype(str) + "x" + df["height"].astype(str)).rename("resolution")
    res = df.groupby(["cls", resolution]).size().rename("images").reset_index()
    res.to_csv(out / "image_resolution_summary.csv", index=False)

    counts = df["cls"].value_counts().reindex(CLASSES)
    info = {
        "n_images": int(len(df)),
        "n_object_folders": int(df["obj_id"].nunique()),
        "n_groups_after_hash_merge": int(df["group"].nunique()),
        "images_per_class": counts.to_dict(),
        "imbalance_ratio": float(counts.max() / counts.min()),
        "objects_per_class": df.groupby("cls")["obj_id"].nunique().to_dict(),
        "images_per_object_median": float(df.groupby("obj_id").size().median()),
        "subcategories": sub_tab.to_dict(orient="records"),
        "duplicate_file_groups": int(len(dup)),
        "duplicate_files_total": int((df["dup_copies"] > 1).sum()),
        "label_conflict_md5_groups": int(dup["label_conflict"].sum()),
        "label_conflict_images": int(df["label_conflict"].sum()),
        "non_square_images": int((df["width"] != df["height"]).sum()),
    }
    save_json(info, out / "audit_report.json")

    try:  # gambar distribusi kelas (opsional)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(CLASSES, counts.values, color="#4C72B0")
        for i, v in enumerate(counts.values):
            ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Jumlah gambar")
        ax.set_title("Distribusi kelas")
        fig.tight_layout()
        fig.savefig(out / "class_distribution.png", dpi=200)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("[info] class_distribution.png dilewati:", e)
    return info


# ---------------------------------------------------------------------------- folds
def split_validation(train_idx, protocol, strat, groups, val_frac, rs):
    """Ambil validation dari dalam training fold dengan unit yang sama dengan protokolnya."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if protocol == "image":
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=rs)
            a, b = next(sss.split(train_idx, strat[train_idx]))
        else:
            n = max(2, int(round(1 / val_frac)))
            sg = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=rs)
            a, b = next(sg.split(train_idx, strat[train_idx], groups[train_idx]))
    return train_idx[a], train_idx[b]


def make_splits(df, k, seeds, val_frac):
    n = len(df)
    idx = np.arange(n)
    strat = pd.factorize(df["strat"])[0]
    groups = pd.factorize(df["group"])[0]
    splits = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in seeds:
            folders = {
                "image": StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(idx, strat),
                "group": StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(idx, strat, groups),
            }
            for protocol, it in folders.items():
                for fold, (tr, te) in enumerate(it):
                    rs = seed * 1000 + fold * 10 + (0 if protocol == "image" else 1)
                    tr2, va = split_validation(tr, protocol, strat, groups, val_frac, rs)
                    splits[f"{protocol}_s{seed}_f{fold}"] = {
                        "train": tr2.tolist(), "val": va.tolist(), "test": te.tolist()}
    return splits


# ------------------------------------------------------------------- leakage tests
def verify_splits(df, splits, k, seeds) -> pd.DataFrame:
    g = df["group"].values
    m = df["md5"].values
    conflict = df["label_conflict"].values
    rows = []
    for key, s in splits.items():
        protocol, seed, fold = key.split("_")
        tr, va, te = (np.asarray(s[x]) for x in ("train", "val", "test"))
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te)), \
            f"{key}: indeks train/val/test tumpang tindih"
        if protocol == "group":  # jaminan utama protokol per-objek
            assert not np.isin(g[te], np.concatenate([g[tr], g[va]])).any(), f"{key}: GRUP bocor ke test"
            assert not np.isin(g[va], g[tr]).any(), f"{key}: GRUP bocor ke validation"
            assert not np.isin(m[te], np.concatenate([m[tr], m[va]])).any(), f"{key}: FILE IDENTIK bocor ke test"
            assert not np.isin(m[va], m[tr]).any(), f"{key}: FILE IDENTIK bocor ke validation"
        rows.append(dict(
            protocol=protocol, seed=int(seed[1:]), fold=int(fold[1:]),
            n_train=len(tr), n_val=len(va), n_test=len(te),
            test_objects=int(pd.Series(g[te]).nunique()),
            test_subcategories=int(df["strat"].iloc[te].nunique()),
            test_materials=int(df["cls"].iloc[te].nunique()),
            test_pct_group_seen_in_train=float(np.isin(g[te], g[tr]).mean() * 100),
            test_pct_identical_file_in_train=float(np.isin(m[te], m[tr]).mean() * 100),
            label_conflict_images_in_test=int(conflict[te].sum()),
        ))
    # setiap gambar harus menjadi test tepat satu kali per (protokol, seed)
    for protocol in ("image", "group"):
        for seed in seeds:
            te_all = np.concatenate([splits[f"{protocol}_s{seed}_f{f}"]["test"] for f in range(k)])
            assert len(te_all) == len(df) and len(np.unique(te_all)) == len(df), \
                f"{protocol} seed {seed}: cakupan test tidak lengkap"
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="Folder dataset (berisi kaca/kertas/logam/plastik)")
    ap.add_argument("--out_dir", default="./work", help="Folder keluaran (manifest, splits, laporan)")
    ap.add_argument("--k", type=int, default=4, help="Jumlah fold (default 4; k=5 membuat sebagian subkategori absen di test)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--val_frac", type=float, default=0.15, help="Porsi validation dari training fold")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = find_dataset_root(args.data_dir)
    print(f"[data] root dataset: {root}")

    df = add_groups_and_flags(scan_dataset(root))
    info = run_audit(df, out)
    print(f"[audit] {info['n_images']} gambar | {info['n_object_folders']} folder objek -> "
          f"{info['n_groups_after_hash_merge']} grup | rasio imbalance {info['imbalance_ratio']:.2f}")
    print(f"[audit] kelas: {info['images_per_class']}")
    print(f"[audit] file identik: {info['duplicate_files_total']} file dalam {info['duplicate_file_groups']} grup; "
          f"{info['label_conflict_images']} gambar berlabel ganda (lintas kelas) -> lihat duplicates.csv")

    splits = make_splits(df, args.k, args.seeds, args.val_frac)
    report = verify_splits(df, splits, args.k, args.seeds)
    report.to_csv(out / "leakage_report.csv", index=False)

    # kolom fold di manifest (transparansi / rilis bersama kode)
    for key, s in splits.items():
        protocol, seed, fold = key.split("_")
        col = f"fold_{protocol}_{seed}"
        if col not in df:
            df[col] = -1
        df.loc[s["test"], col] = int(fold[1:])
    df.drop(columns=["strat"]).to_csv(out / "manifest.csv", index=False)
    save_json(splits, out / "splits.json")
    save_json({"data_root": str(root), "k": args.k, "seeds": args.seeds, "val_frac": args.val_frac,
               "classes": CLASSES, "n_images": int(len(df)), "img_size": IMG_SIZE}, out / "config.json")

    summ = report.groupby("protocol")[[
        "n_test", "test_objects", "test_subcategories", "test_pct_group_seen_in_train",
        "test_pct_identical_file_in_train", "label_conflict_images_in_test"]].mean().round(1)
    print("\n[uji kebocoran] rata-rata per protokol (semua assertion LULUS):")
    print(summ.to_string())
    print(f"\n[selesai] keluaran di {out.resolve()}")


if __name__ == "__main__":
    main()
