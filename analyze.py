"""Langkah 3: agregasi hasil, statistik, dan gambar untuk paper.

Keluaran di <work_dir>/analysis/:
  paper1_results_all_runs.csv        tabel lengkap semua run
  summary_by_protocol_strategy.csv   mean +/- SD antar-run, epoch, waktu
  bootstrap_summary.csv              macro-F1 gabungan + CI (cluster bootstrap per objek) dan selisih vs A0
  leakage_gap.csv                    gap = macro-F1(image) - macro-F1(group) per strategi, dengan CI
  interaction.csv                    apakah manfaat augmentation berbeda antar-protokol
  paired_tests.csv                   Wilcoxon (vs A0) dan Friedman antar-run berpasangan (seed x fold)
  per_class_pooled.csv               F1 per kelas dari prediksi gabungan
  augmentation_performance_summary.png, best_group_confusion_matrix.png, best_run_learning_curves.png

Cluster bootstrap: unit resampling = grup objek (bukan gambar), karena foto dalam satu objek saling
berkorelasi. Resample yang sama dipakai untuk semua strategi/protokol, jadi selisih bersifat berpasangan.
Opsi --mask_conflicts: 20 gambar berlabel ganda dikeluarkan HANYA dari perhitungan skor (sensitivity
analysis); tidak ada file yang diubah.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import CLASSES, CLASS_TO_ID, N_CLASSES, confusion, load_json, metrics_from_cm

ORDER = ["A0", "A1", "A1_constant", "A1_reflect", "A2", "A3"]


def sort_strategies(names):
    return sorted(names, key=lambda s: (ORDER.index(s) if s in ORDER else len(ORDER), s))


# ---------------------------------------------------------------------- load runs
def load_runs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((results_dir / "runs").glob("*.json")):
        r = load_json(p)
        row = {k: r[k] for k in ("run_id", "protocol", "strategy", "seed", "fold", "n_train", "n_val", "n_test",
                                 "accuracy", "macro_f1", "macro_precision", "macro_recall", "balanced_accuracy",
                                 "weighted_f1", "epochs_warm", "epochs_ft", "train_time_sec", "sec_per_epoch")}
        for i, c in enumerate(CLASSES):
            row[f"f1_{c}"] = r["per_class_f1"][i]
            row[f"recall_{c}"] = r["per_class_recall"][i]
        row["dry_run"] = r.get("dry_run", False)
        rows.append(row)
    if not rows:
        raise SystemExit(f"Tidak ada hasil di {results_dir/'runs'}. Jalankan train.py dulu.")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- bootstrap
def cluster_weights(group_codes, B, rng, mask=None):
    G = int(group_codes.max()) + 1
    draws = rng.integers(0, G, size=(B, G))
    counts = np.zeros((B, G), dtype=np.float32)
    for b in range(B):
        counts[b] = np.bincount(draws[b], minlength=G)
    W = counts[:, group_codes]
    return W * mask[None, :] if mask is not None else W


def macro_f1_batch(W, y, yp, n=N_CLASSES):
    """macro-F1 untuk tiap baris bobot W (B,N)."""
    cell = y * n + yp
    cm = np.stack([W[:, cell == c].sum(axis=1) for c in range(n * n)], axis=1).reshape(-1, n, n)
    tp = np.einsum("bii->bi", cm)
    sup, pred = cm.sum(axis=2), cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred > 0, tp / pred, 0.0)
        rec = np.where(sup > 0, tp / sup, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    present = sup > 0
    return (f1 * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1)


def pooled_preds(results_dir, protocol, strategy, seed, k, n):
    yp = -np.ones(n, dtype=np.int64)
    for f in range(k):
        p = results_dir / "preds" / f"{protocol}_{strategy}_s{seed}_f{f}.npz"
        if not p.exists():
            return None
        d = np.load(p)
        yp[d["idx"]] = d["y_pred"]
    return yp if (yp >= 0).all() else None


def ci(v, a=95):
    lo, hi = np.percentile(v, [(100 - a) / 2, 100 - (100 - a) / 2])
    return float(lo), float(hi)


def boot_p(d):
    return float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / len(d)))


def holm(ps):
    ps = np.asarray(ps, float)
    order, m = np.argsort(ps), len(ps)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", default="./work")
    ap.add_argument("--B", type=int, default=2000, help="Jumlah resample bootstrap")
    ap.add_argument("--mask_conflicts", action="store_true", help="Sensitivity: keluarkan gambar berlabel ganda dari skor")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--results_name", default="results", help="Subfolder hasil (default: results)")
    args = ap.parse_args()

    work = Path(args.work_dir)
    res_dir, out = work / args.results_name, work / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_json(work / "config.json")
    manifest = pd.read_csv(work / "manifest.csv")
    runs = load_runs(res_dir)
    if runs["dry_run"].any():
        print("[PERINGATAN] Ada hasil dry_run (palsu). Jangan dipakai untuk paper.")
    strategies = sort_strategies(runs["strategy"].unique())
    protocols = [p for p in ("image", "group") if p in set(runs["protocol"])]

    # ---- 1. tabel lengkap + ringkasan antar-run
    runs.to_csv(out / "paper1_results_all_runs.csv", index=False)
    agg = runs.groupby(["protocol", "strategy"]).agg(
        n_runs=("run_id", "size"),
        acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        bal_acc_mean=("balanced_accuracy", "mean"), weighted_f1_mean=("weighted_f1", "mean"),
        sec_per_epoch_mean=("sec_per_epoch", "mean"),
        train_time_mean=("train_time_sec", "mean")).reset_index()
    ep = runs.assign(ep=runs["epochs_warm"] + runs["epochs_ft"]).groupby(["protocol", "strategy"])["ep"].mean()
    agg["epochs_mean"] = [ep[(p, s)] for p, s in zip(agg["protocol"], agg["strategy"])]
    agg["_o"] = agg["strategy"].map(lambda s: sort_strategies(strategies).index(s))
    agg = agg.sort_values(["protocol", "_o"]).drop(columns="_o")
    agg.to_csv(out / "summary_by_protocol_strategy.csv", index=False)
    print("\n== Ringkasan antar-run (mean +/- SD; unit = seed x fold) ==")
    print(agg[["protocol", "strategy", "n_runs", "acc_mean", "acc_sd", "macro_f1_mean", "macro_f1_sd",
               "epochs_mean", "sec_per_epoch_mean"]].round(4).to_string(index=False))

    # ---- 2. uji berpasangan antar-run (seed x fold)
    rows = []
    for proto in protocols:
        piv = runs[runs["protocol"] == proto].pivot_table(index=["seed", "fold"], columns="strategy",
                                                          values="macro_f1").dropna()
        base = "A0"
        if base in piv and len(piv) >= 5:
            ps, names = [], []
            for s in [x for x in strategies if x != base and x in piv]:
                d = piv[s] - piv[base]
                try:
                    p = float(stats.wilcoxon(d).pvalue)
                except ValueError:
                    p = float("nan")
                rows.append(dict(protocol=proto, test=f"Wilcoxon {s} vs A0", n_pairs=len(d),
                                 mean_diff=float(d.mean()), p=p))
                ps.append(1.0 if np.isnan(p) else p)
                names.append(len(rows) - 1)
            for j, pa in zip(names, holm(ps) if ps else []):
                rows[j]["p_holm"] = float(pa)
        main_cols = [s for s in ORDER if s in piv]
        if len(main_cols) >= 3 and len(piv) >= 5:
            stat, p = stats.friedmanchisquare(*[piv[s] for s in main_cols])
            rows.append(dict(protocol=proto, test=f"Friedman {'/'.join(main_cols)}", n_pairs=len(piv),
                             mean_diff=np.nan, p=float(p), p_holm=np.nan))
    pd.DataFrame(rows).to_csv(out / "paired_tests.csv", index=False)
    if rows:
        print("\n== Uji berpasangan antar-run ==")
        print(pd.DataFrame(rows).round(4).to_string(index=False))

    # ---- 3. cluster bootstrap pada prediksi gabungan
    n = len(manifest)
    y = manifest["cls"].map(CLASS_TO_ID).values.astype(np.int64)
    gcodes = pd.factorize(manifest["group"])[0]
    mask = (~manifest["label_conflict"].values).astype(np.float32) if args.mask_conflicts else None
    rng = np.random.default_rng(args.seed)
    W = cluster_weights(gcodes, args.B, rng, mask)
    w_point = (mask if mask is not None else np.ones(n, np.float32))[None, :]

    pooled = {}
    for proto in protocols:
        for s in strategies:
            lst = [pooled_preds(res_dir, proto, s, sd, cfg["k"], n) for sd in sorted(runs["seed"].unique())]
            lst = [p for p in lst if p is not None]
            if lst:
                pooled[(proto, s)] = lst
    if not pooled:
        print("\n[info] Prediksi lengkap per seed belum tersedia (semua fold harus selesai); bootstrap dilewati.")
        return
    est = {}
    for key, lst in pooled.items():
        est[key] = (float(np.mean([macro_f1_batch(w_point, y, yp)[0] for yp in lst])),
                    np.mean([macro_f1_batch(W, y, yp) for yp in lst], axis=0))

    brow = []
    for proto in protocols:
        names, ps, idxs = [], [], []
        for s in strategies:
            if (proto, s) not in est:
                continue
            pt, bt = est[(proto, s)]
            lo, hi = ci(bt)
            r = dict(protocol=proto, strategy=s, n_seeds=len(pooled[(proto, s)]), macro_f1=pt, ci_low=lo, ci_high=hi)
            if s != "A0" and (proto, "A0") in est:
                d = bt - est[(proto, "A0")][1]
                dlo, dhi = ci(d)
                r.update(diff_vs_A0=pt - est[(proto, "A0")][0], diff_ci_low=dlo, diff_ci_high=dhi, p_boot=boot_p(d))
                ps.append(r["p_boot"])
                idxs.append(len(brow))
            brow.append(r)
        for j, pa in zip(idxs, holm(ps) if ps else []):
            brow[j]["p_holm"] = float(pa)
    bdf = pd.DataFrame(brow)
    bdf.to_csv(out / "bootstrap_summary.csv", index=False)
    print("\n== Macro-F1 gabungan + CI 95% (cluster bootstrap per objek) ==")
    print(bdf.round(4).to_string(index=False))

    gap_rows, int_rows = [], []
    if "image" in protocols and "group" in protocols:
        for s in strategies:
            if ("image", s) in est and ("group", s) in est:
                d = est[("image", s)][1] - est[("group", s)][1]
                pt = est[("image", s)][0] - est[("group", s)][0]
                lo, hi = ci(d)
                gap_rows.append(dict(strategy=s, gap_image_minus_group=pt, ci_low=lo, ci_high=hi))
                if s != "A0" and all(k in est for k in (("image", "A0"), ("group", "A0"))):
                    di = (est[("group", s)][1] - est[("group", "A0")][1]) - (est[("image", s)][1] - est[("image", "A0")][1])
                    pti = (est[("group", s)][0] - est[("group", "A0")][0]) - (est[("image", s)][0] - est[("image", "A0")][0])
                    lo, hi = ci(di)
                    int_rows.append(dict(strategy=s, benefit_group_minus_image=pti, ci_low=lo, ci_high=hi, p_boot=boot_p(di)))
        pd.DataFrame(gap_rows).to_csv(out / "leakage_gap.csv", index=False)
        pd.DataFrame(int_rows).to_csv(out / "interaction.csv", index=False)
        print("\n== Leakage gap (image - group) ==")
        print(pd.DataFrame(gap_rows).round(4).to_string(index=False))
        if int_rows:
            print("\n== Interaksi: manfaat augmentation (group) - (image) ==")
            print(pd.DataFrame(int_rows).round(4).to_string(index=False))

    # ---- 4. F1 per kelas dari prediksi gabungan
    w1 = w_point[0]
    prow = []
    for (proto, s), lst in pooled.items():
        cm = sum(confusion(y, yp, weights=w1) for yp in lst)
        f1 = metrics_from_cm(cm)["per_class_f1"]
        prow.append(dict(protocol=proto, strategy=s, **{f"f1_{c}": f1[i] for i, c in enumerate(CLASSES)}))
    pd.DataFrame(prow).to_csv(out / "per_class_pooled.csv", index=False)
    print("\n== Per-class pooled F1 ==")
    print(pd.DataFrame(prow).round(4).to_string(index=False))

    # ---- 5. gambar
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2 if gap_rows else 1, figsize=(11 if gap_rows else 6, 4), squeeze=False)
    colors = {"image": "#C44E52", "group": "#4C72B0"}
    w = 0.38
    for j, proto in enumerate(protocols):
        sub = bdf[bdf["protocol"] == proto]
        x = np.array([strategies.index(s) for s in sub["strategy"]]) + (j - 0.5) * w
        ax[0, 0].bar(x, sub["macro_f1"], w, label=f"split per {'gambar' if proto == 'image' else 'objek'}",
                     color=colors[proto], yerr=[sub["macro_f1"] - sub["ci_low"], sub["ci_high"] - sub["macro_f1"]], capsize=3)
    ax[0, 0].set_xticks(range(len(strategies)), strategies, rotation=30)
    ax[0, 0].set_ylabel("Macro-F1 (gabungan fold, CI 95%)")
    ax[0, 0].set_ylim(max(0, bdf["ci_low"].min() - 0.05), 1.0)
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("Performa per strategi dan protokol")
    if gap_rows:
        g = pd.DataFrame(gap_rows)
        ax[0, 1].bar(g["strategy"], g["gap_image_minus_group"], color="#8172B2",
                     yerr=[g["gap_image_minus_group"] - g["ci_low"], g["ci_high"] - g["gap_image_minus_group"]], capsize=3)
        ax[0, 1].set_ylabel("Leakage gap (macro-F1 image - group)")
        ax[0, 1].set_title("Inflasi skor akibat split per gambar")
        ax[0, 1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "augmentation_performance_summary.png", dpi=200)
    plt.close(fig)

    gb = bdf[bdf["protocol"] == "group"]
    if len(gb):
        best = gb.sort_values("macro_f1").iloc[-1]["strategy"]
        cm = sum(confusion(y, yp, weights=w1) for yp in pooled[("group", best)])
        cmn = cm / cm.sum(axis=1, keepdims=True)
        fig, a = plt.subplots(figsize=(4.8, 4.2))
        im = a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks(range(N_CLASSES), CLASSES, rotation=30)
        a.set_yticks(range(N_CLASSES), CLASSES)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                a.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black")
        a.set_xlabel("Prediksi")
        a.set_ylabel("Label benar")
        a.set_title(f"Confusion matrix (split per objek, {best})")
        fig.colorbar(im, ax=a, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "best_group_confusion_matrix.png", dpi=200)
        plt.close(fig)

        r = runs[runs["protocol"] == "group"].sort_values("macro_f1").iloc[-1]
        h = load_json(res_dir / "runs" / f"{r['run_id']}.json")["history"]
        fig, a = plt.subplots(1, 2, figsize=(9, 3.5))
        for key, lab in (("loss", "train"), ("val_loss", "val")):
            a[0].plot(range(1, len(h[key]) + 1), h[key], label=lab)
        for key, lab in (("accuracy", "train"), ("val_accuracy", "val")):
            a[1].plot(range(1, len(h[key]) + 1), h[key], label=lab)
        for ax_, t in zip(a, ("Loss", "Accuracy")):
            ax_.axvline(int(r["epochs_warm"]) + 0.5, color="gray", ls="--", lw=1)
            ax_.set_xlabel("Epoch (garis putus: mulai fine-tuning)")
            ax_.set_title(f"{t} - {r['run_id']}")
            ax_.legend()
        fig.tight_layout()
        fig.savefig(out / "best_run_learning_curves.png", dpi=200)
        plt.close(fig)
    print(f"\n[selesai] keluaran di {out.resolve()}")


if __name__ == "__main__":
    main()
