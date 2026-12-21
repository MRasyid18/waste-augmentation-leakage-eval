# Reproducible Data Split Manifests

Place the three lightweight partition files exported from Kaggle Output (`/kaggle/working/waste_aug/`) into this folder before pushing to GitHub:

- `manifest.csv` — Master table of all 2,935 images with MD5 hashes, Union-Find merged object groups, duplicate/conflict flags, and fold assignments.
- `splits.json` — Exact `train`, `val`, and `test` index lists for all `(protocol, seed, fold)` partitions.
- `leakage_report.csv` — Automated zero-leakage assertion diagnostics across all 12 splits per protocol.

These files can also be regenerated deterministically from the Kaggle dataset (`muhammadshandyalll/dataset-sampah-penelitian`) by running:

```bash
python make_manifest.py --data_dir /kaggle/input/dataset-sampah-penelitian --out_dir ./manifests --k 4 --seeds 0 1 2 --val_frac 0.15
```
