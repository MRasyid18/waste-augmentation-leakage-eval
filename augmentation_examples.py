"""Generate Figure 2: visual comparison of data augmentation strategies (A0-A3).

Applies the exact preprocessing (`letterbox_square` 224x224 from `common.py`) and
Keras in-graph augmentation layers (`STRATEGIES` and `augmentation_layers` from
`train.py`) to a representative sample image, producing a 4x4 grid showing the
original preprocessed image alongside three random realizations per strategy.

Example:
  python augmentation_examples.py \
      --data_dir /kaggle/input/dataset-sampah-penelitian \
      --out ./augmentation_strategy_examples.png \
      --dpi 300
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import IMG_EXT, IMG_SIZE, find_dataset_root, letterbox_square
from train import STRATEGIES, augmentation_layers

STRATEGY_LABELS = [
    ("A0", "A0: No augmentation"),
    ("A1", "A1: Geometric"),
    ("A2", "A2: Photometric"),
    ("A3", "A3: Combined"),
]


def pick_sample_image(data_dir: Path, image_path: str | None, target_class: str) -> Path:
    if image_path:
        p = Path(image_path)
        if not p.is_file():
            raise FileNotFoundError(f"Sample image not found: {p}")
        return p
    root = find_dataset_root(data_dir)
    cls_dir = root / target_class
    candidates = sorted(p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
    if not candidates:
        raise FileNotFoundError(f"No images found under {cls_dir}")
    return candidates[0]


def generate_grid(sample_path: Path, out_path: Path, n_samples: int = 3, seed: int = 42, dpi: int = 300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)

    with Image.open(sample_path) as im:
        base_img = np.asarray(letterbox_square(im, size=IMG_SIZE), dtype=np.float32)

    tensor = tf.expand_dims(tf.convert_to_tensor(base_img, dtype=tf.float32), axis=0)
    n_rows = len(STRATEGY_LABELS)
    n_cols = 1 + n_samples

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.4, n_rows * 2.3))
    col_titles = ["Original"] + [f"Sample {k}" for k in range(1, n_samples + 1)]

    for r_idx, (code, label) in enumerate(STRATEGY_LABELS):
        aug_layers = augmentation_layers(STRATEGIES[code], keras.layers)
        aug_model = keras.Sequential(aug_layers) if aug_layers else None

        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx == 0 or aug_model is None:
                vis = base_img
            else:
                vis = aug_model(tensor, training=True)[0].numpy()
            ax.imshow(np.clip(vis, 0, 255).astype(np.uint8))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold", labelpad=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path.resolve()} (source image: {sample_path}, dpi={dpi})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default=None, help="Dataset root directory (used if --image is omitted)")
    ap.add_argument("--image", default=None, help="Optional direct path to a single waste image")
    ap.add_argument("--cls", default="plastik", choices=["kaca", "kertas", "logam", "plastik"],
                    help="Target class when auto-selecting a sample image (default: plastik)")
    ap.add_argument("--n_samples", type=int, default=3, help="Number of random realizations per strategy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="./augmentation_strategy_examples.png")
    args = ap.parse_args()

    if not args.image and not args.data_dir:
        ap.error("Provide either --image or --data_dir.")

    sample_path = pick_sample_image(Path(args.data_dir) if args.data_dir else Path("."), args.image, args.cls)
    generate_grid(sample_path, Path(args.out), n_samples=args.n_samples, seed=args.seed, dpi=args.dpi)


if __name__ == "__main__":
    main()
