"""
analysis_utils.py
Fungsi analisis (tanpa TensorFlow) untuk notebook 06: tes jalan pintas tingkat rendah,
statistik perhatian Grad-CAM, varian gambar untuk uji ketahanan, dan galeri overlay.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

SEED = 42

FEATURE_NAMES = ["r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
                 "sat_mean", "sat_std", "val_mean", "val_std",
                 "log_laplacian_var", "grad_x", "grad_y", "colorfulness"]


# ---------------- Tes jalan pintas tingkat rendah ----------------
def simple_features(path):
    """Statistik global gambar: warna, saturasi, kecerahan, ketajaman, kekayaan warna."""
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.float32) / 255.0
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    rg = a[..., 0] - a[..., 1]
    yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colorful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return [*a.mean((0, 1)), *a.std((0, 1)),
            hsv[..., 1].mean(), hsv[..., 1].std(), hsv[..., 2].mean(), hsv[..., 2].std(),
            float(np.log(lap.var() + 1e-8)), gx, gy, colorful]


def naive_cv_auc(splits, clean_dir, seed=SEED):
    """
    CV (fold yang sama dengan model) untuk Random Forest yang HANYA memakai statistik global gambar.
    Mengembalikan (AUC per fold, kepentingan fitur). AUC tinggi = ada perbedaan tingkat rendah yang mudah dipelajari.
    """
    dev = splits[splits.split == "dev"].reset_index(drop=True)
    X = np.array([simple_features(Path(clean_dir) / f) for f in dev.filename])
    y = (dev.label == "ai").astype(int).values
    aucs, imps = [], []
    for k in sorted(dev.fold.unique()):
        tr, va = (dev.fold != k).values, (dev.fold == k).values
        clf = RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1]))
        imps.append(clf.feature_importances_)
    importance = pd.Series(np.mean(imps, axis=0), index=FEATURE_NAMES).sort_values(ascending=False)
    return np.array(aucs), importance


# ---------------- Statistik perhatian Grad-CAM ----------------
def region_masks(size=224, border=0.125, band=0.12):
    b, t = int(size * border), int(size * band)
    border_mask = np.ones((size, size), dtype=bool)
    border_mask[b:size - b, b:size - b] = False
    tb = np.zeros((size, size), dtype=bool)
    tb[:t] = True
    tb[size - t:] = True
    return {"border": border_mask, "top_bottom": tb}


def attention_fractions(cams, border=0.125, band=0.12):
    """
    Porsi 'massa' peta panas yang jatuh di tepi gambar dan di pita atas+bawah.
    Bandingkan dengan luas area (nilai harapan bila perhatian merata), dikembalikan di `expected`.
    """
    masks = region_masks(cams.shape[1], border, band)
    flat = cams.reshape(len(cams), -1).astype(np.float64)
    tot = flat.sum(1) + 1e-8
    out = pd.DataFrame({
        "border_frac": (cams * masks["border"]).reshape(len(cams), -1).sum(1) / tot,
        "top_bottom_frac": (cams * masks["top_bottom"]).reshape(len(cams), -1).sum(1) / tot,
    })
    expected = {"border_frac": float(masks["border"].mean()), "top_bottom_frac": float(masks["top_bottom"].mean())}
    return out, expected


# ---------------- Varian gambar untuk uji ketahanan ----------------
def make_variants(filenames, src_dir, out_dir, kind, param):
    """
    kind="jpeg": simpan ulang dengan kualitas `param` (mis. 90, 75, 50)
    kind="resize": perkecil dengan skala `param` (mis. 0.5) lalu perbesar kembali
    kind="blur": Gaussian blur dengan radius `param`
    Semua hasil disimpan sebagai JPEG supaya pipeline tidak berubah.
    """
    assert kind in ("jpeg", "resize", "blur")
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in filenames:
        im = Image.open(src_dir / f).convert("RGB")
        if kind == "jpeg":
            im.save(out_dir / f, "JPEG", quality=int(param))
            continue
        if kind == "resize":
            w, h = im.size
            small = im.resize((max(8, int(w * param)), max(8, int(h * param))), Image.BILINEAR)
            im = small.resize((w, h), Image.BILINEAR)
        else:
            im = im.filter(ImageFilter.GaussianBlur(param))
        im.save(out_dir / f, "JPEG", quality=95)
    return out_dir


# ---------------- Galeri overlay ----------------
def overlay(raw, cam, blur_radius=0, alpha=0.45):
    base = Image.fromarray(np.clip(raw, 0, 255).astype("uint8"))
    if blur_radius and blur_radius > 0:
        base = base.filter(ImageFilter.GaussianBlur(blur_radius))
    base = np.asarray(base, dtype=np.float32) / 255.0
    heat = plt.get_cmap("jet")(np.clip(cam, 0, 1))[..., :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def plot_gallery(items, raws, cams, path, title, blur_radius=0, ncols=4, show=True):
    """items: DataFrame (filename, y, prob) sejajar dengan raws (N,H,W,3) dan cams (N,H,W)."""
    n = len(items)
    if n == 0:
        print(f"[lewati] {title}: tidak ada gambar")
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (_, r) in enumerate(items.reset_index(drop=True).iterrows()):
        ax = axes[i // ncols, i % ncols]
        ax.imshow(overlay(raws[i], cams[i], blur_radius))
        ax.set_title(f"{r.filename}  y={int(r.y)}  p={r.prob:.2f}", fontsize=7)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
