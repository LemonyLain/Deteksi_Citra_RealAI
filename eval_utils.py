"""
eval_utils.py
Fungsi evaluasi bersama (tanpa TensorFlow) untuk notebook 04, 05, dan seterusnya.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score)

SEED = 42


def compute_metrics(y, prob, thr=0.5):
    """Metrik klasifikasi biner (kelas AI = 1). ROC/PR-AUC bernilai NaN bila y hanya satu kelas."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob).ravel()
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    out = dict(acc=accuracy_score(y, pred), precision_ai=p[0], recall_ai=r[0], f1_ai=f1[0],
               tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
               acc_majority=max(np.mean(y), 1 - np.mean(y)))
    if len(set(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, prob)
        out["pr_auc"] = average_precision_score(y, prob)
    else:
        out["roc_auc"] = out["pr_auc"] = np.nan
    return out


def bootstrap_ci(y, prob, fn, n=1000, seed=SEED):
    """Interval kepercayaan 95% (persentil) lewat bootstrap per gambar (sedikit optimistis)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob).ravel()
    vals = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y))
        if len(set(y[b])) < 2:
            continue
        vals.append(fn(y[b], prob[b]))
    return np.percentile(vals, [2.5, 97.5])


def best_f1_threshold(y, prob):
    """Ambang yang memaksimalkan F1 kelas AI. Hitung HANYA dari prediksi CV (out-of-fold), bukan dari test."""
    p, r, t = precision_recall_curve(np.asarray(y).astype(int), np.asarray(prob).ravel())
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(t[int(np.argmax(f1[:-1]))])


def attach_meta(df, meta_path="metadata_clean.csv"):
    """Tambahkan kolom source, orig_path, dan avif (True bila file aslinya AVIF) berdasarkan filename."""
    meta = pd.read_csv(meta_path)[["filename", "source", "orig_path"]]
    out = df.merge(meta, on="filename", how="left")
    out["avif"] = out.orig_path.fillna("").str.lower().str.endswith(".avif")
    return out


def roundtrip_copies(filenames, src_dir, out_dir, mode, avif_quality=60, jpeg_quality=95):
    """
    Buat salinan gambar yang dikompresi ulang, tetap disimpan sebagai JPEG supaya pipeline tidak berubah.
      mode="avif": encode ke AVIF lalu decode, lalu simpan JPEG  (uji kerentanan terhadap jejak AVIF)
      mode="jpeg": hanya simpan ulang sebagai JPEG               (kontrol: efek simpan-ulang tanpa AVIF)
    """
    assert mode in ("avif", "jpeg")
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in filenames:
        im = Image.open(src_dir / f).convert("RGB")
        if mode == "avif":
            buf = io.BytesIO()
            try:
                im.save(buf, "AVIF", quality=avif_quality)
            except Exception as e:
                raise RuntimeError(
                    "Pillow tidak bisa MENYIMPAN AVIF. Jalankan `pip install -U pillow` "
                    "(atau `pip install pillow-heif` lalu register_heif_opener()), restart kernel, ulangi.") from e
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        im.save(out_dir / f, "JPEG", quality=jpeg_quality)
    return out_dir
