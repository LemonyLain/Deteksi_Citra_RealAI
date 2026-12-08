"""
data_pipeline.py
Pipeline data bersama untuk SEMUA model (CNN scratch, ResNet50, EfficientNet, dst.).
Pakai file yang sama di semua notebook training supaya perbandingan antar model adil.

Alur:  splits.csv -> baca JPEG 256x256 -> (train: random crop + augmentasi ringan |
       val/test: center crop) -> preprocess_input sesuai model -> batch.

Pemakaian di notebook training:
    import data_pipeline as dp
    splits = dp.load_splits()
    train_ds, val_ds, class_w = dp.get_datasets(splits, fold=0, model_key="resnet50")
"""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

# ---------------- Konfigurasi (boleh diubah lewat dp.NAMA = nilai) ----------------
SEED = 42
CLEAN_DIR = Path("dataset_clean")
SPLITS_PATH = "splits.csv"

SRC_SIZE = 256          # ukuran gambar di dataset_clean
IMG_SIZE = 224          # ukuran input model
BATCH_SIZE = 32

# "crop"   : train = random crop 224 dari 256, eval = center crop (tanpa interpolasi,
#            jejak halus gambar tidak terhapus)
# "resize" : semua gambar di-resize 256 -> 224 (bilinear, antialias)
EVAL_MODE = "crop"

# Augmentasi ringan, HANYA untuk data training. Sengaja tanpa blur, noise, atau kompresi JPEG.
AUG = {
    "flip": True,        # flip horizontal
    "rotation": 0.03,    # fraksi dari 360 derajat -> sekitar +/- 10.8 derajat
    "brightness": 0.1,   # +/- 10% dari rentang 0-255
}

LABEL_MAP = {"real": 0, "ai": 1}
CLASS_NAMES = ["real", "ai"]

# preprocess_input sesuai model pre-trained (input: float32 piksel 0-255, RGB)
PREPROCESS = {
    "cnn_scratch": lambda x: x / 255.0,
    "vgg16": keras.applications.vgg16.preprocess_input,
    "resnet50": keras.applications.resnet50.preprocess_input,
    "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
    # EfficientNet di Keras sudah punya layer rescaling di dalam model,
    # jadi preprocess_input-nya hanya meneruskan piksel 0-255 apa adanya.
    "efficientnet": keras.applications.efficientnet.preprocess_input,
}


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


# ---------------- Split ----------------
def load_splits(path=None, clean_dir=None):
    splits = pd.read_csv(path or SPLITS_PATH)
    clean_dir = Path(clean_dir or CLEAN_DIR)
    splits["path"] = splits.filename.map(lambda f: str(clean_dir / f))
    splits["y"] = splits.label.map(LABEL_MAP).astype("float32")
    return splits


def get_fold(splits, k):
    dev = splits[splits.split == "dev"]
    return dev[dev.fold != k], dev[dev.fold == k]          # train_df, val_df


def get_tests(splits):
    return (splits[splits.split == "test_main"],
            splits[splits.split == "test_cross"])


# ---------------- Augmentasi ----------------
def build_augmenter(cfg=None):
    cfg = AUG if cfg is None else cfg
    layers = []
    if cfg.get("flip"):
        layers.append(keras.layers.RandomFlip("horizontal", seed=SEED))
    if cfg.get("rotation"):
        layers.append(keras.layers.RandomRotation(
            cfg["rotation"], fill_mode="reflect", interpolation="bilinear", seed=SEED))
    if cfg.get("brightness"):
        layers.append(keras.layers.RandomBrightness(
            cfg["brightness"], value_range=(0, 255), seed=SEED))
    return keras.Sequential(layers, name="augment") if layers else None


# ---------------- Dataset ----------------
def _load(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.cast(img, tf.float32)                          # 0..255
    img.set_shape([SRC_SIZE, SRC_SIZE, 3])
    return img, label


def make_dataset(df, preprocess, training, batch_size=None, aug_cfg=None):
    """df harus punya kolom `path` dan `y`. Augmentasi hanya aktif bila training=True."""
    batch_size = batch_size or BATCH_SIZE
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.y.values.astype("float32")))
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    offset = (SRC_SIZE - IMG_SIZE) // 2

    def fit_size(img, y):
        if EVAL_MODE == "crop":
            if training:
                img = tf.image.random_crop(img, [IMG_SIZE, IMG_SIZE, 3], seed=SEED)
            else:
                img = tf.image.crop_to_bounding_box(img, offset, offset, IMG_SIZE, IMG_SIZE)
        else:
            img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE], method="bilinear", antialias=True)
        return img, y

    ds = ds.map(fit_size, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)

    if training:
        augmenter = build_augmenter(aug_cfg)
        if augmenter is not None:
            ds = ds.map(lambda x, y: (augmenter(x, training=True), y),
                        num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def class_weights(train_df):
    w = compute_class_weight("balanced", classes=np.array([0.0, 1.0]), y=train_df.y.values)
    return {0: float(w[0]), 1: float(w[1])}


def get_datasets(splits, fold, model_key, batch_size=None):
    """Mengembalikan (train_ds, val_ds, class_weight) untuk satu fold CV."""
    prep = PREPROCESS[model_key]
    train_df, val_df = get_fold(splits, fold)
    train_ds = make_dataset(train_df, prep, training=True, batch_size=batch_size)
    val_ds = make_dataset(val_df, prep, training=False, batch_size=batch_size)
    return train_ds, val_ds, class_weights(train_df)


def get_eval_datasets(splits, model_key, batch_size=None):
    """Dataset test utama dan test lintas-generator (None bila kosong)."""
    prep = PREPROCESS[model_key]
    main_df, cross_df = get_tests(splits)
    main_ds = make_dataset(main_df, prep, training=False, batch_size=batch_size) if len(main_df) else None
    cross_ds = make_dataset(cross_df, prep, training=False, batch_size=batch_size) if len(cross_df) else None
    return main_ds, cross_ds
