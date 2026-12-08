# Deteksi Citra Buatan AI vs Foto Asli

Tugas akhir UAS Analisis Data Image 2026, Universitas Padjadjaran.
Anggota kelompok: *(isi nama lengkap dan NPM)*

Klasifikasi biner **gambar buatan AI vs foto asli** dengan CNN buatan sendiri (baseline) dan tiga model pre-trained
(MobileNetV2, ResNet50, EfficientNetB0) dari Keras Applications, dibandingkan lewat 5-fold cross-validation,
dua tahap pelatihan (feature extraction dan fine-tuning), evaluasi test lintas-generator, Grad-CAM, dan uji ketahanan.

## Ringkasan hasil

| Model | CV ROC-AUC (rata-rata ± std) | CV F1 kelas AI |
|---|---|---|
| CNN buatan sendiri (baseline) | 0,779 ± 0,013 | 0,411 ± 0,024 |
| ResNet50, fine-tuning (terbaik) | 0,985 ± 0,008 | 0,842 ± 0,059 |

Pada test (ensemble 5 model fold, ambang dari CV), ResNet50 fine-tuning mencapai F1 kelas AI 0,863 dan ROC-AUC 0,958
pada `test_main`, serta ROC-AUC 0,989 pada `test_cross` (generator yang tidak dipakai saat training).
Tabel lengkap ada di folder `results/` dan di paper.

**Keterbatasan utama:** kedua kelas berasal dari kumpulan yang berbeda, dan statistik global gambar saja (warna, kecerahan,
ketajaman) sudah mencapai ROC-AUC 0,87. Jadi hasil ini belum membuktikan deteksi jejak khas generator AI secara umum.
Selain itu, format AVIF hanya muncul di kelas AI, sumber AI didominasi `unknown`, dan `test_cross` hanya berisi 21 gambar AI.

## Struktur repositori

```
README.md
requirements.txt
data_pipeline.py          pipeline tf.data bersama (crop, augmentasi, preprocessing, bobot kelas)
eval_utils.py             metrik, bootstrap, ambang dari CV, siklus kompresi AVIF
analysis_utils.py         tes jalan pintas, statistik Grad-CAM, varian gambar, galeri
01_audit_dataset.ipynb    audit data, tes kebocoran, pembuangan watermark, standardisasi
02_split_data.ipynb       pembagian data (grup, holdout generator, 5-fold) -> splits.csv
03_pipeline_check.ipynb   pemeriksaan pipeline data
04_train_baseline.ipynb   CNN baseline, 5-fold
05_train_pretrained.ipynb model pre-trained, 5-fold, evaluasi test, uji siklus AVIF
06_gradcam_analysis.ipynb analisis kesalahan, Grad-CAM, uji ketahanan
splits.csv                hasil pembagian data (dipakai semua model)
metadata_clean.csv        metadata gambar setelah standardisasi
results/                  tabel dan grafik hasil
```

## Data

Dataset **tidak disertakan** karena alasan hak cipta dan sebagian isinya sensitif. Struktur yang dibutuhkan notebook 01:

```
dataset_raw/
  asli/                 750 foto asli
  ai/
    generatorA/         watermark di bagian bawah
    generatorB/         watermark di bagian bawah
    generatorC/         watermark di bagian atas
    unknown/            tanpa watermark / generator tidak jelas
```

Setelah notebook 01, gambar disimpan di `dataset_clean/` (JPEG 256x256, nama diacak). Jumlah gambar setelah standardisasi:
750 foto asli dan 149 gambar AI. `generatorC` disisihkan penuh sebagai `test_cross`.
Pita atas dan bawah gambar dibuang dari **semua** gambar (asli dan AI) untuk menghilangkan watermark. Nilainya diatur lewat
`CROP_TOP` dan `CROP_BOTTOM` (awal 0,12).

## Lingkungan

- Python 3.10 atau lebih baru, TensorFlow 2.16 atau lebih baru (Keras 3). Diuji di Windows, CPU, Python 3.14.
- `pip install -r requirements.txt`
- Membaca file AVIF membutuhkan Pillow 11.3 atau lebih baru (`pip install -U pillow`). Alternatifnya `pip install pillow-heif`.
- GPU sangat dianjurkan untuk notebook 05 (ResNet50 dan EfficientNet lambat di CPU).

## Urutan menjalankan

Jalankan notebook **berurutan**, masing-masing dengan Restart dan Run All, dari folder yang berisi file `.py` dan data.

| Notebook | Fungsi | Keluaran utama | Perkiraan waktu (CPU) |
|---|---|---|---|
| 01 | audit, tes kebocoran, hapus watermark, standardisasi | `dataset_clean/`, `metadata_clean.csv` | menit |
| 02 | split data | `splits.csv` | detik |
| 03 | cek pipeline | (pemeriksaan saja) | detik |
| 04 | baseline CNN 5-fold | `results/baseline_*`, `models/baseline_*` | sekitar 11 menit |
| 05 | MobileNetV2, ResNet50, EfficientNetB0, evaluasi test | `results/pretrained_*`, `results/final_test_*`, `results/avif_roundtrip_test.csv` | beberapa jam |
| 06 | analisis kesalahan, Grad-CAM, ketahanan | `results/error_list_*`, `results/gradcam_*`, `results/robustness_*` | sekitar 10 menit |

Pengaturan penting di sel konfigurasi:
- `QUICK_TEST` (notebook 04 dan 05): `True` hanya menguji kode dengan 1 fold dan beberapa epoch. Ubah ke `False` untuk hasil sebenarnya.
- `RUN_FINAL_TEST` (notebook 05): evaluasi test hanya boleh dijalankan **sekali**, setelah konfigurasi final.
- Notebook 05 bisa dilanjutkan (resume): hasil tiap (model, fold) disimpan di `results/cv_parts/`, dan fold yang sudah selesai dilewati.
- Setiap kali nilai di sel konfigurasi notebook 02 diubah, jalankan ulang seluruh notebook dari atas.

## Peta metodologi ke kode

| Bagian metode | Dikerjakan di |
|---|---|
| Pengumpulan dan audit data, tes kebocoran | 01 |
| Penanganan watermark dan standardisasi gambar | 01 |
| Pembagian data (grup gambar mirip, holdout generator, 5-fold) | 02 |
| Pipeline, augmentasi, normalisasi, bobot kelas | `data_pipeline.py`, 03 |
| Model baseline | 04 |
| Model pre-trained, feature extraction dan fine-tuning | 05 |
| Evaluasi (F1, ROC-AUC, PR-AUC, bootstrap), ensemble 5 fold | 05, `eval_utils.py` |
| Analisis kesalahan, Grad-CAM, ketahanan | 06, `analysis_utils.py` |

## Reprodusibilitas

- Seed tetap 42 (Python, NumPy, TensorFlow) untuk semua model.
- Seluruh model memakai `splits.csv` yang sama. Jangan dibuat ulang setelah training dimulai.
- Ambang keputusan tiap model dihitung dari prediksi CV, bukan dari test.
- Hasil bisa sedikit berbeda antar mesin karena operasi non-deterministik pada TensorFlow, terutama di GPU.

## Menjalankan di Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/<folder-proyek>      # berisi notebook, file .py, dan dataset_raw/
!pip install -q -U pillow
```

Restart runtime setelah memperbarui Pillow, lalu jalankan notebook seperti biasa.

## Catatan etika

Sebagian gambar bersifat sensitif. Repositori ini tidak memuat gambar mentah, dan galeri Grad-CAM yang memuat gambar asli
tidak disertakan. Hanya tabel, grafik, dan peta panas rata-rata yang dibagikan.
