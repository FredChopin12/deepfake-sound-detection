# Deteksi Suara Deepfake

Proyek tugas mata kuliah **MATH6165049 – Deep Learning and Optimization Methods**
dengan judul *Comparative Deep Learning Model Development and Experimental Analysis*.

Proyek ini membandingkan tiga model untuk membedakan suara **asli** (*bona-fide*) dan
suara **palsu buatan AI** (*spoof*) pada dataset In-the-Wild:

| Model | Input | Ide singkat |
|---|---|---|
| **A – MelCNN** | Log-mel spectrogram (80 × 401) | CNN 2D yang "melihat" spektrogram seperti gambar |
| **B – AcousticMLP** | 142 fitur akustik (MFCC, formant, kualitas suara) | MLP pada fitur yang dirancang manual |
| **C – FusionNet** | Keduanya | Menggabungkan cabang A dan B sebelum klasifikasi |

---

## Daftar isi

1. [Dataset](#dataset)
2. [Persiapan lingkungan](#persiapan-lingkungan)
3. [Menjalankan pipeline](#menjalankan-pipeline)
4. [Hasil](#hasil)
5. [Struktur folder](#struktur-folder)
6. [Catatan penting](#catatan-penting)

---

## Dataset

Dataset yang dipakai: **In-the-Wild** (Müller dkk., 2022)
Sumber: https://huggingface.co/datasets/mueller91/In-The-Wild

| | |
|---|---|
| Jumlah klip | 31.779 file `.wav` |
| Label | 19.963 *bona-fide* (62,8%) dan 11.816 *spoof* (37,2%) |
| Penutur | 54 tokoh publik (menurut `meta.csv`) |
| File label | `meta.csv` dengan kolom `file`, `speaker`, `label` |

Setelah diunduh dan diekstrak, letakkan dataset seperti ini:

```
data/raw/release_in_the_wild/
├── meta.csv
├── 0.wav
├── 1.wav
└── ...
```

Kartu dataset di Hugging Face menyebut 58 penutur, tetapi `meta.csv` hanya berisi 54.
Proyek ini memakai angka dari `meta.csv`.

---

## Persiapan lingkungan

Proyek ini dibuat di Windows dengan Python dan GPU NVIDIA (CPU juga bisa, tetapi training lebih lambat).

1. Klik dua kali `setup_env.bat` untuk membuat virtual environment `.venv`.
2. Klik dua kali `install_libs.bat` untuk memasang PyTorch (versi GPU jika ada NVIDIA) dan
   semua library di `requirements.txt`. Versi lengkap yang terpasang dicatat di `requirements-lock.txt`.
3. Aktifkan environment setiap kali membuka terminal baru:

```powershell
.venv\Scripts\activate
```

---

## Menjalankan pipeline

Semua perintah dijalankan dari folder utama proyek, dengan `.venv` aktif.
Semua parameter (seed, ukuran spektrogram, learning rate, dll.) ada di
[`configs/config.yaml`](configs/config.yaml), jadi tidak ada angka yang ditulis langsung di kode.

| Tahap | Perintah | Hasil |
|---|---|---|
| **S1** Manifest & split | `python -m src.make_manifest` | `data/processed/manifest.csv`, `results/metrics/split_summary.json` |
| **S2** Cache log-mel | `python -m src.cache_mel` | Spektrogram di `data/processed/` (±2 GB) |
| **S3** Fitur akustik | `python -m src.extract_acoustic` | `data/processed/acoustic_features.csv` (±6 menit) |
| **S4** Training | `python -m src.train --model mel_cnn`<br>`python -m src.train --model acoustic_mlp`<br>`python -m src.train --model fusion` | Model di `models/`, riwayat training di `results/logs/` |
| **S5** Evaluasi | `python -m src.evaluate --all` | Metrik di `results/metrics/`, grafik di `results/figures/` |
| **S6** Penjelasan model | `python -m src.explain` | Grad-CAM, permutation importance, hasil per penutur |

Jalankan tahapnya berurutan, karena setiap tahap memakai hasil tahap sebelumnya.

**Eksperimen tambahan** (opsional):

```powershell
python -m src.train --model mel_cnn --seed 43
```

```powershell
python -m src.train --model acoustic_mlp --groups mfcc
```

- `--seed` mengulang training dengan seed lain untuk melihat seberapa stabil hasilnya.
- `--groups` melatih AcousticMLP hanya dengan sebagian kelompok fitur (`mfcc`, `fmt`, `vq`) untuk ablasi.

Setelah menjalankan eksperimen tambahan, ulangi `python -m src.evaluate --all` supaya tabel perbandingan diperbarui.

---

## Hasil

Angka di bawah adalah hasil pada **test set** (9 penutur yang tidak pernah dilihat model saat training).
Threshold keputusan diambil dari validation set. Tabel lengkapnya ada di
[`results/metrics/comparison.csv`](results/metrics/comparison.csv) dan
[`results/metrics/seed_summary.csv`](results/metrics/seed_summary.csv).

| Model | EER (seed 42) | AUC | F1-macro | EER rata-rata 3 seed |
|---|---|---|---|---|
| A – MelCNN | 0,83% | 0,9998 | 0,991 | 0,62% ± 0,18 |
| B – AcousticMLP | 1,90% | 0,9983 | 0,980 | 1,61% ± 0,36 |
| C – FusionNet | 0,77% | 0,9993 | 0,946 | 0,80% ± 0,37 |
| Pembanding: durasi saja | 41,75% | 0,622 | 0,600 | – |

**EER** (*Equal Error Rate*) adalah titik di mana tingkat salah terima sama dengan tingkat salah tolak.
Makin kecil, makin baik.

Grafik utama ada di `results/figures/`:

| File | Isi |
|---|---|
| `roc_test.png`, `det_test.png` | Kurva ROC dan DET ketiga model |
| `confusion_matrices.png` | Confusion matrix pada test set |
| `training_curves.png` | Loss dan EER validasi per epoch |
| `gradcam_*.png` | Bagian spektrogram yang diperhatikan MelCNN |
| `perm_importance.png` | Kelompok fitur akustik yang paling berpengaruh |
| `per_speaker.png` | Performa per penutur di test set |
| `mel_examples.png` | Contoh spektrogram asli dan palsu |

---

## Struktur folder

```
├── configs/config.yaml     Semua parameter eksperimen
├── src/                    Kode pipeline
│   ├── make_manifest.py      S1  daftar klip + split per penutur
│   ├── cache_mel.py          S2  log-mel spectrogram
│   ├── extract_acoustic.py   S3  142 fitur akustik
│   ├── datasets.py           Pemuat data untuk PyTorch
│   ├── models.py             Arsitektur MelCNN, AcousticMLP, FusionNet
│   ├── train.py              S4  training
│   ├── metrics.py            EER, bootstrap CI, uji McNemar
│   ├── evaluate.py           S5  evaluasi & grafik
│   ├── explain.py            S6  Grad-CAM, permutation importance, per penutur
│   └── audio.py, config.py, utils.py   Fungsi bantu
├── data/
│   ├── raw/                Dataset asli (tidak masuk git)
│   └── processed/          Manifest, cache spektrogram, fitur (tidak masuk git)
├── models/                 Checkpoint hasil training (tidak masuk git)
├── results/
│   ├── metrics/            Angka hasil evaluasi (.csv, .json)
│   ├── figures/            Grafik
│   └── logs/               Riwayat training dan log setiap tahap
├── notebooks/              Notebook eksplorasi
├── docs/                   PRD, catatan penggunaan AI, diagram
├── report/                 Laporan teknis
└── slides/                 Slide presentasi
```

---

## Catatan penting

- **Split berdasarkan penutur.** Penutur di test set tidak pernah muncul di train atau validation.
  Tanpa ini, model bisa saja belajar mengenali *orangnya* (misalnya "suara Obama hampir selalu asli"),
  bukan mendeteksi deepfake. Pembagiannya 70,6% / 14,6% / 14,9% klip, dengan selisih proporsi
  *spoof* antar-split maksimal 4,2 poin persen.
- **Durasi dibuat sama.** Setiap klip dipotong atau diulang menjadi tepat 4 detik, karena klip palsu
  rata-rata lebih panjang. Model "durasi saja" di tabel hasil menunjukkan seberapa jauh durasi bisa
  menebak label tanpa mendengar isi audionya.
- **Statistik normalisasi** hanya dihitung dari train set, supaya informasi test set tidak bocor.
- **Reproducible.** Seed diatur di `configs/config.yaml`, dan setiap run menyimpan konfigurasinya di
  `results/logs/{run}_config.json`.
- **Penggunaan AI** dicatat di [`docs/AI_USE_LOG.md`](docs/AI_USE_LOG.md).
