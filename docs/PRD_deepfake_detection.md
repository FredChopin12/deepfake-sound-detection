# PRD – Deteksi Suara Deepfake (AOL Deep Learning)

> **Untuk:** Claude Code (implementasi) dan Nicholas Vincent Effendi (pemilik proyek, harus paham setiap langkah).
> **Mata kuliah:** MATH6165049 – Deep Learning and Optimization Methods
> **Repo lokal:** `E:\Python_Project\Deep Learning\Deepfake Sound` (Windows, VS Code, Git → GitHub `FredChopin12/deepfake-sound-detection`)
>
> ⚠️ **Batasan penggunaan AI:** dosen mengizinkan AI untuk **kode**. **Laporan dan presentasi tidak boleh dibuat oleh AI.** Claude Code **tidak boleh** menulis isi laporan (`report/`) atau slide (`slides/`). Claude Code hanya membuat kode, menjalankan eksperimen, dan menyimpan angka atau grafik hasil. Interpretasi dan penulisan dilakukan oleh pemilik proyek. Semua penggunaan AI dicatat di `docs/AI_USE_LOG.md`.

---

## 0. Ringkasan satu paragraf

Proyek ini membangun dan **membandingkan beberapa model deep learning** untuk membedakan suara manusia asli (*bona-fide*) dan suara buatan AI (*spoof*) pada dataset **In-the-Wild**. Model pertama (**baseline**) memakai **mel spectrogram + CNN**. Model kedua memakai **fitur akustik** yang direkomendasikan dosen (**MFCC, formant, dan fitur kualitas suara ala COVAREP**: F0, jitter, shimmer, HNR) dengan **MLP**. Model ketiga **menggabungkan keduanya** (*fusion*). Ketiga model dilatih dan diuji dengan cara yang sama, lalu dibandingkan dengan **EER, ROC-AUC, F1, dan akurasi**. Hasilnya dianalisis, termasuk *apa yang dilihat model* (Grad-CAM dan permutation importance).

---

## 1. Konteks & tujuan

### 1.1 Masalah
Penipuan dengan **kloning suara AI** semakin sering terjadi, misalnya penipu meniru suara anggota keluarga lewat telepon. Detektor yang bagus di dataset laboratorium sering gagal di data dunia nyata (Müller et al., 2022). Karena itu proyek ini memakai data yang diambil dari internet.

### 1.2 Pertanyaan penelitian
1. Seberapa baik **baseline mel spectrogram + CNN** mendeteksi deepfake pada **penutur yang tidak pernah dilihat** saat training?
2. Apakah **fitur akustik** (MFCC, formant, kualitas suara) sendirian bisa menyaingi CNN?
3. Apakah **menggabungkan** keduanya (fusion) meningkatkan performa?
4. Fitur atau bagian spektrum apa yang paling dipakai model untuk memutuskan?

### 1.3 Tujuan yang terukur
- Ketiga model berjalan end-to-end dan **reproducible** (seed tetap, config tersimpan).
- Setiap model punya EER, ROC-AUC, F1-macro, akurasi, dan confusion matrix pada **test set dengan penutur yang tidak dilihat**.
- Ada perbandingan statistik antar model (bootstrap CI dan uji McNemar).
- Semua angka dan grafik tersimpan di `results/` untuk dipakai pemilik proyek di laporan.

### 1.4 Di luar cakupan
- Membuat laporan atau slide (dikerjakan pemilik proyek, tanpa AI).
- Deteksi real-time atau aplikasi web.
- Data selain In-the-Wild.

---

## 2. Dataset: fakta yang sudah dicek

| Item | Nilai |
|---|---|
| Nama | In-the-Wild (Müller et al., 2022), Hugging Face `mueller91/In-The-Wild` |
| Lisensi | CC BY-SA 4.0 (wajib sitasi) |
| Lokasi | `data/raw/release_in_the_wild/` |
| File label | `meta.csv` dengan kolom `file, speaker, label` |
| Jumlah klip | **31.779** file `.wav` |
| Label | `bona-fide` **19.963 (62,8%)**, `spoof` **11.816 (37,2%)** |
| Penutur | **54** (semua punya klip asli **dan** palsu) |
| Format audio | WAV **float32 (format tag 3)**, **mono**, **16.000 Hz** |
| Durasi (sampel 800 file) | asli: median **3,0 s** (p5 1,3 s, p95 8,5 s); palsu: median **4,2 s** (p5 1,4 s, p95 14,9 s) |
| Lain-lain | `attribution.txt` (kredit "VocalSynthesis"), zip asli `data/raw/release_in_the_wild.zip` |

> Catatan: kartu dataset menyebut 58 penutur, tetapi `meta.csv` berisi 54. Pakai angka dari `meta.csv`, dan sebutkan perbedaan ini di laporan.

### 2.1 Dua jebakan "jalan pintas" yang wajib ditangani

1. **Durasi bocor ke label.** Klip palsu rata-rata lebih panjang. Kalau model menerima audio dengan panjang asli, atau dipadding nol, model bisa belajar "panjang = palsu" tanpa benar-benar mendengar artefak deepfake.
   → **Solusi:** semua klip dipotong atau diisi ke **panjang tetap 4 detik**, dan klip pendek diisi dengan **mengulang audionya sendiri (repeat-pad)**, bukan dengan nol. Selain itu dibuat **sanity check**: classifier yang hanya memakai durasi. Akurasinya dicatat sebagai pembanding "seberapa besar kebocoran durasi".
2. **Penutur bocor ke label.** Beberapa penutur hampir semuanya asli (Barack Obama: 3.302 asli vs 334 palsu; Donald Trump: 3.268 vs 155). Kalau penutur yang sama ada di train dan test, model bisa belajar "ini suara Obama → asli".
   → **Solusi:** pembagian data **berdasarkan penutur** (*speaker-disjoint*), sehingga penutur di test set **tidak pernah muncul** di train atau validation.

---

## 3. Alur besar (pipeline)

```
meta.csv + .wav
   │
   ├─(S1) Manifest + split per penutur ──────────► data/processed/manifest.csv
   │
   ├─(S2) Potong/isi 4 s → log-mel spectrogram ─► data/processed/mel_{train,val,test}.npy (+ mel_stats.json)
   │
   ├─(S3) Fitur akustik (MFCC, formant, VQ) ────► data/processed/acoustic_features.csv
   │
   ├─(S4) Training 3 model (sama-sama di GPU) ──► models/*.pt, results/logs/*_history.csv
   │        A. MelCNN (baseline)
   │        B. AcousticMLP
   │        C. FusionNet (A + B)
   │
   ├─(S5) Evaluasi di test set ─────────────────► results/metrics/*.json, results/figures/*.png
   │
   └─(S6) Penjelasan model (Grad-CAM, permutation importance, per-speaker) ► results/figures/
```

Setiap tahap adalah **satu script terpisah** yang membaca output tahap sebelumnya. Kalau satu tahap diubah, tahap sebelumnya tidak perlu diulang.

---

## 4. Spesifikasi per tahap

### S1 – Manifest & pembagian data (`src/make_manifest.py`)
**Apa:** membuat satu tabel berisi semua klip, label angka, durasi, dan split.
- Kolom output: `file, path, speaker, label, y, duration_s, split`.
- `y = 1` untuk **spoof** (kelas positif = yang ingin dideteksi), `y = 0` untuk bona-fide.
- Durasi dibaca dari header WAV (tanpa memuat audio penuh).
- **Split speaker-disjoint**, target kira-kira **70% / 15% / 15%** jumlah klip (train/val/test):
  - penutur diacak dengan `seed=42`, lalu dibagi secara greedy sampai proporsi klip mendekati target;
  - ulangi beberapa seed kandidat dan pilih split yang **proporsi spoof**-nya paling mirip di ketiga split (selisih ≤ 5 poin persen);
  - **assert**: tidak ada penutur yang muncul di lebih dari satu split.
- Cetak dan simpan ringkasan `results/metrics/split_summary.json`: jumlah klip, jumlah penutur, dan % spoof per split, serta daftar penutur per split.

**Kenapa:** model harus diuji pada penutur yang **belum pernah didengar**, karena itulah kondisi nyata penipuan telepon.

**Kriteria selesai:** manifest berisi 31.779 baris, tidak ada penutur tumpang tindih, dan ringkasan split tersimpan.

### S2 – Mel spectrogram (`src/cache_mel.py`)
**Apa:** mengubah setiap klip menjadi "gambar" frekuensi × waktu yang seragam.
1. Muat audio dengan `soundfile` (float32, 16 kHz, mono). Kalau ternyata ada sample rate lain, resample ke 16 kHz.
2. **Panjang tetap 4,0 s = 64.000 sampel:**
   - lebih panjang → ambil **4 s di tengah** klip (deterministik);
   - lebih pendek → **repeat-pad** (ulang audionya) sampai 4 s.
3. **Log-mel spectrogram** (`torchaudio.transforms.MelSpectrogram`, di GPU kalau ada):
   `n_fft=512` (32 ms), `win_length=400` (25 ms), `hop_length=160` (10 ms), `n_mels=80`, `f_min=20`, `f_max=8000`, lalu `AmplitudeToDB` (power, `top_db=80`).
   → bentuk **80 × 401** per klip.
4. Simpan sebagai **float16** dalam satu file `.npy` per split (memmap), dengan urutan sama dengan manifest. Perkiraan ukuran total ±2 GB.
5. Hitung **mean dan std per frekuensi dari TRAIN saja**, simpan di `mel_stats.json`. Normalisasi dilakukan saat training (val/test memakai statistik train → tidak ada kebocoran data).

**Kenapa parameter ini:** 25 ms / 10 ms adalah ukuran frame standar untuk suara manusia. 80 mel band dengan `f_max=8000` menutup seluruh rentang frekuensi audio 16 kHz (Nyquist = 8 kHz). Paper Bajwa et al. (2025) memakai n_fft 2048, hop 512, dan 175 mel, tetapi sample rate mereka tidak dilaporkan. Untuk 16 kHz, parameter di atas lebih umum. Sebutkan perbedaan ini di laporan.

**Kriteria selesai:** 3 file `.npy` dengan bentuk `(N_split, 80, 401)`, tidak ada NaN, dan contoh 4 spectrogram (2 asli, 2 palsu) tersimpan di `results/figures/mel_examples.png`.

### S3 – Fitur akustik (`src/extract_acoustic.py`)
**Apa:** satu **vektor angka per klip** yang menggambarkan ciri suara, sesuai rekomendasi dosen.
- Segmen audio: **4 s tengah** klip (sama seperti S2), tapi **tanpa repeat-pad**. Klip yang lebih pendek dipakai apa adanya, karena mengulang audio akan merusak pengukuran jitter dan formant.
- **Grup 1 – MFCC** (`librosa`): 20 MFCC + delta + delta-delta → **mean & std** tiap koefisien = **120 fitur**.
  Menangkap bentuk spektrum dan timbre (bentuk saluran suara).
- **Grup 2 – Formant** (`parselmouth` / Praat, metode Burg, `max_number_of_formants=5`, `maximum_formant=5500`, `time_step=0.01`): F1, F2, F3 → **mean, std, median** pada frame bersuara, plus bandwidth B1–B3 mean = **12 fitur**.
  Menangkap resonansi saluran suara. Suara sintetis bisa punya lintasan formant yang tidak wajar.
- **Grup 3 – Kualitas suara & prosodi, "ala COVAREP"** (`parselmouth`, pitch 75–500 Hz): F0 mean/std/min/max, proporsi frame bersuara, jitter (local, rap), shimmer (local, apq3), HNR mean = **10 fitur**.
  Menangkap getaran pita suara. Suara asli punya ketidakteraturan alami yang khas.
  *Catatan:* COVAREP asli adalah toolbox Matlab/Octave. Proyek ini memakai padanan Python lewat Praat (parselmouth). Tulis ini di laporan.
- **Total 142 fitur.** Simpan di `acoustic_features.csv` (kolom `file` + 142 fitur, nama kolom diawali `mfcc_`, `fmt_`, `vq_` supaya grupnya jelas).
- Nilai kosong (misalnya klip tanpa frame bersuara) dibiarkan NaN di CSV. Imputasi (median TRAIN) dan standardisasi (`StandardScaler` fit di TRAIN) dilakukan saat training.
- Jalankan paralel dengan `joblib` (n_jobs = jumlah core − 1), dengan progress bar `tqdm`, dan bisa **dilanjutkan** kalau terhenti (lewati file yang sudah ada di CSV parsial).

**Kriteria selesai:** CSV berisi 31.779 baris × 143 kolom, persentase NaN per kolom dilaporkan, dan waktu ekstraksi dicatat.

### S4 – Model & training (`src/models.py`, `src/train.py`)

#### Model A – MelCNN (baseline)
Input `1 × 80 × 401` (log-mel ternormalisasi).
4 blok `Conv2d(3×3) → BatchNorm → ReLU → MaxPool(2)` dengan filter 32 → 64 → 128 → 256 → `AdaptiveAvgPool` (global) → `Dropout(0.3)` → `Linear(256, 1)`. Sekitar 0,4 juta parameter.
Augmentasi saat training saja: **SpecAugment** ringan (`FrequencyMasking(15)`, `TimeMasking(40)`, masing-masing 1×).
**Ide:** CNN membaca spectrogram seperti gambar dan mencari pola lokal (artefak) di frekuensi dan waktu.

#### Model B – AcousticMLP
Input 142 fitur (imputasi + standardisasi).
`Linear(142,256) → BatchNorm → ReLU → Dropout(0.3) → Linear(256,128) → BatchNorm → ReLU → Dropout(0.3) → Linear(128,1)`.
**Ide:** model sederhana di atas fitur yang dirancang manusia berdasarkan ilmu fonetik.

#### Model C – FusionNet
Dua cabang: **cabang CNN** (sama dengan Model A sampai global pooling → vektor 256) dan **cabang MLP** (sama dengan Model B sampai vektor 128) → **concat (384)** → `Linear(384,128) → ReLU → Dropout(0.3) → Linear(128,1)`. Dilatih end-to-end.
**Ide:** CNN belajar pola otomatis dan fitur akustik memberi pengetahuan fonetik. Apakah keduanya saling melengkapi?

#### Pengaturan training (sama untuk semua model)
| Item | Nilai |
|---|---|
| Loss | `BCEWithLogitsLoss(pos_weight = n_bona / n_spoof dari TRAIN)` untuk menyeimbangkan kelas |
| Optimizer | AdamW, lr `1e-3`, weight decay `1e-4` |
| Scheduler | `ReduceLROnPlateau` (factor 0,5, patience 2) pada val EER |
| Batch | 64 |
| Epoch | maks 30, **early stopping** patience 5 pada **val EER**; simpan bobot terbaik |
| Presisi | mixed precision (`torch.autocast` + `GradScaler`) di GPU |
| Seed | 42 (random, numpy, torch, cudnn deterministic) |
| DataLoader | `num_workers=0` di Windows (data dari memmap sudah cepat) |

Setiap epoch dicatat ke `results/logs/{model}_history.csv`: `epoch, train_loss, val_loss, val_eer, val_auc, val_f1, lr, time_s`. Konfigurasi lengkap disimpan sebagai `results/logs/{model}_config.json`.

**Opsional (kalau waktu cukup):** ulangi setiap model dengan 3 seed (42, 43, 44) dan laporkan mean ± std.

### S5 – Evaluasi (`src/evaluate.py`)
Untuk setiap model, pada **test set** (penutur tidak dikenal):
- **EER** (*Equal Error Rate*, metrik utama di riset anti-spoofing): titik ketika false acceptance = false rejection. Makin kecil makin baik.
- **ROC-AUC**, **F1-macro**, **akurasi**, **balanced accuracy**, **confusion matrix**.
- Threshold untuk F1/akurasi/confusion matrix = **threshold EER dari VALIDATION** (bukan dari test).
- **Bootstrap 95% CI** (1.000 resample) untuk EER dan AUC.
- **Uji McNemar** antar pasangan model (A vs B, A vs C, B vs C).
- Grafik: ROC (3 model dalam 1 plot), DET curve, confusion matrix, kurva training (loss & val EER per epoch).
- **Sanity check durasi:** logistic regression dengan input durasi asli saja, dilatih di train dan diuji di test. Laporkan AUC-nya sebagai "seberapa jauh durasi saja bisa menebak label".
- Simpan `results/metrics/{model}_test.json` dan `results/metrics/comparison.csv` (satu baris per model).

### S6 – Penjelasan model (`src/explain.py`)
- **Grad-CAM** untuk MelCNN pada blok konvolusi terakhir: 4 contoh benar (2 asli, 2 palsu) dan 4 contoh salah, ditumpuk di atas spectrogram → `results/figures/gradcam_*.png`.
- **Permutation importance per grup fitur** (MFCC / formant / kualitas suara) dan per fitur (top 15) untuk AcousticMLP, diukur sebagai penurunan AUC di test → `results/figures/perm_importance.png`.
- **Performa per penutur** di test set (EER/akurasi per speaker, dengan jumlah klipnya) → `results/metrics/per_speaker.csv`.
- **Opsional – ablasi grup fitur:** latih AcousticMLP dengan MFCC saja, formant saja, kualitas suara saja, dan ketiganya. Ini langsung menjawab pertanyaan "fitur rekomendasi dosen mana yang paling berguna".

---

## 5. Struktur kode

```
Deepfake Sound/
├── configs/config.yaml          # semua parameter di satu tempat (path, mel, split, training)
├── src/
│   ├── __init__.py
│   ├── config.py                # baca config.yaml
│   ├── utils.py                 # set_seed, logging, timer, path helper
│   ├── audio.py                 # load wav, crop tengah, repeat-pad
│   ├── make_manifest.py         # S1
│   ├── cache_mel.py             # S2
│   ├── extract_acoustic.py      # S3
│   ├── datasets.py              # Dataset untuk mel / acoustic / fusion
│   ├── models.py                # MelCNN, AcousticMLP, FusionNet
│   ├── metrics.py               # EER, bootstrap CI, McNemar
│   ├── train.py                 # S4  (python -m src.train --model mel_cnn)
│   ├── evaluate.py              # S5
│   └── explain.py               # S6
├── notebooks/
│   ├── 01_eda.ipynb             # eksplorasi data (dikerjakan & dipahami pemilik proyek)
│   └── 02_results.ipynb         # memuat results/ untuk tabel & grafik laporan
├── data/raw/ , data/processed/  # TIDAK di-commit
├── models/                      # checkpoint .pt, TIDAK di-commit
├── results/{logs,metrics,figures}/
└── docs/  (PRD ini, AI_USE_LOG.md, diagram)
```

Urutan menjalankan (terminal VS Code, `.venv` aktif, dari root proyek):
```
python -m src.make_manifest
python -m src.cache_mel
python -m src.extract_acoustic
python -m src.train --model mel_cnn
python -m src.train --model acoustic_mlp
python -m src.train --model fusion
python -m src.evaluate --all
python -m src.explain
```

### Aturan implementasi untuk Claude Code
- Python 3.12, **PyTorch (GPU, CUDA 13)** + torchaudio, librosa, soundfile, praat-parselmouth, scikit-learn, pandas, numpy, matplotlib, seaborn, tqdm, joblib. Semua sudah terpasang di `.venv`, jadi jangan ganti versi.
- **Cek dulu `import torchaudio`.** Di `.venv` terpasang torch 2.14.1 tapi torchaudio 2.11.0. Kalau import gagal atau versinya tidak cocok, jangan bongkar instalasi torch. Buat mel spectrogram dengan `torch.stft` + filter bank mel dari `librosa.filters.mel` (hasilnya setara), dan buat SpecAugment dengan masking manual.
- **Windows:** pakai `pathlib`, `if __name__ == "__main__":` di setiap script, `num_workers=0`, dan jangan hardcode `/`.
- Kode **sederhana dan mudah dibaca**: fungsi pendek, komentar singkat dalam bahasa Inggris yang menjelaskan *kenapa*, tanpa abstraksi berlebihan. Pemilik proyek harus bisa menjelaskan setiap baris.
- Semua parameter dibaca dari `configs/config.yaml`, tidak ada angka ajaib yang tersebar.
- Setiap script mencetak ringkasan di akhir (jumlah data, waktu, path output).
- **Jangan** commit `data/`, `models/`, atau file besar. Commit kode dan `results/` (kecil) setelah setiap tahap selesai dengan pesan yang jelas.
- **Jangan** menulis isi `report/` atau `slides/`.
- Tambahkan entri di `docs/AI_USE_LOG.md` setiap selesai satu tahap (tanggal, tahap, apa yang dibuat AI).

---

## 6. Sumber daya & perkiraan waktu

| Tahap | Perkiraan | Catatan |
|---|---|---|
| S1 manifest | < 2 menit | baca header WAV saja |
| S2 mel cache | 10–20 menit | I/O 8,7 GB audio; GPU untuk mel |
| S3 fitur akustik | 30–90 menit | parselmouth paling lambat; paralel CPU; bisa dilanjutkan |
| S4 training | ±5–20 menit per model (GPU) | MLP < 2 menit |
| S5–S6 | < 10 menit | |

**Disk:** drive E: tinggal ±4,7 GB. Cache mel ±2 GB + fitur < 50 MB, jadi muat tapi mepet. **Sangat disarankan menghapus `data/raw/release_in_the_wild.zip` (8,2 GB)** karena isinya sudah diekstrak dan dicek utuh.

---

## 7. Risiko & mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Durasi bocor ke label | Hasil terlalu bagus tapi palsu | Panjang tetap 4 s + repeat-pad, sanity check durasi |
| Penutur bocor | Model mengenali orang, bukan deepfake | Split speaker-disjoint + assert |
| Penutur sangat timpang (Obama, Trump) | Satu split didominasi 1 orang | Pilih seed split dengan proporsi seimbang; laporkan per-speaker |
| Kelas tidak seimbang (63/37) | Akurasi menyesatkan | EER, AUC, F1-macro, balanced accuracy; `pos_weight` |
| Fitur akustik NaN | Training gagal | Imputasi median TRAIN; laporkan % NaN |
| Disk penuh | Script gagal di tengah | Hapus zip; cek ruang kosong di awal S2 |
| Test set dipakai untuk tuning | Hasil optimis | Threshold dan early stopping **hanya** dari validation |

---

## 8. Hubungan dengan rubrik AOL

| LO | Bagian proyek yang menjawabnya |
|---|---|
| LO1 – teori | Mel spectrogram, MFCC/formant/kualitas suara, CNN vs MLP, fusion |
| LO2 – workflow | Pipeline S1–S6, split speaker-disjoint, pencegahan kebocoran |
| LO3 – analisis arsitektur | 3 model + metrik + uji statistik + Grad-CAM/importance |
| LO4 – Python | Kode modular, config, seed, reproducible, `requirements-lock.txt` |

Deliverable dari Claude Code: kode, log, metrik, dan grafik.
Deliverable dari **pemilik proyek (tanpa AI)**: laporan 6–8 halaman, slide ≤ 10, Verification Response, interpretasi hasil.

---

## 9. Yang harus bisa dijelaskan pemilik proyek (persiapan verification defence)

Sebelum presentasi, pastikan bisa menjawab dengan kata-kata sendiri:
1. Kenapa data dibagi **per penutur**, dan apa yang terjadi kalau tidak?
2. Kenapa semua audio dibuat **4 detik**, dan kenapa diisi dengan **mengulang**, bukan nol?
3. Apa itu **mel spectrogram**, dan apa arti `n_fft`, `hop_length`, `n_mels`?
4. Apa bedanya **MFCC**, **formant**, dan **jitter/shimmer/HNR**? Apa yang masing-masing tangkap dari suara?
5. Bagaimana **CNN** membaca spectrogram (konvolusi, pooling, global average pooling)?
6. Bagaimana **FusionNet** menggabungkan dua jenis input?
7. Apa itu **EER**, dan kenapa dipakai selain akurasi?
8. Kenapa threshold dan early stopping diambil dari **validation**, bukan test?
9. Model mana yang terbaik, **seberapa yakin** (CI, McNemar), dan **kenapa** (Grad-CAM, importance)?
10. Apa keterbatasan proyek (dataset, bahasa Inggris saja, generator deepfake tertentu, panjang 4 s)?

---

## 10. Referensi
- Müller, N. M., Czempin, P., Dieckmann, F., Froghyar, A., & Böttinger, K. (2022). *Does Audio Deepfake Detection Generalize?* Interspeech 2022. arXiv:2203.16263. (dataset In-the-Wild)
- Bajwa, M. K. Z., Castiglione, A., & Pero, C. (2025). *Mel Spectrogram-Based CNN Framework for Explainable Audio Deepfake Detection.* AINA 2025, LNDECT 252, 407–416.
- Degottex, G., Kane, J., Drugman, T., Raitio, T., & Scherer, S. (2014). *COVAREP – A collaborative voice analysis repository for speech technologies.* ICASSP 2014.
- Jadoul, Y., Thompson, B., & de Boer, B. (2018). *Introducing Parselmouth: A Python interface to Praat.* Journal of Phonetics, 71, 1–15.
- Park, D. S., et al. (2019). *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
