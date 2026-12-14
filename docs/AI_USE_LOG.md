# Catatan Penggunaan AI

Untuk mengisi **AI Use Declaration Form**. Tambahkan baris baru setiap kali memakai AI.
Ingat: AI hanya boleh dipakai di Step 1 (brainstorming topik, kata kunci, konsep umum, outline, rencana awal).

| Tanggal | Bagian tugas | Tool | Contoh prompt | Dipakai untuk |
|---|---|---|---|---|
| 20 Okt 2026 | Idea and content discussion | Claude | "Kira-kira apa topik yang paling menarik dan tidak membosankan, dan memenuhi kriteria dari dokumen ini" | Brainstorming topik |
| 22 Okt 2026 | Idea and content discussion | Claude | "Coba jelaskan lebih lanjut tentang deteksi suara deepfake" | Penjelasan konsep umum & kata kunci |
| 22 Okt 2026 | Others: general concepts | Claude | "Bagaimana kita bisa mendapatkan semua data tersebut" | Mencari sumber dataset |
| 22 Okt 2026 | Text/Script generation (outline) | Claude | "Langkah apa yang harus saya ambil pertama" | Outline langkah awal & struktur folder proyek |
| 6 Des 2026 | Kode S1 – manifest & split | Claude Code | Implementasi PRD (`docs/PRD_deepfake_detection.md`) bagian S1 | `configs/config.yaml`, `src/config.py`, `src/utils.py`, `src/make_manifest.py`; menjalankan split speaker-disjoint |
| 6 Des 2026 | Kode S2 – mel spectrogram | Claude Code | Implementasi PRD bagian S2 | `src/audio.py`, `src/cache_mel.py`; membuat cache log-mel dan `mel_examples.png` |
| 6 Des 2026 | Kode S3 – fitur akustik | Claude Code | Implementasi PRD bagian S3 | `src/extract_acoustic.py` (MFCC, formant, F0/jitter/shimmer/HNR via parselmouth); menjalankan ekstraksi |
| 6 Des 2026 | Kode S4 – model & training | Claude Code | Implementasi PRD bagian S4 | `src/datasets.py`, `src/models.py`, `src/train.py`; menjalankan training 3 model + ablasi + seed tambahan |
| 6 Des 2026 | Kode S5 – evaluasi | Claude Code | Implementasi PRD bagian S5 | `src/metrics.py`, `src/evaluate.py`; menghasilkan angka & grafik di `results/` (tanpa interpretasi) |
| 6 Des 2026 | Kode S6 – penjelasan model | Claude Code | Implementasi PRD bagian S6 | `src/explain.py` (Grad-CAM, permutation importance, per-speaker); menghasilkan angka & grafik di `results/` |
| 14 Des 2026 | Notebook eksplorasi & ringkasan hasil | Antigravity (Gemini) | "oke bantau saya buatkan dong yang belum dibuat" | Membuat kode `notebooks/01_eda.ipynb` (eksplorasi dataset, penutur, durasi, spektrogram, fitur akustik) dan `notebooks/02_results.ipynb` (tabel & visualisasi metrik di `results/` tanpa interpretasi naratif) |
| 14 Des 2026 | Diagram workflow, arsitektur & pembaruan `02_results.ipynb` | Antigravity (Gemini) | "oke silahkan lakukan semua yang belum" | Membuat `src/make_diagrams.py` dan menghasilkan `docs/diagrams/workflow_pipeline.{png,svg}` & `docs/diagrams/model_architectures.{png,svg}`; menambahkan kolom Precision/Recall & tampilan diagram ke `notebooks/02_results.ipynb` |
|  |  |  |  |  |

Perkiraan kontribusi AI pada hasil akhir: **_(diisi sendiri)_ %**
