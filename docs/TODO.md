# To-do sebelum pengumpulan

Kode dan eksperimen (S1–S6) sudah selesai, dan semua angka serta grafiknya ada di `results/`.
Yang tersisa di bawah ini adalah pekerjaan yang dinilai, dan sebagian besar harus dikerjakan sendiri tanpa AI.
Urutannya disusun dari yang perlu dilakukan paling awal.

Deadline: **_(isi sendiri)_**

---

## 1. Beres-beres dulu

- [ ] **Bicarakan dengan Jovan soal `notebooks/deepfake_detection_pipeline.ipynb`.**
  Notebook itu memakai pendekatan berbeda dari pipeline di `src/`: 3 cabang CNN (Log-Mel, MFCC, CQT),
  audio dipadding nol, dan threshold 0,5. Putuskan bersama apakah notebook itu dihapus, disimpan
  sebagai percobaan awal, atau dijadikan pembanding di laporan. Kalau dipakai sebagai pembanding,
  ingat bahwa padding nol bisa membocorkan durasi ke label.
- [ ] **Luruskan aturan pemakaian AI dengan dosen.** Header `docs/AI_USE_LOG.md` masih menulis bahwa
  AI hanya boleh dipakai di Step 1, padahal kode di `src/` dibuat dengan bantuan Claude Code.
  Setelah jelas, perbarui header itu.
- [ ] **(Opsional) Hapus `data/raw/release_in_the_wild.zip` (±7,7 GB)** kalau butuh ruang disk.
  Isinya sudah diekstrak ke `data/raw/release_in_the_wild/`.

## 2. Pahami hasilnya sebelum menulis

Bagian ini paling penting untuk presentasi dan verification question.

- [ ] Baca kode di `src/` sampai bisa menjelaskan apa yang dilakukan setiap tahap S1–S6.
- [ ] Jalankan ulang minimal satu tahap sendiri, misalnya `python -m src.evaluate --all`, supaya tahu alurnya.
- [ ] Buka semua grafik di `results/figures/` dan tabel di `results/metrics/`.
- [ ] Pastikan bisa menjawab dengan kata-kata sendiri:
  - Kenapa split harus berdasarkan penutur? (`split_summary.json`)
  - Kenapa semua klip dibuat 4 detik, dan apa arti hasil model "durasi saja"? (`duration_baseline.json`)
  - Kenapa FusionNet punya EER terendah, tetapi F1-nya paling rendah? (`comparison.csv`, `confusion_matrices.png`)
  - Seberapa stabil hasilnya antar-seed? Apakah urutan model selalu sama? (`seed_summary.csv`)
  - Kelompok fitur akustik mana yang paling berguna? (ablasi di `comparison.csv`, `perm_importance_groups.csv`)
  - Penutur mana yang paling sulit, dan kenapa mungkin begitu? (`per_speaker.csv`)
  - Bagian frekuensi mana yang diperhatikan MelCNN? (`gradcam_*.png`, `gradcam_freq_profile.csv`)
  - Apa arti hasil uji McNemar? (`mcnemar.csv`)

## 3. Notebook

- [x] **`notebooks/01_eda.ipynb`**: eksplorasi data *(kode & grafik sudah dibuat; bagian `Catatan observasi` diisi sendiri)*. Contohnya distribusi label,
  jumlah klip per penutur, distribusi durasi asli vs palsu, dan contoh spektrogram.
- [x] **`notebooks/02_results.ipynb`** (opsional): memuat `results/` untuk membuat tabel dan grafik laporan.
  Notebook ini boleh dibuat dengan bantuan AI karena hanya merapikan hasil, tanpa interpretasi.

## 4. Diagram (`docs/diagrams/`)

- [x] **Diagram workflow**: `docs/diagrams/workflow_pipeline.png` & `.svg` (data mentah → manifest dan split → log-mel / fitur akustik → training → evaluasi → penjelasan, dibuat via `src/make_diagrams.py`).
- [x] **Diagram arsitektur** ketiga model: `docs/diagrams/model_architectures.png` & `.svg`. Detail lapisannya ada di `src/models.py`, dan jumlah
  parameternya ada di `results/logs/*_config.json`.

## 5. Laporan PDF (6–8 halaman, simpan di `report/`)

Ditulis sendiri. Sumber angka untuk setiap bagian:

- [ ] **Introduction**: latar belakang deepfake audio dan tujuan perbandingan.
- [ ] **Dataset Description**: In-the-Wild, jumlah klip, label, penutur, serta perbedaan 54 vs 58 penutur
  → `split_summary.json`, `01_eda.ipynb`.
- [ ] **Methodology**: preprocessing, fitur, dan alasan split per penutur → `configs/config.yaml`.
- [ ] **Experimental Workflow**: alur S1–S6 → diagram workflow.
- [ ] **Model Architecture Analysis**: ketiga model dan alasan desainnya → diagram arsitektur.
- [ ] **Results**: tabel metrik, CI, seed, ablasi, dan McNemar → `results/metrics/`, `results/figures/`.
- [ ] **Discussion**: interpretasi, keterbatasan, dan sanity check durasi.
- [ ] **Conclusion**.

## 6. Presentasi dan dokumen pendukung

- [ ] **Slide presentasi** maksimal 10 slide, simpan di `slides/`.
- [ ] **Verification Response** 100–150 kata, tanpa AI.
- [ ] **AI Use Declaration Form**: lengkapi tabel di `docs/AI_USE_LOG.md` dan isi persentase kontribusi AI di bagian bawahnya.

## 7. Sebelum mengumpulkan

- [ ] Cek ulang bahwa semua angka di laporan dan slide sama dengan file di `results/metrics/`.
- [ ] Commit dan `git push` semua perubahan.
- [ ] Kumpulkan laporan, kode, slide, Verification Response, dan AI Use Declaration Form sesuai format dari dosen.
