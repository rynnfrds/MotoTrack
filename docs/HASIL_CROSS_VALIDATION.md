# Laporan Akhir Cross-Validation MotoTrack (Dataset MOTOR)

Dokumen ini menyajikan hasil akhir pengujian **5-Fold Group Cross-Validation** pada sistem **MotoTrack** menggunakan rekaman kamera depan sepeda motor nyata dari dataset [`Voxel51/motor_two_wheel_rider`](https://huggingface.co/datasets/Voxel51/motor_two_wheel_rider).

---

## 1. Ringkasan Eksekutif

Berdasarkan pengujian terhadap **168 frame berlabel manusia** dari **28 klip video** pada **14 sesi berkendara berbeda (`video_id`)**:

- **Detektor terbaik pada lalu lintas motor padat adalah `mixed`:** Model `mixed` (`visaitech/vehicle-mixed-traffic-yolo26n`) mengungguli `coco` (`yolo26n.pt`) secara konsisten di seluruh metrik akurasi:
  - **Akurasi Biner (`SAFE` vs `tidak-SAFE`):** `mixed` meraih **`79.0% ± 9.7%`** (rata-rata 5 fold), sedangkan `coco` **`71.6% ± 13.8%`**.
  - **Akurasi 3-Kelas (`SAFE` / `TIGHT` / `BLOCKED`):** `mixed` meraih **`64.6% ± 9.9%`**, sedangkan `coco` **`54.3% ± 9.3%`**.
  - **Kegagalan deteksi (`UNKNOWN`):** `mixed` hanya menahan putusan pada **`4 / 168`** frame (`2.4%`), separuh lebih sedikit daripada `coco` yang menahan **`8 / 168`** frame (`4.8%`).
- **Mengapa peringkatnya berbalik dibanding `clip_001.mp4`?** Pada klip YouTube Short sebelumnya (`docs/METRICS.md`), `coco` unggul atas `mixed`. Namun pada lalu lintas sepeda motor padat Asia Selatan (`1920×1080` lanskap), bobot `mixed` yang dilatih khusus untuk kelas `2-wheeler` dan `3-wheeler` lebih jarang melewatkan kendaraan sehingga estimasi celah koridornya lebih tepat.
- **Temuan keselamatan utama:** Sekalipun kalibrasi pada setiap fold latih mewajibkan nol kesalahan fatal (`unsafe_SAFE = 0`), pada data uji baru (*out-of-fold*) kedua model tetap meloloskan **`2` frame `BLOCKED` yang salah ditebak `SAFE`**. Temuan ini menegaskan pentingnya validasi silang antar-perjalanan dan menegaskan status MotoTrack sebagai **alat demonstrasi riset, bukan sistem bantu berkendara nyata**.

---

## 2. Dataset dan Metodologi Pengujian

### Mengapa Memakai Group Cross-Validation?
Pada rekaman video, frame yang berdekatan memiliki latar jalan, pencahayaan, dan kendaraan yang nyaris sama. Pemecahan acak per frame (*frame-level K-Fold*) akan menimbulkan kebocoran data temporal (*temporal data leakage*), sehingga skor akurasi tampak tinggi secara semu.

Oleh karena itu, [`scripts/cross_validate.py`](../scripts/cross_validate.py) menerapkan **5-Fold Group Cross-Validation berdasarkan `video_id`**:
- Seluruh klip dan frame dari satu perjalanan (`video_id`) berada **utuh di dalam satu fold** (tidak pernah terbelah antara data latih dan data uji).
- Pada setiap fold:
  1. **Fold Latih (4 grup perjalanan):** Skrip mencari pasangan ambang `(safe_ratio, tight_ratio)` yang memaksimalkan akurasi 3-kelas dengan syarat `unsafe_SAFE == 0`.
  2. **Fold Uji (1 grup perjalanan baru):** Ambang hasil latih tersebut—bersama ambang bawaan `1.8 / 0.4` sebagai pembanding—diuji pada frame baru memakai fungsi produksi `verdict.decide()`.

### Komposisi Data Uji (`data/raw/motor` dan `data/gold/motor_gold.csv`)
| Aspek | Keterangan |
|---|---|
| Sumber data | `Voxel51/motor_two_wheel_rider` — khusus sudut pandang **`front`** (`1920×1080`, 30 fps) |
| Cakupan klip | **28 klip** dari seluruh **14 `video_id` unik** (`ride_1` s.d. `ride_18`) |
| Kepadatan lalu lintas | `High`: 13 klip · `Low`: 8 klip · `Medium`: 7 klip |
| Variasi manuver | `weaving through traffic` (6), `going straight` (6), `near collision` (5), `lane change` (3), `obstruction avoidance` (3), `overtake` (2), `violation` (2), `right turn` (1) |
| Total frame berlabel | **168 frame** (6 frame per klip), dilabeli manual melalui `scripts/label_gold.py` |
| Sebaran label | **`SAFE`: 68** (40.5%) · **`TIGHT`: 65** (38.7%) · **`BLOCKED`: 35** (20.8%) |

---

## 3. Panduan Membaca Metrik

- **Akurasi Biner (`SAFE` vs `tidak-SAFE`):** Mengukur kesepakatan sistem dengan manusia pada keputusan inti pengendara: *aman menyalip (`SAFE`)* versus *tahan (`TIGHT` atau `BLOCKED`)*.
- **Akurasi 3-Kelas:** Ketepatan menebak ketiga label persis sama (`SAFE`, `TIGHT`, `BLOCKED`).
- **Rata-rata ± Simpangan Baku (`Mean ± Std`) vs Gabungan (`Pooled`):**
  - `Rata-rata ± Std per Fold` menunjukkan rata-rata akurasi serta kestabilannya lintas perjalanan yang berbeda (semakin kecil `±`, semakin stabil pada kondisi jalan baru).
  - `Gabungan (Pooled)` menggabungkan seluruh prediksi uji dari Fold 1–5 menjadi satu total evaluasi (`164` frame dinilai untuk `mixed`, `160` untuk `coco` setelah mengeluarkan `UNKNOWN`).
- **`UNKNOWN`:** Jumlah frame ketika detektor gagal melihat objek di layar (`low_detections`) sehingga sistem memilih menahan pendapat daripada menebak buta.
- **`unsafe_SAFE`:** Kesalahan paling berbahaya — berapa kali kondisi jalan yang menurut manusia **`BLOCKED` (tertutup)** justru diprediksi **`SAFE` (aman menyalip)**.
- **Mode Dikalibrasi (*Fitted*) vs Bawaan (*Fixed `1.8 / 0.4`*):**
  - **Dikalibrasi (*Fitted*):** Ambang `(safe_ratio, tight_ratio)` dicari otomatis pada fold latih lalu diuji pada fold uji.
  - **Bawaan (*Fixed `1.8 / 0.4`*):** Memakai ambang tetap bawaan kode (`config.py`) tanpa kalibrasi ulang, diuji pada pembagian fold yang sama sebagai pembanding.

---

## 4. Hasil Final Perbandingan Model

| Detektor & Mode | Akurasi Biner per Fold | Akurasi 3-Kelas per Fold | Recall `TIGHT` per Fold | Biner Gabungan | 3-Kelas Gabungan | Dinilai / UNKNOWN | `unsafe_SAFE` |
|---|---|---|---|---|---|---|---|
| **`mixed` (dikalibrasi per fold)** | **79.0% ± 9.7%** | **64.6% ± 9.9%** | 81.2% ± 12.6% | **78.7%** | **64.6%** | 164 / **4** | 2 |
| `mixed` (bawaan `1.8 / 0.4`) | 71.4% ± 18.8% | 56.9% ± 5.8% | **84.2% ± 9.0%** | 70.7% | 56.7% | 164 / **4** | 2 |
| `coco` (dikalibrasi per fold) | 71.6% ± 13.8% | 54.3% ± 9.3% | 75.3% ± 19.6% | 71.2% | 53.8% | 160 / 8 | 2 |
| `coco` (bawaan `1.8 / 0.4`) | 72.9% ± 15.4% | 55.8% ± 9.6% | 78.0% ± 14.4% | 72.5% | 55.0% | 160 / 8 | **1** |

### Makna Angka Perbandingan
1. **Kalibrasi sangat efektif pada `mixed`:** Ambang bawaan `1.8 / 0.4` terlalu kaku untuk `mixed` (terlalu sering menurunkan jalan `SAFE` menjadi `TIGHT`). Kalibrasi per fold konsisten memilih **`1.0 / 0.4`** pada Fold 1–4 dan **`1.1 / 0.4`** pada Fold 5, sehingga akurasi biner naik **`+7.6%`** (`71.4% → 79.0%`), akurasi 3-kelas naik **`+7.7%`** (`56.9% → 64.6%`), dan simpangan baku biner menyusut hampir separuhnya (`± 18.8% → ± 9.7%`).
2. **Kalibrasi tidak stabil pada `coco`:** Ambang terbaik `coco` berpindah-pindah antar fold (`1.0` di Fold 1, `2.0` di Fold 2/4/5, dan `2.4` di Fold 3), sehingga hasil ujinya sedikit di bawah ambang bawaan `1.8 / 0.4`.

---

## 5. Rincian Hasil Per Fold (Mode Dikalibrasi)

### A. Detektor `mixed`
| Fold | Grup Uji (`video_id`) | Frame Dinilai / Total | Ambang Latih (`safe / tight`) | Akurasi Biner | Akurasi 3-Kelas | Recall `TIGHT` | `unsafe_SAFE` |
|---|---|---|---|---|---|---|---|
| **Fold 1** | `ride_1`, `ride_6` | 30 / 30 | `1.0 / 0.4` | **90.0%** | 53.3% | 65.0% | 0 |
| **Fold 2** | `ride_10`, `ride_2`, `ride_7` | 36 / 36 | `1.0 / 0.4` | 77.8% | 55.6% | 77.8% | 1 |
| **Fold 3** | `ride_12`, `ride_4`, `ride_9` | 32 / 36 (`4` UNK) | `1.0 / 0.4` | 65.6% | 65.6% | 80.0% | 1 |
| **Fold 4** | `ride_16`, `ride_17`, `ride_5` | 30 / 30 | `1.0 / 0.4` | 86.7% | 73.3% | 83.3% | 0 |
| **Fold 5** | `ride_18`, `ride_3`, `ride_8` | 36 / 36 | `1.1 / 0.4` | 75.0% | **75.0%** | **100.0%** | 0 |

### B. Detektor `coco`
| Fold | Grup Uji (`video_id`) | Frame Dinilai / Total | Ambang Latih (`safe / tight`) | Akurasi Biner | Akurasi 3-Kelas | Recall `TIGHT` | `unsafe_SAFE` |
|---|---|---|---|---|---|---|---|
| **Fold 1** | `ride_1`, `ride_6` | 30 / 30 | `1.0 / 0.5` | 83.3% | 46.7% | 45.0% | 1 |
| **Fold 2** | `ride_10`, `ride_2`, `ride_7` | 36 / 36 | `2.0 / 0.4` | 83.3% | 50.0% | 66.7% | 0 |
| **Fold 3** | `ride_12`, `ride_4`, `ride_9` | 28 / 36 (`8` UNK) | `2.4 / 0.5` | 67.9% | **67.9%** | 90.0% | 1 |
| **Fold 4** | `ride_16`, `ride_17`, `ride_5` | 30 / 30 | `2.0 / 0.5` | 73.3% | 60.0% | 83.3% | 0 |
| **Fold 5** | `ride_18`, `ride_3`, `ride_8` | 36 / 36 | `2.0 / 0.5` | 50.0% | 47.2% | **91.7%** | 0 |

---

## 6. Matriks Kebingungan (*Confusion Matrix*) Gabungan & Pola Kesalahan

Baris = **label manusia (kebenaran)**, Kolom = **prediksi model** (gabungan hasil uji Fold 1–5 mode dikalibrasi).

### Detektor `mixed` (164 frame dinilai, 4 `UNKNOWN`)

| Asli \ Prediksi | `SAFE` | `TIGHT` | `BLOCKED` | Presisi | Recall | Skor F1 | Jumlah Sampel |
|---|---|---|---|---|---|---|---|
| **`SAFE`** | **39** | 24 | 4 | 84.8% | 58.2% | 69.0% | 67 |
| **`TIGHT`** | 5 | **50** | 8 | 56.2% | 79.4% | 65.8% | 63 |
| **`BLOCKED`** | **2** | 15 | **17** | 58.6% | 50.0% | 54.0% | 34 |

### Detektor `coco` (160 frame dinilai, 8 `UNKNOWN`)

| Asli \ Prediksi | `SAFE` | `TIGHT` | `BLOCKED` | Presisi | Recall | Skor F1 | Jumlah Sampel |
|---|---|---|---|---|---|---|---|
| **`SAFE`** | **24** | 28 | 11 | 77.4% | 38.1% | 51.1% | 63 |
| **`TIGHT`** | 5 | **45** | 13 | 51.1% | 71.4% | 59.6% | 63 |
| **`BLOCKED`** | **2** | 15 | **17** | 41.5% | 50.0% | 45.3% | 34 |

### Penjelasan Pola Kesalahan
1. **Prediksi `SAFE` tergolong berhati-hati:** Saat `mixed` memprediksi `SAFE`, **`84.8%` di antaranya memang benar `SAFE`** (39 tepat dari 46 tebakan). Sebaliknya, `24` frame `SAFE` pada `mixed` (dan `28` pada `coco`) ikut turun ke `TIGHT` akibat aturan pengaman `obstacle_in_near_band` maupun `center_covered`.
2. **Batas `TIGHT` vs `BLOCKED` masih kabur:** Dari `34` frame yang menurut manusia sudah `BLOCKED`, **15 frame pada kedua model terbaca sebagai `TIGHT`** (*recall* `BLOCKED` tepat `50.0%`). Pada kasus tersebut detektor masih membaca sisa celah lateral (`gap_ratio >= 0.4`), padahal jarak atau konteks lalu lintasnya sudah dinilai tertutup oleh manusia.
3. **2 kesalahan `unsafe_SAFE` (`BLOCKED → SAFE`):** Muncul di Fold 2 dan Fold 3 pada `mixed` (serta Fold 1 dan Fold 3 pada `coco`). Kesalahan ini terjadi saat kendaraan penutup koridor luput dideteksi atau kotak pembatasnya bergeser keluar dari trapesium koridor pada frame tunggal tersebut.

---

## 7. Keterbatasan Pengujian

1. **Evaluasi per frame tunggal, bukan pipeline video utuh:** Pengujian menilai setiap frame secara terpisah tanpa histori pelacakan (`DetectionSmoother`), laju pendekatan TTC (`ClosingRateTracker`), maupun filter median 2,0 detik + histeresis 0,5 detik (`VerdictStabilizer`).
2. **Bukan evaluasi *mAP* kotak pembatas:** Dataset MOTOR tidak menyediakan anotasi bounding box kendaraan, sehingga angka ini mengukur **kesepakatan putusan menyalip terhadap satu pelabel manusia**, bukan akurasi lokalisasi detektor.
3. **Perbedaan wilayah rekaman:** Klip diambil di jalanan siang hari di India (`Voxel51/motor_two_wheel_rider`). Meski karakteristik lalu lintas campurannya menyerupai Indonesia, keandalan pada malam hari, hujan, serta jalan lokal Indonesia tetap menuntut pengujian pada klip lokal tambahan.

---

## 8. Cara Menjalankan Ulang

```powershell
# 1. Unduh 28 klip kamera depan lintas 14 perjalanan (tersimpan di data/raw/motor/)
.\.venv\Scripts\python.exe scripts\fetch_motor_clips.py --count 28

# 2. Labeli frame sampel (tersimpan di data/gold/motor_gold.csv)
.\.venv\Scripts\python.exe scripts\label_gold.py --gold data\gold\motor_gold.csv

# 3. Jalankan 5-Fold Group Cross-Validation dan simpan laporan JSON
.\.venv\Scripts\python.exe scripts\cross_validate.py --gold data\gold\motor_gold.csv --folds 5 --json out\motor_cv_report.json
```

Data mentah hasil JSON tersimpan di `out/motor_cv_report.json` (gitignored). Ringkasan pada berkas metrik utama proyek juga tersedia di [METRICS.md](METRICS.md).
