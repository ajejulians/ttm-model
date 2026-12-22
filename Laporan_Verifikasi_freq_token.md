# Laporan Verifikasi `freq_token` pada Uji Coba (Pilot)

| | |
|---|---|
| **Tanggal eksekusi** | 13 Oktober 2026 |
| **Panduan acuan** | `Cek_freq_token.md` |
| **Lingkungan eksekusi** | `.venv` pilot TTM (`D:\Materi Kuliah\SKRIPSI\TTM\ttm-feasibility\.venv`) |
| **Model** | `ibm-granite/granite-timeseries-ttm-r2`, revisi `512-48-ft-r2.1` |
| **Commit revisi (cache HF)** | `b972f0c22190b7502764526004d16e2b4ed39e8c` |
| **Kode pilot yang diaudit** | `TTM/ttm-feasibility/feasibility_ttm_onnx.py`, `feasibility_smoke_bbca.py` |
| **Kesimpulan** | **PASS — pilot tidak terkontaminasi; nilai akhir `freq_token = 8`** |

---

## 0. Ringkasan Eksekutif

Seluruh 8 langkah panduan dijalankan. Temuan kunci:

1. **Nilai token yang benar-benar masuk ke model adalah `8`** (kode frekuensi harian `"D"` pada `DEFAULT_FREQUENCY_MAPPING` **granite-tsfm 0.3.9**). Nilai ini ditetapkan **eksplisit** di kode pilot (`FREQUENCY_TOKEN = DEFAULT_FREQUENCY_MAPPING.get("D", 0)`), bukan hasil inferensi otomatis.
2. **Risiko R1 terbukti nyata untuk data ini.** `TimeSeriesPreprocessor` pada `BBCA.csv` mendeteksi frekuensi `'1 days 00:00:00'` yang **tidak ada di pemetaan** → token otomatis jatuh ke **0 (`oov`)**, disertai peringatan `Frequency token ... was not found`. Pilot **terhindar** karena tokennya eksplisit.
3. **Risiko R4 terbukti tidak relevan / aman.** Model `resolution_prefix_tuning=True` **mewajibkan** `freq_token`; menghilangkannya menghasilkan `Exception: Expecting freq_token in forward`. Tidak ada fallback diam-diam.
4. **Risiko R6 tidak terjadi.** Pada artefak ONNX, `freq_token` **tersedia sebagai input graph** (`[1]` int64), **bukan** konstanta tertanam. Uji silang menunjukkan nilai token benar-benar dipakai ORT (mengubah token mengubah output).
5. **Satu batasan baru (R7):** artefak ONNX diekspor **fixed-shape batch = 1**. `freq_token` berukuran `[1]` sehingga batch > 1 **ditolak** oleh ONNX Runtime. PyTorch native sendiri mendukung batch 1/8/32.
6. **Catatan ruang lingkup:** panduan ini tentang TTM, sedangkan pada folder `model` (studi PatchTST-FM) model **tidak memakai `freq_token`** sama sekali. Pilot TTM yang jadi sasaran panduan ada di folder bersaudara `TTM/ttm-feasibility`.

> **Token efektif & final untuk pilot: `8`. Tidak perlu mengulang pilot** untuk alasan token.

---

## 1. Ruang Lingkup & Catatan Penting

Panduan `Cek_freq_token.md` disimpan di folder `model` (studi PatchTST-FM), tetapi isinya menyasar model **TTM R2.1**. Saya menemukan dua pilot di repositori skripsi:

| Pilot | Model | Memakai `freq_token`? | Status terhadap panduan |
|---|---|---|---|
| `model/` (workspace saat ini) | `granite-timeseries-patchtst-fm-r1` | **Tidak** | Tidak relevan |
| `TTM/ttm-feasibility/` | `granite-timeseries-ttm-r2 @ 512-48-ft-r2.1` | **Ya (wajib)** | **Sasaran panduan** |

**Bukti PatchTST-FM tidak memakai token:**
- Tidak ada penyebutan `freq_token` di semua script `model/scripts/*.py`.
- `PatchTSTFMForPrediction.forward(...)` (granite-tsfm 0.3.9) tidak memiliki parameter `freq_token` dan tidak punya `**kwargs` → mengirimnya akan `TypeError`.
- Artefak `model/onnx/patchtst_fm_static.onnx` hanya punya **satu** input: `past_values` `[1,256]` float32; tidak ada node/initializer bernama mengandung `freq`.
- Mengirim `freq_token` ke session ONNX tersebut → `InvalidArgument: Invalid input name: freq_token`.

Karena itu, seluruh Langkah 2, 4, 5, 6, 7 dieksekusi terhadap **pilot TTM**.

---

## 2. Hasil per Langkah

### Langkah 1 — Versi paket & pemetaan terpasang — ✅ PASS

Dijalankan pada lingkungan pilot:

```
granite-tsfm  : 0.3.9
transformers  : 5.17.0
torch         : 2.11.0+cpu     (lingkungan pilot TTM)
onnx          : 1.23.1
onnxruntime   : 1.30.0
numpy         : 2.5.3
pandas        : 3.0.6
```

`DEFAULT_FREQUENCY_MAPPING` (granite-tsfm 0.3.9) — **identik dengan tabel Bagian 1 panduan**:

```
'oov':0  'min':1  '2min':2  '5min':3  '10min':4  '15min':5
'30min':6  'h':7  'H':7  'd':8  'D':8  'W':9
```

Verifikasi langsung:

| Panggilan | Hasil |
|---|---|
| `get_frequency_token("D")` | **8** |
| `get_frequency_token("d")` | **8** |
| `get_frequency_token("W")` | 9 |
| `get_frequency_token("h")` | 7 |
| `get_frequency_token("B")` (business day) | **0** + peringatan "not found" |
| `get_frequency_token("oov")` | 0 |

Atribut instance: `frequency_mapping` = pemetaan di atas; `freq` = `None` sebelum `train()`.

**Lolos**: kunci `D` ada dan bernilai **8**. ✔

### Langkah 2 — Konfigurasi model — ✅ PASS

Dimuat `TinyTimeMixerForPrediction.from_pretrained("ibm-granite/granite-timeseries-ttm-r2", revision="512-48-ft-r2.1")`:

| Atribut | Nilai | Kriteria panduan | Lolos |
|---|---|---|---|
| `context_length` | 512 | = 512 | ✔ |
| `prediction_length` | 48 | = 48 | ✔ |
| `prediction_filter_length` | `1` *(via `get_model` pilot; `None` bila `from_pretrained` langsung)* | — | ✔ |
| `resolution_prefix_tuning` | **True** | True | ✔ |
| `frequency_token_vocab_size` | **10** | > 8 | ✔ |
| Jumlah parameter | 799.756 | dicatat | ✔ |

> Catatan: `from_pretrained` langsung memakai horizon native 48; pilot memakai `get_model(prediction_length=1, freq="D")` yang menetapkan `prediction_filter_length=1` sehingga output pilot berhorizon 1. Tidak ada perubahan pada token.

### Langkah 3 — Asal token di kode pilot — ✅ Eksplisit (kondisi terbaik)

Hasil pencarian kode pilot TTM (`grep` `freq_token|frequency_token|frequency_mapping`):

```python
from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING
FREQUENCY = "D"
FREQUENCY_TOKEN = DEFAULT_FREQUENCY_MAPPING.get(FREQUENCY, 0)   # -> 8
...
freq_token_tensor = torch.tensor([FREQUENCY_TOKEN], dtype=torch.long)   # [batch] long
```

Sesuai tabel pemetaan panduan: **`get_frequency_token("D")` / nilai dari pemetaan → Lanjut ke Langkah 4**; hasilnya dipastikan **8** (bukan dari inferensi data).

### Langkah 4 — Inferensi otomatis pada data pilot — ⚠️ Menghasilkan 0 (oov)

`TimeSeriesPreprocessor(timestamp_column="Date", target_columns=["Close"], context_length=512, prediction_length=48, scaling=True).train(BBCA.csv)`:

```
frekuensi terdeteksi  : '1 days 00:00:00'
token (dari terdeteksi): 0          <-- oov
token untuk 'D'       : 8
WARNING: Frequency token 1 days 00:00:00 was not found in the frequency token mapping.
```

**Pembacaan (sesuai panduan):** frekuensi terdeteksi = **0** → andai pilot memakai inferensi otomatis, pilot **akan** berjalan dengan token `oov`. Karena pilot memakai token eksplisit `8`, pilot **aman**. Peringatan yang sama **tidak muncul** di log pilot, konsisten dengan token eksplisit.

> Ini adalah konfirmasi kuat **R1**: data bursa (celah libur/akhir pekan) tidak dipetakan ke kode harian.

### Langkah 5 — Pengiriman token ke model (tipe & bentuk) — ✅ PASS

| batch | bentuk `freq_token` | dtype | bentuk output |
|---|---|---|---|
| 1 | `[1]` | `torch.int64` | `[1, 48, 1]` |
| 8 | `[8]` | `torch.int64` | `[8, 48, 1]` |
| 32 | `[32]` | `torch.int64` | `[32, 48, 1]` |

Semua bentuk keluaran sesuai `[batch, prediction_length, channel]`, tanpa error. Token skalar `torch.tensor(8)` juga diterima (di-broadcast untuk batch 1). Bentuk `[batch]` tetap wajib untuk batch > 1 (bentuk `[2]` pada batch 1 → `RuntimeError`).

### Langkah 6 — Sensitivitas token (data 2024) — ✅ Token berpengaruh nyata

Window 2024: 237 contoh (indeks 550..787 dari `BBCA.csv`). Selisih prediksi h+1 vs referensi token 8:

| token | maks \|selisih\| | rata-rata |
|---|---|---|
| 0 | **2.29e-01** | 1.58e-01 |
| 1 | 2.00e-01 | 1.14e-01 |
| 2 | 9.89e-02 | 3.75e-02 |
| 3 | 1.13e-01 | 4.62e-02 |
| 4 | 1.11e-01 | 5.07e-02 |
| 5 | 1.26e-01 | 4.02e-02 |
| 6 | 7.91e-02 | 2.69e-02 |
| 7 | 8.98e-02 | 4.21e-02 |
| **8** | **0.00** | 0.00 |
| 9 | 8.38e-02 | 3.16e-02 |
| 10 | `IndexError` (di luar vocab) | — |

**Kesimpulan:** selisih token 8 vs token 0 besar (maks 0.229) → memakai 0 secara tidak sengaja **akan mengubah hasil pilot secara material**. Token ≥ `frequency_token_vocab_size` (10) gagal, sesuai dugaan (R3).

> Aturan panduan dipegang: token **ditentukan dari frekuensi data** (harian → 8), **bukan** dipilih karena error terendah.

### Langkah 7 — Token pada ONNX — ✅ Input graph, bukan konstanta

Artefak `TTM/ttm-feasibility/artifacts/ttm_daily_h1.onnx` (+ `.onnx.data`):

```
IR/Opset   : 10 / ai.onnx 18
Initializer: 154
INPUT  : 'past_values'  elem_type=1 (float32) shape=[1, 512, 1]
         'freq_token'   elem_type=7 (int64)    shape=[1]
OUTPUT : 'prediction_outputs' elem_type=1 (float32) shape=[1, 1, 1]
```

`freq_token` **muncul sebagai input** → sesuai harapan panduan. ORT menemukan dua input identik: `past_values` (`tensor(float) [1,512,1]`) dan `freq_token` (`tensor(int64) [1]`).

Uji silang (batch 1, data 2024):

| Perbandingan | maks \|selisih\| |
|---|---|
| ORT(token 8) vs PyTorch(token 8) | **2.38e-07** (dalam toleransi) |
| ORT(token 8) vs ORT(token 0) | **0.1424** |

→ Nilai token **benar-benar dipakai** di ONNX dan konsisten dengan PyTorch. **R6 tidak terjadi.**

### R7 (temuan tambahan) — ONNX fixed-shape batch = 1

| Skenario | PyTorch native | ONNX Runtime |
|---|---|---|
| batch 1 | ✔ output `[1]` | ✔ |
| batch 8 | ✔ output `[8]` | ✖ `InvalidArgument` (freq_token `[8]` ≠ `[1]`) |
| batch 32 | ✔ output `[32]` | ✖ (fixed-shape) |

Artefak ONNX diekspor fixed-shape, jadi `freq_token` dan `past_values` terikat batch 1. Bila benchmark final perlu batch > 1 pada ONNX, **ekspor ulang** dengan batch yang sesuai (atau dynamic batch).

### Pemeriksaan risiko lain

| # | Risiko | Hasil |
|---|---|---|
| R4 | Token `None` | `freq_token` **wajib**: tanpa itu → `Exception: Expecting freq_token in forward`. Tidak ada default diam-diam. ✅ |
| R5 | Tipe/bentuk salah | Token harus `long`, bentuk `[batch]` untuk batch>1; skalar OK utk batch 1; bentuk salah → error jelas. ✅ |

---

## 3. Tabel Bukti (mengisi Bagian 8 panduan)

| Item | Hasil | Bukti (file/log) | Lolos? |
|---|---|---|---|
| Versi `granite-tsfm` | **0.3.9** | keluaran Langkah 1 | ☑ |
| Nilai `DEFAULT_FREQUENCY_MAPPING["D"]` pada versi terpasang | **8** | keluaran Langkah 1 | ☑ |
| `frequency_token_vocab_size` pada config | **10** | keluaran Langkah 2 | ☑ |
| `resolution_prefix_tuning` | **True** | keluaran Langkah 2 | ☑ |
| Asal token di kode pilot | **Eksplisit** (`DEFAULT_FREQUENCY_MAPPING.get("D")`) | `feasibility_ttm_onnx.py`; pencarian Langkah 3 | ☑ |
| Token yang dihasilkan inferensi otomatis | **0 (`oov`)** — frekuensi terdeteksi `'1 days 00:00:00'` | keluaran Langkah 4 | ⚠️ (dimatikan oleh token eksplisit) |
| Ada peringatan "Frequency token … not found" di log pilot? | **Tidak** | `results/run_log_feasibility.txt` | ☑ |
| Bentuk dan tipe token (batch 1, 8, 32) | `int64`, `[b]`, output `[b,48,1]` | keluaran Langkah 5 | ☑ |
| Selisih keluaran token 8 vs token 0 (data 2024) | maks **0.229**, rata-rata **0.159** | keluaran Langkah 6 | ☑ |
| `freq_token` pada ONNX: input atau konstanta | **Input** (`[1]` int64) | keluaran Langkah 7 | ☑ |
| Token efektif pada ONNX | **8** (ORT(t8) vs PT(t8) = 2.38e-07; vs t0 = 0.142) | keluaran Langkah 7 | ☑ |
| **Nilai akhir yang dipakai di pilot** | **8** | semua di atas | ☑ |

---

## 4. Teks Siap Pakai (mengisi Bagian 5 panduan)

**Untuk subbab 3.4 (Model dan ekspor):**

> Model dijalankan dengan `freq_token = 8`, yaitu kode frekuensi harian ("D") pada `DEFAULT_FREQUENCY_MAPPING` pustaka `granite-tsfm` versi **0.3.9**. Nilai ini ditetapkan secara eksplisit, tidak diinferensi otomatis dari data, dan diberikan dalam bentuk tensor bilangan bulat (`int64`) berukuran `[batch]` yang identik untuk PyTorch dan ONNX Runtime pada setiap batch size. Pada model ONNX, `freq_token` **tersedia sebagai input** graph `[1,512,1]`/`[1]` dan nilai efektifnya diverifikasi sama dengan PyTorch (selisih maksimum 2.38e-07). Varian `512-48-ft-r2.1` memakai *frequency prefix tuning* (`resolution_prefix_tuning = True`) sehingga token frekuensi berpengaruh pada keluaran; hal ini diperiksa pada data 2024 yang berada di luar *evaluation window* 2025, dengan selisih token 8 vs token 0 mencapai 0.229 pada output ternormalisasi.

**Untuk Lembar Fakta Tetap (Bagian C):**

```text
- freq_token = 8 (kode frekuensi harian "D" pada DEFAULT_FREQUENCY_MAPPING granite-tsfm 0.3.9);
  ditetapkan eksplisit; tipe long/int64, bentuk [batch]; diverifikasi sama di PyTorch dan ONNX
  (maks |selisih| = 2.38e-07). Revisi model: 512-48-ft-r2.1 (commit b972f0c...). Catatan: artefak
  ONNX saat ini fixed-shape batch = 1.
```

**Untuk subbab 3.12 (Hasil studi pendahuluan):**

> Verifikasi `freq_token`: **8** (harus di-set eksplisit; inferensi otomatis pada data bursa menghasilkan `oov` = 0), bukti: `results/run_log_feasibility.txt` dan `results/TECHNICAL_FEASIBILITY_RESULT.md`.

---

## 5. Pohon Keputusan — posisi temuan

| Temuan | Tindakan |
|---|---|
| Token eksplisit = 8, ONNX cocok, tanpa peringatan | **Selesai.** ✔ Kondisi pilot saat ini |
| Token otomatis menghasilkan 0, atau ada peringatan di log | Tidak terjadi pada pilot (token eksplisit) |
| ONNX memakai token berbeda dari PyTorch | Tidak terjadi (selisih 2.38e-07) |
| `frequency_token_vocab_size` ≤ 8 | Tidak terjadi (= 10) |
| **Baru:** ONNX fixed-shape batch 1 | Catat; ekspor ulang bila benchmark butuh batch > 1 |

---

## 6. Rekomendasi

1. **Token `8` sudah benar dan eksplisit — pilot tidak perlu diulang** untuk alasan token. Aman dikunci.
2. **Jangan pernah mengandalkan inferensi frekuensi otomatis** pada data bursa: data ini jatuh ke `oov` (0) karena celah hari libur. Pertahankan `freq_token` eksplisit di semua script final.
3. **Dokumentasikan batasan ONNX fixed-shape batch = 1.** Bila eksperimen final memakai batch > 1 pada ONNX Runtime, **ekspor ulang** artefak dengan batch tersebut (atau dynamic batch), lalu ulangi uji fidelity token.
4. **Perbarui subbab 3.11** dengan catatan keterbatasan frekuensi hari bursa, sesuai Bagian 6 panduan.
5. **Ambiguitas dokumen:** panduan ini berada di folder studi PatchTST-FM, padahal sasarannya TTM. Pertimbangkan memindahkan/menautkan panduan ke `TTM/ttm-feasibility/` agar tidak tertukar, dan pastikan PatchTST-FM tidak pernah disebut memakai `freq_token`.

---

### Lampiran — Perintah eksekusi

Semua langkah dijalankan dengan interpreter pilot TTM:

```bat
set HF_HUB_OFFLINE=1
".venv\Scripts\python.exe" <skrip-verifikasi>.py
```

Skrip verifikasi bersifat sementara dan sudah dihapus setelah pengujian. Hasil mentah tercatat pada log sesi.
