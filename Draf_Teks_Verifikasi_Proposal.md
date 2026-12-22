# Draf Teks Verifikasi Item Proposal (K03, K04, K05–K12, K14, K19, K22)

Disusun: 14 Oktober 2026
Sumber: dataset baru `TTM/ttm-feasibility/data/raw/*.csv` (proposal), serta spesifikasi sistem di mesin ini.
Catatan: semua angka **diverifikasi langsung dari artefak**, bukan dari draf.

---

## 1. Dataset yang Digunakan

| Atribut | Nilai |
|---|---|
| Lokasi | `D:\Materi Kuliah\SKRIPSI\TTM\ttm-feasibility\data\raw\` |
| Berkas | `BBCA.csv`, `BBRI.csv`, `BMRI.csv`, `BBNI.csv` |
| Log unduh | `D:\Materi Kuliah\SKRIPSI\TTM\ttm-feasibility\data\DOWNLOAD_LOG.md` |
| Script unduh | `D:\Materi Kuliah\SKRIPSI\TTM\ttm-feasibility\fetch_proposal_data.py` |
| Rentang | 2020-01-02 → 2025-12-30 |
| yfinance | 1.7.0 (`auto_adjust=True`) |

> Berkas lama `model/data/raw/*_JK.csv` (2024-09-30 → 2026-09-29) tetap ada tetapi **bukan** dataset proposal.

---

## 2. Ringkasan Status

| Item | Isi | Status | Nilai terverifikasi |
|---|---|---|---|
| K03 | Tanggal unduh data | ✔ | 14 Oktober 2026 |
| K04 | Jumlah window & kontinuitas | ✔ | 236 tanggal per emiten → 944 window |
| K05 | Prosesor | ✔ | AMD Ryzen 5 5600H with Radeon Graphics |
| K06 | Core / thread | ✔ | 6 core fisik, 12 thread logis |
| K07 | CPUs (Docker) | ✔ | 12 |
| K08 | RAM total | ✔ | 15.41 GB (≈ 16 GB) |
| K09 | Total Memory (Docker) | ✔ | 7.46 GiB |
| K10 | Versi & build OS | ✔ | Windows 11 Home SL, 25H2 (Build 26200.9457) |
| K11 | OS Docker + ID image | ✔ | Debian 12 (bookworm) + sha256:404b47ca… |
| K12 | Versi Python | ✔ | 3.12.0 |
| K14 | Harga adjusted? | ✔ | Ya |
| K19 | Standardisasi per window? | ✔ | Ya, sama dengan naskah |
| K22 | Jumlah observasi harian | ✔ | 1.447 per emiten; gap maks 12 hari |

---

## 3. K03 — Tanggal Unduh Data

Catatan dari `DOWNLOAD_LOG.md`:

- Tanggal unduh (UTC): **2026-10-14T14:45:27Z**
- Tanggal unduh (lokal): **2026-10-14T21:45:27** (WIB)
- yfinance 1.7.0, pandas 3.0.6, Python 3.12.0
- Tickers: BBCA.JK, BBRI.JK, BMRI.JK, BBNI.JK
- start `2020-01-01`, end `2026-01-01` (eksklusif), interval `1d`, `auto_adjust=True`

**Teks siap tempel:**
> Data historis harian diunduh dari Yahoo Finance menggunakan pustaka `yfinance` versi 1.7.0 pada **14 Oktober 2026**. Karena repositori kerja tidak menggunakan Git, tanggal unduh dan sidik jari berkas dicatat pada `DOWNLOAD_LOG.md`.

---

## 4. K04 & K22 — Jumlah Window, Kontinuitas, dan Observasi

**Hasil per emiten (`data/raw/*.csv`):**

| Emiten | Baris | Awal | Akhir | Harga kosong | Lompatan terbesar | Baris 2025 |
|---|---|---|---|---|---|---|
| BBCA | 1447 | 2020-01-02 | 2025-12-30 | 0 | 12 hari | 236 |
| BBRI | 1447 | 2020-01-02 | 2025-12-30 | 0 | 12 hari | 236 |
| BMRI | 1447 | 2020-01-02 | 2025-12-30 | 0 | 12 hari | 236 |
| BBNI | 1447 | 2020-01-02 | 2025-12-30 | 0 | 12 hari | 236 |

- Keempat emiten identik tanggal: irisan seluruh tanggal = **1447**.
- Tanggal bersama tahun 2025 = **236** (keempat emiten sama).

**K04 — teks siap tempel:**
> Jumlah window yang seragam untuk keempat emiten adalah **236 tanggal per emiten, atau 236 × 4 = 944 window untuk keempat emiten**.

**K22 — teks siap tempel:**
> Jumlah observasi harian pada **2 Januari 2020 hingga 30 Desember 2025** adalah BBCA **1.447**, BBRI **1.447**, BMRI **1.447**, dan BBNI **1.447**, tanpa nilai harga yang hilang, dan selisih antartanggal terbesar **12 hari kalender**.

---

## 5. K05–K12 — Spesifikasi Komputer dan Docker

### Lingkungan A (komputer Windows)

| Item | Nilai | Sumber |
|---|---|---|
| K05 Prosesor | AMD Ryzen 5 5600H with Radeon Graphics | `Win32_Processor` |
| K06 Core/thread | 6 core fisik, 12 thread logis | `Win32_Processor` |
| K08 RAM total | 15.41 GB (tulis ≈ 16 GB) | `Win32_OperatingSystem` |
| K10 Versi & build | Windows 11 Home Single Language, versi 25H2 (OS Build 26200.9457) | Registry + `Win32_OperatingSystem` |
| K12 Versi Python | 3.12.0 | `.venv\Scripts\python.exe --version` |

**Teks K10 siap tempel:**
> Windows 11 Home Single Language, versi 25H2 (OS Build 26200.9457)

### Lingkungan B (Docker)

Image: `ttm-benchmark:py312-cpu` (base `python:3.12.0-slim-bookworm`).

| Item | Nilai | Sumber |
|---|---|---|
| K07 CPUs | 12 | `docker info` |
| K09 Total Memory | 7.46 GiB | `docker info` |
| K11 OS + ID image | Debian GNU/Linux 12 (bookworm), ID image `sha256:404b47cab726db8d6e0526a8fa1c73937a8cdae5adeb7666a74b15cf0641c7fa` | `cat /etc/os-release`, `docker image inspect` |

Server Docker: Docker Desktop 29.8.0, OSType linux, Kernel `6.6.87.2-microsoft-standard-WSL2`.

**Teks K11 siap tempel:**
> Debian GNU/Linux 12 (bookworm), ID image `sha256:404b47cab726…` (ID lengkap dicantumkan di lampiran)

### Cek "Sama dengan lingkungan A" → SAMA (R5)

| Paket | Lingkungan A | Lingkungan B |
|---|---|---|
| torch | 2.11.0+cpu | 2.11.0+cpu |
| onnx | 1.23.1 | 1.23.1 |
| onnxruntime | 1.30.0 | 1.30.0 |
| numpy | 2.5.3 | 2.5.3 |
| pandas | 3.0.6 | 3.0.6 |
| granite-tsfm | 0.3.9 | 0.3.9 |
| transformers | 5.17.0 | 5.17.0 |
| scikit-learn | 1.7.2 | 1.7.2 |

**Teks siap tempel:**
> Versi pustaka pada Lingkungan A dan Lingkungan B identik (torch 2.11.0+cpu, onnx 1.23.1, onnxruntime 1.30.0, numpy 2.5.3, pandas 3.0.6, granite-tsfm 0.3.9, transformers 5.17.0, scikit-learn 1.7.2), sehingga Tabel 3.3 tidak diubah. `pip check` lolos di dalam image, dan `fc` atas kedua `pip freeze` hanya menemukan perbedaan pada bentuk baris `torch` (wheel lokal vs pin) serta paket `wheel` (alat build base image).

**Artefak pendukung (R5):** `TTM/ttm-feasibility/Dockerfile`, `.dockerignore`, `requirements_ttm.lock`, `freeze_A.txt`, `freeze_B.txt`, `R5_Bukti_Kesamaan_Lingkungan.md`.

---

## 6. K14 — Apakah Harga CSV Sudah Adjusted?

**Ya, sudah adjusted.** Bukti:

- Unduhan memakai `auto_adjust=True` (default yfinance 1.7.0) — tercatat di `DOWNLOAD_LOG.md`.
- CSV hanya memiliki kolom `Close` (tanpa `Adj Close`).
- Uji silang BBCA **2020-01-02**: nilai CSV = **5501.19140625**, cocok dengan **Adj Close** Yahoo (5501.192871), bukan `Close` mentah (6690.0). Kolom `High/Low/Open` juga bernilai pecahan (tanda OHLC disesuaikan).

**Teks siap tempel:**
> Harga yang digunakan adalah *adjusted closing price*. Data diunduh melalui `yfinance` dengan parameter `auto_adjust=True` sehingga kolom `Close` sudah disesuaikan terhadap aksi korporasi; hal ini diverifikasi dengan membandingkan nilai CSV (BBCA, 2 Januari 2020 = 5.501,19) terhadap kolom *Adj Close* Yahoo Finance (5.501,19), yang berbeda dari harga penutupan mentah (6.690,00).

---

## 7. K19 — Apakah Standardisasi Pilot Dihitung per Window?

**Untuk pilot TTM: YA, per window — sama dengan naskah.**

- `feasibility_smoke_bbca.py` (baris 52–60): `mean = context.mean()`, `std = context.std()`, lalu `(context - mean) / std`, dengan `context` = 512 nilai dalam satu window saja.
- `feasibility_ttm_onnx.py` memakai data sintetis (`torch.randn`) tanpa scaler.

**Teks siap tempel:**
> Prosedur ini sama dengan yang dipakai pada implementasi studi pendahuluan.

> ⚠️ Script studi PatchTST-FM (`model/scripts/gate1..gate4`, `prepare_stock_data.py`) **tidak** melakukan standardisasi per window — harga mentah langsung dijadikan `past_values`. Bila naskah mensyaratkan standardisasi per window, prosedur ini perlu ditambahkan.

---

## 8. SHA-256 Berkas Baru (dari `DOWNLOAD_LOG.md`)

| Berkas | Baris | SHA-256 |
|---|---|---|
| BBCA.csv | 1447 | `8382bdbd054ef6ae3ec2e3b73368420755376557f077e486fe26de5420b8f674` |
| BBRI.csv | 1447 | `6d05636d3ce0c66571296aea25dd61362e735f136fa75840f4cfd919b13f54a3` |
| BMRI.csv | 1447 | `fda9dfc4f1c1f36176eda0b7e951815f8bfbc6751444da783c760cdb12362fc5` |
| BBNI.csv | 1447 | `1a18cad5c73a90263dc6ee72a41cf9d32fed746ed05e5d13d2e02deee062e0a8` |

---

## 9. Tindak Lanjut

1. **Tangkapan layar** K05–K12 (sesuai panduan) belum diambil.
2. **Standardisasi PatchTST-FM:** tambahkan standardisasi per window bila naskah mensyaratkannya.
3. Berkas lama `model/data/raw/*_JK.csv` (2024–2026) tidak dipakai untuk klaim proposal.
