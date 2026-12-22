# Panduan Verifikasi `freq_token` pada Uji Coba (Pilot)

| | |
|---|---|
| **Tujuan** | Membuktikan bahwa nilai `freq_token` yang **benar-benar masuk ke model** pada pilot Anda sudah tepat, sumbernya jelas, dan **sama** di PyTorch dan ONNX Runtime |
| **Model** | `ibm-granite/granite-timeseries-ttm-r2`, revisi `512-48-ft-r2.1` |
| **Disusun** | 14 Oktober 2026 |
| **Hasil yang dibawa ke proposal** | Satu tabel bukti (Langkah 8) dan satu kalimat di subbab 3.4 (Bagian 5) |

---

## 1. Yang sudah terverifikasi dari sumber resmi

Pemetaan frekuensi → token pada kode `granite-tsfm` (`tsfm_public/toolkit/time_series_preprocessor.py`, branch `main`, dibaca 14 Oktober 2026):

| Kunci frekuensi | Token | Keterangan |
|---|---|---|
| `oov` | **0** | Out-of-vocabulary (frekuensi tak dikenali) |
| `min` | 1 | Per menit |
| `2min` | 2 | |
| `5min` | 3 | |
| `10min` | 4 | |
| `15min` | 5 | |
| `30min` | 6 | |
| `h`, `H` | 7 | Per jam |
| `d`, `D` | **8** | **Harian** |
| `W` | 9 | Mingguan |

Dua fakta lain dari kode yang sama:
- Jika kunci frekuensi **tidak ditemukan** dalam pemetaan, fungsi `get_frequency_token` **jatuh ke token `oov` (0)** dan hanya mencatat peringatan di log. Tidak ada error.
- Model card IBM menyebut bahwa rilis r2.1 menambah dukungan resolusi harian dan mingguan, dan merujuk `DEFAULT_FREQUENCY_MAPPING` untuk nilai token.

**Kesimpulan sementara:** untuk data harian, nilai yang benar menurut kode resmi adalah **8**, sama dengan yang tertulis di Gambar 3.2 draf Anda. Tetapi yang perlu dibuktikan adalah bahwa **nilai 8 itulah yang benar-benar dikirim ke model**, bukan 0 akibat fallback diam-diam.

> **Catatan.** Pemetaan di atas adalah isi branch `main` saat saya membacanya. **Versi paket yang terpasang di komputer Anda yang menentukan**, dan versi lama bisa berbeda. Karena itu Langkah 1 wajib.

---

## 2. Risiko yang diperiksa

| # | Risiko | Mengapa berbahaya |
|---|---|---|
| R1 | Token **diinferensi otomatis** dari kolom tanggal | Data bursa adalah hari kerja dengan celah libur. Frekuensi yang terdeteksi bisa tidak ada di pemetaan, sehingga token menjadi 0 tanpa error |
| R2 | Versi `granite-tsfm` berbeda dari yang Anda kira | Pemetaan bisa berbeda pada versi lama |
| R3 | `frequency_token_vocab_size` pada config model ≤ nilai token | Token di luar kosakata menyebabkan error atau perilaku tak terduga |
| R4 | Token **tidak dikirim** (`None`) | Perilaku bawaan bergantung versi; jangan diandalkan |
| R5 | Tipe atau bentuk token salah | Harus bilangan bulat (`long`) dengan bentuk `[batch]` |
| R6 | Pada ONNX, token **tertanam sebagai konstanta** atau nilainya berbeda dari PyTorch | Perbandingan PyTorch–ONNX menjadi tidak apel-ke-apel |
| R7 | Batch > 1: bentuk token tidak mengikuti ukuran batch | Ekspor batch 8 dan 32 bisa gagal atau salah |

---

## 3. Langkah verifikasi

Jalankan di **lingkungan yang sama dengan pilot Anda**. Simpan keluaran setiap langkah (salin ke log atau tangkapan layar) untuk Langkah 8.

### Langkah 1 — Versi paket dan pemetaan yang terpasang

```python
import importlib.metadata as md
print("granite-tsfm :", md.version("granite-tsfm"))
print("transformers :", md.version("transformers"))
print("torch        :", md.version("torch"))

from tsfm_public.toolkit.time_series_preprocessor import DEFAULT_FREQUENCY_MAPPING
print(DEFAULT_FREQUENCY_MAPPING)
print({k: v for k, v in DEFAULT_FREQUENCY_MAPPING.items() if k in ("d", "D", "W", "h", "H")})
```

**Lolos jika:** kunci `D` (dan/atau `d`) ada dan nilainya **8**. Jika berbeda dari tabel Bagian 1, **berhenti**, catat versi paket, dan pakai nilai dari pemetaan yang terpasang.

### Langkah 2 — Konfigurasi model

```python
from tsfm_public import TinyTimeMixerForPrediction

model = TinyTimeMixerForPrediction.from_pretrained(
    "ibm-granite/granite-timeseries-ttm-r2", revision="512-48-ft-r2.1"
)
cfg = model.config
print("context_length            :", cfg.context_length)
print("prediction_length         :", cfg.prediction_length)
print("resolution_prefix_tuning  :", cfg.resolution_prefix_tuning)
print("frequency_token_vocab_size:", cfg.frequency_token_vocab_size)
print("jumlah parameter          :", sum(p.numel() for p in model.parameters()))
```

**Lolos jika:**
- `context_length` = 512 dan `prediction_length` = 48.
- `resolution_prefix_tuning` = `True` (varian "ft" memakai frequency prefix tuning).
- `frequency_token_vocab_size` **> 8** (minimal 9, agar token 8 valid).

Catat juga jumlah parameter dan hash revisi model untuk Lembar Fakta.

### Langkah 3 — Lacak dari mana nilai token berasal di kode pilot

PowerShell (Windows):

```powershell
Get-ChildItem -Recurse -Include *.py,*.ipynb | Select-String -Pattern "freq_token|frequency_token|get_frequency_token|frequency_mapping|\.freq\b"
```

Bash/WSL:

```bash
grep -rn "freq_token\|frequency_token\|get_frequency_token\|frequency_mapping" --include="*.py" --include="*.ipynb" .
```

Cocokkan temuan Anda dengan tabel ini:

| Temuan di kode | Artinya | Tindakan |
|---|---|---|
| `freq_token = 8` atau `torch.full(..., 8)` ditulis langsung | Token **eksplisit** | Lanjut. Ini kondisi terbaik |
| `get_frequency_token("D")` | Dari pemetaan | Lanjut ke Langkah 4 untuk memastikan hasilnya 8 |
| Token dari `ts_preprocessor.freq` atau `use_frequency_token=True` | **Diinferensi otomatis** | **Wajib** Langkah 4. Risiko R1 |
| Tidak ada penyebutan token | Token `None` atau default | Risiko R4. Jalankan pilot ulang dengan token eksplisit |

### Langkah 4 — Apa yang dihasilkan inferensi otomatis pada data Anda

```python
import pandas as pd
from tsfm_public.toolkit.time_series_preprocessor import TimeSeriesPreprocessor

df = pd.read_csv("BBCA_adj_close.csv", parse_dates=["Date"])  # sesuaikan nama file dan kolom
tsp = TimeSeriesPreprocessor(
    timestamp_column="Date",
    id_columns=[],
    target_columns=["Adj Close"],      # sesuaikan
    context_length=512,
    prediction_length=48,
    scaling=True,
)
tsp.train(df)

print("frekuensi terdeteksi :", repr(tsp.freq))
print("token (dari terdeteksi):", tsp.get_frequency_token(str(tsp.freq)))
print("token untuk 'D'      :", tsp.get_frequency_token("D"))
```

**Cara membaca:**
- Jika token dari frekuensi terdeteksi = **8** → inferensi otomatis aman.
- Jika **0** → pilot Anda **bisa saja** berjalan dengan token `oov`. Periksa log pilot untuk peringatan "Frequency token … was not found". Jika ada, perbaiki dengan token eksplisit 8 dan ulangi pilot.
- Jika nilai lain → cari penyebabnya sebelum melanjutkan.

### Langkah 5 — Pengiriman token ke model (tipe dan bentuk)

```python
import torch

x = torch.randn(1, 512, 1)                          # input uji [batch, context, channel]
tok = torch.tensor([8], dtype=torch.long)           # bentuk [batch]
with torch.inference_mode():
    out = model(past_values=x, freq_token=tok)
print("bentuk keluaran:", out.prediction_outputs.shape)   # harapan: [1, 48, 1]

# Untuk batch > 1, bentuk token harus [b]
for b in (8, 32):
    xb = torch.randn(b, 512, 1)
    tb = torch.full((b,), 8, dtype=torch.long)
    with torch.inference_mode():
        ob = model(past_values=xb, freq_token=tb)
    print(b, ob.prediction_outputs.shape)             # harapan: [b, 48, 1]
```

**Lolos jika:** semua bentuk keluaran sesuai dan tidak ada error.

### Langkah 6 — Uji sensitivitas token (hanya data 2024, bukan window evaluasi 2025)

Tujuan: memastikan token **berpengaruh** pada keluaran, sehingga memilih token yang salah (misalnya 0) memang akan mengubah hasil.

```python
import numpy as np, torch

def make_windows(prices: np.ndarray, start_idx: int, end_idx: int, L: int = 512):
    xs = []
    for t in range(start_idx, end_idx):
        ctx = prices[t - L:t].astype("float32")
        mu, sd = ctx.mean(), ctx.std()
        sd = sd if sd > 0 else 1.0
        xs.append(((ctx - mu) / sd)[:, None])
    return torch.tensor(np.stack(xs))      # [N, 512, 1]

# x_2024 = make_windows(harga_adjusted, idx_awal_2024, idx_akhir_2024)   # isi indeks sesuai data Anda

def pred_h1(x, token):
    t = torch.full((x.shape[0],), token, dtype=torch.long)
    with torch.inference_mode():
        return model(past_values=x, freq_token=t).prediction_outputs[:, 0, 0].numpy()

base = pred_h1(x_2024, 8)
for token in range(0, 10):
    try:
        y = pred_h1(x_2024, token)
        print(token, "maks |selisih| vs token 8:", float(np.abs(y - base).max()),
              "| rata-rata:", float(np.abs(y - base).mean()))
    except Exception as e:
        print(token, "gagal:", type(e).__name__, e)
```

**Cara membaca:**
- Selisih **besar** antara token 8 dan token 0 → token berpengaruh nyata; memakai 0 secara tidak sengaja akan mengubah hasil pilot.
- Selisih **≈ 0** → token hampir tidak berpengaruh pada checkpoint ini. Tulis temuan itu apa adanya; tetap pakai 8 karena itu nilai yang sesuai frekuensi data.
- Token ≥ `frequency_token_vocab_size` akan gagal. Itu wajar.

> **Aturan penting.** Token ditetapkan dari **frekuensi data** (harian → 8). **Jangan** memilih token yang kebetulan memberi error terendah. Itu adalah penyetelan hiperparameter diam-diam. Uji ini hanya untuk memahami sensitivitas.

### Langkah 7 — Token pada ONNX (R6)

```python
import onnx, onnxruntime as ort

path = "ttm_b1.onnx"   # sesuaikan; ulangi untuk file batch 8 dan 32
m = onnx.load(path, load_external_data=False)
for i in m.graph.input:
    dims = [d.dim_value if d.dim_value else d.dim_param for d in i.type.tensor_type.shape.dim]
    print("input:", i.name, "| dtype onnx:", i.type.tensor_type.elem_type, "| shape:", dims)

sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
print([(i.name, i.type, i.shape) for i in sess.get_inputs()])
```

**Harapan:** ada dua input, `past_values` (float32) dan `freq_token` (int64, bentuk `[batch]`).

**Jika `freq_token` TIDAK muncul sebagai input** (berarti tertanam sebagai konstanta), cari nilai yang tertanam dengan membandingkan keluaran ONNX dengan PyTorch untuk tiap token:

```python
import numpy as np
x_np = x_2024[:16].numpy().astype("float32")           # beberapa window
y_ort = sess.run(None, {"past_values": x_np})[0][:, 0, 0]
for token in range(0, 10):
    try:
        y_pt = pred_h1(torch.tensor(x_np), token)
        print(token, "maks |selisih| ORT vs PyTorch:", float(np.abs(y_ort - y_pt).max()))
    except Exception as e:
        print(token, "gagal:", type(e).__name__)
```

Token dengan selisih terkecil adalah token yang tertanam. **Harus 8.** Jika bukan, ekspor ulang dengan token yang benar.

**Jika `freq_token` ada sebagai input:** jalankan ORT dengan `np.full((b,), 8, dtype=np.int64)` dan pastikan keluarannya cocok dengan PyTorch memakai token 8 (dalam toleransi fidelity Anda).

### Langkah 8 — Rekam bukti

Salin tabel ini ke catatan eksperimen dan lampirkan keluaran/log sebagai bukti.

| Item | Hasil | Bukti (file/log) | Lolos? |
|---|---|---|---|
| Versi `granite-tsfm` | ___ | keluaran Langkah 1 | ☐ |
| Nilai `DEFAULT_FREQUENCY_MAPPING["D"]` pada versi terpasang | ___ | keluaran Langkah 1 | ☐ |
| `frequency_token_vocab_size` pada config | ___ | keluaran Langkah 2 | ☐ |
| `resolution_prefix_tuning` | ___ | keluaran Langkah 2 | ☐ |
| Asal token di kode pilot (eksplisit / dari pemetaan / otomatis / tidak ada) | ___ | hasil pencarian Langkah 3 | ☐ |
| Token yang dihasilkan inferensi otomatis | ___ | keluaran Langkah 4 | ☐ |
| Ada peringatan "Frequency token … not found" di log pilot? | ya / tidak | log pilot | ☐ |
| Bentuk dan tipe token (batch 1, 8, 32) | ___ | keluaran Langkah 5 | ☐ |
| Selisih keluaran token 8 vs token 0 (data 2024) | ___ | keluaran Langkah 6 | ☐ |
| `freq_token` pada ONNX: input atau konstanta | ___ | keluaran Langkah 7 | ☐ |
| Token efektif pada ONNX | ___ | keluaran Langkah 7 | ☐ |
| **Nilai akhir yang dipakai di pilot** | **___** | semua di atas | ☐ |

---

## 4. Pohon keputusan

| Temuan | Tindakan |
|---|---|
| Token eksplisit = 8, ONNX cocok, tanpa peringatan | **Selesai.** Isi Bagian 5 |
| Token otomatis menghasilkan 8 | Selesai, tetapi **lebih baik tetapkan eksplisit 8** agar tidak bergantung versi |
| Token otomatis menghasilkan 0, atau ada peringatan di log | Pilot **terkontaminasi**. Tetapkan token eksplisit 8, **jalankan ulang pilot** (ekspor, fidelity, uji asap), lalu perbarui subbab 3.12 |
| Pemetaan versi terpasang berbeda dari Bagian 1 | Pakai nilai dari versi Anda, tulis versinya, dan perbarui Lembar Fakta |
| ONNX memakai token berbeda dari PyTorch | Ekspor ulang ONNX; perbandingan fidelity sebelumnya **tidak valid** |
| `frequency_token_vocab_size` ≤ 8 | Periksa revisi model; kemungkinan revisi yang salah (bukan `512-48-ft-r2.1`) |

---

## 5. Teks siap pakai (sesuaikan setelah Langkah 8 selesai)

**Untuk subbab 3.4 (Model dan ekspor):**

> Model dijalankan dengan `freq_token = [ISI: nilai akhir]`, yaitu kode frekuensi harian ("D") pada `DEFAULT_FREQUENCY_MAPPING` pustaka `granite-tsfm` versi [ISI: versi]. Nilai ini ditetapkan secara eksplisit, tidak diinferensi otomatis dari data, dan diberikan dalam bentuk tensor bilangan bulat berukuran `[batch]` yang identik untuk PyTorch dan ONNX Runtime pada setiap batch size. Pada model ONNX, `freq_token` [ISI: tersedia sebagai input / tertanam sebagai konstanta] dan nilai efektifnya diverifikasi sama dengan PyTorch. Varian `512-48-ft-r2.1` memakai *frequency prefix tuning* sehingga token frekuensi berpengaruh pada keluaran; hal ini diperiksa pada data 2024 yang berada di luar *evaluation window*.

**Untuk Lembar Fakta Tetap (Draf_Bab1_dan_Spesifikasi_Bab3.md, Bagian C):**

```text
- freq_token = [ISI: nilai akhir; kode frekuensi harian "D" pada DEFAULT_FREQUENCY_MAPPING granite-tsfm versi [ISI]]; ditetapkan eksplisit; tipe long, bentuk [batch]; diverifikasi sama di PyTorch dan ONNX.
```

**Untuk subbab 3.12 (Hasil studi pendahuluan):** tambahkan satu baris pada tabel pilot: "Verifikasi `freq_token`: [ISI: nilai], bukti: [ISI: lokasi log]".

---

## 6. Catatan keterbatasan yang perlu ditulis

Token "harian" pada model dilatih untuk deret dengan interval satu hari. Data bursa Anda adalah **hari bursa** (tanpa akhir pekan dan hari libur), sehingga jarak antar-observasi tidak selalu satu hari kalender. Pemetaan yang tersedia tidak punya kode khusus hari kerja. Tulis di subbab 3.11 (ancaman validitas): "Data diperlakukan sebagai deret berfrekuensi harian dengan kode `D`; celah akhir pekan dan hari libur bursa tidak dimodelkan secara eksplisit." Hal ini juga berlaku pada penelitian lain yang memakai data bursa, jadi bukan kelemahan yang khas pada penelitian Anda, tetapi tetap perlu diakui.

---

## 7. Checklist

- [ ] Langkah 1: versi paket dan nilai `D` pada pemetaan tercatat
- [ ] Langkah 2: config model sesuai (vocab size > 8, prefix tuning aktif)
- [ ] Langkah 3: asal token di kode pilot diketahui
- [ ] Langkah 4: token hasil inferensi otomatis diperiksa
- [ ] Langkah 5: tipe dan bentuk token benar untuk batch 1, 8, 32
- [ ] Langkah 6: sensitivitas token diuji pada data 2024 (bukan window evaluasi)
- [ ] Langkah 7: token pada ONNX diverifikasi untuk setiap file batch
- [ ] Langkah 8: tabel bukti terisi dan log disimpan di repositori
- [ ] Teks Bagian 5 dipasang di subbab 3.4, Lembar Fakta, dan 3.12
- [ ] Jika pilot terkontaminasi: pilot diulang dan subbab 3.12 diperbarui

---

**Sumber yang dibaca untuk dokumen ini:** kode `tsfm_public/toolkit/time_series_preprocessor.py` (repositori `ibm-granite/granite-tsfm`, branch `main`) dan model card `ibm-granite/granite-timeseries-ttm-r2` di Hugging Face. Nama atribut model (`resolution_prefix_tuning`, `frequency_token_vocab_size`, `prediction_outputs`) mengikuti dokumentasi dan config yang saya lihat; **jika ada nama yang berbeda pada versi Anda, sesuaikan mengikuti pesan error.** Potongan kode di atas belum saya jalankan di lingkungan Anda.
