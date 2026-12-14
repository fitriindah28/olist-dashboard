# 📦 Olist E-Commerce Analytics Dashboard

**🔗 Demo langsung: [olist-dashboard-olist-fitri.streamlit.app](https://olist-dashboard-olist-fitri.streamlit.app)**

Dashboard analitik end-to-end berbasis **data transaksi asli** marketplace Olist (Brasil): ~98 ribu pesanan, Januari 2017 – Agustus 2018. Dashboard ini mencakup empat level analitik:

| Level | Pertanyaan | Implementasi |
|---|---|---|
| 📊 **Deskriptif** | Apa yang terjadi? | KPI, tren bulanan, kategori & negara bagian teratas, sebaran rating, rasio ongkir |
| 🔮 **Prediktif** | Kalau bulan X biayanya sekian, bulan depan seperti apa? | Forecast omzet bulan depan per kategori (diuji walk-forward) + simulasi skenario biaya (ongkir, harga, keterlambatan) |
| 🔍 **Diagnostik** | Kenapa X tinggi? | Dekomposisi perubahan omzet, regresi penyebab rating buruk, analisis keterlambatan, analisis penyebab ongkir |
| 🤖 **Preskriptif** | Apa yang harus dilakukan? | Agen AI (Claude, *tool use*) yang memanggil sendiri fungsi analisis di atas, menguji opsi lewat simulasi, lalu merekomendasikan keputusan |

![Prediktif](docs/prediktif.png)

## Temuan utama (dari data asli)

- **Keterlambatan adalah penyebab utama rating buruk.** Pesanan yang telat 3–10 hari mendapat rating 1–2 bintang di 67% kasus, sedangkan pesanan yang tiba >10 hari lebih cepat dari estimasi hanya 9%. Setelah faktor lain dikontrol, status telat menaikkan peluang rating buruk sekitar **34 poin persen**.
- **Keterlambatan naik saat volume tinggi** (korelasi r = 0,54). Puncaknya terjadi pada Februari–Maret 2018 (16–20%) dan November 2017 (Black Friday, 14%).
- **Ongkir didorong oleh jarak.** Kalau penjual dan pembeli berada di negara bagian yang sama, ongkir ~33% lebih murah. Negara bagian di utara/timur laut (MA, PI, SE) punya rasio ongkir/harga tertinggi (>24%).
- **Biaya kirim berkaitan dengan omzet.** Di dalam satu kategori, kenaikan rasio ongkir 1 poin persen berasosiasi dengan omzet ≈ −2,7% (CI 95%: −4,4% s/d −1,1%; panel *two-way fixed effects*).

## Cara menjalankan

```bash
git clone https://github.com/fitriindah28/olist-dashboard.git
cd olist-dashboard
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

> **Windows dengan Smart App Control:** selalu pakai `python -m pip` dan `python -m streamlit` (bukan `pip` / `streamlit` langsung), karena file `pip.exe` / `streamlit.exe` bisa diblokir. Kalau `.venv\Scripts\activate` ditolak, jalankan sekali: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned -Force`.

Data olahan (`data/processed/`) sudah ikut di repo, jadi aplikasi langsung jalan. Kalau ingin membangun ulang dari data mentah:

```bash
# Butuh kredensial Kaggle: ~/.kaggle/kaggle.json, atau env KAGGLE_USERNAME & KAGGLE_KEY
python scripts/download_data.py
python scripts/build_dataset.py
pytest -q
```

### Mengaktifkan agen AI

Isi API key Anthropic di sidebar, atau set env var:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-sonnet-5-5   # opsional
```

Tanpa API key, tab Preskriptif tetap berfungsi dalam **mode rule-based**. Mode ini memakai tools yang sama, tetapi keputusannya disusun dari aturan tetap.

Untuk deploy di **Streamlit Community Cloud**, simpan key di *App settings → Secrets* sebagai `ANTHROPIC_API_KEY = "..."`. Streamlit otomatis mengekspos secret tingkat atas sebagai environment variable.

## Metodologi

**Data.** Bulan sebelum Januari 2017 dan setelah Agustus 2018 dibuang karena hampir kosong (awal dan akhir pengumpulan data). Pesanan berstatus *canceled* dan *unavailable* juga dikeluarkan. Omzet = harga barang (tanpa ongkir), dalam BRL.

**Prediksi.** Ada empat model kandidat: naive, rata-rata 3 bulan, Ridge (momentum + efek November), dan blend. Semuanya dibandingkan lewat **backtest walk-forward**: setiap bulan model dilatih ulang hanya dengan data sebelumnya, lalu memprediksi bulan berikutnya. Dashboard otomatis memakai model dengan error terendah dan menampilkan tabel perbandingannya. Error total bulanan ±12%. Ini temuan yang jujur: omzet bulanan sangat persisten, sehingga model canggih hanya sedikit lebih baik dari baseline naive. Lonjakan Black Friday tidak bisa diprediksi karena data hanya memuat satu kali November.

**Skenario biaya.** Efek ongkir, harga, dan keterlambatan terhadap omzet diestimasi dengan regresi panel *two-way fixed effects* (kategori + bulan, 40 kategori terbesar, SE di-cluster per kategori). Elastisitas ini lalu diterapkan ke prediksi baseline. Ini **asosiasi**, bukan hasil eksperimen; efek keterlambatan ke omzet tidak signifikan secara statistik dan ditandai begitu di dashboard.

**Diagnostik.**
- Rating buruk: *linear probability model* dengan efek bulan dan SE robust.
- Ongkir: regresi log-log terhadap berat, harga, dan "satu negara bagian", dengan efek negara bagian.
- Perubahan omzet: dipecah menjadi efek jumlah pesanan dan efek nilai per pesanan (dekomposisi titik tengah).

**Tanpa library kompilasi tambahan.** Regresi (OLS/WLS dengan SE robust & cluster) dan ridge ditulis dengan numpy di `src/olist/stats.py`, supaya proyek tetap jalan di Windows yang memblokir DLL dari statsmodels/scikit-learn. Tes membandingkan hasilnya dengan statsmodels/scikit-learn bila keduanya terpasang. Data olahan tersedia dalam parquet dan CSV (cadangan bila pyarrow tidak bisa dimuat).

**Agen AI.** File `src/olist/agent.py` mendefinisikan 7 tools: `get_kpi_overview`, `get_monthly_trend`, `get_category_table`, `get_state_table`, `get_diagnostics`, `get_forecast`, `simulate_scenario`. Claude menentukan sendiri tools mana yang dipanggil. Semua langkah dan data yang dipakai agen ditampilkan di UI supaya keputusannya bisa diaudit.

## Struktur

```
├── app.py                    # Dashboard Streamlit (4 tab)
├── src/olist/
│   ├── data.py               # load CSV mentah → tabel fakta per item
│   ├── metrics.py            # agregasi deskriptif
│   ├── forecast.py           # backtest, forecast, elastisitas, skenario
│   ├── diagnostics.py        # analisis "kenapa"
│   ├── stats.py              # OLS/WLS & ridge (numpy murni)
│   └── agent.py              # agen AI (tool use) + fallback rule-based
├── scripts/
│   ├── download_data.py      # unduh dari Kaggle
│   └── build_dataset.py      # bangun data/processed
├── data/processed/           # data olahan (ikut di repo)
├── tests/test_pipeline.py
└── docs/                     # screenshot
```

## Sumber data & lisensi

- Data: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Olist, Kaggle). Data komersial asli yang sudah dianonimkan. Lisensi **CC BY-NC-SA 4.0**: wajib atribusi, non-komersial, dan turunan data memakai lisensi yang sama. Data olahan di `data/processed/` tunduk pada lisensi tersebut.
- Kode: MIT (lihat `LICENSE`).
