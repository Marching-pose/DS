# Proyek Analisis Data & Machine Learning: UMKM Marching Pose

- **Tim Capstone:** A26-CS056
- **Mitra UMKM:** Marching Pose (Pengadaan Alat Drumband dan Seragam Drumband, D.I. Yogyakarta)
- **Program:** Asah 2026 led by Dicoding supported by GoTo
- **Role:** Data Science Specialist
- **Dataset:** `data/raw/data_asli.csv` (149 transaksi riil UMKM Jan 2025 – Jul 2026), `data/raw/data_simulasi.csv` (6.000 transaksi simulasi ekonomi makro RI Jan 2015 – Nov 2026), `data/processed/data_gabungan.csv` (6.149 baris gabungan), `data/processed/data_faq.csv` (127 baris FAQ dan intent chatbot), serta `data/processed/data_dictionary.csv` (kamus data 34 kolom).

---

## Tech Stack

| Komponen | Teknologi / Library | Kegunaan |
| :--- | :--- | :--- |
| **Bahasa & Notebook** | Python 3.12+, Jupyter Notebook (`nbformat`) | Eksplorasi data, analisis statistik, dan dokumentasi eksperimen di [notebook.ipynb](notebook.ipynb) |
| **Pengolahan Data** | `pandas`, `numpy`, `openpyxl` | Pembacaan dan ekspor `.xlsx`/`.csv`, pembersihan teks/tanggal, agregasi EDA & RFM, serta *feature engineering* |
| **Visualisasi (Notebook)** | `matplotlib`, `seaborn` | Grafik pendukung jawaban PB1–PB4, Confusion Matrix, dan kurva evaluasi peramalan |
| **Dasbor Interaktif** | `streamlit` (>=1.57), `plotly` | Aplikasi dasbor 8 halaman dengan navigasi sidebar, multi-filter, unggah file `.csv`/`.xlsx`, dan mode `?embed=true` untuk `<iframe>` |
| **Machine Learning** | `scikit-learn` | `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `LogisticRegression`, `RandomForestClassifier`, `Ridge`, `RandomForestRegressor`, dan metrik evaluasi |
| **Serialisasi & Handoff** | `joblib`, JSON, CSV | Penyimpanan model (`models/*.joblib`), modul inferensi API ([models/predict.py](models/predict.py)), *knowledge base* chatbot (`genai_catalog_kb.json`), dan dataset olahan (`data/processed/*`) |
| **Deployment Dasbor** | Streamlit Community Cloud | Hosting publik dasbor ([url.txt](url.txt)) untuk integrasi ke aplikasi web tim Full-Stack |

---

## Ringkasan Pemenuhan Kriteria Capstone

### A. Data Science
- [x] **Identifikasi masalah UMKM dan peran data dalam solusi tim:** Dijelaskan pada Bab 1 dan Bagian 1 [notebook.ipynb](notebook.ipynb).
- [x] **Perumusan pertanyaan bisnis (kerangka SMART):** 4 pertanyaan bisnis pada Bab 2 dan Bagian 2 [notebook.ipynb](notebook.ipynb).
- [x] **Pengolahan data (*Data Wrangling*):** Tahap *Gathering*, *Assessing* (6 temuan kualitas data), dan *Cleaning* di [notebook.ipynb](notebook.ipynb).
- [x] **Analisis untuk menjawab pertanyaan bisnis:** EDA portofolio produk, tren musiman, segmen & 7 wilayah, dampak COVID-19 & inflasi 2015–2026, serta segmentasi RFM di [notebook.ipynb](notebook.ipynb).
- [x] **Temuan dan rekomendasi:** 4 visualisasi utama dan 4 rekomendasi tindak lanjut pada Bab 5 & 6.
- [x] **Penyediaan data untuk tim lain:** [dashboard/main_data.csv](dashboard/main_data.csv), [data/processed/data_gabungan.csv](data/processed/data_gabungan.csv), [data/processed/data_faq.csv](data/processed/data_faq.csv), serta panduan penggunaannya di Bab 7.
- [x] **Pemeriksaan ketepatan data:** Validasi matematis pada 6.149 baris, rentang waktu, dan pemisahan data riil vs simulasi di Bab 9.

### B. Dasbor Pemantauan Bisnis
- [x] **Dasbor interaktif:** Dibangun dengan Streamlit dan Plotly di [dashboard/dashboard.py](dashboard/dashboard.py) (8 halaman navigasi sidebar).
- [x] **Indikator bisnis dan filter:** 5 KPI utama (Total Omzet, Total Pesanan, Unit Terjual, AOV, Repeat Order Rate) serta filter lingkup data, kalender tanggal, kategori produk, wilayah, dan segmen pelanggan.
- [x] **Pembaruan data:** Fitur `st.file_uploader` di sidebar mendukung unggahan `.csv` maupun `.xlsx` (termasuk sheet `Data_Mentah_Pesanan`) dengan perhitungan otomatis `Total_Harga`.
- [x] **Prioritas data primer UMKM:** Tampilan default menampilkan 149 data riil UMKM, dilengkapi pilihan berpindah lingkup data dan catatan transparansi saat membuka data simulasi 2015–2026.
- [x] **Integrasi dasbor ke aplikasi web (tim Full-Stack):** Mode `?embed=true`, potongan kode `<iframe>`, dan deployment Streamlit Cloud ([url.txt](url.txt)) telah diintegrasikan ke aplikasi web tim Full-Stack.

### C. Penyediaan Data untuk Model AI
- [x] **Format data dan dokumentasi batasan data simulasi (tim Gen AI):** Tersedia [data/processed/data_faq.csv](data/processed/data_faq.csv) (127 baris, 4 kelas `intent`, label `status` validasi) dan [data/processed/genai_catalog_kb.json](data/processed/genai_catalog_kb.json), disertai penjelasan batasan data simulasi di [notebook.ipynb](notebook.ipynb), halaman Makro & Inflasi (PB4) dasbor, dan Bab 4 README.
- [x] **Pelabelan dan *feature engineering*:** Fitur waktu siklis Sin/Cos, indikator musim puncak Juni–Agustus (`Is_Peak_Season`), indikator pandemi (`Is_Covid`), lag waktu (`Lag_1_Unit`, `Lag_2_Unit`, `Lag_12_Unit`, `Rolling_3M_Unit`), target biner `Is_High_Priority`, serta label `intent` dan `status` FAQ.
- [x] **Kamus data (*Data Dictionary*):** 34 kolom transaksi, fitur ML, dan FAQ terdokumentasi di [data/processed/data_dictionary.csv](data/processed/data_dictionary.csv), Bab 7 README, dan Bagian 8 [notebook.ipynb](notebook.ipynb).
- [x] **Pembagian data train/test bebas *data leakage*:** *Time-Series Split* 80:20 kronologis untuk peramalan serta *Stratified Split* 80:20 untuk klasifikasi prioritas dan intent FAQ; seluruh fitur lag memakai `shift >= 1` dan encoder hanya di-`fit` pada data latih.

### D. Model Prediksi untuk Fitur Aplikasi
- [x] **Pengembangan model klasifikasi dan peramalan:** Klasifikasi prioritas pesanan (Logistic Regression & Random Forest) dan peramalan unit bulanan (Ridge Regression & Random Forest Regressor).
- [x] **Evaluasi pengaruh *feature engineering* (Before vs After FE):** Pada klasifikasi, F1-Score naik dari 0,0000 ke 0,9429 (Accuracy 99,67%). Pada peramalan, Ridge R² naik dari -0,2935 ke +0,6118 (MAE turun 37,4%), dan Random Forest R² naik ke +0,6962.
- [x] **Pengujian pada data test:** Dievaluasi dengan Accuracy, Precision, Recall, F1-Score, Confusion Matrix, MAE, RMSE, MAPE, dan R² Score.
- [x] **Perbandingan model dan keterbatasannya:** Perbandingan model linier vs ensemble pohon, keterbatasan ekstrapolasi pohon keputusan, dan batasan data sintetis dibahas di Bagian 11 notebook dan Bab 8 README.

---

## 1. Identifikasi Masalah UMKM dan Peran Data Science

### Profil Mitra UMKM
**Marching Pose** adalah usaha produksi dan penjualan alat drumband/marching band beserta seragam drumband yang berbasis di D.I. Yogyakarta. Pelanggannya berasal dari sekolah (TK, SD, SMP, SMA, SMK, dan sekolah kedinasan/taruna), instansi pemerintah, komunitas, hingga toko alat musik di 7 wilayah Indonesia.

### Permasalahan Operasional Utama
1. **Pencatatan pesanan masih manual:** Transaksi masih tersebar di nota fisik dan percakapan WhatsApp, sehingga riwayat pelanggan, detail ukuran seragam custom, dan peluang *repeat order* sulit dilacak.
2. **Belum ada katalog produk terpusat:** Calon pembeli sering menanyakan harga, spesifikasi paket, dan ketersediaan barang secara berulang melalui chat sehingga konsultasi pra-penjualan memakan waktu lama.
3. **Antrean produksi saat musim ramai:** Lonjakan permintaan mengikuti kalender sekolah (Tahun Ajaran Baru dan lomba), peringatan HUT RI (Juni–Agustus), momen Takbiran menjelang Idul Fitri, dan tutup anggaran dinas (Desember).
4. **Dominasi pembeli luar daerah (65,59% omzet riil) dan perubahan harga:** Sebagian besar omzet datang dari luar D.I. Yogyakarta yang memerlukan kejelasan ongkos kirim kargo antarpulau. Sementara itu, perubahan harga bahan baku, inflasi, dan risiko guncangan seperti pandemi COVID-19 membutuhkan perencanaan kapasitas dan peninjauan harga berbasis data.

### Peran Data Science dalam Solusi Tim
- **Analisis data transaksi riil:** Memetakan produk unggulan, tren bulanan, segmen pelanggan, sebaran 7 wilayah, dan klaster RFM dari 149 transaksi nyata UMKM.
- **Pemodelan makroekonomi dan peramalan:** Memanfaatkan 6.000 data simulasi berkalibrasi ekonomi makro RI (2015–2026) secara terpisah untuk analisis dampak pandemi, kenaikan harga, klasifikasi prioritas produksi, dan peramalan kebutuhan unit bulanan.
- **Penyediaan sumber data bersih (`main_data.csv`):** Menjadi acuan skema basis data PostgreSQL untuk tim Full-Stack Developer serta bahan *knowledge base* chatbot untuk tim Gen AI Engineer.

---

## 2. Pertanyaan Bisnis (Kerangka SMART)

Empat pertanyaan bisnis disusun menggunakan kerangka SMART (*Specific, Measurable, Action-Oriented, Relevant, Time-bound*) sesuai cakupan dataset (6.149 baris, 2015–2026):

### Pertanyaan Bisnis 1 (Portofolio Produk & Kontribusi Omzet - Data Riil)
> "Kategori produk dan item spesifik apa saja yang memberikan kontribusi omzet terbesar serta volume unit fisik tertinggi pada catatan transaksi riil operasional UMKM Marching Pose periode Januari 2025 hingga Juli 2026?"
- **Specific:** Mengidentifikasi kategori penyumbang omzet utama dan item terlaris.
- **Measurable:** Total omzet (Rp), kuantitas unit (pcs), frekuensi pesanan, AOV, dan persentase kontribusi terhadap total omzet riil (Rp 333,23 juta).
- **Action-Oriented:** Menentukan penataan produk utama (*Hero Section*) di katalog web MVP serta prioritas stok kain konveksi dan paket instrumen.
- **Relevant:** Membantu mengatasi ketiadaan katalog digital yang terstruktur.
- **Time-bound:** Periode transaksi riil Januari 2025 – Juli 2026.

### Pertanyaan Bisnis 2 (Tren Waktu, Pola Musiman & Momen Kebutuhan - Data Riil vs Simulasi)
> "Bagaimana pola fluktuasi omzet bulanan dan kontribusi momen kebutuhan utama (Inventaris, Festival, Pawai, Takbiran) pada data operasional riil Marching Pose (Januari 2025 – Juli 2026), serta bagaimana perbandingannya dengan siklus musiman jangka panjang Juni–Agustus (Tahun Ajaran Baru & HUT RI) pada skenario simulasi 2015–2026?"
- **Specific:** Memetakan fluktuasi bulanan dan pemicu kegiatan pada data riil dibanding pola musiman Juni–Agustus dan Takbiran pada data simulasi.
- **Measurable:** Total omzet dan jumlah pesanan per bulan (`Bulan_Tahun` dan bulan kalender 1–12) serta proporsi omzet tiap `Momen_Kebutuhan`.
- **Action-Oriented:** Menentukan jadwal pengadaan awal bahan baku (April–Mei dan Oktober) serta pengaturan kuota antrean konveksi.
- **Relevant:** Mengurangi penumpukan produksi saat musim puncak.
- **Time-bound:** Data riil Januari 2025 – Juli 2026 dibandingkan referensi musiman simulasi Januari 2015 – November 2026.

### Pertanyaan Bisnis 3 (Segmen Pelanggan, 7 Wilayah Indonesia & Repeat Order - Data Riil)
> "Segmen pelanggan mana yang memiliki daya beli rata-rata (AOV) dan kontribusi omzet tertinggi, bagaimana persebaran pasar lintas 7 wilayah geografis Indonesia (DIY vs Luar DIY), serta berapa tingkat pesanan berulang (Repeat Order) pada transaksi riil Marching Pose periode Januari 2025 hingga Juli 2026?"
- **Specific:** Menganalisis daya beli tiap segmen pelanggan, sebaran 7 wilayah pengiriman, dan rasio retensi pelanggan.
- **Measurable:** Total omzet & AOV per segmen, persentase omzet luar DIY (%), rasio pelanggan bertransaksi >1 kali (%), dan rasio transaksi `Repeat Order` (%).
- **Action-Oriented:** Menjadi dasar perancangan fitur riwayat pelanggan (CRM), pesan WhatsApp otomatis, dan estimasi ongkir kargo antarpulau.
- **Relevant:** Menjaga loyalitas pelanggan bernilai tinggi dan kejelasan pengiriman bagi pembeli luar daerah.
- **Time-bound:** Periode transaksi riil Januari 2025 – Juli 2026.

### Pertanyaan Bisnis 4 (Dinamika Makroekonomi, Dampak COVID-19 & Peramalan Kapasitas - Data Simulasi)
> "Berdasarkan dataset simulasi jangka panjang yang disesuaikan kondisi ekonomi makro Indonesia (Januari 2015 – November 2026), bagaimana dinamika dampak pandemi COVID-19 (2020–2021), eskalasi indeks harga/inflasi (0,725 ke 1,000), serta proyeksi kebutuhan kapasitas unit bulanan dan prioritas produksi untuk mendukung perencanaan operasional UMKM?"
- **Specific:** Mengukur dampak pandemi COVID-19 (2020–2021), kenaikan harga mengikuti inflasi/kurs/PPN 11%, serta performa model klasifikasi prioritas dan peramalan bulanan.
- **Measurable:** Persentase penurunan volume 2020 vs 2019, kenaikan harga 2015–2026 (%), Accuracy/F1-Score klasifikasi, serta MAE/RMSE/R² peramalan.
- **Action-Oriented:** Mendukung mitigasi risiko krisis, peninjauan harga katalog tahunan, serta fitur prediksi pada dasbor dan aplikasi web.
- **Relevant:** Memanfaatkan pola jangka panjang dataset 2015–2026 secara transparan (**bukan sebagai catatan pembukuan aktual UMKM**).
- **Time-bound:** Rentang pemodelan Januari 2015 – November 2026.

---

## 3. Struktur Direktori Proyek

```text
Marching-Pose-DS/
├── .streamlit/
│   └── config.toml                          # Konfigurasi tema gelap Streamlit
├── dashboard/
│   ├── dashboard.py                         # Aplikasi dasbor Streamlit (8 halaman navigasi sidebar + mode ?embed=true)
│   ├── logo.jpg                             # Logo resmi UMKM Marching Pose untuk sidebar dasbor
│   └── main_data.csv                        # Dataset bersih hasil Data Wrangling (6.149 baris)
├── data/
│   ├── raw/
│   │   ├── data_asli.csv                    # Dataset transaksi riil UMKM (149 baris, Jan 2025 – Jul 2026)
│   │   └── data_simulasi.csv                # Dataset transaksi simulasi makroekonomi RI (6.000 baris, Jan 2015 – Nov 2026)
│   └── processed/
│       ├── data_gabungan.csv                # Dataset transaksi gabungan (6.149 baris: 149 Asli + 6.000 Simulasi)
│       ├── data_faq.csv                     # Dataset FAQ & intent chatbot untuk tim Gen AI (127 baris)
│       ├── data_dictionary.csv              # Kamus data 34 kolom (transaksi, waktu, ML, dan FAQ)
│       ├── katalog_produk.csv               # Master katalog 69 SKU (8 kategori)
│       └── genai_catalog_kb.json            # Knowledge base terstruktur (profil usaha, 69 SKU, dan ringkasan data riil)
├── models/
│   ├── priority_classifier.joblib           # Model terlatih Random Forest Classifier
│   ├── demand_forecaster_ridge.joblib       # Model terlatih Ridge Regression (After FE)
│   ├── demand_forecaster_rf.joblib          # Model pembanding Random Forest Regressor
│   ├── forecast_reference.json              # Referensi lag terakhir untuk inferensi peramalan
│   └── predict.py                           # Modul inferensi siap diintegrasikan ke REST API
├── notebook.ipynb                           # Jupyter Notebook analisis data dan pemodelan ML
├── README.md                                # Dokumentasi proyek
├── requirements.txt                         # Daftar library Python
└── url.txt                                  # Tautan deployment Streamlit Cloud
```

---

## 4. Tahapan Pengolahan Data (Data Wrangling & EDA)

### 4.1 Gathering Data
Memuat dua dataset utama, yaitu `data/processed/data_gabungan.csv` (6.149 baris × 17 kolom, gabungan dari `data/raw/data_asli.csv` dan `data/raw/data_simulasi.csv`) serta `data/processed/data_faq.csv` (127 baris × 6 kolom), dilengkapi catatan metodologi dan batasan data simulasi (`Catatan_Data`):
- **149 baris data riil (`Sumber_Data == 'Asli'`):** Transaksi nyata UMKM periode 3 Januari 2025 – 11 Juli 2026 (total omzet Rp 333.231.000; 911 pcs; 96 pelanggan unik).
- **6.000 baris data simulasi (`Sumber_Data == 'Simulasi'`):** Data sintetis periode 1 Januari 2015 – 29 November 2026 (total omzet simulasi 12 tahun Rp 625,92 juta; 11.925 pcs; omzet tahunan maksimal Rp 80 juta dengan puncak Rp 78,22 juta pada 2025). Data ini dikalibrasi dengan tren inflasi BPS RI (indeks 0,725 ke 1,000), kurs USD/IDR, PPN 11% (2022), pandemi COVID-19 (2020–2021), serta musiman Juni–Agustus dan Takbiran, dan **tidak diklaim sebagai catatan pembukuan aktual UMKM**.

### 4.2 Assessing & Cleaning Data
1. **Standardisasi tanggal:** Kolom `Tanggal` diubah dari teks menjadi `Tanggal_Pesanan` bertipe `datetime64[ns]`, lalu diekstrak ke `Tahun`, `Bulan`, `Bulan_Tahun`, dan `Nama_Bulan`.
2. **Penyeragaman kategori pelanggan:** Menyeragamkan `'Sekolah Kedinasan/ Taruna'` (1 baris) menjadi `'Sekolah Kedinasan / Taruna'`.
3. **Pembersihan spasi berlebih:** Melakukan *trim* pada seluruh kolom teks (termasuk `'Pawai '` dan `'Kegiatan kampus '` pada `Momen_Kebutuhan`).
4. **Verifikasi `Total_Harga`:** Memastikan seluruh 6.149 baris memenuhi `Jumlah * Harga_Satuan = Total_Harga` (0 selisih).
5. **Pemeriksaan duplikasi dan null:** 0 *missing values*, 0 baris duplikat, dan 0 duplikasi `ID_Pesanan`.

---

## 5. Temuan Utama Analisis

1. **Portofolio Produk (PB1 - Data Riil Jan 2025 – Jul 2026):**
   - **Kostum & Atribut Tim** mencatat omzet tertinggi sebesar Rp 170.862.000 (51,27%), frekuensi terbanyak (62 pesanan), dan volume terbesar (678 pcs / 74,42%). Item utamanya adalah *Baju Seragam Drumband* (Rp 68,05 juta; 368 pcs) dan *Kepala Macan (Maskot Bass Drum)* (Rp 57,72 juta).
   - **Paket Produk** menyumbang Rp 98.000.000 (29,41%) dari 5 pesanan saja (AOV Rp 19,60 juta).
   - **Alat Musik Tiup** (*Terompet Drumband*) menyumbang Rp 24.900.000 (7,47%) dari 11 pesanan (16 unit). Ketiga kategori ini menghasilkan 88,16% omzet riil.
2. **Tren Bulanan, Musiman, dan Momen Kebutuhan (PB2):**
   - **Data riil:** Omzet tertinggi terjadi pada April 2025 (Rp 40,88 juta), Agustus 2025 (Rp 32,51 juta), Maret 2026 (Rp 31,42 juta), September 2025 (Rp 26,86 juta), dan Desember 2025 (Rp 21,30 juta). Momen **Inventaris** menyumbang 79,95% omzet riil (Rp 266,42 juta / 116 order), diikuti **Festival** (9,90%) dan **Pawai** (3,12%).
   - **Data simulasi (2015–2026):** Pesanan banyak terkonsentrasi di **Juni–Agustus** (35,97% dari 6.000 order) dengan puncak di Agustus (894 order / Rp 105,96 juta), diikuti Juli (678 order / Rp 79,21 juta) dan Juni (586 order / Rp 76,27 juta), ditambah momen **Takbiran** menjelang Idul Fitri (188 order / Rp 11,78 juta).
3. **Segmen Pelanggan, 7 Wilayah, dan Repeat Order (PB3 - Data Riil):**
   - **Instansi Pemerintahan** menempati posisi pertama pada total omzet (Rp 116,32 juta / 34,91%) dan AOV tertinggi (Rp 10,57 juta/order), diikuti Sekolah Kedinasan / Taruna (Rp 50,46 juta; AOV Rp 3,15 juta) dan Umum / Komunitas (Rp 37,92 juta).
   - Sebanyak **65,59% omzet riil** berasal dari luar D.I. Yogyakarta: Jawa Non-DIY (15,44%), Sumatera (15,33%), Sulawesi (12,47%), Kalimantan (11,24%), Bali & Nusa Tenggara (5,79%), dan Maluku & Papua (5,31%), sedangkan D.I. Yogyakarta sebesar 34,41%.
   - Dari 96 pelanggan unik, 45 pelanggan (46,88%) bertransaksi lebih dari sekali, dan 29 dari 149 transaksi (19,46%) berlabel `Repeat Order` (referensi simulasi: 56,90%).
4. **Dinamika Makroekonomi, COVID-19, dan Inflasi (PB4 - Data Simulasi 2015–2026):**
   - **Dampak COVID-19:** Volume pesanan pada 2020 turun 75,0% dibanding 2019 (580 → 145 pesanan; omzet Rp 61,97 juta → Rp 13,69 juta) dengan 0 pesanan Paket Produk lengkap. Pada 2021 (235 pesanan / Rp 24,98 juta), pemulihan sempat tertahan saat PPKM Darurat Juli–Agustus sebelum pulih pada 2022 (490 order) hingga 2025 (760 order / Rp 78,22 juta) dan Jan–Nov 2026 (660 order / Rp 70,80 juta).
   - **Tren harga:** Rata-rata harga *Drum Head* naik 43,4% dari Rp 52.364 (2015) ke Rp 75.075 (2026), sempat turun tipis saat pandemi 2020 (Rp 58.545) lalu meningkat pasca PPN 11% (2022).

---

## 6. Rekomendasi Tindak Lanjut

1. **Penataan katalog digital MVP:** Tampilkan *Kostum & Atribut Tim*, *Paket Produk Lengkap*, dan *Terompet Drumband* pada bagian utama katalog web lengkap dengan spesifikasi kain/ukuran dan unduh PDF, disertai rekomendasi produk pelengkap (*Drum Head* dan *Stik*).
2. **Pengadaan awal dan kuota kapasitas pra-musim:** Siapkan stok kain drill, shako, dan komponen logam sejak April–Mei (menghadapi periode Juni–Agustus) dan Oktober (menghadapi tutup anggaran Desember), disertai pengaturan kuota antrean konveksi mingguan.
3. **Pengelolaan pelanggan berulang (CRM & WhatsApp):** Prioritaskan 5 *Top Whale Client* instansi pemerintah dan 6 *Loyal Repeat Customer* dari analisis RFM, serta kirimkan pengingat servis atau peremajaan seragam bagi 51 pelanggan satu kali beli.
4. **Estimasi logistik antarpulau dan evaluasi harga berkala:** Sediakan perkiraan bobot paket dan pilihan kargo antarpulau (JNE Trucking, Indah Logistik) untuk melayani 65,59% pasar luar DIY, tinjau harga katalog setiap tahun mengikuti inflasi bahan baku, dan tawarkan layanan servis/sparepart saat permintaan sedang landai.

---

## 7. Panduan Kolaborasi Lintas Divisi (Data Handoff)

Berkas [dashboard/main_data.csv](dashboard/main_data.csv) (6.149 baris bersih), [data/processed/data_gabungan.csv](data/processed/data_gabungan.csv) (6.149 baris gabungan), [data/processed/data_faq.csv](data/processed/data_faq.csv) (127 baris FAQ & intent), dan [data/processed/data_dictionary.csv](data/processed/data_dictionary.csv) (34 kolom) disiapkan sebagai sumber data bersama:
- **AI Full-Stack Developer:** Menggunakan skema `main_data.csv` untuk tabel PostgreSQL (`orders`, `customers`), [data/processed/katalog_produk.csv](data/processed/katalog_produk.csv) (69 SKU dari 8 kategori) untuk *seeding* tabel `products`, dan modul [models/predict.py](models/predict.py) untuk endpoint `/api/v1/predict-priority` serta `/api/v1/predict-demand`.
- **Next-Gen AI / Gen AI Engineer:** Menggunakan [data/processed/data_faq.csv](data/processed/data_faq.csv) (127 Q&A dengan 4 kelas `intent`: `tanya_produk` 71, `pemesanan` 29, `lainnya` 16, `keluhan` 11; 92 baris terverifikasi dari info/katalog owner) serta [data/processed/genai_catalog_kb.json](data/processed/genai_catalog_kb.json) sebagai *knowledge base* RAG chatbot.

### Kamus Data Ringkas (`dashboard/main_data.csv`)
| Nama Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `ID_Pesanan` | `VARCHAR` | Nomor unik pesanan (`MP-YYYY-XXXXX`) |
| `Tanggal_Pesanan` | `DATETIME` | Tanggal transaksi pemesanan |
| `Nama_Pelanggan` | `VARCHAR` | Nama instansi, sekolah, komunitas, atau toko pemesan |
| `Kategori_Pelanggan` | `VARCHAR` | 10 segmen pelanggan terstandarisasi |
| `Kategori_Produk` | `VARCHAR` | 8 kategori produk drumband dan kostum |
| `Item_Pesanan` | `VARCHAR` | Nama spesifik produk |
| `Jumlah` | `INTEGER` | Kuantitas unit barang yang dipesan (pcs) |
| `Harga_Satuan` | `BIGINT` | Harga satuan barang (Rupiah) |
| `Total_Harga` | `BIGINT` | Nilai total transaksi (`Jumlah * Harga_Satuan`) |
| `Keterangan_Order` | `VARCHAR` | Status transaksi (`Baru` atau `Repeat Order`) |
| `Momen_Kebutuhan` | `VARCHAR` | Pemicu kegiatan (`Inventaris`, `Festival`, `Pawai`, `Takbiran`, dll.) |
| `Wilayah` | `VARCHAR` | 7 wilayah geografis tujuan pengiriman di Indonesia |
| `Sumber_Data` | `VARCHAR` | `'Asli'` (149 transaksi riil) atau `'Simulasi'` (6.000 sintetis 2015–2026) |

---

## 8. Pemodelan Machine Learning & Evaluasi Feature Engineering

### Model 1: Klasifikasi Prioritas Pesanan
- **Target:** `Is_High_Priority` (`1` jika `Total_Harga >= Rp 3.000.000` atau `Jumlah >= 15 pcs`; `0` jika standar).
- **Pembagian data:** *Stratified Train-Test Split* 80:20 (Train 4.919 baris, Test 1.230 baris).
- **Hasil evaluasi Before vs After Feature Engineering (Test Set 20%):**

| Eksperimen | Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Before FE (`Kategori_Pelanggan`, `Wilayah`) | Logistic Regression | 97,07% | 0,00% | 0,00% | 0,00% |
| **After FE (+ `Kategori_Produk`, `Momen_Kebutuhan`)** | **Logistic Regression** | **99,67%** | **97,06%** | **91,67%** | **94,29%** |
| Before FE (`Kategori_Pelanggan`, `Wilayah`) | Random Forest Classifier | 97,07% | 0,00% | 0,00% | 0,00% |
| **After FE (+ `Kategori_Produk`, `Momen_Kebutuhan`)** | **Random Forest Classifier** | **99,67%** | **97,06%** | **91,67%** | **94,29%** |

### Model 2: Peramalan Permintaan Unit Bulanan
- **Pembagian data:** *Time-Series Split* kronologis 80:20 (Train 104 bulan: 2016-01 s/d 2024-08; Test 27 bulan: 2024-09 s/d 2026-11).
- **Hasil evaluasi Before vs After Feature Engineering (Test Set 27 Bulan):**

| Eksperimen | Model | MAE (Pcs) | RMSE (Pcs) | MAPE (%) | R² Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Before FE (`Tahun`, `Bulan`) | Ridge Regression | 31,8 pcs | 44,9 pcs | 25,7% | -0,2935 |
| **After FE (+ `Is_Peak_Season`, `Is_Covid`, Sin/Cos, Lag 1/2/12, Rolling 3M)** | **Ridge Regression** | **19,9 pcs** | **24,6 pcs** | **19,8%** | **+0,6118** |
| Before FE (`Tahun`, `Bulan`) | Random Forest Regressor | 18,7 pcs | 24,1 pcs | 19,3% | +0,6281 |
| **After FE (+ `Is_Peak_Season`, `Is_Covid`, Sin/Cos, Lag 1/2/12, Rolling 3M)** | **Random Forest Regressor** | **17,3 pcs** | **21,8 pcs** | **17,7%** | **+0,6962** |

- **Catatan pemilihan model:** Penambahan fitur musiman, pandemi, dan lag memperbaiki kinerja kedua model (MAE Ridge turun 37,4% dengan R² naik dari -0,2935 ke +0,6118; Random Forest naik ke R² +0,6962 dengan MAE 17,3 pcs). Karena model berbasis pohon tidak dapat mengekstrapolasi tren melampaui rentang maksimum data latih, **Ridge Regression (After FE)** digunakan untuk proyeksi ke depan, sedangkan kedua model tetap disimpan di folder `models/`.

### Integrasi ke Aplikasi Web (Tim Full-Stack)
1. **Embed Dasbor Streamlit via `<iframe>`:**
   ```html
   <iframe src="https://marching-pose.streamlit.app/?embed=true" width="100%" height="900" frameborder="0"></iframe>
   ```
2. **Pemanggilan fungsi prediksi melalui `models/predict.py`:**
   ```python
   from models.predict import predict_order_priority, predict_monthly_demand

   hasil_prioritas = predict_order_priority(
       "Kostum & Atribut Tim",
       "Sekolah Kedinasan / Taruna",
       "Jawa Non-DIY",
       "Parade taruna",
   )
   hasil_forecast = predict_monthly_demand(8)  # Proyeksi bulan Agustus
   ```

---

## 9. Pemeriksaan Ketepatan Data (Sanity Checks)

1. **Konsistensi perhitungan:** `Jumlah * Harga_Satuan = Total_Harga` terpenuhi 100% pada seluruh 6.149 baris.
2. **Kelengkapan kolom kunci:** 0 *missing values* dan 0 duplikasi pada kolom `ID_Pesanan`, `Tanggal_Pesanan`, `Nama_Pelanggan`, `Total_Harga`, dan `Sumber_Data`.
3. **Rentang waktu dan pemisahan data:** 149 baris `Asli` berada pada rentang 3 Jan 2025 – 11 Jul 2026, dan 6.000 baris `Simulasi` berada pada rentang 1 Jan 2015 – 29 Nov 2026.

---

## 10. Panduan Menjalankan Proyek

### A. Menjalankan Jupyter Notebook
1. Buka berkas [notebook.ipynb](notebook.ipynb) di VS Code, JupyterLab, atau Google Colab.
2. Seluruh sel sudah tereksekusi berurutan beserta output tabel, 4 grafik utama, analisis RFM, confusion matrix, dan evaluasi model.

### B. Menjalankan Dashboard Streamlit
```powershell
pip install -r requirements.txt
streamlit run dashboard/dashboard.py
```
Dasbor berjalan di `http://localhost:8501` dengan 8 halaman navigasi sidebar (Ringkasan Bisnis, Portofolio Produk PB1, Tren & Musiman PB2, Segmen & Wilayah PB3, Makro & Inflasi PB4, RFM & Rekomendasi, Prediksi Machine Learning, serta Informasi Dataset & Tim) dan fitur unggah file pembaruan (`.csv` / `.xlsx`) di sidebar.
