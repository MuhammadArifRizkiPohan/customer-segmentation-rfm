# Customer Segmentation for Personalized Retail Marketing

**Capstone Project AC-06 · Team A25-CS334** (Dicoding | Accenture | Asah)

Proyek Machine Learning end-to-end untuk melakukan segmentasi pelanggan ritel online berbasis **RFM (Recency, Frequency, Monetary)** dan **K-Means Clustering**, lengkap dengan visualisasi **PCA 2D**, strategi marketing terpersonalisasi per segmen, serta **dashboard interaktif Streamlit + Plotly**.

---

## 📌 Latar Belakang

Perusahaan ritel online sering mengirimkan promosi yang sama ke seluruh pelanggan tanpa membedakan perilaku pembelian. Akibatnya:
- Promosi tidak tepat sasaran → rendahnya konversi.
- Biaya marketing meningkat.
- Engagement pelanggan menurun.

Dengan memanfaatkan data transaksi pelanggan melalui model **RFM** dan **K-Means Clustering**, promosi dapat disesuaikan dengan perilaku serta nilai belanja masing-masing pelanggan agar lebih personal, tepat sasaran, dan efektif.

## ❓ Rumusan Masalah

1. Bagaimana perusahaan dapat mengidentifikasi segmen pelanggan secara akurat?
2. Bagaimana menyusun strategi promosi yang personal dan tepat sasaran untuk tiap segmen?
3. Bagaimana meningkatkan retensi pelanggan sekaligus mengoptimalkan biaya marketing?

## 💡 Alur Solusi

```
UCI Online Retail Data → Data Cleaning → RFM Feature Engineering → StandardScaler
→ Elbow Method & Silhouette Score (K = 4) → K-Means Clustering → PCA 2D
→ Cluster Profiling & Marketing Strategy → Interactive Streamlit Dashboard
```

---

## 📂 Struktur Proyek

```text
customer-segmentation-rfm/
├── .streamlit/
│   └── config.toml                          # Konfigurasi tema dark dashboard
├── app/
│   └── streamlit_app.py                     # Dashboard interaktif Streamlit + Plotly
├── data/
│   ├── raw/                                 # Dataset mentah Online_Retail.xlsx (auto-download)
│   └── processed/                           # rfm_clustered.csv & elbow_silhouette.csv
├── models/
│   ├── scaler.joblib                        # StandardScaler
│   ├── kmeans_model.joblib                  # Model K-Means (K=4)
│   ├── pca_model.joblib                     # Model PCA 2D
│   └── metadata.json                        # Profil cluster, metrik evaluasi & audit cleaning
├── notebooks/
│   └── customer_segmentation_rfm.ipynb      # Notebook analisis lengkap dari awal s.d. akhir
├── reports/
│   └── figures/                             # Grafik statis beresolusi tinggi (PNG)
├── src/
│   ├── config.py                            # Konstanta, path & strategi tiap segmen
│   ├── data_loader.py                       # Auto-download & loader UCI Online Retail
│   ├── preprocessing.py                     # Cleaning transaksi & perhitungan RFM
│   ├── train.py                             # Pipeline training end-to-end
│   └── predict.py                           # Inferensi tunggal & batch CSV
├── .gitignore
├── requirements.txt                         # Dependensi runtime ringan untuk Streamlit Cloud
├── requirements-dev.txt                     # Dependensi lengkap (training & notebook)
└── README.md
```

---

## 👥 Interpretasi Segmen & Strategi Marketing (K = 4)

| Cluster | Persona / Label | Karakteristik RFM | Strategi & Taktik Utama |
| :---: | :--- | :--- | :--- |
| **0** | **Active Regular** | Recency, Frequency & Monetary sedang; pelanggan stabil dengan engagement rutin | Loyalty program & rewards, cross-selling & bundling, email marketing untuk repeat purchase, exclusive member offers monthly |
| **1** | **At Risk** | Recency tinggi (lama tidak belanja), Frequency & Monetary rendah | Win-back campaign & diskon terbatas, personalized reminder, flash sale & re-engagement, survei feedback |
| **2** | **VIP / Big Spender** | Recency sangat rendah, Frequency sangat tinggi, Monetary tertinggi | VIP loyalty & exclusive access, premium customer service, invitation-only promotions, early access produk baru |
| **3** | **Loyalist** | Recency rendah (konsisten aktif), Frequency cukup tinggi, Monetary besar | Upselling & premium recommendation, referral & repeat order incentives, priority service & shipping, tier upgrade rewards |

---

## ✨ Fitur Dashboard Interaktif (`app/streamlit_app.py`)

1. **📊 Analysis** — KPI Cards dinamis, tabel *Cluster Profiling* & *Segment Mapping*, scatter plot **PCA 2D** & **RFM 3D** interaktif (dengan toggle log scale), grafik pangsa pelanggan vs kontribusi revenue, radar chart profil segmen, kurva *Elbow Method* & *Silhouette Score*, serta expander strategi marketing per segmen.
2. **🔎 Customer Explorer** — Filter berdasarkan segmen, `CustomerID`, dan rentang nilai R/F/M, grafik distribusi (Histogram / Box Plot), serta tombol **Download CSV** untuk mengekspor daftar target kampanye.
3. **🤖 Prediction** — Preset cepat per segmen (termasuk skenario Slide 9: `R=10, F=40, M=2000`), prediksi pelanggan baru dengan perbandingan *Input Value vs Cluster Average*, visualisasi posisi pelanggan baru (`★`) di peta PCA 2D, dan rekomendasi strategi marketing otomatis.
4. **📂 Batch Prediction** — Upload CSV banyak pelanggan sekaligus (lengkap dengan template contoh), visualisasi distribusi hasil prediksi, dan download hasil segmentasi CSV.

---

## 🚀 Cara Menjalankan

### 1. Aktifkan Virtual Environment & Install Dependensi

- **Untuk menjalankan dashboard saja / cloud deploy**: gunakan `requirements.txt`.
- **Untuk training ulang pipeline & membuka Jupyter notebook**: gunakan `requirements-dev.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 2. Jalankan Pipeline Training (otomatis download dataset UCI)

```powershell
python -m src.train
```

Perintah ini akan mengunduh `Online_Retail.xlsx` dari UCI Machine Learning Repository, membersihkan data (`4.338` pelanggan unik), menghitung RFM, melatih model `K-Means (K=4)` & `PCA 2D`, serta menyimpan seluruh artefak ke `data/processed/`, `models/`, dan `reports/figures/`.

### 3. Jalankan Notebook (Opsional)

```powershell
jupyter notebook notebooks/customer_segmentation_rfm.ipynb
```

### 4. Jalankan Dashboard Streamlit

```powershell
streamlit run app/streamlit_app.py
```

Dashboard akan terbuka otomatis di browser pada `http://localhost:8501`.

---

## ☁️ Deploy ke Streamlit Community Cloud

Artefak model (`models/`) dan data RFM ter-cluster (`data/processed/`) sudah disertakan di repository sehingga dashboard dapat langsung dijalankan tanpa mengunduh ulang dataset mentah.

1. Push repository ini ke GitHub sebagai repository **Public**.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Isi konfigurasi berikut:
   - **Repository**: `<username>/customer-segmentation-rfm`
   - **Branch**: `main`
   - **Main file path**: `app/streamlit_app.py`
   - **Advanced settings → Python version**: `3.10`
5. Klik **Deploy!** — Streamlit Cloud akan menginstal `requirements.txt` yang sudah dipin dan ringan, lalu menayangkan URL publik aplikasi.

---

## 📚 Dataset

- **Nama**: [Online Retail Dataset (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Periode Transaksi**: Desember 2010 – Desember 2011
- **Mata Uang**: Poundsterling (`£`)
