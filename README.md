# 🌍 DEAM Framework: Data Completeness & Equality Assessment Framework

> **Geo-Aware Imputation & Multi-Dimensional Analysis on World Sustainability Dataset (2000–2018)**  
> *Proyek Data Mining - Gemastik XIX*

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-F7931E.svg)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📌 Daftar Isi
1. [Ringkasan Eksekutif](#-ringkasan-eksekutif)
2. [Latar Belakang & Masalah](#-latar-belakang--masalah)
3. [Metodologi & Arsitektur DEAM](#-metodologi--arsitektur-deam)
4. [Dataset & Indikator Keberlanjutan](#-dataset--indikator-keberlanjutan)
5. [Analisis Kelengkapan Data & Uji Kesetaraan (DCS)](#-analisis-kelengkapan-data--uji-kesetaraan-dcs)
6. [Eksperimen Imputasi & Pemodelan Prediktif](#-eksperimen-imputasi--pemodelan-prediktif)
7. [Interpretabilitas Model (XAI & SHAP Analysis)](#-interpretabilitas-model-xai--shap-analysis)
8. [Klasterisasi & Profil Geopolitik (Unsupervised Learning)](#-klasterisasi--profil-geopolitik-unsupervised-learning)
9. [Kesimpulan & Implikasi Kebijakan](#-kesimpulan--implikasi-kebijakan)
10. [Panduan Instalasi & Penggunaan](#-panduan-instalasi--penggunaan)
11. [Struktur Repositori](#-struktur-repositori)

---

## 🚀 Ringkasan Eksekutif

Proyek **DEAM Framework (Data Completeness & Equality Assessment Framework)** menghadirkan solusi inovatif untuk mengatasi masalah ketimpangan dan ketersediaan data keberlanjutan global (*World Sustainability Dataset 2000–2018*). 

Metode pembersihan data tradisional seperti **Listwise Deletion** terbukti menyebabkan **Geographic & Socio-Economic Exclusion Bias** yang parah—menghapus **90.8% baris data** dan membuang **68% negara Afrika** serta **65% negara Asia** dari analisis.

Melalui pendekatan **Geo-Aware Imputation**, DEAM Framework berhasil:
1. **Mempertahankan 100% Cakupan Geografis**: Menganalisis seluruh 173 negara dan 3.287 observasi tanpa mendiskriminasi negara berkembang.
2. **Meningkatkan Akurasi Prediksi Supervised Learning**: Model *Random Forest* regresi untuk memprediksi *Life Expectancy* mencapai $R^2 = 0.9133$ dan $MAE = 1.8582$ tahun (unggul signifikan dibanding Listwise Deletion $R^2 = 0.7018$).
3. **Menyediakan Interpretabilitas Berbasis SHAP**: Mengidentifikasi akses air bersih (*Basic Drinking Water Access*, 68.6%) dan GDP per kapita (15.1%) sebagai pendorong utama angka harapan hidup dunia.
4. **Segmentasi Geopolitik Unsupervised**: Mengelompokkan 173 negara ke dalam 4 klaster bermakna (Vulnerable, Developing, Developed, dan Industrial Emission Giants) menggunakan K-Means & PCA 2D.

---

## 🎯 Latar Belakang & Masalah

> [!IMPORTANT]
> **Tantangan Data Global**: Data keberlanjutan dari lembaga internasional (seperti UN, World Bank) sering kali memiliki kekosongan (*missing values*) yang tinggi pada negara-negara berkembang, berkonflik, atau terisolasi.

### Mengapa Listwise Deletion Berbahaya?
Ketika peneliti membuang baris yang memiliki nilai hilang (*Listwise Deletion*):
- **Data Terbuang**: Hanya 304 dari 3.287 baris (9.2%) yang tersisa.
- **Negara Tereliminasi**: Hanya 55 dari 173 negara yang dapat dianalisis.
- **Ketimpangan Representasi**: 68.1% negara di Afrika dan 65.2% negara di Asia tereksklusi total dari model statistik. Hal ini menghasilkan bias rekomendasi kebijakan yang hanya berpusat pada negara maju.

### Solusi: DEAM Framework
DEAM Framework dirancang untuk mengukur tingkat kelengkapan data (**Data Completeness Score / DCS**), menguji signifikansi ketimpangannya secara statistik, dan menerapkan **Geo-Aware Imputation** hierarkis untuk mempertahankan representasi global.

---

## 🏗 Metodologi & Arsitektur DEAM

DEAM Framework beroperasi dalam 5 tahapan utama:

```
[ 1. Raw Data Loading ] ──> [ 2. DCS Assessment & Test ] ──> [ 3. Geo-Aware Imputation ]
  • 173 Negara              • Formula DCS                   • Temporal Interpolation (Country)
  • 3,287 Observasi         • Kruskal-Wallis Test           • Regional Median (UN SDG/Continent)
  • 2000 - 2018             • Identify Low-DCS Nations      • Global Fallback Imputation
                                                                       │
[ 5. Unsupervised Clustering ] <── [ 4. Supervised ML & SHAP ] <──────┘
  • K-Means (K=4)                    • Target: Life Expectancy
  • PCA 2D Dimensionality            • Baseline Benchmark Comparison
  • Geopolitical Profiles            • TreeExplainer & Feature Importance
```

### Hierarki Geo-Aware Imputation
Proses imputasi dilakukan secara berjenjang berdasarkan konteks wilayah dan tren temporal:
1. **Temporal Linear Interpolation (Level Negara)**: Mengisi nilai hilang dalam rentang tahun suatu negara berdasarkan tren historis negara tersebut.
2. **Regional/Continent Median Imputation**: Mengisi sisa nilai hilang menggunakan nilai median dari kelompok regional UN SDG atau Benua pada tahun yang sama.
3. **Global Fallback Imputation**: Mengisi nilai sisa yang sangat langka dengan median global.

---

## 📊 Dataset & Indikator Keberlanjutan

Dataset yang digunakan mencakup 3 dimensi keberlanjutan (*Environmental, Social, Economic*) periode **2000–2018**:

| Dimensi | Indikator / Kode Variabel | Deskripsi |
| :--- | :--- | :--- |
| **Lingkungan** | `CO2 Emissions` (MT) | Annual production-based CO2 emissions (million tonnes) |
| | `EG.FEC.RNEW.ZS` | Renewable energy consumption (% of total final energy) |
| **Sosial** | `SN_ITK_DEFC - 2.1.1` | Prevalence of undernourishment (%) |
| | `SP_ACS_BSRVH2O - 1.4.1` | Proportion of population using basic drinking water (%) |
| | `SE.PRM.CMPT.ZS` | Primary completion rate, total (% of relevant age group) |
| | `SG.GEN.PARL.ZS` | Proportion of seats held by women in national parliaments (%) |
| **Ekonomi** | `NY.GDP.PCAP.CD` | GDP per capita (current US$) |
| | `FP.CPI.TOTL.ZG` | Inflation, consumer prices (annual %) |
| | `SI.POV.GINI` | Gini index (World Bank estimate) |
| **Target ML** | `SP.DYN.LE00.IN` | **Life expectancy at birth, total (years)** |

---

## 📈 Analisis Kelengkapan Data & Uji Kesetaraan (DCS)

### Formula Data Completeness Score (DCS)
$$\text{DCS}_c = \frac{1}{N_{\text{indikator}}} \sum_{i=1}^{N_{\text{indikator}}} \mathbb{I}(\text{Indikator}_i \neq \text{NaN})$$

### Hasil Uji Statistik Kruskal-Wallis
Uji non-parametrik Kruskal-Wallis dilakukan untuk menguji apakah kelengkapan data berdistribusi adil antar wilayah dan kelompok ekonomi:

| Pengujian | H-Statistic | p-value | Kesimpulan |
| :--- | :---: | :---: | :--- |
| **Kruskal-Wallis Antar Benua** | **46.224** | **0.00000** | **Sangat Signifikan**: Terdapat ketimpangan kelengkapan data antar benua. |
| **Kruskal-Wallis Antar Klasifikasi Pendapatan** | **14.412** | **0.00239** | **Sangat Signifikan**: Negara berpendapatan rendah memiliki kelengkapan data lebih buruk. |

> [!WARNING]
> **10 Negara dengan DCS Terendah** (Berisiko Tereliminasi jika menggunakan Listwise Deletion):  
> Korea Utara (48.9%), Hong Kong (53.2%), Eritrea (54.7%), Aruba (56.3%), Zimbabwe (59.5%), Komoro (60.5%), Guinea-Bissau (61.1%), Brunei Darussalam (62.6%), Suriah (62.6%), Equatorial Guinea (63.7%).

---

## 🔬 Eksperimen Imputasi & Pemodelan Prediktif

Model **Random Forest Regressor** (`n_estimators=100`, `random_state=42`) dilatih untuk memprediksi angka harapan hidup (*Life Expectancy*) pada data hasil 3 metode penanganan missing value:

### Hasil Komparasi Performa Prediksi

| Metode Imputasi | $R^2$ Score | MAE (Tahun) | Jumlah Negara | Jumlah Baris Data | Evaluasi Bias & Validitas |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Listwise Deletion** | 0.7018 | 1.3020 | 55 (31.8%) | 304 (9.2%) | ❌ **High Exclusion Bias**: Mengeksklusi mayoritas negara berkembang. |
| **Global Mean Imputation** | 0.8399 | 2.3246 | 173 (100%) | 3,287 (100%) | ⚠️ **Distortion Bias**: Mengaburkan variasi lokal dengan rerata dunia. |
| **Geo-Aware Imputation (DEAM)** | **0.9133** | **1.8582** | **173 (100%)** | **3,287 (100%)** | 🏆 **Best Performance**: Generalisasi terbaik & cakupan 100% negara. |

---

## 🔍 Interpretabilitas Model (XAI & SHAP Analysis)

### Ranking Tingkat Kepentingan Fitur (Feature Importance)
Berdasarkan model Geo-Aware Random Forest, indikator yang paling dominan mempengaruhi angka harapan hidup adalah:

1. **Akses Air Bersih (`SP_ACS_BSRVH2O`)**: **68.57%**
2. **GDP per Kapita (`NY.GDP.PCAP.CD`)**: **15.15%**
3. **Tingkat Kelulusan SD (`SE.PRM.CMPT.ZS`)**: **5.38%**
4. **Prevalensi Kelaparan/Gizi Buruk (`SN_ITK_DEFC`)**: **4.85%**
5. **Konsumsi Energi Terbarukan (`EG.FEC.RNEW.ZS`)**: **2.12%**
6. **Emisi CO2 (`Annual CO2`)**: **1.56%**
7. **Rasio Gini (`SI.POV.GINI`)**: **1.11%**
8. **Tingkat Inflasi (`FP.CPI.TOTL.ZG`)**: **0.78%**
9. **Keterwakilan Perempuan di Parlemen (`SG.GEN.PARL.ZS`)**: **0.48%**

### Korelasi Ranking Fitur (Spearman Rank Correlation)
- **Listwise vs Geo-Aware**: $\rho = 0.700$ ($p = 0.0358$)
- **Global Mean vs Geo-Aware**: $\rho = 0.617$ ($p = 0.0769$)
- **Listwise vs Global Mean**: $\rho = 0.517$ ($p = 0.1544$)

> [!TIP]
> Analisis SHAP (Shapley Additive exPlanations) menunjukkan efek ambang batas non-linear: ketika akses air bersih melampaui **80%**, angka harapan hidup meningkat secara drastis di atas rerata global.

---

## 🧩 Klasterisasi & Profil Geopolitik (Unsupervised Learning)

Profil agregat 173 negara selama rentang 2000–2018 dianalisis menggunakan **StandardScaler**, **K-Means Clustering**, dan **PCA (Principal Component Analysis)**.

### Evaluasi Jumlah Klaster (K)
- **K=2**: Silhouette Score = 0.392
- **K=4**: Silhouette Score = 0.278 (Dipilih karena memberikan interpretasi geopolitik yang paling kaya dan aplikatif).

### Taksonomi 4 Klaster Negara

```
                     ┌───────────────────────────────────────────┐
                     │          PETA KLASTER NEGARA (PCA)        │
                     └───────────────────────────────────────────┘
       PC2 (Variance)
        ▲
        │               Cluster 2 (39 Negara)
        │            [ High-Income / OECD ]
        │            • Life Expectancy: ~80 thn
        │            • Water Access: >99%
        │
        │   Cluster 0 (91 Negara)
        │   [ Developing / Emerging ]
        │   • Moderate GDP & Life Exp.
  ──────┼──────────────────────────────────────────────────────────► PC1
        │                                             Cluster 3 (2 Negara)
        │   Cluster 1 (41 Negara)                   [ Emission Giants ]
        │   [ Low-Income / Vulnerable ]             • China & USA
        │   • Life Expectancy: ~60 thn              • CO2 Emissions > 7000 MT
        │   • Water Access: ~60%
        v
```

| Cluster | Nama Profil | Jumlah | Karakteristik Utama | Contoh Negara |
| :---: | :--- | :---: | :--- | :--- |
| **Cluster 0** | **Developing & Emerging Nations** | 91 | Pendapatan menengah, akses air bersih & kesehatan berkembang pesat. | Albania, Aljazair, Argentina, Indonesia, Brazil, Vietnam |
| **Cluster 1** | **Vulnerable & Low-Income Nations** | 41 | Tingkat gizi buruk tinggi, akses air bersih rendah (~60%), harapan hidup ~60 tahun. | Angola, Benin, Burkina Faso, Chad, DR Kongo, Haiti |
| **Cluster 2** | **High-Income Developed Nations** | 39 | Pendapatan tinggi, fasilitas kesehatan modern, air bersih >99%, harapan hidup ~80 tahun. | Australia, Jerman, Jepang, Inggris, Kanada, Prancis |
| **Cluster 3** | **Global Industrial & Emission Giants** | 2 | Skala industri dan populasi sangat masif, emisi $CO_2$ ekstrem (>7.000 MT). | **Amerika Serikat & Tiongkok** |

---

## 💡 Kesimpulan & Implikasi Kebijakan

1. **Pentingnya Data Inclusive (Equity in Data)**: Penanganan missing value menggunakan metode penghapusan (*listwise deletion*) berbahaya bagi pembuatan kebijakan global karena mengabaikan negara-negara paling rentan.
2. **Keunggulan Geo-Aware Imputation**: Mempertahankan konteks spasial dan temporal terbukti meningkatkan akurasi model prediktif ($R^2 = 0.9133$) sekaligus menjaga representasi seluruh 173 negara.
3. **Prioritas Kebijakan Keberlanjutan**:
   - Infrastruktur **Air Bersih & Sanitasi (SDG 6)** merupakan prediktor tunggal terbesar bagi peningkatan harapan hidup global (68.6% importance).
   - Penanganan ketimpangan ekonomi dan akses pendidikan tingkat dasar menjadi fondasi krusial bagi negara-negara pada **Cluster 1**.

---

## 🛠 Panduan Instalasi & Penggunaan

### Prerequisites
- Python 3.9+
- Jupyter Notebook / JupyterLab

### 1. Clone Repositori
```bash
git clone https://github.com/arelquack/tic-tac-toe.git
cd deam-framework
```

### 2. Install Dependensi
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy shap
```

### 3. Jalankan Notebook
```bash
jupyter notebook DEAM_WorldSustainability.ipynb
```

---

## 📂 Struktur Repositori

```
deam-framework/
├── DEAM_WorldSustainability.ipynb   # Notebook utama pipeline data mining & pemodelan
└── README.md                        # Dokumentasi lengkap proyek
```

---

## 🤝 Tim & Pengakuan

Proyek ini dikembangkan untuk **Gemastik XIX - Cabang Data Mining** oleh tim mahasiswa POLBAN (Politeknik Negeri Bandung).

- **Framework**: DEAM (Data Completeness & Equality Assessment Framework)
- **Dataset**: World Sustainability Dataset (2000–2018)
- **Lisensi**: Open Source bawah lisensi [MIT](LICENSE)
