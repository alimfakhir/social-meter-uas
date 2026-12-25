# Social Meter: Mengungkap Kecenderungan Introvert dan Ekstrovert dari Pola Interaksi Menggunakan Random Forest dan Gradient Boosting

**Ujian Akhir Praktikum Pembelajaran Mesin — Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM)**

- **Nama:** Muhammad Alim Fakhir
- **NIM:** 202510370110225
- **Tema:** Education
- **Tipe Data:** Tabular (Numerik & Kategorikal)

---

## a. Deskripsi Proyek

**Social Meter** adalah aplikasi web interaktif berbasis AI yang bertujuan membantu memahami kecenderungan kepribadian **Introvert** atau **Ekstrovert** dalam konteks pendidikan (seperti preferensi gaya belajar, kolaborasi kelompok, dan dinamika interaksi sosial) berdasarkan pola aktivitas sehari-hari.

### Sumber Dataset & Pemenuhan Syarat Modul
- **Sumber:** [Kaggle — Extrovert vs Introvert Behavior Data](https://www.kaggle.com/datasets/rakeshkapilavai/extrovert-vs-introvert-behavior-data)
- **Data Awal:** `personality_datasert.csv` (2.900 baris × 8 kolom, bersih tanpa *missing values*).
- **Augmentasi Data & Feature Engineering:** Untuk memenuhi syarat modul data tabular (**minimal 20.000 baris dan 12 kolom**), dilakukan:
  1. Augmentasi menggunakan *bootstrap sampling* + *Gaussian jitter* terkendali (`0.08 × std`) hingga mencapai **20.000 baris**.
  2. Penambahan 4 fitur rekayasa domain (*feature engineering*) sehingga menjadi **13 kolom**:
     - `Social_Activity_Score`
     - `Alone_to_Social_Ratio`
     - `Social_Energy_Strain`
     - `Network_Engagement_Index`
     - (ditambah kolom `Is_Augmented` sebagai penanda transparansi data asli vs sintetis).

---

## b. Langkah-langkah Instalasi & Menjalankan Aplikasi

Proyek ini mendukung **PDM** (sesuai rekomendasi modul) maupun `pip`.

### Opsi 1: Menggunakan PDM
```bash
git clone https://github.com/<username-github-kamu>/social-meter-uas.git
cd social-meter-uas
pdm install
pdm run python train_models.py
pdm run streamlit run app.py
```

### Opsi 2: Menggunakan pip
```bash
git clone https://github.com/<username-github-kamu>/social-meter-uas.git
cd social-meter-uas
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

---

## c. Deskripsi Model

Sesuai ketentuan modul untuk data tabular, digunakan dua model *tree ensemble* yang berbeda dari pustaka `scikit-learn`:

1. **Random Forest Classifier**
   - Metode *ensemble* berbasis *bagging* yang menggabungkan 200 pohon keputusan (`n_estimators=200`, `max_depth=12`).
   - Melatih pohon secara paralel untuk menekan varians dan tahan terhadap *overfitting*, serta menyediakan interpretasi *feature importance*.

2. **Gradient Boosting Classifier**
   - Metode *ensemble* berbasis *boosting* (`n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`).
   - Membangun pohon keputusan secara sekuensial untuk memperbaiki kesalahan residual dari iterasi sebelumnya.

---

## d. Hasil dan Analisis

Evaluasi dilakukan pada *test set* (20% = **4.000 data**) dengan pembagian *stratified*.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9390 | 0.9505 | 0.9292 | 0.9397 | 0.9862 |
| **Gradient Boosting** | 0.9403 | 0.9529 | 0.9292 | 0.9409 | 0.9850 |

### Visualisasi Evaluasi
![Perbandingan Model](assets/model_comparison.png)
![Confusion Matrices](assets/confusion_matrices.png)
![Feature Importance](assets/feature_importance.png)

**Analisis:** Kedua model mencapai performa tinggi (akurasi ~94%, F1-score ~94%, ROC-AUC > 0,98). Fitur hasil rekayasa seperti `Social_Activity_Score`, `Social_Energy_Strain`, dan `Alone_to_Social_Ratio` menempati peringkat teratas dalam *feature importance*, menunjukkan bahwa kombinasi frekuensi interaksi sosial dan beban energi sosial menjadi pembeda utama antara kecenderungan Introvert dan Ekstrovert.

---

## e. Tautan Demo Langsung

- **Streamlit Community Cloud:** [https://social-meter-uas-c7nozvf5rpadgckn2jx96d.streamlit.app/](https://social-meter-uas-c7nozvf5rpadgckn2jx96d.streamlit.app/)
- **Repositori GitHub:** [https://github.com/alimfakhir/social-meter-uas.git)](https://github.com/alimfakhir/social-meter-uas.git)
---

## Lisensi

Proyek ini menggunakan lisensi [MIT](LICENSE).
