# Social Meter: Analisis Kecenderungan Introvert & Ekstrovert

Aplikasi web interaktif berbasis **Streamlit** untuk membandingkan performa **Random Forest Classifier** dan **Gradient Boosting Classifier** pada data perilaku sosial tabular (UAS Machine Learning — Informatika UMM).

## Identitas Proyek
- **Penyusun:** Muhammad Alim Fakhir (NIM: `202510370110225`)
- **Tema & Tipe Data:** Education — Tabular Data
- **Model Utama:** Random Forest Classifier & Gradient Boosting Classifier (`scikit-learn`)
- **Repositori GitHub:** `https://github.com/alimfakhir/social-meter-uas`

## Tautan Demo Langsung
- **Streamlit Community Cloud:** *(isi dengan URL live demo setelah deploy selesai)*
- **Aplikasi Lokal (Default):** `http://localhost:8501`

## Dataset & Augmentasi
- **Sumber Awal:** *Extrovert vs Introvert Behavior Data* (Kaggle)
- **Dimensi Akhir:** `20.000 baris × 13 kolom` (hasil augmentasi *bootstrap* / *Gaussian jitter* serta rekayasa fitur tambahan)
- **Pembagian Data Evaluasi:** *Test set* `4.000` baris

## Ringkasan Evaluasi Model
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.9390 | 0.9505 | 0.9292 | 0.9397 | 0.9862 |
| Gradient Boosting | 0.9403 | 0.9529 | 0.9292 | 0.9409 | 0.9850 |

## Struktur Proyek
```text
social-meter-uas-v2/
├── .streamlit/          # Konfigurasi tema & tampilan Streamlit
├── assets/              # Aset visual pendukung
├── data/                # Dataset tabular & artefak data
├── models/              # Model tersimpan (.joblib / artefak training)
├── notebooks/           # Eksperimen & catatan analisis
├── results/             # Metrik, grafik, dan confusion matrix
├── utils/               # Modul utilitas preprocessing & helper
├── app.py               # Entry point aplikasi Streamlit
├── train_models.py      # Skrip pelatihan & evaluasi ulang model
├── pyproject.toml       # Metadata proyek & konfigurasi PDM
├── requirements.txt     # Daftar dependensi Python
└── README.md
