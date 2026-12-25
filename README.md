## Detail Metodologi & Rekayasa Fitur
- **Augmentasi Data:** Dilakukan *bootstrap sampling* dan *Gaussian jitter* untuk memperluas data dari skala awal ke `20.000 baris × 13 kolom` agar distribusi kelas lebih stabil saat pelatihan.
- **Catatan Fitur Tambahan:** Mencakup fitur turunan/tambahan di luar kolom dasar (termasuk 4 fitur baru sesuai eksperimen modul) dan diproses konsisten lewat modul di `utils/`.
- **Alasan Pemilihan Model:** **Random Forest Classifier** (stabil terhadap *noise* dan varians lewat *bagging*) dan **Gradient Boosting Classifier** (mengoreksi *residual error* secara bertahap, unggul tipis di *accuracy* & *F1-score* pada *test set* `4.000` baris).

## Panduan Membaca Hasil Evaluasi
- **Accuracy & F1-Score:** Menggambarkan keseimbangan ketepatan klasifikasi keseluruhan serta kompromi *precision* dan *recall*.
- **ROC-AUC:** Mengukur kemampuan pemisahan kelas di berbagai *threshold* (keduanya berada di kisaran `0.985–0.986`).
- **Confusion Matrix:** Cek artefak di `results/` untuk memastikan tidak ada bias berlebih pada salah satu kelas sebelum presentasi ke asisten.

## Troubleshooting Singkat
- **`pdm` tidak dikenali:** Gunakan `python -m venv .venv`, aktifkan `.venv`, lalu `pip install -r requirements.txt`.
- **Gagal `git push` (HTTP 400 / Auth failed):** Pastikan URL *remote* tidak memakai `<username>`, gunakan *Personal Access Token* atau kredensial akun yang memiliki akses ke `alimfakhir/social-meter-uas`.
- **Streamlit Cloud gagal *build*:** Cek `requirements.txt` sudah menyertakan `streamlit`, `scikit-learn`, `pandas`, `numpy`, dan dependensi pemuatan model di `models/`.

## Batasan & Catatan Etika
- Hasil prediksi bersifat **indikasi pola perilaku** pada data tabular, bukan asesmen psikologis klinis atau diagnosis kepribadian resmi.
- Dataset augmentasi sintetis membantu eksperimen model, namun tetap perlu divalidasi ulang jika diterapkan pada populasi nyata yang berbeda.
