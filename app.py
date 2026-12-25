import os
import json
import joblib
import pandas as pd
import streamlit as st

from utils.features import build_feature_frame

st.set_page_config(
    page_title="Social Meter - Analisis Introvert & Ekstrovert",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #059669 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    rf = joblib.load("models/random_forest_model.joblib")
    gb = joblib.load("models/gradient_boosting_model.joblib")
    with open("models/model_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return rf, gb, metrics


st.markdown(
    """
    <div class="main-header">
        <h1>🧠 Social Meter</h1>
        <p>Mengungkap Kecenderungan Introvert dan Ekstrovert dari Pola Interaksi Menggunakan Random Forest dan Gradient Boosting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Navigasi")
    page = st.radio(
        "Pilih Halaman",
        ["🔍 Analisis Interaktif", "📊 Evaluasi & Perbandingan Model", "📁 Tentang Dataset & Proyek"],
    )
    st.divider()
    st.markdown("**Tema:** Education")
    st.markdown("**Tipe Data:** Tabular (20.000 baris, 13 kolom)")
    st.markdown("**Model:** Random Forest & Gradient Boosting")
    st.markdown("**Mahasiswa:** Muhammad Alim Fakhir (202510370110225)")

try:
    rf_model, gb_model, metrics = load_artifacts()
except FileNotFoundError:
    st.error("File model belum ditemukan. Silakan jalankan `python train_models.py` terlebih dahulu.")
    st.stop()

if page == "🔍 Analisis Interaktif":
    st.subheader("Masukkan Pola Interaksi Sosial")
    col1, col2 = st.columns(2)

    with col1:
        time_alone = st.slider("Waktu dihabiskan sendiri per hari (jam)", 0.0, 11.0, 4.0, 0.5)
        social_events = st.slider("Frekuensi menghadiri acara sosial (0 - 10)", 0.0, 10.0, 5.0, 0.5)
        going_outside = st.slider("Frekuensi keluar rumah per minggu (0 - 7)", 0.0, 7.0, 4.0, 0.5)
        friends_size = st.slider("Ukuran lingkaran pertemanan dekat (0 - 15)", 0.0, 15.0, 6.0, 1.0)

    with col2:
        post_freq = st.slider("Frekuensi posting media sosial (0 - 10)", 0.0, 10.0, 4.0, 0.5)
        stage_fear = st.radio("Apakah Anda sering merasa demam panggung?", ["Tidak", "Ya"], horizontal=True)
        drained = st.radio("Apakah energi terasa terkuras setelah bersosialisasi?", ["Tidak", "Ya"], horizontal=True)
        model_choice = st.selectbox("Pilih Model Utama", ["Random Forest", "Gradient Boosting", "Bandingkan Keduanya"])

    if st.button("Analisis Kecenderungan", type="primary", use_container_width=True):
        X_input, eng_feats = build_feature_frame(
            time_alone=time_alone,
            stage_fear_yes=(stage_fear == "Ya"),
            social_events=social_events,
            going_outside=going_outside,
            drained_yes=(drained == "Ya"),
            friends_size=friends_size,
            post_freq=post_freq,
        )

        rf_pred = int(rf_model.predict(X_input)[0])
        rf_prob = rf_model.predict_proba(X_input)[0]

        gb_pred = int(gb_model.predict(X_input)[0])
        gb_prob = gb_model.predict_proba(X_input)[0]

        label_map = {0: "Introvert", 1: "Ekstrovert"}

        st.divider()
        st.subheader("Hasil Analisis Social Meter")

        res_cols = st.columns(2) if model_choice == "Bandingkan Keduanya" else [st.container()]

        if model_choice in ["Random Forest", "Bandingkan Keduanya"]:
            with res_cols[0]:
                lbl = label_map[rf_pred]
                conf = float(rf_prob[rf_pred]) * 100
                st.markdown(f"### Random Forest: **{lbl}** ({conf:.1f}%)")
                st.progress(
                    float(rf_prob[1]),
                    text=f"Probabilitas Ekstrovert: {rf_prob[1]*100:.1f}% | Introvert: {rf_prob[0]*100:.1f}%",
                )

        if model_choice in ["Gradient Boosting", "Bandingkan Keduanya"]:
            target_col = res_cols[1] if model_choice == "Bandingkan Keduanya" else res_cols[0]
            with target_col:
                lbl = label_map[gb_pred]
                conf = float(gb_prob[gb_pred]) * 100
                st.markdown(f"### Gradient Boosting: **{lbl}** ({conf:.1f}%)")
                st.progress(
                    float(gb_prob[1]),
                    text=f"Probabilitas Ekstrovert: {gb_prob[1]*100:.1f}% | Introvert: {gb_prob[0]*100:.1f}%",
                )

        st.markdown("#### Fitur Turunan (Feature Engineering) yang Dihitung Otomatis")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Social Activity Score", f"{eng_feats['Social_Activity_Score']:.2f}")
        m2.metric("Alone to Social Ratio", f"{eng_feats['Alone_to_Social_Ratio']:.2f}")
        m3.metric("Social Energy Strain", f"{eng_feats['Social_Energy_Strain']} / 2")
        m4.metric("Network Engagement Index", f"{eng_feats['Network_Engagement_Index']:.2f}")

elif page == "📊 Evaluasi & Perbandingan Model":
    st.subheader("Perbandingan Metrik Evaluasi (Test Set: 4.000 data)")
    rows = []
    for name, vals in metrics.items():
        rows.append({
            "Model": name,
            "Accuracy": f"{vals['accuracy']:.4f}",
            "Precision": f"{vals['precision']:.4f}",
            "Recall": f"{vals['recall']:.4f}",
            "F1-Score": f"{vals['f1_score']:.4f}",
            "ROC-AUC": f"{vals['roc_auc']:.4f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("assets/model_comparison.png"):
            st.image("assets/model_comparison.png", caption="Perbandingan Metrik Evaluasi")
    with c2:
        if os.path.exists("assets/feature_importance.png"):
            st.image("assets/feature_importance.png", caption="Feature Importance (Random Forest)")

    if os.path.exists("assets/confusion_matrices.png"):
        st.image("assets/confusion_matrices.png", caption="Confusion Matrix Kedua Model")

elif page == "📁 Tentang Dataset & Proyek":
    st.subheader("Informasi Dataset & Proyek")
    st.markdown(
        """
        - **Judul Proyek:** Social Meter: Mengungkap Kecenderungan Introvert dan Ekstrovert dari Pola Interaksi Menggunakan Random Forest dan Gradient Boosting
        - **Tema:** Education
        - **Tipe Data:** Tabular
        - **Sumber Dataset Awal:** [Kaggle - Extrovert vs Introvert Behavior Data](https://www.kaggle.com/datasets/rakeshkapilavai/extrovert-vs-introvert-behavior-data)
        - **Dataset Awal:** 2.900 baris × 8 kolom (`personality_datasert.csv`, tanpa *missing values*).
        - **Dataset Setelah Augmentasi & Feature Engineering:** **20.000 baris × 13 kolom** (`data/personality_augmented_20k.csv`) untuk memenuhi syarat minimal modul (≥ 20.000 data & ≥ 12 kolom).
        - **4 Fitur Rekayasa Baru:**
          1. `Social_Activity_Score`: Rata-rata skor `Social_event_attendance`, `Going_outside`, dan `Post_frequency`.
          2. `Alone_to_Social_Ratio`: Rasio `Time_spent_Alone` terhadap `Social_event_attendance + 1`.
          3. `Social_Energy_Strain`: Akumulasi indikator `Stage_fear` dan `Drained_after_socializing` (0–2).
          4. `Network_Engagement_Index`: Kombinasi berbobot `Friends_circle_size` (60%) dan `Post_frequency` (40%).
        """
    )
