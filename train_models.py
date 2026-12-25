"""
Training & Evaluation Pipeline - Social Meter (UAS Pembelajaran Mesin UMM)
Judul: Social Meter: Mengungkap Kecenderungan Introvert dan Ekstrovert dari Pola Interaksi
       Menggunakan Random Forest dan Gradient Boosting
Dataset Source: https://www.kaggle.com/datasets/rakeshkapilavai/extrovert-vs-introvert-behavior-data
Original: 2,900 rows x 8 cols -> Augmented + Feature Engineered: 20,000 rows x 13 cols
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

from utils.features import augment_and_engineer, FEATURE_COLS

DATA_RAW = "data/personality_datasert.csv"
DATA_AUG = "data/personality_augmented_20k.csv"
MODELS_DIR = "models"
RESULTS_DIR = "results"
ASSETS_DIR = "assets"


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    if os.path.exists(DATA_AUG):
        df = pd.read_csv(DATA_AUG)
    else:
        raw_df = pd.read_csv(DATA_RAW)
        df = augment_and_engineer(raw_df, target_rows=20000, seed=42)
        df.to_csv(DATA_AUG, index=False)

    print(f"Dataset shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")

    X = df[FEATURE_COLS].copy()
    X["Stage_fear"] = X["Stage_fear"].map({"Yes": 1, "No": 0})
    X["Drained_after_socializing"] = X["Drained_after_socializing"].map({"Yes": 1, "No": 0})
    y = df["Personality"].map({"Introvert": 0, "Extrovert": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model 1: Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]

    # Model 2: Gradient Boosting
    gb_model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)
    gb_proba = gb_model.predict_proba(X_test)[:, 1]

    metrics = {
        "Random Forest": {
            "accuracy": float(accuracy_score(y_test, rf_pred)),
            "precision": float(precision_score(y_test, rf_pred)),
            "recall": float(recall_score(y_test, rf_pred)),
            "f1_score": float(f1_score(y_test, rf_pred)),
            "roc_auc": float(roc_auc_score(y_test, rf_proba)),
        },
        "Gradient Boosting": {
            "accuracy": float(accuracy_score(y_test, gb_pred)),
            "precision": float(precision_score(y_test, gb_pred)),
            "recall": float(recall_score(y_test, gb_pred)),
            "f1_score": float(f1_score(y_test, gb_pred)),
            "roc_auc": float(roc_auc_score(y_test, gb_proba)),
        },
    }

    joblib.dump(rf_model, os.path.join(MODELS_DIR, "random_forest_model.joblib"))
    joblib.dump(gb_model, os.path.join(MODELS_DIR, "gradient_boosting_model.joblib"))
    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    with open(os.path.join(RESULTS_DIR, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    # Save charts
    plt.style.use("seaborn-v0_8-whitegrid")
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    rf_vals = [metrics["Random Forest"][k] for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    gb_vals = [metrics["Gradient Boosting"][k] for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    x = np.arange(len(metric_names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w / 2, rf_vals, w, label="Random Forest", color="#2563EB")
    b2 = ax.bar(x + w / 2, gb_vals, w, label="Gradient Boosting", color="#059669")
    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Performa Model: Random Forest vs Gradient Boosting")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0.85, 1.01)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, rf_pred), display_labels=["Introvert", "Extrovert"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False
    )
    axes[0].set_title("Confusion Matrix - Random Forest")
    ConfusionMatrixDisplay(confusion_matrix(y_test, gb_pred), display_labels=["Introvert", "Extrovert"]).plot(
        ax=axes[1], cmap="Greens", colorbar=False
    )
    axes[1].set_title("Confusion Matrix - Gradient Boosting")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    imp_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": rf_model.feature_importances_}).sort_values(
        "Importance", ascending=True
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#4F46E5")
    ax.set_title("Feature Importance - Random Forest")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    print("Training selesai! Metrik evaluasi:")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
