"""Modul inferensi prediksi segmen pelanggan (tunggal & batch)."""

import json
import joblib
import pandas as pd

from src.config import (
    FEATURE_COLS,
    KMEANS_MODEL_PATH,
    METADATA_PATH,
    PCA_MODEL_PATH,
    SCALER_PATH,
    SEGMENT_INFO,
)


def load_artifacts() -> dict:
    """Memuat scaler, model K-Means, model PCA, dan metadata hasil training."""
    scaler = joblib.load(SCALER_PATH)
    kmeans = joblib.load(KMEANS_MODEL_PATH)
    pca = joblib.load(PCA_MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Konversi key cluster_remap dari string JSON ke int
    cluster_remap = {int(k): int(v) for k, v in metadata["cluster_remap"].items()}
    return {
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "metadata": metadata,
        "cluster_remap": cluster_remap,
    }


def predict_single(
    recency: float,
    frequency: float,
    monetary: float,
    artifacts: dict | None = None,
) -> dict:
    """Memprediksi cluster & strategi marketing untuk 1 pelanggan baru."""
    if artifacts is None:
        artifacts = load_artifacts()

    input_df = pd.DataFrame(
        [{"Recency": float(recency), "Frequency": float(frequency), "Monetary": float(monetary)}],
        columns=FEATURE_COLS,
    )

    X_scaled = artifacts["scaler"].transform(input_df)
    raw_label = int(artifacts["kmeans"].predict(X_scaled)[0])
    canonical_cluster = artifacts["cluster_remap"][raw_label]
    pc_coords = artifacts["pca"].transform(X_scaled)[0]

    info = SEGMENT_INFO[canonical_cluster]
    profile = artifacts["metadata"]["cluster_profiles"][str(canonical_cluster)]

    return {
        "cluster": canonical_cluster,
        "segment": info["name"],
        "input": {
            "Recency": float(recency),
            "Frequency": float(frequency),
            "Monetary": float(monetary),
        },
        "pc1": round(float(pc_coords[0]), 4),
        "pc2": round(float(pc_coords[1]), 4),
        "cluster_average": {
            "Recency": profile["mean_recency"],
            "Frequency": profile["mean_frequency"],
            "Monetary": profile["mean_monetary"],
        },
        "cluster_profile": profile,
        "segment_info": info,
    }


def predict_batch(df: pd.DataFrame, artifacts: dict | None = None) -> pd.DataFrame:
    """Memprediksi cluster & strategi utama untuk sekumpulan pelanggan (DataFrame)."""
    if artifacts is None:
        artifacts = load_artifacts()

    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_cols}. Diperlukan: {FEATURE_COLS}")

    result_df = df.copy()
    features = result_df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        bad_rows = int(features.isna().any(axis=1).sum())
        raise ValueError(f"Terdapat {bad_rows} baris dengan nilai RFM kosong atau bukan angka.")

    X_scaled = artifacts["scaler"].transform(features)
    raw_labels = artifacts["kmeans"].predict(X_scaled)
    canonical_labels = [artifacts["cluster_remap"][int(lbl)] for lbl in raw_labels]
    pcs = artifacts["pca"].transform(X_scaled)

    result_df["Cluster"] = canonical_labels
    result_df["Segment"] = [SEGMENT_INFO[c]["name"] for c in canonical_labels]
    result_df["PC1"] = pcs[:, 0].round(4)
    result_df["PC2"] = pcs[:, 1].round(4)
    result_df["Primary_Strategy"] = [SEGMENT_INFO[c]["primary_strategy"] for c in canonical_labels]
    return result_df
