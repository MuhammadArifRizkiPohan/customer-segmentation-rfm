"""Pipeline training end-to-end: cleaning, RFM, scaling, K-Means, PCA, evaluasi, dan penyimpanan artefak."""

import json
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    ELBOW_SILHOUETTE_PATH,
    FEATURE_COLS,
    FIGURES_DIR,
    KMEANS_MODEL_PATH,
    K_RANGE,
    METADATA_PATH,
    MODELS_DIR,
    OPTIMAL_K,
    PCA_MODEL_PATH,
    PROCESSED_DATA_DIR,
    PROCESSED_RFM_PATH,
    RANDOM_STATE,
    SCALER_PATH,
    SEGMENT_INFO,
)
from src.data_loader import load_raw_data
from src.preprocessing import clean_transactions, compute_rfm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def remap_clusters_to_pdf_order(rfm_df: pd.DataFrame, raw_labels: np.ndarray) -> dict[int, int]:
    """Memetakan label cluster mentah K-Means ke urutan kanonik sesuai PDF:

    - 2: VIP / Big Spender (Monetary rata-rata tertinggi)
    - 3: Loyalist (Monetary rata-rata tertinggi ke-2)
    - 1: At Risk (dari 2 sisanya, Recency rata-rata lebih tinggi)
    - 0: Active Regular (sisa terakhir)
    """
    tmp = rfm_df[FEATURE_COLS].copy()
    tmp["raw_cluster"] = raw_labels
    means = tmp.groupby("raw_cluster")[FEATURE_COLS].mean()

    sorted_by_monetary = means.sort_values("Monetary", ascending=False).index.tolist()
    vip_raw = int(sorted_by_monetary[0])
    loyalist_raw = int(sorted_by_monetary[1])

    remaining = sorted_by_monetary[2:]
    remaining_sorted_recency = means.loc[remaining].sort_values("Recency", ascending=False).index.tolist()
    at_risk_raw = int(remaining_sorted_recency[0])
    active_regular_raw = int(remaining_sorted_recency[1])

    mapping = {
        active_regular_raw: 0,
        at_risk_raw: 1,
        vip_raw: 2,
        loyalist_raw: 3,
    }
    return mapping


def _save_static_figures(
    rfm_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    pca_var_ratio: list[float],
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Menyimpan visualisasi statis beresolusi tinggi ke reports/figures/."""
    import matplotlib
    matplotlib.use("Agg")
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Elbow Method (sesuai Slide 5)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eval_df["K"], eval_df["Inertia"], marker="o", linewidth=2.2, color="#2563EB")
    k4_inertia = float(eval_df.loc[eval_df["K"] == OPTIMAL_K, "Inertia"].iloc[0])
    ax.axvline(OPTIMAL_K, color="#EF4444", linestyle="--", alpha=0.8, label=f"Optimal K = {OPTIMAL_K}")
    ax.scatter([OPTIMAL_K], [k4_inertia], color="#EF4444", s=100, zorder=5)
    ax.set_title("Elbow Method for Optimal K", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Inertia")
    ax.set_xticks(eval_df["K"].tolist())
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "elbow_method.png", dpi=150)
    plt.close(fig)

    # 2. Silhouette Score
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eval_df["K"], eval_df["Silhouette"], marker="s", linewidth=2.2, color="#10B981")
    k4_sil = float(eval_df.loc[eval_df["K"] == OPTIMAL_K, "Silhouette"].iloc[0])
    ax.axvline(OPTIMAL_K, color="#EF4444", linestyle="--", alpha=0.8, label=f"K = {OPTIMAL_K} ({k4_sil:.4f})")
    ax.scatter([OPTIMAL_K], [k4_sil], color="#EF4444", s=100, zorder=5)
    ax.set_title("Silhouette Score by Number of Clusters", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(eval_df["K"].tolist())
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "silhouette_scores.png", dpi=150)
    plt.close(fig)

    # 3. Customer Clusters PCA 2D (sesuai Slide 5)
    palette = {cid: SEGMENT_INFO[cid]["color"] for cid in sorted(SEGMENT_INFO)}
    fig, ax = plt.subplots(figsize=(9, 6))
    for cid in sorted(SEGMENT_INFO):
        sub = rfm_df[rfm_df["Cluster"] == cid]
        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            label=f"{cid} - {SEGMENT_INFO[cid]['name']} (n={len(sub)})",
            color=palette[cid],
            alpha=0.75,
            s=36,
            edgecolors="white",
            linewidth=0.35,
        )
    ax.set_title("Customer Clusters (PCA 2D)", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca_var_ratio[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca_var_ratio[1] * 100:.1f}% variance)")
    ax.legend(title="Cluster", loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_clusters_2d.png", dpi=150)
    plt.close(fig)

    # 4. RFM Cluster Profiles (bar comparison)
    profile_means = rfm_df.groupby("Cluster")[FEATURE_COLS].mean()
    labels = [f"C{c}\n{SEGMENT_INFO[c]['name']}" for c in profile_means.index]
    colors = [SEGMENT_INFO[c]["color"] for c in profile_means.index]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Mean Recency (days)", "Mean Frequency (orders)", "Mean Monetary (£)"]
    for ax, col, title in zip(axes, FEATURE_COLS, titles):
        bars = ax.bar(labels, profile_means[col], color=colors, edgecolor="black", linewidth=0.4)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=15, labelsize=9)
        for bar, val in zip(bars, profile_means[col]):
            fmt = f"£{val:,.0f}" if col == "Monetary" else f"{val:,.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    fig.suptitle("RFM Profile Comparison per Cluster", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "rfm_cluster_profiles.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Visualisasi statis disimpan di %s.", figures_dir)


def run_training_pipeline() -> dict:
    """Menjalankan seluruh pipeline training dan menyimpan seluruh artefak."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & Clean Data
    raw_df = load_raw_data()
    cleaned_df, cleaning_stats = clean_transactions(raw_df)

    # 2. Compute RFM
    rfm_df, snapshot_date = compute_rfm(cleaned_df)

    # 3. Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm_df[FEATURE_COLS])

    # 4. Elbow Method & Silhouette Analysis (K = 2..10)
    eval_rows = []
    for k in K_RANGE:
        km_eval = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels_eval = km_eval.fit_predict(X_scaled)
        inertia = float(km_eval.inertia_)
        sil = float(silhouette_score(X_scaled, labels_eval))
        eval_rows.append({"K": k, "Inertia": round(inertia, 4), "Silhouette": round(sil, 4)})
        logger.info("K=%d -> Inertia=%.2f | Silhouette=%.4f", k, inertia, sil)

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(ELBOW_SILHOUETTE_PATH, index=False)

    # 5. Final K-Means (K = 4)
    kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=RANDOM_STATE, n_init=10)
    raw_labels = kmeans.fit_predict(X_scaled)

    cluster_remap = remap_clusters_to_pdf_order(rfm_df, raw_labels)
    logger.info("Canonical cluster remap (raw -> pdf): %s", cluster_remap)

    rfm_df["Cluster"] = [cluster_remap[int(lbl)] for lbl in raw_labels]
    rfm_df["Segment"] = rfm_df["Cluster"].map(lambda c: SEGMENT_INFO[c]["name"])

    # 6. PCA 2D
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X_scaled)
    rfm_df["PC1"] = pcs[:, 0].round(4)
    rfm_df["PC2"] = pcs[:, 1].round(4)
    pca_var_ratio = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    # 7. Simpan processed RFM CSV
    rfm_df.to_csv(PROCESSED_RFM_PATH, index=False)
    logger.info("Dataset RFM ter-cluster disimpan ke %s.", PROCESSED_RFM_PATH)

    # 8. Hitung profil tiap cluster & metadata
    total_customers = len(rfm_df)
    total_revenue = float(rfm_df["Monetary"].sum())

    cluster_profiles = {}
    for cid in sorted(SEGMENT_INFO):
        sub = rfm_df[rfm_df["Cluster"] == cid]
        rev = float(sub["Monetary"].sum())
        cluster_profiles[str(cid)] = {
            "cluster": cid,
            "segment": SEGMENT_INFO[cid]["name"],
            "count": int(len(sub)),
            "pct_customers": round((len(sub) / total_customers) * 100, 2),
            "total_revenue": round(rev, 2),
            "pct_revenue": round((rev / total_revenue) * 100, 2) if total_revenue else 0.0,
            "mean_recency": round(float(sub["Recency"].mean()), 2),
            "mean_frequency": round(float(sub["Frequency"].mean()), 2),
            "mean_monetary": round(float(sub["Monetary"].mean()), 2),
            "median_recency": round(float(sub["Recency"].median()), 2),
            "median_frequency": round(float(sub["Frequency"].median()), 2),
            "median_monetary": round(float(sub["Monetary"].median()), 2),
        }

    k4_row = eval_df.loc[eval_df["K"] == OPTIMAL_K].iloc[0]
    metadata = {
        "project": "Customer Segmentation for Personalized Retail Marketing",
        "use_case": "AC-06",
        "team_id": "A25-CS334",
        "dataset": "UCI Online Retail Dataset",
        "snapshot_date": str(snapshot_date.date()),
        "cleaning_stats": cleaning_stats,
        "feature_cols": FEATURE_COLS,
        "n_customers": total_customers,
        "total_revenue": round(total_revenue, 2),
        "n_clusters": OPTIMAL_K,
        "random_state": RANDOM_STATE,
        "inertia_k4": float(k4_row["Inertia"]),
        "silhouette_score_k4": float(k4_row["Silhouette"]),
        "pca_explained_variance_ratio": pca_var_ratio,
        "pca_total_variance_explained": round(sum(pca_var_ratio), 4),
        "cluster_remap": {str(k): int(v) for k, v in cluster_remap.items()},
        "cluster_profiles": cluster_profiles,
    }

    # 9. Simpan model & metadata
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(kmeans, KMEANS_MODEL_PATH)
    joblib.dump(pca, PCA_MODEL_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info("Model dan metadata berhasil disimpan di %s.", MODELS_DIR)

    # 10. Simpan grafik statis
    _save_static_figures(rfm_df, eval_df, pca_var_ratio)

    # Cetak ringkasan profiling
    print("\n=== HASIL CLEANING ===")
    for k, v in cleaning_stats.items():
        print(f"  {k}: {v}")

    print("\n=== CLUSTER PROFILING (MEAN RFM) ===")
    print(f"{'Cluster':<8} {'Segment':<20} {'Count':>7} {'%Cust':>7} {'%Rev':>7} {'Recency':>10} {'Frequency':>11} {'Monetary (£)':>15}")
    for cid in ["0", "1", "2", "3"]:
        p = cluster_profiles[cid]
        print(
            f"{p['cluster']:<8} {p['segment']:<20} {p['count']:>7} "
            f"{p['pct_customers']:>6.2f}% {p['pct_revenue']:>6.2f}% "
            f"{p['mean_recency']:>10.2f} {p['mean_frequency']:>11.2f} {p['mean_monetary']:>15,.2f}"
        )

    return metadata


if __name__ == "__main__":
    run_training_pipeline()
